import os
import csv
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.crs import CRS

import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

try:
    import shap
except Exception as e:
    raise ImportError(f"SHAP is not installed or cannot be imported: {repr(e)}")


# ============================================================
# INPUTS
# ============================================================
c2000_path = r"D:\Test Model\Final\Class\Merged_class\c2000.tif"
c2010_path = r"D:\Test Model\Final\Class\Merged_class\c2010.tif"
variables_dir = r"D:\Test Model\Final\Variables"

variables = [
    "dem.tif",
    "slope.tif",
    "aspect.tif",
    "building.tif",
    "dis_to_church.tif",
    "dis_to_hotels.tif",
    "dis_to_natural_place.tif",
    "dis_to_rivers.tif",
    "dis_to_roads.tif",
    "dis_to_staion.tif",
    "dis_to_wpp.tif",
    "population.tif",
    "precipitation.tif",
    "temperature.tif"
]

CLASSES = np.array([0, 1, 2, 3, 4, 5], dtype=np.int16)

CLASS_NAMES = {
    0: "Building area",
    1: "Grassland",
    2: "Forest",
    3: "Bareland",
    4: "Dwarf pine",
    5: "Waterbody",
}


# ============================================================
# CLASSES TO MODEL USING ALL CLASS PIXELS
# ============================================================
# These classes are modeled as presence/suitability models:
# positive = pixels that are class c in 2010
# negative = all other valid pixels
#
# Use this for stable classes with no gain/loss, e.g. Building.
USE_ALL_PIXELS_FOR_CLASSES = [0, 5]  # 0 = Building area, 5 = Waterbody (mostly peatland): very stable, few gain pixels. Must match PRESENCE_CLASSES in script 05.


# ============================================================
# OUTPUTS
# ============================================================
out_root = os.path.join(variables_dir, "MERGED_CLASSES_outputs_2000_2010")
prob_dir = os.path.join(out_root, "probability_maps")
os.makedirs(out_root, exist_ok=True)
os.makedirs(prob_dir, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================
FORCE_CRS = "EPSG:32633"
LULC_NODATA = -9999
PRED_NODATA_VALUES = [-9999, -32768]

MIN_VALID_FRAC_PRED = 0.50
TRAIN_POS_CAP = 3000
NEG_RATIO = 2.0
TEST_FRAC = 0.2
RANDOM_STATE = 42
N_JOBS = 4

MIN_POS_FOR_TRAIN = 50

SHAP_BG_N = 200
SHAP_SHOW_N = 1000

PRED_CHUNK = 2000

rng = np.random.default_rng(RANDOM_STATE)

name_map = {
    "dem.tif": "Elevation",
    "slope.tif": "Slope",
    "aspect.tif": "Aspect",
    "building.tif": "Building Density",
    "dis_to_church.tif": "Distance to parking",
    "dis_to_hotels.tif": "Distance to Hotels",
    "dis_to_natural_place.tif": "Distance to Natural Places",
    "dis_to_rivers.tif": "Distance to Rivers",
    "dis_to_roads.tif": "Distance to Roads",
    "dis_to_staion.tif": "Distance to Stations",
    "dis_to_wpp.tif": "Distance to Waterbodies",
    "population.tif": "Population",
    "precipitation.tif": "Rainfall",
    "temperature.tif": "Temperature"
}


# ============================================================
# FUNCTIONS
# ============================================================
def get_crs_or_force(src_crs, force_crs, where):
    if src_crs is not None:
        return src_crs
    if force_crs is None:
        raise ValueError(f"CRS missing in: {where}. Set FORCE_CRS.")
    return CRS.from_string(force_crs)


def read_lulc_to_template_int(path, template_crs, template_transform, template_shape,
                              force_crs=None, fill_value=LULC_NODATA):
    with rasterio.open(path) as src:
        src_crs = get_crs_or_force(src.crs, force_crs, where=path)
        arr = src.read(1).astype(np.int32)

        need_warp = (
            src_crs != template_crs or
            src.transform != template_transform or
            arr.shape != template_shape
        )

        if not need_warp:
            return arr

        dst = np.full(template_shape, fill_value, dtype=np.int32)

        reproject(
            source=arr,
            destination=dst,
            src_transform=src.transform,
            src_crs=src_crs,
            dst_transform=template_transform,
            dst_crs=template_crs,
            resampling=Resampling.nearest,
            src_nodata=src.nodata,
            dst_nodata=fill_value
        )

        return dst


def read_to_template_float(path, template_crs, template_transform, template_shape,
                           resampling, force_crs=None):
    with rasterio.open(path) as src:
        src_crs = get_crs_or_force(src.crs, force_crs, where=path)
        src_nodata = src.nodata
        arr = src.read(1).astype(np.float32)

        dst = np.full(template_shape, np.nan, dtype=np.float32)

        need_warp = (
            src_crs != template_crs or
            src.transform != template_transform or
            arr.shape != template_shape
        )

        if need_warp:
            reproject(
                source=arr,
                destination=dst,
                src_transform=src.transform,
                src_crs=src_crs,
                dst_transform=template_transform,
                dst_crs=template_crs,
                resampling=resampling,
                src_nodata=src_nodata,
                dst_nodata=np.nan
            )
        else:
            dst = arr

        if src_nodata is not None and np.isfinite(float(src_nodata)):
            dst[dst == float(src_nodata)] = np.nan

        for nd in PRED_NODATA_VALUES:
            dst[dst == float(nd)] = np.nan

        dst[dst <= -1e20] = np.nan

        return dst


def balanced_subsample_indices(y01, pos_cap, neg_ratio, rng_):
    pos = np.flatnonzero(y01 == 1)
    neg = np.flatnonzero(y01 == 0)

    if pos.size == 0 or neg.size == 0:
        return None

    n_pos = min(pos_cap, pos.size)
    pos_sel = rng_.choice(pos, size=n_pos, replace=False) if pos.size > n_pos else pos

    n_neg = min(int(n_pos * neg_ratio), neg.size)
    neg_sel = rng_.choice(neg, size=n_neg, replace=False) if neg.size > n_neg else neg

    sel = np.concatenate([pos_sel, neg_sel])
    rng_.shuffle(sel)

    return sel


def _shap_to_2d_positive(shap_values):
    if isinstance(shap_values, list):
        sv = np.asarray(shap_values[1])
    else:
        sv = np.asarray(shap_values)
        if sv.ndim == 3:
            if sv.shape[2] >= 2:
                sv = sv[:, :, 1]
            else:
                sv = sv[:, :, 0]

    if sv.ndim != 2:
        raise ValueError(f"Expected 2D SHAP array; got shape {sv.shape}")

    return sv


def save_probability_tif(out_tif, proba_map, ref_profile):
    profile = ref_profile.copy()
    profile.update({
        "dtype": "float32",
        "count": 1,
        "nodata": -9999.0,
        "compress": "lzw"
    })

    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(proba_map.astype(np.float32), 1)


def save_shap_outputs(model, X_bg, X_show, feature_names, out_dir, tag, title):
    os.makedirs(out_dir, exist_ok=True)

    explainer = shap.TreeExplainer(
        model,
        data=X_bg,
        feature_perturbation="interventional",
        model_output="probability"
    )

    shap_values = explainer.shap_values(X_show, check_additivity=False)
    sv = _shap_to_2d_positive(shap_values)

    mean_abs = np.mean(np.abs(sv), axis=0)
    order = np.argsort(mean_abs)[::-1]

    csv_path = os.path.join(out_dir, f"mean_abs_shap_{tag}.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["feature", "mean_abs_shap"])
        for i in order:
            w.writerow([feature_names[i], float(mean_abs[i])])

    bar_path = os.path.join(out_dir, f"mean_abs_shap_{tag}.png")

    names_sorted = [feature_names[i] for i in order]
    vals_sorted = mean_abs[order]

    plt.figure(figsize=(12, max(6, 0.4 * len(names_sorted))))
    plt.barh(names_sorted[::-1], vals_sorted[::-1])
    plt.xlabel("Mean |SHAP| impact on predicted probability")
    plt.ylabel("Driving factors")
    plt.grid(axis="x", alpha=0.25)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()

    bee_path = os.path.join(out_dir, f"beeswarm_{tag}.png")

    plt.figure(figsize=(14, 10))
    shap.summary_plot(
        sv,
        X_show,
        feature_names=feature_names,
        show=False,
        plot_type="dot"
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(bee_path, dpi=300, bbox_inches="tight")
    plt.close()

    return csv_path, bar_path, bee_path


def save_zero_probability_output(c, cname, n_pos, n_neg, reason,
                                 pool_idx, raster_size, H, W,
                                 prob_dir, out_root, ref_profile,
                                 target_type):
    proba_flat = np.full(raster_size, -9999.0, dtype=np.float32)
    proba_flat[pool_idx] = 0.0

    proba_map = proba_flat.reshape(H, W)

    if target_type == "presence_suitability":
        out_prob_tif = os.path.join(
            prob_dir,
            f"probability_presence_suitability_class_{c}.tif"
        )
    else:
        out_prob_tif = os.path.join(
            prob_dir,
            f"probability_gain_to_{c}.tif"
        )

    save_probability_tif(out_prob_tif, proba_map, ref_profile)

    note_csv = os.path.join(out_root, f"note_{target_type}_class_{c}.csv")

    with open(note_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "class_code",
            "class_name",
            "target_type",
            "positive_pixels",
            "negative_pixels",
            "output_probability",
            "reason"
        ])
        w.writerow([
            c,
            cname,
            target_type,
            n_pos,
            n_neg,
            0.0,
            reason
        ])

    print("  Saved zero-probability map:", out_prob_tif)
    print("  Saved note:", note_csv)


def save_empty_importance_and_beeswarm(c, cname, feature_names, out_root, reason, target_type):
    if target_type == "presence_suitability":
        tag = f"presence_suitability_class_{c}"
    else:
        tag = f"gain_to_{c}"

    csv_path = os.path.join(out_root, f"mean_abs_shap_{tag}.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["feature", "mean_abs_shap", "note"])
        for feat in feature_names:
            w.writerow([feat, 0.0, reason])

    bar_path = os.path.join(out_root, f"mean_abs_shap_{tag}.png")
    values = np.zeros(len(feature_names))

    plt.figure(figsize=(12, max(6, 0.4 * len(feature_names))))
    plt.barh(feature_names[::-1], values[::-1])
    plt.xlabel("Mean |SHAP|")
    plt.ylabel("Driving factors")
    plt.title(f"Class {c}: {cname}\nNo model-derived SHAP values")
    plt.text(
        0.5,
        0.5,
        reason,
        ha="center",
        va="center",
        transform=plt.gca().transAxes,
        fontsize=11,
        wrap=True
    )
    plt.tight_layout()
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()

    bee_path = os.path.join(out_root, f"beeswarm_{tag}.png")

    plt.figure(figsize=(14, 8))
    plt.axis("off")
    plt.title(f"Class {c}: {cname} – Beeswarm not available")
    plt.text(
        0.5,
        0.5,
        reason,
        ha="center",
        va="center",
        fontsize=12,
        wrap=True
    )
    plt.tight_layout()
    plt.savefig(bee_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("  Saved placeholder importance and beeswarm:")
    print("   ", csv_path)
    print("   ", bar_path)
    print("   ", bee_path)


# ============================================================
# 1) LOAD LULC
# ============================================================
with rasterio.open(c2010_path) as src:
    lulc2010 = src.read(1).astype(np.int32)
    ref_transform = src.transform
    ref_crs = get_crs_or_force(src.crs, FORCE_CRS, where=c2010_path)
    H, W = lulc2010.shape
    ref_profile = src.profile

lulc2000 = read_lulc_to_template_int(
    c2000_path,
    ref_crs,
    ref_transform,
    (H, W),
    force_crs=FORCE_CRS,
    fill_value=LULC_NODATA
)

valid_lulc = (lulc2000 != LULC_NODATA) & (lulc2010 != LULC_NODATA)

print("Valid LULC pixels:", int(valid_lulc.sum()), "/", valid_lulc.size)


# ============================================================
# 2) LOAD PREDICTORS
# ============================================================
band_arrays = []
band_names = []

print("\n--- Loading predictors ---")

for f in variables:
    p = os.path.join(variables_dir, f)

    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing predictor: {p}")

    arr = read_to_template_float(
        p,
        ref_crs,
        ref_transform,
        (H, W),
        resampling=Resampling.bilinear,
        force_crs=FORCE_CRS
    )

    band_arrays.append(arr)
    band_names.append(f)

Xpred = np.stack(band_arrays, axis=0)
F = Xpred.shape[0]

finite_cnt = np.isfinite(Xpred).sum(axis=0)
min_needed = int(np.ceil(MIN_VALID_FRAC_PRED * F))

pred_ok = finite_cnt >= min_needed
ok_mask = valid_lulc & pred_ok

print("Predictor finite threshold:", min_needed, "of", F)
print("ok_mask pixels:", int(ok_mask.sum()))

if ok_mask.sum() == 0:
    raise RuntimeError(
        "ok_mask is empty. Fix predictors/CRS or lower MIN_VALID_FRAC_PRED."
    )


# ============================================================
# 3) MEDIAN IMPUTATION
# ============================================================
for i in range(F):
    med = np.nanmedian(Xpred[i][ok_mask])

    if not np.isfinite(med):
        raise RuntimeError(
            f"Band '{band_names[i]}' has no finite values in ok_mask."
        )

    Xpred[i][~np.isfinite(Xpred[i])] = med

feature_names = [name_map.get(n, n.replace(".tif", "")) for n in band_names]


# ============================================================
# 4) FLATTEN DATA
# ============================================================
X = np.moveaxis(Xpred, 0, -1).astype(np.float32)
X_flat = X.reshape(-1, F)

ok_flat = ok_mask.ravel()

y2000 = lulc2000.ravel()
y2010 = lulc2010.ravel()

pool_idx = np.flatnonzero(ok_flat)
X_pool = X_flat[pool_idx]


# ============================================================
# 5) RUN ALL CLASSES
# ============================================================
print("\n--- Running ALL classes: Probability + SHAP ---")

metrics_csv = os.path.join(out_root, "model_metrics_all_classes.csv")

with open(metrics_csv, "w", newline="", encoding="utf-8") as mf:
    mw = csv.writer(mf)

    mw.writerow([
        "class_code",
        "class_name",
        "target_type",
        "positive_pixels",
        "negative_pixels",
        "status",
        "accuracy",
        "precision",
        "recall",
        "f1"
    ])

    for c in CLASSES:
        c = int(c)
        cname = CLASS_NAMES.get(c, f"Class {c}")

        # ====================================================
        # TARGET DEFINITION
        # ====================================================
        if c in USE_ALL_PIXELS_FOR_CLASSES:
            y_target = (y2010[pool_idx] == c).astype(np.uint8)
            target_type = "presence_suitability"
        else:
            y_target = (
                (y2010[pool_idx] == c) &
                (y2000[pool_idx] != c)
            ).astype(np.uint8)
            target_type = "gain_2000_2010"

        n_pos = int(y_target.sum())
        n_neg = int(y_target.size - n_pos)

        print(f"\nClass {c} ({cname}) target={target_type}: pos={n_pos} neg={n_neg}")

        # ----------------------------------------------------
        # CASE 1: NO POSITIVE PIXELS
        # ----------------------------------------------------
        if n_pos == 0:
            reason = (
                f"No positive samples for target type '{target_type}'. "
                "Random Forest and SHAP cannot be trained. "
                "Probability was set to 0 for valid pixels. "
                "Feature importance and beeswarm are placeholders, not model-derived results."
            )

            save_zero_probability_output(
                c=c,
                cname=cname,
                n_pos=n_pos,
                n_neg=n_neg,
                reason=reason,
                pool_idx=pool_idx,
                raster_size=lulc2010.size,
                H=H,
                W=W,
                prob_dir=prob_dir,
                out_root=out_root,
                ref_profile=ref_profile,
                target_type=target_type
            )

            save_empty_importance_and_beeswarm(
                c=c,
                cname=cname,
                feature_names=feature_names,
                out_root=out_root,
                reason=reason,
                target_type=target_type
            )

            mw.writerow([
                c,
                cname,
                target_type,
                n_pos,
                n_neg,
                "no_positive_zero_probability_placeholder_shap",
                "",
                "",
                "",
                ""
            ])

            continue

        # ----------------------------------------------------
        # CASE 2: TOO FEW POSITIVE PIXELS
        # ----------------------------------------------------
        if n_pos < MIN_POS_FOR_TRAIN or n_neg < 2:
            reason = (
                f"Too few positive samples for reliable Random Forest training. "
                f"Minimum required positives = {MIN_POS_FOR_TRAIN}. "
                "Probability was set to 0 for valid pixels. "
                "Feature importance and beeswarm are placeholders, not model-derived results."
            )

            save_zero_probability_output(
                c=c,
                cname=cname,
                n_pos=n_pos,
                n_neg=n_neg,
                reason=reason,
                pool_idx=pool_idx,
                raster_size=lulc2010.size,
                H=H,
                W=W,
                prob_dir=prob_dir,
                out_root=out_root,
                ref_profile=ref_profile,
                target_type=target_type
            )

            save_empty_importance_and_beeswarm(
                c=c,
                cname=cname,
                feature_names=feature_names,
                out_root=out_root,
                reason=reason,
                target_type=target_type
            )

            mw.writerow([
                c,
                cname,
                target_type,
                n_pos,
                n_neg,
                "too_few_positive_zero_probability_placeholder_shap",
                "",
                "",
                "",
                ""
            ])

            continue

        # ----------------------------------------------------
        # CASE 3: TRAIN MODEL
        # ----------------------------------------------------
        sel = balanced_subsample_indices(
            y_target,
            TRAIN_POS_CAP,
            NEG_RATIO,
            rng
        )

        if sel is None:
            reason = (
                f"Sampling failed for target type '{target_type}'. "
                "Probability was set to 0 for valid pixels. "
                "Feature importance and beeswarm are placeholders, not model-derived results."
            )

            save_zero_probability_output(
                c=c,
                cname=cname,
                n_pos=n_pos,
                n_neg=n_neg,
                reason=reason,
                pool_idx=pool_idx,
                raster_size=lulc2010.size,
                H=H,
                W=W,
                prob_dir=prob_dir,
                out_root=out_root,
                ref_profile=ref_profile,
                target_type=target_type
            )

            save_empty_importance_and_beeswarm(
                c=c,
                cname=cname,
                feature_names=feature_names,
                out_root=out_root,
                reason=reason,
                target_type=target_type
            )

            mw.writerow([
                c,
                cname,
                target_type,
                n_pos,
                n_neg,
                "sampling_failed_zero_probability_placeholder_shap",
                "",
                "",
                "",
                ""
            ])

            continue

        X_sub = X_pool[sel]
        y_sub = y_target[sel]

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_sub,
            y_sub,
            test_size=TEST_FRAC,
            random_state=RANDOM_STATE,
            stratify=y_sub
        )

        clf = RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=N_JOBS,
            random_state=RANDOM_STATE
        )

        clf.fit(X_tr, y_tr)

        pred = clf.predict(X_te)

        acc = accuracy_score(y_te, pred)
        prec = precision_score(y_te, pred, zero_division=0)
        rec = recall_score(y_te, pred, zero_division=0)
        f1 = f1_score(y_te, pred, zero_division=0)

        print(
            f"  Test -> Acc:{acc:.3f} "
            f"Prec:{prec:.3f} "
            f"Rec:{rec:.3f} "
            f"F1:{f1:.3f}"
        )

        mw.writerow([
            c,
            cname,
            target_type,
            n_pos,
            n_neg,
            "model_trained",
            acc,
            prec,
            rec,
            f1
        ])

        # ----------------------------------------------------
        # PROBABILITY MAP
        # ----------------------------------------------------
        proba_flat = np.full(lulc2010.size, -9999.0, dtype=np.float32)

        for start in range(0, pool_idx.size, PRED_CHUNK):
            idx_chunk = pool_idx[start:start + PRED_CHUNK]

            proba_flat[idx_chunk] = clf.predict_proba(
                X_flat[idx_chunk]
            )[:, 1].astype(np.float32)

        proba_map = proba_flat.reshape(H, W)

        if target_type == "presence_suitability":
            out_prob_tif = os.path.join(
                prob_dir,
                f"probability_presence_suitability_class_{c}.tif"
            )
        else:
            out_prob_tif = os.path.join(
                prob_dir,
                f"probability_gain_to_{c}.tif"
            )

        save_probability_tif(out_prob_tif, proba_map, ref_profile)

        print("  Saved probability map:", out_prob_tif)

        # ----------------------------------------------------
        # REAL SHAP + BEESWARM
        # ----------------------------------------------------
        bg_n = min(SHAP_BG_N, X_tr.shape[0])
        sh_n = min(SHAP_SHOW_N, X_tr.shape[0])

        bg_idx = rng.choice(X_tr.shape[0], size=bg_n, replace=False)
        sh_idx = rng.choice(X_tr.shape[0], size=sh_n, replace=False)

        X_bg = X_tr[bg_idx]
        X_show = X_tr[sh_idx]

        if target_type == "presence_suitability":
            tag = f"presence_suitability_class_{c}"
            title = f"Class {c}: {cname} – Presence/Suitability model"
        else:
            tag = f"gain_to_{c}"
            title = f"Class {c}: {cname} – Gain 2000 to 2010"

        try:
            csv_path, bar_path, bee_path = save_shap_outputs(
                model=clf,
                X_bg=X_bg,
                X_show=X_show,
                feature_names=feature_names,
                out_dir=out_root,
                tag=tag,
                title=title
            )

            print("  Saved SHAP:")
            print("   ", csv_path)
            print("   ", bar_path)
            print("   ", bee_path)

        except Exception as e:
            print("  SHAP failed:", repr(e))


print("\nDONE.")
print("Outputs root:", out_root)
print("Probability maps:", prob_dir)
print("Metrics CSV:", metrics_csv)