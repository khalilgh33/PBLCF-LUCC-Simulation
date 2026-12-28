import os
import glob
import time
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import convolve, uniform_filter
from matplotlib import pyplot as plt
import matplotlib.colors as mcolors

try:
    import cv2  # only needed for the optional video
except ImportError:
    cv2 = None

# =============================================================================
# USER CONTROLS
# =============================================================================
RNG_SEED = 42

# -----------------------------------------------------------------------------
# ITERATION: find the best allocation settings before the simulation
#   True : try different settings for 2010->2020, compare each with the real 2020 map,
#          search up to MAX_ITER settings, then simulate to 2050 with the best settings.
#          Allocated pixels match the Markov demand of every class.
#          (CLASS_SPEED, FROM_PROTECT, TO_PROTECT and ITERS_PER_YEAR are not used.)
#   False: original allocation of this script, without iteration
# -----------------------------------------------------------------------------
USE_ITERATION = True
TARGET_FOM = 0.50       # reported as a benchmark; the search always uses its best settings found
MAX_ITER   = 200

# MACHINE LEARNING for the location of change (used when USE_ITERATION = True)
#   True : a Random Forest learns the class of each pixel 10 years later from 2000->2010
#          (14 variables + current class + surrounding classes + map of 10 years before).
#          It predicts again every 10 years from the simulated map. The 2020 map is not used for training.
#   False: probability maps of script 03
USE_ML    = True
ML_TREES  = 250
ML_N_JOBS = 4

BLOCK      = 30    # block size (pixels) that divides the area into calibration and test parts

# more iterations = more chance to satisfy demand gradually
ITERS_PER_YEAR = 20

# recompute potentials more often (important when changes occur)
RECOMPUTE_POTENTIAL_EVERY = 1

# neighborhood influence (0=no neighborhood, 1=strong)
NB_ALPHA = 0.5

# if many years become "stuck", these help push small changes
MIN_FORCE_THRESHOLD = 0.80   # if carry exceeds this, force 1 pixel attempt

# -----------------------------------------------------------------------------
# SPEED (0..1): affects how fast demand is consumed for each class
#   IMPORTANT:
#   - This does NOT protect a class from being "stolen" by other classes.
#   - Protection is handled by FROM_PROTECT / TO_PROTECT below.
# -----------------------------------------------------------------------------
CLASS_SPEED = {
    0: 0.05,    # Building: very slow (recommended)
    1: 0.70,    # Grassland: easy donor (others can take it)
    2: 0.50,    # Forest
    3: 0.35,    # Bareland (clearings + rocks)
    4: 0.40,    # Dwarf pine
    5: 0.30     # Waterbody (mostly peatland)
}
DEFAULT_SPEED = 0.45

def class_threshold(cls: int) -> float:
    """
    Base threshold from SPEED:
    Higher speed => lower threshold.
    Too-high thresholds freeze the system.
    """
    s = float(CLASS_SPEED.get(int(cls), DEFAULT_SPEED))
    return float(np.clip(0.90 - 0.30 * s, 0.0, 1.0))

# -----------------------------------------------------------------------------
# HARDNESS / PRIORITY (0..1)
# These are the knobs you asked for:
#   FROM_PROTECT: protects pixels of this class from being taken by others.
#   TO_PROTECT  : makes it hard to create/expand into this class.
#
# Interpretation:
#   - Building should be HIGH in both => last priority to change.
#   - Grassland should be LOW in FROM_PROTECT => easiest donor.
# -----------------------------------------------------------------------------
FROM_PROTECT = {
    0: 0.98,  # Building: very protected (hard to be converted away)
    1: 0.10,  # Grassland: easy donor (others can take it)
    2: 0.60,  # Forest
    3: 0.45,  # Bareland (clearings + rocks)
    4: 0.55,  # Dwarf pine
    5: 0.85   # Waterbody (mostly peatland)
}

TO_PROTECT = {
    0: 0.95,  # Building: hard to expand into
    1: 0.10,  # Grassland: easy to create
    2: 0.45,  # Forest
    3: 0.40,  # Bareland
    4: 0.45,  # Dwarf pine
    5: 0.80   # Waterbody
}

DEFAULT_FROM = 0.40
DEFAULT_TO   = 0.40

def from_protect(code: int) -> float:
    return float(np.clip(FROM_PROTECT.get(int(code), DEFAULT_FROM), 0.0, 1.0))

def to_protect(code: int) -> float:
    return float(np.clip(TO_PROTECT.get(int(code), DEFAULT_TO), 0.0, 1.0))

# Strength of hardness penalties (0..1)
# If you still see buildings disappear, increase HARDNESS_STRENGTH to 0.95.
HARDNESS_STRENGTH = 0.85


# =============================================================================
# HELPERS
# =============================================================================
def make_nodata_mask(arr, nodata_value):
    if nodata_value is None:
        return np.isnan(arr)
    if isinstance(nodata_value, float) and np.isnan(nodata_value):
        return np.isnan(arr)
    return (arr == nodata_value) | np.isnan(arr)

def sanitize_prob_map(prob_map):
    prob_map = np.nan_to_num(prob_map, nan=0.0, posinf=0.0, neginf=0.0)
    prob_map = np.clip(prob_map, 0.0, 1.0)
    return prob_map.astype(np.float32)

def safe_read_prob_map(path, height, width):
    try:
        with rasterio.open(path) as src:
            arr = src.read(1)
        if arr.shape != (height, width):
            raise ValueError(f"Shape mismatch: {arr.shape} != {(height, width)}")
        return sanitize_prob_map(arr)
    except Exception as e:
        print(f"[WARN] Could not load prob map: {path}\n       {e}\n       -> using zeros")
        return np.zeros((height, width), dtype=np.float32)

# =============================================================================
# PATHS (EDIT)
# =============================================================================
WORKDIR = r"D:\Test Model\Final\Variables\MERGED_CLASSES_outputs_2000_2010\probability_maps"
c2010 = r"D:\Test Model\Final\Class\Merged_class\c2010.tif"
csv_dir = r"D:\Test Model\Final\change_2000_2010_and_2050"   # folder with the CSV tables of 01-count_pixel.py
PROB_MAPS_DIR = r"D:\Test Model\Final\Variables\MERGED_CLASSES_outputs_2000_2010\probability_maps"

c2020 = r"D:\Test Model\Final\Class\Merged_class\c2020.tif"   # real map used by the iteration

# Used by the machine learning model
c1990 = r"D:\Test Model\Final\Class\Merged_class\c1990.tif"
c2000 = r"D:\Test Model\Final\Class\Merged_class\c2000.tif"
VARIABLES_DIR = r"D:\Test Model\Final\Variables"
ML_VARIABLES = ["dem.tif", "slope.tif", "aspect.tif", "building.tif", "dis_to_church.tif", "dis_to_hotels.tif",
                "dis_to_natural_place.tif", "dis_to_rivers.tif", "dis_to_roads.tif", "dis_to_staion.tif",
                "dis_to_wpp.tif", "population.tif", "precipitation.tif", "temperature.tif"]

BASE_OUTPUT_DIR = os.path.join(WORKDIR, ("outputs_ml" if USE_ML else "outputs_calibrated") if USE_ITERATION else "outputs")
RASTER_OUT_DIR = os.path.join(BASE_OUTPUT_DIR, "predicted_rasters")
PNG_OUT_DIR    = os.path.join(BASE_OUTPUT_DIR, "predicted_pngs")
VIDEO_OUT_DIR  = os.path.join(BASE_OUTPUT_DIR, "video")
os.makedirs(RASTER_OUT_DIR, exist_ok=True)
os.makedirs(PNG_OUT_DIR, exist_ok=True)
os.makedirs(VIDEO_OUT_DIR, exist_ok=True)

os.chdir(WORKDIR)

def read_csv_table(name, **options):
    """Read a CSV table of 01-count_pixel.py. Also accepts files saved again with ';' and decimal commas."""
    path = os.path.join(csv_dir, name + ".csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing table (run 01-count_pixel.py first): {path}")
    with open(path, encoding="utf-8-sig") as f:
        semicolon = ";" in f.readline()
    return pd.read_csv(path, encoding="utf-8-sig", sep=";" if semicolon else ",",
                       decimal="," if semicolon else ".", **options)

# =============================================================================
# LOAD 2010 LULC
# =============================================================================
with rasterio.open(c2010) as src:
    lulc_2010 = src.read(1)
    ref_transform = src.transform
    ref_crs = src.crs
    src_nodata = src.nodata
    height, width = lulc_2010.shape

nodata_value = src_nodata if src_nodata is not None else -9999

# Define your model classes explicitly
unique_classes = np.array([0,1,2,3,4,5], dtype=np.int16)
n_classes = len(unique_classes)

# CODE<->IDX maps
code_to_idx = {int(code): i for i, code in enumerate(unique_classes)}
idx_to_code = {i: int(code) for i, code in enumerate(unique_classes)}

valid_mask_2d = ~make_nodata_mask(lulc_2010, nodata_value)
total_valid_pixels = int(np.sum(valid_mask_2d))

current_counts = {int(c): int(np.sum((lulc_2010 == c) & valid_mask_2d)) for c in unique_classes}

print("unique_classes:", unique_classes)
print("n_classes:", n_classes)
print("Total valid pixels:", total_valid_pixels)
print("Counts 2010:", current_counts)

# =============================================================================
# LOAD PROBABILITY MAPS
# =============================================================================
# Maps written by step 03: classes 0 and 5 are presence/suitability models, the others are gain models
PRESENCE_CLASSES = {0, 5}

prob_files = []   # maps of script 03 (with USE_ML = True they are loaded but not used)
for c in unique_classes:
    c = int(c)
    if c in PRESENCE_CLASSES:
        prob_files.append(os.path.join(PROB_MAPS_DIR, f"probability_presence_suitability_class_{c}.tif"))
    else:
        prob_files.append(os.path.join(PROB_MAPS_DIR, f"probability_gain_to_{c}.tif"))

missing = [fp for fp in prob_files if not os.path.exists(fp)]
if missing:
    raise FileNotFoundError("Missing probability maps (run step 03 to the end first):\n" + "\n".join(missing))

probability_maps = [safe_read_prob_map(fp, height, width) for fp in prob_files]
probability_maps = np.stack(probability_maps, axis=0)  # (n_classes, H, W)
print("probability_maps.shape:", probability_maps.shape)

# =============================================================================
# LOAD TARGET COUNTS (2050)
# =============================================================================
df = read_csv_table("class_counts_2000_2010_2050")
df["expected_count_2050_(Markov)"] = pd.to_numeric(df["expected_count_2050_(Markov)"], errors="coerce")
target_counts_2050 = dict(zip(df["class"], df["expected_count_2050_(Markov)"]))

for c in unique_classes:
    c = int(c)
    if c not in target_counts_2050 or pd.isna(target_counts_2050[c]):
        print(f"[WARN] target for class {c} missing -> using current {current_counts[c]}")
        target_counts_2050[c] = float(current_counts[c])

# Normalize targets to match valid pixels
total_target = float(np.nansum(list(target_counts_2050.values())))
if total_target <= 0:
    raise ValueError("Invalid total target (check class_counts_2000_2010_2050.csv).")

if abs(total_valid_pixels - total_target) > 1:
    scale = total_valid_pixels / total_target
    target_counts_2050 = {int(k): float(v) * scale for k, v in target_counts_2050.items()}
    print("[INFO] Scaled targets (rounded):", {k: int(round(v)) for k, v in target_counts_2050.items()})

# =============================================================================
# YEARLY BASE CHANGE RATES
# =============================================================================
start_year = 2010
end_year = 2050
n_years = end_year - start_year

yearly_change_rates = {}
for c in unique_classes:
    c = int(c)
    yearly_change_rates[c] = (float(target_counts_2050[c]) - float(current_counts[c])) / float(n_years)
print("yearly_change_rates:", {k: round(v, 4) for k, v in yearly_change_rates.items()})

# =============================================================================
# NEIGHBORHOOD KERNEL
# =============================================================================
neighborhood_kernel = np.array(
    [[0.05, 0.10, 0.05],
     [0.10, 0.40, 0.10],
     [0.05, 0.10, 0.05]], dtype=np.float32
)
neighborhood_kernel /= neighborhood_kernel.sum()

# =============================================================================
# COMPUTE POTENTIALS
# =============================================================================
def compute_flat_potential(current_lulc_2d: np.ndarray):
    nodata_mask_2d = make_nodata_mask(current_lulc_2d, nodata_value)
    valid_mask_flat = (~nodata_mask_2d).flatten() & np.isin(current_lulc_2d.flatten(), unique_classes)

    # neighborhood effect
    neighborhood_effect = np.zeros_like(probability_maps, dtype=np.float32)
    for cls_idx, cls_code in enumerate(unique_classes):
        binary = ((current_lulc_2d == cls_code) & (~nodata_mask_2d)).astype(np.float32)
        neighborhood_effect[cls_idx] = convolve(binary, neighborhood_kernel, mode="constant", cval=0.0)

    # combine + normalize
    combined = probability_maps * (1.0 + NB_ALPHA * neighborhood_effect)
    s = np.sum(combined, axis=0, keepdims=True)
    combined = combined / (s + 1e-10)

    return combined.reshape(n_classes, -1), valid_mask_flat

# =============================================================================
# ALLOCATION with HARDNESS PRIORITY
# =============================================================================
def allocate_class(target_class_code: int, k_int: int, counts: dict,
                   land_flat: np.ndarray, flat_potential: np.ndarray, valid_mask_flat: np.ndarray):
    """
    k_int > 0 : add pixels to target class (enter)
    k_int < 0 : remove pixels from target class (exit)
    Returns: (land_flat, counts, applied)
      applied: signed int number of changed pixels (+added, -removed)
    """
    target_class_code = int(target_class_code)
    target_idx = code_to_idx[target_class_code]
    T_base = class_threshold(target_class_code)

    k = int(abs(k_int))
    if k <= 0:
        return land_flat, counts, 0

    valid_idx = np.where(valid_mask_flat)[0]
    cur_valid = land_flat[valid_mask_flat].astype(np.int32)

    # ---------------- ADD (ENTER target class) ----------------
    if k_int > 0:
        mask = cur_valid != target_class_code
        if not np.any(mask):
            return land_flat, counts, 0

        cand = valid_idx[mask]
        prob = flat_potential[target_idx, cand].astype(np.float32)

        # 1) penalty for entering protected target classes (e.g., building)
        tp = to_protect(target_class_code)
        prob *= (1.0 - HARDNESS_STRENGTH * tp)
        T_eff = min(0.995, T_base + 0.20 * tp)

        # 2) penalty for stealing from protected donor classes (KEY for building stability)
        from_codes = land_flat[cand].astype(np.int32)
        fp = np.array([from_protect(c) for c in from_codes], dtype=np.float32)
        prob *= (1.0 - fp)

        ok = prob >= T_eff
        if np.any(ok):
            cand = cand[ok]
            prob = prob[ok]

        if cand.size == 0:
            return land_flat, counts, 0

        prob = prob + 1e-8 * np.random.random(prob.shape).astype(np.float32)
        top_k = min(k, cand.size)
        pick = cand[np.argpartition(-prob, top_k - 1)[:top_k]]

        if pick.size == 0:
            return land_flat, counts, 0

        old = land_flat[pick].astype(np.int32)
        land_flat[pick] = target_class_code

        for oc in np.unique(old):
            counts[int(oc)] -= int(np.sum(old == oc))
        counts[target_class_code] += int(pick.size)

        return land_flat, counts, +int(pick.size)

    # ---------------- REMOVE (EXIT target class) ----------------
    else:
        mask = cur_valid == target_class_code
        if not np.any(mask):
            return land_flat, counts, 0

        cand = valid_idx[mask]
        probs = flat_potential[:, cand].copy()
        probs[target_idx, :] = -np.inf

        new_idx = np.argmax(probs, axis=0)
        best = probs[new_idx, np.arange(probs.shape[1])].astype(np.float32)

        # penalty for leaving protected classes (e.g., building)
        fp_target = from_protect(target_class_code)
        best *= (1.0 - HARDNESS_STRENGTH * fp_target)
        T_eff = min(0.995, T_base + 0.20 * fp_target)

        ok = best >= T_eff
        if np.any(ok):
            cand2 = cand[ok]
            best2 = best[ok]
            new_idx2 = new_idx[ok]
        else:
            cand2 = cand
            best2 = best
            new_idx2 = new_idx

        if cand2.size == 0:
            return land_flat, counts, 0

        best2 = best2 + 1e-8 * np.random.random(best2.shape).astype(np.float32)
        top_k = min(k, cand2.size)
        pick_pos = np.argpartition(-best2, top_k - 1)[:top_k]
        pick = cand2[pick_pos]

        if pick.size == 0:
            return land_flat, counts, 0

        new_codes = unique_classes[new_idx2[pick_pos]].astype(np.int16)
        land_flat[pick] = new_codes

        counts[target_class_code] -= int(pick.size)
        for nc in np.unique(new_codes):
            counts[int(nc)] += int(np.sum(new_codes == nc))

        return land_flat, counts, -int(pick.size)

# =============================================================================
# PLOTTING SETUP
# =============================================================================
land_use_classes = ["Building area", "Grassland", "Forest", "Bareland", "Dwarf pine", "Waterbody", "NoData"]
cmap = mcolors.ListedColormap(["red", "yellow", "#228B22", "#8c6d46", "#bec29f", "blue", "white"])
ticks = np.arange(n_classes + 1)                 # the last colour is NoData
bounds = np.arange(-0.5, n_classes + 1, 1)
norm = mcolors.BoundaryNorm(bounds, cmap.N)

# =============================================================================
# ITERATION: CALIBRATE THE ALLOCATION, THEN SIMULATE WITH THE BEST SETTINGS
# =============================================================================
# alpha : neighborhood influence of the new class
# radius: neighborhood size in pixels (1 = the 3x3 kernel above)
# gamma : weight of the probability map (<1 weaker, >1 stronger)
# beta  : protects pixels surrounded by their own class (0 = off, 1 = strongest)
# With machine learning the start value of alpha is 0: the model already uses the surrounding classes
DEFAULT_PARAMS = {"alpha": 0.0 if USE_ML else NB_ALPHA, "radius": 1, "gamma": 1.0, "beta": 0.0}
MATRIX_YEARS = 10   # years covered by the 2000-2010 transition matrix

def load_transition_probabilities():
    """Transition matrix written by 01-count_pixel.py, as row probabilities."""
    T = read_csv_table("transition_counts_2000_2010", index_col=0)
    if list(T.index) != [f"from_{c}" for c in unique_classes] or list(T.columns) != [f"to_{c}" for c in unique_classes]:
        raise ValueError("The transition matrix must contain classes 0..5 in order (run 01-count_pixel.py).")
    T = T.to_numpy(dtype=float)
    rows = T.sum(axis=1, keepdims=True)
    return np.divide(T, rows, out=np.eye(n_classes), where=rows > 0)

def round_keep_sum(x, total):
    """Round to integers that add up exactly to total."""
    base = np.floor(x).astype(np.int64)
    base[np.argsort(-(x - base))[:int(total - base.sum())]] += 1
    return base

def read_class_map(path):
    with rasterio.open(path) as src:
        a = src.read(1).astype(np.int32)
    if a.shape != (height, width):
        raise ValueError(f"{path}: size differs from c2010.tif")
    return a

def load_ml_variables():
    X = []
    for name in ML_VARIABLES:
        with rasterio.open(os.path.join(VARIABLES_DIR, name)) as src:
            a, nd = src.read(1).astype(np.float32), src.nodata
        if a.shape != (height, width):
            raise ValueError(f"{name}: size differs from c2010.tif")
        if nd is not None:
            a[a == np.float32(nd)] = np.nan
        a[(a == -9999) | (a == -32768) | (np.abs(a) > 1e20)] = np.nan
        x = a[valid_mask_2d]
        x[~np.isfinite(x)] = np.nanmedian(x)
        X.append(x)
    return X

def ml_features(cur, prev):
    """cur = map at the start of the period, prev = map 10 years earlier."""
    X = list(ml_variables)
    X += [(cur[valid_mask_2d] == c).astype(np.float32) for c in unique_classes]
    for rad in (1, 3, 8):
        size = 2 * rad + 1
        share = np.maximum(uniform_filter(valid_mask_2d.astype(np.float32), size), 1e-6)
        X += [(uniform_filter(((cur == c) & valid_mask_2d).astype(np.float32), size) / share)[valid_mask_2d]
              for c in unique_classes]
    X += [(prev[valid_mask_2d] == c).astype(np.float32) for c in unique_classes]
    X += [uniform_filter(((prev != cur) & valid_mask_2d).astype(np.float32), 2 * rad + 1)[valid_mask_2d] for rad in (1, 3)]
    return np.stack(X, axis=1)

def ml_probability(cur, prev):
    out = np.zeros((n_classes, height, width), dtype=np.float32)
    p_ = ml_model.predict_proba(ml_features(cur, prev))
    for k, c in enumerate(ml_model.classes_):
        out[int(c)][valid_mask_2d] = p_[:, k]
    return out

if USE_ITERATION and USE_ML:
    from sklearn.ensemble import RandomForestClassifier
    map_1990, map_2000 = read_class_map(c1990), read_class_map(c2000)
    ml_variables = load_ml_variables()
    known = (np.isin(map_1990, unique_classes) & np.isin(map_2000, unique_classes))[valid_mask_2d]
    ml_model = RandomForestClassifier(n_estimators=ML_TREES, min_samples_leaf=5, max_features=0.3,
                                      n_jobs=ML_N_JOBS, random_state=RNG_SEED)
    print("Training the machine learning model on 2000->2010 ...")
    ml_model.fit(ml_features(map_2000, map_1990)[known], lulc_2010[valid_mask_2d][known])
    ml_prob_2010 = ml_probability(lulc_2010.astype(np.int32), map_2000)   # first period, used by every iteration

def matched_potential(cur, params, prob):
    nb = []
    for c in unique_classes:
        m = ((cur == c) & valid_mask_2d).astype(np.float32)
        nb.append(convolve(m, neighborhood_kernel, mode="constant") if params["radius"] == 1
                  else uniform_filter(m, size=2 * params["radius"] + 1, mode="constant"))
    nb = np.stack(nb)
    pot = prob ** params["gamma"] * (1.0 + params["alpha"] * nb)
    if params["beta"] > 0:
        own = np.take_along_axis(nb, np.where(valid_mask_2d, cur, 0)[None], axis=0)[0]
        pot = pot * (1.0 - params["beta"] * own)
    return pot.reshape(n_classes, -1)

def allocate_matched(cur, eligible, demand, params, prob):
    """demand[i, j] = pixels that must change from class i to class j. Best potentials first."""
    pot = matched_potential(cur, params, prob)
    flat = cur.ravel()
    new = flat.copy()
    supply = demand.sum(axis=1)
    px, to, score = [], [], []
    for i in range(n_classes):
        cand = np.flatnonzero(eligible.ravel() & (flat == i))
        k = min(int(supply[i]), cand.size)      # no pair can need more than its k best pixels
        if k <= 0:
            continue
        for j in np.flatnonzero(demand[i] > 0):
            sc = pot[j, cand]
            best = np.argpartition(-sc, k - 1)[:k]
            px.append(cand[best]); to.append(np.full(k, j)); score.append(sc[best])
    if px:
        px, to, score = map(np.concatenate, (px, to, score))
        left, used = demand.copy(), set()
        for o in np.argsort(-score, kind="stable"):
            q, j = int(px[o]), int(to[o])
            i = int(flat[q])
            if left[i, j] > 0 and q not in used:
                new[q] = j
                used.add(q)
                left[i, j] -= 1
    return new.reshape(cur.shape)

def simulate_matched(last_year, params):
    """Returns {year: map}. Every class-to-class transition follows the matrix."""
    P = load_transition_probabilities()
    cur, maps = lulc_2010.astype(np.int32), {}
    prev = map_2000 if USE_ML else None
    for start in range(start_year, last_year, MATRIX_YEARS):
        begin = cur.copy()
        if not USE_ML:
            prob = probability_maps
        elif start == start_year:
            prob = ml_prob_2010
        else:
            prob = ml_probability(begin, prev)
        prev = begin
        n = np.bincount(begin[valid_mask_2d], minlength=n_classes)
        flow = np.stack([round_keep_sum(n[i] * P[i], n[i]) for i in range(n_classes)])
        np.fill_diagonal(flow, 0)
        done = np.zeros_like(flow)
        for step in range(1, MATRIX_YEARS + 1):
            demand = np.rint(flow * step / MATRIX_YEARS).astype(np.int64) - done
            done += demand
            new = allocate_matched(cur, valid_mask_2d & (cur == begin), demand, params, prob)  # one change per pixel per period
            got = np.bincount(new[valid_mask_2d], minlength=n_classes) - np.bincount(cur[valid_mask_2d], minlength=n_classes)
            if not np.array_equal(got, demand.sum(axis=0) - demand.sum(axis=1)):
                print(f"[WARN] {start + step}: allocated pixels differ from the demand")
            cur = new
            maps[start + step] = cur
    return maps

def figure_of_merit(base, actual, sim, area):
    b, a, s = base[area], actual[area], sim[area]
    union = ((b != a) | (b != s)).sum()
    return float(((b != a) & (b != s) & (a == s)).sum() / union) if union else 0.0

def propose_params(rng_, best, it):
    """First half of the iterations: random search. Second half: small steps around the best."""
    if it <= MAX_ITER // 2:
        return {"alpha": float(10 ** (rng_.uniform(-2, 1) if USE_ML else rng_.uniform(-1, 2))), "radius": int(rng_.integers(1, 8)),
                "gamma": float(rng_.uniform(0.2, 3.0)), "beta": float(rng_.uniform(0.0, 1.0))}
    return {"alpha": float(max(best["alpha"], 0.01) * 10 ** rng_.normal(0, 0.2)),
            "radius": int(np.clip(best["radius"] + rng_.integers(-1, 2), 1, 10)),
            "gamma": float(np.clip(best["gamma"] + rng_.normal(0, 0.25), 0.1, 5.0)),
            "beta": float(np.clip(best["beta"] + rng_.normal(0, 0.1), 0.0, 1.0))}

def calibrate():
    """
    Settings are chosen on one part of the area and scored on the other (test) part.
    Report the TEST FoM: the calibration FoM is too optimistic.
    """
    with rasterio.open(c2020) as src:
        actual = src.read(1).astype(np.int32)
    if actual.shape != (height, width):
        raise ValueError("c2020.tif has a different size than c2010.tif")
    base = lulc_2010.astype(np.int32)
    ok = valid_mask_2d & np.isin(actual, unique_classes)
    rng_ = np.random.default_rng(RNG_SEED)
    blocks = rng_.random((height // BLOCK + 1, width // BLOCK + 1)) < 0.5
    in_cal = np.kron(blocks, np.ones((BLOCK, BLOCK), dtype=bool))[:height, :width]
    cal, test = ok & in_cal, ok & ~in_cal

    best, best_fom, best_it, log = dict(DEFAULT_PARAMS), -1.0, 0, []
    for it in range(MAX_ITER + 1):               # iteration 0 = default settings
        params = dict(DEFAULT_PARAMS) if it == 0 else propose_params(rng_, best, it)
        sim = simulate_matched(2020, params)[2020]
        f_cal = figure_of_merit(base, actual, sim, cal)
        log.append({"iteration": it, **params, "FoM_calibration": f_cal,
                    "FoM_test": figure_of_merit(base, actual, sim, test),
                    "FoM_all": figure_of_merit(base, actual, sim, ok),
                    "overall_accuracy": float((sim[ok] == actual[ok]).mean())})
        if f_cal > best_fom:                     # the test part is never used to choose
            best, best_fom, best_it = params, f_cal, it
            print(f"iteration {it}: new best, calibration FoM {f_cal:.4f}")
    pd.DataFrame(log).to_csv(os.path.join(BASE_OUTPUT_DIR, "calibration_log.csv"), index=False)
    print(f"\nBest settings (iteration {best_it} of {it}): {best}")
    print(f"FoM calibration part {best_fom:.4f} | TEST part {log[best_it]['FoM_test']:.4f} "
          f"(default settings {log[0]['FoM_test']:.4f}) | whole area {log[best_it]['FoM_all']:.4f} "
          f"| overall accuracy {log[best_it]['overall_accuracy']:.4f}")
    if best_fom >= TARGET_FOM:
        print(f"Target FoM {TARGET_FOM} reached.")
    else:
        print(f"[WARN] Target FoM {TARGET_FOM} NOT reached. Simulating with the best settings found.")
    return best

if USE_ITERATION:
    calibrated_maps = simulate_matched(end_year, calibrate())

# =============================================================================
# SIMULATION
# =============================================================================
rng = np.random.default_rng(RNG_SEED)
current_lulc = lulc_2010.copy()
current_counts_year = current_counts.copy()

# IMPORTANT: carry must NOT be destroyed when allocation fails
demand_carry = {int(c): 0.0 for c in unique_classes}

for year in range(start_year + 1, end_year + 1):
    print(f"\n==============================")
    print(f"Year {year}")
    t0 = time.time()

    prev = current_lulc.copy()

    land_flat = current_lulc.flatten().copy()
    counts = current_counts_year.copy()

    flat_potential = None
    valid_mask_flat = None
    applied_this_year = 0

    if USE_ITERATION:   # map already allocated with the best settings
        land_flat = calibrated_maps[year].flatten().astype(lulc_2010.dtype)
        counts = {int(c): int(np.sum(calibrated_maps[year][valid_mask_2d] == c)) for c in unique_classes}
        applied_this_year = int(np.sum((calibrated_maps[year] != prev) & valid_mask_2d))

    for it in range(0 if USE_ITERATION else ITERS_PER_YEAR):
        if flat_potential is None or (it % RECOMPUTE_POTENTIAL_EVERY == 0):
            temp_map = land_flat.reshape(height, width)
            flat_potential, valid_mask_flat = compute_flat_potential(temp_map)

        for cls_code in rng.permutation(unique_classes):
            cls_code = int(cls_code)
            speed = float(CLASS_SPEED.get(cls_code, DEFAULT_SPEED))

            delta = (yearly_change_rates[cls_code] * speed) / float(ITERS_PER_YEAR)
            demand_carry[cls_code] += delta

            k_want = int(np.trunc(demand_carry[cls_code]))
            if k_want != 0:
                land_flat, counts, applied = allocate_class(
                    cls_code, k_want, counts, land_flat, flat_potential, valid_mask_flat
                )
                demand_carry[cls_code] -= applied  # subtract ONLY what happened
                applied_this_year += abs(int(applied))

    # force attempts if stuck (still do NOT destroy carry)
    temp_map = land_flat.reshape(height, width)
    flat_potential, valid_mask_flat = compute_flat_potential(temp_map)

    for cls_code in unique_classes:
        cls_code = int(cls_code)
        carry = float(demand_carry[cls_code])

        if carry >= MIN_FORCE_THRESHOLD:
            land_flat, counts, applied = allocate_class(
                cls_code, +1, counts, land_flat, flat_potential, valid_mask_flat
            )
            demand_carry[cls_code] -= applied
            applied_this_year += abs(int(applied))

        elif carry <= -MIN_FORCE_THRESHOLD:
            land_flat, counts, applied = allocate_class(
                cls_code, -1, counts, land_flat, flat_potential, valid_mask_flat
            )
            demand_carry[cls_code] -= applied
            applied_this_year += abs(int(applied))

    current_lulc = land_flat.reshape(height, width)
    current_counts_year = counts.copy()

    changed_pixels = int(np.sum((current_lulc != prev) & valid_mask_2d))
    print(f"[DIAG] pixels changed this year: {changed_pixels} (attempted/applied counter={applied_this_year})")

    # SAVE TIFF
    out_tif = os.path.join(RASTER_OUT_DIR, f"land_use_{year}.tif")
    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": 1,
        "dtype": rasterio.int16,
        "crs": ref_crs,
        "transform": ref_transform,
        "nodata": int(nodata_value)
    }
    with rasterio.open(out_tif, "w", **profile) as dst:
        arr_to_write = np.where(make_nodata_mask(current_lulc, nodata_value), int(nodata_value), current_lulc)
        dst.write(arr_to_write.astype(np.int16), 1)

    # SAVE PNG
    display = current_lulc.astype(np.int32).copy()
    display[make_nodata_mask(display, nodata_value)] = n_classes
    out_png = os.path.join(PNG_OUT_DIR, f"land_use_{year}.png")

    plt.figure(figsize=(12, 10))
    im = plt.imshow(display, cmap=cmap, norm=norm, interpolation="nearest")
    cbar = plt.colorbar(im, ticks=ticks, orientation="horizontal", fraction=0.05, pad=0.05)
    cbar.set_label("Class")
    cbar.set_ticklabels(land_use_classes)
    for lab in cbar.ax.get_xticklabels():
        lab.set_rotation(45)
        lab.set_fontsize(8)
    plt.title(f"Predicted Land Use {year} - Krkonoše Protected Area", pad=20)
    plt.axis("on")
    plt.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close()

    carry_sorted = sorted([(k, float(v)) for k, v in demand_carry.items()],
                          key=lambda x: abs(x[1]), reverse=True)[:5]
    print("[DIAG] top carry (abs):", [(k, round(v, 3)) for k, v in carry_sorted])

    print("[OK] TIFF:", out_tif)
    print("[OK] PNG :", out_png)
    print("[OK] Time:", round(time.time() - t0, 2), "sec")
    print("[OK] Counts:", current_counts_year)

print("\nYearly land use simulation completed.")

# =============================================================================
# VIDEO (optional)
# =============================================================================
output_video = os.path.join(VIDEO_OUT_DIR, "land_use_timelapse.mp4")
frame_rate = 1
frame_size = (1200, 1500)

image_files = sorted(glob.glob(os.path.join(PNG_OUT_DIR, "land_use_*.png")))
if cv2 is None:
    print("[INFO] OpenCV (cv2) not installed -> video skipped.")
elif not image_files:
    print("[WARN] No PNGs found for video.")
else:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(output_video, fourcc, frame_rate, frame_size)
    for fp in image_files:
        img = cv2.imread(fp)
        if img is None:
            print(f"[WARN] Could not read {fp}, skipping...")
            continue
        img = cv2.resize(img, frame_size)
        vw.write(img)
    vw.release()
    print("[OK] Video saved:", output_video)
