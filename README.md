# PBLCF plugin for QGIS

Works in QGIS 3.22 or later and QGIS 4. Tested in 3.40.2 and 4.2.3 on Windows.

## Install

1. In QGIS: **Plugins > Manage and Install Plugins > Install from ZIP**, choose `pblcf.zip`.
2. If the plugin is not in the toolbar, tick it under *Installed*. Experimental plugins must be allowed in *Settings*.
3. Open it from the toolbar or from **Raster > PBLCF**.

The plugin needs `scikit-learn`. If it is missing, close QGIS, open the *OSGeo4W Shell* of that QGIS version and run:

    python -m pip install --user scikit-learn

`shap` is optional (beeswarm plots). Without it the plugin uses permutation importance.

## Inputs

| Input | Meaning |
|---|---|
| Map 1, 2, 3 | Classification maps, e.g. 2000, 2010, 2020. The year is read from the file name; check it. |
| Drivers folder | Every `.tif` in the folder is listed. Untick the ones you do not want. |
| Output folder | All results are saved here. |

Maps 1 and 2 train the model, the simulation starts from map 2, and map 3 is used for calibration and validation.
An earlier map (e.g. 1990) is optional. All rasters are fitted to the grid of map 2 automatically.
## Data sample:
https://doi.org/10.5281/zenodo.25689168
## Steps

| Tab | Result folder |
|---|---|
| 1 Inputs (save aligned rasters, optional) | `00_aligned` |
| 3 Demand: Markov matrix, demand per year, editable scenario table | `01_demand` |
| 4 Correlation of the drivers | `02_correlation` |
| 5 Transition potential: Random Forest, ROC-AUC, importance | `03_transition_potential` |
| 6 Simulation: one map per year, pictures, GIF | `04_simulation/<method>` |
| 7 Validation: accuracy, Kappa, F1, disagreement, Figure of Merit, error map | `05_validation/<method>` |

**Run all steps** does everything from demand to validation. Running a step again replaces its earlier results.
The settings are saved in the output folder as `pblcf_project.json`; use *Open project* to load them again.

## Simulation methods

- **Machine learning + calibrated allocation**: Random Forest predicts the next class of each pixel. Pixels change exactly as the Markov demand asks.
- **Transition potential maps + calibrated allocation**: the same allocation with the maps of tab 5.
- **CA with speed and protection**: uses `CLASS_SPEED`, `FROM_PROTECT` and `TO_PROTECT` (tab 2). Class totals do not have to reach the Markov demand.

Calibration chooses the settings on one half of the area (blocks) and scores them on the other half.
Report the **TEST** Figure of Merit from the log, not the calibration value.
