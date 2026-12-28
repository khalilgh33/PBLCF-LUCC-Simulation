# 🌍 PBLCF: Python-Based Land Use / Land Cover Framework

PBLCF is a Python-based framework for simulating Land Use/Land Cover (LULC) change. It combines Random Forest (RF) modelling with Markov chains and Cellular Automata (CA–Markov) spatial allocation.

The framework learns from past LULC maps and driving factors, estimates future land demand, and produces a simulated LULC map for every year up to the target year, e.g. 2050.

You can use PBLCF in two ways. Both follow the same workflow:

| | 🧩 QGIS plugin | 🐍 Python scripts |
|---|---|---|
| **Best for** | Working with windows and buttons, no coding | Editing the code and controlling every step |
| **Get it** | [`pblcf.zip`](pblcf.zip) | Scripts `00` to `06` in this repository |
| **Instructions** | [QGIS Plugin](#-qgis-plugin)  | [Python Scripts](#-python-scripts) |

📄 **User guide:** [step-by-step PDF](PBLCF_User_Guide.pdf) for the scripts and the plugin

📦 **Sample data:** https://doi.org/10.5281/zenodo.25689168

## 🎥 Video Tutorial

For more information and a step-by-step demonstration,
please watch the following video:

[![YouTube](https://img.shields.io/badge/YouTube-Watch%20Tutorial-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/6nzDQ-GJni4)
---

## 🔍 Overview

PBLCF has three main modelling components:

1. **Demand estimation**: a Markov chain estimates how many pixels of each class are expected in the future. To make a new scenario, change the transition matrix or the pixel counts manually (see [Scenarios](#-scenarios)).
2. **Transition potential modelling**: Random Forest learns where each class is likely to appear, from historical changes and driving factors.
3. **Spatial allocation**: the expected changes are placed on the map, using the predicted probabilities and neighborhood effects.

---

## ⚙️ Features

* Hybrid **RF + CA–Markov** workflow
* Yearly, pixel-level simulation
* Automatic calibration of the allocation, scored on a separate test part of the area
* Three simulation methods (see [Simulation methods](#-simulation-methods))
* Environmental and socio-economic driving factors
* Driver importance with SHAP
* Accuracy assessment and change-based validation
* QGIS plugin with scenario editing

---

## 📊 Input Data

| Input | Description |
|---|---|
| **LULC map 1** | Start of the training period, e.g. 2000 |
| **LULC map 2** | End of the training period and start of the simulation, e.g. 2010 |
| **LULC map 3** | Observed map for calibration and validation, e.g. 2020 |
| **Earlier LULC map** | e.g. 1990. Optional in the plugin; needed by the machine learning method of the scripts |
| **Driving factors** | GeoTIFF rasters: DEM, slope, aspect, distance to roads and rivers, climate, population, etc. |

All LULC maps must use the same class codes.

---

## 📦 Sample Data

You can test PBLCF with the sample dataset of the Krkonoše Mountains, Czechia:

**https://doi.org/10.5281/zenodo.25689168**

It contains LULC maps with 6 classes and 14 driving factors as GeoTIFF files (30 m, EPSG:32633). All rasters are already aligned, so you can skip the alignment step.

1. Download `Data_sample.zip` from Zenodo and extract it.
2. **Plugin:** select the maps of 2000, 2010 and 2020 and the folder with the driving factors on the **Inputs** tab.
3. **Scripts:** enter the paths of the extracted files at the top of each script.

---

## 🧩 QGIS Plugin

The plugin runs the whole PBLCF workflow inside QGIS. It works in **QGIS 3.22 or later and QGIS 4** (tested in 3.40 and 4.2 on Windows).

### Installation

1. Download [`pblcf.zip`](pblcf.zip). Do not extract it.
2. In QGIS, open **Plugins → Manage and Install Plugins → Install from ZIP** and select the file.
3. Open the plugin from **Raster → PBLCF** or from the toolbar. If you do not see it, tick **PBLCF** under **Plugins → Manage and Install Plugins → Installed**.

The plugin needs `scikit-learn`. If it is missing, close QGIS, open the **OSGeo4W Shell** of your QGIS version and run:

```bash
python -m pip install --user scikit-learn
```

The package `shap` is optional. Without it, the plugin reports permutation importance instead of SHAP values.

### Quick start

1. On the **Inputs** tab, choose:
   * three classification maps, e.g. 2000, 2010 and 2020
   * the folder with the driving factors
   * the folder for all results
2. Check the year of each map and the class names.
3. Set the target year on the **Demand** tab.
4. Click **Run all steps**, or run each tab separately.

Maps 1 and 2 train the model. The simulation starts from map 2, and map 3 is used for calibration and validation. All rasters are fitted to the grid of map 2 automatically.

The main results are added to the QGIS map. Running a step again replaces its earlier results. The settings are saved in the output folder as `pblcf_project.json`; use **Open project** to load them again.

### Tabs

| Tab | What it does | Result folder |
|---|---|---|
| **1 Inputs** | Selects the data; can save the aligned rasters | `00_aligned` |
| **2 Classes** | Class names, colors and model type | – |
| **3 Demand** | Markov demand, with two editable scenario tables: transition probabilities and number of pixels per year | `01_demand` |
| **4 Correlation** | Pearson correlation of the driving factors, shown as a table | `02_correlation` |
| **5 Transition potential** | RF models for gain and loss of every class, or presence when a class has too little gain: probability maps, accuracy, ROC curves with AUC, driver importance | `03_transition_potential` |
| **6 Simulation** | Speed and protection of each class, calibration, yearly LULC maps, pictures and GIF animation | `04_simulation/<method>` |
| **7 Validation** | Accuracy, disagreement, Figure of Merit and spatial error map | `05_validation/<method>` |
| **Results** | Preview of all figures and files | – |

To simulate alternative futures, see [Scenarios](#-scenarios).

---

## 🐍 Python Scripts

The scripts run the same workflow step by step. For the settings of every script, see the [user guide (PDF)](PBLCF_User_Guide.pdf).

### Requirements

```bash
pip install numpy pandas scipy matplotlib rasterio scikit-learn shap plotly opencv-python
```

`opencv-python` is only needed for the optional video, and `plotly` only for the Sankey diagram.

### How to run

Set the input and output paths, class codes and years at the top of each script. Then run the scripts in this order:

```bash
python "00-align_rasters.py"
python "01-count_pixel.py"
python "02-corrolation.py"
python "03-probabilitymappingPlus_accuracy_RF_2000_to_2010+roc+importance+beezewarm"
python "04- Allocation_2010to2050_new+iteraion"
python "05-Accuracy_Simulation_model.py"
python "06-snaky_graph.py"
```

> ⚠️ Use the same class codes in all scripts. In script 01, make sure the two maps match the period in the file names, because script 04 reads its transition matrix from these CSV files (`out_dir` in script 01 = `csv_dir` in script 04).

### Step 00: Raster alignment

**Script:** `00-align_rasters.py`

Aligns all rasters to one reference grid: CRS, resolution, extent, size and pixel position.

**Output:** aligned LULC and driving factor rasters

### Step 01: Pixel statistics and Markov demand

**Script:** `01-count_pixel.py`

* Counts the pixels of each class and the observed changes
* Builds the transition matrix as pixel counts, ratios and area
* Projects the future demand with a Markov chain, e.g. for 2050

**Output:** folder of CSV files with class counts, transition matrices and future demand

### Step 02: Correlation of the driving factors

**Script:** `02-corrolation.py`

* Reads all driving factors and removes NoData pixels
* Computes the Pearson correlation matrix

**Output:** correlation matrix (CSV and figure) and list of variable names

### Step 03: Transition potential modelling

**Script:** `03-probabilitymappingPlus_accuracy_RF_2000_to_2010+roc+importance+beezewarm`

* Trains one Random Forest per class
* **Gain models** learn where a class appeared between the two maps
* **Presence models** learn where a class exists; they are used for stable classes with few new pixels, e.g. buildings
* Evaluates each model on held-out samples: accuracy, precision, recall and F1-score
* Explains the driving factors with SHAP

**Output:** probability maps, accuracy table, SHAP importance and beeswarm plots

### Step 04: Spatial allocation

**Script:** `04- Allocation_2010to2050_new+iteraion`

This is the main simulation engine. It searches for the best allocation settings with the observed map, then simulates every year up to the target year.

| Setting | Meaning |
|---|---|
| `USE_ITERATION` | `True`: calibrated allocation. `False`: CA with class speed and protection |
| `USE_ML` | `True`: machine learning method. `False`: probability maps of Step 03 |
| `MAX_ITER` | Number of settings to try during the calibration |
| `NB_ALPHA` | Neighborhood influence (not used by the machine learning method) |
| `CLASS_SPEED` | Speed of change of each class * |
| `FROM_PROTECT` | Resistance of a class to being converted * |
| `TO_PROTECT` | Resistance to expansion into a class * |

\* Only used when `USE_ITERATION = False`.

**Output:** yearly LULC maps (GeoTIFF and PNG), calibration log and optional video

### Step 05: Model validation

**Script:** `05-Accuracy_Simulation_model.py`

Compares the simulated map with the observed map:

* Confusion matrix, Overall Accuracy and Kappa
* Precision, recall and F1-score of each class
* Quantity and allocation disagreement
* Figure of Merit, which measures the simulated change only

**Output:** CSV reports, confusion matrix plots and spatial error maps

### Step 06: Sankey diagram

**Script:** `06-snaky_graph.py`

Shows the flows between LULC classes over time, from the observed maps to the simulated map.

**Output:** interactive HTML diagram

---

## 🧠 Simulation Methods

The plugin and the scripts offer the same three methods:

| Method | How it works | Reaches the Markov demand |
|---|---|---|
| **Machine learning + calibrated allocation** | RF predicts the next class of each pixel from the drivers, its current class and its surroundings. It predicts again after every Markov step. | Yes |
| **Transition potential maps + calibrated allocation** | Uses the probability maps of the transition potential step. | Yes |
| **CA with speed and protection** | Uses class speed and protection rules set by the user. | Not necessarily |

During calibration, the area is divided into blocks. One part is used to choose the settings and the other part to test them. **Report the test Figure of Merit**, because the calibration value is too optimistic.

---

## 🔮 Scenarios

By default, the simulation continues the changes observed between map 1 and map 2. To make a new scenario, such as forest protection or urban growth, change the demand values manually.

**In the QGIS plugin**

1. Run the **Demand** tab.
2. Choose one of the two tables:
   * **Transition probabilities:** tick **Use this edited table as scenario** and change the probabilities.
   * **Number of pixels per year:** tick **Use the edited pixel numbers as scenario** and type a new number, or a change such as `+500` or `-500`. Edited numbers are kept exactly. The years before and after follow smoothly, and the other classes share the rest, because the total area cannot change.
3. Run the demand again, check the expected pixel counts, and then run the simulation.

The plugin calculates the demand from the maps every time, so editing the CSV files in `01_demand` has no effect. Edit the table on the **Demand** tab instead. Use a new output folder for each scenario to keep all results.

**In the Python scripts**

1. Run script 01, then make a copy of its results folder for your scenario.
2. Change the values that your simulation method uses:

| Method in script 04 | CSV file to edit | Values to change |
|---|---|---|
| Machine learning or probability maps (`USE_ITERATION = True`) | `transition_counts_2000_2010.csv` | Pixels that change from one class (row) to another (column) |
| CA with speed and protection (`USE_ITERATION = False`) | `class_counts_2000_2010_2050.csv` | Column `expected_count_2050_(Markov)` |

3. Enter the path of the copied folder as `csv_dir` in script 04 and run it. Move or rename the earlier results first, because each run overwrites them.

**Example:** to protect forest, reduce the values from Forest to the other classes and add the same amount to Forest → Forest.

The two calibrated methods reach the edited pixel numbers exactly. **CA with speed and protection** only moves towards them. Calibration does not use the edited pixel numbers.

> ⚠️ Calibrate and validate the model with the original matrix. A scenario describes a possible future, so it should not be compared with the observed map. For the scenario run, switch the calibration off and enter the best settings of the original run: in the plugin, untick **Find the best settings with map 3**; in script 04, enter them in `DEFAULT_PARAMS` and set `MAX_ITER = 0`.

---

## 📚 Reference

If you use PBLCF, please cite:

* Gholamnia et al. (2026). Comparative evaluation of DYNA-CLUE and a python-based machine learning framework for long-term land-use and land-cover simulation. *Environmental Modelling & Software*. https://doi.org/10.1016/j.envsoft.2026.107032
* Gholamnia et al. (2026). Multi-scenario machine learning–driven LUCC simulation and InVEST-based carbon sequestration assessment: A case study of metropolitan Prague, Czech Republic. *Environmental and Sustainability Indicators*. https://doi.org/10.1016/j.indic.2026.101470
* Gholamnia et al. (2026). Integrating big Earth data and explainable machine learning to evaluate sustainable urban and regional land futures to 2050. *International Journal of Digital Earth*. https://doi.org/10.1080/17538947.2026.2781712

If you use the sample data, please also cite:

Gholamnia, K. (2026). *PBLCF Sample Dataset* (Version 1.0.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25689168

---

## 💬 Support

Please report problems and ideas on the [Issues page](https://github.com/khalilgh33/PBLCF-LUCC-Simulation/issues).

The QGIS plugin is released under the GNU General Public License v2 (see `LICENSE` inside `pblcf.zip`).


