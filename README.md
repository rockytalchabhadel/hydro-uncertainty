# Hydrologic Projections: Climate Forcing, Uncertainty Quantification & Plotting (`hydro-uncertainty`)

A clean, modular, end-to-end Python pipeline for **CMIP6 climate forcing preparation**, **uncertainty quantification**, and **publication-grade visualization** of multi-model hydrologic climate projections.

## Features

1. **Climate Data Preparation (`hydro_uq.climate`)** — End-to-end SWAT climate forcing generation and bias correction:
   - **NASA NEX-GDDP-CMIP6 Downloader** (`climate/cmip6_download.py`): Downloads daily precipitation (`pr`, converted to mm/day) and min/max temperature (`tasmax`, `tasmin`, converted to °C) from Google Earth Engine (`NASA/GDDP-CMIP6`) across 30 CMIP6 GCMs and SSP scenarios (`ssp245`, `ssp585`), stitching historical (1981–2014) and future (2015–2100) periods at station coordinates read from SWAT `pcp1.pcp` / `tmp1.tmp` template headers.
   - **Unified SWAT Bias Correction** (`climate/bias_correction.py`): Bias-corrects SWAT-format `.pcp` and `.tmp` ensembles against observed station files using **Monthly Linear Scaling** (`monthly_ls`), **Pentad (5-day) Linear Scaling** (`pentad_ls`), **Empirical Quantile Mapping** (`qm`, with wet-day frequency adjustment and non-clamping linear tail extrapolation), and **Hybrid Empirical Quantile Mapping for Extremes** (`eqm_lin`, Holthuijzen et al., 2022; Rahimi, Talchabhadel et al., 2024, *Earth's Future*, `10.1029/2024EF004531`), with automatic station-count detection, `--qm-scope {monthly,overall}`, and JSON/YAML configuration support.

2. **SWAT Output Binding (`hydro_uq.swat_binder`)** — After SWAT simulations complete across GCMs, SSPs, bias-correction methods, and hydrologic model parameterizations, binds all daily `.rch` files in parallel into a single combined `mega_data.parquet` (and chunked `mega_data.csv`) ready for uncertainty quantification and plotting.

3. **Uncertainty Quantification (`hydro_uq.uq`)** — Loads the combined ensemble file once and shares consistent multi-scale aggregations (`monthly_mean`, `monthly_max`, `seasonal_mean`, `seasonal_max`, `annual_mean`, `annual_max`, `doy`) across three complementary methods:
   - **Hierarchical Variance Decomposition** (`uq/hierarchical.py`): Functional ANOVA / HDMR weighted variance decomposition computing main effects (`SSP`, `CM`, `BC`, `HM`), 2-way / 3-way / 4-way interactions, and unexplained residual variance.
   - **Random Forest** (`uq/random_forest.py`): Trajectory-grouped cross-validated $R^2$ (`--cv-strategy trajectory` by default, preventing the same simulation trajectory from spanning train and test folds), grouped impurity-based factor importances, and optional TreeSHAP 2-way / 3-way / 4-way interaction decomposition (`--compute-shap`).
   - **GAM Spline Ridge** (`uq/gam_spline.py`): Regularized additive categorical + optional cubic B-spline (`--include-year`) Ridge regression with trajectory-grouped cross-validated $R^2$ and model-agnostic grouped permutation decomposition for main effects and interaction residuals.

4. **Plotting (`hydro_uq.plotting`)**:
   - **Uncertainty Quantification Figures**:
     - Cross-scale summary comparison (`summary_comparison.png`): total explained variance / CV $R^2$ (top) and normalized factor + interaction composition (bottom) across Hierarchical, Random Forest, and GAM Spline.
     - Temporal evolution comparisons (`comparison_*.png`): 2×2 panels comparing Hierarchical, Random Forest, and GAM Spline across monthly, seasonal, annual, and day-of-year scales (both mean and extreme/max).
   - **Hydrologic Projection Diagnostics**:
     - Annual percentile & extreme trajectories (`*_ssp_comparison.png`, `*_bc_breakdown.png`) with 5th–95th percentile uncertainty ribbons (Historical vs. SSP2-4.5 / SSP5-8.5, overall and by bias-correction method).
     - Monthly climatology & % change from historical (`Monthly_*.png`) with ensemble IQR shading and error bars across Historical (1985–2014), Near-Future (2031–2060), and Far-Future (2061–2090).
     - Percentile bar + annual metric KDE distributions (`Percentiles_CDF_comparison.png`), plus multi-watershed comparisons (`plot-multi-area`).
     - Flow Duration Curves (`Flow_duration_curve_*.png`) by bias-correction method with CM/HM ensemble median and IQR spread.
     - Optional geospatial study-area watershed & river map (`study_area_plot.png`).

---

## Repository Structure

```text
hydro-uncertainty/
├── pyproject.toml              # Package metadata, dependencies, and `hydro-uq` CLI entry point
├── requirements.txt            # Pip requirements file
├── run_pipeline.py             # Zero-install convenience CLI runner
├── README.md
├── LICENSE
├── src/
│   └── hydro_uq/
│       ├── config.py           # Shared constants, palettes, and UQ/Plot dataclasses
│       ├── data.py             # Parquet/CSV column-projected loader & scale aggregation
│       ├── swat_binder.py      # SWAT .rch output binder -> mega_data.parquet / .csv
│       ├── pipeline.py         # Connected end-to-end UQ + plotting orchestrator
│       ├── cli.py              # `hydro-uq` CLI (`download-cmip6`, `bias-correct`, `bind-swat`, `run`, `uq`, `plot`, `plot-multi-area`)
│       ├── climate/
│       │   ├── cmip6_download.py   # NASA/GDDP-CMIP6 GEE downloader -> SWAT .pcp / .tmp
│       │   └── bias_correction.py  # Unified SWAT bias correction (monthly_ls, pentad_ls, qm, eqm_lin)
│       ├── uq/
│       │   ├── hierarchical.py # Hierarchical (HDMR/Sobol-style) variance decomposition
│       │   ├── random_forest.py# Random Forest CV R^2, importance, optional TreeSHAP
│       │   ├── gam_spline.py   # GAM Spline Ridge CV R^2 & grouped permutation decomposition
│       │   ├── nonlinear_common.py
│       │   └── runner.py       # Unified UQ orchestrator
│       └── plotting/
│           ├── style.py        # Shared Matplotlib/Seaborn theming & palettes
│           ├── uq_summary.py   # Multi-scale UQ summary bar comparison
│           ├── uq_temporal.py  # Temporal UQ evolution comparisons (2x2)
│           ├── projections.py  # Annual SSP & BC trajectory ribbons
│           ├── monthly.py      # Monthly climatology & % change bars
│           ├── distributions.py# Percentile bars + annual metric KDEs (single & multi-basin)
│           ├── fdc.py          # Flow Duration Curves by BC method
│           ├── study_area.py   # Optional GeoPandas/OSM watershed map
│           └── runner.py       # Unified plotting orchestrator
└── tests/
    ├── test_climate.py         # CMIP6 download & unified bias-correction unit tests
    └── test_pipeline.py        # End-to-end UQ & plotting automated test suite
```

---

## Input File Schema

Provide a combined daily hydrologic ensemble file in `.parquet` (recommended) or `.csv` format containing:

| Column | Required | Description | Example Values |
| :--- | :---: | :--- | :--- |
| `date` | Yes | Daily timestamp (`YYYY-MM-DD`) | `1985-01-01` .. `2100-12-31` |
| `SSP` | Yes* | Shared Socioeconomic Pathway | `ssp245`, `ssp585` |
| `CM` | Yes* | Climate Model (GCM) | `ACCESS-CM2`, `GFDL-ESM4`, ... |
| `BC` (or `scenario`) | Yes* | Bias-Correction / Downscaling method | `NEX-GDDP-CMIP6`, `LS_monthly`, `LS_pentad`, `QM` |
| `HM` | Optional | Hydrologic Model / parameterization | `HM0`, `HM1`, `HM2` |
| `Q*` (e.g., `Q`, `Q1`, `Q8`, `Q11`) | Yes | One or more daily streamflow columns (m³/s) | `12.45` |

*\*At least one uncertainty factor column (`SSP`, `CM`, `BC`/`scenario`, `HM`) is required; all present columns are automatically detected. Whenever a single subbasin flow column (such as `Q1`, `Q8`, `Q11`, etc.) is loaded from Parquet or CSV, it is automatically normalized to `Q` for all UQ tables and figure filenames.*

---

## Installation

```bash
# Clone the repository
git clone https://github.com/rockytalchabhadel/hydro-uncertainty.git
cd hydro-uncertainty

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install core package in editable mode
pip install -e .

# Optional extras:
# pip install -e ".[climate]" # Google Earth Engine API (`download-cmip6`) + PyYAML configs
# pip install -e ".[shap]"    # TreeSHAP interaction extraction for Random Forest
# pip install -e ".[geo]"     # Study-area watershed maps (geopandas + contextily)
# pip install -e ".[all]"     # Everything including pytest
```

---

## Quickstart

### 0. Download CMIP6 Data & Run Unified Bias Correction (SWAT Forcing Prep)

Download NASA NEX-GDDP-CMIP6 daily precipitation and temperature from Google Earth Engine using your SWAT station template files (`pcp1.pcp`, `tmp1.tmp`):

```bash
hydro-uq download-cmip6 \
  --template-pcp path/to/pcp1.pcp \
  --template-tmp path/to/tmp1.tmp \
  --output-dir GDDP_CMIP6_PCP_TMP \
  --scenarios ssp245 ssp585
```

*(Pass `--models ACCESS-CM2 GFDL-ESM4` to download a subset, `--ee-project YOUR_PROJECT` if required by your Earth Engine account, or `--skip-existing` to resume an interrupted run.)*

Apply unified bias correction (`monthly_ls`, `pentad_ls`, `qm`, `eqm_lin`, or `all`) to the downloaded `.pcp` and `.tmp` files:

```bash
# Run all 4 bias-correction methods for both precip and temp
hydro-uq bias-correct \
  --variable both \
  --method all \
  --input-dir GDDP_CMIP6_PCP_TMP \
  --obs-pcp path/to/pcp1.pcp \
  --obs-tmp path/to/tmp1.tmp

# Or run EQM-LIN alone (auto 5-fold CV Q_thresh, or fixed --eqmlin-qthresh 0.90)
hydro-uq bias-correct --variable both --method eqm_lin --qm-scope monthly

# Or generate and use a JSON/YAML config file
hydro-uq bias-correct --write-config-template bias_config.json
hydro-uq bias-correct --config bias_config.json
```

Outputs are written to `<input-dir>_corrected` (Monthly LS), `<input-dir>_corrected_pentad` (Pentad LS), `<input-dir>_corrected_QM` (Empirical QM with wet-day frequency adjustment), and `<input-dir>_corrected_EQMLIN` (EQM-LIN), or inside a custom parent directory if `--output-dir` is provided.

### 1. Bind SWAT Simulation Outputs (`*.rch` -> `mega_data.parquet`)

Once your SWAT models have been simulated for each climate model, SSP, bias-correction method, and hydrologic parameterization (`<HM>_<CM>_<SSP>.rch` under `output/<BC>/` or `<BC>/`), combine the daily reach outflows into a single ensemble Parquet/CSV file:

```bash
hydro-uq bind-swat \
  --reaches 8 \
  --input-dir path/to/swat_project \
  --output-dir swat_binded_results
```

*(Pass multiple reach IDs with `--reaches 1 8 11`, customize folder-to-label mappings with `--bc-map FOLDER=LABEL ...`, or add `--no-csv` to write only `mega_data.parquet`.)*

### 2. Run the Full Connected Pipeline (UQ + All Plots)

Once you have your combined parquet file (e.g. `mega_data.parquet`):

```bash
hydro-uq run \
  --input path/to/mega_data.parquet \
  --output-dir results/Upper_Pearl \
  --station-name "Upper Pearl River"
```

Or without installing the package:

```bash
python run_pipeline.py run \
  --input path/to/mega_data.parquet \
  --output-dir results/Upper_Pearl \
  --station-name "Upper Pearl River"
```

Enable optional TreeSHAP interactions for Random Forest with `--compute-shap` (note: TreeSHAP is computationally intensive on large ensembles):

```bash
hydro-uq run \
  --input path/to/mega_data.parquet \
  --output-dir results/Upper_Pearl \
  --compute-shap --shap-sample-size 200
```

### 3. Run Uncertainty Quantification Only

```bash
hydro-uq uq \
  --input path/to/mega_data.parquet \
  --output-dir results/Upper_Pearl/uq \
  --methods hierarchical random_forest gam_spline \
  --cv-strategy trajectory \
  --scales monthly_mean monthly_max seasonal_mean seasonal_max annual_mean annual_max doy
```

Available `--cv-strategy` options: `trajectory` (default, groups by full `(SSP, CM, BC, HM)` simulation run), `forcing` (`(SSP, CM, BC)`), `climate` (`(SSP, CM)`), `year_block` (contiguous multi-year blocks on monthly/seasonal scales, falling back to `trajectory` on annual/DOY), and `kfold` (legacy row-level random K-fold).

### 4. Run Plotting Only (from Existing UQ CSVs and/or Parquet)

```bash
hydro-uq plot \
  --input path/to/mega_data.parquet \
  --uq-dir results/Upper_Pearl/uq \
  --output-dir results/Upper_Pearl/figures \
  --plots uq projections monthly distributions fdc \
  --station-name "Upper Pearl River"
```

### 5. Multi-Watershed Comparison Plots

```bash
hydro-uq plot-multi-area \
  --areas \
    "Navasota=path/to/Navasota/mega_data.parquet" \
    "Upper Pearl=path/to/Upper_Pearl/mega_data.parquet" \
    "Double Bridges=path/to/Double_Bridges/mega_data.parquet" \
  --output-dir results/multi_area
```

---

## Output Directory Layout

```text
results/Upper_Pearl/
├── uq/
│   ├── hierarchical_uncertainty_all_scales.csv
│   ├── nonlinear_model_cv_by_unit.csv
│   ├── nonlinear_model_cv_summary.csv
│   ├── nonlinear_importance_by_unit.csv
│   └── nonlinear_interactions_by_unit.csv
└── figures/
    ├── uq/
    │   ├── summary_comparison.png
    │   ├── comparison_Monthly_mean.png
    │   ├── comparison_Monthly_max.png
    │   ├── comparison_Seasonal_mean.png
    │   ├── comparison_Seasonal_max.png
    │   ├── comparison_Annual_mean.png
    │   ├── comparison_Annual_max.png
    │   └── comparison_DOY_mean.png
    └── projections/
        ├── Q_q99_ssp_comparison.png
        ├── Q_q99_bc_breakdown.png
        ├── Q_q95_ssp_comparison.png
        ├── Q_q95_bc_breakdown.png
        ├── Q_q50_ssp_comparison.png
        ├── Q_q50_bc_breakdown.png
        ├── Q_max_ssp_comparison.png
        ├── Q_max_bc_breakdown.png
        ├── Monthly_median_Q.png
        ├── Monthly_p95_Q.png
        ├── Monthly_p99_Q.png
        ├── Monthly_max_Q.png
        ├── Percentiles_CDF_comparison.png
        └── Flow_duration_curve_Q.png
```

---

## Running Tests

```bash
pytest -v
# or without pytest:
python -m unittest discover -s tests -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
