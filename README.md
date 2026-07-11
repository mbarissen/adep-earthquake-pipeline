# ADEP: Earthquake Feature Engineering, Visualization & Magnitude Prediction

Pipeline for processing earthquake catalogs from the Marmara region and the
North Anatolian Fault Zone (NAFZ), enriching them with seismological,
crustal, and fault-proximity features, and benchmarking classical ML and
deep learning models for earthquake magnitude prediction.

Developed as part of the **Active Deformation & Earthquake Processes
(ADEP)** project.

## Pipeline overview

The pipeline runs in three stages, reflected in the folder structure and
file numbering (`1x` = data processing, `2x` = visualization, `3x` = training):

```
                 ┌─────────────────────────┐
 NAFZ.csv   ───▶ │ 01  Feature engineering │ ───▶ K_Encoded_data.csv
                 └─────────────────────────┘      K_Encoded_cleaned.csv
                              │
                              ▼
 crus_th.csv ───▶ 11  Add crustal thickness  ───▶ K_Encoded_with_crustal.csv
                              │
                              ▼
 fault_data.txt ▶ 12  Add fault proximity ▶ K_Encoded_with_crustal_and_fault.csv
                              │
                              ▼
                     13  Descriptive statistics ─▶ summary_statistics_selected.csv
                              │
              ┌───────────────┼───────────────────────┐
              ▼                                        ▼
   src/visualization/20-27                   src/training/30, 31
   (time series, maps, animations)     (deep learning & classical ML benchmarks,
                                         both trained on identical feature sets
                                         via src/training/feature_sets.py)
```

Every script in `src/visualization/` and `src/training/` reads
`K_Encoded_with_crustal_and_fault.csv` (or an earlier intermediate file) and
can be run independently once the data-processing stage has produced it.

## Repository structure

```
├── src/
│   ├── data_processing/
│   │   ├── 01_feature_engineering_pipeline.py
│   │   ├── 11_add_crustal_thickness_features.py
│   │   ├── 12_add_fault_proximity_features.py
│   │   └── 13_dataset_descriptive_statistics.py
│   ├── visualization/
│   │   ├── 20_temporal_fault_distance_trends.py
│   │   ├── 21_crustal_structure_visualization_suite.py
│   │   ├── 22_fault_earthquake_distance_statistics_and_maps.py
│   │   ├── 23_integrated_earthquake_timeseries_analysis.py
│   │   ├── 24_seismic_parameters_timeseries_from_csv.py
│   │   ├── 25_spatiotemporal_animation_kahramanmaras.py
│   │   ├── 26_spatiotemporal_animation_nafz.py
│   │   └── 27_spatiotemporal_migration_latlon.py
│   └── training/
│       ├── feature_sets.py                          # shared by 30 & 31
│       ├── 30_train_dl_timeaware_magnitude_pipeline.py
│       └── 31_classic_ml_timeaware_benchmark.py
├── data/                # put input CSVs/TXT here (gitignored except faults file)
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`xgboost` and `lightgbm` are optional for `31_classic_ml_timeaware_benchmark.py`;
the script skips those models gracefully if they aren't installed.
Cartopy may require additional system-level GEOS/PROJ libraries depending on
your OS -- see the [Cartopy installation guide](https://scitools.org.uk/cartopy/docs/latest/installing.html)
if `pip install cartopy` fails.

## Input data

Place these files in `data/` (or pass a path via each script's `--*-file` /
`--*-path` argument):

| File | Description |
|---|---|
| `NAFZ.csv` | Raw earthquake catalog (Date, Latitude, Longitude, Depth, Magnitude, Type) |
| `crus_th.csv` | Crustal thickness grid (Latitude, Longitude, H_CA) |
| `fault_data.txt` | Active fault traces, GMT-style lon/lat polylines |
| `NAFZ_Paleo.csv` | Used only by `27_spatiotemporal_migration_latlon.py` |

These are not included in this repository (see `.gitignore`) -- request them
from the project maintainer or supply your own catalog with matching columns.

## Running the pipeline

```bash
# 1) Data processing (run in order; each stage's output feeds the next)
cd src/data_processing
python 01_feature_engineering_pipeline.py
python 11_add_crustal_thickness_features.py
python 12_add_fault_proximity_features.py
python 13_dataset_descriptive_statistics.py

# 2) Visualization (each script is independent; run any subset)
cd ../visualization
python 20_temporal_fault_distance_trends.py
# ... etc.

# 3) Training (independent; both read the same DP output)
cd ../training
python 31_classic_ml_timeaware_benchmark.py
python 30_train_dl_timeaware_magnitude_pipeline.py   # requires TensorFlow + GPU recommended
```

Every script accepts `--help` for its full list of configurable paths and
parameters (input/output files, thresholds, feature set, etc.).

## Notes on this repository's history

This codebase was consolidated from a larger set of exploratory scripts.
During cleanup:

- Three near-duplicate versions of the feature-engineering pipeline were
  merged into a single canonical `01_feature_engineering_pipeline.py`.
- Three near-duplicate versions of the classical ML benchmark were reduced
  to the most complete one, `31_classic_ml_timeaware_benchmark.py`.
- All scripts were refactored into functions with a `main()` entry point,
  switched from `print()` to `logging`, translated to English throughout,
  and given `argparse` CLI options instead of hardcoded paths.
- A few real bugs found during cleanup were fixed along the way (e.g., two
  output paths in the DP pipeline that bypassed the run-based output
  directory, and a filename collision between two DP scripts that silently
  overwrote each other's output). See individual script docstrings for
  details on any behavior change.

## License

MIT (see `LICENSE`) -- a permissive default was chosen since none was
specified originally. Change this if you need a different license for your
research group or institution. If you use this code in published research,
please cite the associated study.
