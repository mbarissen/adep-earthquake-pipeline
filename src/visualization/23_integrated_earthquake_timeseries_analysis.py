#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combined Earthquake Time-Series Analysis and Sequential Difference Suite
=======================================================================

Author  : mbs
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This script performs an integrated time-series analysis of earthquake
catalog data by combining multiple previously independent workflows
into a single, reproducible analysis pipeline.

Using one unified input dataset, the script produces:
(1) multi-parameter time-series plots,
(2) monthly mean decomposition (trend / seasonal / residual),
and (3) sequential difference analyses for time, magnitude, depth,
and spatial migration.

ANALYSIS MODULES
----------------
1) Multi-parameter time series: Time vs Magnitude/Depth/Latitude/
   Longitude/Seismic Energy
2) Monthly mean & additive decomposition (trend / seasonal / residual)
3) Sequential difference analysis (magnitude-filtered): inter-event
   time, magnitude, depth, and spatial difference relative to the
   first event (geodesic distance)

INPUT
-----
- K_Encoded_with_crustal_and_fault.csv
  Output of 12_add_fault_proximity_features.py.
  Required columns: Date, Latitude, Longitude, Depth, Magnitude
  Optional: energy (computed internally if absent, E = 10^(1.5*M + 4.8))

PARAMETERS
----------
- MAGNITUDE_THRESHOLD = 4.5
  Applied to the sequential difference analysis

OUTPUT FIGURES
--------------
- 01_multi_time_series.png
    Combined time-series of magnitude, depth, location, and energy
- 02_mean_trend_seasonal_residual.png
    Monthly mean magnitude with trend, seasonal, and residual components
- 03_seq_diff_mag_filtered.png
    Sequential differences (time, magnitude, depth, location) for
    events above MAGNITUDE_THRESHOLD

USAGE
-----
Run directly:

    python 23_integrated_earthquake_timeseries_analysis.py

NOTES
-----
- All analyses are based on a single CSV to ensure consistency
- Date parsing supports mixed and heterogeneous date formats
- LocationDiff uses a row-wise geodesic calculation; fine for typical
  catalog sizes but a vectorized haversine would be faster for very
  large datasets (see 01_feature_engineering_pipeline.py for an example)
- Figures are exported at 300 dpi
- Safe to re-run; outputs are overwritten consistently

LICENSE
-------
For academic and research use.
"""

import argparse
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from geopy.distance import geodesic

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATA_FILE = "K_Encoded_with_crustal_and_fault.csv"
OUTPUT_DIR = "."
MAGNITUDE_THRESHOLD = 4.5
FONT_SIZE = 14

# Whether to display plots interactively in addition to saving them.
SHOW_PLOTS = False


def load_and_prepare_data(path: str) -> pd.DataFrame:
    """Load the dataset, parse dates (supporting mixed formats), and
    compute a seismic energy proxy if not already present.
    """
    logger.info("Reading data: %s", path)
    data = pd.read_csv(path)

    data["Date"] = pd.to_datetime(data["Date"], format="mixed", dayfirst=True, errors="coerce")
    data = data.dropna(subset=["Date"]).copy()
    data = data.sort_values("Date")

    if "energy" not in data.columns:
        # E = 10^(1.5*M + 4.8)
        data["energy"] = 10 ** (1.5 * data["Magnitude"] + 4.8)

    logger.info("Data ready: %d rows", len(data))
    return data


def _save_and_show(out_path: str) -> None:
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    if SHOW_PLOTS:
        plt.show()
    plt.close()
    logger.info("Wrote %s", out_path)


def plot_multi_time_series(data: pd.DataFrame, out_path: str) -> None:
    """Figure 1: Time vs Magnitude/Depth/Latitude/Longitude/Energy."""
    time_column = data["Date"]

    plt.figure(figsize=(20, 16))

    panels = [
        ("Magnitude", "blue", "Magnitude"),
        ("Depth", "red", "Depth (km)"),
        ("Latitude", "orange", "Latitude"),
        ("Longitude", "black", "Longitude"),
        ("energy", "green", "Energy (Joules)"),
    ]
    for i, (col, color, ylabel) in enumerate(panels, start=1):
        plt.subplot(len(panels), 1, i)
        plt.plot(time_column, data[col].values, alpha=0.8, color=color, label=col.capitalize())
        plt.title(f"Time vs {col.capitalize()}")
        plt.xlabel("Time")
        plt.ylabel(ylabel)
        plt.legend(loc="upper left", fontsize="large")

    _save_and_show(out_path)


def plot_decomposition(data: pd.DataFrame, out_path: str) -> None:
    """Figure 2: Monthly mean magnitude with trend/seasonal/residual decomposition."""
    data_ts = data.set_index("Date").sort_index()

    resampled = data_ts["Magnitude"].resample("M").mean()
    resampled = resampled.fillna(resampled.mean())

    decomposition = sm.tsa.seasonal_decompose(resampled, model="additive")

    plt.figure(figsize=(15, 10))

    plt.subplot(5, 1, 1)
    plt.plot(data_ts.index, data_ts["Magnitude"].values, label="Original")
    plt.title("Original Time Series")
    plt.xlabel("Date")
    plt.ylabel("Magnitude")
    plt.legend(loc="upper left")

    plt.subplot(5, 1, 2)
    plt.plot(resampled, label="Mean value")
    plt.title("Original Time Series Mean Values (Monthly)")
    plt.ylabel("Magnitude")
    plt.legend(loc="upper left")

    plt.subplot(5, 1, 3)
    plt.plot(decomposition.trend, label="Trend")
    plt.title("Trend Component")
    plt.ylabel("Trend")
    plt.legend(loc="upper left")

    plt.subplot(5, 1, 4)
    plt.plot(decomposition.seasonal, label="Seasonal")
    plt.title("Seasonal Component")
    plt.ylabel("Seasonal")
    plt.legend(loc="upper left")

    plt.subplot(5, 1, 5)
    plt.plot(decomposition.resid, label="Residual")
    plt.title("Residual Component")
    plt.ylabel("Residual")
    plt.legend(loc="upper left")

    _save_and_show(out_path)


def compute_sequential_differences(data: pd.DataFrame, magnitude_threshold: float) -> pd.DataFrame:
    """Compute inter-event time/magnitude/depth/location differences for
    events above `magnitude_threshold`.
    """
    df = data[data["Magnitude"] > magnitude_threshold].copy()
    df = df.sort_values(by="Date")

    df["TimeDiff"] = df["Date"].diff().dt.total_seconds()
    df["TimeDiffDays"] = df["TimeDiff"] / (24 * 60 * 60)
    df["MagnitudeDiff"] = df["Magnitude"].diff()
    df["DepthDiff"] = df["Depth"].diff()

    if not df.empty:
        first_lat = df.iloc[0]["Latitude"]
        first_lon = df.iloc[0]["Longitude"]
        df["LocationDiff"] = df.apply(
            lambda row: geodesic((row["Latitude"], row["Longitude"]), (first_lat, first_lon)).km,
            axis=1,
        )
    else:
        df["LocationDiff"] = np.nan

    return df


def plot_sequential_differences(df: pd.DataFrame, magnitude_threshold: float, out_path: str) -> None:
    """Figure 3: sequential differences in time, magnitude, depth, and location."""
    plt.figure(figsize=(10, 12))

    plt.subplot(5, 1, 1)
    plt.plot(df["Date"], df["TimeDiffDays"], marker="o", linestyle="-")
    plt.title(f"Sequential Difference of Time (Days) - Magnitude > {magnitude_threshold}")
    plt.xlabel("Date")
    plt.ylabel("Time Difference (days)")

    plt.subplot(5, 1, 2)
    plt.plot(df["Date"], df["MagnitudeDiff"], marker="o", linestyle="-", color="orange")
    plt.title(f"Sequential Difference of Magnitude - Magnitude > {magnitude_threshold}")
    plt.xlabel("Date")
    plt.ylabel("Magnitude Difference")

    plt.subplot(5, 1, 3)
    plt.plot(df["Date"], df["Magnitude"], marker="o", linestyle="-", color="green")
    plt.title("True Magnitude vs Time")
    plt.xlabel("Date")
    plt.ylabel("Magnitude")

    plt.subplot(5, 1, 4)
    plt.plot(df["Date"], df["DepthDiff"], marker="o", linestyle="-", color="purple")
    plt.title("Sequential Difference of Depth")
    plt.xlabel("Date")
    plt.ylabel("Depth Difference")

    plt.subplot(5, 1, 5)
    plt.plot(df["Date"], df["LocationDiff"], marker="o", linestyle="-", color="red")
    plt.title("Location Difference Over Time (relative to first event)")
    plt.xlabel("Date")
    plt.ylabel("Location Difference (km)")

    _save_and_show(out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", default=DATA_FILE)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--magnitude-threshold", type=float, default=MAGNITUDE_THRESHOLD)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    plt.rcParams.update({"font.size": FONT_SIZE})

    data = load_and_prepare_data(args.data_file)

    plot_multi_time_series(data, os.path.join(args.output_dir, "01_multi_time_series.png"))
    plot_decomposition(data, os.path.join(args.output_dir, "02_mean_trend_seasonal_residual.png"))

    df_filtered = compute_sequential_differences(data, args.magnitude_threshold)
    plot_sequential_differences(
        df_filtered, args.magnitude_threshold,
        os.path.join(args.output_dir, "03_seq_diff_mag_filtered.png"),
    )

    logger.info("All analyses complete.")


if __name__ == "__main__":
    main()
