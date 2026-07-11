#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Temporal Evolution of Earthquake-Fault Distance
================================================

Author  : mbs
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This script analyzes and visualizes the temporal evolution of the
distance between earthquake epicenters and the nearest active fault.

Using the final enriched earthquake dataset, the script produces
time-series plots of fault distance, applies a log(1+x) transformation,
and estimates long-term trends via LOWESS smoothing. Major historical
earthquakes are highlighted to aid tectonic interpretation.

MAIN OPERATIONS
---------------
- Load final earthquake dataset with fault-distance attributes
- Parse and sort earthquake dates
- Plot raw distance-to-fault time series
- Apply log(1 + distance) transformation for scale stabilization
- Compute LOWESS trend on log-transformed distances
- Overlay major regional earthquakes as temporal markers
- Produce a dual-axis visualization (log-scale + km)

INPUT
-----
- K_Encoded_with_crustal_and_fault.csv
  Output of 12_add_fault_proximity_features.py.
  Required columns: Date, Distance_to_Fault_km

OUTPUT
------
- Dist_fault_date.png
    Raw distance-to-fault time series
- Dist_fault_date_Lowess_trend_1999_events.png
    Log-scale LOWESS trend with 1999 Izmit and Duzce earthquakes marked
- Dist_fault_date_Lowess_trend_log_1999_events.png
    Dual-axis (log + km) LOWESS trend visualization

USAGE
-----
Run directly:

    python 20_temporal_fault_distance_trends.py

NOTES
-----
- LOWESS smoothing fraction (frac=0.05) emphasizes long-term behavior
- Log transformation reduces the influence of extreme distances
- Output figures are 300 dpi
- Safe to re-run; figures are overwritten consistently

LICENSE
-------
For academic and research use.
"""

import argparse
import datetime as dt
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
INPUT_CSV = "K_Encoded_with_crustal_and_fault.csv"
OUTPUT_DIR = "."
LOWESS_FRAC = 0.05

# Historical earthquakes to mark on the trend plots
MARKER_EVENTS = [
    (dt.datetime(1999, 8, 17), "17 Aug 1999 (Izmit)"),
    (dt.datetime(1999, 11, 12), "12 Nov 1999 (Duzce)"),
]

# Whether to display plots interactively in addition to saving them.
SHOW_PLOTS = False


def load_data(path: str) -> pd.DataFrame:
    """Load the enriched dataset, parse dates, and drop invalid rows."""
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values("Date")
    df = df.dropna(subset=["Date", "Distance_to_Fault_km"])
    return df


def compute_lowess_trend(df: pd.DataFrame, frac: float = LOWESS_FRAC) -> np.ndarray:
    """Compute a LOWESS trend of log(1 + Distance_to_Fault_km) vs. time."""
    log_dist = np.log1p(df["Distance_to_Fault_km"])
    return lowess(log_dist, df["Date"].astype(int), frac=frac)


def _save_and_show(fig_or_plt, out_path: str) -> None:
    fig_or_plt.savefig(out_path, dpi=300)
    if SHOW_PLOTS:
        plt.show()
    plt.close()
    logger.info("Wrote %s", out_path)


def plot_raw_distance(df: pd.DataFrame, out_path: str) -> None:
    """Plot the raw distance-to-fault time series."""
    plt.figure(figsize=(12, 5))
    plt.plot(df["Date"], df["Distance_to_Fault_km"], linewidth=1.2)
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Distance to Fault (km)", fontsize=12)
    plt.title("Distance to Fault Over Time", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_and_show(plt, out_path)


def plot_log_lowess_trend(df: pd.DataFrame, lowess_trend: np.ndarray, out_path: str) -> None:
    """Plot log(1+distance) with its LOWESS trend and historical event markers."""
    log_dist = np.log1p(df["Distance_to_Fault_km"])

    plt.figure(figsize=(12, 6))
    plt.plot(df["Date"], log_dist, alpha=0.2, label="Log(Distance)", color="skyblue")
    plt.plot(df["Date"], lowess_trend[:, 1], "red", linewidth=2, label="LOWESS Trend (log scale)")

    for event_date, event_label in MARKER_EVENTS:
        plt.axvline(x=event_date, color="black", linestyle="--", linewidth=2, label=event_label)

    plt.ylabel("log(1 + Distance_to_Fault_km)")
    plt.title("Log-Scale LOWESS Trend")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _save_and_show(plt, out_path)


def plot_dual_axis_trend(df: pd.DataFrame, lowess_trend: np.ndarray, out_path: str) -> None:
    """Dual-axis plot: left axis in log(1+km), right axis in actual km."""
    log_dist = np.log1p(df["Distance_to_Fault_km"])

    fig, ax1 = plt.subplots(figsize=(12, 6))

    ln1 = ax1.plot(df["Date"], log_dist, alpha=0.2, color="skyblue", label="Log(1 + Distance)")
    ln2 = ax1.plot(df["Date"], lowess_trend[:, 1], "r", linewidth=2, label="LOWESS Trend (log)")

    event_lines = []
    for event_date, event_label in MARKER_EVENTS:
        event_lines.append(
            ax1.axvline(x=event_date, color="black", linestyle="--", linewidth=2, label=event_label)
        )

    ax1.set_ylabel("log(1 + Distance (km))")
    ax1.set_xlabel("Date")
    ax1.set_ylim(bottom=0)

    # Right axis: same tick positions, relabeled back into kilometers
    ax2 = ax1.twinx()
    ax2.set_ylabel("Distance (km)", color="skyblue")
    yticks = ax1.get_yticks()
    ax2.set_yticks(yticks)
    ax2.set_ylim(bottom=0)
    labels_km = [f"{max(np.exp(y) - 1, 0):.0f}" for y in yticks]
    ax2.set_yticklabels(labels_km)
    ax2.tick_params(axis="y", labelcolor="skyblue")

    ax1.set_title("Log-Scale LOWESS Trend (Dual Axis)")
    ax1.grid(True, alpha=0.3)

    lines = ln1 + ln2 + event_lines
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper left")

    fig.tight_layout()
    _save_and_show(fig, out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", default=INPUT_CSV)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_data(args.input_csv)
    logger.info("Loaded %d rows from %s", len(df), args.input_csv)

    plot_raw_distance(df, os.path.join(args.output_dir, "Dist_fault_date.png"))

    lowess_trend = compute_lowess_trend(df)
    plot_log_lowess_trend(
        df, lowess_trend,
        os.path.join(args.output_dir, "Dist_fault_date_Lowess_trend_1999_events.png"),
    )
    plot_dual_axis_trend(
        df, lowess_trend,
        os.path.join(args.output_dir, "Dist_fault_date_Lowess_trend_log_1999_events.png"),
    )


if __name__ == "__main__":
    main()
