#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Seismic Parameter Time-Series Visualization from Precomputed CSV
================================================================

Author  : mbs
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This script visualizes precomputed seismic parameters directly from an
existing CSV file without performing any additional calculations.

All seismic metrics are assumed to be already available as columns in
the input dataset. The script automatically detects which parameters
are present and generates time-series plots for each of them along a
common date axis.

IMPORTANT
---------
This script does NOT recompute any seismic parameters -- it only reads
existing CSV columns and produces plots.

MAIN OPERATIONS
---------------
- Load a single enriched earthquake CSV file
- Parse and sort earthquake dates
- Automatically detect available seismic parameter columns
- Generate a multi-panel time-series figure for all available metrics
  (Avg Mw, Avg inter-event distance, Gutenberg-Richter a/b-values,
  seismic energy density, characteristic magnitudes, residual metrics)

INPUT
-----
- K_Encoded_with_crustal_and_fault.csv
  Output of the DP pipeline. Expected (optional) columns:
      Avg_MW, Avg_Distance, seismic_ed, seismic_b_value,
      seismic_a_value, seismic_max_magnitude, seismic_md, seismic_mm,
      seismic_rsrer, seismic_msd

OUTPUT
------
- seismic_parameters_from_csv.png
  Multi-panel time-series figure of available seismic parameters

USAGE
-----
Run directly:

    python 24_seismic_parameters_timeseries_from_csv.py

NOTES
-----
- Missing parameters are automatically skipped
- All plots share the same time axis for direct comparison
- Figure is exported at 300 dpi
- Safe to re-run; output figure is overwritten consistently

LICENSE
-------
For academic and research use.
"""

import argparse
import logging
import math
import os

import matplotlib.pyplot as plt
import pandas as pd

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
NUM_COLUMNS = 2

# (display label, column name) -- only columns present in the CSV are plotted
CANDIDATE_METRICS = [
    ("Avg Mw", "Avg_MW"),
    ("Avg Distance (km)", "Avg_Distance"),
    ("Seismic ED", "seismic_ed"),
    ("b-value", "seismic_b_value"),
    ("a-value", "seismic_a_value"),
    ("Max Magnitude", "seismic_max_magnitude"),
    ("Seismic m_d", "seismic_md"),
    ("Seismic m_m", "seismic_mm"),
    ("Seismic r_srer", "seismic_rsrer"),
    ("Seismic MSD", "seismic_msd"),
]

# Whether to display the plot interactively in addition to saving it.
SHOW_PLOTS = False


def load_and_prepare_data(path: str) -> pd.DataFrame:
    """Load the CSV, validate the Date column, and sort chronologically."""
    logger.info("Reading data: %s", path)
    df = pd.read_csv(path)

    if "Date" not in df.columns:
        raise ValueError("The CSV file has no 'Date' column; please check the input.")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
    return df.dropna(subset=["Date"]).sort_values("Date")


def detect_available_metrics(df: pd.DataFrame) -> list:
    """Return the subset of CANDIDATE_METRICS whose columns exist in df."""
    available = [(label, col) for label, col in CANDIDATE_METRICS if col in df.columns]
    if not available:
        raise ValueError(
            "None of the expected seismic parameter columns were found in the CSV. "
            "Please check the column names."
        )
    logger.info("Metrics to plot:")
    for label, col in available:
        logger.info("  - %s (column: %s)", label, col)
    return available


def plot_seismic_parameters(df: pd.DataFrame, metrics: list, out_path: str, ncols: int = NUM_COLUMNS) -> None:
    """Render a grid of time-series subplots, one per available metric."""
    nrows = math.ceil(len(metrics) / ncols)
    plt.figure(figsize=(16, 4 * nrows))

    for idx, (label, col) in enumerate(metrics, start=1):
        ax = plt.subplot(nrows, ncols, idx)
        ax.plot(df["Date"], df[col], linewidth=1.8)
        ax.set_title(label)
        ax.set_xlabel("Date")
        ax.set_ylabel(col)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    if SHOW_PLOTS:
        plt.show()
    plt.close()
    logger.info("Wrote %s", out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", default=DATA_FILE)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--ncols", type=int, default=NUM_COLUMNS)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_and_prepare_data(args.data_file)
    metrics = detect_available_metrics(df)

    plot_seismic_parameters(
        df, metrics,
        os.path.join(args.output_dir, "seismic_parameters_from_csv.png"),
        ncols=args.ncols,
    )


if __name__ == "__main__":
    main()
