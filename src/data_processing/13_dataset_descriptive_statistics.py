#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Earthquake Dataset Summary Statistics Generator
================================================

Author  : mbs
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This script generates basic descriptive statistics for a selected set
of core earthquake parameters from the final, enriched machine-learning
dataset.

The purpose is to provide a clean, reproducible statistical summary
(table-ready) for exploratory analysis, quality control, and inclusion
in scientific publications (e.g., Methods / Data sections).

MAIN OPERATIONS
---------------
- Load final earthquake dataset with fault and crustal features
- Normalize column names for safe matching
- Select core parameters: date, magnitude, depth, latitude, longitude
- Convert date column to datetime format
- Compute descriptive statistics using pandas.describe()
- Export summary table as CSV

INPUT
-----
- K_Encoded_with_crustal_and_fault.csv
  Output of 12_add_fault_proximity_features.py.
  Required columns (case-insensitive): date, magnitude, depth,
  latitude, longitude

OUTPUT
------
- summary_statistics_selected.csv
  Contains count, mean, std, min, 25%/50%/75%, max
  (date column summarized with datetime-compatible statistics)

USAGE
-----
Run directly:

    python 13_dataset_descriptive_statistics.py

NOTES
-----
- Designed as the final quality-control step in the DP_* pipeline
- Does not modify or reorder the original dataset
- Safe to re-run; output file is overwritten consistently

LICENSE
-------
For academic and research use.
"""

import argparse
import logging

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
INPUT_CSV = "K_Encoded_with_crustal_and_fault.csv"
OUTPUT_CSV = "summary_statistics_selected.csv"
REQUIRED_COLUMNS = ["date", "magnitude", "depth", "latitude", "longitude"]


def compute_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Select the core columns and compute pandas.describe() on them."""
    df = df.copy()
    df.columns = df.columns.str.lower()

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[REQUIRED_COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    return df.describe(include="all")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", default=INPUT_CSV)
    parser.add_argument("--output-csv", default=OUTPUT_CSV)
    return parser.parse_args()


def main():
    args = parse_args()

    df = pd.read_csv(args.input_csv)
    logger.info("Loaded dataset: %s (shape=%s)", args.input_csv, df.shape)

    summary = compute_summary_statistics(df)
    summary.to_csv(args.output_csv)

    logger.info("Summary statistics written to: %s", args.output_csv)
    logger.info("Columns summarized: %s", ", ".join(REQUIRED_COLUMNS))


if __name__ == "__main__":
    main()
