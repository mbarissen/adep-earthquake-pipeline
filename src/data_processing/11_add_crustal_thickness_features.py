#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Crustal Thickness Integration for Earthquake ML Dataset
=======================================================

Author  : mbs (Baris)
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This script enriches an earthquake machine-learning dataset by
integrating crustal thickness information derived from an external
crustal model.

For each earthquake epicenter, the mean crustal thickness (H_CA) is
estimated using a K-nearest-neighbor (KNN) approach in geographic
(latitude-longitude) space. The derived crustal parameters are then
combined with earthquake depth to generate physically meaningful
normalized features.

MAIN OPERATIONS
---------------
- Read crustal thickness grid (latitude, longitude, H_CA)
- Clean non-physical and missing crustal values
- Build a KD-tree for fast nearest-neighbor search
- Estimate mean crustal thickness at each earthquake location (KNN)
- Automatically detect earthquake depth column
- Derive new crust-depth interaction features:
    - h_ca_knn                    : mean crustal thickness (km)
    - hca_minus_depth             : H_CA - earthquake depth
    - depth_over_hca_minus_depth  : normalized depth ratio
- Export ML-ready enriched earthquake dataset

INPUT FILES
-----------
- crus_th.csv
    Required columns: Latitude, Longitude, H_CA (crustal thickness, km)
- K_Encoded_data.csv (output of the feature engineering pipeline)
    Required columns: Latitude, Longitude, Depth (or depth/DEPTH/Z/z)

OUTPUT
------
- K_Encoded_with_crustal.csv
  Earthquake dataset augmented with crustal thickness features

NOTE ON PIPELINE FILE NAMING
-----------------------------
An earlier version of this script wrote its output to
"K_Encoded_cleaned.csv" -- the SAME filename already produced by the
feature-engineering pipeline (01_feature_engineering_pipeline.py) for
the ML-ready, warm-up-trimmed dataset. Reusing that name here silently
overwrote a different, unrelated file. This version uses a distinct
output name ("K_Encoded_with_crustal.csv") to keep each pipeline stage's
output unambiguous; downstream scripts should be pointed at this name.

USAGE
-----
Run directly:

    python 11_add_crustal_thickness_features.py

NOTES
-----
- KNN interpolation avoids sharp discontinuities in crustal grids
- Designed as a post-processing step after feature encoding
- Safe to re-run; output file is overwritten consistently

LICENSE
-------
For academic and research use.
"""

import argparse
import logging

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
CRUST_FILE = "crus_th.csv"          # crustal thickness grid
EQ_FILE = "K_Encoded_data.csv"      # earthquake catalog (ML-encoded)
OUTPUT_FILE = "K_Encoded_with_crustal.csv"

# Column names in the crustal thickness file
CRUST_LAT_COL = "Latitude"
CRUST_LON_COL = "Longitude"
THICK_COL = "H_CA"

# Column names in the earthquake catalog
EQ_LAT_COL = "Latitude"
EQ_LON_COL = "Longitude"

# Candidate depth column names, checked in order
DEPTH_COL_CANDIDATES = ["Depth", "depth", "DEPTH", "Z", "z"]

# Number of nearest crustal grid points to average over
K_NEIGHBORS = 3


def load_crustal_grid(path: str) -> pd.DataFrame:
    """Load and clean the crustal thickness grid.

    Drops rows with missing values and non-physical (<=0) thickness.
    """
    crust_df = pd.read_csv(path)
    logger.info("Crustal grid shape (raw): %s", crust_df.shape)

    crust_clean = crust_df[[CRUST_LAT_COL, CRUST_LON_COL, THICK_COL]].dropna()
    crust_clean = crust_clean[crust_clean[THICK_COL] > 0]
    logger.info("Crustal grid shape (cleaned): %s", crust_clean.shape)
    return crust_clean


def detect_depth_column(df: pd.DataFrame) -> str:
    """Find the earthquake depth column among common naming variants."""
    for candidate in DEPTH_COL_CANDIDATES:
        if candidate in df.columns:
            return candidate
    raise ValueError(
        f"Could not find an earthquake depth column "
        f"(tried: {DEPTH_COL_CANDIDATES})."
    )


def add_crustal_thickness_features(
    eq_df: pd.DataFrame, crust_clean: pd.DataFrame, k: int = K_NEIGHBORS
) -> pd.DataFrame:
    """Estimate crustal thickness at each epicenter via KNN, then derive
    crust-depth interaction features.
    """
    crust_coords = crust_clean[[CRUST_LAT_COL, CRUST_LON_COL]].values
    crust_thickness = crust_clean[THICK_COL].values
    tree = cKDTree(crust_coords)

    eq_coords = eq_df[[EQ_LAT_COL, EQ_LON_COL]].values
    _, indices = tree.query(eq_coords, k=k)

    neighbor_thickness = crust_thickness[indices]
    eq_df = eq_df.copy()
    eq_df["h_ca_knn"] = neighbor_thickness.mean(axis=1)

    depth_col = detect_depth_column(eq_df)

    eq_df["hca_minus_depth"] = eq_df["h_ca_knn"] - eq_df[depth_col]
    eq_df["depth_over_hca_minus_depth"] = (
        eq_df[depth_col] / eq_df["hca_minus_depth"].replace(0, np.nan)
    )

    logger.info("Added columns: h_ca_knn, hca_minus_depth, depth_over_hca_minus_depth")
    return eq_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crust-file", default=CRUST_FILE)
    parser.add_argument("--eq-file", default=EQ_FILE)
    parser.add_argument("--output-file", default=OUTPUT_FILE)
    parser.add_argument("--k", type=int, default=K_NEIGHBORS, help="Number of nearest neighbors")
    return parser.parse_args()


def main():
    args = parse_args()

    crust_clean = load_crustal_grid(args.crust_file)

    eq_df = pd.read_csv(args.eq_file)
    logger.info("Earthquake dataset shape: %s", eq_df.shape)

    eq_df = add_crustal_thickness_features(eq_df, crust_clean, k=args.k)

    eq_df.to_csv(args.output_file, index=False, encoding="utf-8")
    logger.info("Done. Result saved to: %s", args.output_file)


if __name__ == "__main__":
    main()
