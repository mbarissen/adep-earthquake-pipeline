#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fault Distance & Proximity Feature Generator
============================================

Author  : mbs
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This script computes the minimum distance between each earthquake
epicenter and mapped active fault segments, and derives fault-proximity
features for machine learning and tectonic interpretation.

Active fault geometries are parsed from polyline text format, converted
into GeoDataFrames, and spatial distances are calculated efficiently
using projected coordinates and R-tree-accelerated nearest-neighbor
search (geopandas.sjoin_nearest).

The resulting fault-distance metrics are appended to an existing
earthquake ML dataset.

MAIN OPERATIONS
---------------
- Parse multi-segment active fault polylines from a text file
- Convert fault traces and earthquake epicenters to GeoDataFrames
- Reproject geographic coordinates (EPSG:4326 -> EPSG:3857)
- Compute nearest fault segment using a spatial index (sjoin_nearest)
- Resolve duplicate nearest-fault matches safely
- Calculate minimum distance to fault (km)
- Classify earthquakes by fault proximity
- Append distance, proximity class, and color label to the dataset

INPUT FILES
-----------
- K_Encoded_with_crustal.csv
    Output of 11_add_crustal_thickness_features.py.
    Required columns: Latitude, Longitude (other ML features preserved)
- fault_data.txt
    Format: "Lon Lat" pairs per line; '>' or an empty line separates
    fault segments (standard GMT-style polyline format)

PARAMETERS
----------
- PROXIMITY_THRESHOLD_KM = 5.0
  Distance threshold used to classify events as:
      - "close" : Distance <= 5 km
      - "far"   : Distance > 5 km

OUTPUT
------
- K_Encoded_with_crustal_and_fault.csv
  Added columns:
      - Distance_to_Fault_km
      - Proximity   (close / far)
      - Color       (red / blue)

USAGE
-----
Run directly:

    python 12_add_fault_proximity_features.py

NOTES
-----
- Distance calculations are performed in a metric CRS (EPSG:3857) for
  accuracy; geographic-degree distances would distort at this latitude
- R-tree spatial indexing (via sjoin_nearest) keeps this scalable for
  large catalogs
- Output length is guaranteed to match the input earthquake catalog
- Safe to re-run; output file is overwritten consistently

LICENSE
-------
For academic and research use.
"""

import argparse
import logging

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
EQ_FILE = "K_Encoded_with_crustal.csv"
FAULT_FILE = "fault_data.txt"
OUTPUT_FILE = "K_Encoded_with_crustal_and_fault.csv"

PROXIMITY_THRESHOLD_KM = 5.0
METRIC_CRS_EPSG = 3857  # meters; adequate for Turkey-scale distances


def parse_fault_lines(path: str) -> gpd.GeoDataFrame:
    """Parse a GMT-style polyline text file into a GeoDataFrame of
    LineString fault segments (WGS84).
    """
    segments = []
    current = []

    with open(path, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == ">" or line == "":
                if current:
                    segments.append(current)
                current = []
            else:
                try:
                    lon, lat = map(float, line.split())
                    current.append((lon, lat))
                except ValueError:
                    logger.warning("Skipping malformed fault line: %r", line)

    if current:
        segments.append(current)

    return gpd.GeoDataFrame(
        geometry=[LineString(seg) for seg in segments],
        crs="EPSG:4326",
    )


def compute_fault_distances(
    eq_df: pd.DataFrame, gdf_faults: gpd.GeoDataFrame
) -> pd.Series:
    """Compute the distance (km) from each earthquake to the nearest
    fault segment, using a projected CRS and R-tree nearest-neighbor
    search for scalability.
    """
    gdf_eq = gpd.GeoDataFrame(
        eq_df.copy(),
        geometry=gpd.points_from_xy(eq_df["Longitude"], eq_df["Latitude"]),
        crs="EPSG:4326",
    )

    gdf_eq_proj = gdf_eq.to_crs(epsg=METRIC_CRS_EPSG)
    gdf_faults_proj = gdf_faults.to_crs(epsg=METRIC_CRS_EPSG).reset_index(drop=True)
    gdf_faults_proj["fault_id"] = gdf_faults_proj.index

    logger.info("Computing nearest-fault distances via sjoin_nearest...")
    nearest = gpd.sjoin_nearest(
        gdf_eq_proj,
        gdf_faults_proj[["geometry", "fault_id"]],
        how="left",
        distance_col="distance_m",
    )

    # Some earthquakes may tie with more than one "nearest" fault segment
    # (equal distance to two segments), which duplicates the index. Keep
    # only the first match per earthquake, then restore the original order.
    nearest = nearest[~nearest.index.duplicated(keep="first")]
    nearest = nearest.reindex(gdf_eq_proj.index)

    assert len(nearest) == len(eq_df), (
        f"Length mismatch after nearest-fault join: "
        f"nearest={len(nearest)}, earthquakes={len(eq_df)}"
    )

    return nearest["distance_m"] / 1000.0


def add_proximity_labels(
    df: pd.DataFrame, distance_col: str, threshold_km: float
) -> pd.DataFrame:
    """Add Proximity (close/far) and Color (red/blue) labels based on a
    distance threshold.
    """
    df = df.copy()
    is_close = df[distance_col] <= threshold_km
    df["Proximity"] = is_close.map({True: "close", False: "far"})
    df["Color"] = is_close.map({True: "red", False: "blue"})
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eq-file", default=EQ_FILE)
    parser.add_argument("--fault-file", default=FAULT_FILE)
    parser.add_argument("--output-file", default=OUTPUT_FILE)
    parser.add_argument("--threshold-km", type=float, default=PROXIMITY_THRESHOLD_KM)
    return parser.parse_args()


def main():
    args = parse_args()

    eq_df = pd.read_csv(args.eq_file)
    logger.info("Earthquake dataset shape: %s", eq_df.shape)

    gdf_faults = parse_fault_lines(args.fault_file)
    logger.info("Parsed %d fault segments", len(gdf_faults))

    distance_km = compute_fault_distances(eq_df, gdf_faults)

    df_out = eq_df.copy()
    df_out["Distance_to_Fault_km"] = distance_km.values
    df_out = add_proximity_labels(df_out, "Distance_to_Fault_km", args.threshold_km)

    df_out.to_csv(args.output_file, index=False)
    logger.info("Done. Result saved to: %s", args.output_file)


if __name__ == "__main__":
    main()
