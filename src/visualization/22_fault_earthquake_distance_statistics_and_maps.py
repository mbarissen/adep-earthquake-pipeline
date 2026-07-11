#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Earthquake-Fault Distance Statistics and Mapping (DP Output Reader)
====================================================================

Author  : mbs
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This script reads the final output produced by the fault-earthquake
distance calculation pipeline (12_add_fault_proximity_features.py) and
generates statistical summaries and map-based visualizations, without
recomputing any distances.

MAIN OPERATIONS
---------------
- Load final DP output with fault-distance attributes
- Apply a magnitude threshold filter
- Compute descriptive statistics:
    - Total number of earthquakes
    - Mean distance to nearest fault
    - Percentage of earthquakes close to / far from faults
- Export statistics to a human-readable text report
- Generate two complementary maps:
    - Simple Matplotlib map (no projection)
    - Cartopy-based geographic map (PlateCarree)
- Color earthquakes by fault proximity, scale symbol size by magnitude
- Overlay active fault traces for tectonic context

INPUT FILES
-----------
- K_Encoded_with_crustal_and_fault.csv
    Output of 12_add_fault_proximity_features.py.
    Required columns: Longitude, Latitude, Magnitude, Depth, Date,
    Distance_to_Fault_km, Proximity (close/far), Color (red/blue)
- fault_data.txt
    Used only for visualization of fault traces

PARAMETERS
----------
- PROXIMITY_THRESHOLD_KM = 5.0
  Distance threshold defining "close" vs "far" earthquakes (should
  match the threshold used in 12_add_fault_proximity_features.py)
- MAGNITUDE_FILTER = 4.5
  Minimum magnitude threshold for visualization and statistics

OUTPUT
------
- fault_distance_statistics.txt   -- text-based statistical summary
- fault_distance_map_simple.png   -- simple Matplotlib map
- fault_distance_map_cartopy.png  -- Cartopy geographic map with borders/gridlines

USAGE
-----
Run directly after the fault-distance calculation step:

    python 22_fault_earthquake_distance_statistics_and_maps.py

NOTES
-----
- No distance recalculation is performed in this script
- Designed as a reporting and visualization stage of the pipeline
- Output figures are 300 dpi
- Safe to re-run; outputs are overwritten consistently

LICENSE
-------
For academic and research use.
"""

import argparse
import logging
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from matplotlib.lines import Line2D
from shapely.geometry import LineString, box

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DP_OUTPUT_CSV = "K_Encoded_with_crustal_and_fault.csv"
FAULT_FILE = "fault_data.txt"
OUTPUT_DIR = "."

# Should match the threshold used in 12_add_fault_proximity_features.py
PROXIMITY_THRESHOLD_KM = 5.0
MAGNITUDE_FILTER = 4.5

REQUIRED_COLUMNS = [
    "Longitude", "Latitude", "Magnitude", "Depth", "Date",
    "Distance_to_Fault_km", "Proximity", "Color",
]

# Whether to display plots interactively in addition to saving them.
SHOW_PLOTS = False


def load_earthquake_data(csv_path: str, magnitude_filter: float) -> gpd.GeoDataFrame:
    """Load the DP output, apply the magnitude filter, and validate columns."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"DP output not found: {csv_path}\n"
            f"Run the feature-engineering / fault-proximity pipeline first."
        )

    logger.info("Reading DP output: %s", csv_path)
    df = pd.read_csv(csv_path)

    df = df[df["Magnitude"] > magnitude_filter].copy()
    if df.empty:
        raise ValueError(f"No earthquakes remain after filtering Magnitude > {magnitude_filter}")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s) in CSV: {missing}")

    return gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["Longitude"], df["Latitude"]),
        crs="EPSG:4326",
    )


def load_fault_lines(path: str) -> gpd.GeoDataFrame:
    """Parse a GMT-style polyline text file into a GeoDataFrame (visualization only)."""
    logger.info("Reading fault file: %s", path)
    segments = []
    current = []

    with open(path, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == ">" or not line:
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

    return gpd.GeoDataFrame(geometry=[LineString(seg) for seg in segments], crs="EPSG:4326")


def compute_statistics(df: pd.DataFrame, threshold_km: float) -> dict:
    """Compute earthquake/fault-proximity summary statistics."""
    distances = df["Distance_to_Fault_km"].values
    proximity = df["Proximity"].values

    total = len(df)
    near_count = int(np.sum(proximity == "close"))
    far_count = int(np.sum(proximity == "far"))
    near_pct = (near_count / total) * 100 if total > 0 else 0.0
    far_pct = (far_count / total) * 100 if total > 0 else 0.0
    mean_distance = float(np.nanmean(distances)) if len(distances) > 0 else float("nan")

    return {
        "total": total,
        "near_count": near_count,
        "far_count": far_count,
        "near_pct": near_pct,
        "far_pct": far_pct,
        "mean_distance": mean_distance,
        "threshold_km": threshold_km,
    }


def write_statistics_report(stats: dict, out_path: str) -> None:
    """Log and write the summary statistics to a text report."""
    logger.info("Statistics (from DP output):")
    logger.info("  Total earthquakes       : %d", stats["total"])
    logger.info("  Mean distance to fault  : %.2f km", stats["mean_distance"])
    logger.info("  Close (<= %s km)        : %d (%.2f%%)", stats["threshold_km"], stats["near_count"], stats["near_pct"])
    logger.info("  Far   (>  %s km)        : %d (%.2f%%)", stats["threshold_km"], stats["far_count"], stats["far_pct"])

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"Total earthquakes: {stats['total']}\n")
        f.write(f"Mean distance to nearest fault: {stats['mean_distance']:.2f} km\n")
        f.write(
            f"Earthquakes within {stats['threshold_km']} km: "
            f"{stats['near_count']} ({stats['near_pct']:.2f}%)\n"
        )
        f.write(
            f"Earthquakes beyond {stats['threshold_km']} km: "
            f"{stats['far_count']} ({stats['far_pct']:.2f}%)\n"
        )
    logger.info("Statistics written to: %s", out_path)


def _legend_elements(stats: dict, magnitude_filter: float) -> list:
    """Shared legend handles used by both map figures."""
    return [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="red", markersize=8,
               label=f"Earthquake (dist < {stats['threshold_km']} km) - {stats['near_count']} ({stats['near_pct']:.2f}%)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="blue", markersize=8,
               label=f"Earthquake (dist > {stats['threshold_km']} km) - {stats['far_count']} ({stats['far_pct']:.2f}%)"),
        Line2D([0], [0], color="black", lw=2, label="Fault Traces"),
        Line2D([0], [0], color="white", lw=0, label=f"Mean distance: {stats['mean_distance']:.2f} km"),
    ]


def _save_and_show(out_path: str) -> None:
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    if SHOW_PLOTS:
        plt.show()
    plt.close()
    logger.info("Wrote %s", out_path)


def plot_simple_map(gdf_eq, gdf_faults, stats, magnitude_filter, out_path: str) -> None:
    """Simple, unprojected Matplotlib map of earthquakes and fault traces."""
    fig, ax = plt.subplots(figsize=(12, 8))

    gdf_faults.plot(ax=ax, color="black", linewidth=1, label="Fault Traces")
    gdf_eq.plot(
        ax=ax, marker="o", color=gdf_eq["Color"], alpha=0.6,
        markersize=gdf_eq["Magnitude"] * 7, label="Earthquakes",
    )

    ax.legend(handles=_legend_elements(stats, magnitude_filter), loc="upper right")
    ax.set_title(
        f"Magnitude > {magnitude_filter} Earthquakes and Distance to Faults "
        f"({stats['threshold_km']} km threshold)"
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.grid(True)
    _save_and_show(out_path)


def plot_cartopy_map(gdf_eq, gdf_faults, stats, magnitude_filter, out_path: str) -> None:
    """Cartopy-based geographic map with borders and gridlines."""
    min_lon, max_lon = gdf_eq["Longitude"].min(), gdf_eq["Longitude"].max()
    min_lat, max_lat = gdf_eq["Latitude"].min(), gdf_eq["Latitude"].max()
    lat_buffer = (max_lat - min_lat) * 0.2
    lon_buffer = (max_lon - min_lon) * 0.2

    fig, ax = plt.subplots(figsize=(12, 8), subplot_kw={"projection": ccrs.PlateCarree()})
    ax.set_extent(
        [min_lon - lon_buffer, max_lon + lon_buffer, min_lat - lat_buffer, max_lat + lat_buffer],
        crs=ccrs.PlateCarree(),
    )

    ax.add_feature(cfeature.LAND, edgecolor="black", alpha=0.1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="gray")

    gl = ax.gridlines(draw_labels=True, linestyle="--", linewidth=0.5, alpha=0.5, color="gray")
    gl.top_labels = False
    gl.right_labels = False
    gl.xformatter = LongitudeFormatter()
    gl.yformatter = LatitudeFormatter()

    gdf_faults.plot(ax=ax, color="black", linewidth=1, label="Fault Traces")
    gdf_eq.plot(
        ax=ax, marker="o", color=gdf_eq["Color"], alpha=0.6,
        markersize=gdf_eq["Magnitude"] * 3, label="Earthquakes",
    )

    ax.legend(handles=_legend_elements(stats, magnitude_filter), loc="upper right")
    ax.set_title(
        f"Magnitude > {magnitude_filter} Earthquakes and Distance to Faults "
        f"({stats['threshold_km']} km threshold)"
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.grid(True)
    _save_and_show(out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dp-output-csv", default=DP_OUTPUT_CSV)
    parser.add_argument("--fault-file", default=FAULT_FILE)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--threshold-km", type=float, default=PROXIMITY_THRESHOLD_KM)
    parser.add_argument("--magnitude-filter", type=float, default=MAGNITUDE_FILTER)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    gdf_eq = load_earthquake_data(args.dp_output_csv, args.magnitude_filter)
    gdf_faults = load_fault_lines(args.fault_file)

    # Restrict fault traces to the earthquake data's bounding box (visualization only)
    min_lon, max_lon = gdf_eq["Longitude"].min(), gdf_eq["Longitude"].max()
    min_lat, max_lat = gdf_eq["Latitude"].min(), gdf_eq["Latitude"].max()
    bounding_box = box(min_lon, min_lat, max_lon, max_lat)
    gdf_faults = gdf_faults[gdf_faults.geometry.intersects(bounding_box)]

    stats = compute_statistics(gdf_eq, args.threshold_km)
    write_statistics_report(stats, os.path.join(args.output_dir, "fault_distance_statistics.txt"))

    plot_simple_map(
        gdf_eq, gdf_faults, stats, args.magnitude_filter,
        os.path.join(args.output_dir, "fault_distance_map_simple.png"),
    )
    plot_cartopy_map(
        gdf_eq, gdf_faults, stats, args.magnitude_filter,
        os.path.join(args.output_dir, "fault_distance_map_cartopy.png"),
    )

    logger.info("All plots complete.")


if __name__ == "__main__":
    main()
