#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spatio-Temporal Earthquake Migration Analysis (Latitude-Longitude Focus)
=======================================================================

Author  : mbs
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This script analyzes and visualizes the spatio-temporal migration of
earthquakes using combined latitude-longitude-time representations.

The workflow focuses on identifying systematic north-south and
east-west migration patterns by linking earthquake occurrence time
with geographic coordinates. Active fault traces are overlaid to
provide tectonic context, and magnitude-scaled markers emphasize the
relative importance of events.

MAIN OPERATIONS
---------------
- Parse multi-segment active fault polylines from text format
- Load earthquake catalog with strict datetime parsing
- Apply spatial filtering (latitude / longitude bounds)
- Apply a magnitude threshold filter
- Generate a spatio-temporal Cartopy map (Longitude vs Latitude,
  color-coded by event time, with a migration trajectory line)
- Generate time-based plots: Time vs Latitude (color = Longitude) and
  Time vs Longitude (color = Latitude)
- Scale marker sizes by earthquake magnitude

INPUT FILES
-----------
- NAFZ_Paleo.csv
    Required columns: Longitude, Latitude, Magnitude, Depth, Date
- fault_data.txt
    Active fault traces (lon-lat polylines)

PARAMETERS
----------
- MAGNITUDE_FILTER = 5.5
  Minimum magnitude included in the analysis
- Spatial filters: Latitude > 39.5, Longitude < 41.0

OUTPUT
------
- time_mig_eq.png
    Spatio-temporal earthquake migration map (color = time)
- date_vs_latitude_color_longitude.png
    Time vs Latitude (color = Longitude)
- time_vs_longitude.png
    Time vs Longitude (color = Latitude)

USAGE
-----
Run directly:

    python 27_spatiotemporal_migration_latlon.py

NOTES
-----
- Cartopy PlateCarree projection is used for geographic accuracy
- Colorbars use year-based ticks for interpretability
- Figures are exported at 300 dpi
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
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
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
FAULTS_TXT = "fault_data.txt"
DATA_CSV = "NAFZ_Paleo.csv"
OUTPUT_DIR = "."

MAGNITUDE_FILTER = 5.5
LAT_MIN_FILTER = 39.5
LON_MAX_FILTER = 41.0
YEAR_STEP = 5

# Whether to display plots interactively in addition to saving them.
SHOW_PLOTS = False


def parse_fault_lines(path: str) -> gpd.GeoDataFrame:
    """Parse a GMT-style polyline text file into a GeoDataFrame (visualization only)."""
    segments, current = [], []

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

    gdf = gpd.GeoDataFrame(geometry=[LineString(seg) for seg in segments], crs="EPSG:4326")
    logger.info("Fault segments parsed: %d", len(gdf))
    return gdf


def load_and_filter_earthquakes(
    path: str, lat_min: float, lon_max: float, magnitude_filter: float
) -> pd.DataFrame:
    """Load the catalog, apply spatial and magnitude filters, and sort by date."""
    df = pd.read_csv(path)
    df = df[["Longitude", "Latitude", "Magnitude", "Depth", "Date"]].copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M:%S", errors="raise")
    logger.info("Earthquakes loaded: %d", len(df))

    df = df[(df["Latitude"] > lat_min) & (df["Longitude"] < lon_max)].copy()
    logger.info("Earthquakes after spatial filter (Lat > %s, Lon < %s): %d", lat_min, lon_max, len(df))

    df_filtered = df[df["Magnitude"] > magnitude_filter].sort_values(by="Date").copy()
    logger.info("Earthquakes after magnitude filter (> %s): %d", magnitude_filter, len(df_filtered))
    return df_filtered


def crop_faults_to_bbox(gdf_faults: gpd.GeoDataFrame, df: pd.DataFrame) -> gpd.GeoDataFrame:
    """Restrict fault traces to the earthquake data's bounding box (visualization only)."""
    min_lon, max_lon = df["Longitude"].min(), df["Longitude"].max()
    min_lat, max_lat = df["Latitude"].min(), df["Latitude"].max()
    bbox = box(min_lon, min_lat, max_lon, max_lat)
    cropped = gdf_faults[gdf_faults.geometry.intersects(bbox)]
    logger.info("Fault segments after bbox filter: %d", len(cropped))
    return cropped


def _save_and_show(out_path: str) -> None:
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    if SHOW_PLOTS:
        plt.show()
    plt.close()
    logger.info("Wrote %s", out_path)


def plot_migration_map(df: pd.DataFrame, gdf_faults: gpd.GeoDataFrame, year_step: int, out_path: str) -> None:
    """Cartopy map of Longitude vs Latitude, color-coded by event time,
    with a trajectory line showing the migration path.
    """
    d = df.sort_values("Date").copy()
    d["Date_Num"] = mdates.date2num(d["Date"])
    norm = mcolors.Normalize(vmin=d["Date_Num"].min(), vmax=d["Date_Num"].max())

    fig = plt.figure(figsize=(15, 6), dpi=150)
    ax = plt.axes(projection=ccrs.PlateCarree())

    lon_min, lon_max = d["Longitude"].min(), d["Longitude"].max()
    lat_min, lat_max = d["Latitude"].min(), d["Latitude"].max()
    lon_buffer = (lon_max - lon_min) * 0.2
    lat_buffer = (lat_max - lat_min) * 0.2
    ax.set_extent(
        [lon_min - lon_buffer, lon_max + lon_buffer, lat_min - lat_buffer, lat_max + lat_buffer],
        crs=ccrs.PlateCarree(),
    )

    ax.add_feature(cfeature.LAND, edgecolor="black", alpha=0.08)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, alpha=0.9)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.8, edgecolor="gray")

    gl = ax.gridlines(draw_labels=True, linestyle="--", linewidth=0.5, alpha=0.5, color="gray")
    gl.top_labels = False
    gl.right_labels = False
    gl.xformatter = LongitudeFormatter()
    gl.yformatter = LatitudeFormatter()

    gdf_faults.plot(ax=ax, color="red", linewidth=1.5, alpha=0.35, transform=ccrs.PlateCarree(), zorder=1)

    sc = ax.scatter(
        d["Longitude"], d["Latitude"], c=d["Date_Num"], cmap="coolwarm", norm=norm,
        s=400, edgecolor="black", linewidth=0.3, alpha=0.85, transform=ccrs.PlateCarree(), zorder=3,
    )
    ax.plot(d["Longitude"], d["Latitude"], color="gray", linewidth=2, alpha=0.35, transform=ccrs.PlateCarree(), zorder=2)

    ax.set_title("Spatio-Temporal Earthquake Migration (Color = Time)")
    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Latitude (deg N)")

    cbar = plt.colorbar(sc, ax=ax, pad=0.02, shrink=0.95)
    cbar.set_label("Year")
    years = np.arange(d["Date"].dt.year.min(), d["Date"].dt.year.max() + 1, year_step)
    cbar.set_ticks([mdates.date2num(pd.Timestamp(year=int(y), month=1, day=1)) for y in years])
    cbar.set_ticklabels([str(y) for y in years])

    _save_and_show(out_path)


def plot_time_vs_latitude(df: pd.DataFrame, out_path: str) -> None:
    """Time vs Latitude, color-coded by Longitude, marker size by magnitude."""
    d = df.sort_values("Date").copy()
    sizes = (d["Magnitude"] - d["Magnitude"].min() + 0.3) ** 2 * 35
    norm = mcolors.Normalize(vmin=d["Longitude"].min(), vmax=d["Longitude"].max())

    fig, ax = plt.subplots(figsize=(15, 5), dpi=150)

    sc = ax.scatter(
        d["Date"], d["Latitude"], c=d["Longitude"], cmap="coolwarm", norm=norm,
        s=sizes, alpha=0.85, edgecolor="black", linewidth=0.3, zorder=3,
    )
    ax.plot(d["Date"], d["Latitude"], color="gray", linewidth=1.0, alpha=0.30, zorder=2)

    ax.set_xlabel("Time")
    ax.set_ylabel("Latitude (deg N)")
    ax.set_title("Temporal Evolution of Earthquakes (Color = Longitude)")

    ax.xaxis.set_major_locator(mdates.YearLocator(base=5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.autofmt_xdate(rotation=0, ha="center")

    ax.grid(True, which="major", alpha=0.25)
    ax.grid(True, which="minor", alpha=0.10)

    cbar = plt.colorbar(sc, ax=ax, pad=0.015)
    cbar.set_label("Longitude (deg E)")

    _save_and_show(out_path)


def plot_time_vs_longitude(df: pd.DataFrame, out_path: str) -> None:
    """Time vs Longitude, color-coded by Latitude, marker size by magnitude."""
    d = df.sort_values("Date").copy()
    sizes = (d["Magnitude"] - d["Magnitude"].min() + 0.3) ** 2 * 35

    fig, ax = plt.subplots(figsize=(15, 7), dpi=150)

    sc = ax.scatter(
        d["Longitude"], d["Date"], c=d["Latitude"], cmap="viridis",
        s=sizes, alpha=0.8, edgecolor="black", linewidth=0.3, zorder=3,
    )
    ax.plot(d["Longitude"], d["Date"], color="gray", linewidth=1.0, alpha=0.35, zorder=2)

    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Time")
    ax.set_title("East-West Earthquake Migration (Time vs Longitude)")

    ax.yaxis.set_major_locator(mdates.YearLocator(base=5))
    ax.yaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, alpha=0.25)

    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Latitude (deg N)")

    _save_and_show(out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eq-file", default=DATA_CSV)
    parser.add_argument("--fault-file", default=FAULTS_TXT)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--magnitude-filter", type=float, default=MAGNITUDE_FILTER)
    parser.add_argument("--lat-min", type=float, default=LAT_MIN_FILTER)
    parser.add_argument("--lon-max", type=float, default=LON_MAX_FILTER)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    gdf_faults = parse_fault_lines(args.fault_file)
    df_filtered = load_and_filter_earthquakes(
        args.eq_file, args.lat_min, args.lon_max, args.magnitude_filter
    )
    gdf_faults = crop_faults_to_bbox(gdf_faults, df_filtered)

    plot_migration_map(df_filtered, gdf_faults, YEAR_STEP, os.path.join(args.output_dir, "time_mig_eq.png"))
    plot_time_vs_latitude(df_filtered, os.path.join(args.output_dir, "date_vs_latitude_color_longitude.png"))
    plot_time_vs_longitude(df_filtered, os.path.join(args.output_dir, "time_vs_longitude.png"))


if __name__ == "__main__":
    main()
