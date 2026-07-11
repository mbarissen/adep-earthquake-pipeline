#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spatio-Temporal Earthquake Animation Along Active Faults (Kahramanmaras)
========================================================================

Author  : mbs
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This script generates a frame-by-frame spatio-temporal visualization of
earthquake occurrence along active fault systems and compiles these
frames into a video-ready sequence.

Earthquakes are progressively added in chronological order, colored by
event time and scaled by magnitude. Active fault traces are overlaid to
highlight the spatial relationship between seismicity and fault
geometry. The most recent earthquake at each frame is emphasized to
visualize rupture migration through time.

MAIN OPERATIONS
---------------
- Parse active fault polylines from text format
- Load earthquake catalog and convert dates to datetime
- Apply a magnitude threshold filter
- Automatically determine map extent from seismicity
- Normalize earthquake occurrence time for color mapping
- Scale marker size exponentially with magnitude
- Generate incremental frames (past earthquakes faded, latest highlighted)
- Add geographic context (coastlines, borders, gridlines)
- Export high-resolution PNG frames for video compilation

INPUT FILES
-----------
- NAFZ.csv
    Required columns: Longitude, Latitude, Magnitude, Depth, Date
- fault_data.txt
    Active fault traces (lon-lat polylines)

PARAMETERS
----------
- MAGNITUDE_FILTER = 5.0
  Minimum earthquake magnitude included in the animation

OUTPUT
------
- frames_fay_KK/frame_001.png, frame_002.png, ...
  Combine into a video with, e.g.:
      ffmpeg -framerate 5 -i frame_%03d.png -c:v libx264 output.mp4

USAGE
-----
Run directly:

    python 25_spatiotemporal_animation_kahramanmaras.py

NOTES
-----
- Designed for visualization; no seismic parameters are recomputed
- Frame resolution and DPI are publication-quality
- Safe to re-run; frame directory is overwritten consistently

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
EQ_FILE = "NAFZ.csv"
FAULT_FILE = "fault_data.txt"
OUTPUT_DIR = "frames_fay_KK"
MAGNITUDE_FILTER = 5.0
LEGEND_MAGNITUDES = [5, 6, 7]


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

    return gpd.GeoDataFrame(geometry=[LineString(seg) for seg in segments], crs="EPSG:4326")


def load_earthquakes(path: str) -> pd.DataFrame:
    """Load the full earthquake catalog (unfiltered)."""
    df = pd.read_csv(path)
    df = df[["Longitude", "Latitude", "Magnitude", "Depth", "Date"]]
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M:%S")
    return df


def filter_by_magnitude(df: pd.DataFrame, magnitude_filter: float) -> pd.DataFrame:
    """Filter by minimum magnitude and add a numeric date column for color mapping."""
    df_filtered = df[df["Magnitude"] > magnitude_filter].sort_values("Date").copy()
    df_filtered["Date_Num"] = df_filtered["Date"].map(mdates.date2num)
    return df_filtered


def draw_size_legend(fig, ax, magnitude_min: float, legend_magnitudes=LEGEND_MAGNITUDES) -> None:
    """Draw a compact marker-size legend for magnitude in the corner of the figure."""
    legend_sizes = np.exp(np.array(legend_magnitudes) - magnitude_min) * 65

    legend_ax = fig.add_axes([
        ax.get_position().x1 - 0.13,
        ax.get_position().y0 + 0.05,
        0.10,
        0.10,
    ])
    legend_ax.set_xlim(0, 1)
    legend_ax.set_ylim(0, 1)
    legend_ax.axis("off")

    y_positions = [0.75, 0.45, 0.2]
    for mag, size, y in zip(legend_magnitudes, legend_sizes, y_positions):
        legend_ax.scatter(0.5, y, s=size, c="gray", edgecolors="black")
        legend_ax.text(0.65, y, f"Magnitude {mag}", va="center", fontsize=8)

    legend_ax.set_title("Earthquake Magnitude", fontsize=9)


def render_frame(step: int, df_filtered: pd.DataFrame, gdf_faults: gpd.GeoDataFrame,
                  extent, norm, cmap, magnitude_min: float, magnitude_filter: float,
                  out_path: str) -> None:
    """Render and save a single animation frame (earthquakes up to `step`)."""
    lon_min, lon_max, lat_min, lat_max = extent

    df_step = df_filtered.iloc[:step]
    last_eq = df_step.iloc[-1]
    marker_sizes = np.exp(df_step["Magnitude"] - magnitude_min) * 100

    fig, ax = plt.subplots(figsize=(12, 10), subplot_kw={"projection": ccrs.PlateCarree()})

    gdf_faults.plot(ax=ax, color="red", linewidth=1.5, alpha=0.3)

    # Past earthquakes (faded)
    if step > 1:
        ax.scatter(
            df_step["Longitude"][:-1], df_step["Latitude"][:-1],
            s=marker_sizes[:-1], c=df_step["Date_Num"][:-1],
            cmap=cmap, norm=norm, edgecolor="black", alpha=0.2,
            transform=ccrs.PlateCarree(),
        )

    # Latest earthquake (highlighted)
    ax.scatter(
        last_eq["Longitude"], last_eq["Latitude"],
        s=marker_sizes.iloc[-1], c="yellow", edgecolor="black", zorder=3,
        transform=ccrs.PlateCarree(),
    )

    lat_buf = (lat_max - lat_min) * 0.2
    lon_buf = (lon_max - lon_min) * 0.2
    ax.set_extent([lon_min - lon_buf, lon_max + lon_buf, lat_min - lat_buf, lat_max + lat_buf], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, alpha=0.1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5)

    gl = ax.gridlines(draw_labels=True, linestyle="--", alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False
    gl.xformatter = LongitudeFormatter()
    gl.yformatter = LatitudeFormatter()

    # Full scatter (drives the colorbar) drawn on top
    sc = ax.scatter(
        df_step["Longitude"], df_step["Latitude"],
        s=marker_sizes, c=df_step["Date_Num"], cmap=cmap, norm=norm,
        edgecolor="black", alpha=0.7, transform=ccrs.PlateCarree(),
    )

    cbar = plt.colorbar(sc, ax=ax, fraction=0.02, pad=0.05)
    cbar.set_label("Earthquake Date")
    ticks = np.linspace(norm.vmin, norm.vmax, 5)
    cbar.set_ticks(ticks)
    cbar.ax.set_yticklabels([mdates.num2date(t).strftime("%Y") for t in ticks])
    cbar.ax.axhline(last_eq["Date_Num"], color="black", linewidth=3)

    draw_size_legend(fig, ax, magnitude_min)

    plt.title(
        f"Magnitude > {magnitude_filter} | ({step}/{len(df_filtered)}) | "
        f"Magnitude: {last_eq['Magnitude']:.2f} | "
        f"Date: {last_eq['Date'].strftime('%Y-%m-%d %H:%M:%S')}"
    )

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_animation_frames(df_full: pd.DataFrame, df_filtered: pd.DataFrame,
                               gdf_faults: gpd.GeoDataFrame, magnitude_filter: float,
                               output_dir: str) -> None:
    """Generate one PNG frame per earthquake, showing cumulative seismicity.

    Note: the map extent is computed from the FULL (unfiltered) catalog,
    matching the original script's behavior, so the frames show the
    full seismicity region even though only events above
    `magnitude_filter` are plotted.
    """
    os.makedirs(output_dir, exist_ok=True)

    lat_min, lat_max = df_full["Latitude"].min(), df_full["Latitude"].max()
    lon_min, lon_max = df_full["Longitude"].min(), df_full["Longitude"].max()
    extent = (lon_min, lon_max, lat_min, lat_max)

    norm = mcolors.Normalize(vmin=df_filtered["Date_Num"].min(), vmax=df_filtered["Date_Num"].max())
    cmap = plt.cm.coolwarm
    magnitude_min = df_filtered["Magnitude"].min()

    total = len(df_filtered)
    for step in range(1, total + 1):
        out_path = os.path.join(output_dir, f"frame_{step:03d}.png")
        render_frame(step, df_filtered, gdf_faults, extent, norm, cmap, magnitude_min, magnitude_filter, out_path)
        if step % 25 == 0 or step == total:
            logger.info("Rendered frame %d/%d", step, total)

    logger.info("Frame generation complete: %s (%d frames)", output_dir, total)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eq-file", default=EQ_FILE)
    parser.add_argument("--fault-file", default=FAULT_FILE)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--magnitude-filter", type=float, default=MAGNITUDE_FILTER)
    return parser.parse_args()


def main():
    args = parse_args()

    gdf_faults = parse_fault_lines(args.fault_file)
    df_full = load_earthquakes(args.eq_file)
    df_filtered = filter_by_magnitude(df_full, args.magnitude_filter)

    # Restrict fault traces to the FULL catalog's bounding box (visualization only),
    # matching the original script's behavior.
    lat_min, lat_max = df_full["Latitude"].min(), df_full["Latitude"].max()
    lon_min, lon_max = df_full["Longitude"].min(), df_full["Longitude"].max()
    bbox = box(lon_min, lat_min, lon_max, lat_max)
    gdf_faults = gdf_faults[gdf_faults.geometry.intersects(bbox)]

    generate_animation_frames(df_full, df_filtered, gdf_faults, args.magnitude_filter, args.output_dir)


if __name__ == "__main__":
    main()
