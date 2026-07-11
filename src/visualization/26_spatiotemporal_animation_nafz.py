#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spatio-Temporal Earthquake-Fault Animation (NAFZ)
================================================

Author  : mbs
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This script generates a high-resolution, frame-by-frame spatio-temporal
visualization of large earthquakes along the North Anatolian Fault Zone
(NAFZ) and compiles the frames into a video.

Earthquakes are progressively plotted in chronological order, colored
by occurrence time and scaled by magnitude. Active fault traces are
overlaid to emphasize the spatial relationship between seismicity and
fault geometry. Sequential connections and direction arrows are drawn
to highlight migration patterns.

MAIN OPERATIONS
---------------
- Parse multi-segment active fault polylines from text format
- Load earthquake catalog and enforce strict datetime parsing
- Apply a magnitude threshold filter
- Normalize event time for colormap mapping (coolwarm)
- Scale marker sizes exponentially with magnitude
- Generate incremental frames: historical earthquakes (faded), current
  earthquake (highlighted), sequential connection lines + direction arrows
- Add geographic context (land, coastlines, borders, gridlines)
- Export PNG frames and assemble them into a video (AVI)

INPUT FILES
-----------
- NAFZ.csv
    Required columns: Longitude, Latitude, Magnitude, Depth, Date
- fault_data.txt
    Active fault traces (lon-lat polylines)

PARAMETERS
----------
- MAGNITUDE_FILTER = 5
  Minimum magnitude included in the animation
- FPS = 2
  Frames per second for video output

OUTPUT
------
- frames_fay_NAFZ/frame_001.png, frame_002.png, ...
  (Uses a distinct directory from 25_spatiotemporal_animation_kahramanmaras.py,
  which previously wrote to the same "frames_fay_KK" folder -- running both
  scripts would have mixed/overwritten each other's frames.)
- earthquake_progress_nafz.avi
  Compiled animation video

USAGE
-----
Run directly:

    python 26_spatiotemporal_animation_nafz.py

NOTES
-----
- Designed purely for visualization; no seismic parameters are recomputed
- Safe to re-run; frame directory and video are overwritten consistently

LICENSE
-------
For academic and research use.
"""

import argparse
import logging
import os
import re

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cv2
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
DATA_CSV = "NAFZ.csv"
OUTPUT_DIR = "frames_fay_NAFZ"
VIDEO_OUT = "earthquake_progress_nafz.avi"

MAGNITUDE_FILTER = 5
FPS = 2

# Visual style
FRAME_COLOR = "#bdbdbd"  # light gray
FRAME_LW = 0.8
TITLE_FONTSIZE = 14
LEGEND_SCALE = 65
LEGEND_MAGNITUDES = [5, 6, 7]
YEAR_STEP = 5  # colorbar tick spacing in years

FIGSIZE = (14, 7)
DPI_FIG = 150
DPI_SAVE = 300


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


def load_earthquakes(path: str) -> pd.DataFrame:
    """Load the full earthquake catalog (unfiltered) with strict date parsing."""
    df = pd.read_csv(path)
    df = df[["Longitude", "Latitude", "Magnitude", "Depth", "Date"]].copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M:%S", errors="raise")
    logger.info("Earthquakes loaded: %d", len(df))
    return df


def filter_by_magnitude(df: pd.DataFrame, magnitude_filter: float) -> pd.DataFrame:
    """Filter by minimum magnitude and add a numeric date column for color mapping."""
    df_filtered = df[df["Magnitude"] > magnitude_filter].sort_values(by="Date").copy()
    if df_filtered.empty:
        raise RuntimeError(f"No earthquakes remain after filtering Magnitude > {magnitude_filter}")
    df_filtered["Date_Num"] = df_filtered["Date"].map(mdates.date2num)
    return df_filtered


def compute_year_ticks(df_filtered: pd.DataFrame, year_step: int):
    """Build colorbar tick positions/labels showing only whole years."""
    start_year = int(df_filtered["Date"].dt.year.min())
    end_year = int(df_filtered["Date"].dt.year.max())

    year_ticks = np.arange(start_year, end_year + 1, year_step)
    if len(year_ticks) == 0:
        year_ticks = np.array([start_year], dtype=int)

    year_tick_nums = [
        mdates.date2num(pd.Timestamp(year=int(y), month=1, day=1)) for y in year_ticks
    ]
    return year_ticks, year_tick_nums


def render_frame(step, df_filtered, gdf_faults, extent, norm, cmap, magnitude_min,
                  magnitude_filter, year_ticks, year_tick_nums, out_path):
    """Render and save a single 'box layout' animation frame."""
    df_step = df_filtered.iloc[:step]
    last_eq = df_step.iloc[-1]
    marker_sizes = np.exp(df_step["Magnitude"] - magnitude_min) * 100

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI_FIG)
    gs = fig.add_gridspec(
        nrows=3, ncols=2,
        height_ratios=[0.18, 1.00, 0.28],  # title, map, legend
        width_ratios=[1.00, 0.05],  # map, colorbar
        left=0.05, right=0.95, top=0.95, bottom=0.08,
        wspace=0.10, hspace=0.12,
    )

    ax_title = fig.add_subplot(gs[0, :])
    ax_map = fig.add_subplot(gs[1, 0], projection=ccrs.PlateCarree())
    cax = fig.add_subplot(gs[1, 1])
    ax_leg = fig.add_subplot(gs[2, 0])
    ax_empty = fig.add_subplot(gs[2, 1])

    # --- Title box ---
    ax_title.set_xticks([])
    ax_title.set_yticks([])
    for sp in ax_title.spines.values():
        sp.set_visible(False)
        sp.set_color(FRAME_COLOR)
        sp.set_linewidth(FRAME_LW)

    title_txt = (
        f"Magnitude > {magnitude_filter} | ({step}/{len(df_filtered)}) | "
        f"Magnitude: {last_eq['Magnitude']:.2f} | Date: {last_eq['Date']:%Y-%m-%d %H:%M:%S}"
    )
    ax_title.text(0.5, 0.5, title_txt, ha="center", va="center", fontsize=TITLE_FONTSIZE)

    # --- Map box ---
    ax_map.set_extent(extent, crs=ccrs.PlateCarree())
    ax_map.add_feature(cfeature.LAND, edgecolor="black", alpha=0.1)
    ax_map.add_feature(cfeature.COASTLINE, linewidth=0.6)
    ax_map.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.6, edgecolor="gray")

    gl = ax_map.gridlines(draw_labels=True, linestyle="--", linewidth=0.5, alpha=0.5, color="gray")
    gl.top_labels = False
    gl.right_labels = False
    gl.xformatter = LongitudeFormatter()
    gl.yformatter = LatitudeFormatter()

    gdf_faults.plot(ax=ax_map, color="red", linewidth=1.2, alpha=0.25)

    scatter_all = ax_map.scatter(
        df_step["Longitude"], df_step["Latitude"],
        s=marker_sizes, c=df_step["Date_Num"], cmap=cmap, norm=norm,
        edgecolor="black", alpha=0.70, transform=ccrs.PlateCarree(), zorder=4,
    )

    ax_map.scatter(
        last_eq["Longitude"], last_eq["Latitude"],
        s=float(marker_sizes.iloc[-1]), c="yellow", edgecolor="black",
        alpha=1.0, transform=ccrs.PlateCarree(), zorder=6,
    )

    # Sequential connection lines + direction arrows between consecutive events
    if len(df_step) >= 2:
        for i in range(len(df_step) - 1):
            lon1, lat1 = df_step.iloc[i]["Longitude"], df_step.iloc[i]["Latitude"]
            lon2, lat2 = df_step.iloc[i + 1]["Longitude"], df_step.iloc[i + 1]["Latitude"]
            color = cmap(norm(df_step.iloc[i]["Date_Num"]))
            is_latest_segment = i >= len(df_step) - 2

            ax_map.plot(
                [lon1, lon2], [lat1, lat2], color=color, linewidth=2,
                alpha=0.8 if is_latest_segment else 0.2,
                transform=ccrs.PlateCarree(), zorder=2,
            )
            ax_map.quiver(
                lon1, lat1, lon2 - lon1, lat2 - lat1,
                angles="xy", scale_units="xy", scale=5, color=color,
                alpha=1.0 if is_latest_segment else 0.5,
                width=0.005, headwidth=8, headlength=10,
                transform=ccrs.PlateCarree(), zorder=3,
            )

    for sp in ax_map.spines.values():
        sp.set_visible(True)
        sp.set_color(FRAME_COLOR)
        sp.set_linewidth(FRAME_LW)

    # --- Colorbar (outside, right of map; year ticks only) ---
    cbar = fig.colorbar(scatter_all, cax=cax, orientation="vertical")
    cbar.set_label("Earthquake Date")
    cbar.set_ticks(year_tick_nums)
    cbar.set_ticklabels([str(int(y)) for y in year_ticks])
    cbar.ax.set_ylim(norm.vmin, norm.vmax)
    cbar.ax.axhline(y=float(last_eq["Date_Num"]), color="black", linewidth=2.5)

    # --- Legend (outside, below map) ---
    ax_leg.set_xticks([])
    ax_leg.set_yticks([])
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)
    for sp in ax_leg.spines.values():
        sp.set_visible(True)
        sp.set_color(FRAME_COLOR)
        sp.set_linewidth(FRAME_LW)

    ax_leg.text(0.02, 0.78, "Earthquake Magnitude", fontsize=11, va="center")

    legend_sizes = np.exp(np.array(LEGEND_MAGNITUDES) - magnitude_min) * LEGEND_SCALE
    x0, dx, y = 0.25, 0.22, 0.40
    for k, (mag, size) in enumerate(zip(LEGEND_MAGNITUDES, legend_sizes)):
        x = x0 + k * dx
        ax_leg.scatter(x, y, s=size, c="gray", edgecolors="black", alpha=0.7)
        ax_leg.text(x + 0.07, y, f"Magnitude {mag}", va="center", fontsize=10)

    ax_empty.axis("off")

    fig.savefig(out_path, dpi=DPI_SAVE)
    plt.close(fig)


def generate_animation_frames(df_full, df_filtered, gdf_faults, magnitude_filter, output_dir):
    """Generate one PNG frame per earthquake, showing cumulative seismicity.

    The map extent is computed from the FULL (unfiltered) catalog,
    matching the original script's behavior.
    """
    os.makedirs(output_dir, exist_ok=True)

    lat_min_all, lat_max_all = df_full["Latitude"].min(), df_full["Latitude"].max()
    lon_min_all, lon_max_all = df_full["Longitude"].min(), df_full["Longitude"].max()
    lat_buffer = (lat_max_all - lat_min_all) * 0.2
    lon_buffer = (lon_max_all - lon_min_all) * 0.2
    extent = [
        lon_min_all - lon_buffer, lon_max_all + lon_buffer,
        lat_min_all - lat_buffer, lat_max_all + lat_buffer,
    ]

    norm = mcolors.Normalize(vmin=df_filtered["Date_Num"].min(), vmax=df_filtered["Date_Num"].max())
    cmap = plt.cm.coolwarm
    magnitude_min = df_filtered["Magnitude"].min()
    year_ticks, year_tick_nums = compute_year_ticks(df_filtered, YEAR_STEP)

    total = len(df_filtered)
    for step in range(1, total + 1):
        out_path = os.path.join(output_dir, f"frame_{step:03d}.png")
        render_frame(
            step, df_filtered, gdf_faults, extent, norm, cmap, magnitude_min,
            magnitude_filter, year_ticks, year_tick_nums, out_path,
        )
        if step % 25 == 0 or step == total:
            logger.info("Rendered frame %d/%d", step, total)

    logger.info("Frame generation complete: %s (%d frames)", output_dir, total)


def _extract_frame_number(filename: str) -> int:
    match = re.search(r"\d+", filename)
    return int(match.group()) if match else 10**9


def assemble_video(frame_dir: str, video_out: str, fps: int) -> None:
    """Assemble the generated PNG frames into an AVI video using OpenCV."""
    frame_files = sorted(
        (f for f in os.listdir(frame_dir) if f.lower().endswith(".png")),
        key=_extract_frame_number,
    )
    if not frame_files:
        raise RuntimeError(f"No PNG frames found in {frame_dir}")

    first_frame = cv2.imread(os.path.join(frame_dir, frame_files[0]))
    height, width = first_frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    video = cv2.VideoWriter(video_out, fourcc, fps, (width, height))

    for filename in frame_files:
        img = cv2.imread(os.path.join(frame_dir, filename))
        if img is None:
            continue
        if img.shape[:2] != (height, width):
            img = cv2.resize(img, (width, height))
        video.write(img)

    video.release()
    logger.info("Video created: %s", video_out)
    logger.info(
        "To convert to a widely-compatible MP4: "
        "ffmpeg -i %s -c:v libx264 -preset slow -crf 23 -c:a aac -b:a 128k %s",
        video_out, os.path.splitext(video_out)[0] + ".mp4",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eq-file", default=DATA_CSV)
    parser.add_argument("--fault-file", default=FAULTS_TXT)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--video-out", default=VIDEO_OUT)
    parser.add_argument("--magnitude-filter", type=float, default=MAGNITUDE_FILTER)
    parser.add_argument("--fps", type=int, default=FPS)
    return parser.parse_args()


def main():
    args = parse_args()

    gdf_faults = parse_fault_lines(args.fault_file)
    df_full = load_earthquakes(args.eq_file)

    min_lon, max_lon = df_full["Longitude"].min(), df_full["Longitude"].max()
    min_lat, max_lat = df_full["Latitude"].min(), df_full["Latitude"].max()
    bbox = box(min_lon, min_lat, max_lon, max_lat)
    gdf_faults = gdf_faults[gdf_faults.geometry.intersects(bbox)]
    logger.info("Fault segments after bbox filter: %d", len(gdf_faults))

    df_filtered = filter_by_magnitude(df_full, args.magnitude_filter)

    generate_animation_frames(df_full, df_filtered, gdf_faults, args.magnitude_filter, args.output_dir)
    assemble_video(args.output_dir, args.video_out, args.fps)


if __name__ == "__main__":
    main()
