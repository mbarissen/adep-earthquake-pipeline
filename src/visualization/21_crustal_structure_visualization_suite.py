#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Integrated Crustal Structure & Earthquake Visualization Suite
=============================================================

Author  : mbs
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This unified script generates a comprehensive set of time-series and
map-based visualizations linking earthquake parameters with crustal
structure metrics.

It consolidates multiple legacy plotting scripts into a single,
reproducible workflow to analyze relationships among earthquake depth,
crustal thickness (H_CA), normalized depth ratios, and spatial
distributions. All figures are designed to be publication-ready.

MERGED LEGACY SCRIPTS
---------------------
- PLT_crustal_depth_ratio.py
- PLT_depth_over_hca_minus_depth_LINEAR.py
- PLT_map_gen_crust_depth.py
- PLT_map_gen_crust_depth_ratio.py
- PLT_map_gen_depth.py
- PLT_map_gen_eq.py
- PLT_map_gen_interpolate_hca.py
- PLT_marmara_eq.py

MAIN CAPABILITIES
-----------------
- Automatic loading and normalization of earthquake coordinates
- Crustal thickness data cleaning (H_CA > 0)
- Dynamic map extent determination from earthquake distribution
- Linear interpolation of scattered data onto regular grids
- Time-series plots: H_CA - Depth, Depth / (H_CA - Depth) (linear & log)
- Spatial heatmaps: Depth, H_CA - Depth, ratio (linear & log10),
  interpolated crustal thickness (H_CA_KNN)
- Overlay of crustal observation stations
- Simple epicenter-only maps

INPUT FILES
-----------
- K_Encoded_with_crustal_and_fault.csv
  Output of 12_add_fault_proximity_features.py.
  Required columns: Latitude, Longitude, Depth, h_ca_knn,
  hca_minus_depth, depth_over_hca_minus_depth, Date (or equivalent)
- crus_th.csv
  Required columns: Latitude, Longitude, H_CA

OUTPUT (written under OUTPUT_DIR)
------
Time-series figures:
- timeseries_hca_minus_depth.png
- timeseries_depth_over_hca_minus_depth.png
- timeseries_depth_over_hca_minus_depth_log.png

Map figures:
- map_depth_over_hca_minus_depth_LINEAR.png
- map_crustal_thickness_minus_depth.png
- map_depth_over_hca_minus_depth_LOG10.png
- map_depth.png
- map_interpolated_crustal_thickness.png
- earthquakes_epicenters_black.png
- earthquakes_epicenters_red.png

USAGE
-----
Run directly:

    python 21_crustal_structure_visualization_suite.py

NOTES
-----
- All spatial calculations are performed in geographic CRS (EPSG:4326)
  with visualization via Cartopy PlateCarree
- Interpolation uses linear griddata for stability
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
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.interpolate import griddata

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
EQ_FILE = "K_Encoded_with_crustal_and_fault.csv"
CRUST_FILE = "crus_th.csv"
OUTPUT_DIR = "."

# Region label used consistently across all figure titles. (Previously
# some titles said "Kahramanmaras" and others "Marmara" inconsistently
# for the same dataset -- unified here into a single configurable label.)
REGION_LABEL = "Marmara & NAFZ"

# Whether to display plots interactively in addition to saving them.
SHOW_PLOTS = False


# -----------------------------------------------------------------------------
# Shared helpers
# -----------------------------------------------------------------------------
def load_eq_df(eq_file: str = EQ_FILE) -> pd.DataFrame:
    """Load the earthquake dataset and normalize Latitude/Longitude naming."""
    df = pd.read_csv(eq_file)
    df = df.rename(columns={"latitude": "Latitude", "longitude": "Longitude"})
    return df


def load_crust_df(crust_file: str = CRUST_FILE) -> pd.DataFrame:
    """Load the crustal thickness grid and drop non-physical (<=0) values."""
    crust_df = pd.read_csv(crust_file)
    thick_col = "H_CA"

    if thick_col not in crust_df.columns:
        raise ValueError(f"Column '{thick_col}' not found in {crust_file}.")

    return crust_df[crust_df[thick_col] > 0]


def get_extent_from_eq(eq_df: pd.DataFrame, pad: float = 0.2):
    """Compute map extent (with padding) from the earthquake coordinates."""
    lats = eq_df["Latitude"].values
    lons = eq_df["Longitude"].values

    mask = np.isfinite(lats) & np.isfinite(lons)
    lats = lats[mask]
    lons = lons[mask]

    lat_min, lat_max = lats.min() - pad, lats.max() + pad
    lon_min, lon_max = lons.min() - pad, lons.max() + pad
    return lat_min, lat_max, lon_min, lon_max


def make_grid(lat_min, lat_max, lon_min, lon_max, nlat=200, nlon=200):
    """Build a regular lat/lon grid over the given extent."""
    lat_grid = np.linspace(lat_min, lat_max, nlat)
    lon_grid = np.linspace(lon_min, lon_max, nlon)
    Lon, Lat = np.meshgrid(lon_grid, lat_grid)
    return lat_grid, lon_grid, Lon, Lat


def crop_crust_to_extent(crust_df: pd.DataFrame, lat_min, lat_max, lon_min, lon_max):
    """Crop crustal observation stations to the earthquake region extent."""
    lats_c = crust_df["Latitude"].values
    lons_c = crust_df["Longitude"].values

    mask = (
        (lats_c >= lat_min) & (lats_c <= lat_max)
        & (lons_c >= lon_min) & (lons_c <= lon_max)
    )
    return lats_c[mask], lons_c[mask]


def base_map(ax, lon_min, lon_max, lat_min, lat_max):
    """Draw the Cartopy base map (land/ocean/coastline/borders + gridlines)."""
    ax.add_feature(cfeature.LAND, facecolor="#f2f2f2")
    ax.add_feature(cfeature.OCEAN, facecolor="#d0e6ff")
    ax.add_feature(cfeature.LAKES, facecolor="#d0e6ff")
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.8)
    ax.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.7)

    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    gl = ax.gridlines(draw_labels=True, linestyle="--", linewidth=0.5, color="gray", alpha=0.7)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator(np.linspace(lon_min, lon_max, 6))
    gl.ylocator = mticker.FixedLocator(np.linspace(lat_min, lat_max, 6))
    gl.xlabel_style = {"size": 9}
    gl.ylabel_style = {"size": 9}
    return gl


def interpolate_to_grid(lats, lons, vals, Lon, Lat):
    """Interpolate scattered point data onto a regular grid (linear method)."""
    points = np.column_stack((lons, lats))
    return griddata(points, vals, (Lon, Lat), method="linear")


def detect_date_column(df: pd.DataFrame) -> str:
    """Auto-detect the date column among common naming variants."""
    for candidate in ["Date", "date", "Time", "time", "OriginTime", "origin_time"]:
        if candidate in df.columns:
            return candidate
    raise ValueError("No date column found; please specify one manually.")


def _save_and_show(out_path: str) -> None:
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    if SHOW_PLOTS:
        plt.show()
    plt.close()
    logger.info("Wrote %s", out_path)


def _heatmap_figure(lon_grid, lat_grid, grid_values, lats_c_plot, lons_c_plot,
                     lat_min, lat_max, lon_min, lon_max, colorbar_label, title):
    """Shared boilerplate for the pcolormesh-based heatmap figures."""
    fig = plt.figure(figsize=(10, 8))
    ax = plt.axes(projection=ccrs.PlateCarree())
    base_map(ax, lon_min, lon_max, lat_min, lat_max)

    hm = ax.pcolormesh(
        lon_grid, lat_grid, grid_values,
        cmap="turbo", shading="auto", transform=ccrs.PlateCarree(),
    )
    cbar = plt.colorbar(hm, ax=ax, shrink=0.7)
    cbar.set_label(colorbar_label)

    ax.scatter(
        lons_c_plot, lats_c_plot,
        marker="^", facecolors="none", edgecolors="k", s=30, alpha=0.7,
        transform=ccrs.PlateCarree(), label="Crust Observation Stations",
    )

    plt.title(title)
    plt.legend(loc="lower left")
    return fig, ax


# -----------------------------------------------------------------------------
# 1. Time-series plots
# -----------------------------------------------------------------------------
def plot_crust_depth_ratio_timeseries(eq_df: pd.DataFrame, output_dir: str) -> None:
    """Time series of hca_minus_depth and depth_over_hca_minus_depth.

    (Formerly: PLT_crustal_depth_ratio.py)
    """
    date_col = detect_date_column(eq_df)
    df = eq_df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # 1) hca_minus_depth vs time
    df_clean = df.dropna(subset=[date_col, "hca_minus_depth"])
    plt.figure(figsize=(12, 5))
    plt.plot(df_clean[date_col], df_clean["hca_minus_depth"], marker="o", markersize=3, linestyle="-", alpha=0.8)
    plt.xlabel("Date")
    plt.ylabel("Km")
    plt.title("Crustal Thickness minus Depth")
    plt.grid(True)
    _save_and_show(os.path.join(output_dir, "timeseries_hca_minus_depth.png"))

    if "depth_over_hca_minus_depth" not in df.columns:
        return

    # 2) depth_over_hca_minus_depth (linear)
    df_clean = df.dropna(subset=[date_col, "depth_over_hca_minus_depth"])
    plt.figure(figsize=(12, 5))
    plt.plot(df_clean[date_col], df_clean["depth_over_hca_minus_depth"], marker="o", markersize=3, linestyle="-", alpha=0.8)
    plt.xlabel("Date")
    plt.ylabel("Ratio")
    plt.title("Depth / (Crustal Thickness - Earthquake Depth)")
    plt.grid(True)
    _save_and_show(os.path.join(output_dir, "timeseries_depth_over_hca_minus_depth.png"))

    # 3) depth_over_hca_minus_depth (log y-scale)
    plt.figure(figsize=(12, 5))
    plt.plot(df_clean[date_col], df_clean["depth_over_hca_minus_depth"], marker="o", markersize=3, linestyle="-", alpha=0.8)
    plt.xlabel("Date")
    plt.ylabel("Ratio (log scale)")
    plt.title("Depth / (Crustal Thickness - Earthquake Depth) - Time Series (log)")
    plt.yscale("log")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    _save_and_show(os.path.join(output_dir, "timeseries_depth_over_hca_minus_depth_log.png"))


# -----------------------------------------------------------------------------
# 2. Map: ratio (linear)
# -----------------------------------------------------------------------------
def plot_map_depth_over_hca_minus_depth_linear(eq_df: pd.DataFrame, crust_df: pd.DataFrame, output_dir: str) -> None:
    """Map of Depth / (H_CA_knn - Depth), linear scale.

    (Formerly: PLT_depth_over_hca_minus_depth_LINEAR.py)
    """
    if "depth_over_hca_minus_depth" not in eq_df.columns:
        raise ValueError("Column 'depth_over_hca_minus_depth' not found.")

    lats_e, lons_e = eq_df["Latitude"].values, eq_df["Longitude"].values
    vals_e = eq_df["depth_over_hca_minus_depth"].values
    valid = np.isfinite(vals_e)
    lats_e, lons_e, vals_e = lats_e[valid], lons_e[valid], vals_e[valid]

    lat_min, lat_max, lon_min, lon_max = get_extent_from_eq(eq_df)
    lat_grid, lon_grid, Lon, Lat = make_grid(lat_min, lat_max, lon_min, lon_max)
    grid_ratio = interpolate_to_grid(lats_e, lons_e, vals_e, Lon, Lat)
    lats_c_plot, lons_c_plot = crop_crust_to_extent(crust_df, lat_min, lat_max, lon_min, lon_max)

    _heatmap_figure(
        lon_grid, lat_grid, grid_ratio, lats_c_plot, lons_c_plot,
        lat_min, lat_max, lon_min, lon_max,
        colorbar_label="Depth / (Crustal thickness - Depth)",
        title=f"{REGION_LABEL} - Depth / (Crustal Thickness - Depth) (Linear)",
    )
    _save_and_show(os.path.join(output_dir, "map_depth_over_hca_minus_depth_LINEAR.png"))


# -----------------------------------------------------------------------------
# 3. Map: H_CA - Depth
# -----------------------------------------------------------------------------
def plot_map_crust_thickness_minus_depth(eq_df: pd.DataFrame, crust_df: pd.DataFrame, output_dir: str) -> None:
    """Map of H_CA_knn - Depth (hca_minus_depth).

    (Formerly: PLT_map_gen_crust_depth.py)
    """
    if "hca_minus_depth" not in eq_df.columns:
        raise ValueError("Column 'hca_minus_depth' not found.")

    lats_e, lons_e = eq_df["Latitude"].values, eq_df["Longitude"].values
    vals_e = eq_df["hca_minus_depth"].values
    valid = np.isfinite(vals_e)
    lats_e, lons_e, vals_e = lats_e[valid], lons_e[valid], vals_e[valid]

    lat_min, lat_max, lon_min, lon_max = get_extent_from_eq(eq_df)
    lat_grid, lon_grid, Lon, Lat = make_grid(lat_min, lat_max, lon_min, lon_max)
    grid_val = interpolate_to_grid(lats_e, lons_e, vals_e, Lon, Lat)
    lats_c_plot, lons_c_plot = crop_crust_to_extent(crust_df, lat_min, lat_max, lon_min, lon_max)

    _heatmap_figure(
        lon_grid, lat_grid, grid_val, lats_c_plot, lons_c_plot,
        lat_min, lat_max, lon_min, lon_max,
        colorbar_label="Crustal thickness - Earthquake depth (km)",
        title=f"{REGION_LABEL} - Crustal Thickness minus Earthquake Depth (Heatmap)",
    )
    _save_and_show(os.path.join(output_dir, "map_crustal_thickness_minus_depth.png"))


# -----------------------------------------------------------------------------
# 4. Map: ratio (log10)
# -----------------------------------------------------------------------------
def plot_map_depth_over_hca_minus_depth_log(eq_df: pd.DataFrame, crust_df: pd.DataFrame, output_dir: str) -> None:
    """Map of log10(Depth / (H_CA_knn - Depth)).

    (Formerly: PLT_map_gen_crust_depth_ratio.py)
    """
    if "depth_over_hca_minus_depth" not in eq_df.columns:
        raise ValueError("Column 'depth_over_hca_minus_depth' not found.")

    lats_e, lons_e = eq_df["Latitude"].values, eq_df["Longitude"].values
    vals_e = eq_df["depth_over_hca_minus_depth"].values
    valid = np.isfinite(vals_e)
    lats_e, lons_e, vals_e = lats_e[valid], lons_e[valid], vals_e[valid]

    lat_min, lat_max, lon_min, lon_max = get_extent_from_eq(eq_df)
    lat_grid, lon_grid, Lon, Lat = make_grid(lat_min, lat_max, lon_min, lon_max)
    grid_ratio = interpolate_to_grid(lats_e, lons_e, vals_e, Lon, Lat)
    grid_ratio_log = np.log10(grid_ratio)
    lats_c_plot, lons_c_plot = crop_crust_to_extent(crust_df, lat_min, lat_max, lon_min, lon_max)

    _heatmap_figure(
        lon_grid, lat_grid, grid_ratio_log, lats_c_plot, lons_c_plot,
        lat_min, lat_max, lon_min, lon_max,
        colorbar_label="log10 Depth / (Crustal thickness - Depth)",
        title=f"{REGION_LABEL} - log10 Depth / (Crustal Thickness - Depth)",
    )
    _save_and_show(os.path.join(output_dir, "map_depth_over_hca_minus_depth_LOG10.png"))


# -----------------------------------------------------------------------------
# 5. Map: earthquake depth
# -----------------------------------------------------------------------------
def plot_map_depth(eq_df: pd.DataFrame, crust_df: pd.DataFrame, output_dir: str) -> None:
    """Map of earthquake depth (km).

    (Formerly: PLT_map_gen_depth.py)
    """
    if "Depth" not in eq_df.columns:
        raise ValueError("Column 'Depth' not found.")

    lats_e, lons_e = eq_df["Latitude"].values, eq_df["Longitude"].values
    vals_e = eq_df["Depth"].values
    valid = np.isfinite(vals_e)
    lats_e, lons_e, vals_e = lats_e[valid], lons_e[valid], vals_e[valid]

    lat_min, lat_max, lon_min, lon_max = get_extent_from_eq(eq_df)
    lat_grid, lon_grid, Lon, Lat = make_grid(lat_min, lat_max, lon_min, lon_max)
    grid_depth = interpolate_to_grid(lats_e, lons_e, vals_e, Lon, Lat)
    lats_c_plot, lons_c_plot = crop_crust_to_extent(crust_df, lat_min, lat_max, lon_min, lon_max)

    _heatmap_figure(
        lon_grid, lat_grid, grid_depth, lats_c_plot, lons_c_plot,
        lat_min, lat_max, lon_min, lon_max,
        colorbar_label="Depth (km)",
        title=f"{REGION_LABEL} - Earthquake Depth (Heatmap)",
    )
    _save_and_show(os.path.join(output_dir, "map_depth.png"))


# -----------------------------------------------------------------------------
# 6. Map: interpolated crustal thickness (H_CA_KNN)
# -----------------------------------------------------------------------------
def plot_map_interpolated_hca(eq_df: pd.DataFrame, crust_df: pd.DataFrame, output_dir: str) -> None:
    """Map of interpolated crustal thickness (h_ca_knn) beneath epicenters.

    (Formerly: PLT_map_gen_interpolate_hca.py)
    """
    if "h_ca_knn" not in eq_df.columns:
        raise ValueError("Column 'h_ca_knn' not found.")

    lats_e, lons_e = eq_df["Latitude"].values, eq_df["Longitude"].values
    vals_e = eq_df["h_ca_knn"].values
    valid = np.isfinite(vals_e)
    lats_e, lons_e, vals_e = lats_e[valid], lons_e[valid], vals_e[valid]

    lat_min, lat_max, lon_min, lon_max = get_extent_from_eq(eq_df)
    lat_grid, lon_grid, Lon, Lat = make_grid(lat_min, lat_max, lon_min, lon_max)
    grid_hca = interpolate_to_grid(lats_e, lons_e, vals_e, Lon, Lat)
    lats_c_plot, lons_c_plot = crop_crust_to_extent(crust_df, lat_min, lat_max, lon_min, lon_max)

    _heatmap_figure(
        lon_grid, lat_grid, grid_hca, lats_c_plot, lons_c_plot,
        lat_min, lat_max, lon_min, lon_max,
        colorbar_label="Interpolated crustal thickness (km)",
        title=f"{REGION_LABEL} - Interpolated Crustal Thickness (H_CA_KNN)",
    )
    _save_and_show(os.path.join(output_dir, "map_interpolated_crustal_thickness.png"))


# -----------------------------------------------------------------------------
# 7. Simple earthquake epicenter maps
# -----------------------------------------------------------------------------
def plot_eq_points(eq_df: pd.DataFrame, output_dir: str, color: str, outname: str, title: str) -> None:
    """Plot earthquake epicenters as simple points on the base map.

    (Formerly: PLT_map_gen_eq.py and PLT_marmara_eq.py, merged)
    """
    lat_min, lat_max, lon_min, lon_max = get_extent_from_eq(eq_df)

    lats, lons = eq_df["Latitude"].values, eq_df["Longitude"].values
    mask = np.isfinite(lats) & np.isfinite(lons)
    lats, lons = lats[mask], lons[mask]

    fig = plt.figure(figsize=(10, 8))
    ax = plt.axes(projection=ccrs.PlateCarree())
    base_map(ax, lon_min, lon_max, lat_min, lat_max)

    ax.scatter(lons, lats, s=7, color=color, alpha=0.7, transform=ccrs.PlateCarree(), label="Earthquakes")

    plt.title(title)
    plt.legend(loc="lower left")
    _save_and_show(os.path.join(output_dir, outname))


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eq-file", default=EQ_FILE)
    parser.add_argument("--crust-file", default=CRUST_FILE)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    crust_df = load_crust_df(args.crust_file)
    eq_df = load_eq_df(args.eq_file)

    # 1) Time series
    plot_crust_depth_ratio_timeseries(eq_df, args.output_dir)

    # 2) Maps
    plot_map_depth_over_hca_minus_depth_linear(eq_df, crust_df, args.output_dir)
    plot_map_crust_thickness_minus_depth(eq_df, crust_df, args.output_dir)
    plot_map_depth_over_hca_minus_depth_log(eq_df, crust_df, args.output_dir)
    plot_map_depth(eq_df, crust_df, args.output_dir)
    plot_map_interpolated_hca(eq_df, crust_df, args.output_dir)

    # 3) Simple epicenter maps (black and red variants)
    plot_eq_points(
        eq_df, args.output_dir, color="k",
        outname="earthquakes_epicenters_black.png",
        title=f"{REGION_LABEL} - Earthquake Epicenters",
    )
    plot_eq_points(
        eq_df, args.output_dir, color="red",
        outname="earthquakes_epicenters_red.png",
        title=f"{REGION_LABEL} - Earthquake Epicenters",
    )


if __name__ == "__main__":
    main()
