#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Marmara & NAFZ Earthquake Data Processing Pipeline (Modular)
============================================================

Author  : mbs (Baris)
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This script implements a fully modular, end-to-end earthquake data
processing and feature engineering pipeline for the Marmara region
and the North Anatolian Fault Zone (NAFZ).

The pipeline ingests a cleaned earthquake catalog, standardizes
magnitude types (ML, Md -> Mw), derives extensive temporal, spatial,
and seismological features, and produces multiple intermediate and
final datasets suitable for statistical analysis and machine learning.

MAIN CAPABILITIES
-----------------
- Robust catalog loading and cleaning
- ML / Md -> Mw magnitude conversion (empirical relations)
- Time features:
    - Unix timestamp
    - Sin/Cos time encoding
    - Year, month, day, hour, minute
- Spatial features:
    - Grid indices (fixed & adaptive)
    - Lat/Lon sin-cos encoding
    - Cartesian (X, Y, Z) coordinates
- Inter-event metrics:
    - Sequential geodesic distance
    - Sliding-window mean Mw & distance
- Sliding-window seismological parameters:
    - Gutenberg-Richter a- and b-values
    - Characteristic magnitude (md)
    - Seismic energy proxy
    - Residual variance (MSD)
- Spatial dispersion metrics:
    - Mean/STD lat-lon
    - Distance statistics
    - Event density
- Event interaction analysis:
    - Small / Moderate / Large transition
    - Time and distance to next event (vectorized, fast)
- Monthly seismicity summaries and moving averages
- Category encoding (label + one-hot)
- Publication-ready diagnostic plots
- Reproducible runs: every execution writes its outputs, parameters,
  and environment snapshot into a timestamped `runs/<timestamp>/` folder

INPUT
-----
- NAFZ.csv
  Required columns (minimum):
    - Date, Latitude, Longitude, Depth, Magnitude, Type (ML, Md, Mw)

OUTPUT FILES (written under runs/<timestamp>/)
------------
- midrec_data.csv
- earthquake_time_location_diff.csv
- Dispersion_data.csv
- Monthly_counts.csv
- K_Encoded_data.csv
- K_Encoded_cleaned.csv
- catalog_cleaning_log.csv / catalog_cleaning_summary.md
- params.json / environment.txt / git_hash.txt
- Diagnostic figures (PNG)

PIPELINE STRUCTURE
------------------
1) Catalog loading & cleaning
2) Temporal and spatial feature generation
3) Sliding-window seismic & dispersion analysis
4) Event transition (Small/Moderate/Large) statistics
5) Monthly aggregation
6) Encoding for ML-ready datasets
7) Final cleanup and export

USAGE
-----
Run directly:

    python 01_feature_engineering_pipeline.py

The script is safe to re-run: each run gets its own output folder
under runs/, so previous outputs are never overwritten.

NOTES
-----
- Window-based computations follow established seismological practice
  (Utsu, 1991; Wiemer & Katsumata, 1999)
- Optimized for large catalogs and long time series

LICENSE
-------
For academic and research use.
"""

import json
import logging
import os
import platform
import subprocess
from datetime import datetime, timezone
from typing import Dict, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# Sliding-window size rationale (number of events per window):
#   Utsu (1999)            -> reliable b-value estimation needs >= 50 events, ideally 100+
#   Wiemer & Katsumata (1999) -> stability is reached around 100-300 events
#   Imoto (1991)            -> b-value variance drops sharply after N=60
# WINDOW_SIZE below is intentionally small for quick iteration; increase it
# for publication-grade b-value estimates.
INPUT_FILE = "NAFZ.csv"
WINDOW_SIZE = 10
STEP_SIZE = 1

# Number of leading rows to drop from the encoded dataset before ML use,
# since the first WINDOW_SIZE rows lack window-based features.
ML_WARMUP_ROWS = 100

# Whether to display plots interactively (in addition to saving them as PNG).
# Keep False for unattended/CI runs.
SHOW_PLOTS = False

MIDREC_OUT = "midrec_data.csv"
TIME_LOC_DIFF_OUT = "earthquake_time_location_diff.csv"
DISPERSION_OUT = "Dispersion_data.csv"
MONTHLY_COUNTS_OUT = "Monthly_counts.csv"
ENCODED_OUT = "K_Encoded_data.csv"
ENCODED_CLEANED_OUT = "K_Encoded_cleaned.csv"


# -----------------------------------------------------------------------------
# Run management (reproducibility)
# -----------------------------------------------------------------------------
def make_run_dir(base_dir: str = "runs", run_name: str | None = None) -> str:
    """Create a unique output directory for each pipeline run."""
    if run_name is None:
        run_name = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = os.path.join(base_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def save_run_metadata(run_dir: str, params: dict) -> None:
    """Save parameters + environment snapshot into run_dir.

    Writes params.json, environment.txt, and git_hash.txt (if available).
    """
    with open(os.path.join(run_dir, "params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)

    env_path = os.path.join(run_dir, "environment.txt")
    with open(env_path, "w", encoding="utf-8") as f:
        f.write(f"timestamp_utc: {datetime.now(timezone.utc).isoformat()}\n")
        f.write(f"python: {platform.python_version()}\n")
        f.write(f"platform: {platform.platform()}\n")
        try:
            freeze = subprocess.check_output(["python", "-m", "pip", "freeze"], text=True)
            f.write("\n# pip freeze\n")
            f.write(freeze)
        except Exception as e:
            f.write(f"\n# pip freeze failed: {e}\n")

    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        with open(os.path.join(run_dir, "git_hash.txt"), "w", encoding="utf-8") as f:
            f.write(git_hash + "\n")
    except Exception:
        pass


def write_cleaning_summary_md(log_dict: dict, input_file: str, out_md: str) -> None:
    """Write a paper-ready cleaning summary as a single Markdown file."""
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# Seismic Catalog Cleaning Summary\n\n")

        f.write("## Input\n")
        f.write(f"- Source file     : {input_file}\n")
        f.write(f"- Processing date : {datetime.now(timezone.utc).isoformat()} (UTC)\n\n")

        f.write("## Raw Catalog Statistics\n")
        f.write("| Metric | Value |\n|---|---|\n")
        f.write(f"| Total rows | {log_dict.get('raw_rows', '')} |\n")
        f.write(f"| Total columns | {log_dict.get('raw_cols', '')} |\n\n")

        f.write("## Filtering Steps\n")
        f.write("| Step | Removed Rows |\n|---|---|\n")
        f.write(f"| Magnitude = 0 or Depth = 0 | {log_dict.get('removed_zero', '')} |\n")
        f.write(f"| NaN rows | {log_dict.get('removed_nan', '')} |\n")
        f.write(f"| **Total removed** | **{log_dict.get('removed_total', '')}** |\n\n")

        f.write("## Magnitude Conversion\n")
        f.write("| Type | Count |\n|---|---|\n")
        f.write(f"| ML -> Mw | {log_dict.get('ml', '')} |\n")
        f.write(f"| Md -> Mw | {log_dict.get('md', '')} |\n")
        f.write(f"| Existing Mw | {log_dict.get('mw', '')} |\n\n")

        f.write("## Final Dataset\n")
        f.write(f"- Rows used for ML modeling : **{log_dict.get('final_rows', '')}**\n")
        f.write("- Magnitude scale           : **Mw (homogenized)**\n")


# -----------------------------------------------------------------------------
# 1. Catalog loading, basic cleaning & magnitude conversion
# -----------------------------------------------------------------------------
def load_and_clean_catalog(
    path: str,
    log_csv: str = "catalog_cleaning_log.csv",
    log_md: str | None = "catalog_cleaning_summary.md",
) -> pd.DataFrame:
    """Load the catalog, apply basic filters, and convert ML/Md -> Mw.

    Logs summary statistics to the console, a CSV log, and (optionally)
    a Markdown summary suitable for a paper appendix.
    """
    df = pd.read_csv(path)
    log_records = []

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values(by="Date")

    raw_rows = len(df)
    raw_cols = df.shape[1]
    logger.info("Raw catalog: %d rows, %d columns", raw_rows, raw_cols)
    log_records.append(("raw_rows", raw_rows))
    log_records.append(("raw_cols", raw_cols))

    # Drop rows with Magnitude == 0 or Depth == 0
    prev_rows = len(df)
    df = df[(df["Magnitude"] != 0) & (df["Depth"] != 0)]
    removed_zero = prev_rows - len(df)
    logger.info("Removed rows with Magnitude=0 or Depth=0: %d", removed_zero)
    log_records.append(("removed_zero", removed_zero))

    # Drop NaN rows
    prev_rows = len(df)
    df = df.dropna()
    removed_nan = prev_rows - len(df)
    logger.info("Removed rows with NaN values: %d", removed_nan)
    log_records.append(("removed_nan", removed_nan))

    # Magnitude type counts
    ml_count = df["Type"].isin(["ML", "Ml"]).sum()
    md_count = df["Type"].isin(["Md", "MD"]).sum()
    mw_count = df["Type"].isin(["Mw", "MW"]).sum()

    # ML/Ml -> Mw (empirical relation)
    df.loc[df["Type"].isin(["ML", "Ml"]), "Magnitude"] = (
        0.85 * df.loc[df["Type"].isin(["ML", "Ml"]), "Magnitude"] + 1.03
    )

    # Md/MD -> Mw (empirical relation)
    df.loc[df["Type"].isin(["Md", "MD"]), "Magnitude"] = (
        0.67 * df.loc[df["Type"].isin(["Md", "MD"]), "Magnitude"] + 2.07
    )

    # Relabel everything as Mw now that magnitudes are homogenized
    df["Type"] = "MW"

    converted = ml_count + md_count
    final_rows = len(df)
    removed_total = raw_rows - final_rows

    logger.info("Converted ML->Mw: %d, Md->Mw: %d, existing Mw: %d", ml_count, md_count, mw_count)
    logger.info("Total converted (ML+Md): %d, total removed rows: %d", converted, removed_total)
    logger.info("Rows available for modeling: %d", final_rows)

    log_records.extend([
        ("converted_ml", ml_count),
        ("converted_md", md_count),
        ("existing_mw", mw_count),
        ("total_converted", converted),
        ("total_removed", removed_total),
        ("final_rows", final_rows),
    ])

    log_df = pd.DataFrame(log_records, columns=["metric", "value"])
    log_df.to_csv(log_csv, index=False)
    logger.info("Cleaning log written: %s", log_csv)

    if log_md:
        write_cleaning_summary_md(
            log_dict={
                "raw_rows": raw_rows,
                "raw_cols": raw_cols,
                "removed_zero": removed_zero,
                "removed_nan": removed_nan,
                "removed_total": removed_total,
                "ml": ml_count,
                "md": md_count,
                "mw": mw_count,
                "final_rows": final_rows,
            },
            input_file=path,
            out_md=log_md,
        )
        logger.info("Cleaning summary (Markdown) written: %s", log_md)

    return df.reset_index(drop=True)


# -----------------------------------------------------------------------------
# 2. Temporal and spatial features
# -----------------------------------------------------------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add Unix timestamp, sin/cos time encoding, and calendar parts."""
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(by="Date")

    df["Timestamp"] = df["Date"].astype("int64") // 10**9
    max_ts = df["Timestamp"].max()

    df["Time_Sin"] = np.sin(2 * np.pi * df["Timestamp"] / max_ts)
    df["Time_Cos"] = np.cos(2 * np.pi * df["Timestamp"] / max_ts)

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["Hour"] = df["Date"].dt.hour
    df["Minute"] = df["Date"].dt.minute
    return df


def add_grid_features(df: pd.DataFrame, grid_size: float = 0.1) -> pd.DataFrame:
    """Add both 5-bin and fixed-size grid indices for Lat/Lon."""
    df["Lat_Grid_5bin"] = pd.cut(df["Latitude"], bins=5, labels=False)
    df["Lon_Grid_5bin"] = pd.cut(df["Longitude"], bins=5, labels=False)

    df["Lat_Grid"] = ((df["Latitude"] - df["Latitude"].min()) / grid_size).astype(int)
    df["Lon_Grid"] = ((df["Longitude"] - df["Longitude"].min()) / grid_size).astype(int)
    return df


def add_seismic_zone(df: pd.DataFrame) -> pd.DataFrame:
    """Simple regional classification (NAFZ, EAFZ, WAFZ, other)."""

    def classify_seismic_zone(lat, lon):
        if 40 <= lat <= 42 and 26 <= lon <= 42:  # North Anatolian Fault Zone
            return 1
        elif 36 <= lat <= 39 and 35 <= lon <= 42:  # East Anatolian Fault Zone
            return 2
        elif 36 <= lat <= 39 and 26 <= lon <= 35:  # West Anatolian Fault Zone
            return 3
        else:
            return 4

    df["Seismic_Zone"] = df.apply(
        lambda row: classify_seismic_zone(row["Latitude"], row["Longitude"]), axis=1
    )
    return df


def add_lat_lon_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add mesh index and sin/cos encodings for Lat/Lon."""
    lat_values = np.arange(df["Latitude"].min(), df["Latitude"].max(), 0.1)
    lon_values = np.arange(df["Longitude"].min(), df["Longitude"].max(), 0.1)

    df["Lat_Mesh"] = df["Latitude"].apply(lambda x: np.argmin(np.abs(lat_values - x)))
    df["Lon_Mesh"] = df["Longitude"].apply(lambda x: np.argmin(np.abs(lon_values - x)))

    df["Lat_Sin"] = np.sin(2 * np.pi * df["Latitude"] / 360)
    df["Lat_Cos"] = np.cos(2 * np.pi * df["Latitude"] / 360)
    df["Lon_Sin"] = np.sin(2 * np.pi * df["Longitude"] / 360)
    df["Lon_Cos"] = np.cos(2 * np.pi * df["Longitude"] / 360)
    return df


def add_xyz_features(df: pd.DataFrame, R: float = 6371.0) -> pd.DataFrame:
    """Convert Lat/Lon to spherical (X, Y, Z) coordinates."""
    lat_rad = np.radians(df["Latitude"])
    lon_rad = np.radians(df["Longitude"])
    df["X"] = R * np.cos(lat_rad) * np.cos(lon_rad)
    df["Y"] = R * np.cos(lat_rad) * np.sin(lon_rad)
    df["Z"] = R * np.sin(lat_rad)
    return df


def add_interevent_distance(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the distance (km) between consecutive earthquakes.

    Uses a vectorized haversine implementation (previously computed
    row-by-row with geopy.geodesic) for a significant speedup; the
    underlying formula/logic is unchanged.
    """
    if len(df) <= 1:
        df["Distance"] = 0.0
        return df

    lat1 = df["Latitude"].shift(1).to_numpy()
    lon1 = df["Longitude"].shift(1).to_numpy()
    lat2 = df["Latitude"].to_numpy()
    lon2 = df["Longitude"].to_numpy()

    distances = haversine_vectorized(lat1, lon1, lat2, lon2)
    distances[0] = 0.0  # the first event has no predecessor
    df["Distance"] = distances.astype(float)
    return df


def add_sliding_window_features(df: pd.DataFrame, window_size: int) -> pd.DataFrame:
    """Add rolling mean Mw and distance over the last `window_size` events."""
    df["Avg_MW"] = df["Magnitude"].rolling(window=window_size).mean()
    df["Avg_Distance"] = df["Distance"].rolling(window=window_size).mean()
    return df


# -----------------------------------------------------------------------------
# 3. Sliding-window seismic parameters & spatial dispersion
# -----------------------------------------------------------------------------
def calculate_seismic_parameters(data: pd.DataFrame) -> Dict[str, float] | None:
    """Compute sliding-window seismic parameters (b, a, md, energy, etc.).

    Following the Gutenberg-Richter law:
        log10 N(M >= m) = a - b * m

    Returns None if the window doesn't have enough magnitude diversity
    to fit a regression.
    """
    T = (data["Date"].max() - data["Date"].min()).total_seconds()
    Mmean = data["Magnitude"].mean()

    magnitudes = data["Magnitude"][data["Magnitude"] > 0].astype(float)

    if len(magnitudes) < 2 or magnitudes.nunique() == 1:
        return None

    # Gutenberg-Richter regression: log10 N(M>=m) ~ a - b*m
    mags_sorted = np.sort(magnitudes)
    counts = np.arange(len(mags_sorted), 0, -1, dtype=float)  # N, N-1, ..., 1
    logN = np.log10(counts)

    try:
        slope, intercept, _, _, _ = linregress(mags_sorted, logN)
    except Exception:
        return None

    b = -slope  # keep b-value positive by convention
    a_value = float(intercept)

    if not np.isfinite(b) or b <= 0:
        # Not physically meaningful; skip this window
        return None

    max_magnitude = float(magnitudes.max())
    md = max_magnitude - (a_value / b)  # characteristic magnitude

    # Seismic energy proxy (erg), following log10(E) = 1.5*M + 11.8
    seismic_energy = 10 ** (1.5 * magnitudes + 11.8)
    dE_half = float(np.sqrt(seismic_energy.sum() / len(magnitudes)))
    rsrer = dE_half / T if T > 0 else np.nan

    # GR fit error: residuals in logN space
    predicted_logN = intercept + slope * mags_sorted
    residuals = logN - predicted_logN
    msd = float(np.mean(residuals**2)) if len(residuals) > 1 else np.nan

    return {
        "ed": T,
        "b_value": b,
        "a_value": a_value,
        "max_magnitude": max_magnitude,
        "md": md,
        "mm": Mmean,
        "rsrer": rsrer,
        "msd": msd,
        "energy": float(np.sum(seismic_energy)),
        "energy_mean": float(np.mean(seismic_energy)),
        "energy_sqrt_mean": float(np.sqrt(np.mean(seismic_energy))),
    }


def calculate_characteristic_events(data: pd.DataFrame) -> Dict[str, float]:
    """Inter-event time statistics for characteristic (M>=4.5) earthquakes."""
    characteristic_events = data[data["Magnitude"] >= 4.5]

    if len(characteristic_events) > 1:
        diffs = characteristic_events["Date"].diff().dt.total_seconds()
        mtbce = diffs.mean()
        cvfmt = diffs.std() / mtbce if mtbce else np.nan
    else:
        mtbce = cvfmt = np.nan

    return {"MTBCE": mtbce, "CVFMT": cvfmt}


def calculate_spatial_dispersion(window_data: pd.DataFrame) -> Dict[str, float]:
    """Spatial dispersion metrics for a sliding window of earthquakes.

    Reuses the precomputed "Distance" column when available (falls back
    to a vectorized haversine calculation otherwise) to keep this fast.
    """
    mean_lat = window_data["Latitude"].mean()
    mean_lon = window_data["Longitude"].mean()

    std_lat = window_data["Latitude"].std()
    std_lon = window_data["Longitude"].std()
    lat_range = window_data["Latitude"].max() - window_data["Latitude"].min()
    lon_range = window_data["Longitude"].max() - window_data["Longitude"].min()

    latitudes = window_data["Latitude"].values
    longitudes = window_data["Longitude"].values

    if len(window_data) > 1:
        if "Distance" in window_data.columns:
            # "Distance" holds global consecutive-event distances; the
            # window's first row refers to an event outside the window,
            # so we skip it.
            distances = window_data["Distance"].iloc[1:].to_numpy()
        else:
            distances = haversine_vectorized(
                latitudes[:-1], longitudes[:-1], latitudes[1:], longitudes[1:]
            )

        mean_distance = distances.mean()
        std_distance = distances.std()
        max_distance = distances.max()
        min_distance = distances.min()
    else:
        mean_distance = std_distance = max_distance = min_distance = 0.0

    # Distance of each event to the window centroid (vectorized haversine)
    center_distances = haversine_vectorized(
        np.full_like(latitudes, mean_lat, dtype=float),
        np.full_like(longitudes, mean_lon, dtype=float),
        latitudes.astype(float),
        longitudes.astype(float),
    )
    min_dist = center_distances.min()
    max_dist = center_distances.max()

    if lat_range * lon_range > 0:
        density = len(window_data) / (lat_range * lon_range)
    else:
        density = 0.0

    return {
        "mean_lat": mean_lat,
        "mean_lon": mean_lon,
        "std_lat": std_lat,
        "std_lon": std_lon,
        "lat_range": lat_range,
        "lon_range": lon_range,
        "mean_distance_km": mean_distance,
        "std_distance_km": std_distance,
        "max_distance_km": max_distance,
        "min_distance_km": min_distance,
        "min_dist_to_center_km": min_dist,
        "max_dist_to_center_km": max_dist,
        "density": density,
    }


def compute_window_statistics(
    df: pd.DataFrame, window_size: int, step_size: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute sliding-window seismic/characteristic/spatial parameters
    and merge them back onto the main catalog.
    """
    seismic_results = []
    characteristic_results = []
    spatial_results = []

    for i in tqdm(
        range(window_size, len(df), step_size),
        desc="Processing windows",
        unit="window",
    ):
        window_data = df.iloc[i - window_size : i]

        seismic_params = calculate_seismic_parameters(window_data)
        char_params = calculate_characteristic_events(window_data)
        spatial_params = calculate_spatial_dispersion(window_data)

        if seismic_params:
            seismic_params["Index"] = df.index[i]
            seismic_results.append(seismic_params)

        if char_params:
            char_params["Index"] = df.index[i]
            characteristic_results.append(char_params)

        if spatial_params:
            spatial_params["Index"] = df.index[i]
            spatial_results.append(spatial_params)

    seismic_df = pd.DataFrame(seismic_results).add_prefix("seismic_")

    # Defensive handling: don't let merges raise a KeyError if a result set
    # is empty or the index column ends up named differently than expected.
    if "seismic_Index" not in seismic_df.columns:
        for alt in ("seismic_seismic_Index", "seismic_index", "seismic_IDX", "Index"):
            if alt in seismic_df.columns:
                seismic_df = seismic_df.rename(columns={alt: "seismic_Index"})
                break
    if seismic_df.empty and "seismic_Index" not in seismic_df.columns:
        seismic_df = pd.DataFrame(columns=["seismic_Index"])

    char_df = pd.DataFrame(characteristic_results).add_prefix("char_")
    spatial_df = pd.DataFrame(spatial_results).add_prefix("spatial_")

    if "spatial_density" not in spatial_df.columns:
        spatial_df["spatial_density"] = pd.Series(dtype=float)

    if "char_Index" not in char_df.columns:
        for alt in ("char_seismic_Index", "char_index", "char_IDX", "Index"):
            if alt in char_df.columns:
                char_df = char_df.rename(columns={alt: "char_Index"})
                break
    if "spatial_Index" not in spatial_df.columns:
        for alt in ("spatial_seismic_Index", "spatial_index", "spatial_IDX", "Index"):
            if alt in spatial_df.columns:
                spatial_df = spatial_df.rename(columns={alt: "spatial_Index"})
                break

    if char_df.empty and "char_Index" not in char_df.columns:
        char_df = pd.DataFrame(columns=["char_Index"])
    if spatial_df.empty and "spatial_Index" not in spatial_df.columns:
        spatial_df = pd.DataFrame(columns=["spatial_Index"])

    final_df = seismic_df.copy()
    if "char_Index" in char_df.columns:
        final_df = final_df.merge(
            char_df, left_on="seismic_Index", right_on="char_Index", how="left"
        )
    if "spatial_Index" in spatial_df.columns:
        final_df = final_df.merge(
            spatial_df, left_on="seismic_Index", right_on="spatial_Index", how="left"
        )

    final_df = final_df.drop(
        columns=[c for c in ["char_Index", "spatial_Index"] if c in final_df.columns],
        errors="ignore",
    )

    # Merge seismic + spatial features back onto the main catalog
    df_reset = df.reset_index()
    df_with = df_reset.merge(
        seismic_df, left_on="index", right_on="seismic_Index", how="left"
    )
    df_with = df_with.merge(
        spatial_df, left_on="index", right_on="spatial_Index", how="left"
    )
    df_with.drop(columns=["seismic_Index", "spatial_Index"], inplace=True)
    df_with = df_with.set_index("index")

    return df_with, seismic_df, char_df, spatial_df


def visualize_dispersion(df: pd.DataFrame, out_path: str) -> None:
    """Plot event density over time on a log scale."""
    df_sorted = df.sort_values(by="Date")
    dates = df_sorted["Date"]
    if "spatial_density" not in df_sorted.columns:
        df_sorted = df_sorted.copy()
        df_sorted["spatial_density"] = np.nan
    density = df_sorted["spatial_density"].astype(float)

    # Replace zero/negative values with a small epsilon for the log scale
    eps = 1e-12
    density = density.where(density > 0, eps)

    plt.figure(figsize=(12, 6))
    plt.plot(dates, density, label="Density", linewidth=2)
    plt.xlabel("Date")
    plt.ylabel("Density")
    plt.yscale("log")
    plt.title("Seismic Density Over Time")
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


# -----------------------------------------------------------------------------
# 4. Time & distance to next event (Small/Moderate/Large relationships)
# -----------------------------------------------------------------------------
def categorize_magnitude(magnitude: float) -> str:
    if magnitude < 4.0:
        return "Small"
    elif 4.0 <= magnitude < 5.5:
        return "Moderate"
    else:
        return "Large"


def haversine_vectorized(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371 * c


def calculate_time_location_difference(df: pd.DataFrame) -> pd.DataFrame:
    """For each earthquake, compute the time (hours) and distance (km) to
    the next Small/Moderate/Large earthquake of each category.

    Uses np.searchsorted for O(N log N) complexity instead of repeated
    DataFrame filtering/sorting.
    """
    df = df[df["Magnitude"] > 0].copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)
    df["Category"] = df["Magnitude"].apply(categorize_magnitude)

    dates = df["Date"].to_numpy()
    lats = df["Latitude"].to_numpy()
    lons = df["Longitude"].to_numpy()
    cats = df["Category"].to_numpy()
    n = len(df)

    # Per-category indices and dates (all chronologically sorted)
    small_idx = np.where(cats == "Small")[0]
    mod_idx = np.where(cats == "Moderate")[0]
    large_idx = np.where(cats == "Large")[0]

    small_dates = dates[small_idx]
    mod_dates = dates[mod_idx]
    large_dates = dates[large_idx]

    def next_index_after(i: int, cat: str) -> int:
        """Index of the first event of `cat` strictly after event i."""
        t = dates[i]
        if cat == "Small":
            if len(small_idx) == 0:
                return -1
            pos = np.searchsorted(small_dates, t, side="right")
            return small_idx[pos] if pos < len(small_idx) else -1

        elif cat == "Moderate":
            if len(mod_idx) == 0:
                return -1
            pos = np.searchsorted(mod_dates, t, side="right")
            return mod_idx[pos] if pos < len(mod_idx) else -1

        elif cat == "Large":
            if len(large_idx) == 0:
                return -1
            pos = np.searchsorted(large_dates, t, side="right")
            return large_idx[pos] if pos < len(large_idx) else -1

        return -1

    def diff_hours(i: int, j: int) -> float:
        return (dates[j] - dates[i]) / np.timedelta64(1, "h")

    col_names = [
        "Small_to_Moderate_Time_Diff",
        "Small_to_Moderate_Distance_Diff",
        "Small_to_Large_Time_Diff",
        "Small_to_Large_Distance_Diff",
        "Moderate_to_Large_Time_Diff",
        "Moderate_to_Large_Distance_Diff",
        "Small_to_Small_Time_Diff",
        "Small_to_Small_Distance_Diff",
        "Moderate_to_Moderate_Time_Diff",
        "Moderate_to_Moderate_Distance_Diff",
        "Large_to_Large_Time_Diff",
        "Large_to_Large_Distance_Diff",
    ]
    cols = {name: np.full(n, np.nan, dtype=float) for name in col_names}

    for i in tqdm(range(n), desc="Processing earthquakes", unit="eq"):
        c = cats[i]

        if c == "Small":
            j_mod = next_index_after(i, "Moderate")
            j_lg = next_index_after(i, "Large")
            j_sm = next_index_after(i, "Small")

            if j_mod != -1:
                cols["Small_to_Moderate_Time_Diff"][i] = diff_hours(i, j_mod)
                cols["Small_to_Moderate_Distance_Diff"][i] = haversine_vectorized(
                    lats[i], lons[i], lats[j_mod], lons[j_mod]
                )
            if j_lg != -1:
                cols["Small_to_Large_Time_Diff"][i] = diff_hours(i, j_lg)
                cols["Small_to_Large_Distance_Diff"][i] = haversine_vectorized(
                    lats[i], lons[i], lats[j_lg], lons[j_lg]
                )
            if j_sm != -1:
                cols["Small_to_Small_Time_Diff"][i] = diff_hours(i, j_sm)
                cols["Small_to_Small_Distance_Diff"][i] = haversine_vectorized(
                    lats[i], lons[i], lats[j_sm], lons[j_sm]
                )

        elif c == "Moderate":
            j_lg = next_index_after(i, "Large")
            j_mod = next_index_after(i, "Moderate")

            if j_lg != -1:
                cols["Moderate_to_Large_Time_Diff"][i] = diff_hours(i, j_lg)
                cols["Moderate_to_Large_Distance_Diff"][i] = haversine_vectorized(
                    lats[i], lons[i], lats[j_lg], lons[j_lg]
                )
            if j_mod != -1:
                cols["Moderate_to_Moderate_Time_Diff"][i] = diff_hours(i, j_mod)
                cols["Moderate_to_Moderate_Distance_Diff"][i] = haversine_vectorized(
                    lats[i], lons[i], lats[j_mod], lons[j_mod]
                )

        elif c == "Large":
            j_lg = next_index_after(i, "Large")
            if j_lg != -1:
                cols["Large_to_Large_Time_Diff"][i] = diff_hours(i, j_lg)
                cols["Large_to_Large_Distance_Diff"][i] = haversine_vectorized(
                    lats[i], lons[i], lats[j_lg], lons[j_lg]
                )

    result = {"Date": dates, "Category": cats}
    result.update(cols)
    return pd.DataFrame(result)


# -----------------------------------------------------------------------------
# 5. Monthly summary features
# -----------------------------------------------------------------------------
def prepare_earthquake_features(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly Small/Moderate/Large counts and 3-month moving averages."""
    df = df[df["Magnitude"] > 0].copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df["Year_Month"] = df["Date"].dt.to_period("M")

    monthly_counts = df.groupby(["Year_Month", "Category"]).size().unstack(fill_value=0)
    monthly_counts["Month"] = monthly_counts.index.month

    for col in ["Small", "Moderate", "Large"]:
        if col not in monthly_counts.columns:
            monthly_counts[col] = 0

    for col in ["Small", "Moderate", "Large"]:
        monthly_counts[f"{col}_MA3"] = monthly_counts[col].rolling(window=3, min_periods=1).mean()

    return monthly_counts


# -----------------------------------------------------------------------------
# 6. Category encoding & 'Large' distance plot
# -----------------------------------------------------------------------------
def encode_categories_and_plot(df: pd.DataFrame, out_path: str) -> pd.DataFrame:
    """Label- and one-hot-encode Category, and plot distance for 'Large' events."""
    category_mapping = {"Small": 0, "Moderate": 1, "Large": 2}
    df["Category_Code"] = df["Category"].map(category_mapping)

    df_encoded = pd.get_dummies(df, columns=["Category"])
    df_encoded = df_encoded.fillna(0)

    df_encoded = df_encoded.rename(
        columns={
            "Category_Small": "Small",
            "Category_Moderate": "Moderate",
            "Category_Large": "Large",
        }
    )
    # Ensure dummy columns exist even if a category is absent in this run
    for _c in ["Small", "Moderate", "Large"]:
        if _c not in df_encoded.columns:
            df_encoded[_c] = 0

    df_encoded[["Small", "Moderate", "Large"]] = df_encoded[
        ["Small", "Moderate", "Large"]
    ].astype(int)

    df_sorted = df.sort_values(by="Date")
    df_large = df_sorted[df_sorted["Category"] == "Large"]
    dates = pd.to_datetime(df_large["Date"])
    distance = df_large["Distance"]

    plt.figure(figsize=(12, 6))
    plt.plot(dates, distance, label="Distance (Large)", linewidth=2, color="r")
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.xticks(rotation=45)
    plt.xlabel("Date")
    plt.ylabel("Distance (km)")
    plt.title("Distance Between Consecutive 'Large' Earthquakes")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    return df_encoded


# -----------------------------------------------------------------------------
# 7. Main pipeline
# -----------------------------------------------------------------------------
def main():
    # All outputs of this run are written under runs/<timestamp>/
    run_dir = make_run_dir()

    params = {
        "input_file": INPUT_FILE,
        "window_size": WINDOW_SIZE,
        "step_size": STEP_SIZE,
        "ml_warmup_rows": ML_WARMUP_ROWS,
        "outputs": {
            "midrec": MIDREC_OUT,
            "time_loc_diff": TIME_LOC_DIFF_OUT,
            "dispersion": DISPERSION_OUT,
            "monthly_counts": MONTHLY_COUNTS_OUT,
            "encoded": ENCODED_OUT,
        },
    }
    save_run_metadata(run_dir, params)

    midrec_path = os.path.join(run_dir, MIDREC_OUT)
    time_loc_diff_path = os.path.join(run_dir, TIME_LOC_DIFF_OUT)
    dispersion_path = os.path.join(run_dir, DISPERSION_OUT)
    monthly_counts_path = os.path.join(run_dir, MONTHLY_COUNTS_OUT)
    encoded_path = os.path.join(run_dir, ENCODED_OUT)
    encoded_cleaned_path = os.path.join(run_dir, ENCODED_CLEANED_OUT)
    clean_log_csv = os.path.join(run_dir, "catalog_cleaning_log.csv")
    clean_log_md = os.path.join(run_dir, "catalog_cleaning_summary.md")
    density_png = os.path.join(run_dir, "seismic_density.png")
    large_distance_png = os.path.join(run_dir, "distance_large_eq.png")

    # 1) Load & clean the catalog
    df = load_and_clean_catalog(INPUT_FILE, log_csv=clean_log_csv, log_md=clean_log_md)

    # 2) Temporal / spatial features
    df = add_time_features(df)
    df = add_grid_features(df)
    df = add_seismic_zone(df)
    df = add_lat_lon_features(df)
    df = add_xyz_features(df)
    df = add_interevent_distance(df)
    df = add_sliding_window_features(df, WINDOW_SIZE)

    # 3) Sliding-window statistics
    df, seismic_df, char_df, spatial_df = compute_window_statistics(df, WINDOW_SIZE, STEP_SIZE)
    # Note: the first WINDOW_SIZE rows lack window-based features by
    # construction and are not dropped here; ML_WARMUP_ROWS handles this
    # downstream when producing the "_cleaned" dataset (see step 8).

    # 4) Density plot
    visualize_dispersion(df, density_png)

    df.to_csv(midrec_path, index=False)
    logger.info("Wrote %s", midrec_path)

    df2 = df.copy()  # kept for the Dispersion merge below

    # 5) Small/Moderate/Large transition analysis
    df_for_tl = df.copy()
    result_df = calculate_time_location_difference(df_for_tl)
    result_df.to_csv(time_loc_diff_path, index=False)
    logger.info("Wrote %s", time_loc_diff_path)

    # 6) result_df + df2 -> Dispersion_data
    result_df = result_df.set_index("Date")
    df2 = df2.set_index("Date")

    last_df = result_df.merge(df2, left_index=True, right_index=True, how="inner")
    merged_df = last_df.reset_index()

    desired_order = ["Date", "Magnitude", "Category"] + [
        c for c in merged_df.columns if c not in ["Date", "Magnitude", "Category"]
    ]
    df_disp = merged_df[desired_order]
    df_disp.to_csv(dispersion_path, index=False)
    logger.info("Wrote %s", dispersion_path)

    # 7) Monthly summaries
    monthly_counts = prepare_earthquake_features(df_disp)
    logger.info("Monthly counts:\n%s", monthly_counts)
    monthly_counts.to_csv(monthly_counts_path)
    logger.info("Wrote %s", monthly_counts_path)

    # 8) Category encoding & 'Large' distance plot
    df_encoded = encode_categories_and_plot(df_disp, large_distance_png)
    df_encoded.to_csv(encoded_path, index=False)
    logger.info("Wrote %s", encoded_path)

    # 8.1) Drop the ML warm-up rows (lack window-based features) for a
    # ready-to-train dataset, written into the same run_dir.
    df_encoded_clean = df_encoded.iloc[ML_WARMUP_ROWS:].reset_index(drop=True)
    df_encoded_clean.to_csv(encoded_cleaned_path, index=False)
    logger.info("Wrote %s", encoded_cleaned_path)

    logger.info("Pipeline finished. All outputs are in: %s", run_dir)


if __name__ == "__main__":
    main()
