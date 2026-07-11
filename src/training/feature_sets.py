#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared Feature-Set Definitions for Classical ML and Deep Learning Pipelines
============================================================================

This module centralizes the feature-set definitions (F=1..8) and small
time-related helpers that are used identically by both:
  - 30_train_dl_timeaware_magnitude_pipeline.py (deep learning)
  - 31_classic_ml_timeaware_benchmark.py (classical ML)

Previously these ~150-line feature-set lists were copy-pasted verbatim
into both scripts. Keeping a single copy here ensures the two pipelines
always train on exactly the same features, which is required for their
results to be comparable.
"""

import pandas as pd

# -----------------------------------------------------------------------------
# Feature sets: each F selects a different combination of engineered
# columns from the DP pipeline's output (see 01_feature_engineering_pipeline.py,
# 11_add_crustal_thickness_features.py, 12_add_fault_proximity_features.py).
# -----------------------------------------------------------------------------
FEATURE_SETS = {
    1: [
        "seismic_ed", "seismic_mm", "seismic_rsrer", "seismic_b_value",
        "seismic_a_value", "seismic_md", "seismic_msd", "X", "Y", "Z", "Depth",
    ],
    # Set 2 is defined dynamically in select_feature_names() below (all
    # seismic_/spatial_ columns present in the dataframe, plus basics).
    3: [
        "X", "Y", "Z", "Lat_Sin", "Lat_Cos", "Lon_Sin", "Lon_Cos",
        "Time_Sin", "Time_Cos", "Depth",
        "seismic_b_value", "seismic_a_value", "seismic_max_magnitude",
        "seismic_md", "seismic_rsrer", "seismic_msd",
        "spatial_mean_lat", "spatial_mean_lon", "spatial_std_lat", "spatial_std_lon",
        "spatial_lat_range", "spatial_lon_range", "spatial_mean_distance_km",
        "spatial_std_distance_km", "spatial_max_distance_km", "spatial_min_distance_km",
        "spatial_min_dist_to_center_km", "spatial_max_dist_to_center_km", "spatial_density",
    ],
    4: [
        "Longitude", "Latitude", "Depth", "Year", "Month", "Day", "Hour", "Minute",
        "Lat_Grid_5bin", "Lon_Grid_5bin", "Lat_Grid", "Lon_Grid", "Seismic_Zone",
        "Lat_Mesh", "Lon_Mesh", "Lat_Sin", "Lat_Cos", "Lon_Sin", "Lon_Cos",
        "X", "Y", "Z", "Distance", "Avg_MW", "Avg_Distance", "Time_Sin", "Time_Cos",
        "seismic_ed", "seismic_b_value", "seismic_a_value", "seismic_max_magnitude",
        "seismic_md", "seismic_mm", "seismic_rsrer", "seismic_msd",
        "spatial_mean_lat", "spatial_mean_lon", "spatial_std_lat", "spatial_std_lon",
        "spatial_lat_range", "spatial_lon_range", "spatial_mean_distance_km",
        "spatial_std_distance_km", "spatial_max_distance_km", "spatial_min_distance_km",
        "spatial_min_dist_to_center_km", "spatial_max_dist_to_center_km", "spatial_density",
    ],
    5: [
        "Small_to_Moderate_Time_Diff", "Small_to_Moderate_Distance_Diff",
        "Small_to_Large_Time_Diff", "Small_to_Large_Distance_Diff",
        "Moderate_to_Large_Time_Diff", "Moderate_to_Large_Distance_Diff",
        "Small_to_Small_Time_Diff", "Small_to_Small_Distance_Diff",
        "Moderate_to_Moderate_Time_Diff", "Moderate_to_Moderate_Distance_Diff",
        "Large_to_Large_Time_Diff", "Large_to_Large_Distance_Diff",
        "Longitude", "Latitude", "Depth",
        "Lat_Grid_5bin", "Lon_Grid_5bin", "Lat_Grid", "Lon_Grid", "Seismic_Zone",
        "Lat_Mesh", "Lon_Mesh", "Lat_Sin", "Lat_Cos", "Lon_Sin", "Lon_Cos",
        "X", "Y", "Z", "Distance",
        "seismic_ed", "seismic_b_value", "seismic_a_value", "seismic_max_magnitude",
        "seismic_md", "seismic_rsrer",
        "spatial_mean_lat", "spatial_mean_lon", "spatial_std_lat", "spatial_std_lon",
        "spatial_lat_range", "spatial_lon_range", "spatial_mean_distance_km",
        "spatial_std_distance_km", "spatial_max_distance_km", "spatial_min_distance_km",
        "spatial_min_dist_to_center_km", "spatial_max_dist_to_center_km", "spatial_density",
        "Large", "Moderate", "Small",
    ],
    6: [
        "Small_to_Moderate_Time_Diff", "Small_to_Moderate_Distance_Diff",
        "Small_to_Large_Time_Diff", "Small_to_Large_Distance_Diff",
        "Moderate_to_Large_Time_Diff", "Moderate_to_Large_Distance_Diff",
        "Small_to_Small_Time_Diff", "Small_to_Small_Distance_Diff",
        "Moderate_to_Moderate_Time_Diff", "Moderate_to_Moderate_Distance_Diff",
        "Large_to_Large_Time_Diff", "Large_to_Large_Distance_Diff",
        "Longitude", "Latitude", "Depth", "Large", "Moderate", "Small",
    ],
    7: [
        "Lat_Sin", "Lat_Cos", "Lon_Sin", "Lon_Cos",
        "seismic_b_value", "seismic_a_value",
        "spatial_mean_lat", "spatial_mean_lon", "spatial_std_lat", "spatial_std_lon",
        "spatial_lat_range", "spatial_lon_range", "spatial_mean_distance_km",
        "spatial_std_distance_km", "spatial_max_distance_km", "spatial_min_distance_km",
        "spatial_min_dist_to_center_km", "spatial_max_dist_to_center_km", "spatial_density",
    ],
    8: [
        "Small_to_Moderate_Time_Diff", "Small_to_Moderate_Distance_Diff",
        "Small_to_Large_Time_Diff", "Small_to_Large_Distance_Diff",
        "Moderate_to_Large_Time_Diff", "Moderate_to_Large_Distance_Diff",
        "Small_to_Small_Time_Diff", "Small_to_Small_Distance_Diff",
        "Moderate_to_Moderate_Time_Diff", "Moderate_to_Moderate_Distance_Diff",
        "Large_to_Large_Time_Diff", "Large_to_Large_Distance_Diff",
        "Depth", "Time_Sin", "Time_Cos", "Year", "Month", "Day", "Hour", "Minute",
        "Lat_Grid_5bin", "Lon_Grid_5bin", "Lat_Grid", "Lon_Grid", "Seismic_Zone",
        "Lat_Mesh", "Lon_Mesh", "Lat_Sin", "Lat_Cos", "Lon_Sin", "Lon_Cos",
        "X", "Y", "Z", "Distance",
        "seismic_ed", "seismic_b_value", "seismic_a_value", "seismic_max_magnitude",
        "seismic_md", "seismic_mm", "seismic_rsrer", "seismic_msd",
        "spatial_mean_lat", "spatial_mean_lon", "spatial_std_lat", "spatial_std_lon",
        "spatial_lat_range", "spatial_lon_range", "spatial_mean_distance_km",
        "spatial_std_distance_km", "spatial_max_distance_km", "spatial_min_distance_km",
        "spatial_min_dist_to_center_km", "spatial_max_dist_to_center_km", "spatial_density",
        "Large", "Moderate", "Small",
        "h_ca_knn", "hca_minus_depth", "depth_over_hca_minus_depth", "Distance_to_Fault_km",
    ],
}


def get_season(month: int) -> str:
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    return "Fall"


def get_time_of_day(hour: int) -> str:
    if 5 <= hour < 12:
        return "Morning"
    elif 12 <= hour < 18:
        return "Afternoon"
    elif 18 <= hour < 24:
        return "Evening"
    return "Night"


def select_feature_names(df: pd.DataFrame, feature_set: int) -> list:
    """Return the feature-set column names (see FEATURE_SETS), filtered to
    only those present in the dataframe.
    """
    if feature_set == 2:
        other_columns = ["Depth", "X", "Y", "Z"]
        feature_names = [
            col for col in df.columns if col.startswith(("seismic_", "spatial_"))
        ] + other_columns
    elif feature_set in FEATURE_SETS:
        feature_names = FEATURE_SETS[feature_set]
    else:
        raise ValueError(f"Invalid feature set: {feature_set}")

    return [c for c in feature_names if c in df.columns]


def select_features(df: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    """Select the feature columns, ensuring Small/Moderate/Large dummy
    columns (if present) are numeric.
    """
    features = df[feature_names].copy()

    dummy_cols = [c for c in ("Large", "Moderate", "Small") if c in features.columns]
    if dummy_cols:
        features[dummy_cols] = features[dummy_cols].astype(float)

    return features


def add_temporal_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add Year/Month/Day/Hour/Minute/Second/Season/TimeOfDay columns
    derived from an existing datetime 'Date' column.
    """
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["Hour"] = df["Date"].dt.hour
    df["Minute"] = df["Date"].dt.minute
    df["Second"] = df["Date"].dt.second
    df["Season"] = df["Month"].apply(get_season)
    df["TimeOfDay"] = df["Date"].dt.hour.apply(get_time_of_day)
    return df
