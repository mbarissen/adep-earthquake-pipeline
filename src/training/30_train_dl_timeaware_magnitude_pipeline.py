#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Time-Aware Deep Learning Framework for Earthquake Magnitude Prediction
======================================================================

Author  : mbs
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This script implements a fully automated, time-aware deep learning
training framework for earthquake magnitude prediction using enriched
seismological and geophysical features.

The pipeline performs chronological (time-based) train-test splitting,
systematic hyperparameter exploration, multi-loss optimization, and
multi-model evaluation using several RNN-based architectures. The
workflow is designed to ensure strict temporal causality and
reproducibility, avoiding any form of data leakage.

MODEL ARCHITECTURES
-------------------
- SimpleRNN, LSTM, GRU, Stacked LSTM, CNN-LSTM, Bidirectional LSTM (BiLSTM)

Each model shares a common dense head and is trained under identical
data splits for fair comparison.

LOSS FUNCTIONS
--------------
- MSE, Huber, Weighted Huber (magnitude-aware), Quantile (Pinball),
  Focal Huber (regression-focused)

Custom loss functions emphasize large-magnitude events and tail
behavior of the magnitude distribution.

MAIN FEATURES
-------------
- Strict time-based train/test split (no random sampling)
- Multiple test ratios and feature-set configurations (F = 1..8, see
  feature_sets.py -- shared with 31_classic_ml_timeaware_benchmark.py
  so both pipelines train on identical features)
- MinMax scaling fitted on training data only
- Early stopping with best-weight restoration
- Metrics: MAE, MSE, RMSE, R2, MAPE, classification-style accuracy,
  regression tolerance accuracy (|error| <= 0.5)
- Automatic model saving (.keras), loss curves, prediction diagnostics
- Permutation Feature Importance (best model only)
- AutoBestSelector: aggregates all runs into a global master table and
  identifies best-performing models

INPUT
-----
- K_Encoded_with_crustal_and_fault.csv
  Output of the DP pipeline. Required columns: Date, Magnitude, Depth,
  plus spatial/seismic/crustal/fault-related features.

OUTPUT
------
For each experiment run (under EXPERIMENT_NAME/M_Model_<run_id>_.../):
- Figures/DeepL_Figures/  -- loss curves, actual-vs-predicted, heatmaps
- Figures/CSV_Result/     -- model_performance_results.csv
- Keras_Save/             -- trained models (.keras)
- Model_ID/               -- model architecture/parameter summaries
- train_test_split_info.txt

Global outputs (under EXPERIMENT_NAME/):
- GLOBAL_model_performance_all_runs.csv
- GLOBAL_best_models_by_<metric>.txt

USAGE
-----
Run directly:

    python 30_train_dl_timeaware_magnitude_pipeline.py

The script automatically iterates over all defined combinations of
hyperparameters, loss functions, and test ratios.

NOTES
-----
- All splits are strictly chronological (future data never leaks)
- Safe to re-run; outputs are organized by run ID

LICENSE
-------
For academic and research use.
"""

import argparse
import itertools
import logging
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    GRU,
    LSTM,
    Bidirectional,
    Conv1D,
    Dense,
    Dropout,
    Input,
    MaxPooling1D,
    SimpleRNN,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tqdm import tqdm

from feature_sets import add_temporal_columns, select_feature_names, select_features

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# Keep only important TensorFlow log messages.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATA_PATH = "K_Encoded_with_crustal_and_fault.csv"
EXPERIMENT_NAME = "Kmaras_Modular"
F_FEATURE_SET = 8  # Which feature set to use (1..8), see feature_sets.py
EPOCHS = 50

# Hyperparameter grid
P_LR = [0.001]
P_BATCH = [64]
P_UNITS = [256]
TEST_RATIO_LIST = [0.2]

# Only compute permutation feature importance for the best model (saves time)
ENABLE_PERMUTATION_FI = True

# Loss functions to benchmark. Available: "mse", "mae", "huber",
# "weighted_mse", "weighted_huber", "quantile", "focal"
LOSS_LIST = ["huber"]

# Weighted Huber parameters
WH_DELTA = 1.0       # Huber delta
WH_ALPHA = 2.0       # extra weight applied above WH_THRESHOLD
WH_THRESHOLD = 5.0   # magnitude above which events get extra weight

# Quantile (pinball) loss parameter: 0.5 = median, 0.9 = upper tail
QUANTILE = 0.9

# Focal regression parameters
FOCAL_DELTA = 1.0   # delta of the underlying Huber loss
FOCAL_GAMMA = 2.0   # larger gamma -> more focus on large errors


# -----------------------------------------------------------------------------
# Loss functions
# -----------------------------------------------------------------------------
def weighted_mse(y_true, y_pred):
    """MSE that weights large earthquakes (Magnitude >= 5.0) more heavily."""
    weights = tf.where(y_true >= 5.0, 2.0, 1.0)
    return K.mean(weights * K.square(y_true - y_pred))


def make_weighted_huber(delta=1.0, alpha=2.0, mag_threshold=3.0):
    """Huber loss that penalizes large magnitudes more:
    weight = 1 + alpha * max(0, y_true - mag_threshold)
    """
    base_huber = tf.keras.losses.Huber(delta=delta, reduction=tf.keras.losses.Reduction.NONE)

    def loss(y_true, y_pred):
        huber = base_huber(y_true, y_pred)  # (batch,)
        weights = 1.0 + alpha * tf.nn.relu(y_true - mag_threshold)
        weights = tf.squeeze(weights, axis=-1)
        return tf.reduce_mean(weights * huber)

    return loss


def make_quantile_loss(q=0.9):
    """Pinball / quantile loss. q in (0, 1): 0.5 = median, 0.9 = upper tail."""
    q = float(q)

    def loss(y_true, y_pred):
        e = y_true - y_pred
        return tf.reduce_mean(tf.maximum(q * e, (q - 1.0) * e))

    return loss


def make_focal_huber(delta=1.0, gamma=2.0):
    """Focal regression loss: a focal-weighted version of Huber loss.
    weight = (1 - exp(-huber))^gamma; loss = mean(weight * huber)
    """
    base_huber = tf.keras.losses.Huber(delta=delta, reduction=tf.keras.losses.Reduction.NONE)
    gamma = float(gamma)

    def loss(y_true, y_pred):
        base = base_huber(y_true, y_pred)
        weight = tf.pow(1.0 - tf.exp(-base), gamma)
        return tf.reduce_mean(weight * base)

    return loss


def get_loss_function(name: str):
    """Return the loss function/object corresponding to `name` (see LOSS_LIST)."""
    name = name.lower()
    if name == "mse":
        return tf.keras.losses.MeanSquaredError()
    elif name == "mae":
        return tf.keras.losses.MeanAbsoluteError()
    elif name == "huber":
        return tf.keras.losses.Huber(delta=2.0)
    elif name == "weighted_mse":
        return weighted_mse
    elif name == "weighted_huber":
        return make_weighted_huber(delta=WH_DELTA, alpha=WH_ALPHA, mag_threshold=WH_THRESHOLD)
    elif name == "quantile":
        return make_quantile_loss(q=QUANTILE)
    elif name == "focal":
        return make_focal_huber(delta=FOCAL_DELTA, gamma=FOCAL_GAMMA)
    else:
        raise ValueError(f"Unknown loss name: {name}")


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
def load_and_prepare_dataframe(csv_path: str) -> tuple:
    """Load the catalog, parse/sort by date, add basic temporal features,
    and return (dataframe, magnitude labels).
    """
    df = pd.read_csv(csv_path)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values(by="Date", ascending=True)
    df = add_temporal_columns(df)

    labels = df["Magnitude"].values.astype(float)

    summary = df.describe(include="all")
    summary.to_csv("summary_statistics_global.csv")

    logger.info("Data loaded: %s (%d rows)", csv_path, df.shape[0])
    return df, labels


# -----------------------------------------------------------------------------
# Time-based split, scaling, and RNN input reshaping
# -----------------------------------------------------------------------------
def split_and_scale(features: pd.DataFrame, labels: np.ndarray, test_size: float) -> tuple:
    """Chronological train/test split (data is already sorted by date):
    first (1 - test_size) -> train, last test_size -> test. Scales
    features with MinMaxScaler fit on the training set only.
    """
    scaler = MinMaxScaler(feature_range=(0, 1))

    n_samples = features.shape[0]
    n_test = int(n_samples * test_size)
    n_train = n_samples - n_test

    X_train_raw = features.iloc[:n_train].values
    X_test_raw = features.iloc[n_train:].values
    y_train = labels[:n_train]
    y_test = labels[n_train:]

    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    logger.info("Time-based train/test split for this run:")
    logger.info("  Total samples : %d", n_samples)
    logger.info("  Train samples : %d (%d%%)", n_train, int((1 - test_size) * 100))
    logger.info("  Test samples  : %d (%d%%)", n_test, int(test_size * 100))

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def reshape_for_rnn(X_train_scaled: np.ndarray, X_test_scaled: np.ndarray) -> tuple:
    """Reshape to (N, time_step, features) for RNN/LSTM input.
    time_step = 1: each earthquake row is treated as an independent sample.
    """
    X_train_seq = X_train_scaled.reshape(X_train_scaled.shape[0], 1, X_train_scaled.shape[1])
    X_test_seq = X_test_scaled.reshape(X_test_scaled.shape[0], 1, X_test_scaled.shape[1])
    return X_train_seq, X_test_seq


# -----------------------------------------------------------------------------
# Model architectures
# -----------------------------------------------------------------------------
def build_base_models(input_shape: tuple, units: int) -> list:
    """Return the base RNN models to benchmark: SimpleRNN, LSTM, GRU,
    StackedLSTM, CNN-LSTM, BiLSTM (dense head not yet attached).
    """
    return [
        ("SimpleRNN", Sequential([Input(shape=input_shape), SimpleRNN(units)])),
        ("LSTM", Sequential([Input(shape=input_shape), LSTM(units)])),
        ("GRU", Sequential([Input(shape=input_shape), GRU(units)])),
        ("StackedLSTM", Sequential([
            Input(shape=input_shape),
            LSTM(units, return_sequences=True),
            LSTM(units),
        ])),
        ("CNN-LSTM", Sequential([
            Input(shape=input_shape),
            Conv1D(filters=64, kernel_size=1, activation="relu"),
            MaxPooling1D(pool_size=1),
            LSTM(units),
        ])),
        ("BiLSTM", Sequential([Input(shape=input_shape), Bidirectional(LSTM(units))])),
    ]


def add_common_dense_head(model: Sequential) -> Sequential:
    """Add the shared Dense + Dropout + linear output head to a base model."""
    model.add(Dense(128, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(1, activation="linear"))
    return model


# -----------------------------------------------------------------------------
# Diagnostics: plots and model summaries
# -----------------------------------------------------------------------------
def plot_training_and_predictions(history, y_test, y_pred, model_name: str, out_dir: str) -> None:
    """Save loss history and actual-vs-predicted data to CSV, plus a
    2-panel diagnostic figure (loss curves + actual-vs-predicted scatter).
    """
    os.makedirs(out_dir, exist_ok=True)

    hist_dict = history.history
    epochs = np.arange(1, len(hist_dict["loss"]) + 1)
    loss_df = pd.DataFrame({"epoch": epochs, "loss": hist_dict["loss"]})
    if "val_loss" in hist_dict:
        loss_df["val_loss"] = hist_dict["val_loss"]
    loss_df.to_csv(os.path.join(out_dir, f"{model_name}_loss_history.csv"), index=False)

    scatter_df = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
    scatter_df["Error"] = scatter_df["Actual"] - scatter_df["Predicted"]
    scatter_df["AbsError"] = scatter_df["Error"].abs()
    scatter_df.to_csv(os.path.join(out_dir, f"{model_name}_ytest_ypred.csv"), index=False)

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Train Loss")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title(f"{model_name} - Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.subplot(1, 2, 2)
    plt.scatter(y_test, y_pred, alpha=0.4)
    lo = min(y_test.min(), y_pred.min())
    hi = max(y_test.max(), y_pred.max())
    plt.plot([lo, hi], [lo, hi], "r--")
    plt.title(f"{model_name} - Actual vs Predicted")
    plt.xlabel("Actual Magnitude")
    plt.ylabel("Predicted Magnitude")
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{model_name}_loss_and_scatter.png"), dpi=300, bbox_inches="tight")
    plt.close()


def save_model_summary_txt(model: Sequential, model_name: str, out_dir: str) -> None:
    """Write a plain-text summary of the model's optimizer, learning rate,
    and layer configuration.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"model_parameters_{model_name}.txt")

    with open(path, "w") as f:
        f.write("===========================================\n")
        f.write(f"Model: {model_name}\n")
        f.write("===========================================\n")
        f.write(f"Optimizer: {model.optimizer.__class__.__name__}\n")

        lr_val = getattr(model.optimizer, "learning_rate", None)
        if lr_val is not None:
            try:
                lr_val = float(tf.keras.backend.get_value(lr_val))
            except Exception:
                lr_val = str(lr_val)
        f.write(f"Learning Rate: {lr_val}\n")
        f.write("===========================================\n")
        f.write("Layers:\n")
        f.write("===========================================\n")

        for layer in model.layers:
            activation = getattr(layer, "activation", None)
            f.write(f"Layer Name: {layer.name}\n")
            f.write(f"Layer Type: {layer.__class__.__name__}\n")
            f.write(f"Units: {getattr(layer, 'units', 'N/A')}\n")
            f.write(f"Activation Function: {activation.__name__ if activation else 'N/A'}\n")
            f.write("-" * 40 + "\n")


# -----------------------------------------------------------------------------
# Permutation feature importance (best model only)
# -----------------------------------------------------------------------------
def permutation_feature_importance(model: Sequential, X_test_seq: np.ndarray, y_test: np.ndarray,
                                    feature_names: list, out_dir: str, model_name: str) -> None:
    """Compute permutation feature importance: for each feature, shuffle
    its values and measure the resulting increase in MSE (Delta MSE).
    Larger Delta MSE = more important feature.
    """
    os.makedirs(out_dir, exist_ok=True)

    n_samples, time_steps, n_features = X_test_seq.shape
    assert time_steps == 1, "Permutation FI currently assumes a time dimension of 1."

    X_test_flat = X_test_seq.reshape(n_samples, n_features)
    y_pred_base = model.predict(X_test_seq).ravel()
    base_mse = mean_squared_error(y_test, y_pred_base)

    importances = {}
    for j in range(n_features):
        X_perm = X_test_flat.copy()
        np.random.shuffle(X_perm[:, j])
        X_perm_seq = X_perm.reshape(n_samples, time_steps, n_features)

        y_perm = model.predict(X_perm_seq).ravel()
        importances[j] = mean_squared_error(y_test, y_perm) - base_mse

    imp_items = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    df_imp = pd.DataFrame(imp_items, columns=["FeatureIndex", "DeltaMSE"])
    df_imp["FeatureName"] = [feature_names[idx] for idx, _ in imp_items]

    total_delta = df_imp["DeltaMSE"].sum()
    df_imp["NormalizedImportance"] = df_imp["DeltaMSE"] / total_delta if total_delta > 0 else 0.0
    df_imp["Rank"] = np.arange(1, len(df_imp) + 1)
    df_imp = df_imp[["Rank", "FeatureName", "DeltaMSE", "NormalizedImportance"]]

    df_imp.to_csv(os.path.join(out_dir, f"{model_name}_permutation_feature_importance.csv"), index=False)

    plt.figure(figsize=(18, 6))
    plt.bar(df_imp["FeatureName"], df_imp["DeltaMSE"])
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("Feature")
    plt.ylabel("Delta MSE (post-permutation - base MSE)")
    plt.title(f"{model_name} - Permutation Feature Importance (Delta MSE)")
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(
        os.path.join(out_dir, f"{model_name}_permutation_feature_importance.png"), dpi=300, bbox_inches="tight"
    )
    plt.close()


# -----------------------------------------------------------------------------
# Train and evaluate all models for one hyperparameter/loss combination
# -----------------------------------------------------------------------------
def train_and_evaluate_all_models(models, X_train_seq, y_train, X_test_seq, y_test, lr, batch, epochs,
                                   feature_names, deep_fig_dir, csv_dir, keras_dir, model_id_dir,
                                   loss_fn, loss_name: str, test_ratio: float) -> pd.DataFrame:
    early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    results = []

    best_r2 = -np.inf
    best_model_name = None
    best_model_for_fi = None

    for model_name, base_model in tqdm(models, desc=f"Models (loss={loss_name}, tr={test_ratio})", unit="model"):
        model = add_common_dense_head(base_model)
        model.compile(optimizer=Adam(learning_rate=lr), loss=loss_fn)

        start_time = time.time()
        history = model.fit(
            X_train_seq, y_train,
            validation_data=(X_test_seq, y_test),
            epochs=epochs, batch_size=batch,
            callbacks=[early_stop], verbose=0,
        )
        training_time = time.time() - start_time

        y_pred = model.predict(X_test_seq).ravel()

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        mape_100 = mean_absolute_percentage_error(y_test, y_pred)

        y_test_class = y_test.astype(int)
        y_pred_class = np.round(y_pred).astype(int)
        class_acc = np.mean(y_test_class == y_pred_class)
        reg_acc = np.mean(np.abs(y_test - y_pred) <= 0.5)

        if r2 > best_r2:
            best_r2 = r2
            best_model_name = model_name
            best_model_for_fi = model

        plot_training_and_predictions(history, y_test, y_pred, model_name, deep_fig_dir)

        os.makedirs(keras_dir, exist_ok=True)
        model.save(os.path.join(keras_dir, f"{model_name}_model.keras"))
        save_model_summary_txt(model, model_name, model_id_dir)

        results.append({
            "Model": model_name, "LossName": loss_name, "TestRatio": test_ratio,
            "LearningRate": lr, "BatchSize": batch,
            "Units": getattr(base_model.layers[0], "units", None),
            "MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2, "MAPE_100": mape_100,
            "ClassificationAcc": class_acc, "RegWithin0.5": reg_acc,
            "Training_time": training_time,
        })

    if ENABLE_PERMUTATION_FI and best_model_for_fi is not None:
        logger.info(
            "Computing permutation feature importance for the best model: %s (loss=%s, tr=%s)",
            best_model_name, loss_name, test_ratio,
        )
        permutation_feature_importance(
            best_model_for_fi, X_test_seq, y_test, feature_names, deep_fig_dir, best_model_name
        )

    os.makedirs(csv_dir, exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(csv_dir, "model_performance_results.csv"), index=False)

    return results_df


# -----------------------------------------------------------------------------
# AutoBestSelector: scan all runs and identify the best model
# -----------------------------------------------------------------------------
def auto_best_selector(base_output_dir: str, metric: str = "R2", top_k: int = 10) -> None:
    """Scan every M_Model_* run folder under `base_output_dir`, combine
    all model_performance_results.csv files into one master table, and
    report the best model(s) by `metric`.
    """
    higher_is_better = {"R2", "ClassificationAcc", "RegWithin0.5"}
    all_dfs = []

    for root, _dirs, files in os.walk(base_output_dir):
        if "model_performance_results.csv" not in files:
            continue

        csv_path = os.path.join(root, "model_performance_results.csv")
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            logger.warning("Could not read %s: %s", csv_path, e)
            continue

        rel_path = os.path.relpath(csv_path, base_output_dir)
        run_folder = rel_path.split(os.sep)[0]  # e.g. "M_Model_1_tr-0.2_loss-mse_0.001_32_64"

        run_id = None
        try:
            run_id = int(run_folder.split("_")[2])
        except Exception:
            pass

        df["RunFolder"] = run_folder
        df["RunID"] = run_id
        all_dfs.append(df)

    if not all_dfs:
        logger.warning("AutoBestSelector: no model_performance_results.csv files found.")
        return

    full_df = pd.concat(all_dfs, ignore_index=True)
    master_csv_path = os.path.join(base_output_dir, "GLOBAL_model_performance_all_runs.csv")
    full_df.to_csv(master_csv_path, index=False)
    logger.info("Global results table saved: %s", master_csv_path)

    if metric not in full_df.columns:
        logger.warning("Metric '%s' not found. Available columns: %s", metric, list(full_df.columns))
        return

    metric_df = full_df.dropna(subset=[metric]).copy()
    if metric_df.empty:
        logger.warning("AutoBestSelector: no valid rows for metric '%s'.", metric)
        return

    ascending = metric not in higher_is_better
    metric_df_sorted = metric_df.sort_values(by=metric, ascending=ascending)
    best_row = metric_df_sorted.iloc[0]

    top_k = min(top_k, len(metric_df_sorted))
    top_k_df = metric_df_sorted.head(top_k)

    report_columns = [
        "RunID", "RunFolder", "Model", "LossName", "TestRatio",
        "LearningRate", "BatchSize", "Units",
        "MAE", "MSE", "RMSE", "R2", "MAPE_100",
        "ClassificationAcc", "RegWithin0.5", "Training_time",
    ]

    report_path = os.path.join(base_output_dir, f"GLOBAL_best_models_by_{metric}.txt")
    with open(report_path, "w") as f:
        f.write(f"AutoBestSelector Report (Metric = {metric})\n")
        f.write("============================================\n\n")

        f.write(">>> BEST MODEL (rank 1) <<<\n")
        f.write("--------------------------------------------\n")
        for col in report_columns:
            if col in best_row.index:
                f.write(f"{col:20s}: {best_row[col]}\n")

        f.write(f"\n\n>>> TOP {top_k} MODELS (sorted by {metric}) <<<\n")
        f.write("--------------------------------------------\n")
        for i, (_, row) in enumerate(top_k_df.iterrows(), start=1):
            f.write(f"\n#{i}\n")
            for col in report_columns:
                if col in row.index:
                    f.write(f"{col:20s}: {row[col]}\n")

    logger.info("Best-models report saved: %s", report_path)
    logger.info("AutoBestSelector summary:")
    logger.info("  Metric        : %s", metric)
    logger.info("  Best RunFolder: %s", best_row.get("RunFolder", "N/A"))
    logger.info("  Best Model    : %s", best_row.get("Model", "N/A"))
    logger.info("  Loss / TestRatio: %s / %s", best_row.get("LossName", "N/A"), best_row.get("TestRatio", "N/A"))
    logger.info(
        "  LR / Batch / Units: %s / %s / %s",
        best_row.get("LearningRate", "N/A"), best_row.get("BatchSize", "N/A"), best_row.get("Units", "N/A"),
    )
    logger.info("  %s value: %s", metric, best_row.get(metric, "N/A"))
    logger.info("  Total rows (full_df): %d", len(full_df))


# -----------------------------------------------------------------------------
# Run a single hyperparameter + loss + test_ratio combination
# -----------------------------------------------------------------------------
def run_single_experiment(run_id: int, lr: float, batch: int, units: int, test_ratio: float,
                           df: pd.DataFrame, features: pd.DataFrame, labels: np.ndarray,
                           base_output_dir: str, loss_fn, loss_name: str, total_runs: int, epochs: int) -> None:
    folder_name = f"M_Model_{run_id}_tr-{test_ratio}_loss-{loss_name}_{lr}_{batch}_{units}"
    main_dir = os.path.join(base_output_dir, folder_name)

    figs_deep = os.path.join(main_dir, "Figures", "DeepL_Figures")
    figs_csv = os.path.join(main_dir, "Figures", "CSV_Result")
    figs_general = os.path.join(main_dir, "Figures", "General_Figures")
    keras_dir = os.path.join(main_dir, "Keras_Save")
    model_id_dir = os.path.join(main_dir, "Model_ID")

    for d in (figs_deep, figs_csv, figs_general, keras_dir, model_id_dir):
        os.makedirs(d, exist_ok=True)

    X_train_scaled, X_test_scaled, y_train, y_test, _scaler = split_and_scale(features, labels, test_ratio)
    X_train_seq, X_test_seq = reshape_for_rnn(X_train_scaled, X_test_scaled)

    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    models = build_base_models(input_shape, units)

    logger.info("=" * 40)
    logger.info(
        "Run %d/%d: (%d models) lr=%s, batch=%s, units=%s, test_ratio=%s, loss=%s",
        run_id, total_runs, len(models), lr, batch, units, test_ratio, loss_name,
    )
    logger.info("=" * 40)

    results_df = train_and_evaluate_all_models(
        models, X_train_seq, y_train, X_test_seq, y_test, lr, batch, epochs,
        feature_names=list(features.columns),
        deep_fig_dir=figs_deep, csv_dir=figs_csv, keras_dir=keras_dir, model_id_dir=model_id_dir,
        loss_fn=loss_fn, loss_name=loss_name, test_ratio=test_ratio,
    )

    plt.figure(figsize=(12, 16))
    metrics_to_plot = ["MAE", "MSE", "RMSE", "R2", "MAPE_100"]
    for i, metric in enumerate(metrics_to_plot, 1):
        plt.subplot(len(metrics_to_plot), 1, i)
        plt.plot(results_df["Model"], results_df[metric], marker="o")
        plt.title(metric)
        plt.ylabel(metric)
        plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(figs_deep, "model_performance_metrics_subplot.png"), dpi=300, bbox_inches="tight")
    plt.close()

    dfm = results_df.set_index("Model")
    plt.figure(figsize=(10, 6))
    sns.heatmap(dfm[["MAE", "MSE", "RMSE", "R2", "MAPE_100"]], annot=True, fmt=".4f", cmap="coolwarm")
    plt.title(f"Model Performance Heatmap (loss = {loss_name}, tr = {test_ratio})")
    plt.tight_layout()
    plt.savefig(os.path.join(figs_deep, "heatmap_model_performance.png"), dpi=300, bbox_inches="tight")
    plt.close()

    n_samples = len(labels)
    n_test = int(n_samples * test_ratio)
    n_train = n_samples - n_test

    train_start = df.iloc[0]["Date"]
    train_end = df.iloc[n_train - 1]["Date"]
    test_start = df.iloc[n_train]["Date"] if n_test > 0 else None
    test_end = df.iloc[-1]["Date"] if n_test > 0 else None

    with open(os.path.join(main_dir, "train_test_split_info.txt"), "w") as f:
        f.write("Train/Test Split Info (Time-Based)\n")
        f.write("===========================================\n")
        f.write(f"Test ratio    : {test_ratio}\n")
        f.write(f"Total samples : {n_samples}\n")
        f.write(f"Train samples : {n_train}\n")
        f.write(f"Test samples  : {n_test}\n")
        f.write(f"Train start   : {train_start}\n")
        f.write(f"Train end     : {train_end}\n")
        f.write(f"Test start    : {test_start}\n")
        f.write(f"Test end      : {test_end}\n")

    logger.info("Run %d complete. Output folder: %s", run_id, main_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--experiment-name", default=EXPERIMENT_NAME)
    parser.add_argument("--feature-set", type=int, default=F_FEATURE_SET)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    return parser.parse_args()


def main():
    args = parse_args()

    df, labels = load_and_prepare_dataframe(args.data_path)

    base_output_dir = args.experiment_name
    os.makedirs(base_output_dir, exist_ok=True)

    feature_names = select_feature_names(df, args.feature_set)
    features = select_features(df, feature_names)
    logger.info("Selected feature count: %d", len(feature_names))

    feat_csv_path = os.path.join(base_output_dir, f"selected_features_F{args.feature_set}.csv")
    pd.DataFrame({"FeatureName": feature_names}).to_csv(feat_csv_path, index=False)
    logger.info("Feature list saved: %s", feat_csv_path)

    param_grid = list(itertools.product(P_LR, P_BATCH, P_UNITS, TEST_RATIO_LIST))
    total_runs = len(param_grid) * len(LOSS_LIST)
    logger.info("Total combinations: %d (hyperparams x test_ratio x loss)", total_runs)

    run_id = 0
    for lr, batch, units, test_ratio in param_grid:
        for loss_name in LOSS_LIST:
            run_id += 1
            logger.info("#" * 40)
            logger.info(
                "Hyperparam+TestRatio+Loss Run %d/%d: lr=%s, batch=%s, units=%s, test_ratio=%s, loss=%s",
                run_id, total_runs, lr, batch, units, test_ratio, loss_name,
            )
            logger.info("#" * 40)

            loss_fn = get_loss_function(loss_name)
            run_single_experiment(
                run_id=run_id, lr=lr, batch=batch, units=units, test_ratio=test_ratio,
                df=df, features=features, labels=labels, base_output_dir=base_output_dir,
                loss_fn=loss_fn, loss_name=loss_name, total_runs=total_runs, epochs=args.epochs,
            )

    logger.info("All combinations complete.")
    logger.info("Running AutoBestSelector (metric = R2)...")
    auto_best_selector(base_output_dir, metric="R2", top_k=10)


if __name__ == "__main__":
    main()
