#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Time-Aware Classical Machine Learning Benchmark
================================================

Author  : mbs
Project : Active Deformation & Earthquake Processes (ADEP)

DESCRIPTION
-----------
This script implements an extended, time-aware classical machine
learning benchmark for earthquake magnitude modeling, designed to be
directly comparable to the deep-learning pipeline in this repository
(30_TRAIN_DL_TimeAware_Magnitude_Pipeline.py).

The workflow strictly follows chronological (time-based) train/test
splitting, uses the same feature-set convention (F_FEATURE_SET), and
produces both classification- and regression-oriented diagnostics.

In addition to global performance metrics, the script saves
model-specific prediction outputs and error visualizations for
in-depth analysis.

MODELS EVALUATED
----------------
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting Machines
- AdaBoost
- Support Vector Machines (RBF)
- k-Nearest Neighbors
- Naive Bayes
- Multilayer Perceptron (MLP)
- XGBoost (optional, if installed)
- LightGBM (optional, if installed)

DATA & SPLITTING STRATEGY
--------------------------
- Input dataset  : K_Encoded_with_crustal_and_fault.csv
- Feature set    : F_FEATURE_SET = 8 (see feature_sets.py for definitions)
- Targets        : Regression -> Magnitude (float);
                    Classification -> Class = int(Magnitude)
- Train/test split: strictly chronological, first 80% train / last 20% test
- Scaling        : MinMaxScaler (fit on training data only)

OUTPUT
------
Directory: Kmaras_Modular_ClassicML/
- classic_ml_model_results.csv     -- global performance summary (Accuracy, MAE)
- classic_ml_model_accuracies.png  -- model comparison bar chart
- classic_ml_selected_features_F<N>.csv -- feature list used
- summary_statistics_global.csv    -- descriptive statistics of the dataset
- train_test_split_info.txt        -- time-based split metadata
- per-model: <model>_ytest_ypred.csv, <model>_error_and_scatter.png

USAGE
-----
Run directly:

    python 31_classic_ml_timeaware_benchmark.py

NOTES
-----
- No random shuffling is used (strict temporal causality preserved)
- Magnitude regression error is evaluated via class-based predictions,
  to keep results comparable to the DL pipeline's outputs
- Safe to re-run; outputs are overwritten consistently

LICENSE
-------
For academic and research use.
"""

import argparse
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from feature_sets import FEATURE_SETS, add_temporal_columns, select_feature_names, select_features

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# XGBoost and LightGBM are optional; skip gracefully if not installed.
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATA_PATH = "K_Encoded_with_crustal_and_fault.csv"
EXPERIMENT_NAME = "Kmaras_Modular_ClassicML"
F_FEATURE_SET = 8  # Must match the feature set used by the DL pipeline
TEST_RATIO = 0.2   # Time-based split ratio (last 20% held out as test)


def save_predictions_and_plots(model_name: str, dates, y_true_reg, y_pred_reg, out_dir: str) -> None:
    """Save test-set actual/predicted magnitudes to CSV and produce a
    2-panel diagnostic figure (absolute error over time + actual-vs-predicted scatter).
    """
    os.makedirs(out_dir, exist_ok=True)

    safe_name = (
        model_name.lower().replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")
    )

    dates = np.array(dates)
    y_true_reg = np.array(y_true_reg, dtype=float)
    y_pred_reg = np.array(y_pred_reg, dtype=float)
    errors = y_true_reg - y_pred_reg
    abs_errors = np.abs(errors)

    df_out = pd.DataFrame({
        "Date": dates,
        "Actual_Magnitude": y_true_reg,
        "Predicted_Magnitude": y_pred_reg,
        "Error": errors,
        "AbsError": abs_errors,
    })
    df_out.to_csv(os.path.join(out_dir, f"{safe_name}_ytest_ypred.csv"), index=False)

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(abs_errors, marker="o", linestyle="-", alpha=0.7)
    plt.title(f"{model_name} - Abs Error (|y_true - y_pred|)")
    plt.xlabel("Test Sample Index")
    plt.ylabel("Abs Error")
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.subplot(1, 2, 2)
    plt.scatter(y_true_reg, y_pred_reg, alpha=0.4)
    lo = min(y_true_reg.min(), y_pred_reg.min())
    hi = max(y_true_reg.max(), y_pred_reg.max())
    plt.plot([lo, hi], [lo, hi], "r--")
    plt.title(f"{model_name} - Actual vs Predicted")
    plt.xlabel("Actual Magnitude")
    plt.ylabel("Predicted Magnitude")
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{safe_name}_error_and_scatter.png"), dpi=300, bbox_inches="tight")
    plt.close()


def load_and_prepare_dataframe(csv_path: str, experiment_dir: str) -> tuple:
    """Load the catalog, parse/sort by date, add basic temporal features,
    and return (dataframe, magnitude labels).
    """
    df = pd.read_csv(csv_path)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values(by="Date", ascending=True)
    df = add_temporal_columns(df)

    labels = df["Magnitude"].values.astype(float)

    os.makedirs(experiment_dir, exist_ok=True)
    summary = df.describe(include="all")
    summary.to_csv(os.path.join(experiment_dir, "summary_statistics_global.csv"))

    logger.info("Data loaded: %s (%d rows)", csv_path, df.shape[0])
    return df, labels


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

    logger.info("Time-based train/test split (Classic ML):")
    logger.info("  Total samples : %d", n_samples)
    logger.info("  Train samples : %d (%d%%)", n_train, int((1 - test_size) * 100))
    logger.info("  Test samples  : %d (%d%%)", n_test, int(test_size * 100))

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, n_train, n_test


def build_models() -> dict:
    """Instantiate the classical ML models to benchmark."""
    models = {
        "Logistic Regression": LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(criterion="gini", max_depth=None, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting Machines": GradientBoostingClassifier(
            n_estimators=50,  # shallow/fast configuration (fewer, shallower trees, subsampled)
            max_depth=2,
            subsample=0.7,
            random_state=42,
        ),
        "Support Vector Machines": SVC(kernel="rbf", random_state=42),
        "k-Nearest Neighbors": KNeighborsClassifier(),
        "Naive Bayes": GaussianNB(),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "Multilayer Perceptron": MLPClassifier(max_iter=1000, random_state=42),
    }

    if HAS_XGB:
        models["XGBoost"] = xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
    else:
        logger.warning("xgboost not installed; skipping XGBoost model.")

    if HAS_LGB:
        models["LightGBM"] = lgb.LGBMClassifier(random_state=42)
    else:
        logger.warning("lightgbm not installed; skipping LightGBM model.")

    return models


def write_split_info(path: str, test_ratio: float, n_total: int, n_train: int, n_test: int,
                      train_start, train_end, test_start, test_end) -> None:
    with open(path, "w") as f:
        f.write("Train/Test Split Info (Time-Based - Classic ML)\n")
        f.write("===========================================\n")
        f.write(f"Test ratio      : {test_ratio}\n")
        f.write(f"Total samples   : {n_total}\n")
        f.write(f"Train samples   : {n_train}\n")
        f.write(f"Test samples    : {n_test}\n")
        f.write(f"Train start     : {train_start}\n")
        f.write(f"Train end       : {train_end}\n")
        f.write(f"Test start      : {test_start}\n")
        f.write(f"Test end        : {test_end}\n")


def run_classic_ml(data_path: str, experiment_dir: str, feature_set: int, test_ratio: float) -> None:
    os.makedirs(experiment_dir, exist_ok=True)

    df, labels_reg = load_and_prepare_dataframe(data_path, experiment_dir)

    feature_names = select_feature_names(df, feature_set)
    features = select_features(df, feature_names)
    logger.info("Selected feature count: %d", len(feature_names))

    pd.DataFrame({"FeatureName": feature_names}).to_csv(
        os.path.join(experiment_dir, f"classic_ml_selected_features_F{feature_set}.csv"), index=False,
    )

    y_class = labels_reg.astype(int)

    X_train, X_test, y_train_reg, y_test_reg, scaler, n_train, n_test = split_and_scale(
        features, labels_reg, test_ratio
    )
    y_train_cls = y_class[:n_train]
    y_test_cls = y_class[n_train:]

    train_start = df.iloc[0]["Date"]
    train_end = df.iloc[n_train - 1]["Date"]
    test_start = df.iloc[n_train]["Date"] if n_test > 0 else None
    test_end = df.iloc[-1]["Date"] if n_test > 0 else None

    write_split_info(
        os.path.join(experiment_dir, "train_test_split_info.txt"),
        test_ratio, len(labels_reg), n_train, n_test, train_start, train_end, test_start, test_end,
    )

    test_dates = df.iloc[n_train:]["Date"].values

    models = build_models()
    results = []

    for model_name, model in models.items():
        logger.info("Training %s...", model_name)
        try:
            model.fit(X_train, y_train_cls)
            y_pred_cls = model.predict(X_test)
            y_pred_mag = y_pred_cls.astype(float)  # class used directly as magnitude prediction

            acc = accuracy_score(y_test_cls, y_pred_cls)
            mae_mag = mean_absolute_error(y_test_reg, y_pred_mag)
            logger.info("%s: Accuracy=%.4f, MAE(Magnitude)=%.4f", model_name, acc, mae_mag)

            save_predictions_and_plots(model_name, test_dates, y_test_reg, y_pred_mag, experiment_dir)

            results.append({
                "Model": model_name, "Accuracy": acc, "MAE_Magnitude": mae_mag,
                "Train_Size": n_train, "Test_Size": n_test,
            })
        except Exception as e:
            logger.error("Error training %s: %s", model_name, e)
            results.append({
                "Model": model_name, "Accuracy": np.nan, "MAE_Magnitude": np.nan,
                "Train_Size": n_train, "Test_Size": n_test,
            })

    results_df = pd.DataFrame(results)
    csv_path = os.path.join(experiment_dir, "classic_ml_model_results.csv")
    results_df.to_csv(csv_path, index=False, encoding="utf-8")
    logger.info("Results saved to: %s", csv_path)

    valid_results = results_df.dropna(subset=["Accuracy"])
    plt.figure(figsize=(10, 6))
    plt.bar(valid_results["Model"], valid_results["Accuracy"])
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    plt.title(f"Classic ML Model Accuracy Comparison\n(time-based split, F={feature_set})")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig_path = os.path.join(experiment_dir, "classic_ml_model_accuracies.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Accuracy chart saved to: %s", fig_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--experiment-dir", default=EXPERIMENT_NAME)
    parser.add_argument("--feature-set", type=int, default=F_FEATURE_SET, choices=sorted(set(FEATURE_SETS) | {2}))
    parser.add_argument("--test-ratio", type=float, default=TEST_RATIO)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_classic_ml(args.data_path, args.experiment_dir, args.feature_set, args.test_ratio)
