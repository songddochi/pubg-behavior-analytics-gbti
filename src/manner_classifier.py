"""Behavioral feature engineering and dual-threshold RBF-SVM manner classifier.

Derived from the ToBig's 22nd PUBG G-BTI team project (ru2zi/TOBIGS_PUBG_GBTI).
"""

from __future__ import annotations

import os
import joblib
import numpy as np
import pandas as pd


REQUIRED_RAW_COLS = ("kills", "team_kills", "road_kills", "vehicle_destroys")
MODEL_FEATURES = ("team_kill_ratio", "road_kill_ratio", "vehicle_destroy_ratio")


def build_manner_features(df_user: pd.DataFrame) -> pd.DataFrame:
    """Compute normalized behavioral ratios from raw player match telemetry."""
    missing = [c for c in REQUIRED_RAW_COLS if c not in df_user.columns]
    if missing:
        raise KeyError(f"Missing required telemetry columns: {missing}")

    df = df_user.copy()
    denom = df["kills"] + 1.0
    df["team_kill_ratio"] = df["team_kills"] / denom
    df["road_kill_ratio"] = df["road_kills"] / denom
    df["vehicle_destroy_ratio"] = df["vehicle_destroys"] / denom
    return df


def classify_with_dual_threshold(
    df_user: pd.DataFrame,
    svm_model,
    scaler,
    lower_threshold: float,
    upper_threshold: float,
) -> pd.DataFrame:
    """Score player behavior using RBF-SVM decision function and dual thresholds."""
    df = build_manner_features(df_user)
    X = df[list(MODEL_FEATURES)].to_numpy()

    if np.all(X == 0):
        df["decision_score"] = 0.0
        df["manner_label"] = "manner"
        return df

    X_scaled = scaler.transform(X)
    scores = svm_model.decision_function(X_scaled)
    labels = np.where(
        scores < lower_threshold,
        "none-manner",
        np.where(scores > upper_threshold, "manner", "unlabeled"),
    )
    df["decision_score"] = scores
    df["manner_label"] = labels
    return df


def load_artifacts(model_path: str, scaler_path: str, thresholds_path: str) -> tuple:
    """Load serialized SVM model, StandardScaler, and threshold bounds."""
    for path in (model_path, scaler_path, thresholds_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Artifact not found: {path}")

    thresholds = joblib.load(thresholds_path)
    return (
        joblib.load(model_path),
        joblib.load(scaler_path),
        thresholds["lower_threshold"],
        thresholds["upper_threshold"],
    )
