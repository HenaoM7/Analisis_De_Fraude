"""
ml_models.py — Unsupervised anomaly detection with scikit-learn.

Models:
1. Isolation Forest — tree-based, efficient on large datasets
2. Local Outlier Factor — density-based, good for clustered normal behavior

Both use contamination=0.05 (5% expected anomaly rate).
An ensemble label is also computed: True if either model flags the transaction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.metrics import precision_score, recall_score, f1_score

from src.config import (
    ML_CONTAMINATION, ML_IF_N_ESTIMATORS, ML_LOF_N_NEIGHBORS, RANDOM_SEED,
    PAYMENT_METHODS,
)


# ─── Feature Engineering ──────────────────────────────────────────────────────

def prepare_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """
    Builds a feature matrix suitable for unsupervised anomaly detection.

    Features:
    - amount_log:              log1p(amount)           — normalized scale
    - hour_of_day:             0–23
    - day_of_week:             0 (Mon) – 6 (Sun)
    - is_weekend:              0/1
    - payment_method_encoded:  ordinal encoded
    - user_txn_count:          total transactions per user
    - user_avg_amount:         user's historical average amount
    - user_std_amount:         user's historical std of amount
    - amount_ratio_to_avg:     amount / user_avg (relative magnitude)

    Returns:
    - X_scaled (np.ndarray): StandardScaler-normalized feature matrix
    - feature_names (list[str])
    """
    feat = df.copy()
    feat["transaction_date"] = pd.to_datetime(feat["transaction_date"])

    # Temporal features
    feat["amount_log"] = np.log1p(feat["amount"])
    feat["hour_of_day"] = feat["transaction_date"].dt.hour
    feat["day_of_week"] = feat["transaction_date"].dt.dayofweek
    feat["is_weekend"] = (feat["day_of_week"] >= 5).astype(int)

    # Payment method encoding
    enc = OrdinalEncoder(
        categories=[PAYMENT_METHODS],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    feat["payment_method_encoded"] = enc.fit_transform(
        feat[["payment_method"]]
    ).flatten()

    # User-level aggregates
    user_stats = (
        feat.groupby("user_id")["amount"]
        .agg(user_txn_count="count", user_avg_amount="mean", user_std_amount="std")
        .fillna(0)
        .reset_index()
    )
    feat = feat.merge(user_stats, on="user_id", how="left")

    feat["user_std_amount"] = feat["user_std_amount"].fillna(0)
    safe_avg = feat["user_avg_amount"].replace(0, 1.0)
    feat["amount_ratio_to_avg"] = (feat["amount"] / safe_avg).round(4)

    feature_names = [
        "amount_log",
        "hour_of_day",
        "day_of_week",
        "is_weekend",
        "payment_method_encoded",
        "user_txn_count",
        "user_avg_amount",
        "user_std_amount",
        "amount_ratio_to_avg",
    ]

    X = feat[feature_names].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, feature_names


# ─── Models ───────────────────────────────────────────────────────────────────

def run_isolation_forest(
    X: np.ndarray,
    contamination: float = ML_CONTAMINATION,
) -> np.ndarray:
    """
    Isolation Forest anomaly detection.
    Returns array of int labels: -1 (anomaly), 1 (normal).
    """
    print(f"[ML]  Training Isolation Forest "
          f"(n_estimators={ML_IF_N_ESTIMATORS}, contamination={contamination})...")
    model = IsolationForest(
        n_estimators=ML_IF_N_ESTIMATORS,
        contamination=contamination,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    labels = model.fit_predict(X)
    n_anomalies = (labels == -1).sum()
    print(f"[ML]  IF anomalies: {n_anomalies:,} ({n_anomalies / len(labels) * 100:.2f}%)")
    return labels


def run_lof(
    X: np.ndarray,
    n_neighbors: int = ML_LOF_N_NEIGHBORS,
    contamination: float = ML_CONTAMINATION,
) -> np.ndarray:
    """
    Local Outlier Factor anomaly detection.
    Returns array of int labels: -1 (anomaly), 1 (normal).
    """
    print(f"[ML]  Training Local Outlier Factor "
          f"(n_neighbors={n_neighbors}, contamination={contamination})...")
    model = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
        n_jobs=-1,
    )
    labels = model.fit_predict(X)
    n_anomalies = (labels == -1).sum()
    print(f"[ML]  LOF anomalies: {n_anomalies:,} ({n_anomalies / len(labels) * 100:.2f}%)")
    return labels


# ─── Analysis Orchestrator ────────────────────────────────────────────────────

def run_ml_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full ML pipeline: feature engineering → IF → LOF → ensemble.

    Adds columns to df:
    - ml_if_label (int):         -1 or 1 from Isolation Forest
    - ml_lof_label (int):        -1 or 1 from LOF
    - ml_if_anomaly (bool):      True if IF flagged as anomaly
    - ml_lof_anomaly (bool):     True if LOF flagged as anomaly
    - ml_ensemble_anomaly (bool): True if either model flags it
    """
    print("[ML]  Preparing features...")
    X, feature_names = prepare_features(df)
    print(f"[ML]  Feature matrix: {X.shape[0]:,} rows × {X.shape[1]} features")

    if_labels = run_isolation_forest(X)
    lof_labels = run_lof(X)

    result = df.copy()
    result["ml_if_label"] = if_labels
    result["ml_lof_label"] = lof_labels
    result["ml_if_anomaly"] = if_labels == -1
    result["ml_lof_anomaly"] = lof_labels == -1
    result["ml_ensemble_anomaly"] = result["ml_if_anomaly"] | result["ml_lof_anomaly"]

    ensemble_count = result["ml_ensemble_anomaly"].sum()
    print(f"[ML]  Ensemble anomalies: {ensemble_count:,} ({ensemble_count / len(result) * 100:.2f}%)")
    return result


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_ml_models(df: pd.DataFrame) -> dict:
    """
    Computes simulated performance metrics using status='flagged' as ground truth.

    This simulates a precision/recall analysis:
    - True Positives: model flagged AND status='flagged'
    - False Positives: model flagged AND status!='flagged'
    - False Negatives: model NOT flagged AND status='flagged'
    - True Negatives: model NOT flagged AND status!='flagged'

    Returns a dict with metrics for both models and the ensemble.
    """
    y_true = (df["status"] == "flagged").astype(int)

    def _metrics(y_pred_bool: pd.Series, name: str) -> dict:
        y_pred = y_pred_bool.astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        return {
            f"{name}_precision": round(precision, 4),
            f"{name}_recall": round(recall, 4),
            f"{name}_f1": round(f1, 4),
            f"{name}_false_positive_rate": round(fpr, 4),
            f"{name}_TP": tp,
            f"{name}_FP": fp,
            f"{name}_TN": tn,
            f"{name}_FN": fn,
        }

    metrics = {}
    metrics.update(_metrics(df["ml_if_anomaly"], "isolation_forest"))
    metrics.update(_metrics(df["ml_lof_anomaly"], "lof"))
    metrics.update(_metrics(df["ml_ensemble_anomaly"], "ensemble"))

    print("\n[ML]  Model Evaluation (ground truth: status='flagged')")
    print(f"      Isolation Forest → Precision: {metrics['isolation_forest_precision']:.3f} | "
          f"Recall: {metrics['isolation_forest_recall']:.3f} | "
          f"F1: {metrics['isolation_forest_f1']:.3f}")
    print(f"      LOF              → Precision: {metrics['lof_precision']:.3f} | "
          f"Recall: {metrics['lof_recall']:.3f} | "
          f"F1: {metrics['lof_f1']:.3f}")
    print(f"      Ensemble         → Precision: {metrics['ensemble_precision']:.3f} | "
          f"Recall: {metrics['ensemble_recall']:.3f} | "
          f"F1: {metrics['ensemble_f1']:.3f}")
    print(f"      Simulated FPR    → IF: {metrics['isolation_forest_false_positive_rate']:.3f} | "
          f"LOF: {metrics['lof_false_positive_rate']:.3f} | "
          f"Ensemble: {metrics['ensemble_false_positive_rate']:.3f}")
    return metrics
