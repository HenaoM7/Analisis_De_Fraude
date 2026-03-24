"""
statistical_analysis.py — Statistical fraud detection.

Implements:
1. Z-Score per user (amount outliers within user's own history)
2. Global IQR outlier detection
3. Visualization: histogram + boxplot
4. Rule-based flag columns from SQL results
5. Risk score: weighted sum of rules → Low / Medium / High
6. User-level risk profile aggregation
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe for scripts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import (
    ZSCORE_THRESHOLD, IQR_MULTIPLIER,
    WEIGHT_DUPLICATE, WEIGHT_VELOCITY, WEIGHT_AMOUNT, WEIGHT_LOCATION,
    RISK_LOW_MAX, RISK_MEDIUM_MAX,
    REPORTS_DIR,
)

sns.set_theme(style="whitegrid", palette="muted")


# ─── Z-Score ──────────────────────────────────────────────────────────────────

def compute_zscore_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes per-user Z-score of transaction amounts.
    Users with only 1 transaction get zscore=0.

    Adds columns:
    - zscore_amount (float): z-score within the user's transaction history
    - flag_zscore (bool): True if |zscore| > ZSCORE_THRESHOLD
    """
    df = df.copy()

    user_mean = df.groupby("user_id")["amount"].transform("mean")
    user_std = df.groupby("user_id")["amount"].transform("std").fillna(1.0)
    user_std = user_std.replace(0, 1.0)  # avoid division by zero for single-txn users

    df["zscore_amount"] = ((df["amount"] - user_mean) / user_std).round(4)
    df["flag_zscore"] = df["zscore_amount"].abs() > ZSCORE_THRESHOLD

    n_flagged = df["flag_zscore"].sum()
    pct = n_flagged / len(df) * 100
    print(f"[STAT] Z-Score flags: {n_flagged:,} ({pct:.2f}%) transactions")
    return df


# ─── IQR Outliers ─────────────────────────────────────────────────────────────

def compute_iqr_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Global IQR outlier detection on transaction amounts.
    lower_fence = Q1 - 1.5 * IQR
    upper_fence = Q3 + 1.5 * IQR

    Adds column:
    - flag_iqr (bool): True if amount is outside [lower_fence, upper_fence]
    """
    df = df.copy()
    q1 = df["amount"].quantile(0.25)
    q3 = df["amount"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - IQR_MULTIPLIER * iqr
    upper = q3 + IQR_MULTIPLIER * iqr

    df["flag_iqr"] = (df["amount"] < lower) | (df["amount"] > upper)

    n_flagged = df["flag_iqr"].sum()
    pct = n_flagged / len(df) * 100
    print(f"[STAT] IQR flags: {n_flagged:,} ({pct:.2f}%) | "
          f"fences: [{lower:.2f}, {upper:.2f}]")
    return df


# ─── Visualizations ───────────────────────────────────────────────────────────

def plot_amount_distribution(
    df: pd.DataFrame,
    output_dir: Path = REPORTS_DIR,
) -> None:
    """
    Saves two PNG charts to reports/:
    1. histogram_amount.png — log-scaled amount histogram with IQR fences
    2. boxplot_amount_by_status.png — boxplot grouped by transaction status
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Histogram ─────────────────────────────────────────────────────────────
    q1 = df["amount"].quantile(0.25)
    q3 = df["amount"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - IQR_MULTIPLIER * iqr
    upper = q3 + IQR_MULTIPLIER * iqr

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.histplot(
        data=df,
        x="amount",
        bins=80,
        log_scale=(False, True),
        color="#4C72B0",
        alpha=0.75,
        ax=ax,
    )
    ax.axvline(lower, color="#DD4444", linestyle="--", linewidth=1.5, label=f"IQR lower fence (${lower:,.0f})")
    ax.axvline(upper, color="#DD4444", linestyle="-",  linewidth=1.5, label=f"IQR upper fence (${upper:,.0f})")
    ax.axvline(df["amount"].median(), color="#2CA02C", linestyle=":", linewidth=1.5, label=f"Median (${df['amount'].median():,.0f})")
    ax.set_title("Transaction Amount Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Amount (USD)")
    ax.set_ylabel("Count (log scale)")
    ax.legend()
    plt.tight_layout()
    hist_path = output_dir / "histogram_amount.png"
    fig.savefig(hist_path, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Saved: {hist_path}")

    # ── Boxplot ────────────────────────────────────────────────────────────────
    status_order = ["approved", "pending", "declined", "flagged"]
    present = [s for s in status_order if s in df["status"].unique()]

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(
        data=df[df["status"].isin(present)],
        x="status",
        y="amount",
        order=present,
        palette={"approved": "#2CA02C", "pending": "#FF7F0E",
                 "declined": "#1F77B4", "flagged": "#D62728"},
        showfliers=False,
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set_title("Transaction Amount by Status (log scale, outliers hidden)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Status")
    ax.set_ylabel("Amount (USD, log scale)")
    plt.tight_layout()
    box_path = output_dir / "boxplot_amount_by_status.png"
    fig.savefig(box_path, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Saved: {box_path}")


# ─── Rule Flags ───────────────────────────────────────────────────────────────

def compute_rule_flags(
    df: pd.DataFrame,
    sql_results: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Adds 4 boolean rule flag columns derived from SQL analysis results.

    Columns added:
    - rule_duplicate (bool)
    - rule_velocity  (bool)
    - rule_amount    (bool)
    - rule_location  (bool)
    """
    df = df.copy()

    # Duplicate: both original and duplicate transaction IDs are flagged
    dup_df = sql_results.get("duplicates", pd.DataFrame())
    dup_ids: set = set()
    if not dup_df.empty:
        if "txn_id_original" in dup_df.columns:
            dup_ids.update(dup_df["txn_id_original"].tolist())
            dup_ids.update(dup_df["txn_id_duplicate"].tolist())

    # Velocity
    vel_df = sql_results.get("velocity", pd.DataFrame())
    vel_ids = set(vel_df["transaction_id"].tolist()) if not vel_df.empty else set()

    # Location anomaly: flag both transactions in each pair
    loc_df = sql_results.get("location", pd.DataFrame())
    loc_ids: set = set()
    if not loc_df.empty:
        if "txn_id_1" in loc_df.columns:
            loc_ids.update(loc_df["txn_id_1"].tolist())
            loc_ids.update(loc_df["txn_id_2"].tolist())

    # Amount anomaly
    amt_df = sql_results.get("amount", pd.DataFrame())
    amt_ids = set(amt_df["transaction_id"].tolist()) if not amt_df.empty else set()

    df["rule_duplicate"] = df["transaction_id"].isin(dup_ids)
    df["rule_velocity"]  = df["transaction_id"].isin(vel_ids)
    df["rule_location"]  = df["transaction_id"].isin(loc_ids)
    df["rule_amount"]    = df["transaction_id"].isin(amt_ids)

    print(f"[RULE] rule_duplicate: {df['rule_duplicate'].sum():,}")
    print(f"[RULE] rule_velocity:  {df['rule_velocity'].sum():,}")
    print(f"[RULE] rule_location:  {df['rule_location'].sum():,}")
    print(f"[RULE] rule_amount:    {df['rule_amount'].sum():,}")
    return df


# ─── Risk Score ───────────────────────────────────────────────────────────────

def compute_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes a weighted risk score per transaction.

    risk_score = rule_duplicate*30 + rule_velocity*25
               + rule_amount*25 + rule_location*20

    Max possible score = 100 (all 4 rules triggered).

    Adds columns:
    - risk_score (int)
    - risk_label (str): 'Low' | 'Medium' | 'High'
    """
    df = df.copy()
    df["risk_score"] = (
        df["rule_duplicate"].astype(int) * WEIGHT_DUPLICATE
        + df["rule_velocity"].astype(int) * WEIGHT_VELOCITY
        + df["rule_amount"].astype(int)   * WEIGHT_AMOUNT
        + df["rule_location"].astype(int) * WEIGHT_LOCATION
    )

    df["risk_label"] = pd.cut(
        df["risk_score"],
        bins=[-1, RISK_LOW_MAX, RISK_MEDIUM_MAX, 100],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    dist = df["risk_label"].value_counts()
    print(f"[RISK] Score distribution:")
    for label in ["Low", "Medium", "High"]:
        n = dist.get(label, 0)
        pct = n / len(df) * 100
        print(f"       {label}: {n:,} ({pct:.2f}%)")
    return df


# ─── User Risk Profile ────────────────────────────────────────────────────────

def compute_user_risk_profile(
    txns_df: pd.DataFrame,
    users_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregates transaction-level risk to a user-level profile.

    Returns a DataFrame with one row per user, containing:
    - max_risk_score, avg_risk_score
    - n_total_transactions, n_flagged_transactions, flag_rate
    - total_amount, total_amount_at_risk, pct_amount_at_risk
    - final_risk_label
    - days_since_registration
    """
    agg = txns_df.groupby("user_id").agg(
        max_risk_score=("risk_score", "max"),
        avg_risk_score=("risk_score", "mean"),
        n_total_transactions=("transaction_id", "count"),
        n_flagged_transactions=("rule_duplicate", lambda x: (
            txns_df.loc[x.index, ["rule_duplicate", "rule_velocity",
                                   "rule_location", "rule_amount"]]
            .any(axis=1).sum()
        )),
        total_amount=("amount", "sum"),
        total_amount_at_risk=("amount", lambda x: (
            x[txns_df.loc[x.index, "risk_label"] != "Low"].sum()
        )),
    ).reset_index()

    agg["avg_risk_score"] = agg["avg_risk_score"].round(2)
    agg["flag_rate"] = (agg["n_flagged_transactions"] / agg["n_total_transactions"]).round(4)
    agg["pct_amount_at_risk"] = (
        (agg["total_amount_at_risk"] / agg["total_amount"].replace(0, np.nan)) * 100
    ).round(2).fillna(0)

    # Determine final risk label from max_risk_score
    agg["final_risk_label"] = pd.cut(
        agg["max_risk_score"],
        bins=[-1, RISK_LOW_MAX, RISK_MEDIUM_MAX, 100],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    # Merge user metadata
    users_enriched = users_df.copy()
    users_enriched["registration_date"] = pd.to_datetime(users_enriched["registration_date"])
    today = pd.Timestamp("2024-12-31")
    users_enriched["days_since_registration"] = (
        today - users_enriched["registration_date"]
    ).dt.days

    result = users_enriched.merge(agg, on="user_id", how="left")
    result = result.fillna(0)

    high_risk_users = (result["final_risk_label"] == "High").sum()
    print(f"[USER] High-risk users: {high_risk_users:,} / {len(result):,}")
    return result
