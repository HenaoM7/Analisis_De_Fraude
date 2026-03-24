"""
export_powerbi.py — Prepares and exports Power BI-ready CSV files.

All heavy aggregations are pre-computed here so the Power BI dashboard
remains fast and the CSV files are self-contained.

Exports:
1. pbi_executive_overview.csv  — daily KPIs + summary TOTAL row
2. pbi_anomaly_detection.csv   — all transactions with full flag columns
3. pbi_user_risk.csv           — one row per user with risk aggregates
4. pbi_temporal_trends.csv     — heatmap data (hour × day) + monthly trends
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import EXPORTS_DIR


# ─── 1. Executive Overview ────────────────────────────────────────────────────

def export_executive_overview(
    txns_df: pd.DataFrame,
    users_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Daily KPI table for the executive overview dashboard page.
    Includes a final TOTAL row for overall KPI cards.
    """
    df = txns_df.copy()
    df["date"] = pd.to_datetime(df["transaction_date"]).dt.date

    is_flagged = (
        df["rule_duplicate"] | df["rule_velocity"]
        | df["rule_amount"] | df["rule_location"]
        | (df["status"] == "flagged")
    )
    df["is_any_anomaly"] = is_flagged

    daily = (
        df.groupby("date")
        .agg(
            total_transactions=("transaction_id", "count"),
            total_amount=("amount", "sum"),
            flagged_transactions=("is_any_anomaly", "sum"),
            flagged_amount=("amount", lambda x: x[is_flagged.loc[x.index]].sum()),
            high_risk=("risk_label", lambda x: (x == "High").sum()),
            medium_risk=("risk_label", lambda x: (x == "Medium").sum()),
            low_risk=("risk_label", lambda x: (x == "Low").sum()),
            ml_ensemble_flagged=("ml_ensemble_anomaly", "sum"),
        )
        .reset_index()
    )

    daily["pct_flagged"] = (daily["flagged_transactions"] / daily["total_transactions"] * 100).round(2)
    daily["total_amount"] = daily["total_amount"].round(2)
    daily["flagged_amount"] = daily["flagged_amount"].round(2)
    daily["date"] = daily["date"].astype(str)

    # ── TOTAL summary row ──────────────────────────────────────────────────────
    total_txns = len(df)
    total_flagged = int(is_flagged.sum())
    total_amount = round(float(df["amount"].sum()), 2)
    flagged_amount = round(float(df.loc[is_flagged, "amount"].sum()), 2)
    high_risk_users = int((users_df["final_risk_label"] == "High").sum()) if "final_risk_label" in users_df.columns else 0

    summary_row = pd.DataFrame([{
        "date": "TOTAL",
        "total_transactions": total_txns,
        "total_amount": total_amount,
        "flagged_transactions": total_flagged,
        "flagged_amount": flagged_amount,
        "high_risk": int((df["risk_label"] == "High").sum()),
        "medium_risk": int((df["risk_label"] == "Medium").sum()),
        "low_risk": int((df["risk_label"] == "Low").sum()),
        "ml_ensemble_flagged": int(df["ml_ensemble_anomaly"].sum()),
        "pct_flagged": round(total_flagged / total_txns * 100, 2),
        # Extra KPI fields
        "kpi_pct_suspicious": round(total_flagged / total_txns * 100, 2),
        "kpi_high_risk_users": high_risk_users,
        "kpi_amount_at_risk": flagged_amount,
        "kpi_anomaly_per_day": round(total_flagged / max(len(daily), 1), 2),
    }])

    result = pd.concat([daily, summary_row], ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"[EXPORT] {output_path.name}: {len(result)} rows")


# ─── 2. Anomaly Detection ─────────────────────────────────────────────────────

def export_anomaly_detection(
    txns_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Full transaction table with all detection flags.
    Used for scatter plots, anomaly type breakdown, and drillthrough tables.
    """
    df = txns_df.copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    df["date"] = df["transaction_date"].dt.date.astype(str)
    df["hour_of_day"] = df["transaction_date"].dt.hour

    df["is_any_anomaly"] = (
        df["rule_duplicate"] | df["rule_velocity"]
        | df["rule_amount"] | df["rule_location"]
        | df["ml_ensemble_anomaly"]
    )

    cols = [
        "transaction_id", "user_id", "date", "hour_of_day",
        "transaction_date", "amount", "city", "payment_method", "status",
        "rule_duplicate", "rule_velocity", "rule_amount", "rule_location",
        "risk_score", "risk_label",
        "zscore_amount", "flag_zscore", "flag_iqr",
        "ml_if_anomaly", "ml_lof_anomaly", "ml_ensemble_anomaly",
        "is_any_anomaly",
    ]
    export_cols = [c for c in cols if c in df.columns]
    result = df[export_cols]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"[EXPORT] {output_path.name}: {len(result):,} rows")


# ─── 3. User Risk ─────────────────────────────────────────────────────────────

def export_user_risk(
    user_risk_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    User-level risk profile.
    Used for the user risk page: maps, bar charts, scatter plots.
    """
    df = user_risk_df.copy()

    cols = [
        "user_id", "registration_date", "country", "risk_profile",
        "days_since_registration",
        "max_risk_score", "avg_risk_score",
        "n_total_transactions", "n_flagged_transactions", "flag_rate",
        "total_amount", "total_amount_at_risk", "pct_amount_at_risk",
        "final_risk_label",
    ]
    export_cols = [c for c in cols if c in df.columns]
    result = df[export_cols].sort_values("max_risk_score", ascending=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"[EXPORT] {output_path.name}: {len(result):,} rows")


# ─── 4. Temporal Trends ───────────────────────────────────────────────────────

def export_temporal_trends(
    txns_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Two datasets in one CSV (distinguished by a 'granularity' column):
    1. Hour × Day heatmap (granularity='hourly')
    2. Monthly trends (granularity='monthly')
    """
    df = txns_df.copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    df["hour_of_day"] = df["transaction_date"].dt.hour
    df["day_of_week"] = df["transaction_date"].dt.dayofweek

    day_names = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday",
                 4: "Friday", 5: "Saturday", 6: "Sunday"}
    df["day_name"] = df["day_of_week"].map(day_names)

    df["is_any_anomaly"] = (
        df["rule_duplicate"] | df["rule_velocity"]
        | df["rule_amount"] | df["rule_location"]
        | df["ml_ensemble_anomaly"]
    )
    df["year_month"] = df["transaction_date"].dt.to_period("M").astype(str)

    # ── Hourly heatmap ─────────────────────────────────────────────────────────
    hourly = (
        df.groupby(["hour_of_day", "day_of_week", "day_name"])
        .agg(
            total_transactions=("transaction_id", "count"),
            anomaly_transactions=("is_any_anomaly", "sum"),
            avg_amount=("amount", "mean"),
            total_amount=("amount", "sum"),
        )
        .reset_index()
    )
    hourly["anomaly_rate"] = (hourly["anomaly_transactions"] / hourly["total_transactions"]).round(4)
    hourly["avg_amount"] = hourly["avg_amount"].round(2)
    hourly["total_amount"] = hourly["total_amount"].round(2)
    hourly["granularity"] = "hourly"

    # ── Monthly trends ─────────────────────────────────────────────────────────
    monthly = (
        df.groupby("year_month")
        .agg(
            total_transactions=("transaction_id", "count"),
            flagged_count=("is_any_anomaly", "sum"),
            avg_risk_score=("risk_score", "mean"),
            total_amount=("amount", "sum"),
            high_risk_count=("risk_label", lambda x: (x == "High").sum()),
        )
        .reset_index()
    )
    monthly["anomaly_rate"] = (monthly["flagged_count"] / monthly["total_transactions"]).round(4)
    monthly["avg_risk_score"] = monthly["avg_risk_score"].round(2)
    monthly["total_amount"] = monthly["total_amount"].round(2)
    monthly["cumulative_amount_at_risk"] = (
        monthly["total_amount"] * monthly["anomaly_rate"]
    ).cumsum().round(2)
    monthly["granularity"] = "monthly"
    monthly["hour_of_day"] = None
    monthly["day_of_week"] = None
    monthly["day_name"] = None
    monthly["avg_amount"] = monthly["total_amount"] / monthly["total_transactions"]
    monthly["anomaly_transactions"] = monthly["flagged_count"]
    monthly.rename(columns={"year_month": "period"}, inplace=True)
    hourly["period"] = (
        hourly["day_name"] + " " + hourly["hour_of_day"].astype(str) + "h"
    )

    # Align columns and concatenate
    shared_cols = [
        "granularity", "period", "hour_of_day", "day_of_week", "day_name",
        "total_transactions", "anomaly_transactions", "anomaly_rate",
        "avg_amount", "total_amount",
    ]
    h_export = hourly[[c for c in shared_cols if c in hourly.columns]]
    m_export = monthly[[c for c in shared_cols if c in monthly.columns]]
    result = pd.concat([h_export, m_export], ignore_index=True)

    # Also append raw monthly for time series chart
    monthly_ts = df.groupby("year_month").agg(
        total_transactions=("transaction_id", "count"),
        flagged_count=("is_any_anomaly", "sum"),
        total_amount=("amount", "sum"),
    ).reset_index()
    monthly_ts["anomaly_rate"] = (monthly_ts["flagged_count"] / monthly_ts["total_transactions"]).round(4)
    monthly_ts["granularity"] = "monthly_ts"
    monthly_ts["period"] = monthly_ts["year_month"]
    monthly_ts_export = monthly_ts[["granularity", "period", "total_transactions", "flagged_count", "anomaly_rate", "total_amount"]]

    result = pd.concat([result, monthly_ts_export], ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"[EXPORT] {output_path.name}: {len(result)} rows")


# ─── Orchestrator ─────────────────────────────────────────────────────────────

def run_all_exports(
    txns_df: pd.DataFrame,
    users_df: pd.DataFrame,
    user_risk_df: pd.DataFrame,
    exports_dir: Path = EXPORTS_DIR,
) -> None:
    """Export all 4 Power BI CSV files."""
    print("\n[EXPORT] Generating Power BI exports...")
    export_executive_overview(
        txns_df, user_risk_df,
        exports_dir / "pbi_executive_overview.csv"
    )
    export_anomaly_detection(
        txns_df,
        exports_dir / "pbi_anomaly_detection.csv"
    )
    export_user_risk(
        user_risk_df,
        exports_dir / "pbi_user_risk.csv"
    )
    export_temporal_trends(
        txns_df,
        exports_dir / "pbi_temporal_trends.csv"
    )
    print(f"[EXPORT] All exports saved to: {exports_dir}")
