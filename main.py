"""
main.py — Fraud Detection Pipeline Orchestrator

Runs the complete end-to-end pipeline:
  1. Database initialization
  2. Synthetic data generation (50k transactions)
  3. Data load to PostgreSQL
  4. SQL fraud analysis (4 rules)
  5. Statistical analysis (Z-score, IQR, risk score)
  6. ML anomaly detection (Isolation Forest + LOF)
  7. Power BI CSV exports
  8. KPI summary printout

Usage:
  python main.py

Prerequisites:
  - pip install -r requirements.txt
  - PostgreSQL running with credentials in .env
    (or set USE_SQLITE_FALLBACK=true in .env for SQLite)
"""

import sys
import time
import io
from pathlib import Path

# Force UTF-8 output on Windows to support Unicode symbols
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import pandas as pd

# Add project root to path so 'src' package resolves correctly
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import DATA_RAW_DIR, EXPORTS_DIR, REPORTS_DIR
from src.database import get_db_manager
from src.generate_data import generate_dataset
from src.load_data import run_load_pipeline
from src.sql_analysis import run_all_sql_analyses
from src.statistical_analysis import (
    compute_zscore_flags,
    compute_iqr_outliers,
    compute_rule_flags,
    compute_risk_score,
    compute_user_risk_profile,
    plot_amount_distribution,
)
from src.ml_models import run_ml_analysis, evaluate_ml_models
from src.export_powerbi import run_all_exports


def print_banner(text: str) -> None:
    width = 60
    print("\n" + "=" * width)
    print(f"  {text}")
    print("=" * width)


def print_kpi_summary(txns_df: pd.DataFrame, user_risk_df: pd.DataFrame, ml_metrics: dict) -> None:
    """Prints the final KPI summary to the console."""
    total = len(txns_df)
    flagged = int((
        txns_df["rule_duplicate"] | txns_df["rule_velocity"]
        | txns_df["rule_amount"] | txns_df["rule_location"]
        | (txns_df["status"] == "flagged")
    ).sum())
    pct_suspicious = flagged / total * 100
    amount_at_risk = txns_df.loc[txns_df["risk_label"] != "Low", "amount"].sum()
    high_risk_users = int((user_risk_df["final_risk_label"] == "High").sum())
    anomaly_days = pd.to_datetime(txns_df["transaction_date"]).dt.date.nunique()
    anomaly_per_day = flagged / max(anomaly_days, 1)

    print_banner("FRAUD DETECTION — KPI SUMMARY")
    print(f"  Total Transactions:        {total:>10,}")
    print(f"  Suspicious Transactions:   {flagged:>10,}  ({pct_suspicious:.2f}%)")
    print(f"  Amount at Risk:          $ {amount_at_risk:>10,.2f}")
    print(f"  High-Risk Users:           {high_risk_users:>10,}")
    print(f"  Anomalies / Day (avg):     {anomaly_per_day:>10.1f}")
    print()
    print("  ML Model Performance (ground truth: status='flagged'):")
    print(f"  Isolation Forest → P: {ml_metrics['isolation_forest_precision']:.3f} | "
          f"R: {ml_metrics['isolation_forest_recall']:.3f} | "
          f"F1: {ml_metrics['isolation_forest_f1']:.3f} | "
          f"FPR: {ml_metrics['isolation_forest_false_positive_rate']:.3f}")
    print(f"  LOF              → P: {ml_metrics['lof_precision']:.3f} | "
          f"R: {ml_metrics['lof_recall']:.3f} | "
          f"F1: {ml_metrics['lof_f1']:.3f} | "
          f"FPR: {ml_metrics['lof_false_positive_rate']:.3f}")
    print(f"  Ensemble         → P: {ml_metrics['ensemble_precision']:.3f} | "
          f"R: {ml_metrics['ensemble_recall']:.3f} | "
          f"F1: {ml_metrics['ensemble_f1']:.3f} | "
          f"FPR: {ml_metrics['ensemble_false_positive_rate']:.3f}")
    print()
    print(f"  Power BI exports: {EXPORTS_DIR}")
    print(f"  Charts:           {REPORTS_DIR}")
    print("=" * 60)


def main() -> None:
    start_time = time.time()

    # ── Step 1: Database ───────────────────────────────────────────────────────
    print_banner("STEP 1 — Database Connection")
    db = get_db_manager()
    if not db.test_connection():
        print(
            "\n[ERROR] Cannot connect to the database.\n"
            "Options:\n"
            "  1. Start PostgreSQL and update credentials in .env\n"
            "  2. Set USE_SQLITE_FALLBACK=true in .env to use SQLite\n"
        )
        sys.exit(1)
    print(f"[DB]  Connected ({db.dialect})")

    # ── Step 2: Generate Data ──────────────────────────────────────────────────
    print_banner("STEP 2 — Data Generation")
    users_csv = DATA_RAW_DIR / "users.csv"
    txns_csv = DATA_RAW_DIR / "transactions.csv"

    if users_csv.exists() and txns_csv.exists():
        print("[DATA] Raw data already exists — loading from CSV...")
        users_df = pd.read_csv(users_csv)
        txns_df = pd.read_csv(txns_csv, parse_dates=["transaction_date"])
        print(f"[DATA] Loaded: {len(users_df):,} users | {len(txns_df):,} transactions")
    else:
        users_df, txns_df = generate_dataset()

    # ── Step 3: Load to DB ─────────────────────────────────────────────────────
    print_banner("STEP 3 — Load to Database")
    run_load_pipeline(db)

    # ── Step 4: SQL Analysis ───────────────────────────────────────────────────
    print_banner("STEP 4 — SQL Fraud Analysis")
    sql_results = run_all_sql_analyses(db)

    # ── Step 5: Statistical Analysis ──────────────────────────────────────────
    print_banner("STEP 5 — Statistical Analysis")
    txns_df = compute_zscore_flags(txns_df)
    txns_df = compute_iqr_outliers(txns_df)
    txns_df = compute_rule_flags(txns_df, sql_results)
    txns_df = compute_risk_score(txns_df)
    plot_amount_distribution(txns_df, REPORTS_DIR)

    # ── Step 6: ML Models ──────────────────────────────────────────────────────
    print_banner("STEP 6 — ML Anomaly Detection")
    txns_df = run_ml_analysis(txns_df)
    ml_metrics = evaluate_ml_models(txns_df)

    # ── Step 7: User Risk Profile ──────────────────────────────────────────────
    print_banner("STEP 7 — User Risk Profile")
    user_risk_df = compute_user_risk_profile(txns_df, users_df)

    # ── Step 8: Power BI Exports ───────────────────────────────────────────────
    print_banner("STEP 8 — Power BI Exports")
    run_all_exports(txns_df, users_df, user_risk_df, EXPORTS_DIR)

    # ── Final KPI Summary ──────────────────────────────────────────────────────
    print_kpi_summary(txns_df, user_risk_df, ml_metrics)

    elapsed = time.time() - start_time
    print(f"\n  Pipeline completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
