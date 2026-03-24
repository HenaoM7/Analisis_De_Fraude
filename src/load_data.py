"""
load_data.py — Database schema setup and data loading pipeline.
"""

from __future__ import annotations

import pandas as pd

from src.config import DATA_RAW_DIR, SQL_DIR
from src.database import DatabaseManager


def setup_schema(db: DatabaseManager) -> None:
    """Create tables and indexes by executing SQL scripts."""
    print("[LOAD] Setting up schema...")
    db.execute_script(SQL_DIR / "01_create_tables.sql")
    db.execute_script(SQL_DIR / "02_indexes.sql")
    print("[LOAD] Schema ready.")


def load_from_csv(db: DatabaseManager) -> None:
    """Load users and transactions from raw CSVs into the database."""
    users_path = DATA_RAW_DIR / "users.csv"
    txns_path = DATA_RAW_DIR / "transactions.csv"

    if not users_path.exists() or not txns_path.exists():
        raise FileNotFoundError(
            "Raw data files not found. Run generate_data.generate_dataset() first."
        )

    print("[LOAD] Loading users...")
    users_df = pd.read_csv(users_path)
    db.bulk_insert(users_df, "users")
    print(f"[LOAD] Inserted {len(users_df):,} users.")

    print("[LOAD] Loading transactions...")
    txns_df = pd.read_csv(txns_path, parse_dates=["transaction_date"])
    db.bulk_insert(txns_df, "transactions")
    print(f"[LOAD] Inserted {len(txns_df):,} transactions.")


def verify_load(db: DatabaseManager) -> dict:
    """
    Verify the loaded data and return a summary dict.
    """
    users_count = db.row_count("users")
    txns_count = db.row_count("transactions")

    flagged = db.execute_query(
        "SELECT COUNT(*) AS cnt FROM transactions WHERE status = 'flagged'"
    )["cnt"].iloc[0]

    date_range = db.execute_query(
        "SELECT MIN(transaction_date) AS min_d, MAX(transaction_date) AS max_d "
        "FROM transactions"
    )

    summary = {
        "users_count": users_count,
        "transactions_count": txns_count,
        "flagged_count": int(flagged),
        "date_min": str(date_range["min_d"].iloc[0]),
        "date_max": str(date_range["max_d"].iloc[0]),
    }

    print("\n[VERIFY] Load summary:")
    for k, v in summary.items():
        print(f"         {k}: {v}")
    return summary


def is_already_loaded(db: DatabaseManager) -> bool:
    """Returns True if both tables exist and have data."""
    if not db.table_exists("users") or not db.table_exists("transactions"):
        return False
    return db.row_count("users") > 0 and db.row_count("transactions") > 0


def run_load_pipeline(db: DatabaseManager) -> None:
    """Full orchestration: setup schema → load data → verify."""
    setup_schema(db)
    if is_already_loaded(db):
        print("[LOAD] Data already loaded — skipping insert.")
    else:
        load_from_csv(db)
    verify_load(db)
