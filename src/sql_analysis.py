"""
sql_analysis.py — Executes the 4 fraud detection SQL queries.

Handles both PostgreSQL and SQLite dialects automatically.
SQLite lacks INTERVAL syntax and window RANGE with intervals,
so alternative queries are provided for the fallback backend.
"""

from __future__ import annotations

import pandas as pd

from src.config import SQL_DIR
from src.database import DatabaseManager

# ─── PostgreSQL Queries ────────────────────────────────────────────────────────
# (Read from .sql files for full auditability)

def _run_sql_file(db: DatabaseManager, filename: str) -> pd.DataFrame:
    sql = (SQL_DIR / filename).read_text(encoding="utf-8")
    return db.execute_query(sql)


# ─── SQLite Fallback Queries ───────────────────────────────────────────────────
# SQLite doesn't support EXTRACT(EPOCH FROM interval) or window RANGE INTERVAL.

SQLITE_DUPLICATES = """
SELECT
    t1.transaction_id  AS txn_id_original,
    t2.transaction_id  AS txn_id_duplicate,
    t1.user_id,
    t1.amount,
    t1.payment_method,
    t1.city,
    t1.transaction_date AS date_original,
    t2.transaction_date AS date_duplicate,
    CAST((julianday(t2.transaction_date) - julianday(t1.transaction_date))
         * 86400 AS INTEGER) AS seconds_apart,
    t1.status AS status_original,
    t2.status AS status_duplicate
FROM transactions t1
JOIN transactions t2
    ON  t1.user_id        = t2.user_id
    AND t1.amount         = t2.amount
    AND t1.payment_method = t2.payment_method
    AND t1.transaction_id < t2.transaction_id
    AND ABS(CAST((julianday(t2.transaction_date) - julianday(t1.transaction_date))
                 * 86400 AS INTEGER)) <= 30
ORDER BY t1.user_id, date_original
"""

SQLITE_VELOCITY = """
SELECT
    t1.transaction_id,
    t1.user_id,
    t1.transaction_date,
    t1.amount,
    t1.city,
    t1.payment_method,
    t1.status,
    COUNT(t2.transaction_id) AS txns_in_60s_window
FROM transactions t1
JOIN transactions t2
    ON  t1.user_id = t2.user_id
    AND t2.transaction_date >= datetime(t1.transaction_date, '-60 seconds')
    AND t2.transaction_date <= t1.transaction_date
GROUP BY t1.transaction_id, t1.user_id, t1.transaction_date,
         t1.amount, t1.city, t1.payment_method, t1.status
HAVING COUNT(t2.transaction_id) > 5
ORDER BY t1.user_id, t1.transaction_date
"""

SQLITE_LOCATION = """
SELECT
    t1.transaction_id  AS txn_id_1,
    t2.transaction_id  AS txn_id_2,
    t1.user_id,
    t1.city            AS city_1,
    t2.city            AS city_2,
    t1.amount          AS amount_1,
    t2.amount          AS amount_2,
    t1.transaction_date AS date_1,
    t2.transaction_date AS date_2,
    CAST((julianday(t2.transaction_date) - julianday(t1.transaction_date))
         * 1440 AS REAL) AS minutes_apart,
    t1.status AS status_1,
    t2.status AS status_2
FROM transactions t1
JOIN transactions t2
    ON  t1.user_id        = t2.user_id
    AND t1.city          <> t2.city
    AND t1.transaction_id < t2.transaction_id
    AND t2.transaction_date > t1.transaction_date
    AND t2.transaction_date <= datetime(t1.transaction_date, '+60 minutes')
ORDER BY t1.user_id, t1.transaction_date
"""

SQLITE_AMOUNT = """
WITH user_stats AS (
    SELECT
        user_id,
        AVG(amount)    AS avg_amount,
        COUNT(*)       AS txn_count
    FROM transactions
    GROUP BY user_id
    HAVING COUNT(*) >= 5
)
SELECT
    t.transaction_id,
    t.user_id,
    t.transaction_date,
    t.amount,
    t.city,
    t.payment_method,
    t.status,
    ROUND(u.avg_amount, 2)           AS user_avg_amount,
    ROUND(t.amount / u.avg_amount, 2) AS ratio_to_avg,
    u.txn_count                      AS user_txn_count
FROM transactions t
JOIN user_stats u ON t.user_id = u.user_id
WHERE t.amount > 3 * u.avg_amount
ORDER BY ratio_to_avg DESC
"""


# ─── Public API ────────────────────────────────────────────────────────────────

def run_duplicate_analysis(db: DatabaseManager) -> pd.DataFrame:
    """Detects duplicate payments within 30-second windows."""
    if db.dialect == "postgresql":
        return _run_sql_file(db, "03_query_duplicates.sql")
    return db.execute_query(SQLITE_DUPLICATES)


def run_velocity_analysis(db: DatabaseManager) -> pd.DataFrame:
    """Detects users with >5 transactions in any 60-second window."""
    if db.dialect == "postgresql":
        return _run_sql_file(db, "04_query_velocity.sql")
    return db.execute_query(SQLITE_VELOCITY)


def run_location_analysis(db: DatabaseManager) -> pd.DataFrame:
    """Detects users appearing in 2+ cities within 60 minutes."""
    if db.dialect == "postgresql":
        return _run_sql_file(db, "05_query_location_anomaly.sql")
    return db.execute_query(SQLITE_LOCATION)


def run_amount_analysis(db: DatabaseManager) -> pd.DataFrame:
    """Detects transactions with amount >3x the user's average."""
    if db.dialect == "postgresql":
        return _run_sql_file(db, "06_query_amount_anomaly.sql")
    return db.execute_query(SQLITE_AMOUNT)


def run_all_sql_analyses(db: DatabaseManager) -> dict[str, pd.DataFrame]:
    """
    Runs all 4 fraud detection SQL queries.
    Returns a dict keyed by analysis type.
    """
    print("[SQL] Running duplicate payment analysis...")
    duplicates = run_duplicate_analysis(db)
    print(f"      >> {len(duplicates):,} duplicate pairs found")

    print("[SQL] Running velocity analysis...")
    velocity = run_velocity_analysis(db)
    print(f"      >> {len(velocity):,} high-velocity transactions flagged")

    print("[SQL] Running location anomaly analysis...")
    location = run_location_analysis(db)
    print(f"      >> {len(location):,} location anomaly pairs found")

    print("[SQL] Running amount anomaly analysis...")
    amount = run_amount_analysis(db)
    print(f"      >> {len(amount):,} amount anomaly transactions found")

    return {
        "duplicates": duplicates,
        "velocity": velocity,
        "location": location,
        "amount": amount,
    }
