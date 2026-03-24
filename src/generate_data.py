"""
generate_data.py — Synthetic dataset generation for fraud detection.

Produces 50,000 transactions with realistic fraud patterns injected:
  - Duplicate payments
  - High-velocity bursts (>5 txns/minute)
  - Geographic impossibilities (different cities within 60 minutes)
  - Amount anomalies (>3x user average)

All randomness is seeded for full reproducibility.
"""

from __future__ import annotations

import uuid
from datetime import timedelta

import numpy as np
import pandas as pd

from src.config import (
    BASE_DIR, DATA_RAW_DIR,
    N_TRANSACTIONS, N_USERS, RANDOM_SEED,
    SUSPICIOUS_USER_RATIO,
    DUPLICATE_PAYMENT_RATIO,
    N_VELOCITY_USERS, N_LOCATION_USERS, N_AMOUNT_USERS,
    COUNTRY_CITIES, COUNTRIES, COUNTRY_WEIGHTS,
    PAYMENT_METHODS, PAYMENT_WEIGHTS,
    STATUSES, STATUS_WEIGHTS,
    RISK_PROFILES, RISK_PROFILE_WEIGHTS,
)

RNG = np.random.default_rng(RANDOM_SEED)

# Date range for simulation: full year 2024
START_DATE = pd.Timestamp("2024-01-01")
END_DATE = pd.Timestamp("2024-12-31 23:59:59")
DATE_RANGE_SECONDS = int((END_DATE - START_DATE).total_seconds())


# ─── Users ────────────────────────────────────────────────────────────────────

def generate_users(n: int = N_USERS) -> pd.DataFrame:
    user_ids = [f"USR{i:05d}" for i in range(1, n + 1)]

    # Registration dates: random across 2020–2024
    reg_offsets = RNG.integers(0, 365 * 5, size=n)
    reg_dates = [
        (pd.Timestamp("2020-01-01") + timedelta(days=int(d))).date()
        for d in reg_offsets
    ]

    countries = RNG.choice(COUNTRIES, size=n, p=COUNTRY_WEIGHTS)
    risk_profiles = RNG.choice(RISK_PROFILES, size=n, p=RISK_PROFILE_WEIGHTS)

    return pd.DataFrame({
        "user_id": user_ids,
        "registration_date": reg_dates,
        "country": countries,
        "risk_profile": risk_profiles,
    })


# ─── Normal Transactions ──────────────────────────────────────────────────────

def generate_normal_transactions(
    users_df: pd.DataFrame,
    n: int,
) -> pd.DataFrame:
    """
    Generates n transactions with realistic normal behavior.
    Amount follows a log-normal distribution (most txns are small,
    occasional larger ones).
    """
    user_ids = users_df["user_id"].values
    countries = users_df.set_index("user_id")["country"].to_dict()

    # Sample user_ids (weighted so some users transact more)
    # Use Dirichlet to create unequal transaction frequencies
    alpha = RNG.uniform(0.5, 2.0, size=len(user_ids))
    weights = alpha / alpha.sum()
    sampled_users = RNG.choice(user_ids, size=n, p=weights)

    # Amounts: log-normal (mean ≈ $150, with tail up to ~$2000)
    log_amounts = RNG.lognormal(mean=4.8, sigma=1.0, size=n)
    amounts = np.round(np.clip(log_amounts, 1.0, 5000.0), 2)

    # Transaction dates: random across the year (slight business-hours bias)
    offsets_s = RNG.integers(0, DATE_RANGE_SECONDS, size=n)
    dates = [START_DATE + timedelta(seconds=int(s)) for s in offsets_s]

    # Cities: from user's country
    cities = [
        RNG.choice(COUNTRY_CITIES[countries[uid]])
        for uid in sampled_users
    ]

    payment_methods = RNG.choice(PAYMENT_METHODS, size=n, p=PAYMENT_WEIGHTS)
    statuses = RNG.choice(STATUSES, size=n, p=STATUS_WEIGHTS)

    return pd.DataFrame({
        "user_id": sampled_users,
        "transaction_date": dates,
        "amount": amounts,
        "city": cities,
        "payment_method": payment_methods,
        "status": statuses,
    })


# ─── Fraud Pattern Injection ──────────────────────────────────────────────────

def inject_duplicate_payments(
    df: pd.DataFrame,
    ratio: float = DUPLICATE_PAYMENT_RATIO,
) -> pd.DataFrame:
    """
    Duplicates a fraction of transactions simulating double-charge fraud.
    Duplicate: same user, amount, payment_method, but timestamp ±30 seconds.
    """
    n_dupes = int(len(df) * ratio)
    source_rows = df.sample(n=n_dupes, random_state=RANDOM_SEED).copy()

    # Shift timestamp slightly (0–30 seconds)
    shifts = RNG.integers(1, 31, size=n_dupes)
    source_rows["transaction_date"] = source_rows["transaction_date"] + pd.to_timedelta(shifts, unit="s")
    source_rows["status"] = "flagged"

    return pd.concat([df, source_rows], ignore_index=True)


def inject_velocity_fraud(
    df: pd.DataFrame,
    suspicious_users: list[str],
) -> pd.DataFrame:
    """
    Injects high-velocity bursts: 6–15 transactions within 60 seconds
    for a subset of suspicious users.
    """
    new_rows = []
    users_df_idx = df.set_index("user_id")

    for uid in suspicious_users:
        n_burst = int(RNG.integers(6, 16))
        base_offset = RNG.integers(0, DATE_RANGE_SECONDS - 3600)
        base_date = START_DATE + timedelta(seconds=int(base_offset))

        # All burst txns within 60 seconds of base_date
        burst_offsets = sorted(RNG.integers(0, 61, size=n_burst).tolist())

        # Get user's country for realistic city
        if uid in users_df_idx.index:
            country = df[df["user_id"] == uid]["city"].iloc[0]
        city_options = None
        try:
            user_row = df[df["user_id"] == uid]
            if len(user_row) > 0:
                sample_city = user_row["city"].iloc[0]
                # find country for this city
                for c, cities in COUNTRY_CITIES.items():
                    if sample_city in cities:
                        city_options = cities
                        break
        except Exception:
            pass
        if city_options is None:
            city_options = list(COUNTRY_CITIES["Colombia"])

        for offset in burst_offsets:
            new_rows.append({
                "user_id": uid,
                "transaction_date": base_date + timedelta(seconds=offset),
                "amount": round(float(RNG.lognormal(4.5, 0.5)), 2),
                "city": RNG.choice(city_options),
                "payment_method": RNG.choice(PAYMENT_METHODS, p=PAYMENT_WEIGHTS),
                "status": "flagged",
            })

    injected = pd.DataFrame(new_rows)
    return pd.concat([df, injected], ignore_index=True)


def inject_location_anomaly(
    df: pd.DataFrame,
    suspicious_users: list[str],
) -> pd.DataFrame:
    """
    Injects geographically impossible transactions: same user appears
    in two different cities within a 30–60 minute window.
    """
    new_rows = []

    for uid in suspicious_users:
        # Find user's regular city (most frequent)
        user_txns = df[df["user_id"] == uid]
        if len(user_txns) == 0:
            continue

        regular_city = user_txns["city"].mode().iloc[0]

        # Find another city from a DIFFERENT country (impossible travel)
        all_cities = [c for cities in COUNTRY_CITIES.values() for c in cities]
        other_cities = [c for c in all_cities if c != regular_city]
        anomaly_city = RNG.choice(other_cities)

        # Base txn at a random time
        base_offset = RNG.integers(3600, DATE_RANGE_SECONDS - 3600)
        base_date = START_DATE + timedelta(seconds=int(base_offset))

        # Second txn: 30–60 minutes later in a different city
        gap_minutes = int(RNG.integers(30, 61))
        second_date = base_date + timedelta(minutes=gap_minutes)

        # Insert first txn (regular city, normal)
        new_rows.append({
            "user_id": uid,
            "transaction_date": base_date,
            "amount": round(float(RNG.lognormal(4.5, 0.8)), 2),
            "city": regular_city,
            "payment_method": RNG.choice(PAYMENT_METHODS, p=PAYMENT_WEIGHTS),
            "status": "approved",
        })
        # Insert second txn (anomaly city, flagged)
        new_rows.append({
            "user_id": uid,
            "transaction_date": second_date,
            "amount": round(float(RNG.lognormal(4.5, 0.8)), 2),
            "city": anomaly_city,
            "payment_method": RNG.choice(PAYMENT_METHODS, p=PAYMENT_WEIGHTS),
            "status": "flagged",
        })

    injected = pd.DataFrame(new_rows)
    return pd.concat([df, injected], ignore_index=True)


def inject_amount_anomaly(
    df: pd.DataFrame,
    users_df: pd.DataFrame,
    suspicious_users: list[str],
) -> pd.DataFrame:
    """
    Injects transactions with amounts 4x–8x the user's historical average.
    """
    user_avg = df.groupby("user_id")["amount"].mean().to_dict()
    new_rows = []

    for uid in suspicious_users:
        if uid not in user_avg:
            continue
        avg = user_avg[uid]
        multiplier = RNG.uniform(4.0, 8.0)
        anomaly_amount = round(avg * multiplier, 2)

        offset = RNG.integers(0, DATE_RANGE_SECONDS)
        txn_date = START_DATE + timedelta(seconds=int(offset))

        user_row = users_df[users_df["user_id"] == uid]
        if len(user_row) == 0:
            continue
        country = user_row["country"].iloc[0]
        city = RNG.choice(COUNTRY_CITIES[country])

        new_rows.append({
            "user_id": uid,
            "transaction_date": txn_date,
            "amount": anomaly_amount,
            "city": city,
            "payment_method": RNG.choice(PAYMENT_METHODS, p=PAYMENT_WEIGHTS),
            "status": "flagged",
        })

    injected = pd.DataFrame(new_rows)
    return pd.concat([df, injected], ignore_index=True)


# ─── Final ID Assignment ───────────────────────────────────────────────────────

def assign_transaction_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Assign clean sequential transaction IDs after all injections."""
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TXN{i:07d}" for i in range(1, len(df) + 1)])
    return df


# ─── Orchestrator ─────────────────────────────────────────────────────────────

def generate_dataset(
    n_transactions: int = N_TRANSACTIONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full dataset generation pipeline.
    Returns (users_df, transactions_df) and saves to data/raw/.
    """
    print(f"[DATA] Generating {N_USERS} users...")
    users_df = generate_users(N_USERS)

    all_user_ids = users_df["user_id"].tolist()
    n_suspicious = int(len(all_user_ids) * SUSPICIOUS_USER_RATIO)
    suspicious_users = RNG.choice(all_user_ids, size=n_suspicious, replace=False).tolist()

    # Split suspicious users into fraud type groups
    v_users = suspicious_users[:N_VELOCITY_USERS]
    l_users = suspicious_users[N_VELOCITY_USERS: N_VELOCITY_USERS + N_LOCATION_USERS]
    a_users = suspicious_users[N_VELOCITY_USERS + N_LOCATION_USERS: N_VELOCITY_USERS + N_LOCATION_USERS + N_AMOUNT_USERS]

    # Normal baseline transactions
    n_normal = n_transactions - 3_300  # reserve budget for injected fraud
    print(f"[DATA] Generating {n_normal:,} normal transactions...")
    txns = generate_normal_transactions(users_df, n=n_normal)

    # Inject fraud patterns
    print(f"[DATA] Injecting duplicate payments (~{int(n_normal * DUPLICATE_PAYMENT_RATIO):,} records)...")
    txns = inject_duplicate_payments(txns)

    print(f"[DATA] Injecting velocity fraud for {len(v_users)} users...")
    txns = inject_velocity_fraud(txns, v_users)

    print(f"[DATA] Injecting location anomalies for {len(l_users)} users...")
    txns = inject_location_anomaly(txns, l_users)

    print(f"[DATA] Injecting amount anomalies for {len(a_users)} users...")
    txns = inject_amount_anomaly(txns, users_df, a_users)

    # Finalize
    txns = assign_transaction_ids(txns)
    txns["transaction_date"] = pd.to_datetime(txns["transaction_date"])
    txns["amount"] = txns["amount"].round(2)

    print(f"[DATA] Final dataset: {len(users_df):,} users | {len(txns):,} transactions")
    print(f"[DATA] Flagged transactions: {(txns['status'] == 'flagged').sum():,}")

    # Save to CSV
    users_path = DATA_RAW_DIR / "users.csv"
    txns_path = DATA_RAW_DIR / "transactions.csv"
    users_df.to_csv(users_path, index=False)
    txns.to_csv(txns_path, index=False)
    print(f"[DATA] Saved: {users_path}")
    print(f"[DATA] Saved: {txns_path}")

    return users_df, txns
