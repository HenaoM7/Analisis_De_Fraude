"""
config.py — Single source of truth for all constants, paths, and thresholds.
All other modules import from here.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
EXPORTS_DIR = BASE_DIR / "exports"
REPORTS_DIR = BASE_DIR / "reports"
SQL_DIR = BASE_DIR / "sql"
SQLITE_PATH = BASE_DIR / "data" / "fraud_detection.db"

# Create directories if they don't exist
for _dir in [DATA_RAW_DIR, DATA_PROCESSED_DIR, EXPORTS_DIR, REPORTS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ─── Environment ──────────────────────────────────────────────────────────────
load_dotenv(BASE_DIR / ".env")

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "fraud_detection")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
USE_SQLITE_FALLBACK = os.getenv("USE_SQLITE_FALLBACK", "false").lower() == "true"

# ─── Simulation Parameters ────────────────────────────────────────────────────
N_TRANSACTIONS = 50_000
N_USERS = 2_000
RANDOM_SEED = 42

SUSPICIOUS_USER_RATIO = 0.08        # 8% of users have suspicious behavior → ~160
DUPLICATE_PAYMENT_RATIO = 0.02      # 2% of normal txns duplicated
N_VELOCITY_USERS = 60               # users with velocity fraud
N_LOCATION_USERS = 60               # users with location anomalies
N_AMOUNT_USERS = 40                 # users with amount anomalies

# Cities per country (for realistic data generation)
COUNTRY_CITIES = {
    "Colombia":   ["Bogota", "Medellin", "Cali", "Barranquilla", "Cartagena", "Bucaramanga"],
    "Mexico":     ["CDMX", "Guadalajara", "Monterrey", "Cancun", "Puebla", "Tijuana"],
    "Brasil":     ["Sao Paulo", "Rio de Janeiro", "Brasilia", "Salvador", "Fortaleza", "Curitiba"],
    "Argentina":  ["Buenos Aires", "Cordoba", "Rosario", "Mendoza", "Tucuman", "Mar del Plata"],
    "Chile":      ["Santiago", "Valparaiso", "Concepcion", "La Serena", "Antofagasta", "Temuco"],
    "Peru":       ["Lima", "Arequipa", "Trujillo", "Cusco", "Chiclayo", "Piura"],
}

COUNTRIES = list(COUNTRY_CITIES.keys())
COUNTRY_WEIGHTS = [0.25, 0.25, 0.20, 0.15, 0.10, 0.05]  # Colombia & Mexico most common

PAYMENT_METHODS = ["credit_card", "debit_card", "transfer", "cash"]
PAYMENT_WEIGHTS = [0.40, 0.30, 0.20, 0.10]

STATUSES = ["approved", "declined", "pending"]
STATUS_WEIGHTS = [0.85, 0.10, 0.05]

RISK_PROFILES = ["Low", "Medium", "High"]
RISK_PROFILE_WEIGHTS = [0.70, 0.20, 0.10]

# ─── Detection Thresholds ─────────────────────────────────────────────────────
ZSCORE_THRESHOLD = 3.0
IQR_MULTIPLIER = 1.5
VELOCITY_WINDOW_SECONDS = 60
VELOCITY_MAX_PAYMENTS = 5
LOCATION_WINDOW_MINUTES = 60
AMOUNT_ANOMALY_RATIO = 3.0          # 3x user average

# ─── Risk Scoring ─────────────────────────────────────────────────────────────
WEIGHT_DUPLICATE = 30
WEIGHT_VELOCITY = 25
WEIGHT_AMOUNT = 25
WEIGHT_LOCATION = 20

RISK_LOW_MAX = 25       # 0-25: Low   (no rule, or only location)
RISK_MEDIUM_MAX = 44   # 26-44: Medium (one major rule)
# 45-100 → High (two or more rules, or duplicate + any other)

# ─── ML Models ────────────────────────────────────────────────────────────────
ML_CONTAMINATION = 0.05             # Expected fraction of anomalies
ML_IF_N_ESTIMATORS = 100
ML_LOF_N_NEIGHBORS = 20
