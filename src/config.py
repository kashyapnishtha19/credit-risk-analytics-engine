"""Centralized configuration for the Credit Risk & Loan Default Analytics Engine."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = PROCESSED_DIR / "credit_risk_warehouse.db"

SQL_DIR = BASE_DIR / "sql"
SCHEMA_SQL = SQL_DIR / "schema.sql"
RISK_SQL = SQL_DIR / "risk_queries.sql"

REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EXEC_SUMMARY_PATH = REPORTS_DIR / "executive_summary.md"
DASHBOARD_HTML_PATH = REPORTS_DIR / "dashboard.html"

# Simulation scale (large realistic retail lending portfolio)
RANDOM_SEED = 108
N_LOANS = 15000
COST_OF_FUNDS = 0.075       # 7.5% annual bank funding cost
SERVICING_COST_RATE = 0.012 # 1.2% annual servicing/ops cost
RECOVERY_RATE_SECURED = 0.62
RECOVERY_RATE_UNSECURED = 0.24

# Executive palette (Banking Slate / Emerald / Amber / Crimson)
PALETTE = {
    "primary": "#0F2942",
    "secondary": "#1D6FA5",
    "accent": "#E69F00",
    "success": "#00897B",
    "danger": "#C62828",
    "purple": "#5E35B1",
    "muted": "#64748B",
    "grid": "#E2E8F0",
}


def ensure_directories() -> None:
    """Create required project directories if missing."""
    for d in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
