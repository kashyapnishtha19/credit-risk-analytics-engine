"""ETL Pipeline: Audit, clean, cap outliers, standardize & load SQLite banking warehouse."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, RAW_DIR, SCHEMA_SQL, ensure_directories


def run_etl() -> dict[str, Any]:
    ensure_directories()
    audit: dict[str, Any] = {}

    borrowers = pd.read_csv(RAW_DIR / "borrowers.csv")
    bureau = pd.read_csv(RAW_DIR / "credit_bureau.csv")
    loans = pd.read_csv(RAW_DIR / "loans.csv")
    repay = pd.read_csv(RAW_DIR / "repayment_history.csv")

    # 1. Deduplicate loans
    raw_loans = len(loans)
    loans = loans.drop_duplicates(subset=["loan_id"], keep="first").copy()
    audit["duplicate_loans_removed"] = raw_loans - len(loans)

    # 2. Clean borrowers (null income imputation by employment_type median + text normalization)
    audit["null_income_imputed"] = int(borrowers["annual_income"].isna().sum())
    emp_norm = borrowers["employment_type"].astype(str).str.strip().str.title()
    emp_norm = emp_norm.replace({"Gig / Contract": "Gig / Contract", "Self-Employed": "Self-Employed"})
    borrowers["employment_type"] = emp_norm
    raw_region = borrowers["region"].astype(str)
    borrowers["region"] = raw_region.str.strip().str.title()
    audit["region_casing_standardized"] = int((raw_region != borrowers["region"]).sum())

    emp_medians = borrowers.groupby("employment_type")["annual_income"].transform("median")
    borrowers["annual_income"] = borrowers["annual_income"].fillna(emp_medians).clip(lower=100000)

    # 3. Clean bureau (impute utilization, cap impossible credit scores >900 & util >1.0)
    audit["null_utilization_imputed"] = int(bureau["credit_utilization"].isna().sum())
    audit["invalid_scores_capped"] = int((bureau["credit_score"] > 900).sum() + (bureau["credit_score"] < 300).sum())
    bureau["credit_score"] = bureau["credit_score"].clip(300, 900).astype(int)
    med_util = float(bureau["credit_utilization"].median())
    bureau["credit_utilization"] = bureau["credit_utilization"].fillna(med_util).clip(0.0, 1.0).round(4)

    # 4. Recompute clean DTI & LTI consistently after income imputation
    inc_map = borrowers.set_index("borrower_id")["annual_income"]
    debt_map = bureau.set_index("borrower_id")["existing_monthly_debt"]
    b_inc = loans["borrower_id"].map(inc_map).to_numpy()
    b_debt = loans["borrower_id"].map(debt_map).to_numpy()
    loans["dti_ratio"] = np.round((b_debt + loans["monthly_emi"].to_numpy()) / (b_inc / 12.0), 4)
    loans["lti_ratio"] = np.round(loans["loan_amount"].to_numpy() / b_inc, 4)

    # 5. Rebuild SQLite warehouse with strict foreign-key & CHECK integrity
    if DB_PATH.exists():
        DB_PATH.unlink()

    schema_sql = SCHEMA_SQL.read_text(encoding="utf-8")
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(schema_sql)
        conn.execute("PRAGMA foreign_keys = ON;")

        borrowers.to_sql("borrowers", conn, if_exists="append", index=False)
        bureau.to_sql("credit_bureau", conn, if_exists="append", index=False)
        loans.to_sql("loans", conn, if_exists="append", index=False)
        repay.to_sql("repayment_history", conn, if_exists="append", index=False)
        conn.commit()

        fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_violations:
            raise ValueError(f"Foreign key check failed: {fk_violations[:5]}")

        integrity = {
            "fk_violations": 0,
            "rows_borrowers": int(conn.execute("SELECT COUNT(*) FROM borrowers").fetchone()[0]),
            "rows_credit_bureau": int(conn.execute("SELECT COUNT(*) FROM credit_bureau").fetchone()[0]),
            "rows_loans": int(conn.execute("SELECT COUNT(*) FROM loans").fetchone()[0]),
            "rows_repayment_history": int(conn.execute("SELECT COUNT(*) FROM repayment_history").fetchone()[0]),
        }

    report = {"cleaning_audit": audit, "warehouse_integrity": integrity}
    (PROCESSED_DIR / "etl_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_etl(), indent=2))
