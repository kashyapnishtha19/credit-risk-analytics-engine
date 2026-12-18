"""Banking Weight of Evidence (WOE), Information Value (IV) & Fairness Audit."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, ensure_directories

NUMERIC_FEATURES = [
    "credit_score",
    "credit_utilization",
    "dti_ratio",
    "delinquencies_24m",
    "inquiries_6m",
    "lti_ratio",
    "annual_income",
    "employment_years",
    "credit_history_yrs",
    "active_tradelines",
]

CATEGORICAL_FEATURES = [
    "loan_purpose",
    "employment_type",
    "home_ownership",
    "region",
]


def _iv_strength(iv: float) -> str:
    if iv < 0.02:
        return "Useless"
    if iv < 0.10:
        return "Weak"
    if iv < 0.30:
        return "Medium"
    if iv < 0.50:
        return "Strong"
    return "Very Strong"


def compute_woe_table(df: pd.DataFrame, feature: str, target: str = "defaulted", is_cat: bool = False, n_bins: int = 6) -> tuple[pd.DataFrame, float]:
    """Compute WOE & IV with Laplace smoothing to avoid log(0)."""
    tmp = df[[feature, target]].copy()
    if is_cat:
        tmp["bin"] = tmp[feature].astype(str)
    else:
        if tmp[feature].nunique() <= n_bins:
            tmp["bin"] = tmp[feature].astype(str)
        else:
            tmp["bin"] = pd.qcut(tmp[feature], q=n_bins, duplicates="drop").astype(str)

    grp = tmp.groupby("bin", observed=False)[target].agg(total="count", bad="sum").reset_index()
    grp["good"] = grp["total"] - grp["bad"]

    total_bad = max(float(grp["bad"].sum()), 1.0)
    total_good = max(float(grp["good"].sum()), 1.0)

    # 0.5 Laplace smoothing
    grp["bad_dist"] = (grp["bad"] + 0.5) / (total_bad + 0.5 * len(grp))
    grp["good_dist"] = (grp["good"] + 0.5) / (total_good + 0.5 * len(grp))
    grp["woe"] = np.log(grp["good_dist"] / grp["bad_dist"])
    grp["iv_contrib"] = (grp["good_dist"] - grp["bad_dist"]) * grp["woe"]
    grp["bad_rate_pct"] = (100.0 * grp["bad"] / np.maximum(grp["total"], 1)).round(2)
    grp["feature"] = feature

    iv = float(grp["iv_contrib"].sum())
    grp[["woe", "iv_contrib"]] = grp[["woe", "iv_contrib"]].round(4)
    return grp[["feature", "bin", "total", "bad", "good", "bad_rate_pct", "woe", "iv_contrib"]], iv


def load_modeling_frame(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
    SELECT
        l.*,
        b.age, b.age_band, b.employment_type, b.employment_years,
        b.annual_income, b.home_ownership, b.city_tier, b.region,
        cb.credit_score, cb.active_tradelines, cb.credit_utilization,
        cb.inquiries_6m, cb.delinquencies_24m, cb.credit_history_yrs,
        cb.existing_monthly_debt
    FROM loans l
    JOIN borrowers b     ON l.borrower_id = b.borrower_id
    JOIN credit_bureau cb ON l.borrower_id = cb.borrower_id;
    """
    return pd.read_sql_query(query, conn)


def run_woe_and_iv() -> dict[str, Any]:
    ensure_directories()
    with sqlite3.connect(DB_PATH) as conn:
        df = load_modeling_frame(conn)

    iv_rows = []
    woe_frames = []
    woe_maps: dict[str, dict[str, float]] = {}

    for col in NUMERIC_FEATURES:
        tbl, iv = compute_woe_table(df, col, is_cat=False)
        iv_rows.append({"feature": col, "type": "Numeric", "iv": round(iv, 4), "strength": _iv_strength(iv)})
        woe_frames.append(tbl)

    for col in CATEGORICAL_FEATURES:
        tbl, iv = compute_woe_table(df, col, is_cat=True)
        iv_rows.append({"feature": col, "type": "Categorical", "iv": round(iv, 4), "strength": _iv_strength(iv)})
        woe_frames.append(tbl)
        woe_maps[col] = dict(zip(tbl["bin"], tbl["woe"]))

    iv_df = pd.DataFrame(iv_rows).sort_values("iv", ascending=False).reset_index(drop=True)
    woe_all = pd.concat(woe_frames, ignore_index=True)

    iv_df.to_csv(PROCESSED_DIR / "iv_summary.csv", index=False)
    woe_all.to_csv(PROCESSED_DIR / "woe_bins.csv", index=False)
    (PROCESSED_DIR / "woe_cat_maps.json").write_text(json.dumps(woe_maps, indent=2), encoding="utf-8")

    return {"iv_summary": iv_df, "woe_bins": woe_all, "df": df}


if __name__ == "__main__":
    out = run_woe_and_iv()
    print(out["iv_summary"].to_string(index=False))
