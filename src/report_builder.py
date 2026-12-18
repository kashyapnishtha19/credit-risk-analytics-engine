"""Auto-generate dynamic executive credit risk report from pipeline outputs."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import EXEC_SUMMARY_PATH, ensure_directories


def _cr(val: float) -> str:
    sign = "-" if val < 0 else ""
    av = abs(val)
    if av >= 1e7:
        return f"{sign}₹{av / 1e7:.2f} Cr"
    return f"{sign}₹{av / 1e5:.1f} L"


def build_executive_summary(
    sql_res: dict[str, pd.DataFrame],
    woe_res: dict[str, Any],
    risk_res: dict[str, Any],
    etl_report: dict[str, Any],
) -> None:
    ensure_directories()
    s = risk_res["summary"]
    comp = risk_res["comparison"]
    stress = risk_res["stress_df"]
    iv = woe_res["iv_summary"]
    grade_df = sql_res["portfolio_by_grade"]
    purpose_df = sql_res["risk_by_loan_purpose"]
    audit = etl_report["cleaning_audit"]
    integ = etl_report["warehouse_integrity"]

    g_a = grade_df[grade_df["initial_grade"] == "A"].iloc[0]
    g_e = grade_df[grade_df["initial_grade"] == "E"].iloc[0]
    worst_purp = purpose_df.sort_values("expected_loss_rate_pct", ascending=False).iloc[0]
    best_purp = purpose_df.sort_values("expected_loss_rate_pct", ascending=True).iloc[0]
    base_st = stress[stress["scenario"] == "Base Case"].iloc[0]
    sev_st = stress[stress["scenario"] == "Severe Recession"].iloc[0]

    comp_rows = "\n".join(
        f"| {r.model} | {r.test_roc_auc:.4f} | {r.gini:.4f} | {r.ks_statistic:.4f} | {r.brier_score:.4f} | {r.log_loss:.4f} |"
        for r in comp.itertuples(index=False)
    )

    md = f"""# Executive Risk Summary — Credit Risk & Loan Default Analytics Engine

*Generated automatically by `run_pipeline.py` using SQLite warehouse analytics, WOE/IV scorecards, 3-model PD benchmarking, Basel Expected Loss (`EL = PD × LGD × EAD`), and macroeconomic stress testing.*

---

## Portfolio Headline KPIs

| Metric | Value |
| :--- | :--- |
| **Total Loans Modeled** | {s['portfolio_loans']:,} ({integ['rows_repayment_history']:,} monthly repayment rows) |
| **Total Portfolio Exposure** | {_cr(s['total_exposure'])} |
| **Overall Default Rate** | {s['portfolio_default_rate_pct']:.2f}% |
| **Total Realized Credit Loss** | {_cr(s['total_realized_loss'])} |
| **Champion PD Model** | **{s['best_model']}** (AUC `{s['test_roc_auc']:.4f}`, Gini `{s['test_gini']:.4f}`, KS `{s['test_ks']:.4f}`) |
| **Optimal Approval Cutoff** | PD ≤ `{s['optimal_pd_cutoff']:.2f}` ({s['optimal_approval_rate_pct']:.1f}% approved, NPA `{s['optimal_npa_pct']:.1f}%`) |
| **Risk-Adjusted Profit Uplift** | **+{_cr(s['profit_uplift'])}** ({_cr(s['status_quo_profit'])} → {_cr(s['optimal_policy_profit'])}) |

---

## 3-Model PD Benchmark (Held-Out 25% Test Set)

| Model | ROC-AUC | Gini | KS Stat | Brier Score | Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
{comp_rows}

---

## Key Risk Findings

1. **Strong Grade Separation:** Grade **A** defaults at **{g_a['default_rate_pct']}%** (avg APR `{g_a['avg_apr_pct']}%`), while Grade **E** defaults at **{g_e['default_rate_pct']}%** (avg APR `{g_e['avg_apr_pct']}%`).
2. **Top Predictive Signals (Information Value):** Top 3 bureau/underwriting drivers are **`{iv.iloc[0]['feature']}`** (IV `{iv.iloc[0]['iv']}`), **`{iv.iloc[1]['feature']}`** (IV `{iv.iloc[1]['iv']}`), and **`{iv.iloc[2]['feature']}`** (IV `{iv.iloc[2]['iv']}`).
3. **Collateral Protection Effect:** Lowest loss rate is **{best_purp['loan_purpose']}** (`{best_purp['collateral_type']}`, **{best_purp['expected_loss_rate_pct']}%** EL) vs. highest loss rate **{worst_purp['loan_purpose']}** (`{worst_purp['collateral_type']}`, **{worst_purp['expected_loss_rate_pct']}%** EL).
4. **Macroeconomic Stress Testing:**
   - **Base Case:** Expected Loss {_cr(float(base_st['expected_loss']))} (`{base_st['el_rate_pct']}%` of exposure) | Net Profit {_cr(float(base_st['net_profit']))}
   - **Severe Recession:** Expected Loss surges to **{_cr(float(sev_st['expected_loss']))}** (`{sev_st['el_rate_pct']}%` of exposure) | Net Profit shifts to **{_cr(float(sev_st['net_profit']))}**
5. **Profit Optimization:** Tightening underwriting to PD ≤ `{s['optimal_pd_cutoff']:.2f}` cuts unprofitable tail defaults and generates **+{_cr(s['profit_uplift'])}** in incremental net risk-adjusted profit.

---

## ETL Data Quality Audit

- Duplicate loans removed: **{audit['duplicate_loans_removed']}**
- Null `annual_income` imputed (by employment median): **{audit['null_income_imputed']}**
- Null `credit_utilization` imputed: **{audit['null_utilization_imputed']}**
- Impossible credit scores (`>900` / `<300`) capped: **{audit['invalid_scores_capped']}**
- Region text casing standardized: **{audit['region_casing_standardized']}**
- Warehouse integrity: **{integ['fk_violations']}** foreign-key violations across **{integ['rows_loans']:,}** loans & **{integ['rows_repayment_history']:,}** monthly payment rows.

---

## Recommended Underwriting Actions

1. **Deploy optimal PD cutoff (`{s['optimal_pd_cutoff']:.2f}`):** Route applications above 78% of cutoff to manual underwriting and auto-decline high-PD unsecured applicants.
2. **Require collateral / co-signer on high-LGD Small Business loans:** Mitigate severe unsecured loss severity (`LGD ≈ 76%`).
3. **Introduce utilization cliff controls:** Flag applicants with `credit_utilization > 78%` combined with `DTI > 48%` for reduced ticket sizes.
4. **Maintain stress-test capital buffers:** Reserve additional provision coverage against a potential 1.9x PD surge in severe macro downturns.
"""
    EXEC_SUMMARY_PATH.write_text(md, encoding="utf-8")
