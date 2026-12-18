"""Single-command runner for the Credit Risk & Loan Default Analytics Engine."""

from __future__ import annotations

import time

from src.etl_pipeline import run_etl
from src.generate_data import generate_raw_portfolio
from src.report_builder import build_executive_summary
from src.risk_model import run_risk_modeling
from src.scorecard_woe import run_woe_and_iv
from src.sql_analytics import run_sql_analytics
from src.visualization import generate_all_visuals


def main() -> None:
    t0 = time.perf_counter()
    print("[1/6] Generating 15,000-loan retail portfolio & ~180k repayment rows...")
    counts = generate_raw_portfolio()
    print("      Raw counts:", counts)

    print("[2/6] Running ETL pipeline (dedupe, impute, cap scores, SQLite warehouse load)...")
    etl_report = run_etl()
    print("      Cleaning audit:", etl_report["cleaning_audit"])

    print("[3/6] Running 7 banking SQL analytics queries (vintage curves, roll-rates, EL)...")
    sql_res = run_sql_analytics()
    print(f"      Executed {len(sql_res)} SQL queries.")

    print("[4/6] Computing Weight of Evidence (WOE) & Information Value (IV) scorecard...")
    woe_res = run_woe_and_iv()
    top_iv = woe_res["iv_summary"].iloc[0]
    print(f"      Top IV feature: {top_iv['feature']} (IV={top_iv['iv']:.4f}, {top_iv['strength']})")

    print("[5/6] Training 3 PD models (Logistic, WOE, Pure-NumPy GBT), stress tests & optimizer...")
    risk_res = run_risk_modeling()
    s = risk_res["summary"]
    print(
        f"      Champion: {s['best_model']} | AUC={s['test_roc_auc']:.4f} | KS={s['test_ks']:.4f} | "
        f"Gini={s['test_gini']:.4f} | Optimal Cutoff PD<={s['optimal_pd_cutoff']:.2f}"
    )

    print("[6/6] Rendering 8 PNG charts, 7-tab HTML dashboard + Live Simulator & memo...")
    visuals = generate_all_visuals(sql_res, woe_res, risk_res, etl_report)
    build_executive_summary(sql_res, woe_res, risk_res, etl_report)
    print(f"      Generated {len(visuals)} visual artifacts.")

    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.2f}s! Open reports/dashboard.html (try the Live Risk Simulator tab!).")


if __name__ == "__main__":
    main()
