"""Unit & integration tests for the Credit Risk & Loan Default Analytics Engine."""

from __future__ import annotations

import json
import sqlite3
import unittest

import pandas as pd

from src.config import DASHBOARD_HTML_PATH, DB_PATH, EXEC_SUMMARY_PATH, FIGURES_DIR, PROCESSED_DIR


class TestCreditRiskEngine(unittest.TestCase):
    def test_warehouse_integrity_and_scale(self) -> None:
        self.assertTrue(DB_PATH.exists())
        with sqlite3.connect(DB_PATH) as conn:
            self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])
            n_loans = conn.execute("SELECT COUNT(*) FROM loans").fetchone()[0]
            n_repay = conn.execute("SELECT COUNT(*) FROM repayment_history").fetchone()[0]
            self.assertEqual(n_loans, 15000)
            self.assertEqual(n_repay, 180000)

    def test_etl_remediated_defects(self) -> None:
        audit = json.loads((PROCESSED_DIR / "etl_audit.json").read_text(encoding="utf-8"))["cleaning_audit"]
        self.assertEqual(audit["duplicate_loans_removed"], 75)
        self.assertGreater(audit["null_income_imputed"], 0)
        self.assertGreater(audit["null_utilization_imputed"], 0)
        self.assertGreater(audit["invalid_scores_capped"], 0)
        self.assertGreater(audit["region_casing_standardized"], 0)

    def test_all_sql_outputs_present(self) -> None:
        names = [
            "sql_portfolio_by_grade.csv",
            "sql_vintage_default_curves.csv",
            "sql_risk_by_loan_purpose.csv",
            "sql_regional_credit_exposure.csv",
            "sql_score_band_matrix.csv",
            "sql_roll_rate_matrix.csv",
            "sql_fairness_audit_segments.csv",
        ]
        for fname in names:
            p = PROCESSED_DIR / fname
            self.assertTrue(p.exists(), f"Missing {fname}")
            self.assertGreater(len(pd.read_csv(p)), 0)

    def test_iv_ranking_valid(self) -> None:
        iv = pd.read_csv(PROCESSED_DIR / "iv_summary.csv")
        self.assertGreaterEqual(len(iv), 12)
        self.assertTrue((iv["iv"] >= 0).all())
        self.assertGreater(iv["iv"].max(), 0.30, "Expected at least one strong IV predictor.")

    def test_three_models_benchmarked_above_baseline(self) -> None:
        comp = pd.read_csv(PROCESSED_DIR / "model_comparison.csv")
        self.assertEqual(len(comp), 3)
        self.assertTrue((comp["test_roc_auc"] > 0.72).all(), f"Low AUC: {comp}")
        self.assertTrue((comp["ks_statistic"] > 0.30).all(), f"Low KS: {comp}")
        self.assertTrue((comp["gini"] > 0.44).all())

    def test_stress_tests_monotonic_loss(self) -> None:
        st = pd.read_csv(PROCESSED_DIR / "macro_stress_tests.csv")
        self.assertEqual(len(st), 3)
        el = st["expected_loss"].to_list()
        self.assertLess(el[0], el[1])
        self.assertLess(el[1], el[2])

    def test_optimal_cutoff_improves_profit(self) -> None:
        s = json.loads((PROCESSED_DIR / "risk_summary.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(s["optimal_policy_profit"], s["status_quo_profit"])
        self.assertTrue(0.10 <= s["optimal_pd_cutoff"] <= 0.70)

    def test_fairness_audit_and_simulator_payload(self) -> None:
        fair = pd.read_csv(PROCESSED_DIR / "fairness_audit.csv")
        self.assertTrue((fair["disparate_impact_ratio"] > 0).all())
        sim = json.loads((PROCESSED_DIR / "simulator_weights.json").read_text(encoding="utf-8"))
        self.assertEqual(len(sim["features"]), len(sim["weights"]))

    def test_grade_monotonicity(self) -> None:
        g = pd.read_csv(PROCESSED_DIR / "sql_portfolio_by_grade.csv").sort_values("initial_grade")
        rates = g["default_rate_pct"].to_list()
        self.assertTrue(all(rates[i] <= rates[i + 1] for i in range(len(rates) - 1)), f"Non-monotonic grades: {rates}")

    def test_visuals_and_reports_exist(self) -> None:
        self.assertTrue(EXEC_SUMMARY_PATH.exists())
        self.assertTrue(DASHBOARD_HTML_PATH.exists())
        self.assertEqual(len(list(FIGURES_DIR.glob("*.png"))), 8)


if __name__ == "__main__":
    unittest.main()
