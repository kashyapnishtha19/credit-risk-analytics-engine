"""Credit Risk Modeling Suite:
1. 3-Model PD Benchmark (Logistic Scorecard vs. WOE Scorecard vs. Custom Depth-2 Gradient Boosted Trees)
2. Banking Metrics: ROC-AUC, Gini, KS Statistic, Brier Score, Log-Loss & Calibration Curve
3. Basel Expected Loss Framework (EL = PD * LGD * EAD)
4. Cost-Optimal Approval Cutoff & Risk-Adjusted Profit Optimization
5. Macroeconomic Stress Testing (Base / Mild Recession / Severe Recession)
6. Responsible AI / Disparate Impact Fairness Audit across Age & Region
7. Exports lightweight JSON weights for the live browser Credit Decision Simulator.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import (
    COST_OF_FUNDS,
    DB_PATH,
    PROCESSED_DIR,
    RANDOM_SEED,
    RECOVERY_RATE_SECURED,
    RECOVERY_RATE_UNSECURED,
    SERVICING_COST_RATE,
    ensure_directories,
)
from src.scorecard_woe import load_modeling_frame


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    pos = y_true == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = pd.Series(y_score).rank(method="average").to_numpy()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Compute Kolmogorov-Smirnov statistic (max separation between TPR and FPR)."""
    order = np.argsort(-y_score)
    y_s = y_true[order]
    n_pos = max(int(y_s.sum()), 1)
    n_neg = max(len(y_s) - n_pos, 1)
    cum_tpr = np.cumsum(y_s) / n_pos
    cum_fpr = np.cumsum(1 - y_s) / n_neg
    diff = cum_tpr - cum_fpr
    best_i = int(np.argmax(diff))
    return float(diff[best_i]), float(y_score[order[best_i]])


def _brier_and_logloss(y_true: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((y_true - p) ** 2))
    logloss = float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))
    return brier, logloss


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, lam: float = 4.0) -> np.ndarray:
    n, d = X.shape
    Xb = np.column_stack([np.ones(n), X])

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        p = _sigmoid(Xb @ w)
        eps = 1e-12
        loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)) + 0.5 * (lam / n) * np.sum(w[1:] ** 2)
        grad = (Xb.T @ (p - y)) / n
        grad[1:] += (lam / n) * w[1:]
        return float(loss), grad

    res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return res.x


# ---- Custom Pure-NumPy Gradient Boosted Decision Tree (depth-2) ----
@dataclass
class _Node:
    feature: int = -1
    threshold: float = 0.0
    value: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None


def _fit_tree_depth(X: np.ndarray, grad: np.ndarray, hess: np.ndarray, depth: int, max_depth: int, reg_lambda: float, quantiles: list[np.ndarray]) -> _Node:
    total_g, total_h = float(grad.sum()), float(hess.sum())
    leaf_val = -total_g / (total_h + reg_lambda)
    if depth >= max_depth or len(grad) < 40:
        return _Node(value=leaf_val)

    base_score = (total_g ** 2) / (total_h + reg_lambda)
    best_gain = 0.0
    best_f, best_thr = -1, 0.0

    for f in range(X.shape[1]):
        col = X[:, f]
        for thr in quantiles[f]:
            left_m = col <= thr
            n_l = int(left_m.sum())
            if n_l < 20 or (len(col) - n_l) < 20:
                continue
            g_l = float(grad[left_m].sum())
            h_l = float(hess[left_m].sum())
            g_r, h_r = total_g - g_l, total_h - h_l
            gain = 0.5 * ((g_l ** 2) / (h_l + reg_lambda) + (g_r ** 2) / (h_r + reg_lambda) - base_score)
            if gain > best_gain:
                best_gain = gain
                best_f = f
                best_thr = float(thr)

    if best_f == -1 or best_gain < 1e-4:
        return _Node(value=leaf_val)

    lm = X[:, best_f] <= best_thr
    return _Node(
        feature=best_f,
        threshold=best_thr,
        left=_fit_tree_depth(X[lm], grad[lm], hess[lm], depth + 1, max_depth, reg_lambda, quantiles),
        right=_fit_tree_depth(X[~lm], grad[~lm], hess[~lm], depth + 1, max_depth, reg_lambda, quantiles),
    )


def _predict_tree(node: _Node, X: np.ndarray) -> np.ndarray:
    if node.left is None or node.right is None:
        return np.full(len(X), node.value, dtype=float)
    out = np.empty(len(X), dtype=float)
    lm = X[:, node.feature] <= node.threshold
    if np.any(lm):
        out[lm] = _predict_tree(node.left, X[lm])
    if np.any(~lm):
        out[~lm] = _predict_tree(node.right, X[~lm])
    return out


class PureNumpyGBT:
    """Second-order XGBoost-style Gradient Boosted Trees in pure NumPy."""

    def __init__(self, n_estimators: int = 45, learning_rate: float = 0.14, max_depth: int = 2, reg_lambda: float = 8.0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.init_logit = 0.0
        self.trees: list[_Node] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PureNumpyGBT":
        p0 = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
        self.init_logit = float(np.log(p0 / (1 - p0)))
        raw = np.full(len(y), self.init_logit, dtype=float)

        # Precompute 10 candidate quantile thresholds per feature for fast exact boosting
        quantiles = [np.unique(np.quantile(X[:, f], np.linspace(0.08, 0.92, 11))) for f in range(X.shape[1])]
        self.trees = []
        for _ in range(self.n_estimators):
            p = _sigmoid(raw)
            grad = p - y
            hess = np.maximum(p * (1.0 - p), 1e-5)
            tree = _fit_tree_depth(X, grad, hess, 0, self.max_depth, self.reg_lambda, quantiles)
            self.trees.append(tree)
            raw += self.learning_rate * _predict_tree(tree, X)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = np.full(len(X), self.init_logit, dtype=float)
        for tree in self.trees:
            raw += self.learning_rate * _predict_tree(tree, X)
        return _sigmoid(raw)


def _stratified_split(y: np.ndarray, test_ratio: float = 0.25, seed: int = RANDOM_SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    np_t, nn_t = max(1, int(len(pos) * test_ratio)), max(1, int(len(neg) * test_ratio))
    test_idx = np.concatenate([pos[:np_t], neg[:nn_t]])
    train_idx = np.concatenate([pos[np_t:], neg[nn_t:]])
    rng.shuffle(test_idx)
    rng.shuffle(train_idx)
    return train_idx, test_idx


def _evaluate_model(name: str, y_test: np.ndarray, p_test: np.ndarray) -> dict[str, Any]:
    auc = _roc_auc(y_test, p_test)
    ks, ks_thr = _ks_statistic(y_test, p_test)
    brier, logloss = _brier_and_logloss(y_test, p_test)
    return {
        "model": name,
        "test_roc_auc": round(auc, 4),
        "gini": round(2 * auc - 1, 4),
        "ks_statistic": round(ks, 4),
        "ks_threshold": round(ks_thr, 4),
        "brier_score": round(brier, 4),
        "log_loss": round(logloss, 4),
    }


def _compute_expected_profit(df: pd.DataFrame, pd_col: str, approve_mask: np.ndarray) -> float:
    """Net risk-adjusted portfolio profit on approved loans over average life (~55% of term)."""
    sub = df[approve_mask]
    if len(sub) == 0:
        return 0.0
    avg_years = (sub["term_months"] / 12.0) * 0.55
    net_interest_income = sub["loan_amount"] * (sub["interest_rate"] - COST_OF_FUNDS - SERVICING_COST_RATE) * avg_years
    lgd = np.where(sub["is_secured"] == 1, 1.0 - RECOVERY_RATE_SECURED, 1.0 - RECOVERY_RATE_UNSECURED)
    ead = sub["loan_amount"] * 0.72
    expected_loss = sub[pd_col] * lgd * ead
    # Performing interest reduced slightly by defaults
    performing_income = net_interest_income * (1.0 - sub[pd_col])
    return float((performing_income - expected_loss).sum())


def _run_stress_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Basel-style Macroeconomic Stress Testing across 3 economic regimes."""
    scenarios = [
        ("Base Case", 1.00, 1.00, 0.000, "Normal GDP growth (6.5%), stable rates"),
        ("Mild Recession", 1.38, 1.12, 0.012, "GDP slows to 3.2%, +120 bps rate shock"),
        ("Severe Recession", 1.92, 1.28, 0.025, "Stagflation / credit crunch, rising unemployment"),
    ]
    rows = []
    for name, pd_mult, lgd_mult, funding_shock, desc in scenarios:
        stressed_pd = np.clip(df["pd_best"] * pd_mult, 0.0, 0.98)
        base_lgd = np.where(df["is_secured"] == 1, 1.0 - RECOVERY_RATE_SECURED, 1.0 - RECOVERY_RATE_UNSECURED)
        stressed_lgd = np.clip(base_lgd * lgd_mult, 0.15, 0.98)
        ead = df["loan_amount"] * 0.72
        stressed_el = stressed_pd * stressed_lgd * ead
        avg_years = (df["term_months"] / 12.0) * 0.55
        nii = df["loan_amount"] * (df["interest_rate"] - (COST_OF_FUNDS + funding_shock) - SERVICING_COST_RATE) * avg_years * (1.0 - stressed_pd)
        net_profit = float((nii - stressed_el).sum())
        total_exp = float(df["loan_amount"].sum())
        rows.append(
            {
                "scenario": name,
                "description": desc,
                "avg_pd_pct": round(float(stressed_pd.mean() * 100), 2),
                "avg_lgd_pct": round(float(stressed_lgd.mean() * 100), 2),
                "total_exposure": round(total_exp, 2),
                "expected_loss": round(float(stressed_el.sum()), 2),
                "el_rate_pct": round(float(100.0 * stressed_el.sum() / total_exp), 2),
                "net_profit": round(net_profit, 2),
            }
        )
    return pd.DataFrame(rows)


def _compute_woe_encoded_matrix(df: pd.DataFrame, cols: list[str], y: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """Leak-free quantile WOE encoding fitted strictly on training split."""
    encoded = np.zeros((len(df), len(cols)), dtype=float)
    train_y = y[train_idx]
    tot_bad = max(float(train_y.sum()), 1.0)
    tot_good = max(float(len(train_y) - train_y.sum()), 1.0)

    for j, col in enumerate(cols):
        tr_vals = df[col].iloc[train_idx].to_numpy()
        edges = np.unique(np.quantile(tr_vals, np.linspace(0, 1, 7)))
        if len(edges) < 3:
            # Binary/low cardinality fallback
            uniq = np.unique(tr_vals)
            for u in uniq:
                m_tr = tr_vals == u
                b = float(train_y[m_tr].sum())
                g = float(len(train_y[m_tr]) - b)
                woe = np.log(((g + 0.5) / (tot_good + 0.5 * len(uniq))) / ((b + 0.5) / (tot_bad + 0.5 * len(uniq))))
                encoded[df[col].to_numpy() == u, j] = woe
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf
            tr_bin = np.digitize(tr_vals, edges[1:-1])
            all_bin = np.digitize(df[col].to_numpy(), edges[1:-1])
            k_bins = len(edges) - 1
            for b_id in range(k_bins):
                m_tr = tr_bin == b_id
                bad = float(train_y[m_tr].sum())
                good = float(m_tr.sum() - bad)
                woe = np.log(((good + 0.5) / (tot_good + 0.5 * k_bins)) / ((bad + 0.5) / (tot_bad + 0.5 * k_bins)))
                encoded[all_bin == b_id, j] = woe
    return encoded


def run_risk_modeling() -> dict[str, Any]:
    ensure_directories()
    with sqlite3.connect(DB_PATH) as conn:
        df = load_modeling_frame(conn)

    # Feature matrix
    df["is_gig"] = (df["employment_type"] == "Gig / Contract").astype(float)
    df["is_salaried"] = (df["employment_type"] == "Salaried").astype(float)
    df["is_small_biz"] = (df["loan_purpose"] == "Small Business").astype(float)
    df["is_east"] = (df["region"] == "East").astype(float)
    df["log_income"] = np.log(df["annual_income"])

    feature_cols = [
        "credit_score",
        "credit_utilization",
        "dti_ratio",
        "delinquencies_24m",
        "inquiries_6m",
        "lti_ratio",
        "log_income",
        "employment_years",
        "is_secured",
        "is_gig",
        "is_salaried",
        "is_small_biz",
        "is_east",
    ]
    X_raw = df[feature_cols].to_numpy(dtype=float)
    y = df["defaulted"].to_numpy(dtype=int)

    train_idx, test_idx = _stratified_split(y, test_ratio=0.25, seed=RANDOM_SEED)

    # Model 1: Standardized L2 Logistic Regression Scorecard
    mu = X_raw[train_idx].mean(axis=0)
    sigma = np.maximum(X_raw[train_idx].std(axis=0), 1e-8)
    X_std = (X_raw - mu) / sigma
    w_lr = _fit_logistic_l2(X_std[train_idx], y[train_idx], lam=4.0)
    p_lr_test = _sigmoid(np.column_stack([np.ones(len(test_idx)), X_std[test_idx]]) @ w_lr)
    p_lr_all = _sigmoid(np.column_stack([np.ones(len(df)), X_std]) @ w_lr)

    # Model 2: WOE-Transformed Logistic Scorecard
    X_woe = _compute_woe_encoded_matrix(df, feature_cols, y, train_idx)
    w_woe = _fit_logistic_l2(X_woe[train_idx], y[train_idx], lam=4.0)
    p_woe_test = _sigmoid(np.column_stack([np.ones(len(test_idx)), X_woe[test_idx]]) @ w_woe)

    # Model 3: Custom Pure-NumPy Gradient Boosted Trees
    gbt = PureNumpyGBT(n_estimators=45, learning_rate=0.14, max_depth=2, reg_lambda=8.0)
    gbt.fit(X_raw[train_idx], y[train_idx])
    p_gbt_test = gbt.predict_proba(X_raw[test_idx])
    p_gbt_all = gbt.predict_proba(X_raw)

    comp_df = pd.DataFrame(
        [
            _evaluate_model("L2 Logistic Scorecard", y[test_idx], p_lr_test),
            _evaluate_model("WOE Logistic Scorecard", y[test_idx], p_woe_test),
            _evaluate_model("Gradient Boosted Trees", y[test_idx], p_gbt_test),
        ]
    ).sort_values("test_roc_auc", ascending=False).reset_index(drop=True)

    best_name = str(comp_df.iloc[0]["model"])
    df["pd_logistic"] = np.round(p_lr_all, 5)
    df["pd_gbt"] = np.round(p_gbt_all, 5)
    df["pd_best"] = df["pd_gbt"] if "Gradient" in best_name else df["pd_logistic"]

    # Calibration curve (10 predicted probability bins on test set using best model)
    p_best_test = p_gbt_test if "Gradient" in best_name else p_lr_test
    cal_df = pd.DataFrame({"y": y[test_idx], "p": p_best_test})
    cal_df["bin"] = pd.qcut(cal_df["p"], q=10, duplicates="drop")
    calib = (
        cal_df.groupby("bin", observed=False)
        .agg(n=("y", "count"), mean_pred=("p", "mean"), actual_rate=("y", "mean"))
        .reset_index(drop=True)
        .round(4)
    )

    # Cost-Optimal Approval Cutoff Sweep
    cutoffs = np.linspace(0.10, 0.70, 31)
    cutoff_rows = []
    for c in cutoffs:
        mask = df["pd_best"].to_numpy() <= c
        profit = _compute_expected_profit(df, "pd_best", mask)
        approval_rate = float(mask.mean() * 100)
        exp_npa = float(df.loc[mask, "defaulted"].mean() * 100) if mask.any() else 0.0
        cutoff_rows.append(
            {
                "pd_cutoff": round(float(c), 3),
                "approval_rate_pct": round(approval_rate, 2),
                "approved_npa_pct": round(exp_npa, 2),
                "net_profit": round(profit, 2),
            }
        )
    cutoff_df = pd.DataFrame(cutoff_rows)
    opt_row = cutoff_df.loc[cutoff_df["net_profit"].idxmax()]
    status_quo_profit = _compute_expected_profit(df, "pd_best", np.ones(len(df), dtype=bool))
    opt_profit = float(opt_row["net_profit"])
    profit_uplift = opt_profit - status_quo_profit

    # Assign model-calibrated risk tiers
    df["model_grade"] = pd.cut(
        df["pd_best"],
        bins=[-0.01, 0.08, 0.16, 0.28, 0.45, 1.01],
        labels=["A", "B", "C", "D", "E"],
    ).astype(str)
    df["decision"] = np.where(
        df["pd_best"] <= opt_row["pd_cutoff"] * 0.78,
        "Auto-Approve",
        np.where(df["pd_best"] <= opt_row["pd_cutoff"], "Manual Review", "Decline"),
    )

    # Macro Stress Tests
    stress_df = _run_stress_tests(df)

    # Disparate Impact Fairness Audit (under optimal cutoff)
    fair_rows = []
    for col in ("age_band", "region"):
        grp = df.groupby(col).agg(
            loans=("loan_id", "count"),
            approval_rate_pct=("decision", lambda s: round(100.0 * (s != "Decline").mean(), 2)),
            actual_default_pct=("defaulted", lambda s: round(100.0 * s.mean(), 2)),
            avg_apr_pct=("interest_rate", lambda s: round(100.0 * s.mean(), 2)),
        ).reset_index().rename(columns={col: "group"})
        grp["dimension"] = col
        max_app = grp["approval_rate_pct"].max()
        grp["disparate_impact_ratio"] = (grp["approval_rate_pct"] / max(max_app, 1e-6)).round(3)
        fair_rows.append(grp)
    fairness_df = pd.concat(fair_rows, ignore_index=True)

    # Export Logistic Coefficients
    coef_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "coefficient": np.round(w_lr[1:], 4),
            "odds_ratio": np.round(np.exp(w_lr[1:]), 4),
        }
    )
    coef_df["abs"] = coef_df["coefficient"].abs()
    coef_df = coef_df.sort_values("abs", ascending=False).drop(columns=["abs"]).reset_index(drop=True)

    # Simulator payload for interactive browser Underwriting Tool
    simulator_payload = {
        "features": feature_cols,
        "intercept": float(w_lr[0]),
        "weights": [float(v) for v in w_lr[1:]],
        "means": [float(v) for v in mu],
        "stds": [float(v) for v in sigma],
        "optimal_cutoff": float(opt_row["pd_cutoff"]),
        "recovery_secured": RECOVERY_RATE_SECURED,
        "recovery_unsecured": RECOVERY_RATE_UNSECURED,
        "cost_of_funds": COST_OF_FUNDS,
    }

    summary = {
        "best_model": best_name,
        "portfolio_loans": int(len(df)),
        "total_exposure": round(float(df["loan_amount"].sum()), 2),
        "total_realized_loss": round(float(df["actual_loss"].sum()), 2),
        "portfolio_default_rate_pct": round(float(y.mean() * 100), 2),
        "test_roc_auc": float(comp_df.iloc[0]["test_roc_auc"]),
        "test_gini": float(comp_df.iloc[0]["gini"]),
        "test_ks": float(comp_df.iloc[0]["ks_statistic"]),
        "optimal_pd_cutoff": float(opt_row["pd_cutoff"]),
        "optimal_approval_rate_pct": float(opt_row["approval_rate_pct"]),
        "optimal_npa_pct": float(opt_row["approved_npa_pct"]),
        "status_quo_profit": round(status_quo_profit, 2),
        "optimal_policy_profit": round(opt_profit, 2),
        "profit_uplift": round(profit_uplift, 2),
    }

    comp_df.to_csv(PROCESSED_DIR / "model_comparison.csv", index=False)
    calib.to_csv(PROCESSED_DIR / "calibration_curve.csv", index=False)
    cutoff_df.to_csv(PROCESSED_DIR / "cutoff_optimization.csv", index=False)
    stress_df.to_csv(PROCESSED_DIR / "macro_stress_tests.csv", index=False)
    fairness_df.to_csv(PROCESSED_DIR / "fairness_audit.csv", index=False)
    coef_df.to_csv(PROCESSED_DIR / "logistic_coefficients.csv", index=False)
    df[["loan_id", "borrower_id", "vintage_quarter", "initial_grade", "model_grade", "loan_amount", "dti_ratio", "credit_score", "defaulted", "pd_logistic", "pd_gbt", "pd_best", "decision"]].to_csv(
        PROCESSED_DIR / "scored_portfolio.csv", index=False
    )
    (PROCESSED_DIR / "risk_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (PROCESSED_DIR / "simulator_weights.json").write_text(json.dumps(simulator_payload, indent=2), encoding="utf-8")

    return {
        "scored_df": df,
        "comparison": comp_df,
        "calibration": calib,
        "cutoff_df": cutoff_df,
        "stress_df": stress_df,
        "fairness_df": fairness_df,
        "coefficients": coef_df,
        "summary": summary,
        "simulator": simulator_payload,
        "y_test": y[test_idx],
        "p_lr_test": p_lr_test,
        "p_woe_test": p_woe_test,
        "p_gbt_test": p_gbt_test,
    }


if __name__ == "__main__":
    out = run_risk_modeling()
    print("\n=== Model Comparison ===")
    print(out["comparison"].to_string(index=False))
    print("\n=== Stress Tests ===")
    print(out["stress_df"].to_string(index=False))
    print("\n=== Summary ===")
    print(json.dumps(out["summary"], indent=2))
