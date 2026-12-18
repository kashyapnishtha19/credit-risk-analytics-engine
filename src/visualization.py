"""Executive visualization suite (8 PNGs) & 7-tab HTML Dashboard + Live JS Underwriting Simulator."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DASHBOARD_HTML_PATH, FIGURES_DIR, PALETTE, ensure_directories

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _inr_short(val: float) -> str:
    sign = "-" if val < 0 else ""
    av = abs(val)
    if av >= 1e7:
        return f"{sign}₹{av / 1e7:.2f}Cr"
    if av >= 1e5:
        return f"{sign}₹{av / 1e5:.1f}L"
    if av >= 1e3:
        return f"{sign}₹{av / 1e3:.0f}K"
    return f"{sign}₹{av:.0f}"


def plot_grade_risk_and_pricing(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(10.5, 4.9))
    x = np.arange(len(df))
    colors = [PALETTE["success"], "#4DB6AC", PALETTE["accent"], "#EF6C00", PALETTE["danger"]]
    bars = ax1.bar(x, df["default_rate_pct"], color=colors[: len(df)], width=0.58, label="Default Rate (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Grade {g}\n(n={int(n):,})" for g, n in zip(df["initial_grade"], df["loan_count"])], fontweight="bold")
    ax1.set_ylabel("Default Rate (%)", color=PALETTE["primary"], fontweight="bold")
    ax1.set_ylim(0, df["default_rate_pct"].max() * 1.28)
    ax1.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)

    for b, val in zip(bars, df["default_rate_pct"]):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.9, f"{val:.1f}%", ha="center", fontweight="bold", fontsize=9)

    ax2 = ax1.twinx()
    ax2.plot(x, df["avg_apr_pct"], color=PALETTE["primary"], marker="D", markersize=6.5, linewidth=2.3, label="Avg APR (%)")
    ax2.set_ylabel("Average APR (%)", color=PALETTE["primary"], fontweight="bold")
    ax2.set_ylim(0, df["avg_apr_pct"].max() * 1.32)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white")
    ax1.set_title("Portfolio Default Rate vs. Risk-Based APR by Credit Grade", pad=14, color=PALETTE["primary"])
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_vintage_curves(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.0))
    x = np.arange(len(df))
    for col, lbl, color in [
        ("npa_mob3_pct", "MOB 3 (90+ DPD)", "#64B5F6"),
        ("npa_mob6_pct", "MOB 6 (90+ DPD)", PALETTE["accent"]),
        ("npa_mob9_pct", "MOB 9 (90+ DPD)", "#E64A19"),
        ("npa_mob12_pct", "MOB 12 (90+ DPD)", PALETTE["danger"]),
    ]:
        ax.plot(x, df[col], marker="o", linewidth=2.2, label=lbl, color=color)

    # Highlight 2024Q3-2025Q1 stress window if present
    vqs = df["vintage_quarter"].tolist()
    stress_idx = [i for i, v in enumerate(vqs) if v in ("2024Q3", "2024Q4", "2025Q1")]
    if stress_idx:
        ax.axvspan(min(stress_idx) - 0.35, max(stress_idx) + 0.35, color="#FEE2E2", alpha=0.55, label="Macro Stress Window")

    ax.set_xticks(x)
    ax.set_xticklabels(vqs, rotation=32, ha="right", fontweight="bold")
    ax.set_ylabel("90+ DPD NPA Rate (%)")
    ax.set_title("Origination Vintage Delinquency Curves (MOB 3 / 6 / 9 / 12)", pad=14, color=PALETTE["primary"])
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_woe_iv_ranking(iv_df: pd.DataFrame, out_path: Path) -> None:
    d = iv_df.sort_values("iv", ascending=True)
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    colors = [
        PALETTE["primary"] if v >= 0.30 else (PALETTE["secondary"] if v >= 0.10 else "#94A3B8")
        for v in d["iv"]
    ]
    bars = ax.barh(d["feature"], d["iv"], color=colors, height=0.64)
    ax.axvline(0.10, color=PALETTE["accent"], linestyle="--", linewidth=1.4, label="Medium Predictive Power (0.10)")
    ax.axvline(0.30, color=PALETTE["success"], linestyle="--", linewidth=1.4, label="Strong Predictive Power (0.30)")
    for b, v in zip(bars, d["iv"]):
        ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, max(d["iv"].max() * 1.18, 0.45))
    ax.set_xlabel("Information Value (IV)")
    ax.set_title("Feature Predictive Power — Banking Information Value (IV) Ranking", pad=12, color=PALETTE["primary"])
    ax.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _roc_curve_pts(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-y_score)
    y_s = y_true[order]
    n_pos = max(int(y_s.sum()), 1)
    n_neg = max(len(y_s) - n_pos, 1)
    tpr = np.concatenate([[0.0], np.cumsum(y_s) / n_pos])
    fpr = np.concatenate([[0.0], np.cumsum(1 - y_s) / n_neg])
    return fpr, tpr


def plot_roc_and_calibration(risk_res: dict[str, Any], out_path: Path) -> None:
    y_t = risk_res["y_test"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))

    comp = risk_res["comparison"].set_index("model")
    for lbl, scores, col in [
        ("Gradient Boosted Trees", risk_res["p_gbt_test"], PALETTE["primary"]),
        ("L2 Logistic Scorecard", risk_res["p_lr_test"], PALETTE["secondary"]),
        ("WOE Logistic Scorecard", risk_res["p_woe_test"], PALETTE["accent"]),
    ]:
        fpr, tpr = _roc_curve_pts(y_t, scores)
        auc = comp.loc[lbl, "test_roc_auc"]
        ks = comp.loc[lbl, "ks_statistic"]
        ax1.plot(fpr, tpr, linewidth=2.2, color=col, label=f"{lbl} (AUC={auc:.3f}, KS={ks:.3f})")

    ax1.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.2, label="Random Baseline")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("3-Model ROC Comparison (Held-Out Test Set)")
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white")
    ax1.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    cal = risk_res["calibration"]
    ax2.plot([0, cal["actual_rate"].max() * 1.1], [0, cal["actual_rate"].max() * 1.1], "--", color="#94A3B8", label="Perfect Calibration")
    ax2.plot(cal["mean_pred"], cal["actual_rate"], marker="o", linewidth=2.3, color=PALETTE["success"], markersize=6.5, label=f"{risk_res['summary']['best_model']}")
    ax2.set_xlabel("Mean Predicted PD")
    ax2.set_ylabel("Observed Default Rate")
    ax2.set_title("Probability Calibration Plot (10 Risk Deciles)")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    ax2.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Credit Risk PD Model Validation & Calibration", fontsize=14, fontweight="bold", color=PALETTE["primary"], y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_profit_cutoff_optimizer(cutoff_df: pd.DataFrame, summary: dict[str, Any], out_path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(10.5, 4.9))
    c = cutoff_df["pd_cutoff"]
    prof_cr = cutoff_df["net_profit"] / 1e7

    ax1.plot(c, prof_cr, color=PALETTE["primary"], linewidth=2.6, label="Expected Net Profit (₹ Cr)")
    opt_c = summary["optimal_pd_cutoff"]
    opt_p = summary["optimal_policy_profit"] / 1e7
    ax1.axvline(opt_c, color=PALETTE["danger"], linestyle="--", linewidth=1.6, label=f"Optimal Cutoff (PD ≤ {opt_c:.2f})")
    ax1.scatter([opt_c], [opt_p], color=PALETTE["danger"], s=75, zorder=5)
    ax1.annotate(
        f"Max Profit: ₹{opt_p:.2f} Cr\n({summary['optimal_approval_rate_pct']:.1f}% approved)",
        xy=(opt_c, opt_p),
        xytext=(opt_c + 0.08, opt_p - (prof_cr.max() - prof_cr.min()) * 0.24),
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["primary"],
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": PALETTE["danger"], "lw": 1.3},
    )
    ax1.set_xlabel("Maximum Approved PD Cutoff")
    ax1.set_ylabel("Risk-Adjusted Net Profit (₹ Cr)", color=PALETTE["primary"], fontweight="bold")
    ax1.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.spines["top"].set_visible(False)

    ax2 = ax1.twinx()
    ax2.plot(c, cutoff_df["approval_rate_pct"], color=PALETTE["success"], linestyle="-.", linewidth=2.0, label="Approval Rate (%)")
    ax2.set_ylabel("Portfolio Approval Rate (%)", color=PALETTE["success"], fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, facecolor="white")
    ax1.set_title("Cost-Optimal Credit Approval Threshold Optimization", pad=14, color=PALETTE["primary"])
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_macro_stress_tests(stress_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.arange(len(stress_df))
    colors = [PALETTE["success"], PALETTE["accent"], PALETTE["danger"]]

    b1 = ax1.bar(x, stress_df["expected_loss"] / 1e7, color=colors, width=0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stress_df["scenario"], fontweight="bold")
    ax1.set_ylabel("Expected Loss (₹ Cr)")
    ax1.set_title("Stressed Expected Loss (EL = PD × LGD × EAD)")
    ax1.set_ylim(0, (stress_df["expected_loss"].max() / 1e7) * 1.25)
    ax1.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for b, el, er in zip(b1, stress_df["expected_loss"], stress_df["el_rate_pct"]):
        ax1.text(b.get_x() + b.get_width() / 2, el / 1e7 + (stress_df["expected_loss"].max() / 1e7) * 0.03, f"₹{el/1e7:.1f}Cr\n({er:.1f}%)", ha="center", fontsize=8.8, fontweight="bold")

    prof_cr = stress_df["net_profit"] / 1e7
    p_cols = [PALETTE["primary"] if p >= 0 else PALETTE["danger"] for p in prof_cr]
    b2 = ax2.bar(x, prof_cr, color=p_cols, width=0.55)
    ax2.axhline(0, color="#334155", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(stress_df["scenario"], fontweight="bold")
    ax2.set_ylabel("Portfolio Net Profit (₹ Cr)")
    ax2.set_title("Net Profit Resilience Under Macro Shocks")
    ax2.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    span = max(float(prof_cr.max()) - min(0.0, float(prof_cr.min())), 10.0)
    y_lo = min(0.0, float(prof_cr.min())) - span * 0.22
    y_hi = max(0.0, float(prof_cr.max())) + span * 0.22
    ax2.set_ylim(y_lo, y_hi)
    pad = span * 0.04
    for b, val in zip(b2, prof_cr):
        va = "bottom" if val >= 0 else "top"
        y_pos = val + pad if val >= 0 else val - pad
        lbl = f"₹{val:.1f}Cr" if val >= 0 else f"-₹{abs(val):.1f}Cr"
        ax2.text(b.get_x() + b.get_width() / 2, y_pos, lbl, ha="center", va=va, fontsize=9, fontweight="bold")

    fig.suptitle("Basel-Style Macroeconomic Stress Testing Scenarios", fontsize=14, fontweight="bold", color=PALETTE["primary"], y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_purpose_and_loss(purpose_df: pd.DataFrame, out_path: Path) -> None:
    d = purpose_df.sort_values("expected_loss_rate_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    colors = [PALETTE["success"] if c == "Secured" else PALETTE["danger"] for c in d["collateral_type"]]
    bars = ax.barh(d["loan_purpose"], d["expected_loss_rate_pct"], color=colors, height=0.6)
    for b, lr, dr, lgd in zip(bars, d["expected_loss_rate_pct"], d["default_rate_pct"], d["avg_lgd_pct"]):
        ax.text(lr + 0.25, b.get_y() + b.get_height() / 2, f"{lr:.1f}% EL (PD={dr:.1f}%, LGD={lgd:.0f}%)", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, d["expected_loss_rate_pct"].max() * 1.48)
    ax.set_xlabel("Realized Loss Rate (% of Exposure)")
    ax.set_title("Loss Rate Breakdown by Loan Purpose (Green = Secured, Red = Unsecured)", pad=12, color=PALETTE["primary"])
    ax.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_roll_rate_heatmap(roll_df: pd.DataFrame, out_path: Path) -> None:
    order = ["Current", "1-29 DPD", "30-59 DPD", "60-89 DPD", "90+ DPD"]
    piv = roll_df.pivot(index="from_bucket", columns="to_bucket", values="roll_rate_pct").fillna(0.0)
    piv = piv.reindex(index=[o for o in order if o in piv.index], columns=[o for o in order if o in piv.columns])
    mat = piv.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    im = ax.imshow(mat, cmap=plt.cm.YlOrRd, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=20, ha="right", fontweight="bold")
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels(piv.index, fontweight="bold")
    ax.set_xlabel("Next Month Status (t + 1)")
    ax.set_ylabel("Current Month Status (t)")
    ax.set_title("Monthly Delinquency Roll-Rate Transition Matrix (%)", pad=14, color=PALETTE["primary"])

    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            txt_col = "white" if v >= 52 else "#1E293B"
            ax.text(c, r, f"{v:.1f}%", ha="center", va="center", color=txt_col, fontsize=9, fontweight="bold")

    fig.colorbar(im, ax=ax, shrink=0.85, label="Transition Probability (%)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _img_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _df_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    sub = df.head(max_rows)
    th = "".join(f"<th>{html.escape(str(c).replace('_', ' ').title())}</th>" for c in sub.columns)
    trs = []
    for row in sub.itertuples(index=False):
        tds = "".join(f"<td>{html.escape(str(v))}</td>" for v in row)
        trs.append(f"<tr>{tds}</tr>")
    return f"<div class='table-wrap'><table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"


def build_html_dashboard(
    sql_res: dict[str, pd.DataFrame],
    woe_res: dict[str, Any],
    risk_res: dict[str, Any],
    etl_report: dict[str, Any],
) -> Path:
    s = risk_res["summary"]
    imgs = {
        k: _img_b64(FIGURES_DIR / f"{k}.png")
        for k in [
            "01_grade_risk_pricing",
            "02_vintage_curves",
            "03_woe_iv_ranking",
            "04_roc_and_calibration",
            "05_profit_cutoff_optimizer",
            "06_macro_stress_tests",
            "07_purpose_loss_breakdown",
            "08_roll_rate_matrix",
        ]
    }
    sim_json = json.dumps(risk_res["simulator"])

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Credit Risk & Loan Default Analytics Engine</title>
<style>
  :root {{
    --primary: #0F2942; --secondary: #1D6FA5; --accent: #E69F00;
    --success: #00897B; --danger: #C62828; --bg: #F3F6FA;
    --card: #FFFFFF; --text: #1E293B; --muted: #64748B; --border: #E2E8F0;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ background: linear-gradient(135deg, #0F2942 0%, #1D6FA5 100%); color: white; padding: 26px 34px 20px; }}
  header h1 {{ margin: 0 0 6px; font-size: 23px; }}
  header p {{ margin: 0; opacity: 0.9; font-size: 13.5px; }}
  .tabs {{ display: flex; gap: 4px; padding: 0 30px; background: white; border-bottom: 1px solid var(--border); flex-wrap: wrap; }}
  .tab-btn {{ background: none; border: none; padding: 13px 15px; font-size: 13.5px; font-weight: 600; color: var(--muted); cursor: pointer; border-bottom: 3px solid transparent; }}
  .tab-btn:hover {{ color: var(--primary); }}
  .tab-btn.active {{ color: var(--primary); border-bottom-color: var(--accent); }}
  main {{ max-width: 1300px; margin: 22px auto; padding: 0 22px 48px; }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-bottom: 22px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  .kpi .label {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); font-weight: 700; }}
  .kpi .value {{ font-size: 23px; font-weight: 800; color: var(--primary); margin: 6px 0 3px; }}
  .kpi .sub {{ font-size: 12px; color: var(--success); font-weight: 600; }}
  .kpi .sub.warn {{ color: var(--danger); }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px 22px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  .card h2 {{ margin: 0 0 12px; font-size: 16.5px; color: var(--primary); }}
  .chart-img {{ width: 100%; height: auto; border-radius: 6px; display: block; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  @media (max-width: 900px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.8px; }}
  th {{ background: #F1F5F9; color: var(--primary); text-align: left; padding: 9px 11px; border-bottom: 2px solid var(--border); white-space: nowrap; }}
  td {{ padding: 8px 11px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  tr:hover td {{ background: #F8FAFC; }}
  .sim-grid {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 22px; }}
  @media (max-width: 860px) {{ .sim-grid {{ grid-template-columns: 1fr; }} }}
  .control {{ margin-bottom: 14px; }}
  .control label {{ display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; margin-bottom: 4px; color: var(--primary); }}
  .control input[type="range"] {{ width: 100%; accent-color: var(--secondary); }}
  .control select {{ width: 100%; padding: 7px 10px; border: 1px solid #CBD5E1; border-radius: 6px; font-size: 13px; }}
  .sim-output {{ background: #F8FAFC; border: 2px solid var(--border); border-radius: 12px; padding: 22px; text-align: center; }}
  .decision-badge {{ display: inline-block; padding: 8px 20px; border-radius: 99px; font-size: 16px; font-weight: 800; letter-spacing: 0.4px; margin: 10px 0 14px; }}
  .d-approve {{ background: #DCFCE7; color: #166534; }}
  .d-review {{ background: #FEF3C7; color: #92400E; }}
  .d-decline {{ background: #FEE2E2; color: #991B1B; }}
  .sim-metrics {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 14px; text-align: left; }}
  .sim-box {{ background: white; border: 1px solid var(--border); border-radius: 8px; padding: 12px; }}
  .sim-box .k {{ font-size: 11px; color: var(--muted); text-transform: uppercase; font-weight: 700; }}
  .sim-box .v {{ font-size: 19px; font-weight: 800; color: var(--primary); margin-top: 3px; }}
  footer {{ text-align: center; padding: 18px; color: var(--muted); font-size: 12px; }}
</style>
</head>
<body>
<header>
  <h1>Credit Risk, Underwriting &amp; Loan Default Analytics Engine</h1>
  <p>15,000 Retail Loans &middot; 180,000 Monthly Repayment Records &middot; WOE/IV Scorecard &middot; 3-Model PD Benchmark &middot; Basel Stress Testing &middot; Live Simulator</p>
</header>

<nav class="tabs">
  <button class="tab-btn active" onclick="showTab('overview', this)">Executive Overview</button>
  <button class="tab-btn" onclick="showTab('simulator', this)">Live Risk Simulator</button>
  <button class="tab-btn" onclick="showTab('models', this)">3-Model Benchmark</button>
  <button class="tab-btn" onclick="showTab('cutoff', this)">Profit Optimization</button>
  <button class="tab-btn" onclick="showTab('stress', this)">Macro Stress Tests</button>
  <button class="tab-btn" onclick="showTab('vintage', this)">Vintage &amp; Roll-Rates</button>
  <button class="tab-btn" onclick="showTab('fairness', this)">Fairness &amp; ETL Audit</button>
</nav>

<main>
  <!-- OVERVIEW -->
  <section id="overview" class="panel active">
    <div class="kpi-grid">
      <div class="kpi"><div class="label">Total Portfolio Exposure</div><div class="value">{_inr_short(s['total_exposure'])}</div><div class="sub">{s['portfolio_loans']:,} retail loans</div></div>
      <div class="kpi"><div class="label">Portfolio Default Rate</div><div class="value">{s['portfolio_default_rate_pct']:.1f}%</div><div class="sub warn">Realized Loss: {_inr_short(s['total_realized_loss'])}</div></div>
      <div class="kpi"><div class="label">Champion PD Model</div><div class="value" style="font-size:16px;padding-top:6px;">{html.escape(s['best_model'])}</div><div class="sub">AUC: {s['test_roc_auc']:.3f} | KS: {s['test_ks']:.3f} | Gini: {s['test_gini']:.3f}</div></div>
      <div class="kpi"><div class="label">Optimal Cutoff Profit</div><div class="value">{_inr_short(s['optimal_policy_profit'])}</div><div class="sub">+{_inr_short(s['profit_uplift'])} vs. Status Quo</div></div>
      <div class="kpi"><div class="label">Optimal Approval Rate</div><div class="value">{s['optimal_approval_rate_pct']:.1f}%</div><div class="sub">PD ≤ {s['optimal_pd_cutoff']:.2f} (NPA: {s['optimal_npa_pct']:.1f}%)</div></div>
    </div>
    <div class="card">
      <h2>Default Rate &amp; Risk-Based APR by Initial Credit Grade</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['01_grade_risk_pricing']}" />
    </div>
    <div class="card">
      <h2>Expected Loss Rate Breakdown by Loan Purpose</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['07_purpose_loss_breakdown']}" />
    </div>
  </section>

  <!-- LIVE SIMULATOR -->
  <section id="simulator" class="panel">
    <div class="card">
      <h2>Interactive Loan Underwriting &amp; Risk Decision Simulator</h2>
      <p style="color:#64748B;font-size:13.5px;margin-top:-6px;">Powered directly by the trained L2 Logistic Scorecard weights exported from <code>src/risk_model.py</code>. Adjust applicant parameters to see live PD, Expected Loss, Risk Grade &amp; Decision.</p>
      <div class="sim-grid">
        <div>
          <div class="control"><label>Credit Score <span id="lbl_score">690</span></label><input id="in_score" type="range" min="480" max="860" value="690" oninput="scoreLoan()" /></div>
          <div class="control"><label>Credit Utilization (%) <span id="lbl_util">42%</span></label><input id="in_util" type="range" min="5" max="100" value="42" oninput="scoreLoan()" /></div>
          <div class="control"><label>Debt-to-Income Ratio (%) <span id="lbl_dti">36%</span></label><input id="in_dti" type="range" min="8" max="80" value="36" oninput="scoreLoan()" /></div>
          <div class="control"><label>Loan Amount (₹) <span id="lbl_amt">₹4,50,000</span></label><input id="in_amt" type="range" min="50000" max="2500000" step="25000" value="450000" oninput="scoreLoan()" /></div>
          <div class="control"><label>Annual Income (₹) <span id="lbl_inc">₹9,00,000</span></label><input id="in_inc" type="range" min="250000" max="5000000" step="50000" value="900000" oninput="scoreLoan()" /></div>
          <div class="grid-2">
            <div class="control"><label>Delinquencies (24m) <span id="lbl_del">0</span></label><input id="in_del" type="range" min="0" max="6" value="0" oninput="scoreLoan()" /></div>
            <div class="control"><label>Inquiries (6m) <span id="lbl_inq">1</span></label><input id="in_inq" type="range" min="0" max="8" value="1" oninput="scoreLoan()" /></div>
          </div>
          <div class="grid-2">
            <div class="control"><label>Employment Years <span id="lbl_emp">5.0</span></label><input id="in_emp" type="range" min="0.5" max="25" step="0.5" value="5" oninput="scoreLoan()" /></div>
            <div class="control"><label>Collateral</label><select id="in_sec" onchange="scoreLoan()"><option value="0">Unsecured (Personal/Biz)</option><option value="1">Secured (Auto/Home)</option></select></div>
          </div>
          <div class="grid-2">
            <div class="control"><label>Employment Type</label><select id="in_etype" onchange="scoreLoan()"><option value="Salaried">Salaried</option><option value="Self-Employed">Self-Employed</option><option value="Business Owner">Business Owner</option><option value="Gig">Gig / Contract</option></select></div>
            <div class="control"><label>Purpose / Region</label><select id="in_biz" onchange="scoreLoan()"><option value="0">Personal / Auto / Home</option><option value="1">Small Business</option></select></div>
          </div>
        </div>
        <div class="sim-output">
          <div style="font-size:12px;color:#64748B;text-transform:uppercase;font-weight:700;">Underwriting Decision</div>
          <div id="out_decision" class="decision-badge d-approve">AUTO-APPROVE</div>
          <div style="font-size:14px;color:#334155;">Predicted Probability of Default (PD)</div>
          <div id="out_pd" style="font-size:44px;font-weight:900;color:#0F2942;margin:6px 0;">--%</div>
          <div id="out_grade" style="font-weight:700;font-size:15px;color:#1D6FA5;">Risk Grade: --</div>
          <div class="sim-metrics">
            <div class="sim-box"><div class="k">Expected Loss (EL)</div><div class="v" id="out_el">₹0</div></div>
            <div class="sim-box"><div class="k">Assumed LGD</div><div class="v" id="out_lgd">76%</div></div>
            <div class="sim-box"><div class="k">Suggested APR</div><div class="v" id="out_apr">--%</div></div>
            <div class="sim-box"><div class="k">Loan-to-Income</div><div class="v" id="out_lti">0.50x</div></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- MODELS -->
  <section id="models" class="panel">
    <div class="card">
      <h2>3-Model ROC Comparison &amp; Calibration Diagnostics</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['04_roc_and_calibration']}" />
    </div>
    <div class="card">
      <h2>Model Benchmark Scorecard (Held-Out 25% Test Set)</h2>
      {_df_table(risk_res['comparison'])}
    </div>
    <div class="card">
      <h2>Weight of Evidence / Information Value (IV) Feature Screening</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['03_woe_iv_ranking']}" />
    </div>
  </section>

  <!-- PROFIT OPTIMIZATION -->
  <section id="cutoff" class="panel">
    <div class="card">
      <h2>Cost-Optimal Approval Threshold Sweep</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['05_profit_cutoff_optimizer']}" />
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Credit Score Band Matrix</h2>
        {_df_table(sql_res['score_band_matrix'])}
      </div>
      <div class="card">
        <h2>L2 Logistic Standardized Drivers</h2>
        {_df_table(risk_res['coefficients'])}
      </div>
    </div>
  </section>

  <!-- STRESS TESTS -->
  <section id="stress" class="panel">
    <div class="card">
      <h2>Macroeconomic Stress Testing (Base / Mild / Severe Recession)</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['06_macro_stress_tests']}" />
    </div>
    <div class="card">
      <h2>Stress Scenario Summary Table</h2>
      {_df_table(risk_res['stress_df'])}
    </div>
  </section>

  <!-- VINTAGE & ROLL RATES -->
  <section id="vintage" class="panel">
    <div class="card">
      <h2>Origination Vintage Delinquency Curves</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['02_vintage_curves']}" />
    </div>
    <div class="card">
      <h2>Monthly Delinquency Roll-Rate Matrix (Markov Transition)</h2>
      <img class="chart-img" src="data:image/png;base64,{imgs['08_roll_rate_matrix']}" />
    </div>
  </section>

  <!-- FAIRNESS & ETL -->
  <section id="fairness" class="panel">
    <div class="card">
      <h2>Disparate Impact &amp; Responsible Lending Fairness Audit</h2>
      {_df_table(risk_res['fairness_df'])}
      <p style="font-size:12.5px;color:#64748B;margin-top:8px;">Under standard banking 80% rule heuristics, a Disparate Impact Ratio &lt; 0.80 warrants underwriting feature review.</p>
    </div>
    <div class="card">
      <h2>ETL Remediation &amp; Warehouse Integrity</h2>
      <div class="grid-2">
        <ul>{''.join(f'<li><strong>{html.escape(k.replace("_", " ").title())}:</strong> {v}</li>' for k, v in etl_report['cleaning_audit'].items())}</ul>
        <ul>{''.join(f'<li><strong>{html.escape(k.replace("_", " ").title())}:</strong> {v:,}</li>' for k, v in etl_report['warehouse_integrity'].items())}</ul>
      </div>
    </div>
    <div class="card">
      <h2>Regional Portfolio Exposure</h2>
      {_df_table(sql_res['regional_credit_exposure'])}
    </div>
  </section>
</main>

<footer>Generated automatically by <code>run_pipeline.py</code> &middot; Credit Risk &amp; Loan Default Analytics Engine</footer>

<script>
const SIM = {sim_json};
function fmtINR(v) {{
  return '₹' + Math.round(v).toLocaleString('en-IN');
}}
function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
function scoreLoan() {{
  const score = parseFloat(document.getElementById('in_score').value);
  const util = parseFloat(document.getElementById('in_util').value) / 100.0;
  const dti = parseFloat(document.getElementById('in_dti').value) / 100.0;
  const amt = parseFloat(document.getElementById('in_amt').value);
  const inc = parseFloat(document.getElementById('in_inc').value);
  const del = parseFloat(document.getElementById('in_del').value);
  const inq = parseFloat(document.getElementById('in_inq').value);
  const emp = parseFloat(document.getElementById('in_emp').value);
  const isSec = parseFloat(document.getElementById('in_sec').value);
  const etype = document.getElementById('in_etype').value;
  const isBiz = parseFloat(document.getElementById('in_biz').value);
  const lti = amt / inc;

  document.getElementById('lbl_score').textContent = score;
  document.getElementById('lbl_util').textContent = Math.round(util * 100) + '%';
  document.getElementById('lbl_dti').textContent = Math.round(dti * 100) + '%';
  document.getElementById('lbl_amt').textContent = fmtINR(amt);
  document.getElementById('lbl_inc').textContent = fmtINR(inc);
  document.getElementById('lbl_del').textContent = del;
  document.getElementById('lbl_inq').textContent = inq;
  document.getElementById('lbl_emp').textContent = emp.toFixed(1);

  const rawMap = {{
    credit_score: score, credit_utilization: util, dti_ratio: dti,
    delinquencies_24m: del, inquiries_6m: inq, lti_ratio: lti,
    log_income: Math.log(inc), employment_years: emp, is_secured: isSec,
    is_gig: etype === 'Gig' ? 1 : 0, is_salaried: etype === 'Salaried' ? 1 : 0,
    is_small_biz: isBiz, is_east: 0
  }};
  let z = SIM.intercept;
  for (let i = 0; i < SIM.features.length; i++) {{
    const x = rawMap[SIM.features[i]];
    z += SIM.weights[i] * ((x - SIM.means[i]) / SIM.stds[i]);
  }}
  const pd = 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, z))));
  const lgd = isSec === 1 ? (1 - SIM.recovery_secured) : (1 - SIM.recovery_unsecured);
  const el = pd * lgd * (amt * 0.72);
  const apr = Math.min(32, (SIM.cost_of_funds + 0.025 + pd * lgd * 0.95) * 100);

  let grade = 'E';
  if (pd <= 0.08) grade = 'A';
  else if (pd <= 0.16) grade = 'B';
  else if (pd <= 0.28) grade = 'C';
  else if (pd <= 0.45) grade = 'D';

  const badge = document.getElementById('out_decision');
  if (pd <= SIM.optimal_cutoff * 0.78) {{
    badge.textContent = 'AUTO-APPROVE'; badge.className = 'decision-badge d-approve';
  }} else if (pd <= SIM.optimal_cutoff) {{
    badge.textContent = 'MANUAL REVIEW'; badge.className = 'decision-badge d-review';
  }} else {{
    badge.textContent = 'DECLINE'; badge.className = 'decision-badge d-decline';
  }}

  document.getElementById('out_pd').textContent = (pd * 100).toFixed(1) + '%';
  document.getElementById('out_grade').textContent = 'Risk Grade: ' + grade;
  document.getElementById('out_el').textContent = fmtINR(el);
  document.getElementById('out_lgd').textContent = Math.round(lgd * 100) + '%';
  document.getElementById('out_apr').textContent = apr.toFixed(1) + '%';
  document.getElementById('out_lti').textContent = lti.toFixed(2) + 'x';
}}
scoreLoan();
</script>
</body>
</html>
"""
    DASHBOARD_HTML_PATH.write_text(html_doc, encoding="utf-8")
    return DASHBOARD_HTML_PATH


def generate_all_visuals(
    sql_res: dict[str, pd.DataFrame],
    woe_res: dict[str, Any],
    risk_res: dict[str, Any],
    etl_report: dict[str, Any],
) -> list[Path]:
    ensure_directories()
    paths = [
        FIGURES_DIR / "01_grade_risk_pricing.png",
        FIGURES_DIR / "02_vintage_curves.png",
        FIGURES_DIR / "03_woe_iv_ranking.png",
        FIGURES_DIR / "04_roc_and_calibration.png",
        FIGURES_DIR / "05_profit_cutoff_optimizer.png",
        FIGURES_DIR / "06_macro_stress_tests.png",
        FIGURES_DIR / "07_purpose_loss_breakdown.png",
        FIGURES_DIR / "08_roll_rate_matrix.png",
    ]
    plot_grade_risk_and_pricing(sql_res["portfolio_by_grade"], paths[0])
    plot_vintage_curves(sql_res["vintage_default_curves"], paths[1])
    plot_woe_iv_ranking(woe_res["iv_summary"], paths[2])
    plot_roc_and_calibration(risk_res, paths[3])
    plot_profit_cutoff_optimizer(risk_res["cutoff_df"], risk_res["summary"], paths[4])
    plot_macro_stress_tests(risk_res["stress_df"], paths[5])
    plot_purpose_and_loss(sql_res["risk_by_loan_purpose"], paths[6])
    plot_roll_rate_heatmap(sql_res["roll_rate_matrix"], paths[7])
    dash = build_html_dashboard(sql_res, woe_res, risk_res, etl_report)
    paths.append(dash)
    return paths
