"""Optional interactive Streamlit dashboard with live Loan Risk Simulator.

Run after installing optional dependencies:
    pip install streamlit plotly
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PROCESSED_DIR  # noqa: E402

st.set_page_config(page_title="Credit Risk Analytics Engine", layout="wide")


@st.cache_data
def load_data() -> dict:
    return {
        "summary": json.loads((PROCESSED_DIR / "risk_summary.json").read_text(encoding="utf-8")),
        "sim": json.loads((PROCESSED_DIR / "simulator_weights.json").read_text(encoding="utf-8")),
        "comp": pd.read_csv(PROCESSED_DIR / "model_comparison.csv"),
        "iv": pd.read_csv(PROCESSED_DIR / "iv_summary.csv"),
        "stress": pd.read_csv(PROCESSED_DIR / "macro_stress_tests.csv"),
        "cutoff": pd.read_csv(PROCESSED_DIR / "cutoff_optimization.csv"),
        "fair": pd.read_csv(PROCESSED_DIR / "fairness_audit.csv"),
        "grade": pd.read_csv(PROCESSED_DIR / "sql_portfolio_by_grade.csv"),
    }


if not (PROCESSED_DIR / "risk_summary.json").exists():
    st.error("Run `python run_pipeline.py` first to generate artifacts.")
    st.stop()

d = load_data()
s = d["summary"]
sim = d["sim"]

st.title("Credit Risk, Underwriting & Loan Default Analytics Engine")
st.caption("15,000 Loans · 180,000 Repayment Rows · WOE/IV · 3-Model PD Benchmark · Basel Stress Tests")

t1, t2, t3, t4 = st.tabs(["Overview", "Live Risk Simulator", "Models & IV", "Stress Tests & Fairness"])

with t1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Exposure", f"₹{s['total_exposure']/1e7:.2f} Cr")
    c2.metric("Default Rate", f"{s['portfolio_default_rate_pct']:.1f}%")
    c3.metric("Champion AUC", f"{s['test_roc_auc']:.3f}", f"KS {s['test_ks']:.3f}")
    c4.metric("Optimal Profit Uplift", f"+₹{s['profit_uplift']/1e5:.1f} L")
    st.plotly_chart(px.bar(d["grade"], x="initial_grade", y="default_rate_pct", color="avg_apr_pct", title="Default Rate vs. APR by Grade"), use_container_width=True)
    st.plotly_chart(px.line(d["cutoff"], x="pd_cutoff", y="net_profit", title="Cost-Optimal PD Cutoff Curve"), use_container_width=True)

with t2:
    st.subheader("Interactive Underwriting Decision Simulator")
    col_l, col_r = st.columns([1.2, 1])
    with col_l:
        score = st.slider("Credit Score", 480, 860, 690)
        util = st.slider("Credit Utilization (%)", 5, 100, 42) / 100.0
        dti = st.slider("Debt-to-Income (%)", 8, 80, 36) / 100.0
        amt = st.slider("Loan Amount (₹)", 50000, 2500000, 450000, step=25000)
        inc = st.slider("Annual Income (₹)", 250000, 5000000, 900000, step=50000)
        delinq = st.slider("Delinquencies (24m)", 0, 6, 0)
        inq = st.slider("Inquiries (6m)", 0, 8, 1)
        emp = st.slider("Employment Years", 0.5, 25.0, 5.0, step=0.5)
        is_sec = 1 if st.selectbox("Collateral", ["Unsecured", "Secured"]) == "Secured" else 0
        etype = st.selectbox("Employment Type", ["Salaried", "Self-Employed", "Business Owner", "Gig / Contract"])
        is_biz = 1 if st.checkbox("Small Business Loan") else 0

    raw = {
        "credit_score": score, "credit_utilization": util, "dti_ratio": dti,
        "delinquencies_24m": delinq, "inquiries_6m": inq, "lti_ratio": amt / inc,
        "log_income": math.log(inc), "employment_years": emp, "is_secured": is_sec,
        "is_gig": 1 if etype == "Gig / Contract" else 0, "is_salaried": 1 if etype == "Salaried" else 0,
        "is_small_biz": is_biz, "is_east": 0,
    }
    z = sim["intercept"] + sum(w * ((raw[f] - m) / sd) for f, w, m, sd in zip(sim["features"], sim["weights"], sim["means"], sim["stds"]))
    pd_val = 1.0 / (1.0 + math.exp(-max(-30, min(30, z))))
    lgd = 1 - (sim["recovery_secured"] if is_sec else sim["recovery_unsecured"])
    el = pd_val * lgd * amt * 0.72
    decision = "AUTO-APPROVE" if pd_val <= sim["optimal_cutoff"] * 0.78 else ("MANUAL REVIEW" if pd_val <= sim["optimal_cutoff"] else "DECLINE")

    with col_r:
        st.metric("Decision", decision)
        st.metric("Predicted PD", f"{pd_val*100:.1f}%")
        st.metric("Expected Loss (EL)", f"₹{el:,.0f}")
        st.metric("Assumed LGD", f"{lgd*100:.0f}%")

with t3:
    st.dataframe(d["comp"], use_container_width=True)
    st.plotly_chart(px.bar(d["iv"].sort_values("iv"), x="iv", y="feature", orientation="h", color="strength", title="Information Value (IV) Ranking"), use_container_width=True)

with t4:
    st.plotly_chart(px.bar(d["stress"], x="scenario", y=["expected_loss", "net_profit"], barmode="group", title="Macroeconomic Stress Test Impact"), use_container_width=True)
    st.dataframe(d["fair"], use_container_width=True)
