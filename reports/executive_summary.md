# Executive Risk Summary — Credit Risk & Loan Default Analytics Engine

*Generated automatically by `run_pipeline.py` using SQLite warehouse analytics, WOE/IV scorecards, 3-model PD benchmarking, Basel Expected Loss (`EL = PD × LGD × EAD`), and macroeconomic stress testing.*

---

## Portfolio Headline KPIs

| Metric | Value |
| :--- | :--- |
| **Total Loans Modeled** | 15,000 (180,000 monthly repayment rows) |
| **Total Portfolio Exposure** | ₹888.73 Cr |
| **Overall Default Rate** | 24.47% |
| **Total Realized Credit Loss** | ₹109.80 Cr |
| **Champion PD Model** | **L2 Logistic Scorecard** (AUC `0.9245`, Gini `0.8489`, KS `0.6967`) |
| **Optimal Approval Cutoff** | PD ≤ `0.24` (67.0% approved, NPA `5.6%`) |
| **Risk-Adjusted Profit Uplift** | **+₹75.48 Cr** (-₹49.06 Cr → ₹26.42 Cr) |

---

## 3-Model PD Benchmark (Held-Out 25% Test Set)

| Model | ROC-AUC | Gini | KS Stat | Brier Score | Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| L2 Logistic Scorecard | 0.9245 | 0.8489 | 0.6967 | 0.0871 | 0.2868 |
| Gradient Boosted Trees | 0.9214 | 0.8428 | 0.6875 | 0.0915 | 0.3005 |
| WOE Logistic Scorecard | 0.9127 | 0.8255 | 0.6731 | 0.0948 | 0.3098 |

---

## Key Risk Findings

1. **Strong Grade Separation:** Grade **A** defaults at **1.73%** (avg APR `10.71%`), while Grade **E** defaults at **84.33%** (avg APR `25.55%`).
2. **Top Predictive Signals (Information Value):** Top 3 bureau/underwriting drivers are **`credit_score`** (IV `2.0658`), **`credit_utilization`** (IV `1.4649`), and **`dti_ratio`** (IV `0.9626`).
3. **Collateral Protection Effect:** Lowest loss rate is **Home Improvement** (`Secured`, **4.68%** EL) vs. highest loss rate **Small Business** (`Unsecured`, **22.48%** EL).
4. **Macroeconomic Stress Testing:**
   - **Base Case:** Expected Loss ₹108.13 Cr (`12.17%` of exposure) | Net Profit -₹48.84 Cr
   - **Severe Recession:** Expected Loss surges to **₹197.90 Cr** (`22.27%` of exposure) | Net Profit shifts to **-₹178.26 Cr**
5. **Profit Optimization:** Tightening underwriting to PD ≤ `0.24` cuts unprofitable tail defaults and generates **+₹75.48 Cr** in incremental net risk-adjusted profit.

---

## ETL Data Quality Audit

- Duplicate loans removed: **75**
- Null `annual_income` imputed (by employment median): **30**
- Null `credit_utilization` imputed: **35**
- Impossible credit scores (`>900` / `<300`) capped: **3**
- Region text casing standardized: **60**
- Warehouse integrity: **0** foreign-key violations across **15,000** loans & **180,000** monthly payment rows.

---

## Recommended Underwriting Actions

1. **Deploy optimal PD cutoff (`0.24`):** Route applications above 78% of cutoff to manual underwriting and auto-decline high-PD unsecured applicants.
2. **Require collateral / co-signer on high-LGD Small Business loans:** Mitigate severe unsecured loss severity (`LGD ≈ 76%`).
3. **Introduce utilization cliff controls:** Flag applicants with `credit_utilization > 78%` combined with `DTI > 48%` for reduced ticket sizes.
4. **Maintain stress-test capital buffers:** Reserve additional provision coverage against a potential 1.9x PD surge in severe macro downturns.
