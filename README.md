# Credit Risk, Underwriting & Loan Default Analytics Engine

A flagship **Banking / FinTech Risk Analytics** project simulating a retail lending portfolio of **15,000 loans** and **180,000 monthly repayment records** across 11 quarterly vintages. Built to mirror real-world credit underwriting and Basel-style risk management end-to-end.

> **Zero heavy dependencies:** Everything — including the **custom pure-NumPy Gradient Boosted Trees (XGBoost-style 2nd-order boosting)**, WOE/IV scorecard, stress-testing suite, interactive simulator dashboard, and 10 unit tests — runs cleanly using only `numpy`, `pandas`, `scipy`, `matplotlib`, and Python's standard library.

---

## Architecture

```mermaid
flowchart LR
    A["Raw Portfolio CSVs<br/>(15k loans, 180k repayments)"] --> B["ETL Pipeline<br/>(Dedupe, Impute, Score Capping)"]
    B --> C["SQLite Warehouse<br/>(4 Normalized Tables, FKs)"]
    C --> D["Banking SQL Suite<br/>(Vintage, Roll-Rates, Grade, EL)"]
    C --> E["WOE / IV Scorecard<br/>(Feature Screening)"]
    C --> F["3-Model PD Benchmark<br/>(L2 LR · WOE LR · NumPy GBT)"]
    F --> G["Expected Loss & Stress Tests<br/>(EL = PD x LGD x EAD)"]
    G --> H["Profit Cutoff Optimizer<br/>& Fairness Audit"]
    D --> I["7-Tab Interactive Dashboard<br/>+ Live JS Risk Simulator"]
    E --> I
    H --> I
```

---

## What Makes This Project Stand Out

| Capability | Description |
| :--- | :--- |
| **Scale & Relational Warehouse** | 15,000 borrowers, 15,000 credit bureau profiles, 15,000 loans, **180,000 monthly DPD repayment rows** loaded into SQLite with strict foreign keys & `CHECK` constraints. |
| **WOE & Information Value (`src/scorecard_woe.py`)** | Authentic banking scorecard feature selection using Laplace-smoothed Weight of Evidence and IV strength bands. |
| **3-Model PD Benchmark (`src/risk_model.py`)** | Compares **L2 Logistic Scorecard** vs. **WOE Logistic Scorecard** vs. **Custom Pure-NumPy Gradient Boosted Decision Trees** on **ROC-AUC, Gini, KS Statistic, Brier Score, Log-Loss & Calibration Curves**. |
| **Expected Loss & Macro Stress Tests** | Computes `EL = PD × LGD × EAD` across secured vs. unsecured portfolios and stress-tests **Base Case, Mild Recession, and Severe Recession** shocks. |
| **Cost-Optimal Approval Cutoff** | Sweeps PD thresholds to maximize risk-adjusted net profit after funding cost, servicing cost, and expected credit losses. |
| **Vintage & Markov Roll-Rates** | Tracks quarterly origination curves (`MOB 3 / 6 / 9 / 12`) including the 2024 Q3–2025 Q1 macro stress wave + monthly delinquency transition matrix (`Current → 1-29 → 30-59 → 60-89 → 90+ DPD`). |
| **Fairness Audit** | Computes Disparate Impact Ratios across age bands and regions under the optimal underwriting policy. |
| **Live Browser Risk Simulator** | Zero-backend interactive simulator embedded directly inside `reports/dashboard.html` using exported scorecard weights — adjust credit score, utilization, DTI, collateral, income, and delinquencies for instant PD, Grade, Expected Loss, APR, and decision. |

---

## Visual Preview

![Default Rate vs. APR by Grade](reports/figures/01_grade_risk_pricing.png)

![3-Model ROC Comparison & Calibration](reports/figures/04_roc_and_calibration.png)

![Macroeconomic Stress Testing](reports/figures/06_macro_stress_tests.png)

![Monthly Delinquency Roll-Rate Matrix](reports/figures/08_roll_rate_matrix.png)

---

## Quickstart

```bash
# 1. Install core dependencies
pip install -r requirements.txt

# 2. Run the full end-to-end credit risk pipeline
python run_pipeline.py

# 3. Run all 10 unit & integration tests
python -m unittest discover -s tests -v

# 4. Open reports/dashboard.html and try the "Live Risk Simulator" tab!
```

*(Optional) Launch the interactive Streamlit web app:*

```bash
streamlit run app/streamlit_app.py
```

---

## Project Structure

```text
credit-risk-analytics-engine/
├── .github/workflows/pipeline.yml   # Automated CI: pipeline + 10 tests
├── app/streamlit_app.py             # Optional Streamlit + Plotly underwriting app
├── reports/
│   ├── figures/                     # 8 publication-quality PNG charts
│   ├── dashboard.html               # 7-tab Interactive Dashboard + Live JS Simulator
│   └── executive_summary.md         # Auto-generated executive risk memo
├── sql/
│   ├── schema.sql                   # Normalized banking schema + indexes
│   └── risk_queries.sql             # 7 banking SQL analytics queries
├── src/
│   ├── config.py
│   ├── generate_data.py             # 15k loans + 180k repayment rows + defects
│   ├── etl_pipeline.py              # Cleaning, imputation, score capping, SQLite load
│   ├── sql_analytics.py
│   ├── scorecard_woe.py             # WOE/IV feature screening
│   ├── risk_model.py                # 3 PD models + EL + Stress Tests + Fairness + Optimizer
│   ├── visualization.py             # 8 charts + HTML dashboard + JS simulator
│   └── report_builder.py
├── tests/test_pipeline.py           # 10 unit & integration checks
├── requirements.txt
└── run_pipeline.py
```

See [reports/executive_summary.md](reports/executive_summary.md) for the live quantitative results and policy recommendations.

## License

MIT
