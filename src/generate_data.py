"""Generate a large, realistic retail lending portfolio (15,000 loans + ~180k repayment rows).

Simulates authentic banking credit dynamics:
- Correlated borrower income, employment stability, credit score, utilization & delinquencies
- Secured vs. unsecured loans with realistic recovery rates (LGD) and APR pricing
- Macroeconomic vintage drift (mild credit tightening / stress wave in 2024 Q3–2025 Q1)
- 12-month repayment/delinquency roll-rate trajectories (Current -> 1-29 -> 30-59 -> 60-89 -> 90+ DPD)
- Intentional raw data defects (duplicate loans, null income/utilization, casing drift,
  extreme outlier values) for the ETL pipeline to audit and remediate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    N_LOANS,
    RANDOM_SEED,
    RAW_DIR,
    RECOVERY_RATE_SECURED,
    RECOVERY_RATE_UNSECURED,
    ensure_directories,
)


def _compute_emi(principal: np.ndarray, annual_rate: np.ndarray, term_months: np.ndarray) -> np.ndarray:
    r = annual_rate / 12.0
    factor = np.power(1.0 + r, term_months)
    return principal * r * factor / np.maximum(factor - 1.0, 1e-12)


def generate_raw_portfolio() -> dict[str, int]:
    ensure_directories()
    rng = np.random.default_rng(RANDOM_SEED)
    n = N_LOANS

    borrower_ids = [f"BRW-{i:06d}" for i in range(1, n + 1)]
    loan_ids = [f"LN-{i:06d}" for i in range(1, n + 1)]

    # 1. Borrower demographics
    ages = np.clip(np.round(rng.normal(36, 9.5, size=n)), 21, 68).astype(int)
    age_band = pd.cut(
        ages,
        bins=[17, 29, 39, 49, 80],
        labels=["21-29", "30-39", "40-49", "50+"],
    ).astype(str)

    emp_types = rng.choice(["Salaried", "Self-Employed", "Business Owner", "Gig / Contract"], size=n, p=[0.60, 0.21, 0.12, 0.07])
    emp_years = np.clip(np.round(rng.gamma(shape=2.2, scale=3.0, size=n), 1), 0.2, 35.0)
    emp_years = np.minimum(emp_years, ages - 18.0)

    home_own = rng.choice(["Owned", "Mortgage", "Rented"], size=n, p=[0.28, 0.26, 0.46])
    city_tier = rng.choice(["Tier 1", "Tier 2", "Tier 3"], size=n, p=[0.42, 0.36, 0.22])
    region = rng.choice(["West", "South", "North", "East"], size=n, p=[0.30, 0.28, 0.26, 0.16])

    tier_mult = np.where(city_tier == "Tier 1", 1.32, np.where(city_tier == "Tier 2", 1.0, 0.78))
    emp_mult = np.where(emp_types == "Business Owner", 1.45, np.where(emp_types == "Salaried", 1.05, np.where(emp_types == "Self-Employed", 1.0, 0.72)))
    annual_income = np.round(rng.lognormal(mean=13.55, sigma=0.52, size=n) * tier_mult * emp_mult, -2)
    annual_income = np.clip(annual_income, 220000, 9500000)

    # 2. Latent creditworthiness factor (creates realistic correlation across bureau features)
    latent = (
        rng.normal(0, 1, size=n)
        + 0.28 * (emp_years - 5) / 5.0
        + 0.25 * (np.log(annual_income) - 13.6)
        + np.where(home_own == "Owned", 0.35, np.where(home_own == "Mortgage", 0.15, -0.15))
        + np.where(emp_types == "Gig / Contract", -0.45, 0.0)
    )

    credit_score = np.clip(np.round(695 + 68 * latent + rng.normal(0, 28, size=n)), 480, 865).astype(int)
    credit_util = np.clip(0.46 - 0.17 * latent + rng.normal(0, 0.14, size=n), 0.03, 1.05)
    active_tradelines = np.clip(np.round(rng.poisson(lam=np.clip(4.5 + 1.0 * latent, 1.5, 10.0))), 1, 18).astype(int)
    inquiries_6m = np.clip(rng.poisson(lam=np.clip(1.6 - 0.65 * latent, 0.2, 6.0)), 0, 12).astype(int)
    delinq_24m = np.clip(rng.poisson(lam=np.clip(0.55 - 0.42 * latent, 0.04, 4.0)), 0, 9).astype(int)
    credit_history_yrs = np.clip(np.round(emp_years * rng.uniform(0.6, 1.35, size=n) + rng.uniform(0.5, 4.0, size=n), 1), 0.5, 32.0)

    existing_debt_ratio = np.clip(0.20 - 0.05 * latent + rng.normal(0, 0.09, size=n), 0.02, 0.58)
    existing_monthly_debt = np.round((annual_income / 12.0) * existing_debt_ratio, 2)

    # 3. Loan terms & origination vintages (2023-01 to 2025-09, 11 quarterly vintages)
    orig_start = pd.Timestamp("2023-01-01")
    orig_span = (pd.Timestamp("2025-09-30") - orig_start).days
    orig_dates = orig_start + pd.to_timedelta(rng.integers(0, orig_span + 1, size=n), unit="D")
    vintage_q = pd.PeriodIndex(orig_dates, freq="Q").astype(str)

    purposes = rng.choice(
        ["Home Improvement", "Auto Loan", "Debt Consolidation", "Personal / Medical", "Small Business", "Education"],
        size=n,
        p=[0.18, 0.20, 0.22, 0.16, 0.14, 0.10],
    )
    is_secured = np.isin(purposes, ["Auto Loan", "Home Improvement"]).astype(int)

    # Loan amount scaled to income & purpose
    base_amt = np.where(
        purposes == "Auto Loan",
        rng.uniform(350000, 1400000, size=n),
        np.where(
            purposes == "Small Business",
            rng.uniform(250000, 1600000, size=n),
            rng.uniform(80000, 750000, size=n),
        ),
    )
    loan_amount = np.round(np.clip(base_amt * (annual_income / 850000) ** 0.35, 50000, 2800000), -3)
    term_months = rng.choice([12, 24, 36, 48, 60], size=n, p=[0.12, 0.22, 0.34, 0.16, 0.16])

    # Assign initial risk grade A–E based on bureau profile
    risk_idx = 0.015 * (740 - credit_score) + 1.8 * credit_util + 0.55 * delinq_24m + 0.22 * inquiries_6m
    q_edges = np.quantile(risk_idx, [0.22, 0.50, 0.74, 0.90])
    grade = np.where(
        risk_idx <= q_edges[0], "A",
        np.where(risk_idx <= q_edges[1], "B",
        np.where(risk_idx <= q_edges[2], "C",
        np.where(risk_idx <= q_edges[3], "D", "E")))
    )

    grade_apr_base = np.where(grade == "A", 0.105, np.where(grade == "B", 0.132, np.where(grade == "C", 0.165, np.where(grade == "D", 0.205, 0.255))))
    interest_rate = np.round(np.clip(grade_apr_base + np.where(is_secured == 1, -0.014, 0.010) + rng.normal(0, 0.008, size=n), 0.088, 0.31), 4)

    monthly_emi = np.round(_compute_emi(loan_amount, interest_rate, term_months), 2)
    monthly_income = annual_income / 12.0
    dti_ratio = np.round((existing_monthly_debt + monthly_emi) / monthly_income, 4)
    lti_ratio = np.round(loan_amount / annual_income, 4)

    # 4. True default probability (realistic ~15–18% blended portfolio NPA + macro stress wave)
    macro_stress = np.isin(vintage_q, ["2024Q3", "2024Q4", "2025Q1"]).astype(float) * 0.45
    logit_pd = (
        -3.75
        + 0.0145 * (695 - credit_score)
        + 2.55 * (credit_util - 0.42)
        + 2.85 * np.maximum(dti_ratio - 0.36, 0.0)
        + 0.55 * np.minimum(delinq_24m, 5)
        + 0.22 * np.minimum(inquiries_6m, 6)
        + 0.32 * np.maximum(lti_ratio - 0.85, 0.0)
        + np.where(is_secured == 1, -0.48, 0.18)
        + np.where(purposes == "Small Business", 0.42, np.where(purposes == "Debt Consolidation", 0.16, 0.0))
        + np.where(emp_types == "Gig / Contract", 0.45, np.where(emp_types == "Salaried", -0.18, 0.08))
        + np.where(region == "East", 0.22, 0.0)
        + np.where(credit_util > 0.78, 0.55, 0.0) # non-linear cliff (helps GBT vs pure linear!)
        + np.where((dti_ratio > 0.48) & (credit_score < 660), 0.70, 0.0) # interaction effect!
        + macro_stress
    )
    true_pd = 1.0 / (1.0 + np.exp(-np.clip(logit_pd, -12, 12)))
    defaulted = (rng.random(n) < true_pd).astype(int)

    # EAD & LGD modeling
    ead_fraction = rng.uniform(0.52, 0.94, size=n)
    ead_at_default = np.where(defaulted == 1, np.round(loan_amount * ead_fraction, 2), 0.0)
    base_lgd = np.where(is_secured == 1, 1.0 - RECOVERY_RATE_SECURED, 1.0 - RECOVERY_RATE_UNSECURED)
    lgd_rate = np.where(defaulted == 1, np.round(np.clip(base_lgd + rng.normal(0, 0.09, size=n), 0.15, 0.95), 4), 0.0)
    actual_loss = np.round(ead_at_default * lgd_rate, 2)

    borrowers = pd.DataFrame(
        {
            "borrower_id": borrower_ids,
            "age": ages,
            "age_band": age_band,
            "employment_type": emp_types,
            "employment_years": emp_years,
            "annual_income": annual_income,
            "home_ownership": home_own,
            "city_tier": city_tier,
            "region": region,
        }
    )
    bureau = pd.DataFrame(
        {
            "borrower_id": borrower_ids,
            "credit_score": credit_score,
            "active_tradelines": active_tradelines,
            "credit_utilization": np.round(credit_util, 4),
            "inquiries_6m": inquiries_6m,
            "delinquencies_24m": delinq_24m,
            "credit_history_yrs": credit_history_yrs,
            "existing_monthly_debt": existing_monthly_debt,
        }
    )
    loans = pd.DataFrame(
        {
            "loan_id": loan_ids,
            "borrower_id": borrower_ids,
            "origination_date": orig_dates.strftime("%Y-%m-%d"),
            "vintage_quarter": vintage_q,
            "loan_purpose": purposes,
            "is_secured": is_secured,
            "loan_amount": loan_amount,
            "term_months": term_months,
            "interest_rate": interest_rate,
            "monthly_emi": monthly_emi,
            "dti_ratio": dti_ratio,
            "lti_ratio": lti_ratio,
            "initial_grade": grade,
            "defaulted": defaulted,
            "ead_at_default": ead_at_default,
            "lgd_rate": lgd_rate,
            "actual_loss": actual_loss,
        }
    )

    # 5. Generate 12-month repayment & DPD roll-rate history (~180,000 rows vectorized!)
    mobs = np.tile(np.arange(1, 13), n)
    rep_loan_ids = np.repeat(loan_ids, 12)
    rep_default = np.repeat(defaulted, 12)
    rep_emi = np.repeat(monthly_emi, 12)

    # Default loans escalate into 30-59 -> 60-89 -> 90+ DPD around a random default onset month
    onset_mob = np.repeat(rng.integers(2, 10, size=n), 12)
    diff = mobs - onset_mob

    dpd = np.full(n * 12, "Current", dtype=object)
    # Small random late noise for performing loans
    perf_roll = rng.random(n * 12)
    dpd[(rep_default == 0) & (perf_roll < 0.045)] = "1-29 DPD"
    dpd[(rep_default == 0) & (perf_roll < 0.008)] = "30-59 DPD"

    # Delinquency progression for defaulting loans
    dpd[(rep_default == 1) & (diff == -1)] = "1-29 DPD"
    dpd[(rep_default == 1) & (diff == 0)] = "30-59 DPD"
    dpd[(rep_default == 1) & (diff == 1)] = "60-89 DPD"
    dpd[(rep_default == 1) & (diff >= 2)] = "90+ DPD"

    paid_mult = np.where(dpd == "Current", 1.0, np.where(dpd == "1-29 DPD", 0.85, np.where(dpd == "30-59 DPD", 0.35, 0.0)))
    paid_amt = np.round(rep_emi * paid_mult, 2)

    repayments = pd.DataFrame(
        {
            "loan_id": rep_loan_ids,
            "month_on_book": mobs,
            "dpd_bucket": dpd,
            "paid_amount": paid_amt,
        }
    )

    # 6. Inject realistic raw data defects for ETL remediation
    b_raw = borrowers.copy()
    cb_raw = bureau.copy()
    l_raw = loans.copy()

    # Duplicate rows
    l_raw = pd.concat([l_raw, l_raw.sample(75, random_state=RANDOM_SEED)], ignore_index=True)
    # Nulls & casing drift
    bad_idx = rng.choice(n, size=180, replace=False)
    b_raw.loc[bad_idx[:30], "annual_income"] = np.nan
    b_raw.loc[bad_idx[30:90], "region"] = " " + b_raw.loc[bad_idx[30:90], "region"].str.lower() + " "
    b_raw.loc[bad_idx[90:120], "employment_type"] = b_raw.loc[bad_idx[90:120], "employment_type"].str.upper()
    cb_raw.loc[bad_idx[120:155], "credit_utilization"] = np.nan
    cb_raw.loc[bad_idx[155:180], "credit_score"] = np.clip(cb_raw.loc[bad_idx[155:180], "credit_score"] + 150, 300, 980)  # impossible >900 scores

    datasets = {
        "borrowers": b_raw,
        "credit_bureau": cb_raw,
        "loans": l_raw,
        "repayment_history": repayments,
    }
    counts = {}
    for name, df in datasets.items():
        df.to_csv(RAW_DIR / f"{name}.csv", index=False)
        counts[name] = len(df)
    return counts


if __name__ == "__main__":
    print(generate_raw_portfolio())
