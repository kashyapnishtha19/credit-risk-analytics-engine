-- Curated Banking & Credit Risk SQL Analytics Suite
-- Demonstrates CTEs, window functions, vintage curves, EL/NPA aggregation & bureau risk.

-- [QUERY: portfolio_by_grade]
SELECT
    initial_grade,
    COUNT(*) AS loan_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS portfolio_share_pct,
    ROUND(SUM(loan_amount), 2) AS total_exposure,
    ROUND(AVG(interest_rate) * 100, 2) AS avg_apr_pct,
    ROUND(AVG(dti_ratio) * 100, 2) AS avg_dti_pct,
    SUM(defaulted) AS defaults,
    ROUND(100.0 * SUM(defaulted) / COUNT(*), 2) AS default_rate_pct,
    ROUND(SUM(actual_loss), 2) AS total_realized_loss,
    ROUND(100.0 * SUM(actual_loss) / NULLIF(SUM(loan_amount), 0), 2) AS loss_rate_pct
FROM loans
GROUP BY initial_grade
ORDER BY initial_grade;

-- [QUERY: vintage_default_curves]
WITH mob_flags AS (
    SELECT
        l.vintage_quarter,
        r.month_on_book,
        l.loan_id,
        CASE WHEN r.dpd_bucket IN ('90+ DPD') THEN 1 ELSE 0 END AS is_npa
    FROM repayment_history r
    JOIN loans l ON r.loan_id = l.loan_id
    WHERE r.month_on_book IN (3, 6, 9, 12)
)
SELECT
    vintage_quarter,
    COUNT(DISTINCT loan_id) AS loans_observed,
    ROUND(100.0 * SUM(CASE WHEN month_on_book = 3  THEN is_npa ELSE 0 END)
          / NULLIF(COUNT(DISTINCT CASE WHEN month_on_book = 3  THEN loan_id END), 0), 2) AS npa_mob3_pct,
    ROUND(100.0 * SUM(CASE WHEN month_on_book = 6  THEN is_npa ELSE 0 END)
          / NULLIF(COUNT(DISTINCT CASE WHEN month_on_book = 6  THEN loan_id END), 0), 2) AS npa_mob6_pct,
    ROUND(100.0 * SUM(CASE WHEN month_on_book = 9  THEN is_npa ELSE 0 END)
          / NULLIF(COUNT(DISTINCT CASE WHEN month_on_book = 9  THEN loan_id END), 0), 2) AS npa_mob9_pct,
    ROUND(100.0 * SUM(CASE WHEN month_on_book = 12 THEN is_npa ELSE 0 END)
          / NULLIF(COUNT(DISTINCT CASE WHEN month_on_book = 12 THEN loan_id END), 0), 2) AS npa_mob12_pct
FROM mob_flags
GROUP BY vintage_quarter
ORDER BY vintage_quarter;

-- [QUERY: risk_by_loan_purpose]
SELECT
    loan_purpose,
    CASE WHEN is_secured = 1 THEN 'Secured' ELSE 'Unsecured' END AS collateral_type,
    COUNT(*) AS loans,
    ROUND(SUM(loan_amount), 2) AS exposure,
    ROUND(AVG(loan_amount), 2) AS avg_ticket,
    ROUND(AVG(interest_rate) * 100, 2) AS avg_apr_pct,
    ROUND(100.0 * SUM(defaulted) / COUNT(*), 2) AS default_rate_pct,
    ROUND(AVG(CASE WHEN defaulted = 1 THEN lgd_rate END) * 100, 2) AS avg_lgd_pct,
    ROUND(SUM(actual_loss), 2) AS total_loss,
    ROUND(100.0 * SUM(actual_loss) / NULLIF(SUM(loan_amount), 0), 2) AS expected_loss_rate_pct,
    RANK() OVER (ORDER BY SUM(actual_loss) DESC) AS loss_rank
FROM loans
GROUP BY loan_purpose, is_secured
ORDER BY total_loss DESC;

-- [QUERY: regional_credit_exposure]
SELECT
    b.region,
    COUNT(*) AS loans,
    ROUND(SUM(l.loan_amount), 2) AS total_exposure,
    ROUND(AVG(cb.credit_score), 1) AS avg_credit_score,
    ROUND(AVG(cb.credit_utilization) * 100, 2) AS avg_utilization_pct,
    ROUND(AVG(l.dti_ratio) * 100, 2) AS avg_dti_pct,
    ROUND(100.0 * SUM(l.defaulted) / COUNT(*), 2) AS default_rate_pct,
    ROUND(SUM(l.actual_loss), 2) AS realized_loss
FROM loans l
JOIN borrowers b     ON l.borrower_id = b.borrower_id
JOIN credit_bureau cb ON l.borrower_id = cb.borrower_id
GROUP BY b.region
ORDER BY total_exposure DESC;

-- [QUERY: score_band_matrix]
WITH banded AS (
    SELECT
        CASE
            WHEN cb.credit_score >= 760 THEN '760+ (Prime+)'
            WHEN cb.credit_score >= 700 THEN '700-759 (Prime)'
            WHEN cb.credit_score >= 640 THEN '640-699 (Near-Prime)'
            WHEN cb.credit_score >= 580 THEN '580-639 (Subprime)'
            ELSE '<580 (High Risk)'
        END AS score_band,
        l.loan_amount,
        l.defaulted,
        l.actual_loss,
        l.interest_rate,
        cb.delinquencies_24m
    FROM loans l
    JOIN credit_bureau cb ON l.borrower_id = cb.borrower_id
)
SELECT
    score_band,
    COUNT(*) AS loans,
    ROUND(SUM(loan_amount), 2) AS exposure,
    ROUND(AVG(interest_rate) * 100, 2) AS avg_apr_pct,
    ROUND(AVG(delinquencies_24m), 2) AS avg_delinq_24m,
    ROUND(100.0 * SUM(defaulted) / COUNT(*), 2) AS default_rate_pct,
    ROUND(100.0 * SUM(actual_loss) / NULLIF(SUM(loan_amount), 0), 2) AS loss_rate_pct
FROM banded
GROUP BY score_band
ORDER BY avg_apr_pct ASC;

-- [QUERY: roll_rate_matrix]
WITH transitions AS (
    SELECT
        r1.dpd_bucket AS from_bucket,
        r2.dpd_bucket AS to_bucket
    FROM repayment_history r1
    JOIN repayment_history r2
      ON r1.loan_id = r2.loan_id
     AND r2.month_on_book = r1.month_on_book + 1
),
totals AS (
    SELECT from_bucket, COUNT(*) AS total_from
    FROM transitions
    GROUP BY from_bucket
)
SELECT
    tr.from_bucket,
    tr.to_bucket,
    COUNT(*) AS transitions_count,
    ROUND(100.0 * COUNT(*) / t.total_from, 2) AS roll_rate_pct
FROM transitions tr
JOIN totals t ON tr.from_bucket = t.from_bucket
GROUP BY tr.from_bucket, tr.to_bucket
ORDER BY tr.from_bucket, tr.to_bucket;

-- [QUERY: fairness_audit_segments]
SELECT
    b.age_band,
    b.employment_type,
    COUNT(*) AS loans,
    ROUND(AVG(cb.credit_score), 1) AS avg_score,
    ROUND(AVG(l.interest_rate) * 100, 2) AS avg_apr_pct,
    ROUND(100.0 * SUM(l.defaulted) / COUNT(*), 2) AS default_rate_pct,
    ROUND(AVG(l.loan_amount), 2) AS avg_loan_size
FROM loans l
JOIN borrowers b     ON l.borrower_id = b.borrower_id
JOIN credit_bureau cb ON l.borrower_id = cb.borrower_id
GROUP BY b.age_band, b.employment_type
ORDER BY b.age_band, b.employment_type;
