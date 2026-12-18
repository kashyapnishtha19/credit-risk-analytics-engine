-- Normalized Banking & Credit Risk Warehouse Schema (SQLite)
-- Covers borrowers, credit bureau snapshots, loans, and monthly repayment history.

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS repayment_history;
DROP TABLE IF EXISTS loans;
DROP TABLE IF EXISTS credit_bureau;
DROP TABLE IF EXISTS borrowers;

CREATE TABLE borrowers (
    borrower_id        TEXT PRIMARY KEY,
    age                INTEGER NOT NULL CHECK (age BETWEEN 18 AND 80),
    age_band           TEXT NOT NULL,
    employment_type    TEXT NOT NULL,
    employment_years   REAL NOT NULL CHECK (employment_years >= 0),
    annual_income      REAL NOT NULL CHECK (annual_income > 0),
    home_ownership     TEXT NOT NULL,
    city_tier          TEXT NOT NULL,
    region             TEXT NOT NULL
);

CREATE TABLE credit_bureau (
    borrower_id        TEXT PRIMARY KEY,
    credit_score       INTEGER NOT NULL CHECK (credit_score BETWEEN 300 AND 900),
    active_tradelines  INTEGER NOT NULL CHECK (active_tradelines >= 0),
    credit_utilization REAL NOT NULL CHECK (credit_utilization >= 0),
    inquiries_6m       INTEGER NOT NULL CHECK (inquiries_6m >= 0),
    delinquencies_24m  INTEGER NOT NULL CHECK (delinquencies_24m >= 0),
    credit_history_yrs REAL NOT NULL CHECK (credit_history_yrs >= 0),
    existing_monthly_debt REAL NOT NULL CHECK (existing_monthly_debt >= 0),
    FOREIGN KEY (borrower_id) REFERENCES borrowers (borrower_id)
);

CREATE TABLE loans (
    loan_id            TEXT PRIMARY KEY,
    borrower_id        TEXT NOT NULL,
    origination_date   DATE NOT NULL,
    vintage_quarter    TEXT NOT NULL,
    loan_purpose       TEXT NOT NULL,
    is_secured         INTEGER NOT NULL CHECK (is_secured IN (0, 1)),
    loan_amount        REAL NOT NULL CHECK (loan_amount > 0),
    term_months        INTEGER NOT NULL CHECK (term_months > 0),
    interest_rate      REAL NOT NULL CHECK (interest_rate > 0),
    monthly_emi        REAL NOT NULL CHECK (monthly_emi > 0),
    dti_ratio          REAL NOT NULL CHECK (dti_ratio >= 0),
    lti_ratio          REAL NOT NULL CHECK (lti_ratio >= 0),
    initial_grade      TEXT NOT NULL CHECK (initial_grade IN ('A', 'B', 'C', 'D', 'E')),
    defaulted          INTEGER NOT NULL CHECK (defaulted IN (0, 1)),
    ead_at_default     REAL NOT NULL DEFAULT 0,
    lgd_rate           REAL NOT NULL DEFAULT 0,
    actual_loss        REAL NOT NULL DEFAULT 0,
    FOREIGN KEY (borrower_id) REFERENCES borrowers (borrower_id)
);

CREATE TABLE repayment_history (
    repayment_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    loan_id            TEXT NOT NULL,
    month_on_book      INTEGER NOT NULL CHECK (month_on_book >= 1),
    dpd_bucket         TEXT NOT NULL CHECK (dpd_bucket IN ('Current', '1-29 DPD', '30-59 DPD', '60-89 DPD', '90+ DPD')),
    paid_amount        REAL NOT NULL CHECK (paid_amount >= 0),
    FOREIGN KEY (loan_id) REFERENCES loans (loan_id)
);

CREATE INDEX idx_loans_borrower      ON loans (borrower_id);
CREATE INDEX idx_loans_vintage       ON loans (vintage_quarter, defaulted);
CREATE INDEX idx_loans_grade         ON loans (initial_grade, defaulted);
CREATE INDEX idx_repay_loan_mob      ON repayment_history (loan_id, month_on_book);
