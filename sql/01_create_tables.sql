-- ============================================================
-- 01_create_tables.sql
-- Fraud Detection Project — Schema Definition
-- ============================================================

CREATE TABLE IF NOT EXISTS users (
    user_id           VARCHAR(20)  PRIMARY KEY,
    registration_date DATE         NOT NULL,
    country           VARCHAR(50)  NOT NULL,
    risk_profile      VARCHAR(10)  NOT NULL
        CHECK (risk_profile IN ('Low', 'Medium', 'High'))
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id    VARCHAR(20)   PRIMARY KEY,
    user_id           VARCHAR(20)   NOT NULL REFERENCES users(user_id),
    transaction_date  TIMESTAMP     NOT NULL,
    amount            NUMERIC(12,2) NOT NULL CHECK (amount > 0),
    city              VARCHAR(50)   NOT NULL,
    payment_method    VARCHAR(20)   NOT NULL
        CHECK (payment_method IN ('credit_card', 'debit_card', 'transfer', 'cash')),
    status            VARCHAR(15)   NOT NULL
        CHECK (status IN ('approved', 'declined', 'pending', 'flagged'))
);
