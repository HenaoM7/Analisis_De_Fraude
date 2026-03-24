-- ============================================================
-- 02_indexes.sql
-- Fraud Detection Project — Performance Indexes
-- Critical for query performance on 50k+ rows
-- ============================================================

-- Composite index for per-user time-ordered queries (velocity, location, duplicates)
CREATE INDEX IF NOT EXISTS idx_txn_user_date
    ON transactions(user_id, transaction_date);

-- Index for date-range scans and temporal analysis
CREATE INDEX IF NOT EXISTS idx_txn_date
    ON transactions(transaction_date);

-- Index for amount-based anomaly queries
CREATE INDEX IF NOT EXISTS idx_txn_amount
    ON transactions(amount);

-- Index for city-based location anomaly queries
CREATE INDEX IF NOT EXISTS idx_txn_city
    ON transactions(city);

-- Index for status filtering (flagged transactions)
CREATE INDEX IF NOT EXISTS idx_txn_status
    ON transactions(status);

-- Index for payment method grouping
CREATE INDEX IF NOT EXISTS idx_txn_payment
    ON transactions(payment_method);
