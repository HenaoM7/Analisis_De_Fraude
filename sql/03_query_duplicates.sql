-- ============================================================
-- 03_query_duplicates.sql
-- Fraud Rule 1: Duplicate Payments
-- Detects same user, same amount, same payment_method
-- within a 30-second window → probable double-charge fraud
-- ============================================================

SELECT
    t1.transaction_id          AS txn_id_original,
    t2.transaction_id          AS txn_id_duplicate,
    t1.user_id,
    t1.amount,
    t1.payment_method,
    t1.city,
    t1.transaction_date        AS date_original,
    t2.transaction_date        AS date_duplicate,
    EXTRACT(EPOCH FROM (t2.transaction_date - t1.transaction_date))
                               AS seconds_apart,
    t1.status                  AS status_original,
    t2.status                  AS status_duplicate
FROM transactions t1
JOIN transactions t2
    ON  t1.user_id        = t2.user_id
    AND t1.amount         = t2.amount
    AND t1.payment_method = t2.payment_method
    AND t1.transaction_id < t2.transaction_id   -- avoid self-join and symmetric duplicates
    AND ABS(EXTRACT(EPOCH FROM (t2.transaction_date - t1.transaction_date))) <= 30
ORDER BY t1.user_id, date_original;
