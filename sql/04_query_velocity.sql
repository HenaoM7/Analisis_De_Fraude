-- ============================================================
-- 04_query_velocity.sql
-- Fraud Rule 2: High-Velocity Transactions
-- Detects users with more than 5 payments within any 60-second window
-- using a sliding window function → probable automated/bot fraud
-- ============================================================

WITH windowed AS (
    SELECT
        transaction_id,
        user_id,
        transaction_date,
        amount,
        city,
        payment_method,
        status,
        COUNT(*) OVER (
            PARTITION BY user_id
            ORDER BY transaction_date
            RANGE BETWEEN INTERVAL '60 seconds' PRECEDING AND CURRENT ROW
        ) AS txns_in_60s_window
    FROM transactions
)
SELECT
    transaction_id,
    user_id,
    transaction_date,
    amount,
    city,
    payment_method,
    status,
    txns_in_60s_window
FROM windowed
WHERE txns_in_60s_window > 5
ORDER BY user_id, transaction_date;
