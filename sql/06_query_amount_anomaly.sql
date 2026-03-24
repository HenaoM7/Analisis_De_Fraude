-- ============================================================
-- 06_query_amount_anomaly.sql
-- Fraud Rule 4: Unusual Amount (3x User Average)
-- Detects transactions where the amount significantly exceeds
-- the user's own historical average → potential account takeover
-- or unauthorized high-value transaction
-- ============================================================

WITH user_stats AS (
    SELECT
        user_id,
        AVG(amount)               AS avg_amount,
        STDDEV(amount)            AS std_amount,
        PERCENTILE_CONT(0.5)
            WITHIN GROUP (ORDER BY amount)
                                  AS median_amount,
        COUNT(*)                  AS txn_count
    FROM transactions
    GROUP BY user_id
    HAVING COUNT(*) >= 5    -- exclude users with too few transactions for a reliable average
)
SELECT
    t.transaction_id,
    t.user_id,
    t.transaction_date,
    t.amount,
    t.city,
    t.payment_method,
    t.status,
    ROUND(u.avg_amount::NUMERIC,    2) AS user_avg_amount,
    ROUND(u.median_amount::NUMERIC, 2) AS user_median_amount,
    ROUND(u.std_amount::NUMERIC,    2) AS user_std_amount,
    ROUND((t.amount / u.avg_amount)::NUMERIC, 2) AS ratio_to_avg,
    u.txn_count                        AS user_txn_count
FROM transactions t
JOIN user_stats u ON t.user_id = u.user_id
WHERE t.amount > 3 * u.avg_amount
ORDER BY ratio_to_avg DESC;
