-- ============================================================
-- 05_query_location_anomaly.sql
-- Fraud Rule 3: Geographic Impossibility
-- Detects users transacting in different cities within 60 minutes
-- → physically impossible travel time = likely card cloning or
--   account compromise in two locations simultaneously
-- ============================================================

WITH city_pairs AS (
    SELECT
        t1.transaction_id  AS txn_id_1,
        t2.transaction_id  AS txn_id_2,
        t1.user_id,
        t1.city            AS city_1,
        t2.city            AS city_2,
        t1.amount          AS amount_1,
        t2.amount          AS amount_2,
        t1.transaction_date AS date_1,
        t2.transaction_date AS date_2,
        EXTRACT(EPOCH FROM (t2.transaction_date - t1.transaction_date)) / 60.0
                           AS minutes_apart,
        t1.status          AS status_1,
        t2.status          AS status_2
    FROM transactions t1
    JOIN transactions t2
        ON  t1.user_id        = t2.user_id
        AND t1.city          <> t2.city
        AND t1.transaction_id < t2.transaction_id
        AND t2.transaction_date > t1.transaction_date
        AND t2.transaction_date <= t1.transaction_date + INTERVAL '60 minutes'
)
SELECT *
FROM city_pairs
ORDER BY user_id, date_1;
