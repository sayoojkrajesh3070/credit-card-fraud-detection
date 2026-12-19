-- name: outcome_summary
-- Test period only: what the alerts did to unseen transactions (TP caught fraud, FN missed fraud, FP false alarm, TN genuine and not flagged)
SELECT outcome,
       COUNT(*) AS transactions,
       ROUND(SUM(amount), 2) AS total_amount
FROM transactions
WHERE period = 'test'
GROUP BY outcome
ORDER BY CASE outcome WHEN 'TP' THEN 1 WHEN 'FN' THEN 2 WHEN 'FP' THEN 3 ELSE 4 END;

-- name: fraud_rate_by_hour
-- All transactions: actual fraud rate by hour of day (hour 0 is the hour of the first transaction)
SELECT hour_of_day,
       COUNT(*) AS transactions,
       SUM(is_fraud) AS frauds,
       ROUND(10000.0 * SUM(is_fraud) / COUNT(*), 1) AS frauds_per_10k
FROM transactions
GROUP BY hour_of_day
ORDER BY frauds_per_10k DESC
LIMIT 8;

-- name: model_by_amount_band
-- Test period: how well the alerts work for small and large transactions
SELECT amount_band,
       COUNT(*) AS transactions,
       SUM(is_fraud) AS frauds,
       SUM(alert) AS alerts,
       SUM(CASE WHEN alert = 1 AND is_fraud = 1 THEN 1 ELSE 0 END) AS frauds_caught,
       ROUND(100.0 * SUM(CASE WHEN alert = 1 AND is_fraud = 1 THEN 1 ELSE 0 END) / NULLIF(SUM(is_fraud), 0), 1) AS recall_pct
FROM transactions
WHERE period = 'test'
GROUP BY amount_band
ORDER BY amount_band;

-- name: top_flagged_transactions
-- Test period: the 10 highest fraud scores
SELECT time_sec, amount, ROUND(fraud_score, 3) AS fraud_score, is_fraud
FROM transactions
WHERE period = 'test' AND alert = 1
ORDER BY fraud_score DESC
LIMIT 10;

-- name: biggest_missed_frauds
-- Test period: the largest frauds the model did not flag (candidates for a closer look)
SELECT time_sec, amount, ROUND(fraud_score, 3) AS fraud_score
FROM transactions
WHERE period = 'test' AND outcome = 'FN'
ORDER BY amount DESC
LIMIT 10;

-- name: hours_with_most_fraud_value
-- All transactions: which hours since the start hold the most fraud value (CTE plus window functions)
WITH hourly AS (
    SELECT CAST(time_sec / 3600 AS INTEGER) AS hour_from_start,
           COUNT(*) AS transactions,
           SUM(is_fraud) AS frauds,
           ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0 END), 2) AS fraud_value
    FROM transactions
    GROUP BY 1
)
SELECT hour_from_start, transactions, frauds, fraud_value,
       RANK() OVER (ORDER BY fraud_value DESC) AS value_rank,
       ROUND(100.0 * SUM(fraud_value) OVER (ORDER BY hour_from_start) / SUM(fraud_value) OVER (), 1) AS cumulative_pct_of_fraud_value
FROM hourly
ORDER BY value_rank
LIMIT 8;
