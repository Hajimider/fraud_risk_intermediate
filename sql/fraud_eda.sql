WITH repeated_keys AS (
    SELECT Time, Amount, Class, COUNT(*) - 1 AS extras
    FROM transactions
    GROUP BY Time, Amount, Class
    HAVING COUNT(*) > 1
),
exact_duplicates AS (
    SELECT COUNT(*) - 1 AS extras
    FROM repeated_keys AS k
    JOIN transactions AS t ON t.Time IS k.Time AND t.Amount IS k.Amount AND t.Class IS k.Class
    GROUP BY t.Time, t.Amount, t.Class, feature_key(t.rowid)
    HAVING COUNT(*) > 1
)
SELECT COUNT(*) AS transaction_count,
       COALESCE(SUM(Class), 0) AS fraud_count,
       SUM((Time IS NULL) + (Amount IS NULL) + (Class IS NULL)) AS missing_values,
       SUM(Time IS NULL) AS missing_time,
       SUM(Amount IS NULL) AS missing_amount,
       SUM(Class IS NULL) AS missing_class,
       COALESCE((SELECT SUM(extras) FROM exact_duplicates), 0) AS duplicate_rows,
       COALESCE((SELECT SUM(extras) FROM repeated_keys), 0) AS key_duplicate_rows,
       CAST(MAX(Time) / 3600 AS INTEGER) AS final_hour,
       MAX(Time) - 3600 * CAST(MAX(Time) / 3600 AS INTEGER) AS final_coverage,
       COALESCE(MAX(Time) - 3600 * CAST(MAX(Time) / 3600 AS INTEGER) < 1800, 0) AS excluded_final_hour
FROM transactions;

WITH final AS (SELECT MAX(Time) AS last_time FROM transactions)
SELECT
    CAST(Time / 3600 AS INTEGER) AS relative_hour,
    COUNT(*) AS transaction_count,
    SUM(Class) AS fraud_count,
    AVG(Class) AS fraud_rate,
    AVG(Amount) AS mean_amount
FROM transactions, final
WHERE Time IS NOT NULL
  AND (CAST(Time / 3600 AS INTEGER) < CAST(last_time / 3600 AS INTEGER)
       OR last_time - 3600 * CAST(last_time / 3600 AS INTEGER) >= 1800)
GROUP BY CAST(Time / 3600 AS INTEGER)
ORDER BY relative_hour;

SELECT
    CASE
        WHEN Amount IS NULL THEN '缺失'
        WHEN Amount < 10 THEN '0–10'
        WHEN Amount < 50 THEN '10–50'
        WHEN Amount IS NULL THEN '缺失'
        WHEN Amount < 100 THEN '50–100'
        WHEN Amount < 500 THEN '100–500'
        ELSE '500+'
    END AS amount_band,
    Class AS fraud_label,
    COUNT(*) AS transaction_count,
    AVG(Amount) AS mean_amount
FROM transactions
GROUP BY amount_band, Class
ORDER BY CASE amount_band
    WHEN '0–10' THEN 1 WHEN '10–50' THEN 2 WHEN '50–100' THEN 3
    WHEN '100–500' THEN 4 ELSE 5
END, Class;
