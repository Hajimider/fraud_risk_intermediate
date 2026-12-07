SELECT transaction_count, fraud_count, missing_values, duplicate_rows
FROM quality_summary;

SELECT
    CAST(Time / 3600 AS INTEGER) AS relative_hour,
    COUNT(*) AS transaction_count,
    SUM(Class) AS fraud_count,
    AVG(Class) AS fraud_rate,
    AVG(Amount) AS mean_amount
FROM transactions
GROUP BY CAST(Time / 3600 AS INTEGER)
ORDER BY relative_hour;

SELECT
    CASE
        WHEN Amount < 10 THEN '0–10'
        WHEN Amount < 50 THEN '10–50'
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
