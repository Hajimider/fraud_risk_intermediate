WITH repeated_keys AS (
    SELECT "Time", "Amount", "Class", COUNT(*) - 1 AS extras
    FROM transactions
    GROUP BY "Time", "Amount", "Class"
    HAVING COUNT(*) > 1
),
exact_duplicates AS (
    SELECT COUNT(*) - 1 AS extras
    FROM transactions AS t
    GROUP BY t
    HAVING COUNT(*) > 1
)
SELECT COUNT(*)::BIGINT AS transaction_count,
       COALESCE(SUM("Class"), 0)::BIGINT AS fraud_count,
       (
           COUNT(*) FILTER (WHERE "Time" IS NULL)
           + COUNT(*) FILTER (WHERE "Amount" IS NULL)
           + COUNT(*) FILTER (WHERE "Class" IS NULL)
       )::BIGINT AS missing_values,
       COUNT(*) FILTER (WHERE "Time" IS NULL)::BIGINT AS missing_time,
       COUNT(*) FILTER (WHERE "Amount" IS NULL)::BIGINT AS missing_amount,
       COUNT(*) FILTER (WHERE "Class" IS NULL)::BIGINT AS missing_class,
       COALESCE((SELECT SUM(extras) FROM exact_duplicates), 0)::BIGINT AS duplicate_rows,
       COALESCE((SELECT SUM(extras) FROM repeated_keys), 0)::BIGINT AS key_duplicate_rows,
       TRUNC(MAX("Time") / 3600.0)::INTEGER AS final_hour,
       (MAX("Time") - 3600.0 * TRUNC(MAX("Time") / 3600.0))::DOUBLE PRECISION AS final_coverage,
       COALESCE(
           MAX("Time") - 3600.0 * TRUNC(MAX("Time") / 3600.0) < 1800.0,
           FALSE
       ) AS excluded_final_hour
FROM transactions;

WITH final AS (
    SELECT MAX("Time") AS last_time
    FROM transactions
)
SELECT
    TRUNC("Time" / 3600.0)::INTEGER AS relative_hour,
    COUNT(*)::BIGINT AS transaction_count,
    SUM("Class")::BIGINT AS fraud_count,
    AVG("Class")::DOUBLE PRECISION AS fraud_rate,
    AVG("Amount")::DOUBLE PRECISION AS mean_amount
FROM transactions
CROSS JOIN final
WHERE "Time" IS NOT NULL
  AND (
      TRUNC("Time" / 3600.0)::INTEGER < TRUNC(final.last_time / 3600.0)::INTEGER
      OR final.last_time - 3600.0 * TRUNC(final.last_time / 3600.0) >= 1800.0
  )
GROUP BY TRUNC("Time" / 3600.0)::INTEGER
ORDER BY relative_hour;

WITH banded AS (
    SELECT
        CASE
            WHEN "Amount" IS NULL THEN '缺失'
            WHEN "Amount" < 10 THEN '0–10'
            WHEN "Amount" < 50 THEN '10–50'
            WHEN "Amount" < 100 THEN '50–100'
            WHEN "Amount" < 500 THEN '100–500'
            ELSE '500+'
        END AS amount_band,
        "Class" AS fraud_label,
        "Amount"
    FROM transactions
)
SELECT
    amount_band,
    fraud_label,
    COUNT(*)::BIGINT AS transaction_count,
    AVG("Amount")::DOUBLE PRECISION AS mean_amount
FROM banded
GROUP BY amount_band, fraud_label
ORDER BY
    CASE amount_band
        WHEN '0–10' THEN 1
        WHEN '10–50' THEN 2
        WHEN '50–100' THEN 3
        WHEN '100–500' THEN 4
        WHEN '500+' THEN 5
        WHEN '缺失' THEN 6
        ELSE 7
    END,
    fraud_label NULLS FIRST;
