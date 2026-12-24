-- ============================================================================
-- 01_train_profile_and_eda.hql
-- 由 sql/fraud_eda.sql 严格迁移至标准 Hive SQL
-- 特性：
--   1. 分区裁剪：限定 dt = '${hivevar:dt}'
--   2. 防时间穿越：限定 relative_sec <= ${hivevar:train_end_sec}（ULB 0%-70% 训练段截止 129937s）
--   3. 零方言专属语法：无 rowid / 自定义 UDF / 布尔加法 / 隐式笛卡尔积（对齐 PostgreSQL 标准 SQL）
-- 调用示例：
--   beeline -u "jdbc:hive2://localhost:10000/fraud_risk" \
--     --hivevar dt=2026-01-01 --hivevar train_end_sec=129937 --hivevar min_final_hour_sec=1800 \
--     -f sql/hive/01_train_profile_and_eda.hql
-- ============================================================================

USE fraud_risk;

-- ----------------------------------------------------------------------------
-- 1. 训练段总体质量检查（缺失值、三列键重复、全字段重复、末小时覆盖秒数）
-- ----------------------------------------------------------------------------
WITH train_base AS (
    SELECT *
    FROM ods_ulb_creditcard_txn_di
    WHERE dt = '${hivevar:dt}'
      AND (relative_sec IS NULL OR relative_sec <= ${hivevar:train_end_sec})
),
key_dup_groups AS (
    SELECT
        relative_sec,
        amount,
        is_fraud,
        COUNT(*) - 1 AS extras
    FROM train_base
    GROUP BY relative_sec, amount, is_fraud
    HAVING COUNT(*) > 1
),
exact_dup_groups AS (
    SELECT COUNT(*) - 1 AS extras
    FROM train_base
    GROUP BY
        relative_sec, amount, is_fraud,
        v1, v2, v3, v4, v5, v6, v7, v8, v9, v10,
        v11, v12, v13, v14, v15, v16, v17, v18, v19, v20,
        v21, v22, v23, v24, v25, v26, v27, v28
    HAVING COUNT(*) > 1
),
key_dup_agg AS (
    SELECT COALESCE(SUM(extras), 0) AS key_duplicate_rows
    FROM key_dup_groups
),
exact_dup_agg AS (
    SELECT COALESCE(SUM(extras), 0) AS duplicate_rows
    FROM exact_dup_groups
),
base_agg AS (
    SELECT
        COUNT(*) AS transaction_count,
        COALESCE(SUM(is_fraud), 0) AS fraud_count,
        SUM(
            CASE WHEN relative_sec IS NULL THEN 1 ELSE 0 END
            + CASE WHEN amount IS NULL THEN 1 ELSE 0 END
            + CASE WHEN is_fraud IS NULL THEN 1 ELSE 0 END
        ) AS missing_values,
        SUM(CASE WHEN relative_sec IS NULL THEN 1 ELSE 0 END) AS missing_time,
        SUM(CASE WHEN amount IS NULL THEN 1 ELSE 0 END) AS missing_amount,
        SUM(CASE WHEN is_fraud IS NULL THEN 1 ELSE 0 END) AS missing_class,
        CAST(FLOOR(MAX(relative_sec) / 3600.0) AS INT) AS final_hour,
        MAX(relative_sec) - 3600.0 * CAST(FLOOR(MAX(relative_sec) / 3600.0) AS INT) AS final_coverage
    FROM train_base
)
SELECT
    b.transaction_count,
    b.fraud_count,
    CASE
        WHEN b.transaction_count > 0 THEN CAST(b.fraud_count AS DOUBLE) / b.transaction_count
        ELSE NULL
    END AS fraud_rate,
    b.missing_values,
    b.missing_time,
    b.missing_amount,
    b.missing_class,
    e.duplicate_rows,
    k.key_duplicate_rows,
    b.final_hour,
    b.final_coverage,
    CASE
        WHEN b.final_coverage < ${hivevar:min_final_hour_sec} THEN 1
        ELSE 0
    END AS excluded_final_hour
FROM base_agg b
CROSS JOIN exact_dup_agg e
CROSS JOIN key_dup_agg k;

-- ----------------------------------------------------------------------------
-- 2. 训练段相对小时趋势（若末小时覆盖不足 1800 秒则自动排除，避免末端失真）
-- ----------------------------------------------------------------------------
WITH train_base AS (
    SELECT relative_sec, amount, is_fraud
    FROM ods_ulb_creditcard_txn_di
    WHERE dt = '${hivevar:dt}'
      AND relative_sec IS NOT NULL
      AND relative_sec <= ${hivevar:train_end_sec}
),
final_ts AS (
    SELECT MAX(relative_sec) AS last_time
    FROM train_base
)
SELECT
    CAST(FLOOR(t.relative_sec / 3600.0) AS INT) AS relative_hour,
    COUNT(*) AS transaction_count,
    SUM(t.is_fraud) AS fraud_count,
    AVG(CAST(t.is_fraud AS DOUBLE)) AS fraud_rate,
    AVG(t.amount) AS mean_amount
FROM train_base t
CROSS JOIN final_ts f
WHERE CAST(FLOOR(t.relative_sec / 3600.0) AS INT) < CAST(FLOOR(f.last_time / 3600.0) AS INT)
   OR (f.last_time - 3600.0 * CAST(FLOOR(f.last_time / 3600.0) AS INT)) >= ${hivevar:min_final_hour_sec}
GROUP BY CAST(FLOOR(t.relative_sec / 3600.0) AS INT)
ORDER BY relative_hour;

-- ----------------------------------------------------------------------------
-- 3. 训练段金额分箱与欺诈标签分布（含缺失桶与固定业务排序）
-- ----------------------------------------------------------------------------
WITH train_banded AS (
    SELECT
        CASE
            WHEN amount IS NULL THEN '缺失'
            WHEN amount < 10 THEN '0–10'
            WHEN amount < 50 THEN '10–50'
            WHEN amount < 100 THEN '50–100'
            WHEN amount < 500 THEN '100–500'
            ELSE '500+'
        END AS amount_band,
        is_fraud,
        amount
    FROM ods_ulb_creditcard_txn_di
    WHERE dt = '${hivevar:dt}'
      AND (relative_sec IS NULL OR relative_sec <= ${hivevar:train_end_sec})
)
SELECT
    amount_band,
    is_fraud AS fraud_label,
    COUNT(*) AS transaction_count,
    AVG(amount) AS mean_amount
FROM train_banded
GROUP BY amount_band, is_fraud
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
    is_fraud;
