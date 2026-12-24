-- ============================================================================
-- 02_scoring_decision_and_psi.hql
-- 标准 Hive SQL 实现：
--   1. 双阈值风险分层（放行 / 复核 / 拦截，兼容阈值=1.0 表示关闭该动作的语义）
--   2. 人工复核 2% 容量截断（ROW_NUMBER() OVER (PARTITION BY dt ORDER BY fraud_prob DESC)）
--   3. 告警工单队列优先级排序（拦截优先于复核，同层按风险评分降序）
--   4. 样本外 PSI 分箱计算（对齐 experiments.score_psi 的 1e-6 占比下限归一化口径）
-- 调用示例：
--   beeline -u "jdbc:hive2://localhost:10000/fraud_risk" \
--     --hivevar dt=2026-01-01 \
--     --hivevar review_threshold=0.23130010354516914 \
--     --hivevar block_threshold=0.9166561165451608 \
--     --hivevar review_capacity=0.02 \
--     --hivevar model_version=xgboost_v1_trees160_seed42 \
--     --hivevar run_id=hive_batch_20260101 \
--     --hivevar psi_warn=0.10 \
--     --hivevar psi_alert=0.25 \
--     -f sql/hive/02_scoring_decision_and_psi.hql
-- ============================================================================

USE fraud_risk;

-- 假设前置批量打分任务已将当期预测概率写入临时/中间表:
--   fraud_risk.tmp_fraud_raw_scores_di(txn_id STRING, relative_sec DOUBLE, amount DOUBLE, fraud_prob DOUBLE)
--   PARTITIONED BY (dt STRING)
-- 并已存在冻结的验证集十分位基线表:
--   fraud_risk.dim_fraud_psi_baseline(bin_idx INT, score_low DOUBLE, score_high DOUBLE, expected_pct DOUBLE, baseline_ref STRING)

-- ----------------------------------------------------------------------------
-- 第一部分：双阈值分层 + 2% 审核容量截断 + 工单优先级落盘
-- ----------------------------------------------------------------------------
WITH raw_classified AS (
    SELECT
        dt,
        txn_id,
        relative_sec,
        amount,
        fraud_prob,
        CASE
            WHEN ${hivevar:block_threshold} < 1.0 AND fraud_prob >= ${hivevar:block_threshold} THEN '拦截'
            WHEN ${hivevar:review_threshold} < 1.0 AND fraud_prob >= ${hivevar:review_threshold} THEN '复核'
            ELSE '放行'
        END AS raw_action,
        COUNT(*) OVER (PARTITION BY dt) AS total_cnt
    FROM tmp_fraud_raw_scores_di
    WHERE dt = '${hivevar:dt}'
      AND fraud_prob IS NOT NULL
      AND fraud_prob >= 0.0
      AND fraud_prob <= 1.0
),
review_ranked AS (
    SELECT
        dt,
        txn_id,
        relative_sec,
        amount,
        fraud_prob,
        raw_action,
        total_cnt,
        CAST(FLOOR(total_cnt * ${hivevar:review_capacity}) AS INT) AS review_limit,
        CASE
            WHEN raw_action = '复核' THEN
                ROW_NUMBER() OVER (
                    PARTITION BY dt, raw_action
                    ORDER BY fraud_prob DESC, txn_id ASC
                )
            ELSE NULL
        END AS review_rank
    FROM raw_classified
),
final_decided AS (
    SELECT
        dt,
        txn_id,
        relative_sec,
        amount,
        fraud_prob,
        raw_action,
        review_rank,
        CASE
            WHEN raw_action = '复核' AND review_rank > review_limit THEN '放行'
            ELSE raw_action
        END AS final_action
    FROM review_ranked
)
INSERT OVERWRITE TABLE ads_fraud_scoring_decision_di PARTITION (dt = '${hivevar:dt}')
SELECT
    txn_id,
    relative_sec,
    amount,
    fraud_prob,
    raw_action,
    review_rank,
    final_action,
    CASE
        WHEN final_action IN ('拦截', '复核') THEN
            ROW_NUMBER() OVER (
                PARTITION BY dt, CASE WHEN final_action IN ('拦截', '复核') THEN 1 ELSE 0 END
                ORDER BY
                    CASE WHEN final_action = '拦截' THEN 1 ELSE 2 END ASC,
                    fraud_prob DESC,
                    txn_id ASC
            )
        ELSE NULL
    END AS priority_seq,
    CAST(${hivevar:review_threshold} AS DOUBLE) AS review_threshold,
    CAST(${hivevar:block_threshold} AS DOUBLE) AS block_threshold,
    CAST(${hivevar:review_capacity} AS DOUBLE) AS review_capacity,
    '${hivevar:model_version}' AS model_version,
    '${hivevar:run_id}' AS run_id
FROM final_decided;

-- ----------------------------------------------------------------------------
-- 第二部分：样本外 PSI 分箱计算（与验证集十分位基线比较）
-- 注：右边界仅在最后一个分箱采用闭区间 <= score_high（兼容 fraud_prob = 1.0）。
-- ----------------------------------------------------------------------------
WITH daily_scores AS (
    SELECT dt, fraud_prob
    FROM ads_fraud_scoring_decision_di
    WHERE dt = '${hivevar:dt}'
),
daily_total AS (
    SELECT dt, COUNT(*) AS sample_cnt
    FROM daily_scores
    GROUP BY dt
),
baseline_meta AS (
    SELECT
        bin_idx,
        score_low,
        score_high,
        expected_pct,
        baseline_ref,
        MAX(bin_idx) OVER () AS max_bin_idx
    FROM dim_fraud_psi_baseline
    WHERE baseline_ref = 'validation_deciles'
),
binned_counts AS (
    -- Hive 不支持在 LEFT JOIN ON 中写非等值范围/OR 条件；基线仅 10 个分箱，用 MAPJOIN + CROSS JOIN + 条件聚合实现零计数分箱保留
    SELECT /*+ MAPJOIN(b) */
        b.bin_idx,
        b.score_low,
        b.score_high,
        b.expected_pct,
        b.baseline_ref,
        SUM(
            CASE
                WHEN (b.bin_idx < b.max_bin_idx AND s.fraud_prob >= b.score_low AND s.fraud_prob < b.score_high)
                  OR (b.bin_idx = b.max_bin_idx AND s.fraud_prob >= b.score_low AND s.fraud_prob <= b.score_high)
                THEN 1
                ELSE 0
            END
        ) AS bin_cnt
    FROM baseline_meta b
    CROSS JOIN daily_scores s
    GROUP BY b.bin_idx, b.score_low, b.score_high, b.expected_pct, b.baseline_ref
),
raw_shares AS (
    SELECT
        c.bin_idx,
        c.score_low,
        c.score_high,
        c.expected_pct,
        c.baseline_ref,
        t.sample_cnt,
        CASE WHEN t.sample_cnt > 0 THEN CAST(c.bin_cnt AS DOUBLE) / t.sample_cnt ELSE 0.0 END AS actual_pct,
        CASE WHEN c.expected_pct < 1e-6 THEN 1e-6 ELSE c.expected_pct END AS exp_clipped,
        CASE
            WHEN (CASE WHEN t.sample_cnt > 0 THEN CAST(c.bin_cnt AS DOUBLE) / t.sample_cnt ELSE 0.0 END) < 1e-6
            THEN 1e-6
            ELSE (CASE WHEN t.sample_cnt > 0 THEN CAST(c.bin_cnt AS DOUBLE) / t.sample_cnt ELSE 0.0 END)
        END AS act_clipped
    FROM binned_counts c
    CROSS JOIN daily_total t
),
norm_shares AS (
    SELECT
        bin_idx,
        score_low,
        score_high,
        expected_pct,
        actual_pct,
        baseline_ref,
        sample_cnt,
        exp_clipped / SUM(exp_clipped) OVER () AS exp_norm,
        act_clipped / SUM(act_clipped) OVER () AS act_norm
    FROM raw_shares
),
psi_calc AS (
    SELECT
        bin_idx,
        score_low,
        score_high,
        expected_pct,
        actual_pct,
        (act_norm - exp_norm) * LN(act_norm / exp_norm) AS bin_psi,
        SUM((act_norm - exp_norm) * LN(act_norm / exp_norm)) OVER () AS total_psi,
        baseline_ref,
        sample_cnt
    FROM norm_shares
)
INSERT OVERWRITE TABLE ads_fraud_psi_daily PARTITION (dt = '${hivevar:dt}')
SELECT
    bin_idx,
    score_low,
    score_high,
    expected_pct,
    actual_pct,
    bin_psi,
    total_psi,
    CASE
        WHEN total_psi < ${hivevar:psi_warn} THEN '稳定'
        WHEN total_psi < ${hivevar:psi_alert} THEN '轻度漂移'
        ELSE '明显漂移'
    END AS psi_status,
    baseline_ref,
    sample_cnt,
    CAST(${hivevar:psi_warn} AS DOUBLE) AS psi_warn_threshold,
    CAST(${hivevar:psi_alert} AS DOUBLE) AS psi_alert_threshold
FROM psi_calc
ORDER BY bin_idx;
