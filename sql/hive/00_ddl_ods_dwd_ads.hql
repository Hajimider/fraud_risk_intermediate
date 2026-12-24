-- ============================================================================
-- 00_ddl_ods_dwd_ads.hql
-- 标准 Hive 分区表 DDL（ORC + SNAPPY 压缩，按 dt 分区）
-- 覆盖层级：ODS 原始交易明细 -> DWD 清洗交易明细 -> ADS 批量打分与决策队列 -> ADS PSI 监控日表
-- 注：ULB 公开数据集为离线回测快照，以下 DDL 用于数仓分层迁移示例，不代表线上实时拦截库。
-- ============================================================================

CREATE DATABASE IF NOT EXISTS fraud_risk;
USE fraud_risk;

-- 1. ODS：原始交易流水表（对齐 ULB creditcard.csv 字段）
CREATE TABLE IF NOT EXISTS ods_ulb_creditcard_txn_di (
    txn_id        STRING COMMENT '交易唯一标识（离线导入可由批次号+行号生成）',
    relative_sec  DOUBLE COMMENT '相对首笔交易经过秒数（原字段 Time）',
    v1            DOUBLE COMMENT '匿名 PCA 特征 V1',
    v2            DOUBLE COMMENT '匿名 PCA 特征 V2',
    v3            DOUBLE COMMENT '匿名 PCA 特征 V3',
    v4            DOUBLE COMMENT '匿名 PCA 特征 V4',
    v5            DOUBLE COMMENT '匿名 PCA 特征 V5',
    v6            DOUBLE COMMENT '匿名 PCA 特征 V6',
    v7            DOUBLE COMMENT '匿名 PCA 特征 V7',
    v8            DOUBLE COMMENT '匿名 PCA 特征 V8',
    v9            DOUBLE COMMENT '匿名 PCA 特征 V9',
    v10           DOUBLE COMMENT '匿名 PCA 特征 V10',
    v11           DOUBLE COMMENT '匿名 PCA 特征 V11',
    v12           DOUBLE COMMENT '匿名 PCA 特征 V12',
    v13           DOUBLE COMMENT '匿名 PCA 特征 V13',
    v14           DOUBLE COMMENT '匿名 PCA 特征 V14',
    v15           DOUBLE COMMENT '匿名 PCA 特征 V15',
    v16           DOUBLE COMMENT '匿名 PCA 特征 V16',
    v17           DOUBLE COMMENT '匿名 PCA 特征 V17',
    v18           DOUBLE COMMENT '匿名 PCA 特征 V18',
    v19           DOUBLE COMMENT '匿名 PCA 特征 V19',
    v20           DOUBLE COMMENT '匿名 PCA 特征 V20',
    v21           DOUBLE COMMENT '匿名 PCA 特征 V21',
    v22           DOUBLE COMMENT '匿名 PCA 特征 V22',
    v23           DOUBLE COMMENT '匿名 PCA 特征 V23',
    v24           DOUBLE COMMENT '匿名 PCA 特征 V24',
    v25           DOUBLE COMMENT '匿名 PCA 特征 V25',
    v26           DOUBLE COMMENT '匿名 PCA 特征 V26',
    v27           DOUBLE COMMENT '匿名 PCA 特征 V27',
    v28           DOUBLE COMMENT '匿名 PCA 特征 V28',
    amount        DOUBLE COMMENT '交易金额（原字段 Amount，非负）',
    is_fraud      INT    COMMENT '欺诈标签（0=正常，1=欺诈；新批次打分可为 NULL）',
    ingest_ts     STRING COMMENT '数据入湖时间（ISO-8601）'
)
COMMENT 'ULB 交易反欺诈原始明细表（ODS）'
PARTITIONED BY (dt STRING COMMENT '业务/批次分区日期 yyyy-MM-dd')
STORED AS ORC
TBLPROPERTIES ('orc.compress'='SNAPPY');

-- 2. DWD：交易明细宽表（含衍生小时桶、金额分箱及时间切分角色）
CREATE TABLE IF NOT EXISTS dwd_fraud_txn_detail_di (
    txn_id            STRING COMMENT '交易唯一标识',
    relative_sec      DOUBLE COMMENT '相对秒数（Time）',
    relative_hour     INT    COMMENT '相对小时桶 FLOOR(Time / 3600)',
    amount            DOUBLE COMMENT '交易金额',
    amount_band       STRING COMMENT '金额区间（0–10/10–50/50–100/100–500/500+/缺失）',
    is_fraud          INT    COMMENT '欺诈标签（0/1/NULL）',
    split_role        STRING COMMENT '数据集切分标识（train/validation/test/batch）',
    is_exact_dup_flag INT    COMMENT '全字段重复标记（0=首笔保留，1=重复）',
    v1                DOUBLE,
    v2                DOUBLE,
    v3                DOUBLE,
    v4                DOUBLE,
    v5                DOUBLE,
    v6                DOUBLE,
    v7                DOUBLE,
    v8                DOUBLE,
    v9                DOUBLE,
    v10               DOUBLE,
    v11               DOUBLE,
    v12               DOUBLE,
    v13               DOUBLE,
    v14               DOUBLE,
    v15               DOUBLE,
    v16               DOUBLE,
    v17               DOUBLE,
    v18               DOUBLE,
    v19               DOUBLE,
    v20               DOUBLE,
    v21               DOUBLE,
    v22               DOUBLE,
    v23               DOUBLE,
    v24               DOUBLE,
    v25               DOUBLE,
    v26               DOUBLE,
    v27               DOUBLE,
    v28               DOUBLE
)
COMMENT '交易反欺诈清洗与画像明细表（DWD）'
PARTITIONED BY (dt STRING COMMENT '业务/批次分区日期 yyyy-MM-dd')
STORED AS ORC
TBLPROPERTIES ('orc.compress'='SNAPPY');

-- 3. ADS：模型离线批量打分与双阈值风险决策队列
CREATE TABLE IF NOT EXISTS ads_fraud_scoring_decision_di (
    txn_id            STRING COMMENT '交易唯一标识',
    relative_sec      DOUBLE COMMENT '相对秒数（Time）',
    amount            DOUBLE COMMENT '交易金额',
    fraud_prob        DOUBLE COMMENT '模型输出风险评分（float64，[0,1]，类别加权后仅用于排序切线）',
    raw_action        STRING COMMENT '容量截断前动作（放行/复核/拦截）',
    review_rank       INT    COMMENT '复核候选池内风险降序排名（非复核为 NULL）',
    final_action      STRING COMMENT '2% 容量截断后最终动作（放行/复核/拦截）',
    priority_seq      INT    COMMENT '工单队列优先级序号（仅拦截/复核有值，放行为 NULL）',
    review_threshold  DOUBLE COMMENT '冻结复核阈值（如 0.231300）',
    block_threshold   DOUBLE COMMENT '冻结拦截阈值（如 0.916656）',
    review_capacity   DOUBLE COMMENT '人工复核容量上限（如 0.02）',
    model_version     STRING COMMENT '模型工件版本/训练运行标识',
    run_id            STRING COMMENT '批处理任务运行 ID'
)
COMMENT '交易反欺诈批量打分与双阈值决策队列（ADS）'
PARTITIONED BY (dt STRING COMMENT '打分批次日期 yyyy-MM-dd')
STORED AS ORC
TBLPROPERTIES ('orc.compress'='SNAPPY');

-- 4. ADS：模型评分稳定性 PSI 监控日表
CREATE TABLE IF NOT EXISTS ads_fraud_psi_daily (
    bin_idx             INT    COMMENT '分箱序号（1..N）',
    score_low           DOUBLE COMMENT '分箱评分下界',
    score_high          DOUBLE COMMENT '分箱评分上界',
    expected_pct        DOUBLE COMMENT '基准集（验证集）分箱占比',
    actual_pct          DOUBLE COMMENT '当期打分集分箱占比',
    bin_psi             DOUBLE COMMENT '分箱 PSI 贡献（占比下限 1e-6 归一化后计算）',
    total_psi           DOUBLE COMMENT '当日总 PSI',
    psi_status          STRING COMMENT '稳定性状态（稳定/轻度漂移/明显漂移）',
    baseline_ref        STRING COMMENT '基线口径（如 validation_deciles）',
    sample_cnt          BIGINT COMMENT '当日打分总笔数',
    psi_warn_threshold  DOUBLE COMMENT '预警阈值（默认 0.10）',
    psi_alert_threshold DOUBLE COMMENT '告警阈值（默认 0.25）'
)
COMMENT '交易反欺诈模型评分稳定性 PSI 监控日表（ADS）'
PARTITIONED BY (dt STRING COMMENT '监控批次日期 yyyy-MM-dd')
STORED AS ORC
TBLPROPERTIES ('orc.compress'='SNAPPY');
