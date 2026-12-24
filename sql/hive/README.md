# Hive SQL 迁移包说明

本目录将本地 PostgreSQL 数据画像与离线决策逻辑迁移为标准 Hive SQL（ORC + SNAPPY、按 `dt` 分区），便于在 Hadoop/Hive 数仓环境中复现批处理风控链路。

## 文件清单

| 文件 | 用途 |
| :--- | :--- |
| `00_ddl_ods_dwd_ads.hql` | 分区表 DDL：`ods_ulb_creditcard_txn_di`、`dwd_fraud_txn_detail_di`、`ads_fraud_scoring_decision_di`、`ads_fraud_psi_daily` |
| `01_train_profile_and_eda.hql` | 对齐 `sql/fraud_eda.sql` 的训练段质量检查、相对小时趋势（含末小时不足 1800s 排除）与金额分箱分布，含分区裁剪与防时间穿越边界 |
| `02_scoring_decision_and_psi.hql` | 双阈值风险分层（放行/复核/拦截）、2% 审核容量截断（`ROW_NUMBER()`）、告警队列排序及样本外 PSI 分箱计算 |

## PostgreSQL vs Hive 语法差异对照

| 场景 | 本地 PostgreSQL (`sql/fraud_eda.sql`) | 标准 Hive SQL (`sql/hive/*.hql`) |
| :--- | :--- | :--- |
| 整点小时桶 | `TRUNC("Time" / 3600.0)::INTEGER` | `CAST(FLOOR(relative_sec / 3600.0) AS INT)` |
| 缺失值累加 | `COUNT(*) FILTER (WHERE "Time" IS NULL) + COUNT(*) FILTER (WHERE "Amount" IS NULL) + COUNT(*) FILTER (WHERE "Class" IS NULL)` | `SUM(CASE WHEN col IS NULL THEN 1 ELSE 0 END)` |
| 空值分组与排序 | `GROUP BY`（NULL 归为同组）、`ORDER BY ... NULLS FIRST` | `GROUP BY`（或 `t.relative_sec <=> k.relative_sec` 空值安全相等） |
| 全字段去重检测 | 原生整行 `GROUP BY t`（全列导入临时表，无 `rowid` 与 UDF 依赖） | 显式按 `relative_sec, amount, is_fraud, v1..v28` 做 `GROUP BY`（无 `rowid` 与 UDF 依赖） |
| 显式笛卡尔积 | `FROM transactions CROSS JOIN final` | 显式 `CROSS JOIN final_ts f` |
| 分区与防穿越 | 事务级临时表只灌入训练集（全列 `COPY FROM STDIN`） | `WHERE dt = '${hivevar:dt}' AND relative_sec <= ${hivevar:train_end_sec}` |
| 容量截断与排序 | Pandas/NumPy `apply_review_limit` | `ROW_NUMBER() OVER (PARTITION BY dt, raw_action ORDER BY fraud_prob DESC, txn_id ASC)` |
| 对数函数 | Python `np.log(...)` | Hive 内建 `LN(...)` |
| 存储格式 | `TEMP TABLE ... ON COMMIT DROP`（PostgreSQL） | `PARTITIONED BY (dt STRING) STORED AS ORC` + SNAPPY |

## 运行示例

```bash
# 1. 建库建表
beeline -u "jdbc:hive2://localhost:10000/default" -f sql/hive/00_ddl_ods_dwd_ads.hql

# 2. 训练段画像（以 ULB 0%–70% 截止 129,937 秒为例）
beeline -u "jdbc:hive2://localhost:10000/fraud_risk" \
  --hivevar dt=2026-01-01 \
  --hivevar train_end_sec=129937 \
  --hivevar min_final_hour_sec=1800 \
  -f sql/hive/01_train_profile_and_eda.hql

# 3. 批量打分后执行双阈值决策、2% 容量截断与 PSI 监控
beeline -u "jdbc:hive2://localhost:10000/fraud_risk" \
  --hivevar dt=2026-01-01 \
  --hivevar review_threshold=0.23130010354516914 \
  --hivevar block_threshold=0.9166561165451608 \
  --hivevar review_capacity=0.02 \
  --hivevar model_version=xgboost_v1_trees160_seed42 \
  --hivevar run_id=hive_batch_20260101 \
  --hivevar psi_warn=0.10 \
  --hivevar psi_alert=0.25 \
  -f sql/hive/02_scoring_decision_and_psi.hql
```

> 验证说明：全部 3 份 `.hql`（`00` DDL、`01` 训练段画像、`02` 双阈值分层 + 2% 容量截断 + `MAPJOIN` 分箱 PSI）已在本地 Docker `hive-metastore`（`apache/hive:4.0.0`）+ `spark-thrift`（`apache/spark:3.5.6`）共享 `hive-warehouse` 卷环境下通过 Beeline 端到端实跑验证（3/3 PASS）。GitHub CI 未内置 Hive 集群，仓库侧以 `tests/test_ops_and_hive.py` 保障分区字段、LF 换行与无非标准专属语法残留；迁移至生产集群前需按实际表空间名、临时打分表路径及基线分箱表 `dim_fraud_psi_baseline` 对齐配置。

## 数据与业务边界说明

- **离线回测模拟，非线上实时拦截**：当前项目中的 58.30% 成本降幅基于离线赔付假设与冻结测试集回测得出，`scripts/run_batch_scoring.sh` 与 Hive SQL 均为 T+1 离线批量打分与决策调度链路，不具备毫秒级线上交易阻断能力。
- **匿名 PCA 特征限制**：ULB 公开数据集中的 `V1`–`V28` 均为脱敏 PCA 主成分，仅提供统计排序能力，无法定位具体商户、设备指纹、地理位置、卡BIN或业务规则归因。
- **与真实生产风控体系的差异**：
  1. **样本跨度与标签延迟**：ULB 仅覆盖约 48 小时（测试集 54 笔欺诈），而真实信用卡风控需考虑 30–90 天甚至更长的账龄观察期（Vintage / 逾期迁移）及拒付标签回传延迟。
  2. **拒绝推断缺失**：本数据集只有已入账交易的已知标签，未涉及生产审批/风控拦截后缺失真实结果所需的拒绝推断（Reject Inference）。
  3. **无实时图谱与滑窗特征**：生产反欺诈通常依赖 Flink/Redis 计算近 1min/5min/1h 设备与账户频次、金额突增及关联网络特征，而非静态批处理单表。
