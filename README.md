<div align="center">

# 交易反欺诈识别与风险决策

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Live Portal](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-222222?logo=githubpages&logoColor=white)](https://hajimider.github.io/fraud_risk_intermediate/)
[![Hive SQL](https://img.shields.io/badge/Hive%20SQL-3%2F3%20PASS-FDEE21?logo=apachehive&logoColor=black)](sql/hive/README.md)
[![Linux](https://img.shields.io/badge/Linux-批量打分%20%2B%20PSI%20告警-FCC624?logo=linux&logoColor=black)](scripts/run_batch_scoring.sh)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%7C%20全列画像-4169E1?logo=postgresql&logoColor=white)](sql/fraud_eda.sql)
[![Tests](https://img.shields.io/badge/Pytest-54%20passed-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Ruff](https://img.shields.io/badge/Ruff-checked-261230?logo=ruff&logoColor=white)](pyproject.toml)

[策略评审备忘录](docs/business_review_memo.md) · [策略重设计报告](reports/three_tier_disposition_report.md) · [工单样例 CSV](outputs/ops_case_queue_sample.csv) · [在线静态门户](https://hajimider.github.io/fraud_risk_intermediate/) · [本地工程验证](#本地工程验证与复现)

</div>

---

个人专题研究｜公开 ULB 约两天信用卡交易数据｜离线反欺诈阈值策略与成本敏感性原型（测试集仅 54 笔欺诈、成本降幅为离线假设模拟非真实挽损）。

## 一、业务策略与核心发现

### 1. 业务痛点与 KPI 口径

欺诈交易在全部信用卡流水中仅占 `0.173%`（284,807 笔含 492 笔欺诈），单一 ROC-AUC 难以直接支撑人工审核排班与误拦体验控制。本项目面向模拟的发卡行风控策略与人工核查团队，明确区分**北极星指标**（净风险损失降低：真实口径须涵盖拒付追回、误拦好客流失与人工审核工时成本，当前以成本公式离线模拟）与**技术代理指标**（PR-AUC / AP `0.7684`、时间块 Bootstrap 95% CI `[0.6304, 0.8831]`、分层命中率与漏判金额集中度）。类别加权模型输出为**风险排序分**而非已校准概率，匿名 PCA 特征 `V1–V28` 不做业务因果归因。

### 2. 核心策略复盘：为何砍掉负贡献复核带

按唯一 `Time` 升序切分（同秒不拆），将验证集（`47,995` 笔 / `57` 笔欺诈）寻优的双阈值原样冻结到独立测试集（`43,838` 笔 / `54` 笔欺诈）后，暴露出**原三层复核带净亏损**与**验证集重寻优过拟合**两个关键问题：

| 策略方案 | 复核阈值 | 拦截阈值 | 拦截（笔 / 命中） | 复核（笔 / 命中） | 复核层净贡献 | 模拟成本 | 较全放行降本 | 95% 时间块 CI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Policy 0：全部放行基线 | 1.000000 | 1.000000 | 0 / 0 | 0 / 0 | +0.00 | 6,194.80 | 0.00% | [0.00%, 0.00%] |
| Policy 1：原三层（验证集冻结，cap=2.0%） | 0.231300 | 0.916656 | 50 / 41 | **107 / 1** | **-155.78** | 2,583.18 | **58.30%** | [41.35%, 79.69%] |
| **Policy 2：重构二层（去复核，冻结拦截线）** | 0.916656 | 0.916656 | 50 / 41 | **0 / 0** | +0.00 | **2,427.40** | **60.82%** | [44.79%, 84.34%] |
| Policy 2b：验证集重寻优二层（cap=0.0%） | 0.231300 | 0.231300 | 157 / 42 | 0 / 0 | +0.00 | 3,051.09 | 50.75% | [26.87%, 64.30%] |
| Policy 3a–3c：拦截线下收紧复核（0.1%–0.5%） | 0.131–0.502 | 0.916656 | 50 / 41 | 27–185 / 0–2 | **-42.12 至 -271.05** | 2,469.52–2,698.45 | 56.44%–60.14% | 详见策略报告 |
| Policy 3d：验证集重寻优三层（cap=0.1%） | 0.231300 | 0.332446 | 112 / 41 | 43 / 1 | -55.94 | 2,855.34 | 53.91% | [33.86%, 69.60%] |

- **原三层失败归因**：测试集复核层送入 `107` 笔仅命中 `1` 笔欺诈（命中率 `0.935%`，金额 `12.31`），净贡献 **`-155.78`**（95% CI `[-186.23, -127.47]`）；整体 `58.30%` 降本几乎全靠高精准拦截层（`50` 笔命中 `41` 笔，精准率 `82.00%`，净贡献 **`+3,767.40`**）。
- **重构二层收益**：去掉负贡献复核带并冻结 `block_threshold = 0.916656`（Policy 2），模拟成本降至 `2,427.40`（降本 **`60.82%`**，CI `[44.79%, 84.34%]`），较原三层净增 **`+155.78`（`+2.51 pp`）** 且人工审核量为零。
- **反面教训（验证集过拟合）**：原验证集复核带恰好含 `9` 笔欺诈，直接重寻优二层阈值（Policy 2b）会把拦截线下压至 `0.231300`，导致测试集误拦飙升至 **`115` 笔**、降本跌至 `50.75%`；在高误拦摩擦（`false_block_cost_ratio = 0.50`，单笔 `50.0`）下更在 **`9/36`** 网格反亏 **`-30.93%`**。

### 3. 稳健性边界：乐观偏差、漏损集中度与成本失效域

- **验证集 `+31.54 pp` 乐观偏差**：在 `36` 个验证时间块上执行 `100` 次重采样并重搜阈值，验证 vs 测试降本中位数为 **`90.78% vs 58.40%`**，且 **`81.0%`** 的重采样复核带在测试集净负（`12.0%` 坍缩为二层），表明同一验证集同时选模型与搜阈值会高估收益。
- **漏判金额高度集中**：Policy 1 直接放行漏判 `12` 笔总金额 `2,360.09`（下限计损 `2,361.09`），**前 3 笔（`1,096.99` / `634.30` / `357.95`）占 `88.49%`**，前 5 笔占 **`98.21%`**；这些样本排序分均低于 `0.10`，仅靠调整复核线无法召回。
- **复核在 `36/36` 成本网格全负**：横跨 `false_block_cost_ratio`（`0.03–0.50`）、`manual_review_unit_cost`（`0.5–3.0`）与 `capacity_cap`（`0.001–0.02`），Policy 1 与 Policy 3b 的复核层在 **`36/36`（100%）** 情景均为负贡献；Policy 1 单笔审核盈亏平衡成本须 **`< 0.11`**。相比之下，Policy 2 在全部 36 组情景下均保持正向降本（`54.42%–61.25%`）。
- **成本公式与参数（离线假设）**：`模拟成本 = 漏放欺诈金额加权损失（单笔下限 1） + 预计误拦正常笔数 × 6 + 人工复核笔数 × 1.5`，假设人工复核欺诈召回率 `90%`、正常误判率 `1%`、容量上限 `2%`。

### 4. 下游工单交付物、闭环字段与灰度治理设计

| 交付物 | 内容与业务用途 |
| :--- | :--- |
| [`docs/business_review_memo.md`](docs/business_review_memo.md) | 业务需求（BRD）、北极星/代理指标口径、策略对照、过拟合复盘、成本失效边界及上线灰度/回滚设计稿（**明确标注“设计方案，未真实上线”**） |
| [`reports/three_tier_disposition_report.md`](reports/three_tier_disposition_report.md) | 三层 vs 重构二层重设计、漏判集中度、100 次重采样乐观偏差与成本网格全量分析报告 |
| [`outputs/ops_case_queue_sample.csv`](outputs/ops_case_queue_sample.csv) | **80 笔高优工单样例**（50 笔 `BLOCK` + 30 笔 `REVIEW`），含旧三层/新二层双列对照、**零 `Class` 标签泄漏**，并预留 4 个必回传闭环字段：`analyst_label`、`cardholder_friction_flag`、`chargeback_recovery_amt`、`case_closed_flag` |
| [`outputs/threshold_cost_sensitivity.csv`](outputs/threshold_cost_sensitivity.csv) | 180 行策略 × 成本网格 × 500 次时间块 Bootstrap 95% CI 敏感性明细表 |
| [`reports/alert_queue.csv`](reports/alert_queue.csv) | 冻结原三层基线导出的全量 157 条测试集告警工单（50 拦截 + 107 复核） |
| [`docs/业务分析报告.md`](docs/业务分析报告.md) | 基线建模、探索性分析与早期策略复盘归档 |

> [!WARNING]
> **上线灰度与回滚说明（设计方案，未真实上线）**：任何真实部署须依次经过影子模式观察 → 5%/10% 小流量灰度 → 误拦客诉率/单日拦截率/PSI（须叠加实测标签滞后回传监测）触发熔断与回滚。本项目仅完成离线回测与本地工程验证。

---

## 二、本地工程验证与复现

以下模块支撑上述离线研究的可复现工程链路，均属**本地离线工程验证，非线上生产拦截**。

### 1. 静态交互门户与基线指标总览

![ULB 交易反欺诈静态交互门户总览（Apache ECharts）：核心指标、36 小时欺诈波动与风险概览](docs/images/portal_overview.png)

零后端 Apache ECharts 静态交互门户（[在线访问](https://hajimider.github.io/fraud_risk_intermediate/)，源码 [`portal/index.html`](portal/index.html)，由 [`scripts/build_portal.py`](scripts/build_portal.py) 编译）直读 `reports/` 汇总产物，包含数据画像与风险概览、模型评估与特征解释、双阈值决策与成本模拟、PSI 漂移监控与时间切分 4 个视图。仓库同时兼容保留 [`dashboard.py`](dashboard.py) Streamlit 看板入口供回归测试。

| 测试集基线指标（冻结 Policy 1） | 结果 | 口径说明 |
| :--- | ---: | :--- |
| 平均精确率 (AP) | 0.7684 | 独立测试段（85%–100%，43,838 笔，54 笔欺诈）；500 次时间块 Bootstrap（600s / 37 块，每轮限容 2%）95% CI `[0.6304, 0.8831]` |
| ROC-AUC | 0.9783 | 同秒不拆的时间外测试段 |
| 精确率 / 召回率 | 26.75% / 77.78% | 冻结复核阈值 `0.231300` 作告警线（含复核与拦截，F1 = `0.3981`；TP 42 / FN 12 / FP 115 / TN 43,669） |
| 冻结策略模拟成本 | 2,583.18 | 较全部放行假设（`6,194.80`）下降 `58.30%`，CI `[41.35%, 79.69%]`（离线假设模拟，非真实挽损）；重构二层 Policy 2 为 `2,427.40`（`60.82%`） |
| 测试集复核率 | 0.244% | `107` 笔复核（占 2% 上限的 12.2%，仅命中 1 笔欺诈，净贡献 `-155.78`），`50` 笔直接拦截 |
| 评分分布 PSI | 0.0076 | 验证 vs 测试十分位主口径（经验性漂移监控参考线 `0.10`，不构成漂移无害或长期稳定证明）；训练 vs 测试对照 `0.0950` |

### 2. 实验链路、PostgreSQL 画像与防泄漏设计

[![交易反欺诈分析流程：数据检查、时间切分、模型比较与风险决策](docs/images/fraud-analysis-flow.png)](docs/images/fraud-analysis-flow.png)

- **时间切分防泄漏**：按唯一 `Time` 升序切分，同秒记录不拆分——训练集 `0%–70%`（`192,974` 笔 / `381` 笔欺诈，`0–129,937s`）、验证集 `70%–85%`（`47,995` 笔 / `57` 笔欺诈，`129,938–150,823s`）、测试集 `85%–100%`（`43,838` 笔 / `54` 笔欺诈，`150,824–172,792s`）。
- **PostgreSQL 全列画像**（[`sql/fraud_eda.sql`](sql/fraud_eda.sql)、[`sql_analysis.py`](sql_analysis.py)）：仅针对训练集通过 `COPY FROM STDIN` 导入事务级临时表（`TEMP TABLE ... ON COMMIT DROP`），执行整行 `GROUP BY t` 全列精确去重（`705` 行重复，三列键重复 `3,733` 行）、`COUNT(*) FILTER` 缺失统计（`0` 缺失）与 `TRUNC("Time" / 3600.0)::INTEGER` 小时分桶（小时图剔除不足半小时的第 36 小时，保留第 0–35 小时共 `192,231` 笔）。正常交易金额均值 `89.43` / 中位数 `22.90`，欺诈均值 `116.42` / 中位数 `11.40`（`187/381` 笔落在 0–10 区间）。
- **高分尾部加密网格**：`0%–96%` 步长 `4%`，`96%–99%` 步长 `0.05%`，`99%–100%` 步长 `0.01%`，适配极端不平衡场景下的高分尾部搜索。

### 3. 模型对照、PSI 漂移监控与去重敏感性

[![模型评估与特征解释：逻辑回归 vs XGBoost 性能对照、测试集混淆矩阵与指标明细](docs/images/portal_models.png)](docs/images/portal_models.png)

| 模型 | 验证 PR-AUC | 验证 ROC-AUC | 原测试 PR-AUC | 训练去重测试 PR-AUC | 变化 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 类别加权逻辑回归（`StandardScaler` 管道） | 0.8046 | 0.9818 | 0.7160 | 0.7210 | +0.0049 |
| 类别加权 XGBoost（160 棵树，未标准化） | **0.8224** | **0.9824** | **0.7684** | 0.7634 | -0.0050 |

评估段去重敏感性（按时间保留首笔、按去重后笔数重新限容）：验证集全字段/特征去重分别剔除 `191 / 1,029` 笔，PR-AUC 均为 `0.8188`、成本 `912.40`；测试集分别剔除 `185 / 952` 笔，PR-AUC 均为 `0.7686`、成本 `2,578.50`。特征侧，逻辑回归标准化系数靠前为 `Amount`（`+1.83`）、`V4`（`+1.15`）、`V14`（`-1.06`）、`V12`（`-1.05`）；XGBoost 平均分裂增益占比前四为 `V14`（`0.36`）、`V10`（`0.10`）、`V4`（`0.05`）、`V12`（`0.04`）。

[![PSI 漂移监控与时间切分：验证 vs 测试主口径、十分位分箱占比与单箱 PSI 贡献](docs/images/portal_monitoring.png)](docs/images/portal_monitoring.png)

静态门户以样本外 **验证集 vs 测试集十分位评分对比** 为主口径，**PSI = 0.0076**，低于 0.10 经验参考线（不构成漂移无害或长期稳定证明）；训练集 vs 测试集样本内对照为 **0.0950**（受训练拟合效应影响，不宜直接解释为时序漂移）。

[![双阈值决策与成本模拟：冻结阈值、三层动作复盘、模拟成本对比与成本归因](docs/images/portal_policy.png)](docs/images/portal_policy.png)

验证集 3×3 敏感性重搜（赔付倍率 `0.5×/1×/2×` × 误拦成本 `3/6/12`）中 `8/9` 组选定 `0.231300 / 0.916656`，仅「`2× / 3`」取消复核层直接拦截 `157` 笔，成本落在 `1,371.84–5,067.18`（降幅 `52.79%–60.08%`）。

### 4. 数仓迁移、Linux 批处理告警与可选 AI 模块

- **Hive SQL 迁移包（3/3 PASS）**：[`sql/hive/`](sql/hive/README.md) 包含 ORC/dt 分区 DDL、训练画像、双阈值 + 容量截断 + PSI 计算共 3 份 `.hql`，已在本地 Docker `hive-metastore`（`apache/hive:4.0.0`）+ `spark-thrift`（`apache/spark:3.5.6`）共享 `hive-warehouse` 卷环境下通过 Beeline 端到端实跑验证。
- **Linux 离线批处理 + PSI 告警**：[`scripts/run_batch_scoring.sh`](scripts/run_batch_scoring.sh)（LF + `set -euo pipefail`）串联前置检查、调用 `run.py score` 执行批量打分与容量截断，并输出验证集十分位 PSI 漂移告警（退出码 `3` 表示明显漂移）；定时调度示例见 [`scripts/crontab.example`](scripts/crontab.example)。
- **可选 AI 摘要模块**：[`ai_assistant.py`](ai_assistant.py) 仅基于脱敏汇总指标调用文本摘要或返回离线模板，并非反欺诈大模型，不上传原始明细，也不参与打分与拦截。

### 5. 快速开始与复现命令

需要 Python 3.10+。浏览已有 `reports/` / `outputs/` 结果或 [在线门户](https://hajimider.github.io/fraud_risk_intermediate/) 无需启动数据库；运行 `train` / `demo` 需准备 PostgreSQL 实例并配置 `.env` 中的 `DATABASE_URL`（参考 [`.env.example`](.env.example) 与 [运行与部署](docs/运行与部署.md)）。

```bash
python -m pip install -r requirements.txt
# 编译零后端 Apache ECharts 静态交互门户
python scripts/build_portal.py

# 使用 Kaggle 原始数据复现训练与本地工件导出（输出 artifacts/model_bundle.joblib）
python run.py train --data data/creditcard.csv --trees 160 --seed 42
# 离线批量评分（自动忽略输入 Class 列并执行复核容量截断）
python run.py score --input new_transactions.csv --bundle artifacts/model_bundle.joblib --output reports/new_alert_queue.csv
# 合成数据演示（写入 reports/demo，不覆盖真实 ULB 报告）
python run.py demo

# 代码检查与测试（CI：Linux + postgres:16-alpine 跑全量；Windows 校验非 UTF-8 编码 + 非 PG 用例）
python -m ruff check --no-cache .
python -m pytest -p no:cacheprovider -v -m "not postgres"
python -m pytest tests/test_policy_sensitivity.py -q
```

### 6. 目录结构

```text
fraud_risk_intermediate/
├── docs/
│   ├── business_review_memo.md         # 业务策略评审备忘录（BRD、对照复盘、闭环与灰度设计稿）
│   ├── 业务分析报告.md / 运行与部署.md   # 既有基线分析与部署说明
│   └── images/                         # 流程图与静态门户截图
├── outputs/
│   ├── threshold_cost_sensitivity.csv  # 180 行策略 × 成本网格 × 时间块 Bootstrap CI
│   └── ops_case_queue_sample.csv       # 80 笔高优工单样例（含闭环 4 字段、零 Class 泄漏）
├── reports/
│   ├── three_tier_disposition_report.md # 三层 vs 重构二层重设计与敏感性分析报告
│   ├── latest.json / hour_profile.csv  # 冻结基线汇总报告与小时画像
│   └── alert_queue.csv                 # 原三层 157 条测试集告警工单
├── src/policy_sensitivity.py           # 策略重设计、成本网格、乐观偏差与工单样例生成
├── fraud_model.py / experiments.py / scoring.py / sql_analysis.py / run.py
├── sql/                                # PostgreSQL 全列画像与 Hive SQL 迁移包（3/3 PASS）
├── scripts/                            # 静态门户编译、Linux 批处理 + PSI 告警与 crontab 示例
├── portal/index.html                   # Apache ECharts 静态交互门户（GitHub Pages）
├── dashboard.py / ai_assistant.py      # Streamlit 兼容看板与可选脱敏摘要模块
├── notebooks/                          # ULB 建模分析 Notebook
└── tests/                              # 核心、评分、运维/Hive 与策略敏感性测试套件
```

`data/**/*.csv`、`reports/test_scores.csv`、`reports/demo/` 与 `artifacts/model_bundle.joblib` 均已被 `.gitignore` 忽略；`outputs/*.csv` 与 `reports/three_tier_disposition_report.md` 正常纳入版本管理。

### 7. 已知局限

- 数据仅覆盖约 48 小时，**测试集仅 54 笔欺诈**，AP 95% 区间（`[0.6304, 0.8831]`）与降本区间（`[41.35%, 79.69%]`）均偏宽，无法外推至跨月稳定性。
- **`58.30%` / `60.82%`** 降本幅度均是基于预设参数的**离线成本矩阵模拟**（较全放行基线），不代表真实拒付挽损或替换既有生产规则后的增量收益。
- 同一验证集同时选模型与搜双阈值存在多重比较乐观偏差（`+31.54 pp`）；**复核层 `107` 笔仅命中 `1` 笔欺诈（净贡献 `-155.78`）**，在 `36/36` 成本网格为负。
- 样本外验证 vs 测试评分 PSI 为 `0.0076`，训练集 vs 测试集对照为 `0.0950`。**PSI 仅为经验性分布漂移监控指标，低于 0.10 不构成漂移无害或跨周期稳健的证明**。
- 模型输出为类别加权**风险排序分**而非已校准概率；`V1–V28` 为匿名主成分无法做业务归因；AI Assistant 仅为可选摘要模块，非反欺诈大模型。
- 全链路均属离线回测与本地工程验证，不含账龄/Vintage、拒绝推断或实时滑窗特征。

## 参考资料

- 数据集：[Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 参考资料：[Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook)
- 部署与运维：[运行与部署](docs/运行与部署.md) · [Hive SQL 迁移包](sql/hive/README.md)
