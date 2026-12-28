<div align="center">

# 交易反欺诈识别与风险决策

ULB 信用卡数据离线风控实验：Hive SQL 迁移（3/3 PASS）、按时间切分建模、双阈值策略、Linux 批量打分 + PSI 告警与 ECharts 静态决策门户

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Live Portal](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-222222?logo=githubpages&logoColor=white)](https://hajimider.github.io/fraud_risk_intermediate/)
[![Hive SQL](https://img.shields.io/badge/Hive%20SQL-3%2F3%20PASS-FDEE21?logo=apachehive&logoColor=black)](sql/hive/README.md)
[![Linux](https://img.shields.io/badge/Linux-批量打分%20%2B%20PSI%20告警-FCC624?logo=linux&logoColor=black)](scripts/run_batch_scoring.sh)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%7C%20全列画像-4169E1?logo=postgresql&logoColor=white)](sql/fraud_eda.sql)
[![Tests](https://img.shields.io/badge/Pytest-54%20passed-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Ruff](https://img.shields.io/badge/Ruff-checked-261230?logo=ruff&logoColor=white)](pyproject.toml)

[在线静态门户](https://hajimider.github.io/fraud_risk_intermediate/) · [快速开始](#快速开始) · [实验流程](#实验流程) · [看板与结果复盘](#看板与结果复盘) · [数据与决策口径](#数据与决策口径) · [完整报告 JSON](reports/latest.json) · [业务分析](docs/业务分析报告.md) · [运行与部署](docs/运行与部署.md)

</div>

---

欺诈交易在全部流水里往往只占千分之几，单一 ROC-AUC 指标难以直接指导线上处置：人工审核的日处理容量有限，误拦正常用户同样会损伤交易体验。

本项目基于 ULB 公开信用卡数据（284,807 笔交易，492 笔欺诈，跨度约 48 小时），将按时间切分建模、双阈值策略寻优与工单导出整合在同一套离线实验流程中：按唯一时间戳划分训练、验证与测试三段，对比类别加权逻辑回归与 XGBoost，在 2% 人工复核上限内搜索「放行 / 复核 / 拦截」双阈值，落盘模型工件并输出 `reports/alert_queue.csv`。对外展示层提供零后端 Apache ECharts 静态交互门户（[在线访问](https://hajimider.github.io/fraud_risk_intermediate/)，源码 [`portal/index.html`](portal/index.html)，由 [`scripts/build_portal.py`](scripts/build_portal.py) 编译），直读汇总 JSON/CSV 即可浏览，无需启动数据库。数据画像基于 **PostgreSQL**（全列 `COPY FROM STDIN` 导入临时表 + 原生整行 `GROUP BY t` 精确去重）；数仓与工程侧已配套通过本地 Docker Hive/Spark Beeline 实跑验证的 **[Hive SQL 迁移包（3/3 PASS）](sql/hive/README.md)** 与 **[Linux 离线批量打分 + PSI 漂移告警调度脚本](scripts/run_batch_scoring.sh)**（均为本地离线工程验证，非线上生产拦截）。

> [!NOTE]
> **核心边界与不确定性提前披露：**
> - **样本极少、区间很宽**：独立测试段（85%–100%，43,838 笔）仅含 **54 笔欺诈**，时间块 Bootstrap 计算的 AP 95% 置信区间为 `[0.6304, 0.8831]`；其中**复核层 107 笔交易仅命中 1 笔欺诈（净贡献 `-155.78`）**。
> - **模拟降本非真实挽损**：`58.30%` 成本降幅是基于预设误拦成本、人工复核费与赔付倍率参数的**离线成本矩阵模拟**（较全部放行假设对比），不代表线上实际挽损或生产规则替换收益。
> - **模型分数与监控语义**：类别加权模型输出为**风险排序分**（非已校准欺诈概率）；PSI 仅为**经验性分布漂移监控指标**，低于参考线不构成漂移无害或长期稳定证明。
> - **AI 辅助定位**：仓库保留的 AI 分析模块（[`ai_assistant.py`](ai_assistant.py)）仅为可选汇总摘要工具，并非独立训练的反欺诈大模型。

![ULB 交易反欺诈静态交互门户总览（Apache ECharts）：核心指标、36 小时欺诈波动与风险概览](docs/images/portal_overview.png)

静态交互门户（[在线访问](https://hajimider.github.io/fraud_risk_intermediate/)，源码 [`portal/index.html`](portal/index.html)）分为数据画像与风险概览、模型评估与特征解释、双阈值决策与成本模拟、PSI 漂移监控与时间切分 4 个视图，直读 `reports/` 静态产物即可打开。

| 测试集指标 | 结果 | 口径说明 |
| :--- | :--- | :--- |
| 平均精确率 (AP) | 0.7684 | 独立测试段（85%–100%，43,838 笔，54 笔欺诈）；500 次时间块 Bootstrap（600s / 37 块，每轮限容 2%）95% CI `[0.6304, 0.8831]` |
| ROC-AUC | 0.9783 | 同秒不拆的时间外测试段 |
| 精确率 / 召回率 | 26.75% / 77.78% | 冻结复核阈值作告警线（含复核与拦截，F1 = 0.3981） |
| 冻结策略模拟成本 | 2,583.18 | 在预设误拦/人工复核成本参数下的离线成本矩阵模拟，较全部放行假设（6,194.80）下降 58.30%（非线上实际挽损）；时间块 Bootstrap 95% CI `[41.35%, 79.69%]` |
| 测试集复核率 | 0.244% | 107 笔复核（占 2% 上限的 12.2%，仅命中 1 笔欺诈，净贡献 `-155.78`），50 笔直接拦截 |
| 评分分布 PSI | 0.0076 | 验证 vs 测试十分位主口径（经验性漂移监控参考线 0.10，不构成漂移无害证明）；训练 vs 测试对照 0.0950 |

### 关键防泄漏与设计细节

时间切分按唯一 `Time` 排。随机拆，或者把同一秒的记录劈到不同集合，都会泄漏未来信息。这里强制同一秒留在同一段，PostgreSQL 画像和逻辑回归的标准化器都只碰 0%–70% 训练集。XGBoost 不吃特征尺度，直接喂 29 维原始特征。

双阈值网格在高分尾部做了加密。欺诈率只有 0.173%，人工复核上限卡在 2%，等距网格在顶部几个百分点几乎采不到候选点。这里在 0%–96% 取 25 个点（步长 4%），96%–99% 细化到 0.05%，最后 1%（99%–100%）加密到 0.01%。

演示模式和真实报告分开放。`run.py` 默认 `--trees 160`、`--seed 42`，`demo` 子命令写进 `reports/demo`，不会覆盖真实 ULB 报告；训练完成后会把模型、特征顺序、双阈值和成本参数打包存到 `artifacts/model_bundle.joblib`，方便后面用 `score` 给新 CSV 离线跑分。

## 快速开始

需要 Python 3.10 及以上版本。仅浏览已有 `reports/` 结果或 [GitHub Pages 在线静态门户](https://hajimider.github.io/fraud_risk_intermediate/) 无需启动数据库；运行 `train` / `demo` 执行 PostgreSQL 数据画像时，需先准备 PostgreSQL 实例并配置 `DATABASE_URL`（参考 [`.env.example`](.env.example) 与 [运行与部署](docs/运行与部署.md)）。

### 1. 浏览静态决策门户

可直接访问 [在线静态门户](https://hajimider.github.io/fraud_risk_intermediate/)；仓库同时内置 `reports/latest.json`、`reports/hour_profile.csv` 与 `reports/alert_queue.csv`，也可在本地编译并打开 [`portal/index.html`](portal/index.html)：

```bash
python -m pip install -r requirements.txt
# 编译零后端 Apache ECharts 静态交互门户（浏览器打开 portal/index.html）
python scripts/build_portal.py
```

门户只读现有汇总文件，不触发训练。想用合成数据试跑就执行 `python run.py demo`，输出会落到 `reports/demo`。

### 2. 用 Kaggle 原始数据复现与批量打分

从 [Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) 下载 `creditcard.csv` 放到 `data/`。运行训练前，先在环境变量或项目根目录 `.env` 中配置 `DATABASE_URL`（详见 [`.env.example`](.env.example)）：

```dotenv
DATABASE_URL=postgresql://postgres:your_password@127.0.0.1:5432/fraud_risk_intermediate
```

再执行训练：

```bash
python run.py train --data data/creditcard.csv --trees 160 --seed 42
```

训练完会在 `artifacts/model_bundle.joblib` 落盘本地模型工件，并在 `reports/` 更新报告、测试集打分和复核/拦截工单。给新 CSV 做离线打分时用：

```bash
python run.py score --input new_transactions.csv --bundle artifacts/model_bundle.joblib --output reports/new_alert_queue.csv
```

`score` 会忽略输入里自带的 `Class` 列，按工件内 `cost_parameters.review_capacity` 执行复核容量截断（超容低分复核单降级放行），只保留进入复核或拦截队列的明细，按动作优先级和风险评分降序排。代码检查和测试命令（已接入跨平台 `.github/workflows/ci.yml`：`checks-linux` 在 `ubuntu-latest` + `postgres:16-alpine` service 容器中跑全量 **54 项** `pytest`；`checks-windows` 在 `windows-latest` 下校验非 UTF-8 默认编码并运行 `pytest -m "not postgres"`，共 **50 项**）：

```bash
python -m ruff check --no-cache .
# 已配置 DATABASE_URL 且 PostgreSQL 可用时运行全量 54 项
python -m pytest -p no:cacheprovider -v
# 无数据库环境下跳过 PostgreSQL 集成测试（50 项）
python -m pytest -p no:cacheprovider -v -m "not postgres"
```

Linux 环境下可用 `scripts/run_batch_scoring.sh` 串联前置检查、离线批量打分（调用 `run.py score`）与验证集十分位 PSI 漂移告警（退出码 `3` 表示明显漂移），定时调度示例见 [`scripts/crontab.example`](scripts/crontab.example)；数仓迁移版本见 [`sql/hive/`](sql/hive/README.md)（全部 3 份 `.hql` 已在本地 Docker `hive-metastore` `apache/hive:4.0.0` + `spark-thrift` `apache/spark:3.5.6` 共享 `hive-warehouse` 卷环境下通过 Beeline 端到端实跑验证，3/3 PASS）。

## 实验流程

[![交易反欺诈分析流程：数据检查、时间切分、模型比较与风险决策](docs/images/fraud-analysis-flow.png)](docs/images/fraud-analysis-flow.png)

整条链路分四段：PostgreSQL 通过 `COPY FROM STDIN` 将训练集（0%–70%）全部列导入事务级临时表（`TEMP TABLE ... ON COMMIT DROP`），执行纯标准 SQL（原生整行 `GROUP BY t` 全列精确去重、`COUNT(*) FILTER (WHERE ...)` 统计缺失值、`TRUNC("Time" / 3600.0)::INTEGER` 切分相对小时）完成数据画像与金额分箱；拿同样的 29 维原始特征（`Amount` + `V1`–`V28`）分别拟合逻辑回归（`Pipeline(StandardScaler, LogisticRegression)`）和未标准化的 XGBoost（160 棵树），按验证集 PR-AUC 定主模型；再用高分尾部加密网格在 2% 复核上限下搜最低成本双阈值；最后冻结模型和阈值，在 85%–100% 测试段跑完评估、三层复盘、10 分钟非重叠时间块 Bootstrap（每轮限容）、训练及评估段去重敏感性和样本外 PSI 监控。

## 看板与结果复盘

下面各节配图截自 Apache ECharts 静态交互门户（[在线访问](https://hajimider.github.io/fraud_risk_intermediate/)，源码 [`portal/index.html`](portal/index.html)，由 [`scripts/build_portal.py`](scripts/build_portal.py) 编译，直读 [`reports/latest.json`](reports/latest.json) 等汇总产物；首屏总览见顶部 [`portal_overview.png`](docs/images/portal_overview.png)）。

### 1. 数据概览与 PostgreSQL 画像

首屏总览图（[`docs/images/portal_overview.png`](docs/images/portal_overview.png)）对应静态门户「数据画像与风险概览」视图。全量 284,807 笔里有 492 笔欺诈（0.173%）。按唯一 `Time` 升序切开后，训练集 192,974 笔（381 笔欺诈，0.1974%）、验证集 47,995 笔（57 笔欺诈，0.1188%）、测试集 43,838 笔（54 笔欺诈，0.1232%）。训练段第 36 相对小时从整点起只覆盖 337 秒（5.6 分钟），不到半小时，所以趋势图剔除了这个桶，只画第 0–35 小时（192,231 笔）。

PostgreSQL 画像与金额分布明细可在[静态门户](https://hajimider.github.io/fraud_risk_intermediate/)「数据画像与风险概览」视图下方查看。该画像仅覆盖 0%–70% 训练集，通过 `COPY FROM STDIN` 将全部列导入事务级临时表（提交后自动销毁）；缺失值总数按全列统计（本段为 0），关键列缺失用 `COUNT(*) FILTER (WHERE ...)` 分别核查。三列键重复 3,733 行，全字段重复行由原生整行 `GROUP BY t` 精确计算，共 705 行。金额分布明显右偏：正常交易均值 89.43、中位数 22.90，欺诈交易均值 116.42、中位数为 11.40；381 笔欺诈中有 187 笔落在 0–10 区间，均值受少数大额盗刷拉高。

### 2. 模型评估、PSI 与去重对照

[![模型评估与特征解释：逻辑回归 vs XGBoost 性能对照、测试集混淆矩阵与指标明细](docs/images/portal_models.png)](docs/images/portal_models.png)

静态门户「模型评估与特征解释」视图展示逻辑回归与 XGBoost 的性能对照、冻结测试集混淆矩阵与误差集中度拆解，以及完整指标明细表。验证集（70%–85%，47,995 笔）对比如下：

| 模型 | 验证 PR-AUC | 验证 ROC-AUC |
| :--- | ---: | ---: |
| 类别加权逻辑回归（带标准化管道） | 0.8046 | 0.9818 |
| 类别加权 XGBoost（160 棵树，未标准化） | 0.8224 | 0.9824 |

XGBoost 在两个指标上都微弱领先，按验证集 PR-AUC 选定为 XGBoost。冻结到测试段后，平均精确率 AP `0.7684`（500 次非重叠时间块 Bootstrap，600 秒时间块、37 个非空块、seed=42、每轮按抽样笔数执行 2% 复核上限，95% CI `[0.6304, 0.8831]`），ROC-AUC `0.9783`。

以冻结复核阈值 `0.231300` 作告警线（含复核与拦截），54 笔欺诈命中 42 笔、漏判 12 笔，正常误报 115 笔（真阴性 43,669 笔）；精确率 26.75%，召回率 77.78%，F1 `0.3981`。12 笔漏判金额合计 2,360.09，按单笔损失下限 1 算出的直接漏放损失是 2,361.09；金额最大的前 3 笔（1,096.99、634.30、357.95）占了直接漏放损失的 88.49%。测试模拟成本高于验证集，主要源于这三笔大额样本。

[![PSI 漂移监控与时间切分：验证 vs 测试主口径、十分位分箱占比与单箱 PSI 贡献](docs/images/portal_monitoring.png)](docs/images/portal_monitoring.png)

静态门户「PSI 漂移监控与时间切分」视图以样本外 **验证集 vs 测试集十分位评分对比** 为主口径（可切换查看训练 vs 测试对照与十分位分箱贡献），**PSI = 0.0076**，低于 0.10 经验参考线（不构成漂移无害或长期稳定证明）；训练集 vs 测试集样本内对照为 **0.0950**（受训练拟合效应影响，不宜直接解释为时序漂移）。

去重对照只在训练段剔除 705 行全字段重复记录再重拟合，验证和测试口径不动：

| 模型 | 原验证 PR-AUC | 去重验证 PR-AUC | 验证变化 | 原测试 PR-AUC | 去重测试 PR-AUC | 测试变化 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 逻辑回归 | 0.8046 | 0.8043 | -0.0003 | 0.7160 | 0.7210 | +0.0049 |
| XGBoost | 0.8224 | 0.8229 | +0.0005 | 0.7684 | 0.7634 | -0.0050 |

变动幅度都在 0.005 上下，没出现靠重复样本撑指标的情况。另对冻结胜出模型（XGBoost）与双阈值做评估段去重敏感性检查（按时间保留首笔，按去重后笔数重新限容）：验证集全字段/特征去重分别剔除 191 / 1,029 笔，PR-AUC 均为 `0.8188`、成本 `912.40`、工单 `169` 条（误报 `119`）；测试集分别剔除 185 / 952 笔，PR-AUC 均为 `0.7686`、成本 `2,578.50`、工单 `154` 条（误报 `112`）。

### 3. 风险策略、三层复盘与参数试算

[![双阈值决策与成本模拟：冻结阈值、三层动作复盘、模拟成本对比与成本归因](docs/images/portal_policy.png)](docs/images/portal_policy.png)

验证集搜出的双阈值是复核线 `0.231300`、拦截线 `0.916656`。在验证集上放行 47,822 笔、复核 129 笔、拦截 44 笔，复核率 0.27%，模拟成本 917.08，比全部放行基线 9,592.12 低 90.44%。

原样搬到 43,838 笔测试集后，三层动作的账算下来是这样：

| 处置动作 | 交易笔数 | 占测试集比例 | 实际欺诈数 | 命中率 | 分层成本 | 较该层全放行减损贡献 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 放行 | 43,681 | 99.642% | 12 | 0.027% | 2,361.09 | 0.00 |
| 复核 | 107 | 0.244% | 1 | 0.935% | 168.09 | -155.78 |
| 拦截 | 50 | 0.114% | 41 | 82.00% | 54.00 | +3,767.40 |

从分层拆解来看，复核层共纳入 107 笔交易，仅命中 1 笔欺诈（命中率 0.935%），叠加人工复核费与误判损耗后该层净贡献为 `-155.78`。整体 58.30% 的成本降幅（总模拟成本 2,583.18，含漏放欺诈损失 2,362.32、人工复核费用 160.50、预计误拦损失 60.36）主要来自高精确率拦截层（50 笔命中 41 笔，贡献 `+3,767.40`）以及离线赔付参数假设。测试复核率 0.244%，只用了 2% 容量上限的 12.2%。500 次时间块 Bootstrap 算出来的成本降幅 95% 区间是 `[41.35%, 79.69%]`，这么宽，也是因为测试集只有 54 笔欺诈。

3×3 敏感性热力图变动欺诈损失倍率（0.5×、1×、2×）和单笔误拦成本（3、6、12），每组在验证集重搜阈值再冻结测试，当前基准 `1× / 6` 单独标出。9 组里有 8 组仍选 `0.231300 / 0.916656`，只有「2× / 3」把拦截线降到了 `0.231300`（不设复核，直接拦截 157 笔）。模拟成本落在 `1,371.84`–`5,067.18`，较各自全放行基线下降 52.79%–60.08%。

[静态门户](https://hajimider.github.io/fraud_risk_intermediate/)在同一视图下方展示 3×3 参数敏感性矩阵、三层动作复盘明细与 157 条工单检索；测试集复核/拦截工单明细也可直接查看 [`reports/alert_queue.csv`](reports/alert_queue.csv)（50 笔拦截 + 107 笔复核）。逐笔评分文件 `reports/test_scores.csv` 已被 `.gitignore` 忽略，本地执行 `train` 后生成。

### 4. 特征解释

Top 特征贡献图已整合至[静态门户](https://hajimider.github.io/fraud_risk_intermediate/)「模型评估与特征解释」视图下方。逻辑回归标准化系数靠前的是 `Amount`（+1.83）、`V4`（+1.15）、`V14`（-1.06）、`V12`（-1.05）。选定模型 XGBoost 的平均分裂增益占比（`importance_type=gain`，按全部特征归一化）前四是 `V14`（0.36）、`V10`（0.10）、`V4`（0.05）、`V12`（0.04）。两类模型都看重 `V14`、`V4`、`V12`，不过 `V1`–`V28` 是匿名主成分，只能说明统计关联，推不出商户、设备或地域原因。

### 5. AI 分析（可选摘要模块）

仓库保留可选的汇总摘要与问答模块（[`ai_assistant.py`](ai_assistant.py)），未纳入零后端静态门户；**该模块仅基于脱敏汇总指标调用文本摘要或返回离线模板，并非反欺诈大模型，也不参与打分与拦截决策**。未配密钥或接口报错时回退到同主题离线摘要；在根目录 `.env` 配 `AI_BASE_URL`、`AI_MODEL`、`AI_API_KEY`、`AI_TIMEOUT_SECONDS`（也兼容 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`）即可连在线模型。不会上传原始 CSV 或逐笔交易，详见 [运行与部署](docs/运行与部署.md)。

## 数据与决策口径

### 输入字段与时间切分

原始表要求无缺失、数值有限，`Time` 和 `Amount` 非负，`Class` 取 0 或 1。按唯一 `Time` 升序切分，同秒记录不拆分：

```text
全量 284,807 笔（按唯一 Time 升序，同秒不拆）
├── 训练集：0%–70%，192,974 笔（381 笔欺诈，0–129,937 秒）
│           └── PostgreSQL 画像（全列 COPY 导入临时表，小时图剔除不足半小时的第 36 小时）与逻辑回归标准化器仅在此段拟合
├── 验证集：70%–85%，47,995 笔（57 笔欺诈，129,938–150,823 秒）
│           └── 按 PR-AUC 选模型，用顶部加密网格搜索双阈值
└── 测试集：85%–100%，43,838 笔（54 笔欺诈，150,824–172,792 秒）
            └── 固定模型和阈值做冻结评估与三层复盘
```

### 策略动作与成本公式

低于复核阈值放行，落在两条阈值之间进人工复核，达到拦截阈值直接拦截：

```text
模拟成本 = 漏放欺诈金额加权损失（单笔损失下限取 1）
         + 预计误拦正常笔数 × 6
         + 人工复核笔数 × 1.5
```

人工复核假设欺诈召回率 90%、正常误判率 1%，容量上限设为总笔数的 2%。复核环节的漏判和误判按期望计入，所以测试集预计漏放（12.1 笔）和预计误拦（10.06 笔）带小数。这里只跟「全部放行」比，不代表替换线上既有规则后的净收益。

## 目录说明

```text
fraud_risk_intermediate/
├── .github/workflows/ci.yml    # 分层 CI：Linux（postgres:16-alpine 全量 54 项）+ Windows（非 UTF-8 编码 + 非 PG 50 项）
├── .streamlit/config.toml      # 本地兼容保留（看板主题配置）
├── run.py                      # 命令行入口（demo / train / score / dashboard）
├── fraud_model.py              # 唯一 Time 切分、成本计算、分层复盘与顶部加密阈值搜索
├── experiments.py              # 模型对照、时间块 Bootstrap、训练/评估段去重、样本外 PSI 与工件导出
├── scoring.py                  # 本地模型工件加载、批量打分（执行复核容量上限）与工单生成
├── sql_analysis.py             # PostgreSQL 全列 COPY 导入临时表、缺失统计、原生整行去重与画像查询
├── sql/
│   ├── fraud_eda.sql           # 纯标准 PostgreSQL 画像 SQL（整行 GROUP BY t、FILTER 缺失、TRUNC 小时桶与金额分箱）
│   └── hive/                   # 标准 Hive SQL 迁移包（ORC/dt 分区 DDL、训练画像、双阈值+容量截断+PSI；Beeline 3/3 实跑）
├── scripts/
│   ├── build_portal.py         # 静态交互门户编译脚本
│   ├── run_batch_scoring.sh    # Linux 离线批量打分与 PSI 漂移告警脚本（LF + set -euo pipefail）
│   └── crontab.example         # 每日批处理调度、PSI 巡检与日志轮转示例
├── portal/index.html           # Apache ECharts 静态交互门户（GitHub Pages 部署）
├── dashboard.py                # 本地兼容保留，供回归测试
├── ai_assistant.py             # 双前缀 .env 读取、脱敏摘要、离线回退与在线问答
├── notebooks/                  # ULB 反欺诈建模与决策分析 Notebook（含运行输出）
├── artifacts/
│   └── model_bundle.joblib     # 本地模型工件（已 gitignore）
├── reports/
│   ├── latest.json             # 完整报告、稳健性、PSI 与图表数据
│   ├── hour_profile.csv        # 第 0–35 小时交易量、欺诈率与平均金额
│   └── alert_queue.csv         # 冻结策略导出的测试集复核/拦截工单（157 条）
├── docs/                       # 业务分析报告、运行部署说明、流程图与静态门户截图
└── tests/                      # 单元测试、回归测试与运维/Hive 静态校验
    ├── test_core.py            # 防泄漏切分、阈值、PostgreSQL 画像、AI 降级、动态文案与看板烟测
    ├── test_scoring_and_metrics.py # 工件、容量截断、CLI、块状 Bootstrap、PSI、去重与看板专项回归
    └── test_ops_and_hive.py    # Hive SQL 分区/语法规范、批处理脚本 LF/安全选项与 CLI 参数一致性校验
```

`reports/test_scores.csv`、`reports/demo/` 和 `artifacts/model_bundle.joblib` 均已被 `.gitignore` 忽略。

## 已知局限

- 数据只覆盖约两天，**测试集仅 54 笔欺诈**。500 次时间块 Bootstrap 算出的 AP 95% 区间（`[0.6304, 0.8831]`）和成本降幅区间（`[41.35%, 79.69%]`）均偏宽，推不出跨月稳定性。
- **58.30%** 成本降幅是基于指定误拦成本、人工复核费与赔付倍率参数的**离线成本矩阵模拟**（仅对照全部放行基线），不代表线上实际挽损。
- 同一验证集既选模型又搜双阈值，存在一定多重比较影响。
- 测试集**复核层 107 笔仅命中 1 笔欺诈（净贡献 `-155.78`）**，总模拟收益主要靠高精确率拦截层和预设参数支撑，若要真实上线必须重评估复核带宽度与人工成本。
- 样本外验证 vs 测试评分 PSI 为 `0.0076`，训练集 vs 测试集对照为 `0.0950`（受训练拟合效应影响）。**PSI 仅为经验性分布漂移监控指标，低于 0.10 不构成漂移无害或跨周期稳健的证明**。
- 模型做了类别加权，输出为**风险排序分**而非已校准的真实欺诈概率。`V1`–`V28` 是匿名主成分，做不了业务归因；AI Assistant 仅为可选摘要模块，并非反欺诈大模型。
- 全链路（含本地 Docker Beeline 实跑的 Hive SQL 与 Linux 批量打分脚本）均属离线回测模拟与工程验证，不代表线上实时拦截，也不含账龄/Vintage、拒绝推断或实时滑窗特征。

## 参考与文档

- 项目文档：[业务分析报告](docs/业务分析报告.md) · [运行与部署](docs/运行与部署.md)
- 数据集：[Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 参考资料：[Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook)
