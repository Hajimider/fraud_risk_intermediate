<div align="center">

# 交易反欺诈识别与风险决策

信用卡交易反欺诈离线实验：SQLite 画像、时间滚动验证、Platt 概率校准与三段风险决策看板

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58%2B-FF4B4B?logo=streamlit&logoColor=white)](dashboard.py)
[![SQLite](https://img.shields.io/badge/SQL-SQLite-4479A1?logo=sqlite&logoColor=white)](sql/fraud_eda.sql)
[![Tests](https://img.shields.io/badge/Pytest-16%20passed-0A9EDC?logo=pytest&logoColor=white)](tests/test_core.py)
[![Ruff](https://img.shields.io/badge/Ruff-checked-261230?logo=ruff&logoColor=white)](pyproject.toml)

[快速开始](#快速开始) · [实验流程](#实验流程) · [看板与结果复盘](#看板与结果复盘) · [数据与决策口径](#数据与决策口径) · [完整报告 JSON](reports/latest.json) · [业务分析](docs/业务分析报告.md) · [运行与部署](docs/运行与部署.md)

</div>

---

做反欺诈如果只停在算一个 ROC-AUC，离实际风控决策还差不少步骤：欺诈样本往往只有千分之几，训练时加了类别权重会把输出概率拉偏，而且人工审核团队每天能接的单量有上限。

这个仓库基于 ULB 公开信用卡交易数据集（284,807 笔交易，492 笔欺诈，跨度约 48 小时），把模型打分往后的决策链路跑通了一遍。先用内置 SQLite 做最大训练段质量核对与画像，按唯一时间戳切分三个滚动窗口比较逻辑回归和 XGBoost，再用冻结模型在历史校准段的留出分拟合 Platt（Sigmoid）校准，最后在 2% 人工复核容量约束下搜索「放行 / 复核 / 拦截」双阈值，并通过 5 页中文 Streamlit + Altair 看板展示。最后 15% 时间段只作测试；赔付金额权重、审核准确率和容量上限都是事先写明的离线假设。

| 测试集指标 | 结果 | 口径说明 |
| :--- | :--- | :--- |
| 平均精确率 (AP) | **0.7408** | 独立测试段（85%–100%，43,838 笔，54 笔欺诈） |
| ROC-AUC | **0.9758** | 同秒不拆开的冻结测试段排序表现 |
| Platt 校准后 Brier | **0.000469** | 未校准 Brier 为 `0.028642`，校准显著修正概率尺度 |
| 冻结策略模拟成本 | **2,739.09** | 相比「全部放行」假设（`6,194.80`）低 **55.78%** |
| 测试集复核率 | **0.424%** | 43,838 笔中 186 笔人工复核、41 笔直接拦截（容量上限 2%） |

### 两个防踩坑的设计

时序风控最容易出错的是时间泄漏和校准错位。这里规定同一秒（`Time`）的交易不跨集合拆分，训练段内部按唯一 `Time` 升序拆成前 85% 拟合段（161,927 笔）和后 15% 校准段（31,047 笔）：标准化器与模型只在拟合段训练，冻结权重后直接用校准段输出拟合 Platt 校准，再原样用于验证与测试，不拿校准段重训模型。

双阈值搜索针对极不平衡尾部做了加密：欺诈率仅 0.17%、复核上限 2%，均匀粗网格在顶部 98%–100% 几乎没有候选点。这里改用高风险尾部加密分位网格（0%–96% 步长 4%，96%–100% 步长 0.05%），既简单好解释，又能在高分段精确落点。

## 快速开始

需要 Python 3.10 及以上版本，默认使用内置 SQLite，无需安装外部数据库服务。

### 1. 直接打开结果看板

仓库已经附带跑好的实验报告（`reports/latest.json`）和小时画像（`reports/hour_profile.csv`），装完依赖即可启动看板：

也可以直接访问部署好的 [Streamlit 在线演示](https://fraudriskintermediate.streamlit.app/)。

```bash
python -m pip install -r requirements.txt
python run.py dashboard
```

浏览器打开终端输出的地址，左侧可切换数据概览、模型评估、风险策略、特征解释和 AI 分析。看板只读已有报告，不会触发训练。

### 2. 用 Kaggle 原始数据重训与复现

1. 从 [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) 下载 `creditcard.csv` 放到 `data/` 目录。
2. 执行完整训练（输出至 `reports/`）：

```bash
python run.py train --data data/creditcard.csv --trees 160
```

3. 运行 Notebook 与测试：

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_ulb_fraud_modeling.ipynb
python -m ruff check .
python -m pytest -q
```

## 实验流程

[![交易反欺诈分析流程：数据检查、时间切分、模型比较与风险决策](docs/images/fraud-analysis-flow.png)](docs/images/fraud-analysis-flow.png)

SQLite 先汇总最大训练段（0%–70%）的缺失值、完全重复行、金额分位数和相对小时欺诈率，不碰验证与测试标签。随后按唯一交易时间划出 `40%–55%`、`55%–70%`、`70%–85%` 三个滚动验证窗口，比较类别加权逻辑回归和 XGBoost，并做金额特征消融。

选定模型后在拟合段冻结权重，用校准段留出分拟合 Platt 校准，再在验证集搜索复核与拦截双阈值。模型、校准器和双阈值全部固定后，在最后 15% 测试集做一次冻结评估。

## 看板与结果复盘

下面 7 张图截自当前 5 页看板，对应 [`reports/latest.json`](reports/latest.json)，点击图片可看原图。[`screenshots.source.json`](docs/images/screenshots.source.json) 记录了对应报告的 SHA-256。

### 1. 数据概览与 SQLite 画像

[![数据概览：交易规模、测试集指标、风险分数分布及小时趋势](docs/images/dashboard-overview.png)](docs/images/dashboard-overview.png)

全量 284,807 笔交易中有 492 笔欺诈（0.173%）。最终训练、验证、测试段分别为 192,974、47,995、43,838 笔，同秒交易不拆开。左下图是校准后的测试集风险分直方图（按放行 / 复核 / 拦截着色并标注各档笔数与占比），右下图是相对小时欺诈率与平均交易金额趋势。

[![SQLite 数据画像：缺失与重复检查、分标签金额分位及金额区间分布](docs/images/dashboard-sql.png)](docs/images/dashboard-sql.png)

SQLite 核对仅针对最大训练段：缺失值 0 个，完全重复行 705 行。正常交易和欺诈交易均值分别为 89.43 和 116.42，中位数却是 22.90 和 11.40。少数大额盗刷拉高了均值，实际上接近半数欺诈落在 0–10 的小额试探区间，只看平均金额很容易误判。

### 2. 模型比较与 Platt 概率校准

[![模型评估：验证集比较、测试指标与双尺度概率校准可靠性曲线](docs/images/dashboard-models.png)](docs/images/dashboard-models.png)

类别加权逻辑回归和 XGBoost（固定 160 棵树）在三个时间滚动窗口上的验证 PR-AUC 如下：

| 验证窗口 | 欺诈率基线 AP | 类别加权逻辑回归 AP | 类别加权 XGBoost AP |
| :--- | ---: | ---: | ---: |
| `40%–55%` | 0.0021 | 0.8115 | 0.8171 |
| `55%–70%` | 0.0013 | 0.8207 | 0.7705 |
| `70%–85%` | 0.0012 | 0.8046 | 0.8193 |
| 三窗口均值 | — | **0.8123** | 0.8023 |

按滚动验证平均 PR-AUC 选定类别加权逻辑回归（仅原始金额 `Amount`）。类别加权让未校准概率虚高到 50% 左右（验证 Brier 0.033856、测试 Brier 0.028642）；经历史校准段 Platt 校准后，测试集 Brier 降至 **0.000469**，双尺度可靠性曲线里校准后概率紧贴 `y = x` 对角线。以冻结复核阈值作告警线（含复核与拦截），测试集告警精确率为 19.38%、召回率为 81.48%。

### 3. 金额特征消融与误差分析

[![金额特征消融与误差分析：三种金额表达对比及漏判误报统计](docs/images/dashboard-ablation.png)](docs/images/dashboard-ablation.png)

对两类模型分别测试仅原始金额（`Amount`）、仅对数金额（`LogAmount`）与两者组合。逻辑回归仅用原始金额表现最好（0.8123），同时放入原值与对数反而因共线略降到 0.8073；XGBoost 对单调对数变换不敏感，三种写法在 0.8022–0.8023 之间几乎无差别。

按告警线统计，测试集有 10 笔漏判、183 笔误报。金额最高的前 3 笔漏放（1,096.99、634.30、357.95）合计占全部直接漏放损失的 **88.87%**。在金额加权口径下，极少数大额样本就会左右总成本，这也是测试集成本高于验证集的主要原因。

### 4. 风险策略、成本拆解与敏感性分析

[![测试集风险策略：冻结双阈值、容量使用率、三项成本构成与敏感性热力图](docs/images/dashboard-policy.png)](docs/images/dashboard-policy.png)

验证集搜出并冻结的复核阈值为 `0.002108`，拦截阈值为 `0.147780`。放到 43,838 笔测试集上的处置分布：

| 处置动作 | 笔数 | 占测试集比例 |
| :--- | ---: | ---: |
| 放行 | 43,611 | 99.482% |
| 人工复核 | 186 | 0.424% |
| 直接拦截 | 41 | 0.094% |

测试复核率 0.424%，仅占用 2% 容量上限的 21.2%；模拟总成本为 **2,739.09**（漏放欺诈损失 2,419.41 + 人工复核费用 279.00 + 预计误拦损失 40.68），比全部放行（6,194.80）低 **55.78%**。

9 组成本敏感性实验分别变动欺诈损失倍率（0.5× / 1.0× / 2.0×）和单笔误拦成本（3 / 6 / 12），每组都在验证集重解双阈值再冻结到测试集评估，确认不同参数假设下的成本变化趋势。

### 5. 特征解释

[![特征解释：逻辑回归正负标准化系数与 XGBoost SHAP 交叉印证](docs/images/dashboard-features.png)](docs/images/dashboard-features.png)

左侧展示选定模型（逻辑回归）的标准化系数正负方向与绝对值（`Amount`、`V4`、`V14`、`V12` 居前），右侧用 XGBoost TreeSHAP 均值绝对贡献作非线性交叉印证（`V4`、`V14`、`V12`、`V10` 同样排在前列）。由于 `V1`–`V28` 是脱敏 PCA 主成分，这些权重只反映统计关联，不能还原成商户、设备或地域业务原因。

### 6. AI 风控分析

[![AI 风控分析助手：预设问答、脱敏摘要与引用字段徽章](docs/images/dashboard-ai.png)](docs/images/dashboard-ai.png)

最后一页读取当前报告里的指标与策略字段提供交互式问答。未配接口或网络异常时自动切到本地离线摘要；在根目录 `.env` 配置 `AI_BASE_URL`、`AI_MODEL`、`AI_API_KEY`、`AI_TIMEOUT_SECONDS`（同时兼容 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`）后即可切换在线模型。请求仅发送脱敏后的汇总字段，不传原始 CSV 或逐笔明细，详见 [运行与部署说明](docs/运行与部署.md)。

## 数据与决策口径

### 输入字段与时间切分

原始表要求无缺失、数值有限，`Class` 为 0（正常）或 1（欺诈）。外层与内层均按唯一 `Time` 升序切分，同秒记录绝不拆开：

```text
全量 284,807 笔（按唯一 Time 升序，同秒交易不拆开）
├── 滚动验证窗口：40%–55% | 55%–70% | 70%–85%
├── 最终训练段（0%–70%，192,974 笔）
│   ├── 拟合段：161,927 笔（前 85%，拟合标准化器与基础模型）
│   └── 校准段： 31,047 笔（后 15%，冻结模型拟合 Platt 校准）
├── 最终验证段（70%–85%，47,995 笔）──> 尾部加密分位网格搜索双阈值
└── 最终测试段（85%–100%，43,838 笔）──> 冻结评估
```

### 策略动作与成本公式

校准后概率低于复核阈值放行，介于复核与拦截阈值之间人工复核，达到拦截阈值直接拦截：

```text
模拟成本 = 漏放欺诈金额加权损失（单笔金额下限取 1）
         + 预计误拦正常笔数 × 6
         + 人工复核笔数 × 1.5
```

人工复核假设欺诈召回率 90%、正常误判率 1%，复核容量上限为 2%。人工复核漏判与误判按期望计入成本，因此预计漏放/误拦笔数可带小数。模拟成本仅与「全部放行」基线对照，不代表替换线上现有风控规则后的净收益。

## 目录说明

```text
fraud_risk_intermediate/
├── run.py                      # 命令行入口（dashboard / train）
├── fraud_model.py              # 唯一 Time 切分、滚动验证、Platt 校准与尾部加密双阈值搜索
├── experiments.py              # 模型比较、金额消融、9 组成本敏感性、误差统计与 SHAP/LR 导出
├── sql_analysis.py             # SQLite 数据质量核查与画像查询
├── sql/fraud_eda.sql           # 质量、金额区间与相对小时 SQLite 查询
├── dashboard.py                # 5 页中文 Streamlit + Altair 看板
├── ai_assistant.py             # 双前缀 .env 兼容、脱敏报告提取、离线摘要与在线问答
├── notebooks/                  # ULB 反欺诈建模与决策分析 Notebook（含运行输出）
├── reports/
│   ├── latest.json             # 实验报告与前端图表分箱
│   └── hour_profile.csv        # 相对小时交易量、欺诈率与平均金额
├── docs/                       # 业务分析报告、运行部署说明与 7 张看板截图
└── tests/test_core.py          # 16 项核心测试（防泄漏切分、校准、阈值、AI 降级与看板）
```

逐笔测试打分文件 `reports/test_scores.csv` 已由 `.gitignore` 忽略，不进版本库。

## 已知局限

- ULB 数据跨度只有约 48 小时，测试集仅 54 笔欺诈，样本量较小，不能直接当成跨月稳定性结论。
- 同一验证段既用于评估滚动窗口表现又用于搜索双阈值，存在一定多重比较影响。
- `V1`–`V28` 是匿名 PCA 主成分，无法做业务归因；赔付倍率、复核准确率与成本参数均为显式假设，不等同线上真实财务损失。

## 参考与文档

- 项目文档：[业务分析报告](docs/业务分析报告.md) · [运行与部署](docs/运行与部署.md)
- 数据集：[Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 参考资料：[Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook)
