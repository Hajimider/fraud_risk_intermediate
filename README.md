<div align="center">

# 交易反欺诈识别与风险决策

基于 ULB 信用卡交易数据的离线风控实验：SQLite 数据画像、时间顺序建模、双阈值策略与 5 页交互看板

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58%2B-FF4B4B?logo=streamlit&logoColor=white)](dashboard.py)
[![SQLite](https://img.shields.io/badge/SQL-SQLite-4479A1?logo=sqlite&logoColor=white)](sql/fraud_eda.sql)
[![Tests](https://img.shields.io/badge/Pytest-19%20passed-0A9EDC?logo=pytest&logoColor=white)](tests/test_core.py)
[![Ruff](https://img.shields.io/badge/Ruff-checked-261230?logo=ruff&logoColor=white)](pyproject.toml)

[快速开始](#快速开始) · [实验流程](#实验流程) · [看板与结果复盘](#看板与结果复盘) · [数据与决策口径](#数据与决策口径) · [完整报告 JSON](reports/latest.json) · [业务分析](docs/业务分析报告.md) · [运行与部署](docs/运行与部署.md)

</div>

---

做信用卡反欺诈，如果只算一个 ROC-AUC，离真正能用的处置规则还有距离。欺诈样本只占千分之几，而且人工审核能承接的单量有限。

这个项目用 ULB 公开信用卡交易数据（284,807 笔交易，492 笔欺诈，时间跨度约 48 小时）把离线打分后面的决策步骤串了起来。先用 Python 内置的 SQLite 对训练集做质量核查和描述统计，再按唯一时间戳切分训练、验证、测试三段，对比类别加权逻辑回归和类别加权 XGBoost；选出模型后，在 2% 人工复核容量上限下搜索「放行 / 复核 / 拦截」双阈值，最后用 5 页中文 Streamlit + Altair 看板展示结果。赔付权重、人工审核准确率和复核容量都是写明的离线假设。

| 测试集指标 | 结果 | 口径说明 |
| :--- | :--- | :--- |
| 平均精确率 (AP) | 0.7682 | 独立测试段（85%–100%，43,838 笔，54 笔欺诈） |
| ROC-AUC | 0.9779 | 同秒不拆分的时间外测试段 |
| 精确率 / 召回率 | 23.20% / 77.78% | 以冻结复核阈值作告警线（含复核与拦截，F1 = 0.3574） |
| 冻结策略模拟成本 | 2,625.06 | 相比全部放行假设（6,194.80）下降 57.62% |
| 测试集复核率 | 0.30% | 43,838 笔中 130 笔人工复核、51 笔直接拦截（容量上限 2%） |

### 两个避免出错的设计

一是按唯一 `Time` 切分。如果直接随机拆分，或者把同一秒的交易切到不同集合，很容易带来时间泄漏。这里要求同一秒的记录只留在同一个数据段里，SQLite 数据画像和标准化器都只接触 0%–70% 训练集。

二是尾部加密的阈值网格。欺诈率只有 0.173%，人工复核上限又设在 2%，如果用等距粗网格找双阈值，分数最高的那几个百分点里几乎没有候选点。我在 0%–96% 区间按 4% 取点，在 96%–100% 区间细化到 0.05% 步长，这样既容易解释，也能在高风险尾部找到合理的复核线和拦截线。

## 快速开始

需要 Python 3.10 及以上版本，默认使用内置 SQLite 内存库，不需要单独装数据库。

### 1. 直接打开结果看板

仓库里已经带着跑好的实验报告（`reports/latest.json`）和小时画像（`reports/hour_profile.csv`），装完依赖就能看：

也可以直接打开 [Streamlit 在线演示](https://fraudriskintermediate.streamlit.app/)。

```bash
python -m pip install -r requirements.txt
python run.py dashboard
```

浏览器打开终端输出的地址，左侧可以切换数据概览、模型评估、风险策略、特征解释和 AI 分析。看板只读已有报告，不会重新训练。

### 2. 用 Kaggle 原始数据复现

1. 从 [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) 下载 `creditcard.csv`，放到 `data/` 目录。
2. 运行训练命令（结果写入 `reports/`）：

```bash
python run.py train --data data/creditcard.csv --trees 160
```

3. 执行检查与测试：

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_ulb_fraud_modeling.ipynb
python -m ruff check .
python -m pytest -q
```

## 实验流程

[![交易反欺诈分析流程：数据检查、时间切分、模型比较与风险决策](docs/images/fraud-analysis-flow.png)](docs/images/fraud-analysis-flow.png)

流程分四步走：SQLite 只对训练集（0%–70%）统计缺失值、完全重复行、金额分位数和相对小时欺诈率；接着使用相同的 29 维原始特征（`Amount` + `V1`–`V28`）做标准化，在同一训练集上拟合类别加权逻辑回归和类别加权 XGBoost（160 棵树），按验证集 PR-AUC 选出主模型；然后在验证集上搜索满足 2% 复核上限的最低成本双阈值；最后固定模型和阈值，在 85%–100% 测试集上做一次评估。

## 看板与结果复盘

下面 6 张图截自当前 5 页看板，对应 [`reports/latest.json`](reports/latest.json)，点击图片可看原图。对应报告的 SHA-256 记录在 [`screenshots.source.json`](docs/images/screenshots.source.json) 中。

### 1. 数据概览与 SQLite 画像

[![数据概览：交易规模、测试集指标、风险分数分布及小时趋势](docs/images/dashboard-overview.png)](docs/images/dashboard-overview.png)

全量 284,807 笔交易中有 492 笔欺诈（0.173%）。按唯一 `Time` 切分后，训练集 192,974 笔（381 笔欺诈，0.1974%）、验证集 47,995 笔（57 笔欺诈，0.1188%）、测试集 43,838 笔（54 笔欺诈，0.1232%）。左下图是测试集风险评分分布（按放行、复核、拦截着色），右下图是训练段相对小时的欺诈率和平均交易金额趋势。

[![SQLite 数据画像：缺失与重复检查、分标签金额分位及金额区间分布](docs/images/dashboard-sql.png)](docs/images/dashboard-sql.png)

SQLite 核查仅覆盖 0%–70% 训练集：缺失值 0 个，完全重复行 705 行。有意思的是金额分布：正常交易均值 89.43、中位数 22.90，欺诈交易均值 116.42、中位数只有 11.40。381 笔欺诈里有 187 笔落在 0–10 的小额区间，少数大额盗刷把均值拉高了，如果只看均值很容易误判。

### 2. 模型比较与误差分析

[![模型评估：验证集比较、测试集指标、混淆矩阵与误差分析](docs/images/dashboard-models.png)](docs/images/dashboard-models.png)

两类模型都用原始 29 维特征（标准化）训练，在验证集（70%–85%，47,995 笔）上的比较结果如下：

| 模型 | 验证 PR-AUC | 验证 ROC-AUC |
| :--- | ---: | ---: |
| 类别加权逻辑回归 | 0.8046 | 0.9818 |
| 类别加权 XGBoost（160 棵树） | 0.8229 | 0.9811 |

逻辑回归的 ROC-AUC 略高，但按验证集 PR-AUC（0.8229 对 0.8046）选出了 XGBoost。冻结后在测试集上测得 PR-AUC 为 0.7682、ROC-AUC 为 0.9779。

以冻结复核阈值 `0.179182` 作告警线（包含复核和拦截），测试集 54 笔欺诈中告警命中 42 笔、漏判 12 笔，正常交易误报 139 笔；告警精确率 23.20%，召回率 77.78%，F1 为 0.3574。误差分析里，漏判交易金额合计 2,360.09，按单笔损失下限 1 计算的直接漏放损失是 2,361.09；金额最高的前 3 笔漏放（1,096.99、634.30、357.95）就占了直接漏放损失的 88.49%。这也是测试集成本比验证集高出不少的主要原因。

### 3. 风险策略、成本拆解与敏感性分析

[![测试集风险策略：冻结双阈值、容量使用率、三项成本构成、敏感性热力图与大额漏放案例](docs/images/dashboard-policy.png)](docs/images/dashboard-policy.png)

在验证集搜出的双阈值为复核线 `0.179182`、拦截线 `0.859349`（验证集本身为放行 47,779 笔、复核 168 笔、拦截 48 笔，复核率 0.35%，模拟成本 995.88，对比全部放行 9,592.12 下降 89.62%）。

把这套阈值原样冻结到 43,838 笔测试集后，处置分布如下：

| 处置动作 | 笔数 | 占测试集比例 |
| :--- | ---: | ---: |
| 放行 | 43,657 | 99.587% |
| 人工复核 | 130 | 0.297% |
| 直接拦截 | 51 | 0.116% |

测试集复核率为 0.30%（精确值 0.2965%），只用了 2% 容量上限的 14.8%。模拟总成本 2,625.06，由三部分组成：漏放欺诈损失 2,362.32（含 12 笔直接漏放与人工复核期望漏判）、人工复核费用 195.00、预计误拦损失 67.74。相比全部放行基线（6,194.80）下降了 57.62%（看板保留一位小数显示为 57.6%）。

左下角的 3×3 敏感性热力图分别调整了欺诈损失倍率（0.5×、1.0×、2.0×）和单笔误拦成本（3、6、12），每组都在验证集重找阈值再冻结到测试集评估。9 组结果里有 8 组选出的阈值和基准一致（`0.179182` / `0.859349`），只有「2.0× 倍率、误拦成本 3」这组把拦截线降到 `0.617081`，测试集复核减到 115 笔、拦截增到 66 笔。整体测试模拟成本在 1,410.03 到 5,055.12 之间，相比各自全部放行基线的降幅都在 51.20%–59.84% 范围内。

### 4. 特征解释

[![特征解释：对照模型逻辑回归标准化系数与选定模型 XGBoost 特征重要性](docs/images/dashboard-features.png)](docs/images/dashboard-features.png)

左栏是对照模型逻辑回归的标准化系数，可以看到正负方向，`Amount`（+1.83）、`V4`（+1.15）、`V14`（-1.06）、`V12`（-1.05）排在前面。右栏是选定模型 XGBoost 的原生特征重要性（分裂增益占比），`V14`（0.35）、`V10`（0.10）、`V4`（0.05）、`V12`（0.04）贡献靠前。`V14`、`V4`、`V12`、`V10` 在两类模型里都排在前列，但因为 `V1`–`V28` 是 PCA 匿名主成分，这些结果只能说明统计关联，没法还原成具体的商户、设备或地域原因。

### 5. AI 风控分析

[![AI 风控分析助手：预设问答、脱敏摘要与引用字段徽章](docs/images/dashboard-ai.png)](docs/images/dashboard-ai.png)

最后一页基于当前报告的汇总指标提供问答。没配密钥或者请求失败时，会自动给出同主题的离线摘要；在根目录 `.env` 配好 `AI_BASE_URL`、`AI_MODEL`、`AI_API_KEY`、`AI_TIMEOUT_SECONDS`（也兼容 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`）就能切到在线模型。发送给接口的只有脱敏后的汇总字段，不含原始 CSV 或逐笔交易，具体见 [运行与部署](docs/运行与部署.md)。

## 数据与决策口径

### 输入字段与时间切分

原始表要求无缺失、数值有限，`Class` 取 0（正常）或 1（欺诈）。全量数据按唯一 `Time` 升序切分，同秒记录不拆分：

```text
全量 284,807 笔（按唯一 Time 升序，同秒交易不拆开）
├── 训练集：0%–70%，192,974 笔（381 笔欺诈，0–129,937 秒）
│           └── SQLite 画像与标准化器仅在此段拟合
├── 验证集：70%–85%，47,995 笔（57 笔欺诈，129,938–150,823 秒）
│           └── 按 PR-AUC 选模型，用尾部加密网格搜索双阈值
└── 测试集：85%–100%，43,838 笔（54 笔欺诈，150,824–172,792 秒）
            └── 固定模型和阈值做一次冻结评估
```

### 策略动作与成本公式

模型分数低于复核阈值时放行，介于两条阈值之间时进人工复核，达到拦截阈值时直接拦截：

```text
模拟成本 = 漏放欺诈金额加权损失（单笔金额下限取 1）
         + 预计误拦正常笔数 × 6
         + 人工复核笔数 × 1.5
```

人工复核假设欺诈召回率 90%、正常误判率 1%，容量上限为总笔数的 2%。因为复核环节的漏判和误判按期望计入，报告里的预计漏放（12.1 笔）和预计误拦（11.29 笔）会带小数。模拟成本只和「全部放行」基线比较，不代表替换线上原有规则后的净收益。

## 目录说明

```text
fraud_risk_intermediate/
├── run.py                      # 命令行入口（demo / train / dashboard）
├── fraud_model.py              # 唯一 Time 切分、成本计算与尾部加密双阈值搜索
├── experiments.py              # 两类模型对比、9 组成本敏感性、误差分析与特征导出
├── sql_analysis.py             # SQLite 内存库数据质量核查与画像查询
├── sql/fraud_eda.sql           # 质量、金额区间与相对小时 SQLite 查询
├── dashboard.py                # 5 页中文 Streamlit + Altair 看板
├── ai_assistant.py             # 双前缀 .env 兼容、脱敏报告提取、离线摘要与在线问答
├── notebooks/                  # ULB 反欺诈建模与决策分析 Notebook（含运行输出）
├── reports/
│   ├── latest.json             # 实验报告与前端分箱数据
│   └── hour_profile.csv        # 相对小时交易量、欺诈率与平均金额
├── docs/                       # 业务分析报告、运行部署说明、流程图与 6 张看板截图
└── tests/test_core.py          # 19 项核心测试（防泄漏切分、阈值、SQLite、AI 降级与看板）
```

逐笔测试打分文件 `reports/test_scores.csv` 已被 `.gitignore` 忽略，不提交到仓库。

## 已知局限

- 数据只覆盖约 48 小时，测试集欺诈样本只有 54 笔，样本偏小，不能直接说明跨月稳定性。
- 同一验证集既用来挑模型又用来搜双阈值，存在一定多重比较影响。
- 模型训练时做了类别加权，输出的分数主要用于排序和阈值切分，不能直接当作真实欺诈发生率。
- `V1`–`V28` 是匿名 PCA 主成分，无法做业务归因；赔付倍率、复核准确率、单笔费用都是离线假设，上线前需要换成实际账单数据重新估计。

## 参考与文档

- 项目文档：[业务分析报告](docs/业务分析报告.md) · [运行与部署](docs/运行与部署.md)
- 数据集：[Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 参考资料：[Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook)
