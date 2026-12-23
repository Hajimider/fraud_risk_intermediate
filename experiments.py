"""ULB 信用卡欺诈建模与成本决策实验。"""

import hashlib
import json
import logging
from dataclasses import asdict, replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from platform import python_version
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud_model import (
    DEFAULT_SEED,
    DEFAULT_TREES,
    RAW_FEATURES,
    ROOT,
    SPLIT_RATIOS,
    CostParameters,
    action_cost_arrays,
    build_features,
    choose_policy,
    classification_metrics,
    classify_actions,
    cost_of_actions,
    make_demo_data,
    summarize_layers,
    time_split,
    validate_transactions,
)
from scoring import BUNDLE_VERSION, make_alert_queue, predict_scores, scored_transactions
from sql_analysis import analyze_transactions

LOGGER = logging.getLogger(__name__)
BOOTSTRAP_RESAMPLES = 500


def _fit(train, kind, trees, seed):
    started = perf_counter()
    if kind == "logistic":
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=1.0, max_iter=1200, class_weight="balanced", random_state=seed)),
        ])
    elif kind == "xgboost":
        model = XGBClassifier(
            n_estimators=trees,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=float((train.Class == 0).sum() / (train.Class == 1).sum()),
            importance_type="gain",
            tree_method="hist",
            n_jobs=2,
            random_state=seed,
        )
    else:
        raise ValueError(f"未知模型：{kind}")
    model.fit(build_features(train), train.Class)
    LOGGER.info("%s 拟合 %d 笔交易，耗时 %.2f 秒", kind, len(train), perf_counter() - started)
    return model


def bootstrap_intervals(y, scores, amounts, review_threshold, block_threshold, parameters, seed=DEFAULT_SEED):
    """对冻结模型和策略做分层行级 bootstrap，固定原测试段类别笔数。"""
    y, scores, allow, review, block = action_cost_arrays(y, scores, amounts, parameters)
    normal, fraud = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    if not len(normal) or not len(fraud):
        raise ValueError("Bootstrap 需包含正常与欺诈样本")
    actions = classify_actions(scores, review_threshold, block_threshold)
    losses = np.select([actions == "复核", actions == "拦截"], [review, block], default=allow)
    rng = np.random.default_rng(seed)
    ap, savings = [], []
    for _ in range(BOOTSTRAP_RESAMPLES):
        draw = np.concatenate((rng.choice(normal, len(normal)), rng.choice(fraud, len(fraud))))
        ap.append(average_precision_score(y[draw], scores[draw]))
        baseline = allow[draw].sum()
        if baseline:
            savings.append(1.0 - losses[draw].sum() / baseline)

    def interval(values):
        return np.percentile(values, [2.5, 97.5]).tolist() if len(values) else [None, None]

    return {
        "重采样次数": BOOTSTRAP_RESAMPLES,
        "seed": seed,
        "口径": "按实际标签分层重采样，固定测试类别笔数、模型和策略，使用百分位数区间",
        "测试PR-AUC_95%CI": interval(ap),
        "策略成本降幅_95%CI": interval(savings),
    }


def score_psi(train_scores, test_scores, bins=10):
    """用训练分位区间比较训练、测试评分分布，保留零占比分箱。"""
    train, test = np.asarray(train_scores, dtype=float), np.asarray(test_scores, dtype=float)
    for sample in (train, test):
        if sample.ndim != 1 or not len(sample) or not (np.isfinite(sample) & (sample >= 0) & (sample <= 1)).all():
            raise ValueError("PSI 需要非空的 0 到 1 评分")
    cutoffs = np.unique(np.quantile(train, np.linspace(0, 1, bins + 1)[1:-1]))
    cutoffs = cutoffs[(cutoffs > 0) & (cutoffs < 1)]
    edges = np.r_[0.0, cutoffs, 1.0]
    train_share = np.histogram(train, bins=edges)[0] / len(train)
    test_share = np.histogram(test, bins=edges)[0] / len(test)
    epsilon = 1e-6
    expected, observed = np.maximum(train_share, epsilon), np.maximum(test_share, epsilon)
    expected, observed = expected / expected.sum(), observed / observed.sum()
    contributions = (observed - expected) * np.log(observed / expected)
    psi = float(contributions.sum())
    return {
        "评分PSI": psi,
        "状态": "稳定" if psi < 0.10 else "轻度漂移" if psi < 0.25 else "明显漂移",
        "口径": "训练评分十分位分箱（合并重复分界），占比下限 1e-6 后归一化",
        "分箱": [
            {"分数下界": lo, "分数上界": hi, "训练占比": tr, "测试占比": te, "PSI贡献": contribution}
            for lo, hi, tr, te, contribution in zip(
                edges[:-1], edges[1:], train_share, test_share, contributions, strict=True
            )
        ],
    }


def deduplication_check(train, validation, test, models, validation_scores, test_scores, trees, seed):
    deduplicated = train.drop_duplicates()
    comparison = []
    for kind, original in models.items():
        fitted = _fit(deduplicated, kind, trees, seed) if len(deduplicated) != len(train) else original
        base_validation = float(average_precision_score(validation.Class, validation_scores[kind]))
        base_test = float(average_precision_score(test.Class, test_scores[kind]))
        adjusted_validation = float(average_precision_score(validation.Class, predict_scores(fitted, validation)))
        adjusted_test = float(average_precision_score(test.Class, predict_scores(fitted, test)))
        comparison.append({
            "模型": kind,
            "原验证PR-AUC": base_validation,
            "去重验证PR-AUC": adjusted_validation,
            "验证变化": adjusted_validation - base_validation,
            "原测试PR-AUC": base_test,
            "去重测试PR-AUC": adjusted_test,
            "测试变化": adjusted_test - base_test,
        })
    return {
        "剔除训练重复行": len(train) - len(deduplicated),
        "口径": "只在训练段按全字段去重，重新拟合两类模型；验证、测试口径与模型选择保持冻结",
        "模型对照": comparison,
    }


def risk_score_histogram(scores, review_threshold, block_threshold):
    """在固定刻度上加入动作阈值，无交易的区间不展示。"""
    values = np.asarray(scores, dtype=float)
    edges = np.unique(np.clip([0.0, 0.05, 0.2, 0.5, review_threshold, block_threshold, 1.0], 0, 1))
    labels = [f"{edge:.2%}" for edge in edges]
    if len(set(labels)) != len(edges):
        labels = [f"{(Decimal(str(edge)) * 100).normalize():f}%" for edge in edges]
    # 若阈值恰为 1，满分交易的动作可能和最后一个区间不同。
    split_max_score = 1.0 in (review_threshold, block_threshold)
    starts = np.searchsorted(edges, values, side="right") - 1
    if not split_max_score:
        starts[values == 1.0] = len(edges) - 2
    actions = classify_actions(values, review_threshold, block_threshold)
    rows = []
    for index, low_label in enumerate(labels):
        matches = starts == index
        count = int(matches.sum())
        if count:
            interval = f"{low_label}–{labels[index + 1]}" if index < len(labels) - 1 else low_label
            rows.append({"风险区间": interval, "处置": str(actions[matches][0]), "交易笔数": count, "占比": count / len(values)})
    return rows


def cost_sensitivity(validation, validation_score, test, test_score, parameters):
    rows = []
    for multiplier in (0.5, 1.0, 2.0):
        for false_block_cost in (3.0, 6.0, 12.0):
            scenario = replace(parameters, fraud_loss_multiplier=multiplier, false_block_cost=false_block_cost)
            policy = choose_policy(validation.Class, validation_score, amounts=validation.Amount, cost_params=scenario)
            review, block = policy["复核阈值"], policy["拦截阈值"]
            result = cost_of_actions(test.Class, test_score, review, block, amounts=test.Amount, cost_params=scenario)
            rows.append(
                {
                    "欺诈损失倍数": multiplier,
                    "误拦成本": false_block_cost,
                    "复核阈值": review,
                    "拦截阈值": block,
                    "验证复核率": policy["复核率"],
                    **result,
                }
            )
    return rows


def analyze_errors(test, test_score, threshold, parameters):
    alerts = test_score >= threshold
    missed = test.loc[(test.Class == 1) & ~alerts, ["Time", "Amount"]].copy()
    missed["风险评分"] = test_score[(test.Class == 1) & ~alerts]
    missed = missed.sort_values("Amount", ascending=False)
    losses = missed.Amount.clip(lower=parameters.min_fraud_loss) * parameters.fraud_loss_multiplier
    false_alerts = test.loc[(test.Class == 0) & alerts, "Amount"]
    return {
        "漏判": {"笔数": len(missed), "交易金额合计": float(missed.Amount.sum()), "直接漏放损失": float(losses.sum())},
        "误报": {"笔数": len(false_alerts), "交易金额合计": float(false_alerts.sum())},
        "漏放损失前3笔占比": float(losses.head(3).sum() / losses.sum()) if losses.sum() else None,
    }, missed.head(10).to_dict("records")


def run_experiment(
    data_path=None, rows=12000, trees=DEFAULT_TREES, seed=DEFAULT_SEED, output_dir=None, bundle_path=None
):
    started = perf_counter()
    if trees < 1 or not 0 <= seed <= 2**32 - 1:
        raise ValueError("trees 必须为正整数，seed 必须在 0 到 2**32-1 之间")
    if output_dir is None:
        output_dir = ROOT / "reports" if data_path else ROOT / "reports" / "demo"
    output = Path(output_dir)
    if bundle_path is None:
        location = ROOT if data_path and output.resolve() == ROOT / "reports" else output
        bundle_path = location / "artifacts" / "model_bundle.joblib"
    bundle_path = Path(bundle_path)
    frame = pd.read_csv(data_path) if data_path else make_demo_data(rows, seed)
    frame = validate_transactions(frame, require_labels=True)
    source = "ULB creditcard.csv" if data_path else "合成演示数据"
    train, validation, test = time_split(frame)
    if any(part.Class.nunique() != 2 for part in (train, validation, test)):
        raise ValueError("训练集、验证集和测试集都需包含正常与欺诈样本")
    LOGGER.info("按时序切分为 %d / %d / %d 笔", len(train), len(validation), len(test))
    analysis, hourly = analyze_transactions(train)
    models = {kind: _fit(train, kind, trees, seed) for kind in ("logistic", "xgboost")}
    validation_scores = {kind: predict_scores(model, validation) for kind, model in models.items()}
    comparison = [
        {
            "模型": kind,
            "验证PR-AUC": float(average_precision_score(validation.Class, scores)),
            "验证ROC-AUC": float(roc_auc_score(validation.Class, scores)),
        }
        for kind, scores in validation_scores.items()
    ]
    kind = max(comparison, key=lambda row: row["验证PR-AUC"])["模型"]
    validation_score = validation_scores[kind]
    parameters = CostParameters()
    policy = choose_policy(validation.Class, validation_score, amounts=validation.Amount, cost_params=parameters)
    review_threshold, block_threshold = policy["复核阈值"], policy["拦截阈值"]
    test_scores = {name: predict_scores(model, test) for name, model in models.items()}
    test_score = test_scores[kind]
    metrics = classification_metrics(test.Class, test_score, review_threshold)
    test_cost = cost_of_actions(
        test.Class, test_score, review_threshold, block_threshold, amounts=test.Amount, cost_params=parameters
    )
    sensitivity = cost_sensitivity(validation, validation_score, test, test_score, parameters)
    errors, missed_cases = analyze_errors(test, test_score, review_threshold, parameters)
    histogram = risk_score_histogram(test_score, review_threshold, block_threshold)

    lr_model = models["logistic"]["model"]
    lr_importance = sorted(
        zip(RAW_FEATURES, lr_model.coef_[0].tolist(), strict=True), key=lambda pair: abs(pair[1]), reverse=True
    )[:15]
    xgb_model = models["xgboost"]
    importance = xgb_model.feature_importances_.astype(float)
    total_gain = importance.sum()
    if total_gain > 0:
        importance /= total_gain
    feature_importance = sorted(
        zip(RAW_FEATURES, importance.tolist(), strict=True), key=lambda pair: pair[1], reverse=True
    )[:15]
    scored = scored_transactions(
        test, test_score, review_threshold, block_threshold, review_capacity=parameters.review_capacity
    )
    y, _, *cost_arrays = action_cost_arrays(test.Class, test_score, test.Amount, parameters)
    layers = summarize_layers(y, scored["处置动作"].to_numpy(), cost_arrays)
    run_config = {
        "trees": trees,
        "seed": seed,
        "split_ratios": list(SPLIT_RATIOS),
        "模型参数": {
            "logistic": {
                "scaler": {"class": "StandardScaler", **models["logistic"]["scaler"].get_params()},
                "model": lr_model.get_params(),
            },
            "xgboost": {key: value for key, value in xgb_model.get_params().items() if value is not None and key != "missing"},
        },
        "版本": {
            "Python": python_version(), "pandas": pd.__version__, "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    robustness = bootstrap_intervals(test.Class, test_score, test.Amount, review_threshold, block_threshold, parameters, seed)
    robustness["去重敏感性"] = deduplication_check(
        train, validation, test, models, validation_scores, test_scores, trees, seed
    )
    report = {
        "实验配置": run_config,
        "数据来源": source,
        "总笔数": len(frame),
        "欺诈笔数": int(frame.Class.sum()),
        "时间切分": {"训练集": len(train), "验证集": len(validation), "测试集": len(test)},
        "时间切分详情": [
            {
                "数据段": label,
                "笔数": len(part),
                "欺诈笔数": int(part.Class.sum()),
                "起始相对秒": int(part.Time.min()),
                "结束相对秒": int(part.Time.max()),
            }
            for label, part in (("训练集", train), ("验证集", validation), ("测试集", test))
        ],
        "模型比较": comparison,
        "选定模型": "逻辑回归" if kind == "logistic" else "XGBoost",
        "测试指标": metrics,
        "策略": policy,
        "测试成本": test_cost,
        "分层复盘": layers,
        "稳健性检验": robustness,
        "分布监控": score_psi(predict_scores(models[kind], train), test_score),
        "风险分布": histogram,
        "特征重要性": [{"特征": name, "重要性": value} for name, value in feature_importance],
        "LR系数": [{"特征": name, "系数": value, "绝对值": abs(value)} for name, value in lr_importance],
        "重要性方法": "XGBoost 特征重要性",
        "SQL数据概况": analysis,
        "小时概况": hourly.to_dict("records"),
        "大额漏放案例": missed_cases,
        "误差分析": errors,
        "成本敏感性分析": sensitivity,
        "成本假设": {
            "欺诈损失倍数": parameters.fraud_loss_multiplier,
            "单笔欺诈损失下限": parameters.min_fraud_loss,
            "单笔误拦成本": parameters.false_block_cost,
            "单笔人工复核费用": parameters.review_cost,
            "复核容量": parameters.review_capacity,
            "复核欺诈召回率": parameters.review_recall,
            "复核正常误判率": parameters.review_false_positive_rate,
        },
        "生成时间": datetime.now(timezone.utc).isoformat(),
    }
    if data_path:
        digest = hashlib.sha256()
        with Path(data_path).open("rb") as source_file:
            for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(chunk)
        report["数据SHA256"] = digest.hexdigest()
    bundle = {
        "bundle_version": BUNDLE_VERSION,
        "model": models[kind],
        "feature_columns": RAW_FEATURES.copy(),
        "review_threshold": review_threshold,
        "block_threshold": block_threshold,
        "cost_parameters": asdict(parameters),
        "metadata": {
            **run_config, "选定模型": report["选定模型"], "生成时间": report["生成时间"], "数据来源": source,
            "数据SHA256": report.get("数据SHA256"),
        },
    }
    report_json = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    queue = make_alert_queue(scored)
    output.mkdir(parents=True, exist_ok=True)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, bundle_path)
    scored.to_csv(output / "test_scores.csv", index=False, encoding="utf-8-sig")
    queue.to_csv(output / "alert_queue.csv", index=False, encoding="utf-8-sig")
    hourly.to_csv(output / "hour_profile.csv", index=False, encoding="utf-8-sig")
    (output / "latest.json").write_text(report_json, encoding="utf-8")
    LOGGER.info("实验完成，选定 %s，导出 %d 条工单，总耗时 %.2f 秒", kind, len(queue), perf_counter() - started)
    return report
