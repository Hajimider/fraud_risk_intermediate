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
    apply_review_limit,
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
BLOCK_SECONDS = 600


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


def bootstrap_intervals(
    y, scores, amounts, review_threshold, block_threshold, parameters, seed=DEFAULT_SEED, *, times
):
    """以非空时间块为单位有放回抽样，保留块内交易和同秒相关性。"""
    y, scores, allow, review, block = action_cost_arrays(y, scores, amounts, parameters)
    if np.unique(y).size != 2:
        raise ValueError("Bootstrap 需包含正常与欺诈样本")
    times = np.asarray(times, dtype=float)
    if times.shape != y.shape or not (np.isfinite(times) & (times >= 0)).all():
        raise ValueError("Bootstrap 时间必须为与标签等长的非负有限一维数组")
    order = np.argsort(times, kind="stable")
    boundaries = np.flatnonzero(np.diff(times[order] // BLOCK_SECONDS)) + 1
    blocks = np.split(order, boundaries)
    if len(blocks) < 2:
        raise ValueError("Bootstrap 至少需要两个非空时间块")
    rng = np.random.default_rng(seed)
    ap, savings = [], []
    rejected = 0
    while len(ap) < BOOTSTRAP_RESAMPLES:
        draw = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        sampled_y, sampled_scores = y[draw], scores[draw]
        if sampled_y.min() == sampled_y.max():
            rejected += 1
            if rejected >= 10 * BOOTSTRAP_RESAMPLES:
                raise ValueError("Bootstrap 单类样本过多，无法估计区间")
            continue
        ap.append(average_precision_score(sampled_y, sampled_scores))
        actions = classify_actions(sampled_scores, review_threshold, block_threshold)
        actions = apply_review_limit(actions, sampled_scores, parameters.review_capacity)
        baseline = allow[draw].sum()
        if baseline:
            losses = np.select([actions == "复核", actions == "拦截"], [review[draw], block[draw]], default=allow[draw])
            savings.append(1.0 - losses.sum() / baseline)

    def interval(values):
        return np.percentile(values, [2.5, 97.5]).tolist() if len(values) else [None, None]

    return {
        "重采样次数": len(ap),
        "seed": seed,
        "重采样方式": "非重叠时间块 Bootstrap",
        "时间块秒数": BLOCK_SECONDS,
        "非空块数": len(blocks),
        "单类重抽次数": rejected,
        "复核容量约束": True,
        "复核容量": parameters.review_capacity,
        "口径": "按 Time 从零起分块，等概率有放回抽取同数非空块，单类重抽。冻结模型和阈值，每轮按样本量限容，取百分位数区间。",
        "测试PR-AUC_95%CI": interval(ap),
        "策略成本降幅_95%CI": interval(savings),
    }


def score_psi(reference_scores, test_scores, bins=10, *, reference_name="训练"):
    """用基准段分位区间比较样本段评分分布，保留零占比分箱。"""
    reference, test = np.asarray(reference_scores, dtype=float), np.asarray(test_scores, dtype=float)
    for sample in (reference, test):
        if sample.ndim != 1 or not len(sample) or not (np.isfinite(sample) & (sample >= 0) & (sample <= 1)).all():
            raise ValueError("PSI 需要非空的 0 到 1 评分")
    cutoffs = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    cutoffs = cutoffs[(cutoffs > 0) & (cutoffs < 1)]
    edges = np.r_[0.0, cutoffs, 1.0]
    reference_share = np.histogram(reference, bins=edges)[0] / len(reference)
    test_share = np.histogram(test, bins=edges)[0] / len(test)
    epsilon = 1e-6
    expected, observed = np.maximum(reference_share, epsilon), np.maximum(test_share, epsilon)
    expected, observed = expected / expected.sum(), observed / observed.sum()
    contributions = (observed - expected) * np.log(observed / expected)
    psi = float(contributions.sum())
    return {
        "评分PSI": psi,
        "状态": "稳定" if psi < 0.10 else "轻度漂移" if psi < 0.25 else "明显漂移",
        "口径": f"{reference_name}评分{bins}分位分箱（合并重复分界），占比下限 1e-6 后归一化",
        "分箱": [
            {"分数下界": lo, "分数上界": hi, f"{reference_name}占比": tr, "测试占比": te, "PSI贡献": contribution}
            for lo, hi, tr, te, contribution in zip(
                edges[:-1], edges[1:], reference_share, test_share, contributions, strict=True
            )
        ],
    }


def _segment_sensitivity(segment, scores, policy, parameters):
    """冻结模型和阈值，每种口径独立从原始段取首笔，并按剩余笔数限容。"""
    rows = []
    review, block = policy["复核阈值"], policy["拦截阈值"]
    for method, subset in (("原始", None), ("全字段去重", segment.columns), ("特征去重", RAW_FEATURES)):
        keep = np.ones(len(segment), dtype=bool) if subset is None else ~segment.duplicated(subset).to_numpy()
        part, values = segment.loc[keep], np.asarray(scores)[keep]
        cost = cost_of_actions(
            part.Class, values, review, block, amounts=part.Amount, cost_params=parameters, enforce_capacity=True
        )
        actions = apply_review_limit(classify_actions(values, review, block), values, parameters.review_capacity)
        alerts = actions != "放行"
        rows.append({
            "口径": method,
            "剔除笔数": len(segment) - len(part),
            "笔数": len(part),
            "欺诈笔数": int(part.Class.sum()),
            "PR-AUC": float(average_precision_score(part.Class, values)) if part.Class.nunique() == 2 else None,
            "模拟成本": cost["模拟成本"],
            "复核笔数": cost["复核笔数"],
            "拦截笔数": cost["拦截笔数"],
            "工单笔数": int(alerts.sum()),
            "误报工单笔数": int((alerts & (part.Class.to_numpy() == 0)).sum()),
        })
    return rows


def deduplication_check(
    train, validation, test, models, validation_scores, test_scores, trees, seed, *, selected, policy, parameters
):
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
        "评估段口径": "冻结选定模型和双阈值，段内按时间保留首笔。全字段含时间和标签，特征仅含 Amount 和 V1–V28。工单按去重后笔数限容。",
        "评估段模型": selected,
        "验证集": _segment_sensitivity(validation, validation_scores[selected], policy, parameters),
        "测试集": _segment_sensitivity(test, test_scores[selected], policy, parameters),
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
            result = cost_of_actions(test.Class, test_score, review, block, amounts=test.Amount, cost_params=scenario, enforce_capacity=True)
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
    alerts = classify_actions(test_score, threshold, threshold) != "放行"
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
    frame = pd.read_csv(data_path, encoding="utf-8-sig") if data_path else make_demo_data(rows, seed)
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
        test.Class, test_score, review_threshold, block_threshold, amounts=test.Amount, cost_params=parameters, enforce_capacity=True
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
    gain_sum = importance.sum()
    if gain_sum > 0:
        importance /= gain_sum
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
    robustness = bootstrap_intervals(
        test.Class, test_score, test.Amount, review_threshold, block_threshold, parameters, seed, times=test.Time
    )
    robustness["去重敏感性"] = deduplication_check(
        train, validation, test, models, validation_scores, test_scores, trees, seed,
        selected=kind, policy=policy, parameters=parameters,
    )
    train_psi = score_psi(predict_scores(models[kind], train), test_score)
    validation_psi = score_psi(validation_score, test_score, reference_name="验证")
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
        "分布监控": {
            **train_psi,  # 旧版看板固定使用训练占比，保留原字段的真实含义。
            "主口径": "验证集对比测试集",
            "验证集对比测试集": validation_psi,
            "训练集对比测试集": train_psi,
            "说明": "主口径比较两段样本外评分。顶层旧字段仅保留训练对照，含样本内拟合效应，不能单独归因于时序漂移。",
        },
        "风险分布": histogram,
        "特征重要性": [{"特征": name, "重要性": value} for name, value in feature_importance],
        "LR系数": [{"特征": name, "系数": value, "绝对值": abs(value)} for name, value in lr_importance],
        "重要性方法": "XGBoost 平均分裂增益占比（importance_type=gain，按全部特征归一化）",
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
