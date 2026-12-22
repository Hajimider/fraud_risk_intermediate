"""ULB 信用卡欺诈建模与成本决策实验。"""

import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud_model import (
    RAW_FEATURES,
    ROOT,
    CostParameters,
    build_features,
    choose_policy,
    classification_metrics,
    cost_of_actions,
    make_demo_data,
    time_split,
)
from sql_analysis import analyze_transactions


def _fit(train, kind, trees, seed):
    scaler = StandardScaler()
    x_train = scaler.fit_transform(build_features(train))
    if kind == "logistic":
        model = LogisticRegression(C=1.0, max_iter=1200, class_weight="balanced", random_state=seed)
        model.fit(x_train, train.Class)
    else:
        model = XGBClassifier(
            n_estimators=trees,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=float((train.Class == 0).sum() / (train.Class == 1).sum()),
            eval_metric="aucpr",
            importance_type="gain",
            tree_method="hist",
            n_jobs=2,
            random_state=seed,
        )
        model.fit(x_train, train.Class, verbose=False)
    return model, scaler


def _predict(model, scaler, frame):
    # 与策略搜索使用同一浮点精度，避免阈值比较时被舍入成 XGBoost 的 float32。
    return model.predict_proba(scaler.transform(build_features(frame)))[:, 1].astype(float)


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
    actions = np.where(values >= block_threshold, "拦截", np.where(values >= review_threshold, "复核", "放行"))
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


def run_experiment(data_path=None, rows=12000, trees=80, seed=42, output_dir=ROOT / "reports"):
    frame = pd.read_csv(data_path) if data_path else make_demo_data(rows, seed)
    source = "ULB creditcard.csv" if data_path else "合成演示数据"
    required = ["Time", "Class", *RAW_FEATURES]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"数据缺少字段：{', '.join(sorted(missing))}")
    frame = frame[required].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(frame.to_numpy()).all() or not frame.Class.isin([0, 1]).all():
        raise ValueError("输入数据必须为无缺失有限数值，Class 只能为 0 或 1")
    train, validation, test = time_split(frame)
    if any(part.Class.nunique() != 2 for part in (train, validation, test)):
        raise ValueError("训练集、验证集和测试集都需包含正常与欺诈样本")
    analysis, hourly = analyze_transactions(train)
    models = {kind: _fit(train, kind, trees, seed) for kind in ("logistic", "xgboost")}
    validation_scores = {kind: _predict(*pair, validation) for kind, pair in models.items()}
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
    test_score = _predict(*models[kind], test)
    metrics = classification_metrics(test.Class, test_score, review_threshold)
    test_cost = cost_of_actions(
        test.Class, test_score, review_threshold, block_threshold, amounts=test.Amount, cost_params=parameters
    )
    sensitivity = cost_sensitivity(validation, validation_score, test, test_score, parameters)
    errors, missed_cases = analyze_errors(test, test_score, review_threshold, parameters)
    histogram = risk_score_histogram(test_score, review_threshold, block_threshold)

    lr_model, _ = models["logistic"]
    lr_importance = sorted(
        zip(RAW_FEATURES, lr_model.coef_[0].tolist(), strict=True), key=lambda pair: abs(pair[1]), reverse=True
    )[:15]
    xgb_model, _ = models["xgboost"]
    importance = xgb_model.feature_importances_.astype(float)
    total_gain = importance.sum()
    if total_gain > 0:
        importance /= total_gain
    feature_importance = sorted(
        zip(RAW_FEATURES, importance.tolist(), strict=True), key=lambda pair: pair[1], reverse=True
    )[:15]
    report = {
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
        "决策成本": {
            "欺诈损失倍数": parameters.fraud_loss_multiplier,
            "误拦成本": parameters.false_block_cost,
            "复核成本": parameters.review_cost,
            "复核容量": parameters.review_capacity,
        },
        "生成时间": datetime.now(timezone.utc).isoformat(),
    }
    if data_path:
        report["数据SHA256"] = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "latest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    pd.DataFrame({"欺诈标签": test.Class.to_numpy(), "风险评分": test_score}).to_csv(
        output / "test_scores.csv", index=False, encoding="utf-8-sig"
    )
    hourly.to_csv(output / "hour_profile.csv", index=False, encoding="utf-8-sig")
    return report
