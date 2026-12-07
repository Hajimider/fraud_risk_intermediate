"""ULB 信用卡欺诈建模、概率校准与成本决策实验。"""

import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.preprocessing import StandardScaler
from xgboost import DMatrix, XGBClassifier

from fraud_model import (
    RAW_FEATURES,
    CostParameters,
    build_features,
    choose_policy,
    classification_metrics,
    cost_of_actions,
    make_demo_data,
    rolling_time_splits,
)
from sql_analysis import analyze_transactions


def _features(frame, mode):
    values = build_features(frame)
    if mode == "amount":
        return values.drop(columns="LogAmount")
    if mode == "log":
        return values.drop(columns="Amount")
    return values


def _fit(train, kind, mode, trees, seed):
    scaler = StandardScaler()
    x_train = scaler.fit_transform(_features(train, mode))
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
            tree_method="hist",
            n_jobs=2,
            random_state=seed,
        )
        model.fit(x_train, train.Class, verbose=False)
    return model, scaler


def _predict(model, scaler, frame, mode):
    return model.predict_proba(scaler.transform(_features(frame, mode)))[:, 1]


def reliability_bins(labels, scores, bins=10):
    data = pd.DataFrame({"label": np.asarray(labels), "score": np.asarray(scores)})
    edges = np.unique(np.quantile(data.score, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return [
            {"平均预测概率": float(data.score.mean()), "实际欺诈率": float(data.label.mean()), "交易笔数": len(data)}
        ]
    data["bin"] = pd.cut(data.score, edges, include_lowest=True, duplicates="drop")
    return [
        {"平均预测概率": float(group.score.mean()), "实际欺诈率": float(group.label.mean()), "交易笔数": len(group)}
        for _, group in data.groupby("bin", observed=True)
    ]


def risk_score_histogram(scores, review_threshold, block_threshold):
    values = np.asarray(scores, dtype=float)
    edges = np.unique(np.clip([0.0, 1e-4, 1e-3, review_threshold, block_threshold, 1.0], 0, 1))
    rows = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        upper = values <= high if high == 1.0 else values < high
        mask = (values >= low) & upper
        for action, action_mask in (
            ("放行", values < review_threshold),
            ("复核", (values >= review_threshold) & (values < block_threshold)),
            ("拦截", values >= block_threshold),
        ):
            count = int((mask & action_mask).sum())
            if count:
                rows.append(
                    {
                        "风险区间": f"{low:.4%}–{high:.4%}",
                        "处置": action,
                        "交易笔数": count,
                        "占比": count / len(values),
                    }
                )
    return rows


def _platt_fit(scores, labels):
    clipped = np.clip(np.asarray(scores), 1e-8, 1 - 1e-8)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, max_iter=1200).fit(logits, labels)

    def calibrate(values):
        values = np.clip(np.asarray(values), 1e-8, 1 - 1e-8)
        values = np.log(values / (1 - values)).reshape(-1, 1)
        return model.predict_proba(values)[:, 1]

    return calibrate


def split_calibration(train):
    """以唯一时间戳划出前 85% 拟合段和后 15% 校准段。"""
    times = np.sort(train.Time.unique())
    if len(times) < 2:
        raise ValueError("校准切分至少需要两个不同交易时间")
    cutoff = times[max(1, int(len(times) * 0.85)) - 1]
    return train.loc[train.Time <= cutoff], train.loc[train.Time > cutoff]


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
    missed["风险概率"] = test_score[(test.Class == 1) & ~alerts]
    missed = missed.sort_values("Amount", ascending=False)
    losses = missed.Amount.clip(lower=parameters.min_fraud_loss) * parameters.fraud_loss_multiplier
    false_alerts = test.loc[(test.Class == 0) & alerts, "Amount"]
    return {
        "漏判": {"笔数": len(missed), "交易金额合计": float(missed.Amount.sum()), "直接漏放损失": float(losses.sum())},
        "误报": {"笔数": len(false_alerts), "交易金额合计": float(false_alerts.sum())},
        "漏放损失前3笔占比": float(losses.head(3).sum() / losses.sum()) if losses.sum() else None,
    }, missed.head(10).to_dict("records")


def run_experiment(data_path, rows, trees, seed, output_dir, tuning_trials):
    frame = pd.read_csv(data_path) if data_path else make_demo_data(rows, seed)
    source = "ULB creditcard.csv" if data_path else "合成演示数据"
    required = ["Time", "Class", *RAW_FEATURES]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"数据缺少字段：{', '.join(sorted(missing))}")
    frame = frame[required].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(frame.to_numpy()).all() or not frame.Class.isin([0, 1]).all():
        raise ValueError("输入数据必须为无缺失有限数值，Class 只能为 0 或 1")
    windows, test = rolling_time_splits(frame)
    analysis, hourly = analyze_transactions(windows[-1]["train"])
    folds = []
    for window in windows:
        folds.append((window["train"], window["validation"], window["窗口"]))
    candidates = {}
    for kind in ("logistic", "xgboost"):
        for mode in ("amount", "log", "both"):
            aps = []
            for train, valid, _ in folds:
                model, scaler = _fit(train, kind, mode, trees, seed)
                aps.append(float(average_precision_score(valid.Class, _predict(model, scaler, valid, mode))))
            candidates[(kind, mode)] = aps
    selected = max(candidates, key=lambda key: float(np.mean(candidates[key])))
    kind, mode = selected
    train = windows[-1]["train"]
    validation = windows[-1]["validation"]
    fitting, calibration_train = split_calibration(train)
    if min(fitting.Class.nunique(), calibration_train.Class.nunique()) < 2:
        raise ValueError("拟合段和校准段都需包含正常与欺诈样本")
    model, scaler = _fit(fitting, kind, mode, trees, seed)
    calibration_raw = _predict(model, scaler, calibration_train, mode)
    platt = _platt_fit(calibration_raw, calibration_train.Class)
    validation_raw = _predict(model, scaler, validation, mode)
    validation_score = platt(validation_raw)
    parameters = CostParameters()
    policy = choose_policy(validation.Class, validation_score, amounts=validation.Amount, cost_params=parameters)
    test_raw = _predict(model, scaler, test, mode)
    test_score = platt(test_raw)
    test_cost = cost_of_actions(
        test.Class, test_score, policy["复核阈值"], policy["拦截阈值"], amounts=test.Amount, cost_params=parameters
    )
    metrics = classification_metrics(test.Class, test_score, policy["复核阈值"])
    metrics.update(
        {
            "Brier": float(brier_score_loss(test.Class, test_score)),
            "未校准Brier": float(brier_score_loss(test.Class, test_raw)),
        }
    )
    best_modes = {
        model_name: max(
            ("amount", "log", "both"),
            key=lambda candidate_mode: float(np.mean(candidates[(model_name, candidate_mode)])),
        )
        for model_name in ("logistic", "xgboost")
    }
    comparison = [
        {
            "模型": name,
            "金额特征": best_modes[name],
            "平均PR-AUC": float(np.mean(candidates[(name, best_modes[name])])),
            "折间PR-AUC": candidates[(name, best_modes[name])],
        }
        for name in ("logistic", "xgboost")
    ]
    rolling_validation = [
        {"窗口": window["窗口"], "模型": name, "PR-AUC": candidates[(name, best_modes[name])][index]}
        for index, window in enumerate(windows)
        for name in ("logistic", "xgboost")
    ]
    ablation = [
        {"模型": name, "金额特征": candidate_mode, "平均PR-AUC": float(np.mean(values))}
        for (name, candidate_mode), values in candidates.items()
    ]
    histogram = risk_score_histogram(test_score, policy["复核阈值"], policy["拦截阈值"])
    xgb_mode = max(("amount", "log", "both"), key=lambda value: float(np.mean(candidates[("xgboost", value)])))
    if kind == "xgboost":
        xgb_model, xgb_scaler = model, scaler
    else:
        xgb_model, xgb_scaler = _fit(fitting, "xgboost", xgb_mode, trees, seed)
    sample = _features(test, xgb_mode).sample(min(2000, len(test)), random_state=seed)
    shap_values = xgb_model.get_booster().predict(DMatrix(xgb_scaler.transform(sample)), pred_contribs=True)
    importance = np.abs(np.asarray(shap_values)[:, :-1]).mean(axis=0)
    feature_importance = sorted(
        zip(sample.columns, importance.tolist(), strict=True), key=lambda pair: pair[1], reverse=True
    )[:15]
    lr_mode = max(("amount", "log", "both"), key=lambda value: float(np.mean(candidates[("logistic", value)])))
    lr_model = model if kind == "logistic" else _fit(fitting, "logistic", lr_mode, trees, seed)[0]
    lr_importance = sorted(
        zip(_features(fitting, lr_mode).columns, lr_model.coef_[0].tolist(), strict=True),
        key=lambda pair: abs(pair[1]),
        reverse=True,
    )[:15]
    sensitivity = cost_sensitivity(validation, validation_score, test, test_score, parameters)
    errors, missed_cases = analyze_errors(test, test_score, policy["复核阈值"], parameters)
    importance_method = "XGBoost SHAP"
    calibration = {
        "未校准Brier": float(brier_score_loss(validation.Class, validation_raw)),
        "Platt校准Brier": float(brier_score_loss(validation.Class, validation_score)),
        "未校准分箱": reliability_bins(validation.Class, validation_raw),
        "Platt校准分箱": reliability_bins(validation.Class, validation_score),
    }
    report = {
        "数据来源": source,
        "总笔数": len(frame),
        "欺诈笔数": int(frame.Class.sum()),
        "时间切分": {"训练集": len(windows[-1]["train"]), "验证集": len(validation), "测试集": len(test)},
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
        "训练内部切分": {
            "拟合笔数": len(fitting),
            "校准笔数": len(calibration_train),
            "拟合结束相对秒": int(fitting.Time.max()),
            "校准起始相对秒": int(calibration_train.Time.min()),
            "XGBoost 树数": trees,
        },
        "滚动验证": rolling_validation,
        "滚动验证窗口": [
            {
                "窗口": label,
                "训练笔数": len(fold_train),
                "验证笔数": len(valid),
                "欺诈笔数": int(valid.Class.sum()),
                "基线 AP": float(valid.Class.mean()),
            }
            for fold_train, valid, label in folds
        ],
        "模型比较": comparison,
        "金额消融": ablation,
        "选定模型": "逻辑回归" if kind == "logistic" else "XGBoost",
        "选定金额特征": mode,
        "测试指标": metrics,
        "策略": policy,
        "测试成本": test_cost,
        "概率校准": calibration,
        "风险分布": histogram,
        "可靠性分箱": reliability_bins(test.Class, test_score),
        "特征重要性": [{"特征": name, "重要性": value} for name, value in feature_importance],
        "LR系数": [{"特征": name, "系数": value, "绝对值": abs(value)} for name, value in lr_importance],
        "重要性方法": importance_method,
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
    pd.DataFrame({"欺诈标签": test.Class.to_numpy(), "欺诈概率": test_score}).to_csv(
        output / "test_scores.csv", index=False, encoding="utf-8-sig"
    )
    hourly.to_csv(output / "hour_profile.csv", index=False, encoding="utf-8-sig")
    return report
