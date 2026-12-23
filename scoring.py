"""可信本地模型工件和离线批量评分。"""

import logging
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from fraud_model import (
    ACTIONS,
    RAW_FEATURES,
    CostParameters,
    apply_review_limit,
    build_features,
    classify_actions,
    validate_transactions,
)

LOGGER = logging.getLogger(__name__)
BUNDLE_VERSION = 1
SCORE_COLUMNS = ["Time", "Amount", "风险评分", "处置动作"]


def predict_scores(model, frame):
    # 保留 float64，避免阈值被反向舍入到 XGBoost 的 float32。
    scores = model.predict_proba(build_features(frame))[:, 1].astype(float)
    if not (np.isfinite(scores) & (scores >= 0) & (scores <= 1)).all():
        raise ValueError("模型输出了异常风险评分")
    return scores


def scored_transactions(frame, scores, review_threshold, block_threshold, review_capacity=None):
    result = frame[["Time", "Amount"]].reset_index(drop=True)
    if "Class" in frame:
        result["欺诈标签"] = frame.Class.to_numpy(dtype=int)
    result["风险评分"] = scores
    actions = classify_actions(scores, review_threshold, block_threshold)
    if review_capacity is not None:
        actions = apply_review_limit(actions, scores, review_capacity)
    result["处置动作"] = actions
    return result


def make_alert_queue(scored):
    queue = scored.loc[scored["处置动作"].isin(ACTIONS[1:]), SCORE_COLUMNS].copy()
    order = pd.Categorical(queue["处置动作"], categories=ACTIONS, ordered=True)
    queue = queue.assign(_order=order).sort_values(["_order", "风险评分"], ascending=False, kind="stable")
    queue.insert(0, "优先级序号", range(1, len(queue) + 1))
    return queue.drop(columns="_order")


def load_bundle(path):
    """joblib 可以执行序列化代码，仅加载自己生成的可信本地工件。"""
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("bundle_version") != BUNDLE_VERSION:
        raise ValueError("模型工件格式或版本不兼容")
    keys = {"model", "feature_columns", "review_threshold", "block_threshold", "cost_parameters", "metadata"}
    if not keys <= bundle.keys() or bundle["feature_columns"] != RAW_FEATURES:
        raise ValueError("模型工件缺少必要内容或特征顺序不兼容")
    if not hasattr(bundle["model"], "predict_proba"):
        raise ValueError("模型工件不支持风险评分")
    CostParameters(**bundle["cost_parameters"])
    classify_actions([], bundle["review_threshold"], bundle["block_threshold"])
    return bundle


def score_csv(input_path, bundle_path, output_path):
    start = perf_counter()
    source, artifact, output = map(Path, (input_path, bundle_path, output_path))
    if output.resolve() in {source.resolve(), artifact.resolve()}:
        raise ValueError("输出路径不能覆盖输入 CSV 或模型工件")
    raw = pd.read_csv(source)
    # 批量新交易无需实际标签，忽略 CSV 中额外传入的 Class。
    frame = validate_transactions(raw)
    bundle = load_bundle(artifact)
    scores = predict_scores(bundle["model"], frame)
    cost_params = CostParameters(**bundle["cost_parameters"])
    scored = scored_transactions(
        frame,
        scores,
        bundle["review_threshold"],
        bundle["block_threshold"],
        review_capacity=cost_params.review_capacity,
    )
    queue = make_alert_queue(scored)
    output.parent.mkdir(parents=True, exist_ok=True)
    queue.to_csv(output, index=False, encoding="utf-8-sig")
    LOGGER.info("完成批量评分 %d 笔，导出工单 %d 笔，耗时 %.2f 秒", len(frame), len(queue), perf_counter() - start)
    return queue
