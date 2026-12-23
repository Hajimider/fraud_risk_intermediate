"""按时间切分交易数据，比较模型并评估双阈值策略。"""

import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_TREES = 160
DEFAULT_SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)
COST_TOL = 1e-9
ACTIONS = ("放行", "复核", "拦截")
LOGGER = logging.getLogger(__name__)
RAW_FEATURES = ["Amount", *[f"V{i}" for i in range(1, 29)]]


def make_demo_data(rows=12000, seed=DEFAULT_SEED):
    x, y = make_classification(
        n_samples=rows,
        n_features=29,
        n_informative=12,
        n_redundant=5,
        weights=[0.995, 0.005],
        class_sep=1.4,
        random_state=seed,
    )
    frame = pd.DataFrame(x, columns=RAW_FEATURES)
    frame["Amount"] = np.exp(frame["Amount"] * 0.7 + 3)
    frame.insert(0, "Time", np.arange(rows, dtype=float) * 60)
    frame["Class"] = y
    return frame


def build_features(frame):
    """以相同的 29 个原始特征训练两类模型。"""
    return frame[RAW_FEATURES].copy()


def validate_transactions(frame, require_labels=False):
    required = ["Time", *RAW_FEATURES, *(["Class"] if require_labels else [])]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"数据缺少字段：{', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("交易表不能为空")
    numeric = frame[required].apply(pd.to_numeric, errors="coerce")
    invalid = ~np.isfinite(numeric.to_numpy(dtype=float))
    if invalid.any():
        columns = numeric.columns[invalid.any(axis=0)]
        raise ValueError(f"输入列必须为无缺失有限数值：{', '.join(columns)}")
    if (numeric[["Time", "Amount"]] < 0).any().any():
        raise ValueError("Time 和 Amount 必须为非负数")
    if require_labels and not numeric.Class.isin([0, 1]).all():
        raise ValueError("Class 只能为 0 或 1")
    LOGGER.info("字段及数值校验通过，共 %d 笔交易，含标签=%s", len(numeric), require_labels)
    return numeric


def time_split(frame):
    """按唯一时间戳顺序切分，确保同一时刻不会跨数据集。"""
    ordered = frame.sort_values("Time", kind="stable").reset_index(drop=True)
    times = np.sort(ordered["Time"].unique())
    first = max(1, int(len(times) * SPLIT_RATIOS[0]))
    second = max(2, int(len(times) * round(sum(SPLIT_RATIOS[:2]), 2)))
    if len(times) < 4 or second >= len(times):
        raise ValueError("至少需要4个不同交易时间才能进行时间切分")
    first_time, second_time = times[first - 1], times[second - 1]
    train = ordered.loc[ordered.Time <= first_time]
    validation = ordered.loc[(ordered.Time > first_time) & (ordered.Time <= second_time)]
    test = ordered.loc[ordered.Time > second_time]
    return train, validation, test


@dataclass(frozen=True)
class CostParameters:
    fraud_loss: float = 100.0
    false_block_cost: float = 6.0
    review_cost: float = 1.5
    review_capacity: float = 0.02
    review_recall: float = 0.9
    review_false_positive_rate: float = 0.01
    min_fraud_loss: float = 1.0
    fraud_loss_multiplier: float = 1.0

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"成本参数 {key} 必须为有限非负数")
        for key in ("review_capacity", "review_recall", "review_false_positive_rate"):
            if getattr(self, key) > 1:
                raise ValueError(f"成本参数 {key} 必须在0到1之间")


def action_cost_arrays(y_true, scores, amounts, parameters):
    y, score = np.asarray(y_true), np.asarray(scores, dtype=float)
    if y.ndim != 1 or score.ndim != 1 or len(y) != len(score) or not len(y):
        raise ValueError("标签和分数必须是等长非空一维数组")
    if not np.isin(y, [0, 1]).all() or not (np.isfinite(score) & (score >= 0) & (score <= 1)).all():
        raise ValueError("标签必须为0/1，分数必须为 0 到 1 的有限数值")
    if amounts is None:
        loss = np.full(len(y), parameters.fraud_loss * parameters.fraud_loss_multiplier)
    else:
        amount = np.asarray(amounts, dtype=float)
        if amount.shape != y.shape or not (np.isfinite(amount) & (amount >= 0)).all():
            raise ValueError("金额必须是等长非负有限数组")
        loss = np.maximum(amount, parameters.min_fraud_loss) * parameters.fraud_loss_multiplier
    allow = np.where(y == 1, loss, 0.0)
    review = (
        np.where(
            y == 1,
            loss * (1 - parameters.review_recall),
            parameters.review_false_positive_rate * parameters.false_block_cost,
        )
        + parameters.review_cost
    )
    block = np.where(y == 0, parameters.false_block_cost, 0.0)
    return y.astype(int), score, allow, review, block


def classify_actions(scores, review_threshold, block_threshold):
    """普通阈值含等号，1 表示关闭该动作，满分也不触发。"""
    if not 0 <= review_threshold <= block_threshold <= 1:
        raise ValueError("阈值必须满足 0 ≤ 复核阈值 ≤ 拦截阈值 ≤ 1")
    scores = np.asarray(scores, dtype=float)
    block = (block_threshold < 1) & (scores >= block_threshold)
    review = (review_threshold < 1) & (scores >= review_threshold)
    return np.select([block, review], [ACTIONS[2], ACTIONS[1]], default=ACTIONS[0])


def apply_review_limit(actions, scores, capacity):
    """在固定双阈值之外仅执行容量约束，按风险排序保留人工复核。"""
    if not (np.isfinite(capacity) and 0 <= capacity <= 1):
        raise ValueError("复核容量必须在0到1之间")
    actions = np.asarray(actions).copy()
    reviews = np.flatnonzero(actions == ACTIONS[1])
    limit = int(np.floor(len(actions) * capacity))
    if len(reviews) > limit:
        order = np.argsort(-np.asarray(scores)[reviews], kind="stable")
        actions[reviews[order[limit:]]] = ACTIONS[0]
    return actions


def summarize_layers(y, actions, cost_arrays):
    allow = cost_arrays[0]
    rows = []
    for name, assigned_cost in zip(ACTIONS, cost_arrays, strict=True):
        selected = actions == name
        count, fraud = int(selected.sum()), int(y[selected].sum())
        cost = float(assigned_cost[selected].sum())
        rows.append({
            "处置动作": name, "交易笔数": count, "实际欺诈数": fraud,
            "命中率": fraud / count if count else None, "分层成本": cost,
            "减损贡献": float(allow[selected].sum()) - cost,
        })
    return rows


def cost_of_actions(
    y_true,
    scores,
    review_threshold,
    block_threshold,
    amounts=None,
    cost_params=None,
    enforce_capacity=False,
    **overrides,
):
    """按动作估算成本；提供金额时漏放损失按金额加权。"""
    parameters = replace(cost_params or CostParameters(), **overrides)
    y, score, allow_cost, review_cost, block_cost = action_cost_arrays(y_true, scores, amounts, parameters)
    action = classify_actions(score, review_threshold, block_threshold)
    if enforce_capacity:
        action = apply_review_limit(action, score, parameters.review_capacity)
    review = action == "复核"
    block = action == "拦截"
    # 复核会漏判欺诈，也会误判正常交易，不能按完美审核计算。
    missed_mask = (action == "放行") & (y == 1)
    reviewed_fraud = review & (y == 1)
    fraud_cost = float(
        allow_cost[missed_mask].sum() + allow_cost[reviewed_fraud].sum() * (1 - parameters.review_recall)
    )
    missed = int(missed_mask.sum()) + int(reviewed_fraud.sum()) * (1 - parameters.review_recall)
    false_blocks = (
        int((block & (y == 0)).sum()) + int((review & (y == 0)).sum()) * parameters.review_false_positive_rate
    )
    review_count = int(review.sum())
    block_count = int(block.sum())
    cost = float(allow_cost[action == "放行"].sum() + review_cost[review].sum() + block_cost[block].sum())
    review_rate = review_count / len(y)
    baseline = float(allow_cost.sum())
    return {
        "放行笔数": int((action == "放行").sum()),
        "复核笔数": review_count,
        "拦截笔数": block_count,
        "预计漏放欺诈": float(missed),
        "预计误拦正常": float(false_blocks),
        "复核率": review_rate,
        "是否超出复核容量": review_rate > parameters.review_capacity,
        "模拟成本": float(cost),
        "漏放欺诈损失": fraud_cost,
        "人工复核费用": review_count * parameters.review_cost,
        "预计误拦损失": false_blocks * parameters.false_block_cost,
        "全部放行模拟成本": baseline,
        "相对全部放行成本变化": (cost - baseline) / baseline if baseline else None,
    }


def choose_policy(y_true, scores, review_capacity=None, amounts=None, cost_params=None, **overrides):
    """在分位阈值网格上搜索最低成本的放行、复核、拦截策略。"""
    parameters = replace(cost_params or CostParameters(), **overrides)
    if review_capacity is not None:
        parameters = replace(parameters, review_capacity=review_capacity)
    y, score, allow_cost, review_cost, block_cost = action_cost_arrays(y_true, scores, amounts, parameters)
    order = np.argsort(score, kind="stable")
    y, score = y[order], score[order]
    allow_cost, review_cost, block_cost = allow_cost[order], review_cost[order], block_cost[order]
    thresholds = np.unique(
        np.r_[
            np.quantile(score, np.r_[np.linspace(0, 0.96, 25), np.linspace(0.96, 0.99, 61), np.linspace(0.99, 1.0, 101)]),
            # 满分也可以单独进入动作区间，1 留给关闭动作。
            np.nextafter(1.0, 0.0) if score[-1] == 1.0 else 1.0,
            1.0,
        ]
    )
    starts = np.searchsorted(score, thresholds, side="left")
    starts[-1] = len(score)  # 阈值 1 与 classify_actions 的关闭语义一致。
    review_prefix = np.r_[0.0, np.cumsum(review_cost - allow_cost)]
    block_prefix = np.r_[0.0, np.cumsum(block_cost - allow_cost)]
    max_reviews = int(np.floor(len(y) * parameters.review_capacity))
    base_cost = float(allow_cost.sum())
    best = None
    for low_index, review_start in enumerate(starts):
        for high_index in range(low_index, len(starts)):
            block_start = starts[high_index]
            review_count = int(block_start - review_start)
            if review_count > max_reviews:
                continue
            total_cost = (
                base_cost
                + review_prefix[block_start]
                - review_prefix[review_start]
                + block_prefix[-1]
                - block_prefix[block_start]
            )
            candidate = (float(total_cost), review_count, float(thresholds[low_index]), float(thresholds[high_index]))
            if (
                best is None
                or total_cost < best[0] - COST_TOL
                or (abs(total_cost - best[0]) <= COST_TOL and review_count < best[1])
            ):
                best = candidate
    if best is None:
        raise ValueError("没有满足复核容量上限的策略")
    _, _, review_threshold, block_threshold = best
    return {
        "复核阈值": review_threshold,
        "拦截阈值": block_threshold,
        **cost_of_actions(y_true, scores, review_threshold, block_threshold, amounts=amounts, cost_params=parameters),
    }


def classification_metrics(y_true, scores, threshold=0.5):
    y = np.asarray(y_true, dtype=int)
    pred = classify_actions(scores, threshold, threshold) != "放行"
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y)) == 2
    return {
        "平均精确率AP": float(average_precision_score(y, scores)) if both_classes else None,
        "ROC-AUC": float(roc_auc_score(y, scores)) if both_classes else None,
        "精确率": float(precision_score(y, pred, zero_division=0)),
        "召回率": float(recall_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "真阴性": int(tn),
        "假阳性": int(fp),
        "假阴性": int(fn),
        "真阳性": int(tp),
    }

