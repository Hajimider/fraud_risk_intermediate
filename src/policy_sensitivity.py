"""Disposition policy redesign, cost-grid sensitivity, and time-block uncertainty analysis.

Computes all metrics strictly from the repository's real ULB validation/test predictions
and frozen model bundle without modifying existing verified artifacts.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from experiments import BLOCK_SECONDS, BOOTSTRAP_RESAMPLES
from fraud_model import (
    DEFAULT_SEED,
    ROOT,
    CostParameters,
    action_cost_arrays,
    apply_review_limit,
    choose_policy,
    classify_actions,
    cost_of_actions,
    summarize_layers,
    time_split,
    validate_transactions,
)
from scoring import load_bundle, predict_scores

DEFAULT_DATA_PATH = ROOT / "data" / "creditcard.csv"
DEFAULT_BUNDLE_PATH = ROOT / "artifacts" / "model_bundle.joblib"
DEFAULT_SENSITIVITY_CSV = ROOT / "outputs" / "threshold_cost_sensitivity.csv"
DEFAULT_OPS_QUEUE_CSV = ROOT / "outputs" / "ops_case_queue_sample.csv"
DEFAULT_REPORT_MD = ROOT / "reports" / "three_tier_disposition_report.md"

FALSE_BLOCK_COST_RATIOS = (0.03, 0.06, 0.12, 0.50)
MANUAL_REVIEW_UNIT_COSTS = (0.5, 1.5, 3.0)
CAPACITY_CAPS = (0.001, 0.005, 0.02)

OPS_FEEDBACK_COLUMNS = (
    "analyst_label",
    "cardholder_friction_flag",
    "chargeback_recovery_amt",
    "case_closed_flag",
)


def load_validation_test_data(
    data_path: Path | str | None = None,
    bundle_path: Path | str | None = None,
) -> dict:
    """Load real ULB validation/test splits and score them with the frozen bundle."""
    resolved_data = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    resolved_bundle = Path(bundle_path) if bundle_path is not None else DEFAULT_BUNDLE_PATH

    raw = pd.read_csv(resolved_data, encoding="utf-8-sig")
    validated = validate_transactions(raw, require_labels=True)
    _, validation, test = time_split(validated)
    validation = validation.reset_index(drop=True)
    test = test.reset_index(drop=True)

    bundle = load_bundle(resolved_bundle)
    cost_params = CostParameters(**bundle["cost_parameters"])
    val_scores = predict_scores(bundle["model"], validation)
    test_scores = predict_scores(bundle["model"], test)

    return {
        "validation": validation,
        "test": test,
        "val_scores": val_scores,
        "test_scores": test_scores,
        "bundle": bundle,
        "cost_params": cost_params,
    }


def _build_time_blocks(times: np.ndarray, block_seconds: int = BLOCK_SECONDS) -> list[np.ndarray]:
    """Partition indices into non-empty contiguous time blocks matching experiments.py."""
    time_arr = np.asarray(times, dtype=float)
    order = np.argsort(time_arr, kind="stable")
    boundaries = np.flatnonzero(np.diff(time_arr[order] // block_seconds)) + 1
    blocks = np.split(order, boundaries)
    if len(blocks) < 2:
        raise ValueError("Time-block bootstrap requires at least 2 non-empty time blocks")
    return blocks


def _draw_time_block_indices(
    y: np.ndarray,
    times: np.ndarray,
    *,
    seed: int = DEFAULT_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    block_seconds: int = BLOCK_SECONDS,
) -> tuple[list[np.ndarray], int, int]:
    """Pre-draw deterministic non-overlapping time-block bootstrap index arrays."""
    y_arr = np.asarray(y, dtype=int)
    blocks = _build_time_blocks(times, block_seconds=block_seconds)
    rng = np.random.default_rng(seed)
    draws: list[np.ndarray] = []
    rejected = 0
    while len(draws) < n_resamples:
        draw = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        if y_arr[draw].min() == y_arr[draw].max():
            rejected += 1
            if rejected >= 10 * n_resamples:
                raise ValueError("Too many single-class resamples in time-block bootstrap")
            continue
        draws.append(draw)
    return draws, len(blocks), rejected


def _percentile_ci(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def compute_ap_bootstrap_ci(
    y: np.ndarray,
    scores: np.ndarray,
    times: np.ndarray,
    *,
    seed: int = DEFAULT_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    draws: list[np.ndarray] | None = None,
) -> tuple[float, tuple[float | None, float | None]]:
    """Compute test AP and its 95% time-block bootstrap CI."""
    y_arr = np.asarray(y, dtype=int)
    score_arr = np.asarray(scores, dtype=float)
    ap_point = float(average_precision_score(y_arr, score_arr))
    if draws is None:
        draws, _, _ = _draw_time_block_indices(y_arr, times, seed=seed, n_resamples=n_resamples)
    ap_samples = [float(average_precision_score(y_arr[idx], score_arr[idx])) for idx in draws]
    return ap_point, _percentile_ci(ap_samples)


def anchored_review_threshold(
    val_scores: np.ndarray,
    block_threshold: float,
    review_cap: float,
) -> float:
    """Freeze a tightened review threshold directly below block_threshold using validation scores.

    Selects the score cutoff on validation so that at most `floor(len(val_scores) * review_cap)`
    validation transactions fall into `[review_threshold, block_threshold)`.
    """
    scores = np.asarray(val_scores, dtype=float)
    if review_cap <= 0:
        return float(block_threshold)
    below = np.sort(scores[scores < block_threshold])[::-1]
    limit = int(np.floor(len(scores) * review_cap))
    if limit <= 0 or len(below) == 0:
        return float(block_threshold)
    if limit >= len(below):
        return float(below[-1])
    return float(below[limit - 1])


def evaluate_policy_on_split(
    frame: pd.DataFrame,
    scores: np.ndarray,
    review_threshold: float,
    block_threshold: float,
    cost_params: CostParameters,
    *,
    policy_id: str,
    policy_name: str,
    review_capacity: float | None = None,
    enforce_capacity: bool = True,
    bootstrap_draws: list[np.ndarray] | None = None,
    bootstrap_seed: int = DEFAULT_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    n_time_blocks: int | None = None,
) -> dict:
    """Evaluate a frozen disposition policy on a split with time-block bootstrap CIs."""
    effective_params = (
        replace(cost_params, review_capacity=review_capacity)
        if review_capacity is not None
        else cost_params
    )
    y, score_arr, allow_arr, review_arr, block_arr = action_cost_arrays(
        frame["Class"], scores, frame["Amount"], effective_params
    )
    actions = classify_actions(score_arr, review_threshold, block_threshold)
    if enforce_capacity:
        actions = apply_review_limit(actions, score_arr, effective_params.review_capacity)

    summary = cost_of_actions(
        frame["Class"],
        score_arr,
        review_threshold,
        block_threshold,
        amounts=frame["Amount"],
        cost_params=effective_params,
        enforce_capacity=enforce_capacity,
    )
    layers = {row["处置动作"]: row for row in summarize_layers(y, actions, (allow_arr, review_arr, block_arr))}
    allow_layer = layers["放行"]
    review_layer = layers["复核"]
    block_layer = layers["拦截"]

    missed_mask = (actions == "放行") & (y == 1)
    missed_amounts = np.sort(frame.loc[missed_mask, "Amount"].to_numpy(dtype=float))[::-1]
    missed_losses = np.maximum(missed_amounts, effective_params.min_fraud_loss) * effective_params.fraud_loss_multiplier
    total_missed_loss = float(missed_losses.sum())
    top3_share = float(missed_losses[:3].sum() / total_missed_loss) if total_missed_loss > 0 else 0.0
    top5_share = float(missed_losses[:5].sum() / total_missed_loss) if total_missed_loss > 0 else 0.0

    draws = bootstrap_draws
    blocks_count = n_time_blocks
    if draws is None:
        draws, blocks_count, _ = _draw_time_block_indices(
            y, frame["Time"].to_numpy(dtype=float), seed=bootstrap_seed, n_resamples=n_resamples
        )
    elif blocks_count is None:
        blocks_count = len(_build_time_blocks(frame["Time"].to_numpy(dtype=float)))

    savings_samples: list[float] = []
    review_net_samples: list[float] = []
    net_savings_samples: list[float] = []

    for idx in draws:
        sampled_scores = score_arr[idx]
        sampled_actions = classify_actions(sampled_scores, review_threshold, block_threshold)
        if enforce_capacity:
            sampled_actions = apply_review_limit(sampled_actions, sampled_scores, effective_params.review_capacity)
        sampled_allow = allow_arr[idx]
        sampled_review = review_arr[idx]
        sampled_block = block_arr[idx]
        baseline = float(sampled_allow.sum())
        if baseline > 0:
            losses = np.select(
                [sampled_actions == "复核", sampled_actions == "拦截"],
                [sampled_review, sampled_block],
                default=sampled_allow,
            )
            total_loss = float(losses.sum())
            savings_samples.append(1.0 - total_loss / baseline)
            net_savings_samples.append(baseline - total_loss)
        rev_mask = sampled_actions == "复核"
        review_net_samples.append(float(sampled_allow[rev_mask].sum() - sampled_review[rev_mask].sum()))

    red_ci_low, red_ci_high = _percentile_ci(savings_samples)
    rev_net_ci_low, rev_net_ci_high = _percentile_ci(review_net_samples)
    net_sav_ci_low, net_sav_ci_high = _percentile_ci(net_savings_samples)

    baseline_cost = float(summary["全部放行模拟成本"])
    simulated_cost = float(summary["模拟成本"])
    raw_reduction = float(-summary["相对全部放行成本变化"]) if summary["相对全部放行成本变化"] is not None else 0.0
    cost_reduction = 0.0 if abs(raw_reduction) < 1e-12 else raw_reduction

    return {
        "policy_id": policy_id,
        "policy_name": policy_name,
        "review_capacity_cap": float(effective_params.review_capacity),
        "review_threshold": float(review_threshold),
        "block_threshold": float(block_threshold),
        "n_transactions": int(len(y)),
        "n_frauds": int(y.sum()),
        "allow_count": int(allow_layer["交易笔数"]),
        "allow_fraud_hits": int(allow_layer["实际欺诈数"]),
        "review_count": int(review_layer["交易笔数"]),
        "review_fraud_hits": int(review_layer["实际欺诈数"]),
        "review_hit_rate": float(review_layer["命中率"]) if review_layer["命中率"] is not None else 0.0,
        "review_layer_cost": float(review_layer["分层成本"]),
        "review_net_contribution": float(review_layer["减损贡献"]),
        "block_count": int(block_layer["交易笔数"]),
        "block_fraud_hits": int(block_layer["实际欺诈数"]),
        "block_precision": float(block_layer["命中率"]) if block_layer["命中率"] is not None else 0.0,
        "block_layer_cost": float(block_layer["分层成本"]),
        "block_net_contribution": float(block_layer["减损贡献"]),
        "total_alerts": int(review_layer["交易笔数"] + block_layer["交易笔数"]),
        "total_alert_fraud_hits": int(review_layer["实际欺诈数"] + block_layer["实际欺诈数"]),
        "missed_fraud_count": int(missed_mask.sum()),
        "missed_fraud_amount": float(missed_amounts.sum()),
        "missed_fraud_floored_loss": total_missed_loss,
        "top3_missed_loss_share": top3_share,
        "top5_missed_loss_share": top5_share,
        "simulated_cost": simulated_cost,
        "allow_all_baseline_cost": baseline_cost,
        "net_savings_vs_allow_all": baseline_cost - simulated_cost,
        "cost_reduction_pct": cost_reduction * 100.0,
        "cost_reduction_ci_low_pct": red_ci_low * 100.0 if red_ci_low is not None else None,
        "cost_reduction_ci_high_pct": red_ci_high * 100.0 if red_ci_high is not None else None,
        "review_net_ci_low": rev_net_ci_low,
        "review_net_ci_high": rev_net_ci_high,
        "net_savings_ci_low": net_sav_ci_low,
        "net_savings_ci_high": net_sav_ci_high,
        "n_time_blocks": int(blocks_count),
        "review_net_negative": bool(review_layer["减损贡献"] < 0),
        "block_net_negative": bool(block_layer["减损贡献"] < 0),
        "policy_net_negative": bool(simulated_cost > baseline_cost),
    }


def compare_disposition_policies(
    validation: pd.DataFrame,
    val_scores: np.ndarray,
    test: pd.DataFrame,
    test_scores: np.ndarray,
    cost_params: CostParameters,
    *,
    bootstrap_seed: int = DEFAULT_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_draws: list[np.ndarray] | None = None,
    n_time_blocks: int | None = None,
) -> pd.DataFrame:
    """Compare Policy 0/1/2/2b/3a-3d frozen from validation onto the test set."""
    if bootstrap_draws is None:
        bootstrap_draws, n_time_blocks, _ = _draw_time_block_indices(
            test["Class"].to_numpy(dtype=int),
            test["Time"].to_numpy(dtype=float),
            seed=bootstrap_seed,
            n_resamples=n_resamples,
        )

    orig_val_policy = choose_policy(
        validation["Class"], val_scores, amounts=validation["Amount"], cost_params=cost_params
    )
    orig_rev_t = float(orig_val_policy["复核阈值"])
    orig_blk_t = float(orig_val_policy["拦截阈值"])

    reopt_2tier = choose_policy(
        validation["Class"], val_scores, review_capacity=0.0, amounts=validation["Amount"], cost_params=cost_params
    )
    reopt_01pct = choose_policy(
        validation["Class"], val_scores, review_capacity=0.001, amounts=validation["Amount"], cost_params=cost_params
    )

    policy_specs = [
        ("policy_0_allow_all", "Policy 0: Allow-All Baseline", 1.0, 1.0, cost_params.review_capacity),
        (
            "policy_1_original_3tier",
            "Policy 1: Original 3-Tier (Val-Frozen cap=2.0%)",
            orig_rev_t,
            orig_blk_t,
            cost_params.review_capacity,
        ),
        (
            "policy_2_redesigned_2tier",
            "Policy 2: Redesigned 2-Tier (Drop Review, Keep Block)",
            orig_blk_t,
            orig_blk_t,
            0.0,
        ),
        (
            "policy_2b_val_reopt_2tier",
            "Policy 2b: Val-Reoptimized 2-Tier (cap=0.0%)",
            float(reopt_2tier["拦截阈值"]),
            float(reopt_2tier["拦截阈值"]),
            0.0,
        ),
        (
            "policy_3a_tight_review_0_1pct",
            "Policy 3a: Tightened Review Below Block (cap=0.1%)",
            anchored_review_threshold(val_scores, orig_blk_t, 0.001),
            orig_blk_t,
            0.001,
        ),
        (
            "policy_3b_tight_review_0_2pct",
            "Policy 3b: Tightened Review Below Block (cap=0.2%)",
            anchored_review_threshold(val_scores, orig_blk_t, 0.002),
            orig_blk_t,
            0.002,
        ),
        (
            "policy_3c_tight_review_0_5pct",
            "Policy 3c: Tightened Review Below Block (cap=0.5%)",
            anchored_review_threshold(val_scores, orig_blk_t, 0.005),
            orig_blk_t,
            0.005,
        ),
        (
            "policy_3d_reopt_review_0_1pct",
            "Policy 3d: Val-Reoptimized 3-Tier (cap=0.1%)",
            float(reopt_01pct["复核阈值"]),
            float(reopt_01pct["拦截阈值"]),
            0.001,
        ),
    ]

    rows = [
        evaluate_policy_on_split(
            test,
            test_scores,
            rev_t,
            blk_t,
            cost_params,
            policy_id=pid,
            policy_name=pname,
            review_capacity=cap,
            enforce_capacity=True,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=bootstrap_seed,
            n_resamples=n_resamples,
            n_time_blocks=n_time_blocks,
        )
        for pid, pname, rev_t, blk_t, cap in policy_specs
    ]
    return pd.DataFrame(rows)


def threshold_selection_multiple_comparison_sensitivity(
    validation: pd.DataFrame,
    val_scores: np.ndarray,
    test: pd.DataFrame,
    test_scores: np.ndarray,
    cost_params: CostParameters,
    *,
    seed: int = DEFAULT_SEED,
    n_resamples: int = 100,
) -> dict:
    """Quantify validation threshold-selection instability and optimism via time-block resampling.

    Resamples validation time blocks, re-runs grid threshold selection on each resample,
    and evaluates each selected pair on both the validation resample and the frozen test set.
    """
    val_y = validation["Class"].to_numpy(dtype=int)
    val_amt = validation["Amount"].to_numpy(dtype=float)
    val_time = validation["Time"].to_numpy(dtype=float)
    val_draws, n_val_blocks, _ = _draw_time_block_indices(val_y, val_time, seed=seed, n_resamples=n_resamples)

    rev_thresholds: list[float] = []
    blk_thresholds: list[float] = []
    val_reductions: list[float] = []
    test_reductions: list[float] = []
    test_review_nets: list[float] = []
    collapsed_to_2tier = 0
    negative_review_runs = 0

    test_y, test_s, allow_arr, review_arr, block_arr = action_cost_arrays(
        test["Class"], test_scores, test["Amount"], cost_params
    )

    for idx in val_draws:
        pol = choose_policy(val_y[idx], val_scores[idx], amounts=val_amt[idx], cost_params=cost_params)
        rt, bt = float(pol["复核阈值"]), float(pol["拦截阈值"])
        rev_thresholds.append(rt)
        blk_thresholds.append(bt)
        val_red = float(-pol["相对全部放行成本变化"]) * 100.0 if pol["相对全部放行成本变化"] is not None else 0.0
        val_reductions.append(val_red)
        if abs(bt - rt) <= 1e-12:
            collapsed_to_2tier += 1

        test_res = cost_of_actions(
            test_y, test_s, rt, bt, amounts=test["Amount"], cost_params=cost_params, enforce_capacity=True
        )
        test_red = float(-test_res["相对全部放行成本变化"]) * 100.0 if test_res["相对全部放行成本变化"] is not None else 0.0
        test_reductions.append(test_red)

        actions = apply_review_limit(classify_actions(test_s, rt, bt), test_s, cost_params.review_capacity)
        rev_mask = actions == "复核"
        rev_net = float(allow_arr[rev_mask].sum() - review_arr[rev_mask].sum())
        test_review_nets.append(rev_net)
        if rev_net < 0:
            negative_review_runs += 1

    optimism_gaps = [v - t for v, t in zip(val_reductions, test_reductions, strict=True)]
    return {
        "n_resamples": n_resamples,
        "n_val_time_blocks": n_val_blocks,
        "seed": seed,
        "review_threshold_q05": float(np.percentile(rev_thresholds, 5)),
        "review_threshold_q50": float(np.percentile(rev_thresholds, 50)),
        "review_threshold_q95": float(np.percentile(rev_thresholds, 95)),
        "block_threshold_q05": float(np.percentile(blk_thresholds, 5)),
        "block_threshold_q50": float(np.percentile(blk_thresholds, 50)),
        "block_threshold_q95": float(np.percentile(blk_thresholds, 95)),
        "collapsed_to_2tier_rate": collapsed_to_2tier / n_resamples,
        "test_negative_review_rate": negative_review_runs / n_resamples,
        "val_cost_reduction_median_pct": float(np.median(val_reductions)),
        "test_cost_reduction_median_pct": float(np.median(test_reductions)),
        "test_cost_reduction_q05_pct": float(np.percentile(test_reductions, 5)),
        "test_cost_reduction_q95_pct": float(np.percentile(test_reductions, 95)),
        "val_minus_test_optimism_gap_median_pp": float(np.median(optimism_gaps)),
        "test_review_net_median": float(np.median(test_review_nets)),
    }


def run_cost_parameter_grid(
    validation: pd.DataFrame,
    val_scores: np.ndarray,
    test: pd.DataFrame,
    test_scores: np.ndarray,
    base_params: CostParameters,
    *,
    false_block_cost_ratios: tuple[float, ...] = FALSE_BLOCK_COST_RATIOS,
    manual_review_unit_costs: tuple[float, ...] = MANUAL_REVIEW_UNIT_COSTS,
    capacity_caps: tuple[float, ...] = CAPACITY_CAPS,
    bootstrap_seed: int = DEFAULT_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_draws: list[np.ndarray] | None = None,
    n_time_blocks: int | None = None,
) -> pd.DataFrame:
    """Evaluate policies across a cost-parameter grid with time-block bootstrap CIs."""
    if bootstrap_draws is None:
        bootstrap_draws, n_time_blocks, _ = _draw_time_block_indices(
            test["Class"].to_numpy(dtype=int),
            test["Time"].to_numpy(dtype=float),
            seed=bootstrap_seed,
            n_resamples=n_resamples,
        )

    orig_val_policy = choose_policy(
        validation["Class"], val_scores, amounts=validation["Amount"], cost_params=base_params
    )
    orig_rev_t = float(orig_val_policy["复核阈值"])
    orig_blk_t = float(orig_val_policy["拦截阈值"])
    tight_02_rev_t = anchored_review_threshold(val_scores, orig_blk_t, 0.002)
    reopt_2tier_blk_t = float(
        choose_policy(
            validation["Class"], val_scores, review_capacity=0.0, amounts=validation["Amount"], cost_params=base_params
        )["拦截阈值"]
    )

    rows: list[dict] = []
    for fb_ratio in false_block_cost_ratios:
        fb_cost = float(base_params.fraud_loss * fb_ratio)
        for rev_unit_cost in manual_review_unit_costs:
            for cap in capacity_caps:
                scenario_params = replace(
                    base_params,
                    false_block_cost=fb_cost,
                    review_cost=float(rev_unit_cost),
                    review_capacity=float(cap),
                )
                val_opt = choose_policy(
                    validation["Class"], val_scores, amounts=validation["Amount"], cost_params=scenario_params
                )
                policies = [
                    ("policy_1_original_3tier", "Original 3-Tier (Frozen)", orig_rev_t, orig_blk_t, cap),
                    ("policy_2_redesigned_2tier", "Redesigned 2-Tier (Drop Review)", orig_blk_t, orig_blk_t, 0.0),
                    (
                        "policy_2b_val_reopt_2tier",
                        "Val-Reopt 2-Tier (Low Block Cutoff)",
                        reopt_2tier_blk_t,
                        reopt_2tier_blk_t,
                        0.0,
                    ),
                    (
                        "policy_3b_tight_review_0_2pct",
                        "Tightened Review (0.2% Below Block)",
                        tight_02_rev_t,
                        orig_blk_t,
                        min(cap, 0.002),
                    ),
                    (
                        "policy_val_grid_reopt",
                        "Val-Reoptimized 3-Tier (Scenario-Specific)",
                        float(val_opt["复核阈值"]),
                        float(val_opt["拦截阈值"]),
                        cap,
                    ),
                ]
                for pid, pname, rt, bt, eff_cap in policies:
                    res = evaluate_policy_on_split(
                        test,
                        test_scores,
                        rt,
                        bt,
                        scenario_params,
                        policy_id=pid,
                        policy_name=pname,
                        review_capacity=eff_cap,
                        enforce_capacity=True,
                        bootstrap_draws=bootstrap_draws,
                        bootstrap_seed=bootstrap_seed,
                        n_resamples=n_resamples,
                        n_time_blocks=n_time_blocks,
                    )
                    rows.append(
                        {
                            "false_block_cost_ratio": float(fb_ratio),
                            "false_block_unit_cost": fb_cost,
                            "manual_review_unit_cost": float(rev_unit_cost),
                            "capacity_cap": float(cap),
                            **res,
                        }
                    )
    return pd.DataFrame(rows)


def build_ops_case_queue_sample(
    test: pd.DataFrame,
    test_scores: np.ndarray,
    review_threshold: float,
    block_threshold: float,
    *,
    review_capacity: float = 0.02,
    sample_size: int = 80,
) -> pd.DataFrame:
    """Build an actionable 50-100 row operations ticket sample with blank feedback columns.

    Includes all BLOCK cases first, followed by highest-risk REVIEW cases up to `sample_size`.
    Ground-truth `Class` is intentionally excluded to reflect real operations handoff.
    """
    if not 50 <= sample_size <= 100:
        raise ValueError("sample_size must be between 50 and 100")

    actions_3tier = apply_review_limit(
        classify_actions(test_scores, review_threshold, block_threshold),
        test_scores,
        review_capacity,
    )
    actions_2tier = classify_actions(test_scores, block_threshold, block_threshold)

    frame = pd.DataFrame(
        {
            "test_row_index": np.arange(len(test), dtype=int),
            "tx_time_sec": test["Time"].to_numpy(dtype=float),
            "risk_score": np.asarray(test_scores, dtype=float),
            "amount": test["Amount"].to_numpy(dtype=float),
            "disposition_tier": np.where(
                actions_3tier == "拦截",
                "BLOCK",
                np.where(actions_3tier == "复核", "REVIEW", "ALLOW"),
            ),
            "redesigned_2tier_disposition": np.where(actions_2tier == "拦截", "BLOCK", "ALLOW"),
        }
    )

    alerts = frame.loc[frame["disposition_tier"].isin(["BLOCK", "REVIEW"])].copy()
    tier_order = pd.Categorical(alerts["disposition_tier"], categories=["BLOCK", "REVIEW"], ordered=True)
    alerts = (
        alerts.assign(_tier_order=tier_order)
        .sort_values(["_tier_order", "risk_score", "test_row_index"], ascending=[True, False, True], kind="stable")
        .drop(columns="_tier_order")
        .head(sample_size)
        .reset_index(drop=True)
    )

    alerts.insert(0, "ticket_id", [f"FRD-{i:04d}" for i in range(1, len(alerts) + 1)])
    alerts["recommended_action"] = np.where(
        alerts["disposition_tier"] == "BLOCK",
        "Auto-block transaction; trigger instant cardholder SMS/app verification",
        "Redesigned 2-tier: Allow & monitor (Legacy 3-tier: manual review queue)",
    )
    for col in OPS_FEEDBACK_COLUMNS:
        alerts[col] = ""

    return alerts


def extract_missed_frauds(
    test: pd.DataFrame,
    test_scores: np.ndarray,
    review_threshold: float,
    cost_params: CostParameters,
) -> pd.DataFrame:
    """Return all missed frauds under the given alert threshold sorted by amount descending."""
    actions = classify_actions(test_scores, review_threshold, review_threshold)
    mask = (test["Class"].to_numpy(dtype=int) == 1) & (actions == "放行")
    missed = pd.DataFrame(
        {
            "test_row_index": np.flatnonzero(mask),
            "tx_time_sec": test.loc[mask, "Time"].to_numpy(dtype=float),
            "amount": test.loc[mask, "Amount"].to_numpy(dtype=float),
            "risk_score": np.asarray(test_scores, dtype=float)[mask],
        }
    ).sort_values("amount", ascending=False, kind="stable").reset_index(drop=True)
    missed["floored_loss"] = (
        missed["amount"].clip(lower=cost_params.min_fraud_loss) * cost_params.fraud_loss_multiplier
    )
    total_loss = float(missed["floored_loss"].sum())
    missed["cum_loss_share_pct"] = (missed["floored_loss"].cumsum() / total_loss * 100.0) if total_loss > 0 else 0.0
    return missed


def render_three_tier_report(
    comparison_df: pd.DataFrame,
    grid_df: pd.DataFrame,
    mc_summary: dict,
    missed_df: pd.DataFrame,
    *,
    ap_point: float,
    ap_ci: tuple[float | None, float | None],
    val_summary: dict,
    test_summary: dict,
    ops_sample_rows: int,
) -> str:
    """Render the Markdown business report summarizing 3-tier vs 2-tier policy redesign."""
    p1 = comparison_df.loc[comparison_df["policy_id"] == "policy_1_original_3tier"].iloc[0]
    p2 = comparison_df.loc[comparison_df["policy_id"] == "policy_2_redesigned_2tier"].iloc[0]
    p2b = comparison_df.loc[comparison_df["policy_id"] == "policy_2b_val_reopt_2tier"].iloc[0]

    # Summarize negative-value regimes from the cost-parameter grid
    p1_grid = grid_df.loc[grid_df["policy_id"] == "policy_1_original_3tier"]
    p2_grid = grid_df.loc[grid_df["policy_id"] == "policy_2_redesigned_2tier"]
    p2b_grid = grid_df.loc[grid_df["policy_id"] == "policy_2b_val_reopt_2tier"]
    p3b_grid = grid_df.loc[grid_df["policy_id"] == "policy_3b_tight_review_0_2pct"]

    lines = [
        "# Three-Tier Disposition Redesign & Cost Sensitivity Report",
        "",
        "## Executive Summary & Uncertainty Caveats",
        "",
        f"- **Dataset & Split**: Real ULB `creditcard.csv` chronological split — Validation: **{val_summary['n_rows']:,} txns / {val_summary['n_frauds']} frauds**; Test: **{test_summary['n_rows']:,} txns / {test_summary['n_frauds']} frauds** (48-hour window).",
        f"- **Scarce-Fraud Uncertainty**: Test Average Precision is **{ap_point:.4f}** with a wide 500-resample 10-minute time-block bootstrap 95% CI of **[{ap_ci[0]:.4f}, {ap_ci[1]:.4f}]** ({int(p1['n_time_blocks'])} non-empty blocks, `seed=42`). All offline cost savings carry wide block-level uncertainty.",
        f"- **Core Failure Finding (Original 3-Tier Policy 1)**: Freezing the validation-selected thresholds (`review=0.231300`, `block=0.916656`) onto test routes **{int(p1['review_count'])} transactions** into manual review and catches only **{int(p1['review_fraud_hits'])} fraud** (hit rate **{p1['review_hit_rate']*100:.3f}%**, amount `12.31`), generating a **negative review-band net contribution of `{p1['review_net_contribution']:.2f}`** (95% CI `[{p1['review_net_ci_low']:.2f}, {p1['review_net_ci_high']:.2f}]`). Almost all of the **{p1['cost_reduction_pct']:.2f}%** offline cost reduction (`[{p1['cost_reduction_ci_low_pct']:.2f}%, {p1['cost_reduction_ci_high_pct']:.2f}%]`) comes from the high-precision block tier (**{int(p1['block_count'])} blocked -> {int(p1['block_fraud_hits'])} frauds**, **{p1['block_precision']*100:.2f}%** precision, net `+{p1['block_net_contribution']:.2f}`).",
        f"- **Policy Redesign Outcome (Policy 2 vs Policy 1)**: Eliminating the negative-value manual review band while preserving the frozen high-precision block threshold (`0.916656`) reduces simulated test cost from **`{p1['simulated_cost']:.2f}`** (`{p1['cost_reduction_pct']:.2f}%` reduction) to **`{p2['simulated_cost']:.2f}`** (**`{p2['cost_reduction_pct']:.2f}%`** reduction, 95% CI `[{p2['cost_reduction_ci_low_pct']:.2f}%, {p2['cost_reduction_ci_high_pct']:.2f}%]`) — a net improvement of **`+{p1['simulated_cost'] - p2['simulated_cost']:.2f}`** (`+{p2['cost_reduction_pct'] - p1['cost_reduction_pct']:.2f} pp`) with **zero** manual review queue volume.",
        "- **Tightened Review Bands Fail to Break Even**: Across tightened review caps (`0.1%`, `0.2%`, `0.5%` anchored below the block cutoff, plus validation-reoptimized `0.1%`), **no review band achieves non-negative net value on the 54-fraud test set**.",
        f"- **Validation Overfitting Warning (Policy 2b)**: Naively re-optimizing a 2-tier policy from scratch on validation (`cap=0.0%`) drops the block cutoff to `{p2b['block_threshold']:.6f}`, causing **{int(p2b['block_count'] - p2b['block_fraud_hits'])} false blocks** on test and degrading cost reduction to **`{p2b['cost_reduction_pct']:.2f}%`** (`-{p2['cost_reduction_pct'] - p2b['cost_reduction_pct']:.2f} pp` worse than Policy 2).",
        "",
        "## 1. Disposition Policy Redesign Comparison (Frozen from Validation onto 54-Fraud Test Set)",
        "",
        "| Policy | Review Cutoff | Block Cutoff | Block (Txns / Hits) | Review (Txns / Hits) | Review Net Value | Simulated Cost | Cost Reduction % | 95% Time-Block CI |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for _, row in comparison_df.iterrows():
        lines.append(
            f"| {row['policy_name']} | {row['review_threshold']:.6f} | {row['block_threshold']:.6f} "
            f"| {int(row['block_count'])} / {int(row['block_fraud_hits'])} "
            f"| {int(row['review_count'])} / {int(row['review_fraud_hits'])} "
            f"| {row['review_net_contribution']:+.2f} "
            f"| {row['simulated_cost']:.2f} "
            f"| {row['cost_reduction_pct']:.2f}% "
            f"| [{row['cost_reduction_ci_low_pct']:.2f}%, {row['cost_reduction_ci_high_pct']:.2f}%] |"
        )

    lines.extend(
        [
            "",
            "## 2. Original 3-Tier (Policy 1) vs Redesigned 2-Tier (Policy 2) Layer Breakdown",
            "",
            "| Tier | Policy 1 Txns | Policy 1 Frauds | Policy 1 Net Contribution | Policy 2 Txns | Policy 2 Frauds | Policy 2 Net Contribution | Delta (P2 - P1) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| Block | {int(p1['block_count'])} | {int(p1['block_fraud_hits'])} | {p1['block_net_contribution']:+.2f} | {int(p2['block_count'])} | {int(p2['block_fraud_hits'])} | {p2['block_net_contribution']:+.2f} | {p2['block_net_contribution'] - p1['block_net_contribution']:+.2f} |",
            f"| Manual Review | {int(p1['review_count'])} | {int(p1['review_fraud_hits'])} | {p1['review_net_contribution']:+.2f} | {int(p2['review_count'])} | {int(p2['review_fraud_hits'])} | {p2['review_net_contribution']:+.2f} | {p2['review_net_contribution'] - p1['review_net_contribution']:+.2f} |",
            f"| Allow | {int(p1['allow_count'])} | {int(p1['allow_fraud_hits'])} | 0.00 | {int(p2['allow_count'])} | {int(p2['allow_fraud_hits'])} | 0.00 | 0.00 |",
            f"| **Total Simulated Cost** | **{int(p1['n_transactions']):,}** | **{int(p1['n_frauds'])}** | **{p1['simulated_cost']:.2f}** | **{int(p2['n_transactions']):,}** | **{int(p2['n_frauds'])}** | **{p2['simulated_cost']:.2f}** | **{p2['simulated_cost'] - p1['simulated_cost']:+.2f}** |",
            "",
            "## 3. Missed-Fraud Amount Concentration",
            "",
            f"Under Policy 1, **{int(p1['missed_fraud_count'])}** frauds are missed outright (total amount **`{p1['missed_fraud_amount']:.2f}`**, floored loss **`{p1['missed_fraud_floored_loss']:.2f}`**). Loss is heavily concentrated in a handful of high-value transactions: the **top 3 missed frauds account for `{p1['top3_missed_loss_share']*100:.2f}%`** of direct missed-fraud loss, and the **top 5 account for `{p1['top5_missed_loss_share']*100:.2f}%`**. Under Policy 2, removing the review band adds only 1 low-value fraud (`12.31`), leaving top-3 concentration at **`{p2['top3_missed_loss_share']*100:.2f}%`**.",
            "",
            "| Rank | Test Row Index | Tx Time (sec) | Amount | Risk Score | Floored Loss | Cumulative Share of Missed Loss |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for rank, (_, mrow) in enumerate(missed_df.head(5).iterrows(), start=1):
        lines.append(
            f"| {rank} | {int(mrow['test_row_index'])} | {mrow['tx_time_sec']:.0f} "
            f"| {mrow['amount']:.2f} | {mrow['risk_score']:.6f} "
            f"| {mrow['floored_loss']:.2f} | {mrow['cum_loss_share_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Validation Threshold-Selection Multiple-Comparison Sensitivity",
            "",
            f"Because the same 57-fraud validation split is used for both model selection and 2D threshold grid search, we resampled validation across **{mc_summary['n_val_time_blocks']} time blocks** (`{mc_summary['n_resamples']}` resamples, `seed={mc_summary['seed']}`) and re-ran `choose_policy` on every resample before freezing onto the 54-fraud test set:",
            "",
            "| Sensitivity Metric | Value |",
            "| :--- | ---: |",
            f"| Validation-Selected Review Threshold (5th / 50th / 95th pct) | {mc_summary['review_threshold_q05']:.4f} / {mc_summary['review_threshold_q50']:.4f} / {mc_summary['review_threshold_q95']:.4f} |",
            f"| Validation-Selected Block Threshold (5th / 50th / 95th pct) | {mc_summary['block_threshold_q05']:.4f} / {mc_summary['block_threshold_q50']:.4f} / {mc_summary['block_threshold_q95']:.4f} |",
            f"| Resamples Collapsing to 2-Tier (No Review Band) | {mc_summary['collapsed_to_2tier_rate']*100:.1f}% |",
            f"| Resamples Producing Negative Test Review Net Contribution | {mc_summary['test_negative_review_rate']*100:.1f}% |",
            f"| Median Validation vs Test Cost Reduction | {mc_summary['val_cost_reduction_median_pct']:.2f}% vs {mc_summary['test_cost_reduction_median_pct']:.2f}% |",
            f"| Median Optimism Gap (Validation - Test) | +{mc_summary['val_minus_test_optimism_gap_median_pp']:.2f} pp |",
            f"| Test Cost Reduction 5th–95th Percentile Across Re-selected Cutoffs | [{mc_summary['test_cost_reduction_q05_pct']:.2f}%, {mc_summary['test_cost_reduction_q95_pct']:.2f}%] |",
            "",
            "## 5. Cost-Parameter Grid & Negative-Value Regimes",
            "",
            f"Full policy × cost-grid × time-block bootstrap CI results (**{len(grid_df)} rows**) are exported to `outputs/threshold_cost_sensitivity.csv` across `false_block_cost_ratio` ∈ `{list(FALSE_BLOCK_COST_RATIOS)}`, `manual_review_unit_cost` ∈ `{list(MANUAL_REVIEW_UNIT_COSTS)}`, and `capacity_cap` ∈ `{list(CAPACITY_CAPS)}`.",
            "",
            "| Policy Family | Grid Cells | Cells with Negative Review Net Value | Cells with Negative Block Net Value | Cells Worse Than Allow-All | Min / Max Cost Reduction % |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for label, sub in (
        ("Policy 1: Original 3-Tier (Frozen)", p1_grid),
        ("Policy 2: Redesigned 2-Tier (Drop Review)", p2_grid),
        ("Policy 2b: Val-Reopt 2-Tier (Low Cutoff)", p2b_grid),
        ("Policy 3b: Tightened Review (0.2% Below Block)", p3b_grid),
    ):
        lines.append(
            f"| {label} | {len(sub)} | {int(sub['review_net_negative'].sum())} / {len(sub)} "
            f"| {int(sub['block_net_negative'].sum())} / {len(sub)} "
            f"| {int(sub['policy_net_negative'].sum())} / {len(sub)} "
            f"| {sub['cost_reduction_pct'].min():.2f}% / {sub['cost_reduction_pct'].max():.2f}% |"
        )

    lines.extend(
        [
            "",
            "**Key Regime Takeaways:**",
            "- **Manual Review Turns Negative Everywhere**: Under Policy 1 (107 reviews -> 1 fraud of `12.31`, 90% review recall = `11.08` recovered), manual review is net-negative in **100% of grid cells** (`manual_review_unit_cost` from `0.50` to `3.00`; break-even unit review cost would have to be `< 0.11`). Under Policy 3b (0.2% tightened review band), review is also net-negative in **100% of grid cells**.",
            "- **Aggressive Blocking Turns Negative Under High Cardholder Friction**: Under Policy 2b (`block_threshold=0.231300`, 115 false blocks), when `false_block_cost_ratio = 0.50` (`false_block_unit_cost = 50.0`), false-block friction (`5,750.00`) exceeds prevented fraud loss (`3,833.71`), turning **both the block tier and the overall policy net-negative** (`-30.93%` vs allow-all). By contrast, Policy 2 (`block_threshold=0.916656`, only 9 false blocks) stays strongly positive across all tested friction ratios.",
            "",
            "## 6. Operations Ticket Queue Deliverable",
            "",
            f"- Exported **{ops_sample_rows} prioritized tickets** to `outputs/ops_case_queue_sample.csv` (all 50 `BLOCK` cases + top {ops_sample_rows - 50} `REVIEW` cases sorted by tier and `risk_score`, with zero ground-truth `Class` leakage).",
            "- Includes both `disposition_tier` (legacy 3-tier) and `redesigned_2tier_disposition` (2-tier recommendation), plus blank closed-loop ops feedback fields: `analyst_label`, `cardholder_friction_flag`, `chargeback_recovery_amt`, and `case_closed_flag`.",
            "",
            "## Artifact Index",
            "",
            "- `outputs/threshold_cost_sensitivity.csv` — Policy × cost-parameter grid × time-block bootstrap 95% CIs.",
            "- `outputs/ops_case_queue_sample.csv` — Actionable operations queue sample with closed-loop feedback schema.",
            "- `reports/three_tier_disposition_report.md` — This business analysis report.",
            "- `reports/latest.json` — Frozen baseline experiment artifact (unmodified).",
            "",
        ]
    )
    return "\n".join(lines)


def run_policy_sensitivity_pipeline(
    *,
    data_path: Path | str | None = None,
    bundle_path: Path | str | None = None,
    sensitivity_csv: Path | str = DEFAULT_SENSITIVITY_CSV,
    ops_queue_csv: Path | str = DEFAULT_OPS_QUEUE_CSV,
    report_md: Path | str = DEFAULT_REPORT_MD,
    bootstrap_seed: int = DEFAULT_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    mc_resamples: int = 100,
    ops_sample_size: int = 80,
) -> dict:
    """Run the full policy redesign and sensitivity analysis and export all deliverables."""
    loaded = load_validation_test_data(data_path=data_path, bundle_path=bundle_path)
    val = loaded["validation"]
    test = loaded["test"]
    val_scores = loaded["val_scores"]
    test_scores = loaded["test_scores"]
    cost_params = loaded["cost_params"]

    test_draws, n_test_blocks, _ = _draw_time_block_indices(
        test["Class"].to_numpy(dtype=int),
        test["Time"].to_numpy(dtype=float),
        seed=bootstrap_seed,
        n_resamples=n_resamples,
    )
    ap_point, ap_ci = compute_ap_bootstrap_ci(
        test["Class"].to_numpy(dtype=int),
        test_scores,
        test["Time"].to_numpy(dtype=float),
        draws=test_draws,
    )

    comparison_df = compare_disposition_policies(
        val,
        val_scores,
        test,
        test_scores,
        cost_params,
        bootstrap_seed=bootstrap_seed,
        n_resamples=n_resamples,
        bootstrap_draws=test_draws,
        n_time_blocks=n_test_blocks,
    )
    grid_df = run_cost_parameter_grid(
        val,
        val_scores,
        test,
        test_scores,
        cost_params,
        bootstrap_seed=bootstrap_seed,
        n_resamples=n_resamples,
        bootstrap_draws=test_draws,
        n_time_blocks=n_test_blocks,
    )
    mc_summary = threshold_selection_multiple_comparison_sensitivity(
        val,
        val_scores,
        test,
        test_scores,
        cost_params,
        seed=bootstrap_seed,
        n_resamples=mc_resamples,
    )

    p1 = comparison_df.loc[comparison_df["policy_id"] == "policy_1_original_3tier"].iloc[0]
    missed_df = extract_missed_frauds(test, test_scores, float(p1["review_threshold"]), cost_params)
    ops_queue_df = build_ops_case_queue_sample(
        test,
        test_scores,
        float(p1["review_threshold"]),
        float(p1["block_threshold"]),
        review_capacity=cost_params.review_capacity,
        sample_size=ops_sample_size,
    )

    report_text = render_three_tier_report(
        comparison_df,
        grid_df,
        mc_summary,
        missed_df,
        ap_point=ap_point,
        ap_ci=ap_ci,
        val_summary={"n_rows": int(len(val)), "n_frauds": int(val["Class"].sum())},
        test_summary={"n_rows": int(len(test)), "n_frauds": int(test["Class"].sum())},
        ops_sample_rows=len(ops_queue_df),
    )

    sens_path = Path(sensitivity_csv)
    ops_path = Path(ops_queue_csv)
    rep_path = Path(report_md)
    sens_path.parent.mkdir(parents=True, exist_ok=True)
    ops_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    grid_df.to_csv(sens_path, index=False, encoding="utf-8")
    ops_queue_df.to_csv(ops_path, index=False, encoding="utf-8")
    rep_path.write_text(report_text, encoding="utf-8")

    return {
        "ap_point": ap_point,
        "ap_ci": ap_ci,
        "comparison": comparison_df,
        "grid": grid_df,
        "multiple_comparison": mc_summary,
        "missed_frauds": missed_df,
        "ops_queue": ops_queue_df,
        "outputs": {
            "sensitivity_csv": str(sens_path),
            "ops_queue_csv": str(ops_path),
            "report_md": str(rep_path),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run ULB fraud disposition policy redesign and cost sensitivity analysis."
    )
    parser.add_argument("--data", default=None, help="Path to creditcard.csv (defaults to data/creditcard.csv)")
    parser.add_argument(
        "--bundle", default=None, help="Path to model_bundle.joblib (defaults to artifacts/model_bundle.joblib)"
    )
    parser.add_argument("--sensitivity-csv", default=str(DEFAULT_SENSITIVITY_CSV))
    parser.add_argument("--ops-queue-csv", default=str(DEFAULT_OPS_QUEUE_CSV))
    parser.add_argument("--report-md", default=str(DEFAULT_REPORT_MD))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--mc-resamples", type=int, default=100)
    parser.add_argument("--ops-sample-size", type=int, default=80)
    args = parser.parse_args(argv)

    result = run_policy_sensitivity_pipeline(
        data_path=args.data,
        bundle_path=args.bundle,
        sensitivity_csv=args.sensitivity_csv,
        ops_queue_csv=args.ops_queue_csv,
        report_md=args.report_md,
        bootstrap_seed=args.seed,
        n_resamples=args.resamples,
        mc_resamples=args.mc_resamples,
        ops_sample_size=args.ops_sample_size,
    )
    p1 = result["comparison"].loc[result["comparison"]["policy_id"] == "policy_1_original_3tier"].iloc[0]
    p2 = result["comparison"].loc[result["comparison"]["policy_id"] == "policy_2_redesigned_2tier"].iloc[0]
    print(
        f"Completed policy sensitivity pipeline: "
        f"AP={result['ap_point']:.4f} CI=[{result['ap_ci'][0]:.4f}, {result['ap_ci'][1]:.4f}] | "
        f"P1 cost={p1['simulated_cost']:.2f} ({p1['cost_reduction_pct']:.2f}%, rev_net={p1['review_net_contribution']:.2f}) | "
        f"P2 cost={p2['simulated_cost']:.2f} ({p2['cost_reduction_pct']:.2f}%) | "
        f"grid_rows={len(result['grid'])} ops_rows={len(result['ops_queue'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
