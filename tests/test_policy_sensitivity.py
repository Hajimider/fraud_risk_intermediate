"""Tests for disposition policy redesign, cost sensitivity, and business deliverables."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_model import ROOT, CostParameters, make_demo_data, time_split
from src.policy_sensitivity import (
    DEFAULT_BUNDLE_PATH,
    DEFAULT_DATA_PATH,
    DEFAULT_OPS_QUEUE_CSV,
    DEFAULT_REPORT_MD,
    DEFAULT_SENSITIVITY_CSV,
    OPS_FEEDBACK_COLUMNS,
    anchored_review_threshold,
    build_ops_case_queue_sample,
    compare_disposition_policies,
    evaluate_policy_on_split,
    load_validation_test_data,
    run_cost_parameter_grid,
    threshold_selection_multiple_comparison_sensitivity,
)

ABSOLUTE_PATH_PATTERN = re.compile(r"(?:[A-Za-z]:[\\/]|/(?:Users|home)/)")


def _make_synthetic_val_test(seed: int = 42):
    frame = make_demo_data(rows=2400, seed=seed)
    _, val, test = time_split(frame)
    val = val.reset_index(drop=True)
    test = test.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    # Construct correlated synthetic probabilities in [0, 1]
    val_scores = np.clip(0.05 + 0.85 * val["Class"].to_numpy() + rng.normal(0, 0.12, len(val)), 0.0, 1.0)
    test_scores = np.clip(0.05 + 0.85 * test["Class"].to_numpy() + rng.normal(0, 0.12, len(test)), 0.0, 1.0)
    return val, val_scores, test, test_scores


def test_synthetic_policy_comparison_and_reproducibility():
    val, val_scores, test, test_scores = _make_synthetic_val_test(seed=17)
    params = CostParameters()

    df_a = compare_disposition_policies(val, val_scores, test, test_scores, params, bootstrap_seed=42, n_resamples=40)
    df_b = compare_disposition_policies(val, val_scores, test, test_scores, params, bootstrap_seed=42, n_resamples=40)

    pd.testing.assert_frame_equal(df_a, df_b)
    expected_ids = {
        "policy_0_allow_all",
        "policy_1_original_3tier",
        "policy_2_redesigned_2tier",
        "policy_2b_val_reopt_2tier",
        "policy_3a_tight_review_0_1pct",
        "policy_3b_tight_review_0_2pct",
        "policy_3c_tight_review_0_5pct",
        "policy_3d_reopt_review_0_1pct",
    }
    assert set(df_a["policy_id"]) == expected_ids
    p0 = df_a.loc[df_a["policy_id"] == "policy_0_allow_all"].iloc[0]
    assert p0["block_count"] == 0
    assert p0["review_count"] == 0
    assert p0["cost_reduction_pct"] == pytest.approx(0.0)


def test_synthetic_cost_grid_and_multiple_comparison():
    val, val_scores, test, test_scores = _make_synthetic_val_test(seed=21)
    params = CostParameters()

    grid = run_cost_parameter_grid(
        val,
        val_scores,
        test,
        test_scores,
        params,
        false_block_cost_ratios=(0.06, 0.50),
        manual_review_unit_costs=(1.5,),
        capacity_caps=(0.005, 0.02),
        bootstrap_seed=42,
        n_resamples=30,
    )
    assert len(grid) == 2 * 1 * 2 * 5
    required_cols = {
        "false_block_cost_ratio",
        "manual_review_unit_cost",
        "capacity_cap",
        "policy_id",
        "review_net_contribution",
        "cost_reduction_pct",
        "cost_reduction_ci_low_pct",
        "cost_reduction_ci_high_pct",
        "review_net_negative",
        "block_net_negative",
        "policy_net_negative",
    }
    assert required_cols <= set(grid.columns)

    mc = threshold_selection_multiple_comparison_sensitivity(
        val, val_scores, test, test_scores, params, seed=42, n_resamples=15
    )
    assert mc["n_resamples"] == 15
    assert 0.0 <= mc["collapsed_to_2tier_rate"] <= 1.0
    assert 0.0 <= mc["test_negative_review_rate"] <= 1.0


def test_anchored_review_threshold_and_ops_queue_schema():
    val, val_scores, test, test_scores = _make_synthetic_val_test(seed=33)
    blk_t = 0.85
    rev_t = anchored_review_threshold(val_scores, blk_t, 0.02)
    assert 0.0 <= rev_t <= blk_t

    queue = build_ops_case_queue_sample(test, test_scores, 0.15, 0.85, review_capacity=0.5, sample_size=60)
    assert 1 <= len(queue) <= 60
    assert "Class" not in queue.columns
    assert "欺诈标签" not in queue.columns
    for col in OPS_FEEDBACK_COLUMNS:
        assert col in queue.columns
        assert (queue[col] == "").all()

    with pytest.raises(ValueError, match="between 50 and 100"):
        build_ops_case_queue_sample(test, test_scores, 0.15, 0.85, sample_size=20)


def test_deliverables_schema_verified_numbers_and_no_path_leaks():
    assert DEFAULT_SENSITIVITY_CSV.is_file(), f"Missing {DEFAULT_SENSITIVITY_CSV}"
    assert DEFAULT_OPS_QUEUE_CSV.is_file(), f"Missing {DEFAULT_OPS_QUEUE_CSV}"
    assert DEFAULT_REPORT_MD.is_file(), f"Missing {DEFAULT_REPORT_MD}"

    sens = pd.read_csv(DEFAULT_SENSITIVITY_CSV, encoding="utf-8")
    assert len(sens) == 4 * 3 * 3 * 5
    assert (sens["n_frauds"] == 54).all()
    assert (sens["n_transactions"] == 43838).all()

    # Baseline Policy 1 row must exactly preserve verified numbers
    base_p1 = sens.loc[
        (sens["policy_id"] == "policy_1_original_3tier")
        & (sens["false_block_cost_ratio"] == 0.06)
        & (sens["manual_review_unit_cost"] == 1.5)
        & (sens["capacity_cap"] == 0.02)
    ].iloc[0]
    assert int(base_p1["review_count"]) == 107
    assert int(base_p1["review_fraud_hits"]) == 1
    assert float(base_p1["review_net_contribution"]) == pytest.approx(-155.781, abs=1e-6)
    assert bool(base_p1["review_net_negative"]) is True
    assert float(base_p1["simulated_cost"]) == pytest.approx(2583.181, abs=1e-6)
    assert float(base_p1["cost_reduction_pct"]) == pytest.approx(58.30081681410214, abs=1e-4)
    assert float(base_p1["cost_reduction_ci_low_pct"]) == pytest.approx(41.35481379065101, abs=1e-4)
    assert float(base_p1["cost_reduction_ci_high_pct"]) == pytest.approx(79.69079035421675, abs=1e-4)

    # Redesigned 2-tier Policy 2 eliminates the negative review band and beats Policy 1
    base_p2 = sens.loc[
        (sens["policy_id"] == "policy_2_redesigned_2tier")
        & (sens["false_block_cost_ratio"] == 0.06)
        & (sens["manual_review_unit_cost"] == 1.5)
        & (sens["capacity_cap"] == 0.02)
    ].iloc[0]
    assert int(base_p2["review_count"]) == 0
    assert float(base_p2["review_net_contribution"]) == pytest.approx(0.0, abs=1e-9)
    assert float(base_p2["simulated_cost"]) == pytest.approx(2427.40, abs=1e-6)
    assert float(base_p2["cost_reduction_pct"]) > float(base_p1["cost_reduction_pct"])

    # Ops queue deliverable schema & blank feedback fields
    ops = pd.read_csv(DEFAULT_OPS_QUEUE_CSV, encoding="utf-8", keep_default_na=False)
    assert 50 <= len(ops) <= 100
    assert {
        "ticket_id",
        "test_row_index",
        "tx_time_sec",
        "risk_score",
        "amount",
        "disposition_tier",
        "redesigned_2tier_disposition",
        "recommended_action",
        *OPS_FEEDBACK_COLUMNS,
    } <= set(ops.columns)
    assert "Class" not in ops.columns
    assert "欺诈标签" not in ops.columns
    assert (ops["disposition_tier"] == "BLOCK").sum() == 50
    for col in OPS_FEEDBACK_COLUMNS:
        assert (ops[col] == "").all()

    # Report content checks
    report_text = DEFAULT_REPORT_MD.read_text(encoding="utf-8")
    assert "54 frauds" in report_text
    assert "0.6304" in report_text and "0.8831" in report_text
    assert "-155.78" in report_text
    assert "58.30%" in report_text
    assert "60.82%" in report_text

    # Zero local absolute path leaks across all three deliverables
    for path in (DEFAULT_SENSITIVITY_CSV, DEFAULT_OPS_QUEUE_CSV, DEFAULT_REPORT_MD):
        text = Path(path).read_text(encoding="utf-8")
        assert ABSOLUTE_PATH_PATTERN.search(text) is None, f"Absolute path leak detected in {path}"


@pytest.mark.skipif(
    not (DEFAULT_DATA_PATH.is_file() and DEFAULT_BUNDLE_PATH.is_file()),
    reason="Local ULB creditcard.csv and model_bundle.joblib are required for end-to-end verification",
)
def test_real_ulb_reproducibility_matches_verified_baseline():
    loaded = load_validation_test_data()
    assert len(loaded["test"]) == 43838
    assert int(loaded["test"]["Class"].sum()) == 54
    assert len(loaded["validation"]) == 47995
    assert int(loaded["validation"]["Class"].sum()) == 57

    bundle = loaded["bundle"]
    p1 = evaluate_policy_on_split(
        loaded["test"],
        loaded["test_scores"],
        bundle["review_threshold"],
        bundle["block_threshold"],
        loaded["cost_params"],
        policy_id="policy_1_original_3tier",
        policy_name="Policy 1",
    )
    assert p1["review_count"] == 107
    assert p1["review_fraud_hits"] == 1
    assert p1["review_net_contribution"] == pytest.approx(-155.781, abs=1e-6)
    assert p1["cost_reduction_pct"] == pytest.approx(58.30081681410214, abs=1e-4)
    assert Path(ROOT / "reports" / "latest.json").is_file()
