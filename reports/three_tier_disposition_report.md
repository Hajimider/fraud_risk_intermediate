# Three-Tier Disposition Redesign & Cost Sensitivity Report

## Executive Summary & Uncertainty Caveats

- **Dataset & Split**: Real ULB `creditcard.csv` chronological split — Validation: **47,995 txns / 57 frauds**; Test: **43,838 txns / 54 frauds** (48-hour window).
- **Scarce-Fraud Uncertainty**: Test Average Precision is **0.7684** with a wide 500-resample 10-minute time-block bootstrap 95% CI of **[0.6304, 0.8831]** (37 non-empty blocks, `seed=42`). All offline cost savings carry wide block-level uncertainty.
- **Core Failure Finding (Original 3-Tier Policy 1)**: Freezing the validation-selected thresholds (`review=0.231300`, `block=0.916656`) onto test routes **107 transactions** into manual review and catches only **1 fraud** (hit rate **0.935%**, amount `12.31`), generating a **negative review-band net contribution of `-155.78`** (95% CI `[-186.23, -127.47]`). Almost all of the **58.30%** offline cost reduction (`[41.35%, 79.69%]`) comes from the high-precision block tier (**50 blocked -> 41 frauds**, **82.00%** precision, net `+3767.40`).
- **Policy Redesign Outcome (Policy 2 vs Policy 1)**: Eliminating the negative-value manual review band while preserving the frozen high-precision block threshold (`0.916656`) reduces simulated test cost from **`2583.18`** (`58.30%` reduction) to **`2427.40`** (**`60.82%`** reduction, 95% CI `[44.79%, 84.34%]`) — a net improvement of **`+155.78`** (`+2.51 pp`) with **zero** manual review queue volume.
- **Tightened Review Bands Fail to Break Even**: Across tightened review caps (`0.1%`, `0.2%`, `0.5%` anchored below the block cutoff, plus validation-reoptimized `0.1%`), **no review band achieves non-negative net value on the 54-fraud test set**.
- **Validation Overfitting Warning (Policy 2b)**: Naively re-optimizing a 2-tier policy from scratch on validation (`cap=0.0%`) drops the block cutoff to `0.231300`, causing **115 false blocks** on test and degrading cost reduction to **`50.75%`** (`-10.07 pp` worse than Policy 2).

## 1. Disposition Policy Redesign Comparison (Frozen from Validation onto 54-Fraud Test Set)

| Policy | Review Cutoff | Block Cutoff | Block (Txns / Hits) | Review (Txns / Hits) | Review Net Value | Simulated Cost | Cost Reduction % | 95% Time-Block CI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Policy 0: Allow-All Baseline | 1.000000 | 1.000000 | 0 / 0 | 0 / 0 | +0.00 | 6194.80 | 0.00% | [0.00%, 0.00%] |
| Policy 1: Original 3-Tier (Val-Frozen cap=2.0%) | 0.231300 | 0.916656 | 50 / 41 | 107 / 1 | -155.78 | 2583.18 | 58.30% | [41.35%, 79.69%] |
| Policy 2: Redesigned 2-Tier (Drop Review, Keep Block) | 0.916656 | 0.916656 | 50 / 41 | 0 / 0 | +0.00 | 2427.40 | 60.82% | [44.79%, 84.34%] |
| Policy 2b: Val-Reoptimized 2-Tier (cap=0.0%) | 0.231300 | 0.231300 | 157 / 42 | 0 / 0 | +0.00 | 3051.09 | 50.75% | [26.87%, 64.30%] |
| Policy 3a: Tightened Review Below Block (cap=0.1%) | 0.501879 | 0.916656 | 50 / 41 | 27 / 0 | -42.12 | 2469.52 | 60.14% | [43.71%, 83.18%] |
| Policy 3b: Tightened Review Below Block (cap=0.2%) | 0.302307 | 0.916656 | 50 / 41 | 78 / 1 | -110.54 | 2537.94 | 59.03% | [42.37%, 80.94%] |
| Policy 3c: Tightened Review Below Block (cap=0.5%) | 0.131349 | 0.916656 | 50 / 41 | 185 / 2 | -271.05 | 2698.45 | 56.44% | [38.76%, 75.65%] |
| Policy 3d: Val-Reoptimized 3-Tier (cap=0.1%) | 0.231300 | 0.332446 | 112 / 41 | 43 / 1 | -55.94 | 2855.34 | 53.91% | [33.86%, 69.60%] |

## 2. Original 3-Tier (Policy 1) vs Redesigned 2-Tier (Policy 2) Layer Breakdown

| Tier | Policy 1 Txns | Policy 1 Frauds | Policy 1 Net Contribution | Policy 2 Txns | Policy 2 Frauds | Policy 2 Net Contribution | Delta (P2 - P1) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block | 50 | 41 | +3767.40 | 50 | 41 | +3767.40 | +0.00 |
| Manual Review | 107 | 1 | -155.78 | 0 | 0 | +0.00 | +155.78 |
| Allow | 43681 | 12 | 0.00 | 43788 | 13 | 0.00 | 0.00 |
| **Total Simulated Cost** | **43,838** | **54** | **2583.18** | **43,838** | **54** | **2427.40** | **-155.78** |

## 3. Missed-Fraud Amount Concentration

Under Policy 1, **12** frauds are missed outright (total amount **`2360.09`**, floored loss **`2361.09`**). Loss is heavily concentrated in a handful of high-value transactions: the **top 3 missed frauds account for `88.49%`** of direct missed-fraud loss, and the **top 5 account for `98.21%`**. Under Policy 2, removing the review band adds only 1 low-value fraud (`12.31`), leaving top-3 concentration at **`88.03%`**.

| Rank | Test Row Index | Tx Time (sec) | Amount | Risk Score | Floored Loss | Cumulative Share of Missed Loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8270 | 154309 | 1096.99 | 0.004322 | 1096.99 | 46.46% |
| 2 | 35023 | 166831 | 634.30 | 0.090312 | 634.30 | 73.33% |
| 3 | 4587 | 152802 | 357.95 | 0.028345 | 357.95 | 88.49% |
| 4 | 13375 | 156685 | 187.11 | 0.005986 | 187.11 | 96.41% |
| 5 | 40705 | 170348 | 42.53 | 0.001969 | 42.53 | 98.21% |

## 4. Validation Threshold-Selection Multiple-Comparison Sensitivity

Because the same 57-fraud validation split is used for both model selection and 2D threshold grid search, we resampled validation across **36 time blocks** (`100` resamples, `seed=42`) and re-ran `choose_policy` on every resample before freezing onto the 54-fraud test set:

| Sensitivity Metric | Value |
| :--- | ---: |
| Validation-Selected Review Threshold (5th / 50th / 95th pct) | 0.2345 / 0.2406 / 0.9748 |
| Validation-Selected Block Threshold (5th / 50th / 95th pct) | 0.8568 / 0.9075 / 0.9901 |
| Resamples Collapsing to 2-Tier (No Review Band) | 12.0% |
| Resamples Producing Negative Test Review Net Contribution | 81.0% |
| Median Validation vs Test Cost Reduction | 90.78% vs 58.40% |
| Median Optimism Gap (Validation - Test) | +31.54 pp |
| Test Cost Reduction 5th–95th Percentile Across Re-selected Cutoffs | [58.14%, 61.09%] |

## 5. Cost-Parameter Grid & Negative-Value Regimes

Full policy × cost-grid × time-block bootstrap CI results (**180 rows**) are exported to `outputs/threshold_cost_sensitivity.csv` across `false_block_cost_ratio` ∈ `[0.03, 0.06, 0.12, 0.5]`, `manual_review_unit_cost` ∈ `[0.5, 1.5, 3.0]`, and `capacity_cap` ∈ `[0.001, 0.005, 0.02]`.

| Policy Family | Grid Cells | Cells with Negative Review Net Value | Cells with Negative Block Net Value | Cells Worse Than Allow-All | Min / Max Cost Reduction % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Policy 1: Original 3-Tier (Frozen) | 36 | 36 / 36 | 0 / 36 | 0 / 36 | 48.56% / 60.88% |
| Policy 2: Redesigned 2-Tier (Drop Review) | 36 | 0 / 36 | 0 / 36 | 0 / 36 | 54.42% / 61.25% |
| Policy 2b: Val-Reopt 2-Tier (Low Cutoff) | 36 | 0 / 36 | 9 / 36 | 9 / 36 | -30.93% / 56.32% |
| Policy 3b: Tightened Review (0.2% Below Block) | 36 | 36 / 36 | 0 / 36 | 0 / 36 | 50.20% / 60.88% |

**Key Regime Takeaways:**
- **Manual Review Turns Negative Everywhere**: Under Policy 1 (107 reviews -> 1 fraud of `12.31`, 90% review recall = `11.08` recovered), manual review is net-negative in **100% of grid cells** (`manual_review_unit_cost` from `0.50` to `3.00`; break-even unit review cost would have to be `< 0.11`). Under Policy 3b (0.2% tightened review band), review is also net-negative in **100% of grid cells**.
- **Aggressive Blocking Turns Negative Under High Cardholder Friction**: Under Policy 2b (`block_threshold=0.231300`, 115 false blocks), when `false_block_cost_ratio = 0.50` (`false_block_unit_cost = 50.0`), false-block friction (`5,750.00`) exceeds prevented fraud loss (`3,833.71`), turning **both the block tier and the overall policy net-negative** (`-30.93%` vs allow-all). By contrast, Policy 2 (`block_threshold=0.916656`, only 9 false blocks) stays strongly positive across all tested friction ratios.

## 6. Operations Ticket Queue Deliverable

- Exported **80 prioritized tickets** to `outputs/ops_case_queue_sample.csv` (all 50 `BLOCK` cases + top 30 `REVIEW` cases sorted by tier and `risk_score`, with zero ground-truth `Class` leakage).
- Includes both `disposition_tier` (legacy 3-tier) and `redesigned_2tier_disposition` (2-tier recommendation), plus blank closed-loop ops feedback fields: `analyst_label`, `cardholder_friction_flag`, `chargeback_recovery_amt`, and `case_closed_flag`.

## Artifact Index

- `outputs/threshold_cost_sensitivity.csv` — Policy × cost-parameter grid × time-block bootstrap 95% CIs.
- `outputs/ops_case_queue_sample.csv` — Actionable operations queue sample with closed-loop feedback schema.
- `reports/three_tier_disposition_report.md` — This business analysis report.
- `reports/latest.json` — Frozen baseline experiment artifact (unmodified).
