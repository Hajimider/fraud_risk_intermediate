"""Build the standalone Apache ECharts static portal for fraud_risk_intermediate.

Reads lightweight desensitized summary artifacts from ``reports/``
(``latest.json``, ``hour_profile.csv``, and ``alert_queue.csv``) and compiles a
self-contained ``portal/index.html`` suitable for static hosting (e.g. GitHub Pages).
Never embeds full per-transaction scoring files such as ``test_scores.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "portal" / "index.html"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path.name}")
    return data


def _read_hour_profile(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for raw in csv.DictReader(fh):
            rows.append(
                {
                    "hour": int(float(raw["相对小时"])),
                    "tx_count": int(float(raw["交易笔数"])),
                    "fraud_count": int(float(raw["欺诈笔数"])),
                    "fraud_rate": float(raw["欺诈率"]),
                    "avg_amount": float(raw["平均金额"]),
                }
            )
    rows.sort(key=lambda item: item["hour"])
    return rows


def _read_alert_queue(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for raw in csv.DictReader(fh):
            rows.append(
                {
                    "rank": int(float(raw["优先级序号"])),
                    "time": float(raw["Time"]),
                    "amount": float(raw["Amount"]),
                    "score": float(raw["风险评分"]),
                    "action": str(raw["处置动作"]).strip(),
                }
            )
    rows.sort(key=lambda item: item["rank"])
    return rows


def build_payload(reports_dir: Path) -> dict[str, Any]:
    """Assemble lightweight desensitized payload from report artifacts."""
    latest = _read_json(reports_dir / "latest.json")
    hour_profile = _read_hour_profile(reports_dir / "hour_profile.csv")
    alert_queue = _read_alert_queue(reports_dir / "alert_queue.csv")

    sql_summary = latest["SQL数据概况"]
    robustness = latest["稳健性检验"]
    drift = latest["分布监控"]
    val_test_psi = drift["验证集对比测试集"]
    train_test_psi = drift["训练集对比测试集"]

    # Normalize amount bins into paired normal/fraud records by bucket order.
    bucket_order: list[str] = []
    bucket_map: dict[str, dict[str, Any]] = {}
    for row in sql_summary["金额分箱"]:
        label = str(row["金额区间"])
        if label not in bucket_map:
            bucket_order.append(label)
            bucket_map[label] = {
                "bucket": label,
                "normal_count": 0,
                "normal_avg": 0.0,
                "fraud_count": 0,
                "fraud_avg": 0.0,
            }
        if int(row["欺诈标签"]) == 0:
            bucket_map[label]["normal_count"] = int(row["交易笔数"])
            bucket_map[label]["normal_avg"] = float(row["平均金额"])
        else:
            bucket_map[label]["fraud_count"] = int(row["交易笔数"])
            bucket_map[label]["fraud_avg"] = float(row["平均金额"])

    amount_bins = [bucket_map[key] for key in bucket_order]

    return {
        "meta": {
            "source": latest["数据来源"],
            "selected_model": latest["选定模型"],
            "generated_at": latest.get("生成时间", ""),
            "data_sha256_prefix": str(latest.get("数据SHA256", ""))[:12],
            "trees": int(latest["实验配置"]["trees"]),
            "seed": int(latest["实验配置"]["seed"]),
            "split_ratios": latest["实验配置"]["split_ratios"],
            "versions": latest["实验配置"]["版本"],
            "importance_method": latest.get("重要性方法", ""),
        },
        "overview": {
            "total_tx": int(latest["总笔数"]),
            "total_fraud": int(latest["欺诈笔数"]),
            "splits": [
                {
                    "segment": str(item["数据段"]),
                    "count": int(item["笔数"]),
                    "fraud": int(item["欺诈笔数"]),
                    "start_sec": int(item["起始相对秒"]),
                    "end_sec": int(item["结束相对秒"]),
                }
                for item in latest["时间切分详情"]
            ],
            "hour_profile": hour_profile,
            "hour_rule": sql_summary["小时画像口径"],
            "amount_bins": amount_bins,
            "amount_quantiles": [
                {
                    "label": str(item["标签"]),
                    "count": int(item["笔数"]),
                    "mean": float(item["平均金额"]),
                    "p25": float(item["金额P25"]),
                    "median": float(item["金额中位数"]),
                    "p75": float(item["金额P75"]),
                    "p90": float(item["金额P90"]),
                }
                for item in sql_summary["金额分布"]
            ],
            "sql_quality": {
                "backend": str(sql_summary.get("执行后端", "PostgreSQL")),
                "train_tx": int(sql_summary["交易总数"]),
                "train_fraud": int(sql_summary["欺诈笔数"]),
                "train_fraud_rate": float(sql_summary["欺诈率"]),
                "missing_total": int(sql_summary["缺失值总数"]),
                "missing_keys": sql_summary["关键列缺失"],
                "exact_dup_rows": int(sql_summary["重复行数"]),
                "key3_dup_rows": int(sql_summary["三列键重复行数"]),
            },
            "risk_bands": [
                {
                    "band": str(item["风险区间"]),
                    "action": str(item["处置"]),
                    "count": int(item["交易笔数"]),
                    "share": float(item["占比"]),
                }
                for item in latest["风险分布"]
            ],
        },
        "models": {
            "comparison": [
                {
                    "model": str(item["模型"]),
                    "val_pr_auc": float(item["验证PR-AUC"]),
                    "val_roc_auc": float(item["验证ROC-AUC"]),
                }
                for item in latest["模型比较"]
            ],
            "test_metrics": {
                "ap": float(latest["测试指标"]["平均精确率AP"]),
                "roc_auc": float(latest["测试指标"]["ROC-AUC"]),
                "precision": float(latest["测试指标"]["精确率"]),
                "recall": float(latest["测试指标"]["召回率"]),
                "f1": float(latest["测试指标"]["F1"]),
                "tn": int(latest["测试指标"]["真阴性"]),
                "fp": int(latest["测试指标"]["假阳性"]),
                "fn": int(latest["测试指标"]["假阴性"]),
                "tp": int(latest["测试指标"]["真阳性"]),
            },
            "feature_importance": [
                {"feature": str(item["特征"]), "importance": float(item["重要性"])}
                for item in latest["特征重要性"]
            ],
            "lr_coefficients": [
                {
                    "feature": str(item["特征"]),
                    "coef": float(item["系数"]),
                    "abs_coef": float(item["绝对值"]),
                }
                for item in latest["LR系数"]
            ],
            "bootstrap": {
                "n_resamples": int(robustness["重采样次数"]),
                "seed": int(robustness["seed"]),
                "method": str(robustness["重采样方式"]),
                "block_seconds": int(robustness["时间块秒数"]),
                "non_empty_blocks": int(robustness["非空块数"]),
                "single_class_retries": int(robustness["单类重抽次数"]),
                "review_capacity": float(robustness["复核容量"]),
                "note": str(robustness["口径"]),
                "pr_auc_ci": [float(x) for x in robustness["测试PR-AUC_95%CI"]],
                "cost_reduction_ci": [float(x) for x in robustness["策略成本降幅_95%CI"]],
            },
            "dedup": {
                "removed_train_rows": int(robustness["去重敏感性"]["剔除训练重复行"]),
                "note": str(robustness["去重敏感性"]["口径"]),
                "eval_note": str(robustness["去重敏感性"]["评估段口径"]),
                "model_compare": [
                    {
                        "model": str(item["模型"]),
                        "orig_val_pr": float(item["原验证PR-AUC"]),
                        "dedup_val_pr": float(item["去重验证PR-AUC"]),
                        "val_delta": float(item["验证变化"]),
                        "orig_test_pr": float(item["原测试PR-AUC"]),
                        "dedup_test_pr": float(item["去重测试PR-AUC"]),
                        "test_delta": float(item["测试变化"]),
                    }
                    for item in robustness["去重敏感性"]["模型对照"]
                ],
                "val_eval": [
                    {
                        "mode": str(item["口径"]),
                        "removed": int(item["剔除笔数"]),
                        "count": int(item["笔数"]),
                        "fraud": int(item["欺诈笔数"]),
                        "pr_auc": float(item["PR-AUC"]),
                        "cost": float(item["模拟成本"]),
                        "alerts": int(item["工单笔数"]),
                        "fp_alerts": int(item["误报工单笔数"]),
                    }
                    for item in robustness["去重敏感性"]["验证集"]
                ],
                "test_eval": [
                    {
                        "mode": str(item["口径"]),
                        "removed": int(item["剔除笔数"]),
                        "count": int(item["笔数"]),
                        "fraud": int(item["欺诈笔数"]),
                        "pr_auc": float(item["PR-AUC"]),
                        "cost": float(item["模拟成本"]),
                        "alerts": int(item["工单笔数"]),
                        "fp_alerts": int(item["误报工单笔数"]),
                    }
                    for item in robustness["去重敏感性"]["测试集"]
                ],
            },
            "error_analysis": {
                "fn_count": int(latest["误差分析"]["漏判"]["笔数"]),
                "fn_amount_sum": float(latest["误差分析"]["漏判"]["交易金额合计"]),
                "fn_direct_loss": float(latest["误差分析"]["漏判"]["直接漏放损失"]),
                "fp_count": int(latest["误差分析"]["误报"]["笔数"]),
                "fp_amount_sum": float(latest["误差分析"]["误报"]["交易金额合计"]),
                "top3_loss_share": float(latest["误差分析"]["漏放损失前3笔占比"]),
            },
        },
        "policy": {
            "assumptions": {
                "fraud_loss_mult": float(latest["成本假设"]["欺诈损失倍数"]),
                "min_fraud_loss": float(latest["成本假设"]["单笔欺诈损失下限"]),
                "fp_cost": float(latest["成本假设"]["单笔误拦成本"]),
                "review_fee": float(latest["成本假设"]["单笔人工复核费用"]),
                "review_capacity": float(latest["成本假设"]["复核容量"]),
                "review_recall": float(latest["成本假设"]["复核欺诈召回率"]),
                "review_fpr": float(latest["成本假设"]["复核正常误判率"]),
            },
            "val_policy": {
                "review_threshold": float(latest["策略"]["复核阈值"]),
                "block_threshold": float(latest["策略"]["拦截阈值"]),
                "pass_count": int(latest["策略"]["放行笔数"]),
                "review_count": int(latest["策略"]["复核笔数"]),
                "block_count": int(latest["策略"]["拦截笔数"]),
                "review_rate": float(latest["策略"]["复核率"]),
                "cost": float(latest["策略"]["模拟成本"]),
                "missed_loss": float(latest["策略"]["漏放欺诈损失"]),
                "review_cost": float(latest["策略"]["人工复核费用"]),
                "fp_loss": float(latest["策略"]["预计误拦损失"]),
                "baseline_cost": float(latest["策略"]["全部放行模拟成本"]),
                "cost_change": float(latest["策略"]["相对全部放行成本变化"]),
            },
            "test_cost": {
                "pass_count": int(latest["测试成本"]["放行笔数"]),
                "review_count": int(latest["测试成本"]["复核笔数"]),
                "block_count": int(latest["测试成本"]["拦截笔数"]),
                "expected_fn": float(latest["测试成本"]["预计漏放欺诈"]),
                "expected_fp": float(latest["测试成本"]["预计误拦正常"]),
                "review_rate": float(latest["测试成本"]["复核率"]),
                "over_capacity": bool(latest["测试成本"]["是否超出复核容量"]),
                "cost": float(latest["测试成本"]["模拟成本"]),
                "missed_loss": float(latest["测试成本"]["漏放欺诈损失"]),
                "review_cost": float(latest["测试成本"]["人工复核费用"]),
                "fp_loss": float(latest["测试成本"]["预计误拦损失"]),
                "baseline_cost": float(latest["测试成本"]["全部放行模拟成本"]),
                "cost_change": float(latest["测试成本"]["相对全部放行成本变化"]),
            },
            "tiers": [
                {
                    "action": str(item["处置动作"]),
                    "count": int(item["交易笔数"]),
                    "actual_fraud": int(item["实际欺诈数"]),
                    "hit_rate": float(item["命中率"]),
                    "tier_cost": float(item["分层成本"]),
                    "saving_contrib": float(item["减损贡献"]),
                }
                for item in latest["分层复盘"]
            ],
            "sensitivity": [
                {
                    "loss_mult": float(item["欺诈损失倍数"]),
                    "fp_cost": float(item["误拦成本"]),
                    "review_threshold": float(item["复核阈值"]),
                    "block_threshold": float(item["拦截阈值"]),
                    "pass_count": int(item["放行笔数"]),
                    "review_count": int(item["复核笔数"]),
                    "block_count": int(item["拦截笔数"]),
                    "review_rate": float(item["复核率"]),
                    "cost": float(item["模拟成本"]),
                    "baseline_cost": float(item["全部放行模拟成本"]),
                    "cost_change": float(item["相对全部放行成本变化"]),
                }
                for item in latest["成本敏感性分析"]
            ],
            "missed_cases": [
                {
                    "time": float(item["Time"]),
                    "amount": float(item["Amount"]),
                    "score": float(item["风险评分"]),
                }
                for item in latest["大额漏放案例"]
            ],
            "alert_queue": alert_queue,
        },
        "monitoring": {
            "primary_label": str(drift.get("主口径", "验证集对比测试集")),
            "note": str(drift.get("说明", "")),
            "val_vs_test": {
                "psi": float(val_test_psi["评分PSI"]),
                "status": str(val_test_psi["状态"]),
                "rule": str(val_test_psi["口径"]),
                "bins": [
                    {
                        "low": float(item["分数下界"]),
                        "high": float(item["分数上界"]),
                        "base_share": float(item["验证占比"]),
                        "test_share": float(item["测试占比"]),
                        "psi": float(item["PSI贡献"]),
                    }
                    for item in val_test_psi["分箱"]
                ],
            },
            "train_vs_test": {
                "psi": float(train_test_psi["评分PSI"]),
                "status": str(train_test_psi["状态"]),
                "rule": str(train_test_psi["口径"]),
                "bins": [
                    {
                        "low": float(item["分数下界"]),
                        "high": float(item["分数上界"]),
                        "base_share": float(item["训练占比"]),
                        "test_share": float(item["测试占比"]),
                        "psi": float(item["PSI贡献"]),
                    }
                    for item in train_test_psi["分箱"]
                ],
            },
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>RISK DESK · ULB 交易反欺诈离线决策台</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='6' fill='%230E0E11'/%3E%3Crect x='1' y='1' width='30' height='30' rx='5' fill='none' stroke='%23D97706' stroke-width='1.5' stroke-opacity='0.65'/%3E%3Cpath d='M16 5l9 4v6.6c0 5.5-3.8 10.2-9 11.4-5.2-1.2-9-5.9-9-11.4V9l9-4z' fill='%2318181D' stroke='%23D97706' stroke-width='1.6'/%3E%3Cpath d='M12 16l2.8 2.8L20.5 13' fill='none' stroke='%23F59E0B' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E" />
  <style>
    :root {
      --bg-canvas: #111114;
      --bg-masthead: #0E0E11;
      --bg-rail: #131317;
      --bg-card: #18181D;
      --bg-panel: #1F1F26;
      --bg-well: #141418;
      --border-subtle: #2A2A32;
      --border-strong: #3B3B46;
      --border-hairline: rgba(255, 255, 255, 0.06);

      --copper: #D97706;
      --amber: #F59E0B;
      --amber-soft: #FCD34D;
      --steel: #60A5FA;
      --steel-deep: #3B82F6;
      --crimson: #EF4444;
      --crimson-soft: #FCA5A5;
      --sage: #34D399;
      --sage-soft: #6EE7B7;
      --graphite-bar: #52525B;

      --text-primary: #F4F4F5;
      --text-secondary: #D4D4D8;
      --text-muted: #A1A1AA;
      --text-subtle: #71717A;

      --max-width: 1440px;
      --radius-card: 8px;
      --radius-inner: 6px;
      --radius-xs: 4px;
      --font-sans: "Inter", "SF Pro Text", "PingFang SC", "Microsoft YaHei", system-ui, -apple-system, sans-serif;
      --font-mono: "JetBrains Mono", "Cascadia Mono", "SFMono-Regular", Consolas, "Liberation Mono", monospace;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    html, body {
      background: var(--bg-canvas);
      color: var(--text-primary);
      font-family: var(--font-sans);
      font-size: 13.5px;
      line-height: 1.5;
      min-height: 100vh;
      -webkit-font-smoothing: antialiased;
    }

    body {
      background-image:
        radial-gradient(1100px 360px at 50% -140px, rgba(217, 119, 6, 0.065), transparent 62%),
        linear-gradient(180deg, #101013 0%, var(--bg-canvas) 260px);
    }

    .num, .kpi-value, td.num, th.num {
      font-variant-numeric: tabular-nums;
      font-feature-settings: "tnum" 1;
    }

    .mono {
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
    }

    code {
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--amber-soft);
      background: rgba(217, 119, 6, 0.1);
      border: 1px solid rgba(217, 119, 6, 0.22);
      padding: 1px 5px;
      border-radius: 3px;
    }

    /* ---------- Dual-Row Precision Command Bar ---------- */
    .command-shell {
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(14, 14, 17, 0.94);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border-subtle);
      box-shadow: 0 8px 28px rgba(0, 0, 0, 0.42);
    }

    .command-row-top {
      background: var(--bg-masthead);
      border-bottom: 1px solid #222229;
    }

    .command-inner {
      max-width: var(--max-width);
      margin: 0 auto;
      padding: 0 24px;
    }

    .masthead-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
      min-height: 58px;
      padding: 10px 0;
      flex-wrap: wrap;
    }

    .brand-plate {
      display: flex;
      align-items: center;
      gap: 13px;
      min-width: 0;
    }

    .brand-emblem {
      width: 34px;
      height: 34px;
      border-radius: 6px;
      background: linear-gradient(145deg, #211C17 0%, #16161B 100%);
      border: 1px solid rgba(217, 119, 6, 0.48);
      box-shadow: inset 0 1px 0 rgba(252, 211, 77, 0.16);
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--amber);
      flex-shrink: 0;
    }

    .brand-copy {
      display: flex;
      flex-direction: column;
      gap: 2px;
      min-width: 0;
    }

    .brand-kicker {
      font-family: var(--font-mono);
      font-size: 10px;
      font-weight: 600;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--amber);
      display: flex;
      align-items: center;
      gap: 7px;
    }

    .live-pip {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--amber);
      box-shadow: 0 0 8px rgba(245, 158, 11, 0.72);
    }

    .brand-title {
      font-size: 15.5px;
      font-weight: 700;
      letter-spacing: -0.01em;
      color: var(--text-primary);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .brand-title-sep {
      color: var(--text-subtle);
      font-weight: 400;
      margin: 0 6px;
    }

    .readout-strip {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }

    .readout-chip {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 10px;
      border-radius: var(--radius-xs);
      background: var(--bg-panel);
      border: 1px solid var(--border-subtle);
      box-shadow: inset 0 1px 0 var(--border-hairline);
      font-size: 11.5px;
      color: var(--text-muted);
      white-space: nowrap;
    }

    .readout-chip .dot {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      flex-shrink: 0;
    }

    .readout-chip strong {
      font-family: var(--font-mono);
      font-size: 11.5px;
      font-weight: 600;
      color: var(--text-primary);
      letter-spacing: -0.01em;
    }

    .readout-chip.copper { border-color: rgba(217, 119, 6, 0.34); }
    .readout-chip.copper strong { color: var(--amber-soft); }
    .readout-chip.crimson { border-color: rgba(239, 68, 68, 0.32); }
    .readout-chip.crimson strong { color: var(--crimson-soft); }
    .readout-chip.sage { border-color: rgba(52, 211, 153, 0.3); }
    .readout-chip.sage strong { color: var(--sage-soft); }
    .readout-chip.steel { border-color: rgba(96, 165, 250, 0.3); }
    .readout-chip.steel strong { color: #93C5FD; }

    /* Row 2: Industrial Tab Rail */
    .command-row-nav {
      background: var(--bg-rail);
    }

    .tab-rail {
      display: flex;
      align-items: stretch;
      justify-content: space-between;
      gap: 16px;
      overflow-x: auto;
      scrollbar-width: none;
    }

    .tab-rail::-webkit-scrollbar {
      display: none;
    }

    .nav-tabs {
      display: flex;
      align-items: stretch;
      gap: 2px;
      min-width: max-content;
    }

    .nav-btn {
      position: relative;
      display: inline-flex;
      align-items: center;
      gap: 10px;
      padding: 11px 16px;
      border: none;
      border-bottom: 2px solid transparent;
      background: transparent;
      color: var(--text-muted);
      font-family: inherit;
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
      transition: color 0.15s ease, background 0.15s ease, border-color 0.15s ease;
    }

    .nav-btn:hover {
      color: var(--text-primary);
      background: rgba(255, 255, 255, 0.025);
    }

    .nav-btn.active {
      color: var(--text-primary);
      background: #1B1B22;
      border-bottom-color: var(--copper);
    }

    .nav-idx {
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 600;
      color: var(--text-subtle);
      background: #1A1A20;
      border: 1px solid var(--border-subtle);
      padding: 1px 5px;
      border-radius: 3px;
      line-height: 1.3;
    }

    .nav-btn.active .nav-idx {
      color: var(--amber-soft);
      border-color: rgba(217, 119, 6, 0.45);
      background: rgba(217, 119, 6, 0.14);
    }

    .rail-meta {
      display: flex;
      align-items: center;
      gap: 14px;
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--text-subtle);
      white-space: nowrap;
      padding-left: 12px;
    }

    .rail-meta span strong {
      color: var(--text-secondary);
      font-weight: 500;
    }

    /* ---------- Main Full-Width Canvas ---------- */
    .workspace {
      max-width: var(--max-width);
      margin: 0 auto;
      padding: 20px 24px 44px;
    }

    .view-header {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 16px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border-subtle);
      flex-wrap: wrap;
    }

    .page-title {
      font-size: 18px;
      font-weight: 700;
      letter-spacing: -0.015em;
      color: var(--text-primary);
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .page-title::before {
      content: "";
      display: inline-block;
      width: 3px;
      height: 16px;
      border-radius: 2px;
      background: linear-gradient(180deg, var(--amber), var(--copper));
    }

    .page-desc {
      margin-top: 4px;
      font-size: 12.5px;
      color: var(--text-muted);
    }

    .view-meta-strip {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    .meta-tag {
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--text-muted);
      background: var(--bg-card);
      border: 1px solid var(--border-subtle);
      padding: 3px 9px;
      border-radius: var(--radius-xs);
      white-space: nowrap;
    }

    .meta-tag strong {
      color: var(--text-secondary);
      font-weight: 600;
    }

    .cdn-banner {
      display: none;
      padding: 11px 14px;
      border-radius: var(--radius-inner);
      background: rgba(217, 119, 6, 0.12);
      border: 1px solid rgba(217, 119, 6, 0.4);
      color: var(--amber-soft);
      font-size: 12.5px;
      margin-bottom: 16px;
    }

    .view-section {
      display: none;
      flex-direction: column;
      gap: 18px;
      animation: panelReveal 0.18s ease-out;
    }

    .view-section.active {
      display: flex;
    }

    @keyframes panelReveal {
      from { opacity: 0; transform: translateY(3px); }
      to { opacity: 1; transform: translateY(0); }
    }

    /* ---------- Industrial Graphite Cards ---------- */
    .card {
      position: relative;
      background: var(--bg-card);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-card);
      padding: 18px 20px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      min-width: 0;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.045);
    }

    .card::before {
      content: "";
      position: absolute;
      top: 0;
      left: 16px;
      right: 16px;
      height: 1px;
      background: linear-gradient(90deg, transparent, rgba(217, 119, 6, 0.24), rgba(255, 255, 255, 0.09), transparent);
      pointer-events: none;
    }

    .card-header {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }

    .card-title {
      font-size: 14.5px;
      font-weight: 650;
      color: var(--text-primary);
      letter-spacing: -0.01em;
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .card-subtitle {
      font-size: 12px;
      color: var(--text-muted);
      margin-top: 3px;
    }

    /* ---------- Grid System ---------- */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 12px;
    }

    .grid-2 {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }

    .grid-3 {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
    }

    .grid-12 {
      display: grid;
      grid-template-columns: 7fr 5fr;
      gap: 16px;
    }

    .grid-57 {
      display: grid;
      grid-template-columns: 5fr 7fr;
      gap: 16px;
    }

    .grid-75 {
      display: grid;
      grid-template-columns: 7fr 5fr;
      gap: 16px;
    }

    /* ---------- KPI Cards ---------- */
    .kpi-card {
      position: relative;
      background: linear-gradient(180deg, #1D1D24 0%, var(--bg-card) 100%);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-card);
      padding: 15px 15px 14px;
      overflow: hidden;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.045);
      transition: border-color 0.16s ease, transform 0.16s ease;
    }

    .kpi-card::before {
      content: "";
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      height: 2px;
      background: var(--accent-color, var(--copper));
      opacity: 0.92;
    }

    .kpi-card:hover {
      border-color: var(--border-strong);
      transform: translateY(-1px);
    }

    .kpi-label {
      font-size: 11.5px;
      color: var(--text-muted);
      font-weight: 500;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }

    .kpi-tag {
      font-family: var(--font-mono);
      font-size: 10px;
      padding: 1px 6px;
      border-radius: 3px;
      font-weight: 600;
      border: 1px solid currentColor;
      opacity: 0.92;
      white-space: nowrap;
    }

    .kpi-value {
      margin-top: 10px;
      font-family: var(--font-mono);
      font-size: 23px;
      font-weight: 700;
      letter-spacing: -0.025em;
      color: var(--text-primary);
      line-height: 1.15;
    }

    .kpi-sub {
      margin-top: 8px;
      font-size: 11px;
      color: var(--text-muted);
      line-height: 1.4;
    }

    /* ---------- Badges ---------- */
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: var(--radius-xs);
      white-space: nowrap;
      letter-spacing: 0.01em;
    }

    .badge-copper { background: rgba(217, 119, 6, 0.14); color: var(--amber-soft); border: 1px solid rgba(217, 119, 6, 0.38); }
    .badge-steel { background: rgba(96, 165, 250, 0.12); color: #93C5FD; border: 1px solid rgba(96, 165, 250, 0.32); }
    .badge-sage { background: rgba(52, 211, 153, 0.11); color: var(--sage-soft); border: 1px solid rgba(52, 211, 153, 0.32); }
    .badge-crimson { background: rgba(239, 68, 68, 0.13); color: var(--crimson-soft); border: 1px solid rgba(239, 68, 68, 0.36); }
    .badge-slate { background: rgba(161, 161, 170, 0.1); color: var(--text-secondary); border: 1px solid rgba(161, 161, 170, 0.25); }

    /* ---------- Segmented Toggle ---------- */
    .seg-group {
      display: inline-flex;
      background: var(--bg-well);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xs);
      padding: 2px;
      gap: 2px;
    }

    .seg-btn {
      border: 1px solid transparent;
      background: transparent;
      color: var(--text-muted);
      font-family: inherit;
      font-size: 11.5px;
      font-weight: 500;
      padding: 4px 10px;
      border-radius: 3px;
      cursor: pointer;
      white-space: nowrap;
      transition: background 0.14s ease, color 0.14s ease, border-color 0.14s ease;
    }

    .seg-btn:hover {
      color: var(--text-primary);
    }

    .seg-btn.active {
      background: rgba(217, 119, 6, 0.16);
      color: var(--amber-soft);
      border-color: rgba(217, 119, 6, 0.42);
    }

    /* ---------- Chart Containers ---------- */
    .chart-box {
      width: 100%;
      height: 360px;
    }

    .chart-box-tall {
      width: 100%;
      height: 416px;
    }

    .chart-box-md {
      width: 100%;
      height: 320px;
    }

    .chart-box-sm {
      width: 100%;
      height: 290px;
    }

    /* ---------- Tables ---------- */
    .table-wrap {
      width: 100%;
      overflow-x: auto;
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-inner);
      background: var(--bg-well);
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
    }

    thead th {
      text-align: left;
      padding: 9px 12px;
      color: var(--text-muted);
      font-size: 11.5px;
      font-weight: 600;
      background: var(--bg-panel);
      border-bottom: 1px solid var(--border-subtle);
      white-space: nowrap;
      letter-spacing: 0.01em;
    }

    thead th.num, tbody td.num {
      text-align: right;
    }

    tbody td {
      padding: 8.5px 12px;
      color: var(--text-secondary);
      border-bottom: 1px solid rgba(42, 42, 50, 0.72);
      white-space: nowrap;
    }

    tbody tr:last-child td {
      border-bottom: none;
    }

    tbody tr:hover {
      background: rgba(255, 255, 255, 0.025);
    }

    .row-highlight {
      background: rgba(217, 119, 6, 0.075);
    }

    .row-highlight:hover {
      background: rgba(217, 119, 6, 0.11);
    }

    /* ---------- Mini Stat Wells ---------- */
    .metric-grid-2 {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }

    .metric-grid-4 {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }

    .mini-stat {
      background: var(--bg-panel);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-inner);
      padding: 12px 14px;
      box-shadow: inset 0 1px 0 var(--border-hairline);
    }

    .mini-stat-label {
      font-size: 11.5px;
      color: var(--text-muted);
    }

    .mini-stat-val {
      margin-top: 5px;
      font-family: var(--font-mono);
      font-size: 17.5px;
      font-weight: 700;
      color: var(--text-primary);
      font-variant-numeric: tabular-nums;
      letter-spacing: -0.02em;
    }

    .mini-stat-note {
      margin-top: 4px;
      font-size: 11px;
      color: var(--text-subtle);
      line-height: 1.4;
    }

    /* ---------- Confusion Matrix 2x2 ---------- */
    .cm-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }

    .cm-cell {
      border-radius: var(--radius-inner);
      padding: 13px 14px;
      border: 1px solid var(--border-subtle);
      background: var(--bg-panel);
    }

    .cm-cell.tp { border-color: rgba(52, 211, 153, 0.36); background: rgba(52, 211, 153, 0.065); }
    .cm-cell.fn { border-color: rgba(239, 68, 68, 0.38); background: rgba(239, 68, 68, 0.075); }
    .cm-cell.fp { border-color: rgba(217, 119, 6, 0.4); background: rgba(217, 119, 6, 0.075); }
    .cm-cell.tn { border-color: rgba(96, 165, 250, 0.32); background: rgba(96, 165, 250, 0.06); }

    .cm-head {
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--text-muted);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    .cm-val {
      margin-top: 6px;
      font-family: var(--font-mono);
      font-size: 22px;
      font-weight: 700;
      color: var(--text-primary);
    }

    .cm-desc {
      margin-top: 3px;
      font-size: 11px;
      color: var(--text-muted);
    }

    /* ---------- Callout Notes ---------- */
    .note-box {
      padding: 11px 14px;
      border-radius: var(--radius-inner);
      background: var(--bg-panel);
      border: 1px solid var(--border-subtle);
      border-left: 3px solid var(--steel);
      color: var(--text-secondary);
      font-size: 12px;
      line-height: 1.6;
    }

    .note-box.copper {
      border-left-color: var(--copper);
      background: rgba(217, 119, 6, 0.065);
    }

    .note-box.sage {
      border-left-color: var(--sage);
      background: rgba(52, 211, 153, 0.06);
    }

    .note-box strong {
      color: var(--text-primary);
    }

    /* ---------- Alert Queue Toolbar ---------- */
    .toolbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }

    .toolbar-left {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }

    .input-ctrl, .select-ctrl {
      background: var(--bg-well);
      border: 1px solid var(--border-subtle);
      color: var(--text-primary);
      border-radius: var(--radius-xs);
      padding: 5.5px 10px;
      font-family: inherit;
      font-size: 12px;
      outline: none;
      transition: border-color 0.15s ease;
    }

    .input-ctrl::placeholder {
      color: var(--text-subtle);
    }

    .input-ctrl:focus, .select-ctrl:focus {
      border-color: var(--copper);
    }

    .btn-outline {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5.5px 12px;
      border-radius: var(--radius-xs);
      border: 1px solid rgba(217, 119, 6, 0.45);
      background: rgba(217, 119, 6, 0.12);
      color: var(--amber-soft);
      font-family: inherit;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      transition: background 0.14s ease, border-color 0.14s ease;
    }

    .btn-outline:hover {
      background: rgba(217, 119, 6, 0.2);
      border-color: var(--amber);
    }

    .pagination {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      font-size: 12px;
      color: var(--text-muted);
    }

    .page-btns {
      display: flex;
      align-items: center;
      gap: 6px;
    }

    .page-btn {
      padding: 4.5px 10px;
      border-radius: var(--radius-xs);
      border: 1px solid var(--border-subtle);
      background: var(--bg-well);
      color: var(--text-secondary);
      font-size: 12px;
      cursor: pointer;
    }

    .page-btn:disabled {
      opacity: 0.4;
      cursor: not-allowed;
    }

    .page-btn:not(:disabled):hover {
      border-color: var(--copper);
      color: var(--text-primary);
    }

    .score-bar-wrap {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      justify-content: flex-end;
    }

    .score-bar-track {
      width: 72px;
      height: 5px;
      border-radius: 2px;
      background: #2A2A32;
      overflow: hidden;
    }

    .score-bar-fill {
      height: 100%;
      border-radius: 2px;
    }

    /* ---------- Split Timeline Cards ---------- */
    .split-card {
      background: var(--bg-panel);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-inner);
      padding: 14px 16px;
      display: flex;
      flex-direction: column;
      gap: 7px;
      position: relative;
      overflow: hidden;
    }

    .split-card::before {
      content: "";
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      height: 2px;
      background: var(--seg-color, var(--steel));
    }

    /* ---------- Limitations Grid ---------- */
    .limitation-list {
      list-style: none;
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }

    .limitation-item {
      background: var(--bg-panel);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-inner);
      padding: 12px 14px;
      font-size: 12px;
      color: var(--text-secondary);
      line-height: 1.58;
    }

    .limitation-item strong {
      display: block;
      color: var(--text-primary);
      margin-bottom: 4px;
      font-size: 12.5px;
    }

    /* ---------- Footer ---------- */
    .desk-footer {
      max-width: var(--max-width);
      margin: 0 auto;
      padding: 14px 24px 28px;
      border-top: 1px solid #222229;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--text-subtle);
    }

    /* ---------- Responsive ---------- */
    @media (max-width: 1320px) {
      .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
      .rail-meta { display: none; }
    }

    @media (max-width: 1080px) {
      .grid-2, .grid-12, .grid-57, .grid-75, .grid-3, .limitation-list {
        grid-template-columns: 1fr;
      }
      .metric-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }

    @media (max-width: 720px) {
      .command-inner { padding: 0 14px; }
      .workspace { padding: 14px 14px 32px; }
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .metric-grid-4, .metric-grid-2 { grid-template-columns: 1fr; }
      .brand-title { font-size: 14px; }
      .nav-btn { padding: 10px 12px; font-size: 12.5px; }
    }
  </style>
</head>
<body>
  <!-- Dual-Row Precision Command Bar (Full-Width, Zero Sidebar) -->
  <header class="command-shell">
    <div class="command-row-top">
      <div class="command-inner masthead-bar">
        <div class="brand-plate">
          <div class="brand-emblem" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
              <path d="M9 12l2 2 4-4"/>
            </svg>
          </div>
          <div class="brand-copy">
            <div class="brand-kicker">
              <span class="live-pip"></span>
              <span>GRAPHITE &amp; COPPER RISK DESK</span>
            </div>
            <div class="brand-title">
              RISK DESK<span class="brand-title-sep">·</span>ULB 交易反欺诈离线决策台
            </div>
          </div>
        </div>
        <div class="readout-strip" id="mastheadReadouts"></div>
      </div>
    </div>

    <div class="command-row-nav">
      <div class="command-inner tab-rail">
        <nav class="nav-tabs" id="navList" role="tablist" aria-label="决策视图导航">
          <button class="nav-btn active" data-view="overview" role="tab" aria-selected="true" type="button">
            <span class="nav-idx">01</span>
            <span>数据画像与风险概览</span>
          </button>
          <button class="nav-btn" data-view="models" role="tab" aria-selected="false" type="button">
            <span class="nav-idx">02</span>
            <span>模型评估与特征解释</span>
          </button>
          <button class="nav-btn" data-view="policy" role="tab" aria-selected="false" type="button">
            <span class="nav-idx">03</span>
            <span>双阈值决策与成本模拟</span>
          </button>
          <button class="nav-btn" data-view="monitoring" role="tab" aria-selected="false" type="button">
            <span class="nav-idx">04</span>
            <span>PSI 漂移监控与时间切分</span>
          </button>
        </nav>
        <div class="rail-meta" id="railMeta"></div>
      </div>
    </div>
  </header>

  <main class="workspace">
    <div class="cdn-banner" id="cdnBanner"></div>

    <div class="view-header">
      <div>
        <h1 class="page-title" id="viewTitle">数据画像与风险概览</h1>
        <div class="page-desc" id="viewDesc">基于 ULB 信用卡交易汇总产物，展示全量规模、36 小时欺诈波动、金额结构及 PostgreSQL 数据质量</div>
      </div>
      <div class="view-meta-strip" id="viewMetaStrip"></div>
    </div>

    <!-- VIEW 1: 数据画像与风险概览 -->
    <section class="view-section active" id="view-overview" style="margin-top:16px;">
      <div class="kpi-grid" id="kpiGrid"></div>

      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">训练集 36 小时交易量与欺诈率趋势</div>
            <div class="card-subtitle" id="hourSubtitle"></div>
          </div>
          <span class="badge badge-copper">hour_profile.csv · 0–35h</span>
        </div>
        <div class="chart-box" id="chartHourProfile"></div>
      </div>

      <div class="grid-12">
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">金额区间正常 / 欺诈结构对照</div>
              <div class="card-subtitle">训练段 192,974 笔按金额分箱对比类别内构成占比及绝对笔数</div>
            </div>
            <div class="seg-group" id="amountModeToggle">
              <button class="seg-btn active" data-mode="share" type="button">类内占比 (%)</button>
              <button class="seg-btn" data-mode="count" type="button">绝对笔数 (对数)</button>
            </div>
          </div>
          <div class="chart-box" id="chartAmountDist"></div>
          <div class="table-wrap" id="amountQuantileTable"></div>
        </div>

        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">PostgreSQL 原生整行去重质量检查</div>
              <div class="card-subtitle">全列 COPY FROM STDIN 导入事务级临时表（仅覆盖 0%–70% 训练集）</div>
            </div>
            <span class="badge badge-sage" id="pgBackendBadge">PostgreSQL</span>
          </div>
          <div class="metric-grid-2" id="pgQualityGrid"></div>
          <div class="note-box" id="pgRuleNote"></div>
          <div class="card-header" style="margin-top:2px;">
            <div>
              <div class="card-title" style="font-size:13.5px;">测试集风险评分区间概览</div>
              <div class="card-subtitle">43,838 笔时间外测试样本按冻结阈值分段统计</div>
            </div>
          </div>
          <div class="table-wrap" id="riskBandTable"></div>
        </div>
      </div>
    </section>

    <!-- VIEW 2: 模型评估与特征解释 -->
    <section class="view-section" id="view-models" style="margin-top:16px;">
      <div class="grid-12">
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">逻辑回归 vs XGBoost 模型性能对照</div>
              <div class="card-subtitle">验证集择优（PR-AUC / ROC-AUC）及训练去重前后测试集 PR-AUC 稳健性</div>
            </div>
            <span class="badge badge-copper">胜出模型：XGBoost</span>
          </div>
          <div class="chart-box" id="chartModelCompare"></div>
        </div>

        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">选定模型测试集混淆矩阵与核心指标</div>
              <div class="card-subtitle" id="cmSubtitle"></div>
            </div>
            <span class="badge badge-steel">测试段 85%–100%</span>
          </div>
          <div class="cm-grid" id="confusionMatrixGrid"></div>
          <div class="note-box copper" id="errorAnalysisNote"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">模型指标完整明细表</div>
            <div class="card-subtitle">按验证集 PR-AUC 冻结胜出模型后统一进入测试评估；逻辑回归作为对照模型仅记录排序指标</div>
          </div>
        </div>
        <div class="table-wrap" id="modelMetricsTable"></div>
      </div>

      <div class="grid-75">
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title" id="featureChartTitle">XGBoost 特征重要性 Top-15（平均分裂增益占比）</div>
              <div class="card-subtitle" id="featureChartSub">按全部 29 维原始特征归一化；支持切换逻辑回归标准化系数对照</div>
            </div>
            <div class="seg-group" id="featureModeToggle">
              <button class="seg-btn active" data-mode="xgb" type="button">XGBoost Gain</button>
              <button class="seg-btn" data-mode="lr" type="button">LR 标准化系数</button>
            </div>
          </div>
          <div class="chart-box-tall" id="chartFeatureImportance"></div>
          <div class="note-box">
            <strong>匿名特征说明：</strong>V1–V28 为原始数据集经 PCA 降维脱敏后的匿名主成分，两类模型均高度依赖 V14、V4、V12 与 Amount，仅可解释统计排序贡献，不能直接映射为商户、设备或地域等具体业务字段。
          </div>
        </div>

        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">时间块 Bootstrap 95% 置信区间</div>
              <div class="card-subtitle" id="bootstrapSubtitle"></div>
            </div>
            <span class="badge badge-sage">500 次 · 600s 分块</span>
          </div>
          <div class="chart-box-md" id="chartBootstrapCI"></div>
          <div class="metric-grid-2" id="bootstrapStatsGrid"></div>
          <div class="note-box" style="margin-top:auto;">
            <strong>重采样方法：</strong>按相对时间戳 <code>Time</code> 划分非重叠 600 秒时间块，等概率有放回抽取同数非空块，单类样本自动重抽。每轮冻结模型参数与双阈值并重新执行 2% 复核容量约束，取百分位数 95% 区间。
          </div>
        </div>
      </div>

      <!-- Full-width Dedup Sensitivity Card (ensures 工单 column never clips) -->
      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">评估段去重敏感性对照（XGBoost 冻结双阈值）</div>
            <div class="card-subtitle">段内按时间保留首笔，全字段含时间与标签，特征去重仅含 Amount 与 V1–V28；按去重后笔数重新执行 2% 容量约束</div>
          </div>
          <span class="badge badge-steel">训练剔除 705 行重复</span>
        </div>
        <div class="table-wrap" id="dedupEvalTable"></div>
      </div>
    </section>

    <!-- VIEW 3: 双阈值决策与成本模拟 -->
    <section class="view-section" id="view-policy" style="margin-top:16px;">
      <div class="metric-grid-4" id="policySummaryGrid"></div>

      <div class="grid-2">
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">冻结策略三层动作流量与命中复盘</div>
              <div class="card-subtitle">放行 / 复核 / 拦截的欺诈捕获数、命中率与相对全放行减损贡献</div>
            </div>
            <span class="badge badge-copper">测试集 43,838 笔</span>
          </div>
          <div class="chart-box" id="chartTierReview"></div>
          <div class="table-wrap" id="tierDetailTable"></div>
        </div>

        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">模拟成本对比：全部放行 vs 冻结策略</div>
              <div class="card-subtitle">对比验证集与测试集总成本，并拆解漏放欺诈、人工复核与预计误拦构成</div>
            </div>
            <span class="badge badge-sage" id="costDropBadge">测试降本 58.30%</span>
          </div>
          <div class="chart-box" id="chartCostCompare"></div>
          <div class="note-box copper" id="policyCostNote"></div>
        </div>
      </div>

      <div class="grid-12">
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">成本参数 3×3 敏感性矩阵</div>
              <div class="card-subtitle">欺诈损失倍数 (0.5× / 1.0× / 2.0×) × 单笔误拦成本 (3 / 6 / 12) 验证重搜并冻结测试</div>
            </div>
            <div class="seg-group" id="sensModeToggle">
              <button class="seg-btn active" data-mode="reduction" type="button">成本降幅 (%)</button>
              <button class="seg-btn" data-mode="cost" type="button">测试模拟成本</button>
            </div>
          </div>
          <div class="chart-box" id="chartSensitivity"></div>
        </div>

        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">大额漏放案例 Top-10</div>
              <div class="card-subtitle" id="missedCaseSubtitle"></div>
            </div>
            <span class="badge badge-crimson">漏判 12 笔</span>
          </div>
          <div class="table-wrap" id="missedCasesTable"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">离线预警工单队列检索（alert_queue.csv）</div>
            <div class="card-subtitle">共 157 条高风险工单（拦截 50 条 + 复核 107 条），按动作优先级与风险评分降序排列</div>
          </div>
          <button class="btn-outline" id="exportQueueBtn" type="button">导出筛选 CSV</button>
        </div>
        <div class="toolbar">
          <div class="toolbar-left">
            <div class="seg-group" id="queueActionFilter">
              <button class="seg-btn active" data-action="ALL" type="button">全部 (157)</button>
              <button class="seg-btn" data-action="拦截" type="button">拦截 (50)</button>
              <button class="seg-btn" data-action="复核" type="button">复核 (107)</button>
            </div>
            <input class="input-ctrl" id="queueSearch" type="text" placeholder="搜索序号 / 时间戳 / 金额..." style="width:205px;" />
            <select class="select-ctrl" id="queueSort">
              <option value="rank">排序：默认优先级</option>
              <option value="score_desc">排序：风险评分降序</option>
              <option value="amount_desc">排序：交易金额降序</option>
              <option value="time_asc">排序：相对时间升序</option>
            </select>
            <label style="display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--text-muted);">
              <span>最低金额</span>
              <input class="input-ctrl num" id="queueMinAmt" type="number" min="0" step="10" placeholder="0" style="width:84px;" />
            </label>
          </div>
          <div class="num" id="queueMatchStats" style="font-size:12px;color:var(--text-muted);"></div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="num">优先级</th>
                <th>处置动作</th>
                <th class="num">相对时间 (s)</th>
                <th class="num">交易金额</th>
                <th class="num">风险评分</th>
              </tr>
            </thead>
            <tbody id="queueTableBody"></tbody>
          </table>
        </div>
        <div class="pagination">
          <span id="queuePageInfo"></span>
          <div class="page-btns">
            <button class="page-btn" id="queuePrevBtn" type="button">上一页</button>
            <button class="page-btn" id="queueNextBtn" type="button">下一页</button>
          </div>
        </div>
      </div>
    </section>

    <!-- VIEW 4: PSI 漂移监控与时间切分 -->
    <section class="view-section" id="view-monitoring" style="margin-top:16px;">
      <div class="grid-57">
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">评分分布 PSI 总体对照与告警线</div>
              <div class="card-subtitle">主口径：验证集 vs 测试集（样本外）；参考线 0.10 轻微漂移 / 0.25 显著漂移</div>
            </div>
            <span class="badge badge-sage" id="psiStatusBadge">稳定</span>
          </div>
          <div class="chart-box" id="chartPsiOverview"></div>
          <div class="note-box sage" id="psiExplainNote"></div>
        </div>

        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">十分位分箱占比与单箱 PSI 贡献</div>
              <div class="card-subtitle" id="psiBinSubtitle"></div>
            </div>
            <div class="seg-group" id="psiModeToggle">
              <button class="seg-btn active" data-mode="val_vs_test" type="button">验证 vs 测试 (0.0076)</button>
              <button class="seg-btn" data-mode="train_vs_test" type="button">训练 vs 测试 (0.0950)</button>
            </div>
          </div>
          <div class="chart-box" id="chartPsiBins"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">时间外三段切分结构（0–70% / 70–85% / 85–100%）</div>
            <div class="card-subtitle">按唯一 Time 升序切分，强制同一秒全部记录归入同一数据段，杜绝时间穿越泄漏</div>
          </div>
          <span class="badge badge-steel">同秒不拆 · 跨度 172,792s</span>
        </div>
        <div class="grid-3" id="splitCardsGrid"></div>
        <div class="chart-box-sm" id="chartSplitProfile"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">方法论口径与已知局限说明</div>
            <div class="card-subtitle">严格界定离线回测与线上实时风控边界，便于审阅模型与策略适用范围</div>
          </div>
          <span class="badge badge-copper">审慎披露</span>
        </div>
        <ul class="limitation-list" id="limitationsList"></ul>
      </div>
    </section>
  </main>

  <footer class="desk-footer" id="deskFooter"></footer>

  <script id="portal-data" type="application/json">__PORTAL_DATA__</script>
  <script>
    (function () {
      "use strict";

      var DATA = JSON.parse(document.getElementById("portal-data").textContent);

      var COLORS = {
        canvas: "#111114",
        masthead: "#0E0E11",
        card: "#18181D",
        panel: "#1F1F26",
        border: "#2A2A32",
        gridLine: "rgba(161, 161, 170, 0.12)",
        axisLine: "#3F3F46",
        text: "#F4F4F5",
        textSec: "#D4D4D8",
        textMuted: "#A1A1AA",
        copper: "#D97706",
        amber: "#F59E0B",
        amberSoft: "#FCD34D",
        steel: "#60A5FA",
        steelDeep: "#3B82F6",
        crimson: "#EF4444",
        crimsonSoft: "#FCA5A5",
        sage: "#34D399",
        sageSoft: "#6EE7B7",
        grayBar: "#52525B",
        grayBarSoft: "#71717A"
      };

      var VIEW_META = {
        overview: {
          title: "数据画像与风险概览",
          desc: "基于 ULB 信用卡交易汇总产物，展示全量规模、36 小时欺诈波动、金额结构及 PostgreSQL 数据质量"
        },
        models: {
          title: "模型评估与特征解释",
          desc: "逻辑回归与 XGBoost 验证择优、冻结测试混淆矩阵、Top-15 特征贡献与时间块 Bootstrap 置信区间"
        },
        policy: {
          title: "双阈值决策与成本模拟",
          desc: "2% 复核上限下的三层动作复盘、离线成本拆解、3×3 参数敏感性矩阵及 157 条工单队列检索"
        },
        monitoring: {
          title: "PSI 漂移监控与时间切分",
          desc: "样本外十分位评分 PSI 漂移检验、0–70% / 70–85% / 85–100% 同秒不拆时间切分与局限说明"
        }
      };

      var state = {
        activeView: "overview",
        amountMode: "share",
        featureMode: "xgb",
        sensMode: "reduction",
        psiMode: "val_vs_test",
        queueAction: "ALL",
        queueSearch: "",
        queueSort: "rank",
        queueMinAmt: 0,
        queuePage: 1,
        queuePageSize: 15,
        echartsReady: false
      };

      var charts = {};

      /* ---------- Formatting Helpers ---------- */
      function fmtInt(v) {
        return Number(v).toLocaleString("en-US");
      }

      function fmtFixed(v, d) {
        return Number(v).toLocaleString("en-US", {
          minimumFractionDigits: d,
          maximumFractionDigits: d
        });
      }

      function fmtPct(v, d) {
        return fmtFixed(Number(v) * 100, d) + "%";
      }

      function fmtSigned(v, d) {
        var n = Number(v);
        var sign = n > 0 ? "+" : "";
        return sign + fmtFixed(n, d);
      }

      function escapeHtml(str) {
        return String(str)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;");
      }

      function baseTooltip(trigger) {
        return {
          trigger: trigger || "axis",
          confine: true,
          backgroundColor: "rgba(14, 14, 17, 0.97)",
          borderColor: "#3F3F46",
          borderWidth: 1,
          padding: [9, 13],
          extraCssText: "box-shadow:0 8px 24px rgba(0,0,0,0.48);border-radius:6px;",
          textStyle: {
            color: COLORS.text,
            fontSize: 12,
            fontFamily: "Inter, PingFang SC, Microsoft YaHei, sans-serif"
          }
        };
      }

      function baseLegend(extra) {
        var cfg = {
          bottom: 4,
          left: "center",
          itemWidth: 12,
          itemHeight: 8,
          itemGap: 18,
          textStyle: {
            color: COLORS.textSec,
            fontSize: 11.5
          }
        };
        if (extra) {
          Object.keys(extra).forEach(function (k) {
            cfg[k] = extra[k];
          });
        }
        return cfg;
      }

      function getChart(domId) {
        if (!state.echartsReady || typeof window.echarts === "undefined") {
          return null;
        }
        var el = document.getElementById(domId);
        if (!el) return null;
        if (!charts[domId]) {
          charts[domId] = window.echarts.init(el, null, { renderer: "canvas" });
        }
        return charts[domId];
      }

      function resizeVisibleCharts() {
        Object.keys(charts).forEach(function (id) {
          var el = document.getElementById(id);
          if (el && el.offsetParent !== null) {
            charts[id].resize();
          }
        });
      }

      /* ---------- Top Command Chrome ---------- */
      function renderChrome() {
        var m = DATA.meta;
        var pol = DATA.policy;
        var sq = DATA.overview.sql_quality;
        var genDate = m.generated_at ? m.generated_at.slice(0, 10) : "—";
        var pgShort = sq.backend === "PostgreSQL" ? "PG 原生整行去重" : (sq.backend + " 原生整行去重");

        document.getElementById("mastheadReadouts").innerHTML = [
          '<span class="readout-chip copper"><span class="dot" style="background:' + COLORS.amber + ';"></span>复核阈值 <strong>' + fmtFixed(pol.val_policy.review_threshold, 4) + "</strong></span>",
          '<span class="readout-chip crimson"><span class="dot" style="background:' + COLORS.crimson + ';"></span>拦截阈值 <strong>' + fmtFixed(pol.val_policy.block_threshold, 4) + "</strong></span>",
          '<span class="readout-chip sage"><span class="dot" style="background:' + COLORS.sage + ';"></span>PSI <strong>' + fmtFixed(DATA.monitoring.val_vs_test.psi, 4) + "</strong></span>",
          '<span class="readout-chip steel"><span class="dot" style="background:' + COLORS.steel + ';"></span><strong>' + escapeHtml(pgShort) + "</strong></span>"
        ].join("");

        document.getElementById("railMeta").innerHTML = [
          "<span>MODEL <strong>" + escapeHtml(m.selected_model) + " · " + m.trees + "T</strong></span>",
          "<span>SHA256 <strong>" + escapeHtml(m.data_sha256_prefix) + "</strong></span>"
        ].join("");

        document.getElementById("viewMetaStrip").innerHTML = [
          '<span class="meta-tag">数据源 <strong>' + escapeHtml(m.source) + "</strong></span>",
          '<span class="meta-tag">生成日期 <strong>' + escapeHtml(genDate) + "</strong></span>",
          '<span class="meta-tag">指纹 <strong>' + escapeHtml(m.data_sha256_prefix) + "</strong></span>"
        ].join("");

        document.getElementById("deskFooter").innerHTML = [
          "<span>RISK DESK · " + escapeHtml(m.source) + " · 离线汇总产物静态门户（不含逐笔明细）</span>",
          "<span>" + escapeHtml(m.selected_model) + " (" + m.trees + " trees, seed=" + m.seed + ") · 生成日期 " + escapeHtml(genDate) + " · SHA256 " + escapeHtml(m.data_sha256_prefix) + "</span>"
        ].join("");
      }

      /* ---------- View 1 DOM ---------- */
      function renderOverviewDom() {
        var ov = DATA.overview;
        var tm = DATA.models.test_metrics;
        var tc = DATA.policy.test_cost;
        var bs = DATA.models.bootstrap;
        var psi = DATA.monitoring.val_vs_test.psi;
        var fraudRatio = ov.total_fraud / ov.total_tx;
        var costDrop = -tc.cost_change;

        var kpis = [
          {
            label: "全量交易笔数",
            tag: "48h 跨度",
            color: COLORS.steel,
            value: fmtInt(ov.total_tx),
            sub: "训练集 " + fmtInt(ov.sql_quality.train_tx) + " · 缺失值 " + fmtInt(ov.sql_quality.missing_total)
          },
          {
            label: "欺诈交易笔数",
            tag: fmtPct(fraudRatio, 3),
            color: COLORS.crimson,
            value: fmtInt(ov.total_fraud),
            sub: "训练 " + ov.splits[0].fraud + " / 验证 " + ov.splits[1].fraud + " / 测试 " + ov.splits[2].fraud
          },
          {
            label: "测试平均精确率 AP",
            tag: "XGBoost",
            color: COLORS.copper,
            value: fmtFixed(tm.ap, 4),
            sub: "95% CI [" + fmtFixed(bs.pr_auc_ci[0], 4) + ", " + fmtFixed(bs.pr_auc_ci[1], 4) + "]"
          },
          {
            label: "测试 ROC-AUC",
            tag: "时间外",
            color: COLORS.steel,
            value: fmtFixed(tm.roc_auc, 4),
            sub: "测试集 " + fmtInt(ov.splits[2].count) + " 笔（同秒不拆）"
          },
          {
            label: "模拟成本降幅",
            tag: "离线假设",
            color: COLORS.sage,
            value: fmtPct(costDrop, 2),
            sub: fmtFixed(tc.baseline_cost, 2) + " → " + fmtFixed(tc.cost, 2) + "（CI " + fmtPct(bs.cost_reduction_ci[0], 1) + "–" + fmtPct(bs.cost_reduction_ci[1], 1) + "）"
          },
          {
            label: "样本外评分 PSI",
            tag: DATA.monitoring.val_vs_test.status,
            color: COLORS.sage,
            value: fmtFixed(psi, 4),
            sub: "验证 vs 测试（< 0.10 稳定）；训练对照 " + fmtFixed(DATA.monitoring.train_vs_test.psi, 4)
          }
        ];

        document.getElementById("kpiGrid").innerHTML = kpis.map(function (k) {
          return (
            '<div class="kpi-card" style="--accent-color:' + k.color + ';">' +
              '<div class="kpi-label"><span>' + escapeHtml(k.label) + '</span><span class="kpi-tag" style="color:' + k.color + ';">' + escapeHtml(k.tag) + "</span></div>" +
              '<div class="kpi-value">' + escapeHtml(k.value) + "</div>" +
              '<div class="kpi-sub">' + escapeHtml(k.sub) + "</div>" +
            "</div>"
          );
        }).join("");

        var hr = ov.hour_rule;
        var sumHourTx = ov.hour_profile.reduce(function (acc, item) { return acc + item.tx_count; }, 0);
        document.getElementById("hourSubtitle").textContent =
          "覆盖第 0–35 相对小时共 " + fmtInt(sumHourTx) + " 笔；第 " + hr["末小时"] + " 末小时仅覆盖 " +
          fmtInt(hr["末小时覆盖秒数"]) + " 秒（不足 30 分钟），已按画像口径剔除";

        var qRows = ov.amount_quantiles.map(function (q) {
          var badge = q.label === "欺诈" ? '<span class="badge badge-crimson">欺诈</span>' : '<span class="badge badge-steel">正常</span>';
          return (
            "<tr>" +
              "<td>" + badge + "</td>" +
              '<td class="num">' + fmtInt(q.count) + "</td>" +
              '<td class="num">' + fmtFixed(q.mean, 2) + "</td>" +
              '<td class="num">' + fmtFixed(q.p25, 2) + "</td>" +
              '<td class="num">' + fmtFixed(q.median, 2) + "</td>" +
              '<td class="num">' + fmtFixed(q.p75, 2) + "</td>" +
              '<td class="num">' + fmtFixed(q.p90, 2) + "</td>" +
            "</tr>"
          );
        }).join("");
        document.getElementById("amountQuantileTable").innerHTML =
          '<table><thead><tr><th>标签</th><th class="num">笔数</th><th class="num">均值</th><th class="num">P25</th><th class="num">中位数</th><th class="num">P75</th><th class="num">P90</th></tr></thead><tbody>' +
          qRows + "</tbody></table>";

        var sq = ov.sql_quality;
        document.getElementById("pgBackendBadge").textContent = sq.backend + " · 整行去重";
        var pgCards = [
          {
            label: "训练段入库笔数",
            val: fmtInt(sq.train_tx),
            note: "欺诈 " + fmtInt(sq.train_fraud) + " 笔（" + fmtPct(sq.train_fraud_rate, 4) + "）"
          },
          {
            label: "全列缺失值总数",
            val: fmtInt(sq.missing_total),
            note: "Time: " + sq.missing_keys.Time + " / Amount: " + sq.missing_keys.Amount + " / Class: " + sq.missing_keys.Class
          },
          {
            label: "原生整行重复 (GROUP BY t)",
            val: fmtInt(sq.exact_dup_rows),
            note: "占训练段 " + fmtPct(sq.exact_dup_rows / sq.train_tx, 3) + "（全字段完全一致）"
          },
          {
            label: "三列键重复行数",
            val: fmtInt(sq.key3_dup_rows),
            note: "Time + Amount + Class 组合重复"
          }
        ];
        document.getElementById("pgQualityGrid").innerHTML = pgCards.map(function (c) {
          return (
            '<div class="mini-stat">' +
              '<div class="mini-stat-label">' + escapeHtml(c.label) + "</div>" +
              '<div class="mini-stat-val">' + escapeHtml(c.val) + "</div>" +
              '<div class="mini-stat-note">' + escapeHtml(c.note) + "</div>" +
            "</div>"
          );
        }).join("");

        document.getElementById("pgRuleNote").innerHTML =
          "<strong>执行口径：</strong>通过 PostgreSQL <code>COPY FROM STDIN</code> 导入事务级临时表（提交后自动销毁），使用 <code>COUNT(*) FILTER (WHERE ...)</code> 与原生整行 <code>GROUP BY t</code> 精确校验重复与缺失，杜绝验证/测试段信息泄漏。";

        var rbRows = ov.risk_bands.map(function (b) {
          var cls = b.action === "拦截" ? "badge-crimson" : (b.action === "复核" ? "badge-copper" : "badge-sage");
          return (
            "<tr>" +
              '<td class="mono">' + escapeHtml(b.band) + "</td>" +
              '<td><span class="badge ' + cls + '">' + escapeHtml(b.action) + "</span></td>" +
              '<td class="num">' + fmtInt(b.count) + "</td>" +
              '<td class="num">' + fmtPct(b.share, 3) + "</td>" +
            "</tr>"
          );
        }).join("");
        document.getElementById("riskBandTable").innerHTML =
          '<table><thead><tr><th>风险评分区间</th><th>处置动作</th><th class="num">笔数</th><th class="num">测试占比</th></tr></thead><tbody>' +
          rbRows + "</tbody></table>";
      }

      /* ---------- View 2 DOM ---------- */
      function renderModelsDom() {
        var md = DATA.models;
        var tm = md.test_metrics;
        var ea = md.error_analysis;
        var bs = md.bootstrap;

        document.getElementById("cmSubtitle").textContent =
          "冻结复核阈值 " + fmtFixed(DATA.policy.val_policy.review_threshold, 4) +
          " 作为告警线（含复核与拦截，" + fmtInt(DATA.overview.splits[2].count) + " 笔）";

        var cmCells = [
          { cls: "tp", code: "TP · 真阳性", val: fmtInt(tm.tp), desc: "命中欺诈（召回率 " + fmtPct(tm.recall, 2) + "）" },
          { cls: "fn", code: "FN · 假阴性", val: fmtInt(tm.fn), desc: "漏判欺诈（金额合计 " + fmtFixed(ea.fn_amount_sum, 2) + "）" },
          { cls: "fp", code: "FP · 假阳性", val: fmtInt(tm.fp), desc: "正常误报（精确率 " + fmtPct(tm.precision, 2) + "）" },
          { cls: "tn", code: "TN · 真阴性", val: fmtInt(tm.tn), desc: "正确放行正常交易" }
        ];
        document.getElementById("confusionMatrixGrid").innerHTML = cmCells.map(function (c) {
          return (
            '<div class="cm-cell ' + c.cls + '">' +
              '<div class="cm-head"><span>' + escapeHtml(c.code) + "</span></div>" +
              '<div class="cm-val">' + escapeHtml(c.val) + "</div>" +
              '<div class="cm-desc">' + escapeHtml(c.desc) + "</div>" +
            "</div>"
          );
        }).join("");

        document.getElementById("errorAnalysisNote").innerHTML =
          "<strong>误差集中度拆解：</strong>12 笔漏判产生直接漏放损失 <strong>" + fmtFixed(ea.fn_direct_loss, 2) +
          "</strong>，其中金额最大的前 3 笔（1,096.99 / 634.30 / 357.95）占比高达 <strong>" + fmtPct(ea.top3_loss_share, 2) +
          "</strong>；115 笔误报工单涉及交易金额合计 " + fmtFixed(ea.fp_amount_sum, 2) + "。";

        var dedupMap = {};
        md.dedup.model_compare.forEach(function (item) {
          dedupMap[item.model] = item;
        });

        var modelRows = md.comparison.map(function (item) {
          var isXgb = item.model.toLowerCase() === "xgboost";
          var d = dedupMap[item.model];
          var label = isXgb ? "XGBoost（胜出冻结）" : "Logistic Regression（对照）";
          return (
            '<tr class="' + (isXgb ? "row-highlight" : "") + '">' +
              "<td><strong>" + escapeHtml(label) + "</strong></td>" +
              '<td class="num">' + fmtFixed(item.val_pr_auc, 4) + "</td>" +
              '<td class="num">' + fmtFixed(item.val_roc_auc, 4) + "</td>" +
              '<td class="num">' + (d ? fmtFixed(d.orig_test_pr, 4) : "—") + "</td>" +
              '<td class="num">' + (d ? fmtSigned(d.test_delta, 4) : "—") + "</td>" +
              '<td class="num">' + (isXgb ? fmtFixed(tm.roc_auc, 4) : "—") + "</td>" +
              '<td class="num">' + (isXgb ? fmtPct(tm.precision, 2) : "—") + "</td>" +
              '<td class="num">' + (isXgb ? fmtPct(tm.recall, 2) : "—") + "</td>" +
              '<td class="num">' + (isXgb ? fmtFixed(tm.f1, 4) : "—") + "</td>" +
            "</tr>"
          );
        }).join("");

        document.getElementById("modelMetricsTable").innerHTML =
          '<table><thead><tr>' +
          '<th>模型</th><th class="num">验证 PR-AUC</th><th class="num">验证 ROC-AUC</th>' +
          '<th class="num">测试 AP / PR-AUC</th><th class="num">训练去重测试变化</th>' +
          '<th class="num">测试 ROC-AUC</th><th class="num">测试 Precision</th>' +
          '<th class="num">测试 Recall</th><th class="num">测试 F1</th>' +
          "</tr></thead><tbody>" + modelRows + "</tbody></table>";

        document.getElementById("bootstrapSubtitle").textContent =
          bs.method + "：" + bs.n_resamples + " 次 · " + bs.block_seconds + "s 分块（" +
          bs.non_empty_blocks + " 个非空块）· 复核上限 " + fmtPct(bs.review_capacity, 0);

        document.getElementById("bootstrapStatsGrid").innerHTML = [
          {
            label: "测试 PR-AUC 95% CI",
            val: "[" + fmtFixed(bs.pr_auc_ci[0], 4) + ", " + fmtFixed(bs.pr_auc_ci[1], 4) + "]",
            note: "点估计 " + fmtFixed(tm.ap, 4) + " · 区间宽 " + fmtFixed(bs.pr_auc_ci[1] - bs.pr_auc_ci[0], 4)
          },
          {
            label: "成本降幅 95% CI",
            val: "[" + fmtPct(bs.cost_reduction_ci[0], 2) + ", " + fmtPct(bs.cost_reduction_ci[1], 2) + "]",
            note: "点估计 " + fmtPct(-DATA.policy.test_cost.cost_change, 2) + " · 单类重抽 " + bs.single_class_retries + " 次"
          }
        ].map(function (c) {
          return (
            '<div class="mini-stat">' +
              '<div class="mini-stat-label">' + escapeHtml(c.label) + "</div>" +
              '<div class="mini-stat-val" style="font-size:14.5px;">' + escapeHtml(c.val) + "</div>" +
              '<div class="mini-stat-note">' + escapeHtml(c.note) + "</div>" +
            "</div>"
          );
        }).join("");

        /* Full-width Dedup Sensitivity Table with unclipped 工单 & 误报工单 columns */
        var evalRows = []
          .concat(md.dedup.val_eval.map(function (r) { return Object.assign({ seg: "验证集" }, r); }))
          .concat(md.dedup.test_eval.map(function (r) { return Object.assign({ seg: "测试集" }, r); }))
          .map(function (r) {
            var segBadge = r.seg === "测试集"
              ? '<span class="badge badge-sage">测试集</span>'
              : '<span class="badge badge-steel">验证集</span>';
            var isOrig = r.mode === "原始";
            return (
              '<tr class="' + (isOrig ? "row-highlight" : "") + '">' +
                "<td>" + segBadge + "</td>" +
                "<td><strong>" + escapeHtml(r.mode) + "</strong></td>" +
                '<td class="num">' + fmtInt(r.removed) + "</td>" +
                '<td class="num">' + fmtInt(r.count) + "</td>" +
                '<td class="num">' + fmtInt(r.fraud) + "</td>" +
                '<td class="num">' + fmtFixed(r.pr_auc, 4) + "</td>" +
                '<td class="num">' + fmtFixed(r.cost, 2) + "</td>" +
                '<td class="num" style="color:var(--text-primary);font-weight:600;">' + fmtInt(r.alerts) + "</td>" +
                '<td class="num">' + fmtInt(r.fp_alerts) + "</td>" +
              "</tr>"
            );
          }).join("");

        document.getElementById("dedupEvalTable").innerHTML =
          '<table><thead><tr>' +
          '<th>数据段</th><th>去重口径</th><th class="num">剔除笔数</th><th class="num">评估笔数</th>' +
          '<th class="num">欺诈笔数</th><th class="num">PR-AUC</th><th class="num">模拟成本</th>' +
          '<th class="num">工单笔数</th><th class="num">误报工单</th>' +
          "</tr></thead><tbody>" + evalRows + "</tbody></table>";
      }

      /* ---------- View 3 DOM ---------- */
      function renderPolicyDom() {
        var pol = DATA.policy;
        var vp = pol.val_policy;
        var tc = pol.test_cost;
        var asmp = pol.assumptions;
        var capUsage = tc.review_rate / asmp.review_capacity;

        document.getElementById("costDropBadge").textContent = "测试降本 " + fmtPct(-tc.cost_change, 2);

        var summaryCards = [
          {
            label: "冻结复核阈值 / 拦截阈值",
            val: fmtFixed(vp.review_threshold, 4) + " / " + fmtFixed(vp.block_threshold, 4),
            note: "验证集顶部加密网格搜索，测试期冻结"
          },
          {
            label: "测试集复核容量占用",
            val: fmtPct(tc.review_rate, 3),
            note: fmtInt(tc.review_count) + " 笔复核 · 占 2.00% 上限的 " + fmtPct(capUsage, 1) + "（未超容）"
          },
          {
            label: "测试冻结策略模拟成本",
            val: fmtFixed(tc.cost, 2),
            note: "较全放行 " + fmtFixed(tc.baseline_cost, 2) + " 下降 " + fmtPct(-tc.cost_change, 2)
          },
          {
            label: "离线成本参数假设",
            val: asmp.fraud_loss_mult + "× / " + fmtFixed(asmp.fp_cost, 1) + " / " + fmtFixed(asmp.review_fee, 1),
            note: "赔付倍率 / 误拦成本 / 人工复核费（复核召回 " + fmtPct(asmp.review_recall, 0) + "）"
          }
        ];

        document.getElementById("policySummaryGrid").innerHTML = summaryCards.map(function (c) {
          return (
            '<div class="mini-stat">' +
              '<div class="mini-stat-label">' + escapeHtml(c.label) + "</div>" +
              '<div class="mini-stat-val" style="font-size:16.5px;">' + escapeHtml(c.val) + "</div>" +
              '<div class="mini-stat-note">' + escapeHtml(c.note) + "</div>" +
            "</div>"
          );
        }).join("");

        var totalTest = DATA.overview.splits[2].count;
        var tierRows = pol.tiers.map(function (t) {
          var cls = t.action === "拦截" ? "badge-crimson" : (t.action === "复核" ? "badge-copper" : "badge-sage");
          var contribStyle = t.saving_contrib > 0
            ? "color:#6EE7B7;font-weight:600;"
            : (t.saving_contrib < 0 ? "color:#FCA5A5;font-weight:600;" : "");
          return (
            "<tr>" +
              '<td><span class="badge ' + cls + '">' + escapeHtml(t.action) + "</span></td>" +
              '<td class="num">' + fmtInt(t.count) + " (" + fmtPct(t.count / totalTest, 3) + ")</td>" +
              '<td class="num">' + fmtInt(t.actual_fraud) + "</td>" +
              '<td class="num">' + fmtPct(t.hit_rate, 3) + "</td>" +
              '<td class="num">' + fmtFixed(t.tier_cost, 2) + "</td>" +
              '<td class="num" style="' + contribStyle + '">' + fmtSigned(t.saving_contrib, 2) + "</td>" +
            "</tr>"
          );
        }).join("");

        document.getElementById("tierDetailTable").innerHTML =
          '<table><thead><tr><th>处置动作</th><th class="num">笔数 (占比)</th><th class="num">实际欺诈</th><th class="num">命中率</th><th class="num">分层成本</th><th class="num">减损贡献</th></tr></thead><tbody>' +
          tierRows + "</tbody></table>";

        var blockTier = pol.tiers.find(function (t) { return t.action === "拦截"; });
        var revTier = pol.tiers.find(function (t) { return t.action === "复核"; });
        document.getElementById("policyCostNote").innerHTML =
          "<strong>三层成本归因：</strong>测试集整体降本 <strong>" + fmtPct(-tc.cost_change, 2) +
          "</strong>（节约 " + fmtFixed(tc.baseline_cost - tc.cost, 2) +
          "），其中拦截层 " + fmtInt(blockTier.count) + " 笔命中 " + fmtInt(blockTier.actual_fraud) +
          " 笔欺诈（命中率 " + fmtPct(blockTier.hit_rate, 2) + "，净减损 <strong>" + fmtSigned(blockTier.saving_contrib, 2) +
          "</strong>）贡献核心收益；复核层 " + fmtInt(revTier.count) + " 笔仅捕获 " + fmtInt(revTier.actual_fraud) +
          " 笔欺诈，叠加人工复核费 " + fmtFixed(tc.review_cost, 2) + " 后净贡献 <strong>" + fmtSigned(revTier.saving_contrib, 2) + "</strong>。";

        var totalQ = pol.alert_queue.length;
        var blockQ = pol.alert_queue.filter(function (r) { return r.action === "拦截"; }).length;
        var revQ = totalQ - blockQ;
        var filterBtns = document.querySelectorAll("#queueActionFilter .seg-btn");
        if (filterBtns.length === 3) {
          filterBtns[0].textContent = "全部 (" + totalQ + ")";
          filterBtns[1].textContent = "拦截 (" + blockQ + ")";
          filterBtns[2].textContent = "复核 (" + revQ + ")";
        }

        document.getElementById("missedCaseSubtitle").textContent =
          "测试集 12 笔漏判中金额最高的前 10 笔；Top-3 占直接漏放损失 " + fmtPct(DATA.models.error_analysis.top3_loss_share, 2);

        var mcRows = pol.missed_cases.map(function (c, idx) {
          return (
            '<tr class="' + (idx < 3 ? "row-highlight" : "") + '">' +
              '<td class="num">' + (idx + 1) + "</td>" +
              '<td class="num mono">' + fmtFixed(c.time, 0) + "</td>" +
              '<td class="num" style="color:#FCA5A5;font-weight:600;">' + fmtFixed(c.amount, 2) + "</td>" +
              '<td class="num mono">' + fmtFixed(c.score, 6) + "</td>" +
            "</tr>"
          );
        }).join("");

        document.getElementById("missedCasesTable").innerHTML =
          '<table><thead><tr><th class="num">#</th><th class="num">相对时间 (s)</th><th class="num">交易金额</th><th class="num">模型评分</th></tr></thead><tbody>' +
          mcRows + "</tbody></table>";

        renderAlertQueueTable();
      }

      function getFilteredQueue() {
        var q = DATA.policy.alert_queue.slice();
        var kw = state.queueSearch.trim().toLowerCase();
        var minAmt = Number(state.queueMinAmt) || 0;

        q = q.filter(function (row) {
          if (state.queueAction !== "ALL" && row.action !== state.queueAction) {
            return false;
          }
          if (row.amount < minAmt) {
            return false;
          }
          if (kw) {
            var hay = (row.rank + " " + row.time + " " + row.amount + " " + row.action).toLowerCase();
            if (hay.indexOf(kw) === -1) return false;
          }
          return true;
        });

        q.sort(function (a, b) {
          if (state.queueSort === "score_desc") return b.score - a.score;
          if (state.queueSort === "amount_desc") return b.amount - a.amount;
          if (state.queueSort === "time_asc") return a.time - b.time;
          return a.rank - b.rank;
        });
        return q;
      }

      function renderAlertQueueTable() {
        var rows = getFilteredQueue();
        var total = rows.length;
        var totalPages = Math.max(1, Math.ceil(total / state.queuePageSize));
        if (state.queuePage > totalPages) state.queuePage = totalPages;

        var start = (state.queuePage - 1) * state.queuePageSize;
        var pageRows = rows.slice(start, start + state.queuePageSize);

        var blockCnt = rows.filter(function (r) { return r.action === "拦截"; }).length;
        var revCnt = total - blockCnt;
        var amtSum = rows.reduce(function (s, r) { return s + r.amount; }, 0);

        document.getElementById("queueMatchStats").textContent =
          "匹配 " + fmtInt(total) + " 条（拦截 " + blockCnt + " / 复核 " + revCnt + "）· 金额合计 " + fmtFixed(amtSum, 2);

        if (pageRows.length === 0) {
          document.getElementById("queueTableBody").innerHTML =
            '<tr><td colspan="5" style="text-align:center;padding:24px;color:var(--text-muted);">当前筛选条件下无匹配工单</td></tr>';
        } else {
          document.getElementById("queueTableBody").innerHTML = pageRows.map(function (r) {
            var isBlock = r.action === "拦截";
            var badge = isBlock ? '<span class="badge badge-crimson">拦截</span>' : '<span class="badge badge-copper">复核</span>';
            var barColor = isBlock ? COLORS.crimson : COLORS.copper;
            var pct = Math.max(2, Math.min(100, r.score * 100));
            return (
              "<tr>" +
                '<td class="num mono">#' + fmtInt(r.rank) + "</td>" +
                "<td>" + badge + "</td>" +
                '<td class="num mono">' + fmtFixed(r.time, 0) + "</td>" +
                '<td class="num">' + fmtFixed(r.amount, 2) + "</td>" +
                '<td class="num">' +
                  '<span class="score-bar-wrap">' +
                    '<span class="score-bar-track"><span class="score-bar-fill" style="width:' + pct.toFixed(1) + "%;background:" + barColor + ';"></span></span>' +
                    '<span class="mono">' + fmtFixed(r.score, 6) + "</span>" +
                  "</span>" +
                "</td>" +
              "</tr>"
            );
          }).join("");
        }

        document.getElementById("queuePageInfo").textContent =
          "第 " + state.queuePage + " / " + totalPages + " 页（每页 " + state.queuePageSize + " 条）";
        document.getElementById("queuePrevBtn").disabled = state.queuePage <= 1;
        document.getElementById("queueNextBtn").disabled = state.queuePage >= totalPages;
      }

      function exportFilteredQueueCsv() {
        var rows = getFilteredQueue();
        var lines = ["优先级序号,Time,Amount,风险评分,处置动作"];
        rows.forEach(function (r) {
          lines.push([r.rank, r.time, r.amount, r.score, r.action].join(","));
        });
        var blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
        var url = URL.createObjectURL(blob);
        var a = document.createElement("a");
        a.href = url;
        a.download = "alert_queue_filtered.csv";
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
      }

      /* ---------- View 4 DOM ---------- */
      function renderMonitoringDom() {
        var mon = DATA.monitoring;
        var splits = DATA.overview.splits;
        var totalTx = DATA.overview.total_tx;

        document.getElementById("psiStatusBadge").textContent = "主口径：" + mon.val_vs_test.status + " (" + fmtFixed(mon.val_vs_test.psi, 4) + ")";
        var psiBtns = document.querySelectorAll("#psiModeToggle .seg-btn");
        if (psiBtns.length === 2) {
          psiBtns[0].textContent = "验证 vs 测试 (" + fmtFixed(mon.val_vs_test.psi, 4) + ")";
          psiBtns[1].textContent = "训练 vs 测试 (" + fmtFixed(mon.train_vs_test.psi, 4) + ")";
        }
        document.getElementById("psiExplainNote").innerHTML =
          "<strong>口径说明：</strong>" + escapeHtml(mon.note) +
          " 当前验证 vs 测试 PSI = <strong>" + fmtFixed(mon.val_vs_test.psi, 4) +
          "</strong>（远低于 0.10 警戒线），训练 vs 测试对照 PSI = <strong>" + fmtFixed(mon.train_vs_test.psi, 4) + "</strong>。";

        var segMeta = [
          {
            ratio: "0%–70%",
            color: COLORS.steel,
            role: "PostgreSQL 全列画像、StandardScaler 拟合、逻辑回归与 XGBoost 训练"
          },
          {
            ratio: "70%–85%",
            color: COLORS.copper,
            role: "按 PR-AUC 选定主模型，并在 2% 复核容量下用尾部加密网格搜索双阈值"
          },
          {
            ratio: "85%–100%",
            color: COLORS.sage,
            role: "冻结模型与阈值执行独立评估、三层复盘、时间块 Bootstrap 与样本外 PSI 校验"
          }
        ];

        document.getElementById("splitCardsGrid").innerHTML = splits.map(function (s, idx) {
          var meta = segMeta[idx];
          var fr = s.fraud / s.count;
          var hours = (s.end_sec - s.start_sec) / 3600;
          return (
            '<div class="split-card" style="--seg-color:' + meta.color + ';">' +
              '<div style="display:flex;justify-content:space-between;align-items:center;">' +
                '<strong style="font-size:14px;color:var(--text-primary);">' + escapeHtml(s.segment) + "</strong>" +
                '<span class="badge" style="color:' + meta.color + ";border:1px solid " + meta.color + ';background:rgba(255,255,255,0.03);">' + meta.ratio + "</span>" +
              "</div>" +
              '<div class="num mono" style="font-size:20px;font-weight:700;color:var(--text-primary);">' + fmtInt(s.count) + ' <span style="font-family:var(--font-sans);font-size:11.5px;font-weight:400;color:var(--text-muted);">笔 (' + fmtPct(s.count / totalTx, 1) + ")</span></div>" +
              '<div style="font-size:11.5px;color:var(--text-secondary);">欺诈 <strong>' + fmtInt(s.fraud) + "</strong> 笔（" + fmtPct(fr, 4) + "）· 跨度 " + fmtInt(s.start_sec) + "–" + fmtInt(s.end_sec) + "s（约 " + fmtFixed(hours, 1) + "h）</div>" +
              '<div style="font-size:11.5px;color:var(--text-muted);line-height:1.5;">' + escapeHtml(meta.role) + "</div>" +
            "</div>"
          );
        }).join("");

        var bs = DATA.models.bootstrap;
        var blockTier = DATA.policy.tiers.find(function (t) { return t.action === "拦截"; });
        var revTier = DATA.policy.tiers.find(function (t) { return t.action === "复核"; });
        var limitations = [
          {
            title: "1. 短时间跨度与小正样本置信区间偏宽",
            body: "数据仅覆盖约 48 小时，测试集仅 " + fmtInt(splits[2].fraud) + " 笔欺诈。" + fmtInt(bs.n_resamples) +
              " 次时间块 Bootstrap 得到的 AP 95% CI 为 [" + fmtFixed(bs.pr_auc_ci[0], 4) + ", " + fmtFixed(bs.pr_auc_ci[1], 4) +
              "]、成本降幅区间为 [" + fmtPct(bs.cost_reduction_ci[0], 2) + ", " + fmtPct(bs.cost_reduction_ci[1], 2) +
              "]，不足以直接推断跨周或跨月稳定性。"
          },
          {
            title: "2. 验证集复用带来的轻度多重比较效应",
            body: "70%–85% 验证段同时用于比较逻辑回归/XGBoost 与网格搜索双阈值，存在一定多重比较乐观偏差，上线前需使用独立长周期滚动窗复核。"
          },
          {
            title: "3. 复核层命中率偏低与收益结构集中",
            body: "测试集复核层 " + fmtInt(revTier.count) + " 笔仅命中 " + fmtInt(revTier.actual_fraud) + " 笔欺诈（" +
              fmtPct(revTier.hit_rate, 3) + "，净贡献 " + fmtSigned(revTier.saving_contrib, 2) + "），整体 " +
              fmtPct(-DATA.policy.test_cost.cost_change, 2) + " 成本降幅高度依赖拦截层（" + fmtInt(blockTier.count) +
              " 笔命中 " + fmtInt(blockTier.actual_fraud) + " 笔，" + fmtSigned(blockTier.saving_contrib, 2) + "）及离线赔付参数假设。"
          },
          {
            title: "4. 类别加权分数不等同于校准概率",
            body: "模型训练采用类别加权处理极端不平衡，输出风险评分适用于排序与阈值切分，并非校准后的真实欺诈后验概率。"
          },
          {
            title: "5. 匿名主成分限制业务归因",
            body: "V1–V28 均来自 ULB 脱敏后的 PCA 主成分，特征重要性仅反映统计贡献，无法推导商户类型、设备指纹或地理行为等业务成因。"
          },
          {
            title: "6. 离线模拟与线上实时链路边界",
            body: "当前门户呈现的是离线批量打分与成本回测结果，不含线上实时拦截延迟、账龄（Vintage）、拒绝推断（Reject Inference）及实时滑窗聚合特征。"
          }
        ];

        document.getElementById("limitationsList").innerHTML = limitations.map(function (item) {
          return '<li class="limitation-item"><strong>' + escapeHtml(item.title) + "</strong>" + escapeHtml(item.body) + "</li>";
        }).join("");
      }

      /* ---------- ECharts Renderers (Graphite & Copper Palette + Zero Overlap) ---------- */
      function renderChartHourProfile() {
        var chart = getChart("chartHourProfile");
        if (!chart) return;
        var rows = DATA.overview.hour_profile;
        var xData = rows.map(function (r) { return r.hour + "h"; });
        var txData = rows.map(function (r) { return r.tx_count; });
        var rateData = rows.map(function (r) { return Number((r.fraud_rate * 100).toFixed(4)); });

        chart.setOption({
          backgroundColor: "transparent",
          animationDuration: 420,
          tooltip: Object.assign(baseTooltip("axis"), {
            axisPointer: { type: "cross", lineStyle: { color: "#52525B" }, crossStyle: { color: "#52525B" } },
            formatter: function (params) {
              var idx = params[0].dataIndex;
              var r = rows[idx];
              return (
                '<div style="font-weight:600;margin-bottom:5px;color:#F4F4F5;">相对第 ' + r.hour + " 小时</div>" +
                '<div>交易笔数：<strong style="color:#93C5FD;">' + fmtInt(r.tx_count) + "</strong></div>" +
                '<div>欺诈笔数：<strong style="color:#FCA5A5;">' + fmtInt(r.fraud_count) + "</strong></div>" +
                '<div>欺诈率：<strong style="color:#EF4444;">' + fmtPct(r.fraud_rate, 3) + "</strong></div>" +
                '<div>平均金额：<strong style="color:#FCD34D;">' + fmtFixed(r.avg_amount, 2) + "</strong></div>"
              );
            }
          }),
          legend: baseLegend({ data: ["交易笔数", "欺诈率 (%)"] }),
          grid: { top: 48, bottom: 56, left: 20, right: 20, containLabel: true },
          xAxis: {
            type: "category",
            data: xData,
            axisLine: { lineStyle: { color: COLORS.axisLine } },
            axisTick: { alignWithLabel: true },
            axisLabel: { color: COLORS.textMuted, fontSize: 11, interval: 2 }
          },
          yAxis: [
            {
              type: "value",
              name: "交易笔数",
              nameGap: 14,
              nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
              axisLabel: { color: COLORS.textMuted, fontSize: 11 },
              splitLine: { lineStyle: { color: COLORS.gridLine } }
            },
            {
              type: "value",
              name: "欺诈率 (%)",
              nameGap: 14,
              nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
              axisLabel: { color: COLORS.textMuted, fontSize: 11, formatter: "{value}%" },
              splitLine: { show: false }
            }
          ],
          series: [
            {
              name: "交易笔数",
              type: "bar",
              yAxisIndex: 0,
              barMaxWidth: 18,
              itemStyle: {
                borderRadius: [3, 3, 0, 0],
                color: new window.echarts.graphic.LinearGradient(0, 0, 0, 1, [
                  { offset: 0, color: "rgba(96, 165, 250, 0.78)" },
                  { offset: 1, color: "rgba(96, 165, 250, 0.16)" }
                ])
              },
              data: txData
            },
            {
              name: "欺诈率 (%)",
              type: "line",
              yAxisIndex: 1,
              smooth: 0.22,
              symbol: "circle",
              symbolSize: 6,
              showSymbol: false,
              lineStyle: { width: 2.3, color: COLORS.copper },
              itemStyle: { color: COLORS.amber },
              areaStyle: {
                color: new window.echarts.graphic.LinearGradient(0, 0, 0, 1, [
                  { offset: 0, color: "rgba(217, 119, 6, 0.24)" },
                  { offset: 1, color: "rgba(217, 119, 6, 0.01)" }
                ])
              },
              data: rateData
            }
          ]
        }, true);
      }

      function renderChartAmountDist() {
        var chart = getChart("chartAmountDist");
        if (!chart) return;
        var bins = DATA.overview.amount_bins;
        var sumNormal = bins.reduce(function (s, b) { return s + b.normal_count; }, 0);
        var sumFraud = bins.reduce(function (s, b) { return s + b.fraud_count; }, 0);
        var isShare = state.amountMode === "share";

        var labels = bins.map(function (b) { return b.bucket; });
        var normalVals = bins.map(function (b) {
          return isShare ? Number(((b.normal_count / sumNormal) * 100).toFixed(2)) : b.normal_count;
        });
        var fraudVals = bins.map(function (b) {
          return isShare ? Number(((b.fraud_count / sumFraud) * 100).toFixed(2)) : b.fraud_count;
        });

        chart.setOption({
          backgroundColor: "transparent",
          animationDuration: 380,
          tooltip: Object.assign(baseTooltip("axis"), {
            axisPointer: { type: "shadow" },
            formatter: function (params) {
              var b = bins[params[0].dataIndex];
              var nPct = (b.normal_count / sumNormal) * 100;
              var fPct = (b.fraud_count / sumFraud) * 100;
              return (
                '<div style="font-weight:600;margin-bottom:5px;">金额区间：' + escapeHtml(b.bucket) + "</div>" +
                '<div>正常交易：<strong style="color:#93C5FD;">' + fmtInt(b.normal_count) + "</strong> 笔（类内占比 " + fmtFixed(nPct, 2) + "%，均额 " + fmtFixed(b.normal_avg, 2) + "）</div>" +
                '<div>欺诈交易：<strong style="color:#FCA5A5;">' + fmtInt(b.fraud_count) + "</strong> 笔（类内占比 " + fmtFixed(fPct, 2) + "%，均额 " + fmtFixed(b.fraud_avg, 2) + "）</div>"
              );
            }
          }),
          legend: baseLegend({ data: ["正常交易", "欺诈交易"] }),
          grid: { top: 48, bottom: 56, left: 20, right: 20, containLabel: true },
          xAxis: {
            type: "category",
            data: labels,
            axisLine: { lineStyle: { color: COLORS.axisLine } },
            axisLabel: { color: COLORS.textSec, fontSize: 11.5 }
          },
          yAxis: {
            type: isShare ? "value" : "log",
            name: isShare ? "类内构成占比 (%)" : "交易笔数 (对数轴)",
            nameGap: 14,
            nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
            axisLabel: {
              color: COLORS.textMuted,
              fontSize: 11,
              formatter: isShare ? "{value}%" : function (v) { return fmtInt(v); }
            },
            splitLine: { lineStyle: { color: COLORS.gridLine } }
          },
          series: [
            {
              name: "正常交易",
              type: "bar",
              barMaxWidth: 26,
              barGap: "20%",
              label: {
                show: isShare,
                position: "top",
                color: "#93C5FD",
                fontSize: 10.5,
                formatter: "{c}%"
              },
              labelLayout: { hideOverlap: true },
              itemStyle: { color: COLORS.steel, borderRadius: [3, 3, 0, 0] },
              data: normalVals
            },
            {
              name: "欺诈交易",
              type: "bar",
              barMaxWidth: 26,
              label: {
                show: isShare,
                position: "top",
                color: COLORS.crimsonSoft,
                fontSize: 10.5,
                formatter: "{c}%"
              },
              labelLayout: { hideOverlap: true },
              itemStyle: { color: COLORS.crimson, borderRadius: [3, 3, 0, 0] },
              data: fraudVals
            }
          ]
        }, true);
      }

      function renderChartModelCompare() {
        var chart = getChart("chartModelCompare");
        if (!chart) return;
        var cmp = DATA.models.comparison;
        var dd = DATA.models.dedup.model_compare;

        var lrVal = cmp.find(function (x) { return x.model === "logistic"; });
        var xgbVal = cmp.find(function (x) { return x.model === "xgboost"; });
        var lrDd = dd.find(function (x) { return x.model === "logistic"; });
        var xgbDd = dd.find(function (x) { return x.model === "xgboost"; });

        var categories = ["验证 PR-AUC", "验证 ROC-AUC", "测试 PR-AUC\n(原始训练)", "测试 PR-AUC\n(去重训练)"];
        var lrScores = [lrVal.val_pr_auc, lrVal.val_roc_auc, lrDd.orig_test_pr, lrDd.dedup_test_pr].map(function (v) { return Number(v.toFixed(4)); });
        var xgbScores = [xgbVal.val_pr_auc, xgbVal.val_roc_auc, xgbDd.orig_test_pr, xgbDd.dedup_test_pr].map(function (v) { return Number(v.toFixed(4)); });

        chart.setOption({
          backgroundColor: "transparent",
          animationDuration: 400,
          tooltip: Object.assign(baseTooltip("axis"), {
            axisPointer: { type: "shadow" }
          }),
          legend: baseLegend({ data: ["Logistic Regression", "XGBoost (胜出)"] }),
          grid: { top: 48, bottom: 64, left: 20, right: 20, containLabel: true },
          xAxis: {
            type: "category",
            data: categories,
            axisLine: { lineStyle: { color: COLORS.axisLine } },
            axisLabel: { color: COLORS.textSec, fontSize: 11.5, lineHeight: 16 }
          },
          yAxis: {
            type: "value",
            name: "评估得分",
            min: 0.65,
            max: 1.0,
            nameGap: 14,
            nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
            axisLabel: { color: COLORS.textMuted, fontSize: 11, formatter: function (v) { return v.toFixed(2); } },
            splitLine: { lineStyle: { color: COLORS.gridLine } }
          },
          series: [
            {
              name: "Logistic Regression",
              type: "bar",
              barMaxWidth: 30,
              barGap: "24%",
              label: { show: true, position: "top", color: "#93C5FD", fontSize: 10.5, formatter: function (p) { return fmtFixed(p.value, 4); } },
              labelLayout: { hideOverlap: true },
              itemStyle: { color: COLORS.steel, borderRadius: [3, 3, 0, 0] },
              data: lrScores
            },
            {
              name: "XGBoost (胜出)",
              type: "bar",
              barMaxWidth: 30,
              label: { show: true, position: "top", color: COLORS.amberSoft, fontSize: 10.5, formatter: function (p) { return fmtFixed(p.value, 4); } },
              labelLayout: { hideOverlap: true },
              itemStyle: {
                borderRadius: [3, 3, 0, 0],
                color: new window.echarts.graphic.LinearGradient(0, 0, 0, 1, [
                  { offset: 0, color: COLORS.amber },
                  { offset: 1, color: COLORS.copper }
                ])
              },
              data: xgbScores
            }
          ]
        }, true);
      }

      function renderChartFeatureImportance() {
        var chart = getChart("chartFeatureImportance");
        if (!chart) return;
        var isXgb = state.featureMode === "xgb";
        var titleEl = document.getElementById("featureChartTitle");
        var subEl = document.getElementById("featureChartSub");

        if (isXgb) {
          titleEl.textContent = "XGBoost 特征重要性 Top-15（平均分裂增益占比）";
          subEl.textContent = DATA.meta.importance_method || "按全部 29 维原始特征归一化";
          var items = DATA.models.feature_importance.slice(0, 15);
          var names = items.map(function (i) { return i.feature; });
          var vals = items.map(function (i) { return Number((i.importance * 100).toFixed(2)); });

          chart.setOption({
            backgroundColor: "transparent",
            animationDuration: 380,
            tooltip: Object.assign(baseTooltip("axis"), {
              axisPointer: { type: "shadow" },
              formatter: function (params) {
                var p = params[0];
                return "<strong>" + escapeHtml(p.name) + '</strong><br/>分裂增益占比：<strong style="color:#FCD34D;">' + fmtFixed(p.value, 2) + "%</strong>";
              }
            }),
            grid: { top: 20, bottom: 56, left: 16, right: 54, containLabel: true },
            xAxis: {
              type: "value",
              name: "增益占比 (%)",
              nameLocation: "middle",
              nameGap: 28,
              nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
              axisLabel: { color: COLORS.textMuted, fontSize: 11, formatter: "{value}%" },
              splitLine: { lineStyle: { color: COLORS.gridLine } }
            },
            yAxis: {
              type: "category",
              inverse: true,
              data: names,
              axisLine: { lineStyle: { color: COLORS.axisLine } },
              axisLabel: { color: COLORS.textSec, fontSize: 11.5, fontFamily: "JetBrains Mono, Consolas, monospace" }
            },
            series: [
              {
                name: "Gain 占比",
                type: "bar",
                barMaxWidth: 15,
                label: { show: true, position: "right", color: COLORS.textSec, fontSize: 11, formatter: "{c}%" },
                labelLayout: { hideOverlap: true },
                itemStyle: {
                  borderRadius: [0, 3, 3, 0],
                  color: new window.echarts.graphic.LinearGradient(0, 0, 1, 0, [
                    { offset: 0, color: "#92400E" },
                    { offset: 0.55, color: COLORS.copper },
                    { offset: 1, color: COLORS.amber }
                  ])
                },
                data: vals
              }
            ]
          }, true);
        } else {
          titleEl.textContent = "逻辑回归标准化系数 Top-15（正负方向对照）";
          subEl.textContent = "经 StandardScaler 标准化后的 L2 逻辑回归系数：正值推高风险，负值抑制风险";
          var lrItems = DATA.models.lr_coefficients.slice(0, 15);
          var lrNames = lrItems.map(function (i) { return i.feature; });
          var lrVals = lrItems.map(function (i) {
            return {
              value: Number(i.coef.toFixed(4)),
              itemStyle: {
                color: i.coef >= 0 ? COLORS.crimson : COLORS.sage,
                borderRadius: i.coef >= 0 ? [0, 3, 3, 0] : [3, 0, 0, 3]
              }
            };
          });

          chart.setOption({
            backgroundColor: "transparent",
            animationDuration: 380,
            tooltip: Object.assign(baseTooltip("axis"), {
              axisPointer: { type: "shadow" },
              formatter: function (params) {
                var p = params[0];
                var dir = p.value >= 0 ? "正向（推高风险）" : "负向（抑制风险）";
                return "<strong>" + escapeHtml(p.name) + "</strong><br/>标准化系数：<strong>" + fmtSigned(p.value, 4) + "</strong><br/>方向：" + dir;
              }
            }),
            grid: { top: 20, bottom: 56, left: 20, right: 54, containLabel: true },
            xAxis: {
              type: "value",
              name: "标准化系数",
              nameLocation: "middle",
              nameGap: 28,
              nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
              axisLabel: { color: COLORS.textMuted, fontSize: 11 },
              splitLine: { lineStyle: { color: COLORS.gridLine } }
            },
            yAxis: {
              type: "category",
              inverse: true,
              data: lrNames,
              axisLine: { lineStyle: { color: COLORS.axisLine } },
              axisLabel: { color: COLORS.textSec, fontSize: 11.5, fontFamily: "JetBrains Mono, Consolas, monospace" }
            },
            series: [
              {
                name: "LR 系数",
                type: "bar",
                barMaxWidth: 15,
                label: {
                  show: true,
                  position: "outside",
                  color: COLORS.textSec,
                  fontSize: 10.5,
                  formatter: function (p) { return fmtSigned(p.value, 2); }
                },
                labelLayout: { hideOverlap: true },
                data: lrVals
              }
            ]
          }, true);
        }
      }

      function renderChartBootstrapCI() {
        var chart = getChart("chartBootstrapCI");
        if (!chart) return;
        var bs = DATA.models.bootstrap;
        var apPt = Number((DATA.models.test_metrics.ap * 100).toFixed(2));
        var apLo = Number((bs.pr_auc_ci[0] * 100).toFixed(2));
        var apHi = Number((bs.pr_auc_ci[1] * 100).toFixed(2));

        var crPt = Number((-DATA.policy.test_cost.cost_change * 100).toFixed(2));
        var crLo = Number((bs.cost_reduction_ci[0] * 100).toFixed(2));
        var crHi = Number((bs.cost_reduction_ci[1] * 100).toFixed(2));

        var rows = [
          { name: "测试 AP (×100)", lo: apLo, pt: apPt, hi: apHi, color: COLORS.amber },
          { name: "成本降幅 (%)", lo: crLo, pt: crPt, hi: crHi, color: COLORS.sage }
        ];

        chart.setOption({
          backgroundColor: "transparent",
          animationDuration: 400,
          tooltip: Object.assign(baseTooltip("item"), {
            formatter: function (params) {
              var r = rows[params.dataIndex];
              if (!r) return "";
              return (
                '<div style="font-weight:600;margin-bottom:5px;">' + escapeHtml(r.name) + "</div>" +
                "<div>点估计：<strong>" + fmtFixed(r.pt, 2) + "%</strong></div>" +
                "<div>95% 置信区间：<strong>[" + fmtFixed(r.lo, 2) + "%, " + fmtFixed(r.hi, 2) + "%]</strong></div>"
              );
            }
          }),
          legend: baseLegend({ data: ["95% CI 区间", "测试点估计"] }),
          grid: { top: 38, bottom: 78, left: 18, right: 32, containLabel: true },
          xAxis: {
            type: "value",
            min: 30,
            max: 100,
            name: "百分比 (%)",
            nameLocation: "middle",
            nameGap: 28,
            nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
            axisLabel: { color: COLORS.textMuted, fontSize: 11, formatter: "{value}%" },
            splitLine: { lineStyle: { color: COLORS.gridLine } }
          },
          yAxis: {
            type: "category",
            data: rows.map(function (r) { return r.name; }),
            axisLine: { lineStyle: { color: COLORS.axisLine } },
            axisLabel: { color: COLORS.textSec, fontSize: 12 }
          },
          series: [
            {
              name: "95% CI 区间",
              type: "custom",
              renderItem: function (params, api) {
                var idx = api.value(0);
                var start = api.coord([api.value(1), idx]);
                var end = api.coord([api.value(2), idx]);
                var cap = 10;
                var stroke = rows[idx].color;
                return {
                  type: "group",
                  children: [
                    {
                      type: "line",
                      shape: { x1: start[0], y1: start[1], x2: end[0], y2: end[1] },
                      style: { stroke: stroke, lineWidth: 4 }
                    },
                    {
                      type: "line",
                      shape: { x1: start[0], y1: start[1] - cap, x2: start[0], y2: start[1] + cap },
                      style: { stroke: stroke, lineWidth: 2.5 }
                    },
                    {
                      type: "line",
                      shape: { x1: end[0], y1: end[1] - cap, x2: end[0], y2: end[1] + cap },
                      style: { stroke: stroke, lineWidth: 2.5 }
                    }
                  ]
                };
              },
              data: rows.map(function (r, idx) { return [idx, r.lo, r.hi]; })
            },
            {
              name: "测试点估计",
              type: "scatter",
              symbolSize: 13,
              itemStyle: { color: COLORS.text, borderColor: COLORS.copper, borderWidth: 3 },
              label: {
                show: true,
                position: "top",
                distance: 11,
                color: COLORS.text,
                fontSize: 11.5,
                fontWeight: 600,
                backgroundColor: "rgba(17, 17, 20, 0.9)",
                borderColor: COLORS.border,
                borderWidth: 1,
                borderRadius: 3,
                padding: [2, 6],
                formatter: function (p) { return fmtFixed(p.value[0], 2) + "%"; }
              },
              labelLayout: { hideOverlap: true },
              data: rows.map(function (r, idx) { return [r.pt, idx]; })
            }
          ]
        }, true);
      }

      function renderChartTierReview() {
        var chart = getChart("chartTierReview");
        if (!chart) return;
        var tiers = DATA.policy.tiers;
        var labels = tiers.map(function (t) { return t.action; });
        var barColors = [COLORS.sage, COLORS.copper, COLORS.crimson];

        var barData = tiers.map(function (t, idx) {
          var isBlock = t.action === "拦截";
          var isReview = t.action === "复核";
          return {
            value: t.actual_fraud,
            itemStyle: { color: barColors[idx] || COLORS.copper, borderRadius: [4, 4, 0, 0] },
            label: isBlock
              ? {
                  show: true,
                  position: "inside",
                  color: "#F4F4F5",
                  fontSize: 11.5,
                  fontWeight: 700,
                  formatter: "{c} 笔"
                }
              : {
                  show: true,
                  position: "top",
                  distance: isReview ? 8 : 6,
                  color: COLORS.textSec,
                  fontSize: 11,
                  fontWeight: 600,
                  formatter: "{c} 笔"
                }
          };
        });

        var rateData = tiers.map(function (t) {
          var pct = Number((t.hit_rate * 100).toFixed(2));
          var isBlock = t.action === "拦截";
          var isReview = t.action === "复核";
          return {
            value: pct,
            label: {
              show: true,
              position: "top",
              distance: isBlock ? 12 : (isReview ? 36 : 10),
              color: isBlock ? COLORS.amberSoft : COLORS.textSec,
              fontSize: 11,
              fontWeight: 600,
              backgroundColor: "rgba(17, 17, 20, 0.92)",
              borderColor: isBlock ? COLORS.copper : "#3F3F46",
              borderWidth: 1,
              borderRadius: 3,
              padding: [2, 6],
              formatter: "{c}%"
            }
          };
        });

        chart.setOption({
          backgroundColor: "transparent",
          animationDuration: 400,
          tooltip: Object.assign(baseTooltip("axis"), {
            axisPointer: { type: "shadow" },
            formatter: function (params) {
              var t = tiers[params[0].dataIndex];
              return (
                '<div style="font-weight:600;margin-bottom:5px;">处置动作：' + escapeHtml(t.action) + "</div>" +
                "<div>交易笔数：<strong>" + fmtInt(t.count) + "</strong></div>" +
                "<div>实际欺诈：<strong>" + fmtInt(t.actual_fraud) + "</strong></div>" +
                "<div>命中率：<strong>" + fmtPct(t.hit_rate, 3) + "</strong></div>" +
                "<div>分层成本：<strong>" + fmtFixed(t.tier_cost, 2) + "</strong></div>" +
                "<div>减损贡献：<strong>" + fmtSigned(t.saving_contrib, 2) + "</strong></div>"
              );
            }
          }),
          legend: baseLegend({ data: ["捕获欺诈笔数", "分层命中率 (%)"] }),
          grid: { top: 52, bottom: 56, left: 20, right: 20, containLabel: true },
          xAxis: {
            type: "category",
            data: labels,
            axisLine: { lineStyle: { color: COLORS.axisLine } },
            axisLabel: { color: COLORS.textSec, fontSize: 12.5 }
          },
          yAxis: [
            {
              type: "value",
              name: "实际欺诈笔数",
              max: 56,
              nameGap: 14,
              nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
              axisLabel: { color: COLORS.textMuted, fontSize: 11 },
              splitLine: { lineStyle: { color: COLORS.gridLine } }
            },
            {
              type: "value",
              name: "命中率 (%)",
              max: 104,
              nameGap: 14,
              nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
              axisLabel: { color: COLORS.textMuted, fontSize: 11, formatter: "{value}%" },
              splitLine: { show: false }
            }
          ],
          series: [
            {
              name: "捕获欺诈笔数",
              type: "bar",
              yAxisIndex: 0,
              barMaxWidth: 48,
              data: barData
            },
            {
              name: "分层命中率 (%)",
              type: "line",
              yAxisIndex: 1,
              symbol: "circle",
              symbolSize: 8,
              lineStyle: { width: 2.3, color: COLORS.amber },
              itemStyle: { color: COLORS.amber, borderColor: COLORS.masthead, borderWidth: 2 },
              data: rateData
            }
          ]
        }, true);
      }

      function renderChartCostCompare() {
        var chart = getChart("chartCostCompare");
        if (!chart) return;
        var vp = DATA.policy.val_policy;
        var tc = DATA.policy.test_cost;

        var cats = ["验证集\n全部放行", "验证集\n冻结策略", "测试集\n全部放行", "测试集\n冻结策略"];

        chart.setOption({
          backgroundColor: "transparent",
          animationDuration: 420,
          tooltip: Object.assign(baseTooltip("axis"), {
            axisPointer: { type: "shadow" }
          }),
          legend: baseLegend({ data: ["全部放行基线", "漏放欺诈损失", "人工复核费用", "预计误拦损失"] }),
          grid: { top: 48, bottom: 64, left: 22, right: 20, containLabel: true },
          xAxis: {
            type: "category",
            data: cats,
            axisLine: { lineStyle: { color: COLORS.axisLine } },
            axisLabel: { color: COLORS.textSec, fontSize: 11.5, lineHeight: 16 }
          },
          yAxis: {
            type: "value",
            name: "模拟成本",
            nameGap: 14,
            nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
            axisLabel: { color: COLORS.textMuted, fontSize: 11, formatter: function (v) { return fmtInt(v); } },
            splitLine: { lineStyle: { color: COLORS.gridLine } }
          },
          series: [
            {
              name: "全部放行基线",
              type: "bar",
              stack: "cost",
              barMaxWidth: 44,
              itemStyle: { color: COLORS.grayBar, borderRadius: [3, 3, 0, 0] },
              label: { show: true, position: "top", color: COLORS.textSec, fontSize: 10.5, formatter: function (p) { return p.value > 0 ? fmtFixed(p.value, 2) : ""; } },
              labelLayout: { hideOverlap: true },
              data: [Number(vp.baseline_cost.toFixed(2)), 0, Number(tc.baseline_cost.toFixed(2)), 0]
            },
            {
              name: "漏放欺诈损失",
              type: "bar",
              stack: "cost",
              barMaxWidth: 44,
              itemStyle: { color: COLORS.crimson },
              label: { show: false },
              data: [0, Number(vp.missed_loss.toFixed(2)), 0, Number(tc.missed_loss.toFixed(2))]
            },
            {
              name: "人工复核费用",
              type: "bar",
              stack: "cost",
              barMaxWidth: 44,
              itemStyle: { color: COLORS.copper },
              label: { show: false },
              data: [0, Number(vp.review_cost.toFixed(2)), 0, Number(tc.review_cost.toFixed(2))]
            },
            {
              name: "预计误拦损失",
              type: "bar",
              stack: "cost",
              barMaxWidth: 44,
              itemStyle: { color: COLORS.steel, borderRadius: [3, 3, 0, 0] },
              label: {
                show: true,
                position: "top",
                color: COLORS.sageSoft,
                fontSize: 10.5,
                lineHeight: 14,
                formatter: function (p) {
                  if (p.dataIndex === 1) return fmtFixed(vp.cost, 2) + "\n(" + fmtPct(vp.cost_change, 1) + ")";
                  if (p.dataIndex === 3) return fmtFixed(tc.cost, 2) + "\n(" + fmtPct(tc.cost_change, 1) + ")";
                  return "";
                }
              },
              labelLayout: { hideOverlap: true },
              data: [0, Number(vp.fp_loss.toFixed(2)), 0, Number(tc.fp_loss.toFixed(2))]
            }
          ]
        }, true);
      }

      function renderChartSensitivity() {
        var chart = getChart("chartSensitivity");
        if (!chart) return;
        var rows = DATA.policy.sensitivity;
        var isRed = state.sensMode === "reduction";

        var fpCols = [3.0, 6.0, 12.0];
        var multRows = [0.5, 1.0, 2.0];

        var heatData = [];
        var minVal = Infinity;
        var maxVal = -Infinity;

        rows.forEach(function (r) {
          var xi = fpCols.indexOf(r.fp_cost);
          var yi = multRows.indexOf(r.loss_mult);
          if (xi === -1 || yi === -1) return;
          var v = isRed ? Number((-r.cost_change * 100).toFixed(2)) : Number(r.cost.toFixed(2));
          if (v < minVal) minVal = v;
          if (v > maxVal) maxVal = v;
          var isBase = r.loss_mult === 1.0 && r.fp_cost === 6.0;
          heatData.push({
            value: [xi, yi, v],
            raw: r,
            itemStyle: isBase
              ? { borderColor: "#FCD34D", borderWidth: 2.5 }
              : { borderColor: "#18181D", borderWidth: 2.5 }
          });
        });

        chart.setOption({
          backgroundColor: "transparent",
          animationDuration: 360,
          tooltip: Object.assign(baseTooltip("item"), {
            formatter: function (params) {
              var r = params.data.raw;
              var isBase = r.loss_mult === 1.0 && r.fp_cost === 6.0;
              return (
                '<div style="font-weight:600;margin-bottom:5px;">赔付 ' + r.loss_mult + "× · 误拦成本 " + fmtFixed(r.fp_cost, 1) + (isBase ? "（基准）" : "") + "</div>" +
                '<div>相对全放行降本：<strong style="color:#6EE7B7;">' + fmtPct(-r.cost_change, 2) + "</strong></div>" +
                "<div>测试模拟成本：<strong>" + fmtFixed(r.cost, 2) + "</strong>（基线 " + fmtFixed(r.baseline_cost, 2) + "）</div>" +
                '<div>双阈值：<span class="mono">' + fmtFixed(r.review_threshold, 4) + " / " + fmtFixed(r.block_threshold, 4) + "</span></div>" +
                "<div>动作笔数：复核 " + fmtInt(r.review_count) + " / 拦截 " + fmtInt(r.block_count) + "</div>"
              );
            }
          }),
          grid: { top: 28, bottom: 92, left: 26, right: 24, containLabel: true },
          xAxis: {
            type: "category",
            name: "单笔误拦成本",
            nameLocation: "middle",
            nameGap: 26,
            nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
            data: fpCols.map(function (v) { return fmtFixed(v, 1); }),
            axisLine: { lineStyle: { color: COLORS.axisLine } },
            axisLabel: { color: COLORS.textSec, fontSize: 12 }
          },
          yAxis: {
            type: "category",
            name: "欺诈损失倍数",
            nameGap: 14,
            nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
            data: multRows.map(function (v) { return fmtFixed(v, 1) + "×"; }),
            axisLine: { lineStyle: { color: COLORS.axisLine } },
            axisLabel: { color: COLORS.textSec, fontSize: 12 }
          },
          visualMap: {
            min: minVal,
            max: maxVal,
            orient: "horizontal",
            left: "center",
            bottom: 4,
            itemWidth: 11,
            itemHeight: 150,
            text: isRed ? ["高降幅", "低降幅"] : ["高成本", "低成本"],
            textStyle: { color: COLORS.textMuted, fontSize: 11 },
            inRange: {
              color: isRed
                ? ["#27272A", "#78350F", "#B45309", "#D97706", "#34D399"]
                : ["#1E293B", "#2563EB", "#D97706", "#DC2626"]
            }
          },
          series: [
            {
              name: "敏感性矩阵",
              type: "heatmap",
              data: heatData,
              label: {
                show: true,
                color: "#F4F4F5",
                fontSize: 12,
                fontWeight: 700,
                lineHeight: 16,
                formatter: function (p) {
                  var r = p.data.raw;
                  var tag = r.loss_mult === 1.0 && r.fp_cost === 6.0
                    ? "\n[基准]"
                    : (r.review_count === 0 ? "\n[单线拦截]" : "");
                  return (isRed ? fmtFixed(p.value[2], 2) + "%" : fmtFixed(p.value[2], 0)) + tag;
                }
              },
              labelLayout: { hideOverlap: true }
            }
          ]
        }, true);
      }

      function renderChartPsiOverview() {
        var chart = getChart("chartPsiOverview");
        if (!chart) return;
        var mon = DATA.monitoring;
        var vals = [
          {
            value: Number(mon.val_vs_test.psi.toFixed(4)),
            itemStyle: { color: COLORS.sage, borderRadius: [3, 3, 0, 0] }
          },
          {
            value: Number(mon.train_vs_test.psi.toFixed(4)),
            itemStyle: { color: COLORS.steel, borderRadius: [3, 3, 0, 0] }
          }
        ];

        chart.setOption({
          backgroundColor: "transparent",
          animationDuration: 400,
          tooltip: Object.assign(baseTooltip("axis"), {
            axisPointer: { type: "shadow" },
            formatter: function (params) {
              var p = params[0];
              var status = p.value < 0.1 ? "稳定 (< 0.10)" : (p.value < 0.25 ? "轻微漂移 (0.10–0.25)" : "显著漂移 (>= 0.25)");
              return "<strong>" + escapeHtml(p.name) + "</strong><br/>评分 PSI：<strong>" + fmtFixed(p.value, 4) + "</strong><br/>判定：" + status;
            }
          }),
          grid: { top: 48, bottom: 52, left: 20, right: 20, containLabel: true },
          xAxis: {
            type: "category",
            data: ["验证 vs 测试\n(主口径 · 样本外)", "训练 vs 测试\n(样本内对照)"],
            axisLine: { lineStyle: { color: COLORS.axisLine } },
            axisLabel: { color: COLORS.textSec, fontSize: 11.5, lineHeight: 16 }
          },
          yAxis: {
            type: "value",
            name: "PSI 指数",
            min: 0,
            max: 0.29,
            nameGap: 14,
            nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
            axisLabel: { color: COLORS.textMuted, fontSize: 11, formatter: function (v) { return v.toFixed(2); } },
            splitLine: { lineStyle: { color: COLORS.gridLine } }
          },
          series: [
            {
              name: "评分 PSI",
              type: "bar",
              barMaxWidth: 56,
              label: {
                show: true,
                position: "top",
                distance: 6,
                color: COLORS.text,
                fontSize: 12.5,
                fontWeight: 700,
                backgroundColor: "rgba(17, 17, 20, 0.88)",
                borderRadius: 3,
                padding: [2, 6],
                formatter: function (p) { return fmtFixed(p.value, 4); }
              },
              labelLayout: { hideOverlap: true },
              data: vals,
              markLine: {
                symbol: "none",
                silent: true,
                lineStyle: { type: "dashed", width: 1.5 },
                data: [
                  {
                    yAxis: 0.10,
                    lineStyle: { color: COLORS.amber },
                    label: {
                      formatter: "0.10 警戒线",
                      position: "insideStartTop",
                      distance: [6, 4],
                      color: COLORS.amberSoft,
                      fontSize: 11,
                      fontWeight: 600,
                      backgroundColor: "rgba(24, 24, 29, 0.92)",
                      borderColor: "rgba(217, 119, 6, 0.4)",
                      borderWidth: 1,
                      borderRadius: 3,
                      padding: [2, 6]
                    }
                  },
                  {
                    yAxis: 0.25,
                    lineStyle: { color: COLORS.crimson },
                    label: {
                      formatter: "0.25 告警线",
                      position: "insideStartTop",
                      distance: [6, 4],
                      color: COLORS.crimsonSoft,
                      fontSize: 11,
                      fontWeight: 600,
                      backgroundColor: "rgba(24, 24, 29, 0.92)",
                      borderColor: "rgba(239, 68, 68, 0.4)",
                      borderWidth: 1,
                      borderRadius: 3,
                      padding: [2, 6]
                    }
                  }
                ]
              }
            }
          ]
        }, true);
      }

      function renderChartPsiBins() {
        var chart = getChart("chartPsiBins");
        if (!chart) return;
        var mon = DATA.monitoring;
        var isVal = state.psiMode === "val_vs_test";
        var block = isVal ? mon.val_vs_test : mon.train_vs_test;
        var baseName = isVal ? "验证集占比 (%)" : "训练集占比 (%)";

        document.getElementById("psiBinSubtitle").textContent =
          block.rule + " · 总 PSI = " + fmtFixed(block.psi, 4);

        var bins = block.bins;
        var xLabels = bins.map(function (_, idx) { return "D" + (idx + 1); });
        var baseData = bins.map(function (b) { return Number((b.base_share * 100).toFixed(2)); });
        var testData = bins.map(function (b) { return Number((b.test_share * 100).toFixed(2)); });
        var psiData = bins.map(function (b) { return Number(b.psi.toFixed(5)); });

        chart.setOption({
          backgroundColor: "transparent",
          animationDuration: 380,
          tooltip: Object.assign(baseTooltip("axis"), {
            axisPointer: { type: "cross" },
            formatter: function (params) {
              var b = bins[params[0].dataIndex];
              return (
                '<div style="font-weight:600;margin-bottom:5px;">分箱 D' + (params[0].dataIndex + 1) +
                ' <span class="mono" style="color:#A1A1AA;font-weight:400;">[' + b.low.toExponential(2) + ", " + b.high.toExponential(2) + "]</span></div>" +
                "<div>" + baseName.replace(" (%)", "") + "：<strong>" + fmtPct(b.base_share, 2) + "</strong></div>" +
                "<div>测试集占比：<strong>" + fmtPct(b.test_share, 2) + "</strong></div>" +
                '<div>单箱 PSI 贡献：<strong style="color:#F59E0B;">' + fmtFixed(b.psi, 5) + "</strong></div>"
              );
            }
          }),
          legend: baseLegend({ data: [baseName, "测试集占比 (%)", "单箱 PSI 贡献"] }),
          grid: { top: 48, bottom: 56, left: 20, right: 20, containLabel: true },
          xAxis: {
            type: "category",
            data: xLabels,
            axisLine: { lineStyle: { color: COLORS.axisLine } },
            axisLabel: { color: COLORS.textSec, fontSize: 11.5 }
          },
          yAxis: [
            {
              type: "value",
              name: "分箱占比 (%)",
              nameGap: 14,
              nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
              axisLabel: { color: COLORS.textMuted, fontSize: 11, formatter: "{value}%" },
              splitLine: { lineStyle: { color: COLORS.gridLine } }
            },
            {
              type: "value",
              name: "PSI 贡献",
              nameGap: 14,
              nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
              axisLabel: { color: COLORS.textMuted, fontSize: 11 },
              splitLine: { show: false }
            }
          ],
          series: [
            {
              name: baseName,
              type: "bar",
              yAxisIndex: 0,
              barMaxWidth: 18,
              itemStyle: { color: COLORS.grayBarSoft, borderRadius: [3, 3, 0, 0] },
              data: baseData
            },
            {
              name: "测试集占比 (%)",
              type: "bar",
              yAxisIndex: 0,
              barMaxWidth: 18,
              itemStyle: { color: COLORS.steel, borderRadius: [3, 3, 0, 0] },
              data: testData
            },
            {
              name: "单箱 PSI 贡献",
              type: "line",
              yAxisIndex: 1,
              smooth: 0.2,
              symbol: "circle",
              symbolSize: 7,
              lineStyle: { width: 2.3, color: COLORS.copper },
              itemStyle: { color: COLORS.amber },
              data: psiData
            }
          ]
        }, true);
      }

      function renderChartSplitProfile() {
        var chart = getChart("chartSplitProfile");
        if (!chart) return;
        var splits = DATA.overview.splits;
        var names = splits.map(function (s, idx) {
          var tags = ["0–70%", "70–85%", "85–100%"];
          return s.segment + " (" + tags[idx] + ")";
        });
        var counts = splits.map(function (s) { return s.count; });
        var rates = splits.map(function (s) { return Number(((s.fraud / s.count) * 100).toFixed(4)); });

        chart.setOption({
          backgroundColor: "transparent",
          animationDuration: 400,
          tooltip: Object.assign(baseTooltip("axis"), {
            axisPointer: { type: "shadow" },
            formatter: function (params) {
              var s = splits[params[0].dataIndex];
              return (
                '<div style="font-weight:600;margin-bottom:5px;">' + escapeHtml(s.segment) + "</div>" +
                "<div>时间跨度：<strong>" + fmtInt(s.start_sec) + "s – " + fmtInt(s.end_sec) + "s</strong></div>" +
                "<div>交易笔数：<strong>" + fmtInt(s.count) + "</strong></div>" +
                "<div>欺诈笔数：<strong>" + fmtInt(s.fraud) + "</strong>（" + fmtPct(s.fraud / s.count, 4) + "）</div>"
              );
            }
          }),
          legend: baseLegend({ data: ["数据段交易笔数", "段内欺诈率 (%)"] }),
          grid: { top: 48, bottom: 56, left: 20, right: 20, containLabel: true },
          xAxis: {
            type: "category",
            data: names,
            axisLine: { lineStyle: { color: COLORS.axisLine } },
            axisLabel: { color: COLORS.textSec, fontSize: 12 }
          },
          yAxis: [
            {
              type: "value",
              name: "交易笔数",
              max: 280000,
              nameGap: 14,
              nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
              axisLabel: { color: COLORS.textMuted, fontSize: 11, formatter: function (v) { return fmtInt(v); } },
              splitLine: { lineStyle: { color: COLORS.gridLine } }
            },
            {
              type: "value",
              name: "欺诈率 (%)",
              max: 0.24,
              nameGap: 14,
              nameTextStyle: { color: COLORS.textMuted, fontSize: 11 },
              axisLabel: { color: COLORS.textMuted, fontSize: 11, formatter: "{value}%" },
              splitLine: { show: false }
            }
          ],
          series: [
            {
              name: "数据段交易笔数",
              type: "bar",
              yAxisIndex: 0,
              barMaxWidth: 54,
              label: {
                show: true,
                position: "top",
                distance: 5,
                color: COLORS.textSec,
                fontSize: 11,
                fontWeight: 600,
                formatter: function (p) { return fmtInt(p.value); }
              },
              labelLayout: { hideOverlap: true },
              itemStyle: {
                borderRadius: [3, 3, 0, 0],
                color: function (p) { return [COLORS.steel, COLORS.copper, COLORS.sage][p.dataIndex]; }
              },
              data: counts
            },
            {
              name: "段内欺诈率 (%)",
              type: "line",
              yAxisIndex: 1,
              symbol: "circle",
              symbolSize: 9,
              lineStyle: { width: 2.4, color: COLORS.crimson },
              itemStyle: { color: COLORS.crimson, borderColor: COLORS.masthead, borderWidth: 2 },
              label: {
                show: true,
                position: "top",
                distance: 10,
                color: COLORS.crimsonSoft,
                fontSize: 11,
                fontWeight: 700,
                backgroundColor: "rgba(17, 17, 20, 0.94)",
                borderColor: "rgba(239, 68, 68, 0.48)",
                borderWidth: 1,
                borderRadius: 3,
                padding: [2, 6],
                formatter: function (p) { return fmtFixed(p.value, 3) + "%"; }
              },
              labelLayout: { hideOverlap: true },
              data: rates
            }
          ]
        }, true);
      }

      function renderActiveViewCharts() {
        if (!state.echartsReady) return;
        if (state.activeView === "overview") {
          renderChartHourProfile();
          renderChartAmountDist();
        } else if (state.activeView === "models") {
          renderChartModelCompare();
          renderChartFeatureImportance();
          renderChartBootstrapCI();
        } else if (state.activeView === "policy") {
          renderChartTierReview();
          renderChartCostCompare();
          renderChartSensitivity();
        } else if (state.activeView === "monitoring") {
          renderChartPsiOverview();
          renderChartPsiBins();
          renderChartSplitProfile();
        }
        window.requestAnimationFrame(resizeVisibleCharts);
      }

      /* ---------- Interactions ---------- */
      function switchView(viewId) {
        if (!VIEW_META[viewId]) return;
        state.activeView = viewId;

        document.querySelectorAll(".nav-btn").forEach(function (btn) {
          var active = btn.getAttribute("data-view") === viewId;
          btn.classList.toggle("active", active);
          btn.setAttribute("aria-selected", active ? "true" : "false");
        });
        document.querySelectorAll(".view-section").forEach(function (sec) {
          sec.classList.toggle("active", sec.id === "view-" + viewId);
        });

        document.getElementById("viewTitle").textContent = VIEW_META[viewId].title;
        document.getElementById("viewDesc").textContent = VIEW_META[viewId].desc;

        renderActiveViewCharts();
      }

      function bindEvents() {
        document.getElementById("navList").addEventListener("click", function (ev) {
          var btn = ev.target.closest(".nav-btn");
          if (btn) switchView(btn.getAttribute("data-view"));
        });

        document.getElementById("amountModeToggle").addEventListener("click", function (ev) {
          var btn = ev.target.closest(".seg-btn");
          if (!btn) return;
          state.amountMode = btn.getAttribute("data-mode");
          this.querySelectorAll(".seg-btn").forEach(function (b) { b.classList.toggle("active", b === btn); });
          renderChartAmountDist();
        });

        document.getElementById("featureModeToggle").addEventListener("click", function (ev) {
          var btn = ev.target.closest(".seg-btn");
          if (!btn) return;
          state.featureMode = btn.getAttribute("data-mode");
          this.querySelectorAll(".seg-btn").forEach(function (b) { b.classList.toggle("active", b === btn); });
          renderChartFeatureImportance();
        });

        document.getElementById("sensModeToggle").addEventListener("click", function (ev) {
          var btn = ev.target.closest(".seg-btn");
          if (!btn) return;
          state.sensMode = btn.getAttribute("data-mode");
          this.querySelectorAll(".seg-btn").forEach(function (b) { b.classList.toggle("active", b === btn); });
          renderChartSensitivity();
        });

        document.getElementById("psiModeToggle").addEventListener("click", function (ev) {
          var btn = ev.target.closest(".seg-btn");
          if (!btn) return;
          state.psiMode = btn.getAttribute("data-mode");
          this.querySelectorAll(".seg-btn").forEach(function (b) { b.classList.toggle("active", b === btn); });
          renderChartPsiBins();
        });

        document.getElementById("queueActionFilter").addEventListener("click", function (ev) {
          var btn = ev.target.closest(".seg-btn");
          if (!btn) return;
          state.queueAction = btn.getAttribute("data-action");
          state.queuePage = 1;
          this.querySelectorAll(".seg-btn").forEach(function (b) { b.classList.toggle("active", b === btn); });
          renderAlertQueueTable();
        });

        document.getElementById("queueSearch").addEventListener("input", function (ev) {
          state.queueSearch = ev.target.value;
          state.queuePage = 1;
          renderAlertQueueTable();
        });

        document.getElementById("queueSort").addEventListener("change", function (ev) {
          state.queueSort = ev.target.value;
          state.queuePage = 1;
          renderAlertQueueTable();
        });

        document.getElementById("queueMinAmt").addEventListener("input", function (ev) {
          state.queueMinAmt = Number(ev.target.value) || 0;
          state.queuePage = 1;
          renderAlertQueueTable();
        });

        document.getElementById("queuePrevBtn").addEventListener("click", function () {
          if (state.queuePage > 1) {
            state.queuePage -= 1;
            renderAlertQueueTable();
          }
        });

        document.getElementById("queueNextBtn").addEventListener("click", function () {
          state.queuePage += 1;
          renderAlertQueueTable();
        });

        document.getElementById("exportQueueBtn").addEventListener("click", exportFilteredQueueCsv);

        var resizeTimer = null;
        window.addEventListener("resize", function () {
          window.clearTimeout(resizeTimer);
          resizeTimer = window.setTimeout(resizeVisibleCharts, 100);
        });
      }

      /* ---------- 3-Tier CDN Fallback Loader for Apache ECharts 5.5.1 ---------- */
      function loadECharts(onReady) {
        if (typeof window.echarts !== "undefined") {
          onReady(true);
          return;
        }
        var cdnUrls = [
          "https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js",
          "https://unpkg.com/echarts@5.5.1/dist/echarts.min.js",
          "https://cdnjs.cloudflare.com/ajax/libs/echarts/5.5.1/echarts.min.js"
        ];
        var idx = 0;

        function tryNext() {
          if (idx >= cdnUrls.length) {
            onReady(false);
            return;
          }
          var script = document.createElement("script");
          script.src = cdnUrls[idx];
          script.async = true;
          script.onload = function () {
            if (typeof window.echarts !== "undefined") {
              onReady(true);
            } else {
              idx += 1;
              tryNext();
            }
          };
          script.onerror = function () {
            idx += 1;
            tryNext();
          };
          document.head.appendChild(script);
        }

        tryNext();
      }

      /* ---------- Bootstrap ---------- */
      renderChrome();
      renderOverviewDom();
      renderModelsDom();
      renderPolicyDom();
      renderMonitoringDom();
      bindEvents();

      loadECharts(function (ok) {
        state.echartsReady = ok;
        if (ok) {
          renderActiveViewCharts();
        } else {
          var banner = document.getElementById("cdnBanner");
          banner.style.display = "block";
          banner.textContent = "未能从 jsDelivr / unpkg / cdnjs 加载 Apache ECharts 5.5.1，当前仅展示 KPI 与数据明细表；请检查网络连接后刷新页面。";
        }
      });
    })();
  </script>
</body>
</html>
"""


def render_html(payload: dict[str, Any]) -> str:
    """Embed compact JSON payload into the standalone HTML template."""
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__PORTAL_DATA__", serialized)


def build_portal(reports_dir: Path, output_path: Path) -> Path:
    """Read summary reports and write the compiled static portal."""
    payload = build_payload(reports_dir)
    html = render_html(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8", newline="\n")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the standalone Apache ECharts static portal from reports/ artifacts."
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory containing latest.json, hour_profile.csv, and alert_queue.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination HTML path (default: portal/index.html).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = build_portal(args.reports_dir, args.output)
    size_kb = out.stat().st_size / 1024.0
    print(f"Generated {out.name} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
