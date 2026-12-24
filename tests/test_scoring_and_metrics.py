import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from streamlit.testing.v1 import AppTest

from experiments import _segment_sensitivity, bootstrap_intervals, deduplication_check, score_psi
from fraud_model import (
    RAW_FEATURES,
    ROOT,
    CostParameters,
    apply_review_limit,
    make_demo_data,
    summarize_layers,
    validate_transactions,
)
from scoring import BUNDLE_VERSION, load_bundle, make_alert_queue, score_csv, scored_transactions
from sql_analysis import analyze_transactions

DASHBOARD_PATH = ROOT / "dashboard.py"
REAL_REPORT_PATH = ROOT / "reports" / "latest.json"


def _fit_simple_model(seed=42):
    frame = make_demo_data(600, seed=seed)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
    ])
    model.fit(frame[RAW_FEATURES], frame["Class"])
    return frame, model


def _write_bundle(bundle_path, model, review_threshold, block_threshold, review_capacity=0.02):
    params = CostParameters(review_capacity=review_capacity)
    bundle = {
        "bundle_version": BUNDLE_VERSION,
        "model": model,
        "feature_columns": RAW_FEATURES.copy(),
        "review_threshold": review_threshold,
        "block_threshold": block_threshold,
        "cost_parameters": {
            "fraud_loss": params.fraud_loss,
            "false_block_cost": params.false_block_cost,
            "review_cost": params.review_cost,
            "review_capacity": params.review_capacity,
            "review_recall": params.review_recall,
            "review_false_positive_rate": params.review_false_positive_rate,
            "min_fraud_loss": params.min_fraud_loss,
            "fraud_loss_multiplier": params.fraud_loss_multiplier,
        },
        "metadata": {"test": True},
    }
    joblib.dump(bundle, bundle_path)
    return bundle


def _make_mid_risk_frame_and_bundle(tmp_path, n=100, review_capacity=0.02):
    frame, model = _fit_simple_model(seed=7)
    sample = frame.iloc[:n].copy().reset_index(drop=True)
    probs = model.predict_proba(sample[RAW_FEATURES])[:, 1]
    review_threshold = max(0.0, float(probs.min()) - 1e-6)
    block_threshold = min(1.0, float(probs.max()) + 1e-6)
    assert ((probs >= review_threshold) & (probs < block_threshold)).all()
    bundle_path = tmp_path / "model_bundle.joblib"
    _write_bundle(bundle_path, model, review_threshold, block_threshold, review_capacity=review_capacity)
    return sample, probs, bundle_path, review_threshold, block_threshold


def _run_dashboard_with_report(monkeypatch, report_data):
    payload = json.dumps(report_data, ensure_ascii=False)
    real_read_text = Path.read_text

    def fake_read_text(self, *args, **kwargs):
        if self.resolve() == REAL_REPORT_PATH.resolve():
            return payload
        return real_read_text(self, *args, **kwargs)

    st.cache_data.clear()
    monkeypatch.setattr(Path, "read_text", fake_read_text)
    return AppTest.from_file(DASHBOARD_PATH, default_timeout=90).run()


def _base_report_copy():
    return json.loads(REAL_REPORT_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# scoring.py + run.py score CLI
# ---------------------------------------------------------------------------


def test_load_bundle_validates_version_keys_features_and_model(tmp_path):
    _, model = _fit_simple_model()
    good_path = tmp_path / "good.joblib"
    _write_bundle(good_path, model, 0.2, 0.8, review_capacity=0.05)
    loaded = load_bundle(good_path)
    assert loaded["bundle_version"] == BUNDLE_VERSION
    assert loaded["cost_parameters"]["review_capacity"] == 0.05

    bad_version = tmp_path / "bad_ver.joblib"
    joblib.dump({**loaded, "bundle_version": 999}, bad_version)
    with pytest.raises(ValueError, match="版本"):
        load_bundle(bad_version)

    bad_features = tmp_path / "bad_feat.joblib"
    joblib.dump({**loaded, "feature_columns": list(reversed(RAW_FEATURES))}, bad_features)
    with pytest.raises(ValueError, match="特征顺序"):
        load_bundle(bad_features)

    no_proba = tmp_path / "no_proba.joblib"
    joblib.dump({**loaded, "model": object()}, no_proba)
    with pytest.raises(ValueError, match="不支持风险评分"):
        load_bundle(no_proba)

    missing_key = tmp_path / "missing_key.joblib"
    incomplete = dict(loaded)
    incomplete.pop("metadata")
    joblib.dump(incomplete, missing_key)
    with pytest.raises(ValueError, match="缺少必要内容"):
        load_bundle(missing_key)


def test_scored_transactions_and_make_alert_queue_enforce_capacity():
    frame = make_demo_data(100)
    scores = np.linspace(0.30, 0.79, 100)
    # 全部处于 [0.2, 0.9) 的中风险区间，在 2% 容量上限下只应保留得分最高的 2 笔复核。
    scored = scored_transactions(frame, scores, 0.2, 0.9, review_capacity=0.02)
    assert (scored["处置动作"] == "复核").sum() == 2
    assert (scored["处置动作"] == "放行").sum() == 98
    assert scored.loc[scored["处置动作"] == "复核", "风险评分"].min() == pytest.approx(scores[-2])

    # review_capacity=0.0（falsy 值）同样必须严格生效，不得跳过截断。
    zero_cap = scored_transactions(frame, scores, 0.2, 0.9, review_capacity=0.0)
    assert (zero_cap["处置动作"] == "复核").sum() == 0

    # make_alert_queue 排序：拦截优先于复核，同动作按风险评分降序。
    mixed_scores = np.array([0.5, 0.95, 0.85, 0.92, 0.1])
    mixed = scored_transactions(frame.iloc[:5], mixed_scores, 0.4, 0.9)
    queue = make_alert_queue(mixed)
    assert queue["处置动作"].tolist() == ["拦截", "拦截", "复核", "复核"]
    assert queue["优先级序号"].tolist() == [1, 2, 3, 4]
    assert queue["风险评分"].tolist() == [0.95, 0.92, 0.85, 0.5]


def test_score_csv_truncates_100_mid_risk_rows_to_review_capacity(tmp_path):
    sample, probs, bundle_path, _, _ = _make_mid_risk_frame_and_bundle(tmp_path, n=100, review_capacity=0.02)
    input_csv = tmp_path / "input.csv"
    output_csv = tmp_path / "queue.csv"
    sample.to_csv(input_csv, index=False)

    queue = score_csv(input_csv, bundle_path, output_csv)
    assert output_csv.is_file()
    assert len(queue) == 2
    assert (queue["处置动作"] == "复核").all()
    top2_expected = np.sort(probs)[-2:][::-1]
    assert np.allclose(queue["风险评分"].to_numpy(), top2_expected)

    disk_queue = pd.read_csv(output_csv)
    assert disk_queue.columns.tolist() == ["优先级序号", "Time", "Amount", "风险评分", "处置动作"]
    assert len(disk_queue) == 2

    with pytest.raises(ValueError, match="不能覆盖"):
        score_csv(input_csv, bundle_path, input_csv)


def test_run_py_score_cli_end_to_end(tmp_path):
    sample, probs, bundle_path, _, _ = _make_mid_risk_frame_and_bundle(tmp_path, n=100, review_capacity=0.02)
    input_csv = tmp_path / "cli_input.csv"
    output_csv = tmp_path / "cli_queue.csv"
    sample.to_csv(input_csv, index=False)

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "run.py"),
            "score",
            "--input",
            str(input_csv),
            "--bundle",
            str(bundle_path),
            "--output",
            str(output_csv),
        ],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=True,
    )
    assert proc.returncode == 0
    queue = pd.read_csv(output_csv)
    assert queue.columns.tolist() == ["优先级序号", "Time", "Amount", "风险评分", "处置动作"]
    assert len(queue) == 2
    assert np.allclose(queue["风险评分"].to_numpy(), np.sort(probs)[-2:][::-1])

    # 覆盖输入 CSV 必须以退出码 2 失败。
    bad = subprocess.run(
        [
            sys.executable,
            str(ROOT / "run.py"),
            "score",
            "--input",
            str(input_csv),
            "--bundle",
            str(bundle_path),
            "--output",
            str(input_csv),
        ],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=False,
    )
    assert bad.returncode == 2


# ---------------------------------------------------------------------------
# experiments.py: bootstrap_intervals, score_psi, deduplication_check
# ---------------------------------------------------------------------------


def test_bootstrap_intervals_ordering_and_bounds():
    rng = np.random.default_rng(123)
    y = np.array([0] * 180 + [1] * 20)
    # 制造轻度重叠，验证置信区间顺序、合理范围且包含点估计。
    scores = np.where(y == 1, rng.uniform(0.35, 0.99, len(y)), rng.uniform(0.0, 0.55, len(y)))
    amounts = rng.uniform(10.0, 200.0, len(y))
    params = CostParameters()
    point_ap = float(average_precision_score(y, scores))
    res = bootstrap_intervals(y, scores, amounts, 0.5, 0.8, params, seed=42, times=np.arange(len(y)) * 60)
    assert res["重采样次数"] == 500
    ap_lo, ap_hi = res["测试PR-AUC_95%CI"]
    sav_lo, sav_hi = res["策略成本降幅_95%CI"]
    assert 0.0 <= ap_lo <= point_ap <= ap_hi <= 1.0 + 1e-12
    assert ap_lo < ap_hi
    assert ap_lo > 0.50
    assert sav_lo < sav_hi <= 1.0 + 1e-12
    assert sav_lo > 0.0

    with pytest.raises(ValueError, match="正常与欺诈"):
        bootstrap_intervals(np.zeros(10), np.linspace(0, 1, 10), np.ones(10), 0.5, 0.8, params, times=np.arange(10))


def test_score_psi_stable_vs_shifted():
    rng = np.random.default_rng(0)
    train = rng.uniform(0.0, 1.0, 2000)
    same = rng.uniform(0.0, 1.0, 2000)
    shifted = np.clip(rng.normal(0.85, 0.08, 2000), 0.0, 1.0)

    stable = score_psi(train, same)
    assert stable["评分PSI"] < 0.05
    assert stable["状态"] == "稳定"
    assert sum(b["训练占比"] for b in stable["分箱"]) == pytest.approx(1.0)
    assert sum(b["测试占比"] for b in stable["分箱"]) == pytest.approx(1.0)

    drift = score_psi(train, shifted)
    assert drift["评分PSI"] > 0.25
    assert drift["状态"] == "明显漂移"

    with pytest.raises(ValueError, match="0 到 1"):
        score_psi(train, np.array([1.2, 0.5]))


def test_deduplication_check_drops_duplicates_and_returns_expected_structure():
    frame = make_demo_data(400, seed=11)
    # 人为在训练集中加入 10 行完全重复记录。
    train = pd.concat([frame.iloc[:250], frame.iloc[:10]], ignore_index=True)
    val = frame.iloc[250:325].reset_index(drop=True)
    test = frame.iloc[325:].reset_index(drop=True)
    for part in (train, val, test):
        if part["Class"].nunique() < 2:
            part.loc[0, "Class"] = 1
            part.loc[1, "Class"] = 0

    models = {
        "logistic": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ]).fit(train[RAW_FEATURES], train["Class"])
    }
    val_scores = {"logistic": models["logistic"].predict_proba(val[RAW_FEATURES])[:, 1]}
    test_scores = {"logistic": models["logistic"].predict_proba(test[RAW_FEATURES])[:, 1]}

    res = deduplication_check(
        train, val, test, models, val_scores, test_scores, trees=10, seed=42, selected="logistic",
        policy={"复核阈值": 0.2, "拦截阈值": 0.8}, parameters=CostParameters(),
    )
    assert res["剔除训练重复行"] == 10
    assert len(res["模型对照"]) == 1
    row = res["模型对照"][0]
    assert row["模型"] == "logistic"
    assert row["验证变化"] == pytest.approx(row["去重验证PR-AUC"] - row["原验证PR-AUC"])
    assert row["测试变化"] == pytest.approx(row["去重测试PR-AUC"] - row["原测试PR-AUC"])
    assert 0.0 <= row["去重测试PR-AUC"] <= 1.0


# ---------------------------------------------------------------------------
# fraud_model.py: validate_transactions, apply_review_limit, summarize_layers
# ---------------------------------------------------------------------------


def test_validate_transactions_errors_on_missing_nan_and_non_binary_labels():
    frame = make_demo_data(20)
    assert len(validate_transactions(frame, require_labels=True)) == 20

    with pytest.raises(ValueError, match="缺少字段"):
        validate_transactions(frame.drop(columns=["V1"]))

    with_nan = frame.copy()
    with_nan.loc[3, "V5"] = np.nan
    with pytest.raises(ValueError, match="V5"):
        validate_transactions(with_nan)

    non_binary = frame.copy()
    non_binary.loc[0, "Class"] = 2
    with pytest.raises(ValueError, match="0 或 1"):
        validate_transactions(non_binary, require_labels=True)


def test_apply_review_limit_keeps_exact_top_k_and_validates_capacity():
    actions = np.array(["复核", "拦截", "复核", "复核", "放行", "复核", "复核", "放行", "放行", "放行"])
    scores = np.array([0.40, 0.99, 0.72, 0.55, 0.10, 0.81, 0.65, 0.05, 0.02, 0.01])
    # len=10, capacity=0.2 -> limit=2，应保留 0.81 (idx 5) 与 0.72 (idx 2)，其余复核降级放行，拦截不变。
    limited = apply_review_limit(actions, scores, 0.2)
    assert limited[1] == "拦截"
    assert limited[5] == "复核"
    assert limited[2] == "复核"
    assert (limited == "复核").sum() == 2
    assert limited[0] == "放行" and limited[3] == "放行" and limited[6] == "放行"

    with pytest.raises(ValueError, match="0到1"):
        apply_review_limit(actions, scores, 1.5)


def test_summarize_layers_cost_and_savings_consistency():
    y = np.array([0, 1, 0, 1, 0, 1])
    actions = np.array(["放行", "放行", "复核", "复核", "拦截", "拦截"])
    allow = np.array([0.0, 100.0, 0.0, 80.0, 0.0, 50.0])
    review = np.array([1.5, 11.5, 2.0, 12.0, 1.5, 9.0])
    block = np.array([6.0, 0.0, 6.0, 0.0, 6.0, 0.0])
    layers = summarize_layers(y, actions, (allow, review, block))
    assert [row["处置动作"] for row in layers] == ["放行", "复核", "拦截"]
    assert sum(row["交易笔数"] for row in layers) == len(y)
    assert sum(row["实际欺诈数"] for row in layers) == int(y.sum())
    total_layer_cost = sum(row["分层成本"] for row in layers)
    total_savings = sum(row["减损贡献"] for row in layers)
    assert total_savings == pytest.approx(float(allow.sum()) - total_layer_cost)
    assert layers[0]["减损贡献"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# sql_analysis.py: non-numeric extra columns + arbitrary column NaN count
# ---------------------------------------------------------------------------


@pytest.mark.postgres
def test_sql_analysis_counts_all_column_nans_and_handles_non_numeric_collisions():
    frame = pd.DataFrame({
        "Time": [10.0, 10.0, 10.0, 20.0],
        "Amount": [50.0, 50.0, 50.0, np.nan],
        "Class": [0, 0, 0, 1],
        "V1": [np.nan, np.nan, 1.2, 0.5],
        "merchant": ["alpha", "alpha", "beta", None],
        "is_vip": [True, True, False, True],
    })
    summary, _ = analyze_transactions(frame)
    # 缺失分布：Amount(1) + V1(2) + merchant(1) = 4
    assert summary["执行后端"] == "PostgreSQL"
    assert summary["缺失值总数"] == 4
    assert summary["关键列缺失"] == {"Time": 0, "Amount": 1, "Class": 0}
    assert summary["三列键重复行数"] == 2
    assert summary["重复行数"] == 1
    bands = [row["金额区间"] for row in summary["金额分箱"]]
    assert "缺失" in bands
    assert bands[-1] == "缺失"


# ---------------------------------------------------------------------------
# dashboard.py: P0-3 & P0-4 regression tests via AppTest
# ---------------------------------------------------------------------------


def test_dashboard_handles_none_cost_empty_features_and_dynamic_copy(monkeypatch):
    report = _base_report_copy()
    # 构造与 ULB 不同的数据口径以验证全部动态文案与边界守卫
    report["SQL数据概况"]["小时画像口径"]["排除末小时"] = False
    report["SQL数据概况"]["金额分箱"] = []
    report["模型比较"] = [
        {"模型": "logistic", "验证PR-AUC": 0.6100, "验证ROC-AUC": 0.7200},
        {"模型": "xgboost", "验证PR-AUC": 0.6500, "验证ROC-AUC": 0.8100},
    ]
    report["误差分析"] = {
        "漏判": {"笔数": 0, "交易金额合计": 0.0, "直接漏放损失": 0.0},
        "误报": {"笔数": 5, "交易金额合计": 100.0},
        "漏放损失前3笔占比": None,
    }
    report["稳健性检验"]["去重敏感性"]["模型对照"] = [
        {
            "模型": "logistic",
            "原验证PR-AUC": 0.6100,
            "去重验证PR-AUC": 0.6900,
            "验证变化": 0.0800,
            "原测试PR-AUC": 0.9400,
            "去重测试PR-AUC": 0.9600,
            "测试变化": 0.0200,
        },
        {
            "模型": "xgboost",
            "原验证PR-AUC": 0.6500,
            "去重验证PR-AUC": 0.6400,
            "验证变化": -0.0100,
            "原测试PR-AUC": 0.9500,
            "去重测试PR-AUC": 0.9300,
            "测试变化": -0.0200,
        },
    ]
    report["策略"]["相对全部放行成本变化"] = None
    report["测试成本"]["相对全部放行成本变化"] = None
    for row in report["成本敏感性分析"]:
        row["复核笔数"] = 10
        row["拦截笔数"] = 5
    report["分层复盘"] = [
        {"处置动作": "放行", "交易笔数": 100, "实际欺诈数": 0, "命中率": 0.0, "分层成本": 0.0, "减损贡献": 0.0},
        {"处置动作": "复核", "交易笔数": 10, "实际欺诈数": 2, "命中率": 0.2, "分层成本": 20.0, "减损贡献": 120.0},
        {"处置动作": "拦截", "交易笔数": 5, "实际欺诈数": 0, "命中率": 0.0, "分层成本": 30.0, "减损贡献": -30.0},
    ]
    report["成本假设"]["欺诈损失倍数"] = 8.0
    report["成本假设"]["单笔人工复核费用"] = 25.0
    report["成本假设"]["单笔误拦成本"] = 40.0
    report["成本假设"]["复核容量"] = 0.15
    report["LR系数"] = []
    report["特征重要性"] = []

    app = _run_dashboard_with_report(monkeypatch, report)
    assert not app.exception
    overview_md = "\n".join(el.value for el in app.markdown)
    assert "保留全部小时" in overview_md
    assert "已剔除末小时" not in overview_md

    app.radio[0].set_value("模型评估").run()
    assert not app.exception
    models_md = "\n".join(el.value for el in app.markdown)
    assert "ROC-AUC 范围 0.7200–0.8100" in models_md
    assert "均超 0.98" not in models_md
    assert "零漏判" in models_md
    assert "最大绝对波动 0.0800" in models_md
    assert "选型由" in models_md

    app.radio[0].set_value("风险策略").run()
    assert not app.exception
    policy_md = "\n".join(el.value for el in app.markdown)
    assert "全部场景均保留人工复核层" in policy_md
    assert "复核层净减损 +120.00" in policy_md
    assert "拦截层净增成本 -30.00" in policy_md
    # 验证敏感性明细与假设 Tab 中的成本变化格式化为 "—" 而非崩溃。
    assert any(df.value["成本变化"].eq("—").all() for df in app.dataframe if "成本变化" in df.value.columns)
    # 验证 What-If 滑块动态上限不越界且导出工单 Tab 无异常
    assert len(app.slider) == 4
    slider_values = {s.label: (s.value, s.max) for s in app.slider}
    assert slider_values["欺诈损失倍数"] == (8.0, 8.0)
    assert slider_values["单笔人工复核费用"] == (25.0, 25.0)
    assert slider_values["单笔误拦成本"] == (40.0, 40.0)
    assert slider_values["复核容量上限（%）"] == (pytest.approx(15.0), pytest.approx(15.0))

    app.radio[0].set_value("特征解释").run()
    assert not app.exception
    assert any("暂无特征重要性数据" in el.value for el in app.info)


def test_dashboard_ai_offline_fallback_displays_warning():
    app = AppTest.from_file(DASHBOARD_PATH, default_timeout=90).run()
    app.radio[0].set_value("AI 分析").run()
    assert not app.exception
    app.session_state["ai_result"] = (
        "测试降级问题",
        {
            "mode": "offline-fallback",
            "answer": "这是降级后的离线分析摘要。",
            "sources": ["测试指标"],
            "error": "在线服务请求失败，已生成同主题的离线分析。",
        },
    )
    app.run()
    assert not app.exception
    assert any("离线降级" in el.value for el in app.markdown)
    assert any("在线服务请求失败" in el.value for el in app.warning)

def test_score_psi_validation_quantiles_have_known_contributions():
    res = score_psi([0.1, 0.3, 0.7, 0.9], [0, 0.2, 0.4, 1], bins=2, reference_name="验证")
    low, high = res["分箱"]
    assert low["分数上界"] == high["分数下界"] == 0.5
    assert [row["验证占比"] for row in res["分箱"]] == [0.5, 0.5]
    assert [row["测试占比"] for row in res["分箱"]] == [0.75, 0.25]
    assert low["PSI贡献"] == pytest.approx(0.25 * np.log(1.5))
    assert res["评分PSI"] == pytest.approx(0.25 * np.log(3))


def test_bootstrap_whole_unequal_time_blocks_and_resampled_capacity():
    # 乱序的两个时间块，第一块 2 笔，第二块 3 笔。重复抽中第一块时 4 笔仅可复核 1 笔。
    args = ([1, 0, 0, 1, 0], [0.7, 0.6, 0.1, 0.1, 0.6], [100] * 5, 0.5, 0.9)
    times = [599, 600, 0, 600, 1199]
    limited = bootstrap_intervals(*args, CostParameters(review_capacity=0.25), times=times)
    assert limited["重采样方式"] == "非重叠时间块 Bootstrap"
    assert (limited["非空块数"], limited["时间块秒数"], limited["单类重抽次数"]) == (2, 600, 0)
    assert limited["复核容量约束"] is True
    assert limited["复核容量"] == 0.25
    assert limited["测试PR-AUC_95%CI"] == pytest.approx([1 / 3, 1])
    assert limited["策略成本降幅_95%CI"] == pytest.approx([1 - 201.56 / 200, 1 - 111.5 / 200])
    none = bootstrap_intervals(*args, CostParameters(review_capacity=0), times=times)
    assert none["策略成本降幅_95%CI"] == [0, 0]


def test_bootstrap_single_class_draws_and_zero_baseline(monkeypatch):
    monkeypatch.setattr("experiments.BOOTSTRAP_RESAMPLES", 10)
    args = ([1, 0], [0.7, 0.6], [0, 0], 0.5, 0.9, CostParameters(min_fraud_loss=0))
    result = bootstrap_intervals(*args, times=[599, 600])
    assert result["测试PR-AUC_95%CI"] == [1, 1]
    assert result["策略成本降幅_95%CI"] == [None, None]
    # seed=42 的前 15 轮中，第 5–8、13 轮重复抽中同一块。
    assert result["单类重抽次数"] == 5
    with pytest.raises(ValueError, match="两个非空时间块"):
        bootstrap_intervals(*args, times=[0, 599])
    for invalid in ([0], [1, -1], [0, np.nan]):
        with pytest.raises(ValueError, match="时间"):
            bootstrap_intervals(*args, times=invalid)


def test_segment_dedup_cost_and_false_alerts_are_computed_after_capacity():
    data = pd.DataFrame(0.0, index=range(5), columns=RAW_FEATURES)
    data["Time"] = [5, 5, 6, 7, 8]
    data["Class"] = [0, 0, 0, 1, 0]
    data["Amount"] = [30, 30, 30, 100, 20]
    policy = {"复核阈值": 0.5, "拦截阈值": 0.9}
    rows = _segment_sensitivity(data, [0.95, 0.95, 0.95, 0.8, 0.6], policy, CostParameters(review_capacity=0.25))
    assert [row["口径"] for row in rows] == ["原始", "全字段去重", "特征去重"]
    assert [row["剔除笔数"] for row in rows] == [0, 1, 2]
    assert [row["PR-AUC"] for row in rows] == pytest.approx([1 / 4, 1 / 3, 1 / 2])
    assert [row["复核笔数"] for row in rows] == [1, 1, 0]
    assert [row["工单笔数"] for row in rows] == [4, 3, 1]
    assert [row["误报工单笔数"] for row in rows] == [3, 2, 1]
    assert [row["模拟成本"] for row in rows] == pytest.approx([29.5, 23.5, 106])
    # 同特征、不同标签时保留首笔，不能借助真实标签挑选样本。
    data["Amount"] = 30
    rows = _segment_sensitivity(data, [0.95] * 5, policy, CostParameters())
    assert rows[-1]["PR-AUC"] is None
    assert rows[-1]["欺诈笔数"] == 0
    assert rows[-1]["误报工单笔数"] == 1


# ---------------------------------------------------------------------------
# dashboard.py: P1 & P2 regression tests via AppTest
# ---------------------------------------------------------------------------


def test_dashboard_psi_three_tier_styles_and_oos_primary(monkeypatch):
    for psi_val, status, expected_cls, expected_dot in (
        (0.0076, "稳定", "status-pill good", "#10B981"),
        (0.1500, "轻度漂移", "status-pill warn", "#F59E0B"),
        (0.3200, "明显漂移", "status-pill danger", "#F43F5E"),
    ):
        report = _base_report_copy()
        report["分布监控"]["验证集对比测试集"]["评分PSI"] = psi_val
        report["分布监控"]["验证集对比测试集"]["状态"] = status
        app = _run_dashboard_with_report(monkeypatch, report)
        app.radio[0].set_value("模型评估").run()
        assert not app.exception
        md = "\n".join(el.value for el in app.markdown)
        assert "评分 PSI（验证 vs 测试）" in md
        assert expected_cls in md
        assert expected_dot in md
        assert "训练对照 PSI 0.0950" in md


def test_dashboard_artifact_consistency_warnings(monkeypatch):
    real_read_csv = pd.read_csv

    def fake_read_csv(path, *args, **kwargs):
        name = Path(str(path)).name
        if name == "hour_profile.csv":
            return pd.DataFrame({"相对小时": [0], "交易笔数": [1], "欺诈笔数": [0], "欺诈率": [0.0], "平均金额": [10.0]})
        if name == "alert_queue.csv":
            return pd.DataFrame({"优先级序号": [1], "Time": [1], "Amount": [10.0], "风险评分": [0.9], "处置动作": ["拦截"]})
        if name == "test_scores.csv":
            return pd.DataFrame({"Time": [1], "Amount": [10.0], "欺诈标签": [0], "风险评分": [0.1]})
        return real_read_csv(path, *args, **kwargs)

    st.cache_data.clear()
    monkeypatch.setattr(pd, "read_csv", fake_read_csv)
    app = AppTest.from_file(DASHBOARD_PATH, default_timeout=90).run()
    assert not app.exception
    warn_text = "\n".join(el.value for el in app.warning)
    assert "hour_profile.csv" in warn_text
    assert "alert_queue.csv" in warn_text
    assert "test_scores.csv" in warn_text


def test_dashboard_amount_bins_include_missing_band_and_review_rate_precision(monkeypatch):
    report = _base_report_copy()
    report["SQL数据概况"]["金额分箱"].append(
        {"金额区间": "缺失", "欺诈标签": 0, "交易笔数": 3, "平均金额": None}
    )
    app = _run_dashboard_with_report(monkeypatch, report)
    assert not app.exception
    overview_md = "\n".join(el.value for el in app.markdown)
    assert "0.244%" in overview_md

    app.radio[0].set_value("风险策略").run()
    assert not app.exception
    policy_md = "\n".join(el.value for el in app.markdown)
    assert "0.244%" in policy_md


def test_dashboard_models_shows_block_bootstrap_dedup_and_avg_gain(monkeypatch):
    report = _base_report_copy()
    app = _run_dashboard_with_report(monkeypatch, report)
    app.radio[0].set_value("模型评估").run()
    assert not app.exception
    models_md = "\n".join(el.value for el in app.markdown)
    assert "非重叠时间块 Bootstrap" in models_md
    assert "600s · 37 块" in models_md
    assert "[0.6304, 0.8831]" in models_md
    assert "[41.35%, 79.69%]" in models_md
    assert "每轮限容 2%" in models_md
    assert any(df.value.columns.tolist()[:2] == ["数据段", "口径"] for df in app.dataframe)

    app.radio[0].set_value("特征解释").run()
    assert not app.exception
    feat_md = "\n".join(el.value for el in app.markdown)
    assert "平均分裂增益占比" in feat_md

