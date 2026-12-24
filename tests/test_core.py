import json
import re

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from ai_assistant import AIConfig, answer_question, load_ai_config, load_report, normalize_answer
from experiments import analyze_errors, risk_score_histogram, run_experiment, score_psi
from fraud_model import (
    RAW_FEATURES,
    CostParameters,
    choose_policy,
    classification_metrics,
    classify_actions,
    cost_of_actions,
    make_demo_data,
    time_split,
)
from scoring import load_bundle, predict_scores
from sql_analysis import analyze_transactions, load_database_url


def test_time_split_is_chronological_and_timestamp_safe():
    frame = make_demo_data(1000)
    frame["Time"] = (frame.Time // 3).astype(int)
    train, validation, test = time_split(frame)
    assert train.Time.max() < validation.Time.min()
    assert validation.Time.max() < test.Time.min()
    assert len(train) + len(validation) + len(test) == len(frame)
    unique_times = frame.Time.nunique()
    assert train.Time.nunique() == int(unique_times * 0.70)
    assert train.Time.nunique() + validation.Time.nunique() == int(unique_times * 0.85)


def test_cost_policy_respects_review_capacity():
    result = choose_policy([0, 1, 0, 1, 0], [0.1, 0.9, 0.4, 0.7, 0.2], amounts=[5, 10, 5, 10, 5])
    assert result["复核率"] <= CostParameters().review_capacity


def test_cost_of_actions_accounts_for_missed_fraud():
    result = cost_of_actions([0, 1], [0.1, 0.2], 0.5, 0.9)
    assert result["预计漏放欺诈"] == 1
    assert result["模拟成本"] > 0


def test_histogram_labels_follow_dynamic_threshold_edges():
    scores = np.array([0.0, 0.05, 0.2, 0.5, 0.50001, 0.8, 0.9, 1.0])
    for review, block in ((0.2, 0.9), (0.5, 0.5), (0.5, 0.50001), (0.5, 1.0), (1.0, 1.0)):
        bins = risk_score_histogram(scores, review, block)
        assert sum(row["交易笔数"] for row in bins) == len(scores)
        assert sum(row["占比"] for row in bins) == pytest.approx(1.0)
        assert len({row["风险区间"] for row in bins}) == len(bins)
        counts = cost_of_actions(np.zeros(len(scores)), scores, review, block)
        for action in ("放行", "复核", "拦截"):
            assert sum(row["交易笔数"] for row in bins if row["处置"] == action) == counts[f"{action}笔数"]
    bins = risk_score_histogram(scores, 0.2, 0.9)
    assert bins[0]["风险区间"] == "0.00%–5.00%"


def test_policy_quantile_grid_has_dense_upper_tail():
    from fraud_model import choose_policy

    labels = np.array([0] * 98 + [1] * 2)
    scores = np.linspace(0.98, 1.0, len(labels))
    result = choose_policy(labels, scores, amounts=np.ones(len(labels)))
    assert result["拦截阈值"] >= 0.98


@pytest.mark.postgres
def test_postgres_eda_summarizes_rows_missing_and_duplicates():
    frame = make_demo_data(100)
    frame.loc[0, "Amount"] = np.nan
    frame = pd.concat([frame, frame.iloc[[2]]], ignore_index=True)
    summary, hourly = analyze_transactions(frame)
    assert summary["交易总数"] == len(frame)
    assert summary["缺失值总数"] == 1
    assert summary["重复行数"] == 1
    assert summary["执行后端"] == "PostgreSQL"
    assert {"相对小时", "欺诈率"}.issubset(hourly.columns)


def test_sql_analysis_rejects_missing_database_url_and_invalid_inputs():
    with pytest.raises(ValueError, match="缺少字段"):
        analyze_transactions(pd.DataFrame({"Time": [0.0], "Amount": [10.0]}))
    with pytest.raises(ValueError, match="不能为空"):
        analyze_transactions(pd.DataFrame(columns=["Time", "Amount", "Class"]))
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        load_database_url(environ={})


@pytest.mark.postgres
def test_postgres_eda_edge_cases_null_empty_neg_zero_and_time_bounds():
    frame = pd.DataFrame({
        "Time": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3600.0 + 1800.0],
        "Amount": [0.0, -0.0, 10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 30.0],
        "Class": [0, 0, 1, 1, 1, 1, 0, 0, 0, 1],
        "note": ["", "", "", None, None, r'\N,"a"' + "\nb", "x", "x", "x", "end"],
        "mixed": [1, 1, "a", "a", "a", "a", 1, "1", True, None],
        "raw": [b"\x00\x01", b"\x00\x01", b"z", b"z", b"z", b"z", b"k", b"k", b"k", None],
        "metric": [np.nan, np.nan, 1.5, 1.5, 1.5, 1.5, 0.0, 0.0, 0.0, 2.0],
    })
    summary, hourly = analyze_transactions(frame)
    assert summary["执行后端"] == "PostgreSQL"
    # row 0 & 1: 0.0 == -0.0, "" == "", 1 == 1, b"\x00\x01" == b"\x00\x01", NaN == NaN -> 1 duplicate
    # row 2 ("") vs row 3 & 4 (None): "" != None, row 3 == row 4 -> 1 duplicate
    # row 6, 7, 8: mixed [1, "1", True] are distinct -> 0 duplicates
    assert summary["重复行数"] == 2
    assert summary["小时画像口径"]["末小时"] == 1
    assert summary["小时画像口径"]["末小时覆盖秒数"] == pytest.approx(1800.0)
    assert summary["小时画像口径"]["排除末小时"] is False
    assert hourly["相对小时"].tolist() == [0, 1]

    # 负数时间截断向零取整（-3599 -> 0, -3601 -> -1），与原口径一致
    neg_frame = pd.DataFrame({"Time": [-3601.0, -3599.0], "Amount": [12.0, 24.0], "Class": [0, 1]})
    neg_summary, neg_hourly = analyze_transactions(neg_frame)
    assert neg_summary["小时画像口径"]["末小时"] == 0
    assert neg_summary["小时画像口径"]["排除末小时"] is True
    assert neg_hourly["相对小时"].tolist() == [-1]

    # 全 NULL Time 不报错
    null_time_frame = pd.DataFrame({"Time": [np.nan, np.nan], "Amount": [5.0, np.nan], "Class": [0, 1]})
    null_summary, null_hourly = analyze_transactions(null_time_frame)
    assert null_summary["关键列缺失"] == {"Time": 2, "Amount": 1, "Class": 0}
    assert null_summary["小时画像口径"]["末小时"] is None
    assert null_summary["小时画像口径"]["末小时覆盖秒数"] is None
    assert null_summary["小时画像口径"]["排除末小时"] is False
    assert null_hourly.empty


def test_ai_without_key_returns_real_static_summary():
    report = {
        "总笔数": 10,
        "欺诈笔数": 1,
        "测试指标": {"平均精确率AP": 0.5, "ROC-AUC": 0.7},
        "测试成本": {"复核率": 0.01, "模拟成本": 4, "全部放行模拟成本": 10, "相对全部放行成本变化": -0.6},
    }
    answer = answer_question("摘要", report, environ={})
    assert answer["mode"] == "offline"
    assert "0.5000" in answer["answer"]
    assert_natural_answer(answer["answer"])


def assert_natural_answer(answer):
    assert 280 <= len(re.findall(r"[一-龥]", answer)) <= 400
    assert not any(symbol in answer for symbol in ("【", "】", "[", "]", "#", "|"))
    assert all(term not in answer for term in ("抓手", "闭环", "赋能", "痛点", "值得注意的是", "综上所述", "总而言之"))


@pytest.mark.parametrize(
    ("question", "expected_text", "expected_source"),
    [
        ("逻辑回归和 XGBoost 在验证集表现如何？", "ROC-AUC", "模型比较"),
        ("测试集漏判和误报情况如何？", "直接漏放损失", "误差分析"),
        ("测试集复核容量使用了多少？", "设定容量", "冻结阈值"),
        ("测试集模拟成本由哪些部分构成？", "预计误拦损失", "测试成本"),
        ("哪些特征对风控评分影响最明显？", "XGBoost 原生特征重要性", "特征重要性"),
    ],
)
def test_ai_presets_use_the_new_report_in_natural_language(question, expected_text, expected_source):
    result = answer_question(question, load_report(), environ={})
    assert result["mode"] == "offline"
    assert expected_text in result["answer"]
    assert expected_source in result["sources"]
    assert_natural_answer(result["answer"])


def test_ai_config_supports_both_prefixes_and_priority():
    config = load_ai_config(
        environ={"OPENAI_API_KEY": "test-key", "AI_TIMEOUT_SECONDS": "500"},
        secrets={"AI_MODEL": "secret-model"},
    )
    assert config.api_key == "test-key"
    assert config.model == "secret-model"
    assert config.timeout == 300
    assert "test-key" not in repr(config)
    assert load_ai_config(environ={"AI_API_KEY": "your-key"}).api_key == ""
    openai_config = load_ai_config(
        environ={
            "OPENAI_API_KEY": "openai-key",
            "OPENAI_BASE_URL": "https://api.example.test/v1",
            "OPENAI_MODEL": "openai-model",
        }
    )
    assert openai_config.ready
    assert openai_config.base_url == "https://api.example.test/v1"
    assert openai_config.model == "openai-model"


def test_ai_service_errors_fall_back_without_raising():
    report = {
        "总笔数": 10,
        "欺诈笔数": 1,
        "测试指标": {"平均精确率AP": 0.5, "ROC-AUC": 0.7},
        "测试成本": {"复核率": 0.01, "模拟成本": 4, "全部放行模拟成本": 10, "相对全部放行成本变化": -0.6},
    }
    result = answer_question(
        "测试成本",
        report,
        environ={},
        config=AIConfig("secret", "https://example.test/v1", "model"),
        transport=lambda *args: (_ for _ in ()).throw(TimeoutError()),
    )
    assert result["mode"] == "offline-fallback"


def test_normalize_answer_downgrades_markdown_headings():
    answer = normalize_answer("## 1. 数据口径\n结论\n### 风险边界")
    assert answer == "**1. 数据口径**\n结论\n**风险边界**"
    assert "#" not in answer


def test_ai_payload_enforces_length_and_qwen_thinking_limits():
    payloads = []
    report = {
        "总笔数": 10,
        "欺诈笔数": 1,
        "测试指标": {"平均精确率AP": 0.5, "ROC-AUC": 0.7},
        "测试成本": {"复核率": 0.01, "模拟成本": 4, "全部放行模拟成本": 10, "相对全部放行成本变化": -0.6},
    }

    def transport(_url, payload, _headers, _timeout):
        payloads.append(payload)
        return {"choices": [{"message": {"content": "【核心结论】结论。"}}]}

    result = answer_question(
        "概览",
        report,
        config=AIConfig("key", "https://dashscope.example/v1", "qwen-test"),
        transport=transport,
    )
    assert result["mode"] == "ai"
    assert payloads[0]["max_tokens"] == 720
    assert payloads[0]["temperature"] == 0.35
    assert payloads[0]["enable_thinking"] is False
    prompt = payloads[0]["messages"][0]["content"]
    assert "280至400个汉字" in prompt
    assert "闭环" in prompt


@pytest.mark.postgres
def test_run_experiment_exports_native_importance_and_simplified_report(tmp_path, monkeypatch):
    frame = make_demo_data(1200)
    train, validation, test = time_split(frame)
    for segment in (train, validation, test):
        if not segment.Class.any():
            fraud_index = frame.index.intersection(segment.index)[0]
            frame.loc[fraud_index, "Class"] = 1
    monkeypatch.setattr("experiments.make_demo_data", lambda _rows, _seed: frame.copy())
    # 独立读取每个特征的平均增益，防止误用累计增益或只在前 15 名内归一化。
    mean_gain = {}
    fit = XGBClassifier.fit

    def capture_gain(self, *args, **kwargs):
        fitted = fit(self, *args, **kwargs)
        mean_gain.update(fitted.get_booster().get_score(importance_type="gain"))
        return fitted

    monkeypatch.setattr(XGBClassifier, "fit", capture_gain)
    report = run_experiment(data_path=None, rows=1200, trees=10, output_dir=tmp_path)
    assert report == json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert report["时间切分"] == {"训练集": 840, "验证集": 180, "测试集": 180}
    assert report["SQL数据概况"]["交易总数"] == 840
    assert report["SQL数据概况"]["执行后端"] == "PostgreSQL"
    assert {row["模型"] for row in report["模型比较"]} == {"logistic", "xgboost"}
    for row in report["模型比较"]:
        assert 0.0 <= row["验证PR-AUC"] <= 1.0
        assert 0.0 <= row["验证ROC-AUC"] <= 1.0
    assert report["策略"]["复核率"] <= CostParameters().review_capacity
    assert len(report["成本敏感性分析"]) == 9
    assert report["重要性方法"] == "XGBoost 平均分裂增益占比（importance_type=gain，按全部特征归一化）"
    assert report["实验配置"]["模型参数"]["xgboost"]["importance_type"] == "gain"
    winner = load_bundle(tmp_path / "artifacts" / "model_bundle.joblib")["model"]
    test_scores = predict_scores(winner, test)
    monitor = report["分布监控"]
    assert monitor["主口径"] == "验证集对比测试集"
    assert monitor["验证集对比测试集"] == score_psi(predict_scores(winner, validation), test_scores, reference_name="验证")
    assert monitor["训练集对比测试集"] == score_psi(predict_scores(winner, train), test_scores)
    assert monitor["分箱"] == monitor["训练集对比测试集"]["分箱"]
    for key, part, expected in (("验证集", validation, report["策略"]), ("测试集", test, report["测试成本"])):
        original = report["稳健性检验"]["去重敏感性"][key][0]
        assert original["笔数"] == len(part)
        assert original["模拟成本"] == pytest.approx(expected["模拟成本"])
        assert original["工单笔数"] == expected["复核笔数"] + expected["拦截笔数"]
    rows = report["特征重要性"]
    assert len(rows) == len({row["特征"] for row in rows}) == 15
    assert {row["特征"] for row in rows} <= set(RAW_FEATURES)
    gains = [row["重要性"] for row in rows]
    for row in rows:
        assert row["重要性"] == pytest.approx(mean_gain.get(row["特征"], 0) / sum(mean_gain.values()), rel=1e-6)
    assert gains == sorted(gains, reverse=True)
    assert 0 <= gains[-1] < gains[0] < 1
    assert 0 < sum(gains) <= 1.0 + 1e-10
    assert not {
        "训练内部切分", "滚动验证", "滚动验证窗口", "金额消融", "选定金额特征", "概率校准", "可靠性分箱"
    } & report.keys()
    assert not {"Brier", "未校准Brier"} & report["测试指标"].keys()
    scores = pd.read_csv(tmp_path / "test_scores.csv")
    assert scores.columns.tolist() == ["Time", "Amount", "欺诈标签", "风险评分", "处置动作"]
    assert len(scores) == sum(row["交易笔数"] for row in report["风险分布"]) == 180
    assert scores["风险评分"].between(0, 1).all()
    assert pd.read_csv(tmp_path / "hour_profile.csv")["交易笔数"].sum() == 840


def test_dashboard_all_pages_render_without_streamlit_exceptions():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
    app = AppTest.from_file(dashboard_path, default_timeout=90).run()
    pages = ("数据概览", "模型评估", "风险策略", "特征解释", "AI 分析")
    for page in pages:
        app.radio[0].set_value(page).run()
        assert not app.exception


def test_ai_preset_selects_question_without_running_analysis():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
    app = AppTest.from_file(dashboard_path, default_timeout=90).run()
    app.radio[0].set_value(app.radio[0].options[-1]).run()
    preset = next(button for button in app.button if button.key == "ai_chip_0")
    assert preset.label == "逻辑回归和 XGBoost 在验证集表现如何？"
    preset.click().run()
    assert "ai_result" not in app.session_state
    assert app.session_state["ai_question"] == preset.label

@pytest.mark.parametrize(
    ("labels", "scores", "expected"),
    [
        ([0, 0], [0, 1], ["放行", "放行"]),
        ([1, 1], [1, 1], ["拦截", "拦截"]),
        ([1, 1], [0, 1], ["拦截", "拦截"]),
        ([0, 1], [0.98, 1], ["放行", "拦截"]),
    ],
)
def test_policy_closed_probability_range(labels, scores, expected):
    policy = choose_policy(labels, scores)
    low, high = policy["复核阈值"], policy["拦截阈值"]
    assert 0 <= low <= high <= 1
    assert classify_actions(scores, low, high).tolist() == expected
    assert policy["模拟成本"] == 0
    assert policy["放行笔数"] == expected.count("放行")
    assert policy["拦截笔数"] == expected.count("拦截")


def test_disabled_threshold_matches_metrics_and_errors():
    assert classify_actions([0.3, 0.9, 1], 0.3, 0.9).tolist() == ["复核", "拦截", "拦截"]
    assert classify_actions([0.3, 1], 0.3, 1).tolist() == ["复核", "复核"]
    with pytest.raises(ValueError, match="阈值"):
        classify_actions([1], 0, np.nextafter(1.0, np.inf))
    segment = pd.DataFrame({"Amount": [5, 10], "Class": [0, 1], "Time": [1, 2]})
    scores = np.ones(2)
    result = classification_metrics(segment.Class, scores, 1)
    assert (result["真阴性"], result["假阴性"], result["真阳性"], result["假阳性"]) == (1, 1, 0, 0)
    errors, missed = analyze_errors(segment, scores, 1, CostParameters())
    assert errors["漏判"]["直接漏放损失"] == 10
    assert errors["误报"]["笔数"] == 0
    assert missed == [{"Time": 2, "Amount": 10, "风险评分": 1.0}]


@pytest.mark.parametrize(("discount", "expected_reviews"), [(1e-12, 0), (1e-7, 2)])
def test_policy_prefers_fewer_reviews_only_within_cost_tolerance(discount, expected_reviews):
    # 同分两笔只能一起决策。全放行成本 5，全拦截 6，全复核 5 - discount。
    result = choose_policy(
        [0, 1], [0.75, 0.75], amounts=[10, 5], review_capacity=1, review_cost=2.22 - discount / 2
    )
    assert result["复核笔数"] == expected_reviews
    assert result["模拟成本"] == pytest.approx(5 - (discount if expected_reviews else 0), abs=1e-14)
