"""中文欺诈风险分析看板。"""

import html
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from ai_assistant import (
    AMOUNT_NAMES,
    MODEL_NAMES,
    AIConfig,
    answer_question,
    build_context,
    feature_name,
    load_ai_config,
)

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "reports" / "latest.json"
BLUE, SKY, INDIGO, AMBER, RED = "#2563EB", "#0EA5E9", "#4F46E5", "#F59E0B", "#E11D48"
PAGES = ("🔍 数据概览", "📊 模型评估", "⚡ 风险策略", "🔬 特征解释", "🤖 AI 分析")
st.set_page_config(page_title="反欺诈风险工作台", page_icon="🛡️", layout="wide")
st.components.v1.html(
    """<script>
try {
  const doc = window.parent.document;
  doc.documentElement.lang = "zh-CN";
  doc.documentElement.translate = false;
  doc.documentElement.setAttribute("class", "notranslate");
  let meta = doc.querySelector('meta[name="google"]');
  if (!meta) {
    meta = doc.createElement("meta");
    meta.name = "google";
    doc.head.appendChild(meta);
  }
  meta.content = "notranslate";
} catch (error) {
  // The parent document can be unavailable in embedded contexts.
}
</script>""",
    height=0,
    width=0,
)
st.markdown(
    """
<style>
.stApp {background:#F8FAFC;color:#0F172A}
[data-testid=stSidebar] {background:#0F172A}
[data-testid=stSidebar] * {color:#e7eff7}
.stRadio [data-testid=stMarkdownContainer] p {color:#e7eff7}
.stRadio [aria-checked="true"] svg {color:#2563EB;fill:#2563EB}
.stButton button[kind="primary"] {background:#2563EB;border-color:#2563EB}
.block-container {max-width:1440px;padding-top:1.5rem}
h1,h2,h3 {color:#0F172A}
div[data-testid=stVerticalBlockBorderWrapper] {background:white;border-color:#E2E8F0;border-radius:10px}
.kpi {background:white;border:1px solid #E2E8F0;border-top:4px solid #2563EB;border-radius:10px;padding:12px;height:100px}
.kpi-label {font-size:12px;color:#64748b}.kpi-value {font-size:24px;font-weight:700;color:#0F172A}
.kpi-note {font-size:12px;color:#64748b}
.badge {display:inline-block;background:#EFF6FF;color:#1D4ED8;padding:5px 8px;border-radius:5px;margin:3px;font-size:12px}
.sidebar-badge {display:block;background:rgba(255,255,255,0.08);border:1px solid rgba(148,163,184,0.28);color:#E2E8F0 !important;padding:7px 10px;border-radius:6px;margin:6px 0;font-size:12px;font-weight:500}
.stProgress [data-testid="stProgressBar"] > div {background:#2563EB}
.st-key-ai-answer {background:#F8FAFC;border:1px solid #E2E8F0;border-left:3px solid #2563EB;border-radius:10px;padding:1rem}
.st-key-ai-answer h1,.st-key-ai-answer h2,.st-key-ai-answer h3 {font-size:.98rem !important;margin:.35rem 0;color:#0F172A}
.st-key-ai-answer p,.st-key-ai-answer li {font-size:.92rem;line-height:1.65;color:#1E293B}
</style>""",
    unsafe_allow_html=True,
)


def card(label, value, note="", color=BLUE):
    st.markdown(
        f'<div class="kpi" style="border-top-color:{color}"><div class="kpi-label">{html.escape(label)}</div><div class="kpi-value">{html.escape(str(value))}</div><div class="kpi-note">{html.escape(note)}</div></div>',
        unsafe_allow_html=True,
    )


def table(rows, formats=None):
    frame = pd.DataFrame(rows)
    for key, spec in (formats or {}).items():
        if key in frame:
            frame[key] = frame[key].map(
                lambda value, format_spec=spec: "-" if pd.isna(value) else format(value, format_spec)
            )
    for key in frame.select_dtypes(include="object"):
        frame[key] = frame[key].map(lambda value: str(value) if not pd.isna(value) else "-")
    st.dataframe(frame, width="stretch", hide_index=True)


@st.cache_data(show_spinner=False)
def load_report(path, modified_ns, size):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_hour_profile(path, modified_ns, size):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def risk_distribution_frame(rows):
    frame = pd.DataFrame(rows)
    frame["标签"] = [f"{n:,} ({p:.1%})" for n, p in zip(frame["交易笔数"], frame["占比"], strict=True)]
    return frame


@st.cache_data(show_spinner=False)
def sql_amount_bins_frame(rows):
    frame = pd.DataFrame(rows)
    frame["标签"] = frame["欺诈标签"].map({0: "正常", 1: "欺诈"})
    return frame


@st.cache_data(show_spinner=False)
def calibration_frame(rows):
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def cost_sensitivity_frame(rows):
    frame = pd.DataFrame(rows)
    frame["欺诈倍数"] = frame["欺诈损失倍数"].astype(str) + "×"
    frame["误拦费用"] = frame["误拦成本"].astype(str)
    return frame


@st.cache_data(show_spinner=False)
def feature_chart_frame(rows, signed=False):
    frame = pd.DataFrame(rows[:10]).copy()
    frame["特征"] = frame["特征"].map(feature_name)
    if signed:
        maximum = float(frame["系数"].abs().max())
        extent = maximum * 1.3 or 1.0
        frame["方向"] = frame["系数"].map(lambda value: "正向" if value >= 0 else "负向")
        frame["标签位置"] = frame["系数"].map(lambda value: value + extent * 0.04 if value >= 0 else value - extent * 0.04)
        frame["数值标签"] = frame["系数"].map(lambda value: f"{value:+.2f}")
    else:
        maximum = float(frame["重要性"].max())
        extent = maximum * 1.2 or 1.0
        frame["标签位置"] = frame["重要性"] + extent * 0.035
        frame["数值标签"] = frame["重要性"].map(lambda value: f"{value:.2f}")
    return frame, extent


@st.cache_data(show_spinner=False)
def feature_detail_frame(rows):
    return pd.DataFrame(rows[:10]).assign(特征=lambda frame: frame["特征"].map(feature_name))


def chart(view, height=230):
    st.altair_chart(
        view.properties(height=height, background="#fff")
        .configure_view(stroke="#e5edf4")
        .configure_axis(labelColor="#52667a", gridColor="#edf2f7"),
        width="stretch",
        theme=None,
    )


def model_name(value):
    return MODEL_NAMES.get(value, value)


@st.cache_data(show_spinner=False)
def model_frame(rows):
    frame = pd.DataFrame(rows)
    if "模型" in frame:
        frame["模型"] = frame["模型"].map(model_name)
    if "金额特征" in frame:
        frame["金额特征"] = frame["金额特征"].map(AMOUNT_NAMES)
    return frame


def header(title, subtitle):
    st.title(title)
    st.caption(subtitle)


def overview(report, hour_profile):
    metrics, cost = report["测试指标"], report["测试成本"]
    n, fraud = report["总笔数"], report["欺诈笔数"]
    header("数据概览", "全量样本、训练段数据画像与冻结测试结果")
    values = [
        ("样本规模", f"{n:,}", f"欺诈 {fraud:,} 笔 · {fraud / n:.3%}", BLUE),
        ("测试集 PR-AUC", f"{metrics['平均精确率AP']:.4f}", "平均精确率 AP", BLUE),
        ("测试集 ROC-AUC", f"{metrics['ROC-AUC']:.4f}", "独立时间段", BLUE),
        ("Platt 校准 Brier", f"{metrics['Brier']:.6f}", f"未校准 {metrics['未校准Brier']:.6f}", BLUE),
        ("测试集复核率", f"{cost['复核率']:.2%}", "容量上限 2%", BLUE),
    ]
    for col, item in zip(st.columns(5), values, strict=True):
        with col:
            card(*item[:3], color=item[3])
    left, right = st.columns([1.05, 1])
    with left, st.container(border=True):
        st.subheader("测试集风险分数分布")
        frame = risk_distribution_frame(report["风险分布"])
        base = alt.Chart(frame).encode(
            y=alt.Y("风险区间:N", sort=None, title="校准欺诈概率"),
            x=alt.X(
                "交易笔数:Q",
                title="笔数",
                scale=alt.Scale(domain=[0, float(frame["交易笔数"].max()) * 1.4]),
            ),
        )
        bars = base.mark_bar(size=22, cornerRadiusEnd=4).encode(
            color=alt.Color("处置:N", scale=alt.Scale(domain=["放行", "复核", "拦截"], range=[BLUE, AMBER, RED])),
            tooltip=["风险区间", "处置", "交易笔数"],
        )
        labels = base.mark_text(align="left", dx=5, fontSize=11, color="#26384b").encode(text="标签:N")
        chart(bars + labels, 230)
    with right, st.container(border=True):
        profile = hour_profile
        st.subheader("相对小时欺诈率趋势")
        chart(
            alt.Chart(profile)
            .mark_line(color=AMBER, point=True)
            .encode(
                x=alt.X("相对小时:Q", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("欺诈率:Q", axis=alt.Axis(format=".2%")),
                tooltip=["相对小时", "欺诈率"],
            ),
            112,
        )
        st.subheader("相对小时平均交易金额趋势")
        chart(
            alt.Chart(profile)
            .mark_line(color=BLUE, point=True)
            .encode(
                x=alt.X("相对小时:Q", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("平均金额:Q", axis=alt.Axis(format=",.0f")),
                tooltip=["相对小时", "平均金额"],
            ),
            112,
        )
    st.subheader("时间顺序切分")
    st.caption("按唯一 Time 升序切分，同秒交易不拆分。")
    table(report["时间切分详情"])
    st.subheader("SQLite 数据画像")
    st.caption("仅统计最大训练段 0%–70%，不碰验证/测试标签。")
    sql = report["SQL数据概况"]
    left, right = st.columns([1, 2])
    with left:
        table(
            [
                {"项目": key, "结果": f"{sql[key]:.3%}" if key == "欺诈率" else sql[key]}
                for key in ("执行后端", "交易总数", "欺诈笔数", "欺诈率", "缺失值总数", "重复行数")
            ]
        )
    with right:
        st.markdown("**分标签金额分位**")
        table(sql["金额分布"], {key: ",.2f" for key in ("平均金额", "金额中位数", "金额P25", "金额P75", "金额P90")})
        amounts = sql_amount_bins_frame(sql["金额分箱"])
        band_order = ["0–10", "10–50", "50–100", "100–500", "500+"]
        st.caption("分开展示正常与欺诈笔数，各图使用独立纵轴。")
        normal, fraud = st.columns(2)
        for column, label, color in ((normal, "正常", BLUE), (fraud, "欺诈", RED)):
            with column:
                band = amounts.loc[amounts["标签"] == label]
                base = alt.Chart(band).encode(
                    y=alt.Y("金额区间:N", sort=band_order, title=None),
                    x=alt.X("交易笔数:Q", scale=alt.Scale(domain=[0, float(band["交易笔数"].max()) * 1.2]), axis=alt.Axis(format="~s")),
                )
                bars = base.mark_bar(size=18, cornerRadiusEnd=4).encode(
                    color=alt.value(color),
                    tooltip=["金额区间", "交易笔数", alt.Tooltip("平均金额:Q", format=",.2f")],
                )
                labels = base.mark_text(align="left", dx=4, fontSize=10, color="#334155").encode(
                    text=alt.Text("交易笔数:Q", format="~s"),
                )
                chart(bars + labels, 170)


def models(report):
    header("模型评估", "滚动时间窗口选模，并在冻结测试段检验排序与概率")
    metrics, calibration = report["测试指标"], report["概率校准"]
    cols = st.columns(3)
    for col, item in zip(
        cols,
        (
            ("选定模型", model_name(report["选定模型"]), AMOUNT_NAMES[report["选定金额特征"]]),
            ("测试集 PR-AUC", f"{metrics['平均精确率AP']:.4f}", "平均精确率"),
            ("测试集召回率", f"{metrics['召回率']:.2%}", "固定复核阈值"),
        ),
        strict=True,
    ):
        with col:
            card(*item)
    left, right = st.columns(2)
    with left:
        st.subheader("验证集模型比较")
        table(model_frame(report["模型比较"]).drop(columns="折间PR-AUC"))
    with right:
        st.subheader("测试集指标")
        table(
            [{key: metrics[key] for key in ("平均精确率AP", "ROC-AUC", "精确率", "召回率", "F1")}],
            {"精确率": ".2%", "召回率": ".2%"},
        )
    st.subheader("双尺度概率校准可靠性曲线")
    st.caption("类别加权模型的未校准概率显示在 0%–50% 尺度，Platt 校准显示在欺诈率附近。")
    left, right = st.columns(2)
    for col, key, title, upper, color in (
        (left, "未校准分箱", "未校准", 0.5, AMBER),
        (right, "Platt校准分箱", "Platt 校准", 0.005, BLUE),
    ):
        with col:
            st.markdown(f"**{title}**")
            frame = calibration_frame(calibration[key])
            observed_max = max(frame["平均预测概率"].max(), frame["实际欺诈率"].max())
            xmax = observed_max * 1.12 if key == "Platt校准分箱" else max(upper, observed_max * 1.05)
            base = (
                alt.Chart(frame)
                .mark_line(color=color, point=True, clip=True)
                .encode(
                    x=alt.X("平均预测概率:Q", scale=alt.Scale(domain=[0, xmax]), axis=alt.Axis(format=".1%")),
                    y=alt.Y("实际欺诈率:Q", scale=alt.Scale(domain=[0, xmax]), axis=alt.Axis(format=".1%")),
                    tooltip=["平均预测概率", "实际欺诈率", "交易笔数"],
                )
            )
            diag = (
                alt.Chart(pd.DataFrame({"x": [0, xmax], "y": [0, xmax]}))
                .mark_line(color="#94A3B8", strokeDash=[5, 4])
                .encode(x="x:Q", y="y:Q")
            )
            chart(diag + base, 160)
    st.subheader("测试集混淆矩阵")
    st.caption("以冻结复核阈值为告警线，包含复核与拦截。")
    table(
        [
            {"实际标签": "正常", "未告警": metrics["真阴性"], "告警": metrics["假阳性"]},
            {"实际标签": "欺诈", "未告警": metrics["假阴性"], "告警": metrics["真阳性"]},
        ]
    )
    st.subheader("滚动验证 PR-AUC 趋势")
    frame = model_frame(report["滚动验证"])
    chart(
        alt.Chart(frame)
        .mark_line(point=True)
        .encode(
            x=alt.X("窗口:N", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("PR-AUC:Q", scale=alt.Scale(zero=False, padding=0.15)),
            color=alt.Color("模型:N", scale=alt.Scale(domain=MODEL_NAMES.values(), range=[BLUE, AMBER])),
            tooltip=["窗口", "模型", "PR-AUC"],
        ),
        160,
    )
    table(report["滚动验证窗口"], {"基线 AP": ".4f"})
    st.subheader("金额特征消融")
    frame = model_frame(report["金额消融"])
    base = alt.Chart(frame).encode(
        x=alt.X(
                "金额特征:N",
                sort=list(AMOUNT_NAMES.values()),
                scale=alt.Scale(paddingInner=0.35),
                axis=alt.Axis(labelAngle=0),
            ),
        xOffset=alt.XOffset("模型:N"),
        y=alt.Y("平均PR-AUC:Q", scale=alt.Scale(domain=[0, 1])),
    )
    bars = base.mark_bar(size=20, cornerRadiusEnd=4).encode(
        color=alt.Color("模型:N", scale=alt.Scale(domain=MODEL_NAMES.values(), range=[BLUE, AMBER])),
        tooltip=["模型", "金额特征", "平均PR-AUC"],
    )
    labels = base.mark_text(dy=-8, fontSize=10, color="#334155").encode(
        text=alt.Text("平均PR-AUC:Q", format=".3f"),
    )
    chart(
        bars + labels,
        170,
    )
    table(frame, {"平均PR-AUC": ".4f"})
    errors = report["误差分析"]
    st.subheader("误差分析")
    st.caption(f"漏放损失前 3 笔占总漏放损失 {errors['漏放损失前3笔占比']:.2%}。")
    table([{"类别": key, **errors[key]} for key in ("漏判", "误报")])
    st.caption("不同时间段的测试分布会变化，单笔大额漏放会拉高测试成本。")


@st.fragment
def policy(report):
    header("风险策略", "验证集确定阈值，测试集固定评估")
    costs, thresholds, assumptions = report["测试成本"], report["策略"], report["成本假设"]
    change = costs["相对全部放行成本变化"]
    label = f"较全部放行下降 {-change:.1%}" if change <= 0 else f"较全部放行上升 {change:.1%}"
    cols = st.columns(4)
    vals = (
        ("复核阈值", f"{thresholds['复核阈值']:.6f}", "验证集确定"),
        ("拦截阈值", f"{thresholds['拦截阈值']:.6f}", "验证集确定"),
        ("测试集复核率", f"{costs['复核率']:.2%}", f"容量上限 {assumptions['复核容量']:.0%}"),
        ("测试集模拟成本", f"{costs['模拟成本']:,.2f}", label),
    )
    for col, item in zip(cols, vals, strict=True):
        with col:
            card(*item)
    left, right = st.columns(2)
    frame = cost_sensitivity_frame(report["成本敏感性分析"])
    low, high = frame["模拟成本"].min(), frame["模拟成本"].max()
    base = alt.Chart(frame).encode(
        x=alt.X("误拦费用:O", sort=["3.0", "6.0", "12.0"], title="误拦成本"),
        y=alt.Y("欺诈倍数:O", sort=["0.5×", "1.0×", "2.0×"], title="欺诈损失倍数"),
    )
    rect = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color("模拟成本:Q", scale=alt.Scale(domain=[low, high], scheme="blues"), legend=None),
        stroke=alt.condition(
            (alt.datum["欺诈损失倍数"] == 1.0) & (alt.datum["误拦成本"] == 6.0),
            alt.value("#0F172A"),
            alt.value("white"),
        ),
        tooltip=["欺诈倍数", "误拦费用", "模拟成本"],
    )
    text = base.mark_text(fontWeight="bold").encode(
        text=alt.Text("模拟成本:Q", format=",.0f"),
        color=alt.condition(alt.datum["模拟成本"] > (low + high) / 2, alt.value("white"), alt.value("#0F172A")),
    )
    with left:
        st.subheader("复核容量使用率")
        use = costs["复核率"] / assumptions["复核容量"]
        st.progress(min(use, 1), text=f"已使用 {use:.1%}")
        st.subheader("成本敏感性分析")
        chart(rect + text, 155)
        st.caption("9 组方案均在验证集重选阈值，再固定用于测试集。")
    with right:
        st.subheader("测试模拟成本三项构成")
        names = ["漏放欺诈损失", "人工复核费用", "预计误拦损失"]
        cost_frame = pd.DataFrame([{"成本项": k, "成本": costs[k]} for k in names])
        cost_base = alt.Chart(cost_frame).encode(
            y=alt.Y("成本项:N", sort=names),
            x=alt.X("成本:Q", title=None, scale=alt.Scale(domain=[0, float(cost_frame["成本"].max()) * 1.2]), axis=alt.Axis(tickCount=3)),
        )
        cost_bars = cost_base.mark_bar(size=20, cornerRadiusEnd=4).encode(
            color=alt.Color("成本项:N", scale=alt.Scale(domain=names, range=[RED, AMBER, SKY]), legend=None),
            tooltip=["成本项", alt.Tooltip("成本:Q", format=",.2f")],
        )
        cost_labels = cost_base.mark_text(align="left", dx=4, fontSize=10, color="#334155").encode(
            text=alt.Text("成本:Q", format=",.2f"),
        )
        chart(cost_bars + cost_labels, 145)
        st.subheader("测试集大额漏放案例")
        cases = pd.DataFrame(report["大额漏放案例"]).rename(
            columns={"Time": "相对时间（秒）", "Amount": "交易金额", "风险概率": "校准欺诈概率"}
        )
        if cases.empty:
            st.info("没有测试集漏放案例。")
        else:
            table(cases.head(5).to_dict("records"), {"交易金额": ",.2f", "校准欺诈概率": ".4%"})
    scenarios = report["成本敏感性分析"]
    with st.expander("查看成本敏感性明细和成本假设"):
        table(
            [
                {
                    key: r[key]
                    for key in ("欺诈损失倍数", "误拦成本", "复核阈值", "拦截阈值", "验证复核率", "复核率", "模拟成本")
                }
                for r in scenarios
            ],
            {"复核阈值": ".6f", "拦截阈值": ".6f", "验证复核率": ".2%", "复核率": ".2%"},
        )
        st.subheader("成本假设")
        table([{"项目": k, "假设值": v} for k, v in assumptions.items()])
    tested, validation = st.tabs(["测试集冻结结果", "验证集策略（阈值来源）"])
    with tested:
        table(
            [costs], {"复核率": ".2%", "模拟成本": ",.2f", "全部放行模拟成本": ",.2f", "相对全部放行成本变化": "+.1%"}
        )
    with validation:
        table([thresholds], {"复核阈值": ".6f", "拦截阈值": ".6f", "复核率": ".2%"})
    st.subheader("成本假设")
    table([{"项目": k, "假设值": v} for k, v in assumptions.items()])


def feature_view(rows, signed=False):
    frame, extent = feature_chart_frame(rows, signed)
    if signed:
        base = alt.Chart(frame).encode(y=alt.Y("特征:N", sort=frame["特征"].tolist(), title=None))
        bars = base.mark_bar(size=18, cornerRadiusEnd=4).encode(
            x=alt.X("系数:Q", title="标准化系数", scale=alt.Scale(domain=[-extent, extent]), axis=alt.Axis(gridDash=[2, 3], gridColor="#E2E8F0")),
            color=alt.Color("方向:N", scale=alt.Scale(domain=["正向", "负向"], range=[BLUE, RED]), legend=alt.Legend(orient="top", direction="horizontal", title=None)),
            tooltip=["特征", alt.Tooltip("系数:Q", format="+.4f"), alt.Tooltip("绝对值:Q", format=".4f")],
        )
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#CBD5E1").encode(x="x:Q")
        labels = (
            base.mark_text(align="left", fontSize=11, fontWeight=600)
            .transform_filter(alt.datum["系数"] >= 0)
            .encode(x="标签位置:Q", text="数值标签:N", color=alt.value("#334155"))
            + base.mark_text(align="right", fontSize=11, fontWeight=600)
            .transform_filter(alt.datum["系数"] < 0)
            .encode(x="标签位置:Q", text="数值标签:N", color=alt.value("#334155"))
        )
        plot = zero + bars + labels
    else:
        base = alt.Chart(frame).encode(y=alt.Y("特征:N", sort=frame["特征"].tolist(), title=None))
        bars = base.mark_bar(size=18, cornerRadiusEnd=4, color=INDIGO).encode(
            x=alt.X("重要性:Q", title="平均绝对 SHAP 值", scale=alt.Scale(domain=[0, extent]), axis=alt.Axis(gridDash=[2, 3], gridColor="#E2E8F0")),
            tooltip=["特征", alt.Tooltip("重要性:Q", format=".4f")],
        )
        labels = base.mark_text(align="left", dx=4, fontSize=11, fontWeight=600, color="#334155").encode(x="标签位置:Q", text="数值标签:N")
        plot = bars + labels
    chart(plot, 340)


def features(report):
    header("特征解释", "逻辑回归系数方向与 XGBoost TreeSHAP 全局贡献")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("选定模型 · 逻辑回归标准化系数")
        feature_view(report["LR系数"], True)
    with right, st.container(border=True):
        st.subheader("对照模型 · XGBoost TreeSHAP")
        feature_view(report["特征重要性"], False)
    with st.expander("展开查看完整数值明细表（Top-10）", expanded=False):
        left, right = st.columns(2)
        with left:
            table(feature_detail_frame(report["LR系数"]).to_dict("records"), {"系数": "+.4f", "绝对值": ".4f"})
        with right:
            table(feature_detail_frame(report["特征重要性"]).to_dict("records"), {"重要性": ".4f"})
    st.markdown('<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-left:3px solid #0EA5E9;border-radius:8px;padding:.75rem 1rem;color:#334155">V1–V28 是 PCA 转换后的匿名特征，无法还原为设备、商户或地域。系数方向与 SHAP 值描述模型关联，不表示欺诈原因。</div>', unsafe_allow_html=True)


def select_ai_question(question):
    st.session_state["ai_selected_question"] = question
    st.session_state["ai_question"] = question


@st.fragment
def ai_page(report, revision):
    header("AI 分析", "针对当前报告提问；未配置在线服务时使用离线摘要")
    config = load_ai_config(secrets=st.secrets)
    online = st.checkbox("使用已配置的在线服务", value=config.ready, disabled=not config.ready)
    state = "在线分析" if online else "离线分析"
    st.markdown(
        f'<span class="badge">{state}</span><span class="badge">模型 {html.escape(config.model or "未配置")}</span><span class="badge">服务域名 {html.escape(config.host or "未配置")}</span><span class="badge">超时 {config.timeout:g} 秒</span><span class="badge">来源 {html.escape(config.source or "无")}</span>',
        unsafe_allow_html=True,
    )
    with st.expander("查看发送给 AI 的脱敏报告摘要"):
        context = build_context(report)
        table([{"字段": k, "内容": str(v)[:180]} for k, v in context.items()])
        st.caption("不含逐笔交易记录。")
    questions = (
        "两个模型在滚动窗口表现如何？",
        "Platt 校准改善了什么？",
        "测试集复核容量使用了多少？",
        "测试集模拟成本由哪些部分构成？",
        "哪些特征贡献最明显？",
    )
    selected_question = st.session_state.get("ai_selected_question")
    for group_index, group in enumerate((questions[:3], questions[3:])):
        cols = st.columns(3)
        for index, (col, q) in enumerate(zip(cols, group, strict=False)):
            question_index = group_index * 3 + index
            col.button(
                q,
                type="primary" if selected_question == q else "secondary",
                width="stretch",
                key=f"ai_chip_{question_index}",
                on_click=select_ai_question,
                args=(q,),
            )
    question = st.text_area("关于本次实验的问题", key="ai_question", max_chars=500, height=85)
    if selected_question:
        st.info(f"当前已选问题：{selected_question}")
    if st.session_state.get("ai_revision") != revision:
        st.session_state["ai_revision"] = revision
        st.session_state.pop("ai_result", None)
    submitted = st.button("生成分析", type="primary", key="ai_submit")
    if submitted:
        with st.spinner("正在生成精炼风控分析..."):
            result = answer_question(question, report, config=config if online else AIConfig())
        st.session_state["ai_result"] = (question, result)
    if "ai_result" in st.session_state:
        asked, result = st.session_state["ai_result"]
        st.markdown(f"**{asked}**")
        with st.container(key="ai-answer", border=True):
            source = f"在线模型生成 · {config.model}" if result["mode"] == "ai" else "离线摘要"
            st.markdown(f'<span class="badge">{html.escape(source)}</span>', unsafe_allow_html=True)
            st.markdown(result["answer"])
        sources = "".join(f'<span class="badge">{html.escape(field)}</span>' for field in result["sources"])
        st.markdown(f'<div>引用字段 {sources}</div>', unsafe_allow_html=True)


if not REPORT.is_file():
    st.error("缺少实验报告，请先运行训练命令。")
    st.stop()
report_stat = REPORT.stat()
report = load_report(str(REPORT), report_stat.st_mtime_ns, report_stat.st_size)
profile_path = ROOT / "reports" / "hour_profile.csv"
profile_stat = profile_path.stat()
hour_profile = load_hour_profile(str(profile_path), profile_stat.st_mtime_ns, profile_stat.st_size)
with st.sidebar:
    st.markdown('<div style="font-size:18px;font-weight:700">🛡️ 反欺诈风险工作台</div>', unsafe_allow_html=True)
    page = st.radio("工作区", PAGES, label_visibility="collapsed")
    st.divider()
    st.markdown(
        f'<span class="sidebar-badge">测试集 AP {report["测试指标"]["平均精确率AP"]:.4f}</span><br><span class="sidebar-badge">{html.escape("较全部放行下降 " + format(-report["测试成本"]["相对全部放行成本变化"], ".1%"))}</span>',
        unsafe_allow_html=True,
    )
routes = {PAGES[1]: models, PAGES[2]: policy, PAGES[3]: features}
if page == PAGES[0]:
    overview(report, hour_profile)
elif page == PAGES[4]:
    ai_page(report, f"{report_stat.st_mtime_ns}:{report_stat.st_size}")
else:
    routes[page](report)
