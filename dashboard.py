"""中文交易反欺诈风险工作台看板。"""

import html
import json
import logging
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from ai_assistant import (
    MODEL_NAMES,
    AIConfig,
    answer_question,
    build_context,
    feature_name,
    load_ai_config,
)
from fraud_model import CostParameters, cost_of_actions

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports"
REPORT = REPORT_DIR / "latest.json"

# 深海暗夜金融终端配色令牌（Obsidian Dark Mode）
BG_CANVAS = "#0B1120"
BG_CARD = "#111827"
BG_RECESSED = "#162033"
BG_SIDEBAR = "#070C17"
BORDER = "#23304A"
BORDER_SUBTLE = "#1E293B"
GRID = "#1E293B"
CYAN = "#38BDF8"
LAVENDER = "#818CF8"
SLATE = "#94A3B8"
TEAL = "#14B8A6"
AMBER = "#F59E0B"
CRIMSON = "#F43F5E"
EMERALD = "#10B981"
INK = "#F8FAFC"
TEXT_BODY = "#E2E8F0"
TEXT_AXIS = "#CBD5E1"
FONT_STACK = (
    '"Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", '
    '"Noto Sans CJK SC", system-ui, -apple-system, sans-serif'
)
# 深海蓝 → 宝石蓝暗夜渐变，保证全部白字清晰可读
HEATMAP_SCALE = ["#132035", "#1A3254", "#1E4573", "#165C8C", "#0369A1"]

PAGES = ("数据概览", "模型评估", "风险策略", "特征解释", "AI 分析")

st.set_page_config(page_title="反欺诈风险工作台", layout="wide", initial_sidebar_state="expanded")

# 注入防翻译标记与克制的机构级终端样式
st.html(
    f"""
<script>
try {{
  const doc = document;
  doc.documentElement.lang = "zh-CN";
  doc.documentElement.translate = false;
  doc.documentElement.setAttribute("class", "notranslate");
  let meta = doc.querySelector('meta[name="google"]');
  if (!meta) {{
    meta = doc.createElement("meta");
    meta.name = "google";
    doc.head.appendChild(meta);
  }}
  meta.content = "notranslate";
}} catch (error) {{
  // Embedded contexts may restrict head mutation.
}}
</script>
<style>
html, body, .stApp {{
  font-family: {FONT_STACK};
  background: {BG_CANVAS} !important;
  color: #F1F5F9 !important;
  font-variant-numeric: tabular-nums;
}}

/* 顶部留白收紧，并与侧边栏品牌区基线协调 */
header[data-testid="stHeader"] {{
  background: transparent !important;
  height: 2.25rem;
}}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg {{
  color: #94A3B8 !important;
  fill: #94A3B8 !important;
}}
.block-container {{
  max-width: 1420px;
  padding: 1.2rem 1.75rem 2rem 1.75rem;
}}
div[data-testid="stAppViewBlockContainer"] {{
  max-width: 1420px;
  padding-top: 1.2rem;
}}
/* 隐藏仅含脚本/样式的 stHtml 占位间距 */
div[data-testid="stElementContainer"]:has(> div.stHtml script),
div[data-testid="stElementContainer"]:has(> div.stHtml style) {{
  display: none !important;
  margin: 0 !important;
  padding: 0 !important;
}}

/* 侧边栏：极深午夜黑 + 电光青选中竖条 */
section[data-testid="stSidebar"] {{
  background: {BG_SIDEBAR} !important;
  border-right: 1px solid #1A2538 !important;
}}
section[data-testid="stSidebar"] > div {{
  padding-top: 1.25rem;
}}
.sidebar-brand {{
  padding: 0 0.25rem 1rem 0.25rem;
  border-bottom: 1px solid #1A2538;
  margin-bottom: 0.85rem;
}}
.sidebar-eyebrow {{
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.14em;
  color: {CYAN};
  text-transform: uppercase;
  margin-bottom: 3px;
}}
.sidebar-title {{
  font-size: 15px;
  font-weight: 600;
  color: #F8FAFC;
  letter-spacing: -0.01em;
  line-height: 1.3;
}}
.sidebar-sub {{
  font-size: 11px;
  color: #64748B;
  margin-top: 3px;
}}
.sidebar-section-label {{
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.1em;
  color: #64748B;
  text-transform: uppercase;
  padding: 0 0.5rem;
  margin-bottom: 0.35rem;
}}

/* 隐藏默认单选圆环与重复标签，改造为左侧电光青竖条导航 */
section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-testid="stWidgetLabel"] {{
  display: none !important;
}}
section[data-testid="stSidebar"] div[data-testid="stRadioGroup"] {{
  gap: 3px !important;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{
  display: flex !important;
  align-items: center !important;
  width: 100% !important;
  margin: 0 !important;
  padding: 8px 12px !important;
  border-radius: 4px !important;
  border-left: 3px solid transparent !important;
  background: transparent !important;
  cursor: pointer !important;
  transition: background 0.14s ease, border-color 0.14s ease !important;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{
  background: rgba(56, 189, 248, 0.06) !important;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div > div:first-child {{
  display: none !important;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{
  color: #94A3B8 !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  margin: 0 !important;
  line-height: 1.4 !important;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {{
  background: rgba(56, 189, 248, 0.12) !important;
  border-left: 3px solid {CYAN} !important;
  box-shadow: inset 3px 0 12px -6px rgba(56, 189, 248, 0.65);
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p {{
  color: #F8FAFC !important;
  font-weight: 600 !important;
}}

/* 侧边栏快照面板 */
.sidebar-snapshot {{
  margin-top: 1.4rem;
  padding-top: 0.9rem;
  border-top: 1px solid #1A2538;
}}
.sidebar-kv {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  padding: 5px 4px;
  border-bottom: 1px solid rgba(30, 41, 59, 0.72);
  font-size: 11.5px;
}}
.sidebar-kv:last-child {{
  border-bottom: none;
}}
.sidebar-k {{
  color: #94A3B8;
}}
.sidebar-v {{
  color: #F1F5F9;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}}
.sidebar-v.pos {{
  color: #34D399;
}}

/* 页面页眉：纯白主标题 + 冷银口径行 */
.page-head {{
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding-bottom: 0.6rem;
  margin-bottom: 0.15rem;
  border-bottom: 1px solid {BORDER_SUBTLE};
}}
.page-head-row {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 1rem;
}}
.page-title {{
  font-size: 21px;
  font-weight: 600;
  color: #FFFFFF;
  letter-spacing: -0.02em;
  line-height: 1.25;
  margin: 0;
}}
.page-tag {{
  font-size: 11px;
  font-weight: 500;
  color: {CYAN};
  letter-spacing: 0.02em;
  white-space: nowrap;
}}
.page-meta {{
  font-size: 12px;
  color: {SLATE};
  line-height: 1.4;
}}

/* 分区标题 */
.section-head {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.75rem;
  margin: 0.4rem 0 0.1rem 0;
}}
.section-title {{
  font-size: 14px;
  font-weight: 600;
  color: #F8FAFC;
  letter-spacing: -0.01em;
}}
.section-note {{
  font-size: 11.5px;
  color: {SLATE};
}}

/* 卡片头部 */
.card-head {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 4px;
}}
.card-title {{
  font-size: 13px;
  font-weight: 600;
  color: #F8FAFC;
  line-height: 1.3;
}}
.card-sub {{
  font-size: 11px;
  color: {SLATE};
  line-height: 1.3;
}}

/* 暗夜 KPI 面板：细冷光边框 + 顶微光 + 纯白等宽大数 */
.kpi-card {{
  background: linear-gradient(180deg, #131C31 0%, {BG_CARD} 100%);
  border: 1px solid {BORDER};
  border-radius: 6px;
  padding: 11px 14px;
  display: flex;
  flex-direction: column;
  gap: 3px;
  box-shadow: inset 0 1px 0 rgba(148, 163, 184, 0.09);
}}
.kpi-label {{
  font-size: 11.5px;
  font-weight: 500;
  color: {SLATE};
  line-height: 1.3;
}}
.kpi-value {{
  font-size: 21px;
  font-weight: 600;
  color: #FFFFFF;
  letter-spacing: -0.02em;
  line-height: 1.25;
  font-variant-numeric: tabular-nums;
}}
.kpi-value.compact {{
  font-size: 18px;
}}
.kpi-note {{
  font-size: 11px;
  color: {SLATE};
  line-height: 1.3;
  font-variant-numeric: tabular-nums;
}}
.kpi-note.tone-good {{
  color: #34D399;
  font-weight: 500;
}}
.kpi-note.tone-warn {{
  color: #FBBF24;
  font-weight: 500;
}}
.kpi-note.tone-alert {{
  color: #FB7185;
  font-weight: 500;
}}

/* 暗夜细冷光边框卡片容器 */
div[data-testid="stVerticalBlockBorderWrapper"] {{
  background: {BG_CARD} !important;
  border: 1px solid {BORDER} !important;
  border-radius: 6px !important;
  padding: 0.7rem 0.9rem !important;
  box-shadow: inset 0 1px 0 rgba(148, 163, 184, 0.07);
}}

/* 状态微标 */
.status-pill {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 500;
  border: 1px solid {BORDER};
  background: {BG_RECESSED};
  color: {TEXT_BODY};
  white-space: nowrap;
}}
.status-pill.good {{
  background: rgba(16, 185, 129, 0.14);
  border-color: rgba(16, 185, 129, 0.35);
  color: #34D399;
}}
.status-pill.warn {{
  background: rgba(245, 158, 11, 0.14);
  border-color: rgba(245, 158, 11, 0.35);
  color: #FBBF24;
}}
.status-pill.danger {{
  background: rgba(244, 63, 94, 0.14);
  border-color: rgba(244, 63, 94, 0.38);
  color: #FB7185;
}}
.status-dot {{
  width: 6px;
  height: 6px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}}

/* 容量使用率条 */
.cap-strip {{
  background: {BG_CARD};
  border: 1px solid {BORDER};
  border-radius: 6px;
  padding: 9px 14px;
  display: flex;
  align-items: center;
  gap: 14px;
  box-shadow: inset 0 1px 0 rgba(148, 163, 184, 0.07);
}}
.cap-label {{
  font-size: 12px;
  font-weight: 600;
  color: #F8FAFC;
  white-space: nowrap;
}}
.cap-track {{
  flex: 1;
  height: 7px;
  background: #1E293B;
  border-radius: 4px;
  overflow: hidden;
}}
.cap-fill {{
  height: 100%;
  background: linear-gradient(90deg, #0284C7 0%, {CYAN} 100%);
  border-radius: 4px;
  box-shadow: 0 0 8px rgba(56, 189, 248, 0.38);
}}
.cap-fill.warn {{
  background: linear-gradient(90deg, #D97706 0%, {AMBER} 100%);
  box-shadow: 0 0 8px rgba(245, 158, 11, 0.38);
}}
.cap-meta {{
  font-size: 11.5px;
  color: {TEXT_BODY};
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}}

/* 暗夜 2x2 混淆矩阵 */
.cm-table {{
  width: 100%;
  border-collapse: collapse;
  table-layout: fixed;
  margin-top: 4px;
  font-size: 12px;
}}
.cm-table th {{
  background: {BG_RECESSED};
  color: {SLATE};
  font-weight: 500;
  font-size: 11px;
  padding: 6px 10px;
  border: 1px solid {BORDER};
  text-align: center;
}}
.cm-table th.row-head {{
  text-align: left;
  width: 24%;
  color: {TEXT_BODY};
  font-weight: 600;
}}
.cm-table td {{
  border: 1px solid {BORDER};
  padding: 13px 10px;
  text-align: center;
  vertical-align: middle;
}}
.cm-tn {{
  background: #162033;
}}
.cm-tn .cm-num {{ color: #E2E8F0; }}
.cm-tn .cm-pct {{ color: #94A3B8; }}
.cm-fp {{
  background: rgba(245, 158, 11, 0.16);
  border-color: rgba(245, 158, 11, 0.32) !important;
}}
.cm-fp .cm-num {{ color: #FBBF24; }}
.cm-fp .cm-pct {{ color: #FCD34D; }}
.cm-fn {{
  background: rgba(244, 63, 94, 0.18);
  border-color: rgba(244, 63, 94, 0.36) !important;
}}
.cm-fn .cm-num {{ color: #FB7185; }}
.cm-fn .cm-pct {{ color: #FDA4AF; }}
.cm-tp {{
  background: rgba(16, 185, 129, 0.16);
  border-color: rgba(16, 185, 129, 0.34) !important;
}}
.cm-tp .cm-num {{ color: #34D399; }}
.cm-tp .cm-pct {{ color: #6EE7B7; }}
.cm-num {{
  font-size: 16px;
  font-weight: 600;
  line-height: 1.25;
  font-variant-numeric: tabular-nums;
}}
.cm-pct {{
  font-size: 10.5px;
  margin-top: 2px;
  font-variant-numeric: tabular-nums;
}}

/* 暗夜说明条 */
.note-strip {{
  background: {BG_RECESSED};
  border: 1px solid {BORDER};
  border-left: 3px solid {CYAN};
  border-radius: 5px;
  padding: 8px 12px;
  font-size: 12px;
  line-height: 1.5;
  color: {TEXT_AXIS};
}}
.inline-ci {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px 18px;
  margin-top: 6px;
  padding-top: 6px;
  border-top: 1px solid {BORDER_SUBTLE};
  font-size: 11.5px;
  color: {TEXT_AXIS};
  font-variant-numeric: tabular-nums;
}}
.inline-ci strong {{
  color: #FFFFFF;
  font-weight: 600;
}}

/* AI 引擎状态条 */
.engine-bar {{
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 12px;
  color: {TEXT_BODY};
  padding: 6px 0;
  flex-wrap: wrap;
}}
.engine-title {{
  font-weight: 600;
  color: #F8FAFC;
}}
.engine-sep {{
  color: #334155;
}}

/* AI 研报摘要回答卡片 */
.st-key-ai-answer {{
  background: {BG_CARD} !important;
  border: 1px solid {BORDER} !important;
  border-left: 3px solid {CYAN} !important;
  border-radius: 6px !important;
  padding: 1rem 1.2rem !important;
  box-shadow: inset 0 1px 0 rgba(148, 163, 184, 0.08);
}}
.st-key-ai-answer p, .st-key-ai-answer li {{
  font-size: 13.5px;
  line-height: 1.75;
  color: #E2E8F0 !important;
}}
.answer-eyebrow {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding-bottom: 8px;
  margin-bottom: 10px;
  border-bottom: 1px solid {BORDER_SUBTLE};
}}
.answer-label {{
  font-size: 11.5px;
  font-weight: 600;
  color: {CYAN};
  letter-spacing: 0.04em;
}}
.source-footer {{
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid {BORDER_SUBTLE};
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  font-size: 11px;
  color: {SLATE};
}}
.source-tag {{
  background: {BG_RECESSED};
  color: {TEXT_AXIS};
  border: 1px solid {BORDER};
  border-radius: 3px;
  padding: 1px 6px;
  font-size: 11px;
}}

/* 暗夜主按钮高对比：电光青背景配深墨字 */
.stButton button[kind="primary"],
.stDownloadButton button[kind="primary"] {{
  background: {CYAN} !important;
  border-color: {CYAN} !important;
  color: #06111F !important;
  font-weight: 600 !important;
}}
.stButton button[kind="primary"] p,
.stDownloadButton button[kind="primary"] p {{
  color: #06111F !important;
  font-weight: 600 !important;
}}
.stButton button[kind="primary"]:hover,
.stDownloadButton button[kind="primary"]:hover {{
  background: #7DD3FC !important;
  border-color: #7DD3FC !important;
  color: #06111F !important;
}}

/* 预设问题按钮：暗夜描边、选中电光青 */
div[class*="st-key-ai_chip_"] button {{
  font-size: 12.5px !important;
  min-height: 36px !important;
  border-radius: 5px !important;
  justify-content: flex-start !important;
  text-align: left !important;
  padding: 0.35rem 0.7rem !important;
}}
div[class*="st-key-ai_chip_"] button[kind="secondary"] {{
  background: {BG_RECESSED} !important;
  border: 1px solid #2B3B55 !important;
  color: {TEXT_BODY} !important;
}}
div[class*="st-key-ai_chip_"] button[kind="secondary"] p {{
  color: {TEXT_BODY} !important;
}}
div[class*="st-key-ai_chip_"] button[kind="secondary"]:hover {{
  border-color: {CYAN} !important;
  color: {CYAN} !important;
  background: #1A2842 !important;
}}
div[class*="st-key-ai_chip_"] button[kind="secondary"]:hover p {{
  color: {CYAN} !important;
}}
div[class*="st-key-ai_chip_"] button[kind="primary"] {{
  background: {CYAN} !important;
  border-color: {CYAN} !important;
  color: #06111F !important;
}}
div[class*="st-key-ai_chip_"] button[kind="primary"] p {{
  color: #06111F !important;
  font-weight: 600 !important;
}}

/* 输入框暗夜层级 */
div[data-testid="stTextArea"] textarea {{
  background: #0F172A !important;
  border: 1px solid {BORDER} !important;
  color: #F1F5F9 !important;
}}
div[data-testid="stTextArea"] textarea::placeholder {{
  color: #64748B !important;
}}
div[data-testid="stTextArea"] textarea:focus {{
  border-color: {CYAN} !important;
  box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35) !important;
}}

/* Tabs 电光青下划线风格 */
button[data-baseweb="tab"] {{
  font-size: 12.5px !important;
  font-weight: 500 !important;
  padding: 6px 12px !important;
  color: {SLATE} !important;
}}
button[data-baseweb="tab"] p {{
  color: inherit !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
  color: {CYAN} !important;
  font-weight: 600 !important;
}}
div[data-baseweb="tab-highlight"] {{
  background-color: {CYAN} !important;
}}
div[data-baseweb="tab-border"] {{
  background-color: {BORDER_SUBTLE} !important;
}}

/* 暗夜 Expander */
div[data-testid="stExpander"] details {{
  border: 1px solid {BORDER} !important;
  border-radius: 6px !important;
  background: {BG_CARD} !important;
}}
div[data-testid="stExpander"] summary {{
  padding: 0.45rem 0.75rem;
  font-size: 12.5px;
  font-weight: 500;
  color: {TEXT_BODY} !important;
}}
div[data-testid="stExpander"] summary svg {{
  fill: {SLATE} !important;
  color: {SLATE} !important;
}}
/* 紧凑垂直间距 */
.stVerticalBlock {{
  gap: 0.65rem;
}}
</style>
""",
    unsafe_allow_javascript=True,
)


def page_header(title, meta, tag=""):
    tag_html = f'<span class="page-tag">{html.escape(tag)}</span>' if tag else ""
    st.markdown(
        f'<div class="page-head">'
        f'<div class="page-head-row"><h1 class="page-title">{html.escape(title)}</h1>{tag_html}</div>'
        f'<div class="page-meta">{html.escape(meta)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def section_header(title, note="", anchor_id=""):
    anchor = f' id="{html.escape(anchor_id)}"' if anchor_id else ""
    note_html = f'<span class="section-note">{html.escape(note)}</span>' if note else ""
    st.markdown(
        f'<div class="section-head"{anchor}>'
        f'<span class="section-title">{html.escape(title)}</span>{note_html}'
        f"</div>",
        unsafe_allow_html=True,
    )


def card_header(title, subtitle=""):
    sub_html = f'<span class="card-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    st.markdown(
        f'<div class="card-head">'
        f'<span class="card-title">{html.escape(title)}</span>{sub_html}'
        f"</div>",
        unsafe_allow_html=True,
    )


def kpi_card(label, value, note="", tone="", compact=False):
    val_cls = "kpi-value compact" if compact else "kpi-value"
    note_cls = f"kpi-note tone-{tone}" if tone else "kpi-note"
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="{val_cls}">{html.escape(str(value))}</div>'
        f'<div class="{note_cls}">{html.escape(note)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_table(rows, column_config=None, hide_index=True, height=None):
    frame = pd.DataFrame(rows)
    kwargs = {"width": "stretch", "hide_index": hide_index}
    if column_config:
        kwargs["column_config"] = column_config
    if height is not None:
        kwargs["height"] = height
    st.dataframe(frame, **kwargs)


def chart(view, height=220, right_pad=10):
    st.altair_chart(
        view.properties(
            height=height,
            background="transparent",
            padding={"left": 4, "right": right_pad, "top": 4, "bottom": 2},
        )
        .configure(font=FONT_STACK)
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=TEXT_AXIS,
            titleColor=TEXT_BODY,
            labelFontSize=10.5,
            titleFontSize=11,
            titleFontWeight=500,
            gridColor=GRID,
            domainColor="#334155",
            tickColor="#334155",
            labelPadding=5,
            titlePadding=6,
        )
        .configure_legend(
            labelColor=TEXT_BODY,
            titleColor=TEXT_BODY,
            labelFontSize=10.5,
            titleFontSize=10.5,
            symbolSize=70,
            padding=4,
        ),
        width="stretch",
        theme=None,
    )


@st.cache_data(show_spinner=False)
def load_report(path, modified_ns, size):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, max_entries=12)
def load_csv(path, modified_ns, size):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def risk_distribution_frame(rows):
    frame = pd.DataFrame(rows)
    frame["标签"] = [f"{n:,} ({p:.1%})" for n, p in zip(frame["交易笔数"], frame["占比"], strict=True)]
    return frame


@st.cache_data(show_spinner=False)
def sql_amount_bins_frame(rows):
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["金额区间", "欺诈标签", "交易笔数", "平均金额", "标签"])
    frame["标签"] = frame["欺诈标签"].map({0: "正常", 1: "欺诈"})
    return frame


@st.cache_data(show_spinner=False)
def cost_sensitivity_frame(rows):
    frame = pd.DataFrame(rows)
    frame["欺诈倍数"] = frame["欺诈损失倍数"].map(lambda v: f"{v:g}×")
    frame["误拦费用"] = frame["误拦成本"].map(lambda v: f"{v:g}")
    return frame


@st.cache_data(show_spinner=False)
def psi_chart_frame(bins, ref_label="验证占比", ref_key="验证占比"):
    rows = []
    for idx, item in enumerate(bins, start=1):
        label = f"D{idx}"
        bounds = f"{item['分数下界']:.6f}–{item['分数上界']:.6f}"
        rows.append({"分箱": label, "区间": bounds, "样本段": ref_label, "占比": item[ref_key], "PSI贡献": item["PSI贡献"]})
        rows.append({"分箱": label, "区间": bounds, "样本段": "测试占比", "占比": item["测试占比"], "PSI贡献": item["PSI贡献"]})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def feature_chart_frame(rows, signed=False):
    frame = pd.DataFrame(rows[:10]).copy()
    if frame.empty:
        return frame, 1.0
    frame["特征"] = frame["特征"].map(feature_name)
    if signed:
        maximum = float(frame["系数"].abs().max())
        extent = maximum * 1.32 or 1.0
        frame["方向"] = frame["系数"].map(lambda value: "正向" if value >= 0 else "负向")
        frame["标签位置"] = frame["系数"].map(
            lambda value: value + extent * 0.035 if value >= 0 else value - extent * 0.035
        )
        frame["数值标签"] = frame["系数"].map(lambda value: f"{value:+.2f}")
    else:
        maximum = float(frame["重要性"].max())
        extent = maximum * 1.22 or 1.0
        frame["标签位置"] = frame["重要性"] + extent * 0.03
        frame["数值标签"] = frame["重要性"].map(lambda value: f"{value:.2f}")
    return frame, extent


@st.cache_data(show_spinner=False)
def feature_detail_frame(rows):
    frame = pd.DataFrame(rows[:10])
    if frame.empty or "特征" not in frame:
        return frame
    return frame.assign(特征=lambda df: df["特征"].map(feature_name))


def model_name(value):
    return MODEL_NAMES.get(value, value)


@st.cache_data(show_spinner=False)
def model_frame(rows, selected_model=""):
    frame = pd.DataFrame(rows)
    if "模型" in frame:
        frame["状态"] = frame["模型"].map(
            lambda v: "选定" if model_name(v) == model_name(selected_model) else "对照"
        )
        frame["模型"] = frame["模型"].map(model_name)
    return frame


def cost_change_label(change):
    if change is None:
        return "全部放行基线为零"
    if change == 0:
        return "较全部放行持平"
    direction = "上升" if change > 0 else "下降"
    return f"较全部放行{direction} {abs(change):.1%}"


def format_cost_change_pct(change):
    return f"{change:+.1%}" if change is not None else "—"


def hourly_trend_note(report):
    hourly_scope = report.get("SQL数据概况", {}).get("小时画像口径", {})
    return "0%–70% 训练集，已剔除末小时" if hourly_scope.get("排除末小时") else "0%–70% 训练集，保留全部小时"


def roc_auc_range_note(comp):
    if "验证ROC-AUC" not in comp:
        return "ROC-AUC 暂无"
    roc_vals = comp["验证ROC-AUC"].dropna()
    if roc_vals.empty:
        return "ROC-AUC 暂无"
    low, high = float(roc_vals.min()), float(roc_vals.max())
    return f"ROC-AUC {low:.4f}" if low == high else f"ROC-AUC 范围 {low:.4f}–{high:.4f}"


def error_breakdown_note(errors):
    missed_count = int(errors["漏判"]["笔数"])
    share = errors.get("漏放损失前3笔占比")
    if missed_count == 0:
        return "当前冻结阈值下测试集零漏判，无直接漏放损失。"
    if share is None:
        return f"共漏判 {missed_count:,} 笔，暂无直接漏放损失记录。"
    if missed_count <= 3:
        return f"共漏判 {missed_count:,} 笔，全部漏放占直接损失 {share:.2%}。"
    return f"共漏判 {missed_count:,} 笔，前 3 笔大额漏放占直接损失 {share:.2%}。"


def dedup_axis_upper(cmp_rows):
    max_pr = max((float(row["测试PR-AUC"]) for row in cmp_rows), default=0.0)
    return min(1.0, max(0.90, max_pr * 1.08))


def dedup_summary_note(dedup_rows):
    if not dedup_rows:
        return "暂无去重对照记录。"
    max_delta = max(max(abs(float(r["验证变化"])), abs(float(r["测试变化"]))) for r in dedup_rows)
    orig_winner = max(dedup_rows, key=lambda r: float(r["原验证PR-AUC"]))["模型"]
    dedup_winner = max(dedup_rows, key=lambda r: float(r["去重验证PR-AUC"]))["模型"]
    winner_text = (
        "选型结论未变"
        if orig_winner == dedup_winner
        else f"选型由 {model_name(orig_winner)} 变为 {model_name(dedup_winner)}"
    )
    return f"最大绝对波动 {max_delta:.4f}，{winner_text}。"


def sensitivity_review_note(scenarios):
    if not scenarios:
        return "暂无敏感性分析结果。"
    direct_only = [
        f"{row['欺诈损失倍数']:g}× / {row['误拦成本']:g}"
        for row in scenarios
        if row.get("复核笔数", 0) == 0 and row.get("拦截笔数", 0) > 0
    ]
    if not direct_only:
        return "每组重搜验证阈值；全部场景均保留人工复核层。"
    if len(direct_only) == len(scenarios):
        return "每组重搜验证阈值；全部场景均取消复核层直接拦截。"
    prefix = "仅 " if len(direct_only) == 1 else "以下场景 "
    return f"每组重搜验证阈值；{prefix}{'、'.join(direct_only)} 取消复核层直接拦截。"


def layer_contribution_note(layers):
    by_action = {row["处置动作"]: float(row["减损贡献"]) for row in layers}

    def desc(name):
        if name not in by_action:
            return f"{name}层暂无数据"
        value = by_action[name]
        if value > 0:
            return f"{name}层净减损 {value:+,.2f}"
        if value < 0:
            return f"{name}层净增成本 {value:+,.2f}"
        return f"{name}层持平"

    return f"命中率 = 欺诈数 / 笔数；减损相对该层全放行。{desc('复核')}，{desc('拦截')}。"


def psi_status_style(psi_val):
    if psi_val < 0.10:
        return "good", EMERALD
    if psi_val < 0.25:
        return "warn", AMBER
    return "danger", CRIMSON


def artifact_consistency_warnings(report, hour_profile, alert_queue, test_scores):
    warnings = []
    expected_hours = report.get("小时概况")
    if hour_profile is not None and expected_hours is not None and len(hour_profile) != len(expected_hours):
        warnings.append(
            f"产物不一致：hour_profile.csv 共 {len(hour_profile):,} 行，与 latest.json（{len(expected_hours):,} 条）不匹配。"
        )
    test_cost = report.get("测试成本", {})
    if alert_queue is not None and {"复核笔数", "拦截笔数"} <= test_cost.keys():
        exp_review = int(test_cost["复核笔数"])
        exp_block = int(test_cost["拦截笔数"])
        exp_total = exp_review + exp_block
        if len(alert_queue) != exp_total:
            warnings.append(
                f"产物不一致：alert_queue.csv 共 {len(alert_queue):,} 条工单，与 latest.json（{exp_total:,} 条）不匹配。"
            )
        elif "处置动作" in alert_queue.columns:
            act_review = int((alert_queue["处置动作"] == "复核").sum())
            act_block = int((alert_queue["处置动作"] == "拦截").sum())
            if act_review != exp_review or act_block != exp_block:
                warnings.append(
                    f"产物不一致：alert_queue.csv 含复核 {act_review:,} / 拦截 {act_block:,}，"
                    f"与 latest.json（复核 {exp_review:,} / 拦截 {exp_block:,}）不匹配。"
                )
    expected_test_rows = report.get("时间切分", {}).get("测试集")
    if test_scores is not None and expected_test_rows is not None and len(test_scores) != int(expected_test_rows):
        warnings.append(
            f"产物不一致：test_scores.csv 共 {len(test_scores):,} 行，与 latest.json 测试集（{int(expected_test_rows):,} 笔）不匹配。"
        )
    return warnings


def read_optional_csv(path):
    try:
        stat = path.stat()
        return load_csv(str(path), stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as err:
        LOGGER.warning("读取 %s 失败：%s", path.name, type(err).__name__)
        return None


def capacity_strip(review_rate, capacity):
    use = review_rate / capacity if capacity else 0.0
    width_pct = min(use * 100, 100.0)
    fill_cls = "cap-fill warn" if use > 0.8 else "cap-fill"
    label_text = (
        f"复核率 {review_rate:.3%} / 容量上限 {capacity:.2%} · 已使用 {use:.1%}"
        if capacity
        else "人工复核容量为 0"
    )
    st.markdown(
        f'<div class="cap-strip">'
        f'<span class="cap-label">人工复核容量使用率</span>'
        f'<div class="cap-track"><div class="{fill_cls}" style="width:{width_pct:.1f}%"></div></div>'
        f'<span class="cap-meta">{html.escape(label_text)}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )


def overview(report, hour_profile):
    metrics, cost = report["测试指标"], report["测试成本"]
    assumptions = report["成本假设"]
    n, fraud = report["总笔数"], report["欺诈笔数"]
    capacity = assumptions["复核容量"]
    use_ratio = cost["复核率"] / capacity if capacity else 0.0
    page_header(
        "数据概览",
        f"{report.get('数据来源', 'ULB creditcard.csv')} · 按 Time 升序切分，同秒不拆",
        tag=f"选定模型：{model_name(report['选定模型'])}",
    )
    values = [
        ("样本规模", f"{n:,}", f"欺诈 {fraud:,} 笔 · {fraud / n:.3%}", ""),
        ("测试集 PR-AUC", f"{metrics['平均精确率AP']:.4f}", "平均精确率 AP", ""),
        ("测试集 ROC-AUC", f"{metrics['ROC-AUC']:.4f}", "独立测试段", ""),
        ("测试集召回率", f"{metrics['召回率']:.2%}", f"精确率 {metrics['精确率']:.2%} · F1 {metrics['F1']:.4f}", ""),
        ("测试集复核率", f"{cost['复核率']:.3%}", f"上限 {capacity:.0%} · 占用 {use_ratio:.1%}", ""),
    ]
    for col, item in zip(st.columns(5, gap="small"), values, strict=True):
        with col:
            kpi_card(*item)

    left, right = st.columns([1.05, 1], gap="small")
    with left, st.container(border=True):
        card_header("测试集风险分数分布", f"{report['时间切分']['测试集']:,} 笔")
        frame = risk_distribution_frame(report["风险分布"])
        base = alt.Chart(frame).encode(
            y=alt.Y("风险区间:N", sort=None, title=None),
            x=alt.X(
                "交易笔数:Q",
                title="交易笔数",
                scale=alt.Scale(domain=[0, float(frame["交易笔数"].max()) * 1.44]),
                axis=alt.Axis(format="~s", tickCount=4),
            ),
        )
        bars = base.mark_bar(size=22, cornerRadiusEnd=3).encode(
            color=alt.Color(
                "处置:N",
                scale=alt.Scale(domain=["放行", "复核", "拦截"], range=[TEAL, AMBER, CRIMSON]),
                legend=alt.Legend(orient="top", direction="horizontal", title=None, offset=6),
            ),
            tooltip=["风险区间", "处置", alt.Tooltip("交易笔数:Q", format=","), alt.Tooltip("占比:Q", format=".3%")],
        )
        labels = base.mark_text(align="left", dx=5, fontSize=10.5, color="#F1F5F9").encode(text="标签:N")
        chart(bars + labels, 260, right_pad=18)

    with right, st.container(border=True):
        profile = hour_profile
        card_header("训练段小时趋势", hourly_trend_note(report))
        if profile.empty:
            st.info("暂无覆盖时长足够的训练小时。")
        else:
            x_enc = alt.X("相对小时:Q", axis=alt.Axis(tickMinStep=4, title=None))
            fraud_area = (
                alt.Chart(profile)
                .mark_area(color=AMBER, opacity=0.18, line={"color": AMBER, "strokeWidth": 1.8})
                .encode(
                    x=x_enc,
                    y=alt.Y("欺诈率:Q", title="欺诈率", axis=alt.Axis(format=".1%", tickCount=3)),
                    tooltip=[
                        alt.Tooltip("相对小时:Q", title="相对小时"),
                        alt.Tooltip("欺诈率:Q", format=".3%"),
                        alt.Tooltip("交易笔数:Q", format=","),
                    ],
                )
            )
            fraud_pts = (
                alt.Chart(profile)
                .mark_circle(color="#FBBF24", size=24)
                .encode(x="相对小时:Q", y="欺诈率:Q")
            )
            chart(fraud_area + fraud_pts, 124)

            amt_area = (
                alt.Chart(profile)
                .mark_area(color=CYAN, opacity=0.16, line={"color": CYAN, "strokeWidth": 1.8})
                .encode(
                    x=alt.X("相对小时:Q", axis=alt.Axis(tickMinStep=4, title="相对小时")),
                    y=alt.Y("平均金额:Q", title="平均金额", axis=alt.Axis(format=",.0f", tickCount=3)),
                    tooltip=[
                        alt.Tooltip("相对小时:Q", title="相对小时"),
                        alt.Tooltip("平均金额:Q", format=",.2f"),
                        alt.Tooltip("交易笔数:Q", format=","),
                    ],
                )
            )
            amt_pts = (
                alt.Chart(profile)
                .mark_circle(color="#7DD3FC", size=24)
                .encode(x="相对小时:Q", y="平均金额:Q")
            )
            chart(amt_area + amt_pts, 124)

    with st.container(border=True):
        card_header("时间切分", "按 Time 升序，同秒不跨段")
        splits = pd.DataFrame(report["时间切分详情"]).copy()
        splits["欺诈率"] = (splits["欺诈笔数"] / splits["笔数"]) * 100
        splits = splits[["数据段", "笔数", "欺诈笔数", "欺诈率", "起始相对秒", "结束相对秒"]]
        render_table(
            splits,
            column_config={
                "数据段": st.column_config.TextColumn("数据段", width="small"),
                "笔数": st.column_config.NumberColumn("交易笔数", format="%,d"),
                "欺诈笔数": st.column_config.NumberColumn("欺诈笔数", format="%,d"),
                "欺诈率": st.column_config.NumberColumn("欺诈率", format="%.3f%%"),
                "起始相对秒": st.column_config.NumberColumn("起始相对秒", format="%,d"),
                "结束相对秒": st.column_config.NumberColumn("结束相对秒", format="%,d"),
            },
            height=142,
        )

    sql = report["SQL数据概况"]
    hourly_scope = sql.get("小时画像口径", {})
    scope_note = "训练集 0%–70%（仅载入 Time、Amount、Class）"
    if hourly_scope.get("排除末小时"):
        hour, minutes = hourly_scope["末小时"], hourly_scope["末小时覆盖秒数"] / 60
        scope_note += f" · 第 {hour} 小时仅 {minutes:.1f} 分钟已剔除"
    section_header("SQLite 数据画像", scope_note, anchor_id="sqlite-profile")

    left, right = st.columns([0.92, 1.85], gap="small")
    with left, st.container(border=True):
        card_header("质量与规模", f"后端：{sql['执行后端']}")
        quality_rows = [
            {"核查项": "交易总数", "结果": f"{sql['交易总数']:,}"},
            {"核查项": "欺诈笔数", "结果": f"{sql['欺诈笔数']:,}"},
            {"核查项": "训练段欺诈率", "结果": f"{sql['欺诈率']:.3%}"},
            {"核查项": "缺失值总数", "结果": f"{sql['缺失值总数']:,}"},
            {"核查项": "全字段重复行", "结果": f"{sql['重复行数']:,}"},
        ]
        if "三列键重复行数" in sql:
            quality_rows.append({"核查项": "三列键重复行", "结果": f"{sql['三列键重复行数']:,}"})
        render_table(
            quality_rows,
            column_config={
                "核查项": st.column_config.TextColumn("核查项"),
                "结果": st.column_config.TextColumn("统计结果"),
            },
            height=242,
        )

    with right, st.container(border=True):
        card_header("金额分位", "正常 vs 欺诈")
        render_table(
            sql["金额分布"],
            column_config={
                "标签": st.column_config.TextColumn("标签", width="small"),
                "笔数": st.column_config.NumberColumn("笔数", format="%,d"),
                "平均金额": st.column_config.NumberColumn("平均金额", format="%,.2f"),
                "金额中位数": st.column_config.NumberColumn("中位数", format="%,.2f"),
                "金额P25": st.column_config.NumberColumn("P25", format="%,.2f"),
                "金额P75": st.column_config.NumberColumn("P75", format="%,.2f"),
                "金额P90": st.column_config.NumberColumn("P90", format="%,.2f"),
            },
            height=106,
        )
        amounts = sql_amount_bins_frame(sql["金额分箱"])
        band_order = ["0–10", "10–50", "50–100", "100–500", "500+", "缺失"]
        st.markdown(
            '<div class="card-sub" style="margin:2px 0 4px 0">金额区间笔数（各自独立横轴）</div>',
            unsafe_allow_html=True,
        )
        normal, fraud_col = st.columns(2, gap="small")
        for column, label, color, caption in (
            (normal, "正常", CYAN, "正常交易"),
            (fraud_col, "欺诈", CRIMSON, "欺诈交易"),
        ):
            with column:
                band = amounts.loc[amounts["标签"] == label]
                if band.empty:
                    st.info(f"暂无{caption}金额分箱数据。")
                    continue
                max_count = float(band["交易笔数"].max())
                base = alt.Chart(band).encode(
                    y=alt.Y("金额区间:N", sort=band_order, title=None),
                    x=alt.X(
                        "交易笔数:Q",
                        title=caption,
                        scale=alt.Scale(domain=[0, max(1.0, max_count * 1.24)]),
                        axis=alt.Axis(format="~s", tickCount=4),
                    ),
                )
                bars = base.mark_bar(size=15, cornerRadiusEnd=3).encode(
                    color=alt.value(color),
                    tooltip=[
                        "金额区间",
                        alt.Tooltip("交易笔数:Q", format=","),
                        alt.Tooltip("平均金额:Q", format=",.2f"),
                    ],
                )
                labels = base.mark_text(align="left", dx=4, fontSize=10, color="#F1F5F9").encode(
                    text=alt.Text("交易笔数:Q", format="~s"),
                )
                chart(bars + labels, 148)


def confusion_matrix_html(metrics):
    tn, fp = metrics["真阴性"], metrics["假阳性"]
    fn, tp = metrics["假阴性"], metrics["真阳性"]
    neg_total = tn + fp or 1
    pos_total = fn + tp or 1
    return (
        '<table class="cm-table">'
        "<thead><tr>"
        '<th class="row-head">实际 \\ 判定</th>'
        "<th>未告警（放行）</th>"
        "<th>告警（复核 + 拦截）</th>"
        "</tr></thead>"
        "<tbody>"
        f'<tr><th class="row-head">正常（{neg_total:,}）</th>'
        f'<td class="cm-tn"><div class="cm-num">{tn:,}</div><div class="cm-pct">{tn / neg_total:.2%} · 真阴性</div></td>'
        f'<td class="cm-fp"><div class="cm-num">{fp:,}</div><div class="cm-pct">{fp / neg_total:.2%} · 误报</div></td></tr>'
        f'<tr><th class="row-head">欺诈（{pos_total:,}）</th>'
        f'<td class="cm-fn"><div class="cm-num">{fn:,}</div><div class="cm-pct">{fn / pos_total:.2%} · 漏判</div></td>'
        f'<td class="cm-tp"><div class="cm-num">{tp:,}</div><div class="cm-pct">{tp / pos_total:.2%} · 命中</div></td></tr>'
        "</tbody></table>"
    )


def models(report):
    metrics = report["测试指标"]
    robustness = report.get("稳健性检验") or {}
    ap_ci = robustness.get("测试PR-AUC_95%CI")
    cost_ci = robustness.get("策略成本降幅_95%CI")
    ci_note = f"95% CI [{ap_ci[0]:.4f}, {ap_ci[1]:.4f}]" if ap_ci else "平均精确率 AP"
    val_split = next((r for r in report.get("时间切分详情", []) if r.get("数据段") == "验证集"), {})
    val_meta = f"{report['时间切分']['验证集']:,} 笔"
    if "欺诈笔数" in val_split:
        val_meta += f" · {val_split['欺诈笔数']:,} 笔欺诈"

    page_header(
        "模型评估",
        f"验证集 {report['时间切分']['验证集']:,} 笔选型 · 测试集 {report['时间切分']['测试集']:,} 笔冻结评估",
        tag=f"测试欺诈：{metrics['假阴性'] + metrics['真阳性']} 笔",
    )

    values = (
        ("选定模型", report["选定模型"], "按验证 PR-AUC 选定", "", True),
        ("测试集 PR-AUC", f"{metrics['平均精确率AP']:.4f}", ci_note, "", False),
        ("测试集 ROC-AUC", f"{metrics['ROC-AUC']:.4f}", "测试段", "", False),
        ("告警召回率", f"{metrics['召回率']:.2%}", f"精确率 {metrics['精确率']:.2%} · F1 {metrics['F1']:.4f}", "", False),
    )
    for col, item in zip(st.columns(4, gap="small"), values, strict=True):
        with col:
            kpi_card(item[0], item[1], item[2], tone=item[3], compact=item[4])

    # 第一行：验证集对比 + 测试集指标与 Bootstrap 置信区间
    left, right = st.columns(2, gap="small")
    with left, st.container(border=True):
        card_header("验证集对比", val_meta)
        comp = model_frame(report["模型比较"], report["选定模型"])
        render_table(
            comp[["模型", "验证PR-AUC", "验证ROC-AUC", "状态"]],
            column_config={
                "模型": st.column_config.TextColumn("模型"),
                "验证PR-AUC": st.column_config.NumberColumn("验证 PR-AUC", format="%.4f"),
                "验证ROC-AUC": st.column_config.NumberColumn("验证 ROC-AUC", format="%.4f"),
                "状态": st.column_config.TextColumn("选型", width="small"),
            },
            height=106,
        )
        if len(comp) >= 2:
            pr_vals = comp["验证PR-AUC"].dropna()
            gap = float(pr_vals.max() - pr_vals.min()) if not pr_vals.empty else 0.0
            st.markdown(
                f'<div class="inline-ci"><span>PR-AUC 差值 <strong>+{gap:.4f}</strong></span>'
                f"<span>{html.escape(roc_auc_range_note(comp))}</span></div>",
                unsafe_allow_html=True,
            )

    with right, st.container(border=True):
        resamples = robustness.get("重采样次数", 500)
        resample_method = robustness.get("重采样方式", "Bootstrap")
        block_seconds = robustness.get("时间块秒数")
        block_count = robustness.get("非空块数")
        if block_seconds and block_count:
            bootstrap_meta = f"{resamples} 次 {resample_method}（{block_seconds}s · {block_count} 块）"
        else:
            bootstrap_meta = f"{resamples} 次 {resample_method}"
        card_header("测试集指标", bootstrap_meta)
        test_row = {
            "平均精确率AP": metrics["平均精确率AP"],
            "ROC-AUC": metrics["ROC-AUC"],
            "精确率": metrics["精确率"] * 100,
            "召回率": metrics["召回率"] * 100,
            "F1": metrics["F1"],
        }
        render_table(
            [test_row],
            column_config={
                "平均精确率AP": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
                "ROC-AUC": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
                "精确率": st.column_config.NumberColumn("精确率", format="%.2f%%"),
                "召回率": st.column_config.NumberColumn("召回率", format="%.2f%%"),
                "F1": st.column_config.NumberColumn("F1", format="%.4f"),
            },
            height=72,
        )
        if ap_ci and cost_ci:
            ci_detail = f"样本仅 {metrics['假阴性'] + metrics['真阳性']} 笔欺诈，区间偏宽"
            if robustness.get("复核容量约束") and robustness.get("复核容量") is not None:
                ci_detail += f"；每轮限容 {robustness['复核容量']:.0%}"
            if robustness.get("单类重抽次数"):
                ci_detail += f"；单类重抽 {robustness['单类重抽次数']} 次"
            ci_detail += "。"
            st.markdown(
                f'<div class="inline-ci">'
                f"<span>PR-AUC 95% CI：<strong>[{ap_ci[0]:.4f}, {ap_ci[1]:.4f}]</strong></span>"
                f"<span>成本降幅 95% CI：<strong>[{cost_ci[0]:.2%}, {cost_ci[1]:.2%}]</strong></span>"
                f"</div>"
                f'<div class="card-sub" style="margin-top:4px">{html.escape(ci_detail)}</div>',
                unsafe_allow_html=True,
            )

    # 第二行：混淆矩阵 + 误差分析
    left, right = st.columns(2, gap="small")
    with left, st.container(border=True):
        threshold = report["策略"]["复核阈值"]
        card_header("混淆矩阵", f"复核线 {threshold:.6f}")
        st.markdown(confusion_matrix_html(metrics), unsafe_allow_html=True)

    with right, st.container(border=True):
        errors = report["误差分析"]
        share = errors["漏放损失前3笔占比"]
        share_text = f"前 3 笔漏放占直接损失 {share:.2%}" if share is not None else "无直接漏放损失"
        card_header("误差拆解", share_text)
        err_rows = []
        for label in ("漏判", "误报"):
            item = errors[label]
            loss = item.get("直接漏放损失")
            err_rows.append(
                {
                    "类别": label,
                    "笔数": item["笔数"],
                    "交易金额合计": f"{item['交易金额合计']:,.2f}",
                    "直接漏放损失": "—" if loss is None else f"{loss:,.2f}",
                }
            )
        render_table(
            err_rows,
            column_config={
                "类别": st.column_config.TextColumn("类别", width="small"),
                "笔数": st.column_config.NumberColumn("笔数", format="%,d"),
                "交易金额合计": st.column_config.TextColumn("交易金额合计"),
                "直接漏放损失": st.column_config.TextColumn("直接漏放损失"),
            },
            height=106,
        )
        st.markdown(
            f'<div class="card-sub" style="margin-top:4px">{html.escape(error_breakdown_note(errors))}</div>',
            unsafe_allow_html=True,
        )

    # 第三行：评分 PSI 稳定性监控 + 训练集去重敏感性对照
    monitor = report.get("分布监控")
    dedup = robustness.get("去重敏感性")
    if monitor or dedup:
        left, right = st.columns(2, gap="small")
        if monitor:
            with left, st.container(border=True):
                oos_monitor = monitor.get("验证集对比测试集")
                if oos_monitor:
                    active_monitor = oos_monitor
                    ref_key = "验证占比"
                    title_text = "评分 PSI（验证 vs 测试）"
                    axis_title = "验证评分十分位"
                    sub_text = (
                        f"样本外验证十分位分箱 · 参考线 0.10 / 0.25 · "
                        f"训练对照 PSI {monitor['评分PSI']:.4f}（{monitor['状态']}）"
                    )
                else:
                    active_monitor = monitor
                    ref_key = "训练占比"
                    title_text = "评分 PSI"
                    axis_title = "训练评分十分位"
                    sub_text = "训练十分位分箱 · 参考线 0.10 / 0.25"
                psi_val = active_monitor["评分PSI"]
                psi_status = active_monitor["状态"]
                pill_cls, dot_color = psi_status_style(psi_val)
                st.markdown(
                    f'<div class="card-head">'
                    f'<span class="card-title">{html.escape(title_text)}</span>'
                    f'<span class="status-pill {pill_cls}">'
                    f'<span class="status-dot" style="background:{dot_color}"></span>'
                    f"PSI {psi_val:.4f} · {html.escape(psi_status)}</span></div>"
                    f'<div class="card-sub" style="margin-bottom:4px">'
                    f"{html.escape(sub_text)}</div>",
                    unsafe_allow_html=True,
                )
                psi_df = psi_chart_frame(active_monitor["分箱"], ref_label=ref_key, ref_key=ref_key)
                deciles = [f"D{i}" for i in range(1, len(active_monitor["分箱"]) + 1)]
                bars = (
                    alt.Chart(psi_df)
                    .mark_bar(size=10, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
                    .encode(
                        x=alt.X("分箱:N", sort=deciles, title=axis_title, axis=alt.Axis(labelAngle=0)),
                        xOffset=alt.XOffset("样本段:N", sort=[ref_key, "测试占比"]),
                        y=alt.Y("占比:Q", title="占比", axis=alt.Axis(format=".0%", tickCount=3)),
                        color=alt.Color(
                            "样本段:N",
                            scale=alt.Scale(domain=[ref_key, "测试占比"], range=[LAVENDER, CYAN]),
                            legend=alt.Legend(orient="top", direction="horizontal", title=None),
                        ),
                        tooltip=[
                            "分箱",
                            "区间",
                            "样本段",
                            alt.Tooltip("占比:Q", format=".2%"),
                            alt.Tooltip("PSI贡献:Q", format=".5f"),
                        ],
                    )
                )
                chart(bars, 165)
                with st.expander("查看 PSI 十分位分箱明细"):
                    render_table(
                        active_monitor["分箱"],
                        column_config={
                            "分数下界": st.column_config.NumberColumn("分数下界", format="%.6f"),
                            "分数上界": st.column_config.NumberColumn("分数上界", format="%.6f"),
                            ref_key: st.column_config.NumberColumn(ref_key, format="percent"),
                            "测试占比": st.column_config.NumberColumn("测试占比", format="percent"),
                            "PSI贡献": st.column_config.NumberColumn("PSI 贡献", format="%.5f"),
                        },
                    )
                    if oos_monitor:
                        st.caption(
                            f"对照口径（训练集 vs 测试集样本内基准）：PSI {monitor['评分PSI']:.4f}（{monitor['状态']}）。"
                            "训练拟合效应可能抬高该数值，不宜直接解读为时序漂移。"
                        )
        if dedup:
            with right, st.container(border=True):
                card_header(
                    "训练去重对照",
                    f"剔除 {dedup['剔除训练重复行']:,} 行全字段重复",
                )
                dedup_df = pd.DataFrame(dedup["模型对照"]).copy()
                dedup_df["模型"] = dedup_df["模型"].map(model_name)
                dedup_df["验证变化"] = dedup_df["验证变化"].map(lambda v: f"{v:+.4f}")
                dedup_df["测试变化"] = dedup_df["测试变化"].map(lambda v: f"{v:+.4f}")
                render_table(
                    dedup_df[
                        [
                            "模型",
                            "原验证PR-AUC",
                            "去重验证PR-AUC",
                            "验证变化",
                            "原测试PR-AUC",
                            "去重测试PR-AUC",
                            "测试变化",
                        ]
                    ],
                    column_config={
                        "模型": st.column_config.TextColumn("模型"),
                        "原验证PR-AUC": st.column_config.NumberColumn("原验证 AP", format="%.4f"),
                        "去重验证PR-AUC": st.column_config.NumberColumn("去重验证 AP", format="%.4f"),
                        "验证变化": st.column_config.TextColumn("验证 Δ"),
                        "原测试PR-AUC": st.column_config.NumberColumn("原测试 AP", format="%.4f"),
                        "去重测试PR-AUC": st.column_config.NumberColumn("去重测试 AP", format="%.4f"),
                        "测试变化": st.column_config.TextColumn("测试 Δ"),
                    },
                    height=106,
                )
                # 紧凑对照柱图：去重前后测试集 PR-AUC
                cmp_rows = []
                for row in dedup["模型对照"]:
                    label = model_name(row["模型"]).replace("类别加权", "").strip()
                    cmp_rows.append({"模型": label, "版本": "原始训练", "测试PR-AUC": row["原测试PR-AUC"]})
                    cmp_rows.append({"模型": label, "版本": "去重训练", "测试PR-AUC": row["去重测试PR-AUC"]})
                if cmp_rows:
                    cmp_chart = (
                        alt.Chart(pd.DataFrame(cmp_rows))
                        .mark_bar(size=11, cornerRadiusEnd=2)
                        .encode(
                            y=alt.Y("模型:N", sort=["逻辑回归", "XGBoost"], title=None),
                            yOffset=alt.YOffset("版本:N", sort=["原始训练", "去重训练"]),
                            x=alt.X(
                                "测试PR-AUC:Q",
                                title="测试集 PR-AUC 对照",
                                scale=alt.Scale(domain=[0.0, dedup_axis_upper(cmp_rows)]),
                                axis=alt.Axis(tickCount=4),
                            ),
                            color=alt.Color(
                                "版本:N",
                                scale=alt.Scale(domain=["原始训练", "去重训练"], range=[LAVENDER, CYAN]),
                                legend=alt.Legend(orient="top", direction="horizontal", title=None, offset=4),
                            ),
                            tooltip=["模型", "版本", alt.Tooltip("测试PR-AUC:Q", format=".4f")],
                        )
                    )
                    chart(cmp_chart, 148)
                st.markdown(
                    f'<div class="card-sub" style="margin-top:2px">'
                    f"{html.escape(dedup_summary_note(dedup['模型对照']))}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                seg_rows = [
                    {"数据段": seg_label, **item}
                    for seg_label in ("验证集", "测试集")
                    for item in dedup.get(seg_label, [])
                ]
                if seg_rows:
                    with st.expander("查看验证 / 测试段去重敏感性"):
                        render_table(
                            seg_rows,
                            column_config={
                                "数据段": st.column_config.TextColumn("数据段", width="small"),
                                "口径": st.column_config.TextColumn("口径", width="small"),
                                "剔除笔数": st.column_config.NumberColumn("剔除", format="%,d"),
                                "PR-AUC": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
                                "模拟成本": st.column_config.NumberColumn("模拟成本", format="%,.2f"),
                                "工单笔数": st.column_config.NumberColumn("工单", format="%,d"),
                                "误报工单笔数": st.column_config.NumberColumn("误报工单", format="%,d"),
                            },
                            height=210,
                        )
                        if dedup.get("评估段口径"):
                            st.caption(dedup["评估段口径"])


def policy_what_if(thresholds, assumptions):
    scores = read_optional_csv(REPORT_DIR / "test_scores.csv")
    required = {"Amount", "欺诈标签", "风险评分"}
    if scores is None or scores.empty or not required <= set(scores.columns):
        st.info("暂无可用的逐笔测试评分。运行训练后可在此试算。")
        return
    st.markdown(
        '<div class="card-sub" style="margin-bottom:6px">'
        "冻结双阈值重算成本；超容量的低分复核单退回放行，拦截单不变。</div>",
        unsafe_allow_html=True,
    )
    default_multiplier = float(assumptions["欺诈损失倍数"])
    default_review_cost = float(assumptions["单笔人工复核费用"])
    default_false_cost = float(assumptions["单笔误拦成本"])
    default_capacity = float(100 * assumptions["复核容量"])
    left, right = st.columns(2, gap="medium")
    with left:
        multiplier = st.slider("欺诈损失倍数", 0.0, max(5.0, default_multiplier), default_multiplier, 0.1)
        review_cost = st.slider("单笔人工复核费用", 0.0, max(20.0, default_review_cost), default_review_cost, 0.5)
    with right:
        false_cost = st.slider("单笔误拦成本", 0.0, max(30.0, default_false_cost), default_false_cost, 0.5)
        capacity = st.slider("复核容量上限（%）", 0.0, max(10.0, default_capacity), default_capacity, 0.1)
    parameters = CostParameters(
        fraud_loss_multiplier=multiplier,
        false_block_cost=false_cost,
        review_cost=review_cost,
        review_capacity=capacity / 100,
        min_fraud_loss=assumptions["单笔欺诈损失下限"],
        review_recall=assumptions["复核欺诈召回率"],
        review_false_positive_rate=assumptions["复核正常误判率"],
    )
    try:
        result = cost_of_actions(
            scores["欺诈标签"],
            scores["风险评分"],
            thresholds["复核阈值"],
            thresholds["拦截阈值"],
            amounts=scores["Amount"],
            cost_params=parameters,
            enforce_capacity=True,
        )
    except (TypeError, ValueError) as err:
        LOGGER.warning("试算数据无效：%s", type(err).__name__)
        st.warning("逐笔评分数据无效，请重新生成训练报告。")
        return
    fields = ("放行笔数", "复核笔数", "拦截笔数", "复核率", "模拟成本", "全部放行模拟成本")
    row_dict = {key: result[key] for key in fields}
    row_dict["复核率"] = row_dict["复核率"] * 100
    render_table(
        [row_dict],
        column_config={
            "放行笔数": st.column_config.NumberColumn("放行笔数", format="%,d"),
            "复核笔数": st.column_config.NumberColumn("复核笔数", format="%,d"),
            "拦截笔数": st.column_config.NumberColumn("拦截笔数", format="%,d"),
            "复核率": st.column_config.NumberColumn("复核率", format="%.2f%%"),
            "模拟成本": st.column_config.NumberColumn("模拟成本", format="%,.2f"),
            "全部放行模拟成本": st.column_config.NumberColumn("全部放行基线", format="%,.2f"),
        },
        height=74,
    )
    st.caption(f"试算结果：{cost_change_label(result['相对全部放行成本变化'])}")


def policy_export_tab():
    queue_path = REPORT_DIR / "alert_queue.csv"
    try:
        payload = queue_path.read_bytes()
    except FileNotFoundError:
        st.info("暂无工单文件。运行训练后可以导出冻结策略的复核与拦截明细。")
        return
    except OSError as err:
        LOGGER.warning("读取工单失败：%s", type(err).__name__)
        st.warning("工单文件暂时不可读。")
        return
    preview = read_optional_csv(queue_path)
    meta_text = f"文件：{queue_path.name} · 大小：{len(payload) / 1024:.1f} KB"
    if preview is not None and not preview.empty:
        meta_text += f" · 共 {len(preview):,} 条待处置交易"
    col_info, col_btn = st.columns([3, 1], vertical_alignment="center")
    with col_info:
        st.markdown(f'<div class="card-sub">{html.escape(meta_text)}</div>', unsafe_allow_html=True)
    with col_btn:
        st.download_button(
            "下载工单 CSV",
            payload,
            file_name=queue_path.name,
            mime="text/csv",
            type="primary",
            width="stretch",
            on_click="ignore",
        )
    if preview is not None and not preview.empty:
        render_table(preview.head(5), height=210)


def engineering_deliverables_expander():
    """风险策略页底部折叠展示真实的 Hive SQL 与 Linux 批处理脚本。"""
    candidates = [
        ("sql/hive/00_ddl_ods_dwd_ads.hql", "sql"),
        ("sql/hive/01_train_profile_and_eda.hql", "sql"),
        ("sql/hive/02_scoring_decision_and_psi.hql", "sql"),
        ("scripts/run_batch_scoring.sh", "bash"),
        ("scripts/crontab.example", "text"),
    ]
    available = []
    for rel_path, lang in candidates:
        path = ROOT / rel_path
        if path.is_file():
            available.append((rel_path, path, lang))

    with st.expander("工程化交付：Hive SQL 迁移脚本与 Linux 批处理调度", expanded=False):
        if not available:
            st.info("未检测到工程化脚本文件，请检查 sql/hive/ 与 scripts/ 目录。")
            return
        labels = [item[0] for item in available]
        selected_label = st.selectbox(
            "选择脚本文件",
            labels,
            index=0,
            key="ops_script_selector",
        )
        selected_path, selected_lang = next((p, lang) for label, p, lang in available if label == selected_label)
        try:
            payload = selected_path.read_bytes()
            content = payload.decode("utf-8")
        except (OSError, UnicodeDecodeError) as err:
            LOGGER.warning("读取工程化脚本 %s 失败：%s", selected_label, type(err).__name__)
            st.warning(f"脚本 {selected_label} 暂时不可读。")
            return

        c_meta, c_btn = st.columns([3, 1], vertical_alignment="center")
        with c_meta:
            line_count = len(content.splitlines())
            st.markdown(
                f'<div class="card-sub">路径：{html.escape(selected_label)} · '
                f'{line_count:,} 行 · {len(payload) / 1024:.1f} KB</div>',
                unsafe_allow_html=True,
            )
        with c_btn:
            st.download_button(
                "下载脚本",
                payload,
                file_name=selected_path.name,
                mime="text/plain",
                type="secondary",
                width="stretch",
                key="ops_script_download",
                on_click="ignore",
            )
        st.code(content, language=selected_lang)
        st.markdown(
            '<div class="note-strip">'
            "全部 3 份 .hql 已在本地 Docker hive-metastore（apache/hive:4.0.0）+ spark-thrift（apache/spark:3.5.6）"
            "共享 hive-warehouse 卷环境下通过 Beeline 端到端实跑验证（3/3 PASS）。"
            "边界说明：当前 58.30% 成本降幅为离线模拟结果，批处理与 Hive SQL 均为 T+1 离线链路，非线上实时拦截；"
            "ULB 公开集仅覆盖约 48 小时且 V1–V28 为匿名主成分。"
            "</div>",
            unsafe_allow_html=True,
        )


@st.fragment
def policy(report):
    costs, thresholds, assumptions = report["测试成本"], report["策略"], report["成本假设"]
    change = costs["相对全部放行成本变化"]
    change_note = cost_change_label(change)
    note_tone = "good" if (change is not None and change < 0) else ("alert" if (change is not None and change > 0) else "")
    page_header(
        "风险策略",
        "验证集定双阈值 · 测试集固定评估",
        tag=f"放行 {costs['放行笔数']:,} · 复核 {costs['复核笔数']:,} · 拦截 {costs['拦截笔数']:,}",
    )

    vals = (
        ("复核阈值", f"{thresholds['复核阈值']:.6f}", "告警线（复核+拦截）", ""),
        ("拦截阈值", f"{thresholds['拦截阈值']:.6f}", "直接拦截线", ""),
        ("测试集复核率", f"{costs['复核率']:.3%}", f"{costs['复核笔数']} 笔复核 · 上限 {assumptions['复核容量']:.0%}", ""),
        ("测试集模拟成本", f"{costs['模拟成本']:,.2f}", change_note, note_tone),
    )
    for col, item in zip(st.columns(4, gap="small"), vals, strict=True):
        with col:
            kpi_card(*item)

    capacity_strip(costs["复核率"], assumptions["复核容量"])

    # 中部双栏卡片：左=敏感性热力图，右=成本构成+大额漏放案例
    left, right = st.columns([0.96, 1.04], gap="small")
    with left, st.container(border=True):
        card_header("成本敏感性（3×3）", "高亮格为基准 1× / 6")
        frame = cost_sensitivity_frame(report["成本敏感性分析"])
        low, high = float(frame["模拟成本"].min()), float(frame["模拟成本"].max())
        base = alt.Chart(frame).encode(
            x=alt.X(
                "误拦费用:O",
                sort=["3", "6", "12"],
                title="单笔误拦成本",
                scale=alt.Scale(paddingInner=0.05, paddingOuter=0.03),
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y(
                "欺诈倍数:O",
                sort=["0.5×", "1×", "2×"],
                title="欺诈损失倍数",
                scale=alt.Scale(paddingInner=0.05, paddingOuter=0.03),
            ),
        )
        rect = base.mark_rect(cornerRadius=3, strokeWidth=2.5).encode(
            color=alt.Color(
                "模拟成本:Q",
                scale=alt.Scale(domain=[low, high], range=HEATMAP_SCALE),
                legend=None,
            ),
            stroke=alt.condition(
                (alt.datum["欺诈损失倍数"] == 1.0) & (alt.datum["误拦成本"] == 6.0),
                alt.value(CYAN),
                alt.value("#23304A"),
            ),
            tooltip=[
                alt.Tooltip("欺诈倍数:N", title="欺诈损失倍数"),
                alt.Tooltip("误拦费用:N", title="误拦成本"),
                alt.Tooltip("模拟成本:Q", format=",.2f"),
                alt.Tooltip("相对全部放行成本变化:Q", format="+.1%"),
            ],
        )
        text = base.mark_text(fontSize=12.5, fontWeight=600, color="#F8FAFC").encode(
            text=alt.Text("模拟成本:Q", format=",.0f"),
        )
        chart(rect + text, 310)
        st.markdown(
            f'<div class="card-sub" style="margin-top:4px">'
            f"{html.escape(sensitivity_review_note(report['成本敏感性分析']))}</div>",
            unsafe_allow_html=True,
        )

    with right, st.container(border=True):
        card_header("模拟成本构成", f"全放行基线 {costs['全部放行模拟成本']:,.2f}")
        names = ["漏放欺诈损失", "人工复核费用", "预计误拦损失"]
        total_cost = costs["模拟成本"] or 1.0
        cost_frame = pd.DataFrame(
            [
                {"成本项": k, "成本": costs[k], "标签": f"{costs[k]:,.2f} ({costs[k] / total_cost:.1%})"}
                for k in names
            ]
        )
        cost_base = alt.Chart(cost_frame).encode(
            y=alt.Y("成本项:N", sort=names, title=None),
            x=alt.X(
                "成本:Q",
                title=None,
                scale=alt.Scale(domain=[0, float(cost_frame["成本"].max()) * 1.38]),
                axis=alt.Axis(tickCount=4, format=",.0f"),
            ),
        )
        cost_bars = cost_base.mark_bar(size=18, cornerRadiusEnd=3).encode(
            color=alt.Color("成本项:N", scale=alt.Scale(domain=names, range=[CRIMSON, AMBER, CYAN]), legend=None),
            tooltip=["成本项", alt.Tooltip("成本:Q", format=",.2f")],
        )
        cost_labels = cost_base.mark_text(align="left", dx=5, fontSize=10.5, color="#F1F5F9").encode(text="标签:N")
        chart(cost_bars + cost_labels, 114)

        st.markdown(
            '<div class="card-head" style="margin-top:4px">'
            '<span class="card-title">大额漏放案例 Top-5</span>'
            '<span class="card-sub">得分低于复核线</span></div>',
            unsafe_allow_html=True,
        )
        cases = pd.DataFrame(report["大额漏放案例"]).rename(
            columns={"Time": "相对时间（秒）", "Amount": "交易金额"}
        )
        if cases.empty:
            st.info("没有测试集漏放案例。")
        else:
            top5 = cases.head(5).copy()
            top5["风险评分"] = top5["风险评分"] * 100
            render_table(
                top5,
                column_config={
                    "相对时间（秒）": st.column_config.NumberColumn("相对时间（秒）", format="%,d"),
                    "交易金额": st.column_config.NumberColumn("交易金额", format="%,.2f"),
                    "风险评分": st.column_config.NumberColumn("风险评分", format="%.2f%%"),
                },
                height=212,
            )

    # 底部交互工作台 Tabs
    with st.container(border=True):
        tab_review, tab_whatif, tab_export, tab_detail = st.tabs(
            ["三层动作复盘", "参数试算（What-If）", "导出工单", "敏感性明细与假设"]
        )
        with tab_review:
            layers = report.get("分层复盘")
            if layers:
                layer_df = pd.DataFrame(layers).copy()
                total_n = int(layer_df["交易笔数"].sum()) or 1
                layer_df["笔数占比"] = (layer_df["交易笔数"] / total_n) * 100
                layer_df["命中率"] = layer_df["命中率"] * 100
                layer_df["减损贡献显示"] = layer_df["减损贡献"].map(lambda v: f"{v:+,.2f}")
                render_table(
                    layer_df[["处置动作", "交易笔数", "笔数占比", "实际欺诈数", "命中率", "分层成本", "减损贡献显示"]],
                    column_config={
                        "处置动作": st.column_config.TextColumn("处置动作", width="small"),
                        "交易笔数": st.column_config.NumberColumn("交易笔数", format="%,d"),
                        "笔数占比": st.column_config.NumberColumn("占比", format="%.2f%%"),
                        "实际欺诈数": st.column_config.NumberColumn("实际欺诈", format="%,d"),
                        "命中率": st.column_config.NumberColumn("命中率", format="%.2f%%"),
                        "分层成本": st.column_config.NumberColumn("分层成本", format="%,.2f"),
                        "减损贡献显示": st.column_config.TextColumn("减损贡献"),
                    },
                    height=142,
                )
                st.markdown(
                    f'<div class="note-strip" style="margin-top:6px">'
                    f"{html.escape(layer_contribution_note(layers))}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.info("当前报告不包含分层复盘数据。")
        with tab_whatif:
            policy_what_if(thresholds, assumptions)
        with tab_export:
            policy_export_tab()
        with tab_detail:
            sub_left, sub_right = st.columns([1.45, 1], gap="small")
            with sub_left:
                card_header("敏感性明细", "重搜验证阈值")
                scenarios = report["成本敏感性分析"]
                render_table(
                    [
                        {
                            key: r[key] * 100 if key in ("验证复核率", "复核率") else r[key]
                            for key in (
                                "欺诈损失倍数",
                                "误拦成本",
                                "复核阈值",
                                "拦截阈值",
                                "验证复核率",
                                "复核率",
                                "模拟成本",
                            )
                        }
                        for r in scenarios
                    ],
                    column_config={
                        "欺诈损失倍数": st.column_config.NumberColumn("损失倍数", format="%.1f×"),
                        "误拦成本": st.column_config.NumberColumn("误拦成本", format="%.1f"),
                        "复核阈值": st.column_config.NumberColumn("复核阈值", format="%.6f"),
                        "拦截阈值": st.column_config.NumberColumn("拦截阈值", format="%.6f"),
                        "验证复核率": st.column_config.NumberColumn("验证复核率", format="%.2f%%"),
                        "复核率": st.column_config.NumberColumn("测试复核率", format="%.2f%%"),
                        "模拟成本": st.column_config.NumberColumn("模拟成本", format="%,.2f"),
                    },
                    height=220,
                )
            with sub_right:
                card_header("成本假设与对照")
                render_table(
                    [{"参数项": k, "假设值": f"{v:g}"} for k, v in assumptions.items()],
                    height=150,
                )
                cmp_rows = [
                    {
                        "数据段": "验证集",
                        "复核率": thresholds["复核率"] * 100,
                        "模拟成本": thresholds["模拟成本"],
                        "成本变化": format_cost_change_pct(thresholds["相对全部放行成本变化"]),
                    },
                    {
                        "数据段": "测试集",
                        "复核率": costs["复核率"] * 100,
                        "模拟成本": costs["模拟成本"],
                        "成本变化": format_cost_change_pct(costs["相对全部放行成本变化"]),
                    },
                ]
                render_table(
                    cmp_rows,
                    column_config={
                        "复核率": st.column_config.NumberColumn("复核率", format="%.3f%%"),
                        "模拟成本": st.column_config.NumberColumn("模拟成本", format="%,.2f"),
                    },
                    height=106,
                )

    engineering_deliverables_expander()


def feature_view(rows, signed=False):
    frame, extent = feature_chart_frame(rows, signed)
    if frame.empty:
        st.info("暂无特征重要性数据。")
        return
    if signed:
        base = alt.Chart(frame).encode(y=alt.Y("特征:N", sort=frame["特征"].tolist(), title=None))
        bars = base.mark_bar(size=18, cornerRadiusEnd=3).encode(
            x=alt.X(
                "系数:Q",
                title="标准化系数",
                scale=alt.Scale(domain=[-extent, extent]),
                axis=alt.Axis(gridDash=[2, 3], gridColor=GRID),
            ),
            color=alt.Color(
                "方向:N",
                scale=alt.Scale(domain=["正向", "负向"], range=[CYAN, CRIMSON]),
                legend=alt.Legend(orient="top", direction="horizontal", title=None),
            ),
            tooltip=["特征", alt.Tooltip("系数:Q", format="+.4f"), alt.Tooltip("绝对值:Q", format=".4f")],
        )
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#475569", strokeWidth=1).encode(x="x:Q")
        labels = (
            base.mark_text(align="left", fontSize=10.5, fontWeight=600)
            .transform_filter(alt.datum["系数"] >= 0)
            .encode(x="标签位置:Q", text="数值标签:N", color=alt.value("#F1F5F9"))
            + base.mark_text(align="right", fontSize=10.5, fontWeight=600)
            .transform_filter(alt.datum["系数"] < 0)
            .encode(x="标签位置:Q", text="数值标签:N", color=alt.value("#F1F5F9"))
        )
        plot = zero + bars + labels
    else:
        base = alt.Chart(frame).encode(y=alt.Y("特征:N", sort=frame["特征"].tolist(), title=None))
        bars = base.mark_bar(size=18, cornerRadiusEnd=3, color=CYAN).encode(
            x=alt.X(
                "重要性:Q",
                title="特征重要性（平均分裂增益占比）",
                scale=alt.Scale(domain=[0, extent]),
                axis=alt.Axis(gridDash=[2, 3], gridColor=GRID),
            ),
            tooltip=["特征", alt.Tooltip("重要性:Q", format=".4f")],
        )
        labels = base.mark_text(align="left", dx=4, fontSize=10.5, fontWeight=600, color="#F1F5F9").encode(
            x="标签位置:Q", text="数值标签:N"
        )
        plot = bars + labels
    chart(plot, 360)


def features(report):
    page_header(
        "特征解释",
        "逻辑回归系数与 XGBoost 平均分裂增益占比 Top-10",
        tag=f"选定模型：{model_name(report['选定模型'])}",
    )
    selected_xgboost = report["选定模型"] == "XGBoost"
    left_role = "对照模型" if selected_xgboost else "选定模型"
    right_role = "选定模型" if selected_xgboost else "对照模型"
    left, right = st.columns(2, gap="small")
    with left, st.container(border=True):
        card_header(f"{left_role} · 逻辑回归系数", "标准化系数方向")
        feature_view(report["LR系数"], True)
    with right, st.container(border=True):
        card_header(f"{right_role} · XGBoost 重要性", "平均分裂增益占比")
        feature_view(report["特征重要性"], False)
    with st.expander("Top-10 数值明细", expanded=False):
        left, right = st.columns(2, gap="small")
        with left:
            render_table(
                feature_detail_frame(report["LR系数"]),
                column_config={
                    "系数": st.column_config.NumberColumn("标准化系数", format="%.4f"),
                    "绝对值": st.column_config.NumberColumn("绝对值", format="%.4f"),
                },
            )
        with right:
            render_table(
                feature_detail_frame(report["特征重要性"]),
                column_config={"重要性": st.column_config.NumberColumn("平均分裂增益占比", format="%.4f")},
            )
    st.markdown(
        '<div class="note-strip">'
        "V1–V28 为 PCA 匿名主成分，无法还原为设备、商户或地域。"
        "系数和增益只反映统计关联，不能当作因果原因。"
        "</div>",
        unsafe_allow_html=True,
    )


def select_ai_question(question):
    st.session_state["ai_selected_question"] = question
    st.session_state["ai_question"] = question


@st.fragment
def ai_page(report, revision):
    page_header(
        "AI 分析",
        "基于脱敏汇总报告问答，未启用在线服务时输出离线摘要",
        tag="仅含汇总字段",
    )
    config = load_ai_config(secrets=st.secrets)

    # 单行引擎状态栏（连接详情收入折叠区）
    with st.container(border=True):
        c_status, c_toggle = st.columns([3.2, 1.0], vertical_alignment="center")
        with c_toggle:
            online = st.checkbox("启用在线模型服务", value=config.ready, disabled=not config.ready)
        with c_status:
            dot_color = EMERALD if online else SLATE
            state_label = "在线分析" if online else "离线摘要"
            detail_part = (
                f'<span class="engine-sep">·</span><span>{html.escape(config.model)}</span>'
                if config.model
                else '<span class="engine-sep">·</span><span>未配置模型</span>'
            )
            st.markdown(
                f'<div class="engine-bar">'
                f'<span class="status-dot" style="background:{dot_color}"></span>'
                f'<span class="engine-title">{state_label}</span>'
                f"{detail_part}"
                f'<span class="engine-sep">·</span>'
                f'<span style="color:{SLATE}">不传逐笔记录</span>'
                f"</div>",
                unsafe_allow_html=True,
            )

    with st.expander("连接配置与摘要字段", expanded=False):
        meta_rows = [
            {"配置项": "当前模式", "值": "在线分析" if online else "离线分析"},
            {"配置项": "模型名称", "值": config.model or "未配置"},
            {"配置项": "服务域名", "值": config.host or "未配置"},
            {"配置项": "超时上限", "值": f"{config.timeout:g} 秒"},
            {"配置项": "配置来源", "值": config.source or "无"},
        ]
        c1, c2 = st.columns([1, 1.9], gap="small")
        with c1:
            render_table(meta_rows, height=205)
        with c2:
            context = build_context(report)
            render_table([{"字段": k, "摘要内容": str(v)[:180]} for k, v in context.items()], height=205)
            st.caption("接口可见范围仅限上表，不含原始 CSV 或逐笔明细。")

    section_header("预设问题", "选中后回填，点生成执行")
    questions = (
        "逻辑回归和 XGBoost 在验证集表现如何？",
        "测试集漏判和误报情况如何？",
        "测试集复核容量使用了多少？",
        "测试集模拟成本由哪些部分构成？",
        "哪些特征对风控评分影响最明显？",
    )
    selected_question = st.session_state.get("ai_selected_question")
    for group_index, group in enumerate((questions[:3], questions[3:])):
        cols = st.columns(3, gap="small")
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

    question = st.text_area(
        "分析问题",
        key="ai_question",
        max_chars=500,
        height=88,
        placeholder="选中上方问题或直接输入想问的内容…",
    )
    if st.session_state.get("ai_revision") != revision:
        st.session_state["ai_revision"] = revision
        st.session_state.pop("ai_result", None)

    b_col, note_col = st.columns([0.9, 4.1], vertical_alignment="center")
    with b_col:
        submitted = st.button("生成分析", type="primary", key="ai_submit", width="stretch")
    with note_col:
        hint = (
            "已回填，点击「生成分析」"
            if selected_question and question == selected_question
            else "仅解释冻结报告，不改动模型或阈值"
        )
        st.markdown(f'<span class="card-sub">{html.escape(hint)}</span>', unsafe_allow_html=True)

    if submitted:
        with st.spinner("正在生成分析摘要..."):
            result = answer_question(question, report, config=config if online else AIConfig())
        st.session_state["ai_result"] = (question, result)

    if "ai_result" in st.session_state:
        asked, result = st.session_state["ai_result"]
        mode = result.get("mode", "offline")
        error_msg = result.get("error")
        with st.container(key="ai-answer", border=True):
            if mode == "ai":
                source_label = f"在线模型 · {config.model}"
                pill_cls = "good"
            elif mode == "offline-fallback":
                source_label = "离线降级"
                pill_cls = "warn"
            else:
                source_label = "离线摘要"
                pill_cls = ""
            st.markdown(
                f'<div class="answer-eyebrow">'
                f'<span class="answer-label">分析摘要 · {html.escape(asked)}</span>'
                f'<span class="status-pill {pill_cls}">{html.escape(source_label)}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
            if mode == "offline-fallback" or error_msg:
                st.warning(str(error_msg or "在线服务不可用，已降级为同主题离线摘要。"))
            st.markdown(result["answer"])
            tags = "".join(f'<span class="source-tag">{html.escape(field)}</span>' for field in result["sources"])
            st.markdown(f'<div class="source-footer"><span>引用报告字段</span>{tags}</div>', unsafe_allow_html=True)


if not REPORT.is_file():
    st.error("缺少实验报告，请先运行训练命令。")
    st.stop()

report_stat = REPORT.stat()
report = load_report(str(REPORT), report_stat.st_mtime_ns, report_stat.st_size)
hour_profile = read_optional_csv(REPORT_DIR / "hour_profile.csv")
alert_queue = read_optional_csv(REPORT_DIR / "alert_queue.csv")
test_scores = read_optional_csv(REPORT_DIR / "test_scores.csv")
consistency_warnings = artifact_consistency_warnings(report, hour_profile, alert_queue, test_scores)
if hour_profile is None:
    hour_profile = pd.DataFrame(report.get("小时概况", []))

with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<div class="sidebar-eyebrow">RISK OPERATIONS</div>'
        '<div class="sidebar-title">反欺诈风险工作台</div>'
        '<div class="sidebar-sub">ULB 信用卡风控</div>'
        "</div>"
        '<div class="sidebar-section-label">视图</div>',
        unsafe_allow_html=True,
    )
    page = st.radio("视图", PAGES, label_visibility="collapsed")
    delta = report["测试成本"]["相对全部放行成本变化"]
    delta_str = format_cost_change_pct(delta)
    delta_cls = "sidebar-v pos" if (delta is not None and delta < 0) else "sidebar-v"
    st.markdown(
        '<div class="sidebar-snapshot">'
        '<div class="sidebar-section-label" style="padding:0;margin-bottom:4px">测试段快照</div>'
        f'<div class="sidebar-kv"><span class="sidebar-k">选定模型</span>'
        f'<span class="sidebar-v">{html.escape(report["选定模型"])}</span></div>'
        f'<div class="sidebar-kv"><span class="sidebar-k">测试集 AP</span>'
        f'<span class="sidebar-v">{report["测试指标"]["平均精确率AP"]:.4f}</span></div>'
        f'<div class="sidebar-kv"><span class="sidebar-k">成本变化</span>'
        f'<span class="{delta_cls}">{html.escape(delta_str)}</span></div>'
        f'<div class="sidebar-kv"><span class="sidebar-k">样本规模</span>'
        f'<span class="sidebar-v">{report["总笔数"]:,}</span></div>'
        "</div>"
        '<div class="sidebar-snapshot" style="margin-top:0.9rem">'
        '<div class="sidebar-section-label" style="padding:0;margin-bottom:4px">工程化扩展</div>'
        '<div class="sidebar-kv"><span class="sidebar-k">Hive SQL</span>'
        '<span class="sidebar-v pos">3/3 实跑</span></div>'
        '<div class="sidebar-kv"><span class="sidebar-k">批处理调度</span>'
        '<span class="sidebar-v">Linux + PSI</span></div>'
        "</div>",
        unsafe_allow_html=True,
    )

for warning_text in consistency_warnings:
    st.warning(warning_text)

routes = {PAGES[1]: models, PAGES[2]: policy, PAGES[3]: features}
if page == PAGES[0]:
    overview(report, hour_profile)
elif page == PAGES[4]:
    ai_page(report, f"{report_stat.st_mtime_ns}:{report_stat.st_size}")
else:
    routes[page](report)
