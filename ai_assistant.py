"""读取训练报告，生成离线摘要或调用 AI 解释结果。

AI 只解释已有报告，不参与模型训练、阈值搜索或风险决策。
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib import request
from urllib.parse import urlsplit

from dotenv import dotenv_values

DEFAULT_REPORT = Path(__file__).resolve().parent / "reports" / "latest.json"
DEFAULT_ENV_FILE = Path(__file__).resolve().parent / ".env"
MAX_QUESTION_LENGTH = 500
DEFAULT_TIMEOUT_SECONDS = 90.0


def load_report(path: str | Path = DEFAULT_REPORT) -> dict[str, Any]:
    """读取报告，拒绝非对象格式的 JSON。"""
    report_path = Path(path)
    if not report_path.exists():
        raise FileNotFoundError(f"找不到训练报告：{report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("训练报告必须是 JSON 对象")
    return report


MODEL_NAMES = {
    "logistic": "类别加权逻辑回归",
    "逻辑回归": "类别加权逻辑回归",
    "xgboost": "类别加权 XGBoost",
    "XGBoost": "类别加权 XGBoost",
}
AMOUNT_NAMES = {"amount": "仅原始金额", "log": "仅对数金额", "both": "原始+对数金额"}


@dataclass(frozen=True)
class AIConfig:
    api_key: str = field(default="", repr=False)
    base_url: str = field(default="", repr=False)
    model: str = ""
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    source: str = ""

    @property
    def host(self):
        return urlsplit(self.base_url).hostname or ""

    @property
    def ready(self):
        return bool(self.api_key and self.base_url and self.model)


def _clean(value):
    text = str(value or "").strip()
    if text.lower().startswith(("your-", "your_", "<", "sk-xxx")) or text.lower() in {
        "changeme",
        "replace_me",
        "...",
        "none",
        "sk-...",
        "sk-placeholder",
    }:
        return ""
    return text


@lru_cache(maxsize=4)
def _read_local_env(path: str, modified_ns: int, size: int):
    return dotenv_values(path, interpolate=False)


def load_ai_config(environ=None, secrets=None):
    """每个字段优先使用 Secrets，再查环境变量和项目配置。"""
    env = os.environ if environ is None else environ
    # 注入 environ 时采用隔离配置，便于测试或显式离线运行。
    if environ is None and DEFAULT_ENV_FILE.is_file():
        env_stat = DEFAULT_ENV_FILE.stat()
        local = _read_local_env(str(DEFAULT_ENV_FILE), env_stat.st_mtime_ns, env_stat.st_size)
    else:
        local = {}
    layers = ((secrets, "Secrets"), (env, ""), (local, ""))

    def resolve(*keys):
        for mapping, source in layers:
            if mapping is None:
                continue
            for key in keys:
                try:
                    value = _clean(mapping.get(key))
                except (FileNotFoundError, KeyError):
                    continue
                if value:
                    return value, source or ("OPENAI_*" if key.startswith("OPENAI_") else "AI_*"), key
        return "", "", ""

    api_key, key_source, key_name = resolve("AI_API_KEY", "OPENAI_API_KEY")
    base_url, url_source, _ = resolve("AI_BASE_URL", "OPENAI_BASE_URL")
    model, model_source, _ = resolve("AI_MODEL", "OPENAI_MODEL")
    timeout, _, _ = resolve("AI_TIMEOUT_SECONDS")
    if key_name == "OPENAI_API_KEY":
        base_url = base_url or "https://api.openai.com/v1"
        model = model or "gpt-4o-mini"
    try:
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
            base_url = ""
    except ValueError:
        base_url = ""
    try:
        seconds = float(timeout)
    except ValueError:
        seconds = DEFAULT_TIMEOUT_SECONDS
    seconds = min(300.0, max(10.0, seconds)) if math.isfinite(seconds) else DEFAULT_TIMEOUT_SECONDS
    sources = " / ".join(dict.fromkeys(source for source in (key_source, url_source, model_source) if source))
    return AIConfig(api_key, base_url.rstrip("/"), model, seconds, sources)


def feature_name(name):
    if name == "Amount":
        return "交易金额 (Amount)"
    if name == "LogAmount":
        return "对数金额 (LogAmount)"
    return f"{name}（匿名主成分）" if re.fullmatch(r"V\d+", name) else name


def build_context(report: Mapping[str, Any]) -> dict[str, Any]:
    """白名单只取汇总指标与全局特征统计，不取漏放案例或逐笔行。"""
    keys = (
        "时间切分",
        "滚动验证窗口",
        "模型比较",
        "金额消融",
        "测试指标",
        "测试成本",
        "成本假设",
        "成本敏感性分析",
        "误差分析",
    )
    summary = {key: report[key] for key in keys if key in report}
    return {
        "数据来源": report.get("数据来源"),
        "样本规模": {"交易笔数": report.get("总笔数"), "欺诈笔数": report.get("欺诈笔数")},
        "选定模型": MODEL_NAMES.get(report.get("选定模型"), report.get("选定模型")),
        "选定金额特征": AMOUNT_NAMES.get(report.get("选定金额特征")),
        **summary,
        "冻结阈值": {key: report.get("策略", {}).get(key) for key in ("复核阈值", "拦截阈值")},
        "LR系数": report.get("LR系数", [])[:5],
        "特征重要性": report.get("特征重要性", [])[:5],
    }


def _question_topic(question):
    text = str(question).lower()
    topics = (
        ("校准", ("校准", "brier"), ("测试指标",)),
        ("特征", ("特征", "shap", "主成分"), ("LR系数", "特征重要性", "选定模型")),
        ("成本", ("成本", "损失", "敏感性"), ("测试成本", "成本假设", "成本敏感性分析")),
        ("策略", ("复核", "拦截", "阈值", "容量", "策略"), ("测试成本", "成本假设", "冻结阈值")),
        ("模型", ("模型", "消融", "滚动"), ("模型比较", "滚动验证窗口", "选定模型")),
    )
    for topic, words, sources in topics:
        if any(word in text for word in words):
            return topic, sources
    return "概览", ("样本规模", "测试指标", "测试成本")


def _number(value, spec):
    return format(value, spec) if value is not None else "未记录"


def offline_answer(question: str, report: Mapping[str, Any]) -> dict[str, Any]:
    context = build_context(report)
    topic, sources = _question_topic(question)
    metrics = context.get("测试指标", {})
    cost = context.get("测试成本", {})
    thresholds = context.get("冻结阈值", {})
    model_results = "、".join(
        f"{MODEL_NAMES.get(row['模型'], row['模型'])} 的平均 PR-AUC 为 {_number(row.get('平均PR-AUC'), '.4f')}"
        for row in context.get("模型比较", [])
    ) or "报告没有记录模型对比数值"
    if topic == "模型":
        judgment = f"从滚动验证看，{context.get('选定模型') or '当前选定模型'}适合作为本次后续评估对象，但各时间窗口表现有起伏，不能只凭单个窗口判断稳定性。"
        evidence = f"{model_results}。这些数值反映不同时间段对欺诈交易的排序能力，PR-AUC 越高，越有利于把有限复核资源优先分配给高风险交易。"
    elif topic == "校准":
        judgment = "Platt 校准改善了风险分数的概率解释性，便于把模型排序结果转换成可供策略使用的风险估计。"
        evidence = f"测试集 Brier 从未校准的 {_number(metrics.get('未校准Brier'), '.4f')} 降到校准后的 {_number(metrics.get('Brier'), '.4f')}。较低的 Brier 表示概率预测整体误差更小，但不能替代对高风险分段的单独检查。"
    elif topic == "策略":
        judgment = "当前复核量处于设定容量之内，双阈值策略可以把中间风险交易交给人工处理。"
        evidence = f"测试集复核率为 {_number(cost.get('复核率'), '.2%')}，容量上限为 {_number(context.get('成本假设', {}).get('复核容量'), '.0%')}；复核与拦截阈值分别为 {_number(thresholds.get('复核阈值'), '.4f')} 和 {_number(thresholds.get('拦截阈值'), '.4f')}。"
    elif topic == "成本":
        judgment = "按报告采用的成本假设，冻结策略的模拟成本低于全部放行基线，主要价值来自减少欺诈漏放损失。"
        evidence = f"策略成本为 {_number(cost.get('模拟成本'), ',.2f')}，全部放行为 {_number(cost.get('全部放行模拟成本'), ',.2f')}，相对变化 {_number(cost.get('相对全部放行成本变化'), '+.1%')}。这些金额按漏放损失、人工复核和误拦截成本拆分。"
    elif topic == "特征":
        lr = "、".join(feature_name(row["特征"]) for row in context.get("LR系数", [])[:3]) or "暂无记录"
        tree = "、".join(feature_name(row["特征"]) for row in context.get("特征重要性", [])[:3]) or "暂无记录"
        judgment = "两类模型的特征解释可以帮助定位与风险评分关联较强的信号，但它们描述的是模型关联，不构成欺诈原因的证明。"
        evidence = f"逻辑回归系数绝对值较高的特征包括 {lr}；XGBoost 全局 SHAP 排名前列的是 {tree}。V1 至 V28 为匿名化 PCA 特征，无法直接映射到具体商户、设备或地区。"
    else:
        judgment = "测试集指标显示模型具备较强的欺诈排序能力，策略复核量也保持在有限范围，结果适合作为离线决策比较的依据。"
        evidence = f"测试集 PR-AUC 为 {_number(metrics.get('平均精确率AP'), '.4f')}，ROC-AUC 为 {_number(metrics.get('ROC-AUC'), '.4f')}，复核率为 {_number(cost.get('复核率'), '.2%')}。PR-AUC 更直接反映少数类欺诈样本的排序质量。"
    closing = "落地时应先在验证集确定阈值，再固定参数评估独立测试集；测试结果只用于估计冻结策略表现，模拟成本依赖报告中的损失和复核假设，不能直接视为线上收益。"
    closing += "上线前还需按渠道、时间段和金额区间检查告警命中与误拦截分布，并确认人工团队能承接预期工单量；若样本结构或成本参数变化，应重新评估阈值。对于欺诈样本较少的时间窗，单看精确率或 ROC-AUC 容易产生误判，建议同时比较复核命中率、召回表现和现行规则基线。"
    answer = "\n\n".join((judgment, evidence, closing))
    return {"mode": "offline", "answer": answer, "sources": [key for key in sources if key in context]}

def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(url, data=body, headers=headers, method="POST")
    with request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _message_content(response: Mapping[str, Any]) -> str:
    if not isinstance(response, Mapping):
        raise ValueError("模型响应必须是对象")
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("模型响应缺少 choices")
    message = choices[0].get("message", {})
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts = [item.get("text", "") for item in content if isinstance(item, dict)]
        joined = "".join(parts).strip()
        if joined:
            return joined
    raise ValueError("模型响应缺少可读文本")


def normalize_answer(text: str) -> str:
    """去掉 AI 正文重复的报告字段段落，来源由页面统一呈现。"""
    lines = str(text).splitlines()
    cleaned: list[str] = []
    skip_field_list = False
    field_heading = re.compile(r"^\s{0,3}(?:#{1,6}\s*)?(?:\*\*)?使用的报告字段(?:\*\*)?\s*[:：]?(.*)$")
    any_heading = re.compile(r"^\s{0,3}#{1,6}\s+")
    for line in lines:
        match = field_heading.match(line)
        if match:
            skip_field_list = not bool(match.group(1).strip())
            continue
        if skip_field_list:
            if any_heading.match(line):
                skip_field_list = False
            else:
                continue
        heading = re.match(r"^(\s{0,3})#{1,6}\s+(.+?)\s*#*\s*$", line)
        cleaned.append(f"{heading.group(1)}**{heading.group(2)}**" if heading else line)
    return "\n".join(cleaned).strip()


def answer_question(
    question: str,
    report: Mapping[str, Any] | None = None,
    report_path: str | Path = DEFAULT_REPORT,
    environ: Mapping[str, str] | None = None,
    transport: Callable | None = None,
    *,
    config: AIConfig | None = None,
) -> dict[str, Any]:
    """服务不可用或回复为空时，返回同主题的离线分析。"""
    loaded_report = report if report is not None else load_report(report_path)
    fallback = offline_answer(question, loaded_report)
    config = config if config is not None else load_ai_config(environ)
    if not config.ready:
        return fallback
    url = config.base_url
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {
        "model": config.model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是一位资深反欺诈风险分析师。结合给定报告，直接回答用户的问题，写成自然、克制的中文分析，控制在280至400个汉字，分为两到三段。"
                    "先给明确判断，再引用报告中的具体数字并解释业务含义，最后简要说明操作建议和验证集、测试集的职责边界。"
                    "只使用报告提供的数据，缺失信息要明确说明，不推断因果，不编造结果。比例最多保留两位小数，金额最多两位小数，指标最多四位小数。"
                    "不要使用方括号模板、标题符号、Markdown表格、五位及以上的小数，也不要出现抓手、闭环、赋能、痛点、值得注意的是、综上所述或总而言之。"
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"问题": question[:MAX_QUESTION_LENGTH], "报告": build_context(loaded_report)}, ensure_ascii=False
                ),
            },
        ],
        "temperature": 0.35,
        "max_tokens": 720,
    }
    if "dashscope" in config.base_url.lower() or "qwen" in config.model.lower():
        payload["enable_thinking"] = False
    try:
        response = (transport or _post_json)(
            url,
            payload,
            {"Content-Type": "application/json", "Authorization": f"Bearer {config.api_key}"},
            config.timeout,
        )
        answer = normalize_answer(_message_content(response))
        if not answer:
            raise ValueError("回复为空")
        return {"mode": "ai", "answer": answer, "sources": fallback["sources"]}
    except Exception:
        return {**fallback, "mode": "offline-fallback", "error": "在线服务请求失败，已生成同主题的离线分析。"}
