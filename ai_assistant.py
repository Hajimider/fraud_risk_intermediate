"""读取训练报告，生成离线摘要或调用 AI 解释结果。

AI 只解释已有报告，不参与模型训练、阈值搜索或风险决策。
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib import request
from urllib.error import HTTPError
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
    return f"{name}（匿名主成分）" if re.fullmatch(r"V\d+", name) else name


def build_context(report: Mapping[str, Any]) -> dict[str, Any]:
    """白名单只取汇总指标与全局特征统计，不取漏放案例或逐笔行。"""
    keys = (
        "时间切分",
        "模型比较",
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
        **summary,
        "冻结阈值": {key: report.get("策略", {}).get(key) for key in ("复核阈值", "拦截阈值")},
        "LR系数": report.get("LR系数", [])[:5],
        "特征重要性": report.get("特征重要性", [])[:5],
    }


def _question_topic(question):
    text = str(question).lower()
    topics = (
        ("特征", ("特征", "系数", "增益", "主成分"), ("LR系数", "特征重要性")),
        ("误差", ("误差", "漏判", "漏放", "误报", "混淆"), ("误差分析", "测试指标", "冻结阈值")),
        ("成本", ("成本", "损失", "敏感性"), ("测试成本", "成本假设", "成本敏感性分析")),
        ("策略", ("复核", "拦截", "阈值", "容量", "策略"), ("测试成本", "成本假设", "冻结阈值")),
        ("模型", ("模型", "验证集", "逻辑回归", "xgboost"), ("模型比较", "选定模型", "时间切分")),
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
    if topic == "模型":
        results = "，".join(
            f"{MODEL_NAMES.get(row['模型'], row['模型'])} 的 PR-AUC 为 {_number(row.get('验证PR-AUC'), '.4f')}、"
            f"ROC-AUC 为 {_number(row.get('验证ROC-AUC'), '.4f')}"
            for row in context.get("模型比较", [])
        ) or "报告未记录验证集模型比较数值"
        selected = context.get("选定模型")
        judgment = f"{selected} 按验证集 PR-AUC 入选。" if selected else "报告未记录验证集选出的模型。"
        evidence = (
            f"{results}。两类模型在同一验证集比较，便于判断谁能把更多欺诈交易排到高分区。"
            "欺诈在样本中很少，所以用兼顾查准和查全的指标来选模型。"
        )
        follow_up = (
            "实际安排复核时，可以把两个模型在相同工单量下命中的欺诈笔数并排比较。"
            "验证集欺诈比例是随机排序时 PR-AUC 的参考基线，模型的实际结果可与它对照。"
            "对照相同复核量下的欺诈命中数，也能把排序指标落到人工处理结果上。若要比较模型是否稳定，可按多个独立日期重新切分数据，观察两种模型的指标是否改变。计算复核收益时，还应记录实际的审核识别率、平均等待时长和误拦处置成本。"
        )
    elif topic == "误差":
        errors = context.get("误差分析", {})
        missed = errors.get("漏判", {})
        false_alerts = errors.get("误报", {})
        judgment = "从冻结告警线看，漏判影响欺诈损失，误报则会占用人工复核资源或影响正常交易。"
        evidence = (
            f"测试集漏判 {_number(missed.get('笔数'), ',d')} 笔、误报 {_number(false_alerts.get('笔数'), ',d')} 笔。"
            f"按金额计算，前三笔大额漏放占直接漏放损失的比例为 {_number(errors.get('漏放损失前3笔占比'), '.2%')}。"
            "告警统计把人工复核和直接拦截合在一起，正常交易被告警后仍可能通过人工复核。"
        )
        follow_up = (
            "复盘时可以把漏判按金额排序，检查高金额样本的风险评分离告警线有多远，再按小时看误报是否集中。"
            "如果考虑调整告警线，还要一起对照人工工单数量和拦截正常交易的代价。漏判金额合计和误报笔数也可以分别跟踪，前者反映资金损失集中程度，后者有助于安排复核工作。"
        )
    elif topic == "策略":
        capacity = context.get("成本假设", {}).get("复核容量")
        review_rate = cost.get("复核率")
        utilization = review_rate / capacity if review_rate is not None and capacity else None
        judgment = "可以用测试集复核率除以设定上限，了解这套策略使用了多少人工处理名额。"
        evidence = (
            f"测试集复核 {_number(cost.get('复核笔数'), ',d')} 笔，复核率 {_number(review_rate, '.2%')}，"
            f"相当于使用了 {_number(utilization, '.2%')} 的设定容量。"
            f"复核线和拦截线分别为 {_number(thresholds.get('复核阈值'), '.4f')} 和 {_number(thresholds.get('拦截阈值'), '.4f')}。"
            "分数处于两条线之间的交易会进入人工队列。"
        )
        follow_up = (
            "如果要据此安排人手，可以继续按小时统计待复核笔数，看看交易高峰是否会出现积压。"
            "有了实际的处理时长和人员排班后，就能估算高峰每小时可处理多少笔，并判断队列能否当天清空。按全部交易计算的平均复核率容易掩盖短时高峰。若有优先级队列，还可以单独检查高分交易从告警到审核的等待时间，以及是否超过业务时限。"
        )
    elif topic == "成本":
        judgment = "测试集模拟成本包含漏放欺诈损失、人工复核费用和预计误拦损失。"
        evidence = (
            f"合计 {_number(cost.get('模拟成本'), ',.2f')}，其中漏放 {_number(cost.get('漏放欺诈损失'), ',.2f')}，"
            f"复核 {_number(cost.get('人工复核费用'), ',.2f')}，误拦 {_number(cost.get('预计误拦损失'), ',.2f')}。"
            f"相比全部放行的成本变化为 {_number(cost.get('相对全部放行成本变化'), '+.2%')}。"
        )
        follow_up = (
            "漏放按交易金额计算，少数高金额样本就可能抬高总额。"
            "复核按工单笔数计费，误拦则合计直接拦截的正常交易与人工复核可能错拦的份额。"
            "做预算时，可以先把人工的实际费用和正常交易被拦截的损失代入，再比较不同场景的成本构成。复核识别率也会左右漏放损失，可以用实际复核记录估计这项参数。调整参数以后，还要查看节省的损失能否覆盖增加的工单和误拦，并把复核耗时计入人员安排。"
        )
    elif topic == "特征":
        lr = "、".join(row["特征"] for row in context.get("LR系数", [])[:3]) or "暂无记录"
        tree = "、".join(row["特征"] for row in context.get("特征重要性", [])[:3]) or "暂无记录"
        judgment = "两种模型各有一套特征排序，逻辑回归可以看方向，树模型可以看分裂时特征贡献的相对增益。"
        evidence = (
            f"逻辑回归标准化系数绝对值排在前面的特征是 {lr}，"
            f"XGBoost 原生特征重要性排在前面的是 {tree}。"
            "逻辑回归的正系数对应更高的评分，负系数对应更低的评分。"
            "树模型的增益大小可以用来排序，无法据此判断增减方向。"
        )
        follow_up = (
            "这些匿名主成分无法直接还原成商户、设备或地区，系数和增益描述的是模型里的统计关联。"
            "如果要跟踪模型表现，可以对照训练期和后续交易的高排名特征分布，看这些信号在新样本中是否发生变化。排名靠前的特征也可以结合新样本上的排序表现一起复查。"
        )
    else:
        judgment = "评估这套模型可以先看它能否把欺诈往高分段集中，再看冻结阈值产生的人工工作量。"
        evidence = (
            f"测试集 PR-AUC 为 {_number(metrics.get('平均精确率AP'), '.4f')}，"
            f"ROC-AUC 为 {_number(metrics.get('ROC-AUC'), '.4f')}，"
            f"复核率为 {_number(cost.get('复核率'), '.2%')}。"
            "PR-AUC 反映查准与查全之间的整体权衡，比较时可以把该时间段实际欺诈比例作为参照。"
        )
        follow_up = (
            "如果需要判断策略是否适合实际交易，可以按小时统计人工复核的命中笔数，按金额区间检查漏放损失。"
            "同时记录直接拦截造成的正常交易损失，并用现行规则处理同一批交易作为对照，再估算调整的影响。如果大多数误报集中在少量时段，可以先复查这些时段的样本构成，把正常交易的额外等待时间也纳入比较，同时观察整体告警量是否挤占审核人手。"
        )
    boundary = (
        "模型选择和阈值都在验证集确定，独立测试集用于检验这套固定配置的表现。"
        "如果交易结构发生变化，可以在更新的历史样本上重新比较，并另外留出一段交易检验。"
    )
    answer = "\n\n".join((judgment + evidence, follow_up, boundary))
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


LOGGER = logging.getLogger(__name__)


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
        LOGGER.info("AI 使用离线摘要：在线服务配置未就绪")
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
    except Exception as err:
        if isinstance(err, HTTPError):
            LOGGER.warning("AI 请求降级：HTTP %d", err.code)
        else:
            LOGGER.warning("AI 请求降级：%s", type(err).__name__)
        return {**fallback, "mode": "offline-fallback", "error": "在线服务请求失败，已生成同主题的离线分析。"}
