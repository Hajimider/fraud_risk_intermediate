#!/usr/bin/env bash
set -euo pipefail

# ULB 交易反欺诈离线批量打分与 PSI 漂移监控脚本
# 说明：
# - 仓库真实 CLI 入口为 `run.py score`（支持 --input / --bundle / --output），
#   容量上限默认读取模型工件内 cost_parameters.review_capacity（当前为 0.02）。
# - 本脚本为离线批处理与监控编排层，不代表线上实时拦截。
# - 退出码约定：
#   0 = 打分与巡检完成（PSI < psi_alert；若在 [psi_warn, psi_alert) 仅记录 WARN）
#   2 = 参数错误、前置检查失败或打分执行失败
#   3 = 打分完成但 PSI >= psi_alert（明显漂移告警，供 cron/调度器报警）

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

INPUT_PATH=""
OUTPUT_PATH="${PROJECT_ROOT}/reports/batch_alert_queue.csv"
ARTIFACT_DIR="${PROJECT_ROOT}/artifacts"
BASELINE_REPORT="${PROJECT_ROOT}/reports/latest.json"
CAPACITY=""
PSI_WARN="0.10"
PSI_ALERT="0.25"
LOG_DIR="${PROJECT_ROOT}/logs"
DRY_RUN=0

usage() {
  cat <<'EOF'
用法:
  bash scripts/run_batch_scoring.sh --input <CSV> [选项]

选项:
  --input PATH            待打分交易 CSV（必填，需含 Time/Amount/V1..V28）
  --output PATH           输出复核/拦截工单 CSV（默认: reports/batch_alert_queue.csv）
  --artifact-dir DIR      模型工件目录，内含 model_bundle.joblib（默认: artifacts）
  --baseline-report PATH  基线报告 JSON，用于读取验证集 PSI 分箱（默认: reports/latest.json）
  --capacity FLOAT        可选，人工复核容量上限覆盖值 [0, 1]（未指定时沿用工件内 review_capacity）
  --psi-warn FLOAT        PSI 轻度漂移预警阈值（默认: 0.10）
  --psi-alert FLOAT       PSI 明显漂移告警阈值，触发退出码 3（默认: 0.25）
  --log-dir DIR           日志与结构化监控摘要输出目录（默认: logs）
  --dry-run               仅校验参数并打印执行计划，不执行打分与落盘
  -h, --help              显示帮助
EOF
}

log_msg() {
  local level="$1"
  local msg="$2"
  local ts
  ts="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  local line="[${ts}] [${level}] ${msg}"
  printf '%s\n' "$line"
  if [[ -n "${LOG_FILE:-}" && "$DRY_RUN" -eq 0 ]]; then
    printf '%s\n' "$line" >> "$LOG_FILE"
  fi
}

die_config() {
  printf '[ERROR] %s\n' "$1" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input)
      [[ $# -ge 2 ]] || die_config "--input 缺少参数值"
      INPUT_PATH="$2"
      shift 2
      ;;
    --output)
      [[ $# -ge 2 ]] || die_config "--output 缺少参数值"
      OUTPUT_PATH="$2"
      shift 2
      ;;
    --artifact-dir)
      [[ $# -ge 2 ]] || die_config "--artifact-dir 缺少参数值"
      ARTIFACT_DIR="$2"
      shift 2
      ;;
    --baseline-report)
      [[ $# -ge 2 ]] || die_config "--baseline-report 缺少参数值"
      BASELINE_REPORT="$2"
      shift 2
      ;;
    --capacity)
      [[ $# -ge 2 ]] || die_config "--capacity 缺少参数值"
      CAPACITY="$2"
      shift 2
      ;;
    --psi-warn)
      [[ $# -ge 2 ]] || die_config "--psi-warn 缺少参数值"
      PSI_WARN="$2"
      shift 2
      ;;
    --psi-alert)
      [[ $# -ge 2 ]] || die_config "--psi-alert 缺少参数值"
      PSI_ALERT="$2"
      shift 2
      ;;
    --log-dir)
      [[ $# -ge 2 ]] || die_config "--log-dir 缺少参数值"
      LOG_DIR="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die_config "未知参数: $1（使用 --help 查看用法）"
      ;;
  esac
done

[[ -n "$INPUT_PATH" ]] || die_config "必须通过 --input 指定待打分交易 CSV"

BUNDLE_PATH="${ARTIFACT_DIR%/}/model_bundle.joblib"
RUN_ID="$(date -u '+%Y%m%dT%H%M%SZ')"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_CMD="$PYTHON_BIN"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_CMD="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_CMD="python"
else
  die_config "未找到可用的 python3 或 python 可执行文件"
fi

# 校验数值阈值（不依赖 bc，直接使用 Python）
"$PYTHON_CMD" - "$PSI_WARN" "$PSI_ALERT" "$CAPACITY" <<'PYEOF' || exit 2
import math, sys
warn, alert, cap = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
if not (math.isfinite(warn) and math.isfinite(alert) and 0 <= warn <= alert):
    raise SystemExit("PSI 阈值须满足 0 <= --psi-warn <= --psi-alert")
if cap != "":
    c = float(cap)
    if not (math.isfinite(c) and 0 <= c <= 1):
        raise SystemExit("--capacity 须在 [0, 1] 范围内")
PYEOF

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_msg "INFO" "DRY-RUN 模式：仅校验参数与打印执行计划"
  log_msg "INFO" "PROJECT_ROOT=${PROJECT_ROOT}"
  log_msg "INFO" "INPUT_PATH=${INPUT_PATH} (exists=$([[ -f "$INPUT_PATH" ]] && echo true || echo false))"
  log_msg "INFO" "BUNDLE_PATH=${BUNDLE_PATH} (exists=$([[ -f "$BUNDLE_PATH" ]] && echo true || echo false))"
  log_msg "INFO" "BASELINE_REPORT=${BASELINE_REPORT} (exists=$([[ -f "$BASELINE_REPORT" ]] && echo true || echo false))"
  log_msg "INFO" "OUTPUT_PATH=${OUTPUT_PATH}"
  log_msg "INFO" "LOG_DIR=${LOG_DIR}"
  log_msg "INFO" "CAPACITY=${CAPACITY:-<bundle_default>} PSI_WARN=${PSI_WARN} PSI_ALERT=${PSI_ALERT}"
  log_msg "INFO" "PLANNED_CMD=${PYTHON_CMD} ${PROJECT_ROOT}/run.py score --input ${INPUT_PATH} --bundle ${BUNDLE_PATH} --output ${OUTPUT_PATH}"
  exit 0
fi

# 正式运行：初始化日志目录与前置存在性检查
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR%/}/batch_scoring_${RUN_ID}.log"
SUMMARY_JSON="${LOG_DIR%/}/batch_scoring_${RUN_ID}.json"
: > "$LOG_FILE"

export PYTHONIOENCODING=utf-8

log_msg "INFO" "启动离线批量打分任务 run_id=${RUN_ID}"

for required_file in "${PROJECT_ROOT}/run.py" "$INPUT_PATH" "$BUNDLE_PATH" "$BASELINE_REPORT"; do
  if [[ ! -f "$required_file" ]]; then
    log_msg "ERROR" "前置检查失败，文件不存在: ${required_file}"
    exit 2
  fi
done

# 仅在未指定 --capacity 或与工件默认值一致时直接调用真实 CLI `run.py score`
CAPACITY_MODE="cli_default_bundle"
if [[ -n "$CAPACITY" ]]; then
  BUNDLE_CAPACITY="$("$PYTHON_CMD" - "$PROJECT_ROOT" "$BUNDLE_PATH" <<'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
from scoring import load_bundle
print(load_bundle(sys.argv[2])["cost_parameters"]["review_capacity"])
PYEOF
  )" || { log_msg "ERROR" "读取模型工件容量配置失败: ${BUNDLE_PATH}"; exit 2; }
  IS_SAME_CAP="$("$PYTHON_CMD" -c 'import sys; print("1" if abs(float(sys.argv[1]) - float(sys.argv[2])) <= 1e-12 else "0")' "$CAPACITY" "$BUNDLE_CAPACITY")"
  if [[ "$IS_SAME_CAP" != "1" ]]; then
    CAPACITY_MODE="capacity_override"
    log_msg "INFO" "检测到显式容量覆盖: bundle=${BUNDLE_CAPACITY} -> override=${CAPACITY}"
  fi
fi

if [[ "$CAPACITY_MODE" == "cli_default_bundle" ]]; then
  log_msg "INFO" "执行 CLI 打分: ${PYTHON_CMD} run.py score --input ${INPUT_PATH} --bundle ${BUNDLE_PATH} --output ${OUTPUT_PATH}"
  if ! "$PYTHON_CMD" "${PROJECT_ROOT}/run.py" score \
      --input "$INPUT_PATH" \
      --bundle "$BUNDLE_PATH" \
      --output "$OUTPUT_PATH" >> "$LOG_FILE" 2>&1; then
    log_msg "ERROR" "批量打分 CLI 执行失败，请检查日志: ${LOG_FILE}"
    exit 2
  fi
else
  log_msg "INFO" "按容量覆盖调用 scoring.py API 输出工单: ${OUTPUT_PATH}"
  if ! "$PYTHON_CMD" - "$PROJECT_ROOT" "$INPUT_PATH" "$BUNDLE_PATH" "$OUTPUT_PATH" "$CAPACITY" >> "$LOG_FILE" 2>&1 <<'PYEOF'
from pathlib import Path
import sys
import pandas as pd

root, src, bundle_path, dst, cap = sys.argv[1:6]
sys.path.insert(0, root)
from fraud_model import validate_transactions
from scoring import load_bundle, make_alert_queue, predict_scores, scored_transactions

source, artifact, output = map(Path, (src, bundle_path, dst))
if output.resolve() in {source.resolve(), artifact.resolve()}:
    raise ValueError("输出路径不能覆盖输入 CSV 或模型工件")
frame = validate_transactions(pd.read_csv(source))
bundle = load_bundle(artifact)
scores = predict_scores(bundle["model"], frame)
scored = scored_transactions(frame, scores, bundle["review_threshold"], bundle["block_threshold"], review_capacity=float(cap))
queue = make_alert_queue(scored)
output.parent.mkdir(parents=True, exist_ok=True)
queue.to_csv(output, index=False, encoding="utf-8-sig")
PYEOF
  then
    log_msg "ERROR" "容量覆盖批量打分失败，请检查日志: ${LOG_FILE}"
    exit 2
  fi
fi

# 轻量全量 PSI 漂移检测与拦截统计（复用 scoring.py + reports/latest.json 验证集基准分箱）
set +e
MONITOR_OUT="$("$PYTHON_CMD" - "$PROJECT_ROOT" "$INPUT_PATH" "$BUNDLE_PATH" "$BASELINE_REPORT" "$OUTPUT_PATH" "$CAPACITY" "$PSI_WARN" "$PSI_ALERT" "$RUN_ID" "$CAPACITY_MODE" "$SUMMARY_JSON" <<'PYEOF'
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

(
    root, input_path, bundle_path, baseline_path, output_path,
    cap_arg, psi_warn_s, psi_alert_s, run_id, cap_mode, summary_path
) = sys.argv[1:12]
sys.path.insert(0, root)

from fraud_model import validate_transactions
from scoring import load_bundle, predict_scores, scored_transactions

psi_warn, psi_alert = float(psi_warn_s), float(psi_alert_s)
frame = validate_transactions(pd.read_csv(input_path))
bundle = load_bundle(bundle_path)
effective_cap = float(cap_arg) if cap_arg != "" else float(bundle["cost_parameters"]["review_capacity"])
scores = predict_scores(bundle["model"], frame)
scored = scored_transactions(
    frame, scores, bundle["review_threshold"], bundle["block_threshold"], review_capacity=effective_cap
)

report = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
baseline_bins = report["分布监控"]["验证集对比测试集"]["分箱"]
edges = np.array([baseline_bins[0]["分数下界"], *[b["分数上界"] for b in baseline_bins]], dtype=float)
expected_raw = np.array([b["验证占比"] for b in baseline_bins], dtype=float)
observed_raw = np.histogram(scores, bins=edges)[0] / len(scores)
epsilon = 1e-6
expected = np.maximum(expected_raw, epsilon)
observed = np.maximum(observed_raw, epsilon)
expected /= expected.sum()
observed /= observed.sum()
psi = float(((observed - expected) * np.log(observed / expected)).sum())

if psi >= psi_alert:
    psi_status, exit_code = "明显漂移", 3
elif psi >= psi_warn:
    psi_status, exit_code = "轻度漂移", 0
else:
    psi_status, exit_code = "稳定", 0

counts = scored["处置动作"].value_counts().to_dict()
total = len(scored)
review_cnt = int(counts.get("复核", 0))
block_cnt = int(counts.get("拦截", 0))
allow_cnt = int(counts.get("放行", 0))
review_limit = int(np.floor(total * effective_cap))

summary = {
    "run_id": run_id,
    "mode": "offline_batch_scoring",
    "input_path": input_path,
    "output_path": output_path,
    "bundle_path": bundle_path,
    "capacity_mode": cap_mode,
    "effective_review_capacity": effective_cap,
    "review_limit_count": review_limit,
    "review_threshold": float(bundle["review_threshold"]),
    "block_threshold": float(bundle["block_threshold"]),
    "total_rows": total,
    "allow_count": allow_cnt,
    "review_count": review_cnt,
    "block_count": block_cnt,
    "alert_queue_count": review_cnt + block_cnt,
    "review_rate": review_cnt / total,
    "capacity_utilization": (review_cnt / review_limit) if review_limit > 0 else 0.0,
    "psi_baseline": "validation_deciles_from_latest_json",
    "psi_score": psi,
    "psi_warn": psi_warn,
    "psi_alert": psi_alert,
    "psi_status": psi_status,
}
Path(summary_path).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False))
sys.exit(exit_code)
PYEOF
)"
MONITOR_EXIT=$?
set -e

if [[ "$MONITOR_EXIT" -ne 0 && "$MONITOR_EXIT" -ne 3 ]]; then
  log_msg "ERROR" "PSI 漂移监控与统计计算失败 (exit=${MONITOR_EXIT}) ${MONITOR_OUT}"
  exit 2
fi

log_msg "INFO" "监控摘要: ${MONITOR_OUT}"
log_msg "INFO" "结构化摘要已写入: ${SUMMARY_JSON}"

if [[ "$MONITOR_EXIT" -eq 3 ]]; then
  log_msg "ERROR" "PSI 超过告警阈值 (${PSI_ALERT})，触发明显漂移告警，退出码 3"
  exit 3
fi

# 轻度漂移日志提示（不中断批处理）
if "$PYTHON_CMD" - "$SUMMARY_JSON" <<'PYEOF'
import json, sys
s = json.loads(open(sys.argv[1], encoding="utf-8").read())
sys.exit(0 if s["psi_status"] == "轻度漂移" else 1)
PYEOF
then
  log_msg "WARN" "PSI 达到预警区间 [${PSI_WARN}, ${PSI_ALERT})，请关注近期评分分布变化"
fi

log_msg "INFO" "离线批量打分与 PSI 监控完成"
exit 0
