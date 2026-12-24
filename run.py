"""运行训练、演示、批量评分或 Streamlit 看板。"""

import argparse
import json
import logging
import subprocess
import sys

from experiments import run_experiment
from fraud_model import DEFAULT_SEED, DEFAULT_TREES, ROOT
from scoring import score_csv

LOGGER = logging.getLogger(__name__)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="ULB 信用卡欺诈建模与成本决策")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="运行合成数据演示")
    demo.add_argument("--rows", type=int, default=12000)
    train = commands.add_parser("train", help="训练 data/creditcard.csv")
    train.add_argument("--data", default=str(ROOT / "data" / "creditcard.csv"))
    for command, destination in ((demo, "reports/demo"), (train, "reports")):
        command.add_argument("--trees", type=int, default=DEFAULT_TREES)
        command.add_argument("--seed", type=int, default=DEFAULT_SEED)
        command.add_argument("--output-dir", default=destination)
    score = commands.add_parser("score", help="批量评分并导出复核、拦截工单")
    score.add_argument("--input", required=True, help="待评分交易 CSV")
    score.add_argument("--bundle", default="artifacts/model_bundle.joblib", help="自己训练生成的可信模型工件")
    score.add_argument("--output", required=True, help="输出工单 CSV")
    commands.add_parser("dashboard", help="启动 Streamlit 看板")
    args = parser.parse_args()
    if args.command == "dashboard":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard.py")], cwd=ROOT, check=True)
        return
    try:
        if args.command == "score":
            score_csv(args.input, args.bundle, args.output)
            return
        report = run_experiment(
            getattr(args, "data", None),
            rows=getattr(args, "rows", 12000),
            trees=args.trees,
            seed=args.seed,
            output_dir=args.output_dir,
        )
    except (ValueError, OSError, RuntimeError) as err:
        LOGGER.error("%s 操作失败：%s", args.command, err)
        parser.exit(2)
    result = {key: report[key] for key in ("数据来源", "选定模型", "测试指标", "测试成本")}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
