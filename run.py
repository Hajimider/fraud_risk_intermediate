"""运行训练、演示或 Streamlit 看板。"""

import argparse
import json
import subprocess
import sys

from fraud_model import ROOT, run


def main():
    parser = argparse.ArgumentParser(description="ULB 信用卡欺诈建模与成本决策")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="运行合成数据演示")
    demo.add_argument("--rows", type=int, default=12000)
    train = commands.add_parser("train", help="训练 data/creditcard.csv")
    for command in (demo, train):
        command.add_argument("--data", default=str(ROOT / "data" / "creditcard.csv"))
        command.add_argument("--trees", type=int, default=80)
        command.add_argument("--output-dir", default="reports")
    commands.add_parser("dashboard", help="启动 Streamlit 看板")
    args = parser.parse_args()
    if args.command == "dashboard":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard.py")], cwd=ROOT, check=True)
        return
    report = run(
        None if args.command == "demo" else args.data,
        rows=getattr(args, "rows", 12000),
        trees=args.trees,
        output_dir=args.output_dir,
    )
    result = {
        "数据来源": report["数据来源"],
        "选定模型": report["选定模型"],
        "测试指标": report["测试指标"],
        "测试成本": report["测试成本"],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
