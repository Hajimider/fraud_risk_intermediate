"""使用标准库 SQLite 执行本地欺诈数据概况查询。"""

import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SQL_FILE = ROOT / "sql" / "fraud_eda.sql"
ANALYSIS_COLUMNS = ["Time", "Amount", "Class", *[f"V{i}" for i in range(1, 29)]]


def analyze_transactions(frame):
    missing_columns = set(ANALYSIS_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"缺少字段：{', '.join(sorted(missing_columns))}")
    if frame.empty:
        raise ValueError("交易表不能为空")
    data = frame[ANALYSIS_COLUMNS].copy()
    missing_count = int(data.isna().sum().sum())
    duplicate_count = int(data.duplicated().sum())
    connection = sqlite3.connect(":memory:")
    try:
        data.to_sql("transactions", connection, index=False, if_exists="replace")
        pd.DataFrame(
            [
                {
                    "transaction_count": len(data),
                    "fraud_count": int(data.Class.sum()),
                    "missing_values": missing_count,
                    "duplicate_rows": duplicate_count,
                }
            ]
        ).to_sql("quality_summary", connection, index=False, if_exists="replace")
        results = [
            pd.read_sql_query(statement, connection)
            for statement in SQL_FILE.read_text(encoding="utf-8").split(";")
            if statement.strip()
        ]
    finally:
        connection.close()
    summary, hourly, amounts = results
    hourly = hourly.rename(
        columns={
            "relative_hour": "相对小时",
            "transaction_count": "交易笔数",
            "fraud_count": "欺诈笔数",
            "fraud_rate": "欺诈率",
            "mean_amount": "平均金额",
        }
    )
    amounts = amounts.rename(
        columns={
            "amount_band": "金额区间",
            "fraud_label": "欺诈标签",
            "transaction_count": "交易笔数",
            "mean_amount": "平均金额",
        }
    )
    totals = summary.iloc[0]
    amount_summary = amounts.to_dict("records")
    by_label = []
    for label, values in data.groupby("Class")["Amount"]:
        quantiles = values.quantile([0.25, 0.5, 0.75, 0.9])
        by_label.append(
            {
                "标签": "欺诈" if label else "正常",
                "笔数": len(values),
                "平均金额": None if values.dropna().empty else float(values.mean()),
                **{
                    name: None if pd.isna(quantiles[q]) else float(quantiles[q])
                    for name, q in (("金额中位数", 0.5), ("金额P25", 0.25), ("金额P75", 0.75), ("金额P90", 0.9))
                },
            }
        )
    return {
        "交易总数": int(totals.transaction_count),
        "欺诈笔数": int(totals.fraud_count),
        "欺诈率": float(totals.fraud_count / totals.transaction_count),
        "缺失值总数": int(totals.missing_values),
        "重复行数": int(totals.duplicate_rows),
        "金额分箱": amount_summary,
        "金额分布": by_label,
        "执行后端": "SQLite",
    }, hourly
