"""使用标准库 SQLite 执行本地欺诈数据概况查询。"""

import sqlite3
import struct
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SQL_FILE = ROOT / "sql" / "fraud_eda.sql"
ANALYSIS_COLUMNS = ["Time", "Amount", "Class"]


def analyze_transactions(frame):
    missing_columns = set(ANALYSIS_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"缺少字段：{', '.join(sorted(missing_columns))}")
    if frame.empty:
        raise ValueError("交易表不能为空")
    data = frame[ANALYSIS_COLUMNS]
    other_columns = [frame[column].to_numpy(copy=False) for column in frame.columns if column not in ANALYSIS_COLUMNS]
    pack = struct.Struct(f"{len(other_columns)}d").pack

    def feature_key(rowid):
        # 只在三列键有碰撞时调用，补上其余数值特征的精确二进制键。
        values = (column[rowid - 1] for column in other_columns)
        return pack(*(float("nan") if pd.isna(value) else value or 0.0 for value in values))

    connection = sqlite3.connect(":memory:")
    try:
        data.to_sql("transactions", connection, index=False, if_exists="replace")
        connection.create_function("feature_key", 1, feature_key, deterministic=True)
        results = [
            pd.read_sql_query(statement, connection)
            for statement in SQL_FILE.read_text(encoding="utf-8").split(";")
            if statement.strip()
        ]
    finally:
        connection.close()
    summary, hourly, amounts = results
    hourly = hourly.astype(object).where(hourly.notna(), None)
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
    amount_summary = amounts.astype(object).where(amounts.notna(), None).to_dict("records")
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
        "关键列缺失": {key: int(totals[f"missing_{key.lower()}"]) for key in ANALYSIS_COLUMNS},
        "重复行数": int(totals.duplicate_rows),
        "三列键重复行数": int(totals.key_duplicate_rows),
        "小时画像口径": {
            "末小时": int(totals.final_hour) if pd.notna(totals.final_hour) else None,
            "末小时覆盖秒数": float(totals.final_coverage) if pd.notna(totals.final_coverage) else None,
            "排除末小时": bool(totals.excluded_final_hour),
            "说明": "末小时从整点起覆盖不足 30 分钟时排除，不影响其他统计。",
        },
        "金额分箱": amount_summary,
        "金额分布": by_label,
        "执行后端": "SQLite",
    }, hourly
