"""使用 PostgreSQL 执行欺诈数据概况查询（全列 COPY 导入 + 原生整行去重）。"""

from __future__ import annotations

import io
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg2
from dotenv import dotenv_values
from psycopg2 import sql

ROOT = Path(__file__).resolve().parent
SQL_FILE = ROOT / "sql" / "fraud_eda.sql"
DEFAULT_ENV_FILE = ROOT / ".env"
ANALYSIS_COLUMNS = ["Time", "Amount", "Class"]
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


def load_database_url(environ: Mapping[str, str] | None = None) -> str:
    """读取 PostgreSQL 连接串：优先使用环境变量，其次回退项目根目录 .env。"""
    env = os.environ if environ is None else environ
    url = str(env.get("DATABASE_URL") or "").strip()
    if not url and environ is None and DEFAULT_ENV_FILE.is_file():
        url = str(dotenv_values(DEFAULT_ENV_FILE, interpolate=False).get("DATABASE_URL") or "").strip()
    if not url:
        raise RuntimeError(
            "未配置 PostgreSQL 数据库连接串 DATABASE_URL。"
            "请在环境变量或项目根目录 .env 中设置 DATABASE_URL"
            "（示例：postgresql://postgres:your_password@127.0.0.1:5432/fraud_risk_intermediate）。"
        )
    return url


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, float | np.floating):
        return math.isnan(float(value))
    return False


def _value_kind(value: Any) -> str:
    if isinstance(value, bool | np.bool_):
        return "bool"
    if isinstance(value, int | np.integer):
        return "int"
    if isinstance(value, float | np.floating):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, bytes):
        return "bytes"
    return "other"


def _quote_csv_text(text: str) -> str:
    return '"' + text.replace('"', '""') + '"'


def _encode_mixed_value(value: Any) -> str:
    kind = _value_kind(value)
    if kind == "bool":
        return _quote_csv_text("B:1" if value else "B:0")
    if kind == "int":
        return _quote_csv_text(f"I:{int(value)}")
    if kind == "float":
        num = float(value)
        return _quote_csv_text(f"R:{repr(0.0 if num == 0.0 else num)}")
    if kind == "bytes":
        return _quote_csv_text(f"Y:{value.hex()}")
    if kind == "str":
        return _quote_csv_text(f"S:{value}")
    return _quote_csv_text(f"O:{type(value).__qualname__}:{value}")


def _is_integral_value(value: Any) -> bool:
    if isinstance(value, bool | np.bool_ | int | np.integer):
        return _INT64_MIN <= int(value) <= _INT64_MAX
    if isinstance(value, float | np.floating):
        num = float(value)
        return math.isfinite(num) and num.is_integer() and _INT64_MIN <= int(num) <= _INT64_MAX
    return False


def _infer_column_spec(name: str, series: pd.Series) -> tuple[str, str]:
    """返回 (PostgreSQL 列类型, 序列化模式)。"""
    dtype = series.dtype
    if name in ("Time", "Amount"):
        return "DOUBLE PRECISION", "float"
    if name == "Class":
        if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_integer_dtype(dtype):
            return "BIGINT", "int"
        non_null = [v for v in series.tolist() if not _is_missing(v)]
        if all(_is_integral_value(v) for v in non_null):
            return "BIGINT", "int"
        return "DOUBLE PRECISION", "float"

    if pd.api.types.is_bool_dtype(dtype):
        return "BOOLEAN", "bool"
    if pd.api.types.is_integer_dtype(dtype):
        if str(dtype).lower() == "uint64":
            non_null_arr = series.dropna()
            if not non_null_arr.empty and int(non_null_arr.max()) > _INT64_MAX:
                return "NUMERIC", "int"
        return "BIGINT", "int"
    if pd.api.types.is_float_dtype(dtype):
        return "DOUBLE PRECISION", "float"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "TEXT", "datetime"
    if isinstance(dtype, pd.StringDtype):
        return "TEXT", "str"

    values = series.tolist()
    non_null = [v for v in values if not _is_missing(v)]
    if not non_null:
        return "TEXT", "str"
    kinds = {_value_kind(v) for v in non_null}
    if len(kinds) == 1:
        only = next(iter(kinds))
        if only == "str":
            return "TEXT", "str"
        if only == "bool":
            return "BOOLEAN", "bool"
        if only == "int":
            fits_bigint = all(_INT64_MIN <= int(v) <= _INT64_MAX for v in non_null)
            return ("BIGINT" if fits_bigint else "NUMERIC"), "int"
        if only == "float":
            return "DOUBLE PRECISION", "float"
        if only == "bytes":
            return "BYTEA", "bytes"
    return "TEXT", "mixed"


def _serialize_cell(value: Any, mode: str) -> str:
    if _is_missing(value):
        return ""
    if mode == "float":
        num = float(value)
        return repr(0.0 if num == 0.0 else num)
    if mode == "int":
        return str(int(value))
    if mode == "bool":
        return "t" if bool(value) else "f"
    if mode == "str":
        return _quote_csv_text(str(value))
    if mode == "bytes":
        return _quote_csv_text("\\x" + bytes(value).hex())
    if mode == "datetime":
        return _quote_csv_text(value.isoformat())
    return _encode_mixed_value(value)


def _build_copy_buffer(frame: pd.DataFrame, column_specs: list[tuple[str, str, str]]) -> io.StringIO:
    """将全部列序列化为 PostgreSQL COPY CSV 流（无引号空字段表示 NULL，文本始终加引号以区分空串）。"""
    fast_modes = {"float", "int", "bool"}
    if all(mode in fast_modes for _, _, mode in column_specs):
        export_cols: dict[str, Any] = {}
        for col, _, mode in column_specs:
            series = frame[col]
            if mode == "int" and (pd.api.types.is_float_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype)):
                export_cols[col] = series.astype("Int64")
            elif mode == "int" and series.dtype == object:
                export_cols[col] = pd.array(
                    [pd.NA if _is_missing(v) else int(v) for v in series.tolist()],
                    dtype="Int64",
                )
            elif mode == "bool" and series.dtype == object:
                export_cols[col] = pd.array(
                    [pd.NA if _is_missing(v) else bool(v) for v in series.tolist()],
                    dtype="boolean",
                )
            else:
                export_cols[col] = series
        buf = io.StringIO()
        pd.DataFrame(export_cols).to_csv(buf, index=False, header=False, na_rep="", lineterminator="\n")
        buf.seek(0)
        return buf

    columns_data = [frame[col].tolist() for col, _, _ in column_specs]
    modes = [mode for _, _, mode in column_specs]
    buf = io.StringIO()
    for row_idx in range(len(frame)):
        fields = [
            _serialize_cell(col_values[row_idx], mode)
            for col_values, mode in zip(columns_data, modes, strict=True)
        ]
        buf.write(",".join(fields))
        buf.write("\n")
    buf.seek(0)
    return buf


def _fetch_query(cursor, statement: str) -> tuple[list[str], list[tuple[Any, ...]]]:
    cursor.execute(statement)
    columns = [desc[0] for desc in cursor.description]
    return columns, cursor.fetchall()


def analyze_transactions(frame: pd.DataFrame, *, database_url: str | None = None):
    missing_columns = set(ANALYSIS_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"缺少字段：{', '.join(sorted(missing_columns))}")
    if frame.empty:
        raise ValueError("交易表不能为空")

    url = database_url if database_url is not None else load_database_url()
    column_specs = [(str(col), *_infer_column_spec(str(col), frame[col])) for col in frame.columns]
    copy_buffer = _build_copy_buffer(frame, column_specs)
    statements = [
        statement.strip()
        for statement in SQL_FILE.read_text(encoding="utf-8").split(";")
        if statement.strip()
    ]

    create_stmt = sql.SQL("CREATE TEMP TABLE transactions ({}) ON COMMIT DROP").format(
        sql.SQL(", ").join(
            sql.SQL("{} {}").format(sql.Identifier(col), sql.SQL(pg_type))
            for col, pg_type, _ in column_specs
        )
    )
    copy_stmt = sql.SQL("COPY transactions ({}) FROM STDIN WITH (FORMAT CSV, NULL '')").format(
        sql.SQL(", ").join(sql.Identifier(col) for col, _, _ in column_specs)
    )

    connection = psycopg2.connect(url)
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(create_stmt)
                cursor.copy_expert(copy_stmt.as_string(cursor), copy_buffer)
                results = [_fetch_query(cursor, statement) for statement in statements]
    finally:
        connection.close()

    (summary_cols, summary_rows), (hourly_cols, hourly_rows), (amount_cols, amount_rows) = results
    totals = dict(zip(summary_cols, summary_rows[0], strict=True))

    hourly_rename = {
        "relative_hour": "相对小时",
        "transaction_count": "交易笔数",
        "fraud_count": "欺诈笔数",
        "fraud_rate": "欺诈率",
        "mean_amount": "平均金额",
    }
    hourly = pd.DataFrame(
        [[None if _is_missing(value) else value for value in row] for row in hourly_rows],
        columns=[hourly_rename.get(col, col) for col in hourly_cols],
        dtype=object,
    )

    amount_rename = {
        "amount_band": "金额区间",
        "fraud_label": "欺诈标签",
        "transaction_count": "交易笔数",
        "mean_amount": "平均金额",
    }
    amount_summary = [
        {
            amount_rename.get(col, col): (None if _is_missing(value) else value)
            for col, value in zip(amount_cols, row, strict=True)
        }
        for row in amount_rows
    ]

    data = frame[ANALYSIS_COLUMNS]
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
        "交易总数": int(totals["transaction_count"]),
        "欺诈笔数": int(totals["fraud_count"]),
        "欺诈率": float(totals["fraud_count"] / totals["transaction_count"]),
        "缺失值总数": int(frame.isna().sum().sum()),
        "关键列缺失": {key: int(totals[f"missing_{key.lower()}"]) for key in ANALYSIS_COLUMNS},
        "重复行数": int(totals["duplicate_rows"]),
        "三列键重复行数": int(totals["key_duplicate_rows"]),
        "小时画像口径": {
            "末小时": int(totals["final_hour"]) if totals["final_hour"] is not None else None,
            "末小时覆盖秒数": float(totals["final_coverage"]) if totals["final_coverage"] is not None else None,
            "排除末小时": bool(totals["excluded_final_hour"]),
            "说明": "末小时从整点起覆盖不足 30 分钟时排除，不影响其他统计。",
        },
        "金额分箱": amount_summary,
        "金额分布": by_label,
        "执行后端": "PostgreSQL",
    }, hourly
