import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HIVE_DIR = ROOT / "sql" / "hive"
SCRIPTS_DIR = ROOT / "scripts"
BATCH_SCRIPT = SCRIPTS_DIR / "run_batch_scoring.sh"
CRONTAB_EXAMPLE = SCRIPTS_DIR / "crontab.example"


def _extract_run_py_score_flags():
    """从 run.py 的 AST 中提取 `score` 子命令真实注册的 argparse 长参数名。"""
    source = (ROOT / "run.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    flags = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "score"
        ):
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                    flags.add(arg.value)
    return flags


def _strip_sql_comments(text):
    lines = []
    for line in text.splitlines():
        if line.lstrip().startswith("--"):
            continue
        lines.append(line.split("--", 1)[0])
    return "\n".join(lines)


def test_hive_migration_package_exists_and_uses_partitions():
    expected_hql = [
        "00_ddl_ods_dwd_ads.hql",
        "01_train_profile_and_eda.hql",
        "02_scoring_decision_and_psi.hql",
    ]
    for name in [*expected_hql, "README.md"]:
        path = HIVE_DIR / name
        assert path.is_file(), f"缺少 Hive 迁移包文件: {path}"
        raw = path.read_bytes()
        assert b"\r" not in raw, f"{name} 必须使用 LF 换行符"
        assert raw.decode("utf-8").strip(), f"{name} 不能为空"

    ddl_text = _strip_sql_comments((HIVE_DIR / expected_hql[0]).read_text(encoding="utf-8"))
    assert re.search(r"PARTITIONED\s+BY\s*\(\s*dt\s+STRING", ddl_text, re.IGNORECASE)
    assert re.search(r"STORED\s+AS\s+ORC", ddl_text, re.IGNORECASE)

    eda_text = _strip_sql_comments((HIVE_DIR / expected_hql[1]).read_text(encoding="utf-8"))
    assert re.search(r"\bdt\s*=", eda_text, re.IGNORECASE)
    assert "train_end_sec" in eda_text

    scoring_text = _strip_sql_comments((HIVE_DIR / expected_hql[2]).read_text(encoding="utf-8"))
    assert re.search(r"PARTITION\s+BY\s+dt\b", scoring_text, re.IGNORECASE)
    assert re.search(r"ROW_NUMBER\s*\(\s*\)\s+OVER\s*\(", scoring_text, re.IGNORECASE)


def test_hive_sql_has_no_sqlite_specific_syntax():
    sqlite_patterns = {
        "feature_key UDF": r"feature_key\s*\(",
        "SQLite rowid": r"\browid\b",
        "AS INTEGER": r"\bAS\s+INTEGER\b",
        "SQLite PRAGMA": r"\bPRAGMA\b",
        "AUTOINCREMENT": r"\bAUTOINCREMENT\b",
        "sqlite_ system table": r"\bsqlite_",
        "boolean addition": r"SUM\s*\(\s*\([^)]*IS\s+NULL\)\s*\+",
        "implicit cross join": r"\bFROM\s+transactions\s*,\s*final\b",
    }
    for hql_path in sorted(HIVE_DIR.glob("*.hql")):
        cleaned = _strip_sql_comments(hql_path.read_text(encoding="utf-8"))
        for label, pattern in sqlite_patterns.items():
            assert not re.search(pattern, cleaned, re.IGNORECASE), (
                f"{hql_path.name} 残留 SQLite 专属语法: {label}"
            )


def test_postgres_eda_sql_uses_pure_standard_sql_without_sqlite_hacks():
    eda_sql = _strip_sql_comments((ROOT / "sql" / "fraud_eda.sql").read_text(encoding="utf-8"))
    for label, pattern in {
        "feature_key UDF": r"feature_key\s*\(",
        "SQLite rowid": r"\browid\b",
        "SQLite PRAGMA": r"\bPRAGMA\b",
        "sqlite_ system table": r"\bsqlite_",
        "boolean addition": r"SUM\s*\(\s*\([^)]*IS\s+NULL\)\s*\+",
        "implicit cross join": r"\bFROM\s+transactions\s*,\s*final\b",
    }.items():
        assert not re.search(pattern, eda_sql, re.IGNORECASE), f"fraud_eda.sql 残留 SQLite 语法: {label}"
    assert re.search(r"\bGROUP\s+BY\s+t\b", eda_sql, re.IGNORECASE)
    assert re.search(r"COUNT\s*\(\s*\*\s*\)\s+FILTER\s*\(", eda_sql, re.IGNORECASE)
    assert re.search(r"\bTRUNC\s*\(", eda_sql, re.IGNORECASE)


def test_batch_scoring_script_format_and_flags():
    assert BATCH_SCRIPT.is_file()
    raw = BATCH_SCRIPT.read_bytes()
    assert b"\r" not in raw, "run_batch_scoring.sh 必须使用 LF 换行符"
    text = raw.decode("utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text

    for opt in ("--input", "--output", "--artifact-dir", "--capacity", "--psi-warn", "--psi-alert", "--log-dir", "--dry-run"):
        assert f"{opt})" in text, f"脚本缺少参数分支: {opt}"

    assert CRONTAB_EXAMPLE.is_file()
    cron_raw = CRONTAB_EXAMPLE.read_bytes()
    assert b"\r" not in cron_raw, "crontab.example 必须使用 LF 换行符"
    assert "run_batch_scoring.sh" in cron_raw.decode("utf-8")


def test_batch_script_cli_invocation_matches_run_py_argparse():
    real_flags = _extract_run_py_score_flags()
    assert real_flags == {"--input", "--bundle", "--output"}

    # scoring.py 为被调用模块，不应被当作带 argparse 的独立 CLI 误调
    scoring_src = (ROOT / "scoring.py").read_text(encoding="utf-8")
    assert "argparse" not in scoring_src

    script_text = BATCH_SCRIPT.read_text(encoding="utf-8")
    # 校验脚本实际执行 `run.py score` 行中传入的所有长参数均属于 real_flags
    match = re.search(
        r'"\$PYTHON_CMD"\s+"\$\{PROJECT_ROOT\}/run\.py"\s+score\b(.*?)(?:>>|;\s*then|\n\n)',
        script_text,
        re.DOTALL,
    )
    assert match is not None, "run_batch_scoring.sh 必须调用真实的 run.py score CLI"
    used_flags = set(re.findall(r"--[a-z][a-z0-9-]*", match.group(1)))
    assert used_flags, "未在 run.py score 调用中解析到参数"
    assert used_flags <= real_flags, f"脚本调用参数与 run.py score 不一致: {used_flags - real_flags}"
    assert "--input" in used_flags and "--bundle" in used_flags and "--output" in used_flags
