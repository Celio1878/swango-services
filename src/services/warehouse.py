"""Medallion Data Engineering Inspector & Safe Read-Only DuckDB SQL Workbench."""

from __future__ import annotations

import json
import math
import re
import time
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

from src.config import get_settings
from src.etl.duckdb_loader import BRONZE_SCHEMA

DEFAULT_DBT_DIR = Path(__file__).resolve().parents[2] / "dbt"

LAYER_SCHEMAS: tuple[tuple[str, str], ...] = (
    ("bronze", BRONZE_SCHEMA),
    ("silver", f"{BRONZE_SCHEMA}_silver"),
    ("gold", f"{BRONZE_SCHEMA}_gold"),
)

_FORBIDDEN_SQL_TOKENS_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|MERGE|DROP|CREATE|ALTER|TRUNCATE|REPLACE|ATTACH|DETACH|"
    r"COPY|EXPORT|IMPORT|INSTALL|LOAD|PRAGMA|CALL|SET|RESET|VACUUM|CHECKPOINT|BEGIN|COMMIT|ROLLBACK|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*[\s\S]*?\*/")
_ALLOWED_LEADING_RE = re.compile(r"^\s*(SELECT|WITH|DESCRIBE|SHOW|EXPLAIN)\b", re.IGNORECASE)

CURATED_STARTER_QUERIES: list[dict[str, str]] = [
    {
        "id": "gold_top_quality",
        "title_en": "Top B3 & Crypto Gold Hot Cache by Quality Score",
        "title_pt": "Top Ativos no Cache Gold por Qualidade Determinística",
        "sql": (
            f"SELECT ticker, company_name, asset_class, sector, "
            f"ROUND(close_price_brl, 2) AS close_price_brl, "
            f"ROUND(price_change_12m_pct, 1) AS return_12m_pct, "
            f"deterministic_score\n"
            f"FROM {BRONZE_SCHEMA}.mart_b3_hot_cache\n"
            f"ORDER BY deterministic_score DESC, return_12m_pct DESC\n"
            f"LIMIT 25"
        ),
    },
    {
        "id": "gold_sector_benchmarks",
        "title_en": "Gold Sector Benchmarks & Median Valuation",
        "title_pt": "Benchmarks Setoriais Gold & Mediana de Múltiplos",
        "sql": (
            f"SELECT *\n"
            f"FROM {BRONZE_SCHEMA}.mart_sector_benchmarks\n"
            f"ORDER BY 1\n"
            f"LIMIT 40"
        ),
    },
    {
        "id": "gold_risk_correlation",
        "title_en": "Gold Risk Analytics (Volatility, Beta, Sharpe & Max Drawdown)",
        "title_pt": "Analítica de Risco Gold (Volatilidade, Beta, Sharpe e Drawdown)",
        "sql": (
            f"SELECT *\n"
            f"FROM {BRONZE_SCHEMA}.mart_asset_risk_correlation\n"
            f"LIMIT 40"
        ),
    },
    {
        "id": "bronze_row_audit",
        "title_en": "Bronze Source Freshness & Record Counts",
        "title_pt": "Auditoria de Registros e Frescor nas Fontes Bronze",
        "sql": (
            f"SELECT table_schema, table_name, table_type\n"
            f"FROM information_schema.tables\n"
            f"WHERE table_schema LIKE '{BRONZE_SCHEMA}%'\n"
            f"ORDER BY table_schema, table_name"
        ),
    },
]


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return None if not math.isfinite(value) else round(value, 6)
    if isinstance(value, Decimal):
        f = float(value)
        return None if not math.isfinite(f) else round(f, 6)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return str(value)


def validate_readonly_sql(raw_sql: str) -> str:
    """Strictly validate that user/LLM SQL is a single read-only query."""
    cleaned = _BLOCK_COMMENT_RE.sub(" ", raw_sql or "")
    cleaned = _LINE_COMMENT_RE.sub(" ", cleaned).strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")
    if ";" in cleaned:
        raise ValueError("Only a single SQL statement is permitted.")
    if not _ALLOWED_LEADING_RE.match(cleaned):
        raise ValueError("Only read-only SELECT, WITH, DESCRIBE, SHOW, or EXPLAIN statements are allowed.")
    forbidden = _FORBIDDEN_SQL_TOKENS_RE.search(cleaned)
    if forbidden:
        raise ValueError(f"Disallowed SQL keyword detected: '{forbidden.group(0).upper()}'.")
    return cleaned


def execute_readonly_sql(
    raw_sql: str,
    duckdb_path: Path | str | None = None,
    *,
    max_rows: int = 500,
) -> dict[str, Any]:
    """Execute validated read-only SQL against embedded `swango.duckdb` with row cap."""
    safe_sql = validate_readonly_sql(raw_sql)
    resolved = Path(duckdb_path or get_settings().effective_duckdb_path)
    if not resolved.exists():
        raise FileNotFoundError("Embedded DuckDB warehouse is not initialized yet. Run Reload ETL / Rebuild first.")

    capped = max(1, min(max_rows, 500))
    leading = (_ALLOWED_LEADING_RE.match(safe_sql).group(1) or "").upper()  # type: ignore[union-attr]
    wrapped_sql = f"SELECT * FROM ({safe_sql}) AS _swango_q LIMIT {capped + 1}" if leading in {"SELECT", "WITH"} else safe_sql

    t0 = time.monotonic()
    conn = duckdb.connect(str(resolved), read_only=True)
    try:
        cursor = conn.execute(wrapped_sql)
        columns = [str(col[0]) for col in (cursor.description or [])]
        fetched = cursor.fetchmany(capped + 1)
    finally:
        conn.close()

    truncated = len(fetched) > capped
    rows_raw = fetched[:capped]
    rows = [{col: _json_safe(val) for col, val in zip(columns, rec, strict=False)} for rec in rows_raw]
    return {
        "sql_executed": safe_sql,
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
        "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
    }


def _read_json_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def inspect_medallion_lineage(
    duckdb_path: Path | str | None = None,
    dbt_dir: Path = DEFAULT_DBT_DIR,
) -> dict[str, Any]:
    """Inspect embedded DuckDB Bronze/Silver/Gold tables, schemas, row counts, and dbt test/freshness telemetry."""
    resolved = Path(duckdb_path or get_settings().effective_duckdb_path)
    target_dir = dbt_dir / "target"
    manifest = _read_json_file(target_dir / "manifest.json")
    run_results = _read_json_file(target_dir / "run_results.json")
    sources_json = _read_json_file(target_dir / "sources.json")

    freshness_map: dict[str, str] = {}
    for item in sources_json.get("results", []):
        uid = str(item.get("unique_id", ""))
        tbl = uid.split(".")[-1] if uid else ""
        if tbl:
            freshness_map[tbl] = str(item.get("status", "unknown")).upper()

    test_by_node: dict[str, dict[str, int]] = {}
    dbt_tests_passed = 0
    dbt_tests_failed = 0
    for item in run_results.get("results", []):
        uid = str(item.get("unique_id", ""))
        status = str(item.get("status", "")).lower()
        is_test = uid.startswith("test.")
        if status in {"pass", "success"}:
            if is_test:
                dbt_tests_passed += 1
            else:
                dbt_tests_passed += 1
        elif status in {"fail", "error"}:
            dbt_tests_failed += 1

        node_meta = (manifest.get("nodes") or {}).get(uid) or {}
        for dep in node_meta.get("depends_on", {}).get("nodes", []):
            stats = test_by_node.setdefault(dep, {"passed": 0, "failed": 0})
            if status in {"pass", "success"}:
                stats["passed"] += 1
            elif status in {"fail", "error"}:
                stats["failed"] += 1

    # Extract dbt model parents from manifest when compiled
    dbt_edges: dict[str, list[str]] = {}
    for _uid, node in (manifest.get("nodes") or {}).items():
        if not isinstance(node, dict) or node.get("resource_type") != "model":
            continue
        name = str(node.get("alias") or node.get("name") or "")
        deps = [str(d).split(".")[-1] for d in node.get("depends_on", {}).get("nodes", [])]
        if name:
            dbt_edges[name] = list(dict.fromkeys(deps))

    nodes: list[dict[str, Any]] = []
    if resolved.exists():
        conn = duckdb.connect(str(resolved), read_only=True)
        try:
            tbl_rows = conn.execute(
                f"""
                SELECT table_schema, table_name, table_type
                FROM information_schema.tables
                WHERE table_schema LIKE '{BRONZE_SCHEMA}%'
                ORDER BY table_schema, table_name
                """
            ).fetchall()
            col_rows = conn.execute(
                f"""
                SELECT table_schema, table_name, column_name, data_type
                FROM information_schema.columns
                WHERE table_schema LIKE '{BRONZE_SCHEMA}%'
                ORDER BY table_schema, table_name, ordinal_position
                """
            ).fetchall()

            cols_by_key: dict[tuple[str, str], list[dict[str, str]]] = {}
            for sch, tbl, col, dtype in col_rows:
                cols_by_key.setdefault((str(sch), str(tbl)), []).append({"name": str(col), "type": str(dtype)})

            for sch, tbl, ttype in tbl_rows:
                sch_s, tbl_s = str(sch), str(tbl)
                if sch_s.endswith("_gold"):
                    layer = "gold"
                elif sch_s.endswith("_silver"):
                    layer = "silver"
                elif tbl_s.startswith("mart_"):
                    layer = "gold"
                elif tbl_s.startswith("stg_"):
                    layer = "silver"
                else:
                    layer = "bronze"

                try:
                    cnt = int(conn.execute(f'SELECT COUNT(*) FROM "{sch_s}"."{tbl_s}"').fetchone()[0])  # type: ignore[index]
                except Exception:  # noqa: BLE001
                    cnt = 0

                manifest_uid = (
                    f"source.swango_market.{BRONZE_SCHEMA}.{tbl_s}"
                    if layer == "bronze"
                    else f"model.swango_market.{tbl_s}"
                )
                tests = test_by_node.get(manifest_uid, {"passed": 0, "failed": 0})
                nodes.append(
                    {
                        "layer": layer,
                        "schema": sch_s,
                        "name": tbl_s,
                        "fqn": f"{sch_s}.{tbl_s}",
                        "table_type": str(ttype),
                        "row_count": cnt,
                        "columns": cols_by_key.get((sch_s, tbl_s), []),
                        "depends_on": dbt_edges.get(tbl_s, []),
                        "freshness": freshness_map.get(tbl_s),
                        "tests_passed": tests["passed"],
                        "tests_failed": tests["failed"],
                    }
                )
        finally:
            conn.close()

    layer_order = {"bronze": 0, "silver": 1, "gold": 2}
    nodes.sort(key=lambda n: (layer_order.get(n["layer"], 9), n["name"]))

    return {
        "duckdb_exists": resolved.exists(),
        "duckdb_path": str(resolved),
        "dbt_compiled": bool(manifest),
        "tests_passed": dbt_tests_passed,
        "tests_failed": dbt_tests_failed,
        "freshness": freshness_map,
        "summary": {
            "bronze_count": sum(1 for n in nodes if n["layer"] == "bronze"),
            "silver_count": sum(1 for n in nodes if n["layer"] == "silver"),
            "gold_count": sum(1 for n in nodes if n["layer"] == "gold"),
            "total_rows": sum(int(n["row_count"]) for n in nodes),
        },
        "nodes": nodes,
        "starter_queries": CURATED_STARTER_QUERIES,
    }


def build_compact_schema_context(lineage: dict[str, Any]) -> str:
    """Format compact DuckDB table + column catalog for Ollama NL-to-SQL prompts."""
    lines: list[str] = []
    for node in lineage.get("nodes", [])[:24]:
        cols = ", ".join(f"{c['name']}:{c['type']}" for c in node.get("columns", [])[:14])
        lines.append(f"- {node['fqn']} ({node['layer']}, rows={node['row_count']}): {cols}")
    return "\n".join(lines) if lines else f"- {BRONZE_SCHEMA}.mart_b3_hot_cache (uninitialized)"
