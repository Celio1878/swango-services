"""Publish-gated DuckDB Gold -> SQLite WAL Hot Cache sync (`b3_asset_cache`, `macro_benchmarks`, `data_pipeline_health`)."""

from __future__ import annotations

import json
import logging
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
from sqlalchemy import Engine
from sqlmodel import Session

from src.core.db import get_engine
from src.db.models import AssetCacheRow, MacroBenchmarkRow, PipelineHealthRow
from src.etl.duckdb_loader import BRONZE_SCHEMA, open_duckdb_connection

logger = logging.getLogger("swango.etl.sqlite_hot_cache_sync")


def _safe_float(raw: Any, fallback: float = 0.0, low: float | None = None, high: float | None = None) -> float:
    try:
        val = float(raw) if raw is not None else fallback
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(val):
        return fallback
    if low is not None:
        val = max(low, val)
    if high is not None:
        val = min(high, val)
    return round(val, 4)


def _safe_json_str(raw: Any, fallback: Any) -> str:
    if isinstance(raw, (dict, list)):
        return json.dumps(raw, ensure_ascii=False)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return json.dumps(parsed, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
    return json.dumps(fallback, ensure_ascii=False)


def build_sqlite_asset_cache_row(row: dict[str, Any]) -> AssetCacheRow:
    """Convert a DuckDB `mart_b3_hot_cache` record into SQLite WAL `AssetCacheRow`."""
    return AssetCacheRow(
        ticker=str(row["ticker"]).strip().upper(),
        company_name=str(row.get("company_name") or row["ticker"]),
        sector=str(row.get("sector") or "Outros"),
        subsector=str(row.get("subsector") or ""),
        asset_class=str(row.get("asset_class") or "STOCK").upper(),
        cvm_code=str(row["cvm_code"]) if row.get("cvm_code") is not None else None,
        cnpj=str(row["cnpj"]) if row.get("cnpj") is not None else None,
        sec_cik=str(row["sec_cik"]) if row.get("sec_cik") is not None else None,
        close_price_brl=_safe_float(row.get("close_price_brl"), 0.0, 0.0, 9_999_999_999.0),
        price_change_1d_pct=_safe_float(row.get("price_change_1d_pct"), 0.0, -999.99, 9999.99),
        price_change_12m_pct=_safe_float(row.get("price_change_12m_pct"), 0.0, -999.99, 9999.99),
        price_history_12m_json=_safe_json_str(row.get("price_history_12m_json"), []),
        fundamentals_4q_json=_safe_json_str(row.get("fundamentals_4q_json"), []),
        multiples_json=_safe_json_str(row.get("multiples_json"), {}),
        risk_metrics_json=_safe_json_str(row.get("risk_metrics_json"), {}),
        sector_percentiles_json=_safe_json_str(row.get("sector_percentiles_json"), {}),
        correlations_json=_safe_json_str(row.get("correlations_json"), []),
        provenance_json=_safe_json_str(row.get("provenance_json"), {}),
        deterministic_score=max(0, min(100, int(row.get("deterministic_score") or 50))),
        last_cvm_filing_version=str(row.get("last_cvm_filing_version") or "dbt-duckdb"),
        updated_at=datetime.now(tz=UTC).isoformat(),
    )


def _fetch_dicts(conn: duckdb.DuckDBPyConnection, query: str) -> list[dict[str, Any]]:
    cursor = conn.execute(query)
    cols = [d[0] for d in (cursor.description or [])]
    return [dict(zip(cols, rec, strict=False)) for rec in cursor.fetchall()]


def sync_gold_marts_to_sqlite(
    *,
    dbt_tests_passed: int,
    dbt_tests_failed: int,
    freshness_summary: dict[str, str] | None = None,
    duckdb_path: Path | str | None = None,
    duck_conn: duckdb.DuckDBPyConnection | None = None,
    sqlite_engine: Engine | None = None,
) -> dict[str, Any]:
    """Sync DuckDB Gold marts into SQLite WAL Hot Cache ONLY when dbt quality gate has 0 failures."""
    if dbt_tests_failed > 0:
        raise RuntimeError(
            f"Publish gate blocked: {dbt_tests_failed} dbt quality tests failed. Local SQLite hot cache was NOT overwritten."
        )

    owns_conn = duck_conn is None
    conn = duck_conn or open_duckdb_connection(duckdb_path, read_only=True)
    engine = sqlite_engine or get_engine()

    try:
        asset_dicts = _fetch_dicts(
            conn,
            f"SELECT * FROM {BRONZE_SCHEMA}.mart_b3_hot_cache WHERE close_price_brl > 0",
        )
        asset_rows = [build_sqlite_asset_cache_row(r) for r in asset_dicts]

        macro_dicts: list[dict[str, Any]] = []
        try:
            macro_dicts = _fetch_dicts(conn, f"SELECT * FROM {BRONZE_SCHEMA}.mart_macro_benchmarks LIMIT 1")
        except Exception as exc:  # noqa: BLE001
            logger.debug("mart_macro_benchmarks unavailable: %s", exc)

        now_iso = datetime.now(tz=UTC).isoformat()
        synced_macro = False

        with Session(engine) as session:
            for item in asset_rows:
                session.merge(item)

            if macro_dicts:
                m = macro_dicts[0]
                session.merge(
                    MacroBenchmarkRow(
                        id="BR_MACRO",
                        selic_annual_pct=_safe_float(m.get("selic_annual_pct"), 0.0),
                        cdi_annual_pct=_safe_float(m.get("cdi_annual_pct"), 0.0),
                        ipca_12m_pct=_safe_float(m.get("ipca_12m_pct"), 0.0),
                        ptax_usd_brl=_safe_float(m.get("ptax_usd_brl"), 0.0),
                        tesouro_ipca_2035_real_pct=_safe_float(m.get("tesouro_ipca_2035_real_pct"), 0.0),
                        ibov_12m_series_json=_safe_json_str(m.get("ibov_12m_series_json"), []),
                        updated_at=now_iso,
                    )
                )
                synced_macro = True

            session.merge(
                PipelineHealthRow(
                    pipeline_id="swango_local_dbt",
                    status="healthy",
                    tests_passed=dbt_tests_passed,
                    tests_failed=dbt_tests_failed,
                    freshness_json=json.dumps(freshness_summary or {}, ensure_ascii=False),
                    assets_synced=len(asset_rows),
                    updated_at=now_iso,
                )
            )
            session.commit()

        logger.info("Synced %d assets + macro=%s from DuckDB Gold to local SQLite WAL.", len(asset_rows), synced_macro)
        return {"synced_assets": len(asset_rows), "synced_macro": synced_macro, "skipped": False}
    finally:
        if owns_conn:
            conn.close()
