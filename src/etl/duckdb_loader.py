"""Idempotent embedded DuckDB Bronze loader for SwanGo ($0.00/mo zero-cloud local warehouse)."""

from __future__ import annotations

import logging
import os
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb

from src.config import get_settings
from src.core.db import ensure_secure_data_dir

logger = logging.getLogger("swango.etl.duckdb_loader")

BRONZE_SCHEMA = "swango_market"

BRONZE_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "cotahist_daily": (
        "trade_date",
        "ticker",
        "asset_class",
        "bdi_code",
        "company_short_name",
        "spec",
        "open_price",
        "high_price",
        "low_price",
        "average_price",
        "close_price",
        "volume_shares",
        "volume_financial_brl",
        "ingested_at",
    ),
    "b3_index_daily": (
        "trade_date",
        "index_code",
        "close_points",
        "daily_return_pct",
        "source",
        "ingested_at",
    ),
    "cvm_fundamentals": (
        "reference_date",
        "cvm_code",
        "cnpj",
        "ticker",
        "statement_type",
        "filing_type",
        "account_code",
        "account_description",
        "amount_brl",
        "version",
        "source_zip_url",
        "ingested_at",
    ),
    "cvm_cad_cia": (
        "cvm_code",
        "cnpj",
        "company_name",
        "ticker_root",
        "ticker_primary",
        "sector",
        "subsector",
        "status",
        "ingested_at",
    ),
    "cvm_fii_monthly": (
        "reference_date",
        "cnpj",
        "ticker",
        "fund_name",
        "segment",
        "patrimony_brl",
        "shares_count",
        "nav_per_share_brl",
        "monthly_dividend_per_share_brl",
        "vacancy_rate_pct",
        "version",
        "ingested_at",
    ),
    "macro_series": (
        "ref_date",
        "series_code",
        "value",
        "source",
        "ingested_at",
    ),
    "tesouro_yields": (
        "ref_date",
        "bond_type",
        "maturity_date",
        "buy_rate_pct",
        "sell_rate_pct",
        "unit_price_brl",
        "source",
        "ingested_at",
    ),
    "crypto_ohlcv": (
        "trade_date",
        "symbol",
        "quote_asset",
        "open_usd",
        "high_usd",
        "low_usd",
        "close_usd",
        "volume_base",
        "volume_quote_usd",
        "source",
        "ingested_at",
    ),
    "sec_edgar_facts": (
        "filing_date",
        "period_end",
        "cik",
        "us_ticker",
        "bdr_ticker",
        "company_name",
        "form_type",
        "taxonomy",
        "concept",
        "unit",
        "value",
        "fiscal_year",
        "fiscal_period",
        "ingested_at",
    ),
}

BRONZE_PARTITION_DATE_COLUMN: dict[str, str] = {
    "cotahist_daily": "trade_date",
    "b3_index_daily": "trade_date",
    "cvm_fundamentals": "reference_date",
    "cvm_fii_monthly": "reference_date",
    "macro_series": "ref_date",
    "tesouro_yields": "ref_date",
    "crypto_ohlcv": "trade_date",
    "sec_edgar_facts": "filing_date",
}

BRONZE_DDL_STATEMENTS: tuple[str, ...] = (
    f"CREATE SCHEMA IF NOT EXISTS {BRONZE_SCHEMA}",
    f"""
    CREATE TABLE IF NOT EXISTS {BRONZE_SCHEMA}.cotahist_daily (
        trade_date DATE NOT NULL,
        ticker VARCHAR NOT NULL,
        asset_class VARCHAR NOT NULL,
        bdi_code VARCHAR,
        company_short_name VARCHAR,
        spec VARCHAR,
        open_price DOUBLE,
        high_price DOUBLE,
        low_price DOUBLE,
        average_price DOUBLE,
        close_price DOUBLE NOT NULL,
        volume_shares BIGINT,
        volume_financial_brl DOUBLE,
        ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {BRONZE_SCHEMA}.b3_index_daily (
        trade_date DATE NOT NULL,
        index_code VARCHAR NOT NULL,
        close_points DOUBLE NOT NULL,
        daily_return_pct DOUBLE,
        source VARCHAR,
        ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {BRONZE_SCHEMA}.cvm_fundamentals (
        reference_date DATE NOT NULL,
        cvm_code VARCHAR NOT NULL,
        cnpj VARCHAR,
        ticker VARCHAR,
        statement_type VARCHAR NOT NULL,
        filing_type VARCHAR NOT NULL,
        account_code VARCHAR NOT NULL,
        account_description VARCHAR NOT NULL,
        amount_brl DOUBLE NOT NULL,
        version BIGINT NOT NULL,
        source_zip_url VARCHAR,
        ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {BRONZE_SCHEMA}.cvm_cad_cia (
        cvm_code VARCHAR NOT NULL,
        cnpj VARCHAR,
        company_name VARCHAR NOT NULL,
        ticker_root VARCHAR,
        ticker_primary VARCHAR,
        sector VARCHAR,
        subsector VARCHAR,
        status VARCHAR,
        ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {BRONZE_SCHEMA}.cvm_fii_monthly (
        reference_date DATE NOT NULL,
        cnpj VARCHAR NOT NULL,
        ticker VARCHAR,
        fund_name VARCHAR,
        segment VARCHAR,
        patrimony_brl DOUBLE,
        shares_count DOUBLE,
        nav_per_share_brl DOUBLE,
        monthly_dividend_per_share_brl DOUBLE,
        vacancy_rate_pct DOUBLE,
        version BIGINT NOT NULL,
        ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {BRONZE_SCHEMA}.macro_series (
        ref_date DATE NOT NULL,
        series_code VARCHAR NOT NULL,
        value DOUBLE NOT NULL,
        source VARCHAR,
        ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {BRONZE_SCHEMA}.tesouro_yields (
        ref_date DATE NOT NULL,
        bond_type VARCHAR NOT NULL,
        maturity_date DATE NOT NULL,
        buy_rate_pct DOUBLE,
        sell_rate_pct DOUBLE,
        unit_price_brl DOUBLE,
        source VARCHAR,
        ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {BRONZE_SCHEMA}.crypto_ohlcv (
        trade_date DATE NOT NULL,
        symbol VARCHAR NOT NULL,
        quote_asset VARCHAR NOT NULL,
        open_usd DOUBLE,
        high_usd DOUBLE,
        low_usd DOUBLE,
        close_usd DOUBLE NOT NULL,
        volume_base DOUBLE,
        volume_quote_usd DOUBLE,
        source VARCHAR,
        ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {BRONZE_SCHEMA}.sec_edgar_facts (
        filing_date DATE NOT NULL,
        period_end DATE NOT NULL,
        cik VARCHAR NOT NULL,
        us_ticker VARCHAR NOT NULL,
        bdr_ticker VARCHAR,
        company_name VARCHAR,
        form_type VARCHAR NOT NULL,
        taxonomy VARCHAR NOT NULL,
        concept VARCHAR NOT NULL,
        unit VARCHAR NOT NULL,
        value DOUBLE NOT NULL,
        fiscal_year BIGINT,
        fiscal_period VARCHAR,
        ingested_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
    )
    """,
)


def open_duckdb_connection(duckdb_path: Path | str | None = None, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open local embedded DuckDB warehouse with owner-only POSIX directory permissions."""
    if duckdb_path is None:
        target = str(get_settings().effective_duckdb_path)
    else:
        target = str(duckdb_path)
    if target != ":memory:":
        p = Path(target)
        if p.stem == BRONZE_SCHEMA:
            raise ValueError(
                f"DuckDB filename stem must not equal schema '{BRONZE_SCHEMA}' (use 'swango.duckdb' instead)."
            )
        ensure_secure_data_dir(p.parent)
    conn = duckdb.connect(target, read_only=read_only)
    if not read_only and target != ":memory:" and os.name == "posix":
        p = Path(target)
        if p.is_file():
            try:
                os.chmod(p, 0o600)
            except OSError:
                pass
    return conn


def ensure_bronze_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Create `swango_market` schema and all 9 strongly-typed Bronze tables if absent."""
    for ddl in BRONZE_DDL_STATEMENTS:
        conn.execute(ddl)


def load_rows_to_duckdb(
    table_name: str,
    rows: list[dict[str, Any]],
    *,
    partition_date: date | None = None,
    write_disposition: str = "WRITE_TRUNCATE",
    duckdb_path: Path | str | None = None,
    conn: duckdb.DuckDBPyConnection | None = None,
) -> int:
    """Load strongly-typed JSON rows into local DuckDB Bronze tables (zero schema drift, zero cloud cost)."""
    if table_name not in BRONZE_TABLE_COLUMNS:
        raise ValueError(f"Unknown SwanGo Bronze table: '{table_name}'")
    if not rows:
        logger.info("Skipping DuckDB load for %s: 0 rows.", table_name)
        return 0

    owns_conn = conn is None
    active_conn = conn or open_duckdb_connection(duckdb_path)
    try:
        ensure_bronze_schema(active_conn)
        columns = BRONZE_TABLE_COLUMNS[table_name]
        full_table = f"{BRONZE_SCHEMA}.{table_name}"
        now_iso = datetime.now(tz=UTC).isoformat()

        if write_disposition == "WRITE_TRUNCATE":
            if partition_date is not None and table_name in BRONZE_PARTITION_DATE_COLUMN:
                dt_col = BRONZE_PARTITION_DATE_COLUMN[table_name]
                active_conn.execute(
                    f"DELETE FROM {full_table} WHERE {dt_col} = CAST(? AS DATE)",
                    [partition_date.isoformat()],
                )
            else:
                active_conn.execute(f"DELETE FROM {full_table}")

        placeholders = ", ".join("?" for _ in columns)
        col_list = ", ".join(columns)
        insert_sql = f"INSERT INTO {full_table} ({col_list}) VALUES ({placeholders})"

        values: list[tuple[Any, ...]] = []
        for row in rows:
            item = {**row, "ingested_at": row.get("ingested_at") or now_iso}
            values.append(tuple(item.get(col) for col in columns))

        active_conn.executemany(insert_sql, values)
        logger.info("Loaded %d rows into DuckDB %s (%s).", len(values), full_table, write_disposition)
        return len(values)
    finally:
        if owns_conn:
            active_conn.close()


def check_duckdb_ready(duckdb_path: Path | str | None = None) -> tuple[bool, str, int]:
    """Verify embedded DuckDB accessibility strictly read-only without write-locking or creating files."""
    resolved = Path(duckdb_path) if duckdb_path is not None else get_settings().effective_duckdb_path
    if str(resolved) != ":memory:" and not resolved.exists():
        return True, "duckdb:uninitialized:0_tables", 0
    try:
        conn = open_duckdb_connection(resolved, read_only=True)
        try:
            count = conn.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = ?",
                [BRONZE_SCHEMA],
            ).fetchone()
            n_tables = int(count[0]) if count else 0
            return True, f"duckdb:ok:{n_tables}_tables", n_tables
        finally:
            conn.close()
    except duckdb.IOException as exc:
        if "lock" in str(exc).lower():
            return True, "duckdb:busy_etl", 0
        return False, str(exc), 0
    except Exception as exc:  # noqa: BLE001
        return False, str(exc), 0
