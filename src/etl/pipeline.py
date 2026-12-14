"""SwanGo Local Zero-Cloud Data Engineering Pipeline: Python EL -> Embedded dbt-duckdb build & test -> Publish-Gated SQLite WAL Sync."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.etl.b3_cotahist_ingest import (
    load_b3_indices_to_duckdb,
    load_cotahist_recent_months_to_duckdb,
    load_cotahist_to_duckdb,
)
from src.etl.bcb_macro_ingest import load_bcb_and_tesouro_to_duckdb
from src.etl.crypto_spot_ingest import load_crypto_universe_to_duckdb
from src.etl.cvm_open_data_ingest import load_cvm_open_data_to_duckdb
from src.etl.duckdb_loader import ensure_bronze_schema, open_duckdb_connection
from src.etl.sec_edgar_ingest import load_sec_edgar_to_duckdb
from src.etl.sqlite_hot_cache_sync import sync_gold_marts_to_sqlite

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("swango.etl.pipeline")

DEFAULT_DBT_DIR = Path(__file__).resolve().parents[2] / "dbt"


def parse_dbt_run_results(target_dir: Path) -> tuple[int, int]:
    """Read dbt `target/run_results.json` to count passing and failing test/model nodes."""
    results_file = target_dir / "run_results.json"
    if not results_file.exists():
        return (0, 0)
    data = json.loads(results_file.read_text(encoding="utf-8"))
    passed = 0
    failed = 0
    for item in data.get("results", []):
        status = str(item.get("status", "")).lower()
        if status in {"pass", "success"}:
            passed += 1
        elif status in {"fail", "error"}:
            failed += 1
    return (passed, failed)


def parse_dbt_sources_freshness(target_dir: Path) -> dict[str, str]:
    """Read dbt `target/sources.json` into a compact `{source_table: status}` map for Glass-Box UI."""
    sources_file = target_dir / "sources.json"
    if not sources_file.exists():
        return {}
    data = json.loads(sources_file.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for item in data.get("results", []):
        uid = str(item.get("unique_id", ""))
        table_name = uid.split(".")[-1] if uid else "unknown"
        out[table_name] = str(item.get("status", "unknown")).upper()
    return out


def _resolve_dbt_executable() -> str:
    candidate = Path(sys.executable).parent / "dbt"
    return str(candidate) if candidate.is_file() else "dbt"


def run_dbt_build_and_freshness(
    dbt_dir: Path = DEFAULT_DBT_DIR,
    target: str = "local",
    full_refresh: bool = False,
    duckdb_path: Path | str | None = None,
) -> dict[str, Any]:
    """Invoke local `dbt-duckdb` `dbt build` and `dbt source freshness`, returning telemetry."""
    resolved_duckdb = str(duckdb_path or get_settings().effective_duckdb_path)
    conn = open_duckdb_connection(resolved_duckdb)
    try:
        ensure_bronze_schema(conn)
    finally:
        conn.close()

    env = {
        **os.environ,
        "DBT_PROFILES_DIR": str(dbt_dir),
        "SWANGO_DUCKDB_PATH": resolved_duckdb,
    }
    dbt_bin = _resolve_dbt_executable()
    build_cmd = [dbt_bin, "build", "--project-dir", str(dbt_dir), "--profiles-dir", str(dbt_dir), "--target", target]
    if full_refresh:
        build_cmd.append("--full-refresh")
    logger.info("Executing local dbt-duckdb build: %s", " ".join(build_cmd))
    build_proc = subprocess.run(build_cmd, env=env, capture_output=True, text=True, check=False)
    if build_proc.returncode != 0:
        logger.error("dbt build failed:\n%s\n%s", build_proc.stdout, build_proc.stderr)

    target_dir = dbt_dir / "target"
    passed, failed = parse_dbt_run_results(target_dir)
    if build_proc.returncode != 0 and failed == 0:
        failed = 1

    fresh_cmd = [
        dbt_bin,
        "source",
        "freshness",
        "--project-dir",
        str(dbt_dir),
        "--profiles-dir",
        str(dbt_dir),
        "--target",
        target,
    ]
    subprocess.run(fresh_cmd, env=env, capture_output=True, text=True, check=False)
    freshness = parse_dbt_sources_freshness(target_dir)
    return {
        "returncode": build_proc.returncode,
        "tests_passed": passed,
        "tests_failed": failed,
        "freshness": freshness,
    }


ProgressCallback = Callable[[dict[str, Any]], Awaitable[None] | None]

VALID_ETL_SOURCES: tuple[str, ...] = (
    "cotahist",
    "b3_indices",
    "bcb_macro",
    "crypto",
    "cvm",
    "sec_edgar",
)


async def _emit_progress(cb: ProgressCallback | None, event: dict[str, Any]) -> None:
    if cb is None:
        return
    res = cb(event)
    if inspect.isawaitable(res):
        await res


async def run_extract_and_load(
    target_date: date,
    include_annual_filings: bool = False,
    duckdb_path: Path | str | None = None,
    *,
    sources: list[str] | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run all (or selected) $0.00/mo Bronze extractors into local embedded DuckDB (`swango_market`)."""
    resolved_path = duckdb_path or get_settings().effective_duckdb_path
    selected = {s.strip().lower() for s in sources} if sources else set(VALID_ETL_SOURCES)
    counts: dict[str, int] = {}
    errors: dict[str, str] = {}

    cotahist_coro = (
        load_cotahist_recent_months_to_duckdb(target_date, months=4, duckdb_path=resolved_path)
        if include_annual_filings
        else load_cotahist_to_duckdb(target_date, duckdb_path=resolved_path)
    )
    crypto_coro = (
        load_crypto_universe_to_duckdb(days=260, write_disposition="WRITE_TRUNCATE", duckdb_path=resolved_path)
        if include_annual_filings
        else load_crypto_universe_to_duckdb(days=30, write_disposition="WRITE_APPEND", duckdb_path=resolved_path)
    )

    tasks: list[tuple[str, str, Any]] = [
        ("cotahist", "cotahist_daily", cotahist_coro),
        ("b3_indices", "b3_index_daily", load_b3_indices_to_duckdb(duckdb_path=resolved_path)),
        ("bcb_macro", "macro_and_tesouro", load_bcb_and_tesouro_to_duckdb(duckdb_path=resolved_path)),
        ("crypto", "crypto_ohlcv", crypto_coro),
    ]
    if sources is not None or include_annual_filings or target_date.weekday() == 4:
        tasks.extend(
            [
                ("cvm", "cvm_open_data", load_cvm_open_data_to_duckdb(year=target_date.year, duckdb_path=resolved_path)),
                ("sec_edgar", "sec_edgar_facts", load_sec_edgar_to_duckdb(duckdb_path=resolved_path)),
            ]
        )

    for source_key, label, coro in tasks:
        if source_key not in selected:
            # Close unawaited coroutine cleanly so Python doesn't emit a RuntimeWarning
            if asyncio.iscoroutine(coro):
                coro.close()
            continue
        t0 = time.monotonic()
        await _emit_progress(on_progress, {"stage": "source_start", "source": source_key, "label": label})
        try:
            rows = await coro
            counts[label] = int(rows)
            elapsed_ms = round((time.monotonic() - t0) * 1000)
            await _emit_progress(
                on_progress,
                {"stage": "source_done", "source": source_key, "label": label, "rows": counts[label], "elapsed_ms": elapsed_ms},
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Bronze EL step '%s' encountered an error (continuing): %s", label, exc)
            counts[label] = 0
            errors[label] = str(exc)
            elapsed_ms = round((time.monotonic() - t0) * 1000)
            await _emit_progress(
                on_progress,
                {
                    "stage": "source_done",
                    "source": source_key,
                    "label": label,
                    "rows": 0,
                    "elapsed_ms": elapsed_ms,
                    "error": str(exc),
                },
            )

    if errors:
        counts["_errors"] = errors  # type: ignore[assignment]
    return counts


async def run_pipeline(
    *,
    target_date: date,
    skip_el: bool = False,
    skip_dbt: bool = False,
    skip_sync: bool = False,
    include_annual_filings: bool = False,
    full_refresh: bool = False,
    sources: list[str] | None = None,
    dbt_target: str = "local",
    duckdb_path: Path | str | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    resolved_path = duckdb_path or get_settings().effective_duckdb_path
    summary: dict[str, Any] = {"target_date": target_date.isoformat(), "el": {}, "dbt": {}, "sync": {}}

    if not skip_el:
        summary["el"] = await run_extract_and_load(
            target_date=target_date,
            include_annual_filings=include_annual_filings,
            duckdb_path=resolved_path,
            sources=sources,
            on_progress=on_progress,
        )

    dbt_res: dict[str, Any] = {"tests_passed": 0, "tests_failed": 0, "freshness": {}}
    if not skip_dbt:
        t0 = time.monotonic()
        await _emit_progress(on_progress, {"stage": "dbt_start", "target": dbt_target, "full_refresh": full_refresh or include_annual_filings})
        dbt_res = await asyncio.to_thread(
            run_dbt_build_and_freshness,
            target=dbt_target,
            full_refresh=full_refresh or include_annual_filings,
            duckdb_path=resolved_path,
        )
        summary["dbt"] = dbt_res
        await _emit_progress(
            on_progress,
            {
                "stage": "dbt_done",
                "tests_passed": dbt_res.get("tests_passed", 0),
                "tests_failed": dbt_res.get("tests_failed", 0),
                "elapsed_ms": round((time.monotonic() - t0) * 1000),
            },
        )

    if not skip_sync:
        t0 = time.monotonic()
        await _emit_progress(on_progress, {"stage": "sqlite_sync_start"})
        try:
            summary["sync"] = sync_gold_marts_to_sqlite(
                dbt_tests_passed=int(dbt_res.get("tests_passed", 0)),
                dbt_tests_failed=int(dbt_res.get("tests_failed", 0)),
                freshness_summary=dbt_res.get("freshness", {}),
                duckdb_path=resolved_path,
            )
            await _emit_progress(
                on_progress,
                {
                    "stage": "sqlite_sync_done",
                    **summary["sync"],
                    "elapsed_ms": round((time.monotonic() - t0) * 1000),
                },
            )
        except Exception as exc:  # noqa: BLE001
            summary["sync"] = {"error": str(exc), "skipped": True}
            await _emit_progress(
                on_progress,
                {
                    "stage": "sqlite_sync_done",
                    "skipped": True,
                    "error": str(exc),
                    "elapsed_ms": round((time.monotonic() - t0) * 1000),
                },
            )

    await _emit_progress(on_progress, {"stage": "complete", "summary": summary})
    logger.info("Local pipeline completed: %s", json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SwanGo Local Zero-Cloud EL + dbt-duckdb + SQLite WAL Pipeline")
    parser.add_argument("--date", help="Target B3 trading date YYYY-MM-DD (defaults to yesterday)")
    parser.add_argument("--skip-el", action="store_true")
    parser.add_argument("--skip-dbt", action="store_true")
    parser.add_argument("--skip-sync", action="store_true")
    parser.add_argument("--include-filings", action="store_true", help="Force CVM & SEC EDGAR full refresh")
    parser.add_argument("--dbt-target", default="local")
    args = parser.parse_args()

    target_dt = date.fromisoformat(args.date) if args.date else (date.today() - timedelta(days=1))
    asyncio.run(
        run_pipeline(
            target_date=target_dt,
            skip_el=args.skip_el,
            skip_dbt=args.skip_dbt,
            skip_sync=args.skip_sync,
            include_annual_filings=args.include_filings,
            dbt_target=args.dbt_target,
        )
    )


if __name__ == "__main__":
    main()
