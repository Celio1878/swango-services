"""Local B3/Crypto/US market quotes (embedded dbt-duckdb Gold Hot Cache first), BCB macro benchmarks, screener, and local ETL trigger."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlmodel import Session

from src.core.db import get_engine
from src.db.models import EtlScheduleConfigRow
from src.etl.bcb_macro_ingest import fetch_bcb_macro_benchmarks
from src.etl.market_feed import (
    empty_macro_benchmarks,
    fetch_cached_macro_from_sqlite,
    fetch_live_b3_quote,
    fetch_pipeline_health_from_sqlite,
    list_cached_assets_from_sqlite,
    persist_quick_reload_to_sqlite,
)
from src.models.schemas import (
    AssetCompareRequest,
    AssetCompareResponse,
    B3AssetSnapshot,
    DataPipelineHealth,
    MacroBenchmarks,
)
from src.scheduler.worker import local_etl_scheduler
from src.services.market_compare import compare_assets
from src.services.warehouse import execute_readonly_sql, inspect_medallion_lineage

router = APIRouter(prefix="/v1/markets", tags=["markets"])


class EtlScheduleUpdate(BaseModel):
    enabled: bool = False
    hour: int = Field(default=22, ge=0, le=23)
    minute: int = Field(default=30, ge=0, le=59)
    timezone: str = "America/Sao_Paulo"


class QuickReloadRequest(BaseModel):
    tickers: list[str] = Field(default_factory=list, max_length=25)
    refresh_macro: bool = True


class EtlStreamRequest(BaseModel):
    sources: list[str] | None = None
    run_dbt: bool = True
    full_refresh: bool = False
    include_annual_filings: bool = False


class WarehouseSqlRequest(BaseModel):
    sql: str = Field(min_length=4, max_length=4000)
    max_rows: int = Field(default=500, ge=1, le=500)


@router.get("/pipeline-health", response_model=DataPipelineHealth)
async def get_pipeline_health() -> DataPipelineHealth:
    """Return Glass-Box local dbt-duckdb quality test & source freshness telemetry."""
    return fetch_pipeline_health_from_sqlite()


@router.get("/assets", response_model=list[B3AssetSnapshot])
async def list_assets(
    tickers: str | None = None,
    asset_class: str | None = None,
    q: str | None = None,
    limit: int = Query(default=60, ge=1, le=500),
) -> list[B3AssetSnapshot]:
    if not tickers:
        return list_cached_assets_from_sqlite(asset_class=asset_class, query=q, limit=limit)
    requested = [t.strip().upper().removesuffix(".SA") for t in tickers.split(",") if t.strip()][:12]
    assets: list[B3AssetSnapshot] = []
    for ticker in requested:
        snap = await fetch_live_b3_quote(ticker)
        if snap and (not asset_class or snap.asset_class == asset_class.strip().upper()):
            assets.append(snap)
    return assets


@router.get("/assets/{ticker}", response_model=B3AssetSnapshot)
async def get_asset(ticker: str) -> B3AssetSnapshot:
    asset = await fetch_live_b3_quote(ticker)
    if not asset:
        raise HTTPException(
            status_code=404,
            detail=f"Market quote unavailable for ticker '{ticker.upper()}'.",
        )
    return asset


@router.get("/macro", response_model=MacroBenchmarks)
async def get_macro(live: bool = True) -> MacroBenchmarks:
    if live:
        cached = fetch_cached_macro_from_sqlite()
        if cached and cached.selic_annual_pct > 0:
            return cached
        try:
            return await fetch_bcb_macro_benchmarks()
        except Exception:  # noqa: BLE001
            pass
    return empty_macro_benchmarks()


@router.post("/compare", response_model=AssetCompareResponse)
async def compare_b3_assets(req: AssetCompareRequest) -> AssetCompareResponse:
    catalog: dict[str, B3AssetSnapshot] = {a.ticker.upper(): a for a in req.assets}
    for ticker in req.tickers:
        clean = ticker.upper().removesuffix(".SA")
        if clean not in catalog:
            snap = await fetch_live_b3_quote(clean)
            if snap:
                catalog[clean] = snap

    tickers = req.tickers or list(catalog.keys())
    macro = req.macro
    if macro is None:
        macro = fetch_cached_macro_from_sqlite()
    if macro is None:
        try:
            macro = await fetch_bcb_macro_benchmarks()
        except Exception:  # noqa: BLE001
            macro = empty_macro_benchmarks()

    try:
        return compare_assets(tickers=tickers, catalog_override=catalog, macro_override=macro)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/etl/schedule")
async def get_etl_schedule() -> dict[str, Any]:
    return local_etl_scheduler.status_dict()


@router.put("/etl/schedule")
async def update_etl_schedule(body: EtlScheduleUpdate) -> dict[str, Any]:
    with Session(get_engine()) as session:
        row = session.get(EtlScheduleConfigRow, "default") or EtlScheduleConfigRow(id="default")
        row.enabled = body.enabled
        row.hour = body.hour
        row.minute = body.minute
        row.timezone = body.timezone
        session.merge(row)
        session.commit()
    local_etl_scheduler.sync_from_db()
    return local_etl_scheduler.status_dict()


@router.post("/reload/quick")
async def reload_markets_quick(req: QuickReloadRequest = Body(default_factory=QuickReloadRequest)) -> dict[str, Any]:
    """Quick manual reload (3-8s): force-refresh BCB macro + watched/cached ticker quotes into SQLite WAL."""
    t0 = time.monotonic()
    target_tickers = [t.strip().upper().removesuffix(".SA") for t in req.tickers if t.strip()]
    if not target_tickers:
        cached = list_cached_assets_from_sqlite(limit=12)
        target_tickers = [a.ticker for a in cached] or ["PETR4", "VALE3", "WEGE3", "ITUB4", "MXRF11", "BTC"]
    target_tickers = list(dict.fromkeys(target_tickers))[:18]

    macro_error: str | None = None
    macro: MacroBenchmarks | None = fetch_cached_macro_from_sqlite()
    if req.refresh_macro:
        try:
            macro = await fetch_bcb_macro_benchmarks()
        except Exception as exc:  # noqa: BLE001
            macro_error = str(exc)

    quote_results = await asyncio.gather(
        *(fetch_live_b3_quote(tk, force_refresh=True) for tk in target_tickers),
        return_exceptions=True,
    )
    assets: list[B3AssetSnapshot] = [r for r in quote_results if isinstance(r, B3AssetSnapshot)]
    persist_summary = persist_quick_reload_to_sqlite(assets=assets, macro=macro)
    health = fetch_pipeline_health_from_sqlite()

    return {
        "fetched": len(assets),
        "requested": len(target_tickers),
        "macro": (macro or empty_macro_benchmarks()).model_dump(),
        "assets": [a.model_dump() for a in assets],
        "pipeline_health": health.model_dump(),
        "sqlite_persisted": persist_summary,
        "macro_error": macro_error,
        "elapsed_ms": round((time.monotonic() - t0) * 1000),
    }


@router.post("/etl/run")
async def trigger_local_etl(
    include_annual_filings: bool = False,
    body: EtlStreamRequest | None = Body(default=None),
) -> dict[str, Any]:
    """Run local zero-cloud Python EL -> dbt-duckdb build/test -> SQLite WAL hot-cache sync on demand."""
    return await local_etl_scheduler.run_once(
        include_annual_filings=body.include_annual_filings if body else include_annual_filings,
        sources=body.sources if body else None,
        run_dbt=body.run_dbt if body else True,
        full_refresh=body.full_refresh if body else False,
    )


@router.post("/etl/stream")
async def stream_local_etl(req: EtlStreamRequest = Body(default_factory=EtlStreamRequest)) -> StreamingResponse:
    """SSE stream emitting real-time EL source, dbt-duckdb build/test, and SQLite sync progress."""
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def on_progress(event: dict[str, Any]) -> None:
        await queue.put(event)

    async def driver() -> None:
        try:
            await local_etl_scheduler.run_once(
                include_annual_filings=req.include_annual_filings,
                sources=req.sources,
                run_dbt=req.run_dbt,
                full_refresh=req.full_refresh,
                on_progress=on_progress,
            )
        except Exception as exc:  # noqa: BLE001
            await queue.put({"stage": "error", "error": str(exc)})
        finally:
            await queue.put(None)

    async def event_gen() -> AsyncGenerator[str, None]:
        task = asyncio.create_task(driver())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@router.get("/warehouse/lineage")
async def get_warehouse_lineage() -> dict[str, Any]:
    """Return embedded DuckDB Medallion schema, row counts, dbt test ledger, and starter queries."""
    return inspect_medallion_lineage()


@router.post("/warehouse/query")
async def query_warehouse_readonly(req: WarehouseSqlRequest) -> dict[str, Any]:
    """Execute a strictly validated read-only DuckDB SQL query (`SELECT`/`WITH`/`DESCRIBE` only)."""
    try:
        return execute_readonly_sql(req.sql, max_rows=req.max_rows)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"DuckDB SQL error: {exc}") from exc
