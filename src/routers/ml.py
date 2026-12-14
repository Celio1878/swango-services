"""Local Machine Learning Workbench endpoints (Forecasting, K-Means+PCA Clustering, IsolationForest Anomalies, Feature Importance)."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.etl.market_feed import (
    fetch_live_b3_quote,
    list_cached_assets_from_sqlite,
    persist_quick_reload_to_sqlite,
)
from src.ml import (
    cluster_asset_regimes,
    compute_factor_importance,
    detect_cashflow_anomalies,
    detect_market_anomalies,
    run_time_series_forecast,
)
from src.models.schemas import B3AssetSnapshot, CashflowEntryIn

router = APIRouter(prefix="/v1/ml", tags=["ml"])

DEFAULT_ML_HYDRATION_UNIVERSE: tuple[str, ...] = ("PETR4", "VALE3", "ITUB4", "WEGE3", "BTC", "ETH")
FALLBACK_CRYPTO_UNIVERSE: tuple[str, ...] = ("BTC", "ETH", "SOL", "BNB", "XRP", "LINK")


async def _ensure_min_universe(initial: list[B3AssetSnapshot], *, min_assets: int = 4) -> tuple[list[B3AssetSnapshot], bool]:
    """Merge request + SQLite cache and auto-hydrate real live public quotes when unseeded."""
    universe = list(initial)
    seen = {a.ticker.upper() for a in universe}
    for cached in list_cached_assets_from_sqlite(limit=200):
        tk = cached.ticker.upper()
        if tk not in seen:
            universe.append(cached)
            seen.add(tk)

    if len(universe) >= min_assets:
        return universe, False

    candidates = [tk for tk in (*DEFAULT_ML_HYDRATION_UNIVERSE, *FALLBACK_CRYPTO_UNIVERSE) if tk not in seen]
    fetched_snaps = await asyncio.gather(*(fetch_live_b3_quote(tk, timeout=5.0, force_refresh=True) for tk in candidates))
    hydrated: list[B3AssetSnapshot] = []
    for snap in fetched_snaps:
        if snap is not None and snap.ticker.upper() not in seen:
            hydrated.append(snap)
            universe.append(snap)
            seen.add(snap.ticker.upper())
    if hydrated:
        persist_quick_reload_to_sqlite(assets=hydrated)
    return universe, bool(hydrated)


class PriceHistoryPointIn(BaseModel):
    date: str
    price: float = Field(gt=0)


class ForecastRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=24)
    horizon_days: int = Field(default=20, ge=5, le=60)
    price_history: list[PriceHistoryPointIn] = Field(default_factory=list)


class ClusterRequest(BaseModel):
    assets: list[B3AssetSnapshot] = Field(default_factory=list)
    k_override: int | None = Field(default=None, ge=2, le=6)


class AnomalyRequest(BaseModel):
    mode: Literal["market", "cashflow"] = "market"
    ticker: str = "PETR4"
    price_history: list[PriceHistoryPointIn] = Field(default_factory=list)
    entries: list[CashflowEntryIn] = Field(default_factory=list)
    contamination: float = Field(default=0.08, ge=0.03, le=0.25)
    privacy_veil: bool = False


class FeatureImportanceRequest(BaseModel):
    assets: list[B3AssetSnapshot] = Field(default_factory=list)


@router.post("/forecast")
async def ml_forecast(req: ForecastRequest) -> dict[str, Any]:
    """Chronological walk-forward return forecast & EWMA volatility fan cone."""
    client_series = [p.model_dump() for p in req.price_history] if len(req.price_history) >= 8 else None
    try:
        return run_time_series_forecast(
            req.ticker,
            horizon_days=req.horizon_days,
            price_history=client_series,
        )
    except ValueError as initial_exc:
        live_snap = await fetch_live_b3_quote(req.ticker, timeout=6.0, force_refresh=True)
        if live_snap and len(live_snap.price_history_12m) >= 8:
            persist_quick_reload_to_sqlite(assets=[live_snap])
            try:
                res = run_time_series_forecast(
                    req.ticker,
                    horizon_days=req.horizon_days,
                    price_history=[p.model_dump() for p in live_snap.price_history_12m],
                )
                res["auto_hydrated"] = True
                return res
            except ValueError as retry_exc:
                raise HTTPException(status_code=422, detail=str(retry_exc)) from retry_exc
        raise HTTPException(status_code=422, detail=str(initial_exc)) from initial_exc


@router.post("/clusters")
async def ml_clusters(req: ClusterRequest) -> dict[str, Any]:
    """Risk-return K-Means regime clustering + Silhouette sweep + 2D PCA projection."""
    universe, auto_hydrated = await _ensure_min_universe(req.assets, min_assets=4)
    try:
        res = cluster_asset_regimes(universe or None, k_override=req.k_override)
        if auto_hydrated:
            res["auto_hydrated"] = True
        return res
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/anomalies")
async def ml_anomalies(req: AnomalyRequest) -> dict[str, Any]:
    """Isolation Forest + Robust MAD Z-Score anomaly detection for markets or cashflow."""
    try:
        if req.mode == "cashflow":
            return detect_cashflow_anomalies(
                req.entries,
                privacy_veil=req.privacy_veil,
                contamination=req.contamination,
            )
        client_series = [p.model_dump() for p in req.price_history] if len(req.price_history) >= 6 else None
        try:
            return detect_market_anomalies(
                req.ticker,
                price_history=client_series,
                contamination=req.contamination,
            )
        except ValueError:
            live_snap = await fetch_live_b3_quote(req.ticker, timeout=6.0, force_refresh=True)
            if live_snap and len(live_snap.price_history_12m) >= 6:
                persist_quick_reload_to_sqlite(assets=[live_snap])
                res = detect_market_anomalies(
                    req.ticker,
                    price_history=[p.model_dump() for p in live_snap.price_history_12m],
                    contamination=req.contamination,
                )
                res["auto_hydrated"] = True
                return res
            raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/feature-importance")
async def ml_feature_importance(req: FeatureImportanceRequest) -> dict[str, Any]:
    """RandomForest + Permutation Importance cross-sectional factor attribution."""
    universe, auto_hydrated = await _ensure_min_universe(req.assets, min_assets=4)
    try:
        res = compute_factor_importance(universe or None)
        if auto_hydrated:
            res["auto_hydrated"] = True
        return res
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
