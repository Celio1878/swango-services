"""Cache-first (Local SQLite WAL dbt-duckdb Gold Hot Cache) + real live public market & BCB macro feeds (zero cloud, zero mocks)."""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import UTC, datetime
from typing import Any

import httpx
from sqlmodel import Session, select

from src.core.db import get_engine
from src.db.models import AssetCacheRow, MacroBenchmarkRow, PipelineHealthRow
from src.etl.b3_cotahist_ingest import KNOWN_B3_ETFS
from src.etl.crypto_spot_ingest import DEFAULT_CRYPTO_UNIVERSE, fetch_crypto_daily_ohlcv
from src.models.schemas import (
    AssetClass,
    AssetMultiples,
    AssetRiskMetrics,
    B3AssetSnapshot,
    DataPipelineHealth,
    DataProvenance,
    MacroBenchmarks,
    PeerCorrelation,
    PricePoint,
    QuarterlyFundamental,
    SectorPercentiles,
)

logger = logging.getLogger("swango.etl.market_feed")

_QUOTE_CACHE: dict[str, tuple[float, B3AssetSnapshot]] = {}
_CACHE_TTL_SECONDS = 300.0
KNOWN_CRYPTO_SYMBOLS = set(DEFAULT_CRYPTO_UNIVERSE)


def empty_macro_benchmarks() -> MacroBenchmarks:
    """Return a clean zeroed macro state when BCB live endpoints & local cache are unreachable."""
    return MacroBenchmarks(
        selic_annual_pct=0.0,
        cdi_annual_pct=0.0,
        ipca_12m_pct=0.0,
        ptax_usd_brl=0.0,
        tesouro_ipca_2035_real_pct=0.0,
        ibov_12m_change_pct=0.0,
        source="unavailable",
        updated_at="",
    )


def classify_ticker_asset_class(ticker: str) -> AssetClass:
    """Infer B3 / Crypto / US_STOCK asset class cleanly from canonical symbol conventions."""
    clean = ticker.strip().upper().removesuffix(".SA")
    if clean in KNOWN_CRYPTO_SYMBOLS or clean.endswith("-USD") or clean.endswith("USDT"):
        return "CRYPTO"
    if re.search(r"3[12345]$", clean) or clean.endswith("39"):
        return "BDR"
    if clean.endswith("11"):
        return "ETF" if clean in KNOWN_B3_ETFS else "FII"
    if re.match(r"^[A-Z]{4}[3456]$", clean):
        return "STOCK"
    if re.match(r"^[A-Z]{1,5}$", clean):
        return "US_STOCK"
    return "STOCK"


def compute_deterministic_asset_score(
    multiples: AssetMultiples,
    asset_class: AssetClass,
    price_change_12m_pct: float = 0.0,
) -> int:
    """Pure deterministic asset quality heuristic based strictly on reported metrics."""
    score = 62
    if multiples.dy_12m_pct >= 6:
        score += 10
    elif multiples.dy_12m_pct >= 3:
        score += 5

    if asset_class == "FII":
        if multiples.p_vp is not None:
            if multiples.p_vp <= 0.95:
                score += 12
            elif multiples.p_vp <= 1.05:
                score += 6
            else:
                score -= 6
        if multiples.vacancy_rate_pct is not None:
            if multiples.vacancy_rate_pct <= 5:
                score += 6
            elif multiples.vacancy_rate_pct > 12:
                score -= 10
    elif asset_class == "CRYPTO":
        if price_change_12m_pct > 25:
            score += 6
        elif price_change_12m_pct < -30:
            score -= 10
    else:
        if multiples.p_l is not None and multiples.p_l > 0:
            if multiples.p_l <= 10:
                score += 10
            elif multiples.p_l <= 18:
                score += 5
            elif multiples.p_l > 35:
                score -= 8
        if multiples.roe_pct is not None:
            if multiples.roe_pct >= 18:
                score += 10
            elif multiples.roe_pct >= 12:
                score += 4
            elif multiples.roe_pct < 6:
                score -= 8
        if multiples.net_debt_to_ebitda is not None:
            if multiples.net_debt_to_ebitda <= 0:
                score += 8
            elif multiples.net_debt_to_ebitda <= 1.5:
                score += 4
            elif multiples.net_debt_to_ebitda > 3:
                score -= 12

    if price_change_12m_pct > 10:
        score += 4
    elif price_change_12m_pct < -15:
        score -= 6

    return max(15, min(98, round(score)))


def _compute_live_risk_metrics(
    prices: list[float],
    *,
    periods_per_year: int,
    cdi_annual_pct: float = 10.5,
) -> AssetRiskMetrics | None:
    """Compute real annualized volatility, max drawdown, and Sharpe vs CDI from observed price closes."""
    valid = [float(p) for p in prices if p and p > 0]
    if len(valid) < 4:
        return None
    returns = [(valid[i] / valid[i - 1]) - 1.0 for i in range(1, len(valid))]
    if not returns:
        return None
    mean_r = sum(returns) / len(returns)
    var_r = sum((r - mean_r) ** 2 for r in returns) / len(returns)
    vol_pct = min(250.0, max(0.5, (var_r**0.5) * (periods_per_year**0.5) * 100.0))

    peak = valid[0]
    max_dd = 0.0
    for px in valid:
        if px > peak:
            peak = px
        dd = ((px - peak) / peak) * 100.0
        if dd < max_dd:
            max_dd = dd

    total_ret_pct = ((valid[-1] / valid[0]) - 1.0) * 100.0
    ann_ret_pct = total_ret_pct * (periods_per_year / max(len(returns), 1))
    sharpe = max(-5.0, min(5.0, (ann_ret_pct - cdi_annual_pct) / max(vol_pct, 1.0)))

    return AssetRiskMetrics(
        annualized_volatility_pct=round(vol_pct, 2),
        max_drawdown_pct=round(max_dd, 2),
        sharpe_vs_cdi=round(sharpe, 2),
        beta_vs_ibov=None,
        trading_days_obs=len(valid),
    )


def _loads_json(raw: Any, fallback: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return fallback
    return fallback


def _parse_cached_asset_row(row: AssetCacheRow) -> B3AssetSnapshot:
    multiples_raw = _loads_json(row.multiples_json, {})
    risk_raw = _loads_json(row.risk_metrics_json, {})
    pct_raw = _loads_json(row.sector_percentiles_json, {})
    corr_raw = _loads_json(row.correlations_json, [])
    prov_raw = _loads_json(row.provenance_json, {})

    multiples = (
        AssetMultiples(**{k: v for k, v in multiples_raw.items() if k in AssetMultiples.model_fields})
        if isinstance(multiples_raw, dict)
        else AssetMultiples()
    )
    risk_metrics = AssetRiskMetrics(**risk_raw) if isinstance(risk_raw, dict) and risk_raw else None
    sector_pct = SectorPercentiles(**pct_raw) if isinstance(pct_raw, dict) and pct_raw else None
    correlations = [
        PeerCorrelation(peer_ticker=str(c["peer_ticker"]), correlation=float(c["correlation"]))
        for c in corr_raw
        if isinstance(c, dict) and "peer_ticker" in c and "correlation" in c
    ]
    provenance = DataProvenance(
        data_source=str(prov_raw.get("data_source") or "dbt_gold_cache"),
        last_filing_version=str(prov_raw.get("last_filing_version") or row.last_cvm_filing_version or ""),
        price_as_of_date=prov_raw.get("price_as_of_date"),
        fundamentals_as_of_date=prov_raw.get("fundamentals_as_of_date"),
        transform_engine=str(prov_raw.get("transform_engine") or "dbt-duckdb"),
        sla_status="FRESH",
    )

    history = [
        PricePoint(date=str(p["date"]), price=float(p["price"]))
        for p in _loads_json(row.price_history_12m_json, [])
        if isinstance(p, dict) and "date" in p and "price" in p
    ]
    f4q = [
        QuarterlyFundamental(**{k: v for k, v in q.items() if k in QuarterlyFundamental.model_fields})
        for q in _loads_json(row.fundamentals_4q_json, [])
        if isinstance(q, dict) and "quarter" in q
    ]
    raw_source = str(prov_raw.get("data_source") or "dbt_gold_cache")
    if raw_source not in {
        "dbt_gold_cache",
        "b3_cotahist",
        "cvm_open_data",
        "crypto_public_feed",
        "sec_edgar",
        "market_feed",
        "user_uploaded",
    }:
        raw_source = "dbt_gold_cache"

    return B3AssetSnapshot(
        ticker=str(row.ticker).upper(),
        company_name=str(row.company_name or row.ticker),
        sector=str(row.sector or "Outros"),
        subsector=str(row.subsector or ""),
        asset_class=str(row.asset_class or "STOCK").upper(),  # type: ignore[arg-type]
        cvm_code=row.cvm_code,
        cnpj=row.cnpj,
        sec_cik=row.sec_cik,
        close_price_brl=float(row.close_price_brl or 0.0),
        price_change_1d_pct=float(row.price_change_1d_pct or 0.0),
        price_change_12m_pct=float(row.price_change_12m_pct or 0.0),
        price_history_12m=history,
        fundamentals_4q=f4q,
        multiples=multiples,
        risk_metrics=risk_metrics,
        sector_percentiles=sector_pct,
        correlations=correlations,
        provenance=provenance,
        deterministic_score=int(row.deterministic_score or 50),
        last_cvm_filing_version=str(row.last_cvm_filing_version or "dbt-duckdb"),
        data_source=raw_source,  # type: ignore[arg-type]
    )


def fetch_cached_asset_from_sqlite(ticker: str) -> B3AssetSnapshot | None:
    """Query local SQLite WAL `b3_asset_cache` (populated by local dbt-duckdb Gold publish gate)."""
    clean = ticker.strip().upper().removesuffix(".SA")
    if not clean:
        return None
    try:
        with Session(get_engine()) as session:
            row = session.get(AssetCacheRow, clean)
            if row and row.close_price_brl > 0:
                return _parse_cached_asset_row(row)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Local SQLite cache lookup skipped for %s: %s", clean, exc)
    return None


def list_cached_assets_from_sqlite(
    *,
    asset_class: str | None = None,
    query: str | None = None,
    limit: int = 100,
) -> list[B3AssetSnapshot]:
    """Browse/screen cached Gold market assets locally from SQLite WAL."""
    try:
        with Session(get_engine()) as session:
            stmt = select(AssetCacheRow)
            if asset_class:
                stmt = stmt.where(AssetCacheRow.asset_class == asset_class.strip().upper())
            rows = list(session.exec(stmt).all())
    except Exception:  # noqa: BLE001
        return []

    q = (query or "").strip().lower()
    if q:
        rows = [
            r
            for r in rows
            if q in r.ticker.lower() or q in r.company_name.lower() or q in r.sector.lower()
        ]
    rows.sort(key=lambda r: (r.deterministic_score, r.ticker), reverse=True)
    return [_parse_cached_asset_row(r) for r in rows[: max(1, min(limit, 500))]]


def fetch_pipeline_health_from_sqlite() -> DataPipelineHealth:
    """Read latest local dbt-duckdb quality & freshness telemetry from SQLite WAL."""
    try:
        with Session(get_engine()) as session:
            row = session.get(PipelineHealthRow, "swango_local_dbt")
            if row:
                freshness = _loads_json(row.freshness_json, {})
                return DataPipelineHealth(
                    pipeline_id=row.pipeline_id,
                    status=row.status if row.status in {"healthy", "degraded", "uninitialized"} else "healthy",  # type: ignore[arg-type]
                    tests_passed=int(row.tests_passed),
                    tests_failed=int(row.tests_failed),
                    freshness=freshness if isinstance(freshness, dict) else {},
                    updated_at=row.updated_at,
                )
    except Exception:  # noqa: BLE001
        pass
    return DataPipelineHealth(pipeline_id="swango_local_dbt")


def fetch_cached_macro_from_sqlite() -> MacroBenchmarks | None:
    """Read latest local dbt-duckdb Gold macro benchmarks from SQLite WAL."""
    try:
        with Session(get_engine()) as session:
            row = session.get(MacroBenchmarkRow, "BR_MACRO")
            if not row:
                return None
            ibov_series = _loads_json(row.ibov_12m_series_json, [])
            ibov_12m = 0.0
            if isinstance(ibov_series, list) and len(ibov_series) >= 2:
                p0 = float(ibov_series[0].get("price") or 0)
                p1 = float(ibov_series[-1].get("price") or 0)
                if p0 > 0:
                    ibov_12m = round(((p1 - p0) / p0) * 100.0, 2)
            return MacroBenchmarks(
                selic_annual_pct=float(row.selic_annual_pct or 0.0),
                cdi_annual_pct=float(row.cdi_annual_pct or 0.0),
                ipca_12m_pct=float(row.ipca_12m_pct or 0.0),
                ptax_usd_brl=float(row.ptax_usd_brl or 0.0),
                tesouro_ipca_2035_real_pct=float(row.tesouro_ipca_2035_real_pct or 0.0),
                ibov_12m_change_pct=ibov_12m,
                source="dbt_gold_cache",
                updated_at=row.updated_at,
            )
    except Exception:  # noqa: BLE001
        return None


async def fetch_live_b3_quote(ticker: str, timeout: float = 5.0, *, force_refresh: bool = False) -> B3AssetSnapshot | None:
    """Resolve asset from local SQLite WAL dbt-duckdb Gold Hot Cache first, falling back to free public live feeds."""
    clean = ticker.strip().upper().removesuffix(".SA")
    if not clean:
        return None

    if not force_refresh:
        cached = _QUOTE_CACHE.get(clean)
        if cached and cached[0] > time.monotonic():
            return cached[1]

        # 1. Preferred: Local SQLite WAL Gold cache (populated by local dbt-duckdb)
        db_cached = fetch_cached_asset_from_sqlite(clean)
        if db_cached is not None and db_cached.close_price_brl > 0:
            _QUOTE_CACHE[clean] = (time.monotonic() + _CACHE_TTL_SECONDS, db_cached)
            return db_cached
    else:
        _QUOTE_CACHE.pop(clean, None)

    # 2. Crypto public spot fallback (zero API keys, 90 real daily candles for walk-forward ML)
    asset_class = classify_ticker_asset_class(clean)
    if asset_class == "CRYPTO":
        recs = await fetch_crypto_daily_ohlcv(clean, days=365)
        if not recs:
            return None
        macro = fetch_cached_macro_from_sqlite()
        ptax = macro.ptax_usd_brl if (macro and macro.ptax_usd_brl > 0) else 5.5
        cdi_pct = macro.cdi_annual_pct if (macro and macro.cdi_annual_pct > 0) else 10.5
        latest_brl = round(recs[-1].close_usd * ptax, 2)
        prev_brl = round(recs[-2].close_usd * ptax, 2) if len(recs) >= 2 else latest_brl
        first_brl = round(recs[0].close_usd * ptax, 2)
        change_1d = round(((latest_brl - prev_brl) / prev_brl) * 100.0, 2) if prev_brl > 0 else 0.0
        change_12m = round(((latest_brl - first_brl) / first_brl) * 100.0, 1) if first_brl > 0 else 0.0
        recent_recs = recs[-90:]
        history = [
            PricePoint(date=r.trade_date.isoformat(), price=round(r.close_usd * ptax, 2))
            for r in recent_recs
        ]
        risk_metrics = _compute_live_risk_metrics(
            [p.price for p in history],
            periods_per_year=365,
            cdi_annual_pct=cdi_pct,
        )
        multiples = AssetMultiples(dy_12m_pct=0.0)
        today_iso = datetime.now(tz=UTC).strftime("%Y-%m-%d")
        snap = B3AssetSnapshot(
            ticker=clean,
            company_name=f"{clean} Spot (BRL)",
            sector="Criptoativos",
            subsector="CRYPTO",
            asset_class="CRYPTO",
            close_price_brl=latest_brl,
            price_change_1d_pct=change_1d,
            price_change_12m_pct=change_12m,
            price_history_12m=history,
            fundamentals_4q=[],
            multiples=multiples,
            risk_metrics=risk_metrics,
            provenance=DataProvenance(
                data_source="crypto_public_feed",
                last_filing_version=f"CRYPTO-SPOT-{today_iso}",
                price_as_of_date=today_iso,
                transform_engine="live_fallback",
                sla_status="LIVE_FALLBACK",
            ),
            deterministic_score=compute_deterministic_asset_score(multiples, "CRYPTO", change_12m),
            last_cvm_filing_version=f"CRYPTO-SPOT-{today_iso}",
            data_source="crypto_public_feed",
        )
        _QUOTE_CACHE[clean] = (time.monotonic() + _CACHE_TTL_SECONDS, snap)
        return snap

    # 3. Live B3 `.SA` or US weekly chart quote fallback (~52 real weekly closes for ML walk-forward)
    symbol = clean if asset_class == "US_STOCK" else f"{clean}.SA"
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=1y&interval=1wk"
    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            headers={"User-Agent": "SwanGoLocalClient/2.0"},
        ) as client:
            resp = await client.get(url)
            if resp.status_code != 200:
                return None
            payload = resp.json()
    except Exception:
        return None

    results = ((payload.get("chart") or {}).get("result")) or []
    if not results:
        return None

    result = results[0] or {}
    meta = result.get("meta") or {}
    timestamps = result.get("timestamp") or []
    quote_blocks = ((result.get("indicators") or {}).get("quote")) or []
    closes = (quote_blocks[0] or {}).get("close") or [] if quote_blocks else []

    by_day: dict[str, float] = {}
    for ts, close in zip(timestamps, closes, strict=False):
        if isinstance(close, int | float) and close > 0:
            label = datetime.fromtimestamp(float(ts), tz=UTC).strftime("%Y-%m-%d")
            by_day[label] = round(float(close), 2)
    history = [PricePoint(date=dt_str, price=px) for dt_str, px in sorted(by_day.items())]

    latest_close = meta.get("regularMarketPrice") or (history[-1].price if history else 0.0)
    if not latest_close or float(latest_close) <= 0:
        return None
    latest_close_f = float(latest_close)

    first_price = history[0].price if history else latest_close_f
    prev_close = float(meta.get("previousClose") or meta.get("chartPreviousClose") or latest_close_f)
    change_1d = round(((latest_close_f - prev_close) / prev_close) * 100, 2) if prev_close > 0 else 0.0
    change_12m = round(((latest_close_f - first_price) / first_price) * 100, 1) if first_price > 0 else 0.0

    today_iso = datetime.now(tz=UTC).strftime("%Y-%m-%d")
    if not history:
        history = [PricePoint(date=today_iso, price=round(latest_close_f, 2))]

    macro = fetch_cached_macro_from_sqlite()
    cdi_pct = macro.cdi_annual_pct if (macro and macro.cdi_annual_pct > 0) else 10.5
    risk_metrics = _compute_live_risk_metrics(
        [p.price for p in history],
        periods_per_year=52,
        cdi_annual_pct=cdi_pct,
    )

    multiples = AssetMultiples(dy_12m_pct=0.0)
    snap = B3AssetSnapshot(
        ticker=clean,
        company_name=str(meta.get("longName") or meta.get("shortName") or clean),
        sector="Internacional (US)" if asset_class == "US_STOCK" else "B3 Mercado à Vista",
        subsector=asset_class,
        asset_class=asset_class,
        close_price_brl=round(latest_close_f, 2),
        price_change_1d_pct=change_1d,
        price_change_12m_pct=change_12m,
        price_history_12m=history,
        fundamentals_4q=[],
        multiples=multiples,
        risk_metrics=risk_metrics,
        provenance=DataProvenance(
            data_source="market_feed",
            last_filing_version=f"B3-LIVE-{today_iso}",
            price_as_of_date=today_iso,
            transform_engine="live_fallback",
            sla_status="LIVE_FALLBACK",
        ),
        deterministic_score=compute_deterministic_asset_score(multiples, asset_class, change_12m),
        last_cvm_filing_version=f"B3-LIVE-{today_iso}",
        data_source="market_feed",
    )
    _QUOTE_CACHE[clean] = (time.monotonic() + _CACHE_TTL_SECONDS, snap)
    return snap


def persist_quick_reload_to_sqlite(
    *,
    assets: list[B3AssetSnapshot],
    macro: MacroBenchmarks | None = None,
) -> dict[str, Any]:
    """Update SQLite WAL cache with freshly fetched live quotes and macro rates while preserving rich Gold metadata."""
    now_iso = datetime.now(tz=UTC).isoformat()
    updated_assets = 0
    updated_macro = False
    with Session(get_engine()) as session:
        for snap in assets:
            existing = session.get(AssetCacheRow, snap.ticker.upper())
            if existing is not None:
                existing.close_price_brl = snap.close_price_brl
                existing.price_change_1d_pct = snap.price_change_1d_pct
                if abs(snap.price_change_12m_pct) > 0:
                    existing.price_change_12m_pct = snap.price_change_12m_pct
                if len(snap.price_history_12m) >= len(_loads_json(existing.price_history_12m_json, [])):
                    existing.price_history_12m_json = json.dumps(
                        [p.model_dump() for p in snap.price_history_12m], ensure_ascii=False
                    )
                if snap.risk_metrics is not None and not _loads_json(existing.risk_metrics_json, {}):
                    existing.risk_metrics_json = json.dumps(snap.risk_metrics.model_dump(), ensure_ascii=False)
                existing.updated_at = now_iso
                session.merge(existing)
            else:
                session.merge(
                    AssetCacheRow(
                        ticker=snap.ticker.upper(),
                        company_name=snap.company_name,
                        sector=snap.sector,
                        subsector=snap.subsector,
                        asset_class=snap.asset_class,
                        close_price_brl=snap.close_price_brl,
                        price_change_1d_pct=snap.price_change_1d_pct,
                        price_change_12m_pct=snap.price_change_12m_pct,
                        price_history_12m_json=json.dumps(
                            [p.model_dump() for p in snap.price_history_12m], ensure_ascii=False
                        ),
                        fundamentals_4q_json=json.dumps(
                            [f.model_dump(exclude_none=True) for f in snap.fundamentals_4q], ensure_ascii=False
                        ),
                        multiples_json=json.dumps(snap.multiples.model_dump(), ensure_ascii=False),
                        risk_metrics_json=json.dumps(
                            snap.risk_metrics.model_dump() if snap.risk_metrics else {}, ensure_ascii=False
                        ),
                        provenance_json=json.dumps(
                            snap.provenance.model_dump() if snap.provenance else {}, ensure_ascii=False
                        ),
                        deterministic_score=snap.deterministic_score,
                        last_cvm_filing_version=snap.last_cvm_filing_version,
                        updated_at=now_iso,
                    )
                )
            updated_assets += 1

        if macro and macro.selic_annual_pct > 0:
            existing_macro = session.get(MacroBenchmarkRow, "BR_MACRO")
            ibov_json = existing_macro.ibov_12m_series_json if existing_macro else "[]"
            session.merge(
                MacroBenchmarkRow(
                    id="BR_MACRO",
                    selic_annual_pct=macro.selic_annual_pct,
                    cdi_annual_pct=macro.cdi_annual_pct,
                    ipca_12m_pct=macro.ipca_12m_pct,
                    ptax_usd_brl=macro.ptax_usd_brl,
                    tesouro_ipca_2035_real_pct=macro.tesouro_ipca_2035_real_pct,
                    ibov_12m_series_json=ibov_json,
                    updated_at=now_iso,
                )
            )
            updated_macro = True
        session.commit()
    return {"updated_assets": updated_assets, "updated_macro": updated_macro, "updated_at": now_iso}
