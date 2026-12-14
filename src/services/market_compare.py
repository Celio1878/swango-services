"""Deterministic B3 multi-asset normalization, risk metrics, and radar scoring."""

from __future__ import annotations

import math

from src.etl.market_feed import empty_macro_benchmarks
from src.models.schemas import (
    AssetCompareResponse,
    B3AssetSnapshot,
    MacroBenchmarks,
    NormalizedAssetSeries,
    PricePoint,
)


def compute_radar_scores(asset: B3AssetSnapshot, selic_pct: float) -> dict[str, int]:
    """Compute 5 normalized 0-100 scores across Valuation, Quality, Income, Solvency, and Momentum."""
    m = asset.multiples

    # Valuation (lower P/L or P/VP yields higher value score)
    if asset.asset_class == "FII":
        p_vp = m.p_vp or 1.0
        valuation = int(max(10, min(100, round(100 - max(0.0, (p_vp - 0.85)) * 120))))
    else:
        p_l = m.p_l or 15.0
        valuation = int(max(15, min(100, round(100 - max(0.0, (p_l - 4.0)) * 2.1))))

    # Profitability / Quality
    if asset.asset_class == "FII":
        vacancy = m.vacancy_rate_pct if m.vacancy_rate_pct is not None else 5.0
        profitability = int(max(20, min(100, round(96 - vacancy * 3.5))))
    elif asset.asset_class == "ETF":
        profitability = 75
    else:
        roe = m.roe_pct or 12.0
        profitability = int(max(15, min(100, round((roe / max(selic_pct, 1.0)) * 42))))

    # Income / Dividend Yield
    dy = m.dy_12m_pct or 0.0
    income = int(max(5, min(100, round(dy * 7.5))))

    # Balance Sheet / Solvency
    if asset.asset_class in {"FII", "ETF"}:
        solvency = 85
    elif m.net_debt_to_ebitda is None:
        solvency = 82  # Banks (no EV/EBITDA debt metric)
    else:
        lev = m.net_debt_to_ebitda
        solvency = int(max(10, min(100, round(95 - max(0.0, lev) * 18))))

    # Growth / Price Trend
    growth_val = m.yoy_revenue_growth_pct if m.yoy_revenue_growth_pct is not None else asset.price_change_12m_pct
    growth = int(max(15, min(100, round(55 + growth_val * 1.4))))

    return {
        "valuation": valuation,
        "profitability": profitability,
        "income": income,
        "solvency": solvency,
        "growth": growth,
    }


def normalize_price_series(asset: B3AssetSnapshot, selic_pct: float) -> NormalizedAssetSeries:
    pts = asset.price_history_12m or [PricePoint(date="Now", price=asset.close_price_brl)]
    base = pts[0].price if pts[0].price > 0 else 1.0
    normalized = [PricePoint(date=p.date, price=round((p.price / base) * 100.0, 2)) for p in pts]

    # Monthly returns for annualized volatility & max drawdown
    returns: list[float] = []
    peak = pts[0].price
    max_dd = 0.0
    for idx in range(len(pts)):
        p = pts[idx].price
        if p > peak:
            peak = p
        if peak > 0:
            dd = (p - peak) / peak
            if dd < max_dd:
                max_dd = dd
        if idx > 0 and pts[idx - 1].price > 0:
            returns.append((p - pts[idx - 1].price) / pts[idx - 1].price)

    if len(returns) > 1:
        mean_r = sum(returns) / len(returns)
        var = sum((r - mean_r) ** 2 for r in returns) / (len(returns) - 1)
        vol_annual = math.sqrt(var) * math.sqrt(12) * 100.0
    else:
        vol_annual = 0.0

    total_ret = round(((pts[-1].price - base) / base) * 100.0, 2)
    return NormalizedAssetSeries(
        ticker=asset.ticker,
        asset_class=asset.asset_class,
        normalized_100=normalized,
        total_return_12m_pct=total_ret,
        annualized_volatility_pct=round(vol_annual, 2),
        max_drawdown_pct=round(abs(max_dd) * 100.0, 2),
        radar_scores=compute_radar_scores(asset, selic_pct),
    )


def compare_assets(
    tickers: list[str],
    catalog_override: dict[str, B3AssetSnapshot] | None = None,
    macro_override: MacroBenchmarks | None = None,
) -> AssetCompareResponse:
    """Compare up to 6 B3 assets deterministically with normalized series and factor winners."""
    macro = macro_override or empty_macro_benchmarks()
    assets: list[B3AssetSnapshot] = []
    for raw_t in tickers:
        t = raw_t.strip().upper().removesuffix(".SA")
        found = catalog_override.get(t) if catalog_override else None
        if found is None:
            raise KeyError(f"Ticker '{t}' not found in live B3 feed or provided asset snapshots.")
        assets.append(found)

    if not assets and catalog_override:
        assets = list(catalog_override.values())[:6]

    if not assets:
        raise ValueError("At least one asset snapshot is required for comparison.")

    selic_ref = macro.selic_annual_pct if macro.selic_annual_pct > 0 else 12.0
    series = [normalize_price_series(a, selic_ref) for a in assets]
    best_quality = max(assets, key=lambda a: a.deterministic_score).ticker
    best_income = max(assets, key=lambda a: a.multiples.dy_12m_pct).ticker

    def _val_rank(a: B3AssetSnapshot) -> float:
        if a.asset_class == "FII":
            return a.multiples.p_vp or 99.0
        return a.multiples.p_l or 99.0

    best_valuation = min(assets, key=_val_rank).ticker

    return AssetCompareResponse(
        assets=assets,
        series=series,
        macro=macro,
        best_quality_ticker=best_quality,
        best_income_ticker=best_income,
        best_valuation_ticker=best_valuation,
    )
