"""Deterministic Pre-Trade Quantitative Risk, Portfolio Correlation, Beta, Sharpe & Concentration Engine."""

from __future__ import annotations

import math

from src.models.schemas import (
    B3AssetSnapshot,
    CorrelationAlert,
    PreTradeRiskRequest,
    PreTradeRiskResponse,
)

DEFAULT_VOL_BY_CLASS: dict[str, float] = {
    "STOCK": 28.0,
    "FII": 14.0,
    "ETF": 20.0,
    "BDR": 26.0,
    "US_STOCK": 24.0,
    "CRYPTO": 68.0,
}

DEFAULT_BETA_BY_CLASS: dict[str, float] = {
    "STOCK": 1.0,
    "FII": 0.45,
    "ETF": 0.95,
    "BDR": 0.65,
    "US_STOCK": 0.60,
    "CRYPTO": 1.35,
}


def _extract_monthly_returns(asset: B3AssetSnapshot) -> dict[str, float]:
    pts = asset.price_history_12m
    out: dict[str, float] = {}
    for idx in range(1, len(pts)):
        prev = pts[idx - 1].price
        curr = pts[idx].price
        if prev > 0 and curr > 0:
            out[pts[idx].date] = (curr - prev) / prev
    return out


def _pearson_corr(r_a: dict[str, float], r_b: dict[str, float]) -> float | None:
    common = sorted(set(r_a.keys()) & set(r_b.keys()))
    if len(common) < 4:
        return None
    xs = [r_a[k] for k in common]
    ys = [r_b[k] for k in common]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 0 or dy <= 0:
        return None
    return round(max(-1.0, min(1.0, num / (dx * dy))), 3)


def _asset_vol_and_beta(asset: B3AssetSnapshot | None, asset_class: str) -> tuple[float, float, float]:
    if asset and asset.risk_metrics and asset.risk_metrics.annualized_volatility_pct > 0:
        vol = asset.risk_metrics.annualized_volatility_pct
        beta = asset.risk_metrics.beta_vs_ibov if asset.risk_metrics.beta_vs_ibov is not None else DEFAULT_BETA_BY_CLASS.get(asset_class, 1.0)
        ret = asset.price_change_12m_pct
        return (vol, beta, ret)
    if asset and len(asset.price_history_12m) >= 3:
        rets = list(_extract_monthly_returns(asset).values())
        if len(rets) >= 2:
            mean_r = sum(rets) / len(rets)
            var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
            vol = round(math.sqrt(var) * math.sqrt(12) * 100.0, 2)
            return (max(5.0, vol), DEFAULT_BETA_BY_CLASS.get(asset_class, 1.0), asset.price_change_12m_pct)
    return (
        DEFAULT_VOL_BY_CLASS.get(asset_class, 25.0),
        DEFAULT_BETA_BY_CLASS.get(asset_class, 1.0),
        asset.price_change_12m_pct if asset else 10.0,
    )


def _lookup_correlation(
    t1: str,
    t2: str,
    catalog_map: dict[str, B3AssetSnapshot],
    returns_map: dict[str, dict[str, float]],
) -> float:
    if t1 == t2:
        return 1.0
    a1 = catalog_map.get(t1)
    a2 = catalog_map.get(t2)
    # 1. Prefer precomputed dbt Gold daily correlation
    if a1:
        for peer in a1.correlations:
            if peer.peer_ticker.upper() == t2:
                return round(max(-1.0, min(1.0, peer.correlation)), 3)
    if a2:
        for peer in a2.correlations:
            if peer.peer_ticker.upper() == t1:
                return round(max(-1.0, min(1.0, peer.correlation)), 3)
    # 2. Compute Pearson correlation from aligned 12m history
    c = _pearson_corr(returns_map.get(t1, {}), returns_map.get(t2, {}))
    if c is not None:
        return c
    # 3. Structural class/sector baseline when history is sparse
    if a1 and a2:
        if a1.sector == a2.sector and a1.asset_class == a2.asset_class:
            return 0.65
        if a1.asset_class == a2.asset_class:
            return 0.45
    return 0.25


def _portfolio_stats(
    weights: dict[str, float],
    vols: dict[str, float],
    betas: dict[str, float],
    exp_returns: dict[str, float],
    corr_matrix: dict[str, dict[str, float]],
    cdi_annual_pct: float,
) -> tuple[float, float, float]:
    tickers = [t for t, w in weights.items() if w > 0]
    if not tickers:
        return (0.0, 0.0, 0.0)
    var = 0.0
    beta = 0.0
    ret = 0.0
    for t1 in tickers:
        w1 = weights[t1]
        v1 = vols[t1] / 100.0
        beta += w1 * betas[t1]
        ret += w1 * exp_returns[t1]
        for t2 in tickers:
            w2 = weights[t2]
            v2 = vols[t2] / 100.0
            corr = corr_matrix.get(t1, {}).get(t2, 0.35 if t1 != t2 else 1.0)
            var += w1 * w2 * v1 * v2 * corr
    vol_pct = round(math.sqrt(max(0.0, var)) * 100.0, 2)
    sharpe = round((ret - cdi_annual_pct) / vol_pct, 2) if vol_pct > 0 else 0.0
    return (vol_pct, round(beta, 2), sharpe)


def _compute_sector_hhi(sector_values: dict[str, float]) -> float:
    total = sum(v for v in sector_values.values() if v > 0)
    if total <= 0:
        return 0.0
    # Herfindahl-Hirschman Index normalized 0-10000
    return round(sum(((v / total) * 100.0) ** 2 for v in sector_values.values() if v > 0), 1)


def evaluate_pre_trade_risk(req: PreTradeRiskRequest) -> PreTradeRiskResponse:
    """Compute pre- vs post-trade volatility, Beta vs IBOV, Sharpe vs CDI, sector HHI, and pairwise correlation matrix."""
    prop = req.proposed_asset
    prop_ticker = prop.ticker.strip().upper()

    catalog_map: dict[str, B3AssetSnapshot] = {a.ticker.strip().upper(): a for a in req.catalog}
    catalog_map[prop_ticker] = prop

    pre_values: dict[str, float] = {}
    pre_sectors: dict[str, float] = {}
    class_by_ticker: dict[str, str] = {prop_ticker: prop.asset_class}

    for h in req.holdings:
        t = h.ticker.strip().upper()
        val = max(0.0, h.quantity * h.current_price_brl)
        if val <= 0:
            continue
        pre_values[t] = pre_values.get(t, 0.0) + val
        sec = (catalog_map[t].sector if t in catalog_map else h.sector) or "Outros"
        pre_sectors[sec] = pre_sectors.get(sec, 0.0) + val
        class_by_ticker[t] = h.asset_class

    post_values = dict(pre_values)
    post_values[prop_ticker] = post_values.get(prop_ticker, 0.0) + req.proposed_amount_brl

    post_sectors = dict(pre_sectors)
    prop_sector = prop.sector or "Outros"
    post_sectors[prop_sector] = post_sectors.get(prop_sector, 0.0) + req.proposed_amount_brl

    all_tickers = sorted(set(post_values.keys()))
    returns_map = {t: _extract_monthly_returns(catalog_map[t]) for t in all_tickers if t in catalog_map}

    corr_matrix: dict[str, dict[str, float]] = {}
    for t1 in all_tickers:
        corr_matrix[t1] = {}
        for t2 in all_tickers:
            corr_matrix[t1][t2] = _lookup_correlation(t1, t2, catalog_map, returns_map)

    vols: dict[str, float] = {}
    betas: dict[str, float] = {}
    exp_returns: dict[str, float] = {}
    for t in all_tickers:
        v, b, r = _asset_vol_and_beta(catalog_map.get(t), class_by_ticker.get(t, "STOCK"))
        vols[t] = v
        betas[t] = b
        exp_returns[t] = r

    pre_total = sum(pre_values.values())
    post_total = sum(post_values.values())
    pre_weights = {t: (pre_values.get(t, 0.0) / pre_total if pre_total > 0 else 0.0) for t in all_tickers}
    post_weights = {t: (post_values.get(t, 0.0) / post_total if post_total > 0 else 0.0) for t in all_tickers}

    pre_vol, pre_beta, pre_sharpe = _portfolio_stats(pre_weights, vols, betas, exp_returns, corr_matrix, req.cdi_annual_pct)
    post_vol, post_beta, post_sharpe = _portfolio_stats(post_weights, vols, betas, exp_returns, corr_matrix, req.cdi_annual_pct)

    pre_hhi = _compute_sector_hhi(pre_sectors)
    post_hhi = _compute_sector_hhi(post_sectors)
    post_sector_weight_pct = round((post_sectors.get(prop_sector, 0.0) / post_total) * 100.0, 1) if post_total > 0 else 100.0
    post_ticker_weight_pct = round((post_values.get(prop_ticker, 0.0) / post_total) * 100.0, 1) if post_total > 0 else 100.0

    alerts: list[CorrelationAlert] = []
    for existing_t, w in sorted(pre_weights.items(), key=lambda kv: kv[1], reverse=True):
        if existing_t == prop_ticker or w <= 0:
            continue
        c = corr_matrix[prop_ticker][existing_t]
        if c >= 0.75:
            sev = "HIGH"
        elif c >= 0.55:
            sev = "MODERATE"
        else:
            sev = "LOW"
        if sev in {"HIGH", "MODERATE"}:
            alerts.append(
                CorrelationAlert(
                    existing_ticker=existing_t,
                    correlation=c,
                    existing_weight_pct=round(w * 100.0, 1),
                    severity=sev,  # type: ignore[arg-type]
                )
            )

    high_alerts = [a for a in alerts if a.severity == "HIGH"]
    if (
        high_alerts
        or post_ticker_weight_pct > 25.0
        or (pre_total > 0 and post_sector_weight_pct > 45.0 and post_hhi >= pre_hhi)
        or (pre_total > 0 and post_vol > pre_vol + 2.0)
    ):
        verdict = "CONCENTRATES"
        top_corr_txt = (
            f" Alta correlação com {high_alerts[0].existing_ticker} ({high_alerts[0].correlation:.2f})."
            if high_alerts
            else ""
        )
        summary = (
            f"{prop_ticker} aumenta risco/concentração: peso pós-trade {post_ticker_weight_pct:.1f}% "
            f"(setor {prop_sector}: {post_sector_weight_pct:.1f}%).{top_corr_txt}"
        )
    elif pre_total > 0 and (post_vol < pre_vol - 0.4 or post_hhi < pre_hhi - 120):
        verdict = "DIVERSIFIES"
        summary = (
            f"{prop_ticker} diversifica a carteira: volatilidade {pre_vol:.1f}% -> {post_vol:.1f}% "
            f"e concentração setorial HHI {pre_hhi:.0f} -> {post_hhi:.0f}."
        )
    else:
        verdict = "NEUTRAL"
        summary = (
            f"Impacto de risco equilibrado para {prop_ticker}: volatilidade pós-trade {post_vol:.1f}% "
            f"e Beta vs IBOV {post_beta:.2f}."
        )

    return PreTradeRiskResponse(
        ticker=prop_ticker,
        pre_volatility_pct=pre_vol,
        post_volatility_pct=post_vol,
        pre_beta_vs_ibov=pre_beta,
        post_beta_vs_ibov=post_beta,
        pre_sharpe_vs_cdi=pre_sharpe,
        post_sharpe_vs_cdi=post_sharpe,
        pre_sector_hhi=pre_hhi,
        post_sector_hhi=post_hhi,
        post_sector_weight_pct=post_sector_weight_pct,
        post_ticker_weight_pct=post_ticker_weight_pct,
        correlation_alerts=alerts[:6],
        correlation_matrix=corr_matrix,
        risk_verdict=verdict,  # type: ignore[arg-type]
        summary=summary,
    )
