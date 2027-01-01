"""Pure-function tax-aware portfolio rebalancing planner with Brazilian DARF guardrails."""

from __future__ import annotations

import math
from typing import Literal

from src.models.rebalance_schemas import (
    RebalanceClassAction,
    RebalanceHoldingInput,
    RebalanceHoldingSuggestion,
    RebalanceRequest,
    RebalanceResponse,
)

ASSET_CLASSES: tuple[str, ...] = ("STOCK", "FII", "ETF", "BDR", "CRYPTO", "US_STOCK")
DEFAULT_TARGETS: dict[str, float] = {
    "STOCK": 40.0, "FII": 30.0, "ETF": 15.0, "BDR": 15.0, "CRYPTO": 0.0, "US_STOCK": 0.0,
}
STOCK_DARF_EXEMPTION_BRL = 20_000.0


def _normalize_targets(raw: dict[str, float]) -> dict[str, float]:
    pos = {cls: max(0.0, float(raw.get(cls, 0.0))) for cls in ASSET_CLASSES}
    total = sum(pos.values())
    return dict(DEFAULT_TARGETS) if total <= 0.0 else {cls: (pos[cls] / total) * 100.0 for cls in ASSET_CLASSES}


def _holding_suggestions(
    holdings: list[RebalanceHoldingInput], class_deltas: dict[str, float]
) -> list[RebalanceHoldingSuggestion]:
    out: list[RebalanceHoldingSuggestion] = []
    for cls in ASSET_CLASSES:
        delta = class_deltas[cls]
        members = [h for h in holdings if h.asset_class == cls and h.current_price_brl > 0.0]
        if abs(delta) < 1.0 or not members:
            continue
        act: Literal["BUY", "TRIM"] = "BUY" if delta > 0 else "TRIM"
        class_val = sum(h.quantity * h.current_price_brl for h in members)
        for h in members:
            weight = (h.quantity * h.current_price_brl / class_val) if class_val > 0 else (1.0 / len(members))
            alloc = round(abs(delta) * weight, 2)
            if alloc < 1.0:
                continue
            raw_qty = alloc / h.current_price_brl
            qty = round(raw_qty, 4) if cls in {"CRYPTO", "US_STOCK"} else float(math.floor(raw_qty))
            out.append(RebalanceHoldingSuggestion(
                ticker=h.ticker.upper(), asset_class=cls, action=act, amount_brl=alloc, suggested_qty=qty,
            ))
    return out


def compute_portfolio_rebalance(req: RebalanceRequest) -> RebalanceResponse:
    """Compute tax-aware Buy/Trim/Hold plan respecting Brazil's R$ 20k stock DARF rule."""
    targets = _normalize_targets(req.target_allocation_pct)
    vals = {cls: 0.0 for cls in ASSET_CLASSES}
    for h in req.holdings:
        vals[h.asset_class] = vals.get(h.asset_class, 0.0) + max(0.0, h.quantity * h.current_price_brl)

    total_cur = round(sum(vals.values()), 2)
    contrib = max(0.0, req.new_contribution_brl)
    total_after = round(total_cur + contrib, 2)
    deltas: dict[str, float] = {cls: 0.0 for cls in ASSET_CLASSES}

    if req.mode == "contribution_only":
        gaps = {cls: max(0.0, (targets[cls] / 100.0) * total_after - vals[cls]) for cls in ASSET_CLASSES}
        gap_sum = sum(gaps.values())
        deltas = {cls: round(contrib * (gaps[cls] / gap_sum), 2) for cls in ASSET_CLASSES} if (gap_sum > 0 and contrib > 0) else deltas
    else:
        deltas = {cls: round((targets[cls] / 100.0) * total_after - vals[cls], 2) for cls in ASSET_CLASSES}
    def _act(d: float) -> Literal["BUY", "TRIM", "HOLD"]:
        return "BUY" if d >= 1.0 else ("TRIM" if d <= -1.0 else "HOLD")
    actions = [
        RebalanceClassAction(
            asset_class=cls, current_value_brl=round(vals[cls], 2),
            current_pct=round((vals[cls] / total_cur) * 100.0, 2) if total_cur > 0 else 0.0,
            target_pct=round(targets[cls], 2),
            drift_pct=round(((vals[cls] / total_cur) * 100.0 if total_cur > 0 else 0.0) - targets[cls], 2),
            action=_act(deltas[cls]), delta_brl=deltas[cls],
        ) for cls in ASSET_CLASSES
    ]
    stock_sales = round(abs(min(0.0, deltas["STOCK"])), 2)
    month_stock = round(max(0.0, req.existing_month_stock_sales_brl) + stock_sales, 2)
    breached = month_stock > STOCK_DARF_EXEMPTION_BRL
    non_exempt = round(sum(abs(min(0.0, deltas[c])) for c in ("FII", "ETF", "BDR")), 2)
    warnings: list[str] = []
    if breached:
        warnings.append(f"Projected stock sales (R$ {month_stock:,.2f}) exceed the R$ 20,000.00/mo DARF exemption.")
    if non_exempt > 0:
        warnings.append("FII (20%) and ETF/BDR (15%) sales have zero R$ 20,000 monthly exemption in Brazil.")
    if req.mode == "contribution_only" and contrib <= 0:
        warnings.append("Enter a positive monthly contribution to allocate without selling assets.")

    return RebalanceResponse(
        mode=req.mode, total_current_brl=total_cur, total_after_brl=total_after,
        projected_stock_sales_brl=stock_sales, total_month_stock_sales_brl=month_stock,
        stock_darf_exemption_limit_brl=STOCK_DARF_EXEMPTION_BRL, stock_darf_exemption_breached=breached,
        estimated_taxable_non_exempt_sales_brl=non_exempt, class_actions=actions,
        holding_suggestions=_holding_suggestions(req.holdings, deltas), warnings=warnings,
    )
