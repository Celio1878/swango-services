"""Pydantic schemas for tax-aware portfolio rebalancing."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RebalanceAssetClass = Literal["STOCK", "FII", "ETF", "BDR", "CRYPTO", "US_STOCK"]


class RebalanceHoldingInput(BaseModel):
    ticker: str
    asset_class: RebalanceAssetClass
    quantity: float = Field(ge=0.0)
    current_price_brl: float = Field(ge=0.0)
    avg_cost_brl: float = Field(default=0.0, ge=0.0)


class RebalanceRequest(BaseModel):
    holdings: list[RebalanceHoldingInput] = Field(default_factory=list)
    target_allocation_pct: dict[str, float] = Field(default_factory=dict)
    new_contribution_brl: float = Field(default=0.0, ge=0.0)
    mode: Literal["contribution_only", "full_rebalance"] = "contribution_only"
    existing_month_stock_sales_brl: float = Field(default=0.0, ge=0.0)


class RebalanceHoldingSuggestion(BaseModel):
    ticker: str
    asset_class: str
    action: Literal["BUY", "TRIM"]
    amount_brl: float
    suggested_qty: float


class RebalanceClassAction(BaseModel):
    asset_class: str
    current_value_brl: float
    current_pct: float
    target_pct: float
    drift_pct: float
    action: Literal["BUY", "TRIM", "HOLD"]
    delta_brl: float


class RebalanceResponse(BaseModel):
    mode: str
    total_current_brl: float
    total_after_brl: float
    projected_stock_sales_brl: float
    total_month_stock_sales_brl: float
    stock_darf_exemption_limit_brl: float
    stock_darf_exemption_breached: bool
    estimated_taxable_non_exempt_sales_brl: float
    class_actions: list[RebalanceClassAction]
    holding_suggestions: list[RebalanceHoldingSuggestion]
    warnings: list[str]
