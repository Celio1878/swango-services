"""Deterministic Stress-Test, Volatility-Capped Position Sizing & Lump-Sum vs DCA Tranche Planner."""

from __future__ import annotations

from src.models.schemas import (
    DcaComparison,
    StressScenarioResult,
    StressTestRequest,
    StressTestResponse,
)


def evaluate_stress_and_dca(req: StressTestRequest) -> StressTestResponse:
    """Compute risk-capped position sizing, multi-scenario stress shocks, and Lump Sum vs DCA math."""
    cf = req.cashflow
    portfolio_before = sum(max(0.0, h.quantity * h.current_price_brl) for h in req.holdings)
    free_cash = max(0.0, cf.available_checking_cash_brl) + max(0.0, cf.monthly_investable_surplus_brl)
    liquid_reserve = max(0.0, cf.liquid_emergency_reserve_brl)
    total_net_worth_before = portfolio_before + free_cash + liquid_reserve

    # 1. Volatility-capped safe position size anchored to both budget liquidity and asset volatility
    vol = max(8.0, req.asset_volatility_pct)
    # Target max single-trade shock <= 12% of investable base (or <= 5% for high-vol crypto)
    vol_scaling = min(1.0, 22.0 / vol)
    budget_cap = max(0.0, free_cash) if not cf.has_revolving_debt else 0.0
    portfolio_cap = (portfolio_before + req.proposed_amount_brl) * (0.20 * vol_scaling + 0.05)
    recommended_max = round(max(0.0, min(budget_cap, portfolio_cap if portfolio_before > 0 else budget_cap * vol_scaling)), 2)
    exceeds_cap = req.proposed_amount_brl > recommended_max and recommended_max >= 0

    # 2. Multi-Scenario Stress Matrix
    is_fx_sensitive = req.asset_class in {"BDR", "US_STOCK", "CRYPTO"}
    is_rate_sensitive = req.asset_class in {"FII", "STOCK"}

    scenario_defs: list[tuple[str, str, float, float]] = [
        ("drawdown_20", "Queda Severa do Ativo (-20%)", -20.0, -10.0),
        ("crash_35", "Estresse Extremo / Crash (-35%)", -35.0, -22.0),
        (
            "selic_plus_2",
            "Choque de Juros (SELIC +2,0 p.p.)",
            -12.0 if is_rate_sensitive else -5.0,
            -8.0,
        ),
        (
            "fx_minus_15",
            "Valorização do Real (USD/BRL -15%)",
            -15.0 if is_fx_sensitive else -3.0,
            -4.0,
        ),
    ]

    scenarios: list[StressScenarioResult] = []
    essential_target = max(0.0, cf.monthly_essential_expenses_brl * cf.emergency_fund_target_months)

    for key, label, asset_shock_pct, broad_portfolio_shock_pct in scenario_defs:
        trade_loss = round(req.proposed_amount_brl * abs(asset_shock_pct) / 100.0, 2)
        existing_loss = round(portfolio_before * abs(broad_portfolio_shock_pct) / 100.0, 2)
        total_loss = round(trade_loss + existing_loss, 2)
        post_net_worth = round(max(0.0, total_net_worth_before - total_loss), 2)
        reserve_intact = liquid_reserve >= essential_target and (free_cash >= req.proposed_amount_brl or cf.monthly_investable_surplus_brl > 0)
        scenarios.append(
            StressScenarioResult(
                key=key,
                label=label,
                asset_shock_pct=asset_shock_pct,
                portfolio_loss_brl=total_loss,
                trade_loss_brl=trade_loss,
                post_shock_net_worth_brl=post_net_worth,
                emergency_reserve_intact=reserve_intact,
            )
        )

    # 3. Lump Sum vs. DCA Tranche Comparison (factoring net CDI yield on waiting cash)
    n_months = max(2, min(12, req.dca_months))
    monthly_tranche = round(req.proposed_amount_brl / n_months, 2)
    net_cdi_monthly = ((1.0 + (req.cdi_annual_pct * 0.825) / 100.0) ** (1.0 / 12.0)) - 1.0
    cdi_earned = 0.0
    remaining = req.proposed_amount_brl
    for _ in range(n_months - 1):
        remaining = max(0.0, remaining - monthly_tranche)
        cdi_earned += remaining * net_cdi_monthly
    cdi_earned = round(cdi_earned, 2)
    peak_preserved = round(req.proposed_amount_brl - monthly_tranche, 2)

    prefer_dca = vol >= 30.0 or req.proposed_amount_brl > max(1.0, cf.monthly_investable_surplus_brl * 2.0) or exceeds_cap
    rec_mode = "DCA_TRANCHES" if prefer_dca else "LUMP_SUM"
    rationale = (
        f"Parcelar o aporte em {n_months}x de R$ {monthly_tranche:,.2f} reduz risco de timing (vol {vol:.1f}%) "
        f"e ainda rende ~R$ {cdi_earned:,.2f} líquidos no CDI enquanto o caixa aguarda."
        if prefer_dca
        else f"Aporte cabe com folga no superávit e volatilidade ({vol:.1f}%) é controlada — entrada à vista (Lump Sum) é eficiente."
    )

    return StressTestResponse(
        ticker=req.ticker.strip().upper(),
        recommended_max_position_brl=recommended_max,
        proposed_exceeds_risk_cap=exceeds_cap,
        scenarios=scenarios,
        dca_comparison=DcaComparison(
            lump_sum_amount_brl=round(req.proposed_amount_brl, 2),
            dca_months=n_months,
            monthly_tranche_brl=monthly_tranche,
            cdi_yield_earned_while_waiting_brl=cdi_earned,
            peak_cash_preserved_brl=peak_preserved,
            recommended_mode=rec_mode,  # type: ignore[arg-type]
            rationale=rationale,
        ),
    )
