"""Tests for deterministic 'Can I Buy?' (Posso Comprar?) financial feasibility engine."""

import pytest

from src.models.schemas import (
    AssetMultiples,
    B3AssetSnapshot,
    CanIBuyRequest,
    CashflowSummary,
    PortfolioHolding,
)
from src.services.can_i_buy_engine import evaluate_can_i_buy


def _sample_fii_asset() -> B3AssetSnapshot:
    return B3AssetSnapshot(
        ticker="HGLG11",
        company_name="Pátria Logística FII",
        sector="Fundos Imobiliários",
        subsector="Logística",
        asset_class="FII",
        close_price_brl=157.80,
        price_change_12m_pct=4.5,
        multiples=AssetMultiples(p_vp=0.97, dy_12m_pct=8.36, vacancy_rate_pct=3.1),
        deterministic_score=86,
        last_cvm_filing_version="FII-TEST",
        data_source="user_uploaded",
    )


def _sample_stock_asset() -> B3AssetSnapshot:
    return B3AssetSnapshot(
        ticker="WEGE3",
        company_name="WEG S.A.",
        sector="Bens Industriais",
        subsector="Motores e Energia",
        asset_class="STOCK",
        close_price_brl=54.20,
        price_change_12m_pct=12.0,
        multiples=AssetMultiples(p_l=31.0, p_vp=8.5, dy_12m_pct=1.6, roe_pct=28.0, net_debt_to_ebitda=-0.5),
        deterministic_score=88,
        last_cvm_filing_version="CVM-TEST",
        data_source="user_uploaded",
    )


def test_can_i_buy_strong_fit_when_reserve_surplus_and_allocation_align():
    req = CanIBuyRequest(
        ticker="HGLG11",
        proposed_amount_brl=2000.0,
        cdi_annual_pct=11.15,
        asset=_sample_fii_asset(),
        cashflow=CashflowSummary(
            monthly_income_brl=12000.0,
            monthly_essential_expenses_brl=5000.0,
            monthly_lifestyle_expenses_brl=3000.0,
            monthly_investable_surplus_brl=4000.0,
            liquid_emergency_reserve_brl=35000.0,
            emergency_fund_target_months=6.0,
            has_revolving_debt=False,
        ),
        holdings=[
            PortfolioHolding(ticker="WEGE3", asset_class="STOCK", quantity=200, avg_cost_brl=45.0, current_price_brl=54.20),
            PortfolioHolding(ticker="IVVB11", asset_class="ETF", quantity=10, avg_cost_brl=300.0, current_price_brl=364.20),
        ],
    )

    res = evaluate_can_i_buy(req)
    assert res.affordability_score == 100
    assert res.total_buy_score >= 78
    assert res.verdict == "STRONG_BUY_FIT"
    assert res.post_trade_allocation_pct["FII"] > res.pre_trade_allocation_pct["FII"]
    assert res.projected_annual_dividend_brl > 150.0


def test_can_i_buy_blocks_when_revolving_debt_or_missing_reserve():
    req = CanIBuyRequest(
        ticker="WEGE3",
        proposed_amount_brl=3000.0,
        cdi_annual_pct=11.15,
        asset=_sample_stock_asset(),
        cashflow=CashflowSummary(
            monthly_income_brl=5000.0,
            monthly_essential_expenses_brl=4000.0,
            monthly_lifestyle_expenses_brl=1200.0,
            monthly_investable_surplus_brl=-200.0,
            liquid_emergency_reserve_brl=4000.0,
            emergency_fund_target_months=6.0,
            has_revolving_debt=True,
        ),
        holdings=[],
    )

    res = evaluate_can_i_buy(req)
    assert res.affordability_score < 30
    assert res.total_buy_score <= 48
    assert res.verdict == "HOLD_BUDGET_CONSTRAINED"
    assert res.finance_traffic_light == "RED"


def test_can_i_buy_requires_real_asset_snapshot_for_b3_without_mock_fallback():
    req = CanIBuyRequest(
        ticker="WEGE3",
        proposed_amount_brl=1000.0,
        cashflow=CashflowSummary(
            monthly_income_brl=8000.0,
            monthly_essential_expenses_brl=3000.0,
            monthly_lifestyle_expenses_brl=1000.0,
            monthly_investable_surplus_brl=4000.0,
            liquid_emergency_reserve_brl=20000.0,
        ),
    )
    with pytest.raises(KeyError):
        evaluate_can_i_buy(req)


def test_can_i_buy_universal_consumer_purchase_cash_vs_credit_cdi():
    req = CanIBuyRequest(
        purchase_type="consumer_good",
        item_name="Notebook Profissional",
        payment_method="credit_installments",
        installments_count=10,
        cash_discount_pct=2.0,
        credit_interest_monthly_pct=0.0,
        cdi_annual_pct=11.15,
        proposed_amount_brl=6000.0,
        cashflow=CashflowSummary(
            monthly_income_brl=14000.0,
            monthly_essential_expenses_brl=5000.0,
            monthly_lifestyle_expenses_brl=2500.0,
            monthly_investable_surplus_brl=6500.0,
            liquid_emergency_reserve_brl=36000.0,
            emergency_fund_target_months=6.0,
            has_revolving_debt=False,
            available_checking_cash_brl=8000.0,
            credit_card_limit_brl=20000.0,
            credit_card_used_brl=3000.0,
            monthly_existing_installments_brl=600.0,
        ),
    )

    res = evaluate_can_i_buy(req)
    assert res.finance_traffic_light == "GREEN"
    assert res.monthly_installment_brl == 600.0
    assert res.available_credit_after_brl == 11000.0
    assert res.payment_math is not None
    assert res.payment_math.recommended_payment == "CREDIT_INSTALLMENTS"
    assert res.payment_math.installments_npv_cdi_brl < res.payment_math.cash_net_amount_brl
    assert "sem integração externa" in res.analysis_only_notice
