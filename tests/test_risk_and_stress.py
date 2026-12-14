"""Tests for Pre-Trade Risk/Correlation, Pre-Trade Tax/Breakeven (DARF + Crypto), Stress-Test & DCA, and FastAPI routes."""

from datetime import date

from fastapi.testclient import TestClient

from src.main import app
from src.models.schemas import (
    AssetMultiples,
    AssetRiskMetrics,
    B3AssetSnapshot,
    CashflowSummary,
    PeerCorrelation,
    PortfolioHolding,
    PreTradeRiskRequest,
    PreTradeTaxRequest,
    StressTestRequest,
    TradeRecordIn,
)
from src.services.darf_calculator import simulate_pre_trade_tax
from src.services.risk_analytics import evaluate_pre_trade_risk
from src.services.stress_test import evaluate_stress_and_dca

client = TestClient(app)


def _sample_cashflow() -> CashflowSummary:
    return CashflowSummary(
        monthly_income_brl=15000.0,
        monthly_essential_expenses_brl=5000.0,
        monthly_lifestyle_expenses_brl=3000.0,
        monthly_investable_surplus_brl=7000.0,
        liquid_emergency_reserve_brl=36000.0,
        emergency_fund_target_months=6.0,
        has_revolving_debt=False,
        available_checking_cash_brl=12000.0,
        credit_card_limit_brl=20000.0,
        credit_card_used_brl=3000.0,
        monthly_existing_installments_brl=1000.0,
    )


def test_pre_trade_risk_detects_high_correlation_and_concentration():
    itub = B3AssetSnapshot(
        ticker="ITUB4",
        company_name="Itaú Unibanco",
        sector="Financeiro",
        asset_class="STOCK",
        close_price_brl=36.0,
        price_change_12m_pct=16.0,
        multiples=AssetMultiples(dy_12m_pct=7.2, roe_pct=21.5),
        risk_metrics=AssetRiskMetrics(annualized_volatility_pct=24.0, beta_vs_ibov=1.05, max_drawdown_pct=15.0),
        correlations=[PeerCorrelation(peer_ticker="BBDC4", correlation=0.84)],
        deterministic_score=84,
    )
    bbdc = B3AssetSnapshot(
        ticker="BBDC4",
        company_name="Bradesco",
        sector="Financeiro",
        asset_class="STOCK",
        close_price_brl=15.0,
        price_change_12m_pct=8.0,
        multiples=AssetMultiples(dy_12m_pct=6.0, roe_pct=12.0),
        risk_metrics=AssetRiskMetrics(annualized_volatility_pct=27.0, beta_vs_ibov=1.15, max_drawdown_pct=22.0),
        deterministic_score=70,
    )
    res = evaluate_pre_trade_risk(
        PreTradeRiskRequest(
            proposed_asset=itub,
            proposed_amount_brl=5000.0,
            holdings=[
                PortfolioHolding(
                    ticker="BBDC4",
                    asset_class="STOCK",
                    sector="Financeiro",
                    quantity=1000,
                    avg_cost_brl=14.0,
                    current_price_brl=15.0,
                )
            ],
            catalog=[itub, bbdc],
            cdi_annual_pct=11.0,
        )
    )
    assert res.risk_verdict == "CONCENTRATES"
    assert res.post_sector_weight_pct == 100.0
    assert len(res.correlation_alerts) == 1
    assert res.correlation_alerts[0].existing_ticker == "BBDC4"
    assert res.correlation_alerts[0].severity == "HIGH"
    assert res.correlation_matrix["ITUB4"]["BBDC4"] == 0.84


def test_pre_trade_tax_detects_b3_20k_and_crypto_35k_breach():
    existing_stock_sale = TradeRecordIn(
        ticker="PETR4",
        asset_class="STOCK",
        side="SELL",
        trade_mode="swing",
        quantity=400,
        unit_price_brl=40.0,
        executed_on=date(2026, 11, 5),
        realized_pnl_brl=1500.0,
    )
    # Selling another R$ 6,000 pushes monthly stock sales to R$ 22,000 (> R$ 20k exemption!)
    tax_res = simulate_pre_trade_tax(
        PreTradeTaxRequest(
            ticker="WEGE3",
            asset_class="STOCK",
            side="SELL",
            quantity=120,
            proposed_price_brl=50.0,
            avg_cost_brl=40.0,
            fees_brl=10.0,
            competence_month="2026-11",
            existing_month_trades=[existing_stock_sale],
        )
    )
    assert tax_res.breaches_exemption_limit is True
    assert tax_res.applicable_tax_rate_pct == 15.0
    assert tax_res.estimated_pnl_brl == 1190.0
    assert tax_res.estimated_tax_brl == 178.5

    # Domestic crypto sale under R$ 35k stays exempt
    crypto_exempt = simulate_pre_trade_tax(
        PreTradeTaxRequest(
            ticker="BTC",
            asset_class="CRYPTO",
            side="SELL",
            quantity=0.05,
            proposed_price_brl=500000.0,
            avg_cost_brl=400000.0,
            competence_month="2026-11",
            is_offshore_exchange=False,
        )
    )
    assert crypto_exempt.estimated_tax_brl == 0.0
    assert crypto_exempt.remaining_exemption_headroom_brl == 10000.0

    # Offshore crypto follows Lei 14.754 (15% no R$ 35k exemption)
    crypto_offshore = simulate_pre_trade_tax(
        PreTradeTaxRequest(
            ticker="BTC",
            asset_class="CRYPTO",
            side="SELL",
            quantity=0.05,
            proposed_price_brl=500000.0,
            avg_cost_brl=400000.0,
            competence_month="2026-11",
            is_offshore_exchange=True,
        )
    )
    assert crypto_offshore.applicable_tax_rate_pct == 15.0
    assert crypto_offshore.estimated_tax_brl == 750.0


def test_stress_test_and_dca_planner_prefers_dca_for_high_vol_crypto():
    res = evaluate_stress_and_dca(
        StressTestRequest(
            ticker="BTC",
            asset_class="CRYPTO",
            proposed_amount_brl=10000.0,
            asset_volatility_pct=68.0,
            cashflow=_sample_cashflow(),
            holdings=[],
            cdi_annual_pct=11.0,
            dca_months=6,
        )
    )
    assert len(res.scenarios) == 4
    assert res.dca_comparison.recommended_mode == "DCA_TRANCHES"
    assert res.dca_comparison.cdi_yield_earned_while_waiting_brl > 0
    assert res.recommended_max_position_brl < 10000.0
    assert res.proposed_exceeds_risk_cap is True


def test_new_fastapi_quant_and_health_endpoints():
    health = client.get("/v1/markets/pipeline-health")
    assert health.status_code == 200
    assert health.json()["pipeline_id"] == "swango_local_dbt"

    tax = client.post(
        "/v1/finances/pre-trade-tax",
        json={
            "ticker": "HGLG11",
            "asset_class": "FII",
            "side": "SELL",
            "quantity": 50,
            "proposed_price_brl": 160.0,
            "avg_cost_brl": 150.0,
            "competence_month": "2026-11",
        },
    )
    assert tax.status_code == 200
    assert tax.json()["estimated_tax_brl"] == 100.0

    review = client.post(
        "/v1/sharing/snapshots/review",
        json={
            "reviewer_name": "Ana Silva",
            "reviewer_email": "ana@example.com",
            "verdict": "CAUTION",
            "comment": "Wait for lower P/VP before adding.",
            "payload_sha256": "abc123",
        },
    )
    assert review.status_code == 200
    assert len(review.json()["signature_hash"]) == 64
