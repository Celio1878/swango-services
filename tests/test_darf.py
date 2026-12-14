"""Tests for Brazilian monthly DARF 6015 tax calculation rules."""

from datetime import date

from src.models.schemas import DarfCalculationRequest, TradeRecordIn
from src.services.darf_calculator import calculate_monthly_darf


def test_darf_20k_stock_swing_exemption_and_fii_taxable():
    req = DarfCalculationRequest(
        competence_month="2026-10",
        trades=[
            # Stock swing sale <= R$ 20,000 -> exempt
            TradeRecordIn(
                ticker="PETR4",
                asset_class="STOCK",
                side="SELL",
                trade_mode="swing",
                quantity=400,
                unit_price_brl=38.0,  # R$ 15,200 gross
                executed_on=date(2026, 10, 12),
                realized_pnl_brl=2000.0,
            ),
            # FII sale -> 20% taxable (no 20k exemption)
            TradeRecordIn(
                ticker="HGLG11",
                asset_class="FII",
                side="SELL",
                trade_mode="swing",
                quantity=100,
                unit_price_brl=160.0,  # R$ 16,000 gross
                executed_on=date(2026, 10, 15),
                realized_pnl_brl=1000.0,
            ),
        ],
        prior_loss_fii_brl=250.0,
    )

    res = calculate_monthly_darf(req)
    assert res.swing_stock_exempt_20k is True
    assert res.tax_due_swing_brl == 0.0
    # FII net taxable = 1000 - 250 = 750 * 20% = 150.00 minus IRRF
    assert res.tax_due_fii_brl == 150.0
    assert res.total_darf_due_brl < 150.0
    assert res.remaining_loss_fii_brl == 0.0
    assert res.status == "pending"


def test_darf_etf_and_above_20k_stock_taxable_with_loss_carryforward():
    req = DarfCalculationRequest(
        competence_month="2026-10",
        trades=[
            TradeRecordIn(
                ticker="WEGE3",
                asset_class="STOCK",
                side="SELL",
                trade_mode="swing",
                quantity=500,
                unit_price_brl=54.0,  # R$ 27,000 > R$ 20,000
                executed_on=date(2026, 10, 20),
                realized_pnl_brl=4000.0,
            ),
            TradeRecordIn(
                ticker="BOVA11",
                asset_class="ETF",
                side="SELL",
                trade_mode="swing",
                quantity=50,
                unit_price_brl=128.0,
                executed_on=date(2026, 10, 22),
                realized_pnl_brl=1000.0,
            ),
        ],
        prior_loss_swing_brl=1000.0,
    )

    res = calculate_monthly_darf(req)
    assert res.swing_stock_exempt_20k is False
    # (4000 + 1000 - 1000) * 15% = 600.00
    assert res.tax_due_swing_brl == 600.0
    assert res.remaining_loss_swing_brl == 0.0
