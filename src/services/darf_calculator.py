"""Brazilian B3 Monthly DARF / Imposto de Renda Tax Calculator (Code 6015)."""

from __future__ import annotations

from typing import Literal

from src.models.schemas import (
    DarfCalculationRequest,
    DarfCalculationResponse,
    PreTradeTaxRequest,
    PreTradeTaxResponse,
)

SWING_STOCK_EXEMPTION_BRL = 20_000.0
CRYPTO_DOMESTIC_EXEMPTION_BRL = 35_000.0
RATE_SWING_STOCK_ETF_BDR = 0.15
RATE_CRYPTO_OFFSHORE_OR_GAIN = 0.15
RATE_DAY_TRADE = 0.20
RATE_FII = 0.20


def calculate_monthly_darf(req: DarfCalculationRequest) -> DarfCalculationResponse:
    """Compute monthly Brazilian DARF 6015 tax obligations across Stocks, FIIs, ETFs, BDRs, and Day Trade."""
    gross_stock_swing_sales = 0.0
    swing_stock_pnl = 0.0
    etf_bdr_pnl = 0.0
    day_trade_pnl = 0.0
    fii_pnl = 0.0
    irrf_withheld = 0.0

    for tr in req.trades:
        if tr.executed_on.strftime("%Y-%m") != req.competence_month:
            continue
        if tr.side != "SELL":
            continue

        gross = tr.quantity * tr.unit_price_brl
        pnl = tr.realized_pnl_brl if tr.realized_pnl_brl is not None else 0.0

        if tr.trade_mode == "day_trade":
            day_trade_pnl += pnl
            if pnl > 0:
                irrf_withheld += round(pnl * 0.01, 2)
        elif tr.asset_class == "FII":
            fii_pnl += pnl
            irrf_withheld += round(gross * 0.00005, 2)
        elif tr.asset_class == "STOCK":
            gross_stock_swing_sales += gross
            swing_stock_pnl += pnl
            irrf_withheld += round(gross * 0.00005, 2)
        else:
            # ETF & BDR swing trade: NO R$ 20k exemption under Brazilian tax law
            etf_bdr_pnl += pnl
            irrf_withheld += round(gross * 0.00005, 2)

    notes: list[str] = []
    exempt_20k = gross_stock_swing_sales <= SWING_STOCK_EXEMPTION_BRL and gross_stock_swing_sales > 0

    # 1. Swing Trade (Stocks + ETFs/BDRs pool)
    remaining_loss_swing = req.prior_loss_swing_brl
    taxable_stock_swing = 0.0
    if gross_stock_swing_sales > SWING_STOCK_EXEMPTION_BRL:
        taxable_stock_swing = swing_stock_pnl
    elif swing_stock_pnl > 0 and gross_stock_swing_sales > 0:
        notes.append(
            f"Vendas de ações (R$ {gross_stock_swing_sales:,.2f}) abaixo de R$ 20.000: lucro isento de IR."
        )
    elif swing_stock_pnl < 0:
        # Realized loss can still be carried forward even below R$ 20k!
        remaining_loss_swing += abs(swing_stock_pnl)

    combined_swing_base = taxable_stock_swing + etf_bdr_pnl
    if combined_swing_base < 0:
        remaining_loss_swing += abs(combined_swing_base)
        tax_swing = 0.0
    else:
        offset = min(combined_swing_base, remaining_loss_swing)
        remaining_loss_swing -= offset
        tax_swing = round((combined_swing_base - offset) * RATE_SWING_STOCK_ETF_BDR, 2)

    # 2. Day Trade (20%, separate loss bucket)
    remaining_loss_dt = req.prior_loss_day_trade_brl
    if day_trade_pnl < 0:
        remaining_loss_dt += abs(day_trade_pnl)
        tax_dt = 0.0
    else:
        offset_dt = min(day_trade_pnl, remaining_loss_dt)
        remaining_loss_dt -= offset_dt
        tax_dt = round((day_trade_pnl - offset_dt) * RATE_DAY_TRADE, 2)

    # 3. FIIs (20%, separate loss bucket, zero 20k exemption)
    remaining_loss_fii = req.prior_loss_fii_brl
    if fii_pnl < 0:
        remaining_loss_fii += abs(fii_pnl)
        tax_fii = 0.0
    else:
        offset_fii = min(fii_pnl, remaining_loss_fii)
        remaining_loss_fii -= offset_fii
        tax_fii = round((fii_pnl - offset_fii) * RATE_FII, 2)

    gross_tax = tax_swing + tax_dt + tax_fii
    net_darf = round(max(0.0, gross_tax - irrf_withheld), 2)

    if 0 < net_darf < 10.0:
        notes.append(
            f"DARF apurado (R$ {net_darf:.2f}) abaixo do mínimo de R$ 10,00 da Receita Federal: acumular para o próximo mês."
        )

    status: Literal["exempt", "pending", "loss_carryforward"]
    if net_darf == 0:
        status = "exempt" if exempt_20k or gross_tax == 0 else "loss_carryforward"
    else:
        status = "pending"

    return DarfCalculationResponse(
        competence_month=req.competence_month,
        gross_stock_swing_sales_brl=round(gross_stock_swing_sales, 2),
        swing_stock_exempt_20k=exempt_20k,
        swing_stock_pnl_brl=round(swing_stock_pnl, 2),
        day_trade_pnl_brl=round(day_trade_pnl, 2),
        fii_pnl_brl=round(fii_pnl, 2),
        etf_bdr_pnl_brl=round(etf_bdr_pnl, 2),
        irrf_withheld_brl=round(irrf_withheld, 2),
        tax_due_swing_brl=tax_swing,
        tax_due_day_trade_brl=tax_dt,
        tax_due_fii_brl=tax_fii,
        total_darf_due_brl=net_darf,
        status=status,
        remaining_loss_swing_brl=round(remaining_loss_swing, 2),
        remaining_loss_day_trade_brl=round(remaining_loss_dt, 2),
        remaining_loss_fii_brl=round(remaining_loss_fii, 2),
        notes=notes,
    )


def simulate_pre_trade_tax(req: PreTradeTaxRequest) -> PreTradeTaxResponse:
    """Simulate Brazilian DARF / Crypto / Offshore tax impact & net breakeven BEFORE executing a trade."""
    gross = round(req.quantity * req.proposed_price_brl, 2)
    notes: list[str] = []

    month_stock_sales = sum(
        t.quantity * t.unit_price_brl
        for t in req.existing_month_trades
        if t.executed_on.strftime("%Y-%m") == req.competence_month
        and t.side == "SELL"
        and t.asset_class == "STOCK"
        and t.trade_mode != "day_trade"
    )
    month_crypto_sales = sum(
        t.quantity * t.unit_price_brl
        for t in req.existing_month_trades
        if t.executed_on.strftime("%Y-%m") == req.competence_month
        and t.side == "SELL"
        and t.asset_class == "CRYPTO"
    )

    if req.side == "BUY":
        # Compute net breakeven exit price including fees & applicable gain tax on future exit
        if req.trade_mode == "day_trade" or req.asset_class == "FII":
            rate = RATE_DAY_TRADE
        else:
            rate = RATE_SWING_STOCK_ETF_BDR
        fee_per_unit = req.fees_brl / max(req.quantity, 1e-9)
        breakeven_exit = round(req.proposed_price_brl + (fee_per_unit * 2.0), 4)
        headroom = (
            max(0.0, SWING_STOCK_EXEMPTION_BRL - month_stock_sales)
            if req.asset_class == "STOCK"
            else (max(0.0, CRYPTO_DOMESTIC_EXEMPTION_BRL - month_crypto_sales) if req.asset_class == "CRYPTO" and not req.is_offshore_exchange else 0.0)
        )
        exemption_label = (
            "Isenção mensal de R$ 20.000 em vendas swing de ações"
            if req.asset_class == "STOCK"
            else (
                "Isenção mensal de R$ 35.000 em corretora nacional (Offshore: 15% anual Lei 14.754)"
                if req.asset_class == "CRYPTO"
                else "Sem isenção de R$ 20k para esta classe (alíquota aplicada sobre ganho líquido na venda)"
            )
        )
        notes.append(f"Preço de equilíbrio (breakeven) cobrindo taxas de entrada/saída: R$ {breakeven_exit:,.4f}.")
        return PreTradeTaxResponse(
            ticker=req.ticker.strip().upper(),
            asset_class=req.asset_class,
            side="BUY",
            gross_trade_value_brl=gross,
            estimated_pnl_brl=0.0,
            applicable_tax_rate_pct=round(rate * 100.0, 1),
            estimated_tax_brl=0.0,
            exemption_rule=exemption_label,
            remaining_exemption_headroom_brl=round(headroom, 2),
            breaches_exemption_limit=False,
            net_breakeven_exit_price_brl=breakeven_exit,
            notes=notes,
        )

    # SELL simulation
    cost_basis = req.avg_cost_brl * req.quantity if req.avg_cost_brl > 0 else gross
    est_pnl = round(gross - cost_basis - req.fees_brl, 2)
    breaches = False
    headroom = 0.0
    rate = RATE_SWING_STOCK_ETF_BDR
    loss_bucket = req.prior_loss_swing_brl

    if req.trade_mode == "day_trade":
        rate = RATE_DAY_TRADE
        loss_bucket = req.prior_loss_day_trade_brl
        exemption_label = "Day Trade: 20% sem isenção de R$ 20k"
    elif req.asset_class == "FII":
        rate = RATE_FII
        loss_bucket = req.prior_loss_fii_brl
        exemption_label = "FIIs: 20% sobre ganho de capital (sem isenção)"
    elif req.asset_class == "STOCK":
        projected_sales = month_stock_sales + gross
        headroom = round(max(0.0, SWING_STOCK_EXEMPTION_BRL - projected_sales), 2)
        if projected_sales <= SWING_STOCK_EXEMPTION_BRL:
            rate = 0.0
            exemption_label = "Isento (vendas mensais de ações <= R$ 20.000)"
            notes.append(f"Ainda restam R$ {headroom:,.2f} de margem isenta em ações neste mês.")
        else:
            breaches = month_stock_sales <= SWING_STOCK_EXEMPTION_BRL
            exemption_label = "Tributável 15% (vendas mensais > R$ 20.000)"
            if breaches:
                notes.append(
                    f"ALERTA FISCAL: esta venda eleva o total mensal para R$ {projected_sales:,.2f}, ultrapassando o teto isento de R$ 20.000!"
                )
    elif req.asset_class == "CRYPTO":
        if req.is_offshore_exchange:
            rate = RATE_CRYPTO_OFFSHORE_OR_GAIN
            exemption_label = "Cripto Offshore (Lei 14.754/2023): 15% anual sem isenção de R$ 35k"
            notes.append("Corretora no exterior segue apuração anual de 15% (Lei 14.754), sem isenção de R$ 35k.")
        else:
            projected_crypto = month_crypto_sales + gross
            headroom = round(max(0.0, CRYPTO_DOMESTIC_EXEMPTION_BRL - projected_crypto), 2)
            if projected_crypto <= CRYPTO_DOMESTIC_EXEMPTION_BRL:
                rate = 0.0
                exemption_label = "Isento (vendas mensais cripto nacional <= R$ 35.000)"
                notes.append(f"Ainda restam R$ {headroom:,.2f} de isenção mensal em cripto nacional.")
            else:
                breaches = month_crypto_sales <= CRYPTO_DOMESTIC_EXEMPTION_BRL
                rate = RATE_CRYPTO_OFFSHORE_OR_GAIN
                exemption_label = "Tributável 15% (vendas cripto > R$ 35.000 no mês)"
                if breaches:
                    notes.append(
                        f"ALERTA FISCAL: esta venda eleva o total mensal de cripto para R$ {projected_crypto:,.2f} (> R$ 35.000)."
                    )
    elif req.asset_class == "US_STOCK":
        rate = RATE_CRYPTO_OFFSHORE_OR_GAIN
        exemption_label = "Ativos no Exterior (Lei 14.754/2023): 15% na declaração anual"
    else:
        exemption_label = "ETFs e BDRs: 15% sem isenção de R$ 20k"

    taxable_gain = max(0.0, est_pnl - loss_bucket) if est_pnl > 0 and rate > 0 else 0.0
    est_tax = round(taxable_gain * rate, 2)
    if est_pnl > 0 and loss_bucket > 0 and rate > 0:
        notes.append(f"Compensação de prejuízo acumulado abatida: R$ {min(est_pnl, loss_bucket):,.2f}.")
    breakeven_exit = round(
        (req.avg_cost_brl + (req.fees_brl / max(req.quantity, 1e-9))) if req.avg_cost_brl > 0 else req.proposed_price_brl,
        4,
    )

    return PreTradeTaxResponse(
        ticker=req.ticker.strip().upper(),
        asset_class=req.asset_class,
        side="SELL",
        gross_trade_value_brl=gross,
        estimated_pnl_brl=est_pnl,
        applicable_tax_rate_pct=round(rate * 100.0, 1),
        estimated_tax_brl=est_tax,
        exemption_rule=exemption_label,
        remaining_exemption_headroom_brl=headroom,
        breaches_exemption_limit=breaches,
        net_breakeven_exit_price_brl=breakeven_exit,
        notes=notes,
    )
