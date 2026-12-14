"""Deterministic Universal 'Can I Buy?' (Posso Comprar?) budget, liquidity, credit & CDI engine."""

from __future__ import annotations

from src.models.schemas import (
    AssetClass,
    AssetMultiples,
    B3AssetSnapshot,
    BuyVerdict,
    CanIBuyRequest,
    CanIBuyResponse,
    ChecklistItem,
    FinanceTrafficLight,
    PaymentMathSummary,
)


def _compute_allocation_pct(values_by_class: dict[AssetClass, float]) -> dict[str, float]:
    total = sum(values_by_class.values())
    base_classes: list[AssetClass] = ["STOCK", "FII", "ETF", "BDR"]
    for extra in ("CRYPTO", "US_STOCK"):
        if values_by_class.get(extra, 0.0) > 0:  # type: ignore[arg-type]
            base_classes.append(extra)  # type: ignore[arg-type]
    if total <= 0:
        return {c: 0.0 for c in base_classes}
    return {c: round((values_by_class.get(c, 0.0) / total) * 100.0, 2) for c in base_classes}


def compute_payment_math(
    amount: float,
    installments_count: int,
    cash_discount_pct: float,
    credit_interest_monthly_pct: float,
    cdi_annual_pct: float,
    can_buy: bool,
) -> PaymentMathSummary:
    """Compare paying cash with discount vs installments invested at net CDI (82.5% after IR)."""
    n = max(1, installments_count)
    cash_net = round(amount * (1.0 - max(0.0, min(50.0, cash_discount_pct)) / 100.0), 2)

    monthly_rate_interest = max(0.0, credit_interest_monthly_pct) / 100.0
    if monthly_rate_interest > 0 and n > 1:
        factor = (monthly_rate_interest * ((1.0 + monthly_rate_interest) ** n)) / (
            ((1.0 + monthly_rate_interest) ** n) - 1.0
        )
        monthly_installment = amount * factor
    else:
        monthly_installment = amount / n

    installments_total = round(monthly_installment * n, 2)
    net_cdi_monthly = ((1.0 + (cdi_annual_pct * 0.825) / 100.0) ** (1.0 / 12.0)) - 1.0

    npv = 0.0
    for k in range(1, n + 1):
        npv += monthly_installment / ((1.0 + net_cdi_monthly) ** k)
    installments_npv = round(npv, 2)
    cdi_saved = round(abs(cash_net - installments_npv), 2)

    if not can_buy:
        rec = "DO_NOT_BUY"
        expl = "Orçamento no vermelho ou sem margem segura de caixa/crédito no momento. Adie a compra."
    elif n == 1 or cash_net <= installments_npv:
        rec = "CASH_PIX"
        expl = (
            f"À vista/PIX (R$ {cash_net:,.2f}) é mais vantajoso que parcelar em {n}x "
            f"(VPL CDI líquido R$ {installments_npv:,.2f}), economizando R$ {cdi_saved:,.2f}."
        )
    else:
        rec = "CREDIT_INSTALLMENTS"
        expl = (
            f"Parcelar em {n}x sem juros (VPL CDI líquido R$ {installments_npv:,.2f}) supera o desconto "
            f"à vista (R$ {cash_net:,.2f}) mantendo o caixa rendendo 100% do CDI (ganho líquido R$ {cdi_saved:,.2f})."
        )

    return PaymentMathSummary(
        cash_net_amount_brl=cash_net,
        installments_total_brl=installments_total,
        installments_npv_cdi_brl=installments_npv,
        cdi_saved_brl=cdi_saved,
        recommended_payment=rec,  # type: ignore[arg-type]
        explanation=expl,
    )


def evaluate_can_i_buy(
    req: CanIBuyRequest,
    asset_override: B3AssetSnapshot | None = None,
) -> CanIBuyResponse:
    """Evaluate deterministically whether a user's budget is GREEN and has available cash/credit."""
    is_market_asset = req.purchase_type in {"b3_asset", "crypto", "us_stock"}
    is_b3 = is_market_asset
    raw_ticker = req.ticker.strip().upper().removesuffix(".SA")
    ticker = raw_ticker if is_b3 else (raw_ticker or "ORCAMENTO")
    asset = asset_override or req.asset
    if is_b3 and asset is None:
        raise KeyError(f"Asset snapshot for ticker '{ticker}' is required.")
    if asset is None:
        asset = B3AssetSnapshot(
            ticker="ORCAMENTO",
            company_name=req.item_name.strip() or "Compra Planejada",
            sector="Orçamento Pessoal",
            subsector="",
            asset_class="STOCK",
            close_price_brl=round(req.proposed_amount_brl, 2),
            multiples=AssetMultiples(dy_12m_pct=0.0),
            deterministic_score=70,
            last_cvm_filing_version="MANUAL",
            data_source="user_uploaded",
        )

    cdi_annual_pct = float(req.cdi_annual_pct) if req.cdi_annual_pct is not None else 0.0
    selic_ref_pct = cdi_annual_pct
    cf = req.cashflow
    amount = req.proposed_amount_brl
    n_inst = max(1, req.installments_count if req.payment_method == "credit_installments" else 1)
    effective_cash_outflow = (
        round(amount * (1.0 - req.cash_discount_pct / 100.0), 2)
        if req.payment_method == "cash_pix"
        else round(amount / n_inst, 2)
    )
    monthly_installment_brl = round(amount / n_inst, 2) if req.payment_method == "credit_installments" else 0.0
    estimated_shares = round(amount / asset.close_price_brl, 4) if is_b3 and asset.close_price_brl > 0 else 1.0

    checklist: list[ChecklistItem] = []

    # ── Pillar 1: Personal Liquidity, Credit & Budget Health (0-100) ─────────
    essential_monthly = max(cf.monthly_essential_expenses_brl, 1.0)
    target_reserve_brl = essential_monthly * cf.emergency_fund_target_months
    reserve_ratio = cf.liquid_emergency_reserve_brl / target_reserve_brl

    checking_pool = max(0.0, cf.available_checking_cash_brl) + max(0.0, cf.monthly_investable_surplus_brl)
    cash_draw = effective_cash_outflow if req.payment_method == "cash_pix" else monthly_installment_brl
    available_cash_after = round(checking_pool - cash_draw, 2)
    reserve_dip = max(0.0, cash_draw - checking_pool)
    post_reserve_brl = max(0.0, cf.liquid_emergency_reserve_brl - reserve_dip)
    emergency_months_after = round(post_reserve_brl / essential_monthly, 2)

    if reserve_ratio >= 1.0 and emergency_months_after >= cf.emergency_fund_target_months:
        reserve_pts = 35
        reserve_ok = True
        reserve_detail = f"Reserva protegida em {emergency_months_after:.1f} meses (meta: {cf.emergency_fund_target_months:.1f}m)."
    elif reserve_ratio >= 0.75:
        reserve_pts = 20
        reserve_ok = False
        reserve_detail = f"Reserva parcial ({reserve_ratio*100:.0f}% da meta); evite descapitalizar."
    else:
        reserve_pts = 5
        reserve_ok = False
        reserve_detail = f"Reserva abaixo de 75% da meta ({emergency_months_after:.1f}m pós-compra)."

    checklist.append(
        ChecklistItem(
            key="emergency_reserve",
            label="Reserva de Emergência Intacta",
            passed=reserve_ok,
            impact_points=reserve_pts,
            detail=reserve_detail,
        )
    )

    credit_limit = max(0.0, cf.credit_card_limit_brl)
    credit_used_before = max(0.0, cf.credit_card_used_brl)
    credit_added = amount if req.payment_method == "credit_installments" else 0.0
    credit_used_after = credit_used_before + credit_added
    available_credit_after = round(max(0.0, credit_limit - credit_used_after), 2)
    credit_util_after_pct = round((credit_used_after / credit_limit * 100.0) if credit_limit > 0 else 0.0, 1)

    income = max(cf.monthly_income_brl, 1.0)
    committed_after = (
        cf.monthly_essential_expenses_brl
        + cf.monthly_lifestyle_expenses_brl
        + cf.monthly_existing_installments_brl
        + (monthly_installment_brl if req.payment_method == "credit_installments" else 0.0)
    )
    income_commitment_after_pct = round((committed_after / income) * 100.0, 1)

    surplus = cf.monthly_investable_surplus_brl
    if req.payment_method == "credit_installments":
        fits_credit = credit_used_after <= credit_limit and monthly_installment_brl <= max(0.0, surplus)
        if fits_credit and credit_util_after_pct <= 50.0:
            surplus_pts = 35
            surplus_ok = True
            surplus_detail = (
                f"Parcela R$ {monthly_installment_brl:,.2f}/mês cabe na sobra mensal e uso do cartão fica em {credit_util_after_pct:.1f}%."
            )
        elif credit_used_after <= credit_limit and monthly_installment_brl <= max(0.0, surplus) * 1.25:
            surplus_pts = 20
            surplus_ok = False
            surplus_detail = f"Limite disponível R$ {available_credit_after:,.2f}, mas uso sobe para {credit_util_after_pct:.1f}%."
        else:
            surplus_pts = 0
            surplus_ok = False
            surplus_detail = f"Parcela R$ {monthly_installment_brl:,.2f} ou valor R$ {amount:,.2f} excede margem de crédito/renda."
    else:
        if checking_pool >= effective_cash_outflow and surplus >= effective_cash_outflow:
            surplus_pts = 35
            surplus_ok = True
            surplus_detail = f"Pagamento à vista (R$ {effective_cash_outflow:,.2f}) cabe 100% no saldo livre sem tocar na reserva."
        elif checking_pool >= effective_cash_outflow and surplus > 0:
            surplus_pts = 20
            surplus_ok = False
            surplus_detail = f"Coberto pelo caixa livre em conta (restam R$ {available_cash_after:,.2f}), mas supera a sobra de 1 mês."
        else:
            surplus_pts = 0
            surplus_ok = False
            surplus_detail = f"Caixa livre insuficiente para cobrir R$ {effective_cash_outflow:,.2f} sem acionar reserva."

    checklist.append(
        ChecklistItem(
            key="liquidity_and_credit",
            label="Disponibilidade de Caixa Livre & Limite de Crédito",
            passed=surplus_ok,
            impact_points=surplus_pts,
            detail=surplus_detail,
        )
    )

    if not cf.has_revolving_debt and income_commitment_after_pct <= 75.0:
        debt_pts = 30
        debt_ok = True
        debt_detail = f"Zero dívida rotativa · Comprometimento mensal de renda em {income_commitment_after_pct:.1f}%."
    else:
        debt_pts = 0
        debt_ok = False
        debt_detail = (
            "Dívida rotativa ativa ou comprometimento de renda acima de 75% — bloqueio preventivo de orçamento."
        )

    checklist.append(
        ChecklistItem(
            key="no_revolving_debt",
            label="Saúde do Orçamento & Zero Rotativo",
            passed=debt_ok,
            impact_points=debt_pts,
            detail=debt_detail,
        )
    )

    affordability_score = min(100, max(0, reserve_pts + surplus_pts + debt_pts))

    # ── Pillar 2 & 3: Value/Quality & Fit ────────────────────────────────────
    m = asset.multiples
    if is_b3:
        asset_quality_score = asset.deterministic_score
        quality_ok = asset_quality_score >= 70
        q_detail = (
            f"Score CVM/B3 {asset_quality_score}/100 · P/VP {m.p_vp or 0:.2f}x · DY {m.dy_12m_pct:.2f}% "
            f"(Análise estritamente informativa vs SELIC {selic_ref_pct:.2f}%)."
        )
    else:
        # For consumer goods/services/projects, evaluate discount & interest efficiency
        fin_efficiency = 85
        if req.credit_interest_monthly_pct > 0:
            fin_efficiency -= min(55, round(req.credit_interest_monthly_pct * 18))
        if req.cash_discount_pct >= 5:
            fin_efficiency = min(98, fin_efficiency + 10)
        asset_quality_score = max(20, min(100, fin_efficiency))
        quality_ok = asset_quality_score >= 70
        q_detail = (
            f"Eficiência financeira da compra {asset_quality_score}/100 · "
            f"Desconto à vista {req.cash_discount_pct:.1f}% · Juros parcelamento {req.credit_interest_monthly_pct:.2f}% a.m."
        )

    checklist.append(
        ChecklistItem(
            key="financial_efficiency",
            label="Eficiência Financeira & Custo de Oportunidade CDI" if not is_b3 else "Qualidade Fundamentalista (CVM/B3)",
            passed=quality_ok,
            impact_points=round(asset_quality_score * 0.35),
            detail=q_detail,
        )
    )

    pre_values: dict[AssetClass, float] = {"STOCK": 0.0, "FII": 0.0, "ETF": 0.0, "BDR": 0.0}
    ticker_values: dict[str, float] = {}
    for h in req.holdings:
        val = h.quantity * h.current_price_brl
        pre_values[h.asset_class] = pre_values.get(h.asset_class, 0.0) + val
        ticker_values[h.ticker.upper()] = ticker_values.get(h.ticker.upper(), 0.0) + val

    pre_alloc = _compute_allocation_pct(pre_values)
    post_values = dict(pre_values)
    if is_b3:
        post_values[asset.asset_class] = post_values.get(asset.asset_class, 0.0) + amount
    post_alloc = _compute_allocation_pct(post_values)

    if is_b3:
        post_total = sum(post_values.values())
        post_ticker_val = ticker_values.get(ticker, 0.0) + amount
        single_ticker_weight_pct = (post_ticker_val / post_total * 100.0) if post_total > 0 else 100.0
        target = req.target_allocation_pct
        pre_drift = sum(abs(pre_alloc.get(c, 0.0) - target.get(c, 0.0)) for c in ("STOCK", "FII", "ETF", "BDR"))
        post_drift = sum(abs(post_alloc.get(c, 0.0) - target.get(c, 0.0)) for c in ("STOCK", "FII", "ETF", "BDR"))
        reduces_drift = post_drift <= pre_drift
        fit_score = 95 if reduces_drift else 65
        conc_ok = True
        if post_total >= 10_000 and single_ticker_weight_pct > 20.0:
            fit_score -= 30
            conc_ok = False
        elif post_total >= 10_000 and single_ticker_weight_pct > 15.0:
            fit_score -= 12
        portfolio_fit_score = max(0, min(100, fit_score))
        fit_detail = (
            f"Peso pós-aporte em {ticker}: {single_ticker_weight_pct:.1f}% | "
            f"Desvio da carteira {'reduzido' if reduces_drift else 'aumentado'} ({pre_drift:.1f}pp -> {post_drift:.1f}pp)."
        )
        fit_passed = conc_ok and reduces_drift
    else:
        # Budget Fit for general purchase
        fit_score = 90 if income_commitment_after_pct <= 65.0 and credit_util_after_pct <= 45.0 else 65
        if income_commitment_after_pct > 80.0 or credit_util_after_pct > 75.0:
            fit_score = 35
        portfolio_fit_score = fit_score
        fit_passed = fit_score >= 70
        fit_detail = (
            f"Comprometimento de renda pós-compra: {income_commitment_after_pct:.1f}% · "
            f"Uso do limite de crédito: {credit_util_after_pct:.1f}%."
        )

    checklist.append(
        ChecklistItem(
            key="portfolio_fit",
            label="Enquadramento no Orçamento & Limites" if not is_b3 else "Aderência à Alocação-Alvo & Concentração",
            passed=fit_passed,
            impact_points=round(portfolio_fit_score * 0.20),
            detail=fit_detail,
        )
    )

    # ── Weighted Total Score, Traffic Light & Hard Safety Caps ───────────────
    raw_total = round(0.45 * affordability_score + 0.35 * asset_quality_score + 0.20 * portfolio_fit_score)
    if cf.has_revolving_debt or surplus <= 0:
        total_buy_score = min(raw_total, 48)
    elif not reserve_ok and amount > max(0.0, checking_pool):
        total_buy_score = min(raw_total, 58)
    else:
        total_buy_score = max(0, min(100, raw_total))

    display_target = req.item_name.strip() if req.item_name.strip() else ticker
    if total_buy_score >= 78:
        verdict: BuyVerdict = "STRONG_BUY_FIT"
        traffic: FinanceTrafficLight = "GREEN"
        headline = f"Finanças no VERDE: '{display_target}' cabe com folga no seu caixa e limite de crédito."
    elif total_buy_score >= 60:
        verdict = "CAUTIOUS_FIT"
        traffic = "YELLOW"
        headline = f"Sinal AMARELO: '{display_target}' é viável, mas exige atenção ao caixa ou limite."
    elif cf.has_revolving_debt or affordability_score < 50:
        verdict = "HOLD_BUDGET_CONSTRAINED"
        traffic = "RED"
        headline = f"Sinal VERMELHO: Orçamento bloqueado — proteja sua reserva e caixa antes de '{display_target}'."
    else:
        verdict = "AVOID_RISK_MISMATCH"
        traffic = "RED"
        headline = f"Sinal VERMELHO: Risco financeiro ou concentração elevada para '{display_target}'."

    payment_math = compute_payment_math(
        amount=amount,
        installments_count=n_inst,
        cash_discount_pct=req.cash_discount_pct,
        credit_interest_monthly_pct=req.credit_interest_monthly_pct,
        cdi_annual_pct=cdi_annual_pct,
        can_buy=traffic != "RED",
    )

    projected_annual_div = round(amount * (m.dy_12m_pct / 100.0), 2) if is_b3 else payment_math.cdi_saved_brl
    projected_monthly_div = round(projected_annual_div / 12.0, 2)

    return CanIBuyResponse(
        ticker=ticker,
        purchase_type=req.purchase_type,
        item_name=display_target,
        asset_class=asset.asset_class,
        unit_price_brl=asset.close_price_brl if is_b3 else round(amount, 2),
        estimated_shares=estimated_shares,
        proposed_amount_brl=round(amount, 2),
        affordability_score=affordability_score,
        asset_quality_score=asset_quality_score,
        portfolio_fit_score=portfolio_fit_score,
        total_buy_score=total_buy_score,
        verdict=verdict,
        verdict_headline=headline,
        finance_traffic_light=traffic,
        available_cash_after_brl=available_cash_after,
        available_credit_after_brl=available_credit_after,
        credit_utilization_after_pct=credit_util_after_pct,
        income_commitment_after_pct=income_commitment_after_pct,
        monthly_installment_brl=monthly_installment_brl,
        payment_math=payment_math,
        checklist=checklist,
        pre_trade_allocation_pct=pre_alloc,
        post_trade_allocation_pct=post_alloc,
        projected_annual_dividend_brl=projected_annual_div,
        projected_monthly_dividend_brl=projected_monthly_div,
        emergency_months_after_trade=emergency_months_after,
    )
