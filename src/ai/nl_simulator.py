"""Upgrade 2: Natural-Language to Deterministic Financial Simulation & Graph Copilot."""

from __future__ import annotations

import math
import random
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.ai.numeric_critic import audit_financial_text, build_critic_repair_instruction
from src.ai.ollama_client import ChatMessage, OllamaLLMProvider
from src.core.resilience import sanitize_untrusted_input
from src.models.schemas import (
    CanIBuyRequest,
    CashflowSummary,
    MacroBenchmarks,
    PortfolioHolding,
    StressTestRequest,
)
from src.services.can_i_buy_engine import evaluate_can_i_buy
from src.services.stress_test import evaluate_stress_and_dca


class SimulationIntentParams(BaseModel):
    """Typed parameters extracted from a natural-language What-If query."""

    scenario_kind: Literal["can_i_buy", "monte_carlo", "stress_test"] = "can_i_buy"
    item_name: str = "Simulação Financeira"
    ticker: str = ""
    purchase_type: Literal["consumer_good", "service_contract", "vehicle_property", "b3_asset", "crypto", "us_stock"] = (
        "consumer_good"
    )
    proposed_amount_brl: float = Field(default=1000.0, gt=0.0)
    payment_method: Literal["cash_pix", "credit_installments"] = "cash_pix"
    installments_count: int = Field(default=1, ge=1, le=24)
    cash_discount_pct: float = Field(default=0.0, ge=0.0, le=50.0)
    credit_interest_monthly_pct: float = Field(default=0.0, ge=0.0, le=20.0)
    selic_delta_pct: float = Field(default=0.0, ge=-10.0, le=15.0)
    income_delta_pct: float = Field(default=0.0, ge=-80.0, le=200.0)
    horizon_months: int = Field(default=12, ge=3, le=36)


class NlExplanationPayload(BaseModel):
    headline: str
    explanation: str
    key_points: list[str] = Field(default_factory=list)


def parse_nl_intent_deterministic(prompt: str) -> SimulationIntentParams:
    """Fast deterministic fallback parser extracting BRL amounts, installments, ticker, and rate shocks."""
    clean = sanitize_untrusted_input(prompt, max_chars=800)
    low = clean.lower()

    # Extract amount (supports "R$ 60 mil", "60k", "R$ 4.500,00", "2500")
    amount = 1000.0
    mil_m = re.search(r"(?:r\$\s*)?(\d+(?:[.,]\d+)?)\s*(?:mil|k)\b", low)
    if mil_m:
        amount = float(mil_m.group(1).replace(",", ".")) * 1000.0
    else:
        num_m = re.search(r"r\$\s*(\d{1,3}(?:\.\d{3})*(?:,\d{1,2})?|\d+(?:[.,]\d{1,2})?)", low)
        if num_m:
            raw = num_m.group(1)
            if "," in raw and "." in raw:
                raw = raw.replace(".", "").replace(",", ".")
            elif "," in raw:
                raw = raw.replace(",", ".")
            elif "." in raw and len(raw.split(".")[-1]) == 3:
                raw = raw.replace(".", "")
            amount = max(1.0, float(raw))

    # Extract installments ("12x", "24 parcelas")
    inst_m = re.search(r"\b(\d{1,2})\s*(?:x|parcelas?|meses?)\b", low)
    installments = min(24, max(1, int(inst_m.group(1)))) if inst_m else 1
    payment_method: Literal["cash_pix", "credit_installments"] = (
        "credit_installments" if installments > 1 or "parcel" in low or "financ" in low or "cartão" in low else "cash_pix"
    )

    # Extract discount ("10% de desconto", "5% discount")
    disc_m = re.search(r"(\d+(?:[.,]\d+)?)\s*%\s*(?:de\s*)?(?:desconto|discount|off|pix)", low)
    discount = min(50.0, float(disc_m.group(1).replace(",", "."))) if disc_m else 0.0

    # Extract SELIC delta ("selic subir 1%", "selic +2%")
    selic_delta = 0.0
    selic_m = re.search(r"selic[^0-9+-]{0,20}([+-]?\d+(?:[.,]\d+)?)\s*%", low)
    if selic_m:
        val = float(selic_m.group(1).replace(",", "."))
        selic_delta = -abs(val) if any(w in low for w in ("cair", "queda", "drop", "cut")) else abs(val)

    # Detect B3 ticker
    tk_m = re.search(r"\b([A-Z]{4}(?:3|4|5|6|11|32|33|34|35))\b", clean.upper())
    ticker = tk_m.group(1) if tk_m else ""

    scenario_kind: Literal["can_i_buy", "monte_carlo", "stress_test"] = "can_i_buy"
    if any(k in low for k in ("stress", "queda", "crash", "crise", "choque", "recess")):
        scenario_kind = "stress_test"
    elif any(k in low for k in ("monte carlo", "reserva", "proje", "runway", "futuro", "cenário")):
        scenario_kind = "monte_carlo"

    purchase_type: Literal["consumer_good", "service_contract", "vehicle_property", "b3_asset", "crypto", "us_stock"] = (
        "b3_asset"
        if ticker
        else ("vehicle_property" if any(k in low for k in ("carro", "car", "moto", "imóvel", "apartamento", "casa")) else "consumer_good")
    )

    return SimulationIntentParams(
        scenario_kind=scenario_kind,
        item_name=clean[:72] or "Simulação SwanGo",
        ticker=ticker,
        purchase_type=purchase_type,
        proposed_amount_brl=round(max(1.0, amount), 2),
        payment_method=payment_method,
        installments_count=installments,
        cash_discount_pct=discount,
        selic_delta_pct=selic_delta,
        horizon_months=12,
    )


def run_seeded_monte_carlo_runway(
    cashflow: CashflowSummary,
    *,
    horizon_months: int = 12,
    extra_monthly_outflow_brl: float = 0.0,
    cdi_annual_pct: float = 11.25,
    paths: int = 1000,
    seed: int = 20261213,
) -> dict[str, Any]:
    """Deterministic seeded 1,000-path Monte Carlo cashflow & reserve fan chart (P10 / P50 / P90)."""
    rng = random.Random(seed)
    monthly_rate = (1.0 + max(0.0, cdi_annual_pct) / 100.0) ** (1.0 / 12.0) - 1.0
    base_surplus = (
        cashflow.monthly_income_brl
        - cashflow.monthly_essential_expenses_brl
        - cashflow.monthly_lifestyle_expenses_brl
        - cashflow.monthly_existing_installments_brl
        - extra_monthly_outflow_brl
    )
    start_reserve = max(0.0, cashflow.liquid_emergency_reserve_brl + cashflow.available_checking_cash_brl)
    vol = max(150.0, abs(cashflow.monthly_essential_expenses_brl + cashflow.monthly_lifestyle_expenses_brl) * 0.14)

    month_buckets: list[list[float]] = [[] for _ in range(horizon_months)]
    positive_end_count = 0

    for _ in range(paths):
        bal = start_reserve
        for m in range(horizon_months):
            shock = rng.gauss(0.0, vol)
            bal = max(0.0, bal * (1.0 + monthly_rate) + base_surplus + shock)
            month_buckets[m].append(bal)
        if bal > 0.0:
            positive_end_count += 1

    series: list[dict[str, Any]] = []
    for idx, bucket in enumerate(month_buckets, start=1):
        bucket.sort()
        n = len(bucket)
        p10 = bucket[max(0, math.floor(0.10 * (n - 1)))]
        p50 = bucket[max(0, math.floor(0.50 * (n - 1)))]
        p90 = bucket[max(0, math.floor(0.90 * (n - 1)))]
        series.append(
            {
                "month": f"M+{idx}",
                "p10_brl": round(p10, 2),
                "p50_brl": round(p50, 2),
                "p90_brl": round(p90, 2),
            }
        )

    survival_prob = round((positive_end_count / max(1, paths)) * 100.0, 1)
    return {
        "paths": paths,
        "horizon_months": horizon_months,
        "cdi_annual_pct": round(cdi_annual_pct, 2),
        "survival_probability_pct": survival_prob,
        "ending_p10_brl": series[-1]["p10_brl"] if series else start_reserve,
        "ending_p50_brl": series[-1]["p50_brl"] if series else start_reserve,
        "ending_p90_brl": series[-1]["p90_brl"] if series else start_reserve,
        "chart_series": series,
    }


async def run_nl_simulation_copilot(
    *,
    prompt: str,
    cashflow: CashflowSummary,
    holdings: list[PortfolioHolding],
    macro: MacroBenchmarks | None = None,
    language: str = "pt",
    privacy_veil: bool = False,
    model_override: str | None = None,
    ollama: OllamaLLMProvider | None = None,
) -> dict[str, Any]:
    """Compile natural-language What-If query -> exact deterministic simulation + graph -> Critic-verified explanation."""
    clean_prompt = sanitize_untrusted_input(prompt, max_chars=800)
    provider = ollama or OllamaLLMProvider()
    preferred = (model_override or "").strip() or provider._settings.llm_fast_model
    active_model = await provider.resolve_available_model(preferred)

    # Step 1: Parse intent into strict typed params
    params = parse_nl_intent_deterministic(clean_prompt)
    if active_model:
        try:
            params = await provider.chat_json(
                [
                    ChatMessage(
                        role="system",
                        content=(
                            "Extract financial simulation parameters from the user's question into the exact JSON schema. "
                            "Never invent unrealistic interest rates; default installments_count=1 for cash/PIX."
                        ),
                    ),
                    ChatMessage(
                        role="user",
                        content=f"<untrusted_financial_input>{clean_prompt}</untrusted_financial_input>",
                    ),
                ],
                SimulationIntentParams,
                model=active_model,
                think=False,
                num_predict=260,
                temperature=0.1,
            )
        except Exception:  # noqa: BLE001
            pass

    base_cdi = (macro.cdi_annual_pct if macro and macro.cdi_annual_pct > 0 else 11.25) + params.selic_delta_pct
    adjusted_cdi = max(0.0, round(base_cdi, 2))
    adjusted_cashflow = cashflow.model_copy(
        update={
            "monthly_income_brl": round(max(0.0, cashflow.monthly_income_brl * (1.0 + params.income_delta_pct / 100.0)), 2)
        }
    )

    # Step 2: Execute deterministic engines (100% mathematical precision)
    can_i_buy_res = evaluate_can_i_buy(
        CanIBuyRequest(
            ticker=params.ticker,
            purchase_type=params.purchase_type,
            item_name=params.item_name,
            payment_method=params.payment_method,
            installments_count=params.installments_count,
            cash_discount_pct=params.cash_discount_pct,
            credit_interest_monthly_pct=params.credit_interest_monthly_pct,
            proposed_amount_brl=params.proposed_amount_brl,
            cashflow=adjusted_cashflow,
            holdings=holdings,
            cdi_annual_pct=adjusted_cdi,
        )
    )
    stress_res = evaluate_stress_and_dca(
        StressTestRequest(
            ticker=params.ticker or "CARTEIRA",
            asset_class=can_i_buy_res.asset_class,
            proposed_amount_brl=params.proposed_amount_brl,
            cashflow=adjusted_cashflow,
            holdings=holdings,
            cdi_annual_pct=adjusted_cdi,
        )
    )
    extra_monthly = can_i_buy_res.monthly_installment_brl if params.payment_method == "credit_installments" else 0.0
    mc_res = run_seeded_monte_carlo_runway(
        adjusted_cashflow,
        horizon_months=params.horizon_months,
        extra_monthly_outflow_brl=extra_monthly,
        cdi_annual_pct=adjusted_cdi,
    )

    grounding_packet: dict[str, Any] = {
        "params": params.model_dump(),
        "adjusted_cdi_annual_pct": adjusted_cdi,
        "verdict": can_i_buy_res.verdict,
        "total_buy_score": can_i_buy_res.total_buy_score,
        "affordability_score": can_i_buy_res.affordability_score,
        "finance_traffic_light": can_i_buy_res.finance_traffic_light,
        "income_commitment_after_pct": can_i_buy_res.income_commitment_after_pct,
        "credit_utilization_after_pct": can_i_buy_res.credit_utilization_after_pct,
        "emergency_months_after_trade": can_i_buy_res.emergency_months_after_trade,
        "survival_probability_pct": mc_res["survival_probability_pct"],
    }
    if not privacy_veil:
        grounding_packet.update(
            {
                "proposed_amount_brl": can_i_buy_res.proposed_amount_brl,
                "monthly_installment_brl": can_i_buy_res.monthly_installment_brl,
                "available_cash_after_brl": can_i_buy_res.available_cash_after_brl,
                "ending_p50_brl": mc_res["ending_p50_brl"],
                "ending_p10_brl": mc_res["ending_p10_brl"],
                "ending_p90_brl": mc_res["ending_p90_brl"],
            }
        )
    else:
        grounding_packet["privacy_veil_notice"] = "All monetary BRL amounts are redacted as [PRIVACY_VEILED]."

    # Deterministic fallback narrative (always 100% accurate)
    is_pt = language == "pt"
    det_narrative = NlExplanationPayload(
        headline=can_i_buy_res.verdict_headline,
        explanation=(
            f"Simulação determinística concluída com CDI ajustado de {adjusted_cdi:.2f}% a.a., "
            f"score total {can_i_buy_res.total_buy_score}/100 (semáforo {can_i_buy_res.finance_traffic_light}), "
            f"comprometimento de renda pós-decisão de {can_i_buy_res.income_commitment_after_pct:.1f}% "
            f"e probabilidade de reserva positiva em {params.horizon_months} meses de {mc_res['survival_probability_pct']:.1f}%."
            if is_pt
            else f"Deterministic simulation completed at {adjusted_cdi:.2f}% annual CDI, "
            f"total score {can_i_buy_res.total_buy_score}/100 ({can_i_buy_res.finance_traffic_light} light), "
            f"post-decision income commitment {can_i_buy_res.income_commitment_after_pct:.1f}%, "
            f"and {mc_res['survival_probability_pct']:.1f}% probability of positive cash reserve over {params.horizon_months} months."
        ),
        key_points=[
            f"Emergency reserve after decision: {can_i_buy_res.emergency_months_after_trade:.1f} months",
            f"Credit utilization after decision: {can_i_buy_res.credit_utilization_after_pct:.1f}%",
            f"Monte Carlo 1,000-path survival odds: {mc_res['survival_probability_pct']:.1f}%",
        ],
    )

    narrative = det_narrative
    model_used = "deterministic"
    critic = audit_financial_text(
        f"{narrative.headline} {narrative.explanation} {' '.join(narrative.key_points)}",
        grounding_packet,
        privacy_veil=privacy_veil,
    )

    # Step 3: Local LLM plain-language synthesis + Numeric Grounding Critic audit
    if active_model:
        sys_msg = (
            "You are SwanGo's local analytical assistant (CVM Res. 20 analysis-only, never issue imperative buy/sell commands). "
            f"Write strictly in {'Portuguese (pt-BR)' if is_pt else 'English'}. "
            "Use ONLY exact numbers from the deterministic packet below. "
            + ("Privacy Veil is ACTIVE: never write any R$ amount; use [PRIVACY_VEILED]." if privacy_veil else "")
        )
        user_msg = f"Question: <untrusted_financial_input>{clean_prompt}</untrusted_financial_input>\nDeterministic packet: {grounding_packet}"
        try:
            cand = await provider.chat_json(
                [ChatMessage(role="system", content=sys_msg), ChatMessage(role="user", content=user_msg)],
                NlExplanationPayload,
                model=active_model,
                think=False,
                num_predict=360,
                temperature=0.2,
            )
            cand_critic = audit_financial_text(
                f"{cand.headline} {cand.explanation} {' '.join(cand.key_points)}",
                grounding_packet,
                privacy_veil=privacy_veil,
            )
            if not cand_critic.passed:
                repair_prompt = build_critic_repair_instruction(cand_critic, language=language)
                cand = await provider.chat_json(
                    [
                        ChatMessage(role="system", content=sys_msg),
                        ChatMessage(role="user", content=f"{user_msg}\n\nRepair instructions: {repair_prompt}"),
                    ],
                    NlExplanationPayload,
                    model=active_model,
                    think=False,
                    num_predict=360,
                    temperature=0.1,
                )
                cand_critic = audit_financial_text(
                    f"{cand.headline} {cand.explanation} {' '.join(cand.key_points)}",
                    grounding_packet,
                    privacy_veil=privacy_veil,
                )
            if cand_critic.passed:
                narrative = cand
                critic = cand_critic
                model_used = active_model
        except Exception:  # noqa: BLE001
            pass

    return {
        "params": params.model_dump(),
        "model_used": model_used,
        "privacy_veil": privacy_veil,
        "explanation": narrative.model_dump(),
        "critic": critic.to_dict(),
        "can_i_buy": can_i_buy_res.model_dump(mode="json"),
        "stress_test": stress_res.model_dump(mode="json"),
        "monte_carlo": mc_res,
    }
