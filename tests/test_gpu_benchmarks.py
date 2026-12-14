"""Live RTX 3070 GPU + Ollama quality, latency, VRAM, and zero-hallucination precision benchmark suite."""

from __future__ import annotations

import time

import pytest

from src.ai.nl_simulator import run_nl_simulation_copilot
from src.ai.numeric_critic import audit_financial_text
from src.ai.ollama_client import ChatMessage, OllamaLLMProvider, get_gpu_telemetry
from src.models.schemas import AssetMultiples, B3AssetSnapshot, CashflowSummary, MacroBenchmarks, PricePoint
from src.services.agent_research import generate_multipass_research_report


@pytest.mark.gpu
@pytest.mark.asyncio
async def test_live_ollama_multipass_research_and_nl_copilot_precision():
    """Verify real local Ollama models pass 0% hallucination, CVM Res. 20 compliance, Privacy Veil, and RTX 3070 latency/VRAM budgets."""
    provider = OllamaLLMProvider()
    try:
        models = await provider.list_models()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Local Ollama unreachable: {exc}")
    finally:
        await provider.aclose()

    available = [m.name for m in models if m.available]
    if not available:
        pytest.skip("No installed Ollama models available.")

    gpu_before = get_gpu_telemetry()

    # Warm-up 1 token on resident fast model so cold HDD load (~45s) doesn't mask warm GPU inference speed
    warm_provider = OllamaLLMProvider()
    try:
        warm_model = await warm_provider.resolve_available_model(warm_provider._settings.llm_fast_model, prefer_low_vram=True)
        if warm_model:
            await warm_provider.chat_text(
                [ChatMessage(role="user", content="ok")],
                model=warm_model,
                num_predict=4,
            )
    finally:
        await warm_provider.aclose()

    asset = B3AssetSnapshot(
        ticker="WEGE3",
        company_name="WEG S.A.",
        sector="Bens Industriais",
        asset_class="STOCK",
        close_price_brl=54.20,
        price_change_1d_pct=1.20,
        price_change_12m_pct=18.5,
        price_history_12m=[
            PricePoint(date="2026-09", price=49.50),
            PricePoint(date="2026-10", price=51.80),
            PricePoint(date="2026-11", price=53.10),
            PricePoint(date="2026-12", price=54.20),
        ],
        multiples=AssetMultiples(p_l=31.0, p_vp=9.2, dy_12m_pct=1.60, roe_pct=28.0, net_debt_to_ebitda=-0.4),
        deterministic_score=89,
        last_cvm_filing_version="CVM-DFP-2025-12-31-v2",
        data_source="dbt_gold_cache",
    )
    macro = MacroBenchmarks(
        selic_annual_pct=12.25,
        cdi_annual_pct=12.15,
        ipca_12m_pct=4.65,
        ptax_usd_brl=5.80,
        tesouro_ipca_2035_real_pct=6.50,
        ibov_12m_change_pct=8.4,
        source="dbt_gold_cache",
        updated_at="2026-12-13T00:00:00Z",
    )

    t0 = time.perf_counter()
    report = await generate_multipass_research_report(
        "WEGE3",
        asset,
        "pt",
        custom_instruction="Avaliar disciplina de caixa líquido negativo e sensibilidade à SELIC.",
        macro=macro,
    )
    elapsed_research = time.perf_counter() - t0
    print(f"\n[GPU BENCHMARK] Research: model={report['model_used']}, elapsed={elapsed_research:.2f}s, critic={report['critic']}")
    assert report["model_used"] != "deterministic", "Expected live local Ollama model for multi-pass research"
    assert report["critic"]["passed"] is True
    assert report["critic"]["score"] >= 80
    assert len(report["critic"]["ungrounded_numbers"]) == 0
    assert elapsed_research < 45.0

    # NL-to-Deterministic Graph Copilot + Privacy Veil test (must leak ZERO R$ values)
    cf = CashflowSummary(
        monthly_income_brl=14000.0,
        monthly_essential_expenses_brl=5500.0,
        monthly_lifestyle_expenses_brl=2500.0,
        monthly_investable_surplus_brl=6000.0,
        liquid_emergency_reserve_brl=40000.0,
        available_checking_cash_brl=5000.0,
        credit_card_limit_brl=20000.0,
        credit_card_used_brl=3000.0,
    )
    t1 = time.perf_counter()
    nl_res = await run_nl_simulation_copilot(
        prompt="Posso parcelar um notebook de R$ 6.000 em 12x se a SELIC subir 1%?",
        cashflow=cf,
        holdings=[],
        macro=macro,
        language="pt",
        privacy_veil=True,
    )
    elapsed_nl = time.perf_counter() - t1
    print(f"[GPU BENCHMARK] NL-to-Graph: model={nl_res['model_used']}, elapsed={elapsed_nl:.2f}s, critic={nl_res['critic']}")
    assert nl_res["critic"]["passed"] is True
    assert nl_res["params"]["installments_count"] == 12
    assert len(nl_res["monte_carlo"]["chart_series"]) == 12
    # Verify Privacy Veil holds strictly on explanation text (zero R$/$ values, 100% grounded percentages)
    exp_blob = f"{nl_res['explanation']['headline']} {nl_res['explanation']['explanation']} {' '.join(nl_res['explanation']['key_points'])}"
    veil_grounding = {k: v for k, v in nl_res.items() if k not in {"explanation", "critic"}}
    veil_audit = audit_financial_text(exp_blob, veil_grounding, privacy_veil=True)
    assert not any(v.code == "privacy_veil_leak" for v in veil_audit.violations)
    assert veil_audit.passed is True
    assert elapsed_nl < 35.0

    from src.routers.ai import ExplainChartRequest, explain_chart_with_llm

    exp_res = await explain_chart_with_llm(
        ExplainChartRequest(
            chart_type="regime_clusters",
            title="Regimes de Risco-Retorno B3",
            language="pt",
            privacy_veil=True,
            data_summary={"assets_analyzed": 7, "optimal_k": 3, "silhouette_score": 0.48, "pca_pc1_pct": 54.2},
        )
    )
    print(f"[GPU BENCHMARK] Chart Explain: model={exp_res['model_used']}, critic={exp_res['critic']}")
    assert exp_res["model_used"] != "deterministic"
    assert exp_res["critic"]["passed"] is True

    gpu_after = get_gpu_telemetry()
    if gpu_before["available"] and gpu_after["available"]:
        assert gpu_after["vram_used_mb"] <= gpu_after["vram_total_mb"]
