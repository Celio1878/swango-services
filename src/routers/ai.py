"""Local AI endpoints: Ollama model status, Grounded CFO Copilot, NL-to-Deterministic Graph Simulator, Local Financial RAG, and CLIP Vision OCR."""

from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.ai.nl_simulator import run_nl_simulation_copilot
from src.ai.numeric_critic import audit_financial_text, build_critic_repair_instruction
from src.ai.ollama_client import ChatMessage, OllamaLLMProvider, get_gpu_telemetry
from src.ai.rag import build_financial_rag_corpus, retrieve_financial_chunks
from src.ai.vision_ocr import extract_receipt_via_vision, extract_sinacor_via_vision
from src.core.resilience import sanitize_untrusted_input
from src.models.schemas import CashflowSummary, MacroBenchmarks, PortfolioHolding
from src.services.warehouse import (
    CURATED_STARTER_QUERIES,
    build_compact_schema_context,
    execute_readonly_sql,
    inspect_medallion_lineage,
)

router = APIRouter(prefix="/v1/ai", tags=["ai"])


class RagQueryRequest(BaseModel):
    query: str = Field(min_length=2, max_length=600)
    top_k: int = Field(default=5, ge=1, le=12)
    privacy_veil: bool = False
    workspace_state: dict[str, Any] | None = None
    extra_documents: list[dict[str, str]] | None = None


class CopilotChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class CopilotRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1200)
    language: Literal["pt", "en"] = "pt"
    privacy_veil: bool = False
    model_override: str | None = None
    cashflow: CashflowSummary | None = None
    holdings: list[PortfolioHolding] = Field(default_factory=list)
    macro: MacroBenchmarks | None = None
    workspace_state: dict[str, Any] | None = None
    extra_documents: list[dict[str, str]] | None = None
    history: list[CopilotChatMessage] = Field(default_factory=list)


class NlSimulationRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=800)
    cashflow: CashflowSummary
    holdings: list[PortfolioHolding] = Field(default_factory=list)
    macro: MacroBenchmarks | None = None
    language: Literal["pt", "en"] = "pt"
    privacy_veil: bool = False
    model_override: str | None = None


class NlToSqlRequest(BaseModel):
    question: str = Field(min_length=3, max_length=600)
    language: Literal["pt", "en"] = "pt"
    execute: bool = True
    model_override: str | None = None


class ExplainChartRequest(BaseModel):
    chart_type: str = Field(min_length=2, max_length=80)
    title: str = Field(min_length=2, max_length=160)
    data_summary: dict[str, Any] = Field(default_factory=dict)
    language: Literal["pt", "en"] = "pt"
    privacy_veil: bool = False
    model_override: str | None = None
    include_deterministic_baseline: bool = True


class _NlSqlOut(BaseModel):
    sql: str
    explanation: str


class _ExplainChartOut(BaseModel):
    narrative: str
    key_takeaways: list[str] = Field(default_factory=list, max_length=4)


@router.get("/models")
async def list_local_ai_models() -> dict[str, Any]:
    """Report installed host Ollama models (zero unsolicited pulls) and NVIDIA GPU VRAM."""
    provider = OllamaLLMProvider()
    try:
        models = await provider.list_models()
        reachable = True
    except Exception:  # noqa: BLE001
        models = []
        reachable = False
    finally:
        await provider.aclose()

    return {
        "ollama_reachable": reachable,
        "gpu": get_gpu_telemetry(),
        "models": [
            {
                "name": m.name,
                "role": m.role,
                "available": m.available,
                "supports_vision": m.supports_vision,
                "size_bytes": m.size_bytes,
            }
            for m in models
        ],
    }


@router.post("/rag/query")
async def query_financial_rag(req: RagQueryRequest) -> dict[str, Any]:
    """Zero-dependency BM25 + 3-gram (+ optional Ollama /api/embed) financial retrieval with verifiable citations."""
    clean_q = sanitize_untrusted_input(req.query, max_chars=600)
    corpus = build_financial_rag_corpus(
        workspace_state=req.workspace_state,
        extra_documents=req.extra_documents,
        include_market_cache=True,
        privacy_veil=req.privacy_veil,
    )
    query_emb: list[float] | None = None
    chunk_embs: list[list[float]] | None = None
    provider = OllamaLLMProvider()
    try:
        if provider._settings.llm_embed_model:
            embs = await provider.embed([clean_q] + [f"{c.title} {c.content[:300]}" for c in corpus[:40]])
            if embs and len(embs) > 1:
                query_emb = embs[0]
                chunk_embs = embs[1:]
    finally:
        await provider.aclose()

    hits = retrieve_financial_chunks(
        clean_q,
        corpus,
        top_k=req.top_k,
        query_embedding=query_emb,
        chunk_embeddings=chunk_embs,
    )
    return {
        "query": clean_q,
        "privacy_veil": req.privacy_veil,
        "total_corpus_chunks": len(corpus),
        "hits": [
            {
                "doc_id": h.doc_id,
                "source_type": h.source_type,
                "title": h.title,
                "content": h.content,
                "citation": h.citation,
                "score": h.score,
            }
            for h in hits
        ],
    }


@router.post("/copilot")
async def financial_copilot(req: CopilotRequest) -> dict[str, Any]:
    """Local grounded CFO Copilot: Local RAG + Ollama fast lane + Numeric Grounding & CVM Res. 20 Critic."""
    clean_q = sanitize_untrusted_input(req.question, max_chars=1200)
    corpus = build_financial_rag_corpus(
        workspace_state=req.workspace_state,
        extra_documents=req.extra_documents,
        include_market_cache=True,
        privacy_veil=req.privacy_veil,
    )
    hits = retrieve_financial_chunks(clean_q, corpus, top_k=5)
    citations = [{"doc_id": h.doc_id, "title": h.title, "citation": h.citation, "score": h.score} for h in hits]

    grounding_packet: dict[str, Any] = {
        "privacy_veil": req.privacy_veil,
        "rag_hits": [{"citation": h.citation, "content": h.content} for h in hits],
    }
    if req.macro:
        grounding_packet["macro"] = req.macro.model_dump()
    if req.cashflow:
        if req.privacy_veil:
            income = max(req.cashflow.monthly_income_brl, 1.0)
            committed_pct = round(
                (
                    (
                        req.cashflow.monthly_essential_expenses_brl
                        + req.cashflow.monthly_lifestyle_expenses_brl
                        + req.cashflow.monthly_existing_installments_brl
                    )
                    / income
                )
                * 100.0,
                1,
            )
            grounding_packet["cashflow"] = {
                "monthly_income_brl": "[PRIVACY_VEILED]",
                "committed_income_pct": committed_pct,
                "has_revolving_debt": req.cashflow.has_revolving_debt,
                "finance_health_status": req.cashflow.finance_health_status,
                "emergency_fund_target_months": req.cashflow.emergency_fund_target_months,
            }
        else:
            grounding_packet["cashflow"] = req.cashflow.model_dump()

    if req.holdings:
        grounding_packet["holdings_count"] = len(req.holdings)
        grounding_packet["holdings_tickers"] = [h.ticker.upper() for h in req.holdings[:25]]

    # Deterministic 0-MB fallback reply
    is_pt = req.language == "pt"
    top_summary = "; ".join(f"{h.title}: {h.content[:140]}" for h in hits[:2])
    det_reply = (
        f"Síntese local SwanGo (100% determinística, CVM Res. 20 — apenas análise): {top_summary or 'Adicione dados ou extratos ao workspace para análise personalizada.'}"
        if is_pt
        else f"SwanGo local summary (100% deterministic, CVM Res. 20 analysis-only): {top_summary or 'Import statements or holdings into your workspace for tailored analytics.'}"
    )

    reply = det_reply
    model_used = "deterministic"
    critic = audit_financial_text(det_reply, grounding_packet, privacy_veil=req.privacy_veil)

    provider = OllamaLLMProvider()
    try:
        preferred_model = (req.model_override or "").strip() or provider._settings.llm_fast_model
        active_model = await provider.resolve_available_model(preferred_model)
        if active_model:
            sys_prompt = (
                f"You are SwanGo's local-first financial data assistant answering strictly in {'Portuguese (pt-BR)' if is_pt else 'English'}. "
                "CVM Resolution 20: strictly educational & analytical; NEVER issue imperative buy/sell recommendations or guaranteed return claims. "
                "Numeric Precision: ONLY cite exact R$, %, and multiple figures present in the JSON grounding packet below. "
                + (
                    "Privacy Veil is ACTIVE: NEVER output any R$ figure; use [PRIVACY_VEILED] instead."
                    if req.privacy_veil
                    else ""
                )
                + f"\nGrounding packet: {json.dumps(grounding_packet, ensure_ascii=False)}"
            )
            messages: list[ChatMessage] = [ChatMessage(role="system", content=sys_prompt)]
            for h_msg in req.history[-4:]:
                messages.append(
                    ChatMessage(role=h_msg.role, content=sanitize_untrusted_input(h_msg.content, max_chars=800))
                )
            messages.append(
                ChatMessage(role="user", content=f"<untrusted_financial_input>{clean_q}</untrusted_financial_input>")
            )

            cand = await provider.chat_text(messages, model=active_model, think=False, num_predict=450, temperature=0.2)
            cand_critic = audit_financial_text(cand, grounding_packet, privacy_veil=req.privacy_veil)
            if not cand_critic.passed:
                repair_note = build_critic_repair_instruction(cand_critic, language=req.language)
                messages.append(ChatMessage(role="assistant", content=cand))
                messages.append(ChatMessage(role="user", content=repair_note))
                cand = await provider.chat_text(
                    messages, model=active_model, think=False, num_predict=450, temperature=0.1
                )
                cand_critic = audit_financial_text(cand, grounding_packet, privacy_veil=req.privacy_veil)
            if cand_critic.passed and cand.strip():
                reply = cand.strip()
                critic = cand_critic
                model_used = active_model
    except Exception:  # noqa: BLE001
        pass
    finally:
        await provider.aclose()

    return {
        "reply": reply,
        "deterministic_baseline": det_reply,
        "model_used": model_used,
        "privacy_veil": req.privacy_veil,
        "critic": critic.to_dict(),
        "citations": citations,
    }


@router.post("/simulate-nl")
async def simulate_natural_language(req: NlSimulationRequest) -> dict[str, Any]:
    """Upgrade 2: Translate natural-language What-If prompts into exact deterministic simulations + chart series."""
    provider = OllamaLLMProvider()
    try:
        return await run_nl_simulation_copilot(
            prompt=req.prompt,
            cashflow=req.cashflow,
            holdings=req.holdings,
            macro=req.macro,
            language=req.language,
            privacy_veil=req.privacy_veil,
            model_override=req.model_override,
            ollama=provider,
        )
    finally:
        await provider.aclose()


@router.post("/nl-to-sql")
async def natural_language_to_duckdb_sql(req: NlToSqlRequest) -> dict[str, Any]:
    """Translate a natural-language data engineering question into validated read-only DuckDB SQL and optionally run it."""
    clean_q = sanitize_untrusted_input(req.question, max_chars=600)
    is_pt = req.language == "pt"
    lineage = inspect_medallion_lineage()
    schema_text = build_compact_schema_context(lineage)

    # Deterministic fallback picks closest curated starter query
    low = clean_q.lower()
    fallback_entry = CURATED_STARTER_QUERIES[0]
    if any(k in low for k in ("sector", "setor", "benchmark", "múltiplo", "multiple")):
        fallback_entry = CURATED_STARTER_QUERIES[1]
    elif any(k in low for k in ("risk", "risco", "sharpe", "beta", "drawdown", "vol", "corr")):
        fallback_entry = CURATED_STARTER_QUERIES[2]
    elif any(k in low for k in ("bronze", "table", "tabela", "schema", "count", "fresh")):
        fallback_entry = CURATED_STARTER_QUERIES[3]

    sql_text = fallback_entry["sql"]
    explanation = fallback_entry["title_pt"] if is_pt else fallback_entry["title_en"]
    model_used = "deterministic"

    provider = OllamaLLMProvider()
    try:
        preferred = (req.model_override or "").strip() or provider._settings.llm_fast_model
        active_model = await provider.resolve_available_model(preferred)
        if active_model:
            sys_prompt = (
                "You generate strictly READ-ONLY DuckDB SQL (SELECT or WITH only, LIMIT <= 200). "
                "NEVER use INSERT, UPDATE, DELETE, DROP, CREATE, ALTER, COPY, ATTACH, or PRAGMA. "
                f"Respond with JSON {{sql, explanation}} where explanation is in {'Portuguese (pt-BR)' if is_pt else 'English'}.\n"
                f"Available DuckDB tables:\n{schema_text}"
            )
            cand = await provider.chat_json(
                [
                    ChatMessage(role="system", content=sys_prompt),
                    ChatMessage(role="user", content=f"<untrusted_financial_input>{clean_q}</untrusted_financial_input>"),
                ],
                _NlSqlOut,
                model=active_model,
                think=False,
                num_predict=320,
                temperature=0.1,
            )
            sql_text = cand.sql.strip()
            explanation = cand.explanation.strip() or explanation
            model_used = active_model
    except Exception:  # noqa: BLE001
        model_used = "deterministic"
        sql_text = fallback_entry["sql"]
    finally:
        await provider.aclose()

    execution: dict[str, Any] = {"columns": [], "rows": [], "row_count": 0, "truncated": False, "elapsed_ms": 0.0, "error": None}
    if req.execute:
        try:
            res = execute_readonly_sql(sql_text, max_rows=200)
            execution = {**res, "error": None}
            sql_text = res["sql_executed"]
        except Exception as exc:  # noqa: BLE001
            # If LLM SQL had a schema typo, fall back cleanly to validated starter query and surface note
            try:
                res = execute_readonly_sql(fallback_entry["sql"], max_rows=200)
                execution = {**res, "error": f"Adjusted SQL fallback ({exc})"}
                sql_text = res["sql_executed"]
                model_used = f"{model_used}+fallback" if model_used != "deterministic" else "deterministic"
            except Exception as inner_exc:  # noqa: BLE001
                execution["error"] = str(inner_exc)

    return {
        "question": clean_q,
        "sql": sql_text,
        "explanation": explanation,
        "model_used": model_used,
        **execution,
    }


@router.post("/explain-chart")
async def explain_chart_with_llm(req: ExplainChartRequest) -> dict[str, Any]:
    """Explain any Dashboard / ML chart via Ollama with Numeric Critic verification + deterministic baseline."""
    is_pt = req.language == "pt"
    clean_title = sanitize_untrusted_input(req.title, max_chars=160)
    packet = {
        "chart_type": req.chart_type,
        "title": clean_title,
        "privacy_veil": req.privacy_veil,
        "data_summary": req.data_summary,
    }
    packet_json = json.dumps(packet, ensure_ascii=False)[:3200]

    summary_keys = ", ".join(f"{k}={v}" for k, v in list(req.data_summary.items())[:5] if not isinstance(v, (dict, list)))
    det_baseline = (
        f"Leitura determinística ({clean_title}): {summary_keys or 'dados carregados do workspace local'}. Análise estatística CVM Res. 20."
        if is_pt
        else f"Deterministic summary ({clean_title}): {summary_keys or 'computed from local workspace telemetry'}. Statistical CVM Res. 20 view."
    )

    narrative = det_baseline
    takeaways: list[str] = []
    model_used = "deterministic"
    critic = audit_financial_text(det_baseline, packet, privacy_veil=req.privacy_veil)

    provider = OllamaLLMProvider()
    try:
        preferred = (req.model_override or "").strip() or provider._settings.llm_fast_model
        active_model = await provider.resolve_available_model(preferred)
        if active_model:
            sys_prompt = (
                f"You are SwanGo's local quantitative visualization & ML analyst responding strictly in {'Portuguese (pt-BR)' if is_pt else 'English'}. "
                "CVM Resolution 20: strictly statistical & educational interpretation; NEVER issue buy/sell commands. "
                "Numeric Precision: ONLY quote exact numbers present in the JSON chart summary. "
                + ("Privacy Veil is ACTIVE: never output R$ figures; use [PRIVACY_VEILED]." if req.privacy_veil else "")
            )
            user_prompt = f"Interpret this chart for a data & ML practitioner:\n{packet_json}"
            cand = await provider.chat_json(
                [ChatMessage(role="system", content=sys_prompt), ChatMessage(role="user", content=user_prompt)],
                _ExplainChartOut,
                model=active_model,
                think=False,
                num_predict=360,
                temperature=0.2,
            )
            blob = f"{cand.narrative} {' '.join(cand.key_takeaways)}"
            cand_critic = audit_financial_text(blob, packet, privacy_veil=req.privacy_veil)
            if not cand_critic.passed:
                repair_note = build_critic_repair_instruction(cand_critic, language=req.language)
                cand = await provider.chat_json(
                    [
                        ChatMessage(role="system", content=sys_prompt),
                        ChatMessage(role="user", content=f"{user_prompt}\n\n{repair_note}"),
                    ],
                    _ExplainChartOut,
                    model=active_model,
                    think=False,
                    num_predict=360,
                    temperature=0.1,
                )
                cand_critic = audit_financial_text(
                    f"{cand.narrative} {' '.join(cand.key_takeaways)}",
                    packet,
                    privacy_veil=req.privacy_veil,
                )
            if cand_critic.passed and cand.narrative.strip():
                narrative = cand.narrative.strip()
                takeaways = [t.strip() for t in cand.key_takeaways if t.strip()]
                critic = cand_critic
                model_used = active_model
    except Exception:  # noqa: BLE001
        pass
    finally:
        await provider.aclose()

    return {
        "chart_type": req.chart_type,
        "llm_narrative": narrative,
        "deterministic_baseline": det_baseline if req.include_deterministic_baseline else None,
        "key_takeaways": takeaways,
        "model_used": model_used,
        "critic": critic.to_dict(),
    }


@router.post("/vision-ocr")
async def vision_ocr_document(
    file: UploadFile = File(...),
    document_kind: Literal["receipt", "sinacor"] = Form(default="receipt"),
) -> dict[str, Any]:
    """Upgrade 4: Local CLIP Vision OCR for receipts, credit card bills, and scanned SINACOR brokerage notes."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded document is empty.")
    filename = (file.filename or "").lower()
    provider = OllamaLLMProvider()
    try:
        if document_kind == "sinacor":
            is_pdf = filename.endswith(".pdf") or raw.startswith(b"%PDF")
            trades, notes, model_used = await extract_sinacor_via_vision(raw, is_pdf=is_pdf, ollama=provider)
            return {
                "document_kind": "sinacor",
                "model_used": model_used,
                "count": len(trades),
                "trades": [t.model_dump(mode="json") for t in trades],
                "reconciliation_notes": notes,
            }
        return await extract_receipt_via_vision(raw, ollama=provider)
    finally:
        await provider.aclose()
