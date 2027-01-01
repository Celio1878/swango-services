"""Zero-dependency Multi-Document Local Financial RAG: BM25 + 3-gram + optional Ollama /api/embed boost."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from src.etl.market_feed import list_cached_assets_from_sqlite

_WORD_RE = re.compile(r"[a-z0-9\u00C0-\u024F]{2,}", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "not",
        "but",
        "you",
        "your",
        "into",
        "about",
        "que",
        "para",
        "com",
        "uma",
        "por",
        "mais",
        "como",
        "sobre",
        "dos",
        "das",
        "meu",
        "minha",
        "qual",
        "quais",
    }
)

ACADEMY_KNOWLEDGE_CHUNKS: tuple[dict[str, str], ...] = (
    {
        "doc_id": "academy:darf-6015",
        "source_type": "academy",
        "title": "DARF 6015 & Brazilian Capital Gains Rules",
        "citation": "SwanGo Academy · Receita Federal DARF 6015",
        "content": (
            "B3 swing trade stock sales up to R$ 20,000 per month are exempt from IR on gains. "
            "Above R$ 20,000, swing trade stocks, ETFs, and BDRs are taxed at 15%. "
            "Day trade and FIIs have no monthly exemption and are taxed at 20%. "
            "Domestic crypto sales up to R$ 35,000 per month are exempt; offshore crypto and US stocks follow Lei 14.754/2023 (15% annual filing). "
            "DARF 6015 minimum payment is R$ 10; amounts below R$ 10 carry forward. Loss carryforward is bucket-isolated (swing, day trade, FII)."
        ),
    },
    {
        "doc_id": "academy:cvm-res-20",
        "source_type": "academy",
        "title": "CVM Resolution 20 Analysis-Only Compliance",
        "citation": "SwanGo Compliance · CVM Res. 20",
        "content": (
            "SwanGo is strictly an educational, quantitative, and data-engineering decision-support platform. "
            "It never executes brokerage orders, never stores bank passwords, and never issues regulated buy/sell recommendations under CVM Resolution 20."
        ),
    },
    {
        "doc_id": "academy:budget-50-30-20",
        "source_type": "academy",
        "title": "50/30/20 Cashflow, Emergency Reserve & Credit Hygiene",
        "citation": "SwanGo Academy · Personal Cashflow Control",
        "content": (
            "Maintain an emergency reserve of at least 6 months of essential expenses in daily-liquidity CDI/Tesouro Selic assets before increasing variable-income risk. "
            "Avoid credit card revolving debt (rotativo), keep credit utilization below 50%, and evaluate cash PIX discounts against 1x-24x installments via CDI NPV."
        ),
    },
    {
        "doc_id": "academy:fii-and-stocks",
        "source_type": "academy",
        "title": "B3 Stocks, FIIs, P/VP, ROE & Macro SELIC Sensitivity",
        "citation": "SwanGo Academy · B3 Valuation",
        "content": (
            "Evaluate FIIs using P/VP (price to book NAV), 12-month dividend yield, vacancy rate, and CVM Res. 175 monthly reports. "
            "Evaluate B3 stocks via CVM DFP/ITR LTM ROE, net margin, Net Debt / EBITDA, and compare expected returns against risk-free SELIC/CDI and Tesouro IPCA+ real yields."
        ),
    },
    {
        "doc_id": "academy:tax-reform-lc214",
        "source_type": "academy",
        "title": "Brazilian Tax Reform (EC 132/2023 & LC 214/2025) — Household & PJ Impact",
        "citation": "SwanGo Tax Reform · LC 214/2025",
        "content": (
            "Brazil transitions from PIS/COFINS/IPI/ICMS/ISS to the dual VAT (CBS federal + IBS state/municipal) plus Imposto Seletivo (IS) between 2026 and 2033: "
            "2026 test rates (0.9% CBS, 0.1% IBS), 2027 full CBS replacing PIS/COFINS, 2029-2032 gradual ICMS/ISS phase-out, and 2033 full IVA Dual. "
            "Includes 0% Cesta Básica Nacional, 60% and 30% reduced brackets, CadÚnico Cashback on utilities and essential food, Split Payment cashflow retention, "
            "and Simples Nacional Por Dentro vs Por Fora credit-transfer choice."
        ),
    },
    {
        "doc_id": "academy:apuracao-cbs-sync",
        "source_type": "academy",
        "title": "Receita Federal Apuração Assistida CBS v2 Integration",
        "citation": "Receita Federal · docs.receitafederal.gov.br/apuracao-cbs",
        "content": (
            "SwanGo Desktop Orchestrator (127.0.0.1:8020) stores Receita Federal OAuth2 Client Credentials encrypted in its local OS Keyring/Fernet vault "
            "and executes the 4-step async apuracao-cbs v2 flow (POST /token -> POST /debitos|/creditos|/pcont|/rad -> GET /situacao/{ticket} -> GET /download/{ticket} -> "
            "unsigned GET urlAssinada) to summarize debits, credits, and net CBS directly into your personal or PJ cashflow."
        ),
    },
)


def tokenize(text: str) -> list[str]:
    return [tok for tok in _WORD_RE.findall((text or "").lower()) if tok not in _STOPWORDS]


def char_trigrams(text: str) -> set[str]:
    norm = re.sub(r"\s+", " ", (text or "").lower().strip())
    if len(norm) < 3:
        return {norm} if norm else set()
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def trigram_jaccard(a: str, b: str) -> float:
    ga = char_trigrams(a)
    gb = char_trigrams(b)
    if not ga or not gb:
        return 0.0
    union = len(ga | gb)
    return len(ga & gb) / union if union else 0.0


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(x * y for x, y in zip(vec_a, vec_b, strict=False))
    na = math.sqrt(sum(x * x for x in vec_a))
    nb = math.sqrt(sum(y * y for y in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    if not documents:
        return []
    q_tokens = tokenize(query)
    if not q_tokens:
        return [0.0 for _ in documents]

    doc_tokens = [tokenize(d) for d in documents]
    n_docs = len(doc_tokens)
    avgdl = sum(len(t) for t in doc_tokens) / max(1, n_docs)
    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        for tok in set(tokens):
            df[tok] += 1

    scores: list[float] = []
    for tokens in doc_tokens:
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for q in q_tokens:
            freq = tf.get(q, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * ((freq * (k1 + 1.0)) / max(1e-9, denom))
        scores.append(score)
    return scores


@dataclass(slots=True)
class FinancialRagChunk:
    doc_id: str
    source_type: str  # "market_gold" | "cashflow" | "portfolio" | "academy" | "document"
    title: str
    content: str
    citation: str
    score: float = 0.0


def _mask_brl(amount: float | int | None, privacy_veil: bool) -> str:
    if privacy_veil or amount is None:
        return "[PRIVACY_VEILED]"
    return f"R$ {float(amount):,.2f}"


def build_financial_rag_corpus(
    *,
    workspace_state: dict[str, Any] | None = None,
    extra_documents: list[dict[str, str]] | None = None,
    include_market_cache: bool = True,
    privacy_veil: bool = False,
) -> list[FinancialRagChunk]:
    """Assemble local RAG chunks from DuckDB/SQLite Gold market cache, workspace state, user docs, and Academy."""
    chunks: list[FinancialRagChunk] = [
        FinancialRagChunk(
            doc_id=item["doc_id"],
            source_type=item["source_type"],
            title=item["title"],
            content=item["content"],
            citation=item["citation"],
        )
        for item in ACADEMY_KNOWLEDGE_CHUNKS
    ]

    if include_market_cache:
        for asset in list_cached_assets_from_sqlite(limit=120):
            m = asset.multiples
            chunks.append(
                FinancialRagChunk(
                    doc_id=f"market:{asset.ticker}",
                    source_type="market_gold",
                    title=f"{asset.ticker} — {asset.company_name} ({asset.asset_class})",
                    citation=f"DuckDB Gold · {asset.last_cvm_filing_version or asset.data_source}",
                    content=(
                        f"{asset.ticker} ({asset.company_name}) sector {asset.sector} class {asset.asset_class}. "
                        f"Close R$ {asset.close_price_brl:.2f}, 12m change {asset.price_change_12m_pct:+.1f}%, "
                        f"DY 12m {m.dy_12m_pct:.2f}%, P/VP {m.p_vp or 0:.2f}x, ROE {m.roe_pct or 0:.1f}%, "
                        f"Net Debt/EBITDA {m.net_debt_to_ebitda or 0:.2f}x, score {asset.deterministic_score}/100."
                    ),
                )
            )

    ws = workspace_state or {}
    entries = ws.get("entries") or ws.get("cashflow_entries") or []
    if isinstance(entries, list):
        for idx, entry in enumerate(entries[:150]):
            if not isinstance(entry, dict):
                continue
            desc = str(entry.get("description") or "Lançamento")
            cat = str(entry.get("category") or "Geral")
            etype = str(entry.get("entry_type") or "expense")
            dt = str(entry.get("occurred_on") or entry.get("competence_month") or "")
            amt_str = _mask_brl(entry.get("amount_brl"), privacy_veil)
            chunks.append(
                FinancialRagChunk(
                    doc_id=f"cashflow:{idx}",
                    source_type="cashflow",
                    title=f"{etype.upper()} · {cat} · {desc[:48]}",
                    citation=f"Workspace Cashflow · {dt or 'local'}",
                    content=f"Date {dt}: {etype} in category {cat} — {desc} ({amt_str}).",
                )
            )

    holdings = ws.get("holdings") or ws.get("portfolio_holdings") or []
    if isinstance(holdings, list):
        for h in holdings[:100]:
            if not isinstance(h, dict):
                continue
            tk = str(h.get("ticker") or "").upper()
            if not tk:
                continue
            cls = str(h.get("asset_class") or "STOCK")
            sec = str(h.get("sector") or "Outros")
            qty = float(h.get("quantity") or 0)
            avg = float(h.get("avg_cost_brl") or 0)
            cur = float(h.get("current_price_brl") or avg)
            val_str = _mask_brl(qty * cur, privacy_veil)
            chunks.append(
                FinancialRagChunk(
                    doc_id=f"portfolio:{tk}",
                    source_type="portfolio",
                    title=f"Holding {tk} ({cls})",
                    citation=f"Workspace Portfolio · {tk}",
                    content=(
                        f"Portfolio position {tk} ({cls}, sector {sec}): "
                        f"qty {'[PRIVACY_VEILED]' if privacy_veil else f'{qty:g}'}, "
                        f"avg cost {_mask_brl(avg, privacy_veil)}, current {_mask_brl(cur, privacy_veil)}, "
                        f"position value {val_str}."
                    ),
                )
            )

    if extra_documents:
        for idx, doc in enumerate(extra_documents[:40]):
            title = str(doc.get("title") or f"Document {idx + 1}")
            body = str(doc.get("content") or "")[:1800]
            if not body.strip():
                continue
            chunks.append(
                FinancialRagChunk(
                    doc_id=f"doc:{idx}",
                    source_type="document",
                    title=title,
                    citation=str(doc.get("citation") or title),
                    content=body,
                )
            )

    return chunks


def retrieve_financial_chunks(
    query: str,
    chunks: list[FinancialRagChunk],
    *,
    top_k: int = 5,
    query_embedding: list[float] | None = None,
    chunk_embeddings: list[list[float]] | None = None,
) -> list[FinancialRagChunk]:
    """Rank financial RAG chunks using hybrid BM25 + 3-gram Jaccard (+ optional Ollama cosine boost)."""
    if not chunks:
        return []
    docs = [f"{c.title} {c.content}" for c in chunks]
    bm25 = _bm25_scores(query, docs)
    max_bm25 = max(bm25) if bm25 else 1.0
    if max_bm25 <= 0.0:
        max_bm25 = 1.0

    scored: list[FinancialRagChunk] = []
    for idx, chunk in enumerate(chunks):
        norm_bm25 = bm25[idx] / max_bm25
        tri = trigram_jaccard(query, docs[idx][:400])
        embed_bonus = 0.0
        if query_embedding and chunk_embeddings and idx < len(chunk_embeddings):
            embed_bonus = max(0.0, cosine_similarity(query_embedding, chunk_embeddings[idx])) * 0.35
        total = round(0.65 * norm_bm25 + 0.35 * tri + embed_bonus, 4)
        scored.append(
            FinancialRagChunk(
                doc_id=chunk.doc_id,
                source_type=chunk.source_type,
                title=chunk.title,
                content=chunk.content,
                citation=chunk.citation,
                score=total,
            )
        )

    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[: max(1, top_k)]
