"""Deterministic B3 Área do Investidor (XLSX/CSV), Bank OFX/CSV, and SINACOR PDF Brokerage Note importers."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from datetime import date, datetime
from typing import Any

from openpyxl import load_workbook
from pypdf import PdfReader

from src.etl.b3_cotahist_ingest import KNOWN_B3_ETFS
from src.models.schemas import (
    AssetClass,
    DataEngineeringPipelineRequest,
    DataEngineeringPipelineResponse,
    TradeRecordIn,
)


def _infer_asset_class(ticker: str) -> AssetClass:
    t = ticker.strip().upper()
    if t in KNOWN_B3_ETFS:
        return "ETF"
    if t.endswith(("34", "35", "32", "33")):
        return "BDR"
    if t.endswith("11"):
        return "FII"
    return "STOCK"


def _parse_brl_number(raw: Any) -> float:
    if isinstance(raw, (int, float)):
        return float(raw)
    text = str(raw or "").strip()
    if not text or text == "-":
        return 0.0
    text = text.replace("R$", "").replace(" ", "")
    if "," in text and "." in text:
        text = text.replace(".", "").replace(",", ".")
    elif "," in text:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return 0.0


def _parse_br_date(raw: Any) -> date:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    text = str(raw or "").strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(text[:10], fmt).date()
        except ValueError:
            continue
    return date.today()


def _extract_ticker(raw_product: str) -> str:
    text = str(raw_product or "").strip().upper()
    m = re.search(r"\b([A-Z]{4}(?:3|4|5|6|11|32|33|34|35))F?\b", text)
    if m:
        return m.group(1)
    return text.split("-")[0].strip().split(" ")[0][:12]


def parse_b3_investor_movements_csv(csv_text: str) -> list[TradeRecordIn]:
    """Parse B3 Área do Investidor 'Movimentação' CSV export into normalized trades & dividends."""
    sample = csv_text[:512]
    delimiter = ";" if sample.count(";") >= sample.count(",") else ","
    reader = csv.DictReader(io.StringIO(csv_text), delimiter=delimiter)
    records: list[TradeRecordIn] = []

    for row in reader:
        norm_row = {str(k).strip().lower(): v for k, v in row.items() if k}
        product = norm_row.get("produto") or norm_row.get("ativo") or norm_row.get("ticker") or ""
        if not product:
            continue
        ticker = _extract_ticker(product)
        if not ticker:
            continue

        mov = (norm_row.get("movimentação") or norm_row.get("movimentacao") or norm_row.get("tipo") or "").upper()
        direction = (norm_row.get("entrada/saída") or norm_row.get("entrada/saida") or "").upper()

        if "DIVIDEND" in mov or "RENDIMENTO" in mov:
            side = "DIVIDEND"
            trade_mode = "income"
        elif "JUROS" in mov or "JCP" in mov:
            side = "JCP"
            trade_mode = "income"
        elif "DEBITO" in direction or "DÉBITO" in direction or "VENDA" in mov:
            side = "SELL"
            trade_mode = "swing"
        else:
            side = "BUY"
            trade_mode = "swing"

        qty = _parse_brl_number(norm_row.get("quantidade") or norm_row.get("qtd") or 0)
        unit_price = _parse_brl_number(norm_row.get("preço unitário") or norm_row.get("preco unitario") or norm_row.get("preço") or 0)
        total = _parse_brl_number(norm_row.get("valor da operação") or norm_row.get("valor") or round(qty * unit_price, 2))
        if unit_price <= 0 and qty > 0 and total > 0:
            unit_price = round(total / qty, 4)
        exec_date = _parse_br_date(norm_row.get("data") or norm_row.get("data do negócio"))

        records.append(
            TradeRecordIn(
                ticker=ticker,
                asset_class=_infer_asset_class(ticker),
                side=side,  # type: ignore[arg-type]
                trade_mode=trade_mode,  # type: ignore[arg-type]
                quantity=qty,
                unit_price_brl=unit_price,
                fees_brl=0.0,
                executed_on=exec_date,
                source_type="b3_xlsx",
            )
        )
    return records


def parse_b3_investor_xlsx(file_bytes: bytes) -> list[TradeRecordIn]:
    """Parse an official B3 Área do Investidor `.xlsx` export into normalized `TradeRecordIn` items."""
    wb = load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return []

    headers = [str(c or "").strip() for c in rows[0]]
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=";")
    writer.writerow(headers)
    for row in rows[1:]:
        if any(row):
            writer.writerow(["" if v is None else str(v) for v in row])
    return parse_b3_investor_movements_csv(buf.getvalue())


def parse_bank_ofx_or_csv(text: str) -> list[dict[str, Any]]:
    """Parse Brazilian bank statements (CSV or OFX SGML/XML) into normalized cashflow entries."""
    trimmed = text.strip()
    entries: list[dict[str, Any]] = []

    if "<OFX>" in trimmed.upper() or "<STMTTRN>" in trimmed.upper():
        blocks = re.findall(r"<STMTTRN>([\s\S]*?)</STMTTRN>", trimmed, flags=re.IGNORECASE)
        if not blocks:
            # Handle SGML OFX without closing tags
            blocks = trimmed.split("<STMTTRN>")[1:]
        for blk in blocks:
            amt_m = re.search(r"<TRNAMT>\s*([-+]?[\d.,]+)", blk, flags=re.IGNORECASE)
            dt_m = re.search(r"<DTPOSTED>\s*(\d{8})", blk, flags=re.IGNORECASE)
            memo_m = re.search(r"<MEMO>\s*([^\r\n<]+)", blk, flags=re.IGNORECASE)
            if not amt_m:
                continue
            amount = _parse_brl_number(amt_m.group(1))
            dt_str = dt_m.group(1) if dt_m else date.today().strftime("%Y%m%d")
            occurred_on = datetime.strptime(dt_str, "%Y%m%d").date()
            desc = memo_m.group(1).strip() if memo_m else "Movimentação Bancária"
            entries.append(
                {
                    "entry_type": "income" if amount >= 0 else "expense",
                    "description": desc,
                    "amount_brl": round(abs(amount), 2),
                    "occurred_on": occurred_on.isoformat(),
                    "competence_month": occurred_on.strftime("%Y-%m"),
                    "source_type": "csv_ofx",
                }
            )
        return entries

    # CSV fallback
    delimiter = ";" if trimmed[:512].count(";") >= trimmed[:512].count(",") else ","
    reader = csv.DictReader(io.StringIO(trimmed), delimiter=delimiter)
    for row in reader:
        norm = {str(k).strip().lower(): v for k, v in row.items() if k}
        amt = _parse_brl_number(norm.get("valor") or norm.get("amount") or norm.get("quantia") or 0)
        if amt == 0:
            continue
        dt = _parse_br_date(norm.get("data") or norm.get("date"))
        desc = str(norm.get("descrição") or norm.get("descricao") or norm.get("historico") or norm.get("description") or "Lançamento").strip()
        entries.append(
            {
                "entry_type": "income" if amt > 0 else "expense",
                "description": desc,
                "amount_brl": round(abs(amt), 2),
                "occurred_on": dt.isoformat(),
                "competence_month": dt.strftime("%Y-%m"),
                "source_type": "csv_ofx",
            }
        )
    return entries


def parse_sinacor_text_deterministic(raw_text: str) -> list[TradeRecordIn]:
    """Extract B3 trades from SINACOR-formatted brokerage note text without calling an LLM."""
    date_match = re.search(r"Data\s+preg[aã]o\s*:?\s*(\d{2}/\d{2}/\d{4})", raw_text, flags=re.IGNORECASE)
    trade_date = _parse_br_date(date_match.group(1)) if date_match else date.today()

    # Typical SINACOR line: 1-BOVESPA C VISTA WEGE3 ON NM 100 54,20 5.420,00 D
    pattern = re.compile(
        r"\b([CV])\s+(?:VISTA|FRACIONARIO|OPCOES)?\s*([A-Z]{4}(?:3|4|5|6|11|32|33|34|35))F?\b.*?(\d[\d.]*)\s+(\d[\d.]*,\d{2})\s+(\d[\d.]*,\d{2})",
        flags=re.IGNORECASE,
    )
    trades: list[TradeRecordIn] = []
    for match in pattern.finditer(raw_text):
        side_raw, ticker, qty_raw, price_raw, _ = match.groups()
        side = "BUY" if side_raw.upper() == "C" else "SELL"
        qty = _parse_brl_number(qty_raw)
        unit_price = _parse_brl_number(price_raw)
        t_clean = ticker.upper()
        trades.append(
            TradeRecordIn(
                ticker=t_clean,
                asset_class=_infer_asset_class(t_clean),
                side=side,  # type: ignore[arg-type]
                trade_mode="swing",
                quantity=qty,
                unit_price_brl=unit_price,
                fees_brl=0.0,
                executed_on=trade_date,
                source_type="nota_pdf",
            )
        )
    return trades


async def extract_sinacor_pdf_trades(pdf_bytes: bytes, *, allow_vision_fallback: bool = True) -> list[TradeRecordIn]:
    """Extract trades from a Brazilian brokerage note PDF: deterministic SINACOR regex first, local CLIP Vision OCR fallback for scanned PDFs."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    extracted_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    trades = parse_sinacor_text_deterministic(extracted_text)
    if trades or not allow_vision_fallback:
        return trades
    try:
        from src.ai.vision_ocr import extract_sinacor_via_vision

        ocr_trades, _notes, _model = await extract_sinacor_via_vision(pdf_bytes, is_pdf=True)
        return ocr_trades
    except Exception:  # noqa: BLE001
        return []


def parse_us_brokerage_csv(csv_text: str, ptax_usd_brl: float = 5.5) -> list[TradeRecordIn]:
    """Parse Avenue, Nomad, or Interactive Brokers (IBKR) US trade CSV exports into BRL-normalized US_STOCK trades."""
    sample = csv_text[:512]
    delimiter = ";" if sample.count(";") >= sample.count(",") else ","
    reader = csv.DictReader(io.StringIO(csv_text), delimiter=delimiter)
    fx = ptax_usd_brl if ptax_usd_brl > 0 else 5.5
    trades: list[TradeRecordIn] = []

    for row in reader:
        norm = {str(k).strip().lower(): v for k, v in row.items() if k}
        symbol_raw = (
            norm.get("symbol")
            or norm.get("ticker")
            or norm.get("ativo")
            or norm.get("instrument")
            or norm.get("code")
            or ""
        )
        symbol = re.sub(r"[^A-Z0-9.\-]", "", str(symbol_raw).strip().upper())
        if not symbol or len(symbol) > 10:
            continue

        action_raw = (
            norm.get("action")
            or norm.get("side")
            or norm.get("type")
            or norm.get("operação")
            or norm.get("operacao")
            or norm.get("tipo")
            or ""
        ).upper()
        if "DIV" in action_raw:
            side = "DIVIDEND"
            trade_mode = "income"
        elif any(k in action_raw for k in ("SELL", "VENDA", "SLD")):
            side = "SELL"
            trade_mode = "swing"
        elif any(k in action_raw for k in ("BUY", "COMPRA", "BOT")):
            side = "BUY"
            trade_mode = "swing"
        else:
            qty_probe = _parse_brl_number(norm.get("quantity") or norm.get("qty") or norm.get("quantidade") or 0)
            side = "SELL" if qty_probe < 0 else "BUY"
            trade_mode = "swing"

        qty = abs(_parse_brl_number(norm.get("quantity") or norm.get("qty") or norm.get("shares") or norm.get("quantidade") or 0))
        price_usd = abs(_parse_brl_number(norm.get("price") or norm.get("trade price") or norm.get("unit price") or norm.get("preço") or norm.get("preco") or 0))
        fees_usd = abs(_parse_brl_number(norm.get("commission") or norm.get("fee") or norm.get("fees") or norm.get("corretagem") or 0))
        currency = str(norm.get("currency") or norm.get("moeda") or "USD").strip().upper()
        multiplier = 1.0 if currency == "BRL" else fx

        if qty <= 0 and side != "DIVIDEND":
            continue
        exec_date = _parse_br_date(
            norm.get("date")
            or norm.get("trade date")
            or norm.get("date/time")
            or norm.get("data")
        )
        trades.append(
            TradeRecordIn(
                ticker=symbol,
                asset_class="US_STOCK",
                side=side,  # type: ignore[arg-type]
                trade_mode=trade_mode,  # type: ignore[arg-type]
                quantity=round(qty, 6),
                unit_price_brl=round(price_usd * multiplier, 4),
                fees_brl=round(fees_usd * multiplier, 4),
                executed_on=exec_date,
                source_type="us_broker_csv",
            )
        )
    return trades


_INSTALLMENT_RE = re.compile(r"(?:parc(?:ela)?\s*)?\b(\d{1,2})\s*/\s*(\d{1,2})\b", re.IGNORECASE)


def run_data_engineering_pipeline(
    req: DataEngineeringPipelineRequest,
) -> DataEngineeringPipelineResponse:
    """Execute $0.00 deterministic Bronze -> Silver -> Gold financial data engineering pipeline."""
    raw_entries = req.entries
    cf = req.cashflow

    raw_canonical = json.dumps(
        [e.model_dump(mode="json") for e in raw_entries],
        sort_keys=True,
        ensure_ascii=False,
    )
    bronze_checksum = hashlib.sha256(raw_canonical.encode("utf-8")).hexdigest()
    sources = sorted({e.source_type for e in raw_entries}) or ["manual"]

    seen_fingerprints: set[str] = set()
    valid_entries = []
    dedup_dropped = 0
    installments_detected: list[tuple[float, int]] = []

    for e in raw_entries:
        fp = f"{e.occurred_on}|{e.entry_type}|{round(e.amount_brl, 2)}|{e.description.strip().lower()}"
        if fp in seen_fingerprints:
            dedup_dropped += 1
            continue
        seen_fingerprints.add(fp)
        valid_entries.append(e)

        m = _INSTALLMENT_RE.search(e.description)
        if m and e.entry_type == "expense":
            curr_k, total_n = int(m.group(1)), int(m.group(2))
            if 1 <= curr_k <= total_n <= 48:
                installments_detected.append((e.amount_brl, max(0, total_n - curr_k)))

    cat_totals: dict[str, list[float]] = {}
    cat_essential: dict[str, bool] = {}
    for e in valid_entries:
        if e.entry_type == "expense":
            cat_totals.setdefault(e.category, []).append(e.amount_brl)
            cat_essential[e.category] = e.is_essential

    anomalies = []
    for e in valid_entries:
        if e.entry_type != "expense":
            continue
        vals = cat_totals.get(e.category, [])
        avg = (sum(vals) / len(vals)) if vals else e.amount_brl
        if len(vals) >= 2 and e.amount_brl > avg * 2.2:
            anomalies.append(
                {
                    "description": e.description,
                    "category": e.category,
                    "amount_brl": round(e.amount_brl, 2),
                    "category_avg_brl": round(avg, 2),
                    "reason": f"Despesa {e.amount_brl / avg:.1f}x acima da média da categoria '{e.category}'.",
                }
            )

    quality_score = max(
        50,
        min(
            100,
            100 - (dedup_dropped * 4) - (len(anomalies) * 5),
        ),
    )

    total_expenses = sum(sum(v) for v in cat_totals.values()) or 1.0
    category_breakdown = [
        {
            "category": cat,
            "total_brl": round(sum(vals), 2),
            "share_pct": round((sum(vals) / total_expenses) * 100.0, 1),
            "is_essential": cat_essential.get(cat, True),
        }
        for cat, vals in sorted(cat_totals.items(), key=lambda kv: sum(kv[1]), reverse=True)
    ]

    income = max(cf.monthly_income_brl, 1.0)
    base_committed = (
        cf.monthly_essential_expenses_brl
        + cf.monthly_lifestyle_expenses_brl
        + cf.monthly_existing_installments_brl
    )
    dti_pct = round((base_committed / income) * 100.0, 1)
    credit_limit = max(cf.credit_card_limit_brl, 1.0)
    credit_util_pct = round((cf.credit_card_used_brl / credit_limit) * 100.0, 1)

    if cf.has_revolving_debt or dti_pct > 85.0 or credit_util_pct > 75.0:
        overall_light = "RED"
    elif dti_pct > 70.0 or credit_util_pct > 50.0:
        overall_light = "YELLOW"
    else:
        overall_light = "GREEN"

    monthly_runway = []
    running_cash = max(0.0, cf.available_checking_cash_brl)
    for offset in range(1, 13):
        extra_inst = sum(amt for amt, rem in installments_detected if rem >= offset)
        committed_inst = round(
            max(0.0, cf.monthly_existing_installments_brl * max(0.0, 1.0 - (offset - 1) * 0.12))
            + extra_inst,
            2,
        )
        monthly_surplus = round(
            cf.monthly_income_brl
            - cf.monthly_essential_expenses_brl
            - cf.monthly_lifestyle_expenses_brl
            - committed_inst,
            2,
        )
        running_cash = round(max(0.0, running_cash + monthly_surplus), 2)
        released_credit = min(cf.credit_card_used_brl, offset * max(250.0, cf.credit_card_used_brl / 8.0))
        avail_credit = round(max(0.0, cf.credit_card_limit_brl - (cf.credit_card_used_brl - released_credit)), 2)
        light = "GREEN" if monthly_surplus > 0 and not cf.has_revolving_debt else ("YELLOW" if running_cash > 0 else "RED")
        monthly_runway.append(
            {
                "month_offset": offset,
                "month_label": f"M+{offset}",
                "committed_installments_brl": committed_inst,
                "projected_free_cash_brl": running_cash,
                "available_credit_brl": avail_credit,
                "traffic_light": light,
            }
        )

    return DataEngineeringPipelineResponse(
        bronze={
            "raw_records_count": len(raw_entries),
            "source_checksum_sha256": bronze_checksum,
            "ingested_sources": sources,
        },
        silver={
            "valid_records_count": len(valid_entries),
            "deduplicated_dropped_count": dedup_dropped,
            "installments_detected_count": len(installments_detected),
            "anomalies": anomalies,
            "data_quality_score": quality_score,
        },
        gold={
            "monthly_runway_12m": monthly_runway,
            "category_breakdown": category_breakdown,
            "finance_traffic_light": overall_light,
            "debt_to_income_pct": dti_pct,
            "credit_utilization_pct": credit_util_pct,
        },
    )

