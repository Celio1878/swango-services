"""Upgrade 4: Local CLIP Vision OCR (`qwen3.5-fast:9b`) for scanned SINACOR notes, receipts, and credit card PDFs."""

from __future__ import annotations

import base64
import io
import logging
from datetime import date
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, Field

from src.ai.ollama_client import ChatMessage, OllamaLLMProvider
from src.models.schemas import AssetClass, TradeRecordIn

logger = logging.getLogger("swango.ai.vision_ocr")


class OcrReceiptOut(BaseModel):
    merchant: str = "Estabelecimento"
    amount_brl: float = Field(default=0.0, ge=0.0)
    date_iso: str = Field(default_factory=lambda: date.today().isoformat())
    category: Literal[
        "Moradia",
        "Alimentação",
        "Transporte",
        "Saúde",
        "Assinaturas",
        "Lazer",
        "Educação",
        "Outros",
    ] = "Outros"
    is_essential: bool = True
    installments: int = Field(default=1, ge=1, le=24)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class OcrTradeItem(BaseModel):
    ticker: str
    side: Literal["BUY", "SELL"] = "BUY"
    quantity: float = Field(gt=0.0)
    unit_price_brl: float = Field(gt=0.0)
    total_brl: float | None = None
    fees_brl: float = Field(default=0.0, ge=0.0)


class OcrSinacorOut(BaseModel):
    trade_date: str = Field(default_factory=lambda: date.today().isoformat())
    trades: list[OcrTradeItem] = Field(default_factory=list)


def _infer_b3_class(ticker: str) -> AssetClass:
    t = ticker.strip().upper()
    if t.endswith(("32", "33", "34", "35", "39")):
        return "BDR"
    if t.endswith("11"):
        return "FII"
    return "STOCK"


def normalize_image_to_base64(image_bytes: bytes, *, max_dim: int = 1024) -> str:
    """Resize and JPEG-compress an image for fast local CLIP Vision OCR."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=82, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def render_pdf_pages_to_base64(pdf_bytes: bytes, *, max_pages: int = 2, max_dim: int = 1280) -> list[str]:
    """Render scanned PDF pages into resized JPEG base64 strings via pypdfium2 (zero cloud)."""
    import pypdfium2 as pdfium

    images_b64: list[str] = []
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        total = min(len(pdf), max_pages)
        for idx in range(total):
            page = pdf[idx]
            bitmap = page.render(scale=2.0)
            pil_img = bitmap.to_pil().convert("RGB")
            pil_img.thumbnail((max_dim, max_dim))
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=85, optimize=True)
            images_b64.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    finally:
        pdf.close()
    return images_b64


def reconcile_ocr_trades(ocr_result: OcrSinacorOut) -> tuple[list[TradeRecordIn], list[str]]:
    """Deterministically verify qty * unit_price ~= total and normalize dates/tickers."""
    notes: list[str] = []
    try:
        exec_date = date.fromisoformat(ocr_result.trade_date[:10])
    except ValueError:
        exec_date = date.today()
        notes.append("Trade date fell back to today due to ambiguous OCR date.")

    trades: list[TradeRecordIn] = []
    for item in ocr_result.trades:
        ticker = item.ticker.strip().upper().removesuffix("F")
        qty = float(item.quantity)
        unit_price = float(item.unit_price_brl)
        if item.total_brl and item.total_brl > 0 and qty > 0:
            computed = qty * unit_price
            diff = abs(computed - item.total_brl)
            if diff > max(1.0, item.total_brl * 0.03):
                unit_price = round(item.total_brl / qty, 4)
                notes.append(f"Reconciled {ticker} unit price from total/qty ({unit_price:.4f}).")
        trades.append(
            TradeRecordIn(
                ticker=ticker,
                asset_class=_infer_b3_class(ticker),
                side=item.side,
                trade_mode="swing",
                quantity=qty,
                unit_price_brl=round(unit_price, 4),
                fees_brl=round(float(item.fees_brl), 2),
                executed_on=exec_date,
                source_type="nota_pdf",
            )
        )
    return trades, notes


async def extract_receipt_via_vision(
    image_bytes: bytes,
    *,
    ollama: OllamaLLMProvider | None = None,
) -> dict[str, Any]:
    """Extract merchant, BRL total, date, and category from a receipt photo using local Ollama CLIP vision."""
    provider = ollama or OllamaLLMProvider()
    vision_model = await provider.resolve_available_model(provider._settings.llm_vision_model, require_vision=True)
    if not vision_model:
        return {
            "available": False,
            "model_used": None,
            "detail": "Local Ollama vision model unavailable. Install a vision-capable model (e.g. qwen3.5-fast:9b).",
            "receipt": None,
        }

    b64 = normalize_image_to_base64(image_bytes)
    result = await provider.chat_json(
        [
            ChatMessage(
                role="system",
                content=(
                    "Extract Brazilian receipt / cupom fiscal / invoice details strictly matching the JSON schema. "
                    "Convert BRL amounts to float (e.g., 149.90). Use ISO date YYYY-MM-DD."
                ),
            ),
            ChatMessage(
                role="user",
                content="Extract merchant, amount_brl, date_iso, category, is_essential, and installments from this document.",
                images=[b64],
            ),
        ],
        OcrReceiptOut,
        model=vision_model,
        think=False,
        num_predict=260,
        temperature=0.1,
    )
    return {
        "available": True,
        "model_used": vision_model,
        "receipt": result.model_dump(),
    }


async def extract_sinacor_via_vision(
    file_bytes: bytes,
    *,
    is_pdf: bool = True,
    ollama: OllamaLLMProvider | None = None,
) -> tuple[list[TradeRecordIn], list[str], str | None]:
    """Fallback local Vision OCR for scanned SINACOR brokerage notes when digital pypdf text extraction yields 0 trades."""
    provider = ollama or OllamaLLMProvider()
    vision_model = await provider.resolve_available_model(provider._settings.llm_vision_model, require_vision=True)
    if not vision_model:
        return [], ["Local Ollama vision model unavailable for scanned PDF fallback."], None

    pages_b64 = render_pdf_pages_to_base64(file_bytes) if is_pdf else [normalize_image_to_base64(file_bytes)]
    all_trades: list[TradeRecordIn] = []
    all_notes: list[str] = []

    for idx, b64 in enumerate(pages_b64, start=1):
        try:
            ocr = await provider.chat_json(
                [
                    ChatMessage(
                        role="system",
                        content=(
                            "Extract B3 brokerage note (SINACOR) trades into the exact JSON schema. "
                            "Map 'C' to BUY and 'V' to SELL. Return exact ticker, quantity, unit_price_brl, total_brl."
                        ),
                    ),
                    ChatMessage(
                        role="user",
                        content=f"Extract all B3 stock/FII/ETF/BDR trades from page {idx} of this brokerage note.",
                        images=[b64],
                    ),
                ],
                OcrSinacorOut,
                model=vision_model,
                think=False,
                num_predict=550,
                temperature=0.1,
            )
            page_trades, page_notes = reconcile_ocr_trades(ocr)
            all_trades.extend(page_trades)
            all_notes.extend(page_notes)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Vision OCR page %d failed: %s", idx, exc)
            all_notes.append(f"Vision OCR page {idx} skipped: {exc}")

    return all_trades, all_notes, vision_model
