"""Pure helpers for Receita Federal CBS payload normalization & loopback RTC probe."""

from __future__ import annotations

import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from src.models.tax_reform_schemas import CbsOperation, RtcHealthResponse

OP_PATHS: dict[CbsOperation, str] = {
    "debitos": "/debitos", "creditos": "/creditos", "pagamentos": "/pagamentos",
    "recolhimentos": "/recolhimentos", "pcont": "/pcont", "rad": "/rad",
}


def normalize_cnpj_base(raw: str) -> str:
    digits = re.sub(r"\D", "", raw or "")[:8]
    if len(digits) != 8:
        raise ValueError("CNPJ base must contain at least 8 digits.")
    return digits


def _sum_brl(items: Any, keys: tuple[str, ...]) -> float:
    if not isinstance(items, list):
        return 0.0
    total = 0.0
    for row in items:
        if isinstance(row, dict):
            for k in keys:
                val = row.get(k)
                if isinstance(val, (int, float)):
                    total += float(val)
    return round(total, 2)


def summarize_cbs_payload(op: CbsOperation, payload: Any) -> tuple[float, float, float, int]:
    rows = payload if isinstance(payload, list) else (
        payload.get("itens") or payload.get("registros") or payload.get("dados") or []
        if isinstance(payload, dict) else []
    )
    debits = _sum_brl(rows, ("valorDebito", "vCBS", "valorCbs", "valorTotal", "valor")) if op != "creditos" else 0.0
    credits = _sum_brl(rows, ("valorCredito", "valorApropriado", "vCBS", "valorCbs", "valor")) if op == "creditos" else 0.0
    if op == "debitos" and isinstance(payload, dict) and isinstance(payload.get("totalDebitos"), (int, float)):
        debits = round(float(payload["totalDebitos"]), 2)
    if op == "creditos" and isinstance(payload, dict) and isinstance(payload.get("totalCreditos"), (int, float)):
        credits = round(float(payload["totalCreditos"]), 2)
    return debits, credits, round(debits - credits, 2), len(rows) if isinstance(rows, list) else 0


async def probe_local_rtc_calculator(rtc_url: str = "http://127.0.0.1:8080") -> RtcHealthResponse:
    parsed = urlparse((rtc_url or "").strip())
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise ValueError("RTC Calculator probe URL must target 127.0.0.1 or localhost only.")
    clean = rtc_url.strip().rstrip("/")
    t0 = time.monotonic()
    async with httpx.AsyncClient(timeout=3.0, trust_env=False) as http:
        try:
            resp = await http.get(f"{clean}/actuator/health")
            return RtcHealthResponse(
                reachable=resp.status_code < 500, url=clean,
                latency_ms=int((time.monotonic() - t0) * 1000), detail=f"HTTP {resp.status_code}",
            )
        except httpx.HTTPError as exc:
            return RtcHealthResponse(reachable=False, url=clean, detail=str(exc))
