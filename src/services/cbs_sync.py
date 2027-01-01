"""Integrated 4-step Receita Federal apuracao-cbs v2 async orchestrator."""

from __future__ import annotations

import asyncio
import time

import httpx

from src.config import Settings
from src.models.tax_reform_schemas import (
    CbsEnvironment,
    CbsOperation,
    CbsSyncRequest,
    CbsSyncSummaryResponse,
)
from src.services.cbs_utils import OP_PATHS, normalize_cnpj_base, summarize_cbs_payload
from src.services.cbs_vault import RFB_BASE_URLS, fetch_oauth_bearer_token, get_cbs_status


async def _complete_ticket(
    base_url: str, ticket: str, headers: dict[str, str], op: CbsOperation, env: CbsEnvironment, http: httpx.AsyncClient
) -> CbsSyncSummaryResponse:
    sit = await http.get(f"{base_url}/situacao/{ticket}", headers=headers)
    sit.raise_for_status()
    status_val = str(sit.json().get("situacao") or sit.json().get("status") or "").upper()
    if status_val != "CONCLUIDA":
        return CbsSyncSummaryResponse(
            status="processing", operation=op, environment=env, tiquete_solicitacao=ticket,
            message=f"Receita Federal status: {status_val or 'PROCESSANDO'}.",
        )
    dl = await http.get(f"{base_url}/download/{ticket}", headers=headers)
    dl.raise_for_status()
    signed_url = str(dl.json().get("urlAssinada") or "")
    if not signed_url.startswith("https://"):
        raise ValueError("Invalid signed download URL returned by Receita Federal.")
    file_resp = await http.get(signed_url)  # No Authorization header on urlAssinada
    file_resp.raise_for_status()
    payload = file_resp.json()
    debits, credits, net, count = summarize_cbs_payload(op, payload)
    preview = payload if isinstance(payload, dict) else {"sample_count": len(payload)}
    return CbsSyncSummaryResponse(
        status="completed", operation=op, environment=env, tiquete_solicitacao=ticket,
        total_debits_brl=debits, total_credits_brl=credits, net_cbs_brl=net, item_count=count,
        message="CBS data synced and summarized locally.", raw_preview=preview,
    )


async def run_cbs_sync(
    req: CbsSyncRequest, cfg: Settings | None = None, client: httpx.AsyncClient | None = None
) -> CbsSyncSummaryResponse:
    cnpj = normalize_cnpj_base(req.cnpj_base)
    status = get_cbs_status(cfg)
    payload = {"dataInicio": req.period_start, "dataFim": req.period_end}
    if req.dry_run:
        return CbsSyncSummaryResponse(
            status="dry_run", operation=req.operation, environment=status.environment,
            message=f"Dry-run validated {OP_PATHS[req.operation]}/{cnpj} ({'credentials ready' if status.configured else 'vault empty'}).",
            raw_preview={"endpoint": f"{RFB_BASE_URLS[status.environment]}{OP_PATHS[req.operation]}/{cnpj}", "payload": payload},
        )
    token, env = await fetch_oauth_bearer_token(cfg, client)
    headers = {"Authorization": f"Bearer {token}"}
    owns = client is None
    http = client or httpx.AsyncClient(timeout=20.0, trust_env=False)
    try:
        resp = await http.post(f"{RFB_BASE_URLS[env]}{OP_PATHS[req.operation]}/{cnpj}", headers=headers, json=payload)
        resp.raise_for_status()
        ticket = str(resp.json().get("tiqueteSolicitacao") or "")
        if not ticket:
            return CbsSyncSummaryResponse(status="error", operation=req.operation, environment=env, message="Missing tiqueteSolicitacao.")
        deadline = time.monotonic() + req.max_poll_seconds
        while True:
            result = await _complete_ticket(RFB_BASE_URLS[env], ticket, headers, req.operation, env, http)
            if result.status == "completed" or time.monotonic() >= deadline:
                return result
            await asyncio.sleep(1.5)
    finally:
        if owns:
            await http.aclose()


async def poll_cbs_ticket(
    ticket: str, operation: CbsOperation = "debitos", cfg: Settings | None = None, client: httpx.AsyncClient | None = None
) -> CbsSyncSummaryResponse:
    token, env = await fetch_oauth_bearer_token(cfg, client)
    owns = client is None
    http = client or httpx.AsyncClient(timeout=20.0, trust_env=False)
    try:
        return await _complete_ticket(RFB_BASE_URLS[env], ticket, {"Authorization": f"Bearer {token}"}, operation, env, http)
    finally:
        if owns:
            await http.aclose()
