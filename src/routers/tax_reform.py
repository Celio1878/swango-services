"""FastAPI routes for integrated Receita Federal CBS sync & loopback RTC probe."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from src.models.tax_reform_schemas import (
    CbsCredentialsStatusResponse,
    CbsCredentialsUpdateRequest,
    CbsOperation,
    CbsSyncRequest,
    CbsSyncSummaryResponse,
    RtcHealthResponse,
)
from src.services.cbs_sync import poll_cbs_ticket, run_cbs_sync
from src.services.cbs_utils import probe_local_rtc_calculator
from src.services.cbs_vault import clear_cbs_credentials, get_cbs_status, save_cbs_credentials

router = APIRouter(prefix="/v1/tax-reform", tags=["tax-reform"])


@router.get("/cbs/status", response_model=CbsCredentialsStatusResponse)
async def cbs_status() -> CbsCredentialsStatusResponse:
    return get_cbs_status()


@router.put("/cbs/credentials", response_model=CbsCredentialsStatusResponse)
async def update_cbs_credentials(req: CbsCredentialsUpdateRequest) -> CbsCredentialsStatusResponse:
    return save_cbs_credentials(req.client_id, req.client_secret, req.environment)


@router.delete("/cbs/credentials", response_model=CbsCredentialsStatusResponse)
async def delete_cbs_credentials() -> CbsCredentialsStatusResponse:
    return clear_cbs_credentials()


@router.post("/cbs/sync", response_model=CbsSyncSummaryResponse)
async def sync_cbs(req: CbsSyncRequest) -> CbsSyncSummaryResponse:
    try:
        return await run_cbs_sync(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/cbs/poll/{ticket}", response_model=CbsSyncSummaryResponse)
async def poll_cbs(
    ticket: str,
    operation: CbsOperation = Query(default="debitos"),
) -> CbsSyncSummaryResponse:
    try:
        return await poll_cbs_ticket(ticket, operation=operation)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/rtc/health", response_model=RtcHealthResponse)
async def rtc_health(url: str = Query(default="http://127.0.0.1:8080")) -> RtcHealthResponse:
    try:
        return await probe_local_rtc_calculator(url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
