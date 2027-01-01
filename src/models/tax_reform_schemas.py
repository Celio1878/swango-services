"""Pydantic v2 schemas for integrated Receita Federal CBS sync & local RTC probe."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

CbsEnvironment = Literal["prr", "prod"]
CbsOperation = Literal["debitos", "creditos", "pagamentos", "recolhimentos", "pcont", "rad"]
CbsSyncStatus = Literal["completed", "processing", "dry_run", "error"]


class CbsCredentialsUpdateRequest(BaseModel):
    client_id: str = Field(min_length=4, max_length=256)
    client_secret: str = Field(min_length=4, max_length=512)
    environment: CbsEnvironment = "prr"


class CbsCredentialsStatusResponse(BaseModel):
    configured: bool
    environment: CbsEnvironment
    vault_backend: str
    token_cached: bool
    base_url: str


class CbsSyncRequest(BaseModel):
    operation: CbsOperation = "debitos"
    cnpj_base: str = Field(min_length=8, max_length=18)
    period_start: str = Field(min_length=7, max_length=10)
    period_end: str = Field(min_length=7, max_length=10)
    dry_run: bool = False
    max_poll_seconds: int = Field(default=12, ge=1, le=30)


class CbsSyncSummaryResponse(BaseModel):
    status: CbsSyncStatus
    operation: CbsOperation
    environment: CbsEnvironment
    tiquete_solicitacao: str = ""
    total_debits_brl: float = 0.0
    total_credits_brl: float = 0.0
    net_cbs_brl: float = 0.0
    item_count: int = 0
    message: str = ""
    raw_preview: dict[str, Any] = Field(default_factory=dict)


class RtcHealthResponse(BaseModel):
    reachable: bool
    url: str
    latency_ms: int | None = None
    detail: str = ""
