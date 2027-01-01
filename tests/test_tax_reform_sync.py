"""Tests for integrated Receita Federal CBS sync, encrypted OAuth2 vault, SSRF guard, and RAG."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.ai.rag import build_financial_rag_corpus, retrieve_financial_chunks
from src.config import Settings
from src.main import app
from src.models.tax_reform_schemas import CbsSyncRequest
from src.services.cbs_sync import run_cbs_sync
from src.services.cbs_vault import clear_cbs_credentials, get_cbs_status, save_cbs_credentials


def test_cbs_vault_encrypts_secret_and_never_leaks(tmp_path: Path) -> None:
    cfg = Settings(SWANGO_DATA_DIR=tmp_path)
    st = save_cbs_credentials("client-1234", "super-secret-rfb", "prr", cfg=cfg)
    assert st.configured is True
    assert st.environment == "prr"
    assert "super-secret-rfb" not in st.model_dump_json()

    enc_file = tmp_path / ".cbs_oauth.enc"
    assert enc_file.is_file()
    assert "super-secret-rfb" not in enc_file.read_text(encoding="utf-8")

    cleared = clear_cbs_credentials(cfg=cfg)
    assert cleared.configured is False
    assert get_cbs_status(cfg=cfg).configured is False


@pytest.mark.asyncio
async def test_run_cbs_sync_4_step_flow_and_no_bearer_on_signed_url(tmp_path: Path) -> None:
    cfg = Settings(SWANGO_DATA_DIR=tmp_path)
    save_cbs_credentials("client-abcd", "secret-xyz9", "prr", cfg=cfg)
    seen: list[tuple[str, str, bool]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        has_auth = "authorization" in request.headers
        seen.append((request.method, str(request.url), has_auth))
        if request.url.path == "/token":
            return httpx.Response(200, json={"access_token": "tok-1", "expires_in": 3600})
        if request.url.path.endswith("/debitos/12345678"):
            return httpx.Response(201, json={"tiqueteSolicitacao": "tkt-99"})
        if request.url.path.endswith("/situacao/tkt-99"):
            return httpx.Response(200, json={"situacao": "CONCLUIDA"})
        if request.url.path.endswith("/download/tkt-99"):
            return httpx.Response(200, json={"urlAssinada": "https://storage.rfb.example/cbs.json"})
        if "storage.rfb.example" in str(request.url):
            assert not has_auth, "urlAssinada must NOT receive Bearer Authorization header"
            return httpx.Response(200, json={"itens": [{"valorDebito": 120.5}, {"valorDebito": 79.5}]})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await run_cbs_sync(
            CbsSyncRequest(operation="debitos", cnpj_base="12.345.678/0001-99", period_start="2027-01-01", period_end="2027-01-31"),
            cfg=cfg,
            client=client,
        )
    assert res.status == "completed"
    assert res.total_debits_brl == 200.0
    assert res.net_cbs_brl == 200.0
    assert res.item_count == 2
    assert any("storage.rfb.example" in u and not auth for _m, u, auth in seen)


def test_tax_reform_api_dry_run_ssrf_and_rag() -> None:
    client = TestClient(app)
    dry = client.post(
        "/v1/tax-reform/cbs/sync",
        json={"operation": "pcont", "cnpj_base": "12345678", "period_start": "2027-01-01", "period_end": "2027-01-31", "dry_run": True},
    )
    assert dry.status_code == 200
    assert dry.json()["status"] == "dry_run"

    bad_rtc = client.get("/v1/tax-reform/rtc/health?url=https://evil.example")
    assert bad_rtc.status_code == 400

    corpus = build_financial_rag_corpus(include_market_cache=False)
    hits = retrieve_financial_chunks("LC 214/2025 CBS Split Payment CadUnico", corpus, top_k=3)
    assert any("tax-reform" in h.doc_id or "apuracao-cbs" in h.doc_id for h in hits)
