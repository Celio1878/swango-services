"""Tests for SHA-256 verification trails, privacy masking, stateless #v1= share links, .swango.json, and zero-cloud FastAPI endpoints."""

from fastapi.testclient import TestClient
from sqlmodel import create_engine

from src.core.db import set_engine
from src.main import app
from src.services.verification_service import (
    apply_privacy_mask,
    compute_event_signature,
    decode_stateless_share_fragment,
    encode_stateless_share_fragment,
    export_swango_package,
    verify_swango_package,
)


def _fresh_client(tmp_path) -> TestClient:
    db_file = tmp_path / "swango_api_test.db"
    set_engine(create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False}))
    return TestClient(app)


def test_privacy_mask_swango_package_and_stateless_fragment_roundtrip():
    payload = {
        "month": "2026-12",
        "monthly_income_brl": 12000.0,
        "liquid_emergency_reserve_brl": 36000.0,
        "allocation_pct": {"STOCK": 45.0, "FII": 35.0, "ETF": 20.0},
        "positions": [
            {"ticker": "WEGE3", "weight_pct": 45.0, "total_value_brl": 25000.0},
        ],
    }

    masked = apply_privacy_mask(payload, "percentage_masked")
    assert masked["monthly_income_brl"] is None
    assert masked["liquid_emergency_reserve_brl"] is None
    assert masked["positions"][0]["total_value_brl"] is None
    assert masked["allocation_pct"]["STOCK"] == 45.0

    pkg = export_swango_package("Familia Silva", payload, privacy_mode="percentage_masked")
    assert verify_swango_package(pkg) is True

    frag = encode_stateless_share_fragment(pkg)
    assert frag.startswith("v1=")
    decoded_pkg, valid = decode_stateless_share_fragment(frag)
    assert valid is True
    assert decoded_pkg.payload_sha256 == pkg.payload_sha256
    assert decoded_pkg.workspace_name == "Familia Silva"

    # Tampering breaks SHA-256 verification
    pkg.payload["allocation_pct"]["STOCK"] = 99.0
    assert verify_swango_package(pkg) is False

    sig1 = compute_event_signature("GENESIS", pkg.payload_sha256, "auditor@example.com", "verified", "OK")
    sig2 = compute_event_signature(sig1, pkg.payload_sha256, "owner@example.com", "commented", "Archived")
    assert sig1 != sig2
    assert len(sig1) == 64


def test_fastapi_endpoints_zero_cloud_no_tts_and_pna_middleware(tmp_path):
    client = _fresh_client(tmp_path)

    health = client.get("/health")
    assert health.status_code == 200
    hdata = health.json()
    assert hdata["service"] == "swango-services"
    assert hdata["mode"] == "local-first"
    assert hdata["modalities"] == ["text", "documents", "graphs"]

    # TTS route must NOT exist (text, documents, and graphs only)
    assert client.post("/v1/research/tts", json={"text": "hello world"}).status_code == 404

    # StrictOriginMiddleware blocks untrusted Origins on /v1/*
    blocked = client.get("/v1/markets/assets", headers={"Origin": "https://evil.example.com"})
    assert blocked.status_code == 403
    assert blocked.json()["error_code"] == "forbidden_origin"

    # PrivateNetworkAccessMiddleware grants header strictly to allowlisted Origin
    allowed = client.get(
        "/v1/markets/assets",
        headers={
            "Origin": "https://aldeon.app",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-private-network") == "true"
    assert allowed.json() == []

    # Macro without live external request returns clean zeroed 'unavailable' state
    macro_resp = client.get("/v1/markets/macro?live=false")
    assert macro_resp.status_code == 200
    assert macro_resp.json()["source"] == "unavailable"
    assert macro_resp.json()["selic_annual_pct"] == 0.0

    # Comparison driven by explicit user/client asset snapshots
    test_assets = [
        {
            "ticker": "WEGE3",
            "company_name": "WEG S.A.",
            "sector": "Bens Industriais",
            "asset_class": "STOCK",
            "close_price_brl": 54.2,
            "price_change_12m_pct": 14.0,
            "price_history_12m": [{"date": "2026-01", "price": 47.5}, {"date": "2026-11", "price": 54.2}],
            "multiples": {"p_l": 31.0, "dy_12m_pct": 1.6, "roe_pct": 28.0},
            "deterministic_score": 89,
            "last_cvm_filing_version": "B3-TEST",
            "data_source": "user_uploaded",
        },
        {
            "ticker": "PETR4",
            "company_name": "Petrobras PN",
            "sector": "Petróleo e Gás",
            "asset_class": "STOCK",
            "close_price_brl": 38.6,
            "price_change_12m_pct": 9.0,
            "price_history_12m": [{"date": "2026-01", "price": 35.4}, {"date": "2026-11", "price": 38.6}],
            "multiples": {"p_l": 5.8, "dy_12m_pct": 13.5, "roe_pct": 22.0},
            "deterministic_score": 82,
            "last_cvm_filing_version": "B3-TEST",
            "data_source": "user_uploaded",
        },
        {
            "ticker": "HGLG11",
            "company_name": "Pátria Logística FII",
            "sector": "Fundos Imobiliários",
            "asset_class": "FII",
            "close_price_brl": 157.8,
            "price_change_12m_pct": 4.2,
            "price_history_12m": [{"date": "2026-01", "price": 151.4}, {"date": "2026-11", "price": 157.8}],
            "multiples": {"p_vp": 0.97, "dy_12m_pct": 8.4},
            "deterministic_score": 85,
            "last_cvm_filing_version": "B3-TEST",
            "data_source": "user_uploaded",
        },
    ]

    cmp_resp = client.post(
        "/v1/markets/compare",
        json={
            "tickers": ["WEGE3", "PETR4", "HGLG11"],
            "assets": test_assets,
            "macro": {
                "selic_annual_pct": 11.25,
                "cdi_annual_pct": 11.15,
                "ipca_12m_pct": 4.6,
                "ptax_usd_brl": 5.75,
                "tesouro_ipca_2035_real_pct": 0.0,
                "ibov_12m_change_pct": 0.0,
                "source": "bcb_sgs_live",
                "updated_at": "2026-12-12T00:00:00Z",
            },
        },
    )
    assert cmp_resp.status_code == 200
    data = cmp_resp.json()
    assert len(data["assets"]) == 3
    assert data["best_quality_ticker"] == "WEGE3"
    assert data["best_income_ticker"] == "PETR4"

    # Stateless fragment encode/decode API
    enc = client.post(
        "/v1/sharing/fragment/encode",
        json={
            "workspace_name": "Local Vault",
            "privacy_mode": "percentage_masked",
            "payload": {"monthly_income_brl": 10000.0, "allocation_pct": {"STOCK": 60.0}},
        },
    )
    assert enc.status_code == 200
    dec = client.post("/v1/sharing/fragment/decode", json={"fragment": enc.json()["fragment"]})
    assert dec.status_code == 200
    assert dec.json()["valid"] is True
    assert dec.json()["package"]["payload"]["monthly_income_brl"] is None

    # Test SSE analytical report grounded in uploaded asset snapshot (no audio_script)
    with client.stream(
        "POST",
        "/v1/research/analyze",
        json={"ticker": "WEGE3", "language": "pt", "asset": test_assets[0]},
    ) as sse:
        body = "".join(sse.iter_text())
        assert "WEGE3" in body
        assert '"type": "complete"' in body
        assert "audio_script" not in body
        assert "[DONE]" in body


def test_dynamic_localhost_and_aldeon_cors_pna_and_nonblocking_ready(tmp_path, monkeypatch):
    import time

    from src.config import get_settings

    monkeypatch.setenv("SWANGO_DUCKDB_PATH", str(tmp_path / "missing_yet.duckdb"))
    monkeypatch.setenv("SWANGO_OLLAMA_URL", "http://127.0.0.1:19999")
    get_settings.cache_clear()
    try:
        client = _fresh_client(tmp_path)

        for allowed_origin in (
            "http://localhost:5174",
            "http://127.0.0.1:4173",
            "https://www.aldeon.app",
        ):
            preflight = client.options(
                "/health",
                headers={
                    "Origin": allowed_origin,
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Private-Network": "true",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers.get("access-control-allow-origin") == allowed_origin
            assert preflight.headers.get("access-control-allow-private-network") == "true"

            api_res = client.get("/v1/markets/assets", headers={"Origin": allowed_origin})
            assert api_res.status_code == 200
            assert api_res.headers.get("access-control-allow-origin") == allowed_origin

        blocked_preflight = client.options(
            "/health",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert "access-control-allow-private-network" not in blocked_preflight.headers

        t0 = time.monotonic()
        ready = client.get("/health/ready")
        elapsed = time.monotonic() - t0
        assert ready.status_code == 200
        assert elapsed < 2.5
        rdata = ready.json()
        assert rdata["duckdb"]["ok"] is True
        assert "uninitialized" in rdata["duckdb"]["detail"]
        assert rdata["ollama"]["ok"] is False
        assert not (tmp_path / "missing_yet.duckdb").exists()
    finally:
        get_settings.cache_clear()
