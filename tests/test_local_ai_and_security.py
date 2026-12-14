"""Tests for Local AI upgrades: Numeric Grounding & CVM Critic, Local Financial RAG, NL-to-Graph Simulator, Vision Reconciliation, PBKDF2 Backups, and Zero-Cloud invariants."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import create_engine

from src.ai.nl_simulator import parse_nl_intent_deterministic, run_seeded_monte_carlo_runway
from src.ai.numeric_critic import audit_financial_text, build_critic_repair_instruction
from src.ai.rag import build_financial_rag_corpus, retrieve_financial_chunks
from src.ai.vision_ocr import OcrSinacorOut, OcrTradeItem, reconcile_ocr_trades
from src.config import Settings
from src.core.crypto import LocalSecretVault, decrypt_backup_payload, encrypt_backup_payload
from src.core.db import set_engine
from src.main import app
from src.models.schemas import CashflowSummary


def test_zero_cloud_settings_and_apache_license():
    cfg = Settings()
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8020
    assert cfg.ollama_url == "http://127.0.0.1:11434"
    root = Path(__file__).resolve().parents[1]
    assert (root / "LICENSE").is_file()
    assert (root / "NOTICE").is_file()
    assert "Apache License" in (root / "LICENSE").read_text(encoding="utf-8")


def test_numeric_critic_catches_hallucinations_cvm_res20_and_privacy_veil():
    packet = {
        "ticker": "WEGE3",
        "close_price_brl": 54.20,
        "dy_12m_pct": 1.60,
        "roe_pct": 28.0,
        "selic_annual_pct": 12.25,
    }

    clean = audit_financial_text(
        "WEGE3 fechou em R$ 54,20 com DY de 1,60% e ROE de 28,0% frente à SELIC de 12,25%.",
        packet,
    )
    assert clean.passed is True
    assert clean.score == 100
    assert clean.numbers_checked >= 4

    hallucinated = audit_financial_text(
        "WEGE3 fechou em R$ 99,50 com DY de 19,4% — compre agora com retorno garantido!",
        packet,
    )
    assert hallucinated.passed is False
    codes = {v.code for v in hallucinated.violations}
    assert "ungrounded_number" in codes
    assert "cvm_res20_violation" in codes
    assert "ungrounded_number" in build_critic_repair_instruction(hallucinated, language="pt")

    veiled = audit_financial_text(
        "Seu saldo disponível é R$ 54,20.",
        packet,
        privacy_veil=True,
    )
    assert veiled.passed is False
    assert any(v.code == "privacy_veil_leak" for v in veiled.violations)


def test_local_financial_rag_retrieves_citations_and_respects_privacy_veil():
    ws_state = {
        "entries": [
            {
                "entry_type": "expense",
                "category": "Alimentação",
                "description": "Supermercado Pão de Açúcar",
                "amount_brl": 642.50,
                "occurred_on": "2026-12-05",
            }
        ],
        "holdings": [
            {
                "ticker": "HGLG11",
                "asset_class": "FII",
                "sector": "Logística",
                "quantity": 50,
                "avg_cost_brl": 152.0,
                "current_price_brl": 156.5,
            }
        ],
    }
    corpus_veiled = build_financial_rag_corpus(
        workspace_state=ws_state,
        include_market_cache=False,
        privacy_veil=True,
    )
    hits = retrieve_financial_chunks("DARF 6015 isenção 20 mil ações", corpus_veiled, top_k=3)
    assert hits
    assert hits[0].doc_id == "academy:darf-6015"

    cash_hits = retrieve_financial_chunks("Supermercado Pão de Açúcar", corpus_veiled, top_k=2)
    assert any("[PRIVACY_VEILED]" in h.content for h in cash_hits)
    assert all("642.50" not in h.content for h in cash_hits)


def test_nl_simulator_deterministic_parser_and_monte_carlo():
    params = parse_nl_intent_deterministic("E se eu financiar um carro de R$ 60 mil em 24x e a SELIC subir 1%?")
    assert params.proposed_amount_brl == 60000.0
    assert params.installments_count == 24
    assert params.payment_method == "credit_installments"
    assert params.selic_delta_pct == 1.0
    assert params.purchase_type == "vehicle_property"

    cf = CashflowSummary(
        monthly_income_brl=12000.0,
        monthly_essential_expenses_brl=5000.0,
        monthly_lifestyle_expenses_brl=2000.0,
        monthly_investable_surplus_brl=5000.0,
        liquid_emergency_reserve_brl=36000.0,
        available_checking_cash_brl=4000.0,
        credit_card_limit_brl=15000.0,
        credit_card_used_brl=2000.0,
    )
    mc1 = run_seeded_monte_carlo_runway(cf, horizon_months=12, cdi_annual_pct=12.25)
    mc2 = run_seeded_monte_carlo_runway(cf, horizon_months=12, cdi_annual_pct=12.25)
    assert mc1 == mc2  # Strictly deterministic seeded paths
    assert len(mc1["chart_series"]) == 12
    assert mc1["ending_p10_brl"] <= mc1["ending_p50_brl"] <= mc1["ending_p90_brl"]


def test_vision_ocr_trade_math_reconciliation():
    ocr = OcrSinacorOut(
        trade_date="2026-12-10",
        trades=[
            OcrTradeItem(ticker="wege3f", side="BUY", quantity=100, unit_price_brl=5.42, total_brl=5420.0),
        ],
    )
    trades, notes = reconcile_ocr_trades(ocr)
    assert len(trades) == 1
    assert trades[0].ticker == "WEGE3"
    assert trades[0].unit_price_brl == 54.2
    assert any("Reconciled" in n for n in notes)


def test_local_vault_pbkdf2_backup_and_workspace_api(tmp_path):
    vault = LocalSecretVault(tmp_path / "vault", use_keyring=False)
    token = vault.encrypt_dict({"note": "private-local"})
    assert vault.decrypt_dict(token) == {"note": "private-local"}

    envelope = encrypt_backup_payload({"cash": 1234.56}, "swango-passphrase-2026")
    assert envelope["kdf"] == "pbkdf2-sha256"
    assert decrypt_backup_payload(envelope, "swango-passphrase-2026") == {"cash": 1234.56}
    with pytest.raises(ValueError):
        decrypt_backup_payload(envelope, "wrong-passphrase")

    set_engine(create_engine(f"sqlite:///{tmp_path / 'ws.db'}", connect_args={"check_same_thread": False}))
    client = TestClient(app)

    save_resp = client.put(
        "/v1/workspace",
        json={"workspace_id": "default", "name": "Minha Carteira", "privacy_veil": True, "state": {"entries": []}},
    )
    assert save_resp.status_code == 200
    assert client.get("/v1/workspace").json()["name"] == "Minha Carteira"

    ev_resp = client.post(
        "/v1/workspace/verification-events",
        json={"workspace_id": "default", "actor_name": "owner", "action": "verified", "payload": {"score": 88}},
    )
    assert ev_resp.status_code == 200
    assert ev_resp.json()["previous_hash"] == "GENESIS"

    exp = client.post("/v1/backup/export", json={"workspace_id": "default", "passphrase": "strong-password-123"})
    assert exp.status_code == 200
    imp = client.post(
        "/v1/backup/import",
        json={"workspace_id": "restored", "passphrase": "strong-password-123", "envelope": exp.json()},
    )
    assert imp.status_code == 200
    assert imp.json()["verification_events_restored"] == 1
