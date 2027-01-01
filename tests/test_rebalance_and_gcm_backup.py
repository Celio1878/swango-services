"""Tests for cross-compatible AES-256-GCM backups and tax-aware portfolio rebalancing."""

from __future__ import annotations

import base64
import json
import os

import pytest
from fastapi.testclient import TestClient

from src.core.crypto import (
    PBKDF2_ITERATIONS,
    _derive_fernet_from_passphrase,
    decrypt_backup_payload,
    encrypt_backup_payload,
)
from src.main import app


def test_aes_gcm_backup_roundtrip_and_wrong_passphrase() -> None:
    payload = {"workspace": {"name": "Teste GCM", "state": {"entries": [1, 2, 3]}}}
    env = encrypt_backup_payload(payload, "strong-passphrase-123")
    assert env["schema_version"] == "swango.backup.v2"
    assert env["cipher"] == "aes-256-gcm"
    assert env["kdf"] == "pbkdf2-sha256"
    assert env["iterations"] == PBKDF2_ITERATIONS
    assert decrypt_backup_payload(env, "strong-passphrase-123") == payload

    with pytest.raises(ValueError):
        decrypt_backup_payload(env, "wrong-passphrase-999")


def test_legacy_fernet_backup_remains_decryptable() -> None:
    payload = {"workspace": {"name": "Legacy Fernet"}}
    salt = os.urandom(16)
    fernet = _derive_fernet_from_passphrase("legacy-pass-123", salt, PBKDF2_ITERATIONS)
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    legacy_env = {
        "schema_version": "swango.backup.v2",
        "kdf": "pbkdf2-sha256",
        "iterations": PBKDF2_ITERATIONS,
        "salt_b64": base64.b64encode(salt).decode("ascii"),
        "ciphertext": fernet.encrypt(raw).decode("utf-8"),
    }
    assert decrypt_backup_payload(legacy_env, "legacy-pass-123") == payload


def test_backup_endpoints_and_rebalance_modes() -> None:
    client = TestClient(app)

    export_resp = client.post("/v1/backup/export", json={"workspace_id": "default", "passphrase": "backup-passphrase-ok"})
    assert export_resp.status_code == 200
    envelope = export_resp.json()
    assert envelope["cipher"] == "aes-256-gcm"

    import_resp = client.post("/v1/backup/import", json={"workspace_id": "default", "passphrase": "backup-passphrase-ok", "envelope": envelope})
    assert import_resp.status_code == 200
    assert import_resp.json()["restored"] is True

    base_holdings = [
        {"ticker": "PETR4", "asset_class": "STOCK", "quantity": 1000, "current_price_brl": 40.0},
        {"ticker": "MXRF11", "asset_class": "FII", "quantity": 2000, "current_price_brl": 10.0},
    ]
    contrib_resp = client.post(
        "/v1/finances/rebalance",
        json={
            "holdings": base_holdings,
            "target_allocation_pct": {"STOCK": 50, "FII": 50},
            "new_contribution_brl": 4000.0,
            "mode": "contribution_only",
        },
    )
    assert contrib_resp.status_code == 200
    contrib = contrib_resp.json()
    assert contrib["projected_stock_sales_brl"] == 0.0
    assert contrib["stock_darf_exemption_breached"] is False

    full_resp = client.post(
        "/v1/finances/rebalance",
        json={
            "holdings": [
                {"ticker": "PETR4", "asset_class": "STOCK", "quantity": 1500, "current_price_brl": 40.0},
                {"ticker": "MXRF11", "asset_class": "FII", "quantity": 1000, "current_price_brl": 10.0},
            ],
            "target_allocation_pct": {"STOCK": 50, "FII": 50},
            "new_contribution_brl": 0.0,
            "mode": "full_rebalance",
            "existing_month_stock_sales_brl": 1000.0,
        },
    )
    assert full_resp.status_code == 200
    full = full_resp.json()
    assert full["stock_darf_exemption_breached"] is True
    assert full["projected_stock_sales_brl"] == 25_000.0
