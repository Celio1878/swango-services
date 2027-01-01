"""Encrypted local vault and cached OAuth2 token provider for Receita Federal CBS API."""

from __future__ import annotations

import os
import time
from typing import Any, cast

import httpx

from src.config import Settings, get_settings
from src.core.crypto import LocalSecretVault
from src.models.tax_reform_schemas import CbsCredentialsStatusResponse, CbsEnvironment

RFB_TOKEN_URL = "https://api.receitafederal.gov.br/token"
RFB_BASE_URLS: dict[CbsEnvironment, str] = {
    "prr": "https://api.receitafederal.gov.br/prr-apuracao-cbs/v2",
    "prod": "https://api.receitafederal.gov.br/apuracao-cbs/v2",
}
_CACHE: dict[str, Any] = {"access_token": "", "expires_at": 0.0, "cache_key": ""}


def _vault(cfg: Settings) -> LocalSecretVault:
    return LocalSecretVault(cfg.data_dir, explicit_key=cfg.master_key)


def load_cbs_credentials(cfg: Settings | None = None) -> dict[str, str]:
    active = cfg or get_settings()
    path = active.data_dir / ".cbs_oauth.enc"
    if not path.is_file():
        return {}
    data = _vault(active).decrypt_dict(path.read_text(encoding="utf-8").strip())
    return {k: str(v) for k, v in data.items() if isinstance(v, str)}


def get_cbs_status(cfg: Settings | None = None) -> CbsCredentialsStatusResponse:
    active = cfg or get_settings()
    creds = load_cbs_credentials(active)
    env: CbsEnvironment = cast(CbsEnvironment, "prod" if creds.get("environment") == "prod" else "prr")
    configured = bool(creds.get("client_id") and creds.get("client_secret"))
    cached = bool(_CACHE["access_token"] and float(_CACHE["expires_at"]) > time.time())
    return CbsCredentialsStatusResponse(
        configured=configured, environment=env, vault_backend=_vault(active).vault_backend,
        token_cached=cached, base_url=RFB_BASE_URLS[env],
    )


def save_cbs_credentials(
    client_id: str, client_secret: str, environment: CbsEnvironment, cfg: Settings | None = None
) -> CbsCredentialsStatusResponse:
    active = cfg or get_settings()
    active.data_dir.mkdir(parents=True, exist_ok=True)
    blob = _vault(active).encrypt_dict({"client_id": client_id.strip(), "client_secret": client_secret.strip(), "environment": environment})
    path = active.data_dir / ".cbs_oauth.enc"
    path.write_text(blob, encoding="utf-8")
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    _CACHE.update({"access_token": "", "expires_at": 0.0, "cache_key": ""})
    return get_cbs_status(active)


def clear_cbs_credentials(cfg: Settings | None = None) -> CbsCredentialsStatusResponse:
    active = cfg or get_settings()
    (active.data_dir / ".cbs_oauth.enc").unlink(missing_ok=True)
    _CACHE.update({"access_token": "", "expires_at": 0.0, "cache_key": ""})
    return get_cbs_status(active)


async def fetch_oauth_bearer_token(
    cfg: Settings | None = None, client: httpx.AsyncClient | None = None
) -> tuple[str, CbsEnvironment]:
    active = cfg or get_settings()
    creds = load_cbs_credentials(active)
    cid, secret = creds.get("client_id", ""), creds.get("client_secret", "")
    env: CbsEnvironment = cast(CbsEnvironment, "prod" if creds.get("environment") == "prod" else "prr")
    if not cid or not secret:
        raise ValueError("Receita Federal CBS credentials are not configured in local vault.")
    key = f"{env}:{cid}"
    if _CACHE["cache_key"] == key and _CACHE["access_token"] and float(_CACHE["expires_at"]) > time.time():
        return str(_CACHE["access_token"]), env
    owns = client is None
    http = client or httpx.AsyncClient(timeout=15.0, trust_env=False)
    try:
        resp = await http.post(RFB_TOKEN_URL, auth=(cid, secret), data={"grant_type": "client_credentials"})
        resp.raise_for_status()
        body = resp.json()
        token = str(body.get("access_token") or "")
        if not token:
            raise ValueError("Receita Federal token response missing access_token.")
        ttl = min(3300.0, max(60.0, float(body.get("expires_in", 3600)) - 120.0))
        _CACHE.update({"access_token": token, "expires_at": time.time() + ttl, "cache_key": key})
        return token, env
    finally:
        if owns:
            await http.aclose()
