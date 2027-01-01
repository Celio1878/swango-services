"""Cross-compatible PBKDF2-HMAC-SHA256 + AES-256-GCM backup envelope (Web Crypto parity)."""

from __future__ import annotations

import base64
import json
import os
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

AES_GCM_CIPHER = "aes-256-gcm"
BACKUP_SCHEMA_VERSION = "swango.backup.v2"
PBKDF2_ITERATIONS = 600_000


def _derive_aes_key(passphrase: str, salt: bytes, iterations: int = PBKDF2_ITERATIONS) -> bytes:
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=iterations,
    )
    return kdf.derive(passphrase.encode("utf-8"))


def encrypt_aes_gcm_envelope(payload: dict[str, Any], passphrase: str) -> dict[str, Any]:
    """Encrypt payload using PBKDF2-HMAC-SHA256 (600k iters) + AES-256-GCM (12-byte IV)."""
    clean = passphrase.strip()
    if len(clean) < 8:
        raise ValueError("Backup passphrase must be at least 8 characters.")
    salt = os.urandom(16)
    iv = os.urandom(12)
    key = _derive_aes_key(clean, salt, PBKDF2_ITERATIONS)
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")
    ciphertext = AESGCM(key).encrypt(iv, raw, None)
    return {
        "schema_version": BACKUP_SCHEMA_VERSION,
        "cipher": AES_GCM_CIPHER,
        "kdf": "pbkdf2-sha256",
        "iterations": PBKDF2_ITERATIONS,
        "salt_b64": base64.b64encode(salt).decode("ascii"),
        "iv_b64": base64.b64encode(iv).decode("ascii"),
        "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
    }


def decrypt_aes_gcm_envelope(envelope: dict[str, Any], passphrase: str) -> dict[str, Any]:
    """Decrypt an AES-256-GCM SwanGo backup envelope created by Desktop or Browser Web Crypto."""
    clean = passphrase.strip()
    if not clean:
        raise ValueError("Passphrase is required to decrypt this SwanGo backup.")
    if envelope.get("kdf") != "pbkdf2-sha256":
        raise ValueError("Unsupported backup key derivation format.")
    try:
        salt = base64.b64decode(str(envelope["salt_b64"]), validate=True)
        iv = base64.b64decode(str(envelope["iv_b64"]), validate=True)
        ciphertext = base64.b64decode(str(envelope["ciphertext_b64"]), validate=True)
        iterations = int(envelope.get("iterations") or PBKDF2_ITERATIONS)
        if iterations < 100_000 or len(iv) != 12 or len(salt) < 8:
            raise ValueError("Invalid encrypted backup parameters.")
        key = _derive_aes_key(clean, salt, iterations)
        raw = AESGCM(key).decrypt(iv, ciphertext, None)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Decrypted backup payload is invalid.")
        return parsed
    except (InvalidTag, KeyError, ValueError, TypeError) as exc:
        raise ValueError("Invalid backup passphrase or corrupted encrypted backup.") from exc
