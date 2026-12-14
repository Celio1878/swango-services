"""SHA-256 verification chain, privacy percentage masking, and .swango.json portable package builder."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import zlib
from datetime import UTC, datetime
from typing import Any

from src.models.schemas import PrivacyMode, SwanGoPackageV1


def compute_payload_hash(payload: dict[str, Any]) -> str:
    """Compute canonical deterministic SHA-256 hex digest of a financial/verification payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_event_signature(
    previous_hash: str,
    payload_sha256: str,
    actor_email: str,
    action: str,
    comment: str,
) -> str:
    """Compute chained SHA-256 event signature to guarantee an append-only tamper-evident audit log."""
    material = "|".join([previous_hash, payload_sha256, actor_email.lower().strip(), action, comment.strip()])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def apply_privacy_mask(payload: dict[str, Any], privacy_mode: PrivacyMode) -> dict[str, Any]:
    """Redact exact BRL currency amounts when sharing externally in `percentage_masked` or `scores_only` modes."""
    if privacy_mode == "full_brl":
        return copy.deepcopy(payload)

    masked = copy.deepcopy(payload)

    def _scrub(node: Any) -> Any:
        if isinstance(node, dict):
            out: dict[str, Any] = {}
            for k, v in node.items():
                kl = k.lower()
                is_monetary_key = any(
                    token in kl
                    for token in (
                        "_brl",
                        "balance",
                        "income",
                        "expense",
                        "surplus",
                        "reserve_brl",
                        "net_worth",
                        "amount",
                        "avg_cost",
                        "total_value",
                        "dividend_brl",
                    )
                )
                if is_monetary_key and isinstance(v, (int, float)):
                    out[k] = None
                elif privacy_mode == "scores_only" and (
                    "positions" in kl or "holdings" in kl or "transactions" in kl or "cashflow" in kl
                ):
                    out[k] = []
                else:
                    out[k] = _scrub(v)
            return out
        if isinstance(node, list):
            return [_scrub(item) for item in node]
        return node

    scrubbed = _scrub(masked)
    scrubbed["_privacy_mode"] = privacy_mode
    return scrubbed


def export_swango_package(
    workspace_name: str,
    payload: dict[str, Any],
    privacy_mode: PrivacyMode = "percentage_masked",
) -> SwanGoPackageV1:
    """Package a workspace snapshot into a verifiable `.swango.json` (`SwanGoPackageV1`) envelope."""
    masked_payload = apply_privacy_mask(payload, privacy_mode)
    digest = compute_payload_hash(masked_payload)
    return SwanGoPackageV1(
        schema_version="swango.v1",
        exported_at=datetime.now(UTC).isoformat(),
        workspace_name=workspace_name,
        privacy_mode=privacy_mode,
        payload_sha256=digest,
        payload=masked_payload,
    )


def verify_swango_package(pkg: SwanGoPackageV1) -> bool:
    """Verify cryptographic integrity of an imported `.swango.json` package."""
    expected = compute_payload_hash(pkg.payload)
    return expected == pkg.payload_sha256


def encode_stateless_share_fragment(pkg: SwanGoPackageV1) -> str:
    """Encode a signed SwanGoPackageV1 into a URL-safe deflate+base64url `#v1=...` fragment (zero server storage)."""
    raw = json.dumps(pkg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    compressed = zlib.compress(raw, level=9)
    b64 = base64.urlsafe_b64encode(compressed).decode("ascii").rstrip("=")
    return f"v1={b64}"


def decode_stateless_share_fragment(fragment: str) -> tuple[SwanGoPackageV1, bool]:
    """Decode and cryptographically verify a stateless `#v1=...` share fragment."""
    clean = fragment.strip().lstrip("#")
    if clean.startswith("v1="):
        clean = clean[3:]
    pad = "=" * (-len(clean) % 4)
    try:
        compressed = base64.urlsafe_b64decode(clean + pad)
        raw = zlib.decompress(compressed).decode("utf-8")
        pkg = SwanGoPackageV1.model_validate_json(raw)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Invalid or corrupted SwanGo stateless share fragment.") from exc
    return pkg, verify_swango_package(pkg)
