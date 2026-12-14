"""Stateless #v1= share links, SHA-256 verification workflow, LGPD privacy masking, and .swango.json packaging."""

from __future__ import annotations

import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.models.schemas import (
    SnapshotCreateRequest,
    SnapshotReviewIn,
    SwanGoPackageV1,
    VerificationActionIn,
)
from src.services.verification_service import (
    apply_privacy_mask,
    compute_event_signature,
    compute_payload_hash,
    decode_stateless_share_fragment,
    encode_stateless_share_fragment,
    export_swango_package,
    verify_swango_package,
)

router = APIRouter(prefix="/v1/sharing", tags=["sharing"])


class PackageExportRequest(BaseModel):
    workspace_name: str
    privacy_mode: str = "percentage_masked"
    payload: dict[str, Any]


class FragmentDecodeRequest(BaseModel):
    fragment: str


@router.post("/snapshots")
async def create_snapshot(req: SnapshotCreateRequest) -> dict[str, Any]:
    masked = apply_privacy_mask(req.payload, req.privacy_mode)
    payload_sha256 = compute_payload_hash(masked)
    token = f"swg_{secrets.token_urlsafe(18)}"
    expires_at = (datetime.now(UTC) + timedelta(hours=req.expires_in_hours)).isoformat()
    pkg = export_swango_package(req.workspace_id, req.payload, privacy_mode=req.privacy_mode)
    fragment = encode_stateless_share_fragment(pkg)
    return {
        "snapshot_token": token,
        "structure_type": req.structure_type,
        "privacy_mode": req.privacy_mode,
        "payload_sha256": payload_sha256,
        "expires_at": expires_at,
        "frozen_payload": masked,
        "share_fragment": fragment,
        "share_url_path": f"/swango/share#{fragment}",
    }


@router.post("/fragment/encode")
async def encode_fragment(req: PackageExportRequest) -> dict[str, Any]:
    mode = req.privacy_mode if req.privacy_mode in {"full_brl", "percentage_masked", "scores_only"} else "percentage_masked"
    pkg = export_swango_package(req.workspace_name, req.payload, privacy_mode=mode)  # type: ignore[arg-type]
    fragment = encode_stateless_share_fragment(pkg)
    return {
        "fragment": fragment,
        "share_url_path": f"/swango/share#{fragment}",
        "payload_sha256": pkg.payload_sha256,
        "privacy_mode": pkg.privacy_mode,
    }


@router.post("/fragment/decode")
async def decode_fragment(req: FragmentDecodeRequest) -> dict[str, Any]:
    try:
        pkg, valid = decode_stateless_share_fragment(req.fragment)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not valid:
        raise HTTPException(status_code=422, detail="Stateless share fragment SHA-256 verification failed.")
    return {
        "valid": True,
        "package": pkg.model_dump(mode="json"),
    }


@router.post("/verify/action")
async def sign_verification_action(req: VerificationActionIn) -> dict[str, Any]:
    sig = compute_event_signature(
        previous_hash=req.previous_hash,
        payload_sha256=req.payload_sha256,
        actor_email=req.actor_email,
        action=req.action,
        comment=req.comment,
    )
    return {
        "actor_email": req.actor_email,
        "actor_role": req.actor_role,
        "action": req.action,
        "previous_hash": req.previous_hash,
        "signature_hash": sig,
        "verified_at": datetime.now(UTC).isoformat(),
    }


@router.post("/package/export", response_model=SwanGoPackageV1)
async def export_package(req: PackageExportRequest) -> SwanGoPackageV1:
    mode = req.privacy_mode if req.privacy_mode in {"full_brl", "percentage_masked", "scores_only"} else "percentage_masked"
    return export_swango_package(req.workspace_name, req.payload, privacy_mode=mode)  # type: ignore[arg-type]


@router.post("/snapshots/review")
async def sign_snapshot_review(req: SnapshotReviewIn) -> dict[str, Any]:
    sig = compute_event_signature(
        previous_hash=req.previous_hash,
        payload_sha256=req.payload_sha256,
        actor_email=req.reviewer_email or req.reviewer_name,
        action=req.verdict,
        comment=req.comment,
    )
    return {
        "reviewer_name": req.reviewer_name,
        "reviewer_email": req.reviewer_email,
        "verdict": req.verdict,
        "comment": req.comment,
        "previous_hash": req.previous_hash,
        "signature_hash": sig,
        "created_at": datetime.now(UTC).isoformat(),
    }


@router.post("/package/verify")
async def verify_package(pkg: SwanGoPackageV1) -> dict[str, Any]:
    valid = verify_swango_package(pkg)
    if not valid:
        raise HTTPException(status_code=422, detail="Package SHA-256 integrity check failed.")
    return {"valid": True, "schema_version": pkg.schema_version, "payload_sha256": pkg.payload_sha256}
