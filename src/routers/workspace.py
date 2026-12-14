"""Local SQLite WAL workspace persistence, append-only SHA-256 verification events, and PBKDF2-Fernet portable backups."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from src.core.crypto import decrypt_backup_payload, encrypt_backup_payload
from src.core.db import get_engine
from src.db.models import LocalWorkspaceRow, VerificationEventRow
from src.services.verification_service import compute_event_signature, compute_payload_hash

router = APIRouter(tags=["workspace"])


class WorkspaceSaveRequest(BaseModel):
    workspace_id: str = "default"
    name: str = "Meu Workspace SwanGo"
    privacy_veil: bool = False
    state: dict[str, Any] = Field(default_factory=dict)


class VerificationEventAppendRequest(BaseModel):
    workspace_id: str = "default"
    actor_name: str = "local-owner"
    actor_role: str = "owner"
    action: str = "verified"
    comment: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


class BackupExportRequest(BaseModel):
    workspace_id: str = "default"
    passphrase: str = Field(min_length=8, max_length=256)


class BackupImportRequest(BaseModel):
    envelope: dict[str, Any]
    passphrase: str = Field(min_length=1, max_length=256)
    workspace_id: str = "default"


@router.get("/v1/workspace")
async def get_local_workspace(workspace_id: str = "default") -> dict[str, Any]:
    with Session(get_engine()) as session:
        row = session.get(LocalWorkspaceRow, workspace_id)
        if row is None:
            return {
                "workspace_id": workspace_id,
                "name": "Meu Workspace SwanGo",
                "privacy_veil": False,
                "state": {},
                "updated_at": "",
            }
        try:
            state = json.loads(row.state_json)
        except json.JSONDecodeError:
            state = {}
        return {
            "workspace_id": row.id,
            "name": row.name,
            "privacy_veil": row.privacy_veil,
            "state": state if isinstance(state, dict) else {},
            "updated_at": row.updated_at,
        }


@router.put("/v1/workspace")
async def save_local_workspace(req: WorkspaceSaveRequest) -> dict[str, Any]:
    now_iso = datetime.now(UTC).isoformat()
    with Session(get_engine()) as session:
        row = LocalWorkspaceRow(
            id=req.workspace_id,
            name=req.name,
            privacy_veil=req.privacy_veil,
            state_json=json.dumps(req.state, ensure_ascii=False),
            updated_at=now_iso,
        )
        session.merge(row)
        session.commit()
    return {
        "workspace_id": req.workspace_id,
        "name": req.name,
        "privacy_veil": req.privacy_veil,
        "updated_at": now_iso,
    }


@router.get("/v1/workspace/verification-events")
async def list_verification_events(workspace_id: str = "default") -> list[dict[str, Any]]:
    with Session(get_engine()) as session:
        rows = list(
            session.exec(
                select(VerificationEventRow)
                .where(VerificationEventRow.workspace_id == workspace_id)
                .order_by(VerificationEventRow.created_at)
            ).all()
        )
    return [r.model_dump() for r in rows]


@router.post("/v1/workspace/verification-events")
async def append_verification_event(req: VerificationEventAppendRequest) -> dict[str, Any]:
    """Append an immutable chained SHA-256 event into the local SQLite WAL audit trail."""
    with Session(get_engine()) as session:
        existing = list(
            session.exec(
                select(VerificationEventRow)
                .where(VerificationEventRow.workspace_id == req.workspace_id)
                .order_by(VerificationEventRow.created_at)
            ).all()
        )
        previous_hash = existing[-1].signature_hash if existing else "GENESIS"
        payload_sha256 = compute_payload_hash(req.payload)
        signature = compute_event_signature(
            previous_hash=previous_hash,
            payload_sha256=payload_sha256,
            actor_email=req.actor_name,
            action=req.action,
            comment=req.comment,
        )
        row = VerificationEventRow(
            workspace_id=req.workspace_id,
            actor_name=req.actor_name,
            actor_role=req.actor_role,
            action=req.action,
            comment=req.comment,
            payload_sha256=payload_sha256,
            previous_hash=previous_hash,
            signature_hash=signature,
            created_at=datetime.now(UTC).isoformat(),
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        return row.model_dump()


@router.post("/v1/backup/export")
async def export_encrypted_backup(req: BackupExportRequest) -> dict[str, Any]:
    """Export the local workspace + immutable verification chain as a PBKDF2-Fernet encrypted backup."""
    with Session(get_engine()) as session:
        ws = session.get(LocalWorkspaceRow, req.workspace_id)
        events = list(
            session.exec(
                select(VerificationEventRow).where(VerificationEventRow.workspace_id == req.workspace_id)
            ).all()
        )
    bundle = {
        "exported_at": datetime.now(UTC).isoformat(),
        "workspace": {
            "id": ws.id if ws else req.workspace_id,
            "name": ws.name if ws else "Meu Workspace SwanGo",
            "privacy_veil": ws.privacy_veil if ws else False,
            "state": json.loads(ws.state_json) if (ws and ws.state_json) else {},
        },
        "verification_events": [e.model_dump() for e in events],
    }
    try:
        return encrypt_backup_payload(bundle, req.passphrase)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/v1/backup/import")
async def import_encrypted_backup(req: BackupImportRequest) -> dict[str, Any]:
    """Decrypt and restore a passphrase-protected SwanGo PBKDF2-Fernet workspace backup."""
    try:
        bundle = decrypt_backup_payload(req.envelope, req.passphrase)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    raw_ws = bundle.get("workspace")
    ws_data: dict[str, Any] = raw_ws if isinstance(raw_ws, dict) else {}
    now_iso = datetime.now(UTC).isoformat()
    restored_events = 0

    with Session(get_engine()) as session:
        session.merge(
            LocalWorkspaceRow(
                id=req.workspace_id,
                name=str(ws_data.get("name") or "Workspace Restaurado"),
                privacy_veil=bool(ws_data.get("privacy_veil", False)),
                state_json=json.dumps(ws_data.get("state") or {}, ensure_ascii=False),
                updated_at=now_iso,
            )
        )
        for ev in bundle.get("verification_events") or []:
            if isinstance(ev, dict) and ev.get("id") and ev.get("signature_hash"):
                session.merge(
                    VerificationEventRow(
                        id=str(ev["id"]),
                        workspace_id=req.workspace_id,
                        actor_name=str(ev.get("actor_name") or "restored"),
                        actor_role=str(ev.get("actor_role") or "owner"),
                        action=str(ev.get("action") or "verified"),
                        comment=str(ev.get("comment") or ""),
                        payload_sha256=str(ev.get("payload_sha256") or ""),
                        previous_hash=str(ev.get("previous_hash") or "GENESIS"),
                        signature_hash=str(ev["signature_hash"]),
                        created_at=str(ev.get("created_at") or now_iso),
                    )
                )
                restored_events += 1
        session.commit()

    return {
        "restored": True,
        "workspace_id": req.workspace_id,
        "verification_events_restored": restored_events,
        "updated_at": now_iso,
    }
