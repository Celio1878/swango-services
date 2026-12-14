"""Health and deep local readiness endpoints (SQLite WAL, DuckDB, Ollama, GPU VRAM, APScheduler, Disk)."""

from __future__ import annotations

import shutil
from typing import Any

from fastapi import APIRouter

from src.ai.ollama_client import OllamaLLMProvider, get_gpu_telemetry
from src.config import get_settings
from src.core.db import check_db_integrity, get_engine
from src.etl.duckdb_loader import check_duckdb_ready
from src.scheduler.worker import local_etl_scheduler

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "swango-services",
        "version": "2.0.0",
        "mode": "local-first",
        "market_scope": "B3-first",
        "modalities": ["text", "documents", "graphs"],
    }


@router.get("/health/ready")
async def readiness_check() -> dict[str, Any]:
    cfg = get_settings()
    db_ok, db_detail = check_db_integrity(get_engine())
    duck_ok, duck_detail, duck_tables = check_duckdb_ready(cfg.effective_duckdb_path)
    gpu = get_gpu_telemetry()

    ollama_ok = False
    ollama_models: list[dict[str, Any]] = []
    provider = OllamaLLMProvider(cfg, timeout_sec=2.0)
    try:
        listed = await provider.list_models(timeout_sec=2.0, max_attempts=1)
        ollama_ok = any(m.available for m in listed)
        ollama_models = [
            {
                "name": m.name,
                "role": m.role,
                "available": m.available,
                "supports_vision": m.supports_vision,
                "size_bytes": m.size_bytes,
            }
            for m in listed
        ]
    except Exception:  # noqa: BLE001
        ollama_ok = False
    finally:
        await provider.aclose()

    disk = shutil.disk_usage(cfg.data_dir if cfg.data_dir.exists() else ".")
    free_gb = round(disk.free / (1024**3), 2)

    return {
        "status": "ready" if (db_ok and duck_ok) else "degraded",
        "service": "swango-services",
        "sqlite": {"ok": db_ok, "detail": db_detail},
        "duckdb": {"ok": duck_ok, "detail": duck_detail, "tables": duck_tables},
        "ollama": {
            "ok": ollama_ok,
            "url": cfg.ollama_url,
            "models": ollama_models,
        },
        "gpu": gpu,
        "scheduler": local_etl_scheduler.status_dict(),
        "disk_free_gb": free_gb,
    }
