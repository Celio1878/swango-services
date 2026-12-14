"""SwanGo Desktop Orchestrator CLI (`uv run swango ...`)."""

from __future__ import annotations

import asyncio
import json
from datetime import date, timedelta
from pathlib import Path

import httpx
import typer
import uvicorn

from src.ai.ollama_client import OllamaLLMProvider, get_gpu_telemetry
from src.config import get_settings
from src.core.db import check_db_integrity, get_engine
from src.etl.duckdb_loader import check_duckdb_ready
from src.etl.pipeline import run_pipeline

cli = typer.Typer(help="SwanGo Local-First Desktop Orchestrator CLI (100% free, zero-cloud, Apache-2.0)")


@cli.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", help="Loopback bind host (strictly 127.0.0.1 recommended)"),
    port: int = typer.Option(8020, help="HTTP port"),
    reload: bool = typer.Option(False, help="Enable uvicorn auto-reload"),
) -> None:
    """Start the SwanGo local desktop API on http://127.0.0.1:8020."""
    uvicorn.run("src.main:app", host=host, port=port, reload=reload)


@cli.command("health")
def health(url: str = typer.Option("http://127.0.0.1:8020", help="Orchestrator base URL")) -> None:
    """Probe running SwanGo desktop orchestrator `/health/ready`."""
    resp = httpx.get(f"{url.rstrip('/')}/health/ready", timeout=10.0, trust_env=False)
    resp.raise_for_status()
    typer.echo(json.dumps(resp.json(), indent=2, ensure_ascii=False))


@cli.command("doctor")
def doctor() -> None:
    """Diagnose local SQLite WAL, embedded DuckDB, NVIDIA GPU VRAM, and host Ollama models."""
    cfg = get_settings()
    db_ok, db_detail = check_db_integrity(get_engine(cfg))
    duck_ok, duck_detail, duck_tables = check_duckdb_ready(cfg.effective_duckdb_path)
    gpu = get_gpu_telemetry()

    async def _check_ollama() -> tuple[bool, list[dict[str, object]]]:
        provider = OllamaLLMProvider(cfg)
        try:
            models = await provider.list_models()
            return True, [
                {"name": m.name, "role": m.role, "available": m.available, "vision": m.supports_vision}
                for m in models
            ]
        except Exception:  # noqa: BLE001
            return False, []
        finally:
            await provider.aclose()

    ollama_ok, ollama_models = asyncio.run(_check_ollama())
    report = {
        "service": "swango-services",
        "version": "2.0.0",
        "sqlite": {"ok": db_ok, "detail": db_detail},
        "duckdb": {"ok": duck_ok, "detail": duck_detail, "tables": duck_tables},
        "gpu": gpu,
        "ollama": {"ok": ollama_ok, "url": cfg.ollama_url, "models": ollama_models},
    }
    typer.echo(json.dumps(report, indent=2, ensure_ascii=False))


@cli.command("etl")
def run_local_etl(
    target_date: str = typer.Option("", help="Target B3 trading date YYYY-MM-DD (defaults to yesterday)"),
    include_filings: bool = typer.Option(False, help="Include full CVM DFP/ITR/FII and SEC EDGAR refresh"),
    skip_el: bool = typer.Option(False, help="Skip network extract/load and run dbt-duckdb + SQLite sync only"),
) -> None:
    """Run local zero-cloud Python EL -> dbt-duckdb build/test -> SQLite WAL hot-cache sync."""
    dt = date.fromisoformat(target_date) if target_date else (date.today() - timedelta(days=1))
    summary = asyncio.run(
        run_pipeline(
            target_date=dt,
            skip_el=skip_el,
            include_annual_filings=include_filings,
            dbt_target="local",
        )
    )
    typer.echo(json.dumps(summary, indent=2, ensure_ascii=False))


@cli.command("export-openapi")
def export_openapi(
    output: Path = typer.Option(Path("openapi.json"), help="Output path for OpenAPI 3.1 JSON schema"),
) -> None:
    """Export FastAPI OpenAPI schema for typed web client codegen (`openapi-typescript`)."""
    from src.main import app

    schema = app.openapi()
    output.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    typer.echo(f"Exported OpenAPI schema ({len(schema.get('paths', {}))} paths) to {output}")


if __name__ == "__main__":
    cli()
