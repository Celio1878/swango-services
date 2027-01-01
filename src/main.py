"""Main FastAPI entry point for SwanGo Local-First Desktop Orchestrator (127.0.0.1:8020, Apache-2.0)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.config import get_settings
from src.core.db import get_engine
from src.core.middleware import (
    PrivateNetworkAccessMiddleware,
    RequestIDMiddleware,
    StrictOriginMiddleware,
)
from src.core.resilience import ProviderError
from src.routers import (
    ai_router,
    finances_router,
    health_router,
    markets_router,
    ml_router,
    research_router,
    sharing_router,
    tax_reform_router,
    workspace_router,
)
from src.scheduler.worker import local_etl_scheduler

cfg = get_settings()

logging.basicConfig(
    level=cfg.log_level.upper(),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("swango.main")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_engine()
    local_etl_scheduler.start()
    logger.info("SwanGo Local Desktop Orchestrator listening on http://%s:%d (zero-cloud)", cfg.host, cfg.port)
    yield
    local_etl_scheduler.shutdown()
    logger.info("SwanGo Local Desktop Orchestrator stopped cleanly.")


app = FastAPI(
    title="SwanGo Local-First Financial Intelligence & B3 Market API",
    description=(
        "100% free, zero-cloud, Apache-2.0 desktop orchestrator: embedded dbt-duckdb warehouse, "
        "SQLite WAL vault, two-lane Ollama + CLIP Vision OCR, Local Financial RAG, Numeric Critic, "
        "NL-to-Deterministic Graph Copilot, Can-I-Buy, DARF 6015 & stateless SHA-256 sharing."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# Register in reverse Starlette execution order (last added = outermost):
# RequestID -> StrictOrigin -> CORS -> PNA (PNA outermost so disallowed CORS 400 preflights never leak PNA headers)
allowed_origins = cfg.effective_allowed_origins
app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    StrictOriginMiddleware,
    allowed_origins=allowed_origins,
    allowed_origin_regex=cfg.allowed_origin_regex,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=cfg.allowed_origin_regex,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_private_network=True,
)
app.add_middleware(
    PrivateNetworkAccessMiddleware,
    allowed_origins=allowed_origins,
    allowed_origin_regex=cfg.allowed_origin_regex,
)


@app.exception_handler(ProviderError)
async def provider_error_handler(_request: Request, exc: ProviderError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": str(exc), "error_code": "provider_unavailable"},
    )


@app.exception_handler(httpx.HTTPError)
async def httpx_error_handler(_request: Request, exc: httpx.HTTPError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": f"Upstream or local AI call failed: {exc}", "error_code": "provider_unavailable"},
    )


@app.exception_handler(TimeoutError)
async def timeout_error_handler(_request: Request, _exc: TimeoutError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Operation timed out.", "error_code": "provider_timeout"},
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception on %s %s: %s", request.method, request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error."},
    )


app.include_router(health_router)
app.include_router(markets_router)
app.include_router(ml_router)
app.include_router(finances_router)
app.include_router(research_router)
app.include_router(ai_router)
app.include_router(sharing_router)
app.include_router(tax_reform_router)
app.include_router(workspace_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.main:app",
        host=cfg.host,
        port=cfg.port,
        reload=cfg.environment == "development",
    )
