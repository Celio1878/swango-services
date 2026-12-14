"""HTTP middlewares for Private Network Access (PNA), strict Origin CSRF protection, and correlation IDs."""

from __future__ import annotations

import re
from uuid import uuid4

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


def is_allowed_origin(
    origin: str | None,
    allowed_origins: set[str],
    origin_regex: re.Pattern[str] | None = None,
) -> bool:
    """Return True if Origin matches either explicit allowlist or configured regex."""
    if not origin:
        return False
    normalized = origin.strip().rstrip("/")
    if normalized in allowed_origins:
        return True
    if origin_regex is not None and origin_regex.match(normalized):
        return True
    return False


class PrivateNetworkAccessMiddleware(BaseHTTPMiddleware):
    """Send `Access-Control-Allow-Private-Network: true` strictly to allowlisted origins."""

    def __init__(
        self,
        app: object,
        allowed_origins: list[str],
        allowed_origin_regex: str | None = None,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._allowed_origins = {o.strip().rstrip("/") for o in allowed_origins}
        self._origin_regex = re.compile(allowed_origin_regex) if allowed_origin_regex else None

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        origin = request.headers.get("origin")
        if (
            is_allowed_origin(origin, self._allowed_origins, self._origin_regex)
            and request.headers.get("access-control-request-private-network") == "true"
        ):
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        elif "access-control-allow-private-network" in response.headers:
            del response.headers["access-control-allow-private-network"]
        return response


class StrictOriginMiddleware(BaseHTTPMiddleware):
    """Block untrusted browser `Origin` requests to `/v1/*` (defense against localhost CSRF & DNS rebinding)."""

    def __init__(
        self,
        app: object,
        allowed_origins: list[str],
        allowed_origin_regex: str | None = None,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._allowed_origins = {o.strip().rstrip("/") for o in allowed_origins}
        self._origin_regex = re.compile(allowed_origin_regex) if allowed_origin_regex else None

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        origin = request.headers.get("origin")
        if (
            origin
            and request.url.path.startswith("/v1/")
            and not is_allowed_origin(origin, self._allowed_origins, self._origin_regex)
        ):
            return JSONResponse(
                status_code=403,
                content={
                    "detail": f"Origin '{origin}' not allowed for local SwanGo API.",
                    "error_code": "forbidden_origin",
                },
            )
        return await call_next(request)


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Bind a correlation request_id into structlog contextvars and response headers."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        req_id = request.headers.get("x-request-id") or str(uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=req_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            structlog.contextvars.clear_contextvars()
