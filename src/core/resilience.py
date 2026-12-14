"""Timeouts, transient retries, per-provider circuit breakers, and untrusted input sanitization."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]")
_TAG_BREAKOUT_RE = re.compile(r"</?\s*untrusted_financial_input\s*>", re.IGNORECASE)


def sanitize_untrusted_input(text: str, *, max_chars: int = 4000) -> str:
    """Strip invisible/control characters and XML breakout tags from untrusted user/document inputs."""
    cleaned = _CONTROL_CHARS_RE.sub("", text or "")
    cleaned = _TAG_BREAKOUT_RE.sub("", cleaned)
    cleaned = cleaned.strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars]
    return cleaned


class ProviderError(RuntimeError):
    """Base error raised when a local AI or upstream public feed call fails."""


class CircuitOpenError(ProviderError):
    """Raised when a provider circuit breaker is open."""


@dataclass(slots=True)
class CircuitBreaker:
    """Consecutive-failure circuit breaker with timed half-open recovery."""

    name: str
    failure_threshold: int = 5
    recovery_timeout_sec: float = 30.0
    _failures: int = field(default=0, init=False)
    _opened_at: float | None = field(default=None, init=False)

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if (time.monotonic() - self._opened_at) >= self.recovery_timeout_sec:
            return False
        return True

    def allow_request(self) -> None:
        if self.is_open:
            raise CircuitOpenError(f"Circuit breaker '{self.name}' is open")

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._opened_at = time.monotonic()


async def run_with_resilience[T](
    operation: Callable[[], Awaitable[T]],
    *,
    breaker: CircuitBreaker,
    timeout_sec: float,
    max_attempts: int = 2,
    retry_exceptions: tuple[type[BaseException], ...] = (
        TimeoutError,
        httpx.TimeoutException,
        httpx.NetworkError,
        OSError,
    ),
) -> T:
    """Execute an async provider operation with circuit breaker, timeout, and transient retries."""
    breaker.allow_request()
    try:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=0.2, min=0.2, max=1.5),
            retry=retry_if_exception_type(retry_exceptions),
            reraise=True,
        ):
            with attempt:
                result = await asyncio.wait_for(operation(), timeout=timeout_sec)
        breaker.record_success()
        return result
    except CircuitOpenError:
        raise
    except Exception as exc:
        breaker.record_failure()
        raise ProviderError(f"{breaker.name} failed: {exc}") from exc
