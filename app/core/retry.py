"""Jittered backoff retry for transient upstream errors.

Used for Tavily (httpx-based) calls. The provider SDKs (Anthropic/OpenAI) have
their own native retry, so they pass `max_retries` to their clients instead.
Retries only transient signals: HTTP 429 / 5xx and transport errors. Honors a
`Retry-After` header when present.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable

import httpx

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    if response is None:
        return None
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status in _RETRYABLE_STATUS


async def with_retries[T](
    fn: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 2,
    base_delay: float = 0.2,
    max_delay: float = 5.0,
) -> T:
    """Call `fn`, retrying transient failures with jittered exponential backoff."""
    attempt = 0
    while True:
        try:
            return await fn()
        except Exception as exc:
            if attempt >= max_retries or not _is_retryable(exc):
                raise
            delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(0, base_delay)
            retry_after = _retry_after_seconds(exc)
            if retry_after is not None:
                delay = max(delay, retry_after)
            await asyncio.sleep(delay)
            attempt += 1
