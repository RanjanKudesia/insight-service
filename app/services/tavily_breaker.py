"""Circuit-breaker + retry wrapper around the Tavily client.

Lighter than the provider breaker: a consecutive-failure threshold. When open
(or on a failing call) it raises `ToolUnavailable`; the gather node catches that
and degrades gracefully (finalize with a warning) so the endpoint never 500s on
an upstream Tavily flake. Transient errors are retried with jittered backoff.
"""

from __future__ import annotations

from typing import Any

from app.core.circuit_breaker import ConsecutiveCircuitBreaker
from app.core.retry import with_retries


class ToolUnavailable(Exception):
    """Raised when a tool (Tavily) is unavailable or its breaker is open."""


class BreakerTavily:
    """Wraps a Tavily-shaped client (search + extract) with a breaker + retries."""

    def __init__(
        self, inner: Any, breaker: ConsecutiveCircuitBreaker, *, max_retries: int = 2
    ) -> None:
        self._inner = inner
        self._breaker = breaker
        self._max_retries = max_retries

    async def _call(self, coro_factory: Any) -> Any:
        if not self._breaker.allow():
            raise ToolUnavailable("tavily circuit open")
        try:
            result = await with_retries(coro_factory, max_retries=self._max_retries)
        except Exception as exc:
            self._breaker.record_failure()
            raise ToolUnavailable(str(exc)) from exc
        self._breaker.record_success()
        return result

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        include_images: bool = False,
        days: int | None = None,
    ) -> dict[str, Any]:
        return await self._call(
            lambda: self._inner.search(
                query, max_results=max_results, include_images=include_images, days=days
            )
        )

    async def extract(self, urls: list[str]) -> dict[str, Any]:
        return await self._call(lambda: self._inner.extract(urls=urls))
