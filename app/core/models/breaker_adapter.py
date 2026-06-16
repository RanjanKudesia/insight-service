"""Circuit-breaker wrapper around a provider ModelAdapter.

When the provider's breaker is open the call is short-circuited by raising
`ProviderError` *before* any network I/O — so the existing fallback path in
`call_structured` / the summarize service routes straight to the other provider
at the same tier and appends a warning. Real provider failures are recorded so
the breaker can open; successes reset it. Token usage is reported to metrics.
"""

from __future__ import annotations

from typing import Any

from app.core.circuit_breaker import _BaseBreaker
from app.core.models.base import CompletionResult, ModelAdapter, ProviderError
from app.observability import metrics


class BreakerAdapter(ModelAdapter):
    """Decorates a ModelAdapter with breaker checks + provider metrics."""

    def __init__(self, inner: ModelAdapter, breaker: _BaseBreaker) -> None:
        self._inner = inner
        self._breaker = breaker
        self.provider = inner.provider

    def _guard(self) -> None:
        if not self._breaker.allow():
            raise ProviderError(self.provider, "circuit_open")

    def _on_success(self, task_model: str, result: CompletionResult) -> None:
        self._breaker.record_success()

    async def complete(
        self, *, model: str, system: str, prompt: str, max_tokens: int = 1024
    ) -> CompletionResult:
        self._guard()
        try:
            result = await self._inner.complete(
                model=model, system=system, prompt=prompt, max_tokens=max_tokens
            )
        except ProviderError:
            self._breaker.record_failure()
            raise
        self._breaker.record_success()
        return result

    async def complete_structured(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        max_tokens: int = 1024,
    ) -> tuple[dict[str, Any], CompletionResult]:
        self._guard()
        try:
            parsed, result = await self._inner.complete_structured(
                model=model, system=system, prompt=prompt, schema=schema, max_tokens=max_tokens
            )
        except ProviderError:
            self._breaker.record_failure()
            raise
        self._breaker.record_success()
        metrics.record_provider_tokens(
            self.provider, model, result.input_tokens, result.output_tokens
        )
        return parsed, result
