"""Adapter interface and shared types for model providers."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class CompletionResult:
    """Normalized result from a provider call."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class ProviderError(Exception):
    """Raised when a provider call fails (triggers router fallback)."""

    def __init__(self, provider: str, message: str) -> None:
        self.provider = provider
        super().__init__(f"[{provider}] {message}")


class ModelAdapter(abc.ABC):
    """Common interface implemented by each provider adapter."""

    provider: str

    @abc.abstractmethod
    async def complete(
        self, *, model: str, system: str, prompt: str, max_tokens: int = 1024
    ) -> CompletionResult:
        """Plain text completion."""

    @abc.abstractmethod
    async def complete_structured(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        max_tokens: int = 1024,
    ) -> tuple[dict[str, Any], CompletionResult]:
        """Completion constrained to a JSON schema. Returns (parsed, result)."""
