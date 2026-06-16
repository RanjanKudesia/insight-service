"""ModelRouter: resolves a task + prefs + consumer to a bound model adapter.

Resolution order:
  1. model_prefs.overrides[task]  -> validated against the allowlist (422 if invalid)
  2. provider + tier matrix       -> explicit provider
  3. auto defaults                -> provider == "auto" picks the default provider

On a provider error the caller (services) falls back to the other provider at the
same tier and appends a warning. The router exposes `fallback_for` for that.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import HTTPException, status

from app.core.config import (
    ALLOWED_MODELS,
    ConsumerConfig,
    Provider,
    Settings,
    Tier,
)
from app.core.models.base import ModelAdapter
from app.schemas.requests import ModelPrefs

# When provider == "auto", prefer Anthropic, then OpenAI.
AUTO_PROVIDER_ORDER: tuple[Provider, ...] = ("anthropic", "openai")


@dataclass(slots=True)
class BoundModel:
    """A concrete resolved model ready to be invoked."""

    task: str
    provider: Provider
    tier: Tier
    model: str
    adapter: ModelAdapter


class ModelRouter:
    """Resolves models and owns the per-provider adapter instances."""

    def __init__(self, settings: Settings, adapters: dict[Provider, ModelAdapter]) -> None:
        self._settings = settings
        self._adapters = adapters

    def _model_for(self, provider: Provider, tier: Tier) -> str:
        return self._settings.model_matrix[provider][tier]

    def _check_allowed(self, consumer: ConsumerConfig, provider: Provider, tier: Tier) -> None:
        if provider not in consumer.allowed_providers:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Consumer '{consumer.id}' is not allowed provider '{provider}'",
            )
        if tier not in consumer.allowed_tiers:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Consumer '{consumer.id}' is not allowed tier '{tier}'",
            )

    def _resolve_provider(self, prefs: ModelPrefs) -> Provider:
        if prefs.provider == "auto":
            return AUTO_PROVIDER_ORDER[0]
        return prefs.provider

    def resolve(
        self, task: str, prefs: ModelPrefs, consumer: ConsumerConfig
    ) -> BoundModel:
        tier: Tier = prefs.tier

        # 1. Overrides win, but must be in the allowlist.
        if prefs.overrides and task in prefs.overrides:
            model = prefs.overrides[task]
            if model not in ALLOWED_MODELS:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Override model '{model}' for task '{task}' is not allowed",
                )
            provider = _provider_of_model(self._settings, model)
            self._check_allowed(consumer, provider, tier)
            return BoundModel(task, provider, tier, model, self._adapters[provider])

        # 2 & 3. Provider+tier matrix (auto picks default provider).
        provider = self._resolve_provider(prefs)
        self._check_allowed(consumer, provider, tier)
        model = self._model_for(provider, tier)
        return BoundModel(task, provider, tier, model, self._adapters[provider])

    def fallback_for(
        self, bound: BoundModel, consumer: ConsumerConfig
    ) -> BoundModel | None:
        """Return the other provider at the same tier, or None if not viable."""
        other: Provider = "openai" if bound.provider == "anthropic" else "anthropic"
        if other not in consumer.allowed_providers or bound.tier not in consumer.allowed_tiers:
            return None
        if other not in self._adapters:
            return None
        model = self._model_for(other, bound.tier)
        return BoundModel(bound.task, other, bound.tier, model, self._adapters[other])


def _provider_of_model(settings: Settings, model: str) -> Provider:
    for provider, tiers in settings.model_matrix.items():
        if model in tiers.values():
            return provider
    # Should be unreachable: ALLOWED_MODELS is derived from the matrix.
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail=f"Cannot resolve provider for model '{model}'",
    )
