"""ModelRouter resolution, override validation, allowlist, fallback."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.core.config import CONSUMERS, Provider, Settings
from app.core.models.router import ModelRouter
from app.schemas.requests import ModelPrefs
from tests.conftest import StubAdapter


@pytest.fixture
def router() -> ModelRouter:
    settings = Settings(allow_missing_provider_keys=True)
    adapters: dict[Provider, StubAdapter] = {
        "anthropic": StubAdapter("anthropic"),
        "openai": StubAdapter("openai"),
    }
    return ModelRouter(settings, adapters)  # type: ignore[arg-type]


PPTX = CONSUMERS["dev-key-internal-pptx"]
AUDIT = CONSUMERS["dev-key-internal-audit"]


def test_auto_provider_defaults_to_anthropic(router: ModelRouter) -> None:
    bound = router.resolve("summarize", ModelPrefs(provider="auto", tier="balanced"), PPTX)
    assert bound.provider == "anthropic"
    assert bound.model == "claude-sonnet-4-6"


def test_explicit_provider_tier(router: ModelRouter) -> None:
    bound = router.resolve("summarize", ModelPrefs(provider="openai", tier="fast"), PPTX)
    assert bound.provider == "openai"
    assert bound.model == "gpt-4o-mini"


def test_override_valid(router: ModelRouter) -> None:
    prefs = ModelPrefs(tier="best", overrides={"summarize": "claude-opus-4-8"})
    bound = router.resolve("summarize", prefs, PPTX)
    assert bound.model == "claude-opus-4-8"
    assert bound.provider == "anthropic"


def test_override_invalid_raises_422(router: ModelRouter) -> None:
    prefs = ModelPrefs(overrides={"summarize": "not-a-real-model"})
    with pytest.raises(HTTPException) as exc:
        router.resolve("summarize", prefs, PPTX)
    assert exc.value.status_code == 422


def test_allowlist_denies_provider(router: ModelRouter) -> None:
    # audit consumer disallows openai
    prefs = ModelPrefs(provider="openai", tier="balanced")
    with pytest.raises(HTTPException) as exc:
        router.resolve("summarize", prefs, AUDIT)
    assert exc.value.status_code == 403


def test_allowlist_denies_tier(router: ModelRouter) -> None:
    # audit consumer disallows the "fast" tier
    prefs = ModelPrefs(provider="anthropic", tier="fast")
    with pytest.raises(HTTPException) as exc:
        router.resolve("summarize", prefs, AUDIT)
    assert exc.value.status_code == 403


def test_fallback_for_other_provider(router: ModelRouter) -> None:
    bound = router.resolve("summarize", ModelPrefs(provider="anthropic", tier="balanced"), PPTX)
    fallback = router.fallback_for(bound, PPTX)
    assert fallback is not None
    assert fallback.provider == "openai"
    assert fallback.model == "gpt-4o"


def test_fallback_none_when_other_provider_denied(router: ModelRouter) -> None:
    # audit consumer only allows anthropic, so no fallback target exists
    bound = router.resolve("summarize", ModelPrefs(provider="anthropic", tier="balanced"), AUDIT)
    assert router.fallback_for(bound, AUDIT) is None
