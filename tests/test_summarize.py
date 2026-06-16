"""Summarize endpoint + service (mocked LLM + Tavily), incl. fallback."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.core.config import CONSUMERS, Provider, Settings
from app.core.models.router import ModelRouter
from app.schemas.requests import ModelPrefs
from app.services.summarize import summarize_text
from tests.conftest import PPTX_KEY, StubAdapter

pytestmark = pytest.mark.asyncio

PPTX = CONSUMERS["dev-key-internal-pptx"]


def _router(anthropic_fail: bool = False) -> tuple[ModelRouter, dict[Provider, StubAdapter]]:
    settings = Settings(allow_missing_provider_keys=True)
    adapters: dict[Provider, StubAdapter] = {
        "anthropic": StubAdapter("anthropic", fail=anthropic_fail),
        "openai": StubAdapter("openai"),
    }
    return ModelRouter(settings, adapters), adapters  # type: ignore[arg-type]


async def test_summarize_service_builds_blocks() -> None:
    router, _ = _router()
    env = await summarize_text(
        request_id="r1",
        text="Some long text to summarize.",
        max_points=2,
        profile="summary",
        prefs=ModelPrefs(provider="anthropic", tier="balanced"),
        consumer=PPTX,
        router=router,
    )
    # heading + overview + at most max_points key-point blocks
    assert env.blocks[0].type == "heading"
    assert env.blocks[1].type == "text"
    point_blocks = [b for b in env.blocks if b.block_id.startswith("p")]
    assert len(point_blocks) == 2
    assert env.usage.models_used[0].provider == "anthropic"
    assert env.usage.models_used[0].input_tokens == 12


async def test_summarize_falls_back_on_provider_error() -> None:
    router, adapters = _router(anthropic_fail=True)
    env = await summarize_text(
        request_id="r2",
        text="text",
        max_points=3,
        profile="summary",
        prefs=ModelPrefs(provider="anthropic", tier="balanced"),
        consumer=PPTX,
        router=router,
    )
    # Used openai after anthropic failed; warnings record the fallback.
    assert env.usage.models_used[0].provider == "openai"
    assert any("failed" in w for w in env.warnings)
    assert any("Fell back" in w for w in env.warnings)
    assert adapters["openai"].calls  # openai was actually invoked


async def test_summarize_endpoint_happy_path(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/summarize",
        headers={"X-API-Key": PPTX_KEY},
        json={
            "text": "A reasonably long piece of text.",
            "max_points": 3,
            "profile": "summary",
            "model_prefs": {"provider": "auto", "tier": "balanced"},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["blocks"][0]["type"] == "heading"
    assert body["usage"]["models_used"][0]["model"] == "claude-sonnet-4-6"


async def test_summarize_from_urls_extracts_first(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/summarize",
        headers={"X-API-Key": PPTX_KEY},
        json={"urls": ["https://example.com"], "profile": "summary"},
    )
    assert resp.status_code == 200
    assert resp.json()["blocks"][0]["type"] == "heading"


async def test_summarize_requires_text_or_urls(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/summarize", headers={"X-API-Key": PPTX_KEY}, json={"profile": "summary"}
    )
    assert resp.status_code == 422


async def test_summarize_override_denied_returns_422(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/summarize",
        headers={"X-API-Key": PPTX_KEY},
        json={
            "text": "text",
            "model_prefs": {"overrides": {"summarize": "bogus-model"}},
        },
    )
    assert resp.status_code == 422
