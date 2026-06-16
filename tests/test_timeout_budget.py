"""Timeout budget: a long-running request returns 504 with the request_id."""

from __future__ import annotations

import asyncio
from typing import Any

import fakeredis.aioredis
import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Provider, Settings
from app.core.models.base import CompletionResult, ModelAdapter
from app.services.jobs import JobStatus
from tests.conftest import build_test_app

pytestmark = pytest.mark.asyncio


class _SlowAdapter(ModelAdapter):
    """Adapter that sleeps long enough to blow the request timeout budget."""

    def __init__(self, provider: Provider) -> None:
        self.provider = provider

    async def complete(
        self, *, model: str, system: str, prompt: str, max_tokens: int = 1024
    ) -> CompletionResult:
        await asyncio.sleep(2.0)
        return CompletionResult(text="late")

    async def complete_structured(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        max_tokens: int = 1024,
    ) -> tuple[dict[str, Any], CompletionResult]:
        await asyncio.sleep(2.0)
        return {}, CompletionResult(text="late")


async def test_timeout_returns_504_with_request_id() -> None:
    settings = Settings(allow_missing_provider_keys=True, request_timeout_seconds=0.2)
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    adapters: dict[Provider, ModelAdapter] = {
        "anthropic": _SlowAdapter("anthropic"),
        "openai": _SlowAdapter("openai"),
    }
    app = build_test_app(settings, adapters, redis)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/insights",
            headers={"X-API-Key": "dev-key-internal-pptx"},
            json={"query": "a slow grounded query", "profile": "summary"},
        )

    assert resp.status_code == 504
    body = resp.json()
    assert body["request_id"]
    assert resp.headers["X-Request-Id"] == body["request_id"]
    # Partial persisted as failed-job semantics.
    job_id = body.get("job_id")
    assert job_id
    record = await app.state.jobs.get(job_id)
    assert record["status"] == JobStatus.FAILED.value
