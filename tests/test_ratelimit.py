"""Rate limiting: under/over the per-consumer window + Retry-After header."""

from __future__ import annotations

import fakeredis.aioredis
import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from tests.conftest import PPTX_KEY, FixtureAdapter, build_test_app

pytestmark = pytest.mark.asyncio


def _adapters() -> dict:
    return {"anthropic": FixtureAdapter("anthropic"), "openai": FixtureAdapter("openai")}


async def test_rate_limit_allows_under_and_blocks_over() -> None:
    settings = Settings(allow_missing_provider_keys=True, rate_limit_per_min_override=2)
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    app = build_test_app(settings, _adapters(), redis)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.get("/v1/meta", headers={"X-API-Key": PPTX_KEY})
        r2 = await client.get("/v1/meta", headers={"X-API-Key": PPTX_KEY})
        r3 = await client.get("/v1/meta", headers={"X-API-Key": PPTX_KEY})

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers
    assert int(r3.headers["Retry-After"]) >= 1


async def test_rate_limit_disabled_when_zero() -> None:
    settings = Settings(allow_missing_provider_keys=True, rate_limit_per_min_override=0)
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    app = build_test_app(settings, _adapters(), redis)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        for _ in range(5):
            resp = await client.get("/v1/meta", headers={"X-API-Key": PPTX_KEY})
            assert resp.status_code == 200
