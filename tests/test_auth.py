"""Auth dependency behavior via the API."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from tests.conftest import AUDIT_KEY, PPTX_KEY

pytestmark = pytest.mark.asyncio


async def test_missing_key_401(client: AsyncClient) -> None:
    resp = await client.get("/v1/meta")
    assert resp.status_code == 401


async def test_unknown_key_401(client: AsyncClient) -> None:
    resp = await client.get("/v1/meta", headers={"X-API-Key": "nope"})
    assert resp.status_code == 401


async def test_known_key_resolves_consumer(client: AsyncClient) -> None:
    resp = await client.get("/v1/meta", headers={"X-API-Key": PPTX_KEY})
    assert resp.status_code == 200
    assert resp.json()["consumer"]["id"] == "internal-pptx"


async def test_audit_consumer(client: AsyncClient) -> None:
    resp = await client.get("/v1/meta", headers={"X-API-Key": AUDIT_KEY})
    assert resp.status_code == 200
    body = resp.json()
    assert body["consumer"]["allowed_providers"] == ["anthropic"]


async def test_health_endpoints_open(client: AsyncClient) -> None:
    assert (await client.get("/healthz")).status_code == 200
    # readyz pings fakeredis successfully
    ready = await client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"


async def test_request_id_header(client: AsyncClient) -> None:
    resp = await client.get("/healthz")
    assert "X-Request-Id" in resp.headers
