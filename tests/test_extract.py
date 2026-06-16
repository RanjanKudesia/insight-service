"""Extract endpoint + service happy path (mocked Tavily)."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.services.extract import extract_urls
from tests.conftest import PPTX_KEY, StubTavily

pytestmark = pytest.mark.asyncio


async def test_extract_service_builds_blocks_and_citations() -> None:
    env = await extract_urls(
        request_id="r1",
        urls=["https://a.com", "https://b.com"],
        profile="raw",
        client=StubTavily(),
    )
    assert len(env.citations) == 2
    assert env.citations[0].url == "https://a.com"
    # Two paragraphs -> two blocks per source.
    assert len(env.blocks) == 4
    assert env.usage.tavily_credits == 2.0
    # Every citation references real block ids.
    block_ids = {b.block_id for b in env.blocks}
    for cite in env.citations:
        assert set(cite.block_ids).issubset(block_ids)


async def test_extract_records_failures() -> None:
    env = await extract_urls(
        request_id="r2",
        urls=["https://ok.com", "https://bad.com"],
        profile="raw",
        client=StubTavily(fail_urls={"https://bad.com"}),
    )
    assert len(env.citations) == 1
    assert any("bad.com" in w for w in env.warnings)


async def test_extract_endpoint_happy_path(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/extract",
        headers={"X-API-Key": PPTX_KEY},
        json={"urls": ["https://example.com"], "profile": "raw"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["profile"] == "raw"
    assert len(body["citations"]) == 1
    assert resp.headers["X-Request-Id"] == body["request_id"]


async def test_extract_endpoint_cached(client: AsyncClient) -> None:
    payload = {"urls": ["https://example.com"], "profile": "raw"}
    first = await client.post("/v1/extract", headers={"X-API-Key": PPTX_KEY}, json=payload)
    second = await client.post("/v1/extract", headers={"X-API-Key": PPTX_KEY}, json=payload)
    # Same request_id proves the second response came from cache.
    assert first.json()["request_id"] == second.json()["request_id"]


async def test_extract_large_input_returns_job(client: AsyncClient) -> None:
    urls = [f"https://example.com/{i}" for i in range(6)]
    resp = await client.post(
        "/v1/extract",
        headers={"X-API-Key": PPTX_KEY},
        json={"urls": urls, "profile": "raw"},
    )
    assert resp.status_code == 202
    assert "job_id" in resp.json()
