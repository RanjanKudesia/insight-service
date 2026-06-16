"""Endpoint tests for POST /v1/insights (mocked providers)."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.services.jobs import JobStatus
from tests.conftest import PPTX_KEY

pytestmark = pytest.mark.asyncio


async def test_sync_simple_returns_envelope(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/insights",
        headers={"X-API-Key": PPTX_KEY},
        json={"query": "what is the capital of france", "profile": "summary"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"]
    assert body["profile"] == "summary"
    assert body["blocks"]
    assert body["citations"]
    assert body["quality"]["grounding_score"] is not None
    assert resp.headers["X-Request-Id"] == body["request_id"]


async def test_auth_required(client: AsyncClient) -> None:
    resp = await client.post("/v1/insights", json={"query": "hello world"})
    assert resp.status_code == 401


async def test_query_too_short_422(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/insights", headers={"X-API-Key": PPTX_KEY}, json={"query": "ab"}
    )
    assert resp.status_code == 422


async def test_max_sources_over_limit_422(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/insights",
        headers={"X-API-Key": PPTX_KEY},
        json={"query": "valid query here", "max_sources": 11},
    )
    assert resp.status_code == 422


async def test_multi_step_returns_202_and_job_completes(client: AsyncClient, app) -> None:
    # "compare" routes to multi_step -> async job.
    resp = await client.post(
        "/v1/insights",
        headers={"X-API-Key": PPTX_KEY},
        json={"query": "compare python and go for backends", "profile": "summary"},
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    # Background task runs within the ASGI request lifecycle.
    record = await app.state.jobs.get(job_id)
    assert record is not None

    status_resp = await client.get(f"/v1/jobs/{job_id}", headers={"X-API-Key": PPTX_KEY})
    assert status_resp.status_code == 200

    result_resp = await client.get(
        f"/v1/jobs/{job_id}/result", headers={"X-API-Key": PPTX_KEY}
    )
    assert result_resp.status_code == 200
    body = result_resp.json()
    assert body["blocks"]
    assert body["profile"] == "summary"


async def test_grounded_result_is_cached(client: AsyncClient) -> None:
    payload = {"query": "stable grounded query", "profile": "summary"}
    first = await client.post("/v1/insights", headers={"X-API-Key": PPTX_KEY}, json=payload)
    second = await client.post("/v1/insights", headers={"X-API-Key": PPTX_KEY}, json=payload)
    assert first.status_code == 200
    assert second.status_code == 200
    # Cache hit -> identical request_id (no re-run).
    assert first.json()["request_id"] == second.json()["request_id"]


async def test_job_kind_is_insights(client: AsyncClient, app) -> None:
    resp = await client.post(
        "/v1/insights",
        headers={"X-API-Key": PPTX_KEY},
        json={"query": "compare a and b in depth"},
    )
    job_id = resp.json()["job_id"]
    record = await app.state.jobs.get(job_id)
    assert record["kind"] == "insights"
    assert record["status"] in {
        JobStatus.PENDING.value,
        JobStatus.RUNNING.value,
        JobStatus.SUCCEEDED.value,
    }


async def test_meta_includes_agent_info(client: AsyncClient) -> None:
    resp = await client.get("/v1/meta", headers={"X-API-Key": PPTX_KEY})
    assert resp.status_code == 200
    agent = resp.json()["agent"]
    assert agent["paths"] == ["simple", "multi_step"]
    assert agent["grounding_threshold"] == 0.6
    assert "max_gather_loops" in agent["caps"]
