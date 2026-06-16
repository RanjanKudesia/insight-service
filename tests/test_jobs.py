"""Job store lifecycle + jobs endpoints."""

from __future__ import annotations

import fakeredis.aioredis
import pytest
from httpx import AsyncClient

from app.services.jobs import JobStatus, JobStore
from tests.conftest import PPTX_KEY

pytestmark = pytest.mark.asyncio


async def test_job_lifecycle() -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = JobStore(redis, ttl_seconds=60)

    job_id = await store.create("extract")
    record = await store.get(job_id)
    assert record is not None
    assert record["status"] == JobStatus.PENDING.value

    await store.mark_running(job_id)
    assert (await store.get(job_id))["status"] == JobStatus.RUNNING.value

    await store.mark_succeeded(job_id, {"ok": True})
    done = await store.get(job_id)
    assert done["status"] == JobStatus.SUCCEEDED.value
    assert done["result"] == {"ok": True}


async def test_job_failure() -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = JobStore(redis, ttl_seconds=60)
    job_id = await store.create("summarize")
    await store.mark_failed(job_id, "boom")
    rec = await store.get(job_id)
    assert rec["status"] == JobStatus.FAILED.value
    assert rec["error"] == "boom"


async def test_get_unknown_job_returns_none() -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = JobStore(redis, ttl_seconds=60)
    assert await store.get("missing") is None


async def test_jobs_endpoint_unknown_404(client: AsyncClient) -> None:
    resp = await client.get("/v1/jobs/missing", headers={"X-API-Key": PPTX_KEY})
    assert resp.status_code == 404


async def test_async_extract_end_to_end(client: AsyncClient, app) -> None:
    """Large extract -> 202 + job_id; background task runs; result retrievable."""
    urls = [f"https://example.com/{i}" for i in range(6)]
    resp = await client.post(
        "/v1/extract", headers={"X-API-Key": PPTX_KEY}, json={"urls": urls, "profile": "raw"}
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    # The background task runs the job directly against the store.
    record = await app.state.jobs.get(job_id)
    assert record is not None

    status_resp = await client.get(f"/v1/jobs/{job_id}", headers={"X-API-Key": PPTX_KEY})
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] in {
        JobStatus.PENDING.value,
        JobStatus.RUNNING.value,
        JobStatus.SUCCEEDED.value,
    }

    result_resp = await client.get(
        f"/v1/jobs/{job_id}/result", headers={"X-API-Key": PPTX_KEY}
    )
    assert result_resp.status_code == 200
    body = result_resp.json()
    assert len(body["citations"]) == 6
