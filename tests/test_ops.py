"""Ops surface: /metrics, OTel no-op, graceful-shutdown drain, media section_index, evals."""

from __future__ import annotations

import fakeredis.aioredis
import pytest
from httpx import AsyncClient

from app.agent.graph import build_graph, run_agent
from app.core.config import Provider
from app.schemas.requests import ModelPrefs
from app.services.jobs import JobStatus, JobStore
from tests.conftest import (
    PPTX_KEY,
    FixtureAdapter,
    StubTavily,
    make_ctx,
    make_media_fetcher,
)

pytestmark = pytest.mark.asyncio


# --- /metrics ----------------------------------------------------------------


async def test_metrics_endpoint_live(client: AsyncClient) -> None:
    # Generate at least one labelled request first.
    await client.get("/v1/meta", headers={"X-API-Key": PPTX_KEY})
    resp = await client.get("/metrics")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    body = resp.text
    assert "insight_requests_total" in body
    assert "insight_circuit_breaker_state" in body


# --- OTel no-op without env --------------------------------------------------


async def test_no_trace_header_without_otel(client: AsyncClient) -> None:
    resp = await client.get("/healthz")
    assert resp.status_code == 200
    # No OTLP endpoint configured -> no real trace -> header omitted.
    assert "X-Trace-Id" not in resp.headers
    assert "X-Request-Id" in resp.headers


# --- graceful shutdown -------------------------------------------------------


async def test_drain_inflight_marks_interrupted() -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = JobStore(redis, ttl_seconds=60)
    running = await store.create("insights")
    await store.mark_running(running)
    done = await store.create("insights")
    await store.mark_succeeded(done, {"ok": True})

    count = await store.drain_inflight()
    assert count == 1
    assert (await store.get(running))["status"] == JobStatus.INTERRUPTED.value
    # Completed jobs are untouched.
    assert (await store.get(done))["status"] == JobStatus.SUCCEEDED.value


# --- MediaRef.section_index --------------------------------------------------


def _adapters() -> dict[Provider, FixtureAdapter]:
    return {"anthropic": FixtureAdapter("anthropic"), "openai": FixtureAdapter("openai")}


async def test_media_section_index_set_for_content() -> None:
    ctx = make_ctx(
        _adapters(),
        tavily=StubTavily(n_images=2),
        media_fetcher=make_media_fetcher(),
    )
    env = await run_agent(
        build_graph(),
        ctx,
        request_id="r",
        query="renewables",
        profile="pptx",
        model_prefs=ModelPrefs(),
        recency_days=None,
        max_sources=6,
        path="simple",
        seed_usage=[],
        seed_warnings=[],
        objective="content",
        sections=["Solar", "Wind"],
        tone="neutral",
        include_media=True,
        plan=["Solar", "Wind"],
    )
    assert env.media
    # Every media ref is stamped with a valid section index for slide mapping.
    indices = {m.section_index for m in env.media}
    assert indices == {0, 1}


async def test_media_section_index_none_for_insight() -> None:
    ctx = make_ctx(_adapters(), media_fetcher=make_media_fetcher())
    env = await run_agent(
        build_graph(),
        ctx,
        request_id="r",
        query="insight query",
        profile="summary",
        model_prefs=ModelPrefs(),
        recency_days=None,
        max_sources=5,
        path="simple",
        seed_usage=[],
        seed_warnings=[],
        objective="insight",
    )
    # Insight objective does not set section_index (stays None).
    assert all(m.section_index is None for m in env.media)


# --- eval harness stub-mode run ----------------------------------------------


async def test_eval_harness_stub_passes() -> None:
    from evals.run_evals import _run

    failed = await _run()
    assert failed == 0
