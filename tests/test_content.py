"""Tests for the content objective: graph behavior + POST /v1/content."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.agent.graph import build_graph, run_agent
from app.core.config import Provider
from app.schemas.requests import ModelPrefs
from app.services.jobs import JobStatus
from tests.conftest import (
    PPTX_KEY,
    FixtureAdapter,
    StubTavily,
    make_ctx,
    make_media_fetcher,
)

pytestmark = pytest.mark.asyncio


def _adapters(**kw: object) -> dict[Provider, FixtureAdapter]:
    return {
        "anthropic": FixtureAdapter("anthropic", **kw),  # type: ignore[arg-type]
        "openai": FixtureAdapter("openai", **kw),  # type: ignore[arg-type]
    }


async def _run_content(ctx, *, sections, include_media=False, path=None):
    path = path or ("simple" if sections else "multi_step")
    return await run_agent(
        build_graph(),
        ctx,
        request_id="r",
        query="state of the AI market",
        profile="pptx",
        model_prefs=ModelPrefs(),
        recency_days=None,
        max_sources=6,
        path=path,
        seed_usage=[],
        seed_warnings=[],
        objective="content",
        sections=sections,
        tone="neutral",
        include_media=include_media,
        plan=sections,
    )


# --- graph-level -------------------------------------------------------------


async def test_provided_sections_bypass_planner() -> None:
    ctx = make_ctx(_adapters())
    env = await _run_content(ctx, sections=["Market", "Risks"])
    # Planner did not run (no planning usage event).
    assert not any(u.task == "planning" for u in env.usage.models_used)
    assert any(u.task == "synthesis" for u in env.usage.models_used)
    assert {b.data.get("section_title") for b in env.blocks} == {"Market", "Risks"}


async def test_planned_outline_runs_planner() -> None:
    adapters = _adapters(sections_out=["Intro", "Body", "Conclusion"])
    ctx = make_ctx(adapters)
    env = await _run_content(ctx, sections=None, path="multi_step")
    assert any(u.task == "planning" for u in env.usage.models_used)
    assert {b.data.get("section_title") for b in env.blocks} == {"Intro", "Body", "Conclusion"}


async def test_pptx_blocks_have_section_metadata() -> None:
    ctx = make_ctx(_adapters())
    env = await _run_content(ctx, sections=["Alpha", "Beta"])
    assert env.blocks
    for block in env.blocks:
        assert block.data is not None
        assert "section_index" in block.data
        assert "section_title" in block.data


async def test_thin_section_warning() -> None:
    # Every bullet unsupported -> sections left with only a heading (< 2 blocks).
    ctx = make_ctx(_adapters(support="no"))
    env = await _run_content(ctx, sections=["Market", "Risks"])
    assert any(w.startswith("section_thin:") for w in env.warnings)


async def test_media_validated_and_capped_per_section() -> None:
    # 5 candidate images/section, cap 3 -> 3 per section x 2 sections = 6.
    ctx = make_ctx(
        _adapters(),
        tavily=StubTavily(n_images=5),
        media_fetcher=make_media_fetcher(),
    )
    env = await _run_content(ctx, sections=["Market", "Risks"], include_media=True)
    assert len(env.media) == 6
    assert all(m.type == "image/png" for m in env.media)
    assert all(m.source for m in env.media)  # source = page it came from


async def test_media_failure_skips_silently() -> None:
    ctx = make_ctx(
        _adapters(),
        tavily=StubTavily(n_images=5),
        media_fetcher=make_media_fetcher(fail=True),
    )
    env = await _run_content(ctx, sections=["Market", "Risks"], include_media=True)
    assert env.media == []


# --- endpoint ----------------------------------------------------------------


async def test_content_sync_small_returns_envelope(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/content",
        headers={"X-API-Key": PPTX_KEY},
        json={"topic": "renewable energy trends", "sections": ["Solar", "Wind"]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["profile"] == "pptx"
    assert body["blocks"]
    assert body["blocks"][0]["data"]["section_title"] in {"Solar", "Wind"}


async def test_content_over_four_sections_returns_202(client: AsyncClient, app) -> None:
    sections = [f"S{i}" for i in range(5)]
    resp = await client.post(
        "/v1/content",
        headers={"X-API-Key": PPTX_KEY},
        json={"topic": "big topic", "sections": sections},
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    record = await app.state.jobs.get(job_id)
    assert record["kind"] == "content"
    result = await client.get(f"/v1/jobs/{job_id}/result", headers={"X-API-Key": PPTX_KEY})
    assert result.status_code == 200
    assert result.json()["blocks"]


async def test_content_no_sections_is_async(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/content", headers={"X-API-Key": PPTX_KEY}, json={"topic": "auto outline topic"}
    )
    assert resp.status_code == 202


async def test_content_validation_too_many_sections(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/content",
        headers={"X-API-Key": PPTX_KEY},
        json={"topic": "x topic", "sections": [f"S{i}" for i in range(11)]},
    )
    assert resp.status_code == 422


async def test_content_cache_tone_sensitivity(client: AsyncClient) -> None:
    base = {"topic": "cache topic", "sections": ["A", "B"]}
    neutral_1 = await client.post(
        "/v1/content", headers={"X-API-Key": PPTX_KEY}, json={**base, "tone": "neutral"}
    )
    neutral_2 = await client.post(
        "/v1/content", headers={"X-API-Key": PPTX_KEY}, json={**base, "tone": "neutral"}
    )
    formal = await client.post(
        "/v1/content", headers={"X-API-Key": PPTX_KEY}, json={**base, "tone": "formal"}
    )
    # Same tone -> cache hit (same request_id); different tone -> different key.
    assert neutral_1.json()["request_id"] == neutral_2.json()["request_id"]
    assert formal.json()["request_id"] != neutral_1.json()["request_id"]


async def test_content_job_status_values(client: AsyncClient, app) -> None:
    resp = await client.post(
        "/v1/content", headers={"X-API-Key": PPTX_KEY}, json={"topic": "auto topic two"}
    )
    job_id = resp.json()["job_id"]
    record = await app.state.jobs.get(job_id)
    assert record["status"] in {
        JobStatus.PENDING.value,
        JobStatus.RUNNING.value,
        JobStatus.SUCCEEDED.value,
    }
