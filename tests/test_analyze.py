"""Tests for the analyze objective: graph behavior + POST /v1/analyze."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.agent.graph import build_graph, run_agent
from app.core.config import Provider
from app.schemas.requests import ModelPrefs
from tests.conftest import PPTX_KEY, FixtureAdapter, make_ctx

pytestmark = pytest.mark.asyncio


def _adapters(**kw: object) -> dict[Provider, FixtureAdapter]:
    return {
        "anthropic": FixtureAdapter("anthropic", **kw),  # type: ignore[arg-type]
        "openai": FixtureAdapter("openai", **kw),  # type: ignore[arg-type]
    }


async def _run_analyze(ctx, *, criteria, subject="Our serverless architecture"):
    return await run_agent(
        build_graph(),
        ctx,
        request_id="r",
        query="AWS Well-Architected Framework",
        profile="audit",
        model_prefs=ModelPrefs(),
        recency_days=None,
        max_sources=6,
        path="multi_step",
        seed_usage=[],
        seed_warnings=[],
        objective="analyze",
        criteria=criteria,
        subject=subject,
        reference="AWS Well-Architected Framework",
    )


# --- graph-level -------------------------------------------------------------


async def test_criteria_derived_when_absent() -> None:
    adapters = _adapters(criteria_out=["security", "cost", "reliability"])
    ctx = make_ctx(adapters)
    env = await _run_analyze(ctx, criteria=None)
    assert any(u.task == "planning" for u in env.usage.models_used)
    crits = {b.data.get("criterion") for b in env.blocks if b.data}
    assert {"security", "cost", "reliability"}.issubset(crits)


async def test_subject_claims_exempt_but_flagged_user_input() -> None:
    adapters = _adapters(criteria_out=["security"], ratings={"security": "strong"})
    ctx = make_ctx(adapters)
    env = await _run_analyze(ctx, criteria=["security"])
    user_input_blocks = [b for b in env.blocks if (b.data or {}).get("basis") == "user_input"]
    assert user_input_blocks  # finding restating subject is kept + flagged
    # ...and such blocks are never cited (citation-safe: only standards are cited).
    flagged_ids = {b.block_id for b in user_input_blocks}
    cited_ids = {bid for c in env.citations for bid in c.block_ids}
    assert flagged_ids.isdisjoint(cited_ids)


async def test_ungrounded_standard_drops_criterion() -> None:
    adapters = _adapters(criteria_out=["security", "cost"], support="no")
    ctx = make_ctx(adapters)
    env = await _run_analyze(ctx, criteria=["security", "cost"])
    assert any(w.startswith("criterion_dropped:") for w in env.warnings)
    # Dropped criteria contribute no blocks.
    assert env.blocks == []


async def test_ratings_present_in_stat_blocks() -> None:
    adapters = _adapters(
        criteria_out=["security", "cost"], ratings={"security": "strong", "cost": "gap"}
    )
    ctx = make_ctx(adapters)
    env = await _run_analyze(ctx, criteria=["security", "cost"])
    ratings = {
        b.data.get("rating")
        for b in env.blocks
        if b.data and b.data.get("kind") == "rating"
    }
    assert "strong" in ratings
    assert "gap" in ratings


async def test_analyze_coverage_is_kept_over_total() -> None:
    adapters = _adapters(criteria_out=["security", "cost"], ratings={"security": "strong"})
    ctx = make_ctx(adapters)
    env = await _run_analyze(ctx, criteria=["security", "cost"])
    assert env.quality.coverage == 1.0  # both criteria grounded


# --- endpoint ----------------------------------------------------------------


async def test_analyze_sync_small_returns_envelope(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/analyze",
        headers={"X-API-Key": PPTX_KEY},
        json={
            "subject": "Our microservice platform on Kubernetes",
            "reference": "CNCF cloud-native best practices",
            "criteria": ["security", "observability"],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["profile"] == "audit"
    assert body["blocks"]
    assert all(b["data"].get("criterion") for b in body["blocks"])


async def test_analyze_over_three_criteria_returns_202(client: AsyncClient, app) -> None:
    resp = await client.post(
        "/v1/analyze",
        headers={"X-API-Key": PPTX_KEY},
        json={
            "subject": "subject text",
            "reference": "some standard",
            "criteria": ["a", "b", "c", "d"],
        },
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    record = await app.state.jobs.get(job_id)
    assert record["kind"] == "analyze"
    result = await client.get(f"/v1/jobs/{job_id}/result", headers={"X-API-Key": PPTX_KEY})
    assert result.status_code == 200
    assert result.json()["profile"] == "audit"


async def test_analyze_no_criteria_is_async(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/analyze",
        headers={"X-API-Key": PPTX_KEY},
        json={"subject": "derive criteria subject", "reference": "industry standards"},
    )
    assert resp.status_code == 202


async def test_analyze_validation_subject_too_short(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/analyze",
        headers={"X-API-Key": PPTX_KEY},
        json={"subject": "ab", "reference": "a valid reference"},
    )
    assert resp.status_code == 422


async def test_analyze_cache_criteria_sensitivity(client: AsyncClient) -> None:
    base = {"subject": "cache subject here", "reference": "cache standard"}
    a1 = await client.post(
        "/v1/analyze", headers={"X-API-Key": PPTX_KEY}, json={**base, "criteria": ["security"]}
    )
    a2 = await client.post(
        "/v1/analyze", headers={"X-API-Key": PPTX_KEY}, json={**base, "criteria": ["security"]}
    )
    b1 = await client.post(
        "/v1/analyze", headers={"X-API-Key": PPTX_KEY}, json={**base, "criteria": ["cost"]}
    )
    assert a1.json()["request_id"] == a2.json()["request_id"]  # cache hit
    assert b1.json()["request_id"] != a1.json()["request_id"]  # different criteria -> new
