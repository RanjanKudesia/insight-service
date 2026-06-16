"""Graph-level unit tests for the insights agent (stub adapters + tavily)."""

from __future__ import annotations

import pytest

from app.agent.graph import run_agent
from app.core.config import Provider
from app.schemas.requests import ModelPrefs
from tests.conftest import FixtureAdapter, StubTavily, make_ctx

pytestmark = pytest.mark.asyncio


def _adapters(**kw: object) -> dict[Provider, FixtureAdapter]:
    return {
        "anthropic": FixtureAdapter("anthropic", **kw),  # type: ignore[arg-type]
        "openai": FixtureAdapter("openai", **kw),  # type: ignore[arg-type]
    }


async def _run(ctx, *, query: str, path: str, profile: str = "summary"):
    from app.agent.graph import build_graph

    return await run_agent(
        build_graph(),
        ctx,
        request_id="req-1",
        query=query,
        profile=profile,  # type: ignore[arg-type]
        model_prefs=ModelPrefs(),
        recency_days=None,
        max_sources=5,
        path=path,
        seed_usage=[],
        seed_warnings=[],
    )


async def test_simple_path_end_to_end() -> None:
    adapters = _adapters(support="yes")
    ctx = make_ctx(adapters)
    env = await _run(ctx, query="what is x", path="simple")

    assert env.blocks  # blocks survived grounding
    assert env.quality.grounding_score == 1.0
    assert env.citations
    # Every citation URL must come from a gathered source.
    src_urls = {"https://src0.example.com", "https://src1.example.com"}
    for cite in env.citations:
        assert cite.url in src_urls
    # usage_events recorded for synthesis + grounding (no planner on simple).
    tasks = {u.task for u in env.usage.models_used}
    assert "synthesis" in tasks
    assert "grounding" in tasks


async def test_multi_step_path_runs_planner() -> None:
    adapters = _adapters(support="yes")
    ctx = make_ctx(adapters)
    env = await _run(ctx, query="compare x and y", path="multi_step")

    assert env.blocks
    tasks = {u.task for u in env.usage.models_used}
    assert "planning" in tasks
    assert "synthesis" in tasks


async def test_grounding_drops_unsupported_blocks() -> None:
    # Every claim is unsupported -> all blocks dropped, no citations.
    adapters = _adapters(support="no")
    ctx = make_ctx(adapters)
    env = await _run(ctx, query="dubious claim", path="simple")

    assert env.blocks == []
    assert env.citations == []
    assert (env.quality.grounding_score or 0.0) < 0.6


async def test_retry_loop_triggers_then_stops_at_cap() -> None:
    # Low grounding forces retries; loop must stop at max_gather_loops.
    adapters = _adapters(support="no")
    tavily = StubTavily()
    ctx = make_ctx(adapters, tavily=tavily, max_gather_loops=2)
    env = await _run(ctx, query="never grounded", path="simple")

    # One synthesize+ground cycle per gather loop; capped at max_gather_loops=2.
    synthesis_passes = [u for u in env.usage.models_used if u.task == "synthesis"]
    assert len(synthesis_passes) == 2
    assert tavily.search_calls  # gathering actually happened
    # Finalized despite never grounding — request never errors, blocks dropped.
    assert env.quality.grounding_score == 0.0
    assert env.blocks == []


async def test_tavily_call_cap_warns_and_finalizes() -> None:
    adapters = _adapters(support="yes")
    ctx = make_ctx(adapters, max_tavily_calls=1)
    env = await _run(ctx, query="compare a and b and c", path="multi_step")

    assert any("cap" in w.lower() for w in env.warnings)


async def test_citations_only_reference_gathered_urls() -> None:
    adapters = _adapters(support="yes")
    ctx = make_ctx(adapters)
    env = await _run(ctx, query="grounded query", path="simple")

    gathered_urls = {"https://src0.example.com", "https://src1.example.com"}
    assert env.citations
    assert all(c.url in gathered_urls for c in env.citations)


async def test_usage_events_complete_with_seed() -> None:
    adapters = _adapters(support="yes")
    ctx = make_ctx(adapters)
    from app.agent.graph import build_graph
    from app.schemas.envelope import ModelUsage

    seed = [ModelUsage(task="routing", provider="anthropic", model="claude-haiku-4-5")]
    env = await run_agent(
        build_graph(),
        ctx,
        request_id="req-seed",
        query="seeded",
        profile="summary",
        model_prefs=ModelPrefs(),
        recency_days=None,
        max_sources=5,
        path="simple",
        seed_usage=seed,
        seed_warnings=["seed warning"],
    )
    tasks = [u.task for u in env.usage.models_used]
    assert "routing" in tasks  # seeded classification usage carried through
    assert "seed warning" in env.warnings
