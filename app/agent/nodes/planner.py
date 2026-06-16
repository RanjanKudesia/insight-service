"""Planner node: produces the sub-queries the gather node will research.

Branches on `objective` (same node, different prompt/schema):
  - insight: decompose the query into 2-5 sub-queries.
  - content: generate a logical 4-8 section outline for the topic. Sections
    double as gather sub-queries and as the section list synthesis fills.
  - analyze: build research sub-queries for the REFERENCE (one per criterion),
    deriving 3-6 criteria from subject+reference when none were supplied. The
    subject itself is never researched — it is user-supplied input.

Bypassed entirely when the endpoint pre-seeds `plan` (content with explicit
sections) by routing the request as "simple".
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from app.agent.runtime import AgentContext, call_structured, ctx_from_config, guarded
from app.agent.state import InsightState

TASK = "planning"

MAX_CONTENT_SECTIONS = 8
MAX_ANALYZE_CRITERIA = 6

_INSIGHT_SYSTEM = (
    "You are a research planner. Decompose the user's query into a small set of "
    "focused, non-overlapping sub-queries (between 2 and 5) that together cover "
    "what is needed to answer it. Respond strictly in the requested JSON schema."
)
_INSIGHT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"sub_queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["sub_queries"],
}

_CONTENT_SYSTEM = (
    "You are a presentation outliner. Produce a logical outline of 4-8 sections "
    "for the given topic, ordered for a coherent deck. Each section title is also "
    "used as a search query. Respond strictly in the requested JSON schema."
)
_CONTENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"sections": {"type": "array", "items": {"type": "string"}}},
    "required": ["sections"],
}

_ANALYZE_SYSTEM = (
    "You are an analysis planner. Given a subject under assessment and a reference "
    "standard/benchmark, produce the comparison criteria (use the provided ones, "
    "or derive 3-6 if none are given) and a research sub-query per criterion that "
    "targets the REFERENCE (never the subject). Respond strictly in the schema."
)
_ANALYZE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "criteria": {"type": "array", "items": {"type": "string"}},
        "research_queries": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["criteria", "research_queries"],
}


def _clean(items: list[Any]) -> list[str]:
    return [str(x).strip() for x in (items or []) if str(x).strip()]


async def _plan_content(state: InsightState, ctx: AgentContext) -> dict[str, Any]:
    outcome, timed_out = await guarded(
        call_structured(
            ctx,
            task=TASK,
            tier="balanced",
            prefs=state["model_prefs"],
            system=_CONTENT_SYSTEM,
            prompt=f"Topic: {state['query']}\nProduce a section outline.",
            schema=_CONTENT_SCHEMA,
            max_tokens=512,
        ),
        ctx.node_timeout_seconds,
    )
    if timed_out or outcome is None:
        sections = [state["query"]]
        return {"plan": sections, "sections": sections, "warnings": ["planner timed out"]}
    sections = _clean(outcome.parsed.get("sections", []))[:MAX_CONTENT_SECTIONS]
    if not sections:
        sections = [state["query"]]
    return {
        "plan": sections,
        "sections": sections,
        "usage_events": [outcome.usage],
        "warnings": outcome.warnings,
    }


async def _plan_analyze(state: InsightState, ctx: AgentContext) -> dict[str, Any]:
    provided = state.get("criteria")
    reference = state.get("reference") or state["query"]
    subject = state.get("subject") or ""
    prompt = (
        f"Subject under assessment:\n{subject[:1500]}\n\n"
        f"Reference standard to compare against: {reference}\n\n"
        + (
            f"Use these criteria: {', '.join(provided)}."
            if provided
            else "Derive 3-6 comparison criteria."
        )
    )
    outcome, timed_out = await guarded(
        call_structured(
            ctx,
            task=TASK,
            tier="balanced",
            prefs=state["model_prefs"],
            system=_ANALYZE_SYSTEM,
            prompt=prompt,
            schema=_ANALYZE_SCHEMA,
            max_tokens=768,
        ),
        ctx.node_timeout_seconds,
    )
    if timed_out or outcome is None:
        crits = provided or [reference]
        return {
            "plan": [f"{reference}: {c}" for c in crits],
            "criteria": crits,
            "warnings": ["planner timed out"],
        }
    crits = provided or _clean(outcome.parsed.get("criteria", []))[:MAX_ANALYZE_CRITERIA]
    if not crits:
        crits = [reference]
    queries = _clean(outcome.parsed.get("research_queries", []))
    if not queries:
        queries = [f"{reference}: {c}" for c in crits]
    return {
        "plan": queries,
        "criteria": crits,
        "usage_events": [outcome.usage],
        "warnings": outcome.warnings,
    }


async def _plan_insight(state: InsightState, ctx: AgentContext) -> dict[str, Any]:
    query = state["query"]
    outcome, timed_out = await guarded(
        call_structured(
            ctx,
            task=TASK,
            tier="balanced",
            prefs=state["model_prefs"],
            system=_INSIGHT_SYSTEM,
            prompt=f"Plan sub-queries for:\n\n{query}",
            schema=_INSIGHT_SCHEMA,
            max_tokens=512,
        ),
        ctx.node_timeout_seconds,
    )
    if timed_out or outcome is None:
        return {"plan": [query], "warnings": ["planner timed out; using raw query"]}
    sub_queries = _clean(outcome.parsed.get("sub_queries", []))[: ctx.max_sub_queries]
    if not sub_queries:
        sub_queries = [query]
    return {
        "plan": sub_queries,
        "usage_events": [outcome.usage],
        "warnings": outcome.warnings,
    }


async def planner_node(state: InsightState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_from_config(config)
    objective = state.get("objective", "insight")
    if objective == "content":
        return await _plan_content(state, ctx)
    if objective == "analyze":
        return await _plan_analyze(state, ctx)
    return await _plan_insight(state, ctx)
