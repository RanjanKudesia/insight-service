"""Builds the compiled LangGraph for the insights agent.

The compiled graph is immutable and holds no per-request state, so it is safe to
build once and reuse. All request-scoped dependencies (router, tavily, consumer,
caps) travel on the AgentContext passed through `config` at invocation time —
see `app.agent.runtime` and `run_agent`.

Flow:
    router ──simple──────────────▶ gather ─▶ synthesize ─▶ ground ─┐
           └─multi_step─▶ planner ─▶ gather                        │
                                                                   ▼
                              (grounding low & loops left) ◀── retry / finalize
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.nodes.finalize import finalize_node
from app.agent.nodes.gather import gather_node
from app.agent.nodes.ground import ground_node
from app.agent.nodes.planner import planner_node
from app.agent.nodes.router import router_node
from app.agent.nodes.synthesize import synthesize_node
from app.agent.runtime import CONFIG_KEY, AgentContext
from app.agent.state import InsightState, Objective, Tone, new_state
from app.observability.tracing import get_tracer, set_span_attrs
from app.schemas.envelope import Envelope, ModelUsage
from app.schemas.requests import ModelPrefs

NodeFn = Callable[[InsightState, RunnableConfig], Awaitable[dict[str, Any]]]


def _traced(name: str, fn: NodeFn) -> Any:
    """Wrap a node in an OTel span carrying node/objective/loop_count attrs.

    Returns Any: LangGraph's `add_node` overloads accept concrete function defs
    but not a bare Callable alias; the wrapped signature is identical to `fn`'s.
    """

    async def _wrapped(state: InsightState, config: RunnableConfig) -> dict[str, Any]:
        with get_tracer().start_as_current_span(f"agent.node.{name}") as span:
            set_span_attrs(
                span,
                {
                    "node": name,
                    "objective": state.get("objective"),
                    "loop_count": state.get("loop_count"),
                    "request_id": state.get("request_id"),
                },
            )
            return await fn(state, config)

    return _wrapped


def _route_after_router(state: InsightState) -> Literal["planner", "gather"]:
    return "planner" if state.get("path") == "multi_step" else "gather"


def _route_after_ground(state: InsightState) -> Literal["gather", "finalize"]:
    quality = state.get("quality", {})
    score = quality.get("grounding_score") or 0.0
    threshold = state.get("grounding_threshold", 0.6)
    loops = state.get("loop_count", 0)
    max_loops = state.get("max_gather_loops", 2)
    if score < threshold and loops < max_loops:
        return "gather"
    return "finalize"


def build_graph() -> CompiledStateGraph:
    """Compile the insights agent graph (call once; reuse the result)."""
    builder: StateGraph = StateGraph(InsightState)
    builder.add_node("router", _traced("router", router_node))
    builder.add_node("planner", _traced("planner", planner_node))
    builder.add_node("gather", _traced("gather", gather_node))
    builder.add_node("synthesize", _traced("synthesize", synthesize_node))
    builder.add_node("ground", _traced("ground", ground_node))
    builder.add_node("finalize", _traced("finalize", finalize_node))

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router", _route_after_router, {"planner": "planner", "gather": "gather"}
    )
    builder.add_edge("planner", "gather")
    builder.add_edge("gather", "synthesize")
    builder.add_edge("synthesize", "ground")
    builder.add_conditional_edges(
        "ground", _route_after_ground, {"gather": "gather", "finalize": "finalize"}
    )
    builder.add_edge("finalize", END)

    return builder.compile()


async def run_agent(
    graph: CompiledStateGraph,
    ctx: AgentContext,
    *,
    request_id: str,
    query: str,
    profile: str,
    model_prefs: ModelPrefs,
    recency_days: int | None,
    max_sources: int,
    path: str,
    seed_usage: list[ModelUsage],
    seed_warnings: list[str],
    objective: Objective = "insight",
    sections: list[str] | None = None,
    criteria: list[str] | None = None,
    tone: Tone = "neutral",
    include_media: bool = False,
    subject: str | None = None,
    reference: str | None = None,
    plan: list[str] | None = None,
) -> Envelope:
    """Run the agent end-to-end and return the assembled Envelope.

    `path` is pre-classified by the endpoint (to choose sync vs async); the
    classification usage/warnings are seeded so usage stays complete. The
    objective + its inputs steer planner/synthesize/ground without changing the
    node topology.
    """
    state = new_state(
        request_id=request_id,
        query=query,
        profile=profile,
        model_prefs=model_prefs,
        recency_days=recency_days,
        max_sources=max_sources,
        start_time=time.perf_counter(),
        path="multi_step" if path == "multi_step" else "simple",
        grounding_threshold=ctx.grounding_threshold,
        max_gather_loops=ctx.max_gather_loops,
        seed_usage=seed_usage,
        seed_warnings=seed_warnings,
        objective=objective,
        sections=sections,
        criteria=criteria,
        tone=tone,
        include_media=include_media,
        subject=subject,
        reference=reference,
        plan=plan,
    )
    config: RunnableConfig = {"configurable": {CONFIG_KEY: ctx}}
    # `recursion_limit` guards against any unexpected cycle beyond the loop cap.
    config["recursion_limit"] = 25
    final_state = await graph.ainvoke(state, config=config)
    envelope: Envelope = final_state["envelope"]
    return envelope
