"""InsightState: the LangGraph state for the insights agent.

A TypedDict so LangGraph can merge partial updates. List accumulators use
`operator.add` reducers so values gathered across gather/retry loops are
appended rather than overwritten; scalar fields are overwritten by whichever
node returns them last.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from app.schemas.envelope import Citation, ContentBlock, Envelope, MediaRef, ModelUsage
from app.schemas.requests import ModelPrefs

Path = Literal["simple", "multi_step"]
# What the same graph is being asked to do. Drives prompts/rules in
# planner/synthesize/ground — never new node topology.
Objective = Literal["insight", "content", "analyze"]
Tone = Literal["formal", "neutral", "casual"]


class GatheredSource(TypedDict):
    """A single retrieved source, indexed for citation binding."""

    index: int
    url: str
    title: str | None
    snippet: str | None
    content: str
    published_date: str | None
    age_days: float | None
    query: str


class InsightState(TypedDict, total=False):
    """Mutable per-request agent state. Created fresh for every invocation."""

    # --- request inputs ---
    request_id: str
    query: str
    profile: str
    model_prefs: ModelPrefs
    recency_days: int | None
    max_sources: int
    start_time: float

    # --- objective-specific inputs (Phase 3) ---
    objective: Objective
    sections: list[str] | None  # content: explicit/planned outline
    criteria: list[str] | None  # analyze: comparison criteria
    tone: Tone
    include_media: bool
    subject: str | None  # analyze: user-supplied thing being assessed
    reference: str | None  # analyze: standard/benchmark to research

    # --- routing / planning ---
    path: Path
    plan: list[str]
    refined_queries: list[str]

    # --- gathered material (accumulated across loops) ---
    gathered: Annotated[list[GatheredSource], operator.add]
    media: Annotated[list[MediaRef], operator.add]
    tavily_calls: int
    tavily_credits: float

    # --- drafting / grounding ---
    draft_blocks: list[ContentBlock]
    grounded_blocks: list[ContentBlock]
    citations: list[Citation]
    quality: dict[str, float | None]
    confidence_estimate: float | None

    # --- bookkeeping (accumulated) ---
    usage_events: Annotated[list[ModelUsage], operator.add]
    warnings: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    loop_count: int

    # --- caps mirrored into state so conditional edges can read them ---
    grounding_threshold: float
    max_gather_loops: int

    # --- output ---
    envelope: Envelope


def new_state(
    *,
    request_id: str,
    query: str,
    profile: str,
    model_prefs: ModelPrefs,
    recency_days: int | None,
    max_sources: int,
    start_time: float,
    path: Path,
    grounding_threshold: float,
    max_gather_loops: int,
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
) -> InsightState:
    """Build the initial state. `path` is pre-classified by the endpoint so the
    router node does not re-call the LLM; the classification usage/warnings are
    seeded here so they are still counted. `plan` may be pre-seeded (e.g. content
    sections provided explicitly) so the planner is bypassed."""
    state: InsightState = {
        "request_id": request_id,
        "query": query,
        "profile": profile,
        "model_prefs": model_prefs,
        "recency_days": recency_days,
        "max_sources": max_sources,
        "start_time": start_time,
        "objective": objective,
        "sections": sections,
        "criteria": criteria,
        "tone": tone,
        "include_media": include_media,
        "subject": subject,
        "reference": reference,
        "path": path,
        "plan": list(plan) if plan else [],
        "refined_queries": [],
        "gathered": [],
        "media": [],
        "tavily_calls": 0,
        "tavily_credits": 0.0,
        "draft_blocks": [],
        "grounded_blocks": [],
        "citations": [],
        "quality": {},
        "confidence_estimate": None,
        "usage_events": list(seed_usage),
        "warnings": list(seed_warnings),
        "errors": [],
        "loop_count": 0,
        "grounding_threshold": grounding_threshold,
        "max_gather_loops": max_gather_loops,
    }
    return state
