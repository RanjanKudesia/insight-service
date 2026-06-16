"""Router node: intent + complexity classification -> path.

The endpoint calls `classify_path` first so it can decide sync vs async before
running the graph; the chosen path is seeded into the initial state and this
node becomes a no-op (no second LLM call).
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from app.agent.runtime import AgentContext, call_structured, ctx_from_config
from app.agent.state import InsightState, Path
from app.schemas.envelope import ModelUsage
from app.schemas.requests import ModelPrefs

TASK = "routing"

_SYSTEM = (
    "You are a query router. Classify the user's query as either 'simple' "
    "(a single factual lookup answerable from one round of search) or "
    "'multi_step' (comparative, multi-part, or research-style, needing several "
    "sub-queries). Respond strictly in the requested JSON schema."
)

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "enum": ["simple", "multi_step"]},
        "reason": {"type": "string"},
    },
    "required": ["path"],
}


async def classify_path(
    ctx: AgentContext,
    *,
    query: str,
    prefs: ModelPrefs,
) -> tuple[Path, ModelUsage, list[str]]:
    """Classify a query into a routing path. Returns (path, usage, warnings)."""
    outcome = await call_structured(
        ctx,
        task=TASK,
        tier="fast",
        prefs=prefs,
        system=_SYSTEM,
        prompt=f"Classify this query:\n\n{query}",
        schema=_SCHEMA,
        max_tokens=256,
    )
    raw_path = str(outcome.parsed.get("path", "simple"))
    path: Path = "multi_step" if raw_path == "multi_step" else "simple"
    return path, outcome.usage, outcome.warnings


async def router_node(state: InsightState, config: RunnableConfig) -> dict[str, Any]:
    """No-op when the path is already classified (the normal case). Falls back to
    classifying here if invoked without a seeded path."""
    if state.get("path"):
        return {}
    ctx = ctx_from_config(config)
    path, usage, warnings = await classify_path(
        ctx, query=state["query"], prefs=state["model_prefs"]
    )
    return {"path": path, "usage_events": [usage], "warnings": warnings}
