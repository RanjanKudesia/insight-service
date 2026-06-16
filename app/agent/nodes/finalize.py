"""Finalize node: assemble the canonical Envelope from grounded state."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.runnables import RunnableConfig

from app.agent.state import InsightState
from app.schemas.envelope import Envelope, QualityMetrics, Usage


async def finalize_node(state: InsightState, config: RunnableConfig) -> dict[str, Any]:
    quality = state.get("quality", {})
    latency_ms = (time.perf_counter() - state["start_time"]) * 1000

    envelope = Envelope(
        request_id=state["request_id"],
        profile=state["profile"],
        blocks=state.get("grounded_blocks", []),
        citations=state.get("citations", []),
        quality=QualityMetrics(
            grounding_score=quality.get("grounding_score"),
            recency=quality.get("recency"),
            coverage=quality.get("coverage"),
            confidence=quality.get("confidence"),
        ),
        media=state.get("media", []),
        usage=Usage(
            models_used=state.get("usage_events", []),
            tavily_credits=round(state.get("tavily_credits", 0.0), 2),
            latency_ms=round(latency_ms, 2),
        ),
        warnings=state.get("warnings", []),
    )
    return {"envelope": envelope}
