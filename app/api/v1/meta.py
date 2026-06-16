"""GET /v1/meta — capabilities and resolved model matrix."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.api.deps import ConsumerDep, SettingsDep

router = APIRouter(tags=["meta"])


@router.get(
    "/meta",
    summary="Service capabilities and limits",
    description="Providers, tiers, resolved model matrix, agent caps, and endpoint limits.",
)
async def meta(consumer: ConsumerDep, settings: SettingsDep) -> dict[str, Any]:
    return {
        "version": settings.version,
        "providers": list(settings.model_matrix.keys()),
        "tiers": ["fast", "balanced", "best"],
        "model_matrix": settings.model_matrix,
        "consumer": {
            "id": consumer.id,
            "name": consumer.name,
            "allowed_providers": consumer.allowed_providers,
            "allowed_tiers": consumer.allowed_tiers,
        },
        "limits": {
            "extract_max_urls": 10,
            "extract_sync_url_limit": 5,
            "summarize_sync_char_limit": 20_000,
            "insights_max_sources": 10,
            "content_max_sections": 10,
            "content_sync_section_limit": 4,
            "analyze_max_criteria": 8,
            "analyze_sync_criteria_limit": 3,
        },
        "agent": {
            "paths": ["simple", "multi_step"],
            "objectives": ["insight", "content", "analyze"],
            "flow": "router -> [planner] -> gather -> synthesize -> ground -> (retry|finalize)",
            "node_tasks": {
                "routing": "fast",
                "planning": "balanced",
                "synthesis": "balanced (respects model_prefs)",
                "grounding": "fast (balanced for audit profile)",
            },
            "grounding_threshold": settings.agent_grounding_threshold,
            "caps": {
                "max_gather_loops": settings.agent_max_gather_loops,
                "max_tavily_calls": settings.agent_max_tavily_calls,
                "max_sub_queries": settings.agent_max_sub_queries,
                "node_timeout_seconds": settings.agent_node_timeout_seconds,
                "max_media_per_section": 3,
            },
        },
        "endpoints": {
            "content": {
                "objective": "content",
                "default_profile": "pptx",
                "consumer_mapping": "blocks carry section_index/section_title -> slides",
            },
            "analyze": {
                "objective": "analyze",
                "profile": "audit",
                "consumer_mapping": "blocks carry criterion + rating -> findings table",
            },
        },
    }
