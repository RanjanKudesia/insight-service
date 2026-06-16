"""Synthesize node: draft typed ContentBlocks from gathered sources.

Branches on `objective`/profile (same node, different prompt/schema/metadata):
  - insight: heading + concise text blocks.
  - content (pptx): per section a heading + 3-5 bullet text blocks (presentation
    voice per tone) + stat blocks for quantitative data. Each block carries
    section_index/section_title so consumers can map blocks -> slides.
  - analyze (audit): per criterion a heading, a finding, a rating stat block, and
    a recommendation when the rating is not "strong". Blocks restating the
    user-supplied subject are flagged basis="user_input".

Every draft block keeps provisional `source_indices` in `data` for the ground
node; ground strips those and preserves the public metadata.
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from app.agent.runtime import AgentContext, call_structured, ctx_from_config, guarded
from app.agent.state import GatheredSource, InsightState
from app.schemas.envelope import ContentBlock

TASK = "synthesis"

_INSIGHT_GUIDANCE = {
    "summary": "Produce a heading block then concise text blocks summarizing the answer.",
    "raw": "Produce text blocks closely reflecting the source material.",
}

_INSIGHT_SYSTEM = (
    "You are a grounded synthesis engine. Using ONLY the provided indexed "
    "sources, draft typed content blocks that answer the query. Every block must "
    "be supported by one or more sources; cite them by index in source_indices. "
    "Never introduce facts absent from the sources. Respond strictly in the "
    "requested JSON schema."
)

_INSIGHT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "blocks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["text", "heading", "stat", "table"]},
                    "text": {"type": "string"},
                    "source_indices": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["type", "text", "source_indices"],
            },
        },
        "confidence": {"type": "number"},
    },
    "required": ["blocks", "confidence"],
}

_CONTENT_SYSTEM = (
    "You are a presentation content engine. Using ONLY the indexed sources, draft "
    "blocks for each requested section: one heading block (the section title) and "
    "3-5 concise, slide-ready bullet text blocks; add stat blocks when sources "
    "contain quantitative data. Match the requested tone. Cite supporting sources "
    "by index. Tag every block with its section_index and section_title. Never "
    "invent facts. Respond strictly in the requested JSON schema."
)

_CONTENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "blocks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["text", "heading", "stat"]},
                    "text": {"type": "string"},
                    "source_indices": {"type": "array", "items": {"type": "integer"}},
                    "section_index": {"type": "integer"},
                    "section_title": {"type": "string"},
                },
                "required": ["type", "text", "source_indices", "section_index", "section_title"],
            },
        },
        "confidence": {"type": "number"},
    },
    "required": ["blocks", "confidence"],
}

_ANALYZE_SYSTEM = (
    "You are an audit analysis engine. For each criterion compare the user-supplied "
    "SUBJECT against the researched reference standards (the indexed sources). "
    "Produce, per criterion: a heading block; a 'finding' text block; a 'rating' "
    "stat block with rating in {strong, adequate, gap} and a short basis; and a "
    "'recommendation' text block when the rating is not 'strong'. Claims about the "
    "standards MUST cite sources by index. Statements that merely restate the "
    "subject must set basis='user_input'. Never invent standards. Respond strictly "
    "in the requested JSON schema."
)

_ANALYZE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "blocks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["text", "heading", "stat"]},
                    "text": {"type": "string"},
                    "source_indices": {"type": "array", "items": {"type": "integer"}},
                    "criterion": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": ["heading", "finding", "rating", "recommendation"],
                    },
                    "rating": {"type": "string", "enum": ["strong", "adequate", "gap"]},
                    "basis": {"type": "string"},
                },
                "required": ["type", "text", "source_indices", "criterion", "kind"],
            },
        },
        "confidence": {"type": "number"},
    },
    "required": ["blocks", "confidence"],
}

_META_KEYS = ("section_index", "section_title", "criterion", "kind", "rating", "basis")


def _render_sources(gathered: list[GatheredSource]) -> str:
    return "\n\n".join(
        f"[{s['index']}] {s['title'] or s['url']}\n{(s['content'] or s['snippet'] or '')[:600]}"
        for s in gathered
    )


def _build_draft_blocks(parsed: dict[str, Any]) -> list[ContentBlock]:
    """Build draft blocks, copying provisional source_indices + any public
    metadata (section/criterion fields) into `data`."""
    blocks: list[ContentBlock] = []
    for i, raw in enumerate(parsed.get("blocks", []) or []):
        data: dict[str, object] = {
            "source_indices": [int(x) for x in (raw.get("source_indices") or [])]
        }
        for key in _META_KEYS:
            if raw.get(key) is not None:
                data[key] = raw[key]
        blocks.append(
            ContentBlock(
                block_id=f"b{i}",
                type=raw.get("type", "text"),
                text=str(raw.get("text", "")),
                data=data,
            )
        )
    return blocks


def _prompt_for(state: InsightState, sources: str) -> tuple[str, str, dict[str, Any]]:
    """Return (system, prompt, schema) for the request's objective."""
    objective = state.get("objective", "insight")
    if objective == "content":
        sections = state.get("sections") or state.get("plan") or []
        listing = "\n".join(f"{i}. {t}" for i, t in enumerate(sections))
        prompt = (
            f"Topic: {state['query']}\nTone: {state.get('tone', 'neutral')}\n"
            f"Sections (use these indices/titles):\n{listing}\n\n"
            f"Sources:\n{sources}"
        )
        return _CONTENT_SYSTEM, prompt, _CONTENT_SCHEMA
    if objective == "analyze":
        criteria = state.get("criteria") or []
        prompt = (
            f"Subject under assessment:\n{(state.get('subject') or '')[:2000]}\n\n"
            f"Reference: {state.get('reference') or ''}\n"
            f"Criteria: {', '.join(criteria)}\n\n"
            f"Reference sources:\n{sources}"
        )
        return _ANALYZE_SYSTEM, prompt, _ANALYZE_SCHEMA
    guidance = _INSIGHT_GUIDANCE.get(state["profile"], _INSIGHT_GUIDANCE["summary"])
    prompt = (
        f"Query: {state['query']}\nProfile: {state['profile']}. {guidance}\n\n"
        f"Sources:\n{sources}"
    )
    return _INSIGHT_SYSTEM, prompt, _INSIGHT_SCHEMA


async def _synthesize(state: InsightState, ctx: AgentContext) -> dict[str, Any]:
    gathered = state.get("gathered", [])
    system, prompt, schema = _prompt_for(state, _render_sources(gathered))
    outcome = await call_structured(
        ctx,
        task=TASK,
        tier=state["model_prefs"].tier,
        prefs=state["model_prefs"],
        system=system,
        prompt=prompt,
        schema=schema,
        max_tokens=2048,
    )
    blocks = _build_draft_blocks(outcome.parsed)
    confidence = min(max(float(outcome.parsed.get("confidence", 0.5) or 0.0), 0.0), 1.0)
    return {
        "draft_blocks": blocks,
        "confidence_estimate": confidence,
        "usage_events": [outcome.usage],
        "warnings": outcome.warnings,
    }


async def synthesize_node(state: InsightState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_from_config(config)
    if not state.get("gathered"):
        return {
            "draft_blocks": [],
            "confidence_estimate": 0.0,
            "warnings": ["no sources gathered; nothing to synthesize"],
        }
    result, timed_out = await guarded(_synthesize(state, ctx), ctx.node_timeout_seconds)
    if timed_out or result is None:
        return {
            "draft_blocks": [],
            "confidence_estimate": 0.0,
            "warnings": ["synthesis timed out; producing no draft blocks"],
        }
    return result
