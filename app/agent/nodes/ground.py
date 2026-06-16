"""Ground node: entailment-style verification of draft blocks.

Branches on `objective` (same node, different keep/drop rules), all sharing one
strict per-block entailment check (`_entail`) against the gathered sources:

  - insight: every block must be supported; unsupported -> dropped.
  - content: heading blocks are structural (kept, not grounded); bullet/stat
    blocks must be supported. A section ending with < 2 surviving blocks emits a
    "section_thin:{title}" warning.
  - analyze: claims about the standards must be entailed; blocks that merely
    restate the subject (basis="user_input") and headings are exempt. A criterion
    is kept only if its standard side is grounded, else the whole criterion is
    dropped with a "criterion_dropped:{name}" warning.

Citations are always built strictly from supporting gathered-source indices, so
they can only ever reference gathered URLs.
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from app.agent.runtime import AgentContext, call_structured, ctx_from_config, guarded
from app.agent.state import GatheredSource, InsightState
from app.observability import metrics
from app.schemas.envelope import Citation, ContentBlock

TASK = "grounding"

_SYSTEM = (
    "You are a strict grounding verifier. Break the candidate block into atomic "
    "claims. For each claim decide whether it is supported by the provided "
    "sources: 'yes' (fully stated), 'partial' (only partly supported), or 'no' "
    "(not supported). List the indices of sources that support it. Be strict: "
    "when in doubt, answer 'no'. Respond strictly in the requested JSON schema."
)

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "support": {"type": "string", "enum": ["yes", "partial", "no"]},
                    "source_indices": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["text", "support", "source_indices"],
            },
        }
    },
    "required": ["claims"],
}


def _render_sources(gathered: list[GatheredSource]) -> str:
    return "\n\n".join(
        f"[{s['index']}] {s['title'] or s['url']}\n{(s['content'] or s['snippet'] or '')[:600]}"
        for s in gathered
    )


def _coverage_plan(state: InsightState) -> float:
    plan = state.get("plan") or [state["query"]]
    queries_with_results = {s["query"] for s in state.get("gathered", [])}
    if not plan:
        return 0.0
    covered = sum(1 for q in plan if q in queries_with_results)
    return round(covered / len(plan), 4)


def _recency(cited: list[GatheredSource], recency_days: int | None) -> float | None:
    ages = [s["age_days"] for s in cited if s["age_days"] is not None]
    if not ages:
        return None
    window = float(recency_days) if recency_days else 365.0
    fresh = [max(0.0, 1.0 - (age / window)) for age in ages]
    return round(sum(fresh) / len(fresh), 4)


def _public_data(block: ContentBlock) -> dict[str, object] | None:
    """Block metadata for the envelope: everything except provisional indices."""
    if not block.data:
        return None
    public = {k: v for k, v in block.data.items() if k != "source_indices"}
    return public or None


def _clean(block: ContentBlock) -> ContentBlock:
    return ContentBlock(
        block_id=block.block_id, type=block.type, text=block.text, data=_public_data(block)
    )


class _Entailment:
    """Outcome of grounding a single block against the sources."""

    __slots__ = ("cited", "failed", "level", "usage", "warnings")

    def __init__(
        self, level: str, cited: set[int], failed: list[str], usage: Any, warnings: list[str]
    ) -> None:
        self.level = level  # "full" | "partial" | "none"
        self.cited = cited
        self.failed = failed
        self.usage = usage
        self.warnings = warnings


async def _entail(
    ctx: AgentContext, state: InsightState, text: str, sources_text: str, valid_indices: set[int]
) -> _Entailment:
    outcome = await call_structured(
        ctx,
        task=TASK,
        tier="balanced" if state["profile"] == "audit" else "fast",
        prefs=state["model_prefs"],
        system=_SYSTEM,
        prompt=f"Candidate block:\n{text}\n\nSources:\n{sources_text}",
        schema=_SCHEMA,
        max_tokens=1024,
    )
    claims = outcome.parsed.get("claims", []) or []
    if not claims:
        return _Entailment("none", set(), [text], outcome.usage, outcome.warnings)
    supports = [str(c.get("support", "no")) for c in claims]
    if "no" in supports:
        failed = [str(c.get("text", "")) for c in claims if c.get("support") == "no"]
        return _Entailment("none", set(), failed, outcome.usage, outcome.warnings)
    cited: set[int] = set()
    partials: list[str] = []
    for c in claims:
        for idx in c.get("source_indices", []) or []:
            if int(idx) in valid_indices:
                cited.add(int(idx))
        if c.get("support") == "partial":
            partials.append(str(c.get("text", "")))
    if not cited:
        return _Entailment("none", set(), [text], outcome.usage, outcome.warnings)
    level = "partial" if "partial" in supports else "full"
    return _Entailment(level, cited, partials, outcome.usage, outcome.warnings)


def _quality(
    state: InsightState,
    *,
    fully: int,
    total_req: int,
    cited_sources: list[GatheredSource],
    coverage: float,
) -> dict[str, float | None]:
    grounding_score = round(fully / total_req, 4) if total_req else 0.0
    recency = _recency(cited_sources, state.get("recency_days"))
    conf_est = state.get("confidence_estimate")
    confidence = (
        round((float(conf_est) + grounding_score) / 2, 4)
        if conf_est is not None
        else grounding_score
    )
    return {
        "grounding_score": grounding_score,
        "coverage": coverage,
        "recency": recency,
        "confidence": confidence,
    }


def _build_citations(
    index_to_block_ids: dict[int, list[str]], by_index: dict[int, GatheredSource]
) -> list[Citation]:
    citations: list[Citation] = []
    for idx in sorted(index_to_block_ids):
        src = by_index[idx]
        citations.append(
            Citation(
                url=src["url"],
                title=src["title"],
                snippet=src["snippet"],
                block_ids=index_to_block_ids[idx],
            )
        )
    return citations


def _result(
    state: InsightState,
    *,
    kept: list[ContentBlock],
    citations: list[Citation],
    quality: dict[str, float | None],
    failed: list[str],
    usage_events: list[Any],
    warnings: list[str],
    refined_cap: int,
) -> dict[str, Any]:
    refined = [t.strip() for t in failed if t.strip()][:refined_cap]
    if not refined:
        refined = [state["query"]]
    return {
        "grounded_blocks": kept,
        "citations": citations,
        "quality": quality,
        "refined_queries": refined,
        "loop_count": state.get("loop_count", 0) + 1,
        "usage_events": usage_events,
        "warnings": warnings,
    }


async def _ground_insight(state: InsightState, ctx: AgentContext) -> dict[str, Any]:
    gathered = state.get("gathered", [])
    draft_blocks = state.get("draft_blocks", [])
    valid_indices = {s["index"] for s in gathered}
    by_index = {s["index"]: s for s in gathered}
    sources_text = _render_sources(gathered)

    kept: list[ContentBlock] = []
    index_to_block_ids: dict[int, list[str]] = {}
    warnings: list[str] = []
    usage_events: list[Any] = []
    failed: list[str] = []
    fully = 0

    for block in draft_blocks:
        ent = await _entail(ctx, state, block.text or "", sources_text, valid_indices)
        usage_events.append(ent.usage)
        warnings.extend(ent.warnings)
        if ent.level == "none":
            failed.extend(ent.failed)
            continue
        kb = _clean(block)
        kept.append(kb)
        for idx in ent.cited:
            index_to_block_ids.setdefault(idx, []).append(kb.block_id)
        if ent.level == "partial":
            warnings.append(f"Block '{kb.block_id}' kept with partially-supported claims")
            failed.extend(ent.failed)
        else:
            fully += 1

    cited_sources = [by_index[i] for i in index_to_block_ids]
    quality = _quality(
        state,
        fully=fully,
        total_req=len(draft_blocks),
        cited_sources=cited_sources,
        coverage=_coverage_plan(state),
    )
    return _result(
        state,
        kept=kept,
        citations=_build_citations(index_to_block_ids, by_index),
        quality=quality,
        failed=failed,
        usage_events=usage_events,
        warnings=warnings,
        refined_cap=ctx.max_sub_queries,
    )


async def _ground_content(state: InsightState, ctx: AgentContext) -> dict[str, Any]:
    gathered = state.get("gathered", [])
    draft_blocks = state.get("draft_blocks", [])
    valid_indices = {s["index"] for s in gathered}
    by_index = {s["index"]: s for s in gathered}
    sources_text = _render_sources(gathered)

    kept: list[ContentBlock] = []
    index_to_block_ids: dict[int, list[str]] = {}
    warnings: list[str] = []
    usage_events: list[Any] = []
    failed: list[str] = []
    fully = 0
    total_req = 0

    for block in draft_blocks:
        if block.type == "heading":
            kept.append(_clean(block))  # structural; not a factual claim
            continue
        total_req += 1
        ent = await _entail(ctx, state, block.text or "", sources_text, valid_indices)
        usage_events.append(ent.usage)
        warnings.extend(ent.warnings)
        if ent.level == "none":
            failed.extend(ent.failed)
            continue
        kb = _clean(block)
        kept.append(kb)
        for idx in ent.cited:
            index_to_block_ids.setdefault(idx, []).append(kb.block_id)
        if ent.level == "partial":
            warnings.append(f"Block '{kb.block_id}' kept with partially-supported claims")
            failed.extend(ent.failed)
        else:
            fully += 1

    # Thin-section warnings: a surviving section with < 2 blocks.
    sections = state.get("sections") or state.get("plan") or []
    for title in sections:
        count = sum(1 for b in kept if (b.data or {}).get("section_title") == title)
        if count < 2:
            warnings.append(f"section_thin:{title}")

    cited_sources = [by_index[i] for i in index_to_block_ids]
    quality = _quality(
        state,
        fully=fully,
        total_req=total_req,
        cited_sources=cited_sources,
        coverage=_coverage_plan(state),
    )
    return _result(
        state,
        kept=kept,
        citations=_build_citations(index_to_block_ids, by_index),
        quality=quality,
        failed=failed,
        usage_events=usage_events,
        warnings=warnings,
        refined_cap=ctx.max_sub_queries,
    )


def _requires_grounding(block: ContentBlock) -> bool:
    data = block.data or {}
    return (
        block.type != "heading"
        and data.get("kind") != "heading"
        and data.get("basis") != "user_input"
    )


async def _ground_analyze(state: InsightState, ctx: AgentContext) -> dict[str, Any]:
    gathered = state.get("gathered", [])
    draft_blocks = state.get("draft_blocks", [])
    valid_indices = {s["index"] for s in gathered}
    by_index = {s["index"]: s for s in gathered}
    sources_text = _render_sources(gathered)

    # Group blocks by criterion, preserving order.
    groups: dict[str, list[ContentBlock]] = {}
    order: list[str] = []
    for b in draft_blocks:
        name = str((b.data or {}).get("criterion") or "_")
        if name not in groups:
            groups[name] = []
            order.append(name)
        groups[name].append(b)

    kept: list[ContentBlock] = []
    index_to_block_ids: dict[int, list[str]] = {}
    warnings: list[str] = []
    usage_events: list[Any] = []
    failed: list[str] = []
    fully = 0
    total_req = 0
    kept_criteria = 0

    for name in order:
        crit_kept: list[ContentBlock] = []
        crit_binds: list[tuple[str, set[int]]] = []
        has_req = False
        standard_grounded = False
        for b in groups[name]:
            if not _requires_grounding(b):
                crit_kept.append(_clean(b))  # heading or user_input restatement
                continue
            has_req = True
            total_req += 1
            ent = await _entail(ctx, state, b.text or "", sources_text, valid_indices)
            usage_events.append(ent.usage)
            warnings.extend(ent.warnings)
            if ent.level == "none":
                failed.extend(ent.failed)
                continue
            kb = _clean(b)
            crit_kept.append(kb)
            crit_binds.append((kb.block_id, ent.cited))
            standard_grounded = True
            if ent.level == "partial":
                warnings.append(f"Block '{kb.block_id}' kept with partially-supported claims")
                failed.extend(ent.failed)
            else:
                fully += 1

        if has_req and not standard_grounded:
            warnings.append(f"criterion_dropped:{name}")
            failed.append(name)
            continue  # drop entire criterion when its standard side is ungrounded
        kept.extend(crit_kept)
        for block_id, cited in crit_binds:
            for idx in cited:
                index_to_block_ids.setdefault(idx, []).append(block_id)
        kept_criteria += 1

    total_criteria = len(state.get("criteria") or order) or 1
    cited_sources = [by_index[i] for i in index_to_block_ids]
    quality = _quality(
        state,
        fully=fully,
        total_req=total_req,
        cited_sources=cited_sources,
        coverage=round(kept_criteria / total_criteria, 4),
    )
    return _result(
        state,
        kept=kept,
        citations=_build_citations(index_to_block_ids, by_index),
        quality=quality,
        failed=failed,
        usage_events=usage_events,
        warnings=warnings,
        refined_cap=ctx.max_sub_queries,
    )


async def _ground(state: InsightState, ctx: AgentContext) -> dict[str, Any]:
    objective = state.get("objective", "insight")
    if objective == "content":
        return await _ground_content(state, ctx)
    if objective == "analyze":
        return await _ground_analyze(state, ctx)
    return await _ground_insight(state, ctx)


async def ground_node(state: InsightState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_from_config(config)
    objective = state.get("objective", "insight")
    n_draft = len(state.get("draft_blocks", []))
    result, timed_out = await guarded(_ground(state, ctx), ctx.node_timeout_seconds)
    if timed_out or result is None:
        # Keep nothing unverified; record a zero grounding score so we finalize.
        timeout_quality: dict[str, float | None] = {
            "grounding_score": 0.0,
            "coverage": 0.0,
            "recency": None,
            "confidence": 0.0,
        }
        metrics.inc_blocks_dropped(objective, n_draft)
        return {
            "grounded_blocks": [],
            "citations": [],
            "quality": timeout_quality,
            "loop_count": state.get("loop_count", 0) + 1,
            "warnings": ["grounding timed out; dropped unverified blocks"],
        }
    kept = len(result.get("grounded_blocks", []))
    metrics.inc_blocks_dropped(objective, max(0, n_draft - kept))
    return result
