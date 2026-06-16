"""Gather node: run search/extract tools, accumulate sources + media + credits.

Respects the per-request Tavily call cap. On a retry loop it uses the refined
queries derived from failed claims by the ground node. New sources are appended
to state (operator.add reducer) with globally unique indices for citation
binding; duplicate URLs are skipped.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langchain_core.runnables import RunnableConfig

from app.agent.runtime import AgentContext, ctx_from_config, guarded
from app.agent.state import GatheredSource, InsightState
from app.agent.tools.tavily_extract import tavily_extract
from app.agent.tools.tavily_search import SearchResponse, SearchResult, tavily_search
from app.observability import metrics
from app.schemas.envelope import MediaRef

# Content gathering attaches at most this many validated media per section.
MAX_MEDIA_PER_SECTION = 3


def _age_days(published: str | None) -> float | None:
    if not published:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d", "%a, %d %b %Y %H:%M:%S %Z"):
        try:
            dt = datetime.strptime(published[:19], fmt).replace(tzinfo=UTC)
            return max(0.0, (datetime.now(UTC) - dt).total_seconds() / 86400.0)
        except ValueError:
            continue
    return None


def _queries_for(state: InsightState) -> list[str]:
    """Pick the queries to run this loop."""
    if state.get("loop_count", 0) > 0 and state.get("refined_queries"):
        return state["refined_queries"]
    plan = state.get("plan") or []
    return plan if plan else [state["query"]]


def _representative_page(
    fresh: list[SearchResult], results: list[SearchResult], fallback: str
) -> str:
    """The page validated media is associated with: first new result, else any
    result, else the section query."""
    if fresh:
        return fresh[0].url
    if results:
        return results[0].url
    return fallback


async def _validate_section_media(
    ctx: AgentContext, search: SearchResponse, source_page: str, section_index: int | None
) -> list[MediaRef]:
    """Validate up to MAX_MEDIA_PER_SECTION images for one section, skipping any
    that fail validation. `source_page` is the page the media is associated with;
    `section_index` is stamped onto each ref so consumers can map media -> slide."""
    refs: list[MediaRef] = []
    seen: set[str] = set()
    for img_url in search.image_urls:
        if len(refs) >= MAX_MEDIA_PER_SECTION:
            break
        if img_url in seen:
            continue
        seen.add(img_url)
        ref = await ctx.media_fetcher(img_url, source_page)
        if ref is not None:
            refs.append(ref.model_copy(update={"section_index": section_index}))
    return refs


async def _gather(state: InsightState, ctx: AgentContext) -> dict[str, Any]:
    queries = _queries_for(state)
    objective = state.get("objective", "insight")
    include_media = bool(state.get("include_media", False))
    # For content, a query equals a section title on the first pass — map it back
    # to the section index so media can be stamped for slide mapping.
    section_index_of = {title: i for i, title in enumerate(state.get("sections") or [])}
    existing = state.get("gathered", [])
    seen_urls = {s["url"] for s in existing}
    next_index = len(existing)

    tavily_calls = state.get("tavily_calls", 0)
    credits = 0.0
    new_sources: list[GatheredSource] = []
    new_media: list[MediaRef] = []
    warnings: list[str] = []
    image_urls: list[str] = []

    for query in queries:
        if tavily_calls >= ctx.max_tavily_calls:
            warnings.append(f"Tavily call cap ({ctx.max_tavily_calls}) reached; stopping gather")
            break
        try:
            search = await tavily_search(
                ctx.tavily,
                query=query,
                max_results=state["max_sources"],
                days=state.get("recency_days"),
            )
        except Exception as exc:
            warnings.append(f"tavily_search unavailable; degrading: {exc}")
            break
        tavily_calls += 1
        credits += search.credits
        image_urls.extend(search.image_urls)

        fresh: list[SearchResult] = [r for r in search.results if r.url not in seen_urls]
        # Enrich thin snippets with a single batched extract call (counts as one).
        thin = [r.url for r in fresh if len(r.content) < 200]
        content_by_url: dict[str, str] = {}
        if thin and tavily_calls < ctx.max_tavily_calls:
            try:
                content_by_url, extract_credits = await tavily_extract(ctx.tavily, urls=thin)
                tavily_calls += 1
                credits += extract_credits
            except Exception as exc:
                warnings.append(f"tavily_extract unavailable; using snippets: {exc}")

        for r in fresh:
            seen_urls.add(r.url)
            content = content_by_url.get(r.url) or r.content
            new_sources.append(
                GatheredSource(
                    index=next_index,
                    url=r.url,
                    title=r.title,
                    snippet=r.snippet,
                    content=content,
                    published_date=r.published_date,
                    age_days=_age_days(r.published_date),
                    query=query,
                )
            )
            next_index += 1

        # Content gathering: validate media per section (cap 3), skip on failure.
        if objective == "content" and include_media:
            source_page = _representative_page(fresh, search.results, query)
            section_index = section_index_of.get(query)
            new_media.extend(
                await _validate_section_media(ctx, search, source_page, section_index)
            )

    # Insight gathering keeps a single bounded global media validation pass.
    if objective == "insight":
        for img_url in image_urls[: state["max_sources"]]:
            ref = await ctx.media_fetcher(img_url, queries[0] if queries else state["query"])
            if ref is not None:
                new_media.append(ref)

    metrics.record_tavily_credits(credits)
    return {
        "gathered": new_sources,
        "media": new_media,
        "tavily_calls": tavily_calls,
        "tavily_credits": state.get("tavily_credits", 0.0) + credits,
        "warnings": warnings,
    }


async def gather_node(state: InsightState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_from_config(config)
    result, timed_out = await guarded(_gather(state, ctx), ctx.node_timeout_seconds)
    if timed_out or result is None:
        return {"warnings": ["gather node timed out; proceeding with sources so far"]}
    return result
