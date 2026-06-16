"""Search tool: wraps the existing Tavily client (search with images)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.observability.tracing import get_tracer, set_span_attrs

# Tavily charges ~1 credit per basic search.
CREDITS_PER_SEARCH = 1.0


@dataclass(slots=True)
class SearchResult:
    """One normalized search hit."""

    url: str
    title: str | None
    content: str
    snippet: str | None
    published_date: str | None


@dataclass(slots=True)
class SearchResponse:
    results: list[SearchResult] = field(default_factory=list)
    image_urls: list[str] = field(default_factory=list)
    credits: float = 0.0


async def tavily_search(
    tavily: Any,
    *,
    query: str,
    max_results: int,
    days: int | None,
) -> SearchResponse:
    """Run a Tavily search and normalize the response."""
    with get_tracer().start_as_current_span("tool.tavily_search") as span:
        set_span_attrs(span, {"tool": "tavily_search", "max_results": max_results})
        raw = await tavily.search(
            query,
            max_results=max_results,
            include_images=True,
            days=days,
        )
    results = [
        SearchResult(
            url=r.get("url", ""),
            title=r.get("title"),
            content=r.get("content") or r.get("raw_content") or "",
            snippet=(r.get("content") or "")[:200] or None,
            published_date=r.get("published_date"),
        )
        for r in raw.get("results", [])
        if r.get("url")
    ]
    # Tavily returns images as plain URLs or {url, description} dicts.
    images: list[str] = []
    for img in raw.get("images", []) or []:
        if isinstance(img, dict):
            url = img.get("url")
        else:
            url = img
        if url:
            images.append(url)
    return SearchResponse(results=results, image_urls=images, credits=CREDITS_PER_SEARCH)
