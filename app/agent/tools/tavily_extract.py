"""Extract tool: reuses the Phase 1 Tavily extract client.

Returns clean per-URL content used to enrich gathered sources. Mirrors the
extraction logic of `app.services.extract` but yields plain dicts the gather
node folds into `GatheredSource`s rather than a full Envelope.
"""

from __future__ import annotations

from typing import Any

from app.observability.tracing import get_tracer, set_span_attrs

# Cap extracted content so one huge page cannot dominate the context.
MAX_CONTENT_CHARS = 4000
CREDITS_PER_URL = 1.0


async def tavily_extract(tavily: Any, *, urls: list[str]) -> tuple[dict[str, str], float]:
    """Extract full content for `urls`. Returns (url -> content, credits)."""
    if not urls:
        return {}, 0.0
    with get_tracer().start_as_current_span("tool.tavily_extract") as span:
        set_span_attrs(span, {"tool": "tavily_extract", "url_count": len(urls)})
        response = await tavily.extract(urls=urls)
    results = response.get("results", [])
    content_by_url: dict[str, str] = {}
    for result in results:
        url = result.get("url", "")
        content = (result.get("raw_content") or result.get("content") or "")[:MAX_CONTENT_CHARS]
        if url and content:
            content_by_url[url] = content
    return content_by_url, CREDITS_PER_URL * len(results)
