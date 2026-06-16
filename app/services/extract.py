"""Tavily-backed extraction: URLs -> clean ContentBlocks + citations.

No LLM call — this endpoint is intentionally cheap. The Tavily client is
injected so tests can supply a mock with an async `extract(urls=...)` method.
"""

from __future__ import annotations

import time
from typing import Any, Protocol

from app.schemas.envelope import (
    Citation,
    ContentBlock,
    Envelope,
    Profile,
    Usage,
)

# Tavily charges ~1 credit per extracted URL (basic depth).
CREDITS_PER_URL = 1.0
# Cap block text so a single huge page doesn't blow up the envelope.
MAX_BLOCK_CHARS = 4000


class TavilyExtractClient(Protocol):
    async def extract(self, urls: list[str]) -> dict[str, Any]: ...


def _blocks_from_content(url: str, content: str, idx: int) -> list[ContentBlock]:
    """Split a page's raw content into paragraph text blocks."""
    blocks: list[ContentBlock] = []
    paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [content.strip()] if content.strip() else []
    for p_idx, para in enumerate(paragraphs):
        text = para[:MAX_BLOCK_CHARS]
        blocks.append(
            ContentBlock(
                block_id=f"src{idx}-b{p_idx}",
                type="text",
                text=text,
            )
        )
    return blocks


async def extract_urls(
    *,
    request_id: str,
    urls: list[str],
    profile: Profile,
    client: TavilyExtractClient,
) -> Envelope:
    start = time.perf_counter()
    warnings: list[str] = []

    response = await client.extract(urls=urls)
    results = response.get("results", [])
    failed = response.get("failed_results", []) or response.get("failed", [])

    blocks: list[ContentBlock] = []
    citations: list[Citation] = []

    for idx, result in enumerate(results):
        url = result.get("url", "")
        content = result.get("raw_content") or result.get("content") or ""
        page_blocks = _blocks_from_content(url, content, idx)
        blocks.extend(page_blocks)
        citations.append(
            Citation(
                url=url,
                title=result.get("title"),
                snippet=content[:200] if content else None,
                block_ids=[b.block_id for b in page_blocks],
            )
        )

    for failure in failed:
        failed_url = failure.get("url") if isinstance(failure, dict) else str(failure)
        warnings.append(f"Failed to extract: {failed_url}")

    latency_ms = (time.perf_counter() - start) * 1000
    return Envelope(
        request_id=request_id,
        profile=profile,
        blocks=blocks,
        citations=citations,
        usage=Usage(
            tavily_credits=CREDITS_PER_URL * len(results),
            latency_ms=round(latency_ms, 2),
        ),
        warnings=warnings,
    )
