"""LLM summarization via ModelRouter (no web access).

Produces a heading block, an overview text block, and one text block per
key point. On provider error, falls back to the other provider at the same
tier and records a warning.
"""

from __future__ import annotations

import time
from typing import Any

from app.core.config import ConsumerConfig
from app.core.models.base import ProviderError
from app.core.models.router import BoundModel, ModelRouter
from app.observability import metrics
from app.schemas.envelope import (
    ContentBlock,
    Envelope,
    ModelUsage,
    Profile,
    Usage,
)
from app.schemas.requests import ModelPrefs

TASK = "summarize"

_SYSTEM = (
    "You are a precise summarization engine. Summarize the provided text into a "
    "short title, a one-paragraph overview, and a list of concise key points. "
    "Do not invent facts not present in the text."
)

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "overview": {"type": "string"},
        "key_points": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "overview", "key_points"],
}


def _build_blocks(parsed: dict[str, Any], max_points: int) -> list[ContentBlock]:
    blocks: list[ContentBlock] = [
        ContentBlock(block_id="h0", type="heading", text=str(parsed.get("title", "Summary"))),
        ContentBlock(block_id="t0", type="text", text=str(parsed.get("overview", ""))),
    ]
    points = parsed.get("key_points", []) or []
    for i, point in enumerate(points[:max_points]):
        blocks.append(ContentBlock(block_id=f"p{i}", type="text", text=str(point)))
    return blocks


async def _invoke(bound: BoundModel, prompt: str) -> tuple[dict[str, Any], ModelUsage]:
    parsed, result = await bound.adapter.complete_structured(
        model=bound.model,
        system=_SYSTEM,
        prompt=prompt,
        schema=_SCHEMA,
        max_tokens=1024,
    )
    metrics.record_provider_call(bound.provider, bound.model, bound.task)
    usage = ModelUsage(
        task=bound.task,
        provider=bound.provider,
        model=bound.model,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )
    return parsed, usage


async def summarize_text(
    *,
    request_id: str,
    text: str,
    max_points: int,
    profile: Profile,
    prefs: ModelPrefs,
    consumer: ConsumerConfig,
    router: ModelRouter,
) -> Envelope:
    start = time.perf_counter()
    warnings: list[str] = []

    prompt = f"Summarize the following into at most {max_points} key points:\n\n{text}"
    bound = router.resolve(TASK, prefs, consumer)

    try:
        parsed, usage = await _invoke(bound, prompt)
    except ProviderError as exc:
        warnings.append(f"Provider '{bound.provider}' failed: {exc}")
        fallback = router.fallback_for(bound, consumer)
        if fallback is None:
            raise
        warnings.append(f"Fell back to provider '{fallback.provider}'")
        parsed, usage = await _invoke(fallback, prompt)

    blocks = _build_blocks(parsed, max_points)
    latency_ms = (time.perf_counter() - start) * 1000
    return Envelope(
        request_id=request_id,
        profile=profile,
        blocks=blocks,
        usage=Usage(models_used=[usage], latency_ms=round(latency_ms, 2)),
        warnings=warnings,
    )
