"""Per-request agent context and shared LLM/timeout helpers.

Dependencies (ModelRouter, Tavily client, caps, consumer) are carried on an
`AgentContext` that is passed through the LangGraph `config` on every
invocation — never a module-level singleton — so concurrent requests with
different model_prefs/consumers cannot collide.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, cast

from langchain_core.runnables import RunnableConfig

from app.core.config import ConsumerConfig, Tier
from app.core.models.base import ProviderError
from app.core.models.router import ModelRouter
from app.observability import metrics
from app.observability.tracing import get_tracer, set_span_attrs
from app.schemas.envelope import MediaRef, ModelUsage
from app.schemas.requests import ModelPrefs

# Ordering used when a node's preferred tier is not allowed for the consumer.
_TIER_ORDER: tuple[Tier, ...] = ("fast", "balanced", "best")

# The agent needs a Tavily-shaped client exposing async `search` + `extract`;
# both TavilyService (prod) and the test stub satisfy this. Typed as Any on the
# context to avoid coupling to a Protocol here.
MediaFetcher = Callable[[str, str], Awaitable[MediaRef | None]]


@dataclass(slots=True)
class AgentContext:
    """Request-scoped dependencies and caps for one agent invocation."""

    router: ModelRouter
    tavily: Any  # TavilyClient-shaped (search + extract)
    consumer: ConsumerConfig
    media_fetcher: MediaFetcher
    grounding_threshold: float
    max_gather_loops: int
    max_tavily_calls: int
    node_timeout_seconds: float
    max_sub_queries: int


CONFIG_KEY = "agent_context"


def ctx_from_config(config: RunnableConfig) -> AgentContext:
    """Extract the AgentContext from the LangGraph runnable config."""
    configurable = config.get("configurable") or {}
    ctx = configurable.get(CONFIG_KEY)
    if ctx is None:  # pragma: no cover - programmer error
        raise RuntimeError("AgentContext missing from graph config")
    return cast(AgentContext, ctx)


def pick_tier(consumer: ConsumerConfig, preferred: Tier) -> Tier:
    """Return `preferred` if the consumer allows it, else the closest allowed
    tier. Keeps node tier defaults from tripping the allowlist (e.g. an audit
    consumer that disallows the 'fast' tier)."""
    if preferred in consumer.allowed_tiers:
        return preferred
    for tier in _TIER_ORDER:
        if tier in consumer.allowed_tiers:
            return tier
    return preferred  # nothing allowed; let the router raise downstream


@dataclass(slots=True)
class LLMOutcome:
    """Result of a routed LLM call, including usage + any fallback warnings."""

    parsed: dict[str, Any]
    usage: ModelUsage
    warnings: list[str]


async def call_structured(
    ctx: AgentContext,
    *,
    task: str,
    tier: Tier,
    prefs: ModelPrefs,
    system: str,
    prompt: str,
    schema: dict[str, Any],
    max_tokens: int = 1024,
) -> LLMOutcome:
    """Resolve a model for `task` at `tier`, call complete_structured, and fall
    back to the other provider on ProviderError (mirrors the Phase 1 service).
    Honors per-task overrides in `prefs`."""
    node_prefs = ModelPrefs(
        provider=prefs.provider,
        tier=pick_tier(ctx.consumer, tier),
        overrides=prefs.overrides,
    )
    bound = ctx.router.resolve(task, node_prefs, ctx.consumer)
    warnings: list[str] = []
    tracer = get_tracer()
    with tracer.start_as_current_span("llm.call") as span:
        set_span_attrs(span, {"task": task, "provider": bound.provider, "model": bound.model})
        try:
            parsed, result = await bound.adapter.complete_structured(
                model=bound.model,
                system=system,
                prompt=prompt,
                schema=schema,
                max_tokens=max_tokens,
            )
        except ProviderError as exc:
            warnings.append(f"Provider '{bound.provider}' failed for task '{task}': {exc}")
            fallback = ctx.router.fallback_for(bound, ctx.consumer)
            if fallback is None:
                raise
            warnings.append(f"Fell back to provider '{fallback.provider}' for task '{task}'")
            parsed, result = await fallback.adapter.complete_structured(
                model=fallback.model,
                system=system,
                prompt=prompt,
                schema=schema,
                max_tokens=max_tokens,
            )
            bound = fallback
            set_span_attrs(
                span, {"provider": bound.provider, "model": bound.model, "fellback": True}
            )
        set_span_attrs(
            span, {"input_tokens": result.input_tokens, "output_tokens": result.output_tokens}
        )

    metrics.record_provider_call(bound.provider, bound.model, task)
    usage = ModelUsage(
        task=task,
        provider=bound.provider,
        model=bound.model,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )
    return LLMOutcome(parsed=parsed, usage=usage, warnings=warnings)


async def guarded(coro: Awaitable[Any], timeout_seconds: float) -> tuple[Any, bool]:
    """Run `coro` under a wall-clock timeout. Returns (result|None, timed_out)."""
    try:
        return await asyncio.wait_for(coro, timeout_seconds), False
    except TimeoutError:
        return None, True
