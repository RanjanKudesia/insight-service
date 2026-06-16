"""Application factory: lifespan (redis pool + services), middleware, routers.

Phase 4 wires resilience (circuit breakers + retries), observability (OTel +
Prometheus), feedback, rate limiting, the timeout budget, and graceful shutdown.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Response, status
from redis.asyncio import Redis

from app.agent.graph import build_graph
from app.api.deps import enforce_rate_limit
from app.api.v1 import analyze, content, extract, feedback, insights, jobs, meta, summarize
from app.core.circuit_breaker import (
    BreakerRegistry,
    ConsecutiveCircuitBreaker,
    RollingCircuitBreaker,
)
from app.core.config import Provider, Settings, get_settings
from app.core.models.anthropic_adapter import AnthropicAdapter
from app.core.models.base import ModelAdapter
from app.core.models.breaker_adapter import BreakerAdapter
from app.core.models.openai_adapter import OpenAIAdapter
from app.core.models.router import ModelRouter
from app.observability import metrics
from app.observability.logging import RequestContextMiddleware, configure_logging, get_logger
from app.observability.tracing import configure_tracing
from app.services.cache import CacheService
from app.services.feedback import FeedbackStore
from app.services.jobs import JobStore
from app.services.tavily_breaker import BreakerTavily
from app.services.tavily_client import TavilyService

API_DESCRIPTION = (
    "Structured, grounded web content with citations and quality metadata. "
    "A LangGraph agent (insights/content/analyze) searches, drafts, and strictly "
    "grounds every block against retrieved sources — citations only ever reference "
    "gathered URLs. Hardened in Phase 4 with circuit breakers, retries, a timeout "
    "budget, OpenTelemetry tracing, Prometheus metrics, rate limiting, and feedback."
)


def _build_adapters(
    settings: Settings, breakers: BreakerRegistry
) -> dict[Provider, ModelAdapter]:
    """Construct provider adapters wrapped with per-provider circuit breakers."""
    raw: dict[Provider, ModelAdapter] = {
        "anthropic": AnthropicAdapter(
            settings.anthropic_api_key, max_retries=settings.provider_max_retries
        ),
        "openai": OpenAIAdapter(
            settings.openai_api_key, max_retries=settings.provider_max_retries
        ),
    }
    wrapped: dict[Provider, ModelAdapter] = {}
    for provider, adapter in raw.items():
        breaker = RollingCircuitBreaker(
            failure_threshold=settings.breaker_failure_threshold,
            window_seconds=settings.breaker_window_seconds,
            open_seconds=settings.breaker_open_seconds,
        )
        breakers.register(f"provider:{provider}", breaker)
        wrapped[provider] = BreakerAdapter(adapter, breaker)
    return wrapped


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    settings.validate_required()

    log = get_logger()
    log.info("config_summary", **settings.redacted_summary())

    breakers = BreakerRegistry()
    app.state.breakers = breakers

    redis: Redis = Redis.from_url(settings.redis_url, decode_responses=True)
    app.state.redis = redis
    app.state.cache = CacheService(redis, settings.cache_ttl_seconds)
    app.state.jobs = JobStore(redis, settings.job_ttl_seconds)
    app.state.feedback = FeedbackStore(redis, settings.feedback_ttl_seconds)

    tavily_inner = TavilyService(settings.tavily_api_key)
    tavily_breaker = ConsecutiveCircuitBreaker(
        threshold=settings.tavily_breaker_threshold,
        open_seconds=settings.tavily_breaker_open_seconds,
    )
    breakers.register("tavily", tavily_breaker)
    app.state.tavily_inner = tavily_inner
    app.state.tavily = BreakerTavily(
        tavily_inner, tavily_breaker, max_retries=settings.provider_max_retries
    )

    adapters = _build_adapters(settings, breakers)
    app.state.adapters = adapters
    app.state.router = ModelRouter(settings, adapters)
    app.state.agent_graph = build_graph()
    log.info("startup_complete", redis_url=settings.redis_url)

    try:
        yield
    finally:
        # Graceful shutdown: drain in-flight jobs, then close clients.
        try:
            interrupted = await app.state.jobs.drain_inflight()
            if interrupted:
                log.info("drained_inflight_jobs", count=interrupted)
        except Exception:
            log.error("drain_inflight_failed")
        for adapter in adapters.values():
            closer = getattr(adapter, "_inner", adapter)
            close = getattr(closer, "close", None)
            if close is not None:
                try:
                    await close()
                except Exception:
                    pass
        try:
            await tavily_inner.close()
        except Exception:
            pass
        await redis.aclose()
        log.info("shutdown_complete")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title="insight-service",
        version=settings.version,
        description=API_DESCRIPTION,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.add_middleware(RequestContextMiddleware)
    configure_tracing(settings, app)

    # All v1 product routes are rate limited per consumer.
    rl = [Depends(enforce_rate_limit)]
    app.include_router(extract.router, prefix="/v1", dependencies=rl)
    app.include_router(summarize.router, prefix="/v1", dependencies=rl)
    app.include_router(insights.router, prefix="/v1", dependencies=rl)
    app.include_router(content.router, prefix="/v1", dependencies=rl)
    app.include_router(analyze.router, prefix="/v1", dependencies=rl)
    app.include_router(feedback.router, prefix="/v1", dependencies=rl)
    app.include_router(jobs.router, prefix="/v1", dependencies=rl)
    app.include_router(meta.router, prefix="/v1", dependencies=rl)

    @app.get("/healthz", tags=["health"])
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", tags=["health"])
    async def readyz(response: Response) -> dict[str, str]:
        redis: Redis = app.state.redis
        try:
            await redis.ping()
        except Exception:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return {"status": "redis_unavailable"}
        return {"status": "ready"}

    @app.get("/metrics", tags=["ops"], include_in_schema=False)
    async def prometheus_metrics() -> Response:
        payload, content_type = metrics.render(app.state.breakers)
        return Response(content=payload, media_type=content_type)

    return app


app = create_app()
