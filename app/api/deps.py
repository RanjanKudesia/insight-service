"""API dependencies: auth, consumer resolution, rate limiting, service accessors."""

from __future__ import annotations

from typing import Annotated

import structlog
from fastapi import Depends, Header, HTTPException, Request, status

from app.core.config import ConsumerConfig, Settings, get_settings
from app.core.models.router import ModelRouter
from app.core.security import AuthError, resolve_consumer
from app.services.cache import CacheService
from app.services.extract import TavilyExtractClient
from app.services.feedback import FeedbackStore
from app.services.jobs import JobStore
from app.services.ratelimit import RateLimiter


def get_settings_dep() -> Settings:
    return get_settings()


SettingsDep = Annotated[Settings, Depends(get_settings_dep)]


async def require_consumer(
    request: Request,
    settings: SettingsDep,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> ConsumerConfig:
    """Resolve and bind the consumer from the X-API-Key header (401 on failure)."""
    try:
        consumer = resolve_consumer(x_api_key, settings)
    except AuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "ApiKey"},
        ) from exc

    request.state.consumer_id = consumer.id
    structlog.contextvars.bind_contextvars(consumer_id=consumer.id)
    return consumer


ConsumerDep = Annotated[ConsumerConfig, Depends(require_consumer)]


def get_router(request: Request) -> ModelRouter:
    router: ModelRouter = request.app.state.router
    return router


def get_cache(request: Request) -> CacheService:
    cache: CacheService = request.app.state.cache
    return cache


def get_jobs(request: Request) -> JobStore:
    jobs: JobStore = request.app.state.jobs
    return jobs


def get_tavily(request: Request) -> TavilyExtractClient:
    tavily: TavilyExtractClient = request.app.state.tavily
    return tavily


def get_feedback(request: Request) -> FeedbackStore:
    store: FeedbackStore = request.app.state.feedback
    return store


RouterDep = Annotated[ModelRouter, Depends(get_router)]
CacheDep = Annotated[CacheService, Depends(get_cache)]
JobsDep = Annotated[JobStore, Depends(get_jobs)]
TavilyDep = Annotated[TavilyExtractClient, Depends(get_tavily)]
FeedbackDep = Annotated[FeedbackStore, Depends(get_feedback)]


async def enforce_rate_limit(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    """Router-level guard: fixed-window per-consumer rate limit. Resolves the
    consumer first (so unknown keys 401 consistently), then checks the window.
    Reads the per-app settings so a test/runtime override is honored."""
    settings: Settings = request.app.state.settings
    try:
        consumer = resolve_consumer(x_api_key, settings)
    except AuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "ApiKey"},
        ) from exc

    limiter = RateLimiter(request.app.state.redis)
    limit = settings.rate_limit_per_min_override or consumer.rate_limit_per_min
    allowed, retry_after = await limiter.check(consumer.id, limit)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )
