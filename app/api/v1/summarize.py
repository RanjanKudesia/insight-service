"""POST /v1/summarize."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Response, status

from app.api.deps import CacheDep, ConsumerDep, RouterDep, TavilyDep
from app.core.config import ConsumerConfig
from app.core.models.router import ModelRouter
from app.schemas.envelope import Envelope
from app.schemas.requests import ModelPrefs, SummarizeRequest
from app.services.cache import CacheService, cache_key
from app.services.extract import TavilyExtractClient, extract_urls
from app.services.jobs import JobStore
from app.services.summarize import summarize_text

router = APIRouter(tags=["summarize"])

# Offload to a background job above these thresholds.
CHAR_SYNC_LIMIT = 20_000
URL_SYNC_LIMIT = 5


async def _resolve_text(
    *,
    request_id: str,
    body: SummarizeRequest,
    tavily: TavilyExtractClient,
) -> str:
    """Return the text to summarize, extracting URLs first if needed."""
    if body.text:
        return body.text
    urls = [str(u) for u in (body.urls or [])]
    extracted = await extract_urls(
        request_id=request_id, urls=urls, profile=body.profile, client=tavily
    )
    return "\n\n".join(b.text or "" for b in extracted.blocks)


async def _run_summarize(
    *,
    request_id: str,
    text: str,
    body: SummarizeRequest,
    consumer: ConsumerConfig,
    router: ModelRouter,
    cache: CacheService,
    key: str,
) -> Envelope:
    envelope = await summarize_text(
        request_id=request_id,
        text=text,
        max_points=body.max_points,
        profile=body.profile,
        prefs=body.model_prefs,
        consumer=consumer,
        router=router,
    )
    await cache.set(key, envelope.model_dump())
    return envelope


@router.post(
    "/summarize",
    summary="Summarize text or URLs",
    description=(
        "LLM summary (heading + key points) of provided text, or of URLs which are "
        "extracted first. Routed via ModelRouter (task=summarize) with provider "
        "fallback. Cached. Large inputs run async and return 202 + job_id."
    ),
)
async def summarize_endpoint(
    body: SummarizeRequest,
    request: Request,
    response: Response,
    consumer: ConsumerDep,
    cache: CacheDep,
    router: RouterDep,
    tavily: TavilyDep,
    background: BackgroundTasks,
) -> Envelope | dict[str, str]:
    request_id: str = request.state.request_id
    prefs: ModelPrefs = body.model_prefs

    urls = [str(u) for u in (body.urls or [])]
    key = cache_key(
        "summarize",
        {
            "text": body.text,
            "urls": sorted(urls),
            "max_points": body.max_points,
            "profile": body.profile,
            "provider": prefs.provider,
            "tier": prefs.tier,
            "overrides": prefs.overrides,
        },
    )
    cached = await cache.get(key)
    if cached is not None:
        return Envelope.model_validate(cached)

    large = (body.text is not None and len(body.text) > CHAR_SYNC_LIMIT) or len(
        urls
    ) > URL_SYNC_LIMIT
    if large:
        jobs: JobStore = request.app.state.jobs
        job_id = await jobs.create("summarize")
        background.add_task(
            _run_summarize_job,
            jobs=jobs,
            job_id=job_id,
            request_id=request_id,
            body=body,
            consumer=consumer,
            router=router,
            cache=cache,
            tavily=tavily,
            key=key,
        )
        response.status_code = status.HTTP_202_ACCEPTED
        return {"job_id": job_id, "status": "pending"}

    text = await _resolve_text(request_id=request_id, body=body, tavily=tavily)
    if not text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No text available to summarize after extraction",
        )
    return await _run_summarize(
        request_id=request_id,
        text=text,
        body=body,
        consumer=consumer,
        router=router,
        cache=cache,
        key=key,
    )


async def _run_summarize_job(
    *,
    jobs: JobStore,
    job_id: str,
    request_id: str,
    body: SummarizeRequest,
    consumer: ConsumerConfig,
    router: ModelRouter,
    cache: CacheService,
    tavily: TavilyExtractClient,
    key: str,
) -> None:
    await jobs.mark_running(job_id)
    try:
        text = await _resolve_text(request_id=request_id, body=body, tavily=tavily)
        envelope = await _run_summarize(
            request_id=request_id,
            text=text,
            body=body,
            consumer=consumer,
            router=router,
            cache=cache,
            key=key,
        )
        await jobs.mark_succeeded(job_id, envelope.model_dump())
    except Exception as exc:
        await jobs.mark_failed(job_id, str(exc))
