"""POST /v1/extract."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Request, Response, status

from app.api.deps import CacheDep, ConsumerDep, TavilyDep
from app.schemas.envelope import Envelope
from app.schemas.requests import ExtractRequest
from app.services.cache import CacheService, cache_key
from app.services.extract import TavilyExtractClient, extract_urls
from app.services.jobs import JobStore

router = APIRouter(tags=["extract"])

# Offload to a background job above these thresholds.
URL_SYNC_LIMIT = 5


async def _run_extract(
    *,
    request_id: str,
    urls: list[str],
    profile: str,
    client: TavilyExtractClient,
    cache: CacheService,
    key: str,
) -> Envelope:
    envelope = await extract_urls(
        request_id=request_id,
        urls=urls,
        profile=profile,  # type: ignore[arg-type]
        client=client,
    )
    await cache.set(key, envelope.model_dump())
    return envelope


@router.post(
    "/extract",
    summary="Extract clean content blocks from URLs",
    description=(
        "Tavily-backed extraction of up to 10 URLs into typed content blocks with "
        "one citation per source. Cheap (no LLM). Cached. Large inputs (>5 URLs) "
        "run async and return 202 + job_id."
    ),
)
async def extract_endpoint(
    body: ExtractRequest,
    request: Request,
    response: Response,
    consumer: ConsumerDep,
    cache: CacheDep,
    tavily: TavilyDep,
    background: BackgroundTasks,
) -> Envelope | dict[str, str]:
    request_id: str = request.state.request_id
    urls = [str(u) for u in body.urls]

    key = cache_key("extract", {"urls": sorted(urls), "profile": body.profile})
    cached = await cache.get(key)
    if cached is not None:
        return Envelope.model_validate(cached)

    # Large inputs are processed asynchronously via the job store.
    if len(urls) > URL_SYNC_LIMIT:
        jobs: JobStore = request.app.state.jobs
        job_id = await jobs.create("extract")
        background.add_task(
            _run_extract_job,
            jobs=jobs,
            job_id=job_id,
            request_id=request_id,
            urls=urls,
            profile=body.profile,
            client=tavily,
            cache=cache,
            key=key,
        )
        response.status_code = status.HTTP_202_ACCEPTED
        return {"job_id": job_id, "status": "pending"}

    return await _run_extract(
        request_id=request_id,
        urls=urls,
        profile=body.profile,
        client=tavily,
        cache=cache,
        key=key,
    )


async def _run_extract_job(
    *,
    jobs: JobStore,
    job_id: str,
    request_id: str,
    urls: list[str],
    profile: str,
    client: TavilyExtractClient,
    cache: CacheService,
    key: str,
) -> None:
    await jobs.mark_running(job_id)
    try:
        envelope = await _run_extract(
            request_id=request_id,
            urls=urls,
            profile=profile,
            client=client,
            cache=cache,
            key=key,
        )
        await jobs.mark_succeeded(job_id, envelope.model_dump())
    except Exception as exc:
        await jobs.mark_failed(job_id, str(exc))
