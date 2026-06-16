"""POST /v1/content — content gathering for downstream document generation.

Reuses the existing agent graph with objective="content". Sections (explicit or
planner-generated) become the gather sub-queries; synthesis emits per-section
slide-ready blocks tagged with section metadata so consumers map blocks -> slides.
"""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Request, Response, status

from app.agent.graph import run_agent
from app.agent.runtime import AgentContext
from app.agent.tools.media_fetch import media_fetch
from app.api.deps import CacheDep, ConsumerDep, RouterDep, SettingsDep, TavilyDep
from app.api.openapi import AGENT_ERRORS, ENVELOPE_EXAMPLE
from app.core.config import ConsumerConfig, Settings
from app.core.models.router import ModelRouter
from app.observability import metrics
from app.schemas.envelope import Envelope
from app.schemas.requests import ContentRequest
from app.services.cache import CacheService, cache_key
from app.services.jobs import JobStore

router = APIRouter(tags=["content"])

# Above this many sections (provided or planned) the request runs async.
SYNC_SECTION_LIMIT = 4


def _build_context(
    *, router: ModelRouter, tavily: object, consumer: ConsumerConfig, settings: Settings
) -> AgentContext:
    return AgentContext(
        router=router,
        tavily=tavily,
        consumer=consumer,
        media_fetcher=media_fetch,
        grounding_threshold=settings.agent_grounding_threshold,
        max_gather_loops=settings.agent_max_gather_loops,
        max_tavily_calls=settings.agent_max_tavily_calls,
        node_timeout_seconds=settings.agent_node_timeout_seconds,
        max_sub_queries=settings.agent_max_sub_queries,
    )


def _cache_key(body: ContentRequest) -> str:
    return cache_key(
        "content",
        {
            "topic": body.topic.strip().lower(),
            "profile": body.profile,
            "sections": body.sections,
            "tone": body.tone,
            "include_media": body.include_media,
            "max_sources": body.max_sources,
            "recency_days": body.recency_days,
        },
    )


async def _run_and_cache(
    *, ctx: AgentContext, graph: object, request_id: str, body: ContentRequest,
    cache: CacheService, key: str, settings: Settings,
) -> Envelope:
    # Explicit sections bypass the planner (route "simple" + seed the plan);
    # otherwise the planner builds a 4-8 section outline ("multi_step").
    path = "simple" if body.sections else "multi_step"
    envelope = await run_agent(
        graph,  # type: ignore[arg-type]
        ctx,
        request_id=request_id,
        query=body.topic,
        profile=body.profile,
        model_prefs=body.model_prefs,
        recency_days=body.recency_days,
        max_sources=body.max_sources,
        path=path,
        seed_usage=[],
        seed_warnings=[],
        objective="content",
        sections=body.sections,
        tone=body.tone,
        include_media=body.include_media,
        plan=body.sections,
    )
    score = envelope.quality.grounding_score or 0.0
    metrics.observe_grounding("content", score)
    if score >= settings.agent_grounding_threshold:
        await cache.set(key, envelope.model_dump())
    return envelope


@router.post(
    "/content",
    summary="Gather slide-ready content for a topic",
    description=(
        "Runs the agent (objective=content, default profile pptx). Explicit "
        "`sections` bypass the planner; otherwise a 4-8 section outline is planned. "
        "Blocks carry section_index/section_title and validated media carry "
        "section_index so consumers can map blocks -> slides. Sync when <=4 "
        "sections, else 202 + job_id."
    ),
    responses={
        200: {
            "description": "Content envelope (blocks tagged by section)",
            "content": {"application/json": {"example": ENVELOPE_EXAMPLE}},
        },
        202: {"description": "Accepted; runs async — poll the job"},
        **AGENT_ERRORS,
    },
)
async def content_endpoint(
    body: ContentRequest,
    request: Request,
    response: Response,
    consumer: ConsumerDep,
    cache: CacheDep,
    router_dep: RouterDep,
    tavily: TavilyDep,
    settings: SettingsDep,
    background: BackgroundTasks,
) -> Envelope | dict[str, str]:
    request_id: str = request.state.request_id
    key = _cache_key(body)
    cached = await cache.get(key)
    if cached is not None:
        metrics.record_cache("content", hit=True)
        return Envelope.model_validate(cached)
    metrics.record_cache("content", hit=False)

    ctx = _build_context(router=router_dep, tavily=tavily, consumer=consumer, settings=settings)
    graph = request.app.state.agent_graph

    # Async when sections exceed the sync limit. When no sections are provided the
    # planner targets 4-8 (> limit), so we run those asynchronously too.
    is_async = (body.sections is None) or (len(body.sections) > SYNC_SECTION_LIMIT)
    if is_async:
        jobs: JobStore = request.app.state.jobs
        job_id = await jobs.create("content")
        background.add_task(
            _run_content_job, jobs=jobs, job_id=job_id, ctx=ctx, graph=graph,
            request_id=request_id, body=body, cache=cache, key=key, settings=settings,
        )
        response.status_code = status.HTTP_202_ACCEPTED
        return {"job_id": job_id, "status": "pending"}

    return await _run_and_cache(
        ctx=ctx, graph=graph, request_id=request_id, body=body,
        cache=cache, key=key, settings=settings,
    )


async def _run_content_job(
    *, jobs: JobStore, job_id: str, ctx: AgentContext, graph: object, request_id: str,
    body: ContentRequest, cache: CacheService, key: str, settings: Settings,
) -> None:
    await jobs.mark_running(job_id)
    try:
        envelope = await _run_and_cache(
            ctx=ctx, graph=graph, request_id=request_id, body=body,
            cache=cache, key=key, settings=settings,
        )
        await jobs.mark_succeeded(job_id, envelope.model_dump())
    except Exception as exc:
        await jobs.mark_failed(job_id, str(exc))
