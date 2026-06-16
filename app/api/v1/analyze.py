"""POST /v1/analyze — comparative analysis vs researched benchmarks/standards.

Reuses the existing agent graph with objective="analyze", profile fixed to
"audit". The planner researches the REFERENCE (one sub-query per criterion,
deriving criteria when absent); the subject is user input and is never researched.
Synthesis emits per-criterion findings + ratings; grounding keeps a criterion only
when its standard side is entailed by sources.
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
from app.schemas.requests import AnalyzeRequest
from app.services.cache import CacheService, cache_key
from app.services.jobs import JobStore

router = APIRouter(tags=["analyze"])

# Above this many criteria the request runs async.
SYNC_CRITERIA_LIMIT = 3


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


def _cache_key(body: AnalyzeRequest) -> str:
    return cache_key(
        "analyze",
        {
            "subject": body.subject.strip().lower(),
            "reference": body.reference.strip().lower(),
            "criteria": body.criteria,
            "max_sources": body.max_sources,
            "recency_days": body.recency_days,
            "profile": "audit",
        },
    )


async def _run_and_cache(
    *, ctx: AgentContext, graph: object, request_id: str, body: AnalyzeRequest,
    cache: CacheService, key: str, settings: Settings,
) -> Envelope:
    # Planner always runs to build reference research queries / derive criteria.
    envelope = await run_agent(
        graph,  # type: ignore[arg-type]
        ctx,
        request_id=request_id,
        query=body.reference,  # gather researches the reference/standards
        profile="audit",
        model_prefs=body.model_prefs,
        recency_days=body.recency_days,
        max_sources=body.max_sources,
        path="multi_step",
        seed_usage=[],
        seed_warnings=[],
        objective="analyze",
        criteria=body.criteria,
        subject=body.subject,
        reference=body.reference,
    )
    score = envelope.quality.grounding_score or 0.0
    metrics.observe_grounding("analyze", score)
    if score >= settings.agent_grounding_threshold:
        await cache.set(key, envelope.model_dump())
    return envelope


@router.post(
    "/analyze",
    summary="Compare a subject against researched benchmarks",
    description=(
        "Runs the agent (objective=analyze, profile audit). The planner researches "
        "the REFERENCE (deriving 3-6 criteria when none are given); the subject is "
        "user input and is never researched. Per criterion: heading + finding + a "
        "strong/adequate/gap rating + recommendation. A criterion is dropped if its "
        "standards side cannot be grounded. Sync when <=3 criteria, else 202 + job."
    ),
    responses={
        200: {
            "description": "Audit envelope (blocks tagged by criterion + rating)",
            "content": {"application/json": {"example": ENVELOPE_EXAMPLE}},
        },
        202: {"description": "Accepted; runs async — poll the job"},
        **AGENT_ERRORS,
    },
)
async def analyze_endpoint(
    body: AnalyzeRequest,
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
        metrics.record_cache("analyze", hit=True)
        return Envelope.model_validate(cached)
    metrics.record_cache("analyze", hit=False)

    ctx = _build_context(router=router_dep, tavily=tavily, consumer=consumer, settings=settings)
    graph = request.app.state.agent_graph

    # Async above the criteria limit. With no criteria provided the planner derives
    # 3-6, so we run those asynchronously too.
    is_async = (body.criteria is None) or (len(body.criteria) > SYNC_CRITERIA_LIMIT)
    if is_async:
        jobs: JobStore = request.app.state.jobs
        job_id = await jobs.create("analyze")
        background.add_task(
            _run_analyze_job, jobs=jobs, job_id=job_id, ctx=ctx, graph=graph,
            request_id=request_id, body=body, cache=cache, key=key, settings=settings,
        )
        response.status_code = status.HTTP_202_ACCEPTED
        return {"job_id": job_id, "status": "pending"}

    return await _run_and_cache(
        ctx=ctx, graph=graph, request_id=request_id, body=body,
        cache=cache, key=key, settings=settings,
    )


async def _run_analyze_job(
    *, jobs: JobStore, job_id: str, ctx: AgentContext, graph: object, request_id: str,
    body: AnalyzeRequest, cache: CacheService, key: str, settings: Settings,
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
