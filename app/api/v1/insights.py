"""POST /v1/insights — the grounded-insights agent endpoint."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Request, Response, status

from app.agent.graph import run_agent
from app.agent.nodes.router import classify_path
from app.agent.runtime import AgentContext
from app.agent.tools.media_fetch import media_fetch
from app.api.deps import CacheDep, ConsumerDep, RouterDep, SettingsDep, TavilyDep
from app.api.openapi import AGENT_ERRORS, ENVELOPE_EXAMPLE
from app.core.config import ConsumerConfig, Settings
from app.core.models.router import ModelRouter
from app.observability import metrics
from app.schemas.envelope import Envelope, ModelUsage
from app.schemas.requests import InsightRequest, ModelPrefs
from app.services.cache import CacheService, cache_key
from app.services.jobs import JobStore

router = APIRouter(tags=["insights"])

_ENVELOPE_RESPONSES: dict[int | str, dict[str, object]] = {
    200: {
        "description": "Grounded response envelope",
        "content": {"application/json": {"example": ENVELOPE_EXAMPLE}},
    },
    202: {"description": "Accepted; multi_step request runs async — poll the job"},
    **AGENT_ERRORS,
}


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


def _cache_key(body: InsightRequest) -> str:
    return cache_key(
        "insights",
        {
            "query": body.query.strip().lower(),
            "profile": body.profile,
            "recency_days": body.recency_days,
        },
    )


async def _run_and_cache(
    *,
    graph: object,
    ctx: AgentContext,
    request_id: str,
    body: InsightRequest,
    path: str,
    seed_usage: list[ModelUsage],
    seed_warnings: list[str],
    cache: CacheService,
    key: str,
    settings: Settings,
) -> Envelope:
    envelope = await run_agent(
        graph,  # type: ignore[arg-type]
        ctx,
        request_id=request_id,
        query=body.query,
        profile=body.profile,
        model_prefs=body.model_prefs,
        recency_days=body.recency_days,
        max_sources=body.max_sources,
        path=path,
        seed_usage=seed_usage,
        seed_warnings=seed_warnings,
    )
    score = envelope.quality.grounding_score or 0.0
    metrics.observe_grounding("insights", score)
    # Only cache results that cleared the grounding bar.
    if score >= settings.agent_grounding_threshold:
        await cache.set(key, envelope.model_dump())
    return envelope


@router.post(
    "/insights",
    summary="Grounded insights for a query",
    description=(
        "Runs the agent (objective=insight). `simple` queries return the envelope "
        "synchronously; `multi_step` queries return 202 + a job_id and complete in "
        "the background. Every block is verified against gathered sources before it "
        "is returned; citations only reference gathered URLs."
    ),
    responses=_ENVELOPE_RESPONSES,
)
async def insights_endpoint(
    body: InsightRequest,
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
    prefs: ModelPrefs = body.model_prefs

    key = _cache_key(body)
    cached = await cache.get(key)
    if cached is not None:
        metrics.record_cache("insights", hit=True)
        return Envelope.model_validate(cached)
    metrics.record_cache("insights", hit=False)

    ctx = _build_context(
        router=router_dep, tavily=tavily, consumer=consumer, settings=settings
    )

    # Classify once here so we can choose sync vs async (and avoid a 2nd call).
    path, classify_usage, classify_warnings = await classify_path(
        ctx, query=body.query, prefs=prefs
    )

    graph = request.app.state.agent_graph

    if path == "multi_step":
        jobs: JobStore = request.app.state.jobs
        job_id = await jobs.create("insights")
        background.add_task(
            _run_insights_job,
            jobs=jobs,
            job_id=job_id,
            graph=graph,
            ctx=ctx,
            request_id=request_id,
            body=body,
            path=path,
            seed_usage=[classify_usage],
            seed_warnings=classify_warnings,
            cache=cache,
            key=key,
            settings=settings,
        )
        response.status_code = status.HTTP_202_ACCEPTED
        return {"job_id": job_id, "status": "pending"}

    return await _run_and_cache(
        graph=graph,
        ctx=ctx,
        request_id=request_id,
        body=body,
        path=path,
        seed_usage=[classify_usage],
        seed_warnings=classify_warnings,
        cache=cache,
        key=key,
        settings=settings,
    )


async def _run_insights_job(
    *,
    jobs: JobStore,
    job_id: str,
    graph: object,
    ctx: AgentContext,
    request_id: str,
    body: InsightRequest,
    path: str,
    seed_usage: list[ModelUsage],
    seed_warnings: list[str],
    cache: CacheService,
    key: str,
    settings: Settings,
) -> None:
    await jobs.mark_running(job_id)
    try:
        envelope = await _run_and_cache(
            graph=graph,
            ctx=ctx,
            request_id=request_id,
            body=body,
            path=path,
            seed_usage=seed_usage,
            seed_warnings=seed_warnings,
            cache=cache,
            key=key,
            settings=settings,
        )
        await jobs.mark_succeeded(job_id, envelope.model_dump())
    except Exception as exc:
        await jobs.mark_failed(job_id, str(exc))
