"""Shared fixtures. No live API calls — Redis, Tavily, and LLMs are all faked."""

from __future__ import annotations

import re
from typing import Any

import fakeredis.aioredis
import pytest
from httpx import ASGITransport, AsyncClient

from app.agent.graph import build_graph
from app.agent.runtime import AgentContext, MediaFetcher
from app.core.circuit_breaker import BreakerRegistry
from app.core.config import CONSUMERS, Provider, Settings
from app.core.models.base import CompletionResult, ModelAdapter, ProviderError
from app.core.models.router import ModelRouter
from app.main import create_app
from app.schemas.envelope import MediaRef
from app.services.cache import CacheService
from app.services.feedback import FeedbackStore
from app.services.jobs import JobStore

PPTX_KEY = "dev-key-internal-pptx"
AUDIT_KEY = "dev-key-internal-audit"


class StubAdapter(ModelAdapter):
    """Deterministic adapter; can be told to fail to exercise fallback."""

    def __init__(self, provider: Provider, *, fail: bool = False) -> None:
        self.provider = provider
        self.fail = fail
        self.calls: list[str] = []

    async def complete(
        self, *, model: str, system: str, prompt: str, max_tokens: int = 1024
    ) -> CompletionResult:
        self.calls.append(model)
        if self.fail:
            raise ProviderError(self.provider, "stub failure")
        return CompletionResult(text="ok", input_tokens=11, output_tokens=7)

    async def complete_structured(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        max_tokens: int = 1024,
    ) -> tuple[dict[str, Any], CompletionResult]:
        self.calls.append(model)
        if self.fail:
            raise ProviderError(self.provider, "stub failure")
        parsed = {
            "title": f"Title from {self.provider}",
            "overview": "An overview.",
            "key_points": ["point one", "point two", "point three"],
        }
        return parsed, CompletionResult(text="{}", input_tokens=12, output_tokens=8)


class FixtureAdapter(ModelAdapter):
    """Agent-aware deterministic adapter. complete_structured returns canned data
    keyed on which schema is requested (routing/planning/synthesis/grounding) and
    still serves the Phase 1 summarize schema. Behavior is fully fixture-driven."""

    def __init__(
        self,
        provider: Provider,
        *,
        force_path: str | None = None,
        support: str = "yes",
        confidence: float = 0.9,
        n_blocks: int = 2,
        sub_queries: list[str] | None = None,
        fail: bool = False,
        sections_out: list[str] | None = None,
        criteria_out: list[str] | None = None,
        bullets_per_section: int = 2,
        ratings: dict[str, str] | None = None,
        finding_user_input: bool = True,
    ) -> None:
        self.provider = provider
        self.force_path = force_path
        self.support = support
        self.confidence = confidence
        self.n_blocks = n_blocks
        self.sub_queries = sub_queries
        self.fail = fail
        # Phase 3 content/analyze fixture knobs.
        self.sections_out = sections_out
        self.criteria_out = criteria_out
        self.bullets_per_section = bullets_per_section
        self.ratings = ratings or {}
        self.finding_user_input = finding_user_input
        self.calls: list[str] = []

    async def complete(
        self, *, model: str, system: str, prompt: str, max_tokens: int = 1024
    ) -> CompletionResult:
        self.calls.append(model)
        if self.fail:
            raise ProviderError(self.provider, "stub failure")
        return CompletionResult(text="ok", input_tokens=11, output_tokens=7)

    async def complete_structured(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        max_tokens: int = 1024,
    ) -> tuple[dict[str, Any], CompletionResult]:
        self.calls.append(model)
        if self.fail:
            raise ProviderError(self.provider, "stub failure")
        props = schema.get("properties", {})
        result = CompletionResult(text="{}", input_tokens=12, output_tokens=8)

        if "path" in props:
            path = self.force_path or ("multi_step" if "compare" in prompt.lower() else "simple")
            return {"path": path}, result
        if "sections" in props:  # content planner
            return {"sections": self.sections_out or ["Section A", "Section B"]}, result
        if "criteria" in props and "research_queries" in props:  # analyze planner
            crits = self.criteria_out or ["c1", "c2", "c3"]
            return {"criteria": crits, "research_queries": [f"ref {c}" for c in crits]}, result
        if "sub_queries" in props:  # insight planner
            return {"sub_queries": self.sub_queries or ["sub query a", "sub query b"]}, result
        if "blocks" in props:
            built = self._blocks_for(props, prompt)
            return {"blocks": built, "confidence": self.confidence}, result
        if "claims" in props:
            claim = {"text": "c", "support": self.support, "source_indices": [0]}
            return {"claims": [claim]}, result
        if "key_points" in props:
            return (
                {
                    "title": f"Title from {self.provider}",
                    "overview": "An overview.",
                    "key_points": ["point one", "point two", "point three"],
                },
                result,
            )
        return {}, result

    def _blocks_for(self, props: dict[str, Any], prompt: str) -> list[dict[str, Any]]:
        item_props = props["blocks"]["items"]["properties"]
        if "section_index" in item_props:  # content synthesis
            return self._content_blocks(prompt)
        if "criterion" in item_props:  # analyze synthesis
            return self._analyze_blocks(prompt)
        blocks: list[dict[str, Any]] = [
            {"type": "heading", "text": "Heading", "source_indices": [0]}
        ]
        for i in range(max(0, self.n_blocks - 1)):
            blocks.append({"type": "text", "text": f"Body {i}", "source_indices": [0]})
        return blocks

    @staticmethod
    def _sections_from_prompt(prompt: str) -> list[str]:
        # Lines look like "0. Section title" between the listing and "Sources:".
        sections = []
        for line in prompt.splitlines():
            m = re.match(r"^\d+\.\s+(.+)$", line.strip())
            if m:
                sections.append(m.group(1).strip())
        return sections

    def _content_blocks(self, prompt: str) -> list[dict[str, Any]]:
        sections = self.sections_out or self._sections_from_prompt(prompt) or ["Section A"]
        blocks: list[dict[str, Any]] = []
        for si, title in enumerate(sections):
            meta = {"section_index": si, "section_title": title}
            blocks.append({"type": "heading", "text": title, "source_indices": [0], **meta})
            for b in range(self.bullets_per_section):
                blocks.append(
                    {"type": "text", "text": f"Bullet {b} for {title}",
                     "source_indices": [0], **meta}
                )
        return blocks

    @staticmethod
    def _criteria_from_prompt(prompt: str) -> list[str]:
        for line in prompt.splitlines():
            if line.startswith("Criteria:"):
                return [c.strip() for c in line[len("Criteria:") :].split(",") if c.strip()]
        return []

    def _analyze_blocks(self, prompt: str) -> list[dict[str, Any]]:
        criteria = self.criteria_out or self._criteria_from_prompt(prompt) or ["c1"]
        blocks: list[dict[str, Any]] = []
        for name in criteria:
            blocks.append(
                {"type": "heading", "text": name, "source_indices": [0],
                 "criterion": name, "kind": "heading"}
            )
            finding = {"type": "text", "text": f"Finding for {name}", "source_indices": [0],
                       "criterion": name, "kind": "finding"}
            if self.finding_user_input:
                finding["basis"] = "user_input"
            blocks.append(finding)
            rating = self.ratings.get(name, "adequate")
            blocks.append(
                {"type": "stat", "text": f"rating {rating}", "source_indices": [0],
                 "criterion": name, "kind": "rating", "rating": rating, "basis": "comparison"}
            )
            if rating != "strong":
                blocks.append(
                    {"type": "text", "text": f"Recommendation for {name}", "source_indices": [0],
                     "criterion": name, "kind": "recommendation"}
                )
        return blocks


class StubTavily:
    """Returns one result per requested URL, plus deterministic search results."""

    def __init__(self, *, fail_urls: set[str] | None = None, n_images: int = 1) -> None:
        self.fail_urls = fail_urls or set()
        self.n_images = n_images
        self.search_calls: list[str] = []

    async def extract(self, urls: list[str]) -> dict[str, Any]:
        results = [
            {
                "url": u,
                "title": f"Title for {u}",
                "raw_content": f"First paragraph for {u}.\n\nSecond paragraph for {u}.",
            }
            for u in urls
            if u not in self.fail_urls
        ]
        failed = [{"url": u} for u in urls if u in self.fail_urls]
        return {"results": results, "failed_results": failed}

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        include_images: bool = False,
        days: int | None = None,
    ) -> dict[str, Any]:
        self.search_calls.append(query)
        results = [
            {
                "url": f"https://src{i}.example.com",
                "title": f"Source {i} for {query}",
                "content": f"Detailed content about {query} from source {i}. " * 5,
                "published_date": "2026-06-01T00:00:00",
            }
            for i in range(min(max_results, 2))
        ]
        # Distinct image URLs per query so per-section caps are observable.
        slug = query.replace(" ", "-")[:20]
        images = (
            [f"https://img.example.com/{slug}/{i}.png" for i in range(self.n_images)]
            if include_images
            else []
        )
        return {"results": results, "images": images, "response_time": 0.1}


@pytest.fixture
def settings() -> Settings:
    return Settings(allow_missing_provider_keys=True)


@pytest.fixture
def adapters() -> dict[Provider, FixtureAdapter]:
    return {"anthropic": FixtureAdapter("anthropic"), "openai": FixtureAdapter("openai")}


@pytest.fixture
def redis() -> fakeredis.aioredis.FakeRedis:
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


def build_test_app(
    settings: Settings,
    adapters: dict[Provider, ModelAdapter],
    redis: fakeredis.aioredis.FakeRedis,
    *,
    tavily: object | None = None,
):
    """Wire an app's state to fakes. ASGITransport skips lifespan, so callers set
    app.state directly here (shared by the `app` fixture and ad-hoc test apps)."""
    application = create_app(settings)
    application.state.redis = redis
    application.state.cache = CacheService(redis, settings.cache_ttl_seconds)
    application.state.jobs = JobStore(redis, settings.job_ttl_seconds)
    application.state.feedback = FeedbackStore(redis, settings.feedback_ttl_seconds)
    application.state.tavily = tavily or StubTavily()
    application.state.router = ModelRouter(settings, adapters)
    application.state.agent_graph = build_graph()
    application.state.breakers = BreakerRegistry()
    return application


@pytest.fixture
def app(
    settings: Settings,
    adapters: dict[Provider, FixtureAdapter],
    redis: fakeredis.aioredis.FakeRedis,
):
    return build_test_app(settings, adapters, redis)  # type: ignore[arg-type]


@pytest.fixture
async def client(app) -> AsyncClient:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# --- helpers for agent graph unit tests --------------------------------------


async def _no_media(url: str, source: str) -> None:
    """Media fetcher stub: skip HEAD validation (offline tests)."""
    return None


def make_media_fetcher(*, fail: bool = False) -> MediaFetcher:
    """A media fetcher that returns a MediaRef per URL (or always None if fail)."""

    async def _fetch(url: str, source: str) -> MediaRef | None:
        if fail:
            return None
        return MediaRef(url=url, type="image/png", dims=None, license_hint=None, source=source)

    return _fetch


def make_ctx(
    adapters: dict[Provider, FixtureAdapter],
    *,
    tavily: StubTavily | None = None,
    consumer_key: str = PPTX_KEY,
    max_tavily_calls: int = 8,
    max_gather_loops: int = 2,
    grounding_threshold: float = 0.6,
    node_timeout_seconds: float = 30.0,
    max_sub_queries: int = 5,
    media_fetcher: MediaFetcher | None = None,
) -> AgentContext:
    """Build an AgentContext wired to fixture adapters + stub tavily for graph tests."""
    settings = Settings(allow_missing_provider_keys=True)
    router = ModelRouter(settings, adapters)  # type: ignore[arg-type]
    return AgentContext(
        router=router,
        tavily=tavily or StubTavily(),
        consumer=CONSUMERS[consumer_key],
        media_fetcher=media_fetcher or _no_media,
        grounding_threshold=grounding_threshold,
        max_gather_loops=max_gather_loops,
        max_tavily_calls=max_tavily_calls,
        node_timeout_seconds=node_timeout_seconds,
        max_sub_queries=max_sub_queries,
    )
