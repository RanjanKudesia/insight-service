"""Circuit breaker unit tests + router-skips-open-provider integration."""

from __future__ import annotations

from app.agent.runtime import AgentContext, call_structured
from app.core.circuit_breaker import (
    CLOSED,
    HALF_OPEN,
    OPEN,
    ConsecutiveCircuitBreaker,
    RollingCircuitBreaker,
)
from app.core.config import CONSUMERS, Settings
from app.core.models.breaker_adapter import BreakerAdapter
from app.core.models.router import ModelRouter
from app.schemas.requests import ModelPrefs
from tests.conftest import FixtureAdapter, StubTavily, _no_media

PPTX = CONSUMERS["dev-key-internal-pptx"]


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_rolling_breaker_opens_after_threshold() -> None:
    clock = _Clock()
    b = RollingCircuitBreaker(
        failure_threshold=3, window_seconds=60, open_seconds=30, time_fn=clock
    )
    assert b.state == CLOSED
    for _ in range(3):
        b.record_failure()
    assert b.state == OPEN
    assert b.allow() is False


def test_rolling_breaker_half_open_recovery() -> None:
    clock = _Clock()
    b = RollingCircuitBreaker(
        failure_threshold=2, window_seconds=60, open_seconds=30, time_fn=clock
    )
    b.record_failure()
    b.record_failure()
    assert b.state == OPEN
    clock.advance(31)  # past open window
    assert b.state == HALF_OPEN
    assert b.allow() is True  # single probe permitted
    assert b.allow() is False  # second probe blocked while one in flight
    b.record_success()  # probe succeeds -> closed
    assert b.state == CLOSED


def test_rolling_breaker_half_open_failure_reopens() -> None:
    clock = _Clock()
    b = RollingCircuitBreaker(
        failure_threshold=1, window_seconds=60, open_seconds=30, time_fn=clock
    )
    b.record_failure()
    clock.advance(31)
    assert b.state == HALF_OPEN
    b.allow()
    b.record_failure()  # probe fails -> reopen
    assert b.state == OPEN


def test_rolling_breaker_window_expiry() -> None:
    clock = _Clock()
    b = RollingCircuitBreaker(
        failure_threshold=3, window_seconds=10, open_seconds=30, time_fn=clock
    )
    b.record_failure()
    clock.advance(20)  # first failure ages out of the window
    b.record_failure()
    b.record_failure()
    assert b.state == CLOSED  # only 2 within the window


def test_consecutive_breaker_resets_on_success() -> None:
    clock = _Clock()
    b = ConsecutiveCircuitBreaker(threshold=3, open_seconds=30, time_fn=clock)
    b.record_failure()
    b.record_failure()
    b.record_success()  # resets the streak
    b.record_failure()
    b.record_failure()
    assert b.state == CLOSED
    b.record_failure()
    assert b.state == OPEN


async def test_router_skips_open_provider_with_warning() -> None:
    """Open the anthropic breaker; call_structured must fall back to openai and
    append a circuit-open + fallback warning (reusing the existing fallback path)."""
    settings = Settings(allow_missing_provider_keys=True)
    anth_breaker = RollingCircuitBreaker(
        failure_threshold=1, window_seconds=60, open_seconds=30
    )
    anth_breaker.record_failure()  # threshold 1 -> open
    open_anth = BreakerAdapter(FixtureAdapter("anthropic"), anth_breaker)
    ok_openai = BreakerAdapter(
        FixtureAdapter("openai"),
        RollingCircuitBreaker(failure_threshold=5, window_seconds=60, open_seconds=30),
    )
    router = ModelRouter(settings, {"anthropic": open_anth, "openai": ok_openai})
    ctx = AgentContext(
        router=router,
        tavily=StubTavily(),
        consumer=PPTX,
        media_fetcher=_no_media,
        grounding_threshold=0.6,
        max_gather_loops=2,
        max_tavily_calls=8,
        node_timeout_seconds=30.0,
        max_sub_queries=5,
    )

    outcome = await call_structured(
        ctx,
        task="planning",
        tier="balanced",
        prefs=ModelPrefs(provider="auto"),
        system="sys",
        prompt="prompt",
        schema={"type": "object", "properties": {"sub_queries": {"type": "array"}}},
    )
    assert outcome.usage.provider == "openai"  # skipped the open anthropic
    assert any("circuit_open" in w for w in outcome.warnings)
    assert any("Fell back to provider 'openai'" in w for w in outcome.warnings)
