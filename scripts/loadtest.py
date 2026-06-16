"""Lightweight async load test (no locust).

Fires N concurrent workers x M requests each against /v1/extract and
/v1/summarize, then reports p50/p95/p99 latency and the error rate.

Stub mode (default) runs fully in-process via ASGI transport against a
fixture-wired app — no server or live keys needed, so it works in CI. Live mode
hits a running server at --base-url.

    python -m scripts.loadtest --concurrency 10 --requests 20
    python -m scripts.loadtest --mode live --base-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import asyncio
import time
from typing import Any

from httpx import ASGITransport, AsyncClient

API_KEY = "dev-key-internal-pptx"

_REQUESTS: list[tuple[str, dict[str, Any]]] = [
    ("/v1/extract", {"urls": ["https://example.com/a", "https://example.com/b"], "profile": "raw"}),
    ("/v1/summarize", {"text": "A reasonably long passage to summarize." * 5, "max_points": 3}),
]


def _build_stub_app() -> Any:
    import fakeredis.aioredis

    from app.agent.graph import build_graph
    from app.core.circuit_breaker import BreakerRegistry
    from app.core.config import Settings
    from app.core.models.router import ModelRouter
    from app.main import create_app
    from app.services.cache import CacheService
    from app.services.feedback import FeedbackStore
    from app.services.jobs import JobStore
    from tests.conftest import FixtureAdapter, StubTavily

    settings = Settings(allow_missing_provider_keys=True, rate_limit_per_min_override=0)
    app = create_app(settings)
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    adapters = {"anthropic": FixtureAdapter("anthropic"), "openai": FixtureAdapter("openai")}
    app.state.redis = redis
    app.state.cache = CacheService(redis, settings.cache_ttl_seconds)
    app.state.jobs = JobStore(redis, settings.job_ttl_seconds)
    app.state.feedback = FeedbackStore(redis, settings.feedback_ttl_seconds)
    app.state.tavily = StubTavily()
    app.state.router = ModelRouter(settings, adapters)  # type: ignore[arg-type]
    app.state.agent_graph = build_graph()
    app.state.breakers = BreakerRegistry()
    return app


async def _worker(
    client: AsyncClient, count: int, latencies: list[float], errors: list[int]
) -> None:
    for i in range(count):
        path, body = _REQUESTS[i % len(_REQUESTS)]
        start = time.perf_counter()
        try:
            resp = await client.post(path, headers={"X-API-Key": API_KEY}, json=body)
            ok = resp.status_code < 400
        except Exception:
            ok = False
        latencies.append((time.perf_counter() - start) * 1000)
        errors.append(0 if ok else 1)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, round((pct / 100) * (len(ordered) - 1)))
    return ordered[idx]


async def _run(args: argparse.Namespace) -> None:
    latencies: list[float] = []
    errors: list[int] = []

    if args.mode == "stub":
        transport = ASGITransport(app=_build_stub_app())
        client_kwargs: dict[str, Any] = {"transport": transport, "base_url": "http://load"}
    else:
        client_kwargs = {"base_url": args.base_url}

    async with AsyncClient(**client_kwargs) as client:
        start = time.perf_counter()
        await asyncio.gather(
            *(_worker(client, args.requests, latencies, errors) for _ in range(args.concurrency))
        )
        elapsed = time.perf_counter() - start

    total = len(latencies)
    err = sum(errors)
    print(f"\nLoad test ({args.mode}): {args.concurrency} workers x {args.requests} requests")
    print("-" * 56)
    print(f"total requests : {total}")
    print(f"wall time      : {elapsed:.2f}s  ({total / elapsed:.0f} req/s)")
    print(f"error rate     : {100 * err / total:.1f}%  ({err}/{total})")
    print(f"latency p50    : {_percentile(latencies, 50):.1f} ms")
    print(f"latency p95    : {_percentile(latencies, 95):.1f} ms")
    print(f"latency p99    : {_percentile(latencies, 99):.1f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Async load test for insight-service")
    parser.add_argument("--mode", choices=["stub", "live"], default="stub")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--requests", type=int, default=20)
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
