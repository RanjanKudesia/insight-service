"""Eval harness: run golden cases against the app in-process and score them.

Modes (env `INSIGHT_EVAL_MODE`):
  - "stub" (default): wires the existing test fixture adapters + stub Tavily +
    fakeredis so it passes in CI with no live keys.
  - "live": builds the real app (`create_app`) and hits real providers/Tavily.

Each case asserts: grounding score >= min, citation count within range, and any
`must_contain` topics appear across block text/section titles/criteria (and any
`warnings_contain` strings appear in the envelope warnings). Prints a scorecard
and exits non-zero on any regression.

Run: `python -m evals.run_evals` (or `make eval`).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from httpx import ASGITransport, AsyncClient

GOLDEN = Path(__file__).with_name("golden.jsonl")
API_KEY = "dev-key-internal-pptx"


def _load_cases() -> list[dict[str, Any]]:
    cases = []
    for line in GOLDEN.read_text().splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def _build_stub_app() -> Any:
    """Build an app wired to the existing fixture stubs (no live calls)."""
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

    settings = Settings(allow_missing_provider_keys=True)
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


def _build_live_app() -> Any:
    from app.main import create_app

    return create_app()


async def _fetch_envelope(client: AsyncClient, case: dict[str, Any]) -> dict[str, Any]:
    resp = await client.post(case["endpoint"], headers={"X-API-Key": API_KEY}, json=case["body"])
    if resp.status_code == 202:
        job_id = resp.json()["job_id"]
        # Background task completes within the ASGI request in stub mode; poll.
        for _ in range(50):
            result = await client.get(
                f"/v1/jobs/{job_id}/result", headers={"X-API-Key": API_KEY}
            )
            if result.status_code == 200:
                return result.json()
            await asyncio.sleep(0.02)
        raise RuntimeError(f"job {job_id} did not complete")
    resp.raise_for_status()
    return resp.json()


def _check(case: dict[str, Any], env: dict[str, Any]) -> list[str]:
    expect = case.get("expect", {})
    failures: list[str] = []

    score = (env.get("quality") or {}).get("grounding_score") or 0.0
    min_grounding = expect.get("min_grounding")
    if min_grounding is not None and score < min_grounding:
        failures.append(f"grounding {score:.2f} < {min_grounding}")

    n_cit = len(env.get("citations") or [])
    rng = expect.get("citation_count")
    if rng and not (rng[0] <= n_cit <= rng[1]):
        failures.append(f"citations {n_cit} not in {rng}")

    haystack = " ".join(
        [str(b.get("text") or "") for b in env.get("blocks", [])]
        + [str((b.get("data") or {}).get("section_title") or "") for b in env.get("blocks", [])]
        + [str((b.get("data") or {}).get("criterion") or "") for b in env.get("blocks", [])]
    ).lower()
    for topic in expect.get("must_contain", []):
        if topic.lower() not in haystack:
            failures.append(f"missing topic '{topic}'")

    warnings = " ".join(env.get("warnings", [])).lower()
    for needle in expect.get("warnings_contain", []):
        if needle.lower() not in warnings:
            failures.append(f"missing warning '{needle}'")
    return failures


async def _run() -> int:
    mode = os.environ.get("INSIGHT_EVAL_MODE", "stub")
    app = _build_stub_app() if mode == "stub" else _build_live_app()
    cases = _load_cases()

    rows: list[tuple[str, str, float, int, str]] = []
    failed = 0
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://eval") as client:
        for case in cases:
            try:
                env = await _fetch_envelope(client, case)
                problems = _check(case, env)
            except Exception as exc:
                problems = [f"error: {exc}"]
                env = {}
            score = (env.get("quality") or {}).get("grounding_score") or 0.0
            n_cit = len(env.get("citations") or [])
            status = "PASS" if not problems else "FAIL"
            if problems:
                failed += 1
            rows.append((case["id"], status, score, n_cit, "; ".join(problems)))

    _print_scorecard(rows, mode)
    return failed


def _print_scorecard(rows: list[tuple[str, str, float, int, str]], mode: str) -> None:
    print(f"\nEval scorecard (mode={mode})")
    print("-" * 78)
    print(f"{'case':30} {'status':6} {'ground':>7} {'cites':>6}  notes")
    print("-" * 78)
    for case_id, status, score, n_cit, notes in rows:
        print(f"{case_id:30} {status:6} {score:7.2f} {n_cit:6}  {notes}")
    passed = sum(1 for r in rows if r[1] == "PASS")
    print("-" * 78)
    print(f"{passed}/{len(rows)} passed")


def main() -> None:
    failed = asyncio.run(_run())
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
