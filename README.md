# insight-service

A Python FastAPI microservice that returns **structured, grounded content from the web** with
citations and quality metadata. **Phase 1 (M1)** is the foundation (API surface, model routing,
caching, async jobs, observability); **Phase 2 (M2)** adds a **LangGraph agent** behind
`POST /v1/insights` — see [How the agent works](#how-the-agent-works); **Phase 3 (M3)** adds the
consumer-facing `/v1/content` and `/v1/analyze`; **Phase 4 (M4)** hardens it for production —
circuit breakers, retries, timeout budget, OTel tracing, Prometheus metrics, rate limiting,
feedback, and an eval harness — see [Operations](#operations).

## Features

Phase 1 (M1):

- `POST /v1/extract` — Tavily-backed extraction of URLs into typed content blocks + citations.
- `POST /v1/summarize` — LLM summarization (text or URLs) via a provider-agnostic `ModelRouter`.
- `GET /v1/jobs/{id}` and `/v1/jobs/{id}/result` — Redis-backed async job store; large inputs are
  processed in the background and return `202 Accepted` with a `job_id`.
- `GET /v1/meta` — providers, tiers, resolved model matrix, limits, version, **agent info**.
- `GET /healthz`, `GET /readyz` (the latter pings Redis).
- Canonical response **envelope** on every content endpoint.
- Per-consumer API-key auth, `request_id` middleware, structlog JSON logs, real token-usage tracking.

Phase 2 (M2):

- `POST /v1/insights` — a LangGraph agent that searches, drafts, and **grounds** every block against
  retrieved sources before returning it. Citations can only reference gathered source URLs.

Phase 3 (M3) — two consumer-facing endpoints reusing the **same** agent graph (objective-driven):

- `POST /v1/content` — content gathering for document generation (e.g. pptx): per-section
  slide-ready blocks + validated media, tagged so consumers can map blocks → slides.
- `POST /v1/analyze` — comparative analysis of a subject against researched benchmarks/standards:
  per-criterion findings + `strong`/`adequate`/`gap` ratings, with the standards side grounded.

Phase 4 (M4) — hardening + operability (no new product endpoints, no graph changes):

- **Resilience**: per-provider circuit breakers (rolling window) + a lighter Tavily breaker,
  SDK-level retries with backoff, a global request timeout budget (504 + request_id), and
  graceful shutdown that marks in-flight jobs `interrupted`.
- **Observability**: OpenTelemetry tracing (OTLP via env, no-op when unset, vendor-neutral),
  `X-Trace-Id` response header, and a Prometheus `/metrics` endpoint.
- `POST /v1/feedback` — record verdicts on prior responses (30-day Redis retention).
- **Rate limiting**: Redis fixed-window per consumer (429 + `Retry-After`).
- **Eval harness** (`evals/`) + **load test** (`scripts/loadtest.py`) — both run offline in CI.
- `MediaRef.section_index` (additive) — direct media → slide mapping for pptx consumers.

## Requirements

- Python 3.12
- Redis
- API keys: Anthropic, OpenAI, Tavily

## Setup

```bash
# 1. Install (uv recommended)
uv venv --python 3.12
uv pip install -e ".[dev]"

# 2. Configure
cp .env.example .env   # then fill in the keys

# 3. Run Redis + app
docker compose up        # app on :8000, redis on :6379
# ...or run the app directly against a local redis:
uvicorn app.main:app --reload
```

For production/Railway deployment, see [Deployment](#deployment).

### Environment variables

| Variable | Required | Description |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | yes | Anthropic API key |
| `OPENAI_API_KEY` | yes | OpenAI API key |
| `TAVILY_API_KEY` | yes | Tavily API key |
| `REDIS_URL` | no (default `redis://localhost:6379/0`) | Redis connection URL |
| `ALLOW_MISSING_PROVIDER_KEYS` | no (default `false`) | Allow boot without provider keys (dev/test) |
| `CACHE_TTL_SECONDS` | no (default `3600`) | Cache TTL |
| `JOB_TTL_SECONDS` | no (default `86400`) | Job record TTL |
| `LOG_LEVEL` | no (default `INFO`) | Log level |
| `REQUEST_TIMEOUT_SECONDS` | no (default `120`) | Global sync request budget; breach → 504 |
| `BREAKER_FAILURE_THRESHOLD` / `BREAKER_WINDOW_SECONDS` / `BREAKER_OPEN_SECONDS` | no (`5`/`60`/`30`) | Provider circuit breaker: N failures per window → open for N seconds |
| `TAVILY_BREAKER_THRESHOLD` / `TAVILY_BREAKER_OPEN_SECONDS` | no (`5`/`30`) | Tavily breaker (consecutive failures) |
| `PROVIDER_MAX_RETRIES` | no (default `2`) | SDK retry count for transient 429/5xx |
| `RATE_LIMIT_PER_MIN_OVERRIDE` | no (default `0` = off) | Force a global per-consumer rate limit |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | no (default unset) | OTLP traces endpoint; tracing is a no-op when unset |
| `OTEL_SERVICE_NAME` | no (default `insight-service`) | Trace resource service name |
| `FEEDBACK_TTL_SECONDS` | no (default `2592000`) | Feedback retention (30 days) |

Startup **fails fast** with a clear error if a required key is missing (unless
`ALLOW_MISSING_PROVIDER_KEYS=true`), and logs a **redacted config summary**
(providers enabled, model matrix, caps, breaker thresholds — never keys).

## Authentication

Send `X-API-Key`. Two static consumers ship in config:

| API key | Consumer | Allowed providers | Allowed tiers |
| --- | --- | --- | --- |
| `dev-key-internal-pptx` | `internal-pptx` | anthropic, openai | fast, balanced, best |
| `dev-key-internal-audit` | `internal-audit` | anthropic | balanced, best |

Missing/unknown key → `401`. A request for a provider/tier outside the consumer's allowlist → `403`.

## Model preferences

Every request accepts `model_prefs`:

```json
{ "provider": "auto", "tier": "balanced", "overrides": { "summarize": "claude-opus-4-8" } }
```

`provider` ∈ `anthropic | openai | auto` (default `auto`); `tier` ∈ `fast | balanced | best`
(default `balanced`). Resolution order: `overrides[task]` (validated against the allowlist, else
`422`) → `provider`+`tier` matrix → `auto` default. On a provider error the router falls back to the
other provider at the same tier and appends a warning to the envelope.

Tier matrix (in [app/core/config.py](app/core/config.py), so model strings are trivially updatable):

| Tier | Anthropic | OpenAI |
| --- | --- | --- |
| fast | claude-haiku-4-5 | gpt-4o-mini |
| balanced | claude-sonnet-4-6 | gpt-4o |
| best | claude-opus-4-8 | o1 |

## curl examples

```bash
KEY=dev-key-internal-pptx
BASE=http://localhost:8000

# Health
curl $BASE/healthz
curl $BASE/readyz

# Meta
curl -H "X-API-Key: $KEY" $BASE/v1/meta

# Extract
curl -X POST $BASE/v1/extract \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"urls": ["https://example.com"], "profile": "raw"}'

# Summarize raw text
curl -X POST $BASE/v1/summarize \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"text": "Long article text here...", "max_points": 5, "profile": "summary",
       "model_prefs": {"provider": "auto", "tier": "balanced"}}'

# Summarize URLs (extracts first)
curl -X POST $BASE/v1/summarize \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"urls": ["https://example.com"], "profile": "summary"}'

# Insights (agent) — a "simple" query runs synchronously and returns an envelope
curl -X POST $BASE/v1/insights \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"query": "What is the capital of France?", "profile": "summary"}'

# Insights — a "multi_step" query returns 202 + job_id; poll the job for the result
curl -X POST $BASE/v1/insights \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"query": "Compare Postgres and MySQL for analytics workloads",
       "profile": "audit", "recency_days": 365, "max_sources": 8,
       "model_prefs": {"provider": "auto", "tier": "balanced"}}'

# Content (pptx gathering) — sync when <=4 sections, else 202 + job
curl -X POST $BASE/v1/content \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"topic": "State of solid-state batteries", "profile": "pptx",
       "sections": ["Market", "Technology"], "tone": "formal",
       "include_media": true, "max_sources": 6}'

# Content — no sections: the planner builds a 4-8 section outline (runs async)
curl -X POST $BASE/v1/content \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"topic": "Generative AI in healthcare"}'

# Analyze (audit comparison) — sync when <=3 criteria, else 202 + job
curl -X POST $BASE/v1/analyze \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"subject": "Our serverless order pipeline (API Gateway + Lambda + DynamoDB)",
       "reference": "AWS Well-Architected Framework",
       "criteria": ["security", "cost efficiency"], "max_sources": 6}'

# Async job (returned when input is large or multi_step): poll status + result
curl -H "X-API-Key: $KEY" $BASE/v1/jobs/<job_id>
curl -H "X-API-Key: $KEY" $BASE/v1/jobs/<job_id>/result

# Feedback on a prior response (202)
curl -X POST $BASE/v1/feedback \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"request_id": "<request_id from a response>", "verdict": "bad_citation",
       "note": "citation 2 does not support the second bullet"}'

# Prometheus metrics (no auth)
curl $BASE/metrics
```

### `POST /v1/insights` body

| Field | Required | Notes |
| --- | --- | --- |
| `query` | yes | 3–2000 chars |
| `profile` | no (default `summary`) | `raw` \| `pptx` \| `audit` \| `summary` (`audit` grounds at the balanced tier) |
| `model_prefs` | no | same shape as other endpoints; per-task `overrides` honored |
| `recency_days` | no | filters Tavily results by published date; `quality.recency` reflects source ages |
| `max_sources` | no (default 5, max 10) | sources per search |

`simple` queries run synchronously and return the envelope; `multi_step` queries return
`202 Accepted` with a `job_id` and complete in the background (poll `/v1/jobs/{id}/result`).

### `POST /v1/content` body (content gathering for documents, e.g. pptx)

| Field | Required | Notes |
| --- | --- | --- |
| `topic` | yes | 3–2000 chars |
| `profile` | no (default `pptx`) | profile drives synthesis shape |
| `sections` | no (max 10) | explicit outline; **bypasses the planner**. Omit to have the planner build a 4-8 section outline |
| `tone` | no (default `neutral`) | `formal` \| `neutral` \| `casual` — presentation voice |
| `include_media` | no (default `true`) | gather + HEAD-validate image candidates (≤ 3 per section) |
| `max_sources` | no (default 6, max 10) | sources per section search |
| `recency_days` | no | filter sources by published date |

Sync when ≤ 4 sections are provided; otherwise (more sections, or planner-built outline)
returns `202 Accepted` + `job_id`.

### `POST /v1/analyze` body (comparative analysis vs benchmarks)

| Field | Required | Notes |
| --- | --- | --- |
| `subject` | yes | 3–5000 chars — the thing being assessed (user input, **not researched**) |
| `reference` | yes | 3–500 chars — the standard/benchmark to research and compare against |
| `criteria` | no (max 8) | comparison criteria; if omitted the planner derives 3-6 from subject+reference |
| `max_sources` | no (default 6, max 10) | sources per criterion search |
| `recency_days` | no | filter sources by published date |

`profile` is fixed to `audit`. Sync when ≤ 3 criteria are provided; otherwise `202 Accepted`
+ `job_id`.

### Consumer mapping

- **`/v1/content` → slides.** Every block carries `data.section_index` and
  `data.section_title`; group blocks by `section_index` to build one slide per section
  (heading block = slide title, text blocks = bullets, stat blocks = callouts). Validated
  media live in `media[]` with `source` = the page each came from. A `section_thin:{title}`
  warning means grounding dropped enough bullets that the section has < 2 blocks.
- **`/v1/analyze` → findings table.** Every block carries `data.criterion` and a
  `data.kind` (`heading` | `finding` | `rating` | `recommendation`); the `rating` stat block
  carries `data.rating` (`strong` | `adequate` | `gap`) and a `basis`. Blocks that merely
  restate the subject are flagged `data.basis = "user_input"` (exempt from source entailment,
  never cited). A `criterion_dropped:{name}` warning means the standards side could not be
  grounded. `quality.coverage` = criteria with usable standards / total criteria.

## Response envelope

Every content endpoint returns:

```jsonc
{
  "request_id": "uuid",
  "profile": "raw|pptx|audit|summary",
  "blocks": [{ "block_id": "...", "type": "text|heading|stat|table|media_ref", "text": "..." }],
  "citations": [{ "url": "...", "title": "...", "snippet": "...", "block_ids": ["..."] }],
  "quality": { "grounding_score": null, "recency": null, "coverage": null, "confidence": null },
  "media": [],
  "usage": {
    "models_used": [{ "task": "summarize", "provider": "anthropic", "model": "...",
                      "input_tokens": 0, "output_tokens": 0 }],
    "tavily_credits": 0.0, "latency_ms": 0.0
  },
  "warnings": []
}
```

The `X-Request-Id` response header echoes the request id (generated per request if not supplied).

## Development

```bash
make lint             # ruff check .
make type             # mypy app
make test             # pytest (no live API calls — Tavily/LLM/Redis are mocked)
make eval             # eval scorecard (stub mode; exits non-zero on regression)
make loadtest         # p50/p95/p99 latency + error rate (in-process, stub)
make check            # lint + type + test + eval
```

## Deployment

The service is containerized and deploys to **Railway** from the repo root.

| File | Purpose |
| --- | --- |
| [Dockerfile](Dockerfile) | Multi-stage `python:3.12-slim` build — installs the app from `pyproject.toml` and serves it with **gunicorn + uvicorn workers**. |
| [railway.toml](railway.toml) | Railway build/deploy config: start command, `/healthz` healthcheck, restart policy. |
| [docker-compose.yml](docker-compose.yml) | Local container run (app + Redis), builds from the same root `Dockerfile`. |

The container starts with:

```bash
gunicorn app.main:app -w 2 -k uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:${PORT:-8000} --timeout 180 --graceful-timeout 30
```

`--timeout 180` sits above the app's own `REQUEST_TIMEOUT_SECONDS` budget (default 120) so
gunicorn never kills a worker before the app returns its own clean `504`.

### Railway setup

1. **Create the service** from this repo — Railway auto-detects the root `Dockerfile` (`railway.toml`
   pins it explicitly).
2. **Add a Redis** plugin/service and set `REDIS_URL` to reference it, e.g. `REDIS_URL=${{Redis.REDIS_URL}}`.
3. **Set the secrets**: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `TAVILY_API_KEY`.
4. **Do not set `PORT`** — Railway injects it and the start command binds to it.
5. Deploy. Railway probes **`/healthz`** (liveness, no dependencies); `/readyz` (pings Redis) is
   available for your own readiness checks.

Startup **fails fast** if a required provider key is missing (unless `ALLOW_MISSING_PROVIDER_KEYS=true`),
so a misconfigured deploy never goes healthy. All other variables in
[Environment variables](#environment-variables) are optional and have defaults.

### Run the production image locally

```bash
docker compose up --build      # app on :8000 (gunicorn), redis on :6379
curl localhost:8000/healthz    # {"status":"ok"}
```

## Architecture

```mermaid
flowchart TD
    C[Consumer] -->|X-API-Key| MW[RequestContextMiddleware<br/>request_id · timeout budget · metrics · X-Trace-Id]
    MW --> RL[Rate limit<br/>Redis fixed-window per consumer]
    RL --> EP{v1 endpoints}

    EP -->|/extract| TS[TavilyService]
    EP -->|/summarize| MR[ModelRouter]
    EP -->|/insights · /content · /analyze| G[LangGraph agent<br/>one compiled graph, objective-driven]
    EP -->|/feedback| FB[(FeedbackStore<br/>Redis, 30d)]
    EP -->|/jobs| JS[(JobStore<br/>Redis, TTL)]

    G --> RT[router] --> PL[planner] --> GA[gather]
    RT --> GA
    GA --> SY[synthesize] --> GR[ground]
    GR -->|low grounding + loops left| GA
    GR --> FN[finalize] --> ENV[Envelope]

    GA --> BT[BreakerTavily<br/>retries + consecutive breaker] --> TS
    SY --> MR
    GR --> MR
    MR --> BA[BreakerAdapter per provider<br/>rolling-window breaker] --> P1[Anthropic SDK]
    BA --> P2[OpenAI SDK]

    ENV --> CA[(Cache<br/>Redis, grounded-only)]
    MW -.-> MX[/metrics Prometheus/]
    MW -.-> OT[OTel OTLP spans<br/>no-op when unset]
```

- **ModelRouter** resolves `(task, prefs, consumer) -> BoundModel` and owns provider adapters; it
  handles override validation, allowlist enforcement, and same-tier provider fallback.
- **Adapters** expose `complete` / `complete_structured` over the Anthropic and OpenAI SDKs and
  normalize token usage; SDK-native retries (max 2, backoff, honors `Retry-After`) handle
  transient 429/5xx.
- **BreakerAdapter** short-circuits an open provider with a `ProviderError` *before* network I/O,
  so the existing fallback path routes to the other provider at the same tier + a warning.
- Large requests (`>5` URLs, `>20k` chars, `>4` sections, `>3` criteria, or multi_step) are
  offloaded to **BackgroundTasks** and tracked in the **JobStore**.

## How the agent works

`POST /v1/insights`, `/v1/content`, and `/v1/analyze` all run the **same** compiled
[LangGraph](https://langchain-ai.github.io/langgraph/) state machine — there is exactly one graph.
Per-request behavior is selected by an `objective` (`insight` | `content` | `analyze`) carried in
state: the **planner**, **synthesize**, and **ground** nodes branch on it for prompts and rules, but
the node topology never changes. The compiled graph is built once and is immutable; **all per-request
dependencies** (ModelRouter, Tavily client, consumer, caps) travel on an `AgentContext` passed through
the graph `config` at invocation time — never module-level state — so concurrent requests with
different `model_prefs` cannot collide.

Per objective:
- **insight** — router classifies simple/multi_step; planner (multi_step) makes 2–5 sub-queries.
- **content** — explicit `sections` bypass the planner (routed `simple`, seeded as the plan); else the
  planner builds a 4–8 section outline. Synthesis emits per-section heading + bullets (+ stats), tagged
  with `section_index`/`section_title`; media is validated ≤ 3 per section.
- **analyze** — planner researches the **reference** (one sub-query per criterion, deriving 3–6 criteria
  when absent); the **subject is never researched**. Synthesis emits per-criterion finding + rating
  (+ recommendation); grounding keeps a criterion only if its standards side is entailed.

```
router ──simple──────────────▶ gather ─▶ synthesize ─▶ ground ─┐
       └─multi_step─▶ planner ─▶ gather                        │
                                                  (score < 0.6 │ & loops left)
                                                  ┌────retry────┘
                                                  ▼
                                        gather …            else ─▶ finalize ─▶ Envelope
```

| Node | Task / tier | What it does |
| --- | --- | --- |
| **router** | `routing` / fast | Classifies the query as `simple` or `multi_step`. Done once at the endpoint so it can pick sync vs async; the result is seeded into state (no second call). |
| **planner** | `planning` / balanced | `multi_step` only: decomposes the query into 2–5 sub-queries. |
| **gather** | — (tools) | Runs Tavily `search` (+ `extract` to enrich thin hits) per query, accumulates indexed sources, validates image URLs into `MediaRef`s, and tracks Tavily credits. Respects the call cap. |
| **synthesize** | `synthesis` / balanced (respects `model_prefs`) | Drafts typed `ContentBlock`s per profile from the gathered sources, each tagged with the source indices it used, plus a self-estimated confidence. |
| **ground** | `grounding` / fast (`balanced` for `audit`) | The core guarantee. For each draft block it extracts atomic claims and checks each against the sources (`yes`/`partial`/`no`). A block with any unsupported claim is **dropped**; a partial block is kept but flagged and scored lower. Citations are built only from supporting source indices and bound to surviving block ids. |
| **finalize** | — | Assembles the canonical Envelope (blocks, citations, quality, media, usage, warnings). |

**Grounding guarantees & quality.** Citations can only ever reference gathered source URLs — the
service never fabricates a citation. `quality.grounding_score` is the fraction of draft blocks fully
supported; `coverage` is the fraction of sub-queries that yielded usable sources; `recency` is the
mean freshness of cited sources (vs `recency_days` when given); `confidence` combines the synthesis
self-estimate with the grounding score.

**Hard caps (all in [config](app/core/config.py), never error the request — proceed + warn):** ≤ 2
gather loops, ≤ 8 Tavily calls/request, 30 s per-node timeout, ≤ 5 sub-queries. If grounding stays
below the 0.6 threshold and loops remain, gather re-runs with refined queries derived from the failed
claims; otherwise the request finalizes with whatever is grounded.

**Caching.** Results are cached only when `grounding_score >= threshold`; the key is the normalized
query + profile + `recency_days`.

## Operations

### Metrics (`GET /metrics`, Prometheus)

| Metric | Type | Labels |
| --- | --- | --- |
| `insight_requests_total` | counter | endpoint, method, status, consumer |
| `insight_request_latency_seconds` | histogram | endpoint, status, consumer |
| `insight_provider_calls_total` | counter | provider, model, task |
| `insight_provider_tokens_total` | counter | provider, model, direction (input/output) |
| `insight_tavily_credits_total` | counter | — |
| `insight_circuit_breaker_state` | gauge | component (`provider:anthropic`, `provider:openai`, `tavily`); 0=closed, 1=half_open, 2=open |
| `insight_cache_events_total` | counter | endpoint, result (hit/miss) |
| `insight_grounding_score` | histogram | endpoint |
| `insight_blocks_dropped_total` | counter | objective |

### Tracing (OpenTelemetry, vendor-neutral — no LangSmith)

Set `OTEL_EXPORTER_OTLP_ENDPOINT` to enable an OTLP/HTTP exporter; leave it unset and tracing is a
complete no-op (the default tracer emits nothing). Spans: FastAPI auto-instrumentation per request,
one span per agent node (`agent.node.*` with node/objective/loop_count/request_id), one per LLM call
(`llm.call` with task/provider/model/tokens), and one per tool call (`tool.tavily_*`). When a real
trace exists its id is returned in the `X-Trace-Id` response header.

### Circuit breakers

Providers use a rolling-window breaker (default: 5 failures / 60 s → open 30 s, then a single
half-open probe). While open, calls short-circuit to the other provider at the same tier and a
warning is appended to the envelope — the request still succeeds. Tavily uses a lighter
consecutive-failure breaker; when it trips, gather degrades and the agent finalizes with whatever
is grounded plus a warning (the endpoint never 500s on upstream flake). State is in-process but
encapsulated behind `CircuitBreaker` classes so a Redis-backed implementation can swap in.

### Timeout budget & graceful shutdown

Sync requests have a global wall-clock budget (`REQUEST_TIMEOUT_SECONDS`, default 120 s). On breach
the response is **504** with the `request_id` (and a `job_id` recording the failure). On shutdown the
lifespan drains the job store — any pending/running job is marked `interrupted` — then closes the
provider SDK clients, Tavily client, and Redis pool.

### Evals

`evals/golden.jsonl` holds 10 golden cases across insight/content/analyze; each asserts a minimum
grounding score, citation-count range, and must-contain topics. `make eval` (or
`python -m evals.run_evals`) runs them in-process, prints a scorecard, and exits non-zero on any
regression. Stub mode (default) uses the test fixture adapters so it passes in CI with no keys;
`INSIGHT_EVAL_MODE=live` runs the same cases against real providers. Pair with `POST /v1/feedback`
(stored per-day in Redis for 30 days) to grow the golden set from real consumer verdicts.

### Load testing

`make loadtest` (or `python -m scripts.loadtest --concurrency 10 --requests 20`) fires concurrent
requests at `/v1/extract` and `/v1/summarize` and reports p50/p95/p99 latency + error rate. Stub
mode runs fully in-process; `--mode live --base-url http://host:8000` targets a running server.

## Consumer onboarding checklist

1. **Get an API key.** Keys map to a consumer record (id, allowed providers/tiers, rate limit) in
   [app/core/config.py](app/core/config.py). Send it as `X-API-Key` on every request.
2. **Check your capabilities.** `GET /v1/meta` shows your allowed providers/tiers, the model
   matrix, agent caps, and endpoint limits.
3. **Pick a profile / endpoint.** Slide decks → `POST /v1/content` (profile `pptx`); audits →
   `POST /v1/analyze` (profile `audit`); general grounded answers → `POST /v1/insights`.
4. **Handle both response shapes.** A `200` returns the envelope; a `202` returns
   `{job_id, status}` — poll `GET /v1/jobs/{id}` then fetch `GET /v1/jobs/{id}/result`.
5. **Parse the envelope.** Render `blocks` (group by `data.section_index` for slides, or
   `data.criterion` for findings); attribute via `citations` (`block_ids` bind them to blocks);
   gate on `quality.grounding_score`; surface `warnings` (e.g. `section_thin:*`,
   `criterion_dropped:*`); place `media` by `section_index`.
6. **Respect limits.** A `429` includes `Retry-After`; a `504` means the timeout budget was hit —
   retry or reduce scope. Keep the `X-Request-Id` from every response for support and feedback.
7. **Close the loop.** Send verdicts to `POST /v1/feedback` so the eval suite learns from real use.
