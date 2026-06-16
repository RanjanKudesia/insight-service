"""Prometheus metrics and thin recording helpers.

Metric objects are module-level singletons (defined once on import). The helpers
keep instrumentation call sites terse and dependency-light.
"""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from app.core.circuit_breaker import STATE_VALUE, BreakerRegistry

# --- HTTP ---
REQUESTS = Counter(
    "insight_requests_total",
    "HTTP requests by endpoint/method/status/consumer.",
    ["endpoint", "method", "status", "consumer"],
)
REQUEST_LATENCY = Histogram(
    "insight_request_latency_seconds",
    "HTTP request latency by endpoint/status/consumer.",
    ["endpoint", "status", "consumer"],
)

# --- providers ---
PROVIDER_CALLS = Counter(
    "insight_provider_calls_total",
    "Provider completion calls by provider/model/task.",
    ["provider", "model", "task"],
)
PROVIDER_TOKENS = Counter(
    "insight_provider_tokens_total",
    "Provider tokens by provider/model/direction.",
    ["provider", "model", "direction"],
)

# --- tavily ---
TAVILY_CREDITS = Counter("insight_tavily_credits_total", "Tavily credits consumed.")

# --- circuit breakers ---
BREAKER_STATE = Gauge(
    "insight_circuit_breaker_state",
    "Circuit breaker state (0=closed, 1=half_open, 2=open).",
    ["component"],
)

# --- cache ---
CACHE_EVENTS = Counter(
    "insight_cache_events_total", "Cache hit/miss by endpoint.", ["endpoint", "result"]
)

# --- quality ---
GROUNDING_SCORE = Histogram(
    "insight_grounding_score",
    "Grounding score of produced envelopes by endpoint.",
    ["endpoint"],
    buckets=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
)
BLOCKS_DROPPED = Counter(
    "insight_blocks_dropped_total", "Draft blocks dropped during grounding.", ["objective"]
)


def record_request(
    *, endpoint: str, method: str, status_code: int, consumer: str, latency_seconds: float
) -> None:
    status = str(status_code)
    REQUESTS.labels(endpoint, method, status, consumer).inc()
    REQUEST_LATENCY.labels(endpoint, status, consumer).observe(latency_seconds)


def record_provider_call(provider: str, model: str, task: str) -> None:
    PROVIDER_CALLS.labels(provider, model, task).inc()


def record_provider_tokens(
    provider: str, model: str, input_tokens: int, output_tokens: int
) -> None:
    if input_tokens:
        PROVIDER_TOKENS.labels(provider, model, "input").inc(input_tokens)
    if output_tokens:
        PROVIDER_TOKENS.labels(provider, model, "output").inc(output_tokens)


def record_tavily_credits(credits: float) -> None:
    if credits:
        TAVILY_CREDITS.inc(credits)


def record_cache(endpoint: str, *, hit: bool) -> None:
    CACHE_EVENTS.labels(endpoint, "hit" if hit else "miss").inc()


def observe_grounding(endpoint: str, score: float) -> None:
    GROUNDING_SCORE.labels(endpoint).observe(score)


def inc_blocks_dropped(objective: str, count: int) -> None:
    if count:
        BLOCKS_DROPPED.labels(objective).inc(count)


def refresh_breaker_gauges(registry: BreakerRegistry) -> None:
    for name, state in registry.states().items():
        BREAKER_STATE.labels(name).set(STATE_VALUE.get(state, 0))


def render(registry: BreakerRegistry) -> tuple[bytes, str]:
    """Render the metrics exposition, refreshing breaker gauges first."""
    refresh_breaker_gauges(registry)
    return generate_latest(), CONTENT_TYPE_LATEST
