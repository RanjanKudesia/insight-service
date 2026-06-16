"""Application configuration via pydantic-settings.

Holds provider API keys, Redis URL, the model tier matrix, and the static
per-consumer registry. Fails fast on startup if required provider keys are
missing (unless explicitly allowed for local/dev/test).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["anthropic", "openai"]
Tier = Literal["fast", "balanced", "best"]

# Task names this service routes models for. Phase 2 adds the agent's node tasks.
TASKS: tuple[str, ...] = (
    "summarize",
    "routing",
    "planning",
    "synthesis",
    "grounding",
)

# Tier matrix: (provider, tier) -> model string. Kept here so model ids are
# trivially updatable without touching router/adapter logic.
MODEL_MATRIX: dict[Provider, dict[Tier, str]] = {
    "anthropic": {
        "fast": "claude-haiku-4-5",
        "balanced": "claude-sonnet-4-6",
        "best": "claude-opus-4-8",
    },
    "openai": {
        "fast": "gpt-4o-mini",
        "balanced": "gpt-4o",
        "best": "o1",
    },
}

# Allowlist of model strings permitted in model_prefs.overrides[task].
ALLOWED_MODELS: frozenset[str] = frozenset(
    model for tiers in MODEL_MATRIX.values() for model in tiers.values()
)


class ConsumerConfig(BaseSettings):
    """A single API consumer (identified by its API key)."""

    id: str
    name: str
    allowed_providers: list[Provider]
    allowed_tiers: list[Tier]
    rate_limit_per_min: int = 60


# Static consumer registry: api_key -> consumer. In a real deployment these
# would come from a secret store; for Phase 1 they live in config.
CONSUMERS: dict[str, ConsumerConfig] = {
    "dev-key-internal-pptx": ConsumerConfig(
        id="internal-pptx",
        name="Internal PPTX Builder",
        allowed_providers=["anthropic", "openai"],
        allowed_tiers=["fast", "balanced", "best"],
    ),
    "dev-key-internal-audit": ConsumerConfig(
        id="internal-audit",
        name="Internal Audit Pipeline",
        allowed_providers=["anthropic"],
        allowed_tiers=["balanced", "best"],
    ),
}


class Settings(BaseSettings):
    """Environment-driven settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    anthropic_api_key: str = Field(default="")
    openai_api_key: str = Field(default="")
    tavily_api_key: str = Field(default="")

    redis_url: str = Field(default="redis://localhost:6379/0")

    allow_missing_provider_keys: bool = Field(default=False)
    cache_ttl_seconds: int = Field(default=3600)
    job_ttl_seconds: int = Field(default=86400)
    log_level: str = Field(default="INFO")

    # Agent (Phase 2) hard caps — all overridable via env.
    agent_grounding_threshold: float = Field(default=0.6)
    agent_max_gather_loops: int = Field(default=2)
    agent_max_tavily_calls: int = Field(default=8)
    agent_node_timeout_seconds: float = Field(default=30.0)
    agent_max_sub_queries: int = Field(default=5)

    # Resilience (Phase 4).
    request_timeout_seconds: float = Field(default=120.0)
    breaker_failure_threshold: int = Field(default=5)
    breaker_window_seconds: float = Field(default=60.0)
    breaker_open_seconds: float = Field(default=30.0)
    tavily_breaker_threshold: int = Field(default=5)
    tavily_breaker_open_seconds: float = Field(default=30.0)
    provider_max_retries: int = Field(default=2)

    # Rate limiting (Phase 4). Per-consumer default lives on ConsumerConfig;
    # this override (when > 0) forces a global limit, useful for tests.
    rate_limit_per_min_override: int = Field(default=0)

    # Observability (Phase 4). OTLP endpoint empty => tracing is a no-op.
    otel_exporter_otlp_endpoint: str = Field(default="")
    otel_service_name: str = Field(default="insight-service")

    feedback_ttl_seconds: int = Field(default=30 * 24 * 3600)

    version: str = Field(default="0.3.0")

    @field_validator("anthropic_api_key", "openai_api_key", "tavily_api_key")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()

    def validate_required(self) -> None:
        """Fail fast if required provider keys are missing."""
        if self.allow_missing_provider_keys:
            return
        missing = [
            name
            for name, val in (
                ("ANTHROPIC_API_KEY", self.anthropic_api_key),
                ("OPENAI_API_KEY", self.openai_api_key),
                ("TAVILY_API_KEY", self.tavily_api_key),
            )
            if not val
        ]
        if missing:
            raise RuntimeError(
                "Missing required environment variables: "
                + ", ".join(missing)
                + ". Set them or set ALLOW_MISSING_PROVIDER_KEYS=true for local/dev."
            )

    @property
    def model_matrix(self) -> dict[Provider, dict[Tier, str]]:
        return MODEL_MATRIX

    @property
    def consumers(self) -> dict[str, ConsumerConfig]:
        return CONSUMERS

    def redacted_summary(self) -> dict[str, object]:
        """A secret-free config snapshot for the startup log line."""
        return {
            "version": self.version,
            "providers_enabled": {
                "anthropic": bool(self.anthropic_api_key),
                "openai": bool(self.openai_api_key),
                "tavily": bool(self.tavily_api_key),
            },
            "model_matrix": MODEL_MATRIX,
            "agent_caps": {
                "grounding_threshold": self.agent_grounding_threshold,
                "max_gather_loops": self.agent_max_gather_loops,
                "max_tavily_calls": self.agent_max_tavily_calls,
                "node_timeout_seconds": self.agent_node_timeout_seconds,
                "max_sub_queries": self.agent_max_sub_queries,
            },
            "breaker": {
                "failure_threshold": self.breaker_failure_threshold,
                "window_seconds": self.breaker_window_seconds,
                "open_seconds": self.breaker_open_seconds,
                "tavily_threshold": self.tavily_breaker_threshold,
                "tavily_open_seconds": self.tavily_breaker_open_seconds,
            },
            "request_timeout_seconds": self.request_timeout_seconds,
            "otel_enabled": bool(self.otel_exporter_otlp_endpoint),
            "consumers": list(CONSUMERS.keys()),
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
