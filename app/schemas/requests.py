"""Request models for the v1 API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, model_validator

from app.schemas.envelope import Profile

ProviderPref = Literal["anthropic", "openai", "auto"]
TierPref = Literal["fast", "balanced", "best"]


class ModelPrefs(BaseModel):
    """Per-request model preferences."""

    provider: ProviderPref = "auto"
    tier: TierPref = "balanced"
    # task -> model string overrides (validated against allowlist by the router).
    overrides: dict[str, str] | None = None


class ExtractRequest(BaseModel):
    urls: list[HttpUrl] = Field(min_length=1, max_length=10)
    profile: Profile = "raw"
    model_prefs: ModelPrefs = Field(default_factory=ModelPrefs)


class SummarizeRequest(BaseModel):
    text: str | None = None
    urls: list[HttpUrl] | None = Field(default=None, max_length=10)
    max_points: int = Field(default=5, ge=1, le=20)
    profile: Profile = "summary"
    model_prefs: ModelPrefs = Field(default_factory=ModelPrefs)

    @model_validator(mode="after")
    def _require_text_or_urls(self) -> SummarizeRequest:
        if not self.text and not self.urls:
            raise ValueError("Either 'text' or 'urls' must be provided")
        return self


class InsightRequest(BaseModel):
    """Request for the grounded-insights agent endpoint (Phase 2)."""

    query: str = Field(min_length=3, max_length=2000)
    profile: Profile = "summary"
    model_prefs: ModelPrefs = Field(default_factory=ModelPrefs)
    recency_days: int | None = Field(default=None, ge=1)
    max_sources: int = Field(default=5, ge=1, le=10)


Tone = Literal["formal", "neutral", "casual"]


class ContentRequest(BaseModel):
    """Content gathering for downstream document generation (Phase 3)."""

    topic: str = Field(min_length=3, max_length=2000)
    profile: Profile = "pptx"
    sections: list[str] | None = Field(default=None, max_length=10)
    tone: Tone = "neutral"
    include_media: bool = True
    max_sources: int = Field(default=6, ge=1, le=10)
    recency_days: int | None = Field(default=None, ge=1)
    model_prefs: ModelPrefs = Field(default_factory=ModelPrefs)


class AnalyzeRequest(BaseModel):
    """Comparative analysis of a subject vs researched benchmarks (Phase 3).

    `profile` is fixed to "audit" server-side and is not part of the body.
    """

    subject: str = Field(min_length=3, max_length=5000)
    criteria: list[str] | None = Field(default=None, max_length=8)
    reference: str = Field(min_length=3, max_length=500)
    max_sources: int = Field(default=6, ge=1, le=10)
    recency_days: int | None = Field(default=None, ge=1)
    model_prefs: ModelPrefs = Field(default_factory=ModelPrefs)


Verdict = Literal["good", "bad_citation", "ungrounded", "irrelevant", "other"]


class FeedbackRequest(BaseModel):
    """Consumer feedback on a prior response (Phase 4)."""

    request_id: str = Field(min_length=1, max_length=200)
    verdict: Verdict
    note: str | None = Field(default=None, max_length=1000)
