"""Canonical response envelope returned by all content endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Profile = Literal["raw", "pptx", "audit", "summary"]
BlockType = Literal["text", "heading", "stat", "table", "media_ref"]


class ContentBlock(BaseModel):
    """A single typed unit of structured content."""

    block_id: str
    type: BlockType
    # Free-form text payload for text/heading/stat blocks.
    text: str | None = None
    # Optional structured payload (e.g. table rows, stat value/unit, media ref id).
    data: dict[str, object] | None = None


class Citation(BaseModel):
    """A source reference tied to one or more blocks."""

    url: str
    title: str | None = None
    snippet: str | None = None
    block_ids: list[str] = Field(default_factory=list)


class QualityMetrics(BaseModel):
    """Nullable quality signals. Populated where computable, else null."""

    grounding_score: float | None = None
    recency: float | None = None
    coverage: float | None = None
    confidence: float | None = None


class MediaRef(BaseModel):
    """A referenced media asset."""

    url: str
    type: str
    dims: list[int] | None = None
    license_hint: str | None = None
    source: str | None = None
    # Set for the content objective so pptx consumers can map media -> slide
    # directly (instead of the fragile citation-overlap heuristic).
    section_index: int | None = None


class ModelUsage(BaseModel):
    """Per-model-call token accounting."""

    task: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class Usage(BaseModel):
    """Aggregate resource usage for the request."""

    models_used: list[ModelUsage] = Field(default_factory=list)
    tavily_credits: float = 0.0
    latency_ms: float = 0.0


class Envelope(BaseModel):
    """The canonical response shape for every content endpoint."""

    request_id: str
    profile: Profile
    blocks: list[ContentBlock] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    quality: QualityMetrics = Field(default_factory=QualityMetrics)
    media: list[MediaRef] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    warnings: list[str] = Field(default_factory=list)
