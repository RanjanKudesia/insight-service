"""Envelope schema tests."""

from __future__ import annotations

from app.schemas.envelope import (
    Citation,
    ContentBlock,
    Envelope,
    ModelUsage,
    Usage,
)


def test_envelope_defaults() -> None:
    env = Envelope(request_id="r1", profile="raw")
    assert env.blocks == []
    assert env.citations == []
    # Quality metrics are nullable and default to None.
    assert env.quality.grounding_score is None
    assert env.quality.confidence is None
    assert env.usage.tavily_credits == 0.0
    assert env.warnings == []


def test_envelope_roundtrip() -> None:
    env = Envelope(
        request_id="r2",
        profile="summary",
        blocks=[ContentBlock(block_id="h0", type="heading", text="Title")],
        citations=[Citation(url="https://x.com", block_ids=["h0"])],
        usage=Usage(
            models_used=[
                ModelUsage(
                    task="summarize",
                    provider="anthropic",
                    model="claude-opus-4-8",
                    input_tokens=10,
                    output_tokens=5,
                )
            ]
        ),
    )
    dumped = env.model_dump()
    restored = Envelope.model_validate(dumped)
    assert restored.blocks[0].type == "heading"
    assert restored.citations[0].block_ids == ["h0"]
    assert restored.usage.models_used[0].input_tokens == 10


def test_block_types_constrained() -> None:
    block = ContentBlock(block_id="b0", type="stat", data={"value": 42, "unit": "%"})
    assert block.type == "stat"
    assert block.data == {"value": 42, "unit": "%"}
