"""Shared OpenAPI building blocks: error responses + a full Envelope example."""

from __future__ import annotations

from typing import Any


def _err(description: str) -> dict[str, Any]:
    return {
        "description": description,
        "content": {
            "application/json": {"example": {"detail": description}},
        },
    }


# Reusable error responses documented on the v1 routes.
AUTH_ERRORS: dict[int | str, dict[str, Any]] = {
    401: _err("Missing or unknown API key"),
    429: _err("Rate limit exceeded (see Retry-After header)"),
}

AGENT_ERRORS: dict[int | str, dict[str, Any]] = {
    **AUTH_ERRORS,
    403: _err("Consumer not allowed the requested provider/tier"),
    422: _err("Validation error or disallowed model override"),
    504: _err("Request exceeded the timeout budget (request_id in body)"),
}

JOB_ERRORS: dict[int | str, dict[str, Any]] = {
    **AUTH_ERRORS,
    404: _err("Job not found"),
    425: _err("Job result not ready yet"),
}

# One full, realistic Envelope example reused as the success example.
ENVELOPE_EXAMPLE: dict[str, Any] = {
    "request_id": "0f8b9c2a-1d3e-4a5b-9c7d-2e1f0a3b4c5d",
    "profile": "summary",
    "blocks": [
        {"block_id": "h0", "type": "heading", "text": "Overview", "data": None},
        {
            "block_id": "b1",
            "type": "text",
            "text": "Grounded finding supported by sources.",
            "data": {"section_index": 0, "section_title": "Overview"},
        },
    ],
    "citations": [
        {
            "url": "https://example.com/report",
            "title": "Industry Report 2026",
            "snippet": "…relevant supporting passage…",
            "block_ids": ["b1"],
        }
    ],
    "quality": {
        "grounding_score": 1.0,
        "recency": 0.82,
        "coverage": 1.0,
        "confidence": 0.95,
    },
    "media": [],
    "usage": {
        "models_used": [
            {
                "task": "synthesis",
                "provider": "anthropic",
                "model": "claude-sonnet-4-6",
                "input_tokens": 1200,
                "output_tokens": 240,
            }
        ],
        "tavily_credits": 2.0,
        "latency_ms": 1840.5,
    },
    "warnings": [],
}
