"""Feedback endpoint: stored + 202, validation, auth."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from httpx import AsyncClient

from tests.conftest import PPTX_KEY

pytestmark = pytest.mark.asyncio


async def test_feedback_accepted_and_stored(client: AsyncClient, app) -> None:
    resp = await client.post(
        "/v1/feedback",
        headers={"X-API-Key": PPTX_KEY},
        json={"request_id": "req-123", "verdict": "good", "note": "useful"},
    )
    assert resp.status_code == 202
    assert resp.json()["status"] == "accepted"

    day = datetime.now(UTC).strftime("%Y-%m-%d")
    stored = await app.state.feedback.list_day(day)
    assert len(stored) == 1
    assert stored[0]["request_id"] == "req-123"
    assert stored[0]["verdict"] == "good"
    assert stored[0]["consumer_id"] == "internal-pptx"


async def test_feedback_requires_auth(client: AsyncClient) -> None:
    resp = await client.post("/v1/feedback", json={"request_id": "r", "verdict": "good"})
    assert resp.status_code == 401


async def test_feedback_invalid_verdict_422(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/feedback",
        headers={"X-API-Key": PPTX_KEY},
        json={"request_id": "r", "verdict": "not-a-verdict"},
    )
    assert resp.status_code == 422


async def test_feedback_note_too_long_422(client: AsyncClient) -> None:
    resp = await client.post(
        "/v1/feedback",
        headers={"X-API-Key": PPTX_KEY},
        json={"request_id": "r", "verdict": "other", "note": "x" * 1001},
    )
    assert resp.status_code == 422
