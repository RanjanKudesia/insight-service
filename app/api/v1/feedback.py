"""POST /v1/feedback — consumer feedback on a prior response."""

from __future__ import annotations

from fastapi import APIRouter, Response, status

from app.api.deps import ConsumerDep, FeedbackDep
from app.api.openapi import AUTH_ERRORS
from app.schemas.requests import FeedbackRequest

router = APIRouter(tags=["feedback"])


@router.post(
    "/feedback",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit feedback on a prior response",
    description=(
        "Record a verdict (and optional note) about a previous `request_id`. "
        "Stored per-day in Redis with a 30-day retention for the eval harness. "
        "Always returns 202."
    ),
    responses={**AUTH_ERRORS, 422: {"description": "Validation error"}},
)
async def feedback_endpoint(
    body: FeedbackRequest,
    response: Response,
    consumer: ConsumerDep,
    feedback: FeedbackDep,
) -> dict[str, str]:
    await feedback.add(
        {
            "request_id": body.request_id,
            "verdict": body.verdict,
            "note": body.note,
            "consumer_id": consumer.id,
        }
    )
    response.status_code = status.HTTP_202_ACCEPTED
    return {"status": "accepted"}
