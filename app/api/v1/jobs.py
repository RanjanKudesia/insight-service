"""GET /v1/jobs/{id} and /v1/jobs/{id}/result."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, status

from app.api.deps import ConsumerDep, JobsDep
from app.api.openapi import JOB_ERRORS
from app.services.jobs import JobStatus

router = APIRouter(tags=["jobs"])


@router.get(
    "/jobs/{job_id}",
    summary="Get async job status",
    description=(
        "Returns the job id, kind, and status "
        "(pending/running/succeeded/failed/interrupted)."
    ),
    responses={401: JOB_ERRORS[401], 404: JOB_ERRORS[404], 429: JOB_ERRORS[429]},
)
async def get_job(job_id: str, consumer: ConsumerDep, jobs: JobsDep) -> dict[str, Any]:
    record = await jobs.get(job_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return {"id": record["id"], "kind": record["kind"], "status": record["status"]}


@router.get(
    "/jobs/{job_id}/result",
    summary="Get async job result",
    description=(
        "Returns the envelope once the job has succeeded. 425 while still running, "
        "404 if unknown, 500 if the job failed."
    ),
    responses=JOB_ERRORS,
)
async def get_job_result(
    job_id: str, consumer: ConsumerDep, jobs: JobsDep
) -> dict[str, Any]:
    record = await jobs.get(job_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

    job_status = record["status"]
    if job_status == JobStatus.FAILED.value:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=record.get("error") or "Job failed",
        )
    if job_status != JobStatus.SUCCEEDED.value:
        # Not ready yet — 202 semantics via a body the caller can poll on.
        raise HTTPException(
            status_code=status.HTTP_425_TOO_EARLY,
            detail=f"Job is '{job_status}', result not ready",
        )
    return record["result"]
