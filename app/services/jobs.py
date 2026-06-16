"""Redis-backed async job store."""

from __future__ import annotations

import json
import uuid
from enum import StrEnum
from typing import Any

from redis.asyncio import Redis


class JobStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


_KEY_PREFIX = "insight:job:"
_INFLIGHT = {JobStatus.PENDING.value, JobStatus.RUNNING.value}


class JobStore:
    def __init__(self, redis: Redis, ttl_seconds: int) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    @staticmethod
    def _key(job_id: str) -> str:
        return f"{_KEY_PREFIX}{job_id}"

    async def create(self, kind: str) -> str:
        job_id = str(uuid.uuid4())
        record = {
            "id": job_id,
            "kind": kind,
            "status": JobStatus.PENDING.value,
            "result": None,
            "error": None,
        }
        await self._redis.set(self._key(job_id), json.dumps(record), ex=self._ttl)
        return job_id

    async def get(self, job_id: str) -> dict[str, Any] | None:
        raw = await self._redis.get(self._key(job_id))
        if raw is None:
            return None
        return json.loads(raw)

    async def _update(self, job_id: str, **fields: Any) -> None:
        record = await self.get(job_id)
        if record is None:
            return
        record.update(fields)
        await self._redis.set(self._key(job_id), json.dumps(record), ex=self._ttl)

    async def mark_running(self, job_id: str) -> None:
        await self._update(job_id, status=JobStatus.RUNNING.value)

    async def mark_succeeded(self, job_id: str, result: dict[str, Any]) -> None:
        await self._update(job_id, status=JobStatus.SUCCEEDED.value, result=result)

    async def mark_failed(self, job_id: str, error: str) -> None:
        await self._update(job_id, status=JobStatus.FAILED.value, error=error)

    async def mark_interrupted(self, job_id: str) -> None:
        await self._update(
            job_id, status=JobStatus.INTERRUPTED.value, error="interrupted by shutdown"
        )

    async def drain_inflight(self) -> int:
        """Mark every pending/running job as interrupted (graceful shutdown).

        Returns the number of jobs interrupted. In-process is fine for a single
        instance; a Redis scan keeps it correct even if work spanned restarts.
        """
        count = 0
        async for key in self._redis.scan_iter(match=f"{_KEY_PREFIX}*"):
            raw = await self._redis.get(key)
            if raw is None:
                continue
            record = json.loads(raw)
            if record.get("status") in _INFLIGHT:
                record["status"] = JobStatus.INTERRUPTED.value
                record["error"] = "interrupted by shutdown"
                await self._redis.set(key, json.dumps(record), ex=self._ttl)
                count += 1
        return count
