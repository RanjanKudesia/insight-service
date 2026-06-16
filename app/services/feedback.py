"""Redis-backed feedback store: one list per UTC day, TTL ~30d."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from redis.asyncio import Redis


class FeedbackStore:
    def __init__(self, redis: Redis, ttl_seconds: int) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    @staticmethod
    def _key(day: str) -> str:
        return f"insight:feedback:{day}"

    async def add(self, record: dict[str, Any]) -> None:
        """Append a feedback record to today's list and (re)set its TTL."""
        day = datetime.now(UTC).strftime("%Y-%m-%d")
        key = self._key(day)
        stored = {**record, "ts": datetime.now(UTC).isoformat()}
        await self._redis.rpush(key, json.dumps(stored))
        await self._redis.expire(key, self._ttl)

    async def list_day(self, day: str) -> list[dict[str, Any]]:
        raw = await self._redis.lrange(self._key(day), 0, -1)
        return [json.loads(item) for item in raw]
