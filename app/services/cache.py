"""Redis cache keyed by sha256(normalized input + profile)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from redis.asyncio import Redis


def cache_key(namespace: str, payload: dict[str, Any]) -> str:
    """Deterministic key: sha256 over canonically-serialized payload."""
    normalized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"insight:cache:{namespace}:{digest}"


class CacheService:
    def __init__(self, redis: Redis, ttl_seconds: int) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    async def get(self, key: str) -> dict[str, Any] | None:
        raw = await self._redis.get(key)
        if raw is None:
            return None
        return json.loads(raw)

    async def set(self, key: str, value: dict[str, Any]) -> None:
        await self._redis.set(key, json.dumps(value), ex=self._ttl)
