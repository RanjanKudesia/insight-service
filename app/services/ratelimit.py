"""Redis fixed-window per-consumer rate limiter.

Simple and correct for a single window: INCR a per-consumer per-minute key with a
60s TTL. Returns whether the call is allowed and the seconds until the window
resets (for the Retry-After header).
"""

from __future__ import annotations

import time

from redis.asyncio import Redis

WINDOW_SECONDS = 60


class RateLimiter:
    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def check(self, consumer_id: str, limit: int) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds). `limit` <= 0 disables limiting."""
        if limit <= 0:
            return True, 0
        now = int(time.time())
        window = now // WINDOW_SECONDS
        key = f"insight:ratelimit:{consumer_id}:{window}"
        count = await self._redis.incr(key)
        if count == 1:
            await self._redis.expire(key, WINDOW_SECONDS)
        retry_after = WINDOW_SECONDS - (now % WINDOW_SECONDS)
        return count <= limit, retry_after
