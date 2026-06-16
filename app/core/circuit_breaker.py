"""In-process circuit breaker.

Encapsulated behind a small class so a Redis-backed implementation can swap in
later without touching call sites. Two flavors:

- `RollingCircuitBreaker`: opens when N failures occur within a sliding window
  (used for LLM providers).
- `ConsecutiveCircuitBreaker`: opens after N *consecutive* failures (lighter,
  used for Tavily).

Both expose the same surface: `allow()`, `record_success()`, `record_failure()`,
and a `state` property. `state` is one of "closed" | "open" | "half_open".
Time is injectable for deterministic tests.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable

BreakerState = str  # "closed" | "open" | "half_open"

CLOSED: BreakerState = "closed"
OPEN: BreakerState = "open"
HALF_OPEN: BreakerState = "half_open"

# Numeric encoding for the Prometheus gauge.
STATE_VALUE: dict[BreakerState, int] = {CLOSED: 0, HALF_OPEN: 1, OPEN: 2}


class _BaseBreaker:
    def __init__(
        self, *, open_seconds: float, time_fn: Callable[[], float] = time.monotonic
    ) -> None:
        self._open_seconds = open_seconds
        self._time = time_fn
        self._opened_at: float | None = None
        self._half_open_inflight = False

    @property
    def state(self) -> BreakerState:
        if self._opened_at is None:
            return CLOSED
        if self._time() - self._opened_at >= self._open_seconds:
            return HALF_OPEN
        return OPEN

    def allow(self) -> bool:
        """Whether a call may proceed. Permits a single probe in half-open."""
        state = self.state
        if state == CLOSED:
            return True
        if state == OPEN:
            return False
        # half_open: allow exactly one probe at a time.
        if self._half_open_inflight:
            return False
        self._half_open_inflight = True
        return True

    def record_success(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def record_failure(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _open(self) -> None:
        self._opened_at = self._time()
        self._half_open_inflight = False

    def _close(self) -> None:
        self._opened_at = None
        self._half_open_inflight = False


class RollingCircuitBreaker(_BaseBreaker):
    """Opens when `failure_threshold` failures land within `window_seconds`."""

    def __init__(
        self,
        *,
        failure_threshold: int,
        window_seconds: float,
        open_seconds: float,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(open_seconds=open_seconds, time_fn=time_fn)
        self._threshold = failure_threshold
        self._window = window_seconds
        self._failures: deque[float] = deque()

    def record_success(self) -> None:
        if self.state == HALF_OPEN:
            self._close()
            self._failures.clear()
        else:
            self._failures.clear()

    def record_failure(self) -> None:
        now = self._time()
        if self.state == HALF_OPEN:
            # Probe failed: re-open immediately.
            self._open()
            return
        self._failures.append(now)
        while self._failures and now - self._failures[0] > self._window:
            self._failures.popleft()
        if len(self._failures) >= self._threshold:
            self._open()


class ConsecutiveCircuitBreaker(_BaseBreaker):
    """Opens after `threshold` consecutive failures; any success resets."""

    def __init__(
        self,
        *,
        threshold: int,
        open_seconds: float,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(open_seconds=open_seconds, time_fn=time_fn)
        self._threshold = threshold
        self._consecutive = 0

    def record_success(self) -> None:
        self._consecutive = 0
        if self.state == HALF_OPEN:
            self._close()

    def record_failure(self) -> None:
        if self.state == HALF_OPEN:
            self._open()
            return
        self._consecutive += 1
        if self._consecutive >= self._threshold:
            self._open()


class BreakerRegistry:
    """Holds breakers by component name so metrics can read their state."""

    def __init__(self) -> None:
        self._breakers: dict[str, _BaseBreaker] = {}

    def register(self, name: str, breaker: _BaseBreaker) -> _BaseBreaker:
        self._breakers[name] = breaker
        return breaker

    def get(self, name: str) -> _BaseBreaker | None:
        return self._breakers.get(name)

    def states(self) -> dict[str, BreakerState]:
        return {name: b.state for name, b in self._breakers.items()}
