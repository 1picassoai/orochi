"""Deterministic sliding-window circuit breaker."""

from enum import Enum
from typing import List, Optional


class BreakerState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class BreakerError(ValueError):
    """Raised on invalid circuit breaker configuration or state usage."""


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int,
        window_ms: int,
        recovery_ms: int,
        half_open_max_calls: int = 1,
    ):
        if failure_threshold <= 0 or window_ms <= 0 or recovery_ms <= 0 or half_open_max_calls <= 0:
            raise BreakerError("All breaker thresholds and timeouts must be > 0")
        self.failure_threshold = failure_threshold
        self.window_ms = window_ms
        self.recovery_ms = recovery_ms
        self.half_open_max_calls = half_open_max_calls

        self._state = BreakerState.CLOSED
        self._failures: List[int] = []
        self._opened_at_ms: Optional[int] = None
        self._half_open_in_flight = 0
        self._half_open_successes = 0

    def _prune(self, now_ms: int) -> None:
        cutoff = now_ms - self.window_ms
        self._failures = [ts for ts in self._failures if ts > cutoff]

    def _maybe_transition(self, now_ms: int) -> None:
        if self._state == BreakerState.OPEN and self._opened_at_ms is not None:
            if (now_ms - self._opened_at_ms) > self.recovery_ms:
                self._state = BreakerState.HALF_OPEN
                self._half_open_in_flight = 0
                self._half_open_successes = 0

    def state(self, now_ms: int) -> BreakerState:
        self._maybe_transition(now_ms)
        if self._state == BreakerState.CLOSED:
            self._prune(now_ms)
        return self._state

    def failure_count(self, now_ms: int) -> int:
        self._prune(now_ms)
        return len(self._failures)

    def try_acquire(self, now_ms: int) -> bool:
        self._maybe_transition(now_ms)
        if self._state == BreakerState.OPEN:
            return False
        if self._state == BreakerState.HALF_OPEN:
            if self._half_open_in_flight >= self.half_open_max_calls:
                return False
            self._half_open_in_flight += 1
            return True
        return True

    def record_success(self, now_ms: int) -> BreakerState:
        self._maybe_transition(now_ms)
        if self._state == BreakerState.HALF_OPEN:
            self._half_open_successes += 1
            if self._half_open_successes >= self.half_open_max_calls:
                self._state = BreakerState.CLOSED
                self._failures.clear()
                self._opened_at_ms = None
                self._half_open_in_flight = 0
                self._half_open_successes = 0
        return self._state

    def record_failure(self, now_ms: int) -> BreakerState:
        self._maybe_transition(now_ms)
        if self._state == BreakerState.HALF_OPEN:
            self._state = BreakerState.OPEN
            self._opened_at_ms = now_ms
            return self._state

        self._prune(now_ms)
        self._failures.append(now_ms)
        if len(self._failures) >= self.failure_threshold:
            self._state = BreakerState.OPEN
            self._opened_at_ms = now_ms
        return self._state
