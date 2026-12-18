"""Request dispatcher combining circuit breaker, rate limiter, and exponential backoff."""

from typing import Callable, Tuple, Any
from rate_limiter import TokenBucketLimiter
from circuit_breaker import CircuitBreaker, BreakerState


class DispatchRejectedError(RuntimeError):
    def __init__(self, reason: str, retry_after_ms: int = 0):
        super().__init__(reason)
        self.reason = reason
        self.retry_after_ms = retry_after_ms


class ResilientDispatcher:
    def __init__(
        self,
        limiter: TokenBucketLimiter,
        breaker: CircuitBreaker,
        base_backoff_ms: int = 100,
        max_backoff_ms: int = 2000,
    ):
        self.limiter = limiter
        self.breaker = breaker
        self.base_backoff_ms = base_backoff_ms
        self.max_backoff_ms = max_backoff_ms
        self.stats = {"ok": 0, "failed": 0, "rate_limited": 0, "circuit_open": 0}

    def compute_backoff_ms(self, attempt: int) -> int:
        if attempt < 1:
            raise ValueError("attempt must be >= 1")
        return self.base_backoff_ms * (2 ** attempt)

    def dispatch(self, fn: Callable[[], Any], now_ms: int, cost: float = 1.0) -> Tuple[bool, Any]:
        if not self.limiter.try_acquire(cost, now_ms):
            self.stats["rate_limited"] += 1
            raise DispatchRejectedError("rate_limited", retry_after_ms=self.base_backoff_ms)

        if not self.breaker.try_acquire(now_ms):
            self.stats["circuit_open"] += 1
            raise DispatchRejectedError("circuit_open", retry_after_ms=self.breaker.recovery_ms)

        try:
            result = fn()
        except Exception as exc:
            self.breaker.record_failure(now_ms)
            self.stats["failed"] += 1
            return False, exc

        self.breaker.record_success(now_ms)
        self.stats["ok"] += 1
        return True, result
