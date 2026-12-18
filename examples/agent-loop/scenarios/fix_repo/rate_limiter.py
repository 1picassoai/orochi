"""Deterministic token-bucket rate limiter."""


class RateLimitError(ValueError):
    """Raised on invalid rate-limiter configuration or arguments."""


class TokenBucketLimiter:
    def __init__(self, capacity: float, refill_per_sec: float, start_ms: int = 0):
        if capacity <= 0 or refill_per_sec <= 0:
            raise RateLimitError("capacity and refill_per_sec must be > 0")
        if start_ms < 0:
            raise RateLimitError("start_ms must be >= 0")
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.tokens = float(capacity)
        self.last_ms = int(start_ms)

    def _refill(self, now_ms: int) -> None:
        elapsed_sec = (now_ms - self.last_ms) / 1000.0
        self.tokens = self.tokens + elapsed_sec * self.refill_per_sec
        self.last_ms = now_ms

    def available(self, now_ms: int) -> float:
        self._refill(now_ms)
        return self.tokens

    def try_acquire(self, cost: float, now_ms: int) -> bool:
        if cost <= 0:
            raise RateLimitError("cost must be > 0")
        self._refill(now_ms)
        if self.tokens + 1e-9 >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return True
        return False
