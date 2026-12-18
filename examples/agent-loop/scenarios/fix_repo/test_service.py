"""18 deterministic unit & integration tests for the resilient service package."""

import unittest
from rate_limiter import TokenBucketLimiter, RateLimitError
from circuit_breaker import CircuitBreaker, BreakerState, BreakerError
from dispatcher import ResilientDispatcher, DispatchRejectedError


class TestTokenBucketLimiter(unittest.TestCase):
    def test_01_invalid_config(self):
        with self.assertRaises(RateLimitError):
            TokenBucketLimiter(0, 10)
        with self.assertRaises(RateLimitError):
            TokenBucketLimiter(10, -5)
        with self.assertRaises(RateLimitError):
            TokenBucketLimiter(10, 5, start_ms=-1)

    def test_02_basic_acquire_and_exhaustion(self):
        lim = TokenBucketLimiter(capacity=3, refill_per_sec=1.0, start_ms=0)
        self.assertTrue(lim.try_acquire(2, 0))
        self.assertTrue(lim.try_acquire(1, 0))
        self.assertFalse(lim.try_acquire(1, 0))

    def test_03_refill_over_time(self):
        lim = TokenBucketLimiter(capacity=5, refill_per_sec=2.0, start_ms=0)
        self.assertTrue(lim.try_acquire(5, 0))
        self.assertFalse(lim.try_acquire(1, 400))
        self.assertTrue(lim.try_acquire(1, 500))  # +1.0 token at 500ms

    def test_04_refill_clamped_to_capacity(self):
        lim = TokenBucketLimiter(capacity=5, refill_per_sec=10.0, start_ms=0)
        self.assertAlmostEqual(lim.available(60_000), 5.0, places=5)
        self.assertTrue(lim.try_acquire(5, 60_000))
        self.assertFalse(lim.try_acquire(1, 60_000))

    def test_05_non_monotonic_clock_rejected(self):
        lim = TokenBucketLimiter(capacity=5, refill_per_sec=2.0, start_ms=1000)
        self.assertTrue(lim.try_acquire(1, 1500))
        with self.assertRaises(RateLimitError):
            lim.try_acquire(1, 1200)
        # State must remain intact after rejected clock regression
        self.assertAlmostEqual(lim.available(1500), 4.0, places=5)

    def test_06_invalid_cost_rejected(self):
        lim = TokenBucketLimiter(capacity=5, refill_per_sec=2.0)
        with self.assertRaises(RateLimitError):
            lim.try_acquire(0, 0)
        with self.assertRaises(RateLimitError):
            lim.try_acquire(-2, 0)


class TestCircuitBreaker(unittest.TestCase):
    def test_07_invalid_breaker_config(self):
        with self.assertRaises(BreakerError):
            CircuitBreaker(0, 1000, 500)
        with self.assertRaises(BreakerError):
            CircuitBreaker(3, 0, 500)
        with self.assertRaises(BreakerError):
            CircuitBreaker(3, 1000, 0)

    def test_08_closed_to_open_on_threshold(self):
        cb = CircuitBreaker(failure_threshold=3, window_ms=1000, recovery_ms=500)
        self.assertEqual(cb.record_failure(100), BreakerState.CLOSED)
        self.assertEqual(cb.record_failure(200), BreakerState.CLOSED)
        self.assertEqual(cb.record_failure(300), BreakerState.OPEN)
        self.assertFalse(cb.try_acquire(400))

    def test_09_sliding_window_prunes_old_failures(self):
        cb = CircuitBreaker(failure_threshold=3, window_ms=1000, recovery_ms=500)
        cb.record_failure(100)
        cb.record_failure(200)
        # At t=1150, ts=100 is outside [150, 1150]
        self.assertEqual(cb.record_failure(1150), BreakerState.CLOSED)
        self.assertEqual(cb.failure_count(1150), 2)

    def test_10_open_to_half_open_exact_recovery_boundary(self):
        cb = CircuitBreaker(failure_threshold=2, window_ms=1000, recovery_ms=500)
        cb.record_failure(100)
        cb.record_failure(200)  # opens at 200
        self.assertEqual(cb.state(699), BreakerState.OPEN)
        self.assertEqual(cb.state(700), BreakerState.HALF_OPEN)
        self.assertTrue(cb.try_acquire(700))

    def test_11_half_open_sequential_successes_close_breaker(self):
        cb = CircuitBreaker(failure_threshold=1, window_ms=1000, recovery_ms=500, half_open_max_calls=2)
        cb.record_failure(100)  # opens at 100
        self.assertTrue(cb.try_acquire(600))
        self.assertEqual(cb.record_success(610), BreakerState.HALF_OPEN)
        # Slot was freed on success, so 2nd probe call can acquire & close the breaker
        self.assertTrue(cb.try_acquire(620))
        self.assertEqual(cb.record_success(630), BreakerState.CLOSED)

    def test_12_half_open_concurrency_cap_enforced(self):
        cb = CircuitBreaker(failure_threshold=1, window_ms=1000, recovery_ms=500, half_open_max_calls=2)
        cb.record_failure(100)
        self.assertTrue(cb.try_acquire(600))
        self.assertTrue(cb.try_acquire(600))
        self.assertFalse(cb.try_acquire(600))  # 3rd concurrent call blocked
        cb.record_success(610)
        self.assertTrue(cb.try_acquire(620))   # 1 slot freed!

    def test_13_half_open_failure_reopens_and_resets_counters(self):
        cb = CircuitBreaker(failure_threshold=1, window_ms=1000, recovery_ms=500, half_open_max_calls=2)
        cb.record_failure(100)
        self.assertTrue(cb.try_acquire(600))
        cb.record_success(610)
        self.assertTrue(cb.try_acquire(620))
        self.assertEqual(cb.record_failure(630), BreakerState.OPEN)
        self.assertEqual(cb._half_open_in_flight, 0)
        self.assertEqual(cb._half_open_successes, 0)
        # Must wait full recovery_ms from 630 -> 1130
        self.assertEqual(cb.state(1129), BreakerState.OPEN)
        self.assertEqual(cb.state(1130), BreakerState.HALF_OPEN)


class TestResilientDispatcher(unittest.TestCase):
    def test_14_exponential_backoff_and_cap(self):
        d = ResilientDispatcher(
            TokenBucketLimiter(10, 10),
            CircuitBreaker(3, 1000, 500),
            base_backoff_ms=100,
            max_backoff_ms=500,
        )
        self.assertEqual(d.compute_backoff_ms(1), 100)
        self.assertEqual(d.compute_backoff_ms(2), 200)
        self.assertEqual(d.compute_backoff_ms(3), 400)
        self.assertEqual(d.compute_backoff_ms(4), 500)
        self.assertEqual(d.compute_backoff_ms(10), 500)
        with self.assertRaises(ValueError):
            d.compute_backoff_ms(0)

    def test_15_open_circuit_does_not_waste_rate_limit_tokens(self):
        lim = TokenBucketLimiter(capacity=3, refill_per_sec=0.1, start_ms=0)
        cb = CircuitBreaker(failure_threshold=1, window_ms=1000, recovery_ms=500)
        d = ResilientDispatcher(lim, cb)

        ok, _ = d.dispatch(lambda: (_ for _ in ()).throw(RuntimeError("boom")), now_ms=0)
        self.assertFalse(ok)
        self.assertAlmostEqual(lim.available(0), 2.0, places=5)

        # Circuit is now OPEN: rejected calls MUST NOT burn remaining 2 tokens!
        for t in (10, 20, 30, 40):
            with self.assertRaises(DispatchRejectedError) as ctx:
                d.dispatch(lambda: "should_not_run", now_ms=t)
            self.assertEqual(ctx.exception.reason, "circuit_open")

        self.assertGreaterEqual(lim.available(40), 2.0)
        self.assertEqual(d.stats["circuit_open"], 4)
        self.assertEqual(d.stats["rate_limited"], 0)

    def test_16_rate_limit_rejection_does_not_trip_breaker(self):
        lim = TokenBucketLimiter(capacity=1, refill_per_sec=0.1, start_ms=0)
        cb = CircuitBreaker(failure_threshold=1, window_ms=1000, recovery_ms=500)
        d = ResilientDispatcher(lim, cb)

        ok, val = d.dispatch(lambda: "ok", now_ms=0)
        self.assertTrue(ok)
        self.assertEqual(val, "ok")

        with self.assertRaises(DispatchRejectedError) as ctx:
            d.dispatch(lambda: "ok", now_ms=10)
        self.assertEqual(ctx.exception.reason, "rate_limited")
        self.assertEqual(cb.state(10), BreakerState.CLOSED)

    def test_17_end_to_end_recovery_flow(self):
        lim = TokenBucketLimiter(capacity=10, refill_per_sec=5.0, start_ms=0)
        cb = CircuitBreaker(failure_threshold=2, window_ms=1000, recovery_ms=500, half_open_max_calls=2)
        d = ResilientDispatcher(lim, cb)

        # 2 failures open breaker at t=200
        d.dispatch(lambda: (_ for _ in ()).throw(RuntimeError("e1")), now_ms=100)
        d.dispatch(lambda: (_ for _ in ()).throw(RuntimeError("e2")), now_ms=200)
        self.assertEqual(cb.state(200), BreakerState.OPEN)

        # Rejected before recovery boundary
        with self.assertRaises(DispatchRejectedError):
            d.dispatch(lambda: "x", now_ms=699)

        # At exact recovery boundary t=700, 2 successful probes close the breaker
        ok1, v1 = d.dispatch(lambda: "p1", now_ms=700)
        ok2, v2 = d.dispatch(lambda: "p2", now_ms=710)
        self.assertTrue(ok1 and ok2)
        self.assertEqual((v1, v2), ("p1", "p2"))
        self.assertEqual(cb.state(710), BreakerState.CLOSED)

    def test_18_stats_accounting(self):
        lim = TokenBucketLimiter(capacity=2, refill_per_sec=1.0, start_ms=0)
        cb = CircuitBreaker(failure_threshold=5, window_ms=1000, recovery_ms=500)
        d = ResilientDispatcher(lim, cb)
        d.dispatch(lambda: 1, now_ms=0)
        d.dispatch(lambda: (_ for _ in ()).throw(ValueError("bad")), now_ms=0)
        with self.assertRaises(DispatchRejectedError):
            d.dispatch(lambda: 3, now_ms=0)
        self.assertEqual(d.stats, {"ok": 1, "failed": 1, "rate_limited": 1, "circuit_open": 0})


if __name__ == "__main__":
    unittest.main()
