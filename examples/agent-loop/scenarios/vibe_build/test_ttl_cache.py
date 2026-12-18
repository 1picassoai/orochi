"""14 deterministic verification tests for greenfield vibe-coded ttl_cache.py."""

import unittest
from ttl_cache import LRUTTLCache, CacheConfigError


class TestLRUTTLCache(unittest.TestCase):
    def test_01_invalid_config(self):
        with self.assertRaises(CacheConfigError):
            LRUTTLCache(0, 1000)
        with self.assertRaises(CacheConfigError):
            LRUTTLCache(5, 0)
        with self.assertRaises(CacheConfigError):
            LRUTTLCache(-1, 500)

    def test_02_basic_put_get_and_default(self):
        c = LRUTTLCache(3, 1000)
        c.put("a", 1, now_ms=0)
        self.assertEqual(c.get("a", now_ms=500), 1)
        self.assertIsNone(c.get("missing", now_ms=500))
        self.assertEqual(c.get("missing", now_ms=500, default=-1), -1)

    def test_03_exact_ttl_expiration_boundary(self):
        events = []
        c = LRUTTLCache(3, 1000, on_evict=lambda k, v, r: events.append((k, v, r)))
        c.put("a", 10, now_ms=100)
        self.assertEqual(c.get("a", now_ms=1099), 10)
        self.assertIsNone(c.get("a", now_ms=1100))
        self.assertEqual(events, [("a", 10, "expired")])
        self.assertEqual(c.stats()["expirations"], 1)
        self.assertEqual(c.stats()["misses"], 1)

    def test_04_per_key_ttl_override(self):
        c = LRUTTLCache(3, 1000)
        c.put("short", "s", now_ms=0, ttl_ms=200)
        c.put("long", "l", now_ms=0, ttl_ms=5000)
        self.assertIsNone(c.get("short", now_ms=200))
        self.assertEqual(c.get("long", now_ms=2000), "l")

    def test_05_invalid_per_key_ttl(self):
        c = LRUTTLCache(3, 1000)
        with self.assertRaises(CacheConfigError):
            c.put("x", 1, now_ms=0, ttl_ms=0)
        with self.assertRaises(CacheConfigError):
            c.put("x", 1, now_ms=0, ttl_ms=-50)

    def test_06_lru_eviction_order(self):
        events = []
        c = LRUTTLCache(2, 10_000, on_evict=lambda k, v, r: events.append((k, v, r)))
        c.put("a", 1, now_ms=0)
        c.put("b", 2, now_ms=10)
        c.put("c", 3, now_ms=20)
        self.assertIsNone(c.get("a", now_ms=25))
        self.assertEqual(c.get("b", now_ms=25), 2)
        self.assertEqual(c.get("c", now_ms=25), 3)
        self.assertEqual(events, [("a", 1, "lru")])

    def test_07_get_refreshes_lru_order(self):
        c = LRUTTLCache(2, 10_000)
        c.put("a", 1, now_ms=0)
        c.put("b", 2, now_ms=10)
        self.assertEqual(c.get("a", now_ms=20), 1)  # 'a' is now MRU, 'b' is LRU
        c.put("c", 3, now_ms=30)
        self.assertIsNone(c.get("b", now_ms=35))
        self.assertEqual(c.get("a", now_ms=35), 1)
        self.assertEqual(c.get("c", now_ms=35), 3)

    def test_08_put_update_refreshes_lru_and_ttl(self):
        c = LRUTTLCache(2, 500)
        c.put("a", 1, now_ms=0)
        c.put("b", 2, now_ms=100)
        c.put("a", 99, now_ms=400)  # refreshes 'a' TTL to 900 and makes it MRU
        c.put("c", 3, now_ms=450)   # should evict 'b', NOT 'a'
        self.assertIsNone(c.get("b", now_ms=460))
        self.assertEqual(c.get("a", now_ms=850), 99)

    def test_09_expired_entries_purged_before_lru_eviction(self):
        events = []
        c = LRUTTLCache(2, 500, on_evict=lambda k, v, r: events.append((k, v, r)))
        c.put("a", 1, now_ms=0, ttl_ms=100)
        c.put("b", 2, now_ms=0, ttl_ms=1000)
        c.put("c", 3, now_ms=150)  # 'a' expired -> should expire 'a', NOT lru-evict 'b'!
        self.assertEqual(c.get("b", now_ms=160), 2)
        self.assertEqual(c.get("c", now_ms=160), 3)
        self.assertEqual(events, [("a", 1, "expired")])
        self.assertEqual(c.stats()["evictions"], 0)
        self.assertEqual(c.stats()["expirations"], 1)

    def test_10_delete_does_not_trigger_on_evict(self):
        events = []
        c = LRUTTLCache(3, 1000, on_evict=lambda k, v, r: events.append((k, v, r)))
        c.put("a", 1, now_ms=0)
        self.assertTrue(c.delete("a"))
        self.assertFalse(c.delete("a"))
        self.assertEqual(events, [])
        self.assertEqual(c.size(now_ms=0), 0)

    def test_11_purge_expired_returns_count(self):
        events = []
        c = LRUTTLCache(5, 1000, on_evict=lambda k, v, r: events.append((k, v, r)))
        c.put("a", 1, now_ms=0, ttl_ms=100)
        c.put("b", 2, now_ms=0, ttl_ms=200)
        c.put("c", 3, now_ms=0, ttl_ms=1000)
        self.assertEqual(c.purge_expired(now_ms=250), 2)
        self.assertEqual(c.size(now_ms=250), 1)
        self.assertEqual(len(events), 2)

    def test_12_size_purges_expired(self):
        c = LRUTTLCache(3, 200)
        c.put("a", 1, now_ms=0)
        c.put("b", 2, now_ms=100)
        self.assertEqual(c.size(now_ms=150), 2)
        self.assertEqual(c.size(now_ms=250), 1)
        self.assertEqual(c.size(now_ms=350), 0)

    def test_13_stats_returns_copy(self):
        c = LRUTTLCache(2, 1000)
        c.put("a", 1, now_ms=0)
        c.get("a", now_ms=10)
        s = c.stats()
        s["hits"] = 999
        self.assertEqual(c.stats()["hits"], 1)

    def test_14_stress_deterministic_workload(self):
        c = LRUTTLCache(10, 500)
        for i in range(100):
            c.put(f"k{i % 20}", i, now_ms=i * 30, ttl_ms=300)
            if i % 3 == 0:
                c.get(f"k{(i - 2) % 20}", now_ms=i * 30 + 5)
        self.assertLessEqual(c.size(now_ms=3000), 10)
        st = c.stats()
        self.assertGreater(st["hits"], 0)
        self.assertGreater(st["evictions"] + st["expirations"], 0)


if __name__ == "__main__":
    unittest.main()
