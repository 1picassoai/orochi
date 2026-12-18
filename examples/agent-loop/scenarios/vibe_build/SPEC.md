# Greenfield Vibe-Coding Spec: `ttl_cache.py`

Build a self-contained, zero-dependency Python module `ttl_cache.py` implementing a deterministic LRU + TTL Cache (`LRUTTLCache`).

## Public Contract

```python
class CacheConfigError(ValueError):
    pass

class LRUTTLCache:
    def __init__(self, capacity: int, default_ttl_ms: int, on_evict=None):
        ...
```

### Requirements
1. **Validation:** Raise `CacheConfigError` if `capacity <= 0` or `default_ttl_ms <= 0` (or non-int).
2. **`put(key, value, now_ms: int, ttl_ms: int | None = None) -> None`:**
   - Validate `ttl_ms` if provided (`<= 0` raises `CacheConfigError`).
   - First purge/expire entries whose `expires_at <= now_ms` (calling `on_evict(k, v, "expired")` and incrementing `expirations`).
   - If `key` already exists (and is not expired), update its value, reset its `expires_at = now_ms + effective_ttl`, and move it to most-recently-used (MRU).
   - If inserting a new key when `len == capacity`, evict the least-recently-used (LRU) key, call `on_evict(k, v, "lru")` if provided, and increment `evictions`.
3. **`get(key, now_ms: int, default=None)`:**
   - If `key` is missing, increment `misses` and return `default`.
   - If `key` is expired (`expires_at <= now_ms`), remove it, call `on_evict(key, val, "expired")`, increment `expirations` AND `misses`, and return `default`.
   - Otherwise move `key` to MRU, increment `hits`, and return the value.
4. **`delete(key) -> bool`:** Remove key if present (no `on_evict` callback); return `True` if removed else `False`.
5. **`purge_expired(now_ms: int) -> int`:** Remove all entries with `expires_at <= now_ms` (firing `on_evict(k, v, "expired")` and incrementing `expirations`), returning the number of purged items.
6. **`size(now_ms: int) -> int`:** Purge expired entries at `now_ms` and return the count of live entries.
7. **`stats() -> dict`:** Return a copy of `{"hits": int, "misses": int, "evictions": int, "expirations": int}`.

Run `test_ttl_cache.py` to verify all 14 tests pass.
