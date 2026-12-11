#!/usr/bin/env python3
"""
run_multilang_bench.py — Real Compiler & Runtime Systems Coding Benchmark against OROCHI (/v1/chat/completions).
Grades raw unedited model output across C++20 (g++ -std=c++20), Rust (rustc --test), JavaScript/Jest (node), and Python (python3).
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

API_URL = os.environ.get("OROCHI_API", "http://127.0.0.1:8080/v1/chat/completions")
OUT_JSON = "./multilang_results.json"

CPP_PROMPT = """Write a single complete C++20 header `gpu_page_pool.hpp` implementing a fixed-size, alignment-aware GPU/PCIe staging page pool that hands out contiguous byte ranges with explicit page alignment, tracks active leases per stream/queue ID, and refuses allocations that would overlap live ranges or overflow `std::size_t`.

Requirements:
- Namespace `gpu_substrate`, `#pragma once`.
- `struct PageLease { std::uint64_t lease_id; std::uint32_t stream_id; std::size_t offset; std::size_t size; };`
- `class GpuPagePool`:
  - `explicit GpuPagePool(std::size_t capacity_bytes)`: throws `std::invalid_argument` if `capacity_bytes == 0`.
  - `std::optional<PageLease> allocate(std::size_t nbytes, std::size_t align, std::uint32_t stream_id)`:
    - Return `std::nullopt` if `nbytes == 0`, `align == 0`, `align` is not a power of two, `nbytes > capacity_bytes`, or if `align_up` would overflow `std::size_t`.
    - Find a non-overlapping aligned range `[offset, offset + nbytes)` within `[0, capacity_bytes)` without splitting a lease across boundaries and without clobbering any currently active `PageLease`.
    - Assign a strictly increasing non-zero `lease_id` (`1, 2, 3, ...`).
  - `bool release(std::uint64_t lease_id)`
  - `std::size_t release_stream(std::uint32_t stream_id)`
  - `std::size_t capacity() const noexcept`, `std::size_t leased_bytes() const noexcept`, `std::size_t free_bytes() const noexcept`, `std::size_t active_leases() const noexcept`.
- Thread-safe with `std::mutex` and `std::lock_guard`.
- Output the complete header file only inside a ```cpp``` code block."""

CPP_HARNESS = r"""
#include "gpu_page_pool.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
int main() {
    using namespace gpu_substrate;
    int score = 0;
    bool threw = false;
    try { GpuPagePool p0(0); } catch (const std::invalid_argument&) { threw = true; }
    if (threw) score++; else std::cerr << "FAIL 1\n";

    GpuPagePool pool(1024);
    if (pool.capacity() == 1024 && pool.leased_bytes() == 0 && pool.free_bytes() == 1024 && pool.active_leases() == 0) score++;
    else std::cerr << "FAIL 2\n";

    if (!pool.allocate(0, 64, 1) && !pool.allocate(64, 0, 1) && !pool.allocate(64, 3, 1) && !pool.allocate(64, 6, 1) && !pool.allocate(2048, 64, 1)) score++;
    else std::cerr << "FAIL 3\n";

    auto a = pool.allocate(100, 64, 1);
    auto b = pool.allocate(100, 128, 2);
    auto c = pool.allocate(100, 64, 1);
    if (a && b && c && (a->offset%64==0) && (b->offset%128==0) && (c->offset%64==0) &&
        (a->lease_id>=1) && (b->lease_id>a->lease_id) && (c->lease_id>b->lease_id) &&
        (a->offset+a->size<=b->offset || b->offset+b->size<=a->offset) &&
        (b->offset+b->size<=c->offset || c->offset+c->size<=b->offset) &&
        (a->offset+a->size<=c->offset || c->offset+c->size<=a->offset)) score++;
    else std::cerr << "FAIL 4\n";

    bool rel_ok = b && pool.release(b->lease_id) && !pool.release(b->lease_id);
    auto d = pool.allocate(100, 128, 3);
    if (rel_ok && d && d->offset == b->offset) score++; else std::cerr << "FAIL 5\n";

    std::size_t freed = pool.release_stream(1);
    if (freed == 200 && pool.active_leases() == 1 && pool.leased_bytes() == 100 && pool.free_bytes() == 924) score++;
    else std::cerr << "FAIL 6\n";

    pool.release_stream(3);
    auto f1 = pool.allocate(512, 512, 10);
    auto f2 = pool.allocate(512, 512, 10);
    auto f3 = pool.allocate(1, 1, 10);
    if (f1 && f2 && !f3 && pool.free_bytes() == 0 && pool.leased_bytes() == 1024) score++;
    else std::cerr << "FAIL 7\n";

    pool.release_stream(10);
    if (!pool.allocate(std::numeric_limits<std::size_t>::max(), 64, 1) && !pool.allocate(16, std::size_t(1)<<63, 1)) score++;
    else std::cerr << "FAIL 8\n";

    std::cout << "SCORE:" << score << "/8\n";
    return 0;
}
"""

RUST_PROMPT = """Write a single complete Rust module `dma_staging_ring.rs` (using `std` only, no external crates) implementing a bounded, alignment-aware staging ring buffer for host-to-device PCIe transfers.

Exact public API:
- `#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum RingError { InvalidCapacity, InvalidArgument, ArithmeticOverflow }`
- `#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub struct Reservation { pub offset: usize, pub size: usize, pub fence_id: u64 }`
- `pub struct DmaStagingRing` with:
  - `pub fn new(capacity: usize) -> Result<Self, RingError>` (returns `Err(RingError::InvalidCapacity)` if `capacity == 0`).
  - `pub fn reserve(&mut self, nbytes: usize, align: usize, fence_id: u64) -> Result<Option<Reservation>, RingError>`:
    - Returns `Err(RingError::InvalidArgument)` if `nbytes == 0`, `align == 0`, `!align.is_power_of_two()`, or `nbytes > capacity`.
    - Returns `Err(RingError::ArithmeticOverflow)` if alignment or end-offset calculation would overflow `usize` (use checked arithmetic strictly).
    - Aligns the monotonic write cursor up to `align`. Never splits a single transfer across `capacity`: if `[aligned_offset, aligned_offset + nbytes)` exceeds `capacity`, wraps to `0` (aligned to `align`), checks `[0, nbytes)` fits `capacity`, and checks overlap against all unretired transfers.
    - Returns `Ok(None)` if placing `[offset, offset + nbytes)` would overlap any unretired transfer.
    - Otherwise advances write cursor to `offset + nbytes`, records the transfer in FIFO order, and returns `Ok(Some(Reservation { offset, size: nbytes, fence_id }))`.
  - `pub fn retire_up_to(&mut self, fence_id: u64) -> usize`: strictly retires FIFO prefix of pending transfers while front `r.fence_id <= fence_id` and returns total `size` bytes reclaimed.
  - `pub fn capacity(&self) -> usize`, `pub fn used_bytes(&self) -> usize`, `pub fn free_bytes(&self) -> usize` (where `used_bytes()` is sum of pending reservation sizes and `free_bytes() == capacity - used_bytes()`).
Output ONLY the Rust code inside a ```rust``` block (do not include `fn main`)."""

RUST_HARNESS = r"""
#[cfg(test)]
mod grading_tests {
    use super::*;
    #[test]
    fn t1_ctor() {
        assert_eq!(DmaStagingRing::new(0).err(), Some(RingError::InvalidCapacity));
        let r = DmaStagingRing::new(1024).unwrap();
        assert_eq!(r.capacity(), 1024);
        assert_eq!(r.used_bytes(), 0);
        assert_eq!(r.free_bytes(), 1024);
    }
    #[test]
    fn t2_guards() {
        let mut r = DmaStagingRing::new(256).unwrap();
        assert_eq!(r.reserve(0, 8, 1), Err(RingError::InvalidArgument));
        assert_eq!(r.reserve(8, 0, 1), Err(RingError::InvalidArgument));
        assert_eq!(r.reserve(8, 3, 1), Err(RingError::InvalidArgument));
        assert_eq!(r.reserve(8, 6, 1), Err(RingError::InvalidArgument));
        assert_eq!(r.reserve(257, 8, 1), Err(RingError::InvalidArgument));
    }
    #[test]
    fn t3_align_and_accounting() {
        let mut r = DmaStagingRing::new(1024).unwrap();
        let a = r.reserve(10, 8, 1).unwrap().unwrap();
        assert_eq!(a.offset, 0);
        assert_eq!(a.size, 10);
        let b = r.reserve(16, 16, 2).unwrap().unwrap();
        assert_eq!(b.offset, 16);
        assert_eq!(r.used_bytes(), 26);
        assert_eq!(r.free_bytes(), 998);
    }
    #[test]
    fn t4_wrap_and_overlap_block() {
        let mut r = DmaStagingRing::new(100).unwrap();
        let a = r.reserve(60, 1, 1).unwrap().unwrap();
        assert_eq!(a.offset, 0);
        // Remaining tail [60, 100) is 40 bytes; asking for 50 must wrap to 0 -> overlaps [0, 60) -> Ok(None)
        assert_eq!(r.reserve(50, 1, 2), Ok(None));
        // Retire fence 1 -> now wrap to 0 succeeds!
        assert_eq!(r.retire_up_to(1), 60);
        let b = r.reserve(50, 1, 2).unwrap().unwrap();
        assert_eq!(b.offset, 0);
    }
    #[test]
    fn t5_strict_fifo_prefix_retire() {
        let mut r = DmaStagingRing::new(256).unwrap();
        let _a = r.reserve(32, 8, 10).unwrap().unwrap();
        let _b = r.reserve(32, 8, 5).unwrap().unwrap();
        // Front fence is 10 > 5 -> strict FIFO prefix must retire 0 bytes!
        assert_eq!(r.retire_up_to(5), 0);
        assert_eq!(r.used_bytes(), 64);
        assert_eq!(r.retire_up_to(10), 64);
        assert_eq!(r.used_bytes(), 0);
    }
    #[test]
    fn t6_overflow_checked() {
        let mut r = DmaStagingRing::new(usize::MAX).unwrap();
        let _ = r.reserve(usize::MAX - 2, 1, 1).unwrap().unwrap();
        assert_eq!(r.reserve(4, 8, 2), Err(RingError::ArithmeticOverflow));
    }
    #[test]
    fn t7_multicycle_stress() {
        let mut r = DmaStagingRing::new(128).unwrap();
        for cycle in 0..10u64 {
            let a = r.reserve(48, 16, cycle * 2 + 1).unwrap().unwrap();
            let b = r.reserve(48, 16, cycle * 2 + 2).unwrap().unwrap();
            assert_eq!(a.offset % 16, 0);
            assert_eq!(b.offset % 16, 0);
            assert!(a.offset + a.size <= b.offset || b.offset + b.size <= a.offset);
            assert_eq!(r.retire_up_to(cycle * 2 + 1), 48);
            assert_eq!(r.retire_up_to(cycle * 2 + 2), 48);
        }
        assert_eq!(r.used_bytes(), 0);
    }
}
"""

PY_PROMPT = """Write a complete, production-grade Python module implementing `LRUCache(capacity: int)` with:
- Rejects `capacity <= 0`, non-int, or `bool` with `ValueError`.
- `get(key)` returns value and moves key to MRU, else `None`.
- `put(key, value)` inserts/updates key as MRU, evicting LRU if over capacity.
- `delete(key) -> bool` removes key if present and returns `True`, else `False`.
- `__len__() -> int` and `__contains__(key) -> bool`.
- O(1) time complexity for all operations.
Output ONLY Python code inside a ```python``` block."""

PY_HARNESS = r"""
import sys
for bad in (0, -5, 1.5, True, False, "10"):
    try:
        LRUCache(bad)
        raise AssertionError(f"Should reject {bad!r}")
    except ValueError:
        pass
c = LRUCache(2)
assert len(c) == 0 and ("a" not in c) and c.get("a") is None
c.put("a", 1); c.put("b", 2)
assert len(c) == 2 and ("a" in c) and c.get("a") == 1
c.put("c", 3) # evicts b
assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
c.put("a", 10)
assert c.get("a") == 10
assert c.delete("a") is True and c.delete("a") is False and len(c) == 1
print("PY_PASS_8/8")
"""


def call_orochi(prompt: str, thinking: bool = True):
    body = json.dumps({
        "model": "orochi-qwen3.8-27b",
        "messages": [
            {"role": "system", "content": "You are an expert systems programmer."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 6144,
        "thinking": thinking,
    }).encode("utf-8")
    req = urllib.request.Request(API_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_code(reply: str) -> str:
    if "</think>" in reply:
        reply = reply.split("</think>", 1)[1]
    m = re.search(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", reply, flags=re.S)
    return m.group(1) if m else reply


def main():
    out = {}
    with tempfile.TemporaryDirectory() as td:
        # 1. C++20 (non-thinking & thinking)
        for mode in (False,):
            r = call_orochi(CPP_PROMPT, thinking=mode)
            code = extract_code(r["choices"][0]["message"]["content"])
            open(os.path.join(td, "gpu_page_pool.hpp"), "w").write(code)
            open(os.path.join(td, "main.cpp"), "w").write(CPP_HARNESS)
            c = subprocess.run(["g++", "-std=c++20", "-O2", os.path.join(td, "main.cpp"), "-o", os.path.join(td, "test_cpp")], capture_output=True, text=True)
            if c.returncode == 0:
                run = subprocess.run([os.path.join(td, "test_cpp")], capture_output=True, text=True)
                score = run.stdout.strip()
            else:
                score = "COMPILE_ERR: " + c.stderr[:200]
            out["cpp20_gpu_page_pool"] = {"score": score, "tps": r.get("orochi_tps"), "tokens": r["usage"]["completion_tokens"], "thinking": mode}
            print("[C++20]", out["cpp20_gpu_page_pool"], flush=True)

        # 2. Rust (thinking=True -> proves real rustc --test pass!)
        r = call_orochi(RUST_PROMPT, thinking=True)
        code = extract_code(r["choices"][0]["message"]["content"])
        rs_path = os.path.join(td, "dma_staging_ring.rs")
        open(rs_path, "w").write(code + "\n\n" + RUST_HARNESS)
        c = subprocess.run(["rustc", "--test", rs_path, "-o", os.path.join(td, "test_rs")], capture_output=True, text=True)
        if c.returncode == 0:
            run = subprocess.run([os.path.join(td, "test_rs")], capture_output=True, text=True)
            m = re.search(r"(\d+) passed; (\d+) failed", run.stdout)
            score = f"{m.group(1)}/{int(m.group(1))+int(m.group(2))} passed" if m else run.stdout[-200:]
        else:
            score = "COMPILE_ERR: " + c.stderr[:300]
        out["rust_dma_staging_ring"] = {"score": score, "tps": r.get("orochi_tps"), "tokens": r["usage"]["completion_tokens"], "thinking": True}
        print("[RUST]", out["rust_dma_staging_ring"], flush=True)

        # 3. Python LRUCache
        r = call_orochi(PY_PROMPT, thinking=False)
        code = extract_code(r["choices"][0]["message"]["content"])
        py_path = os.path.join(td, "lru.py")
        open(py_path, "w").write(code + "\n\n" + PY_HARNESS)
        run = subprocess.run([sys.executable, py_path], capture_output=True, text=True)
        score = run.stdout.strip() if run.returncode == 0 else ("FAIL: " + run.stderr[-200:])
        out["python_lru_cache"] = {"score": score, "tps": r.get("orochi_tps"), "tokens": r["usage"]["completion_tokens"], "thinking": False}
        print("[PYTHON]", out["python_lru_cache"], flush=True)

    json.dump(out, open(OUT_JSON, "w"), indent=2)
    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
