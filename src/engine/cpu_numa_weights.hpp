#pragma once
// cpu_numa_weights.hpp — Dual-Socket NUMA-Local First-Touch Weight Materializer (OROCHI-CPU)
//
// Eliminates cross-socket xGMI / UPI interconnect traffic and minor page-fault contention
// on dual-socket servers (e.g. 2x AMD EPYC) by copying read-only weight slices into
// 4 KiB-page-aligned anonymous memory using the EXACT SAME pinned `CpuPool` threads that
// execute GEMV / MoE inference:
//   - Socket 0 threads (`tid < nt/2`) first-touch `[0 .. N/2)` -> physical pages on NUMA Node 0.
//   - Socket 1 threads (`tid >= nt/2`) first-touch `[N/2 .. N)` -> physical pages on NUMA Node 1.
//   - 4 KiB pages (explicitly `MADV_NOHUGEPAGE` on Linux) prevent 2 MiB THP split bleed across
//     the socket boundary and between adjacent experts.
//   - `materialize_all()` packs all dense matrices and 3D MoE expert banks into a SINGLE
//     anonymous `mmap` region (1 VMA) in a SINGLE `CpuPool` parallel pass.
//   - Automatically disabled (0 bytes overhead) on macOS, Windows, single-socket hosts,
//     `< 32` thread pools, or when `MemAvailable` lacks sufficient safety headroom.
//
// Level 1 header: includes ONLY Level 0 `cpu_pool.hpp` + standard/OS headers.
// Rule 5 compliant: zero `std::getenv()` calls; `OROCHI_NUMA_LOCAL` override flows in via DI.
// Pure C++17, `-fno-rtti`, zero virtual dispatch, `-Wall -Wextra -Werror` clean.

#include "cpu_pool.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif
#endif

namespace orochi::cpu_moe {

enum class NumaLocalOverride : int8_t {
    AUTO      = -1, // Enable only on Linux dual-socket >=32T with sufficient MemAvailable
    FORCE_OFF =  0, // OROCHI_NUMA_LOCAL=0
    FORCE_ON  =  1, // OROCHI_NUMA_LOCAL=1
};

// Descriptor for batching dense 2D matrices `[n_rows, K]` into a single VMA.
struct NumaRowSplitTask {
    const uint8_t*  src       = nullptr;
    int             n_rows    = 0;
    size_t          row_bytes = 0;
    const uint8_t** dst_out   = nullptr; // Updated atomically only if allocation succeeds
};

// Descriptor for batching 3D MoE expert banks `[n_experts, n_rows, K]` into a single VMA.
struct NumaExpertBankTask {
    const uint8_t*  src_base           = nullptr;
    int             n_experts          = 0;
    int             n_rows             = 0;
    size_t          row_bytes          = 0;
    size_t          exp_bytes          = 0; // Source stride per expert (0 => n_rows * row_bytes)
    const uint8_t** dst_out            = nullptr; // Updated atomically only if allocation succeeds
    size_t*         exp_stride_out     = nullptr; // Optional; when non-null, rounds expert stride up to 4 KiB
    bool            compact_dst_stride = false;   // When true, pack only payload_bytes (drops fused-source interleave stride)
};

class NumaWeightArena {
public:
    static constexpr size_t   kPageSizeBytes     = 4096ULL;
    static constexpr int      kMinAutoThreads    = 32;
    static constexpr int      kMinAutoSockets    = 2;
    static constexpr uint64_t kRamHeadroomFloor  = 16ULL << 30; // 16 GiB safety margin

    NumaWeightArena() = default;
    ~NumaWeightArena() { clear(); }

    NumaWeightArena(const NumaWeightArena&) = delete;
    NumaWeightArena& operator=(const NumaWeightArena&) = delete;

    NumaWeightArena(NumaWeightArena&& other) noexcept
        : regions_(std::move(other.regions_)),
          total_allocated_bytes_(other.total_allocated_bytes_) {
        other.regions_.clear();
        other.total_allocated_bytes_ = 0;
    }

    NumaWeightArena& operator=(NumaWeightArena&& other) noexcept {
        if (this != &other) {
            clear();
            regions_ = std::move(other.regions_);
            total_allocated_bytes_ = other.total_allocated_bytes_;
            other.regions_.clear();
            other.total_allocated_bytes_ = 0;
        }
        return *this;
    }

    // Release all owned anonymous mappings.
    void clear() noexcept {
        for (const auto& r : regions_) {
            if (r.ptr && r.size > 0) {
                os_free_anon(r.ptr, r.size);
            }
        }
        regions_.clear();
        total_allocated_bytes_ = 0;
    }

    size_t total_allocated_bytes() const noexcept { return total_allocated_bytes_; }
    size_t region_count() const noexcept { return regions_.size(); }
    bool   empty() const noexcept { return regions_.empty(); }

    // Round `n` up to a 4 KiB page boundary (returns 0 on overflow).
    static inline size_t align_up_4k(size_t n) noexcept {
        constexpr size_t kMask = kPageSizeBytes - 1ULL;
        if (n > (std::numeric_limits<size_t>::max)() - kMask) return 0;
        return (n + kMask) & ~kMask;
    }

    // Parse an injected `OROCHI_NUMA_LOCAL` override string (Rule 5 DI boundary).
    static NumaLocalOverride parse_override(const char* env_val) noexcept {
        if (!env_val || env_val[0] == '\0') return NumaLocalOverride::AUTO;
        std::string v(env_val);
        size_t b = 0;
        while (b < v.size() && std::isspace(static_cast<unsigned char>(v[b]))) ++b;
        size_t e = v.size();
        while (e > b && std::isspace(static_cast<unsigned char>(v[e - 1]))) --e;
        v = v.substr(b, e - b);
        for (char& c : v) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        if (v.empty() || v == "auto") return NumaLocalOverride::AUTO;
        if (v == "0" || v == "false" || v == "off" || v == "no" || v == "disabled") {
            return NumaLocalOverride::FORCE_OFF;
        }
        if (v == "1" || v == "true" || v == "on" || v == "yes" || v == "enabled") {
            return NumaLocalOverride::FORCE_ON;
        }
        return NumaLocalOverride::AUTO;
    }

    // Required `MemAvailable` bytes before auto-enabling:
    //   `total_model_bytes + (total_model_bytes / 4) + 16 GiB`
    // Saturates to UINT64_MAX on overflow so absurd inputs always fail closed.
    static inline uint64_t required_available_bytes(size_t total_model_bytes) noexcept {
        const uint64_t m = static_cast<uint64_t>(total_model_bytes);
        const uint64_t quarter = m / 4ULL;
        const uint64_t kMax = (std::numeric_limits<uint64_t>::max)();
        if (m > kMax - quarter) return kMax;
        const uint64_t with_q = m + quarter;
        if (with_q > kMax - kRamHeadroomFloor) return kMax;
        return with_q + kRamHeadroomFloor;
    }

    // Count distinct physical sockets from parsed `/proc/cpuinfo` entries.
    static int count_distinct_sockets(const std::vector<CpuTopologyEntry>& entries) {
        if (entries.empty()) return 0;
        std::vector<int> sockets;
        sockets.reserve(8);
        for (const auto& e : entries) {
            if (e.socket_id < 0) continue;
            if (std::find(sockets.begin(), sockets.end(), e.socket_id) == sockets.end()) {
                sockets.push_back(e.socket_id);
            }
        }
        return static_cast<int>(sockets.size());
    }

    // Pure helper: count distinct physical sockets from raw `/proc/cpuinfo` text.
    static int count_linux_cpuinfo_sockets(const std::string& cpuinfo_content) {
        return count_distinct_sockets(CpuPool::parse_linux_cpuinfo_topology(cpuinfo_content));
    }

    // Pure helper: parse `MemAvailable: <N> kB` from raw `/proc/meminfo` text (returns 0 if missing).
    static uint64_t parse_linux_meminfo_available_bytes(const std::string& meminfo_content) {
        std::istringstream iss(meminfo_content);
        std::string line;
        while (std::getline(iss, line)) {
            unsigned long long kb = 0;
            if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &kb) == 1) {
                const uint64_t v = static_cast<uint64_t>(kb);
                if (v > (std::numeric_limits<uint64_t>::max)() / 1024ULL) {
                    return (std::numeric_limits<uint64_t>::max)();
                }
                return v * 1024ULL;
            }
        }
        return 0;
    }

    // Pure deterministic gating policy (unit-testable across all OSes).
    static bool evaluate_enable_policy(int n_threads,
                                       size_t total_model_bytes,
                                       int physical_sockets,
                                       uint64_t mem_available_bytes,
                                       bool is_linux_host,
                                       NumaLocalOverride mode = NumaLocalOverride::AUTO) noexcept {
        if (mode == NumaLocalOverride::FORCE_OFF) return false;
        if (mode == NumaLocalOverride::FORCE_ON)  return true;
        if (!is_linux_host) return false;
        if (n_threads < kMinAutoThreads) return false;
        if (total_model_bytes == 0) return false;
        if (physical_sockets < kMinAutoSockets) return false;
        return mem_available_bytes >= required_available_bytes(total_model_bytes);
    }

    // Runtime gating decision:
    //   - `env_override` carries the `OROCHI_NUMA_LOCAL` value from `CpuRuntimeConfig`
    //     (`"0"` -> false, `"1"` -> true, `nullptr`/empty/`"auto"` -> auto-detect).
    //   - On non-Linux (macOS / Windows): returns `false` unless explicitly forced on.
    //   - On Linux auto mode: requires `pool.n_threads >= 32`, `>= 2` allowed physical sockets,
    //     and `/proc/meminfo` `MemAvailable >= total_model_bytes + total_model_bytes/4 + 16 GiB`.
    static bool should_enable(const CpuPool& pool,
                              size_t total_model_bytes,
                              const char* env_override = nullptr) {
        return should_enable(pool, total_model_bytes, parse_override(env_override));
    }

    static bool should_enable(const CpuPool& pool,
                              size_t total_model_bytes,
                              NumaLocalOverride mode) {
        if (mode == NumaLocalOverride::FORCE_OFF) return false;
        if (mode == NumaLocalOverride::FORCE_ON)  return true;
#if defined(__linux__)
        if (pool.n_threads < kMinAutoThreads || total_model_bytes == 0) return false;
        const int sockets = std::max(pool.detected_sockets, query_linux_allowed_sockets());
        if (sockets < kMinAutoSockets) return false;
        const uint64_t avail = query_linux_mem_available_bytes();
        return evaluate_enable_policy(pool.n_threads, total_model_bytes, sockets, avail, true, mode);
#else
        (void)pool;
        (void)total_model_bytes;
        return false;
#endif
    }

    // Exact row partition matching `cpu_moe_kernels.hpp` dense GEMV (`(N * tid) / nt`).
    static inline void compute_dense_row_slice(int n_rows, int tid, int nt, int& r0, int& r1) noexcept {
        if (n_rows <= 0 || nt <= 0 || tid < 0 || tid >= nt) {
            r0 = 0;
            r1 = 0;
            return;
        }
        r0 = static_cast<int>((static_cast<int64_t>(n_rows) * tid) / nt);
        r1 = static_cast<int>((static_cast<int64_t>(n_rows) * (tid + 1)) / nt);
    }

    // Exact 16-row-aligned slice matching `compute_h_slice` / `blk_sz = 16` in `cpu_moe_kernels.hpp`.
    // Guarantees a disjoint, complete cover of `[0, n_rows)` where `tid < nt/2` (Socket 0)
    // covers `[0, n_rows/2)` and `tid >= nt/2` (Socket 1) covers `[n_rows/2, n_rows)`.
    static inline void compute_expert_row_slice(int n_rows, int tid, int nt, int& r0, int& r1) noexcept {
        if (n_rows <= 0 || nt <= 0 || tid < 0 || tid >= nt) {
            r0 = 0;
            r1 = 0;
            return;
        }
        if (n_rows >= 16 * nt) {
            const int n_blk = n_rows >> 4;
            r0 = static_cast<int>(((static_cast<int64_t>(tid) * n_blk) / nt) << 4);
            r1 = (tid + 1 == nt)
                     ? n_rows
                     : static_cast<int>((((static_cast<int64_t>(tid + 1) * n_blk) / nt) << 4));
        } else {
            r0 = static_cast<int>((static_cast<int64_t>(n_rows) * tid) / nt);
            r1 = static_cast<int>((static_cast<int64_t>(n_rows) * (tid + 1)) / nt);
        }
    }

    // Optional pre-reservation so subsequent individual `materialize_*` calls share ONE VMA.
    bool reserve(size_t total_bytes) {
        if (total_bytes == 0) return true;
        const size_t aligned = align_up_4k(total_bytes);
        if (aligned == 0) return false;
        uint8_t* ptr = os_alloc_anon(aligned);
        if (!ptr) return false;
        regions_.push_back(Region{ptr, aligned, 0});
        total_allocated_bytes_ += aligned;
        return true;
    }

    // Materialize a single dense 2D matrix `[N, K]` into 4 KiB-aligned anonymous RAM
    // with per-thread first-touch placement matching `pool`.
    const uint8_t* materialize_row_split(CpuPool& pool,
                                         const uint8_t* src,
                                         int N,
                                         size_t row_bytes) {
        if (!src || N <= 0 || row_bytes == 0) return nullptr;
        size_t total_bytes = 0;
        if (!mul_size_checked(static_cast<size_t>(N), row_bytes, total_bytes)) return nullptr;

        uint8_t* dst = alloc_page_aligned(total_bytes);
        if (!dst) return nullptr;

        pool.run([&](int tid, int nt) {
            copy_row_split_slice(dst, src, N, row_bytes, tid, nt);
        });
        return dst;
    }

    // Materialize a 3D MoE expert bank `[n_experts, N_rows, K]` into ONE contiguous
    // 4 KiB-aligned anonymous buffer where every thread `tid` first-touches its exact
    // row slice `[r0, r1)` of EVERY expert (`tid < nt/2` -> Node 0, `tid >= nt/2` -> Node 1).
    //
    // If `out_exp_stride != nullptr`, each expert is placed at a 4 KiB-aligned stride
    // `align_up_4k(exp_bytes)` (zero cross-expert NUMA page bleed) and written to `*out_exp_stride`.
    // If `out_exp_stride == nullptr`, the exact input `exp_bytes` stride is preserved so
    // callers that index `base + e * exp_bytes` remain bit-exact without updating strides.
    const uint8_t* materialize_expert_bank_half_split(CpuPool& pool,
                                                      const uint8_t* src_base,
                                                      int n_experts,
                                                      int N_rows,
                                                      size_t row_bytes,
                                                      size_t exp_bytes,
                                                      size_t* out_exp_stride = nullptr) {
        if (!src_base || n_experts <= 0 || N_rows <= 0 || row_bytes == 0) return nullptr;
        size_t payload_bytes = 0;
        if (!mul_size_checked(static_cast<size_t>(N_rows), row_bytes, payload_bytes)) return nullptr;
        const size_t src_exp_stride = (exp_bytes == 0) ? payload_bytes : exp_bytes;
        if (src_exp_stride < payload_bytes) return nullptr;

        const size_t dst_exp_stride = out_exp_stride ? align_up_4k(src_exp_stride) : src_exp_stride;
        if (dst_exp_stride == 0) return nullptr;

        size_t total_bytes = 0;
        if (!mul_size_checked(static_cast<size_t>(n_experts), dst_exp_stride, total_bytes)) return nullptr;

        uint8_t* dst = alloc_page_aligned(total_bytes);
        if (!dst) return nullptr;

        pool.run([&](int tid, int nt) {
            copy_expert_bank_slice(dst, src_base, n_experts, N_rows, row_bytes,
                                   src_exp_stride, dst_exp_stride, tid, nt);
        });

        if (out_exp_stride) *out_exp_stride = dst_exp_stride;
        return dst;
    }

    // Batch-materialize ALL dense matrices and 3D MoE expert banks into ONE single
    // anonymous `mmap` (1 VMA total!) using ONE single `pool.run()` barrier.
    // On allocation failure or invalid geometry, returns `false` and leaves all
    // caller output pointers unmodified.
    bool materialize_all(CpuPool& pool,
                         const std::vector<NumaRowSplitTask>& row_tasks,
                         const std::vector<NumaExpertBankTask>& expert_tasks) {
        struct PlannedRow {
            size_t          offset    = 0;
            const uint8_t*  src       = nullptr;
            int             n_rows    = 0;
            size_t          row_bytes = 0;
            const uint8_t** dst_out   = nullptr;
        };
        struct PlannedExpert {
            size_t          offset             = 0;
            const uint8_t*  src_base           = nullptr;
            int             n_experts          = 0;
            int             n_rows             = 0;
            size_t          row_bytes          = 0;
            size_t          src_exp_stride     = 0;
            size_t          dst_exp_stride     = 0;
            const uint8_t** dst_out            = nullptr;
            size_t*         exp_stride_out     = nullptr;
            bool            compact_dst_stride = false;
        };

        std::vector<PlannedRow> planned_rows;
        std::vector<PlannedExpert> planned_experts;
        planned_rows.reserve(row_tasks.size());
        planned_experts.reserve(expert_tasks.size());

        size_t cursor = 0;

        for (const auto& t : row_tasks) {
            if (!t.src || t.n_rows <= 0 || t.row_bytes == 0) continue;
            size_t bytes = 0;
            if (!mul_size_checked(static_cast<size_t>(t.n_rows), t.row_bytes, bytes)) return false;
            const size_t aligned = align_up_4k(bytes);
            if (aligned == 0 || cursor > (std::numeric_limits<size_t>::max)() - aligned) return false;
            planned_rows.push_back(PlannedRow{cursor, t.src, t.n_rows, t.row_bytes, t.dst_out});
            cursor += aligned;
        }

        for (const auto& t : expert_tasks) {
            if (!t.src_base || t.n_experts <= 0 || t.n_rows <= 0 || t.row_bytes == 0) continue;
            size_t payload_bytes = 0;
            if (!mul_size_checked(static_cast<size_t>(t.n_rows), t.row_bytes, payload_bytes)) return false;
            const size_t src_stride = (t.exp_bytes == 0) ? payload_bytes : t.exp_bytes;
            if (src_stride < payload_bytes) return false;
            const size_t dst_base_stride = t.compact_dst_stride ? payload_bytes : src_stride;
            const size_t dst_stride = t.exp_stride_out ? align_up_4k(dst_base_stride) : dst_base_stride;
            if (dst_stride == 0) return false;
            size_t bank_bytes = 0;
            if (!mul_size_checked(static_cast<size_t>(t.n_experts), dst_stride, bank_bytes)) return false;
            const size_t aligned = align_up_4k(bank_bytes);
            if (aligned == 0 || cursor > (std::numeric_limits<size_t>::max)() - aligned) return false;
            planned_experts.push_back(PlannedExpert{
                cursor, t.src_base, t.n_experts, t.n_rows, t.row_bytes,
                src_stride, dst_stride, t.dst_out, t.exp_stride_out, t.compact_dst_stride
            });
            cursor += aligned;
        }

        if (cursor == 0) return true;

        uint8_t* slab = os_alloc_anon(cursor);
        if (!slab) return false;

        pool.run([&](int tid, int nt) {
            for (const auto& r : planned_rows) {
                copy_row_split_slice(slab + r.offset, r.src, r.n_rows, r.row_bytes, tid, nt);
            }
            for (const auto& e : planned_experts) {
                copy_expert_bank_slice(slab + e.offset, e.src_base, e.n_experts, e.n_rows,
                                       e.row_bytes, e.src_exp_stride, e.dst_exp_stride, tid, nt,
                                       !e.compact_dst_stride);
            }
        });

        regions_.push_back(Region{slab, cursor, cursor});
        total_allocated_bytes_ += cursor;

        for (const auto& r : planned_rows) {
            if (r.dst_out) *r.dst_out = slab + r.offset;
        }
        for (const auto& e : planned_experts) {
            if (e.dst_out) *e.dst_out = slab + e.offset;
            if (e.exp_stride_out) *e.exp_stride_out = e.dst_exp_stride;
        }
        return true;
    }

private:
    struct Region {
        uint8_t* ptr  = nullptr;
        size_t   size = 0;
        size_t   used = 0;
    };

    std::vector<Region> regions_;
    size_t              total_allocated_bytes_ = 0;

    static inline bool mul_size_checked(size_t a, size_t b, size_t& out) noexcept {
        if (a != 0 && b > (std::numeric_limits<size_t>::max)() / a) return false;
        out = a * b;
        return true;
    }

    static inline void copy_row_split_slice(uint8_t* dst,
                                            const uint8_t* src,
                                            int n_rows,
                                            size_t row_bytes,
                                            int tid,
                                            int nt) noexcept {
        int r0 = 0, r1 = 0;
        compute_dense_row_slice(n_rows, tid, nt, r0, r1);
        if (r1 <= r0) return;
        const size_t off = static_cast<size_t>(r0) * row_bytes;
        const size_t len = static_cast<size_t>(r1 - r0) * row_bytes;
        std::memcpy(dst + off, src + off, len);
    }

    static inline void copy_expert_bank_slice(uint8_t* dst_base,
                                              const uint8_t* src_base,
                                              int n_experts,
                                              int n_rows,
                                              size_t row_bytes,
                                              size_t src_exp_stride,
                                              size_t dst_exp_stride,
                                              int tid,
                                              int nt,
                                              bool copy_src_tail = true) noexcept {
        int r0 = 0, r1 = 0;
        compute_expert_row_slice(n_rows, tid, nt, r0, r1);
        const size_t payload_bytes = static_cast<size_t>(n_rows) * row_bytes;
        const bool copy_rows = (r1 > r0);
        const bool copy_tail = copy_src_tail && (tid == nt - 1) &&
                               (src_exp_stride > payload_bytes) &&
                               (dst_exp_stride >= src_exp_stride);
        if (!copy_rows && !copy_tail) return;

        const size_t off = copy_rows ? (static_cast<size_t>(r0) * row_bytes) : 0;
        const size_t len = copy_rows ? (static_cast<size_t>(r1 - r0) * row_bytes) : 0;
        const size_t tail_len = copy_tail ? (src_exp_stride - payload_bytes) : 0;

        for (int e = 0; e < n_experts; ++e) {
            const uint8_t* src_e = src_base + static_cast<size_t>(e) * src_exp_stride;
            uint8_t*       dst_e = dst_base + static_cast<size_t>(e) * dst_exp_stride;
            if (copy_rows) {
                std::memcpy(dst_e + off, src_e + off, len);
            }
            if (copy_tail) {
                std::memcpy(dst_e + payload_bytes, src_e + payload_bytes, tail_len);
            }
        }
    }

    uint8_t* alloc_page_aligned(size_t bytes) {
        const size_t aligned = align_up_4k(bytes);
        if (aligned == 0) return nullptr;
        // Reuse space from a pre-reserved slab if available (keeps VMA count minimal).
        for (auto& r : regions_) {
            if (r.size >= r.used && (r.size - r.used) >= aligned) {
                uint8_t* out = r.ptr + r.used;
                r.used += aligned;
                return out;
            }
        }
        uint8_t* ptr = os_alloc_anon(aligned);
        if (!ptr) return nullptr;
        regions_.push_back(Region{ptr, aligned, aligned});
        total_allocated_bytes_ += aligned;
        return ptr;
    }

    static uint8_t* os_alloc_anon(size_t aligned_bytes) noexcept {
        if (aligned_bytes == 0) return nullptr;
#if defined(_WIN32)
        void* p = ::VirtualAlloc(nullptr, aligned_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        return static_cast<uint8_t*>(p);
#else
        int flags = MAP_PRIVATE;
#if defined(MAP_ANONYMOUS)
        flags |= MAP_ANONYMOUS;
#elif defined(MAP_ANON)
        flags |= MAP_ANON;
#endif
        void* p = ::mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
        if (p == MAP_FAILED) return nullptr;
#if defined(__linux__) && defined(MADV_NOHUGEPAGE)
        // Enforce 4 KiB pages even on hosts with THP=always so socket-boundary and
        // expert-boundary first-touch pages never bleed across NUMA nodes via 2 MiB THPs.
        (void)::madvise(p, aligned_bytes, MADV_NOHUGEPAGE);
#endif
        return static_cast<uint8_t*>(p);
#endif
    }

    static void os_free_anon(uint8_t* ptr, size_t size) noexcept {
        if (!ptr) return;
#if defined(_WIN32)
        (void)size;
        ::VirtualFree(ptr, 0, MEM_RELEASE);
#else
        ::munmap(ptr, size);
#endif
    }

#if defined(__linux__)
    static int query_linux_allowed_sockets() {
        std::ifstream ifs("/proc/cpuinfo");
        if (!ifs) return 0;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::vector<CpuTopologyEntry> parsed = CpuPool::parse_linux_cpuinfo_topology(oss.str());
        if (parsed.empty()) return 0;

        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (::sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
            std::vector<CpuTopologyEntry> filtered;
            filtered.reserve(parsed.size());
            for (const auto& e : parsed) {
                if (e.logical_cpu >= 0 && e.logical_cpu < CPU_SETSIZE &&
                    CPU_ISSET(e.logical_cpu, &allowed)) {
                    filtered.push_back(e);
                }
            }
            if (!filtered.empty()) {
                return count_distinct_sockets(filtered);
            }
        }
        return count_distinct_sockets(parsed);
    }

    static uint64_t query_linux_mem_available_bytes() {
        std::ifstream ifs("/proc/meminfo");
        if (!ifs) return 0;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return parse_linux_meminfo_available_bytes(oss.str());
    }
#endif
};

} // namespace orochi::cpu_moe
