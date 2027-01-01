// test_cpu_numa_weights.cpp — Focused Unit Tests for NumaWeightArena (OROCHI-CPU)
// Verifies row-split & 3D MoE expert-bank first-touch materialization (bit-exact parity,
// 4 KiB page alignment, aligned & unaligned expert strides), single-VMA batching,
// move semantics / RAII cleanup, and should_enable gating policy under normal and ASan/UBSan builds.

#include "engine/cpu_numa_weights.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace orochi;
using namespace orochi::cpu_moe;

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_failures; \
    } \
} while (0)

static std::vector<uint8_t> make_pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> buf(n);
    uint32_t x = seed ? seed : 0x12345678U;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        buf[i] = static_cast<uint8_t>(x & 0xFFU);
    }
    return buf;
}

// ============================================================================
// TEST 1: materialize_row_split Bit-Exact Parity & Alignment
// ============================================================================
static void test_materialize_row_split() {
    std::printf("[TEST 1] materialize_row_split bit-exact parity & 4 KiB alignment...\n");

    const int thread_counts[] = {1, 4, 8, 16};
    for (int nt : thread_counts) {
        CpuPool pool;
        pool.init(nt);
        NumaWeightArena arena;

        // 1A: 4 KiB-aligned matrix (256 rows x 512 bytes = 128 KiB)
        {
            const int N = 256;
            const size_t rb = 512;
            auto src = make_pattern(static_cast<size_t>(N) * rb, 100U + static_cast<uint32_t>(nt));
            const uint8_t* dst = arena.materialize_row_split(pool, src.data(), N, rb);
            CHECK(dst != nullptr, "row_split aligned failed for nt=%d", nt);
            if (dst) {
                CHECK((reinterpret_cast<uintptr_t>(dst) % 4096ULL) == 0,
                      "row_split dst not 4 KiB aligned");
                CHECK(std::memcmp(dst, src.data(), src.size()) == 0,
                      "row_split aligned byte mismatch for nt=%d", nt);
            }
        }

        // 1B: Non-4 KiB-aligned odd matrix (137 rows x 73 bytes)
        {
            const int N = 137;
            const size_t rb = 73;
            auto src = make_pattern(static_cast<size_t>(N) * rb, 200U + static_cast<uint32_t>(nt));
            const uint8_t* dst = arena.materialize_row_split(pool, src.data(), N, rb);
            CHECK(dst != nullptr, "row_split odd failed for nt=%d", nt);
            if (dst) {
                CHECK((reinterpret_cast<uintptr_t>(dst) % 4096ULL) == 0,
                      "row_split odd dst not 4 KiB aligned");
                CHECK(std::memcmp(dst, src.data(), src.size()) == 0,
                      "row_split odd byte mismatch for nt=%d", nt);
            }
        }

        // 1C: Fewer rows than threads (N = 3 < nt = 16)
        {
            const int N = 3;
            const size_t rb = 191;
            auto src = make_pattern(static_cast<size_t>(N) * rb, 300U + static_cast<uint32_t>(nt));
            const uint8_t* dst = arena.materialize_row_split(pool, src.data(), N, rb);
            CHECK(dst != nullptr, "row_split N<nt failed for nt=%d", nt);
            if (dst) {
                CHECK(std::memcmp(dst, src.data(), src.size()) == 0,
                      "row_split N<nt byte mismatch for nt=%d", nt);
            }
        }

        // 1D: Invalid arguments return nullptr
        CHECK(arena.materialize_row_split(pool, nullptr, 16, 64) == nullptr, "null src must fail");
        uint8_t dummy = 0;
        CHECK(arena.materialize_row_split(pool, &dummy, 0, 64) == nullptr, "N=0 must fail");
        CHECK(arena.materialize_row_split(pool, &dummy, 16, 0) == nullptr, "row_bytes=0 must fail");
    }
}

// ============================================================================
// TEST 2: materialize_expert_bank_half_split (Aligned & Non-4 KiB-Aligned)
// ============================================================================
static void test_materialize_expert_bank() {
    std::printf("[TEST 2] materialize_expert_bank_half_split (4 KiB-aligned & unaligned)...\n");

    // Verify slice partitioning invariants for GLM/Qwen/DeepSeek-like shapes
    const int test_rows[] = {1408, 4096, 256, 137, 7};
    const int test_nts[]  = {1, 4, 8, 64, 96, 128};
    for (int N : test_rows) {
        for (int nt : test_nts) {
            int prev_r1 = 0;
            int half_boundary = -1;
            for (int t = 0; t < nt; ++t) {
                int r0 = 0, r1 = 0;
                NumaWeightArena::compute_expert_row_slice(N, t, nt, r0, r1);
                CHECK(r0 == prev_r1, "gap/overlap in expert slice N=%d nt=%d t=%d", N, nt, t);
                CHECK(r0 <= r1 && r1 <= N, "bounds invalid in expert slice N=%d nt=%d t=%d", N, nt, t);
                if (nt % 2 == 0 && t == nt / 2) half_boundary = r0;
                prev_r1 = r1;
            }
            CHECK(prev_r1 == N, "expert slice did not reach N=%d for nt=%d", N, nt);
            if (nt % 2 == 0 && N % 32 == 0) {
                CHECK(half_boundary == N / 2,
                      "even-socket boundary expected N/2=%d, got %d (N=%d nt=%d)",
                      N / 2, half_boundary, N, nt);
            }
        }
    }

    CpuPool pool;
    pool.init(8);
    NumaWeightArena arena;

    // 2A: Exact 4 KiB-aligned exp_bytes (e.g., 16 experts x 256 rows x 128 B = 32 KiB/expert)
    {
        const int n_exp = 16;
        const int N_rows = 256; // >= 16 * 8 (hits 16-row-aligned block path)
        const size_t rb = 128;
        const size_t exp_bytes = static_cast<size_t>(N_rows) * rb; // 32768 = 8 * 4096
        auto src = make_pattern(static_cast<size_t>(n_exp) * exp_bytes, 0xA11CEU);

        size_t out_stride = 0;
        const uint8_t* dst = arena.materialize_expert_bank_half_split(
            pool, src.data(), n_exp, N_rows, rb, exp_bytes, &out_stride);
        CHECK(dst != nullptr, "4KB-aligned expert bank failed");
        CHECK(out_stride == exp_bytes, "expected exact stride %zu, got %zu", exp_bytes, out_stride);
        if (dst) {
            CHECK((reinterpret_cast<uintptr_t>(dst) % 4096ULL) == 0, "dst base not 4 KiB aligned");
            CHECK(std::memcmp(dst, src.data(), src.size()) == 0, "4KB-aligned expert bank mismatch");
        }
    }

    // 2B: Non-4 KiB-aligned exp_bytes WITH out_exp_stride (rounds stride up to 4 KiB)
    {
        const int n_exp = 12;
        const int N_rows = 88; // < 16 * 8 (hits linear row path)
        const size_t rb = 73;
        const size_t exp_bytes = static_cast<size_t>(N_rows) * rb; // 6424 (not 4096-aligned)
        const size_t expected_stride = 8192;
        auto src = make_pattern(static_cast<size_t>(n_exp) * exp_bytes, 0xBEEF01U);

        size_t out_stride = 0;
        const uint8_t* dst = arena.materialize_expert_bank_half_split(
            pool, src.data(), n_exp, N_rows, rb, exp_bytes, &out_stride);
        CHECK(dst != nullptr, "unaligned expert bank (with out_stride) failed");
        CHECK(out_stride == expected_stride,
              "expected 4KB-aligned stride %zu, got %zu", expected_stride, out_stride);
        if (dst) {
            for (int e = 0; e < n_exp; ++e) {
                const uint8_t* dst_e = dst + static_cast<size_t>(e) * out_stride;
                const uint8_t* src_e = src.data() + static_cast<size_t>(e) * exp_bytes;
                CHECK((reinterpret_cast<uintptr_t>(dst_e) % 4096ULL) == 0,
                      "expert %d not 4 KiB aligned", e);
                CHECK(std::memcmp(dst_e, src_e, exp_bytes) == 0,
                      "expert %d byte mismatch (aligned stride mode)", e);
            }
        }
    }

    // 2C: Non-4 KiB-aligned exp_bytes WITHOUT out_exp_stride (preserves exact input stride!)
    {
        const int n_exp = 10;
        const int N_rows = 144; // >= 16 * 8
        const size_t rb = 37;
        const size_t exp_bytes = static_cast<size_t>(N_rows) * rb; // 5328 (not 4096-aligned)
        auto src = make_pattern(static_cast<size_t>(n_exp) * exp_bytes, 0xCAFE02U);

        const uint8_t* dst = arena.materialize_expert_bank_half_split(
            pool, src.data(), n_exp, N_rows, rb, exp_bytes, nullptr);
        CHECK(dst != nullptr, "unaligned expert bank (nullptr out_stride) failed");
        if (dst) {
            CHECK(std::memcmp(dst, src.data(), src.size()) == 0,
                  "unaligned expert bank (exact stride) mismatch");
        }
    }

    // 2D: Trailing payload inside exp_bytes (exp_bytes > N_rows * row_bytes)
    {
        const int n_exp = 6;
        const int N_rows = 64;
        const size_t rb = 50;
        const size_t exp_bytes = static_cast<size_t>(N_rows) * rb + 177; // 3377
        auto src = make_pattern(static_cast<size_t>(n_exp) * exp_bytes, 0xDEAD03U);

        size_t out_stride = 0;
        const uint8_t* dst = arena.materialize_expert_bank_half_split(
            pool, src.data(), n_exp, N_rows, rb, exp_bytes, &out_stride);
        CHECK(dst != nullptr, "trailing-bytes expert bank failed");
        CHECK(out_stride == 4096, "expected 4096 stride, got %zu", out_stride);
        if (dst) {
            for (int e = 0; e < n_exp; ++e) {
                CHECK(std::memcmp(dst + static_cast<size_t>(e) * out_stride,
                                  src.data() + static_cast<size_t>(e) * exp_bytes,
                                  exp_bytes) == 0,
                      "trailing-bytes mismatch on expert %d", e);
            }
        }
    }
}

// ============================================================================
// TEST 3: Single-VMA Batched materialize_all + Reserve + Move Semantics
// ============================================================================
static void test_batch_single_vma_and_move() {
    std::printf("[TEST 3] Single-VMA materialize_all, reserve(), and move semantics...\n");

    CpuPool pool;
    pool.init(8);

    auto w_q   = make_pattern(256 * 256, 11);
    auto w_o   = make_pattern(193 * 111, 22);
    auto e_g   = make_pattern(8 * 128 * 96, 33);   // 12288 = 3 * 4096 per expert
    auto e_d   = make_pattern(8 * 99 * 67, 44);    // 6633 (unaligned) per expert

    const uint8_t* p_q = nullptr;
    const uint8_t* p_o = nullptr;
    const uint8_t* p_g = nullptr;
    const uint8_t* p_d = nullptr;
    size_t g_stride = 0;
    size_t d_stride = 0;

    std::vector<NumaRowSplitTask> rows = {
        {w_q.data(), 256, 256, &p_q},
        {w_o.data(), 193, 111, &p_o},
    };
    std::vector<NumaExpertBankTask> exps = {
        {e_g.data(), 8, 128, 96, 128 * 96, &p_g, &g_stride},
        {e_d.data(), 8, 99,  67, 99 * 67,  &p_d, &d_stride},
    };

    NumaWeightArena arena1;
    CHECK(arena1.materialize_all(pool, rows, exps), "materialize_all failed");
    CHECK(arena1.region_count() == 1, "expected exactly 1 VMA, got %zu", arena1.region_count());
    CHECK(p_q && p_o && p_g && p_d, "output pointers must be populated");
    CHECK(g_stride == 12288, "aligned expert stride mismatch");
    CHECK(d_stride == 8192, "unaligned expert stride should round up to 8192, got %zu", d_stride);

    // Move arena1 -> arena2 and verify pointers remain valid and bit-exact
    NumaWeightArena arena2(std::move(arena1));
    CHECK(arena1.empty(), "moved-from arena must be empty");
    CHECK(arena2.region_count() == 1, "moved-to arena must own the 1 VMA");
    CHECK(std::memcmp(p_q, w_q.data(), w_q.size()) == 0, "batch w_q mismatch");
    CHECK(std::memcmp(p_o, w_o.data(), w_o.size()) == 0, "batch w_o mismatch");
    CHECK(std::memcmp(p_g, e_g.data(), e_g.size()) == 0, "batch e_g mismatch");
    for (int e = 0; e < 8; ++e) {
        const uint8_t* dst_e = p_d + static_cast<size_t>(e) * d_stride;
        CHECK((reinterpret_cast<uintptr_t>(dst_e) % 4096ULL) == 0, "batch e_d expert not 4KB aligned");
        CHECK(std::memcmp(dst_e, e_d.data() + static_cast<size_t>(e) * (99 * 67), 99 * 67) == 0,
              "batch e_d mismatch on expert %d", e);
    }

    // Atomicity on invalid task: output pointers untouched
    const uint8_t* untouched = w_q.data();
    std::vector<NumaRowSplitTask> bad_rows = {{w_q.data(), 256, 256, &untouched}};
    std::vector<NumaExpertBankTask> bad_exps = {{e_g.data(), 8, 128, 96, 100 /* < 128*96! */, &p_g, nullptr}};
    CHECK(!arena2.materialize_all(pool, bad_rows, bad_exps), "invalid exp_bytes must fail");
    CHECK(untouched == w_q.data(), "failed materialize_all must not mutate dst_out");

    // Pre-reserve slab keeps multiple individual materialize calls inside 1 VMA
    NumaWeightArena slab_arena;
    CHECK(slab_arena.reserve(512 * 1024), "reserve 512 KiB failed");
    const uint8_t* s1 = slab_arena.materialize_row_split(pool, w_q.data(), 256, 256);
    const uint8_t* s2 = slab_arena.materialize_row_split(pool, w_o.data(), 193, 111);
    CHECK(s1 != nullptr && s2 != nullptr, "slab materialize failed");
    CHECK(slab_arena.region_count() == 1, "pre-reserved slab should keep region_count == 1");
    CHECK(std::memcmp(s1, w_q.data(), w_q.size()) == 0, "slab s1 mismatch");
    CHECK(std::memcmp(s2, w_o.data(), w_o.size()) == 0, "slab s2 mismatch");
}

// ============================================================================
// TEST 4: should_enable Gating Policy (Env Overrides, Sockets, Threads, RAM)
// ============================================================================
static void test_should_enable_gating() {
    std::printf("[TEST 4] should_enable gating (overrides, topology, threads, RAM safety)...\n");

    constexpr uint64_t kGiB = 1ULL << 30;

    // 4A: /proc/cpuinfo socket counting
    const std::string dual_socket_cpuinfo =
        "processor\t: 0\nphysical id\t: 0\ncore id\t\t: 0\n\n"
        "processor\t: 1\nphysical id\t: 0\ncore id\t\t: 1\n\n"
        "processor\t: 96\nphysical id\t: 1\ncore id\t\t: 0\n\n"
        "processor\t: 97\nphysical id\t: 1\ncore id\t\t: 1\n\n";
    CHECK(NumaWeightArena::count_linux_cpuinfo_sockets(dual_socket_cpuinfo) == 2,
          "expected 2 sockets from dual-socket cpuinfo");

    const std::string single_socket_cpuinfo =
        "processor\t: 0\nphysical id\t: 0\ncore id\t\t: 0\n\n"
        "processor\t: 1\nphysical id\t: 0\ncore id\t\t: 1\n\n";
    CHECK(NumaWeightArena::count_linux_cpuinfo_sockets(single_socket_cpuinfo) == 1,
          "expected 1 socket from single-socket cpuinfo");

    // 4B: /proc/meminfo MemAvailable parsing
    const std::string meminfo_724g =
        "MemTotal:       792000000 kB\n"
        "MemFree:        700000000 kB\n"
        "MemAvailable:   759169024 kB\n"; // 724 GiB
    CHECK(NumaWeightArena::parse_linux_meminfo_available_bytes(meminfo_724g) == 724ULL * kGiB,
          "expected 724 GiB MemAvailable");
    CHECK(NumaWeightArena::parse_linux_meminfo_available_bytes("MemTotal: 1024 kB\n") == 0,
          "missing MemAvailable must return 0");

    // 4C: Env override parsing & precedence ("0" -> false, "1" -> true)
    CpuPool pool;
    pool.init(4);
    CHECK(!NumaWeightArena::should_enable(pool, 60ULL * kGiB, "0"),
          "OROCHI_NUMA_LOCAL=0 must always return false");
    CHECK(NumaWeightArena::should_enable(pool, 60ULL * kGiB, "1"),
          "OROCHI_NUMA_LOCAL=1 must always return true");
    CHECK(!NumaWeightArena::should_enable(pool, 60ULL * kGiB, "off"),
          "OROCHI_NUMA_LOCAL=off must return false");
    CHECK(NumaWeightArena::should_enable(pool, 60ULL * kGiB, "true"),
          "OROCHI_NUMA_LOCAL=true must return true");

#if !defined(__linux__)
    // On macOS / Windows, auto mode must ALWAYS be false (0 bytes overhead!)
    CHECK(!NumaWeightArena::should_enable(pool, 1ULL * kGiB, nullptr),
          "auto mode on non-Linux must return false");
#endif

    // 4D: Pure policy evaluation across Linux / non-Linux / thread / socket / RAM boundaries
    const size_t model_100g = static_cast<size_t>(100ULL * kGiB);
    const uint64_t req_100g = NumaWeightArena::required_available_bytes(model_100g);
    CHECK(req_100g == 141ULL * kGiB, "100 GiB model requires 100+25+16=141 GiB, got %llu",
          static_cast<unsigned long long>(req_100g));

    // Dual-socket EPYC 64T with plenty of RAM -> ENABLE
    CHECK(NumaWeightArena::evaluate_enable_policy(64, model_100g, 2, 724ULL * kGiB, true),
          "EPYC dual-socket 64T 724 GiB should enable");
    // Exact boundary: 32T, 2 sockets, exact required RAM -> ENABLE
    CHECK(NumaWeightArena::evaluate_enable_policy(32, model_100g, 2, req_100g, true),
          "exact boundary 32T/2S/exact RAM should enable");
    // 1 byte below required RAM -> DISABLE (never OOM/swap!)
    CHECK(!NumaWeightArena::evaluate_enable_policy(64, model_100g, 2, req_100g - 1ULL, true),
          "insufficient RAM must disable");
    // Fewer than 32 threads -> DISABLE
    CHECK(!NumaWeightArena::evaluate_enable_policy(31, model_100g, 2, 724ULL * kGiB, true),
          "<32 threads must disable");
    // Single-socket desktop -> DISABLE
    CHECK(!NumaWeightArena::evaluate_enable_policy(64, model_100g, 1, 724ULL * kGiB, true),
          "single socket must disable");
    // Non-Linux host -> DISABLE
    CHECK(!NumaWeightArena::evaluate_enable_policy(64, model_100g, 2, 724ULL * kGiB, false),
          "non-Linux auto must disable");
    // Env override "0" overrides even ideal EPYC host
    CHECK(!NumaWeightArena::evaluate_enable_policy(
              64, model_100g, 2, 724ULL * kGiB, true, NumaLocalOverride::FORCE_OFF),
          "FORCE_OFF must disable even on dual-socket EPYC");
    // Env override "1" overrides even low-RAM / non-Linux host
    CHECK(NumaWeightArena::evaluate_enable_policy(
              4, model_100g, 1, 1ULL * kGiB, false, NumaLocalOverride::FORCE_ON),
          "FORCE_ON must enable regardless of host probe");
    // Overflow protection on huge model_bytes
    CHECK(!NumaWeightArena::evaluate_enable_policy(
              64, (std::numeric_limits<size_t>::max)(), 2, 724ULL * kGiB, true),
          "overflowing model size must fail closed");
}

int main() {
    test_materialize_row_split();
    test_materialize_expert_bank();
    test_batch_single_vma_and_move();
    test_should_enable_gating();

    if (g_failures > 0) {
        std::fprintf(stderr, "\n[FAILED] test_cpu_numa_weights: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("\n[PASS] test_cpu_numa_weights: ALL TESTS PASSED (0 failures)\n");
    return 0;
}
