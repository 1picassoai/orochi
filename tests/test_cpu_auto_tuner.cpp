// test_cpu_auto_tuner.cpp — Focused Unit Tests for CpuAutoTuner (OROCHI-CPU)
// Verifies cgroup v2/v1 quota parsing, /proc/cpuinfo physical core parsing,
// candidate thread ladder construction, deterministic optimal selection, and live
// memory-bandwidth + CpuPool barrier sweep under normal and ASan/UBSan builds.

#include "engine/cpu_auto_tuner.hpp"
#include "engine/cpu_runtime_config.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace orochi::cpu_moe;

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_failures; \
    } \
} while (0)

// ============================================================================
// TEST 1: Cgroup v2 `cpu.max` & Cgroup v1 `cfs_quota_us` Parsing
// ============================================================================
static void test_cgroup_quota_parsing() {
    std::printf("[TEST 1] Cgroup v2 cpu.max & v1 cfs_quota_us parsing...\n");

    // Cgroup v2 valid quotas
    CHECK(CpuAutoTuner::parse_cgroup_v2_cpu_max("4600000 100000\n") == 46, "46 cores expected");
    CHECK(CpuAutoTuner::parse_cgroup_v2_cpu_max("2400000 100000") == 24, "24 cores expected");
    CHECK(CpuAutoTuner::parse_cgroup_v2_cpu_max("  1250000   100000  \n") == 12, "12.5 floors to 12");
    CHECK(CpuAutoTuner::parse_cgroup_v2_cpu_max("50000 100000\n") == 1, "sub-1 core clamps to 1");

    // Cgroup v2 unlimited / malformed
    CHECK(CpuAutoTuner::parse_cgroup_v2_cpu_max("max 100000\n") == 0, "max should return 0 (unlimited)");
    CHECK(CpuAutoTuner::parse_cgroup_v2_cpu_max("") == 0, "empty should return 0");
    CHECK(CpuAutoTuner::parse_cgroup_v2_cpu_max("0 100000") == 0, "0 quota should return 0");
    CHECK(CpuAutoTuner::parse_cgroup_v2_cpu_max("100000 0") == 0, "0 period should return 0");
    CHECK(CpuAutoTuner::parse_cgroup_v2_cpu_max("abc 100000") == 0, "garbage should return 0");

    // Cgroup v1 valid quotas
    CHECK(CpuAutoTuner::parse_cgroup_v1_quota("4600000\n", "100000\n") == 46, "v1 46 cores expected");
    CHECK(CpuAutoTuner::parse_cgroup_v1_quota("800000", "100000") == 8, "v1 8 cores expected");
    CHECK(CpuAutoTuner::parse_cgroup_v1_quota("25000", "100000") == 1, "v1 sub-1 core clamps to 1");

    // Cgroup v1 unlimited / malformed
    CHECK(CpuAutoTuner::parse_cgroup_v1_quota("-1\n", "100000\n") == 0, "v1 -1 should return 0");
    CHECK(CpuAutoTuner::parse_cgroup_v1_quota("100000", "0") == 0, "v1 0 period should return 0");
    CHECK(CpuAutoTuner::parse_cgroup_v1_quota("", "100000") == 0, "v1 empty should return 0");

    // /proc/self/cgroup path parsing
    const std::string proc_cg_v2 = "0::/docker/abcdef123456\n";
    CHECK(CpuAutoTuner::parse_proc_self_cgroup_v2_path(proc_cg_v2) == "/docker/abcdef123456",
          "v2 path parse failed");

    const std::string proc_cg_v1 =
        "12:memory:/kubepods/burstable/pod1\n"
        "5:cpu,cpuacct:/kubepods/burstable/pod1/c1\n"
        "0::/\n";
    CHECK(CpuAutoTuner::parse_proc_self_cgroup_v1_cpu_path(proc_cg_v1) == "/kubepods/burstable/pod1/c1",
          "v1 cpu path parse failed");
    CHECK(CpuAutoTuner::parse_proc_self_cgroup_v2_path(proc_cg_v1) == "/",
          "v2 root path parse failed");
}

// ============================================================================
// TEST 2: Physical Core Parsing & Effective Core Resolution
// ============================================================================
static void test_topology_resolution() {
    std::printf("[TEST 2] /proc/cpuinfo physical cores & effective core resolution...\n");

    // Realistic 2-core / 4-thread SMT cpuinfo
    const std::string cpuinfo_2c4t =
        "processor\t: 0\nphysical id\t: 0\ncore id\t\t: 0\n\n"
        "processor\t: 1\nphysical id\t: 0\ncore id\t\t: 1\n\n"
        "processor\t: 2\nphysical id\t: 0\ncore id\t\t: 0\n\n"
        "processor\t: 3\nphysical id\t: 0\ncore id\t\t: 1\n\n";
    CHECK(CpuAutoTuner::parse_linux_cpuinfo_physical_cores(cpuinfo_2c4t, 4) == 2,
          "Expected 2 physical cores from 2C/4T cpuinfo");

    // Broken VM cpuinfo where all 16 vCPUs report (0,0) -> must return 0 (untrusted)
    std::string broken_vm;
    for (int i = 0; i < 16; ++i) {
        broken_vm += "processor : " + std::to_string(i) + "\nphysical id : 0\ncore id : 0\n\n";
    }
    CHECK(CpuAutoTuner::parse_linux_cpuinfo_physical_cores(broken_vm, 16) == 0,
          "Broken VM cpuinfo with 16 vCPUs on (0,0) must be ignored");

    // Vast/Docker container: 128 logical, 64 physical, 46 cgroup quota -> 46 effective!
    HardwareTopology vast;
    vast.logical_cores      = 128;
    vast.physical_cores     = 64;
    vast.cgroup_quota_cores = 46;
    std::string src;
    CHECK(CpuAutoTuner::resolve_effective_cores(vast, &src) == 46, "Vast cgroup cap should yield 46");
    CHECK(src == "cgroup", "Limit source should be cgroup, got %s", src.c_str());

    // Bare-metal 128-core host -> uses full 128 physical cores (CpuPool::MAX_WORKERS == 128)
    HardwareTopology host128;
    host128.logical_cores  = 256;
    host128.physical_cores = 128;
    CHECK(CpuAutoTuner::resolve_effective_cores(host128, &src) == 128,
          "128-core host must use 128 physical cores");
    CHECK(src == "physical", "Limit source should be physical, got %s", src.c_str());

    // Bare-metal 192-core dual-socket EPYC -> capped at CpuPool::MAX_WORKERS (128)
    HardwareTopology huge;
    huge.logical_cores  = 384;
    huge.physical_cores = 192;
    CHECK(CpuAutoTuner::resolve_effective_cores(huge, &src) == orochi::CpuPool::MAX_WORKERS,
          "192-core host must cap at CpuPool::MAX_WORKERS (128)");
    CHECK(src == "pool_cap", "Limit source should be pool_cap, got %s", src.c_str());

    // Taskset / cpuset affinity limit
    HardwareTopology pinned;
    pinned.logical_cores  = 32;
    pinned.physical_cores = 16;
    pinned.affinity_cores = 12;
    CHECK(CpuAutoTuner::resolve_effective_cores(pinned, &src) == 12, "Affinity cap should yield 12");
    CHECK(src == "affinity", "Limit source should be affinity");
}

// ============================================================================
// TEST 3: Candidate Ladder Generation
// ============================================================================
static void test_candidate_ladder() {
    std::printf("[TEST 3] Candidate thread ladder generation...\n");

    auto c46 = CpuAutoTuner::build_candidates(46);
    const std::vector<int> exp46 = {4, 8, 12, 16, 24, 32, 46};
    CHECK(c46 == exp46, "46-core ladder mismatch");

    auto c64 = CpuAutoTuner::build_candidates(64);
    const std::vector<int> exp64 = {4, 8, 12, 16, 24, 32, 48, 64};
    CHECK(c64 == exp64, "64-core ladder mismatch");

    auto c96 = CpuAutoTuner::build_candidates(96);
    const std::vector<int> exp96 = {4, 8, 12, 16, 24, 32, 48, 64, 96};
    CHECK(c96 == exp96, "96-core ladder mismatch");

    auto c128 = CpuAutoTuner::build_candidates(128);
    const std::vector<int> exp128 = {4, 8, 12, 16, 24, 32, 48, 64, 96, 128};
    CHECK(c128 == exp128, "128-core ladder mismatch");

    // L3-bypassing probe buffer auto-sizing
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    CHECK(CpuAutoTuner::recommended_probe_bytes(8)   == 64ULL * kMiB, "8C should use 64 MiB probe");
    CHECK(CpuAutoTuner::recommended_probe_bytes(31)  == 64ULL * kMiB, "31C should use 64 MiB probe");
    CHECK(CpuAutoTuner::recommended_probe_bytes(32)  == 512ULL * kMiB, "32C should use 512 MiB L3-bypass probe");
    CHECK(CpuAutoTuner::recommended_probe_bytes(46)  == 512ULL * kMiB, "46C EPYC should use 512 MiB L3-bypass probe");
    CHECK(CpuAutoTuner::recommended_probe_bytes(64)  == 512ULL * kMiB, "64C EPYC should use 512 MiB L3-bypass probe");
    CHECK(CpuAutoTuner::recommended_probe_bytes(96)  == 1024ULL * kMiB, "96C dual-socket should use 1024 MiB L3-bypass probe");
    CHECK(CpuAutoTuner::recommended_probe_bytes(128) == 1024ULL * kMiB, "128C dual-socket should use 1024 MiB L3-bypass probe");

    auto c10_p6 = CpuAutoTuner::build_candidates(10, 6);
    const std::vector<int> exp10 = {4, 6, 8, 10};
    CHECK(c10_p6 == exp10, "10-core + 6 P-core ladder mismatch");

    auto c2 = CpuAutoTuner::build_candidates(2);
    const std::vector<int> exp2 = {1, 2};
    CHECK(c2 == exp2, "2-core ladder mismatch");

    auto c1 = CpuAutoTuner::build_candidates(1);
    const std::vector<int> exp1 = {1};
    CHECK(c1 == exp1, "1-core ladder mismatch");
}

// ============================================================================
// TEST 4: Deterministic Optimal Thread Selection
// ============================================================================
static void test_deterministic_selection() {
    std::printf("[TEST 4] Deterministic selection across synthetic hardware profiles...\n");

    // Profile A: 46-core EPYC DDR5 — BW peaks at 24T (188.1 GB/s), stays near peak at 46T (186 GB/s)
    // with low barrier overhead (5 us) -> selects 46T for best combined mem+ALU throughput
    std::vector<ThreadProbeSample> epyc_healthy = {
        {4,  60.0, 1.5, 0.0},
        {8,  112.0, 2.0, 0.0},
        {12, 148.0, 2.4, 0.0},
        {16, 172.0, 2.8, 0.0},
        {24, 188.1, 3.5, 0.0},
        {32, 187.2, 4.1, 0.0},
        {46, 186.5, 5.0, 0.0},
    };
    const int sel_a1 = CpuAutoTuner::select_optimal_threads(epyc_healthy);
    const int sel_a2 = CpuAutoTuner::select_optimal_threads(epyc_healthy);
    CHECK(sel_a1 == 46 && sel_a1 == sel_a2, "Healthy 46T EPYC should deterministically pick 46, got %d", sel_a1);

    // Profile B: NUMA / oversubscription cliff above 24T (BW drops + barrier spikes at 32T/46T)
    std::vector<ThreadProbeSample> numa_cliff = {
        {4,  60.0, 1.5, 0.0},
        {8,  112.0, 2.0, 0.0},
        {16, 172.0, 2.8, 0.0},
        {24, 188.1, 3.5, 0.0},
        {32, 152.0, 18.0, 0.0},
        {46, 130.0, 35.0, 0.0},
    };
    const int sel_b = CpuAutoTuner::select_optimal_threads(numa_cliff);
    CHECK(sel_b == 24, "NUMA cliff profile should pick 24T, got %d", sel_b);

    // Profile C: Hybrid laptop where E-cores (10T) hurt barrier latency vs 8 P-cores
    std::vector<ThreadProbeSample> hybrid_laptop = {
        {4,  92.0, 1.5, 0.0},
        {8,  138.0, 2.2, 0.0},
        {10, 128.0, 16.0, 0.0},
    };
    const int sel_c = CpuAutoTuner::select_optimal_threads(hybrid_laptop);
    CHECK(sel_c == 8, "Hybrid laptop with slow E-core barrier should pick 8T, got %d", sel_c);

    // Draft-K recommendation tiers
    CHECK(CpuAutoTuner::recommend_draft_k(46, 188.1) == 5, "High-BW server should recommend draft_k=5");
    CHECK(CpuAutoTuner::recommend_draft_k(8, 85.0) == 4, "Mid-BW desktop should recommend draft_k=4");
    CHECK(CpuAutoTuner::recommend_draft_k(4, 35.0) == 3, "Low-BW laptop should recommend draft_k=3");
}

// ============================================================================
// TEST 5: Live Probe Execution (Fast, ASan/UBSan Clean, Non-Zero Telemetry)
// ============================================================================
static void test_live_probe() {
    std::printf("[TEST 5] Live CpuAutoTuner::run() probe & summary formatting...\n");

    AutoTuneOptions opts;
    opts.probe_bytes   = 8ULL * 1024ULL * 1024ULL; // 8 MiB fast CI/ASan probe
    opts.max_total_ms  = 250.0;
    opts.min_bw_passes = 2;
    opts.max_bw_passes = 3;
    opts.barrier_iters = 64;

    const AutoTuneResult res = CpuAutoTuner::run(opts);
    const std::string summary = res.format_summary();
    std::printf("  %s\n", summary.c_str());

    CHECK(res.topology.effective_cores >= 1 && res.topology.effective_cores <= orochi::CpuPool::MAX_WORKERS,
          "effective_cores out of range: %d", res.topology.effective_cores);
    CHECK(!res.samples.empty(), "samples must not be empty");
    CHECK(res.selected_threads >= 1 && res.selected_threads <= res.topology.effective_cores,
          "selected_threads=%d exceeds effective_cores=%d", res.selected_threads, res.topology.effective_cores);
    CHECK(res.peak_bw_gbps > 0.0, "peak_bw_gbps must be positive, got %.3f", res.peak_bw_gbps);
    CHECK(res.peak_bw_threads >= 1 && res.peak_bw_threads <= res.topology.effective_cores,
          "peak_bw_threads out of range: %d", res.peak_bw_threads);
    CHECK(res.recommended_draft_k >= 3 && res.recommended_draft_k <= 5,
          "recommended_draft_k out of range: %d", res.recommended_draft_k);
    CHECK(summary.find("[OROCHI-CPU AUTO-TUNE]") == 0, "summary prefix mismatch: %s", summary.c_str());
    CHECK(summary.find("Selected threads=") != std::string::npos, "summary missing selected threads");

    for (const auto& s : res.samples) {
        CHECK(s.threads >= 1 && s.threads <= res.topology.effective_cores, "sample threads out of bounds");
        CHECK(s.bw_gbps > 0.0, "sample bw_gbps must be > 0");
        CHECK(s.barrier_us >= 0.0, "sample barrier_us must be >= 0");
        CHECK(s.score_ms > 0.0, "sample score_ms must be > 0");
    }
}

// ============================================================================
// TEST 6: CpuPool MAX_WORKERS=128 & NUMA-Interleaved Dual-Socket Affinity Plan
// ============================================================================
static void test_numa_affinity_planner() {
    std::printf("[TEST 6] CpuPool MAX_WORKERS=128 & dual-socket NUMA affinity planner...\n");

    CHECK(orochi::CpuPool::MAX_WORKERS == 128, "MAX_WORKERS must be 128, got %d", orochi::CpuPool::MAX_WORKERS);

    // Synthesize dual-socket 192-core / 384-thread EPYC 9654 /proc/cpuinfo:
    // Socket 0: physical cores 0..95 on CPUs 0..95, SMT siblings on CPUs 192..287
    // Socket 1: physical cores 0..95 on CPUs 96..191, SMT siblings on CPUs 288..383
    std::string epyc_2s;
    epyc_2s.reserve(24000);
    for (int p = 0; p < 96; ++p) {
        epyc_2s += "processor : " + std::to_string(p) + "\nphysical id : 0\ncore id : " + std::to_string(p) + "\n\n";
    }
    for (int p = 0; p < 96; ++p) {
        epyc_2s += "processor : " + std::to_string(96 + p) + "\nphysical id : 1\ncore id : " + std::to_string(p) + "\n\n";
    }
    for (int p = 0; p < 96; ++p) {
        epyc_2s += "processor : " + std::to_string(192 + p) + "\nphysical id : 0\ncore id : " + std::to_string(p) + "\n\n";
    }
    for (int p = 0; p < 96; ++p) {
        epyc_2s += "processor : " + std::to_string(288 + p) + "\nphysical id : 1\ncore id : " + std::to_string(p) + "\n\n";
    }

    auto entries = orochi::CpuPool::parse_linux_cpuinfo_topology(epyc_2s);
    CHECK(entries.size() == 384, "Expected 384 logical entries from 2S 192C EPYC cpuinfo, got %zu", entries.size());

    auto verify_dual_socket_plan = [&](int nt) {
        auto plan = orochi::CpuPool::plan_numa_affinity(entries, nt);
        CHECK(static_cast<int>(plan.size()) == nt, "Expected %d planned CPUs, got %zu", nt, plan.size());
        int s0 = 0, s1 = 0;
        std::vector<int> sorted = plan;
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        CHECK(static_cast<int>(sorted.size()) == nt, "All %d planned CPUs must be strictly unique", nt);
        for (int cpu : plan) {
            CHECK(cpu >= 0 && cpu < 192, "Plan for %dT must use physical cores only (got SMT cpu %d)", nt, cpu);
            if (cpu < 96) ++s0;
            else ++s1;
        }
        CHECK(s0 == nt / 2 && s1 == nt / 2,
              "Plan for %dT must split 50/50 across S0/S1 (got %d/%d)", nt, s0, s1);
        // Verify CCD striding spans both ends of each socket
        CHECK(plan[0] == 0 && plan[nt / 2 - 1] >= 80, "Socket 0 plan must stride across CCDs");
        CHECK(plan[nt / 2] == 96 && plan[nt - 1] >= 176, "Socket 1 plan must stride across CCDs");
    };

    verify_dual_socket_plan(64);
    verify_dual_socket_plan(96);
    verify_dual_socket_plan(128);

    // Small single-socket 16-core host -> empty plan (zero impact on 8-16C desktops/laptops)
    std::vector<orochi::CpuTopologyEntry> desktop16;
    for (int c = 0; c < 16; ++c) desktop16.push_back({c, 0, c});
    CHECK(orochi::CpuPool::plan_numa_affinity(desktop16, 16).empty(),
          "Single-socket 16C host must skip pinning");

    // Broken VM topology where all 64 vCPUs report (0,0) -> empty plan (safe fallback)
    std::vector<orochi::CpuTopologyEntry> broken_vm;
    for (int c = 0; c < 64; ++c) broken_vm.push_back({c, 0, 0});
    CHECK(orochi::CpuPool::plan_numa_affinity(broken_vm, 32).empty(),
          "Broken VM topology must skip pinning");

    // Universal geometry-based heavy sparse-MoE detection (zero model names!)
    CHECK(CpuRuntimeConfig::is_heavy_sparse_moe(128, 8, 1408), "128E top-8 I=1408 must detect as heavy sparse MoE");
    CHECK(CpuRuntimeConfig::is_heavy_sparse_moe(256, 8, 2048), "256E top-8 I=2048 must detect as heavy sparse MoE");
    CHECK(!CpuRuntimeConfig::is_heavy_sparse_moe(256, 8, 512), "Light-expert 256E I=512 must NOT trigger heavy cap");
    CHECK(!CpuRuntimeConfig::is_heavy_sparse_moe(8, 2, 14336), "Small-E 8E top-2 must NOT trigger heavy cap");
    CHECK(!CpuRuntimeConfig::is_heavy_sparse_moe(0, 0, 14336), "Dense model must NOT trigger heavy cap");
}

int main() {
    test_cgroup_quota_parsing();
    test_topology_resolution();
    test_candidate_ladder();
    test_deterministic_selection();
    test_live_probe();
    test_numa_affinity_planner();

    if (g_failures == 0) {
        std::printf("\n[PASS] All CpuAutoTuner unit tests passed (0 failures).\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] CpuAutoTuner unit tests had %d failure(s).\n", g_failures);
    return 1;
}
