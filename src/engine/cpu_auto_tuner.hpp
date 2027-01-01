#pragma once
// cpu_auto_tuner.hpp — Startup Hardware Auto-Tuner & Memory-Bandwidth/Barrier Profiler (OROCHI-CPU)
//
// Automatically detects effective CPU cores (honoring Linux cgroup v2 `cpu.max`,
// cgroup v1 `cpu.cfs_quota_us`/`cpu.cfs_period_us`, CPU affinity masks, physical
// topology, and Apple Silicon performance cores) and runs a fast (~0.25s) sustained
// memory-bandwidth + CpuPool barrier micro-benchmark across candidate thread counts
// (`4, 8, 12, 16, 24, 32, 48, 64, 96, 128` capped at effective cores) to pick the
// optimal thread count and recommended speculative draft-k without manual guessing.
//
// Level 1 header: includes ONLY Level 0 `cpu_pool.hpp` + standard/OS headers.
// Zero environment-variable reads, zero virtual dispatch, pure C++17, -fno-rtti compliant.

#include "cpu_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sched.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace orochi::cpu_moe {

struct HardwareTopology {
    int         logical_cores      = 1;
    int         physical_cores     = 0;
    int         perf_cores         = 0; // Apple Silicon P-cores when available
    int         affinity_cores     = 0; // OS CPU affinity mask limit when available
    int         cgroup_quota_cores = 0; // Container cgroup v2/v1 quota limit when available
    int         effective_cores    = 1; // Final safe upper bound in [1, CpuPool::MAX_WORKERS]
    std::string limit_source       = "logical";
};

struct ThreadProbeSample {
    int    threads    = 1;
    double bw_gbps    = 0.0; // Peak sustained streaming read bandwidth (GB/s)
    double barrier_us = 0.0; // Mean CpuPool barrier dispatch latency (microseconds)
    double score_ms   = 0.0; // Modeled MoE decode step latency (lower is better)
};

struct AutoTuneOptions {
    size_t probe_bytes     = 0;     // 0 = auto-size by eff_cores (64 MiB <32C, 512 MiB >=32C, 1024 MiB >=96C)
    double max_total_ms    = 250.0; // Target total probe budget (~0.25s)
    int    min_bw_passes   = 2;
    int    max_bw_passes   = 6;
    int    barrier_iters   = 160;
    int    max_threads_cap = CpuPool::MAX_WORKERS;
};

struct AutoTuneResult {
    HardwareTopology               topology;
    std::vector<ThreadProbeSample> samples;
    int                            peak_bw_threads     = 1;
    double                         peak_bw_gbps        = 0.0;
    int                            selected_threads    = 1;
    int                            recommended_draft_k = 5;
    double                         elapsed_ms          = 0.0;

    std::string format_summary() const {
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "[OROCHI-CPU AUTO-TUNE] Detected %d eff cores | Peak MemBW: %.1f GB/s @ %dT | "
            "Selected threads=%d | draft_k=%d (%.0f ms)",
            topology.effective_cores,
            peak_bw_gbps,
            peak_bw_threads,
            selected_threads,
            recommended_draft_k,
            elapsed_ms);
        return std::string(buf);
    }
};

class CpuAutoTuner {
public:
    // ------------------------------------------------------------------------
    // Pure Parsing & Selection Primitives (deterministic, unit-testable)
    // ------------------------------------------------------------------------

    static std::string trim_copy(const std::string& s) {
        size_t b = 0;
        while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
        size_t e = s.size();
        while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
        return s.substr(b, e - b);
    }

    static bool parse_i64_strict(const std::string& tok, int64_t& out) {
        if (tok.empty()) return false;
        char* endp = nullptr;
        long long v = std::strtoll(tok.c_str(), &endp, 10);
        if (!endp || *endp != '\0') return false;
        out = static_cast<int64_t>(v);
        return true;
    }

    // Parse cgroup v2 `cpu.max` content (format: "<quota> <period>", e.g. "4600000 100000" or "max 100000").
    // Returns effective core limit >= 1, or 0 if unlimited / unparseable.
    static int parse_cgroup_v2_cpu_max(const std::string& content) {
        std::istringstream iss(content);
        std::string quota_tok;
        std::string period_tok;
        if (!(iss >> quota_tok >> period_tok)) return 0;
        if (quota_tok == "max") return 0;
        int64_t quota = 0;
        int64_t period = 0;
        if (!parse_i64_strict(quota_tok, quota) || !parse_i64_strict(period_tok, period)) return 0;
        if (quota <= 0 || period <= 0) return 0;
        const double cores = static_cast<double>(quota) / static_cast<double>(period);
        return std::max(1, static_cast<int>(std::floor(cores + 1e-9)));
    }

    // Parse cgroup v1 `cpu.cfs_quota_us` and `cpu.cfs_period_us` contents.
    // Returns effective core limit >= 1, or 0 if unlimited (`-1`) / unparseable.
    static int parse_cgroup_v1_quota(const std::string& quota_content,
                                     const std::string& period_content) {
        int64_t quota = 0;
        int64_t period = 0;
        if (!parse_i64_strict(trim_copy(quota_content), quota)) return 0;
        if (!parse_i64_strict(trim_copy(period_content), period)) return 0;
        if (quota <= 0 || period <= 0) return 0;
        const double cores = static_cast<double>(quota) / static_cast<double>(period);
        return std::max(1, static_cast<int>(std::floor(cores + 1e-9)));
    }

    // Extract cgroup v2 relative path from `/proc/self/cgroup` (line starting with `0::`).
    static std::string parse_proc_self_cgroup_v2_path(const std::string& content) {
        std::istringstream iss(content);
        std::string line;
        while (std::getline(iss, line)) {
            line = trim_copy(line);
            if (line.size() >= 3 && line[0] == '0' && line[1] == ':' && line[2] == ':') {
                std::string p = trim_copy(line.substr(3));
                if (!p.empty() && p[0] != '/') p = "/" + p;
                return p;
            }
        }
        return "";
    }

    // Extract cgroup v1 `cpu` controller relative path from `/proc/self/cgroup`.
    static std::string parse_proc_self_cgroup_v1_cpu_path(const std::string& content) {
        std::istringstream iss(content);
        std::string line;
        while (std::getline(iss, line)) {
            line = trim_copy(line);
            size_t c1 = line.find(':');
            if (c1 == std::string::npos) continue;
            size_t c2 = line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            std::string ctrls = line.substr(c1 + 1, c2 - c1 - 1);
            if (ctrls.empty()) continue;
            bool has_cpu = false;
            size_t pos = 0;
            while (pos <= ctrls.size()) {
                size_t comma = ctrls.find(',', pos);
                std::string tok = (comma == std::string::npos)
                    ? ctrls.substr(pos)
                    : ctrls.substr(pos, comma - pos);
                if (tok == "cpu") {
                    has_cpu = true;
                    break;
                }
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            if (has_cpu) {
                std::string p = trim_copy(line.substr(c2 + 1));
                if (!p.empty() && p[0] != '/') p = "/" + p;
                return p;
            }
        }
        return "";
    }

    // Parse unique physical `(physical id, core id)` pairs from `/proc/cpuinfo`.
    // Returns 0 if virtualized/incomplete metadata cannot be trusted.
    static int parse_linux_cpuinfo_physical_cores(const std::string& content, int logical_hint) {
        std::istringstream iss(content);
        std::string line;
        int cur_phys = -1;
        int cur_core = -1;
        bool in_block = false;
        std::vector<std::pair<int, int>> pairs;

        auto flush_block = [&]() {
            if (in_block && cur_phys >= 0 && cur_core >= 0) {
                pairs.emplace_back(cur_phys, cur_core);
            }
            cur_phys = -1;
            cur_core = -1;
            in_block = false;
        };

        while (std::getline(iss, line)) {
            std::string t = trim_copy(line);
            if (t.empty()) {
                flush_block();
                continue;
            }
            size_t colon = t.find(':');
            if (colon == std::string::npos) continue;
            std::string key = trim_copy(t.substr(0, colon));
            std::string val = trim_copy(t.substr(colon + 1));
            if (key == "processor") {
                if (in_block) flush_block();
                in_block = true;
            } else if (key == "physical id") {
                int64_t v = 0;
                if (parse_i64_strict(val, v) && v >= 0) cur_phys = static_cast<int>(v);
            } else if (key == "core id") {
                int64_t v = 0;
                if (parse_i64_strict(val, v) && v >= 0) cur_core = static_cast<int>(v);
            }
        }
        flush_block();

        if (pairs.empty()) return 0;
        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        const int unique_cores = static_cast<int>(pairs.size());
        // Guard against hypervisors that report identical (0,0) for all vCPUs
        if (logical_hint > 2 && logical_hint > unique_cores * 2) return 0;
        return unique_cores;
    }

    // Resolve safe effective core limit from detected topology signals.
    static int resolve_effective_cores(const HardwareTopology& topo,
                                       std::string* limit_source_out = nullptr) {
        int eff = std::max(1, topo.logical_cores);
        std::string src = "logical";

        if (topo.physical_cores > 0 && topo.physical_cores < eff) {
            eff = topo.physical_cores;
            src = "physical";
        }
        if (topo.affinity_cores > 0 && topo.affinity_cores < eff) {
            eff = topo.affinity_cores;
            src = "affinity";
        }
        if (topo.cgroup_quota_cores > 0 && topo.cgroup_quota_cores < eff) {
            eff = topo.cgroup_quota_cores;
            src = "cgroup";
        }
        if (eff > CpuPool::MAX_WORKERS) {
            eff = CpuPool::MAX_WORKERS;
            src = "pool_cap";
        }
        if (eff < 1) eff = 1;
        if (limit_source_out) *limit_source_out = src;
        return eff;
    }

    // Choose streaming probe buffer size large enough to bypass aggregate L3 cache so the
    // probe measures true DRAM (DDR4/DDR5/LPDDR) bandwidth rather than L3 cache hit rate:
    //   < 32 eff cores  ->   64 MiB (laptops/desktops, zero extra RAM/time overhead)
    //   32..95 cores    ->  512 MiB (bypasses single-socket EPYC 9654 384 MiB L3!)
    //   >= 96 cores     -> 1024 MiB (bypasses dual-socket EPYC 9654 768 MiB aggregate L3!)
    static size_t recommended_probe_bytes(int effective_cores) {
        if (effective_cores >= 96) return 1024ULL * 1024ULL * 1024ULL;
        if (effective_cores >= 32) return 512ULL * 1024ULL * 1024ULL;
        return 64ULL * 1024ULL * 1024ULL;
    }

    // Build sorted, unique candidate thread ladder capped at effective cores.
    static std::vector<int> build_candidates(int effective_cores,
                                             int perf_cores = 0,
                                             int max_cap = CpuPool::MAX_WORKERS) {
        const int cap = std::clamp(std::min(effective_cores, max_cap), 1, CpuPool::MAX_WORKERS);
        static constexpr int kBaseLadder[] = {4, 8, 12, 16, 24, 32, 48, 64, 96, 128};
        std::vector<int> cands;
        cands.reserve(12);

        if (cap < 4) {
            cands.push_back(1);
            if (cap >= 2) cands.push_back(2);
        }
        for (int c : kBaseLadder) {
            if (c <= cap) cands.push_back(c);
        }
        if (perf_cores > 0 && perf_cores < cap) {
            cands.push_back(perf_cores);
        }
        cands.push_back(cap);

        std::sort(cands.begin(), cands.end());
        cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
        return cands;
    }

    // Modeled MoE decode step latency (ms, lower is better):
    // Combines sustained weight-streaming bandwidth, CpuPool barrier overhead,
    // and diminishing-returns dequant/SIMD ALU scaling across thread counts.
    static double compute_step_cost_ms(int threads, double bw_gbps, double barrier_us) {
        const double safe_bw  = std::max(0.1, bw_gbps);
        const double safe_bar = std::max(0.0, barrier_us);
        const double safe_t   = static_cast<double>(std::max(1, threads));
        constexpr double kModelStreamGB = 2.0;   // ~2.0 GB active weights streamed per MoE decode step
        constexpr double kModelBarriers = 240.0; // ~240 CpuPool barrier dispatches per step
        constexpr double kAluBaseMs     = 24.0;  // 1-thread dequant/SIMD compute baseline

        const double mem_ms = (kModelStreamGB / safe_bw) * 1000.0;
        const double bar_ms = (kModelBarriers * safe_bar) / 1000.0;
        const double alu_ms = kAluBaseMs / std::pow(safe_t, 0.85);
        return mem_ms + bar_ms + alu_ms;
    }

    // Deterministically select the optimal thread count from probed samples.
    static int select_optimal_threads(const std::vector<ThreadProbeSample>& samples) {
        if (samples.empty()) return 1;
        int best_threads = samples[0].threads;
        double best_cost = samples[0].score_ms > 0.0
            ? samples[0].score_ms
            : compute_step_cost_ms(samples[0].threads, samples[0].bw_gbps, samples[0].barrier_us);

        for (size_t i = 1; i < samples.size(); ++i) {
            const auto& s = samples[i];
            const double cost = s.score_ms > 0.0
                ? s.score_ms
                : compute_step_cost_ms(s.threads, s.bw_gbps, s.barrier_us);
            // Strictly lower cost wins; exact tie prefers smaller thread count for determinism
            if (cost < best_cost - 1e-9 ||
                (std::fabs(cost - best_cost) <= 1e-9 && s.threads < best_threads)) {
                best_cost = cost;
                best_threads = s.threads;
            }
        }
        return std::max(1, best_threads);
    }

    // Recommend speculative draft_k based on sustained memory bandwidth and selected threads.
    static int recommend_draft_k(int selected_threads, double peak_bw_gbps) {
        if (peak_bw_gbps >= 100.0 && selected_threads >= 16) return 5;
        if (peak_bw_gbps >= 50.0  && selected_threads >= 8)  return 4;
        return 3;
    }

    // ------------------------------------------------------------------------
    // Live OS Topology & Cgroup Limit Detection
    // ------------------------------------------------------------------------

    static HardwareTopology detect_topology() {
        HardwareTopology topo;
        const unsigned hw = std::thread::hardware_concurrency();
        topo.logical_cores = hw > 0 ? static_cast<int>(hw) : 1;

#if defined(__APPLE__)
        auto read_sysctl_int = [](const char* name) -> int {
            int val = 0;
            size_t len = sizeof(val);
            if (sysctlbyname(name, &val, &len, nullptr, 0) == 0 && val > 0) {
                return val;
            }
            return 0;
        };
        const int phys = read_sysctl_int("hw.physicalcpu");
        const int perf = read_sysctl_int("hw.perflevel0.physicalcpu");
        if (phys > 0) topo.physical_cores = phys;
        if (perf > 0) topo.perf_cores = perf;
#elif defined(__linux__)
        // 1. OS CPU affinity mask (honors taskset / Docker --cpuset-cpus)
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
            const int aff = CPU_COUNT(&mask);
            if (aff > 0) topo.affinity_cores = aff;
        }

        // 2. Physical cores from /proc/cpuinfo (guarded against broken VM topology)
        {
            std::string cpuinfo;
            if (read_text_file("/proc/cpuinfo", cpuinfo)) {
                topo.physical_cores = parse_linux_cpuinfo_physical_cores(cpuinfo, topo.logical_cores);
            }
        }

        // 3. Cgroup v2 `cpu.max` (walk from container leaf up to root, taking tightest limit)
        int cg_limit = 0;
        auto tighten = [&](int lim) {
            if (lim > 0 && (cg_limit == 0 || lim < cg_limit)) cg_limit = lim;
        };
        std::string proc_cg;
        read_text_file("/proc/self/cgroup", proc_cg);

        const std::string v2_rel = parse_proc_self_cgroup_v2_path(proc_cg);
        if (!v2_rel.empty()) {
            std::string cur = v2_rel;
            for (int depth = 0; depth < 16; ++depth) {
                std::string path = std::string("/sys/fs/cgroup") + (cur == "/" ? "" : cur) + "/cpu.max";
                std::string content;
                if (read_text_file(path, content)) {
                    tighten(parse_cgroup_v2_cpu_max(content));
                }
                if (cur.empty() || cur == "/") break;
                size_t slash = cur.rfind('/');
                cur = (slash == std::string::npos || slash == 0) ? "/" : cur.substr(0, slash);
            }
        }
        {
            std::string root_v2;
            if (read_text_file("/sys/fs/cgroup/cpu.max", root_v2)) {
                tighten(parse_cgroup_v2_cpu_max(root_v2));
            }
        }

        // 4. Cgroup v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us` fallback
        if (cg_limit == 0) {
            const std::string v1_rel = parse_proc_self_cgroup_v1_cpu_path(proc_cg);
            const char* v1_roots[] = {"/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"};
            for (const char* root : v1_roots) {
                auto try_dir = [&](const std::string& dir) {
                    std::string q, p;
                    if (read_text_file(dir + "/cpu.cfs_quota_us", q) &&
                        read_text_file(dir + "/cpu.cfs_period_us", p)) {
                        tighten(parse_cgroup_v1_quota(q, p));
                    }
                };
                if (!v1_rel.empty() && v1_rel != "/") {
                    try_dir(std::string(root) + v1_rel);
                }
                try_dir(root);
            }
        }
        topo.cgroup_quota_cores = cg_limit;
#elif defined(_WIN32)
        DWORD active = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
        if (active > 0) topo.logical_cores = static_cast<int>(active);
#endif

        topo.effective_cores = resolve_effective_cores(topo, &topo.limit_source);
        return topo;
    }

    // ------------------------------------------------------------------------
    // Live Fast Memory-Bandwidth & Barrier Probe (~0.25s)
    // ------------------------------------------------------------------------

    static AutoTuneResult run(const AutoTuneOptions& opts = AutoTuneOptions{}) {
        using Clock = std::chrono::steady_clock;
        const auto t_start = Clock::now();

        AutoTuneResult res;
        res.topology = detect_topology();
        const std::vector<int> candidates = build_candidates(
            res.topology.effective_cores, res.topology.perf_cores, opts.max_threads_cap);

        const size_t effective_probe_bytes = opts.probe_bytes > 0
            ? opts.probe_bytes
            : recommended_probe_bytes(res.topology.effective_cores);
        const size_t min_words = 4096;
        const size_t raw_words = std::max(min_words, (effective_probe_bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t));
        const size_t n_words   = (raw_words + 63ULL) & ~63ULL; // multiple of 64 u64s (512 bytes)
        const size_t total_bytes = n_words * sizeof(uint64_t);

        // Uninitialized allocation avoids single-threaded Socket-0 zero-fill page faults so
        // the parallel first-touch loop below places pages NUMA-locally across both sockets.
        std::unique_ptr<uint64_t[]> buf(new uint64_t[n_words]);

        // Parallel first-touch initialization across max candidate threads to distribute
        // NUMA pages across memory channels and fault pages before timing begins.
        const size_t blocks8 = n_words / 8;
        {
            const int init_nt = candidates.empty() ? 1 : candidates.back();
            std::unique_ptr<CpuPool> init_pool(new CpuPool());
            init_pool->init(init_nt);
            init_pool->run([&](int tid, int nt) {
                const size_t lo = ((blocks8 * static_cast<size_t>(tid)) / static_cast<size_t>(nt)) * 8;
                const size_t hi = ((blocks8 * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt)) * 8;
                uint64_t* dst = buf.get();
                for (size_t i = lo; i < hi; i += 8) {
                    const uint64_t base = static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 1ULL;
                    dst[i + 0] = base;
                    dst[i + 1] = base ^ 0x1111111111111111ULL;
                    dst[i + 2] = base ^ 0x2222222222222222ULL;
                    dst[i + 3] = base ^ 0x3333333333333333ULL;
                    dst[i + 4] = base ^ 0x4444444444444444ULL;
                    dst[i + 5] = base ^ 0x5555555555555555ULL;
                    dst[i + 6] = base ^ 0x6666666666666666ULL;
                    dst[i + 7] = base ^ 0x7777777777777777ULL;
                }
            });
        }

        struct alignas(64) ThreadSink {
            uint64_t val = 0;
        };
        std::vector<ThreadSink> sinks(CpuPool::MAX_WORKERS);
        volatile uint64_t anti_opt_sink = 0;

        const double per_cand_budget_ms = std::max(
            8.0, (opts.max_total_ms * 0.80) / static_cast<double>(std::max<size_t>(1, candidates.size())));
        const int min_passes    = std::max(1, opts.min_bw_passes);
        const int max_passes    = std::max(min_passes, opts.max_bw_passes);
        const int barrier_iters = std::max(16, opts.barrier_iters);
        const uint64_t* src     = buf.get();

        res.samples.reserve(candidates.size());

        for (int nt : candidates) {
            std::unique_ptr<CpuPool> pool(new CpuPool());
            pool->init(nt);

            // Warmup dispatch: wake all workers out of condvar sleep before timing
            pool->run([&](int tid, int nthreads) {
                const size_t lo = ((blocks8 * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads)) * 8;
                const size_t slice_hi = ((blocks8 * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads)) * 8;
                const size_t hi = std::min(slice_hi, lo + 4096);
                uint64_t acc = 0;
                for (size_t i = lo; i < hi; i += 4) {
                    acc += src[i] + src[i + 1] + src[i + 2] + src[i + 3];
                }
                sinks[tid].val = acc;
            });

            // 1. Sustained streaming read bandwidth sweep (best pass = STREAM convention)
            double best_pass_sec = 1e9;
            const auto cand_t0 = Clock::now();
            for (int p = 0; p < max_passes; ++p) {
                const auto p0 = Clock::now();
                pool->run([&](int tid, int nthreads) {
                    const size_t chunk_lo = ((n_words / 8) * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads) * 8;
                    const size_t chunk_hi = ((n_words / 8) * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads) * 8;
                    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    for (size_t i = chunk_lo; i < chunk_hi; i += 8) {
                        s0 += src[i + 0] + src[i + 4];
                        s1 += src[i + 1] + src[i + 5];
                        s2 += src[i + 2] + src[i + 6];
                        s3 += src[i + 3] + src[i + 7];
                    }
                    sinks[tid].val = s0 ^ s1 ^ s2 ^ s3;
                });
                const auto p1 = Clock::now();
                const double pass_sec = std::chrono::duration<double>(p1 - p0).count();
                if (pass_sec < best_pass_sec) best_pass_sec = pass_sec;

                uint64_t fold = 0;
                for (int t = 0; t < nt; ++t) fold ^= sinks[t].val;
                anti_opt_sink = anti_opt_sink ^ fold;

                const double cand_ms = std::chrono::duration<double, std::milli>(p1 - cand_t0).count();
                if (p + 1 >= min_passes && cand_ms >= per_cand_budget_ms) break;
            }

            const double bw_gbps = (static_cast<double>(total_bytes) / std::max(1e-9, best_pass_sec)) / 1e9;

            // 2. CpuPool barrier synchronization latency probe
            const auto b0 = Clock::now();
            for (int it = 0; it < barrier_iters; ++it) {
                pool->run([&](int tid, int /*nthreads*/) {
                    sinks[tid].val += 1ULL;
                });
            }
            const auto b1 = Clock::now();
            const double barrier_us =
                std::chrono::duration<double, std::micro>(b1 - b0).count() /
                static_cast<double>(barrier_iters);

            uint64_t bfold = 0;
            for (int t = 0; t < nt; ++t) bfold ^= sinks[t].val;
            anti_opt_sink = anti_opt_sink ^ bfold;

            ThreadProbeSample sample;
            sample.threads    = nt;
            sample.bw_gbps    = bw_gbps;
            sample.barrier_us = barrier_us;
            sample.score_ms   = compute_step_cost_ms(nt, bw_gbps, barrier_us);
            res.samples.push_back(sample);

            if (bw_gbps > res.peak_bw_gbps) {
                res.peak_bw_gbps    = bw_gbps;
                res.peak_bw_threads = nt;
            }
        }

        (void)anti_opt_sink;
        res.selected_threads    = select_optimal_threads(res.samples);
        res.recommended_draft_k = recommend_draft_k(res.selected_threads, res.peak_bw_gbps);
        res.elapsed_ms          = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        return res;
    }

private:
    static bool read_text_file(const std::string& path, std::string& out) {
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        out = oss.str();
        return true;
    }
};

} // namespace orochi::cpu_moe
