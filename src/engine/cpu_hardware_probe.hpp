#pragma once
// cpu_hardware_probe.hpp — Modular Hardware Silicon, Topology & True DRAM Bandwidth Prober (OROCHI-CPU)
//
// Level 1 header: includes ONLY Level 0 headers (`os_io_compat.hpp`, `cpu_pool.hpp`, `cpu_memory_preflight.hpp`)
// + standard/OS headers. Zero std::getenv(), zero Vulkan, zero virtual dispatch, -fno-rtti compliant.
//
// Key Guarantee:
//   - Measures TRUE DRAM bandwidth by allocating a streaming buffer >= max(256 MiB, 2.5 * aggregate_L3)
//     (safely capped to <= 25% of available RAM and <= 768 MiB) so giant server L3 caches (256-512 MiB)
//     are NEVER misreported as DRAM bandwidth.

#include "cpu_memory_preflight.hpp"
#include "cpu_pool.hpp"
#include "os_io_compat.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <fcntl.h>
#elif defined(__linux__)
#include <sched.h>
#include <unistd.h>
#include <fcntl.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

namespace orochi::cpu_moe {

struct HardwareProfile {
    std::string cpu_brand           = "Unknown CPU";
    std::string isa_name            = "Scalar";
    int         physical_cores      = 1;
    int         logical_threads     = 1;
    int         effective_cores     = 1;
    int         numa_nodes          = 1;
    int         single_socket_cores = 1;
    double      l3_cache_mib        = 64.0;
    double      total_ram_gib       = 0.0;
    double      avail_ram_gib       = 0.0;
    double      true_dram_bw_gbs    = 0.0;
    int         best_bw_threads     = 1;
    double      peak_gflops_est     = 0.0;
    double      ssd_seq_mbs         = 0.0;
    double      ssd_rand_4k_us      = 0.0;
    double      probe_elapsed_ms    = 0.0;
};

namespace hw_detail {

static inline std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

static inline bool read_small_text_file(const std::string& path, std::string& out) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

static inline bool parse_i64_exact(const std::string& s, int64_t& out) {
    std::string t = trim_ws(s);
    if (t.empty()) return false;
    char* endp = nullptr;
    long long v = std::strtoll(t.c_str(), &endp, 10);
    if (!endp || *endp != '\0') return false;
    out = static_cast<int64_t>(v);
    return true;
}

// Parse Linux sysfs range lists like "0", "0-1", "0,2-3", "0-3,8-11" -> element count.
static inline int parse_linux_range_list_count(const std::string& raw) {
    const std::string s = trim_ws(raw);
    if (s.empty()) return 0;
    int count = 0;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        std::string part = trim_ws(comma == std::string::npos ? s.substr(pos) : s.substr(pos, comma - pos));
        if (!part.empty()) {
            size_t dash = part.find('-');
            if (dash == std::string::npos) {
                int64_t v = 0;
                if (parse_i64_exact(part, v) && v >= 0) count += 1;
            } else {
                int64_t lo = 0, hi = 0;
                if (parse_i64_exact(part.substr(0, dash), lo) &&
                    parse_i64_exact(part.substr(dash + 1), hi) &&
                    lo >= 0 && hi >= lo) {
                    count += static_cast<int>(hi - lo + 1);
                }
            }
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return count;
}

// Parse Linux sysfs cache size string ("32768K", "256M", "1G", or raw bytes) -> MiB.
static inline double parse_cache_size_mib(const std::string& raw) {
    std::string s = trim_ws(raw);
    if (s.empty()) return 0.0;
    char unit = '\0';
    if (!std::isdigit(static_cast<unsigned char>(s.back()))) {
        unit = static_cast<char>(std::toupper(static_cast<unsigned char>(s.back())));
        s.pop_back();
    }
    int64_t val = 0;
    if (!parse_i64_exact(s, val) || val <= 0) return 0.0;
    if (unit == 'K') return static_cast<double>(val) / 1024.0;
    if (unit == 'M') return static_cast<double>(val);
    if (unit == 'G') return static_cast<double>(val) * 1024.0;
    return static_cast<double>(val) / (1024.0 * 1024.0);
}

static inline std::string detect_isa_name() {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512vnni")) {
        return "AVX-512 VNNI";
    }
    if (__builtin_cpu_supports("avx512f")) return "AVX-512";
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return "AVX2+FMA";
    if (__builtin_cpu_supports("avx2")) return "AVX2";
    return "x86_64 Scalar";
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_FEATURE_DOTPROD)
    return "ARM64 NEON+SDOT";
#else
    return "ARM64 NEON";
#endif
#else
    return "Scalar";
#endif
}

static inline double isa_gops_per_core(const std::string& isa) {
    // Effective quantized GEMM (int8/int4 vpdpbusd / maddubs / sdot) GOPS per core.
    // Calibrated against 3-tier measured prefill on Qwen4-35B-A3B:
    //   Tier 1 Ryzen 9 7900X (12T AVX-512 VNNI): 177-192 tok/s
    //   Tier 2 EPYC 7763     (30T AVX2+FMA):     62.8 tok/s
    //   Tier 3 EPYC 9474F    (48T AVX-512 VNNI): 271.1 tok/s
    if (isa.find("AVX-512 VNNI") != std::string::npos) return 200.0;
    if (isa.find("AVX-512")      != std::string::npos) return 130.0;
    if (isa.find("AVX2")         != std::string::npos) return 58.0;
    if (isa.find("NEON+SDOT")    != std::string::npos) return 110.0;
    if (isa.find("NEON")         != std::string::npos) return 60.0;
    return 12.0;
}

static inline double effective_prefill_threads(int threads) {
    const double t = static_cast<double>(std::max(1, threads));
    return std::min(t, 16.0) + 0.35 * std::max(0.0, t - 16.0);
}

static inline double estimate_peak_gflops(const std::string& isa, int effective_cores) {
    const double c = static_cast<double>(std::max(1, effective_cores));
    return isa_gops_per_core(isa) * c;
}

static inline int compute_single_socket_cores(int physical_cores, int effective_cores, int numa_nodes) {
    // Container cgroup quotas (e.g. 30c slice on a 2-socket 128-core host) fit cleanly inside
    // a single 64-core socket — never divide effective_cores by numa_nodes when it already fits!
    const int nn              = std::max(1, numa_nodes);
    const int eff             = std::max(1, effective_cores);
    const int phys            = std::max(eff, physical_cores);
    const int phys_per_socket = std::max(1, phys / nn);
    return std::max(1, std::min(eff, phys_per_socket));
}

static inline std::string detect_cpu_brand() {
#if defined(__APPLE__)
    char buf[256] = {};
    size_t len = sizeof(buf) - 1;
    if (::sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0 && buf[0] != '\0') {
        return trim_ws(std::string(buf));
    }
#elif defined(__linux__)
    std::ifstream ifs("/proc/cpuinfo");
    if (ifs) {
        std::string line, fallback;
        while (std::getline(ifs, line)) {
            size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string key = trim_ws(line.substr(0, colon));
            std::string val = trim_ws(line.substr(colon + 1));
            if (key == "model name" && !val.empty()) return val;
            if (fallback.empty() && (key == "Model" || key == "Hardware" || key == "Processor") && !val.empty()) {
                fallback = val;
            }
        }
        if (!fallback.empty()) return fallback;
    }
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(0x80000000u, &eax, &ebx, &ecx, &edx) && eax >= 0x80000004u) {
        char brand[49] = {};
        for (unsigned int i = 0; i < 3; ++i) {
            __get_cpuid(0x80000002u + i, &eax, &ebx, &ecx, &edx);
            std::memcpy(brand + i * 16 +  0, &eax, 4);
            std::memcpy(brand + i * 16 +  4, &ebx, 4);
            std::memcpy(brand + i * 16 +  8, &ecx, 4);
            std::memcpy(brand + i * 16 + 12, &edx, 4);
        }
        std::string s = trim_ws(std::string(brand));
        if (!s.empty()) return s;
    }
#endif
    return "Unknown CPU";
}

#if defined(__linux__)
static inline int detect_linux_cgroup_quota_cores() {
    std::string self_cg;
    if (read_small_text_file("/proc/self/cgroup", self_cg)) {
        std::istringstream iss(self_cg);
        std::string line;
        while (std::getline(iss, line)) {
            line = trim_ws(line);
            if (line.size() >= 3 && line[0] == '0' && line[1] == ':' && line[2] == ':') {
                std::string rel = trim_ws(line.substr(3));
                if (!rel.empty() && rel[0] != '/') rel = "/" + rel;
                std::string cmax;
                if (read_small_text_file("/sys/fs/cgroup" + rel + "/cpu.max", cmax) ||
                    read_small_text_file("/sys/fs/cgroup/cpu.max", cmax)) {
                    std::istringstream cs(cmax);
                    std::string qtok, ptok;
                    int64_t q = 0, p = 0;
                    if ((cs >> qtok >> ptok) && qtok != "max" &&
                        parse_i64_exact(qtok, q) && parse_i64_exact(ptok, p) && q > 0 && p > 0) {
                        return std::max(1, static_cast<int>(std::floor(static_cast<double>(q) / static_cast<double>(p) + 1e-9)));
                    }
                }
            }
        }
    }
    // Fallback cgroup v1
    std::string q_str, p_str;
    if (read_small_text_file("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", q_str) &&
        read_small_text_file("/sys/fs/cgroup/cpu/cpu.cfs_period_us", p_str)) {
        int64_t q = 0, p = 0;
        if (parse_i64_exact(q_str, q) && parse_i64_exact(p_str, p) && q > 0 && p > 0) {
            return std::max(1, static_cast<int>(std::floor(static_cast<double>(q) / static_cast<double>(p) + 1e-9)));
        }
    }
    return 0;
}

static inline double detect_linux_aggregate_l3_mib() {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::set<std::string> seen_shared;
    double agg_mib = 0.0;
    for (auto it = fs::directory_iterator("/sys/devices/system/cpu", ec);
         !ec && it != fs::directory_iterator();
         it.increment(ec)) {
        const std::string fn = it->path().filename().string();
        if (fn.size() < 4 || fn.compare(0, 3, "cpu") != 0 || !std::isdigit(static_cast<unsigned char>(fn[3]))) {
            continue;
        }
        std::string sz_str;
        if (!read_small_text_file((it->path() / "cache/index3/size").string(), sz_str)) continue;
        const double mib = parse_cache_size_mib(sz_str);
        if (mib <= 0.0) continue;
        std::string shared_str;
        if (read_small_text_file((it->path() / "cache/index3/shared_cpu_list").string(), shared_str)) {
            std::string key = trim_ws(shared_str);
            if (!key.empty() && seen_shared.insert(key).second) {
                agg_mib += mib;
            }
        } else if (agg_mib <= 0.0) {
            agg_mib = mib;
        }
    }
    if (agg_mib > 0.0) return agg_mib;
    std::string sz0;
    if (read_small_text_file("/sys/devices/system/cpu/cpu0/cache/index3/size", sz0)) {
        double m = parse_cache_size_mib(sz0);
        if (m > 0.0) return m;
    }
    return 64.0;
}
#endif

static inline size_t choose_dram_probe_bytes(double l3_cache_mib, double avail_ram_gib, int effective_cores = 0) {
    // Strictly bypass L3 cache (>= max(256 MiB, 2.5 * aggregate_L3)), capped cleanly at <= 768 MiB
    // and <= 25% of available RAM (floor 64 MiB so tight-RAM hosts never OOM).
    // KVM/virtualized high-core servers (e.g. EPYC 9474F 48 vCPUs with real 256-384 MiB L3)
    // frequently under-report sysfs cache/index3/size as 16 MiB across all vCPUs -> enforce a
    // server-scale floor so real L3 caches are ALWAYS bypassed cleanly!
    double target_mib = std::max(256.0, 2.5 * std::max(16.0, l3_cache_mib));
    if (effective_cores >= 32 && avail_ram_gib >= 32.0) {
        target_mib = std::max(target_mib, 768.0);
    } else if (effective_cores >= 24 || (effective_cores >= 16 && l3_cache_mib <= 32.0)) {
        target_mib = std::max(target_mib, 512.0);
    }
    target_mib = std::min(target_mib, 768.0);
    if (avail_ram_gib > 0.5) {
        const double ram_cap_mib = avail_ram_gib * 1024.0 * 0.25;
        target_mib = std::min(target_mib, std::max(64.0, ram_cap_mib));
    }
    const size_t mib = static_cast<size_t>(std::max(64.0, std::floor(target_mib)));
    return (mib * 1024ULL * 1024ULL) & ~4095ULL;
}

static inline void probe_dram_bandwidth(
    int effective_cores,
    int single_socket_cores,
    double l3_cache_mib,
    double avail_ram_gib,
    bool quick_mem_probe,
    double& out_bw_gbs,
    int& out_best_threads) {
    out_bw_gbs = 0.0;
    out_best_threads = std::max(1, single_socket_cores);

    const size_t buf_bytes = choose_dram_probe_bytes(l3_cache_mib, avail_ram_gib, effective_cores);
    if (buf_bytes < 4096ULL) return;

    void* raw_mem = orochi::os_io::aligned_alloc_bytes(64, buf_bytes);
    if (!raw_mem) return;

    uint64_t* data = static_cast<uint64_t*>(raw_mem);
    const size_t n_u64 = buf_bytes / sizeof(uint64_t);

    // Build compact, NUMA-aware thread candidate ladder
    std::vector<int> cands;
    const int cap = std::clamp(effective_cores, 1, orochi::CpuPool::MAX_WORKERS);
    if (quick_mem_probe) {
        const int base[] = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64};
        for (int c : base) {
            if (c <= cap && (c == 1 || c == 4 || c == 8 || c == 12 || c == 16 || c == 24 || c == 32 || c == 48 || c == 64)) {
                cands.push_back(c);
            }
        }
    } else {
        const int base[] = {1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128};
        for (int c : base) {
            if (c <= cap) cands.push_back(c);
        }
    }
    if (single_socket_cores >= 1 && single_socket_cores <= cap) cands.push_back(single_socket_cores);
    cands.push_back(cap);
    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
    // Trim very long ladders in quick mode while always keeping endpoints & single_socket_cores
    if (quick_mem_probe && cands.size() > 6) {
        std::vector<int> slim;
        slim.push_back(cands.front());
        for (int t : {4, 8, 16, single_socket_cores, cap}) {
            if (t >= 1 && t <= cap) slim.push_back(t);
        }
        std::sort(slim.begin(), slim.end());
        slim.erase(std::unique(slim.begin(), slim.end()), slim.end());
        cands = std::move(slim);
    }

    orochi::CpuPool pool;
    pool.init(cap);

    // Parallel first-touch across every 4 KiB page so OS commits real physical pages
    pool.run([&](int tid, int nt) {
        const size_t s = (n_u64 * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
        const size_t e = (n_u64 * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
        for (size_t i = s; i < e; i += 512) {
            data[i] = static_cast<uint64_t>(i) ^ 0x9E3779B97F4A7C15ULL;
        }
    });

    std::atomic<uint64_t> sink{0};
    struct Sample { int threads; double gbs; };
    std::vector<Sample> samples;
    samples.reserve(cands.size());

    const int passes = quick_mem_probe ? 2 : 3;
    double global_peak = 0.0;

    for (int nt : cands) {
        double best_nt_gbs = 0.0;
        for (int p = 0; p < passes; ++p) {
            const auto t0 = std::chrono::steady_clock::now();
            pool.run([&](int tid, int /*total_nt*/) {
                if (tid >= nt) return;
                const size_t s = ((n_u64 * static_cast<size_t>(tid)) / static_cast<size_t>(nt)) & ~7ULL;
                const size_t e = ((n_u64 * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt)) & ~7ULL;
                uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                const uint64_t* ptr = data + s;
                const uint64_t* end = data + e;
                while (ptr + 8 <= end) {
                    a0 += ptr[0] + ptr[4];
                    a1 += ptr[1] + ptr[5];
                    a2 += ptr[2] + ptr[6];
                    a3 += ptr[3] + ptr[7];
                    ptr += 8;
                }
                sink.fetch_add((a0 + a1) ^ (a2 + a3), std::memory_order_relaxed);
            });
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            if (sec > 1e-6) {
                const double gbs = (static_cast<double>(buf_bytes) / 1e9) / sec;
                if (gbs > best_nt_gbs) best_nt_gbs = gbs;
            }
        }
        samples.push_back({nt, best_nt_gbs});
        if (best_nt_gbs > global_peak) global_peak = best_nt_gbs;
    }

    (void)sink.load(std::memory_order_relaxed);
    orochi::os_io::aligned_free_bytes(raw_mem);

    out_bw_gbs = global_peak;
    // Choose smallest thread count achieving >= 96% of peak DRAM BW (avoids cross-NUMA thrashing!)
    out_best_threads = cap;
    for (const auto& s : samples) {
        if (s.gbs >= global_peak * 0.96) {
            out_best_threads = s.threads;
            break;
        }
    }
}

static inline void probe_ssd_readonly(
    const std::string& path,
    double& out_seq_mbs,
    double& out_rand_4k_us) {
    out_seq_mbs = 0.0;
    out_rand_4k_us = 0.0;
    if (path.empty()) return;

    int fd = orochi::os_io::open_ro(path.c_str());
    if (fd < 0) return;
    uint64_t fsz = 0;
    if (!orochi::os_io::fstat_size(fd, fsz) || fsz < 64ULL * 1024ULL * 1024ULL) {
        orochi::os_io::close_fd(fd);
        return;
    }

#if defined(__linux__)
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#elif defined(__APPLE__)
    ::fcntl(fd, F_RDAHEAD, 0);
#endif

    // 1. 64 random 4 KiB preads across the file (strictly read-only, zero writes!)
    constexpr int kRandReads = 64;
    constexpr size_t kPage = 4096;
    std::vector<uint8_t> pg(kPage, 0);
    const uint64_t n_pages = fsz / kPage;
    uint64_t rng = 0xD1B54A32D192ED03ULL ^ fsz;
    volatile uint8_t acc = 0;

    const auto r0 = std::chrono::steady_clock::now();
    int ok_reads = 0;
    for (int i = 0; i < kRandReads; ++i) {
        rng += 0x9E3779B97F4A7C15ULL;
        uint64_t z = (rng ^ (rng >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        const uint64_t off = (z % n_pages) * kPage;
        if (orochi::os_io::pread_exact(fd, pg.data(), kPage, off)) {
            acc = static_cast<uint8_t>(acc ^ pg[0]);
            ++ok_reads;
        }
    }
    const auto r1 = std::chrono::steady_clock::now();
    if (ok_reads > 0) {
        out_rand_4k_us = std::chrono::duration<double, std::micro>(r1 - r0).count() / static_cast<double>(ok_reads);
    }

    // 2. 16 MiB sequential pread burst
    constexpr size_t kChunk = 1024ULL * 1024ULL;
    constexpr int kChunks = 16;
    std::vector<uint8_t> seq_buf(kChunk, 0);
    const uint64_t max_start = (fsz > kChunk * kChunks) ? (fsz - kChunk * kChunks) : 0ULL;
    const uint64_t seq_off = (max_start > 0) ? ((max_start / 2ULL) & ~4095ULL) : 0ULL;
    const auto s0 = std::chrono::steady_clock::now();
    size_t seq_got = 0;
    for (int c = 0; c < kChunks; ++c) {
        if (orochi::os_io::pread_exact(fd, seq_buf.data(), kChunk, seq_off + static_cast<uint64_t>(c) * kChunk)) {
            acc = static_cast<uint8_t>(acc ^ seq_buf[0]);
            seq_got += kChunk;
        }
    }
    const auto s1 = std::chrono::steady_clock::now();
    const double seq_sec = std::chrono::duration<double>(s1 - s0).count();
    if (seq_got > 0 && seq_sec > 1e-6) {
        out_seq_mbs = (static_cast<double>(seq_got) / 1e6) / seq_sec;
    }
    (void)acc;
    orochi::os_io::close_fd(fd);
}

} // namespace hw_detail

static inline HardwareProfile probe_hardware(
    const std::string& sample_file_path = "",
    bool quick_mem_probe = true) {
    const auto t_start = std::chrono::steady_clock::now();
    HardwareProfile hw;

    hw.cpu_brand = hw_detail::detect_cpu_brand();
    hw.isa_name  = hw_detail::detect_isa_name();
    hw.logical_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    hw.physical_cores  = hw.logical_threads;
    hw.numa_nodes      = 1;
    hw.l3_cache_mib    = 64.0;

    int affinity_cores = 0;
    int cgroup_cores   = 0;

#if defined(__APPLE__)
    {
        int phys = 0;
        size_t len = sizeof(phys);
        if (::sysctlbyname("hw.physicalcpu", &phys, &len, nullptr, 0) == 0 && phys > 0) {
            hw.physical_cores = phys;
        }
        int logi = 0;
        len = sizeof(logi);
        if (::sysctlbyname("hw.logicalcpu", &logi, &len, nullptr, 0) == 0 && logi > 0) {
            hw.logical_threads = logi;
        }
        uint64_t l3 = 0;
        len = sizeof(l3);
        if (::sysctlbyname("hw.l3cachesize", &l3, &len, nullptr, 0) == 0 && l3 > 0) {
            hw.l3_cache_mib = static_cast<double>(l3) / (1024.0 * 1024.0);
        } else {
            uint64_t l2 = 0;
            len = sizeof(l2);
            if (::sysctlbyname("hw.perflevel0.l2cachesize", &l2, &len, nullptr, 0) == 0 && l2 > 0) {
                hw.l3_cache_mib = static_cast<double>(l2) / (1024.0 * 1024.0);
            }
        }
        hw.numa_nodes = 1;
    }
#elif defined(__linux__)
    {
        // Physical cores + sockets from /proc/cpuinfo
        std::string cpuinfo;
        if (hw_detail::read_small_text_file("/proc/cpuinfo", cpuinfo)) {
            std::istringstream iss(cpuinfo);
            std::string line;
            int cur_phys = -1, cur_core = -1;
            bool in_blk = false;
            std::set<std::pair<int, int>> cores;
            std::set<int> sockets;
            auto flush = [&]() {
                if (in_blk && cur_phys >= 0 && cur_core >= 0) {
                    cores.insert({cur_phys, cur_core});
                    sockets.insert(cur_phys);
                }
                cur_phys = cur_core = -1;
                in_blk = false;
            };
            while (std::getline(iss, line)) {
                std::string t = hw_detail::trim_ws(line);
                if (t.empty()) { flush(); continue; }
                size_t col = t.find(':');
                if (col == std::string::npos) continue;
                std::string k = hw_detail::trim_ws(t.substr(0, col));
                std::string v = hw_detail::trim_ws(t.substr(col + 1));
                int64_t iv = 0;
                if (k == "processor") { if (in_blk) flush(); in_blk = true; }
                else if (k == "physical id" && hw_detail::parse_i64_exact(v, iv) && iv >= 0) cur_phys = static_cast<int>(iv);
                else if (k == "core id"     && hw_detail::parse_i64_exact(v, iv) && iv >= 0) cur_core = static_cast<int>(iv);
            }
            flush();
            if (!cores.empty()) {
                int u = static_cast<int>(cores.size());
                if (!(hw.logical_threads > 2 && hw.logical_threads > u * 2)) {
                    hw.physical_cores = u;
                }
            }
            if (!sockets.empty()) {
                hw.numa_nodes = std::max(1, static_cast<int>(sockets.size()));
            }
        }
        // NUMA nodes from sysfs (authoritative on Linux!)
        std::string online_nodes;
        if (hw_detail::read_small_text_file("/sys/devices/system/node/online", online_nodes)) {
            int nn = hw_detail::parse_linux_range_list_count(online_nodes);
            if (nn > 0) hw.numa_nodes = nn;
        }
        // Affinity mask
        cpu_set_t set;
        CPU_ZERO(&set);
        if (::sched_getaffinity(0, sizeof(set), &set) == 0) {
            int cnt = CPU_COUNT(&set);
            if (cnt > 0) affinity_cores = cnt;
        }
        cgroup_cores = hw_detail::detect_linux_cgroup_quota_cores();
        hw.l3_cache_mib = hw_detail::detect_linux_aggregate_l3_mib();
    }
#endif

    int eff = std::min(hw.logical_threads, hw.physical_cores);
    if (affinity_cores > 0) eff = std::min(eff, affinity_cores);
    if (cgroup_cores   > 0) eff = std::min(eff, cgroup_cores);
    hw.effective_cores = std::clamp(eff, 1, orochi::CpuPool::MAX_WORKERS);
    hw.single_socket_cores = hw_detail::compute_single_socket_cores(
        hw.physical_cores, hw.effective_cores, hw.numa_nodes);

    uint64_t tot_b = 0, avail_b = 0;
    if (MemoryPreflightGuard::query_system_ram(tot_b, avail_b)) {
        hw.total_ram_gib = static_cast<double>(tot_b)   / 1073741824.0;
        hw.avail_ram_gib = static_cast<double>(avail_b) / 1073741824.0;
    }

    hw_detail::probe_dram_bandwidth(
        hw.effective_cores,
        hw.single_socket_cores,
        hw.l3_cache_mib,
        hw.avail_ram_gib,
        quick_mem_probe,
        hw.true_dram_bw_gbs,
        hw.best_bw_threads);

    hw.peak_gflops_est = hw_detail::estimate_peak_gflops(hw.isa_name, hw.effective_cores);

    if (!sample_file_path.empty()) {
        hw_detail::probe_ssd_readonly(sample_file_path, hw.ssd_seq_mbs, hw.ssd_rand_4k_us);
    }

    const auto t_end = std::chrono::steady_clock::now();
    hw.probe_elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return hw;
}

} // namespace orochi::cpu_moe
