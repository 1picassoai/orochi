#pragma once
// cpu_pool.hpp — Low-latency spin/condvar CPU worker pool for Dual-Brain parallel execution
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define OROCHI_CPU_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(_M_ARM64)
#define OROCHI_CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define OROCHI_CPU_PAUSE() std::this_thread::yield()
#endif
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace orochi {

struct CpuTopologyEntry {
    int logical_cpu = -1;
    int socket_id   = 0;
    int core_id     = 0;
};

struct CpuPool {
    static constexpr int MAX_WORKERS = 128;
    struct alignas(64) WorkerDone {
        std::atomic<uint64_t> epoch{0};
    };

    int n_threads = 1;
    int detected_sockets = 1;
    std::vector<std::thread> workers;
    CpuPool* shared_pool_ = nullptr;
    void (*fn_trampoline)(void*, int, int) = nullptr;
    void* fn_ctx = nullptr;
    alignas(64) std::atomic<uint64_t> epoch{0};
    alignas(64) std::atomic<int> sleeping{0};
    WorkerDone worker_done_[MAX_WORKERS];
    std::atomic<bool> stop{false};
    std::mutex cv_mu;
    std::condition_variable cv;
#if defined(__linux__)
    bool had_orig_affinity_ = false;
    cpu_set_t orig_affinity_{};

    static bool get_initial_allowed_affinity(cpu_set_t& out) {
        static const struct InitMask {
            bool ok = false;
            cpu_set_t mask{};
            InitMask() {
                CPU_ZERO(&mask);
                ok = (sched_getaffinity(0, sizeof(mask), &mask) == 0);
            }
        } init_mask;
        if (!init_mask.ok) return false;
        out = init_mask.mask;
        return true;
    }
#endif

    // Parse (processor, physical id, core id) entries from Linux /proc/cpuinfo.
    // Pure, deterministic helper (unit-testable on all platforms).
    static std::vector<CpuTopologyEntry> parse_linux_cpuinfo_topology(const std::string& content) {
        auto trim = [](const std::string& s) -> std::string {
            size_t b = 0;
            while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
            size_t e = s.size();
            while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
            return s.substr(b, e - b);
        };
        auto parse_i32 = [](const std::string& tok, int& out) -> bool {
            if (tok.empty()) return false;
            char* endp = nullptr;
            long v = std::strtol(tok.c_str(), &endp, 10);
            if (!endp || *endp != '\0' || v < 0) return false;
            out = static_cast<int>(v);
            return true;
        };

        std::istringstream iss(content);
        std::string line;
        std::vector<CpuTopologyEntry> out;
        int cur_proc = -1;
        int cur_sock = -1;
        int cur_core = -1;
        bool in_block = false;

        auto flush = [&]() {
            if (in_block && cur_proc >= 0 && cur_sock >= 0 && cur_core >= 0) {
                out.push_back(CpuTopologyEntry{cur_proc, cur_sock, cur_core});
            }
            cur_proc = -1;
            cur_sock = -1;
            cur_core = -1;
            in_block = false;
        };

        while (std::getline(iss, line)) {
            const std::string t = trim(line);
            if (t.empty()) {
                flush();
                continue;
            }
            const size_t colon = t.find(':');
            if (colon == std::string::npos) continue;
            const std::string key = trim(t.substr(0, colon));
            const std::string val = trim(t.substr(colon + 1));
            if (key == "processor") {
                if (in_block) flush();
                in_block = true;
                parse_i32(val, cur_proc);
            } else if (key == "physical id") {
                parse_i32(val, cur_sock);
            } else if (key == "core id") {
                parse_i32(val, cur_core);
            }
        }
        flush();
        return out;
    }

    // Plan NUMA-balanced, CCD-strided physical-core CPU pinning for `n_threads`.
    // Spreads threads evenly across all sockets (50/50 on dual-socket EPYC) and strides
    // evenly across physical cores within each socket to saturate all CCDs & DDR5 channels
    // while avoiding SMT siblings. Returns empty vector when pinning should be skipped
    // (small single-socket <32C hosts, broken VM topology, or insufficient allowed CPUs).
    static std::vector<int> plan_numa_affinity(const std::vector<CpuTopologyEntry>& entries,
                                               int n_threads) {
        if (n_threads <= 1 || entries.empty()) return {};

        std::vector<CpuTopologyEntry> sorted = entries;
        std::sort(sorted.begin(), sorted.end(), [](const CpuTopologyEntry& a, const CpuTopologyEntry& b) {
            if (a.socket_id != b.socket_id) return a.socket_id < b.socket_id;
            if (a.core_id != b.core_id) return a.core_id < b.core_id;
            return a.logical_cpu < b.logical_cpu;
        });
        sorted.erase(std::unique(sorted.begin(), sorted.end(), [](const CpuTopologyEntry& a, const CpuTopologyEntry& b) {
            return a.logical_cpu == b.logical_cpu;
        }), sorted.end());

        if (static_cast<int>(sorted.size()) < n_threads) return {};

        struct SocketBucket {
            int socket_id = 0;
            std::vector<int> phys;
            std::vector<int> smt;
        };
        std::vector<SocketBucket> sockets;
        size_t total_phys = 0;

        for (const auto& e : sorted) {
            if (sockets.empty() || sockets.back().socket_id != e.socket_id) {
                sockets.push_back(SocketBucket{e.socket_id, {}, {}});
            }
        }
        size_t idx = 0;
        for (auto& sb : sockets) {
            int prev_core = -1;
            while (idx < sorted.size() && sorted[idx].socket_id == sb.socket_id) {
                if (sorted[idx].core_id != prev_core) {
                    sb.phys.push_back(sorted[idx].logical_cpu);
                    prev_core = sorted[idx].core_id;
                    ++total_phys;
                } else {
                    sb.smt.push_back(sorted[idx].logical_cpu);
                }
                ++idx;
            }
        }

        // Guard against virtualized /proc/cpuinfo where all vCPUs report (0,0)
        if (sorted.size() > 2 && sorted.size() > total_phys * 2) return {};
        // Zero behavioral impact on small single-socket (8-16C) machines
        if (sockets.size() <= 1 && total_phys < 32) return {};

        // Distribute threads evenly across sockets (water-filling for asymmetric cpusets)
        std::vector<size_t> quota(sockets.size(), 0);
        size_t remaining = static_cast<size_t>(n_threads);
        while (remaining > 0) {
            bool progressed = false;
            for (size_t s = 0; s < sockets.size() && remaining > 0; ++s) {
                const size_t cap_s = sockets[s].phys.size() + sockets[s].smt.size();
                if (quota[s] < cap_s) {
                    ++quota[s];
                    --remaining;
                    progressed = true;
                }
            }
            if (!progressed) break;
        }

        // Emit socket-partitioned, CCD-strided physical cores (100% NUMA-local for contiguous row splits)
        std::vector<int> plan;
        plan.reserve(static_cast<size_t>(n_threads));
        for (size_t s = 0; s < sockets.size(); ++s) {
            const auto& sb = sockets[s];
            const size_t q = quota[s];
            const size_t k_phys = std::min(q, sb.phys.size());
            for (size_t j = 0; j < k_phys; ++j) {
                const size_t pick = (j * sb.phys.size()) / k_phys;
                plan.push_back(sb.phys[pick]);
            }
            const size_t k_smt = std::min(q - k_phys, sb.smt.size());
            for (size_t j = 0; j < k_smt; ++j) {
                const size_t pick = (j * sb.smt.size()) / k_smt;
                plan.push_back(sb.smt[pick]);
            }
        }
        return static_cast<int>(plan.size()) == n_threads ? plan : std::vector<int>{};
    }

    void shutdown_workers() {
        if (workers.empty()) return;
        {
            std::lock_guard<std::mutex> lk(cv_mu);
            stop.store(true, std::memory_order_release);
            epoch.fetch_add(1, std::memory_order_acq_rel);
        }
        cv.notify_all();
        for (auto& w : workers) if (w.joinable()) w.join();
        workers.clear();
        stop.store(false, std::memory_order_release);
        epoch.store(0, std::memory_order_release);
        for (int i = 0; i < MAX_WORKERS; ++i) worker_done_[i].epoch.store(0, std::memory_order_release);
        sleeping.store(0, std::memory_order_release);
#if defined(__linux__)
        if (had_orig_affinity_) {
            (void)sched_setaffinity(0, sizeof(orig_affinity_), &orig_affinity_);
            had_orig_affinity_ = false;
        }
#endif
    }

    // Share an existing parent pool's worker threads (eliminates dual-pool spin contention
    // when target and draft models execute strictly sequentially on the same physical cores).
    void attach_shared(CpuPool* parent) {
        if (parent == this) return;
        shutdown_workers();
        shared_pool_ = parent;
        if (parent) n_threads = parent->n_threads;
    }

    void init(int nt) {
        if (shared_pool_) {
            n_threads = shared_pool_->n_threads;
            return;
        }
        if (!workers.empty()) return;
        n_threads = std::max(1, std::min(MAX_WORKERS, nt));
        stop.store(false);

        std::vector<int> affinity_plan;
#if defined(__linux__)
        if (n_threads > 1) {
            cpu_set_t allowed;
            CPU_ZERO(&allowed);
            if (get_initial_allowed_affinity(allowed)) {
                std::ifstream ifs("/proc/cpuinfo");
                if (ifs) {
                    std::ostringstream oss;
                    oss << ifs.rdbuf();
                    std::vector<CpuTopologyEntry> parsed = parse_linux_cpuinfo_topology(oss.str());
                    std::vector<CpuTopologyEntry> allowed_entries;
                    allowed_entries.reserve(parsed.size());
                    for (const auto& e : parsed) {
                        if (e.logical_cpu >= 0 && e.logical_cpu < CPU_SETSIZE &&
                            CPU_ISSET(e.logical_cpu, &allowed)) {
                            allowed_entries.push_back(e);
                        }
                    }
                    std::vector<int> seen_socks;
                    for (const auto& e : allowed_entries) {
                        if (e.socket_id >= 0 &&
                            std::find(seen_socks.begin(), seen_socks.end(), e.socket_id) == seen_socks.end()) {
                            seen_socks.push_back(e.socket_id);
                        }
                    }
                    detected_sockets = std::max(1, static_cast<int>(seen_socks.size()));
                    affinity_plan = plan_numa_affinity(allowed_entries, n_threads);
                }
            }
        }
#endif

        workers.reserve(static_cast<size_t>(std::max(0, n_threads - 1)));
        for (int t = 1; t < n_threads; ++t) {
            const int target_cpu = (t < static_cast<int>(affinity_plan.size())) ? affinity_plan[t] : -1;
            workers.emplace_back([this, t, target_cpu]() {
#if defined(__linux__)
                if (target_cpu >= 0 && target_cpu < CPU_SETSIZE) {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    CPU_SET(target_cpu, &set);
                    (void)sched_setaffinity(0, sizeof(set), &set);
                }
#else
                (void)target_cpu;
#endif
                uint64_t seen = 0;
                while (!stop.load(std::memory_order_acquire)) {
                    uint64_t cur = epoch.load(std::memory_order_acquire);
                    if (cur == seen) {
                        for (int k = 0; k < 20000 && epoch.load(std::memory_order_relaxed) == seen; ++k) OROCHI_CPU_PAUSE();
                        cur = epoch.load(std::memory_order_acquire);
                        if (cur == seen) {
                            std::unique_lock<std::mutex> lk(cv_mu);
                            sleeping.fetch_add(1, std::memory_order_seq_cst);
                            cv.wait(lk, [&]{ return stop.load(std::memory_order_acquire) || epoch.load(std::memory_order_seq_cst) != seen; });
                            sleeping.fetch_sub(1, std::memory_order_seq_cst);
                            cur = epoch.load(std::memory_order_acquire);
                        }
                    }
                    seen = cur;
                    if (stop.load(std::memory_order_acquire)) break;
                    fn_trampoline(fn_ctx, t, n_threads);
                    // Per-worker cache-line-isolated release store (zero LOCK XADD ping-pong across CCDs!)
                    worker_done_[t].epoch.store(seen, std::memory_order_release);
                }
            });
        }
#if defined(__linux__)
        if (!affinity_plan.empty() && affinity_plan[0] >= 0 && affinity_plan[0] < CPU_SETSIZE) {
            CPU_ZERO(&orig_affinity_);
            had_orig_affinity_ = (sched_getaffinity(0, sizeof(orig_affinity_), &orig_affinity_) == 0);
            cpu_set_t set0;
            CPU_ZERO(&set0);
            CPU_SET(affinity_plan[0], &set0);
            (void)sched_setaffinity(0, sizeof(set0), &set0);
        }
#endif
    }

    // Zero-allocation templated barrier dispatch with per-worker cache-line completion flags
    template <typename Fn>
    void run(Fn&& f) {
        if (shared_pool_) {
            shared_pool_->run(std::forward<Fn>(f));
            return;
        }
        if (n_threads <= 1) { f(0, 1); return; }
        using FnT = typename std::remove_reference<Fn>::type;
        fn_ctx = static_cast<void*>(&f);
        fn_trampoline = [](void* ctx, int tid, int nt) {
            (*static_cast<FnT*>(ctx))(tid, nt);
        };
        // Dekker seq_cst ordering: store epoch BEFORE reading sleeping -> 0% lost-wakeup race!
        const uint64_t target_epoch = epoch.fetch_add(1, std::memory_order_seq_cst) + 1;
        if (sleeping.load(std::memory_order_seq_cst) > 0) {
            { std::lock_guard<std::mutex> lk(cv_mu); }
            cv.notify_all();
        }
        f(0, n_threads);
        int spins = 0;
        for (int t = 1; t < n_threads; ++t) {
            while (worker_done_[t].epoch.load(std::memory_order_acquire) != target_epoch) {
                OROCHI_CPU_PAUSE();
                if (++spins == 200000) {
                    spins = 0;
                    if (sleeping.load(std::memory_order_seq_cst) > 0) {
                        { std::lock_guard<std::mutex> lk(cv_mu); }
                        cv.notify_all();
                    }
                }
            }
        }
    }

    ~CpuPool() {
        shutdown_workers();
    }
};

} // namespace orochi
