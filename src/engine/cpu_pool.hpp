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
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace orochi {

struct CpuPool {
    int n_threads = 1;
    std::vector<std::thread> workers;
    std::function<void(int, int)> fn;
    alignas(64) std::atomic<uint64_t> epoch{0};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<int> sleeping{0};
    std::atomic<bool> stop{false};
    std::mutex cv_mu;
    std::condition_variable cv;

    void init(int nt) {
        if (!workers.empty()) return;
        n_threads = std::max(1, nt);
        stop.store(false);
        for (int t = 1; t < n_threads; ++t) {
            workers.emplace_back([this, t]() {
                uint64_t seen = 0;
                while (!stop.load(std::memory_order_acquire)) {
                    uint64_t cur = epoch.load(std::memory_order_acquire);
                    if (cur == seen) {
                        for (int k = 0; k < 3000 && epoch.load(std::memory_order_relaxed) == seen; ++k) OROCHI_CPU_PAUSE();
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
                    fn(t, n_threads);
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }
    void run(std::function<void(int, int)> f) {
        if (n_threads <= 1) { f(0, 1); return; }
        fn = std::move(f);
        done.store(0, std::memory_order_relaxed);
        // Dekker seq_cst ordering: store epoch BEFORE reading sleeping -> 0% lost-wakeup race!
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst) > 0) {
            { std::lock_guard<std::mutex> lk(cv_mu); }
            cv.notify_all();
        }
        fn(0, n_threads);
        int spins = 0;
        while (done.load(std::memory_order_acquire) < n_threads - 1) {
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
    ~CpuPool() {
        { std::lock_guard<std::mutex> lk(cv_mu); stop.store(true, std::memory_order_release); epoch.fetch_add(1, std::memory_order_acq_rel); }
        cv.notify_all();
        for (auto& w : workers) if (w.joinable()) w.join();
    }
};

} // namespace orochi
