#pragma once
// qwen4_cpu_experts.hpp — Persistent Multi-Threaded AVX2/FMA Raw BF16 MoE Expert Engine
// Computes fused SwiGLU MoE expert forward directly on mmap'd official Hugging Face BF16 safetensors:
//   gate, up = W_gate_up[e] @ x   (shape [2*I, H], BF16 row-major)
//   h        = silu(gate) * up     (shape [I], FP32)
//   out     += weight * (W_down[e] @ h) (shape [H], BF16 row-major)
// Zero quantization, zero copies, zero fork/join per-layer overhead.

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace orochi::qwen4 {

inline float bf16_to_f32_scalar(uint16_t b) noexcept {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float dot_bf16_f32(const uint16_t* __restrict__ w,
                          const float* __restrict__ x,
                          int K) noexcept {
    int k = 0;
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (; k + 32 <= K; k += 32) {
        __m128i b0 = _mm_loadu_si128((const __m128i*)(w + k));
        __m128i b1 = _mm_loadu_si128((const __m128i*)(w + k + 8));
        __m128i b2 = _mm_loadu_si128((const __m128i*)(w + k + 16));
        __m128i b3 = _mm_loadu_si128((const __m128i*)(w + k + 24));
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
        __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
        __m256 w2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b2), 16));
        __m256 w3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b3), 16));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + k),      acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + k + 8),  acc1);
        acc2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x + k + 16), acc2);
        acc3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x + k + 24), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; k + 8 <= K; k += 8) {
        __m128i b0 = _mm_loadu_si128((const __m128i*)(w + k));
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + k), acc0);
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 sum4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum4);
    __m128 sums = _mm_add_ps(sum4, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    float sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf));
#else
    float sum = 0.0f;
#endif
    for (; k < K; ++k) {
        sum += bf16_to_f32_scalar(w[k]) * x[k];
    }
    return sum;
}

// 4-row blocked AVX2/FMA BF16xFP32 GEMV: loads x[k..k+7] ONCE per 4 output rows (4x less x bandwidth!)
inline void dot4_bf16_f32(const uint16_t* __restrict__ w0,
                          const uint16_t* __restrict__ w1,
                          const uint16_t* __restrict__ w2,
                          const uint16_t* __restrict__ w3,
                          const float* __restrict__ x,
                          int K,
                          float& o0, float& o1, float& o2, float& o3) noexcept {
    int k = 0;
#if defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    for (; k + 16 <= K; k += 16) {
        _mm_prefetch((const char*)(w0 + k + 64), _MM_HINT_T0);
        _mm_prefetch((const char*)(w1 + k + 64), _MM_HINT_T0);
        _mm_prefetch((const char*)(w2 + k + 64), _MM_HINT_T0);
        _mm_prefetch((const char*)(w3 + k + 64), _MM_HINT_T0);

        __m256 xv0 = _mm256_loadu_ps(x + k);
        __m256 xv1 = _mm256_loadu_ps(x + k + 8);

        a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w0 + k))), 16)), xv0, a0);
        a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w1 + k))), 16)), xv0, a1);
        a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w2 + k))), 16)), xv0, a2);
        a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w3 + k))), 16)), xv0, a3);

        a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w0 + k + 8))), 16)), xv1, a0);
        a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w1 + k + 8))), 16)), xv1, a1);
        a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w2 + k + 8))), 16)), xv1, a2);
        a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w3 + k + 8))), 16)), xv1, a3);
    }
    auto hsum = [](__m256 v) -> float {
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 sh = _mm_movehdup_ps(s4);
        __m128 s2 = _mm_add_ps(s4, sh);
        sh = _mm_movehl_ps(sh, s2);
        return _mm_cvtss_f32(_mm_add_ss(s2, sh));
    };
    o0 = hsum(a0); o1 = hsum(a1); o2 = hsum(a2); o3 = hsum(a3);
#else
    o0 = o1 = o2 = o3 = 0.0f;
#endif
    for (; k < K; ++k) {
        float xk = x[k];
        o0 += bf16_to_f32_scalar(w0[k]) * xk;
        o1 += bf16_to_f32_scalar(w1[k]) * xk;
        o2 += bf16_to_f32_scalar(w2[k]) * xk;
        o3 += bf16_to_f32_scalar(w3[k]) * xk;
    }
}

struct CpuExpertTask {
    const uint16_t* gate_up_bf16 = nullptr; // [2 * I, H]
    const uint16_t* down_bf16    = nullptr; // [H, I]
    float weight = 0.0f;
};

class CpuBf16ExpertPool {
public:
    CpuBf16ExpertPool() = default;
    ~CpuBf16ExpertPool() { shutdown(); }

    CpuBf16ExpertPool(const CpuBf16ExpertPool&) = delete;
    CpuBf16ExpertPool& operator=(const CpuBf16ExpertPool&) = delete;

    void init(int num_threads, int hidden_size, int moe_inter_size) {
        shutdown();
        H_ = hidden_size;
        I_ = moe_inter_size;
        n_threads_ = (num_threads > 0) ? num_threads : (int)std::thread::hardware_concurrency();
        if (n_threads_ < 1) n_threads_ = 1;
        if (n_threads_ > 64) n_threads_ = 64;

        stop_.store(false, std::memory_order_relaxed);
        gen_.store(0, std::memory_order_relaxed);
        active_workers_ = n_threads_ - 1;
        // Per-thread scratch for hidden SwiGLU vector [I] and output accumulator [H]
        thread_mid_.assign((size_t)n_threads_, std::vector<float>((size_t)I_, 0.0f));
        thread_out_.assign((size_t)n_threads_, std::vector<float>((size_t)H_, 0.0f));

        workers_.reserve((size_t)active_workers_);
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    void shutdown() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_.store(true, std::memory_order_release);
                gen_.fetch_add(1, std::memory_order_release);
            }
            cv_.notify_all();
            for (auto& w : workers_) if (w.joinable()) w.join();
            workers_.clear();
        }
        active_workers_ = 0;
    }

    // Evaluate all CPU-resident experts in `tasks` and ADD weighted outputs into `out_accum[H]`.
    // Phase 1: Parallelize all (task, i in 0..I-1) gate_up SwiGLU projections across all threads!
    // Phase 2: Parallelize all (row in 0..H-1) down projections across all threads (zero atomics, zero reduction)!
    void run_experts_add(const float* x_in,
                         const std::vector<CpuExpertTask>& tasks,
                         float* out_accum) {
        const int n_tasks = (int)tasks.size();
        if (n_tasks == 0) return;

        // Ensure shared intermediate buffer [n_tasks * I_]
        if ((int)all_mid_.size() < n_tasks * I_) all_mid_.resize((size_t)n_tasks * (size_t)I_);

        cur_x_ = x_in;
        cur_tasks_ = tasks.data();
        cur_n_tasks_ = n_tasks;
        cur_out_ = out_accum;

        // Phase 1: gate_up + SiLU -> all_mid_[t * I_ + i]
        dispatch_phase(1);
        // Phase 2: down_proj weighted accumulate directly into out_accum[h] (each thread owns disjoint rows h!)
        dispatch_phase(2);
    }

    // Also useful for single-matrix raw BF16 GEMV on CPU (e.g. embed/PLE projections or verification)
    void gemv_bf16(const uint16_t* w_bf16, const float* x, float* y, int M, int K, bool accumulate = false, float scale = 1.0f) {
        cur_w_ = w_bf16;
        cur_x_ = x;
        cur_out_ = y;
        cur_M_ = M;
        cur_K_ = K;
        cur_acc_ = accumulate;
        cur_scale_ = scale;
        dispatch_phase(3);
    }

    int num_threads() const { return n_threads_; }

private:
    void dispatch_phase(int phase) {
        cur_phase_ = phase;
        if (active_workers_ == 0) {
            execute_slice(0, phase);
            return;
        }
        done_count_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        execute_slice(0, phase);
        // Low-latency spin wait for workers (each phase takes ~0.1–0.6 ms)
        while (done_count_.load(std::memory_order_acquire) < active_workers_) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#else
            std::this_thread::yield();
#endif
        }
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        while (true) {
            // Brief spin before sleeping to avoid kernel wake jitter between consecutive layers
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen) {
                for (int sp = 0; sp < 4000; ++sp) {
                    g = gen_.load(std::memory_order_acquire);
                    if (g != seen) break;
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }
            }
            if (g == seen) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_.load(std::memory_order_acquire) != seen; });
                g = gen_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = g;
            execute_slice(tid, cur_phase_);
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    void execute_slice(int tid, int phase) {
        if (phase == 1) {
            // 4-row blocked gate_up + SiLU: 2 gate rows + 2 up rows share 1 pass over x_in!
            const int total = cur_n_tasks_ * I_;
            const int begin = ((total * tid) / n_threads_) & ~1;
            const int end   = (tid + 1 == n_threads_) ? total : (((total * (tid + 1)) / n_threads_) & ~1);
            int idx = begin;
            while (idx < end) {
                const int ti = idx / I_;
                const int i  = idx % I_;
                const uint16_t* gu = cur_tasks_[ti].gate_up_bf16;
                if (i + 1 < I_ && idx + 1 < end) {
                    float g0, g1, u0, u1;
                    dot4_bf16_f32(gu + (size_t)i * (size_t)H_,
                                  gu + (size_t)(i + 1) * (size_t)H_,
                                  gu + (size_t)(i + I_) * (size_t)H_,
                                  gu + (size_t)(i + 1 + I_) * (size_t)H_,
                                  cur_x_, H_, g0, g1, u0, u1);
                    all_mid_[idx]     = (g0 / (1.0f + std::exp(-g0))) * u0;
                    all_mid_[idx + 1] = (g1 / (1.0f + std::exp(-g1))) * u1;
                    idx += 2;
                } else {
                    const float g = dot_bf16_f32(gu + (size_t)i * (size_t)H_, cur_x_, H_);
                    const float u = dot_bf16_f32(gu + (size_t)(i + I_) * (size_t)H_, cur_x_, H_);
                    all_mid_[idx] = (g / (1.0f + std::exp(-g))) * u;
                    idx += 1;
                }
            }
        } else if (phase == 2) {
            const int begin = ((H_ * tid) / n_threads_) & ~3;
            const int end   = (tid + 1 == n_threads_) ? H_ : (((H_ * (tid + 1)) / n_threads_) & ~3);
            int h = begin;
            for (; h + 4 <= end; h += 4) {
                float a0 = cur_out_[h], a1 = cur_out_[h + 1], a2 = cur_out_[h + 2], a3 = cur_out_[h + 3];
                for (int ti = 0; ti < cur_n_tasks_; ++ti) {
                    const float w = cur_tasks_[ti].weight;
                    const uint16_t* dn = cur_tasks_[ti].down_bf16;
                    const float* mid = all_mid_.data() + (size_t)ti * (size_t)I_;
                    float d0, d1, d2, d3;
                    dot4_bf16_f32(dn + (size_t)h * (size_t)I_,
                                  dn + (size_t)(h + 1) * (size_t)I_,
                                  dn + (size_t)(h + 2) * (size_t)I_,
                                  dn + (size_t)(h + 3) * (size_t)I_,
                                  mid, I_, d0, d1, d2, d3);
                    a0 += w * d0; a1 += w * d1; a2 += w * d2; a3 += w * d3;
                }
                cur_out_[h] = a0; cur_out_[h + 1] = a1; cur_out_[h + 2] = a2; cur_out_[h + 3] = a3;
            }
            for (; h < end; ++h) {
                float acc = cur_out_[h];
                for (int ti = 0; ti < cur_n_tasks_; ++ti) {
                    const float w = cur_tasks_[ti].weight;
                    const uint16_t* drow = cur_tasks_[ti].down_bf16 + (size_t)h * (size_t)I_;
                    const float* mid = all_mid_.data() + (size_t)ti * (size_t)I_;
                    acc += w * dot_bf16_f32(drow, mid, I_);
                }
                cur_out_[h] = acc;
            }
        } else if (phase == 3) {
            const int begin = (cur_M_ * tid) / n_threads_;
            const int end   = (cur_M_ * (tid + 1)) / n_threads_;
            for (int r = begin; r < end; ++r) {
                float v = cur_scale_ * dot_bf16_f32(cur_w_ + (size_t)r * (size_t)cur_K_, cur_x_, cur_K_);
                cur_out_[r] = cur_acc_ ? (cur_out_[r] + v) : v;
            }
        }
    }

    int H_ = 2560;
    int I_ = 640;
    int n_threads_ = 1;
    int active_workers_ = 0;

    std::vector<std::thread> workers_;
    std::vector<std::vector<float>> thread_mid_;
    std::vector<std::vector<float>> thread_out_;
    std::vector<float> all_mid_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> done_count_{0};

    int cur_phase_ = 0;
    const float* cur_x_ = nullptr;
    const CpuExpertTask* cur_tasks_ = nullptr;
    int cur_n_tasks_ = 0;
    float* cur_out_ = nullptr;
    const uint16_t* cur_w_ = nullptr;
    int cur_M_ = 0, cur_K_ = 0;
    bool cur_acc_ = false;
    float cur_scale_ = 1.0f;
};

} // namespace orochi::qwen4
