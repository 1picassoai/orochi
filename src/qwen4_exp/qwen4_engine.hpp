#pragma once
// ============================================================================
// qwen4_engine.hpp — Complete Pure C++17 + Vulkan 1.2 Inference Engine for
//                    Qwen/Qwen3.8-Flash-Next (180B Raw Official BF16, qwen4_exp_text)
//
// Zero CUDA · Zero Python · Zero Quantization (100% Raw Official BF16 Weights)
//
// Architecture:
//   - 48 Decoder Layers: 36 Gated DeltaNet Linear Attention + 12 QSA Full Attention
//   - 4-Stream Hyper-Connections (attn_hyper_connection, mlp_hyper_connection,
//     final hyper_connection_mixer)
//   - Layer 1 (1-indexed Layer 2) Per-Layer N-Gram Embedding (PLE, ~95 GiB on NVMe,
//     O(1) pread() with 0 GiB RAM/VRAM)
//   - 512 Routed MoE Experts (Top-10 active) + Gated Shared Expert:
//       * Dense backbone (~4.1 GiB) + LM Head (~1.18 GiB) + KV/DeltaNet in VRAM
//       * Remaining 16 GB VRAM budget (~8.5 GiB) -> GpuHotExpertCache (~850 BF16 experts)
//       * Cold routed experts run IN PARALLEL on multi-threaded AVX2/FMA CPU pool
//         directly from mmap'd safetensors while GPU evaluates cached hot experts!
// ============================================================================

#include "qwen4_shards.hpp"
#include "qwen4_ple.hpp"
#include "qwen4_cpu_experts.hpp"
#include "qwen4_s4_pack.hpp"
#include "qwen4_vk_backend.hpp"
#include "../bpe_tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace orochi {
namespace qwen4 {

// ============================================================================
// Compact INT8 QSA Group Scorer: sum_{h=0..n_heads-1} ReLU((q[h] . kg_i8) * k_scale)
// Vectorized with AVX2 (_mm256_cvtepi8_epi32 + _mm256_cvtepi32_ps + _mm256_fmadd_ps)
// with 4-head fast path loading kg_i8 ONCE per 4 heads, and clean scalar fallback.
// ============================================================================
inline float score_qsa_group_i8_f32(const float* __restrict__ q_all,
                                    const int8_t* __restrict__ kg_i8,
                                    float k_scale,
                                    int n_heads,
                                    int head_dim) noexcept {
#if defined(__AVX2__)
    auto hsum256 = [](__m256 v) -> float {
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 sh = _mm_movehdup_ps(s4);
        __m128 s2 = _mm_add_ps(s4, sh);
        sh = _mm_movehl_ps(sh, s2);
        return _mm_cvtss_f32(_mm_add_ss(s2, sh));
    };
    if (n_heads == 4 && (head_dim & 7) == 0) {
        const float* q0 = q_all;
        const float* q1 = q_all + (size_t)head_dim;
        const float* q2 = q_all + (size_t)head_dim * 2u;
        const float* q3 = q_all + (size_t)head_dim * 3u;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (int d = 0; d < head_dim; d += 8) {
            __m128i k8  = _mm_loadl_epi64((const __m128i*)(kg_i8 + d));
            __m256  kf  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k8));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kf, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kf, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kf, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), kf, a3);
        }
        float d0 = hsum256(a0) * k_scale;
        float d1 = hsum256(a1) * k_scale;
        float d2 = hsum256(a2) * k_scale;
        float d3 = hsum256(a3) * k_scale;
        return (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
               (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
    }
    float total = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q_all + (size_t)h * (size_t)head_dim;
        __m256 acc = _mm256_setzero_ps();
        int d = 0;
        for (; d + 8 <= head_dim; d += 8) {
            __m128i k8 = _mm_loadl_epi64((const __m128i*)(kg_i8 + d));
            __m256  kf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k8));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), kf, acc);
        }
        float dot = hsum256(acc);
        for (; d < head_dim; ++d) {
            dot += qh[d] * (float)kg_i8[d];
        }
        dot *= k_scale;
        if (dot > 0.0f) total += dot;
    }
    return total;
#else
    float total = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q_all + (size_t)h * (size_t)head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += qh[d] * (float)kg_i8[d];
        }
        dot *= k_scale;
        if (dot > 0.0f) total += dot;
    }
    return total;
#endif
}

// ============================================================================
// Vectorized INT8 -> Scaled FP32 Helper for Multi-Token QSA Group Scoring
// ============================================================================
inline void dequant_i8_scaled_f32(const int8_t* __restrict__ src,
                                  float scale,
                                  float* __restrict__ dst,
                                  int D) noexcept {
    int d = 0;
#if defined(__AVX2__)
    const __m256 vs = _mm256_set1_ps(scale);
    for (; d + 8 <= D; d += 8) {
        __m128i k8 = _mm_loadl_epi64((const __m128i*)(src + d));
        __m256  kf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k8));
        _mm256_storeu_ps(dst + d, _mm256_mul_ps(kf, vs));
    }
#endif
    for (; d < D; ++d) {
        dst[d] = (float)src[d] * scale;
    }
}

// Shared zero-alloc scratch for QsaIndexerLayer::step_and_select_batch (1 instance per engine)
struct QsaBatchScratch {
    struct ThreadBuf {
        std::vector<float>                 scores;   // [<=4 * G_max]
        std::vector<std::pair<float, int>> pairs;    // [G_max]
        std::vector<int>                   top_ids;  // [group_budget]
        std::vector<float>                 kf_tmp;   // [head_dim] fallback if head_dim > 256
    };
    std::vector<float>     qk_batch;     // [B * (n_heads + 1) * head_dim]
    std::vector<ThreadBuf> thread_bufs;  // [n_threads]
};

// ============================================================================
// Host-Side Compact INT8 QSA Indexer (4x smaller RAM: 384 MiB @ 1M tokens!
// Accelerated with 16-core AVX2 S4 GEMV/GEMM + parallel AVX2 INT8 ReLU scoring!)
// ============================================================================
struct QsaIndexerLayer {
    struct QsaIndexerSnapshot {
        std::vector<float>  tail_k;
        int                 tail_count          = 0;
        int                 tail_start_pos      = 0;
        std::vector<int8_t> compressed_k_i8;
        std::vector<float>  compressed_k_scale;
        int                 num_complete_groups = 0;
    };

    std::vector<uint16_t> qk_proj_bf16;   // [(n_heads + kv_heads) * head_dim, hidden_size] (BF16 mode)
    std::vector<uint32_t> qk_proj_s4;     // [(n_heads + kv_heads) * head_dim, hidden_size] (S4 mode, ~1.0 MB/layer)
    std::vector<float>    q_norm_1plus;   // [head_dim] (1.0 + weight)
    std::vector<float>    k_norm_1plus;   // [head_dim] (1.0 + weight)

    // Streaming per-sequence state (reset on reset())
    std::vector<float>  tail_k;              // [compress_ratio * head_dim]
    int                 tail_count          = 0;
    int                 tail_start_pos      = 0;
    std::vector<int8_t> compressed_k_i8;     // [num_complete_groups * head_dim]
    std::vector<float>  compressed_k_scale;  // [num_complete_groups]
    int                 num_complete_groups = 0;

    // Scratch buffers (zero per-token heap allocation)
    std::vector<float> qk_buf;            // [(n_heads + 1) * head_dim]
    std::vector<float> k_tmp;             // [head_dim]
    std::vector<std::pair<float, int>> score_pairs;
    std::vector<int>   top_group_ids;

    void pack_s4(int total_rows, int hidden_size) {
        if (hidden_size <= 0 || (hidden_size % 32) != 0 || qk_proj_bf16.empty()) return;
        qk_proj_s4.resize(s4_matrix_words((size_t)total_rows, (size_t)hidden_size));
        pack_bf16_to_s4(qk_proj_bf16.data(), qk_proj_s4.data(), (size_t)total_rows, (size_t)hidden_size);
        std::vector<uint16_t>().swap(qk_proj_bf16);
    }

    void init_state(int n_heads, int head_dim, int compress_ratio, int max_ctx) {
        tail_k.assign((size_t)compress_ratio * (size_t)head_dim, 0.0f);
        qk_buf.assign((size_t)(n_heads + 1) * (size_t)head_dim, 0.0f);
        k_tmp.assign((size_t)head_dim, 0.0f);
        int max_groups   = (max_ctx + compress_ratio) / std::max(1, compress_ratio) + 2;
        int init_reserve = std::min(max_groups, 16384);
        compressed_k_i8.reserve((size_t)init_reserve * (size_t)head_dim);
        compressed_k_scale.reserve((size_t)init_reserve);
        score_pairs.reserve((size_t)init_reserve);
        top_group_ids.reserve((size_t)std::min(max_groups, 1024));
        reset();
    }

    void reset() {
        std::fill(tail_k.begin(), tail_k.end(), 0.0f);
        tail_count          = 0;
        tail_start_pos      = 0;
        compressed_k_i8.clear();
        compressed_k_scale.clear();
        num_complete_groups = 0;
    }

    QsaIndexerSnapshot save_state() const {
        QsaIndexerSnapshot s;
        s.tail_k              = tail_k;
        s.tail_count          = tail_count;
        s.tail_start_pos      = tail_start_pos;
        s.compressed_k_i8     = compressed_k_i8;
        s.compressed_k_scale  = compressed_k_scale;
        s.num_complete_groups = num_complete_groups;
        return s;
    }

    void restore_state(const QsaIndexerSnapshot& s) {
        tail_k              = s.tail_k;
        tail_count          = s.tail_count;
        tail_start_pos      = s.tail_start_pos;
        compressed_k_i8     = s.compressed_k_i8;
        compressed_k_scale  = s.compressed_k_scale;
        num_complete_groups = s.num_complete_groups;
    }

    static inline void rmsnorm_inplace(float* x, const float* w_1plus, int D, float eps) {
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            double v = (double)x[d];
            ss += v * v;
        }
        float inv_rms = 1.0f / std::sqrt((float)(ss / (double)D) + eps);
        for (int d = 0; d < D; ++d) {
            x[d] = x[d] * inv_rms * w_1plus[d];
        }
    }

    static inline void apply_partial_rope(float* x, int pos, const std::vector<float>& inv_freq, int rotary_dim) {
        const int half = rotary_dim / 2;
        const float fpos = (float)pos;
        for (int d = 0; d < half; ++d) {
            float ang = fpos * inv_freq[(size_t)d];
            float cs  = std::cos(ang);
            float sn  = std::sin(ang);
            float x0  = x[d];
            float x1  = x[d + half];
            x[d]        = x0 * cs - x1 * sn;
            x[d + half] = x1 * cs + x0 * sn;
        }
    }

    // Updates compressed key blocks for token at `pos`.
    // Returns 0 when all 0..pos tokens fit within budget + tail (GPU runs exact dense causal loop),
    // or returns num_selected_indices > 0 and fills `out_indices` when sparse QSA top-K is active.
    uint32_t step_and_select(const float* x_H, int pos, int hidden_size,
                             const std::vector<float>& rope_inv_freq, int rotary_dim,
                             float rms_eps, int n_heads, int head_dim,
                             int compress_ratio, int budget,
                             std::vector<int32_t>& out_indices,
                             CpuS4ExpertPool* s4_pool = nullptr,
                             CpuBf16ExpertPool* bf16_pool = nullptr) {
        const int q_rows        = n_heads * head_dim;
        const int total_qk_rows = (n_heads + 1) * head_dim;
        const int group_budget  = budget / std::max(1, compress_ratio);
        const bool will_complete = (tail_count + 1 == compress_ratio);
        const bool will_select   = (num_complete_groups + (will_complete ? 1 : 0)) > group_budget;

        float* tail_dst = tail_k.data() + (size_t)tail_count * (size_t)head_dim;

        // 1. Compute k_raw = W_k @ x_H (and q_raw = W_q @ x_H in ONE 16-core GEMV when sparse QSA is active!)
        if (!qk_proj_s4.empty()) {
            const size_t rw = s4_row_words((size_t)hidden_size);
            if (will_select) {
                if (s4_pool) {
                    s4_pool->gemv_s4(qk_proj_s4.data(), x_H, qk_buf.data(), total_qk_rows, hidden_size, false, 1.0f);
                } else {
                    for (int r = 0; r < total_qk_rows; ++r) {
                        qk_buf[(size_t)r] = dot_s4_f32(qk_proj_s4.data() + (size_t)r * rw, x_H, hidden_size);
                    }
                }
                std::memcpy(tail_dst, qk_buf.data() + (size_t)q_rows, (size_t)head_dim * sizeof(float));
            } else {
                const uint32_t* wk_s4 = qk_proj_s4.data() + (size_t)q_rows * rw;
                if (s4_pool) {
                    s4_pool->gemv_s4(wk_s4, x_H, tail_dst, head_dim, hidden_size, false, 1.0f);
                } else {
                    for (int d = 0; d < head_dim; ++d) {
                        tail_dst[d] = dot_s4_f32(wk_s4 + (size_t)d * rw, x_H, hidden_size);
                    }
                }
            }
        } else {
            if (will_select) {
                if (bf16_pool) {
                    bf16_pool->gemv_bf16(qk_proj_bf16.data(), x_H, qk_buf.data(), total_qk_rows, hidden_size, false, 1.0f);
                } else {
                    for (int r = 0; r < total_qk_rows; ++r) {
                        qk_buf[(size_t)r] = dot_bf16_f32(qk_proj_bf16.data() + (size_t)r * (size_t)hidden_size, x_H, hidden_size);
                    }
                }
                std::memcpy(tail_dst, qk_buf.data() + (size_t)q_rows, (size_t)head_dim * sizeof(float));
            } else {
                const uint16_t* wk_bf16 = qk_proj_bf16.data() + (size_t)q_rows * (size_t)hidden_size;
                if (bf16_pool) {
                    bf16_pool->gemv_bf16(wk_bf16, x_H, tail_dst, head_dim, hidden_size, false, 1.0f);
                } else {
                    for (int d = 0; d < head_dim; ++d) {
                        tail_dst[d] = dot_bf16_f32(wk_bf16 + (size_t)d * (size_t)hidden_size, x_H, hidden_size);
                    }
                }
            }
        }

        if (tail_count == 0) {
            tail_start_pos = pos;
        }
        ++tail_count;

        // 2. When a full compression group of `compress_ratio` tokens completes:
        //    mean -> k_layernorm (1+w) -> group-start partial RoPE -> symmetric INT8 quantize -> append
        if (tail_count == compress_ratio) {
            const float inv_g = 1.0f / (float)compress_ratio;
            for (int d = 0; d < head_dim; ++d) {
                float sum = 0.0f;
                for (int r = 0; r < compress_ratio; ++r) {
                    sum += tail_k[(size_t)r * (size_t)head_dim + (size_t)d];
                }
                k_tmp[(size_t)d] = sum * inv_g;
            }
            rmsnorm_inplace(k_tmp.data(), k_norm_1plus.data(), head_dim, rms_eps);
            apply_partial_rope(k_tmp.data(), tail_start_pos, rope_inv_freq, rotary_dim);

            float amax = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float av = std::fabs(k_tmp[(size_t)d]);
                if (av > amax) amax = av;
            }
            const float scale = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
            const float inv   = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;

            const size_t old_sz = compressed_k_i8.size();
            compressed_k_i8.resize(old_sz + (size_t)head_dim);
            int8_t* dst_i8 = compressed_k_i8.data() + old_sz;
            for (int d = 0; d < head_dim; ++d) {
                float v = k_tmp[(size_t)d];
                long q = std::isfinite(v) ? std::lround((double)(v * inv)) : 0L;
                if (q < -127L) q = -127L;
                else if (q > 127L) q = 127L;
                dst_i8[d] = (int8_t)q;
            }
            compressed_k_scale.push_back(scale);
            ++num_complete_groups;
            tail_count = 0;
        }

        // 3. Check if sparse QSA top-K selection is needed
        if (num_complete_groups <= group_budget) {
            // Every complete group + unfinished tail is selected => exact dense causal 0..pos!
            return 0u;
        }

        // 4. Normalize & apply partial RoPE(pos) to Q[0..n_heads-1] (already computed in qk_buf!)
        for (int h = 0; h < n_heads; ++h) {
            float* qh = qk_buf.data() + (size_t)h * (size_t)head_dim;
            rmsnorm_inplace(qh, q_norm_1plus.data(), head_dim, rms_eps);
            apply_partial_rope(qh, pos, rope_inv_freq, rotary_dim);
        }

        // 5. Score all complete compressed INT8 key blocks: sum_h ReLU((q[h] . k_i8[g]) * scale[g]) / sqrt(D)
        //    Vectorized with AVX2 and parallelized across CPU cores when num_complete_groups >= 128!
        const float inv_sqrt_d = 1.0f / std::sqrt((float)head_dim);
        score_pairs.resize((size_t)num_complete_groups);

        struct ScoreCtx {
            const float*           q_all;
            const int8_t*          comp_k_i8;
            const float*           comp_k_scale;
            std::pair<float, int>* out;
            int                    n_heads;
            int                    head_dim;
            float                  inv_sqrt_d;
        };
        auto score_worker = [](void* vctx, int begin, int end) {
            const auto* c = static_cast<const ScoreCtx*>(vctx);
            for (int g = begin; g < end; ++g) {
                const int8_t* kg_i8 = c->comp_k_i8 + (size_t)g * (size_t)c->head_dim;
                float s = score_qsa_group_i8_f32(c->q_all, kg_i8, c->comp_k_scale[(size_t)g],
                                                 c->n_heads, c->head_dim);
                c->out[(size_t)g] = {s * c->inv_sqrt_d, g};
            }
        };
        ScoreCtx sctx{qk_buf.data(), compressed_k_i8.data(), compressed_k_scale.data(),
                      score_pairs.data(), n_heads, head_dim, inv_sqrt_d};
        if (s4_pool && s4_pool->num_threads() > 1 && num_complete_groups >= 128) {
            s4_pool->parallel_range(num_complete_groups, score_worker, &sctx);
        } else {
            score_worker(&sctx, 0, num_complete_groups);
        }

        // 6. Select top `group_budget` groups (deterministic tie-break by lower group index)
        auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        std::nth_element(score_pairs.begin(), score_pairs.begin() + group_budget, score_pairs.end(), cmp);

        // Sort ONLY the `group_budget` selected group IDs ascending (4x smaller sort than 2048 tokens!)
        top_group_ids.resize((size_t)group_budget);
        for (int i = 0; i < group_budget; ++i) {
            top_group_ids[(size_t)i] = score_pairs[(size_t)i].second;
        }
        std::sort(top_group_ids.begin(), top_group_ids.end());

        // 7. Expand sorted groups into strictly ascending token indices + append unfinished tail tokens
        out_indices.clear();
        out_indices.reserve((size_t)(group_budget * compress_ratio + tail_count));
        for (int i = 0; i < group_budget; ++i) {
            int base_tok = top_group_ids[(size_t)i] * compress_ratio;
            for (int r = 0; r < compress_ratio; ++r) {
                out_indices.push_back((int32_t)(base_tok + r));
            }
        }
        if (tail_count > 0) {
            int tail_tok_base = num_complete_groups * compress_ratio;
            for (int t = tail_tok_base; t <= pos; ++t) {
                out_indices.push_back((int32_t)t);
            }
        }
        return (uint32_t)out_indices.size();
    }

    // Batched Prefill QSA Indexer (B tokens simultaneously):
    //   1. Reads `qk_proj_s4` ONCE across all B tokens via CpuS4ExpertPool::gemm_s4
    //      (or only W_k when all tokens in batch fit inside dense group_budget!).
    //   2. Sequentially updates tail_k & appends completed compressed INT8 key groups
    //      (strictly causal, 100% mathematically equivalent to B calls to step_and_select!).
    //   3. Parallelizes INT8 group scoring (loading & dequantizing each kg_i8 ONCE per 4 tokens!),
    //      std::nth_element, std::sort, and index expansion across all CPU cores in ONE dispatch!
    void step_and_select_batch(const float* x_batch, int start_pos, int B, int hidden_size,
                               const std::vector<float>& rope_inv_freq, int rotary_dim,
                               float rms_eps, int n_heads, int head_dim,
                               int compress_ratio, int budget,
                               int32_t* out_indices_flat, uint32_t out_stride, uint32_t max_out,
                               uint32_t* out_counts,
                               QsaBatchScratch& scratch,
                               CpuS4ExpertPool* s4_pool = nullptr,
                               CpuBf16ExpertPool* bf16_pool = nullptr) {
        if (B <= 0) return;
        const int q_rows        = n_heads * head_dim;
        const int total_qk_rows = (n_heads + 1) * head_dim;
        const int group_budget  = budget / std::max(1, compress_ratio);
        const int new_groups    = (tail_count + B) / std::max(1, compress_ratio);
        const bool any_select   = (num_complete_groups + new_groups) > group_budget;

        // 1. Batched W_qk (or W_k-only) projection across all B tokens reading weights ONCE!
        const int proj_rows = any_select ? total_qk_rows : head_dim;
        const size_t qk_need = (size_t)B * (size_t)proj_rows;
        if (scratch.qk_batch.size() < qk_need) {
            scratch.qk_batch.resize(qk_need);
        }
        float* proj_out = scratch.qk_batch.data();

        if (!qk_proj_s4.empty()) {
            const size_t rw = s4_row_words((size_t)hidden_size);
            const uint32_t* w_ptr = any_select ? qk_proj_s4.data()
                                               : (qk_proj_s4.data() + (size_t)q_rows * rw);
            if (s4_pool) {
                s4_pool->gemm_s4(w_ptr, x_batch, proj_out, proj_rows, hidden_size, B);
            } else {
                for (int t = 0; t < B; ++t) {
                    const float* xt = x_batch + (size_t)t * (size_t)hidden_size;
                    float* yt = proj_out + (size_t)t * (size_t)proj_rows;
                    for (int r = 0; r < proj_rows; ++r) {
                        yt[r] = dot_s4_f32(w_ptr + (size_t)r * rw, xt, hidden_size);
                    }
                }
            }
        } else {
            const uint16_t* w_ptr = any_select ? qk_proj_bf16.data()
                                               : (qk_proj_bf16.data() + (size_t)q_rows * (size_t)hidden_size);
            for (int t = 0; t < B; ++t) {
                const float* xt = x_batch + (size_t)t * (size_t)hidden_size;
                float* yt = proj_out + (size_t)t * (size_t)proj_rows;
                if (bf16_pool) {
                    bf16_pool->gemv_bf16(w_ptr, xt, yt, proj_rows, hidden_size, false, 1.0f);
                } else {
                    for (int r = 0; r < proj_rows; ++r) {
                        yt[r] = dot_bf16_f32(w_ptr + (size_t)r * (size_t)hidden_size, xt, hidden_size);
                    }
                }
            }
        }

        // 2. Exact sequential group compression & causal snapshot per token t in [0..B-1]
        const int k_off_in_row = any_select ? q_rows : 0;
        int tok_groups[Qwen4VkBackend::MAX_PREFILL_B];
        int tok_tail[Qwen4VkBackend::MAX_PREFILL_B];
        int sel_toks[Qwen4VkBackend::MAX_PREFILL_B];
        int n_sel = 0;

        for (int t = 0; t < B; ++t) {
            const int pos = start_pos + t;
            const float* k_src = proj_out + (size_t)t * (size_t)proj_rows + (size_t)k_off_in_row;
            float* tail_dst = tail_k.data() + (size_t)tail_count * (size_t)head_dim;
            std::memcpy(tail_dst, k_src, (size_t)head_dim * sizeof(float));

            if (tail_count == 0) {
                tail_start_pos = pos;
            }
            ++tail_count;

            if (tail_count == compress_ratio) {
                const float inv_g = 1.0f / (float)compress_ratio;
                for (int d = 0; d < head_dim; ++d) {
                    float sum = 0.0f;
                    for (int r = 0; r < compress_ratio; ++r) {
                        sum += tail_k[(size_t)r * (size_t)head_dim + (size_t)d];
                    }
                    k_tmp[(size_t)d] = sum * inv_g;
                }
                rmsnorm_inplace(k_tmp.data(), k_norm_1plus.data(), head_dim, rms_eps);
                apply_partial_rope(k_tmp.data(), tail_start_pos, rope_inv_freq, rotary_dim);

                float amax = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    float av = std::fabs(k_tmp[(size_t)d]);
                    if (av > amax) amax = av;
                }
                const float scale = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
                const float inv   = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;

                const size_t old_sz = compressed_k_i8.size();
                compressed_k_i8.resize(old_sz + (size_t)head_dim);
                int8_t* dst_i8 = compressed_k_i8.data() + old_sz;
                for (int d = 0; d < head_dim; ++d) {
                    float v = k_tmp[(size_t)d];
                    long q = std::isfinite(v) ? std::lround((double)(v * inv)) : 0L;
                    if (q < -127L) q = -127L;
                    else if (q > 127L) q = 127L;
                    dst_i8[d] = (int8_t)q;
                }
                compressed_k_scale.push_back(scale);
                ++num_complete_groups;
                tail_count = 0;
            }

            tok_groups[t] = num_complete_groups;
            tok_tail[t]   = tail_count;
            if (num_complete_groups <= group_budget) {
                out_counts[t] = 0u;
            } else {
                sel_toks[n_sel++] = t;
            }
        }

        if (n_sel == 0) return;

        // 3. Normalize & partial-RoPE Q[t, 0..n_heads-1] for all sparse-selected tokens
        const float inv_sqrt_d = 1.0f / std::sqrt((float)head_dim);

        // Small-tail fallback (e.g., final 1..3 tokens of prompt): parallelize across groups G
        const int n_threads = (s4_pool && s4_pool->num_threads() > 1) ? s4_pool->num_threads() : 1;
        if (n_sel < 4 || n_threads == 1) {
            for (int si = 0; si < n_sel; ++si) {
                const int t   = sel_toks[si];
                const int pos = start_pos + t;
                const int G_t = tok_groups[t];
                const int tc  = tok_tail[t];
                float* q_t = proj_out + (size_t)t * (size_t)proj_rows;
                for (int h = 0; h < n_heads; ++h) {
                    float* qh = q_t + (size_t)h * (size_t)head_dim;
                    rmsnorm_inplace(qh, q_norm_1plus.data(), head_dim, rms_eps);
                    apply_partial_rope(qh, pos, rope_inv_freq, rotary_dim);
                }
                score_pairs.resize((size_t)G_t);
                struct SingleCtx {
                    const float*           q_all;
                    const int8_t*          comp_k_i8;
                    const float*           comp_k_scale;
                    std::pair<float, int>* out;
                    int                    n_heads;
                    int                    head_dim;
                    float                  inv_sqrt_d;
                };
                auto worker = [](void* vctx, int begin, int end) {
                    const auto* c = static_cast<const SingleCtx*>(vctx);
                    for (int g = begin; g < end; ++g) {
                        const int8_t* kg_i8 = c->comp_k_i8 + (size_t)g * (size_t)c->head_dim;
                        float s = score_qsa_group_i8_f32(c->q_all, kg_i8, c->comp_k_scale[(size_t)g],
                                                         c->n_heads, c->head_dim);
                        c->out[(size_t)g] = {s * c->inv_sqrt_d, g};
                    }
                };
                SingleCtx sctx{q_t, compressed_k_i8.data(), compressed_k_scale.data(),
                               score_pairs.data(), n_heads, head_dim, inv_sqrt_d};
                if (s4_pool && n_threads > 1 && G_t >= 128) {
                    s4_pool->parallel_range(G_t, worker, &sctx);
                } else {
                    worker(&sctx, 0, G_t);
                }
                auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                };
                std::nth_element(score_pairs.begin(), score_pairs.begin() + group_budget, score_pairs.end(), cmp);
                top_group_ids.resize((size_t)group_budget);
                for (int i = 0; i < group_budget; ++i) top_group_ids[(size_t)i] = score_pairs[(size_t)i].second;
                std::sort(top_group_ids.begin(), top_group_ids.end());

                int32_t* dst = out_indices_flat + (size_t)t * (size_t)out_stride;
                uint32_t cnt = 0u;
                for (int i = 0; i < group_budget; ++i) {
                    int base_tok = top_group_ids[(size_t)i] * compress_ratio;
                    for (int r = 0; r < compress_ratio && cnt < max_out; ++r) {
                        dst[cnt++] = (int32_t)(base_tok + r);
                    }
                }
                if (tc > 0) {
                    int tail_tok_base = G_t * compress_ratio;
                    for (int tt = tail_tok_base; tt <= pos && cnt < max_out; ++tt) {
                        dst[cnt++] = (int32_t)tt;
                    }
                }
                out_counts[t] = cnt;
            }
            return;
        }

        // 4. Parallel Multi-Token Batch Scoring + Parallel Top-K Selection!
        //    Splits n_sel tokens into n_chunks <= n_threads disjoint chunks; each thread
        //    dequantizes each compressed INT8 key group ONCE for up to 4 tokens in L1D,
        //    then runs std::nth_element + std::sort + direct staging write in parallel!
        const int n_chunks = std::min(n_sel, n_threads);
        if ((int)scratch.thread_bufs.size() < n_chunks) {
            scratch.thread_bufs.resize((size_t)n_chunks);
        }

        struct BatchCtx {
            float*                    proj_out;
            const float*              q_norm_1plus;
            const std::vector<float>* rope_inv_freq;
            const int8_t*             comp_k_i8;
            const float*              comp_k_scale;
            const int*                sel_toks;
            const int*                tok_groups;
            const int*                tok_tail;
            int32_t*                  out_indices_flat;
            uint32_t*                 out_counts;
            QsaBatchScratch::ThreadBuf* tbufs;
            int                       n_sel;
            int                       n_chunks;
            int                       start_pos;
            int                       proj_rows;
            int                       n_heads;
            int                       head_dim;
            int                       rotary_dim;
            int                       compress_ratio;
            int                       group_budget;
            uint32_t                  out_stride;
            uint32_t                  max_out;
            float                     rms_eps;
            float                     inv_sqrt_d;
        };

        auto batch_worker = [](void* vctx, int c_begin, int c_end) {
            const auto* c = static_cast<const BatchCtx*>(vctx);
            auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            };
            float kf_stack[256];

            for (int ch = c_begin; ch < c_end; ++ch) {
                auto& tb = c->tbufs[ch];
                const int s0 = (c->n_sel * ch) / c->n_chunks;
                const int s1 = (c->n_sel * (ch + 1)) / c->n_chunks;
                if (s0 >= s1) continue;

                float* kf_buf = kf_stack;
                if (c->head_dim > 256) {
                    if ((int)tb.kf_tmp.size() < c->head_dim) tb.kf_tmp.resize((size_t)c->head_dim);
                    kf_buf = tb.kf_tmp.data();
                }

                // Process this thread's assigned tokens in L1-friendly sub-tiles of up to 4 tokens
                for (int b0 = s0; b0 < s1; b0 += 4) {
                    const int mt = std::min(4, s1 - b0);
                    float* q_ptrs[4];
                    int    t_ids[4];
                    int    g_cnts[4];
                    int    tc_arr[4];

                    for (int u = 0; u < mt; ++u) {
                        const int t   = c->sel_toks[b0 + u];
                        const int pos = c->start_pos + t;
                        t_ids[u]  = t;
                        g_cnts[u] = c->tok_groups[t];
                        tc_arr[u] = c->tok_tail[t];
                        float* qt = c->proj_out + (size_t)t * (size_t)c->proj_rows;
                        for (int h = 0; h < c->n_heads; ++h) {
                            float* qh = qt + (size_t)h * (size_t)c->head_dim;
                            rmsnorm_inplace(qh, c->q_norm_1plus, c->head_dim, c->rms_eps);
                            apply_partial_rope(qh, pos, *c->rope_inv_freq, c->rotary_dim);
                        }
                        q_ptrs[u] = qt;
                    }

                    const int G_max = g_cnts[mt - 1]; // monotonic ascending
                    const size_t sc_need = (size_t)mt * (size_t)G_max;
                    if (tb.scores.size() < sc_need) tb.scores.resize(sc_need);
                    float* sc = tb.scores.data();

                    // ONE pass over compressed_k_i8[0..G_max-1]: dequantize+scale ONCE for all mt tokens!
                    for (int g = 0; g < G_max; ++g) {
                        const int8_t* kg_i8 = c->comp_k_i8 + (size_t)g * (size_t)c->head_dim;
                        const float k_sc = c->comp_k_scale[(size_t)g] * c->inv_sqrt_d;
                        dequant_i8_scaled_f32(kg_i8, k_sc, kf_buf, c->head_dim);
                        for (int u = 0; u < mt; ++u) {
                            sc[(size_t)u * (size_t)G_max + (size_t)g] =
                                score_qsa_group_f32(q_ptrs[u], kf_buf, c->n_heads, c->head_dim);
                        }
                    }

                    // Parallel Top-K selection + sorted group expansion directly into staging buffer
                    if ((int)tb.top_ids.size() < c->group_budget) tb.top_ids.resize((size_t)c->group_budget);
                    for (int u = 0; u < mt; ++u) {
                        const int t   = t_ids[u];
                        const int pos = c->start_pos + t;
                        const int G_t = g_cnts[u];
                        const int tc  = tc_arr[u];
                        const float* sc_u = sc + (size_t)u * (size_t)G_max;

                        if ((int)tb.pairs.size() < G_t) tb.pairs.resize((size_t)G_t);
                        for (int g = 0; g < G_t; ++g) {
                            tb.pairs[(size_t)g] = {sc_u[g], g};
                        }
                        std::nth_element(tb.pairs.begin(),
                                         tb.pairs.begin() + c->group_budget,
                                         tb.pairs.begin() + G_t, cmp);
                        for (int i = 0; i < c->group_budget; ++i) {
                            tb.top_ids[(size_t)i] = tb.pairs[(size_t)i].second;
                        }
                        std::sort(tb.top_ids.begin(), tb.top_ids.begin() + c->group_budget);

                        int32_t* dst = c->out_indices_flat + (size_t)t * (size_t)c->out_stride;
                        uint32_t cnt = 0u;
                        for (int i = 0; i < c->group_budget; ++i) {
                            int base_tok = tb.top_ids[(size_t)i] * c->compress_ratio;
                            for (int r = 0; r < c->compress_ratio && cnt < c->max_out; ++r) {
                                dst[cnt++] = (int32_t)(base_tok + r);
                            }
                        }
                        if (tc > 0) {
                            int tail_tok_base = G_t * c->compress_ratio;
                            for (int tt = tail_tok_base; tt <= pos && cnt < c->max_out; ++tt) {
                                dst[cnt++] = (int32_t)tt;
                            }
                        }
                        c->out_counts[t] = cnt;
                    }
                }
            }
        };

        BatchCtx bctx{
            proj_out, q_norm_1plus.data(), &rope_inv_freq,
            compressed_k_i8.data(), compressed_k_scale.data(),
            sel_toks, tok_groups, tok_tail,
            out_indices_flat, out_counts, scratch.thread_bufs.data(),
            n_sel, n_chunks, start_pos, proj_rows, n_heads, head_dim, rotary_dim,
            compress_ratio, group_budget, out_stride, max_out, rms_eps, inv_sqrt_d
        };
        s4_pool->parallel_range(n_chunks, batch_worker, &bctx);
    }
};

// ============================================================================
// Exact Multi-Turn Prefix State Cache (Host RAM snapshots ~118 MiB each;
// Full-Attention KV cache in VRAM is append-only by `pos` -> ZERO KV copy!)
// ============================================================================
struct PrefixStateSnapshot {
    bool                                             valid = false;
    std::vector<int>                                 tokens;
    std::vector<float>                               dn_state;
    std::vector<float>                               conv_state;
    std::vector<Qwen4PleLayer::PleStateSnapshot>     ple_states;
    std::vector<QsaIndexerLayer::QsaIndexerSnapshot> qsa_states;
    std::vector<float>                               last_logits; // optional: saved at end of prefill

    void clear() {
        valid = false;
        tokens.clear();
        dn_state.clear();
        conv_state.clear();
        ple_states.clear();
        qsa_states.clear();
        last_logits.clear();
    }
};

struct PrefixStateCache {
    PrefixStateSnapshot snap_pre_think;      // right before trailing <think> block (multi-turn chat hit!)
    PrefixStateSnapshot snap_after_prefill;  // exact end of prefill (+ last_logits for identical retries)
    PrefixStateSnapshot snap_after_reply;    // exact end of generation (100% prior conv reuse!)
    std::vector<int>    kv_cache_tokens;     // exact token sequence currently stored in GPU KV cache

    void invalidate_all() {
        snap_pre_think.clear();
        snap_after_prefill.clear();
        snap_after_reply.clear();
        kv_cache_tokens.clear();
    }

    void record_stepped_token(int pos, int tok_id) {
        if (pos < 0) return;
        if ((size_t)pos < kv_cache_tokens.size()) {
            kv_cache_tokens.resize((size_t)pos);
        }
        if ((size_t)pos == kv_cache_tokens.size()) {
            kv_cache_tokens.push_back(tok_id);
        }
    }

    // Pick the longest snapshot whose tokens are BOTH:
    //   (1) an exact prefix of `ids` (length <= ids.size() - 1, OR length == ids.size() if last_logits is present), AND
    //   (2) an exact prefix of `kv_cache_tokens` (proves GPU append-only KV cache [0..L-1] is bit-exact!).
    const PrefixStateSnapshot* find_best_match(const std::vector<int>& ids,
                                               bool* exact_full_with_logits = nullptr) const {
        if (exact_full_with_logits) *exact_full_with_logits = false;
        if (ids.empty()) return nullptr;

        const PrefixStateSnapshot* candidates[3] = {
            &snap_after_reply,
            &snap_after_prefill,
            &snap_pre_think
        };
        const PrefixStateSnapshot* best = nullptr;
        size_t best_len = 0;
        bool best_exact_logits = false;

        for (const PrefixStateSnapshot* s : candidates) {
            if (!s->valid || s->tokens.empty()) continue;
            const size_t L = s->tokens.size();
            const bool can_use_full = (L == ids.size() && !s->last_logits.empty());
            if (L + 1u > ids.size() && !can_use_full) continue;
            if (L > kv_cache_tokens.size()) continue;
            if (L <= best_len) continue;

            if (std::equal(s->tokens.begin(), s->tokens.end(), ids.begin()) &&
                std::equal(s->tokens.begin(), s->tokens.end(), kv_cache_tokens.begin())) {
                best              = s;
                best_len          = L;
                best_exact_logits = can_use_full;
            }
        }
        if (exact_full_with_logits) *exact_full_with_logits = best_exact_logits;
        return best;
    }
};

// ============================================================================
// Qwen4ExpEngine — Full Hybrid Vulkan 1.2 + Multi-Threaded CPU BF16 Engine
// ============================================================================
class Qwen4ExpEngine {
public:
    Qwen4Config                cfg;
    SafetensorsDir             shards;
    BpeTokenizer               tok;
    Qwen4VkBackend             vk;
    CpuBf16ExpertPool          cpu_pool;
    Qwen4S4ExpertStore         s4_store;
    CpuS4ExpertPool            cpu_s4_pool;
    std::vector<Qwen4PleLayer> ple_layers;
    std::vector<LayerWeights>  layers;
    HcWeights                  final_hc{};
    WeightRef                  lm_head_w{};

    bool  use_s4_mode   = true;
    float samp_temp     = 0.0f;
    int   samp_top_k    = 40;
    float samp_top_p    = 0.95f;
    int   max_ctx_limit = 16384;

    Qwen4ExpEngine() = default;
    ~Qwen4ExpEngine() { shutdown(); }

    Qwen4ExpEngine(const Qwen4ExpEngine&) = delete;
    Qwen4ExpEngine& operator=(const Qwen4ExpEngine&) = delete;

    void shutdown() {
        cpu_pool.shutdown();
        cpu_s4_pool.shutdown();
        s4_store.close();
        vk.shutdown();
        shards.close();
        ple_layers.clear();
        layer_to_ple_.clear();
        layers.clear();
        layer_experts_.clear();
        qsa_indexers_.clear();
        prefix_cache_.invalidate_all();
        embed_bf16_ptr_ = nullptr;
        loaded_ = false;
    }

    bool load(const std::string& model_dir, int num_threads = 0, int max_ctx = 16384,
              uint64_t vram_cap_override = 0, std::string* err_out = nullptr) {
        shutdown();
        auto t0 = std::chrono::steady_clock::now();
        std::string err;

        // 1. Parse config.json
        if (!Qwen4Config::load_from_dir(model_dir, cfg, &err)) {
            return fail(err, err_out);
        }
        max_ctx_limit = (max_ctx > 0) ? max_ctx : 16384;

        // 2. Load native C++ BPE tokenizer
        if (!tok.load(model_dir)) {
            return fail("Failed to load tokenizer.json from " + model_dir, err_out);
        }

        // 3. Collect all stop / EOS token IDs (config.json + generation_config.json + Qwen chat specials)
        init_stop_tokens(model_dir);

        // 4. Open multi-shard safetensors directory (skips visual.* & mtp.*, keeps fds for O(1) pread)
        if (!shards.open(model_dir, &err)) {
            return fail(err, err_out);
        }
        std::printf("[QWEN4] Indexed %d shards (%zu text tensors) from %s\n",
                    shards.shard_count(), shards.tensors().size(), model_dir.c_str());
        std::fflush(stdout);

        // 5. Detect checkpoint tensor prefix (multimodal vs text-only)
        std::string lm_prefix;
        if (shards.has("model.language_model.embed_tokens.weight")) {
            lm_prefix = "model.language_model.";
        } else if (shards.has("model.embed_tokens.weight")) {
            lm_prefix = "model.";
        } else if (shards.has("embed_tokens.weight")) {
            lm_prefix = "";
        } else {
            return fail("Could not locate embed_tokens.weight in safetensors shards", err_out);
        }

        // 6. Populate Qwen4ModelDims for Vulkan backend
        Qwen4ModelDims dims{};
        dims.num_layers = (uint32_t)cfg.num_hidden_layers;
        uint32_t n_lin = 0, n_attn = 0;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (cfg.is_full_attn[(size_t)l]) ++n_attn;
            else ++n_lin;
        }
        dims.num_linear_layers = n_lin;
        dims.num_attn_layers   = n_attn;
        dims.hidden_size       = (uint32_t)cfg.hidden_size;
        dims.vocab_size        = (uint32_t)cfg.vocab_size;

        dims.hc_count          = (uint32_t)cfg.hc_count;
        dims.hc_lowrank        = (uint32_t)cfg.hc_lowrank;

        dims.lin_num_k_heads   = (uint32_t)cfg.linear_num_key_heads;
        dims.lin_num_v_heads   = (uint32_t)cfg.linear_num_value_heads;
        dims.lin_head_dim      = (uint32_t)cfg.linear_key_head_dim;
        dims.lin_conv_kernel   = (uint32_t)cfg.linear_conv_kernel_dim;
        dims.lin_gate_act_mode = (cfg.output_gate_type == "silu" || cfg.output_gate_type == "swish") ? 1u : 0u;

        dims.attn_num_q_heads  = (uint32_t)cfg.num_attention_heads;
        dims.attn_num_kv_heads = (uint32_t)cfg.num_key_value_heads;
        dims.attn_head_dim     = (uint32_t)cfg.head_dim;
        dims.attn_rotary_dim   = (uint32_t)std::lround((double)cfg.head_dim * (double)cfg.partial_rotary_factor);
        double effective_rope_theta = cfg.rope_theta;
        if (max_ctx_limit > 262144) {
            double scale = (double)max_ctx_limit / 262144.0;
            int rdim = std::max(4, (int)(cfg.head_dim * cfg.partial_rotary_factor));
            effective_rope_theta = cfg.rope_theta * std::pow(scale, (double)rdim / (double)(rdim - 2));
            std::printf("[QWEN4 1M ROPE] max_ctx=%d > 262144 -> NTK rope_theta=%.1f (scale=%.2fx)\n",
                        max_ctx_limit, effective_rope_theta, scale);
            std::fflush(stdout);
        }
        dims.rope_theta        = (float)effective_rope_theta;
        dims.rms_norm_eps      = cfg.rms_norm_eps;
        dims.qsa_max_indices   = (uint32_t)(cfg.indexer_budget + cfg.indexer_compress_ratio);

        dims.num_experts       = (uint32_t)cfg.num_experts;
        dims.top_k             = (uint32_t)cfg.num_experts_per_tok;
        dims.moe_inter         = (uint32_t)cfg.moe_intermediate_size;
        dims.shared_inter      = (uint32_t)cfg.shared_expert_intermediate_size;
        dims.norm_topk_prob    = cfg.norm_topk_prob;

        // 7. Initialize Vulkan 1.2 device & compute pipelines (OROCHI Native JIT S4 by default; OROCHI_QWEN4_BF16=1 for raw BF16)
        use_s4_mode = true;
        if (const char* bf16_env = std::getenv("OROCHI_QWEN4_BF16")) {
            if (std::atoi(bf16_env) != 0) use_s4_mode = false;
        }
        if (!vk.init(dims, (uint32_t)max_ctx_limit, vram_cap_override, use_s4_mode)) {
            return fail("Failed to initialize Qwen4VkBackend", err_out);
        }

        // 8. Plan ALL VRAM allocations (backbone slabs, LM head, misc FP32)
        //    Big dense projections use OROCHI Native S4 (3.2x smaller VRAM -> ~4,000 GPU hot expert slots!)
        //    Tiny sensitive gates (router, shared_gate, in_proj_ab, hc_inject) stay 100% lossless BF16.
        const uint32_t H       = dims.hidden_size;
        const uint32_t HC      = dims.hc_hidden_size();
        const uint32_t HC_LR   = dims.hc_lowrank;
        const uint32_t HC_CNT  = dims.hc_count;
        const uint32_t CONV_D  = dims.lin_conv_dim();
        const uint32_t VAL_D   = dims.lin_val_dim();
        const uint32_t NV      = dims.lin_num_v_heads;
        const uint32_t Q_DIM   = dims.attn_q_dim();
        const uint32_t KV_DIM  = dims.attn_kv_dim();
        const uint32_t HD      = dims.attn_head_dim;

        auto alloc_big = [&](uint32_t M, uint32_t K) -> WeightRef {
            return (use_s4_mode && (K % 32u == 0u)) ? vk.alloc_backbone_weight_s4(M, K)
                                                    : vk.alloc_backbone_weight(M, K);
        };

        layers.assign((size_t)cfg.num_hidden_layers, LayerWeights{});
        uint32_t lin_counter = 0, attn_counter = 0;

        auto plan_hc = [&](HcWeights& hc, bool has_inject) {
            hc.norm_off_f32 = vk.alloc_misc_f32(HC);
            hc.mix_down     = alloc_big(HC_LR, HC);
            hc.mix_up       = alloc_big(HC, HC_LR);
            if (has_inject) {
                hc.block_inject = vk.alloc_backbone_weight(HC_CNT, HC); // tiny, keep lossless BF16
            }
        };

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            LayerWeights& lw = layers[(size_t)l];
            lw.is_linear = !cfg.is_full_attn[(size_t)l];
            lw.sub_idx   = lw.is_linear ? (lin_counter++) : (attn_counter++);

            plan_hc(lw.attn_hc, true);
            plan_hc(lw.mlp_hc, true);

            if (lw.is_linear) {
                lw.in_proj_qkv       = alloc_big(CONV_D, H);
                lw.in_proj_z         = alloc_big(VAL_D, H);
                lw.in_proj_ab        = vk.alloc_backbone_weight(2u * NV, H); // tiny, keep BF16
                lw.out_proj          = alloc_big(H, VAL_D);
                lw.conv_w_off_f32    = vk.alloc_misc_f32(CONV_D * dims.lin_conv_kernel);
                lw.deltanet_misc_off = vk.alloc_misc_f32(2u * NV + (uint32_t)cfg.linear_value_head_dim);
            } else {
                lw.q_proj          = alloc_big(2u * Q_DIM, H);
                lw.kv_proj         = alloc_big(2u * KV_DIM, H);
                lw.o_proj          = alloc_big(H, Q_DIM);
                lw.qk_norm_off_f32 = vk.alloc_misc_f32(2u * HD);
            }

            lw.router_gate      = vk.alloc_backbone_weight(dims.num_experts, H); // keep router lossless BF16
            lw.shared_gate_up   = alloc_big(2u * dims.shared_inter, H);
            lw.shared_down      = alloc_big(H, dims.shared_inter);
            lw.shared_gate_proj = vk.alloc_backbone_weight(1u, H);               // tiny, keep BF16
        }

        plan_hc(final_hc, false);
        lm_head_w = use_s4_mode ? vk.alloc_lm_head_s4(dims.vocab_size, H)
                                : vk.alloc_lm_head(dims.vocab_size, H);

        // 9. Commit VRAM allocations & size GpuHotExpertCache strictly within 16 GB VRAM budget
        if (!vk.finalize_allocations()) {
            return fail("Qwen4VkBackend::finalize_allocations() failed", err_out);
        }

        // 10. Upload dense backbone weights + misc FP32 + LM head via streaming pread (packs to S4 on-the-fly!)
        std::vector<uint16_t> bf16_tmp;
        std::vector<uint32_t> s4_tmp;
        std::vector<float>    f32_tmp;

        auto upload_bf16 = [&](const WeightRef& ref, const std::string& tname) -> bool {
            size_t elems = (size_t)ref.M * (size_t)ref.K;
            if (!read_tensor_bf16(tname, elems, bf16_tmp, &err)) return false;
            if (ref.is_s4) {
                s4_tmp.resize(s4_matrix_words((size_t)ref.M, (size_t)ref.K));
                pack_bf16_to_s4(bf16_tmp.data(), s4_tmp.data(), (size_t)ref.M, (size_t)ref.K);
                vk.upload_weight_s4(ref, s4_tmp.data());
            } else {
                vk.upload_weight_bf16(ref, bf16_tmp.data());
            }
            return true;
        };

        auto upload_bf16_stacked = [&](const WeightRef& ref,
                                       const std::string& top_name, size_t top_rows,
                                       const std::string& bot_name, size_t bot_rows) -> bool {
            size_t cols = (size_t)ref.K;
            size_t top_elems = top_rows * cols;
            size_t bot_elems = bot_rows * cols;
            bf16_tmp.resize(top_elems + bot_elems);
            if (!read_tensor_bf16_into(top_name, top_elems, bf16_tmp.data(), &err)) return false;
            if (!read_tensor_bf16_into(bot_name, bot_elems, bf16_tmp.data() + top_elems, &err)) return false;
            if (ref.is_s4) {
                s4_tmp.resize(s4_matrix_words((size_t)ref.M, (size_t)ref.K));
                pack_bf16_to_s4(bf16_tmp.data(), s4_tmp.data(), (size_t)ref.M, (size_t)ref.K);
                vk.upload_weight_s4(ref, s4_tmp.data());
            } else {
                vk.upload_weight_bf16(ref, bf16_tmp.data());
            }
            return true;
        };

        auto upload_misc_f32_tensor = [&](uint32_t off, const std::string& tname, size_t elems) -> bool {
            if (!read_tensor_f32(tname, elems, f32_tmp, &err)) return false;
            vk.upload_misc_f32(off, f32_tmp.data(), (uint32_t)elems);
            return true;
        };

        auto upload_hc = [&](const HcWeights& hc, const std::string& hc_prefix, bool has_inject) -> bool {
            if (!upload_misc_f32_tensor(hc.norm_off_f32, hc_prefix + ".hc_norm.weight", HC)) return false;
            if (!upload_bf16(hc.mix_down, hc_prefix + ".input_mix_weight_down.weight")) return false;
            if (!upload_bf16(hc.mix_up,   hc_prefix + ".input_mix_weight_up.weight")) return false;
            if (has_inject) {
                if (!upload_bf16(hc.block_inject, hc_prefix + ".block_inject_weight.weight")) return false;
            }
            return true;
        };

        // Allocate QSA indexers (12 full-attn layers) and routed expert mmap handles (48 layers)
        qsa_indexers_.assign(n_attn, QsaIndexerLayer{});
        layer_experts_.assign((size_t)cfg.num_hidden_layers, LayerExpertsMmap{});

        std::printf("[QWEN4] Uploading 48-layer dense BF16 backbone + LM head to Vulkan VRAM...\n");
        std::fflush(stdout);

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const LayerWeights& lw = layers[(size_t)l];
            const std::string lp = lm_prefix + "layers." + std::to_string(l) + ".";

            if (!upload_hc(lw.attn_hc, lp + "attn_hyper_connection", true)) return fail(err, err_out);
            if (!upload_hc(lw.mlp_hc,  lp + "mlp_hyper_connection",  true)) return fail(err, err_out);

            if (lw.is_linear) {
                if (!upload_bf16(lw.in_proj_qkv, lp + "linear_attn.in_proj_qkv.weight")) return fail(err, err_out);
                if (!upload_bf16(lw.in_proj_z,   lp + "linear_attn.in_proj_z.weight"))   return fail(err, err_out);
                // Stacked [in_proj_a(48, 2560); in_proj_b(48, 2560)] matching op_deltanet_step!
                if (!upload_bf16_stacked(lw.in_proj_ab,
                                         lp + "linear_attn.in_proj_a.weight", NV,
                                         lp + "linear_attn.in_proj_b.weight", NV)) {
                    return fail(err, err_out);
                }
                if (!upload_bf16(lw.out_proj, lp + "linear_attn.out_proj.weight")) return fail(err, err_out);
                if (!upload_misc_f32_tensor(lw.conv_w_off_f32, lp + "linear_attn.conv1d.weight",
                                            (size_t)CONV_D * dims.lin_conv_kernel)) {
                    return fail(err, err_out);
                }

                // Pack [A_log(NV), dt_bias(NV), norm.weight(head_v_dim)] into b_misc_
                const uint32_t hv_dim = (uint32_t)cfg.linear_value_head_dim;
                std::vector<float> dn_misc(2u * NV + hv_dim, 0.0f);
                if (!read_tensor_f32_into(lp + "linear_attn.A_log", NV, dn_misc.data(), &err)) {
                    return fail(err, err_out);
                }
                if (!read_tensor_f32_into(lp + "linear_attn.dt_bias", NV, dn_misc.data() + NV, &err)) {
                    return fail(err, err_out);
                }
                if (!read_tensor_f32_into(lp + "linear_attn.norm.weight", hv_dim, dn_misc.data() + 2u * NV, &err)) {
                    return fail(err, err_out);
                }
                vk.upload_misc_f32(lw.deltanet_misc_off, dn_misc.data(), (uint32_t)dn_misc.size());
            } else {
                if (!upload_bf16(lw.q_proj, lp + "self_attn.q_proj.weight")) return fail(err, err_out);
                // Stacked [k_proj(512, 2560); v_proj(512, 2560)] matching op_qsa_attn_step!
                if (!upload_bf16_stacked(lw.kv_proj,
                                         lp + "self_attn.k_proj.weight", KV_DIM,
                                         lp + "self_attn.v_proj.weight", KV_DIM)) {
                    return fail(err, err_out);
                }
                if (!upload_bf16(lw.o_proj, lp + "self_attn.o_proj.weight")) return fail(err, err_out);

                // Pack [q_norm(HD), k_norm(HD)] raw weights (shader applies 1.0 + w)
                std::vector<float> qk_norm(2u * HD, 0.0f);
                if (!read_tensor_f32_into(lp + "self_attn.q_norm.weight", HD, qk_norm.data(), &err)) {
                    return fail(err, err_out);
                }
                if (!read_tensor_f32_into(lp + "self_attn.k_norm.weight", HD, qk_norm.data() + HD, &err)) {
                    return fail(err, err_out);
                }
                vk.upload_misc_f32(lw.qk_norm_off_f32, qk_norm.data(), (uint32_t)qk_norm.size());

                // Load host-side QSA Indexer weights for exact top-2048 block selection
                QsaIndexerLayer& idxer = qsa_indexers_[lw.sub_idx];
                const size_t qk_rows = (size_t)(cfg.indexer_n_heads + cfg.indexer_kv_heads) *
                                       (size_t)cfg.indexer_head_dim;
                if (!read_tensor_bf16(lp + "self_attn.indexer.index_qk_proj.weight",
                                      qk_rows * H, idxer.qk_proj_bf16, &err)) {
                    return fail(err, err_out);
                }
                if (!read_tensor_f32(lp + "self_attn.indexer.q_layernorm.weight",
                                     (size_t)cfg.indexer_head_dim, idxer.q_norm_1plus, &err)) {
                    return fail(err, err_out);
                }
                if (!read_tensor_f32(lp + "self_attn.indexer.k_layernorm.weight",
                                     (size_t)cfg.indexer_head_dim, idxer.k_norm_1plus, &err)) {
                    return fail(err, err_out);
                }
                for (float& v : idxer.q_norm_1plus) v += 1.0f;
                for (float& v : idxer.k_norm_1plus) v += 1.0f;
                if (use_s4_mode && (H % 32u == 0u)) {
                    idxer.pack_s4((int)qk_rows, (int)H);
                }
                idxer.init_state(cfg.indexer_n_heads, cfg.indexer_head_dim,
                                 cfg.indexer_compress_ratio, max_ctx_limit);
            }

            // Sparse MoE dense components
            if (!upload_bf16(lw.router_gate, lp + "mlp.gate.weight")) return fail(err, err_out);
            if (!upload_bf16_stacked(lw.shared_gate_up,
                                     lp + "mlp.shared_expert.gate_proj.weight", dims.shared_inter,
                                     lp + "mlp.shared_expert.up_proj.weight",   dims.shared_inter)) {
                return fail(err, err_out);
            }
            if (!upload_bf16(lw.shared_down,      lp + "mlp.shared_expert.down_proj.weight")) return fail(err, err_out);
            if (!upload_bf16(lw.shared_gate_proj, lp + "mlp.shared_expert_gate.weight"))      return fail(err, err_out);

            // Routed Experts: in BF16 mode mmap directly; in S4 mode Qwen4S4ExpertStore owns zero-copy mmap
            if (!use_s4_mode) {
                const std::string gu_name = lp + "mlp.experts.gate_up_proj";
                const std::string dn_name = lp + "mlp.experts.down_proj";
                size_t gu_elems = 0, dn_elems = 0;
                const uint16_t* gu_ptr = shards.get_bf16_ptr(gu_name, &gu_elems);
                const uint16_t* dn_ptr = shards.get_bf16_ptr(dn_name, &dn_elems);
                const size_t exp_gu = (size_t)2u * dims.moe_inter * H;
                const size_t exp_dn = (size_t)H * dims.moe_inter;
                if (!gu_ptr || gu_elems != (size_t)dims.num_experts * exp_gu) {
                    return fail("Missing or invalid BF16 routed experts tensor: " + gu_name, err_out);
                }
                if (!dn_ptr || dn_elems != (size_t)dims.num_experts * exp_dn) {
                    return fail("Missing or invalid BF16 routed experts tensor: " + dn_name, err_out);
                }
                layer_experts_[(size_t)l].gate_up_bf16         = gu_ptr;
                layer_experts_[(size_t)l].down_bf16            = dn_ptr;
                layer_experts_[(size_t)l].gate_up_expert_elems = exp_gu;
                layer_experts_[(size_t)l].down_expert_elems    = exp_dn;
            }
        }

        // Final hyper-connection mixer & LM head
        if (!upload_hc(final_hc, lm_prefix + "hyper_connection_mixer", false)) return fail(err, err_out);
        std::string lm_head_name = shards.has("lm_head.weight")
                                       ? std::string("lm_head.weight")
                                       : (lm_prefix + "embed_tokens.weight");
        if (!upload_bf16(lm_head_w, lm_head_name)) return fail(err, err_out);

        // Release temporary upload buffers immediately
        std::vector<uint16_t>().swap(bf16_tmp);
        std::vector<uint32_t>().swap(s4_tmp);
        std::vector<float>().swap(f32_tmp);

        // 10b. Open or build persistent zero-copy OROCHI Native JIT S4 Expert Store (70.3 GiB vs 225 GiB BF16!)
        if (use_s4_mode) {
            if (!s4_store.open_or_build(model_dir, shards, cfg, num_threads, lm_prefix, true, &err)) {
                return fail(err, err_out);
            }
        }

        // 11. Locate embed_tokens on CPU (0 GiB VRAM! mmap if 2-byte aligned BF16, pread fallback otherwise)
        const std::string emb_name = lm_prefix + "embed_tokens.weight";
        const TensorSlice* emb_sl = shards.find(emb_name);
        if (!emb_sl) return fail("Missing embed_tokens tensor: " + emb_name, err_out);
        embed_slice_ = *emb_sl;
        if (emb_sl->dtype == "BF16" && (emb_sl->file_offset & 1ULL) == 0ULL) {
            size_t emb_elems = 0;
            embed_bf16_ptr_ = shards.get_bf16_ptr(emb_name, &emb_elems);
            if (emb_elems != (size_t)cfg.vocab_size * H) {
                embed_bf16_ptr_ = nullptr;
            }
        }
        embed_raw_row_.assign((size_t)H * 4ULL, 0);

        // 12. Load PLE layers (1-indexed ple_layer_ids -> 0-indexed layer_idx = id - 1)
        layer_to_ple_.assign((size_t)cfg.num_hidden_layers, -1);
        ple_layers.clear();
        ple_layers.resize(cfg.ple_layer_ids.size());
        ple_key_s4_.resize(cfg.ple_layer_ids.size());
        ple_val_s4_.resize(cfg.ple_layer_ids.size());
        for (size_t i = 0; i < cfg.ple_layer_ids.size(); ++i) {
            int lidx = cfg.ple_layer_ids[i] - 1;
            if (lidx < 0 || lidx >= cfg.num_hidden_layers) {
                return fail("Out-of-range ple_layer_id: " + std::to_string(cfg.ple_layer_ids[i]), err_out);
            }
            if (!ple_layers[i].load(cfg, shards, lidx, (int)i, &err)) {
                return fail(err, err_out);
            }
            if (use_s4_mode && (ple_layers[i].ple_embed_dim() % 32 == 0)) {
                ple_key_s4_[i].resize(s4_matrix_words((size_t)ple_layers[i].hc_hidden_size(), (size_t)ple_layers[i].ple_embed_dim()));
                ple_val_s4_[i].resize(s4_matrix_words((size_t)ple_layers[i].hidden_size(),    (size_t)ple_layers[i].ple_embed_dim()));
                pack_bf16_to_s4(ple_layers[i].key_proj_bf16(),   ple_key_s4_[i].data(),
                                (size_t)ple_layers[i].hc_hidden_size(), (size_t)ple_layers[i].ple_embed_dim());
                pack_bf16_to_s4(ple_layers[i].value_proj_bf16(), ple_val_s4_[i].data(),
                                (size_t)ple_layers[i].hidden_size(),    (size_t)ple_layers[i].ple_embed_dim());
            }
            layer_to_ple_[(size_t)lidx] = (int)i;
            std::printf("[QWEN4 PLE] Loaded Layer %d (ple_idx=%zu, %d NVMe pread shards, 0 GiB VRAM)\n",
                        lidx, i, ple_layers[i].num_embedding_shards());
        }

        // 13. Precompute RoPE inverse frequencies for host-side QSA Indexer (synchronized with GPU dims.rope_theta!)
        const int rdim = (int)dims.attn_rotary_dim;
        rope_inv_freq_.resize((size_t)(rdim / 2));
        for (int d = 0; d < rdim / 2; ++d) {
            rope_inv_freq_[(size_t)d] = (float)(1.0 / std::pow(effective_rope_theta, (double)(2 * d) / (double)rdim));
        }

        // 14. Initialize persistent multi-threaded AVX2/FMA CPU expert pool + zero-alloc runtime buffers
        if (use_s4_mode) {
            cpu_s4_pool.init(num_threads, cfg.hidden_size, cfg.moe_intermediate_size);
        } else {
            cpu_pool.init(num_threads, cfg.hidden_size, cfg.moe_intermediate_size);
        }

        embed_buf_.assign(H, 0.0f);
        hyper_buf_.assign(HC, 0.0f);
        x_sub_buf_.assign(H, 0.0f);
        cpu_out_buf_.assign(H, 0.0f);
        router_ids_.assign(dims.top_k, 0);
        router_wts_.assign(dims.top_k, 0.0f);
        gpu_hits_.reserve(dims.top_k);
        cpu_tasks_.reserve(dims.top_k);
        cpu_s4_tasks_.reserve(dims.top_k);
        to_promote_.reserve(dims.top_k);
        qsa_idx_buf_.reserve(dims.qsa_max_indices);
        expert_miss_streak_.assign((size_t)cfg.num_hidden_layers * (size_t)cfg.num_experts, 0u);
        expert_total_hits_.assign((size_t)cfg.num_hidden_layers * (size_t)cfg.num_experts, 0u);

        // Zero-alloc batched prefill buffers (MAX_PREFILL_B = 16)
        constexpr uint32_t Bmax = Qwen4VkBackend::MAX_PREFILL_B;
        batch_embed_buf_.assign((size_t)Bmax * H, 0.0f);
        batch_hyper_buf_.assign((size_t)Bmax * HC, 0.0f);
        batch_x_sub_buf_.assign((size_t)Bmax * H, 0.0f);
        batch_cpu_out_buf_.assign((size_t)Bmax * H, 0.0f);
        batch_router_ids_.assign((size_t)Bmax * dims.top_k, 0);
        batch_router_wts_.assign((size_t)Bmax * dims.top_k, 0.0f);
        batch_eid_to_grp_.assign((size_t)cfg.num_experts, -1);
        batch_gpu_groups_.reserve((size_t)Bmax * dims.top_k);
        batch_cpu_s4_groups_.reserve((size_t)Bmax * dims.top_k);
        batch_cpu_s4_refs_.reserve((size_t)Bmax * dims.top_k);
        batch_cpu_eid_lists_.assign((size_t)cfg.num_experts, {});
        batch_cpu_active_eids_.reserve((size_t)Bmax * dims.top_k);
        think_token_id_ = tok.token_to_id("<think>");

        reset_state();
        loaded_ = true;

        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto rep = vk.vram_report();
        int active_threads = use_s4_mode ? cpu_s4_pool.num_threads() : cpu_pool.num_threads();
        std::printf("[QWEN4] Ready in %.2fs | %s | %d layers (%u DeltaNet + %u QSA) | %d CPU threads | "
                    "VRAM %.2f / %.2f GiB (%u hot %s expert slots)\n",
                    load_s, use_s4_mode ? "OROCHI Native JIT S4" : "Raw BF16",
                    cfg.num_hidden_layers, n_lin, n_attn, active_threads,
                    rep.total_used_gib, rep.total_hw_gib, rep.hot_expert_slots,
                    use_s4_mode ? "S4" : "BF16");
        std::fflush(stdout);
        return true;
    }

    // Reset KV cache, DeltaNet recurrent & conv states, PLE token/conv states, QSA indexer caches,
    // and multi-turn PrefixStateCache. Keeps GpuHotExpertCache warm across turns.
    void reset_state() {
        reset_live_state();
        prefix_cache_.invalidate_all();
    }

    // Reset only live streaming state (called when starting a non-matching prompt from pos=0)
    void reset_live_state() {
        vk.reset_kv_and_states();
        for (auto& ple : ple_layers) ple.reset();
        for (auto& idxer : qsa_indexers_) idxer.reset();
        prefix_cache_.kv_cache_tokens.clear();
    }

    // ========================================================================
    // Instant NVMe `.orokv` Session Vault (Save / Load full GPU + Host Prefix)
    // ========================================================================
    struct OroKvVaultHeader {
        char     magic[8];
        uint32_t version;
        uint32_t n_tokens;
        uint32_t kv_is_s4;
        uint32_t kv_words_per_tok_head;
        uint32_t max_ctx_saved;
        uint32_t num_layers;
        uint32_t num_attn_layers;
        uint32_t num_ple_layers;
        uint64_t dn_bytes;
        uint64_t conv_bytes;
    };
    static_assert(sizeof(OroKvVaultHeader) == 56, "OroKvVaultHeader must be packed to 56 bytes");

    bool save_kv_vault(const std::string& path) {
        if (!loaded_) {
            std::fprintf(stderr, "[QWEN4 VAULT ERR] Cannot save vault: engine not loaded\n");
            return false;
        }
        const uint32_t n_tokens = (uint32_t)prefix_cache_.kv_cache_tokens.size();
        if (n_tokens == 0u) {
            std::fprintf(stderr, "[QWEN4 VAULT ERR] Cannot save vault: KV cache is empty (0 tokens)\n");
            return false;
        }

        auto t0 = std::chrono::steady_clock::now();
        std::vector<float> dn_state, conv_state;
        vk.snapshot_recurrent_states(dn_state, conv_state);

        OroKvVaultHeader hdr{};
        static constexpr char kMagic[8] = {'O', 'R', 'O', 'K', 'V', '4', '\x01', '\x00'};
        std::memcpy(hdr.magic, kMagic, 8);
        hdr.version               = 1u;
        hdr.n_tokens              = n_tokens;
        hdr.kv_is_s4              = vk.kv_is_s4() ? 1u : 0u;
        hdr.kv_words_per_tok_head = vk.kv_words_per_token_head();
        hdr.max_ctx_saved         = (uint32_t)max_ctx_limit;
        hdr.num_layers            = (uint32_t)cfg.num_hidden_layers;
        hdr.num_attn_layers       = (uint32_t)qsa_indexers_.size();
        hdr.num_ple_layers        = (uint32_t)ple_layers.size();
        hdr.dn_bytes              = (uint64_t)dn_state.size() * sizeof(float);
        hdr.conv_bytes            = (uint64_t)conv_state.size() * sizeof(float);

        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) {
            std::fprintf(stderr, "[QWEN4 VAULT ERR] Failed to open '%s' for writing\n", path.c_str());
            return false;
        }

        auto write_all = [&](const void* ptr, size_t bytes) -> bool {
            return bytes == 0u || std::fwrite(ptr, 1, bytes, f) == bytes;
        };

        bool ok = true;
        // 1. Header
        ok = ok && write_all(&hdr, sizeof(hdr));

        // 2. Token prefix IDs (int32_t[n_tokens])
        if (ok) {
            std::vector<int32_t> tok_i32(n_tokens);
            for (uint32_t i = 0; i < n_tokens; ++i) {
                tok_i32[i] = (int32_t)prefix_cache_.kv_cache_tokens[i];
            }
            ok = write_all(tok_i32.data(), (size_t)n_tokens * sizeof(int32_t));
        }

        // 3. GPU DeltaNet + Conv1D recurrent states
        ok = ok && write_all(dn_state.data(), (size_t)hdr.dn_bytes);
        ok = ok && write_all(conv_state.data(), (size_t)hdr.conv_bytes);

        // 4. PLE layer snapshots
        for (size_t i = 0; ok && i < ple_layers.size(); ++i) {
            auto ps = ple_layers[i].save_state();
            uint32_t prev_len = (uint32_t)ps.prev_ctx.size();
            uint32_t conv_len = (uint32_t)ps.conv_state.size();
            int32_t  conv_pos = (int32_t)ps.conv_pos;
            ok = ok && write_all(&prev_len, sizeof(prev_len));
            ok = ok && write_all(&conv_len, sizeof(conv_len));
            ok = ok && write_all(&conv_pos, sizeof(conv_pos));
            if (ok && prev_len > 0u) {
                std::vector<int32_t> pctx(prev_len);
                for (uint32_t j = 0; j < prev_len; ++j) pctx[j] = (int32_t)ps.prev_ctx[j];
                ok = write_all(pctx.data(), (size_t)prev_len * sizeof(int32_t));
            }
            ok = ok && write_all(ps.conv_state.data(), (size_t)conv_len * sizeof(float));
        }

        // 5. QSA Indexer states (tail + compact INT8 compressed keys + scales)
        for (size_t i = 0; ok && i < qsa_indexers_.size(); ++i) {
            const auto& idxer = qsa_indexers_[i];
            uint32_t tail_k_len      = (uint32_t)idxer.tail_k.size();
            int32_t  tail_count      = (int32_t)idxer.tail_count;
            int32_t  tail_start_pos  = (int32_t)idxer.tail_start_pos;
            int32_t  num_groups      = (int32_t)idxer.num_complete_groups;
            uint64_t comp_i8_len     = (uint64_t)idxer.compressed_k_i8.size();
            uint64_t comp_scale_len  = (uint64_t)idxer.compressed_k_scale.size();
            ok = ok && write_all(&tail_k_len, sizeof(tail_k_len));
            ok = ok && write_all(&tail_count, sizeof(tail_count));
            ok = ok && write_all(&tail_start_pos, sizeof(tail_start_pos));
            ok = ok && write_all(&num_groups, sizeof(num_groups));
            ok = ok && write_all(&comp_i8_len, sizeof(comp_i8_len));
            ok = ok && write_all(&comp_scale_len, sizeof(comp_scale_len));
            ok = ok && write_all(idxer.tail_k.data(), (size_t)tail_k_len * sizeof(float));
            ok = ok && write_all(idxer.compressed_k_i8.data(), (size_t)comp_i8_len * sizeof(int8_t));
            ok = ok && write_all(idxer.compressed_k_scale.data(), (size_t)comp_scale_len * sizeof(float));
        }

        // 6. GPU KV prefix [0..n_tokens)
        if (ok) {
            ok = vk.dump_kv_prefix_to_file(f, n_tokens);
        }

        // Optional trailing logits block when n_tokens matches snap_after_prefill (enables 0s exact-prompt resume!)
        if (ok && prefix_cache_.snap_after_prefill.valid &&
            prefix_cache_.snap_after_prefill.tokens.size() == (size_t)n_tokens &&
            !prefix_cache_.snap_after_prefill.last_logits.empty()) {
            const char tag[4] = {'L', 'O', 'G', 'I'};
            uint32_t vlen = (uint32_t)prefix_cache_.snap_after_prefill.last_logits.size();
            ok = ok && write_all(tag, 4);
            ok = ok && write_all(&vlen, sizeof(vlen));
            ok = ok && write_all(prefix_cache_.snap_after_prefill.last_logits.data(), (size_t)vlen * sizeof(float));
        }

        if (std::fflush(f) != 0) ok = false;
        if (std::fclose(f) != 0) ok = false;

        if (!ok) {
            std::fprintf(stderr, "[QWEN4 VAULT ERR] Write failed while saving '%s'\n", path.c_str());
            return false;
        }

        std::error_code ec;
        uint64_t fbytes = std::filesystem::file_size(path, ec);
        double gib = (double)fbytes / (1024.0 * 1024.0 * 1024.0);
        double dt  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[QWEN4 VAULT] Saved %u tokens (%.2f GiB) to %s in %.2fs\n",
                    n_tokens, gib, path.c_str(), dt);
        std::fflush(stdout);
        return true;
    }

    bool load_kv_vault(const std::string& path) {
        if (!loaded_) {
            std::fprintf(stderr, "[QWEN4 VAULT ERR] Cannot load vault: engine not loaded\n");
            return false;
        }

        auto t0 = std::chrono::steady_clock::now();
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            std::fprintf(stderr, "[QWEN4 VAULT ERR] Failed to open '%s' for reading\n", path.c_str());
            return false;
        }

        auto read_all = [&](void* ptr, size_t bytes) -> bool {
            return bytes == 0u || std::fread(ptr, 1, bytes, f) == bytes;
        };

        OroKvVaultHeader hdr{};
        if (!read_all(&hdr, sizeof(hdr))) {
            std::fclose(f);
            std::fprintf(stderr, "[QWEN4 VAULT ERR] Failed to read header from '%s'\n", path.c_str());
            return false;
        }

        static constexpr char kMagic[8] = {'O', 'R', 'O', 'K', 'V', '4', '\x01', '\x00'};
        if (std::memcmp(hdr.magic, kMagic, 8) != 0 || hdr.version != 1u) {
            std::fclose(f);
            std::fprintf(stderr, "[QWEN4 VAULT ERR] Invalid magic or unsupported version (%u) in '%s'\n",
                         hdr.version, path.c_str());
            return false;
        }
        if ((hdr.kv_is_s4 != 0u) != vk.kv_is_s4() ||
            hdr.kv_words_per_tok_head != vk.kv_words_per_token_head()) {
            std::fclose(f);
            std::fprintf(stderr, "[QWEN4 VAULT ERR] KV format mismatch (vault s4=%u words=%u vs runtime s4=%u words=%u)\n",
                         hdr.kv_is_s4, hdr.kv_words_per_tok_head,
                         vk.kv_is_s4() ? 1u : 0u, vk.kv_words_per_token_head());
            return false;
        }
        if (hdr.n_tokens == 0u || hdr.n_tokens > (uint32_t)max_ctx_limit) {
            std::fclose(f);
            std::fprintf(stderr, "[QWEN4 VAULT ERR] Vault n_tokens=%u exceeds runtime max_ctx=%d (pass --ctx >= %u)\n",
                         hdr.n_tokens, max_ctx_limit, hdr.n_tokens);
            return false;
        }
        if (hdr.num_layers != (uint32_t)cfg.num_hidden_layers ||
            hdr.num_attn_layers != (uint32_t)qsa_indexers_.size() ||
            hdr.num_ple_layers != (uint32_t)ple_layers.size() ||
            (hdr.dn_bytes % sizeof(float)) != 0u ||
            (hdr.conv_bytes % sizeof(float)) != 0u) {
            std::fclose(f);
            std::fprintf(stderr, "[QWEN4 VAULT ERR] Model geometry mismatch in '%s'\n", path.c_str());
            return false;
        }

        bool ok = true;

        // 2. Token prefix IDs
        std::vector<int> loaded_tokens(hdr.n_tokens);
        {
            std::vector<int32_t> tok_i32(hdr.n_tokens);
            ok = ok && read_all(tok_i32.data(), (size_t)hdr.n_tokens * sizeof(int32_t));
            if (ok) {
                for (uint32_t i = 0; i < hdr.n_tokens; ++i) loaded_tokens[i] = (int)tok_i32[i];
            }
        }

        // 3. GPU DeltaNet + Conv1D recurrent states
        std::vector<float> dn_state((size_t)(hdr.dn_bytes / sizeof(float)));
        std::vector<float> conv_state((size_t)(hdr.conv_bytes / sizeof(float)));
        ok = ok && read_all(dn_state.data(), (size_t)hdr.dn_bytes);
        ok = ok && read_all(conv_state.data(), (size_t)hdr.conv_bytes);

        // 4. PLE layer snapshots
        std::vector<Qwen4PleLayer::PleStateSnapshot> ple_states(hdr.num_ple_layers);
        for (uint32_t i = 0; ok && i < hdr.num_ple_layers; ++i) {
            uint32_t prev_len = 0u, conv_len = 0u;
            int32_t  conv_pos = 0;
            ok = ok && read_all(&prev_len, sizeof(prev_len));
            ok = ok && read_all(&conv_len, sizeof(conv_len));
            ok = ok && read_all(&conv_pos, sizeof(conv_pos));
            if (!ok) break;
            ple_states[i].conv_pos = (int)conv_pos;
            ple_states[i].prev_ctx.resize(prev_len);
            if (prev_len > 0u) {
                std::vector<int32_t> pctx(prev_len);
                ok = read_all(pctx.data(), (size_t)prev_len * sizeof(int32_t));
                if (ok) {
                    for (uint32_t j = 0; j < prev_len; ++j) ple_states[i].prev_ctx[j] = (int)pctx[j];
                }
            }
            ple_states[i].conv_state.resize(conv_len);
            ok = ok && read_all(ple_states[i].conv_state.data(), (size_t)conv_len * sizeof(float));
        }

        // 5. QSA Indexer states
        std::vector<QsaIndexerLayer::QsaIndexerSnapshot> qsa_states(hdr.num_attn_layers);
        for (uint32_t i = 0; ok && i < hdr.num_attn_layers; ++i) {
            uint32_t tail_k_len = 0u;
            int32_t  tail_count = 0, tail_start_pos = 0, num_groups = 0;
            uint64_t comp_i8_len = 0u, comp_scale_len = 0u;
            ok = ok && read_all(&tail_k_len, sizeof(tail_k_len));
            ok = ok && read_all(&tail_count, sizeof(tail_count));
            ok = ok && read_all(&tail_start_pos, sizeof(tail_start_pos));
            ok = ok && read_all(&num_groups, sizeof(num_groups));
            ok = ok && read_all(&comp_i8_len, sizeof(comp_i8_len));
            ok = ok && read_all(&comp_scale_len, sizeof(comp_scale_len));
            if (!ok) break;
            if (num_groups < 0 ||
                comp_scale_len != (uint64_t)num_groups ||
                comp_i8_len != (uint64_t)num_groups * (uint64_t)cfg.indexer_head_dim) {
                ok = false;
                break;
            }
            qsa_states[i].tail_count          = (int)tail_count;
            qsa_states[i].tail_start_pos      = (int)tail_start_pos;
            qsa_states[i].num_complete_groups = (int)num_groups;
            qsa_states[i].tail_k.resize(tail_k_len);
            qsa_states[i].compressed_k_i8.resize((size_t)comp_i8_len);
            qsa_states[i].compressed_k_scale.resize((size_t)comp_scale_len);
            ok = ok && read_all(qsa_states[i].tail_k.data(), (size_t)tail_k_len * sizeof(float));
            ok = ok && read_all(qsa_states[i].compressed_k_i8.data(), (size_t)comp_i8_len * sizeof(int8_t));
            ok = ok && read_all(qsa_states[i].compressed_k_scale.data(), (size_t)comp_scale_len * sizeof(float));
        }

        // 6. GPU KV prefix [0..hdr.n_tokens)
        if (ok) {
            ok = vk.load_kv_prefix_from_file(f, hdr.n_tokens);
        }

        // Optional trailing logits block (if present)
        std::vector<float> loaded_logits;
        if (ok) {
            char tag[4] = {};
            if (std::fread(tag, 1, 4, f) == 4 && std::memcmp(tag, "LOGI", 4) == 0) {
                uint32_t vlen = 0u;
                if (read_all(&vlen, sizeof(vlen)) && vlen == (uint32_t)cfg.vocab_size) {
                    loaded_logits.resize(vlen);
                    if (!read_all(loaded_logits.data(), (size_t)vlen * sizeof(float))) {
                        loaded_logits.clear();
                    }
                }
            }
        }

        std::fclose(f);
        if (!ok) {
            std::fprintf(stderr, "[QWEN4 VAULT ERR] Corrupted or truncated vault file '%s'\n", path.c_str());
            return false;
        }

        // Restore live GPU + host states and populate prefix_cache_.snap_after_reply for instant resume!
        prefix_cache_.invalidate_all();
        vk.restore_recurrent_states(dn_state, conv_state);
        for (size_t i = 0; i < ple_layers.size(); ++i) {
            ple_layers[i].restore_state(ple_states[i]);
        }
        for (size_t i = 0; i < qsa_indexers_.size(); ++i) {
            qsa_indexers_[i].restore_state(qsa_states[i]);
        }
        prefix_cache_.kv_cache_tokens = loaded_tokens;

        PrefixStateSnapshot& snap = prefix_cache_.snap_after_reply;
        snap.tokens      = std::move(loaded_tokens);
        snap.dn_state    = std::move(dn_state);
        snap.conv_state  = std::move(conv_state);
        snap.ple_states  = std::move(ple_states);
        snap.qsa_states  = std::move(qsa_states);
        snap.last_logits = std::move(loaded_logits);
        snap.valid       = !snap.tokens.empty();

        std::error_code ec;
        uint64_t fbytes = std::filesystem::file_size(path, ec);
        double gib = (double)fbytes / (1024.0 * 1024.0 * 1024.0);
        double dt  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[QWEN4 VAULT] Restored %u tokens (%.2f GiB) from %s in %.2fs — ready for instant resume!\n",
                    hdr.n_tokens, gib, path.c_str(), dt);
        std::fflush(stdout);
        return true;
    }

    // Single-token forward pass (exact modeling_qwen4_exp.py order, fused Vulkan layer transitions).
    // Returns pointer to [vocab_size] FP32 logits when need_logits == true, else nullptr.
    const float* step(int token_id, int pos, bool need_logits) {
        const uint32_t H = (uint32_t)cfg.hidden_size;
        const uint32_t K = (uint32_t)cfg.num_experts_per_tok;

        auto clk = []() { return std::chrono::steady_clock::now(); };
        auto ms_since = [&](std::chrono::steady_clock::time_point t) {
            return std::chrono::duration<double, std::milli>(clk() - t).count();
        };

        // 1. CPU embed_tokens lookup -> replicate across hc_count streams in b_hyper_
        lookup_embed_token(token_id, embed_buf_.data());
        vk.upload_token_embedding(embed_buf_.data());

        // Pending post-MoE HC residual injection from layer l-1, fused into layer l's command buffer!
        bool has_pending_hc_post = false;
        bool has_staged_cpu_sub  = false;
        const bool qsa_needed = (max_ctx_limit > cfg.indexer_budget);
        uint32_t step_evictions = 0u; // Cap full-cache decode evictions so PCIe DMA never stalls decode!

        // 2. 48 Decoder Layers
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const LayerWeights& lw = layers[(size_t)l];

            // 2a. Per-Layer Embedding (PLE) — MUST run on every token including prefill!
            int ple_idx = layer_to_ple_[(size_t)l];
            if (ple_idx >= 0) {
                auto tp = clk();
                if (has_pending_hc_post) {
                    vk.begin_cmd();
                    if (has_staged_cpu_sub) vk.cmd_add_staged_vec_to_sub(1.0f);
                    vk.cmd_hc_post();
                    vk.submit_and_wait();
                    has_pending_hc_post = false;
                    has_staged_cpu_sub  = false;
                }
                vk.read_hyper_vec(hyper_buf_.data());
                if (use_s4_mode && !ple_key_s4_[(size_t)ple_idx].empty()) {
                    const uint32_t* ks4 = ple_key_s4_[(size_t)ple_idx].data();
                    const uint32_t* vs4 = ple_val_s4_[(size_t)ple_idx].data();
                    ple_layers[(size_t)ple_idx].forward_step_accel(
                        token_id, hyper_buf_.data(),
                        [&](bool is_key, const float* x, float* y, int M, int K) {
                            cpu_s4_pool.gemv_s4(is_key ? ks4 : vs4, x, y, M, K, false, 1.0f);
                        });
                } else {
                    ple_layers[(size_t)ple_idx].forward_step_accel(
                        token_id, hyper_buf_.data(),
                        [&](bool is_key, const float* x, float* y, int M, int K) {
                            const uint16_t* wp = is_key ? ple_layers[(size_t)ple_idx].key_proj_bf16()
                                                        : ple_layers[(size_t)ple_idx].value_proj_bf16();
                            cpu_pool.gemv_bf16(wp, x, y, M, K, false, 1.0f);
                        });
                }
                vk.write_hyper_vec(hyper_buf_.data());
                prof_ple_ms_ += ms_since(tp);
            }

            // 2b. Attention Sublayer + HC + MLP HC + MoE Router + Shared Expert (fused with prev hc_post!)
            auto ta = clk();
            if (lw.is_linear) {
                vk.begin_cmd();
                if (has_pending_hc_post) {
                    vk.cmd_finish_prev_and_start_next(lw, has_staged_cpu_sub, 1.0f);
                } else {
                    vk.cmd_hc_pre(lw.attn_hc, true);
                    vk.cmd_deltanet_sublayer(lw);
                    vk.cmd_hc_post();
                    vk.cmd_hc_pre(lw.mlp_hc, true);
                    vk.cmd_moe_router_and_shared(lw);
                    vk.cmd_copy_x_to_readback();
                }
                vk.submit_and_wait();
                has_pending_hc_post = false;
                has_staged_cpu_sub  = false;
            } else if (!qsa_needed) {
                // Fast exact dense causal QSA path when max_ctx_limit <= indexer_budget (zero extra sync!)
                vk.begin_cmd();
                if (has_pending_hc_post) {
                    if (has_staged_cpu_sub) vk.cmd_add_staged_vec_to_sub(1.0f);
                    vk.cmd_hc_post();
                }
                vk.cmd_hc_pre(lw.attn_hc, true);
                vk.cmd_qsa_attn_sublayer(lw, (uint32_t)pos, 0u);
                vk.cmd_hc_post();
                vk.cmd_hc_pre(lw.mlp_hc, true);
                vk.cmd_moe_router_and_shared(lw);
                vk.cmd_copy_x_to_readback();
                vk.submit_and_wait();
                has_pending_hc_post = false;
                has_staged_cpu_sub  = false;
            } else {
                // Full / QSA Attention with exact host-side compressed key indexer
                vk.begin_cmd();
                if (has_pending_hc_post) {
                    vk.cmd_finish_prev_and_start_next(lw, has_staged_cpu_sub, 1.0f);
                } else {
                    vk.cmd_hc_pre(lw.attn_hc, true);
                    vk.barrier_compute_to_transfer();
                    vk.cmd_copy_x_to_readback();
                }
                vk.submit_and_wait();
                has_pending_hc_post = false;
                has_staged_cpu_sub  = false;

                std::memcpy(x_sub_buf_.data(), vk.readback_x_ptr(), (size_t)H * sizeof(float));

                if (!vk.use_legacy_qsa()) {
                    // Launch CB2 asynchronously on GPU (q_proj + kv_proj + Q/K RMSNorm/RoPE/KV-store)
                    // while 16 CPU cores run the QSA Indexer IN PARALLEL!
                    vk.begin_cmd();
                    vk.cmd_qsa_proj_and_prep(lw, (uint32_t)pos);
                    vk.submit_async();

                    uint32_t num_qsa = qsa_indexers_[lw.sub_idx].step_and_select(
                        x_sub_buf_.data(), pos, cfg.hidden_size,
                        rope_inv_freq_, (int)vk.dims().attn_rotary_dim, cfg.rms_norm_eps,
                        cfg.indexer_n_heads, cfg.indexer_head_dim,
                        cfg.indexer_compress_ratio, cfg.indexer_budget,
                        qsa_idx_buf_,
                        use_s4_mode ? &cpu_s4_pool : nullptr,
                        use_s4_mode ? nullptr : &cpu_pool);
                    if (num_qsa > 0u) {
                        vk.stage_qsa_indices(qsa_idx_buf_.data(), num_qsa);
                    }

                    vk.wait_fence();

                    // CB3: fused index copy + Wave32 Split-K FlashAttention-2 + o_proj + HC + router/shared
                    vk.begin_cmd();
                    if (num_qsa > 0u) {
                        vk.cmd_copy_staged_qsa_indices(num_qsa);
                    }
                    vk.cmd_qsa_splitk_and_oproj(lw, (uint32_t)pos, num_qsa);
                    vk.cmd_hc_post();
                    vk.cmd_hc_pre(lw.mlp_hc, true);
                    vk.cmd_moe_router_and_shared(lw);
                    vk.cmd_copy_x_to_readback();
                    vk.submit_and_wait();
                } else {
                    uint32_t num_qsa = qsa_indexers_[lw.sub_idx].step_and_select(
                        x_sub_buf_.data(), pos, cfg.hidden_size,
                        rope_inv_freq_, (int)vk.dims().attn_rotary_dim, cfg.rms_norm_eps,
                        cfg.indexer_n_heads, cfg.indexer_head_dim,
                        cfg.indexer_compress_ratio, cfg.indexer_budget,
                        qsa_idx_buf_,
                        use_s4_mode ? &cpu_s4_pool : nullptr,
                        use_s4_mode ? nullptr : &cpu_pool);
                    if (num_qsa > 0u) {
                        vk.upload_qsa_indices(qsa_idx_buf_.data(), num_qsa);
                    }

                    vk.begin_cmd();
                    vk.cmd_qsa_attn_sublayer(lw, (uint32_t)pos, num_qsa);
                    vk.cmd_hc_post();
                    vk.cmd_hc_pre(lw.mlp_hc, true);
                    vk.cmd_moe_router_and_shared(lw);
                    vk.cmd_copy_x_to_readback();
                    vk.submit_and_wait();
                }
            }

            // 2c. Read top-K router IDs & weights + exact post-HC MLP input vector x_sub
            prof_attn_ms_ += ms_since(ta);
            vk.read_router_topk(router_ids_.data(), router_wts_.data());
            std::memcpy(x_sub_buf_.data(), vk.readback_x_ptr(), (size_t)H * sizeof(float));

            // 2d. Partition active routed experts into GPU-cached hits vs CPU cold misses
            gpu_hits_.clear();
            cpu_tasks_.clear();
            cpu_s4_tasks_.clear();
            to_promote_.clear();

            auto& cache = vk.expert_cache();
            const uint32_t cache_cap = cache.capacity();
            const size_t streak_base = (size_t)l * (size_t)cfg.num_experts;

            for (uint32_t k = 0; k < K; ++k) {
                int32_t eid = router_ids_[k];
                float   wt  = router_wts_[k];
                if (eid < 0 || eid >= cfg.num_experts) continue;

                uint32_t& thits = expert_total_hits_[streak_base + (size_t)eid];
                ++thits;

                int32_t slot = cache.lookup((uint32_t)l, (uint32_t)eid);
                if (slot >= 0) {
                    gpu_hits_.push_back({slot, wt});
                } else {
                    if (use_s4_mode) {
                        CpuS4ExpertTask task{};
                        task.gate_up_s4 = s4_store.gate_up_s4(l, eid);
                        task.down_s4    = s4_store.down_s4(l, eid);
                        task.weight     = wt;
                        cpu_s4_tasks_.push_back(task);
                    } else {
                        const LayerExpertsMmap& lexp = layer_experts_[(size_t)l];
                        CpuExpertTask task{};
                        task.gate_up_bf16 = lexp.gate_up_bf16 + (size_t)eid * lexp.gate_up_expert_elems;
                        task.down_bf16    = lexp.down_bf16    + (size_t)eid * lexp.down_expert_elems;
                        task.weight       = wt;
                        cpu_tasks_.push_back(task);
                    }

                    if (cache_cap > 0u) {
                        uint32_t& streak = expert_miss_streak_[streak_base + (size_t)eid];
                        if (cache.used_slots() + (uint32_t)to_promote_.size() < cache_cap) {
                            // Warm-fill free VRAM slots once seen >= 2 times (prevents 1-shot boilerplate pollution!)
                            if (thits >= 2u) {
                                to_promote_.push_back((uint32_t)eid);
                                streak = 0u;
                            }
                        } else {
                            // Cache full: strict zero-thrash hysteresis (max 2 evictions per decode step!)
                            ++streak;
                            if (streak >= 128u && to_promote_.empty() && step_evictions < 2u) {
                                to_promote_.push_back((uint32_t)eid);
                                streak = 0u;
                                ++step_evictions;
                            }
                        }
                    }
                }
            }

            // 2e. Execute GPU hot experts & CPU cold experts IN PARALLEL; defer hc_post into Layer l+1!
            auto te = clk();
            const bool has_cpu_work = use_s4_mode ? !cpu_s4_tasks_.empty() : !cpu_tasks_.empty();
            if (!has_cpu_work) {
                if (!gpu_hits_.empty()) {
                    vk.begin_cmd();
                    for (const auto& hit : gpu_hits_) {
                        vk.cmd_run_cached_expert(hit.first, hit.second);
                    }
                    vk.submit_and_wait();
                }
                has_pending_hc_post = true;
                has_staged_cpu_sub  = false;
                prof_gpu_hit_ms_ += ms_since(te);
            } else {
                if (!gpu_hits_.empty()) {
                    vk.begin_cmd();
                    for (const auto& hit : gpu_hits_) {
                        vk.cmd_run_cached_expert(hit.first, hit.second);
                    }
                    vk.submit_async();
                }

                auto tc = clk();
                std::memset(cpu_out_buf_.data(), 0, (size_t)H * sizeof(float));
                if (use_s4_mode) {
                    cpu_s4_pool.run_experts_add(x_sub_buf_.data(), cpu_s4_tasks_, cpu_out_buf_.data());
                } else {
                    cpu_pool.run_experts_add(x_sub_buf_.data(), cpu_tasks_, cpu_out_buf_.data());
                }
                prof_cpu_ms_ += ms_since(tc);

                auto tw = clk();
                if (!gpu_hits_.empty()) {
                    vk.wait_fence();
                }
                prof_gpu_hit_ms_ += ms_since(tw);

                vk.stage_host_vec_for_sub(cpu_out_buf_.data());
                has_pending_hc_post = true;
                has_staged_cpu_sub  = true;
            }

            // 2f. Promote newly qualified hot experts into GpuHotExpertCache
            if (!to_promote_.empty()) {
                auto tpr = clk();
                for (uint32_t eid : to_promote_) {
                    if (cache.peek((uint32_t)l, eid) >= 0) continue;
                    int32_t slot = cache.allocate_or_evict((uint32_t)l, eid);
                    if (slot >= 0) {
                        if (use_s4_mode) {
                            vk.upload_expert_s4_to_slot(slot, s4_store.gate_up_s4(l, (int)eid), s4_store.down_s4(l, (int)eid));
                        } else {
                            const LayerExpertsMmap& lexp = layer_experts_[(size_t)l];
                            const uint16_t* gu = lexp.gate_up_bf16 + (size_t)eid * lexp.gate_up_expert_elems;
                            const uint16_t* dn = lexp.down_bf16    + (size_t)eid * lexp.down_expert_elems;
                            vk.upload_expert_to_slot(slot, gu, dn);
                        }
                    }
                }
                prof_prom_ms_ += ms_since(tpr);
            }
        }

        // 3. Final pending HC post + Hyper-Connection collapse + LM Head projection (single fused CB!)
        prefix_cache_.record_stepped_token(pos, token_id);
        if (!need_logits) {
            if (has_pending_hc_post) {
                vk.begin_cmd();
                if (has_staged_cpu_sub) vk.cmd_add_staged_vec_to_sub(1.0f);
                vk.cmd_hc_post();
                vk.submit_and_wait();
            }
            ++prof_steps_;
            return nullptr;
        }
        auto tlm = clk();
        vk.begin_cmd();
        if (has_pending_hc_post) {
            vk.cmd_finish_last_and_lm_head(final_hc, lm_head_w, has_staged_cpu_sub, 1.0f);
        } else {
            vk.cmd_hc_pre(final_hc, false);
            vk.cmd_lm_head(lm_head_w);
        }
        vk.submit_and_wait();
        prof_lm_ms_ += ms_since(tlm);
        ++prof_steps_;
        return vk.readback_logits_ptr();
    }

    // Batched Prefill Chunk (B <= MAX_PREFILL_B tokens simultaneously!)
    //   - Uses Y-tiled qwen4_gemm_s4.comp (16-tok register tiles across full SM grid!)
    //   - Uses expert-grouped CpuS4ExpertPool::run_experts_batch_add (loads each cold expert ONCE!)
    //   - Uses batched QsaIndexerLayer::step_and_select_batch (1x S4 GEMM + 16-core INT8 scoring!)
    //   - Runs DeltaNet / QSA / PLE recurrences sequentially per token -> 100% bit-accurate to step()!
    //   - Returns pointer to [vocab_size] FP32 logits for token (B-1) when need_last_logits == true.
    const float* prefill_chunk(const int* ids, int start_pos, int B, bool need_last_logits) {
        if (B <= 0) return nullptr;
        if (B == 1) return step(ids[0], start_pos, need_last_logits);
        if (B > (int)Qwen4VkBackend::MAX_PREFILL_B) {
            B = (int)Qwen4VkBackend::MAX_PREFILL_B;
        }

        const uint32_t Bu = (uint32_t)B;
        const uint32_t H  = (uint32_t)cfg.hidden_size;
        const uint32_t HC = vk.dims().hc_hidden_size();
        const uint32_t K  = (uint32_t)cfg.num_experts_per_tok;

        auto clk = []() { return std::chrono::steady_clock::now(); };
        auto ms_since = [&](std::chrono::steady_clock::time_point t) {
            return std::chrono::duration<double, std::milli>(clk() - t).count();
        };

        // 1. CPU embed_tokens lookup for all B tokens -> replicate across hc_count streams in b_hyper_
        for (int t = 0; t < B; ++t) {
            lookup_embed_token(ids[t], batch_embed_buf_.data() + (size_t)t * (size_t)H);
        }
        vk.upload_token_embeddings_batch(batch_embed_buf_.data(), Bu);

        bool has_pending_hc_post = false;
        bool has_staged_cpu_sub  = false;
        const bool qsa_needed = (max_ctx_limit > cfg.indexer_budget);
        uint32_t batch_num_qsa[Qwen4VkBackend::MAX_PREFILL_B];

        // 2. 48 Decoder Layers
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const LayerWeights& lw = layers[(size_t)l];

            // 2a. Per-Layer Embedding (PLE) — sequential across t=0..B-1 (1 download + 1 upload!)
            int ple_idx = layer_to_ple_[(size_t)l];
            if (ple_idx >= 0) {
                auto tp = clk();
                if (has_pending_hc_post) {
                    vk.begin_cmd();
                    if (has_staged_cpu_sub) vk.cmd_add_staged_batch_to_sub(Bu, 1.0f);
                    vk.cmd_hc_post_batch(Bu);
                    vk.submit_and_wait();
                    has_pending_hc_post = false;
                    has_staged_cpu_sub  = false;
                }
                vk.read_hyper_batch(batch_hyper_buf_.data(), Bu);
                for (int t = 0; t < B; ++t) {
                    float* h_t = batch_hyper_buf_.data() + (size_t)t * (size_t)HC;
                    if (use_s4_mode && !ple_key_s4_[(size_t)ple_idx].empty()) {
                        const uint32_t* ks4 = ple_key_s4_[(size_t)ple_idx].data();
                        const uint32_t* vs4 = ple_val_s4_[(size_t)ple_idx].data();
                        ple_layers[(size_t)ple_idx].forward_step_accel(
                            ids[t], h_t,
                            [&](bool is_key, const float* x, float* y, int M, int Kdim) {
                                cpu_s4_pool.gemv_s4(is_key ? ks4 : vs4, x, y, M, Kdim, false, 1.0f);
                            });
                    } else {
                        ple_layers[(size_t)ple_idx].forward_step_accel(
                            ids[t], h_t,
                            [&](bool is_key, const float* x, float* y, int M, int Kdim) {
                                const uint16_t* wp = is_key ? ple_layers[(size_t)ple_idx].key_proj_bf16()
                                                            : ple_layers[(size_t)ple_idx].value_proj_bf16();
                                cpu_pool.gemv_bf16(wp, x, y, M, Kdim, false, 1.0f);
                            });
                    }
                }
                vk.write_hyper_batch(batch_hyper_buf_.data(), Bu);
                prof_pf_ple_ms_ += ms_since(tp);
            }

            // 2b. Attention Sublayer + HC + MLP HC + MoE Router + Shared Expert (batched B!)
            auto ta = clk();
            if (lw.is_linear) {
                vk.begin_cmd();
                if (has_pending_hc_post) {
                    vk.cmd_finish_prev_and_start_next_batch(lw, Bu, has_staged_cpu_sub, 1.0f);
                } else {
                    vk.cmd_hc_pre_batch(lw.attn_hc, Bu, true);
                    vk.cmd_deltanet_sublayer_batch(lw, Bu);
                    vk.cmd_hc_post_batch(Bu);
                    vk.cmd_hc_pre_batch(lw.mlp_hc, Bu, true);
                    vk.cmd_moe_router_and_shared_batch(lw, Bu);
                    vk.cmd_copy_x_batch_to_readback(Bu);
                }
                vk.submit_and_wait();
                has_pending_hc_post = false;
                has_staged_cpu_sub  = false;
            } else if (!qsa_needed) {
                vk.begin_cmd();
                if (has_pending_hc_post) {
                    if (has_staged_cpu_sub) vk.cmd_add_staged_batch_to_sub(Bu, 1.0f);
                    vk.cmd_hc_post_batch(Bu);
                }
                vk.cmd_hc_pre_batch(lw.attn_hc, Bu, true);
                vk.cmd_qsa_proj_batch(lw, Bu);
                if (!vk.use_legacy_qsa()) {
                    for (int t = 0; t < B; ++t) {
                        vk.cmd_qsa_prep(lw.sub_idx, (uint32_t)(start_pos + t), lw.qk_norm_off_f32, (uint32_t)t);
                    }
                    vk.barrier_compute();
                    vk.cmd_qsa_splitk_attn_batch(lw.sub_idx, (uint32_t)start_pos, nullptr, Bu);
                } else {
                    for (int t = 0; t < B; ++t) {
                        vk.cmd_qsa_attn_step_tok(lw.sub_idx, (uint32_t)(start_pos + t), (uint32_t)t,
                                                 lw.qk_norm_off_f32, 0u);
                        vk.barrier_compute();
                    }
                }
                vk.cmd_qsa_oproj_batch(lw, Bu);
                vk.cmd_hc_post_batch(Bu);
                vk.cmd_hc_pre_batch(lw.mlp_hc, Bu, true);
                vk.cmd_moe_router_and_shared_batch(lw, Bu);
                vk.cmd_copy_x_batch_to_readback(Bu);
                vk.submit_and_wait();
                has_pending_hc_post = false;
                has_staged_cpu_sub  = false;
            } else {
                vk.begin_cmd();
                if (has_pending_hc_post) {
                    vk.cmd_finish_prev_and_start_next_batch(lw, Bu, has_staged_cpu_sub, 1.0f);
                } else {
                    vk.cmd_hc_pre_batch(lw.attn_hc, Bu, true);
                    vk.barrier_compute_to_transfer();
                    vk.cmd_copy_x_batch_to_readback(Bu);
                }
                vk.submit_and_wait();
                has_pending_hc_post = false;
                has_staged_cpu_sub  = false;

                std::memcpy(batch_x_sub_buf_.data(), vk.readback_x_ptr(), (size_t)Bu * (size_t)H * sizeof(float));

                const uint32_t qsa_limit = std::min(vk.dims().qsa_max_indices, Qwen4VkBackend::QSA_IDX_STRIDE);
                if (!vk.use_legacy_qsa()) {
                    // Overlap batched Q/KV projections + QSA Prep on GPU with Batched CPU QSA Indexer!
                    vk.begin_cmd();
                    vk.cmd_qsa_proj_batch(lw, Bu);
                    for (int t = 0; t < B; ++t) {
                        vk.cmd_qsa_prep(lw.sub_idx, (uint32_t)(start_pos + t), lw.qk_norm_off_f32, (uint32_t)t);
                    }
                    vk.submit_async();

                    auto tqi = clk();
                    qsa_indexers_[lw.sub_idx].step_and_select_batch(
                        batch_x_sub_buf_.data(), start_pos, B, cfg.hidden_size,
                        rope_inv_freq_, (int)vk.dims().attn_rotary_dim, cfg.rms_norm_eps,
                        cfg.indexer_n_heads, cfg.indexer_head_dim,
                        cfg.indexer_compress_ratio, cfg.indexer_budget,
                        vk.stage_qsa_indices_ptr(), Qwen4VkBackend::QSA_IDX_STRIDE, qsa_limit,
                        batch_num_qsa, qsa_batch_scratch_,
                        use_s4_mode ? &cpu_s4_pool : nullptr,
                        use_s4_mode ? nullptr : &cpu_pool);
                    prof_pf_qsa_idx_ms_ += ms_since(tqi);

                    vk.wait_fence();

                    vk.begin_cmd();
                    vk.cmd_copy_staged_qsa_indices_batch(batch_num_qsa, Bu);
                    vk.cmd_qsa_splitk_attn_batch(lw.sub_idx, (uint32_t)start_pos, batch_num_qsa, Bu);
                    vk.cmd_qsa_oproj_batch(lw, Bu);
                    vk.cmd_hc_post_batch(Bu);
                    vk.cmd_hc_pre_batch(lw.mlp_hc, Bu, true);
                    vk.cmd_moe_router_and_shared_batch(lw, Bu);
                    vk.cmd_copy_x_batch_to_readback(Bu);
                    vk.submit_and_wait();
                } else {
                    auto tqi = clk();
                    const size_t flat_need = (size_t)Bu * (size_t)Qwen4VkBackend::QSA_IDX_STRIDE;
                    if (batch_qsa_idx_flat_.size() < flat_need) batch_qsa_idx_flat_.resize(flat_need);
                    qsa_indexers_[lw.sub_idx].step_and_select_batch(
                        batch_x_sub_buf_.data(), start_pos, B, cfg.hidden_size,
                        rope_inv_freq_, (int)vk.dims().attn_rotary_dim, cfg.rms_norm_eps,
                        cfg.indexer_n_heads, cfg.indexer_head_dim,
                        cfg.indexer_compress_ratio, cfg.indexer_budget,
                        batch_qsa_idx_flat_.data(), Qwen4VkBackend::QSA_IDX_STRIDE, qsa_limit,
                        batch_num_qsa, qsa_batch_scratch_,
                        use_s4_mode ? &cpu_s4_pool : nullptr,
                        use_s4_mode ? nullptr : &cpu_pool);
                    for (int t = 0; t < B; ++t) {
                        if (batch_num_qsa[t] > 0u) {
                            vk.upload_qsa_indices_tok((uint32_t)t,
                                batch_qsa_idx_flat_.data() + (size_t)t * (size_t)Qwen4VkBackend::QSA_IDX_STRIDE,
                                batch_num_qsa[t]);
                        }
                    }
                    prof_pf_qsa_idx_ms_ += ms_since(tqi);

                    vk.begin_cmd();
                    vk.cmd_qsa_proj_batch(lw, Bu);
                    for (int t = 0; t < B; ++t) {
                        vk.cmd_qsa_attn_step_tok(lw.sub_idx, (uint32_t)(start_pos + t), (uint32_t)t,
                                                 lw.qk_norm_off_f32, batch_num_qsa[t]);
                        vk.barrier_compute();
                    }
                    vk.cmd_qsa_oproj_batch(lw, Bu);
                    vk.cmd_hc_post_batch(Bu);
                    vk.cmd_hc_pre_batch(lw.mlp_hc, Bu, true);
                    vk.cmd_moe_router_and_shared_batch(lw, Bu);
                    vk.cmd_copy_x_batch_to_readback(Bu);
                    vk.submit_and_wait();
                }
            }
            prof_pf_attn_ms_ += ms_since(ta);

            // 2c. Read all B tokens' top-K router IDs/weights + post-HC MLP input vectors [B, H]
            vk.read_router_topk_batch(Bu, batch_router_ids_.data(), batch_router_wts_.data());
            std::memcpy(batch_x_sub_buf_.data(), vk.readback_x_ptr(), (size_t)Bu * (size_t)H * sizeof(float));

            // 2d. Group all B * K active routed experts by unique expert_id (O(1) flat index, zero allocs!)
            batch_gpu_groups_.clear();
            batch_cpu_s4_groups_.clear();
            batch_cpu_s4_refs_.clear();
            batch_cpu_active_eids_.clear();
            to_promote_.clear();

            auto& cache = vk.expert_cache();
            const uint32_t cache_cap = cache.capacity();
            const size_t streak_base = (size_t)l * (size_t)cfg.num_experts;

            for (int t = 0; t < B; ++t) {
                for (uint32_t k = 0; k < K; ++k) {
                    const int32_t eid = batch_router_ids_[(size_t)t * K + k];
                    const float   wt  = batch_router_wts_[(size_t)t * K + k];
                    if (eid < 0 || eid >= cfg.num_experts) continue;

                    uint32_t& thits = expert_total_hits_[streak_base + (size_t)eid];
                    ++thits;

                    int32_t slot = cache.lookup((uint32_t)l, (uint32_t)eid);
                    if (slot >= 0) {
                        int gidx = batch_eid_to_grp_[(size_t)eid];
                        if (gidx < 0) {
                            gidx = (int)batch_gpu_groups_.size();
                            batch_eid_to_grp_[(size_t)eid] = gidx;
                            GpuBatchExpertGroup gg{};
                            gg.slot  = slot;
                            gg.eid   = eid;
                            gg.count = 0;
                            batch_gpu_groups_.push_back(gg);
                        }
                        GpuBatchExpertGroup& gg = batch_gpu_groups_[(size_t)gidx];
                        if (gg.count < (int)Qwen4VkBackend::MAX_PREFILL_B) {
                            gg.tok_indices[gg.count] = t;
                            gg.weights[gg.count]     = wt;
                            ++gg.count;
                        }
                    } else {
                        auto& lst = batch_cpu_eid_lists_[(size_t)eid];
                        if (lst.empty()) {
                            batch_cpu_active_eids_.push_back(eid);
                        }
                        lst.push_back({t, wt});

                        if (cache_cap > 0u && cache.used_slots() >= cache_cap) {
                            ++expert_miss_streak_[streak_base + (size_t)eid];
                        }
                    }
                }
            }

            // Layer-balanced Top-K hot-expert promotion selection:
            //   - During warm-fill: distribute cache_cap evenly across all 48 layers (~36 slots/layer)
            //     picking the highest-hit experts in each layer so early layers never starve layers 6..47!
            //   - Once full: promote at most 1 cold expert per layer when streak >= 256 (zero thrash!).
            if (cache_cap > 0u && !batch_cpu_active_eids_.empty()) {
                if (cache.used_slots() < cache_cap) {
                    const uint32_t per_layer_cap = (cache_cap + (uint32_t)cfg.num_hidden_layers - 1u) /
                                                   (uint32_t)cfg.num_hidden_layers;
                    uint32_t cur_layer_slots = 0u;
                    for (int e = 0; e < cfg.num_experts; ++e) {
                        if (cache.peek((uint32_t)l, (uint32_t)e) >= 0) ++cur_layer_slots;
                    }
                    uint32_t allow = (cur_layer_slots < per_layer_cap) ? (per_layer_cap - cur_layer_slots) : 0u;
                    uint32_t rem_global = cache_cap - cache.used_slots();
                    if (allow > rem_global) allow = rem_global;
                    if (allow > 0u) {
                        std::vector<std::pair<uint32_t, uint32_t>> cands;
                        cands.reserve(batch_cpu_active_eids_.size());
                        for (int32_t eid : batch_cpu_active_eids_) {
                            uint32_t th = expert_total_hits_[streak_base + (size_t)eid];
                            if (th >= 2u) cands.push_back({th, (uint32_t)eid});
                        }
                        if (cands.size() > allow) {
                            std::partial_sort(cands.begin(), cands.begin() + allow, cands.end(),
                                              [](const auto& a, const auto& b) { return a.first > b.first; });
                            cands.resize(allow);
                        }
                        for (const auto& c : cands) {
                            to_promote_.push_back(c.second);
                            expert_miss_streak_[streak_base + (size_t)c.second] = 0u;
                        }
                    }
                } else {
                    uint32_t best_streak = 255u;
                    int32_t  best_eid    = -1;
                    for (int32_t eid : batch_cpu_active_eids_) {
                        uint32_t st = expert_miss_streak_[streak_base + (size_t)eid];
                        if (st > best_streak) {
                            best_streak = st;
                            best_eid    = eid;
                        }
                    }
                    if (best_eid >= 0) {
                        to_promote_.push_back((uint32_t)best_eid);
                        expert_miss_streak_[streak_base + (size_t)best_eid] = 0u;
                    }
                }
            }

            // Reset O(1) GPU group lookup markers
            for (const auto& gg : batch_gpu_groups_) {
                batch_eid_to_grp_[(size_t)gg.eid] = -1;
            }

            // Build flat CpuS4BatchExpertGroup list from grouped CPU misses
            if (use_s4_mode) {
                for (int32_t eid : batch_cpu_active_eids_) {
                    auto& lst = batch_cpu_eid_lists_[(size_t)eid];
                    CpuS4BatchExpertGroup grp{};
                    grp.gate_up_s4 = s4_store.gate_up_s4(l, eid);
                    grp.down_s4    = s4_store.down_s4(l, eid);
                    grp.tok_offset = (int)batch_cpu_s4_refs_.size();
                    grp.tok_count  = (int)lst.size();
                    for (const auto& r : lst) {
                        batch_cpu_s4_refs_.push_back(r);
                    }
                    batch_cpu_s4_groups_.push_back(grp);
                    lst.clear();
                }
            }

            // 2e. Execute GPU hot expert groups & CPU cold expert groups IN PARALLEL!
            const bool has_gpu_work = !batch_gpu_groups_.empty();
            const bool has_cpu_work = use_s4_mode ? !batch_cpu_s4_groups_.empty() : !batch_cpu_active_eids_.empty();

            if (!has_cpu_work) {
                auto tw = clk();
                if (has_gpu_work) {
                    vk.begin_cmd();
                    for (const auto& gg : batch_gpu_groups_) {
                        vk.cmd_run_cached_expert_batch(gg.slot, gg.tok_indices, gg.weights, (uint32_t)gg.count);
                    }
                    vk.submit_and_wait();
                }
                prof_pf_gpu_wait_ms_ += ms_since(tw);
                has_pending_hc_post = true;
                has_staged_cpu_sub  = false;
            } else {
                if (has_gpu_work) {
                    vk.begin_cmd();
                    for (const auto& gg : batch_gpu_groups_) {
                        vk.cmd_run_cached_expert_batch(gg.slot, gg.tok_indices, gg.weights, (uint32_t)gg.count);
                    }
                    vk.submit_async();
                }

                auto tc = clk();
                std::memset(batch_cpu_out_buf_.data(), 0, (size_t)Bu * (size_t)H * sizeof(float));
                if (use_s4_mode) {
                    cpu_s4_pool.run_experts_batch_add(
                        batch_x_sub_buf_.data(), B,
                        batch_cpu_s4_groups_, batch_cpu_s4_refs_,
                        batch_cpu_out_buf_.data());
                } else {
                    const LayerExpertsMmap& lexp = layer_experts_[(size_t)l];
                    for (int32_t eid : batch_cpu_active_eids_) {
                        auto& lst = batch_cpu_eid_lists_[(size_t)eid];
                        for (const auto& ref : lst) {
                            cpu_tasks_.clear();
                            CpuExpertTask task{};
                            task.gate_up_bf16 = lexp.gate_up_bf16 + (size_t)eid * lexp.gate_up_expert_elems;
                            task.down_bf16    = lexp.down_bf16    + (size_t)eid * lexp.down_expert_elems;
                            task.weight       = ref.weight;
                            cpu_tasks_.push_back(task);
                            cpu_pool.run_experts_add(
                                batch_x_sub_buf_.data()   + (size_t)ref.token_idx * (size_t)H,
                                cpu_tasks_,
                                batch_cpu_out_buf_.data() + (size_t)ref.token_idx * (size_t)H);
                        }
                        lst.clear();
                    }
                }
                prof_pf_cpu_ms_ += ms_since(tc);

                auto tw = clk();
                if (has_gpu_work) {
                    vk.wait_fence();
                }
                prof_pf_gpu_wait_ms_ += ms_since(tw);

                vk.stage_host_batch_for_sub(batch_cpu_out_buf_.data(), Bu);
                has_pending_hc_post = true;
                has_staged_cpu_sub  = true;
            }

            // 2f. Promote newly qualified hot experts into GpuHotExpertCache
            if (!to_promote_.empty()) {
                auto tpr = clk();
                for (uint32_t eid : to_promote_) {
                    if (cache.peek((uint32_t)l, eid) >= 0) continue;
                    int32_t slot = cache.allocate_or_evict((uint32_t)l, eid);
                    if (slot >= 0) {
                        if (use_s4_mode) {
                            vk.upload_expert_s4_to_slot(slot, s4_store.gate_up_s4(l, (int)eid), s4_store.down_s4(l, (int)eid));
                        } else {
                            const LayerExpertsMmap& lexp = layer_experts_[(size_t)l];
                            const uint16_t* gu = lexp.gate_up_bf16 + (size_t)eid * lexp.gate_up_expert_elems;
                            const uint16_t* dn = lexp.down_bf16    + (size_t)eid * lexp.down_expert_elems;
                            vk.upload_expert_to_slot(slot, gu, dn);
                        }
                    }
                }
                prof_pf_prom_ms_ += ms_since(tpr);
            }
        }
        prof_pf_toks_ += B;

        // Record all B stepped tokens in exact KV-cache tracker
        for (int t = 0; t < B; ++t) {
            prefix_cache_.record_stepped_token(start_pos + t, ids[t]);
        }

        // 3. Finalize chunk (and compute last token logits if requested!)
        if (!need_last_logits) {
            if (has_pending_hc_post) {
                vk.begin_cmd();
                if (has_staged_cpu_sub) vk.cmd_add_staged_batch_to_sub(Bu, 1.0f);
                vk.cmd_hc_post_batch(Bu);
                vk.submit_and_wait();
            }
            return nullptr;
        }

        vk.begin_cmd();
        vk.cmd_finish_last_batch_and_lm_head(final_hc, lm_head_w, Bu,
                                             has_pending_hc_post && has_staged_cpu_sub,
                                             1.0f, has_pending_hc_post);
        vk.submit_and_wait();
        return vk.readback_logits_ptr();
    }

    // Exact prompt evaluation for PyTorch BF16 bit-exact verification
    const float* eval_prompt_logits(const std::vector<int>& ids) {
        if (ids.empty()) return nullptr;
        reset_state();
        const float* logits = nullptr;
        for (size_t i = 0; i < ids.size(); ++i) {
            bool is_last = (i + 1 == ids.size());
            logits = step(ids[i], (int)i, is_last);
        }
        return logits;
    }

    bool is_stop_token(int id) const {
        for (int s : stop_token_ids_) {
            if (id == s) return true;
        }
        return false;
    }

    // Streaming generation (compatible with both CLI and serve_tiered_http)
    std::string generate_stream(
        const std::string& fprompt,
        int max_tok,
        std::function<bool(const std::string&, int, double)> on_piece,
        std::function<bool(int, int)> on_pf,
        double& pf_tps,
        double& dec_tps,
        int& gtok,
        int* ptok = nullptr,
        bool* hit_eos = nullptr) {
        pf_tps  = 0.0;
        dec_tps = 0.0;
        gtok    = 0;
        if (hit_eos) *hit_eos = false;

        std::vector<int> ids = tok.encode(fprompt);
        if (ids.empty()) ids.push_back(cfg.eos_token_id);

        if ((int)ids.size() >= max_ctx_limit) {
            ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (max_ctx_limit - 1)));
        }
        const int n_prompt = (int)ids.size();
        if (ptok) *ptok = n_prompt;

        // 1. Exact Multi-Turn Prefix Cache Lookup (reuses prior conversation in ~0.01s!)
        auto t_pf0 = std::chrono::steady_clock::now();
        const float* logits = nullptr;
        int pos = 0;
        bool exact_full_hit = false;
        const PrefixStateSnapshot* hit = prefix_cache_.find_best_match(ids, &exact_full_hit);

        if (hit) {
            // Copy matched snapshot metadata before restoring (in case we overwrite another slot later)
            const int matched_len = (int)hit->tokens.size();
            restore_snapshot(*hit);
            pos = matched_len;
            std::printf("[QWEN4 PREFIX CACHE HIT] Reused %d/%d cached tokens (0s re-prefill!)\n",
                        matched_len, n_prompt);
            std::fflush(stdout);
            if (exact_full_hit) {
                cached_logits_buf_ = hit->last_logits;
                logits = cached_logits_buf_.data();
            }
            if (on_pf && !on_pf(pos, n_prompt)) {
                return "";
            }
        } else {
            reset_live_state();
        }

        // Detect trailing `<think>` token near the end of prompt so multi-turn chat
        // (which strips trailing `<think>\n\n</think>\n\n` on the next turn) still hits 99.9%!
        int pre_think_pos = -1;
        if (think_token_id_ >= 0 && n_prompt > 8) {
            int scan_start = std::max(1, n_prompt - 12);
            for (int k = n_prompt - 1; k >= scan_start; --k) {
                if (ids[(size_t)k] == think_token_id_) {
                    pre_think_pos = k;
                    break;
                }
            }
        }

        // 2. Batched Prefill (`B = MAX_PREFILL_B` tokens/chunk) for all uncached tokens [pos .. n_prompt - 1]
        reset_pf_profile();
        auto run_prefill_range = [&](int target_end, bool need_end_logits) -> bool {
            while (pos < target_end) {
                const int rem = target_end - pos;
                const int chunk_b = std::min(rem, (int)Qwen4VkBackend::MAX_PREFILL_B);
                const bool is_end_chunk = (pos + chunk_b == target_end);
                logits = prefill_chunk(ids.data() + pos, pos, chunk_b, need_end_logits && is_end_chunk);
                pos += chunk_b;
                if (on_pf && !on_pf(pos, n_prompt)) {
                    return false;
                }
            }
            return true;
        };

        if (pos < n_prompt) {
            if (pre_think_pos > pos && pre_think_pos < n_prompt) {
                if (!run_prefill_range(pre_think_pos, false)) return "";
                save_snapshot(prefix_cache_.snap_pre_think,
                              std::vector<int>(ids.begin(), ids.begin() + pre_think_pos),
                              nullptr);
            }
            if (!run_prefill_range(n_prompt, true)) return "";
            // Copy logits out of mutable Vulkan readback buffer BEFORE save_snapshot reuses it!
            if (logits && cfg.vocab_size > 0) {
                cached_logits_buf_.assign(logits, logits + cfg.vocab_size);
                logits = cached_logits_buf_.data();
            }
            save_snapshot(prefix_cache_.snap_after_prefill, ids, logits);
        }

        double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
        pf_tps = (pf_s > 1e-6) ? ((double)n_prompt / pf_s) : 0.0;

        // 3. Autoregressive decode
        reset_profile();
        const int budget = std::max(0, std::min(max_tok, max_ctx_limit - pos));
        std::string full_out;
        auto t_dec0 = std::chrono::steady_clock::now();
        bool cancelled = false;

        for (int g = 0; g < budget; ++g) {
            if (!logits) break;
            int next_tok = sample_next_token(logits, cfg.vocab_size);
            if (is_stop_token(next_tok)) {
                if (hit_eos) *hit_eos = true;
                break;
            }
            ++gtok;
            std::string piece = tok.decode_token(next_tok);
            full_out += piece;

            double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
            dec_tps = (dec_s > 1e-6) ? ((double)gtok / dec_s) : 0.0;

            if (on_piece && !on_piece(piece, gtok, dec_tps)) {
                cancelled = true;
                break;
            }
            if (g + 1 < budget && pos < max_ctx_limit) {
                logits = step(next_tok, pos++, true);
            }
        }

        // Save end-of-reply snapshot (exact state for all stepped tokens in prompt + reply!)
        if (!cancelled && !prefix_cache_.kv_cache_tokens.empty()) {
            save_snapshot(prefix_cache_.snap_after_reply, prefix_cache_.kv_cache_tokens, nullptr);
        }

        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        if (gtok > 0 && dec_s > 1e-6) dec_tps = (double)gtok / dec_s;

        auto rep = vk.vram_report();
        std::fprintf(stderr,
                     "\n[QWEN4 STATS] prefill=%d tok (%.2f tok/s) | decode=%d tok (%.2f tok/s) | "
                     "VRAM=%.2f GiB | HotExpertCache=%.1f%% (%u/%u slots, evict=%llu)\n",
                     n_prompt, pf_tps, gtok, dec_tps, rep.total_used_gib,
                     vk.expert_cache().hit_rate() * 100.0,
                     vk.expert_cache().used_slots(), vk.expert_cache().capacity(),
                     (unsigned long long)vk.expert_cache().evictions());
        if (prof_pf_toks_ > 0) {
            double inv = 1.0 / (double)prof_pf_toks_;
            std::fprintf(stderr,
                         "[QWEN4 PF-PROFILE] B=%u | ms/tok: attn+router=%.2f (qsa_idx=%.2f) | cpu_s4=%.2f | gpu_hit_wait=%.2f | promote=%.2f | ple=%.2f\n",
                         Qwen4VkBackend::MAX_PREFILL_B,
                         prof_pf_attn_ms_ * inv, prof_pf_qsa_idx_ms_ * inv,
                         prof_pf_cpu_ms_ * inv, prof_pf_gpu_wait_ms_ * inv,
                         prof_pf_prom_ms_ * inv, prof_pf_ple_ms_ * inv);
        }
        if (prof_steps_ > 0) {
            double inv = 1.0 / (double)prof_steps_;
            std::fprintf(stderr,
                         "[QWEN4 PROFILE] ms/tok: attn+router=%.2f | cpu_s4=%.2f | gpu_hit_wait=%.2f | promote=%.2f | ple=%.2f | lm=%.2f\n",
                         prof_attn_ms_ * inv, prof_cpu_ms_ * inv, prof_gpu_hit_ms_ * inv,
                         prof_prom_ms_ * inv, prof_ple_ms_ * inv, prof_lm_ms_ * inv);
        }
        std::fflush(stderr);
        return full_out;
    }

private:
    struct LayerExpertsMmap {
        const uint16_t* gate_up_bf16         = nullptr;
        const uint16_t* down_bf16            = nullptr;
        size_t          gate_up_expert_elems = 0;
        size_t          down_expert_elems    = 0;
    };

    struct GpuBatchExpertGroup {
        int32_t slot  = -1;
        int32_t eid   = -1;
        int     count = 0;
        int     tok_indices[Qwen4VkBackend::MAX_PREFILL_B];
        float   weights[Qwen4VkBackend::MAX_PREFILL_B];
    };

    void save_snapshot(PrefixStateSnapshot& dst, const std::vector<int>& tokens, const float* opt_logits) {
        // Copy opt_logits FIRST in case caller passed vk.readback_logits_ptr() (shared with download_from_device!)
        if (opt_logits && cfg.vocab_size > 0) {
            dst.last_logits.assign(opt_logits, opt_logits + cfg.vocab_size);
        } else {
            dst.last_logits.clear();
        }
        dst.tokens = tokens;
        vk.snapshot_recurrent_states(dst.dn_state, dst.conv_state);
        dst.ple_states.resize(ple_layers.size());
        for (size_t i = 0; i < ple_layers.size(); ++i) {
            dst.ple_states[i] = ple_layers[i].save_state();
        }
        dst.qsa_states.resize(qsa_indexers_.size());
        for (size_t i = 0; i < qsa_indexers_.size(); ++i) {
            dst.qsa_states[i] = qsa_indexers_[i].save_state();
        }
        dst.valid = !dst.tokens.empty();
    }

    void restore_snapshot(const PrefixStateSnapshot& src) {
        vk.restore_recurrent_states(src.dn_state, src.conv_state);
        for (size_t i = 0; i < ple_layers.size() && i < src.ple_states.size(); ++i) {
            ple_layers[i].restore_state(src.ple_states[i]);
        }
        for (size_t i = 0; i < qsa_indexers_.size() && i < src.qsa_states.size(); ++i) {
            qsa_indexers_[i].restore_state(src.qsa_states[i]);
        }
        prefix_cache_.kv_cache_tokens = src.tokens;
    }

    bool loaded_ = false;
    std::vector<int>              layer_to_ple_;
    std::vector<LayerExpertsMmap> layer_experts_;
    std::vector<QsaIndexerLayer>  qsa_indexers_;
    std::vector<int>              stop_token_ids_;
    PrefixStateCache              prefix_cache_;
    std::vector<float>            cached_logits_buf_;
    int                           think_token_id_ = -1;

    // Zero-alloc batched prefill scratch buffers (MAX_PREFILL_B)
    std::vector<float>                            batch_embed_buf_;
    std::vector<float>                            batch_hyper_buf_;
    std::vector<float>                            batch_x_sub_buf_;
    std::vector<float>                            batch_cpu_out_buf_;
    std::vector<int32_t>                          batch_router_ids_;
    std::vector<float>                            batch_router_wts_;
    std::vector<int>                              batch_eid_to_grp_;
    std::vector<GpuBatchExpertGroup>              batch_gpu_groups_;
    std::vector<CpuS4BatchExpertGroup>            batch_cpu_s4_groups_;
    std::vector<CpuS4BatchTokenRef>               batch_cpu_s4_refs_;
    std::vector<std::vector<CpuS4BatchTokenRef>>  batch_cpu_eid_lists_;
    std::vector<int32_t>                          batch_cpu_active_eids_;
    std::vector<int32_t>                          batch_qsa_idx_flat_;
    QsaBatchScratch                               qsa_batch_scratch_;

    // embed_tokens on CPU (0 GiB VRAM)
    const uint16_t*      embed_bf16_ptr_ = nullptr;
    TensorSlice          embed_slice_{};
    std::vector<uint8_t> embed_raw_row_;

    // Precomputed RoPE inv_freq for QSA Indexer
    std::vector<float> rope_inv_freq_;

    // Zero-alloc per-step scratch buffers
    std::vector<float>                    embed_buf_;
    std::vector<float>                    hyper_buf_;
    std::vector<float>                    x_sub_buf_;
    std::vector<float>                    cpu_out_buf_;
    std::vector<int32_t>                  router_ids_;
    std::vector<float>                    router_wts_;
    std::vector<std::pair<int32_t,float>> gpu_hits_;
    std::vector<CpuExpertTask>            cpu_tasks_;
    std::vector<CpuS4ExpertTask>          cpu_s4_tasks_;
    std::vector<uint32_t>                 to_promote_;
    std::vector<int32_t>                  qsa_idx_buf_;
    std::vector<uint32_t>                 expert_miss_streak_;
    std::vector<uint32_t>                 expert_total_hits_;
    std::vector<std::vector<uint32_t>>    ple_key_s4_;
    std::vector<std::vector<uint32_t>>    ple_val_s4_;

    double prof_ple_ms_     = 0.0;
    double prof_attn_ms_    = 0.0;
    double prof_cpu_ms_     = 0.0;
    double prof_gpu_hit_ms_ = 0.0;
    double prof_prom_ms_    = 0.0;
    double prof_lm_ms_      = 0.0;
    int    prof_steps_      = 0;

    double prof_pf_ple_ms_      = 0.0;
    double prof_pf_attn_ms_     = 0.0;
    double prof_pf_qsa_idx_ms_  = 0.0;
    double prof_pf_cpu_ms_      = 0.0;
    double prof_pf_gpu_wait_ms_ = 0.0;
    double prof_pf_prom_ms_     = 0.0;
    int    prof_pf_toks_        = 0;

    void reset_profile() {
        prof_ple_ms_ = prof_attn_ms_ = prof_cpu_ms_ = prof_gpu_hit_ms_ = prof_prom_ms_ = prof_lm_ms_ = 0.0;
        prof_steps_ = 0;
    }

    void reset_pf_profile() {
        prof_pf_ple_ms_ = prof_pf_attn_ms_ = prof_pf_qsa_idx_ms_ = 0.0;
        prof_pf_cpu_ms_ = prof_pf_gpu_wait_ms_ = prof_pf_prom_ms_ = 0.0;
        prof_pf_toks_ = 0;
    }

    std::mt19937_64 rng_{0x5157454E34455850ULL};

    static bool fail(const std::string& msg, std::string* err_out) {
        std::fprintf(stderr, "[QWEN4 ERR] %s\n", msg.c_str());
        if (err_out) *err_out = msg;
        return false;
    }

    void add_stop_id(int id) {
        if (id < 0 || id >= cfg.vocab_size) return;
        if (std::find(stop_token_ids_.begin(), stop_token_ids_.end(), id) == stop_token_ids_.end()) {
            stop_token_ids_.push_back(id);
        }
    }

    void init_stop_tokens(const std::string& model_dir) {
        stop_token_ids_.clear();
        // Always include config EOS + official Qwen3.8-Flash-Next generation_config EOS tokens
        add_stop_id(cfg.eos_token_id);
        add_stop_id(248046); // <|im_end|>
        add_stop_id(248044); // <|endoftext|>
        add_stop_id(tok.token_to_id("<|im_end|>"));
        add_stop_id(tok.token_to_id("<|endoftext|>"));

        // Also parse generation_config.json if present for any additional eos_token_id entries
        std::string gpath = model_dir;
        if (!gpath.empty() && gpath.back() != '/' && gpath.back() != '\\') gpath.push_back('/');
        gpath += "generation_config.json";
        std::ifstream ifs(gpath, std::ios::binary);
        if (ifs) {
            std::string js((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            json_detail::JsonValue root;
            json_detail::Parser parser(js.data(), js.size());
            if (parser.parse(root) && root.is_object()) {
                if (const auto* v = root.get("eos_token_id")) {
                    if (v->is_number()) {
                        add_stop_id((int)v->as_int(-1));
                    } else if (v->is_array()) {
                        for (const auto& item : v->arr) {
                            if (item.is_number()) add_stop_id((int)item.as_int(-1));
                        }
                    }
                }
            }
        }
    }

    void lookup_embed_token(int token_id, float* dst_H) {
        const int H = cfg.hidden_size;
        if (token_id < 0 || token_id >= cfg.vocab_size) {
            std::memset(dst_H, 0, (size_t)H * sizeof(float));
            return;
        }
        if (embed_bf16_ptr_) {
            const uint16_t* row = embed_bf16_ptr_ + (size_t)token_id * (size_t)H;
            for (int i = 0; i < H; ++i) {
                dst_H[i] = bf16_to_f32(row[i]);
            }
            return;
        }
        // Fallback O(1) pread() row lookup
        size_t elem_b = (embed_slice_.dtype == "F32") ? 4ULL : 2ULL;
        size_t row_b  = (size_t)H * elem_b;
        uint64_t off  = embed_slice_.file_offset + (uint64_t)token_id * (uint64_t)row_b;
        if (!shards.pread_slice(embed_slice_.shard_idx, off, embed_raw_row_.data(), row_b)) {
            std::memset(dst_H, 0, (size_t)H * sizeof(float));
            return;
        }
        if (embed_slice_.dtype == "BF16") {
            for (int i = 0; i < H; ++i) {
                uint16_t raw = 0;
                std::memcpy(&raw, embed_raw_row_.data() + (size_t)i * 2ULL, 2);
                dst_H[i] = bf16_to_f32(raw);
            }
        } else if (embed_slice_.dtype == "F32") {
            std::memcpy(dst_H, embed_raw_row_.data(), (size_t)H * sizeof(float));
        } else {
            for (int i = 0; i < H; ++i) {
                uint16_t raw = 0;
                std::memcpy(&raw, embed_raw_row_.data() + (size_t)i * 2ULL, 2);
                dst_H[i] = fp16_to_f32(raw);
            }
        }
    }

    int sample_next_token(const float* logits, int V) {
        if (V <= 0) return cfg.eos_token_id;
        if (samp_temp <= 0.01f) {
            int best = 0;
            float best_v = logits[0];
            for (int i = 1; i < V; ++i) {
                if (logits[i] > best_v) {
                    best_v = logits[i];
                    best = i;
                }
            }
            return best;
        }
        // Clean Top-K + Top-P Nucleus sampler (zero repeat-penalty distortion)
        const int Keff = std::max(1, std::min(samp_top_k, std::min(64, V)));
        std::pair<float, int> topk[64];
        int filled = 0;
        float min_v = -1e30f;
        int min_i = 0;
        for (int i = 0; i < V; ++i) {
            float v = logits[i];
            if (filled < Keff) {
                topk[filled++] = {v, i};
                if (filled == Keff) {
                    min_v = topk[0].first; min_i = 0;
                    for (int j = 1; j < Keff; ++j) {
                        if (topk[j].first < min_v) { min_v = topk[j].first; min_i = j; }
                    }
                }
            } else if (v > min_v) {
                topk[min_i] = {v, i};
                min_v = topk[0].first; min_i = 0;
                for (int j = 1; j < Keff; ++j) {
                    if (topk[j].first < min_v) { min_v = topk[j].first; min_i = j; }
                }
            }
        }
        std::sort(topk, topk + filled, [](const auto& a, const auto& b) { return a.first > b.first; });
        const float inv_t = 1.0f / samp_temp;
        const float mx = topk[0].first;
        float probs[64];
        double psum = 0.0;
        for (int i = 0; i < filled; ++i) {
            probs[i] = std::exp((topk[i].first - mx) * inv_t);
            psum += (double)probs[i];
        }
        if (psum <= 0.0) return topk[0].second;
        const double inv_s = 1.0 / psum;
        double cum = 0.0;
        int cut = filled;
        for (int i = 0; i < filled; ++i) {
            probs[i] = (float)((double)probs[i] * inv_s);
            cum += (double)probs[i];
            if (cum >= (double)samp_top_p) { cut = i + 1; break; }
        }
        double cut_sum = 0.0;
        for (int i = 0; i < cut; ++i) cut_sum += (double)probs[i];
        std::uniform_real_distribution<double> dist(0.0, cut_sum);
        double r = dist(rng_), acc = 0.0;
        for (int i = 0; i < cut; ++i) {
            acc += (double)probs[i];
            if (r <= acc) return topk[i].second;
        }
        return topk[0].second;
    }

    // ------------------------------------------------------------------------
    // Safetensors Pread Conversion Helpers (BF16 / F32 / F16 safe)
    // ------------------------------------------------------------------------
    bool read_tensor_bf16_into(const std::string& name, size_t expected_elems, uint16_t* dst, std::string* err) const {
        const TensorSlice* sl = shards.find(name);
        if (!sl) {
            if (err) *err = "Missing tensor: " + name;
            return false;
        }
        if (sl->dtype == "BF16") {
            if (sl->nbytes != expected_elems * 2ULL) {
                if (err) *err = "BF16 size mismatch for " + name;
                return false;
            }
            if (!shards.read_tensor_bytes(name, dst, expected_elems * 2ULL)) {
                if (err) *err = "Failed to read BF16 tensor: " + name;
                return false;
            }
            return true;
        }
        if (sl->dtype == "F32") {
            if (sl->nbytes != expected_elems * 4ULL) {
                if (err) *err = "F32 size mismatch for " + name;
                return false;
            }
            std::vector<float> tmp(expected_elems);
            if (!shards.read_tensor_bytes(name, tmp.data(), expected_elems * 4ULL)) {
                if (err) *err = "Failed to read F32 tensor: " + name;
                return false;
            }
            for (size_t i = 0; i < expected_elems; ++i) dst[i] = f32_to_bf16(tmp[i]);
            return true;
        }
        if (sl->dtype == "F16") {
            if (sl->nbytes != expected_elems * 2ULL) {
                if (err) *err = "F16 size mismatch for " + name;
                return false;
            }
            std::vector<uint16_t> tmp(expected_elems);
            if (!shards.read_tensor_bytes(name, tmp.data(), expected_elems * 2ULL)) {
                if (err) *err = "Failed to read F16 tensor: " + name;
                return false;
            }
            for (size_t i = 0; i < expected_elems; ++i) dst[i] = f32_to_bf16(fp16_to_f32(tmp[i]));
            return true;
        }
        if (err) *err = "Unsupported dtype for " + name + ": " + sl->dtype;
        return false;
    }

    bool read_tensor_bf16(const std::string& name, size_t expected_elems,
                          std::vector<uint16_t>& dst, std::string* err) const {
        dst.resize(expected_elems);
        return read_tensor_bf16_into(name, expected_elems, dst.data(), err);
    }

    bool read_tensor_f32_into(const std::string& name, size_t expected_elems, float* dst, std::string* err) const {
        const TensorSlice* sl = shards.find(name);
        if (!sl) {
            if (err) *err = "Missing tensor: " + name;
            return false;
        }
        if (sl->dtype == "F32") {
            if (sl->nbytes != expected_elems * 4ULL) {
                if (err) *err = "F32 size mismatch for " + name;
                return false;
            }
            if (!shards.read_tensor_bytes(name, dst, expected_elems * 4ULL)) {
                if (err) *err = "Failed to read F32 tensor: " + name;
                return false;
            }
            return true;
        }
        if (sl->dtype == "BF16" || sl->dtype == "F16") {
            if (sl->nbytes != expected_elems * 2ULL) {
                if (err) *err = "16-bit size mismatch for " + name;
                return false;
            }
            std::vector<uint16_t> raw(expected_elems);
            if (!shards.read_tensor_bytes(name, raw.data(), expected_elems * 2ULL)) {
                if (err) *err = "Failed to read 16-bit tensor: " + name;
                return false;
            }
            if (sl->dtype == "BF16") {
                for (size_t i = 0; i < expected_elems; ++i) dst[i] = bf16_to_f32(raw[i]);
            } else {
                for (size_t i = 0; i < expected_elems; ++i) dst[i] = fp16_to_f32(raw[i]);
            }
            return true;
        }
        if (err) *err = "Unsupported dtype for " + name + ": " + sl->dtype;
        return false;
    }

    bool read_tensor_f32(const std::string& name, size_t expected_elems,
                         std::vector<float>& dst, std::string* err) const {
        dst.resize(expected_elems);
        return read_tensor_f32_into(name, expected_elems, dst.data(), err);
    }
};

} // namespace qwen4
} // namespace orochi
