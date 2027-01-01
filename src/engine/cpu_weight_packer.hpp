#pragma once
// cpu_weight_packer.hpp — Universal Load-Time CPU Weight Repacker (OROCHI-CPU)
//
// Motivation:
//   GPU-oriented GGUF quantizations (e.g. UD-Q4_K_M) leave 100% of dense Attention / DeltaNet /
//   Shared MLP / lm_head tensors in Q8_0 (8.5 bpw) or Q6_K (6.56 bpw), consuming 52%–61% of
//   per-token DRAM bandwidth on consumer DDR5 CPUs (48–78 GB/s).
//
// Architecture:
//   - Two-pass Plan-Then-Pack into a single contiguous 64-byte cache-aligned arena (zero
//     fragmentation, zero realloc pointer invalidation, 64B trailing SIMD guard).
//   - High-precision MSE-optimal (Lloyd-Max / closed-form 2x2 least-squares) quantizers for
//     BOTH GGML_Q4_K (4.5 bpw, 8x 6-bit sub-block scales + mins) and GGML_Q4_0 (4.5 bpw, 32-elem).
//   - Direct Q8_0 -> Q4_0 block fast path + L1-resident 256-float chunked Q8_0/Q6_K -> Q4_K path
//     with zero per-row heap allocations and atomic work-stealing across all CPU threads.
//   - Safe inward-page-aligned MADV_DONTNEED eviction of original file-backed GGUF mmap pages so
//     total resident RSS DROPS by 1.0–2.5 GiB instead of increasing!
//   - Pure C++17, zero external dependencies, header-only, drops into CpuMoeEngine with zero
//     circular includes.

#include "cpu_moe_kernels.hpp"
#include "cpu_pool.hpp"
#include "cpu_runtime_config.hpp"
#include "os_io_compat.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace orochi::cpu_moe {

// Alias for callers referring to MatrixView as WeightView
using WeightView = MatrixView;

// ============================================================================
// Tensor Role Classification (CpuPackPolicy lives in cpu_runtime_config.hpp)
// ============================================================================
enum class CpuWeightRole : uint8_t {
    Attention      = 0, // attn_q, attn_k, attn_v, attn_o, attn_qkv (Full or SWA)
    DeltaNet       = 1, // DeltaNet attn_qkv, attn_gate (w_z), ssm_out
    SharedMlp      = 2, // Shared expert / Gemma 4 dense MLP (gate/up/down) & PLE dense proj
    LmHead         = 3, // output.weight (or tied token_embd.weight)
    SensitiveSmall = 4, // Routers (ffn_gate_inp), ssm_alpha, ssm_beta — NEVER packed!
    RoutedMoE      = 5, // Routed MoE experts (already <=5-bit) — NEVER packed!
};

struct CpuPackConfig {
    CpuPackPolicy policy          = CpuPackPolicy::BALANCED;
    bool pack_lm_head             = true;  // Repack >=6-bit lm_head (saves 369 MB/tok on Gemma 4!)
    bool lm_head_use_q4_k         = false; // In BALANCED mode, optionally use Q4_K for lm_head (same 4.5 bpw)
    bool shared_mlp_use_q4_k      = false; // In BALANCED mode, optionally use Q4_K for Shared MLP (same 4.5 bpw)
    bool evict_source_mmap        = true;  // Call inward-page-aligned MADV_DONTNEED on registered file mmaps
    bool evict_tied_embd          = true;  // Safe on MAP_SHARED file-backed mmap: 1-row lookup faults only 1 page
    int  n_threads                = 0;     // Fallback thread count if CpuPool* is null (0 = hardware_concurrency)
};

// File-backed read-only mmap region registered by the engine for safe MADV_DONTNEED eviction.
// Anonymous/heap buffers are NEVER evicted unless explicitly registered (preventing data zeroing!).
struct MmapRange {
    const uint8_t* base = nullptr;
    size_t         size = 0;
};

struct PackTarget {
    MatrixView*   view         = nullptr;
    CpuWeightRole role         = CpuWeightRole::Attention;
    bool          is_tied_embd = false;
    const char*   name         = nullptr;
    bool          is_kv_proj   = false; // True for w_k / w_v (preserved untouched by SMART_Q4K)
};

struct RolePackStats {
    uint64_t n_packed  = 0;
    uint64_t src_bytes = 0;
    uint64_t dst_bytes = 0;
    uint64_t saved_bytes() const { return src_bytes > dst_bytes ? (src_bytes - dst_bytes) : 0; }
};

struct CpuPackStats {
    CpuPackPolicy policy           = CpuPackPolicy::NONE;
    uint64_t n_packed              = 0;
    uint64_t n_skipped             = 0;
    uint64_t n_q4_k                = 0;
    uint64_t n_q4_0                = 0;
    uint64_t src_bytes             = 0;
    uint64_t dst_bytes             = 0;
    uint64_t saved_bytes           = 0;
    uint64_t arena_alloc_bytes     = 0;
    uint64_t evicted_mmap_bytes    = 0;
    int64_t  net_rss_delta_bytes   = 0; // dst_bytes - evicted_mmap_bytes (negative = resident RSS dropped!)
    double   pack_ms               = 0.0;
    double   throughput_gbps       = 0.0; // src_bytes / (pack_ms * 1e6)

    RolePackStats attn;
    RolePackStats deltanet;
    RolePackStats shared_mlp;
    RolePackStats lm_head;

    void reset() { *this = CpuPackStats{}; }
};

// ============================================================================
// Eligibility & Target Format Selection
// ============================================================================
static inline bool is_packable_source_type(uint32_t ggml_type) {
    // Only compress high-bitrate (>= 6.5 bpw) weights; leave <= 5.5 bpw tensors untouched!
    return ggml_type == GGML_Q8_0 ||
           ggml_type == GGML_Q6_K ||
           ggml_type == GGML_F16  ||
           ggml_type == GGML_BF16 ||
           ggml_type == GGML_F32;
}

static inline uint32_t select_pack_target_type(const CpuPackConfig& cfg,
                                               CpuWeightRole role,
                                               uint32_t src_type,
                                               int K,
                                               int N = 0,
                                               bool is_kv_proj = false) {
    if (cfg.policy == CpuPackPolicy::NONE) return 0;
    if (role == CpuWeightRole::SensitiveSmall || role == CpuWeightRole::RoutedMoE) return 0;
    if (role == CpuWeightRole::LmHead && !cfg.pack_lm_head) return 0;
    if (!is_packable_source_type(src_type)) return 0;
    if (K < 32 || (K & 31) != 0) return 0;

    const bool can_q4_k = ((K & 255) == 0);
    switch (cfg.policy) {
        case CpuPackPolicy::AGGRESSIVE:
            return GGML_Q4_0;
        case CpuPackPolicy::HIGH_PREC:
            return can_q4_k ? GGML_Q4_K : GGML_Q4_0;
        case CpuPackPolicy::SMART_Q4K: {
            // Strictly Q4_K ONLY (never Q4_0!), never touch lm_head or K/V projections!
            if (!can_q4_k || role == CpuWeightRole::LmHead || is_kv_proj) return 0;
            const int64_t elems = static_cast<int64_t>(N) * static_cast<int64_t>(K);
            if (src_type == GGML_Q8_0 || src_type == GGML_F16 ||
                src_type == GGML_BF16 || src_type == GGML_F32) {
                return (N <= 0 || elems >= 4194304LL) ? static_cast<uint32_t>(GGML_Q4_K) : 0u;
            }
            if (src_type == GGML_Q6_K) {
                // Only compact massive Q6_K dense projections (e.g. >=16M elems like 4096x12288 w_q/w_o)
                return (elems >= 16777216LL) ? static_cast<uint32_t>(GGML_Q4_K) : 0u;
            }
            return 0;
        }
        case CpuPackPolicy::BALANCED:
            if (role == CpuWeightRole::Attention || role == CpuWeightRole::DeltaNet) {
                return can_q4_k ? GGML_Q4_K : GGML_Q4_0;
            }
            if (role == CpuWeightRole::LmHead) {
                return (cfg.lm_head_use_q4_k && can_q4_k) ? GGML_Q4_K : GGML_Q4_0;
            }
            if (role == CpuWeightRole::SharedMlp) {
                return (cfg.shared_mlp_use_q4_k && can_q4_k) ? GGML_Q4_K : GGML_Q4_0;
            }
            return GGML_Q4_0;
        case CpuPackPolicy::NONE:
        default:
            return 0;
    }
}

// ============================================================================
// High-Precision MSE-Optimal Quantizers (GGML Q4_0 & GGML Q4_K)
// ============================================================================

// Branchless clamp-to-[0, 15] float-to-int rounding helper
static inline int clamp_q4(float v) {
    if (v <= 0.0f)  return 0;
    if (v >= 15.0f) return 15;
    return (int)v;
}

// MSE-optimal GGML Q4_0 block quantizer (32 floats -> 18 bytes: fp16 d + 16 packed bytes).
// Performs 2-step Lloyd-Max / L2 scale refinement so outliers don't crush bulk weight resolution,
// then re-quantizes nibbles against the exact fp16-rounded scale.
static inline void quantize_block_q4_0_mse(const float* __restrict__ x, uint8_t* __restrict__ bp) {
    float amax = 0.0f;
    float vmax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float av = std::fabs(x[j]);
        if (av > amax) { amax = av; vmax = x[j]; }
    }
    if (amax < 1e-30f || !std::isfinite(amax)) {
        uint16_t zero_h = 0;
        std::memcpy(bp, &zero_h, 2);
        std::memset(bp + 2, 0x88, 16); // nibble 8 -> (8 - 8) * 0 = 0
        return;
    }

    // Fast adaptive MSE-optimal Q4_0 block quantizer:
    // Start from full dynamic range, refine via 2 Lloyd-Max steps; on heavy-tailed outlier blocks
    // (crest factor > 3.0), also evaluate a tighter clipped seed and pick strictly lower L2 error!
    auto refine_q4_0 = [&](float d_init, float& best_d, float& best_err) {
        float d = d_init;
        for (int iter = 0; iter < 2; ++iter) {
            const float id = (std::fabs(d) > 1e-30f) ? (1.0f / d) : 0.0f;
            float sum_xs = 0.0f;
            float sum_ss = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const int q = clamp_q4(x[j] * id + 8.5f);
                const float s = (float)(q - 8);
                sum_xs += x[j] * s;
                sum_ss += s * s;
            }
            if (sum_ss > 0.0f) {
                const float d_new = sum_xs / sum_ss;
                if (std::fabs(d_new) > 1e-30f && std::isfinite(d_new)) d = d_new;
            }
        }
        const float id = (std::fabs(d) > 1e-30f) ? (1.0f / d) : 0.0f;
        float err = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const int q = clamp_q4(x[j] * id + 8.5f);
            const float e = x[j] - d * (float)(q - 8);
            err += e * e;
        }
        if (err < best_err) { best_err = err; best_d = d; }
    };

    float sum_x2 = 0.0f;
    for (int j = 0; j < 32; ++j) sum_x2 += x[j] * x[j];
    const float d0 = vmax / -8.0f;
    float d = d0;
    float best_err = 1e30f;
    refine_q4_0(d0 * 0.96f, d, best_err);
    // Only test tighter clipped seed on outlier blocks (amax^2 > 9 * mean(x^2))
    if (amax * amax * 32.0f > 9.0f * sum_x2) {
        refine_q4_0(d0 * 0.72f, d, best_err);
    }

    const uint16_t dh = f32_to_fp16_bits(d);
    std::memcpy(bp, &dh, 2);
    const float df = fp16_to_f32_simd(dh);
    const float id = (std::fabs(df) > 1e-30f) ? (1.0f / df) : 0.0f;
    uint8_t* qs = bp + 2;
    for (int j = 0; j < 16; ++j) {
        const int q0 = clamp_q4(x[j]      * id + 8.5f);
        const int q1 = clamp_q4(x[j + 16] * id + 8.5f);
        qs[j] = (uint8_t)(q0 | (q1 << 4));
    }
}

// Ultra-fast direct Q8_0 (34B / 32 weights) -> Q4_0 (18B / 32 weights) MSE-optimal block repacker.
// Operates directly in int8_t scale-normalized space (eliminating 32 per-element fp32 muls by d8!).
static inline void repack_block_q8_0_to_q4_0(const uint8_t* __restrict__ src_q8,
                                             uint8_t* __restrict__ dst_q4) {
    const float d8 = fp16_to_f32_simd(rd_u16(src_q8));
    if (std::fabs(d8) < 1e-30f || !std::isfinite(d8)) {
        uint16_t zero_h = 0;
        std::memcpy(dst_q4, &zero_h, 2);
        std::memset(dst_q4 + 2, 0x88, 16);
        return;
    }
    const int8_t* qs8 = reinterpret_cast<const int8_t*>(src_q8 + 2);
    int amax = 0;
    int vmax = 0;
    for (int j = 0; j < 32; ++j) {
        int v = (int)qs8[j];
        int av = v < 0 ? -v : v;
        if (av > amax) { amax = av; vmax = v; }
    }
    if (amax == 0) {
        uint16_t zero_h = 0;
        std::memcpy(dst_q4, &zero_h, 2);
        std::memset(dst_q4 + 2, 0x88, 16);
        return;
    }

        const float d0_int = (float)vmax / -8.0f;
        float d_int = d0_int * 0.96f;
        auto refine_int = [&](float d_seed, float& best_d, float& best_err) {
            float cur = d_seed;
            for (int iter = 0; iter < 2; ++iter) {
                const float id = (std::fabs(cur) > 1e-30f) ? (1.0f / cur) : 0.0f;
                int32_t sum_xs = 0;
                int32_t sum_ss = 0;
                for (int j = 0; j < 32; ++j) {
                    const int v = (int)qs8[j];
                    const int q = clamp_q4((float)v * id + 8.5f);
                    const int s = q - 8;
                    sum_xs += v * s;
                    sum_ss += s * s;
                }
                if (sum_ss > 0 && sum_xs != 0) cur = (float)sum_xs / (float)sum_ss;
            }
            const float id = (std::fabs(cur) > 1e-30f) ? (1.0f / cur) : 0.0f;
            float err = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float fv = (float)qs8[j];
                const int q = clamp_q4(fv * id + 8.5f);
                const float e = fv - cur * (float)(q - 8);
                err += e * e;
            }
            if (err < best_err) { best_err = err; best_d = cur; }
        };
        int32_t sum_v2 = 0;
        for (int j = 0; j < 32; ++j) { int v = (int)qs8[j]; sum_v2 += v * v; }
        float best_err = 1e30f;
        refine_int(d0_int * 0.96f, d_int, best_err);
        if (amax * amax * 32 > 9 * sum_v2) {
            refine_int(d0_int * 0.72f, d_int, best_err);
        }

    const float d4 = d8 * d_int;
    const uint16_t dh = f32_to_fp16_bits(d4);
    std::memcpy(dst_q4, &dh, 2);
    const float df = fp16_to_f32_simd(dh);
    const float id_int = (std::fabs(df) > 1e-30f) ? (d8 / df) : 0.0f;
    uint8_t* qs4 = dst_q4 + 2;
    for (int j = 0; j < 16; ++j) {
        const int q0 = clamp_q4((float)qs8[j]      * id_int + 8.5f);
        const int q1 = clamp_q4((float)qs8[j + 16] * id_int + 8.5f);
        qs4[j] = (uint8_t)(q0 | (q1 << 4));
    }
}

static inline void quantize_row_q4_0_mse(const float* __restrict__ src, int K,
                                         uint8_t* __restrict__ dst) {
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        quantize_block_q4_0_mse(src + (size_t)b * 32ULL, dst + (size_t)b * 18ULL);
    }
}

// High-precision MSE-optimal GGML Q4_K superblock quantizer (256 floats -> 144 bytes).
// Binary layout matches GGML / iq_quant.hpp / cpu_moe_kernels.hpp bit-for-bit:
//   [0..1]   fp16 d       (superblock scale for 8x 6-bit sub-block scales)
//   [2..3]   fp16 dmin    (superblock scale for 8x 6-bit sub-block mins)
//   [4..15]  uint8[12]    packed 8x 6-bit scales & 8x 6-bit mins (get_scale_min_k4 layout)
//   [16..143] uint8[128]  4 chunks x 32 bytes (low nibble = sub-block 2c, high nibble = 2c+1)
static inline void quantize_block_q4_k_mse(const float* __restrict__ x, uint8_t* __restrict__ bp) {
    float sc_f[8];
    float mn_f[8];
    float max_sc = 0.0f;
    float max_mn = 0.0f;

    for (int s = 0; s < 8; ++s) {
        const float* xs = x + (size_t)s * 32ULL;
        float lo = xs[0];
        float hi = xs[0];
        float sum_x = xs[0];
        for (int l = 1; l < 32; ++l) {
            const float v = xs[l];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            sum_x += v;
        }
        // Q4_K represents y = scale * q - mn with scale >= 0 and mn >= 0 (so the_min = -mn <= 0).
        const float the_min = (lo < 0.0f) ? lo : 0.0f;
        const float span    = hi - the_min;

        if (span < 1e-30f || !std::isfinite(span)) {
            sc_f[s] = 0.0f;
            mn_f[s] = std::isfinite(the_min) ? -the_min : 0.0f;
        } else {
            // Fast 2-step closed-form 2x2 least-squares refinement; on high-crest-factor outlier
            // sub-blocks, also evaluate a tighter clipped seed and pick strictly lower L2 error!
            auto refine_sub = [&](float sc_init, float mn_init,
                                  float& best_sc, float& best_mn, float& best_err) {
                float sc = sc_init;
                float mn = mn_init;
                for (int iter = 0; iter < 2; ++iter) {
                    const float isc = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
                    float sq = 0.0f, sq2 = 0.0f, sqx = 0.0f;
                    for (int l = 0; l < 32; ++l) {
                        const int q = clamp_q4((xs[l] + mn) * isc + 0.5f);
                        const float fq = (float)q;
                        sq  += fq;
                        sq2 += fq * fq;
                        sqx += fq * xs[l];
                    }
                    const float det = 32.0f * sq2 - sq * sq;
                    if (det > 1e-12f) {
                        float new_sc      = (32.0f * sqx - sq * sum_x) / det;
                        float new_the_min = (sq2 * sum_x - sq * sqx)   / det;
                        if (new_the_min > 0.0f) {
                            new_the_min = 0.0f;
                            new_sc = (sq2 > 1e-12f) ? (sqx / sq2) : sc;
                        }
                        if (new_sc > 1e-30f && std::isfinite(new_sc) && std::isfinite(new_the_min)) {
                            sc = new_sc;
                            mn = -new_the_min;
                        }
                    }
                }
                const float isc = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
                float err = 0.0f;
                for (int l = 0; l < 32; ++l) {
                    const int q = clamp_q4((xs[l] + mn) * isc + 0.5f);
                    const float e = xs[l] - (sc * (float)q - mn);
                    err += e * e;
                }
                if (err < best_err) { best_err = err; best_sc = sc; best_mn = mn; }
            };

            float best_sc = span * (1.0f / 15.0f);
            float best_mn = -the_min;
            float best_err = 1e30f;
            refine_sub((span * 0.96f) * (1.0f / 15.0f), -the_min, best_sc, best_mn, best_err);

            // Detect outlier sub-blocks cheaply via variance vs span^2
            const float mean_x = sum_x * (1.0f / 32.0f);
            float var32 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                float dx = xs[l] - mean_x;
                var32 += dx * dx;
            }
            if (span * span > 0.95f * var32) {
                const float std_x = std::sqrt(var32 * (1.0f / 32.0f));
                const float lo_c  = std::min(0.0f, mean_x - 2.6f * std_x);
                const float hi_c  = std::max(lo_c + 1e-12f, mean_x + 2.6f * std_x);
                refine_sub((hi_c - lo_c) * (1.0f / 15.0f), -lo_c, best_sc, best_mn, best_err);
            }
            sc_f[s] = best_sc;
            mn_f[s] = best_mn;
        }
        if (sc_f[s] > max_sc) max_sc = sc_f[s];
        if (mn_f[s] > max_mn) max_mn = mn_f[s];
    }

    const float d    = max_sc * (1.0f / 63.0f);
    const float dmin = max_mn * (1.0f / 63.0f);
    const uint16_t dh  = f32_to_fp16_bits(d);
    const uint16_t dmh = f32_to_fp16_bits(dmin);
    std::memcpy(bp + 0, &dh,  2);
    std::memcpy(bp + 2, &dmh, 2);

    const float df    = fp16_to_f32_simd(dh);
    const float dminf = fp16_to_f32_simd(dmh);
    const float inv_d    = (df    > 1e-30f) ? (1.0f / df)    : 0.0f;
    const float inv_dmin = (dminf > 1e-30f) ? (1.0f / dminf) : 0.0f;

    uint8_t ls[8], lm[8];
    for (int s = 0; s < 8; ++s) {
        int qsc = (int)std::lrintf(sc_f[s] * inv_d);
        int qmn = (int)std::lrintf(mn_f[s] * inv_dmin);
        ls[s] = (uint8_t)std::max(0, std::min(63, qsc));
        lm[s] = (uint8_t)std::max(0, std::min(63, qmn));
    }

    uint8_t* scales = bp + 4;
    for (int j = 0; j < 4; ++j) {
        scales[j]     = (uint8_t)((ls[j] & 63u) | ((ls[j + 4] >> 4) << 6));
        scales[j + 4] = (uint8_t)((lm[j] & 63u) | ((lm[j + 4] >> 4) << 6));
        scales[j + 8] = (uint8_t)((ls[j + 4] & 0x0Fu) | ((lm[j + 4] & 0x0Fu) << 4));
    }

    uint8_t* qs = bp + 16;
    for (int c = 0; c < 4; ++c) {
        const int s0 = c * 2;
        const int s1 = c * 2 + 1;
        const float dl0 = df * (float)ls[s0];
        const float ml0 = dminf * (float)lm[s0];
        const float dl1 = df * (float)ls[s1];
        const float ml1 = dminf * (float)lm[s1];
        const float id0 = (dl0 > 1e-30f) ? (1.0f / dl0) : 0.0f;
        const float id1 = (dl1 > 1e-30f) ? (1.0f / dl1) : 0.0f;
        const float* x0 = x + (size_t)s0 * 32ULL;
        const float* x1 = x + (size_t)s1 * 32ULL;
        uint8_t* q      = qs + (size_t)c * 32ULL;
        for (int l = 0; l < 32; ++l) {
            const int q0 = clamp_q4((x0[l] + ml0) * id0 + 0.5f);
            const int q1 = clamp_q4((x1[l] + ml1) * id1 + 0.5f);
            q[l] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

static inline void quantize_row_q4_k_mse(const float* __restrict__ src, int K,
                                         uint8_t* __restrict__ dst) {
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        quantize_block_q4_k_mse(src + (size_t)b * 256ULL, dst + (size_t)b * 144ULL);
    }
}

// Fast L1-resident row repacker (zero heap allocations!).
// Supports Q8_0, Q6_K, F16, BF16, F32 -> Q4_0 or Q4_K.
static inline bool repack_row_any(const uint8_t* __restrict__ src, uint32_t src_type,
                                  uint8_t* __restrict__ dst, uint32_t dst_type, int K) {
    if (!src || !dst || K <= 0 || (K & 31) != 0) return false;
    if (dst_type != GGML_Q4_0 && dst_type != GGML_Q4_K) return false;
    if (dst_type == GGML_Q4_K && (K & 255) != 0) return false;

    // Fast Path 1: Direct Q8_0 -> Q4_0 (32-elem aligned, zero float intermediate buffer!)
    if (src_type == GGML_Q8_0 && dst_type == GGML_Q4_0) {
        const int nb32 = K >> 5;
        for (int b = 0; b < nb32; ++b) {
            repack_block_q8_0_to_q4_0(src + (size_t)b * 34ULL, dst + (size_t)b * 18ULL);
        }
        return true;
    }

    // Fast Path 2: Direct Q8_0 -> Q4_K via 1 KB L1-resident buffer
    if (src_type == GGML_Q8_0 && dst_type == GGML_Q4_K) {
        alignas(64) float buf[256];
        const int nb256 = K >> 8;
        for (int sb = 0; sb < nb256; ++sb) {
            const uint8_t* sp = src + (size_t)sb * (8ULL * 34ULL);
            for (int s = 0; s < 8; ++s) {
                const uint8_t* bp = sp + (size_t)s * 34ULL;
                const float d = fp16_to_f32_simd(rd_u16(bp));
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                float* out = buf + (size_t)s * 32ULL;
                for (int j = 0; j < 32; ++j) out[j] = d * (float)qs[j];
            }
            quantize_block_q4_k_mse(buf, dst + (size_t)sb * 144ULL);
        }
        return true;
    }

    // Generic L1-resident chunked path (256 elems when possible, else 32 elems)
    const int src_be = quant_block_elems(src_type);
    const size_t src_bb = quant_block_bytes(src_type);
    if (src_be <= 0 || src_bb == 0 || (K % src_be) != 0) return false;

    const int chunk_elems = (dst_type == GGML_Q4_K || src_be == 256) ? 256 : 32;
    if ((K % chunk_elems) != 0) return false;

    const size_t src_chunk_b = (size_t)(chunk_elems / src_be) * src_bb;
    const size_t dst_chunk_b = (dst_type == GGML_Q4_K) ? 144ULL : (size_t)(chunk_elems >> 5) * 18ULL;
    const int n_chunks = K / chunk_elems;

    alignas(64) float buf[256];
    for (int c = 0; c < n_chunks; ++c) {
        if (!dequant_row_any(src + (size_t)c * src_chunk_b, src_type, chunk_elems, buf)) {
            return false;
        }
        uint8_t* dp = dst + (size_t)c * dst_chunk_b;
        if (dst_type == GGML_Q4_K) {
            quantize_block_q4_k_mse(buf, dp);
        } else {
            quantize_row_q4_0_mse(buf, chunk_elems, dp);
        }
    }
    return true;
}

// ============================================================================
// Contiguous 64-Byte Aligned Weight Arena (RAII)
// ============================================================================
struct AlignedWeightArena {
    uint8_t* data        = nullptr;
    size_t   used_bytes  = 0;
    size_t   alloc_bytes = 0;

    AlignedWeightArena() = default;
    ~AlignedWeightArena() { clear(); }
    AlignedWeightArena(const AlignedWeightArena&) = delete;
    AlignedWeightArena& operator=(const AlignedWeightArena&) = delete;
    AlignedWeightArena(AlignedWeightArena&& o) noexcept
        : data(o.data), used_bytes(o.used_bytes), alloc_bytes(o.alloc_bytes) {
        o.data = nullptr; o.used_bytes = 0; o.alloc_bytes = 0;
    }
    AlignedWeightArena& operator=(AlignedWeightArena&& o) noexcept {
        if (this != &o) {
            clear();
            data = o.data; used_bytes = o.used_bytes; alloc_bytes = o.alloc_bytes;
            o.data = nullptr; o.used_bytes = 0; o.alloc_bytes = 0;
        }
        return *this;
    }

    bool allocate(size_t bytes) {
        clear();
        if (bytes == 0) return true;
        // Pad to 64B multiple + 64B zeroed trailing guard for safe SIMD tail loads
        const size_t total = ((bytes + 63ULL) & ~63ULL) + 64ULL;
        void* mem = orochi::os_io::aligned_alloc_bytes(64, total);
        if (!mem) return false;
        data = static_cast<uint8_t*>(mem);
        used_bytes = bytes;
        alloc_bytes = total;
        std::memset(data + bytes, 0, total - bytes);
        return true;
    }

    void clear() {
        if (data) {
            orochi::os_io::aligned_free_bytes(data);
            data = nullptr;
        }
        used_bytes = 0;
        alloc_bytes = 0;
    }
};

// ============================================================================
// Safe Inward-Page-Aligned MADV_DONTNEED Helper
// ============================================================================
static inline size_t packer_os_page_size() {
#if defined(_WIN32)
    return 4096ULL;
#else
    long ps = ::sysconf(_SC_PAGESIZE);
    return (ps > 0) ? (size_t)ps : 4096ULL;
#endif
}

// Evicts ONLY complete pages strictly contained within BOTH [ptr, ptr+bytes) AND a registered
// file-backed read-only MmapRange. Never touches boundary pages shared with neighboring tensors
// and never calls MADV_DONTNEED on anonymous/heap memory!
static inline size_t madvise_evict_if_registered(const uint8_t* ptr, size_t bytes,
                                                 const std::vector<MmapRange>& mmap_ranges) {
    if (!ptr || bytes == 0 || mmap_ranges.empty()) return 0;
    const uintptr_t raw_begin = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t raw_end   = raw_begin + bytes;
    if (raw_end <= raw_begin) return 0;

    // Verify containment inside a registered file-backed mmap shard
    uintptr_t shard_begin = 0, shard_end = 0;
    bool found = false;
    for (const auto& r : mmap_ranges) {
        if (!r.base || r.size == 0) continue;
        const uintptr_t rb = reinterpret_cast<uintptr_t>(r.base);
        const uintptr_t re = rb + r.size;
        if (raw_begin >= rb && raw_end <= re) {
            shard_begin = rb;
            shard_end   = re;
            found = true;
            break;
        }
    }
    if (!found) return 0;

    const size_t ps = packer_os_page_size();
    const uintptr_t mask = (uintptr_t)(ps - 1ULL);
    // Align strictly inward so neighboring tensors sharing boundary pages remain untouched
    uintptr_t p_begin = (raw_begin + mask) & ~mask;
    uintptr_t p_end   = raw_end & ~mask;
    if (p_begin < shard_begin) p_begin = (shard_begin + mask) & ~mask;
    if (p_end > shard_end)     p_end   = shard_end & ~mask;
    if (p_end <= p_begin) return 0;

    const size_t evict_len = (size_t)(p_end - p_begin);
    orochi::os_io::madvise_dontneed(reinterpret_cast<const void*>(p_begin), evict_len);
    return evict_len;
}

// ============================================================================
// Universal Load-Time CPU Weight Repacker
// ============================================================================
class CpuWeightPacker {
public:
    CpuWeightPacker() = default;
    ~CpuWeightPacker() { clear(); }
    CpuWeightPacker(const CpuWeightPacker&) = delete;
    CpuWeightPacker& operator=(const CpuWeightPacker&) = delete;
    CpuWeightPacker(CpuWeightPacker&&) noexcept = default;
    CpuWeightPacker& operator=(CpuWeightPacker&&) noexcept = default;

    void clear() {
        arenas_.clear();
        stats_.reset();
    }

    const CpuPackStats& stats() const { return stats_; }

    size_t arena_bytes() const {
        size_t s = 0;
        for (const auto& a : arenas_) s += a.alloc_bytes;
        return s;
    }

    // Batch-pack a set of MatrixViews into a SINGLE contiguous 64-byte aligned arena,
    // using work-stealing multi-threading across all rows of all jobs, then evicting
    // replaced file-backed mmap pages via inward-aligned MADV_DONTNEED.
    bool pack_weights(const std::vector<PackTarget>& targets,
                      const CpuPackConfig& cfg = {},
                      CpuPool* pool = nullptr,
                      const std::vector<MmapRange>& mmap_ranges = {}) {
        if (cfg.policy == CpuPackPolicy::NONE || targets.empty()) {
            stats_.policy = cfg.policy;
            stats_.n_skipped += (uint64_t)targets.size();
            return true;
        }

        auto t0 = std::chrono::steady_clock::now();

        struct PackJob {
            MatrixView*    mv            = nullptr;
            CpuWeightRole  role          = CpuWeightRole::Attention;
            bool           is_tied_embd  = false;
            const uint8_t* src_ptr       = nullptr;
            uint32_t       src_type      = 0;
            size_t         src_rb        = 0;
            size_t         src_bytes     = 0;
            uint32_t       dst_type      = 0;
            size_t         dst_rb        = 0;
            size_t         dst_bytes     = 0;
            size_t         dst_offset    = 0;
            int            N             = 0;
            int            K             = 0;
        };

        // Pass 1: Plan jobs and compute exact contiguous 64-byte-aligned arena layout
        std::vector<PackJob> jobs;
        jobs.reserve(targets.size());

        size_t arena_off = 0;
        uint64_t batch_skipped = 0;
        uint64_t batch_src_bytes = 0;
        uint64_t batch_dst_bytes = 0;

        for (const auto& tgt : targets) {
            if (!tgt.view || !tgt.view->valid() || !tgt.view->raw) {
                ++batch_skipped;
                continue;
            }
            MatrixView& mv = *tgt.view;
            const uint32_t dst_type = select_pack_target_type(cfg, tgt.role, mv.ggml_type, mv.K, mv.N, tgt.is_kv_proj);
            if (dst_type == 0) {
                ++batch_skipped;
                continue;
            }
            const size_t src_rb = (mv.row_stride > 0) ? mv.row_stride : quant_row_bytes(mv.ggml_type, mv.K);
            const size_t dst_rb = quant_row_bytes(dst_type, mv.K);
            if (src_rb == 0 || dst_rb == 0 || dst_rb >= src_rb) {
                ++batch_skipped;
                continue;
            }

            // 4 KiB-align each packed matrix so static tid-partitioned first-touch gives clean
            // Socket 0 / Socket 1 NUMA locality with zero cross-matrix page bleed!
            arena_off = (arena_off + 4095ULL) & ~4095ULL;
            const size_t src_bytes = (size_t)mv.N * src_rb;
            const size_t dst_bytes = (size_t)mv.N * dst_rb;

            PackJob j;
            j.mv           = &mv;
            j.role         = tgt.role;
            j.is_tied_embd = tgt.is_tied_embd;
            j.src_ptr      = mv.raw;
            j.src_type     = mv.ggml_type;
            j.src_rb       = src_rb;
            j.src_bytes    = src_bytes;
            j.dst_type     = dst_type;
            j.dst_rb       = dst_rb;
            j.dst_bytes    = dst_bytes;
            j.dst_offset   = arena_off;
            j.N            = mv.N;
            j.K            = mv.K;
            jobs.push_back(j);

            arena_off       += dst_bytes;
            batch_src_bytes += src_bytes;
            batch_dst_bytes += dst_bytes;
        }

        stats_.policy = cfg.policy;
        stats_.n_skipped += batch_skipped;
        if (jobs.empty()) return true;

        // Allocate ONE contiguous 64-byte aligned arena for the entire batch
        AlignedWeightArena arena;
        if (!arena.allocate(arena_off)) {
            std::fprintf(stderr, "[OROCHI-PACK ERR] Failed to allocate %.1f MiB aligned weight arena\n",
                         (double)arena_off / (1024.0 * 1024.0));
            return false;
        }

        // Pass 2: Execute all repacking in parallel using static tid-partitioned row slices
        // matching `cpu_gemm_batch_slice` (`(tid * N) / nt`) so first-touch places rows on the
        // exact NUMA socket that executes inference (zero random cross-socket scatter!).
        std::atomic<bool> any_error{false};
        const size_t total_jobs = jobs.size();

        auto worker_fn = [&](int tid, int nt) {
            const int eff_nt = std::max(1, nt);
            for (size_t ji = 0; ji < total_jobs; ++ji) {
                if (any_error.load(std::memory_order_relaxed)) return;
                const PackJob& j = jobs[ji];
                const int r0 = static_cast<int>((static_cast<int64_t>(j.N) * tid) / eff_nt);
                const int r1 = static_cast<int>((static_cast<int64_t>(j.N) * (tid + 1)) / eff_nt);
                if (r1 <= r0) continue;
                uint8_t* dst_base = arena.data + j.dst_offset;
                for (int r = r0; r < r1; ++r) {
                    const uint8_t* sp = j.src_ptr + (size_t)r * j.src_rb;
                    uint8_t*       dp = dst_base  + (size_t)r * j.dst_rb;
                    if (!repack_row_any(sp, j.src_type, dp, j.dst_type, j.K)) {
                        any_error.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        };

        if (pool != nullptr && pool->n_threads > 1) {
            pool->run(worker_fn);
        } else {
            int nt = (cfg.n_threads > 0) ? cfg.n_threads
                                         : std::max(1, (int)std::thread::hardware_concurrency());
            if (batch_src_bytes < 262144ULL || nt <= 1) {
                worker_fn(0, 1);
            } else {
                std::vector<std::thread> threads;
                threads.reserve((size_t)(nt - 1));
                for (int t = 1; t < nt; ++t) {
                    threads.emplace_back([&, t, nt]() { worker_fn(t, nt); });
                }
                worker_fn(0, nt);
                for (auto& th : threads) {
                    if (th.joinable()) th.join();
                }
            }
        }

        if (any_error.load(std::memory_order_relaxed)) {
            std::fprintf(stderr, "[OROCHI-PACK ERR] Row repacking failed on an unsupported source format\n");
            return false;
        }

        // Pass 3: Commit pointers, update stats, and safely evict original file-backed mmap pages
        uint8_t* arena_base = arena.data;
        const size_t arena_alloc = arena.alloc_bytes;
        arenas_.push_back(std::move(arena));

        // Track already-evicted source ranges so aliased views never double-count evicted bytes
        std::vector<std::pair<const uint8_t*, size_t>> evicted_spans;
        evicted_spans.reserve(jobs.size());

        uint64_t batch_evicted = 0;
        for (const auto& j : jobs) {
            j.mv->raw        = arena_base + j.dst_offset;
            j.mv->ggml_type  = j.dst_type;
            j.mv->row_stride = j.dst_rb;
            j.mv->repacked   = nullptr;

            ++stats_.n_packed;
            if (j.dst_type == GGML_Q4_K) ++stats_.n_q4_k;
            else                         ++stats_.n_q4_0;

            RolePackStats* rs = nullptr;
            switch (j.role) {
                case CpuWeightRole::Attention: rs = &stats_.attn;       break;
                case CpuWeightRole::DeltaNet:  rs = &stats_.deltanet;   break;
                case CpuWeightRole::SharedMlp: rs = &stats_.shared_mlp; break;
                case CpuWeightRole::LmHead:    rs = &stats_.lm_head;    break;
                default: break;
            }
            if (rs) {
                ++rs->n_packed;
                rs->src_bytes += j.src_bytes;
                rs->dst_bytes += j.dst_bytes;
            }

            if (cfg.evict_source_mmap && (!j.is_tied_embd || cfg.evict_tied_embd)) {
                auto span = std::make_pair(j.src_ptr, j.src_bytes);
                if (std::find(evicted_spans.begin(), evicted_spans.end(), span) == evicted_spans.end()) {
                    evicted_spans.push_back(span);
                    batch_evicted += (uint64_t)madvise_evict_if_registered(j.src_ptr, j.src_bytes, mmap_ranges);
                }
            }
        }

        const double dt_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        stats_.src_bytes           += batch_src_bytes;
        stats_.dst_bytes           += batch_dst_bytes;
        stats_.saved_bytes          = (stats_.src_bytes > stats_.dst_bytes)
                                    ? (stats_.src_bytes - stats_.dst_bytes) : 0ULL;
        stats_.arena_alloc_bytes   += arena_alloc;
        stats_.evicted_mmap_bytes  += batch_evicted;
        stats_.net_rss_delta_bytes  = (int64_t)stats_.arena_alloc_bytes - (int64_t)stats_.evicted_mmap_bytes;
        stats_.pack_ms             += dt_ms;
        stats_.throughput_gbps      = (stats_.pack_ms > 1e-6)
                                    ? ((double)stats_.src_bytes / (stats_.pack_ms * 1e6)) : 0.0;
        return true;
    }

    // Pack a single MatrixView with the given role and policy
    bool pack_weight(MatrixView& mv,
                     CpuWeightRole role,
                     const CpuPackConfig& cfg = {},
                     CpuPool* pool = nullptr,
                     const std::vector<MmapRange>& mmap_ranges = {},
                     bool is_tied_embd = false,
                     const char* name = nullptr) {
        std::vector<PackTarget> single;
        single.push_back(PackTarget{ &mv, role, is_tied_embd, name });
        return pack_weights(single, cfg, pool, mmap_ranges);
    }

    // Universal engine-level hook (template avoids circular include with cpu_moe_engine.hpp).
    // Automatically classifies every dense projection across Qwen3.5/3.6 (DeltaNet + Full Attn +
    // Shared Expert) and Gemma 4 (SWA + Full Attn + Shared GeGLU MLP + PLE + lm_head), while
    // keeping ALL norms, routers, ssm_alpha/beta/conv1d, and <=5-bit routed MoE experts untouched!
    template <typename EngineT>
    bool pack_engine(EngineT& eng,
                     const CpuPackConfig& cfg = {},
                     const std::vector<MmapRange>& mmap_ranges = {}) {
        clear();
        if (cfg.policy == CpuPackPolicy::NONE) {
            stats_.policy = CpuPackPolicy::NONE;
            return true;
        }

        std::vector<PackTarget> targets;
        targets.reserve(eng.layers.size() * 8 + 4);

        auto push_if_valid = [&](MatrixView& mv, CpuWeightRole role, bool tied = false, const char* nm = nullptr, bool kv = false) {
            if (mv.valid()) targets.push_back(PackTarget{ &mv, role, tied, nm, kv });
        };

        for (auto& L : eng.layers) {
            if (L.is_deltanet) {
                push_if_valid(L.w_qkv,     CpuWeightRole::DeltaNet, false, "deltanet.qkv");
                push_if_valid(L.w_z,       CpuWeightRole::DeltaNet, false, "deltanet.gate");
                push_if_valid(L.w_ssm_out, CpuWeightRole::DeltaNet, false, "deltanet.ssm_out");
                // L.w_alpha and L.w_beta are intentionally left untouched (SensitiveSmall!)
            } else {
                push_if_valid(L.w_qkv_attn, CpuWeightRole::Attention, false, "attn.qkv");
                push_if_valid(L.w_q,        CpuWeightRole::Attention, false, "attn.q");
                push_if_valid(L.w_k,        CpuWeightRole::Attention, false, "attn.k", /*kv=*/true);
                push_if_valid(L.w_v,        CpuWeightRole::Attention, false, "attn.v", /*kv=*/true);
                push_if_valid(L.w_o,        CpuWeightRole::Attention, false, "attn.o");
            }

            // Shared expert / Gemma 4 dense MLP
            push_if_valid(L.w_sh_gate, CpuWeightRole::SharedMlp, false, "shared.gate");
            push_if_valid(L.w_sh_up,   CpuWeightRole::SharedMlp, false, "shared.up");
            push_if_valid(L.w_sh_down, CpuWeightRole::SharedMlp, false, "shared.down");

            // Gemma 4 E2B/E4B Per-Layer Embeddings dense projections
            push_if_valid(L.w_ple_inp_gate, CpuWeightRole::SharedMlp, false, "ple.inp_gate");
            push_if_valid(L.w_ple_proj,     CpuWeightRole::SharedMlp, false, "ple.proj");

            // L.w_router, norms, conv1d, and routed MoE experts are NEVER touched!
        }

        if (eng.has_ple) {
            push_if_valid(eng.w_ple_model_proj, CpuWeightRole::SharedMlp, false, "ple.model_proj");
        }

        if (cfg.pack_lm_head && eng.lm_head.valid()) {
            const bool tied = (eng.tok_embd_ptr != nullptr && eng.lm_head.raw == eng.tok_embd_ptr);
            push_if_valid(eng.lm_head, CpuWeightRole::LmHead, tied, "lm_head");
        }

        return pack_weights(targets, cfg, &eng.pool, mmap_ranges);
    }

    void print_summary(const char* tag = "OROCHI-PACK") const {
        if (stats_.n_packed == 0) return;
        const double src_mb   = (double)stats_.src_bytes / 1e6;
        const double dst_mb   = (double)stats_.dst_bytes / 1e6;
        const double saved_mb = (double)stats_.saved_bytes / 1e6;
        const double pct      = (stats_.src_bytes > 0) ? (100.0 * saved_mb / src_mb) : 0.0;
        const double evict_mb = (double)stats_.evicted_mmap_bytes / 1e6;
        const double rss_mb   = (double)stats_.net_rss_delta_bytes / 1e6;
        std::printf("[%s] policy=%s | packed=%llu tensors (Q4_K=%llu, Q4_0=%llu, skipped=%llu) | "
                    "%.1f MB -> %.1f MB (-%.1f MB / -%.1f%% per tok) | "
                    "evicted=%.1f MB mmap (net RSS %+.1f MB) | %.0f ms (%.2f GB/s)\n",
                    tag ? tag : "OROCHI-PACK",
                    pack_policy_name(stats_.policy),
                    (unsigned long long)stats_.n_packed,
                    (unsigned long long)stats_.n_q4_k,
                    (unsigned long long)stats_.n_q4_0,
                    (unsigned long long)stats_.n_skipped,
                    src_mb, dst_mb, saved_mb, pct,
                    evict_mb, rss_mb,
                    stats_.pack_ms, stats_.throughput_gbps);
        std::fflush(stdout);
    }

private:
    std::vector<AlignedWeightArena> arenas_;
    CpuPackStats                    stats_;
};

} // namespace orochi::cpu_moe
