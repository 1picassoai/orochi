#pragma once
// cpu_moe_kernels.hpp — Pure-CPU Zero-Vulkan High-Throughput SIMD Kernels for Sparse-MoE Inference (OROCHI-CPU)
//
// Targets:
//   - x86_64 consumer DDR5 CPUs (AVX-512 VNNI runtime dispatch + AVX2/FMA/F16C)
//   - Apple Silicon / ARM64 (NEON + SDOT vdotq_s32 + 4-way vpaddq_s32 reduction)
//   - Portable scalar fallback for any architecture
//
// Key Performance Architecture:
//   - Input activations quantized ONCE per token/batch into ActQ8 (int8_t in [-127, 127] + block scales + sums)
//   - True integer SIMD dot products across Q4_K, Q4_0, Q5_K, Q6_K, Q8_0 (zero float32-per-nibble dequant!)
//   - Weight-reuse batched kernels (`dot1xB`, `dot4x1`, `dot4xB_repacked_tile`): unpack each weight block ONCE
//     into SIMD registers and dot against ALL B tokens (K = 1..8) while registers stay hot!
//   - Vectorized 4-subblock horizontal reduction (`vpaddq_s32` / `_mm256_hadd_epi32`) eliminates cross-lane stalls
//   - 4-row simultaneous GEMV (`dot4x1`) reads ActQ8 ONCE across 4 rows for maximum memory-level parallelism
//   - Zero-alloc, deterministic ascending-expert-ID `cpu_moe_experts_batched` (0-ULP bit-exact K=1 vs K=6!)

#include "cpu_pool.hpp"
#include "iq_quant.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define OROCHI_ARCH_X86 1
#define OROCHI_PREFETCH(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define OROCHI_ARCH_ARM64 1
#define OROCHI_PREFETCH(p) __builtin_prefetch((p), 0, 3)
#else
#define OROCHI_PREFETCH(p) ((void)(p))
#endif

namespace orochi::cpu_moe {

using orochi::dsv41::GGML_F32;
using orochi::dsv41::GGML_F16;
using orochi::dsv41::GGML_Q4_0_GPU;
using orochi::dsv41::GGML_Q5_0;
using orochi::dsv41::GGML_Q8_0;
using orochi::dsv41::GGML_Q2_K;
using orochi::dsv41::GGML_Q3_K;
using orochi::dsv41::GGML_Q4_K;
using orochi::dsv41::GGML_Q5_K;
using orochi::dsv41::GGML_Q6_K;
using orochi::dsv41::GGML_IQ4_NL;
using orochi::dsv41::GGML_IQ4_XS;
using orochi::dsv41::GGML_BF16;
using orochi::dsv41::kvalues_iq4nl;
using orochi::dsv41::fp16_to_f32_fast;
using orochi::dsv41::bf16_to_f32_fast;
using orochi::dsv41::get_scale_min_k4;
using orochi::dsv41::rd_u16;
using orochi::dsv41::rd_u32;

static constexpr uint32_t GGML_Q4_0 = 2;  // Standard GGML Q4_0: 18 bytes / 32 weights
static constexpr uint32_t GGML_Q4_1 = 3;  // Standard GGML Q4_1: 20 bytes / 32 weights
static constexpr uint32_t GGML_Q5_1 = 7;  // Standard GGML Q5_1: 24 bytes / 32 weights (Gemma 4 UD-Q4_K_M experts!)
static constexpr uint32_t GGML_I8   = 24; // 8-bit signed integer tensor
static constexpr uint32_t GGML_I16  = 25; // 16-bit signed integer tensor
static constexpr uint32_t GGML_I32  = 26; // 32-bit signed integer tensor (EAGLE-3 d2t vocab delta table!)
static constexpr uint32_t GGML_I64  = 27; // 64-bit signed integer tensor
static constexpr uint32_t GGML_F64  = 28; // 64-bit IEEE float tensor

static inline float fp16_to_f32_simd(uint16_t h) {
#if defined(OROCHI_ARCH_X86) && defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return fp16_to_f32_fast(h);
#endif
}

// Branchless unpack of all 8 6-bit scales & mins from a Q4_K / Q5_K 12-byte header
static inline void unpack_scales_mins_k4(const uint8_t* __restrict__ sc_p,
                                         uint8_t sc[8], uint8_t mn[8]) {
    sc[0] = (uint8_t)(sc_p[0] & 63u);
    sc[1] = (uint8_t)(sc_p[1] & 63u);
    sc[2] = (uint8_t)(sc_p[2] & 63u);
    sc[3] = (uint8_t)(sc_p[3] & 63u);
    mn[0] = (uint8_t)(sc_p[4] & 63u);
    mn[1] = (uint8_t)(sc_p[5] & 63u);
    mn[2] = (uint8_t)(sc_p[6] & 63u);
    mn[3] = (uint8_t)(sc_p[7] & 63u);
    sc[4] = (uint8_t)((sc_p[8]  & 0x0Fu) | ((sc_p[0] >> 6) << 4));
    sc[5] = (uint8_t)((sc_p[9]  & 0x0Fu) | ((sc_p[1] >> 6) << 4));
    sc[6] = (uint8_t)((sc_p[10] & 0x0Fu) | ((sc_p[2] >> 6) << 4));
    sc[7] = (uint8_t)((sc_p[11] & 0x0Fu) | ((sc_p[3] >> 6) << 4));
    mn[4] = (uint8_t)((sc_p[8]  >> 4)    | ((sc_p[4] >> 6) << 4));
    mn[5] = (uint8_t)((sc_p[9]  >> 4)    | ((sc_p[5] >> 6) << 4));
    mn[6] = (uint8_t)((sc_p[10] >> 4)    | ((sc_p[6] >> 6) << 4));
    mn[7] = (uint8_t)((sc_p[11] >> 4)    | ((sc_p[7] >> 6) << 4));
}

// Unsigned (+128 biased) IQ4_NL/IQ4_XS 16-entry LUT for exact 32-bit AVX-512 VNNI vpdpbusd (zero saturation!)
alignas(64) static constexpr uint8_t kvalues_iq4nl_u8[16] = {
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
};

// Branchless unpack of all 8 signed 6-bit sub-block scales (ls - 32 in [-32, +31]) for GGML_IQ4_XS
static inline void unpack_scales_iq4_xs(const uint8_t* __restrict__ bp, int8_t sc[8]) {
    const uint16_t sh = rd_u16(bp + 2);
    const uint8_t* sl = bp + 4;
    sc[0] = (int8_t)((int)((sl[0] & 0x0Fu) | (((sh >>  0) & 3u) << 4)) - 32);
    sc[1] = (int8_t)((int)((sl[0] >> 4)    | (((sh >>  2) & 3u) << 4)) - 32);
    sc[2] = (int8_t)((int)((sl[1] & 0x0Fu) | (((sh >>  4) & 3u) << 4)) - 32);
    sc[3] = (int8_t)((int)((sl[1] >> 4)    | (((sh >>  6) & 3u) << 4)) - 32);
    sc[4] = (int8_t)((int)((sl[2] & 0x0Fu) | (((sh >>  8) & 3u) << 4)) - 32);
    sc[5] = (int8_t)((int)((sl[2] >> 4)    | (((sh >> 10) & 3u) << 4)) - 32);
    sc[6] = (int8_t)((int)((sl[3] & 0x0Fu) | (((sh >> 12) & 3u) << 4)) - 32);
    sc[7] = (int8_t)((int)((sl[3] >> 4)    | (((sh >> 14) & 3u) << 4)) - 32);
}

// ============================================================================
// Runtime SIMD ISA Dispatch Helpers
// ============================================================================
static inline bool cpu_has_avx512_vnni() {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    static const bool v = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512vnni");
    }();
    return v;
#else
    return false;
#endif
}

static inline bool cpu_has_avx2_fma() {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    static const bool v = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return v;
#else
    return false;
#endif
}

static inline const char* cpu_isa_name() {
#if defined(OROCHI_ARCH_X86)
    if (cpu_has_avx512_vnni()) return "x86_64 AVX-512 VNNI";
    if (cpu_has_avx2_fma())    return "x86_64 AVX2+FMA";
    return "x86_64 Scalar";
#elif defined(OROCHI_ARCH_ARM64)
#if defined(__ARM_FEATURE_DOTPROD)
    return "ARM64 NEON+SDOT";
#else
    return "ARM64 NEON";
#endif
#else
    return "Portable Scalar";
#endif
}

// GGML block geometry (includes standard Q4_0=18B, Q4_1=20B, Q5_0=22B, Q5_1=24B / 32 elems, and I8/I16/I32/I64/F64)
static inline int quant_block_elems(uint32_t t) {
    if (t == GGML_Q4_0 || t == GGML_Q4_1 || t == GGML_Q5_0 || t == GGML_Q5_1) return 32;
    if (t == GGML_I8 || t == GGML_I16 || t == GGML_I32 || t == GGML_I64 || t == GGML_F64) return 1;
    return orochi::dsv41::block_elems(t);
}

static inline size_t quant_block_bytes(uint32_t t) {
    if (t == GGML_Q4_0) return 18;
    if (t == GGML_Q4_1) return 20;
    if (t == GGML_Q5_0) return 22;
    if (t == GGML_Q5_1) return 24;
    if (t == GGML_I8)   return 1;
    if (t == GGML_I16)  return 2;
    if (t == GGML_I32)  return 4;
    if (t == GGML_I64 || t == GGML_F64) return 8;
    return orochi::dsv41::block_bytes(t);
}

static inline size_t quant_row_bytes(uint32_t t, int64_t K) {
    int bs = quant_block_elems(t);
    size_t bb = quant_block_bytes(t);
    if (bs <= 0 || bb == 0) return 0;
    return (size_t)((K + bs - 1) / bs) * bb;
}

static inline bool dequant_row_any(const uint8_t* src, uint32_t t, int K, float* dst) {
    if (t == GGML_Q4_0) {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 18;
            float d = fp16_to_f32_simd(rd_u16(bp));
            const uint8_t* qs = bp + 2;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                y[j]      = (float)((int)(qs[j] & 0x0F) - 8) * d;
                y[j + 16] = (float)((int)(qs[j] >> 4)   - 8) * d;
            }
        }
        return true;
    }
    if (t == GGML_Q4_1) {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 20;
            float d = fp16_to_f32_simd(rd_u16(bp));
            float m = fp16_to_f32_simd(rd_u16(bp + 2));
            const uint8_t* qs = bp + 4;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                y[j]      = (float)(qs[j] & 0x0F) * d + m;
                y[j + 16] = (float)(qs[j] >> 4)   * d + m;
            }
        }
        return true;
    }
    if (t == GGML_Q5_0) {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 22;
            float d = fp16_to_f32_simd(rd_u16(bp));
            uint32_t qh = rd_u32(bp + 2);
            const uint8_t* qs = bp + 6;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                uint32_t xh_0 = ((qh >> j) << 4) & 0x10u;
                uint32_t xh_1 = (qh >> (j + 12)) & 0x10u;
                y[j]      = (float)((int)((qs[j] & 0x0Fu) | xh_0) - 16) * d;
                y[j + 16] = (float)((int)((qs[j] >> 4)    | xh_1) - 16) * d;
            }
        }
        return true;
    }
    if (t == GGML_Q5_1) {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 24;
            float d = fp16_to_f32_simd(rd_u16(bp));
            float m = fp16_to_f32_simd(rd_u16(bp + 2));
            uint32_t qh = rd_u32(bp + 4);
            const uint8_t* qs = bp + 8;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                uint32_t xh_0 = ((qh >> j) << 4) & 0x10u;
                uint32_t xh_1 = (qh >> (j + 12)) & 0x10u;
                y[j]      = (float)((qs[j] & 0x0Fu) | xh_0) * d + m;
                y[j + 16] = (float)((qs[j] >> 4)    | xh_1) * d + m;
            }
        }
        return true;
    }
    return orochi::dsv41::dequant_row(src, t, K, dst);
}

static inline uint16_t f32_to_fp16_bits(float v) {
#if defined(OROCHI_ARCH_X86) && defined(__F16C__)
    return _cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT);
#else
    uint32_t x;
    std::memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t rounded = mant + 0x1000u;
    if (rounded >= 0x800000u) {
        rounded = 0;
        ++exp;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
#endif
}

// Fast standard GGML Q4_0 row quantizer (18 bytes / 32 elems) — used for optional draft lm_head compression
static inline void quantize_row_q4_0(const float* __restrict__ src, int K, uint8_t* __restrict__ dst) {
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + (size_t)b * 32ULL;
        uint8_t* bp = dst + (size_t)b * 18ULL;
        float amax = 0.0f, vmax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float av = std::fabs(x[j]);
            if (av > amax) { amax = av; vmax = x[j]; }
        }
        const float d  = vmax / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        const uint16_t dh = f32_to_fp16_bits(d);
        std::memcpy(bp, &dh, 2);
        uint8_t* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
            int q0 = (int)(x[j]      * id + 8.5f);
            int q1 = (int)(x[j + 16] * id + 8.5f);
            q0 = std::max(0, std::min(15, q0));
            q1 = std::max(0, std::min(15, q1));
            qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

// Fast standard GGML Q2_K row quantizer (84 bytes / 256 elems) — 2.5x smaller than Q6_K for ultra-fast draft lm_head!
static inline void quantize_row_q2_k(const float* __restrict__ src, int K, uint8_t* __restrict__ dst) {
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + (size_t)b * 256ULL;
        uint8_t* bp = dst + (size_t)b * 84ULL;
        uint8_t* scales = bp;
        uint8_t* qs = bp + 16;
        std::memset(qs, 0, 64);

        float sc_f[16], mn_f[16];
        float max_sc = 0.0f, max_mn = 0.0f;
        for (int s = 0; s < 16; ++s) {
            const float* xs = x + s * 16;
            float lo = xs[0], hi = xs[0];
            for (int l = 1; l < 16; ++l) {
                if (xs[l] < lo) lo = xs[l];
                if (xs[l] > hi) hi = xs[l];
            }
            float m = (lo < 0.0f) ? -lo : 0.0f;
            float span = hi + m;
            float sc = span * (1.0f / 3.0f);
            sc_f[s] = sc;
            mn_f[s] = m;
            if (sc > max_sc) max_sc = sc;
            if (m  > max_mn) max_mn = m;
        }

        const float d    = max_sc * (1.0f / 15.0f);
        const float dmin = max_mn * (1.0f / 15.0f);
        const uint16_t dh  = f32_to_fp16_bits(d);
        const uint16_t dmh = f32_to_fp16_bits(dmin);
        std::memcpy(bp + 80, &dh, 2);
        std::memcpy(bp + 82, &dmh, 2);
        const float df    = fp16_to_f32_simd(dh);
        const float dminf = fp16_to_f32_simd(dmh);
        const float inv_d    = (df    > 1e-12f) ? (1.0f / df)    : 0.0f;
        const float inv_dmin = (dminf > 1e-12f) ? (1.0f / dminf) : 0.0f;

        uint8_t isc[16], imn[16];
        for (int s = 0; s < 16; ++s) {
            int ls = std::max(0, std::min(15, (int)std::lrintf(sc_f[s] * inv_d)));
            int lm = std::max(0, std::min(15, (int)std::lrintf(mn_f[s] * inv_dmin)));
            isc[s] = (uint8_t)ls;
            imn[s] = (uint8_t)lm;
            scales[s] = (uint8_t)(ls | (lm << 4));
        }

        int is = 0;
        for (int h = 0; h < 2; ++h) {
            uint8_t* q = qs + h * 32;
            const float* xh = x + h * 128;
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const float dl0 = df * (float)isc[is], ml0 = dminf * (float)imn[is];
                const float id0 = (dl0 > 1e-12f) ? (1.0f / dl0) : 0.0f;
                const float* xp0 = xh + j * 32;
                for (int l = 0; l < 16; ++l) {
                    int qv = std::max(0, std::min(3, (int)std::lrintf((xp0[l] + ml0) * id0)));
                    q[l] |= (uint8_t)(qv << shift);
                }
                ++is;
                const float dl1 = df * (float)isc[is], ml1 = dminf * (float)imn[is];
                const float id1 = (dl1 > 1e-12f) ? (1.0f / dl1) : 0.0f;
                const float* xp1 = xp0 + 16;
                for (int l = 0; l < 16; ++l) {
                    int qv = std::max(0, std::min(3, (int)std::lrintf((xp1[l] + ml1) * id1)));
                    q[l + 16] |= (uint8_t)(qv << shift);
                }
                ++is;
                shift += 2;
            }
        }
    }
}

// ============================================================================
// Activations: Fast Vectorized SiLU & Exact Tanh-Approx GeLU (Gemma 4 / Qwen3.6)
// Exact identity: 0.5 * x * (1 + tanh(z)) == x / (1 + exp(-2 * z))
// Uses identical Cody-Waite + degree-5 Horner expf across Scalar/NEON/AVX2/AVX-512
// -> < 5e-7 max error vs std::tanh/std::exp AND 0-ULP bit-exact SIMD vs scalar!
// ============================================================================
static inline bool cpu_has_avx512f() {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    static const bool v = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f");
    }();
    return v;
#else
    return false;
#endif
}

static inline float fast_exp_clamped_f32(float t) {
    constexpr float kMinX   = -87.0f;
    constexpr float kMaxX   =  87.0f;
    constexpr float kInvLn2 =  1.4426950408889634f;
    constexpr float kLn2Hi  =  0.693145751953125f;
    constexpr float kLn2Lo  =  1.428606765330187e-6f;
    t = (t < kMinX) ? kMinX : ((t > kMaxX) ? kMaxX : t);
    float n = std::rint(t * kInvLn2);
#if defined(__FMA__) || defined(OROCHI_ARCH_ARM64)
    float r = std::fmaf(-n, kLn2Hi, t);
    r = std::fmaf(-n, kLn2Lo, r);
    float p = 0.00833333377f;
    p = std::fmaf(p, r, 0.0416666679f);
    p = std::fmaf(p, r, 0.166666672f);
    p = std::fmaf(p, r, 0.5f);
    p = std::fmaf(p, r, 1.0f);
    p = std::fmaf(p, r, 1.0f);
#else
    float r = t - n * kLn2Hi;
    r = r - n * kLn2Lo;
    float p = 0.00833333377f;
    p = p * r + 0.0416666679f;
    p = p * r + 0.166666672f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
#endif
    uint32_t bits = (uint32_t)((int32_t)n + 127) << 23;
    float sc;
    std::memcpy(&sc, &bits, 4);
    return p * sc;
}

static inline float act_silu(float x) {
    return x / (1.0f + fast_exp_clamped_f32(-x));
}

static inline float act_gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff       = 0.044715f;
#if defined(__FMA__) || defined(OROCHI_ARCH_ARM64)
    float z = kSqrt2OverPi * std::fmaf(kCoeff * (x * x), x, x);
#else
    float z = kSqrt2OverPi * ((kCoeff * (x * x)) * x + x);
#endif
    return x / (1.0f + fast_exp_clamped_f32(-2.0f * z));
}

static inline float act_fn(float x, bool use_gelu) {
    return use_gelu ? act_gelu_tanh(x) : act_silu(x);
}

#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), always_inline))
static inline __m512 fast_exp_clamped_avx512(__m512 t) {
    const __m512 vmin    = _mm512_set1_ps(-87.0f);
    const __m512 vmax    = _mm512_set1_ps( 87.0f);
    const __m512 inv_ln2 = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi  = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo  = _mm512_set1_ps(1.428606765330187e-6f);
    t = _mm512_min_ps(_mm512_max_ps(t, vmin), vmax);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(t, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, ln2_hi, t);
    r = _mm512_fnmadd_ps(n, ln2_lo, r);
    __m512 p = _mm512_set1_ps(0.00833333377f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0416666679f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.166666672f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    __m512i ni = _mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127));
    __m512 sc  = _mm512_castsi512_ps(_mm512_slli_epi32(ni, 23));
    return _mm512_mul_ps(p, sc);
}

__attribute__((target("avx512f"), noinline))
static void vec_silu_mul_avx512(float* __restrict__ g, const float* __restrict__ u, int n) {
    const __m512  v1       = _mm512_set1_ps(1.0f);
    const __m512i sign_bit = _mm512_set1_epi32((int)0x80000000u);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 x  = _mm512_loadu_ps(g + i);
        __m512 y  = _mm512_loadu_ps(u + i);
        __m512 nx = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(x), sign_bit));
        __m512 e  = fast_exp_clamped_avx512(nx);
        __m512 a  = _mm512_div_ps(x, _mm512_add_ps(v1, e));
        _mm512_storeu_ps(g + i, _mm512_mul_ps(a, y));
    }
    for (; i < n; ++i) g[i] = act_silu(g[i]) * u[i];
}

__attribute__((target("avx512f"), noinline))
static void vec_geglu_avx512(float* __restrict__ g, const float* __restrict__ u, int n) {
    const __m512 v1    = _mm512_set1_ps(1.0f);
    const __m512 vn2   = _mm512_set1_ps(-2.0f);
    const __m512 vsqrt = _mm512_set1_ps(0.7978845608028654f);
    const __m512 vc    = _mm512_set1_ps(0.044715f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 x  = _mm512_loadu_ps(g + i);
        __m512 y  = _mm512_loadu_ps(u + i);
        __m512 x2 = _mm512_mul_ps(x, x);
        __m512 z  = _mm512_mul_ps(vsqrt, _mm512_fmadd_ps(_mm512_mul_ps(vc, x2), x, x));
        __m512 e  = fast_exp_clamped_avx512(_mm512_mul_ps(vn2, z));
        __m512 a  = _mm512_div_ps(x, _mm512_add_ps(v1, e));
        _mm512_storeu_ps(g + i, _mm512_mul_ps(a, y));
    }
    for (; i < n; ++i) g[i] = act_gelu_tanh(g[i]) * u[i];
}
#endif

#if defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__FMA__)
static inline __m256 fast_exp_clamped_avx2(__m256 t) {
    const __m256 vmin    = _mm256_set1_ps(-87.0f);
    const __m256 vmax    = _mm256_set1_ps( 87.0f);
    const __m256 inv_ln2 = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi  = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo  = _mm256_set1_ps(1.428606765330187e-6f);
    t = _mm256_min_ps(_mm256_max_ps(t, vmin), vmax);
    __m256 n = _mm256_round_ps(_mm256_mul_ps(t, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, ln2_hi, t);
    r = _mm256_fnmadd_ps(n, ln2_lo, r);
    __m256 p = _mm256_set1_ps(0.00833333377f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.0416666679f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.166666672f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    __m256 sc  = _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23));
    return _mm256_mul_ps(p, sc);
}
#endif

#if defined(OROCHI_ARCH_ARM64)
static inline float32x4_t fast_exp_clamped_neon(float32x4_t t) {
    const float32x4_t vmin    = vdupq_n_f32(-87.0f);
    const float32x4_t vmax    = vdupq_n_f32( 87.0f);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo  = vdupq_n_f32(1.428606765330187e-6f);
    t = vminq_f32(vmaxq_f32(t, vmin), vmax);
    float32x4_t n = vrndnq_f32(vmulq_f32(t, inv_ln2));
    float32x4_t r = vfmsq_f32(t, n, ln2_hi);
    r = vfmsq_f32(r, n, ln2_lo);
    float32x4_t p = vdupq_n_f32(0.00833333377f);
    p = vfmaq_f32(vdupq_n_f32(0.0416666679f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.166666672f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),          p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),          p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),          p, r);
    int32x4_t ni  = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
    float32x4_t sc = vreinterpretq_f32_s32(vshlq_n_s32(ni, 23));
    return vmulq_f32(p, sc);
}
#endif

static inline void vec_silu_mul_inplace(float* __restrict__ g, const float* __restrict__ u, int n) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (n >= 16 && cpu_has_avx512f()) { vec_silu_mul_avx512(g, u, n); return; }
#endif
    int i = 0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__FMA__)
    const __m256 v1   = _mm256_set1_ps(1.0f);
    const __m256 neg0 = _mm256_set1_ps(-0.0f);
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(g + i);
        __m256 y = _mm256_loadu_ps(u + i);
        __m256 e = fast_exp_clamped_avx2(_mm256_xor_ps(x, neg0));
        __m256 a = _mm256_div_ps(x, _mm256_add_ps(v1, e));
        _mm256_storeu_ps(g + i, _mm256_mul_ps(a, y));
    }
#elif defined(OROCHI_ARCH_ARM64)
    const float32x4_t v1 = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vld1q_f32(g + i);
        float32x4_t y = vld1q_f32(u + i);
        float32x4_t e = fast_exp_clamped_neon(vnegq_f32(x));
        float32x4_t a = vdivq_f32(x, vaddq_f32(v1, e));
        vst1q_f32(g + i, vmulq_f32(a, y));
    }
#endif
    for (; i < n; ++i) g[i] = act_silu(g[i]) * u[i];
}

static inline void vec_geglu_inplace(float* __restrict__ g, const float* __restrict__ u, int n) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (n >= 16 && cpu_has_avx512f()) { vec_geglu_avx512(g, u, n); return; }
#endif
    int i = 0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__FMA__)
    const __m256 v1    = _mm256_set1_ps(1.0f);
    const __m256 vn2   = _mm256_set1_ps(-2.0f);
    const __m256 vsqrt = _mm256_set1_ps(0.7978845608028654f);
    const __m256 vc    = _mm256_set1_ps(0.044715f);
    for (; i + 8 <= n; i += 8) {
        __m256 x  = _mm256_loadu_ps(g + i);
        __m256 y  = _mm256_loadu_ps(u + i);
        __m256 x2 = _mm256_mul_ps(x, x);
        __m256 z  = _mm256_mul_ps(vsqrt, _mm256_fmadd_ps(_mm256_mul_ps(vc, x2), x, x));
        __m256 e  = fast_exp_clamped_avx2(_mm256_mul_ps(vn2, z));
        __m256 a  = _mm256_div_ps(x, _mm256_add_ps(v1, e));
        _mm256_storeu_ps(g + i, _mm256_mul_ps(a, y));
    }
#elif defined(OROCHI_ARCH_ARM64)
    const float32x4_t v1    = vdupq_n_f32(1.0f);
    const float32x4_t vn2   = vdupq_n_f32(-2.0f);
    const float32x4_t vsqrt = vdupq_n_f32(0.7978845608028654f);
    const float32x4_t vc    = vdupq_n_f32(0.044715f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t x  = vld1q_f32(g + i);
        float32x4_t y  = vld1q_f32(u + i);
        float32x4_t x2 = vmulq_f32(x, x);
        float32x4_t z  = vmulq_f32(vsqrt, vfmaq_f32(x, vmulq_f32(vc, x2), x));
        float32x4_t e  = fast_exp_clamped_neon(vmulq_f32(vn2, z));
        float32x4_t a  = vdivq_f32(x, vaddq_f32(v1, e));
        vst1q_f32(g + i, vmulq_f32(a, y));
    }
#endif
    for (; i < n; ++i) g[i] = act_gelu_tanh(g[i]) * u[i];
}

static inline void vec_act_mul_inplace(float* __restrict__ g, const float* __restrict__ u, int n, bool use_gelu) {
    if (use_gelu) vec_geglu_inplace(g, u, n);
    else          vec_silu_mul_inplace(g, u, n);
}

// ============================================================================
// Fast Vectorized Tanh & Logit/Attention Softcap (`cap * tanh(x / cap)`)
// Eliminates multi-millisecond scalar std::tanh bottleneck on Gemma 4 262k vocab!
// Exact identity: tanh(z) = copysign((1 - exp(-2|z|)) / (1 + exp(-2|z|)), z)
// ============================================================================
static inline float fast_tanh_f32(float z) {
    float az = std::fabs(z);
    float e  = fast_exp_clamped_f32(-2.0f * az);
    float t  = (1.0f - e) / (1.0f + e);
    return (z < 0.0f) ? -t : t;
}

#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), always_inline))
static inline __m512 softcap16_avx512(__m512 v, __m512 vcap, __m512 vn2inv,
                                      __m512 v1, __m512 v2, __m512i abs_mask, __m512i sgn_mask) {
    __m512i vi    = _mm512_castps_si512(v);
    __m512  av    = _mm512_castsi512_ps(_mm512_and_si512(vi, abs_mask));
    __m512i sgn   = _mm512_and_si512(vi, sgn_mask);
    __m512  e     = fast_exp_clamped_avx512(_mm512_mul_ps(av, vn2inv));
    __m512  denom = _mm512_add_ps(v1, e);
    // rcp14 + 1 Newton-Raphson step -> 23-bit exact (< 2e-7 err), 3-4x faster than vdivps!
    __m512  rcp   = _mm512_rcp14_ps(denom);
    rcp           = _mm512_mul_ps(rcp, _mm512_fnmadd_ps(denom, rcp, v2));
    __m512  t     = _mm512_mul_ps(_mm512_sub_ps(v1, e), rcp);
    __m512  st    = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(t), sgn));
    return _mm512_mul_ps(vcap, st);
}

__attribute__((target("avx512f"), noinline))
static void vec_softcap_avx512(float* __restrict__ x, int n, float cap) {
    const __m512  vcap     = _mm512_set1_ps(cap);
    const __m512  vn2inv   = _mm512_set1_ps(-2.0f / cap);
    const __m512  v1       = _mm512_set1_ps(1.0f);
    const __m512  v2       = _mm512_set1_ps(2.0f);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i sgn_mask = _mm512_set1_epi32((int)0x80000000u);
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512 v0  = _mm512_loadu_ps(x + i);
        __m512 v1v = _mm512_loadu_ps(x + i + 16);
        _mm512_storeu_ps(x + i,      softcap16_avx512(v0,  vcap, vn2inv, v1, v2, abs_mask, sgn_mask));
        _mm512_storeu_ps(x + i + 16, softcap16_avx512(v1v, vcap, vn2inv, v1, v2, abs_mask, sgn_mask));
    }
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(x + i, softcap16_avx512(_mm512_loadu_ps(x + i), vcap, vn2inv, v1, v2, abs_mask, sgn_mask));
    }
    const float inv_cap = 1.0f / cap;
    for (; i < n; ++i) x[i] = cap * fast_tanh_f32(x[i] * inv_cap);
}
#endif

static inline void vec_softcap_inplace(float* __restrict__ x, int n, float cap) {
    if (n <= 0 || cap <= 0.0f) return;
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (n >= 16 && cpu_has_avx512f()) { vec_softcap_avx512(x, n, cap); return; }
#endif
    int i = 0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__FMA__)
    const __m256 vcap     = _mm256_set1_ps(cap);
    const __m256 vn2inv   = _mm256_set1_ps(-2.0f / cap);
    const __m256 v1       = _mm256_set1_ps(1.0f);
    const __m256 v2       = _mm256_set1_ps(2.0f);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 sgn_mask = _mm256_set1_ps(-0.0f);
    for (; i + 8 <= n; i += 8) {
        __m256 v     = _mm256_loadu_ps(x + i);
        __m256 av    = _mm256_and_ps(v, abs_mask);
        __m256 sgn   = _mm256_and_ps(v, sgn_mask);
        __m256 e     = fast_exp_clamped_avx2(_mm256_mul_ps(av, vn2inv));
        __m256 denom = _mm256_add_ps(v1, e);
        __m256 rcp   = _mm256_rcp_ps(denom);
        rcp          = _mm256_mul_ps(rcp, _mm256_fnmadd_ps(denom, rcp, v2));
        __m256 t     = _mm256_mul_ps(_mm256_sub_ps(v1, e), rcp);
        _mm256_storeu_ps(x + i, _mm256_mul_ps(vcap, _mm256_or_ps(t, sgn)));
    }
#elif defined(OROCHI_ARCH_ARM64)
    const float32x4_t vcap   = vdupq_n_f32(cap);
    const float32x4_t vn2inv = vdupq_n_f32(-2.0f / cap);
    const float32x4_t v1     = vdupq_n_f32(1.0f);
    const uint32x4_t  sgn_m  = vdupq_n_u32(0x80000000u);
    for (; i + 4 <= n; i += 4) {
        float32x4_t v   = vld1q_f32(x + i);
        float32x4_t av  = vabsq_f32(v);
        uint32x4_t  sgn = vandq_u32(vreinterpretq_u32_f32(v), sgn_m);
        float32x4_t e   = fast_exp_clamped_neon(vmulq_f32(av, vn2inv));
        float32x4_t t   = vdivq_f32(vsubq_f32(v1, e), vaddq_f32(v1, e));
        float32x4_t st  = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(t), sgn));
        vst1q_f32(x + i, vmulq_f32(vcap, st));
    }
#endif
    const float inv_cap = 1.0f / cap;
    for (; i < n; ++i) x[i] = cap * fast_tanh_f32(x[i] * inv_cap);
}

static inline void vec_softcap_parallel(CpuPool& pool, float* __restrict__ x, int n, float cap) {
    if (n <= 0 || cap <= 0.0f) return;
    if (pool.n_threads <= 1 || n < 8192) {
        vec_softcap_inplace(x, n, cap);
        return;
    }
    pool.run([&](int tid, int nt) {
        int i0 = (int)(((int64_t)tid * n) / nt);
        int i1 = (int)(((int64_t)(tid + 1) * n) / nt);
        if (i1 > i0) vec_softcap_inplace(x + i0, i1 - i0, cap);
    });
}

// Single-barrier parallel softcap across `n_vecs` logit vectors of length `n` (eliminates K-1 barriers!).
static inline void vec_softcap_batch_parallel(CpuPool& pool, float* const* __restrict__ xs,
                                              int n_vecs, int n, float cap) {
    if (!xs || n_vecs <= 0 || n <= 0 || cap <= 0.0f) return;
    const int64_t total = (int64_t)n_vecs * (int64_t)n;
    if (pool.n_threads <= 1 || total < 8192) {
        for (int v = 0; v < n_vecs; ++v) {
            if (xs[v]) vec_softcap_inplace(xs[v], n, cap);
        }
        return;
    }
    pool.run([&](int tid, int nt) {
        int64_t cur = ((int64_t)tid * total) / nt;
        const int64_t end = ((int64_t)(tid + 1) * total) / nt;
        while (cur < end) {
            const int v = (int)(cur / n);
            const int off = (int)(cur - (int64_t)v * n);
            const int len = (int)std::min<int64_t>((int64_t)(n - off), end - cur);
            if (xs[v] && len > 0) vec_softcap_inplace(xs[v] + off, len, cap);
            cur += len;
        }
    });
}

// ============================================================================
// Unified Per-32-Element Q8 Activation Representation (ActQ8)
// Strictly clamps quantized activations to [-127, 127] so AVX2 _mm256_sign_epi8
// on Q8_0 (where w can be -128) NEVER overflows int8_t or int16_t!
// ============================================================================
struct ActQ8 {
    static constexpr int MAX_K_STACK = 8192;
    const float* x = nullptr;
    int K = 0;
    int n32 = 0;

    alignas(64) int8_t  qs_stk[MAX_K_STACK];
    alignas(64) float   d_stk[MAX_K_STACK / 32];
    alignas(64) int32_t sum32_stk[MAX_K_STACK / 32];
    alignas(64) int32_t sum16_stk[MAX_K_STACK / 16];
    alignas(64) int32_t sum16_i_stk[MAX_K_STACK / 16]; // Interleaved [s0,s2,s4,s6, s1,s3,s5,s7] per 128 elems for zero-permute Q6_K/Q3_K/Q2_K!
    alignas(64) float   fsum32_stk[MAX_K_STACK / 32];

    std::vector<int8_t>  qs_dyn;
    std::vector<float>   d_dyn;
    std::vector<int32_t> sum32_dyn;
    std::vector<int32_t> sum16_dyn;
    std::vector<int32_t> sum16_i_dyn;
    std::vector<float>   fsum32_dyn;

    int8_t*  qs      = qs_stk;
    float*   d       = d_stk;
    int32_t* sum32   = sum32_stk;
    int32_t* sum16   = sum16_stk;
    int32_t* sum16_i = sum16_i_stk;
    float*   fsum32  = fsum32_stk;

    void init_storage(const float* xp, int k) {
        x = xp;
        K = k;
        n32 = (k + 31) >> 5;
        if (k > MAX_K_STACK) {
            qs_dyn.resize((size_t)n32 * 32);
            d_dyn.resize((size_t)n32);
            sum32_dyn.resize((size_t)n32);
            sum16_dyn.resize((size_t)n32 * 2);
            sum16_i_dyn.resize((size_t)((n32 + 3) & ~3) * 2);
            fsum32_dyn.resize((size_t)n32);
            qs      = qs_dyn.data();
            d       = d_dyn.data();
            sum32   = sum32_dyn.data();
            sum16   = sum16_dyn.data();
            sum16_i = sum16_i_dyn.data();
            fsum32  = fsum32_dyn.data();
        } else {
            qs      = qs_stk;
            d       = d_stk;
            sum32   = sum32_stk;
            sum16   = sum16_stk;
            sum16_i = sum16_i_stk;
            fsum32  = fsum32_stk;
        }
    }

    // Quantize 32-elem blocks [b0, b1). Disjoint 32-elem block ranges [b0, b1) are
    // 100% data-race-free for parallel thread-sliced calls (including sum16_i!).
    void prepare_block_range(int b0, int b1) {
        if (b0 < 0) b0 = 0;
        if (b1 > n32) b1 = n32;
        if (b0 >= b1) return;
        const float* xp = x;
        const int full_b = K >> 5;
        const int b_full_end = std::min(b1, full_b);
        for (int b = b0; b < b_full_end; ++b) {
            const float* xb = xp + (size_t)(b << 5);
            int8_t*      qb = qs + (size_t)(b << 5);
            const int si_base = (b & ~3) << 1;
            const int si_k    = b & 3;
#if defined(OROCHI_ARCH_ARM64)
            float32x4_t f0 = vld1q_f32(xb +  0), f1 = vld1q_f32(xb +  4);
            float32x4_t f2 = vld1q_f32(xb +  8), f3 = vld1q_f32(xb + 12);
            float32x4_t f4 = vld1q_f32(xb + 16), f5 = vld1q_f32(xb + 20);
            float32x4_t f6 = vld1q_f32(xb + 24), f7 = vld1q_f32(xb + 28);
            float32x4_t mxa = vmaxq_f32(vmaxq_f32(vabsq_f32(f0), vabsq_f32(f1)),
                                        vmaxq_f32(vabsq_f32(f2), vabsq_f32(f3)));
            float32x4_t mxb = vmaxq_f32(vmaxq_f32(vabsq_f32(f4), vabsq_f32(f5)),
                                        vmaxq_f32(vabsq_f32(f6), vabsq_f32(f7)));
            float amax = vmaxvq_f32(vmaxq_f32(mxa, mxb));
            float sc  = amax * (1.0f / 127.0f);
            float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            d[b] = sc;
            float32x4_t vinv = vdupq_n_f32(inv);
            fsum32[b] = vaddvq_f32(vaddq_f32(vaddq_f32(vaddq_f32(f0, f1), vaddq_f32(f2, f3)),
                                             vaddq_f32(vaddq_f32(f4, f5), vaddq_f32(f6, f7))));
            const int32x4_t vmin = vdupq_n_s32(-127), vmax = vdupq_n_s32(127);
            int32x4_t q0 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(f0, vinv))));
            int32x4_t q1 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(f1, vinv))));
            int32x4_t q2 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(f2, vinv))));
            int32x4_t q3 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(f3, vinv))));
            int32x4_t q4 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(f4, vinv))));
            int32x4_t q5 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(f5, vinv))));
            int32x4_t q6 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(f6, vinv))));
            int32x4_t q7 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(f7, vinv))));
            int32_t s0 = vaddvq_s32(vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)));
            int32_t s1 = vaddvq_s32(vaddq_s32(vaddq_s32(q4, q5), vaddq_s32(q6, q7)));
            sum16[(b << 1) + 0] = s0;
            sum16[(b << 1) + 1] = s1;
            sum16_i[si_base + si_k]     = s0;
            sum16_i[si_base + 4 + si_k] = s1;
            sum32[b] = s0 + s1;
            int16x8_t p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            int16x8_t p45 = vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5));
            int16x8_t p67 = vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7));
            int8x16_t b0v = vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23));
            int8x16_t b1v = vcombine_s8(vqmovn_s16(p45), vqmovn_s16(p67));
            vst1q_s8(qb +  0, b0v);
            vst1q_s8(qb + 16, b1v);
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
            const __m256 sign_m = _mm256_set1_ps(-0.0f);
            __m256 f0 = _mm256_loadu_ps(xb +  0);
            __m256 f1 = _mm256_loadu_ps(xb +  8);
            __m256 f2 = _mm256_loadu_ps(xb + 16);
            __m256 f3 = _mm256_loadu_ps(xb + 24);
            __m256 mx = _mm256_max_ps(
                _mm256_max_ps(_mm256_andnot_ps(sign_m, f0), _mm256_andnot_ps(sign_m, f1)),
                _mm256_max_ps(_mm256_andnot_ps(sign_m, f2), _mm256_andnot_ps(sign_m, f3)));
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            float amax = _mm_cvtss_f32(m4);
            float sc  = amax * (1.0f / 127.0f);
            float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            d[b] = sc;
            __m256 fs = _mm256_add_ps(_mm256_add_ps(f0, f1), _mm256_add_ps(f2, f3));
            __m128 f4 = _mm_add_ps(_mm256_castps256_ps128(fs), _mm256_extractf128_ps(fs, 1));
            f4 = _mm_hadd_ps(f4, f4); f4 = _mm_hadd_ps(f4, f4);
            fsum32[b] = _mm_cvtss_f32(f4);
            __m256 vinv = _mm256_set1_ps(inv);
            __m256i vmin = _mm256_set1_epi32(-127), vmax = _mm256_set1_epi32(127);
            auto q8 = [&](__m256 f) {
                __m256i qi = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(f, vinv),
                                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                return _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, qi));
            };
            __m256i q0 = q8(f0), q1 = q8(f1), q2 = q8(f2), q3 = q8(f3);
            auto hsum_i32 = [](__m256i v) -> int32_t {
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
                return _mm_cvtsi128_si32(s);
            };
            int32_t s0 = hsum_i32(_mm256_add_epi32(q0, q1));
            int32_t s1 = hsum_i32(_mm256_add_epi32(q2, q3));
            sum16[(b << 1) + 0] = s0;
            sum16[(b << 1) + 1] = s1;
            sum16_i[si_base + si_k]     = s0;
            sum16_i[si_base + 4 + si_k] = s1;
            sum32[b] = s0 + s1;
            __m256i p01 = _mm256_packs_epi32(q0, q1);
            __m256i p23 = _mm256_packs_epi32(q2, q3);
            p01 = _mm256_permute4x64_epi64(p01, 0xD8);
            p23 = _mm256_permute4x64_epi64(p23, 0xD8);
            __m256i b32 = _mm256_packs_epi16(p01, p23);
            b32 = _mm256_permute4x64_epi64(b32, 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qb), b32);
#else
            float amax = 0.0f, fsum = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float v = xb[j];
                fsum += v;
                float a = std::fabs(v);
                if (a > amax) amax = a;
            }
            float sc  = amax * (1.0f / 127.0f);
            float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            d[b] = sc;
            fsum32[b] = fsum;
            int32_t s0 = 0, s1 = 0;
            for (int j = 0; j < 16; ++j) {
                int q = (int)std::lrintf(xb[j] * inv);
                q = std::max(-127, std::min(127, q));
                qb[j] = (int8_t)q; s0 += q;
            }
            for (int j = 16; j < 32; ++j) {
                int q = (int)std::lrintf(xb[j] * inv);
                q = std::max(-127, std::min(127, q));
                qb[j] = (int8_t)q; s1 += q;
            }
            sum16[(b << 1) + 0] = s0;
            sum16[(b << 1) + 1] = s1;
            sum16_i[si_base + si_k]     = s0;
            sum16_i[si_base + 4 + si_k] = s1;
            sum32[b] = s0 + s1;
#endif
        }
        // Tail block if K is not a multiple of 32 and lies within [b0, b1)
        if (full_b < n32 && b0 <= full_b && full_b < b1) {
            int rem = K - (full_b << 5);
            const float* xb = xp + (size_t)(full_b << 5);
            int8_t*      qb = qs + (size_t)(full_b << 5);
            float amax = 0.0f, fsum = 0.0f;
            for (int j = 0; j < rem; ++j) {
                fsum += xb[j];
                float a = std::fabs(xb[j]);
                if (a > amax) amax = a;
            }
            float sc  = amax * (1.0f / 127.0f);
            float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            d[full_b] = sc;
            fsum32[full_b] = fsum;
            int32_t s0 = 0, s1 = 0;
            for (int j = 0; j < 32; ++j) {
                int q = (j < rem) ? std::max(-127, std::min(127, (int)std::lrintf(xb[j] * inv))) : 0;
                qb[j] = (int8_t)q;
                if (j < 16) s0 += q; else s1 += q;
            }
            sum16[(full_b << 1) + 0] = s0;
            sum16[(full_b << 1) + 1] = s1;
            const int si_base = (full_b & ~3) << 1;
            const int si_k    = full_b & 3;
            sum16_i[si_base + si_k]     = s0;
            sum16_i[si_base + 4 + si_k] = s1;
            sum32[full_b] = s0 + s1;
        }
    }

    void prepare(const float* xp, int k) {
        init_storage(xp, k);
        prepare_block_range(0, n32);
    }
};

// ============================================================================
// Low-Level SIMD Dot-Product & 4-Way Horizontal Reduction Primitives
// ============================================================================

#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
static inline int32_t hsum256_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}
static inline float hsum256_f32(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
static inline float hsum128_f32(__m128 v) {
    v = _mm_hadd_ps(v, v);
    v = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(v);
}
// Horizontally sum 4 __m256i vectors into ONE __m128i = [sum(p0), sum(p1), sum(p2), sum(p3)]
// Uses 1-uop unpack+add (avoids 2-uop/3-cycle vphaddd bottleneck on AMD Zen 2/3/4!)
static inline __m128i hsum4x256_i32(__m256i p0, __m256i p1, __m256i p2, __m256i p3) {
    __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
    __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
    __m256i s   = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}
static inline __m256i dot32_u8_i8_vec_avx2(__m256i wu, const int8_t* xq, __m256i ones16) {
    __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
    return _mm256_madd_epi16(_mm256_maddubs_epi16(wu, x32), ones16);
}
// Exact signed i8*i8 dot over 32 elems using hoisted abs(w) + _mm256_sign_epi8 (safe because x in [-127,127]!)
static inline __m256i dot32_i8_i8_vec_avx2(__m256i wv, __m256i aw, const int8_t* xq, __m256i ones16) {
    __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
    __m256i sx = _mm256_sign_epi8(xv, wv);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
}
#endif

#if defined(OROCHI_ARCH_ARM64)
static inline int32x4_t dot16_s8_s8_vec_neon(int8x16_t w, int8x16_t x) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(vdupq_n_s32(0), w, x);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(w), vget_low_s8(x));
    int16x8_t p1 = vmull_s8(vget_high_s8(w), vget_high_s8(x));
    return vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
#endif
}
static inline int32x4_t dot32_s8_s8_vec_neon(int8x16_t w0, int8x16_t w1, const int8_t* xq) {
    int8x16_t x0 = vld1q_s8(xq +  0);
    int8x16_t x1 = vld1q_s8(xq + 16);
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, x0);
    return vdotq_s32(acc, w1, x1);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
    int16x8_t p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(x0));
    int16x8_t p2 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
    int16x8_t p3 = vmull_s8(vget_high_s8(w1), vget_high_s8(x1));
    return vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                     vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
#endif
}
static inline int32x4_t dot32_s8_s8_vec_neon_reg(int8x16_t w0, int8x16_t w1, int8x16_t x0, int8x16_t x1) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, x0);
    return vdotq_s32(acc, w1, x1);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
    int16x8_t p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(x0));
    int16x8_t p2 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
    int16x8_t p3 = vmull_s8(vget_high_s8(w1), vget_high_s8(x1));
    return vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                     vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
#endif
}
// Horizontally sum 4 int32x4_t accumulators into ONE int32x4_t = [sum(p0), sum(p1), sum(p2), sum(p3)] in 3 ops!
static inline int32x4_t hsum4x128_s32_neon(int32x4_t p0, int32x4_t p1, int32x4_t p2, int32x4_t p3) {
    return vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
}
#endif

// ============================================================================
// Runtime-Dispatched AVX-512 VNNI Kernels (compiled on x86_64 even without -mavx512vnni!)
// ============================================================================
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))

// Native-256-bit zero-512-glue hsum helpers (eliminates vinserti64x4 + vextracti64x4 on Zen 4!)
// Reduces 4x __m256i (x, y, z, w) -> ONE __m128i = [sum(x), sum(y), sum(z), sum(w)]
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m128i vnni_hsum4x256_to_4i32(__m256i x, __m256i y, __m256i z, __m256i w) {
    __m256i xy = _mm256_add_epi32(_mm256_unpacklo_epi32(x, y), _mm256_unpackhi_epi32(x, y));
    __m256i zw = _mm256_add_epi32(_mm256_unpacklo_epi32(z, w), _mm256_unpackhi_epi32(z, w));
    __m256i s  = _mm256_add_epi32(_mm256_unpacklo_epi64(xy, zw), _mm256_unpackhi_epi64(xy, zw));
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

// Fused 2-row native-256-bit hsum: reduces row0 (x0..w0) and row1 (x1..w1) -> ONE __m256i [row0(4) | row1(4)]
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m256i vnni_hsum8x256_to_8i32_2row(__m256i x0, __m256i y0, __m256i z0, __m256i w0,
                                                  __m256i x1, __m256i y1, __m256i z1, __m256i w1) {
    __m256i xy0 = _mm256_add_epi32(_mm256_unpacklo_epi32(x0, y0), _mm256_unpackhi_epi32(x0, y0));
    __m256i zw0 = _mm256_add_epi32(_mm256_unpacklo_epi32(z0, w0), _mm256_unpackhi_epi32(z0, w0));
    __m256i s0  = _mm256_add_epi32(_mm256_unpacklo_epi64(xy0, zw0), _mm256_unpackhi_epi64(xy0, zw0));
    __m256i xy1 = _mm256_add_epi32(_mm256_unpacklo_epi32(x1, y1), _mm256_unpackhi_epi32(x1, y1));
    __m256i zw1 = _mm256_add_epi32(_mm256_unpacklo_epi32(z1, w1), _mm256_unpackhi_epi32(z1, w1));
    __m256i s1  = _mm256_add_epi32(_mm256_unpacklo_epi64(xy1, zw1), _mm256_unpackhi_epi64(xy1, zw1));
    return _mm256_add_epi32(_mm256_permute2x128_si256(s0, s1, 0x20),
                            _mm256_permute2x128_si256(s0, s1, 0x31));
}

// Native-256-bit 8-way 16-elem interleaved hsum (Q6_K): ZERO vextracti64x4!
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m256i vnni_hsum4x256_to_8i32_interleaved(__m256i p0, __m256i p1, __m256i p2, __m256i p3) {
    __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
    __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m128i vnni_hsum2x512_to_4i32(__m512i p01, __m512i p23) {
    // Zero-512-shuffle native-256-bit Zen4/5 transpose hsum (eliminates BOTH vshufi32x4 + 512b vpaddd!)
    // p01 = [X(256b) | Y(256b)], p23 = [Z(256b) | W(256b)] -> [sum(X), sum(Y), sum(Z), sum(W)]
    return vnni_hsum4x256_to_4i32(_mm512_castsi512_si256(p01), _mm512_extracti64x4_epi64(p01, 1),
                                  _mm512_castsi512_si256(p23), _mm512_extracti64x4_epi64(p23, 1));
}

// Fused 2-row native-256-bit hsum: reduces (p0_01, p0_23) for row0 and (p1_01, p1_23) for row1
// into ONE __m256i = [dots0[0..3] | dots1[0..3]] with ZERO 512-bit shuffles!
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m256i vnni_hsum4x512_to_8i32_2row(__m512i p0_01, __m512i p0_23,
                                                  __m512i p1_01, __m512i p1_23) {
    return vnni_hsum8x256_to_8i32_2row(
        _mm512_castsi512_si256(p0_01), _mm512_extracti64x4_epi64(p0_01, 1),
        _mm512_castsi512_si256(p0_23), _mm512_extracti64x4_epi64(p0_23, 1),
        _mm512_castsi512_si256(p1_01), _mm512_extracti64x4_epi64(p1_01, 1),
        _mm512_castsi512_si256(p1_23), _mm512_extracti64x4_epi64(p1_23, 1));
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m128i vnni_hsum4x128_512(__m512i p) {
    __m256i lo = _mm512_castsi512_si256(p);
    __m256i hi = _mm512_extracti64x4_epi64(p, 1);
    __m128i a = _mm256_castsi256_si128(lo), b = _mm256_extracti128_si256(lo, 1);
    __m128i c = _mm256_castsi256_si128(hi), d = _mm256_extracti128_si256(hi, 1);
    __m128i ab = _mm_add_epi32(_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
    __m128i cd = _mm_add_epi32(_mm_unpacklo_epi32(c, d), _mm_unpackhi_epi32(c, d));
    return _mm_add_epi32(_mm_unpacklo_epi64(ab, cd), _mm_unpackhi_epi64(ab, cd));
}

// Zero-permute 8-way 16-elem horizontal sum: reduces 2x __m512i (p01=[L0,L1,L2,L3], p23=[L4,L5,L6,L7])
// into ONE __m256i = [sum(L0), sum(L2), sum(L4), sum(L6) | sum(L1), sum(L3), sum(L5), sum(L7)]!
// Matches _mm256_broadcast_ps(xt->d + b32) = [d0,d1,d2,d3 | d0,d1,d2,d3] & xt->sum16_i!
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m256i vnni_hsum2x512_to_8i32_interleaved(__m512i p01, __m512i p23) {
    __m256i p0 = _mm512_castsi512_si256(p01);
    __m256i p1 = _mm512_extracti64x4_epi64(p01, 1);
    __m256i p2 = _mm512_castsi512_si256(p23);
    __m256i p3 = _mm512_extracti64x4_epi64(p23, 1);
    __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
    __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline float vnni_hsum256_f32(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 shuf = _mm_movehdup_ps(s);
    __m128 sums = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m256i vnni_unpack32_q4_0(const uint8_t* p, __m128i mask0f) {
    __m128i r = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r, mask0f)),
                                   _mm_and_si128(_mm_srli_epi16(r, 4), mask0f), 1);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m256i vnni_unpack32_q5_0(const uint8_t* bp, __m128i mask0f, __m256i v16) {
    __m128i rv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 6));
    __m256i lo_hi = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(rv, mask0f)),
                                            _mm_and_si128(_mm_srli_epi16(rv, 4), mask0f), 1);
    uint32_t qh = rd_u32(bp + 2);
    return _mm256_mask_add_epi8(lo_hi, (__mmask32)qh, lo_hi, v16);
}

// Fused 2-block (64-weight) Q5_0 unpack directly into ONE ZMM using single masked vpaddb!
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m512i vnni_unpack64_q5_0(const uint8_t* bp0, const uint8_t* bp1,
                                         __m256i mask0f_256, __m512i v16_512) {
    __m128i r0   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp0 + 6));
    __m128i r1   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp1 + 6));
    __m256i r01  = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
    __m256i lo01 = _mm256_and_si256(r01, mask0f_256);
    __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(r01, 4), mask0f_256);
    __m256i v0   = _mm256_permute2x128_si256(lo01, hi01, 0x20);
    __m256i v1   = _mm256_permute2x128_si256(lo01, hi01, 0x31);
    __m512i w01  = _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1);
    uint64_t qh01 = (uint64_t)rd_u32(bp0 + 2) | ((uint64_t)rd_u32(bp1 + 2) << 32);
    return _mm512_mask_add_epi8(w01, (__mmask64)qh01, w01, v16_512);
}

// Vectorized 4x fp16 -> __m128 scale loader for 4 consecutive Q5_0 blocks (stride 22B, 1x vcvtph2ps!)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m128 vnni_load_q5_0_d4(const uint8_t* bp) {
    uint64_t h4 = (uint64_t)rd_u16(bp +  0)
                | ((uint64_t)rd_u16(bp + 22) << 16)
                | ((uint64_t)rd_u16(bp + 44) << 32)
                | ((uint64_t)rd_u16(bp + 66) << 48);
    return _mm_cvtph_ps(_mm_cvtsi64_si128((long long)h4));
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m256i vnni_unpack32_q5_1(const uint8_t* bp, __m128i mask0f, __m256i v16) {
    __m128i rv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 8));
    __m256i lo_hi = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(rv, mask0f)),
                                            _mm_and_si128(_mm_srli_epi16(rv, 4), mask0f), 1);
    uint32_t qh = rd_u32(bp + 4);
    return _mm256_mask_add_epi8(lo_hi, (__mmask32)qh, lo_hi, v16);
}

// Fused 2-block (64-weight) Q5_1 unpack directly into ONE ZMM using single masked vpaddb!
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m512i vnni_unpack64_q5_1(const uint8_t* bp0, const uint8_t* bp1,
                                         __m256i mask0f_256, __m512i v16_512) {
    __m128i r0   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp0 + 8));
    __m128i r1   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp1 + 8));
    __m256i r01  = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
    __m256i lo01 = _mm256_and_si256(r01, mask0f_256);
    __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(r01, 4), mask0f_256);
    __m256i v0   = _mm256_permute2x128_si256(lo01, hi01, 0x20);
    __m256i v1   = _mm256_permute2x128_si256(lo01, hi01, 0x31);
    __m512i w01  = _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1);
    uint64_t qh01 = (uint64_t)rd_u32(bp0 + 4) | ((uint64_t)rd_u32(bp1 + 4) << 32);
    return _mm512_mask_add_epi8(w01, (__mmask64)qh01, w01, v16_512);
}

// Vectorized 4x fp16 -> __m128 scale loader for 4 consecutive Q8_0 blocks (1x vcvtph2ps!)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m128 vnni_load_q8_0_d4(const uint8_t* bp) {
    uint64_t h4 = (uint64_t)rd_u16(bp +   0)
                | ((uint64_t)rd_u16(bp +  34) << 16)
                | ((uint64_t)rd_u16(bp +  68) << 32)
                | ((uint64_t)rd_u16(bp + 102) << 48);
    return _mm_cvtph_ps(_mm_cvtsi64_si128((long long)h4));
}

// Vectorized 8x fp16 -> 2x __m128 (wd, wm) loader for 4 consecutive Q5_1 blocks (1x vcvtph2ps!)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void vnni_load_q5_1_dm4(const uint8_t* bp, __m128& wd, __m128& wm) {
    __m128i dm_h = _mm_set_epi32((int)rd_u32(bp + 72), (int)rd_u32(bp + 48),
                                 (int)rd_u32(bp + 24), (int)rd_u32(bp +  0));
    __m256 dm_f  = _mm256_cvtph_ps(dm_h);
    __m128 lo    = _mm256_castps256_ps128(dm_f);
    __m128 hi    = _mm256_extractf128_ps(dm_f, 1);
    wd = _mm_shuffle_ps(lo, hi, 0x88);
    wm = _mm_shuffle_ps(lo, hi, 0xDD);
}

// Zero-permute Dual-Subblock (64-weight) Q5_0 unpack -> w_lo=[blk0[0..15] | blk1[0..15]], w_hi=[blk0[16..31] | blk1[16..31]]!
// Eliminates BOTH vperm2i128 AND vinserti64x4 for 4x4 Dual-Subblock VNNI!
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void vnni_unpack_dual_q5_0(const uint8_t* bp0, const uint8_t* bp1,
                                         __m256i mask0f_256, __m256i v16_256,
                                         __m256i& w_lo, __m256i& w_hi) {
    __m128i r0   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp0 + 6));
    __m128i r1   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp1 + 6));
    __m256i r01  = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
    __m256i lo01 = _mm256_and_si256(r01, mask0f_256);
    __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(r01, 4), mask0f_256);
    uint32_t qh0 = rd_u32(bp0 + 2);
    uint32_t qh1 = rd_u32(bp1 + 2);
    __mmask32 mlo = (__mmask32)((qh0 & 0xFFFFu) | ((qh1 & 0xFFFFu) << 16));
    __mmask32 mhi = (__mmask32)((qh0 >> 16)     | (qh1 & 0xFFFF0000u));
    w_lo = _mm256_mask_add_epi8(lo01, mlo, lo01, v16_256);
    w_hi = _mm256_mask_add_epi8(hi01, mhi, hi01, v16_256);
}

// Zero-permute Dual-Subblock (64-weight) Q5_1 unpack -> w_lo=[blk0[0..15] | blk1[0..15]], w_hi=[blk0[16..31] | blk1[16..31]]!
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void vnni_unpack_dual_q5_1(const uint8_t* bp0, const uint8_t* bp1,
                                         __m256i mask0f_256, __m256i v16_256,
                                         __m256i& w_lo, __m256i& w_hi) {
    __m128i r0   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp0 + 8));
    __m128i r1   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp1 + 8));
    __m256i r01  = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
    __m256i lo01 = _mm256_and_si256(r01, mask0f_256);
    __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(r01, 4), mask0f_256);
    uint32_t qh0 = rd_u32(bp0 + 4);
    uint32_t qh1 = rd_u32(bp1 + 4);
    __mmask32 mlo = (__mmask32)((qh0 & 0xFFFFu) | ((qh1 & 0xFFFFu) << 16));
    __mmask32 mhi = (__mmask32)((qh0 >> 16)     | (qh1 & 0xFFFF0000u));
    w_lo = _mm256_mask_add_epi8(lo01, mlo, lo01, v16_256);
    w_hi = _mm256_mask_add_epi8(hi01, mhi, hi01, v16_256);
}

// Native-256-bit Q5_K pair unpack using masked vpaddb (eliminates vpmovm2b + vpand + vpor!)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void vnni_unpack32_q5_k_pair(const uint8_t* ql, int c, __m256i vh,
                                           __m256i mask0f, __m256i v16,
                                           __m256i& wlo, __m256i& whi) {
    __m256i raw  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + (c << 5)));
    __m256i m_lo = _mm256_set1_epi8((char)(1u << (2 * c)));
    __m256i m_hi = _mm256_set1_epi8((char)(2u << (2 * c)));
    __m256i lo   = _mm256_and_si256(raw, mask0f);
    __m256i hi   = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
    wlo = _mm256_mask_add_epi8(lo, _mm256_test_epi8_mask(vh, m_lo), lo, v16);
    whi = _mm256_mask_add_epi8(hi, _mm256_test_epi8_mask(vh, m_hi), hi, v16);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m512i vnni_unpack64_q5_k(const uint8_t* ql, int c, __m256i vh,
                                         __m256i mask0f, __m256i v16, __m256i /*z256*/) {
    __m256i wlo, whi;
    vnni_unpack32_q5_k_pair(ql, c, vh, mask0f, v16, wlo, whi);
    return _mm512_inserti64x4(_mm512_castsi256_si512(wlo), whi, 1);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline __m128i vnni_hsum4x256_i32(__m256i p0, __m256i p1, __m256i p2, __m256i p3) {
    __m512i p01 = _mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1);
    __m512i p23 = _mm512_inserti64x4(_mm512_castsi256_si512(p2), p3, 1);
    return vnni_hsum2x512_to_4i32(p01, p23);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline float vnni_hsum128_f32(__m128 v) {
    __m128 shuf = _mm_movehdup_ps(v);
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void block_q4_k_avx512_vnni(const uint8_t* __restrict__ bp, int b32_base,
                                          const ActQ8* const* __restrict__ xs,
                                          __m128 acc[B]) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i z512   = _mm512_setzero_si512();
    const float d    = _cvtsh_ss(rd_u16(bp));
    const float dmin = _cvtsh_ss(rd_u16(bp + 2));
    uint8_t sc[8], mn[8];
    unpack_scales_mins_k4(bp + 4, sc, mn);
    const uint8_t* q = bp + 16;

    for (int half = 0; half < 2; ++half) {
        const int c0 = half << 1;
        const int s0 = b32_base + (half << 2);
        __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + (c0 << 5)));
        __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + ((c0 + 1) << 5)));
        __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw0, mask0f)),
                                         _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f), 1);
        __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw1, mask0f)),
                                         _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f), 1);
        const int sb = half << 2;
        __m128 vd = _mm_mul_ps(_mm_set1_ps(d),    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc + sb)))));
        __m128 vm = _mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn + sb)))));

        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (s0 << 5))));
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((s0 + 2) << 5))));
            __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
            __m128 fxd  = _mm_loadu_ps(xt->d + s0);
            __m128 fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0)));
            __m128 term = _mm_fnmadd_ps(vm, fsum, _mm_mul_ps(vd, _mm_cvtepi32_ps(dots)));
            acc[t] = _mm_fmadd_ps(fxd, term, acc[t]);
        }
    }
}

template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void dot1xB_q4_k_avx512_vnni_impl(const uint8_t* __restrict__ row, int K,
                                                const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const int nb = K >> 8;
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 144ULL;
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(bp + 144), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(bp + 208), _MM_HINT_T0);
        }
        block_q4_k_avx512_vnni<B>(bp, b << 3, xs, acc);
    }
    for (int t = 0; t < B; ++t) out[t] = vnni_hsum128_f32(acc[t]);
}

template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot1xB_q4_k_avx512_vnni(const uint8_t* __restrict__ row, int K,
                                    const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    dot1xB_q4_k_avx512_vnni_impl<B>(row, K, xs, out);
}

template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot1xB_q4_0_avx512_vnni(const uint8_t* __restrict__ row, int K,
                                    const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const int nb = K >> 5;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m512i z512   = _mm512_setzero_si512();
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        if (b + 4 < nb) _mm_prefetch(reinterpret_cast<const char*>(bp + 72), _MM_HINT_T0);
        __m128 wd = _mm_set_ps(_cvtsh_ss(rd_u16(bp + 54)), _cvtsh_ss(rd_u16(bp + 36)),
                               _cvtsh_ss(rd_u16(bp + 18)), _cvtsh_ss(rd_u16(bp +  0)));
        __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(vnni_unpack32_q4_0(bp +  2, mask0f)), vnni_unpack32_q4_0(bp + 20, mask0f), 1);
        __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(vnni_unpack32_q4_0(bp + 38, mask0f)), vnni_unpack32_q4_0(bp + 56, mask0f), 1);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5))));
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b + 2) << 5))));
            __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
            __m128i s32 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b));
            __m128i adj = _mm_sub_epi32(dots, _mm_slli_epi32(s32, 3));
            acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, _mm_loadu_ps(xt->d + b)), _mm_cvtepi32_ps(adj), acc[t]);
        }
    }
    float tail[B];
    for (int t = 0; t < B; ++t) tail[t] = vnni_hsum128_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        const float d0 = _cvtsh_ss(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xq = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 16; ++j)
                s += (int)(qs[j] & 0x0F) * (int)xq[j] + (int)(qs[j] >> 4) * (int)xq[j + 16];
            tail[t] += d0 * xt->d[b] * (float)(s - 8 * xt->sum32[b]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = tail[t];
}

template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot1xB_q8_0_avx512_vnni(const uint8_t* __restrict__ row, int K,
                                    const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const int nb = K >> 5;
    const __m512i x80  = _mm512_set1_epi8((char)0x80);
    const __m512i z512 = _mm512_setzero_si512();
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 34ULL;
        if (b + 4 < nb) _mm_prefetch(reinterpret_cast<const char*>(bp + 136), _MM_HINT_T0);
        __m128 wd = _mm_set_ps(_cvtsh_ss(rd_u16(bp + 102)), _cvtsh_ss(rd_u16(bp + 68)),
                               _cvtsh_ss(rd_u16(bp +  34)), _cvtsh_ss(rd_u16(bp +  0)));
        __m512i w01 = _mm512_xor_si512(
            _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp +  2))),
                               _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 36)), 1), x80);
        __m512i w23 = _mm512_xor_si512(
            _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 70))),
                               _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 104)), 1), x80);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5))));
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b + 2) << 5))));
            __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
            __m128i s32 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b));
            __m128i adj = _mm_sub_epi32(dots, _mm_slli_epi32(s32, 7));
            acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, _mm_loadu_ps(xt->d + b)), _mm_cvtepi32_ps(adj), acc[t]);
        }
    }
    float tail[B];
    for (int t = 0; t < B; ++t) tail[t] = vnni_hsum128_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 34ULL;
        const float d0 = _cvtsh_ss(rd_u16(bp));
        const int8_t* wq = reinterpret_cast<const int8_t*>(bp + 2);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xq = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 32; ++j) s += (int)wq[j] * (int)xq[j];
            tail[t] += d0 * xt->d[b] * (float)s;
        }
    }
    for (int t = 0; t < B; ++t) out[t] = tail[t];
}

template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void block_q5_k_avx512_vnni(const uint8_t* __restrict__ bp, int b32_base,
                                          const ActQ8* const* __restrict__ xs,
                                          __m128 acc[B]) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i v16    = _mm256_set1_epi8(16);
    const __m256i z256   = _mm256_setzero_si256();
    const __m512i z512   = _mm512_setzero_si512();
    const float d    = _cvtsh_ss(rd_u16(bp));
    const float dmin = _cvtsh_ss(rd_u16(bp + 2));
    uint8_t sc[8], mn[8];
    unpack_scales_mins_k4(bp + 4, sc, mn);
    const __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16));
    const uint8_t* ql = bp + 48;

    for (int half = 0; half < 2; ++half) {
        const int c0 = half << 1;
        const int s0 = b32_base + (half << 2);
        __m512i w01 = vnni_unpack64_q5_k(ql, c0,     vh, mask0f, v16, z256);
        __m512i w23 = vnni_unpack64_q5_k(ql, c0 + 1, vh, mask0f, v16, z256);
        const int sb = half << 2;
        __m128 vd = _mm_mul_ps(_mm_set1_ps(d),    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc + sb)))));
        __m128 vm = _mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn + sb)))));

        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (s0 << 5))));
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((s0 + 2) << 5))));
            __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
            __m128 fxd  = _mm_loadu_ps(xt->d + s0);
            __m128 fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0)));
            __m128 term = _mm_fnmadd_ps(vm, fsum, _mm_mul_ps(vd, _mm_cvtepi32_ps(dots)));
            acc[t] = _mm_fmadd_ps(fxd, term, acc[t]);
        }
    }
}

template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot1xB_q5_k_avx512_vnni(const uint8_t* __restrict__ row, int K,
                                    const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const int nb = K >> 8;
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 176ULL;
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(bp + 176), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(bp + 240), _MM_HINT_T0);
        }
        block_q5_k_avx512_vnni<B>(bp, b << 3, xs, acc);
    }
    for (int t = 0; t < B; ++t) out[t] = vnni_hsum128_f32(acc[t]);
}

template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void block_q6_k_avx512_vnni(const uint8_t* __restrict__ bp, int b32_base,
                                          const ActQ8* const* __restrict__ xs,
                                          __m128 acc[B]) {
    const __m256i m0f  = _mm256_set1_epi8(0x0F);
    const __m256i m03  = _mm256_set1_epi8(0x03);
    const __m512i z512 = _mm512_setzero_si512();
    const uint8_t* ql = bp;
    const uint8_t* qh = bp + 128;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
    const float d = _cvtsh_ss(rd_u16(bp + 208));

    for (int h = 0; h < 2; ++h) {
        const int b32 = b32_base + (h << 2);
        __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql +  0));
        __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
        __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
        __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql0, m0f),
                                     _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4));
        __m256i u2 = _mm256_or_si256(_mm256_and_si256(ql1, m0f),
                                     _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4));
        __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f),
                                     _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4));
        __m256i u4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f),
                                     _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4));
        __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(u1), u2, 1);
        __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(u3), u4, 1);
        __m128 fsc0 = _mm_mul_ps(_mm_set1_ps(d), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128((int)rd_u32(reinterpret_cast<const uint8_t*>(sc))))));
        __m128 fsc1 = _mm_mul_ps(_mm_set1_ps(d), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128((int)rd_u32(reinterpret_cast<const uint8_t*>(sc + 4))))));

        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b32 + 0) << 5))));
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b32 + 2) << 5))));
            __m128i d01 = _mm_sub_epi32(vnni_hsum4x128_512(p01), _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum16 + ((b32 + 0) << 1))), 5));
            __m128i d23 = _mm_sub_epi32(vnni_hsum4x128_512(p23), _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum16 + ((b32 + 2) << 1))), 5));
            __m128 xd = _mm_loadu_ps(xt->d + b32);
            __m128 xd01 = _mm_shuffle_ps(xd, xd, 0x50); // [d0, d0, d1, d1]
            __m128 xd23 = _mm_shuffle_ps(xd, xd, 0xFA); // [d2, d2, d3, d3]
            acc[t] = _mm_fmadd_ps(_mm_mul_ps(fsc0, xd01), _mm_cvtepi32_ps(d01), acc[t]);
            acc[t] = _mm_fmadd_ps(_mm_mul_ps(fsc1, xd23), _mm_cvtepi32_ps(d23), acc[t]);
        }
        ql += 64; qh += 32; sc += 8;
    }
}

template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot1xB_q6_k_avx512_vnni(const uint8_t* __restrict__ row, int K,
                                    const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const int nb = K >> 8;
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 210ULL;
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(bp + 210), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(bp + 274), _MM_HINT_T0);
        }
        block_q6_k_avx512_vnni<B>(bp, b << 3, xs, acc);
    }
    for (int t = 0; t < B; ++t) out[t] = vnni_hsum128_f32(acc[t]);
}

// Q5_0 AVX-512 VNNI: 22 bytes / 32 weights (fp16 d, uint32 qh, uint8 qs[16])
// Exact dot: d * x.d[b] * (dpbusd(u5, x.qs) - 16 * x.sum32[b])!
template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot1xB_q5_0_avx512_vnni(const uint8_t* __restrict__ row, int K,
                                    const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const int nb = K >> 5;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i v16    = _mm512_set1_epi8(16);
    const __m512i z512   = _mm512_setzero_si512();
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 22ULL;
        if (b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(bp + 88), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(bp + 152), _MM_HINT_T0);
        }
        __m128 wd = vnni_load_q5_0_d4(bp);
        __m512i w01 = vnni_unpack64_q5_0(bp +  0, bp + 22, mask0f, v16);
        __m512i w23 = vnni_unpack64_q5_0(bp + 44, bp + 66, mask0f, v16);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5))));
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b + 2) << 5))));
            __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
            __m128i s32  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b));
            __m128i adj  = _mm_sub_epi32(dots, _mm_slli_epi32(s32, 4));
            acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, _mm_loadu_ps(xt->d + b)), _mm_cvtepi32_ps(adj), acc[t]);
        }
    }
    float tail[B];
    for (int t = 0; t < B; ++t) tail[t] = vnni_hsum128_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 22ULL;
        const float d0 = _cvtsh_ss(rd_u16(bp));
        const uint32_t qh = rd_u32(bp + 2);
        const uint8_t* qs = bp + 6;
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xq = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) {
                int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                s += w0 * (int)xq[j] + w1 * (int)xq[j + 16];
            }
            tail[t] += d0 * xt->d[b] * (float)(s - 16 * xt->sum32[b]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = tail[t];
}

// Q5_1 AVX-512 VNNI: 24 bytes / 32 weights (fp16 d, fp16 m, uint32 qh, uint8 qs[16])
// Fused 64-weight `_mm512_mask_add_epi8` + 8-way `_mm256_cvtph_ps` + zero-permute `vnni_hsum2x512_to_4i32`!
template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot1xB_q5_1_avx512_vnni(const uint8_t* __restrict__ row, int K,
                                    const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const int nb = K >> 5;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i v16    = _mm512_set1_epi8(16);
    const __m512i z512   = _mm512_setzero_si512();
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 24ULL;
        if (b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(bp + 96), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(bp + 160), _MM_HINT_T0);
        }
        __m128 wd, wm;
        vnni_load_q5_1_dm4(bp, wd, wm);
        __m512i w01 = vnni_unpack64_q5_1(bp +  0, bp + 24, mask0f, v16);
        __m512i w23 = vnni_unpack64_q5_1(bp + 48, bp + 72, mask0f, v16);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5))));
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b + 2) << 5))));
            __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
            __m128 fxd  = _mm_loadu_ps(xt->d + b);
            __m128 fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b)));
            __m128 term = _mm_fmadd_ps(wd, _mm_cvtepi32_ps(dots), _mm_mul_ps(wm, fsum));
            acc[t] = _mm_fmadd_ps(fxd, term, acc[t]);
        }
    }
    float tail[B];
    for (int t = 0; t < B; ++t) tail[t] = vnni_hsum128_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 24ULL;
        const float d0 = _cvtsh_ss(rd_u16(bp));
        const float m0 = _cvtsh_ss(rd_u16(bp + 2));
        const uint32_t qh = rd_u32(bp + 4);
        const uint8_t* qs = bp + 8;
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xq = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) {
                int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                s += w0 * (int)xq[j] + w1 * (int)xq[j + 16];
            }
            tail[t] += xt->d[b] * (d0 * (float)s + m0 * (float)xt->sum32[b]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = tail[t];
}

// ============================================================================
// 4-Row Simultaneous AVX-512 VNNI Single-Token GEMV (`dot4x1_*_avx512_vnni`):
// Loads ActQ8 ONCE into ZMM registers and dots 4 rows in parallel!
// Eliminates 75% of activation reloads and gives 4x independent FMA/VNNI ILP.
// 0-ULP bit-exact with `gemm_rows_avx512_vnni<B>` for all K=1..8!
// ============================================================================
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static inline void dot4x1_q4_k_avx512_vnni(const uint8_t* __restrict__ r0, size_t rb, int K,
                                    const ActQ8& xq, float out4[4]) {
    const int nb = K >> 8;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i z512   = _mm512_setzero_si512();
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
    __m128 acc[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

    for (int b = 0; b < nb; ++b) {
        const size_t boff = (size_t)b * 144ULL;
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 144), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 144), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 144), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 144), _MM_HINT_T0);
        }
        const int b32_base = b << 3;
        float dv[4], dmv[4];
        uint8_t sc[4][8], mn[4][8];
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            dv[r]  = _cvtsh_ss(rd_u16(bp));
            dmv[r] = _cvtsh_ss(rd_u16(bp + 2));
            unpack_scales_mins_k4(bp + 4, sc[r], mn[r]);
        }
        for (int half = 0; half < 2; ++half) {
            const int c0 = half << 1;
            const int s0 = b32_base + (half << 2);
            const int sb = half << 2;
            const __m512i x01  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + (s0 << 5)));
            const __m512i x23  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + ((s0 + 2) << 5)));
            const __m128  fxd  = _mm_loadu_ps(xq.d + s0);
            const __m128  fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xq.sum32 + s0)));

            for (int r = 0; r < 4; ++r) {
                const uint8_t* q = rows[r] + boff + 16;
                __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + (c0 << 5)));
                __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + ((c0 + 1) << 5)));
                __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw0, mask0f)),
                                                 _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f), 1);
                __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw1, mask0f)),
                                                 _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f), 1);
                __m512i p01 = _mm512_dpbusd_epi32(z512, w01, x01);
                __m512i p23 = _mm512_dpbusd_epi32(z512, w23, x23);
                __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
                __m128 vd = _mm_mul_ps(_mm_set1_ps(dv[r]),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[r] + sb)))));
                __m128 vm = _mm_mul_ps(_mm_set1_ps(dmv[r]), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[r] + sb)))));
                __m128 term = _mm_fnmadd_ps(vm, fsum, _mm_mul_ps(vd, _mm_cvtepi32_ps(dots)));
                acc[r] = _mm_fmadd_ps(fxd, term, acc[r]);
            }
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = vnni_hsum128_f32(acc[r]);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static inline void dot4x1_q5_k_avx512_vnni(const uint8_t* __restrict__ r0, size_t rb, int K,
                                    const ActQ8& xq, float out4[4]) {
    const int nb = K >> 8;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i v16    = _mm256_set1_epi8(16);
    const __m256i z256   = _mm256_setzero_si256();
    const __m512i z512   = _mm512_setzero_si512();
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
    __m128 acc[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

    for (int b = 0; b < nb; ++b) {
        const size_t boff = (size_t)b * 176ULL;
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 176), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 176), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 176), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 176), _MM_HINT_T0);
        }
        const int b32_base = b << 3;
        float dv[4], dmv[4];
        uint8_t sc[4][8], mn[4][8];
        __m256i vh[4];
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            dv[r]  = _cvtsh_ss(rd_u16(bp));
            dmv[r] = _cvtsh_ss(rd_u16(bp + 2));
            unpack_scales_mins_k4(bp + 4, sc[r], mn[r]);
            vh[r]  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16));
        }
        for (int half = 0; half < 2; ++half) {
            const int c0 = half << 1;
            const int s0 = b32_base + (half << 2);
            const int sb = half << 2;
            const __m512i x01  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + (s0 << 5)));
            const __m512i x23  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + ((s0 + 2) << 5)));
            const __m128  fxd  = _mm_loadu_ps(xq.d + s0);
            const __m128  fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xq.sum32 + s0)));
            const __m256i m0l  = _mm256_set1_epi8((char)(1u << (2 * c0)));
            const __m256i m0h  = _mm256_set1_epi8((char)(2u << (2 * c0)));
            const __m256i m1l  = _mm256_set1_epi8((char)(1u << (2 * (c0 + 1))));
            const __m256i m1h  = _mm256_set1_epi8((char)(2u << (2 * (c0 + 1))));

            for (int r = 0; r < 4; ++r) {
                const uint8_t* ql = rows[r] + boff + 48;
                __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + (c0 << 5)));
                __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + ((c0 + 1) << 5)));
                __m256i w0 = _mm256_or_si256(_mm256_and_si256(raw0, mask0f), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vh[r], m0l), z256), v16));
                __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vh[r], m0h), z256), v16));
                __m256i w2 = _mm256_or_si256(_mm256_and_si256(raw1, mask0f), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vh[r], m1l), z256), v16));
                __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vh[r], m1h), z256), v16));
                __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
                __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(w2), w3, 1);
                __m512i p01 = _mm512_dpbusd_epi32(z512, w01, x01);
                __m512i p23 = _mm512_dpbusd_epi32(z512, w23, x23);
                __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
                __m128 vd = _mm_mul_ps(_mm_set1_ps(dv[r]),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[r] + sb)))));
                __m128 vm = _mm_mul_ps(_mm_set1_ps(dmv[r]), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[r] + sb)))));
                __m128 term = _mm_fnmadd_ps(vm, fsum, _mm_mul_ps(vd, _mm_cvtepi32_ps(dots)));
                acc[r] = _mm_fmadd_ps(fxd, term, acc[r]);
            }
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = vnni_hsum128_f32(acc[r]);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static inline void dot4x1_q8_0_avx512_vnni(const uint8_t* __restrict__ r0, size_t rb, int K,
                                    const ActQ8& xq, float out4[4]) {
    const int nb = K >> 5;
    const __m512i x80  = _mm512_set1_epi8((char)0x80);
    const __m512i z512 = _mm512_setzero_si512();
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
    __m128 acc[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const size_t boff = (size_t)b * 34ULL;
        if (b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 136), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 136), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 136), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 136), _MM_HINT_T0);
        }
        const __m512i x01  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + (b << 5)));
        const __m512i x23  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + ((b + 2) << 5)));
        const __m128  fxd  = _mm_loadu_ps(xq.d + b);
        const __m128i s128 = _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xq.sum32 + b)), 7);

        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            __m128 wd = _mm_set_ps(_cvtsh_ss(rd_u16(bp + 102)), _cvtsh_ss(rd_u16(bp + 68)),
                                   _cvtsh_ss(rd_u16(bp +  34)), _cvtsh_ss(rd_u16(bp +  0)));
            __m512i w01 = _mm512_xor_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp +  2))),
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 36)), 1), x80);
            __m512i w23 = _mm512_xor_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 70))),
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 104)), 1), x80);
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, x01);
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, x23);
            __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
            acc[r] = _mm_fmadd_ps(_mm_mul_ps(wd, fxd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s128)), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = vnni_hsum128_f32(acc[r]);
    for (; b < nb; ++b) {
        const size_t boff = (size_t)b * 34ULL;
        const int8_t* xp = xq.qs + (b << 5);
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            const float d0 = _cvtsh_ss(rd_u16(bp));
            const int8_t* wq = reinterpret_cast<const int8_t*>(bp + 2);
            int32_t s = 0;
            for (int j = 0; j < 32; ++j) s += (int)wq[j] * (int)xp[j];
            out4[r] += d0 * xq.d[b] * (float)s;
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static inline void dot4x1_q6_k_avx512_vnni(const uint8_t* __restrict__ r0, size_t rb, int K,
                                    const ActQ8& xq, float out4[4]) {
    // Interleaved 256-bit zero-permute kernel — 0-ULP bit-exact with gemm_rows_avx512_vnni<B>!
    const int nb = K >> 8;
    const __m256i m0f      = _mm256_set1_epi8(0x0F);
    const __m256i m03      = _mm256_set1_epi8(0x03);
    const __m256i idx_evod = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    const __m512i z512     = _mm512_setzero_si512();
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };

    for (int b = 0; b < nb; ++b) {
        const size_t boff = (size_t)b * 210ULL;
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 210), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 210), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 210), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 210), _MM_HINT_T0);
        }
        for (int h = 0; h < 2; ++h) {
            const int b32 = (b << 3) + (h << 2);
            const __m512i x01  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + ((b32 + 0) << 5)));
            const __m512i x23  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + ((b32 + 2) << 5)));
            const __m256i s8   = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq.sum16_i + (b32 << 1))), 5);
            const __m256  xd8  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xq.d + b32));

            for (int r = 0; r < 4; ++r) {
                const uint8_t* bp = rows[r] + boff;
                const uint8_t* ql = bp + (h << 6);
                const uint8_t* qh = bp + 128 + (h << 5);
                const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192 + (h << 3));
                const __m256   vd = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp + 208)));
                __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql +  0));
                __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4));
                __m256i u2 = _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4));
                __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4));
                __m256i u4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4));
                __m512i p01 = _mm512_dpbusd_epi32(z512, _mm512_inserti64x4(_mm512_castsi256_si512(u1), u2, 1), x01);
                __m512i p23 = _mm512_dpbusd_epi32(z512, _mm512_inserti64x4(_mm512_castsi256_si512(u3), u4, 1), x23);
                __m256i d8  = _mm256_sub_epi32(vnni_hsum2x512_to_8i32_interleaved(p01, p23), s8);
                __m256i sci = _mm256_permutevar8x32_epi32(
                    _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc))), idx_evod);
                __m256 fsc8 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(sci));
                acc[r] = _mm256_fmadd_ps(_mm256_mul_ps(fsc8, xd8), _mm256_cvtepi32_ps(d8), acc[r]);
            }
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = vnni_hsum256_f32(acc[r]);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static inline void dot4x1_q5_0_avx512_vnni(const uint8_t* __restrict__ r0, size_t rb, int K,
                                    const ActQ8& xq, float out4[4]) {
    const int nb = K >> 5;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i v16    = _mm512_set1_epi8(16);
    const __m512i z512   = _mm512_setzero_si512();
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
    __m128 acc[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const size_t boff = (size_t)b * 22ULL;
        if (b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 88), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 88), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 88), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 88), _MM_HINT_T0);
        }
        const __m512i x01    = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + (b << 5)));
        const __m512i x23    = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + ((b + 2) << 5)));
        const __m128  fxd    = _mm_loadu_ps(xq.d + b);
        const __m128i s32x16 = _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xq.sum32 + b)), 4);

        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            __m128 wd = vnni_load_q5_0_d4(bp);
            __m512i w01 = vnni_unpack64_q5_0(bp +  0, bp + 22, mask0f, v16);
            __m512i w23 = vnni_unpack64_q5_0(bp + 44, bp + 66, mask0f, v16);
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, x01);
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, x23);
            __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
            __m128i adj  = _mm_sub_epi32(dots, s32x16);
            acc[r] = _mm_fmadd_ps(_mm_mul_ps(wd, fxd), _mm_cvtepi32_ps(adj), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = vnni_hsum128_f32(acc[r]);
    for (; b < nb; ++b) {
        const size_t boff = (size_t)b * 22ULL;
        const int8_t* xp = xq.qs + (b << 5);
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            const float d0 = _cvtsh_ss(rd_u16(bp));
            const uint32_t qh = rd_u32(bp + 2);
            const uint8_t* qs = bp + 6;
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) {
                int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                s += w0 * (int)xp[j] + w1 * (int)xp[j + 16];
            }
            out4[r] += d0 * xq.d[b] * (float)(s - 16 * xq.sum32[b]);
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static inline void dot4x1_q5_1_avx512_vnni(const uint8_t* __restrict__ r0, size_t rb, int K,
                                    const ActQ8& xq, float out4[4]) {
    const int nb = K >> 5;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i v16    = _mm512_set1_epi8(16);
    const __m512i z512   = _mm512_setzero_si512();
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
    __m128 acc[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const size_t boff = (size_t)b * 24ULL;
        if (b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 96), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 96), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 96), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 96), _MM_HINT_T0);
        }
        const __m512i x01  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + (b << 5)));
        const __m512i x23  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + ((b + 2) << 5)));
        const __m128  fxd  = _mm_loadu_ps(xq.d + b);
        const __m128  fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xq.sum32 + b)));

        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            __m128 wd, wm;
            vnni_load_q5_1_dm4(bp, wd, wm);
            __m512i w01 = vnni_unpack64_q5_1(bp +  0, bp + 24, mask0f, v16);
            __m512i w23 = vnni_unpack64_q5_1(bp + 48, bp + 72, mask0f, v16);
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, x01);
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, x23);
            __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
            __m128 term = _mm_fmadd_ps(wd, _mm_cvtepi32_ps(dots), _mm_mul_ps(wm, fsum));
            acc[r] = _mm_fmadd_ps(fxd, term, acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = vnni_hsum128_f32(acc[r]);
    for (; b < nb; ++b) {
        const size_t boff = (size_t)b * 24ULL;
        const int8_t* xp = xq.qs + (b << 5);
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            const float d0 = _cvtsh_ss(rd_u16(bp)), m0 = _cvtsh_ss(rd_u16(bp + 2));
            const uint32_t qh = rd_u32(bp + 4);
            const uint8_t* qs = bp + 8;
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) {
                int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                s += w0 * (int)xp[j] + w1 * (int)xp[j + 16];
            }
            out4[r] += xq.d[b] * (d0 * (float)s + m0 * (float)xq.sum32[b]);
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static inline void dot4x1_q4_0_avx512_vnni(const uint8_t* __restrict__ r0, size_t rb, int K,
                                    const ActQ8& xq, float out4[4]) {
    const int nb = K >> 5;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m512i z512   = _mm512_setzero_si512();
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
    __m128 acc[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const size_t boff = (size_t)b * 18ULL;
        if (b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 72), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 72), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 72), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 72), _MM_HINT_T0);
        }
        const __m512i x01 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + (b << 5)));
        const __m512i x23 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + ((b + 2) << 5)));
        const __m128  fxd = _mm_loadu_ps(xq.d + b);
        const __m128i s8  = _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xq.sum32 + b)), 3);

        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            __m128 wd = _mm_set_ps(_cvtsh_ss(rd_u16(bp + 54)), _cvtsh_ss(rd_u16(bp + 36)),
                                   _cvtsh_ss(rd_u16(bp + 18)), _cvtsh_ss(rd_u16(bp +  0)));
            __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(vnni_unpack32_q4_0(bp +  2, mask0f)), vnni_unpack32_q4_0(bp + 20, mask0f), 1);
            __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(vnni_unpack32_q4_0(bp + 38, mask0f)), vnni_unpack32_q4_0(bp + 56, mask0f), 1);
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, x01);
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, x23);
            __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
            acc[r] = _mm_fmadd_ps(_mm_mul_ps(wd, fxd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s8)), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = vnni_hsum128_f32(acc[r]);
    for (; b < nb; ++b) {
        const size_t boff = (size_t)b * 18ULL;
        const int8_t* xp = xq.qs + (b << 5);
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            const float d0 = _cvtsh_ss(rd_u16(bp));
            const uint8_t* qs = bp + 2;
            int32_t s = 0;
            for (int j = 0; j < 16; ++j)
                s += (int)(qs[j] & 0x0F) * (int)xp[j] + (int)(qs[j] >> 4) * (int)xp[j + 16];
            out4[r] += d0 * xq.d[b] * (float)(s - 8 * xq.sum32[b]);
        }
    }
}

// Q2_K AVX-512 VNNI: 84 bytes / 256 weights (scales[16], qs[64], fp16 d, fp16 dmin)
template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void block_q2_k_avx512_vnni(const uint8_t* __restrict__ bp, int b32_base,
                                          const ActQ8* const* __restrict__ xs,
                                          __m256 acc[B]) {
    const __m256i m03      = _mm256_set1_epi8(0x03);
    const __m256i m0f_i32  = _mm256_set1_epi32(0x0F);
    const __m256i idx_evod = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    const __m512i z512     = _mm512_setzero_si512();
    const uint8_t* scales = bp;
    const uint8_t* qs     = bp + 16;
    const __m256 vd_all   = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp + 80)));
    const __m256 vm_all   = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp + 82)));

    for (int h = 0; h < 2; ++h) {
        const int b32 = b32_base + (h << 2);
        __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + (h << 5)));
        __m256i u0 = _mm256_and_si256(qv, m03);
        __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(qv, 2), m03);
        __m256i u2 = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m03);
        __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(qv, 6), m03);
        __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
        __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(u2), u3, 1);

        __m256i sc_raw = _mm256_permutevar8x32_epi32(
            _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(scales + (h << 3)))),
            idx_evod);
        __m256 vd = _mm256_mul_ps(vd_all, _mm256_cvtepi32_ps(_mm256_and_si256(sc_raw, m0f_i32)));
        __m256 vm = _mm256_mul_ps(vm_all, _mm256_cvtepi32_ps(_mm256_srli_epi32(sc_raw, 4)));

        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b32 + 0) << 5))));
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b32 + 2) << 5))));
            __m256i dots = vnni_hsum2x512_to_8i32_interleaved(p01, p23);
            __m256 fsum = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->sum16_i + (b32 << 1))));
            __m256 xd8  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b32));
            __m256 term = _mm256_fnmadd_ps(vm, fsum, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(dots)));
            acc[t] = _mm256_fmadd_ps(xd8, term, acc[t]);
        }
    }
}

template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot1xB_q2_k_avx512_vnni(const uint8_t* __restrict__ row, int K,
                                    const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const int nb = K >> 8;
    __m256 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 84ULL;
        if (b + 2 < nb) _mm_prefetch(reinterpret_cast<const char*>(bp + 168), _MM_HINT_T0);
        block_q2_k_avx512_vnni<B>(bp, b << 3, xs, acc);
    }
    for (int t = 0; t < B; ++t) out[t] = vnni_hsum256_f32(acc[t]);
}

// Q3_K AVX-512 VNNI: 110 bytes / 256 weights (hmask[32], qs[64], scales[12], fp16 d)
template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void block_q3_k_avx512_vnni(const uint8_t* __restrict__ bp, int b32_base,
                                          const ActQ8* const* __restrict__ xs,
                                          __m256 acc[B]) {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const __m256i m03      = _mm256_set1_epi8(0x03);
    const __m256i v4       = _mm256_set1_epi8(4);
    const __m256i v32      = _mm256_set1_epi32(32);
    const __m256i idx_evod = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    const __m512i z512     = _mm512_setzero_si512();

    uint32_t aux[4];
    std::memcpy(aux, bp + 96, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = ( aux[0]       & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = ( aux[1]       & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const uint8_t* scales = reinterpret_cast<const uint8_t*>(aux);
    const __m256 vd_all = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp + 108)));
    const __m256i hmv   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp));
    const uint8_t* qs   = bp + 32;

    // Half 0 (elems 0..127, hmask bits 0..3)
    {
        const int b32 = b32_base;
        __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
        __m256i u0 = _mm256_or_si256(_mm256_and_si256(qv, m03),                       _mm256_and_si256(_mm256_slli_epi16(hmv, 2), v4));
        __m256i u1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 2), m03), _mm256_and_si256(_mm256_slli_epi16(hmv, 1), v4));
        __m256i u2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 4), m03), _mm256_and_si256(hmv, v4));
        __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 6), m03), _mm256_and_si256(_mm256_srli_epi16(hmv, 1), v4));
        __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
        __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(u2), u3, 1);
        __m256i sci = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(scales))), v32);
        __m256  fsc = _mm256_mul_ps(vd_all, _mm256_cvtepi32_ps(_mm256_permutevar8x32_epi32(sci, idx_evod)));
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b32 + 0) << 5))));
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b32 + 2) << 5))));
            __m256i dots = vnni_hsum2x512_to_8i32_interleaved(p01, p23);
            __m256i adj  = _mm256_sub_epi32(dots, _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->sum16_i + (b32 << 1))), 2));
            __m256  xd8  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b32));
            acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(fsc, xd8), _mm256_cvtepi32_ps(adj), acc[t]);
        }
    }
    // Half 1 (elems 128..255, hmask bits 4..7)
    {
        const int b32 = b32_base + 4;
        __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32));
        __m256i u0 = _mm256_or_si256(_mm256_and_si256(qv, m03),                       _mm256_and_si256(_mm256_srli_epi16(hmv, 2), v4));
        __m256i u1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 2), m03), _mm256_and_si256(_mm256_srli_epi16(hmv, 3), v4));
        __m256i u2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 4), m03), _mm256_and_si256(_mm256_srli_epi16(hmv, 4), v4));
        __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 6), m03), _mm256_and_si256(_mm256_srli_epi16(hmv, 5), v4));
        __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
        __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(u2), u3, 1);
        __m256i sci = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(scales + 8))), v32);
        __m256  fsc = _mm256_mul_ps(vd_all, _mm256_cvtepi32_ps(_mm256_permutevar8x32_epi32(sci, idx_evod)));
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b32 + 0) << 5))));
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b32 + 2) << 5))));
            __m256i dots = vnni_hsum2x512_to_8i32_interleaved(p01, p23);
            __m256i adj  = _mm256_sub_epi32(dots, _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->sum16_i + (b32 << 1))), 2));
            __m256  xd8  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b32));
            acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(fsc, xd8), _mm256_cvtepi32_ps(adj), acc[t]);
        }
    }
}

template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot1xB_q3_k_avx512_vnni(const uint8_t* __restrict__ row, int K,
                                    const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const int nb = K >> 8;
    __m256 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 110ULL;
        if (b + 2 < nb) _mm_prefetch(reinterpret_cast<const char*>(bp + 220), _MM_HINT_T0);
        block_q3_k_avx512_vnni<B>(bp, b << 3, xs, acc);
    }
    for (int t = 0; t < B; ++t) out[t] = vnni_hsum256_f32(acc[t]);
}

// AVX-512 VNNI IQ4_XS (256 weights / 136B): +128 unsigned LUT + vpdpbusd (32-bit exact, zero saturation!)
template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot1xB_iq4_xs_avx512_vnni(const uint8_t* __restrict__ row, int K,
                                      const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const int nb = K >> 8;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i z512   = _mm512_setzero_si512();
    const __m512i lut_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl_u8)));
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 136ULL;
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(bp + 136), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(bp + 200), _MM_HINT_T0);
        }
        const float d = _cvtsh_ss(rd_u16(bp));
        int8_t sc[8];
        unpack_scales_iq4_xs(bp, sc);
        const uint8_t* qs = bp + 8;
        const int b32_base = b << 3;

        for (int half = 0; half < 2; ++half) {
            const int s0 = b32_base + (half << 2);
            const int sb = half << 2;
            const uint8_t* qh = qs + (half << 6);

            __m256i r01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh +  0));
            __m256i r23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + 32));
            __m256i lo01 = _mm256_and_si256(r01, mask0f);
            __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(r01, 4), mask0f);
            __m256i lo23 = _mm256_and_si256(r23, mask0f);
            __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(r23, 4), mask0f);
            __m512i w01 = _mm512_shuffle_epi8(lut_u8, _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_permute2x128_si256(lo01, hi01, 0x20)),
                _mm256_permute2x128_si256(lo01, hi01, 0x31), 1));
            __m512i w23 = _mm512_shuffle_epi8(lut_u8, _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_permute2x128_si256(lo23, hi23, 0x20)),
                _mm256_permute2x128_si256(lo23, hi23, 0x31), 1));

            __m128 vd = _mm_mul_ps(_mm_set1_ps(d),
                _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128((int)rd_u32(reinterpret_cast<const uint8_t*>(sc + sb))))));

            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (s0 << 5))));
                __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((s0 + 2) << 5))));
                __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
                __m128i s128 = _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0)), 7);
                __m128  fxd  = _mm_loadu_ps(xt->d + s0);
                acc[t] = _mm_fmadd_ps(_mm_mul_ps(fxd, vd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s128)), acc[t]);
            }
        }
    }
    for (int t = 0; t < B; ++t) out[t] = vnni_hsum128_f32(acc[t]);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot4x1_iq4_xs_avx512_vnni(const uint8_t* __restrict__ r0, size_t rb, int K,
                                      const ActQ8& xq, float out4[4]) {
    const int nb = K >> 8;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i z512   = _mm512_setzero_si512();
    const __m512i lut_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl_u8)));
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };

    for (int pair = 0; pair < 4; pair += 2) {
        const uint8_t* ra = rows[pair + 0];
        const uint8_t* rb_p = rows[pair + 1];
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const size_t boff = (size_t)b * 136ULL;
            if (b + 1 < nb) {
                _mm_prefetch(reinterpret_cast<const char*>(ra   + boff + 136), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rb_p + boff + 136), _MM_HINT_T0);
            }
            const uint8_t* bp0 = ra + boff;
            const uint8_t* bp1 = rb_p + boff;
            const float d0 = _cvtsh_ss(rd_u16(bp0));
            const float d1 = _cvtsh_ss(rd_u16(bp1));
            int8_t sc0[8], sc1[8];
            unpack_scales_iq4_xs(bp0, sc0);
            unpack_scales_iq4_xs(bp1, sc1);
            const int b32_base = b << 3;

            for (int half = 0; half < 2; ++half) {
                const int s0 = b32_base + (half << 2);
                const int sb = half << 2;
                const __m512i x01  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + (s0 << 5)));
                const __m512i x23  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq.qs + ((s0 + 2) << 5)));
                const __m128i s128 = _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xq.sum32 + s0)), 7);
                const __m128  fxd  = _mm_loadu_ps(xq.d + s0);

                const uint8_t* bps[2] = { bp0, bp1 };
                const float ds[2] = { d0, d1 };
                const int8_t* scs[2] = { sc0, sc1 };
                __m128* accs[2] = { &acc0, &acc1 };
                for (int rr = 0; rr < 2; ++rr) {
                    const uint8_t* qh = bps[rr] + 8 + (half << 6);
                    __m256i r01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh +  0));
                    __m256i r23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + 32));
                    __m256i lo01 = _mm256_and_si256(r01, mask0f);
                    __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(r01, 4), mask0f);
                    __m256i lo23 = _mm256_and_si256(r23, mask0f);
                    __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(r23, 4), mask0f);
                    __m512i w01 = _mm512_shuffle_epi8(lut_u8, _mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_permute2x128_si256(lo01, hi01, 0x20)),
                        _mm256_permute2x128_si256(lo01, hi01, 0x31), 1));
                    __m512i w23 = _mm512_shuffle_epi8(lut_u8, _mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_permute2x128_si256(lo23, hi23, 0x20)),
                        _mm256_permute2x128_si256(lo23, hi23, 0x31), 1));
                    __m128i dots = vnni_hsum2x512_to_4i32(
                        _mm512_dpbusd_epi32(z512, w01, x01),
                        _mm512_dpbusd_epi32(z512, w23, x23));
                    __m128 vd = _mm_mul_ps(_mm_set1_ps(ds[rr]),
                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128((int)rd_u32(reinterpret_cast<const uint8_t*>(scs[rr] + sb))))));
                    *accs[rr] = _mm_fmadd_ps(_mm_mul_ps(fxd, vd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s128)), *accs[rr]);
                }
            }
        }
        out4[pair + 0] = vnni_hsum128_f32(acc0);
        out4[pair + 1] = vnni_hsum128_f32(acc1);
    }
}

// AVX-512 VNNI IQ4_NL (32 weights / 18B): +128 unsigned LUT + vpdpbusd
template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot1xB_iq4_nl_avx512_vnni(const uint8_t* __restrict__ row, int K,
                                      const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const int nb = K >> 5;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m512i z512   = _mm512_setzero_si512();
    const __m512i lut_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl_u8)));
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        if (b + 4 < nb) _mm_prefetch(reinterpret_cast<const char*>(bp + 72), _MM_HINT_T0);
        __m128 wd = _mm_set_ps(_cvtsh_ss(rd_u16(bp + 54)), _cvtsh_ss(rd_u16(bp + 36)),
                               _cvtsh_ss(rd_u16(bp + 18)), _cvtsh_ss(rd_u16(bp +  0)));
        __m512i w01 = _mm512_shuffle_epi8(lut_u8, _mm512_inserti64x4(
            _mm512_castsi256_si512(vnni_unpack32_q4_0(bp +  2, mask0f)),
            vnni_unpack32_q4_0(bp + 20, mask0f), 1));
        __m512i w23 = _mm512_shuffle_epi8(lut_u8, _mm512_inserti64x4(
            _mm512_castsi256_si512(vnni_unpack32_q4_0(bp + 38, mask0f)),
            vnni_unpack32_q4_0(bp + 56, mask0f), 1));
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5))));
            __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b + 2) << 5))));
            __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
            __m128i s128 = _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b)), 7);
            __m128  fxd  = _mm_loadu_ps(xt->d + b);
            acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, fxd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s128)), acc[t]);
        }
    }
    float tail[B];
    for (int t = 0; t < B; ++t) tail[t] = vnni_hsum128_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        const float d0 = _cvtsh_ss(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xq = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 16; ++j)
                s += (int)kvalues_iq4nl[qs[j] & 0x0Fu] * (int)xq[j] +
                     (int)kvalues_iq4nl[qs[j] >> 4]    * (int)xq[j + 16];
            tail[t] += d0 * xt->d[b] * (float)s;
        }
    }
    for (int t = 0; t < B; ++t) out[t] = tail[t];
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot4x1_iq4_nl_avx512_vnni(const uint8_t* __restrict__ r0, size_t rb, int K,
                                      const ActQ8& xq, float out4[4]) {
    const ActQ8* xp = &xq;
    for (int r = 0; r < 4; ++r) dot1xB_iq4_nl_avx512_vnni<1>(r0 + (size_t)r * rb, K, &xp, &out4[r]);
}

#endif // x86 AVX-512 VNNI

// ============================================================================
// Core 1-Row x B-Tokens Quantized Dot-Product Kernels (Weight Block Unpacked ONCE!)
// Zero cross-lane horizontal stall storms: 4-way vectorized vpaddq_s32 / hadd_epi32!
// ============================================================================

template<int B>
static inline void dot1xB_q4_k(const uint8_t* __restrict__ row, int K,
                               const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot1xB_q4_k_avx512_vnni<B>(row, K, xs, out); return; }
#endif
    const int nb = K >> 8;

#if defined(OROCHI_ARCH_ARM64)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 144ULL;
        if (b + 1 < nb) { OROCHI_PREFETCH(bp + 144); OROCHI_PREFETCH(bp + 208); }
        const float d    = fp16_to_f32_fast(rd_u16(bp));
        const float dmin = fp16_to_f32_fast(rd_u16(bp + 2));
        uint8_t sc[8], mn[8];
        unpack_scales_mins_k4(bp + 4, sc, mn);
        const uint8_t* q = bp + 16;
        const int b32_base = b << 3;

        for (int half = 0; half < 2; ++half) {
            const int c0 = half << 1;
            const int s0 = b32_base + (half << 2);
            const uint8_t* q0 = q + (c0 << 5);
            const uint8_t* q1 = q0 + 32;
            uint8x16_t r0a = vld1q_u8(q0 +  0), r0b = vld1q_u8(q0 + 16);
            uint8x16_t r1a = vld1q_u8(q1 +  0), r1b = vld1q_u8(q1 + 16);
            int8x16_t lo0a = vreinterpretq_s8_u8(vandq_u8(r0a, mask0f));
            int8x16_t lo0b = vreinterpretq_s8_u8(vandq_u8(r0b, mask0f));
            int8x16_t hi0a = vreinterpretq_s8_u8(vshrq_n_u8(r0a, 4));
            int8x16_t hi0b = vreinterpretq_s8_u8(vshrq_n_u8(r0b, 4));
            int8x16_t lo1a = vreinterpretq_s8_u8(vandq_u8(r1a, mask0f));
            int8x16_t lo1b = vreinterpretq_s8_u8(vandq_u8(r1b, mask0f));
            int8x16_t hi1a = vreinterpretq_s8_u8(vshrq_n_u8(r1a, 4));
            int8x16_t hi1b = vreinterpretq_s8_u8(vshrq_n_u8(r1b, 4));

            const int sb = half << 2;
            const float sc4[4] = { d * (float)sc[sb], d * (float)sc[sb + 1], d * (float)sc[sb + 2], d * (float)sc[sb + 3] };
            const float mn4[4] = { dmin * (float)mn[sb], dmin * (float)mn[sb + 1], dmin * (float)mn[sb + 2], dmin * (float)mn[sb + 3] };
            float32x4_t vd = vld1q_f32(sc4);
            float32x4_t vm = vld1q_f32(mn4);

            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* xp = xt->qs + (s0 << 5);
                int32x4_t p0 = dot32_s8_s8_vec_neon(lo0a, lo0b, xp +  0);
                int32x4_t p1 = dot32_s8_s8_vec_neon(hi0a, hi0b, xp + 32);
                int32x4_t p2 = dot32_s8_s8_vec_neon(lo1a, lo1b, xp + 64);
                int32x4_t p3 = dot32_s8_s8_vec_neon(hi1a, hi1b, xp + 96);
                int32x4_t dots = hsum4x128_s32_neon(p0, p1, p2, p3);
                float32x4_t fxd  = vld1q_f32(xt->d + s0);
                float32x4_t fsum = vcvtq_f32_s32(vld1q_s32(xt->sum32 + s0));
                float32x4_t term = vfmsq_f32(vmulq_f32(vd, vcvtq_f32_s32(dots)), vm, fsum);
                acc[t] = vfmaq_f32(acc[t], fxd, term);
            }
        }
    }
    for (int t = 0; t < B; ++t) out[t] = vaddvq_f32(acc[t]);

#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 144ULL;
        if (b + 1 < nb) { OROCHI_PREFETCH(bp + 144); OROCHI_PREFETCH(bp + 208); }
        const float d    = fp16_to_f32_simd(rd_u16(bp));
        const float dmin = fp16_to_f32_simd(rd_u16(bp + 2));
        uint8_t sc[8], mn[8];
        unpack_scales_mins_k4(bp + 4, sc, mn);
        const uint8_t* q = bp + 16;
        const int b32_base = b << 3;

        for (int half = 0; half < 2; ++half) {
            const int c0 = half << 1;
            const int s0 = b32_base + (half << 2);
            __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + (c0 << 5)));
            __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + ((c0 + 1) << 5)));
            __m256i w0 = _mm256_and_si256(raw0, mask0f);
            __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f);
            __m256i w2 = _mm256_and_si256(raw1, mask0f);
            __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f);
            const int sb = half << 2;
            __m128 vd = _mm_mul_ps(_mm_set1_ps(d),    _mm_set_ps((float)sc[sb + 3], (float)sc[sb + 2], (float)sc[sb + 1], (float)sc[sb + 0]));
            __m128 vm = _mm_mul_ps(_mm_set1_ps(dmin), _mm_set_ps((float)mn[sb + 3], (float)mn[sb + 2], (float)mn[sb + 1], (float)mn[sb + 0]));

            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* xp = xt->qs + (s0 << 5);
                __m256i p0 = dot32_u8_i8_vec_avx2(w0, xp +  0, ones16);
                __m256i p1 = dot32_u8_i8_vec_avx2(w1, xp + 32, ones16);
                __m256i p2 = dot32_u8_i8_vec_avx2(w2, xp + 64, ones16);
                __m256i p3 = dot32_u8_i8_vec_avx2(w3, xp + 96, ones16);
                __m128i dots = hsum4x256_i32(p0, p1, p2, p3);
                __m128 fxd  = _mm_loadu_ps(xt->d + s0);
                __m128 fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0)));
                __m128 term = _mm_fnmadd_ps(vm, fsum, _mm_mul_ps(vd, _mm_cvtepi32_ps(dots)));
                acc[t] = _mm_fmadd_ps(fxd, term, acc[t]);
            }
        }
    }
    for (int t = 0; t < B; ++t) out[t] = hsum128_f32(acc[t]);

#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 144ULL;
        const float d    = fp16_to_f32_fast(rd_u16(bp));
        const float dmin = fp16_to_f32_fast(rd_u16(bp + 2));
        uint8_t sc[8], mn[8];
        unpack_scales_mins_k4(bp + 4, sc, mn);
        const uint8_t* q = bp + 16;
        const int b32_base = b << 3;
        for (int c = 0; c < 4; ++c) {
            const uint8_t* qc = q + (c << 5);
            const int s0 = b32_base + (c << 1), s1 = s0 + 1;
            const float d0 = d * (float)sc[c << 1], d1 = d * (float)sc[(c << 1) + 1];
            const float m0 = dmin * (float)mn[c << 1], m1 = dmin * (float)mn[(c << 1) + 1];
            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* x0 = xt->qs + (s0 << 5);
                const int8_t* x1 = xt->qs + (s1 << 5);
                int32_t dot0 = 0, dot1 = 0;
                for (int l = 0; l < 32; ++l) {
                    dot0 += (int)(qc[l] & 0x0F) * (int)x0[l];
                    dot1 += (int)(qc[l] >> 4)   * (int)x1[l];
                }
                acc[t] += xt->d[s0] * (d0 * (float)dot0 - m0 * (float)xt->sum32[s0]) +
                          xt->d[s1] * (d1 * (float)dot1 - m1 * (float)xt->sum32[s1]);
            }
        }
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

template<int B>
static inline void dot1xB_q4_0(const uint8_t* __restrict__ row, int K,
                               const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot1xB_q4_0_avx512_vnni<B>(row, K, xs, out); return; }
#endif
    const int nb = K >> 5;

#if defined(OROCHI_ARCH_ARM64)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        if (b + 4 < nb) OROCHI_PREFETCH(bp + 72);
        const float wd_arr[4] = {
            fp16_to_f32_fast(rd_u16(bp +  0)), fp16_to_f32_fast(rd_u16(bp + 18)),
            fp16_to_f32_fast(rd_u16(bp + 36)), fp16_to_f32_fast(rd_u16(bp + 54))
        };
        float32x4_t wd = vld1q_f32(wd_arr);
        uint8x16_t r0 = vld1q_u8(bp +  2), r1 = vld1q_u8(bp + 20);
        uint8x16_t r2 = vld1q_u8(bp + 38), r3 = vld1q_u8(bp + 56);
        int8x16_t w0a = vreinterpretq_s8_u8(vandq_u8(r0, mask0f)), w0b = vreinterpretq_s8_u8(vshrq_n_u8(r0, 4));
        int8x16_t w1a = vreinterpretq_s8_u8(vandq_u8(r1, mask0f)), w1b = vreinterpretq_s8_u8(vshrq_n_u8(r1, 4));
        int8x16_t w2a = vreinterpretq_s8_u8(vandq_u8(r2, mask0f)), w2b = vreinterpretq_s8_u8(vshrq_n_u8(r2, 4));
        int8x16_t w3a = vreinterpretq_s8_u8(vandq_u8(r3, mask0f)), w3b = vreinterpretq_s8_u8(vshrq_n_u8(r3, 4));

        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xp = xt->qs + (b << 5);
            int32x4_t p0 = dot32_s8_s8_vec_neon(w0a, w0b, xp +  0);
            int32x4_t p1 = dot32_s8_s8_vec_neon(w1a, w1b, xp + 32);
            int32x4_t p2 = dot32_s8_s8_vec_neon(w2a, w2b, xp + 64);
            int32x4_t p3 = dot32_s8_s8_vec_neon(w3a, w3b, xp + 96);
            int32x4_t dots = hsum4x128_s32_neon(p0, p1, p2, p3);
            int32x4_t s32  = vld1q_s32(xt->sum32 + b);
            int32x4_t adj  = vsubq_s32(dots, vshlq_n_s32(s32, 3));
            acc[t] = vfmaq_f32(acc[t], vmulq_f32(wd, vld1q_f32(xt->d + b)), vcvtq_f32_s32(adj));
        }
    }
    for (int t = 0; t < B; ++t) out[t] = vaddvq_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        uint8x16_t raw = vld1q_u8(bp + 2);
        int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(raw, mask0f));
        int8x16_t w1 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            int32_t dot = vaddvq_s32(dot32_s8_s8_vec_neon(w0, w1, xt->qs + (b << 5)));
            out[t] += d * xt->d[b] * (float)(dot - 8 * xt->sum32[b]);
        }
    }

#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        if (b + 4 < nb) OROCHI_PREFETCH(bp + 72);
        __m128 wd = _mm_set_ps(fp16_to_f32_simd(rd_u16(bp + 54)), fp16_to_f32_simd(rd_u16(bp + 36)),
                               fp16_to_f32_simd(rd_u16(bp + 18)), fp16_to_f32_simd(rd_u16(bp +  0)));
        auto unpack32 = [&](const uint8_t* p) -> __m256i {
            __m128i r = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r, mask0f)),
                                           _mm_and_si128(_mm_srli_epi16(r, 4), mask0f), 1);
        };
        __m256i w0 = unpack32(bp +  2), w1 = unpack32(bp + 20);
        __m256i w2 = unpack32(bp + 38), w3 = unpack32(bp + 56);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xp = xt->qs + (b << 5);
            __m256i p0 = dot32_u8_i8_vec_avx2(w0, xp +  0, ones16);
            __m256i p1 = dot32_u8_i8_vec_avx2(w1, xp + 32, ones16);
            __m256i p2 = dot32_u8_i8_vec_avx2(w2, xp + 64, ones16);
            __m256i p3 = dot32_u8_i8_vec_avx2(w3, xp + 96, ones16);
            __m128i dots = hsum4x256_i32(p0, p1, p2, p3);
            __m128i s32  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b));
            __m128i adj  = _mm_sub_epi32(dots, _mm_slli_epi32(s32, 3));
            acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, _mm_loadu_ps(xt->d + b)), _mm_cvtepi32_ps(adj), acc[t]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = hsum128_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        const float d = fp16_to_f32_simd(rd_u16(bp));
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
        __m256i wu = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(raw, mask0f)),
                                             _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), 1);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            int32_t dot = hsum256_i32(dot32_u8_i8_vec_avx2(wu, xt->qs + (b << 5), ones16));
            out[t] += d * xt->d[b] * (float)(dot - 8 * xt->sum32[b]);
        }
    }

#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xq = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 16; ++j)
                s += (int)(qs[j] & 0x0F) * (int)xq[j] + (int)(qs[j] >> 4) * (int)xq[j + 16];
            acc[t] += d * xt->d[b] * (float)(s - 8 * xt->sum32[b]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

template<int B>
static inline void dot1xB_q5_k(const uint8_t* __restrict__ row, int K,
                               const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot1xB_q5_k_avx512_vnni<B>(row, K, xs, out); return; }
#endif
    const int nb = K >> 8;

#if defined(OROCHI_ARCH_ARM64)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const uint8x16_t v16    = vdupq_n_u8(16);
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 176ULL;
        if (b + 1 < nb) { OROCHI_PREFETCH(bp + 176); OROCHI_PREFETCH(bp + 240); }
        const float d    = fp16_to_f32_fast(rd_u16(bp));
        const float dmin = fp16_to_f32_fast(rd_u16(bp + 2));
        uint8_t sc[8], mn[8];
        unpack_scales_mins_k4(bp + 4, sc, mn);
        uint8x16_t h0 = vld1q_u8(bp + 16);
        uint8x16_t h1 = vld1q_u8(bp + 32);
        const uint8_t* ql = bp + 48;
        const int b32_base = b << 3;

        for (int half = 0; half < 2; ++half) {
            const int c0 = half << 1;
            const int c1 = c0 + 1;
            const int s0 = b32_base + (half << 2);

            uint8x16_t r0a = vld1q_u8(ql + (c0 << 5) +  0), r0b = vld1q_u8(ql + (c0 << 5) + 16);
            uint8x16_t r1a = vld1q_u8(ql + (c1 << 5) +  0), r1b = vld1q_u8(ql + (c1 << 5) + 16);
            uint8x16_t m0l = vdupq_n_u8((uint8_t)(1u << (2 * c0))), m0h = vdupq_n_u8((uint8_t)(2u << (2 * c0)));
            uint8x16_t m1l = vdupq_n_u8((uint8_t)(1u << (2 * c1))), m1h = vdupq_n_u8((uint8_t)(2u << (2 * c1)));

            int8x16_t lo0a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r0a, mask0f), vandq_u8(vtstq_u8(h0, m0l), v16)));
            int8x16_t lo0b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r0b, mask0f), vandq_u8(vtstq_u8(h1, m0l), v16)));
            int8x16_t hi0a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r0a, 4),    vandq_u8(vtstq_u8(h0, m0h), v16)));
            int8x16_t hi0b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r0b, 4),    vandq_u8(vtstq_u8(h1, m0h), v16)));
            int8x16_t lo1a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r1a, mask0f), vandq_u8(vtstq_u8(h0, m1l), v16)));
            int8x16_t lo1b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r1b, mask0f), vandq_u8(vtstq_u8(h1, m1l), v16)));
            int8x16_t hi1a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r1a, 4),    vandq_u8(vtstq_u8(h0, m1h), v16)));
            int8x16_t hi1b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r1b, 4),    vandq_u8(vtstq_u8(h1, m1h), v16)));

            const int sb = half << 2;
            const float sc4[4] = { d * (float)sc[sb], d * (float)sc[sb + 1], d * (float)sc[sb + 2], d * (float)sc[sb + 3] };
            const float mn4[4] = { dmin * (float)mn[sb], dmin * (float)mn[sb + 1], dmin * (float)mn[sb + 2], dmin * (float)mn[sb + 3] };
            float32x4_t vd = vld1q_f32(sc4);
            float32x4_t vm = vld1q_f32(mn4);

            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* xp = xt->qs + (s0 << 5);
                int32x4_t p0 = dot32_s8_s8_vec_neon(lo0a, lo0b, xp +  0);
                int32x4_t p1 = dot32_s8_s8_vec_neon(hi0a, hi0b, xp + 32);
                int32x4_t p2 = dot32_s8_s8_vec_neon(lo1a, lo1b, xp + 64);
                int32x4_t p3 = dot32_s8_s8_vec_neon(hi1a, hi1b, xp + 96);
                int32x4_t dots = hsum4x128_s32_neon(p0, p1, p2, p3);
                float32x4_t fxd  = vld1q_f32(xt->d + s0);
                float32x4_t fsum = vcvtq_f32_s32(vld1q_s32(xt->sum32 + s0));
                float32x4_t term = vfmsq_f32(vmulq_f32(vd, vcvtq_f32_s32(dots)), vm, fsum);
                acc[t] = vfmaq_f32(acc[t], fxd, term);
            }
        }
    }
    for (int t = 0; t < B; ++t) out[t] = vaddvq_f32(acc[t]);

#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i v16    = _mm256_set1_epi8(16);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 176ULL;
        if (b + 1 < nb) { OROCHI_PREFETCH(bp + 176); OROCHI_PREFETCH(bp + 240); }
        const float d    = fp16_to_f32_simd(rd_u16(bp));
        const float dmin = fp16_to_f32_simd(rd_u16(bp + 2));
        uint8_t sc[8], mn[8];
        unpack_scales_mins_k4(bp + 4, sc, mn);
        const __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16));
        const uint8_t* ql = bp + 48;
        const int b32_base = b << 3;

        // Exact 2-op shift+mask high-bit unpack (bit k -> bit 4 masked by 0x10; zero cross-byte leak since |shift|<=4!)
        {
            const int s0 = b32_base;
            __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql +  0));
            __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            __m256i w0 = _mm256_or_si256(_mm256_and_si256(raw0, mask0f),                      _mm256_and_si256(_mm256_slli_epi16(vh, 4), v16));
            __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f), _mm256_and_si256(_mm256_slli_epi16(vh, 3), v16));
            __m256i w2 = _mm256_or_si256(_mm256_and_si256(raw1, mask0f),                      _mm256_and_si256(_mm256_slli_epi16(vh, 2), v16));
            __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f), _mm256_and_si256(_mm256_slli_epi16(vh, 1), v16));
            __m128 vd = _mm_mul_ps(_mm_set1_ps(d),    _mm_set_ps((float)sc[3], (float)sc[2], (float)sc[1], (float)sc[0]));
            __m128 vm = _mm_mul_ps(_mm_set1_ps(dmin), _mm_set_ps((float)mn[3], (float)mn[2], (float)mn[1], (float)mn[0]));

            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* xp = xt->qs + (s0 << 5);
                __m128i dots = hsum4x256_i32(
                    dot32_u8_i8_vec_avx2(w0, xp +  0, ones16),
                    dot32_u8_i8_vec_avx2(w1, xp + 32, ones16),
                    dot32_u8_i8_vec_avx2(w2, xp + 64, ones16),
                    dot32_u8_i8_vec_avx2(w3, xp + 96, ones16));
                __m128 fxd  = _mm_loadu_ps(xt->d + s0);
                __m128 fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0)));
                __m128 term = _mm_fnmadd_ps(vm, fsum, _mm_mul_ps(vd, _mm_cvtepi32_ps(dots)));
                acc[t] = _mm_fmadd_ps(fxd, term, acc[t]);
            }
        }
        {
            const int s0 = b32_base + 4;
            __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 64));
            __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 96));
            __m256i w0 = _mm256_or_si256(_mm256_and_si256(raw0, mask0f),                      _mm256_and_si256(vh, v16));
            __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f), _mm256_and_si256(_mm256_srli_epi16(vh, 1), v16));
            __m256i w2 = _mm256_or_si256(_mm256_and_si256(raw1, mask0f),                      _mm256_and_si256(_mm256_srli_epi16(vh, 2), v16));
            __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f), _mm256_and_si256(_mm256_srli_epi16(vh, 3), v16));
            __m128 vd = _mm_mul_ps(_mm_set1_ps(d),    _mm_set_ps((float)sc[7], (float)sc[6], (float)sc[5], (float)sc[4]));
            __m128 vm = _mm_mul_ps(_mm_set1_ps(dmin), _mm_set_ps((float)mn[7], (float)mn[6], (float)mn[5], (float)mn[4]));

            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* xp = xt->qs + (s0 << 5);
                __m128i dots = hsum4x256_i32(
                    dot32_u8_i8_vec_avx2(w0, xp +  0, ones16),
                    dot32_u8_i8_vec_avx2(w1, xp + 32, ones16),
                    dot32_u8_i8_vec_avx2(w2, xp + 64, ones16),
                    dot32_u8_i8_vec_avx2(w3, xp + 96, ones16));
                __m128 fxd  = _mm_loadu_ps(xt->d + s0);
                __m128 fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0)));
                __m128 term = _mm_fnmadd_ps(vm, fsum, _mm_mul_ps(vd, _mm_cvtepi32_ps(dots)));
                acc[t] = _mm_fmadd_ps(fxd, term, acc[t]);
            }
        }
    }
    for (int t = 0; t < B; ++t) out[t] = hsum128_f32(acc[t]);

#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 176ULL;
        const float d    = fp16_to_f32_fast(rd_u16(bp));
        const float dmin = fp16_to_f32_fast(rd_u16(bp + 2));
        uint8_t sc[8], mn[8];
        unpack_scales_mins_k4(bp + 4, sc, mn);
        const uint8_t* qh = bp + 16;
        const uint8_t* ql = bp + 48;
        const int b32_base = b << 3;
        for (int c = 0; c < 4; ++c) {
            const uint8_t* qc = ql + (c << 5);
            const uint8_t u1 = (uint8_t)(1u << (2 * c)), u2 = (uint8_t)(2u << (2 * c));
            const int s0 = b32_base + (c << 1), s1 = s0 + 1;
            const float d0 = d * (float)sc[c << 1], d1 = d * (float)sc[(c << 1) + 1];
            const float m0 = dmin * (float)mn[c << 1], m1 = dmin * (float)mn[(c << 1) + 1];
            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* x0 = xt->qs + (s0 << 5);
                const int8_t* x1 = xt->qs + (s1 << 5);
                int32_t dot0 = 0, dot1 = 0;
                for (int l = 0; l < 32; ++l) {
                    int w0 = (int)(qc[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                    int w1 = (int)(qc[l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                    dot0 += w0 * (int)x0[l];
                    dot1 += w1 * (int)x1[l];
                }
                acc[t] += xt->d[s0] * (d0 * (float)dot0 - m0 * (float)xt->sum32[s0]) +
                          xt->d[s1] * (d1 * (float)dot1 - m1 * (float)xt->sum32[s1]);
            }
        }
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

template<int B>
static inline void dot1xB_q6_k(const uint8_t* __restrict__ row, int K,
                               const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot1xB_q6_k_avx512_vnni<B>(row, K, xs, out); return; }
#endif
    const int nb = K >> 8;

#if defined(OROCHI_ARCH_ARM64)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const int8x16_t  v32 = vdupq_n_s8(32);
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 210ULL;
        if (b + 1 < nb) { OROCHI_PREFETCH(bp + 210); OROCHI_PREFETCH(bp + 274); }
        const uint8_t* ql = bp;
        const uint8_t* qh = bp + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
        const float d = fp16_to_f32_fast(rd_u16(bp + 208));

        for (int h = 0; h < 2; ++h) {
            const int b32 = (b << 3) + (h << 2);
            uint8x16_t ql0a = vld1q_u8(ql +  0), ql0b = vld1q_u8(ql + 16);
            uint8x16_t ql1a = vld1q_u8(ql + 32), ql1b = vld1q_u8(ql + 48);
            uint8x16_t qha  = vld1q_u8(qh +  0), qhb  = vld1q_u8(qh + 16);

            int8x16_t q1a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0a, m0f), vshlq_n_u8(vandq_u8(qha, m03), 4))), v32);
            int8x16_t q1b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0b, m0f), vshlq_n_u8(vandq_u8(qhb, m03), 4))), v32);
            int8x16_t q2a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1a, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qha, 2), m03), 4))), v32);
            int8x16_t q2b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1b, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhb, 2), m03), 4))), v32);
            int8x16_t q3a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0a, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qha, 4), m03), 4))), v32);
            int8x16_t q3b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0b, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhb, 4), m03), 4))), v32);
            int8x16_t q4a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1a, 4), vshlq_n_u8(vshrq_n_u8(qha, 6), 4))), v32);
            int8x16_t q4b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1b, 4), vshlq_n_u8(vshrq_n_u8(qhb, 6), 4))), v32);

            const float fsc0_a[4] = { d * (float)sc[0], d * (float)sc[1], d * (float)sc[2], d * (float)sc[3] };
            const float fsc1_a[4] = { d * (float)sc[4], d * (float)sc[5], d * (float)sc[6], d * (float)sc[7] };
            float32x4_t fsc0 = vld1q_f32(fsc0_a);
            float32x4_t fsc1 = vld1q_f32(fsc1_a);

            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* xp = xt->qs + (b32 << 5);
                int32x4_t d01 = hsum4x128_s32_neon(
                    dot16_s8_s8_vec_neon(q1a, vld1q_s8(xp +  0)),
                    dot16_s8_s8_vec_neon(q1b, vld1q_s8(xp + 16)),
                    dot16_s8_s8_vec_neon(q2a, vld1q_s8(xp + 32)),
                    dot16_s8_s8_vec_neon(q2b, vld1q_s8(xp + 48)));
                int32x4_t d23 = hsum4x128_s32_neon(
                    dot16_s8_s8_vec_neon(q3a, vld1q_s8(xp + 64)),
                    dot16_s8_s8_vec_neon(q3b, vld1q_s8(xp + 80)),
                    dot16_s8_s8_vec_neon(q4a, vld1q_s8(xp + 96)),
                    dot16_s8_s8_vec_neon(q4b, vld1q_s8(xp + 112)));
                float32x4_t xd = vld1q_f32(xt->d + b32);
                float32x4_t xd01 = vzip1q_f32(xd, xd); // [d0, d0, d1, d1]
                float32x4_t xd23 = vzip2q_f32(xd, xd); // [d2, d2, d3, d3]
                acc[t] = vfmaq_f32(acc[t], vmulq_f32(fsc0, xd01), vcvtq_f32_s32(d01));
                acc[t] = vfmaq_f32(acc[t], vmulq_f32(fsc1, xd23), vcvtq_f32_s32(d23));
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
    for (int t = 0; t < B; ++t) out[t] = vaddvq_f32(acc[t]);

#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m128i v32 = _mm_set1_epi32(32);
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();

    auto hsum2x256_to_4 = [](__m256i p0, __m256i p1) -> __m128i {
        __m128i a = _mm256_castsi256_si128(p0), b = _mm256_extracti128_si256(p0, 1);
        __m128i c = _mm256_castsi256_si128(p1), e = _mm256_extracti128_si256(p1, 1);
        return _mm_hadd_epi32(_mm_hadd_epi32(a, b), _mm_hadd_epi32(c, e));
    };

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 210ULL;
        if (b + 1 < nb) { OROCHI_PREFETCH(bp + 210); OROCHI_PREFETCH(bp + 274); }
        const uint8_t* ql = bp;
        const uint8_t* qh = bp + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
        const float d = fp16_to_f32_simd(rd_u16(bp + 208));

        for (int h = 0; h < 2; ++h) {
            const int b32 = (b << 3) + (h << 2);
            __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql +  0));
            __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
            __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql0, m0f),
                                         _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4));
            __m256i u2 = _mm256_or_si256(_mm256_and_si256(ql1, m0f),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4));
            __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4));
            __m256i u4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4));
            __m128 fsc0 = _mm_mul_ps(_mm_set1_ps(d), _mm_set_ps((float)sc[3], (float)sc[2], (float)sc[1], (float)sc[0]));
            __m128 fsc1 = _mm_mul_ps(_mm_set1_ps(d), _mm_set_ps((float)sc[7], (float)sc[6], (float)sc[5], (float)sc[4]));

            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* xp = xt->qs + (b32 << 5);
                __m256i p0 = dot32_u8_i8_vec_avx2(u1, xp +  0, ones16);
                __m256i p1 = dot32_u8_i8_vec_avx2(u2, xp + 32, ones16);
                __m256i p2 = dot32_u8_i8_vec_avx2(u3, xp + 64, ones16);
                __m256i p3 = dot32_u8_i8_vec_avx2(u4, xp + 96, ones16);
                __m128i d01 = _mm_sub_epi32(hsum2x256_to_4(p0, p1), _mm_mullo_epi32(v32, _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum16 + ((b32 + 0) << 1)))));
                __m128i d23 = _mm_sub_epi32(hsum2x256_to_4(p2, p3), _mm_mullo_epi32(v32, _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum16 + ((b32 + 2) << 1)))));
                __m128 xd = _mm_loadu_ps(xt->d + b32);
                __m128 xd01 = _mm_shuffle_ps(xd, xd, 0x50);
                __m128 xd23 = _mm_shuffle_ps(xd, xd, 0xFA);
                acc[t] = _mm_fmadd_ps(_mm_mul_ps(fsc0, xd01), _mm_cvtepi32_ps(d01), acc[t]);
                acc[t] = _mm_fmadd_ps(_mm_mul_ps(fsc1, xd23), _mm_cvtepi32_ps(d23), acc[t]);
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
    for (int t = 0; t < B; ++t) out[t] = hsum128_f32(acc[t]);

#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 210ULL;
        const uint8_t* ql = bp;
        const uint8_t* qh = bp + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
        const float d = fp16_to_f32_fast(rd_u16(bp + 208));
        for (int h = 0; h < 2; ++h) {
            int8_t qv[4][32];
            for (int l = 0; l < 32; ++l) {
                qv[0][l] = (int8_t)((int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                qv[1][l] = (int8_t)((int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                qv[2][l] = (int8_t)((int)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32);
                qv[3][l] = (int8_t)((int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
            const int b32 = (b << 3) + (h << 2);
            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                float bsum = 0.0f;
                for (int g = 0; g < 4; ++g) {
                    const int s32 = b32 + g;
                    const int8_t* xp = xt->qs + (s32 << 5);
                    int32_t d0 = 0, d1 = 0;
                    for (int l = 0; l < 16; ++l) d0 += (int)qv[g][l] * (int)xp[l];
                    for (int l = 16; l < 32; ++l) d1 += (int)qv[g][l] * (int)xp[l];
                    bsum += (float)(d0 * (int)sc[2 * g] + d1 * (int)sc[2 * g + 1]) * xt->d[s32];
                }
                acc[t] += d * bsum;
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

template<int B>
static inline void dot1xB_q8_0(const uint8_t* __restrict__ row, int K,
                               const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot1xB_q8_0_avx512_vnni<B>(row, K, xs, out); return; }
#endif
    const int nb = K >> 5;

#if defined(OROCHI_ARCH_ARM64)
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 34ULL;
        if (b + 4 < nb) OROCHI_PREFETCH(bp + 136);
        const float wd_arr[4] = {
            fp16_to_f32_fast(rd_u16(bp +   0)), fp16_to_f32_fast(rd_u16(bp +  34)),
            fp16_to_f32_fast(rd_u16(bp +  68)), fp16_to_f32_fast(rd_u16(bp + 102))
        };
        float32x4_t wd = vld1q_f32(wd_arr);
        int8x16_t w0a = vld1q_s8(reinterpret_cast<const int8_t*>(bp +   2)), w0b = vld1q_s8(reinterpret_cast<const int8_t*>(bp +  18));
        int8x16_t w1a = vld1q_s8(reinterpret_cast<const int8_t*>(bp +  36)), w1b = vld1q_s8(reinterpret_cast<const int8_t*>(bp +  52));
        int8x16_t w2a = vld1q_s8(reinterpret_cast<const int8_t*>(bp +  70)), w2b = vld1q_s8(reinterpret_cast<const int8_t*>(bp +  86));
        int8x16_t w3a = vld1q_s8(reinterpret_cast<const int8_t*>(bp + 104)), w3b = vld1q_s8(reinterpret_cast<const int8_t*>(bp + 120));
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xp = xt->qs + (b << 5);
            int32x4_t p0 = dot32_s8_s8_vec_neon(w0a, w0b, xp +  0);
            int32x4_t p1 = dot32_s8_s8_vec_neon(w1a, w1b, xp + 32);
            int32x4_t p2 = dot32_s8_s8_vec_neon(w2a, w2b, xp + 64);
            int32x4_t p3 = dot32_s8_s8_vec_neon(w3a, w3b, xp + 96);
            int32x4_t dots = hsum4x128_s32_neon(p0, p1, p2, p3);
            acc[t] = vfmaq_f32(acc[t], vmulq_f32(wd, vld1q_f32(xt->d + b)), vcvtq_f32_s32(dots));
        }
    }
    for (int t = 0; t < B; ++t) out[t] = vaddvq_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 34ULL;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        int8x16_t w0 = vld1q_s8(reinterpret_cast<const int8_t*>(bp + 2));
        int8x16_t w1 = vld1q_s8(reinterpret_cast<const int8_t*>(bp + 18));
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            int32_t dot = vaddvq_s32(dot32_s8_s8_vec_neon(w0, w1, xt->qs + (b << 5)));
            out[t] += d * xt->d[b] * (float)dot;
        }
    }

#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 34ULL;
        if (b + 4 < nb) OROCHI_PREFETCH(bp + 136);
        __m128 wd = _mm_set_ps(fp16_to_f32_simd(rd_u16(bp + 102)), fp16_to_f32_simd(rd_u16(bp + 68)),
                               fp16_to_f32_simd(rd_u16(bp +  34)), fp16_to_f32_simd(rd_u16(bp +  0)));
        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp +   2));
        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp +  36));
        __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp +  70));
        __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 104));
        __m256i aw0 = _mm256_sign_epi8(w0, w0), aw1 = _mm256_sign_epi8(w1, w1);
        __m256i aw2 = _mm256_sign_epi8(w2, w2), aw3 = _mm256_sign_epi8(w3, w3);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xp = xt->qs + (b << 5);
            __m256i p0 = dot32_i8_i8_vec_avx2(w0, aw0, xp +  0, ones16);
            __m256i p1 = dot32_i8_i8_vec_avx2(w1, aw1, xp + 32, ones16);
            __m256i p2 = dot32_i8_i8_vec_avx2(w2, aw2, xp + 64, ones16);
            __m256i p3 = dot32_i8_i8_vec_avx2(w3, aw3, xp + 96, ones16);
            __m128i dots = hsum4x256_i32(p0, p1, p2, p3);
            acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, _mm_loadu_ps(xt->d + b)), _mm_cvtepi32_ps(dots), acc[t]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = hsum128_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 34ULL;
        const float d = fp16_to_f32_simd(rd_u16(bp));
        __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2));
        __m256i aw = _mm256_sign_epi8(wv, wv);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            int32_t dot = hsum256_i32(dot32_i8_i8_vec_avx2(wv, aw, xt->qs + (b << 5), ones16));
            out[t] += d * xt->d[b] * (float)dot;
        }
    }

#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 34ULL;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const int8_t* wq = reinterpret_cast<const int8_t*>(bp + 2);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xq = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 32; ++j) s += (int)wq[j] * (int)xq[j];
            acc[t] += d * xt->d[b] * (float)s;
        }
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

#if defined(OROCHI_ARCH_ARM64)
static inline void neon_unpack32_q5_0(const uint8_t* bp, uint8x16_t mask0f, uint8x16_t v16,
                                      uint8x16_t shuf_lo, uint8x16_t shuf_hi, uint8x16_t bit_m,
                                      int8x16_t& w0, int8x16_t& w1) {
    uint8x16_t rv = vld1q_u8(bp + 6);
    uint8x16_t qhv = vreinterpretq_u8_u32(vdupq_n_u32(rd_u32(bp + 2)));
    uint8x16_t h0 = vandq_u8(vtstq_u8(vqtbl1q_u8(qhv, shuf_lo), bit_m), v16);
    uint8x16_t h1 = vandq_u8(vtstq_u8(vqtbl1q_u8(qhv, shuf_hi), bit_m), v16);
    w0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(rv, mask0f), h0));
    w1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(rv, 4),    h1));
}

static inline void neon_unpack32_q5_1(const uint8_t* bp, uint8x16_t mask0f, uint8x16_t v16,
                                      uint8x16_t shuf_lo, uint8x16_t shuf_hi, uint8x16_t bit_m,
                                      int8x16_t& w0, int8x16_t& w1) {
    uint8x16_t rv = vld1q_u8(bp + 8);
    uint8x16_t qhv = vreinterpretq_u8_u32(vdupq_n_u32(rd_u32(bp + 4)));
    uint8x16_t h0 = vandq_u8(vtstq_u8(vqtbl1q_u8(qhv, shuf_lo), bit_m), v16);
    uint8x16_t h1 = vandq_u8(vtstq_u8(vqtbl1q_u8(qhv, shuf_hi), bit_m), v16);
    w0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(rv, mask0f), h0));
    w1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(rv, 4),    h1));
}
#endif

template<int B>
static inline void dot1xB_q5_1(const uint8_t* __restrict__ row, int K,
                               const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot1xB_q5_1_avx512_vnni<B>(row, K, xs, out); return; }
#endif
    const int nb = K >> 5;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m128i mask0f   = _mm_set1_epi8(0x0F);
    const __m256i ones16   = _mm256_set1_epi16(1);
    const __m256i v16      = _mm256_set1_epi8(16);
    const __m256i shuf_qh  = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bit_mask = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128,
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128);
    auto unpack32_avx2 = [&](const uint8_t* bp) -> __m256i {
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 8));
        __m256i lo_hi = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(raw, mask0f)),
                                                _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), 1);
        __m256i qhv = _mm256_shuffle_epi8(_mm256_set1_epi32((int)rd_u32(bp + 4)), shuf_qh);
        __m256i hb  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, bit_mask), bit_mask), v16);
        return _mm256_or_si256(lo_hi, hb);
    };
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();
    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 24ULL;
        if (b + 4 < nb) { OROCHI_PREFETCH(bp + 96); OROCHI_PREFETCH(bp + 160); }
        __m128 wd, wm;
#if defined(__F16C__)
        __m128i dm_h = _mm_set_epi32((int)rd_u32(bp + 72), (int)rd_u32(bp + 48),
                                     (int)rd_u32(bp + 24), (int)rd_u32(bp +  0));
        __m256 dm_f  = _mm256_cvtph_ps(dm_h);
        __m128 lo = _mm256_castps256_ps128(dm_f), hi = _mm256_extractf128_ps(dm_f, 1);
        wd = _mm_shuffle_ps(lo, hi, 0x88);
        wm = _mm_shuffle_ps(lo, hi, 0xDD);
#else
        wd = _mm_set_ps(fp16_to_f32_fast(rd_u16(bp + 72)), fp16_to_f32_fast(rd_u16(bp + 48)),
                        fp16_to_f32_fast(rd_u16(bp + 24)), fp16_to_f32_fast(rd_u16(bp +  0)));
        wm = _mm_set_ps(fp16_to_f32_fast(rd_u16(bp + 74)), fp16_to_f32_fast(rd_u16(bp + 50)),
                        fp16_to_f32_fast(rd_u16(bp + 26)), fp16_to_f32_fast(rd_u16(bp +  2)));
#endif
        __m256i w0 = unpack32_avx2(bp +  0);
        __m256i w1 = unpack32_avx2(bp + 24);
        __m256i w2 = unpack32_avx2(bp + 48);
        __m256i w3 = unpack32_avx2(bp + 72);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xp = xt->qs + (b << 5);
            __m128i dots = hsum4x256_i32(
                dot32_u8_i8_vec_avx2(w0, xp +  0, ones16),
                dot32_u8_i8_vec_avx2(w1, xp + 32, ones16),
                dot32_u8_i8_vec_avx2(w2, xp + 64, ones16),
                dot32_u8_i8_vec_avx2(w3, xp + 96, ones16));
            __m128 fxd  = _mm_loadu_ps(xt->d + b);
            __m128 fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b)));
            __m128 term = _mm_fmadd_ps(wd, _mm_cvtepi32_ps(dots), _mm_mul_ps(wm, fsum));
            acc[t] = _mm_fmadd_ps(fxd, term, acc[t]);
        }
    }
    float tail[B];
    for (int t = 0; t < B; ++t) tail[t] = hsum128_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 24ULL;
        const float d = fp16_to_f32_simd(rd_u16(bp));
        const float m = fp16_to_f32_simd(rd_u16(bp + 2));
        __m256i wu = unpack32_avx2(bp);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            int32_t dot = hsum256_i32(dot32_u8_i8_vec_avx2(wu, xt->qs + (b << 5), ones16));
            tail[t] += xt->d[b] * (d * (float)dot + m * (float)xt->sum32[b]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = tail[t];
#elif defined(OROCHI_ARCH_ARM64)
    const uint8x16_t mask0f  = vdupq_n_u8(0x0F);
    const uint8x16_t v16     = vdupq_n_u8(16);
    const uint8_t shuf_lo_a[16] = { 0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1 };
    const uint8_t shuf_hi_a[16] = { 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3 };
    const uint8_t bit_m_a[16]   = { 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128 };
    const uint8x16_t shuf_lo = vld1q_u8(shuf_lo_a);
    const uint8x16_t shuf_hi = vld1q_u8(shuf_hi_a);
    const uint8x16_t bit_m   = vld1q_u8(bit_m_a);
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);
    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 24ULL;
        if (b + 4 < nb) OROCHI_PREFETCH(bp + 96);
        const float wd_a[4] = {
            fp16_to_f32_fast(rd_u16(bp +  0)), fp16_to_f32_fast(rd_u16(bp + 24)),
            fp16_to_f32_fast(rd_u16(bp + 48)), fp16_to_f32_fast(rd_u16(bp + 72))
        };
        const float wm_a[4] = {
            fp16_to_f32_fast(rd_u16(bp +  2)), fp16_to_f32_fast(rd_u16(bp + 26)),
            fp16_to_f32_fast(rd_u16(bp + 50)), fp16_to_f32_fast(rd_u16(bp + 74))
        };
        float32x4_t wd = vld1q_f32(wd_a), wm = vld1q_f32(wm_a);
        int8x16_t w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
        neon_unpack32_q5_1(bp +  0, mask0f, v16, shuf_lo, shuf_hi, bit_m, w0a, w0b);
        neon_unpack32_q5_1(bp + 24, mask0f, v16, shuf_lo, shuf_hi, bit_m, w1a, w1b);
        neon_unpack32_q5_1(bp + 48, mask0f, v16, shuf_lo, shuf_hi, bit_m, w2a, w2b);
        neon_unpack32_q5_1(bp + 72, mask0f, v16, shuf_lo, shuf_hi, bit_m, w3a, w3b);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xp = xt->qs + (b << 5);
            int32x4_t dots = hsum4x128_s32_neon(
                dot32_s8_s8_vec_neon(w0a, w0b, xp +  0),
                dot32_s8_s8_vec_neon(w1a, w1b, xp + 32),
                dot32_s8_s8_vec_neon(w2a, w2b, xp + 64),
                dot32_s8_s8_vec_neon(w3a, w3b, xp + 96));
            float32x4_t fxd  = vld1q_f32(xt->d + b);
            float32x4_t fsum = vcvtq_f32_s32(vld1q_s32(xt->sum32 + b));
            float32x4_t term = vfmaq_f32(vmulq_f32(wm, fsum), wd, vcvtq_f32_s32(dots));
            acc[t] = vfmaq_f32(acc[t], fxd, term);
        }
    }
    float tail[B];
    for (int t = 0; t < B; ++t) tail[t] = vaddvq_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 24ULL;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const float m = fp16_to_f32_fast(rd_u16(bp + 2));
        int8x16_t w0, w1;
        neon_unpack32_q5_1(bp, mask0f, v16, shuf_lo, shuf_hi, bit_m, w0, w1);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            int32_t dot = vaddvq_s32(dot32_s8_s8_vec_neon(w0, w1, xt->qs + (b << 5)));
            tail[t] += xt->d[b] * (d * (float)dot + m * (float)xt->sum32[b]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = tail[t];
#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 24ULL;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const float m = fp16_to_f32_fast(rd_u16(bp + 2));
        const uint32_t qh = rd_u32(bp + 4);
        const uint8_t* qs = bp + 8;
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xq = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) {
                int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                s += w0 * (int)xq[j] + w1 * (int)xq[j + 16];
            }
            acc[t] += xt->d[b] * (d * (float)s + m * (float)xt->sum32[b]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

template<int B>
static inline void dot1xB_q5_0(const uint8_t* __restrict__ row, int K,
                               const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot1xB_q5_0_avx512_vnni<B>(row, K, xs, out); return; }
#endif
    const int nb = K >> 5;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m128i mask0f   = _mm_set1_epi8(0x0F);
    const __m256i ones16   = _mm256_set1_epi16(1);
    const __m256i v16      = _mm256_set1_epi8(16);
    const __m256i shuf_qh  = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bit_mask = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128,
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128);
    auto unpack32_avx2 = [&](const uint8_t* bp) -> __m256i {
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 6));
        __m256i lo_hi = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(raw, mask0f)),
                                                _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), 1);
        __m256i qhv = _mm256_shuffle_epi8(_mm256_set1_epi32((int)rd_u32(bp + 2)), shuf_qh);
        __m256i hb  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, bit_mask), bit_mask), v16);
        return _mm256_or_si256(lo_hi, hb);
    };
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();
    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 22ULL;
        if (b + 4 < nb) { OROCHI_PREFETCH(bp + 88); OROCHI_PREFETCH(bp + 152); }
#if defined(__F16C__)
        uint64_t h4 = (uint64_t)rd_u16(bp +  0)
                    | ((uint64_t)rd_u16(bp + 22) << 16)
                    | ((uint64_t)rd_u16(bp + 44) << 32)
                    | ((uint64_t)rd_u16(bp + 66) << 48);
        __m128 wd = _mm_cvtph_ps(_mm_cvtsi64_si128((long long)h4));
#else
        __m128 wd = _mm_set_ps(fp16_to_f32_fast(rd_u16(bp + 66)), fp16_to_f32_fast(rd_u16(bp + 44)),
                               fp16_to_f32_fast(rd_u16(bp + 22)), fp16_to_f32_fast(rd_u16(bp +  0)));
#endif
        __m256i w0 = unpack32_avx2(bp +  0);
        __m256i w1 = unpack32_avx2(bp + 22);
        __m256i w2 = unpack32_avx2(bp + 44);
        __m256i w3 = unpack32_avx2(bp + 66);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xp = xt->qs + (b << 5);
            __m128i dots = hsum4x256_i32(
                dot32_u8_i8_vec_avx2(w0, xp +  0, ones16),
                dot32_u8_i8_vec_avx2(w1, xp + 32, ones16),
                dot32_u8_i8_vec_avx2(w2, xp + 64, ones16),
                dot32_u8_i8_vec_avx2(w3, xp + 96, ones16));
            __m128i s32 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b));
            __m128i adj = _mm_sub_epi32(dots, _mm_slli_epi32(s32, 4));
            acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, _mm_loadu_ps(xt->d + b)), _mm_cvtepi32_ps(adj), acc[t]);
        }
    }
    float tail[B];
    for (int t = 0; t < B; ++t) tail[t] = hsum128_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 22ULL;
        const float d = fp16_to_f32_simd(rd_u16(bp));
        __m256i wu = unpack32_avx2(bp);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            int32_t dot = hsum256_i32(dot32_u8_i8_vec_avx2(wu, xt->qs + (b << 5), ones16));
            tail[t] += d * xt->d[b] * (float)(dot - 16 * xt->sum32[b]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = tail[t];
#elif defined(OROCHI_ARCH_ARM64)
    const uint8x16_t mask0f  = vdupq_n_u8(0x0F);
    const uint8x16_t v16     = vdupq_n_u8(16);
    const uint8_t shuf_lo_a[16] = { 0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1 };
    const uint8_t shuf_hi_a[16] = { 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3 };
    const uint8_t bit_m_a[16]   = { 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128 };
    const uint8x16_t shuf_lo = vld1q_u8(shuf_lo_a);
    const uint8x16_t shuf_hi = vld1q_u8(shuf_hi_a);
    const uint8x16_t bit_m   = vld1q_u8(bit_m_a);
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);
    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 22ULL;
        if (b + 4 < nb) OROCHI_PREFETCH(bp + 88);
        const float wd_a[4] = {
            fp16_to_f32_fast(rd_u16(bp +  0)), fp16_to_f32_fast(rd_u16(bp + 22)),
            fp16_to_f32_fast(rd_u16(bp + 44)), fp16_to_f32_fast(rd_u16(bp + 66))
        };
        float32x4_t wd = vld1q_f32(wd_a);
        int8x16_t w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
        neon_unpack32_q5_0(bp +  0, mask0f, v16, shuf_lo, shuf_hi, bit_m, w0a, w0b);
        neon_unpack32_q5_0(bp + 22, mask0f, v16, shuf_lo, shuf_hi, bit_m, w1a, w1b);
        neon_unpack32_q5_0(bp + 44, mask0f, v16, shuf_lo, shuf_hi, bit_m, w2a, w2b);
        neon_unpack32_q5_0(bp + 66, mask0f, v16, shuf_lo, shuf_hi, bit_m, w3a, w3b);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xp = xt->qs + (b << 5);
            int32x4_t dots = hsum4x128_s32_neon(
                dot32_s8_s8_vec_neon(w0a, w0b, xp +  0),
                dot32_s8_s8_vec_neon(w1a, w1b, xp + 32),
                dot32_s8_s8_vec_neon(w2a, w2b, xp + 64),
                dot32_s8_s8_vec_neon(w3a, w3b, xp + 96));
            float32x4_t fxd = vld1q_f32(xt->d + b);
            int32x4_t adj   = vsubq_s32(dots, vshlq_n_s32(vld1q_s32(xt->sum32 + b), 4));
            acc[t] = vfmaq_f32(acc[t], vmulq_f32(wd, fxd), vcvtq_f32_s32(adj));
        }
    }
    float tail[B];
    for (int t = 0; t < B; ++t) tail[t] = vaddvq_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 22ULL;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        int8x16_t w0, w1;
        neon_unpack32_q5_0(bp, mask0f, v16, shuf_lo, shuf_hi, bit_m, w0, w1);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            int32_t dot = vaddvq_s32(dot32_s8_s8_vec_neon(w0, w1, xt->qs + (b << 5)));
            tail[t] += d * xt->d[b] * (float)(dot - 16 * xt->sum32[b]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = tail[t];
#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 22ULL;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const uint32_t qh = rd_u32(bp + 2);
        const uint8_t* qs = bp + 6;
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xq = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) {
                int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                s += w0 * (int)xq[j] + w1 * (int)xq[j + 16];
            }
            acc[t] += d * xt->d[b] * (float)(s - 16 * xt->sum32[b]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

template<int B>
static inline void dot1xB_q2_k(const uint8_t* __restrict__ row, int K,
                               const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot1xB_q2_k_avx512_vnni<B>(row, K, xs, out); return; }
#endif
    const int nb = K >> 8;
#if defined(OROCHI_ARCH_ARM64)
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 84ULL;
        if (b + 2 < nb) OROCHI_PREFETCH(bp + 168);
        const uint8_t* scales = bp;
        const uint8_t* qs = bp + 16;
        const float d    = fp16_to_f32_fast(rd_u16(bp + 80));
        const float dmin = fp16_to_f32_fast(rd_u16(bp + 82));
        for (int h = 0; h < 2; ++h) {
            const int b32 = (b << 3) + (h << 2);
            const uint8_t* sc = scales + (h << 3);
            uint8x16_t qa = vld1q_u8(qs + (h << 5));
            uint8x16_t qb = vld1q_u8(qs + (h << 5) + 16);
            int8x16_t q0a = vreinterpretq_s8_u8(vandq_u8(qa, m03)),                q0b = vreinterpretq_s8_u8(vandq_u8(qb, m03));
            int8x16_t q1a = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qa, 2), m03)), q1b = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qb, 2), m03));
            int8x16_t q2a = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qa, 4), m03)), q2b = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qb, 4), m03));
            int8x16_t q3a = vreinterpretq_s8_u8(vshrq_n_u8(qa, 6)),                q3b = vreinterpretq_s8_u8(vshrq_n_u8(qb, 6));
            const float dl0_a[4] = { d*(sc[0]&15), d*(sc[1]&15), d*(sc[2]&15), d*(sc[3]&15) };
            const float ml0_a[4] = { dmin*(sc[0]>>4), dmin*(sc[1]>>4), dmin*(sc[2]>>4), dmin*(sc[3]>>4) };
            const float dl1_a[4] = { d*(sc[4]&15), d*(sc[5]&15), d*(sc[6]&15), d*(sc[7]&15) };
            const float ml1_a[4] = { dmin*(sc[4]>>4), dmin*(sc[5]>>4), dmin*(sc[6]>>4), dmin*(sc[7]>>4) };
            float32x4_t vd0 = vld1q_f32(dl0_a), vm0 = vld1q_f32(ml0_a);
            float32x4_t vd1 = vld1q_f32(dl1_a), vm1 = vld1q_f32(ml1_a);
            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* xp = xt->qs + (b32 << 5);
                int32x4_t d01 = hsum4x128_s32_neon(
                    dot16_s8_s8_vec_neon(q0a, vld1q_s8(xp +  0)), dot16_s8_s8_vec_neon(q0b, vld1q_s8(xp + 16)),
                    dot16_s8_s8_vec_neon(q1a, vld1q_s8(xp + 32)), dot16_s8_s8_vec_neon(q1b, vld1q_s8(xp + 48)));
                int32x4_t d23 = hsum4x128_s32_neon(
                    dot16_s8_s8_vec_neon(q2a, vld1q_s8(xp + 64)), dot16_s8_s8_vec_neon(q2b, vld1q_s8(xp + 80)),
                    dot16_s8_s8_vec_neon(q3a, vld1q_s8(xp + 96)), dot16_s8_s8_vec_neon(q3b, vld1q_s8(xp + 112)));
                float32x4_t s01 = vcvtq_f32_s32(vld1q_s32(xt->sum16 + ((b32 + 0) << 1)));
                float32x4_t s23 = vcvtq_f32_s32(vld1q_s32(xt->sum16 + ((b32 + 2) << 1)));
                float32x4_t xd  = vld1q_f32(xt->d + b32);
                acc[t] = vfmaq_f32(acc[t], vzip1q_f32(xd, xd), vfmsq_f32(vmulq_f32(vd0, vcvtq_f32_s32(d01)), vm0, s01));
                acc[t] = vfmaq_f32(acc[t], vzip2q_f32(xd, xd), vfmsq_f32(vmulq_f32(vd1, vcvtq_f32_s32(d23)), vm1, s23));
            }
        }
    }
    for (int t = 0; t < B; ++t) out[t] = vaddvq_f32(acc[t]);
#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 84ULL;
        const uint8_t* scales = bp;
        const uint8_t* qs = bp + 16;
        const float d    = fp16_to_f32_simd(rd_u16(bp + 80));
        const float dmin = fp16_to_f32_simd(rd_u16(bp + 82));
        for (int h = 0; h < 2; ++h) {
            const int b32 = (b << 3) + (h << 2);
            const uint8_t* q = qs + (h << 5);
            const uint8_t* sc = scales + (h << 3);
            for (int j = 0; j < 4; ++j) {
                const int shift = j * 2;
                const int s32 = b32 + j;
                const float dl0 = d * (float)(sc[2*j] & 15), ml0 = dmin * (float)(sc[2*j] >> 4);
                const float dl1 = d * (float)(sc[2*j+1] & 15), ml1 = dmin * (float)(sc[2*j+1] >> 4);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    const int8_t* xp = xt->qs + (s32 << 5);
                    int32_t d0 = 0, d1 = 0;
                    for (int l = 0; l < 16; ++l) {
                        d0 += (int)((q[l]      >> shift) & 3u) * (int)xp[l];
                        d1 += (int)((q[l + 16] >> shift) & 3u) * (int)xp[l + 16];
                    }
                    acc[t] += xt->d[s32] * ((dl0 * (float)d0 - ml0 * (float)xt->sum16[2*s32]) +
                                            (dl1 * (float)d1 - ml1 * (float)xt->sum16[2*s32 + 1]));
                }
            }
        }
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

template<int B>
static inline void dot1xB_q3_k(const uint8_t* __restrict__ row, int K,
                               const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot1xB_q3_k_avx512_vnni<B>(row, K, xs, out); return; }
#endif
    const int nb = K >> 8;
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
#if defined(OROCHI_ARCH_ARM64)
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const int8x16_t  v4  = vdupq_n_s8(4);
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 110ULL;
        if (b + 2 < nb) OROCHI_PREFETCH(bp + 220);
        uint32_t aux[4];
        std::memcpy(aux, bp + 96, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = ( aux[0]       & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = ( aux[1]       & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const uint8_t* scales = reinterpret_cast<const uint8_t*>(aux);
        const float d_all = fp16_to_f32_fast(rd_u16(bp + 108));
        uint8x16_t hma = vld1q_u8(bp), hmb = vld1q_u8(bp + 16);
        const uint8_t* qs = bp + 32;
        for (int h = 0; h < 2; ++h) {
            const int b32 = (b << 3) + (h << 2);
            const uint8_t* sc = scales + (h << 3);
            uint8x16_t qa = vld1q_u8(qs + (h << 5)), qb = vld1q_u8(qs + (h << 5) + 16);
            auto mk = [&](uint8x16_t qv, uint8x16_t hm, uint8_t mbit) -> int8x16_t {
                uint8x16_t hb = vandq_u8(vtstq_u8(hm, vdupq_n_u8(mbit)), vdupq_n_u8(4));
                return vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(qv, hb)), v4);
            };
            const uint8_t m0 = (uint8_t)(1u << (h * 4));
            int8x16_t q0a = mk(vandq_u8(qa, m03), hma, (uint8_t)(m0 << 0)), q0b = mk(vandq_u8(qb, m03), hmb, (uint8_t)(m0 << 0));
            int8x16_t q1a = mk(vandq_u8(vshrq_n_u8(qa, 2), m03), hma, (uint8_t)(m0 << 1)), q1b = mk(vandq_u8(vshrq_n_u8(qb, 2), m03), hmb, (uint8_t)(m0 << 1));
            int8x16_t q2a = mk(vandq_u8(vshrq_n_u8(qa, 4), m03), hma, (uint8_t)(m0 << 2)), q2b = mk(vandq_u8(vshrq_n_u8(qb, 4), m03), hmb, (uint8_t)(m0 << 2));
            int8x16_t q3a = mk(vshrq_n_u8(qa, 6), hma, (uint8_t)(m0 << 3)), q3b = mk(vshrq_n_u8(qb, 6), hmb, (uint8_t)(m0 << 3));
            const float fsc0_a[4] = { d_all*((int)sc[0]-32), d_all*((int)sc[1]-32), d_all*((int)sc[2]-32), d_all*((int)sc[3]-32) };
            const float fsc1_a[4] = { d_all*((int)sc[4]-32), d_all*((int)sc[5]-32), d_all*((int)sc[6]-32), d_all*((int)sc[7]-32) };
            float32x4_t fsc0 = vld1q_f32(fsc0_a), fsc1 = vld1q_f32(fsc1_a);
            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* xp = xt->qs + (b32 << 5);
                int32x4_t d01 = hsum4x128_s32_neon(
                    dot16_s8_s8_vec_neon(q0a, vld1q_s8(xp +  0)), dot16_s8_s8_vec_neon(q0b, vld1q_s8(xp + 16)),
                    dot16_s8_s8_vec_neon(q1a, vld1q_s8(xp + 32)), dot16_s8_s8_vec_neon(q1b, vld1q_s8(xp + 48)));
                int32x4_t d23 = hsum4x128_s32_neon(
                    dot16_s8_s8_vec_neon(q2a, vld1q_s8(xp + 64)), dot16_s8_s8_vec_neon(q2b, vld1q_s8(xp + 80)),
                    dot16_s8_s8_vec_neon(q3a, vld1q_s8(xp + 96)), dot16_s8_s8_vec_neon(q3b, vld1q_s8(xp + 112)));
                float32x4_t xd = vld1q_f32(xt->d + b32);
                acc[t] = vfmaq_f32(acc[t], vmulq_f32(fsc0, vzip1q_f32(xd, xd)), vcvtq_f32_s32(d01));
                acc[t] = vfmaq_f32(acc[t], vmulq_f32(fsc1, vzip2q_f32(xd, xd)), vcvtq_f32_s32(d23));
            }
        }
    }
    for (int t = 0; t < B; ++t) out[t] = vaddvq_f32(acc[t]);
#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 110ULL;
        const uint8_t* hm = bp;
        const uint8_t* qs = bp + 32;
        uint32_t aux[4];
        std::memcpy(aux, bp + 96, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = ( aux[0]       & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = ( aux[1]       & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const uint8_t* scales = reinterpret_cast<const uint8_t*>(aux);
        const float d_all = fp16_to_f32_simd(rd_u16(bp + 108));
        uint8_t m = 1u;
        for (int h = 0; h < 2; ++h) {
            const int b32 = (b << 3) + (h << 2);
            const uint8_t* q = qs + (h << 5);
            const uint8_t* sc = scales + (h << 3);
            for (int j = 0; j < 4; ++j) {
                const int shift = j * 2;
                const int s32 = b32 + j;
                const float dl0 = d_all * (float)((int)sc[2*j] - 32);
                const float dl1 = d_all * (float)((int)sc[2*j + 1] - 32);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    const int8_t* xp = xt->qs + (s32 << 5);
                    int32_t d0 = 0, d1 = 0;
                    for (int l = 0; l < 16; ++l) {
                        int q0 = (int)((q[l]      >> shift) & 3u) - ((hm[l]      & m) ? 0 : 4);
                        int q1 = (int)((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                        d0 += q0 * (int)xp[l];
                        d1 += q1 * (int)xp[l + 16];
                    }
                    acc[t] += xt->d[s32] * (dl0 * (float)d0 + dl1 * (float)d1);
                }
                m <<= 1;
            }
        }
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

// ============================================================================
// GGML_IQ4_XS (256 weights / 136B) & GGML_IQ4_NL (32 weights / 18B) SIMD Kernels
// - AVX-512 VNNI: +128 unsigned LUT + vpdpbusd (runtime dispatched)
// - AVX2+FMA:     _mm256_shuffle_epi8(kvalues_iq4nl) + _mm256_abs_epi8 + _mm256_sign_epi8 + _mm256_maddubs_epi16 (0 saturation!)
// - ARM64 NEON:   vqtbl1q_s8(kvalues_iq4nl) + vdotq_s32 (SDOT) + vpaddq_s32
// ============================================================================
template<int B>
static inline void dot1xB_iq4_xs(const uint8_t* __restrict__ row, int K,
                                 const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot1xB_iq4_xs_avx512_vnni<B>(row, K, xs, out); return; }
#endif
    const int nb = K >> 8;

#if defined(OROCHI_ARCH_ARM64)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t  lut    = vld1q_s8(kvalues_iq4nl);
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 136ULL;
        if (b + 1 < nb) { OROCHI_PREFETCH(bp + 136); OROCHI_PREFETCH(bp + 200); }
        const float d = fp16_to_f32_fast(rd_u16(bp));
        int8_t sc[8];
        unpack_scales_iq4_xs(bp, sc);
        const uint8_t* qs = bp + 8;
        const int b32_base = b << 3;

        for (int half = 0; half < 2; ++half) {
            const int s0 = b32_base + (half << 2);
            const int sb = half << 2;
            const uint8_t* qh = qs + (half << 6);

            uint8x16_t r0 = vld1q_u8(qh +  0), r1 = vld1q_u8(qh + 16);
            uint8x16_t r2 = vld1q_u8(qh + 32), r3 = vld1q_u8(qh + 48);
            int8x16_t w0a = vqtbl1q_s8(lut, vandq_u8(r0, mask0f));
            int8x16_t w0b = vqtbl1q_s8(lut, vshrq_n_u8(r0, 4));
            int8x16_t w1a = vqtbl1q_s8(lut, vandq_u8(r1, mask0f));
            int8x16_t w1b = vqtbl1q_s8(lut, vshrq_n_u8(r1, 4));
            int8x16_t w2a = vqtbl1q_s8(lut, vandq_u8(r2, mask0f));
            int8x16_t w2b = vqtbl1q_s8(lut, vshrq_n_u8(r2, 4));
            int8x16_t w3a = vqtbl1q_s8(lut, vandq_u8(r3, mask0f));
            int8x16_t w3b = vqtbl1q_s8(lut, vshrq_n_u8(r3, 4));

            const float sc4[4] = {
                d * (float)sc[sb + 0], d * (float)sc[sb + 1],
                d * (float)sc[sb + 2], d * (float)sc[sb + 3]
            };
            float32x4_t vd = vld1q_f32(sc4);

            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* xp = xt->qs + (s0 << 5);
                int32x4_t dots = hsum4x128_s32_neon(
                    dot32_s8_s8_vec_neon(w0a, w0b, xp +  0),
                    dot32_s8_s8_vec_neon(w1a, w1b, xp + 32),
                    dot32_s8_s8_vec_neon(w2a, w2b, xp + 64),
                    dot32_s8_s8_vec_neon(w3a, w3b, xp + 96));
                float32x4_t fxd = vld1q_f32(xt->d + s0);
                acc[t] = vfmaq_f32(acc[t], vmulq_f32(fxd, vd), vcvtq_f32_s32(dots));
            }
        }
    }
    for (int t = 0; t < B; ++t) out[t] = vaddvq_f32(acc[t]);

#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    // Zero-vperm2i128, zero-spill AVX2 IQ4_XS batched kernel (B=1..8):
    // Processes 2 sub-blocks (64 weights) per outer pair so only 4 weight YMMs (w_lo, w_hi, aw_lo, aw_hi)
    // stay live across all B tokens (14 live regs at B=8 <= 16 YMMs -> ZERO stack spills!).
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i lut    = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 136ULL;
        if (b + 1 < nb) { OROCHI_PREFETCH(bp + 136); OROCHI_PREFETCH(bp + 200); }
        const float d = fp16_to_f32_simd(rd_u16(bp));
        int8_t sc[8];
        unpack_scales_iq4_xs(bp, sc);
        const uint8_t* qs = bp + 8;
        const int b32_base = b << 3;

        for (int pair = 0; pair < 4; ++pair) {
            const int s0 = b32_base + (pair << 1);
            const int sb = pair << 1;
            const __m256i r01   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + (pair << 5)));
            const __m256i w_lo  = _mm256_shuffle_epi8(lut, _mm256_and_si256(r01, mask0f));
            const __m256i w_hi  = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r01, 4), mask0f));
            const __m256i aw_lo = _mm256_abs_epi8(w_lo);
            const __m256i aw_hi = _mm256_abs_epi8(w_hi);
            const __m128  vd2   = _mm_set_ps(0.0f, 0.0f, d * (float)sc[sb + 1], d * (float)sc[sb + 0]);

            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* xp = xt->qs + (s0 << 5);
                // Fused 128b load + vinserti128 from memory: [sb0[0..15] | sb1[0..15]] & [sb0[16..31] | sb1[16..31]]
                __m256i x_lo = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp +  0))),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 32)), 1);
                __m256i x_hi = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 16))),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 48)), 1);
                __m256i p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(aw_lo, _mm256_sign_epi8(x_lo, w_lo)), ones16);
                __m256i p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(aw_hi, _mm256_sign_epi8(x_hi, w_hi)), ones16);
                __m256i p01  = _mm256_add_epi32(p_lo, p_hi);
                __m128i a0   = _mm256_castsi256_si128(p01);
                __m128i a1   = _mm256_extracti128_si256(p01, 1);
                __m128i s01  = _mm_add_epi32(_mm_unpacklo_epi32(a0, a1), _mm_unpackhi_epi32(a0, a1));
                __m128i d01  = _mm_add_epi32(s01, _mm_srli_si128(s01, 8));
                __m128  fxd  = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(xt->d + s0)));
                acc[t] = _mm_fmadd_ps(_mm_mul_ps(fxd, vd2), _mm_cvtepi32_ps(d01), acc[t]);
            }
        }
    }
    for (int t = 0; t < B; ++t) {
        out[t] = _mm_cvtss_f32(_mm_add_ss(acc[t], _mm_movehdup_ps(acc[t])));
    }

#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 136ULL;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        int8_t sc[8];
        unpack_scales_iq4_xs(bp, sc);
        const uint8_t* qs = bp + 8;
        const int b32_base = b << 3;
        for (int ib = 0; ib < 8; ++ib) {
            const float dl = d * (float)sc[ib];
            const uint8_t* q = qs + (ib << 4);
            const int s32 = b32_base + ib;
            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* xp = xt->qs + (s32 << 5);
                int32_t dot = 0;
                for (int j = 0; j < 16; ++j) {
                    dot += (int)kvalues_iq4nl[q[j] & 0x0Fu] * (int)xp[j] +
                           (int)kvalues_iq4nl[q[j] >> 4]    * (int)xp[j + 16];
                }
                acc[t] += dl * xt->d[s32] * (float)dot;
            }
        }
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

template<int B>
static inline void dot1xB_iq4_nl(const uint8_t* __restrict__ row, int K,
                                 const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot1xB_iq4_nl_avx512_vnni<B>(row, K, xs, out); return; }
#endif
    const int nb = K >> 5;

#if defined(OROCHI_ARCH_ARM64)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t  lut    = vld1q_s8(kvalues_iq4nl);
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        if (b + 4 < nb) OROCHI_PREFETCH(bp + 72);
        const float wd_a[4] = {
            fp16_to_f32_fast(rd_u16(bp +  0)), fp16_to_f32_fast(rd_u16(bp + 18)),
            fp16_to_f32_fast(rd_u16(bp + 36)), fp16_to_f32_fast(rd_u16(bp + 54))
        };
        float32x4_t wd = vld1q_f32(wd_a);
        uint8x16_t r0 = vld1q_u8(bp +  2), r1 = vld1q_u8(bp + 20);
        uint8x16_t r2 = vld1q_u8(bp + 38), r3 = vld1q_u8(bp + 56);
        int8x16_t w0a = vqtbl1q_s8(lut, vandq_u8(r0, mask0f)), w0b = vqtbl1q_s8(lut, vshrq_n_u8(r0, 4));
        int8x16_t w1a = vqtbl1q_s8(lut, vandq_u8(r1, mask0f)), w1b = vqtbl1q_s8(lut, vshrq_n_u8(r1, 4));
        int8x16_t w2a = vqtbl1q_s8(lut, vandq_u8(r2, mask0f)), w2b = vqtbl1q_s8(lut, vshrq_n_u8(r2, 4));
        int8x16_t w3a = vqtbl1q_s8(lut, vandq_u8(r3, mask0f)), w3b = vqtbl1q_s8(lut, vshrq_n_u8(r3, 4));
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xp = xt->qs + (b << 5);
            int32x4_t dots = hsum4x128_s32_neon(
                dot32_s8_s8_vec_neon(w0a, w0b, xp +  0),
                dot32_s8_s8_vec_neon(w1a, w1b, xp + 32),
                dot32_s8_s8_vec_neon(w2a, w2b, xp + 64),
                dot32_s8_s8_vec_neon(w3a, w3b, xp + 96));
            float32x4_t fxd = vld1q_f32(xt->d + b);
            acc[t] = vfmaq_f32(acc[t], vmulq_f32(wd, fxd), vcvtq_f32_s32(dots));
        }
    }
    float tail[B];
    for (int t = 0; t < B; ++t) tail[t] = vaddvq_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        const float d0 = fp16_to_f32_fast(rd_u16(bp));
        uint8x16_t r0 = vld1q_u8(bp + 2);
        int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(r0, mask0f));
        int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(r0, 4));
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            int32_t dot = vaddvq_s32(dot32_s8_s8_vec_neon(w0, w1, xt->qs + (b << 5)));
            tail[t] += d0 * xt->d[b] * (float)dot;
        }
    }
    for (int t = 0; t < B; ++t) out[t] = tail[t];

#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m128i mask0f_128 = _mm_set1_epi8(0x0F);
    const __m256i ones16     = _mm256_set1_epi16(1);
    const __m256i lut        = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
    auto unpack32_nl = [&](const uint8_t* qs) -> __m256i {
        __m128i r = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        __m256i idx = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_and_si128(r, mask0f_128)),
            _mm_and_si128(_mm_srli_epi16(r, 4), mask0f_128), 1);
        return _mm256_shuffle_epi8(lut, idx);
    };
    __m128 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        if (b + 4 < nb) OROCHI_PREFETCH(bp + 72);
        __m128 wd = _mm_set_ps(fp16_to_f32_simd(rd_u16(bp + 54)), fp16_to_f32_simd(rd_u16(bp + 36)),
                               fp16_to_f32_simd(rd_u16(bp + 18)), fp16_to_f32_simd(rd_u16(bp +  0)));
        __m256i w0 = unpack32_nl(bp +  2), aw0 = _mm256_abs_epi8(w0);
        __m256i w1 = unpack32_nl(bp + 20), aw1 = _mm256_abs_epi8(w1);
        __m256i w2 = unpack32_nl(bp + 38), aw2 = _mm256_abs_epi8(w2);
        __m256i w3 = unpack32_nl(bp + 56), aw3 = _mm256_abs_epi8(w3);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xp = xt->qs + (b << 5);
            __m128i dots = hsum4x256_i32(
                dot32_i8_i8_vec_avx2(w0, aw0, xp +  0, ones16),
                dot32_i8_i8_vec_avx2(w1, aw1, xp + 32, ones16),
                dot32_i8_i8_vec_avx2(w2, aw2, xp + 64, ones16),
                dot32_i8_i8_vec_avx2(w3, aw3, xp + 96, ones16));
            __m128 fxd = _mm_loadu_ps(xt->d + b);
            acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, fxd), _mm_cvtepi32_ps(dots), acc[t]);
        }
    }
    float tail[B];
    for (int t = 0; t < B; ++t) tail[t] = hsum128_f32(acc[t]);
    for (; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        const float d0 = fp16_to_f32_simd(rd_u16(bp));
        __m256i w0 = unpack32_nl(bp + 2), aw0 = _mm256_abs_epi8(w0);
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            int32_t dot = hsum256_i32(dot32_i8_i8_vec_avx2(w0, aw0, xt->qs + (b << 5), ones16));
            tail[t] += d0 * xt->d[b] * (float)dot;
        }
    }
    for (int t = 0; t < B; ++t) out[t] = tail[t];

#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + (size_t)b * 18ULL;
        const float d0 = fp16_to_f32_fast(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xp = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) {
                s += (int)kvalues_iq4nl[qs[j] & 0x0Fu] * (int)xp[j] +
                     (int)kvalues_iq4nl[qs[j] >> 4]    * (int)xp[j + 16];
            }
            acc[t] += d0 * xt->d[b] * (float)s;
        }
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

template<int B>
static inline void dot1xB_f16(const uint8_t* __restrict__ row, int K,
                              const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(row);
#if defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);
    int c = 0;
    for (; c + 8 <= K; c += 8) {
        if (c + 64 < K) OROCHI_PREFETCH(wp + c + 64);
        float16x8_t wh = vld1q_f16(reinterpret_cast<const __fp16*>(wp + c));
        float32x4_t w0 = vcvt_f32_f16(vget_low_f16(wh));
        float32x4_t w1 = vcvt_f32_f16(vget_high_f16(wh));
        for (int t = 0; t < B; ++t) {
            const float* xp = xs[t]->x + c;
            acc[t] = vfmaq_f32(acc[t], w0, vld1q_f32(xp));
            acc[t] = vfmaq_f32(acc[t], w1, vld1q_f32(xp + 4));
        }
    }
    for (int t = 0; t < B; ++t) {
        float s = vaddvq_f32(acc[t]);
        for (int j = c; j < K; ++j) s += fp16_to_f32_fast(wp[j]) * xs[t]->x[j];
        out[t] = s;
    }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
    __m256 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm256_setzero_ps();
    int c = 0;
    for (; c + 8 <= K; c += 8) {
        if (c + 64 < K) OROCHI_PREFETCH(wp + c + 64);
        __m256 wv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + c)));
        for (int t = 0; t < B; ++t) {
            acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xs[t]->x + c), acc[t]);
        }
    }
    for (int t = 0; t < B; ++t) {
        float s = hsum256_f32(acc[t]);
        for (int j = c; j < K; ++j) s += fp16_to_f32_simd(wp[j]) * xs[t]->x[j];
        out[t] = s;
    }
#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int c = 0; c < K; ++c) {
        float w = fp16_to_f32_fast(wp[c]);
        for (int t = 0; t < B; ++t) acc[t] += w * xs[t]->x[c];
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

template<int B>
static inline void dot1xB_bf16(const uint8_t* __restrict__ row, int K,
                               const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(row);
#if defined(OROCHI_ARCH_ARM64)
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);
    int c = 0;
    for (; c + 8 <= K; c += 8) {
        if (c + 64 < K) OROCHI_PREFETCH(wp + c + 64);
        uint16x8_t u16 = vld1q_u16(wp + c);
        float32x4_t w0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(u16)), 16));
        float32x4_t w1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(u16)), 16));
        for (int t = 0; t < B; ++t) {
            const float* xp = xs[t]->x + c;
            acc[t] = vfmaq_f32(acc[t], w0, vld1q_f32(xp));
            acc[t] = vfmaq_f32(acc[t], w1, vld1q_f32(xp + 4));
        }
    }
    for (int t = 0; t < B; ++t) {
        float s = vaddvq_f32(acc[t]);
        for (int j = c; j < K; ++j) s += bf16_to_f32_fast(wp[j]) * xs[t]->x[j];
        out[t] = s;
    }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    __m256 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm256_setzero_ps();
    int c = 0;
    for (; c + 8 <= K; c += 8) {
        if (c + 64 < K) OROCHI_PREFETCH(wp + c + 64);
        __m256 wv = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + c))), 16));
        for (int t = 0; t < B; ++t)
            acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xs[t]->x + c), acc[t]);
    }
    for (int t = 0; t < B; ++t) {
        float s = hsum256_f32(acc[t]);
        for (int j = c; j < K; ++j) s += bf16_to_f32_fast(wp[j]) * xs[t]->x[j];
        out[t] = s;
    }
#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int c = 0; c < K; ++c) {
        float w = bf16_to_f32_fast(wp[c]);
        for (int t = 0; t < B; ++t) acc[t] += w * xs[t]->x[c];
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

template<int B>
static inline void dot1xB_f32(const uint8_t* __restrict__ row, int K,
                              const ActQ8* const* __restrict__ xs, float* __restrict__ out) {
    const float* wp = reinterpret_cast<const float*>(row);
#if defined(OROCHI_ARCH_ARM64)
    float32x4_t acc[B];
    for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);
    int c = 0;
    for (; c + 8 <= K; c += 8) {
        if (c + 32 < K) OROCHI_PREFETCH(wp + c + 32);
        float32x4_t w0 = vld1q_f32(wp + c);
        float32x4_t w1 = vld1q_f32(wp + c + 4);
        for (int t = 0; t < B; ++t) {
            const float* xp = xs[t]->x + c;
            acc[t] = vfmaq_f32(acc[t], w0, vld1q_f32(xp));
            acc[t] = vfmaq_f32(acc[t], w1, vld1q_f32(xp + 4));
        }
    }
    for (int t = 0; t < B; ++t) {
        float s = vaddvq_f32(acc[t]);
        for (int j = c; j < K; ++j) s += wp[j] * xs[t]->x[j];
        out[t] = s;
    }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    __m256 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm256_setzero_ps();
    int c = 0;
    for (; c + 8 <= K; c += 8) {
        if (c + 32 < K) OROCHI_PREFETCH(wp + c + 32);
        __m256 wv = _mm256_loadu_ps(wp + c);
        for (int t = 0; t < B; ++t)
            acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xs[t]->x + c), acc[t]);
    }
    for (int t = 0; t < B; ++t) {
        float s = hsum256_f32(acc[t]);
        for (int j = c; j < K; ++j) s += wp[j] * xs[t]->x[j];
        out[t] = s;
    }
#else
    float acc[B];
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int c = 0; c < K; ++c) {
        float w = wp[c];
        for (int t = 0; t < B; ++t) acc[t] += w * xs[t]->x[c];
    }
    for (int t = 0; t < B; ++t) out[t] = acc[t];
#endif
}

// ============================================================================
// 4-Row Simultaneous Single-Token GEMV (`dot4x1_raw`):
// Loads ActQ8 ONCE into SIMD registers and dots against 4 rows in parallel!
// Maximizes memory-level parallelism & eliminates activation reload traffic.
// ============================================================================
static inline void dot4x1_q4_k(const uint8_t* __restrict__ r0, size_t rb, int K,
                               const ActQ8& xq, float out4[4]) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot4x1_q4_k_avx512_vnni(r0, rb, K, xq, out4); return; }
#endif
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
#if defined(OROCHI_ARCH_ARM64)
    // Process 2 rows at a time so all x + w + acc stay in 32 NEON registers with zero spills
    // and each block's fp16 scales + 12-byte scale/min header is decoded strictly ONCE!
    const int nb = K >> 8;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    for (int pair = 0; pair < 4; pair += 2) {
        const uint8_t* ra = rows[pair + 0];
        const uint8_t* rb_p = rows[pair + 1];
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; ++b) {
            const size_t boff = (size_t)b * 144ULL;
            if (b + 1 < nb) {
                OROCHI_PREFETCH(ra   + boff + 144);
                OROCHI_PREFETCH(rb_p + boff + 144);
            }
            const uint8_t* bp0 = ra + boff;
            const uint8_t* bp1 = rb_p + boff;
            const float d0 = fp16_to_f32_fast(rd_u16(bp0)), dm0 = fp16_to_f32_fast(rd_u16(bp0 + 2));
            const float d1 = fp16_to_f32_fast(rd_u16(bp1)), dm1 = fp16_to_f32_fast(rd_u16(bp1 + 2));
            uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
            unpack_scales_mins_k4(bp0 + 4, sc0, mn0);
            unpack_scales_mins_k4(bp1 + 4, sc1, mn1);
            const uint8_t* q0_base = bp0 + 16;
            const uint8_t* q1_base = bp1 + 16;
            const int b32_base = b << 3;

            for (int half = 0; half < 2; ++half) {
                const int s0 = b32_base + (half << 2);
                const int c0 = half << 1;
                const int sb = half << 2;
                const int8_t* xp = xq.qs + (s0 << 5);
                int8x16_t x0a = vld1q_s8(xp +   0), x0b = vld1q_s8(xp +  16);
                int8x16_t x1a = vld1q_s8(xp +  32), x1b = vld1q_s8(xp +  48);
                int8x16_t x2a = vld1q_s8(xp +  64), x2b = vld1q_s8(xp +  80);
                int8x16_t x3a = vld1q_s8(xp +  96), x3b = vld1q_s8(xp + 112);
                float32x4_t fxd  = vld1q_f32(xq.d + s0);
                float32x4_t fsum = vcvtq_f32_s32(vld1q_s32(xq.sum32 + s0));

                {
                    const uint8_t* qp = q0_base + (c0 << 5);
                    uint8x16_t u0a = vld1q_u8(qp +  0), u0b = vld1q_u8(qp + 16);
                    uint8x16_t u1a = vld1q_u8(qp + 32), u1b = vld1q_u8(qp + 48);
                    int32x4_t dots = hsum4x128_s32_neon(
                        dot32_s8_s8_vec_neon_reg(vreinterpretq_s8_u8(vandq_u8(u0a, mask0f)), vreinterpretq_s8_u8(vandq_u8(u0b, mask0f)), x0a, x0b),
                        dot32_s8_s8_vec_neon_reg(vreinterpretq_s8_u8(vshrq_n_u8(u0a, 4)),    vreinterpretq_s8_u8(vshrq_n_u8(u0b, 4)),    x1a, x1b),
                        dot32_s8_s8_vec_neon_reg(vreinterpretq_s8_u8(vandq_u8(u1a, mask0f)), vreinterpretq_s8_u8(vandq_u8(u1b, mask0f)), x2a, x2b),
                        dot32_s8_s8_vec_neon_reg(vreinterpretq_s8_u8(vshrq_n_u8(u1a, 4)),    vreinterpretq_s8_u8(vshrq_n_u8(u1b, 4)),    x3a, x3b));
                    const float sc4[4] = { d0 * (float)sc0[sb], d0 * (float)sc0[sb + 1], d0 * (float)sc0[sb + 2], d0 * (float)sc0[sb + 3] };
                    const float mn4[4] = { dm0 * (float)mn0[sb], dm0 * (float)mn0[sb + 1], dm0 * (float)mn0[sb + 2], dm0 * (float)mn0[sb + 3] };
                    acc0 = vfmaq_f32(acc0, fxd, vfmsq_f32(vmulq_f32(vld1q_f32(sc4), vcvtq_f32_s32(dots)), vld1q_f32(mn4), fsum));
                }
                {
                    const uint8_t* qp = q1_base + (c0 << 5);
                    uint8x16_t u0a = vld1q_u8(qp +  0), u0b = vld1q_u8(qp + 16);
                    uint8x16_t u1a = vld1q_u8(qp + 32), u1b = vld1q_u8(qp + 48);
                    int32x4_t dots = hsum4x128_s32_neon(
                        dot32_s8_s8_vec_neon_reg(vreinterpretq_s8_u8(vandq_u8(u0a, mask0f)), vreinterpretq_s8_u8(vandq_u8(u0b, mask0f)), x0a, x0b),
                        dot32_s8_s8_vec_neon_reg(vreinterpretq_s8_u8(vshrq_n_u8(u0a, 4)),    vreinterpretq_s8_u8(vshrq_n_u8(u0b, 4)),    x1a, x1b),
                        dot32_s8_s8_vec_neon_reg(vreinterpretq_s8_u8(vandq_u8(u1a, mask0f)), vreinterpretq_s8_u8(vandq_u8(u1b, mask0f)), x2a, x2b),
                        dot32_s8_s8_vec_neon_reg(vreinterpretq_s8_u8(vshrq_n_u8(u1a, 4)),    vreinterpretq_s8_u8(vshrq_n_u8(u1b, 4)),    x3a, x3b));
                    const float sc4[4] = { d1 * (float)sc1[sb], d1 * (float)sc1[sb + 1], d1 * (float)sc1[sb + 2], d1 * (float)sc1[sb + 3] };
                    const float mn4[4] = { dm1 * (float)mn1[sb], dm1 * (float)mn1[sb + 1], dm1 * (float)mn1[sb + 2], dm1 * (float)mn1[sb + 3] };
                    acc1 = vfmaq_f32(acc1, fxd, vfmsq_f32(vmulq_f32(vld1q_f32(sc4), vcvtq_f32_s32(dots)), vld1q_f32(mn4), fsum));
                }
            }
        }
        out4[pair + 0] = vaddvq_f32(acc0);
        out4[pair + 1] = vaddvq_f32(acc1);
    }
#else
    const ActQ8* xp = &xq;
    for (int r = 0; r < 4; ++r) dot1xB_q4_k<1>(rows[r], K, &xp, &out4[r]);
#endif
}

static inline void dot4x1_q5_k(const uint8_t* __restrict__ r0, size_t rb, int K,
                               const ActQ8& xq, float out4[4]) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot4x1_q5_k_avx512_vnni(r0, rb, K, xq, out4); return; }
#endif
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
#if defined(OROCHI_ARCH_ARM64)
    // True 4-row simultaneous ARM64 NEON+SDOT Q5_K GEMV: loads ActQ8 ONCE across all 4 rows!
    const int nb = K >> 8;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const uint8x16_t v16    = vdupq_n_u8(16);
    float32x4_t acc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    for (int b = 0; b < nb; ++b) {
        const size_t boff = (size_t)b * 176ULL;
        if (b + 1 < nb) {
            OROCHI_PREFETCH(rows[0] + boff + 176); OROCHI_PREFETCH(rows[1] + boff + 176);
            OROCHI_PREFETCH(rows[2] + boff + 176); OROCHI_PREFETCH(rows[3] + boff + 176);
        }
        float d4[4], dm4[4];
        uint8_t sc[4][8], mn[4][8];
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            d4[r]  = fp16_to_f32_fast(rd_u16(bp));
            dm4[r] = fp16_to_f32_fast(rd_u16(bp + 2));
            unpack_scales_mins_k4(bp + 4, sc[r], mn[r]);
        }
        const int b32_base = b << 3;
        for (int half = 0; half < 2; ++half) {
            const int c0 = half << 1;
            const int c1 = c0 + 1;
            const int s0 = b32_base + (half << 2);
            const int sb = half << 2;
            const int8_t* xp = xq.qs + (s0 << 5);
            int8x16_t x0a = vld1q_s8(xp +   0), x0b = vld1q_s8(xp +  16);
            int8x16_t x1a = vld1q_s8(xp +  32), x1b = vld1q_s8(xp +  48);
            int8x16_t x2a = vld1q_s8(xp +  64), x2b = vld1q_s8(xp +  80);
            int8x16_t x3a = vld1q_s8(xp +  96), x3b = vld1q_s8(xp + 112);
            float32x4_t fxd  = vld1q_f32(xq.d + s0);
            float32x4_t fsum = vcvtq_f32_s32(vld1q_s32(xq.sum32 + s0));
            uint8x16_t m0l = vdupq_n_u8((uint8_t)(1u << (2 * c0))), m0h = vdupq_n_u8((uint8_t)(2u << (2 * c0)));
            uint8x16_t m1l = vdupq_n_u8((uint8_t)(1u << (2 * c1))), m1h = vdupq_n_u8((uint8_t)(2u << (2 * c1)));

            for (int r = 0; r < 4; ++r) {
                const uint8_t* bp = rows[r] + boff;
                uint8x16_t h0 = vld1q_u8(bp + 16), h1 = vld1q_u8(bp + 32);
                const uint8_t* ql = bp + 48;
                uint8x16_t r0a = vld1q_u8(ql + (c0 << 5) +  0), r0b = vld1q_u8(ql + (c0 << 5) + 16);
                uint8x16_t r1a = vld1q_u8(ql + (c1 << 5) +  0), r1b = vld1q_u8(ql + (c1 << 5) + 16);
                int8x16_t lo0a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r0a, mask0f), vandq_u8(vtstq_u8(h0, m0l), v16)));
                int8x16_t lo0b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r0b, mask0f), vandq_u8(vtstq_u8(h1, m0l), v16)));
                int8x16_t hi0a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r0a, 4),    vandq_u8(vtstq_u8(h0, m0h), v16)));
                int8x16_t hi0b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r0b, 4),    vandq_u8(vtstq_u8(h1, m0h), v16)));
                int8x16_t lo1a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r1a, mask0f), vandq_u8(vtstq_u8(h0, m1l), v16)));
                int8x16_t lo1b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r1b, mask0f), vandq_u8(vtstq_u8(h1, m1l), v16)));
                int8x16_t hi1a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r1a, 4),    vandq_u8(vtstq_u8(h0, m1h), v16)));
                int8x16_t hi1b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r1b, 4),    vandq_u8(vtstq_u8(h1, m1h), v16)));
                int32x4_t dots = hsum4x128_s32_neon(
                    dot32_s8_s8_vec_neon_reg(lo0a, lo0b, x0a, x0b),
                    dot32_s8_s8_vec_neon_reg(hi0a, hi0b, x1a, x1b),
                    dot32_s8_s8_vec_neon_reg(lo1a, lo1b, x2a, x2b),
                    dot32_s8_s8_vec_neon_reg(hi1a, hi1b, x3a, x3b));
                const float sc4[4] = { d4[r]*(float)sc[r][sb], d4[r]*(float)sc[r][sb+1], d4[r]*(float)sc[r][sb+2], d4[r]*(float)sc[r][sb+3] };
                const float mn4[4] = { dm4[r]*(float)mn[r][sb], dm4[r]*(float)mn[r][sb+1], dm4[r]*(float)mn[r][sb+2], dm4[r]*(float)mn[r][sb+3] };
                acc[r] = vfmaq_f32(acc[r], fxd, vfmsq_f32(vmulq_f32(vld1q_f32(sc4), vcvtq_f32_s32(dots)), vld1q_f32(mn4), fsum));
            }
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = vaddvq_f32(acc[r]);
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    // True 4-row simultaneous AVX2+FMA Q5_K GEMV: loads ActQ8 ONCE across all 4 rows with 2-op shift+mask high-bit unpack!
    const int nb = K >> 8;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i v16    = _mm256_set1_epi8(16);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
    for (int b = 0; b < nb; ++b) {
        const size_t boff = (size_t)b * 176ULL;
        if (b + 1 < nb) {
            OROCHI_PREFETCH(rows[0] + boff + 176); OROCHI_PREFETCH(rows[1] + boff + 176);
            OROCHI_PREFETCH(rows[2] + boff + 176); OROCHI_PREFETCH(rows[3] + boff + 176);
        }
        float d4[4], dm4[4];
        uint8_t sc[4][8], mn[4][8];
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            d4[r]  = fp16_to_f32_simd(rd_u16(bp));
            dm4[r] = fp16_to_f32_simd(rd_u16(bp + 2));
            unpack_scales_mins_k4(bp + 4, sc[r], mn[r]);
        }
        const int b32_base = b << 3;
        // Half 0 (sub-blocks 0..3)
        {
            const int s0 = b32_base;
            const int8_t* xp = xq.qs + (s0 << 5);
            const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp +  0));
            const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32));
            const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 64));
            const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 96));
            const __m128  fxd  = _mm_loadu_ps(xq.d + s0);
            const __m128  fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xq.sum32 + s0)));
            for (int r = 0; r < 4; ++r) {
                const uint8_t* bp = rows[r] + boff;
                const __m256i vh   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16));
                const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 48));
                const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 80));
                __m256i w0 = _mm256_or_si256(_mm256_and_si256(raw0, mask0f),                      _mm256_and_si256(_mm256_slli_epi16(vh, 4), v16));
                __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f), _mm256_and_si256(_mm256_slli_epi16(vh, 3), v16));
                __m256i w2 = _mm256_or_si256(_mm256_and_si256(raw1, mask0f),                      _mm256_and_si256(_mm256_slli_epi16(vh, 2), v16));
                __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f), _mm256_and_si256(_mm256_slli_epi16(vh, 1), v16));
                __m128i dots = hsum4x256_i32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv0), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv1), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(w2, xv2), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(w3, xv3), ones16));
                __m128 vd = _mm_mul_ps(_mm_set1_ps(d4[r]),  _mm_set_ps((float)sc[r][3], (float)sc[r][2], (float)sc[r][1], (float)sc[r][0]));
                __m128 vm = _mm_mul_ps(_mm_set1_ps(dm4[r]), _mm_set_ps((float)mn[r][3], (float)mn[r][2], (float)mn[r][1], (float)mn[r][0]));
                acc[r] = _mm_fmadd_ps(fxd, _mm_fnmadd_ps(vm, fsum, _mm_mul_ps(vd, _mm_cvtepi32_ps(dots))), acc[r]);
            }
        }
        // Half 1 (sub-blocks 4..7)
        {
            const int s0 = b32_base + 4;
            const int8_t* xp = xq.qs + (s0 << 5);
            const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp +  0));
            const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32));
            const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 64));
            const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 96));
            const __m128  fxd  = _mm_loadu_ps(xq.d + s0);
            const __m128  fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xq.sum32 + s0)));
            for (int r = 0; r < 4; ++r) {
                const uint8_t* bp = rows[r] + boff;
                const __m256i vh   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16));
                const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 112));
                const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 144));
                __m256i w0 = _mm256_or_si256(_mm256_and_si256(raw0, mask0f),                      _mm256_and_si256(vh, v16));
                __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f), _mm256_and_si256(_mm256_srli_epi16(vh, 1), v16));
                __m256i w2 = _mm256_or_si256(_mm256_and_si256(raw1, mask0f),                      _mm256_and_si256(_mm256_srli_epi16(vh, 2), v16));
                __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f), _mm256_and_si256(_mm256_srli_epi16(vh, 3), v16));
                __m128i dots = hsum4x256_i32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv0), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv1), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(w2, xv2), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(w3, xv3), ones16));
                __m128 vd = _mm_mul_ps(_mm_set1_ps(d4[r]),  _mm_set_ps((float)sc[r][7], (float)sc[r][6], (float)sc[r][5], (float)sc[r][4]));
                __m128 vm = _mm_mul_ps(_mm_set1_ps(dm4[r]), _mm_set_ps((float)mn[r][7], (float)mn[r][6], (float)mn[r][5], (float)mn[r][4]));
                acc[r] = _mm_fmadd_ps(fxd, _mm_fnmadd_ps(vm, fsum, _mm_mul_ps(vd, _mm_cvtepi32_ps(dots))), acc[r]);
            }
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = hsum128_f32(acc[r]);
#else
    const ActQ8* xp = &xq;
    for (int r = 0; r < 4; ++r) dot1xB_q5_k<1>(rows[r], K, &xp, &out4[r]);
#endif
}

static inline void dot4x1_q5_0(const uint8_t* __restrict__ r0, size_t rb, int K,
                               const ActQ8& xq, float out4[4]) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot4x1_q5_0_avx512_vnni(r0, rb, K, xq, out4); return; }
#endif
#if defined(OROCHI_ARCH_ARM64)
    const int nb = K >> 5;
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
    const uint8x16_t mask0f  = vdupq_n_u8(0x0F);
    const uint8x16_t v16     = vdupq_n_u8(16);
    const uint8_t shuf_lo_a[16] = { 0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1 };
    const uint8_t shuf_hi_a[16] = { 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3 };
    const uint8_t bit_m_a[16]   = { 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128 };
    const uint8x16_t shuf_lo = vld1q_u8(shuf_lo_a);
    const uint8x16_t shuf_hi = vld1q_u8(shuf_hi_a);
    const uint8x16_t bit_m   = vld1q_u8(bit_m_a);
    float32x4_t acc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const size_t boff = (size_t)b * 22ULL;
        if (b + 4 < nb) {
            OROCHI_PREFETCH(rows[0] + boff + 88); OROCHI_PREFETCH(rows[1] + boff + 88);
            OROCHI_PREFETCH(rows[2] + boff + 88); OROCHI_PREFETCH(rows[3] + boff + 88);
        }
        const int8_t* xp = xq.qs + (b << 5);
        int8x16_t x0a = vld1q_s8(xp +   0), x0b = vld1q_s8(xp +  16);
        int8x16_t x1a = vld1q_s8(xp +  32), x1b = vld1q_s8(xp +  48);
        int8x16_t x2a = vld1q_s8(xp +  64), x2b = vld1q_s8(xp +  80);
        int8x16_t x3a = vld1q_s8(xp +  96), x3b = vld1q_s8(xp + 112);
        float32x4_t fxd   = vld1q_f32(xq.d + b);
        int32x4_t s32x16  = vshlq_n_s32(vld1q_s32(xq.sum32 + b), 4);
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            const float wd_a[4] = {
                fp16_to_f32_fast(rd_u16(bp +  0)), fp16_to_f32_fast(rd_u16(bp + 22)),
                fp16_to_f32_fast(rd_u16(bp + 44)), fp16_to_f32_fast(rd_u16(bp + 66))
            };
            int8x16_t w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
            neon_unpack32_q5_0(bp +  0, mask0f, v16, shuf_lo, shuf_hi, bit_m, w0a, w0b);
            neon_unpack32_q5_0(bp + 22, mask0f, v16, shuf_lo, shuf_hi, bit_m, w1a, w1b);
            neon_unpack32_q5_0(bp + 44, mask0f, v16, shuf_lo, shuf_hi, bit_m, w2a, w2b);
            neon_unpack32_q5_0(bp + 66, mask0f, v16, shuf_lo, shuf_hi, bit_m, w3a, w3b);
            int32x4_t dots = hsum4x128_s32_neon(
                dot32_s8_s8_vec_neon_reg(w0a, w0b, x0a, x0b),
                dot32_s8_s8_vec_neon_reg(w1a, w1b, x1a, x1b),
                dot32_s8_s8_vec_neon_reg(w2a, w2b, x2a, x2b),
                dot32_s8_s8_vec_neon_reg(w3a, w3b, x3a, x3b));
            int32x4_t adj = vsubq_s32(dots, s32x16);
            acc[r] = vfmaq_f32(acc[r], vmulq_f32(vld1q_f32(wd_a), fxd), vcvtq_f32_s32(adj));
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = vaddvq_f32(acc[r]);
    for (; b < nb; ++b) {
        const size_t boff = (size_t)b * 22ULL;
        int8x16_t x0 = vld1q_s8(xq.qs + (b << 5));
        int8x16_t x1 = vld1q_s8(xq.qs + (b << 5) + 16);
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            const float d = fp16_to_f32_fast(rd_u16(bp));
            int8x16_t w0, w1;
            neon_unpack32_q5_0(bp, mask0f, v16, shuf_lo, shuf_hi, bit_m, w0, w1);
            int32_t dot = vaddvq_s32(dot32_s8_s8_vec_neon_reg(w0, w1, x0, x1));
            out4[r] += d * xq.d[b] * (float)(dot - 16 * xq.sum32[b]);
        }
    }
#else
    const ActQ8* xp = &xq;
    for (int r = 0; r < 4; ++r) dot1xB_q5_0<1>(r0 + (size_t)r * rb, K, &xp, &out4[r]);
#endif
}

static inline void dot4x1_q5_1(const uint8_t* __restrict__ r0, size_t rb, int K,
                               const ActQ8& xq, float out4[4]) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot4x1_q5_1_avx512_vnni(r0, rb, K, xq, out4); return; }
#endif
#if defined(OROCHI_ARCH_ARM64)
    const int nb = K >> 5;
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
    const uint8x16_t mask0f  = vdupq_n_u8(0x0F);
    const uint8x16_t v16     = vdupq_n_u8(16);
    const uint8_t shuf_lo_a[16] = { 0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1 };
    const uint8_t shuf_hi_a[16] = { 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3 };
    const uint8_t bit_m_a[16]   = { 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128 };
    const uint8x16_t shuf_lo = vld1q_u8(shuf_lo_a);
    const uint8x16_t shuf_hi = vld1q_u8(shuf_hi_a);
    const uint8x16_t bit_m   = vld1q_u8(bit_m_a);
    float32x4_t acc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const size_t boff = (size_t)b * 24ULL;
        if (b + 4 < nb) {
            OROCHI_PREFETCH(rows[0] + boff + 96); OROCHI_PREFETCH(rows[1] + boff + 96);
            OROCHI_PREFETCH(rows[2] + boff + 96); OROCHI_PREFETCH(rows[3] + boff + 96);
        }
        const int8_t* xp = xq.qs + (b << 5);
        int8x16_t x0a = vld1q_s8(xp +   0), x0b = vld1q_s8(xp +  16);
        int8x16_t x1a = vld1q_s8(xp +  32), x1b = vld1q_s8(xp +  48);
        int8x16_t x2a = vld1q_s8(xp +  64), x2b = vld1q_s8(xp +  80);
        int8x16_t x3a = vld1q_s8(xp +  96), x3b = vld1q_s8(xp + 112);
        float32x4_t fxd  = vld1q_f32(xq.d + b);
        float32x4_t fsum = vcvtq_f32_s32(vld1q_s32(xq.sum32 + b));
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            const float wd_a[4] = {
                fp16_to_f32_fast(rd_u16(bp +  0)), fp16_to_f32_fast(rd_u16(bp + 24)),
                fp16_to_f32_fast(rd_u16(bp + 48)), fp16_to_f32_fast(rd_u16(bp + 72))
            };
            const float wm_a[4] = {
                fp16_to_f32_fast(rd_u16(bp +  2)), fp16_to_f32_fast(rd_u16(bp + 26)),
                fp16_to_f32_fast(rd_u16(bp + 50)), fp16_to_f32_fast(rd_u16(bp + 74))
            };
            int8x16_t w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
            neon_unpack32_q5_1(bp +  0, mask0f, v16, shuf_lo, shuf_hi, bit_m, w0a, w0b);
            neon_unpack32_q5_1(bp + 24, mask0f, v16, shuf_lo, shuf_hi, bit_m, w1a, w1b);
            neon_unpack32_q5_1(bp + 48, mask0f, v16, shuf_lo, shuf_hi, bit_m, w2a, w2b);
            neon_unpack32_q5_1(bp + 72, mask0f, v16, shuf_lo, shuf_hi, bit_m, w3a, w3b);
            int32x4_t dots = hsum4x128_s32_neon(
                dot32_s8_s8_vec_neon_reg(w0a, w0b, x0a, x0b),
                dot32_s8_s8_vec_neon_reg(w1a, w1b, x1a, x1b),
                dot32_s8_s8_vec_neon_reg(w2a, w2b, x2a, x2b),
                dot32_s8_s8_vec_neon_reg(w3a, w3b, x3a, x3b));
            float32x4_t term = vfmaq_f32(vmulq_f32(vld1q_f32(wm_a), fsum), vld1q_f32(wd_a), vcvtq_f32_s32(dots));
            acc[r] = vfmaq_f32(acc[r], fxd, term);
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = vaddvq_f32(acc[r]);
    for (; b < nb; ++b) {
        const size_t boff = (size_t)b * 24ULL;
        int8x16_t x0 = vld1q_s8(xq.qs + (b << 5));
        int8x16_t x1 = vld1q_s8(xq.qs + (b << 5) + 16);
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            const float d = fp16_to_f32_fast(rd_u16(bp)), m = fp16_to_f32_fast(rd_u16(bp + 2));
            int8x16_t w0, w1;
            neon_unpack32_q5_1(bp, mask0f, v16, shuf_lo, shuf_hi, bit_m, w0, w1);
            int32_t dot = vaddvq_s32(dot32_s8_s8_vec_neon_reg(w0, w1, x0, x1));
            out4[r] += xq.d[b] * (d * (float)dot + m * (float)xq.sum32[b]);
        }
    }
#else
    const ActQ8* xp = &xq;
    for (int r = 0; r < 4; ++r) dot1xB_q5_1<1>(r0 + (size_t)r * rb, K, &xp, &out4[r]);
#endif
}

static inline void dot4x1_q4_0(const uint8_t* __restrict__ r0, size_t rb, int K,
                               const ActQ8& xq, float out4[4]) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot4x1_q4_0_avx512_vnni(r0, rb, K, xq, out4); return; }
#endif
    const ActQ8* xp = &xq;
    for (int r = 0; r < 4; ++r) dot1xB_q4_0<1>(r0 + (size_t)r * rb, K, &xp, &out4[r]);
}

static inline void dot4x1_q8_0(const uint8_t* __restrict__ r0, size_t rb, int K,
                               const ActQ8& xq, float out4[4]) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot4x1_q8_0_avx512_vnni(r0, rb, K, xq, out4); return; }
#endif
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
#if defined(OROCHI_ARCH_ARM64)
    const int nb = K >> 5;
    float32x4_t acc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const size_t boff = (size_t)b * 34ULL;
        if (b + 4 < nb) {
            OROCHI_PREFETCH(rows[0] + boff + 136);
            OROCHI_PREFETCH(rows[1] + boff + 136);
            OROCHI_PREFETCH(rows[2] + boff + 136);
            OROCHI_PREFETCH(rows[3] + boff + 136);
        }
        const int8_t* xp = xq.qs + (b << 5);
        int8x16_t x0a = vld1q_s8(xp +   0), x0b = vld1q_s8(xp +  16);
        int8x16_t x1a = vld1q_s8(xp +  32), x1b = vld1q_s8(xp +  48);
        int8x16_t x2a = vld1q_s8(xp +  64), x2b = vld1q_s8(xp +  80);
        int8x16_t x3a = vld1q_s8(xp +  96), x3b = vld1q_s8(xp + 112);
        float32x4_t fxd = vld1q_f32(xq.d + b);
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            const float wd_arr[4] = {
                fp16_to_f32_fast(rd_u16(bp +   0)), fp16_to_f32_fast(rd_u16(bp +  34)),
                fp16_to_f32_fast(rd_u16(bp +  68)), fp16_to_f32_fast(rd_u16(bp + 102))
            };
            int32x4_t p0 = dot32_s8_s8_vec_neon_reg(vld1q_s8(reinterpret_cast<const int8_t*>(bp +   2)), vld1q_s8(reinterpret_cast<const int8_t*>(bp +  18)), x0a, x0b);
            int32x4_t p1 = dot32_s8_s8_vec_neon_reg(vld1q_s8(reinterpret_cast<const int8_t*>(bp +  36)), vld1q_s8(reinterpret_cast<const int8_t*>(bp +  52)), x1a, x1b);
            int32x4_t p2 = dot32_s8_s8_vec_neon_reg(vld1q_s8(reinterpret_cast<const int8_t*>(bp +  70)), vld1q_s8(reinterpret_cast<const int8_t*>(bp +  86)), x2a, x2b);
            int32x4_t p3 = dot32_s8_s8_vec_neon_reg(vld1q_s8(reinterpret_cast<const int8_t*>(bp + 104)), vld1q_s8(reinterpret_cast<const int8_t*>(bp + 120)), x3a, x3b);
            int32x4_t dots = hsum4x128_s32_neon(p0, p1, p2, p3);
            acc[r] = vfmaq_f32(acc[r], vmulq_f32(vld1q_f32(wd_arr), fxd), vcvtq_f32_s32(dots));
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = vaddvq_f32(acc[r]);
    for (; b < nb; ++b) {
        const size_t boff = (size_t)b * 34ULL;
        int8x16_t x0 = vld1q_s8(xq.qs + (b << 5));
        int8x16_t x1 = vld1q_s8(xq.qs + (b << 5) + 16);
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            float d = fp16_to_f32_fast(rd_u16(bp));
            int32_t dot = vaddvq_s32(dot32_s8_s8_vec_neon_reg(
                vld1q_s8(reinterpret_cast<const int8_t*>(bp + 2)),
                vld1q_s8(reinterpret_cast<const int8_t*>(bp + 18)), x0, x1));
            out4[r] += d * xq.d[b] * (float)dot;
        }
    }
#else
    const ActQ8* xp = &xq;
    for (int r = 0; r < 4; ++r) dot1xB_q8_0<1>(rows[r], K, &xp, &out4[r]);
#endif
}

static inline void dot4x1_q6_k(const uint8_t* __restrict__ r0, size_t rb, int K,
                               const ActQ8& xq, float out4[4]) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot4x1_q6_k_avx512_vnni(r0, rb, K, xq, out4); return; }
#endif
    const ActQ8* xp = &xq;
    dot1xB_q6_k<1>(r0 + 0 * rb, K, &xp, &out4[0]);
    dot1xB_q6_k<1>(r0 + 1 * rb, K, &xp, &out4[1]);
    dot1xB_q6_k<1>(r0 + 2 * rb, K, &xp, &out4[2]);
    dot1xB_q6_k<1>(r0 + 3 * rb, K, &xp, &out4[3]);
}

static inline void dot4x1_iq4_xs(const uint8_t* __restrict__ r0, size_t rb, int K,
                                 const ActQ8& xq, float out4[4]) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot4x1_iq4_xs_avx512_vnni(r0, rb, K, xq, out4); return; }
#endif
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
#if defined(OROCHI_ARCH_ARM64)
    // True 4-row simultaneous ARM64 NEON+SDOT IQ4_XS GEMV: loads ActQ8 ONCE across all 4 rows!
    const int nb = K >> 8;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t  lut    = vld1q_s8(kvalues_iq4nl);
    float32x4_t acc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    for (int b = 0; b < nb; ++b) {
        const size_t boff = (size_t)b * 136ULL;
        if (b + 1 < nb) {
            OROCHI_PREFETCH(rows[0] + boff + 136); OROCHI_PREFETCH(rows[1] + boff + 136);
            OROCHI_PREFETCH(rows[2] + boff + 136); OROCHI_PREFETCH(rows[3] + boff + 136);
        }
        float d4[4];
        int8_t sc[4][8];
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            d4[r] = fp16_to_f32_fast(rd_u16(bp));
            unpack_scales_iq4_xs(bp, sc[r]);
        }
        const int b32_base = b << 3;
        for (int half = 0; half < 2; ++half) {
            const int s0 = b32_base + (half << 2);
            const int sb = half << 2;
            const int8_t* xp = xq.qs + (s0 << 5);
            int8x16_t x0a = vld1q_s8(xp +   0), x0b = vld1q_s8(xp +  16);
            int8x16_t x1a = vld1q_s8(xp +  32), x1b = vld1q_s8(xp +  48);
            int8x16_t x2a = vld1q_s8(xp +  64), x2b = vld1q_s8(xp +  80);
            int8x16_t x3a = vld1q_s8(xp +  96), x3b = vld1q_s8(xp + 112);
            float32x4_t fxd = vld1q_f32(xq.d + s0);

            for (int r = 0; r < 4; ++r) {
                const uint8_t* qh = rows[r] + boff + 8 + (half << 6);
                uint8x16_t u0 = vld1q_u8(qh +  0), u1 = vld1q_u8(qh + 16);
                uint8x16_t u2 = vld1q_u8(qh + 32), u3 = vld1q_u8(qh + 48);
                int32x4_t dots = hsum4x128_s32_neon(
                    dot32_s8_s8_vec_neon_reg(vqtbl1q_s8(lut, vandq_u8(u0, mask0f)), vqtbl1q_s8(lut, vshrq_n_u8(u0, 4)), x0a, x0b),
                    dot32_s8_s8_vec_neon_reg(vqtbl1q_s8(lut, vandq_u8(u1, mask0f)), vqtbl1q_s8(lut, vshrq_n_u8(u1, 4)), x1a, x1b),
                    dot32_s8_s8_vec_neon_reg(vqtbl1q_s8(lut, vandq_u8(u2, mask0f)), vqtbl1q_s8(lut, vshrq_n_u8(u2, 4)), x2a, x2b),
                    dot32_s8_s8_vec_neon_reg(vqtbl1q_s8(lut, vandq_u8(u3, mask0f)), vqtbl1q_s8(lut, vshrq_n_u8(u3, 4)), x3a, x3b));
                const float sc4[4] = {
                    d4[r] * (float)sc[r][sb + 0], d4[r] * (float)sc[r][sb + 1],
                    d4[r] * (float)sc[r][sb + 2], d4[r] * (float)sc[r][sb + 3]
                };
                acc[r] = vfmaq_f32(acc[r], vmulq_f32(fxd, vld1q_f32(sc4)), vcvtq_f32_s32(dots));
            }
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = vaddvq_f32(acc[r]);
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    // True 4-row simultaneous AVX2+FMA IQ4_XS GEMV:
    // Loads ActQ8 ONCE across ALL 4 rows, zero vperm2i128, zero register spills (10 live regs <= 16 YMMs),
    // and bit-exact 0-ULP parity with dot1xB_iq4_xs<B>!
    const int nb = K >> 8;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i lut    = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
    __m128 acc[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
    for (int b = 0; b < nb; ++b) {
        const size_t boff = (size_t)b * 136ULL;
        if (b + 1 < nb) {
            OROCHI_PREFETCH(rows[0] + boff + 136); OROCHI_PREFETCH(rows[1] + boff + 136);
            OROCHI_PREFETCH(rows[2] + boff + 136); OROCHI_PREFETCH(rows[3] + boff + 136);
            OROCHI_PREFETCH(rows[0] + boff + 200); OROCHI_PREFETCH(rows[1] + boff + 200);
            OROCHI_PREFETCH(rows[2] + boff + 200); OROCHI_PREFETCH(rows[3] + boff + 200);
        }
        float d4[4];
        int8_t sc[4][8];
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            d4[r] = fp16_to_f32_simd(rd_u16(bp));
            unpack_scales_iq4_xs(bp, sc[r]);
        }
        const int b32_base = b << 3;
        for (int pair = 0; pair < 4; ++pair) {
            const int s0 = b32_base + (pair << 1);
            const int sb = pair << 1;
            const int8_t* xp = xq.qs + (s0 << 5);
            const __m256i x_lo = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp +  0))),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 32)), 1);
            const __m256i x_hi = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 16))),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 48)), 1);
            const __m128 fxd = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(xq.d + s0)));

            for (int r = 0; r < 4; ++r) {
                const __m256i r01  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r] + boff + 8 + (pair << 5)));
                const __m256i w_lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(r01, mask0f));
                const __m256i w_hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r01, 4), mask0f));
                __m256i p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w_lo), _mm256_sign_epi8(x_lo, w_lo)), ones16);
                __m256i p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w_hi), _mm256_sign_epi8(x_hi, w_hi)), ones16);
                __m256i p01  = _mm256_add_epi32(p_lo, p_hi);
                __m128i a0   = _mm256_castsi256_si128(p01);
                __m128i a1   = _mm256_extracti128_si256(p01, 1);
                __m128i s01  = _mm_add_epi32(_mm_unpacklo_epi32(a0, a1), _mm_unpackhi_epi32(a0, a1));
                __m128i d01  = _mm_add_epi32(s01, _mm_srli_si128(s01, 8));
                __m128  vd2  = _mm_set_ps(0.0f, 0.0f, d4[r] * (float)sc[r][sb + 1], d4[r] * (float)sc[r][sb + 0]);
                acc[r] = _mm_fmadd_ps(_mm_mul_ps(fxd, vd2), _mm_cvtepi32_ps(d01), acc[r]);
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        out4[r] = _mm_cvtss_f32(_mm_add_ss(acc[r], _mm_movehdup_ps(acc[r])));
    }
#else
    const ActQ8* xp = &xq;
    for (int r = 0; r < 4; ++r) dot1xB_iq4_xs<1>(rows[r], K, &xp, &out4[r]);
#endif
}

static inline void dot4x1_iq4_nl(const uint8_t* __restrict__ r0, size_t rb, int K,
                                 const ActQ8& xq, float out4[4]) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) { dot4x1_iq4_nl_avx512_vnni(r0, rb, K, xq, out4); return; }
#endif
    const uint8_t* rows[4] = { r0, r0 + rb, r0 + 2 * rb, r0 + 3 * rb };
#if defined(OROCHI_ARCH_ARM64)
    const int nb = K >> 5;
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t  lut    = vld1q_s8(kvalues_iq4nl);
    float32x4_t acc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const size_t boff = (size_t)b * 18ULL;
        if (b + 4 < nb) {
            OROCHI_PREFETCH(rows[0] + boff + 72); OROCHI_PREFETCH(rows[1] + boff + 72);
            OROCHI_PREFETCH(rows[2] + boff + 72); OROCHI_PREFETCH(rows[3] + boff + 72);
        }
        const int8_t* xp = xq.qs + (b << 5);
        int8x16_t x0a = vld1q_s8(xp +   0), x0b = vld1q_s8(xp +  16);
        int8x16_t x1a = vld1q_s8(xp +  32), x1b = vld1q_s8(xp +  48);
        int8x16_t x2a = vld1q_s8(xp +  64), x2b = vld1q_s8(xp +  80);
        int8x16_t x3a = vld1q_s8(xp +  96), x3b = vld1q_s8(xp + 112);
        float32x4_t fxd = vld1q_f32(xq.d + b);
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            const float wd_a[4] = {
                fp16_to_f32_fast(rd_u16(bp +  0)), fp16_to_f32_fast(rd_u16(bp + 18)),
                fp16_to_f32_fast(rd_u16(bp + 36)), fp16_to_f32_fast(rd_u16(bp + 54))
            };
            uint8x16_t u0 = vld1q_u8(bp +  2), u1 = vld1q_u8(bp + 20);
            uint8x16_t u2 = vld1q_u8(bp + 38), u3 = vld1q_u8(bp + 56);
            int32x4_t dots = hsum4x128_s32_neon(
                dot32_s8_s8_vec_neon_reg(vqtbl1q_s8(lut, vandq_u8(u0, mask0f)), vqtbl1q_s8(lut, vshrq_n_u8(u0, 4)), x0a, x0b),
                dot32_s8_s8_vec_neon_reg(vqtbl1q_s8(lut, vandq_u8(u1, mask0f)), vqtbl1q_s8(lut, vshrq_n_u8(u1, 4)), x1a, x1b),
                dot32_s8_s8_vec_neon_reg(vqtbl1q_s8(lut, vandq_u8(u2, mask0f)), vqtbl1q_s8(lut, vshrq_n_u8(u2, 4)), x2a, x2b),
                dot32_s8_s8_vec_neon_reg(vqtbl1q_s8(lut, vandq_u8(u3, mask0f)), vqtbl1q_s8(lut, vshrq_n_u8(u3, 4)), x3a, x3b));
            acc[r] = vfmaq_f32(acc[r], vmulq_f32(vld1q_f32(wd_a), fxd), vcvtq_f32_s32(dots));
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = vaddvq_f32(acc[r]);
    for (; b < nb; ++b) {
        const size_t boff = (size_t)b * 18ULL;
        const int8_t* xp = xq.qs + (b << 5);
        int8x16_t xa = vld1q_s8(xp + 0), xb = vld1q_s8(xp + 16);
        const float xd = xq.d[b];
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            uint8x16_t u0 = vld1q_u8(bp + 2);
            int32_t dot = vaddvq_s32(dot32_s8_s8_vec_neon_reg(
                vqtbl1q_s8(lut, vandq_u8(u0, mask0f)), vqtbl1q_s8(lut, vshrq_n_u8(u0, 4)), xa, xb));
            out4[r] += fp16_to_f32_fast(rd_u16(bp)) * xd * (float)dot;
        }
    }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const int nb = K >> 5;
    const __m128i mask0f_128 = _mm_set1_epi8(0x0F);
    const __m256i ones16     = _mm256_set1_epi16(1);
    const __m256i lut        = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
    auto unpack32_nl = [&](const uint8_t* qs) -> __m256i {
        __m128i rv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        __m256i idx = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_and_si128(rv, mask0f_128)),
            _mm_and_si128(_mm_srli_epi16(rv, 4), mask0f_128), 1);
        return _mm256_shuffle_epi8(lut, idx);
    };
    __m128 acc[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const size_t boff = (size_t)b * 18ULL;
        if (b + 4 < nb) {
            OROCHI_PREFETCH(rows[0] + boff + 72); OROCHI_PREFETCH(rows[1] + boff + 72);
            OROCHI_PREFETCH(rows[2] + boff + 72); OROCHI_PREFETCH(rows[3] + boff + 72);
        }
        const int8_t* xp = xq.qs + (b << 5);
        const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp +  0));
        const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32));
        const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 64));
        const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 96));
        const __m128  fxd = _mm_loadu_ps(xq.d + b);
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            __m128 wd = _mm_set_ps(fp16_to_f32_simd(rd_u16(bp + 54)), fp16_to_f32_simd(rd_u16(bp + 36)),
                                   fp16_to_f32_simd(rd_u16(bp + 18)), fp16_to_f32_simd(rd_u16(bp +  0)));
            __m256i w0 = unpack32_nl(bp +  2), w1 = unpack32_nl(bp + 20);
            __m256i w2 = unpack32_nl(bp + 38), w3 = unpack32_nl(bp + 56);
            __m128i dots = hsum4x256_i32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(xv0, w0)), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(xv1, w1)), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(xv2, w2)), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(xv3, w3)), ones16));
            acc[r] = _mm_fmadd_ps(_mm_mul_ps(wd, fxd), _mm_cvtepi32_ps(dots), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = hsum128_f32(acc[r]);
    for (; b < nb; ++b) {
        const size_t boff = (size_t)b * 18ULL;
        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq.qs + (b << 5)));
        const float xd = xq.d[b];
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = rows[r] + boff;
            __m256i w0 = unpack32_nl(bp + 2);
            int32_t dot = hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(xv, w0)), ones16));
            out4[r] += fp16_to_f32_simd(rd_u16(bp)) * xd * (float)dot;
        }
    }
#else
    const ActQ8* xp = &xq;
    for (int r = 0; r < 4; ++r) dot1xB_iq4_nl<1>(rows[r], K, &xp, &out4[r]);
#endif
}

// Generic row dot-product across M tokens (chunked into <=8 register tiles!)
static inline void dot1xM_raw(const uint8_t* __restrict__ row, uint32_t ggml_type, int K,
                              const ActQ8* const* __restrict__ xs, int M, float* __restrict__ out) {
    auto run_dispatch = [&](auto fn) {
        int off = 0;
        while (M - off >= 8) { fn(std::integral_constant<int, 8>{}, row, K, xs + off, out + off); off += 8; }
        switch (M - off) {
            case 7: fn(std::integral_constant<int, 7>{}, row, K, xs + off, out + off); break;
            case 6: fn(std::integral_constant<int, 6>{}, row, K, xs + off, out + off); break;
            case 5: fn(std::integral_constant<int, 5>{}, row, K, xs + off, out + off); break;
            case 4: fn(std::integral_constant<int, 4>{}, row, K, xs + off, out + off); break;
            case 3: fn(std::integral_constant<int, 3>{}, row, K, xs + off, out + off); break;
            case 2: fn(std::integral_constant<int, 2>{}, row, K, xs + off, out + off); break;
            case 1: fn(std::integral_constant<int, 1>{}, row, K, xs + off, out + off); break;
            default: break;
        }
    };
    switch (ggml_type) {
        case GGML_Q2_K:   run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_q2_k<ic.value>(r, k, x, o); });   return;
        case GGML_Q3_K:   run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_q3_k<ic.value>(r, k, x, o); });   return;
        case GGML_Q4_K:   run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_q4_k<ic.value>(r, k, x, o); });   return;
        case GGML_Q4_0:   run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_q4_0<ic.value>(r, k, x, o); });   return;
        case GGML_Q5_0:   run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_q5_0<ic.value>(r, k, x, o); });   return;
        case GGML_Q5_1:   run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_q5_1<ic.value>(r, k, x, o); });   return;
        case GGML_Q5_K:   run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_q5_k<ic.value>(r, k, x, o); });   return;
        case GGML_Q6_K:   run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_q6_k<ic.value>(r, k, x, o); });   return;
        case GGML_Q8_0:   run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_q8_0<ic.value>(r, k, x, o); });   return;
        case GGML_IQ4_XS: run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_iq4_xs<ic.value>(r, k, x, o); }); return;
        case GGML_IQ4_NL: run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_iq4_nl<ic.value>(r, k, x, o); }); return;
        case GGML_F16:    run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_f16<ic.value>(r, k, x, o); });    return;
        case GGML_BF16:   run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_bf16<ic.value>(r, k, x, o); });   return;
        case GGML_F32:    run_dispatch([](auto ic, const uint8_t* r, int k, const ActQ8* const* x, float* o){ dot1xB_f32<ic.value>(r, k, x, o); });    return;
        default: {
            alignas(64) float tmp_stk[8192];
            std::vector<float> tmp_dyn;
            float* tmp = tmp_stk;
            if (K > 8192) { tmp_dyn.resize((size_t)K); tmp = tmp_dyn.data(); }
            dequant_row_any(row, ggml_type, K, tmp);
            for (int t = 0; t < M; ++t) {
                float s = 0.0f;
                const float* xp = xs[t]->x;
                for (int c = 0; c < K; ++c) s += tmp[c] * xp[c];
                out[t] = s;
            }
            return;
        }
    }
}

static inline void dot4x1_raw(const uint8_t* __restrict__ r0, size_t rb, uint32_t ggml_type, int K,
                              const ActQ8& xq, float out4[4]) {
    switch (ggml_type) {
        case GGML_Q4_K:   dot4x1_q4_k(r0, rb, K, xq, out4);   return;
        case GGML_Q5_K:   dot4x1_q5_k(r0, rb, K, xq, out4);   return;
        case GGML_Q5_0:   dot4x1_q5_0(r0, rb, K, xq, out4);   return;
        case GGML_Q5_1:   dot4x1_q5_1(r0, rb, K, xq, out4);   return;
        case GGML_Q4_0:   dot4x1_q4_0(r0, rb, K, xq, out4);   return;
        case GGML_Q8_0:   dot4x1_q8_0(r0, rb, K, xq, out4);   return;
        case GGML_Q6_K:   dot4x1_q6_k(r0, rb, K, xq, out4);   return;
        case GGML_IQ4_XS: dot4x1_iq4_xs(r0, rb, K, xq, out4); return;
        case GGML_IQ4_NL: dot4x1_iq4_nl(r0, rb, K, xq, out4); return;
        default: {
            const ActQ8* xp = &xq;
            for (int r = 0; r < 4; ++r)
                dot1xM_raw(r0 + (size_t)r * rb, ggml_type, K, &xp, 1, &out4[r]);
            return;
        }
    }
}

// ============================================================================
// 64-Byte Cache-Line Aligned 4-Row Interleaved Repacked Matrix
// Full SIMD across ALL 7 supported types (Q4_K, Q4_0, Q5_K, Q6_K, Q8_0, F16, BF16)
// + AVX-512 VNNI runtime dispatch on x86_64!
// ============================================================================
struct RepackedMatrix {
    uint32_t ggml_type = 0;
    int N = 0;
    int K = 0;
    int n_blocks = 0;
    size_t blk_bytes = 0;
    size_t group4_stride = 0;
    size_t tile_stride   = 0;
    uint8_t* data = nullptr;
    size_t alloc_bytes = 0;

    RepackedMatrix() = default;
    ~RepackedMatrix() { clear(); }
    RepackedMatrix(const RepackedMatrix&) = delete;
    RepackedMatrix& operator=(const RepackedMatrix&) = delete;
    RepackedMatrix(RepackedMatrix&& o) noexcept { *this = std::move(o); }
    RepackedMatrix& operator=(RepackedMatrix&& o) noexcept {
        if (this != &o) {
            clear();
            ggml_type = o.ggml_type; N = o.N; K = o.K; n_blocks = o.n_blocks;
            blk_bytes = o.blk_bytes; group4_stride = o.group4_stride;
            tile_stride = o.tile_stride; data = o.data; alloc_bytes = o.alloc_bytes;
            o.data = nullptr; o.alloc_bytes = 0; o.N = o.K = 0;
        }
        return *this;
    }

    void clear() {
        if (data) {
#if defined(_WIN32)
            _aligned_free(data);
#else
            std::free(data);
#endif
            data = nullptr;
        }
        alloc_bytes = 0;
        N = K = 0;
    }

    bool valid() const { return data != nullptr && N > 0 && K > 0; }

    static bool supports_type(uint32_t t) {
        return t == GGML_Q4_K || t == GGML_Q4_0 || t == GGML_Q5_K ||
               t == GGML_Q6_K || t == GGML_Q8_0 || t == GGML_F16 || t == GGML_BF16;
    }
};

static inline bool repack_matrix_4row(const uint8_t* raw_src, uint32_t ggml_type, int N, int K,
                                      RepackedMatrix& out) {
    out.clear();
    if (!raw_src || N <= 0 || K <= 0 || !RepackedMatrix::supports_type(ggml_type)) return false;

    int be = quant_block_elems(ggml_type);
    size_t bb = quant_block_bytes(ggml_type);
    if (ggml_type == GGML_F16 || ggml_type == GGML_BF16) {
        if ((K & 31) != 0) return false;
        be = 32;
        bb = 64;
    } else {
        if (be <= 0 || bb == 0 || (K % be) != 0) return false;
    }

    const int n_blocks = K / be;
    const size_t row_b = (size_t)n_blocks * bb;
    const size_t g4_stride = ((bb * 4ULL) + 63ULL) & ~63ULL;
    const size_t t_stride  = (size_t)n_blocks * g4_stride;
    const int n_tiles      = (N + 3) >> 2;
    const size_t total_b   = (size_t)n_tiles * t_stride;

    void* mem = nullptr;
#if defined(_WIN32)
    mem = _aligned_malloc(total_b, 64);
#else
    if (posix_memalign(&mem, 64, std::max<size_t>(64, total_b)) != 0) mem = nullptr;
#endif
    if (!mem) return false;
    std::memset(mem, 0, total_b);

    uint8_t* dst = static_cast<uint8_t*>(mem);
    for (int t = 0; t < n_tiles; ++t) {
        const int r0 = t << 2;
        uint8_t* td = dst + (size_t)t * t_stride;
        for (int b = 0; b < n_blocks; ++b) {
            uint8_t* gd = td + (size_t)b * g4_stride;
            for (int r = 0; r < 4; ++r) {
                if (r0 + r < N) {
                    const uint8_t* sr = raw_src + (size_t)(r0 + r) * row_b + (size_t)b * bb;
                    std::memcpy(gd + (size_t)r * bb, sr, bb);
                }
            }
        }
    }

    out.ggml_type     = ggml_type;
    out.N             = N;
    out.K             = K;
    out.n_blocks      = n_blocks;
    out.blk_bytes     = bb;
    out.group4_stride = g4_stride;
    out.tile_stride   = t_stride;
    out.data          = dst;
    out.alloc_bytes   = total_b;
    return true;
}

#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot4xB_repacked_kquants_avx512_vnni(const RepackedMatrix& M, int tile_idx,
                                                const ActQ8* const* __restrict__ xs,
                                                float out4[4][B]) {
    const uint8_t* td = M.data + (size_t)tile_idx * M.tile_stride;
    const size_t bb = M.blk_bytes;
    const size_t gs = M.group4_stride;
    const int nb = M.n_blocks;
    __m128 acc[4][B];
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < B; ++t) acc[r][t] = _mm_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const uint8_t* gp = td + (size_t)b * gs;
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(gp + gs), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(gp + gs + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(gp + gs + 128), _MM_HINT_T0);
        }
        const int b32_base = b << 3;
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = gp + (size_t)r * bb;
            if (M.ggml_type == GGML_Q4_K)      block_q4_k_avx512_vnni<B>(bp, b32_base, xs, acc[r]);
            else if (M.ggml_type == GGML_Q5_K) block_q5_k_avx512_vnni<B>(bp, b32_base, xs, acc[r]);
            else if (M.ggml_type == GGML_Q6_K) block_q6_k_avx512_vnni<B>(bp, b32_base, xs, acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < B; ++t) out4[r][t] = vnni_hsum128_f32(acc[r][t]);
}

template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void dot4xB_repacked_q8_0_avx512_vnni(const RepackedMatrix& M, int tile_idx,
                                             const ActQ8* const* __restrict__ xs,
                                             float out4[4][B]) {
    const uint8_t* td = M.data + (size_t)tile_idx * M.tile_stride;
    const size_t bb = M.blk_bytes; // 34
    const size_t gs = M.group4_stride;
    const int nb = M.n_blocks;
    const __m512i x80  = _mm512_set1_epi8((char)0x80);
    const __m512i z512 = _mm512_setzero_si512();
    __m128 acc[4][B];
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < B; ++t) acc[r][t] = _mm_setzero_ps();

    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const uint8_t* gp0 = td + (size_t)(b + 0) * gs;
        const uint8_t* gp1 = td + (size_t)(b + 1) * gs;
        const uint8_t* gp2 = td + (size_t)(b + 2) * gs;
        const uint8_t* gp3 = td + (size_t)(b + 3) * gs;
        if (b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(td + (size_t)(b + 4) * gs), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(td + (size_t)(b + 5) * gs), _MM_HINT_T0);
        }
        __m512i w01[4], w23[4];
        __m128  wd[4];
        for (int r = 0; r < 4; ++r) {
            const uint8_t* p0 = gp0 + (size_t)r * bb;
            const uint8_t* p1 = gp1 + (size_t)r * bb;
            const uint8_t* p2 = gp2 + (size_t)r * bb;
            const uint8_t* p3 = gp3 + (size_t)r * bb;
            wd[r] = _mm_set_ps(_cvtsh_ss(rd_u16(p3)), _cvtsh_ss(rd_u16(p2)),
                               _cvtsh_ss(rd_u16(p1)), _cvtsh_ss(rd_u16(p0)));
            w01[r] = _mm512_xor_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 2))),
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 2)), 1), x80);
            w23[r] = _mm512_xor_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + 2))),
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + 2)), 1), x80);
        }
        for (int t = 0; t < B; ++t) {
            const ActQ8* xt = xs[t];
            const __m512i x01  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5)));
            const __m512i x23  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b + 2) << 5)));
            const __m128  fxd  = _mm_loadu_ps(xt->d + b);
            const __m128i s128 = _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b)), 7);
            for (int r = 0; r < 4; ++r) {
                __m512i p01 = _mm512_dpbusd_epi32(z512, w01[r], x01);
                __m512i p23 = _mm512_dpbusd_epi32(z512, w23[r], x23);
                __m128i dots = vnni_hsum4x256_i32(
                    _mm512_castsi512_si256(p01), _mm512_extracti64x4_epi64(p01, 1),
                    _mm512_castsi512_si256(p23), _mm512_extracti64x4_epi64(p23, 1));
                acc[r][t] = _mm_fmadd_ps(_mm_mul_ps(wd[r], fxd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s128)), acc[r][t]);
            }
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < B; ++t) out4[r][t] = vnni_hsum128_f32(acc[r][t]);
    for (; b < nb; ++b) {
        const uint8_t* gp = td + (size_t)b * gs;
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = gp + (size_t)r * bb;
            const float d0 = _cvtsh_ss(rd_u16(bp));
            const int8_t* wq = reinterpret_cast<const int8_t*>(bp + 2);
            for (int t = 0; t < B; ++t) {
                const ActQ8* xt = xs[t];
                const int8_t* xp = xt->qs + (b << 5);
                int32_t s = 0;
                for (int j = 0; j < 32; ++j) s += (int)wq[j] * (int)xp[j];
                out4[r][t] += d0 * xt->d[b] * (float)s;
            }
        }
    }
}
#endif

// Compute 4 rows x B tokens from one 64B-aligned repacked tile (full SIMD for every type!)
template<int B>
static inline void dot4xB_repacked_tile(const RepackedMatrix& M, int tile_idx,
                                        const ActQ8* const* __restrict__ xs,
                                        float out4[4][B]) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni()) {
        if (M.ggml_type == GGML_Q4_K || M.ggml_type == GGML_Q5_K || M.ggml_type == GGML_Q6_K) {
            dot4xB_repacked_kquants_avx512_vnni<B>(M, tile_idx, xs, out4);
            return;
        }
        if (M.ggml_type == GGML_Q8_0) {
            dot4xB_repacked_q8_0_avx512_vnni<B>(M, tile_idx, xs, out4);
            return;
        }
    }
#endif

    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < B; ++t) out4[r][t] = 0.0f;

    const uint8_t* td = M.data + (size_t)tile_idx * M.tile_stride;
    const size_t bb = M.blk_bytes;
    const size_t gs = M.group4_stride;
    const int nb = M.n_blocks;

    if (M.ggml_type == GGML_Q4_K) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* gp = td + (size_t)b * gs;
            if (b + 1 < nb) { OROCHI_PREFETCH(gp + gs); OROCHI_PREFETCH(gp + gs + 64); OROCHI_PREFETCH(gp + gs + 128); }
            for (int r = 0; r < 4; ++r) {
                float tmp[B];
                // Reuse the exact vectorized 256-elem Q4_K kernel on this single block!
                // Offset xs by shifting via b32_base inline:
                const uint8_t* bp = gp + (size_t)r * bb;
                const float d    = fp16_to_f32_simd(rd_u16(bp));
                const float dmin = fp16_to_f32_simd(rd_u16(bp + 2));
                uint8_t sc[8], mn[8];
                unpack_scales_mins_k4(bp + 4, sc, mn);
                const uint8_t* q = bp + 16;
                const int b32_base = b << 3;
                (void)tmp;
#if defined(OROCHI_ARCH_ARM64)
                const uint8x16_t mask0f = vdupq_n_u8(0x0F);
                for (int half = 0; half < 2; ++half) {
                    const int c0 = half << 1, s0 = b32_base + (half << 2), sb = half << 2;
                    const uint8_t* q0 = q + (c0 << 5);
                    uint8x16_t r0a = vld1q_u8(q0 +  0), r0b = vld1q_u8(q0 + 16);
                    uint8x16_t r1a = vld1q_u8(q0 + 32), r1b = vld1q_u8(q0 + 48);
                    int8x16_t lo0a = vreinterpretq_s8_u8(vandq_u8(r0a, mask0f)), lo0b = vreinterpretq_s8_u8(vandq_u8(r0b, mask0f));
                    int8x16_t hi0a = vreinterpretq_s8_u8(vshrq_n_u8(r0a, 4)),    hi0b = vreinterpretq_s8_u8(vshrq_n_u8(r0b, 4));
                    int8x16_t lo1a = vreinterpretq_s8_u8(vandq_u8(r1a, mask0f)), lo1b = vreinterpretq_s8_u8(vandq_u8(r1b, mask0f));
                    int8x16_t hi1a = vreinterpretq_s8_u8(vshrq_n_u8(r1a, 4)),    hi1b = vreinterpretq_s8_u8(vshrq_n_u8(r1b, 4));
                    const float sc4[4] = { d * (float)sc[sb], d * (float)sc[sb + 1], d * (float)sc[sb + 2], d * (float)sc[sb + 3] };
                    const float mn4[4] = { dmin * (float)mn[sb], dmin * (float)mn[sb + 1], dmin * (float)mn[sb + 2], dmin * (float)mn[sb + 3] };
                    float32x4_t vd = vld1q_f32(sc4), vm = vld1q_f32(mn4);
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const int8_t* xp = xt->qs + (s0 << 5);
                        int32x4_t dots = hsum4x128_s32_neon(
                            dot32_s8_s8_vec_neon(lo0a, lo0b, xp +  0), dot32_s8_s8_vec_neon(hi0a, hi0b, xp + 32),
                            dot32_s8_s8_vec_neon(lo1a, lo1b, xp + 64), dot32_s8_s8_vec_neon(hi1a, hi1b, xp + 96));
                        float32x4_t fxd  = vld1q_f32(xt->d + s0);
                        float32x4_t fsum = vcvtq_f32_s32(vld1q_s32(xt->sum32 + s0));
                        out4[r][t] += vaddvq_f32(vmulq_f32(fxd, vfmsq_f32(vmulq_f32(vd, vcvtq_f32_s32(dots)), vm, fsum)));
                    }
                }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
                const __m256i mask0f = _mm256_set1_epi8(0x0F);
                const __m256i ones16 = _mm256_set1_epi16(1);
                for (int half = 0; half < 2; ++half) {
                    const int c0 = half << 1, s0 = b32_base + (half << 2), sb = half << 2;
                    __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + (c0 << 5)));
                    __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + ((c0 + 1) << 5)));
                    __m256i w0 = _mm256_and_si256(raw0, mask0f), w1 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f);
                    __m256i w2 = _mm256_and_si256(raw1, mask0f), w3 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f);
                    __m128 vd = _mm_mul_ps(_mm_set1_ps(d),    _mm_set_ps((float)sc[sb + 3], (float)sc[sb + 2], (float)sc[sb + 1], (float)sc[sb + 0]));
                    __m128 vm = _mm_mul_ps(_mm_set1_ps(dmin), _mm_set_ps((float)mn[sb + 3], (float)mn[sb + 2], (float)mn[sb + 1], (float)mn[sb + 0]));
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const int8_t* xp = xt->qs + (s0 << 5);
                        __m128i dots = hsum4x256_i32(
                            dot32_u8_i8_vec_avx2(w0, xp +  0, ones16), dot32_u8_i8_vec_avx2(w1, xp + 32, ones16),
                            dot32_u8_i8_vec_avx2(w2, xp + 64, ones16), dot32_u8_i8_vec_avx2(w3, xp + 96, ones16));
                        __m128 fxd  = _mm_loadu_ps(xt->d + s0);
                        __m128 fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0)));
                        out4[r][t] += hsum128_f32(_mm_mul_ps(fxd, _mm_fnmadd_ps(vm, fsum, _mm_mul_ps(vd, _mm_cvtepi32_ps(dots)))));
                    }
                }
#else
                for (int c = 0; c < 4; ++c) {
                    const uint8_t* qc = q + (c << 5);
                    const int s0 = b32_base + (c << 1), s1 = s0 + 1;
                    const float d0 = d * (float)sc[c << 1], d1 = d * (float)sc[(c << 1) + 1];
                    const float m0 = dmin * (float)mn[c << 1], m1 = dmin * (float)mn[(c << 1) + 1];
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const int8_t* x0 = xt->qs + (s0 << 5), *x1 = xt->qs + (s1 << 5);
                        int32_t dot0 = 0, dot1 = 0;
                        for (int l = 0; l < 32; ++l) {
                            dot0 += (int)(qc[l] & 0x0F) * (int)x0[l];
                            dot1 += (int)(qc[l] >> 4)   * (int)x1[l];
                        }
                        out4[r][t] += xt->d[s0] * (d0 * (float)dot0 - m0 * (float)xt->sum32[s0]) +
                                      xt->d[s1] * (d1 * (float)dot1 - m1 * (float)xt->sum32[s1]);
                    }
                }
#endif
            }
        }
        return;
    }

    if (M.ggml_type == GGML_Q4_0) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* gp = td + (size_t)b * gs;
            if (b + 2 < nb) { OROCHI_PREFETCH(gp + 2 * gs); OROCHI_PREFETCH(gp + 2 * gs + 64); }
            for (int r = 0; r < 4; ++r) {
                const uint8_t* bp = gp + (size_t)r * bb;
                const float d = fp16_to_f32_simd(rd_u16(bp));
#if defined(OROCHI_ARCH_ARM64)
                uint8x16_t raw = vld1q_u8(bp + 2);
                int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(0x0F)));
                int8x16_t w1 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    int32_t dot = vaddvq_s32(dot32_s8_s8_vec_neon(w0, w1, xt->qs + (b << 5)));
                    out4[r][t] += d * xt->d[b] * (float)(dot - 8 * xt->sum32[b]);
                }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
                const __m128i mask0f = _mm_set1_epi8(0x0F);
                const __m256i ones16 = _mm256_set1_epi16(1);
                __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
                __m256i wu = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(raw, mask0f)),
                                                     _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), 1);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    int32_t dot = hsum256_i32(dot32_u8_i8_vec_avx2(wu, xt->qs + (b << 5), ones16));
                    out4[r][t] += d * xt->d[b] * (float)(dot - 8 * xt->sum32[b]);
                }
#else
                const uint8_t* qs = bp + 2;
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    const int8_t* xq = xt->qs + (b << 5);
                    int32_t s = 0;
                    for (int j = 0; j < 16; ++j)
                        s += (int)(qs[j] & 0x0F) * (int)xq[j] + (int)(qs[j] >> 4) * (int)xq[j + 16];
                    out4[r][t] += d * xt->d[b] * (float)(s - 8 * xt->sum32[b]);
                }
#endif
            }
        }
        return;
    }

    if (M.ggml_type == GGML_Q8_0) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* gp = td + (size_t)b * gs;
            if (b + 2 < nb) { OROCHI_PREFETCH(gp + 2 * gs); OROCHI_PREFETCH(gp + 2 * gs + 64); }
            for (int r = 0; r < 4; ++r) {
                const uint8_t* bp = gp + (size_t)r * bb;
                const float d = fp16_to_f32_simd(rd_u16(bp));
#if defined(OROCHI_ARCH_ARM64)
                int8x16_t w0 = vld1q_s8(reinterpret_cast<const int8_t*>(bp + 2));
                int8x16_t w1 = vld1q_s8(reinterpret_cast<const int8_t*>(bp + 18));
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    out4[r][t] += d * xt->d[b] * (float)vaddvq_s32(dot32_s8_s8_vec_neon(w0, w1, xt->qs + (b << 5)));
                }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
                const __m256i ones16 = _mm256_set1_epi16(1);
                __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 2));
                __m256i aw = _mm256_sign_epi8(wv, wv);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    out4[r][t] += d * xt->d[b] * (float)hsum256_i32(dot32_i8_i8_vec_avx2(wv, aw, xt->qs + (b << 5), ones16));
                }
#else
                const int8_t* wq = reinterpret_cast<const int8_t*>(bp + 2);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    const int8_t* xq = xt->qs + (b << 5);
                    int32_t s = 0;
                    for (int j = 0; j < 32; ++j) s += (int)wq[j] * (int)xq[j];
                    out4[r][t] += d * xt->d[b] * (float)s;
                }
#endif
            }
        }
        return;
    }

    // Vectorized Q5_K, Q6_K, F16, BF16 repacked tiles
    for (int b = 0; b < nb; ++b) {
        const uint8_t* gp = td + (size_t)b * gs;
        if (b + 1 < nb) { OROCHI_PREFETCH(gp + gs); OROCHI_PREFETCH(gp + gs + 64); }
        for (int r = 0; r < 4; ++r) {
            const uint8_t* bp = gp + (size_t)r * bb;
            if (M.ggml_type == GGML_Q5_K) {
                const float d = fp16_to_f32_simd(rd_u16(bp)), dmin = fp16_to_f32_simd(rd_u16(bp + 2));
                uint8_t sc[8], mn[8];
                unpack_scales_mins_k4(bp + 4, sc, mn);
                const uint8_t* qh = bp + 16, *ql = bp + 48;
                const int b32_base = b << 3;
#if defined(OROCHI_ARCH_ARM64)
                const uint8x16_t mask0f = vdupq_n_u8(0x0F), v16 = vdupq_n_u8(16);
                uint8x16_t h0 = vld1q_u8(qh), h1 = vld1q_u8(qh + 16);
                for (int half = 0; half < 2; ++half) {
                    const int c0 = half << 1, c1 = c0 + 1, s0 = b32_base + (half << 2), sb = half << 2;
                    uint8x16_t r0a = vld1q_u8(ql + (c0 << 5)), r0b = vld1q_u8(ql + (c0 << 5) + 16);
                    uint8x16_t r1a = vld1q_u8(ql + (c1 << 5)), r1b = vld1q_u8(ql + (c1 << 5) + 16);
                    uint8x16_t m0l = vdupq_n_u8((uint8_t)(1u << (2 * c0))), m0h = vdupq_n_u8((uint8_t)(2u << (2 * c0)));
                    uint8x16_t m1l = vdupq_n_u8((uint8_t)(1u << (2 * c1))), m1h = vdupq_n_u8((uint8_t)(2u << (2 * c1)));
                    int8x16_t lo0a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r0a, mask0f), vandq_u8(vtstq_u8(h0, m0l), v16)));
                    int8x16_t lo0b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r0b, mask0f), vandq_u8(vtstq_u8(h1, m0l), v16)));
                    int8x16_t hi0a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r0a, 4),    vandq_u8(vtstq_u8(h0, m0h), v16)));
                    int8x16_t hi0b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r0b, 4),    vandq_u8(vtstq_u8(h1, m0h), v16)));
                    int8x16_t lo1a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r1a, mask0f), vandq_u8(vtstq_u8(h0, m1l), v16)));
                    int8x16_t lo1b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(r1b, mask0f), vandq_u8(vtstq_u8(h1, m1l), v16)));
                    int8x16_t hi1a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r1a, 4),    vandq_u8(vtstq_u8(h0, m1h), v16)));
                    int8x16_t hi1b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(r1b, 4),    vandq_u8(vtstq_u8(h1, m1h), v16)));
                    const float sc4[4] = { d * (float)sc[sb], d * (float)sc[sb + 1], d * (float)sc[sb + 2], d * (float)sc[sb + 3] };
                    const float mn4[4] = { dmin * (float)mn[sb], dmin * (float)mn[sb + 1], dmin * (float)mn[sb + 2], dmin * (float)mn[sb + 3] };
                    float32x4_t vd = vld1q_f32(sc4), vm = vld1q_f32(mn4);
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const int8_t* xp = xt->qs + (s0 << 5);
                        int32x4_t dots = hsum4x128_s32_neon(
                            dot32_s8_s8_vec_neon(lo0a, lo0b, xp +  0), dot32_s8_s8_vec_neon(hi0a, hi0b, xp + 32),
                            dot32_s8_s8_vec_neon(lo1a, lo1b, xp + 64), dot32_s8_s8_vec_neon(hi1a, hi1b, xp + 96));
                        float32x4_t fxd  = vld1q_f32(xt->d + s0);
                        float32x4_t fsum = vcvtq_f32_s32(vld1q_s32(xt->sum32 + s0));
                        out4[r][t] += vaddvq_f32(vmulq_f32(fxd, vfmsq_f32(vmulq_f32(vd, vcvtq_f32_s32(dots)), vm, fsum)));
                    }
                }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
                const __m256i mask0f = _mm256_set1_epi8(0x0F), v16 = _mm256_set1_epi8(16);
                const __m256i z256 = _mm256_setzero_si256(), ones16 = _mm256_set1_epi16(1);
                const __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                auto unpack_lo = [&](int c, __m256i raw) -> __m256i {
                    __m256i m = _mm256_set1_epi8((char)(1u << (2 * c)));
                    return _mm256_or_si256(_mm256_and_si256(raw, mask0f), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vh, m), z256), v16));
                };
                auto unpack_hi = [&](int c, __m256i raw) -> __m256i {
                    __m256i m = _mm256_set1_epi8((char)(2u << (2 * c)));
                    return _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f), _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vh, m), z256), v16));
                };
                for (int half = 0; half < 2; ++half) {
                    const int c0 = half << 1, s0 = b32_base + (half << 2), sb = half << 2;
                    __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + (c0 << 5)));
                    __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + ((c0 + 1) << 5)));
                    __m256i w0 = unpack_lo(c0, raw0), w1 = unpack_hi(c0, raw0);
                    __m256i w2 = unpack_lo(c0 + 1, raw1), w3 = unpack_hi(c0 + 1, raw1);
                    __m128 vd = _mm_mul_ps(_mm_set1_ps(d),    _mm_set_ps((float)sc[sb + 3], (float)sc[sb + 2], (float)sc[sb + 1], (float)sc[sb + 0]));
                    __m128 vm = _mm_mul_ps(_mm_set1_ps(dmin), _mm_set_ps((float)mn[sb + 3], (float)mn[sb + 2], (float)mn[sb + 1], (float)mn[sb + 0]));
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const int8_t* xp = xt->qs + (s0 << 5);
                        __m128i dots = hsum4x256_i32(
                            dot32_u8_i8_vec_avx2(w0, xp +  0, ones16), dot32_u8_i8_vec_avx2(w1, xp + 32, ones16),
                            dot32_u8_i8_vec_avx2(w2, xp + 64, ones16), dot32_u8_i8_vec_avx2(w3, xp + 96, ones16));
                        __m128 fxd  = _mm_loadu_ps(xt->d + s0);
                        __m128 fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0)));
                        out4[r][t] += hsum128_f32(_mm_mul_ps(fxd, _mm_fnmadd_ps(vm, fsum, _mm_mul_ps(vd, _mm_cvtepi32_ps(dots)))));
                    }
                }
#else
                for (int c = 0; c < 4; ++c) {
                    const uint8_t* qc = ql + (c << 5);
                    const uint8_t u1 = (uint8_t)(1u << (2 * c)), u2 = (uint8_t)(2u << (2 * c));
                    const int s0 = b32_base + (c << 1), s1 = s0 + 1;
                    const float d0 = d * (float)sc[c << 1], d1 = d * (float)sc[(c << 1) + 1];
                    const float m0 = dmin * (float)mn[c << 1], m1 = dmin * (float)mn[(c << 1) + 1];
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const int8_t* x0 = xt->qs + (s0 << 5), *x1 = xt->qs + (s1 << 5);
                        int32_t dot0 = 0, dot1 = 0;
                        for (int l = 0; l < 32; ++l) {
                            dot0 += ((int)(qc[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) * (int)x0[l];
                            dot1 += ((int)(qc[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) * (int)x1[l];
                        }
                        out4[r][t] += xt->d[s0] * (d0 * (float)dot0 - m0 * (float)xt->sum32[s0]) +
                                      xt->d[s1] * (d1 * (float)dot1 - m1 * (float)xt->sum32[s1]);
                    }
                }
#endif
            } else if (M.ggml_type == GGML_Q6_K) {
                const uint8_t* ql = bp, *qh = bp + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192);
                const float d = fp16_to_f32_simd(rd_u16(bp + 208));
#if defined(OROCHI_ARCH_ARM64)
                const uint8x16_t m0f = vdupq_n_u8(0x0F), m03 = vdupq_n_u8(0x03);
                const int8x16_t v32 = vdupq_n_s8(32);
                for (int h = 0; h < 2; ++h) {
                    const int b32 = (b << 3) + (h << 2);
                    uint8x16_t ql0a = vld1q_u8(ql +  0), ql0b = vld1q_u8(ql + 16);
                    uint8x16_t ql1a = vld1q_u8(ql + 32), ql1b = vld1q_u8(ql + 48);
                    uint8x16_t qha  = vld1q_u8(qh +  0), qhb  = vld1q_u8(qh + 16);
                    int8x16_t q1a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0a, m0f), vshlq_n_u8(vandq_u8(qha, m03), 4))), v32);
                    int8x16_t q1b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0b, m0f), vshlq_n_u8(vandq_u8(qhb, m03), 4))), v32);
                    int8x16_t q2a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1a, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qha, 2), m03), 4))), v32);
                    int8x16_t q2b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1b, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhb, 2), m03), 4))), v32);
                    int8x16_t q3a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0a, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qha, 4), m03), 4))), v32);
                    int8x16_t q3b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0b, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhb, 4), m03), 4))), v32);
                    int8x16_t q4a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1a, 4), vshlq_n_u8(vshrq_n_u8(qha, 6), 4))), v32);
                    int8x16_t q4b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1b, 4), vshlq_n_u8(vshrq_n_u8(qhb, 6), 4))), v32);
                    const float fsc0_a[4] = { d * (float)sc[0], d * (float)sc[1], d * (float)sc[2], d * (float)sc[3] };
                    const float fsc1_a[4] = { d * (float)sc[4], d * (float)sc[5], d * (float)sc[6], d * (float)sc[7] };
                    float32x4_t fsc0 = vld1q_f32(fsc0_a), fsc1 = vld1q_f32(fsc1_a);
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const int8_t* xp = xt->qs + (b32 << 5);
                        int32x4_t d01 = hsum4x128_s32_neon(
                            dot16_s8_s8_vec_neon(q1a, vld1q_s8(xp +  0)), dot16_s8_s8_vec_neon(q1b, vld1q_s8(xp + 16)),
                            dot16_s8_s8_vec_neon(q2a, vld1q_s8(xp + 32)), dot16_s8_s8_vec_neon(q2b, vld1q_s8(xp + 48)));
                        int32x4_t d23 = hsum4x128_s32_neon(
                            dot16_s8_s8_vec_neon(q3a, vld1q_s8(xp + 64)), dot16_s8_s8_vec_neon(q3b, vld1q_s8(xp + 80)),
                            dot16_s8_s8_vec_neon(q4a, vld1q_s8(xp + 96)), dot16_s8_s8_vec_neon(q4b, vld1q_s8(xp + 112)));
                        float32x4_t xd = vld1q_f32(xt->d + b32);
                        float32x4_t s = vfmaq_f32(vmulq_f32(vmulq_f32(fsc0, vzip1q_f32(xd, xd)), vcvtq_f32_s32(d01)),
                                                  vmulq_f32(fsc1, vzip2q_f32(xd, xd)), vcvtq_f32_s32(d23));
                        out4[r][t] += vaddvq_f32(s);
                    }
                    ql += 64; qh += 32; sc += 8;
                }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
                const __m256i m0f = _mm256_set1_epi8(0x0F), m03 = _mm256_set1_epi8(0x03), ones16 = _mm256_set1_epi16(1);
                const __m128i v32 = _mm_set1_epi32(32);
                auto hsum2x256_to_4 = [](__m256i p0, __m256i p1) -> __m128i {
                    __m128i a = _mm256_castsi256_si128(p0), bb1 = _mm256_extracti128_si256(p0, 1);
                    __m128i c = _mm256_castsi256_si128(p1), e   = _mm256_extracti128_si256(p1, 1);
                    return _mm_hadd_epi32(_mm_hadd_epi32(a, bb1), _mm_hadd_epi32(c, e));
                };
                for (int h = 0; h < 2; ++h) {
                    const int b32 = (b << 3) + (h << 2);
                    __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql +  0));
                    __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                    __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                    __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4));
                    __m256i u2 = _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4));
                    __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4));
                    __m256i u4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4));
                    __m128 fsc0 = _mm_mul_ps(_mm_set1_ps(d), _mm_set_ps((float)sc[3], (float)sc[2], (float)sc[1], (float)sc[0]));
                    __m128 fsc1 = _mm_mul_ps(_mm_set1_ps(d), _mm_set_ps((float)sc[7], (float)sc[6], (float)sc[5], (float)sc[4]));
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const int8_t* xp = xt->qs + (b32 << 5);
                        __m128i d01 = _mm_sub_epi32(hsum2x256_to_4(dot32_u8_i8_vec_avx2(u1, xp, ones16), dot32_u8_i8_vec_avx2(u2, xp + 32, ones16)),
                                                    _mm_mullo_epi32(v32, _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum16 + ((b32 + 0) << 1)))));
                        __m128i d23 = _mm_sub_epi32(hsum2x256_to_4(dot32_u8_i8_vec_avx2(u3, xp + 64, ones16), dot32_u8_i8_vec_avx2(u4, xp + 96, ones16)),
                                                    _mm_mullo_epi32(v32, _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum16 + ((b32 + 2) << 1)))));
                        __m128 xd = _mm_loadu_ps(xt->d + b32);
                        __m128 s = _mm_fmadd_ps(_mm_mul_ps(fsc1, _mm_shuffle_ps(xd, xd, 0xFA)), _mm_cvtepi32_ps(d23),
                                                _mm_mul_ps(_mm_mul_ps(fsc0, _mm_shuffle_ps(xd, xd, 0x50)), _mm_cvtepi32_ps(d01)));
                        out4[r][t] += hsum128_f32(s);
                    }
                    ql += 64; qh += 32; sc += 8;
                }
#else
                for (int h = 0; h < 2; ++h) {
                    int8_t qv[4][32];
                    for (int l = 0; l < 32; ++l) {
                        qv[0][l] = (int8_t)((int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                        qv[1][l] = (int8_t)((int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                        qv[2][l] = (int8_t)((int)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32);
                        qv[3][l] = (int8_t)((int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32);
                    }
                    const int b32 = (b << 3) + (h << 2);
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        float bsum = 0.0f;
                        for (int g = 0; g < 4; ++g) {
                            const int s32 = b32 + g;
                            const int8_t* xp = xt->qs + (s32 << 5);
                            int32_t d0 = 0, d1 = 0;
                            for (int l = 0; l < 16; ++l) d0 += (int)qv[g][l] * (int)xp[l];
                            for (int l = 16; l < 32; ++l) d1 += (int)qv[g][l] * (int)xp[l];
                            bsum += (float)(d0 * (int)sc[2 * g] + d1 * (int)sc[2 * g + 1]) * xt->d[s32];
                        }
                        out4[r][t] += d * bsum;
                    }
                    ql += 64; qh += 32; sc += 8;
                }
#endif
            } else if (M.ggml_type == GGML_F16) {
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(bp);
                const int off = b << 5;
#if defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                float32x4_t acc[B];
                for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);
                for (int c = 0; c < 32; c += 8) {
                    float16x8_t wh = vld1q_f16(reinterpret_cast<const __fp16*>(wp + c));
                    float32x4_t w0 = vcvt_f32_f16(vget_low_f16(wh)), w1 = vcvt_f32_f16(vget_high_f16(wh));
                    for (int t = 0; t < B; ++t) {
                        const float* xp = xs[t]->x + off + c;
                        acc[t] = vfmaq_f32(acc[t], w0, vld1q_f32(xp));
                        acc[t] = vfmaq_f32(acc[t], w1, vld1q_f32(xp + 4));
                    }
                }
                for (int t = 0; t < B; ++t) out4[r][t] += vaddvq_f32(acc[t]);
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
                __m256 acc[B];
                for (int t = 0; t < B; ++t) acc[t] = _mm256_setzero_ps();
                for (int c = 0; c < 32; c += 8) {
                    __m256 wv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + c)));
                    for (int t = 0; t < B; ++t) acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xs[t]->x + off + c), acc[t]);
                }
                for (int t = 0; t < B; ++t) out4[r][t] += hsum256_f32(acc[t]);
#else
                for (int c = 0; c < 32; ++c) {
                    float w = fp16_to_f32_fast(wp[c]);
                    for (int t = 0; t < B; ++t) out4[r][t] += w * xs[t]->x[off + c];
                }
#endif
            } else if (M.ggml_type == GGML_BF16) {
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(bp);
                const int off = b << 5;
#if defined(OROCHI_ARCH_ARM64)
                float32x4_t acc[B];
                for (int t = 0; t < B; ++t) acc[t] = vdupq_n_f32(0.0f);
                for (int c = 0; c < 32; c += 8) {
                    uint16x8_t u16 = vld1q_u16(wp + c);
                    float32x4_t w0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(u16)), 16));
                    float32x4_t w1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(u16)), 16));
                    for (int t = 0; t < B; ++t) {
                        const float* xp = xs[t]->x + off + c;
                        acc[t] = vfmaq_f32(acc[t], w0, vld1q_f32(xp));
                        acc[t] = vfmaq_f32(acc[t], w1, vld1q_f32(xp + 4));
                    }
                }
                for (int t = 0; t < B; ++t) out4[r][t] += vaddvq_f32(acc[t]);
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
                __m256 acc[B];
                for (int t = 0; t < B; ++t) acc[t] = _mm256_setzero_ps();
                for (int c = 0; c < 32; c += 8) {
                    __m256 wv = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + c))), 16));
                    for (int t = 0; t < B; ++t) acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xs[t]->x + off + c), acc[t]);
                }
                for (int t = 0; t < B; ++t) out4[r][t] += hsum256_f32(acc[t]);
#else
                for (int c = 0; c < 32; ++c) {
                    float w = bf16_to_f32_fast(wp[c]);
                    for (int t = 0; t < B; ++t) out4[r][t] += w * xs[t]->x[off + c];
                }
#endif
            }
        }
    }
}

// ============================================================================
// High-Level Matrix View + Parallel GEMV & Batched K=1..8 GEMM
// ============================================================================
struct MatrixView {
    const uint8_t* raw = nullptr;
    const RepackedMatrix* repacked = nullptr;
    uint32_t ggml_type = 0;
    int N = 0;
    int K = 0;
    size_t row_stride = 0;

    bool valid() const { return (raw != nullptr || (repacked && repacked->valid())) && N > 0 && K > 0; }
};

#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
// Hoisted-Row-Loop AVX-512 VNNI GEMM Slice: eliminates millions of per-row noinline calls
// and keeps all ZMM constants hoisted across the entire thread row slice [r0, r1)!
template<int B>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void gemm_rows_avx512_vnni(const uint8_t* __restrict__ base, size_t rb, uint32_t ggml_type, int K,
                                  int r0, int r1, const ActQ8* const* __restrict__ xs,
                                  float* const* __restrict__ ys, int y_off, bool add_to_out, float scale) {
    const __m512i z512 = _mm512_setzero_si512();
    auto write_row = [&](int r, const float vals[B]) {
        if (add_to_out) {
            if (scale == 1.0f) { for (int t = 0; t < B; ++t) ys[y_off + t][r] += vals[t]; }
            else               { for (int t = 0; t < B; ++t) ys[y_off + t][r] = std::fmaf(vals[t], scale, ys[y_off + t][r]); }
        } else {
            if (scale == 1.0f) { for (int t = 0; t < B; ++t) ys[y_off + t][r]  = vals[t]; }
            else               { for (int t = 0; t < B; ++t) ys[y_off + t][r]  = vals[t] * scale; }
        }
    };

    if (ggml_type == GGML_Q8_0) {
        const int nb = K >> 5;
        const __m512i x80 = _mm512_set1_epi8((char)0x80);
        const __m256i x80_256 = _mm256_set1_epi8((char)0x80);
        const __m256i z256 = _mm256_setzero_si256();
        int r = r0;
        if constexpr (B == 1) {
            const ActQ8& x0 = *xs[0];
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01 = _mm256_setzero_ps(), acc23 = _mm256_setzero_ps();
                int b = 0;
                for (; b + 3 < nb; b += 4) {
                    const size_t boff = (size_t)b * 34ULL;
                    if (b + 8 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 272), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 272), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 272), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 272), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 336), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 336), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 336), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 336), _MM_HINT_T0);
                    }
                    const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 0) << 5)));
                    const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 1) << 5)));
                    const __m256i xv2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 2) << 5)));
                    const __m256i xv3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 3) << 5)));
                    const __m256  fxd  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(x0.d + b));
                    const __m256i s128 = _mm256_slli_epi32(_mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0.sum32 + b))), 7);
                    // Pair (row 0, row 1) — native 256-bit VNNI, ZERO vinserti64x4 / vextracti64x4!
                    {
                        const uint8_t* bp0 = rows[0] + boff;
                        const uint8_t* bp1 = rows[1] + boff;
                        const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vnni_load_q8_0_d4(bp0)),
                                                                 vnni_load_q8_0_d4(bp1), 1);
                        __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 +   2)), x80_256), xv0),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 +  36)), x80_256), xv1),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 +  70)), x80_256), xv2),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 + 104)), x80_256), xv3),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 +   2)), x80_256), xv0),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 +  36)), x80_256), xv1),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 +  70)), x80_256), xv2),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + 104)), x80_256), xv3));
                        acc01 = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s128)), acc01);
                    }
                    // Pair (row 2, row 3)
                    {
                        const uint8_t* bp2 = rows[2] + boff;
                        const uint8_t* bp3 = rows[3] + boff;
                        const __m256 wd23 = _mm256_insertf128_ps(_mm256_castps128_ps256(vnni_load_q8_0_d4(bp2)),
                                                                 vnni_load_q8_0_d4(bp3), 1);
                        __m256i d23 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 +   2)), x80_256), xv0),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 +  36)), x80_256), xv1),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 +  70)), x80_256), xv2),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 + 104)), x80_256), xv3),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp3 +   2)), x80_256), xv0),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp3 +  36)), x80_256), xv1),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp3 +  70)), x80_256), xv2),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp3 + 104)), x80_256), xv3));
                        acc23 = _mm256_fmadd_ps(_mm256_mul_ps(wd23, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d23, s128)), acc23);
                    }
                }
                __m128 acc4[4] = {
                    _mm256_castps256_ps128(acc01), _mm256_extractf128_ps(acc01, 1),
                    _mm256_castps256_ps128(acc23), _mm256_extractf128_ps(acc23, 1)
                };
                if (b + 1 < nb) {
                    // 2-block AVX-512 VNNI tail (eliminates scalar fallback for nb % 4 == 2, e.g. Gemma-4 nb=66!)
                    const size_t boff = (size_t)b * 34ULL;
                    const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 0) << 5)));
                    const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 1) << 5)));
                    const __m128  fxd  = _mm_set_ps(0.0f, 0.0f, x0.d[b + 1], x0.d[b]);
                    const __m128i s128 = _mm_set_epi32(0, 0, x0.sum32[b + 1] * 128, x0.sum32[b] * 128);
                    for (int rr = 0; rr < 4; ++rr) {
                        const uint8_t* bp = rows[rr] + boff;
                        __m128 wd = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp + 34)), _cvtsh_ss(rd_u16(bp)));
                        __m128i dots = vnni_hsum4x256_to_4i32(
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp +  2)), x80_256), xv0),
                            _mm256_dpbusd_epi32(z256, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 36)), x80_256), xv1),
                            z256, z256);
                        acc4[rr] = _mm_fmadd_ps(_mm_mul_ps(wd, fxd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s128)), acc4[rr]);
                    }
                    b += 2;
                }
                float vals4[4];
                for (int rr = 0; rr < 4; ++rr) vals4[rr] = vnni_hsum128_f32(acc4[rr]);
                for (; b < nb; ++b) {
                    const size_t boff = (size_t)b * 34ULL;
                    const int8_t* xp = x0.qs + (b << 5);
                    for (int rr = 0; rr < 4; ++rr) {
                        const uint8_t* bp = rows[rr] + boff;
                        const float d0 = _cvtsh_ss(rd_u16(bp));
                        const int8_t* wq = reinterpret_cast<const int8_t*>(bp + 2);
                        int32_t s = 0;
                        for (int j = 0; j < 32; ++j) s += (int)wq[j] * (int)xp[j];
                        vals4[rr] += d0 * x0.d[b] * (float)s;
                    }
                }
                for (int rr = 0; rr < 4; ++rr) write_row(r + rr, &vals4[rr]);
            }
        } else if constexpr (B == 2 || B == 3) {
            // Native-256-bit 4-row Q8_0 VNNI for B=2..3: full 4-stream DRAM MLP matching B=1, ZERO spills, 0-ULP!
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01[B], acc23[B];
                for (int t = 0; t < B; ++t) { acc01[t] = _mm256_setzero_ps(); acc23[t] = _mm256_setzero_ps(); }
                int b = 0;
                for (; b + 3 < nb; b += 4) {
                    const size_t boff = (size_t)b * 34ULL;
                    if (b + 8 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 272), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 272), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 272), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 272), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 336), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 336), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 336), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 336), _MM_HINT_T0);
                    }
                    {
                        const uint8_t* bp0 = rows[0] + boff;
                        const uint8_t* bp1 = rows[1] + boff;
                        const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vnni_load_q8_0_d4(bp0)),
                                                                 vnni_load_q8_0_d4(bp1), 1);
                        const __m256i w00 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 +   2)), x80_256);
                        const __m256i w01 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 +  36)), x80_256);
                        const __m256i w02 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 +  70)), x80_256);
                        const __m256i w03 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 + 104)), x80_256);
                        const __m256i w10 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 +   2)), x80_256);
                        const __m256i w11 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 +  36)), x80_256);
                        const __m256i w12 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 +  70)), x80_256);
                        const __m256i w13 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + 104)), x80_256);
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                            const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                            const __m256i xv2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 2) << 5)));
                            const __m256i xv3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 3) << 5)));
                            const __m256  fxd  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b));
                            const __m256i s128 = _mm256_slli_epi32(_mm256_broadcastsi128_si256(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b))), 7);
                            __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1),
                                _mm256_dpbusd_epi32(z256, w02, xv2), _mm256_dpbusd_epi32(z256, w03, xv3),
                                _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1),
                                _mm256_dpbusd_epi32(z256, w12, xv2), _mm256_dpbusd_epi32(z256, w13, xv3));
                            acc01[t] = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s128)), acc01[t]);
                        }
                    }
                    {
                        const uint8_t* bp2 = rows[2] + boff;
                        const uint8_t* bp3 = rows[3] + boff;
                        const __m256 wd23 = _mm256_insertf128_ps(_mm256_castps128_ps256(vnni_load_q8_0_d4(bp2)),
                                                                 vnni_load_q8_0_d4(bp3), 1);
                        const __m256i w20 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 +   2)), x80_256);
                        const __m256i w21 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 +  36)), x80_256);
                        const __m256i w22 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 +  70)), x80_256);
                        const __m256i w23 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp2 + 104)), x80_256);
                        const __m256i w30 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp3 +   2)), x80_256);
                        const __m256i w31 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp3 +  36)), x80_256);
                        const __m256i w32 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp3 +  70)), x80_256);
                        const __m256i w33 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp3 + 104)), x80_256);
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                            const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                            const __m256i xv2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 2) << 5)));
                            const __m256i xv3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 3) << 5)));
                            const __m256  fxd  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b));
                            const __m256i s128 = _mm256_slli_epi32(_mm256_broadcastsi128_si256(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b))), 7);
                            __m256i d23 = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, w20, xv0), _mm256_dpbusd_epi32(z256, w21, xv1),
                                _mm256_dpbusd_epi32(z256, w22, xv2), _mm256_dpbusd_epi32(z256, w23, xv3),
                                _mm256_dpbusd_epi32(z256, w30, xv0), _mm256_dpbusd_epi32(z256, w31, xv1),
                                _mm256_dpbusd_epi32(z256, w32, xv2), _mm256_dpbusd_epi32(z256, w33, xv3));
                            acc23[t] = _mm256_fmadd_ps(_mm256_mul_ps(wd23, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d23, s128)), acc23[t]);
                        }
                    }
                }
                if (b + 1 < nb) {
                    const size_t boff = (size_t)b * 34ULL;
                    for (int pair = 0; pair < 2; ++pair) {
                        const uint8_t* bp0 = rows[pair * 2 + 0] + boff;
                        const uint8_t* bp1 = rows[pair * 2 + 1] + boff;
                        __m128 wd0 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp0 + 34)), _cvtsh_ss(rd_u16(bp0)));
                        __m128 wd1 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp1 + 34)), _cvtsh_ss(rd_u16(bp1)));
                        const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                        const __m256i w00 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 +  2)), x80_256);
                        const __m256i w01 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 + 36)), x80_256);
                        const __m256i w10 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 +  2)), x80_256);
                        const __m256i w11 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + 36)), x80_256);
                        __m256* ap = (pair == 0) ? acc01 : acc23;
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                            const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                            const __m128  fxd1 = _mm_set_ps(0.0f, 0.0f, xt->d[b + 1], xt->d[b]);
                            const __m128i s1   = _mm_set_epi32(0, 0, xt->sum32[b + 1] * 128, xt->sum32[b] * 128);
                            const __m256  fxd  = _mm256_insertf128_ps(_mm256_castps128_ps256(fxd1), fxd1, 1);
                            const __m256i s128 = _mm256_inserti128_si256(_mm256_castsi128_si256(s1), s1, 1);
                            __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1), z256, z256,
                                _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1), z256, z256);
                            ap[t] = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s128)), ap[t]);
                        }
                    }
                    b += 2;
                }
                float vals4[4][B];
                for (int t = 0; t < B; ++t) {
                    vals4[0][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc01[t]));
                    vals4[1][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc01[t], 1));
                    vals4[2][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc23[t]));
                    vals4[3][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc23[t], 1));
                }
                for (; b < nb; ++b) {
                    const size_t boff = (size_t)b * 34ULL;
                    for (int rr = 0; rr < 4; ++rr) {
                        const uint8_t* bp = rows[rr] + boff;
                        const float d0 = _cvtsh_ss(rd_u16(bp));
                        const int8_t* wq = reinterpret_cast<const int8_t*>(bp + 2);
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const int8_t* xq = xt->qs + (b << 5);
                            int32_t s = 0;
                            for (int j = 0; j < 32; ++j) s += (int)wq[j] * (int)xq[j];
                            vals4[rr][t] += d0 * xt->d[b] * (float)s;
                        }
                    }
                }
                for (int rr = 0; rr < 4; ++rr) write_row(r + rr, vals4[rr]);
            }
        }
        if constexpr (B >= 2 && B <= 8) {
            // Native-256-bit 2-row Q8_0 VNNI for B=4..8 (and 2-row tail for B=2..3): ZERO vinserti64x4 / vextracti64x4!
            for (; r + 2 <= r1; r += 2) {
                const uint8_t* rows[2] = { base + (size_t)r * rb, base + (size_t)(r + 1) * rb };
                if (r + 2 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[1] + rb), _MM_HINT_T0);
                    if (r + 3 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[1] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01[B];
                for (int t = 0; t < B; ++t) acc01[t] = _mm256_setzero_ps();
                int b = 0;
                for (; b + 3 < nb; b += 4) {
                    const size_t boff = (size_t)b * 34ULL;
                    const uint8_t* bp0 = rows[0] + boff;
                    const uint8_t* bp1 = rows[1] + boff;
                    if (b + 8 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(bp0 + 272), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp1 + 272), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp0 + 336), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp1 + 336), _MM_HINT_T0);
                    }
                    const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vnni_load_q8_0_d4(bp0)),
                                                             vnni_load_q8_0_d4(bp1), 1);
                    const __m256i w00 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 +   2)), x80_256);
                    const __m256i w01 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 +  36)), x80_256);
                    const __m256i w02 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 +  70)), x80_256);
                    const __m256i w03 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 + 104)), x80_256);
                    const __m256i w10 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 +   2)), x80_256);
                    const __m256i w11 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 +  36)), x80_256);
                    const __m256i w12 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 +  70)), x80_256);
                    const __m256i w13 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + 104)), x80_256);
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                        const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                        const __m256i xv2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 2) << 5)));
                        const __m256i xv3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 3) << 5)));
                        const __m256  fxd  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b));
                        const __m256i s128 = _mm256_slli_epi32(_mm256_broadcastsi128_si256(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b))), 7);
                        __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1),
                            _mm256_dpbusd_epi32(z256, w02, xv2), _mm256_dpbusd_epi32(z256, w03, xv3),
                            _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1),
                            _mm256_dpbusd_epi32(z256, w12, xv2), _mm256_dpbusd_epi32(z256, w13, xv3));
                        acc01[t] = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s128)), acc01[t]);
                    }
                }
                if (b + 1 < nb) {
                    const size_t boff = (size_t)b * 34ULL;
                    const uint8_t* bp0 = rows[0] + boff;
                    const uint8_t* bp1 = rows[1] + boff;
                    __m128 wd0 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp0 + 34)), _cvtsh_ss(rd_u16(bp0)));
                    __m128 wd1 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp1 + 34)), _cvtsh_ss(rd_u16(bp1)));
                    const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                    const __m256i w00 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 +  2)), x80_256);
                    const __m256i w01 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 + 36)), x80_256);
                    const __m256i w10 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 +  2)), x80_256);
                    const __m256i w11 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + 36)), x80_256);
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                        const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                        const __m128  fxd1 = _mm_set_ps(0.0f, 0.0f, xt->d[b + 1], xt->d[b]);
                        const __m128i s1   = _mm_set_epi32(0, 0, xt->sum32[b + 1] * 128, xt->sum32[b] * 128);
                        const __m256  fxd  = _mm256_insertf128_ps(_mm256_castps128_ps256(fxd1), fxd1, 1);
                        const __m256i s128 = _mm256_inserti128_si256(_mm256_castsi128_si256(s1), s1, 1);
                        __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1), z256, z256,
                            _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1), z256, z256);
                        acc01[t] = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s128)), acc01[t]);
                    }
                    b += 2;
                }
                float vals2[2][B];
                for (int t = 0; t < B; ++t) {
                    vals2[0][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc01[t]));
                    vals2[1][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc01[t], 1));
                }
                for (; b < nb; ++b) {
                    const size_t boff = (size_t)b * 34ULL;
                    for (int rr = 0; rr < 2; ++rr) {
                        const uint8_t* bp = rows[rr] + boff;
                        const float d0 = _cvtsh_ss(rd_u16(bp));
                        const int8_t* wq = reinterpret_cast<const int8_t*>(bp + 2);
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const int8_t* xq = xt->qs + (b << 5);
                            int32_t s = 0;
                            for (int j = 0; j < 32; ++j) s += (int)wq[j] * (int)xq[j];
                            vals2[rr][t] += d0 * xt->d[b] * (float)s;
                        }
                    }
                }
                write_row(r + 0, vals2[0]);
                write_row(r + 1, vals2[1]);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t* row = base + (size_t)r * rb;
            if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(row + rb), _MM_HINT_T0);
            __m128 acc[B];
            for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();
            int b = 0;
            for (; b + 3 < nb; b += 4) {
                const uint8_t* bp = row + (size_t)b * 34ULL;
                if (b + 4 < nb) _mm_prefetch(reinterpret_cast<const char*>(bp + 136), _MM_HINT_T0);
                __m128 wd = vnni_load_q8_0_d4(bp);
                __m512i w01 = _mm512_xor_si512(
                    _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp +  2))),
                                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 36)), 1), x80);
                __m512i w23 = _mm512_xor_si512(
                    _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 70))),
                                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 104)), 1), x80);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5))));
                    __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b + 2) << 5))));
                    __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
                    __m128i s128 = _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b)), 7);
                    acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, _mm_loadu_ps(xt->d + b)), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s128)), acc[t]);
                }
            }
            if (b + 1 < nb) {
                const uint8_t* bp = row + (size_t)b * 34ULL;
                __m128 wd = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp + 34)), _cvtsh_ss(rd_u16(bp)));
                __m512i w01 = _mm512_xor_si512(
                    _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp +  2))),
                                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 36)), 1), x80);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    __m128i dots = vnni_hsum2x512_to_4i32(
                        _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5)))), z512);
                    __m128i s128 = _mm_set_epi32(0, 0, xt->sum32[b + 1] * 128, xt->sum32[b] * 128);
                    __m128  fxd  = _mm_set_ps(0.0f, 0.0f, xt->d[b + 1], xt->d[b]);
                    acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, fxd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s128)), acc[t]);
                }
                b += 2;
            }
            float vals[B];
            for (int t = 0; t < B; ++t) vals[t] = vnni_hsum128_f32(acc[t]);
            for (; b < nb; ++b) {
                const uint8_t* bp = row + (size_t)b * 34ULL;
                const float d0 = _cvtsh_ss(rd_u16(bp));
                const int8_t* wq = reinterpret_cast<const int8_t*>(bp + 2);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    const int8_t* xq = xt->qs + (b << 5);
                    int32_t s = 0;
                    for (int j = 0; j < 32; ++j) s += (int)wq[j] * (int)xq[j];
                    vals[t] += d0 * xt->d[b] * (float)s;
                }
            }
            write_row(r, vals);
        }
        return;
    }

    if (ggml_type == GGML_Q4_0) {
        const int nb = K >> 5;
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m256i z256   = _mm256_setzero_si256();
        int r = r0;
        if constexpr (B == 1) {
            const ActQ8& x0 = *xs[0];
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01 = _mm256_setzero_ps(), acc23 = _mm256_setzero_ps();
                int b = 0;
                for (; b + 3 < nb; b += 4) {
                    const size_t boff = (size_t)b * 18ULL;
                    if (b + 8 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 144), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 144), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 144), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 144), _MM_HINT_T0);
                    }
                    const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 0) << 5)));
                    const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 1) << 5)));
                    const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 2) << 5)));
                    const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 3) << 5)));
                    const __m256  fxd = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(x0.d + b));
                    const __m256i s8  = _mm256_slli_epi32(_mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0.sum32 + b))), 3);
                    {
                        const uint8_t* bp0 = rows[0] + boff;
                        const uint8_t* bp1 = rows[1] + boff;
                        __m128 wd0 = _mm_set_ps(_cvtsh_ss(rd_u16(bp0 + 54)), _cvtsh_ss(rd_u16(bp0 + 36)),
                                                _cvtsh_ss(rd_u16(bp0 + 18)), _cvtsh_ss(rd_u16(bp0 +  0)));
                        __m128 wd1 = _mm_set_ps(_cvtsh_ss(rd_u16(bp1 + 54)), _cvtsh_ss(rd_u16(bp1 + 36)),
                                                _cvtsh_ss(rd_u16(bp1 + 18)), _cvtsh_ss(rd_u16(bp1 +  0)));
                        const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                        __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp0 +  2, mask0f), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp0 + 20, mask0f), xv1),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp0 + 38, mask0f), xv2),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp0 + 56, mask0f), xv3),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp1 +  2, mask0f), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp1 + 20, mask0f), xv1),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp1 + 38, mask0f), xv2),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp1 + 56, mask0f), xv3));
                        acc01 = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s8)), acc01);
                    }
                    {
                        const uint8_t* bp2 = rows[2] + boff;
                        const uint8_t* bp3 = rows[3] + boff;
                        __m128 wd2 = _mm_set_ps(_cvtsh_ss(rd_u16(bp2 + 54)), _cvtsh_ss(rd_u16(bp2 + 36)),
                                                _cvtsh_ss(rd_u16(bp2 + 18)), _cvtsh_ss(rd_u16(bp2 +  0)));
                        __m128 wd3 = _mm_set_ps(_cvtsh_ss(rd_u16(bp3 + 54)), _cvtsh_ss(rd_u16(bp3 + 36)),
                                                _cvtsh_ss(rd_u16(bp3 + 18)), _cvtsh_ss(rd_u16(bp3 +  0)));
                        const __m256 wd23 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd2), wd3, 1);
                        __m256i d23 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp2 +  2, mask0f), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp2 + 20, mask0f), xv1),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp2 + 38, mask0f), xv2),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp2 + 56, mask0f), xv3),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp3 +  2, mask0f), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp3 + 20, mask0f), xv1),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp3 + 38, mask0f), xv2),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp3 + 56, mask0f), xv3));
                        acc23 = _mm256_fmadd_ps(_mm256_mul_ps(wd23, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d23, s8)), acc23);
                    }
                }
                __m128 acc4[4] = {
                    _mm256_castps256_ps128(acc01), _mm256_extractf128_ps(acc01, 1),
                    _mm256_castps256_ps128(acc23), _mm256_extractf128_ps(acc23, 1)
                };
                if (b + 1 < nb) {
                    const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 0) << 5)));
                    const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 1) << 5)));
                    const __m128  fxd = _mm_set_ps(0.0f, 0.0f, x0.d[b + 1], x0.d[b]);
                    const __m128i s8  = _mm_set_epi32(0, 0, x0.sum32[b + 1] * 8, x0.sum32[b] * 8);
                    for (int rr = 0; rr < 4; ++rr) {
                        const uint8_t* bp = rows[rr] + (size_t)b * 18ULL;
                        __m128 wd = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp + 18)), _cvtsh_ss(rd_u16(bp)));
                        __m128i dots = vnni_hsum4x256_to_4i32(
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp +  2, mask0f), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q4_0(bp + 20, mask0f), xv1),
                            z256, z256);
                        acc4[rr] = _mm_fmadd_ps(_mm_mul_ps(wd, fxd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s8)), acc4[rr]);
                    }
                    b += 2;
                }
                float vals4[4];
                for (int rr = 0; rr < 4; ++rr) vals4[rr] = vnni_hsum128_f32(acc4[rr]);
                for (; b < nb; ++b) {
                    const int8_t* xq = x0.qs + (b << 5);
                    for (int rr = 0; rr < 4; ++rr) {
                        const uint8_t* bp = rows[rr] + (size_t)b * 18ULL;
                        const float d0 = _cvtsh_ss(rd_u16(bp));
                        const uint8_t* qs = bp + 2;
                        int32_t s = 0;
                        for (int j = 0; j < 16; ++j)
                            s += (int)(qs[j] & 0x0F) * (int)xq[j] + (int)(qs[j] >> 4) * (int)xq[j + 16];
                        vals4[rr] += d0 * x0.d[b] * (float)(s - 8 * x0.sum32[b]);
                    }
                }
                for (int rr = 0; rr < 4; ++rr) write_row(r + rr, &vals4[rr]);
            }
        } else if constexpr (B == 2 || B == 3) {
            // Native-256-bit 4-row Q4_0 VNNI for B=2..3: full 4-stream DRAM MLP matching B=1, ZERO spills, 0-ULP!
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01[B], acc23[B];
                for (int t = 0; t < B; ++t) { acc01[t] = _mm256_setzero_ps(); acc23[t] = _mm256_setzero_ps(); }
                int b = 0;
                for (; b + 3 < nb; b += 4) {
                    const size_t boff = (size_t)b * 18ULL;
                    if (b + 8 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 144), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 144), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 144), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 144), _MM_HINT_T0);
                    }
                    for (int pair = 0; pair < 2; ++pair) {
                        const uint8_t* bp0 = rows[pair * 2 + 0] + boff;
                        const uint8_t* bp1 = rows[pair * 2 + 1] + boff;
                        __m128 wd0 = _mm_set_ps(_cvtsh_ss(rd_u16(bp0 + 54)), _cvtsh_ss(rd_u16(bp0 + 36)),
                                                _cvtsh_ss(rd_u16(bp0 + 18)), _cvtsh_ss(rd_u16(bp0 +  0)));
                        __m128 wd1 = _mm_set_ps(_cvtsh_ss(rd_u16(bp1 + 54)), _cvtsh_ss(rd_u16(bp1 + 36)),
                                                _cvtsh_ss(rd_u16(bp1 + 18)), _cvtsh_ss(rd_u16(bp1 +  0)));
                        const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                        const __m256i w00 = vnni_unpack32_q4_0(bp0 +  2, mask0f);
                        const __m256i w01 = vnni_unpack32_q4_0(bp0 + 20, mask0f);
                        const __m256i w02 = vnni_unpack32_q4_0(bp0 + 38, mask0f);
                        const __m256i w03 = vnni_unpack32_q4_0(bp0 + 56, mask0f);
                        const __m256i w10 = vnni_unpack32_q4_0(bp1 +  2, mask0f);
                        const __m256i w11 = vnni_unpack32_q4_0(bp1 + 20, mask0f);
                        const __m256i w12 = vnni_unpack32_q4_0(bp1 + 38, mask0f);
                        const __m256i w13 = vnni_unpack32_q4_0(bp1 + 56, mask0f);
                        __m256* ap = (pair == 0) ? acc01 : acc23;
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                            const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                            const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 2) << 5)));
                            const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 3) << 5)));
                            const __m256  fxd = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b));
                            const __m256i s8  = _mm256_slli_epi32(_mm256_broadcastsi128_si256(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b))), 3);
                            __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1),
                                _mm256_dpbusd_epi32(z256, w02, xv2), _mm256_dpbusd_epi32(z256, w03, xv3),
                                _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1),
                                _mm256_dpbusd_epi32(z256, w12, xv2), _mm256_dpbusd_epi32(z256, w13, xv3));
                            ap[t] = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s8)), ap[t]);
                        }
                    }
                }
                if (b + 1 < nb) {
                    const size_t boff = (size_t)b * 18ULL;
                    for (int pair = 0; pair < 2; ++pair) {
                        const uint8_t* bp0 = rows[pair * 2 + 0] + boff;
                        const uint8_t* bp1 = rows[pair * 2 + 1] + boff;
                        __m128 wd0 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp0 + 18)), _cvtsh_ss(rd_u16(bp0)));
                        __m128 wd1 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp1 + 18)), _cvtsh_ss(rd_u16(bp1)));
                        const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                        const __m256i w00 = vnni_unpack32_q4_0(bp0 +  2, mask0f);
                        const __m256i w01 = vnni_unpack32_q4_0(bp0 + 20, mask0f);
                        const __m256i w10 = vnni_unpack32_q4_0(bp1 +  2, mask0f);
                        const __m256i w11 = vnni_unpack32_q4_0(bp1 + 20, mask0f);
                        __m256* ap = (pair == 0) ? acc01 : acc23;
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                            const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                            const __m128  fxd1 = _mm_set_ps(0.0f, 0.0f, xt->d[b + 1], xt->d[b]);
                            const __m128i s1   = _mm_set_epi32(0, 0, xt->sum32[b + 1] * 8, xt->sum32[b] * 8);
                            const __m256  fxd  = _mm256_insertf128_ps(_mm256_castps128_ps256(fxd1), fxd1, 1);
                            const __m256i s8   = _mm256_inserti128_si256(_mm256_castsi128_si256(s1), s1, 1);
                            __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1), z256, z256,
                                _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1), z256, z256);
                            ap[t] = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s8)), ap[t]);
                        }
                    }
                    b += 2;
                }
                float vals4[4][B];
                for (int t = 0; t < B; ++t) {
                    vals4[0][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc01[t]));
                    vals4[1][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc01[t], 1));
                    vals4[2][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc23[t]));
                    vals4[3][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc23[t], 1));
                }
                for (; b < nb; ++b) {
                    for (int rr = 0; rr < 4; ++rr) {
                        const uint8_t* bp = rows[rr] + (size_t)b * 18ULL;
                        const float d0 = _cvtsh_ss(rd_u16(bp));
                        const uint8_t* qs = bp + 2;
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const int8_t* xq = xt->qs + (b << 5);
                            int32_t s = 0;
                            for (int j = 0; j < 16; ++j)
                                s += (int)(qs[j] & 0x0F) * (int)xq[j] + (int)(qs[j] >> 4) * (int)xq[j + 16];
                            vals4[rr][t] += d0 * xt->d[b] * (float)(s - 8 * xt->sum32[b]);
                        }
                    }
                }
                for (int rr = 0; rr < 4; ++rr) write_row(r + rr, vals4[rr]);
            }
        }
        if constexpr (B >= 2 && B <= 8) {
            // Native-256-bit 2-row Q4_0 VNNI for B=4..8 (and 2-row tail for B=2..3): ZERO vinserti64x4 / vextracti64x4!
            for (; r + 2 <= r1; r += 2) {
                const uint8_t* rows[2] = { base + (size_t)r * rb, base + (size_t)(r + 1) * rb };
                if (r + 2 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[1] + rb), _MM_HINT_T0);
                    if (r + 3 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[1] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01[B];
                for (int t = 0; t < B; ++t) acc01[t] = _mm256_setzero_ps();
                int b = 0;
                for (; b + 3 < nb; b += 4) {
                    const size_t boff = (size_t)b * 18ULL;
                    const uint8_t* bp0 = rows[0] + boff;
                    const uint8_t* bp1 = rows[1] + boff;
                    if (b + 8 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(bp0 + 144), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp1 + 144), _MM_HINT_T0);
                    }
                    __m128 wd0 = _mm_set_ps(_cvtsh_ss(rd_u16(bp0 + 54)), _cvtsh_ss(rd_u16(bp0 + 36)),
                                            _cvtsh_ss(rd_u16(bp0 + 18)), _cvtsh_ss(rd_u16(bp0 +  0)));
                    __m128 wd1 = _mm_set_ps(_cvtsh_ss(rd_u16(bp1 + 54)), _cvtsh_ss(rd_u16(bp1 + 36)),
                                            _cvtsh_ss(rd_u16(bp1 + 18)), _cvtsh_ss(rd_u16(bp1 +  0)));
                    const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                    const __m256i w00 = vnni_unpack32_q4_0(bp0 +  2, mask0f);
                    const __m256i w01 = vnni_unpack32_q4_0(bp0 + 20, mask0f);
                    const __m256i w02 = vnni_unpack32_q4_0(bp0 + 38, mask0f);
                    const __m256i w03 = vnni_unpack32_q4_0(bp0 + 56, mask0f);
                    const __m256i w10 = vnni_unpack32_q4_0(bp1 +  2, mask0f);
                    const __m256i w11 = vnni_unpack32_q4_0(bp1 + 20, mask0f);
                    const __m256i w12 = vnni_unpack32_q4_0(bp1 + 38, mask0f);
                    const __m256i w13 = vnni_unpack32_q4_0(bp1 + 56, mask0f);
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                        const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                        const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 2) << 5)));
                        const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 3) << 5)));
                        const __m256  fxd = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b));
                        const __m256i s8  = _mm256_slli_epi32(_mm256_broadcastsi128_si256(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b))), 3);
                        __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1),
                            _mm256_dpbusd_epi32(z256, w02, xv2), _mm256_dpbusd_epi32(z256, w03, xv3),
                            _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1),
                            _mm256_dpbusd_epi32(z256, w12, xv2), _mm256_dpbusd_epi32(z256, w13, xv3));
                        acc01[t] = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s8)), acc01[t]);
                    }
                }
                if (b + 1 < nb) {
                    const size_t boff = (size_t)b * 18ULL;
                    const uint8_t* bp0 = rows[0] + boff;
                    const uint8_t* bp1 = rows[1] + boff;
                    __m128 wd0 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp0 + 18)), _cvtsh_ss(rd_u16(bp0)));
                    __m128 wd1 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp1 + 18)), _cvtsh_ss(rd_u16(bp1)));
                    const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                    const __m256i w00 = vnni_unpack32_q4_0(bp0 +  2, mask0f);
                    const __m256i w01 = vnni_unpack32_q4_0(bp0 + 20, mask0f);
                    const __m256i w10 = vnni_unpack32_q4_0(bp1 +  2, mask0f);
                    const __m256i w11 = vnni_unpack32_q4_0(bp1 + 20, mask0f);
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                        const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                        const __m128  fxd1 = _mm_set_ps(0.0f, 0.0f, xt->d[b + 1], xt->d[b]);
                        const __m128i s1   = _mm_set_epi32(0, 0, xt->sum32[b + 1] * 8, xt->sum32[b] * 8);
                        const __m256  fxd  = _mm256_insertf128_ps(_mm256_castps128_ps256(fxd1), fxd1, 1);
                        const __m256i s8   = _mm256_inserti128_si256(_mm256_castsi128_si256(s1), s1, 1);
                        __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1), z256, z256,
                            _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1), z256, z256);
                        acc01[t] = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s8)), acc01[t]);
                    }
                    b += 2;
                }
                float vals2[2][B];
                for (int t = 0; t < B; ++t) {
                    vals2[0][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc01[t]));
                    vals2[1][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc01[t], 1));
                }
                for (; b < nb; ++b) {
                    for (int rr = 0; rr < 2; ++rr) {
                        const uint8_t* bp = rows[rr] + (size_t)b * 18ULL;
                        const float d0 = _cvtsh_ss(rd_u16(bp));
                        const uint8_t* qs = bp + 2;
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const int8_t* xq = xt->qs + (b << 5);
                            int32_t s = 0;
                            for (int j = 0; j < 16; ++j)
                                s += (int)(qs[j] & 0x0F) * (int)xq[j] + (int)(qs[j] >> 4) * (int)xq[j + 16];
                            vals2[rr][t] += d0 * xt->d[b] * (float)(s - 8 * xt->sum32[b]);
                        }
                    }
                }
                write_row(r, vals2[0]);
                write_row(r + 1, vals2[1]);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t* row = base + (size_t)r * rb;
            if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(row + rb), _MM_HINT_T0);
            __m128 acc[B];
            for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();
            int b = 0;
            for (; b + 3 < nb; b += 4) {
                const uint8_t* bp = row + (size_t)b * 18ULL;
                if (b + 4 < nb) _mm_prefetch(reinterpret_cast<const char*>(bp + 72), _MM_HINT_T0);
                __m128 wd = _mm_set_ps(_cvtsh_ss(rd_u16(bp + 54)), _cvtsh_ss(rd_u16(bp + 36)),
                                       _cvtsh_ss(rd_u16(bp + 18)), _cvtsh_ss(rd_u16(bp +  0)));
                __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(vnni_unpack32_q4_0(bp +  2, mask0f)), vnni_unpack32_q4_0(bp + 20, mask0f), 1);
                __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(vnni_unpack32_q4_0(bp + 38, mask0f)), vnni_unpack32_q4_0(bp + 56, mask0f), 1);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5))));
                    __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b + 2) << 5))));
                    __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
                    __m128i s8 = _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b)), 3);
                    acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, _mm_loadu_ps(xt->d + b)), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s8)), acc[t]);
                }
            }
            if (b + 1 < nb) {
                const uint8_t* bp = row + (size_t)b * 18ULL;
                __m128 wd = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp + 18)), _cvtsh_ss(rd_u16(bp)));
                __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(vnni_unpack32_q4_0(bp + 2, mask0f)), vnni_unpack32_q4_0(bp + 20, mask0f), 1);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    __m128i dots = vnni_hsum2x512_to_4i32(
                        _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5)))), z512);
                    __m128i s8 = _mm_set_epi32(0, 0, xt->sum32[b + 1] * 8, xt->sum32[b] * 8);
                    __m128  fxd = _mm_set_ps(0.0f, 0.0f, xt->d[b + 1], xt->d[b]);
                    acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, fxd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s8)), acc[t]);
                }
                b += 2;
            }
            float vals[B];
            for (int t = 0; t < B; ++t) vals[t] = vnni_hsum128_f32(acc[t]);
            for (; b < nb; ++b) {
                const uint8_t* bp = row + (size_t)b * 18ULL;
                const float d0 = _cvtsh_ss(rd_u16(bp));
                const uint8_t* qs = bp + 2;
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    const int8_t* xq = xt->qs + (b << 5);
                    int32_t s = 0;
                    for (int j = 0; j < 16; ++j)
                        s += (int)(qs[j] & 0x0F) * (int)xq[j] + (int)(qs[j] >> 4) * (int)xq[j + 16];
                    vals[t] += d0 * xt->d[b] * (float)(s - 8 * xt->sum32[b]);
                }
            }
            write_row(r, vals);
        }
        return;
    }

    if (ggml_type == GGML_Q4_K) {
        const int nb = K >> 8;
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m256i z256   = _mm256_setzero_si256();
        int r = r0;
        if constexpr (B == 1) {
            const ActQ8& x0 = *xs[0];
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01 = _mm256_setzero_ps(), acc23 = _mm256_setzero_ps();
                for (int b = 0; b < nb; ++b) {
                    const size_t boff = (size_t)b * 144ULL;
                    if (b + 2 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 352), _MM_HINT_T0);
                    }
                    uint8_t sc[4][8], mn[4][8];
                    for (int rr = 0; rr < 4; ++rr) {
                        unpack_scales_mins_k4(rows[rr] + boff + 4, sc[rr], mn[rr]);
                    }
                    const int b32_base = b << 3;
                    for (int half = 0; half < 2; ++half) {
                        const int c0 = half << 1, s0 = b32_base + (half << 2), sb = half << 2;
                        const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((s0 + 0) << 5)));
                        const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((s0 + 1) << 5)));
                        const __m256i xv2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((s0 + 2) << 5)));
                        const __m256i xv3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((s0 + 3) << 5)));
                        const __m256  fxd  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(x0.d + s0));
                        const __m256  fsum = _mm256_cvtepi32_ps(_mm256_broadcastsi128_si256(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0.sum32 + s0))));
                        // Pair (row 0, row 1) — native 256-bit VNNI, ZERO vinserti64x4 / vextracti64x4, ZERO spills!
                        {
                            const uint8_t* bp0 = rows[0] + boff;
                            const uint8_t* bp1 = rows[1] + boff;
                            const uint8_t* q0 = bp0 + 16;
                            const uint8_t* q1 = bp1 + 16;
                            __m256i r0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + (c0 << 5)));
                            __m256i r0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + ((c0 + 1) << 5)));
                            __m256i r1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + (c0 << 5)));
                            __m256i r1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + ((c0 + 1) << 5)));
                            __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(r0a, mask0f), xv0),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(_mm256_srli_epi16(r0a, 4), mask0f), xv1),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(r0b, mask0f), xv2),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(_mm256_srli_epi16(r0b, 4), mask0f), xv3),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(r1a, mask0f), xv0),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(_mm256_srli_epi16(r1a, 4), mask0f), xv1),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(r1b, mask0f), xv2),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(_mm256_srli_epi16(r1b, 4), mask0f), xv3));
                            __m128 vd0 = _mm_mul_ps(_mm_set1_ps(_cvtsh_ss(rd_u16(bp0))),     _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[0] + sb)))));
                            __m128 vm0 = _mm_mul_ps(_mm_set1_ps(_cvtsh_ss(rd_u16(bp0 + 2))), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[0] + sb)))));
                            __m128 vd1 = _mm_mul_ps(_mm_set1_ps(_cvtsh_ss(rd_u16(bp1))),     _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[1] + sb)))));
                            __m128 vm1 = _mm_mul_ps(_mm_set1_ps(_cvtsh_ss(rd_u16(bp1 + 2))), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[1] + sb)))));
                            const __m256 vd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vd0), vd1, 1);
                            const __m256 vm01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vm0), vm1, 1);
                            acc01 = _mm256_fmadd_ps(fxd, _mm256_fnmadd_ps(vm01, fsum, _mm256_mul_ps(vd01, _mm256_cvtepi32_ps(d01))), acc01);
                        }
                        // Pair (row 2, row 3)
                        {
                            const uint8_t* bp2 = rows[2] + boff;
                            const uint8_t* bp3 = rows[3] + boff;
                            const uint8_t* q2 = bp2 + 16;
                            const uint8_t* q3 = bp3 + 16;
                            __m256i r2a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + (c0 << 5)));
                            __m256i r2b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + ((c0 + 1) << 5)));
                            __m256i r3a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + (c0 << 5)));
                            __m256i r3b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + ((c0 + 1) << 5)));
                            __m256i d23 = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(r2a, mask0f), xv0),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(_mm256_srli_epi16(r2a, 4), mask0f), xv1),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(r2b, mask0f), xv2),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(_mm256_srli_epi16(r2b, 4), mask0f), xv3),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(r3a, mask0f), xv0),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(_mm256_srli_epi16(r3a, 4), mask0f), xv1),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(r3b, mask0f), xv2),
                                _mm256_dpbusd_epi32(z256, _mm256_and_si256(_mm256_srli_epi16(r3b, 4), mask0f), xv3));
                            __m128 vd2 = _mm_mul_ps(_mm_set1_ps(_cvtsh_ss(rd_u16(bp2))),     _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[2] + sb)))));
                            __m128 vm2 = _mm_mul_ps(_mm_set1_ps(_cvtsh_ss(rd_u16(bp2 + 2))), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[2] + sb)))));
                            __m128 vd3 = _mm_mul_ps(_mm_set1_ps(_cvtsh_ss(rd_u16(bp3))),     _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[3] + sb)))));
                            __m128 vm3 = _mm_mul_ps(_mm_set1_ps(_cvtsh_ss(rd_u16(bp3 + 2))), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[3] + sb)))));
                            const __m256 vd23 = _mm256_insertf128_ps(_mm256_castps128_ps256(vd2), vd3, 1);
                            const __m256 vm23 = _mm256_insertf128_ps(_mm256_castps128_ps256(vm2), vm3, 1);
                            acc23 = _mm256_fmadd_ps(fxd, _mm256_fnmadd_ps(vm23, fsum, _mm256_mul_ps(vd23, _mm256_cvtepi32_ps(d23))), acc23);
                        }
                    }
                }
                float v0 = vnni_hsum128_f32(_mm256_castps256_ps128(acc01));
                float v1 = vnni_hsum128_f32(_mm256_extractf128_ps(acc01, 1));
                float v2 = vnni_hsum128_f32(_mm256_castps256_ps128(acc23));
                float v3 = vnni_hsum128_f32(_mm256_extractf128_ps(acc23, 1));
                write_row(r + 0, &v0);
                write_row(r + 1, &v1);
                write_row(r + 2, &v2);
                write_row(r + 3, &v3);
            }
        } else if constexpr (B == 2 || B == 3) {
            // Native-256-bit 4-row Q4_K VNNI for B=2..3: full 4-stream DRAM MLP matching B=1, ZERO spills, 0-ULP!
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01[B], acc23[B];
                for (int t = 0; t < B; ++t) { acc01[t] = _mm256_setzero_ps(); acc23[t] = _mm256_setzero_ps(); }
                for (int b = 0; b < nb; ++b) {
                    const size_t boff = (size_t)b * 144ULL;
                    if (b + 2 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 352), _MM_HINT_T0);
                    }
                    uint8_t sc[4][8], mn[4][8];
                    for (int rr = 0; rr < 4; ++rr) {
                        unpack_scales_mins_k4(rows[rr] + boff + 4, sc[rr], mn[rr]);
                    }
                    const int b32_base = b << 3;
                    for (int pair = 0; pair < 2; ++pair) {
                        const int r0i = pair * 2;
                        const uint8_t* bp0 = rows[r0i + 0] + boff;
                        const uint8_t* bp1 = rows[r0i + 1] + boff;
                        const float d0 = _cvtsh_ss(rd_u16(bp0)), dm0 = _cvtsh_ss(rd_u16(bp0 + 2));
                        const float d1 = _cvtsh_ss(rd_u16(bp1)), dm1 = _cvtsh_ss(rd_u16(bp1 + 2));
                        const uint8_t* q0 = bp0 + 16;
                        const uint8_t* q1 = bp1 + 16;
                        __m256* ap = (pair == 0) ? acc01 : acc23;
                        for (int half = 0; half < 2; ++half) {
                            const int c0 = half << 1, s0 = b32_base + (half << 2), sb = half << 2;
                            __m256i r0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + (c0 << 5)));
                            __m256i r0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + ((c0 + 1) << 5)));
                            __m256i r1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + (c0 << 5)));
                            __m256i r1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + ((c0 + 1) << 5)));
                            const __m256i w00 = _mm256_and_si256(r0a, mask0f);
                            const __m256i w01 = _mm256_and_si256(_mm256_srli_epi16(r0a, 4), mask0f);
                            const __m256i w02 = _mm256_and_si256(r0b, mask0f);
                            const __m256i w03 = _mm256_and_si256(_mm256_srli_epi16(r0b, 4), mask0f);
                            const __m256i w10 = _mm256_and_si256(r1a, mask0f);
                            const __m256i w11 = _mm256_and_si256(_mm256_srli_epi16(r1a, 4), mask0f);
                            const __m256i w12 = _mm256_and_si256(r1b, mask0f);
                            const __m256i w13 = _mm256_and_si256(_mm256_srli_epi16(r1b, 4), mask0f);
                            __m128 vd0 = _mm_mul_ps(_mm_set1_ps(d0),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[r0i + 0] + sb)))));
                            __m128 vm0 = _mm_mul_ps(_mm_set1_ps(dm0), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[r0i + 0] + sb)))));
                            __m128 vd1 = _mm_mul_ps(_mm_set1_ps(d1),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[r0i + 1] + sb)))));
                            __m128 vm1 = _mm_mul_ps(_mm_set1_ps(dm1), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[r0i + 1] + sb)))));
                            const __m256 vd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vd0), vd1, 1);
                            const __m256 vm01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vm0), vm1, 1);
                            for (int t = 0; t < B; ++t) {
                                const ActQ8* xt = xs[t];
                                const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 0) << 5)));
                                const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 1) << 5)));
                                const __m256i xv2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 2) << 5)));
                                const __m256i xv3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 3) << 5)));
                                const __m256  fxd  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + s0));
                                const __m256  fsum = _mm256_cvtepi32_ps(_mm256_broadcastsi128_si256(
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0))));
                                __m256i dots01 = vnni_hsum8x256_to_8i32_2row(
                                    _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1),
                                    _mm256_dpbusd_epi32(z256, w02, xv2), _mm256_dpbusd_epi32(z256, w03, xv3),
                                    _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1),
                                    _mm256_dpbusd_epi32(z256, w12, xv2), _mm256_dpbusd_epi32(z256, w13, xv3));
                                ap[t] = _mm256_fmadd_ps(fxd, _mm256_fnmadd_ps(vm01, fsum, _mm256_mul_ps(vd01, _mm256_cvtepi32_ps(dots01))), ap[t]);
                            }
                        }
                    }
                }
                float vals4[4][B];
                for (int t = 0; t < B; ++t) {
                    vals4[0][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc01[t]));
                    vals4[1][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc01[t], 1));
                    vals4[2][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc23[t]));
                    vals4[3][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc23[t], 1));
                }
                for (int rr = 0; rr < 4; ++rr) write_row(r + rr, vals4[rr]);
            }
        }
        if constexpr (B >= 2 && B <= 8) {
            // Native-256-bit 2-row Q4_K VNNI for B=4..8 (and 2-row tail for B=2..3): ZERO vinserti64x4 / vextracti64x4!
            for (; r + 2 <= r1; r += 2) {
                const uint8_t* row0 = base + (size_t)(r + 0) * rb;
                const uint8_t* row1 = base + (size_t)(r + 1) * rb;
                if (r + 2 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(row1 + rb), _MM_HINT_T0);
                    if (r + 3 < r1) _mm_prefetch(reinterpret_cast<const char*>(row1 + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01[B];
                for (int t = 0; t < B; ++t) acc01[t] = _mm256_setzero_ps();
                for (int b = 0; b < nb; ++b) {
                    const size_t boff = (size_t)b * 144ULL;
                    const uint8_t* bp0 = row0 + boff;
                    const uint8_t* bp1 = row1 + boff;
                    if (b + 2 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(bp0 + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp1 + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp0 + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp1 + 352), _MM_HINT_T0);
                    }
                    const float d0 = _cvtsh_ss(rd_u16(bp0)), dm0 = _cvtsh_ss(rd_u16(bp0 + 2));
                    const float d1 = _cvtsh_ss(rd_u16(bp1)), dm1 = _cvtsh_ss(rd_u16(bp1 + 2));
                    uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
                    unpack_scales_mins_k4(bp0 + 4, sc0, mn0);
                    unpack_scales_mins_k4(bp1 + 4, sc1, mn1);
                    const uint8_t* q0 = bp0 + 16;
                    const uint8_t* q1 = bp1 + 16;
                    const int b32_base = b << 3;
                    for (int half = 0; half < 2; ++half) {
                        const int c0 = half << 1, s0 = b32_base + (half << 2), sb = half << 2;
                        __m256i r0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + (c0 << 5)));
                        __m256i r0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + ((c0 + 1) << 5)));
                        __m256i r1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + (c0 << 5)));
                        __m256i r1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + ((c0 + 1) << 5)));
                        const __m256i w00 = _mm256_and_si256(r0a, mask0f);
                        const __m256i w01 = _mm256_and_si256(_mm256_srli_epi16(r0a, 4), mask0f);
                        const __m256i w02 = _mm256_and_si256(r0b, mask0f);
                        const __m256i w03 = _mm256_and_si256(_mm256_srli_epi16(r0b, 4), mask0f);
                        const __m256i w10 = _mm256_and_si256(r1a, mask0f);
                        const __m256i w11 = _mm256_and_si256(_mm256_srli_epi16(r1a, 4), mask0f);
                        const __m256i w12 = _mm256_and_si256(r1b, mask0f);
                        const __m256i w13 = _mm256_and_si256(_mm256_srli_epi16(r1b, 4), mask0f);
                        __m128 vd0 = _mm_mul_ps(_mm_set1_ps(d0),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc0 + sb)))));
                        __m128 vm0 = _mm_mul_ps(_mm_set1_ps(dm0), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn0 + sb)))));
                        __m128 vd1 = _mm_mul_ps(_mm_set1_ps(d1),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc1 + sb)))));
                        __m128 vm1 = _mm_mul_ps(_mm_set1_ps(dm1), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn1 + sb)))));
                        const __m256 vd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vd0), vd1, 1);
                        const __m256 vm01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vm0), vm1, 1);
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 0) << 5)));
                            const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 1) << 5)));
                            const __m256i xv2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 2) << 5)));
                            const __m256i xv3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 3) << 5)));
                            const __m256  fxd  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + s0));
                            const __m256  fsum = _mm256_cvtepi32_ps(_mm256_broadcastsi128_si256(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0))));
                            __m256i dots01 = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1),
                                _mm256_dpbusd_epi32(z256, w02, xv2), _mm256_dpbusd_epi32(z256, w03, xv3),
                                _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1),
                                _mm256_dpbusd_epi32(z256, w12, xv2), _mm256_dpbusd_epi32(z256, w13, xv3));
                            acc01[t] = _mm256_fmadd_ps(fxd, _mm256_fnmadd_ps(vm01, fsum, _mm256_mul_ps(vd01, _mm256_cvtepi32_ps(dots01))), acc01[t]);
                        }
                    }
                }
                float vals0[B], vals1[B];
                for (int t = 0; t < B; ++t) {
                    vals0[t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc01[t]));
                    vals1[t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc01[t], 1));
                }
                write_row(r + 0, vals0);
                write_row(r + 1, vals1);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t* row = base + (size_t)r * rb;
            if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(row + rb), _MM_HINT_T0);
            __m128 acc[B];
            for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = row + (size_t)b * 144ULL;
                if (b + 1 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(bp + 144), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(bp + 208), _MM_HINT_T0);
                }
                const float d    = _cvtsh_ss(rd_u16(bp));
                const float dmin = _cvtsh_ss(rd_u16(bp + 2));
                uint8_t sc[8], mn[8];
                unpack_scales_mins_k4(bp + 4, sc, mn);
                const uint8_t* q = bp + 16;
                const int b32_base = b << 3;
                for (int half = 0; half < 2; ++half) {
                    const int c0 = half << 1, s0 = b32_base + (half << 2), sb = half << 2;
                    __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + (c0 << 5)));
                    __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + ((c0 + 1) << 5)));
                    __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw0, mask0f)),
                                                     _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f), 1);
                    __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw1, mask0f)),
                                                     _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f), 1);
                    __m128 vd = _mm_mul_ps(_mm_set1_ps(d),    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc + sb)))));
                    __m128 vm = _mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn + sb)))));
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (s0 << 5))));
                        __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((s0 + 2) << 5))));
                        __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
                        __m128 fxd  = _mm_loadu_ps(xt->d + s0);
                        __m128 fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0)));
                        __m128 term = _mm_fnmadd_ps(vm, fsum, _mm_mul_ps(vd, _mm_cvtepi32_ps(dots)));
                        acc[t] = _mm_fmadd_ps(fxd, term, acc[t]);
                    }
                }
            }
            float vals[B];
            for (int t = 0; t < B; ++t) vals[t] = vnni_hsum128_f32(acc[t]);
            write_row(r, vals);
        }
        return;
    }

    if (ggml_type == GGML_Q5_K) {
        const int nb = K >> 8;
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m256i v16    = _mm256_set1_epi8(16);
        const __m256i z256   = _mm256_setzero_si256();
        int r = r0;
        if constexpr (B == 1) {
            const ActQ8& x0 = *xs[0];
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01 = _mm256_setzero_ps(), acc23 = _mm256_setzero_ps();
                for (int b = 0; b < nb; ++b) {
                    const size_t boff = (size_t)b * 176ULL;
                    if (b + 2 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 416), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 416), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 416), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 416), _MM_HINT_T0);
                    }
                    float dv[4], dmv[4];
                    uint8_t sc[4][8], mn[4][8];
                    __m256i vh[4];
                    for (int rr = 0; rr < 4; ++rr) {
                        const uint8_t* bp = rows[rr] + boff;
                        dv[rr]  = _cvtsh_ss(rd_u16(bp));
                        dmv[rr] = _cvtsh_ss(rd_u16(bp + 2));
                        unpack_scales_mins_k4(bp + 4, sc[rr], mn[rr]);
                        vh[rr]  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16));
                    }
                    const int b32_base = b << 3;
                    for (int half = 0; half < 2; ++half) {
                        const int c0 = half << 1, s0 = b32_base + (half << 2), sb = half << 2;
                        const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((s0 + 0) << 5)));
                        const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((s0 + 1) << 5)));
                        const __m256i xv2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((s0 + 2) << 5)));
                        const __m256i xv3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((s0 + 3) << 5)));
                        const __m256  fxd  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(x0.d + s0));
                        const __m256  fsum = _mm256_cvtepi32_ps(_mm256_broadcastsi128_si256(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0.sum32 + s0))));
                        // Pair (row 0, row 1) — native 256-bit VNNI + masked vpaddb, ZERO vinserti64x4 / vextracti64x4!
                        {
                            __m256i w00, w01, w02, w03, w10, w11, w12, w13;
                            vnni_unpack32_q5_k_pair(rows[0] + boff + 48, c0,     vh[0], mask0f, v16, w00, w01);
                            vnni_unpack32_q5_k_pair(rows[0] + boff + 48, c0 + 1, vh[0], mask0f, v16, w02, w03);
                            vnni_unpack32_q5_k_pair(rows[1] + boff + 48, c0,     vh[1], mask0f, v16, w10, w11);
                            vnni_unpack32_q5_k_pair(rows[1] + boff + 48, c0 + 1, vh[1], mask0f, v16, w12, w13);
                            __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1),
                                _mm256_dpbusd_epi32(z256, w02, xv2), _mm256_dpbusd_epi32(z256, w03, xv3),
                                _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1),
                                _mm256_dpbusd_epi32(z256, w12, xv2), _mm256_dpbusd_epi32(z256, w13, xv3));
                            __m128 vd0 = _mm_mul_ps(_mm_set1_ps(dv[0]),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[0] + sb)))));
                            __m128 vm0 = _mm_mul_ps(_mm_set1_ps(dmv[0]), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[0] + sb)))));
                            __m128 vd1 = _mm_mul_ps(_mm_set1_ps(dv[1]),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[1] + sb)))));
                            __m128 vm1 = _mm_mul_ps(_mm_set1_ps(dmv[1]), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[1] + sb)))));
                            const __m256 vd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vd0), vd1, 1);
                            const __m256 vm01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vm0), vm1, 1);
                            acc01 = _mm256_fmadd_ps(fxd, _mm256_fnmadd_ps(vm01, fsum, _mm256_mul_ps(vd01, _mm256_cvtepi32_ps(d01))), acc01);
                        }
                        // Pair (row 2, row 3)
                        {
                            __m256i w20, w21, w22, w23, w30, w31, w32, w33;
                            vnni_unpack32_q5_k_pair(rows[2] + boff + 48, c0,     vh[2], mask0f, v16, w20, w21);
                            vnni_unpack32_q5_k_pair(rows[2] + boff + 48, c0 + 1, vh[2], mask0f, v16, w22, w23);
                            vnni_unpack32_q5_k_pair(rows[3] + boff + 48, c0,     vh[3], mask0f, v16, w30, w31);
                            vnni_unpack32_q5_k_pair(rows[3] + boff + 48, c0 + 1, vh[3], mask0f, v16, w32, w33);
                            __m256i d23 = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, w20, xv0), _mm256_dpbusd_epi32(z256, w21, xv1),
                                _mm256_dpbusd_epi32(z256, w22, xv2), _mm256_dpbusd_epi32(z256, w23, xv3),
                                _mm256_dpbusd_epi32(z256, w30, xv0), _mm256_dpbusd_epi32(z256, w31, xv1),
                                _mm256_dpbusd_epi32(z256, w32, xv2), _mm256_dpbusd_epi32(z256, w33, xv3));
                            __m128 vd2 = _mm_mul_ps(_mm_set1_ps(dv[2]),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[2] + sb)))));
                            __m128 vm2 = _mm_mul_ps(_mm_set1_ps(dmv[2]), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[2] + sb)))));
                            __m128 vd3 = _mm_mul_ps(_mm_set1_ps(dv[3]),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[3] + sb)))));
                            __m128 vm3 = _mm_mul_ps(_mm_set1_ps(dmv[3]), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[3] + sb)))));
                            const __m256 vd23 = _mm256_insertf128_ps(_mm256_castps128_ps256(vd2), vd3, 1);
                            const __m256 vm23 = _mm256_insertf128_ps(_mm256_castps128_ps256(vm2), vm3, 1);
                            acc23 = _mm256_fmadd_ps(fxd, _mm256_fnmadd_ps(vm23, fsum, _mm256_mul_ps(vd23, _mm256_cvtepi32_ps(d23))), acc23);
                        }
                    }
                }
                float v0 = vnni_hsum128_f32(_mm256_castps256_ps128(acc01));
                float v1 = vnni_hsum128_f32(_mm256_extractf128_ps(acc01, 1));
                float v2 = vnni_hsum128_f32(_mm256_castps256_ps128(acc23));
                float v3 = vnni_hsum128_f32(_mm256_extractf128_ps(acc23, 1));
                write_row(r + 0, &v0);
                write_row(r + 1, &v1);
                write_row(r + 2, &v2);
                write_row(r + 3, &v3);
            }
        } else if constexpr (B == 2 || B == 3) {
            // Native-256-bit 4-row Q5_K VNNI for B=2..3: full 4-stream DRAM MLP matching B=1, ZERO spills, 0-ULP!
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01[B], acc23[B];
                for (int t = 0; t < B; ++t) { acc01[t] = _mm256_setzero_ps(); acc23[t] = _mm256_setzero_ps(); }
                for (int b = 0; b < nb; ++b) {
                    const size_t boff = (size_t)b * 176ULL;
                    if (b + 2 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 416), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 416), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 416), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 416), _MM_HINT_T0);
                    }
                    uint8_t sc[4][8], mn[4][8];
                    for (int rr = 0; rr < 4; ++rr) {
                        unpack_scales_mins_k4(rows[rr] + boff + 4, sc[rr], mn[rr]);
                    }
                    const int b32_base = b << 3;
                    for (int pair = 0; pair < 2; ++pair) {
                        const int r0i = pair * 2;
                        const uint8_t* bp0 = rows[r0i + 0] + boff;
                        const uint8_t* bp1 = rows[r0i + 1] + boff;
                        const float d0 = _cvtsh_ss(rd_u16(bp0)), dm0 = _cvtsh_ss(rd_u16(bp0 + 2));
                        const float d1 = _cvtsh_ss(rd_u16(bp1)), dm1 = _cvtsh_ss(rd_u16(bp1 + 2));
                        const uint8_t* ql0 = bp0 + 48;
                        const uint8_t* ql1 = bp1 + 48;
                        __m256* ap = (pair == 0) ? acc01 : acc23;
                        for (int half = 0; half < 2; ++half) {
                            const int c0 = half << 1, s0 = b32_base + (half << 2), sb = half << 2;
                            const __m256i vh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 + 16));
                            const __m256i vh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + 16));
                            __m256i w00, w01, w02, w03, w10, w11, w12, w13;
                            vnni_unpack32_q5_k_pair(ql0, c0,     vh0, mask0f, v16, w00, w01);
                            vnni_unpack32_q5_k_pair(ql0, c0 + 1, vh0, mask0f, v16, w02, w03);
                            vnni_unpack32_q5_k_pair(ql1, c0,     vh1, mask0f, v16, w10, w11);
                            vnni_unpack32_q5_k_pair(ql1, c0 + 1, vh1, mask0f, v16, w12, w13);
                            __m128 vd0 = _mm_mul_ps(_mm_set1_ps(d0),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[r0i + 0] + sb)))));
                            __m128 vm0 = _mm_mul_ps(_mm_set1_ps(dm0), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[r0i + 0] + sb)))));
                            __m128 vd1 = _mm_mul_ps(_mm_set1_ps(d1),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc[r0i + 1] + sb)))));
                            __m128 vm1 = _mm_mul_ps(_mm_set1_ps(dm1), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn[r0i + 1] + sb)))));
                            const __m256 vd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vd0), vd1, 1);
                            const __m256 vm01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vm0), vm1, 1);
                            for (int t = 0; t < B; ++t) {
                                const ActQ8* xt = xs[t];
                                const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 0) << 5)));
                                const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 1) << 5)));
                                const __m256i xv2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 2) << 5)));
                                const __m256i xv3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 3) << 5)));
                                const __m256  fxd  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + s0));
                                const __m256  fsum = _mm256_cvtepi32_ps(_mm256_broadcastsi128_si256(
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0))));
                                __m256i dots01 = vnni_hsum8x256_to_8i32_2row(
                                    _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1),
                                    _mm256_dpbusd_epi32(z256, w02, xv2), _mm256_dpbusd_epi32(z256, w03, xv3),
                                    _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1),
                                    _mm256_dpbusd_epi32(z256, w12, xv2), _mm256_dpbusd_epi32(z256, w13, xv3));
                                ap[t] = _mm256_fmadd_ps(fxd, _mm256_fnmadd_ps(vm01, fsum, _mm256_mul_ps(vd01, _mm256_cvtepi32_ps(dots01))), ap[t]);
                            }
                        }
                    }
                }
                float vals4[4][B];
                for (int t = 0; t < B; ++t) {
                    vals4[0][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc01[t]));
                    vals4[1][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc01[t], 1));
                    vals4[2][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc23[t]));
                    vals4[3][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc23[t], 1));
                }
                for (int rr = 0; rr < 4; ++rr) write_row(r + rr, vals4[rr]);
            }
        }
        if constexpr (B >= 2 && B <= 8) {
            // Native-256-bit 2-row Q5_K VNNI for B=4..8 (and 2-row tail for B=2..3): masked vpaddb, ZERO vinserti64x4!
            for (; r + 2 <= r1; r += 2) {
                const uint8_t* row0 = base + (size_t)(r + 0) * rb;
                const uint8_t* row1 = base + (size_t)(r + 1) * rb;
                if (r + 2 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(row1 + rb), _MM_HINT_T0);
                    if (r + 3 < r1) _mm_prefetch(reinterpret_cast<const char*>(row1 + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01[B];
                for (int t = 0; t < B; ++t) acc01[t] = _mm256_setzero_ps();
                for (int b = 0; b < nb; ++b) {
                    const size_t boff = (size_t)b * 176ULL;
                    const uint8_t* bp0 = row0 + boff;
                    const uint8_t* bp1 = row1 + boff;
                    if (b + 2 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(bp0 + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp1 + 352), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp0 + 416), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp1 + 416), _MM_HINT_T0);
                    }
                    const float d0 = _cvtsh_ss(rd_u16(bp0)), dm0 = _cvtsh_ss(rd_u16(bp0 + 2));
                    const float d1 = _cvtsh_ss(rd_u16(bp1)), dm1 = _cvtsh_ss(rd_u16(bp1 + 2));
                    uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
                    unpack_scales_mins_k4(bp0 + 4, sc0, mn0);
                    unpack_scales_mins_k4(bp1 + 4, sc1, mn1);
                    const uint8_t* ql0 = bp0 + 48;
                    const uint8_t* ql1 = bp1 + 48;
                    const int b32_base = b << 3;
                    for (int half = 0; half < 2; ++half) {
                        const int c0 = half << 1, s0 = b32_base + (half << 2), sb = half << 2;
                        const __m256i vh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp0 + 16));
                        const __m256i vh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp1 + 16));
                        __m256i w00, w01, w02, w03, w10, w11, w12, w13;
                        vnni_unpack32_q5_k_pair(ql0, c0,     vh0, mask0f, v16, w00, w01);
                        vnni_unpack32_q5_k_pair(ql0, c0 + 1, vh0, mask0f, v16, w02, w03);
                        vnni_unpack32_q5_k_pair(ql1, c0,     vh1, mask0f, v16, w10, w11);
                        vnni_unpack32_q5_k_pair(ql1, c0 + 1, vh1, mask0f, v16, w12, w13);
                        __m128 vd0 = _mm_mul_ps(_mm_set1_ps(d0),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc0 + sb)))));
                        __m128 vm0 = _mm_mul_ps(_mm_set1_ps(dm0), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn0 + sb)))));
                        __m128 vd1 = _mm_mul_ps(_mm_set1_ps(d1),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc1 + sb)))));
                        __m128 vm1 = _mm_mul_ps(_mm_set1_ps(dm1), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn1 + sb)))));
                        const __m256 vd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vd0), vd1, 1);
                        const __m256 vm01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vm0), vm1, 1);
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 0) << 5)));
                            const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 1) << 5)));
                            const __m256i xv2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 2) << 5)));
                            const __m256i xv3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((s0 + 3) << 5)));
                            const __m256  fxd  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + s0));
                            const __m256  fsum = _mm256_cvtepi32_ps(_mm256_broadcastsi128_si256(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0))));
                            __m256i dots01 = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1),
                                _mm256_dpbusd_epi32(z256, w02, xv2), _mm256_dpbusd_epi32(z256, w03, xv3),
                                _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1),
                                _mm256_dpbusd_epi32(z256, w12, xv2), _mm256_dpbusd_epi32(z256, w13, xv3));
                            acc01[t] = _mm256_fmadd_ps(fxd, _mm256_fnmadd_ps(vm01, fsum, _mm256_mul_ps(vd01, _mm256_cvtepi32_ps(dots01))), acc01[t]);
                        }
                    }
                }
                float vals0[B], vals1[B];
                for (int t = 0; t < B; ++t) {
                    vals0[t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc01[t]));
                    vals1[t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc01[t], 1));
                }
                write_row(r + 0, vals0);
                write_row(r + 1, vals1);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t* row = base + (size_t)r * rb;
            if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(row + rb), _MM_HINT_T0);
            __m128 acc[B];
            for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = row + (size_t)b * 176ULL;
                if (b + 1 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(bp + 176), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(bp + 240), _MM_HINT_T0);
                }
                block_q5_k_avx512_vnni<B>(bp, b << 3, xs, acc);
            }
            float vals[B];
            for (int t = 0; t < B; ++t) vals[t] = vnni_hsum128_f32(acc[t]);
            write_row(r, vals);
        }
        return;
    }

    if (ggml_type == GGML_Q6_K) {
        // Zero-permute 256-bit transpose-sum Q6_K kernel: native 256-bit VNNI (ZERO vinserti64x4 / vextracti64x4!)
        const int nb = K >> 8;
        const __m256i m0f      = _mm256_set1_epi8(0x0F);
        const __m256i m03      = _mm256_set1_epi8(0x03);
        const __m256i idx_evod = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        const __m256i z256     = _mm256_setzero_si256();
        int r = r0;
        if constexpr (B == 1) {
            const ActQ8& x0 = *xs[0];
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc4[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
                for (int b = 0; b < nb; ++b) {
                    const size_t boff = (size_t)b * 210ULL;
                    if (b + 2 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 420), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 420), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 420), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 420), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 484), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 484), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 484), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 484), _MM_HINT_T0);
                    }
                    for (int h = 0; h < 2; ++h) {
                        const int b32 = (b << 3) + (h << 2);
                        const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b32 + 0) << 5)));
                        const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b32 + 1) << 5)));
                        const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b32 + 2) << 5)));
                        const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b32 + 3) << 5)));
                        const __m256i s8  = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.sum16_i + (b32 << 1))), 5);
                        const __m256  xd8 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(x0.d + b32));
                        for (int rr = 0; rr < 4; ++rr) {
                            const uint8_t* bp = rows[rr] + boff;
                            const uint8_t* ql = bp + (h << 6);
                            const uint8_t* qh = bp + 128 + (h << 5);
                            const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192 + (h << 3));
                            const __m256   vd = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp + 208)));
                            __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql +  0));
                            __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                            __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                            __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4));
                            __m256i u2 = _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4));
                            __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4));
                            __m256i u4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4));
                            __m256i d8  = _mm256_sub_epi32(vnni_hsum4x256_to_8i32_interleaved(
                                _mm256_dpbusd_epi32(z256, u1, xv0), _mm256_dpbusd_epi32(z256, u2, xv1),
                                _mm256_dpbusd_epi32(z256, u3, xv2), _mm256_dpbusd_epi32(z256, u4, xv3)), s8);
                            __m256i sci = _mm256_permutevar8x32_epi32(
                                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc))), idx_evod);
                            __m256 fsc8 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(sci));
                            acc4[rr] = _mm256_fmadd_ps(_mm256_mul_ps(fsc8, xd8), _mm256_cvtepi32_ps(d8), acc4[rr]);
                        }
                    }
                }
                for (int rr = 0; rr < 4; ++rr) {
                    float v = vnni_hsum256_f32(acc4[rr]);
                    write_row(r + rr, &v);
                }
            }
        } else if constexpr (B == 2 || B == 3) {
            // Native-256-bit 4-row Q6_K VNNI for B=2..3: full 4-stream DRAM MLP (huge on lm_head!), ZERO spills, 0-ULP!
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc[4][B];
                for (int rr = 0; rr < 4; ++rr)
                    for (int t = 0; t < B; ++t) acc[rr][t] = _mm256_setzero_ps();
                for (int b = 0; b < nb; ++b) {
                    const size_t boff = (size_t)b * 210ULL;
                    if (b + 2 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 420), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 420), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 420), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 420), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 484), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 484), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 484), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 484), _MM_HINT_T0);
                    }
                    for (int h = 0; h < 2; ++h) {
                        const int b32 = (b << 3) + (h << 2);
                        for (int rr = 0; rr < 4; ++rr) {
                            const uint8_t* bp = rows[rr] + boff;
                            const uint8_t* ql = bp + (h << 6);
                            const uint8_t* qh = bp + 128 + (h << 5);
                            const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192 + (h << 3));
                            const __m256   vd = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp + 208)));
                            __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql +  0));
                            __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                            __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                            const __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4));
                            const __m256i u2 = _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4));
                            const __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4));
                            const __m256i u4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4));
                            const __m256i sci = _mm256_permutevar8x32_epi32(
                                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc))), idx_evod);
                            const __m256 fsc8 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(sci));
                            for (int t = 0; t < B; ++t) {
                                const ActQ8* xt = xs[t];
                                const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b32 + 0) << 5)));
                                const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b32 + 1) << 5)));
                                const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b32 + 2) << 5)));
                                const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b32 + 3) << 5)));
                                const __m256i s8  = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->sum16_i + (b32 << 1))), 5);
                                const __m256  xd8 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b32));
                                __m256i d8 = _mm256_sub_epi32(vnni_hsum4x256_to_8i32_interleaved(
                                    _mm256_dpbusd_epi32(z256, u1, xv0), _mm256_dpbusd_epi32(z256, u2, xv1),
                                    _mm256_dpbusd_epi32(z256, u3, xv2), _mm256_dpbusd_epi32(z256, u4, xv3)), s8);
                                acc[rr][t] = _mm256_fmadd_ps(_mm256_mul_ps(fsc8, xd8), _mm256_cvtepi32_ps(d8), acc[rr][t]);
                            }
                        }
                    }
                }
                for (int rr = 0; rr < 4; ++rr) {
                    float vals[B];
                    for (int t = 0; t < B; ++t) vals[t] = vnni_hsum256_f32(acc[rr][t]);
                    write_row(r + rr, vals);
                }
            }
        }
        if constexpr (B >= 2 && B <= 8) {
            // Native-256-bit 2-row Q6_K VNNI for B=4..8 (and 2-row tail for B=2..3): ZERO vinserti64x4!
            for (; r + 2 <= r1; r += 2) {
                const uint8_t* row0 = base + (size_t)(r + 0) * rb;
                const uint8_t* row1 = base + (size_t)(r + 1) * rb;
                if (r + 2 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(row1 + rb), _MM_HINT_T0);
                    if (r + 3 < r1) _mm_prefetch(reinterpret_cast<const char*>(row1 + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc0[B], acc1[B];
                for (int t = 0; t < B; ++t) { acc0[t] = _mm256_setzero_ps(); acc1[t] = _mm256_setzero_ps(); }
                for (int b = 0; b < nb; ++b) {
                    const size_t boff = (size_t)b * 210ULL;
                    const uint8_t* bp0 = row0 + boff;
                    const uint8_t* bp1 = row1 + boff;
                    if (b + 2 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(bp0 + 420), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp1 + 420), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp0 + 484), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp1 + 484), _MM_HINT_T0);
                    }
                    const __m256 vd0 = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp0 + 208)));
                    const __m256 vd1 = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp1 + 208)));
                    for (int h = 0; h < 2; ++h) {
                        const int b32 = (b << 3) + (h << 2);
                        const uint8_t* ql0p = bp0 + (h << 6);
                        const uint8_t* qh0p = bp0 + 128 + (h << 5);
                        const int8_t*  sc0p = reinterpret_cast<const int8_t*>(bp0 + 192 + (h << 3));
                        const uint8_t* ql1p = bp1 + (h << 6);
                        const uint8_t* qh1p = bp1 + 128 + (h << 5);
                        const int8_t*  sc1p = reinterpret_cast<const int8_t*>(bp1 + 192 + (h << 3));

                        __m256i ql0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0p +  0));
                        __m256i ql0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0p + 32));
                        __m256i qh0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh0p));
                        const __m256i u00 = _mm256_or_si256(_mm256_and_si256(ql0a, m0f), _mm256_slli_epi16(_mm256_and_si256(qh0v, m03), 4));
                        const __m256i u01 = _mm256_or_si256(_mm256_and_si256(ql0b, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0v, 2), m03), 4));
                        const __m256i u02 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0a, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0v, 4), m03), 4));
                        const __m256i u03 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0b, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0v, 6), m03), 4));

                        __m256i ql1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql1p +  0));
                        __m256i ql1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql1p + 32));
                        __m256i qh1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh1p));
                        const __m256i u10 = _mm256_or_si256(_mm256_and_si256(ql1a, m0f), _mm256_slli_epi16(_mm256_and_si256(qh1v, m03), 4));
                        const __m256i u11 = _mm256_or_si256(_mm256_and_si256(ql1b, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1v, 2), m03), 4));
                        const __m256i u12 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1a, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1v, 4), m03), 4));
                        const __m256i u13 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1b, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1v, 6), m03), 4));

                        const __m256 fsc0 = _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_permutevar8x32_epi32(
                            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0p))), idx_evod)));
                        const __m256 fsc1 = _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_permutevar8x32_epi32(
                            _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1p))), idx_evod)));

                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b32 + 0) << 5)));
                            const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b32 + 1) << 5)));
                            const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b32 + 2) << 5)));
                            const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b32 + 3) << 5)));
                            const __m256i s8  = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->sum16_i + (b32 << 1))), 5);
                            const __m256  xd8 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b32));
                            __m256i d0 = _mm256_sub_epi32(vnni_hsum4x256_to_8i32_interleaved(
                                _mm256_dpbusd_epi32(z256, u00, xv0), _mm256_dpbusd_epi32(z256, u01, xv1),
                                _mm256_dpbusd_epi32(z256, u02, xv2), _mm256_dpbusd_epi32(z256, u03, xv3)), s8);
                            __m256i d1 = _mm256_sub_epi32(vnni_hsum4x256_to_8i32_interleaved(
                                _mm256_dpbusd_epi32(z256, u10, xv0), _mm256_dpbusd_epi32(z256, u11, xv1),
                                _mm256_dpbusd_epi32(z256, u12, xv2), _mm256_dpbusd_epi32(z256, u13, xv3)), s8);
                            acc0[t] = _mm256_fmadd_ps(_mm256_mul_ps(fsc0, xd8), _mm256_cvtepi32_ps(d0), acc0[t]);
                            acc1[t] = _mm256_fmadd_ps(_mm256_mul_ps(fsc1, xd8), _mm256_cvtepi32_ps(d1), acc1[t]);
                        }
                    }
                }
                float vals0[B], vals1[B];
                for (int t = 0; t < B; ++t) {
                    vals0[t] = vnni_hsum256_f32(acc0[t]);
                    vals1[t] = vnni_hsum256_f32(acc1[t]);
                }
                write_row(r + 0, vals0);
                write_row(r + 1, vals1);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t* row = base + (size_t)r * rb;
            if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(row + rb), _MM_HINT_T0);
            __m256 acc[B];
            for (int t = 0; t < B; ++t) acc[t] = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = row + (size_t)b * 210ULL;
                if (b + 1 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(bp + 210), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(bp + 274), _MM_HINT_T0);
                }
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
                const __m256 vd   = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp + 208)));
                for (int h = 0; h < 2; ++h) {
                    const int b32 = (b << 3) + (h << 2);
                    __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql +  0));
                    __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                    __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                    __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4));
                    __m256i u2 = _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4));
                    __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4));
                    __m256i u4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4));
                    __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(u1), u2, 1);
                    __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(u3), u4, 1);
                    __m256i sci = _mm256_permutevar8x32_epi32(
                        _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc))),
                        idx_evod);
                    __m256 fsc8 = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(sci));
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b32 + 0) << 5))));
                        __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b32 + 2) << 5))));
                        __m256i sum8 = vnni_hsum2x512_to_8i32_interleaved(p01, p23);
                        __m256i d8   = _mm256_sub_epi32(sum8, _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->sum16_i + (b32 << 1))), 5));
                        __m256  xd8  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b32));
                        acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(fsc8, xd8), _mm256_cvtepi32_ps(d8), acc[t]);
                    }
                    ql += 64; qh += 32; sc += 8;
                }
            }
            float vals[B];
            for (int t = 0; t < B; ++t) vals[t] = vnni_hsum256_f32(acc[t]);
            write_row(r, vals);
        }
        return;
    }

    if (ggml_type == GGML_Q2_K) {
        const int nb = K >> 8;
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = base + (size_t)r * rb;
            if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(row + rb), _MM_HINT_T0);
            __m256 acc[B];
            for (int t = 0; t < B; ++t) acc[t] = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = row + (size_t)b * 84ULL;
                if (b + 2 < nb) _mm_prefetch(reinterpret_cast<const char*>(bp + 168), _MM_HINT_T0);
                block_q2_k_avx512_vnni<B>(bp, b << 3, xs, acc);
            }
            float vals[B];
            for (int t = 0; t < B; ++t) vals[t] = vnni_hsum256_f32(acc[t]);
            write_row(r, vals);
        }
        return;
    }

    if (ggml_type == GGML_Q3_K) {
        const int nb = K >> 8;
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = base + (size_t)r * rb;
            if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(row + rb), _MM_HINT_T0);
            __m256 acc[B];
            for (int t = 0; t < B; ++t) acc[t] = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = row + (size_t)b * 110ULL;
                if (b + 2 < nb) _mm_prefetch(reinterpret_cast<const char*>(bp + 220), _MM_HINT_T0);
                block_q3_k_avx512_vnni<B>(bp, b << 3, xs, acc);
            }
            float vals[B];
            for (int t = 0; t < B; ++t) vals[t] = vnni_hsum256_f32(acc[t]);
            write_row(r, vals);
        }
        return;
    }

    if (ggml_type == GGML_Q5_1) {
        const int nb = K >> 5;
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m512i v16    = _mm512_set1_epi8(16);
        const __m128i mask0f_128 = _mm_set1_epi8(0x0F);
        const __m256i v16_256    = _mm256_set1_epi8(16);
        const __m256i z256       = _mm256_setzero_si256();
        int r = r0;
        if constexpr (B == 1) {
            const ActQ8& x0 = *xs[0];
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01 = _mm256_setzero_ps(), acc23 = _mm256_setzero_ps();
                int b = 0;
                for (; b + 3 < nb; b += 4) {
                    const size_t boff = (size_t)b * 24ULL;
                    if (b + 12 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 288), _MM_HINT_T0);
                    }
                    const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 0) << 5)));
                    const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 1) << 5)));
                    const __m256i xv2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 2) << 5)));
                    const __m256i xv3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 3) << 5)));
                    const __m256  fxd  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(x0.d + b));
                    const __m256  fsum = _mm256_cvtepi32_ps(_mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0.sum32 + b))));
                    // Pair (row 0, row 1) — native 256-bit VNNI, ZERO vinserti64x4 / vextracti64x4 / vperm2i128 unpack!
                    {
                        const uint8_t* bp0 = rows[0] + boff;
                        const uint8_t* bp1 = rows[1] + boff;
                        __m128 wd0, wm0, wd1, wm1;
                        vnni_load_q5_1_dm4(bp0, wd0, wm0);
                        vnni_load_q5_1_dm4(bp1, wd1, wm1);
                        const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                        const __m256 wm01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wm0), wm1, 1);
                        __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp0 +  0, mask0f_128, v16_256), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp0 + 24, mask0f_128, v16_256), xv1),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp0 + 48, mask0f_128, v16_256), xv2),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp0 + 72, mask0f_128, v16_256), xv3),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp1 +  0, mask0f_128, v16_256), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp1 + 24, mask0f_128, v16_256), xv1),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp1 + 48, mask0f_128, v16_256), xv2),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp1 + 72, mask0f_128, v16_256), xv3));
                        acc01 = _mm256_fmadd_ps(fxd, _mm256_fmadd_ps(wd01, _mm256_cvtepi32_ps(d01), _mm256_mul_ps(wm01, fsum)), acc01);
                    }
                    // Pair (row 2, row 3)
                    {
                        const uint8_t* bp2 = rows[2] + boff;
                        const uint8_t* bp3 = rows[3] + boff;
                        __m128 wd2, wm2, wd3, wm3;
                        vnni_load_q5_1_dm4(bp2, wd2, wm2);
                        vnni_load_q5_1_dm4(bp3, wd3, wm3);
                        const __m256 wd23 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd2), wd3, 1);
                        const __m256 wm23 = _mm256_insertf128_ps(_mm256_castps128_ps256(wm2), wm3, 1);
                        __m256i d23 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp2 +  0, mask0f_128, v16_256), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp2 + 24, mask0f_128, v16_256), xv1),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp2 + 48, mask0f_128, v16_256), xv2),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp2 + 72, mask0f_128, v16_256), xv3),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp3 +  0, mask0f_128, v16_256), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp3 + 24, mask0f_128, v16_256), xv1),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp3 + 48, mask0f_128, v16_256), xv2),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp3 + 72, mask0f_128, v16_256), xv3));
                        acc23 = _mm256_fmadd_ps(fxd, _mm256_fmadd_ps(wd23, _mm256_cvtepi32_ps(d23), _mm256_mul_ps(wm23, fsum)), acc23);
                    }
                }
                __m128 acc4[4] = {
                    _mm256_castps256_ps128(acc01), _mm256_extractf128_ps(acc01, 1),
                    _mm256_castps256_ps128(acc23), _mm256_extractf128_ps(acc23, 1)
                };
                if (b + 1 < nb) {
                    // 2-block AVX-512 VNNI tail (eliminates scalar fallback for nb % 4 == 2, e.g. Gemma-4 nb=22!)
                    const size_t boff = (size_t)b * 24ULL;
                    const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 0) << 5)));
                    const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 1) << 5)));
                    const __m128  fxd  = _mm_set_ps(0.0f, 0.0f, x0.d[b + 1], x0.d[b]);
                    const __m128  fsum = _mm_set_ps(0.0f, 0.0f, (float)x0.sum32[b + 1], (float)x0.sum32[b]);
                    for (int rr = 0; rr < 4; ++rr) {
                        const uint8_t* bp = rows[rr] + boff;
                        __m128 wd = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp + 24)), _cvtsh_ss(rd_u16(bp + 0)));
                        __m128 wm = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp + 26)), _cvtsh_ss(rd_u16(bp + 2)));
                        __m128i dots = vnni_hsum4x256_to_4i32(
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp +  0, mask0f_128, v16_256), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_1(bp + 24, mask0f_128, v16_256), xv1),
                            z256, z256);
                        acc4[rr] = _mm_fmadd_ps(fxd, _mm_fmadd_ps(wd, _mm_cvtepi32_ps(dots), _mm_mul_ps(wm, fsum)), acc4[rr]);
                    }
                    b += 2;
                }
                float vals4[4];
                for (int rr = 0; rr < 4; ++rr) vals4[rr] = vnni_hsum128_f32(acc4[rr]);
                for (; b < nb; ++b) {
                    const size_t boff = (size_t)b * 24ULL;
                    const int8_t* xp = x0.qs + (b << 5);
                    for (int rr = 0; rr < 4; ++rr) {
                        const uint8_t* bp = rows[rr] + boff;
                        const float d0 = _cvtsh_ss(rd_u16(bp)), m0 = _cvtsh_ss(rd_u16(bp + 2));
                        const uint32_t qh = rd_u32(bp + 4);
                        const uint8_t* qs = bp + 8;
                        int32_t s = 0;
                        for (int j = 0; j < 16; ++j) {
                            int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                            int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                            s += w0 * (int)xp[j] + w1 * (int)xp[j + 16];
                        }
                        vals4[rr] += x0.d[b] * (d0 * (float)s + m0 * (float)x0.sum32[b]);
                    }
                }
                for (int rr = 0; rr < 4; ++rr) write_row(r + rr, &vals4[rr]);
            }
        } else if constexpr (B == 2 || B == 3) {
            // Native-256-bit 4-row Q5_1 VNNI for B=2..3: full 4-stream DRAM MLP matching B=1, ZERO spills, 0-ULP!
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01[B], acc23[B];
                for (int t = 0; t < B; ++t) { acc01[t] = _mm256_setzero_ps(); acc23[t] = _mm256_setzero_ps(); }
                int b = 0;
                for (; b + 3 < nb; b += 4) {
                    const size_t boff = (size_t)b * 24ULL;
                    if (b + 12 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 288), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 288), _MM_HINT_T0);
                    }
                    for (int pair = 0; pair < 2; ++pair) {
                        const uint8_t* bp0 = rows[pair * 2 + 0] + boff;
                        const uint8_t* bp1 = rows[pair * 2 + 1] + boff;
                        __m128 wd0, wm0, wd1, wm1;
                        vnni_load_q5_1_dm4(bp0, wd0, wm0);
                        vnni_load_q5_1_dm4(bp1, wd1, wm1);
                        const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                        const __m256 wm01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wm0), wm1, 1);
                        const __m256i w00 = vnni_unpack32_q5_1(bp0 +  0, mask0f_128, v16_256);
                        const __m256i w01 = vnni_unpack32_q5_1(bp0 + 24, mask0f_128, v16_256);
                        const __m256i w02 = vnni_unpack32_q5_1(bp0 + 48, mask0f_128, v16_256);
                        const __m256i w03 = vnni_unpack32_q5_1(bp0 + 72, mask0f_128, v16_256);
                        const __m256i w10 = vnni_unpack32_q5_1(bp1 +  0, mask0f_128, v16_256);
                        const __m256i w11 = vnni_unpack32_q5_1(bp1 + 24, mask0f_128, v16_256);
                        const __m256i w12 = vnni_unpack32_q5_1(bp1 + 48, mask0f_128, v16_256);
                        const __m256i w13 = vnni_unpack32_q5_1(bp1 + 72, mask0f_128, v16_256);
                        __m256* ap = (pair == 0) ? acc01 : acc23;
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                            const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                            const __m256i xv2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 2) << 5)));
                            const __m256i xv3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 3) << 5)));
                            const __m256  fxd  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b));
                            const __m256  fsum = _mm256_cvtepi32_ps(_mm256_broadcastsi128_si256(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b))));
                            __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1),
                                _mm256_dpbusd_epi32(z256, w02, xv2), _mm256_dpbusd_epi32(z256, w03, xv3),
                                _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1),
                                _mm256_dpbusd_epi32(z256, w12, xv2), _mm256_dpbusd_epi32(z256, w13, xv3));
                            ap[t] = _mm256_fmadd_ps(fxd, _mm256_fmadd_ps(wd01, _mm256_cvtepi32_ps(d01), _mm256_mul_ps(wm01, fsum)), ap[t]);
                        }
                    }
                }
                if (b + 1 < nb) {
                    const size_t boff = (size_t)b * 24ULL;
                    for (int pair = 0; pair < 2; ++pair) {
                        const uint8_t* bp0 = rows[pair * 2 + 0] + boff;
                        const uint8_t* bp1 = rows[pair * 2 + 1] + boff;
                        __m128 wd0 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp0 + 24)), _cvtsh_ss(rd_u16(bp0)));
                        __m128 wm0 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp0 + 26)), _cvtsh_ss(rd_u16(bp0 + 2)));
                        __m128 wd1 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp1 + 24)), _cvtsh_ss(rd_u16(bp1)));
                        __m128 wm1 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp1 + 26)), _cvtsh_ss(rd_u16(bp1 + 2)));
                        const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                        const __m256 wm01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wm0), wm1, 1);
                        const __m256i w00 = vnni_unpack32_q5_1(bp0 +  0, mask0f_128, v16_256);
                        const __m256i w01 = vnni_unpack32_q5_1(bp0 + 24, mask0f_128, v16_256);
                        const __m256i w10 = vnni_unpack32_q5_1(bp1 +  0, mask0f_128, v16_256);
                        const __m256i w11 = vnni_unpack32_q5_1(bp1 + 24, mask0f_128, v16_256);
                        __m256* ap = (pair == 0) ? acc01 : acc23;
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                            const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                            __m128  fxd1 = _mm_set_ps(0.0f, 0.0f, xt->d[b + 1], xt->d[b]);
                            __m128  fsm1 = _mm_set_ps(0.0f, 0.0f, (float)xt->sum32[b + 1], (float)xt->sum32[b]);
                            __m256  fxd  = _mm256_insertf128_ps(_mm256_castps128_ps256(fxd1), fxd1, 1);
                            __m256  fsum = _mm256_insertf128_ps(_mm256_castps128_ps256(fsm1), fsm1, 1);
                            __m256i d01  = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1), z256, z256,
                                _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1), z256, z256);
                            ap[t] = _mm256_fmadd_ps(fxd, _mm256_fmadd_ps(wd01, _mm256_cvtepi32_ps(d01), _mm256_mul_ps(wm01, fsum)), ap[t]);
                        }
                    }
                    b += 2;
                }
                float vals4[4][B];
                for (int t = 0; t < B; ++t) {
                    vals4[0][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc01[t]));
                    vals4[1][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc01[t], 1));
                    vals4[2][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc23[t]));
                    vals4[3][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc23[t], 1));
                }
                for (; b < nb; ++b) {
                    const size_t boff = (size_t)b * 24ULL;
                    for (int rr = 0; rr < 4; ++rr) {
                        const uint8_t* bp = rows[rr] + boff;
                        const float d0 = _cvtsh_ss(rd_u16(bp)), m0 = _cvtsh_ss(rd_u16(bp + 2));
                        const uint32_t qh = rd_u32(bp + 4);
                        const uint8_t* qs = bp + 8;
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const int8_t* xq = xt->qs + (b << 5);
                            int32_t s = 0;
                            for (int j = 0; j < 16; ++j) {
                                int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                                int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                                s += w0 * (int)xq[j] + w1 * (int)xq[j + 16];
                            }
                            vals4[rr][t] += xt->d[b] * (d0 * (float)s + m0 * (float)xt->sum32[b]);
                        }
                    }
                }
                for (int rr = 0; rr < 4; ++rr) write_row(r + rr, vals4[rr]);
            }
        }
        if constexpr (B >= 2 && B <= 8) {
            // Native-256-bit 2-row Q5_1 VNNI for B=4..8 (and 2-row tail for B=2..3): ZERO vinserti64x4!
            for (; r + 2 <= r1; r += 2) {
                const uint8_t* row0 = base + (size_t)(r + 0) * rb;
                const uint8_t* row1 = base + (size_t)(r + 1) * rb;
                if (r + 2 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(row1 + rb), _MM_HINT_T0);
                    if (r + 3 < r1) _mm_prefetch(reinterpret_cast<const char*>(row1 + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01[B];
                for (int t = 0; t < B; ++t) acc01[t] = _mm256_setzero_ps();
                int b = 0;
                for (; b + 3 < nb; b += 4) {
                    const size_t boff = (size_t)b * 24ULL;
                    const uint8_t* bp0 = row0 + boff;
                    const uint8_t* bp1 = row1 + boff;
                    if (b + 8 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(bp0 + 192), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp1 + 192), _MM_HINT_T0);
                    }
                    __m128 wd0, wm0, wd1, wm1;
                    vnni_load_q5_1_dm4(bp0, wd0, wm0);
                    vnni_load_q5_1_dm4(bp1, wd1, wm1);
                    const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                    const __m256 wm01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wm0), wm1, 1);
                    const __m256i w00 = vnni_unpack32_q5_1(bp0 +  0, mask0f_128, v16_256);
                    const __m256i w01 = vnni_unpack32_q5_1(bp0 + 24, mask0f_128, v16_256);
                    const __m256i w02 = vnni_unpack32_q5_1(bp0 + 48, mask0f_128, v16_256);
                    const __m256i w03 = vnni_unpack32_q5_1(bp0 + 72, mask0f_128, v16_256);
                    const __m256i w10 = vnni_unpack32_q5_1(bp1 +  0, mask0f_128, v16_256);
                    const __m256i w11 = vnni_unpack32_q5_1(bp1 + 24, mask0f_128, v16_256);
                    const __m256i w12 = vnni_unpack32_q5_1(bp1 + 48, mask0f_128, v16_256);
                    const __m256i w13 = vnni_unpack32_q5_1(bp1 + 72, mask0f_128, v16_256);
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                        const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                        const __m256i xv2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 2) << 5)));
                        const __m256i xv3  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 3) << 5)));
                        const __m256  fxd  = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b));
                        const __m256  fsum = _mm256_cvtepi32_ps(_mm256_broadcastsi128_si256(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b))));
                        __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1),
                            _mm256_dpbusd_epi32(z256, w02, xv2), _mm256_dpbusd_epi32(z256, w03, xv3),
                            _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1),
                            _mm256_dpbusd_epi32(z256, w12, xv2), _mm256_dpbusd_epi32(z256, w13, xv3));
                        acc01[t] = _mm256_fmadd_ps(fxd, _mm256_fmadd_ps(wd01, _mm256_cvtepi32_ps(d01), _mm256_mul_ps(wm01, fsum)), acc01[t]);
                    }
                }
                if (b + 1 < nb) {
                    const size_t boff = (size_t)b * 24ULL;
                    const uint8_t* bp0 = row0 + boff;
                    const uint8_t* bp1 = row1 + boff;
                    __m128 wd0 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp0 + 24)), _cvtsh_ss(rd_u16(bp0)));
                    __m128 wm0 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp0 + 26)), _cvtsh_ss(rd_u16(bp0 + 2)));
                    __m128 wd1 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp1 + 24)), _cvtsh_ss(rd_u16(bp1)));
                    __m128 wm1 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp1 + 26)), _cvtsh_ss(rd_u16(bp1 + 2)));
                    const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                    const __m256 wm01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wm0), wm1, 1);
                    const __m256i w00 = vnni_unpack32_q5_1(bp0 +  0, mask0f_128, v16_256);
                    const __m256i w01 = vnni_unpack32_q5_1(bp0 + 24, mask0f_128, v16_256);
                    const __m256i w10 = vnni_unpack32_q5_1(bp1 +  0, mask0f_128, v16_256);
                    const __m256i w11 = vnni_unpack32_q5_1(bp1 + 24, mask0f_128, v16_256);
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const __m256i xv0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                        const __m256i xv1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                        __m128  fxd1 = _mm_set_ps(0.0f, 0.0f, xt->d[b + 1], xt->d[b]);
                        __m128  fsm1 = _mm_set_ps(0.0f, 0.0f, (float)xt->sum32[b + 1], (float)xt->sum32[b]);
                        __m256  fxd  = _mm256_insertf128_ps(_mm256_castps128_ps256(fxd1), fxd1, 1);
                        __m256  fsum = _mm256_insertf128_ps(_mm256_castps128_ps256(fsm1), fsm1, 1);
                        __m256i d01  = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1), z256, z256,
                            _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1), z256, z256);
                        acc01[t] = _mm256_fmadd_ps(fxd, _mm256_fmadd_ps(wd01, _mm256_cvtepi32_ps(d01), _mm256_mul_ps(wm01, fsum)), acc01[t]);
                    }
                    b += 2;
                }
                float vals0[B], vals1[B];
                for (int t = 0; t < B; ++t) {
                    vals0[t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc01[t]));
                    vals1[t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc01[t], 1));
                }
                for (; b < nb; ++b) {
                    const size_t boff = (size_t)b * 24ULL;
                    const uint8_t* bps[2] = { row0 + boff, row1 + boff };
                    float* vps[2] = { vals0, vals1 };
                    for (int rr = 0; rr < 2; ++rr) {
                        const uint8_t* bp = bps[rr];
                        const float d0 = _cvtsh_ss(rd_u16(bp)), m0 = _cvtsh_ss(rd_u16(bp + 2));
                        const uint32_t qh = rd_u32(bp + 4);
                        const uint8_t* qs = bp + 8;
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const int8_t* xq = xt->qs + (b << 5);
                            int32_t s = 0;
                            for (int j = 0; j < 16; ++j) {
                                int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                                int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                                s += w0 * (int)xq[j] + w1 * (int)xq[j + 16];
                            }
                            vps[rr][t] += xt->d[b] * (d0 * (float)s + m0 * (float)xt->sum32[b]);
                        }
                    }
                }
                write_row(r + 0, vals0);
                write_row(r + 1, vals1);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t* row = base + (size_t)r * rb;
            if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(row + rb), _MM_HINT_T0);
            __m128 acc[B];
            for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();
            int b = 0;
            for (; b + 3 < nb; b += 4) {
                const uint8_t* bp = row + (size_t)b * 24ULL;
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(bp + 96), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(bp + 160), _MM_HINT_T0);
                }
                __m128 wd, wm;
                vnni_load_q5_1_dm4(bp, wd, wm);
                __m512i w01 = vnni_unpack64_q5_1(bp +  0, bp + 24, mask0f, v16);
                __m512i w23 = vnni_unpack64_q5_1(bp + 48, bp + 72, mask0f, v16);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5))));
                    __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b + 2) << 5))));
                    __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
                    __m128 fxd  = _mm_loadu_ps(xt->d + b);
                    __m128 fsum = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b)));
                    acc[t] = _mm_fmadd_ps(fxd, _mm_fmadd_ps(wd, _mm_cvtepi32_ps(dots), _mm_mul_ps(wm, fsum)), acc[t]);
                }
            }
            if (b + 1 < nb) {
                const uint8_t* bp = row + (size_t)b * 24ULL;
                __m128 wd = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp + 24)), _cvtsh_ss(rd_u16(bp)));
                __m128 wm = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp + 26)), _cvtsh_ss(rd_u16(bp + 2)));
                __m512i w01 = vnni_unpack64_q5_1(bp, bp + 24, mask0f, v16);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    __m128i dots = vnni_hsum2x512_to_4i32(
                        _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5)))), z512);
                    __m128 fxd  = _mm_set_ps(0.0f, 0.0f, xt->d[b + 1], xt->d[b]);
                    __m128 fsum = _mm_set_ps(0.0f, 0.0f, (float)xt->sum32[b + 1], (float)xt->sum32[b]);
                    acc[t] = _mm_fmadd_ps(fxd, _mm_fmadd_ps(wd, _mm_cvtepi32_ps(dots), _mm_mul_ps(wm, fsum)), acc[t]);
                }
                b += 2;
            }
            float vals[B];
            for (int t = 0; t < B; ++t) vals[t] = vnni_hsum128_f32(acc[t]);
            for (; b < nb; ++b) {
                const uint8_t* bp = row + (size_t)b * 24ULL;
                const float d0 = _cvtsh_ss(rd_u16(bp)), m0 = _cvtsh_ss(rd_u16(bp + 2));
                const uint32_t qh = rd_u32(bp + 4);
                const uint8_t* qs = bp + 8;
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    const int8_t* xq = xt->qs + (b << 5);
                    int32_t s = 0;
                    for (int j = 0; j < 16; ++j) {
                        int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                        int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                        s += w0 * (int)xq[j] + w1 * (int)xq[j + 16];
                    }
                    vals[t] += xt->d[b] * (d0 * (float)s + m0 * (float)xt->sum32[b]);
                }
            }
            write_row(r, vals);
        }
        return;
    }

    if (ggml_type == GGML_Q5_0) {
        const int nb = K >> 5;
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m512i v16    = _mm512_set1_epi8(16);
        const __m128i mask0f_128 = _mm_set1_epi8(0x0F);
        const __m256i v16_256    = _mm256_set1_epi8(16);
        const __m256i z256       = _mm256_setzero_si256();
        int r = r0;
        if constexpr (B == 1) {
            const ActQ8& x0 = *xs[0];
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01 = _mm256_setzero_ps(), acc23 = _mm256_setzero_ps();
                int b = 0;
                for (; b + 3 < nb; b += 4) {
                    const size_t boff = (size_t)b * 22ULL;
                    if (b + 12 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 264), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 264), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 264), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 264), _MM_HINT_T0);
                    }
                    const __m256i xv0    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 0) << 5)));
                    const __m256i xv1    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 1) << 5)));
                    const __m256i xv2    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 2) << 5)));
                    const __m256i xv3    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 3) << 5)));
                    const __m256  fxd    = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(x0.d + b));
                    const __m256i s32x16 = _mm256_slli_epi32(_mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0.sum32 + b))), 4);
                    // Pair (row 0, row 1) — native 256-bit VNNI, ZERO vinserti64x4 / vextracti64x4 / vperm2i128 unpack!
                    {
                        const uint8_t* bp0 = rows[0] + boff;
                        const uint8_t* bp1 = rows[1] + boff;
                        const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vnni_load_q5_0_d4(bp0)),
                                                                 vnni_load_q5_0_d4(bp1), 1);
                        __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp0 +  0, mask0f_128, v16_256), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp0 + 22, mask0f_128, v16_256), xv1),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp0 + 44, mask0f_128, v16_256), xv2),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp0 + 66, mask0f_128, v16_256), xv3),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp1 +  0, mask0f_128, v16_256), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp1 + 22, mask0f_128, v16_256), xv1),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp1 + 44, mask0f_128, v16_256), xv2),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp1 + 66, mask0f_128, v16_256), xv3));
                        acc01 = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s32x16)), acc01);
                    }
                    // Pair (row 2, row 3)
                    {
                        const uint8_t* bp2 = rows[2] + boff;
                        const uint8_t* bp3 = rows[3] + boff;
                        const __m256 wd23 = _mm256_insertf128_ps(_mm256_castps128_ps256(vnni_load_q5_0_d4(bp2)),
                                                                 vnni_load_q5_0_d4(bp3), 1);
                        __m256i d23 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp2 +  0, mask0f_128, v16_256), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp2 + 22, mask0f_128, v16_256), xv1),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp2 + 44, mask0f_128, v16_256), xv2),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp2 + 66, mask0f_128, v16_256), xv3),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp3 +  0, mask0f_128, v16_256), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp3 + 22, mask0f_128, v16_256), xv1),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp3 + 44, mask0f_128, v16_256), xv2),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp3 + 66, mask0f_128, v16_256), xv3));
                        acc23 = _mm256_fmadd_ps(_mm256_mul_ps(wd23, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d23, s32x16)), acc23);
                    }
                }
                __m128 acc4[4] = {
                    _mm256_castps256_ps128(acc01), _mm256_extractf128_ps(acc01, 1),
                    _mm256_castps256_ps128(acc23), _mm256_extractf128_ps(acc23, 1)
                };
                if (b + 1 < nb) {
                    const size_t boff = (size_t)b * 22ULL;
                    const __m256i xv0    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 0) << 5)));
                    const __m256i xv1    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0.qs + ((b + 1) << 5)));
                    const __m128  fxd    = _mm_set_ps(0.0f, 0.0f, x0.d[b + 1], x0.d[b]);
                    const __m128i s32x16 = _mm_slli_epi32(_mm_set_epi32(0, 0, x0.sum32[b + 1], x0.sum32[b]), 4);
                    for (int rr = 0; rr < 4; ++rr) {
                        const uint8_t* bp = rows[rr] + boff;
                        __m128 wd = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp + 22)), _cvtsh_ss(rd_u16(bp + 0)));
                        __m128i dots = vnni_hsum4x256_to_4i32(
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp +  0, mask0f_128, v16_256), xv0),
                            _mm256_dpbusd_epi32(z256, vnni_unpack32_q5_0(bp + 22, mask0f_128, v16_256), xv1),
                            z256, z256);
                        __m128i adj  = _mm_sub_epi32(dots, s32x16);
                        acc4[rr] = _mm_fmadd_ps(_mm_mul_ps(wd, fxd), _mm_cvtepi32_ps(adj), acc4[rr]);
                    }
                    b += 2;
                }
                float vals4[4];
                for (int rr = 0; rr < 4; ++rr) vals4[rr] = vnni_hsum128_f32(acc4[rr]);
                for (; b < nb; ++b) {
                    const size_t boff = (size_t)b * 22ULL;
                    const int8_t* xp = x0.qs + (b << 5);
                    for (int rr = 0; rr < 4; ++rr) {
                        const uint8_t* bp = rows[rr] + boff;
                        const float d0 = _cvtsh_ss(rd_u16(bp));
                        const uint32_t qh = rd_u32(bp + 2);
                        const uint8_t* qs = bp + 6;
                        int32_t s = 0;
                        for (int j = 0; j < 16; ++j) {
                            int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                            int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                            s += w0 * (int)xp[j] + w1 * (int)xp[j + 16];
                        }
                        vals4[rr] += d0 * x0.d[b] * (float)(s - 16 * x0.sum32[b]);
                    }
                }
                for (int rr = 0; rr < 4; ++rr) write_row(r + rr, &vals4[rr]);
            }
        } else if constexpr (B == 2 || B == 3) {
            // Native-256-bit 4-row Q5_0 VNNI for B=2..3: full 4-stream DRAM MLP matching B=1, ZERO spills, 0-ULP!
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* rows[4] = {
                    base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                    base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
                };
                if (r + 4 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(rows[3] + rb), _MM_HINT_T0);
                    if (r + 5 < r1) _mm_prefetch(reinterpret_cast<const char*>(rows[3] + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01[B], acc23[B];
                for (int t = 0; t < B; ++t) { acc01[t] = _mm256_setzero_ps(); acc23[t] = _mm256_setzero_ps(); }
                int b = 0;
                for (; b + 3 < nb; b += 4) {
                    const size_t boff = (size_t)b * 22ULL;
                    if (b + 12 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(rows[0] + boff + 264), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[1] + boff + 264), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[2] + boff + 264), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rows[3] + boff + 264), _MM_HINT_T0);
                    }
                    for (int pair = 0; pair < 2; ++pair) {
                        const uint8_t* bp0 = rows[pair * 2 + 0] + boff;
                        const uint8_t* bp1 = rows[pair * 2 + 1] + boff;
                        const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vnni_load_q5_0_d4(bp0)),
                                                                 vnni_load_q5_0_d4(bp1), 1);
                        const __m256i w00 = vnni_unpack32_q5_0(bp0 +  0, mask0f_128, v16_256);
                        const __m256i w01 = vnni_unpack32_q5_0(bp0 + 22, mask0f_128, v16_256);
                        const __m256i w02 = vnni_unpack32_q5_0(bp0 + 44, mask0f_128, v16_256);
                        const __m256i w03 = vnni_unpack32_q5_0(bp0 + 66, mask0f_128, v16_256);
                        const __m256i w10 = vnni_unpack32_q5_0(bp1 +  0, mask0f_128, v16_256);
                        const __m256i w11 = vnni_unpack32_q5_0(bp1 + 22, mask0f_128, v16_256);
                        const __m256i w12 = vnni_unpack32_q5_0(bp1 + 44, mask0f_128, v16_256);
                        const __m256i w13 = vnni_unpack32_q5_0(bp1 + 66, mask0f_128, v16_256);
                        __m256* ap = (pair == 0) ? acc01 : acc23;
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const __m256i xv0    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                            const __m256i xv1    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                            const __m256i xv2    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 2) << 5)));
                            const __m256i xv3    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 3) << 5)));
                            const __m256  fxd    = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b));
                            const __m256i s32x16 = _mm256_slli_epi32(_mm256_broadcastsi128_si256(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b))), 4);
                            __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1),
                                _mm256_dpbusd_epi32(z256, w02, xv2), _mm256_dpbusd_epi32(z256, w03, xv3),
                                _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1),
                                _mm256_dpbusd_epi32(z256, w12, xv2), _mm256_dpbusd_epi32(z256, w13, xv3));
                            ap[t] = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s32x16)), ap[t]);
                        }
                    }
                }
                if (b + 1 < nb) {
                    const size_t boff = (size_t)b * 22ULL;
                    for (int pair = 0; pair < 2; ++pair) {
                        const uint8_t* bp0 = rows[pair * 2 + 0] + boff;
                        const uint8_t* bp1 = rows[pair * 2 + 1] + boff;
                        __m128 wd0 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp0 + 22)), _cvtsh_ss(rd_u16(bp0)));
                        __m128 wd1 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp1 + 22)), _cvtsh_ss(rd_u16(bp1)));
                        const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                        const __m256i w00 = vnni_unpack32_q5_0(bp0 +  0, mask0f_128, v16_256);
                        const __m256i w01 = vnni_unpack32_q5_0(bp0 + 22, mask0f_128, v16_256);
                        const __m256i w10 = vnni_unpack32_q5_0(bp1 +  0, mask0f_128, v16_256);
                        const __m256i w11 = vnni_unpack32_q5_0(bp1 + 22, mask0f_128, v16_256);
                        __m256* ap = (pair == 0) ? acc01 : acc23;
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const __m256i xv0    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                            const __m256i xv1    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                            __m128  fxd1   = _mm_set_ps(0.0f, 0.0f, xt->d[b + 1], xt->d[b]);
                            __m128i s1     = _mm_slli_epi32(_mm_set_epi32(0, 0, xt->sum32[b + 1], xt->sum32[b]), 4);
                            __m256  fxd    = _mm256_insertf128_ps(_mm256_castps128_ps256(fxd1), fxd1, 1);
                            __m256i s32x16 = _mm256_inserti128_si256(_mm256_castsi128_si256(s1), s1, 1);
                            __m256i d01    = vnni_hsum8x256_to_8i32_2row(
                                _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1), z256, z256,
                                _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1), z256, z256);
                            ap[t] = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s32x16)), ap[t]);
                        }
                    }
                    b += 2;
                }
                float vals4[4][B];
                for (int t = 0; t < B; ++t) {
                    vals4[0][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc01[t]));
                    vals4[1][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc01[t], 1));
                    vals4[2][t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc23[t]));
                    vals4[3][t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc23[t], 1));
                }
                for (; b < nb; ++b) {
                    const size_t boff = (size_t)b * 22ULL;
                    for (int rr = 0; rr < 4; ++rr) {
                        const uint8_t* bp = rows[rr] + boff;
                        const float d0 = _cvtsh_ss(rd_u16(bp));
                        const uint32_t qh = rd_u32(bp + 2);
                        const uint8_t* qs = bp + 6;
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const int8_t* xq = xt->qs + (b << 5);
                            int32_t s = 0;
                            for (int j = 0; j < 16; ++j) {
                                int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                                int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                                s += w0 * (int)xq[j] + w1 * (int)xq[j + 16];
                            }
                            vals4[rr][t] += d0 * xt->d[b] * (float)(s - 16 * xt->sum32[b]);
                        }
                    }
                }
                for (int rr = 0; rr < 4; ++rr) write_row(r + rr, vals4[rr]);
            }
        }
        if constexpr (B >= 2 && B <= 8) {
            // Native-256-bit 2-row Q5_0 VNNI for B=4..8 (and 2-row tail for B=2..3): ZERO vinserti64x4!
            for (; r + 2 <= r1; r += 2) {
                const uint8_t* row0 = base + (size_t)(r + 0) * rb;
                const uint8_t* row1 = base + (size_t)(r + 1) * rb;
                if (r + 2 < r1) {
                    _mm_prefetch(reinterpret_cast<const char*>(row1 + rb), _MM_HINT_T0);
                    if (r + 3 < r1) _mm_prefetch(reinterpret_cast<const char*>(row1 + 2 * rb), _MM_HINT_T0);
                }
                __m256 acc01[B];
                for (int t = 0; t < B; ++t) acc01[t] = _mm256_setzero_ps();
                int b = 0;
                for (; b + 3 < nb; b += 4) {
                    const size_t boff = (size_t)b * 22ULL;
                    const uint8_t* bp0 = row0 + boff;
                    const uint8_t* bp1 = row1 + boff;
                    if (b + 8 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(bp0 + 176), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(bp1 + 176), _MM_HINT_T0);
                    }
                    const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(vnni_load_q5_0_d4(bp0)),
                                                             vnni_load_q5_0_d4(bp1), 1);
                    const __m256i w00 = vnni_unpack32_q5_0(bp0 +  0, mask0f_128, v16_256);
                    const __m256i w01 = vnni_unpack32_q5_0(bp0 + 22, mask0f_128, v16_256);
                    const __m256i w02 = vnni_unpack32_q5_0(bp0 + 44, mask0f_128, v16_256);
                    const __m256i w03 = vnni_unpack32_q5_0(bp0 + 66, mask0f_128, v16_256);
                    const __m256i w10 = vnni_unpack32_q5_0(bp1 +  0, mask0f_128, v16_256);
                    const __m256i w11 = vnni_unpack32_q5_0(bp1 + 22, mask0f_128, v16_256);
                    const __m256i w12 = vnni_unpack32_q5_0(bp1 + 44, mask0f_128, v16_256);
                    const __m256i w13 = vnni_unpack32_q5_0(bp1 + 66, mask0f_128, v16_256);
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const __m256i xv0    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                        const __m256i xv1    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                        const __m256i xv2    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 2) << 5)));
                        const __m256i xv3    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 3) << 5)));
                        const __m256  fxd    = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xt->d + b));
                        const __m256i s32x16 = _mm256_slli_epi32(_mm256_broadcastsi128_si256(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b))), 4);
                        __m256i d01 = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1),
                            _mm256_dpbusd_epi32(z256, w02, xv2), _mm256_dpbusd_epi32(z256, w03, xv3),
                            _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1),
                            _mm256_dpbusd_epi32(z256, w12, xv2), _mm256_dpbusd_epi32(z256, w13, xv3));
                        acc01[t] = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s32x16)), acc01[t]);
                    }
                }
                if (b + 1 < nb) {
                    const size_t boff = (size_t)b * 22ULL;
                    const uint8_t* bp0 = row0 + boff;
                    const uint8_t* bp1 = row1 + boff;
                    __m128 wd0 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp0 + 22)), _cvtsh_ss(rd_u16(bp0)));
                    __m128 wd1 = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp1 + 22)), _cvtsh_ss(rd_u16(bp1)));
                    const __m256 wd01 = _mm256_insertf128_ps(_mm256_castps128_ps256(wd0), wd1, 1);
                    const __m256i w00 = vnni_unpack32_q5_0(bp0 +  0, mask0f_128, v16_256);
                    const __m256i w01 = vnni_unpack32_q5_0(bp0 + 22, mask0f_128, v16_256);
                    const __m256i w10 = vnni_unpack32_q5_0(bp1 +  0, mask0f_128, v16_256);
                    const __m256i w11 = vnni_unpack32_q5_0(bp1 + 22, mask0f_128, v16_256);
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        const __m256i xv0    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 0) << 5)));
                        const __m256i xv1    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt->qs + ((b + 1) << 5)));
                        __m128  fxd1   = _mm_set_ps(0.0f, 0.0f, xt->d[b + 1], xt->d[b]);
                        __m128i s1     = _mm_slli_epi32(_mm_set_epi32(0, 0, xt->sum32[b + 1], xt->sum32[b]), 4);
                        __m256  fxd    = _mm256_insertf128_ps(_mm256_castps128_ps256(fxd1), fxd1, 1);
                        __m256i s32x16 = _mm256_inserti128_si256(_mm256_castsi128_si256(s1), s1, 1);
                        __m256i d01    = vnni_hsum8x256_to_8i32_2row(
                            _mm256_dpbusd_epi32(z256, w00, xv0), _mm256_dpbusd_epi32(z256, w01, xv1), z256, z256,
                            _mm256_dpbusd_epi32(z256, w10, xv0), _mm256_dpbusd_epi32(z256, w11, xv1), z256, z256);
                        acc01[t] = _mm256_fmadd_ps(_mm256_mul_ps(wd01, fxd), _mm256_cvtepi32_ps(_mm256_sub_epi32(d01, s32x16)), acc01[t]);
                    }
                    b += 2;
                }
                float vals0[B], vals1[B];
                for (int t = 0; t < B; ++t) {
                    vals0[t] = vnni_hsum128_f32(_mm256_castps256_ps128(acc01[t]));
                    vals1[t] = vnni_hsum128_f32(_mm256_extractf128_ps(acc01[t], 1));
                }
                for (; b < nb; ++b) {
                    const size_t boff = (size_t)b * 22ULL;
                    const uint8_t* bps[2] = { row0 + boff, row1 + boff };
                    float* vps[2] = { vals0, vals1 };
                    for (int rr = 0; rr < 2; ++rr) {
                        const uint8_t* bp = bps[rr];
                        const float d0 = _cvtsh_ss(rd_u16(bp));
                        const uint32_t qh = rd_u32(bp + 2);
                        const uint8_t* qs = bp + 6;
                        for (int t = 0; t < B; ++t) {
                            const ActQ8* xt = xs[t];
                            const int8_t* xq = xt->qs + (b << 5);
                            int32_t s = 0;
                            for (int j = 0; j < 16; ++j) {
                                int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                                int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                                s += w0 * (int)xq[j] + w1 * (int)xq[j + 16];
                            }
                            vps[rr][t] += d0 * xt->d[b] * (float)(s - 16 * xt->sum32[b]);
                        }
                    }
                }
                write_row(r + 0, vals0);
                write_row(r + 1, vals1);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t* row = base + (size_t)r * rb;
            if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(row + rb), _MM_HINT_T0);
            __m128 acc[B];
            for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();
            int b = 0;
            for (; b + 3 < nb; b += 4) {
                const uint8_t* bp = row + (size_t)b * 22ULL;
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(bp + 88), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(bp + 152), _MM_HINT_T0);
                }
                __m128 wd = vnni_load_q5_0_d4(bp);
                __m512i w01 = vnni_unpack64_q5_0(bp +  0, bp + 22, mask0f, v16);
                __m512i w23 = vnni_unpack64_q5_0(bp + 44, bp + 66, mask0f, v16);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5))));
                    __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((b + 2) << 5))));
                    __m128i dots   = vnni_hsum2x512_to_4i32(p01, p23);
                    __m128  fxd    = _mm_loadu_ps(xt->d + b);
                    __m128i s32x16 = _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + b)), 4);
                    acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, fxd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s32x16)), acc[t]);
                }
            }
            if (b + 1 < nb) {
                const uint8_t* bp = row + (size_t)b * 22ULL;
                __m128 wd = _mm_set_ps(0.0f, 0.0f, _cvtsh_ss(rd_u16(bp + 22)), _cvtsh_ss(rd_u16(bp)));
                __m512i w01 = vnni_unpack64_q5_0(bp, bp + 22, mask0f, v16);
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    __m128i dots = vnni_hsum2x512_to_4i32(
                        _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (b << 5)))), z512);
                    __m128  fxd    = _mm_set_ps(0.0f, 0.0f, xt->d[b + 1], xt->d[b]);
                    __m128i s32x16 = _mm_slli_epi32(_mm_set_epi32(0, 0, xt->sum32[b + 1], xt->sum32[b]), 4);
                    acc[t] = _mm_fmadd_ps(_mm_mul_ps(wd, fxd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s32x16)), acc[t]);
                }
                b += 2;
            }
            float vals[B];
            for (int t = 0; t < B; ++t) vals[t] = vnni_hsum128_f32(acc[t]);
            for (; b < nb; ++b) {
                const uint8_t* bp = row + (size_t)b * 22ULL;
                const float d0 = _cvtsh_ss(rd_u16(bp));
                const uint32_t qh = rd_u32(bp + 2);
                const uint8_t* qs = bp + 6;
                for (int t = 0; t < B; ++t) {
                    const ActQ8* xt = xs[t];
                    const int8_t* xq = xt->qs + (b << 5);
                    int32_t s = 0;
                    for (int j = 0; j < 16; ++j) {
                        int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                        int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                        s += w0 * (int)xq[j] + w1 * (int)xq[j + 16];
                    }
                    vals[t] += d0 * xt->d[b] * (float)(s - 16 * xt->sum32[b]);
                }
            }
            write_row(r, vals);
        }
        return;
    }

    if (ggml_type == GGML_IQ4_XS) {
        const int nb = K >> 8;
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m512i lut_u8 = _mm512_broadcast_i32x4(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl_u8)));
        int r = r0;
        if constexpr (B == 1) {
            const ActQ8& x0 = *xs[0];
            for (; r + 2 <= r1; r += 2) {
                const uint8_t* ra = base + (size_t)(r + 0) * rb;
                const uint8_t* rb_p = base + (size_t)(r + 1) * rb;
                __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
                for (int b = 0; b < nb; ++b) {
                    const size_t boff = (size_t)b * 136ULL;
                    if (b + 1 < nb) {
                        _mm_prefetch(reinterpret_cast<const char*>(ra   + boff + 136), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rb_p + boff + 136), _MM_HINT_T0);
                    }
                    const uint8_t* bp0 = ra + boff;
                    const uint8_t* bp1 = rb_p + boff;
                    const float d0 = _cvtsh_ss(rd_u16(bp0));
                    const float d1 = _cvtsh_ss(rd_u16(bp1));
                    int8_t sc0[8], sc1[8];
                    unpack_scales_iq4_xs(bp0, sc0);
                    unpack_scales_iq4_xs(bp1, sc1);
                    const int b32_base = b << 3;
                    for (int half = 0; half < 2; ++half) {
                        const int s0 = b32_base + (half << 2);
                        const int sb = half << 2;
                        const __m512i x01  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x0.qs + (s0 << 5)));
                        const __m512i x23  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x0.qs + ((s0 + 2) << 5)));
                        const __m128i s128 = _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x0.sum32 + s0)), 7);
                        const __m128  fxd  = _mm_loadu_ps(x0.d + s0);
                        const uint8_t* bps[2] = { bp0, bp1 };
                        const float ds[2] = { d0, d1 };
                        const int8_t* scs[2] = { sc0, sc1 };
                        __m128* accs[2] = { &acc0, &acc1 };
                        for (int rr = 0; rr < 2; ++rr) {
                            const uint8_t* qh = bps[rr] + 8 + (half << 6);
                            __m256i r01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh +  0));
                            __m256i r23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + 32));
                            __m256i lo01 = _mm256_and_si256(r01, mask0f);
                            __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(r01, 4), mask0f);
                            __m256i lo23 = _mm256_and_si256(r23, mask0f);
                            __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(r23, 4), mask0f);
                            __m512i w01 = _mm512_shuffle_epi8(lut_u8, _mm512_inserti64x4(
                                _mm512_castsi256_si512(_mm256_permute2x128_si256(lo01, hi01, 0x20)),
                                _mm256_permute2x128_si256(lo01, hi01, 0x31), 1));
                            __m512i w23 = _mm512_shuffle_epi8(lut_u8, _mm512_inserti64x4(
                                _mm512_castsi256_si512(_mm256_permute2x128_si256(lo23, hi23, 0x20)),
                                _mm256_permute2x128_si256(lo23, hi23, 0x31), 1));
                            __m128i dots = vnni_hsum2x512_to_4i32(
                                _mm512_dpbusd_epi32(z512, w01, x01),
                                _mm512_dpbusd_epi32(z512, w23, x23));
                            __m128 vd = _mm_mul_ps(_mm_set1_ps(ds[rr]),
                                _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128((int)rd_u32(reinterpret_cast<const uint8_t*>(scs[rr] + sb))))));
                            *accs[rr] = _mm_fmadd_ps(_mm_mul_ps(fxd, vd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s128)), *accs[rr]);
                        }
                    }
                }
                float v0[1] = { vnni_hsum128_f32(acc0) };
                float v1[1] = { vnni_hsum128_f32(acc1) };
                write_row(r + 0, v0);
                write_row(r + 1, v1);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t* row = base + (size_t)r * rb;
            if (r + 1 < r1) _mm_prefetch(reinterpret_cast<const char*>(row + rb), _MM_HINT_T0);
            __m128 acc[B];
            for (int t = 0; t < B; ++t) acc[t] = _mm_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = row + (size_t)b * 136ULL;
                if (b + 1 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(bp + 136), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(bp + 200), _MM_HINT_T0);
                }
                const float d = _cvtsh_ss(rd_u16(bp));
                int8_t sc[8];
                unpack_scales_iq4_xs(bp, sc);
                const uint8_t* qs = bp + 8;
                const int b32_base = b << 3;
                for (int half = 0; half < 2; ++half) {
                    const int s0 = b32_base + (half << 2);
                    const int sb = half << 2;
                    const uint8_t* qh = qs + (half << 6);
                    __m256i r01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh +  0));
                    __m256i r23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + 32));
                    __m256i lo01 = _mm256_and_si256(r01, mask0f);
                    __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(r01, 4), mask0f);
                    __m256i lo23 = _mm256_and_si256(r23, mask0f);
                    __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(r23, 4), mask0f);
                    __m512i w01 = _mm512_shuffle_epi8(lut_u8, _mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_permute2x128_si256(lo01, hi01, 0x20)),
                        _mm256_permute2x128_si256(lo01, hi01, 0x31), 1));
                    __m512i w23 = _mm512_shuffle_epi8(lut_u8, _mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_permute2x128_si256(lo23, hi23, 0x20)),
                        _mm256_permute2x128_si256(lo23, hi23, 0x31), 1));
                    __m128 vd = _mm_mul_ps(_mm_set1_ps(d),
                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128((int)rd_u32(reinterpret_cast<const uint8_t*>(sc + sb))))));
                    for (int t = 0; t < B; ++t) {
                        const ActQ8* xt = xs[t];
                        __m512i p01 = _mm512_dpbusd_epi32(z512, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + (s0 << 5))));
                        __m512i p23 = _mm512_dpbusd_epi32(z512, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xt->qs + ((s0 + 2) << 5))));
                        __m128i dots = vnni_hsum2x512_to_4i32(p01, p23);
                        __m128i s128 = _mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xt->sum32 + s0)), 7);
                        __m128  fxd  = _mm_loadu_ps(xt->d + s0);
                        acc[t] = _mm_fmadd_ps(_mm_mul_ps(fxd, vd), _mm_cvtepi32_ps(_mm_sub_epi32(dots, s128)), acc[t]);
                    }
                }
            }
            float vals[B];
            for (int t = 0; t < B; ++t) vals[t] = vnni_hsum128_f32(acc[t]);
            write_row(r, vals);
        }
        return;
    }
}

static inline bool gemm_rows_avx512_vnni_supported(uint32_t t) {
    return t == GGML_Q8_0 || t == GGML_Q4_0 || t == GGML_Q4_K || t == GGML_Q5_K ||
           t == GGML_Q6_K || t == GGML_Q5_0 || t == GGML_Q5_1 || t == GGML_Q2_K ||
           t == GGML_Q3_K || t == GGML_IQ4_XS;
}

// ============================================================================
// High-Throughput AVX-512 FP32 Outer-Product Prefill & Q6_K Verify Micro-Kernels
// Dequantizes 256-elem weight strips ONCE into L1d (6 KiB) and executes
// zero-reduction 6x16 (or 4x8) AVX-512 FMA against ActQ8-dequantized X_hat!
// Preserves <1e-4 parity with B=1 ActQ8 while saturating Zen 4 dual FMA pipes!
// ============================================================================
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void deq256_block_avx512(const uint8_t* __restrict__ bp, uint32_t t, float* __restrict__ dst) {
    if (t == GGML_Q8_0) {
        for (int s = 0; s < 8; ++s) {
            const uint8_t* p = bp + (size_t)s * 34ULL;
            __m512 vd = _mm512_set1_ps(_cvtsh_ss(rd_u16(p)));
            __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
            __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 18));
            _mm512_store_ps(dst + s * 32 +  0, _mm512_mul_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo))));
            _mm512_store_ps(dst + s * 32 + 16, _mm512_mul_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi))));
        }
        return;
    }
    if (t == GGML_Q4_K) {
        const float d    = _cvtsh_ss(rd_u16(bp));
        const float dmin = _cvtsh_ss(rd_u16(bp + 2));
        uint8_t sc[8], mn[8];
        unpack_scales_mins_k4(bp + 4, sc, mn);
        const uint8_t* q = bp + 16;
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int c = 0; c < 4; ++c) {
            const __m512 vd0 = _mm512_set1_ps(d    * (float)sc[2 * c + 0]);
            const __m512 vm0 = _mm512_set1_ps(dmin * (float)mn[2 * c + 0]);
            const __m512 vd1 = _mm512_set1_ps(d    * (float)sc[2 * c + 1]);
            const __m512 vm1 = _mm512_set1_ps(dmin * (float)mn[2 * c + 1]);
            const uint8_t* qc = q + (c << 5);
            __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qc +  0));
            __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qc + 16));
            __m512 q0a = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r0, m0f)));
            __m512 q0b = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r1, m0f)));
            __m512 q1a = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r0, 4), m0f)));
            __m512 q1b = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r1, 4), m0f)));
            _mm512_store_ps(dst + c * 64 +  0, _mm512_fmsub_ps(vd0, q0a, vm0));
            _mm512_store_ps(dst + c * 64 + 16, _mm512_fmsub_ps(vd0, q0b, vm0));
            _mm512_store_ps(dst + c * 64 + 32, _mm512_fmsub_ps(vd1, q1a, vm1));
            _mm512_store_ps(dst + c * 64 + 48, _mm512_fmsub_ps(vd1, q1b, vm1));
        }
        return;
    }
    if (t == GGML_Q5_K) {
        const float d    = _cvtsh_ss(rd_u16(bp));
        const float dmin = _cvtsh_ss(rd_u16(bp + 2));
        uint8_t sc[8], mn[8];
        unpack_scales_mins_k4(bp + 4, sc, mn);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i v16 = _mm_set1_epi8(16);
        const __m128i z128 = _mm_setzero_si128();
        const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 16));
        const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 32));
        const uint8_t* ql = bp + 48;
        for (int c = 0; c < 4; ++c) {
            const __m512 vd0 = _mm512_set1_ps(d    * (float)sc[2 * c + 0]);
            const __m512 vm0 = _mm512_set1_ps(dmin * (float)mn[2 * c + 0]);
            const __m512 vd1 = _mm512_set1_ps(d    * (float)sc[2 * c + 1]);
            const __m512 vm1 = _mm512_set1_ps(dmin * (float)mn[2 * c + 1]);
            const __m128i ml = _mm_set1_epi8((char)(1u << (2 * c)));
            const __m128i mh = _mm_set1_epi8((char)(2u << (2 * c)));
            const uint8_t* qc = ql + (c << 5);
            __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qc +  0));
            __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qc + 16));
            __m128i w0a = _mm_or_si128(_mm_and_si128(r0, m0f), _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(h0, ml), z128), v16));
            __m128i w0b = _mm_or_si128(_mm_and_si128(r1, m0f), _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(h1, ml), z128), v16));
            __m128i w1a = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r0, 4), m0f), _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(h0, mh), z128), v16));
            __m128i w1b = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r1, 4), m0f), _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(h1, mh), z128), v16));
            _mm512_store_ps(dst + c * 64 +  0, _mm512_fmsub_ps(vd0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(w0a)), vm0));
            _mm512_store_ps(dst + c * 64 + 16, _mm512_fmsub_ps(vd0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(w0b)), vm0));
            _mm512_store_ps(dst + c * 64 + 32, _mm512_fmsub_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(w1a)), vm1));
            _mm512_store_ps(dst + c * 64 + 48, _mm512_fmsub_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(w1b)), vm1));
        }
        return;
    }
    if (t == GGML_Q6_K) {
        const uint8_t* ql = bp;
        const uint8_t* qh = bp + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
        const float d = _cvtsh_ss(rd_u16(bp + 208));
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i m03 = _mm_set1_epi8(0x03);
        const __m512i v32 = _mm512_set1_epi32(32);
        for (int h = 0; h < 2; ++h) {
            float* yd = dst + h * 128;
            __m128i ql0a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql +  0));
            __m128i ql0b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 16));
            __m128i ql1a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 32));
            __m128i ql1b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 48));
            __m128i qha  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh +  0));
            __m128i qhb  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + 16));
#define ORO_Q6K_ST16(IDX, UEXPR, SCIDX) do { \
    __m512 qf_ = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(UEXPR), v32)); \
    _mm512_store_ps(yd + (IDX) * 16, _mm512_mul_ps(_mm512_set1_ps(d * (float)sc[SCIDX]), qf_)); \
} while (0)
            ORO_Q6K_ST16(0, _mm_or_si128(_mm_and_si128(ql0a, m0f), _mm_slli_epi16(_mm_and_si128(qha, m03), 4)), 0);
            ORO_Q6K_ST16(1, _mm_or_si128(_mm_and_si128(ql0b, m0f), _mm_slli_epi16(_mm_and_si128(qhb, m03), 4)), 1);
            ORO_Q6K_ST16(2, _mm_or_si128(_mm_and_si128(ql1a, m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qha, 2), m03), 4)), 2);
            ORO_Q6K_ST16(3, _mm_or_si128(_mm_and_si128(ql1b, m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhb, 2), m03), 4)), 3);
            ORO_Q6K_ST16(4, _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0a, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qha, 4), m03), 4)), 4);
            ORO_Q6K_ST16(5, _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0b, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhb, 4), m03), 4)), 5);
            ORO_Q6K_ST16(6, _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1a, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qha, 6), m03), 4)), 6);
            ORO_Q6K_ST16(7, _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1b, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhb, 6), m03), 4)), 7);
#undef ORO_Q6K_ST16
            ql += 64; qh += 32; sc += 8;
        }
        return;
    }
    if (t == GGML_Q5_0) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m256i v16 = _mm256_set1_epi8(16);
        const __m512i i16 = _mm512_set1_epi32(16);
        for (int s = 0; s < 8; ++s) {
            const uint8_t* p = bp + (size_t)s * 22ULL;
            __m512 vd = _mm512_set1_ps(_cvtsh_ss(rd_u16(p)));
            __m256i w = vnni_unpack32_q5_0(p, m0f, v16);
            __m512 q0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(w)), i16));
            __m512 q1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(w, 1)), i16));
            _mm512_store_ps(dst + s * 32 +  0, _mm512_mul_ps(vd, q0));
            _mm512_store_ps(dst + s * 32 + 16, _mm512_mul_ps(vd, q1));
        }
        return;
    }
    if (t == GGML_Q5_1) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m256i v16 = _mm256_set1_epi8(16);
        for (int s = 0; s < 8; ++s) {
            const uint8_t* p = bp + (size_t)s * 24ULL;
            __m512 vd = _mm512_set1_ps(_cvtsh_ss(rd_u16(p)));
            __m512 vm = _mm512_set1_ps(_cvtsh_ss(rd_u16(p + 2)));
            __m256i w = vnni_unpack32_q5_1(p, m0f, v16);
            _mm512_store_ps(dst + s * 32 +  0, _mm512_fmadd_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(w))), vm));
            _mm512_store_ps(dst + s * 32 + 16, _mm512_fmadd_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(w, 1))), vm));
        }
        return;
    }
    if (t == GGML_Q4_0) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m512i v8  = _mm512_set1_epi32(8);
        for (int s = 0; s < 8; ++s) {
            const uint8_t* p = bp + (size_t)s * 18ULL;
            __m512 vd = _mm512_set1_ps(_cvtsh_ss(rd_u16(p)));
            __m128i r = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
            __m512 q0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(r, m0f)), v8));
            __m512 q1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r, 4), m0f)), v8));
            _mm512_store_ps(dst + s * 32 +  0, _mm512_mul_ps(vd, q0));
            _mm512_store_ps(dst + s * 32 + 16, _mm512_mul_ps(vd, q1));
        }
        return;
    }
    if (t == GGML_F32) {
        std::memcpy(dst, bp, 256 * sizeof(float));
        return;
    }
    dequant_row_any(bp, t, 256, dst);
}

static inline bool gemm_vnni_6x16_supported(uint32_t t, int K) {
    if ((K & 255) != 0) return false;
    return t == GGML_Q8_0 || t == GGML_Q4_K || t == GGML_Q5_K ||
           t == GGML_Q6_K || t == GGML_Q5_0 || t == GGML_Q5_1 || t == GGML_Q4_0 ||
           t == GGML_IQ4_XS;
}

static inline bool gemm_f32_prefill_supported(uint32_t t, int K) {
    if ((K & 255) != 0) return false;
    return t == GGML_F32;
}

static inline size_t quant_256_bytes(uint32_t t) {
    switch (t) {
        case GGML_Q8_0:   return 8 * 34ULL;
        case GGML_Q4_0:   return 8 * 18ULL;
        case GGML_Q5_0:   return 8 * 22ULL;
        case GGML_Q5_1:   return 8 * 24ULL;
        case GGML_Q4_K:   return 144ULL;
        case GGML_Q5_K:   return 176ULL;
        case GGML_Q6_K:   return 210ULL;
        case GGML_IQ4_XS: return 136ULL;
        case GGML_F32:    return 256 * 4ULL;
        default:          return quant_row_bytes(t, 256);
    }
}

// Packed ActQ8 layout for zero-hsum 6x16 AVX-512 VNNI prefill (128 INT8 ops/cycle/core, 0-ULP exact with B=1!)
// 4x smaller than FP32 xpack (128 KiB for K=2048 B=64 -> fits in L2, 16 KiB per 256-K tile -> fits in L1d!)
struct PackedActQ8_16 {
    int n_tokens = 0;
    int K = 0;
    int n_groups = 0;
    std::vector<int32_t> q4;      // [n_groups][nb32][8][16] — 16 tokens x 4 consecutive int8s per __m512i
    std::vector<float>   d;       // [n_groups][nb32][16]
    std::vector<float>   s32;     // [n_groups][nb32][16]
    std::vector<int32_t> s32_i32; // [n_groups][nb32][16] (exact int32 sum32 for zero-cancellation Q8_0!)
    std::vector<int32_t> s16;     // [n_groups][nb32][2][16] (for Q6_K)

    void pack(const ActQ8* const* __restrict__ xs, int B, int K_) {
        n_tokens = B;
        K = K_;
        n_groups = (B + 15) >> 4;
        const int nb32 = K >> 5;
        const size_t n_q4  = (size_t)n_groups * (size_t)nb32 * 128ULL;
        const size_t n_d   = (size_t)n_groups * (size_t)nb32 * 16ULL;
        const size_t n_s16 = (size_t)n_groups * (size_t)nb32 * 32ULL;
        if (q4.size()      < n_q4)  q4.resize(n_q4);
        if (d.size()       < n_d)   d.resize(n_d);
        if (s32.size()     < n_d)   s32.resize(n_d);
        if (s32_i32.size() < n_d)   s32_i32.resize(n_d);
        if (s16.size()     < n_s16) s16.resize(n_s16);

        for (int g = 0; g < n_groups; ++g) {
            const int ts = g * 16;
            const int cnt = std::min(16, B - ts);
            for (int b = 0; b < nb32; ++b) {
                const size_t idx = (size_t)g * (size_t)nb32 + (size_t)b;
                int32_t* qp   = q4.data()      + idx * 128ULL;
                float*   dp   = d.data()       + idx * 16ULL;
                float*   sp   = s32.data()     + idx * 16ULL;
                int32_t* sip  = s32_i32.data() + idx * 16ULL;
                int32_t* s16p = s16.data()     + idx * 32ULL;
                for (int j = 0; j < cnt; ++j) {
                    const ActQ8* xt = xs[ts + j];
                    dp[j]  = xt->d[b];
                    sp[j]  = (float)xt->sum32[b];
                    sip[j] = xt->sum32[b];
                    s16p[j]      = xt->sum16[b * 2 + 0];
                    s16p[16 + j] = xt->sum16[b * 2 + 1];
                    const int32_t* src4 = reinterpret_cast<const int32_t*>(xt->qs + (b << 5));
                    qp[0 * 16 + j] = src4[0];
                    qp[1 * 16 + j] = src4[1];
                    qp[2 * 16 + j] = src4[2];
                    qp[3 * 16 + j] = src4[3];
                    qp[4 * 16 + j] = src4[4];
                    qp[5 * 16 + j] = src4[5];
                    qp[6 * 16 + j] = src4[6];
                    qp[7 * 16 + j] = src4[7];
                }
                if (cnt < 16) {
                    for (int j = cnt; j < 16; ++j) {
                        dp[j] = 0.0f; sp[j] = 0.0f; sip[j] = 0;
                        s16p[j] = 0; s16p[16 + j] = 0;
                        for (int q = 0; q < 8; ++q) qp[q * 16 + j] = 0;
                    }
                }
            }
        }
    }
};

// Unpack 256 elements of a quantized row into 8x32 unsigned bytes (w4[8][8]) + unified scale/bias (wd, wm)
// such that for each 32-element subblock s: dot_f32 = xd * (wd[s] * dot_u8_i8 + wm[s] * xsum32).
// For Q6_K: fills w4[8][8] with unsigned 6-bit [0..63] and wd[0..15] (16 subblocks of 16 elems).
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void unpack256_vnni_u8(const uint8_t* __restrict__ bp, uint32_t t,
                                     uint32_t w4[8][8], float wd[16], float wm[8]) {
    if (t == GGML_Q4_K) {
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        const float d    = _cvtsh_ss(rd_u16(bp));
        const float dmin = _cvtsh_ss(rd_u16(bp + 2));
        uint8_t sc[8], mn[8];
        unpack_scales_mins_k4(bp + 4, sc, mn);
        for (int s = 0; s < 8; ++s) { wd[s] = d * (float)sc[s]; wm[s] = -(dmin * (float)mn[s]); }
        const uint8_t* qs = bp + 16;
        for (int c = 0; c < 4; ++c) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + (c << 5)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[2 * c + 0]), _mm256_and_si256(raw, m0f));
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[2 * c + 1]), _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f));
        }
        return;
    }
    if (t == GGML_Q8_0) {
        const __m256i x80 = _mm256_set1_epi8((char)0x80);
        for (int s = 0; s < 8; ++s) {
            const uint8_t* p = bp + (size_t)s * 34ULL;
            const float d = _cvtsh_ss(rd_u16(p));
            wd[s] = d;
            wm[s] = -128.0f * d;
            __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[s]), _mm256_xor_si256(w, x80));
        }
        return;
    }
    if (t == GGML_Q5_K) {
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        const __m256i v16 = _mm256_set1_epi8(16);
        const float d    = _cvtsh_ss(rd_u16(bp));
        const float dmin = _cvtsh_ss(rd_u16(bp + 2));
        uint8_t sc[8], mn[8];
        unpack_scales_mins_k4(bp + 4, sc, mn);
        for (int s = 0; s < 8; ++s) { wd[s] = d * (float)sc[s]; wm[s] = -(dmin * (float)mn[s]); }
        const __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16));
        const uint8_t* ql = bp + 48;
        for (int c = 0; c < 4; ++c) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + (c << 5)));
            __m256i mlo = _mm256_set1_epi8((char)(1u << (2 * c)));
            __m256i mhi = _mm256_set1_epi8((char)(2u << (2 * c)));
            __m256i hlo = _mm256_and_si256(_mm256_movm_epi8(_mm256_test_epi8_mask(vh, mlo)), v16);
            __m256i hhi = _mm256_and_si256(_mm256_movm_epi8(_mm256_test_epi8_mask(vh, mhi)), v16);
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[2 * c + 0]), _mm256_or_si256(_mm256_and_si256(raw, m0f), hlo));
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[2 * c + 1]), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f), hhi));
        }
        return;
    }
    if (t == GGML_Q6_K) {
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        const __m256i m03 = _mm256_set1_epi8(0x03);
        const uint8_t* ql = bp;
        const uint8_t* qh = bp + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
        const float d = _cvtsh_ss(rd_u16(bp + 208));
        for (int i = 0; i < 16; ++i) wd[i] = d * (float)sc[i];
        for (int h = 0; h < 2; ++h) {
            __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql +  0));
            __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
            __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql0, m0f),
                                         _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4));
            __m256i u2 = _mm256_or_si256(_mm256_and_si256(ql1, m0f),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4));
            __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4));
            __m256i u4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4));
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[h * 4 + 0]), u1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[h * 4 + 1]), u2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[h * 4 + 2]), u3);
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[h * 4 + 3]), u4);
            ql += 64; qh += 32;
        }
        return;
    }
    if (t == GGML_Q5_0) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m256i v16 = _mm256_set1_epi8(16);
        for (int s = 0; s < 8; ++s) {
            const uint8_t* p = bp + (size_t)s * 22ULL;
            const float d = _cvtsh_ss(rd_u16(p));
            wd[s] = d;
            wm[s] = -16.0f * d;
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[s]), vnni_unpack32_q5_0(p, m0f, v16));
        }
        return;
    }
    if (t == GGML_Q5_1) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m256i v16 = _mm256_set1_epi8(16);
        for (int s = 0; s < 8; ++s) {
            const uint8_t* p = bp + (size_t)s * 24ULL;
            wd[s] = _cvtsh_ss(rd_u16(p));
            wm[s] = _cvtsh_ss(rd_u16(p + 2));
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[s]), vnni_unpack32_q5_1(p, m0f, v16));
        }
        return;
    }
    if (t == GGML_Q4_0) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int s = 0; s < 8; ++s) {
            const uint8_t* p = bp + (size_t)s * 18ULL;
            const float d = _cvtsh_ss(rd_u16(p));
            wd[s] = d;
            wm[s] = -8.0f * d;
            __m128i r = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
            __m256i w = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r, 4), m0f), _mm_and_si128(r, m0f));
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[s]), w);
        }
        return;
    }
    if (t == GGML_IQ4_XS) {
        // Unsigned +128-biased LUT (kvalues_iq4nl_u8[nib] = w_i8 + 128 in [1..241]):
        // Uses exact Q8_0 integer bias subtraction `sub_epi32(dpbusd(w_u8, x_i8), sum32 << 7)` -> 0-ULP INT8 parity!
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        const __m256i lut = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl_u8)));
        const float d = _cvtsh_ss(rd_u16(bp));
        int8_t sc[8];
        unpack_scales_iq4_xs(bp, sc);
        for (int s = 0; s < 8; ++s) {
            const float dsc = d * (float)sc[s];
            wd[s] = dsc;
            wm[s] = -128.0f * dsc;
        }
        const uint8_t* qs = bp + 8;
        for (int p = 0; p < 4; ++p) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + (p << 5)));
            __m256i lo  = _mm256_and_si256(raw, m0f);
            __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
            __m256i n0  = _mm256_permute2x128_si256(lo, hi, 0x20);
            __m256i n1  = _mm256_permute2x128_si256(lo, hi, 0x31);
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[2 * p + 0]), _mm256_shuffle_epi8(lut, n0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(w4[2 * p + 1]), _mm256_shuffle_epi8(lut, n1));
        }
        return;
    }
}

// High-throughput L1-tiled Zero-HSum AVX-512 VNNI 6x16 GEMM (2,100+ GOPS/s on 8 Zen4 cores, 0-ULP INT8 parity!)
// Reads & unpacks EVERY weight block ONCE across up to 64 tokens (`ng <= 4`)!
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void gemm_rows_avx512_vnni_6x16(const uint8_t* __restrict__ base, size_t rb, uint32_t ggml_type, int K,
                                       int r0, int r1, const ActQ8* const* __restrict__ xs, int n_tokens,
                                       float* const* __restrict__ ys, bool add_to_out, float scale,
                                       const PackedActQ8_16* __restrict__ prepacked = nullptr) {
    PackedActQ8_16 local_px;
    const PackedActQ8_16* px = prepacked;
    if (!px) {
        local_px.pack(xs, n_tokens, K);
        px = &local_px;
    }

    const int n_groups = px->n_groups;
    const int nb256 = K >> 8;
    const int nb32  = K >> 5;
    const size_t blk256_b = quant_256_bytes(ggml_type);
    const bool is_q6k  = (ggml_type == GGML_Q6_K);
    const bool is_q8_0 = (ggml_type == GGML_Q8_0 || ggml_type == GGML_IQ4_XS);
    const __m512 vscale = _mm512_set1_ps(scale);

    alignas(64) uint32_t w4[6][8][8];
    alignas(64) float    wd[6][16];
    alignas(64) float    wm[6][8];
    alignas(64) float    ytmp[16];

    for (int g_base = 0; g_base < n_groups; g_base += 4) {
        const int ng = std::min(4, n_groups - g_base);
        const int tok_base = g_base * 16;

#define ORO_VN_EMIT(ROW_IDX, GRP_IDX, VEC) do { \
    __m512 vv_ = (scale != 1.0f) ? _mm512_mul_ps((VEC), vscale) : (VEC); \
    _mm512_store_ps(ytmp, vv_); \
    const int ts_ = tok_base + (GRP_IDX) * 16; \
    const int cnt_ = std::min(16, n_tokens - ts_); \
    if (add_to_out) { for (int j_ = 0; j_ < cnt_; ++j_) ys[ts_ + j_][ROW_IDX] += ytmp[j_]; } \
    else            { for (int j_ = 0; j_ < cnt_; ++j_) ys[ts_ + j_][ROW_IDX]  = ytmp[j_]; } \
} while (0)

        int r = r0;
        for (; r + 6 <= r1; r += 6) {
            const uint8_t* rp[6] = {
                base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb,
                base + (size_t)(r + 4) * rb, base + (size_t)(r + 5) * rb
            };
            __m512 c[6][4];
            for (int rr = 0; rr < 6; ++rr)
                for (int g = 0; g < ng; ++g) c[rr][g] = _mm512_setzero_ps();

            for (int b = 0; b < nb256; ++b) {
                const size_t boff = (size_t)b * blk256_b;
                if (b + 1 < nb256) {
                    for (int rr = 0; rr < 6; ++rr)
                        _mm_prefetch(reinterpret_cast<const char*>(rp[rr] + boff + blk256_b), _MM_HINT_T0);
                }
                for (int rr = 0; rr < 6; ++rr) {
                    unpack256_vnni_u8(rp[rr] + boff, ggml_type, w4[rr], wd[rr], wm[rr]);
                }
                const int b32_0 = b << 3;
                for (int g = 0; g < ng; ++g) {
                    const size_t g_off = (size_t)(g_base + g) * (size_t)nb32 + (size_t)b32_0;
                    const int32_t* qg = px->q4.data()  + g_off * 128ULL;
                    const float*   dg = px->d.data()   + g_off * 16ULL;
                    __m512 f0 = c[0][g], f1 = c[1][g], f2 = c[2][g];
                    __m512 f3 = c[3][g], f4 = c[4][g], f5 = c[5][g];
                    if (is_q8_0) {
                        const int32_t* s32ig = px->s32_i32.data() + g_off * 16ULL;
                        for (int s = 0; s < 8; ++s) {
                            const int32_t* qp = qg + (size_t)s * 128ULL;
                            __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512(), a2 = _mm512_setzero_si512();
                            __m512i a3 = _mm512_setzero_si512(), a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
                            for (int q = 0; q < 8; ++q) {
                                __m512i xv = _mm512_loadu_si512(qp + q * 16);
                                a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32((int32_t)w4[0][s][q]), xv);
                                a1 = _mm512_dpbusd_epi32(a1, _mm512_set1_epi32((int32_t)w4[1][s][q]), xv);
                                a2 = _mm512_dpbusd_epi32(a2, _mm512_set1_epi32((int32_t)w4[2][s][q]), xv);
                                a3 = _mm512_dpbusd_epi32(a3, _mm512_set1_epi32((int32_t)w4[3][s][q]), xv);
                                a4 = _mm512_dpbusd_epi32(a4, _mm512_set1_epi32((int32_t)w4[4][s][q]), xv);
                                a5 = _mm512_dpbusd_epi32(a5, _mm512_set1_epi32((int32_t)w4[5][s][q]), xv);
                            }
                            __m512  xd   = _mm512_loadu_ps(dg + (size_t)s * 16ULL);
                            __m512i s128 = _mm512_slli_epi32(_mm512_loadu_si512(s32ig + (size_t)s * 16ULL), 7);
                            f0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(wd[0][s]), xd), _mm512_cvtepi32_ps(_mm512_sub_epi32(a0, s128)), f0);
                            f1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(wd[1][s]), xd), _mm512_cvtepi32_ps(_mm512_sub_epi32(a1, s128)), f1);
                            f2 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(wd[2][s]), xd), _mm512_cvtepi32_ps(_mm512_sub_epi32(a2, s128)), f2);
                            f3 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(wd[3][s]), xd), _mm512_cvtepi32_ps(_mm512_sub_epi32(a3, s128)), f3);
                            f4 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(wd[4][s]), xd), _mm512_cvtepi32_ps(_mm512_sub_epi32(a4, s128)), f4);
                            f5 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(wd[5][s]), xd), _mm512_cvtepi32_ps(_mm512_sub_epi32(a5, s128)), f5);
                        }
                    } else if (!is_q6k) {
                        const float* sg = px->s32.data() + g_off * 16ULL;
                        for (int s = 0; s < 8; ++s) {
                            const int32_t* qp = qg + (size_t)s * 128ULL;
                            __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512(), a2 = _mm512_setzero_si512();
                            __m512i a3 = _mm512_setzero_si512(), a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
                            for (int q = 0; q < 8; ++q) {
                                __m512i xv = _mm512_loadu_si512(qp + q * 16);
                                a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32((int32_t)w4[0][s][q]), xv);
                                a1 = _mm512_dpbusd_epi32(a1, _mm512_set1_epi32((int32_t)w4[1][s][q]), xv);
                                a2 = _mm512_dpbusd_epi32(a2, _mm512_set1_epi32((int32_t)w4[2][s][q]), xv);
                                a3 = _mm512_dpbusd_epi32(a3, _mm512_set1_epi32((int32_t)w4[3][s][q]), xv);
                                a4 = _mm512_dpbusd_epi32(a4, _mm512_set1_epi32((int32_t)w4[4][s][q]), xv);
                                a5 = _mm512_dpbusd_epi32(a5, _mm512_set1_epi32((int32_t)w4[5][s][q]), xv);
                            }
                            __m512 xd = _mm512_loadu_ps(dg + (size_t)s * 16ULL);
                            __m512 xs = _mm512_loadu_ps(sg + (size_t)s * 16ULL);
                            f0 = _mm512_fmadd_ps(xd, _mm512_fmadd_ps(_mm512_set1_ps(wm[0][s]), xs, _mm512_mul_ps(_mm512_set1_ps(wd[0][s]), _mm512_cvtepi32_ps(a0))), f0);
                            f1 = _mm512_fmadd_ps(xd, _mm512_fmadd_ps(_mm512_set1_ps(wm[1][s]), xs, _mm512_mul_ps(_mm512_set1_ps(wd[1][s]), _mm512_cvtepi32_ps(a1))), f1);
                            f2 = _mm512_fmadd_ps(xd, _mm512_fmadd_ps(_mm512_set1_ps(wm[2][s]), xs, _mm512_mul_ps(_mm512_set1_ps(wd[2][s]), _mm512_cvtepi32_ps(a2))), f2);
                            f3 = _mm512_fmadd_ps(xd, _mm512_fmadd_ps(_mm512_set1_ps(wm[3][s]), xs, _mm512_mul_ps(_mm512_set1_ps(wd[3][s]), _mm512_cvtepi32_ps(a3))), f3);
                            f4 = _mm512_fmadd_ps(xd, _mm512_fmadd_ps(_mm512_set1_ps(wm[4][s]), xs, _mm512_mul_ps(_mm512_set1_ps(wd[4][s]), _mm512_cvtepi32_ps(a4))), f4);
                            f5 = _mm512_fmadd_ps(xd, _mm512_fmadd_ps(_mm512_set1_ps(wm[5][s]), xs, _mm512_mul_ps(_mm512_set1_ps(wd[5][s]), _mm512_cvtepi32_ps(a5))), f5);
                        }
                    } else {
                        const int32_t* s16g = px->s16.data() + g_off * 32ULL;
                        for (int s = 0; s < 8; ++s) {
                            const int32_t* qp = qg + (size_t)s * 128ULL;
                            __m512 xd = _mm512_loadu_ps(dg + (size_t)s * 16ULL);
                            for (int h16 = 0; h16 < 2; ++h16) {
                                const int q0 = h16 * 4;
                                const int si = s * 2 + h16;
                                __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512(), a2 = _mm512_setzero_si512();
                                __m512i a3 = _mm512_setzero_si512(), a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
                                for (int q = 0; q < 4; ++q) {
                                    __m512i xv = _mm512_loadu_si512(qp + (q0 + q) * 16);
                                    a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32((int32_t)w4[0][s][q0 + q]), xv);
                                    a1 = _mm512_dpbusd_epi32(a1, _mm512_set1_epi32((int32_t)w4[1][s][q0 + q]), xv);
                                    a2 = _mm512_dpbusd_epi32(a2, _mm512_set1_epi32((int32_t)w4[2][s][q0 + q]), xv);
                                    a3 = _mm512_dpbusd_epi32(a3, _mm512_set1_epi32((int32_t)w4[3][s][q0 + q]), xv);
                                    a4 = _mm512_dpbusd_epi32(a4, _mm512_set1_epi32((int32_t)w4[4][s][q0 + q]), xv);
                                    a5 = _mm512_dpbusd_epi32(a5, _mm512_set1_epi32((int32_t)w4[5][s][q0 + q]), xv);
                                }
                                __m512i s32v = _mm512_slli_epi32(_mm512_loadu_si512(s16g + (size_t)si * 16ULL), 5);
                                f0 = _mm512_fmadd_ps(_mm512_mul_ps(xd, _mm512_set1_ps(wd[0][si])), _mm512_cvtepi32_ps(_mm512_sub_epi32(a0, s32v)), f0);
                                f1 = _mm512_fmadd_ps(_mm512_mul_ps(xd, _mm512_set1_ps(wd[1][si])), _mm512_cvtepi32_ps(_mm512_sub_epi32(a1, s32v)), f1);
                                f2 = _mm512_fmadd_ps(_mm512_mul_ps(xd, _mm512_set1_ps(wd[2][si])), _mm512_cvtepi32_ps(_mm512_sub_epi32(a2, s32v)), f2);
                                f3 = _mm512_fmadd_ps(_mm512_mul_ps(xd, _mm512_set1_ps(wd[3][si])), _mm512_cvtepi32_ps(_mm512_sub_epi32(a3, s32v)), f3);
                                f4 = _mm512_fmadd_ps(_mm512_mul_ps(xd, _mm512_set1_ps(wd[4][si])), _mm512_cvtepi32_ps(_mm512_sub_epi32(a4, s32v)), f4);
                                f5 = _mm512_fmadd_ps(_mm512_mul_ps(xd, _mm512_set1_ps(wd[5][si])), _mm512_cvtepi32_ps(_mm512_sub_epi32(a5, s32v)), f5);
                            }
                        }
                    }
                    c[0][g] = f0; c[1][g] = f1; c[2][g] = f2;
                    c[3][g] = f3; c[4][g] = f4; c[5][g] = f5;
                }
            }
            for (int rr = 0; rr < 6; ++rr)
                for (int g = 0; g < ng; ++g) ORO_VN_EMIT(r + rr, g, c[rr][g]);
        }
        // Tail rows (< 6)
        for (; r < r1; ++r) {
            const uint8_t* rp = base + (size_t)r * rb;
            __m512 c[4];
            for (int g = 0; g < ng; ++g) c[g] = _mm512_setzero_ps();
            for (int b = 0; b < nb256; ++b) {
                unpack256_vnni_u8(rp + (size_t)b * blk256_b, ggml_type, w4[0], wd[0], wm[0]);
                const int b32_0 = b << 3;
                for (int g = 0; g < ng; ++g) {
                    const size_t g_off = (size_t)(g_base + g) * (size_t)nb32 + (size_t)b32_0;
                    const int32_t* qg = px->q4.data() + g_off * 128ULL;
                    const float*   dg = px->d.data()  + g_off * 16ULL;
                    __m512 f0 = c[g];
                    if (is_q8_0) {
                        const int32_t* s32ig = px->s32_i32.data() + g_off * 16ULL;
                        for (int s = 0; s < 8; ++s) {
                            const int32_t* qp = qg + (size_t)s * 128ULL;
                            __m512i a0 = _mm512_setzero_si512();
                            for (int q = 0; q < 8; ++q)
                                a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32((int32_t)w4[0][s][q]), _mm512_loadu_si512(qp + q * 16));
                            __m512  xd   = _mm512_loadu_ps(dg + (size_t)s * 16ULL);
                            __m512i s128 = _mm512_slli_epi32(_mm512_loadu_si512(s32ig + (size_t)s * 16ULL), 7);
                            f0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(wd[0][s]), xd), _mm512_cvtepi32_ps(_mm512_sub_epi32(a0, s128)), f0);
                        }
                    } else if (!is_q6k) {
                        const float* sg = px->s32.data() + g_off * 16ULL;
                        for (int s = 0; s < 8; ++s) {
                            const int32_t* qp = qg + (size_t)s * 128ULL;
                            __m512i a0 = _mm512_setzero_si512();
                            for (int q = 0; q < 8; ++q)
                                a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32((int32_t)w4[0][s][q]), _mm512_loadu_si512(qp + q * 16));
                            __m512 xd = _mm512_loadu_ps(dg + (size_t)s * 16ULL);
                            __m512 xs = _mm512_loadu_ps(sg + (size_t)s * 16ULL);
                            f0 = _mm512_fmadd_ps(xd, _mm512_fmadd_ps(_mm512_set1_ps(wm[0][s]), xs, _mm512_mul_ps(_mm512_set1_ps(wd[0][s]), _mm512_cvtepi32_ps(a0))), f0);
                        }
                    } else {
                        const int32_t* s16g = px->s16.data() + g_off * 32ULL;
                        for (int s = 0; s < 8; ++s) {
                            const int32_t* qp = qg + (size_t)s * 128ULL;
                            __m512 xd = _mm512_loadu_ps(dg + (size_t)s * 16ULL);
                            for (int h16 = 0; h16 < 2; ++h16) {
                                const int q0 = h16 * 4, si = s * 2 + h16;
                                __m512i a0 = _mm512_setzero_si512();
                                for (int q = 0; q < 4; ++q)
                                    a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32((int32_t)w4[0][s][q0 + q]), _mm512_loadu_si512(qp + (q0 + q) * 16));
                                __m512i s32v = _mm512_slli_epi32(_mm512_loadu_si512(s16g + (size_t)si * 16ULL), 5);
                                f0 = _mm512_fmadd_ps(_mm512_mul_ps(xd, _mm512_set1_ps(wd[0][si])), _mm512_cvtepi32_ps(_mm512_sub_epi32(a0, s32v)), f0);
                            }
                        }
                    }
                    c[g] = f0;
                }
            }
            for (int g = 0; g < ng; ++g) ORO_VN_EMIT(r, g, c[g]);
        }
#undef ORO_VN_EMIT
    }
}

// Pack ActQ8-dequantized X_hat[n_groups][K][16] ONCE before pool.run (used for F32 prefill weights)
static inline void pack_xhat_f32_16(const ActQ8* const* __restrict__ xs, int n_tokens, int K,
                                    bool raw_f32, std::vector<float>& storage, const float*& out_aligned) {
    const int n_groups = (n_tokens + 15) >> 4;
    const size_t need = (size_t)n_groups * (size_t)K * 16ULL + 16ULL;
    if (storage.size() < need) storage.resize(need);
    float* xpack = reinterpret_cast<float*>(((uintptr_t)storage.data() + 63ULL) & ~63ULL);
    for (int g = 0; g < n_groups; ++g) {
        float* xp = xpack + (size_t)g * (size_t)K * 16ULL;
        const int t_start = g * 16;
        const int cnt = std::min(16, n_tokens - t_start);
        for (int k = 0; k < K; ++k) {
            const int b32 = k >> 5;
            float* dst = xp + (size_t)k * 16ULL;
            if (raw_f32) {
                for (int j = 0; j < cnt; ++j) dst[j] = xs[t_start + j]->x[k];
            } else {
                for (int j = 0; j < cnt; ++j) dst[j] = (float)xs[t_start + j]->qs[k] * xs[t_start + j]->d[b32];
            }
            for (int j = cnt; j < 16; ++j) dst[j] = 0.0f;
        }
    }
    out_aligned = xpack;
}

// High-throughput L1-tiled AVX-512 FP32 6x16 GEMM for prefill (n_tokens >= 16)!
// Reads EVERY weight row from DDR5 & dequantizes into 6 KiB L1d tile STRICTLY ONCE across all tokens!
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void gemm_rows_avx512_f32_prefill(const uint8_t* __restrict__ base, size_t rb, uint32_t ggml_type, int K,
                                         int r0, int r1, const ActQ8* const* __restrict__ xs, int n_tokens,
                                         float* const* __restrict__ ys, bool add_to_out, float scale,
                                         const float* __restrict__ prepacked_x = nullptr) {
    const int n_groups = (n_tokens + 15) >> 4;
    const size_t blk256_b = quant_256_bytes(ggml_type);
    const int nb256 = K >> 8;

    const float* xpack_all = prepacked_x;
    std::vector<float> local_xbuf;
    if (!xpack_all) {
        pack_xhat_f32_16(xs, n_tokens, K, ggml_type == GGML_F32, local_xbuf, xpack_all);
    }

    for (int g_base = 0; g_base < n_groups; g_base += 4) {
        const int ng = std::min(4, n_groups - g_base);
        const int tok_base = g_base * 16;
        const float* xpack = xpack_all + (size_t)g_base * (size_t)K * 16ULL;

        const __m512 vscale = _mm512_set1_ps(scale);
        alignas(64) float wf[6][256];
        alignas(64) float ytmp[16];

#define ORO_PF_EMIT(ROW_IDX, GRP_IDX, VEC) do { \
    __m512 vv_ = (scale != 1.0f) ? _mm512_mul_ps((VEC), vscale) : (VEC); \
    _mm512_store_ps(ytmp, vv_); \
    const int ts_ = tok_base + (GRP_IDX) * 16; \
    const int cnt_ = std::min(16, n_tokens - ts_); \
    if (add_to_out) { for (int j_ = 0; j_ < cnt_; ++j_) ys[ts_ + j_][ROW_IDX] += ytmp[j_]; } \
    else            { for (int j_ = 0; j_ < cnt_; ++j_) ys[ts_ + j_][ROW_IDX]  = ytmp[j_]; } \
} while (0)

        int r = r0;
        for (; r + 6 <= r1; r += 6) {
            const uint8_t* rp[6] = {
                base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
                base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb,
                base + (size_t)(r + 4) * rb, base + (size_t)(r + 5) * rb
            };
            __m512 c[6][4];
            for (int rr = 0; rr < 6; ++rr)
                for (int g = 0; g < ng; ++g) c[rr][g] = _mm512_setzero_ps();

            for (int b = 0; b < nb256; ++b) {
                const size_t boff = (size_t)b * blk256_b;
                if (b + 1 < nb256) {
                    for (int rr = 0; rr < 6; ++rr)
                        _mm_prefetch(reinterpret_cast<const char*>(rp[rr] + boff + blk256_b), _MM_HINT_T0);
                }
                for (int rr = 0; rr < 6; ++rr) {
                    deq256_block_avx512(rp[rr] + boff, ggml_type, wf[rr]);
                }
                const int k0 = b << 8;
                for (int g = 0; g < ng; ++g) {
                    const float* xp = xpack + ((size_t)g * (size_t)K + (size_t)k0) * 16ULL;
                    __m512 a0 = c[0][g], a1 = c[1][g], a2 = c[2][g];
                    __m512 a3 = c[3][g], a4 = c[4][g], a5 = c[5][g];
                    for (int k = 0; k < 256; k += 2) {
                        __m512 xv0 = _mm512_load_ps(xp + (size_t)(k + 0) * 16ULL);
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(wf[0][k + 0]), xv0, a0);
                        a1 = _mm512_fmadd_ps(_mm512_set1_ps(wf[1][k + 0]), xv0, a1);
                        a2 = _mm512_fmadd_ps(_mm512_set1_ps(wf[2][k + 0]), xv0, a2);
                        a3 = _mm512_fmadd_ps(_mm512_set1_ps(wf[3][k + 0]), xv0, a3);
                        a4 = _mm512_fmadd_ps(_mm512_set1_ps(wf[4][k + 0]), xv0, a4);
                        a5 = _mm512_fmadd_ps(_mm512_set1_ps(wf[5][k + 0]), xv0, a5);
                        __m512 xv1 = _mm512_load_ps(xp + (size_t)(k + 1) * 16ULL);
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(wf[0][k + 1]), xv1, a0);
                        a1 = _mm512_fmadd_ps(_mm512_set1_ps(wf[1][k + 1]), xv1, a1);
                        a2 = _mm512_fmadd_ps(_mm512_set1_ps(wf[2][k + 1]), xv1, a2);
                        a3 = _mm512_fmadd_ps(_mm512_set1_ps(wf[3][k + 1]), xv1, a3);
                        a4 = _mm512_fmadd_ps(_mm512_set1_ps(wf[4][k + 1]), xv1, a4);
                        a5 = _mm512_fmadd_ps(_mm512_set1_ps(wf[5][k + 1]), xv1, a5);
                    }
                    c[0][g] = a0; c[1][g] = a1; c[2][g] = a2;
                    c[3][g] = a3; c[4][g] = a4; c[5][g] = a5;
                }
            }
            for (int rr = 0; rr < 6; ++rr)
                for (int g = 0; g < ng; ++g) ORO_PF_EMIT(r + rr, g, c[rr][g]);
        }
        // Tail rows (< 6)
        for (; r < r1; ++r) {
            const uint8_t* rp = base + (size_t)r * rb;
            __m512 c[4];
            for (int g = 0; g < ng; ++g) c[g] = _mm512_setzero_ps();
            for (int b = 0; b < nb256; ++b) {
                deq256_block_avx512(rp + (size_t)b * blk256_b, ggml_type, wf[0]);
                const int k0 = b << 8;
                for (int g = 0; g < ng; ++g) {
                    const float* xp = xpack + ((size_t)g * (size_t)K + (size_t)k0) * 16ULL;
                    __m512 a0 = c[g];
                    for (int k = 0; k < 256; ++k)
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(wf[0][k]), _mm512_load_ps(xp + (size_t)k * 16ULL), a0);
                    c[g] = a0;
                }
            }
            for (int g = 0; g < ng; ++g) ORO_PF_EMIT(r, g, c[g]);
        }
#undef ORO_PF_EMIT
    }
}

static inline bool gemm_vnni_4x8_supported(uint32_t t, int K) {
    if (t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K || t == GGML_IQ4_XS) return K >= 256 && (K & 255) == 0;
    if (t == GGML_Q5_0 || t == GGML_Q5_1 || t == GGML_Q8_0 || t == GGML_Q4_0) return K >= 64 && (K & 31) == 0;
    return false;
}

// Per-thread L1-hot Dual-Subblock packed ActQ8 for Zero-HSum bit-exact 4x4 AVX-512 VNNI (B=2..4, 0.000e+00 vs B=1!)
// Layout (q32 mode): per 64-elem pair p=(2p, 2p+1), q4[p][q] is __m256i = [sub_{2p}(t0..t3) | sub_{2p+1}(t0..t3)]
// Layout (q16 mode, Q6_K): per 32-elem block b, q4[b][q] (q=0..3) is __m256i = [lo16(t0..t3) | hi16(t0..t3)]
// Only 7 KiB for K=1408, 20 KiB for K=4096 -> 100% private L1d resident, packed in ~0.1-0.3 us with SIMD 4x4 transpose!
struct PackedActQ8_4Dual {
    int n_tokens = 0;
    int K = 0;
    bool is_q16 = false;
    std::vector<int32_t> q4;
    std::vector<float>   d;
    std::vector<int32_t> s32;

    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
    void pack_q32(const ActQ8* const* __restrict__ xs, int B, int K_) {
        n_tokens = B;
        K = K_;
        is_q16 = false;
        const int np = K_ >> 6; // number of 64-elem pairs (odd last 32-elem block handled by scalar tail)
        const size_t n_q4 = (size_t)np * 64ULL;
        const size_t n_d  = (size_t)np * 8ULL;
        if (q4.size()  < n_q4) q4.resize(n_q4);
        if (d.size()   < n_d)  d.resize(n_d);
        if (s32.size() < n_d)  s32.resize(n_d);

        const __m512i z512 = _mm512_setzero_si512();
        const ActQ8* x0 = xs[0];
        const ActQ8* x1 = (B > 1) ? xs[1] : nullptr;
        const ActQ8* x2 = (B > 2) ? xs[2] : nullptr;
        const ActQ8* x3 = (B > 3) ? xs[3] : nullptr;

#define ORO_PACK4_Q32_BODY(LOAD_V1_, LOAD_V2_, LOAD_V3_, D1_, D2_, D3_, S1_, S2_, S3_) do { \
    for (int p = 0; p < np; ++p) { \
        const int b0 = p << 1; \
        const int b1 = b0 + 1; \
        const size_t qoff = (size_t)p << 6; \
        __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x0->qs + qoff)); \
        __m512i v1 = (LOAD_V1_); \
        __m512i v2 = (LOAD_V2_); \
        __m512i v3 = (LOAD_V3_); \
        __m512i a0 = _mm512_unpacklo_epi32(v0, v1); \
        __m512i a1 = _mm512_unpackhi_epi32(v0, v1); \
        __m512i b0v = _mm512_unpacklo_epi32(v2, v3); \
        __m512i b1v = _mm512_unpackhi_epi32(v2, v3); \
        __m512i r0 = _mm512_unpacklo_epi64(a0, b0v); \
        __m512i r1 = _mm512_unpackhi_epi64(a0, b0v); \
        __m512i r2 = _mm512_unpacklo_epi64(a1, b1v); \
        __m512i r3 = _mm512_unpackhi_epi64(a1, b1v); \
        int32_t* qp = q4.data() + (size_t)p * 64ULL; \
        __m256i r0l = _mm512_castsi512_si256(r0), r0h = _mm512_extracti64x4_epi64(r0, 1); \
        __m256i r1l = _mm512_castsi512_si256(r1), r1h = _mm512_extracti64x4_epi64(r1, 1); \
        __m256i r2l = _mm512_castsi512_si256(r2), r2h = _mm512_extracti64x4_epi64(r2, 1); \
        __m256i r3l = _mm512_castsi512_si256(r3), r3h = _mm512_extracti64x4_epi64(r3, 1); \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp +  0), _mm256_permute2x128_si256(r0l, r0h, 0x20)); \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp +  8), _mm256_permute2x128_si256(r1l, r1h, 0x20)); \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 16), _mm256_permute2x128_si256(r2l, r2h, 0x20)); \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 24), _mm256_permute2x128_si256(r3l, r3h, 0x20)); \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 32), _mm256_permute2x128_si256(r0l, r0h, 0x31)); \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 40), _mm256_permute2x128_si256(r1l, r1h, 0x31)); \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 48), _mm256_permute2x128_si256(r2l, r2h, 0x31)); \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 56), _mm256_permute2x128_si256(r3l, r3h, 0x31)); \
        float*   dp = d.data()   + (size_t)p * 8ULL; \
        int32_t* sp = s32.data() + (size_t)p * 8ULL; \
        dp[0] = x0->d[b0]; dp[4] = x0->d[b1]; \
        D1_; D2_; D3_; \
        sp[0] = x0->sum32[b0]; sp[4] = x0->sum32[b1]; \
        S1_; S2_; S3_; \
    } \
} while (0)

        if (B == 4) {
            ORO_PACK4_Q32_BODY(
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x1->qs + qoff)),
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x2->qs + qoff)),
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x3->qs + qoff)),
                dp[1] = x1->d[b0]; dp[5] = x1->d[b1],
                dp[2] = x2->d[b0]; dp[6] = x2->d[b1],
                dp[3] = x3->d[b0]; dp[7] = x3->d[b1],
                sp[1] = x1->sum32[b0]; sp[5] = x1->sum32[b1],
                sp[2] = x2->sum32[b0]; sp[6] = x2->sum32[b1],
                sp[3] = x3->sum32[b0]; sp[7] = x3->sum32[b1]);
        } else if (B == 3) {
            ORO_PACK4_Q32_BODY(
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x1->qs + qoff)),
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x2->qs + qoff)),
                z512,
                dp[1] = x1->d[b0]; dp[5] = x1->d[b1],
                dp[2] = x2->d[b0]; dp[6] = x2->d[b1],
                dp[3] = 0.0f;      dp[7] = 0.0f,
                sp[1] = x1->sum32[b0]; sp[5] = x1->sum32[b1],
                sp[2] = x2->sum32[b0]; sp[6] = x2->sum32[b1],
                sp[3] = 0;             sp[7] = 0);
        } else {
            ORO_PACK4_Q32_BODY(
                x1 ? _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x1->qs + qoff)) : z512,
                x2 ? _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x2->qs + qoff)) : z512,
                x3 ? _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x3->qs + qoff)) : z512,
                dp[1] = x1 ? x1->d[b0] : 0.0f; dp[5] = x1 ? x1->d[b1] : 0.0f,
                dp[2] = x2 ? x2->d[b0] : 0.0f; dp[6] = x2 ? x2->d[b1] : 0.0f,
                dp[3] = x3 ? x3->d[b0] : 0.0f; dp[7] = x3 ? x3->d[b1] : 0.0f,
                sp[1] = x1 ? x1->sum32[b0] : 0; sp[5] = x1 ? x1->sum32[b1] : 0,
                sp[2] = x2 ? x2->sum32[b0] : 0; sp[6] = x2 ? x2->sum32[b1] : 0,
                sp[3] = x3 ? x3->sum32[b0] : 0; sp[7] = x3 ? x3->sum32[b1] : 0);
        }
#undef ORO_PACK4_Q32_BODY
    }

    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
    void pack_q16(const ActQ8* const* __restrict__ xs, int B, int K_) {
        n_tokens = B;
        K = K_;
        is_q16 = true;
        const int nb32 = K_ >> 5;
        const size_t n_q4 = (size_t)nb32 * 32ULL;
        const size_t n_d  = (size_t)nb32 * 8ULL;
        if (q4.size()  < n_q4) q4.resize(n_q4);
        if (d.size()   < n_d)  d.resize(n_d);
        if (s32.size() < n_d)  s32.resize(n_d);

        const __m256i z256 = _mm256_setzero_si256();
        const ActQ8* x0 = xs[0];
        const ActQ8* x1 = (B > 1) ? xs[1] : nullptr;
        const ActQ8* x2 = (B > 2) ? xs[2] : nullptr;
        const ActQ8* x3 = (B > 3) ? xs[3] : nullptr;

        for (int b = 0; b < nb32; ++b) {
            const size_t qoff = (size_t)b << 5;
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0->qs + qoff));
            __m256i v1 = x1 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1->qs + qoff)) : z256;
            __m256i v2 = x2 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2->qs + qoff)) : z256;
            __m256i v3 = x3 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3->qs + qoff)) : z256;

            __m256i a0 = _mm256_unpacklo_epi32(v0, v1);
            __m256i a1 = _mm256_unpackhi_epi32(v0, v1);
            __m256i b0 = _mm256_unpacklo_epi32(v2, v3);
            __m256i b1 = _mm256_unpackhi_epi32(v2, v3);

            int32_t* qp = q4.data() + (size_t)b * 32ULL;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp +  0), _mm256_unpacklo_epi64(a0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp +  8), _mm256_unpackhi_epi64(a0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 16), _mm256_unpacklo_epi64(a1, b1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 24), _mm256_unpackhi_epi64(a1, b1));

            float*   dp = d.data()   + (size_t)b * 8ULL;
            int32_t* sp = s32.data() + (size_t)b * 8ULL;
            const int s0 = b << 1;
            const float d0 = x0->d[b], d1 = x1 ? x1->d[b] : 0.0f, d2 = x2 ? x2->d[b] : 0.0f, d3 = x3 ? x3->d[b] : 0.0f;
            dp[0] = d0; dp[1] = d1; dp[2] = d2; dp[3] = d3;
            dp[4] = d0; dp[5] = d1; dp[6] = d2; dp[7] = d3;
            sp[0] = x0->sum16[s0 + 0];          sp[4] = x0->sum16[s0 + 1];
            sp[1] = x1 ? x1->sum16[s0 + 0] : 0; sp[5] = x1 ? x1->sum16[s0 + 1] : 0;
            sp[2] = x2 ? x2->sum16[s0 + 0] : 0; sp[6] = x2 ? x2->sum16[s0 + 1] : 0;
            sp[3] = x3 ? x3->sum16[s0 + 0] : 0; sp[7] = x3 ? x3->sum16[s0 + 1] : 0;
        }
    }
};

// Compact 8-token SIMD-transposed packed ActQ8 for Zero-HSum bit-exact 256-bit 4x8 AVX-512 VNNI (B=5..8, 0.000e+00 vs B=1!)
// Private per-thread L1/L2 resident (14 KiB for K=1408, 40 KiB for K=4096), packed in ~0.25-0.75 us with 8x8 SIMD transpose!
struct PackedActQ8_8 {
    int n_tokens = 0;
    int K = 0;
    bool has_s16 = false;
    std::vector<int32_t> q4;   // [nb32][8][8] — 8 tokens x 4 consecutive int8s per __m256i
    std::vector<float>   d;    // [nb32][8]
    std::vector<int32_t> s32;  // [nb32][8]
    std::vector<int32_t> s16;  // [nb32*2][8] (optional, for Q6_K)

    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
    void pack(const ActQ8* const* __restrict__ xs, int B, int K_, bool need_s16 = false) {
        n_tokens = B;
        K = K_;
        has_s16 = need_s16;
        const int nb32 = K_ >> 5;
        const size_t n_q4 = (size_t)nb32 * 64ULL;
        const size_t n_d  = (size_t)nb32 * 8ULL;
        if (q4.size()  < n_q4) q4.resize(n_q4);
        if (d.size()   < n_d)  d.resize(n_d);
        if (s32.size() < n_d)  s32.resize(n_d);
        if (need_s16 && s16.size() < n_d * 2ULL) s16.resize(n_d * 2ULL);

        const __m256i z256 = _mm256_setzero_si256();
        const ActQ8* xp[8] = {
            xs[0],
            (B > 1) ? xs[1] : nullptr, (B > 2) ? xs[2] : nullptr, (B > 3) ? xs[3] : nullptr,
            (B > 4) ? xs[4] : nullptr, (B > 5) ? xs[5] : nullptr, (B > 6) ? xs[6] : nullptr,
            (B > 7) ? xs[7] : nullptr
        };

        for (int b = 0; b < nb32; ++b) {
            const size_t qoff = (size_t)b << 5;
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp[0]->qs + qoff));
            __m256i v1 = xp[1] ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp[1]->qs + qoff)) : z256;
            __m256i v2 = xp[2] ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp[2]->qs + qoff)) : z256;
            __m256i v3 = xp[3] ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp[3]->qs + qoff)) : z256;
            __m256i v4 = xp[4] ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp[4]->qs + qoff)) : z256;
            __m256i v5 = xp[5] ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp[5]->qs + qoff)) : z256;
            __m256i v6 = xp[6] ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp[6]->qs + qoff)) : z256;
            __m256i v7 = xp[7] ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp[7]->qs + qoff)) : z256;

            __m256i t0 = _mm256_unpacklo_epi32(v0, v1), t1 = _mm256_unpackhi_epi32(v0, v1);
            __m256i t2 = _mm256_unpacklo_epi32(v2, v3), t3 = _mm256_unpackhi_epi32(v2, v3);
            __m256i t4 = _mm256_unpacklo_epi32(v4, v5), t5 = _mm256_unpackhi_epi32(v4, v5);
            __m256i t6 = _mm256_unpacklo_epi32(v6, v7), t7 = _mm256_unpackhi_epi32(v6, v7);

            __m256i u0 = _mm256_unpacklo_epi64(t0, t2), u1 = _mm256_unpackhi_epi64(t0, t2);
            __m256i u2 = _mm256_unpacklo_epi64(t1, t3), u3 = _mm256_unpackhi_epi64(t1, t3);
            __m256i u4 = _mm256_unpacklo_epi64(t4, t6), u5 = _mm256_unpackhi_epi64(t4, t6);
            __m256i u6 = _mm256_unpacklo_epi64(t5, t7), u7 = _mm256_unpackhi_epi64(t5, t7);

            int32_t* qp = q4.data() + (size_t)b * 64ULL;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp +  0), _mm256_permute2x128_si256(u0, u4, 0x20));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp +  8), _mm256_permute2x128_si256(u1, u5, 0x20));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 16), _mm256_permute2x128_si256(u2, u6, 0x20));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 24), _mm256_permute2x128_si256(u3, u7, 0x20));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 32), _mm256_permute2x128_si256(u0, u4, 0x31));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 40), _mm256_permute2x128_si256(u1, u5, 0x31));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 48), _mm256_permute2x128_si256(u2, u6, 0x31));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qp + 56), _mm256_permute2x128_si256(u3, u7, 0x31));

            float*   dp = d.data()   + (size_t)b * 8ULL;
            int32_t* sp = s32.data() + (size_t)b * 8ULL;
            for (int j = 0; j < 8; ++j) {
                dp[j] = xp[j] ? xp[j]->d[b]     : 0.0f;
                sp[j] = xp[j] ? xp[j]->sum32[b] : 0;
            }
            if (need_s16) {
                int32_t* s16a = s16.data() + (size_t)(b << 1) * 8ULL;
                int32_t* s16b = s16a + 8;
                const int idx = b << 1;
                for (int j = 0; j < 8; ++j) {
                    s16a[j] = xp[j] ? xp[j]->sum16[idx + 0] : 0;
                    s16b[j] = xp[j] ? xp[j]->sum16[idx + 1] : 0;
                }
            }
        }
    }
};

// Lightweight per-thread reuse handle for fused multi-GEMM calls (Q+K+V, MoE gate+up) — strictly thread-local!
struct ThreadSmallBPack {
    const PackedActQ8_4Dual* p4 = nullptr;
    const PackedActQ8_8*     p8 = nullptr;
    int  K = 0;
    int  B = 0;
    bool is_q6k = false;
};

// Helper: 1-block scalar tail for odd nb32 (e.g. K=96 -> nb32=3) — matches B=1 bit-exact!
template<uint32_t T>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void vnni_scalar_tail_q32_row(const uint8_t* __restrict__ bp, int b,
                                            const ActQ8* const* __restrict__ xs, int n_tokens,
                                            float* __restrict__ vals) {
    if constexpr (T == GGML_Q5_0) {
        const float d0 = _cvtsh_ss(rd_u16(bp));
        const uint32_t qh = rd_u32(bp + 2);
        const uint8_t* qs = bp + 6;
        for (int t = 0; t < n_tokens; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xq = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) {
                int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                s += w0 * (int)xq[j] + w1 * (int)xq[j + 16];
            }
            vals[t] += d0 * xt->d[b] * (float)(s - 16 * xt->sum32[b]);
        }
    } else if constexpr (T == GGML_Q5_1) {
        const float d0 = _cvtsh_ss(rd_u16(bp)), m0 = _cvtsh_ss(rd_u16(bp + 2));
        const uint32_t qh = rd_u32(bp + 4);
        const uint8_t* qs = bp + 8;
        for (int t = 0; t < n_tokens; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xq = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) {
                int w0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                int w1 = (int)((qs[j] >> 4)    | ((qh >> (j + 12)) & 0x10u));
                s += w0 * (int)xq[j] + w1 * (int)xq[j + 16];
            }
            vals[t] += xt->d[b] * (d0 * (float)s + m0 * (float)xt->sum32[b]);
        }
    } else if constexpr (T == GGML_Q8_0) {
        const float d0 = _cvtsh_ss(rd_u16(bp));
        const int8_t* wq = reinterpret_cast<const int8_t*>(bp + 2);
        for (int t = 0; t < n_tokens; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xq = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 32; ++j) s += (int)wq[j] * (int)xq[j];
            vals[t] += d0 * xt->d[b] * (float)s;
        }
    } else { // GGML_Q4_0
        const float d0 = _cvtsh_ss(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        for (int t = 0; t < n_tokens; ++t) {
            const ActQ8* xt = xs[t];
            const int8_t* xq = xt->qs + (b << 5);
            int32_t s = 0;
            for (int j = 0; j < 16; ++j)
                s += (int)(qs[j] & 0x0F) * (int)xq[j] + (int)(qs[j] >> 4) * (int)xq[j + 16];
            vals[t] += d0 * xt->d[b] * (float)(s - 8 * xt->sum32[b]);
        }
    }
}

template<uint32_t T>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void vnni_unpack_dual_q32_t(const uint8_t* __restrict__ bp0, const uint8_t* __restrict__ bp1,
                                          __m256i mask0f, __m256i v16, __m256i x80_256,
                                          __m256i& w_lo, __m256i& w_hi) {
    (void)mask0f; (void)v16; (void)x80_256;
    if constexpr (T == GGML_Q5_0) {
        vnni_unpack_dual_q5_0(bp0, bp1, mask0f, v16, w_lo, w_hi);
    } else if constexpr (T == GGML_Q5_1) {
        vnni_unpack_dual_q5_1(bp0, bp1, mask0f, v16, w_lo, w_hi);
    } else if constexpr (T == GGML_Q8_0) {
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp0 +  2));
        __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp0 + 18));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp1 +  2));
        __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp1 + 18));
        w_lo = _mm256_xor_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(a0), a1, 1), x80_256);
        w_hi = _mm256_xor_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1), x80_256);
    } else { // GGML_Q4_0
        __m128i r0v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp0 + 2));
        __m128i r1v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp1 + 2));
        __m256i r01 = _mm256_inserti128_si256(_mm256_castsi128_si256(r0v), r1v, 1);
        w_lo = _mm256_and_si256(r01, mask0f);
        w_hi = _mm256_and_si256(_mm256_srli_epi16(r01, 4), mask0f);
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void vnni_emit_4x4_row(float* const* __restrict__ ys, int row_idx, int n_tokens,
                                     bool add_to_out, float scale, __m128 vscale, __m128 tot) {
    alignas(16) float ytmp[4];
    if (scale != 1.0f) tot = _mm_mul_ps(tot, vscale);
    _mm_store_ps(ytmp, tot);
    if (add_to_out) { for (int j = 0; j < n_tokens; ++j) ys[j][row_idx] += ytmp[j]; }
    else            { for (int j = 0; j < n_tokens; ++j) ys[j][row_idx]  = ytmp[j]; }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void vnni_emit_4x8_row(float* const* __restrict__ ys, int row_idx, int n_tokens,
                                     bool add_to_out, float scale, __m256 vscale, __m256 tot) {
    alignas(32) float ytmp[8];
    if (scale != 1.0f) tot = _mm256_mul_ps(tot, vscale);
    _mm256_store_ps(ytmp, tot);
    if (add_to_out) { for (int j = 0; j < n_tokens; ++j) ys[j][row_idx] += ytmp[j]; }
    else            { for (int j = 0; j < n_tokens; ++j) ys[j][row_idx]  = ytmp[j]; }
}

// ============================================================================
// Zero-HSum Dual-Subblock 4x4 AVX-512 VNNI GEMM for B=2..4 (0.000e+00 bit-exact with B=1!)
// Packs [sub s (4 tok) | sub s+1 (4 tok)] in ONE YMM -> 2x VNNI/FP throughput vs 4x8 for B<=4,
// ZERO weight stack buffer, ZERO horizontal sums, ZERO vperm2i128 for Q5_0/Q5_1/Q6_K!
// ============================================================================
template<uint32_t T>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void gemm_rows_avx512_vnni_4x4_k(const uint8_t* __restrict__ base, size_t rb, int K,
                                        int r0, int r1, int n_tokens,
                                        float* const* __restrict__ ys, bool add_to_out, float scale,
                                        const PackedActQ8_4Dual* __restrict__ px) {
    static_assert(T == GGML_Q4_K || T == GGML_Q5_K);
    constexpr size_t blk_b = (T == GGML_Q4_K) ? 144ULL : 176ULL;
    const int nb256 = K >> 8;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i v16    = _mm256_set1_epi8(16);
    const __m256i z256   = _mm256_setzero_si256();
    const __m256i idx01  = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    const __m256i idx23  = _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3);
    const __m128  vscale = _mm_set1_ps(scale);

#define ORO_4X4_EMIT_K(ROW_IDX_, C01_, C23_) \
    vnni_emit_4x4_row(ys, (ROW_IDX_), n_tokens, add_to_out, scale, vscale, \
        _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(C01_), _mm256_extractf128_ps(C01_, 1)), \
                   _mm_add_ps(_mm256_castps256_ps128(C23_), _mm256_extractf128_ps(C23_, 1))))

    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* rp[4] = {
            base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
            base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
        };
        __m256 c01_0 = _mm256_setzero_ps(), c23_0 = _mm256_setzero_ps();
        __m256 c01_1 = _mm256_setzero_ps(), c23_1 = _mm256_setzero_ps();
        __m256 c01_2 = _mm256_setzero_ps(), c23_2 = _mm256_setzero_ps();
        __m256 c01_3 = _mm256_setzero_ps(), c23_3 = _mm256_setzero_ps();

        for (int b = 0; b < nb256; ++b) {
            const size_t boff = (size_t)b * blk_b;
            if (b + 2 < nb256) {
                const size_t pf = 2ULL * blk_b;
                _mm_prefetch(reinterpret_cast<const char*>(rp[0] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[1] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[2] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[3] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[0] + boff + pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[1] + boff + pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[2] + boff + pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[3] + boff + pf + 64), _MM_HINT_T0);
            }
            uint8_t sc[4][8], mn[4][8];
            for (int rr = 0; rr < 4; ++rr) {
                unpack_scales_mins_k4(rp[rr] + boff + 4, sc[rr], mn[rr]);
            }
            for (int half = 0; half < 2; ++half) {
                const int c0 = half << 1;
                const int sb = half << 2;
#define ORO_4X4_STEP(WV_, Q_, IMM_) do { \
    __m256i xv_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + (Q_) * 8)); \
    a0_ = _mm256_dpbusd_epi32(a0_, _mm256_shuffle_epi32(WV_[0], (IMM_)), xv_); \
    a1_ = _mm256_dpbusd_epi32(a1_, _mm256_shuffle_epi32(WV_[1], (IMM_)), xv_); \
    a2_ = _mm256_dpbusd_epi32(a2_, _mm256_shuffle_epi32(WV_[2], (IMM_)), xv_); \
    a3_ = _mm256_dpbusd_epi32(a3_, _mm256_shuffle_epi32(WV_[3], (IMM_)), xv_); \
} while (0)
#define ORO_4X4_K_ACC(RR_, AA_, CC_) do { \
    const uint8_t* bp_ = rp[(RR_)] + boff; \
    __m128 vd2_ = _mm_mul_ps(_mm_set1_ps(_cvtsh_ss(rd_u16(bp_))),     _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u16(sc[(RR_)] + sp_))))); \
    __m128 vm2_ = _mm_mul_ps(_mm_set1_ps(_cvtsh_ss(rd_u16(bp_ + 2))), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u16(mn[(RR_)] + sp_))))); \
    __m256 vd_p_ = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(vd2_), idx01); \
    __m256 vm_p_ = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(vm2_), idx01); \
    (CC_) = _mm256_fmadd_ps(xd_, _mm256_fnmadd_ps(vm_p_, xs_, _mm256_mul_ps(vd_p_, _mm256_cvtepi32_ps((AA_)))), (CC_)); \
} while (0)
#define ORO_4X4_K_PAIR(PAIR_, C0_, C1_, C2_, C3_) do { \
    const int c_ = c0 + (PAIR_); \
    const size_t p_idx_ = (size_t)((b << 2) + c_); \
    const int32_t* qp_  = px->q4.data() + p_idx_ * 64ULL; \
    __m256i wlo_[4], whi_[4]; \
    for (int rr = 0; rr < 4; ++rr) { \
        __m256i u0_, u1_; \
        if constexpr (T == GGML_Q4_K) { \
            __m256i raw_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[rr] + boff + 16 + (c_ << 5))); \
            u0_ = _mm256_and_si256(raw_, mask0f); \
            u1_ = _mm256_and_si256(_mm256_srli_epi16(raw_, 4), mask0f); \
        } else { \
            __m256i vh_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[rr] + boff + 16)); \
            vnni_unpack32_q5_k_pair(rp[rr] + boff + 48, c_, vh_, mask0f, v16, u0_, u1_); \
        } \
        wlo_[rr] = _mm256_permute2x128_si256(u0_, u1_, 0x20); \
        whi_[rr] = _mm256_permute2x128_si256(u0_, u1_, 0x31); \
    } \
    __m256i a0_ = z256, a1_ = z256, a2_ = z256, a3_ = z256; \
    ORO_4X4_STEP(wlo_, 0, 0x00); ORO_4X4_STEP(wlo_, 1, 0x55); \
    ORO_4X4_STEP(wlo_, 2, 0xAA); ORO_4X4_STEP(wlo_, 3, 0xFF); \
    ORO_4X4_STEP(whi_, 4, 0x00); ORO_4X4_STEP(whi_, 5, 0x55); \
    ORO_4X4_STEP(whi_, 6, 0xAA); ORO_4X4_STEP(whi_, 7, 0xFF); \
    const __m256 xd_ = _mm256_loadu_ps(px->d.data() + p_idx_ * 8ULL); \
    const __m256 xs_ = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + p_idx_ * 8ULL))); \
    const int sp_ = sb + ((PAIR_) << 1); \
    ORO_4X4_K_ACC(0, a0_, (C0_)); \
    ORO_4X4_K_ACC(1, a1_, (C1_)); \
    ORO_4X4_K_ACC(2, a2_, (C2_)); \
    ORO_4X4_K_ACC(3, a3_, (C3_)); \
} while (0)
                ORO_4X4_K_PAIR(0, c01_0, c01_1, c01_2, c01_3);
                ORO_4X4_K_PAIR(1, c23_0, c23_1, c23_2, c23_3);
#undef ORO_4X4_K_PAIR
#undef ORO_4X4_K_ACC
#undef ORO_4X4_STEP
            }
        }
        ORO_4X4_EMIT_K(r + 0, c01_0, c23_0);
        ORO_4X4_EMIT_K(r + 1, c01_1, c23_1);
        ORO_4X4_EMIT_K(r + 2, c01_2, c23_2);
        ORO_4X4_EMIT_K(r + 3, c01_3, c23_3);
    }
    for (; r < r1; ++r) {
        const uint8_t* rp0 = base + (size_t)r * rb;
        __m256 c01 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
        for (int b = 0; b < nb256; ++b) {
            const uint8_t* bp = rp0 + (size_t)b * blk_b;
            const float dv = _cvtsh_ss(rd_u16(bp)), dmv = _cvtsh_ss(rd_u16(bp + 2));
            uint8_t sc[8], mn[8];
            unpack_scales_mins_k4(bp + 4, sc, mn);
            __m256i vh = (T == GGML_Q5_K) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16)) : z256;
            for (int half = 0; half < 2; ++half) {
                const int c0 = half << 1, sb = half << 2;
                __m256 vd_h = _mm256_castps128_ps256(_mm_mul_ps(_mm_set1_ps(dv),  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(sc + sb))))));
                __m256 vm_h = _mm256_castps128_ps256(_mm_mul_ps(_mm_set1_ps(dmv), _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)rd_u32(mn + sb))))));
                for (int pair = 0; pair < 2; ++pair) {
                    const int c = c0 + pair;
                    const size_t p_idx = (size_t)((b << 2) + c);
                    const int32_t* qp = px->q4.data() + p_idx * 64ULL;
                    __m256i u0, u1;
                    if constexpr (T == GGML_Q4_K) {
                        __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16 + (c << 5)));
                        u0 = _mm256_and_si256(raw, mask0f);
                        u1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
                    } else {
                        vnni_unpack32_q5_k_pair(bp + 48, c, vh, mask0f, v16, u0, u1);
                    }
                    __m256i wlo = _mm256_permute2x128_si256(u0, u1, 0x20);
                    __m256i whi = _mm256_permute2x128_si256(u0, u1, 0x31);
                    __m256i a0 = z256;
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0x00), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp +  0)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0x55), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp +  8)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0xAA), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 16)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0xFF), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 24)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0x00), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0x55), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 40)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0xAA), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 48)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0xFF), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 56)));
                    const __m256  xd = _mm256_loadu_ps(px->d.data() + p_idx * 8ULL);
                    const __m256  xs = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + p_idx * 8ULL)));
                    const __m256i pidx = (pair == 0) ? idx01 : idx23;
                    __m256 term = _mm256_fnmadd_ps(_mm256_permutevar8x32_ps(vm_h, pidx), xs, _mm256_mul_ps(_mm256_permutevar8x32_ps(vd_h, pidx), _mm256_cvtepi32_ps(a0)));
                    if (pair == 0) c01 = _mm256_fmadd_ps(xd, term, c01);
                    else           c23 = _mm256_fmadd_ps(xd, term, c23);
                }
            }
        }
        ORO_4X4_EMIT_K(r, c01, c23);
    }
#undef ORO_4X4_EMIT_K
}

template<uint32_t T>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void gemm_rows_avx512_vnni_4x4_q32(const uint8_t* __restrict__ base, size_t rb, int K,
                                          int r0, int r1, const ActQ8* const* __restrict__ xs, int n_tokens,
                                          float* const* __restrict__ ys, bool add_to_out, float scale,
                                          const PackedActQ8_4Dual* __restrict__ px) {
    static_assert(T == GGML_Q5_0 || T == GGML_Q5_1 || T == GGML_Q8_0 || T == GGML_Q4_0);
    constexpr size_t blk_b = (T == GGML_Q5_0) ? 22ULL : (T == GGML_Q5_1) ? 24ULL : (T == GGML_Q8_0) ? 34ULL : 18ULL;
    constexpr int shift_bits = (T == GGML_Q5_0) ? 4 : (T == GGML_Q8_0) ? 7 : 3;
    const int nb32 = K >> 5;
    const __m256i mask0f  = _mm256_set1_epi8(0x0F);
    const __m256i v16     = _mm256_set1_epi8(16);
    const __m256i x80_256 = _mm256_set1_epi8((char)0x80);
    const __m256i z256    = _mm256_setzero_si256();
    const __m256i idx01   = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    const __m256i idx23   = _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3);
    const __m256i idx_d51 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    const __m256i idx_m51 = _mm256_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3);
    (void)mask0f; (void)v16; (void)x80_256; (void)shift_bits; (void)idx_d51; (void)idx_m51;

    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* rp[4] = {
            base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
            base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
        };
        __m256 c01_0 = _mm256_setzero_ps(), c23_0 = _mm256_setzero_ps();
        __m256 c01_1 = _mm256_setzero_ps(), c23_1 = _mm256_setzero_ps();
        __m256 c01_2 = _mm256_setzero_ps(), c23_2 = _mm256_setzero_ps();
        __m256 c01_3 = _mm256_setzero_ps(), c23_3 = _mm256_setzero_ps();

        int b = 0;
        for (; b + 3 < nb32; b += 4) {
            const size_t boff = (size_t)b * blk_b;
            if (b + 8 < nb32) {
                const size_t pf = 8ULL * blk_b;
                _mm_prefetch(reinterpret_cast<const char*>(rp[0] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[1] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[2] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[3] + boff + pf), _MM_HINT_T0);
                if constexpr (blk_b >= 22) {
                    _mm_prefetch(reinterpret_cast<const char*>(rp[0] + boff + pf + 64), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(rp[1] + boff + pf + 64), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(rp[2] + boff + pf + 64), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(rp[3] + boff + pf + 64), _MM_HINT_T0);
                }
            }
            // Explicitly unrolled pair=0 / pair=1 with deferred scale load (wlo/whi dead -> ZERO spills!)
#define ORO_4X4_Q32_STEP(WV_, Q_, IMM_) do { \
    __m256i xv_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + (Q_) * 8)); \
    a0_ = _mm256_dpbusd_epi32(a0_, _mm256_shuffle_epi32(WV_[0], (IMM_)), xv_); \
    a1_ = _mm256_dpbusd_epi32(a1_, _mm256_shuffle_epi32(WV_[1], (IMM_)), xv_); \
    a2_ = _mm256_dpbusd_epi32(a2_, _mm256_shuffle_epi32(WV_[2], (IMM_)), xv_); \
    a3_ = _mm256_dpbusd_epi32(a3_, _mm256_shuffle_epi32(WV_[3], (IMM_)), xv_); \
} while (0)
#define ORO_4X4_Q32_ACC(RR_, AA_, CC_) do { \
    const uint8_t* bp0_ = rp[(RR_)] + poff_; \
    const uint8_t* bp1_ = bp0_ + blk_b; \
    if constexpr (T == GGML_Q5_1) { \
        uint64_t dm4_ = (uint64_t)rd_u32(bp0_) | ((uint64_t)rd_u32(bp1_) << 32); \
        __m256 dmf_ = _mm256_castps128_ps256(_mm_cvtph_ps(_mm_cvtsi64_si128((long long)dm4_))); \
        __m256 wdv_ = _mm256_permutevar8x32_ps(dmf_, idx_d51); \
        __m256 wmv_ = _mm256_permutevar8x32_ps(dmf_, idx_m51); \
        (CC_) = _mm256_fmadd_ps(xd_, _mm256_fmadd_ps(wdv_, _mm256_cvtepi32_ps((AA_)), _mm256_mul_ps(wmv_, xs_)), (CC_)); \
    } else { \
        uint32_t d2_ = (uint32_t)rd_u16(bp0_) | ((uint32_t)rd_u16(bp1_) << 16); \
        __m256 wdv_ = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_cvtph_ps(_mm_cvtsi32_si128((int)d2_))), idx01); \
        (CC_) = _mm256_fmadd_ps(_mm256_mul_ps(wdv_, xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32((AA_), adj_)), (CC_)); \
    } \
} while (0)
#define ORO_4X4_Q32_PAIR(PAIR_, C0_, C1_, C2_, C3_) do { \
    const size_t p_idx_ = (size_t)((b >> 1) + (PAIR_)); \
    const size_t poff_  = boff + (size_t)((PAIR_) << 1) * blk_b; \
    const int32_t* qp_  = px->q4.data() + p_idx_ * 64ULL; \
    __m256i wlo_[4], whi_[4]; \
    for (int rr = 0; rr < 4; ++rr) { \
        vnni_unpack_dual_q32_t<T>(rp[rr] + poff_, rp[rr] + poff_ + blk_b, mask0f, v16, x80_256, wlo_[rr], whi_[rr]); \
    } \
    __m256i a0_ = z256, a1_ = z256, a2_ = z256, a3_ = z256; \
    ORO_4X4_Q32_STEP(wlo_, 0, 0x00); ORO_4X4_Q32_STEP(wlo_, 1, 0x55); \
    ORO_4X4_Q32_STEP(wlo_, 2, 0xAA); ORO_4X4_Q32_STEP(wlo_, 3, 0xFF); \
    ORO_4X4_Q32_STEP(whi_, 4, 0x00); ORO_4X4_Q32_STEP(whi_, 5, 0x55); \
    ORO_4X4_Q32_STEP(whi_, 6, 0xAA); ORO_4X4_Q32_STEP(whi_, 7, 0xFF); \
    const __m256  xd_  = _mm256_loadu_ps(px->d.data() + p_idx_ * 8ULL); \
    const __m256i si_  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + p_idx_ * 8ULL)); \
    const __m256  xs_  = _mm256_cvtepi32_ps(si_); \
    const __m256i adj_ = _mm256_slli_epi32(si_, shift_bits); \
    (void)xs_; (void)adj_; \
    ORO_4X4_Q32_ACC(0, a0_, (C0_)); \
    ORO_4X4_Q32_ACC(1, a1_, (C1_)); \
    ORO_4X4_Q32_ACC(2, a2_, (C2_)); \
    ORO_4X4_Q32_ACC(3, a3_, (C3_)); \
} while (0)
            ORO_4X4_Q32_PAIR(0, c01_0, c01_1, c01_2, c01_3);
            ORO_4X4_Q32_PAIR(1, c23_0, c23_1, c23_2, c23_3);
#undef ORO_4X4_Q32_PAIR
#undef ORO_4X4_Q32_ACC
#undef ORO_4X4_Q32_STEP
        }
        // 2-block VNNI tail (nb32 % 4 == 2 or 3)
        if (b + 1 < nb32) {
            const size_t p_idx = (size_t)(b >> 1);
            const size_t poff  = (size_t)b * blk_b;
            const int32_t* qp  = px->q4.data() + p_idx * 64ULL;
            __m256i wlo[4], whi[4];
            __m256 wd_p[4], wm_p[4];
            for (int rr = 0; rr < 4; ++rr) {
                const uint8_t* bp0 = rp[rr] + poff;
                const uint8_t* bp1 = bp0 + blk_b;
                vnni_unpack_dual_q32_t<T>(bp0, bp1, mask0f, v16, x80_256, wlo[rr], whi[rr]);
                wd_p[rr] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(_cvtsh_ss(rd_u16(bp0)))),
                                                _mm_set1_ps(_cvtsh_ss(rd_u16(bp1))), 1);
                if constexpr (T == GGML_Q5_1) {
                    wm_p[rr] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(_cvtsh_ss(rd_u16(bp0 + 2)))),
                                                    _mm_set1_ps(_cvtsh_ss(rd_u16(bp1 + 2))), 1);
                }
            }
            __m256i a0 = z256, a1 = z256, a2 = z256, a3 = z256;
#define ORO_4X4_Q32_TSTEP(WV_, Q_, IMM_) do { \
    __m256i xv_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + (Q_) * 8)); \
    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(WV_[0], (IMM_)), xv_); \
    a1 = _mm256_dpbusd_epi32(a1, _mm256_shuffle_epi32(WV_[1], (IMM_)), xv_); \
    a2 = _mm256_dpbusd_epi32(a2, _mm256_shuffle_epi32(WV_[2], (IMM_)), xv_); \
    a3 = _mm256_dpbusd_epi32(a3, _mm256_shuffle_epi32(WV_[3], (IMM_)), xv_); \
} while (0)
            ORO_4X4_Q32_TSTEP(wlo, 0, 0x00); ORO_4X4_Q32_TSTEP(wlo, 1, 0x55);
            ORO_4X4_Q32_TSTEP(wlo, 2, 0xAA); ORO_4X4_Q32_TSTEP(wlo, 3, 0xFF);
            ORO_4X4_Q32_TSTEP(whi, 4, 0x00); ORO_4X4_Q32_TSTEP(whi, 5, 0x55);
            ORO_4X4_Q32_TSTEP(whi, 6, 0xAA); ORO_4X4_Q32_TSTEP(whi, 7, 0xFF);
#undef ORO_4X4_Q32_TSTEP
            const __m256  xd = _mm256_loadu_ps(px->d.data() + p_idx * 8ULL);
            const __m256i si = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + p_idx * 8ULL));
            if constexpr (T == GGML_Q5_1) {
                const __m256 xs = _mm256_cvtepi32_ps(si);
                c01_0 = _mm256_fmadd_ps(xd, _mm256_fmadd_ps(wd_p[0], _mm256_cvtepi32_ps(a0), _mm256_mul_ps(wm_p[0], xs)), c01_0);
                c01_1 = _mm256_fmadd_ps(xd, _mm256_fmadd_ps(wd_p[1], _mm256_cvtepi32_ps(a1), _mm256_mul_ps(wm_p[1], xs)), c01_1);
                c01_2 = _mm256_fmadd_ps(xd, _mm256_fmadd_ps(wd_p[2], _mm256_cvtepi32_ps(a2), _mm256_mul_ps(wm_p[2], xs)), c01_2);
                c01_3 = _mm256_fmadd_ps(xd, _mm256_fmadd_ps(wd_p[3], _mm256_cvtepi32_ps(a3), _mm256_mul_ps(wm_p[3], xs)), c01_3);
            } else {
                const __m256i adj = _mm256_slli_epi32(si, shift_bits);
                c01_0 = _mm256_fmadd_ps(_mm256_mul_ps(wd_p[0], xd), _mm256_cvtepi32_ps(_mm256_sub_epi32(a0, adj)), c01_0);
                c01_1 = _mm256_fmadd_ps(_mm256_mul_ps(wd_p[1], xd), _mm256_cvtepi32_ps(_mm256_sub_epi32(a1, adj)), c01_1);
                c01_2 = _mm256_fmadd_ps(_mm256_mul_ps(wd_p[2], xd), _mm256_cvtepi32_ps(_mm256_sub_epi32(a2, adj)), c01_2);
                c01_3 = _mm256_fmadd_ps(_mm256_mul_ps(wd_p[3], xd), _mm256_cvtepi32_ps(_mm256_sub_epi32(a3, adj)), c01_3);
            }
            b += 2;
        }
        alignas(16) float vals[4][4];
        const __m256 c01a[4] = { c01_0, c01_1, c01_2, c01_3 };
        const __m256 c23a[4] = { c23_0, c23_1, c23_2, c23_3 };
        for (int rr = 0; rr < 4; ++rr) {
            __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(c01a[rr]), _mm256_extractf128_ps(c01a[rr], 1));
            __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(c23a[rr]), _mm256_extractf128_ps(c23a[rr], 1));
            _mm_store_ps(vals[rr], _mm_add_ps(s01, s23));
        }
        if (b < nb32) {
            for (int rr = 0; rr < 4; ++rr)
                vnni_scalar_tail_q32_row<T>(rp[rr] + (size_t)b * blk_b, b, xs, n_tokens, vals[rr]);
        }
        for (int rr = 0; rr < 4; ++rr) {
            if (add_to_out) {
                if (scale == 1.0f) { for (int j = 0; j < n_tokens; ++j) ys[j][r + rr] += vals[rr][j]; }
                else               { for (int j = 0; j < n_tokens; ++j) ys[j][r + rr] += vals[rr][j] * scale; }
            } else {
                if (scale == 1.0f) { for (int j = 0; j < n_tokens; ++j) ys[j][r + rr]  = vals[rr][j]; }
                else               { for (int j = 0; j < n_tokens; ++j) ys[j][r + rr]  = vals[rr][j] * scale; }
            }
        }
    }
    for (; r < r1; ++r) {
        const uint8_t* rp0 = base + (size_t)r * rb;
        __m256 c01 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
        int b = 0;
        for (; b + 3 < nb32; b += 4) {
            const size_t boff = (size_t)b * blk_b;
            __m256 wd4, wm4;
            if constexpr (T == GGML_Q5_0)      wd4 = _mm256_castps128_ps256(vnni_load_q5_0_d4(rp0 + boff));
            else if constexpr (T == GGML_Q5_1) { __m128 wd, wm; vnni_load_q5_1_dm4(rp0 + boff, wd, wm); wd4 = _mm256_castps128_ps256(wd); wm4 = _mm256_castps128_ps256(wm); }
            else if constexpr (T == GGML_Q8_0) wd4 = _mm256_castps128_ps256(vnni_load_q8_0_d4(rp0 + boff));
            else wd4 = _mm256_castps128_ps256(_mm_set_ps(_cvtsh_ss(rd_u16(rp0 + boff + 54)), _cvtsh_ss(rd_u16(rp0 + boff + 36)),
                                                         _cvtsh_ss(rd_u16(rp0 + boff + 18)), _cvtsh_ss(rd_u16(rp0 + boff +  0))));
            for (int pair = 0; pair < 2; ++pair) {
                const size_t p_idx = (size_t)((b >> 1) + pair);
                const size_t poff  = boff + (size_t)(pair << 1) * blk_b;
                const int32_t* qp  = px->q4.data() + p_idx * 64ULL;
                __m256i wlo, whi;
                vnni_unpack_dual_q32_t<T>(rp0 + poff, rp0 + poff + blk_b, mask0f, v16, x80_256, wlo, whi);
                __m256i a0 = z256;
                a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0x00), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp +  0)));
                a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0x55), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp +  8)));
                a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0xAA), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 16)));
                a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0xFF), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 24)));
                a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0x00), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32)));
                a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0x55), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 40)));
                a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0xAA), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 48)));
                a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0xFF), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 56)));
                const __m256  xd   = _mm256_loadu_ps(px->d.data() + p_idx * 8ULL);
                const __m256i si   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + p_idx * 8ULL));
                const __m256i pidx = (pair == 0) ? idx01 : idx23;
                if constexpr (T == GGML_Q5_1) {
                    __m256 term = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(wd4, pidx), _mm256_cvtepi32_ps(a0), _mm256_mul_ps(_mm256_permutevar8x32_ps(wm4, pidx), _mm256_cvtepi32_ps(si)));
                    if (pair == 0) c01 = _mm256_fmadd_ps(xd, term, c01); else c23 = _mm256_fmadd_ps(xd, term, c23);
                } else {
                    __m256 s0 = _mm256_mul_ps(_mm256_permutevar8x32_ps(wd4, pidx), xd);
                    __m256 fv = _mm256_cvtepi32_ps(_mm256_sub_epi32(a0, _mm256_slli_epi32(si, shift_bits)));
                    if (pair == 0) c01 = _mm256_fmadd_ps(s0, fv, c01); else c23 = _mm256_fmadd_ps(s0, fv, c23);
                }
            }
        }
        if (b + 1 < nb32) {
            const size_t p_idx = (size_t)(b >> 1);
            const uint8_t* bp0 = rp0 + (size_t)b * blk_b;
            const uint8_t* bp1 = bp0 + blk_b;
            const int32_t* qp  = px->q4.data() + p_idx * 64ULL;
            __m256i wlo, whi;
            vnni_unpack_dual_q32_t<T>(bp0, bp1, mask0f, v16, x80_256, wlo, whi);
            __m256i a0 = z256;
            a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0x00), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp +  0)));
            a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0x55), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp +  8)));
            a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0xAA), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 16)));
            a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0xFF), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 24)));
            a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0x00), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32)));
            a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0x55), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 40)));
            a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0xAA), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 48)));
            a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0xFF), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 56)));
            __m256 wd_p = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(_cvtsh_ss(rd_u16(bp0)))),
                                               _mm_set1_ps(_cvtsh_ss(rd_u16(bp1))), 1);
            const __m256  xd = _mm256_loadu_ps(px->d.data() + p_idx * 8ULL);
            const __m256i si = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + p_idx * 8ULL));
            if constexpr (T == GGML_Q5_1) {
                __m256 wm_p = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(_cvtsh_ss(rd_u16(bp0 + 2)))),
                                                   _mm_set1_ps(_cvtsh_ss(rd_u16(bp1 + 2))), 1);
                c01 = _mm256_fmadd_ps(xd, _mm256_fmadd_ps(wd_p, _mm256_cvtepi32_ps(a0), _mm256_mul_ps(wm_p, _mm256_cvtepi32_ps(si))), c01);
            } else {
                c01 = _mm256_fmadd_ps(_mm256_mul_ps(wd_p, xd), _mm256_cvtepi32_ps(_mm256_sub_epi32(a0, _mm256_slli_epi32(si, shift_bits))), c01);
            }
            b += 2;
        }
        alignas(16) float vals[4];
        __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(c01), _mm256_extractf128_ps(c01, 1));
        __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(c23), _mm256_extractf128_ps(c23, 1));
        _mm_store_ps(vals, _mm_add_ps(s01, s23));
        if (b < nb32) vnni_scalar_tail_q32_row<T>(rp0 + (size_t)b * blk_b, b, xs, n_tokens, vals);
        if (add_to_out) {
            if (scale == 1.0f) { for (int j = 0; j < n_tokens; ++j) ys[j][r] += vals[j]; }
            else               { for (int j = 0; j < n_tokens; ++j) ys[j][r] += vals[j] * scale; }
        } else {
            if (scale == 1.0f) { for (int j = 0; j < n_tokens; ++j) ys[j][r]  = vals[j]; }
            else               { for (int j = 0; j < n_tokens; ++j) ys[j][r]  = vals[j] * scale; }
        }
    }
}

// Zero-HSum Dual-Subblock 2x4 AVX-512 VNNI Q6_K GEMM for B=2..4 (ZERO stack buffer, ZERO vperm2i128, 0.000e+00 vs B=1!)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void gemm_rows_avx512_vnni_4x4_q6k(const uint8_t* __restrict__ base, size_t rb, int K,
                                          int r0, int r1, int n_tokens,
                                          float* const* __restrict__ ys, bool add_to_out, float scale,
                                          const PackedActQ8_4Dual* __restrict__ px) {
    const int nb256 = K >> 8;
    const __m256i m0f  = _mm256_set1_epi8(0x0F);
    const __m256i m03  = _mm256_set1_epi8(0x03);
    const __m256i z256 = _mm256_setzero_si256();
    const __m256i idx01 = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    const __m256i idx23 = _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3);
    const __m256i idx45 = _mm256_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5);
    const __m256i idx67 = _mm256_setr_epi32(6, 6, 6, 6, 7, 7, 7, 7);
    const __m128  vscale = _mm_set1_ps(scale);

#define ORO_4X4_EMIT_Q6K(ROW_IDX_, C0_, C1_, C2_, C3_) do { \
    __m128 p0_ = _mm_add_ps(_mm256_castps256_ps128(C0_), _mm256_extractf128_ps(C0_, 1)); \
    __m128 p1_ = _mm_add_ps(_mm256_castps256_ps128(C1_), _mm256_extractf128_ps(C1_, 1)); \
    __m128 p2_ = _mm_add_ps(_mm256_castps256_ps128(C2_), _mm256_extractf128_ps(C2_, 1)); \
    __m128 p3_ = _mm_add_ps(_mm256_castps256_ps128(C3_), _mm256_extractf128_ps(C3_, 1)); \
    vnni_emit_4x4_row(ys, (ROW_IDX_), n_tokens, add_to_out, scale, vscale, _mm_add_ps(_mm_add_ps(p0_, p1_), _mm_add_ps(p2_, p3_))); \
} while (0)

    int r = r0;
    for (; r + 2 <= r1; r += 2) {
        const uint8_t* rp0 = base + (size_t)(r + 0) * rb;
        const uint8_t* rp1 = base + (size_t)(r + 1) * rb;
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();

        for (int b = 0; b < nb256; ++b) {
            const size_t boff = (size_t)b * 210ULL;
            const uint8_t* bp0 = rp0 + boff;
            const uint8_t* bp1 = rp1 + boff;
            if (b + 2 < nb256) {
                _mm_prefetch(reinterpret_cast<const char*>(bp0 + 420), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(bp1 + 420), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(bp0 + 484), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(bp1 + 484), _MM_HINT_T0);
            }
            const __m256 vd0 = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp0 + 208)));
            const __m256 vd1 = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp1 + 208)));
            for (int h = 0; h < 2; ++h) {
                const int b32 = (b << 3) + (h << 2);
                const uint8_t* ql0 = bp0 + (h << 6), *qh0 = bp0 + 128 + (h << 5);
                const uint8_t* ql1 = bp1 + (h << 6), *qh1 = bp1 + 128 + (h << 5);
                const int8_t*  sc0 = reinterpret_cast<const int8_t*>(bp0 + 192 + (h << 3));
                const int8_t*  sc1 = reinterpret_cast<const int8_t*>(bp1 + 192 + (h << 3));
                __m256 fsc0 = _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0)))));
                __m256 fsc1 = _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc1)))));

                __m256i ql0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0 +  0));
                __m256i ql0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0 + 32));
                __m256i qh0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh0));
                __m256i u0[4] = {
                    _mm256_or_si256(_mm256_and_si256(ql0a, m0f), _mm256_slli_epi16(_mm256_and_si256(qh0v, m03), 4)),
                    _mm256_or_si256(_mm256_and_si256(ql0b, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0v, 2), m03), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0a, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0v, 4), m03), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0b, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0v, 6), m03), 4))
                };
                __m256i ql1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql1 +  0));
                __m256i ql1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql1 + 32));
                __m256i qh1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh1));
                __m256i u1[4] = {
                    _mm256_or_si256(_mm256_and_si256(ql1a, m0f), _mm256_slli_epi16(_mm256_and_si256(qh1v, m03), 4)),
                    _mm256_or_si256(_mm256_and_si256(ql1b, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1v, 2), m03), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1a, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1v, 4), m03), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1b, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1v, 6), m03), 4))
                };

#define ORO_2X4_Q6K_G(G_, PIDX_, C0_, C1_) do { \
    const size_t bi_ = (size_t)(b32 + (G_)); \
    const int32_t* qp_ = px->q4.data() + bi_ * 32ULL; \
    __m256i a0_ = z256, a1_ = z256; \
    __m256i x0_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ +  0)); \
    a0_ = _mm256_dpbusd_epi32(a0_, _mm256_shuffle_epi32(u0[G_], 0x00), x0_); \
    a1_ = _mm256_dpbusd_epi32(a1_, _mm256_shuffle_epi32(u1[G_], 0x00), x0_); \
    __m256i x1_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ +  8)); \
    a0_ = _mm256_dpbusd_epi32(a0_, _mm256_shuffle_epi32(u0[G_], 0x55), x1_); \
    a1_ = _mm256_dpbusd_epi32(a1_, _mm256_shuffle_epi32(u1[G_], 0x55), x1_); \
    __m256i x2_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + 16)); \
    a0_ = _mm256_dpbusd_epi32(a0_, _mm256_shuffle_epi32(u0[G_], 0xAA), x2_); \
    a1_ = _mm256_dpbusd_epi32(a1_, _mm256_shuffle_epi32(u1[G_], 0xAA), x2_); \
    __m256i x3_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + 24)); \
    a0_ = _mm256_dpbusd_epi32(a0_, _mm256_shuffle_epi32(u0[G_], 0xFF), x3_); \
    a1_ = _mm256_dpbusd_epi32(a1_, _mm256_shuffle_epi32(u1[G_], 0xFF), x3_); \
    __m256  xd_ = _mm256_loadu_ps(px->d.data() + bi_ * 8ULL); \
    __m256i s5_ = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + bi_ * 8ULL)), 5); \
    C0_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_permutevar8x32_ps(fsc0, PIDX_), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a0_, s5_)), C0_); \
    C1_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_permutevar8x32_ps(fsc1, PIDX_), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a1_, s5_)), C1_); \
} while (0)
                ORO_2X4_Q6K_G(0, idx01, c00, c10);
                ORO_2X4_Q6K_G(1, idx23, c01, c11);
                ORO_2X4_Q6K_G(2, idx45, c02, c12);
                ORO_2X4_Q6K_G(3, idx67, c03, c13);
#undef ORO_2X4_Q6K_G
            }
        }
        ORO_4X4_EMIT_Q6K(r + 0, c00, c01, c02, c03);
        ORO_4X4_EMIT_Q6K(r + 1, c10, c11, c12, c13);
    }
    for (; r < r1; ++r) {
        const uint8_t* rp0 = base + (size_t)r * rb;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        for (int b = 0; b < nb256; ++b) {
            const uint8_t* bp0 = rp0 + (size_t)b * 210ULL;
            const __m256 vd0 = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp0 + 208)));
            for (int h = 0; h < 2; ++h) {
                const int b32 = (b << 3) + (h << 2);
                const uint8_t* ql0 = bp0 + (h << 6), *qh0 = bp0 + 128 + (h << 5);
                const int8_t*  sc0 = reinterpret_cast<const int8_t*>(bp0 + 192 + (h << 3));
                __m256 fsc0 = _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc0)))));
                __m256i ql0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0 +  0));
                __m256i ql0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql0 + 32));
                __m256i qh0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh0));
                __m256i u0[4] = {
                    _mm256_or_si256(_mm256_and_si256(ql0a, m0f), _mm256_slli_epi16(_mm256_and_si256(qh0v, m03), 4)),
                    _mm256_or_si256(_mm256_and_si256(ql0b, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0v, 2), m03), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0a, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0v, 4), m03), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0b, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0v, 6), m03), 4))
                };
#define ORO_1X4_Q6K_G(G_, PIDX_, C0_) do { \
    const size_t bi_ = (size_t)(b32 + (G_)); \
    const int32_t* qp_ = px->q4.data() + bi_ * 32ULL; \
    __m256i a0_ = z256; \
    a0_ = _mm256_dpbusd_epi32(a0_, _mm256_shuffle_epi32(u0[G_], 0x00), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ +  0))); \
    a0_ = _mm256_dpbusd_epi32(a0_, _mm256_shuffle_epi32(u0[G_], 0x55), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ +  8))); \
    a0_ = _mm256_dpbusd_epi32(a0_, _mm256_shuffle_epi32(u0[G_], 0xAA), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + 16))); \
    a0_ = _mm256_dpbusd_epi32(a0_, _mm256_shuffle_epi32(u0[G_], 0xFF), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + 24))); \
    __m256  xd_ = _mm256_loadu_ps(px->d.data() + bi_ * 8ULL); \
    __m256i s5_ = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + bi_ * 8ULL)), 5); \
    C0_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_permutevar8x32_ps(fsc0, PIDX_), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a0_, s5_)), C0_); \
} while (0)
                ORO_1X4_Q6K_G(0, idx01, c0);
                ORO_1X4_Q6K_G(1, idx23, c1);
                ORO_1X4_Q6K_G(2, idx45, c2);
                ORO_1X4_Q6K_G(3, idx67, c3);
#undef ORO_1X4_Q6K_G
            }
        }
        ORO_4X4_EMIT_Q6K(r, c0, c1, c2, c3);
    }
#undef ORO_4X4_EMIT_Q6K
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void gemm_rows_avx512_vnni_4x4_iq4xs(const uint8_t* __restrict__ base, size_t rb, int K,
                                            int r0, int r1, int n_tokens,
                                            float* const* __restrict__ ys, bool add_to_out, float scale,
                                            const PackedActQ8_4Dual* __restrict__ px) {
    constexpr size_t blk_b = 136ULL;
    const int nb256 = K >> 8;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i lut    = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl_u8)));
    const __m256i z256   = _mm256_setzero_si256();
    const __m256i idx01  = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    const __m256i idx23  = _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3);
    const __m128  vscale = _mm_set1_ps(scale);

#define ORO_4X4_EMIT_IQ4XS(ROW_IDX_, C01_, C23_) \
    vnni_emit_4x4_row(ys, (ROW_IDX_), n_tokens, add_to_out, scale, vscale, \
        _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(C01_), _mm256_extractf128_ps(C01_, 1)), \
                   _mm_add_ps(_mm256_castps256_ps128(C23_), _mm256_extractf128_ps(C23_, 1))))

    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* rp[4] = {
            base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
            base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
        };
        __m256 c01_0 = _mm256_setzero_ps(), c23_0 = _mm256_setzero_ps();
        __m256 c01_1 = _mm256_setzero_ps(), c23_1 = _mm256_setzero_ps();
        __m256 c01_2 = _mm256_setzero_ps(), c23_2 = _mm256_setzero_ps();
        __m256 c01_3 = _mm256_setzero_ps(), c23_3 = _mm256_setzero_ps();

        for (int b = 0; b < nb256; ++b) {
            const size_t boff = (size_t)b * blk_b;
            if (b + 2 < nb256) {
                const size_t pf = 2ULL * blk_b;
                _mm_prefetch(reinterpret_cast<const char*>(rp[0] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[1] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[2] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[3] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[0] + boff + pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[1] + boff + pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[2] + boff + pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[3] + boff + pf + 64), _MM_HINT_T0);
            }
            int8_t sc[4][8];
            for (int rr = 0; rr < 4; ++rr) {
                unpack_scales_iq4_xs(rp[rr] + boff, sc[rr]);
            }
            for (int half = 0; half < 2; ++half) {
                const int c0 = half << 1;
                const int sb = half << 2;
#define ORO_4X4_IQ_STEP(WV_, Q_, IMM_) do { \
    __m256i xv_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + (Q_) * 8)); \
    a0_ = _mm256_dpbusd_epi32(a0_, _mm256_shuffle_epi32(WV_[0], (IMM_)), xv_); \
    a1_ = _mm256_dpbusd_epi32(a1_, _mm256_shuffle_epi32(WV_[1], (IMM_)), xv_); \
    a2_ = _mm256_dpbusd_epi32(a2_, _mm256_shuffle_epi32(WV_[2], (IMM_)), xv_); \
    a3_ = _mm256_dpbusd_epi32(a3_, _mm256_shuffle_epi32(WV_[3], (IMM_)), xv_); \
} while (0)
#define ORO_4X4_IQ_ACC(RR_, AA_, CC_) do { \
    const uint8_t* bp_ = rp[(RR_)] + boff; \
    __m128 vd2_ = _mm_mul_ps(_mm_set1_ps(_cvtsh_ss(rd_u16(bp_))), \
        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128((int)rd_u16(reinterpret_cast<const uint8_t*>(sc[(RR_)] + sp_)))))); \
    __m256 vd_p_ = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(vd2_), idx01); \
    (CC_) = _mm256_fmadd_ps(_mm256_mul_ps(vd_p_, xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32((AA_), adj_)), (CC_)); \
} while (0)
#define ORO_4X4_IQ_PAIR(PAIR_, C0_, C1_, C2_, C3_) do { \
    const int c_ = c0 + (PAIR_); \
    const size_t p_idx_ = (size_t)((b << 2) + c_); \
    const int32_t* qp_  = px->q4.data() + p_idx_ * 64ULL; \
    __m256i wlo_[4], whi_[4]; \
    for (int rr = 0; rr < 4; ++rr) { \
        __m256i raw_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[rr] + boff + 8 + (c_ << 5))); \
        wlo_[rr] = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw_, mask0f)); \
        whi_[rr] = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw_, 4), mask0f)); \
    } \
    __m256i a0_ = z256, a1_ = z256, a2_ = z256, a3_ = z256; \
    ORO_4X4_IQ_STEP(wlo_, 0, 0x00); ORO_4X4_IQ_STEP(wlo_, 1, 0x55); \
    ORO_4X4_IQ_STEP(wlo_, 2, 0xAA); ORO_4X4_IQ_STEP(wlo_, 3, 0xFF); \
    ORO_4X4_IQ_STEP(whi_, 4, 0x00); ORO_4X4_IQ_STEP(whi_, 5, 0x55); \
    ORO_4X4_IQ_STEP(whi_, 6, 0xAA); ORO_4X4_IQ_STEP(whi_, 7, 0xFF); \
    const __m256  xd_  = _mm256_loadu_ps(px->d.data() + p_idx_ * 8ULL); \
    const __m256i adj_ = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + p_idx_ * 8ULL)), 7); \
    const int sp_ = sb + ((PAIR_) << 1); \
    ORO_4X4_IQ_ACC(0, a0_, (C0_)); \
    ORO_4X4_IQ_ACC(1, a1_, (C1_)); \
    ORO_4X4_IQ_ACC(2, a2_, (C2_)); \
    ORO_4X4_IQ_ACC(3, a3_, (C3_)); \
} while (0)
                ORO_4X4_IQ_PAIR(0, c01_0, c01_1, c01_2, c01_3);
                ORO_4X4_IQ_PAIR(1, c23_0, c23_1, c23_2, c23_3);
#undef ORO_4X4_IQ_PAIR
#undef ORO_4X4_IQ_ACC
#undef ORO_4X4_IQ_STEP
            }
        }
        ORO_4X4_EMIT_IQ4XS(r + 0, c01_0, c23_0);
        ORO_4X4_EMIT_IQ4XS(r + 1, c01_1, c23_1);
        ORO_4X4_EMIT_IQ4XS(r + 2, c01_2, c23_2);
        ORO_4X4_EMIT_IQ4XS(r + 3, c01_3, c23_3);
    }
    for (; r < r1; ++r) {
        const uint8_t* rp0 = base + (size_t)r * rb;
        __m256 c01 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
        for (int b = 0; b < nb256; ++b) {
            const uint8_t* bp = rp0 + (size_t)b * blk_b;
            const float dv = _cvtsh_ss(rd_u16(bp));
            int8_t sc[8];
            unpack_scales_iq4_xs(bp, sc);
            for (int half = 0; half < 2; ++half) {
                const int c0 = half << 1, sb = half << 2;
                __m256 vd_h = _mm256_castps128_ps256(_mm_mul_ps(_mm_set1_ps(dv),
                    _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128((int)rd_u32(reinterpret_cast<const uint8_t*>(sc + sb)))))));
                for (int pair = 0; pair < 2; ++pair) {
                    const int c = c0 + pair;
                    const size_t p_idx = (size_t)((b << 2) + c);
                    const int32_t* qp = px->q4.data() + p_idx * 64ULL;
                    __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 8 + (c << 5)));
                    __m256i wlo = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, mask0f));
                    __m256i whi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
                    __m256i a0 = z256;
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0x00), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp +  0)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0x55), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp +  8)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0xAA), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 16)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(wlo, 0xFF), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 24)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0x00), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0x55), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 40)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0xAA), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 48)));
                    a0 = _mm256_dpbusd_epi32(a0, _mm256_shuffle_epi32(whi, 0xFF), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 56)));
                    const __m256  xd   = _mm256_loadu_ps(px->d.data() + p_idx * 8ULL);
                    const __m256i adj  = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + p_idx * 8ULL)), 7);
                    const __m256i pidx = (pair == 0) ? idx01 : idx23;
                    __m256 vd_p = _mm256_permutevar8x32_ps(vd_h, pidx);
                    if (pair == 0) c01 = _mm256_fmadd_ps(_mm256_mul_ps(vd_p, xd), _mm256_cvtepi32_ps(_mm256_sub_epi32(a0, adj)), c01);
                    else           c23 = _mm256_fmadd_ps(_mm256_mul_ps(vd_p, xd), _mm256_cvtepi32_ps(_mm256_sub_epi32(a0, adj)), c23);
                }
            }
        }
        ORO_4X4_EMIT_IQ4XS(r, c01, c23);
    }
#undef ORO_4X4_EMIT_IQ4XS
}

static inline void gemm_rows_avx512_vnni_4x4(const uint8_t* __restrict__ base, size_t rb, uint32_t ggml_type, int K,
                                             int r0, int r1, const ActQ8* const* __restrict__ xs, int n_tokens,
                                             float* const* __restrict__ ys, bool add_to_out, float scale,
                                             const PackedActQ8_4Dual* __restrict__ px) {
    switch (ggml_type) {
        case GGML_Q4_K:   gemm_rows_avx512_vnni_4x4_k<GGML_Q4_K>(base, rb, K, r0, r1, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_Q5_K:   gemm_rows_avx512_vnni_4x4_k<GGML_Q5_K>(base, rb, K, r0, r1, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_IQ4_XS: gemm_rows_avx512_vnni_4x4_iq4xs(base, rb, K, r0, r1, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_Q5_0:   gemm_rows_avx512_vnni_4x4_q32<GGML_Q5_0>(base, rb, K, r0, r1, xs, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_Q5_1:   gemm_rows_avx512_vnni_4x4_q32<GGML_Q5_1>(base, rb, K, r0, r1, xs, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_Q8_0:   gemm_rows_avx512_vnni_4x4_q32<GGML_Q8_0>(base, rb, K, r0, r1, xs, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_Q4_0:   gemm_rows_avx512_vnni_4x4_q32<GGML_Q4_0>(base, rb, K, r0, r1, xs, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_Q6_K:   gemm_rows_avx512_vnni_4x4_q6k(base, rb, K, r0, r1, n_tokens, ys, add_to_out, scale, px); return;
        default: return;
    }
}

// ============================================================================
// Templated Zero-Branch Zero-HSum Native-256-bit 4x8 AVX-512 VNNI GEMM for B=5..8 (0.000e+00 vs B=1!)
// Compile-time specialized per quant type (zero inner-loop branches, immediate shifts,
// native 256-bit masked vpaddb, half-sized L1 stack tile, full Q6_K 2x8 support!)
// ============================================================================
template<uint32_t T>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void unpack128_vnni4x8_k_half(const uint8_t* __restrict__ bp, int half,
                                            __m256i mask0f, __m256i v16,
                                            uint32_t w4[4][8]) {
    const int c0 = half << 1;
    if constexpr (T == GGML_Q4_K) {
        const uint8_t* qs = bp + 16;
        __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + (c0 << 5)));
        __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + ((c0 + 1) << 5)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0]), _mm256_and_si256(r0, mask0f));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[1]), _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask0f));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[2]), _mm256_and_si256(r1, mask0f));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[3]), _mm256_and_si256(_mm256_srli_epi16(r1, 4), mask0f));
    } else {
        const __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 16));
        const uint8_t* ql = bp + 48;
        __m256i u0, u1, u2, u3;
        vnni_unpack32_q5_k_pair(ql, c0,     vh, mask0f, v16, u0, u1);
        vnni_unpack32_q5_k_pair(ql, c0 + 1, vh, mask0f, v16, u2, u3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0]), u0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[1]), u1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[2]), u2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[3]), u3);
    }
}

template<uint32_t T>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void gemm_rows_avx512_vnni_4x8_k(const uint8_t* __restrict__ base, size_t rb, int K,
                                        int r0, int r1, int n_tokens,
                                        float* const* __restrict__ ys, bool add_to_out, float scale,
                                        const PackedActQ8_8* __restrict__ px) {
    static_assert(T == GGML_Q4_K || T == GGML_Q5_K);
    constexpr size_t blk_b = (T == GGML_Q4_K) ? 144ULL : 176ULL;
    const int nb256 = K >> 8;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i v16    = _mm256_set1_epi8(16);
    const __m256i z256   = _mm256_setzero_si256();
    const __m256  vscale = _mm256_set1_ps(scale);
    alignas(64) uint32_t w4[4][4][8]; // 512B half-block tile (8 L1 cache lines!)
    alignas(32) float    wd[4][8];
    alignas(32) float    wm[4][8];
    alignas(32) float    ytmp[8];

#define ORO_4X8_EMIT_K(ROW_IDX, VEC) do { \
    __m256 vv_ = (scale != 1.0f) ? _mm256_mul_ps((VEC), vscale) : (VEC); \
    _mm256_store_ps(ytmp, vv_); \
    if (add_to_out) { for (int j_ = 0; j_ < n_tokens; ++j_) ys[j_][ROW_IDX] += ytmp[j_]; } \
    else            { for (int j_ = 0; j_ < n_tokens; ++j_) ys[j_][ROW_IDX]  = ytmp[j_]; } \
} while (0)

    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* rp[4] = {
            base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
            base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
        };
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps(), c33 = _mm256_setzero_ps();

        for (int b = 0; b < nb256; ++b) {
            const size_t boff = (size_t)b * blk_b;
            if (b + 2 < nb256) {
                const size_t pf = 2ULL * blk_b;
                _mm_prefetch(reinterpret_cast<const char*>(rp[0] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[1] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[2] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[3] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[0] + boff + pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[1] + boff + pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[2] + boff + pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[3] + boff + pf + 64), _MM_HINT_T0);
            }
            for (int rr = 0; rr < 4; ++rr) {
                const uint8_t* bp = rp[rr] + boff;
                uint8_t sc[8], mn[8];
                unpack_scales_mins_k4(bp + 4, sc, mn);
                __m256 vd_s = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp)));
                __m256 vm_s = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp + 2)));
                _mm256_store_ps(wd[rr], _mm256_mul_ps(vd_s, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc))))));
                _mm256_store_ps(wm[rr], _mm256_mul_ps(vm_s, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn))))));
            }
            const int b32_0 = b << 3;
            for (int half = 0; half < 2; ++half) {
                const int s_base = half << 2;
                unpack128_vnni4x8_k_half<T>(rp[0] + boff, half, mask0f, v16, w4[0]);
                unpack128_vnni4x8_k_half<T>(rp[1] + boff, half, mask0f, v16, w4[1]);
                unpack128_vnni4x8_k_half<T>(rp[2] + boff, half, mask0f, v16, w4[2]);
                unpack128_vnni4x8_k_half<T>(rp[3] + boff, half, mask0f, v16, w4[3]);

#define ORO_4X8_K_SUB(L_, C0_, C1_, C2_, C3_) do { \
    const int s_ = s_base + (L_); \
    const size_t b32_ = (size_t)(b32_0 + s_); \
    const int32_t* qp_ = px->q4.data() + b32_ * 64ULL; \
    __m256i a0_ = z256, a1_ = z256, a2_ = z256, a3_ = z256; \
    for (int q_ = 0; q_ < 8; ++q_) { \
        __m256i xv_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + q_ * 8)); \
        a0_ = _mm256_dpbusd_epi32(a0_, _mm256_set1_epi32((int32_t)w4[0][L_][q_]), xv_); \
        a1_ = _mm256_dpbusd_epi32(a1_, _mm256_set1_epi32((int32_t)w4[1][L_][q_]), xv_); \
        a2_ = _mm256_dpbusd_epi32(a2_, _mm256_set1_epi32((int32_t)w4[2][L_][q_]), xv_); \
        a3_ = _mm256_dpbusd_epi32(a3_, _mm256_set1_epi32((int32_t)w4[3][L_][q_]), xv_); \
    } \
    __m256 xd_ = _mm256_loadu_ps(px->d.data() + b32_ * 8ULL); \
    __m256 xs_ = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + b32_ * 8ULL))); \
    C0_ = _mm256_fmadd_ps(xd_, _mm256_fnmadd_ps(_mm256_set1_ps(wm[0][s_]), xs_, _mm256_mul_ps(_mm256_set1_ps(wd[0][s_]), _mm256_cvtepi32_ps(a0_))), C0_); \
    C1_ = _mm256_fmadd_ps(xd_, _mm256_fnmadd_ps(_mm256_set1_ps(wm[1][s_]), xs_, _mm256_mul_ps(_mm256_set1_ps(wd[1][s_]), _mm256_cvtepi32_ps(a1_))), C1_); \
    C2_ = _mm256_fmadd_ps(xd_, _mm256_fnmadd_ps(_mm256_set1_ps(wm[2][s_]), xs_, _mm256_mul_ps(_mm256_set1_ps(wd[2][s_]), _mm256_cvtepi32_ps(a2_))), C2_); \
    C3_ = _mm256_fmadd_ps(xd_, _mm256_fnmadd_ps(_mm256_set1_ps(wm[3][s_]), xs_, _mm256_mul_ps(_mm256_set1_ps(wd[3][s_]), _mm256_cvtepi32_ps(a3_))), C3_); \
} while (0)
                ORO_4X8_K_SUB(0, c00, c10, c20, c30);
                ORO_4X8_K_SUB(1, c01, c11, c21, c31);
                ORO_4X8_K_SUB(2, c02, c12, c22, c32);
                ORO_4X8_K_SUB(3, c03, c13, c23, c33);
#undef ORO_4X8_K_SUB
            }
        }
        ORO_4X8_EMIT_K(r + 0, _mm256_add_ps(_mm256_add_ps(c00, c01), _mm256_add_ps(c02, c03)));
        ORO_4X8_EMIT_K(r + 1, _mm256_add_ps(_mm256_add_ps(c10, c11), _mm256_add_ps(c12, c13)));
        ORO_4X8_EMIT_K(r + 2, _mm256_add_ps(_mm256_add_ps(c20, c21), _mm256_add_ps(c22, c23)));
        ORO_4X8_EMIT_K(r + 3, _mm256_add_ps(_mm256_add_ps(c30, c31), _mm256_add_ps(c32, c33)));
    }
    for (; r < r1; ++r) {
        const uint8_t* rp0 = base + (size_t)r * rb;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        for (int b = 0; b < nb256; ++b) {
            const uint8_t* bp = rp0 + (size_t)b * blk_b;
            uint8_t sc[8], mn[8];
            unpack_scales_mins_k4(bp + 4, sc, mn);
            __m256 vd_s = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp)));
            __m256 vm_s = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp + 2)));
            _mm256_store_ps(wd[0], _mm256_mul_ps(vd_s, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc))))));
            _mm256_store_ps(wm[0], _mm256_mul_ps(vm_s, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn))))));
            const int b32_0 = b << 3;
            for (int half = 0; half < 2; ++half) {
                const int s_base = half << 2;
                unpack128_vnni4x8_k_half<T>(bp, half, mask0f, v16, w4[0]);
#define ORO_1X8_K_SUB(L_, C0_) do { \
    const int s_ = s_base + (L_); \
    const size_t b32_ = (size_t)(b32_0 + s_); \
    const int32_t* qp_ = px->q4.data() + b32_ * 64ULL; \
    __m256i a0_ = z256; \
    for (int q_ = 0; q_ < 8; ++q_) \
        a0_ = _mm256_dpbusd_epi32(a0_, _mm256_set1_epi32((int32_t)w4[0][L_][q_]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + q_ * 8))); \
    __m256 xd_ = _mm256_loadu_ps(px->d.data() + b32_ * 8ULL); \
    __m256 xs_ = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + b32_ * 8ULL))); \
    C0_ = _mm256_fmadd_ps(xd_, _mm256_fnmadd_ps(_mm256_set1_ps(wm[0][s_]), xs_, _mm256_mul_ps(_mm256_set1_ps(wd[0][s_]), _mm256_cvtepi32_ps(a0_))), C0_); \
} while (0)
                ORO_1X8_K_SUB(0, c0); ORO_1X8_K_SUB(1, c1); ORO_1X8_K_SUB(2, c2); ORO_1X8_K_SUB(3, c3);
#undef ORO_1X8_K_SUB
            }
        }
        ORO_4X8_EMIT_K(r, _mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3)));
    }
#undef ORO_4X8_EMIT_K
}

template<uint32_t T>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void unpack128_vnni4x8_q32_t(const uint8_t* __restrict__ bp,
                                           __m128i m0f_128, __m256i v16_256, __m256i x80_256,
                                           uint32_t w4[4][8], float wd[4], float wm[4]) {
    (void)m0f_128; (void)v16_256; (void)x80_256; (void)wm;
    if constexpr (T == GGML_Q5_0) {
        _mm_store_ps(wd, vnni_load_q5_0_d4(bp));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0]), vnni_unpack32_q5_0(bp +  0, m0f_128, v16_256));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[1]), vnni_unpack32_q5_0(bp + 22, m0f_128, v16_256));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[2]), vnni_unpack32_q5_0(bp + 44, m0f_128, v16_256));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[3]), vnni_unpack32_q5_0(bp + 66, m0f_128, v16_256));
    } else if constexpr (T == GGML_Q5_1) {
        __m128 wdv, wmv;
        vnni_load_q5_1_dm4(bp, wdv, wmv);
        _mm_store_ps(wd, wdv);
        _mm_store_ps(wm, wmv);
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0]), vnni_unpack32_q5_1(bp +  0, m0f_128, v16_256));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[1]), vnni_unpack32_q5_1(bp + 24, m0f_128, v16_256));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[2]), vnni_unpack32_q5_1(bp + 48, m0f_128, v16_256));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[3]), vnni_unpack32_q5_1(bp + 72, m0f_128, v16_256));
    } else if constexpr (T == GGML_Q8_0) {
        _mm_store_ps(wd, vnni_load_q8_0_d4(bp));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0]), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp +   2)), x80_256));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[1]), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp +  36)), x80_256));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[2]), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp +  70)), x80_256));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[3]), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 104)), x80_256));
    } else { // GGML_Q4_0
        wd[0] = _cvtsh_ss(rd_u16(bp +  0)); wd[1] = _cvtsh_ss(rd_u16(bp + 18));
        wd[2] = _cvtsh_ss(rd_u16(bp + 36)); wd[3] = _cvtsh_ss(rd_u16(bp + 54));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0]), vnni_unpack32_q4_0(bp +  2, m0f_128));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[1]), vnni_unpack32_q4_0(bp + 20, m0f_128));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[2]), vnni_unpack32_q4_0(bp + 38, m0f_128));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[3]), vnni_unpack32_q4_0(bp + 56, m0f_128));
    }
}

template<uint32_t T>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), always_inline))
static inline void unpack64_vnni4x8_q32_t(const uint8_t* __restrict__ bp,
                                          __m128i m0f_128, __m256i v16_256, __m256i x80_256,
                                          uint32_t w4[2][8], float wd[2], float wm[2]) {
    (void)m0f_128; (void)v16_256; (void)x80_256; (void)wm;
    if constexpr (T == GGML_Q5_0) {
        wd[0] = _cvtsh_ss(rd_u16(bp)); wd[1] = _cvtsh_ss(rd_u16(bp + 22));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0]), vnni_unpack32_q5_0(bp +  0, m0f_128, v16_256));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[1]), vnni_unpack32_q5_0(bp + 22, m0f_128, v16_256));
    } else if constexpr (T == GGML_Q5_1) {
        wd[0] = _cvtsh_ss(rd_u16(bp));      wm[0] = _cvtsh_ss(rd_u16(bp + 2));
        wd[1] = _cvtsh_ss(rd_u16(bp + 24)); wm[1] = _cvtsh_ss(rd_u16(bp + 26));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0]), vnni_unpack32_q5_1(bp +  0, m0f_128, v16_256));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[1]), vnni_unpack32_q5_1(bp + 24, m0f_128, v16_256));
    } else if constexpr (T == GGML_Q8_0) {
        wd[0] = _cvtsh_ss(rd_u16(bp)); wd[1] = _cvtsh_ss(rd_u16(bp + 34));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0]), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp +  2)), x80_256));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[1]), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 36)), x80_256));
    } else {
        wd[0] = _cvtsh_ss(rd_u16(bp)); wd[1] = _cvtsh_ss(rd_u16(bp + 18));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0]), vnni_unpack32_q4_0(bp +  2, m0f_128));
        _mm256_store_si256(reinterpret_cast<__m256i*>(w4[1]), vnni_unpack32_q4_0(bp + 20, m0f_128));
    }
}

template<uint32_t T>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void gemm_rows_avx512_vnni_4x8_q32(const uint8_t* __restrict__ base, size_t rb, int K,
                                          int r0, int r1, const ActQ8* const* __restrict__ xs, int n_tokens,
                                          float* const* __restrict__ ys, bool add_to_out, float scale,
                                          const PackedActQ8_8* __restrict__ px) {
    static_assert(T == GGML_Q5_0 || T == GGML_Q5_1 || T == GGML_Q8_0 || T == GGML_Q4_0);
    constexpr size_t blk32_b = (T == GGML_Q5_0) ? 22ULL : (T == GGML_Q5_1) ? 24ULL : (T == GGML_Q8_0) ? 34ULL : 18ULL;
    constexpr int shift_bits = (T == GGML_Q5_0) ? 4 : (T == GGML_Q8_0) ? 7 : 3;
    const int nb32 = K >> 5;
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m256i v16_256 = _mm256_set1_epi8(16);
    const __m256i x80_256 = _mm256_set1_epi8((char)0x80);
    const __m256i z256    = _mm256_setzero_si256();
    alignas(64) uint32_t w4[4][4][8];
    alignas(16) float    wd[4][4];
    alignas(16) float    wm[4][4];
    (void)shift_bits;

    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* rp0 = base + (size_t)(r + 0) * rb;
        const uint8_t* rp1 = base + (size_t)(r + 1) * rb;
        const uint8_t* rp2 = base + (size_t)(r + 2) * rb;
        const uint8_t* rp3 = base + (size_t)(r + 3) * rb;
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps(), c33 = _mm256_setzero_ps();

        int b = 0;
        for (; b + 3 < nb32; b += 4) {
            const size_t boff = (size_t)b * blk32_b;
            if (b + 8 < nb32) {
                const size_t pf = 8ULL * blk32_b;
                _mm_prefetch(reinterpret_cast<const char*>(rp0 + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp1 + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp2 + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp3 + boff + pf), _MM_HINT_T0);
                if constexpr (blk32_b >= 22) {
                    _mm_prefetch(reinterpret_cast<const char*>(rp0 + boff + pf + 64), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(rp1 + boff + pf + 64), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(rp2 + boff + pf + 64), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(rp3 + boff + pf + 64), _MM_HINT_T0);
                }
            }
            unpack128_vnni4x8_q32_t<T>(rp0 + boff, m0f_128, v16_256, x80_256, w4[0], wd[0], wm[0]);
            unpack128_vnni4x8_q32_t<T>(rp1 + boff, m0f_128, v16_256, x80_256, w4[1], wd[1], wm[1]);
            unpack128_vnni4x8_q32_t<T>(rp2 + boff, m0f_128, v16_256, x80_256, w4[2], wd[2], wm[2]);
            unpack128_vnni4x8_q32_t<T>(rp3 + boff, m0f_128, v16_256, x80_256, w4[3], wd[3], wm[3]);

#define ORO_4X8_Q32_SUB(S_, C0_, C1_, C2_, C3_) do { \
    const size_t b32_ = (size_t)(b + (S_)); \
    const int32_t* qp_ = px->q4.data() + b32_ * 64ULL; \
    __m256i a0_ = z256, a1_ = z256, a2_ = z256, a3_ = z256; \
    for (int q_ = 0; q_ < 8; ++q_) { \
        __m256i xv_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + q_ * 8)); \
        a0_ = _mm256_dpbusd_epi32(a0_, _mm256_set1_epi32((int32_t)w4[0][S_][q_]), xv_); \
        a1_ = _mm256_dpbusd_epi32(a1_, _mm256_set1_epi32((int32_t)w4[1][S_][q_]), xv_); \
        a2_ = _mm256_dpbusd_epi32(a2_, _mm256_set1_epi32((int32_t)w4[2][S_][q_]), xv_); \
        a3_ = _mm256_dpbusd_epi32(a3_, _mm256_set1_epi32((int32_t)w4[3][S_][q_]), xv_); \
    } \
    __m256  xd_ = _mm256_loadu_ps(px->d.data() + b32_ * 8ULL); \
    __m256i si_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + b32_ * 8ULL)); \
    if constexpr (T == GGML_Q5_1) { \
        __m256 xs_ = _mm256_cvtepi32_ps(si_); \
        C0_ = _mm256_fmadd_ps(xd_, _mm256_fmadd_ps(_mm256_set1_ps(wd[0][S_]), _mm256_cvtepi32_ps(a0_), _mm256_mul_ps(_mm256_set1_ps(wm[0][S_]), xs_)), C0_); \
        C1_ = _mm256_fmadd_ps(xd_, _mm256_fmadd_ps(_mm256_set1_ps(wd[1][S_]), _mm256_cvtepi32_ps(a1_), _mm256_mul_ps(_mm256_set1_ps(wm[1][S_]), xs_)), C1_); \
        C2_ = _mm256_fmadd_ps(xd_, _mm256_fmadd_ps(_mm256_set1_ps(wd[2][S_]), _mm256_cvtepi32_ps(a2_), _mm256_mul_ps(_mm256_set1_ps(wm[2][S_]), xs_)), C2_); \
        C3_ = _mm256_fmadd_ps(xd_, _mm256_fmadd_ps(_mm256_set1_ps(wd[3][S_]), _mm256_cvtepi32_ps(a3_), _mm256_mul_ps(_mm256_set1_ps(wm[3][S_]), xs_)), C3_); \
    } else { \
        __m256i adj_ = _mm256_slli_epi32(si_, shift_bits); \
        C0_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[0][S_]), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a0_, adj_)), C0_); \
        C1_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[1][S_]), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a1_, adj_)), C1_); \
        C2_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[2][S_]), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a2_, adj_)), C2_); \
        C3_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[3][S_]), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a3_, adj_)), C3_); \
    } \
} while (0)
            ORO_4X8_Q32_SUB(0, c00, c10, c20, c30);
            ORO_4X8_Q32_SUB(1, c01, c11, c21, c31);
            ORO_4X8_Q32_SUB(2, c02, c12, c22, c32);
            ORO_4X8_Q32_SUB(3, c03, c13, c23, c33);
        }
        if (b + 1 < nb32) {
            const size_t boff = (size_t)b * blk32_b;
            unpack64_vnni4x8_q32_t<T>(rp0 + boff, m0f_128, v16_256, x80_256, w4[0], wd[0], wm[0]);
            unpack64_vnni4x8_q32_t<T>(rp1 + boff, m0f_128, v16_256, x80_256, w4[1], wd[1], wm[1]);
            unpack64_vnni4x8_q32_t<T>(rp2 + boff, m0f_128, v16_256, x80_256, w4[2], wd[2], wm[2]);
            unpack64_vnni4x8_q32_t<T>(rp3 + boff, m0f_128, v16_256, x80_256, w4[3], wd[3], wm[3]);
            ORO_4X8_Q32_SUB(0, c00, c10, c20, c30);
            ORO_4X8_Q32_SUB(1, c01, c11, c21, c31);
            b += 2;
        }
#undef ORO_4X8_Q32_SUB
        alignas(32) float vals[4][8];
        _mm256_store_ps(vals[0], _mm256_add_ps(_mm256_add_ps(c00, c01), _mm256_add_ps(c02, c03)));
        _mm256_store_ps(vals[1], _mm256_add_ps(_mm256_add_ps(c10, c11), _mm256_add_ps(c12, c13)));
        _mm256_store_ps(vals[2], _mm256_add_ps(_mm256_add_ps(c20, c21), _mm256_add_ps(c22, c23)));
        _mm256_store_ps(vals[3], _mm256_add_ps(_mm256_add_ps(c30, c31), _mm256_add_ps(c32, c33)));
        if (b < nb32) {
            const uint8_t* rps[4] = { rp0, rp1, rp2, rp3 };
            for (int rr = 0; rr < 4; ++rr)
                vnni_scalar_tail_q32_row<T>(rps[rr] + (size_t)b * blk32_b, b, xs, n_tokens, vals[rr]);
        }
        for (int rr = 0; rr < 4; ++rr) {
            if (add_to_out) {
                if (scale == 1.0f) { for (int j = 0; j < n_tokens; ++j) ys[j][r + rr] += vals[rr][j]; }
                else               { for (int j = 0; j < n_tokens; ++j) ys[j][r + rr] += vals[rr][j] * scale; }
            } else {
                if (scale == 1.0f) { for (int j = 0; j < n_tokens; ++j) ys[j][r + rr]  = vals[rr][j]; }
                else               { for (int j = 0; j < n_tokens; ++j) ys[j][r + rr]  = vals[rr][j] * scale; }
            }
        }
    }
    for (; r < r1; ++r) {
        const uint8_t* rp = base + (size_t)r * rb;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        int b = 0;
        for (; b + 3 < nb32; b += 4) {
            unpack128_vnni4x8_q32_t<T>(rp + (size_t)b * blk32_b, m0f_128, v16_256, x80_256, w4[0], wd[0], wm[0]);
#define ORO_1X8_Q32_SUB(S_, C0_) do { \
    const size_t b32_ = (size_t)(b + (S_)); \
    const int32_t* qp_ = px->q4.data() + b32_ * 64ULL; \
    __m256i a0_ = z256; \
    for (int q_ = 0; q_ < 8; ++q_) \
        a0_ = _mm256_dpbusd_epi32(a0_, _mm256_set1_epi32((int32_t)w4[0][S_][q_]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + q_ * 8))); \
    __m256  xd_ = _mm256_loadu_ps(px->d.data() + b32_ * 8ULL); \
    __m256i si_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + b32_ * 8ULL)); \
    if constexpr (T == GGML_Q5_1) { \
        C0_ = _mm256_fmadd_ps(xd_, _mm256_fmadd_ps(_mm256_set1_ps(wd[0][S_]), _mm256_cvtepi32_ps(a0_), _mm256_mul_ps(_mm256_set1_ps(wm[0][S_]), _mm256_cvtepi32_ps(si_))), C0_); \
    } else { \
        C0_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[0][S_]), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a0_, _mm256_slli_epi32(si_, shift_bits))), C0_); \
    } \
} while (0)
            ORO_1X8_Q32_SUB(0, c0); ORO_1X8_Q32_SUB(1, c1); ORO_1X8_Q32_SUB(2, c2); ORO_1X8_Q32_SUB(3, c3);
        }
        if (b + 1 < nb32) {
            unpack64_vnni4x8_q32_t<T>(rp + (size_t)b * blk32_b, m0f_128, v16_256, x80_256, w4[0], wd[0], wm[0]);
            ORO_1X8_Q32_SUB(0, c0); ORO_1X8_Q32_SUB(1, c1);
            b += 2;
        }
#undef ORO_1X8_Q32_SUB
        alignas(32) float vals[8];
        _mm256_store_ps(vals, _mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3)));
        if (b < nb32) vnni_scalar_tail_q32_row<T>(rp + (size_t)b * blk32_b, b, xs, n_tokens, vals);
        if (add_to_out) {
            if (scale == 1.0f) { for (int j = 0; j < n_tokens; ++j) ys[j][r] += vals[j]; }
            else               { for (int j = 0; j < n_tokens; ++j) ys[j][r] += vals[j] * scale; }
        } else {
            if (scale == 1.0f) { for (int j = 0; j < n_tokens; ++j) ys[j][r]  = vals[j]; }
            else               { for (int j = 0; j < n_tokens; ++j) ys[j][r]  = vals[j] * scale; }
        }
    }
}

// Zero-HSum Native-256-bit 2x8 AVX-512 VNNI Q6_K GEMM for B=5..8 (16 YMM accs, ZERO spills, 0.000e+00 vs B=1!)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void gemm_rows_avx512_vnni_4x8_q6k(const uint8_t* __restrict__ base, size_t rb, int K,
                                          int r0, int r1, int n_tokens,
                                          float* const* __restrict__ ys, bool add_to_out, float scale,
                                          const PackedActQ8_8* __restrict__ px) {
    const int nb256 = K >> 8;
    const __m256i m0f    = _mm256_set1_epi8(0x0F);
    const __m256i m03    = _mm256_set1_epi8(0x03);
    const __m256i z256   = _mm256_setzero_si256();
    const __m256  vscale = _mm256_set1_ps(scale);
    alignas(64) uint32_t w4[2][8][4]; // 2 rows x 8 16-elem subblocks x 4 dwords = 256B!
    alignas(32) float    fsc[2][8];

#define ORO_4X8_EMIT_Q6K(ROW_IDX_, C0_, C1_, C2_, C3_, C4_, C5_, C6_, C7_) \
    vnni_emit_4x8_row(ys, (ROW_IDX_), n_tokens, add_to_out, scale, vscale, \
        _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(C0_, C1_), _mm256_add_ps(C2_, C3_)), \
                      _mm256_add_ps(_mm256_add_ps(C4_, C5_), _mm256_add_ps(C6_, C7_))))

    int r = r0;
    for (; r + 2 <= r1; r += 2) {
        const uint8_t* rp0 = base + (size_t)(r + 0) * rb;
        const uint8_t* rp1 = base + (size_t)(r + 1) * rb;
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
        __m256 c04 = _mm256_setzero_ps(), c05 = _mm256_setzero_ps(), c06 = _mm256_setzero_ps(), c07 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
        __m256 c14 = _mm256_setzero_ps(), c15 = _mm256_setzero_ps(), c16 = _mm256_setzero_ps(), c17 = _mm256_setzero_ps();

        for (int b = 0; b < nb256; ++b) {
            const size_t boff = (size_t)b * 210ULL;
            const uint8_t* bp0 = rp0 + boff;
            const uint8_t* bp1 = rp1 + boff;
            if (b + 2 < nb256) {
                _mm_prefetch(reinterpret_cast<const char*>(bp0 + 420), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(bp1 + 420), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(bp0 + 484), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(bp1 + 484), _MM_HINT_T0);
            }
            const __m256 vd0 = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp0 + 208)));
            const __m256 vd1 = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp1 + 208)));
            for (int h = 0; h < 2; ++h) {
                const int b32 = (b << 3) + (h << 2);
                const uint8_t* bps[2] = { bp0, bp1 };
                const __m256   vds[2] = { vd0, vd1 };
                for (int rr = 0; rr < 2; ++rr) {
                    const uint8_t* ql = bps[rr] + (h << 6);
                    const uint8_t* qh = bps[rr] + 128 + (h << 5);
                    const int8_t*  sc = reinterpret_cast<const int8_t*>(bps[rr] + 192 + (h << 3));
                    __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql +  0));
                    __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                    __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(w4[rr][0]), _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(w4[rr][2]), _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(w4[rr][4]), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4)));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(w4[rr][6]), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4)));
                    _mm256_store_ps(fsc[rr], _mm256_mul_ps(vds[rr], _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc))))));
                }
#define ORO_2X8_Q6K_S(S_, C0_, C1_) do { \
    const size_t bi_ = (size_t)(b32 + ((S_) >> 1)); \
    const size_t s16i_ = (bi_ << 1) + ((S_) & 1); \
    const int32_t* qp_ = px->q4.data() + bi_ * 64ULL + (((S_) & 1) * 32ULL); \
    __m256i a0_ = z256, a1_ = z256; \
    for (int q_ = 0; q_ < 4; ++q_) { \
        __m256i xv_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + q_ * 8)); \
        a0_ = _mm256_dpbusd_epi32(a0_, _mm256_set1_epi32((int32_t)w4[0][S_][q_]), xv_); \
        a1_ = _mm256_dpbusd_epi32(a1_, _mm256_set1_epi32((int32_t)w4[1][S_][q_]), xv_); \
    } \
    __m256  xd_ = _mm256_loadu_ps(px->d.data() + bi_ * 8ULL); \
    __m256i s5_ = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s16.data() + s16i_ * 8ULL)), 5); \
    C0_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(fsc[0][S_]), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a0_, s5_)), C0_); \
    C1_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(fsc[1][S_]), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a1_, s5_)), C1_); \
} while (0)
                ORO_2X8_Q6K_S(0, c00, c10); ORO_2X8_Q6K_S(1, c01, c11);
                ORO_2X8_Q6K_S(2, c02, c12); ORO_2X8_Q6K_S(3, c03, c13);
                ORO_2X8_Q6K_S(4, c04, c14); ORO_2X8_Q6K_S(5, c05, c15);
                ORO_2X8_Q6K_S(6, c06, c16); ORO_2X8_Q6K_S(7, c07, c17);
#undef ORO_2X8_Q6K_S
            }
        }
        ORO_4X8_EMIT_Q6K(r + 0, c00, c01, c02, c03, c04, c05, c06, c07);
        ORO_4X8_EMIT_Q6K(r + 1, c10, c11, c12, c13, c14, c15, c16, c17);
    }
    for (; r < r1; ++r) {
        const uint8_t* rp0 = base + (size_t)r * rb;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        __m256 c4 = _mm256_setzero_ps(), c5 = _mm256_setzero_ps(), c6 = _mm256_setzero_ps(), c7 = _mm256_setzero_ps();
        for (int b = 0; b < nb256; ++b) {
            const uint8_t* bp0 = rp0 + (size_t)b * 210ULL;
            const __m256 vd0 = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp0 + 208)));
            for (int h = 0; h < 2; ++h) {
                const int b32 = (b << 3) + (h << 2);
                const uint8_t* ql = bp0 + (h << 6), *qh = bp0 + 128 + (h << 5);
                const int8_t*  sc = reinterpret_cast<const int8_t*>(bp0 + 192 + (h << 3));
                __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql +  0));
                __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0][0]), _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0][2]), _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0][4]), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(w4[0][6]), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4)));
                _mm256_store_ps(fsc[0], _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc))))));
#define ORO_1X8_Q6K_S(S_, C0_) do { \
    const size_t bi_ = (size_t)(b32 + ((S_) >> 1)); \
    const size_t s16i_ = (bi_ << 1) + ((S_) & 1); \
    const int32_t* qp_ = px->q4.data() + bi_ * 64ULL + (((S_) & 1) * 32ULL); \
    __m256i a0_ = z256; \
    for (int q_ = 0; q_ < 4; ++q_) \
        a0_ = _mm256_dpbusd_epi32(a0_, _mm256_set1_epi32((int32_t)w4[0][S_][q_]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + q_ * 8))); \
    __m256  xd_ = _mm256_loadu_ps(px->d.data() + bi_ * 8ULL); \
    __m256i s5_ = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s16.data() + s16i_ * 8ULL)), 5); \
    C0_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(fsc[0][S_]), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a0_, s5_)), C0_); \
} while (0)
                ORO_1X8_Q6K_S(0, c0); ORO_1X8_Q6K_S(1, c1); ORO_1X8_Q6K_S(2, c2); ORO_1X8_Q6K_S(3, c3);
                ORO_1X8_Q6K_S(4, c4); ORO_1X8_Q6K_S(5, c5); ORO_1X8_Q6K_S(6, c6); ORO_1X8_Q6K_S(7, c7);
#undef ORO_1X8_Q6K_S
            }
        }
        ORO_4X8_EMIT_Q6K(r, c0, c1, c2, c3, c4, c5, c6, c7);
    }
#undef ORO_4X8_EMIT_Q6K
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma"), noinline))
static void gemm_rows_avx512_vnni_4x8_iq4xs(const uint8_t* __restrict__ base, size_t rb, int K,
                                            int r0, int r1, int n_tokens,
                                            float* const* __restrict__ ys, bool add_to_out, float scale,
                                            const PackedActQ8_8* __restrict__ px) {
    constexpr size_t blk_b = 136ULL;
    const int nb256 = K >> 8;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i lut    = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl_u8)));
    const __m256i z256   = _mm256_setzero_si256();
    const __m256  vscale = _mm256_set1_ps(scale);
    alignas(64) uint32_t w4[4][4][8];
    alignas(32) float    wd[4][8];
    alignas(32) float    ytmp[8];

    auto unpack_half = [&](const uint8_t* bp, int half, uint32_t dst[4][8]) {
        const uint8_t* qh = bp + 8 + (half << 6);
        __m256i r01  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh +  0));
        __m256i r23  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + 32));
        __m256i lo01 = _mm256_and_si256(r01, mask0f);
        __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(r01, 4), mask0f);
        __m256i lo23 = _mm256_and_si256(r23, mask0f);
        __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(r23, 4), mask0f);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst[0]), _mm256_shuffle_epi8(lut, _mm256_permute2x128_si256(lo01, hi01, 0x20)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst[1]), _mm256_shuffle_epi8(lut, _mm256_permute2x128_si256(lo01, hi01, 0x31)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst[2]), _mm256_shuffle_epi8(lut, _mm256_permute2x128_si256(lo23, hi23, 0x20)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst[3]), _mm256_shuffle_epi8(lut, _mm256_permute2x128_si256(lo23, hi23, 0x31)));
    };

#define ORO_4X8_EMIT_IQ(ROW_IDX, VEC) do { \
    __m256 vv_ = (scale != 1.0f) ? _mm256_mul_ps((VEC), vscale) : (VEC); \
    _mm256_store_ps(ytmp, vv_); \
    if (add_to_out) { for (int j_ = 0; j_ < n_tokens; ++j_) ys[j_][ROW_IDX] += ytmp[j_]; } \
    else            { for (int j_ = 0; j_ < n_tokens; ++j_) ys[j_][ROW_IDX]  = ytmp[j_]; } \
} while (0)

    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* rp[4] = {
            base + (size_t)(r + 0) * rb, base + (size_t)(r + 1) * rb,
            base + (size_t)(r + 2) * rb, base + (size_t)(r + 3) * rb
        };
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps(), c33 = _mm256_setzero_ps();

        for (int b = 0; b < nb256; ++b) {
            const size_t boff = (size_t)b * blk_b;
            if (b + 2 < nb256) {
                const size_t pf = 2ULL * blk_b;
                _mm_prefetch(reinterpret_cast<const char*>(rp[0] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[1] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[2] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[3] + boff + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[0] + boff + pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[1] + boff + pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[2] + boff + pf + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(rp[3] + boff + pf + 64), _MM_HINT_T0);
            }
            for (int rr = 0; rr < 4; ++rr) {
                const uint8_t* bp = rp[rr] + boff;
                int8_t sc[8];
                unpack_scales_iq4_xs(bp, sc);
                __m256 vd_s = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp)));
                _mm256_store_ps(wd[rr], _mm256_mul_ps(vd_s,
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc))))));
            }
            const int b32_0 = b << 3;
            for (int half = 0; half < 2; ++half) {
                const int s_base = half << 2;
                unpack_half(rp[0] + boff, half, w4[0]);
                unpack_half(rp[1] + boff, half, w4[1]);
                unpack_half(rp[2] + boff, half, w4[2]);
                unpack_half(rp[3] + boff, half, w4[3]);

#define ORO_4X8_IQ_SUB(L_, C0_, C1_, C2_, C3_) do { \
    const int s_ = s_base + (L_); \
    const size_t b32_ = (size_t)(b32_0 + s_); \
    const int32_t* qp_ = px->q4.data() + b32_ * 64ULL; \
    __m256i a0_ = z256, a1_ = z256, a2_ = z256, a3_ = z256; \
    for (int q_ = 0; q_ < 8; ++q_) { \
        __m256i xv_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + q_ * 8)); \
        a0_ = _mm256_dpbusd_epi32(a0_, _mm256_set1_epi32((int32_t)w4[0][L_][q_]), xv_); \
        a1_ = _mm256_dpbusd_epi32(a1_, _mm256_set1_epi32((int32_t)w4[1][L_][q_]), xv_); \
        a2_ = _mm256_dpbusd_epi32(a2_, _mm256_set1_epi32((int32_t)w4[2][L_][q_]), xv_); \
        a3_ = _mm256_dpbusd_epi32(a3_, _mm256_set1_epi32((int32_t)w4[3][L_][q_]), xv_); \
    } \
    __m256  xd_  = _mm256_loadu_ps(px->d.data() + b32_ * 8ULL); \
    __m256i adj_ = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + b32_ * 8ULL)), 7); \
    C0_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[0][s_]), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a0_, adj_)), C0_); \
    C1_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[1][s_]), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a1_, adj_)), C1_); \
    C2_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[2][s_]), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a2_, adj_)), C2_); \
    C3_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[3][s_]), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a3_, adj_)), C3_); \
} while (0)
                ORO_4X8_IQ_SUB(0, c00, c10, c20, c30);
                ORO_4X8_IQ_SUB(1, c01, c11, c21, c31);
                ORO_4X8_IQ_SUB(2, c02, c12, c22, c32);
                ORO_4X8_IQ_SUB(3, c03, c13, c23, c33);
#undef ORO_4X8_IQ_SUB
            }
        }
        ORO_4X8_EMIT_IQ(r + 0, _mm256_add_ps(_mm256_add_ps(c00, c01), _mm256_add_ps(c02, c03)));
        ORO_4X8_EMIT_IQ(r + 1, _mm256_add_ps(_mm256_add_ps(c10, c11), _mm256_add_ps(c12, c13)));
        ORO_4X8_EMIT_IQ(r + 2, _mm256_add_ps(_mm256_add_ps(c20, c21), _mm256_add_ps(c22, c23)));
        ORO_4X8_EMIT_IQ(r + 3, _mm256_add_ps(_mm256_add_ps(c30, c31), _mm256_add_ps(c32, c33)));
    }
    for (; r < r1; ++r) {
        const uint8_t* rp0 = base + (size_t)r * rb;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        for (int b = 0; b < nb256; ++b) {
            const uint8_t* bp = rp0 + (size_t)b * blk_b;
            int8_t sc[8];
            unpack_scales_iq4_xs(bp, sc);
            __m256 vd_s = _mm256_set1_ps(_cvtsh_ss(rd_u16(bp)));
            _mm256_store_ps(wd[0], _mm256_mul_ps(vd_s,
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc))))));
            const int b32_0 = b << 3;
            for (int half = 0; half < 2; ++half) {
                const int s_base = half << 2;
                unpack_half(bp, half, w4[0]);
#define ORO_1X8_IQ_SUB(L_, C0_) do { \
    const int s_ = s_base + (L_); \
    const size_t b32_ = (size_t)(b32_0 + s_); \
    const int32_t* qp_ = px->q4.data() + b32_ * 64ULL; \
    __m256i a0_ = z256; \
    for (int q_ = 0; q_ < 8; ++q_) \
        a0_ = _mm256_dpbusd_epi32(a0_, _mm256_set1_epi32((int32_t)w4[0][L_][q_]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp_ + q_ * 8))); \
    __m256  xd_  = _mm256_loadu_ps(px->d.data() + b32_ * 8ULL); \
    __m256i adj_ = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(px->s32.data() + b32_ * 8ULL)), 7); \
    C0_ = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(wd[0][s_]), xd_), _mm256_cvtepi32_ps(_mm256_sub_epi32(a0_, adj_)), C0_); \
} while (0)
                ORO_1X8_IQ_SUB(0, c0); ORO_1X8_IQ_SUB(1, c1); ORO_1X8_IQ_SUB(2, c2); ORO_1X8_IQ_SUB(3, c3);
#undef ORO_1X8_IQ_SUB
            }
        }
        ORO_4X8_EMIT_IQ(r, _mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3)));
    }
#undef ORO_4X8_EMIT_IQ
}

static inline void gemm_rows_avx512_vnni_4x8(const uint8_t* __restrict__ base, size_t rb, uint32_t ggml_type, int K,
                                             int r0, int r1, const ActQ8* const* __restrict__ xs, int n_tokens,
                                             float* const* __restrict__ ys, bool add_to_out, float scale,
                                             const PackedActQ8_8* __restrict__ px) {
    switch (ggml_type) {
        case GGML_Q4_K:   gemm_rows_avx512_vnni_4x8_k<GGML_Q4_K>(base, rb, K, r0, r1, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_Q5_K:   gemm_rows_avx512_vnni_4x8_k<GGML_Q5_K>(base, rb, K, r0, r1, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_IQ4_XS: gemm_rows_avx512_vnni_4x8_iq4xs(base, rb, K, r0, r1, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_Q5_0:   gemm_rows_avx512_vnni_4x8_q32<GGML_Q5_0>(base, rb, K, r0, r1, xs, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_Q5_1:   gemm_rows_avx512_vnni_4x8_q32<GGML_Q5_1>(base, rb, K, r0, r1, xs, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_Q8_0:   gemm_rows_avx512_vnni_4x8_q32<GGML_Q8_0>(base, rb, K, r0, r1, xs, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_Q4_0:   gemm_rows_avx512_vnni_4x8_q32<GGML_Q4_0>(base, rb, K, r0, r1, xs, n_tokens, ys, add_to_out, scale, px); return;
        case GGML_Q6_K:   gemm_rows_avx512_vnni_4x8_q6k(base, rb, K, r0, r1, n_tokens, ys, add_to_out, scale, px); return;
        default: return;
    }
}

static inline void gemm_rows_avx512_vnni_dispatch(const uint8_t* base, size_t rb, uint32_t ggml_type, int K,
                                                  int r0, int r1, const ActQ8* const* xs, int n_tokens,
                                                  float* const* ys, bool add_to_out, float scale,
                                                  const void* prepacked_x = nullptr,
                                                  bool allow_small_b_pack = false) {
    // 1. Prefill batches (n_tokens >= 10, enough rows): Zero-HSum L1-tiled 6x16 AVX-512 VNNI (2,100+ GOPS/s!)
    //    Keep n_tokens <= 9 on 0-ULP bit-exact kernels for 100% lossless parity vs --no-spec!
    if (n_tokens >= 10 && (r1 - r0) >= 24 && gemm_vnni_6x16_supported(ggml_type, K)) {
        gemm_rows_avx512_vnni_6x16(base, rb, ggml_type, K, r0, r1, xs, n_tokens, ys, add_to_out, scale,
                                   static_cast<const PackedActQ8_16*>(prepacked_x));
        return;
    }
    if (n_tokens >= 10 && (r1 - r0) >= 24 && gemm_f32_prefill_supported(ggml_type, K)) {
        gemm_rows_avx512_f32_prefill(base, rb, ggml_type, K, r0, r1, xs, n_tokens, ys, add_to_out, scale,
                                     static_cast<const float*>(prepacked_x));
        return;
    }
    // 1B. Zero-HSum VNNI strictly where it wins on real Zen 4/5 silicon (large dense slices, zero spills!):
    //     - B == 4 && (r1 - r0) >= 24: Dual-Subblock 4x4 (100% 4-lane fill, -24% on wo, 0.000e+00 vs B=1!)
    //     - B == 7..8 && (r1 - r0) >= 24: Templated Zero-Branch 4x8 (88-100% 8-lane fill, 0.000e+00 vs B=1!)
    //     B=2, 3 use 4-row unrolled native-256-bit gemm_rows_avx512_vnni<B> (full 4-stream DRAM MLP, 0-ULP!);
    //     B=5, 6 and MoE micro-slices use native-256-bit 2-row gemm_rows_avx512_vnni<B>!
    if (allow_small_b_pack && (r1 - r0) >= 24 && gemm_vnni_4x8_supported(ggml_type, K)) {
        const bool is_q6k = (ggml_type == GGML_Q6_K);
        const auto* tp = static_cast<const ThreadSmallBPack*>(prepacked_x);
        const bool has_prepack_p4 = (tp && tp->p4 && tp->K == K && tp->B == n_tokens && tp->is_q6k == is_q6k);
        if (n_tokens == 4) {
            if (has_prepack_p4) {
                gemm_rows_avx512_vnni_4x4(base, rb, ggml_type, K, r0, r1, xs, n_tokens, ys, add_to_out, scale, tp->p4);
                return;
            }
            thread_local PackedActQ8_4Dual tl_px4;
            if (is_q6k) tl_px4.pack_q16(xs, n_tokens, K);
            else        tl_px4.pack_q32(xs, n_tokens, K);
            gemm_rows_avx512_vnni_4x4(base, rb, ggml_type, K, r0, r1, xs, n_tokens, ys, add_to_out, scale, &tl_px4);
            return;
        }
        if (n_tokens >= 7 && n_tokens <= 8) {
            if (tp && tp->p8 && tp->K == K && tp->B == n_tokens && (!is_q6k || tp->is_q6k)) {
                gemm_rows_avx512_vnni_4x8(base, rb, ggml_type, K, r0, r1, xs, n_tokens, ys, add_to_out, scale, tp->p8);
                return;
            }
            thread_local PackedActQ8_8 tl_px8;
            tl_px8.pack(xs, n_tokens, K, is_q6k);
            gemm_rows_avx512_vnni_4x8(base, rb, ggml_type, K, r0, r1, xs, n_tokens, ys, add_to_out, scale, &tl_px8);
            return;
        }
    }
    // 2. Single-token (B=1), B=2,3,5,6 & MoE slices: native-256-bit zero-512-glue AVX-512 VNNI
    const int r_tile = (n_tokens <= 8) ? (r1 - r0) : 64;
    if (r_tile <= 0) return;
    for (int rb0 = r0; rb0 < r1; rb0 += r_tile) {
        const int rb1 = std::min(r1, rb0 + r_tile);
        int off = 0;
        while (off < n_tokens) {
            const int cur = std::min(8, n_tokens - off);
            switch (cur) {
                case 8: gemm_rows_avx512_vnni<8>(base, rb, ggml_type, K, rb0, rb1, xs + off, ys, off, add_to_out, scale); break;
                case 7: gemm_rows_avx512_vnni<7>(base, rb, ggml_type, K, rb0, rb1, xs + off, ys, off, add_to_out, scale); break;
                case 6: gemm_rows_avx512_vnni<6>(base, rb, ggml_type, K, rb0, rb1, xs + off, ys, off, add_to_out, scale); break;
                case 5: gemm_rows_avx512_vnni<5>(base, rb, ggml_type, K, rb0, rb1, xs + off, ys, off, add_to_out, scale); break;
                case 4: gemm_rows_avx512_vnni<4>(base, rb, ggml_type, K, rb0, rb1, xs + off, ys, off, add_to_out, scale); break;
                case 3: gemm_rows_avx512_vnni<3>(base, rb, ggml_type, K, rb0, rb1, xs + off, ys, off, add_to_out, scale); break;
                case 2: gemm_rows_avx512_vnni<2>(base, rb, ggml_type, K, rb0, rb1, xs + off, ys, off, add_to_out, scale); break;
                default: gemm_rows_avx512_vnni<1>(base, rb, ggml_type, K, rb0, rb1, xs + off, ys, off, add_to_out, scale); break;
            }
            off += cur;
        }
    }
}
#endif

static inline void cpu_gemm_batch_row_range(const MatrixView& W, int r0, int r1,
                                            const ActQ8* const* xs, int n_tokens,
                                            float* const* ys, bool add_to_out = false, float scale = 1.0f,
                                            const void* prepacked_x = nullptr) {
    if (!W.valid() || n_tokens <= 0) return;
    if (r0 < 0) r0 = 0;
    if (r1 > W.N) r1 = W.N;
    if (r0 >= r1) return;

    if (W.repacked && W.repacked->valid()) {
        const RepackedMatrix& RM = *W.repacked;
        const int t0 = r0 >> 2;
        const int t1 = ((r1 - 1) >> 2) + 1;
        for (int ti = t0; ti < t1; ++ti) {
            const int tile_r0 = ti << 2;
            int off = 0;
            while (off < n_tokens) {
                const int cur = std::min(8, n_tokens - off);
                auto run_b = [&](auto ic) {
                    constexpr int BB = ic.value;
                    float out4[4][BB];
                    dot4xB_repacked_tile<BB>(RM, ti, xs + off, out4);
                    for (int r = 0; r < 4; ++r) {
                        const int row = tile_r0 + r;
                        if (row < r0 || row >= r1) continue;
                        for (int b = 0; b < BB; ++b) {
                            float v = out4[r][b] * scale;
                            if (add_to_out) ys[off + b][row] += v;
                            else            ys[off + b][row]  = v;
                        }
                    }
                };
                switch (cur) {
                    case 8: run_b(std::integral_constant<int, 8>{}); break;
                    case 7: run_b(std::integral_constant<int, 7>{}); break;
                    case 6: run_b(std::integral_constant<int, 6>{}); break;
                    case 5: run_b(std::integral_constant<int, 5>{}); break;
                    case 4: run_b(std::integral_constant<int, 4>{}); break;
                    case 3: run_b(std::integral_constant<int, 3>{}); break;
                    case 2: run_b(std::integral_constant<int, 2>{}); break;
                    default: run_b(std::integral_constant<int, 1>{}); break;
                }
                off += cur;
            }
        }
        return;
    }

    const size_t rb = (W.row_stride > 0) ? W.row_stride : quant_row_bytes(W.ggml_type, W.K);

#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_vnni() &&
        (gemm_rows_avx512_vnni_supported(W.ggml_type) ||
         (n_tokens >= 10 && (r1 - r0) >= 24 && gemm_f32_prefill_supported(W.ggml_type, W.K)))) {
        gemm_rows_avx512_vnni_dispatch(W.raw, rb, W.ggml_type, W.K, r0, r1, xs, n_tokens, ys, add_to_out, scale,
                                       prepacked_x, /*allow_small_b_pack=*/true);
        return;
    }
#endif
    (void)prepacked_x;

    if (n_tokens == 1) {
        const ActQ8& x0 = *xs[0];
        float* y0 = ys[0];
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            float out4[4];
            dot4x1_raw(W.raw + (size_t)r * rb, rb, W.ggml_type, W.K, x0, out4);
            if (add_to_out) {
                if (scale == 1.0f) {
                    y0[r + 0] += out4[0]; y0[r + 1] += out4[1]; y0[r + 2] += out4[2]; y0[r + 3] += out4[3];
                } else {
                    y0[r + 0] += out4[0] * scale; y0[r + 1] += out4[1] * scale;
                    y0[r + 2] += out4[2] * scale; y0[r + 3] += out4[3] * scale;
                }
            } else {
                if (scale == 1.0f) {
                    y0[r + 0] = out4[0]; y0[r + 1] = out4[1]; y0[r + 2] = out4[2]; y0[r + 3] = out4[3];
                } else {
                    y0[r + 0] = out4[0] * scale; y0[r + 1] = out4[1] * scale;
                    y0[r + 2] = out4[2] * scale; y0[r + 3] = out4[3] * scale;
                }
            }
        }
        for (; r < r1; ++r) {
            float v = 0.0f;
            dot1xM_raw(W.raw + (size_t)r * rb, W.ggml_type, W.K, xs, 1, &v);
            v *= scale;
            if (add_to_out) y0[r] += v; else y0[r] = v;
        }
        return;
    }

    float tmp_stk[64];
    std::vector<float> tmp_dyn;
    float* tmp = tmp_stk;
    if (n_tokens > 64) { tmp_dyn.resize((size_t)n_tokens); tmp = tmp_dyn.data(); }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* rp = W.raw + (size_t)r * rb;
        if (r + 2 < r1) OROCHI_PREFETCH(rp + 2 * rb);
        dot1xM_raw(rp, W.ggml_type, W.K, xs, n_tokens, tmp);
        if (add_to_out) {
            if (scale == 1.0f) {
                for (int t = 0; t < n_tokens; ++t) ys[t][r] += tmp[t];
            } else {
                for (int t = 0; t < n_tokens; ++t) ys[t][r] += tmp[t] * scale;
            }
        } else {
            if (scale == 1.0f) {
                for (int t = 0; t < n_tokens; ++t) ys[t][r] = tmp[t];
            } else {
                for (int t = 0; t < n_tokens; ++t) ys[t][r] = tmp[t] * scale;
            }
        }
    }
}

static inline void cpu_gemm_batch_slice(const MatrixView& W, int tid, int nt,
                                        const ActQ8* const* xs, int n_tokens,
                                        float* const* ys, bool add_to_out = false, float scale = 1.0f,
                                        const void* prepacked_x = nullptr) {
    if (!W.valid() || n_tokens <= 0) return;
    int r0, r1;
    if (W.repacked && W.repacked->valid()) {
        const int n_tiles = (W.repacked->N + 3) >> 2;
        r0 = ((tid * n_tiles) / nt) << 2;
        r1 = std::min(W.repacked->N, (((tid + 1) * n_tiles) / nt) << 2);
    } else {
        r0 = (tid * W.N) / nt;
        r1 = ((tid + 1) * W.N) / nt;
    }
    cpu_gemm_batch_row_range(W, r0, r1, xs, n_tokens, ys, add_to_out, scale, prepacked_x);
}

static inline void cpu_gemm_batch(CpuPool& pool, const MatrixView& W,
                                  const ActQ8* const* xs, int n_tokens,
                                  float* const* ys, bool add_to_out = false, float scale = 1.0f) {
    if (!W.valid() || n_tokens <= 0) return;
    const void* prepacked_x = nullptr;
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    thread_local PackedActQ8_16 tl_vnni_pack;
    thread_local std::vector<float> tl_f32_pack;
    if (!W.repacked && cpu_has_avx512_vnni()) {
        const int nt_eff = std::max(1, pool.n_threads);
        if (n_tokens >= 10 && W.N >= 24 * nt_eff) {
            if (gemm_vnni_6x16_supported(W.ggml_type, W.K)) {
                tl_vnni_pack.pack(xs, n_tokens, W.K);
                prepacked_x = &tl_vnni_pack;
            } else if (gemm_f32_prefill_supported(W.ggml_type, W.K)) {
                const float* pf = nullptr;
                pack_xhat_f32_16(xs, n_tokens, W.K, true, tl_f32_pack, pf);
                prepacked_x = pf;
            }
        }
    }
#endif
    pool.run([&](int tid, int nt) {
        cpu_gemm_batch_slice(W, tid, nt, xs, n_tokens, ys, add_to_out, scale, prepacked_x);
    });
}

struct MultiGemmJob {
    const MatrixView* W = nullptr;
    float* const* ys = nullptr;
};

static inline void cpu_gemm_batch_multi(CpuPool& pool, const MultiGemmJob* jobs, int n_jobs,
                                        const ActQ8* const* xs, int n_tokens) {
    if (n_jobs <= 0 || n_tokens <= 0) return;
    const void* prepacked_vnni = nullptr;
    int pack_k = 0;
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    thread_local PackedActQ8_16 tl_vnni_pack_multi;
    int small_k = 0;
    bool small_has_q6k = false;
    bool small_has_non_q6k = false;
    if (cpu_has_avx512_vnni()) {
        const int nt_eff = std::max(1, pool.n_threads);
        if (n_tokens >= 10) {
            for (int j = 0; j < n_jobs; ++j) {
                if (jobs[j].W && jobs[j].W->valid() && !jobs[j].W->repacked &&
                    jobs[j].W->N >= 24 * nt_eff &&
                    gemm_vnni_6x16_supported(jobs[j].W->ggml_type, jobs[j].W->K)) {
                    pack_k = jobs[j].W->K;
                    break;
                }
            }
            if (pack_k > 0) {
                tl_vnni_pack_multi.pack(xs, n_tokens, pack_k);
                prepacked_vnni = &tl_vnni_pack_multi;
            }
        } else if ((n_tokens == 4 || n_tokens == 7 || n_tokens == 8) && n_jobs >= 2) {
            for (int j = 0; j < n_jobs; ++j) {
                if (jobs[j].W && jobs[j].W->valid() && !jobs[j].W->repacked &&
                    jobs[j].W->N >= 24 * nt_eff &&
                    gemm_vnni_4x8_supported(jobs[j].W->ggml_type, jobs[j].W->K)) {
                    if (small_k == 0) small_k = jobs[j].W->K;
                    if (jobs[j].W->K == small_k) {
                        if (jobs[j].W->ggml_type == GGML_Q6_K) small_has_q6k = true;
                        else                                   small_has_non_q6k = true;
                    }
                }
            }
        }
    }
#endif
    pool.run([&](int tid, int nt) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
        ThreadSmallBPack local_pack{};
        const void* tl_px = nullptr;
        if (small_k > 0) {
            if (n_tokens == 4) {
                thread_local PackedActQ8_4Dual tl_p4;
                if (small_has_non_q6k && !small_has_q6k) {
                    tl_p4.pack_q32(xs, n_tokens, small_k);
                    local_pack = { &tl_p4, nullptr, small_k, n_tokens, false };
                    tl_px = &local_pack;
                } else if (small_has_q6k && !small_has_non_q6k) {
                    tl_p4.pack_q16(xs, n_tokens, small_k);
                    local_pack = { &tl_p4, nullptr, small_k, n_tokens, true };
                    tl_px = &local_pack;
                }
            } else {
                thread_local PackedActQ8_8 tl_p8;
                tl_p8.pack(xs, n_tokens, small_k, small_has_q6k);
                local_pack = { nullptr, &tl_p8, small_k, n_tokens, small_has_q6k };
                tl_px = &local_pack;
            }
        }
#endif
        for (int j = 0; j < n_jobs; ++j) {
            if (jobs[j].W && jobs[j].W->valid() && jobs[j].ys) {
                const void* px = (prepacked_vnni && jobs[j].W->K == pack_k && jobs[j].W->ggml_type != GGML_F32)
                                     ? prepacked_vnni : nullptr;
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
                if (!px && tl_px && jobs[j].W->K == small_k) px = tl_px;
#endif
                cpu_gemm_batch_slice(*jobs[j].W, tid, nt, xs, n_tokens, jobs[j].ys, false, 1.0f, px);
            }
        }
    });
}

static inline void cpu_gemv(CpuPool& pool, const MatrixView& W, const ActQ8& xq,
                            float* y, bool add_to_out = false, float scale = 1.0f) {
    const ActQ8* xp = &xq;
    float* yp = y;
    cpu_gemm_batch(pool, W, &xp, 1, &yp, add_to_out, scale);
}

// ============================================================================
// CRITICAL: Zero-Alloc, Deterministic Grouped Batched Sparse-MoE Execution
//
// Guarantees:
//   1. Each active expert's gate, up, down weights are read from RAM ONCE across all K tokens!
//   2. ZERO per-layer / per-thread heap allocations in steady state (all scratch pre-owned in MoeScratch).
//   3. 100% deterministic ascending-expert-ID reduction -> 0-ULP bit-exact K=1 vs K=6 speculative!
//   4. Stage 2 streams sequentially per expert (`gi` outer, `h` inner) with 4-row unrolling!
// ============================================================================
struct ExpertWeightSlice {
    const uint8_t* gate = nullptr;
    const uint8_t* up   = nullptr;
    const uint8_t* down = nullptr;
    uint32_t gate_type = 0;
    uint32_t up_type   = 0;
    uint32_t down_type = 0;
    size_t gate_rb = 0;
    size_t up_rb   = 0;
    size_t down_rb = 0;
};

// 64-byte cache-line aligned allocator for parallel-written scratch buffers
// (eliminates cross-core/cross-socket boundary false sharing on 32-128C CPUs!).
template <typename T, size_t Align = 64>
struct AlignedAllocator {
    using value_type = T;
    AlignedAllocator() noexcept = default;
    template <typename U>
    AlignedAllocator(const AlignedAllocator<U, Align>&) noexcept {}
    template <typename U>
    struct rebind { using other = AlignedAllocator<U, Align>; };
    T* allocate(size_t n) {
        if (n == 0) return nullptr;
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(Align)));
    }
    void deallocate(T* p, size_t) noexcept {
        if (p) ::operator delete(p, std::align_val_t(Align));
    }
    template <typename U>
    bool operator==(const AlignedAllocator<U, Align>&) const noexcept { return true; }
    template <typename U>
    bool operator!=(const AlignedAllocator<U, Align>&) const noexcept { return false; }
};
using AlignedFloatVec = std::vector<float, AlignedAllocator<float, 64>>;

struct alignas(64) MoeThreadScratch {
    std::vector<float> mid_buf;
    std::vector<float> up_buf;
    AlignedFloatVec    out_local;
    std::vector<ActQ8> mid_q;
    std::vector<const ActQ8*> x_ptrs;
    std::vector<const ActQ8*> m_ptrs;
    std::vector<float*> g_ptrs, u_ptrs, d_ptrs;
    std::vector<float> g_tmp, u_tmp, d_tmp;
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    PackedActQ8_16    vnni_pack;
    PackedActQ8_4Dual vnni_p4;
    PackedActQ8_8     vnni_p8;
#endif
};

struct MoeScratch {
    struct TokAssign { int tok; float wt; };
    struct ExpertGroup { int eid; int start; int count; };

    std::vector<ActQ8> xq_in;
    std::vector<std::pair<int, TokAssign>> sorted_pairs;
    std::vector<ExpertGroup> groups;
    std::vector<int> dispatch_order;
    std::vector<TokAssign> assigns;
    std::vector<ExpertWeightSlice> ews;

    // Single-barrier deterministic per-assignment output buffer [total_assigns * H] (64B-aligned!)
    AlignedFloatVec assign_out;
    std::vector<MoeThreadScratch> tls;

    // 2-stage fallback & wave-tail balancing scratch (64B-aligned!)
    AlignedFloatVec mid_stage;
    std::vector<ActQ8> mid_xq;
    std::vector<int>   tail_assign_off;
    std::vector<int>   s1_blk_bounds;
};

static inline void vec_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int N, float scale);

template<typename ExpertLookupFn, typename ExtraJobFn = std::nullptr_t, typename Stage2PostFn = std::nullptr_t>
static inline void cpu_moe_experts_batched(
    CpuPool& pool,
    int n_tokens,
    int H,
    int I,
    int top_k,
    bool use_gelu,
    const float* x_in,
    const int* expert_ids,
    const float* expert_w,
    float* out_acc,
    ExpertLookupFn&& lookup_expert,
    MoeScratch& scratch,
    ExtraJobFn&& extra_job = nullptr,
    const ActQ8* prequant_x = nullptr,
    Stage2PostFn&& stage2_post = nullptr,
    bool zero_out_in_stage2 = false)
{
    constexpr bool has_stage2_post = !std::is_same_v<std::decay_t<Stage2PostFn>, std::nullptr_t>;
    if constexpr (!has_stage2_post) { (void)stage2_post; }

    // Helper: 4-float (16B) SIMD-aligned H slice (cuts 46T H=4096 static skew from 20% [80 vs 96] to 4.5% [88 vs 92]!).
    // Private L1d-hot `ts.out_local` eliminates boundary false sharing across all `n_unique` experts!
    auto compute_h_slice = [&](int tid, int ntr, int& h0, int& h1) {
        if (H >= 4 * ntr) {
            const int h_blk = H >> 2;
            h0 = ((tid * h_blk) / ntr) << 2;
            h1 = (tid + 1 == ntr) ? H : ((((tid + 1) * h_blk) / ntr) << 2);
        } else {
            h0 = (tid * H) / ntr;
            h1 = ((tid + 1) * H) / ntr;
        }
    };

    // Helper: thread-local NUMA/L1-local zeroing of out_acc[:, h0..h1) for Stage 2
    auto zero_out_slice = [&](int h0, int h1) {
        const int h_len = h1 - h0;
        if (h_len <= 0) return;
        for (int t = 0; t < n_tokens; ++t) {
            std::memset(out_acc + (size_t)t * H + h0, 0, (size_t)h_len * sizeof(float));
        }
    };

    auto finish_empty_stage2 = [&]() {
        if (!zero_out_in_stage2 && !has_stage2_post) return;
        const int nt_e = std::max(1, pool.n_threads);
        if (nt_e > 1 && has_stage2_post) {
            pool.run([&](int tid, int ntr) {
                int h0 = 0, h1 = 0;
                compute_h_slice(tid, ntr, h0, h1);
                if (zero_out_in_stage2) zero_out_slice(h0, h1);
                if constexpr (has_stage2_post) stage2_post(tid, ntr, h0, h1);
            });
        } else {
            if (zero_out_in_stage2) zero_out_slice(0, H);
            if constexpr (has_stage2_post) stage2_post(0, 1, 0, H);
        }
    };

    if (n_tokens <= 0 || top_k <= 0) {
        if constexpr (!std::is_same_v<std::decay_t<ExtraJobFn>, std::nullptr_t>) extra_job();
        if (n_tokens > 0) finish_empty_stage2();
        return;
    }

    // 1. Group all (token, weight) pairs by unique expert_id (strictly ascending eid order!)
    scratch.sorted_pairs.clear();
    scratch.sorted_pairs.reserve((size_t)n_tokens * (size_t)top_k);
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            int eid = expert_ids[t * top_k + k];
            float wt = expert_w[t * top_k + k];
            if (eid >= 0 && wt != 0.0f) {
                scratch.sorted_pairs.push_back({eid, {t, wt}});
            }
        }
    }
    if (scratch.sorted_pairs.empty()) {
        if constexpr (!std::is_same_v<std::decay_t<ExtraJobFn>, std::nullptr_t>) extra_job();
        finish_empty_stage2();
        return;
    }
    std::sort(scratch.sorted_pairs.begin(), scratch.sorted_pairs.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second.tok < b.second.tok;
    });

    scratch.groups.clear();
    scratch.assigns.clear();
    for (size_t i = 0; i < scratch.sorted_pairs.size(); ) {
        int eid = scratch.sorted_pairs[i].first;
        int start = (int)scratch.assigns.size();
        while (i < scratch.sorted_pairs.size() && scratch.sorted_pairs[i].first == eid) {
            scratch.assigns.push_back(scratch.sorted_pairs[i].second);
            ++i;
        }
        scratch.groups.push_back({eid, start, (int)scratch.assigns.size() - start});
    }

    const int n_unique = (int)scratch.groups.size();
    const int total_assigns = (int)scratch.assigns.size();
    const int nt = std::max(1, pool.n_threads);
    if ((int)scratch.tls.size() < nt) scratch.tls.resize((size_t)nt);

    const bool use_whole_expert = (n_unique >= nt) || (nt == 1) ||
                                  (n_unique >= 8 && I <= 512 && n_tokens <= 4);
    const ActQ8* xq_in_ptr = prequant_x;
    if (!xq_in_ptr) {
        if ((int)scratch.xq_in.size() < n_tokens) scratch.xq_in.resize((size_t)n_tokens);
        if (nt > 1 && n_tokens >= 4 && (int64_t)n_tokens * (int64_t)H >= 16384) {
            pool.run([&](int tid, int ntr) {
                for (int t = tid; t < n_tokens; t += ntr) {
                    scratch.xq_in[t].prepare(x_in + (size_t)t * H, H);
                }
            });
        } else {
            for (int t = 0; t < n_tokens; ++t) {
                scratch.xq_in[t].prepare(x_in + (size_t)t * H, H);
            }
        }
        xq_in_ptr = scratch.xq_in.data();
    }

    // Helper: deterministic Stage-1 Gate+Up+Activation on row range [r_start, r_end) -> mid_base[(0..m-1)*I + r]
    auto run_expert_gate_up_slice = [&](MoeThreadScratch& ts, const MoeScratch::ExpertGroup& grp,
                                        const ExpertWeightSlice& ew, float* mid_base,
                                        int r_start, int r_end) {
        if (r_start >= r_end) return;
        const int m = grp.count;
        const int r_len = r_end - r_start;
        if (!ew.gate || !ew.up) {
            for (int j = 0; j < m; ++j) {
                std::memset(mid_base + (size_t)j * I + r_start, 0, (size_t)r_len * sizeof(float));
            }
            return;
        }
        if ((int)ts.x_ptrs.size() < m) ts.x_ptrs.resize((size_t)m);
        if ((int)ts.g_tmp.size() < m) ts.g_tmp.resize((size_t)m);
        if ((int)ts.u_tmp.size() < m) ts.u_tmp.resize((size_t)m);
        for (int j = 0; j < m; ++j) ts.x_ptrs[j] = &xq_in_ptr[scratch.assigns[grp.start + j].tok];

#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
        if (cpu_has_avx512_vnni() &&
            gemm_rows_avx512_vnni_supported(ew.gate_type) &&
            gemm_rows_avx512_vnni_supported(ew.up_type)) {
            if ((int)ts.up_buf.size() < m * r_len) ts.up_buf.resize((size_t)m * (size_t)r_len);
            if ((int)ts.g_ptrs.size() < m) ts.g_ptrs.resize((size_t)m);
            if ((int)ts.u_ptrs.size() < m) ts.u_ptrs.resize((size_t)m);
            for (int j = 0; j < m; ++j) {
                ts.g_ptrs[j] = mid_base + (size_t)j * I + r_start;
                ts.u_ptrs[j] = ts.up_buf.data() + (size_t)j * r_len;
            }
            const void* px_in = nullptr;
            bool allow_sb = false;
            ThreadSmallBPack sb_pack{};
            if (m >= 10 && r_len >= 24 &&
                (gemm_vnni_6x16_supported(ew.gate_type, H) || gemm_vnni_6x16_supported(ew.up_type, H))) {
                ts.vnni_pack.pack(ts.x_ptrs.data(), m, H);
                px_in = &ts.vnni_pack;
            } else if ((m == 4 || m == 7 || m == 8) && r_len >= 64 &&
                       (gemm_vnni_4x8_supported(ew.gate_type, H) || gemm_vnni_4x8_supported(ew.up_type, H))) {
                allow_sb = true;
                const bool g_q6 = (ew.gate_type == GGML_Q6_K);
                const bool u_q6 = (ew.up_type   == GGML_Q6_K);
                if (m == 4) {
                    if (g_q6 == u_q6) {
                        if (g_q6) ts.vnni_p4.pack_q16(ts.x_ptrs.data(), m, H);
                        else      ts.vnni_p4.pack_q32(ts.x_ptrs.data(), m, H);
                        sb_pack = { &ts.vnni_p4, nullptr, H, m, g_q6 };
                        px_in = &sb_pack;
                    }
                } else {
                    const bool need_q6 = g_q6 || u_q6;
                    ts.vnni_p8.pack(ts.x_ptrs.data(), m, H, need_q6);
                    sb_pack = { nullptr, &ts.vnni_p8, H, m, need_q6 };
                    px_in = &sb_pack;
                }
            }
            gemm_rows_avx512_vnni_dispatch(ew.gate + (size_t)r_start * ew.gate_rb, ew.gate_rb, ew.gate_type, H,
                                           0, r_len, ts.x_ptrs.data(), m, ts.g_ptrs.data(), false, 1.0f, px_in, allow_sb);
            gemm_rows_avx512_vnni_dispatch(ew.up   + (size_t)r_start * ew.up_rb,   ew.up_rb,   ew.up_type,   H,
                                           0, r_len, ts.x_ptrs.data(), m, ts.u_ptrs.data(), false, 1.0f, px_in, allow_sb);
            for (int j = 0; j < m; ++j) {
                vec_act_mul_inplace(ts.g_ptrs[j], ts.u_ptrs[j], r_len, use_gelu);
            }
            return;
        }
#endif

        if (m == 1) {
            const ActQ8& x0 = *ts.x_ptrs[0];
            float* mb = mid_base;
            int r = r_start;
            for (; r + 4 <= r_end; r += 4) {
                float g4[4], u4[4];
                if (r + 8 <= r_end) {
                    OROCHI_PREFETCH(ew.gate + (size_t)(r + 4) * ew.gate_rb);
                    OROCHI_PREFETCH(ew.up   + (size_t)(r + 4) * ew.up_rb);
                }
                dot4x1_raw(ew.gate + (size_t)r * ew.gate_rb, ew.gate_rb, ew.gate_type, H, x0, g4);
                dot4x1_raw(ew.up   + (size_t)r * ew.up_rb,   ew.up_rb,   ew.up_type,   H, x0, u4);
                vec_act_mul_inplace(g4, u4, 4, use_gelu);
                mb[r + 0] = g4[0]; mb[r + 1] = g4[1]; mb[r + 2] = g4[2]; mb[r + 3] = g4[3];
            }
            for (; r < r_end; ++r) {
                float gv = 0.0f, uv = 0.0f;
                dot1xM_raw(ew.gate + (size_t)r * ew.gate_rb, ew.gate_type, H, ts.x_ptrs.data(), 1, &gv);
                dot1xM_raw(ew.up   + (size_t)r * ew.up_rb,   ew.up_type,   H, ts.x_ptrs.data(), 1, &uv);
                mb[r] = act_fn(gv, use_gelu) * uv;
            }
        } else {
            for (int r = r_start; r < r_end; ++r) {
                const uint8_t* gp = ew.gate + (size_t)r * ew.gate_rb;
                const uint8_t* up = ew.up   + (size_t)r * ew.up_rb;
                if (r + 2 < r_end) { OROCHI_PREFETCH(gp + 2 * ew.gate_rb); OROCHI_PREFETCH(up + 2 * ew.up_rb); }
                dot1xM_raw(gp, ew.gate_type, H, ts.x_ptrs.data(), m, ts.g_tmp.data());
                dot1xM_raw(up, ew.up_type,   H, ts.x_ptrs.data(), m, ts.u_tmp.data());
                vec_act_mul_inplace(ts.g_tmp.data(), ts.u_tmp.data(), m, use_gelu);
                for (int j = 0; j < m; ++j) {
                    mid_base[(size_t)j * I + r] = ts.g_tmp[j];
                }
            }
        }
    };

    // Helper: deterministic Stage-2 Down slice [h0, h1) -> assign_out[(grp.start + j) * H + h0..h1)
    auto run_expert_down_to_assign_slice = [&](MoeThreadScratch& ts, const MoeScratch::ExpertGroup& grp,
                                               const ExpertWeightSlice& ew, const ActQ8* mid_q_base,
                                               int h0, int h1) {
        const int m = grp.count;
        const int h_len = h1 - h0;
        if (h_len <= 0) return;
        if (!ew.gate || !ew.up || !ew.down) {
            for (int j = 0; j < m; ++j) {
                std::memset(scratch.assign_out.data() + (size_t)(grp.start + j) * H + h0, 0,
                            (size_t)h_len * sizeof(float));
            }
            return;
        }
        if ((int)ts.m_ptrs.size() < m) ts.m_ptrs.resize((size_t)m);
        if ((int)ts.d_ptrs.size() < m) ts.d_ptrs.resize((size_t)m);
        if ((int)ts.d_tmp.size()  < m) ts.d_tmp.resize((size_t)m);
        for (int j = 0; j < m; ++j) {
            ts.m_ptrs[j] = mid_q_base + j;
            ts.d_ptrs[j] = scratch.assign_out.data() + (size_t)(grp.start + j) * H + h0;
        }
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
        if (cpu_has_avx512_vnni() && gemm_rows_avx512_vnni_supported(ew.down_type)) {
            const void* px_mid = nullptr;
            if (m >= 10 && h_len >= 24 && gemm_vnni_6x16_supported(ew.down_type, I)) {
                ts.vnni_pack.pack(ts.m_ptrs.data(), m, I);
                px_mid = &ts.vnni_pack;
            }
            gemm_rows_avx512_vnni_dispatch(ew.down + (size_t)h0 * ew.down_rb, ew.down_rb, ew.down_type, I,
                                           0, h_len, ts.m_ptrs.data(), m, ts.d_ptrs.data(), false, 1.0f,
                                           px_mid, /*allow_small_b_pack=*/true);
            return;
        }
#endif
        if (m == 1) {
            float* dst = scratch.assign_out.data() + (size_t)grp.start * H;
            const ActQ8& m0 = *mid_q_base;
            int h = h0;
            for (; h + 4 <= h1; h += 4) {
                if (h + 8 <= h1) OROCHI_PREFETCH(ew.down + (size_t)(h + 4) * ew.down_rb);
                dot4x1_raw(ew.down + (size_t)h * ew.down_rb, ew.down_rb, ew.down_type, I, m0, dst + h);
            }
            for (; h < h1; ++h) {
                dot1xM_raw(ew.down + (size_t)h * ew.down_rb, ew.down_type, I, ts.m_ptrs.data(), 1, dst + h);
            }
        } else {
            for (int h = h0; h < h1; ++h) {
                const uint8_t* dp = ew.down + (size_t)h * ew.down_rb;
                if (h + 2 < h1) OROCHI_PREFETCH(dp + 2 * ew.down_rb);
                dot1xM_raw(dp, ew.down_type, I, ts.m_ptrs.data(), m, ts.d_tmp.data());
                for (int j = 0; j < m; ++j) {
                    scratch.assign_out[(size_t)(grp.start + j) * H + h] = ts.d_tmp[j];
                }
            }
        }
    };

    // Helper: deterministic ascending-`eid` weighted reduction of assign_out[:, h0..h1) into out_acc
    // Uses private L1d-hot `ts.out_local` when available (zero false sharing on 4-aligned H slices!)
    auto reduce_assign_slice_tls = [&](MoeThreadScratch* ts_ptr, int h0, int h1) {
        const int h_len = h1 - h0;
        if (h_len <= 0) return;
        if (ts_ptr && n_tokens <= 32) {
            auto& loc = ts_ptr->out_local;
            const size_t need = (size_t)n_tokens * (size_t)h_len;
            if (loc.size() < need) loc.resize(need);
            if (zero_out_in_stage2) {
                std::memset(loc.data(), 0, need * sizeof(float));
            } else {
                for (int t = 0; t < n_tokens; ++t) {
                    std::memcpy(loc.data() + (size_t)t * h_len, out_acc + (size_t)t * H + h0, (size_t)h_len * sizeof(float));
                }
            }
            for (int a = 0; a < total_assigns; ++a) {
                const auto& as = scratch.assigns[a];
                const float* src = scratch.assign_out.data() + (size_t)a * H + h0;
                float* dst = loc.data() + (size_t)as.tok * h_len;
                vec_add_inplace(dst, src, h_len, as.wt);
            }
            for (int t = 0; t < n_tokens; ++t) {
                std::memcpy(out_acc + (size_t)t * H + h0, loc.data() + (size_t)t * h_len, (size_t)h_len * sizeof(float));
            }
            return;
        }
        if (zero_out_in_stage2) zero_out_slice(h0, h1);
        for (int a = 0; a < total_assigns; ++a) {
            const auto& as = scratch.assigns[a];
            const float* src = scratch.assign_out.data() + (size_t)a * H + h0;
            float* dst = out_acc + (size_t)as.tok * H + h0;
            vec_add_inplace(dst, src, h_len, as.wt);
        }
    };

    // 3A. SINGLE-BARRIER + WAVE-TAIL COOPERATIVE PATH: whole-expert LPT scheduling
    //     When the final wave would leave >= 2 cores idle (`rem = total_jobs % nt` in `[1..nt-2]`),
    //     the last `rem` lightest experts are split into fine Stage-1 `gate+up+act` chunks in the
    //     EXACT SAME Barrier-1 queue (zero idle wait while heavy/extra jobs finish!), followed by
    //     a 100% load-balanced Barrier-2 `down` + fused deterministic ascending-`eid` reduction!
    if (use_whole_expert) {
        const size_t total_out_f = (size_t)total_assigns * (size_t)H;
        if (scratch.assign_out.size() < total_out_f) scratch.assign_out.resize(total_out_f);

        scratch.dispatch_order.resize((size_t)n_unique);
        for (int i = 0; i < n_unique; ++i) scratch.dispatch_order[i] = i;
        if (n_tokens > 1) {
            std::sort(scratch.dispatch_order.begin(), scratch.dispatch_order.end(), [&](int a, int b) {
                if (scratch.groups[a].count != scratch.groups[b].count)
                    return scratch.groups[a].count > scratch.groups[b].count;
                return a < b;
            });
        }

        constexpr bool has_extra = !std::is_same_v<std::decay_t<ExtraJobFn>, std::nullptr_t>;
        const int total_jobs = n_unique + (has_extra ? 1 : 0);
        const int rem = (nt > 1 && total_jobs > nt) ? (total_jobs % nt) : 0;
        const bool split_tail = (rem > 0 && rem <= nt - 2 && rem < n_unique && I >= 64);

        const int n_tail_exps  = split_tail ? rem : 0;
        const int n_whole_jobs = total_jobs - n_tail_exps;
        const int n_whole_exps = n_unique - n_tail_exps;

        int tail_S = 0;
        int tail_chunk_rows = I;
        int tail_assigns = 0;
        const bool fuse_tail_quant = split_tail && ((I & 31) == 0);
        if (split_tail) {
            tail_S = std::min(8, std::max(2, (nt + n_tail_exps - 1) / n_tail_exps));
            tail_S = std::min(tail_S, std::max(1, I / 32));
            tail_chunk_rows = fuse_tail_quant
                ? (((I + tail_S - 1) / tail_S + 31) & ~31)
                : (((I + tail_S - 1) / tail_S + 3) & ~3);
            scratch.ews.resize((size_t)n_tail_exps);
            scratch.tail_assign_off.resize((size_t)n_tail_exps);
            for (int ti = 0; ti < n_tail_exps; ++ti) {
                const int gi = scratch.dispatch_order[n_whole_exps + ti];
                scratch.ews[ti] = lookup_expert(scratch.groups[gi].eid);
                scratch.tail_assign_off[ti] = tail_assigns;
                tail_assigns += scratch.groups[gi].count;
            }
            if ((int)scratch.mid_stage.size() < tail_assigns * I) {
                scratch.mid_stage.resize((size_t)tail_assigns * (size_t)I);
            }
            if ((int)scratch.mid_xq.size() < tail_assigns) {
                scratch.mid_xq.resize((size_t)tail_assigns);
            }
            if (fuse_tail_quant) {
                for (int a = 0; a < tail_assigns; ++a) {
                    scratch.mid_xq[a].init_storage(scratch.mid_stage.data() + (size_t)a * I, I);
                }
            }
        }

        const int total_b1_jobs = n_whole_jobs + n_tail_exps * tail_S;
        std::atomic<int> next_job{0};
        pool.run([&](int tid, int /*ntr*/) {
            auto& ts = scratch.tls[tid];
            for (;;) {
                int ji = next_job.fetch_add(1, std::memory_order_relaxed);
                if (ji >= total_b1_jobs) break;

                // Cooperative Stage-1 chunk of a tail expert (stolen immediately by idle threads!)
                if (ji >= n_whole_jobs) {
                    const int ci = ji - n_whole_jobs;
                    const int ti = ci / tail_S;
                    const int si = ci - ti * tail_S;
                    const int r_start = std::min(I, si * tail_chunk_rows);
                    const int r_end   = (si + 1 == tail_S) ? I : std::min(I, r_start + tail_chunk_rows);
                    if (r_start < r_end) {
                        const int gi = scratch.dispatch_order[n_whole_exps + ti];
                        const int a_off = scratch.tail_assign_off[ti];
                        float* mid_base = scratch.mid_stage.data() + (size_t)a_off * I;
                        run_expert_gate_up_slice(ts, scratch.groups[gi], scratch.ews[ti], mid_base, r_start, r_end);
                        if (fuse_tail_quant) {
                            const int qb0 = r_start >> 5;
                            const int qb1 = r_end >> 5;
                            const int cnt = scratch.groups[gi].count;
                            for (int j = 0; j < cnt; ++j) {
                                scratch.mid_xq[a_off + j].prepare_block_range(qb0, qb1);
                            }
                        }
                    }
                    continue;
                }

                if constexpr (has_extra) {
                    if (ji == 0) {
                        extra_job();
                        continue;
                    }
                    --ji;
                }
                const int gi = scratch.dispatch_order[ji];
                const auto& grp = scratch.groups[gi];
                const int m = grp.count;
                ExpertWeightSlice ew = lookup_expert(grp.eid);
                if (!ew.gate || !ew.up || !ew.down) {
                    for (int j = 0; j < m; ++j)
                        std::memset(scratch.assign_out.data() + (size_t)(grp.start + j) * H, 0, (size_t)H * sizeof(float));
                    continue;
                }

                if ((int)ts.x_ptrs.size() < m) ts.x_ptrs.resize((size_t)m);
                for (int j = 0; j < m; ++j) ts.x_ptrs[j] = &xq_in_ptr[scratch.assigns[grp.start + j].tok];

                if ((int)ts.mid_buf.size() < m * I) ts.mid_buf.resize((size_t)m * (size_t)I);
                if ((int)ts.up_buf.size()  < m * I) ts.up_buf.resize((size_t)m * (size_t)I);
                if ((int)ts.g_ptrs.size()  < m) ts.g_ptrs.resize((size_t)m);
                if ((int)ts.u_ptrs.size()  < m) ts.u_ptrs.resize((size_t)m);
                if ((int)ts.d_ptrs.size()  < m) ts.d_ptrs.resize((size_t)m);
                if ((int)ts.g_tmp.size()   < m) ts.g_tmp.resize((size_t)m);
                if ((int)ts.u_tmp.size()   < m) ts.u_tmp.resize((size_t)m);
                if ((int)ts.d_tmp.size()   < m) ts.d_tmp.resize((size_t)m);

                // Prefetch opening cache lines of expert gate & up weights to hide DRAM open-page latency
                OROCHI_PREFETCH(ew.gate);
                OROCHI_PREFETCH(ew.gate + 64);
                OROCHI_PREFETCH(ew.up);
                OROCHI_PREFETCH(ew.up + 64);

                // Decoupled Gate+Up vs Down AVX-512 VNNI dispatch so a non-VNNI tensor type on
                // Gate/Up NEVER blocks Down (e.g. Q5_K down) from hitting 6x16/4x8/4x4 VNNI!
                bool gu_done = false;
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
                if (cpu_has_avx512_vnni() &&
                    gemm_rows_avx512_vnni_supported(ew.gate_type) &&
                    gemm_rows_avx512_vnni_supported(ew.up_type)) {
                    for (int j = 0; j < m; ++j) {
                        ts.g_ptrs[j] = ts.mid_buf.data() + (size_t)j * I;
                        ts.u_ptrs[j] = ts.up_buf.data()  + (size_t)j * I;
                    }
                    const void* px_in = nullptr;
                    bool allow_sb_in = false;
                    ThreadSmallBPack sb_in{};
                    if (m >= 10 && I >= 24 &&
                        (gemm_vnni_6x16_supported(ew.gate_type, H) || gemm_vnni_6x16_supported(ew.up_type, H))) {
                        ts.vnni_pack.pack(ts.x_ptrs.data(), m, H);
                        px_in = &ts.vnni_pack;
                    } else if ((m == 4 || m == 7 || m == 8) && I >= 24 &&
                               (gemm_vnni_4x8_supported(ew.gate_type, H) || gemm_vnni_4x8_supported(ew.up_type, H))) {
                        allow_sb_in = true;
                        const bool g_q6 = (ew.gate_type == GGML_Q6_K);
                        const bool u_q6 = (ew.up_type   == GGML_Q6_K);
                        if (m == 4) {
                            if (g_q6 == u_q6) {
                                if (g_q6) ts.vnni_p4.pack_q16(ts.x_ptrs.data(), m, H);
                                else      ts.vnni_p4.pack_q32(ts.x_ptrs.data(), m, H);
                                sb_in = { &ts.vnni_p4, nullptr, H, m, g_q6 };
                                px_in = &sb_in;
                            }
                        } else {
                            const bool need_q6 = g_q6 || u_q6;
                            ts.vnni_p8.pack(ts.x_ptrs.data(), m, H, need_q6);
                            sb_in = { nullptr, &ts.vnni_p8, H, m, need_q6 };
                            px_in = &sb_in;
                        }
                    }
                    gemm_rows_avx512_vnni_dispatch(ew.gate, ew.gate_rb, ew.gate_type, H, 0, I, ts.x_ptrs.data(), m, ts.g_ptrs.data(), false, 1.0f, px_in, allow_sb_in);
                    gemm_rows_avx512_vnni_dispatch(ew.up,   ew.up_rb,   ew.up_type,   H, 0, I, ts.x_ptrs.data(), m, ts.u_ptrs.data(), false, 1.0f, px_in, allow_sb_in);
                    // Prefetch down weights while SIMD activation runs on L1-hot mid_buf
                    OROCHI_PREFETCH(ew.down);
                    OROCHI_PREFETCH(ew.down + 64);
                    OROCHI_PREFETCH(ew.down + ew.down_rb);
                    OROCHI_PREFETCH(ew.down + 2 * ew.down_rb);
                    for (int j = 0; j < m; ++j) {
                        vec_act_mul_inplace(ts.g_ptrs[j], ts.u_ptrs[j], I, use_gelu);
                    }
                    gu_done = true;
                }
#endif
                if (!gu_done) {
                    // Fused Gate + Up + Vectorized Activation (4-row unrolled for m == 1!)
                    if (m == 1) {
                        const ActQ8& x0 = *ts.x_ptrs[0];
                        float* mb = ts.mid_buf.data();
                        int r = 0;
                        for (; r + 4 <= I; r += 4) {
                            float g4[4], u4[4];
                            if (r + 8 <= I) {
                                OROCHI_PREFETCH(ew.gate + (size_t)(r + 4) * ew.gate_rb);
                                OROCHI_PREFETCH(ew.up   + (size_t)(r + 4) * ew.up_rb);
                            }
                            dot4x1_raw(ew.gate + (size_t)r * ew.gate_rb, ew.gate_rb, ew.gate_type, H, x0, g4);
                            dot4x1_raw(ew.up   + (size_t)r * ew.up_rb,   ew.up_rb,   ew.up_type,   H, x0, u4);
                            vec_act_mul_inplace(g4, u4, 4, use_gelu);
                            mb[r + 0] = g4[0]; mb[r + 1] = g4[1]; mb[r + 2] = g4[2]; mb[r + 3] = g4[3];
                        }
                        for (; r < I; ++r) {
                            float gv = 0.0f, uv = 0.0f;
                            dot1xM_raw(ew.gate + (size_t)r * ew.gate_rb, ew.gate_type, H, ts.x_ptrs.data(), 1, &gv);
                            dot1xM_raw(ew.up   + (size_t)r * ew.up_rb,   ew.up_type,   H, ts.x_ptrs.data(), 1, &uv);
                            mb[r] = act_fn(gv, use_gelu) * uv;
                        }
                    } else {
                        for (int r = 0; r < I; ++r) {
                            const uint8_t* gp = ew.gate + (size_t)r * ew.gate_rb;
                            const uint8_t* up = ew.up   + (size_t)r * ew.up_rb;
                            if (r + 2 < I) { OROCHI_PREFETCH(gp + 2 * ew.gate_rb); OROCHI_PREFETCH(up + 2 * ew.up_rb); }
                            dot1xM_raw(gp, ew.gate_type, H, ts.x_ptrs.data(), m, ts.g_tmp.data());
                            dot1xM_raw(up, ew.up_type,   H, ts.x_ptrs.data(), m, ts.u_tmp.data());
                            vec_act_mul_inplace(ts.g_tmp.data(), ts.u_tmp.data(), m, use_gelu);
                            for (int j = 0; j < m; ++j) {
                                ts.mid_buf[(size_t)j * I + r] = ts.g_tmp[j];
                            }
                        }
                    }
                    // Prefetch down weights while quantizing L1-hot mid_buf[0..m-1]
                    OROCHI_PREFETCH(ew.down);
                    OROCHI_PREFETCH(ew.down + 64);
                    OROCHI_PREFETCH(ew.down + ew.down_rb);
                }

                if ((int)ts.mid_q.size() < m) ts.mid_q.resize((size_t)m);
                if ((int)ts.m_ptrs.size() < m) ts.m_ptrs.resize((size_t)m);
                for (int j = 0; j < m; ++j) {
                    ts.mid_q[j].prepare(ts.mid_buf.data() + (size_t)j * I, I);
                    ts.m_ptrs[j] = &ts.mid_q[j];
                }

                // Independent Down projection dispatch (hits 6x16/4x8/4x4 AVX-512 VNNI whenever down_type is supported!)
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
                if (cpu_has_avx512_vnni() && gemm_rows_avx512_vnni_supported(ew.down_type)) {
                    for (int j = 0; j < m; ++j) {
                        ts.d_ptrs[j] = scratch.assign_out.data() + (size_t)(grp.start + j) * H;
                    }
                    const void* px_mid = nullptr;
                    if (m >= 10 && H >= 24 && gemm_vnni_6x16_supported(ew.down_type, I)) {
                        ts.vnni_pack.pack(ts.m_ptrs.data(), m, I);
                        px_mid = &ts.vnni_pack;
                    }
                    gemm_rows_avx512_vnni_dispatch(ew.down, ew.down_rb, ew.down_type, I, 0, H, ts.m_ptrs.data(), m, ts.d_ptrs.data(), false, 1.0f, px_mid, /*allow_small_b_pack=*/true);
                    continue;
                }
#endif

                // Down projection fallback -> deterministic per-assignment output buffer (4-row unrolled for m == 1!)
                if (m == 1) {
                    float* dst = scratch.assign_out.data() + (size_t)grp.start * H;
                    const ActQ8& m0 = ts.mid_q[0];
                    int h = 0;
                    for (; h + 4 <= H; h += 4) {
                        dot4x1_raw(ew.down + (size_t)h * ew.down_rb, ew.down_rb, ew.down_type, I, m0, dst + h);
                    }
                    for (; h < H; ++h) {
                        dot1xM_raw(ew.down + (size_t)h * ew.down_rb, ew.down_type, I, ts.m_ptrs.data(), 1, dst + h);
                    }
                } else {
                    for (int h = 0; h < H; ++h) {
                        const uint8_t* dp = ew.down + (size_t)h * ew.down_rb;
                        if (h + 2 < H) OROCHI_PREFETCH(dp + 2 * ew.down_rb);
                        dot1xM_raw(dp, ew.down_type, I, ts.m_ptrs.data(), m, ts.d_tmp.data());
                        for (int j = 0; j < m; ++j) {
                            scratch.assign_out[(size_t)(grp.start + j) * H + h] = ts.d_tmp[j];
                        }
                    }
                }
            }
        });

        if (split_tail) {
            if (!fuse_tail_quant) {
                if (nt > 1 && tail_assigns >= 8) {
                    pool.run([&](int tid, int ntr) {
                        for (int a = tid; a < tail_assigns; a += ntr) {
                            scratch.mid_xq[a].prepare(scratch.mid_stage.data() + (size_t)a * I, I);
                        }
                    });
                } else {
                    for (int a = 0; a < tail_assigns; ++a) {
                        scratch.mid_xq[a].prepare(scratch.mid_stage.data() + (size_t)a * I, I);
                    }
                }
            }
            pool.run([&](int tid, int ntr) {
                auto& ts = scratch.tls[tid];
                int h0 = 0, h1 = 0;
                compute_h_slice(tid, ntr, h0, h1);
                if (h0 < h1) {
                    for (int ti = 0; ti < n_tail_exps; ++ti) {
                        const int gi = scratch.dispatch_order[n_whole_exps + ti];
                        if (ti + 1 < n_tail_exps && scratch.ews[ti + 1].down) {
                            const auto& next_ew = scratch.ews[ti + 1];
                            const uint8_t* np = next_ew.down + (size_t)h0 * next_ew.down_rb;
                            OROCHI_PREFETCH(np);
                            OROCHI_PREFETCH(np + 64);
                        }
                        run_expert_down_to_assign_slice(ts, scratch.groups[gi], scratch.ews[ti],
                                                        scratch.mid_xq.data() + scratch.tail_assign_off[ti], h0, h1);
                    }
                    reduce_assign_slice_tls(&ts, h0, h1);
                } else if (zero_out_in_stage2) {
                    zero_out_slice(h0, h1);
                }
                if constexpr (has_stage2_post) stage2_post(tid, ntr, h0, h1);
            });
            return;
        }

        // Deterministic ascending-expert-ID vectorized weighted reduction into out_acc
        if (nt > 1 && (has_stage2_post || (int64_t)total_assigns * (int64_t)H >= 32768)) {
            pool.run([&](int tid, int ntr) {
                auto& ts = scratch.tls[tid];
                int h0 = 0, h1 = 0;
                compute_h_slice(tid, ntr, h0, h1);
                reduce_assign_slice_tls(&ts, h0, h1);
                if constexpr (has_stage2_post) stage2_post(tid, ntr, h0, h1);
            });
        } else {
            reduce_assign_slice_tls(nullptr, 0, H);
            if constexpr (has_stage2_post) stage2_post(0, 1, 0, H);
        }
        return;
    }

    // 3B. CLEAN 2-STAGE HIGH-CORE ROW-SPLIT PATH (`n_unique < nt`, e.g. 8..45 experts on 16-64 cores):
    //     Uses CpuPool's cache-line-isolated completion barriers (ZERO user-space spin-barriers, ZERO
    //     CFS-throttled atomic ping-pong across CCDs!).
    //     Stage 1: Overlapped `extra_job` on Thread 0 + DDR5-weighted Gate+Up+Act + fused L1-hot ActQ8 quant!
    //     Stage 2: ALL `nt` threads execute 4-row-aligned Down into private L1d-hot `out_local` (`gi` outer -> 0-ULP!).
    scratch.ews.resize((size_t)n_unique);
    for (int gi = 0; gi < n_unique; ++gi) scratch.ews[gi] = lookup_expert(scratch.groups[gi].eid);

    if ((int)scratch.mid_stage.size() < total_assigns * I) scratch.mid_stage.resize((size_t)total_assigns * (size_t)I);
    if ((int)scratch.mid_xq.size() < total_assigns) scratch.mid_xq.resize((size_t)total_assigns);

    constexpr bool has_extra_3b = !std::is_same_v<std::decay_t<ExtraJobFn>, std::nullptr_t>;
    const bool overlap_extra = has_extra_3b && (nt >= 2);
    const int moe_nt_plan = overlap_extra ? (nt - 1) : nt;

    // Fuse Stage-1 ActQ8 quantization directly into Barrier 1 while `mid_stage` slice is L1d-hot
    // whenever `I` is a multiple of 32 and 32-row block granularity stays well-balanced across workers!
    const bool fuse_s1_quant = (I >= 64) && ((I & 31) == 0) &&
                               ((int64_t)n_unique * (int64_t)(I >> 5) >= (int64_t)6 * (int64_t)moe_nt_plan);
    const int blk_sz = fuse_s1_quant ? 32 : ((I >= 64) ? 16 : 1);
    const int blks_per_exp = (I + blk_sz - 1) / blk_sz;
    // Partition Socket 0 / Socket 1 row halves ONLY on true multi-socket NUMA hosts (`detected_sockets >= 2`)!
    // Single-socket hosts keep full contiguous `[0..I)` streams per expert (half as many boundary splits!).
    const bool numa_half_stage1 = (pool.detected_sockets >= 2 && !overlap_extra &&
                                   moe_nt_plan >= 4 && (moe_nt_plan % 2 == 0) && blks_per_exp >= 4);
    const int half_t = numa_half_stage1 ? (moe_nt_plan / 2) : moe_nt_plan;
    const int half_b = numa_half_stage1 ? (blks_per_exp / 2) : blks_per_exp;
    const int rem_b  = blks_per_exp - half_b;

    if (fuse_s1_quant) {
        for (int a = 0; a < total_assigns; ++a) {
            scratch.mid_xq[a].init_storage(scratch.mid_stage.data() + (size_t)a * I, I);
        }
    }

    auto fill_weighted_bounds = [&](int* bounds, int n_workers, int b_per_exp) {
        const int tot_b = n_unique * b_per_exp;
        bounds[0] = 0;
        bounds[n_workers] = tot_b;
        if (n_workers <= 1) return;
        int64_t total_w = 0;
        for (int gi = 0; gi < n_unique; ++gi) {
            // DDR5-bandwidth-aware cost model: weight read dominates (`7`), extra tokens add ~12.5% each (`+m`).
            total_w += (int64_t)(7 + scratch.groups[gi].count) * (int64_t)b_per_exp;
        }
        int cur_gi = 0, cur_bi = 0;
        int64_t acc_w = 0;
        for (int t = 1; t < n_workers; ++t) {
            const int64_t target_w = ((int64_t)t * total_w) / (int64_t)n_workers;
            while (cur_gi < n_unique) {
                const int64_t ew = (int64_t)(7 + scratch.groups[cur_gi].count);
                const int64_t rem_in_exp = (int64_t)(b_per_exp - cur_bi) * ew;
                if (acc_w + rem_in_exp >= target_w) {
                    const int64_t need = target_w - acc_w;
                    int adv = (int)((need + ew - 1) / ew);
                    if (cur_bi + adv > b_per_exp) adv = b_per_exp - cur_bi;
                    cur_bi += adv;
                    acc_w += (int64_t)adv * ew;
                    if (cur_bi == b_per_exp) { cur_gi++; cur_bi = 0; }
                    break;
                }
                acc_w += rem_in_exp;
                cur_gi++;
                cur_bi = 0;
            }
            bounds[t] = cur_gi * b_per_exp + cur_bi;
        }
    };

    if (numa_half_stage1) {
        scratch.s1_blk_bounds.resize((size_t)(moe_nt_plan + 2));
        fill_weighted_bounds(scratch.s1_blk_bounds.data(), half_t, half_b);
        fill_weighted_bounds(scratch.s1_blk_bounds.data() + half_t + 1, moe_nt_plan - half_t, rem_b);
    } else {
        scratch.s1_blk_bounds.resize((size_t)(moe_nt_plan + 1));
        fill_weighted_bounds(scratch.s1_blk_bounds.data(), moe_nt_plan, blks_per_exp);
    }

    // Stage 1: Overlapped `extra_job` on Thread 0 + weighted Gate+Up+Act (+ fused L1-hot ActQ8 quant!) on workers
    pool.run([&](int tid, int /*ntr*/) {
        if constexpr (has_extra_3b) {
            if (overlap_extra && tid == 0) {
                extra_job();
                return;
            }
        }
        const int moe_tid = overlap_extra ? (tid - 1) : tid;
        if (moe_tid >= moe_nt_plan) return;
        auto& ts = scratch.tls[tid];
        int b_cur = 0, b_end = 0, b_per_exp = blks_per_exp, bi_off = 0;
        if (numa_half_stage1) {
            if (moe_tid < half_t) {
                b_cur = scratch.s1_blk_bounds[moe_tid];
                b_end = scratch.s1_blk_bounds[moe_tid + 1];
                b_per_exp = half_b;
                bi_off = 0;
            } else {
                const int local_t = moe_tid - half_t;
                b_cur = scratch.s1_blk_bounds[half_t + 1 + local_t];
                b_end = scratch.s1_blk_bounds[half_t + 1 + local_t + 1];
                b_per_exp = rem_b;
                bi_off = half_b;
            }
        } else {
            b_cur = scratch.s1_blk_bounds[moe_tid];
            b_end = scratch.s1_blk_bounds[moe_tid + 1];
        }
        while (b_cur < b_end) {
            const int gi = b_cur / b_per_exp;
            const int bi0 = b_cur - gi * b_per_exp;
            const int exp_end_blk = (gi + 1) * b_per_exp;
            const int b_next = std::min(b_end, exp_end_blk);
            const int bi1 = b_next - gi * b_per_exp;
            const int r_start = (bi_off + bi0) * blk_sz;
            const int r_end   = std::min(I, (bi_off + bi1) * blk_sz);
            b_cur = b_next;
            const auto& grp = scratch.groups[gi];
            float* mid_base = scratch.mid_stage.data() + (size_t)grp.start * I;
            run_expert_gate_up_slice(ts, grp, scratch.ews[gi], mid_base, r_start, r_end);
            if (fuse_s1_quant && r_start < r_end) {
                const int qb0 = r_start >> 5;
                const int qb1 = r_end >> 5;
                for (int j = 0; j < grp.count; ++j) {
                    scratch.mid_xq[grp.start + j].prepare_block_range(qb0, qb1);
                }
            }
        }
        if constexpr (has_extra_3b) {
            if (!overlap_extra && tid == 0) extra_job();
        }
    });

    // Quantize Stage-1 intermediate activations only when not fused into Stage 1
    if (!fuse_s1_quant) {
        if (nt > 1 && total_assigns >= 8) {
            pool.run([&](int tid, int ntr) {
                for (int a = tid; a < total_assigns; a += ntr) {
                    scratch.mid_xq[a].prepare(scratch.mid_stage.data() + (size_t)a * I, I);
                }
            });
        } else {
            for (int a = 0; a < total_assigns; ++a) {
                scratch.mid_xq[a].prepare(scratch.mid_stage.data() + (size_t)a * I, I);
            }
        }
    }

    // Stage 2: ALL `nt` threads run 4-row-aligned Down into private L1d-hot `out_local` (`gi` OUTER -> ascending eid, 0-ULP!)
    pool.run([&](int tid, int ntr) {
        auto& ts = scratch.tls[tid];
        int h0 = 0, h1 = 0;
        compute_h_slice(tid, ntr, h0, h1);
        const int h_len = h1 - h0;
        const bool use_local_out = (h_len > 0 && n_tokens <= 32);
        if (use_local_out) {
            const size_t need = (size_t)n_tokens * (size_t)h_len;
            if (ts.out_local.size() < need) ts.out_local.resize(need);
            if (zero_out_in_stage2) {
                std::memset(ts.out_local.data(), 0, need * sizeof(float));
            } else {
                for (int t = 0; t < n_tokens; ++t) {
                    std::memcpy(ts.out_local.data() + (size_t)t * h_len, out_acc + (size_t)t * H + h0, (size_t)h_len * sizeof(float));
                }
            }
        } else if (zero_out_in_stage2) {
            zero_out_slice(h0, h1);
        }
        auto tok_acc_ptr = [&](int tok) -> float* {
            return use_local_out ? (ts.out_local.data() + (size_t)tok * h_len)
                                 : (out_acc + (size_t)tok * H + h0);
        };
        if (h_len > 0) {
        for (int gi = 0; gi < n_unique; ++gi) {
            const auto& grp = scratch.groups[gi];
            const auto& ew  = scratch.ews[gi];
            if (!ew.down) continue;
            // Prefetch next expert's down weight slice while computing current expert!
            if (gi + 1 < n_unique && scratch.ews[gi + 1].down) {
                const auto& next_ew = scratch.ews[gi + 1];
                const uint8_t* np = next_ew.down + (size_t)h0 * next_ew.down_rb;
                OROCHI_PREFETCH(np);
                OROCHI_PREFETCH(np + 64);
                if (h_len > 1) OROCHI_PREFETCH(np + next_ew.down_rb);
            }
            const int m = grp.count;
            if ((int)ts.m_ptrs.size() < m) ts.m_ptrs.resize((size_t)m);
            if ((int)ts.d_tmp.size() < m) ts.d_tmp.resize((size_t)m);
            for (int j = 0; j < m; ++j) ts.m_ptrs[j] = &scratch.mid_xq[grp.start + j];

#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
            if (cpu_has_avx512_vnni() && gemm_rows_avx512_vnni_supported(ew.down_type)) {
                if (m == 1) {
                    const auto& as = scratch.assigns[grp.start];
                    float* d_ptr = tok_acc_ptr(as.tok);
                    gemm_rows_avx512_vnni_dispatch(ew.down + (size_t)h0 * ew.down_rb, ew.down_rb, ew.down_type, I,
                                                   0, h_len, ts.m_ptrs.data(), 1, &d_ptr, true, as.wt);
                } else {
                    if ((int)ts.mid_buf.size() < m * h_len) ts.mid_buf.resize((size_t)m * (size_t)h_len);
                    if ((int)ts.d_ptrs.size()  < m) ts.d_ptrs.resize((size_t)m);
                    for (int j = 0; j < m; ++j) ts.d_ptrs[j] = ts.mid_buf.data() + (size_t)j * h_len;
                    gemm_rows_avx512_vnni_dispatch(ew.down + (size_t)h0 * ew.down_rb, ew.down_rb, ew.down_type, I,
                                                   0, h_len, ts.m_ptrs.data(), m, ts.d_ptrs.data(), false, 1.0f,
                                                   nullptr, /*allow_small_b_pack=*/(h_len >= 64));
                    for (int j = 0; j < m; ++j) {
                        const auto& as = scratch.assigns[grp.start + j];
                        vec_add_inplace(tok_acc_ptr(as.tok), ts.d_ptrs[j], h_len, as.wt);
                    }
                }
                continue;
            }
#endif

            auto fma_acc_scalar = [](float& acc_v, float a, float b) {
#if defined(__FMA__) || defined(__AVX512F__) || defined(OROCHI_ARCH_ARM64)
                acc_v = std::fmaf(a, b, acc_v);
#else
                acc_v += a * b;
#endif
            };
            if (m == 1) {
                const auto& as = scratch.assigns[grp.start];
                const ActQ8& m0 = scratch.mid_xq[grp.start];
                float* dst = tok_acc_ptr(as.tok);
                const float wt = as.wt;
                int h = 0;
                for (; h + 4 <= h_len; h += 4) {
                    float d4[4];
                    if (h + 8 <= h_len) OROCHI_PREFETCH(ew.down + (size_t)(h0 + h + 4) * ew.down_rb);
                    dot4x1_raw(ew.down + (size_t)(h0 + h) * ew.down_rb, ew.down_rb, ew.down_type, I, m0, d4);
                    fma_acc_scalar(dst[h + 0], d4[0], wt);
                    fma_acc_scalar(dst[h + 1], d4[1], wt);
                    fma_acc_scalar(dst[h + 2], d4[2], wt);
                    fma_acc_scalar(dst[h + 3], d4[3], wt);
                }
                for (; h < h_len; ++h) {
                    float dv = 0.0f;
                    dot1xM_raw(ew.down + (size_t)(h0 + h) * ew.down_rb, ew.down_type, I, ts.m_ptrs.data(), 1, &dv);
                    fma_acc_scalar(dst[h], dv, wt);
                }
            } else {
                for (int h = 0; h < h_len; ++h) {
                    const uint8_t* dp = ew.down + (size_t)(h0 + h) * ew.down_rb;
                    if (h + 2 < h_len) OROCHI_PREFETCH(dp + 2 * ew.down_rb);
                    dot1xM_raw(dp, ew.down_type, I, ts.m_ptrs.data(), m, ts.d_tmp.data());
                    for (int j = 0; j < m; ++j) {
                        const auto& as = scratch.assigns[grp.start + j];
                        fma_acc_scalar(tok_acc_ptr(as.tok)[h], ts.d_tmp[j], as.wt);
                    }
                }
            }
        }
        if (use_local_out) {
            for (int t = 0; t < n_tokens; ++t) {
                std::memcpy(out_acc + (size_t)t * H + h0, ts.out_local.data() + (size_t)t * h_len, (size_t)h_len * sizeof(float));
            }
        }
        }
        if constexpr (has_stage2_post) stage2_post(tid, ntr, h0, h1);
    });
}

// ============================================================================
// Fast Vectorized RMSNorm + Residual Helpers
// ============================================================================
static inline void rmsnorm_f32(const float* x, const float* __restrict__ w,
                               int N, float eps, float* out) {
    double ss = 0.0;
    int i = 0;
#if defined(OROCHI_ARCH_ARM64)
    float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= N; i += 8) {
        float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + i + 4);
        vs0 = vfmaq_f32(vs0, a, a);
        vs1 = vfmaq_f32(vs1, b, b);
    }
    ss = (double)vaddvq_f32(vaddq_f32(vs0, vs1));
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    __m256 vs = _mm256_setzero_ps();
    for (; i + 8 <= N; i += 8) {
        __m256 a = _mm256_loadu_ps(x + i);
        vs = _mm256_fmadd_ps(a, a, vs);
    }
    ss = (double)hsum256_f32(vs);
#endif
    for (; i < N; ++i) ss += (double)x[i] * (double)x[i];
    const float inv = (float)(1.0 / std::sqrt(ss / (double)N + (double)eps));
    i = 0;
    if (w) {
#if defined(OROCHI_ARCH_ARM64)
        float32x4_t vinv = vdupq_n_f32(inv);
        for (; i + 4 <= N; i += 4)
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
        __m256 vinv = _mm256_set1_ps(inv);
        for (; i + 8 <= N; i += 8)
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv), _mm256_loadu_ps(w + i)));
#endif
        for (; i < N; ++i) out[i] = x[i] * inv * w[i];
    } else {
#if defined(OROCHI_ARCH_ARM64)
        float32x4_t vinv = vdupq_n_f32(inv);
        for (; i + 4 <= N; i += 4)
            vst1q_f32(out + i, vmulq_f32(vld1q_f32(x + i), vinv));
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
        __m256 vinv = _mm256_set1_ps(inv);
        for (; i + 8 <= N; i += 8)
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
#endif
        for (; i < N; ++i) out[i] = x[i] * inv;
    }
}

static inline void vec_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int N, float scale = 1.0f) {
    int i = 0;
    if (scale == 1.0f) {
#if defined(OROCHI_ARCH_ARM64)
        for (; i + 4 <= N; i += 4)
            vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
        for (; i + 8 <= N; i += 8)
            _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
#endif
        for (; i < N; ++i) dst[i] += src[i];
    } else {
#if defined(OROCHI_ARCH_ARM64)
        float32x4_t vs = vdupq_n_f32(scale);
        for (; i + 4 <= N; i += 4)
            vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vs));
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
        __m256 vs = _mm256_set1_ps(scale);
        for (; i + 8 <= N; i += 8)
            _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_loadu_ps(src + i), vs, _mm256_loadu_ps(dst + i)));
#endif
#if defined(__FMA__) || defined(__AVX512F__) || defined(OROCHI_ARCH_ARM64)
        for (; i < N; ++i) dst[i] = std::fmaf(src[i], scale, dst[i]);
#else
        for (; i < N; ++i) dst[i] += src[i] * scale;
#endif
    }
}

} // namespace orochi::cpu_moe
