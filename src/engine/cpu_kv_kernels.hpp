#pragma once
// cpu_kv_kernels.hpp — Pure Stateless SIMD KV Quantization, Dot-Product & V-Accumulate Kernels (OROCHI-CPU)
//
// Split cleanly from `cpu_kv_tier.hpp` (Level 1 header):
//   - f32_to_fp16 (F16C / ARM64 FP16 / IEEE-754 software fallback)
//   - 4-bit Q4_0 group-32 KV quantize/dequantize/direct SIMD dot/V-accum (AVX2 / ARM64 NEON)
//   - 8-bit Q8_0 group-32 KV quantize/dequantize/direct SIMD dot/V-accum (AVX-512 / AVX2 / ARM64 NEON)
//   - Uncompressed FP16 direct SIMD dot & online-softmax V-accum
// Zero state, zero heap allocations, 100% -fno-rtti compliant.

#include "cpu_moe_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace orochi::cpu_moe {

// ============================================================================
// Float16 Conversion Helper (shared by KV Tier & CpuMoeEngine)
// ============================================================================
static inline uint16_t f32_to_fp16(float f) {
#if defined(OROCHI_ARCH_X86) && defined(__F16C__)
    return (uint16_t)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#elif defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 h = (__fp16)f;
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
#else
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        int shift = 14 - exp;
        uint32_t half_m = (mant + (1u << (shift - 1))) >> shift;
        return (uint16_t)(sign | half_m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t round_bit = (mant & 0x00001000u) ? 1u : 0u;
    uint32_t h = sign | (((uint32_t)exp << 10) + (mant >> 13) + round_bit);
    return (uint16_t)h;
#endif
}

// Vectorized F32 -> FP16 conversion (AVX-512 16-wide / AVX2+F16C 8-wide / ARM64 FP16 8-wide)
static inline void kv_f32_to_fp16_vec(const float* __restrict__ src, int n, uint16_t* __restrict__ dst) {
    int d = 0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
    for (; d + 16 <= n; d += 16) {
        const __m512  vf = _mm512_loadu_ps(src + d);
        const __m256i vh = _mm512_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + d), vh);
    }
#endif
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
    for (; d + 8 <= n; d += 8) {
        const __m256  vf = _mm256_loadu_ps(src + d);
        const __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + d), vh);
    }
#elif defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; d + 8 <= n; d += 8) {
        const float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + d));
        const float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + d + 4));
        vst1q_f16(reinterpret_cast<__fp16*>(dst + d), vcombine_f16(h0, h1));
    }
#endif
    for (; d < n; ++d) {
        dst[d] = f32_to_fp16(src[d]);
    }
}

// Fast, accurate expf(x) for x <= 0 (Cody-Waite + degree-5 minimax, max rel error < 3e-7, exact 1.0f at x=0)
// Matches SIMD `kv_fast_exp_sub_vec` 0-ULP bit-for-bit across ARM64, AVX2+FMA, and AVX-512 (even under -ffp-contract=off)!
static inline float kv_fast_exp_neg_f32(float x) {
    if (x <= -87.3365f) return 0.0f;
    if (x >= 0.0f) return 1.0f;
    constexpr float kLog2E = 1.44269504088896341f;
    constexpr float kLn2Hi = 0.693359375f;
    constexpr float kLn2Lo = -2.12194440e-4f;
    const float kf = std::rint(x * kLog2E);
#if defined(__FMA__) || defined(__AVX512F__) || defined(OROCHI_ARCH_ARM64)
    const float r  = std::fmaf(-kf, kLn2Lo, std::fmaf(-kf, kLn2Hi, x));
    float p = 0.008333334f;
    p = std::fmaf(p, r, 0.041666668f);
    p = std::fmaf(p, r, 0.16666667f);
    p = std::fmaf(p, r, 0.5f);
    p = std::fmaf(p, r, 1.0f);
    p = std::fmaf(p, r, 1.0f);
#else
    const float r  = (x - kf * kLn2Hi) - kf * kLn2Lo;
    const float p  = (((((0.008333334f * r + 0.041666668f) * r + 0.16666667f) * r + 0.5f) * r + 1.0f) * r + 1.0f);
#endif
    const int32_t ki = static_cast<int32_t>(kf);
    const uint32_t bits = static_cast<uint32_t>(ki + 127) << 23;
    float sc = 0.0f;
    std::memcpy(&sc, &bits, 4);
    return p * sc;
}

// Vectorized expf(in[i] - shift) -> out[i] for (in[i] - shift) <= 0; returns sum(out[0..n-1]).
static inline float kv_fast_exp_sub_vec(const float* __restrict__ in, float shift,
                                        float* __restrict__ out, int n) {
    float sum = 0.0f;
    int i = 0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
    {
        const __m512 vshift = _mm512_set1_ps(shift);
        const __m512 vmin   = _mm512_set1_ps(-87.3365f);
        const __m512 vzero  = _mm512_setzero_ps();
        const __m512 vlog2e = _mm512_set1_ps(1.44269504088896341f);
        const __m512 vln2hi = _mm512_set1_ps(0.693359375f);
        const __m512 vln2lo = _mm512_set1_ps(-2.12194440e-4f);
        const __m512 vc5    = _mm512_set1_ps(0.008333334f);
        const __m512 vc4    = _mm512_set1_ps(0.041666668f);
        const __m512 vc3    = _mm512_set1_ps(0.16666667f);
        const __m512 vc2    = _mm512_set1_ps(0.5f);
        const __m512 vone   = _mm512_set1_ps(1.0f);
        const __m512i v127  = _mm512_set1_epi32(127);
        __m512 vsum = _mm512_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            const __m512 raw = _mm512_sub_ps(_mm512_loadu_ps(in + i), vshift);
            const __mmask16 alive = _mm512_cmp_ps_mask(raw, vmin, _CMP_GT_OQ);
            const __m512 x  = _mm512_min_ps(vzero, _mm512_max_ps(vmin, raw));
            const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(x, vlog2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m512 r  = _mm512_fnmadd_ps(kf, vln2lo, _mm512_fnmadd_ps(kf, vln2hi, x));
            __m512 p = _mm512_fmadd_ps(vc5, r, vc4);
            p = _mm512_fmadd_ps(p, r, vc3);
            p = _mm512_fmadd_ps(p, r, vc2);
            p = _mm512_fmadd_ps(p, r, vone);
            p = _mm512_fmadd_ps(p, r, vone);
            const __m512i ki = _mm512_add_epi32(_mm512_cvtps_epi32(kf), v127);
            const __m512  sc = _mm512_castsi512_ps(_mm512_slli_epi32(ki, 23));
            const __m512  res = _mm512_maskz_mul_ps(alive, p, sc);
            _mm512_storeu_ps(out + i, res);
            vsum = _mm512_add_ps(vsum, res);
        }
        sum += _mm512_reduce_add_ps(vsum);
    }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    {
        const __m256 vshift = _mm256_set1_ps(shift);
        const __m256 vmin   = _mm256_set1_ps(-87.3365f);
        const __m256 vzero  = _mm256_setzero_ps();
        const __m256 vlog2e = _mm256_set1_ps(1.44269504088896341f);
        const __m256 vln2hi = _mm256_set1_ps(0.693359375f);
        const __m256 vln2lo = _mm256_set1_ps(-2.12194440e-4f);
        const __m256 vc5    = _mm256_set1_ps(0.008333334f);
        const __m256 vc4    = _mm256_set1_ps(0.041666668f);
        const __m256 vc3    = _mm256_set1_ps(0.16666667f);
        const __m256 vc2    = _mm256_set1_ps(0.5f);
        const __m256 vone   = _mm256_set1_ps(1.0f);
        const __m256i v127  = _mm256_set1_epi32(127);
        __m256 vsum = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            const __m256 raw   = _mm256_sub_ps(_mm256_loadu_ps(in + i), vshift);
            const __m256 alive = _mm256_cmp_ps(raw, vmin, _CMP_GT_OQ);
            const __m256 x     = _mm256_min_ps(vzero, _mm256_max_ps(vmin, raw));
            const __m256 kf    = _mm256_round_ps(_mm256_mul_ps(x, vlog2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m256 r     = _mm256_fnmadd_ps(kf, vln2lo, _mm256_fnmadd_ps(kf, vln2hi, x));
            __m256 p = _mm256_fmadd_ps(vc5, r, vc4);
            p = _mm256_fmadd_ps(p, r, vc3);
            p = _mm256_fmadd_ps(p, r, vc2);
            p = _mm256_fmadd_ps(p, r, vone);
            p = _mm256_fmadd_ps(p, r, vone);
            const __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), v127);
            const __m256  sc = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
            const __m256  res = _mm256_and_ps(alive, _mm256_mul_ps(p, sc));
            _mm256_storeu_ps(out + i, res);
            vsum = _mm256_add_ps(vsum, res);
        }
        sum += hsum256_f32(vsum);
    }
#elif defined(OROCHI_ARCH_ARM64)
    {
        const float32x4_t vshift = vdupq_n_f32(shift);
        const float32x4_t vmin   = vdupq_n_f32(-87.3365f);
        const float32x4_t vzero  = vdupq_n_f32(0.0f);
        const float32x4_t vlog2e = vdupq_n_f32(1.44269504088896341f);
        const float32x4_t vln2hi = vdupq_n_f32(0.693359375f);
        const float32x4_t vln2lo = vdupq_n_f32(-2.12194440e-4f);
        const float32x4_t vc5    = vdupq_n_f32(0.008333334f);
        const float32x4_t vc4    = vdupq_n_f32(0.041666668f);
        const float32x4_t vc3    = vdupq_n_f32(0.16666667f);
        const float32x4_t vc2    = vdupq_n_f32(0.5f);
        const float32x4_t vone   = vdupq_n_f32(1.0f);
        const int32x4_t   v127   = vdupq_n_s32(127);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (; i + 4 <= n; i += 4) {
            const float32x4_t raw   = vsubq_f32(vld1q_f32(in + i), vshift);
            const uint32x4_t  alive = vcgtq_f32(raw, vmin);
            const float32x4_t x     = vminq_f32(vzero, vmaxq_f32(vmin, raw));
            const float32x4_t kf    = vrndnq_f32(vmulq_f32(x, vlog2e));
            const float32x4_t r     = vfmsq_f32(vfmsq_f32(x, kf, vln2hi), kf, vln2lo);
            float32x4_t p = vfmaq_f32(vc4, vc5, r);
            p = vfmaq_f32(vc3, p, r);
            p = vfmaq_f32(vc2, p, r);
            p = vfmaq_f32(vone, p, r);
            p = vfmaq_f32(vone, p, r);
            const int32x4_t   ki  = vaddq_s32(vcvtq_s32_f32(kf), v127);
            const float32x4_t sc  = vreinterpretq_f32_s32(vshlq_n_s32(ki, 23));
            const float32x4_t res = vbslq_f32(alive, vmulq_f32(p, sc), vzero);
            vst1q_f32(out + i, res);
            vsum = vaddq_f32(vsum, res);
        }
        sum += vaddvq_f32(vsum);
    }
#endif
    for (; i < n; ++i) {
        const float e = kv_fast_exp_neg_f32(in[i] - shift);
        out[i] = e;
        sum += e;
    }
    return sum;
}

// Vectorized in-place scale `dst[0..n-1] *= alpha` (called once per 64-token page in 2-pass FlashAttention!)
static inline void kv_scale_f32_vec(float* __restrict__ dst, int n, float alpha) {
    if (alpha == 1.0f) return;
    if (alpha == 0.0f) {
        std::memset(dst, 0, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    int d = 0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
    const __m512 va512 = _mm512_set1_ps(alpha);
    for (; d + 16 <= n; d += 16) {
        _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_loadu_ps(dst + d), va512));
    }
#endif
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m256 va256 = _mm256_set1_ps(alpha);
    for (; d + 8 <= n; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(dst + d), va256));
    }
#elif defined(OROCHI_ARCH_ARM64)
    const float32x4_t va = vdupq_n_f32(alpha);
    for (; d + 4 <= n; d += 4) {
        vst1q_f32(dst + d, vmulq_f32(vld1q_f32(dst + d), va));
    }
#endif
    for (; d < n; ++d) dst[d] *= alpha;
}

// ============================================================================
// 4-bit Symmetric Group-32 (Q4_0) KV Quantizer, Dequantizer & Direct SIMD Dot
// Layout per 32 elements: [uint16_t d_fp16][16 packed bytes: lo=q[j], hi=q[j+16]] = 18 bytes
// Symmetric range [-7, +7] offset by +8 -> nibbles in [1..15], exact zero preserved!
// ============================================================================
static inline size_t kv_q4_0_vec_bytes(int dim) {
    return (size_t)((dim + 31) / 32) * 18ULL;
}

static inline void kv_quantize_q4_0_f32(const float* __restrict__ src, int dim, uint8_t* __restrict__ dst) {
    const int nb = (dim + 31) / 32;
    for (int b = 0; b < nb; ++b) {
        const int base = b * 32;
        const int rem  = std::min(32, dim - base);
        float amax = 0.0f;
        for (int i = 0; i < rem; ++i) {
            float a = std::fabs(src[base + i]);
            if (a > amax) amax = a;
        }
        const float d   = amax * (1.0f / 7.0f);
        const float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = dst + (size_t)b * 18ULL;
        const uint16_t dh = f32_to_fp16(d);
        std::memcpy(bp, &dh, 2);
        uint8_t* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
            int q0 = 8;
            int q1 = 8;
            if (j < rem) {
                int v0 = (int)std::lrintf(src[base + j] * inv);
                q0 = std::max(-7, std::min(7, v0)) + 8;
            }
            if (j + 16 < rem) {
                int v1 = (int)std::lrintf(src[base + j + 16] * inv);
                q1 = std::max(-7, std::min(7, v1)) + 8;
            }
            qs[j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

static inline void kv_quantize_q4_0_fp16(const uint16_t* __restrict__ src, int dim, uint8_t* __restrict__ dst) {
    const int nb = (dim + 31) / 32;
    float tmp[32];
    for (int b = 0; b < nb; ++b) {
        const int base = b * 32;
        const int rem  = std::min(32, dim - base);
        float amax = 0.0f;
        for (int i = 0; i < rem; ++i) {
            float v = fp16_to_f32_simd(src[base + i]);
            tmp[i] = v;
            float a = std::fabs(v);
            if (a > amax) amax = a;
        }
        const float d   = amax * (1.0f / 7.0f);
        const float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = dst + (size_t)b * 18ULL;
        const uint16_t dh = f32_to_fp16(d);
        std::memcpy(bp, &dh, 2);
        uint8_t* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
            int q0 = 8;
            int q1 = 8;
            if (j < rem) {
                int v0 = (int)std::lrintf(tmp[j] * inv);
                q0 = std::max(-7, std::min(7, v0)) + 8;
            }
            if (j + 16 < rem) {
                int v1 = (int)std::lrintf(tmp[j + 16] * inv);
                q1 = std::max(-7, std::min(7, v1)) + 8;
            }
            qs[j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

static inline void kv_dequantize_q4_0_to_f32(const uint8_t* __restrict__ src, int dim, float* __restrict__ dst) {
    const int nb = (dim + 31) / 32;
    for (int b = 0; b < nb; ++b) {
        const int base = b * 32;
        const int rem  = std::min(32, dim - base);
        const uint8_t* bp = src + (size_t)b * 18ULL;
        const float d = fp16_to_f32_simd(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        if (rem == 32) {
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
            const __m128i raw  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
            const __m128i m0f  = _mm_set1_epi8(0x0F);
            const __m128i v8   = _mm_set1_epi8(8);
            const __m128i lo   = _mm_sub_epi8(_mm_and_si128(raw, m0f), v8);
            const __m128i hi   = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), v8);
            const __m256  vd   = _mm256_set1_ps(d);
            _mm256_storeu_ps(dst + base +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd));
            _mm256_storeu_ps(dst + base +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd));
            _mm256_storeu_ps(dst + base + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd));
            _mm256_storeu_ps(dst + base + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd));
            continue;
#endif
        }
        for (int j = 0; j < 16; ++j) {
            if (j < rem)      dst[base + j]      = (float)((int)(qs[j] & 0x0F) - 8) * d;
            if (j + 16 < rem) dst[base + j + 16] = (float)((int)(qs[j] >> 4)   - 8) * d;
        }
    }
}

static inline void kv_dequantize_q4_0_to_fp16(const uint8_t* __restrict__ src, int dim, uint16_t* __restrict__ dst) {
    const int nb = (dim + 31) / 32;
    for (int b = 0; b < nb; ++b) {
        const int base = b * 32;
        const int rem  = std::min(32, dim - base);
        const uint8_t* bp = src + (size_t)b * 18ULL;
        const float d = fp16_to_f32_simd(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        if (rem == 32) {
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
            const __m128i raw  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
            const __m128i m0f  = _mm_set1_epi8(0x0F);
            const __m128i v8   = _mm_set1_epi8(8);
            const __m128i lo   = _mm_sub_epi8(_mm_and_si128(raw, m0f), v8);
            const __m128i hi   = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), v8);
            const __m256  vd   = _mm256_set1_ps(d);
            __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd);
            __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd);
            __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd);
            __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + base +  0), _mm256_cvtps_ph(f0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + base +  8), _mm256_cvtps_ph(f1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + base + 16), _mm256_cvtps_ph(f2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + base + 24), _mm256_cvtps_ph(f3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            continue;
#elif defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const uint8x16_t raw = vld1q_u8(qs);
            const uint8x16_t m0f = vdupq_n_u8(0x0F);
            const int8x16_t  v8  = vdupq_n_s8(8);
            const int8x16_t  lo  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m0f)), v8);
            const int8x16_t  hi  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
            const float32x4_t vd = vdupq_n_f32(d);
            auto store8 = [&](int8x8_t v, int off) {
                int16x8_t s16 = vmovl_s8(v);
                float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))), vd);
                float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vd);
                float16x8_t h8 = vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1));
                vst1q_f16(reinterpret_cast<__fp16*>(dst + base + off), h8);
            };
            store8(vget_low_s8(lo),   0);
            store8(vget_high_s8(lo),  8);
            store8(vget_low_s8(hi),  16);
            store8(vget_high_s8(hi), 24);
            continue;
#endif
        }
        for (int j = 0; j < 16; ++j) {
            if (j < rem)      dst[base + j]      = f32_to_fp16((float)((int)(qs[j] & 0x0F) - 8) * d);
            if (j + 16 < rem) dst[base + j + 16] = f32_to_fp16((float)((int)(qs[j] >> 4)   - 8) * d);
        }
    }
}

// ============================================================================
// Direct SIMD Q4_0 Dot Product & Online-Softmax Accumulation (ZERO Dequant Buffer!)
// ============================================================================
static inline float kv_dot_q4_0_f32(const uint8_t* __restrict__ k_q4,
                                    const float* __restrict__ q_f32,
                                    int hd) {
    const int full_b = hd >> 5;
    float total = 0.0f;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i v8  = _mm_set1_epi8(8);
    __m256 vacc = _mm256_setzero_ps();
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = k_q4 + (size_t)b * 18ULL;
        const float*   qb = q_f32 + (size_t)(b << 5);
        const float    d  = fp16_to_f32_simd(rd_u16(bp));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
        const __m128i lo  = _mm_sub_epi8(_mm_and_si128(raw, m0f), v8);
        const __m128i hi  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), v8);
        __m256 s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(qb + 0));
        s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(qb + 8), s0);
        s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(qb + 16), s0);
        s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(qb + 24), s0);
        vacc = _mm256_fmadd_ps(s0, _mm256_set1_ps(d), vacc);
    }
    total = hsum256_f32(vacc);
#elif defined(OROCHI_ARCH_ARM64)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t  v8  = vdupq_n_s8(8);
    float32x4_t vacc0 = vdupq_n_f32(0.0f), vacc1 = vdupq_n_f32(0.0f);
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = k_q4 + (size_t)b * 18ULL;
        const float*   qb = q_f32 + (size_t)(b << 5);
        const float    d  = fp16_to_f32_simd(rd_u16(bp));
        const uint8x16_t raw = vld1q_u8(bp + 2);
        const int8x16_t  lo  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m0f)), v8);
        const int8x16_t  hi  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
        int16x8_t l0 = vmovl_s8(vget_low_s8(lo)),  l1 = vmovl_s8(vget_high_s8(lo));
        int16x8_t h0 = vmovl_s8(vget_low_s8(hi)),  h1 = vmovl_s8(vget_high_s8(hi));
        float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  vld1q_f32(qb +  0));
        float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vld1q_f32(qb +  4));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  vld1q_f32(qb +  8));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vld1q_f32(qb + 12));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  vld1q_f32(qb + 16));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vld1q_f32(qb + 20));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  vld1q_f32(qb + 24));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vld1q_f32(qb + 28));
        float32x4_t vd = vdupq_n_f32(d);
        vacc0 = vfmaq_f32(vacc0, s0, vd);
        vacc1 = vfmaq_f32(vacc1, s1, vd);
    }
    total = vaddvq_f32(vaddq_f32(vacc0, vacc1));
#else
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = k_q4 + (size_t)b * 18ULL;
        const float*   qb = q_f32 + (size_t)(b << 5);
        const float    d  = fp16_to_f32_simd(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        float s = 0.0f;
        for (int j = 0; j < 16; ++j) {
            s += (float)((int)(qs[j] & 0x0F) - 8) * qb[j] +
                 (float)((int)(qs[j] >> 4)   - 8) * qb[j + 16];
        }
        total += s * d;
    }
#endif
    const int rem = hd - (full_b << 5);
    if (rem > 0) {
        const uint8_t* bp = k_q4 + (size_t)full_b * 18ULL;
        const float*   qb = q_f32 + (size_t)(full_b << 5);
        const float    d  = fp16_to_f32_simd(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        float s = 0.0f;
        for (int j = 0; j < 16; ++j) {
            if (j < rem)      s += (float)((int)(qs[j] & 0x0F) - 8) * qb[j];
            if (j + 16 < rem) s += (float)((int)(qs[j] >> 4)   - 8) * qb[j + 16];
        }
        total += s * d;
    }
    return total;
}

static inline void kv_accum_q4_0_v(float* __restrict__ o,
                                   const uint8_t* __restrict__ v_q4,
                                   int hd, float alpha, float p) {
    const int full_b = hd >> 5;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i v8  = _mm_set1_epi8(8);
    const __m256  val = _mm256_set1_ps(alpha);
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = v_q4 + (size_t)b * 18ULL;
        float*         ob = o + (size_t)(b << 5);
        const __m256   vpd = _mm256_set1_ps(p * fp16_to_f32_simd(rd_u16(bp)));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
        const __m128i lo  = _mm_sub_epi8(_mm_and_si128(raw, m0f), v8);
        const __m128i hi  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), v8);
        _mm256_storeu_ps(ob +  0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vpd, _mm256_mul_ps(_mm256_loadu_ps(ob +  0), val)));
        _mm256_storeu_ps(ob +  8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vpd, _mm256_mul_ps(_mm256_loadu_ps(ob +  8), val)));
        _mm256_storeu_ps(ob + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vpd, _mm256_mul_ps(_mm256_loadu_ps(ob + 16), val)));
        _mm256_storeu_ps(ob + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vpd, _mm256_mul_ps(_mm256_loadu_ps(ob + 24), val)));
    }
#elif defined(OROCHI_ARCH_ARM64)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t  v8  = vdupq_n_s8(8);
    const float32x4_t val = vdupq_n_f32(alpha);
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = v_q4 + (size_t)b * 18ULL;
        float*         ob = o + (size_t)(b << 5);
        const float32x4_t vpd = vdupq_n_f32(p * fp16_to_f32_simd(rd_u16(bp)));
        const uint8x16_t raw = vld1q_u8(bp + 2);
        const int8x16_t  lo  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m0f)), v8);
        const int8x16_t  hi  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
        auto upd8 = [&](int8x8_t v, int off) {
            int16x8_t s16 = vmovl_s8(v);
            float32x4_t o0 = vfmaq_f32(vmulq_f32(vld1q_f32(ob + off),     val), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))),  vpd);
            float32x4_t o1 = vfmaq_f32(vmulq_f32(vld1q_f32(ob + off + 4), val), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vpd);
            vst1q_f32(ob + off,     o0);
            vst1q_f32(ob + off + 4, o1);
        };
        upd8(vget_low_s8(lo),   0);
        upd8(vget_high_s8(lo),  8);
        upd8(vget_low_s8(hi),  16);
        upd8(vget_high_s8(hi), 24);
    }
#else
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = v_q4 + (size_t)b * 18ULL;
        float*         ob = o + (size_t)(b << 5);
        const float    pd = p * fp16_to_f32_simd(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
            ob[j]      = ob[j]      * alpha + pd * (float)((int)(qs[j] & 0x0F) - 8);
            ob[j + 16] = ob[j + 16] * alpha + pd * (float)((int)(qs[j] >> 4)   - 8);
        }
    }
#endif
    const int rem = hd - (full_b << 5);
    if (rem > 0) {
        const uint8_t* bp = v_q4 + (size_t)full_b * 18ULL;
        float*         ob = o + (size_t)(full_b << 5);
        const float    pd = p * fp16_to_f32_simd(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
            if (j < rem)      ob[j]      = ob[j]      * alpha + pd * (float)((int)(qs[j] & 0x0F) - 8);
            if (j + 16 < rem) ob[j + 16] = ob[j + 16] * alpha + pd * (float)((int)(qs[j] >> 4)   - 8);
        }
    }
}

// ============================================================================
// 8-bit Symmetric Group-32 (Q8_0) Near-Lossless KV Quantizer, Dequantizer & Direct SIMD Kernels
// Layout per 32 elements: [uint16_t d_fp16][int8_t qs[32]] = 34 bytes vs 64 bytes FP16 (1.88x reduction!)
// Symmetric range [-127, +127]: exact zero preserved, < 1e-3 attention softmax error!
// ============================================================================
static inline size_t kv_q8_0_vec_bytes(int dim) {
    return (size_t)((dim + 31) / 32) * 34ULL;
}

static inline void kv_quantize_q8_0_block32_f32(const float* __restrict__ src32,
                                                uint8_t* __restrict__ bp) {
#if defined(OROCHI_ARCH_ARM64)
    const float32x4_t v0 = vld1q_f32(src32 +  0);
    const float32x4_t v1 = vld1q_f32(src32 +  4);
    const float32x4_t v2 = vld1q_f32(src32 +  8);
    const float32x4_t v3 = vld1q_f32(src32 + 12);
    const float32x4_t v4 = vld1q_f32(src32 + 16);
    const float32x4_t v5 = vld1q_f32(src32 + 20);
    const float32x4_t v6 = vld1q_f32(src32 + 24);
    const float32x4_t v7 = vld1q_f32(src32 + 28);
    float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                               vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
    float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                               vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
    const float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
    const float d    = amax * (1.0f / 127.0f);
    const uint16_t dh = f32_to_fp16(d);
    std::memcpy(bp, &dh, 2);
    const float d_q = fp16_to_f32_simd(dh);
    const float inv = (d_q > 1e-12f) ? (1.0f / d_q) : 0.0f;
    const float32x4_t vinv = vdupq_n_f32(inv);
    const int8x16_t vmin8  = vdupq_n_s8(-127);
    auto pack16 = [&](float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t e) -> int8x16_t {
        int16x8_t ab = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a, vinv))),
                                    vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(b, vinv))));
        int16x8_t ce = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(c, vinv))),
                                    vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(e, vinv))));
        return vmaxq_s8(vcombine_s8(vqmovn_s16(ab), vqmovn_s16(ce)), vmin8);
    };
    int8_t* qs = reinterpret_cast<int8_t*>(bp + 2);
    vst1q_s8(qs +  0, pack16(v0, v1, v2, v3));
    vst1q_s8(qs + 16, pack16(v4, v5, v6, v7));
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 v0 = _mm256_loadu_ps(src32 +  0);
    const __m256 v1 = _mm256_loadu_ps(src32 +  8);
    const __m256 v2 = _mm256_loadu_ps(src32 + 16);
    const __m256 v3 = _mm256_loadu_ps(src32 + 24);
    __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
    __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
    __m256 m   = _mm256_max_ps(m01, m23);
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    const float amax = _mm_cvtss_f32(m128);
    const float d    = amax * (1.0f / 127.0f);
    const uint16_t dh = f32_to_fp16(d);
    std::memcpy(bp, &dh, 2);
    const float d_q = fp16_to_f32_simd(dh);
    const float inv = (d_q > 1e-12f) ? (1.0f / d_q) : 0.0f;
    const __m256  vinv = _mm256_set1_ps(inv);
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);
    auto q8_lane = [&](__m256 v) -> __m128i {
        __m256i qi = _mm256_cvtps_epi32(_mm256_mul_ps(v, vinv));
        qi = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, qi));
        return _mm_packs_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
    };
    __m128i p0 = q8_lane(v0), p1 = q8_lane(v1), p2 = q8_lane(v2), p3 = q8_lane(v3);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(bp +  2), _mm_packs_epi16(p0, p1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(bp + 18), _mm_packs_epi16(p2, p3));
#else
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = std::fabs(src32[i]);
        if (a > amax) amax = a;
    }
    const float d = amax * (1.0f / 127.0f);
    const uint16_t dh = f32_to_fp16(d);
    std::memcpy(bp, &dh, 2);
    const float d_q = fp16_to_f32_simd(dh);
    const float inv = (d_q > 1e-12f) ? (1.0f / d_q) : 0.0f;
    int8_t* qs = reinterpret_cast<int8_t*>(bp + 2);
    for (int i = 0; i < 32; ++i) {
        int v = (int)std::lrintf(src32[i] * inv);
        qs[i] = (int8_t)std::max(-127, std::min(127, v));
    }
#endif
}

static inline void kv_quantize_q8_0_f32(const float* __restrict__ src, int dim, uint8_t* __restrict__ dst) {
    const int full_b = dim >> 5;
    for (int b = 0; b < full_b; ++b) {
        kv_quantize_q8_0_block32_f32(src + (size_t)(b << 5), dst + (size_t)b * 34ULL);
    }
    const int rem = dim - (full_b << 5);
    if (rem > 0) {
        float tmp[32];
        for (int i = 0; i < rem; ++i) tmp[i] = src[(full_b << 5) + i];
        for (int i = rem; i < 32; ++i) tmp[i] = 0.0f;
        kv_quantize_q8_0_block32_f32(tmp, dst + (size_t)full_b * 34ULL);
    }
}

static inline void kv_quantize_q8_0_fp16(const uint16_t* __restrict__ src, int dim, uint8_t* __restrict__ dst) {
    const int nb = (dim + 31) / 32;
    float tmp[32];
    for (int b = 0; b < nb; ++b) {
        const int base = b * 32;
        const int rem  = std::min(32, dim - base);
        if (rem == 32) {
#if defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            for (int i = 0; i < 32; i += 8) {
                float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(src + base + i));
                vst1q_f32(tmp + i,     vcvt_f32_f16(vget_low_f16(h)));
                vst1q_f32(tmp + i + 4, vcvt_f32_f16(vget_high_f16(h)));
            }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
            for (int i = 0; i < 32; i += 8) {
                __m256 f = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + base + i)));
                _mm256_storeu_ps(tmp + i, f);
            }
#else
            for (int i = 0; i < 32; ++i) tmp[i] = fp16_to_f32_simd(src[base + i]);
#endif
        } else {
            for (int i = 0; i < rem; ++i) tmp[i] = fp16_to_f32_simd(src[base + i]);
            for (int i = rem; i < 32; ++i) tmp[i] = 0.0f;
        }
        kv_quantize_q8_0_block32_f32(tmp, dst + (size_t)b * 34ULL);
    }
}

static inline void kv_dequantize_q8_0_to_f32(const uint8_t* __restrict__ src, int dim, float* __restrict__ dst) {
    const int nb = (dim + 31) / 32;
    for (int b = 0; b < nb; ++b) {
        const int base = b * 32;
        const int rem  = std::min(32, dim - base);
        const uint8_t* bp = src + (size_t)b * 34ULL;
        const float d = fp16_to_f32_simd(rd_u16(bp));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        if (rem == 32) {
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
            const __m256 vd = _mm256_set1_ps(d);
            _mm256_storeu_ps(dst + base +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  0)))), vd));
            _mm256_storeu_ps(dst + base +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  8)))), vd));
            _mm256_storeu_ps(dst + base + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16)))), vd));
            _mm256_storeu_ps(dst + base + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24)))), vd));
            continue;
#elif defined(OROCHI_ARCH_ARM64)
            const float32x4_t vd = vdupq_n_f32(d);
            const int8x16_t q0 = vld1q_s8(qs +  0);
            const int8x16_t q1 = vld1q_s8(qs + 16);
            auto store8 = [&](int8x8_t v, int off) {
                int16x8_t s16 = vmovl_s8(v);
                vst1q_f32(dst + base + off,     vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))),  vd));
                vst1q_f32(dst + base + off + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vd));
            };
            store8(vget_low_s8(q0),   0);
            store8(vget_high_s8(q0),  8);
            store8(vget_low_s8(q1),  16);
            store8(vget_high_s8(q1), 24);
            continue;
#endif
        }
        for (int i = 0; i < rem; ++i) dst[base + i] = (float)qs[i] * d;
    }
}

static inline void kv_dequantize_q8_0_to_fp16(const uint8_t* __restrict__ src, int dim, uint16_t* __restrict__ dst) {
    const int nb = (dim + 31) / 32;
    for (int b = 0; b < nb; ++b) {
        const int base = b * 32;
        const int rem  = std::min(32, dim - base);
        const uint8_t* bp = src + (size_t)b * 34ULL;
        const float d = fp16_to_f32_simd(rd_u16(bp));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        if (rem == 32) {
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
            const __m256 vd = _mm256_set1_ps(d);
            __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  0)))), vd);
            __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  8)))), vd);
            __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16)))), vd);
            __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24)))), vd);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + base +  0), _mm256_cvtps_ph(f0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + base +  8), _mm256_cvtps_ph(f1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + base + 16), _mm256_cvtps_ph(f2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + base + 24), _mm256_cvtps_ph(f3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            continue;
#elif defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const float32x4_t vd = vdupq_n_f32(d);
            const int8x16_t q0 = vld1q_s8(qs +  0);
            const int8x16_t q1 = vld1q_s8(qs + 16);
            auto store8 = [&](int8x8_t v, int off) {
                int16x8_t s16 = vmovl_s8(v);
                float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))),  vd);
                float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vd);
                float16x8_t h8 = vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1));
                vst1q_f16(reinterpret_cast<__fp16*>(dst + base + off), h8);
            };
            store8(vget_low_s8(q0),   0);
            store8(vget_high_s8(q0),  8);
            store8(vget_low_s8(q1),  16);
            store8(vget_high_s8(q1), 24);
            continue;
#endif
        }
        for (int i = 0; i < rem; ++i) dst[base + i] = f32_to_fp16((float)qs[i] * d);
    }
}

// ============================================================================
// Direct SIMD Q8_0 Dot Product & Online-Softmax Accumulation (AVX-512 / AVX2 / NEON)
// ============================================================================
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
static inline bool cpu_has_avx512_kv() {
    static const bool v = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("f16c") &&
               __builtin_cpu_supports("fma");
    }();
    return v;
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,f16c,fma")))
static inline float kv_dot_q8_0_f32_avx512(const uint8_t* __restrict__ k_q8,
                                           const float* __restrict__ q_f32,
                                           int full_b) {
    __m512 vacc = _mm512_setzero_ps();
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = k_q8 + (size_t)b * 34ULL;
        const float*   qb = q_f32 + (size_t)(b << 5);
        const float    d  = _cvtsh_ss(rd_u16(bp));
        const __m128i  q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp +  2));
        const __m128i  q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 18));
        __m512 s = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), _mm512_loadu_ps(qb +  0));
        s = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), _mm512_loadu_ps(qb + 16), s);
        vacc = _mm512_fmadd_ps(s, _mm512_set1_ps(d), vacc);
    }
    return _mm512_reduce_add_ps(vacc);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,f16c,fma")))
static inline void kv_accum_q8_0_v_avx512(float* __restrict__ o,
                                          const uint8_t* __restrict__ v_q8,
                                          int full_b, float alpha, float p) {
    const __m512 val = _mm512_set1_ps(alpha);
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp  = v_q8 + (size_t)b * 34ULL;
        float*         ob  = o + (size_t)(b << 5);
        const __m512   vpd = _mm512_set1_ps(p * _cvtsh_ss(rd_u16(bp)));
        const __m128i  q0  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp +  2));
        const __m128i  q1  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 18));
        const __m512   f0  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0));
        const __m512   f1  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1));
        _mm512_storeu_ps(ob +  0, _mm512_fmadd_ps(f0, vpd, _mm512_mul_ps(_mm512_loadu_ps(ob +  0), val)));
        _mm512_storeu_ps(ob + 16, _mm512_fmadd_ps(f1, vpd, _mm512_mul_ps(_mm512_loadu_ps(ob + 16), val)));
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,f16c,fma")))
static inline void kv_q8_fma_single_avx512(float* __restrict__ o,
                                           const uint8_t* __restrict__ v_q8,
                                           int full_b, float p) {
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp  = v_q8 + (size_t)b * 34ULL;
        float*         ob  = o + (size_t)(b << 5);
        const __m512   vpd = _mm512_set1_ps(p * _cvtsh_ss(rd_u16(bp)));
        const __m128i  q0  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp +  2));
        const __m128i  q1  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 18));
        const __m512   f0  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0));
        const __m512   f1  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1));
        _mm512_storeu_ps(ob +  0, _mm512_fmadd_ps(f0, vpd, _mm512_loadu_ps(ob +  0)));
        _mm512_storeu_ps(ob + 16, _mm512_fmadd_ps(f1, vpd, _mm512_loadu_ps(ob + 16)));
    }
}
#endif

static inline float kv_dot_q8_0_f32(const uint8_t* __restrict__ k_q8,
                                    const float* __restrict__ q_f32,
                                    int hd) {
    const int full_b = hd >> 5;
    float total = 0.0f;
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_kv()) {
        total = kv_dot_q8_0_f32_avx512(k_q8, q_f32, full_b);
    } else
#endif
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    {
        __m256 vacc = _mm256_setzero_ps();
        for (int b = 0; b < full_b; ++b) {
            const uint8_t* bp = k_q8 + (size_t)b * 34ULL;
            const float*   qb = q_f32 + (size_t)(b << 5);
            const float    d  = fp16_to_f32_simd(rd_u16(bp));
            const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
            __m256 s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  0)))), _mm256_loadu_ps(qb +  0));
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  8)))), _mm256_loadu_ps(qb +  8), s0);
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16)))), _mm256_loadu_ps(qb + 16), s0);
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24)))), _mm256_loadu_ps(qb + 24), s0);
            vacc = _mm256_fmadd_ps(s0, _mm256_set1_ps(d), vacc);
        }
        total = hsum256_f32(vacc);
    }
#elif defined(OROCHI_ARCH_ARM64)
    {
        float32x4_t vacc0 = vdupq_n_f32(0.0f), vacc1 = vdupq_n_f32(0.0f);
        for (int b = 0; b < full_b; ++b) {
            const uint8_t* bp = k_q8 + (size_t)b * 34ULL;
            const float*   qb = q_f32 + (size_t)(b << 5);
            const float    d  = fp16_to_f32_simd(rd_u16(bp));
            const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
            const int8x16_t q0 = vld1q_s8(qs +  0);
            const int8x16_t q1 = vld1q_s8(qs + 16);
            int16x8_t w0 = vmovl_s8(vget_low_s8(q0)), w1 = vmovl_s8(vget_high_s8(q0));
            int16x8_t w2 = vmovl_s8(vget_low_s8(q1)), w3 = vmovl_s8(vget_high_s8(q1));
            float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))),  vld1q_f32(qb +  0));
            float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0))), vld1q_f32(qb +  4));
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))),  vld1q_f32(qb +  8));
            s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1))), vld1q_f32(qb + 12));
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2))),  vld1q_f32(qb + 16));
            s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2))), vld1q_f32(qb + 20));
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3))),  vld1q_f32(qb + 24));
            s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3))), vld1q_f32(qb + 28));
            const float32x4_t vd = vdupq_n_f32(d);
            vacc0 = vfmaq_f32(vacc0, s0, vd);
            vacc1 = vfmaq_f32(vacc1, s1, vd);
        }
        total = vaddvq_f32(vaddq_f32(vacc0, vacc1));
    }
#else
    {
        for (int b = 0; b < full_b; ++b) {
            const uint8_t* bp = k_q8 + (size_t)b * 34ULL;
            const float*   qb = q_f32 + (size_t)(b << 5);
            const float    d  = fp16_to_f32_simd(rd_u16(bp));
            const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
            float s = 0.0f;
            for (int i = 0; i < 32; ++i) s += (float)qs[i] * qb[i];
            total += s * d;
        }
    }
#endif
    const int rem = hd - (full_b << 5);
    if (rem > 0) {
        const uint8_t* bp = k_q8 + (size_t)full_b * 34ULL;
        const float*   qb = q_f32 + (size_t)(full_b << 5);
        const float    d  = fp16_to_f32_simd(rd_u16(bp));
        const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
        float s = 0.0f;
        for (int i = 0; i < rem; ++i) s += (float)qs[i] * qb[i];
        total += s * d;
    }
    return total;
}

static inline void kv_accum_q8_0_v(float* __restrict__ o,
                                   const uint8_t* __restrict__ v_q8,
                                   int hd, float alpha, float p) {
    const int full_b = hd >> 5;
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_kv()) {
        kv_accum_q8_0_v_avx512(o, v_q8, full_b, alpha, p);
    } else
#endif
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    {
        const __m256 val = _mm256_set1_ps(alpha);
        for (int b = 0; b < full_b; ++b) {
            const uint8_t* bp  = v_q8 + (size_t)b * 34ULL;
            float*         ob  = o + (size_t)(b << 5);
            const __m256   vpd = _mm256_set1_ps(p * fp16_to_f32_simd(rd_u16(bp)));
            const int8_t*  qs  = reinterpret_cast<const int8_t*>(bp + 2);
            _mm256_storeu_ps(ob +  0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  0)))), vpd, _mm256_mul_ps(_mm256_loadu_ps(ob +  0), val)));
            _mm256_storeu_ps(ob +  8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  8)))), vpd, _mm256_mul_ps(_mm256_loadu_ps(ob +  8), val)));
            _mm256_storeu_ps(ob + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16)))), vpd, _mm256_mul_ps(_mm256_loadu_ps(ob + 16), val)));
            _mm256_storeu_ps(ob + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24)))), vpd, _mm256_mul_ps(_mm256_loadu_ps(ob + 24), val)));
        }
    }
#elif defined(OROCHI_ARCH_ARM64)
    {
        const float32x4_t val = vdupq_n_f32(alpha);
        for (int b = 0; b < full_b; ++b) {
            const uint8_t* bp  = v_q8 + (size_t)b * 34ULL;
            float*         ob  = o + (size_t)(b << 5);
            const float32x4_t vpd = vdupq_n_f32(p * fp16_to_f32_simd(rd_u16(bp)));
            const int8_t*  qs  = reinterpret_cast<const int8_t*>(bp + 2);
            const int8x16_t q0 = vld1q_s8(qs +  0);
            const int8x16_t q1 = vld1q_s8(qs + 16);
            auto upd8 = [&](int8x8_t v, int off) {
                int16x8_t s16 = vmovl_s8(v);
                float32x4_t o0 = vfmaq_f32(vmulq_f32(vld1q_f32(ob + off),     val), vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))),  vpd);
                float32x4_t o1 = vfmaq_f32(vmulq_f32(vld1q_f32(ob + off + 4), val), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vpd);
                vst1q_f32(ob + off,     o0);
                vst1q_f32(ob + off + 4, o1);
            };
            upd8(vget_low_s8(q0),   0);
            upd8(vget_high_s8(q0),  8);
            upd8(vget_low_s8(q1),  16);
            upd8(vget_high_s8(q1), 24);
        }
    }
#else
    {
        for (int b = 0; b < full_b; ++b) {
            const uint8_t* bp = v_q8 + (size_t)b * 34ULL;
            float*         ob = o + (size_t)(b << 5);
            const float    pd = p * fp16_to_f32_simd(rd_u16(bp));
            const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
            for (int i = 0; i < 32; ++i) ob[i] = ob[i] * alpha + pd * (float)qs[i];
        }
    }
#endif
    const int rem = hd - (full_b << 5);
    if (rem > 0) {
        const uint8_t* bp = v_q8 + (size_t)full_b * 34ULL;
        float*         ob = o + (size_t)(full_b << 5);
        const float    pd = p * fp16_to_f32_simd(rd_u16(bp));
        const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
        for (int i = 0; i < rem; ++i) ob[i] = ob[i] * alpha + pd * (float)qs[i];
    }
}

// ============================================================================
// SIMD FP16 Dot Product & Online-Softmax Accumulation Helpers
// ============================================================================
static inline float kv_dot_fp16_f32(const uint16_t* __restrict__ k_fp16,
                                    const float* __restrict__ q_f32,
                                    int hd) {
    float dot = 0.0f;
    int d = 0;
#if defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    for (; d + 8 <= hd; d += 8) {
        float16x8_t kh = vld1q_f16(reinterpret_cast<const __fp16*>(k_fp16 + d));
        acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(kh)),  vld1q_f32(q_f32 + d));
        acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(kh)), vld1q_f32(q_f32 + d + 4));
    }
    dot = vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; d + 16 <= hd; d += 16) {
        __m512 kf = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_fp16 + d)));
        acc = _mm512_fmadd_ps(kf, _mm512_loadu_ps(q_f32 + d), acc);
    }
    dot = _mm512_reduce_add_ps(acc);
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
    __m256 acc = _mm256_setzero_ps();
    for (; d + 8 <= hd; d += 8) {
        __m256 kf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_fp16 + d)));
        acc = _mm256_fmadd_ps(kf, _mm256_loadu_ps(q_f32 + d), acc);
    }
    dot = hsum256_f32(acc);
#endif
    for (; d < hd; ++d) dot += fp16_to_f32_fast(k_fp16[d]) * q_f32[d];
    return dot;
}

// Quest-style per-dimension min/max bounding-box upper-bound page score:
//   score(q, p) = sum_{d=0..hd-1} max(q[d] * k_min[d], q[d] * k_max[d])
// Because k_min[d] <= k*[d] <= k_max[d] for every token k* in page p,
// score(q, p) >= dot(q, k*) is mathematically guaranteed — boilerplate can never drown out a needle!
static inline float kv_bbox_score_fp16_f32(const uint16_t* __restrict__ k_min_fp16,
                                           const uint16_t* __restrict__ k_max_fp16,
                                           const float* __restrict__ q_f32,
                                           int hd) {
    float score = 0.0f;
    int d = 0;
#if defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    for (; d + 8 <= hd; d += 8) {
        const float16x8_t hmin = vld1q_f16(reinterpret_cast<const __fp16*>(k_min_fp16 + d));
        const float16x8_t hmax = vld1q_f16(reinterpret_cast<const __fp16*>(k_max_fp16 + d));
        const float32x4_t q0   = vld1q_f32(q_f32 + d);
        const float32x4_t q1   = vld1q_f32(q_f32 + d + 4);
        const float32x4_t m0   = vmaxq_f32(vmulq_f32(q0, vcvt_f32_f16(vget_low_f16(hmin))),
                                           vmulq_f32(q0, vcvt_f32_f16(vget_low_f16(hmax))));
        const float32x4_t m1   = vmaxq_f32(vmulq_f32(q1, vcvt_f32_f16(vget_high_f16(hmin))),
                                           vmulq_f32(q1, vcvt_f32_f16(vget_high_f16(hmax))));
        acc0 = vaddq_f32(acc0, m0);
        acc1 = vaddq_f32(acc1, m1);
    }
    score = vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; d + 16 <= hd; d += 16) {
        const __m512 vmin = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_min_fp16 + d)));
        const __m512 vmax = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_max_fp16 + d)));
        const __m512 vq   = _mm512_loadu_ps(q_f32 + d);
        acc = _mm512_add_ps(acc, _mm512_max_ps(_mm512_mul_ps(vq, vmin), _mm512_mul_ps(vq, vmax)));
    }
    score = _mm512_reduce_add_ps(acc);
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
    __m256 acc = _mm256_setzero_ps();
    for (; d + 8 <= hd; d += 8) {
        const __m256 vmin = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_min_fp16 + d)));
        const __m256 vmax = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_max_fp16 + d)));
        const __m256 vq   = _mm256_loadu_ps(q_f32 + d);
        acc = _mm256_add_ps(acc, _mm256_max_ps(_mm256_mul_ps(vq, vmin), _mm256_mul_ps(vq, vmax)));
    }
    score = hsum256_f32(acc);
#endif
    for (; d < hd; ++d) {
        const float qd = q_f32[d];
        const float a  = qd * fp16_to_f32_fast(k_min_fp16[d]);
        const float b  = qd * fp16_to_f32_fast(k_max_fp16[d]);
        score += (a > b) ? a : b;
    }
    return score;
}

static inline void kv_accum_fp16_v(float* __restrict__ o,
                                   const uint16_t* __restrict__ v_fp16,
                                   int hd, float alpha, float p) {
    int d = 0;
#if defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t val = vdupq_n_f32(alpha), vp = vdupq_n_f32(p);
    for (; d + 8 <= hd; d += 8) {
        float16x8_t vh = vld1q_f16(reinterpret_cast<const __fp16*>(v_fp16 + d));
        float32x4_t o0 = vfmaq_f32(vmulq_f32(vld1q_f32(o + d),     val), vcvt_f32_f16(vget_low_f16(vh)),  vp);
        float32x4_t o1 = vfmaq_f32(vmulq_f32(vld1q_f32(o + d + 4), val), vcvt_f32_f16(vget_high_f16(vh)), vp);
        vst1q_f32(o + d,     o0);
        vst1q_f32(o + d + 4, o1);
    }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
    __m512 val = _mm512_set1_ps(alpha), vp = _mm512_set1_ps(p);
    for (; d + 16 <= hd; d += 16) {
        __m512 vf = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v_fp16 + d)));
        __m512 ov = _mm512_fmadd_ps(vf, vp, _mm512_mul_ps(_mm512_loadu_ps(o + d), val));
        _mm512_storeu_ps(o + d, ov);
    }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
    __m256 val = _mm256_set1_ps(alpha), vp = _mm256_set1_ps(p);
    for (; d + 8 <= hd; d += 8) {
        __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v_fp16 + d)));
        __m256 ov = _mm256_fmadd_ps(vf, vp, _mm256_mul_ps(_mm256_loadu_ps(o + d), val));
        _mm256_storeu_ps(o + d, ov);
    }
#endif
    for (; d < hd; ++d) o[d] = o[d] * alpha + p * fp16_to_f32_fast(v_fp16[d]);
}

// ============================================================================
// Batched Multi-Query Single-Pass SIMD Kernels (Q8_0, FP16, Q4_0)
// Dequantize each KV block ONCE in registers and evaluate across `nq` queries!
// ============================================================================
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
template <int NQ>
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,f16c,fma")))
static inline void kv_q8_dot_multi_avx512_n(const uint8_t* __restrict__ k_q8,
                                            const float* const* __restrict__ q_ptrs,
                                            int full_b,
                                            float* __restrict__ dots_out) {
    __m512 vacc[NQ];
    const float* qp[NQ];
    for (int i = 0; i < NQ; ++i) {
        vacc[i] = _mm512_setzero_ps();
        qp[i]   = q_ptrs[i];
    }
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = k_q8 + (size_t)b * 34ULL;
        const __m512   vd = _mm512_set1_ps(_cvtsh_ss(rd_u16(bp)));
        const __m128i  q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp +  2));
        const __m128i  q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 18));
        const __m512   f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0));
        const __m512   f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1));
        const size_t  off = (size_t)(b << 5);
        for (int i = 0; i < NQ; ++i) {
            __m512 s = _mm512_mul_ps(f0, _mm512_loadu_ps(qp[i] + off +  0));
            s        = _mm512_fmadd_ps(f1, _mm512_loadu_ps(qp[i] + off + 16), s);
            vacc[i]  = _mm512_fmadd_ps(s, vd, vacc[i]);
        }
    }
    for (int i = 0; i < NQ; ++i) {
        dots_out[i] = _mm512_reduce_add_ps(vacc[i]);
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,f16c,fma")))
static inline void kv_q8_axpy_multi_avx512(float* const* __restrict__ o_ptrs,
                                           const uint8_t* __restrict__ v_q8,
                                           int nq, int full_b,
                                           const float* __restrict__ alphas,
                                           const float* __restrict__ ps) {
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = v_q8 + (size_t)b * 34ULL;
        const float    d  = _cvtsh_ss(rd_u16(bp));
        const __m128i  q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp +  2));
        const __m128i  q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 18));
        const __m512   f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0));
        const __m512   f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1));
        const size_t  off = (size_t)(b << 5);
        for (int i = 0; i < nq; ++i) {
            float*       ob  = o_ptrs[i] + off;
            const __m512 val = _mm512_set1_ps(alphas[i]);
            const __m512 vpd = _mm512_set1_ps(ps[i] * d);
            _mm512_storeu_ps(ob +  0, _mm512_fmadd_ps(f0, vpd, _mm512_mul_ps(_mm512_loadu_ps(ob +  0), val)));
            _mm512_storeu_ps(ob + 16, _mm512_fmadd_ps(f1, vpd, _mm512_mul_ps(_mm512_loadu_ps(ob + 16), val)));
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,f16c,fma")))
static inline void kv_q8_fma_multi_avx512(float* const* __restrict__ o_ptrs,
                                          const uint8_t* __restrict__ v_q8,
                                          int nq, int full_b,
                                          const float* __restrict__ ps) {
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = v_q8 + (size_t)b * 34ULL;
        const float    d  = _cvtsh_ss(rd_u16(bp));
        const __m128i  q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp +  2));
        const __m128i  q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 18));
        const __m512   f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0));
        const __m512   f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1));
        const size_t  off = (size_t)(b << 5);
        for (int i = 0; i < nq; ++i) {
            if (ps[i] == 0.0f) continue;
            float*       ob  = o_ptrs[i] + off;
            const __m512 vpd = _mm512_set1_ps(ps[i] * d);
            _mm512_storeu_ps(ob +  0, _mm512_fmadd_ps(f0, vpd, _mm512_loadu_ps(ob +  0)));
            _mm512_storeu_ps(ob + 16, _mm512_fmadd_ps(f1, vpd, _mm512_loadu_ps(ob + 16)));
        }
    }
}
#endif

#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
template <int NQ>
static inline void kv_q8_dot_multi_avx2_n(const uint8_t* __restrict__ k_q8,
                                          const float* const* __restrict__ q_ptrs,
                                          int full_b,
                                          float* __restrict__ dots_out) {
    __m256 vacc[NQ];
    const float* qp[NQ];
    for (int i = 0; i < NQ; ++i) {
        vacc[i] = _mm256_setzero_ps();
        qp[i]   = q_ptrs[i];
    }
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = k_q8 + (size_t)b * 34ULL;
        const __m256   vd = _mm256_set1_ps(fp16_to_f32_simd(rd_u16(bp)));
        const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
        const __m256   f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  0))));
        const __m256   f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  8))));
        const __m256   f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16))));
        const __m256   f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24))));
        const size_t  off = (size_t)(b << 5);
        for (int i = 0; i < NQ; ++i) {
            __m256 s0 = _mm256_mul_ps(f0, _mm256_loadu_ps(qp[i] + off +  0));
            s0        = _mm256_fmadd_ps(f1, _mm256_loadu_ps(qp[i] + off +  8), s0);
            s0        = _mm256_fmadd_ps(f2, _mm256_loadu_ps(qp[i] + off + 16), s0);
            s0        = _mm256_fmadd_ps(f3, _mm256_loadu_ps(qp[i] + off + 24), s0);
            vacc[i]   = _mm256_fmadd_ps(s0, vd, vacc[i]);
        }
    }
    for (int i = 0; i < NQ; ++i) {
        dots_out[i] = hsum256_f32(vacc[i]);
    }
}
#elif defined(OROCHI_ARCH_ARM64)
template <int NQ>
static inline void kv_q8_dot_multi_neon_n(const uint8_t* __restrict__ k_q8,
                                          const float* const* __restrict__ q_ptrs,
                                          int full_b,
                                          float* __restrict__ dots_out) {
    float32x4_t vacc0[NQ];
    float32x4_t vacc1[NQ];
    const float* qp[NQ];
    for (int i = 0; i < NQ; ++i) {
        vacc0[i] = vdupq_n_f32(0.0f);
        vacc1[i] = vdupq_n_f32(0.0f);
        qp[i]    = q_ptrs[i];
    }
    for (int b = 0; b < full_b; ++b) {
        const uint8_t*    bp = k_q8 + (size_t)b * 34ULL;
        const float32x4_t vd = vdupq_n_f32(fp16_to_f32_simd(rd_u16(bp)));
        const int8_t*     qs = reinterpret_cast<const int8_t*>(bp + 2);
        const int8x16_t   q0 = vld1q_s8(qs +  0);
        const int8x16_t   q1 = vld1q_s8(qs + 16);
        const int16x8_t   w0 = vmovl_s8(vget_low_s8(q0));
        const int16x8_t   w1 = vmovl_s8(vget_high_s8(q0));
        const int16x8_t   w2 = vmovl_s8(vget_low_s8(q1));
        const int16x8_t   w3 = vmovl_s8(vget_high_s8(q1));
        const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0)));
        const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0)));
        const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1)));
        const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1)));
        const float32x4_t f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2)));
        const float32x4_t f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2)));
        const float32x4_t f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3)));
        const float32x4_t f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3)));
        const size_t off = (size_t)(b << 5);
        for (int i = 0; i < NQ; ++i) {
            const float* qb = qp[i] + off;
            float32x4_t s0 = vmulq_f32(f0, vld1q_f32(qb +  0));
            float32x4_t s1 = vmulq_f32(f1, vld1q_f32(qb +  4));
            s0 = vfmaq_f32(s0, f2, vld1q_f32(qb +  8));
            s1 = vfmaq_f32(s1, f3, vld1q_f32(qb + 12));
            s0 = vfmaq_f32(s0, f4, vld1q_f32(qb + 16));
            s1 = vfmaq_f32(s1, f5, vld1q_f32(qb + 20));
            s0 = vfmaq_f32(s0, f6, vld1q_f32(qb + 24));
            s1 = vfmaq_f32(s1, f7, vld1q_f32(qb + 28));
            vacc0[i] = vfmaq_f32(vacc0[i], s0, vd);
            vacc1[i] = vfmaq_f32(vacc1[i], s1, vd);
        }
    }
    for (int i = 0; i < NQ; ++i) {
        dots_out[i] = vaddvq_f32(vaddq_f32(vacc0[i], vacc1[i]));
    }
}
#endif

static inline void kv_q8_dot_multi(const uint8_t* __restrict__ k_q8,
                                   const float* const* __restrict__ q_ptrs,
                                   int nq, int hd,
                                   float* __restrict__ dots_out) {
    if (nq <= 0) return;
    if (nq == 1) {
        dots_out[0] = kv_dot_q8_0_f32(k_q8, q_ptrs[0], hd);
        return;
    }
    const int full_b = hd >> 5;
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_kv()) {
        for (int q0 = 0; q0 < nq; q0 += 16) {
            const int tile = std::min(16, nq - q0);
            const float* const* qt = q_ptrs + q0;
            float*              dt = dots_out + q0;
            switch (tile) {
                case 16: kv_q8_dot_multi_avx512_n<16>(k_q8, qt, full_b, dt); break;
                case 15: kv_q8_dot_multi_avx512_n<15>(k_q8, qt, full_b, dt); break;
                case 14: kv_q8_dot_multi_avx512_n<14>(k_q8, qt, full_b, dt); break;
                case 13: kv_q8_dot_multi_avx512_n<13>(k_q8, qt, full_b, dt); break;
                case 12: kv_q8_dot_multi_avx512_n<12>(k_q8, qt, full_b, dt); break;
                case 11: kv_q8_dot_multi_avx512_n<11>(k_q8, qt, full_b, dt); break;
                case 10: kv_q8_dot_multi_avx512_n<10>(k_q8, qt, full_b, dt); break;
                case  9: kv_q8_dot_multi_avx512_n< 9>(k_q8, qt, full_b, dt); break;
                case  8: kv_q8_dot_multi_avx512_n< 8>(k_q8, qt, full_b, dt); break;
                case  7: kv_q8_dot_multi_avx512_n< 7>(k_q8, qt, full_b, dt); break;
                case  6: kv_q8_dot_multi_avx512_n< 6>(k_q8, qt, full_b, dt); break;
                case  5: kv_q8_dot_multi_avx512_n< 5>(k_q8, qt, full_b, dt); break;
                case  4: kv_q8_dot_multi_avx512_n< 4>(k_q8, qt, full_b, dt); break;
                case  3: kv_q8_dot_multi_avx512_n< 3>(k_q8, qt, full_b, dt); break;
                case  2: kv_q8_dot_multi_avx512_n< 2>(k_q8, qt, full_b, dt); break;
                default: dt[0] = kv_dot_q8_0_f32_avx512(k_q8, qt[0], full_b); break;
            }
        }
    } else
#endif
    {
        for (int q0 = 0; q0 < nq; q0 += 8) {
            const int tile = std::min(8, nq - q0);
            const float* const* qt = q_ptrs + q0;
            float*              dt = dots_out + q0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
            switch (tile) {
                case 8: kv_q8_dot_multi_avx2_n<8>(k_q8, qt, full_b, dt); break;
                case 7: kv_q8_dot_multi_avx2_n<7>(k_q8, qt, full_b, dt); break;
                case 6: kv_q8_dot_multi_avx2_n<6>(k_q8, qt, full_b, dt); break;
                case 5: kv_q8_dot_multi_avx2_n<5>(k_q8, qt, full_b, dt); break;
                case 4: kv_q8_dot_multi_avx2_n<4>(k_q8, qt, full_b, dt); break;
                case 3: kv_q8_dot_multi_avx2_n<3>(k_q8, qt, full_b, dt); break;
                case 2: kv_q8_dot_multi_avx2_n<2>(k_q8, qt, full_b, dt); break;
                default: kv_q8_dot_multi_avx2_n<1>(k_q8, qt, full_b, dt); break;
            }
#elif defined(OROCHI_ARCH_ARM64)
            switch (tile) {
                case 8: kv_q8_dot_multi_neon_n<8>(k_q8, qt, full_b, dt); break;
                case 7: kv_q8_dot_multi_neon_n<7>(k_q8, qt, full_b, dt); break;
                case 6: kv_q8_dot_multi_neon_n<6>(k_q8, qt, full_b, dt); break;
                case 5: kv_q8_dot_multi_neon_n<5>(k_q8, qt, full_b, dt); break;
                case 4: kv_q8_dot_multi_neon_n<4>(k_q8, qt, full_b, dt); break;
                case 3: kv_q8_dot_multi_neon_n<3>(k_q8, qt, full_b, dt); break;
                case 2: kv_q8_dot_multi_neon_n<2>(k_q8, qt, full_b, dt); break;
                default: kv_q8_dot_multi_neon_n<1>(k_q8, qt, full_b, dt); break;
            }
#else
            for (int i = 0; i < tile; ++i) dt[i] = 0.0f;
            float kf[32];
            for (int b = 0; b < full_b; ++b) {
                const uint8_t* bp = k_q8 + (size_t)b * 34ULL;
                const float    d  = fp16_to_f32_simd(rd_u16(bp));
                const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
                for (int j = 0; j < 32; ++j) kf[j] = (float)qs[j];
                const size_t off = (size_t)(b << 5);
                for (int i = 0; i < tile; ++i) {
                    const float* qb = qt[i] + off;
                    float s = 0.0f;
                    for (int j = 0; j < 32; ++j) s += kf[j] * qb[j];
                    dt[i] += s * d;
                }
            }
#endif
        }
    }
    const int rem = hd - (full_b << 5);
    if (rem > 0) {
        const uint8_t* bp = k_q8 + (size_t)full_b * 34ULL;
        const float    d  = fp16_to_f32_simd(rd_u16(bp));
        const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
        float kf[32];
        for (int j = 0; j < rem; ++j) kf[j] = (float)qs[j];
        const size_t off = (size_t)(full_b << 5);
        for (int i = 0; i < nq; ++i) {
            const float* qb = q_ptrs[i] + off;
            float s = 0.0f;
            for (int j = 0; j < rem; ++j) s += kf[j] * qb[j];
            dots_out[i] += s * d;
        }
    }
}

static inline void kv_q8_axpy_multi(float* const* __restrict__ o_ptrs,
                                    const uint8_t* __restrict__ v_q8,
                                    int nq, int hd,
                                    const float* __restrict__ alphas,
                                    const float* __restrict__ ps) {
    if (nq <= 0) return;
    if (nq == 1) {
        kv_accum_q8_0_v(o_ptrs[0], v_q8, hd, alphas[0], ps[0]);
        return;
    }
    const int full_b = hd >> 5;
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_kv()) {
        kv_q8_axpy_multi_avx512(o_ptrs, v_q8, nq, full_b, alphas, ps);
    } else
#endif
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    {
        for (int b = 0; b < full_b; ++b) {
            const uint8_t* bp = v_q8 + (size_t)b * 34ULL;
            const float    d  = fp16_to_f32_simd(rd_u16(bp));
            const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
            const __m256   f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  0))));
            const __m256   f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  8))));
            const __m256   f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16))));
            const __m256   f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24))));
            const size_t  off = (size_t)(b << 5);
            for (int i = 0; i < nq; ++i) {
                float*       ob  = o_ptrs[i] + off;
                const __m256 val = _mm256_set1_ps(alphas[i]);
                const __m256 vpd = _mm256_set1_ps(ps[i] * d);
                _mm256_storeu_ps(ob +  0, _mm256_fmadd_ps(f0, vpd, _mm256_mul_ps(_mm256_loadu_ps(ob +  0), val)));
                _mm256_storeu_ps(ob +  8, _mm256_fmadd_ps(f1, vpd, _mm256_mul_ps(_mm256_loadu_ps(ob +  8), val)));
                _mm256_storeu_ps(ob + 16, _mm256_fmadd_ps(f2, vpd, _mm256_mul_ps(_mm256_loadu_ps(ob + 16), val)));
                _mm256_storeu_ps(ob + 24, _mm256_fmadd_ps(f3, vpd, _mm256_mul_ps(_mm256_loadu_ps(ob + 24), val)));
            }
        }
    }
#elif defined(OROCHI_ARCH_ARM64)
    {
        for (int b = 0; b < full_b; ++b) {
            const uint8_t*    bp = v_q8 + (size_t)b * 34ULL;
            const float       d  = fp16_to_f32_simd(rd_u16(bp));
            const int8_t*     qs = reinterpret_cast<const int8_t*>(bp + 2);
            const int8x16_t   q0 = vld1q_s8(qs +  0);
            const int8x16_t   q1 = vld1q_s8(qs + 16);
            const int16x8_t   w0 = vmovl_s8(vget_low_s8(q0));
            const int16x8_t   w1 = vmovl_s8(vget_high_s8(q0));
            const int16x8_t   w2 = vmovl_s8(vget_low_s8(q1));
            const int16x8_t   w3 = vmovl_s8(vget_high_s8(q1));
            const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0)));
            const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0)));
            const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1)));
            const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1)));
            const float32x4_t f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2)));
            const float32x4_t f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2)));
            const float32x4_t f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3)));
            const float32x4_t f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3)));
            const size_t off = (size_t)(b << 5);
            for (int i = 0; i < nq; ++i) {
                float*            ob  = o_ptrs[i] + off;
                const float32x4_t val = vdupq_n_f32(alphas[i]);
                const float32x4_t vpd = vdupq_n_f32(ps[i] * d);
                vst1q_f32(ob +  0, vfmaq_f32(vmulq_f32(vld1q_f32(ob +  0), val), f0, vpd));
                vst1q_f32(ob +  4, vfmaq_f32(vmulq_f32(vld1q_f32(ob +  4), val), f1, vpd));
                vst1q_f32(ob +  8, vfmaq_f32(vmulq_f32(vld1q_f32(ob +  8), val), f2, vpd));
                vst1q_f32(ob + 12, vfmaq_f32(vmulq_f32(vld1q_f32(ob + 12), val), f3, vpd));
                vst1q_f32(ob + 16, vfmaq_f32(vmulq_f32(vld1q_f32(ob + 16), val), f4, vpd));
                vst1q_f32(ob + 20, vfmaq_f32(vmulq_f32(vld1q_f32(ob + 20), val), f5, vpd));
                vst1q_f32(ob + 24, vfmaq_f32(vmulq_f32(vld1q_f32(ob + 24), val), f6, vpd));
                vst1q_f32(ob + 28, vfmaq_f32(vmulq_f32(vld1q_f32(ob + 28), val), f7, vpd));
            }
        }
    }
#else
    {
        float vf[32];
        for (int b = 0; b < full_b; ++b) {
            const uint8_t* bp = v_q8 + (size_t)b * 34ULL;
            const float    d  = fp16_to_f32_simd(rd_u16(bp));
            const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
            for (int j = 0; j < 32; ++j) vf[j] = (float)qs[j];
            const size_t off = (size_t)(b << 5);
            for (int i = 0; i < nq; ++i) {
                float*      ob = o_ptrs[i] + off;
                const float al = alphas[i];
                const float pd = ps[i] * d;
                for (int j = 0; j < 32; ++j) ob[j] = ob[j] * al + pd * vf[j];
            }
        }
    }
#endif
    const int rem = hd - (full_b << 5);
    if (rem > 0) {
        const uint8_t* bp = v_q8 + (size_t)full_b * 34ULL;
        const float    d  = fp16_to_f32_simd(rd_u16(bp));
        const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
        float vf[32];
        for (int j = 0; j < rem; ++j) vf[j] = (float)qs[j];
        const size_t off = (size_t)(full_b << 5);
        for (int i = 0; i < nq; ++i) {
            float*      ob = o_ptrs[i] + off;
            const float al = alphas[i];
            const float pd = ps[i] * d;
            for (int j = 0; j < rem; ++j) ob[j] = ob[j] * al + pd * vf[j];
        }
    }
}

// Pure-FMA Q8_0 V-accumulate (`o += (p * d) * q8`) for 2-pass FlashAttention
// where `o` was already rescaled ONCE per 64-token page (zero per-token `alpha` multiply!).
static inline void kv_q8_fma_single(float* __restrict__ o,
                                    const uint8_t* __restrict__ v_q8,
                                    int hd, float p) {
    if (p == 0.0f) return;
    const int full_b = hd >> 5;
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_kv()) {
        kv_q8_fma_single_avx512(o, v_q8, full_b, p);
    } else
#endif
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    {
        for (int b = 0; b < full_b; ++b) {
            const uint8_t* bp  = v_q8 + (size_t)b * 34ULL;
            float*         ob  = o + (size_t)(b << 5);
            const __m256   vpd = _mm256_set1_ps(p * fp16_to_f32_simd(rd_u16(bp)));
            const int8_t*  qs  = reinterpret_cast<const int8_t*>(bp + 2);
            _mm256_storeu_ps(ob +  0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  0)))), vpd, _mm256_loadu_ps(ob +  0)));
            _mm256_storeu_ps(ob +  8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  8)))), vpd, _mm256_loadu_ps(ob +  8)));
            _mm256_storeu_ps(ob + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16)))), vpd, _mm256_loadu_ps(ob + 16)));
            _mm256_storeu_ps(ob + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24)))), vpd, _mm256_loadu_ps(ob + 24)));
        }
    }
#elif defined(OROCHI_ARCH_ARM64)
    {
        for (int b = 0; b < full_b; ++b) {
            const uint8_t*    bp  = v_q8 + (size_t)b * 34ULL;
            float*            ob  = o + (size_t)(b << 5);
            const float32x4_t vpd = vdupq_n_f32(p * fp16_to_f32_simd(rd_u16(bp)));
            const int8_t*     qs  = reinterpret_cast<const int8_t*>(bp + 2);
            const int8x16_t   q0  = vld1q_s8(qs +  0);
            const int8x16_t   q1  = vld1q_s8(qs + 16);
            auto upd8 = [&](int8x8_t v, int off) {
                int16x8_t s16 = vmovl_s8(v);
                vst1q_f32(ob + off,     vfmaq_f32(vld1q_f32(ob + off),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))),  vpd));
                vst1q_f32(ob + off + 4, vfmaq_f32(vld1q_f32(ob + off + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vpd));
            };
            upd8(vget_low_s8(q0),   0);
            upd8(vget_high_s8(q0),  8);
            upd8(vget_low_s8(q1),  16);
            upd8(vget_high_s8(q1), 24);
        }
    }
#else
    {
        for (int b = 0; b < full_b; ++b) {
            const uint8_t* bp = v_q8 + (size_t)b * 34ULL;
            float*         ob = o + (size_t)(b << 5);
            const float    pd = p * fp16_to_f32_simd(rd_u16(bp));
            const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
            for (int i = 0; i < 32; ++i) ob[i] += pd * (float)qs[i];
        }
    }
#endif
    const int rem = hd - (full_b << 5);
    if (rem > 0) {
        const uint8_t* bp = v_q8 + (size_t)full_b * 34ULL;
        float*         ob = o + (size_t)(full_b << 5);
        const float    pd = p * fp16_to_f32_simd(rd_u16(bp));
        const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
        for (int i = 0; i < rem; ++i) ob[i] += pd * (float)qs[i];
    }
}

static inline void kv_q8_fma_multi(float* const* __restrict__ o_ptrs,
                                   const uint8_t* __restrict__ v_q8,
                                   int nq, int hd,
                                   const float* __restrict__ ps) {
    if (nq <= 0) return;
    if (nq == 1) {
        kv_q8_fma_single(o_ptrs[0], v_q8, hd, ps[0]);
        return;
    }
    const int full_b = hd >> 5;
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
    if (cpu_has_avx512_kv()) {
        kv_q8_fma_multi_avx512(o_ptrs, v_q8, nq, full_b, ps);
    } else
#endif
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    {
        for (int b = 0; b < full_b; ++b) {
            const uint8_t* bp = v_q8 + (size_t)b * 34ULL;
            const float    d  = fp16_to_f32_simd(rd_u16(bp));
            const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
            const __m256   f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  0))));
            const __m256   f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  8))));
            const __m256   f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16))));
            const __m256   f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24))));
            const size_t  off = (size_t)(b << 5);
            for (int i = 0; i < nq; ++i) {
                if (ps[i] == 0.0f) continue;
                float*       ob  = o_ptrs[i] + off;
                const __m256 vpd = _mm256_set1_ps(ps[i] * d);
                _mm256_storeu_ps(ob +  0, _mm256_fmadd_ps(f0, vpd, _mm256_loadu_ps(ob +  0)));
                _mm256_storeu_ps(ob +  8, _mm256_fmadd_ps(f1, vpd, _mm256_loadu_ps(ob +  8)));
                _mm256_storeu_ps(ob + 16, _mm256_fmadd_ps(f2, vpd, _mm256_loadu_ps(ob + 16)));
                _mm256_storeu_ps(ob + 24, _mm256_fmadd_ps(f3, vpd, _mm256_loadu_ps(ob + 24)));
            }
        }
    }
#elif defined(OROCHI_ARCH_ARM64)
    {
        for (int b = 0; b < full_b; ++b) {
            const uint8_t*    bp = v_q8 + (size_t)b * 34ULL;
            const float       d  = fp16_to_f32_simd(rd_u16(bp));
            const int8_t*     qs = reinterpret_cast<const int8_t*>(bp + 2);
            const int8x16_t   q0 = vld1q_s8(qs +  0);
            const int8x16_t   q1 = vld1q_s8(qs + 16);
            const int16x8_t   w0 = vmovl_s8(vget_low_s8(q0));
            const int16x8_t   w1 = vmovl_s8(vget_high_s8(q0));
            const int16x8_t   w2 = vmovl_s8(vget_low_s8(q1));
            const int16x8_t   w3 = vmovl_s8(vget_high_s8(q1));
            const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0)));
            const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0)));
            const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1)));
            const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1)));
            const float32x4_t f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2)));
            const float32x4_t f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2)));
            const float32x4_t f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3)));
            const float32x4_t f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3)));
            const size_t off = (size_t)(b << 5);
            for (int i = 0; i < nq; ++i) {
                if (ps[i] == 0.0f) continue;
                float*            ob  = o_ptrs[i] + off;
                const float32x4_t vpd = vdupq_n_f32(ps[i] * d);
                vst1q_f32(ob +  0, vfmaq_f32(vld1q_f32(ob +  0), f0, vpd));
                vst1q_f32(ob +  4, vfmaq_f32(vld1q_f32(ob +  4), f1, vpd));
                vst1q_f32(ob +  8, vfmaq_f32(vld1q_f32(ob +  8), f2, vpd));
                vst1q_f32(ob + 12, vfmaq_f32(vld1q_f32(ob + 12), f3, vpd));
                vst1q_f32(ob + 16, vfmaq_f32(vld1q_f32(ob + 16), f4, vpd));
                vst1q_f32(ob + 20, vfmaq_f32(vld1q_f32(ob + 20), f5, vpd));
                vst1q_f32(ob + 24, vfmaq_f32(vld1q_f32(ob + 24), f6, vpd));
                vst1q_f32(ob + 28, vfmaq_f32(vld1q_f32(ob + 28), f7, vpd));
            }
        }
    }
#else
    {
        float vf[32];
        for (int b = 0; b < full_b; ++b) {
            const uint8_t* bp = v_q8 + (size_t)b * 34ULL;
            const float    d  = fp16_to_f32_simd(rd_u16(bp));
            const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
            for (int j = 0; j < 32; ++j) vf[j] = (float)qs[j];
            const size_t off = (size_t)(b << 5);
            for (int i = 0; i < nq; ++i) {
                if (ps[i] == 0.0f) continue;
                float*      ob = o_ptrs[i] + off;
                const float pd = ps[i] * d;
                for (int j = 0; j < 32; ++j) ob[j] += pd * vf[j];
            }
        }
    }
#endif
    const int rem = hd - (full_b << 5);
    if (rem > 0) {
        const uint8_t* bp = v_q8 + (size_t)full_b * 34ULL;
        const float    d  = fp16_to_f32_simd(rd_u16(bp));
        const int8_t*  qs = reinterpret_cast<const int8_t*>(bp + 2);
        float vf[32];
        for (int j = 0; j < rem; ++j) vf[j] = (float)qs[j];
        const size_t off = (size_t)(full_b << 5);
        for (int i = 0; i < nq; ++i) {
            if (ps[i] == 0.0f) continue;
            float*      ob = o_ptrs[i] + off;
            const float pd = ps[i] * d;
            for (int j = 0; j < rem; ++j) ob[j] += pd * vf[j];
        }
    }
}

// ============================================================================
// Batched Multi-Query FP16 & Q4_0 SIMD Helpers (single-pass KV register reuse)
// ============================================================================
#if defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
template <int NQ>
static inline void kv_fp16_dot_multi_avx512_n(const uint16_t* __restrict__ k_fp16,
                                              const float* const* __restrict__ q_ptrs,
                                              int n16,
                                              float* __restrict__ dots_out) {
    __m512 vacc[NQ];
    const float* qp[NQ];
    for (int i = 0; i < NQ; ++i) {
        vacc[i] = _mm512_setzero_ps();
        qp[i]   = q_ptrs[i];
    }
    for (int d = 0; d < n16; d += 16) {
        const __m512 kf = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_fp16 + d)));
        for (int i = 0; i < NQ; ++i) {
            vacc[i] = _mm512_fmadd_ps(kf, _mm512_loadu_ps(qp[i] + d), vacc[i]);
        }
    }
    for (int i = 0; i < NQ; ++i) {
        dots_out[i] = _mm512_reduce_add_ps(vacc[i]);
    }
}
#endif
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
template <int NQ>
static inline void kv_fp16_dot_multi_avx2_n(const uint16_t* __restrict__ k_fp16,
                                            const float* const* __restrict__ q_ptrs,
                                            int n8,
                                            float* __restrict__ dots_out) {
    __m256 vacc[NQ];
    const float* qp[NQ];
    for (int i = 0; i < NQ; ++i) {
        vacc[i] = _mm256_setzero_ps();
        qp[i]   = q_ptrs[i];
    }
    for (int d = 0; d < n8; d += 8) {
        const __m256 kf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_fp16 + d)));
        for (int i = 0; i < NQ; ++i) {
            vacc[i] = _mm256_fmadd_ps(kf, _mm256_loadu_ps(qp[i] + d), vacc[i]);
        }
    }
    for (int i = 0; i < NQ; ++i) {
        dots_out[i] = hsum256_f32(vacc[i]);
    }
}
#elif defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
template <int NQ>
static inline void kv_fp16_dot_multi_neon_n(const uint16_t* __restrict__ k_fp16,
                                            const float* const* __restrict__ q_ptrs,
                                            int n8,
                                            float* __restrict__ dots_out) {
    float32x4_t acc0[NQ], acc1[NQ];
    const float* qp[NQ];
    for (int i = 0; i < NQ; ++i) {
        acc0[i] = vdupq_n_f32(0.0f);
        acc1[i] = vdupq_n_f32(0.0f);
        qp[i]   = q_ptrs[i];
    }
    for (int d = 0; d < n8; d += 8) {
        const float16x8_t kh = vld1q_f16(reinterpret_cast<const __fp16*>(k_fp16 + d));
        const float32x4_t f0 = vcvt_f32_f16(vget_low_f16(kh));
        const float32x4_t f1 = vcvt_f32_f16(vget_high_f16(kh));
        for (int i = 0; i < NQ; ++i) {
            acc0[i] = vfmaq_f32(acc0[i], f0, vld1q_f32(qp[i] + d));
            acc1[i] = vfmaq_f32(acc1[i], f1, vld1q_f32(qp[i] + d + 4));
        }
    }
    for (int i = 0; i < NQ; ++i) {
        dots_out[i] = vaddvq_f32(vaddq_f32(acc0[i], acc1[i]));
    }
}
#endif

static inline void kv_fp16_dot_multi(const uint16_t* __restrict__ k_fp16,
                                     const float* const* __restrict__ q_ptrs,
                                     int nq, int hd,
                                     float* __restrict__ dots_out) {
    if (nq <= 0) return;
    if (nq == 1) {
        dots_out[0] = kv_dot_fp16_f32(k_fp16, q_ptrs[0], hd);
        return;
    }
    int d_done = 0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
    const int n16 = hd & ~15;
    if (n16 > 0) {
        d_done = n16;
        for (int q0 = 0; q0 < nq; q0 += 16) {
            const int tile = std::min(16, nq - q0);
            const float* const* qt = q_ptrs + q0;
            float*              dt = dots_out + q0;
            switch (tile) {
                case 16: kv_fp16_dot_multi_avx512_n<16>(k_fp16, qt, n16, dt); break;
                case 15: kv_fp16_dot_multi_avx512_n<15>(k_fp16, qt, n16, dt); break;
                case 14: kv_fp16_dot_multi_avx512_n<14>(k_fp16, qt, n16, dt); break;
                case 13: kv_fp16_dot_multi_avx512_n<13>(k_fp16, qt, n16, dt); break;
                case 12: kv_fp16_dot_multi_avx512_n<12>(k_fp16, qt, n16, dt); break;
                case 11: kv_fp16_dot_multi_avx512_n<11>(k_fp16, qt, n16, dt); break;
                case 10: kv_fp16_dot_multi_avx512_n<10>(k_fp16, qt, n16, dt); break;
                case  9: kv_fp16_dot_multi_avx512_n< 9>(k_fp16, qt, n16, dt); break;
                case  8: kv_fp16_dot_multi_avx512_n< 8>(k_fp16, qt, n16, dt); break;
                case  7: kv_fp16_dot_multi_avx512_n< 7>(k_fp16, qt, n16, dt); break;
                case  6: kv_fp16_dot_multi_avx512_n< 6>(k_fp16, qt, n16, dt); break;
                case  5: kv_fp16_dot_multi_avx512_n< 5>(k_fp16, qt, n16, dt); break;
                case  4: kv_fp16_dot_multi_avx512_n< 4>(k_fp16, qt, n16, dt); break;
                case  3: kv_fp16_dot_multi_avx512_n< 3>(k_fp16, qt, n16, dt); break;
                case  2: kv_fp16_dot_multi_avx512_n< 2>(k_fp16, qt, n16, dt); break;
                default: kv_fp16_dot_multi_avx512_n< 1>(k_fp16, qt, n16, dt); break;
            }
        }
    } else {
        for (int i = 0; i < nq; ++i) dots_out[i] = 0.0f;
    }
#elif (defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)) || \
    (defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC))
    const int n8 = hd & ~7;
    d_done = n8;
    for (int q0 = 0; q0 < nq; q0 += 8) {
        const int tile = std::min(8, nq - q0);
        const float* const* qt = q_ptrs + q0;
        float*              dt = dots_out + q0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
        switch (tile) {
            case 8: kv_fp16_dot_multi_avx2_n<8>(k_fp16, qt, n8, dt); break;
            case 7: kv_fp16_dot_multi_avx2_n<7>(k_fp16, qt, n8, dt); break;
            case 6: kv_fp16_dot_multi_avx2_n<6>(k_fp16, qt, n8, dt); break;
            case 5: kv_fp16_dot_multi_avx2_n<5>(k_fp16, qt, n8, dt); break;
            case 4: kv_fp16_dot_multi_avx2_n<4>(k_fp16, qt, n8, dt); break;
            case 3: kv_fp16_dot_multi_avx2_n<3>(k_fp16, qt, n8, dt); break;
            case 2: kv_fp16_dot_multi_avx2_n<2>(k_fp16, qt, n8, dt); break;
            default: kv_fp16_dot_multi_avx2_n<1>(k_fp16, qt, n8, dt); break;
        }
#else
        switch (tile) {
            case 8: kv_fp16_dot_multi_neon_n<8>(k_fp16, qt, n8, dt); break;
            case 7: kv_fp16_dot_multi_neon_n<7>(k_fp16, qt, n8, dt); break;
            case 6: kv_fp16_dot_multi_neon_n<6>(k_fp16, qt, n8, dt); break;
            case 5: kv_fp16_dot_multi_neon_n<5>(k_fp16, qt, n8, dt); break;
            case 4: kv_fp16_dot_multi_neon_n<4>(k_fp16, qt, n8, dt); break;
            case 3: kv_fp16_dot_multi_neon_n<3>(k_fp16, qt, n8, dt); break;
            case 2: kv_fp16_dot_multi_neon_n<2>(k_fp16, qt, n8, dt); break;
            default: kv_fp16_dot_multi_neon_n<1>(k_fp16, qt, n8, dt); break;
        }
#endif
    }
#else
    for (int i = 0; i < nq; ++i) dots_out[i] = 0.0f;
#endif
    for (int d = d_done; d < hd; ++d) {
        const float kf = fp16_to_f32_fast(k_fp16[d]);
        for (int i = 0; i < nq; ++i) dots_out[i] += kf * q_ptrs[i][d];
    }
}

static inline void kv_fp16_axpy_multi(float* const* __restrict__ o_ptrs,
                                      const uint16_t* __restrict__ v_fp16,
                                      int nq, int hd,
                                      const float* __restrict__ alphas,
                                      const float* __restrict__ ps) {
    if (nq <= 0) return;
    if (nq == 1) {
        kv_accum_fp16_v(o_ptrs[0], v_fp16, hd, alphas[0], ps[0]);
        return;
    }
    int d = 0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
    for (; d + 16 <= hd; d += 16) {
        const __m512 vf = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v_fp16 + d)));
        for (int i = 0; i < nq; ++i) {
            float*       ob  = o_ptrs[i] + d;
            const __m512 val = _mm512_set1_ps(alphas[i]);
            const __m512 vp  = _mm512_set1_ps(ps[i]);
            _mm512_storeu_ps(ob, _mm512_fmadd_ps(vf, vp, _mm512_mul_ps(_mm512_loadu_ps(ob), val)));
        }
    }
#elif defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; d + 8 <= hd; d += 8) {
        const float16x8_t vh = vld1q_f16(reinterpret_cast<const __fp16*>(v_fp16 + d));
        const float32x4_t f0 = vcvt_f32_f16(vget_low_f16(vh));
        const float32x4_t f1 = vcvt_f32_f16(vget_high_f16(vh));
        for (int i = 0; i < nq; ++i) {
            float*            ob  = o_ptrs[i] + d;
            const float32x4_t val = vdupq_n_f32(alphas[i]);
            const float32x4_t vp  = vdupq_n_f32(ps[i]);
            vst1q_f32(ob,     vfmaq_f32(vmulq_f32(vld1q_f32(ob),     val), f0, vp));
            vst1q_f32(ob + 4, vfmaq_f32(vmulq_f32(vld1q_f32(ob + 4), val), f1, vp));
        }
    }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
    for (; d + 8 <= hd; d += 8) {
        const __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v_fp16 + d)));
        for (int i = 0; i < nq; ++i) {
            float*       ob  = o_ptrs[i] + d;
            const __m256 val = _mm256_set1_ps(alphas[i]);
            const __m256 vp  = _mm256_set1_ps(ps[i]);
            _mm256_storeu_ps(ob, _mm256_fmadd_ps(vf, vp, _mm256_mul_ps(_mm256_loadu_ps(ob), val)));
        }
    }
#endif
    for (; d < hd; ++d) {
        const float vf = fp16_to_f32_fast(v_fp16[d]);
        for (int i = 0; i < nq; ++i) o_ptrs[i][d] = o_ptrs[i][d] * alphas[i] + ps[i] * vf;
    }
}

// Pure-FMA multi-query FP16 V-accumulate (`o[i] += ps[i] * v_fp16`) for 2-pass FlashAttention
// where `o[i]` was already rescaled once per 64-token page (zero per-token `alpha` multiply!).
static inline void kv_fp16_fma_multi(float* const* __restrict__ o_ptrs,
                                     const uint16_t* __restrict__ v_fp16,
                                     int nq, int hd,
                                     const float* __restrict__ ps) {
    if (nq <= 0) return;
    int d = 0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
    for (; d + 16 <= hd; d += 16) {
        const __m512 vf = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v_fp16 + d)));
        for (int i = 0; i < nq; ++i) {
            float*       ob = o_ptrs[i] + d;
            const __m512 vp = _mm512_set1_ps(ps[i]);
            _mm512_storeu_ps(ob, _mm512_fmadd_ps(vf, vp, _mm512_loadu_ps(ob)));
        }
    }
#elif defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; d + 8 <= hd; d += 8) {
        const float16x8_t vh = vld1q_f16(reinterpret_cast<const __fp16*>(v_fp16 + d));
        const float32x4_t f0 = vcvt_f32_f16(vget_low_f16(vh));
        const float32x4_t f1 = vcvt_f32_f16(vget_high_f16(vh));
        for (int i = 0; i < nq; ++i) {
            float*            ob = o_ptrs[i] + d;
            const float32x4_t vp = vdupq_n_f32(ps[i]);
            vst1q_f32(ob,     vfmaq_f32(vld1q_f32(ob),     f0, vp));
            vst1q_f32(ob + 4, vfmaq_f32(vld1q_f32(ob + 4), f1, vp));
        }
    }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
    for (; d + 8 <= hd; d += 8) {
        const __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v_fp16 + d)));
        for (int i = 0; i < nq; ++i) {
            float*       ob = o_ptrs[i] + d;
            const __m256 vp = _mm256_set1_ps(ps[i]);
            _mm256_storeu_ps(ob, _mm256_fmadd_ps(vf, vp, _mm256_loadu_ps(ob)));
        }
    }
#endif
    for (; d < hd; ++d) {
        const float vf = fp16_to_f32_fast(v_fp16[d]);
        for (int i = 0; i < nq; ++i) o_ptrs[i][d] += ps[i] * vf;
    }
}

static inline void kv_fp16_fma_single(float* __restrict__ o,
                                      const uint16_t* __restrict__ v_fp16,
                                      int hd, float p) {
    if (p == 0.0f) return;
    int d = 0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX512F__)
    const __m512 vp = _mm512_set1_ps(p);
    for (; d + 16 <= hd; d += 16) {
        const __m512 vf = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v_fp16 + d)));
        _mm512_storeu_ps(o + d, _mm512_fmadd_ps(vf, vp, _mm512_loadu_ps(o + d)));
    }
#elif defined(OROCHI_ARCH_ARM64) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const float32x4_t vp = vdupq_n_f32(p);
    for (; d + 8 <= hd; d += 8) {
        const float16x8_t vh = vld1q_f16(reinterpret_cast<const __fp16*>(v_fp16 + d));
        const float32x4_t f0 = vcvt_f32_f16(vget_low_f16(vh));
        const float32x4_t f1 = vcvt_f32_f16(vget_high_f16(vh));
        vst1q_f32(o + d,     vfmaq_f32(vld1q_f32(o + d),     f0, vp));
        vst1q_f32(o + d + 4, vfmaq_f32(vld1q_f32(o + d + 4), f1, vp));
    }
#elif defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__F16C__)
    const __m256 vp = _mm256_set1_ps(p);
    for (; d + 8 <= hd; d += 8) {
        const __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v_fp16 + d)));
        _mm256_storeu_ps(o + d, _mm256_fmadd_ps(vf, vp, _mm256_loadu_ps(o + d)));
    }
#endif
    for (; d < hd; ++d) {
        o[d] += p * fp16_to_f32_fast(v_fp16[d]);
    }
}

static inline void kv_q4_dot_multi(const uint8_t* __restrict__ k_q4,
                                   const float* const* __restrict__ q_ptrs,
                                   int nq, int hd,
                                   float* __restrict__ dots_out) {
    if (nq <= 0) return;
    if (nq == 1) {
        dots_out[0] = kv_dot_q4_0_f32(k_q4, q_ptrs[0], hd);
        return;
    }
    for (int i = 0; i < nq; ++i) dots_out[i] = 0.0f;
    const int full_b = hd >> 5;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i v8  = _mm_set1_epi8(8);
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = k_q4 + (size_t)b * 18ULL;
        const __m256   vd = _mm256_set1_ps(fp16_to_f32_simd(rd_u16(bp)));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
        const __m128i lo  = _mm_sub_epi8(_mm_and_si128(raw, m0f), v8);
        const __m128i hi  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), v8);
        const __m256  f0  = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd);
        const __m256  f1  = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd);
        const __m256  f2  = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd);
        const __m256  f3  = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd);
        const size_t off  = (size_t)(b << 5);
        for (int i = 0; i < nq; ++i) {
            const float* qb = q_ptrs[i] + off;
            __m256 s = _mm256_mul_ps(f0, _mm256_loadu_ps(qb +  0));
            s = _mm256_fmadd_ps(f1, _mm256_loadu_ps(qb +  8), s);
            s = _mm256_fmadd_ps(f2, _mm256_loadu_ps(qb + 16), s);
            s = _mm256_fmadd_ps(f3, _mm256_loadu_ps(qb + 24), s);
            dots_out[i] += hsum256_f32(s);
        }
    }
#elif defined(OROCHI_ARCH_ARM64)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t  v8  = vdupq_n_s8(8);
    for (int b = 0; b < full_b; ++b) {
        const uint8_t*    bp  = k_q4 + (size_t)b * 18ULL;
        const float32x4_t vd  = vdupq_n_f32(fp16_to_f32_simd(rd_u16(bp)));
        const uint8x16_t  raw = vld1q_u8(bp + 2);
        const int8x16_t   lo  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m0f)), v8);
        const int8x16_t   hi  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
        const int16x8_t   l0  = vmovl_s8(vget_low_s8(lo)),  l1 = vmovl_s8(vget_high_s8(lo));
        const int16x8_t   h0  = vmovl_s8(vget_low_s8(hi)),  h1 = vmovl_s8(vget_high_s8(hi));
        const float32x4_t f0  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  vd);
        const float32x4_t f1  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vd);
        const float32x4_t f2  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  vd);
        const float32x4_t f3  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vd);
        const float32x4_t f4  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  vd);
        const float32x4_t f5  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vd);
        const float32x4_t f6  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  vd);
        const float32x4_t f7  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vd);
        const size_t off = (size_t)(b << 5);
        for (int i = 0; i < nq; ++i) {
            const float* qb = q_ptrs[i] + off;
            float32x4_t s0 = vmulq_f32(f0, vld1q_f32(qb +  0));
            float32x4_t s1 = vmulq_f32(f1, vld1q_f32(qb +  4));
            s0 = vfmaq_f32(s0, f2, vld1q_f32(qb +  8));
            s1 = vfmaq_f32(s1, f3, vld1q_f32(qb + 12));
            s0 = vfmaq_f32(s0, f4, vld1q_f32(qb + 16));
            s1 = vfmaq_f32(s1, f5, vld1q_f32(qb + 20));
            s0 = vfmaq_f32(s0, f6, vld1q_f32(qb + 24));
            s1 = vfmaq_f32(s1, f7, vld1q_f32(qb + 28));
            dots_out[i] += vaddvq_f32(vaddq_f32(s0, s1));
        }
    }
#else
    float kf[32];
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = k_q4 + (size_t)b * 18ULL;
        const float    d  = fp16_to_f32_simd(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
            kf[j]      = (float)((int)(qs[j] & 0x0F) - 8) * d;
            kf[j + 16] = (float)((int)(qs[j] >> 4)   - 8) * d;
        }
        const size_t off = (size_t)(b << 5);
        for (int i = 0; i < nq; ++i) {
            const float* qb = q_ptrs[i] + off;
            float s = 0.0f;
            for (int j = 0; j < 32; ++j) s += kf[j] * qb[j];
            dots_out[i] += s;
        }
    }
#endif
    const int rem = hd - (full_b << 5);
    if (rem > 0) {
        const uint8_t* bp = k_q4 + (size_t)full_b * 18ULL;
        const float    d  = fp16_to_f32_simd(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        float kf[32];
        for (int j = 0; j < 16; ++j) {
            if (j < rem)      kf[j]      = (float)((int)(qs[j] & 0x0F) - 8) * d;
            if (j + 16 < rem) kf[j + 16] = (float)((int)(qs[j] >> 4)   - 8) * d;
        }
        const size_t off = (size_t)(full_b << 5);
        for (int i = 0; i < nq; ++i) {
            const float* qb = q_ptrs[i] + off;
            float s = 0.0f;
            for (int j = 0; j < rem; ++j) s += kf[j] * qb[j];
            dots_out[i] += s;
        }
    }
}

static inline void kv_q4_axpy_multi(float* const* __restrict__ o_ptrs,
                                    const uint8_t* __restrict__ v_q4,
                                    int nq, int hd,
                                    const float* __restrict__ alphas,
                                    const float* __restrict__ ps) {
    if (nq <= 0) return;
    if (nq == 1) {
        kv_accum_q4_0_v(o_ptrs[0], v_q4, hd, alphas[0], ps[0]);
        return;
    }
    const int full_b = hd >> 5;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__)
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i v8  = _mm_set1_epi8(8);
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = v_q4 + (size_t)b * 18ULL;
        const __m256   vd = _mm256_set1_ps(fp16_to_f32_simd(rd_u16(bp)));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
        const __m128i lo  = _mm_sub_epi8(_mm_and_si128(raw, m0f), v8);
        const __m128i hi  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), v8);
        const __m256  f0  = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd);
        const __m256  f1  = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd);
        const __m256  f2  = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd);
        const __m256  f3  = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd);
        const size_t off  = (size_t)(b << 5);
        for (int i = 0; i < nq; ++i) {
            float*       ob  = o_ptrs[i] + off;
            const __m256 val = _mm256_set1_ps(alphas[i]);
            const __m256 vp  = _mm256_set1_ps(ps[i]);
            _mm256_storeu_ps(ob +  0, _mm256_fmadd_ps(f0, vp, _mm256_mul_ps(_mm256_loadu_ps(ob +  0), val)));
            _mm256_storeu_ps(ob +  8, _mm256_fmadd_ps(f1, vp, _mm256_mul_ps(_mm256_loadu_ps(ob +  8), val)));
            _mm256_storeu_ps(ob + 16, _mm256_fmadd_ps(f2, vp, _mm256_mul_ps(_mm256_loadu_ps(ob + 16), val)));
            _mm256_storeu_ps(ob + 24, _mm256_fmadd_ps(f3, vp, _mm256_mul_ps(_mm256_loadu_ps(ob + 24), val)));
        }
    }
#elif defined(OROCHI_ARCH_ARM64)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t  v8  = vdupq_n_s8(8);
    for (int b = 0; b < full_b; ++b) {
        const uint8_t*    bp  = v_q4 + (size_t)b * 18ULL;
        const float32x4_t vd  = vdupq_n_f32(fp16_to_f32_simd(rd_u16(bp)));
        const uint8x16_t  raw = vld1q_u8(bp + 2);
        const int8x16_t   lo  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m0f)), v8);
        const int8x16_t   hi  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
        const int16x8_t   l0  = vmovl_s8(vget_low_s8(lo)),  l1 = vmovl_s8(vget_high_s8(lo));
        const int16x8_t   h0  = vmovl_s8(vget_low_s8(hi)),  h1 = vmovl_s8(vget_high_s8(hi));
        const float32x4_t f0  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  vd);
        const float32x4_t f1  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vd);
        const float32x4_t f2  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  vd);
        const float32x4_t f3  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vd);
        const float32x4_t f4  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  vd);
        const float32x4_t f5  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vd);
        const float32x4_t f6  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  vd);
        const float32x4_t f7  = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vd);
        const size_t off = (size_t)(b << 5);
        for (int i = 0; i < nq; ++i) {
            float*            ob  = o_ptrs[i] + off;
            const float32x4_t val = vdupq_n_f32(alphas[i]);
            const float32x4_t vp  = vdupq_n_f32(ps[i]);
            vst1q_f32(ob +  0, vfmaq_f32(vmulq_f32(vld1q_f32(ob +  0), val), f0, vp));
            vst1q_f32(ob +  4, vfmaq_f32(vmulq_f32(vld1q_f32(ob +  4), val), f1, vp));
            vst1q_f32(ob +  8, vfmaq_f32(vmulq_f32(vld1q_f32(ob +  8), val), f2, vp));
            vst1q_f32(ob + 12, vfmaq_f32(vmulq_f32(vld1q_f32(ob + 12), val), f3, vp));
            vst1q_f32(ob + 16, vfmaq_f32(vmulq_f32(vld1q_f32(ob + 16), val), f4, vp));
            vst1q_f32(ob + 20, vfmaq_f32(vmulq_f32(vld1q_f32(ob + 20), val), f5, vp));
            vst1q_f32(ob + 24, vfmaq_f32(vmulq_f32(vld1q_f32(ob + 24), val), f6, vp));
            vst1q_f32(ob + 28, vfmaq_f32(vmulq_f32(vld1q_f32(ob + 28), val), f7, vp));
        }
    }
#else
    float vf[32];
    for (int b = 0; b < full_b; ++b) {
        const uint8_t* bp = v_q4 + (size_t)b * 18ULL;
        const float    d  = fp16_to_f32_simd(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
            vf[j]      = (float)((int)(qs[j] & 0x0F) - 8) * d;
            vf[j + 16] = (float)((int)(qs[j] >> 4)   - 8) * d;
        }
        const size_t off = (size_t)(b << 5);
        for (int i = 0; i < nq; ++i) {
            float*      ob = o_ptrs[i] + off;
            const float al = alphas[i];
            const float p  = ps[i];
            for (int j = 0; j < 32; ++j) ob[j] = ob[j] * al + p * vf[j];
        }
    }
#endif
    const int rem = hd - (full_b << 5);
    if (rem > 0) {
        const uint8_t* bp = v_q4 + (size_t)full_b * 18ULL;
        const float    d  = fp16_to_f32_simd(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        float vf[32];
        for (int j = 0; j < 16; ++j) {
            if (j < rem)      vf[j]      = (float)((int)(qs[j] & 0x0F) - 8) * d;
            if (j + 16 < rem) vf[j + 16] = (float)((int)(qs[j] >> 4)   - 8) * d;
        }
        const size_t off = (size_t)(full_b << 5);
        for (int i = 0; i < nq; ++i) {
            float*      ob = o_ptrs[i] + off;
            const float al = alphas[i];
            const float p  = ps[i];
            for (int j = 0; j < rem; ++j) ob[j] = ob[j] * al + p * vf[j];
        }
    }
}

} // namespace orochi::cpu_moe
