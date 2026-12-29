#pragma once
// ============================================================================
// qwen4_s4_pack.hpp — Native Block-32 S4 On-The-Fly Packer, Persistent mmap
//                     Expert Store & Blazing AVX2/FMA Q4xQ8 CPU Expert Pool
//
// Target: Qwen/Qwen3.8-Flash-Next (180B raw official BF16 safetensors -> zero GGUF)
//
// EXACT BLOCK-32 S4 FORMAT (bit-for-bit match with shaders/qwen4_gemv_s4.comp):
//   Every 32 consecutive weights along K (K must be a multiple of 32) are stored
//   as 5 uint32_t words (20 bytes per 32 weights, 4-byte aligned):
//     word[0]    : float32 scale s (uint32_t bits of s = max_abs / 7.0f; 0.0f if all-zero)
//     word[1..4] : 32 signed 4-bit nibbles q[0..31] encoded as unsigned
//                  u = clamp(round(w / s), -8, 7) + 8 (range 0..15),
//                  packed 8 nibbles per uint32_t little-endian:
//                    word[1] = u0 | (u1<<4) | ... | (u7<<28)
//                    word[2] = u8..u15
//                    word[3] = u16..u23
//                    word[4] = u24..u31
//   Dequantized value:
//     w[j] = (float)((int)((word >> (4 * (j & 7))) & 0xFu) - 8) * scale
//   Row size in uint32_t words: (K / 32) * 5
// ============================================================================

#include "qwen4_shards.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace orochi {
namespace qwen4 {

// ============================================================================
// Block-32 S4 Geometry Helpers
// ============================================================================
inline size_t s4_row_words(size_t K) noexcept {
    return (K / 32u) * 5u;
}

inline size_t s4_matrix_words(size_t M, size_t K) noexcept {
    return M * s4_row_words(K);
}

inline size_t s4_matrix_bytes(size_t M, size_t K) noexcept {
    return s4_matrix_words(M, K) * sizeof(uint32_t);
}

namespace s4_detail {

inline uint64_t align_up_64(uint64_t v) noexcept {
    return (v + 63ULL) & ~63ULL;
}

inline float silu_safe(float g) noexcept {
    if (g < -80.0f) g = -80.0f;
    if (g >  80.0f) g =  80.0f;
    return g / (1.0f + std::exp(-g));
}

inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline uint32_t pack8_f32_scalar(const float* v, float inv_scale) noexcept {
    uint32_t word = 0u;
    for (int j = 0; j < 8; ++j) {
        float x = v[j];
        int32_t q = std::isfinite(x) ? clamp_i32((int32_t)std::lrintf(x * inv_scale), -8, 7) : 0;
        uint32_t u = (uint32_t)(q + 8);
        word |= (u << (4 * j));
    }
    return word;
}

#if defined(__AVX2__)
inline uint32_t pack8_avx2(__m256 v, __m256 vinv) noexcept {
    __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(v, vinv));
    q = _mm256_max_epi32(_mm256_set1_epi32(-8), _mm256_min_epi32(_mm256_set1_epi32(7), q));
    q = _mm256_add_epi32(q, _mm256_set1_epi32(8)); // unsigned nibbles in [0..15]
    __m128i lo    = _mm256_castsi256_si128(q);
    __m128i hi    = _mm256_extracti128_si256(q, 1);
    __m128i p16   = _mm_packus_epi32(lo, hi); // 8 x uint16 in exact order [u0..u7]
    __m128i pairs = _mm_madd_epi16(p16, _mm_set1_epi32(0x00100001)); // [u0|u1<<4, u2|u3<<4, ...]
    __m128i b16   = _mm_packus_epi32(pairs, pairs);
    __m128i b8    = _mm_packus_epi16(b16, b16);
    return (uint32_t)_mm_cvtsi128_si32(b8);
}

inline float hmax_avx2(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 m4 = _mm_max_ps(lo, hi);
    __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    return _mm_cvtss_f32(m1);
}

inline int32_t hsum_epi32_avx2(__m256i v) noexcept {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i s4 = _mm_add_epi32(lo, hi);
    __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s1);
}
#endif

} // namespace s4_detail

// ============================================================================
// Fast SIMD/Unrolled BF16 -> Block-32 S4 Packer
// ============================================================================
inline void pack_bf16_to_s4(const uint16_t* __restrict__ src_bf16,
                            uint32_t* __restrict__ dst_s4,
                            size_t M,
                            size_t K) noexcept {
    if (M == 0 || K == 0) return;
    const size_t nb_per_row = K / 32u;
    const size_t total_blocks = M * nb_per_row;

#if defined(__AVX2__)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (size_t blk = 0; blk < total_blocks; ++blk) {
        const uint16_t* s = src_bf16 + blk * 32u;
        uint32_t* d = dst_s4 + blk * 5u;

        __m256 v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s))),      16));
        __m256 v1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s + 8))),  16));
        __m256 v2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s + 16))), 16));
        __m256 v3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s + 24))), 16));

        __m256 am0 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        __m256 am1 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        float max_abs = s4_detail::hmax_avx2(_mm256_max_ps(am0, am1));

        if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
            d[0] = 0u;
            d[1] = 0x88888888u;
            d[2] = 0x88888888u;
            d[3] = 0x88888888u;
            d[4] = 0x88888888u;
            continue;
        }

        float scale = max_abs / 7.0f;
        float inv_scale = 7.0f / max_abs;
        std::memcpy(&d[0], &scale, sizeof(float));

        __m256 vinv = _mm256_set1_ps(inv_scale);
        d[1] = s4_detail::pack8_avx2(v0, vinv);
        d[2] = s4_detail::pack8_avx2(v1, vinv);
        d[3] = s4_detail::pack8_avx2(v2, vinv);
        d[4] = s4_detail::pack8_avx2(v3, vinv);
    }
#else
    for (size_t blk = 0; blk < total_blocks; ++blk) {
        const uint16_t* s = src_bf16 + blk * 32u;
        uint32_t* d = dst_s4 + blk * 5u;

        float vals[32];
        float max_abs = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float fv = bf16_to_f32(s[j]);
            if (!std::isfinite(fv)) fv = 0.0f;
            vals[j] = fv;
            float av = std::fabs(fv);
            if (av > max_abs) max_abs = av;
        }

        if (!(max_abs > 0.0f)) {
            d[0] = 0u;
            d[1] = 0x88888888u;
            d[2] = 0x88888888u;
            d[3] = 0x88888888u;
            d[4] = 0x88888888u;
            continue;
        }

        float scale = max_abs / 7.0f;
        float inv_scale = 7.0f / max_abs;
        std::memcpy(&d[0], &scale, sizeof(float));

        d[1] = s4_detail::pack8_f32_scalar(vals + 0,  inv_scale);
        d[2] = s4_detail::pack8_f32_scalar(vals + 8,  inv_scale);
        d[3] = s4_detail::pack8_f32_scalar(vals + 16, inv_scale);
        d[4] = s4_detail::pack8_f32_scalar(vals + 24, inv_scale);
    }
#endif
}

inline void pack_f32_to_s4(const float* __restrict__ src_f32,
                           uint32_t* __restrict__ dst_s4,
                           size_t M,
                           size_t K) noexcept {
    if (M == 0 || K == 0) return;
    const size_t total_blocks = M * (K / 32u);
    for (size_t blk = 0; blk < total_blocks; ++blk) {
        const float* s = src_f32 + blk * 32u;
        uint32_t* d = dst_s4 + blk * 5u;
        float max_abs = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float av = std::isfinite(s[j]) ? std::fabs(s[j]) : 0.0f;
            if (av > max_abs) max_abs = av;
        }
        if (!(max_abs > 0.0f)) {
            d[0] = 0u;
            d[1] = d[2] = d[3] = d[4] = 0x88888888u;
            continue;
        }
        float scale = max_abs / 7.0f;
        float inv_scale = 7.0f / max_abs;
        std::memcpy(&d[0], &scale, sizeof(float));
        d[1] = s4_detail::pack8_f32_scalar(s + 0,  inv_scale);
        d[2] = s4_detail::pack8_f32_scalar(s + 8,  inv_scale);
        d[3] = s4_detail::pack8_f32_scalar(s + 16, inv_scale);
        d[4] = s4_detail::pack8_f32_scalar(s + 24, inv_scale);
    }
}

// ============================================================================
// Exact FP32 Reference S4 Dot Products (matches qwen4_gemv_s4.comp bit-for-bit)
// ============================================================================
inline float dot_s4_f32(const uint32_t* __restrict__ w_s4,
                        const float* __restrict__ x,
                        int K) noexcept {
    const int nb = K / 32;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint32_t* blk = w_s4 + (size_t)b * 5u;
        float scale = 0.0f;
        std::memcpy(&scale, &blk[0], sizeof(float));
        if (scale == 0.0f) continue;

        const float* xb = x + (size_t)b * 32u;
        float bsum = 0.0f;
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t word = blk[1 + wi];
            const float* xw = xb + wi * 8;
            bsum += (float)((int)((word >>  0) & 0xFu) - 8) * xw[0];
            bsum += (float)((int)((word >>  4) & 0xFu) - 8) * xw[1];
            bsum += (float)((int)((word >>  8) & 0xFu) - 8) * xw[2];
            bsum += (float)((int)((word >> 12) & 0xFu) - 8) * xw[3];
            bsum += (float)((int)((word >> 16) & 0xFu) - 8) * xw[4];
            bsum += (float)((int)((word >> 20) & 0xFu) - 8) * xw[5];
            bsum += (float)((int)((word >> 24) & 0xFu) - 8) * xw[6];
            bsum += (float)((int)((word >> 28) & 0xFu) - 8) * xw[7];
        }
        total += scale * bsum;
    }
    return total;
}

inline void dot4_s4_f32(const uint32_t* __restrict__ w0,
                        const uint32_t* __restrict__ w1,
                        const uint32_t* __restrict__ w2,
                        const uint32_t* __restrict__ w3,
                        const float* __restrict__ x,
                        int K,
                        float& o0, float& o1, float& o2, float& o3) noexcept {
    const int nb = K / 32;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const size_t boff = (size_t)b * 5u;
        const uint32_t* p0 = w0 + boff;
        const uint32_t* p1 = w1 + boff;
        const uint32_t* p2 = w2 + boff;
        const uint32_t* p3 = w3 + boff;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        std::memcpy(&s0, p0, sizeof(float));
        std::memcpy(&s1, p1, sizeof(float));
        std::memcpy(&s2, p2, sizeof(float));
        std::memcpy(&s3, p3, sizeof(float));

        const float* xb = x + (size_t)b * 32u;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t u0 = p0[1 + wi];
            uint32_t u1 = p1[1 + wi];
            uint32_t u2 = p2[1 + wi];
            uint32_t u3 = p3[1 + wi];
            const float* xw = xb + wi * 8;
            for (int j = 0; j < 8; ++j) {
                float xj = xw[j];
                int sh = 4 * j;
                b0 += (float)((int)((u0 >> sh) & 0xFu) - 8) * xj;
                b1 += (float)((int)((u1 >> sh) & 0xFu) - 8) * xj;
                b2 += (float)((int)((u2 >> sh) & 0xFu) - 8) * xj;
                b3 += (float)((int)((u3 >> sh) & 0xFu) - 8) * xj;
            }
        }
        a0 += s0 * b0;
        a1 += s1 * b1;
        a2 += s2 * b2;
        a3 += s3 * b3;
    }
    o0 = a0; o1 = a1; o2 = a2; o3 = a3;
}

// ============================================================================
// Block-32 Q8 Activations + Blazing AVX2/FMA (and ARM64 SDOT) Q4xQ8 Kernels
//
// Mathematical identity (100% exact for Q4xQ8, zero int16 overflow):
//   w_j = (u_j - 8) * w_scale,   u_j in [0..15]
//   x_j = q_j * x_scale,         q_j in [-127..127]
//   sum_{j=0..31} w_j * x_j = (dot(u, q) - 8 * sum(q)) * (w_scale * x_scale)
//
// q_eo[32] stores activations pre-deinterleaved into:
//   q_eo[0..15]  = q[0, 2, 4, ..., 30]  (matches raw_bytes & 0x0F directly!)
//   q_eo[16..31] = q[1, 3, 5, ..., 31]  (matches (raw_bytes >> 4) & 0x0F directly!)
// Eliminates ALL byte-interleave shuffles from the inner GEMV loop!
// ============================================================================
struct alignas(64) BlockQ8 {
    int8_t   q_eo[32]; // [0..15] even indices, [16..31] odd indices
    float    scale;    // max_abs / 127.0f
    int32_t  sum8;     // 8 * sum_{j=0..31} q[j]
    uint32_t pad[6];   // pad to 64 bytes (1 cache line)
};
static_assert(sizeof(BlockQ8) == 64, "BlockQ8 must be 64 bytes");

inline void quantize_f32_to_q8(const float* __restrict__ x,
                               BlockQ8* __restrict__ dst,
                               int K) noexcept {
    const int nb = K / 32;
#if defined(__AVX2__)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m128i shuf_even = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i shuf_odd  = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i vmin_i = _mm256_set1_epi32(-127);
    const __m256i vmax_i = _mm256_set1_epi32(127);

    auto pack8_i8 = [](__m256i q) -> __m128i {
        __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
        return _mm_packs_epi16(p16, p16);
    };

    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (size_t)b * 32u;
        __m256 v0 = _mm256_loadu_ps(xb);
        __m256 v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16);
        __m256 v3 = _mm256_loadu_ps(xb + 24);

        __m256 am0 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        __m256 am1 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        float max_abs = s4_detail::hmax_avx2(_mm256_max_ps(am0, am1));

        if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
            std::memset(&dst[b], 0, sizeof(BlockQ8));
            continue;
        }

        float scale = max_abs / 127.0f;
        __m256 vinv = _mm256_set1_ps(127.0f / max_abs);

        __m256i q0 = _mm256_max_epi32(vmin_i, _mm256_min_epi32(vmax_i, _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv))));
        __m256i q1 = _mm256_max_epi32(vmin_i, _mm256_min_epi32(vmax_i, _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv))));
        __m256i q2 = _mm256_max_epi32(vmin_i, _mm256_min_epi32(vmax_i, _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv))));
        __m256i q3 = _mm256_max_epi32(vmin_i, _mm256_min_epi32(vmax_i, _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv))));

        __m256i qsum = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
        int32_t sum_q = s4_detail::hsum_epi32_avx2(qsum);

        __m128i b01 = _mm_unpacklo_epi64(pack8_i8(q0), pack8_i8(q1));
        __m128i b23 = _mm_unpacklo_epi64(pack8_i8(q2), pack8_i8(q3));

        __m128i ev = _mm_unpacklo_epi64(_mm_shuffle_epi8(b01, shuf_even), _mm_shuffle_epi8(b23, shuf_even));
        __m128i od = _mm_unpacklo_epi64(_mm_shuffle_epi8(b01, shuf_odd),  _mm_shuffle_epi8(b23, shuf_odd));

        _mm_storeu_si128((__m128i*)(dst[b].q_eo),      ev);
        _mm_storeu_si128((__m128i*)(dst[b].q_eo + 16), od);
        dst[b].scale = scale;
        dst[b].sum8  = sum_q * 8;
    }
#else
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (size_t)b * 32u;
        float max_abs = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float av = std::isfinite(xb[j]) ? std::fabs(xb[j]) : 0.0f;
            if (av > max_abs) max_abs = av;
        }
        if (!(max_abs > 0.0f)) {
            std::memset(&dst[b], 0, sizeof(BlockQ8));
            continue;
        }
        float scale = max_abs / 127.0f;
        float inv = 127.0f / max_abs;
        int32_t sum_q = 0;
        for (int m = 0; m < 16; ++m) {
            float xe = xb[2 * m];
            float xo = xb[2 * m + 1];
            int32_t qe = std::isfinite(xe) ? s4_detail::clamp_i32((int32_t)std::lrintf(xe * inv), -127, 127) : 0;
            int32_t qo = std::isfinite(xo) ? s4_detail::clamp_i32((int32_t)std::lrintf(xo * inv), -127, 127) : 0;
            dst[b].q_eo[m]      = (int8_t)qe;
            dst[b].q_eo[16 + m] = (int8_t)qo;
            sum_q += qe + qo;
        }
        dst[b].scale = scale;
        dst[b].sum8  = sum_q * 8;
    }
#endif
}

// Scalar reference Q4xQ8 dot product (exact integer identity)
inline float dot_s4_q8_scalar(const uint32_t* __restrict__ w_s4,
                              const BlockQ8* __restrict__ x_q8,
                              int num_blocks) noexcept {
    float total = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        const uint32_t* blk = w_s4 + (size_t)b * 5u;
        float ws = 0.0f;
        std::memcpy(&ws, blk, sizeof(float));
        const float xs = x_q8[b].scale;
        if (ws == 0.0f || xs == 0.0f) continue;

        const uint8_t* raw = reinterpret_cast<const uint8_t*>(blk + 1);
        const int8_t* qe = x_q8[b].q_eo;
        const int8_t* qo = x_q8[b].q_eo + 16;
        int32_t isum = 0;
        for (int m = 0; m < 16; ++m) {
            uint8_t byte = raw[m];
            isum += (int32_t)(byte & 0x0Fu) * (int32_t)qe[m];
            isum += (int32_t)(byte >> 4)    * (int32_t)qo[m];
        }
        total += (float)(isum - x_q8[b].sum8) * (ws * xs);
    }
    return total;
}

// Single-row fast Q4xQ8 dot product
inline float dot_s4_q8(const uint32_t* __restrict__ w_s4,
                       const BlockQ8* __restrict__ x_q8,
                       int num_blocks) noexcept {
#if defined(__AVX2__)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float total = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        const uint32_t* p = w_s4 + (size_t)b * 5u;
        if (b + 8 < num_blocks) {
            _mm_prefetch((const char*)(p + 40), _MM_HINT_T0);
        }
        const __m256i xq = _mm256_loadu_si256((const __m256i*)x_q8[b].q_eo);
        __m128i raw = _mm_loadu_si128((const __m128i*)(p + 1));
        __m256i u   = _mm256_and_si256(
            _mm256_inserti128_si256(_mm256_castsi128_si256(raw), _mm_srli_epi16(raw, 4), 1),
            mask0f);
        __m256i prod16 = _mm256_maddubs_epi16(u, xq);
        __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
        int32_t isum   = s4_detail::hsum_epi32_avx2(prod32) - x_q8[b].sum8;

        float ws = 0.0f;
        std::memcpy(&ws, p, sizeof(float));
        total += (float)isum * (ws * x_q8[b].scale);
    }
    return total;
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    float total = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        const uint32_t* p = w_s4 + (size_t)b * 5u;
        uint8x16_t raw = vld1q_u8(reinterpret_cast<const uint8_t*>(p + 1));
        int8x16_t ue   = vreinterpretq_s8_u8(vandq_u8(raw, mask0f));
        int8x16_t uo   = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
        int8x16_t qe   = vld1q_s8(x_q8[b].q_eo);
        int8x16_t qo   = vld1q_s8(x_q8[b].q_eo + 16);
        int32x4_t acc  = vdotq_s32(vdupq_n_s32(0), ue, qe);
        acc            = vdotq_s32(acc, uo, qo);
        int32_t isum   = vaddvq_s32(acc) - x_q8[b].sum8;
        float ws = 0.0f;
        std::memcpy(&ws, p, sizeof(float));
        total += (float)isum * (ws * x_q8[b].scale);
    }
    return total;
#else
    return dot_s4_q8_scalar(w_s4, x_q8, num_blocks);
#endif
}

// 4-Row Blocked Blazing AVX2/FMA (and ARM64 SDOT) Q4xQ8 GEMV Kernel:
// Loads x_q8[b] ONCE per 4 weight rows, runs 4x _mm256_maddubs_epi16 + _mm256_madd_epi16,
// reduces all 4 rows in parallel via _mm256_hadd_epi32 -> 1 x __m128 FMA!
inline void dot4_s4_q8(const uint32_t* __restrict__ w0,
                       const uint32_t* __restrict__ w1,
                       const uint32_t* __restrict__ w2,
                       const uint32_t* __restrict__ w3,
                       const BlockQ8* __restrict__ x_q8,
                       int num_blocks,
                       float& o0, float& o1, float& o2, float& o3) noexcept {
#if defined(__AVX2__)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc = _mm_setzero_ps();

    for (int b = 0; b < num_blocks; ++b) {
        const size_t boff = (size_t)b * 5u;
        const uint32_t* p0 = w0 + boff;
        const uint32_t* p1 = w1 + boff;
        const uint32_t* p2 = w2 + boff;
        const uint32_t* p3 = w3 + boff;

        if (b + 8 < num_blocks) {
            _mm_prefetch((const char*)(p0 + 40), _MM_HINT_T0);
            _mm_prefetch((const char*)(p1 + 40), _MM_HINT_T0);
            _mm_prefetch((const char*)(p2 + 40), _MM_HINT_T0);
            _mm_prefetch((const char*)(p3 + 40), _MM_HINT_T0);
        }

        const __m256i xq = _mm256_loadu_si256((const __m256i*)x_q8[b].q_eo);

        auto dot32 = [&](const uint32_t* p) -> __m256i {
            __m128i raw    = _mm_loadu_si128((const __m128i*)(p + 1));
            __m256i u      = _mm256_and_si256(
                _mm256_inserti128_si256(_mm256_castsi128_si256(raw), _mm_srli_epi16(raw, 4), 1),
                mask0f);
            __m256i prod16 = _mm256_maddubs_epi16(u, xq);
            return _mm256_madd_epi16(prod16, ones16);
        };

        __m256i d0 = dot32(p0);
        __m256i d1 = dot32(p1);
        __m256i d2 = dot32(p2);
        __m256i d3 = dot32(p3);

        // Parallel 4-row horizontal sum: [sum(d0), sum(d1), sum(d2), sum(d3)]
        __m256i h01   = _mm256_hadd_epi32(d0, d1);
        __m256i h23   = _mm256_hadd_epi32(d2, d3);
        __m256i h0123 = _mm256_hadd_epi32(h01, h23);
        __m128i sums4 = _mm_add_epi32(_mm256_castsi256_si128(h0123),
                                      _mm256_extracti128_si256(h0123, 1));

        sums4 = _mm_sub_epi32(sums4, _mm_set1_epi32(x_q8[b].sum8));
        __m128 fdot = _mm_cvtepi32_ps(sums4);

        float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
        std::memcpy(&ws0, p0, sizeof(float));
        std::memcpy(&ws1, p1, sizeof(float));
        std::memcpy(&ws2, p2, sizeof(float));
        std::memcpy(&ws3, p3, sizeof(float));
        __m128 scales = _mm_mul_ps(_mm_set_ps(ws3, ws2, ws1, ws0), _mm_set1_ps(x_q8[b].scale));
        acc = _mm_fmadd_ps(fdot, scales, acc);
    }

    float out4[4];
    _mm_storeu_ps(out4, acc);
    o0 = out4[0]; o1 = out4[1]; o2 = out4[2]; o3 = out4[3];
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    float32x4_t acc = vdupq_n_f32(0.0f);

    for (int b = 0; b < num_blocks; ++b) {
        const size_t boff = (size_t)b * 5u;
        const uint32_t* p0 = w0 + boff;
        const uint32_t* p1 = w1 + boff;
        const uint32_t* p2 = w2 + boff;
        const uint32_t* p3 = w3 + boff;

        int8x16_t qe = vld1q_s8(x_q8[b].q_eo);
        int8x16_t qo = vld1q_s8(x_q8[b].q_eo + 16);

        auto dot32 = [&](const uint32_t* p) -> int32_t {
            uint8x16_t raw = vld1q_u8(reinterpret_cast<const uint8_t*>(p + 1));
            int8x16_t ue   = vreinterpretq_s8_u8(vandq_u8(raw, mask0f));
            int8x16_t uo   = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
            int32x4_t s    = vdotq_s32(vdupq_n_s32(0), ue, qe);
            s              = vdotq_s32(s, uo, qo);
            return vaddvq_s32(s) - x_q8[b].sum8;
        };

        int32_t d[4] = { dot32(p0), dot32(p1), dot32(p2), dot32(p3) };
        float ws[4];
        std::memcpy(&ws[0], p0, sizeof(float));
        std::memcpy(&ws[1], p1, sizeof(float));
        std::memcpy(&ws[2], p2, sizeof(float));
        std::memcpy(&ws[3], p3, sizeof(float));

        float32x4_t fdot   = vcvtq_f32_s32(vld1q_s32(d));
        float32x4_t scales = vmulq_n_f32(vld1q_f32(ws), x_q8[b].scale);
        acc = vfmaq_f32(acc, fdot, scales);
    }

    float out4[4];
    vst1q_f32(out4, acc);
    o0 = out4[0]; o1 = out4[1]; o2 = out4[2]; o3 = out4[3];
#else
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        const float xs = x_q8[b].scale;
        if (xs == 0.0f) continue;

        const size_t boff = (size_t)b * 5u;
        const uint32_t* p0 = w0 + boff;
        const uint32_t* p1 = w1 + boff;
        const uint32_t* p2 = w2 + boff;
        const uint32_t* p3 = w3 + boff;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        std::memcpy(&s0, p0, sizeof(float));
        std::memcpy(&s1, p1, sizeof(float));
        std::memcpy(&s2, p2, sizeof(float));
        std::memcpy(&s3, p3, sizeof(float));

        const uint8_t* r0 = reinterpret_cast<const uint8_t*>(p0 + 1);
        const uint8_t* r1 = reinterpret_cast<const uint8_t*>(p1 + 1);
        const uint8_t* r2 = reinterpret_cast<const uint8_t*>(p2 + 1);
        const uint8_t* r3 = reinterpret_cast<const uint8_t*>(p3 + 1);

        const int8_t* qe = x_q8[b].q_eo;
        const int8_t* qo = x_q8[b].q_eo + 16;

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        for (int m = 0; m < 16; ++m) {
            int32_t qem = (int32_t)qe[m];
            int32_t qom = (int32_t)qo[m];
            d0 += (int32_t)(r0[m] & 0x0Fu) * qem + (int32_t)(r0[m] >> 4) * qom;
            d1 += (int32_t)(r1[m] & 0x0Fu) * qem + (int32_t)(r1[m] >> 4) * qom;
            d2 += (int32_t)(r2[m] & 0x0Fu) * qem + (int32_t)(r2[m] >> 4) * qom;
            d3 += (int32_t)(r3[m] & 0x0Fu) * qem + (int32_t)(r3[m] >> 4) * qom;
        }
        int32_t s8 = x_q8[b].sum8;
        a0 += (float)(d0 - s8) * (s0 * xs);
        a1 += (float)(d1 - s8) * (s1 * xs);
        a2 += (float)(d2 - s8) * (s2 * xs);
        a3 += (float)(d3 - s8) * (s3 * xs);
    }
    o0 = a0; o1 = a1; o2 = a2; o3 = a3;
#endif
}

// ============================================================================
// Fast Vectorized FP32 Dot Product & QSA Indexer Group Scoring (AVX2 / NEON)
// ============================================================================
inline float dot_f32_avx2(const float* __restrict__ a,
                          const float* __restrict__ b,
                          int D) noexcept {
    int d = 0;
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (; d + 32 <= D; d += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d),      _mm256_loadu_ps(b + d),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8),  _mm256_loadu_ps(b + d + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 16), _mm256_loadu_ps(b + d + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 24), _mm256_loadu_ps(b + d + 24), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; d + 8 <= D; d += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, sh);
    sh = _mm_movehl_ps(sh, s2);
    float sum = _mm_cvtss_f32(_mm_add_ss(s2, sh));
#elif defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (; d + 16 <= D; d += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + d),      vld1q_f32(b + d));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + d + 4),  vld1q_f32(b + d + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + d + 8),  vld1q_f32(b + d + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + d + 12), vld1q_f32(b + d + 12));
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    for (; d + 4 <= D; d += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + d), vld1q_f32(b + d));
    }
    float sum = vaddvq_f32(acc0);
#else
    float sum = 0.0f;
#endif
    for (; d < D; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
}

// Compute sum_{h=0..n_heads-1} ReLU(q[h] . kg), loading kg ONCE for 4-head QSA fast path
inline float score_qsa_group_f32(const float* __restrict__ q_all,
                                 const float* __restrict__ kg,
                                 int n_heads,
                                 int head_dim) noexcept {
#if defined(__AVX2__)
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
            __m256 kv = _mm256_loadu_ps(kg + d);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), kv, a3);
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
        float d0 = hsum(a0), d1 = hsum(a1), d2 = hsum(a2), d3 = hsum(a3);
        return (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
               (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
    }
#endif
    float s = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        float dot = dot_f32_avx2(q_all + (size_t)h * (size_t)head_dim, kg, head_dim);
        if (dot > 0.0f) s += dot;
    }
    return s;
}

// ============================================================================
// Multi-Token 4-Row Blocked Q4xQ8 Kernel (Weight-Reusing Batched Prefill!)
//   Reads each 4-row Block-32 S4 weight block ONCE from DRAM and dots against
//   ALL `m` active tokens in the batch (bit-exact with `m` calls to dot4_s4_q8!)
//   Writes out_4xm[j * 4 + r] = dot(w_r, x_q8_ptrs[j]) for j in [0..m-1], r in [0..3].
// ============================================================================
inline void dot4_s4_q8_multi(const uint32_t* __restrict__ w0,
                             const uint32_t* __restrict__ w1,
                             const uint32_t* __restrict__ w2,
                             const uint32_t* __restrict__ w3,
                             const BlockQ8* const* __restrict__ x_q8_ptrs,
                             int m,
                             int num_blocks,
                             float* __restrict__ out_4xm) noexcept {
    if (m <= 0) return;
    if (m == 1) {
        dot4_s4_q8(w0, w1, w2, w3, x_q8_ptrs[0], num_blocks,
                   out_4xm[0], out_4xm[1], out_4xm[2], out_4xm[3]);
        return;
    }

#if defined(__AVX2__)
    // Register-tiled 4-token AVX2 micro-kernel:
    //   Holds 4 unpacked weight rows (u0..u3) + 4 XMM accumulators (a0..a3) +
    //   constants strictly inside the 16 YMM registers (ZERO stack spills!),
    //   while w0..w3 (1.6-6.4 KiB) remain 100% L1D-resident across j0 tiles!
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    auto dot_one_tok = [&](const __m256i& u0, const __m256i& u1,
                           const __m256i& u2, const __m256i& u3,
                           const __m128& ws, const BlockQ8& xb,
                           __m128& acc_j) {
        const __m256i xq = _mm256_loadu_si256((const __m256i*)xb.q_eo);
        __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, xq), ones16);
        __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, xq), ones16);
        __m256i d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, xq), ones16);
        __m256i d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, xq), ones16);

        __m256i h01   = _mm256_hadd_epi32(d0, d1);
        __m256i h23   = _mm256_hadd_epi32(d2, d3);
        __m256i h0123 = _mm256_hadd_epi32(h01, h23);
        __m128i sums4 = _mm_add_epi32(_mm256_castsi256_si128(h0123),
                                      _mm256_extracti128_si256(h0123, 1));
        sums4 = _mm_sub_epi32(sums4, _mm_set1_epi32(xb.sum8));
        __m128 fdot   = _mm_cvtepi32_ps(sums4);
        __m128 scales = _mm_mul_ps(ws, _mm_set1_ps(xb.scale));
        acc_j = _mm_fmadd_ps(fdot, scales, acc_j);
    };

    auto unpack32 = [&](const uint32_t* p) -> __m256i {
        __m128i raw = _mm_loadu_si128((const __m128i*)(p + 1));
        return _mm256_and_si256(
            _mm256_inserti128_si256(_mm256_castsi128_si256(raw), _mm_srli_epi16(raw, 4), 1),
            mask0f);
    };

    int j0 = 0;
    for (; j0 + 4 <= m; j0 += 4) {
        const BlockQ8* xp0 = x_q8_ptrs[j0];
        const BlockQ8* xp1 = x_q8_ptrs[j0 + 1];
        const BlockQ8* xp2 = x_q8_ptrs[j0 + 2];
        const BlockQ8* xp3 = x_q8_ptrs[j0 + 3];
        __m128 a0 = _mm_setzero_ps();
        __m128 a1 = _mm_setzero_ps();
        __m128 a2 = _mm_setzero_ps();
        __m128 a3 = _mm_setzero_ps();

        for (int b = 0; b < num_blocks; ++b) {
            const size_t boff = (size_t)b * 5u;
            const uint32_t* p0 = w0 + boff;
            const uint32_t* p1 = w1 + boff;
            const uint32_t* p2 = w2 + boff;
            const uint32_t* p3 = w3 + boff;

            if (j0 == 0 && b + 8 < num_blocks) {
                _mm_prefetch((const char*)(p0 + 40), _MM_HINT_T0);
                _mm_prefetch((const char*)(p1 + 40), _MM_HINT_T0);
                _mm_prefetch((const char*)(p2 + 40), _MM_HINT_T0);
                _mm_prefetch((const char*)(p3 + 40), _MM_HINT_T0);
            }

            const __m256i u0 = unpack32(p0);
            const __m256i u1 = unpack32(p1);
            const __m256i u2 = unpack32(p2);
            const __m256i u3 = unpack32(p3);

            float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
            std::memcpy(&ws0, p0, sizeof(float));
            std::memcpy(&ws1, p1, sizeof(float));
            std::memcpy(&ws2, p2, sizeof(float));
            std::memcpy(&ws3, p3, sizeof(float));
            const __m128 ws = _mm_set_ps(ws3, ws2, ws1, ws0);

            dot_one_tok(u0, u1, u2, u3, ws, xp0[b], a0);
            dot_one_tok(u0, u1, u2, u3, ws, xp1[b], a1);
            dot_one_tok(u0, u1, u2, u3, ws, xp2[b], a2);
            dot_one_tok(u0, u1, u2, u3, ws, xp3[b], a3);
        }
        _mm_storeu_ps(out_4xm + (size_t)j0 * 4u,       a0);
        _mm_storeu_ps(out_4xm + (size_t)(j0 + 1) * 4u, a1);
        _mm_storeu_ps(out_4xm + (size_t)(j0 + 2) * 4u, a2);
        _mm_storeu_ps(out_4xm + (size_t)(j0 + 3) * 4u, a3);
    }

    const int rem = m - j0;
    if (rem == 1) {
        dot4_s4_q8(w0, w1, w2, w3, x_q8_ptrs[j0], num_blocks,
                   out_4xm[(size_t)j0 * 4u],
                   out_4xm[(size_t)j0 * 4u + 1u],
                   out_4xm[(size_t)j0 * 4u + 2u],
                   out_4xm[(size_t)j0 * 4u + 3u]);
    } else if (rem == 2) {
        const BlockQ8* xp0 = x_q8_ptrs[j0];
        const BlockQ8* xp1 = x_q8_ptrs[j0 + 1];
        __m128 a0 = _mm_setzero_ps();
        __m128 a1 = _mm_setzero_ps();
        for (int b = 0; b < num_blocks; ++b) {
            const size_t boff = (size_t)b * 5u;
            const uint32_t* p0 = w0 + boff;
            const uint32_t* p1 = w1 + boff;
            const uint32_t* p2 = w2 + boff;
            const uint32_t* p3 = w3 + boff;
            if (j0 == 0 && b + 8 < num_blocks) {
                _mm_prefetch((const char*)(p0 + 40), _MM_HINT_T0);
                _mm_prefetch((const char*)(p1 + 40), _MM_HINT_T0);
                _mm_prefetch((const char*)(p2 + 40), _MM_HINT_T0);
                _mm_prefetch((const char*)(p3 + 40), _MM_HINT_T0);
            }
            const __m256i u0 = unpack32(p0);
            const __m256i u1 = unpack32(p1);
            const __m256i u2 = unpack32(p2);
            const __m256i u3 = unpack32(p3);
            float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
            std::memcpy(&ws0, p0, sizeof(float));
            std::memcpy(&ws1, p1, sizeof(float));
            std::memcpy(&ws2, p2, sizeof(float));
            std::memcpy(&ws3, p3, sizeof(float));
            const __m128 ws = _mm_set_ps(ws3, ws2, ws1, ws0);
            dot_one_tok(u0, u1, u2, u3, ws, xp0[b], a0);
            dot_one_tok(u0, u1, u2, u3, ws, xp1[b], a1);
        }
        _mm_storeu_ps(out_4xm + (size_t)j0 * 4u,       a0);
        _mm_storeu_ps(out_4xm + (size_t)(j0 + 1) * 4u, a1);
    } else if (rem == 3) {
        const BlockQ8* xp0 = x_q8_ptrs[j0];
        const BlockQ8* xp1 = x_q8_ptrs[j0 + 1];
        const BlockQ8* xp2 = x_q8_ptrs[j0 + 2];
        __m128 a0 = _mm_setzero_ps();
        __m128 a1 = _mm_setzero_ps();
        __m128 a2 = _mm_setzero_ps();
        for (int b = 0; b < num_blocks; ++b) {
            const size_t boff = (size_t)b * 5u;
            const uint32_t* p0 = w0 + boff;
            const uint32_t* p1 = w1 + boff;
            const uint32_t* p2 = w2 + boff;
            const uint32_t* p3 = w3 + boff;
            if (j0 == 0 && b + 8 < num_blocks) {
                _mm_prefetch((const char*)(p0 + 40), _MM_HINT_T0);
                _mm_prefetch((const char*)(p1 + 40), _MM_HINT_T0);
                _mm_prefetch((const char*)(p2 + 40), _MM_HINT_T0);
                _mm_prefetch((const char*)(p3 + 40), _MM_HINT_T0);
            }
            const __m256i u0 = unpack32(p0);
            const __m256i u1 = unpack32(p1);
            const __m256i u2 = unpack32(p2);
            const __m256i u3 = unpack32(p3);
            float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
            std::memcpy(&ws0, p0, sizeof(float));
            std::memcpy(&ws1, p1, sizeof(float));
            std::memcpy(&ws2, p2, sizeof(float));
            std::memcpy(&ws3, p3, sizeof(float));
            const __m128 ws = _mm_set_ps(ws3, ws2, ws1, ws0);
            dot_one_tok(u0, u1, u2, u3, ws, xp0[b], a0);
            dot_one_tok(u0, u1, u2, u3, ws, xp1[b], a1);
            dot_one_tok(u0, u1, u2, u3, ws, xp2[b], a2);
        }
        _mm_storeu_ps(out_4xm + (size_t)j0 * 4u,       a0);
        _mm_storeu_ps(out_4xm + (size_t)(j0 + 1) * 4u, a1);
        _mm_storeu_ps(out_4xm + (size_t)(j0 + 2) * 4u, a2);
    }
    return;
#endif

    for (int j0 = 0; j0 < m; j0 += 16) {
        const int mc = std::min(m - j0, 16);
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        float32x4_t acc[16];
        for (int j = 0; j < mc; ++j) acc[j] = vdupq_n_f32(0.0f);

        for (int b = 0; b < num_blocks; ++b) {
            const size_t boff = (size_t)b * 5u;
            const uint32_t* p0 = w0 + boff;
            const uint32_t* p1 = w1 + boff;
            const uint32_t* p2 = w2 + boff;
            const uint32_t* p3 = w3 + boff;

            uint8x16_t raw0 = vld1q_u8(reinterpret_cast<const uint8_t*>(p0 + 1));
            uint8x16_t raw1 = vld1q_u8(reinterpret_cast<const uint8_t*>(p1 + 1));
            uint8x16_t raw2 = vld1q_u8(reinterpret_cast<const uint8_t*>(p2 + 1));
            uint8x16_t raw3 = vld1q_u8(reinterpret_cast<const uint8_t*>(p3 + 1));

            int8x16_t ue0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask0f));
            int8x16_t uo0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
            int8x16_t ue1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask0f));
            int8x16_t uo1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
            int8x16_t ue2 = vreinterpretq_s8_u8(vandq_u8(raw2, mask0f));
            int8x16_t uo2 = vreinterpretq_s8_u8(vshrq_n_u8(raw2, 4));
            int8x16_t ue3 = vreinterpretq_s8_u8(vandq_u8(raw3, mask0f));
            int8x16_t uo3 = vreinterpretq_s8_u8(vshrq_n_u8(raw3, 4));

            float ws[4];
            std::memcpy(&ws[0], p0, sizeof(float));
            std::memcpy(&ws[1], p1, sizeof(float));
            std::memcpy(&ws[2], p2, sizeof(float));
            std::memcpy(&ws[3], p3, sizeof(float));
            float32x4_t wsv = vld1q_f32(ws);

            for (int j = 0; j < mc; ++j) {
                const BlockQ8& xb = x_q8_ptrs[j0 + j][b];
                int8x16_t qe = vld1q_s8(xb.q_eo);
                int8x16_t qo = vld1q_s8(xb.q_eo + 16);
                int32_t s8 = xb.sum8;
                int32_t d[4] = {
                    vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ue0, qe), uo0, qo)) - s8,
                    vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ue1, qe), uo1, qo)) - s8,
                    vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ue2, qe), uo2, qo)) - s8,
                    vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ue3, qe), uo3, qo)) - s8,
                };
                float32x4_t fdot   = vcvtq_f32_s32(vld1q_s32(d));
                float32x4_t scales = vmulq_n_f32(wsv, xb.scale);
                acc[j] = vfmaq_f32(acc[j], fdot, scales);
            }
        }
        for (int j = 0; j < mc; ++j) {
            vst1q_f32(out_4xm + (size_t)(j0 + j) * 4u, acc[j]);
        }
#else
        float acc[16][4];
        for (int j = 0; j < mc; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

        for (int b = 0; b < num_blocks; ++b) {
            const size_t boff = (size_t)b * 5u;
            const uint32_t* p0 = w0 + boff;
            const uint32_t* p1 = w1 + boff;
            const uint32_t* p2 = w2 + boff;
            const uint32_t* p3 = w3 + boff;

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            std::memcpy(&s0, p0, sizeof(float));
            std::memcpy(&s1, p1, sizeof(float));
            std::memcpy(&s2, p2, sizeof(float));
            std::memcpy(&s3, p3, sizeof(float));

            const uint8_t* r0 = reinterpret_cast<const uint8_t*>(p0 + 1);
            const uint8_t* r1 = reinterpret_cast<const uint8_t*>(p1 + 1);
            const uint8_t* r2 = reinterpret_cast<const uint8_t*>(p2 + 1);
            const uint8_t* r3 = reinterpret_cast<const uint8_t*>(p3 + 1);

            for (int j = 0; j < mc; ++j) {
                const BlockQ8& xb = x_q8_ptrs[j0 + j][b];
                const float xs = xb.scale;
                if (xs == 0.0f) continue;
                const int8_t* qe = xb.q_eo;
                const int8_t* qo = xb.q_eo + 16;
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                for (int k = 0; k < 16; ++k) {
                    int32_t qek = (int32_t)qe[k];
                    int32_t qok = (int32_t)qo[k];
                    d0 += (int32_t)(r0[k] & 0x0Fu) * qek + (int32_t)(r0[k] >> 4) * qok;
                    d1 += (int32_t)(r1[k] & 0x0Fu) * qek + (int32_t)(r1[k] >> 4) * qok;
                    d2 += (int32_t)(r2[k] & 0x0Fu) * qek + (int32_t)(r2[k] >> 4) * qok;
                    d3 += (int32_t)(r3[k] & 0x0Fu) * qek + (int32_t)(r3[k] >> 4) * qok;
                }
                int32_t s8 = xb.sum8;
                acc[j][0] += (float)(d0 - s8) * (s0 * xs);
                acc[j][1] += (float)(d1 - s8) * (s1 * xs);
                acc[j][2] += (float)(d2 - s8) * (s2 * xs);
                acc[j][3] += (float)(d3 - s8) * (s3 * xs);
            }
        }
        for (int j = 0; j < mc; ++j) {
            float* dst = out_4xm + (size_t)(j0 + j) * 4u;
            dst[0] = acc[j][0]; dst[1] = acc[j][1]; dst[2] = acc[j][2]; dst[3] = acc[j][3];
        }
#endif
    }
}

// ============================================================================
// Qwen4S4ExpertStore — Single Flat mmap-Backed Binary Cache for All Experts
//   File: <model_dir>/.orochi_qwen4_s4_experts.bin
//   - 64-byte header (magic "OROQ4S4\0", version 1) + 64-byte aligned expert payloads
//   - Existing valid cache: mmap(PROT_READ, MAP_SHARED) in <0.05s (zero RAM copy!)
//   - Missing cache: parallel pack across all CPU threads from SafetensorsDir via
//     pread_slice + 64 MiB chunked pwrite() into .tmp + atomic rename()
// ============================================================================
struct S4CacheHeader {
    char     magic[8];          // "OROQ4S4\0"
    uint32_t version;           // 1
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t hidden_size;       // H
    uint32_t moe_inter_size;    // I
    uint32_t flags;             // 0 (reserved)
    uint64_t gate_up_bytes;     // s4_matrix_bytes(2 * I, H)
    uint64_t down_bytes;        // s4_matrix_bytes(H, I)
    uint64_t expert_stride;     // align_up_64(gate_up_bytes) + align_up_64(down_bytes)
    uint64_t down_offset;       // align_up_64(gate_up_bytes)
};
static_assert(sizeof(S4CacheHeader) == 64, "S4CacheHeader must be 64 bytes");

class Qwen4S4ExpertStore {
public:
    static constexpr uint32_t kFormatVersion = 1u;
    static constexpr const char* kCacheFilename = ".orochi_qwen4_s4_experts.bin";

    Qwen4S4ExpertStore() = default;
    ~Qwen4S4ExpertStore() { close(); }

    Qwen4S4ExpertStore(const Qwen4S4ExpertStore&) = delete;
    Qwen4S4ExpertStore& operator=(const Qwen4S4ExpertStore&) = delete;

    bool open_or_build(const std::string& model_dir,
                       const SafetensorsDir& shards,
                       const Qwen4Config& cfg,
                       int num_threads = 0,
                       const std::string& lm_prefix = "",
                       bool madvise_willneed = false,
                       std::string* err = nullptr) {
        return open_or_build(model_dir, shards,
                             cfg.num_hidden_layers, cfg.num_experts,
                             cfg.hidden_size, cfg.moe_intermediate_size,
                             num_threads, lm_prefix, madvise_willneed, err);
    }

    bool open_or_build(const std::string& model_dir,
                       const SafetensorsDir& shards,
                       int num_layers,
                       int num_experts,
                       int hidden_size,
                       int moe_inter_size,
                       int num_threads = 0,
                       const std::string& lm_prefix = "",
                       bool madvise_willneed = false,
                       std::string* err = nullptr) {
        close();

        if (num_layers <= 0 || num_experts <= 0 || hidden_size <= 0 || moe_inter_size <= 0) {
            if (err) *err = "Qwen4S4ExpertStore: invalid model dimensions";
            return false;
        }
        if ((hidden_size % 32) != 0 || (moe_inter_size % 32) != 0) {
            if (err) *err = "Qwen4S4ExpertStore: hidden_size and moe_inter_size must be multiples of 32";
            return false;
        }

        std::string dir = model_dir;
        if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') {
            dir.push_back('/');
        }
        cache_path_ = dir + kCacheFilename;

        num_layers_     = num_layers;
        num_experts_    = num_experts;
        hidden_size_    = hidden_size;
        moe_inter_size_ = moe_inter_size;

        gate_up_bytes_ = s4_matrix_bytes((size_t)2u * (size_t)moe_inter_size_, (size_t)hidden_size_);
        down_bytes_    = s4_matrix_bytes((size_t)hidden_size_, (size_t)moe_inter_size_);
        down_offset_   = (size_t)s4_detail::align_up_64((uint64_t)gate_up_bytes_);
        expert_stride_ = down_offset_ + (size_t)s4_detail::align_up_64((uint64_t)down_bytes_);

        const uint64_t total_experts = (uint64_t)num_layers_ * (uint64_t)num_experts_;
        const uint64_t expected_size = sizeof(S4CacheHeader) + total_experts * (uint64_t)expert_stride_;

        // Fast path: if valid binary cache already exists, mmap in <0.05s!
        auto t0 = std::chrono::steady_clock::now();
        if (try_mmap_existing(expected_size, madvise_willneed)) {
            was_cached_ = true;
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[QWEN4 JIT S4] Mapped cached S4 experts: %s (%.2f GiB) in %.3fs\n",
                        cache_path_.c_str(), (double)file_size_ / (1024.0 * 1024.0 * 1024.0), dt);
            std::fflush(stdout);
            return true;
        }

        // Build path: pack all raw official BF16 experts from SafetensorsDir in parallel
        if (!build_cache_file(shards, num_threads, lm_prefix, expected_size, err)) {
            close();
            return false;
        }

        // mmap the newly created cache file
        if (!try_mmap_existing(expected_size, madvise_willneed)) {
            if (err) *err = "Qwen4S4ExpertStore: failed to mmap freshly built cache: " + cache_path_;
            close();
            return false;
        }
        was_cached_ = false;
        return true;
    }

    void close() {
#ifdef _WIN32
        if (mapped_) {
            UnmapViewOfFile(mapped_);
            mapped_ = nullptr;
        }
        if (mapping_handle_) {
            CloseHandle(mapping_handle_);
            mapping_handle_ = nullptr;
        }
        if (file_handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_handle_);
            file_handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (mapped_ && mapped_ != MAP_FAILED) {
            ::munmap(mapped_, file_size_);
            mapped_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        file_size_ = 0;
        was_cached_ = false;
    }

    bool is_open() const noexcept { return mapped_ != nullptr; }
    bool was_cached() const noexcept { return was_cached_; }

    const uint32_t* gate_up_s4(int l, int e) const noexcept {
        const size_t slot = ((size_t)l * (size_t)num_experts_ + (size_t)e) * expert_stride_;
        const uint8_t* ptr = static_cast<const uint8_t*>(mapped_) + sizeof(S4CacheHeader) + slot;
        return reinterpret_cast<const uint32_t*>(ptr);
    }

    const uint32_t* down_s4(int l, int e) const noexcept {
        const size_t slot = ((size_t)l * (size_t)num_experts_ + (size_t)e) * expert_stride_;
        const uint8_t* ptr = static_cast<const uint8_t*>(mapped_) + sizeof(S4CacheHeader) + slot + down_offset_;
        return reinterpret_cast<const uint32_t*>(ptr);
    }

    size_t gate_up_words() const noexcept { return gate_up_bytes_ / sizeof(uint32_t); }
    size_t down_words() const noexcept { return down_bytes_ / sizeof(uint32_t); }
    size_t gate_up_bytes() const noexcept { return gate_up_bytes_; }
    size_t down_bytes() const noexcept { return down_bytes_; }
    size_t expert_stride_bytes() const noexcept { return expert_stride_; }
    size_t file_size_bytes() const noexcept { return file_size_; }

    int num_layers() const noexcept { return num_layers_; }
    int num_experts() const noexcept { return num_experts_; }
    int hidden_size() const noexcept { return hidden_size_; }
    int moe_inter_size() const noexcept { return moe_inter_size_; }
    const std::string& cache_path() const noexcept { return cache_path_; }

private:
    bool validate_header(const S4CacheHeader& hdr) const noexcept {
        static constexpr char kMagic[8] = {'O', 'R', 'O', 'Q', '4', 'S', '4', '\0'};
        if (std::memcmp(hdr.magic, kMagic, 8) != 0) return false;
        if (hdr.version != kFormatVersion) return false;
        if (hdr.num_layers != (uint32_t)num_layers_) return false;
        if (hdr.num_experts != (uint32_t)num_experts_) return false;
        if (hdr.hidden_size != (uint32_t)hidden_size_) return false;
        if (hdr.moe_inter_size != (uint32_t)moe_inter_size_) return false;
        if (hdr.gate_up_bytes != (uint64_t)gate_up_bytes_) return false;
        if (hdr.down_bytes != (uint64_t)down_bytes_) return false;
        if (hdr.expert_stride != (uint64_t)expert_stride_) return false;
        if (hdr.down_offset != (uint64_t)down_offset_) return false;
        return true;
    }

    S4CacheHeader make_header() const noexcept {
        S4CacheHeader hdr{};
        static constexpr char kMagic[8] = {'O', 'R', 'O', 'Q', '4', 'S', '4', '\0'};
        std::memcpy(hdr.magic, kMagic, 8);
        hdr.version        = kFormatVersion;
        hdr.num_layers     = (uint32_t)num_layers_;
        hdr.num_experts    = (uint32_t)num_experts_;
        hdr.hidden_size    = (uint32_t)hidden_size_;
        hdr.moe_inter_size = (uint32_t)moe_inter_size_;
        hdr.flags          = 0u;
        hdr.gate_up_bytes  = (uint64_t)gate_up_bytes_;
        hdr.down_bytes     = (uint64_t)down_bytes_;
        hdr.expert_stride  = (uint64_t)expert_stride_;
        hdr.down_offset    = (uint64_t)down_offset_;
        return hdr;
    }

    bool try_mmap_existing(uint64_t expected_size, bool madvise_willneed) {
#ifdef _WIN32
        HANDLE fh = CreateFileA(cache_path_.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (fh == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER fsz;
        if (!GetFileSizeEx(fh, &fsz) || (uint64_t)fsz.QuadPart != expected_size) {
            CloseHandle(fh);
            return false;
        }
        S4CacheHeader hdr{};
        DWORD got = 0;
        if (!ReadFile(fh, &hdr, sizeof(hdr), &got, nullptr) || got != sizeof(hdr) || !validate_header(hdr)) {
            CloseHandle(fh);
            return false;
        }
        HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mh) {
            CloseHandle(fh);
            return false;
        }
        void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
        if (!view) {
            CloseHandle(mh);
            CloseHandle(fh);
            return false;
        }
        (void)madvise_willneed;
        file_handle_    = fh;
        mapping_handle_ = mh;
        mapped_         = view;
        file_size_      = (size_t)expected_size;
        return true;
#else
        int fd = ::open(cache_path_.c_str(), O_RDONLY);
        if (fd < 0) return false;

        struct stat st;
        if (::fstat(fd, &st) != 0 || (uint64_t)st.st_size != expected_size) {
            ::close(fd);
            return false;
        }

        S4CacheHeader hdr{};
        size_t done = 0;
        uint8_t* hdst = reinterpret_cast<uint8_t*>(&hdr);
        while (done < sizeof(hdr)) {
            ssize_t r = ::pread(fd, hdst + done, sizeof(hdr) - done, (off_t)done);
            if (r < 0) {
                if (errno == EINTR) continue;
                ::close(fd);
                return false;
            }
            if (r == 0) {
                ::close(fd);
                return false;
            }
            done += (size_t)r;
        }
        if (!validate_header(hdr)) {
            ::close(fd);
            return false;
        }

        void* p = ::mmap(nullptr, (size_t)expected_size, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            return false;
        }

#ifdef MADV_HUGEPAGE
        ::madvise(p, (size_t)expected_size, MADV_HUGEPAGE);
#endif
        if (madvise_willneed) {
            ::madvise(p, (size_t)expected_size, MADV_WILLNEED);
        }

        fd_        = fd;
        mapped_    = p;
        file_size_ = (size_t)expected_size;
        return true;
#endif
    }

#ifdef _WIN32
    static bool pwrite_all(HANDLE fh, const void* src, size_t nbytes, uint64_t file_offset) {
        const uint8_t* ptr = static_cast<const uint8_t*>(src);
        size_t done = 0;
        while (done < nbytes) {
            OVERLAPPED ov;
            std::memset(&ov, 0, sizeof(ov));
            uint64_t off = file_offset + done;
            ov.Offset     = (DWORD)(off & 0xFFFFFFFFULL);
            ov.OffsetHigh = (DWORD)(off >> 32);
            DWORD chunk = (DWORD)std::min<size_t>(nbytes - done, 64ULL << 20);
            DWORD wrote = 0;
            if (!WriteFile(fh, ptr + done, chunk, &wrote, &ov) || wrote == 0) return false;
            done += (size_t)wrote;
        }
        return true;
    }
#else
    static bool pwrite_all(int fd, const void* src, size_t nbytes, uint64_t file_offset) {
        const uint8_t* ptr = static_cast<const uint8_t*>(src);
        size_t done = 0;
        while (done < nbytes) {
            size_t chunk = std::min<size_t>(nbytes - done, 64ULL << 20);
            ssize_t w = ::pwrite(fd, ptr + done, chunk, (off_t)(file_offset + done));
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            done += (size_t)w;
        }
        return true;
    }
#endif

    static std::string detect_lm_prefix(const SafetensorsDir& shards, const std::string& hint) {
        if (!hint.empty()) return hint;
        if (shards.has("model.language_model.layers.0.mlp.experts.gate_up_proj")) {
            return "model.language_model.";
        }
        if (shards.has("model.layers.0.mlp.experts.gate_up_proj")) {
            return "model.";
        }
        return "";
    }

    bool build_cache_file(const SafetensorsDir& shards,
                          int num_threads,
                          const std::string& lm_prefix_hint,
                          uint64_t expected_size,
                          std::string* err) {
        const std::string prefix = detect_lm_prefix(shards, lm_prefix_hint);
        const uint64_t gu_exp_bf16_bytes = (uint64_t)2u * (uint64_t)moe_inter_size_ * (uint64_t)hidden_size_ * 2ULL;
        const uint64_t dn_exp_bf16_bytes = (uint64_t)hidden_size_ * (uint64_t)moe_inter_size_ * 2ULL;
        const uint64_t expected_gu_total = (uint64_t)num_experts_ * gu_exp_bf16_bytes;
        const uint64_t expected_dn_total = (uint64_t)num_experts_ * dn_exp_bf16_bytes;

        // Pre-validate all layer expert tensor slices before allocating the output file
        struct LayerSlices {
            const TensorSlice* gu = nullptr;
            const TensorSlice* dn = nullptr;
        };
        std::vector<LayerSlices> layer_slices((size_t)num_layers_);
        for (int l = 0; l < num_layers_; ++l) {
            const std::string lp = prefix + "layers." + std::to_string(l) + ".";
            const std::string gu_name = lp + "mlp.experts.gate_up_proj";
            const std::string dn_name = lp + "mlp.experts.down_proj";
            const TensorSlice* gu = shards.find(gu_name);
            const TensorSlice* dn = shards.find(dn_name);
            if (!gu || gu->dtype != "BF16" || gu->nbytes != expected_gu_total) {
                if (err) *err = "Qwen4S4ExpertStore: missing or invalid BF16 tensor " + gu_name;
                return false;
            }
            if (!dn || dn->dtype != "BF16" || dn->nbytes != expected_dn_total) {
                if (err) *err = "Qwen4S4ExpertStore: missing or invalid BF16 tensor " + dn_name;
                return false;
            }
            layer_slices[(size_t)l] = {gu, dn};
        }

        int n_threads = (num_threads > 0) ? num_threads : (int)std::thread::hardware_concurrency();
        if (n_threads < 1) n_threads = 1;
        if (n_threads > 64) n_threads = 64;
        if (n_threads > num_experts_) n_threads = num_experts_;

        const std::string tmp_path = cache_path_ + ".tmp";
        auto t0 = std::chrono::steady_clock::now();
        std::printf("[QWEN4 JIT S4] Packing %d x %d raw BF16 experts -> %s (%.2f GiB) using %d threads...\n",
                    num_layers_, num_experts_, cache_path_.c_str(),
                    (double)expected_size / (1024.0 * 1024.0 * 1024.0), n_threads);
        std::fflush(stdout);

#ifdef _WIN32
        HANDLE out_fh = CreateFileA(tmp_path.c_str(), GENERIC_READ | GENERIC_WRITE, 0,
                                    nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (out_fh == INVALID_HANDLE_VALUE) {
            if (err) *err = "Qwen4S4ExpertStore: failed to create temp file " + tmp_path;
            return false;
        }
        auto cleanup_tmp = [&]() {
            if (out_fh != INVALID_HANDLE_VALUE) {
                CloseHandle(out_fh);
                out_fh = INVALID_HANDLE_VALUE;
            }
            DeleteFileA(tmp_path.c_str());
        };
        LARGE_INTEGER li_sz;
        li_sz.QuadPart = (LONGLONG)expected_size;
        if (!SetFilePointerEx(out_fh, li_sz, nullptr, FILE_BEGIN) || !SetEndOfFile(out_fh)) {
            if (err) *err = "Qwen4S4ExpertStore: failed to size temp file " + tmp_path;
            cleanup_tmp();
            return false;
        }
#else
        int out_fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (out_fd < 0) {
            if (err) *err = "Qwen4S4ExpertStore: failed to create temp file " + tmp_path + " (" + std::strerror(errno) + ")";
            return false;
        }
        auto cleanup_tmp = [&]() {
            if (out_fd >= 0) {
                ::close(out_fd);
                out_fd = -1;
            }
            ::unlink(tmp_path.c_str());
        };
        if (::ftruncate(out_fd, (off_t)expected_size) != 0) {
            if (err) *err = "Qwen4S4ExpertStore: ftruncate failed on " + tmp_path + " (" + std::strerror(errno) + ")";
            cleanup_tmp();
            return false;
        }
#endif

        // Write 64-byte header at offset 0
        S4CacheHeader hdr = make_header();
#ifdef _WIN32
        if (!pwrite_all(out_fh, &hdr, sizeof(hdr), 0ULL))
#else
        if (!pwrite_all(out_fd, &hdr, sizeof(hdr), 0ULL))
#endif
        {
            if (err) *err = "Qwen4S4ExpertStore: failed writing header to " + tmp_path;
            cleanup_tmp();
            return false;
        }

        // Choose staging batch size: >= 2 * n_threads experts (capped at num_experts)
        // while keeping contiguous writes in exact <=64 MiB pwrite() chunks!
        constexpr uint64_t kChunkBytes = 64ULL << 20;
        const size_t min_batch_for_64m = (size_t)std::max<uint64_t>(1ULL, kChunkBytes / std::max<uint64_t>(1ULL, (uint64_t)expert_stride_));
        const int batch_experts = std::min<int>(
            num_experts_,
            std::max<int>(n_threads * 2, (int)std::min<size_t>((size_t)num_experts_, min_batch_for_64m)));

        std::vector<uint8_t> staging((size_t)batch_experts * expert_stride_, 0u);

        // Per-thread reusable BF16 read scratch (max of gate_up and down expert sizes)
        const size_t bf16_scratch_elems = (size_t)std::max<uint64_t>(gu_exp_bf16_bytes, dn_exp_bf16_bytes) / 2u;
        std::vector<std::vector<uint16_t>> thread_bf16((size_t)n_threads);
        for (int t = 0; t < n_threads; ++t) {
            thread_bf16[(size_t)t].resize(bf16_scratch_elems);
        }

        const size_t gu_pad_bytes = down_offset_ - gate_up_bytes_;
        const size_t dn_pad_bytes = (expert_stride_ - down_offset_) - down_bytes_;

        // Pack layer by layer, writing sequential 64 MiB chunks via pwrite()
        for (int l = 0; l < num_layers_; ++l) {
            const TensorSlice* gu_sl = layer_slices[(size_t)l].gu;
            const TensorSlice* dn_sl = layer_slices[(size_t)l].dn;

            for (int e_base = 0; e_base < num_experts_; e_base += batch_experts) {
                const int e_count = std::min<int>(batch_experts, num_experts_ - e_base);
                std::atomic<int> next_idx{0};
                std::atomic<bool> had_error{false};

                auto worker = [&](int tid) {
                    uint16_t* raw_buf = thread_bf16[(size_t)tid].data();
                    while (!had_error.load(std::memory_order_relaxed)) {
                        int local = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (local >= e_count) break;
                        const int e = e_base + local;

                        uint8_t* dst_slot = staging.data() + (size_t)local * expert_stride_;

                        // 1. Read & pack gate_up [2*I, H]
                        const uint64_t gu_off = gu_sl->file_offset + (uint64_t)e * gu_exp_bf16_bytes;
                        if (!shards.pread_slice(gu_sl->shard_idx, gu_off, raw_buf, (size_t)gu_exp_bf16_bytes)) {
                            had_error.store(true, std::memory_order_relaxed);
                            break;
                        }
                        pack_bf16_to_s4(raw_buf, reinterpret_cast<uint32_t*>(dst_slot),
                                        (size_t)2u * (size_t)moe_inter_size_, (size_t)hidden_size_);
                        if (gu_pad_bytes > 0) {
                            std::memset(dst_slot + gate_up_bytes_, 0, gu_pad_bytes);
                        }

                        // 2. Read & pack down [H, I]
                        const uint64_t dn_off = dn_sl->file_offset + (uint64_t)e * dn_exp_bf16_bytes;
                        if (!shards.pread_slice(dn_sl->shard_idx, dn_off, raw_buf, (size_t)dn_exp_bf16_bytes)) {
                            had_error.store(true, std::memory_order_relaxed);
                            break;
                        }
                        pack_bf16_to_s4(raw_buf, reinterpret_cast<uint32_t*>(dst_slot + down_offset_),
                                        (size_t)hidden_size_, (size_t)moe_inter_size_);
                        if (dn_pad_bytes > 0) {
                            std::memset(dst_slot + down_offset_ + down_bytes_, 0, dn_pad_bytes);
                        }
                    }
                };

                if (n_threads == 1 || e_count == 1) {
                    worker(0);
                } else {
                    const int use_t = std::min(n_threads, e_count);
                    std::vector<std::thread> pool;
                    pool.reserve((size_t)(use_t - 1));
                    for (int t = 1; t < use_t; ++t) {
                        pool.emplace_back(worker, t);
                    }
                    worker(0);
                    for (auto& th : pool) th.join();
                }

                if (had_error.load(std::memory_order_relaxed)) {
                    if (err) *err = "Qwen4S4ExpertStore: pread failed while packing layer " + std::to_string(l);
                    cleanup_tmp();
                    return false;
                }

                const uint64_t dst_file_off =
                    sizeof(S4CacheHeader) +
                    ((uint64_t)l * (uint64_t)num_experts_ + (uint64_t)e_base) * (uint64_t)expert_stride_;
                const size_t write_bytes = (size_t)e_count * expert_stride_;

#ifdef _WIN32
                if (!pwrite_all(out_fh, staging.data(), write_bytes, dst_file_off))
#else
                if (!pwrite_all(out_fd, staging.data(), write_bytes, dst_file_off))
#endif
                {
                    if (err) *err = "Qwen4S4ExpertStore: pwrite failed at layer " + std::to_string(l);
                    cleanup_tmp();
                    return false;
                }
            }

            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[QWEN4 JIT S4] Packing layer %d/%d (%.1f%%, %.1fs)...\n",
                        l + 1, num_layers_, 100.0 * (double)(l + 1) / (double)num_layers_, elapsed);
            std::fflush(stdout);
        }

#ifdef _WIN32
        CloseHandle(out_fh);
        out_fh = INVALID_HANDLE_VALUE;
        if (!MoveFileExA(tmp_path.c_str(), cache_path_.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            if (err) *err = "Qwen4S4ExpertStore: atomic rename failed to " + cache_path_;
            DeleteFileA(tmp_path.c_str());
            return false;
        }
#else
        if (::close(out_fd) != 0) {
            out_fd = -1;
            if (err) *err = "Qwen4S4ExpertStore: close failed on " + tmp_path;
            ::unlink(tmp_path.c_str());
            return false;
        }
        out_fd = -1;
        if (::rename(tmp_path.c_str(), cache_path_.c_str()) != 0) {
            if (err) *err = "Qwen4S4ExpertStore: atomic rename failed (" + std::string(std::strerror(errno)) + ")";
            ::unlink(tmp_path.c_str());
            return false;
        }
#endif

        double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[QWEN4 JIT S4] Packed %d x %d S4 experts in %.2fs -> %s\n",
                    num_layers_, num_experts_, total_s, cache_path_.c_str());
        std::fflush(stdout);
        return true;
    }

    std::string cache_path_;
    int num_layers_     = 0;
    int num_experts_    = 0;
    int hidden_size_    = 0;
    int moe_inter_size_ = 0;

    size_t gate_up_bytes_ = 0;
    size_t down_bytes_    = 0;
    size_t down_offset_   = 0;
    size_t expert_stride_ = 0;
    size_t file_size_     = 0;
    bool   was_cached_    = false;

    void* mapped_ = nullptr;
#ifdef _WIN32
    HANDLE file_handle_    = INVALID_HANDLE_VALUE;
    HANDLE mapping_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

// ============================================================================
// CpuS4ExpertPool — Persistent Low-Latency Multi-Threaded Q4xQ8 CPU Expert Pool
//   Mirrors CpuBf16ExpertPool's zero-fork/zero-mutex hot-loop design, running
//   4-row blocked AVX2/FMA Q4xQ8 (or ARM64 SDOT) kernels at full memory bandwidth!
// ============================================================================
struct CpuS4ExpertTask {
    const uint32_t* gate_up_s4 = nullptr; // [2 * I, H] packed S4
    const uint32_t* down_s4    = nullptr; // [H, I]     packed S4
    float weight = 0.0f;
};

struct CpuS4BatchTokenRef {
    int   token_idx = 0;   // index in [0 .. B - 1]
    float weight    = 0.0f;
};

struct CpuS4BatchExpertGroup {
    const uint32_t* gate_up_s4 = nullptr; // [2 * I, H] packed S4
    const uint32_t* down_s4    = nullptr; // [H, I]     packed S4
    int             tok_offset = 0;       // start offset inside token_refs
    int             tok_count  = 0;       // number of tokens selecting this expert
};

class CpuS4ExpertPool {
public:
    CpuS4ExpertPool() = default;
    ~CpuS4ExpertPool() { shutdown(); }

    CpuS4ExpertPool(const CpuS4ExpertPool&) = delete;
    CpuS4ExpertPool& operator=(const CpuS4ExpertPool&) = delete;

    void init(int num_threads, int hidden_size, int moe_inter_size) {
        shutdown();
        H_ = hidden_size;
        I_ = moe_inter_size;
        H_blocks_ = H_ / 32;
        I_blocks_ = I_ / 32;
        gu_row_words_ = s4_row_words((size_t)H_);
        dn_row_words_ = s4_row_words((size_t)I_);

        n_threads_ = (num_threads > 0) ? num_threads : (int)std::thread::hardware_concurrency();
        if (n_threads_ < 1) n_threads_ = 1;
        if (n_threads_ > 64) n_threads_ = 64;

        x_q8_.resize((size_t)H_blocks_);

        stop_.store(false, std::memory_order_relaxed);
        gen_.store(0, std::memory_order_relaxed);
        active_workers_ = n_threads_ - 1;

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
            for (auto& w : workers_) {
                if (w.joinable()) w.join();
            }
            workers_.clear();
        }
        active_workers_ = 0;
    }

    // Fast path: Q8 activation quantization + 4-row blocked Q4xQ8 GEMV
    void run_experts_add(const float* x_in,
                         const std::vector<CpuS4ExpertTask>& tasks,
                         float* out_accum) {
        const int n_tasks = (int)tasks.size();
        if (n_tasks == 0) return;

        if ((int)all_mid_.size() < n_tasks * I_) {
            all_mid_.resize((size_t)n_tasks * (size_t)I_);
        }
        if ((int)mid_q8_.size() < n_tasks * I_blocks_) {
            mid_q8_.resize((size_t)n_tasks * (size_t)I_blocks_);
        }

        // Pre-quantize input vector x[0..H-1] ONCE (< 0.002 ms)
        quantize_f32_to_q8(x_in, x_q8_.data(), H_);

        cur_x_       = x_in;
        cur_tasks_   = tasks.data();
        cur_n_tasks_ = n_tasks;
        cur_out_     = out_accum;

        // Phase 1: 4-row blocked gate_up + SiLU -> all_mid_[ti * I_ + i]
        dispatch_phase(1);

        // Quantize each expert's intermediate SwiGLU activation [I] -> Q8 blocks
        for (int ti = 0; ti < n_tasks; ++ti) {
            quantize_f32_to_q8(all_mid_.data() + (size_t)ti * (size_t)I_,
                               mid_q8_.data()  + (size_t)ti * (size_t)I_blocks_,
                               I_);
        }

        // Phase 2: 4-row blocked down_proj weighted accumulate directly into out_accum[0..H-1]
        dispatch_phase(2);
    }

    // Exact FP32-activation reference path (zero activation quantization)
    void run_experts_add_f32(const float* x_in,
                             const std::vector<CpuS4ExpertTask>& tasks,
                             float* out_accum) {
        const int n_tasks = (int)tasks.size();
        if (n_tasks == 0) return;

        if ((int)all_mid_.size() < n_tasks * I_) {
            all_mid_.resize((size_t)n_tasks * (size_t)I_);
        }

        cur_x_       = x_in;
        cur_tasks_   = tasks.data();
        cur_n_tasks_ = n_tasks;
        cur_out_     = out_accum;

        dispatch_phase(4);
        dispatch_phase(5);
    }

    // General single-matrix S4 GEMV on CPU (Q8xQ4 fast path)
    void gemv_s4(const uint32_t* w_s4, const float* x, float* y,
                 int M, int K, bool accumulate = false, float scale = 1.0f) {
        const int kb = K / 32;
        if ((int)gemv_x_q8_.size() < kb) gemv_x_q8_.resize((size_t)kb);
        quantize_f32_to_q8(x, gemv_x_q8_.data(), K);

        cur_w_     = w_s4;
        cur_x_     = x;
        cur_out_   = y;
        cur_M_     = M;
        cur_K_     = K;
        cur_acc_   = accumulate;
        cur_scale_ = scale;
        dispatch_phase(3);
    }

    // Batched S4 GEMM on CPU: Y[B, M] = W[M, K] @ X[B, K]^T
    // Reads W[M, K] ONCE across all B tokens via dot4_s4_q8_multi (bit-exact with B calls to gemv_s4!)
    void gemm_s4(const uint32_t* w_s4, const float* x_batch, float* y_batch,
                 int M, int K, int B) {
        if (B <= 0 || M <= 0) return;
        if (B == 1) {
            gemv_s4(w_s4, x_batch, y_batch, M, K, false, 1.0f);
            return;
        }
        const int kb = K / 32;
        if ((int)gemm_x_q8_.size() < B * kb) {
            gemm_x_q8_.resize((size_t)B * (size_t)kb);
        }
        for (int t = 0; t < B; ++t) {
            quantize_f32_to_q8(x_batch + (size_t)t * (size_t)K,
                               gemm_x_q8_.data() + (size_t)t * (size_t)kb,
                               K);
        }
        cur_w_       = w_s4;
        cur_out_     = y_batch;
        cur_M_       = M;
        cur_K_       = K;
        cur_gemm_B_  = B;
        dispatch_phase(10);
    }

    // Expert-Grouped Batched Prefill on CPU (loads each expert's S4 weights ONCE for all
    // tokens in the batch that routed to it; bit-accurate with B calls to run_experts_add!)
    void run_experts_batch_add(const float* x_batch,
                               int B,
                               const std::vector<CpuS4BatchExpertGroup>& groups,
                               const std::vector<CpuS4BatchTokenRef>& token_refs,
                               float* out_batch) {
        const int n_groups = (int)groups.size();
        if (B <= 0 || n_groups == 0) return;

        if ((int)batch_x_q8_.size() < B * H_blocks_) {
            batch_x_q8_.resize((size_t)B * (size_t)H_blocks_);
        }
        for (int t = 0; t < B; ++t) {
            quantize_f32_to_q8(x_batch + (size_t)t * (size_t)H_,
                               batch_x_q8_.data() + (size_t)t * (size_t)H_blocks_,
                               H_);
        }

        group_inst_off_.resize((size_t)n_groups);
        int total_inst = 0;
        for (int g = 0; g < n_groups; ++g) {
            group_inst_off_[(size_t)g] = total_inst;
            total_inst += groups[(size_t)g].tok_count;
        }
        if (total_inst == 0) return;

        if ((int)batch_mid_.size() < total_inst * I_) {
            batch_mid_.resize((size_t)total_inst * (size_t)I_);
        }
        if ((int)batch_mid_q8_.size() < total_inst * I_blocks_) {
            batch_mid_q8_.resize((size_t)total_inst * (size_t)I_blocks_);
        }

        cur_batch_B_          = B;
        cur_batch_groups_     = groups.data();
        cur_batch_n_groups_   = n_groups;
        cur_batch_refs_       = token_refs.data();
        cur_batch_total_inst_ = total_inst;
        cur_out_              = out_batch;

        // Phase 6: Expert-grouped gate_up + SwiGLU across all (unique_expert, row_pair)
        //          with dynamic work-stealing so heavy experts (m >= 8) never stall threads!
        batch_next_item_.store(0, std::memory_order_relaxed);
        dispatch_phase(6);

        // Phase 7: Quantize all intermediate activations [total_inst, I] -> BlockQ8
        if (total_inst < 8 || active_workers_ == 0) {
            for (int inst = 0; inst < total_inst; ++inst) {
                quantize_f32_to_q8(batch_mid_.data()    + (size_t)inst * (size_t)I_,
                                   batch_mid_q8_.data() + (size_t)inst * (size_t)I_blocks_,
                                   I_);
            }
        } else {
            dispatch_phase(7);
        }

        // Phase 8: Expert-grouped down_proj weighted accumulate into out_batch[B, H]
        dispatch_phase(8);
    }

    // Zero-alloc parallel range dispatch over persistent worker pool (used by QSA Indexer scoring)
    void parallel_range(int total, void (*fn)(void* ctx, int begin, int end), void* ctx) {
        if (total <= 0 || !fn) return;
        if (active_workers_ == 0 || total < 2) {
            fn(ctx, 0, total);
            return;
        }
        cur_pfor_total_ = total;
        cur_pfor_fn_    = fn;
        cur_pfor_ctx_   = ctx;
        dispatch_phase(9);
    }

    int num_threads() const noexcept { return n_threads_; }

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
            // Q8xQ4 Phase 1: 4-row blocked gate_up + SiLU (2 gate + 2 up rows share 1 pass over x_q8_)
            const int total = cur_n_tasks_ * I_;
            const int begin = (int)(((int64_t)total * tid) / n_threads_) & ~1;
            const int end   = (tid + 1 == n_threads_)
                                  ? total
                                  : ((int)(((int64_t)total * (tid + 1)) / n_threads_) & ~1);
            const BlockQ8* xq = x_q8_.data();
            int idx = begin;
            while (idx < end) {
                const int ti = idx / I_;
                const int i  = idx % I_;
                const uint32_t* gu = cur_tasks_[ti].gate_up_s4;
                if (i + 1 < I_ && idx + 1 < end) {
                    float g0, g1, u0, u1;
                    dot4_s4_q8(gu + (size_t)i * gu_row_words_,
                               gu + (size_t)(i + 1) * gu_row_words_,
                               gu + (size_t)(i + I_) * gu_row_words_,
                               gu + (size_t)(i + 1 + I_) * gu_row_words_,
                               xq, H_blocks_, g0, g1, u0, u1);
                    all_mid_[(size_t)idx]     = s4_detail::silu_safe(g0) * u0;
                    all_mid_[(size_t)idx + 1] = s4_detail::silu_safe(g1) * u1;
                    idx += 2;
                } else {
                    const float g = dot_s4_q8(gu + (size_t)i * gu_row_words_, xq, H_blocks_);
                    const float u = dot_s4_q8(gu + (size_t)(i + I_) * gu_row_words_, xq, H_blocks_);
                    all_mid_[(size_t)idx] = s4_detail::silu_safe(g) * u;
                    idx += 1;
                }
            }
        } else if (phase == 2) {
            // Q8xQ4 Phase 2: 4-row blocked down_proj weighted accumulate directly into out_accum[h]
            const int begin = (int)(((int64_t)H_ * tid) / n_threads_) & ~3;
            const int end   = (tid + 1 == n_threads_)
                                  ? H_
                                  : ((int)(((int64_t)H_ * (tid + 1)) / n_threads_) & ~3);
            int h = begin;
            for (; h + 4 <= end; h += 4) {
                float a0 = cur_out_[h];
                float a1 = cur_out_[h + 1];
                float a2 = cur_out_[h + 2];
                float a3 = cur_out_[h + 3];
                for (int ti = 0; ti < cur_n_tasks_; ++ti) {
                    const float w = cur_tasks_[ti].weight;
                    const uint32_t* dn = cur_tasks_[ti].down_s4;
                    const BlockQ8* mq  = mid_q8_.data() + (size_t)ti * (size_t)I_blocks_;
                    float d0, d1, d2, d3;
                    dot4_s4_q8(dn + (size_t)h * dn_row_words_,
                               dn + (size_t)(h + 1) * dn_row_words_,
                               dn + (size_t)(h + 2) * dn_row_words_,
                               dn + (size_t)(h + 3) * dn_row_words_,
                               mq, I_blocks_, d0, d1, d2, d3);
                    a0 += w * d0;
                    a1 += w * d1;
                    a2 += w * d2;
                    a3 += w * d3;
                }
                cur_out_[h]     = a0;
                cur_out_[h + 1] = a1;
                cur_out_[h + 2] = a2;
                cur_out_[h + 3] = a3;
            }
            for (; h < end; ++h) {
                float acc = cur_out_[h];
                for (int ti = 0; ti < cur_n_tasks_; ++ti) {
                    const float w = cur_tasks_[ti].weight;
                    const uint32_t* drow = cur_tasks_[ti].down_s4 + (size_t)h * dn_row_words_;
                    const BlockQ8* mq    = mid_q8_.data() + (size_t)ti * (size_t)I_blocks_;
                    acc += w * dot_s4_q8(drow, mq, I_blocks_);
                }
                cur_out_[h] = acc;
            }
        } else if (phase == 3) {
            const int begin = (int)(((int64_t)cur_M_ * tid) / n_threads_) & ~3;
            const int end   = (tid + 1 == n_threads_)
                                  ? cur_M_
                                  : ((int)(((int64_t)cur_M_ * (tid + 1)) / n_threads_) & ~3);
            const size_t rw = s4_row_words((size_t)cur_K_);
            const int kb = cur_K_ / 32;
            const BlockQ8* xq = gemv_x_q8_.data();
            int r = begin;
            for (; r + 4 <= end; r += 4) {
                float v0, v1, v2, v3;
                dot4_s4_q8(cur_w_ + (size_t)r * rw,
                           cur_w_ + (size_t)(r + 1) * rw,
                           cur_w_ + (size_t)(r + 2) * rw,
                           cur_w_ + (size_t)(r + 3) * rw,
                           xq, kb, v0, v1, v2, v3);
                if (cur_acc_) {
                    cur_out_[r]     += cur_scale_ * v0;
                    cur_out_[r + 1] += cur_scale_ * v1;
                    cur_out_[r + 2] += cur_scale_ * v2;
                    cur_out_[r + 3] += cur_scale_ * v3;
                } else {
                    cur_out_[r]     = cur_scale_ * v0;
                    cur_out_[r + 1] = cur_scale_ * v1;
                    cur_out_[r + 2] = cur_scale_ * v2;
                    cur_out_[r + 3] = cur_scale_ * v3;
                }
            }
            for (; r < end; ++r) {
                float v = cur_scale_ * dot_s4_q8(cur_w_ + (size_t)r * rw, xq, kb);
                cur_out_[r] = cur_acc_ ? (cur_out_[r] + v) : v;
            }
        } else if (phase == 4) {
            // Exact FP32 activation Phase 1
            const int total = cur_n_tasks_ * I_;
            const int begin = (int)(((int64_t)total * tid) / n_threads_) & ~1;
            const int end   = (tid + 1 == n_threads_)
                                  ? total
                                  : ((int)(((int64_t)total * (tid + 1)) / n_threads_) & ~1);
            int idx = begin;
            while (idx < end) {
                const int ti = idx / I_;
                const int i  = idx % I_;
                const uint32_t* gu = cur_tasks_[ti].gate_up_s4;
                if (i + 1 < I_ && idx + 1 < end) {
                    float g0, g1, u0, u1;
                    dot4_s4_f32(gu + (size_t)i * gu_row_words_,
                                gu + (size_t)(i + 1) * gu_row_words_,
                                gu + (size_t)(i + I_) * gu_row_words_,
                                gu + (size_t)(i + 1 + I_) * gu_row_words_,
                                cur_x_, H_, g0, g1, u0, u1);
                    all_mid_[(size_t)idx]     = s4_detail::silu_safe(g0) * u0;
                    all_mid_[(size_t)idx + 1] = s4_detail::silu_safe(g1) * u1;
                    idx += 2;
                } else {
                    const float g = dot_s4_f32(gu + (size_t)i * gu_row_words_, cur_x_, H_);
                    const float u = dot_s4_f32(gu + (size_t)(i + I_) * gu_row_words_, cur_x_, H_);
                    all_mid_[(size_t)idx] = s4_detail::silu_safe(g) * u;
                    idx += 1;
                }
            }
        } else if (phase == 5) {
            // Exact FP32 activation Phase 2
            const int begin = (int)(((int64_t)H_ * tid) / n_threads_) & ~3;
            const int end   = (tid + 1 == n_threads_)
                                  ? H_
                                  : ((int)(((int64_t)H_ * (tid + 1)) / n_threads_) & ~3);
            int h = begin;
            for (; h + 4 <= end; h += 4) {
                float a0 = cur_out_[h];
                float a1 = cur_out_[h + 1];
                float a2 = cur_out_[h + 2];
                float a3 = cur_out_[h + 3];
                for (int ti = 0; ti < cur_n_tasks_; ++ti) {
                    const float w = cur_tasks_[ti].weight;
                    const uint32_t* dn = cur_tasks_[ti].down_s4;
                    const float* mid   = all_mid_.data() + (size_t)ti * (size_t)I_;
                    float d0, d1, d2, d3;
                    dot4_s4_f32(dn + (size_t)h * dn_row_words_,
                                dn + (size_t)(h + 1) * dn_row_words_,
                                dn + (size_t)(h + 2) * dn_row_words_,
                                dn + (size_t)(h + 3) * dn_row_words_,
                                mid, I_, d0, d1, d2, d3);
                    a0 += w * d0;
                    a1 += w * d1;
                    a2 += w * d2;
                    a3 += w * d3;
                }
                cur_out_[h]     = a0;
                cur_out_[h + 1] = a1;
                cur_out_[h + 2] = a2;
                cur_out_[h + 3] = a3;
            }
            for (; h < end; ++h) {
                float acc = cur_out_[h];
                for (int ti = 0; ti < cur_n_tasks_; ++ti) {
                    const float w = cur_tasks_[ti].weight;
                    const uint32_t* drow = cur_tasks_[ti].down_s4 + (size_t)h * dn_row_words_;
                    const float* mid     = all_mid_.data() + (size_t)ti * (size_t)I_;
                    acc += w * dot_s4_f32(drow, mid, I_);
                }
                cur_out_[h] = acc;
            }
        } else if (phase == 6) {
            // Expert-Grouped Batch Phase 1: gate_up + SwiGLU over all (unique_expert, row_pair)
            // Dynamic chunk stealing (8 row-pairs/grab) balances uneven token counts across experts!
            const int i_steps = (I_ + 1) / 2;
            const int total_items = cur_batch_n_groups_ * i_steps;
            const BlockQ8* bxq = batch_x_q8_.data();
            constexpr int kStackMaxM = 128;
            const BlockQ8* xptrs[kStackMaxM];
            float out4[kStackMaxM * 4];
            constexpr int kChunk = 8;

            while (true) {
                const int begin = batch_next_item_.fetch_add(kChunk, std::memory_order_relaxed);
                if (begin >= total_items) break;
                const int end = std::min(begin + kChunk, total_items);

                for (int item = begin; item < end; ++item) {
                    const int g = item / i_steps;
                    const int i = (item - g * i_steps) * 2;
                    const CpuS4BatchExpertGroup& grp = cur_batch_groups_[g];
                    const int m = grp.tok_count;
                    if (m <= 0) continue;
                    const int inst_off = group_inst_off_[(size_t)g];
                    const uint32_t* gu = grp.gate_up_s4;

                    if (i + 1 < I_) {
                        const uint32_t* w0 = gu + (size_t)i * gu_row_words_;
                        const uint32_t* w1 = gu + (size_t)(i + 1) * gu_row_words_;
                        const uint32_t* w2 = gu + (size_t)(i + I_) * gu_row_words_;
                        const uint32_t* w3 = gu + (size_t)(i + 1 + I_) * gu_row_words_;

                        for (int j0 = 0; j0 < m; j0 += kStackMaxM) {
                            const int mc = std::min(m - j0, kStackMaxM);
                            for (int j = 0; j < mc; ++j) {
                                const int tok = cur_batch_refs_[grp.tok_offset + j0 + j].token_idx;
                                xptrs[j] = bxq + (size_t)tok * (size_t)H_blocks_;
                            }
                            dot4_s4_q8_multi(w0, w1, w2, w3, xptrs, mc, H_blocks_, out4);
                            for (int j = 0; j < mc; ++j) {
                                const float* r = out4 + (size_t)j * 4u;
                                float* md = batch_mid_.data() + (size_t)(inst_off + j0 + j) * (size_t)I_ + i;
                                md[0] = s4_detail::silu_safe(r[0]) * r[2];
                                md[1] = s4_detail::silu_safe(r[1]) * r[3];
                            }
                        }
                    } else {
                        const uint32_t* wg = gu + (size_t)i * gu_row_words_;
                        const uint32_t* wu = gu + (size_t)(i + I_) * gu_row_words_;
                        for (int j = 0; j < m; ++j) {
                            const int tok = cur_batch_refs_[grp.tok_offset + j].token_idx;
                            const BlockQ8* xq = bxq + (size_t)tok * (size_t)H_blocks_;
                            float gv = dot_s4_q8(wg, xq, H_blocks_);
                            float uv = dot_s4_q8(wu, xq, H_blocks_);
                            batch_mid_[(size_t)(inst_off + j) * (size_t)I_ + (size_t)i] = s4_detail::silu_safe(gv) * uv;
                        }
                    }
                }
            }
        } else if (phase == 7) {
            // Parallel Q8 quantization of batch_mid_ -> batch_mid_q8_
            const int begin = (int)(((int64_t)cur_batch_total_inst_ * tid) / n_threads_);
            const int end   = (tid + 1 == n_threads_)
                                  ? cur_batch_total_inst_
                                  : (int)(((int64_t)cur_batch_total_inst_ * (tid + 1)) / n_threads_);
            for (int inst = begin; inst < end; ++inst) {
                quantize_f32_to_q8(batch_mid_.data()    + (size_t)inst * (size_t)I_,
                                   batch_mid_q8_.data() + (size_t)inst * (size_t)I_blocks_,
                                   I_);
            }
        } else if (phase == 8) {
            // Expert-Grouped Batch Phase 2: down_proj weighted accumulate into out_batch[B, H]
            // Each thread owns disjoint h in [begin, end) -> zero locks / zero atomics!
            // Streams each expert's down_s4 weights ONCE from DRAM across ALL m <= 64 tokens!
            const int begin = (int)(((int64_t)H_ * tid) / n_threads_) & ~3;
            const int end   = (tid + 1 == n_threads_)
                                  ? H_
                                  : ((int)(((int64_t)H_ * (tid + 1)) / n_threads_) & ~3);
            if (begin >= end) return;

            constexpr int kStackMaxM = 128;
            const BlockQ8* mq_ptrs[kStackMaxM];
            int   tok_ids[kStackMaxM];
            float tok_wts[kStackMaxM];
            float out4[kStackMaxM * 4];

            for (int g = 0; g < cur_batch_n_groups_; ++g) {
                const CpuS4BatchExpertGroup& grp = cur_batch_groups_[g];
                const int m = grp.tok_count;
                if (m <= 0) continue;
                const int inst_off = group_inst_off_[(size_t)g];
                const uint32_t* dn = grp.down_s4;

                for (int j0 = 0; j0 < m; j0 += kStackMaxM) {
                    const int mc = std::min(m - j0, kStackMaxM);
                    for (int j = 0; j < mc; ++j) {
                        const CpuS4BatchTokenRef& ref = cur_batch_refs_[grp.tok_offset + j0 + j];
                        tok_ids[j] = ref.token_idx;
                        tok_wts[j] = ref.weight;
                        mq_ptrs[j] = batch_mid_q8_.data() + (size_t)(inst_off + j0 + j) * (size_t)I_blocks_;
                    }

                    int h = begin;
                    for (; h + 4 <= end; h += 4) {
                        dot4_s4_q8_multi(dn + (size_t)h * dn_row_words_,
                                         dn + (size_t)(h + 1) * dn_row_words_,
                                         dn + (size_t)(h + 2) * dn_row_words_,
                                         dn + (size_t)(h + 3) * dn_row_words_,
                                         mq_ptrs, mc, I_blocks_, out4);
                        for (int j = 0; j < mc; ++j) {
                            const float w = tok_wts[j];
                            const float* r = out4 + (size_t)j * 4u;
                            float* dst = cur_out_ + (size_t)tok_ids[j] * (size_t)H_ + h;
                            dst[0] += w * r[0];
                            dst[1] += w * r[1];
                            dst[2] += w * r[2];
                            dst[3] += w * r[3];
                        }
                    }
                    for (; h < end; ++h) {
                        const uint32_t* drow = dn + (size_t)h * dn_row_words_;
                        for (int j = 0; j < mc; ++j) {
                            cur_out_[(size_t)tok_ids[j] * (size_t)H_ + (size_t)h] +=
                                tok_wts[j] * dot_s4_q8(drow, mq_ptrs[j], I_blocks_);
                        }
                    }
                }
            }
        } else if (phase == 9) {
            const int begin = (int)(((int64_t)cur_pfor_total_ * tid) / n_threads_);
            const int end   = (tid + 1 == n_threads_)
                                  ? cur_pfor_total_
                                  : (int)(((int64_t)cur_pfor_total_ * (tid + 1)) / n_threads_);
            if (begin < end) {
                cur_pfor_fn_(cur_pfor_ctx_, begin, end);
            }
        } else if (phase == 10) {
            // Batched S4 GEMM: Y[B, M] = W[M, K] @ X[B, K]^T (reads W ONCE for all B tokens!)
            const int begin = (int)(((int64_t)cur_M_ * tid) / n_threads_) & ~3;
            const int end   = (tid + 1 == n_threads_)
                                  ? cur_M_
                                  : ((int)(((int64_t)cur_M_ * (tid + 1)) / n_threads_) & ~3);
            if (begin >= end) return;
            const size_t rw = s4_row_words((size_t)cur_K_);
            const int kb    = cur_K_ / 32;
            const int B     = cur_gemm_B_;
            const BlockQ8* gxq = gemm_x_q8_.data();
            constexpr int kStackMaxB = 128;
            const BlockQ8* xptrs[kStackMaxB];
            float out4[kStackMaxB * 4];

            int r = begin;
            for (; r + 4 <= end; r += 4) {
                const uint32_t* w0 = cur_w_ + (size_t)r * rw;
                const uint32_t* w1 = cur_w_ + (size_t)(r + 1) * rw;
                const uint32_t* w2 = cur_w_ + (size_t)(r + 2) * rw;
                const uint32_t* w3 = cur_w_ + (size_t)(r + 3) * rw;
                for (int t0 = 0; t0 < B; t0 += kStackMaxB) {
                    const int bc = std::min(B - t0, kStackMaxB);
                    for (int j = 0; j < bc; ++j) {
                        xptrs[j] = gxq + (size_t)(t0 + j) * (size_t)kb;
                    }
                    dot4_s4_q8_multi(w0, w1, w2, w3, xptrs, bc, kb, out4);
                    for (int j = 0; j < bc; ++j) {
                        float* dst = cur_out_ + (size_t)(t0 + j) * (size_t)cur_M_ + r;
                        const float* src = out4 + (size_t)j * 4u;
                        dst[0] = src[0];
                        dst[1] = src[1];
                        dst[2] = src[2];
                        dst[3] = src[3];
                    }
                }
            }
            for (; r < end; ++r) {
                const uint32_t* wr = cur_w_ + (size_t)r * rw;
                for (int t = 0; t < B; ++t) {
                    cur_out_[(size_t)t * (size_t)cur_M_ + (size_t)r] =
                        dot_s4_q8(wr, gxq + (size_t)t * (size_t)kb, kb);
                }
            }
        }
    }

    int    H_            = 2560;
    int    I_            = 640;
    int    H_blocks_     = 80;
    int    I_blocks_     = 20;
    size_t gu_row_words_ = 400;
    size_t dn_row_words_ = 100;
    int    n_threads_    = 1;
    int    active_workers_ = 0;

    std::vector<std::thread> workers_;
    std::vector<float>       all_mid_;
    std::vector<BlockQ8>     x_q8_;
    std::vector<BlockQ8>     mid_q8_;
    std::vector<BlockQ8>     gemv_x_q8_;
    std::vector<BlockQ8>     gemm_x_q8_;

    // Reusable batched prefill buffers (zero per-call heap allocations)
    std::vector<BlockQ8>     batch_x_q8_;
    std::vector<float>       batch_mid_;
    std::vector<BlockQ8>     batch_mid_q8_;
    std::vector<int>         group_inst_off_;

    std::mutex              mu_;
    std::condition_variable cv_;
    std::atomic<bool>       stop_{false};
    std::atomic<uint64_t>   gen_{0};
    std::atomic<int>        done_count_{0};
    std::atomic<int>        batch_next_item_{0};

    int                    cur_phase_   = 0;
    const float*           cur_x_       = nullptr;
    const CpuS4ExpertTask* cur_tasks_   = nullptr;
    int                    cur_n_tasks_ = 0;
    float*                 cur_out_     = nullptr;
    const uint32_t*        cur_w_       = nullptr;
    int                    cur_M_       = 0;
    int                    cur_K_       = 0;
    int                    cur_gemm_B_  = 0;
    bool                   cur_acc_     = false;
    float                  cur_scale_   = 1.0f;

    // Batched prefill & parallel_range dispatch state
    int                          cur_batch_B_          = 0;
    const CpuS4BatchExpertGroup* cur_batch_groups_     = nullptr;
    int                          cur_batch_n_groups_   = 0;
    const CpuS4BatchTokenRef*    cur_batch_refs_       = nullptr;
    int                          cur_batch_total_inst_ = 0;

    int   cur_pfor_total_ = 0;
    void (*cur_pfor_fn_)(void*, int, int) = nullptr;
    void* cur_pfor_ctx_   = nullptr;
};

} // namespace qwen4
} // namespace orochi
