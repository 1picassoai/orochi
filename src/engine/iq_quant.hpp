#pragma once
// iq_quant.hpp — Exact GGML Q1_0 / IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ4_NL / Q5_K / Q8_0 / BF16
// dequantization + AVX-512 / AVX2 fused dot-product kernels for DeepSeek-V4.1-Flash-1214.
#include "iq_tables.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace orochi::dsv41 {

enum GgmlType : uint32_t {
    GGML_F32     = 0,
    GGML_F16     = 1,
    GGML_Q4_0_GPU = 2, // Fast 4-bit aligned GPU dense format (20B / 32 weights)
    GGML_Q5_0    = 6,
    GGML_Q8_0    = 8,
    GGML_Q2_K    = 10,
    GGML_Q3_K    = 11,
    GGML_Q4_K    = 12,
    GGML_Q5_K    = 13,
    GGML_Q6_K    = 14,
    GGML_IQ2_XXS = 16,
    GGML_IQ2_XS  = 17,
    GGML_IQ3_XXS = 18,
    GGML_IQ1_S   = 19,
    GGML_IQ4_NL  = 20,
    GGML_IQ3_S   = 21,
    GGML_IQ2_S   = 22,
    GGML_IQ4_XS  = 23,
    GGML_IQ1_M   = 29,
    GGML_BF16    = 30,
    GGML_MXFP4   = 39,
    GGML_Q1_0    = 41,
};

static inline float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    float r;
    std::memcpy(&r, &bits, 4);
    return r;
}

static constexpr int8_t kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static constexpr float kDeltaSign[2] = { 0.125f, -0.125f };

alignas(64) static constexpr float kIq1mDelta8[16][8] = {
    {  0.125f,  0.125f,  0.125f,  0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    { -0.125f,  0.125f,  0.125f,  0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    {  0.125f, -0.125f,  0.125f,  0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    { -0.125f, -0.125f,  0.125f,  0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    {  0.125f,  0.125f, -0.125f,  0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    { -0.125f,  0.125f, -0.125f,  0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    {  0.125f, -0.125f, -0.125f,  0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    { -0.125f, -0.125f, -0.125f,  0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    {  0.125f,  0.125f,  0.125f, -0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    { -0.125f,  0.125f,  0.125f, -0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    {  0.125f, -0.125f,  0.125f, -0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    { -0.125f, -0.125f,  0.125f, -0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    {  0.125f,  0.125f, -0.125f, -0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    { -0.125f,  0.125f, -0.125f, -0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    {  0.125f, -0.125f, -0.125f, -0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
    { -0.125f, -0.125f, -0.125f, -0.125f, 1.0f, 1.0f, 0.0f, 0.0f },
};

static inline uint32_t iq1m_delta_idx(uint16_t hw) {
#if defined(__BMI2__)
    return _pext_u32((uint32_t)hw, 0x8888u);
#else
    return (((uint32_t)hw >> 3) & 1u) | (((uint32_t)hw >> 6) & 2u)
         | (((uint32_t)hw >> 9) & 4u) | (((uint32_t)hw >> 12) & 8u);
#endif
}

static inline float fp16_to_f32_fast(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
#endif
}

static inline float bf16_to_f32_fast(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

static inline uint16_t rd_u16(const uint8_t* p) {
    uint16_t v; std::memcpy(&v, p, 2); return v;
}
static inline uint32_t rd_u32(const uint8_t* p) {
    uint32_t v; std::memcpy(&v, p, 4); return v;
}
static inline uint64_t rd_u64(const uint8_t* p) {
    uint64_t v; std::memcpy(&v, p, 8); return v;
}
static inline float rd_f32(const uint8_t* p) {
    float v; std::memcpy(&v, p, 4); return v;
}

static inline int block_elems(uint32_t t) {
    switch (t) {
        case GGML_F32: case GGML_F16: case GGML_BF16: return 1;
        case GGML_Q5_0: case GGML_Q8_0: case GGML_IQ4_NL: case GGML_MXFP4: return 32;
        case GGML_Q1_0: return 128;
        case GGML_Q2_K: case GGML_Q3_K:
        case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K:
        case GGML_IQ2_XXS: case GGML_IQ2_XS: case GGML_IQ2_S:
        case GGML_IQ3_XXS: case GGML_IQ3_S:  case GGML_IQ4_XS:
        case GGML_IQ1_S: case GGML_IQ1_M: return 256;
        default: return 0;
    }
}

static inline size_t block_bytes(uint32_t t) {
    switch (t) {
        case GGML_F32:     return 4;
        case GGML_F16:     return 2;
        case GGML_BF16:    return 2;
        case GGML_Q5_0:    return 22;   // 2 + 4 + 16
        case GGML_Q8_0:    return 34;   // 2 + 32
        case GGML_IQ4_NL:  return 18;   // 2 + 16
        case GGML_MXFP4:   return 17;   // 1 (e8m0) + 16 (32 x 4-bit E2M1)
        case GGML_Q1_0:    return 18;   // 2 + 16 (128 bits)
        case GGML_Q2_K:    return 84;   // 16 (scales) + 64 (qs) + 2 (d) + 2 (dmin)
        case GGML_Q3_K:    return 110;  // 32 (hmask) + 64 (qs) + 12 (scales) + 2 (d)
        case GGML_Q4_K:    return 144;  // 2 + 2 + 12 + 128
        case GGML_Q5_K:    return 176;  // 2 + 2 + 12 + 32 + 128
        case GGML_Q6_K:    return 210;  // 128 + 64 + 16 + 2
        case GGML_IQ2_XXS: return 66;   // 2 + 64
        case GGML_IQ2_XS:  return 74;   // 2 + 64 + 8
        case GGML_IQ3_XXS: return 98;   // 2 + 64 + 32
        case GGML_IQ3_S:   return 110;  // 2 + 64 + 8 + 32 + 4
        case GGML_IQ2_S:   return 82;   // 2 + 64 + 8 + 8
        case GGML_IQ4_XS:  return 136;  // 2 + 2 + 4 + 128
        case GGML_IQ1_S:   return 50;   // 2 + 32 + 16
        case GGML_IQ1_M:   return 56;   // 32 + 16 + 8
        default:           return 0;
    }
}

static inline size_t row_bytes(uint32_t t, int64_t K) {
    int bs = block_elems(t);
    size_t bb = block_bytes(t);
    if (bs <= 0 || bb == 0) return 0;
    return (size_t)((K + bs - 1) / bs) * bb;
}

static inline size_t gpu_row_bytes(uint32_t t, int64_t K) {
    switch (t) {
        case GGML_Q4_0_GPU: return (size_t)(K >> 5) * 20ULL;
        case GGML_Q8_0:     return (size_t)(K >> 5) * 36ULL;
        case GGML_Q1_0:     return (size_t)(K >> 7) * 20ULL;
        case GGML_Q2_K:     return (size_t)(K >> 8) * 84ULL;
        case GGML_Q3_K:     return (size_t)(K >> 8) * 112ULL;
        case GGML_Q4_K:     return (size_t)(K >> 8) * 144ULL;
        case GGML_Q6_K:     return (size_t)(K >> 8) * 212ULL;
        case GGML_IQ1_S:    return (size_t)(K >> 8) * 52ULL;
        case GGML_IQ1_M:    return (size_t)(K >> 8) * 56ULL;
        case GGML_IQ2_XXS:  return (size_t)(K >> 8) * 68ULL;
        case GGML_IQ2_XS:   return (size_t)(K >> 8) * 76ULL;
        case GGML_IQ2_S:    return (size_t)(K >> 8) * 84ULL;
        default:            return row_bytes(t, K);
    }
}

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4));
    }
}

static inline const struct Iq1sF32Table& iq1s_f32_table();

// ============================================================================
// Fast Vectorized Reference Dequantizers (bit-exact with llama.cpp ggml-quants.c)
// ============================================================================
static inline bool dequant_row(const uint8_t* src, uint32_t t, int K, float* dst);

struct Iq1sF32Table {
    alignas(64) float g[2048][8];
    alignas(64) uint64_t g_u8[2048]; // 16 KB L1d-resident unsigned (iq1s_grid + 1) in {0,1,2} for AVX-512 VNNI!
    alignas(64) float g2xxs[256][8];
    alignas(64) float g2xs[512][8];
    alignas(64) uint32_t sign_xor[128][8];
    Iq1sF32Table() {
        for (int i = 0; i < 2048; ++i) {
            const int8_t* p = (const int8_t*)(iq1s_grid + i);
            uint8_t u[8];
            for (int j = 0; j < 8; ++j) {
                g[i][j] = (float)p[j];
                u[j] = (uint8_t)(p[j] + 1);
            }
            std::memcpy(&g_u8[i], u, 8);
        }
        for (int i = 0; i < 256; ++i) {
            const uint8_t* p = (const uint8_t*)(iq2xxs_grid + i);
            for (int j = 0; j < 8; ++j) g2xxs[i][j] = (float)p[j];
        }
        for (int i = 0; i < 512; ++i) {
            const uint8_t* p = (const uint8_t*)(iq2xs_grid + i);
            for (int j = 0; j < 8; ++j) g2xs[i][j] = (float)p[j];
        }
        for (int i = 0; i < 128; ++i) {
            uint8_t s = ksigns_iq2xs[i];
            for (int j = 0; j < 8; ++j) sign_xor[i][j] = (s & kmask_iq2xs[j]) ? 0x80000000u : 0u;
        }
    }
};
static inline const Iq1sF32Table& iq1s_f32_table() {
    static const Iq1sF32Table tbl;
    return tbl;
}

static inline bool dequant_row(const uint8_t* src, uint32_t t, int K, float* dst) {
    switch (t) {
    case GGML_F32:
        std::memcpy(dst, src, (size_t)K * 4);
        return true;
    case GGML_F16: {
        const uint16_t* p = (const uint16_t*)src;
        for (int i = 0; i < K; ++i) dst[i] = fp16_to_f32_fast(p[i]);
        return true;
    }
    case GGML_BF16: {
        const uint16_t* p = (const uint16_t*)src;
        for (int i = 0; i < K; ++i) dst[i] = bf16_to_f32_fast(p[i]);
        return true;
    }
    case GGML_Q5_0: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 22;
            float d = fp16_to_f32_fast(rd_u16(bp));
            uint32_t qh = rd_u32(bp + 2);
            const uint8_t* qs = bp + 6;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                uint8_t xh_0 = (uint8_t)(((qh >> j) << 4) & 0x10u);
                uint8_t xh_1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
                y[j]      = (float)((int32_t)((qs[j] & 0x0Fu) | xh_0) - 16) * d;
                y[j + 16] = (float)((int32_t)((qs[j] >> 4)    | xh_1) - 16) * d;
            }
        }
        return true;
    }
    case GGML_Q8_0: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 34;
            float d = fp16_to_f32_fast(rd_u16(bp));
            const int8_t* qs = (const int8_t*)(bp + 2);
            float* y = dst + b * 32;
            for (int j = 0; j < 32; ++j) y[j] = d * (float)qs[j];
        }
        return true;
    }
    case GGML_IQ4_NL: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 18;
            float d = fp16_to_f32_fast(rd_u16(bp));
            const uint8_t* qs = bp + 2;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                y[j]      = d * (float)kvalues_iq4nl[qs[j] & 0x0F];
                y[j + 16] = d * (float)kvalues_iq4nl[qs[j] >> 4];
            }
        }
        return true;
    }
    case GGML_Q5_K: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 176;
            float d    = fp16_to_f32_fast(rd_u16(bp));
            float dmin = fp16_to_f32_fast(rd_u16(bp + 2));
            const uint8_t* scales = bp + 4;
            const uint8_t* qh = bp + 16;
            const uint8_t* ql = bp + 48;
            float* y = dst + b * 256;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, scales, &sc, &m);
                float d1 = d * sc, m1 = dmin * m;
                get_scale_min_k4(is + 1, scales, &sc, &m);
                float d2 = d * sc, m2 = dmin * m;
                for (int l = 0; l < 32; ++l)
                    y[j + l]      = d1 * (float)((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l)
                    y[j + 32 + l] = d2 * (float)((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - m2;
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
        return true;
    }
    case GGML_Q1_0: {
        int nb = K / 128;
#if defined(__AVX512F__)
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 18;
            float d = fp16_to_f32_fast(rd_u16(bp));
            __m512 vd = _mm512_set1_ps(d), vnd = _mm512_set1_ps(-d);
            const uint8_t* qs = bp + 2;
            float* y = dst + b * 128;
            for (int g = 0; g < 8; ++g)
                _mm512_storeu_ps(y + g * 16, _mm512_mask_blend_ps(rd_u16(qs + g * 2), vnd, vd));
        }
#else
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 18;
            float d = fp16_to_f32_fast(rd_u16(bp));
            float neg_d = -d;
            const uint8_t* qs = bp + 2;
            float* y = dst + b * 128;
            for (int j = 0; j < 128; ++j)
                y[j] = ((qs[j >> 3] >> (j & 7)) & 1) ? d : neg_d;
        }
#endif
        return true;
    }
    case GGML_IQ1_S: {
        int nb = K / 256;
#if defined(__AVX512F__)
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 50;
            float d = fp16_to_f32_fast(rd_u16(bp));
            const uint8_t* qs = bp + 2;
            const uint8_t* qh_bytes = bp + 34;
            float* y = dst + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                uint16_t qh = rd_u16(qh_bytes + ib * 2);
                float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
                __m512 vdl = _mm512_set1_ps(dl);
                __m512 vbias = _mm512_set1_ps(dl * kDeltaSign[qh >> 15]);
                __m128i b01 = _mm_castpd_si128(_mm_loadh_pd(
                    _mm_load_sd((const double*)(iq1s_grid + (qs[0] | (((qh >> 0) & 7u) << 8)))),
                    (const double*)(iq1s_grid + (qs[1] | (((qh >> 3) & 7u) << 8)))));
                __m128i b23 = _mm_castpd_si128(_mm_loadh_pd(
                    _mm_load_sd((const double*)(iq1s_grid + (qs[2] | (((qh >> 6) & 7u) << 8)))),
                    (const double*)(iq1s_grid + (qs[3] | (((qh >> 9) & 7u) << 8)))));
                _mm512_storeu_ps(y + 0,  _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b01)), vdl, vbias));
                _mm512_storeu_ps(y + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b23)), vdl, vbias));
                y += 32; qs += 4;
            }
        }
#elif defined(__AVX2__)
        const auto& tbl = iq1s_f32_table().g;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 50;
            float d = fp16_to_f32_fast(rd_u16(bp));
            const uint8_t* qs = bp + 2;
            const uint8_t* qh_bytes = bp + 34;
            float* y = dst + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                uint16_t qh = rd_u16(qh_bytes + ib * 2);
                float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
                __m256 vdl = _mm256_set1_ps(dl);
                __m256 vbias = _mm256_set1_ps(dl * kDeltaSign[qh >> 15]);
                _mm256_storeu_ps(y + 0,  _mm256_fmadd_ps(_mm256_load_ps(tbl[qs[0] | (((qh >> 0) & 7u) << 8)]), vdl, vbias));
                _mm256_storeu_ps(y + 8,  _mm256_fmadd_ps(_mm256_load_ps(tbl[qs[1] | (((qh >> 3) & 7u) << 8)]), vdl, vbias));
                _mm256_storeu_ps(y + 16, _mm256_fmadd_ps(_mm256_load_ps(tbl[qs[2] | (((qh >> 6) & 7u) << 8)]), vdl, vbias));
                _mm256_storeu_ps(y + 24, _mm256_fmadd_ps(_mm256_load_ps(tbl[qs[3] | (((qh >> 9) & 7u) << 8)]), vdl, vbias));
                y += 32; qs += 4;
            }
        }
#else
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 50;
            float d = fp16_to_f32_fast(rd_u16(bp));
            const uint8_t* qs = bp + 2;
            const uint8_t* qh_bytes = bp + 34;
            float* y = dst + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                uint16_t qh = rd_u16(qh_bytes + ib * 2);
                float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
                float delta = kDeltaSign[qh >> 15];
                for (int l = 0; l < 4; ++l) {
                    uint32_t idx = (uint32_t)qs[l] | (((uint32_t)(qh >> (3 * l)) & 7u) << 8);
                    const int8_t* grid = (const int8_t*)(iq1s_grid + idx);
                    for (int j = 0; j < 8; ++j) y[j] = dl * ((float)grid[j] + delta);
                    y += 8;
                }
                qs += 4;
            }
        }
#endif
        return true;
    }
    case GGML_IQ1_M: {
        constexpr float DELTA = 0.125f;
        int nb = K / 256;
#if defined(__AVX512F__)
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 56;
            const uint8_t* qs = bp; const uint8_t* qh = bp + 32; const uint8_t* sc_bytes = bp + 48;
            uint16_t sc[4] = { rd_u16(sc_bytes), rd_u16(sc_bytes+2), rd_u16(sc_bytes+4), rd_u16(sc_bytes+6) };
            float d = fp16_to_f32_fast((uint16_t)((sc[0]>>12)|((sc[1]>>8)&0x00F0u)|((sc[2]>>4)&0x0F00u)|(sc[3]&0xF000u)));
            float* y = dst + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                float dl1 = d * (float)(2 * ((sc[ib>>1] >> (6*(ib&1) + 0)) & 7) + 1);
                float dl2 = d * (float)(2 * ((sc[ib>>1] >> (6*(ib&1) + 3)) & 7) + 1);
                __m128i b01 = _mm_castpd_si128(_mm_loadh_pd(
                    _mm_load_sd((const double*)(iq1s_grid + (qs[0]|((qh[0]<<8)&0x700u)))),
                    (const double*)(iq1s_grid + (qs[1]|((qh[0]<<4)&0x700u)))));
                __m128i b23 = _mm_castpd_si128(_mm_loadh_pd(
                    _mm_load_sd((const double*)(iq1s_grid + (qs[2]|((qh[1]<<8)&0x700u)))),
                    (const double*)(iq1s_grid + (qs[3]|((qh[1]<<4)&0x700u)))));
                __m512 vb01 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(dl1*((qh[0]&0x08u)?-DELTA:DELTA))),
                                                 _mm256_set1_ps(dl1*((qh[0]&0x80u)?-DELTA:DELTA)), 1);
                __m512 vb23 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(dl2*((qh[1]&0x08u)?-DELTA:DELTA))),
                                                 _mm256_set1_ps(dl2*((qh[1]&0x80u)?-DELTA:DELTA)), 1);
                _mm512_storeu_ps(y + 0,  _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b01)), _mm512_set1_ps(dl1), vb01));
                _mm512_storeu_ps(y + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b23)), _mm512_set1_ps(dl2), vb23));
                y += 32; qs += 4; qh += 2;
            }
        }
#elif defined(__AVX2__)
        const auto& tbl = iq1s_f32_table().g;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 56;
            const uint8_t* qs = bp; const uint8_t* qh = bp + 32; const uint8_t* sc_bytes = bp + 48;
            uint16_t sc[4] = { rd_u16(sc_bytes), rd_u16(sc_bytes+2), rd_u16(sc_bytes+4), rd_u16(sc_bytes+6) };
            float d = fp16_to_f32_fast((uint16_t)((sc[0]>>12)|((sc[1]>>8)&0x00F0u)|((sc[2]>>4)&0x0F00u)|(sc[3]&0xF000u)));
            float* y = dst + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                float dl1 = d * (float)(2 * ((sc[ib>>1] >> (6*(ib&1) + 0)) & 7) + 1);
                float dl2 = d * (float)(2 * ((sc[ib>>1] >> (6*(ib&1) + 3)) & 7) + 1);
                __m256 v1 = _mm256_set1_ps(dl1), v2 = _mm256_set1_ps(dl2);
                _mm256_storeu_ps(y + 0,  _mm256_fmadd_ps(_mm256_load_ps(tbl[qs[0]|((qh[0]<<8)&0x700u)]), v1, _mm256_set1_ps(dl1*((qh[0]&0x08u)?-DELTA:DELTA))));
                _mm256_storeu_ps(y + 8,  _mm256_fmadd_ps(_mm256_load_ps(tbl[qs[1]|((qh[0]<<4)&0x700u)]), v1, _mm256_set1_ps(dl1*((qh[0]&0x80u)?-DELTA:DELTA))));
                _mm256_storeu_ps(y + 16, _mm256_fmadd_ps(_mm256_load_ps(tbl[qs[2]|((qh[1]<<8)&0x700u)]), v2, _mm256_set1_ps(dl2*((qh[1]&0x08u)?-DELTA:DELTA))));
                _mm256_storeu_ps(y + 24, _mm256_fmadd_ps(_mm256_load_ps(tbl[qs[3]|((qh[1]<<4)&0x700u)]), v2, _mm256_set1_ps(dl2*((qh[1]&0x80u)?-DELTA:DELTA))));
                y += 32; qs += 4; qh += 2;
            }
        }
#else
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 56;
            const uint8_t* qs = bp; const uint8_t* qh = bp + 32; const uint8_t* sc_bytes = bp + 48;
            uint16_t sc[4] = { rd_u16(sc_bytes), rd_u16(sc_bytes+2), rd_u16(sc_bytes+4), rd_u16(sc_bytes+6) };
            float d = fp16_to_f32_fast((uint16_t)((sc[0]>>12)|((sc[1]>>8)&0x00F0u)|((sc[2]>>4)&0x0F00u)|(sc[3]&0xF000u)));
            float* y = dst + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                float dl1 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
                float dl2 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
                uint16_t idx[4] = { (uint16_t)(qs[0]|((qh[0]<<8)&0x700u)), (uint16_t)(qs[1]|((qh[0]<<4)&0x700u)),
                                    (uint16_t)(qs[2]|((qh[1]<<8)&0x700u)), (uint16_t)(qs[3]|((qh[1]<<4)&0x700u)) };
                float delta[4] = { (qh[0]&0x08u)?-DELTA:DELTA, (qh[0]&0x80u)?-DELTA:DELTA,
                                   (qh[1]&0x08u)?-DELTA:DELTA, (qh[1]&0x80u)?-DELTA:DELTA };
                for (int l = 0; l < 4; ++l) {
                    const int8_t* grid = (const int8_t*)(iq1s_grid + idx[l]);
                    float dl = (l < 2) ? dl1 : dl2;
                    for (int j = 0; j < 8; ++j) y[j] = dl * ((float)grid[j] + delta[l]);
                    y += 8;
                }
                qs += 4; qh += 2;
            }
        }
#endif
        return true;
    }
    case GGML_IQ2_XXS: {
        int nb = K / 256;
#if defined(__AVX2__)
        const auto& t = iq1s_f32_table();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 66;
            float d = fp16_to_f32_fast(rd_u16(bp)) * 0.25f;
            const uint8_t* qs = bp + 2;
            float* y = dst + b * 256;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t a0 = rd_u32(qs + ib32 * 8), a1 = rd_u32(qs + ib32 * 8 + 4);
                __m256 vdb = _mm256_set1_ps(d * (0.5f + (float)(a1 >> 28)));
                _mm256_storeu_ps(y + 0,  _mm256_mul_ps(vdb, _mm256_xor_ps(_mm256_load_ps(t.g2xxs[(a0>> 0)&0xFFu]), _mm256_load_ps((const float*)t.sign_xor[(a1>> 0)&127u]))));
                _mm256_storeu_ps(y + 8,  _mm256_mul_ps(vdb, _mm256_xor_ps(_mm256_load_ps(t.g2xxs[(a0>> 8)&0xFFu]), _mm256_load_ps((const float*)t.sign_xor[(a1>> 7)&127u]))));
                _mm256_storeu_ps(y + 16, _mm256_mul_ps(vdb, _mm256_xor_ps(_mm256_load_ps(t.g2xxs[(a0>>16)&0xFFu]), _mm256_load_ps((const float*)t.sign_xor[(a1>>14)&127u]))));
                _mm256_storeu_ps(y + 24, _mm256_mul_ps(vdb, _mm256_xor_ps(_mm256_load_ps(t.g2xxs[(a0>>24)&0xFFu]), _mm256_load_ps((const float*)t.sign_xor[(a1>>21)&127u]))));
                y += 32;
            }
        }
#else
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 66;
            float d = fp16_to_f32_fast(rd_u16(bp));
            const uint8_t* qs = bp + 2;
            float* y = dst + b * 256;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux0 = rd_u32(qs + ib32 * 8), aux1 = rd_u32(qs + ib32 * 8 + 4);
                float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + ((aux0 >> (8 * l)) & 0xFFu));
                    uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j) y[j] = db * (float)grid[j] * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    y += 8;
                }
            }
        }
#endif
        return true;
    }
    case GGML_IQ2_XS: {
        int nb = K / 256;
#if defined(__AVX2__)
        const auto& t = iq1s_f32_table();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 74;
            float d = fp16_to_f32_fast(rd_u16(bp)) * 0.25f;
            const uint8_t* qs_bytes = bp + 2; const uint8_t* scales = bp + 66;
            float* y = dst + b * 256;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                __m256 v0 = _mm256_set1_ps(d * (0.5f + (float)(scales[ib32] & 0x0F)));
                __m256 v1 = _mm256_set1_ps(d * (0.5f + (float)(scales[ib32] >> 4)));
                uint16_t q0 = rd_u16(qs_bytes + (ib32*4+0)*2), q1 = rd_u16(qs_bytes + (ib32*4+1)*2);
                uint16_t q2 = rd_u16(qs_bytes + (ib32*4+2)*2), q3 = rd_u16(qs_bytes + (ib32*4+3)*2);
                _mm256_storeu_ps(y + 0,  _mm256_mul_ps(v0, _mm256_xor_ps(_mm256_load_ps(t.g2xs[q0&511u]), _mm256_load_ps((const float*)t.sign_xor[q0>>9]))));
                _mm256_storeu_ps(y + 8,  _mm256_mul_ps(v0, _mm256_xor_ps(_mm256_load_ps(t.g2xs[q1&511u]), _mm256_load_ps((const float*)t.sign_xor[q1>>9]))));
                _mm256_storeu_ps(y + 16, _mm256_mul_ps(v1, _mm256_xor_ps(_mm256_load_ps(t.g2xs[q2&511u]), _mm256_load_ps((const float*)t.sign_xor[q2>>9]))));
                _mm256_storeu_ps(y + 24, _mm256_mul_ps(v1, _mm256_xor_ps(_mm256_load_ps(t.g2xs[q3&511u]), _mm256_load_ps((const float*)t.sign_xor[q3>>9]))));
                y += 32;
            }
        }
#else
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 74;
            float d = fp16_to_f32_fast(rd_u16(bp));
            const uint8_t* qs_bytes = bp + 2; const uint8_t* scales = bp + 66;
            float* y = dst + b * 256;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                float db[2] = { d * (0.5f + (float)(scales[ib32] & 0x0F)) * 0.25f, d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f };
                for (int l = 0; l < 4; ++l) {
                    uint16_t qv = rd_u16(qs_bytes + (4 * ib32 + l) * 2);
                    const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (qv & 511u));
                    uint8_t signs = ksigns_iq2xs[qv >> 9];
                    float dl = db[l >> 1];
                    for (int j = 0; j < 8; ++j) y[j] = dl * (float)grid[j] * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    y += 8;
                }
            }
        }
#endif
        return true;
    }
    case GGML_Q2_K: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 84;
            const uint8_t* scales = bp;      // [16]: low 4b = scale, high 4b = min
            const uint8_t* q      = bp + 16; // [64]: 256 x 2-bit quants
            float d    = fp16_to_f32_fast(rd_u16(bp + 80));
            float dmin = fp16_to_f32_fast(rd_u16(bp + 82));
            float* y = dst + b * 256;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = scales[is++];
                    float dl = d * (float)(sc & 0x0Fu);
                    float ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; ++l) {
                        *y++ = dl * (float)((q[l] >> shift) & 3u) - ml;
                    }
                    sc = scales[is++];
                    dl = d * (float)(sc & 0x0Fu);
                    ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; ++l) {
                        *y++ = dl * (float)((q[l + 16] >> shift) & 3u) - ml;
                    }
                    shift += 2;
                }
                q += 32;
            }
        }
        return true;
    }
    case GGML_Q3_K: {
        constexpr uint32_t kmask1 = 0x03030303u;
        constexpr uint32_t kmask2 = 0x0f0f0f0fu;
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 110;
            const uint8_t* hm = bp;       // [32]: high bit of each 3-bit quant
            const uint8_t* q  = bp + 32;  // [64]: low 2 bits of each 3-bit quant
            uint32_t aux[4];
            std::memcpy(aux, bp + 96, 12);
            uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = ( aux[0]       & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = ( aux[1]       & kmask2) | (((tmp >> 2) & kmask1) << 4);
            const uint8_t* scales = reinterpret_cast<const uint8_t*>(aux);
            float d_all = fp16_to_f32_fast(rd_u16(bp + 108));
            float* y = dst + b * 256;
            int is = 0;
            uint8_t m = 1u;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl = d_all * (float)((int)scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        int qv = (int)((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                        *y++ = dl * (float)qv;
                    }
                    dl = d_all * (float)((int)scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        int qv = (int)((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                        *y++ = dl * (float)qv;
                    }
                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
        return true;
    }
    case GGML_Q4_K: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 144;
            float d    = fp16_to_f32_fast(rd_u16(bp));
            float dmin = fp16_to_f32_fast(rd_u16(bp + 2));
            const uint8_t* scales = bp + 4;
            const uint8_t* q      = bp + 16;
            float* y = dst + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, scales, &sc, &m);
                float d1 = d * (float)sc, m1 = dmin * (float)m;
                get_scale_min_k4(is + 1, scales, &sc, &m);
                float d2 = d * (float)sc, m2 = dmin * (float)m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0x0F) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4)   - m2;
                q += 32; is += 2;
            }
        }
        return true;
    }
    case GGML_Q6_K: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 210;
            const uint8_t* ql = bp;
            const uint8_t* qh = bp + 128;
            const int8_t*  sc = (const int8_t*)(bp + 192);
            float d = fp16_to_f32_fast(rd_u16(bp + 208));
            float* y = dst + b * 256;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l >> 4;
                    int q1 = (int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                    y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                    y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                    y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        }
        return true;
    }
    case GGML_IQ2_S: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 82;
            float d = fp16_to_f32_fast(rd_u16(bp));
            const uint8_t* qs    = bp + 2;
            const uint8_t* signs = bp + 34;
            const uint8_t* qh    = bp + 66;
            const uint8_t* sc    = bp + 74;
            float* y = dst + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                float db[2] = {
                    d * (0.5f + (float)(sc[ib] & 0x0F)) * 0.25f,
                    d * (0.5f + (float)(sc[ib] >> 4))   * 0.25f
                };
                for (int l = 0; l < 4; ++l) {
                    uint32_t gidx = (uint32_t)qs[l] | (((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u);
                    const uint8_t* grid = (const uint8_t*)(iq2s_grid + gidx);
                    uint8_t sg = signs[l];
                    float dl = db[l >> 1];
                    for (int j = 0; j < 8; ++j) {
                        y[j] = dl * (float)grid[j] * ((sg & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 4; signs += 4;
            }
        }
        return true;
    }
    case GGML_IQ3_XXS: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 98;
            float d = fp16_to_f32_fast(rd_u16(bp));
            const uint8_t* qs = bp + 2;
            const uint8_t* scales_and_signs = qs + 64;
            float* y = dst + b * 256;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32 = rd_u32(scales_and_signs + 4 * ib32);
                float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                    const uint8_t* grid1 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 0]);
                    const uint8_t* grid2 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 1]);
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = db * (float)grid1[j] * ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                        y[j + 4] = db * (float)grid2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 8;
            }
        }
        return true;
    }
    case GGML_IQ3_S: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 110;
            float d = fp16_to_f32_fast(rd_u16(bp));
            const uint8_t* qs     = bp + 2;
            const uint8_t* qh     = bp + 66;
            const uint8_t* signs  = bp + 74;
            const uint8_t* scales = bp + 106;
            float* y = dst + b * 256;
            for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                float db1 = d * (float)(1 + 2 * (scales[ib32 / 2] & 0x0F));
                float db2 = d * (float)(1 + 2 * (scales[ib32 / 2] >> 4));
                for (int l = 0; l < 4; ++l) {
                    const uint8_t* grid1 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 0] | (((uint32_t)qh[0] << (8 - 2 * l)) & 256u)));
                    const uint8_t* grid2 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 1] | (((uint32_t)qh[0] << (7 - 2 * l)) & 256u)));
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = db1 * (float)grid1[j] * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                        y[j + 4] = db1 * (float)grid2[j] * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 8; signs += 4;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t* grid1 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 0] | (((uint32_t)qh[1] << (8 - 2 * l)) & 256u)));
                    const uint8_t* grid2 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 1] | (((uint32_t)qh[1] << (7 - 2 * l)) & 256u)));
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = db2 * (float)grid1[j] * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                        y[j + 4] = db2 * (float)grid2[j] * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qh += 2; qs += 8; signs += 4;
            }
        }
        return true;
    }
    case GGML_IQ4_XS: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 136;
            float d = fp16_to_f32_fast(rd_u16(bp));
            uint16_t scales_h = rd_u16(bp + 2);
            const uint8_t* scales_l = bp + 4;
            const uint8_t* qs = bp + 8;
            float* y = dst + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
                float dl = d * (float)(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[j + 0]  = dl * (float)kvalues_iq4nl[qs[j] & 0x0F];
                    y[j + 16] = dl * (float)kvalues_iq4nl[qs[j] >> 4];
                }
                y += 32;
                qs += 16;
            }
        }
        return true;
    }
    case GGML_MXFP4: {
        int nb = K / 32;
#if defined(__AVX512F__)
        const __m512 lut = _mm512_setr_ps(
            0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
            0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f);
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 17;
            __m512 vd = _mm512_set1_ps(e8m0_to_fp32_half(bp[0]));
            __m128i qb = _mm_loadu_si128((const __m128i*)(bp + 1));
            __m512i lo = _mm512_cvtepu8_epi32(_mm_and_si128(qb, mask0f));
            __m512i hi = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qb, 4), mask0f));
            _mm512_storeu_ps(dst + b * 32,      _mm512_mul_ps(vd, _mm512_permutexvar_ps(lo, lut)));
            _mm512_storeu_ps(dst + b * 32 + 16, _mm512_mul_ps(vd, _mm512_permutexvar_ps(hi, lut)));
        }
#else
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 17;
            float d = e8m0_to_fp32_half(bp[0]);
            const uint8_t* qs = bp + 1;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                y[j]      = (float)kvalues_mxfp4[qs[j] & 0x0F] * d;
                y[j + 16] = (float)kvalues_mxfp4[qs[j] >> 4]   * d;
            }
        }
#endif
        return true;
    }
    default:
        return false;
    }
}

// (Iq1sF32Table defined above dequant_row for vectorized dequantization!)

struct VecPrep {
    const float* x = nullptr;
    int K = 0;
    float sum128[64]; // up to K=8192 (zero heap malloc!)
    float sum32[256];
    float sum8[1024];
    alignas(64) int8_t  xq[8192];     // Q8 quantized x (clamped [-127, 127]) for AVX-512 VNNI!
    alignas(64) float   xsc[256];     // per-32-element dequant scale
    alignas(64) int32_t qsum32[256];  // sum of xq[32] per block
    alignas(64) int32_t qsum16[512];  // sum of xq[16] per half-block (for IQ1_M)
    alignas(64) float   qbias32[256]; // precomputed xsc[i] * qsum32[i] (for IQ1_S)
    alignas(64) float   iq1m_b[256][8]; // { sum8[0..3], -qbias16[0], -qbias16[1], 0, 0 }
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    alignas(64) int16_t xq16[8192];   // per-128-element 15-bit [-32767, 32767] for Q1_0 vpdpwssd!
    alignas(64) float   xsc16[64];    // per-128-element dequant scale for xq16
#endif

    void prepare(const float* xp, int k) {
        x = xp; K = k;
        int n32 = (k + 31) >> 5;
        int n128 = (k + 127) >> 7;
#if defined(__AVX512F__)
        const __m512 v127 = _mm512_set1_ps(127.0f);
        const __m512 vm127 = _mm512_set1_ps(-127.0f);
        const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        auto hsum8 = [](__m256 v) {
            __m128 l = _mm256_castps256_ps128(v), h = _mm256_extractf128_ps(v, 1);
            __m128 s = _mm_add_ps(l, h); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
            return _mm_cvtss_f32(s);
        };
        for (int i = 0; i < n32; ++i) {
            const float* p = xp + (i << 5);
            __m512 a0 = _mm512_loadu_ps(p);
            __m512 a1 = _mm512_loadu_ps(p + 16);
            float s0 = hsum8(_mm512_castps512_ps256(a0));
            float s1 = hsum8(_mm512_extractf32x8_ps(a0, 1));
            float s2 = hsum8(_mm512_castps512_ps256(a1));
            float s3 = hsum8(_mm512_extractf32x8_ps(a1, 1));
            sum8[(i << 2) + 0] = s0; sum8[(i << 2) + 1] = s1;
            sum8[(i << 2) + 2] = s2; sum8[(i << 2) + 3] = s3;
            sum32[i] = (s0 + s1) + (s2 + s3);

            __m512 mx = _mm512_max_ps(_mm512_and_ps(a0, vabs), _mm512_and_ps(a1, vabs));
            float amax = _mm512_reduce_max_ps(mx);
            float sc = amax * (1.0f / 127.0f);
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            xsc[i] = sc;
            __m512 vinv = _mm512_set1_ps(inv);
            __m512i q0 = _mm512_cvtps_epi32(_mm512_min_ps(v127, _mm512_max_ps(vm127, _mm512_mul_ps(a0, vinv))));
            __m512i q1 = _mm512_cvtps_epi32(_mm512_min_ps(v127, _mm512_max_ps(vm127, _mm512_mul_ps(a1, vinv))));
            int32_t qs0 = _mm512_reduce_add_epi32(q0);
            int32_t qs1 = _mm512_reduce_add_epi32(q1);
            qsum16[(i << 1) + 0] = qs0;
            qsum16[(i << 1) + 1] = qs1;
            qsum32[i] = qs0 + qs1;
            qbias32[i] = sc * (float)(qs0 + qs1);
            iq1m_b[i][0] = s0; iq1m_b[i][1] = s1; iq1m_b[i][2] = s2; iq1m_b[i][3] = s3;
            iq1m_b[i][4] = -sc * (float)qs0; iq1m_b[i][5] = -sc * (float)qs1;
            iq1m_b[i][6] = 0.0f; iq1m_b[i][7] = 0.0f;
            __m128i b0 = _mm512_cvtepi32_epi8(q0);
            __m128i b1 = _mm512_cvtepi32_epi8(q1);
            _mm256_store_si256((__m256i*)(xq + (i << 5)), _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1));
        }
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        const __m512 v32k = _mm512_set1_ps(32767.0f), vm32k = _mm512_set1_ps(-32767.0f);
        for (int b = 0; b < n128; ++b) {
            const float* p = xp + (b << 7);
            __m512 a0 = _mm512_loadu_ps(p + 0),  a1 = _mm512_loadu_ps(p + 16);
            __m512 a2 = _mm512_loadu_ps(p + 32), a3 = _mm512_loadu_ps(p + 48);
            __m512 a4 = _mm512_loadu_ps(p + 64), a5 = _mm512_loadu_ps(p + 80);
            __m512 a6 = _mm512_loadu_ps(p + 96), a7 = _mm512_loadu_ps(p + 112);
            __m512 m0 = _mm512_max_ps(_mm512_and_ps(a0, vabs), _mm512_and_ps(a1, vabs));
            __m512 m1 = _mm512_max_ps(_mm512_and_ps(a2, vabs), _mm512_and_ps(a3, vabs));
            __m512 m2 = _mm512_max_ps(_mm512_and_ps(a4, vabs), _mm512_and_ps(a5, vabs));
            __m512 m3 = _mm512_max_ps(_mm512_and_ps(a6, vabs), _mm512_and_ps(a7, vabs));
            float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3)));
            xsc16[b] = amax * (1.0f / 32767.0f);
            __m512 vinv = _mm512_set1_ps((amax > 0.0f) ? (32767.0f / amax) : 0.0f);
            auto pack32 = [&](__m512 u, __m512 v, int off) {
                __m256i q0 = _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_min_ps(v32k, _mm512_max_ps(vm32k, _mm512_mul_ps(u, vinv)))));
                __m256i q1 = _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_min_ps(v32k, _mm512_max_ps(vm32k, _mm512_mul_ps(v, vinv)))));
                _mm512_store_si512((__m512i*)(xq16 + (b << 7) + off), _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1));
            };
            pack32(a0, a1, 0); pack32(a2, a3, 32); pack32(a4, a5, 64); pack32(a6, a7, 96);
        }
#endif
#else
        int n8 = (k + 7) >> 3;
        for (int i = 0; i < n8; ++i) {
            const float* p = xp + (i << 3);
            sum8[i] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        }
        for (int i = 0; i < n32; ++i) {
            const float* s = sum8 + (i << 2);
            sum32[i] = (s[0] + s[1]) + (s[2] + s[3]);
            const float* p = xp + (i << 5);
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = std::fabs(p[j]);
                if (a > amax) amax = a;
            }
            float sc = amax / 127.0f;
            float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
            xsc[i] = sc;
            int8_t* q = xq + (i << 5);
            int32_t s0 = 0, s1 = 0;
            for (int j = 0; j < 16; ++j) {
                int v = (int)std::lrintf(p[j] * inv);
                if (v > 127) v = 127; else if (v < -127) v = -127;
                q[j] = (int8_t)v; s0 += v;
            }
            for (int j = 16; j < 32; ++j) {
                int v = (int)std::lrintf(p[j] * inv);
                if (v > 127) v = 127; else if (v < -127) v = -127;
                q[j] = (int8_t)v; s1 += v;
            }
            qsum16[i * 2 + 0] = s0;
            qsum16[i * 2 + 1] = s1;
            qsum32[i] = s0 + s1;
            qbias32[i] = sc * (float)(s0 + s1);
            iq1m_b[i][0] = s[0]; iq1m_b[i][1] = s[1]; iq1m_b[i][2] = s[2]; iq1m_b[i][3] = s[3];
            iq1m_b[i][4] = -sc * (float)s0; iq1m_b[i][5] = -sc * (float)s1;
            iq1m_b[i][6] = 0.0f; iq1m_b[i][7] = 0.0f;
        }
#endif
        for (int i = 0; i < n128; ++i) {
            const float* s = sum32 + (i << 2);
            sum128[i] = (s[0] + s[1]) + (s[2] + s[3]);
        }
    }
};

// ============================================================================
// Ultra-Fast AVX-512 / AVX2 Fused Quantized Dot Products (0% FP32 weight expansion!)
// ============================================================================
static inline float dot_q1_0(const uint8_t* src, const VecPrep& vp) {
    int nb = vp.K >> 7;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const int16_t* xq = vp.xq16;
    const float* xsc = vp.xsc16;
    __m512 racc = _mm512_setzero_ps();
    const __m512i vp1 = _mm512_set1_epi16(1), vm1 = _mm512_set1_epi16(-1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 18;
        if (b + 2 < nb) _mm_prefetch((const char*)(bp + 36), _MM_HINT_T0);
        float d = fp16_to_f32_fast(rd_u16(bp)) * xsc[b];
        uint64_t ml = rd_u64(bp + 2), mh = rd_u64(bp + 10);
        const int16_t* xb = xq + (b << 7);
        __m512i a = _mm512_madd_epi16(_mm512_mask_blend_epi16((__mmask32)ml, vm1, vp1), _mm512_load_si512((const __m512i*)(xb + 0)));
        __m512i c = _mm512_madd_epi16(_mm512_mask_blend_epi16((__mmask32)(ml >> 32), vm1, vp1), _mm512_load_si512((const __m512i*)(xb + 32)));
        a = _mm512_dpwssd_epi32(a, _mm512_mask_blend_epi16((__mmask32)mh, vm1, vp1), _mm512_load_si512((const __m512i*)(xb + 64)));
        c = _mm512_dpwssd_epi32(c, _mm512_mask_blend_epi16((__mmask32)(mh >> 32), vm1, vp1), _mm512_load_si512((const __m512i*)(xb + 96)));
        racc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(_mm512_add_epi32(a, c)), racc);
    }
    return _mm512_reduce_add_ps(racc);
#elif defined(__AVX512F__)
    const float* x = vp.x;
    const float* s128 = vp.sum128;
    __m512 row_acc0 = _mm512_setzero_ps();
    __m512 row_acc1 = _mm512_setzero_ps();
    float bias_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 18;
        if (b + 2 < nb) _mm_prefetch((const char*)(bp + 36), _MM_HINT_T0);
        float d = fp16_to_f32_fast(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        const float* xb = x + (b << 7);
        __m512 acc0 = _mm512_maskz_loadu_ps(rd_u16(qs + 0),  xb + 0);
        __m512 acc1 = _mm512_maskz_loadu_ps(rd_u16(qs + 2),  xb + 16);
        acc0 = _mm512_mask_add_ps(acc0, rd_u16(qs + 4),  acc0, _mm512_loadu_ps(xb + 32));
        acc1 = _mm512_mask_add_ps(acc1, rd_u16(qs + 6),  acc1, _mm512_loadu_ps(xb + 48));
        acc0 = _mm512_mask_add_ps(acc0, rd_u16(qs + 8),  acc0, _mm512_loadu_ps(xb + 64));
        acc1 = _mm512_mask_add_ps(acc1, rd_u16(qs + 10), acc1, _mm512_loadu_ps(xb + 80));
        acc0 = _mm512_mask_add_ps(acc0, rd_u16(qs + 12), acc0, _mm512_loadu_ps(xb + 96));
        acc1 = _mm512_mask_add_ps(acc1, rd_u16(qs + 14), acc1, _mm512_loadu_ps(xb + 112));
        __m512 vd2 = _mm512_set1_ps(2.0f * d);
        row_acc0 = _mm512_fmadd_ps(vd2, acc0, row_acc0);
        row_acc1 = _mm512_fmadd_ps(vd2, acc1, row_acc1);
        bias_acc -= d * s128[b];
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(row_acc0, row_acc1)) + bias_acc;
#else
    const float* x = vp.x;
    const float* s128 = vp.sum128;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 18;
        float d = fp16_to_f32_fast(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        const float* xb = x + (b << 7);
        float sum_pos = 0.0f;
        for (int by = 0; by < 16; ++by) {
            uint8_t bits = qs[by];
            const float* xp = xb + (by << 3);
            if (bits & 0x01) sum_pos += xp[0];
            if (bits & 0x02) sum_pos += xp[1];
            if (bits & 0x04) sum_pos += xp[2];
            if (bits & 0x08) sum_pos += xp[3];
            if (bits & 0x10) sum_pos += xp[4];
            if (bits & 0x20) sum_pos += xp[5];
            if (bits & 0x40) sum_pos += xp[6];
            if (bits & 0x80) sum_pos += xp[7];
        }
        total += d * (2.0f * sum_pos - s128[b]);
    }
    return total;
#endif
}

static inline float dot_iq1_s(const uint8_t* src, const VecPrep& vp) {
    const float* x = vp.x;
    const float* s32 = vp.sum32;
    int nb = vp.K >> 8;
#if defined(__AVX512F__)
    __m512 row_acc0 = _mm512_setzero_ps();
    __m512 row_acc1 = _mm512_setzero_ps();
    float delta_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 50;
        if (b + 1 < nb) _mm_prefetch((const char*)(bp + 50), _MM_HINT_T0);
        float d = fp16_to_f32_fast(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        const uint8_t* qh_bytes = bp + 34;
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            uint16_t qh = rd_u16(qh_bytes + ib * 2);
            float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
            float delta = kDeltaSign[qh >> 15];
            uint64_t g0 = iq1s_grid[qs[0] | (((qh >> 0) & 7u) << 8)];
            uint64_t g1 = iq1s_grid[qs[1] | (((qh >> 3) & 7u) << 8)];
            uint64_t g2 = iq1s_grid[qs[2] | (((qh >> 6) & 7u) << 8)];
            uint64_t g3 = iq1s_grid[qs[3] | (((qh >> 9) & 7u) << 8)];
            __m128i b01 = _mm_set_epi64x((long long)g1, (long long)g0);
            __m128i b23 = _mm_set_epi64x((long long)g3, (long long)g2);
            __m512 f01 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b01));
            __m512 f23 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b23));
            const float* xi = xb + (ib << 5);
            __m512 vdl = _mm512_set1_ps(dl);
            row_acc0 = _mm512_fmadd_ps(vdl, _mm512_mul_ps(f01, _mm512_loadu_ps(xi)),      row_acc0);
            row_acc1 = _mm512_fmadd_ps(vdl, _mm512_mul_ps(f23, _mm512_loadu_ps(xi + 16)), row_acc1);
            delta_acc += dl * delta * s32[b * 8 + ib];
            qs += 4;
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(row_acc0, row_acc1)) + delta_acc;
#else
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 50;
        float d = fp16_to_f32_fast(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        const uint8_t* qh_bytes = bp + 34;
        const float* xb = x + (b << 8);
        float blk_acc = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            uint16_t qh = rd_u16(qh_bytes + ib * 2);
            float sc = (float)(2 * ((qh >> 12) & 7) + 1);
            float delta = kDeltaSign[qh >> 15];
            float sub = delta * s32[b * 8 + ib];
            const float* xi = xb + (ib << 5);
            for (int l = 0; l < 4; ++l) {
                const int8_t* g = (const int8_t*)(iq1s_grid + (qs[l] | (((qh >> (3 * l)) & 7u) << 8)));
                const float* xl = xi + (l << 3);
                for (int j = 0; j < 8; ++j) sub += (float)g[j] * xl[j];
            }
            blk_acc += sc * sub;
            qs += 4;
        }
        total += d * blk_acc;
    }
    return total;
#endif
}

static inline float dot_iq1_m(const uint8_t* src, const VecPrep& vp) {
    const float* x = vp.x;
#if defined(__AVX512F__)
    const float* s8 = vp.sum8;
    int nb = vp.K >> 8;
    __m512 row_acc0 = _mm512_setzero_ps();
    __m512 row_acc1 = _mm512_setzero_ps();
    float delta_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 56;
        const uint8_t* qs = bp;
        const uint8_t* qh = bp + 32;
        const uint8_t* sc_bytes = bp + 48;
        uint16_t sc[4] = { rd_u16(sc_bytes), rd_u16(sc_bytes + 2), rd_u16(sc_bytes + 4), rd_u16(sc_bytes + 6) };
        uint16_t u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        float d = fp16_to_f32_fast(u16);
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            float dl1 = d * (float)(2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 0)) & 7) + 1);
            float dl2 = d * (float)(2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 3)) & 7) + 1);
            uint64_t g0 = iq1s_grid[qs[0] | ((qh[0] << 8) & 0x700u)];
            uint64_t g1 = iq1s_grid[qs[1] | ((qh[0] << 4) & 0x700u)];
            uint64_t g2 = iq1s_grid[qs[2] | ((qh[1] << 8) & 0x700u)];
            uint64_t g3 = iq1s_grid[qs[3] | ((qh[1] << 4) & 0x700u)];
            float d0 = kDeltaSign[(qh[0] >> 3) & 1u];
            float d1 = kDeltaSign[qh[0] >> 7];
            float d2 = kDeltaSign[(qh[1] >> 3) & 1u];
            float d3 = kDeltaSign[qh[1] >> 7];
            __m512 f01 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_set_epi64x((long long)g1, (long long)g0)));
            __m512 f23 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_set_epi64x((long long)g3, (long long)g2)));
            const float* xi = xb + (ib << 5);
            int s8i = b * 32 + ib * 4;
            row_acc0 = _mm512_fmadd_ps(_mm512_set1_ps(dl1), _mm512_mul_ps(f01, _mm512_loadu_ps(xi)),      row_acc0);
            row_acc1 = _mm512_fmadd_ps(_mm512_set1_ps(dl2), _mm512_mul_ps(f23, _mm512_loadu_ps(xi + 16)), row_acc1);
            delta_acc += dl1 * (d0 * s8[s8i + 0] + d1 * s8[s8i + 1]) + dl2 * (d2 * s8[s8i + 2] + d3 * s8[s8i + 3]);
            qs += 4; qh += 2;
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(row_acc0, row_acc1)) + delta_acc;
#else
    float total = 0.0f;
    std::vector<float> tmp(vp.K);
    dequant_row(src, GGML_IQ1_M, vp.K, tmp.data());
    for (int i = 0; i < vp.K; ++i) total += tmp[i] * x[i];
    return total;
#endif
}

static inline float dot_iq2_xxs(const uint8_t* src, const VecPrep& vp) {
    const float* x = vp.x;
#if defined(__AVX512F__)
    int nb = vp.K >> 8;
    __m512 row_acc0 = _mm512_setzero_ps();
    __m512 row_acc1 = _mm512_setzero_ps();
    const __m512 zero = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 66;
        float d = fp16_to_f32_fast(rd_u16(bp)) * 0.25f;
        const uint8_t* qs = bp + 2;
        const float* xb = x + (b << 8);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux0 = rd_u32(qs + ib32 * 8);
            uint32_t aux1 = rd_u32(qs + ib32 * 8 + 4);
            __m512 vdb = _mm512_set1_ps(d * (0.5f + (float)(aux1 >> 28)));
            uint64_t g0 = iq2xxs_grid[(aux0 >> 0)  & 0xFFu];
            uint64_t g1 = iq2xxs_grid[(aux0 >> 8)  & 0xFFu];
            uint64_t g2 = iq2xxs_grid[(aux0 >> 16) & 0xFFu];
            uint64_t g3 = iq2xxs_grid[(aux0 >> 24) & 0xFFu];
            uint32_t s0 = ksigns_iq2xs[(aux1 >> 0)  & 127u];
            uint32_t s1 = ksigns_iq2xs[(aux1 >> 7)  & 127u];
            uint32_t s2 = ksigns_iq2xs[(aux1 >> 14) & 127u];
            uint32_t s3 = ksigns_iq2xs[(aux1 >> 21) & 127u];
            __mmask16 m01 = (__mmask16)(s0 | (s1 << 8));
            __mmask16 m23 = (__mmask16)(s2 | (s3 << 8));
            __m512 f01 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x((long long)g1, (long long)g0)));
            __m512 f23 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x((long long)g3, (long long)g2)));
            f01 = _mm512_mask_sub_ps(f01, m01, zero, f01);
            f23 = _mm512_mask_sub_ps(f23, m23, zero, f23);
            const float* xi = xb + (ib32 << 5);
            row_acc0 = _mm512_fmadd_ps(vdb, _mm512_mul_ps(f01, _mm512_loadu_ps(xi)),      row_acc0);
            row_acc1 = _mm512_fmadd_ps(vdb, _mm512_mul_ps(f23, _mm512_loadu_ps(xi + 16)), row_acc1);
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(row_acc0, row_acc1));
#else
    float total = 0.0f;
    std::vector<float> tmp(vp.K);
    dequant_row(src, GGML_IQ2_XXS, vp.K, tmp.data());
    for (int i = 0; i < vp.K; ++i) total += tmp[i] * x[i];
    return total;
#endif
}

static inline float dot_iq2_xs(const uint8_t* src, const VecPrep& vp) {
    const float* x = vp.x;
#if defined(__AVX512F__)
    int nb = vp.K >> 8;
    __m512 row_acc0 = _mm512_setzero_ps();
    __m512 row_acc1 = _mm512_setzero_ps();
    const __m512 zero = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 74;
        float d = fp16_to_f32_fast(rd_u16(bp)) * 0.25f;
        const uint8_t* qs_bytes = bp + 2;
        const uint8_t* scales = bp + 66;
        const float* xb = x + (b << 8);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            __m512 vdb0 = _mm512_set1_ps(d * (0.5f + (float)(scales[ib32] & 0x0F)));
            __m512 vdb1 = _mm512_set1_ps(d * (0.5f + (float)(scales[ib32] >> 4)));
            uint16_t q0 = rd_u16(qs_bytes + (ib32 * 4 + 0) * 2);
            uint16_t q1 = rd_u16(qs_bytes + (ib32 * 4 + 1) * 2);
            uint16_t q2 = rd_u16(qs_bytes + (ib32 * 4 + 2) * 2);
            uint16_t q3 = rd_u16(qs_bytes + (ib32 * 4 + 3) * 2);
            uint64_t g0 = iq2xs_grid[q0 & 511u], g1 = iq2xs_grid[q1 & 511u];
            uint64_t g2 = iq2xs_grid[q2 & 511u], g3 = iq2xs_grid[q3 & 511u];
            __mmask16 m01 = (__mmask16)((uint32_t)ksigns_iq2xs[q0 >> 9] | ((uint32_t)ksigns_iq2xs[q1 >> 9] << 8));
            __mmask16 m23 = (__mmask16)((uint32_t)ksigns_iq2xs[q2 >> 9] | ((uint32_t)ksigns_iq2xs[q3 >> 9] << 8));
            __m512 f01 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x((long long)g1, (long long)g0)));
            __m512 f23 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_set_epi64x((long long)g3, (long long)g2)));
            f01 = _mm512_mask_sub_ps(f01, m01, zero, f01);
            f23 = _mm512_mask_sub_ps(f23, m23, zero, f23);
            const float* xi = xb + (ib32 << 5);
            row_acc0 = _mm512_fmadd_ps(vdb0, _mm512_mul_ps(f01, _mm512_loadu_ps(xi)),      row_acc0);
            row_acc1 = _mm512_fmadd_ps(vdb1, _mm512_mul_ps(f23, _mm512_loadu_ps(xi + 16)), row_acc1);
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(row_acc0, row_acc1));
#else
    float total = 0.0f;
    std::vector<float> tmp(vp.K);
    dequant_row(src, GGML_IQ2_XS, vp.K, tmp.data());
    for (int i = 0; i < vp.K; ++i) total += tmp[i] * x[i];
    return total;
#endif
}

static inline float dot_q5_k(const uint8_t* src, const float* x, int K) {
    float total = 0.0f;
#if defined(__AVX512F__)
    int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 176;
        float d    = fp16_to_f32_fast(rd_u16(bp));
        float dmin = fp16_to_f32_fast(rd_u16(bp + 2));
        const uint8_t* scales = bp + 4;
        const uint8_t* qh = bp + 16;
        const uint8_t* ql = bp + 48;
        const float* xb = x + (b << 8);
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        __m128i mask0f = _mm_set1_epi8(0x0F);
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            float d2 = d * sc, m2 = dmin * m;
            const __m128i v_u1 = _mm_set1_epi8((char)u1);
            const __m128i v_u2 = _mm_set1_epi8((char)u2);
            const __m128i v_16 = _mm_set1_epi8(16);
            const __m128i v_z  = _mm_setzero_si128();
            __m512 a1 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), s2 = _mm512_setzero_ps();
            for (int half = 0; half < 2; ++half) {
                __m128i vql = _mm_loadu_si128((const __m128i*)(ql + half * 16));
                __m128i vqh = _mm_loadu_si128((const __m128i*)(qh + half * 16));
                __m128i lo = _mm_and_si128(vql, mask0f);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(vql, 4), mask0f);
                __m128i h1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(vqh, v_u1), v_z), v_16);
                __m128i h2 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(vqh, v_u2), v_z), v_16);
                __m512 fq1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_add_epi8(lo, h1)));
                __m512 fq2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_add_epi8(hi, h2)));
                __m512 xv1 = _mm512_loadu_ps(xb + j + half * 16);
                __m512 xv2 = _mm512_loadu_ps(xb + j + 32 + half * 16);
                a1 = _mm512_fmadd_ps(fq1, xv1, a1); s1 = _mm512_add_ps(s1, xv1);
                a2 = _mm512_fmadd_ps(fq2, xv2, a2); s2 = _mm512_add_ps(s2, xv2);
            }
            total += d1 * _mm512_reduce_add_ps(a1) - m1 * _mm512_reduce_add_ps(s1)
                   + d2 * _mm512_reduce_add_ps(a2) - m2 * _mm512_reduce_add_ps(s2);
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
#else
    std::vector<float> tmp(K);
    dequant_row(src, GGML_Q5_K, K, tmp.data());
    for (int i = 0; i < K; ++i) total += tmp[i] * x[i];
#endif
    return total;
}

static inline float dot_q8_0(const uint8_t* src, const float* x, int K) {
    int nb = K >> 5;
    float total = 0.0f;
#if defined(__AVX512F__)
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 34;
        float d = fp16_to_f32_fast(rd_u16(bp));
        const float* xb = x + (b << 5);
        __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(bp + 2))));
        __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(bp + 18))));
        __m512 acc = _mm512_fmadd_ps(f0, _mm512_loadu_ps(xb), _mm512_mul_ps(f1, _mm512_loadu_ps(xb + 16)));
        total += d * _mm512_reduce_add_ps(acc);
    }
#else
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 34;
        float d = fp16_to_f32_fast(rd_u16(bp));
        const int8_t* qs = (const int8_t*)(bp + 2);
        const float* xb = x + (b << 5);
        float s = 0.0f;
        for (int j = 0; j < 32; ++j) s += (float)qs[j] * xb[j];
        total += d * s;
    }
#endif
    return total;
}

static inline float dot_bf16(const uint8_t* src, const float* x, int K) {
    const uint16_t* p = (const uint16_t*)src;
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= K; i += 32) {
        __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(p + i))), 16));
        __m512 w1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(p + i + 16))), 16));
        acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + i), acc0);
        acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + i + 16), acc1);
    }
    float total = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < K; ++i) total += bf16_to_f32_fast(p[i]) * x[i];
    return total;
#else
    float total = 0.0f;
    for (int i = 0; i < K; ++i) total += bf16_to_f32_fast(p[i]) * x[i];
    return total;
#endif
}

static inline float dot_f32(const uint8_t* src, const float* x, int K) {
    const float* w = (const float*)src;
#if defined(__AVX512F__)
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= K; i += 32) {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i),      _mm512_loadu_ps(x + i),      a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i + 16), _mm512_loadu_ps(x + i + 16), a1);
    }
    float total = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    for (; i < K; ++i) total += w[i] * x[i];
    return total;
#else
    float total = 0.0f;
    for (int i = 0; i < K; ++i) total += w[i] * x[i];
    return total;
#endif
}

#if defined(__AVX512F__)
// Direct L1d -> XMM table loads (zero GPR->XMM domain crossings!)
static inline __m256i load4_u64_tbl(const uint64_t* tbl, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
    __m128d lo = _mm_loadh_pd(_mm_load_sd((const double*)(tbl + i0)), (const double*)(tbl + i1));
    __m128d hi = _mm_loadh_pd(_mm_load_sd((const double*)(tbl + i2)), (const double*)(tbl + i3));
    return _mm256_castpd_si256(_mm256_insertf128_pd(_mm256_castpd128_pd256(lo), hi, 1));
}
static inline float hsum8_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

// Fused 2-row AVX-512 VNNI INT16 vpdpwssd (15-bit per-128, ~5e-5 rel_err, 2.0x faster!) / FP32 Q1_0
static inline void dot2_q1_0(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const int16_t* xq = vp.xq16;
    const float* xsc = vp.xsc16;
    int nb = vp.K >> 7;
    __m512 r0 = _mm512_setzero_ps(), r1 = _mm512_setzero_ps();
    const __m512i vp1 = _mm512_set1_epi16(1), vm1 = _mm512_set1_epi16(-1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 18;
        const uint8_t* p1 = s1 + (size_t)b * 18;
        if (b + 2 < nb) {
            _mm_prefetch((const char*)(p0 + 36), _MM_HINT_T0);
            _mm_prefetch((const char*)(p1 + 36), _MM_HINT_T0);
        }
        float xs = xsc[b];
        float d0 = fp16_to_f32_fast(rd_u16(p0)) * xs;
        float d1 = fp16_to_f32_fast(rd_u16(p1)) * xs;
        uint64_t m0l = rd_u64(p0 + 2), m0h = rd_u64(p0 + 10);
        uint64_t m1l = rd_u64(p1 + 2), m1h = rd_u64(p1 + 10);
        const int16_t* xb = xq + (b << 7);
        __m512i x0 = _mm512_load_si512((const __m512i*)(xb + 0));
        __m512i x1 = _mm512_load_si512((const __m512i*)(xb + 32));
        __m512i x2 = _mm512_load_si512((const __m512i*)(xb + 64));
        __m512i x3 = _mm512_load_si512((const __m512i*)(xb + 96));

        __m512i a0 = _mm512_madd_epi16(_mm512_mask_blend_epi16((__mmask32)m0l, vm1, vp1), x0);
        __m512i c0 = _mm512_madd_epi16(_mm512_mask_blend_epi16((__mmask32)(m0l >> 32), vm1, vp1), x1);
        a0 = _mm512_dpwssd_epi32(a0, _mm512_mask_blend_epi16((__mmask32)m0h, vm1, vp1), x2);
        c0 = _mm512_dpwssd_epi32(c0, _mm512_mask_blend_epi16((__mmask32)(m0h >> 32), vm1, vp1), x3);
        r0 = _mm512_fmadd_ps(_mm512_set1_ps(d0), _mm512_cvtepi32_ps(_mm512_add_epi32(a0, c0)), r0);

        __m512i a1 = _mm512_madd_epi16(_mm512_mask_blend_epi16((__mmask32)m1l, vm1, vp1), x0);
        __m512i c1 = _mm512_madd_epi16(_mm512_mask_blend_epi16((__mmask32)(m1l >> 32), vm1, vp1), x1);
        a1 = _mm512_dpwssd_epi32(a1, _mm512_mask_blend_epi16((__mmask32)m1h, vm1, vp1), x2);
        c1 = _mm512_dpwssd_epi32(c1, _mm512_mask_blend_epi16((__mmask32)(m1h >> 32), vm1, vp1), x3);
        r1 = _mm512_fmadd_ps(_mm512_set1_ps(d1), _mm512_cvtepi32_ps(_mm512_add_epi32(a1, c1)), r1);
    }
    out0 = _mm512_reduce_add_ps(r0);
    out1 = _mm512_reduce_add_ps(r1);
#elif defined(__AVX512F__)
    const float* x = vp.x;
    const float* s128 = vp.sum128;
    int nb = vp.K >> 7;
    __m512 r0a = _mm512_setzero_ps(), r0b = _mm512_setzero_ps();
    __m512 r1a = _mm512_setzero_ps(), r1b = _mm512_setzero_ps();
    float b0 = 0.0f, b1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 18;
        const uint8_t* p1 = s1 + (size_t)b * 18;
        if (b + 2 < nb) {
            _mm_prefetch((const char*)(p0 + 36), _MM_HINT_T0);
            _mm_prefetch((const char*)(p1 + 36), _MM_HINT_T0);
        }
        float d0 = fp16_to_f32_fast(rd_u16(p0));
        float d1 = fp16_to_f32_fast(rd_u16(p1));
        uint64_t m0l = rd_u64(p0 + 2), m0h = rd_u64(p0 + 10);
        uint64_t m1l = rd_u64(p1 + 2), m1h = rd_u64(p1 + 10);
        const float* xb = x + (b << 7);
        __m512 x0 = _mm512_loadu_ps(xb + 0),   x1 = _mm512_loadu_ps(xb + 16);
        __m512 x2 = _mm512_loadu_ps(xb + 32),  x3 = _mm512_loadu_ps(xb + 48);
        __m512 x4 = _mm512_loadu_ps(xb + 64),  x5 = _mm512_loadu_ps(xb + 80);
        __m512 x6 = _mm512_loadu_ps(xb + 96),  x7 = _mm512_loadu_ps(xb + 112);

        __m512 a0 = _mm512_maskz_mov_ps((__mmask16)(m0l),       x0);
        __m512 c0 = _mm512_maskz_mov_ps((__mmask16)(m0l >> 16), x1);
        a0 = _mm512_mask_add_ps(a0, (__mmask16)(m0l >> 32), a0, x2);
        c0 = _mm512_mask_add_ps(c0, (__mmask16)(m0l >> 48), c0, x3);
        a0 = _mm512_mask_add_ps(a0, (__mmask16)(m0h),       a0, x4);
        c0 = _mm512_mask_add_ps(c0, (__mmask16)(m0h >> 16), c0, x5);
        a0 = _mm512_mask_add_ps(a0, (__mmask16)(m0h >> 32), a0, x6);
        c0 = _mm512_mask_add_ps(c0, (__mmask16)(m0h >> 48), c0, x7);
        __m512 vd0 = _mm512_set1_ps(d0);
        r0a = _mm512_fmadd_ps(vd0, a0, r0a);
        r0b = _mm512_fmadd_ps(vd0, c0, r0b);
        b0 -= d0 * s128[b];

        __m512 a1 = _mm512_maskz_mov_ps((__mmask16)(m1l),       x0);
        __m512 c1 = _mm512_maskz_mov_ps((__mmask16)(m1l >> 16), x1);
        a1 = _mm512_mask_add_ps(a1, (__mmask16)(m1l >> 32), a1, x2);
        c1 = _mm512_mask_add_ps(c1, (__mmask16)(m1l >> 48), c1, x3);
        a1 = _mm512_mask_add_ps(a1, (__mmask16)(m1h),       a1, x4);
        c1 = _mm512_mask_add_ps(c1, (__mmask16)(m1h >> 16), c1, x5);
        a1 = _mm512_mask_add_ps(a1, (__mmask16)(m1h >> 32), a1, x6);
        c1 = _mm512_mask_add_ps(c1, (__mmask16)(m1h >> 48), c1, x7);
        __m512 vd1 = _mm512_set1_ps(d1);
        r1a = _mm512_fmadd_ps(vd1, a1, r1a);
        r1b = _mm512_fmadd_ps(vd1, c1, r1b);
        b1 -= d1 * s128[b];
    }
    out0 = 2.0f * _mm512_reduce_add_ps(_mm512_add_ps(r0a, r0b)) + b0;
    out1 = 2.0f * _mm512_reduce_add_ps(_mm512_add_ps(r1a, r1b)) + b1;
#else
    out0 = dot_q1_0(s0, vp);
    out1 = dot_q1_0(s1, vp);
#endif
}

// Fused 2-row AVX-512 VNNI (branchless kDeltaSign + precomputed qbias32 + direct L1d->XMM loads!) / AVX2 IQ1_S
static inline void dot2_iq1_s(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const uint64_t* gu = iq1s_f32_table().g_u8;
    const int8_t* xq = vp.xq;
    const float* xsc = vp.xsc;
    const float* s32 = vp.sum32;
    const float* qb32 = vp.qbias32;
    int nb = vp.K >> 8;
    __m512 racc = _mm512_setzero_ps();
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vperm2 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    float da0 = 0.0f, da1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 50;
        const uint8_t* p1 = s1 + (size_t)b * 50;
        if (b + 1 < nb) {
            _mm_prefetch((const char*)(p0 + 50), _MM_HINT_T0);
            _mm_prefetch((const char*)(p1 + 50), _MM_HINT_T0);
        }
        float d0 = fp16_to_f32_fast(rd_u16(p0));
        float d1 = fp16_to_f32_fast(rd_u16(p1));
        const uint8_t* qs0 = p0 + 2; const uint8_t* qh0 = p0 + 34;
        const uint8_t* qs1 = p1 + 2; const uint8_t* qh1 = p1 + 34;
        __m512 bacc = _mm512_setzero_ps();
        float bd0 = 0.0f, bd1 = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            __m256i x256 = _mm256_load_si256((const __m256i*)(xq + (b32 << 5)));
            __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
            float xs = xsc[b32];
            float qbias = qb32[b32];
            float sx = s32[b32];

            uint16_t h0 = rd_u16(qh0 + ib * 2);
            uint16_t h1 = rd_u16(qh1 + ib * 2);
            float sc0 = (float)(2 * ((h0 >> 12) & 7) + 1);
            float sc1 = (float)(2 * ((h1 >> 12) & 7) + 1);
            __m256i g0 = load4_u64_tbl(gu, qs0[0] | (((h0 >> 0) & 7u) << 8), qs0[1] | (((h0 >> 3) & 7u) << 8),
                                           qs0[2] | (((h0 >> 6) & 7u) << 8), qs0[3] | (((h0 >> 9) & 7u) << 8));
            __m256i g1 = load4_u64_tbl(gu, qs1[0] | (((h1 >> 0) & 7u) << 8), qs1[1] | (((h1 >> 3) & 7u) << 8),
                                           qs1[2] | (((h1 >> 6) & 7u) << 8), qs1[3] | (((h1 >> 9) & 7u) << 8));
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vx);
            __m128 sc2 = _mm_mul_ps(_mm_set_ps(0.f, 0.f, sc1, sc0), _mm_set1_ps(xs));
            __m512 vs = _mm512_permutexvar_ps(vperm2, _mm512_castps128_ps512(sc2));
            bacc = _mm512_fmadd_ps(vs, _mm512_cvtepi32_ps(dp), bacc);
            bd0 += sc0 * (kDeltaSign[h0 >> 15] * sx - qbias);
            bd1 += sc1 * (kDeltaSign[h1 >> 15] * sx - qbias);
            qs0 += 4; qs1 += 4;
        }
        __m512 vd = _mm512_permutexvar_ps(vperm2, _mm512_castps128_ps512(_mm_set_ps(0.f, 0.f, d1, d0)));
        racc = _mm512_fmadd_ps(vd, bacc, racc);
        da0 += d0 * bd0;
        da1 += d1 * bd1;
    }
    out0 = hsum8_ps(_mm512_castps512_ps256(racc)) + da0;
    out1 = hsum8_ps(_mm512_extractf32x8_ps(racc, 1)) + da1;
#elif defined(__AVX2__)
    constexpr float DELTA = 0.125f;
    const auto& tbl = iq1s_f32_table().g;
    const float* x = vp.x;
    const float* s32 = vp.sum32;
    int nb = vp.K >> 8;
    __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
    float da0 = 0.0f, da1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 50;
        const uint8_t* p1 = s1 + (size_t)b * 50;
        if (b + 1 < nb) {
            _mm_prefetch((const char*)(p0 + 50), _MM_HINT_T0);
            _mm_prefetch((const char*)(p1 + 50), _MM_HINT_T0);
        }
        float d0 = fp16_to_f32_fast(rd_u16(p0));
        float d1 = fp16_to_f32_fast(rd_u16(p1));
        const uint8_t* qs0 = p0 + 2; const uint8_t* qh0 = p0 + 34;
        const uint8_t* qs1 = p1 + 2; const uint8_t* qh1 = p1 + 34;
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            const float* xi = xb + (ib << 5);
            __m256 x0 = _mm256_loadu_ps(xi + 0);
            __m256 x1 = _mm256_loadu_ps(xi + 8);
            __m256 x2 = _mm256_loadu_ps(xi + 16);
            __m256 x3 = _mm256_loadu_ps(xi + 24);
            float sx = s32[b * 8 + ib];

            uint16_t h0 = rd_u16(qh0 + ib * 2);
            float dl0 = d0 * (float)(2 * ((h0 >> 12) & 7) + 1);
            __m256 a0 = _mm256_mul_ps(_mm256_load_ps(tbl[qs0[0] | (((h0 >> 0) & 7u) << 8)]), x0);
            a0 = _mm256_fmadd_ps(_mm256_load_ps(tbl[qs0[1] | (((h0 >> 3) & 7u) << 8)]), x1, a0);
            a0 = _mm256_fmadd_ps(_mm256_load_ps(tbl[qs0[2] | (((h0 >> 6) & 7u) << 8)]), x2, a0);
            a0 = _mm256_fmadd_ps(_mm256_load_ps(tbl[qs0[3] | (((h0 >> 9) & 7u) << 8)]), x3, a0);
            r0 = _mm256_fmadd_ps(_mm256_set1_ps(dl0), a0, r0);
            da0 += dl0 * ((h0 & 0x8000u) ? -DELTA : DELTA) * sx;
            qs0 += 4;

            uint16_t h1 = rd_u16(qh1 + ib * 2);
            float dl1 = d1 * (float)(2 * ((h1 >> 12) & 7) + 1);
            __m256 a1 = _mm256_mul_ps(_mm256_load_ps(tbl[qs1[0] | (((h1 >> 0) & 7u) << 8)]), x0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(tbl[qs1[1] | (((h1 >> 3) & 7u) << 8)]), x1, a1);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(tbl[qs1[2] | (((h1 >> 6) & 7u) << 8)]), x2, a1);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(tbl[qs1[3] | (((h1 >> 9) & 7u) << 8)]), x3, a1);
            r1 = _mm256_fmadd_ps(_mm256_set1_ps(dl1), a1, r1);
            da1 += dl1 * ((h1 & 0x8000u) ? -DELTA : DELTA) * sx;
            qs1 += 4;
        }
    }
    auto hsum8 = [](__m256 v) {
        __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    };
    out0 = hsum8(r0) + da0;
    out1 = hsum8(r1) + da1;
#else
    out0 = dot_iq1_s(s0, vp);
    out1 = dot_iq1_s(s1, vp);
#endif
}

// Fused 2-row AVX-512 VNNI (branchless kIq1mDelta8 fused-ZMM bias + direct L1d->XMM loads!) / AVX2 IQ1_M
static inline void dot2_iq1_m(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const uint64_t* gu = iq1s_f32_table().g_u8;
    const int8_t* xq = vp.xq;
    const float* xsc = vp.xsc;
    int nb = vp.K >> 8;
    __m512 racc = _mm512_setzero_ps();
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vperm4 = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i vperm_b = _mm512_setr_epi32(0,0,1,1, 0,1,0,0, 2,2,3,3, 2,3,0,0);
    const __m512i vperm2 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 56;
        const uint8_t* p1 = s1 + (size_t)b * 56;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + 56), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 56), _MM_HINT_T0); }
        uint16_t sc0[4] = { rd_u16(p0+48), rd_u16(p0+50), rd_u16(p0+52), rd_u16(p0+54) };
        uint16_t sc1[4] = { rd_u16(p1+48), rd_u16(p1+50), rd_u16(p1+52), rd_u16(p1+54) };
        float d0 = fp16_to_f32_fast((uint16_t)((sc0[0]>>12)|((sc0[1]>>8)&0x00F0u)|((sc0[2]>>4)&0x0F00u)|(sc0[3]&0xF000u)));
        float d1 = fp16_to_f32_fast((uint16_t)((sc1[0]>>12)|((sc1[1]>>8)&0x00F0u)|((sc1[2]>>4)&0x0F00u)|(sc1[3]&0xF000u)));
        const uint8_t *qs0 = p0, *qh0 = p0 + 32;
        const uint8_t *qs1 = p1, *qh1 = p1 + 32;
        __m512 bacc = _mm512_setzero_ps();
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            __m256i x256 = _mm256_load_si256((const __m256i*)(xq + (b32 << 5)));
            __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);

            int sh = 6 * (ib & 1);
            uint32_t w0 = sc0[ib >> 1] >> sh, w1 = sc1[ib >> 1] >> sh;
            float s0a = (float)(2 * (w0 & 7u) + 1), s0b = (float)(2 * ((w0 >> 3) & 7u) + 1);
            float s1a = (float)(2 * (w1 & 7u) + 1), s1b = (float)(2 * ((w1 >> 3) & 7u) + 1);
            uint16_t h0w = rd_u16(qh0), h1w = rd_u16(qh1);

            __m256i g0 = load4_u64_tbl(gu, qs0[0] | ((h0w << 8) & 0x700u), qs0[1] | ((h0w << 4) & 0x700u),
                                           qs0[2] | ((h0w     ) & 0x700u), qs0[3] | ((h0w >> 4) & 0x700u));
            __m256i g1 = load4_u64_tbl(gu, qs1[0] | ((h1w << 8) & 0x700u), qs1[1] | ((h1w << 4) & 0x700u),
                                           qs1[2] | ((h1w     ) & 0x700u), qs1[3] | ((h1w >> 4) & 0x700u));
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vx);
            __m128 sc4_raw = _mm_set_ps(s1b, s1a, s0b, s0a);
            __m512 vs = _mm512_permutexvar_ps(vperm4, _mm512_castps128_ps512(_mm_mul_ps(sc4_raw, _mm_set1_ps(xsc[b32]))));
            bacc = _mm512_fmadd_ps(vs, _mm512_cvtepi32_ps(dp), bacc);

            __m512 v_scb = _mm512_permutexvar_ps(vperm_b, _mm512_castps128_ps512(sc4_raw));
            __m512 v_del = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_load_ps(kIq1mDelta8[iq1m_delta_idx(h0w)])),
                                              _mm256_load_ps(kIq1mDelta8[iq1m_delta_idx(h1w)]), 1);
            __m256 vb256 = _mm256_load_ps(vp.iq1m_b[b32]);
            __m512 vb = _mm512_insertf32x8(_mm512_castps256_ps512(vb256), vb256, 1);
            bacc = _mm512_fmadd_ps(_mm512_mul_ps(v_scb, v_del), vb, bacc);
            qs0 += 4; qh0 += 2; qs1 += 4; qh1 += 2;
        }
        __m512 vd = _mm512_permutexvar_ps(vperm2, _mm512_castps128_ps512(_mm_set_ps(0.f, 0.f, d1, d0)));
        racc = _mm512_fmadd_ps(vd, bacc, racc);
    }
    out0 = hsum8_ps(_mm512_castps512_ps256(racc));
    out1 = hsum8_ps(_mm512_extractf32x8_ps(racc, 1));
#elif defined(__AVX2__)
    constexpr float DELTA = 0.125f;
    const auto& tbl = iq1s_f32_table().g;
    const float* x = vp.x;
    const float* s8 = vp.sum8;
    int nb = vp.K >> 8;
    __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
    float da0 = 0.0f, da1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 56;
        const uint8_t* p1 = s1 + (size_t)b * 56;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + 56), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 56), _MM_HINT_T0); }
        uint16_t sc0[4] = { rd_u16(p0+48), rd_u16(p0+50), rd_u16(p0+52), rd_u16(p0+54) };
        uint16_t sc1[4] = { rd_u16(p1+48), rd_u16(p1+50), rd_u16(p1+52), rd_u16(p1+54) };
        float d0 = fp16_to_f32_fast((uint16_t)((sc0[0]>>12)|((sc0[1]>>8)&0x00F0u)|((sc0[2]>>4)&0x0F00u)|(sc0[3]&0xF000u)));
        float d1 = fp16_to_f32_fast((uint16_t)((sc1[0]>>12)|((sc1[1]>>8)&0x00F0u)|((sc1[2]>>4)&0x0F00u)|(sc1[3]&0xF000u)));
        const uint8_t *qs0 = p0, *qh0 = p0 + 32;
        const uint8_t *qs1 = p1, *qh1 = p1 + 32;
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            const float* xi = xb + (ib << 5);
            __m256 x0 = _mm256_loadu_ps(xi), x1 = _mm256_loadu_ps(xi + 8), x2 = _mm256_loadu_ps(xi + 16), x3 = _mm256_loadu_ps(xi + 24);
            int s8i = b * 32 + ib * 4;

            float dl0a = d0 * (float)(2 * ((sc0[ib>>1] >> (6*(ib&1) + 0)) & 7) + 1);
            float dl0b = d0 * (float)(2 * ((sc0[ib>>1] >> (6*(ib&1) + 3)) & 7) + 1);
            __m256 a0a = _mm256_fmadd_ps(_mm256_load_ps(tbl[qs0[1] | ((qh0[0] << 4) & 0x700u)]), x1,
                         _mm256_mul_ps(_mm256_load_ps(tbl[qs0[0] | ((qh0[0] << 8) & 0x700u)]), x0));
            __m256 a0b = _mm256_fmadd_ps(_mm256_load_ps(tbl[qs0[3] | ((qh0[1] << 4) & 0x700u)]), x3,
                         _mm256_mul_ps(_mm256_load_ps(tbl[qs0[2] | ((qh0[1] << 8) & 0x700u)]), x2));
            r0 = _mm256_fmadd_ps(_mm256_set1_ps(dl0a), a0a, _mm256_fmadd_ps(_mm256_set1_ps(dl0b), a0b, r0));
            da0 += dl0a * (((qh0[0]&0x08u)?-DELTA:DELTA)*s8[s8i] + ((qh0[0]&0x80u)?-DELTA:DELTA)*s8[s8i+1])
                 + dl0b * (((qh0[1]&0x08u)?-DELTA:DELTA)*s8[s8i+2] + ((qh0[1]&0x80u)?-DELTA:DELTA)*s8[s8i+3]);
            qs0 += 4; qh0 += 2;

            float dl1a = d1 * (float)(2 * ((sc1[ib>>1] >> (6*(ib&1) + 0)) & 7) + 1);
            float dl1b = d1 * (float)(2 * ((sc1[ib>>1] >> (6*(ib&1) + 3)) & 7) + 1);
            __m256 a1a = _mm256_fmadd_ps(_mm256_load_ps(tbl[qs1[1] | ((qh1[0] << 4) & 0x700u)]), x1,
                         _mm256_mul_ps(_mm256_load_ps(tbl[qs1[0] | ((qh1[0] << 8) & 0x700u)]), x0));
            __m256 a1b = _mm256_fmadd_ps(_mm256_load_ps(tbl[qs1[3] | ((qh1[1] << 4) & 0x700u)]), x3,
                         _mm256_mul_ps(_mm256_load_ps(tbl[qs1[2] | ((qh1[1] << 8) & 0x700u)]), x2));
            r1 = _mm256_fmadd_ps(_mm256_set1_ps(dl1a), a1a, _mm256_fmadd_ps(_mm256_set1_ps(dl1b), a1b, r1));
            da1 += dl1a * (((qh1[0]&0x08u)?-DELTA:DELTA)*s8[s8i] + ((qh1[0]&0x80u)?-DELTA:DELTA)*s8[s8i+1])
                 + dl1b * (((qh1[1]&0x08u)?-DELTA:DELTA)*s8[s8i+2] + ((qh1[1]&0x80u)?-DELTA:DELTA)*s8[s8i+3]);
            qs1 += 4; qh1 += 2;
        }
    }
    auto hsum8 = [](__m256 v) {
        __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s); return _mm_cvtss_f32(s);
    };
    out0 = hsum8(r0) + da0;
    out1 = hsum8(r1) + da1;
#else
    out0 = dot_iq1_m(s0, vp); out1 = dot_iq1_m(s1, vp);
#endif
}

// Fused 2-row AVX-512 VNNI (direct L1d->XMM loads + block-factored d0/d1!) / AVX2 IQ2_XXS
static inline void dot2_iq2_xxs(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const int8_t* xq = vp.xq;
    const float* xsc = vp.xsc;
    int nb = vp.K >> 8;
    __m512 racc = _mm512_setzero_ps();
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vperm2 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 66;
        const uint8_t* p1 = s1 + (size_t)b * 66;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + 66), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 66), _MM_HINT_T0); }
        float d0 = fp16_to_f32_fast(rd_u16(p0)) * 0.25f;
        float d1 = fp16_to_f32_fast(rd_u16(p1)) * 0.25f;
        const uint8_t *qs0 = p0 + 2, *qs1 = p1 + 2;
        __m512 bacc = _mm512_setzero_ps();
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            __m256i x256 = _mm256_load_si256((const __m256i*)(xq + (b32 << 5)));
            __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
            float xs = xsc[b32];

            uint32_t a00 = rd_u32(qs0 + ib * 8), a01 = rd_u32(qs0 + ib * 8 + 4);
            uint32_t a10 = rd_u32(qs1 + ib * 8), a11 = rd_u32(qs1 + ib * 8 + 4);
            uint32_t m0 = (uint32_t)ksigns_iq2xs[a01 & 127u]
                        | ((uint32_t)ksigns_iq2xs[(a01 >> 7) & 127u] << 8)
                        | ((uint32_t)ksigns_iq2xs[(a01 >> 14) & 127u] << 16)
                        | ((uint32_t)ksigns_iq2xs[(a01 >> 21) & 127u] << 24);
            uint32_t m1 = (uint32_t)ksigns_iq2xs[a11 & 127u]
                        | ((uint32_t)ksigns_iq2xs[(a11 >> 7) & 127u] << 8)
                        | ((uint32_t)ksigns_iq2xs[(a11 >> 14) & 127u] << 16)
                        | ((uint32_t)ksigns_iq2xs[(a11 >> 21) & 127u] << 24);
            __mmask64 smask = (uint64_t)m0 | ((uint64_t)m1 << 32);
            __m512i vxs = _mm512_mask_sub_epi8(vx, smask, vzero, vx);
            __m256i g0 = load4_u64_tbl(iq2xxs_grid, (a00 >> 0) & 0xFFu, (a00 >> 8) & 0xFFu, (a00 >> 16) & 0xFFu, (a00 >> 24) & 0xFFu);
            __m256i g1 = load4_u64_tbl(iq2xxs_grid, (a10 >> 0) & 0xFFu, (a10 >> 8) & 0xFFu, (a10 >> 16) & 0xFFu, (a10 >> 24) & 0xFFu);
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vxs);
            __m128 sc2 = _mm_mul_ps(_mm_set_ps(0.f, 0.f, 0.5f + (float)(a11 >> 28), 0.5f + (float)(a01 >> 28)), _mm_set1_ps(xs));
            __m512 vs = _mm512_permutexvar_ps(vperm2, _mm512_castps128_ps512(sc2));
            bacc = _mm512_fmadd_ps(vs, _mm512_cvtepi32_ps(dp), bacc);
        }
        __m512 vd = _mm512_permutexvar_ps(vperm2, _mm512_castps128_ps512(_mm_set_ps(0.f, 0.f, d1, d0)));
        racc = _mm512_fmadd_ps(vd, bacc, racc);
    }
    out0 = hsum8_ps(_mm512_castps512_ps256(racc));
    out1 = hsum8_ps(_mm512_extractf32x8_ps(racc, 1));
#elif defined(__AVX2__)
    const auto& t = iq1s_f32_table();
    const float* x = vp.x;
    int nb = vp.K >> 8;
    __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 66;
        const uint8_t* p1 = s1 + (size_t)b * 66;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + 66), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 66), _MM_HINT_T0); }
        float d0 = fp16_to_f32_fast(rd_u16(p0)) * 0.25f;
        float d1 = fp16_to_f32_fast(rd_u16(p1)) * 0.25f;
        const uint8_t *qs0 = p0 + 2, *qs1 = p1 + 2;
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            const float* xi = xb + (ib << 5);
            __m256 x0 = _mm256_loadu_ps(xi), x1 = _mm256_loadu_ps(xi + 8), x2 = _mm256_loadu_ps(xi + 16), x3 = _mm256_loadu_ps(xi + 24);
            uint32_t a00 = rd_u32(qs0 + ib * 8), a01 = rd_u32(qs0 + ib * 8 + 4);
            __m256 s_0 = _mm256_mul_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xxs[a00 & 0xFFu]),       _mm256_load_ps((const float*)t.sign_xor[a01 & 127u])), x0);
            s_0 = _mm256_fmadd_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xxs[(a00 >> 8) & 0xFFu]),  _mm256_load_ps((const float*)t.sign_xor[(a01 >> 7) & 127u])), x1, s_0);
            s_0 = _mm256_fmadd_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xxs[(a00 >> 16) & 0xFFu]), _mm256_load_ps((const float*)t.sign_xor[(a01 >> 14) & 127u])), x2, s_0);
            s_0 = _mm256_fmadd_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xxs[(a00 >> 24) & 0xFFu]), _mm256_load_ps((const float*)t.sign_xor[(a01 >> 21) & 127u])), x3, s_0);
            r0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * (0.5f + (float)(a01 >> 28))), s_0, r0);

            uint32_t a10 = rd_u32(qs1 + ib * 8), a11 = rd_u32(qs1 + ib * 8 + 4);
            __m256 s_1 = _mm256_mul_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xxs[a10 & 0xFFu]),       _mm256_load_ps((const float*)t.sign_xor[a11 & 127u])), x0);
            s_1 = _mm256_fmadd_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xxs[(a10 >> 8) & 0xFFu]),  _mm256_load_ps((const float*)t.sign_xor[(a11 >> 7) & 127u])), x1, s_1);
            s_1 = _mm256_fmadd_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xxs[(a10 >> 16) & 0xFFu]), _mm256_load_ps((const float*)t.sign_xor[(a11 >> 14) & 127u])), x2, s_1);
            s_1 = _mm256_fmadd_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xxs[(a10 >> 24) & 0xFFu]), _mm256_load_ps((const float*)t.sign_xor[(a11 >> 21) & 127u])), x3, s_1);
            r1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * (0.5f + (float)(a11 >> 28))), s_1, r1);
        }
    }
    auto hsum8 = [](__m256 v) {
        __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s); return _mm_cvtss_f32(s);
    };
    out0 = hsum8(r0);
    out1 = hsum8(r1);
#else
    out0 = dot_iq2_xxs(s0, vp); out1 = dot_iq2_xxs(s1, vp);
#endif
}

// Fused 2-row AVX-512 VNNI (rd_u64 + direct L1d->XMM loads + permutexvar_ps 4x4 + block-factored d0/d1 -> +43% faster!) / AVX2 IQ2_XS
static inline void dot2_iq2_xs(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const int8_t* xq = vp.xq;
    const float* xsc = vp.xsc;
    int nb = vp.K >> 8;
    __m512 racc = _mm512_setzero_ps();
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vperm4 = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i vperm2 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 74;
        const uint8_t* p1 = s1 + (size_t)b * 74;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + 74), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 74), _MM_HINT_T0); }
        float d0 = fp16_to_f32_fast(rd_u16(p0)) * 0.25f;
        float d1 = fp16_to_f32_fast(rd_u16(p1)) * 0.25f;
        const uint8_t *qs0 = p0 + 2, *sc0 = p0 + 66;
        const uint8_t *qs1 = p1 + 2, *sc1 = p1 + 66;
        __m512 bacc = _mm512_setzero_ps();
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            __m256i x256 = _mm256_load_si256((const __m256i*)(xq + (b32 << 5)));
            __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
            float xs = xsc[b32];

            uint64_t qw0 = rd_u64(qs0 + ib * 8), qw1 = rd_u64(qs1 + ib * 8);
            uint32_t q00 = (uint32_t)(qw0 & 0xFFFFu), q01 = (uint32_t)((qw0 >> 16) & 0xFFFFu);
            uint32_t q02 = (uint32_t)((qw0 >> 32) & 0xFFFFu), q03 = (uint32_t)(qw0 >> 48);
            uint32_t q10 = (uint32_t)(qw1 & 0xFFFFu), q11 = (uint32_t)((qw1 >> 16) & 0xFFFFu);
            uint32_t q12 = (uint32_t)((qw1 >> 32) & 0xFFFFu), q13 = (uint32_t)(qw1 >> 48);

            uint32_t m0 = (uint32_t)ksigns_iq2xs[q00 >> 9]
                        | ((uint32_t)ksigns_iq2xs[q01 >> 9] << 8)
                        | ((uint32_t)ksigns_iq2xs[q02 >> 9] << 16)
                        | ((uint32_t)ksigns_iq2xs[q03 >> 9] << 24);
            uint32_t m1 = (uint32_t)ksigns_iq2xs[q10 >> 9]
                        | ((uint32_t)ksigns_iq2xs[q11 >> 9] << 8)
                        | ((uint32_t)ksigns_iq2xs[q12 >> 9] << 16)
                        | ((uint32_t)ksigns_iq2xs[q13 >> 9] << 24);
            __mmask64 smask = (uint64_t)m0 | ((uint64_t)m1 << 32);
            __m512i vxs = _mm512_mask_sub_epi8(vx, smask, vzero, vx);
            __m256i g0 = load4_u64_tbl(iq2xs_grid, q00 & 511u, q01 & 511u, q02 & 511u, q03 & 511u);
            __m256i g1 = load4_u64_tbl(iq2xs_grid, q10 & 511u, q11 & 511u, q12 & 511u, q13 & 511u);
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vxs);
            __m128 sc4 = _mm_mul_ps(_mm_set_ps(0.5f + (float)(sc1[ib] >> 4), 0.5f + (float)(sc1[ib] & 0x0F),
                                               0.5f + (float)(sc0[ib] >> 4), 0.5f + (float)(sc0[ib] & 0x0F)),
                                    _mm_set1_ps(xs));
            __m512 vs = _mm512_permutexvar_ps(vperm4, _mm512_castps128_ps512(sc4));
            bacc = _mm512_fmadd_ps(vs, _mm512_cvtepi32_ps(dp), bacc);
        }
        __m512 vd = _mm512_permutexvar_ps(vperm2, _mm512_castps128_ps512(_mm_set_ps(0.f, 0.f, d1, d0)));
        racc = _mm512_fmadd_ps(vd, bacc, racc);
    }
    out0 = hsum8_ps(_mm512_castps512_ps256(racc));
    out1 = hsum8_ps(_mm512_extractf32x8_ps(racc, 1));
#elif defined(__AVX2__)
    const auto& t = iq1s_f32_table();
    const float* x = vp.x;
    int nb = vp.K >> 8;
    __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 74;
        const uint8_t* p1 = s1 + (size_t)b * 74;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + 74), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 74), _MM_HINT_T0); }
        float d0 = fp16_to_f32_fast(rd_u16(p0)) * 0.25f;
        float d1 = fp16_to_f32_fast(rd_u16(p1)) * 0.25f;
        const uint8_t *qs0 = p0 + 2, *sc0 = p0 + 66;
        const uint8_t *qs1 = p1 + 2, *sc1 = p1 + 66;
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            const float* xi = xb + (ib << 5);
            __m256 x0 = _mm256_loadu_ps(xi), x1 = _mm256_loadu_ps(xi + 8), x2 = _mm256_loadu_ps(xi + 16), x3 = _mm256_loadu_ps(xi + 24);
            uint16_t q00 = rd_u16(qs0 + (ib*4+0)*2), q01 = rd_u16(qs0 + (ib*4+1)*2);
            uint16_t q02 = rd_u16(qs0 + (ib*4+2)*2), q03 = rd_u16(qs0 + (ib*4+3)*2);
            __m256 a0a = _mm256_fmadd_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xs[q01 & 511u]), _mm256_load_ps((const float*)t.sign_xor[q01 >> 9])), x1,
                         _mm256_mul_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xs[q00 & 511u]), _mm256_load_ps((const float*)t.sign_xor[q00 >> 9])), x0));
            __m256 a0b = _mm256_fmadd_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xs[q03 & 511u]), _mm256_load_ps((const float*)t.sign_xor[q03 >> 9])), x3,
                         _mm256_mul_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xs[q02 & 511u]), _mm256_load_ps((const float*)t.sign_xor[q02 >> 9])), x2));
            r0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * (0.5f + (float)(sc0[ib] & 0x0F))), a0a,
                 _mm256_fmadd_ps(_mm256_set1_ps(d0 * (0.5f + (float)(sc0[ib] >> 4))),   a0b, r0));

            uint16_t q10 = rd_u16(qs1 + (ib*4+0)*2), q11 = rd_u16(qs1 + (ib*4+1)*2);
            uint16_t q12 = rd_u16(qs1 + (ib*4+2)*2), q13 = rd_u16(qs1 + (ib*4+3)*2);
            __m256 a1a = _mm256_fmadd_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xs[q11 & 511u]), _mm256_load_ps((const float*)t.sign_xor[q11 >> 9])), x1,
                         _mm256_mul_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xs[q10 & 511u]), _mm256_load_ps((const float*)t.sign_xor[q10 >> 9])), x0));
            __m256 a1b = _mm256_fmadd_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xs[q13 & 511u]), _mm256_load_ps((const float*)t.sign_xor[q13 >> 9])), x3,
                         _mm256_mul_ps(_mm256_xor_ps(_mm256_load_ps(t.g2xs[q12 & 511u]), _mm256_load_ps((const float*)t.sign_xor[q12 >> 9])), x2));
            r1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * (0.5f + (float)(sc1[ib] & 0x0F))), a1a,
                 _mm256_fmadd_ps(_mm256_set1_ps(d1 * (0.5f + (float)(sc1[ib] >> 4))),   a1b, r1));
        }
    }
    auto hsum8 = [](__m256 v) {
        __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s); return _mm_cvtss_f32(s);
    };
    out0 = hsum8(r0);
    out1 = hsum8(r1);
#else
    out0 = dot_iq2_xs(s0, vp); out1 = dot_iq2_xs(s1, vp);
#endif
}

static inline float dot_mxfp4(const uint8_t* src, const float* x, int K) {
    int nb = K >> 5;
#if defined(__AVX512F__)
    const __m512 lut = _mm512_setr_ps(
        0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
        0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m512 acc = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 17;
        const float* xb = x + (b << 5);
        __m512 vd = _mm512_set1_ps(e8m0_to_fp32_half(bp[0]));
        __m128i qb = _mm_loadu_si128((const __m128i*)(bp + 1));
        __m512i lo = _mm512_cvtepu8_epi32(_mm_and_si128(qb, mask0f));
        __m512i hi = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qb, 4), mask0f));
        __m512 p = _mm512_fmadd_ps(_mm512_permutexvar_ps(lo, lut), _mm512_loadu_ps(xb),
                   _mm512_mul_ps(_mm512_permutexvar_ps(hi, lut), _mm512_loadu_ps(xb + 16)));
        acc = _mm512_fmadd_ps(vd, p, acc);
    }
    return _mm512_reduce_add_ps(acc);
#else
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 17;
        float d = e8m0_to_fp32_half(bp[0]);
        const uint8_t* qs = bp + 1;
        const float* xb = x + (b << 5);
        float s = 0.0f;
        for (int j = 0; j < 16; ++j)
            s += (float)kvalues_mxfp4[qs[j] & 0x0F] * xb[j] + (float)kvalues_mxfp4[qs[j] >> 4] * xb[j + 16];
        acc += d * s;
    }
    return acc;
#endif
}

static inline void dot2_mxfp4(const uint8_t* s0, const uint8_t* s1, const float* x, int K, float& out0, float& out1) {
#if defined(__AVX512F__)
    int nb = K >> 5;
    const __m512 lut = _mm512_setr_ps(
        0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
        0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 17;
        const uint8_t* p1 = s1 + (size_t)b * 17;
        const float* xb = x + (b << 5);
        __m512 xlo = _mm512_loadu_ps(xb), xhi = _mm512_loadu_ps(xb + 16);
        __m128i q0 = _mm_loadu_si128((const __m128i*)(p0 + 1));
        __m128i q1 = _mm_loadu_si128((const __m128i*)(p1 + 1));
        __m512 r0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q0, mask0f)), lut), xlo,
                    _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q0, 4), mask0f)), lut), xhi));
        __m512 r1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q1, mask0f)), lut), xlo,
                    _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q1, 4), mask0f)), lut), xhi));
        a0 = _mm512_fmadd_ps(_mm512_set1_ps(e8m0_to_fp32_half(p0[0])), r0, a0);
        a1 = _mm512_fmadd_ps(_mm512_set1_ps(e8m0_to_fp32_half(p1[0])), r1, a1);
    }
    out0 = _mm512_reduce_add_ps(a0);
    out1 = _mm512_reduce_add_ps(a1);
#else
    out0 = dot_mxfp4(s0, x, K);
    out1 = dot_mxfp4(s1, x, K);
#endif
}

static inline void dot2_gpu_packed_q1_0(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1);
static inline void dot2_gpu_packed_iq1_s(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1);
static inline void dot2_gpu_packed_iq2_xxs(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1);
static inline void dot2_gpu_packed_iq2_xs(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1);
static inline void dot2_gpu_packed_iq2_s(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1);

// Multi-token (compile-time M = 2, 3, 4, 5, 6, 8 -> 100% ZMM register-resident, zero stack spills!)
template<int M, bool GpuPacked = false>
static inline void dot2M_iq1_s_t(const uint8_t* s0, const uint8_t* s1,
                                 const VecPrep* const* vps,
                                 float* out0, float* out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr size_t BS = GpuPacked ? 52u : 50u;
    constexpr size_t QSO = GpuPacked ? 4u : 2u;
    constexpr size_t QHO = GpuPacked ? 36u : 34u;
    const uint64_t* gu = iq1s_f32_table().g_u8;
    int nb = vps[0]->K >> 8;
    __m512 racc[M];
    float da0[M], da1[M];
    for (int m = 0; m < M; ++m) { racc[m] = _mm512_setzero_ps(); da0[m] = 0.0f; da1[m] = 0.0f; }
    const __m512i vzero = _mm512_setzero_si512();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * BS;
        const uint8_t* p1 = s1 + (size_t)b * BS;
        if (b + 1 < nb) {
            _mm_prefetch((const char*)(p0 + BS), _MM_HINT_T0);
            _mm_prefetch((const char*)(p1 + BS), _MM_HINT_T0);
        }
        float d0 = GpuPacked ? rd_f32(p0) : fp16_to_f32_fast(rd_u16(p0));
        float d1 = GpuPacked ? rd_f32(p1) : fp16_to_f32_fast(rd_u16(p1));
        const uint8_t* qs0 = p0 + QSO; const uint8_t* qh0 = p0 + QHO;
        const uint8_t* qs1 = p1 + QSO; const uint8_t* qh1 = p1 + QHO;
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            uint16_t h0 = rd_u16(qh0 + ib * 2);
            uint16_t h1 = rd_u16(qh1 + ib * 2);
            float dl0 = d0 * (float)(2 * ((h0 >> 12) & 7) + 1);
            float dl1 = d1 * (float)(2 * ((h1 >> 12) & 7) + 1);
            float dl0_del = dl0 * kDeltaSign[h0 >> 15];
            float dl1_del = dl1 * kDeltaSign[h1 >> 15];
            __m256i g0 = load4_u64_tbl(gu, qs0[0] | (((h0 >> 0) & 7u) << 8), qs0[1] | (((h0 >> 3) & 7u) << 8),
                                           qs0[2] | (((h0 >> 6) & 7u) << 8), qs0[3] | (((h0 >> 9) & 7u) << 8));
            __m256i g1 = load4_u64_tbl(gu, qs1[0] | (((h1 >> 0) & 7u) << 8), qs1[1] | (((h1 >> 3) & 7u) << 8),
                                           qs1[2] | (((h1 >> 6) & 7u) << 8), qs1[3] | (((h1 >> 9) & 7u) << 8));
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m512 vdl = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(dl0)), _mm256_set1_ps(dl1), 1);
            for (int m = 0; m < M; ++m) {
                const VecPrep& vp = *vps[m];
                __m256i x256 = _mm256_load_si256((const __m256i*)(vp.xq + (b32 << 5)));
                __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
                __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vx);
                racc[m] = _mm512_fmadd_ps(_mm512_mul_ps(vdl, _mm512_set1_ps(vp.xsc[b32])), _mm512_cvtepi32_ps(dp), racc[m]);
                float qb = vp.qbias32[b32], sx = vp.sum32[b32];
                da0[m] += dl0_del * sx - dl0 * qb;
                da1[m] += dl1_del * sx - dl1 * qb;
            }
            qs0 += 4; qs1 += 4;
        }
    }
    for (int m = 0; m < M; ++m) {
        out0[m] = hsum8_ps(_mm512_castps512_ps256(racc[m])) + da0[m];
        out1[m] = hsum8_ps(_mm512_extractf32x8_ps(racc[m], 1)) + da1[m];
    }
#else
    for (int m = 0; m < M; ++m) {
        if constexpr (GpuPacked) dot2_gpu_packed_iq1_s(s0, s1, *vps[m], out0[m], out1[m]);
        else                     dot2_iq1_s(s0, s1, *vps[m], out0[m], out1[m]);
    }
#endif
}

// Multi-token (compile-time M = 2, 4, 8) fused 2-row AVX-512 VNNI IQ1_M: branchless kIq1mDelta8 fused-ZMM bias!
template<int M>
static inline void dot2M_iq1_m_t(const uint8_t* s0, const uint8_t* s1,
                                 const VecPrep* const* vps,
                                 float* out0, float* out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const uint64_t* gu = iq1s_f32_table().g_u8;
    int nb = vps[0]->K >> 8;
    __m512 racc[M];
    for (int m = 0; m < M; ++m) racc[m] = _mm512_setzero_ps();
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vperm4 = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i vperm_b = _mm512_setr_epi32(0,0,1,1, 0,1,0,0, 2,2,3,3, 2,3,0,0);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 56;
        const uint8_t* p1 = s1 + (size_t)b * 56;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + 56), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 56), _MM_HINT_T0); }
        uint16_t sc0[4] = { rd_u16(p0+48), rd_u16(p0+50), rd_u16(p0+52), rd_u16(p0+54) };
        uint16_t sc1[4] = { rd_u16(p1+48), rd_u16(p1+50), rd_u16(p1+52), rd_u16(p1+54) };
        float d0 = fp16_to_f32_fast((uint16_t)((sc0[0]>>12)|((sc0[1]>>8)&0x00F0u)|((sc0[2]>>4)&0x0F00u)|(sc0[3]&0xF000u)));
        float d1 = fp16_to_f32_fast((uint16_t)((sc1[0]>>12)|((sc1[1]>>8)&0x00F0u)|((sc1[2]>>4)&0x0F00u)|(sc1[3]&0xF000u)));
        const uint8_t *qs0 = p0, *qh0 = p0 + 32;
        const uint8_t *qs1 = p1, *qh1 = p1 + 32;
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            int sh = 6 * (ib & 1);
            uint32_t w0 = sc0[ib >> 1] >> sh, w1 = sc1[ib >> 1] >> sh;
            float dl0a = d0 * (float)(2 * (w0 & 7u) + 1), dl0b = d0 * (float)(2 * ((w0 >> 3) & 7u) + 1);
            float dl1a = d1 * (float)(2 * (w1 & 7u) + 1), dl1b = d1 * (float)(2 * ((w1 >> 3) & 7u) + 1);
            uint16_t h0w = rd_u16(qh0), h1w = rd_u16(qh1);
            __m256i g0 = load4_u64_tbl(gu, qs0[0] | ((h0w << 8) & 0x700u), qs0[1] | ((h0w << 4) & 0x700u),
                                           qs0[2] | ((h0w     ) & 0x700u), qs0[3] | ((h0w >> 4) & 0x700u));
            __m256i g1 = load4_u64_tbl(gu, qs1[0] | ((h1w << 8) & 0x700u), qs1[1] | ((h1w << 4) & 0x700u),
                                           qs1[2] | ((h1w     ) & 0x700u), qs1[3] | ((h1w >> 4) & 0x700u));
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m128 dl4 = _mm_set_ps(dl1b, dl1a, dl0b, dl0a);
            __m512 vdl = _mm512_permutexvar_ps(vperm4, _mm512_castps128_ps512(dl4));
            __m512 v_scb = _mm512_permutexvar_ps(vperm_b, _mm512_castps128_ps512(dl4));
            __m512 v_del = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_load_ps(kIq1mDelta8[iq1m_delta_idx(h0w)])),
                                              _mm256_load_ps(kIq1mDelta8[iq1m_delta_idx(h1w)]), 1);
            __m512 vc = _mm512_mul_ps(v_scb, v_del);
            for (int m = 0; m < M; ++m) {
                const VecPrep& vp = *vps[m];
                __m256i x256 = _mm256_load_si256((const __m256i*)(vp.xq + (b32 << 5)));
                __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
                __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vx);
                __m256 vb256 = _mm256_load_ps(vp.iq1m_b[b32]);
                __m512 vb = _mm512_insertf32x8(_mm512_castps256_ps512(vb256), vb256, 1);
                racc[m] = _mm512_fmadd_ps(_mm512_mul_ps(vdl, _mm512_set1_ps(vp.xsc[b32])), _mm512_cvtepi32_ps(dp), racc[m]);
                racc[m] = _mm512_fmadd_ps(vc, vb, racc[m]);
            }
            qs0 += 4; qh0 += 2; qs1 += 4; qh1 += 2;
        }
    }
    for (int m = 0; m < M; ++m) {
        out0[m] = hsum8_ps(_mm512_castps512_ps256(racc[m]));
        out1[m] = hsum8_ps(_mm512_extractf32x8_ps(racc[m], 1));
    }
#else
    for (int m = 0; m < M; ++m) dot2_iq1_m(s0, s1, *vps[m], out0[m], out1[m]);
#endif
}

// Multi-token (compile-time M = 2, 3, 4, 5, 6, 8) fused 2-row AVX-512 VNNI INT16 Q1_0 (ZERO register spills!)
template<int M, bool GpuPacked = false>
static inline void dot2M_q1_0_t(const uint8_t* s0, const uint8_t* s1,
                                const VecPrep* const* vps,
                                float* out0, float* out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr size_t BS = GpuPacked ? 20u : 18u;
    constexpr size_t QO = GpuPacked ? 4u : 2u;
    int nb = vps[0]->K >> 7;
    __m512 r0[M], r1[M];
    for (int m = 0; m < M; ++m) { r0[m] = _mm512_setzero_ps(); r1[m] = _mm512_setzero_ps(); }
    const __m512i vp1 = _mm512_set1_epi16(1), vm1 = _mm512_set1_epi16(-1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * BS;
        const uint8_t* p1 = s1 + (size_t)b * BS;
        if (b + 2 < nb) { _mm_prefetch((const char*)(p0 + 2 * BS), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 2 * BS), _MM_HINT_T0); }
        float d0 = GpuPacked ? rd_f32(p0) : fp16_to_f32_fast(rd_u16(p0));
        float d1 = GpuPacked ? rd_f32(p1) : fp16_to_f32_fast(rd_u16(p1));
        __m512 vd0 = _mm512_set1_ps(d0), vd1 = _mm512_set1_ps(d1);
        uint64_t m0l = rd_u64(p0 + QO), m0h = rd_u64(p0 + QO + 8);
        uint64_t m1l = rd_u64(p1 + QO), m1h = rd_u64(p1 + QO + 8);
        __m512i w00 = _mm512_mask_blend_epi16((__mmask32)m0l, vm1, vp1);
        __m512i w01 = _mm512_mask_blend_epi16((__mmask32)(m0l >> 32), vm1, vp1);
        __m512i w02 = _mm512_mask_blend_epi16((__mmask32)m0h, vm1, vp1);
        __m512i w03 = _mm512_mask_blend_epi16((__mmask32)(m0h >> 32), vm1, vp1);
        __m512i w10 = _mm512_mask_blend_epi16((__mmask32)m1l, vm1, vp1);
        __m512i w11 = _mm512_mask_blend_epi16((__mmask32)(m1l >> 32), vm1, vp1);
        __m512i w12 = _mm512_mask_blend_epi16((__mmask32)m1h, vm1, vp1);
        __m512i w13 = _mm512_mask_blend_epi16((__mmask32)(m1h >> 32), vm1, vp1);
        for (int m = 0; m < M; ++m) {
            const int16_t* xb = vps[m]->xq16 + (b << 7);
            __m512i x0 = _mm512_load_si512((const __m512i*)(xb + 0));
            __m512i x1 = _mm512_load_si512((const __m512i*)(xb + 32));
            __m512i x2 = _mm512_load_si512((const __m512i*)(xb + 64));
            __m512i x3 = _mm512_load_si512((const __m512i*)(xb + 96));

            __m512i a0 = _mm512_madd_epi16(w00, x0);
            __m512i c0 = _mm512_madd_epi16(w01, x1);
            a0 = _mm512_dpwssd_epi32(a0, w02, x2);
            c0 = _mm512_dpwssd_epi32(c0, w03, x3);

            __m512i a1 = _mm512_madd_epi16(w10, x0);
            __m512i c1 = _mm512_madd_epi16(w11, x1);
            a1 = _mm512_dpwssd_epi32(a1, w12, x2);
            c1 = _mm512_dpwssd_epi32(c1, w13, x3);

            __m512 vxs = _mm512_set1_ps(vps[m]->xsc16[b]);
            r0[m] = _mm512_fmadd_ps(_mm512_mul_ps(vd0, vxs), _mm512_cvtepi32_ps(_mm512_add_epi32(a0, c0)), r0[m]);
            r1[m] = _mm512_fmadd_ps(_mm512_mul_ps(vd1, vxs), _mm512_cvtepi32_ps(_mm512_add_epi32(a1, c1)), r1[m]);
        }
    }
    for (int m = 0; m < M; ++m) {
        out0[m] = _mm512_reduce_add_ps(r0[m]);
        out1[m] = _mm512_reduce_add_ps(r1[m]);
    }
#elif defined(__AVX512F__)
    constexpr size_t BS = GpuPacked ? 20u : 18u;
    constexpr size_t QO = GpuPacked ? 4u : 2u;
    int nb = vps[0]->K >> 7;
    __m512 r0[M], r1[M];
    float b0[M], b1[M];
    for (int m = 0; m < M; ++m) { r0[m] = _mm512_setzero_ps(); r1[m] = _mm512_setzero_ps(); b0[m] = 0.0f; b1[m] = 0.0f; }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * BS;
        const uint8_t* p1 = s1 + (size_t)b * BS;
        if (b + 2 < nb) { _mm_prefetch((const char*)(p0 + 2 * BS), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 2 * BS), _MM_HINT_T0); }
        float d0 = GpuPacked ? rd_f32(p0) : fp16_to_f32_fast(rd_u16(p0));
        float d1 = GpuPacked ? rd_f32(p1) : fp16_to_f32_fast(rd_u16(p1));
        __m512 vd0 = _mm512_set1_ps(d0), vd1 = _mm512_set1_ps(d1);
        uint64_t m0l = rd_u64(p0 + QO), m0h = rd_u64(p0 + QO + 8);
        uint64_t m1l = rd_u64(p1 + QO), m1h = rd_u64(p1 + QO + 8);
        __mmask16 k00 = (__mmask16)(m0l),       k01 = (__mmask16)(m0l >> 16);
        __mmask16 k02 = (__mmask16)(m0l >> 32), k03 = (__mmask16)(m0l >> 48);
        __mmask16 k04 = (__mmask16)(m0h),       k05 = (__mmask16)(m0h >> 16);
        __mmask16 k06 = (__mmask16)(m0h >> 32), k07 = (__mmask16)(m0h >> 48);
        __mmask16 k10 = (__mmask16)(m1l),       k11 = (__mmask16)(m1l >> 16);
        __mmask16 k12 = (__mmask16)(m1l >> 32), k13 = (__mmask16)(m1l >> 48);
        __mmask16 k14 = (__mmask16)(m1h),       k15 = (__mmask16)(m1h >> 16);
        __mmask16 k16 = (__mmask16)(m1h >> 32), k17 = (__mmask16)(m1h >> 48);
        for (int m = 0; m < M; ++m) {
            const float* xb = vps[m]->x + (b << 7);
            __m512 x0 = _mm512_loadu_ps(xb + 0),   x1 = _mm512_loadu_ps(xb + 16);
            __m512 x2 = _mm512_loadu_ps(xb + 32),  x3 = _mm512_loadu_ps(xb + 48);
            __m512 x4 = _mm512_loadu_ps(xb + 64),  x5 = _mm512_loadu_ps(xb + 80);
            __m512 x6 = _mm512_loadu_ps(xb + 96),  x7 = _mm512_loadu_ps(xb + 112);

            __m512 a0 = _mm512_maskz_mov_ps(k00, x0), c0 = _mm512_maskz_mov_ps(k01, x1);
            a0 = _mm512_mask_add_ps(a0, k02, a0, x2); c0 = _mm512_mask_add_ps(c0, k03, c0, x3);
            a0 = _mm512_mask_add_ps(a0, k04, a0, x4); c0 = _mm512_mask_add_ps(c0, k05, c0, x5);
            a0 = _mm512_mask_add_ps(a0, k06, a0, x6); c0 = _mm512_mask_add_ps(c0, k07, c0, x7);
            r0[m] = _mm512_fmadd_ps(vd0, _mm512_add_ps(a0, c0), r0[m]);
            b0[m] -= d0 * vps[m]->sum128[b];

            __m512 a1 = _mm512_maskz_mov_ps(k10, x0), c1 = _mm512_maskz_mov_ps(k11, x1);
            a1 = _mm512_mask_add_ps(a1, k12, a1, x2); c1 = _mm512_mask_add_ps(c1, k13, c1, x3);
            a1 = _mm512_mask_add_ps(a1, k14, a1, x4); c1 = _mm512_mask_add_ps(c1, k15, c1, x5);
            a1 = _mm512_mask_add_ps(a1, k16, a1, x6); c1 = _mm512_mask_add_ps(c1, k17, c1, x7);
            r1[m] = _mm512_fmadd_ps(vd1, _mm512_add_ps(a1, c1), r1[m]);
            b1[m] -= d1 * vps[m]->sum128[b];
        }
    }
    for (int m = 0; m < M; ++m) {
        out0[m] = 2.0f * _mm512_reduce_add_ps(r0[m]) + b0[m];
        out1[m] = 2.0f * _mm512_reduce_add_ps(r1[m]) + b1[m];
    }
#else
    for (int m = 0; m < M; ++m) {
        if constexpr (GpuPacked) dot2_gpu_packed_q1_0(s0, s1, *vps[m], out0[m], out1[m]);
        else                     dot2_q1_0(s0, s1, *vps[m], out0[m], out1[m]);
    }
#endif
}

// Multi-token (compile-time M = 2, 3, 4, 5, 6, 8) fused 2-row AVX-512 VNNI IQ2_XXS (hoisted vdl!)
template<int M, bool GpuPacked = false>
static inline void dot2M_iq2_xxs_t(const uint8_t* s0, const uint8_t* s1,
                                   const VecPrep* const* vps,
                                   float* out0, float* out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr size_t BS = GpuPacked ? 68u : 66u;
    constexpr size_t QO = GpuPacked ? 4u : 2u;
    int nb = vps[0]->K >> 8;
    __m512 racc[M];
    for (int m = 0; m < M; ++m) racc[m] = _mm512_setzero_ps();
    const __m512i vzero = _mm512_setzero_si512();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * BS;
        const uint8_t* p1 = s1 + (size_t)b * BS;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + BS), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + BS), _MM_HINT_T0); }
        float d0 = (GpuPacked ? rd_f32(p0) : fp16_to_f32_fast(rd_u16(p0))) * 0.25f;
        float d1 = (GpuPacked ? rd_f32(p1) : fp16_to_f32_fast(rd_u16(p1))) * 0.25f;
        const uint8_t *qs0 = p0 + QO, *qs1 = p1 + QO;
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            uint32_t a00 = rd_u32(qs0 + ib * 8), a01 = rd_u32(qs0 + ib * 8 + 4);
            uint32_t a10 = rd_u32(qs1 + ib * 8), a11 = rd_u32(qs1 + ib * 8 + 4);
            uint32_t m0 = (uint32_t)ksigns_iq2xs[a01 & 127u] | ((uint32_t)ksigns_iq2xs[(a01 >> 7) & 127u] << 8)
                        | ((uint32_t)ksigns_iq2xs[(a01 >> 14) & 127u] << 16) | ((uint32_t)ksigns_iq2xs[(a01 >> 21) & 127u] << 24);
            uint32_t m1 = (uint32_t)ksigns_iq2xs[a11 & 127u] | ((uint32_t)ksigns_iq2xs[(a11 >> 7) & 127u] << 8)
                        | ((uint32_t)ksigns_iq2xs[(a11 >> 14) & 127u] << 16) | ((uint32_t)ksigns_iq2xs[(a11 >> 21) & 127u] << 24);
            __mmask64 smask = (uint64_t)m0 | ((uint64_t)m1 << 32);
            __m256i g0 = load4_u64_tbl(iq2xxs_grid, (a00 >> 0) & 0xFFu, (a00 >> 8) & 0xFFu, (a00 >> 16) & 0xFFu, (a00 >> 24) & 0xFFu);
            __m256i g1 = load4_u64_tbl(iq2xxs_grid, (a10 >> 0) & 0xFFu, (a10 >> 8) & 0xFFu, (a10 >> 16) & 0xFFu, (a10 >> 24) & 0xFFu);
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m512 vdl = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0 * (0.5f + (float)(a01 >> 28)))),
                                            _mm256_set1_ps(d1 * (0.5f + (float)(a11 >> 28))), 1);
            for (int m = 0; m < M; ++m) {
                const VecPrep& vp = *vps[m];
                __m256i x256 = _mm256_load_si256((const __m256i*)(vp.xq + (b32 << 5)));
                __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
                __m512i vxs = _mm512_mask_sub_epi8(vx, smask, vzero, vx);
                __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vxs);
                racc[m] = _mm512_fmadd_ps(_mm512_mul_ps(vdl, _mm512_set1_ps(vp.xsc[b32])), _mm512_cvtepi32_ps(dp), racc[m]);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        out0[m] = hsum8_ps(_mm512_castps512_ps256(racc[m]));
        out1[m] = hsum8_ps(_mm512_extractf32x8_ps(racc[m], 1));
    }
#else
    for (int m = 0; m < M; ++m) {
        if constexpr (GpuPacked) dot2_gpu_packed_iq2_xxs(s0, s1, *vps[m], out0[m], out1[m]);
        else                     dot2_iq2_xxs(s0, s1, *vps[m], out0[m], out1[m]);
    }
#endif
}

// Multi-token (compile-time M = 2, 3, 4, 5, 6, 8) fused 2-row AVX-512 VNNI IQ2_XS (hoisted vdl!)
template<int M, bool GpuPacked = false>
static inline void dot2M_iq2_xs_t(const uint8_t* s0, const uint8_t* s1,
                                  const VecPrep* const* vps,
                                  float* out0, float* out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr size_t BS = GpuPacked ? 76u : 74u;
    constexpr size_t QO = GpuPacked ? 4u : 2u;
    constexpr size_t SO = GpuPacked ? 68u : 66u;
    int nb = vps[0]->K >> 8;
    __m512 racc[M];
    for (int m = 0; m < M; ++m) racc[m] = _mm512_setzero_ps();
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vperm4 = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * BS;
        const uint8_t* p1 = s1 + (size_t)b * BS;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + BS), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + BS), _MM_HINT_T0); }
        float d0 = (GpuPacked ? rd_f32(p0) : fp16_to_f32_fast(rd_u16(p0))) * 0.25f;
        float d1 = (GpuPacked ? rd_f32(p1) : fp16_to_f32_fast(rd_u16(p1))) * 0.25f;
        const uint8_t *qs0 = p0 + QO, *sc0 = p0 + SO;
        const uint8_t *qs1 = p1 + QO, *sc1 = p1 + SO;
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            uint64_t qw0 = rd_u64(qs0 + ib * 8), qw1 = rd_u64(qs1 + ib * 8);
            uint32_t q00 = (uint32_t)(qw0 & 0xFFFFu), q01 = (uint32_t)((qw0 >> 16) & 0xFFFFu);
            uint32_t q02 = (uint32_t)((qw0 >> 32) & 0xFFFFu), q03 = (uint32_t)(qw0 >> 48);
            uint32_t q10 = (uint32_t)(qw1 & 0xFFFFu), q11 = (uint32_t)((qw1 >> 16) & 0xFFFFu);
            uint32_t q12 = (uint32_t)((qw1 >> 32) & 0xFFFFu), q13 = (uint32_t)(qw1 >> 48);
            uint32_t m0 = (uint32_t)ksigns_iq2xs[q00 >> 9] | ((uint32_t)ksigns_iq2xs[q01 >> 9] << 8)
                        | ((uint32_t)ksigns_iq2xs[q02 >> 9] << 16) | ((uint32_t)ksigns_iq2xs[q03 >> 9] << 24);
            uint32_t m1 = (uint32_t)ksigns_iq2xs[q10 >> 9] | ((uint32_t)ksigns_iq2xs[q11 >> 9] << 8)
                        | ((uint32_t)ksigns_iq2xs[q12 >> 9] << 16) | ((uint32_t)ksigns_iq2xs[q13 >> 9] << 24);
            __mmask64 smask = (uint64_t)m0 | ((uint64_t)m1 << 32);
            __m256i g0 = load4_u64_tbl(iq2xs_grid, q00 & 511u, q01 & 511u, q02 & 511u, q03 & 511u);
            __m256i g1 = load4_u64_tbl(iq2xs_grid, q10 & 511u, q11 & 511u, q12 & 511u, q13 & 511u);
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m128 sc_base = _mm_set_ps(d1 * (0.5f + (float)(sc1[ib] >> 4)), d1 * (0.5f + (float)(sc1[ib] & 0x0F)),
                                        d0 * (0.5f + (float)(sc0[ib] >> 4)), d0 * (0.5f + (float)(sc0[ib] & 0x0F)));
            __m512 vdl = _mm512_permutexvar_ps(vperm4, _mm512_castps128_ps512(sc_base));
            for (int m = 0; m < M; ++m) {
                const VecPrep& vp = *vps[m];
                __m256i x256 = _mm256_load_si256((const __m256i*)(vp.xq + (b32 << 5)));
                __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
                __m512i vxs = _mm512_mask_sub_epi8(vx, smask, vzero, vx);
                __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vxs);
                racc[m] = _mm512_fmadd_ps(_mm512_mul_ps(vdl, _mm512_set1_ps(vp.xsc[b32])), _mm512_cvtepi32_ps(dp), racc[m]);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        out0[m] = hsum8_ps(_mm512_castps512_ps256(racc[m]));
        out1[m] = hsum8_ps(_mm512_extractf32x8_ps(racc[m], 1));
    }
#else
    for (int m = 0; m < M; ++m) {
        if constexpr (GpuPacked) dot2_gpu_packed_iq2_xs(s0, s1, *vps[m], out0[m], out1[m]);
        else                     dot2_iq2_xs(s0, s1, *vps[m], out0[m], out1[m]);
    }
#endif
}

template<bool GpuPacked = false>
static inline void dot2M_q1_0_impl(const uint8_t* s0, const uint8_t* s1, const VecPrep* const* vps, int M, float* out0, float* out1) {
    int off = 0;
    while (M - off >= 8) { dot2M_q1_0_t<8, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); off += 8; }
    switch (M - off) {
        case 7: dot2M_q1_0_t<4, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); dot2M_q1_0_t<3, GpuPacked>(s0, s1, vps + off + 4, out0 + off + 4, out1 + off + 4); break;
        case 6: dot2M_q1_0_t<6, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 5: dot2M_q1_0_t<5, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 4: dot2M_q1_0_t<4, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 3: dot2M_q1_0_t<3, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 2: dot2M_q1_0_t<2, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 1: if constexpr (GpuPacked) dot2_gpu_packed_q1_0(s0, s1, *vps[off], out0[off], out1[off]); else dot2_q1_0(s0, s1, *vps[off], out0[off], out1[off]); break;
        default: break;
    }
}
template<bool GpuPacked = false>
static inline void dot2M_iq1_s_impl(const uint8_t* s0, const uint8_t* s1, const VecPrep* const* vps, int M, float* out0, float* out1) {
    int off = 0;
    while (M - off >= 8) { dot2M_iq1_s_t<8, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); off += 8; }
    switch (M - off) {
        case 7: dot2M_iq1_s_t<4, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); dot2M_iq1_s_t<3, GpuPacked>(s0, s1, vps + off + 4, out0 + off + 4, out1 + off + 4); break;
        case 6: dot2M_iq1_s_t<6, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 5: dot2M_iq1_s_t<5, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 4: dot2M_iq1_s_t<4, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 3: dot2M_iq1_s_t<3, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 2: dot2M_iq1_s_t<2, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 1: if constexpr (GpuPacked) dot2_gpu_packed_iq1_s(s0, s1, *vps[off], out0[off], out1[off]); else dot2_iq1_s(s0, s1, *vps[off], out0[off], out1[off]); break;
        default: break;
    }
}
static inline void dot2M_iq1_m(const uint8_t* s0, const uint8_t* s1, const VecPrep* const* vps, int M, float* out0, float* out1) {
    int off = 0;
    while (M - off >= 8) { dot2M_iq1_m_t<8>(s0, s1, vps + off, out0 + off, out1 + off); off += 8; }
    switch (M - off) {
        case 7: dot2M_iq1_m_t<4>(s0, s1, vps + off, out0 + off, out1 + off); dot2M_iq1_m_t<3>(s0, s1, vps + off + 4, out0 + off + 4, out1 + off + 4); break;
        case 6: dot2M_iq1_m_t<6>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 5: dot2M_iq1_m_t<5>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 4: dot2M_iq1_m_t<4>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 3: dot2M_iq1_m_t<3>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 2: dot2M_iq1_m_t<2>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 1: dot2_iq1_m(s0, s1, *vps[off], out0[off], out1[off]); break;
        default: break;
    }
}
template<bool GpuPacked = false>
static inline void dot2M_iq2_xxs_impl(const uint8_t* s0, const uint8_t* s1, const VecPrep* const* vps, int M, float* out0, float* out1) {
    int off = 0;
    while (M - off >= 8) { dot2M_iq2_xxs_t<8, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); off += 8; }
    switch (M - off) {
        case 7: dot2M_iq2_xxs_t<4, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); dot2M_iq2_xxs_t<3, GpuPacked>(s0, s1, vps + off + 4, out0 + off + 4, out1 + off + 4); break;
        case 6: dot2M_iq2_xxs_t<6, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 5: dot2M_iq2_xxs_t<5, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 4: dot2M_iq2_xxs_t<4, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 3: dot2M_iq2_xxs_t<3, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 2: dot2M_iq2_xxs_t<2, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 1: if constexpr (GpuPacked) dot2_gpu_packed_iq2_xxs(s0, s1, *vps[off], out0[off], out1[off]); else dot2_iq2_xxs(s0, s1, *vps[off], out0[off], out1[off]); break;
        default: break;
    }
}
template<bool GpuPacked = false>
static inline void dot2M_iq2_xs_impl(const uint8_t* s0, const uint8_t* s1, const VecPrep* const* vps, int M, float* out0, float* out1) {
    int off = 0;
    while (M - off >= 8) { dot2M_iq2_xs_t<8, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); off += 8; }
    switch (M - off) {
        case 7: dot2M_iq2_xs_t<4, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); dot2M_iq2_xs_t<3, GpuPacked>(s0, s1, vps + off + 4, out0 + off + 4, out1 + off + 4); break;
        case 6: dot2M_iq2_xs_t<6, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 5: dot2M_iq2_xs_t<5, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 4: dot2M_iq2_xs_t<4, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 3: dot2M_iq2_xs_t<3, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 2: dot2M_iq2_xs_t<2, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 1: if constexpr (GpuPacked) dot2_gpu_packed_iq2_xs(s0, s1, *vps[off], out0[off], out1[off]); else dot2_iq2_xs(s0, s1, *vps[off], out0[off], out1[off]); break;
        default: break;
    }
}
static inline void dot2M_q1_0(const uint8_t* s0, const uint8_t* s1, const VecPrep* const* vps, int M, float* out0, float* out1) { dot2M_q1_0_impl<false>(s0, s1, vps, M, out0, out1); }
static inline void dot2M_iq1_s(const uint8_t* s0, const uint8_t* s1, const VecPrep* const* vps, int M, float* out0, float* out1) { dot2M_iq1_s_impl<false>(s0, s1, vps, M, out0, out1); }
static inline void dot2M_iq2_xxs(const uint8_t* s0, const uint8_t* s1, const VecPrep* const* vps, int M, float* out0, float* out1) { dot2M_iq2_xxs_impl<false>(s0, s1, vps, M, out0, out1); }
static inline void dot2M_iq2_xs(const uint8_t* s0, const uint8_t* s1, const VecPrep* const* vps, int M, float* out0, float* out1) { dot2M_iq2_xs_impl<false>(s0, s1, vps, M, out0, out1); }

// ============================================================================
// Direct CPU AVX-512 Kernels on GPU-Packed HOST_CACHED Slabs (Zero RAM Duplication!)
// GPU-packed block layouts: Q1_0=20B(f32 d+16B), IQ1_S=52B(f32 d+48B),
//   IQ1_M=56B(same as disk), IQ2_XXS=68B(f32 d+64B), IQ2_XS=76B(f32 d+72B).
// ============================================================================
static inline void dot2_gpu_packed_q1_0(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const int16_t* xq = vp.xq16;
    const float* xsc = vp.xsc16;
    int nb = vp.K >> 7;
    __m512 r0 = _mm512_setzero_ps(), r1 = _mm512_setzero_ps();
    const __m512i vp1 = _mm512_set1_epi16(1), vm1 = _mm512_set1_epi16(-1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 20;
        const uint8_t* p1 = s1 + (size_t)b * 20;
        if (b + 2 < nb) { _mm_prefetch((const char*)(p0 + 40), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 40), _MM_HINT_T0); }
        float xs = xsc[b];
        float d0 = rd_f32(p0) * xs, d1 = rd_f32(p1) * xs;
        uint64_t m0l = rd_u64(p0 + 4), m0h = rd_u64(p0 + 12);
        uint64_t m1l = rd_u64(p1 + 4), m1h = rd_u64(p1 + 12);
        const int16_t* xb = xq + (b << 7);
        __m512i x0 = _mm512_load_si512((const __m512i*)(xb + 0));
        __m512i x1 = _mm512_load_si512((const __m512i*)(xb + 32));
        __m512i x2 = _mm512_load_si512((const __m512i*)(xb + 64));
        __m512i x3 = _mm512_load_si512((const __m512i*)(xb + 96));

        __m512i a0 = _mm512_madd_epi16(_mm512_mask_blend_epi16((__mmask32)m0l, vm1, vp1), x0);
        __m512i c0 = _mm512_madd_epi16(_mm512_mask_blend_epi16((__mmask32)(m0l >> 32), vm1, vp1), x1);
        a0 = _mm512_dpwssd_epi32(a0, _mm512_mask_blend_epi16((__mmask32)m0h, vm1, vp1), x2);
        c0 = _mm512_dpwssd_epi32(c0, _mm512_mask_blend_epi16((__mmask32)(m0h >> 32), vm1, vp1), x3);
        r0 = _mm512_fmadd_ps(_mm512_set1_ps(d0), _mm512_cvtepi32_ps(_mm512_add_epi32(a0, c0)), r0);

        __m512i a1 = _mm512_madd_epi16(_mm512_mask_blend_epi16((__mmask32)m1l, vm1, vp1), x0);
        __m512i c1 = _mm512_madd_epi16(_mm512_mask_blend_epi16((__mmask32)(m1l >> 32), vm1, vp1), x1);
        a1 = _mm512_dpwssd_epi32(a1, _mm512_mask_blend_epi16((__mmask32)m1h, vm1, vp1), x2);
        c1 = _mm512_dpwssd_epi32(c1, _mm512_mask_blend_epi16((__mmask32)(m1h >> 32), vm1, vp1), x3);
        r1 = _mm512_fmadd_ps(_mm512_set1_ps(d1), _mm512_cvtepi32_ps(_mm512_add_epi32(a1, c1)), r1);
    }
    out0 = _mm512_reduce_add_ps(r0);
    out1 = _mm512_reduce_add_ps(r1);
#elif defined(__AVX512F__)
    const float* x = vp.x;
    const float* s128 = vp.sum128;
    int nb = vp.K >> 7;
    __m512 r0a = _mm512_setzero_ps(), r0b = _mm512_setzero_ps();
    __m512 r1a = _mm512_setzero_ps(), r1b = _mm512_setzero_ps();
    float b0 = 0.0f, b1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 20;
        const uint8_t* p1 = s1 + (size_t)b * 20;
        if (b + 2 < nb) { _mm_prefetch((const char*)(p0 + 40), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 40), _MM_HINT_T0); }
        float d0 = rd_f32(p0), d1 = rd_f32(p1);
        uint64_t m0l = rd_u64(p0 + 4), m0h = rd_u64(p0 + 12);
        uint64_t m1l = rd_u64(p1 + 4), m1h = rd_u64(p1 + 12);
        const float* xb = x + (b << 7);
        __m512 x0 = _mm512_loadu_ps(xb + 0),   x1 = _mm512_loadu_ps(xb + 16);
        __m512 x2 = _mm512_loadu_ps(xb + 32),  x3 = _mm512_loadu_ps(xb + 48);
        __m512 x4 = _mm512_loadu_ps(xb + 64),  x5 = _mm512_loadu_ps(xb + 80);
        __m512 x6 = _mm512_loadu_ps(xb + 96),  x7 = _mm512_loadu_ps(xb + 112);

        __m512 a0 = _mm512_maskz_mov_ps((__mmask16)(m0l),       x0);
        __m512 c0 = _mm512_maskz_mov_ps((__mmask16)(m0l >> 16), x1);
        a0 = _mm512_mask_add_ps(a0, (__mmask16)(m0l >> 32), a0, x2);
        c0 = _mm512_mask_add_ps(c0, (__mmask16)(m0l >> 48), c0, x3);
        a0 = _mm512_mask_add_ps(a0, (__mmask16)(m0h),       a0, x4);
        c0 = _mm512_mask_add_ps(c0, (__mmask16)(m0h >> 16), c0, x5);
        a0 = _mm512_mask_add_ps(a0, (__mmask16)(m0h >> 32), a0, x6);
        c0 = _mm512_mask_add_ps(c0, (__mmask16)(m0h >> 48), c0, x7);
        __m512 vd0 = _mm512_set1_ps(d0);
        r0a = _mm512_fmadd_ps(vd0, a0, r0a);
        r0b = _mm512_fmadd_ps(vd0, c0, r0b);
        b0 -= d0 * s128[b];

        __m512 a1 = _mm512_maskz_mov_ps((__mmask16)(m1l),       x0);
        __m512 c1 = _mm512_maskz_mov_ps((__mmask16)(m1l >> 16), x1);
        a1 = _mm512_mask_add_ps(a1, (__mmask16)(m1l >> 32), a1, x2);
        c1 = _mm512_mask_add_ps(c1, (__mmask16)(m1l >> 48), c1, x3);
        a1 = _mm512_mask_add_ps(a1, (__mmask16)(m1h),       a1, x4);
        c1 = _mm512_mask_add_ps(c1, (__mmask16)(m1h >> 16), c1, x5);
        a1 = _mm512_mask_add_ps(a1, (__mmask16)(m1h >> 32), a1, x6);
        c1 = _mm512_mask_add_ps(c1, (__mmask16)(m1h >> 48), c1, x7);
        __m512 vd1 = _mm512_set1_ps(d1);
        r1a = _mm512_fmadd_ps(vd1, a1, r1a);
        r1b = _mm512_fmadd_ps(vd1, c1, r1b);
        b1 -= d1 * s128[b];
    }
    out0 = 2.0f * _mm512_reduce_add_ps(_mm512_add_ps(r0a, r0b)) + b0;
    out1 = 2.0f * _mm512_reduce_add_ps(_mm512_add_ps(r1a, r1b)) + b1;
#else
    auto one = [&](const uint8_t* src) {
        float tot = 0.0f;
        int nb = vp.K >> 7;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 20;
            float d = rd_f32(bp);
            const uint8_t* qs = bp + 4;
            const float* xb = vp.x + (b << 7);
            float sp = 0.0f;
            for (int j = 0; j < 128; ++j) if ((qs[j >> 3] >> (j & 7)) & 1) sp += xb[j];
            tot += d * (2.0f * sp - vp.sum128[b]);
        }
        return tot;
    };
    out0 = one(s0); out1 = one(s1);
#endif
}

static inline void dot2_gpu_packed_iq1_s(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const uint64_t* gu = iq1s_f32_table().g_u8;
    const int8_t* xq = vp.xq;
    const float* xsc = vp.xsc;
    const float* s32 = vp.sum32;
    const float* qb32 = vp.qbias32;
    int nb = vp.K >> 8;
    __m512 racc = _mm512_setzero_ps();
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vperm2 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    float da0 = 0.0f, da1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 52;
        const uint8_t* p1 = s1 + (size_t)b * 52;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + 52), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 52), _MM_HINT_T0); }
        float d0 = rd_f32(p0), d1 = rd_f32(p1);
        const uint8_t* qs0 = p0 + 4; const uint8_t* qh0 = p0 + 36;
        const uint8_t* qs1 = p1 + 4; const uint8_t* qh1 = p1 + 36;
        __m512 bacc = _mm512_setzero_ps();
        float bd0 = 0.0f, bd1 = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            __m256i x256 = _mm256_load_si256((const __m256i*)(xq + (b32 << 5)));
            __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
            float xs = xsc[b32];
            float qbias = qb32[b32];
            float sx = s32[b32];
            uint16_t h0 = rd_u16(qh0 + ib * 2);
            uint16_t h1 = rd_u16(qh1 + ib * 2);
            float sc0 = (float)(2 * ((h0 >> 12) & 7) + 1);
            float sc1 = (float)(2 * ((h1 >> 12) & 7) + 1);
            __m256i g0 = load4_u64_tbl(gu, qs0[0] | (((h0 >> 0) & 7u) << 8), qs0[1] | (((h0 >> 3) & 7u) << 8),
                                           qs0[2] | (((h0 >> 6) & 7u) << 8), qs0[3] | (((h0 >> 9) & 7u) << 8));
            __m256i g1 = load4_u64_tbl(gu, qs1[0] | (((h1 >> 0) & 7u) << 8), qs1[1] | (((h1 >> 3) & 7u) << 8),
                                           qs1[2] | (((h1 >> 6) & 7u) << 8), qs1[3] | (((h1 >> 9) & 7u) << 8));
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vx);
            __m128 sc2 = _mm_mul_ps(_mm_set_ps(0.f, 0.f, sc1, sc0), _mm_set1_ps(xs));
            __m512 vs = _mm512_permutexvar_ps(vperm2, _mm512_castps128_ps512(sc2));
            bacc = _mm512_fmadd_ps(vs, _mm512_cvtepi32_ps(dp), bacc);
            bd0 += sc0 * (kDeltaSign[h0 >> 15] * sx - qbias);
            bd1 += sc1 * (kDeltaSign[h1 >> 15] * sx - qbias);
            qs0 += 4; qs1 += 4;
        }
        __m512 vd = _mm512_permutexvar_ps(vperm2, _mm512_castps128_ps512(_mm_set_ps(0.f, 0.f, d1, d0)));
        racc = _mm512_fmadd_ps(vd, bacc, racc);
        da0 += d0 * bd0;
        da1 += d1 * bd1;
    }
    out0 = hsum8_ps(_mm512_castps512_ps256(racc)) + da0;
    out1 = hsum8_ps(_mm512_extractf32x8_ps(racc, 1)) + da1;
#else
    auto one = [&](const uint8_t* src) {
        float tot = 0.0f; int nb = vp.K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 52;
            float d = rd_f32(bp); const uint8_t* qs = bp + 4; const uint8_t* qh = bp + 36;
            const float* xb = vp.x + (b << 8);
            float ba = 0.0f;
            for (int ib = 0; ib < 8; ++ib) {
                uint16_t h = rd_u16(qh + ib * 2);
                float sc = (float)(2 * ((h >> 12) & 7) + 1);
                float sub = ((h & 0x8000u) ? -0.125f : 0.125f) * vp.sum32[b * 8 + ib];
                for (int l = 0; l < 4; ++l) {
                    const int8_t* g = (const int8_t*)(iq1s_grid + (qs[l] | (((h >> (3 * l)) & 7u) << 8)));
                    const float* xl = xb + (ib << 5) + (l << 3);
                    for (int j = 0; j < 8; ++j) sub += (float)g[j] * xl[j];
                }
                ba += sc * sub; qs += 4;
            }
            tot += d * ba;
        }
        return tot;
    };
    out0 = one(s0); out1 = one(s1);
#endif
}

static inline void dot2_gpu_packed_iq2_xxs(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const int8_t* xq = vp.xq;
    const float* xsc = vp.xsc;
    int nb = vp.K >> 8;
    __m512 racc = _mm512_setzero_ps();
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vperm2 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 68;
        const uint8_t* p1 = s1 + (size_t)b * 68;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + 68), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 68), _MM_HINT_T0); }
        float d0 = rd_f32(p0) * 0.25f, d1 = rd_f32(p1) * 0.25f;
        const uint8_t *qs0 = p0 + 4, *qs1 = p1 + 4;
        __m512 bacc = _mm512_setzero_ps();
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            __m256i x256 = _mm256_load_si256((const __m256i*)(xq + (b32 << 5)));
            __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
            float xs = xsc[b32];
            uint32_t a00 = rd_u32(qs0 + ib * 8), a01 = rd_u32(qs0 + ib * 8 + 4);
            uint32_t a10 = rd_u32(qs1 + ib * 8), a11 = rd_u32(qs1 + ib * 8 + 4);
            uint32_t m0 = (uint32_t)ksigns_iq2xs[a01 & 127u] | ((uint32_t)ksigns_iq2xs[(a01 >> 7) & 127u] << 8)
                        | ((uint32_t)ksigns_iq2xs[(a01 >> 14) & 127u] << 16) | ((uint32_t)ksigns_iq2xs[(a01 >> 21) & 127u] << 24);
            uint32_t m1 = (uint32_t)ksigns_iq2xs[a11 & 127u] | ((uint32_t)ksigns_iq2xs[(a11 >> 7) & 127u] << 8)
                        | ((uint32_t)ksigns_iq2xs[(a11 >> 14) & 127u] << 16) | ((uint32_t)ksigns_iq2xs[(a11 >> 21) & 127u] << 24);
            __mmask64 smask = (uint64_t)m0 | ((uint64_t)m1 << 32);
            __m512i vxs = _mm512_mask_sub_epi8(vx, smask, vzero, vx);
            __m256i g0 = load4_u64_tbl(iq2xxs_grid, (a00 >> 0) & 0xFFu, (a00 >> 8) & 0xFFu, (a00 >> 16) & 0xFFu, (a00 >> 24) & 0xFFu);
            __m256i g1 = load4_u64_tbl(iq2xxs_grid, (a10 >> 0) & 0xFFu, (a10 >> 8) & 0xFFu, (a10 >> 16) & 0xFFu, (a10 >> 24) & 0xFFu);
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vxs);
            __m128 sc2 = _mm_mul_ps(_mm_set_ps(0.f, 0.f, 0.5f + (float)(a11 >> 28), 0.5f + (float)(a01 >> 28)), _mm_set1_ps(xs));
            __m512 vs = _mm512_permutexvar_ps(vperm2, _mm512_castps128_ps512(sc2));
            bacc = _mm512_fmadd_ps(vs, _mm512_cvtepi32_ps(dp), bacc);
        }
        __m512 vd = _mm512_permutexvar_ps(vperm2, _mm512_castps128_ps512(_mm_set_ps(0.f, 0.f, d1, d0)));
        racc = _mm512_fmadd_ps(vd, bacc, racc);
    }
    out0 = hsum8_ps(_mm512_castps512_ps256(racc));
    out1 = hsum8_ps(_mm512_extractf32x8_ps(racc, 1));
#else
    auto one = [&](const uint8_t* src) {
        float tot = 0.0f; int nb = vp.K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 68;
            float d = rd_f32(bp) * 0.25f; const uint8_t* qs = bp + 4;
            const float* xb = vp.x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t a0 = rd_u32(qs + ib * 8), a1 = rd_u32(qs + ib * 8 + 4);
                float db = d * (0.5f + (float)(a1 >> 28));
                float sub = 0.0f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t* g = (const uint8_t*)(iq2xxs_grid + ((a0 >> (8 * l)) & 0xFFu));
                    uint8_t sg = ksigns_iq2xs[(a1 >> (7 * l)) & 127u];
                    const float* xl = xb + (ib << 5) + (l << 3);
                    for (int j = 0; j < 8; ++j) sub += (float)g[j] * ((sg & kmask_iq2xs[j]) ? -xl[j] : xl[j]);
                }
                tot += db * sub;
            }
        }
        return tot;
    };
    out0 = one(s0); out1 = one(s1);
#endif
}

static inline void dot2_gpu_packed_iq2_xs(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const int8_t* xq = vp.xq;
    const float* xsc = vp.xsc;
    int nb = vp.K >> 8;
    __m512 racc = _mm512_setzero_ps();
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vperm4 = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i vperm2 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 76;
        const uint8_t* p1 = s1 + (size_t)b * 76;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + 76), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 76), _MM_HINT_T0); }
        float d0 = rd_f32(p0) * 0.25f, d1 = rd_f32(p1) * 0.25f;
        const uint8_t *qs0 = p0 + 4, *sc0 = p0 + 68;
        const uint8_t *qs1 = p1 + 4, *sc1 = p1 + 68;
        __m512 bacc = _mm512_setzero_ps();
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            __m256i x256 = _mm256_load_si256((const __m256i*)(xq + (b32 << 5)));
            __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
            float xs = xsc[b32];
            uint64_t qw0 = rd_u64(qs0 + ib * 8), qw1 = rd_u64(qs1 + ib * 8);
            uint32_t q00 = (uint32_t)(qw0 & 0xFFFFu), q01 = (uint32_t)((qw0 >> 16) & 0xFFFFu);
            uint32_t q02 = (uint32_t)((qw0 >> 32) & 0xFFFFu), q03 = (uint32_t)(qw0 >> 48);
            uint32_t q10 = (uint32_t)(qw1 & 0xFFFFu), q11 = (uint32_t)((qw1 >> 16) & 0xFFFFu);
            uint32_t q12 = (uint32_t)((qw1 >> 32) & 0xFFFFu), q13 = (uint32_t)(qw1 >> 48);
            uint32_t m0 = (uint32_t)ksigns_iq2xs[q00 >> 9] | ((uint32_t)ksigns_iq2xs[q01 >> 9] << 8)
                        | ((uint32_t)ksigns_iq2xs[q02 >> 9] << 16) | ((uint32_t)ksigns_iq2xs[q03 >> 9] << 24);
            uint32_t m1 = (uint32_t)ksigns_iq2xs[q10 >> 9] | ((uint32_t)ksigns_iq2xs[q11 >> 9] << 8)
                        | ((uint32_t)ksigns_iq2xs[q12 >> 9] << 16) | ((uint32_t)ksigns_iq2xs[q13 >> 9] << 24);
            __mmask64 smask = (uint64_t)m0 | ((uint64_t)m1 << 32);
            __m512i vxs = _mm512_mask_sub_epi8(vx, smask, vzero, vx);
            __m256i g0 = load4_u64_tbl(iq2xs_grid, q00 & 511u, q01 & 511u, q02 & 511u, q03 & 511u);
            __m256i g1 = load4_u64_tbl(iq2xs_grid, q10 & 511u, q11 & 511u, q12 & 511u, q13 & 511u);
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vxs);
            __m128 sc4 = _mm_mul_ps(_mm_set_ps(0.5f + (float)(sc1[ib] >> 4), 0.5f + (float)(sc1[ib] & 0x0F),
                                               0.5f + (float)(sc0[ib] >> 4), 0.5f + (float)(sc0[ib] & 0x0F)),
                                    _mm_set1_ps(xs));
            __m512 vs = _mm512_permutexvar_ps(vperm4, _mm512_castps128_ps512(sc4));
            bacc = _mm512_fmadd_ps(vs, _mm512_cvtepi32_ps(dp), bacc);
        }
        __m512 vd = _mm512_permutexvar_ps(vperm2, _mm512_castps128_ps512(_mm_set_ps(0.f, 0.f, d1, d0)));
        racc = _mm512_fmadd_ps(vd, bacc, racc);
    }
    out0 = hsum8_ps(_mm512_castps512_ps256(racc));
    out1 = hsum8_ps(_mm512_extractf32x8_ps(racc, 1));
#else
    auto one = [&](const uint8_t* src) {
        float tot = 0.0f; int nb = vp.K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 76;
            float d = rd_f32(bp) * 0.25f; const uint8_t* qs = bp + 4; const uint8_t* sc = bp + 68;
            const float* xb = vp.x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                float db[2] = { d * (0.5f + (float)(sc[ib] & 0x0F)), d * (0.5f + (float)(sc[ib] >> 4)) };
                for (int l = 0; l < 4; ++l) {
                    uint16_t qv = rd_u16(qs + (ib * 4 + l) * 2);
                    const uint8_t* g = (const uint8_t*)(iq2xs_grid + (qv & 511u));
                    uint8_t sg = ksigns_iq2xs[qv >> 9];
                    const float* xl = xb + (ib << 5) + (l << 3);
                    float sub = 0.0f;
                    for (int j = 0; j < 8; ++j) sub += (float)g[j] * ((sg & kmask_iq2xs[j]) ? -xl[j] : xl[j]);
                    tot += db[l >> 1] * sub;
                }
            }
        }
        return tot;
    };
    out0 = one(s0); out1 = one(s1);
#endif
}

static inline void dot2_iq2_s(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const int8_t* xq = vp.xq;
    const float* xsc = vp.xsc;
    int nb = vp.K >> 8;
    __m512 racc = _mm512_setzero_ps();
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vperm4 = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i vperm2 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 82;
        const uint8_t* p1 = s1 + (size_t)b * 82;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + 82), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 82), _MM_HINT_T0); }
        float d0 = fp16_to_f32_fast(rd_u16(p0)) * 0.25f;
        float d1 = fp16_to_f32_fast(rd_u16(p1)) * 0.25f;
        const uint8_t *qs0 = p0 + 2, *sg0 = p0 + 34, *qh0 = p0 + 66, *sc0 = p0 + 74;
        const uint8_t *qs1 = p1 + 2, *sg1 = p1 + 34, *qh1 = p1 + 66, *sc1 = p1 + 74;
        __m512 bacc = _mm512_setzero_ps();
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            __m256i x256 = _mm256_load_si256((const __m256i*)(xq + (b32 << 5)));
            __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
            float xs = xsc[b32];
            uint32_t m0 = rd_u32(sg0 + ib * 4), m1 = rd_u32(sg1 + ib * 4);
            __mmask64 smask = (uint64_t)m0 | ((uint64_t)m1 << 32);
            __m512i vxs = _mm512_mask_sub_epi8(vx, smask, vzero, vx);
            uint32_t q40 = rd_u32(qs0 + ib * 4), h0 = qh0[ib];
            uint32_t q41 = rd_u32(qs1 + ib * 4), h1 = qh1[ib];
            __m256i g0 = load4_u64_tbl(iq2s_grid,
                (q40 & 0xFFu) | ((h0 << 8) & 0x300u),
                ((q40 >> 8) & 0xFFu) | ((h0 << 6) & 0x300u),
                ((q40 >> 16) & 0xFFu) | ((h0 << 4) & 0x300u),
                (q40 >> 24) | ((h0 << 2) & 0x300u));
            __m256i g1 = load4_u64_tbl(iq2s_grid,
                (q41 & 0xFFu) | ((h1 << 8) & 0x300u),
                ((q41 >> 8) & 0xFFu) | ((h1 << 6) & 0x300u),
                ((q41 >> 16) & 0xFFu) | ((h1 << 4) & 0x300u),
                (q41 >> 24) | ((h1 << 2) & 0x300u));
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vxs);
            __m128 sc4 = _mm_mul_ps(_mm_set_ps(0.5f + (float)(sc1[ib] >> 4), 0.5f + (float)(sc1[ib] & 0x0F),
                                               0.5f + (float)(sc0[ib] >> 4), 0.5f + (float)(sc0[ib] & 0x0F)),
                                    _mm_set1_ps(xs));
            __m512 vs = _mm512_permutexvar_ps(vperm4, _mm512_castps128_ps512(sc4));
            bacc = _mm512_fmadd_ps(vs, _mm512_cvtepi32_ps(dp), bacc);
        }
        __m512 vd = _mm512_permutexvar_ps(vperm2, _mm512_castps128_ps512(_mm_set_ps(0.f, 0.f, d1, d0)));
        racc = _mm512_fmadd_ps(vd, bacc, racc);
    }
    out0 = hsum8_ps(_mm512_castps512_ps256(racc));
    out1 = hsum8_ps(_mm512_extractf32x8_ps(racc, 1));
#else
    auto one = [&](const uint8_t* src) {
        float tot = 0.0f; int nb = vp.K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 82;
            float d = fp16_to_f32_fast(rd_u16(bp)) * 0.25f;
            const uint8_t *qs = bp + 2, *sg = bp + 34, *qh = bp + 66, *sc = bp + 74;
            const float* xb = vp.x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                float db[2] = { d * (0.5f + (float)(sc[ib] & 0x0F)), d * (0.5f + (float)(sc[ib] >> 4)) };
                for (int l = 0; l < 4; ++l) {
                    uint32_t gidx = (uint32_t)qs[ib * 4 + l] | (((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u);
                    const uint8_t* g = (const uint8_t*)(iq2s_grid + gidx);
                    uint8_t s = sg[ib * 4 + l];
                    const float* xl = xb + (ib << 5) + (l << 3);
                    float sub = 0.0f;
                    for (int j = 0; j < 8; ++j) sub += (float)g[j] * ((s & kmask_iq2xs[j]) ? -xl[j] : xl[j]);
                    tot += db[l >> 1] * sub;
                }
            }
        }
        return tot;
    };
    out0 = one(s0); out1 = one(s1);
#endif
}

template<int M, bool GpuPacked = false>
static inline void dot2M_iq2_s_t(const uint8_t* s0, const uint8_t* s1,
                                 const VecPrep* const* vps,
                                 float* out0, float* out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr size_t BS  = GpuPacked ? 84u : 82u;
    constexpr size_t QSO = GpuPacked ? 4u  : 2u;
    constexpr size_t SGO = GpuPacked ? 36u : 34u;
    constexpr size_t QHO = GpuPacked ? 68u : 66u;
    constexpr size_t SCO = GpuPacked ? 76u : 74u;
    int nb = vps[0]->K >> 8;
    __m512 racc[M];
    for (int m = 0; m < M; ++m) racc[m] = _mm512_setzero_ps();
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vperm4 = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * BS;
        const uint8_t* p1 = s1 + (size_t)b * BS;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + BS), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + BS), _MM_HINT_T0); }
        float d0 = (GpuPacked ? rd_f32(p0) : fp16_to_f32_fast(rd_u16(p0))) * 0.25f;
        float d1 = (GpuPacked ? rd_f32(p1) : fp16_to_f32_fast(rd_u16(p1))) * 0.25f;
        const uint8_t *qs0 = p0 + QSO, *sg0 = p0 + SGO, *qh0 = p0 + QHO, *sc0 = p0 + SCO;
        const uint8_t *qs1 = p1 + QSO, *sg1 = p1 + SGO, *qh1 = p1 + QHO, *sc1 = p1 + SCO;
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            uint32_t m0 = rd_u32(sg0 + ib * 4), m1 = rd_u32(sg1 + ib * 4);
            __mmask64 smask = (uint64_t)m0 | ((uint64_t)m1 << 32);
            uint32_t q40 = rd_u32(qs0 + ib * 4), h0 = qh0[ib];
            uint32_t q41 = rd_u32(qs1 + ib * 4), h1 = qh1[ib];
            __m256i g0 = load4_u64_tbl(iq2s_grid,
                (q40 & 0xFFu) | ((h0 << 8) & 0x300u),
                ((q40 >> 8) & 0xFFu) | ((h0 << 6) & 0x300u),
                ((q40 >> 16) & 0xFFu) | ((h0 << 4) & 0x300u),
                (q40 >> 24) | ((h0 << 2) & 0x300u));
            __m256i g1 = load4_u64_tbl(iq2s_grid,
                (q41 & 0xFFu) | ((h1 << 8) & 0x300u),
                ((q41 >> 8) & 0xFFu) | ((h1 << 6) & 0x300u),
                ((q41 >> 16) & 0xFFu) | ((h1 << 4) & 0x300u),
                (q41 >> 24) | ((h1 << 2) & 0x300u));
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m128 sc_base = _mm_set_ps(d1 * (0.5f + (float)(sc1[ib] >> 4)), d1 * (0.5f + (float)(sc1[ib] & 0x0F)),
                                        d0 * (0.5f + (float)(sc0[ib] >> 4)), d0 * (0.5f + (float)(sc0[ib] & 0x0F)));
            __m512 vdl = _mm512_permutexvar_ps(vperm4, _mm512_castps128_ps512(sc_base));
            for (int m = 0; m < M; ++m) {
                const VecPrep& vp = *vps[m];
                __m256i x256 = _mm256_load_si256((const __m256i*)(vp.xq + (b32 << 5)));
                __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
                __m512i vxs = _mm512_mask_sub_epi8(vx, smask, vzero, vx);
                __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vxs);
                racc[m] = _mm512_fmadd_ps(_mm512_mul_ps(vdl, _mm512_set1_ps(vp.xsc[b32])), _mm512_cvtepi32_ps(dp), racc[m]);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        out0[m] = hsum8_ps(_mm512_castps512_ps256(racc[m]));
        out1[m] = hsum8_ps(_mm512_extractf32x8_ps(racc[m], 1));
    }
#else
    for (int m = 0; m < M; ++m) {
        if constexpr (GpuPacked) dot2_gpu_packed_iq2_s(s0, s1, *vps[m], out0[m], out1[m]);
        else                     dot2_iq2_s(s0, s1, *vps[m], out0[m], out1[m]);
    }
#endif
}

template<bool GpuPacked = false>
static inline void dot2M_iq2_s_impl(const uint8_t* s0, const uint8_t* s1, const VecPrep* const* vps, int M, float* out0, float* out1) {
    int off = 0;
    while (M - off >= 6) { dot2M_iq2_s_t<6, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); off += 6; }
    switch (M - off) {
        case 5: dot2M_iq2_s_t<5, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 4: dot2M_iq2_s_t<4, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 3: dot2M_iq2_s_t<3, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 2: dot2M_iq2_s_t<2, GpuPacked>(s0, s1, vps + off, out0 + off, out1 + off); break;
        case 1: if constexpr (GpuPacked) dot2_gpu_packed_iq2_s(s0, s1, *vps[off], out0[off], out1[off]); else dot2_iq2_s(s0, s1, *vps[off], out0[off], out1[off]); break;
        default: break;
    }
}
static inline void dot2M_iq2_s(const uint8_t* s0, const uint8_t* s1, const VecPrep* const* vps, int M, float* out0, float* out1) {
    dot2M_iq2_s_impl<false>(s0, s1, vps, M, out0, out1);
}

static inline void dot2_gpu_packed_iq2_s(const uint8_t* s0, const uint8_t* s1, const VecPrep& vp, float& out0, float& out1) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const int8_t* xq = vp.xq;
    const float* xsc = vp.xsc;
    int nb = vp.K >> 8;
    __m512 racc = _mm512_setzero_ps();
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vperm4 = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i vperm2 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p0 = s0 + (size_t)b * 84;
        const uint8_t* p1 = s1 + (size_t)b * 84;
        if (b + 1 < nb) { _mm_prefetch((const char*)(p0 + 84), _MM_HINT_T0); _mm_prefetch((const char*)(p1 + 84), _MM_HINT_T0); }
        float d0 = rd_f32(p0) * 0.25f, d1 = rd_f32(p1) * 0.25f;
        const uint8_t *qs0 = p0 + 4, *sg0 = p0 + 36, *qh0 = p0 + 68, *sc0 = p0 + 76;
        const uint8_t *qs1 = p1 + 4, *sg1 = p1 + 36, *qh1 = p1 + 68, *sc1 = p1 + 76;
        __m512 bacc = _mm512_setzero_ps();
        for (int ib = 0; ib < 8; ++ib) {
            int b32 = (b << 3) + ib;
            __m256i x256 = _mm256_load_si256((const __m256i*)(xq + (b32 << 5)));
            __m512i vx = _mm512_inserti64x4(_mm512_castsi256_si512(x256), x256, 1);
            float xs = xsc[b32];
            uint32_t m0 = rd_u32(sg0 + ib * 4), m1 = rd_u32(sg1 + ib * 4);
            __mmask64 smask = (uint64_t)m0 | ((uint64_t)m1 << 32);
            __m512i vxs = _mm512_mask_sub_epi8(vx, smask, vzero, vx);
            uint32_t q40 = rd_u32(qs0 + ib * 4), h0 = qh0[ib];
            uint32_t q41 = rd_u32(qs1 + ib * 4), h1 = qh1[ib];
            __m256i g0 = load4_u64_tbl(iq2s_grid,
                (q40 & 0xFFu) | ((h0 << 8) & 0x300u),
                ((q40 >> 8) & 0xFFu) | ((h0 << 6) & 0x300u),
                ((q40 >> 16) & 0xFFu) | ((h0 << 4) & 0x300u),
                (q40 >> 24) | ((h0 << 2) & 0x300u));
            __m256i g1 = load4_u64_tbl(iq2s_grid,
                (q41 & 0xFFu) | ((h1 << 8) & 0x300u),
                ((q41 >> 8) & 0xFFu) | ((h1 << 6) & 0x300u),
                ((q41 >> 16) & 0xFFu) | ((h1 << 4) & 0x300u),
                (q41 >> 24) | ((h1 << 2) & 0x300u));
            __m512i vg = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
            __m512i dp = _mm512_dpbusd_epi32(vzero, vg, vxs);
            __m128 sc4 = _mm_mul_ps(_mm_set_ps(0.5f + (float)(sc1[ib] >> 4), 0.5f + (float)(sc1[ib] & 0x0F),
                                               0.5f + (float)(sc0[ib] >> 4), 0.5f + (float)(sc0[ib] & 0x0F)),
                                    _mm_set1_ps(xs));
            __m512 vs = _mm512_permutexvar_ps(vperm4, _mm512_castps128_ps512(sc4));
            bacc = _mm512_fmadd_ps(vs, _mm512_cvtepi32_ps(dp), bacc);
        }
        __m512 vd = _mm512_permutexvar_ps(vperm2, _mm512_castps128_ps512(_mm_set_ps(0.f, 0.f, d1, d0)));
        racc = _mm512_fmadd_ps(vd, bacc, racc);
    }
    out0 = hsum8_ps(_mm512_castps512_ps256(racc));
    out1 = hsum8_ps(_mm512_extractf32x8_ps(racc, 1));
#else
    auto one = [&](const uint8_t* src) {
        float tot = 0.0f; int nb = vp.K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 84;
            float d = rd_f32(bp) * 0.25f;
            const uint8_t *qs = bp + 4, *sg = bp + 36, *qh = bp + 68, *sc = bp + 76;
            const float* xb = vp.x + (b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                float db[2] = { d * (0.5f + (float)(sc[ib] & 0x0F)), d * (0.5f + (float)(sc[ib] >> 4)) };
                for (int l = 0; l < 4; ++l) {
                    uint32_t gidx = (uint32_t)qs[ib * 4 + l] | (((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u);
                    const uint8_t* g = (const uint8_t*)(iq2s_grid + gidx);
                    uint8_t s = sg[ib * 4 + l];
                    const float* xl = xb + (ib << 5) + (l << 3);
                    float sub = 0.0f;
                    for (int j = 0; j < 8; ++j) sub += (float)g[j] * ((s & kmask_iq2xs[j]) ? -xl[j] : xl[j]);
                    tot += db[l >> 1] * sub;
                }
            }
        }
        return tot;
    };
    out0 = one(s0); out1 = one(s1);
#endif
}

static inline float dot_q2_k(const uint8_t* src, const float* x, int K) {
    int nb = K >> 8;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 84;
        const uint8_t* scales = bp;
        const uint8_t* q      = bp + 16;
        float d    = fp16_to_f32_fast(rd_u16(bp + 80));
        float dmin = fp16_to_f32_fast(rd_u16(bp + 82));
        const float* xb = x + (b << 8);
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0 = scales[is++];
                float dl0 = d * (float)(sc0 & 0x0Fu);
                float ml0 = dmin * (float)(sc0 >> 4);
                float s0 = 0.0f, sx0 = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    float xv = xb[l];
                    s0 += (float)((q[l] >> shift) & 3u) * xv;
                    sx0 += xv;
                }
                total += dl0 * s0 - ml0 * sx0;
                xb += 16;

                uint8_t sc1 = scales[is++];
                float dl1 = d * (float)(sc1 & 0x0Fu);
                float ml1 = dmin * (float)(sc1 >> 4);
                float s1 = 0.0f, sx1 = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    float xv = xb[l];
                    s1 += (float)((q[l + 16] >> shift) & 3u) * xv;
                    sx1 += xv;
                }
                total += dl1 * s1 - ml1 * sx1;
                xb += 16;
                shift += 2;
            }
            q += 32;
        }
    }
    return total;
}

static inline float dot_q3_k_core(float d_all, const uint8_t* hm, const uint8_t* q,
                                  const uint8_t* sc_raw, const float* xb) {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    std::memcpy(aux, sc_raw, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = ( aux[0]       & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = ( aux[1]       & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const uint8_t* scales = reinterpret_cast<const uint8_t*>(aux);
    float acc = 0.0f;
    int is = 0;
    uint8_t m = 1u;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float s0 = 0.0f;
            for (int l = 0; l < 16; ++l) {
                int qv = (int)((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                s0 += (float)qv * xb[l];
            }
            acc += (float)((int)scales[is++] - 32) * s0;
            xb += 16;

            float s1 = 0.0f;
            for (int l = 0; l < 16; ++l) {
                int qv = (int)((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                s1 += (float)qv * xb[l];
            }
            acc += (float)((int)scales[is++] - 32) * s1;
            xb += 16;
            shift += 2;
            m <<= 1;
        }
        q += 32;
    }
    return d_all * acc;
}

static inline float dot_q3_k(const uint8_t* src, const float* x, int K) {
    int nb = K >> 8;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 110;
        float d_all = fp16_to_f32_fast(rd_u16(bp + 108));
        total += dot_q3_k_core(d_all, bp, bp + 32, bp + 96, x + (b << 8));
    }
    return total;
}

static inline float dot_gpu_packed_q3_k(const uint8_t* src, const float* x, int K) {
    int nb = K >> 8;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 112;
        float d_all = rd_f32(bp);
        total += dot_q3_k_core(d_all, bp + 4, bp + 36, bp + 100, x + (b << 8));
    }
    return total;
}

// ============================================================================
// Zero-Alloc AVX-512F + Exact Scalar M-Token K-Quant Kernels (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K)
// Eliminates per-row std::vector<float> heap mallocs AND gives 2x-5x M-token GEMM reuse
// across Unsloth UD-IQ1_S / UD-Q2_K_XL / UD-Q3_K_XL mixed-quant MoE layers!
// ============================================================================
template<int M>
static inline void dot1M_q2_k_t(const uint8_t* src, const VecPrep* const* vps, float* out) {
    const int nb = vps[0]->K >> 8;
#if defined(__AVX512F__)
    __m512 acc[M];
    float bias[M];
    for (int m = 0; m < M; ++m) { acc[m] = _mm512_setzero_ps(); bias[m] = 0.0f; }
    const __m128i m3 = _mm_set1_epi8(3);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 84;
        if (b + 1 < nb) _mm_prefetch((const char*)(bp + 84), _MM_HINT_T0);
        const uint8_t* scales = bp;
        const uint8_t* q = bp + 16;
        const float d    = fp16_to_f32_fast(rd_u16(bp + 80));
        const float dmin = fp16_to_f32_fast(rd_u16(bp + 82));
        int is = 0;
        int off = b << 8;
        for (int n = 0; n < 256; n += 128) {
            __m128i q0_raw = _mm_loadu_si128((const __m128i*)(q));
            __m128i q1_raw = _mm_loadu_si128((const __m128i*)(q + 16));
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0 = scales[is++];
                uint8_t sc1 = scales[is++];
                __m512 w0 = _mm512_mul_ps(_mm512_set1_ps(d * (float)(sc0 & 0x0Fu)),
                                          _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q0_raw, m3))));
                __m512 w1 = _mm512_mul_ps(_mm512_set1_ps(d * (float)(sc1 & 0x0Fu)),
                                          _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q1_raw, m3))));
                float ml0 = dmin * (float)(sc0 >> 4);
                float ml1 = dmin * (float)(sc1 >> 4);
                int s8 = off >> 3;
                for (int m = 0; m < M; ++m) {
                    const float* xm = vps[m]->x + off;
                    acc[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xm),      acc[m]);
                    acc[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xm + 16), acc[m]);
                    bias[m] -= ml0 * (vps[m]->sum8[s8 + 0] + vps[m]->sum8[s8 + 1])
                             + ml1 * (vps[m]->sum8[s8 + 2] + vps[m]->sum8[s8 + 3]);
                }
                q0_raw = _mm_srli_epi16(q0_raw, 2);
                q1_raw = _mm_srli_epi16(q1_raw, 2);
                off += 32;
            }
            q += 32;
        }
    }
    for (int m = 0; m < M; ++m) out[m] = _mm512_reduce_add_ps(acc[m]) + bias[m];
#else
    float acc[M];
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 84;
        const uint8_t* scales = bp;
        const uint8_t* q = bp + 16;
        const float d    = fp16_to_f32_fast(rd_u16(bp + 80));
        const float dmin = fp16_to_f32_fast(rd_u16(bp + 82));
        int is = 0;
        int off = b << 8;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0 = scales[is++];
                float dl0 = d * (float)(sc0 & 0x0Fu), ml0 = dmin * (float)(sc0 >> 4);
                float w0[16];
                for (int l = 0; l < 16; ++l) w0[l] = dl0 * (float)((q[l] >> shift) & 3u) - ml0;
                uint8_t sc1 = scales[is++];
                float dl1 = d * (float)(sc1 & 0x0Fu), ml1 = dmin * (float)(sc1 >> 4);
                float w1[16];
                for (int l = 0; l < 16; ++l) w1[l] = dl1 * (float)((q[l + 16] >> shift) & 3u) - ml1;
                for (int m = 0; m < M; ++m) {
                    const float* xm = vps[m]->x + off;
                    float s = 0.0f;
                    for (int l = 0; l < 16; ++l) s += w0[l] * xm[l] + w1[l] * xm[l + 16];
                    acc[m] += s;
                }
                off += 32;
                shift += 2;
            }
            q += 32;
        }
    }
    for (int m = 0; m < M; ++m) out[m] = acc[m];
#endif
}

template<int M, bool GpuPacked = false>
static inline void dot1M_q3_k_t(const uint8_t* src, const VecPrep* const* vps, float* out) {
    constexpr size_t BS = GpuPacked ? 112u : 110u;
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const int nb = vps[0]->K >> 8;
#if defined(__AVX512F__)
    __m512 acc[M];
    for (int m = 0; m < M; ++m) acc[m] = _mm512_setzero_ps();
    const __m128i m3 = _mm_set1_epi8(3);
    const __m512i v4 = _mm512_set1_epi32(4);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * BS;
        if (b + 1 < nb) _mm_prefetch((const char*)(bp + BS), _MM_HINT_T0);
        const float d_all = GpuPacked ? rd_f32(bp) : fp16_to_f32_fast(rd_u16(bp + 108));
        const uint8_t* hm = bp + (GpuPacked ? 4 : 0);
        const uint8_t* q  = bp + (GpuPacked ? 36 : 32);
        const uint8_t* sc_raw = bp + (GpuPacked ? 100 : 96);
        uint32_t aux[4];
        std::memcpy(aux, sc_raw, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = ( aux[0]       & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = ( aux[1]       & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const uint8_t* scales = reinterpret_cast<const uint8_t*>(aux);
        __m512i hm0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(hm)));
        __m512i hm1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(hm + 16)));
        int is = 0;
        int off = b << 8;
        uint32_t bit = 1u;
        for (int n = 0; n < 256; n += 128) {
            __m128i q0_raw = _mm_loadu_si128((const __m128i*)(q));
            __m128i q1_raw = _mm_loadu_si128((const __m128i*)(q + 16));
            for (int j = 0; j < 4; ++j) {
                __m512i vbit = _mm512_set1_epi32((int)bit);
                __mmask16 z0 = _mm512_cmpeq_epi32_mask(_mm512_and_si512(hm0, vbit), _mm512_setzero_si512());
                __mmask16 z1 = _mm512_cmpeq_epi32_mask(_mm512_and_si512(hm1, vbit), _mm512_setzero_si512());
                __m512i qi0 = _mm512_cvtepu8_epi32(_mm_and_si128(q0_raw, m3));
                __m512i qi1 = _mm512_cvtepu8_epi32(_mm_and_si128(q1_raw, m3));
                qi0 = _mm512_mask_sub_epi32(qi0, z0, qi0, v4);
                qi1 = _mm512_mask_sub_epi32(qi1, z1, qi1, v4);
                __m512 w0 = _mm512_mul_ps(_mm512_set1_ps(d_all * (float)((int)scales[is++] - 32)), _mm512_cvtepi32_ps(qi0));
                __m512 w1 = _mm512_mul_ps(_mm512_set1_ps(d_all * (float)((int)scales[is++] - 32)), _mm512_cvtepi32_ps(qi1));
                for (int m = 0; m < M; ++m) {
                    const float* xm = vps[m]->x + off;
                    acc[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xm),      acc[m]);
                    acc[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xm + 16), acc[m]);
                }
                q0_raw = _mm_srli_epi16(q0_raw, 2);
                q1_raw = _mm_srli_epi16(q1_raw, 2);
                off += 32;
                bit <<= 1;
            }
            q += 32;
        }
    }
    for (int m = 0; m < M; ++m) out[m] = _mm512_reduce_add_ps(acc[m]);
#else
    float acc[M];
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * BS;
        const float d_all = GpuPacked ? rd_f32(bp) : fp16_to_f32_fast(rd_u16(bp + 108));
        const uint8_t* hm = bp + (GpuPacked ? 4 : 0);
        const uint8_t* q  = bp + (GpuPacked ? 36 : 32);
        const uint8_t* sc_raw = bp + (GpuPacked ? 100 : 96);
        uint32_t aux[4];
        std::memcpy(aux, sc_raw, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = ( aux[0]       & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = ( aux[1]       & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const uint8_t* scales = reinterpret_cast<const uint8_t*>(aux);
        int is = 0;
        int off = b << 8;
        uint8_t mask = 1u;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl0 = d_all * (float)((int)scales[is++] - 32);
                float dl1 = d_all * (float)((int)scales[is++] - 32);
                float w0[16], w1[16];
                for (int l = 0; l < 16; ++l) {
                    w0[l] = dl0 * (float)((int)((q[l] >> shift) & 3u) - ((hm[l] & mask) ? 0 : 4));
                    w1[l] = dl1 * (float)((int)((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & mask) ? 0 : 4));
                }
                for (int m = 0; m < M; ++m) {
                    const float* xm = vps[m]->x + off;
                    float s = 0.0f;
                    for (int l = 0; l < 16; ++l) s += w0[l] * xm[l] + w1[l] * xm[l + 16];
                    acc[m] += s;
                }
                off += 32;
                shift += 2;
                mask <<= 1;
            }
            q += 32;
        }
    }
    for (int m = 0; m < M; ++m) out[m] = acc[m];
#endif
}

template<int M>
static inline void dot1M_q4_k_t(const uint8_t* src, const VecPrep* const* vps, float* out) {
    const int nb = vps[0]->K >> 8;
#if defined(__AVX512F__)
    __m512 acc[M];
    float bias[M];
    for (int m = 0; m < M; ++m) { acc[m] = _mm512_setzero_ps(); bias[m] = 0.0f; }
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 144;
        if (b + 1 < nb) _mm_prefetch((const char*)(bp + 144), _MM_HINT_T0);
        const float d    = fp16_to_f32_fast(rd_u16(bp));
        const float dmin = fp16_to_f32_fast(rd_u16(bp + 2));
        const uint8_t* scales = bp + 4;
        const uint8_t* q = bp + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, mv;
            get_scale_min_k4(is + 0, scales, &sc, &mv);
            const __m512 vd1 = _mm512_set1_ps(d * (float)sc);
            const float m1 = dmin * (float)mv;
            get_scale_min_k4(is + 1, scales, &sc, &mv);
            const __m512 vd2 = _mm512_set1_ps(d * (float)sc);
            const float m2 = dmin * (float)mv;

            __m128i qa = _mm_loadu_si128((const __m128i*)(q));
            __m128i qb = _mm_loadu_si128((const __m128i*)(q + 16));
            __m512 w00 = _mm512_mul_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(qa, m0f))));
            __m512 w01 = _mm512_mul_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(qb, m0f))));
            __m512 w10 = _mm512_mul_ps(vd2, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qa, 4), m0f))));
            __m512 w11 = _mm512_mul_ps(vd2, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qb, 4), m0f))));

            const int off = (b << 8) + j;
            const int b32 = (b << 3) + is;
            for (int m = 0; m < M; ++m) {
                const float* xm = vps[m]->x + off;
                acc[m] = _mm512_fmadd_ps(w00, _mm512_loadu_ps(xm +  0), acc[m]);
                acc[m] = _mm512_fmadd_ps(w01, _mm512_loadu_ps(xm + 16), acc[m]);
                acc[m] = _mm512_fmadd_ps(w10, _mm512_loadu_ps(xm + 32), acc[m]);
                acc[m] = _mm512_fmadd_ps(w11, _mm512_loadu_ps(xm + 48), acc[m]);
                bias[m] -= m1 * vps[m]->sum32[b32] + m2 * vps[m]->sum32[b32 + 1];
            }
            q += 32; is += 2;
        }
    }
    for (int m = 0; m < M; ++m) out[m] = _mm512_reduce_add_ps(acc[m]) + bias[m];
#else
    float acc[M];
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 144;
        const float d    = fp16_to_f32_fast(rd_u16(bp));
        const float dmin = fp16_to_f32_fast(rd_u16(bp + 2));
        const uint8_t* scales = bp + 4;
        const uint8_t* q = bp + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, mv;
            get_scale_min_k4(is + 0, scales, &sc, &mv);
            float d1 = d * (float)sc, m1 = dmin * (float)mv;
            get_scale_min_k4(is + 1, scales, &sc, &mv);
            float d2 = d * (float)sc, m2 = dmin * (float)mv;
            float w0[32], w1[32];
            for (int l = 0; l < 32; ++l) {
                w0[l] = d1 * (float)(q[l] & 0x0F) - m1;
                w1[l] = d2 * (float)(q[l] >> 4)   - m2;
            }
            const int off = (b << 8) + j;
            for (int m = 0; m < M; ++m) {
                const float* xm = vps[m]->x + off;
                float s = 0.0f;
                for (int l = 0; l < 32; ++l) s += w0[l] * xm[l] + w1[l] * xm[l + 32];
                acc[m] += s;
            }
            q += 32; is += 2;
        }
    }
    for (int m = 0; m < M; ++m) out[m] = acc[m];
#endif
}

template<int M>
static inline void dot1M_q5_k_t(const uint8_t* src, const VecPrep* const* vps, float* out) {
    const int nb = vps[0]->K >> 8;
#if defined(__AVX512F__)
    __m512 acc[M];
    float bias[M];
    for (int m = 0; m < M; ++m) { acc[m] = _mm512_setzero_ps(); bias[m] = 0.0f; }
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512i v16 = _mm512_set1_epi32(16);
    const __m512i vz  = _mm512_setzero_si512();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 176;
        if (b + 1 < nb) _mm_prefetch((const char*)(bp + 176), _MM_HINT_T0);
        const float d    = fp16_to_f32_fast(rd_u16(bp));
        const float dmin = fp16_to_f32_fast(rd_u16(bp + 2));
        const uint8_t* scales = bp + 4;
        const uint8_t* qh = bp + 16;
        const uint8_t* ql = bp + 48;
        __m512i qha = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(qh)));
        __m512i qhb = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(qh + 16)));
        int is = 0;
        uint32_t u1 = 1u, u2 = 2u;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, mv;
            get_scale_min_k4(is + 0, scales, &sc, &mv);
            const __m512 vd1 = _mm512_set1_ps(d * (float)sc);
            const float m1 = dmin * (float)mv;
            get_scale_min_k4(is + 1, scales, &sc, &mv);
            const __m512 vd2 = _mm512_set1_ps(d * (float)sc);
            const float m2 = dmin * (float)mv;

            __m128i qa = _mm_loadu_si128((const __m128i*)(ql));
            __m128i qb = _mm_loadu_si128((const __m128i*)(ql + 16));
            __m512i vu1 = _mm512_set1_epi32((int)u1), vu2 = _mm512_set1_epi32((int)u2);
            __mmask16 h00 = _mm512_cmpneq_epi32_mask(_mm512_and_si512(qha, vu1), vz);
            __mmask16 h01 = _mm512_cmpneq_epi32_mask(_mm512_and_si512(qhb, vu1), vz);
            __mmask16 h10 = _mm512_cmpneq_epi32_mask(_mm512_and_si512(qha, vu2), vz);
            __mmask16 h11 = _mm512_cmpneq_epi32_mask(_mm512_and_si512(qhb, vu2), vz);

            __m512i q00 = _mm512_cvtepu8_epi32(_mm_and_si128(qa, m0f));
            __m512i q01 = _mm512_cvtepu8_epi32(_mm_and_si128(qb, m0f));
            __m512i q10 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qa, 4), m0f));
            __m512i q11 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qb, 4), m0f));

            __m512 w00 = _mm512_mul_ps(vd1, _mm512_cvtepi32_ps(_mm512_mask_add_epi32(q00, h00, q00, v16)));
            __m512 w01 = _mm512_mul_ps(vd1, _mm512_cvtepi32_ps(_mm512_mask_add_epi32(q01, h01, q01, v16)));
            __m512 w10 = _mm512_mul_ps(vd2, _mm512_cvtepi32_ps(_mm512_mask_add_epi32(q10, h10, q10, v16)));
            __m512 w11 = _mm512_mul_ps(vd2, _mm512_cvtepi32_ps(_mm512_mask_add_epi32(q11, h11, q11, v16)));

            const int off = (b << 8) + j;
            const int b32 = (b << 3) + is;
            for (int m = 0; m < M; ++m) {
                const float* xm = vps[m]->x + off;
                acc[m] = _mm512_fmadd_ps(w00, _mm512_loadu_ps(xm +  0), acc[m]);
                acc[m] = _mm512_fmadd_ps(w01, _mm512_loadu_ps(xm + 16), acc[m]);
                acc[m] = _mm512_fmadd_ps(w10, _mm512_loadu_ps(xm + 32), acc[m]);
                acc[m] = _mm512_fmadd_ps(w11, _mm512_loadu_ps(xm + 48), acc[m]);
                bias[m] -= m1 * vps[m]->sum32[b32] + m2 * vps[m]->sum32[b32 + 1];
            }
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
    for (int m = 0; m < M; ++m) out[m] = _mm512_reduce_add_ps(acc[m]) + bias[m];
#else
    float acc[M];
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 176;
        const float d    = fp16_to_f32_fast(rd_u16(bp));
        const float dmin = fp16_to_f32_fast(rd_u16(bp + 2));
        const uint8_t* scales = bp + 4;
        const uint8_t* qh = bp + 16;
        const uint8_t* ql = bp + 48;
        int is = 0;
        uint8_t u1 = 1u, u2 = 2u;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, mv;
            get_scale_min_k4(is + 0, scales, &sc, &mv);
            float d1 = d * (float)sc, m1 = dmin * (float)mv;
            get_scale_min_k4(is + 1, scales, &sc, &mv);
            float d2 = d * (float)sc, m2 = dmin * (float)mv;
            float w0[32], w1[32];
            for (int l = 0; l < 32; ++l) {
                w0[l] = d1 * (float)((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                w1[l] = d2 * (float)((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - m2;
            }
            const int off = (b << 8) + j;
            for (int m = 0; m < M; ++m) {
                const float* xm = vps[m]->x + off;
                float s = 0.0f;
                for (int l = 0; l < 32; ++l) s += w0[l] * xm[l] + w1[l] * xm[l + 32];
                acc[m] += s;
            }
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
    for (int m = 0; m < M; ++m) out[m] = acc[m];
#endif
}

template<int M, bool GpuPacked = false>
static inline void dot1M_q6_k_t(const uint8_t* src, const VecPrep* const* vps, float* out) {
    constexpr size_t BS = GpuPacked ? 212u : 210u;
    const int nb = vps[0]->K >> 8;
#if defined(__AVX512F__)
    __m512 acc[M];
    for (int m = 0; m < M; ++m) acc[m] = _mm512_setzero_ps();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i m03 = _mm_set1_epi8(0x03);
    const __m512i v32 = _mm512_set1_epi32(32);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * BS;
        if (b + 1 < nb) _mm_prefetch((const char*)(bp + BS), _MM_HINT_T0);
        const float d = GpuPacked ? rd_f32(bp) : fp16_to_f32_fast(rd_u16(bp + 208));
        const uint8_t* ql = bp + (GpuPacked ? 4 : 0);
        const uint8_t* qh = bp + (GpuPacked ? 132 : 128);
        const int8_t*  sc = (const int8_t*)(bp + (GpuPacked ? 196 : 192));
        for (int n = 0; n < 256; n += 128) {
            for (int is = 0; is < 2; ++is) {
                const int lo = is << 4;
                __m128i ql0 = _mm_loadu_si128((const __m128i*)(ql + lo));
                __m128i ql1 = _mm_loadu_si128((const __m128i*)(ql + 32 + lo));
                __m128i qhv = _mm_loadu_si128((const __m128i*)(qh + lo));

                __m512i q1 = _mm512_sub_epi32(_mm512_or_si512(_mm512_cvtepu8_epi32(_mm_and_si128(ql0, m0f)),
                             _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(qhv, m03)), 4)), v32);
                __m512i q2 = _mm512_sub_epi32(_mm512_or_si512(_mm512_cvtepu8_epi32(_mm_and_si128(ql1, m0f)),
                             _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qhv, 2), m03)), 4)), v32);
                __m512i q3 = _mm512_sub_epi32(_mm512_or_si512(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(ql0, 4), m0f)),
                             _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qhv, 4), m03)), 4)), v32);
                __m512i q4 = _mm512_sub_epi32(_mm512_or_si512(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(ql1, 4), m0f)),
                             _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qhv, 6), m03)), 4)), v32);

                __m512 w1 = _mm512_mul_ps(_mm512_set1_ps(d * (float)sc[is + 0]), _mm512_cvtepi32_ps(q1));
                __m512 w2 = _mm512_mul_ps(_mm512_set1_ps(d * (float)sc[is + 2]), _mm512_cvtepi32_ps(q2));
                __m512 w3 = _mm512_mul_ps(_mm512_set1_ps(d * (float)sc[is + 4]), _mm512_cvtepi32_ps(q3));
                __m512 w4 = _mm512_mul_ps(_mm512_set1_ps(d * (float)sc[is + 6]), _mm512_cvtepi32_ps(q4));

                const int off = (b << 8) + n + lo;
                for (int m = 0; m < M; ++m) {
                    const float* xm = vps[m]->x + off;
                    acc[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xm +  0), acc[m]);
                    acc[m] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xm + 32), acc[m]);
                    acc[m] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xm + 64), acc[m]);
                    acc[m] = _mm512_fmadd_ps(w4, _mm512_loadu_ps(xm + 96), acc[m]);
                }
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
    for (int m = 0; m < M; ++m) out[m] = _mm512_reduce_add_ps(acc[m]);
#else
    float acc[M];
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * BS;
        const float d = GpuPacked ? rd_f32(bp) : fp16_to_f32_fast(rd_u16(bp + 208));
        const uint8_t* ql = bp + (GpuPacked ? 4 : 0);
        const uint8_t* qh = bp + (GpuPacked ? 132 : 128);
        const int8_t*  sc = (const int8_t*)(bp + (GpuPacked ? 196 : 192));
        for (int n = 0; n < 256; n += 128) {
            float w[128];
            for (int l = 0; l < 32; ++l) {
                int is = l >> 4;
                int q1 = (int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                w[l +  0] = d * (float)sc[is + 0] * (float)q1;
                w[l + 32] = d * (float)sc[is + 2] * (float)q2;
                w[l + 64] = d * (float)sc[is + 4] * (float)q3;
                w[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            const int off = (b << 8) + n;
            for (int m = 0; m < M; ++m) {
                const float* xm = vps[m]->x + off;
                float s = 0.0f;
                for (int l = 0; l < 128; ++l) s += w[l] * xm[l];
                acc[m] += s;
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
    for (int m = 0; m < M; ++m) out[m] = acc[m];
#endif
}

template<bool GpuPacked = false>
static inline bool dot1M_kquant(const uint8_t* src, uint32_t t, const VecPrep* const* vps, int M, float* out) {
    auto dispatch = [&](auto fn_tag) {
        int off = 0;
        while (M - off >= 6) { fn_tag(std::integral_constant<int, 6>{}, src, vps + off, out + off); off += 6; }
        switch (M - off) {
            case 5: fn_tag(std::integral_constant<int, 5>{}, src, vps + off, out + off); break;
            case 4: fn_tag(std::integral_constant<int, 4>{}, src, vps + off, out + off); break;
            case 3: fn_tag(std::integral_constant<int, 3>{}, src, vps + off, out + off); break;
            case 2: fn_tag(std::integral_constant<int, 2>{}, src, vps + off, out + off); break;
            case 1: fn_tag(std::integral_constant<int, 1>{}, src, vps + off, out + off); break;
            default: break;
        }
    };
    if (t == GGML_Q2_K) { dispatch([](auto ic, const uint8_t* s, const VecPrep* const* v, float* o){ dot1M_q2_k_t<ic.value>(s, v, o); }); return true; }
    if (t == GGML_Q3_K) { dispatch([](auto ic, const uint8_t* s, const VecPrep* const* v, float* o){ dot1M_q3_k_t<ic.value, GpuPacked>(s, v, o); }); return true; }
    if (t == GGML_Q4_K) { dispatch([](auto ic, const uint8_t* s, const VecPrep* const* v, float* o){ dot1M_q4_k_t<ic.value>(s, v, o); }); return true; }
    if (t == GGML_Q5_K) { dispatch([](auto ic, const uint8_t* s, const VecPrep* const* v, float* o){ dot1M_q5_k_t<ic.value>(s, v, o); }); return true; }
    if (t == GGML_Q6_K) { dispatch([](auto ic, const uint8_t* s, const VecPrep* const* v, float* o){ dot1M_q6_k_t<ic.value, GpuPacked>(s, v, o); }); return true; }
    return false;
}

static inline float dot_row_quant(const uint8_t* src, uint32_t t, const VecPrep& vp);

static inline float dot_gpu_packed_row(const uint8_t* src, uint32_t t, const VecPrep& vp) {
    float o0 = 0.0f, o1 = 0.0f;
    if (t == GGML_Q1_0)         { dot2_gpu_packed_q1_0(src, src, vp, o0, o1); return o0; }
    if (t == GGML_IQ1_S)        { dot2_gpu_packed_iq1_s(src, src, vp, o0, o1); return o0; }
    if (t == GGML_IQ1_M)        { dot2_iq1_m(src, src, vp, o0, o1); return o0; }
    if (t == GGML_IQ2_XXS)      { dot2_gpu_packed_iq2_xxs(src, src, vp, o0, o1); return o0; }
    if (t == GGML_IQ2_XS)       { dot2_gpu_packed_iq2_xs(src, src, vp, o0, o1); return o0; }
    if (t == GGML_IQ2_S)        { dot2_gpu_packed_iq2_s(src, src, vp, o0, o1); return o0; }
    const VecPrep* p = &vp;
    if (dot1M_kquant<true>(src, t, &p, 1, &o0)) return o0;
    return dot_row_quant(src, t, vp);
}

static inline void dot2_gpu_packed_row(const uint8_t* s0, uint32_t t0, const uint8_t* s1, uint32_t t1,
                                       const VecPrep& vp, float& out0, float& out1) {
    if (t0 == t1) {
        if (t0 == GGML_Q1_0)    { dot2_gpu_packed_q1_0(s0, s1, vp, out0, out1); return; }
        if (t0 == GGML_IQ1_S)   { dot2_gpu_packed_iq1_s(s0, s1, vp, out0, out1); return; }
        if (t0 == GGML_IQ1_M)   { dot2_iq1_m(s0, s1, vp, out0, out1); return; }
        if (t0 == GGML_IQ2_XXS) { dot2_gpu_packed_iq2_xxs(s0, s1, vp, out0, out1); return; }
        if (t0 == GGML_IQ2_XS)  { dot2_gpu_packed_iq2_xs(s0, s1, vp, out0, out1); return; }
        if (t0 == GGML_IQ2_S)   { dot2_gpu_packed_iq2_s(s0, s1, vp, out0, out1); return; }
    }
    out0 = dot_gpu_packed_row(s0, t0, vp);
    out1 = dot_gpu_packed_row(s1, t1, vp);
}

static inline void dot2M_gpu_packed_row(const uint8_t* s0, uint32_t t0, const uint8_t* s1, uint32_t t1,
                                        const VecPrep* const* vps, int M, float* out0, float* out1) {
    if (M <= 0) return;
    if (M == 1) { dot2_gpu_packed_row(s0, t0, s1, t1, *vps[0], out0[0], out1[0]); return; }
    if (t0 == t1) {
        if (t0 == GGML_Q1_0)    { dot2M_q1_0_impl<true>(s0, s1, vps, M, out0, out1); return; }
        if (t0 == GGML_IQ1_S)   { dot2M_iq1_s_impl<true>(s0, s1, vps, M, out0, out1); return; }
        if (t0 == GGML_IQ1_M)   { dot2M_iq1_m(s0, s1, vps, M, out0, out1); return; }
        if (t0 == GGML_IQ2_XXS) { dot2M_iq2_xxs_impl<true>(s0, s1, vps, M, out0, out1); return; }
        if (t0 == GGML_IQ2_XS)  { dot2M_iq2_xs_impl<true>(s0, s1, vps, M, out0, out1); return; }
        if (t0 == GGML_IQ2_S)   { dot2M_iq2_s_impl<true>(s0, s1, vps, M, out0, out1); return; }
    }
    // Even for mixed-type rows (e.g., gate=Q4_K, up=Q3_K), K-quants still get full M-way weight reuse!
    bool d0 = dot1M_kquant<true>(s0, t0, vps, M, out0);
    bool d1 = dot1M_kquant<true>(s1, t1, vps, M, out1);
    if (d0 && d1) return;
    for (int m = 0; m < M; ++m) {
        if (!d0) out0[m] = dot_gpu_packed_row(s0, t0, *vps[m]);
        if (!d1) out1[m] = dot_gpu_packed_row(s1, t1, *vps[m]);
    }
}

static inline void dot2_row_quant(const uint8_t* s0, uint32_t t0, const uint8_t* s1, uint32_t t1,
                                  const VecPrep& vp, float& out0, float& out1) {
    if (t0 == t1) {
        if (t0 == GGML_Q1_0)    { dot2_q1_0(s0, s1, vp, out0, out1); return; }
        if (t0 == GGML_IQ1_S)   { dot2_iq1_s(s0, s1, vp, out0, out1); return; }
        if (t0 == GGML_IQ1_M)   { dot2_iq1_m(s0, s1, vp, out0, out1); return; }
        if (t0 == GGML_IQ2_XXS) { dot2_iq2_xxs(s0, s1, vp, out0, out1); return; }
        if (t0 == GGML_IQ2_XS)  { dot2_iq2_xs(s0, s1, vp, out0, out1); return; }
        if (t0 == GGML_IQ2_S)   { dot2_iq2_s(s0, s1, vp, out0, out1); return; }
        if (t0 == GGML_MXFP4)   { dot2_mxfp4(s0, s1, vp.x, vp.K, out0, out1); return; }
    }
    out0 = dot_row_quant(s0, t0, vp);
    out1 = dot_row_quant(s1, t1, vp);
}

static inline void dot2M_row_quant(const uint8_t* s0, uint32_t t0, const uint8_t* s1, uint32_t t1,
                                   const VecPrep* const* vps, int M, float* out0, float* out1) {
    if (M <= 0) return;
    if (M == 1) { dot2_row_quant(s0, t0, s1, t1, *vps[0], out0[0], out1[0]); return; }
    if (t0 == t1) {
        if (t0 == GGML_Q1_0)         { dot2M_q1_0(s0, s1, vps, M, out0, out1); return; }
        if (t0 == GGML_IQ1_S)        { dot2M_iq1_s(s0, s1, vps, M, out0, out1); return; }
        if (t0 == GGML_IQ1_M)        { dot2M_iq1_m(s0, s1, vps, M, out0, out1); return; }
        if (t0 == GGML_IQ2_XXS)      { dot2M_iq2_xxs(s0, s1, vps, M, out0, out1); return; }
        if (t0 == GGML_IQ2_XS)       { dot2M_iq2_xs(s0, s1, vps, M, out0, out1); return; }
        if (t0 == GGML_IQ2_S)        { dot2M_iq2_s(s0, s1, vps, M, out0, out1); return; }
    }
    bool d0 = dot1M_kquant<false>(s0, t0, vps, M, out0);
    bool d1 = dot1M_kquant<false>(s1, t1, vps, M, out1);
    if (d0 && d1) return;
    for (int m = 0; m < M; ++m) {
        if (!d0) out0[m] = dot_row_quant(s0, t0, *vps[m]);
        if (!d1) out1[m] = dot_row_quant(s1, t1, *vps[m]);
    }
}

static inline float dot_row_quant(const uint8_t* src, uint32_t t, const VecPrep& vp) {
    switch (t) {
        case GGML_Q1_0:    return dot_q1_0(src, vp);
        case GGML_IQ1_S:   return dot_iq1_s(src, vp);
        case GGML_IQ1_M:   return dot_iq1_m(src, vp);
        case GGML_IQ2_XXS: return dot_iq2_xxs(src, vp);
        case GGML_IQ2_XS:  return dot_iq2_xs(src, vp);
        case GGML_IQ2_S:   { float o0 = 0.0f, o1 = 0.0f; dot2_iq2_s(src, src, vp, o0, o1); return o0; }
        case GGML_MXFP4:   return dot_mxfp4(src, vp.x, vp.K);
        case GGML_Q2_K:    { float o = 0.0f; const VecPrep* p = &vp; dot1M_q2_k_t<1>(src, &p, &o); return o; }
        case GGML_Q3_K:    { float o = 0.0f; const VecPrep* p = &vp; dot1M_q3_k_t<1, false>(src, &p, &o); return o; }
        case GGML_Q4_K:    { float o = 0.0f; const VecPrep* p = &vp; dot1M_q4_k_t<1>(src, &p, &o); return o; }
        case GGML_Q5_K:    { float o = 0.0f; const VecPrep* p = &vp; dot1M_q5_k_t<1>(src, &p, &o); return o; }
        case GGML_Q6_K:    { float o = 0.0f; const VecPrep* p = &vp; dot1M_q6_k_t<1, false>(src, &p, &o); return o; }
        case GGML_Q8_0:    return dot_q8_0(src, vp.x, vp.K);
        case GGML_BF16:    return dot_bf16(src, vp.x, vp.K);
        case GGML_F32:     return dot_f32(src, vp.x, vp.K);
        default: {
            alignas(64) float tmp_stk[8192];
            std::vector<float> tmp_dyn;
            float* tmp = tmp_stk;
            if (vp.K > 8192) { tmp_dyn.resize((size_t)vp.K); tmp = tmp_dyn.data(); }
            dequant_row(src, t, vp.K, tmp);
            return dot_f32((const uint8_t*)tmp, vp.x, vp.K);
        }
    }
}

} // namespace orochi::dsv41
