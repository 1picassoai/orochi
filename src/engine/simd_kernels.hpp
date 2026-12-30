#pragma once
// simd_kernels.hpp — AVX2 / AVX-512 / FMA quantization, dot-product, and LM stage-1 kernels
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace orochi {

static inline float hsum256(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float mlp_act_f32(float x, bool use_gelu) {
    if (use_gelu) {
        if (x >= 10.0f) return x;
        if (x <= -10.0f) return 0.0f;
        float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + std::tanh(u));
    }
    if (x >= 10.0f) return x;
    if (x <= -10.0f) return 0.0f;
    float t = -x * 1.44269504f;
    int ki = (int)std::floor(t);
    float f = t - (float)ki;
    float p = 1.0f + f * (0.6931472f + f * (0.2402265f + f * (0.0555041f + f * 0.0096181f)));
    union { uint32_t u; float fl; } sc;
    sc.u = (uint32_t)(ki + 127) << 23;
    return x / (1.0f + p * sc.fl);
}

static inline void quant_x_s4(const float* x, int K, int8_t* xq, float* xs, float* xbias) {
    int ng = K >> 5;
    for (int g = 0; g < ng; ++g) {
        const float* xg = x + (g << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) { float a = std::fabs(xg[i]); if (a > amax) amax = a; }
        float s = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        xs[g] = s;
        int sum_q = 0;
        auto qf = [&](float v) -> int8_t {
            int q = (int)std::lrintf(v * inv);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            sum_q += q;
            return (int8_t)q;
        };
        int8_t* dst = xq + (g << 5);
        for (int u = 0; u < 4; ++u) {
            dst[     u * 4 + 0] = qf(xg[u * 8 + 0]);
            dst[     u * 4 + 1] = qf(xg[u * 8 + 4]);
            dst[     u * 4 + 2] = qf(xg[u * 8 + 1]);
            dst[     u * 4 + 3] = qf(xg[u * 8 + 5]);
            dst[16 + u * 4 + 0] = qf(xg[u * 8 + 2]);
            dst[16 + u * 4 + 1] = qf(xg[u * 8 + 6]);
            dst[16 + u * 4 + 2] = qf(xg[u * 8 + 3]);
            dst[16 + u * 4 + 3] = qf(xg[u * 8 + 7]);
        }
        xbias[g] = -8.0f * (float)sum_q * s;
    }
}

// 100% lane-exact group-128 activation quantizer matching 128-weight S4/S2 scale blocks (AVX2 vectorized!)
static inline void quant_x_s4_g128(const float* x, int K, int8_t* xq, float* xs, float* xbias, float* xs128) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);
    int nb128 = K >> 7;
    for (int b = 0; b < nb128; ++b) {
        const float* xb = x + (b << 7);
        __m256 mx0 = _mm256_setzero_ps(), mx1 = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 16) {
            mx0 = _mm256_max_ps(mx0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i)));
            mx1 = _mm256_max_ps(mx1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i + 8)));
        }
        __m256 mx = _mm256_max_ps(mx0, mx1);
        __m128 hi = _mm256_extractf128_ps(mx, 1);
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), hi);
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        float s = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        __m256 vinv = _mm256_set1_ps(inv);
        xs128[b] = s;
        for (int sub = 0; sub < 4; ++sub) {
            int g = (b << 2) + sub;
            const float* xg = x + (g << 5);
            xs[g] = s;
            int8_t* dst = xq + (g << 5);
            __m256i vsum = _mm256_setzero_si256();
            alignas(32) int32_t qv[8];
            for (int u = 0; u < 4; ++u) {
                __m256i qi = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xg + u * 8), vinv),
                                                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                qi = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, qi));
                vsum = _mm256_add_epi32(vsum, qi);
                _mm256_store_si256((__m256i*)qv, qi);
                dst[     u * 4 + 0] = (int8_t)qv[0];
                dst[     u * 4 + 1] = (int8_t)qv[4];
                dst[     u * 4 + 2] = (int8_t)qv[1];
                dst[     u * 4 + 3] = (int8_t)qv[5];
                dst[16 + u * 4 + 0] = (int8_t)qv[2];
                dst[16 + u * 4 + 1] = (int8_t)qv[6];
                dst[16 + u * 4 + 2] = (int8_t)qv[3];
                dst[16 + u * 4 + 3] = (int8_t)qv[7];
            }
            __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(vsum), _mm256_extracti128_si256(vsum, 1));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
            xbias[g] = -8.0f * (float)_mm_cvtsi128_si32(s4) * s;
        }
    }
}

static inline bool runtime_has_avx512f() {
    static const bool v = []() { __builtin_cpu_init(); return __builtin_cpu_supports("avx512f") != 0; }();
    return v;
}
static inline bool runtime_has_avx512vnni() {
    static const bool v = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vnni");
    }();
    return v;
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vnni,f16c"), noinline))
static float s4_row_dot_avx512_vnni(const uint32_t* qs, const uint16_t* sc16,
                                    const int8_t* xq, const float* xs, const float* xbias, int K) {
    const __m256i mask0f_256 = _mm256_set1_epi8(0x0F);
    const __m512i z512 = _mm512_setzero_si512();
    int ng = K >> 5;
    __m512 acc = _mm512_setzero_ps();
    float bsum = 0.0f;
    for (int g = 0; g < ng; g += 2) {
        __m128i r0 = _mm_loadu_si128((const __m128i*)(qs + (g << 2)));
        __m128i r1 = _mm_loadu_si128((const __m128i*)(qs + ((g + 1) << 2)));
        __m256i r2 = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
        __m256i lo = _mm256_and_si256(r2, mask0f_256);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(r2, 4), mask0f_256);
        __m256i w0 = _mm256_permute2x128_si256(lo, hi, 0x20);
        __m256i w1 = _mm256_permute2x128_si256(lo, hi, 0x31);
        __m512i w64 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
        __m512i x64 = _mm512_loadu_si512((const __m512i*)(xq + (g << 5)));
        __m512i p32 = _mm512_dpbusd_epi32(z512, w64, x64);
        float scg = _cvtsh_ss(sc16[g >> 2]);
        __m256 vs0 = _mm256_set1_ps(scg * xs[g]);
        __m256 vs1 = _mm256_set1_ps(scg * xs[g + 1]);
        __m512 vs  = _mm512_insertf32x8(_mm512_castps256_ps512(vs0), vs1, 1);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p32), vs, acc);
        bsum = fmaf(scg, xbias[g] + xbias[g + 1], bsum);
    }
    return _mm512_reduce_add_ps(acc) + bsum;
}

static inline float s4_row_dot_avx2_i8(const uint32_t* qs, const uint16_t* sc16,
                                       const int8_t* xq, const float* xs, const float* xbias, int K) {
    if (runtime_has_avx512vnni()) return s4_row_dot_avx512_vnni(qs, sc16, xq, xs, xbias, K);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    int ng = K >> 5;
    __m256 acc = _mm256_setzero_ps();
    float bsum = 0.0f;
    for (int g = 0; g < ng; ++g) {
        float scg = fp16_to_f32(sc16[g >> 2]);
        __m128i raw = _mm_loadu_si128((const __m128i*)(qs + (g << 2)));
        __m128i lo  = _mm_and_si128(raw, mask0f);
        __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        __m256i x32 = _mm256_loadu_si256((const __m256i*)(xq + (g << 5)));
        __m256i p16 = _mm256_maddubs_epi16(w32, x32);
        __m256i p32 = _mm256_madd_epi16(p16, ones16);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(scg * xs[g]), acc);
        bsum = fmaf(scg, xbias[g], bsum);
    }
    return hsum256(acc) + bsum;
}

static inline void s4_row_dot_batch_avx2_i8(const uint32_t* __restrict__ qs, const uint16_t* __restrict__ sc16,
                                            const int8_t* const* __restrict__ xq_b, const float* const* __restrict__ xs128_b,
                                            const float* const* __restrict__ xb128_b, int B, int K, float* __restrict__ out_v) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int nb128 = K >> 7;
    for (int b0 = 0; b0 < B; b0 += 8) {
        const int bn = std::min(8, B - b0);
        __m256 acc[8];
        float bsum[8];
        for (int t = 0; t < bn; ++t) { acc[t] = _mm256_setzero_ps(); bsum[t] = 0.0f; }
        for (int b = 0; b < nb128; ++b) {
            if (b + 2 < nb128) _mm_prefetch((const char*)(qs + ((size_t)(b + 2) << 4)), _MM_HINT_T0);
            float scg = fp16_to_f32(sc16[b]);
            const uint32_t* bq = qs + ((size_t)b << 4);
            __m128i r0 = _mm_loadu_si128((const __m128i*)(bq +  0));
            __m128i r1 = _mm_loadu_si128((const __m128i*)(bq +  4));
            __m128i r2 = _mm_loadu_si128((const __m128i*)(bq +  8));
            __m128i r3 = _mm_loadu_si128((const __m128i*)(bq + 12));
            __m256i w0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r0, mask0f)), _mm_and_si128(_mm_srli_epi16(r0, 4), mask0f), 1);
            __m256i w1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r1, mask0f)), _mm_and_si128(_mm_srli_epi16(r1, 4), mask0f), 1);
            __m256i w2 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r2, mask0f)), _mm_and_si128(_mm_srli_epi16(r2, 4), mask0f), 1);
            __m256i w3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r3, mask0f)), _mm_and_si128(_mm_srli_epi16(r3, 4), mask0f), 1);
            int xo = b << 7;
            for (int t = 0; t < bn; ++t) {
                const int tb = b0 + t;
                const int8_t* xb = xq_b[tb] + xo;
                __m256i s01 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i*)(xb +  0))),
                    _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i*)(xb + 32))));
                __m256i s23 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(w2, _mm256_loadu_si256((const __m256i*)(xb + 64))),
                    _mm256_maddubs_epi16(w3, _mm256_loadu_si256((const __m256i*)(xb + 96))));
                __m256i p32 = _mm256_madd_epi16(_mm256_add_epi16(s01, s23), ones16);
                acc[t]  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(scg * xs128_b[tb][b]), acc[t]);
                bsum[t] = fmaf(scg, xb128_b[tb][b], bsum[t]);
            }
        }
        for (int t = 0; t < bn; ++t) out_v[b0 + t] = hsum256(acc[t]) + bsum[t];
    }
}

__attribute__((target("avx512f"), noinline))
static void lm_stage1_tile_avx512(const int8_t* lm_col_i8, size_t V, int v0, int vn,
                                  const int* act_idx, const float* act_w, int C_ACT, float* out) {
    for (int k = 0; k < C_ACT; ++k) {
        const int8_t* col = lm_col_i8 + (size_t)act_idx[k] * V + v0;
        __m512 vw5 = _mm512_set1_ps(act_w[k]);
        int j = 0;
        for (; j + 16 <= vn; j += 16) {
            __m128i b16 = _mm_loadu_si128((const __m128i*)(col + j));
            __m512 f32  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b16));
            _mm512_storeu_ps(out + j, _mm512_fmadd_ps(f32, vw5, _mm512_loadu_ps(out + j)));
        }
        for (; j < vn; ++j) out[j] += (float)col[j] * act_w[k];
    }
}

__attribute__((target("avx512f"), noinline))
static void lm_stage1_tile_batch_avx512(const int8_t* lm_col_i8, size_t V, int v0, int vn,
                                        const int* act_idx, const float* act_w_flat, int B, int C_ACT,
                                        float* const* out_b) {
    for (int k = 0; k < C_ACT; ++k) {
        const int8_t* col = lm_col_i8 + (size_t)act_idx[k] * V + v0;
        const float* wk = act_w_flat + (size_t)k * B;
        for (int b0 = 0; b0 < B; b0 += 8) {
            const int bn = std::min(8, B - b0);
            __m512 vw[8];
            for (int b = 0; b < bn; ++b) vw[b] = _mm512_set1_ps(wk[b0 + b]);
            int j = 0;
            for (; j + 16 <= vn; j += 16) {
                __m128i b16 = _mm_loadu_si128((const __m128i*)(col + j));
                __m512 f32  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b16));
                for (int b = 0; b < bn; ++b) {
                    float* ob = out_b[b0 + b] + j;
                    _mm512_storeu_ps(ob, _mm512_fmadd_ps(f32, vw[b], _mm512_loadu_ps(ob)));
                }
            }
            for (; j < vn; ++j) {
                float fv = (float)col[j];
                for (int b = 0; b < bn; ++b) out_b[b0 + b][j] += fv * wk[b0 + b];
            }
        }
    }
}

__attribute__((target("avx512f"), noinline))
static float bf16_dot_avx512(const uint16_t* row, const float* x, int H) {
    __m512 acc5 = _mm512_setzero_ps();
    int c = 0;
    for (; c + 16 <= H; c += 16) {
        __m256i u16 = _mm256_loadu_si256((const __m256i*)(row + c));
        __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16);
        acc5 = _mm512_fmadd_ps(_mm512_castsi512_ps(u32), _mm512_loadu_ps(x + c), acc5);
    }
    float res = _mm512_reduce_add_ps(acc5);
    for (; c < H; ++c) res += bf16_to_f32(row[c]) * x[c];
    return res;
}

__attribute__((target("avx512f"), noinline))
static void reduce_tl_out_avx512(const std::vector<std::vector<float>>& tl_out, int nt, int H, float* out_sub) {
    const float* lo0 = tl_out[0].data();
    int i = 0;
    for (; i + 16 <= H; i += 16) {
        __m512 acc = _mm512_loadu_ps(lo0 + i);
        for (int t = 1; t < nt; ++t) acc = _mm512_add_ps(acc, _mm512_loadu_ps(tl_out[t].data() + i));
        _mm512_storeu_ps(out_sub + i, acc);
    }
    for (; i < H; ++i) { float acc = lo0[i]; for (int t = 1; t < nt; ++t) acc += tl_out[t][i]; out_sub[i] = acc; }
}


} // namespace orochi
