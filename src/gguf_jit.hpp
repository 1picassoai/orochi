#pragma once
// gguf_jit.hpp — Zero-dependency Pure C++17 Native Quantized GGUF v2/v3 JIT Loader
// Probes any existing local .gguf (Q4_K_M, Q5_K_M, Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1,
// Q2_K, Q3_K, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, F16, BF16, F32 — single or multi-part) directly off disk,
// extracts ModelConfig + embedded BPE tokenizer, and JIT-repacks weights into OROCHI's
// hardware-aware Dual-Brain GPU+RAM 4-bit S4 Vulkan layout with instant .cache reuse.
#include "bpe_tokenizer.hpp"
#include "engine/iq_tables.hpp"
#include "model_config.hpp"
#include "safetensors_jit.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace orochi {

namespace gguf {

enum GgmlType : uint32_t {
    GGML_F32     = 0,
    GGML_F16     = 1,
    GGML_Q4_0    = 2,
    GGML_Q4_1    = 3,
    GGML_Q5_0    = 6,
    GGML_Q5_1    = 7,
    GGML_Q8_0    = 8,
    GGML_Q8_1    = 9,
    GGML_Q2_K    = 10,
    GGML_Q3_K    = 11,
    GGML_Q4_K    = 12,
    GGML_Q5_K    = 13,
    GGML_Q6_K    = 14,
    GGML_IQ3_XXS = 18,
    GGML_IQ4_NL  = 20,
    GGML_IQ3_S   = 21,
    GGML_IQ2_S   = 22,
    GGML_IQ4_XS  = 23,
    GGML_BF16    = 30,
};

static inline const char* ggml_type_name(uint32_t t) {
    switch (t) {
        case GGML_F32:     return "F32";
        case GGML_F16:     return "F16";
        case GGML_BF16:    return "BF16";
        case GGML_Q4_0:    return "Q4_0";
        case GGML_Q4_1:    return "Q4_1";
        case GGML_Q5_0:    return "Q5_0";
        case GGML_Q5_1:    return "Q5_1";
        case GGML_Q8_0:    return "Q8_0";
        case GGML_Q8_1:    return "Q8_1";
        case GGML_Q2_K:    return "Q2_K";
        case GGML_Q3_K:    return "Q3_K";
        case GGML_Q4_K:    return "Q4_K";
        case GGML_Q5_K:    return "Q5_K";
        case GGML_Q6_K:    return "Q6_K";
        case GGML_IQ3_XXS: return "IQ3_XXS";
        case GGML_IQ4_NL:  return "IQ4_NL";
        case GGML_IQ3_S:   return "IQ3_S";
        case GGML_IQ2_S:   return "IQ2_S";
        case GGML_IQ4_XS:  return "IQ4_XS";
        default:           return "UNKNOWN";
    }
}

static inline int ggml_block_size(uint32_t t) {
    switch (t) {
        case GGML_F32: case GGML_F16: case GGML_BF16: return 1;
        case GGML_Q4_0: case GGML_Q4_1: case GGML_Q5_0: case GGML_Q5_1:
        case GGML_Q8_0: case GGML_Q8_1: case GGML_IQ4_NL: return 32;
        case GGML_Q2_K: case GGML_Q3_K: case GGML_Q4_K:
        case GGML_Q5_K: case GGML_Q6_K: case GGML_IQ3_XXS:
        case GGML_IQ3_S: case GGML_IQ2_S: case GGML_IQ4_XS: return 256;
        default: return 0;
    }
}

static inline size_t ggml_type_bytes(uint32_t t) {
    switch (t) {
        case GGML_F32:     return 4;
        case GGML_F16:     return 2;
        case GGML_BF16:    return 2;
        case GGML_Q4_0:    return 18;
        case GGML_Q4_1:    return 20;
        case GGML_Q5_0:    return 22;
        case GGML_Q5_1:    return 24;
        case GGML_Q8_0:    return 34;
        case GGML_Q8_1:    return 36;
        case GGML_Q2_K:    return 84;
        case GGML_Q3_K:    return 110;
        case GGML_Q4_K:    return 144;
        case GGML_Q5_K:    return 176;
        case GGML_Q6_K:    return 210;
        case GGML_IQ3_XXS: return 98;
        case GGML_IQ4_NL:  return 18;
        case GGML_IQ3_S:   return 110;
        case GGML_IQ2_S:   return 82;
        case GGML_IQ4_XS:  return 136;
        default:           return 0;
    }
}

static inline size_t ggml_type_size(uint32_t t) {
    return ggml_type_bytes(t);
}

static inline size_t ggml_row_bytes(uint32_t t, int64_t K) {
    int bs = ggml_block_size(t);
    size_t tb = ggml_type_bytes(t);
    if (bs <= 0 || tb == 0) return 0;
    return (size_t)((K + bs - 1) / bs) * tb;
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

static constexpr int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline bool dequant_ggml_row(const uint8_t* src, uint32_t t, int K, float* dst) {
    auto rd16 = [](const uint8_t* p) -> uint16_t { uint16_t v; std::memcpy(&v, p, 2); return v; };
    auto rd32 = [](const uint8_t* p) -> uint32_t { uint32_t v; std::memcpy(&v, p, 4); return v; };

    switch (t) {
    case GGML_F32:
        std::memcpy(dst, src, (size_t)K * 4);
        return true;
    case GGML_F16: {
        const uint16_t* p = (const uint16_t*)src;
        for (int i = 0; i < K; ++i) dst[i] = fp16_to_f32(p[i]);
        return true;
    }
    case GGML_BF16: {
        const uint16_t* p = (const uint16_t*)src;
        for (int i = 0; i < K; ++i) dst[i] = bf16_to_f32(p[i]);
        return true;
    }
    case GGML_Q8_0: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 34;
            float d = fp16_to_f32(rd16(bp));
            const int8_t* qs = (const int8_t*)(bp + 2);
            float* y = dst + b * 32;
            for (int j = 0; j < 32; ++j) y[j] = d * (float)qs[j];
        }
        return true;
    }
    case GGML_Q4_0: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 18;
            float d = fp16_to_f32(rd16(bp));
            const uint8_t* qs = bp + 2;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                y[j]      = d * (float)((int)(qs[j] & 0x0F) - 8);
                y[j + 16] = d * (float)((int)(qs[j] >> 4)   - 8);
            }
        }
        return true;
    }
    case GGML_Q4_1: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 20;
            float d = fp16_to_f32(rd16(bp));
            float m = fp16_to_f32(rd16(bp + 2));
            const uint8_t* qs = bp + 4;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                y[j]      = d * (float)(qs[j] & 0x0F) + m;
                y[j + 16] = d * (float)(qs[j] >> 4)   + m;
            }
        }
        return true;
    }
    case GGML_Q5_0: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 22;
            float d = fp16_to_f32(rd16(bp));
            uint32_t qh = rd32(bp + 2);
            const uint8_t* qs = bp + 6;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                int xh0 = ((qh >> j) & 1u) << 4;
                int xh1 = ((qh >> (j + 16)) & 1u) << 4;
                y[j]      = d * (float)(((int)(qs[j] & 0x0F) | xh0) - 16);
                y[j + 16] = d * (float)(((int)(qs[j] >> 4)   | xh1) - 16);
            }
        }
        return true;
    }
    case GGML_Q5_1: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 24;
            float d = fp16_to_f32(rd16(bp));
            float m = fp16_to_f32(rd16(bp + 2));
            uint32_t qh = rd32(bp + 4);
            const uint8_t* qs = bp + 8;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                int xh0 = ((qh >> j) & 1u) << 4;
                int xh1 = ((qh >> (j + 16)) & 1u) << 4;
                y[j]      = d * (float)((int)(qs[j] & 0x0F) | xh0) + m;
                y[j + 16] = d * (float)((int)(qs[j] >> 4)   | xh1) + m;
            }
        }
        return true;
    }
    case GGML_Q2_K: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 84;
            const uint8_t* scales = bp;
            const uint8_t* qs = bp + 16;
            float d = fp16_to_f32(rd16(bp + 80));
            float min_v = fp16_to_f32(rd16(bp + 82));
            float* y = dst + b * 256;
            const uint8_t* q = qs;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = scales[is++];
                    float dl = d * (float)(sc & 0xF);
                    float ml = min_v * (float)(sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l] >> shift) & 3) - ml;
                    sc = scales[is++];
                    dl = d * (float)(sc & 0xF);
                    ml = min_v * (float)(sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
                    shift += 2;
                }
                q += 32;
            }
        }
        return true;
    }
    case GGML_Q3_K: {
        int nb = K / 256;
        const uint32_t kmask1 = 0x03030303u;
        const uint32_t kmask2 = 0x0f0f0f0fu;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 110;
            const uint8_t* hm = bp;
            const uint8_t* q = bp + 32;
            uint32_t aux[4];
            std::memcpy(aux, bp + 96, 12);
            uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            const int8_t* scales = (const int8_t*)aux;
            float d_all = fp16_to_f32(rd16(bp + 108));
            float* y = dst + b * 256;
            int is = 0;
            uint8_t m = 1;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl = d_all * (float)(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l)
                        *y++ = dl * (float)((int)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                    dl = d_all * (float)(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l)
                        *y++ = dl * (float)((int)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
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
            float d    = fp16_to_f32(rd16(bp));
            float dmin = fp16_to_f32(rd16(bp + 2));
            const uint8_t* scales = bp + 4;
            const uint8_t* q = bp + 16;
            float* y = dst + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, scales, &sc, &m);
                float d1 = d * (float)sc, m1 = dmin * (float)m;
                get_scale_min_k4(is + 1, scales, &sc, &m);
                float d2 = d * (float)sc, m2 = dmin * (float)m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0xF) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4)  - m2;
                q += 32; is += 2;
            }
        }
        return true;
    }
    case GGML_Q5_K: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 176;
            float d    = fp16_to_f32(rd16(bp));
            float dmin = fp16_to_f32(rd16(bp + 2));
            const uint8_t* scales = bp + 4;
            const uint8_t* qh = bp + 16;
            const uint8_t* q  = bp + 48;
            float* y = dst + b * 256;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, scales, &sc, &m);
                float d1 = d * (float)sc, m1 = dmin * (float)m;
                get_scale_min_k4(is + 1, scales, &sc, &m);
                float d2 = d * (float)sc, m2 = dmin * (float)m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((q[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((q[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
                q += 32; is += 2; u1 <<= 2; u2 <<= 2;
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
            float d = fp16_to_f32(rd16(bp + 208));
            float* y = dst + b * 256;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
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
    case GGML_IQ3_XXS: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 98;
            float d = fp16_to_f32(rd16(bp));
            const uint8_t* qs = bp + 2;
            const uint8_t* scales_and_signs = qs + 64;
            float* y = dst + b * 256;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32 = rd32(scales_and_signs + 4 * ib32);
                float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    uint8_t signs = orochi::dsv41::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                    uint32_t g1 = orochi::dsv41::iq3xxs_grid[qs[2 * l + 0]];
                    uint32_t g2 = orochi::dsv41::iq3xxs_grid[qs[2 * l + 1]];
                    for (int j = 0; j < 4; ++j) {
                        float v1 = (float)((g1 >> (8 * j)) & 0xFFu);
                        float v2 = (float)((g2 >> (8 * j)) & 0xFFu);
                        y[j + 0] = db * v1 * ((signs & orochi::dsv41::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                        y[j + 4] = db * v2 * ((signs & orochi::dsv41::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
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
            float d = fp16_to_f32(rd16(bp));
            const uint8_t* qs     = bp + 2;
            const uint8_t* qh     = bp + 66;
            const uint8_t* signs  = bp + 74;
            const uint8_t* scales = bp + 106;
            float* y = dst + b * 256;
            for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                float db1 = d * (float)(1 + 2 * (scales[ib32 / 2] & 0x0F));
                float db2 = d * (float)(1 + 2 * (scales[ib32 / 2] >> 4));
                for (int l = 0; l < 4; ++l) {
                    uint32_t g1 = orochi::dsv41::iq3s_grid[qs[2 * l + 0] | (((uint32_t)qh[0] << (8 - 2 * l)) & 256u)];
                    uint32_t g2 = orochi::dsv41::iq3s_grid[qs[2 * l + 1] | (((uint32_t)qh[0] << (7 - 2 * l)) & 256u)];
                    for (int j = 0; j < 4; ++j) {
                        float v1 = (float)((g1 >> (8 * j)) & 0xFFu);
                        float v2 = (float)((g2 >> (8 * j)) & 0xFFu);
                        y[j + 0] = db1 * v1 * ((signs[l] & orochi::dsv41::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                        y[j + 4] = db1 * v2 * ((signs[l] & orochi::dsv41::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 8;
                signs += 4;
                for (int l = 0; l < 4; ++l) {
                    uint32_t g1 = orochi::dsv41::iq3s_grid[qs[2 * l + 0] | (((uint32_t)qh[1] << (8 - 2 * l)) & 256u)];
                    uint32_t g2 = orochi::dsv41::iq3s_grid[qs[2 * l + 1] | (((uint32_t)qh[1] << (7 - 2 * l)) & 256u)];
                    for (int j = 0; j < 4; ++j) {
                        float v1 = (float)((g1 >> (8 * j)) & 0xFFu);
                        float v2 = (float)((g2 >> (8 * j)) & 0xFFu);
                        y[j + 0] = db2 * v1 * ((signs[l] & orochi::dsv41::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                        y[j + 4] = db2 * v2 * ((signs[l] & orochi::dsv41::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qh += 2;
                qs += 8;
                signs += 4;
            }
        }
        return true;
    }
    case GGML_IQ2_S: {
        if (K < 0 || (K % 256) != 0) return false;
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp    = src + (size_t)b * 82;
            float d              = fp16_to_f32(rd16(bp));
            const uint8_t* qs    = bp + 2;
            const uint8_t* signs = bp + 34;
            const uint8_t* qh    = bp + 66;
            const uint8_t* sc    = bp + 74;
            float* y             = dst + (size_t)b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                const float db[2] = {
                    d * (0.5f + (float)(sc[ib] & 0x0Fu)) * 0.25f,
                    d * (0.5f + (float)(sc[ib] >> 4))    * 0.25f
                };
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gidx = (uint32_t)qs[l] | (((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u);
                    const uint64_t g    = orochi::dsv41::iq2s_grid[gidx];
                    const uint8_t  sg   = signs[l];
                    const float    dl   = db[l >> 1];
                    for (int j = 0; j < 8; ++j) {
                        const float gv = (float)((g >> (8 * j)) & 0xFFu);
                        y[j] = dl * gv * ((sg & orochi::dsv41::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 4;
                signs += 4;
            }
        }
        return true;
    }
    case GGML_IQ4_NL: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 18;
            float d = fp16_to_f32(rd16(bp));
            const uint8_t* qs = bp + 2;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                y[j]      = d * (float)kvalues_iq4nl[qs[j] & 0x0F];
                y[j + 16] = d * (float)kvalues_iq4nl[qs[j] >> 4];
            }
        }
        return true;
    }
    case GGML_IQ4_XS: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 136;
            float d = fp16_to_f32(rd16(bp));
            uint16_t scales_h = rd16(bp + 2);
            const uint8_t* scales_l = bp + 4;
            const uint8_t* qs = bp + 8;
            float* y = dst + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
                float dl = d * (float)(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[j]      = dl * (float)kvalues_iq4nl[qs[j] & 0x0F];
                    y[j + 16] = dl * (float)kvalues_iq4nl[qs[j] >> 4];
                }
                y += 32; qs += 16;
            }
        }
        return true;
    }
    default:
        return false;
    }
}

struct GgufTensor {
    std::string name;
    int ndims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t abs_offset = 0;
    int file_idx = 0;
};

struct GgufIndex {
    std::vector<std::string> files;
    uint64_t total_file_bytes = 0;
    std::unordered_map<std::string, std::string> kv_str;
    std::unordered_map<std::string, int64_t>     kv_int;
    std::unordered_map<std::string, double>      kv_flt;
    std::unordered_map<std::string, std::vector<int64_t>> kv_iarr;
    std::vector<std::string> tok_tokens;
    std::vector<std::string> tok_merges;
    std::vector<int32_t>     tok_types;
    std::unordered_map<std::string, GgufTensor> tensors;

    std::string get_s(const std::string& k, const std::string& def = "") const {
        auto it = kv_str.find(k); return it != kv_str.end() ? it->second : def;
    }
    int64_t get_i(const std::string& k, int64_t def = 0) const {
        auto it = kv_int.find(k); return it != kv_int.end() ? it->second : def;
    }
    double get_f(const std::string& k, double def = 0.0) const {
        auto it = kv_flt.find(k);
        if (it != kv_flt.end()) return it->second;
        auto iti = kv_int.find(k);
        return iti != kv_int.end() ? (double)iti->second : def;
    }
    bool has_tensor(const std::string& n) const { return tensors.count(n) > 0; }
};

static inline int fseek64(FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (int64_t)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

static inline uint64_t ftell64(FILE* f) {
#ifdef _WIN32
    return (uint64_t)_ftelli64(f);
#else
    return (uint64_t)ftello(f);
#endif
}

static inline bool read_exact(FILE* f, void* dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, f) == n;
}

static bool parse_single_gguf_header(const std::string& path, int file_idx, bool load_tok_arrays, GgufIndex& idx) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[OROCHI GGUF ERR] Cannot open %s\n", path.c_str()); return false; }

    auto rd_u32 = [&]() -> uint32_t { uint32_t v = 0; read_exact(f, &v, 4); return v; };
    auto rd_u64 = [&]() -> uint64_t { uint64_t v = 0; read_exact(f, &v, 8); return v; };
    auto rd_str = [&]() -> std::string {
        uint64_t n = rd_u64();
        if (n > 64ULL * 1024 * 1024) return "";
        std::string s((size_t)n, '\0');
        if (n > 0) read_exact(f, &s[0], (size_t)n);
        return s;
    };

    char magic[4]{};
    if (!read_exact(f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fclose(f);
        fprintf(stderr, "[OROCHI GGUF ERR] Invalid GGUF magic in %s\n", path.c_str());
        return false;
    }
    uint32_t ver = rd_u32();
    if (ver < 2 || ver > 3) {
        std::fclose(f);
        fprintf(stderr, "[OROCHI GGUF ERR] Unsupported GGUF version %u\n", ver);
        return false;
    }
    uint64_t n_tensors = rd_u64();
    uint64_t n_kv      = rd_u64();

    auto skip_scalar_bytes = [](uint32_t vt) -> size_t {
        switch (vt) {
            case 0: case 1: case 7: return 1;
            case 2: case 3:         return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };

    std::function<void(uint32_t, const std::string&, bool)> read_val = [&](uint32_t vt, const std::string& key, bool store) {
        switch (vt) {
            case 0: { uint8_t v = 0; read_exact(f, &v, 1); if (store) idx.kv_int[key] = v; break; }
            case 1: { int8_t  v = 0; read_exact(f, &v, 1); if (store) idx.kv_int[key] = v; break; }
            case 2: { uint16_t v = 0; read_exact(f, &v, 2); if (store) idx.kv_int[key] = v; break; }
            case 3: { int16_t  v = 0; read_exact(f, &v, 2); if (store) idx.kv_int[key] = v; break; }
            case 4: { uint32_t v = 0; read_exact(f, &v, 4); if (store) idx.kv_int[key] = v; break; }
            case 5: { int32_t  v = 0; read_exact(f, &v, 4); if (store) idx.kv_int[key] = v; break; }
            case 6: { float    v = 0; read_exact(f, &v, 4); if (store) idx.kv_flt[key] = v; break; }
            case 7: { uint8_t  v = 0; read_exact(f, &v, 1); if (store) idx.kv_int[key] = (v != 0 ? 1 : 0); break; }
            case 8: { std::string s = rd_str(); if (store) idx.kv_str[key] = std::move(s); break; }
            case 10: { uint64_t v = 0; read_exact(f, &v, 8); if (store) idx.kv_int[key] = (int64_t)v; break; }
            case 11: { int64_t  v = 0; read_exact(f, &v, 8); if (store) idx.kv_int[key] = v; break; }
            case 12: { double   v = 0; read_exact(f, &v, 8); if (store) idx.kv_flt[key] = v; break; }
            case 9: {
                uint32_t et = rd_u32();
                uint64_t cnt = rd_u64();
                if (load_tok_arrays && key == "tokenizer.ggml.tokens" && et == 8) {
                    idx.tok_tokens.reserve((size_t)cnt);
                    for (uint64_t i = 0; i < cnt; ++i) idx.tok_tokens.push_back(rd_str());
                } else if (load_tok_arrays && key == "tokenizer.ggml.merges" && et == 8) {
                    idx.tok_merges.reserve((size_t)cnt);
                    for (uint64_t i = 0; i < cnt; ++i) idx.tok_merges.push_back(rd_str());
                } else if (load_tok_arrays && key == "tokenizer.ggml.token_type" && (et == 5 || et == 4)) {
                    idx.tok_types.resize((size_t)cnt);
                    read_exact(f, idx.tok_types.data(), (size_t)cnt * 4);
                } else if (store && cnt <= 512 && (et == 0 || et == 1 || et == 2 || et == 3 || et == 4 || et == 5 || et == 7 || et == 10 || et == 11)) {
                    std::vector<int64_t> arr;
                    arr.reserve((size_t)cnt);
                    for (uint64_t i = 0; i < cnt; ++i) {
                        int64_t iv = 0;
                        switch (et) {
                            case 0: { uint8_t  v = 0; read_exact(f, &v, 1); iv = v; break; }
                            case 1: { int8_t   v = 0; read_exact(f, &v, 1); iv = v; break; }
                            case 2: { uint16_t v = 0; read_exact(f, &v, 2); iv = v; break; }
                            case 3: { int16_t  v = 0; read_exact(f, &v, 2); iv = v; break; }
                            case 4: { uint32_t v = 0; read_exact(f, &v, 4); iv = v; break; }
                            case 5: { int32_t  v = 0; read_exact(f, &v, 4); iv = v; break; }
                            case 7: { uint8_t  v = 0; read_exact(f, &v, 1); iv = (v != 0 ? 1 : 0); break; }
                            case 10: { uint64_t v = 0; read_exact(f, &v, 8); iv = (int64_t)v; break; }
                            case 11: { int64_t  v = 0; read_exact(f, &v, 8); iv = v; break; }
                        }
                        arr.push_back(iv);
                    }
                    idx.kv_iarr[key] = std::move(arr);
                } else if (et == 8) {
                    for (uint64_t i = 0; i < cnt; ++i) {
                        uint64_t n = rd_u64();
                        fseek64(f, ftell64(f) + n);
                    }
                } else if (size_t esz = skip_scalar_bytes(et); esz > 0) {
                    fseek64(f, ftell64(f) + cnt * esz);
                } else {
                    for (uint64_t i = 0; i < cnt; ++i) read_val(et, "", false);
                }
                break;
            }
            default: break;
        }
    };

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = rd_str();
        uint32_t vt = rd_u32();
        read_val(vt, key, file_idx == 0);
    }

    uint64_t align = (uint64_t)std::max<int64_t>(1, idx.get_i("general.alignment", 32));
    std::vector<GgufTensor> local_t;
    local_t.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t{};
        t.name = rd_str();
        t.ndims = (int)rd_u32();
        for (int d = 0; d < t.ndims; ++d) {
            uint64_t dv = rd_u64();
            if (d < 4) t.dims[d] = dv;
        }
        t.type = rd_u32();
        t.abs_offset = rd_u64(); // relative first; adjusted right below
        t.file_idx = file_idx;
        local_t.push_back(std::move(t));
    }

    uint64_t hdr_end = ftell64(f);
    uint64_t data_off = ((hdr_end + align - 1) / align) * align;
    std::fclose(f);

    for (auto& t : local_t) {
        t.abs_offset += data_off;
        idx.tensors[t.name] = std::move(t);
    }
    return true;
}

static bool open_gguf_index(const std::string& spec_path, bool load_tok_arrays, GgufIndex& idx) {
    namespace fs = std::filesystem;
    idx = GgufIndex{};
    std::string main_file = spec_path;
    if (fs::is_directory(spec_path)) {
        std::vector<std::string> found;
        for (auto& e : fs::directory_iterator(spec_path)) {
            if (!e.is_regular_file()) continue;
            std::string p = e.path().string();
            if (p.size() > 5 && p.substr(p.size() - 5) == ".gguf") found.push_back(p);
        }
        std::sort(found.begin(), found.end());
        if (found.empty()) {
            fprintf(stderr, "[OROCHI GGUF ERR] No .gguf files found in %s\n", spec_path.c_str());
            return false;
        }
        main_file = found[0];
    }

    // Detect multi-part split pattern: *-00001-of-0000N.gguf
    size_t of_pos = main_file.rfind("-of-");
    if (of_pos != std::string::npos && of_pos >= 6 && main_file.size() >= of_pos + 14 &&
        main_file.substr(main_file.size() - 5) == ".gguf") {
        std::string prefix = main_file.substr(0, of_pos - 5);
        std::string total_s = main_file.substr(of_pos + 4, 5);
        int total_n = std::atoi(total_s.c_str());
        if (total_n > 1 && total_n <= 64) {
            for (int k = 1; k <= total_n; ++k) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%05d-of-%05d.gguf", k, total_n);
                std::string part = prefix + buf;
                if (fs::exists(part)) idx.files.push_back(part);
            }
        }
    }
    if (idx.files.empty()) idx.files.push_back(main_file);

    for (size_t fi = 0; fi < idx.files.size(); ++fi) {
        std::error_code ec;
        idx.total_file_bytes += fs::file_size(idx.files[fi], ec);
        if (!parse_single_gguf_header(idx.files[fi], (int)fi, load_tok_arrays && fi == 0, idx))
            return false;
    }
    return true;
}

static bool is_gguf_spec(const std::string& spec) {
    namespace fs = std::filesystem;
    if (spec.size() >= 5 && spec.substr(spec.size() - 5) == ".gguf") return true;
    std::error_code ec;
    if (fs::is_directory(spec, ec)) {
        bool has_gguf = false, has_cfg = false;
        for (auto& e : fs::directory_iterator(spec, ec)) {
            if (!e.is_regular_file()) continue;
            std::string fn = e.path().filename().string();
            if (fn == "config.json") has_cfg = true;
            if (fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf") has_gguf = true;
        }
        return has_gguf && !has_cfg;
    }
    return false;
}

static bool load_tokenizer_from_gguf(const std::string& spec, BpeTokenizer& tok) {
    GgufIndex idx;
    if (!open_gguf_index(spec, true, idx)) return false;
    if (idx.tok_tokens.empty()) {
        fprintf(stderr, "[OROCHI GGUF ERR] No embedded tokenizer.ggml.tokens in %s\n", spec.c_str());
        return false;
    }
    tok = BpeTokenizer();
    std::string tmodel = idx.get_s("tokenizer.ggml.model", "gpt2");
    if (tmodel == "llama" || tmodel == "spm") tok.use_metaspace = true;

    int V = (int)idx.tok_tokens.size();
    tok.id_to_tok.resize(V);
    tok.vocab.reserve((size_t)V * 2);
    for (int id = 0; id < V; ++id) {
        const std::string& s = idx.tok_tokens[id];
        tok.id_to_tok[id] = s;
        tok.vocab[s] = id;
        int32_t tt = (id < (int)idx.tok_types.size()) ? idx.tok_types[id] : 1;
        if ((tt == 3 || tt == 4) && !s.empty()) {
            tok.added_tokens.push_back({s, id});
        }
    }
    std::sort(tok.added_tokens.begin(), tok.added_tokens.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    tok.merges.reserve(idx.tok_merges.size() * 2 + 16);
    for (size_t rank = 0; rank < idx.tok_merges.size(); ++rank) {
        const std::string& m = idx.tok_merges[rank];
        size_t sp = m.find(' ');
        if (sp != std::string::npos) {
            std::string key = m.substr(0, sp) + '\x01' + m.substr(sp + 1);
            tok.merges[key] = (int)rank;
        }
    }
    printf("[OROCHI GGUF BPE] Loaded embedded tokenizer: %d vocab, %zu merges, %zu special tokens (0%% Python!)\n",
           V, tok.merges.size(), tok.added_tokens.size());
    fflush(stdout);
    return true;
}

static bool build_config_from_gguf(const GgufIndex& idx, ModelConfig& C) {
    C = ModelConfig{};
    std::string arch = idx.get_s("general.architecture", "");
    if (arch.empty()) {
        fprintf(stderr, "[OROCHI GGUF ERR] Missing general.architecture metadata\n");
        return false;
    }
    std::string ap = arch + ".";

    if (arch == "qwen35moe")      C.model_type = "qwen3_5_moe";
    else if (arch == "qwen35")    C.model_type = "qwen3_5";
    else if (arch == "qwen3moe")  C.model_type = "qwen3_moe";
    else if (arch == "glm4moe")   C.model_type = "glm4_moe";
    else                          C.model_type = arch;

    C.hidden_size         = (int)idx.get_i(ap + "embedding_length", 0);
    C.num_hidden_layers   = (int)idx.get_i(ap + "block_count", 0);
    C.num_attention_heads = (int)idx.get_i(ap + "attention.head_count", 0);
    C.num_key_value_heads = (int)idx.get_i(ap + "attention.head_count_kv", C.num_attention_heads);
    C.head_dim            = (int)idx.get_i(ap + "attention.key_length",
                                           C.num_attention_heads > 0 ? C.hidden_size / C.num_attention_heads : 128);
    C.intermediate_size   = (int)idx.get_i(ap + "feed_forward_length", 0);
    C.rms_norm_eps        = (float)idx.get_f(ap + "attention.layer_norm_rms_epsilon", 1e-6);
    C.rope_theta          = (float)idx.get_f(ap + "rope.freq_base", 1000000.0);

    int rope_dims = (int)idx.get_i(ap + "rope.dimension_count", C.head_dim);
    C.rot_dim = (rope_dims > 0 && rope_dims <= C.head_dim) ? rope_dims : C.head_dim;
    C.partial_rotary_factor = (C.head_dim > 0) ? ((float)C.rot_dim / (float)C.head_dim) : 1.0f;

    // Vocab size directly from token_embd.weight [H, V]
    if (auto it = idx.tensors.find("token_embd.weight"); it != idx.tensors.end()) {
        C.vocab_size = (int)it->second.dims[1];
        if (C.hidden_size <= 0) C.hidden_size = (int)it->second.dims[0];
    }
    C.tie_word_embeddings = !idx.has_tensor("output.weight");

    // GGUF converters already bake (1 + w) into RMSNorm tensors for Qwen3.5 / Gemma!
    C.one_plus_w_norm = false;

    // Hybrid DeltaNet + Full Attention auto-detection
    int fai = (int)idx.get_i(ap + "full_attention_interval", 0);
    bool has_ssm_tensors = idx.has_tensor("blk.0.ssm_a") || idx.has_tensor("blk.0.ssm_conv1d.weight");
    if (has_ssm_tensors || fai > 1) {
        C.has_deltanet = true;
        C.deltanet_tiled_v = true; // llama.cpp GGUF reorders V heads into tiled broadcast order!
        C.full_attention_interval = (fai > 1) ? fai : 4;
        C.lin_conv = (int)idx.get_i(ap + "ssm.conv_kernel", 4);
        C.lin_kd   = (int)idx.get_i(ap + "ssm.state_size", 128);
        C.lin_nk   = (int)idx.get_i(ap + "ssm.group_count", 16);
        C.lin_nv   = (int)idx.get_i(ap + "ssm.time_step_rank", 32);
        int inner  = (int)idx.get_i(ap + "ssm.inner_size", C.lin_nv * 128);
        C.lin_vd   = (C.lin_nv > 0) ? (inner / C.lin_nv) : 128;
    } else {
        C.has_deltanet = false;
        C.full_attention_interval = 1;
    }
    C.n_lin_layers = 0; C.n_full_layers = 0;
    for (int li = 0; li < C.num_hidden_layers; ++li) {
        if (C.is_linear_layer(li)) C.n_lin_layers++; else C.n_full_layers++;
    }

    // Probe first full-attention layer directly from tensor directory (0% hardcoding!)
    int first_full = 0;
    for (int li = 0; li < C.num_hidden_layers; ++li) if (!C.is_linear_layer(li)) { first_full = li; break; }
    std::string fbp = "blk." + std::to_string(first_full) + ".";
    C.has_qk_norm  = idx.has_tensor(fbp + "attn_q_norm.weight") && idx.has_tensor(fbp + "attn_k_norm.weight");
    C.has_qkv_bias = idx.has_tensor(fbp + "attn_q.bias");
    if (auto itq = idx.tensors.find(fbp + "attn_q.weight"); itq != idx.tensors.end()) {
        int q_out = (int)itq->second.dims[1];
        int q_dim = C.num_attention_heads * C.head_dim;
        if (q_dim > 0 && q_out == q_dim * 2) C.has_q_gate = true;
    }
    if (!C.has_deltanet && idx.has_tensor(fbp + "attn_gate.weight")) {
        C.has_q_gate = true;
    }
    if (idx.has_tensor("blk.0.ffn_norm.weight") && idx.has_tensor("blk.0.post_attention_norm.weight") &&
        idx.has_tensor("blk.0.post_ffw_norm.weight")) {
        C.has_post_norms = true;
    }

    // Sliding-window attention pattern, logit scale & softcapping (Muse Glimmer, Gemma, etc.)
    C.sliding_window = (int)idx.get_i(ap + "attention.sliding_window", 0);
    if (auto itsw = idx.kv_iarr.find(ap + "attention.sliding_window_pattern"); itsw != idx.kv_iarr.end()) {
        C.layer_is_sliding.assign(C.num_hidden_layers, 0);
        for (int li = 0; li < C.num_hidden_layers && li < (int)itsw->second.size(); ++li)
            C.layer_is_sliding[li] = (itsw->second[li] != 0) ? 1 : 0;
    }
    C.final_logit_softcapping = (float)idx.get_f(ap + "final_logit_softcapping", 0.0);
    C.logit_scale             = (float)idx.get_f(ap + "logit_scale", 1.0);
    C.default_temp            = (float)idx.get_f("general.sampling.temp", 0.0);
    C.default_top_p           = (float)idx.get_f("general.sampling.top_p", 0.0);
    C.default_top_k           = (int)idx.get_i("general.sampling.top_k", 0);

    // MoE auto-detection directly from GGUF metadata + tensors
    C.num_experts         = (int)idx.get_i(ap + "expert_count", 0);
    C.num_experts_per_tok = (int)idx.get_i(ap + "expert_used_count", 0);
    if (C.num_experts > 1 && C.num_experts_per_tok > 0) {
        C.is_moe = true;
        C.moe_intermediate_size = (int)idx.get_i(ap + "expert_feed_forward_length", 0);
        C.shared_expert_intermediate_size = (int)idx.get_i(ap + "expert_shared_feed_forward_length", 0);
        if (C.shared_expert_intermediate_size <= 0) {
            int nsh = (int)idx.get_i(ap + "expert_shared_count", 0);
            if (nsh > 0) C.shared_expert_intermediate_size = nsh * C.moe_intermediate_size;
        }
        // Detect leading dense layers automatically from tensor presence!
        int lead_dense = (int)idx.get_i(ap + "leading_dense_block_count", -1);
        if (lead_dense < 0) {
            lead_dense = 0;
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                std::string bp = "blk." + std::to_string(li) + ".";
                if (!idx.has_tensor(bp + "ffn_gate_exps.weight") && idx.has_tensor(bp + "ffn_gate.weight"))
                    lead_dense = li + 1;
                else break;
            }
        }
        C.first_k_dense_replace = lead_dense;
        int gating = (int)idx.get_i(ap + "expert_gating_func", 0); // 1=softmax, 2=sigmoid
        C.use_sigmoid_router = (gating == 2) || (arch == "glm4moe") || (arch == "deepseek2");
        C.routed_scaling_factor = (float)idx.get_f(ap + "expert_weights_scale", 1.0);
        C.norm_topk_prob = (idx.get_i(ap + "expert_weights_norm", 1) != 0);
        if (C.intermediate_size <= 0)
            C.intermediate_size = std::max(C.moe_intermediate_size, C.shared_expert_intermediate_size);
    }

    // Architecture-specific flags (Gemma GeGLU, Muse Glimmer, thinking support)
    if (arch.find("gemma") != std::string::npos) {
        C.use_gelu = true;
        C.embed_scale = std::sqrt((float)C.hidden_size);
    }
    if (arch == "muse-glimmer") {
        C.embed_rms_norm = true;
        C.global_no_rope = true;
        C.post_norm_eps  = 1e-8f;
        C.supports_thinking = true;
        if (C.layer_is_sliding.empty() && C.sliding_window > 0) {
            C.layer_is_sliding.assign(C.num_hidden_layers, 1);
            for (int li = 3; li < C.num_hidden_layers; li += 4) C.layer_is_sliding[li] = 0;
        }
    }
    if (arch.find("qwen3") != std::string::npos || arch == "glm4moe" || arch == "deepseek2") {
        C.supports_thinking = true;
    }

    // EOS & BOS tokens
    C.bos_token_id = (int)idx.get_i("tokenizer.ggml.bos_token_id", -1);
    int eos_id = (int)idx.get_i("tokenizer.ggml.eos_token_id", -1);
    if (eos_id >= 0) C.eos_token_ids.push_back(eos_id);
    int eot_id = (int)idx.get_i("tokenizer.ggml.eot_token_id", -1);
    if (eot_id >= 0 && std::find(C.eos_token_ids.begin(), C.eos_token_ids.end(), eot_id) == C.eos_token_ids.end())
        C.eos_token_ids.push_back(eot_id);

    return C.hidden_size > 0 && C.num_hidden_layers > 0 && C.vocab_size > 0;
}

static bool load_config_from_gguf(const std::string& spec, ModelConfig& C) {
    GgufIndex idx;
    if (!open_gguf_index(spec, false, idx)) return false;
    return build_config_from_gguf(idx, C);
}

static bool jit_load_gguf(const std::string& spec, uint64_t vram_budget_bytes,
                          int n_threads, bool use_cache, JitPackedModel& out) {
    auto t0 = std::chrono::steady_clock::now();
    GgufIndex idx;
    if (!open_gguf_index(spec, false, idx)) return false;
    if (!build_config_from_gguf(idx, out.cfg)) return false;
    out.raw_model_bytes = idx.total_file_bytes;

    // Cache file right next to the primary GGUF file -> instant <3s reloads!
    std::string cache_path = idx.files[0] + ".orochi_s4.v9." +
                             std::to_string(vram_budget_bytes / (1024ULL * 1024ULL)) + "M.cache";
    if (use_cache && try_load_oro_cache(cache_path, vram_budget_bytes, out)) {
        out.loaded_from_cache = true;
        out.raw_model_bytes = idx.total_file_bytes;
        out.jit_compress_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[OROCHI GGUF CACHE] Instant load: %.2f GiB GPU + %.2f GiB RAM in %.2fs!\n",
               (double)(out.gpu_slab0.size() + out.gpu_slab1.size() + out.gpu_slab2.size() + out.gpu_slab3.size()) / 1073741824.0,
               (double)out.cpu_slab.size() / 1073741824.0, out.jit_compress_sec);
        fflush(stdout);
        return true;
    }

    const auto& C = out.cfg;
    int H = C.hidden_size, I = C.intermediate_size;
    int MI = C.moe_intermediate_size, SI = C.shared_expert_intermediate_size;
    int lin_kdim = C.lin_nk * C.lin_kd;
    int lin_vdim = C.lin_nv * C.lin_vd;
    int lin_c    = lin_kdim * 2 + lin_vdim;

    auto s4_bytes = [](int M, int K) -> uint64_t {
        return (((uint64_t)M * (K / 2) + 15ULL) & ~15ULL) + s4_scale_bytes(M, K);
    };

    const uint64_t MAX_SLAB = 3850ULL * 1024 * 1024;
    uint64_t gpu_avail = std::min<uint64_t>(4ULL * MAX_SLAB, vram_budget_bytes);

    uint64_t full_attn_s4 = 0, lin_s4 = 0;
    for (int li = 0; li < C.num_hidden_layers; ++li) {
        if (C.is_linear_layer(li)) {
            lin_s4 += s4_bytes(lin_c, H) + s4_bytes(lin_vdim, H) + s4_bytes(H, lin_vdim);
        } else {
            int lhd = C.layer_head_dim(li);
            int lnkv = C.layer_n_kv(li);
            int lqdim = C.num_attention_heads * lhd;
            int lqout = C.has_q_gate ? (lqdim * 2) : lqdim;
            int lkvdim = lnkv * lhd;
            full_attn_s4 += s4_bytes(lqout, H) + s4_bytes(lkvdim, H) * 2ULL + s4_bytes(H, lqdim);
        }
    }
    uint64_t one_mlp_s4 = s4_bytes(I, H) * 2 + s4_bytes(H, I);

    bool dense_hot_mode = false, dense_gate_in_cpu = false;
    int dense_k_hot = I;
    bool moe_has_shared = false, moe_has_shgate = false, moe_has_rbias = false;

    if (C.is_moe) {
        int fm = std::min(C.num_hidden_layers - 1, std::max(0, C.first_k_dense_replace));
        std::string fmp = "blk." + std::to_string(fm) + ".";
        moe_has_shared = (SI > 0) && idx.has_tensor(fmp + "ffn_gate_shexp.weight");
        moe_has_shgate = moe_has_shared && idx.has_tensor(fmp + "ffn_gate_inp_shexp.weight");
        moe_has_rbias  = idx.has_tensor(fmp + "exp_probs_b.bias");

        uint64_t g_qb = ((uint64_t)MI * (H / 2) + 15ULL) & ~15ULL;
        uint64_t g_sb = s4_scale_bytes(MI, H);
        uint64_t d_qb = ((uint64_t)H * (MI / 2) + 15ULL) & ~15ULL;
        uint64_t d_sb = s4_scale_bytes(H, MI);
        out.exp_off_gq = 0;
        out.exp_off_gs = g_qb;
        out.exp_off_uq = g_qb + g_sb;
        out.exp_off_us = out.exp_off_uq + g_qb;
        out.exp_off_dq = out.exp_off_us + g_sb;
        out.exp_off_ds = out.exp_off_dq + d_qb;
        out.exp_one_bytes = out.exp_off_ds + d_sb;

        int n_dense_l = std::min(C.num_hidden_layers, std::max(0, C.first_k_dense_replace));
        int n_moe_l   = std::max(1, C.num_hidden_layers - n_dense_l);
        uint64_t sh_bytes = moe_has_shared ? (s4_bytes(SI, H) * 2 + s4_bytes(H, SI)) : 0ULL;
        uint64_t bb_bytes = full_attn_s4 + lin_s4 + (uint64_t)n_dense_l * one_mlp_s4 + (uint64_t)n_moe_l * sh_bytes;
        uint64_t rem = (gpu_avail > bb_bytes + 160ULL * 1024 * 1024) ? (gpu_avail - bb_bytes - 160ULL * 1024 * 1024) : 0ULL;
        uint64_t per_l = rem / (uint64_t)n_moe_l;
        out.gpu_hot_per_layer = std::min(C.num_experts, (int)(per_l / std::max<uint64_t>(1ULL, out.exp_one_bytes)));
    }
    int n_gpu_dense_mlps = 0;
    if (!C.is_moe) {
        uint64_t bb_bytes = full_attn_s4 + lin_s4;
        uint64_t all_gate_s4 = (uint64_t)C.num_hidden_layers * s4_bytes(I, H);
        uint64_t rem_all = (gpu_avail > bb_bytes + 64ULL * 1024 * 1024) ? (gpu_avail - bb_bytes - 64ULL * 1024 * 1024) : 0ULL;
        n_gpu_dense_mlps = std::min(C.num_hidden_layers, (int)(rem_all / std::max<uint64_t>(1ULL, one_mlp_s4)));
        if (n_gpu_dense_mlps < C.num_hidden_layers) {
            dense_hot_mode = true;
            if (gpu_avail > bb_bytes + all_gate_s4 + 220ULL * 1024 * 1024) {
                uint64_t rem_hot = gpu_avail - bb_bytes - all_gate_s4 - 180ULL * 1024 * 1024;
                uint64_t row_bytes = (uint64_t)(H / 2) + (uint64_t)s4_row_s16_stride(H) * 2ULL;
                uint64_t per_layer_hot_bytes = rem_hot / (uint64_t)C.num_hidden_layers;
                int kh = (int)(per_layer_hot_bytes / (2ULL * row_bytes));
                dense_k_hot = std::min(I - 32, std::max(256, kh & ~31));
            } else {
                dense_gate_in_cpu = true;
                dense_k_hot = 256;
            }
            n_gpu_dense_mlps = C.num_hidden_layers;
        }
    }
    out.gpu_mlp_layers = C.is_moe ? C.num_hidden_layers : n_gpu_dense_mlps;

    uint64_t cur0 = 0, cur1 = 0, cur2 = 0, cur3 = 0, curc = 0;
    auto alloc_gpu = [&](int M, int K) -> S4Matrix {
        S4Matrix m{}; m.M = M; m.K = K; m.fmt = FMT_S4;
        uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
        uint64_t sb = s4_scale_bytes(M, K);
        uint64_t tot = qb + sb;
        if (cur0 + tot <= MAX_SLAB)      { m.slab_id = 0; m.off_q = cur0; m.off_s = cur0 + qb; cur0 += tot; }
        else if (cur1 + tot <= MAX_SLAB) { m.slab_id = 1; m.off_q = cur1; m.off_s = cur1 + qb; cur1 += tot; }
        else if (cur2 + tot <= MAX_SLAB) { m.slab_id = 2; m.off_q = cur2; m.off_s = cur2 + qb; cur2 += tot; }
        else                             { m.slab_id = 3; m.off_q = cur3; m.off_s = cur3 + qb; cur3 += tot; }
        return m;
    };
    auto alloc_cpu = [&](int M, int K) -> S4Matrix {
        S4Matrix m{}; m.M = M; m.K = K; m.fmt = FMT_S4;
        uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
        uint64_t sb = s4_scale_bytes(M, K);
        m.slab_id = -1; m.off_q = curc; m.off_s = curc + qb; curc += qb + sb;
        return m;
    };
    auto alloc_misc = [&](int nf) -> uint32_t {
        uint32_t off = (uint32_t)out.misc_f32.size();
        out.misc_f32.resize(out.misc_f32.size() + nf, 0.0f);
        return off;
    };

    out.layers.resize(C.num_hidden_layers);
    struct RemapTarget {
        S4Matrix* m = nullptr;
        int n_heads = 0, D = 0, dst_head_stride = 0, dst_head_off = 0, rope_unperm_rd = 0;
    };
    std::unordered_map<std::string, S4Matrix*>    mat_targets;
    std::unordered_map<std::string, RemapTarget>  remap_targets;
    std::unordered_map<std::string, uint32_t>     misc_targets;
    std::unordered_map<std::string, int>          misc_rope_unperm;
    std::unordered_set<std::string>               ssm_a_names;
    std::unordered_map<std::string, int> exp_gate_l, exp_up_l, exp_down_l;
    std::string arch_s = idx.get_s("general.architecture", "");
    bool gguf_rope_norm = (arch_s == "llama" || arch_s == "muse-glimmer" || arch_s == "deepseek2" || arch_s == "cohere2");

    // Dense Split-Neuron per-layer staging (streams 1 layer = ~370 MiB peak instead of 30 GiB all-layers buffer for 70B+!)
    std::vector<std::vector<uint8_t>> tmp_g_buf, tmp_u_buf, tmp_d_buf;
    std::vector<uint8_t> tmp_l_mask;
    std::unordered_map<std::string, int> dense_hot_gate_l, dense_hot_up_l, dense_hot_down_l;
    std::vector<std::vector<float>> gn_sal, un_sal, dn_sal;
    const uint64_t dense_mat_qb = ((uint64_t)I * (H / 2) + 15ULL) & ~15ULL;
    const uint64_t dense_mat_sb = s4_scale_bytes(I, H);
    const uint64_t dense_mat_tot = dense_mat_qb + dense_mat_sb;
    if (dense_hot_mode) {
        tmp_g_buf.resize(C.num_hidden_layers);
        tmp_u_buf.resize(C.num_hidden_layers);
        tmp_d_buf.resize(C.num_hidden_layers);
        tmp_l_mask.assign(C.num_hidden_layers, 0);
        gn_sal.assign(C.num_hidden_layers, std::vector<float>(I, 1.0f));
        un_sal.assign(C.num_hidden_layers, std::vector<float>(I, 1.0f));
        dn_sal.assign(C.num_hidden_layers, std::vector<float>(I, 1.0f));
    }
    auto flush_dense_layer = [&](int li) {
        if (tmp_l_mask[li] != 7) return;
        const auto& L = out.layers[li];
        int kh = L.gpu_hot_experts, kc = I - kh;
        size_t row_qb = (size_t)(H / 2);
        size_t row_sb = s4_row_s16_stride(H) * 2;
        std::vector<std::pair<float, int>> sc(I);
        for (int j = 0; j < I; ++j) sc[j] = {gn_sal[li][j] * un_sal[li][j] * dn_sal[li][j], j};
        std::nth_element(sc.begin(), sc.begin() + kh, sc.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
        std::vector<int> perm(I);
        for (int k = 0; k < I; ++k) perm[k] = sc[k].second;
        std::sort(perm.begin(), perm.begin() + kh);
        std::sort(perm.begin() + kh, perm.end());
        auto copy_perm = [&](const std::vector<uint8_t>& src_b, const S4Matrix& dst_m, int src_start, int count) {
            uint8_t* dslab = out.gpu_slab_ptr(dst_m.slab_id);
            const uint8_t* sq = src_b.data();
            const uint8_t* ss = src_b.data() + dense_mat_qb;
            uint8_t* dq = dslab + dst_m.off_q;
            uint8_t* ds = dslab + dst_m.off_s;
            for (int k = 0; k < count; ++k) {
                int j = perm[src_start + k];
                std::memcpy(dq + (size_t)k * row_qb, sq + (size_t)j * row_qb, row_qb);
                std::memcpy(ds + (size_t)k * row_sb, ss + (size_t)j * row_sb, row_sb);
            }
        };
        copy_perm(tmp_g_buf[li], L.wgate,          0,  I);
        copy_perm(tmp_u_buf[li], L.wup,            0,  kh);
        copy_perm(tmp_d_buf[li], L.wdown,          0,  kh);
        copy_perm(tmp_u_buf[li], L.cpu_cold_up,    kh, kc);
        copy_perm(tmp_d_buf[li], L.cpu_cold_downT, kh, kc);
        std::vector<uint8_t>().swap(tmp_g_buf[li]);
        std::vector<uint8_t>().swap(tmp_u_buf[li]);
        std::vector<uint8_t>().swap(tmp_d_buf[li]);
        tmp_l_mask[li] = 8;
    };

    int l_cnt = 0, f_cnt = 0;
    for (int li = 0; li < C.num_hidden_layers; ++li) {
        auto& L = out.layers[li];
        L.is_lin = C.is_linear_layer(li);
        L.is_sliding = C.is_sliding_layer(li);
        std::string bp = "blk." + std::to_string(li) + ".";

        L.in_ln_off = alloc_misc(H);
        misc_targets[bp + "attn_norm.weight"] = L.in_ln_off;
        L.post_ln_off = alloc_misc(H);
        if (idx.has_tensor(bp + "post_attention_norm.weight"))
            misc_targets[bp + "post_attention_norm.weight"] = L.post_ln_off;
        else
            misc_targets[bp + "ffn_norm.weight"] = L.post_ln_off;
        if (C.has_post_norms) {
            L.has_post_norms = true;
            L.pre_ff_ln_off  = alloc_misc(H); misc_targets[bp + "ffn_norm.weight"]      = L.pre_ff_ln_off;
            L.post_ff_ln_off = alloc_misc(H); misc_targets[bp + "post_ffw_norm.weight"] = L.post_ff_ln_off;
        }

        if (L.is_lin) {
            L.lin_idx = l_cnt++;
            L.wqkv = alloc_gpu(lin_c, H);    mat_targets[bp + "attn_qkv.weight"]  = &L.wqkv;
            L.wz   = alloc_gpu(lin_vdim, H); mat_targets[bp + "attn_gate.weight"] = &L.wz;
            L.wout = alloc_gpu(H, lin_vdim); mat_targets[bp + "ssm_out.weight"]   = &L.wout;
            L.conv1d_off   = alloc_misc(lin_c * C.lin_conv); misc_targets[bp + "ssm_conv1d.weight"] = L.conv1d_off;
            L.alog_off     = alloc_misc(C.lin_nv);           misc_targets[bp + "ssm_a"]             = L.alog_off;
            ssm_a_names.insert(bp + "ssm_a");
            L.dt_bias_off  = alloc_misc(C.lin_nv);           misc_targets[bp + "ssm_dt.bias"]       = L.dt_bias_off;
            L.lin_norm_off = alloc_misc(C.lin_vd);           misc_targets[bp + "ssm_norm.weight"]   = L.lin_norm_off;
            L.in_a_off     = alloc_misc(C.lin_nv * H);       misc_targets[bp + "ssm_alpha.weight"]  = L.in_a_off;
            L.in_b_off     = alloc_misc(C.lin_nv * H);       misc_targets[bp + "ssm_beta.weight"]   = L.in_b_off;
        } else {
            L.full_idx = f_cnt++;
            int lhd    = C.layer_head_dim(li);
            int lnkv   = C.layer_n_kv(li);
            int lqdim  = C.num_attention_heads * lhd;
            int lqout  = C.has_q_gate ? (lqdim * 2) : lqdim;
            int lkvdim = lnkv * lhd;
            int lrd    = gguf_rope_norm ? C.layer_rot_dim(li) : 0;
            bool split_q_gate = C.has_q_gate && idx.has_tensor(bp + "attn_gate.weight");
            L.head_dim = lhd; L.n_kv = lnkv; L.k_eq_v = false;
            L.wq = alloc_gpu(lqout, H);
            L.wk = alloc_gpu(lkvdim, H);
            L.wv = alloc_gpu(lkvdim, H); mat_targets[bp + "attn_v.weight"]      = &L.wv;
            L.wo = alloc_gpu(H, lqdim);  mat_targets[bp + "attn_output.weight"] = &L.wo;
            if (split_q_gate) {
                remap_targets[bp + "attn_q.weight"]    = RemapTarget{&L.wq, C.num_attention_heads, lhd, lhd * 2, 0,   lrd};
                remap_targets[bp + "attn_gate.weight"] = RemapTarget{&L.wq, C.num_attention_heads, lhd, lhd * 2, lhd, 0};
            } else if (lrd > 0) {
                remap_targets[bp + "attn_q.weight"]    = RemapTarget{&L.wq, C.num_attention_heads, lhd, lhd, 0, lrd};
            } else {
                mat_targets[bp + "attn_q.weight"]      = &L.wq;
            }
            if (lrd > 0) {
                remap_targets[bp + "attn_k.weight"]    = RemapTarget{&L.wk, lnkv, lhd, lhd, 0, lrd};
            } else {
                mat_targets[bp + "attn_k.weight"]      = &L.wk;
            }
            if (C.has_qk_norm) {
                L.has_qk_norm = true;
                L.q_norm_off = alloc_misc(lhd); misc_targets[bp + "attn_q_norm.weight"] = L.q_norm_off;
                L.k_norm_off = alloc_misc(lhd); misc_targets[bp + "attn_k_norm.weight"] = L.k_norm_off;
                if (lrd > 0) {
                    misc_rope_unperm[bp + "attn_q_norm.weight"] = lrd;
                    misc_rope_unperm[bp + "attn_k_norm.weight"] = lrd;
                }
            }
            if (C.has_qkv_bias) {
                L.has_qkv_bias = true;
                L.q_bias_off = alloc_misc(lqdim);  misc_targets[bp + "attn_q.bias"] = L.q_bias_off;
                L.k_bias_off = alloc_misc(lkvdim); misc_targets[bp + "attn_k.bias"] = L.k_bias_off;
                L.v_bias_off = alloc_misc(lkvdim); misc_targets[bp + "attn_v.bias"] = L.v_bias_off;
            }
        }

        if (C.is_moe && !C.is_moe_layer(li)) {
            L.is_dense_layer = true;
            L.mlp_on_gpu = true;
            L.gpu_hot_experts = I;
            L.gpu_exp_slab = 0;
            L.wgate = alloc_gpu(I, H); mat_targets[bp + "ffn_gate.weight"] = &L.wgate;
            L.wup   = alloc_gpu(I, H); mat_targets[bp + "ffn_up.weight"]   = &L.wup;
            L.wdown = alloc_gpu(H, I); mat_targets[bp + "ffn_down.weight"] = &L.wdown;
        } else if (C.is_moe) {
            L.router_off = alloc_misc(C.num_experts * H);
            misc_targets[bp + "ffn_gate_inp.weight"] = L.router_off;
            if (moe_has_rbias) {
                L.has_router_bias = true;
                L.router_bias_off = alloc_misc(C.num_experts);
                misc_targets[bp + "exp_probs_b.bias"] = L.router_bias_off;
            }
            if (moe_has_shared) {
                L.has_shared_expert = true;
                L.wgate = alloc_gpu(SI, H); mat_targets[bp + "ffn_gate_shexp.weight"] = &L.wgate;
                L.wup   = alloc_gpu(SI, H); mat_targets[bp + "ffn_up_shexp.weight"]   = &L.wup;
                L.wdown = alloc_gpu(H, SI); mat_targets[bp + "ffn_down_shexp.weight"] = &L.wdown;
            }
            if (moe_has_shgate) {
                L.has_shared_gate = true;
                L.sh_gate_off = alloc_misc(H);
                misc_targets[bp + "ffn_gate_inp_shexp.weight"] = L.sh_gate_off;
            }
            exp_gate_l[bp + "ffn_gate_exps.weight"] = li;
            exp_up_l[bp + "ffn_up_exps.weight"]     = li;
            exp_down_l[bp + "ffn_down_exps.weight"] = li;
        } else if (dense_hot_mode) {
            L.mlp_on_gpu = true;
            L.gpu_hot_experts = dense_k_hot;
            L.gpu_exp_slab = 2;
            L.wgate = dense_gate_in_cpu ? alloc_cpu(I, H) : alloc_gpu(I, H);
            L.wup   = dense_gate_in_cpu ? alloc_cpu(dense_k_hot, H) : alloc_gpu(dense_k_hot, H);
            L.wdown = dense_gate_in_cpu ? alloc_cpu(dense_k_hot, H) : alloc_gpu(dense_k_hot, H);
            int k_cold = I - dense_k_hot;
            L.cpu_cold_up    = alloc_cpu(k_cold, H);
            L.cpu_cold_downT = alloc_cpu(k_cold, H);
            dense_hot_gate_l[bp + "ffn_gate.weight"] = li;
            dense_hot_up_l[bp + "ffn_up.weight"]     = li;
            dense_hot_down_l[bp + "ffn_down.weight"] = li;
        } else {
            L.mlp_on_gpu = (li < n_gpu_dense_mlps);
            L.gpu_hot_experts = I;
            L.gpu_exp_slab = 0;
            if (L.mlp_on_gpu) {
                L.wgate = alloc_gpu(I, H); mat_targets[bp + "ffn_gate.weight"] = &L.wgate;
                L.wup   = alloc_gpu(I, H); mat_targets[bp + "ffn_up.weight"]   = &L.wup;
                L.wdown = alloc_gpu(H, I); mat_targets[bp + "ffn_down.weight"] = &L.wdown;
            } else {
                L.wgate = alloc_cpu(I, H); mat_targets[bp + "ffn_gate.weight"] = &L.wgate;
                L.wup   = alloc_cpu(I, H); mat_targets[bp + "ffn_up.weight"]   = &L.wup;
                L.wdown = alloc_cpu(H, I); mat_targets[bp + "ffn_down.weight"] = &L.wdown;
            }
        }
    }

    if (C.is_moe) {
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            auto& L = out.layers[li];
            if (L.is_dense_layer) continue;
            int hot = out.gpu_hot_per_layer;
            uint64_t hot_bytes = (uint64_t)hot * out.exp_one_bytes;
            if (hot > 0) {
                if (cur0 + hot_bytes <= MAX_SLAB)      { L.gpu_exp_slab = 0; L.gpu_exp_off = cur0; cur0 += hot_bytes; }
                else if (cur1 + hot_bytes <= MAX_SLAB) { L.gpu_exp_slab = 1; L.gpu_exp_off = cur1; cur1 += hot_bytes; }
                else if (cur2 + hot_bytes <= MAX_SLAB) { L.gpu_exp_slab = 2; L.gpu_exp_off = cur2; cur2 += hot_bytes; }
                else if (cur3 + hot_bytes <= MAX_SLAB) { L.gpu_exp_slab = 3; L.gpu_exp_off = cur3; cur3 += hot_bytes; }
                else hot = 0;
            }
            L.gpu_hot_experts = hot;
            int cold = C.num_experts - hot;
            L.cpu_exp_off = curc;
            curc += (uint64_t)cold * out.exp_one_bytes;
        }
    }

    out.final_norm_off = alloc_misc(H);
    misc_targets["output_norm.weight"] = out.final_norm_off;

    out.gpu_slab0.assign(std::max<uint64_t>(256, cur0), 0);
    out.gpu_slab1.assign(std::max<uint64_t>(256, cur1), 0);
    out.gpu_slab2.assign(std::max<uint64_t>(256, cur2), 0);
    out.gpu_slab3.assign(std::max<uint64_t>(256, cur3), 0);
    out.cpu_slab.assign(std::max<uint64_t>(256, curc), 0);

    printf("[OROCHI GGUF PLAN] Probed %s (%s) | %.2f GB GGUF | L=%d (%d DeltaNet + %d FullAttn) | H=%d\n",
           idx.get_s("general.name", C.model_type).c_str(), C.model_type.c_str(),
           (double)idx.total_file_bytes / 1e9, C.num_hidden_layers, C.n_lin_layers, C.n_full_layers, H);
    if (C.is_moe) {
        printf("[OROCHI GGUF PLAN] Mode=DUAL-BRAIN FULL 4-BIT S4 MoE (0%% 2-bit!) | GPU VRAM=%.2f GiB (Backbone + %d/%d hot experts/L) | Host RAM=%.2f GiB\n",
               (double)(cur0 + cur1 + cur2 + cur3) / 1073741824.0, out.gpu_hot_per_layer, C.num_experts,
               (double)curc / 1073741824.0);
    } else {
        printf("[OROCHI GGUF PLAN] Mode=%s | GPU VRAM=%.2f GiB | Host RAM=%.2f GiB\n",
               dense_hot_mode ? "SPLIT-NEURON DUAL-BRAIN" : "100% GPU 4-BIT S4",
               (double)(cur0 + cur1 + cur2 + cur3) / 1073741824.0, (double)curc / 1073741824.0);
    }
    fflush(stdout);

    auto expert_base_ptr = [&](int li, int e) -> uint8_t* {
        const auto& L = out.layers[li];
        if (e < L.gpu_hot_experts)
            return out.gpu_slab_ptr(L.gpu_exp_slab) + L.gpu_exp_off + (uint64_t)e * out.exp_one_bytes;
        return out.cpu_slab.data() + L.cpu_exp_off + (uint64_t)(e - L.gpu_hot_experts) * out.exp_one_bytes;
    };

    int nt = std::max(1, n_threads);

    // Helper: dequantize a contiguous range of rows [r0, r1) from file and JIT-pack into OROCHI S4
    auto repack_s4_rows = [&](const GgufTensor& gt, int M, int K, uint8_t* q_dst_b, uint8_t* s_dst_b,
                              int64_t src_row_base, std::vector<float>* sal_out) {
        size_t rb = ggml_row_bytes(gt.type, K);
        size_t s_str = s4_row_s16_stride(K);
        int ng128 = K >> 7;
        uint32_t* q_dst = (uint32_t*)q_dst_b;
        uint16_t* s_dst = (uint16_t*)s_dst_b;
        int workers = (M >= 64) ? nt : 1;
        auto run_chunk = [&](int t) {
            FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
            if (!f) return;
            std::vector<uint8_t> raw_row(rb);
            std::vector<float> row_f(K);
            int r0 = (t * M) / workers, r1 = ((t + 1) * M) / workers;
            fseek64(f, gt.abs_offset + (uint64_t)(src_row_base + r0) * rb);
            for (int r = r0; r < r1; ++r) {
                read_exact(f, raw_row.data(), rb);
                dequant_ggml_row(raw_row.data(), gt.type, K, row_f.data());
                if (sal_out) {
                    double ss = 0.0;
                    for (int c = 0; c < K; ++c) ss += (double)row_f[c] * row_f[c];
                    (*sal_out)[r] = (float)std::sqrt(ss);
                }
                uint32_t* rq = q_dst + (size_t)r * (K / 8);
                uint16_t* rs = s_dst + (size_t)r * s_str;
                for (int g = 0; g < ng128; ++g)
                    quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
            }
            std::fclose(f);
        };
        if (workers == 1) {
            run_chunk(0);
        } else {
            std::vector<std::thread> ths;
            for (int t = 0; t < workers; ++t) ths.emplace_back(run_chunk, t);
            for (auto& th : ths) th.join();
        }
    };

    // Sort tensors by (file_idx, abs_offset) for 100% sequential SSD reads!
    std::vector<const GgufTensor*> ordered;
    ordered.reserve(idx.tensors.size());
    for (const auto& kv : idx.tensors) ordered.push_back(&kv.second);
    std::sort(ordered.begin(), ordered.end(), [](const GgufTensor* a, const GgufTensor* b) {
        if (a->file_idx != b->file_idx) return a->file_idx < b->file_idx;
        return a->abs_offset < b->abs_offset;
    });

    // Fail loudly up front if any required weight tensor uses an unsupported GGML quant type
    for (const GgufTensor* gtp : ordered) {
        if (ggml_type_bytes(gtp->type) == 0 &&
            (mat_targets.count(gtp->name) || remap_targets.count(gtp->name) || misc_targets.count(gtp->name) ||
             dense_hot_gate_l.count(gtp->name) || dense_hot_up_l.count(gtp->name) || dense_hot_down_l.count(gtp->name) ||
             exp_gate_l.count(gtp->name) || exp_up_l.count(gtp->name) || exp_down_l.count(gtp->name) ||
             gtp->name == "token_embd.weight" || gtp->name == "output.weight")) {
            fprintf(stderr, "[OROCHI GGUF ERR] Unsupported GGML quant type %u on tensor '%s'. "
                    "Supported: F32/F16/BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, Q2_K/Q3_K/Q4_K/Q5_K/Q6_K, IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS.\n",
                    gtp->type, gtp->name.c_str());
            fflush(stderr);
            return false;
        }
    }

    size_t done_cnt = 0;
    size_t last_pct = 0;
    for (const GgufTensor* gtp : ordered) {
        const GgufTensor& gt = *gtp;
        const std::string& name = gt.name;

        if (auto it = mat_targets.find(name); it != mat_targets.end()) {
            S4Matrix* m = it->second;
            uint8_t* slab = out.gpu_slab_ptr(m->slab_id);
            repack_s4_rows(gt, m->M, m->K, slab + m->off_q, slab + m->off_s, 0, nullptr);
        } else if (auto itr = remap_targets.find(name); itr != remap_targets.end()) {
            const RemapTarget& rt = itr->second;
            S4Matrix* m = rt.m;
            uint8_t* slab = out.gpu_slab_ptr(m->slab_id);
            uint32_t* q_dst = (uint32_t*)(slab + m->off_q);
            uint16_t* s_dst = (uint16_t*)(slab + m->off_s);
            int K = m->K;
            int total_src_rows = rt.n_heads * rt.D;
            size_t rb = ggml_row_bytes(gt.type, K);
            size_t s_str = s4_row_s16_stride(K);
            int ng128 = K >> 7;
            int workers = (total_src_rows >= 64) ? nt : 1;
            auto run_remap = [&](int t) {
                FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
                if (!f) return;
                std::vector<uint8_t> raw_row(rb);
                std::vector<float> row_f(K);
                int r0 = (t * total_src_rows) / workers, r1 = ((t + 1) * total_src_rows) / workers;
                fseek64(f, gt.abs_offset + (uint64_t)r0 * rb);
                for (int sr = r0; sr < r1; ++sr) {
                    read_exact(f, raw_row.data(), rb);
                    dequant_ggml_row(raw_row.data(), gt.type, K, row_f.data());
                    int h = sr / rt.D;
                    int d = sr % rt.D;
                    int dd = d;
                    if (rt.rope_unperm_rd > 0 && d < rt.rope_unperm_rd) {
                        int half_r = rt.rope_unperm_rd >> 1;
                        dd = (d & 1) ? (half_r + (d >> 1)) : (d >> 1);
                    }
                    int dr = h * rt.dst_head_stride + rt.dst_head_off + dd;
                    uint32_t* rq = q_dst + (size_t)dr * (K / 8);
                    uint16_t* rs = s_dst + (size_t)dr * s_str;
                    for (int g = 0; g < ng128; ++g)
                        quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                }
                std::fclose(f);
            };
            if (workers == 1) run_remap(0);
            else {
                std::vector<std::thread> ths;
                for (int t = 0; t < workers; ++t) ths.emplace_back(run_remap, t);
                for (auto& th : ths) th.join();
            }
        } else if (auto itg = exp_gate_l.find(name); itg != exp_gate_l.end()) {
            int li = itg->second;
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) {
                ths.emplace_back([&, t, li]() {
                    FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
                    if (!f) return;
                    size_t rb = ggml_row_bytes(gt.type, H);
                    size_t s_str = s4_row_s16_stride(H);
                    int ng128 = H >> 7;
                    std::vector<uint8_t> raw_row(rb);
                    std::vector<float> row_f(H);
                    int e0 = (t * C.num_experts) / nt, e1 = ((t + 1) * C.num_experts) / nt;
                    fseek64(f, gt.abs_offset + (uint64_t)e0 * (uint64_t)MI * rb);
                    for (int e = e0; e < e1; ++e) {
                        uint8_t* bp = expert_base_ptr(li, e);
                        uint32_t* qd = (uint32_t*)(bp + out.exp_off_gq);
                        uint16_t* sd = (uint16_t*)(bp + out.exp_off_gs);
                        for (int r = 0; r < MI; ++r) {
                            read_exact(f, raw_row.data(), rb);
                            dequant_ggml_row(raw_row.data(), gt.type, H, row_f.data());
                            uint32_t* rq = qd + (size_t)r * (H / 8);
                            uint16_t* rs = sd + (size_t)r * s_str;
                            for (int g = 0; g < ng128; ++g)
                                quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                        }
                    }
                    std::fclose(f);
                });
            }
            for (auto& th : ths) th.join();
        } else if (auto itu = exp_up_l.find(name); itu != exp_up_l.end()) {
            int li = itu->second;
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) {
                ths.emplace_back([&, t, li]() {
                    FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
                    if (!f) return;
                    size_t rb = ggml_row_bytes(gt.type, H);
                    size_t s_str = s4_row_s16_stride(H);
                    int ng128 = H >> 7;
                    std::vector<uint8_t> raw_row(rb);
                    std::vector<float> row_f(H);
                    int e0 = (t * C.num_experts) / nt, e1 = ((t + 1) * C.num_experts) / nt;
                    fseek64(f, gt.abs_offset + (uint64_t)e0 * (uint64_t)MI * rb);
                    for (int e = e0; e < e1; ++e) {
                        uint8_t* bp = expert_base_ptr(li, e);
                        uint32_t* qd = (uint32_t*)(bp + out.exp_off_uq);
                        uint16_t* sd = (uint16_t*)(bp + out.exp_off_us);
                        for (int r = 0; r < MI; ++r) {
                            read_exact(f, raw_row.data(), rb);
                            dequant_ggml_row(raw_row.data(), gt.type, H, row_f.data());
                            uint32_t* rq = qd + (size_t)r * (H / 8);
                            uint16_t* rs = sd + (size_t)r * s_str;
                            for (int g = 0; g < ng128; ++g)
                                quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                        }
                    }
                    std::fclose(f);
                });
            }
            for (auto& th : ths) th.join();
        } else if (auto itd = exp_down_l.find(name); itd != exp_down_l.end()) {
            int li = itd->second;
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) {
                ths.emplace_back([&, t, li]() {
                    FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
                    if (!f) return;
                    size_t rb = ggml_row_bytes(gt.type, MI);
                    size_t s_str = s4_row_s16_stride(MI);
                    int ng128 = MI >> 7;
                    std::vector<uint8_t> raw_row(rb);
                    std::vector<float> row_f(MI);
                    int e0 = (t * C.num_experts) / nt, e1 = ((t + 1) * C.num_experts) / nt;
                    fseek64(f, gt.abs_offset + (uint64_t)e0 * (uint64_t)H * rb);
                    for (int e = e0; e < e1; ++e) {
                        uint8_t* bp = expert_base_ptr(li, e);
                        uint32_t* qd = (uint32_t*)(bp + out.exp_off_dq);
                        uint16_t* sd = (uint16_t*)(bp + out.exp_off_ds);
                        for (int r = 0; r < H; ++r) {
                            read_exact(f, raw_row.data(), rb);
                            dequant_ggml_row(raw_row.data(), gt.type, MI, row_f.data());
                            uint32_t* rq = qd + (size_t)r * (MI / 8);
                            uint16_t* rs = sd + (size_t)r * s_str;
                            for (int g = 0; g < ng128; ++g)
                                quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                        }
                    }
                    std::fclose(f);
                });
            }
            for (auto& th : ths) th.join();
        } else if (auto itdg = dense_hot_gate_l.find(name); itdg != dense_hot_gate_l.end()) {
            int li = itdg->second;
            tmp_g_buf[li].assign(dense_mat_tot, 0);
            repack_s4_rows(gt, I, H, tmp_g_buf[li].data(), tmp_g_buf[li].data() + dense_mat_qb, 0, &gn_sal[li]);
            tmp_l_mask[li] |= 1;
            flush_dense_layer(li);
        } else if (auto itdu = dense_hot_up_l.find(name); itdu != dense_hot_up_l.end()) {
            int li = itdu->second;
            tmp_u_buf[li].assign(dense_mat_tot, 0);
            repack_s4_rows(gt, I, H, tmp_u_buf[li].data(), tmp_u_buf[li].data() + dense_mat_qb, 0, &un_sal[li]);
            tmp_l_mask[li] |= 2;
            flush_dense_layer(li);
        } else if (auto itdd = dense_hot_down_l.find(name); itdd != dense_hot_down_l.end()) {
            // Dequantize [H, I] rows into float buffer and transpose -> neuron-major [I, H] S4!
            int li = itdd->second;
            tmp_d_buf[li].assign(dense_mat_tot, 0);
            std::vector<float> mat_f((size_t)H * I);
            size_t rb = ggml_row_bytes(gt.type, I);
            {
                std::vector<std::thread> ths;
                for (int t = 0; t < nt; ++t) {
                    ths.emplace_back([&, t]() {
                        FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
                        if (!f) return;
                        std::vector<uint8_t> raw_row(rb);
                        int r0 = (t * H) / nt, r1 = ((t + 1) * H) / nt;
                        fseek64(f, gt.abs_offset + (uint64_t)r0 * rb);
                        for (int r = r0; r < r1; ++r) {
                            read_exact(f, raw_row.data(), rb);
                            dequant_ggml_row(raw_row.data(), gt.type, I, mat_f.data() + (size_t)r * I);
                        }
                        std::fclose(f);
                    });
                }
                for (auto& th : ths) th.join();
            }
            uint32_t* q_dst = (uint32_t*)(tmp_d_buf[li].data());
            uint16_t* s_dst = (uint16_t*)(tmp_d_buf[li].data() + dense_mat_qb);
            size_t s_str = s4_row_s16_stride(H);
            int ng128 = H >> 7;
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) {
                ths.emplace_back([&, t, li]() {
                    std::vector<float> col(H);
                    int j0 = (t * I) / nt, j1 = ((t + 1) * I) / nt;
                    for (int j = j0; j < j1; ++j) {
                        double ss = 0.0;
                        for (int r = 0; r < H; ++r) {
                            float v = mat_f[(size_t)r * I + j];
                            col[r] = v; ss += (double)v * v;
                        }
                        dn_sal[li][j] = (float)std::sqrt(ss);
                        uint32_t* rq = q_dst + (size_t)j * (H / 8);
                        uint16_t* rs = s_dst + (size_t)j * s_str;
                        for (int g = 0; g < ng128; ++g)
                            quant128_s4_magic(col.data() + (g << 7), rq + (g << 4), rs + g);
                    }
                });
            }
            for (auto& th : ths) th.join();
            tmp_l_mask[li] |= 4;
            flush_dense_layer(li);
        } else if (auto itm = misc_targets.find(name); itm != misc_targets.end()) {
            int64_t K = (int64_t)gt.dims[0];
            int64_t rows = 1;
            for (int d = 1; d < gt.ndims; ++d) rows *= (int64_t)gt.dims[d];
            size_t rb = ggml_row_bytes(gt.type, K);
            FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
            if (f) {
                fseek64(f, gt.abs_offset);
                std::vector<uint8_t> raw_row(rb);
                float* dst = out.misc_f32.data() + itm->second;
                for (int64_t r = 0; r < rows; ++r) {
                    read_exact(f, raw_row.data(), rb);
                    dequant_ggml_row(raw_row.data(), gt.type, (int)K, dst + r * K);
                }
                std::fclose(f);
                // GGUF stores DeltaNet ssm_a = -exp(A_log); convert back to A_log for OROCHI kernel!
                if (ssm_a_names.count(name)) {
                    for (int64_t i = 0; i < rows * K; ++i) {
                        if (dst[i] < 0.0f) dst[i] = std::log(std::max(1e-20f, -dst[i]));
                    }
                }
                // Match LLAMA_ROPE_TYPE_NORM [2i,2i+1] -> [i, i+rd/2] un-permutation on attn_q_norm / attn_k_norm!
                if (auto itp = misc_rope_unperm.find(name); itp != misc_rope_unperm.end()) {
                    int rd = itp->second;
                    if (rd > 0 && rd <= (int)K) {
                        int half_r = rd >> 1;
                        std::vector<float> tmp((size_t)K);
                        for (int64_t r = 0; r < rows; ++r) {
                            float* rowp = dst + r * K;
                            std::memcpy(tmp.data(), rowp, (size_t)K * sizeof(float));
                            for (int d = 0; d < rd; ++d) {
                                int dd = (d & 1) ? (half_r + (d >> 1)) : (d >> 1);
                                rowp[dd] = tmp[d];
                            }
                        }
                    }
                }
            }
        } else if (name == "token_embd.weight" || name == "output.weight") {
            auto& dst_bf16 = (name == "token_embd.weight") ? out.embed_bf16 : out.lm_bf16;
            int V = C.vocab_size;
            dst_bf16.resize((size_t)V * H);
            size_t rb = ggml_row_bytes(gt.type, H);
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) {
                ths.emplace_back([&, t]() {
                    FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
                    if (!f) return;
                    std::vector<uint8_t> raw_row(rb);
                    std::vector<float> row_f(H);
                    int v0 = (t * V) / nt, v1 = ((t + 1) * V) / nt;
                    fseek64(f, gt.abs_offset + (uint64_t)v0 * rb);
                    for (int v = v0; v < v1; ++v) {
                        read_exact(f, raw_row.data(), rb);
                        dequant_ggml_row(raw_row.data(), gt.type, H, row_f.data());
                        uint16_t* dp = dst_bf16.data() + (size_t)v * H;
                        for (int c = 0; c < H; ++c) dp[c] = f32_to_bf16(row_f[c]);
                    }
                    std::fclose(f);
                });
            }
            for (auto& th : ths) th.join();
        }

        done_cnt++;
        size_t pct = (done_cnt * 100) / std::max<size_t>(1, ordered.size());
        if (pct >= last_pct + 20) {
            last_pct = pct;
            printf("[OROCHI GGUF JIT] Repacked %zu%% (%zu/%zu tensors)...\n", pct, done_cnt, ordered.size());
            fflush(stdout);
        }
    }

    if (dense_hot_mode) {
        for (int li = 0; li < C.num_hidden_layers; ++li) flush_dense_layer(li);
    }

    // Build fast Column-Major INT8 lm_head [H, V] in RAM (skip >1 GiB table on 70B+ where GPU LM Head is always used!)
    if ((uint64_t)H * (uint64_t)C.vocab_size < 1000000000ULL) {
        const uint16_t* lmp = out.lm_bf16_ptr();
        int V = C.vocab_size;
        out.lm_col_i8.resize((size_t)H * V);
        out.lm_col_sc.resize(H);
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) {
            ths.emplace_back([&, t]() {
                int c0 = (t * H) / nt, c1 = ((t + 1) * H) / nt;
                for (int c = c0; c < c1; ++c) {
                    float amax = 0.0f;
                    for (int v = 0; v < V; ++v) {
                        float a = std::fabs(bf16_to_f32(lmp[(size_t)v * H + c]));
                        if (a > amax) amax = a;
                    }
                    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    out.lm_col_sc[c] = sc;
                    int8_t* col = out.lm_col_i8.data() + (size_t)c * V;
                    for (int v = 0; v < V; ++v) {
                        int q = (int)std::lrintf(bf16_to_f32(lmp[(size_t)v * H + c]) * inv);
                        col[v] = (int8_t)std::max(-127, std::min(127, q));
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    out.jit_compress_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[OROCHI GGUF JIT DONE] %.2f GB GGUF -> %.2f GiB GPU + %.2f GiB RAM in %.1fs (0%% Python, 0%% CUDA!)\n",
           (double)idx.total_file_bytes / 1e9, (double)(cur0 + cur1 + cur2 + cur3) / 1073741824.0,
           (double)curc / 1073741824.0, out.jit_compress_sec);
    fflush(stdout);

    if (use_cache) try_save_oro_cache(cache_path, vram_budget_bytes, out);
    return true;
}

} // namespace gguf
} // namespace orochi
