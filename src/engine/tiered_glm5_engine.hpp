#pragma once
// tiered_glm5_engine.hpp — Native OROCHI Pure Vulkan 1.2 + AVX-512 4-Tier Engine for GLM-5 (744B, glm-dsa)
// Zero CUDA · Zero Python · Exact 78-Layer MLA + DSA Lightning Indexer (top_k=2048) + 3 Dense + 75 MoE (256E top-8 noaux_tc)
// Native Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / Q8_0 / IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / Q1_0 / MXFP4 / IQ4_NL
// Strict 4-Tier Memory Hierarchy:
//   - Tier-0  (Device-Local VRAM):  Dense MLA + Indexer + Shared Experts + Routers + LM Head + Hot Routed Experts
//   - Tier-1A (Pinned HostGPU RAM): Zero-Copy PCIe-readable Warm Routed Experts (+ graceful dense spill on 16 GB GPUs)
//   - Tier-1B (CPU RAM LRU):        Strict bounded raw expert cache (honors OROCHI_RAM_CAP_MB)
//   - Tier-2  (NVMe O_DIRECT):      Cold routed experts streamed via persistent DirectIoPool (0 page-cache bloat)

#include "cpu_pool.hpp"
#include "gguf_shards.hpp"
#include "glm5_config_and_math.hpp"
#include "iq_quant.hpp"
#include "tiered_common.hpp"
#include "vk_iq_backend.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <malloc.h>
#endif

namespace orochi::glm5 {

using namespace orochi::dsv41;
using orochi::tiered::ExpertKey;
using orochi::tiered::ExpertKeyHash;

namespace detail {

static inline bool is_native_gpu_quant(uint32_t t) {
    switch (t) {
        case GGML_F32:
        case GGML_BF16:
        case GGML_Q4_0_GPU:
        case GGML_Q8_0:
        case GGML_Q2_K:
        case GGML_Q3_K:
        case GGML_Q4_K:
        case GGML_Q5_K:
        case GGML_Q6_K:
        case GGML_Q1_0:
        case GGML_IQ1_S:
        case GGML_IQ1_M:
        case GGML_IQ2_XXS:
        case GGML_IQ2_XS:
        case GGML_IQ2_S:
            return true;
        default:
            return false;
    }
}

static inline uint32_t effective_gpu_quant(uint32_t t) {
    if (is_native_gpu_quant(t)) return t;
    if (t == GGML_IQ4_NL || t == GGML_MXFP4) return GGML_Q4_0_GPU;
    return GGML_BF16; // F16, Q5_0, etc.
}

static inline size_t gpu_bytes_effective(uint32_t raw_type, uint32_t N, uint32_t K) {
    return VkDsv41Backend::gpu_bytes_for(effective_gpu_quant(raw_type), N, K);
}

static inline void repack_effective_for_gpu_into(const uint8_t* raw_src, uint32_t raw_type,
                                                 uint32_t N, uint32_t K, uint8_t* dst) {
    if (is_native_gpu_quant(raw_type)) {
        VkDsv41Backend::repack_for_gpu_into(raw_src, raw_type, N, K, dst);
        return;
    }
    const uint32_t gt = effective_gpu_quant(raw_type);
    if (gt == GGML_Q4_0_GPU) {
        std::vector<uint8_t> tmp;
        VkDsv41Backend::repack_to_q4_gpu(raw_src, raw_type, N, K, tmp);
        std::memcpy(dst, tmp.data(), tmp.size());
        return;
    }
    // Generic fallback -> BF16
    const size_t rb = row_bytes(raw_type, K);
    std::vector<float> row(K);
    uint16_t* out_bf = (uint16_t*)dst;
    for (uint32_t r = 0; r < N; ++r) {
        dequant_row(raw_src + (size_t)r * rb, raw_type, (int)K, row.data());
        const uint32_t* fp = (const uint32_t*)row.data();
        uint16_t* dp = out_bf + (size_t)r * K;
        for (uint32_t c = 0; c < K; ++c) {
            dp[c] = (uint16_t)((fp[c] + 0x7FFFu + ((fp[c] >> 16) & 1u)) >> 16);
        }
    }
}

// Fast zero-malloc Q4_K row dot product (identical layout in raw GGUF & GPU-packed slabs)
static inline float dot_q4_k_fast(const uint8_t* src, const float* x, int K) {
    const int nb = K >> 8;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 144;
        const float d    = fp16_to_f32_fast(rd_u16(bp));
        const float dmin = fp16_to_f32_fast(rd_u16(bp + 2));
        const uint8_t* scales = bp + 4;
        const uint8_t* q      = bp + 16;
        const float* xb = x + (b << 8);
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, scales, &sc0, &m0);
            get_scale_min_k4(is + 1, scales, &sc1, &m1);
            const float d1 = d * (float)sc0, mm1 = dmin * (float)m0;
            const float d2 = d * (float)sc1, mm2 = dmin * (float)m1;
            const float* x1 = xb + j;
            const float* x2 = xb + j + 32;
            float s1 = 0.0f, sx1 = 0.0f, s2 = 0.0f, sx2 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const uint8_t ql = q[l];
                s1  += (float)(ql & 0x0Fu) * x1[l];
                sx1 += x1[l];
                s2  += (float)(ql >> 4) * x2[l];
                sx2 += x2[l];
            }
            total += (d1 * s1 - mm1 * sx1) + (d2 * s2 - mm2 * sx2);
            q += 32;
            is += 2;
        }
    }
    return total;
}

static inline float dot_q6_k_fast(const uint8_t* src, const float* x, int K, bool gpu_packed) {
    const int nb = K >> 8;
    const size_t blk_sz = gpu_packed ? 212u : 210u;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * blk_sz;
        float d;
        const uint8_t* ql;
        const uint8_t* qh;
        const int8_t*  sc;
        if (gpu_packed) {
            d  = rd_f32(bp);
            ql = bp + 4;
            qh = bp + 132;
            sc = (const int8_t*)(bp + 196);
        } else {
            ql = bp;
            qh = bp + 128;
            sc = (const int8_t*)(bp + 192);
            d  = fp16_to_f32_fast(rd_u16(bp + 208));
        }
        const float* xb = x + (b << 8);
        float blk_sum = 0.0f;
        for (int n = 0; n < 256; n += 128) {
            const float* xn = xb + n;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int l = 0; l < 16; ++l) {
                const int q1 = (int)((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = (int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = (int)((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32;
                s0 += (float)q1 * xn[l +  0];
                s2 += (float)q2 * xn[l + 32];
                s4 += (float)q3 * xn[l + 64];
                s6 += (float)q4 * xn[l + 96];
            }
            for (int l = 16; l < 32; ++l) {
                const int q1 = (int)((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = (int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = (int)((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32;
                s1 += (float)q1 * xn[l +  0];
                s3 += (float)q2 * xn[l + 32];
                s5 += (float)q3 * xn[l + 64];
                s7 += (float)q4 * xn[l + 96];
            }
            blk_sum += (float)sc[0] * s0 + (float)sc[1] * s1
                     + (float)sc[2] * s2 + (float)sc[3] * s3
                     + (float)sc[4] * s4 + (float)sc[5] * s5
                     + (float)sc[6] * s6 + (float)sc[7] * s7;
            ql += 64; qh += 32; sc += 8;
        }
        total += d * blk_sum;
    }
    return total;
}

static inline float dot_glm5_row(const uint8_t* src, uint32_t t, const VecPrep& vp, bool gpu_packed) {
    if (t == GGML_Q4_K) return dot_q4_k_fast(src, vp.x, vp.K);
    if (t == GGML_Q6_K) return dot_q6_k_fast(src, vp.x, vp.K, gpu_packed);
    return gpu_packed ? dot_gpu_packed_row(src, t, vp) : dot_row_quant(src, t, vp);
}

static inline void dot2_glm5_row(const uint8_t* s0, uint32_t t0, const uint8_t* s1, uint32_t t1,
                                 const VecPrep& vp, bool gpu_packed, float& out0, float& out1) {
    if (t0 == GGML_Q4_K || t0 == GGML_Q6_K || t1 == GGML_Q4_K || t1 == GGML_Q6_K) {
        out0 = dot_glm5_row(s0, t0, vp, gpu_packed);
        out1 = dot_glm5_row(s1, t1, vp, gpu_packed);
        return;
    }
    if (gpu_packed) dot2_gpu_packed_row(s0, t0, s1, t1, vp, out0, out1);
    else            dot2_row_quant(s0, t0, s1, t1, vp, out0, out1);
}

static inline void dotM_q4_k_fast(const uint8_t* src, const float* const* xs, int M, int K, float* outs) {
    for (int m = 0; m < M; ++m) outs[m] = 0.0f;
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 144;
        const float d    = fp16_to_f32_fast(rd_u16(bp));
        const float dmin = fp16_to_f32_fast(rd_u16(bp + 2));
        const uint8_t* scales = bp + 4;
        const uint8_t* q      = bp + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, scales, &sc0, &m0);
            get_scale_min_k4(is + 1, scales, &sc1, &m1);
            const float d1 = d * (float)sc0, mm1 = dmin * (float)m0;
            const float d2 = d * (float)sc1, mm2 = dmin * (float)m1;
            float w1[32], w2[32];
            for (int l = 0; l < 32; ++l) {
                w1[l] = d1 * (float)(q[l] & 0x0Fu) - mm1;
                w2[l] = d2 * (float)(q[l] >> 4)    - mm2;
            }
            const int xoff1 = (b << 8) + j;
            const int xoff2 = xoff1 + 32;
            for (int m = 0; m < M; ++m) {
                const float* x1 = xs[m] + xoff1;
                const float* x2 = xs[m] + xoff2;
                float acc = 0.0f;
                for (int l = 0; l < 32; ++l) acc += w1[l] * x1[l] + w2[l] * x2[l];
                outs[m] += acc;
            }
            q += 32;
            is += 2;
        }
    }
}

static inline void dotM_q6_k_fast(const uint8_t* src, const float* const* xs, int M, int K, bool gpu_packed, float* outs) {
    for (int m = 0; m < M; ++m) outs[m] = 0.0f;
    const int nb = K >> 8;
    const size_t blk_sz = gpu_packed ? 212u : 210u;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * blk_sz;
        float d;
        const uint8_t* ql;
        const uint8_t* qh;
        const int8_t*  sc;
        if (gpu_packed) {
            d = rd_f32(bp); ql = bp + 4; qh = bp + 132; sc = (const int8_t*)(bp + 196);
        } else {
            ql = bp; qh = bp + 128; sc = (const int8_t*)(bp + 192); d = fp16_to_f32_fast(rd_u16(bp + 208));
        }
        float w[256];
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l >> 4;
                const int q1 = (int)((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = (int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = (int)((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32;
                w[n + l +  0] = d * (float)sc[is + 0] * (float)q1;
                w[n + l + 32] = d * (float)sc[is + 2] * (float)q2;
                w[n + l + 64] = d * (float)sc[is + 4] * (float)q3;
                w[n + l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            ql += 64; qh += 32; sc += 8;
        }
        const int xoff = b << 8;
        for (int m = 0; m < M; ++m) {
            const float* xm = xs[m] + xoff;
            float acc = 0.0f;
            for (int i = 0; i < 256; ++i) acc += w[i] * xm[i];
            outs[m] += acc;
        }
    }
}

static inline void dot2M_glm5_row(const uint8_t* s0, uint32_t t0, const uint8_t* s1, uint32_t t1,
                                  const VecPrep* const* vps, int M, float* out0, float* out1) {
    if (M <= 0) return;
    if (M == 1) { dot2_glm5_row(s0, t0, s1, t1, *vps[0], false, out0[0], out1[0]); return; }
    if (t0 == t1 && (t0 == GGML_Q1_0 || t0 == GGML_IQ1_S || t0 == GGML_IQ1_M ||
                     t0 == GGML_IQ2_XXS || t0 == GGML_IQ2_XS || t0 == GGML_IQ2_S)) {
        dot2M_row_quant(s0, t0, s1, t1, vps, M, out0, out1);
        return;
    }
    const float* xs[8];
    for (int m = 0; m < M; ++m) xs[m] = vps[m]->x;
    const int K = vps[0]->K;
    if (t0 == GGML_Q4_K)      dotM_q4_k_fast(s0, xs, M, K, out0);
    else if (t0 == GGML_Q6_K) dotM_q6_k_fast(s0, xs, M, K, false, out0);
    else for (int m = 0; m < M; ++m) out0[m] = dot_row_quant(s0, t0, *vps[m]);

    if (t1 == GGML_Q4_K)      dotM_q4_k_fast(s1, xs, M, K, out1);
    else if (t1 == GGML_Q6_K) dotM_q6_k_fast(s1, xs, M, K, false, out1);
    else for (int m = 0; m < M; ++m) out1[m] = dot_row_quant(s1, t1, *vps[m]);
}

static inline float glm5_swiglu(float g, float u) {
    return (g / (1.0f + std::exp(-g))) * u;
}

static inline uint64_t host_total_ram_bytes() {
#if defined(__linux__)
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::sscanf(line, "MemTotal: %llu kB", (unsigned long long*)&kb) == 1) break;
    }
    std::fclose(f);
    return kb * 1024ULL;
#else
    return 0;
#endif
}

} // namespace detail

struct Glm5Layer {
    bool is_dense_ffn = false;
    bool has_indexer  = false;

    // Aux float offsets inside b_aux
    uint32_t aux_attn_norm   = 0; // [6144]
    uint32_t aux_ffn_norm    = 0; // [6144]
    uint32_t aux_q_a_norm    = 0; // [2048]
    uint32_t aux_kv_pack     = 0; // [kv_a_norm(512) | rope_theta(1)]
    uint32_t aux_idx_k_pack  = 0; // [k_norm.weight(128) | k_norm.bias(128) | rope_theta(1)]

    // MLA FP16 KV offset inside b_kv (u32 index): [max_ctx * 288] (512 c_kv + 64 k_pe = 576 fp16 = 288 u32)
    uint32_t kv_mla_base = 0;

    // MLA dense matrices on GPU (or HostGPU spill on tight VRAM)
    VkMat w_q_a;         // [2048, 6144]
    VkMat w_q_b;         // [16384, 2048]
    VkMat w_kv_a_mqa;    // [576, 6144]
    VkMat w_k_b;         // [64 * 512, 192]
    VkMat w_v_b;         // [64 * 256, 512]
    VkMat w_o;           // [6144, 16384]
    uint32_t kb_head_u32 = 0;
    uint32_t vb_head_u32 = 0;

    // DSA Lightning Indexer dense matrices
    VkMat w_idx_qb;      // [4096, 2048]
    VkMat w_idx_k;       // [128, 6144]
    VkMat w_idx_proj;    // [32, 6144]

    // Dense FFN (layers 0..2)
    VkMat w_dense_gate, w_dense_up, w_dense_down;

    // MoE layers (layers 3..77)
    VkMat w_router;                 // [256, 6144] F32 (bit-exact routing!)
    std::vector<float> exp_probs_b; // [256] F32 on CPU
    VkMat w_sh_gate, w_sh_up, w_sh_down;

    // Routed MoE tensor locations on NVMe (per-layer exact byte geometry -> mixed-quant UD/K-quant safe!)
    TensorLoc gate_exps, up_exps, down_exps;
    uint32_t gate_gpu_type = 0, up_gpu_type = 0, down_gpu_type = 0;
    size_t gate_raw_b = 0, up_raw_b = 0, down_raw_b = 0, raw_b = 0;
    size_t gate_gpu_b = 0, up_gpu_b = 0, down_gpu_b = 0, gpu_b = 0;
    uint32_t up_u32 = 0, dn_u32 = 0;
};

struct Glm5RamExpert {
    std::vector<uint8_t> raw; // contiguous [gate_raw | up_raw | down_raw]
};

struct Glm5Slot {
    int slab_id = -1;
    uint32_t off_u32 = 0;
    uint64_t off_bytes = 0;
    int owner_layer = -1;
    int owner_eid = -1;
};

class TieredGlm5Engine {
public:
    static constexpr int MAX_BATCH           = 32;
    static constexpr int PREFILL_SUPER_CHUNK = 1024;
    static constexpr int PREFILL_BLK_EXPS    = 32;
    static constexpr int MAX_MOE_WAVE_TOKS   = 256;

    // Proven non-overlapping b_x / b_y layouts (each buffer = 4,194,304 floats = 16 MiB)
    static constexpr uint32_t X_H     = 0u;        // [32, 6144]      =   196,608
    static constexpr uint32_t X_XN    = 262144u;   // [32, 6144]      =   196,608
    static constexpr uint32_t X_QR    = 524288u;   // [32, 2048]      =    65,536
    static constexpr uint32_t X_QNOPE = 655360u;   // [64, 32, 192]   =   393,216
    static constexpr uint32_t X_OLAT  = 1048576u;  // [64, 32, 512]   = 1,048,576
    static constexpr uint32_t X_AOUT  = 2097152u;  // [32, 16384]     =   524,288
    static constexpr uint32_t X_SWI   = 2621440u;  // Dense [32,12288]=   393,216 | MoE decode [9,2048]=18,432

    static constexpr uint32_t Y_QALL  = 0u;        // MLA q_b [32,16384]=524,288 | Dense gate [32,12288] | Decode MoE gate
    static constexpr uint32_t Y_QABS  = 524288u;   // MLA q_abs [64,32,512]=1,048,576 | Dense up [32,12288] | Decode MoE up
    static constexpr uint32_t Y_KVA   = 1572864u;  // MLA kv_a [32,576]=18,432 | q_a [32,2048]=65,536
    static constexpr uint32_t Y_QPE   = 1638400u;  // MLA q_pe [64,32,64]=131,072
    static constexpr uint32_t Y_OV    = 1835008u;  // MLA o_v [64,32,256]=524,288
    static constexpr uint32_t Y_IDX_Q = 2359296u;  // DSA iq [32,32,128]=131,072
    static constexpr uint32_t Y_IDX_K = 2490368u;  // DSA ik [32,128]=4,096
    static constexpr uint32_t Y_IDX_W = 2494464u;  // DSA iw [32,32]=1,024
    static constexpr uint32_t Y_ROUT  = 2621440u;  // Router [32,256]=8,192
    static constexpr uint32_t Y_SUB   = 2883584u;  // Sublayer out [32,6144]=196,608 | Decode [9,6144]=55,296

    // Dedicated b_x / b_y layout for batched MoE prefill waves (up to 256 token-slots/submit)
    static constexpr uint32_t X_MOE_IN  = 0u;        // [256, 6144] = 1,572,864
    static constexpr uint32_t X_MOE_SWI = 2097152u;  // [256, 2048] =   524,288
    static constexpr uint32_t Y_MOE_G   = 0u;        // [256, 2048] =   524,288
    static constexpr uint32_t Y_MOE_U   = 524288u;   // [256, 2048] =   524,288
    static constexpr uint32_t Y_MOE_OUT = 1048576u;  // [256, 6144] = 1,572,864

    // Dynamic DSA top-K index table inside top 1 MiB of 16 MiB b_aux (float offset 3,932,160..4,194,303)
    static constexpr uint32_t AUX_TOPK_BASE = 3932160u; // 262,144 u32 slots (>= 32 * 2048 = 65,536)

    GgufShardSet shards;
    Glm5Config gcfg;
    VkDsv41Backend vk;
    CpuPool pool;

    std::vector<Glm5Layer> layers;
    TensorLoc tok_embd_loc;
    VkMat lm_head;
    uint32_t aux_out_norm = 0;
    int max_ctx_limit = 16384;
    bool in_boot_probe = false;

    // Dense slab tracking (supports 2 GiB VRAM slabs + graceful HostGPU spill on tight-VRAM GPUs)
    std::vector<int> dense_slab_ids;
    uint64_t dense_vram_ceil = 0;
    size_t dense_host_spill_bytes = 0;

    // CPU FP16 DSA Indexer Key Cache: [n_layer][pos * 128] (256 B/tok/layer -> 312 MiB @ 16K)
    std::vector<std::vector<uint16_t>> idx_k_cache;
    std::vector<int> idx_k_len;
    std::vector<uint32_t> scr_topk_u32;

    // Max expert byte geometry across MoE layers
    size_t exp_raw_bytes = 0;
    size_t exp_gpu_bytes = 0;
    size_t max_gate_raw_b = 0, max_up_raw_b = 0, max_down_raw_b = 0;

    // Reusable decode scratch
    std::vector<float> eval_mids;
    std::vector<VecPrep> eval_vms;
    std::vector<std::vector<uint8_t>> cold_scratch;

    // Tier-0 VRAM + Tier-1A Zero-Copy HostGPU expert slots
    std::vector<Glm5Slot> vram_slots;
    std::vector<Glm5Slot> host_slots;
    std::vector<int> scratch_slots;
    int vram_protected_cnt = 0;
    int vram_clock_hand = 0;
    int host_clock_hand = 0;
    std::vector<std::vector<int>> exp_vram_slot;
    std::vector<std::vector<int>> exp_host_slot;
    std::vector<std::vector<uint32_t>> exp_hits;

    // Tier-1B CPU Raw RAM LRU Cache (strictly bounded, zero duplication with VRAM/HostGPU)
    size_t ram_cap_bytes = (size_t)96ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t ram_used_bytes = 0;
    size_t ram_evict_cnt = 0;
    std::list<ExpertKey> ram_lru;
    struct RamEntry { Glm5RamExpert data; std::list<ExpertKey>::iterator it; };
    std::unordered_map<ExpertKey, RamEntry, ExpertKeyHash> ram_cache;

    // Clean sampler defaults (zero repeat-penalty distortion)
    float samp_temp  = 0.2f;
    float samp_top_p = 0.95f;
    int   samp_top_k = 40;

    // Runtime stats
    uint64_t stat_vram_hits = 0, stat_host_hits = 0, stat_ram_hits = 0, stat_nvme_reads = 0;

    double vram_gib() const {
        return (double)vk.allocated_vram_bytes / (1024.0 * 1024.0 * 1024.0);
    }

    int max_ctx() const {
        return max_ctx_limit;
    }

    void record_glm5_op(uint32_t op, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
                        uint32_t p4, uint32_t p5, uint32_t p6, float f0,
                        uint32_t gx, uint32_t gy = 1u, uint32_t gz = 1u) {
        vk.record_qwen35_op(op, p0, p1, p2, p3, p4, p5, p6, f0, gx, gy, gz);
    }

    // Upload a dense GLM-5 matrix into 2 GiB VRAM slabs (with clean HostGPU fallback if VRAM headroom reached)
    VkMat upload_glm5_mat(const std::string& name, bool force_bf16 = false) {
        auto it = shards.tensors.find(name);
        if (it == shards.tensors.end()) return {};
        const auto& loc = it->second;
        uint32_t K = (uint32_t)loc.dims[0];
        uint32_t N = 1;
        for (size_t d = 1; d < loc.dims.size(); ++d) N *= (uint32_t)loc.dims[d];

        uint32_t out_type = force_bf16 ? GGML_BF16 : detail::effective_gpu_quant(loc.ggml_type);
        std::vector<uint8_t> packed;
        if (force_bf16) {
            std::vector<float> f32;
            if (!shards.read_tensor_f32(name, f32)) return {};
            packed.resize(f32.size() * 2);
            const uint32_t* fp = (const uint32_t*)f32.data();
            uint16_t* bf = (uint16_t*)packed.data();
            for (size_t i = 0; i < f32.size(); ++i)
                bf[i] = (uint16_t)((fp[i] + 0x7FFFu + ((fp[i] >> 16) & 1u)) >> 16);
        } else {
            std::vector<uint8_t> raw;
            if (!shards.read_tensor_full(name, raw)) return {};
            packed.resize(VkDsv41Backend::gpu_bytes_for(out_type, N, K));
            detail::repack_effective_for_gpu_into(raw.data(), loc.ggml_type, N, K, packed.data());
        }

        size_t sz = (packed.size() + 15ULL) & ~15ULL;
        int sid = -1;
        for (int id : dense_slab_ids) {
            if (vk.slab_used[id] + sz <= vk.slabs[id].size) { sid = id; break; }
        }
        if (sid < 0) {
            VkDeviceSize chunk = std::max<VkDeviceSize>((VkDeviceSize)2048ULL * 1024ULL * 1024ULL,
                                                        (VkDeviceSize)((sz + 1048575ULL) & ~1048575ULL));
            if (vk.allocated_vram_bytes + chunk <= dense_vram_ceil) {
                sid = vk.alloc_slab(chunk);
            } else if (dense_vram_ceil > vk.allocated_vram_bytes + sz + (64ULL << 20)) {
                VkDeviceSize rem = (VkDeviceSize)(dense_vram_ceil - vk.allocated_vram_bytes);
                rem = (rem / (64ULL << 20)) * (64ULL << 20);
                if (rem >= sz) sid = vk.alloc_slab(rem);
            }
            if (sid < 0) {
                // Graceful zero-copy HostGPU spill for tight-VRAM GPUs (e.g. 16 GB VRAM on Q4_K_M)
                VkDeviceSize hsz = std::max<VkDeviceSize>((VkDeviceSize)1024ULL * 1024ULL * 1024ULL,
                                                          (VkDeviceSize)((sz + 1048575ULL) & ~1048575ULL));
                sid = vk.alloc_host_slab(hsz);
                if (sid >= 0) dense_host_spill_bytes += (size_t)hsz;
            }
            if (sid < 0) return {};
            dense_slab_ids.push_back(sid);
            vk.num_dense_slabs = std::max(vk.num_dense_slabs, sid + 1);
        }

        VkDeviceSize off = vk.slab_used[sid];
        vk.slab_used[sid] += sz;
        if (vk.slabs[sid].mapped) {
            std::memcpy((uint8_t*)vk.slabs[sid].mapped + off, packed.data(), packed.size());
        } else {
            vk.upload_bytes_to_buf(vk.slabs[sid], off, packed.data(), packed.size());
        }
        VkMat m;
        m.slab_id = sid;
        m.off_u32 = (uint32_t)(off >> 2);
        m.N = N;
        m.K = K;
        m.ggml_type = out_type;
        return m;
    }

    bool load(const std::string& model_path,
              const unsigned char* q5k_spv, unsigned int q5k_len,
              const unsigned char* dense_spv, unsigned int dense_len,
              const unsigned char* q1_spv, unsigned int q1_len,
              const unsigned char* iq1s_spv, unsigned int iq1s_len,
              const unsigned char* elem_spv, unsigned int elem_len,
              const unsigned char* attn_spv, unsigned int attn_len,
              const unsigned char* q4_spv, unsigned int q4_len,
              const unsigned char* iq_ext_spv, unsigned int iq_ext_len,
              const unsigned char* mhc_spv, unsigned int mhc_len,
              const unsigned char* gemm_q4_spv, unsigned int gemm_q4_len,
              const unsigned char* gemm_dense_spv, unsigned int gemm_dense_len,
              const unsigned char* gemm_iq_spv, unsigned int gemm_iq_len,
              const unsigned char* q2k_spv, unsigned int q2k_len,
              const unsigned char* q3k_spv, unsigned int q3k_len,
              const unsigned char* gemm_q2k_spv, unsigned int gemm_q2k_len,
              const unsigned char* gemm_q3k_spv, unsigned int gemm_q3k_len,
              const unsigned char* glm5_spv, unsigned int glm5_len,
              int n_threads = 0,
              int max_ctx = 16384) {
        auto t0 = std::chrono::steady_clock::now();
        orochi::tiered::apply_ram_cap_mallopt();

        if (!shards.load(model_path, "none") || shards.shard_paths.empty()) {
            std::fprintf(stderr, "[GLM5 ERR] Failed loading GGUF shards from %s\n", model_path.c_str());
            return false;
        }
        if (!parse_glm5_gguf_meta(shards.shard_paths[0], gcfg)) {
            std::fprintf(stderr, "[GLM5 ERR] Failed parsing glm-dsa metadata from %s (arch=%s)\n",
                         shards.shard_paths[0].c_str(), gcfg.arch.c_str());
            return false;
        }
        if ((int)shards.tok.vocab.size() > 0) gcfg.n_vocab = (int)shards.tok.vocab.size();

        // Count actual trunk decoder blocks present (cleanly skips MTP blk.78 via nextn.eh_proj.weight!)
        int actual_layers = 0;
        while (shards.tensors.count("blk." + std::to_string(actual_layers) + ".attn_norm.weight") &&
               !shards.tensors.count("blk." + std::to_string(actual_layers) + ".nextn.eh_proj.weight")) {
            actual_layers++;
        }
        if (actual_layers <= 0) {
            std::fprintf(stderr, "[GLM5 ERR] No trunk decoder layers found in GGUF\n");
            return false;
        }
        gcfg.n_layer = actual_layers;

        // Register all GLM-5 chat/tool special tokens for exact BPE tokenization
        for (const char* sp : {"[gMASK]", "[sMASK]", "[MASK]", "<sop>", "<eop>",
                               "<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>",
                               "<think>", "</think>", "<tool_call>", "</tool_call>",
                               "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>",
                               "<tool_response>", "</tool_response>"}) {
            auto it = shards.tok.token_to_id.find(sp);
            if (it != shards.tok.token_to_id.end()) shards.tok.special_to_id[sp] = it->second;
        }
        if (auto it = shards.tok.token_to_id.find("<|endoftext|>"); it != shards.tok.token_to_id.end()) gcfg.eos_id = it->second;
        if (auto it = shards.tok.token_to_id.find("<|user|>"); it != shards.tok.token_to_id.end()) gcfg.eot_id = it->second;
        if (auto it = shards.tok.token_to_id.find("<|observation|>"); it != shards.tok.token_to_id.end()) gcfg.eom_id = it->second;

        max_ctx = std::clamp(max_ctx, 512, gcfg.context_length);
        max_ctx_limit = max_ctx;

        // RAM cap: default 75% of host RAM (or 96 GiB fallback), overridable via OROCHI_RAM_CAP_MB
        ram_cap_bytes = (size_t)96ULL * 1024ULL * 1024ULL * 1024ULL;
        uint64_t host_ram = detail::host_total_ram_bytes();
        if (host_ram > 0) {
            ram_cap_bytes = (size_t)((host_ram * 75ULL) / 100ULL);
        }
        if (const char* rc = std::getenv("OROCHI_RAM_CAP_MB")) {
            ram_cap_bytes = (size_t)std::max(1024, std::atoi(rc)) * 1024ULL * 1024ULL;
        }
        const size_t proc_headroom = 4096ULL * 1024ULL * 1024ULL;
        if (ram_cap_bytes > proc_headroom + (4ULL << 30)) ram_cap_bytes -= proc_headroom;

        if (const char* tenv = std::getenv("OROCHI_TEMP")) {
            samp_temp = std::max(0.0f, (float)std::atof(tenv));
        }

        int nt = n_threads > 0 ? n_threads : std::max(1, (int)std::thread::hardware_concurrency());
        pool.init(nt);

        // MLA FP16 KV buffer: n_layer * max_ctx * 288 u32 (512 c_kv + 64 k_pe = 1152 B/tok/layer)
        const uint64_t mla_kv_u32 = (uint64_t)gcfg.n_layer * (uint64_t)max_ctx * 288ULL;
        VkDeviceSize kv_bytes = (VkDeviceSize)mla_kv_u32 * 4ULL;

        if (!vk.init(q5k_spv, q5k_len, dense_spv, dense_len, q1_spv, q1_len, iq1s_spv, iq1s_len,
                     elem_spv, elem_len, attn_spv, attn_len, q4_spv, q4_len, iq_ext_spv, iq_ext_len,
                     mhc_spv, mhc_len, gemm_q4_spv, gemm_q4_len, gemm_dense_spv, gemm_dense_len,
                     gemm_iq_spv, gemm_iq_len, max_ctx, kv_bytes,
                     q2k_spv, q2k_len, q3k_spv, q3k_len, gemm_q2k_spv, gemm_q2k_len, gemm_q3k_spv, gemm_q3k_len)) {
            std::fprintf(stderr, "[GLM5 ERR] Vulkan 1.2 init failed\n");
            return false;
        }
        if (!vk.init_qwen35_pipe(glm5_spv, glm5_len)) {
            std::fprintf(stderr, "[GLM5 ERR] Failed creating iq_glm5_ops compute pipeline\n");
            return false;
        }

        // Strict VRAM ceiling honoring OROCHI_VRAM_HEADROOM_MB / OROCHI_VRAM_RESERVE_GB
        uint64_t headroom_mb = 768ULL;
        if (const char* hm = std::getenv("OROCHI_VRAM_HEADROOM_MB")) {
            headroom_mb = (uint64_t)std::max(512, std::atoi(hm));
        } else if (const char* vr = std::getenv("OROCHI_VRAM_RESERVE_GB")) {
            double gb = std::atof(vr);
            if (gb > 0.0) headroom_mb = (uint64_t)std::max(512.0, gb * 1024.0);
        }
        uint64_t reserve_bytes = headroom_mb * 1024ULL * 1024ULL;
        dense_vram_ceil = (vk.total_vram_bytes > reserve_bytes) ? (vk.total_vram_bytes - reserve_bytes) : 0ULL;

        std::printf("[GLM5] Loading GLM-5 (%dL = %d dense + %d MoE, H=%d, nh=%d, q_lora=%d, kv_lora=%d, E=%d, K=%d, idx_topk=%d, max_ctx=%d, threads=%d, RAM cap=%.1f GiB)...\n",
                    gcfg.n_layer, gcfg.leading_dense, gcfg.n_layer - gcfg.leading_dense,
                    gcfg.n_embd, gcfg.n_head, gcfg.q_lora_rank, gcfg.kv_lora_rank,
                    gcfg.n_expert, gcfg.n_expert_used, gcfg.indexer_top_k, max_ctx, nt,
                    (double)ram_cap_bytes / (1024.0 * 1024.0 * 1024.0));
        std::printf("[GLM5 KV] MLA FP16 KV=%.2f GiB VRAM (%dL x %d ctx x 1152 B) | DSA Indexer K cache=%.2f GiB RAM\n",
                    (double)kv_bytes / (1024.0 * 1024.0 * 1024.0),
                    gcfg.n_layer, max_ctx,
                    (double)((uint64_t)gcfg.n_layer * (uint64_t)max_ctx * (uint64_t)gcfg.indexer_head_dim * 2ULL) / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stdout);

        auto emb_it = shards.tensors.find("token_embd.weight");
        if (emb_it == shards.tensors.end()) {
            std::fprintf(stderr, "[GLM5 ERR] Missing token_embd.weight\n");
            return false;
        }
        tok_embd_loc = emb_it->second;

        std::vector<float> out_norm_f32;
        if (!shards.read_tensor_f32("output_norm.weight", out_norm_f32)) {
            std::fprintf(stderr, "[GLM5 ERR] Missing output_norm.weight\n");
            return false;
        }
        aux_out_norm = vk.upload_aux_f32(out_norm_f32);

        lm_head = shards.tensors.count("output.weight")
            ? upload_glm5_mat("output.weight")
            : upload_glm5_mat("token_embd.weight");
        if (!lm_head.valid()) {
            std::fprintf(stderr, "[GLM5 ERR] Failed uploading output.weight\n");
            return false;
        }

        layers.resize(gcfg.n_layer);
        idx_k_cache.assign(gcfg.n_layer, {});
        idx_k_len.assign(gcfg.n_layer, 0);

        for (int il = 0; il < gcfg.n_layer; ++il) {
            auto& L = layers[il];
            std::string p = "blk." + std::to_string(il) + ".";
            L.is_dense_ffn = gcfg.is_dense_layer(il);
            L.kv_mla_base  = (uint32_t)((uint64_t)il * (uint64_t)max_ctx * 288ULL);

            std::vector<float> tmp;
            if (!shards.read_tensor_f32(p + "attn_norm.weight", tmp)) return false;
            L.aux_attn_norm = vk.upload_aux_f32(tmp);
            if (!shards.read_tensor_f32(p + "ffn_norm.weight", tmp)) return false;
            L.aux_ffn_norm = vk.upload_aux_f32(tmp);
            if (!shards.read_tensor_f32(p + "attn_q_a_norm.weight", tmp)) return false;
            L.aux_q_a_norm = vk.upload_aux_f32(tmp);

            std::vector<float> kvan;
            if (!shards.read_tensor_f32(p + "attn_kv_a_norm.weight", kvan)) return false;
            kvan.push_back(gcfg.rope_freq_base);
            L.aux_kv_pack = vk.upload_aux_f32(kvan);

            // MLA weights
            L.w_q_a      = upload_glm5_mat(p + "attn_q_a.weight");
            L.w_q_b      = upload_glm5_mat(p + "attn_q_b.weight");
            L.w_kv_a_mqa = upload_glm5_mat(p + "attn_kv_a_mqa.weight");
            L.w_k_b      = upload_glm5_mat(p + "attn_k_b.weight");
            L.w_v_b      = upload_glm5_mat(p + "attn_v_b.weight");
            L.w_o        = upload_glm5_mat(p + "attn_output.weight");
            if (!L.w_q_a.valid() || !L.w_q_b.valid() || !L.w_kv_a_mqa.valid() ||
                !L.w_k_b.valid() || !L.w_v_b.valid() || !L.w_o.valid()) {
                std::fprintf(stderr, "[GLM5 ERR] Missing MLA weight on layer %d\n", il);
                return false;
            }
            L.kb_head_u32 = (uint32_t)(VkDsv41Backend::gpu_bytes_for(L.w_k_b.ggml_type, (uint32_t)gcfg.kv_lora_rank, (uint32_t)gcfg.qk_nope_dim) >> 2);
            L.vb_head_u32 = (uint32_t)(VkDsv41Backend::gpu_bytes_for(L.w_v_b.ggml_type, (uint32_t)gcfg.v_head_dim, (uint32_t)gcfg.kv_lora_rank) >> 2);

            // DSA Lightning Indexer weights (present on all 78 layers of GLM-5)
            if (shards.tensors.count(p + "indexer.attn_q_b.weight") &&
                shards.tensors.count(p + "indexer.attn_k.weight") &&
                shards.tensors.count(p + "indexer.proj.weight")) {
                L.w_idx_qb   = upload_glm5_mat(p + "indexer.attn_q_b.weight");
                L.w_idx_k    = upload_glm5_mat(p + "indexer.attn_k.weight");
                L.w_idx_proj = upload_glm5_mat(p + "indexer.proj.weight");
                std::vector<float> ikw, ikb;
                shards.read_tensor_f32(p + "indexer.k_norm.weight", ikw);
                shards.read_tensor_f32(p + "indexer.k_norm.bias",   ikb);
                if ((int)ikw.size() != gcfg.indexer_head_dim) ikw.assign(gcfg.indexer_head_dim, 1.0f);
                if ((int)ikb.size() != gcfg.indexer_head_dim) ikb.assign(gcfg.indexer_head_dim, 0.0f);
                std::vector<float> ipack;
                ipack.reserve((size_t)gcfg.indexer_head_dim * 2 + 1);
                ipack.insert(ipack.end(), ikw.begin(), ikw.end());
                ipack.insert(ipack.end(), ikb.begin(), ikb.end());
                ipack.push_back(gcfg.rope_freq_base);
                L.aux_idx_k_pack = vk.upload_aux_f32(ipack);
                L.has_indexer = L.w_idx_qb.valid() && L.w_idx_k.valid() && L.w_idx_proj.valid();
            }

            if (L.is_dense_ffn) {
                L.w_dense_gate = upload_glm5_mat(p + "ffn_gate.weight");
                L.w_dense_up   = upload_glm5_mat(p + "ffn_up.weight");
                L.w_dense_down = upload_glm5_mat(p + "ffn_down.weight");
                if (!L.w_dense_gate.valid() || !L.w_dense_up.valid() || !L.w_dense_down.valid()) {
                    std::fprintf(stderr, "[GLM5 ERR] Missing dense FFN weight on layer %d\n", il);
                    return false;
                }
            } else {
                L.w_router = upload_glm5_mat(p + "ffn_gate_inp.weight"); // F32 exact router!
                shards.read_tensor_f32(p + "exp_probs_b.bias", L.exp_probs_b);
                if ((int)L.exp_probs_b.size() < gcfg.n_expert) L.exp_probs_b.resize(gcfg.n_expert, 0.0f);

                L.w_sh_gate = upload_glm5_mat(p + "ffn_gate_shexp.weight");
                L.w_sh_up   = upload_glm5_mat(p + "ffn_up_shexp.weight");
                L.w_sh_down = upload_glm5_mat(p + "ffn_down_shexp.weight");
                if (!L.w_router.valid() || !L.w_sh_gate.valid() || !L.w_sh_up.valid() || !L.w_sh_down.valid()) {
                    std::fprintf(stderr, "[GLM5 ERR] Missing MoE router/shared expert on layer %d\n", il);
                    return false;
                }

                auto it_g = shards.tensors.find(p + "ffn_gate_exps.weight");
                auto it_u = shards.tensors.find(p + "ffn_up_exps.weight");
                auto it_d = shards.tensors.find(p + "ffn_down_exps.weight");
                if (it_g == shards.tensors.end() || it_u == shards.tensors.end() || it_d == shards.tensors.end()) {
                    std::fprintf(stderr, "[GLM5 ERR] Missing routed expert tensors on layer %d\n", il);
                    return false;
                }
                L.gate_exps = it_g->second;
                L.up_exps   = it_u->second;
                L.down_exps = it_d->second;
                L.gate_gpu_type = detail::effective_gpu_quant(L.gate_exps.ggml_type);
                L.up_gpu_type   = detail::effective_gpu_quant(L.up_exps.ggml_type);
                L.down_gpu_type = detail::effective_gpu_quant(L.down_exps.ggml_type);

                L.gate_raw_b = row_bytes(L.gate_exps.ggml_type, gcfg.n_embd)  * (size_t)gcfg.n_ff_exp;
                L.up_raw_b   = row_bytes(L.up_exps.ggml_type,   gcfg.n_embd)  * (size_t)gcfg.n_ff_exp;
                L.down_raw_b = row_bytes(L.down_exps.ggml_type, gcfg.n_ff_exp) * (size_t)gcfg.n_embd;
                L.raw_b      = L.gate_raw_b + L.up_raw_b + L.down_raw_b;

                L.gate_gpu_b = (detail::gpu_bytes_effective(L.gate_exps.ggml_type, (uint32_t)gcfg.n_ff_exp, (uint32_t)gcfg.n_embd) + 63ULL) & ~63ULL;
                L.up_gpu_b   = (detail::gpu_bytes_effective(L.up_exps.ggml_type,   (uint32_t)gcfg.n_ff_exp, (uint32_t)gcfg.n_embd) + 63ULL) & ~63ULL;
                L.down_gpu_b = (detail::gpu_bytes_effective(L.down_exps.ggml_type, (uint32_t)gcfg.n_embd,   (uint32_t)gcfg.n_ff_exp) + 63ULL) & ~63ULL;
                L.gpu_b      = L.gate_gpu_b + L.up_gpu_b + L.down_gpu_b;
                L.up_u32     = (uint32_t)(L.gate_gpu_b >> 2);
                L.dn_u32     = (uint32_t)((L.gate_gpu_b + L.up_gpu_b) >> 2);
            }

            if ((il + 1) % 26 == 0 || il + 1 == gcfg.n_layer) {
                std::printf("[GLM5] Uploaded dense layers %d/%d (VRAM=%.2f GiB, HostSpill=%.2f GiB, aux=%.2f MiB)...\n",
                            il + 1, gcfg.n_layer, vram_gib(),
                            (double)dense_host_spill_bytes / (1024.0 * 1024.0 * 1024.0),
                            (double)vk.aux_used / (1024.0 * 1024.0));
                std::fflush(stdout);
            }
        }

        if (vk.aux_used > (VkDeviceSize)AUX_TOPK_BASE * 4ULL) {
            std::fprintf(stderr, "[GLM5 ERR] b_aux overflow (%llu > %llu bytes)\n",
                         (unsigned long long)vk.aux_used, (unsigned long long)AUX_TOPK_BASE * 4ULL);
            return false;
        }

        exp_raw_bytes = 0; exp_gpu_bytes = 0;
        max_gate_raw_b = max_up_raw_b = max_down_raw_b = 0;
        for (const auto& L : layers) {
            if (L.is_dense_ffn) continue;
            exp_raw_bytes  = std::max(exp_raw_bytes,  L.raw_b);
            exp_gpu_bytes  = std::max(exp_gpu_bytes,  L.gpu_b);
            max_gate_raw_b = std::max(max_gate_raw_b, L.gate_raw_b);
            max_up_raw_b   = std::max(max_up_raw_b,   L.up_raw_b);
            max_down_raw_b = std::max(max_down_raw_b, L.down_raw_b);
        }
        eval_vms.resize(16);
        cold_scratch.resize(16);

        exp_vram_slot.assign(gcfg.n_layer, std::vector<int>(gcfg.n_expert, -1));
        exp_host_slot.assign(gcfg.n_layer, std::vector<int>(gcfg.n_expert, -1));
        exp_hits.assign(gcfg.n_layer, std::vector<uint32_t>(gcfg.n_expert, 0));

        // Tier-0 Hot Expert VRAM slabs (remaining free VRAM under dense_vram_ceil)
        uint64_t free_vram = (dense_vram_ceil > vk.allocated_vram_bytes) ? (dense_vram_ceil - vk.allocated_vram_bytes) : 0ULL;
        while (exp_gpu_bytes > 0 && free_vram >= (uint64_t)exp_gpu_bytes * 8ULL) {
            VkDeviceSize ssz = std::min<VkDeviceSize>((VkDeviceSize)free_vram, (VkDeviceSize)2048ULL * 1024ULL * 1024ULL);
            size_t cnt = (size_t)(ssz / exp_gpu_bytes);
            if (cnt == 0) break;
            VkDeviceSize alloc_sz = (VkDeviceSize)cnt * exp_gpu_bytes;
            int sid = vk.alloc_slab(alloc_sz);
            if (sid < 0) break;
            for (size_t k = 0; k < cnt; ++k) {
                Glm5Slot sl;
                sl.slab_id = sid;
                sl.off_bytes = (uint64_t)k * exp_gpu_bytes;
                sl.off_u32 = (uint32_t)(sl.off_bytes >> 2);
                vram_slots.push_back(sl);
            }
            if (free_vram <= alloc_sz) break;
            free_vram -= alloc_sz;
        }
        vram_protected_cnt = (int)((size_t)vram_slots.size() * 60 / 100);
        vram_clock_hand = vram_protected_cnt;
        int n_sc = std::min(8, std::max(0, (int)vram_slots.size() - vram_protected_cnt));
        scratch_slots.clear();
        for (int i = 0; i < n_sc; ++i) scratch_slots.push_back((int)vram_slots.size() - 1 - i);

        // Deduct dense host spill from RAM cap before allocating Tier-1A HostGPU expert slabs
        if (ram_cap_bytes > dense_host_spill_bytes) ram_cap_bytes -= dense_host_spill_bytes;
        else ram_cap_bytes = 0;

        // Tier-1A Zero-Copy Pinned HostGPU Expert Slabs (up to 30% of remaining RAM cap, capped at 32 GiB)
        size_t host_budget = std::min<size_t>((size_t)(32ULL << 30), (ram_cap_bytes * 30ULL) / 100ULL);
        size_t host_alloc = 0;
        VkDeviceSize h_chunk = (VkDeviceSize)2048ULL * 1024ULL * 1024ULL;
        while (exp_gpu_bytes > 0 && host_alloc + exp_gpu_bytes * 16ULL <= host_budget) {
            VkDeviceSize rem = (VkDeviceSize)(host_budget - host_alloc);
            VkDeviceSize ssz = std::min(rem, h_chunk);
            size_t cnt = (size_t)(ssz / exp_gpu_bytes);
            if (cnt == 0) break;
            VkDeviceSize alloc_sz = (VkDeviceSize)cnt * exp_gpu_bytes;
            int sid = vk.alloc_host_slab(alloc_sz);
            if (sid < 0) {
                h_chunk /= 2;
                if (h_chunk < (VkDeviceSize)256ULL * 1024ULL * 1024ULL) break;
                continue;
            }
            for (size_t k = 0; k < cnt; ++k) {
                Glm5Slot sl;
                sl.slab_id = sid;
                sl.off_bytes = (uint64_t)k * exp_gpu_bytes;
                sl.off_u32 = (uint32_t)(sl.off_bytes >> 2);
                host_slots.push_back(sl);
            }
            host_alloc += (size_t)alloc_sz;
        }
        if (ram_cap_bytes > host_alloc) ram_cap_bytes -= host_alloc;

        double cold_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[GLM5 READY] Cold load=%.2fs | VRAM=%.2f/%.2f GiB | Tier-0 VRAM=%zu experts | Tier-1A HostGPU=%zu experts (%.2f GiB) | Tier-1B RAM cap=%.2f GiB (~%zu experts) | VmRSS=%.2f GiB\n",
                    cold_s, vram_gib(),
                    (double)vk.total_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                    vram_slots.size(), host_slots.size(), (double)host_alloc / (1024.0 * 1024.0 * 1024.0),
                    (double)ram_cap_bytes / (1024.0 * 1024.0 * 1024.0),
                    ram_cap_bytes / std::max<size_t>(1, exp_raw_bytes),
                    orochi::tiered::current_rss_gib());
        std::fflush(stdout);

        reset_state();
        return true;
    }

    void reset_state() {
        for (int il = 0; il < gcfg.n_layer; ++il) {
            idx_k_cache[il].clear();
            idx_k_len[il] = 0;
        }
    }

    void load_token_embd(int tok_id, float* dst) const {
        const int H = gcfg.n_embd;
        if (tok_id < 0 || tok_id >= gcfg.n_vocab) tok_id = 0;
        const size_t rb = row_bytes(tok_embd_loc.ggml_type, H);
        const uint8_t* mp = shards.tensor_ptr(tok_embd_loc, (uint64_t)tok_id * rb);
        if (mp) {
            dequant_row(mp, tok_embd_loc.ggml_type, H, dst);
            return;
        }
        std::vector<uint8_t> raw(rb);
        shards.read_tensor_slice(tok_embd_loc, raw.data(), (uint64_t)tok_id * rb, rb);
        dequant_row(raw.data(), tok_embd_loc.ggml_type, H, dst);
    }

    std::string format_chat(const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking = false) const {
        return format_glm5_chat(msgs, thinking);
    }

    bool is_stop_tok(int tid) const {
        return is_glm5_stop_token(gcfg, tid);
    }

    // ---- MLA + DSA Attention Sublayer (B=1 decode OR B<=32 prefill) ----
    // Precondition: X_H holds input hidden states [B, H] on GPU inside an active command buffer OR standalone.
    // Note: Because DSA updates CPU idx_k_cache and (for seq_len > 2048) computes top-2048 indices on CPU,
    //       run_mla_dsa_sublayer cleanly handles both fast 1-submit dense path (seq_len <= 2048) AND exact sparse DSA (> 2048)!
    void run_mla_dsa_sublayer(int il, int pos0, int B) {
        const auto& L = layers[il];
        const int H     = gcfg.n_embd;
        const int nh    = gcfg.n_head;
        const int qlora = gcfg.q_lora_rank;
        const int nope  = gcfg.qk_nope_dim;
        const int lora  = gcfg.kv_lora_rank;
        const int vd    = gcfg.v_head_dim;
        const int q_dim = nh * gcfg.qk_head_dim; // 16384
        const int kva_d = lora + gcfg.qk_rope_dim; // 576
        const int id_nh = gcfg.indexer_n_head;
        const int id_hd = gcfg.indexer_head_dim;
        const bool need_sparse = L.has_indexer && ((pos0 + B) > gcfg.indexer_top_k);
        const bool track_idx   = L.has_indexer;

        // Stage 1: attn_norm -> q_a -> q_a_norm (X_QR), kv_a + KV write, AND optional DSA indexer projections
        vk.begin_chain_gpu();
        record_glm5_op(4u, X_H, X_XN, L.aux_attn_norm, (uint32_t)H, 0u, (uint32_t)B, 0u, gcfg.rms_eps, (uint32_t)B);
        vk.cmd_compute_barrier();

        if (B == 1) {
            vk.record_gemv_op({L.w_q_a,      X_XN, Y_KVA, 0u, 1.0f});
            if (track_idx) {
                vk.record_gemv_op({L.w_idx_k,    X_XN, Y_IDX_K, 0u, 1.0f});
                if (need_sparse) vk.record_gemv_op({L.w_idx_proj, X_XN, Y_IDX_W, 0u, gcfg.indexer_weight_scale()});
            }
        } else {
            vk.record_gemm_op(L.w_q_a, X_XN, Y_KVA, (uint32_t)B, (uint32_t)H, (uint32_t)qlora);
            if (track_idx) {
                vk.record_gemm_op(L.w_idx_k, X_XN, Y_IDX_K, (uint32_t)B, (uint32_t)H, (uint32_t)id_hd);
                if (need_sparse) {
                    vk.record_gemm_op(L.w_idx_proj, X_XN, Y_IDX_W, (uint32_t)B, (uint32_t)H, (uint32_t)id_nh);
                }
            }
        }
        vk.cmd_compute_barrier();

        // q_a RMSNorm (Y_KVA -> X_QR) AND indexer K LayerNorm + RoPE (in-place Y_IDX_K)
        record_glm5_op(4u, Y_KVA, X_QR, L.aux_q_a_norm, (uint32_t)qlora, 1u, (uint32_t)B, 0u, gcfg.rms_eps, (uint32_t)B);
        if (track_idx) {
            record_glm5_op(5u, Y_IDX_K, L.aux_idx_k_pack, (uint32_t)pos0, (uint32_t)B, 0u, 0u, 0u, gcfg.rms_eps, (uint32_t)B);
        }
        vk.cmd_compute_barrier();

        // q_b (X_QR -> Y_QALL), kv_a_mqa (X_XN -> Y_KVA), and if sparse: idx_qb (X_QR -> Y_IDX_Q)
        if (B == 1) {
            vk.record_gemv_op({L.w_q_b,      X_QR, Y_QALL, 0u, 1.0f});
            vk.record_gemv_op({L.w_kv_a_mqa, X_XN, Y_KVA,  0u, 1.0f});
            if (need_sparse) vk.record_gemv_op({L.w_idx_qb, X_QR, Y_IDX_Q, 0u, 1.0f});
        } else {
            vk.record_gemm_op(L.w_q_b,      X_QR, Y_QALL, (uint32_t)B, (uint32_t)qlora, (uint32_t)q_dim);
            vk.record_gemm_op(L.w_kv_a_mqa, X_XN, Y_KVA,  (uint32_t)B, (uint32_t)H,     (uint32_t)kva_d);
            if (need_sparse) vk.record_gemm_op(L.w_idx_qb, X_QR, Y_IDX_Q, (uint32_t)B, (uint32_t)qlora, (uint32_t)(id_nh * id_hd));
        }
        vk.cmd_compute_barrier();

        // Split Q + Interleaved RoPE (op 0), kv_a RMSNorm + RoPE + FP16 KV write (op 1), and optional iq RoPE (op 6)
        record_glm5_op(0u, Y_QALL, X_QNOPE, Y_QPE, L.aux_kv_pack + (uint32_t)lora,
                       (uint32_t)pos0, ((uint32_t)nope << 16) | (uint32_t)B, (uint32_t)nh,
                       0.0f, (uint32_t)nh, (uint32_t)B);
        record_glm5_op(1u, Y_KVA, L.aux_kv_pack, L.kv_mla_base, (uint32_t)pos0, (uint32_t)B, 0u, 0u,
                       gcfg.rms_eps, (uint32_t)B);
        if (need_sparse) {
            record_glm5_op(6u, Y_IDX_Q, L.aux_idx_k_pack + (uint32_t)(2 * id_hd),
                           (uint32_t)pos0, (uint32_t)B, (uint32_t)id_nh, 0u, 0u,
                           0.0f, (uint32_t)id_nh, (uint32_t)B);
        }
        vk.cmd_compute_barrier();

        // Absorb W_k_b into q_nope: [nh, B, 192] -> Y_QABS [nh, B, 512]
        for (int h = 0; h < nh; ++h) {
            VkMat wkb_h{L.w_k_b.slab_id, L.w_k_b.off_u32 + (uint32_t)h * L.kb_head_u32,
                        (uint32_t)lora, (uint32_t)nope, L.w_k_b.ggml_type};
            uint32_t xo = X_QNOPE + (uint32_t)(h * B) * (uint32_t)nope;
            uint32_t yo = Y_QABS  + (uint32_t)(h * B) * (uint32_t)lora;
            if (B == 1) vk.record_gemv_op({wkb_h, xo, yo, 0u, 1.0f});
            else        vk.record_gemm_op(wkb_h, xo, yo, (uint32_t)B, (uint32_t)nope, (uint32_t)lora);
        }

        if (!need_sparse) {
            // Fast path (seq_len <= 2048): finish MLA + residual + ffn_norm in ONE GPU submit,
            // reading back only tiny ik [B, 128] so CPU DSA cache stays up to date!
            vk.cmd_compute_barrier();
            record_glm5_op(2u, Y_QABS, Y_QPE, X_OLAT, L.kv_mla_base, (uint32_t)pos0, (uint32_t)B, 0u,
                           gcfg.mla_kq_scale(), (uint32_t)nh, (uint32_t)B);
            vk.cmd_compute_barrier();
            for (int h = 0; h < nh; ++h) {
                VkMat wvb_h{L.w_v_b.slab_id, L.w_v_b.off_u32 + (uint32_t)h * L.vb_head_u32,
                            (uint32_t)vd, (uint32_t)lora, L.w_v_b.ggml_type};
                uint32_t xo = X_OLAT + (uint32_t)(h * B) * (uint32_t)lora;
                uint32_t yo = Y_OV   + (uint32_t)(h * B) * (uint32_t)vd;
                if (B == 1) vk.record_gemv_op({wvb_h, xo, yo, 0u, 1.0f});
                else        vk.record_gemm_op(wvb_h, xo, yo, (uint32_t)B, (uint32_t)lora, (uint32_t)vd);
            }
            vk.cmd_compute_barrier();
            record_glm5_op(3u, Y_OV, X_AOUT, (uint32_t)B, (uint32_t)nh, (uint32_t)vd, 0u, 0u,
                           0.0f, (uint32_t)nh, (uint32_t)B);
            vk.cmd_compute_barrier();
            if (B == 1) vk.record_gemv_op({L.w_o, X_AOUT, Y_SUB, 0u, 1.0f});
            else        vk.record_gemm_op(L.w_o, X_AOUT, Y_SUB, (uint32_t)B, (uint32_t)(nh * vd), (uint32_t)H);
            vk.cmd_compute_barrier();
            const uint32_t bh = (uint32_t)(B * H);
            record_glm5_op(8u, X_H, Y_SUB, bh, 0u, 0u, 0u, 0u, 1.0f, (bh + 127u) / 128u);
            vk.cmd_compute_barrier();
            record_glm5_op(4u, X_H, X_XN, L.aux_ffn_norm, (uint32_t)H, 0u, (uint32_t)B, 0u, gcfg.rms_eps, (uint32_t)B);

            if (track_idx) {
                vk.submit_chain(Y_IDX_K, (size_t)B * id_hd);
                vk.wait_fence();
                const float* ik_f32 = (const float*)vk.b_io.mapped;
                auto& kc = idx_k_cache[il];
                size_t need_sz = (size_t)(pos0 + B) * (size_t)id_hd;
                if (kc.size() < need_sz) kc.resize(need_sz);
                f32_to_fp16_vec_glm5(ik_f32, kc.data() + (size_t)pos0 * id_hd, B * id_hd);
                idx_k_len[il] = std::max(idx_k_len[il], pos0 + B);
            } else {
                vk.submit_chain_no_readback();
                vk.wait_fence();
            }
            return;
        }

        // Exact Sparse DSA path (seq_len > index_topk=2048):
        // Read back iq [B, 32, 128], ik [B, 128], iw [B, 32] in ONE submit
        const size_t n_iq = (size_t)B * id_nh * id_hd;
        const size_t n_ik = (size_t)B * id_hd;
        const size_t n_iw = (size_t)B * id_nh;
        vk.submit_chain_y_slices({{Y_IDX_Q, n_iq}, {Y_IDX_K, n_ik}, {Y_IDX_W, n_iw}});
        vk.wait_fence();

        const float* io = (const float*)vk.b_io.mapped;
        const float* iq_all = io;
        const float* ik_all = io + n_iq;
        const float* iw_raw = io + n_iq + n_ik;

        // Append newly computed ik rows into CPU FP16 indexer key cache
        auto& kc = idx_k_cache[il];
        size_t need_sz = (size_t)(pos0 + B) * (size_t)id_hd;
        if (kc.size() < need_sz) kc.resize(need_sz);
        f32_to_fp16_vec_glm5(ik_all, kc.data() + (size_t)pos0 * id_hd, B * id_hd);
        idx_k_len[il] = std::max(idx_k_len[il], pos0 + B);

        // Pre-scale iw on CPU when B > 1 (GEMM path didn't apply scale push constant)
        std::vector<float> iw_scaled(n_iw);
        const float w_sc = (B == 1) ? 1.0f : gcfg.indexer_weight_scale();
        for (size_t i = 0; i < n_iw; ++i) iw_scaled[i] = iw_raw[i] * w_sc;

        // Compute exact top-K causal indices per token in parallel across CpuPool
        const int tk = gcfg.indexer_top_k;
        scr_topk_u32.assign((size_t)B * tk, 0xFFFFFFFFu);
        for (int b = 0; b < B; ++b) {
            int seq_len = pos0 + b + 1;
            const float* iqb = iq_all + (size_t)b * id_nh * id_hd;
            const float* iwb = iw_scaled.data() + (size_t)b * id_nh;
            uint32_t* dst_tk = scr_topk_u32.data() + (size_t)b * tk;
            if (seq_len <= tk) {
                for (int t = 0; t < seq_len; ++t) dst_tk[t] = (uint32_t)t;
                continue;
            }
            std::vector<std::pair<float, uint32_t>> sc(seq_len);
            pool.run([&](int tid, int nt) {
                int t0 = (tid * seq_len) / nt;
                int t1 = ((tid + 1) * seq_len) / nt;
                for (int t = t0; t < t1; ++t) {
                    sc[t] = {dsa_score_one_ik_f16(kc.data() + (size_t)t * id_hd, iqb, iwb, id_nh, id_hd), (uint32_t)t};
                }
            });
            std::partial_sort(sc.begin(), sc.begin() + tk, sc.end(),
                              [](const auto& a, const auto& b2) { return a.first > b2.first; });
            for (int j = 0; j < tk; ++j) dst_tk[j] = sc[j].second;
            std::sort(dst_tk, dst_tk + tk);
        }

        // Upload top-K indices into b_aux[AUX_TOPK_BASE..] and finish sparse MLA + W_o + residual + ffn_norm!
        vk.begin_chain_aux_kv((VkDeviceSize)AUX_TOPK_BASE * 4ULL, scr_topk_u32.data(), scr_topk_u32.size() * 4ULL);
        record_glm5_op(2u, Y_QABS, Y_QPE, X_OLAT, L.kv_mla_base, (uint32_t)pos0,
                       ((uint32_t)tk << 16) | (uint32_t)B, AUX_TOPK_BASE,
                       gcfg.mla_kq_scale(), (uint32_t)nh, (uint32_t)B);
        vk.cmd_compute_barrier();
        for (int h = 0; h < nh; ++h) {
            VkMat wvb_h{L.w_v_b.slab_id, L.w_v_b.off_u32 + (uint32_t)h * L.vb_head_u32,
                        (uint32_t)vd, (uint32_t)lora, L.w_v_b.ggml_type};
            uint32_t xo = X_OLAT + (uint32_t)(h * B) * (uint32_t)lora;
            uint32_t yo = Y_OV   + (uint32_t)(h * B) * (uint32_t)vd;
            if (B == 1) vk.record_gemv_op({wvb_h, xo, yo, 0u, 1.0f});
            else        vk.record_gemm_op(wvb_h, xo, yo, (uint32_t)B, (uint32_t)lora, (uint32_t)vd);
        }
        vk.cmd_compute_barrier();
        record_glm5_op(3u, Y_OV, X_AOUT, (uint32_t)B, (uint32_t)nh, (uint32_t)vd, 0u, 0u,
                       0.0f, (uint32_t)nh, (uint32_t)B);
        vk.cmd_compute_barrier();
        if (B == 1) vk.record_gemv_op({L.w_o, X_AOUT, Y_SUB, 0u, 1.0f});
        else        vk.record_gemm_op(L.w_o, X_AOUT, Y_SUB, (uint32_t)B, (uint32_t)(nh * vd), (uint32_t)H);
        vk.cmd_compute_barrier();
        const uint32_t bh = (uint32_t)(B * H);
        record_glm5_op(8u, X_H, Y_SUB, bh, 0u, 0u, 0u, 0u, 1.0f, (bh + 127u) / 128u);
        vk.cmd_compute_barrier();
        record_glm5_op(4u, X_H, X_XN, L.aux_ffn_norm, (uint32_t)H, 0u, (uint32_t)B, 0u, gcfg.rms_eps, (uint32_t)B);
        vk.submit_chain_no_readback();
        vk.wait_fence();
    }

    // ---- 4-Tier Expert Cache Management ----
    void erase_from_ram_cache(int il, int eid) {
        auto it = ram_cache.find(ExpertKey{il, eid});
        if (it == ram_cache.end()) return;
        ram_used_bytes -= it->second.data.raw.size();
        ram_lru.erase(it->second.it);
        ram_cache.erase(it);
        ram_evict_cnt++;
    }

    const uint8_t* admit_ram_expert(int il, int eid, Glm5RamExpert&& exp) {
        ExpertKey k{il, eid};
        auto cur = ram_cache.find(k);
        if (cur != ram_cache.end()) {
            ram_lru.splice(ram_lru.begin(), ram_lru, cur->second.it);
            return cur->second.data.raw.data();
        }
        while (ram_used_bytes + exp.raw.size() > ram_cap_bytes && !ram_lru.empty()) {
            ExpertKey old_k = ram_lru.back();
            ram_lru.pop_back();
            auto oit = ram_cache.find(old_k);
            if (oit != ram_cache.end()) {
                ram_used_bytes -= oit->second.data.raw.size();
                ram_cache.erase(oit);
                ram_evict_cnt++;
            }
        }
#if defined(__linux__)
        if (ram_evict_cnt >= 256) { ram_evict_cnt = 0; ::malloc_trim(0); }
#endif
        ram_lru.push_front(k);
        ram_used_bytes += exp.raw.size();
        auto res = ram_cache.emplace(k, RamEntry{std::move(exp), ram_lru.begin()});
        return res.first->second.data.raw.data();
    }

    void prefetch_ram_experts(int il, const std::vector<int>& eids,
                              std::unordered_map<int, const uint8_t*>& cold_ptrs) {
        const auto& L = layers[il];
        std::vector<int> misses;
        for (int eid : eids) {
            if (exp_vram_slot[il][eid] >= 0 || exp_host_slot[il][eid] >= 0) continue;
            if (ram_cache.find(ExpertKey{il, eid}) != ram_cache.end()) continue;
            misses.push_back(eid);
        }
        if (misses.empty()) return;
        std::vector<Glm5RamExpert> admit_bufs(misses.size());
        std::vector<bool> do_admit(misses.size(), false);
        std::vector<SliceReq> reqs;
        reqs.reserve(misses.size() * 3);
        size_t sc_idx = 0;
        for (size_t i = 0; i < misses.size(); ++i) {
            int eid = misses[i];
            bool cache_full = (ram_used_bytes + L.raw_b > ram_cap_bytes);
            bool admit = (!cache_full) || (exp_hits[il][eid] >= 2);
            do_admit[i] = admit;
            uint8_t* dst = nullptr;
            if (admit) {
                admit_bufs[i].raw.resize(L.raw_b);
                dst = admit_bufs[i].raw.data();
            } else {
                if (sc_idx >= cold_scratch.size()) cold_scratch.resize(sc_idx + 1);
                cold_scratch[sc_idx].resize(L.raw_b);
                dst = cold_scratch[sc_idx++].data();
                cold_ptrs[eid] = dst;
            }
            reqs.push_back({&L.gate_exps, dst, (uint64_t)eid * L.gate_raw_b, L.gate_raw_b});
            reqs.push_back({&L.up_exps,   dst + L.gate_raw_b, (uint64_t)eid * L.up_raw_b, L.up_raw_b});
            reqs.push_back({&L.down_exps, dst + L.gate_raw_b + L.up_raw_b, (uint64_t)eid * L.down_raw_b, L.down_raw_b});
        }
        shards.read_slices_parallel(reqs.data(), (int)reqs.size());
        stat_nvme_reads += misses.size();
        for (size_t i = 0; i < misses.size(); ++i) {
            if (do_admit[i]) admit_ram_expert(il, misses[i], std::move(admit_bufs[i]));
        }
    }

    void repack_expert_to_gpu_buf(int il, const uint8_t* gp, const uint8_t* up, const uint8_t* dp, uint8_t* dst) const {
        const auto& L = layers[il];
        detail::repack_effective_for_gpu_into(gp, L.gate_exps.ggml_type, (uint32_t)gcfg.n_ff_exp, (uint32_t)gcfg.n_embd, dst);
        detail::repack_effective_for_gpu_into(up, L.up_exps.ggml_type,   (uint32_t)gcfg.n_ff_exp, (uint32_t)gcfg.n_embd, dst + L.gate_gpu_b);
        detail::repack_effective_for_gpu_into(dp, L.down_exps.ggml_type, (uint32_t)gcfg.n_embd,   (uint32_t)gcfg.n_ff_exp, dst + L.gate_gpu_b + L.up_gpu_b);
    }

    void batch_upload_to_vram(const std::vector<std::tuple<int, int, int>>& jobs) {
        if (jobs.empty() || exp_gpu_bytes == 0) return;
        const size_t max_per_flush = std::max<size_t>(1, (size_t)(VkDsv41Backend::STAGING_BYTES / exp_gpu_bytes));
        uint8_t* stg = (uint8_t*)vk.b_stage.mapped;

        for (size_t off = 0; off < jobs.size(); off += max_per_flush) {
            size_t cnt = std::min(max_per_flush, jobs.size() - off);
            std::vector<VkDsv41Backend::SlabCopy> stage_copies;
            std::vector<VkDsv41Backend::HostSlabCopy> host_copies;
            struct RepackItem { int il; const uint8_t* raw; uint8_t* dst; };
            std::vector<RepackItem> repacks;
            std::vector<std::pair<int, int>> to_erase_ram;
            std::vector<int> to_free_host;

            size_t stg_idx = 0;
            for (size_t i = 0; i < cnt; ++i) {
                auto [il, eid, slot_i] = jobs[off + i];
                const auto& L = layers[il];
                auto& sl = vram_slots[slot_i];
                if (sl.owner_layer >= 0) exp_vram_slot[sl.owner_layer][sl.owner_eid] = -1;
                int hsl = exp_host_slot[il][eid];
                if (hsl >= 0) {
                    const auto& hs = host_slots[hsl];
                    host_copies.push_back({hs.slab_id, hs.off_bytes, sl.slab_id, sl.off_bytes, (VkDeviceSize)L.gpu_b});
                    to_free_host.push_back(hsl);
                } else {
                    auto rit = ram_cache.find(ExpertKey{il, eid});
                    if (rit == ram_cache.end()) continue;
                    VkDeviceSize soff = (VkDeviceSize)(stg_idx++) * exp_gpu_bytes;
                    repacks.push_back({il, rit->second.data.raw.data(), stg + soff});
                    stage_copies.push_back({sl.slab_id, sl.off_bytes, soff, (VkDeviceSize)L.gpu_b});
                    to_erase_ram.push_back({il, eid});
                }
                sl.owner_layer = il;
                sl.owner_eid = eid;
                exp_vram_slot[il][eid] = slot_i;
            }
            if (!repacks.empty()) {
                pool.run([&](int tid, int nt) {
                    for (size_t i = (size_t)tid; i < repacks.size(); i += (size_t)nt) {
                        const auto& L = layers[repacks[i].il];
                        const uint8_t* raw = repacks[i].raw;
                        repack_expert_to_gpu_buf(repacks[i].il, raw, raw + L.gate_raw_b, raw + L.gate_raw_b + L.up_raw_b, repacks[i].dst);
                    }
                });
            }
            vk.flush_stage_copies(stage_copies, host_copies);
            for (int hsl : to_free_host) {
                auto& hs = host_slots[hsl];
                if (hs.owner_layer >= 0) exp_host_slot[hs.owner_layer][hs.owner_eid] = -1;
                hs.owner_layer = -1; hs.owner_eid = -1;
            }
            for (auto& kv : to_erase_ram) erase_from_ram_cache(kv.first, kv.second);
        }
    }

    void batch_promote_to_host(const std::vector<std::tuple<int, int, int>>& jobs) {
        if (jobs.empty() || host_slots.empty()) return;
        struct Item { int il; int eid; int hsl; const uint8_t* raw; uint8_t* dst; };
        std::vector<Item> items;
        items.reserve(jobs.size());
        for (const auto& j : jobs) {
            auto [il, eid, hsl] = j;
            if (exp_vram_slot[il][eid] >= 0 || exp_host_slot[il][eid] >= 0) continue;
            auto rit = ram_cache.find(ExpertKey{il, eid});
            if (rit == ram_cache.end()) continue;
            auto& hs = host_slots[hsl];
            if (hs.owner_layer >= 0) exp_host_slot[hs.owner_layer][hs.owner_eid] = -1;
            uint8_t* dst = (uint8_t*)vk.slabs[hs.slab_id].mapped + hs.off_bytes;
            items.push_back({il, eid, hsl, rit->second.data.raw.data(), dst});
        }
        if (items.empty()) return;
        pool.run([&](int tid, int nt) {
            for (size_t i = (size_t)tid; i < items.size(); i += (size_t)nt) {
                const auto& L = layers[items[i].il];
                const uint8_t* raw = items[i].raw;
                repack_expert_to_gpu_buf(items[i].il, raw, raw + L.gate_raw_b, raw + L.gate_raw_b + L.up_raw_b, items[i].dst);
            }
        });
        for (const auto& it : items) {
            host_slots[it.hsl].owner_layer = it.il;
            host_slots[it.hsl].owner_eid = it.eid;
            exp_host_slot[it.il][it.eid] = it.hsl;
            erase_from_ram_cache(it.il, it.eid);
        }
    }

    // ---- Single-Token Decode Step (Overlapped GPU || CPU AVX-512 MoE) ----
    void forward_one(int tok_id, int pos, std::vector<float>* logits_out) {
        const int H  = gcfg.n_embd;
        const int MI = gcfg.n_ff_exp;
        const int DF = gcfg.n_ff_dense;

        std::vector<float> h_init(H);
        load_token_embd(tok_id, h_init.data());
        vk.begin_chain_opt_upload(h_init.data(), X_H, H);
        vk.submit_chain_no_readback();
        vk.wait_fence();

        std::vector<float> xn_cpu(H), rlog(gcfg.n_expert), cpu_acc(H);

        for (int il = 0; il < gcfg.n_layer; ++il) {
            const auto& L = layers[il];

            // 1. MLA + DSA sublayer -> updates X_H and leaves ffn_norm(X_H) in X_XN!
            run_mla_dsa_sublayer(il, pos, 1);

            if (L.is_dense_ffn) {
                // Dense SwiGLU FFN on GPU (layers 0..2)
                vk.begin_chain_gpu();
                vk.record_gemv_op({L.w_dense_gate, X_XN, Y_QALL, 0u, 1.0f});
                vk.record_gemv_op({L.w_dense_up,   X_XN, Y_QABS, 0u, 1.0f});
                vk.cmd_compute_barrier();
                record_glm5_op(7u, Y_QALL, Y_QABS, X_SWI, (uint32_t)DF, 0u, 0u, 0u, 0.0f, ((uint32_t)DF + 127u) / 128u);
                vk.cmd_compute_barrier();
                vk.record_gemv_op({L.w_dense_down, X_SWI, Y_SUB, 0u, 1.0f});
                vk.cmd_compute_barrier();
                record_glm5_op(8u, X_H, Y_SUB, (uint32_t)H, 0u, 0u, 0u, 0u, 1.0f, ((uint32_t)H + 127u) / 128u);
                vk.submit_chain_no_readback();
                vk.wait_fence();
                continue;
            }

            // 2. MoE Layer: Run F32 router on GPU and read back router logits + X_XN for CPU routing & CPU experts
            vk.begin_chain_gpu();
            vk.record_gemv_op({L.w_router, X_XN, Y_ROUT, 0u, 1.0f});
            vk.submit_chain_two_reads(Y_ROUT, (size_t)gcfg.n_expert, X_XN, (size_t)H);
            vk.wait_fence();
            const float* io = (const float*)vk.b_io.mapped;
            std::memcpy(rlog.data(), io, (size_t)gcfg.n_expert * 4);
            std::memcpy(xn_cpu.data(), io + gcfg.n_expert, (size_t)H * 4);

            // Exact GLM-5 sigmoid noaux_tc routing (E=256, K=8, scale=2.5)
            int n_sel = 0;
            int sel_ids[16];
            float sel_wts[16];
            route_glm5_noaux_tc(gcfg, rlog.data(), L.exp_probs_b.data(), n_sel, sel_ids, sel_wts);

            // Partition selected experts: GPU (Tier-0 VRAM + Tier-1A HostGPU) vs CPU (Tier-1B RAM + Tier-2 NVMe)
            struct GpuExpJob { const Glm5Slot* sl; float w; };
            struct CpuExpJob { int eid; float w; };
            std::vector<GpuExpJob> gpu_exps;
            std::vector<CpuExpJob> cpu_exps;
            std::vector<int> cpu_eids;
            gpu_exps.reserve(n_sel);
            cpu_exps.reserve(n_sel);
            for (int k = 0; k < n_sel; ++k) {
                int eid = sel_ids[k];
                exp_hits[il][eid]++;
                int vsl = exp_vram_slot[il][eid];
                if (vsl >= 0) {
                    stat_vram_hits++;
                    gpu_exps.push_back({&vram_slots[vsl], sel_wts[k]});
                    continue;
                }
                int hsl = exp_host_slot[il][eid];
                if (hsl >= 0) {
                    stat_host_hits++;
                    gpu_exps.push_back({&host_slots[hsl], sel_wts[k]});
                    continue;
                }
                cpu_exps.push_back({eid, sel_wts[k]});
                cpu_eids.push_back(eid);
            }

            // Launch GPU Shared Expert + ALL GPU-resident Routed Experts ASYNCHRONOUSLY!
            vk.begin_chain_gpu();
            const uint32_t sh_ff = (uint32_t)(gcfg.n_ff_exp * gcfg.n_expert_shared);
            vk.record_gemv_op({L.w_sh_gate, X_XN, Y_QALL, 0u, 1.0f});
            vk.record_gemv_op({L.w_sh_up,   X_XN, Y_QABS, 0u, 1.0f});
            uint32_t g_off = sh_ff;
            for (const auto& gj : gpu_exps) {
                VkMat mg{gj.sl->slab_id, gj.sl->off_u32,           (uint32_t)MI, (uint32_t)H, L.gate_gpu_type};
                VkMat mu{gj.sl->slab_id, gj.sl->off_u32 + L.up_u32, (uint32_t)MI, (uint32_t)H, L.up_gpu_type};
                vk.record_gemv_op({mg, X_XN, Y_QALL + g_off, 0u, 1.0f});
                vk.record_gemv_op({mu, X_XN, Y_QABS + g_off, 0u, 1.0f});
                g_off += (uint32_t)MI;
            }
            vk.cmd_compute_barrier();
            record_glm5_op(7u, Y_QALL, Y_QABS, X_SWI, g_off, 0u, 0u, 0u, 0.0f, (g_off + 127u) / 128u);
            vk.cmd_compute_barrier();
            vk.record_gemv_op({L.w_sh_down, X_SWI, Y_SUB, 0u, 1.0f});
            uint32_t d_in_off = sh_ff;
            uint32_t d_out_off = (uint32_t)H;
            for (const auto& gj : gpu_exps) {
                VkMat md{gj.sl->slab_id, gj.sl->off_u32 + L.dn_u32, (uint32_t)H, (uint32_t)MI, L.down_gpu_type};
                vk.record_gemv_op({md, X_SWI + d_in_off, Y_SUB + d_out_off, 0u, gj.w});
                d_in_off += (uint32_t)MI;
                d_out_off += (uint32_t)H;
            }
            vk.cmd_compute_barrier();
            // Accumulate shared expert + all GPU routed experts into X_H
            for (uint32_t slot = 0; slot < (uint32_t)(1 + gpu_exps.size()); ++slot) {
                record_glm5_op(8u, X_H, Y_SUB + slot * (uint32_t)H, (uint32_t)H, 0u, 0u, 0u, 0u, 1.0f, ((uint32_t)H + 127u) / 128u);
                if (slot + 1 < (uint32_t)(1 + gpu_exps.size())) vk.cmd_compute_barrier();
            }
            vk.submit_chain_no_readback();

            // OVERLAPPED CPU AVX-512 Execution of Tier-1B RAM + Tier-2 NVMe Experts while GPU runs!
            if (!cpu_exps.empty()) {
                std::unordered_map<int, const uint8_t*> cold_ptrs;
                prefetch_ram_experts(il, cpu_eids, cold_ptrs);

                VecPrep vp_x;
                vp_x.prepare(xn_cpu.data(), H);
                std::fill(cpu_acc.begin(), cpu_acc.end(), 0.0f);
                const size_t rbg = row_bytes(L.gate_exps.ggml_type, H);
                const size_t rbu = row_bytes(L.up_exps.ggml_type, H);
                const size_t rbd = row_bytes(L.down_exps.ggml_type, MI);
                eval_mids.resize(MI);

                for (const auto& cj : cpu_exps) {
                    const uint8_t* raw = nullptr;
                    auto cit = cold_ptrs.find(cj.eid);
                    if (cit != cold_ptrs.end()) {
                        raw = cit->second;
                    } else {
                        auto rit = ram_cache.find(ExpertKey{il, cj.eid});
                        if (rit != ram_cache.end()) {
                            ram_lru.splice(ram_lru.begin(), ram_lru, rit->second.it);
                            stat_ram_hits++;
                            raw = rit->second.data.raw.data();
                        }
                    }
                    if (!raw) continue;
                    const uint8_t* gp = raw;
                    const uint8_t* up = raw + L.gate_raw_b;
                    const uint8_t* dp = raw + L.gate_raw_b + L.up_raw_b;

                    pool.run([&](int tid, int nt) {
                        int r0 = (tid * MI) / nt, r1 = ((tid + 1) * MI) / nt;
                        for (int r = r0; r < r1; ++r) {
                            float g = 0.0f, u = 0.0f;
                            detail::dot2_glm5_row(gp + (size_t)r * rbg, L.gate_exps.ggml_type,
                                                  up + (size_t)r * rbu, L.up_exps.ggml_type,
                                                  vp_x, false, g, u);
                            eval_mids[r] = detail::glm5_swiglu(g, u);
                        }
                    });
                    VecPrep vp_m;
                    vp_m.prepare(eval_mids.data(), MI);
                    pool.run([&](int tid, int nt) {
                        int r0 = ((tid * H) / nt) & ~1;
                        int r1 = ((tid + 1) == nt) ? H : ((((tid + 1) * H) / nt) & ~1);
                        int r = r0;
                        for (; r + 1 < r1; r += 2) {
                            float d0 = 0.0f, d1 = 0.0f;
                            detail::dot2_glm5_row(dp + (size_t)r * rbd, L.down_exps.ggml_type,
                                                  dp + (size_t)(r + 1) * rbd, L.down_exps.ggml_type,
                                                  vp_m, false, d0, d1);
                            cpu_acc[r]     += cj.w * d0;
                            cpu_acc[r + 1] += cj.w * d1;
                        }
                        if (r < r1) {
                            cpu_acc[r] += cj.w * detail::dot_glm5_row(dp + (size_t)r * rbd, L.down_exps.ggml_type, vp_m, false);
                        }
                    });
                }

                // Wait for GPU MoE chain, then add cpu_acc into X_H
                vk.wait_fence();
                vk.begin_chain_opt_upload(cpu_acc.data(), X_AOUT, H);
                record_glm5_op(8u, X_H, X_AOUT, (uint32_t)H, 4u, 0u, 0u, 0u, 1.0f, ((uint32_t)H + 127u) / 128u);
                vk.submit_chain_no_readback();
                vk.wait_fence();
            } else {
                vk.wait_fence();
            }
        }

        // Final output_norm + LM head
        if (logits_out) {
            vk.begin_chain_gpu();
            record_glm5_op(4u, X_H, X_XN, aux_out_norm, (uint32_t)H, 0u, 1u, 0u, gcfg.rms_eps, 1u);
            vk.cmd_compute_barrier();
            vk.record_gemv_op({lm_head, X_XN, 0u, 0u, 1.0f});
            vk.submit_chain(0u, (size_t)gcfg.n_vocab);
            vk.wait_fence();
            logits_out->resize(gcfg.n_vocab);
            std::memcpy(logits_out->data(), vk.b_io.mapped, (size_t)gcfg.n_vocab * 4);
        }
    }

    // ---- Batched Layer-Major Prefill (MAX_BATCH=32) ----
    bool prefill_layer_major(const int* toks, int n_pf,
                             std::function<bool(int, int)> on_pf,
                             std::vector<float>* last_logits_out) {
        const int H  = gcfg.n_embd;
        const int MI = gcfg.n_ff_exp;
        const int DF = gcfg.n_ff_dense;
        const int NE = gcfg.n_expert;

        for (int pos0 = 0; pos0 < n_pf; pos0 += PREFILL_SUPER_CHUNK) {
            const int P = std::min(PREFILL_SUPER_CHUNK, n_pf - pos0);
            const bool is_last_super = (pos0 + P == n_pf);

            std::vector<float> h_all((size_t)P * H);
            pool.run([&](int tid, int nt) {
                for (int p = tid; p < P; p += nt) load_token_embd(toks[pos0 + p], h_all.data() + (size_t)p * H);
            });

            std::vector<float> xn_all((size_t)P * H);
            std::vector<float> rout_all((size_t)P * NE);
            std::vector<VecPrep> vp_all(P);
            std::vector<float> exp_mid;
            std::vector<VecPrep> vp_mid;

            for (int il = 0; il < gcfg.n_layer; ++il) {
                const auto& L = layers[il];

                // Step A: Run MLA + DSA (and Dense FFN OR Shared Expert + Router) in B<=32 chunks
                for (int c0 = 0; c0 < P; c0 += MAX_BATCH) {
                    const int B = std::min(MAX_BATCH, P - c0);
                    vk.begin_chain_opt_upload(h_all.data() + (size_t)c0 * H, X_H, (size_t)B * H);
                    vk.submit_chain_no_readback();
                    vk.wait_fence();

                    run_mla_dsa_sublayer(il, pos0 + c0, B);

                    if (L.is_dense_ffn) {
                        vk.begin_chain_gpu();
                        if (B == 1) {
                            vk.record_gemv_op({L.w_dense_gate, X_XN, Y_QALL, 0u, 1.0f});
                            vk.record_gemv_op({L.w_dense_up,   X_XN, Y_QABS, 0u, 1.0f});
                        } else {
                            vk.record_gemm_op(L.w_dense_gate, X_XN, Y_QALL, (uint32_t)B, (uint32_t)H, (uint32_t)DF);
                            vk.record_gemm_op(L.w_dense_up,   X_XN, Y_QABS, (uint32_t)B, (uint32_t)H, (uint32_t)DF);
                        }
                        vk.cmd_compute_barrier();
                        const uint32_t bdf = (uint32_t)(B * DF);
                        record_glm5_op(7u, Y_QALL, Y_QABS, X_SWI, bdf, 0u, 0u, 0u, 0.0f, (bdf + 127u) / 128u);
                        vk.cmd_compute_barrier();
                        if (B == 1) vk.record_gemv_op({L.w_dense_down, X_SWI, Y_SUB, 0u, 1.0f});
                        else        vk.record_gemm_op(L.w_dense_down, X_SWI, Y_SUB, (uint32_t)B, (uint32_t)DF, (uint32_t)H);
                        vk.cmd_compute_barrier();
                        const uint32_t bh = (uint32_t)(B * H);
                        record_glm5_op(8u, X_H, Y_SUB, bh, 0u, 0u, 0u, 0u, 1.0f, (bh + 127u) / 128u);
                        vk.submit_chain_x_read(X_H, (size_t)B * H);
                        vk.wait_fence();
                        std::memcpy(h_all.data() + (size_t)c0 * H, vk.b_io.mapped, (size_t)B * H * 4);
                    } else {
                        // Compute router + shared expert on GPU, read back updated h_all, xn_all, rout_all
                        const uint32_t sh_ff = (uint32_t)(gcfg.n_ff_exp * gcfg.n_expert_shared);
                        vk.begin_chain_gpu();
                        if (B == 1) {
                            vk.record_gemv_op({L.w_router,  X_XN, Y_ROUT, 0u, 1.0f});
                            vk.record_gemv_op({L.w_sh_gate, X_XN, Y_QALL, 0u, 1.0f});
                            vk.record_gemv_op({L.w_sh_up,   X_XN, Y_QABS, 0u, 1.0f});
                        } else {
                            vk.record_gemm_op(L.w_router,  X_XN, Y_ROUT, (uint32_t)B, (uint32_t)H, (uint32_t)NE);
                            vk.record_gemm_op(L.w_sh_gate, X_XN, Y_QALL, (uint32_t)B, (uint32_t)H, sh_ff);
                            vk.record_gemm_op(L.w_sh_up,   X_XN, Y_QABS, (uint32_t)B, (uint32_t)H, sh_ff);
                        }
                        vk.cmd_compute_barrier();
                        const uint32_t bsh = (uint32_t)B * sh_ff;
                        record_glm5_op(7u, Y_QALL, Y_QABS, X_SWI, bsh, 0u, 0u, 0u, 0.0f, (bsh + 127u) / 128u);
                        vk.cmd_compute_barrier();
                        if (B == 1) vk.record_gemv_op({L.w_sh_down, X_SWI, Y_SUB, 0u, 1.0f});
                        else        vk.record_gemm_op(L.w_sh_down, X_SWI, Y_SUB, (uint32_t)B, sh_ff, (uint32_t)H);
                        vk.cmd_compute_barrier();
                        const uint32_t bh = (uint32_t)(B * H);
                        record_glm5_op(8u, X_H, Y_SUB, bh, 0u, 0u, 0u, 0u, 1.0f, (bh + 127u) / 128u);
                        vk.submit_chain_four_reads(Y_ROUT, (size_t)B * NE, X_H, (size_t)B * H, 0u, 0u, X_XN, (size_t)B * H);
                        vk.wait_fence();
                        const float* io = (const float*)vk.b_io.mapped;
                        std::memcpy(rout_all.data() + (size_t)c0 * NE, io, (size_t)B * NE * 4);
                        std::memcpy(h_all.data()    + (size_t)c0 * H,  io + (size_t)B * NE, (size_t)B * H * 4);
                        std::memcpy(xn_all.data()   + (size_t)c0 * H,  io + (size_t)B * NE + (size_t)B * H, (size_t)B * H * 4);
                    }
                }

                if (L.is_dense_ffn) {
                    if (on_pf && !on_pf(pos0 + (int)(((long long)(il + 1) * P) / gcfg.n_layer), n_pf)) return false;
                    continue;
                }

                // Step B: Bucket all P tokens by routed expert ID (exact GLM-5 sigmoid noaux_tc)
                std::vector<std::vector<std::pair<int, float>>> buckets(NE);
                for (int p = 0; p < P; ++p) {
                    int n_sel = 0, ids[16]; float wts[16];
                    route_glm5_noaux_tc(gcfg, rout_all.data() + (size_t)p * NE, L.exp_probs_b.data(), n_sel, ids, wts);
                    for (int k = 0; k < n_sel; ++k) {
                        buckets[ids[k]].push_back({p, wts[k]});
                        exp_hits[il][ids[k]]++;
                    }
                }

                // Step C: Execute active experts across Tier-0 VRAM / Tier-1A HostGPU / Tier-1B RAM / Tier-2 NVMe
                bool vp_ready = false;
                const size_t rbg = row_bytes(L.gate_exps.ggml_type, H);
                const size_t rbu = row_bytes(L.up_exps.ggml_type, H);
                const size_t rbd = row_bytes(L.down_exps.ggml_type, MI);

                std::vector<float> tmp_x;
                for (int e0 = 0; e0 < NE; e0 += PREFILL_BLK_EXPS) {
                    int e1 = std::min(NE, e0 + PREFILL_BLK_EXPS);
                    std::vector<int> active, disk_eids;
                    for (int e = e0; e < e1; ++e) {
                        if (buckets[e].empty()) continue;
                        active.push_back(e);
                        if (exp_vram_slot[il][e] < 0 && exp_host_slot[il][e] < 0 &&
                            ram_cache.find(ExpertKey{il, e}) == ram_cache.end()) {
                            disk_eids.push_back(e);
                        }
                    }
                    if (active.empty()) continue;

                    std::unordered_map<int, const uint8_t*> cold_ptrs;
                    if (!disk_eids.empty()) prefetch_ram_experts(il, disk_eids, cold_ptrs);

                    for (int eid : active) {
                        const auto& bk = buckets[eid];
                        const int M = (int)bk.size();
                        const Glm5Slot* gpu_sl = nullptr;
                        if (exp_vram_slot[il][eid] >= 0) {
                            gpu_sl = &vram_slots[exp_vram_slot[il][eid]];
                            stat_vram_hits += (uint64_t)M;
                        } else if (exp_host_slot[il][eid] >= 0) {
                            gpu_sl = &host_slots[exp_host_slot[il][eid]];
                            stat_host_hits += (uint64_t)M;
                        }

                        if (gpu_sl) {
                            // Batched GPU GEMM wave for this GPU/HostGPU expert
                            for (int off_m = 0; off_m < M; off_m += MAX_MOE_WAVE_TOKS) {
                                int bm = std::min(MAX_MOE_WAVE_TOKS, M - off_m);
                                tmp_x.resize((size_t)bm * H);
                                for (int j = 0; j < bm; ++j) {
                                    std::memcpy(tmp_x.data() + (size_t)j * H,
                                                xn_all.data() + (size_t)bk[off_m + j].first * H, (size_t)H * 4);
                                }
                                vk.begin_chain_opt_upload(tmp_x.data(), X_MOE_IN, (size_t)bm * H);
                                VkMat mg{gpu_sl->slab_id, gpu_sl->off_u32,           (uint32_t)MI, (uint32_t)H, L.gate_gpu_type};
                                VkMat mu{gpu_sl->slab_id, gpu_sl->off_u32 + L.up_u32, (uint32_t)MI, (uint32_t)H, L.up_gpu_type};
                                VkMat md{gpu_sl->slab_id, gpu_sl->off_u32 + L.dn_u32, (uint32_t)H, (uint32_t)MI, L.down_gpu_type};
                                if (bm == 1) {
                                    vk.record_gemv_op({mg, X_MOE_IN, Y_MOE_G, 0u, 1.0f});
                                    vk.record_gemv_op({mu, X_MOE_IN, Y_MOE_U, 0u, 1.0f});
                                } else {
                                    vk.record_gemm_op(mg, X_MOE_IN, Y_MOE_G, (uint32_t)bm, (uint32_t)H, (uint32_t)MI);
                                    vk.record_gemm_op(mu, X_MOE_IN, Y_MOE_U, (uint32_t)bm, (uint32_t)H, (uint32_t)MI);
                                }
                                vk.cmd_compute_barrier();
                                uint32_t sn = (uint32_t)(bm * MI);
                                record_glm5_op(7u, Y_MOE_G, Y_MOE_U, X_MOE_SWI, sn, 0u, 0u, 0u, 0.0f, (sn + 127u) / 128u);
                                vk.cmd_compute_barrier();
                                if (bm == 1) vk.record_gemv_op({md, X_MOE_SWI, Y_MOE_OUT, 0u, 1.0f});
                                else         vk.record_gemm_op(md, X_MOE_SWI, Y_MOE_OUT, (uint32_t)bm, (uint32_t)MI, (uint32_t)H);
                                vk.submit_chain(Y_MOE_OUT, (size_t)bm * H);
                                vk.wait_fence();
                                const float* yout = (const float*)vk.b_io.mapped;
                                for (int j = 0; j < bm; ++j) {
                                    float* hb = h_all.data() + (size_t)bk[off_m + j].first * H;
                                    float wt = bk[off_m + j].second;
                                    const float* yp = yout + (size_t)j * H;
                                    for (int i = 0; i < H; ++i) hb[i] += wt * yp[i];
                                }
                            }
                            continue;
                        }

                        // CPU AVX-512 multi-token dot2M execution
                        const uint8_t* raw = nullptr;
                        auto cit = cold_ptrs.find(eid);
                        if (cit != cold_ptrs.end()) {
                            raw = cit->second;
                        } else {
                            auto rit = ram_cache.find(ExpertKey{il, eid});
                            if (rit != ram_cache.end()) {
                                ram_lru.splice(ram_lru.begin(), ram_lru, rit->second.it);
                                stat_ram_hits += (uint64_t)M;
                                raw = rit->second.data.raw.data();
                            }
                        }
                        if (!raw) continue;
                        if (!vp_ready) {
                            pool.run([&](int tid, int nt) {
                                for (int p = tid; p < P; p += nt) vp_all[p].prepare(xn_all.data() + (size_t)p * H, H);
                            });
                            vp_ready = true;
                        }
                        const uint8_t* gp = raw;
                        const uint8_t* up = raw + L.gate_raw_b;
                        const uint8_t* dp = raw + L.gate_raw_b + L.up_raw_b;
                        exp_mid.resize((size_t)M * MI);
                        vp_mid.resize(M);

                        pool.run([&](int tid, int nt) {
                            int r0 = (tid * MI) / nt, r1 = ((tid + 1) * MI) / nt;
                            const VecPrep* mvps[8];
                            float gs[8], us[8];
                            for (int r = r0; r < r1; ++r) {
                                const uint8_t* gr = gp + (size_t)r * rbg;
                                const uint8_t* ur = up + (size_t)r * rbu;
                                for (int m0 = 0; m0 < M; m0 += 8) {
                                    int bm = std::min(8, M - m0);
                                    for (int k = 0; k < bm; ++k) mvps[k] = &vp_all[bk[m0 + k].first];
                                    detail::dot2M_glm5_row(gr, L.gate_exps.ggml_type, ur, L.up_exps.ggml_type, mvps, bm, gs, us);
                                    for (int k = 0; k < bm; ++k) exp_mid[(size_t)(m0 + k) * MI + r] = detail::glm5_swiglu(gs[k], us[k]);
                                }
                            }
                        });
                        pool.run([&](int tid, int nt) {
                            for (int m = tid; m < M; m += nt) vp_mid[m].prepare(exp_mid.data() + (size_t)m * MI, MI);
                        });
                        pool.run([&](int tid, int nt) {
                            int r0 = ((tid * H) / nt) & ~1;
                            int r1 = ((tid + 1) == nt) ? H : ((((tid + 1) * H) / nt) & ~1);
                            const VecPrep* mvps[8];
                            float d0s[8], d1s[8];
                            int r = r0;
                            for (; r + 1 < r1; r += 2) {
                                const uint8_t* dp0 = dp + (size_t)r * rbd;
                                const uint8_t* dp1 = dp + (size_t)(r + 1) * rbd;
                                for (int m0 = 0; m0 < M; m0 += 8) {
                                    int bm = std::min(8, M - m0);
                                    for (int k = 0; k < bm; ++k) mvps[k] = &vp_mid[m0 + k];
                                    detail::dot2M_glm5_row(dp0, L.down_exps.ggml_type, dp1, L.down_exps.ggml_type, mvps, bm, d0s, d1s);
                                    for (int k = 0; k < bm; ++k) {
                                        float* hb = h_all.data() + (size_t)bk[m0 + k].first * H;
                                        float wt = bk[m0 + k].second;
                                        hb[r]     += wt * d0s[k];
                                        hb[r + 1] += wt * d1s[k];
                                    }
                                }
                            }
                            if (r < r1) {
                                const uint8_t* drp = dp + (size_t)r * rbd;
                                for (int m = 0; m < M; ++m) {
                                    h_all[(size_t)bk[m].first * H + r] += bk[m].second * detail::dot_glm5_row(drp, L.down_exps.ggml_type, vp_mid[m], false);
                                }
                            }
                        });
                    }
                }

                if (on_pf && !on_pf(pos0 + (int)(((long long)(il + 1) * P) / gcfg.n_layer), n_pf)) return false;
            }

            if (is_last_super && last_logits_out) {
                vk.begin_chain_opt_upload(h_all.data() + (size_t)(P - 1) * H, X_H, H);
                record_glm5_op(4u, X_H, X_XN, aux_out_norm, (uint32_t)H, 0u, 1u, 0u, gcfg.rms_eps, 1u);
                vk.cmd_compute_barrier();
                vk.record_gemv_op({lm_head, X_XN, 0u, 0u, 1.0f});
                vk.submit_chain(0u, (size_t)gcfg.n_vocab);
                vk.wait_fence();
                last_logits_out->resize(gcfg.n_vocab);
                std::memcpy(last_logits_out->data(), vk.b_io.mapped, (size_t)gcfg.n_vocab * 4);
            }
        }
        return true;
    }

    void refresh_adaptive_vram(int max_swaps = 256) {
        if (vram_slots.empty() && host_slots.empty()) return;
        struct Cand { uint32_t hits; int il; int eid; };
        std::vector<Cand> cands;
        for (int il = gcfg.leading_dense; il < gcfg.n_layer; ++il) {
            for (int e = 0; e < gcfg.n_expert; ++e) {
                if (exp_hits[il][e] >= 2 && exp_vram_slot[il][e] < 0) {
                    if (ram_cache.find(ExpertKey{il, e}) != ram_cache.end() || exp_host_slot[il][e] >= 0)
                        cands.push_back({exp_hits[il][e], il, e});
                }
            }
        }
        if (cands.empty()) return;
        int n_sort = std::min((int)cands.size(), max_swaps + 1024);
        std::partial_sort(cands.begin(), cands.begin() + n_sort, cands.end(),
                          [](const Cand& a, const Cand& b) { return a.hits > b.hits; });

        int ci = 0;
        if ((int)vram_slots.size() > vram_protected_cnt) {
            int adapt_n = (int)vram_slots.size() - vram_protected_cnt;
            int n_take = std::min((int)cands.size(), std::min(max_swaps, adapt_n));
            std::vector<std::tuple<int, int, int>> vjobs;
            std::vector<uint8_t> claimed(vram_slots.size(), 0);
            for (; ci < n_take; ++ci) {
                int slot_i = -1;
                for (int tries = 0; tries < adapt_n; ++tries) {
                    int s = vram_protected_cnt + ((vram_clock_hand - vram_protected_cnt) % adapt_n);
                    vram_clock_hand = vram_protected_cnt + ((s - vram_protected_cnt + 1) % adapt_n);
                    if (claimed[s]) continue;
                    const auto& sl = vram_slots[s];
                    if (sl.owner_layer >= 0 && exp_hits[sl.owner_layer][sl.owner_eid] >= cands[ci].hits) continue;
                    slot_i = s;
                    break;
                }
                if (slot_i < 0) continue;
                claimed[slot_i] = 1;
                vjobs.emplace_back(cands[ci].il, cands[ci].eid, slot_i);
            }
            batch_upload_to_vram(vjobs);
        }

        if (!host_slots.empty()) {
            std::vector<std::tuple<int, int, int>> hjobs;
            int evicts = 0;
            for (int i = ci; i < n_sort && evicts < 256; ++i) {
                int il = cands[i].il, e = cands[i].eid;
                if (exp_vram_slot[il][e] >= 0 || exp_host_slot[il][e] >= 0) continue;
                if (ram_cache.find(ExpertKey{il, e}) == ram_cache.end()) continue;
                int hs = host_clock_hand;
                host_clock_hand = (host_clock_hand + 1) % (int)host_slots.size();
                if (host_slots[hs].owner_layer >= 0 &&
                    exp_hits[host_slots[hs].owner_layer][host_slots[hs].owner_eid] >= cands[i].hits) continue;
                hjobs.emplace_back(il, e, hs);
                evicts++;
            }
            batch_promote_to_host(hjobs);
        }
    }

    int sample_token(const std::vector<float>& logits, std::mt19937_64& rng) const {
        return orochi::tiered::sample_token_clean(logits, samp_temp, samp_top_k, samp_top_p, gcfg.eos_id, rng);
    }

    std::string generate_stream(const std::string& fprompt, int max_tok,
                                std::function<bool(const std::string&, int, double)> on_piece,
                                std::function<bool(int, int)> on_pf,
                                double& pf_tps, double& dec_tps,
                                int& gtok, int* ptok = nullptr,
                                bool* hit_eos = nullptr) {
        auto ids = shards.tok.encode(fprompt);
        if (ids.empty()) ids.push_back(gcfg.bos_id);
        if ((int)ids.size() >= max_ctx_limit - 8) {
            ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (max_ctx_limit - 16)));
        }
        const int n_pf = (int)ids.size();
        if (ptok) *ptok = n_pf;
        if (hit_eos) *hit_eos = false;

        reset_state();
        stat_vram_hits = stat_host_hits = stat_ram_hits = stat_nvme_reads = 0;
        auto t_pf0 = std::chrono::steady_clock::now();
        std::vector<float> logits;

        if (on_pf && !on_pf(0, n_pf)) return "";
        if (!prefill_layer_major(ids.data(), n_pf, on_pf, &logits)) return "";
        double pf_sec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
        pf_tps = (double)n_pf / pf_sec;

        refresh_adaptive_vram(256);

        std::mt19937_64 rng(0x474C4D35373434ULL ^ (uint64_t)n_pf);
        std::string full_out;
        int gen_tok = 0;
        int pos = n_pf;
        auto t_dec0 = std::chrono::steady_clock::now();
        int next_id = sample_token(logits, rng);

        while (gen_tok < max_tok && pos < max_ctx_limit - 1) {
            if (is_stop_tok(next_id)) {
                if (hit_eos) *hit_eos = true;
                break;
            }
            std::string piece = shards.tok.decode_token(next_id);
            full_out += piece;
            gen_tok++;
            double dsec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count());
            double live_tps = (gen_tok > 1) ? ((double)(gen_tok - 1) / dsec) : 0.0;
            if (on_piece && !on_piece(piece, gen_tok, live_tps)) break;
            if (gen_tok >= max_tok || pos >= max_ctx_limit - 1) break;

            forward_one(next_id, pos, &logits);
            pos++;
            next_id = sample_token(logits, rng);
        }
        double dec_sec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count());
        dec_tps = (gen_tok > 1) ? ((double)(gen_tok - 1) / dec_sec) : (double)gen_tok / dec_sec;
        gtok = gen_tok;

        uint64_t tot_e = stat_vram_hits + stat_host_hits + stat_ram_hits + stat_nvme_reads;
        std::printf("[GLM5 DONE] pf=%d tok (%.1f tok/s, %.2fs) | dec=%d tok (%.2f tok/s) | Tier0=%.1f%% Host=%.1f%% RAM=%.1f%% NVMe=%llu | VRAM=%.2f GiB | VmRSS=%.2f GiB\n",
                    n_pf, pf_tps, pf_sec, gen_tok, dec_tps,
                    tot_e ? 100.0 * (double)stat_vram_hits / tot_e : 0.0,
                    tot_e ? 100.0 * (double)stat_host_hits / tot_e : 0.0,
                    tot_e ? 100.0 * (double)stat_ram_hits / tot_e : 0.0,
                    (unsigned long long)stat_nvme_reads, vram_gib(), orochi::tiered::current_rss_gib());
        std::fflush(stdout);
        if (gen_tok >= 16) refresh_adaptive_vram(128);
        return full_out;
    }

    // Real hardware kernel selftest on loaded GLM-5 tensors
    bool run_kernel_selftest() {
        std::printf("[GLM5 SELFTEST] Verifying GPU GEMV/GEMM & CPU SIMD math on real GLM-5 tensors...\n");
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        bool all_ok = true;

        auto test_mat = [&](const char* label, const VkMat& mat, const TensorLoc& loc, int test_N, int K) {
            std::vector<float> x(K);
            for (int i = 0; i < K; ++i) x[i] = dist(rng);
            size_t rb = row_bytes(loc.ggml_type, K);
            std::vector<uint8_t> raw((size_t)test_N * rb);
            shards.read_tensor_slice(loc, raw.data(), 0, raw.size());

            std::vector<float> ref(test_N, 0.0f), row_f(K);
            for (int r = 0; r < test_N; ++r) {
                dequant_row(raw.data() + (size_t)r * rb, loc.ggml_type, K, row_f.data());
                double s = 0.0;
                for (int c = 0; c < K; ++c) s += (double)row_f[c] * (double)x[c];
                ref[r] = (float)s;
            }

            VkMat sub = mat; sub.N = (uint32_t)test_N;
            std::vector<float> y_gv(test_N, 0.0f);
            vk.gemv(sub, x.data(), y_gv.data(), 1.0f);

            VecPrep vp; vp.prepare(x.data(), K);
            std::vector<float> y_cpu(test_N, 0.0f);
            for (int r = 0; r < test_N; ++r) {
                y_cpu[r] = detail::dot_glm5_row(raw.data() + (size_t)r * rb, loc.ggml_type, vp, false);
            }

            auto rel_err = [&](const std::vector<float>& y) {
                double num = 0.0, den = 1e-12;
                for (int r = 0; r < test_N; ++r) {
                    double d = (double)y[r] - (double)ref[r];
                    num += d * d; den += (double)ref[r] * (double)ref[r];
                }
                return std::sqrt(num / den);
            };
            double egv = rel_err(y_gv), ecpu = rel_err(y_cpu);
            double tol = detail::is_native_gpu_quant(loc.ggml_type) ? 1e-3 : 1e-2;
            bool ok = (egv < tol) && (ecpu < 1e-3);
            std::printf("  %-20s (type=%2u->%2u, N=%3d, K=%4d): GPU_GEMV=%.2e CPU_RAW=%.2e -> %s\n",
                        label, loc.ggml_type, mat.ggml_type, test_N, K, egv, ecpu, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        };

        if (shards.tensors.count("output.weight"))
            test_mat("output.weight", lm_head, shards.tensors.at("output.weight"), 64, gcfg.n_embd);
        test_mat("blk.0.attn_q_a", layers[0].w_q_a, shards.tensors.at("blk.0.attn_q_a.weight"), 64, gcfg.n_embd);
        test_mat("blk.0.attn_k_b", layers[0].w_k_b, shards.tensors.at("blk.0.attn_k_b.weight"), 64, gcfg.qk_nope_dim);
        if (gcfg.n_layer > gcfg.leading_dense) {
            int ml = gcfg.leading_dense;
            std::string p = "blk." + std::to_string(ml) + ".";
            test_mat("moe.router", layers[ml].w_router, shards.tensors.at(p + "ffn_gate_inp.weight"), 64, gcfg.n_embd);
        }
        std::printf("[GLM5 SELFTEST] Result: %s\n", all_ok ? "ALL PASSED" : "FAILED");
        std::fflush(stdout);
        return all_ok;
    }
};

} // namespace orochi::glm5
