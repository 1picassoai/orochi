#pragma once
// tiered_ling3_engine.hpp — Pure Vulkan 1.2 + AVX-512 4-Tier Engine for Ling-3.0-Flash (bailingmoe3)
// Zero CUDA · Zero Python · Exact 35 KDA + 7 Gated MLA + 2 Dense + 40 MoE (512E top-8 noaux_tc)
// Native Q4_K / Q6_K / Q5_0(->BF16) · Clamped SwiGLU on layers 34..41 · Strict Co-Residency VRAM Budget
#include "cpu_pool.hpp"
#include "gguf_shards.hpp"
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

namespace orochi::ling3 {

using namespace orochi::dsv41;
using orochi::tiered::ExpertKey;
using orochi::tiered::ExpertKeyHash;

namespace detail {

// Fast zero-malloc Q4_K row dot product (identical binary layout in raw GGUF & GPU-packed slabs!)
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

// Fast zero-malloc Q6_K row dot product supporting BOTH raw (210B/blk) and GPU-packed (212B/blk)!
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

static inline float dot_ling_row(const uint8_t* src, uint32_t t, const VecPrep& vp, bool gpu_packed) {
    if (t == GGML_Q4_K) return dot_q4_k_fast(src, vp.x, vp.K);
    if (t == GGML_Q6_K) return dot_q6_k_fast(src, vp.x, vp.K, gpu_packed);
    return gpu_packed ? dot_gpu_packed_row(src, t, vp) : dot_row_quant(src, t, vp);
}

static inline void dot2_ling_row(const uint8_t* s0, uint32_t t0, const uint8_t* s1, uint32_t t1,
                                 const VecPrep& vp, bool gpu_packed, float& out0, float& out1) {
    if (t0 == GGML_Q4_K || t0 == GGML_Q6_K || t1 == GGML_Q4_K || t1 == GGML_Q6_K) {
        out0 = dot_ling_row(s0, t0, vp, gpu_packed);
        out1 = dot_ling_row(s1, t1, vp, gpu_packed);
        return;
    }
    if (gpu_packed) dot2_gpu_packed_row(s0, t0, s1, t1, vp, out0, out1);
    else            dot2_row_quant(s0, t0, s1, t1, vp, out0, out1);
}

// Multi-token Q4_K row dot product (reads Q4_K weight row ONCE for up to 8 tokens!)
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

// Multi-token Q6_K row dot product (dequantizes 256-weight block ONCE for up to 8 tokens!)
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

static inline void dot2M_ling_row(const uint8_t* s0, uint32_t t0, const uint8_t* s1, uint32_t t1,
                                  const VecPrep* const* vps, int M, float* out0, float* out1) {
    if (M <= 0) return;
    if (M == 1) { dot2_ling_row(s0, t0, s1, t1, *vps[0], false, out0[0], out1[0]); return; }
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

static inline float ling_swiglu(float g, float u, float clamp_lim) {
    float s = g / (1.0f + std::exp(-g));
    if (clamp_lim > 1e-6f) {
        if (s > clamp_lim) s = clamp_lim;
        if (u > clamp_lim) u = clamp_lim;
        else if (u < -clamp_lim) u = -clamp_lim;
    }
    return s * u;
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

struct Ling3Config {
    int n_layer = 42;
    int leading_dense = 2;
    int n_embd = 2560;
    int n_ff_dense = 6144;
    int n_ff_exp = 768;
    int n_ff_shexp = 768;
    int n_head = 32;
    int kda_head_dim = 128;
    int d_conv = 4;
    float kda_lower_bound = -5.0f;

    int kv_lora_rank = 512;
    int q_lora_rank = 0;
    int qk_head_dim = 192;
    int qk_rope_dim = 64;
    int qk_nope_dim = 128;
    int v_head_dim = 128;
    float rope_freq_base = 6000000.0f;
    float rms_eps = 1e-6f;

    int n_expert = 512;
    int n_expert_used = 8;
    int n_group = 8;
    int topk_group = 4;
    float routed_scaling_factor = 2.5f;
    bool norm_topk_prob = true;
    int n_vocab = 157184;
    int bos_id = 156891;
    int eos_id = 156895; // <|role_end|>
    int pad_id = 156892; // <|endoftext|>

    std::vector<int> head_count_kv;
    std::vector<float> swiglu_clamp_exp;
    std::vector<float> swiglu_clamp_shexp;
};

struct Ling3Layer {
    bool is_mla = false;
    bool is_dense_ffn = false;
    int kda_idx = -1;
    int mla_idx = -1;

    float clamp_exp = 0.0f;
    float clamp_shexp = 0.0f;

    // Aux offsets in b_aux (float indices)
    uint32_t aux_attn_norm = 0;
    uint32_t aux_ffn_norm = 0;
    uint32_t aux_conv_q = 0;     // [4096 * 4]
    uint32_t aux_conv_k = 0;     // [4096 * 4]
    uint32_t aux_conv_v = 0;     // [4096 * 4]
    uint32_t aux_kda_pack = 0;   // [ssm_a(32) | dt_bias(4096) | ssm_norm(128) | lb(1)]
    uint32_t aux_mla_pack = 0;   // [kv_a_norm(512) | rope_theta(1)]

    // KV/State offsets in b_kv (u32 indices)
    uint32_t kv_kda_state = 0;   // [32 * 128 * 128]
    uint32_t kv_kda_conv_q = 0;  // [4096 * 4]
    uint32_t kv_kda_conv_k = 0;  // [4096 * 4]
    uint32_t kv_kda_conv_v = 0;  // [4096 * 4]
    uint32_t kv_mla_base = 0;    // [max_ctx * 288] (FP16 c_kv[512] + k_pe[64])

    // KDA dense matrices on GPU
    VkMat w_q, w_k, w_v, w_o;
    VkMat w_ssm_f, w_ssm_g, w_ssm_beta;

    // Gated MLA dense matrices on GPU
    VkMat w_mla_q;               // [6144, 2560]
    VkMat w_kv_a_mqa;            // [576, 2560]
    VkMat w_k_b;                 // [32 * 512, 128] BF16 (per-head stride = 32768 u32)
    VkMat w_v_b;                 // [32 * 128, 512] native Q4_K (or BF16)
    VkMat w_attn_gate;           // [32, 2560]
    uint32_t kb_head_u32 = 0;
    uint32_t vb_head_u32 = 0;

    // Dense FFN (layers 0..1)
    VkMat w_dense_gate, w_dense_up, w_dense_down;

    // MoE layers (layers 2..41)
    VkMat w_router;              // [512, 2560] F32 (bit-exact routing!)
    std::vector<float> exp_probs_b; // [512] F32 on CPU
    VkMat w_sh_gate, w_sh_up, w_sh_down;

    // Routed MoE tensor locations on NVMe (per-layer exact byte geometry -> mixed Q4_K/Q6_K safe!)
    TensorLoc gate_exps, up_exps, down_exps;
    size_t gate_raw_b = 0, up_raw_b = 0, down_raw_b = 0, raw_b = 0;
    size_t gate_gpu_b = 0, up_gpu_b = 0, down_gpu_b = 0, gpu_b = 0;
    uint32_t up_u32 = 0, dn_u32 = 0;
};

struct Ling3RamExpert {
    std::vector<uint8_t> raw; // contiguous [gate_raw | up_raw | down_raw]
};

struct Ling3Slot {
    int slab_id = -1;
    uint32_t off_u32 = 0;
    uint64_t off_bytes = 0;
    int owner_layer = -1;
    int owner_eid = -1;
};

class TieredLing3Engine {
public:
    static constexpr int MAX_BATCH = 64;
    static constexpr int PREFILL_SUPER_CHUNK = 2048;
    static constexpr int PREFILL_BLK_EXPS = 32;
    static constexpr int MAX_MOE_WAVE_TOKS = 512;

    // Non-overlapping b_x / b_y regions (b_x and b_y are 4,194,304 floats = 16 MB each)
    static constexpr uint32_t X_H     = 0u;        // [64, 2560] = 163,840
    static constexpr uint32_t X_XN    = 262144u;   // [64, 2560] = 163,840
    static constexpr uint32_t X_QKV   = 524288u;   // KDA: [3*64, 4096] = 786,432 | MLA qnope: [32,64,128] = 262,144
    static constexpr uint32_t X_OLAT  = 786432u;   // MLA olat: [32, 64, 512] = 1,048,576 (disjoint from X_QNOPE!)
    static constexpr uint32_t X_AOUT  = 2097152u;  // [64, 4096] = 262,144
    static constexpr uint32_t X_SWI   = 2621440u;  // Dense [64,6144]=393,216 or MoE decode [9,768]=6,912

    static constexpr uint32_t Y_PROJ  = 0u;        // KDA q,k,v [3*64,4096]=786,432 | MLA q_all [64,6144]=393,216 | Dense gate
    static constexpr uint32_t Y_AUX1  = 1048576u;  // KDA f,g,beta [526,336] | MLA q_abs [32,64,512]=1,048,576 | Dense up
    static constexpr uint32_t Y_AUX2  = 2097152u;  // MLA kv_a [64,576]=36,864 | Decode MoE up
    static constexpr uint32_t Y_GATE  = 2162688u;  // MLA gate [64,32]=2,048
    static constexpr uint32_t Y_QPE   = 2228224u;  // MLA q_pe [32,64,64]=131,072
    static constexpr uint32_t Y_OV    = 2359296u;  // MLA o_v  [32,64,128]=262,144
    static constexpr uint32_t Y_ROUT  = 2621440u;  // Router [64,512]=32,768
    static constexpr uint32_t Y_SUB   = 2883584u;  // Sublayer out [64,2560]=163,840 or decode [9,2560]=23,040

    // Dedicated b_x / b_y layout for batched MoE prefill waves (up to 512 token-slots/submit!)
    static constexpr uint32_t X_MOE_IN  = 0u;        // [512, 2560] = 1,310,720
    static constexpr uint32_t X_MOE_SWI = 1572864u;  // [512, 768]  = 393,216
    static constexpr uint32_t Y_MOE_G   = 0u;        // [512, 768]  = 393,216
    static constexpr uint32_t Y_MOE_U   = 524288u;   // [512, 768]  = 393,216
    static constexpr uint32_t Y_MOE_OUT = 1048576u;  // [512, 2560] = 1,310,720

    GgufShardSet shards;
    Ling3Config lcfg;
    VkDsv41Backend vk;
    CpuPool pool;

    std::vector<Ling3Layer> layers;
    TensorLoc tok_embd_loc;
    VkMat lm_head;
    uint32_t aux_out_norm = 0;
    uint32_t kv_kda_total_bytes = 0;
    int max_ctx_limit = 16384;
    int n_kda = 0, n_mla = 0;
    int eos_id1 = 156895; // <|role_end|>
    int eos_id2 = 156892; // <|endoftext|>
    bool in_boot_probe = false;

    // Max expert byte geometry across MoE layers (slot stride)
    size_t exp_raw_bytes = 0;
    size_t exp_gpu_bytes = 0;
    size_t max_gate_raw_b = 0, max_up_raw_b = 0, max_down_raw_b = 0;

    // Reusable decode scratch
    std::vector<float> eval_mids;
    std::vector<VecPrep> eval_vms;
    std::vector<std::vector<uint8_t>> cold_scratch;

    // Tier-0 VRAM + Tier-1 Zero-Copy HostGPU expert slots
    std::vector<Ling3Slot> vram_slots;
    std::vector<Ling3Slot> host_slots;
    std::vector<int> scratch_slots;
    int vram_protected_cnt = 0;
    int vram_clock_hand = 0;
    int host_clock_hand = 0;
    std::vector<std::vector<int>> exp_vram_slot;
    std::vector<std::vector<int>> exp_host_slot;
    std::vector<std::vector<uint32_t>> exp_hits;

    // Tier-1 CPU Raw RAM LRU Cache (strictly bounded, ZERO duplication with VRAM/HostGPU!)
    size_t ram_cap_bytes = (size_t)76ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t ram_used_bytes = 0;
    size_t ram_evict_cnt = 0;
    std::list<ExpertKey> ram_lru;
    struct RamEntry { Ling3RamExpert data; std::list<ExpertKey>::iterator it; };
    std::unordered_map<ExpertKey, RamEntry, ExpertKeyHash> ram_cache;

    // Clean sampler settings (temp=0.2, top_p=0.95, top_k=20; ZERO repeat/N-gram hacks)
    float samp_temp = 0.2f;
    float samp_top_p = 0.95f;
    int   samp_top_k = 20;

    // Runtime stats
    uint64_t stat_vram_hits = 0, stat_host_hits = 0, stat_ram_hits = 0, stat_nvme_reads = 0;

    double vram_gib() const {
        return (double)vk.allocated_vram_bytes / (1024.0 * 1024.0 * 1024.0);
    }

    int max_ctx() const {
        return max_ctx_limit;
    }

    void record_ling3_op(uint32_t op, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
                         uint32_t p4, uint32_t p5, uint32_t p6, float f0,
                         uint32_t gx, uint32_t gy = 1u, uint32_t gz = 1u) {
        vk.record_qwen35_op(op, p0, p1, p2, p3, p4, p5, p6, f0, gx, gy, gz);
    }

    static bool parse_ling3_meta(const std::string& shard0_path, Ling3Config& cfg) {
        FILE* fp = std::fopen(shard0_path.c_str(), "rb");
        if (!fp) return false;
        char magic[4]; uint32_t ver = 0; uint64_t n_tens = 0, n_kv = 0;
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) { std::fclose(fp); return false; }
        bool io_ok = true;
        auto rd_exact = [&](void* dst, size_t sz, size_t cnt) {
            if (cnt > 0 && std::fread(dst, sz, cnt, fp) != cnt) io_ok = false;
        };
        rd_exact(&ver, 4, 1);
        rd_exact(&n_tens, 8, 1);
        rd_exact(&n_kv, 8, 1);
        if (!io_ok) { std::fclose(fp); return false; }

        auto rd_str = [&]() -> std::string {
            uint64_t n = 0; rd_exact(&n, 8, 1);
            std::string s((size_t)n, '\0');
            if (n > 0) rd_exact(&s[0], 1, (size_t)n);
            return s;
        };
        auto scalar_sz = [](uint32_t t) -> size_t {
            switch (t) {
                case 0: case 1: case 7: return 1;
                case 2: case 3: return 2;
                case 4: case 5: case 6: return 4;
                case 10: case 11: case 12: return 8;
                default: return 0;
            }
        };
        std::function<void(uint32_t)> skip_val = [&](uint32_t t) {
            size_t sz = scalar_sz(t);
            if (sz > 0) { orochi::os_io::fseek64(fp, (int64_t)sz, SEEK_CUR); return; }
            if (t == 8) { uint64_t n = 0; rd_exact(&n, 8, 1); orochi::os_io::fseek64(fp, (int64_t)n, SEEK_CUR); return; }
            if (t == 9) {
                uint32_t et = 0; uint64_t ln = 0;
                rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                size_t esz = scalar_sz(et);
                if (esz > 0) orochi::os_io::fseek64(fp, (int64_t)(ln * esz), SEEK_CUR);
                else for (uint64_t i = 0; i < ln; ++i) skip_val(et);
            }
        };
        auto rd_u64_any = [&](uint32_t t) -> uint64_t {
            if (t == 4) { uint32_t v = 0; rd_exact(&v, 4, 1); return v; }
            if (t == 5) { int32_t v = 0; rd_exact(&v, 4, 1); return (uint64_t)v; }
            if (t == 10) { uint64_t v = 0; rd_exact(&v, 8, 1); return v; }
            if (t == 11) { int64_t v = 0; rd_exact(&v, 8, 1); return (uint64_t)v; }
            if (t == 7) { uint8_t v = 0; rd_exact(&v, 1, 1); return v; }
            if (t == 2) { uint16_t v = 0; rd_exact(&v, 2, 1); return v; }
            if (t == 0) { uint8_t v = 0; rd_exact(&v, 1, 1); return v; }
            skip_val(t); return 0;
        };
        auto rd_f32_any = [&](uint32_t t) -> float {
            if (t == 6) { float v = 0; rd_exact(&v, 4, 1); return v; }
            if (t == 12) { double v = 0; rd_exact(&v, 8, 1); return (float)v; }
            return (float)rd_u64_any(t);
        };

        for (uint64_t i = 0; i < n_kv && io_ok; ++i) {
            std::string k = rd_str();
            uint32_t vt = 0; rd_exact(&vt, 4, 1);
            if      (k == "bailingmoe3.block_count")                         cfg.n_layer = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.leading_dense_block_count")           cfg.leading_dense = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.embedding_length")                    cfg.n_embd = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.feed_forward_length")                 cfg.n_ff_dense = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.expert_feed_forward_length")          cfg.n_ff_exp = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.expert_shared_feed_forward_length")   cfg.n_ff_shexp = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.attention.head_count")                cfg.n_head = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.kda.head_dim")                        cfg.kda_head_dim = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.ssm.conv_kernel")                     cfg.d_conv = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.kda.gate_lower_bound")                cfg.kda_lower_bound = rd_f32_any(vt);
            else if (k == "bailingmoe3.attention.kv_lora_rank")              cfg.kv_lora_rank = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.attention.q_lora_rank")               cfg.q_lora_rank = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.attention.key_length_mla")            cfg.qk_head_dim = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.attention.value_length_mla")          cfg.v_head_dim = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.rope.dimension_count")                cfg.qk_rope_dim = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.rope.freq_base")                      cfg.rope_freq_base = rd_f32_any(vt);
            else if (k == "bailingmoe3.attention.layer_norm_rms_epsilon")    cfg.rms_eps = rd_f32_any(vt);
            else if (k == "bailingmoe3.expert_count")                        cfg.n_expert = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.expert_used_count")                   cfg.n_expert_used = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.expert_group_count")                  cfg.n_group = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.expert_group_used_count")             cfg.topk_group = (int)rd_u64_any(vt);
            else if (k == "bailingmoe3.expert_weights_scale")                cfg.routed_scaling_factor = rd_f32_any(vt);
            else if (k == "bailingmoe3.expert_weights_norm")                 cfg.norm_topk_prob = (rd_u64_any(vt) != 0);
            else if (k == "bailingmoe3.vocab_size")                          cfg.n_vocab = (int)rd_u64_any(vt);
            else if (k == "tokenizer.ggml.bos_token_id")                     cfg.bos_id = (int)rd_u64_any(vt);
            else if (k == "tokenizer.ggml.eos_token_id")                     cfg.eos_id = (int)rd_u64_any(vt);
            else if (k == "tokenizer.ggml.padding_token_id")                 cfg.pad_id = (int)rd_u64_any(vt);
            else if (vt == 9 && k == "bailingmoe3.attention.head_count_kv") {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                cfg.head_count_kv.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) cfg.head_count_kv[(size_t)j] = (int)rd_u64_any(et);
            } else if (vt == 9 && (k == "bailingmoe3.swiglu_clamp_exp" || k == "bailingmoe3.swiglu_clamp_shexp")) {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                auto& dst = (k == "bailingmoe3.swiglu_clamp_exp") ? cfg.swiglu_clamp_exp : cfg.swiglu_clamp_shexp;
                dst.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) dst[(size_t)j] = rd_f32_any(et);
            } else {
                skip_val(vt);
            }
        }
        std::fclose(fp);
        cfg.qk_nope_dim = cfg.qk_head_dim - cfg.qk_rope_dim;
        return io_ok;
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
              const unsigned char* ling3_spv, unsigned int ling3_len,
              int n_threads = 0,
              int max_ctx = 16384) {
        auto t0 = std::chrono::steady_clock::now();
        orochi::tiered::apply_ram_cap_mallopt();
        if (!shards.load(model_path, "none") || shards.shard_paths.empty()) {
            std::fprintf(stderr, "[LING3 ERR] Failed loading GGUF shards from %s\n", model_path.c_str());
            return false;
        }
        if (!parse_ling3_meta(shards.shard_paths[0], lcfg)) {
            std::fprintf(stderr, "[LING3 ERR] Failed parsing bailingmoe3 metadata from %s\n", shards.shard_paths[0].c_str());
            return false;
        }
        if ((int)shards.tok.vocab.size() > 0) lcfg.n_vocab = (int)shards.tok.vocab.size();

        // Count actual decoder blocks present (handles both stripped-MTP and embedded-MTP GGUFs safely!)
        int actual_layers = 0;
        while (shards.tensors.count("blk." + std::to_string(actual_layers) + ".attn_norm.weight") &&
               !shards.tensors.count("blk." + std::to_string(actual_layers) + ".eh_proj.weight")) {
            actual_layers++;
        }
        if (actual_layers <= 0) {
            std::fprintf(stderr, "[LING3 ERR] No decoder layers found in GGUF\n");
            return false;
        }
        lcfg.n_layer = actual_layers;

        // Ensure Bailing V3 special tokens are registered for exact tokenization
        for (const char* sp : {"<role>", "</role>", "<|role_end|>", "<|endoftext|>", "<|startoftext|>",
                               "<think>", "</think>", "<tool_call>", "</tool_call>",
                               "<tool_response>", "</tool_response>", "<arg_key>", "</arg_key>",
                               "<arg_value>", "</arg_value>"}) {
            auto it = shards.tok.token_to_id.find(sp);
            if (it != shards.tok.token_to_id.end()) shards.tok.special_to_id[sp] = it->second;
        }
        eos_id1 = lcfg.eos_id;
        eos_id2 = lcfg.pad_id;
        if (auto it = shards.tok.token_to_id.find("<|role_end|>"); it != shards.tok.token_to_id.end()) eos_id1 = it->second;
        if (auto it = shards.tok.token_to_id.find("<|endoftext|>"); it != shards.tok.token_to_id.end()) eos_id2 = it->second;

        // Fallback SwiGLU clamps if absent from GGUF metadata
        if ((int)lcfg.swiglu_clamp_exp.size() < lcfg.n_layer) {
            lcfg.swiglu_clamp_exp.assign(lcfg.n_layer, 0.0f);
            for (int il = 35; il < lcfg.n_layer; ++il) lcfg.swiglu_clamp_exp[il] = 4.0f;
        }
        if ((int)lcfg.swiglu_clamp_shexp.size() < lcfg.n_layer) {
            lcfg.swiglu_clamp_shexp.assign(lcfg.n_layer, 0.0f);
            for (int il = 34; il < std::min(40, lcfg.n_layer); ++il) lcfg.swiglu_clamp_shexp[il] = 5.0f;
            for (int il = 40; il < lcfg.n_layer; ++il) lcfg.swiglu_clamp_shexp[il] = 7.0f;
        }

        max_ctx = std::max(512, max_ctx);
        max_ctx_limit = max_ctx;

        // RAM cap: default 76 GiB (clamped to 70% of host RAM on smaller machines), overridable by OROCHI_RAM_CAP_MB
        ram_cap_bytes = (size_t)76ULL * 1024ULL * 1024ULL * 1024ULL;
        uint64_t host_ram = detail::host_total_ram_bytes();
        if (host_ram > 0) {
            uint64_t safe_default = (host_ram * 70ULL) / 100ULL;
            if (ram_cap_bytes > safe_default) ram_cap_bytes = (size_t)safe_default;
        }
        if (const char* rc = std::getenv("OROCHI_RAM_CAP_MB")) {
            ram_cap_bytes = (size_t)std::max(1024, std::atoi(rc)) * 1024ULL * 1024ULL;
        }
        const size_t proc_headroom = 3072ULL * 1024ULL * 1024ULL;
        if (ram_cap_bytes > proc_headroom + (4ULL << 30)) ram_cap_bytes -= proc_headroom;

        if (const char* tenv = std::getenv("OROCHI_TEMP")) {
            samp_temp = std::max(0.0f, (float)std::atof(tenv));
        }

        int nt = n_threads > 0 ? n_threads : std::max(1, (int)std::thread::hardware_concurrency());
        pool.init(nt);

        n_kda = 0; n_mla = 0;
        for (int il = 0; il < lcfg.n_layer; ++il) {
            bool is_mla = (il < (int)lcfg.head_count_kv.size()) ? (lcfg.head_count_kv[il] > 0) : (((il + 1) % 6) == 0);
            if (is_mla) n_mla++; else n_kda++;
        }

        // Exact b_kv layout:
        //   [KDA recurrent states: n_kda * n_head * 128 * 128 u32]
        //   [KDA conv1d states:    n_kda * 3 * (n_head * 128) * 4 u32]
        //   [MLA FP16 latent KV:   n_mla * max_ctx * 288 u32]  (512 c_kv + 64 k_pe = 576 fp16 = 288 u32/tok)
        const uint64_t d_inner = (uint64_t)lcfg.n_head * (uint64_t)lcfg.kda_head_dim;
        const uint64_t kda_state_u32 = (uint64_t)n_kda * (uint64_t)lcfg.n_head * 16384ULL;
        const uint64_t kda_conv_u32  = (uint64_t)n_kda * 3ULL * d_inner * 4ULL;
        const uint64_t mla_kv_u32    = (uint64_t)n_mla * (uint64_t)max_ctx * 288ULL;
        kv_kda_total_bytes = (uint32_t)((kda_state_u32 + kda_conv_u32) * 4ULL);
        VkDeviceSize kv_bytes = (VkDeviceSize)(kda_state_u32 + kda_conv_u32 + mla_kv_u32) * 4ULL;

        if (!vk.init(q5k_spv, q5k_len, dense_spv, dense_len, q1_spv, q1_len, iq1s_spv, iq1s_len,
                     elem_spv, elem_len, attn_spv, attn_len, q4_spv, q4_len, iq_ext_spv, iq_ext_len,
                     mhc_spv, mhc_len, gemm_q4_spv, gemm_q4_len, gemm_dense_spv, gemm_dense_len,
                     gemm_iq_spv, gemm_iq_len, max_ctx, kv_bytes)) {
            std::fprintf(stderr, "[LING3 ERR] Vulkan 1.2 init failed\n");
            return false;
        }
        if (!vk.init_qwen35_pipe(ling3_spv, ling3_len)) {
            std::fprintf(stderr, "[LING3 ERR] Failed to create Ling-3 compute pipeline\n");
            return false;
        }

        std::printf("[LING3] Loading Ling-3.0-Flash (%dL = %d KDA + %d Gated MLA, %d dense + %d MoE, H=%d, E=%d, K=%d, max_ctx=%d, threads=%d, RAM cap=%.1f GiB)...\n",
                    lcfg.n_layer, n_kda, n_mla, lcfg.leading_dense, lcfg.n_layer - lcfg.leading_dense,
                    lcfg.n_embd, lcfg.n_expert, lcfg.n_expert_used, max_ctx, nt,
                    (double)ram_cap_bytes / (1024.0 * 1024.0 * 1024.0));
        std::printf("[LING3 KV] b_kv=%.1f MiB VRAM (KDA S+conv=%.1f MiB + %dx MLA FP16 @ %dK=%.1f MiB)\n",
                    (double)kv_bytes / (1024.0 * 1024.0),
                    (double)kv_kda_total_bytes / (1024.0 * 1024.0),
                    n_mla, max_ctx / 1024, (double)(mla_kv_u32 * 4ULL) / (1024.0 * 1024.0));
        std::fflush(stdout);

        tok_embd_loc = shards.tensors.at("token_embd.weight");
        std::vector<float> out_norm_f32;
        if (!shards.read_tensor_f32("output_norm.weight", out_norm_f32)) {
            std::fprintf(stderr, "[LING3 ERR] Missing output_norm.weight\n");
            return false;
        }
        aux_out_norm = vk.upload_aux_f32(out_norm_f32);

        auto upload_mat = [&](const std::string& name, bool to_bf16 = false) -> VkMat {
            auto it = shards.tensors.find(name);
            if (it == shards.tensors.end()) return {};
            const auto& loc = it->second;
            uint32_t K = (uint32_t)loc.dims[0];
            uint32_t N = 1;
            for (size_t d = 1; d < loc.dims.size(); ++d) N *= (uint32_t)loc.dims[d];
            // Dequantize Q5_0 (or any unsupported GPU quant) to BF16 cleanly!
            if (to_bf16 || loc.ggml_type == GGML_Q5_0 || loc.ggml_type == GGML_F16) {
                std::vector<float> f32;
                if (!shards.read_tensor_f32(name, f32)) return {};
                size_t elems = f32.size();
                std::vector<uint16_t> bf(elems);
                const uint32_t* fp = (const uint32_t*)f32.data();
                for (size_t i = 0; i < elems; ++i)
                    bf[i] = (uint16_t)((fp[i] + 0x7FFFu + ((fp[i] >> 16) & 1u)) >> 16);
                return vk.upload_dense_mat((const uint8_t*)bf.data(), GGML_BF16, N, K, false);
            }
            std::vector<uint8_t> raw;
            if (!shards.read_tensor_full(name, raw)) return {};
            return vk.upload_dense_mat(raw.data(), loc.ggml_type, N, K, false);
        };

        auto upload_mat_opt = [&](const std::string& a, const std::string& b) -> VkMat {
            if (shards.tensors.count(a)) return upload_mat(a);
            return upload_mat(b);
        };

        lm_head = upload_mat("output.weight");
        if (!lm_head.valid()) {
            std::fprintf(stderr, "[LING3 ERR] Failed uploading output.weight\n");
            return false;
        }

        layers.resize(lcfg.n_layer);
        int kda_cur = 0, mla_cur = 0;
        for (int il = 0; il < lcfg.n_layer; ++il) {
            auto& L = layers[il];
            std::string p = "blk." + std::to_string(il) + ".";
            L.is_mla = (il < (int)lcfg.head_count_kv.size()) ? (lcfg.head_count_kv[il] > 0) : (((il + 1) % 6) == 0);
            L.is_dense_ffn = (il < lcfg.leading_dense);
            L.clamp_exp   = (il < (int)lcfg.swiglu_clamp_exp.size())   ? lcfg.swiglu_clamp_exp[il]   : 0.0f;
            L.clamp_shexp = (il < (int)lcfg.swiglu_clamp_shexp.size()) ? lcfg.swiglu_clamp_shexp[il] : 0.0f;

            std::vector<float> tmp;
            shards.read_tensor_f32(p + "attn_norm.weight", tmp);
            L.aux_attn_norm = vk.upload_aux_f32(tmp);
            shards.read_tensor_f32(p + "ffn_norm.weight", tmp);
            L.aux_ffn_norm = vk.upload_aux_f32(tmp);

            if (!L.is_mla) {
                L.kda_idx = kda_cur++;
                L.kv_kda_state  = (uint32_t)((uint64_t)L.kda_idx * (uint64_t)lcfg.n_head * 16384ULL);
                uint64_t cbase  = kda_state_u32 + (uint64_t)L.kda_idx * 3ULL * d_inner * 4ULL;
                L.kv_kda_conv_q = (uint32_t)(cbase);
                L.kv_kda_conv_k = (uint32_t)(cbase + d_inner * 4ULL);
                L.kv_kda_conv_v = (uint32_t)(cbase + 2ULL * d_inner * 4ULL);

                L.w_q        = upload_mat(p + "attn_q.weight");
                L.w_k        = upload_mat(p + "attn_k.weight");
                L.w_v        = upload_mat(p + "attn_v.weight");
                L.w_o        = upload_mat(p + "attn_output.weight");
                L.w_ssm_f    = upload_mat_opt(p + "ssm_f.weight", p + "ssm_f_a.weight");
                L.w_ssm_g    = upload_mat_opt(p + "ssm_g.weight", p + "ssm_g_a.weight");
                L.w_ssm_beta = upload_mat(p + "ssm_beta.weight");
                if (!L.w_q.valid() || !L.w_k.valid() || !L.w_v.valid() || !L.w_o.valid() ||
                    !L.w_ssm_f.valid() || !L.w_ssm_g.valid() || !L.w_ssm_beta.valid()) {
                    std::fprintf(stderr, "[LING3 ERR] Missing KDA weight on layer %d\n", il);
                    return false;
                }

                shards.read_tensor_f32(p + "ssm_conv1d_q.weight", tmp); L.aux_conv_q = vk.upload_aux_f32(tmp);
                shards.read_tensor_f32(p + "ssm_conv1d_k.weight", tmp); L.aux_conv_k = vk.upload_aux_f32(tmp);
                shards.read_tensor_f32(p + "ssm_conv1d_v.weight", tmp); L.aux_conv_v = vk.upload_aux_f32(tmp);

                std::vector<float> sa, sdt, sn;
                shards.read_tensor_f32(p + "ssm_a", sa);
                shards.read_tensor_f32(p + "ssm_dt.bias", sdt);
                shards.read_tensor_f32(p + "ssm_norm.weight", sn);
                std::vector<float> pack;
                pack.reserve(sa.size() + sdt.size() + sn.size() + 1);
                pack.insert(pack.end(), sa.begin(), sa.end());
                pack.insert(pack.end(), sdt.begin(), sdt.end());
                pack.insert(pack.end(), sn.begin(), sn.end());
                pack.push_back(lcfg.kda_lower_bound);
                L.aux_kda_pack = vk.upload_aux_f32(pack);
            } else {
                L.mla_idx = mla_cur++;
                L.kv_mla_base = (uint32_t)(kda_state_u32 + kda_conv_u32 + (uint64_t)L.mla_idx * (uint64_t)max_ctx * 288ULL);

                L.w_mla_q     = upload_mat(p + "attn_q.weight");
                L.w_kv_a_mqa  = upload_mat(p + "attn_kv_a_mqa.weight");
                L.w_k_b       = upload_mat(p + "attn_k_b.weight", true); // Q5_0 -> BF16 [32*512, 128]
                L.w_v_b       = upload_mat(p + "attn_v_b.weight");       // native Q4_K [32*128, 512]
                L.w_attn_gate = upload_mat(p + "attn_gate.weight");
                L.w_o         = upload_mat(p + "attn_output.weight");
                if (!L.w_mla_q.valid() || !L.w_kv_a_mqa.valid() || !L.w_k_b.valid() ||
                    !L.w_v_b.valid() || !L.w_attn_gate.valid() || !L.w_o.valid()) {
                    std::fprintf(stderr, "[LING3 ERR] Missing MLA weight on layer %d\n", il);
                    return false;
                }
                L.kb_head_u32 = (uint32_t)(VkDsv41Backend::gpu_bytes_for(L.w_k_b.ggml_type, (uint32_t)lcfg.kv_lora_rank, (uint32_t)lcfg.qk_nope_dim) >> 2);
                L.vb_head_u32 = (uint32_t)(VkDsv41Backend::gpu_bytes_for(L.w_v_b.ggml_type, (uint32_t)lcfg.v_head_dim, (uint32_t)lcfg.kv_lora_rank) >> 2);

                std::vector<float> kvan;
                shards.read_tensor_f32(p + "attn_kv_a_norm.weight", kvan);
                kvan.push_back(lcfg.rope_freq_base);
                L.aux_mla_pack = vk.upload_aux_f32(kvan);
            }

            if (L.is_dense_ffn) {
                L.w_dense_gate = upload_mat(p + "ffn_gate.weight");
                L.w_dense_up   = upload_mat(p + "ffn_up.weight");
                L.w_dense_down = upload_mat(p + "ffn_down.weight");
                if (!L.w_dense_gate.valid() || !L.w_dense_up.valid() || !L.w_dense_down.valid()) {
                    std::fprintf(stderr, "[LING3 ERR] Missing dense FFN weight on layer %d\n", il);
                    return false;
                }
            } else {
                L.w_router  = upload_mat(p + "ffn_gate_inp.weight", false); // keep exact F32!
                shards.read_tensor_f32(p + "exp_probs_b.bias", L.exp_probs_b);
                if ((int)L.exp_probs_b.size() < lcfg.n_expert) L.exp_probs_b.resize(lcfg.n_expert, 0.0f);

                L.w_sh_gate = upload_mat(p + "ffn_gate_shexp.weight");
                L.w_sh_up   = upload_mat(p + "ffn_up_shexp.weight");
                L.w_sh_down = upload_mat(p + "ffn_down_shexp.weight");

                L.gate_exps = shards.tensors.at(p + "ffn_gate_exps.weight");
                L.up_exps   = shards.tensors.at(p + "ffn_up_exps.weight");
                L.down_exps = shards.tensors.at(p + "ffn_down_exps.weight");
                L.gate_raw_b = row_bytes(L.gate_exps.ggml_type, lcfg.n_embd) * (size_t)lcfg.n_ff_exp;
                L.up_raw_b   = row_bytes(L.up_exps.ggml_type,   lcfg.n_embd) * (size_t)lcfg.n_ff_exp;
                L.down_raw_b = row_bytes(L.down_exps.ggml_type, lcfg.n_ff_exp) * (size_t)lcfg.n_embd;
                L.raw_b      = L.gate_raw_b + L.up_raw_b + L.down_raw_b;
                L.gate_gpu_b = (VkDsv41Backend::gpu_bytes_for(L.gate_exps.ggml_type, (uint32_t)lcfg.n_ff_exp, (uint32_t)lcfg.n_embd) + 63ULL) & ~63ULL;
                L.up_gpu_b   = (VkDsv41Backend::gpu_bytes_for(L.up_exps.ggml_type,   (uint32_t)lcfg.n_ff_exp, (uint32_t)lcfg.n_embd) + 63ULL) & ~63ULL;
                L.down_gpu_b = (VkDsv41Backend::gpu_bytes_for(L.down_exps.ggml_type, (uint32_t)lcfg.n_embd,   (uint32_t)lcfg.n_ff_exp) + 63ULL) & ~63ULL;
                L.gpu_b      = L.gate_gpu_b + L.up_gpu_b + L.down_gpu_b;
                L.up_u32     = (uint32_t)(L.gate_gpu_b >> 2);
                L.dn_u32     = (uint32_t)((L.gate_gpu_b + L.up_gpu_b) >> 2);
            }

            if ((il + 1) % 14 == 0 || il + 1 == lcfg.n_layer) {
                std::printf("[LING3] Uploaded dense layers %d/%d (VRAM=%.2f GiB, aux=%.2f MiB)...\n",
                            il + 1, lcfg.n_layer, vram_gib(), (double)vk.aux_used / (1024.0 * 1024.0));
                std::fflush(stdout);
            }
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

        exp_vram_slot.assign(lcfg.n_layer, std::vector<int>(lcfg.n_expert, -1));
        exp_host_slot.assign(lcfg.n_layer, std::vector<int>(lcfg.n_expert, -1));
        exp_hits.assign(lcfg.n_layer, std::vector<uint32_t>(lcfg.n_expert, 0));

        // Strict Co-Residency VRAM Budget honoring OROCHI_VRAM_HEADROOM_MB!
        uint64_t headroom_mb = 640ULL;
        if (const char* hm = std::getenv("OROCHI_VRAM_HEADROOM_MB")) {
            headroom_mb = (uint64_t)std::max(512, std::atoi(hm));
        }
        // Account for Vulkan driver / runtime context (~384 MiB when co-resident) so nvidia-smi strictly honors headroom!
        uint64_t driver_guard_mb = (headroom_mb >= 2048ULL) ? 384ULL : 0ULL;
        uint64_t total_reserve_bytes = (headroom_mb + driver_guard_mb) * 1024ULL * 1024ULL;
        uint64_t vram_ceil = (vk.total_vram_bytes > total_reserve_bytes) ? (vk.total_vram_bytes - total_reserve_bytes) : 0ULL;
        if (headroom_mb <= 640ULL) {
            vram_ceil = std::min<uint64_t>(vram_ceil, (uint64_t)(15.32 * 1024.0 * 1024.0 * 1024.0));
        }
        uint64_t free_vram = (vram_ceil > vk.allocated_vram_bytes) ? (vram_ceil - vk.allocated_vram_bytes) : 0ULL;
        while (exp_gpu_bytes > 0 && free_vram >= (uint64_t)exp_gpu_bytes * 16ULL) {
            VkDeviceSize ssz = std::min<VkDeviceSize>((VkDeviceSize)free_vram, (VkDeviceSize)2048ULL * 1024ULL * 1024ULL);
            size_t cnt = (size_t)(ssz / exp_gpu_bytes);
            if (cnt == 0) break;
            VkDeviceSize alloc_sz = (VkDeviceSize)cnt * exp_gpu_bytes;
            int sid = vk.alloc_slab(alloc_sz);
            if (sid < 0) break;
            for (size_t k = 0; k < cnt; ++k) {
                Ling3Slot sl;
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

        // Allocate Tier-1 Zero-Copy HOST_CACHED HostGPU Slabs (up to 20 GiB inside ram_cap_bytes, zero RAM dup!)
        size_t host_budget = std::min<size_t>((size_t)(20ULL << 30), (ram_cap_bytes * 32ULL) / 100ULL);
        size_t host_alloc = 0;
        VkDeviceSize h_chunk = (VkDeviceSize)1800ULL * 1024ULL * 1024ULL;
        while (exp_gpu_bytes > 0 && host_alloc + exp_gpu_bytes * 64ULL <= host_budget) {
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
                Ling3Slot sl;
                sl.slab_id = sid;
                sl.off_bytes = (uint64_t)k * exp_gpu_bytes;
                sl.off_u32 = (uint32_t)(sl.off_bytes >> 2);
                host_slots.push_back(sl);
            }
            host_alloc += (size_t)alloc_sz;
        }
        if (ram_cap_bytes > host_alloc) ram_cap_bytes -= host_alloc;

        double cold_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[LING3 LOAD] Cold load=%.2fs | VRAM=%.2f/%.2f GiB (headroom=%llu MB) | Tier-0 VRAM=%zu experts | Tier-1 HostGPU=%zu experts (%.2f GiB) | Tier-1 RAM cap=%.2f GiB (~%zu experts)\n",
                    cold_s, vram_gib(),
                    (double)vk.total_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                    (unsigned long long)headroom_mb,
                    vram_slots.size(), host_slots.size(), (double)host_alloc / (1024.0 * 1024.0 * 1024.0),
                    (double)ram_cap_bytes / (1024.0 * 1024.0 * 1024.0),
                    ram_cap_bytes / std::max<size_t>(1, exp_raw_bytes));
        std::fflush(stdout);

        reset_state();

        double probe_s = 0.0;
        bool skip_probe = (std::getenv("OROCHI_NO_BOOT_PROBE") && std::atoi(std::getenv("OROCHI_NO_BOOT_PROBE")) != 0);
        if (!skip_probe && !vram_slots.empty()) {
            probe_s = run_boot_probe();
        }
        double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[LING3 READY] Cold load=%.2fs | Warm probe=%.2fs | Total launch=%.2fs | VRAM=%.2f GiB (%zu experts) | HostGPU=%zu | RAM=%zu | VmRSS=%.2f GiB\n",
                    cold_s, probe_s, total_s, vram_gib(), vram_slots.size(), host_slots.size(),
                    ram_cache.size(), orochi::tiered::current_rss_gib());
        std::fflush(stdout);
        return true;
    }

    void reset_state() {
        if (kv_kda_total_bytes > 0) vk.zero_kv_range(0, kv_kda_total_bytes);
    }

    void load_token_embd(int tok_id, float* dst) const {
        const int H = lcfg.n_embd;
        if (tok_id < 0 || tok_id >= lcfg.n_vocab) tok_id = 0;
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

    // Exact Bailing V3 chat template (matches tokenizer.chat_template in Ling-3.0-Flash GGUF!)
    std::string format_chat(const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking = false) const {
        const std::string th_opt = thinking ? "on" : "off";
        std::string out = "<role>SYSTEM</role>";
        size_t start_idx = 0;
        if (!msgs.empty() && msgs[0].first == "system") {
            const std::string& sc = msgs[0].second;
            if (sc.find("detailed thinking on") != std::string::npos ||
                sc.find("detailed thinking off") != std::string::npos) {
                out += sc + "<|role_end|>";
            } else {
                out += sc + "\ndetailed thinking " + th_opt + "<|role_end|>";
            }
            start_idx = 1;
        } else {
            out += "detailed thinking " + th_opt + "<|role_end|>";
        }

        for (size_t i = start_idx; i < msgs.size(); ++i) {
            const std::string& role = msgs[i].first;
            const std::string& content = msgs[i].second;
            if (role == "user") {
                out += "<role>HUMAN</role>" + content + "<|role_end|>";
            } else if (role == "system") {
                out += "<role>SYSTEM</role>" + content + "<|role_end|>";
            } else if (role == "assistant") {
                size_t cl = content.find("</think>");
                if (cl != std::string::npos) {
                    size_t op = content.rfind("<think>", cl);
                    std::string rc = (op != std::string::npos) ? content.substr(op + 7, cl - (op + 7)) : content.substr(0, cl);
                    while (!rc.empty() && rc.front() == '\n') rc.erase(rc.begin());
                    while (!rc.empty() && rc.back() == '\n') rc.pop_back();
                    std::string ans = content.substr(cl + 8);
                    while (!ans.empty() && ans.front() == '\n') ans.erase(ans.begin());
                    out += "<role>ASSISTANT</role>\n<think>" + rc + "</think>" + ans + "<|role_end|>";
                } else {
                    out += "<role>ASSISTANT</role>\n<think></think>" + content + "<|role_end|>";
                }
            } else if (role == "tool") {
                out += "<role>OBSERVATION</role>\n<tool_response>\n" + content + "\n</tool_response><|role_end|>";
            }
        }
        out += thinking ? "<role>ASSISTANT</role>\n<think>" : "<role>ASSISTANT</role>\n<think></think>";
        return out;
    }

    // Exact Group-Limited Sigmoid noaux_tc Router (E=512, n_group=8, topk_group=4, top_k=8, scale=2.5)
    void route_ling_noaux_tc(int il, const float* rlog, int& out_n, int out_ids[16], float out_wts[16]) const {
        const int NE = lcfg.n_expert;
        const int TK = lcfg.n_expert_used;
        const int NG = lcfg.n_group;
        const int TKG = lcfg.topk_group;
        const float* bias = layers[il].exp_probs_b.data();

        float scores[512];
        float choice[512];
        for (int e = 0; e < NE; ++e) {
            float s = 1.0f / (1.0f + std::exp(-rlog[e]));
            scores[e] = s;
            choice[e] = s + bias[e];
        }

        uint8_t grp_ok[64] = {};
        if (NG > 1 && TKG < NG && (NE % NG) == 0) {
            const int per_g = NE / NG;
            std::pair<float, int> gsc[64];
            for (int g = 0; g < NG; ++g) {
                float m1 = -1e30f, m2 = -1e30f;
                const int base = g * per_g;
                for (int j = 0; j < per_g; ++j) {
                    float v = choice[base + j];
                    if (v >= m1) { m2 = m1; m1 = v; }
                    else if (v > m2) { m2 = v; }
                }
                gsc[g] = {m1 + m2, g};
            }
            std::partial_sort(gsc, gsc + TKG, gsc + NG,
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int i = 0; i < TKG; ++i) grp_ok[gsc[i].second] = 1;
        } else {
            for (int g = 0; g < std::max(1, NG); ++g) grp_ok[g] = 1;
        }

        const int per_g = (NG > 0) ? (NE / NG) : NE;
        std::pair<float, int> cands[512];
        int nc = 0;
        for (int g = 0; g < std::max(1, NG); ++g) {
            if (!grp_ok[g]) continue;
            const int base = g * per_g;
            for (int j = 0; j < per_g; ++j) {
                int e = base + j;
                cands[nc++] = {choice[e], e};
            }
        }
        int k_eff = std::min(TK, nc);
        std::partial_sort(cands, cands + k_eff, cands + nc,
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        double sum = 0.0;
        for (int k = 0; k < k_eff; ++k) sum += (double)scores[cands[k].second];
        double norm_div = (lcfg.norm_topk_prob && k_eff > 1) ? (sum + 1e-20) : 1.0;
        double mult = (double)lcfg.routed_scaling_factor / norm_div;
        out_n = k_eff;
        for (int k = 0; k < k_eff; ++k) {
            int eid = cands[k].second;
            out_ids[k] = eid;
            out_wts[k] = (float)((double)scores[eid] * mult);
        }
    }

    // Record KDA or Gated MLA attention sublayer (B=1 decode OR B<=64 prefill)
    void record_mixer(int il, int pos0, int B) {
        const auto& L = layers[il];
        const int H = lcfg.n_embd;
        const int nh = lcfg.n_head;
        const int d_inner = nh * lcfg.kda_head_dim; // 4096

        // Attention RMSNorm: X_H -> X_XN
        record_ling3_op(6u, X_H, X_XN, L.aux_attn_norm, (uint32_t)H, 0u, (uint32_t)B, 0u, lcfg.rms_eps, (uint32_t)B);
        vk.cmd_compute_barrier();

        if (!L.is_mla) {
            // KDA layer
            const uint32_t bd = (uint32_t)(B * d_inner);
            if (B == 1) {
                vk.record_gemv_op({L.w_q,        X_XN, Y_PROJ,            0u, 1.0f});
                vk.record_gemv_op({L.w_k,        X_XN, Y_PROJ + bd,       0u, 1.0f});
                vk.record_gemv_op({L.w_v,        X_XN, Y_PROJ + 2u * bd,  0u, 1.0f});
                vk.record_gemv_op({L.w_ssm_f,    X_XN, Y_AUX1,            0u, 1.0f});
                vk.record_gemv_op({L.w_ssm_g,    X_XN, Y_AUX1 + bd,       0u, 1.0f});
                vk.record_gemv_op({L.w_ssm_beta, X_XN, Y_AUX1 + 2u * bd,  0u, 1.0f});
            } else {
                vk.record_gemm_op(L.w_q,        X_XN, Y_PROJ,            (uint32_t)B, (uint32_t)H, (uint32_t)d_inner);
                vk.record_gemm_op(L.w_k,        X_XN, Y_PROJ + bd,       (uint32_t)B, (uint32_t)H, (uint32_t)d_inner);
                vk.record_gemm_op(L.w_v,        X_XN, Y_PROJ + 2u * bd,  (uint32_t)B, (uint32_t)H, (uint32_t)d_inner);
                vk.record_gemm_op(L.w_ssm_f,    X_XN, Y_AUX1,            (uint32_t)B, (uint32_t)H, (uint32_t)d_inner);
                vk.record_gemm_op(L.w_ssm_g,    X_XN, Y_AUX1 + bd,       (uint32_t)B, (uint32_t)H, (uint32_t)d_inner);
                vk.record_gemm_op(L.w_ssm_beta, X_XN, Y_AUX1 + 2u * bd,  (uint32_t)B, (uint32_t)H, (uint32_t)nh);
            }
            vk.cmd_compute_barrier();

            // 3 independent causal Conv1d (K=4) + SiLU dispatches in parallel
            const uint32_t wg_c = ((uint32_t)d_inner + 127u) / 128u;
            record_ling3_op(0u, Y_PROJ,           X_QKV,           L.aux_conv_q, L.kv_kda_conv_q, (uint32_t)d_inner, (uint32_t)B, 0u, 0.0f, wg_c);
            record_ling3_op(0u, Y_PROJ + bd,      X_QKV + bd,      L.aux_conv_k, L.kv_kda_conv_k, (uint32_t)d_inner, (uint32_t)B, 0u, 0.0f, wg_c);
            record_ling3_op(0u, Y_PROJ + 2u * bd, X_QKV + 2u * bd, L.aux_conv_v, L.kv_kda_conv_v, (uint32_t)d_inner, (uint32_t)B, 0u, 0.0f, wg_c);
            vk.cmd_compute_barrier();

            // Fused KDA Recurrence + L2-Norm + Safe Vector Decay + Per-Head RMSNorm * Sigmoid Gate
            const uint32_t p5 = ((uint32_t)B << 16) | (uint32_t)nh;
            record_ling3_op(1u, X_QKV, Y_AUX1, X_AOUT, L.kv_kda_state, L.aux_kda_pack, p5, 0u, lcfg.rms_eps, (uint32_t)nh);
            vk.cmd_compute_barrier();

            // Output projection
            if (B == 1) vk.record_gemv_op({L.w_o, X_AOUT, Y_SUB, 0u, 1.0f});
            else        vk.record_gemm_op(L.w_o, X_AOUT, Y_SUB, (uint32_t)B, (uint32_t)d_inner, (uint32_t)H);
        } else {
            // Gated MLA layer (absorbed compressed latent KV!)
            const uint32_t q_dim = (uint32_t)(nh * lcfg.qk_head_dim); // 6144
            const uint32_t kva_dim = (uint32_t)(lcfg.kv_lora_rank + lcfg.qk_rope_dim); // 576
            const uint32_t nope = (uint32_t)lcfg.qk_nope_dim; // 128
            const uint32_t lora = (uint32_t)lcfg.kv_lora_rank; // 512
            const uint32_t vd   = (uint32_t)lcfg.v_head_dim; // 128
            const float attn_sc = 1.0f / std::sqrt((float)lcfg.qk_head_dim);

            if (B == 1) {
                vk.record_gemv_op({L.w_mla_q,     X_XN, Y_PROJ, 0u, 1.0f});
                vk.record_gemv_op({L.w_kv_a_mqa,  X_XN, Y_AUX2, 0u, 1.0f});
                vk.record_gemv_op({L.w_attn_gate, X_XN, Y_GATE, 0u, 1.0f});
            } else {
                vk.record_gemm_op(L.w_mla_q,     X_XN, Y_PROJ, (uint32_t)B, (uint32_t)H, q_dim);
                vk.record_gemm_op(L.w_kv_a_mqa,  X_XN, Y_AUX2, (uint32_t)B, (uint32_t)H, kva_dim);
                vk.record_gemm_op(L.w_attn_gate, X_XN, Y_GATE, (uint32_t)B, (uint32_t)H, (uint32_t)nh);
            }
            vk.cmd_compute_barrier();

            // Parallel Q split + Interleaved RoPE (op 2) AND KV_a RMSNorm + Interleaved RoPE + FP16 KV write (op 3)
            record_ling3_op(2u, Y_PROJ, X_QKV, Y_QPE, L.aux_mla_pack + lora, (uint32_t)pos0, (uint32_t)B, (uint32_t)nh,
                            0.0f, (uint32_t)nh, (uint32_t)B);
            record_ling3_op(3u, Y_AUX2, L.aux_mla_pack, L.kv_mla_base, (uint32_t)pos0, (uint32_t)B, 0u, 0u,
                            lcfg.rms_eps, (uint32_t)B);
            vk.cmd_compute_barrier();

            // Absorb W_k_b into q_nope: for each head h, [B, 128] @ W_k_b[h]^T ([512, 128]) -> [B, 512] in Y_AUX1
            for (int h = 0; h < nh; ++h) {
                VkMat wkb_h{L.w_k_b.slab_id, L.w_k_b.off_u32 + (uint32_t)h * L.kb_head_u32, lora, nope, L.w_k_b.ggml_type};
                uint32_t xo = X_QKV  + (uint32_t)(h * B) * nope;
                uint32_t yo = Y_AUX1 + (uint32_t)(h * B) * lora;
                if (B == 1) vk.record_gemv_op({wkb_h, xo, yo, 0u, 1.0f});
                else        vk.record_gemm_op(wkb_h, xo, yo, (uint32_t)B, nope, lora);
            }
            vk.cmd_compute_barrier();

            // Absorbed MLA Online Flash-Attention: (Y_AUX1, Y_QPE) vs FP16 b_kv -> X_OLAT [nh, B, 512]
            record_ling3_op(4u, Y_AUX1, Y_QPE, X_OLAT, L.kv_mla_base, (uint32_t)pos0, (uint32_t)B, 0u,
                            attn_sc, (uint32_t)nh, (uint32_t)B);
            vk.cmd_compute_barrier();

            // Project latent back to value heads: for each head h, [B, 512] @ W_v_b[h]^T ([128, 512]) -> [B, 128] in Y_OV
            for (int h = 0; h < nh; ++h) {
                VkMat wvb_h{L.w_v_b.slab_id, L.w_v_b.off_u32 + (uint32_t)h * L.vb_head_u32, vd, lora, L.w_v_b.ggml_type};
                uint32_t xo = X_OLAT + (uint32_t)(h * B) * lora;
                uint32_t yo = Y_OV   + (uint32_t)(h * B) * vd;
                if (B == 1) vk.record_gemv_op({wvb_h, xo, yo, 0u, 1.0f});
                else        vk.record_gemm_op(wvb_h, xo, yo, (uint32_t)B, lora, vd);
            }
            vk.cmd_compute_barrier();

            // Head-wise sigmoid attention gate + transpose [nh, B, 128] -> X_AOUT [B, 4096]
            record_ling3_op(5u, Y_OV, Y_GATE, X_AOUT, (uint32_t)B, (uint32_t)nh, 0u, 0u,
                            0.0f, (uint32_t)nh, (uint32_t)B);
            vk.cmd_compute_barrier();

            // Output projection
            if (B == 1) vk.record_gemv_op({L.w_o, X_AOUT, Y_SUB, 0u, 1.0f});
            else        vk.record_gemm_op(L.w_o, X_AOUT, Y_SUB, (uint32_t)B, (uint32_t)(nh * (int)vd), (uint32_t)H);
        }
        vk.cmd_compute_barrier();

        // Residual + FFN RMSNorm: X_H += Y_SUB; X_XN = RMSNorm(X_H, ffn_norm)
        const uint32_t bh = (uint32_t)(B * H);
        record_ling3_op(8u, X_H, Y_SUB, bh, 0u, 0u, 0u, 0u, 1.0f, (bh + 127u) / 128u);
        vk.cmd_compute_barrier();
        record_ling3_op(6u, X_H, X_XN, L.aux_ffn_norm, (uint32_t)H, 0u, (uint32_t)B, 0u, lcfg.rms_eps, (uint32_t)B);
        vk.cmd_compute_barrier();
    }

    // ---- Tier-1 RAM / Tier-0 VRAM / Tier-1 HostGPU Expert Cache Management ----
    void erase_from_ram_cache(int il, int eid) {
        auto it = ram_cache.find(ExpertKey{il, eid});
        if (it == ram_cache.end()) return;
        ram_used_bytes -= it->second.data.raw.size();
        ram_lru.erase(it->second.it);
        ram_cache.erase(it);
        ram_evict_cnt++;
    }

    const uint8_t* admit_ram_expert(int il, int eid, Ling3RamExpert&& exp) {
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

    const uint8_t* get_or_load_ram_expert(int il, int eid) {
        ExpertKey k{il, eid};
        auto it = ram_cache.find(k);
        if (it != ram_cache.end()) {
            ram_lru.splice(ram_lru.begin(), ram_lru, it->second.it);
            stat_ram_hits++;
            return it->second.data.raw.data();
        }
        const auto& L = layers[il];
        Ling3RamExpert exp;
        exp.raw.resize(L.raw_b);
        SliceReq reqs[3] = {
            {&L.gate_exps, exp.raw.data(), (uint64_t)eid * L.gate_raw_b, L.gate_raw_b},
            {&L.up_exps,   exp.raw.data() + L.gate_raw_b, (uint64_t)eid * L.up_raw_b, L.up_raw_b},
            {&L.down_exps, exp.raw.data() + L.gate_raw_b + L.up_raw_b, (uint64_t)eid * L.down_raw_b, L.down_raw_b},
        };
        shards.read_slices_parallel(reqs, 3);
        stat_nvme_reads++;
        return admit_ram_expert(il, eid, std::move(exp));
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
        std::vector<Ling3RamExpert> admit_bufs(misses.size());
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
        VkDsv41Backend::repack_for_gpu_into(gp, L.gate_exps.ggml_type, (uint32_t)lcfg.n_ff_exp, (uint32_t)lcfg.n_embd, dst);
        VkDsv41Backend::repack_for_gpu_into(up, L.up_exps.ggml_type,   (uint32_t)lcfg.n_ff_exp, (uint32_t)lcfg.n_embd, dst + L.gate_gpu_b);
        VkDsv41Backend::repack_for_gpu_into(dp, L.down_exps.ggml_type, (uint32_t)lcfg.n_embd,   (uint32_t)lcfg.n_ff_exp, dst + L.gate_gpu_b + L.up_gpu_b);
    }

    void repack_expert_to_gpu_buf(int il, const uint8_t* raw, uint8_t* dst) const {
        const auto& L = layers[il];
        repack_expert_to_gpu_buf(il, raw, raw + L.gate_raw_b, raw + L.gate_raw_b + L.up_raw_b, dst);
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
            std::vector<std::vector<uint8_t>> tmp_raws;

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
                    const uint8_t* raw_ptr = nullptr;
                    if (rit != ram_cache.end()) {
                        raw_ptr = rit->second.data.raw.data();
                        to_erase_ram.push_back({il, eid});
                    } else {
                        tmp_raws.emplace_back(L.raw_b);
                        uint8_t* buf = tmp_raws.back().data();
                        SliceReq reqs[3] = {
                            {&L.gate_exps, buf, (uint64_t)eid * L.gate_raw_b, L.gate_raw_b},
                            {&L.up_exps,   buf + L.gate_raw_b, (uint64_t)eid * L.up_raw_b, L.up_raw_b},
                            {&L.down_exps, buf + L.gate_raw_b + L.up_raw_b, (uint64_t)eid * L.down_raw_b, L.down_raw_b},
                        };
                        shards.read_slices_parallel(reqs, 3);
                        raw_ptr = buf;
                    }
                    VkDeviceSize soff = (VkDeviceSize)stg_idx * exp_gpu_bytes;
                    repacks.push_back({il, raw_ptr, stg + soff});
                    stage_copies.push_back({sl.slab_id, sl.off_bytes, soff, (VkDeviceSize)L.gpu_b});
                    stg_idx++;
                }
                sl.owner_layer = il;
                sl.owner_eid = eid;
                exp_vram_slot[il][eid] = slot_i;
            }
            if (!repacks.empty()) {
                pool.run([&](int tid, int nt) {
                    for (size_t r = (size_t)tid; r < repacks.size(); r += (size_t)nt) {
                        repack_expert_to_gpu_buf(repacks[r].il, repacks[r].raw, repacks[r].dst);
                    }
                });
            }
            vk.flush_stage_copies(stage_copies, host_copies);
            for (const auto& p : to_erase_ram) erase_from_ram_cache(p.first, p.second);
            for (int hsl : to_free_host) {
                auto& hs = host_slots[hsl];
                if (hs.owner_layer >= 0) exp_host_slot[hs.owner_layer][hs.owner_eid] = -1;
                hs.owner_layer = -1;
                hs.owner_eid = -1;
            }
        }
#if defined(__linux__)
        ::malloc_trim(0);
#endif
    }

    void batch_promote_to_host(const std::vector<std::tuple<int, int, int>>& jobs) {
        if (jobs.empty()) return;
        struct HJob { int il; int eid; int slot_i; const uint8_t* raw; };
        std::vector<HJob> ready;
        ready.reserve(jobs.size());
        for (const auto& [il, eid, slot_i] : jobs) {
            if (exp_vram_slot[il][eid] >= 0 || exp_host_slot[il][eid] >= 0) continue;
            auto rit = ram_cache.find(ExpertKey{il, eid});
            if (rit == ram_cache.end()) continue;
            ready.push_back({il, eid, slot_i, rit->second.data.raw.data()});
        }
        if (ready.empty()) return;
        pool.run([&](int tid, int nt) {
            for (size_t i = (size_t)tid; i < ready.size(); i += (size_t)nt) {
                const auto& hj = ready[i];
                const auto& sl = host_slots[hj.slot_i];
                uint8_t* dst = (uint8_t*)vk.slabs[sl.slab_id].mapped + sl.off_bytes;
                repack_expert_to_gpu_buf(hj.il, hj.raw, dst);
            }
        });
        for (const auto& hj : ready) {
            auto& sl = host_slots[hj.slot_i];
            if (sl.owner_layer >= 0) exp_host_slot[sl.owner_layer][sl.owner_eid] = -1;
            sl.owner_layer = hj.il;
            sl.owner_eid = hj.eid;
            exp_host_slot[hj.il][hj.eid] = hj.slot_i;
            erase_from_ram_cache(hj.il, hj.eid);
        }
#if defined(__linux__)
        ::malloc_trim(0);
#endif
    }

    struct CpuDecodeJob {
        int eid = -1;
        int host_slot = -1;
        float wt = 0.0f;
    };

    void eval_cpu_experts_fused(int il, const CpuDecodeJob* jobs, int n_jobs,
                                const VecPrep& vp_h, float* acc_h,
                                const std::unordered_map<int, const uint8_t*>* cold_ptrs = nullptr) {
        const auto& L = layers[il];
        const int H = lcfg.n_embd, MI = lcfg.n_ff_exp;
        if (n_jobs <= 0) return;

        struct JobPtrs {
            const uint8_t *gp, *up, *dp;
            size_t grb, urb, drb;
            float wt;
            bool gpu_packed;
        };
        JobPtrs jps[16];
        const size_t grb_raw = row_bytes(L.gate_exps.ggml_type, H);
        const size_t urb_raw = row_bytes(L.up_exps.ggml_type, H);
        const size_t drb_raw = row_bytes(L.down_exps.ggml_type, MI);
        const size_t grb_gpu = gpu_row_bytes(L.gate_exps.ggml_type, H);
        const size_t urb_gpu = gpu_row_bytes(L.up_exps.ggml_type, H);
        const size_t drb_gpu = gpu_row_bytes(L.down_exps.ggml_type, MI);

        for (int j = 0; j < n_jobs; ++j) {
            if (jobs[j].host_slot >= 0) {
                const auto& sl = host_slots[jobs[j].host_slot];
                const uint8_t* base = (const uint8_t*)vk.slabs[sl.slab_id].mapped + sl.off_bytes;
                jps[j] = {base, base + L.gate_gpu_b, base + L.gate_gpu_b + L.up_gpu_b,
                          grb_gpu, urb_gpu, drb_gpu, jobs[j].wt, true};
            } else {
                const uint8_t* raw = nullptr;
                if (cold_ptrs) {
                    auto cit = cold_ptrs->find(jobs[j].eid);
                    if (cit != cold_ptrs->end()) raw = cit->second;
                }
                if (!raw) raw = get_or_load_ram_expert(il, jobs[j].eid);
                jps[j] = {raw, raw + L.gate_raw_b, raw + L.gate_raw_b + L.up_raw_b,
                          grb_raw, urb_raw, drb_raw, jobs[j].wt, false};
            }
        }

        if (eval_mids.size() < (size_t)n_jobs * MI) eval_mids.resize((size_t)n_jobs * MI);
        float* mids = eval_mids.data();
        const int total_rows = n_jobs * MI;
        const uint32_t tg = L.gate_exps.ggml_type, tu = L.up_exps.ggml_type, td = L.down_exps.ggml_type;
        const float clamp_lim = L.clamp_exp;

        pool.run([&](int tid, int nt) {
            int r0 = (tid * total_rows) / nt;
            int r1 = ((tid + 1) * total_rows) / nt;
            for (int idx = r0; idx < r1; ++idx) {
                int j = idx / MI;
                int r = idx % MI;
                const auto& jp = jps[j];
                float gv, uv;
                detail::dot2_ling_row(jp.gp + (size_t)r * jp.grb, tg,
                                      jp.up + (size_t)r * jp.urb, tu,
                                      vp_h, jp.gpu_packed, gv, uv);
                mids[idx] = detail::ling_swiglu(gv, uv, clamp_lim);
            }
        });

        for (int j = 0; j < n_jobs; ++j) eval_vms[j].prepare(mids + (size_t)j * MI, MI);

        const int h_pairs = H >> 1;
        pool.run([&](int tid, int nt) {
            int p0 = (tid * h_pairs) / nt;
            int p1 = ((tid + 1) * h_pairs) / nt;
            for (int p = p0; p < p1; ++p) {
                int r = p << 1;
                float a0 = 0.0f, a1 = 0.0f;
                for (int j = 0; j < n_jobs; ++j) {
                    const auto& jp = jps[j];
                    float d0, d1;
                    detail::dot2_ling_row(jp.dp + (size_t)r * jp.drb, td,
                                          jp.dp + (size_t)(r + 1) * jp.drb, td,
                                          eval_vms[j], jp.gpu_packed, d0, d1);
                    a0 += jp.wt * d0;
                    a1 += jp.wt * d1;
                }
                acc_h[r]     = a0;
                acc_h[r + 1] = a1;
            }
        });
    }

    // =========================================================================
    // Single-Token Decode Step
    // =========================================================================
    void forward_one(int tok_id, int pos, std::vector<float>* logits_out) {
        const int H = lcfg.n_embd, MI = lcfg.n_ff_exp, SI = lcfg.n_ff_shexp, DI = lcfg.n_ff_dense;
        const double pcie_exp_ms = (double)exp_gpu_bytes / (21.0 * 1024.0 * 1024.0);
        const double cpu_exp_ms = 0.16;

        std::vector<float> h_init(H);
        load_token_embd(tok_id, h_init.data());

        std::vector<float> pending_cpu_acc(H, 0.0f);
        bool has_pending_cpu = false;

        std::vector<float> rlog(lcfg.n_expert);
        std::vector<float> xn_cpu(H);
        VecPrep vp_h;

        for (int il = 0; il < lcfg.n_layer; ++il) {
            const auto& L = layers[il];

            if (il == 0) {
                vk.begin_chain_opt_upload(h_init.data(), X_H, H);
            } else if (has_pending_cpu) {
                vk.begin_chain_opt_upload(pending_cpu_acc.data(), X_SWI, H);
                record_ling3_op(8u, X_H, X_SWI, (uint32_t)H, 4u, 0u, 0u, 0u, 1.0f, ((uint32_t)H + 127u) / 128u);
                vk.cmd_compute_barrier();
                has_pending_cpu = false;
            } else {
                vk.begin_chain_gpu();
            }

            // 1. Attention (KDA or Gated MLA) + Residual + FFN RMSNorm
            record_mixer(il, pos, 1);

            if (L.is_dense_ffn) {
                // Dense FFN layers 0..1: 100% GPU!
                vk.record_gemv_op({L.w_dense_gate, X_XN, Y_PROJ, 0u, 1.0f});
                vk.record_gemv_op({L.w_dense_up,   X_XN, Y_AUX1, 0u, 1.0f});
                vk.cmd_compute_barrier();
                record_ling3_op(7u, Y_PROJ, Y_AUX1, X_SWI, (uint32_t)DI, 0u, 0u, 0u, L.clamp_shexp, ((uint32_t)DI + 127u) / 128u);
                vk.cmd_compute_barrier();
                vk.record_gemv_op({L.w_dense_down, X_SWI, Y_SUB, 0u, 1.0f});
                vk.cmd_compute_barrier();
                record_ling3_op(8u, X_H, Y_SUB, (uint32_t)H, 0u, 0u, 0u, 0u, 1.0f, ((uint32_t)H + 127u) / 128u);
                vk.submit_chain_no_readback();
                vk.wait_fence();
                continue;
            }

            // 2. MoE Router only in Submit 1 -> readback rlog + X_XN
            vk.record_gemv_op({L.w_router, X_XN, Y_ROUT, 0u, 1.0f});
            vk.submit_chain_two_reads(Y_ROUT, lcfg.n_expert, X_XN, H);
            vk.wait_fence();

            const float* io = (const float*)vk.b_io.mapped;
            std::memcpy(rlog.data(), io, (size_t)lcfg.n_expert * 4);
            std::memcpy(xn_cpu.data(), io + lcfg.n_expert, (size_t)H * 4);

            int n_sel = 0, sel_ids[16]; float sel_wts[16];
            route_ling_noaux_tc(il, rlog.data(), n_sel, sel_ids, sel_wts);

            struct GpuDecodeJob { const Ling3Slot* sl; float wt; };
            GpuDecodeJob gpu_jobs[16]; int n_gpu = 0;
            CpuDecodeJob cpu_jobs[16]; int n_cpu = 0;
            struct HostCand { int eid; int hsl; float wt; };
            HostCand hcands[16]; int n_hc = 0;
            std::vector<int> cpu_nvme_eids;

            double t_gpu_est = 0.06; // Shared expert on GPU
            double t_cpu_est = 0.0;

            for (int k = 0; k < n_sel; ++k) {
                int e = sel_ids[k];
                exp_hits[il][e]++;
                int vsl = exp_vram_slot[il][e];
                if (vsl >= 0) {
                    gpu_jobs[n_gpu++] = {&vram_slots[vsl], sel_wts[k]};
                    stat_vram_hits++;
                    t_gpu_est += 0.015;
                    continue;
                }
                int hsl = exp_host_slot[il][e];
                if (hsl >= 0) {
                    hcands[n_hc++] = {e, hsl, sel_wts[k]};
                    continue;
                }
                cpu_jobs[n_cpu++] = {e, -1, sel_wts[k]};
                if (ram_cache.find(ExpertKey{il, e}) != ram_cache.end()) {
                    t_cpu_est += cpu_exp_ms;
                } else {
                    cpu_nvme_eids.push_back(e);
                    t_cpu_est += 0.90 + cpu_exp_ms;
                }
            }
            for (int i = 0; i < n_hc; ++i) {
                stat_host_hits++;
                if (t_gpu_est + pcie_exp_ms < t_cpu_est + cpu_exp_ms) {
                    gpu_jobs[n_gpu++] = {&host_slots[hcands[i].hsl], hcands[i].wt};
                    t_gpu_est += pcie_exp_ms;
                } else {
                    cpu_jobs[n_cpu++] = {hcands[i].eid, hcands[i].hsl, hcands[i].wt};
                    t_cpu_est += cpu_exp_ms;
                }
            }

            // --- SUBMIT 2 (ASYNC): Shared Expert + GPU Routed Experts || CPU AVX-512 in parallel! ---
            vk.begin_chain_gpu();
            vk.record_gemv_op({L.w_sh_gate, X_XN, Y_PROJ, 0u, 1.0f});
            vk.record_gemv_op({L.w_sh_up,   X_XN, Y_AUX2, 0u, 1.0f});
            for (int k = 0; k < n_gpu; ++k) {
                const Ling3Slot& sl = *gpu_jobs[k].sl;
                VkMat mg{sl.slab_id, sl.off_u32, (uint32_t)MI, (uint32_t)H, L.gate_exps.ggml_type};
                VkMat mu{sl.slab_id, sl.off_u32 + L.up_u32, (uint32_t)MI, (uint32_t)H, L.up_exps.ggml_type};
                uint32_t off = (uint32_t)SI + (uint32_t)(k * MI);
                vk.record_gemv_op({mg, X_XN, Y_PROJ + off, 0u, 1.0f});
                vk.record_gemv_op({mu, X_XN, Y_AUX2 + off, 0u, 1.0f});
            }
            vk.cmd_compute_barrier();

            // Exact separate clamp limits for Shared Expert vs Routed Experts!
            record_ling3_op(7u, Y_PROJ, Y_AUX2, X_SWI, (uint32_t)SI, 0u, 0u, 0u, L.clamp_shexp, ((uint32_t)SI + 127u) / 128u);
            if (n_gpu > 0) {
                uint32_t rm = (uint32_t)(n_gpu * MI);
                record_ling3_op(7u, Y_PROJ + (uint32_t)SI, Y_AUX2 + (uint32_t)SI, X_SWI + (uint32_t)SI,
                                rm, 0u, 0u, 0u, L.clamp_exp, (rm + 127u) / 128u);
            }
            vk.cmd_compute_barrier();

            vk.record_gemv_op({L.w_sh_down, X_SWI, Y_SUB, 0u, 1.0f});
            for (int k = 0; k < n_gpu; ++k) {
                const Ling3Slot& sl = *gpu_jobs[k].sl;
                VkMat md{sl.slab_id, sl.off_u32 + L.dn_u32, (uint32_t)H, (uint32_t)MI, L.down_exps.ggml_type};
                vk.record_gemv_op({md, X_SWI + (uint32_t)SI + (uint32_t)(k * MI),
                                   Y_SUB + (uint32_t)((k + 1) * H), 0u, gpu_jobs[k].wt});
            }
            vk.cmd_compute_barrier();
            if (n_gpu > 0) {
                vk.record_elem((uint32_t)(1 + n_gpu), (uint32_t)H, Y_SUB, (uint32_t)H, 4u);
                vk.cmd_compute_barrier();
            }
            record_ling3_op(8u, X_H, Y_SUB, (uint32_t)H, 0u, 0u, 0u, 0u, 1.0f, ((uint32_t)H + 127u) / 128u);
            vk.submit_chain_no_readback();

            if (n_cpu > 0) {
                std::unordered_map<int, const uint8_t*> cold_ptrs;
                if (!cpu_nvme_eids.empty()) prefetch_ram_experts(il, cpu_nvme_eids, cold_ptrs);
                vp_h.prepare(xn_cpu.data(), H);
                eval_cpu_experts_fused(il, cpu_jobs, n_cpu, vp_h, pending_cpu_acc.data(), cold_ptrs.empty() ? nullptr : &cold_ptrs);
                has_pending_cpu = true;
            }
            vk.wait_fence();
        }

        if (logits_out) {
            if (has_pending_cpu) {
                vk.begin_chain_opt_upload(pending_cpu_acc.data(), X_SWI, H);
                record_ling3_op(8u, X_H, X_SWI, (uint32_t)H, 4u, 0u, 0u, 0u, 1.0f, ((uint32_t)H + 127u) / 128u);
                vk.cmd_compute_barrier();
            } else {
                vk.begin_chain_gpu();
            }
            record_ling3_op(6u, X_H, X_XN, aux_out_norm, (uint32_t)H, 0u, 1u, 0u, lcfg.rms_eps, 1u);
            vk.cmd_compute_barrier();
            vk.record_gemv_op({lm_head, X_XN, 0u, 0u, 1.0f});
            vk.submit_chain(0u, lcfg.n_vocab);
            vk.wait_fence();
            logits_out->resize(lcfg.n_vocab);
            std::memcpy(logits_out->data(), vk.b_io.mapped, (size_t)lcfg.n_vocab * 4);
        }
    }

    // =========================================================================
    // TRUE LAYER-MAJOR DUAL-BRAIN PREFILL (B=64 Dense + Full-Prompt Grouped MoE)
    // =========================================================================
    bool prefill_layer_major(const int* tok_ids, int n_pf,
                             const std::function<bool(int, int)>& on_pf,
                             std::vector<float>* last_logits_out) {
        if (n_pf <= 0) return true;
        if (n_pf == 1) {
            forward_one(tok_ids[0], 0, last_logits_out);
            if (on_pf && !on_pf(1, 1)) return false;
            return true;
        }
        const int H = lcfg.n_embd, MI = lcfg.n_ff_exp, SI = lcfg.n_ff_shexp, DI = lcfg.n_ff_dense;

        for (int sidx : scratch_slots) {
            auto& sl = vram_slots[sidx];
            if (sl.owner_layer >= 0) {
                exp_vram_slot[sl.owner_layer][sl.owner_eid] = -1;
                sl.owner_layer = -1;
                sl.owner_eid = -1;
            }
        }

        std::vector<uint8_t> blk_g[2], blk_u[2], blk_d[2];
        for (int b = 0; b < 2; ++b) {
            blk_g[b].resize((size_t)PREFILL_BLK_EXPS * max_gate_raw_b);
            blk_u[b].resize((size_t)PREFILL_BLK_EXPS * max_up_raw_b);
            blk_d[b].resize((size_t)PREFILL_BLK_EXPS * max_down_raw_b);
        }

        for (int pos0 = 0; pos0 < n_pf; pos0 += PREFILL_SUPER_CHUNK) {
            const int P = std::min(PREFILL_SUPER_CHUNK, n_pf - pos0);
            const bool is_last_super = (pos0 + P == n_pf);

            std::vector<float> h_all((size_t)P * H);
            for (int p = 0; p < P; ++p) load_token_embd(tok_ids[pos0 + p], h_all.data() + (size_t)p * H);

            std::vector<float> xn_all((size_t)P * H);
            std::vector<float> rout_all((size_t)P * lcfg.n_expert);
            std::vector<VecPrep> vp_all(P);
            std::vector<float> tmp_x;
            std::vector<float> exp_mid;
            std::vector<VecPrep> vp_mid;

            for (int il = 0; il < lcfg.n_layer; ++il) {
                const auto& L = layers[il];

                // --- PHASE A: Batched Dense GPU (B=64 chunks) across all P tokens ---
                for (int b0 = 0; b0 < P; b0 += MAX_BATCH) {
                    const int B = std::min(MAX_BATCH, P - b0);
                    const uint32_t bh = (uint32_t)(B * H);

                    vk.begin_chain_opt_upload(h_all.data() + (size_t)b0 * H, X_H, bh);
                    record_mixer(il, pos0 + b0, B);

                    if (L.is_dense_ffn) {
                        if (B == 1) {
                            vk.record_gemv_op({L.w_dense_gate, X_XN, Y_PROJ, 0u, 1.0f});
                            vk.record_gemv_op({L.w_dense_up,   X_XN, Y_AUX1, 0u, 1.0f});
                        } else {
                            vk.record_gemm_op(L.w_dense_gate, X_XN, Y_PROJ, (uint32_t)B, (uint32_t)H, (uint32_t)DI);
                            vk.record_gemm_op(L.w_dense_up,   X_XN, Y_AUX1, (uint32_t)B, (uint32_t)H, (uint32_t)DI);
                        }
                        vk.cmd_compute_barrier();
                        const uint32_t bdi = (uint32_t)(B * DI);
                        record_ling3_op(7u, Y_PROJ, Y_AUX1, X_SWI, bdi, 0u, 0u, 0u, L.clamp_shexp, (bdi + 127u) / 128u);
                        vk.cmd_compute_barrier();
                        if (B == 1) vk.record_gemv_op({L.w_dense_down, X_SWI, Y_SUB, 0u, 1.0f});
                        else        vk.record_gemm_op(L.w_dense_down, X_SWI, Y_SUB, (uint32_t)B, (uint32_t)DI, (uint32_t)H);
                        vk.cmd_compute_barrier();
                        record_ling3_op(8u, X_H, Y_SUB, bh, 0u, 0u, 0u, 0u, 1.0f, (bh + 127u) / 128u);
                        vk.submit_chain_x_read(X_H, bh);
                        vk.wait_fence();
                        std::memcpy(h_all.data() + (size_t)b0 * H, vk.b_io.mapped, (size_t)bh * 4);
                        continue;
                    }

                    // MoE layer: Router + Shared Expert (direct residual add on GPU!)
                    if (B == 1) {
                        vk.record_gemv_op({L.w_router,  X_XN, Y_ROUT, 0u, 1.0f});
                        vk.record_gemv_op({L.w_sh_gate, X_XN, Y_PROJ, 0u, 1.0f});
                        vk.record_gemv_op({L.w_sh_up,   X_XN, Y_AUX2, 0u, 1.0f});
                    } else {
                        vk.record_gemm_op(L.w_router,  X_XN, Y_ROUT, (uint32_t)B, (uint32_t)H, (uint32_t)lcfg.n_expert);
                        vk.record_gemm_op(L.w_sh_gate, X_XN, Y_PROJ, (uint32_t)B, (uint32_t)H, (uint32_t)SI);
                        vk.record_gemm_op(L.w_sh_up,   X_XN, Y_AUX2, (uint32_t)B, (uint32_t)H, (uint32_t)SI);
                    }
                    vk.cmd_compute_barrier();
                    const uint32_t bsi = (uint32_t)(B * SI);
                    record_ling3_op(7u, Y_PROJ, Y_AUX2, X_SWI, bsi, 0u, 0u, 0u, L.clamp_shexp, (bsi + 127u) / 128u);
                    vk.cmd_compute_barrier();
                    if (B == 1) vk.record_gemv_op({L.w_sh_down, X_SWI, Y_SUB, 0u, 1.0f});
                    else        vk.record_gemm_op(L.w_sh_down, X_SWI, Y_SUB, (uint32_t)B, (uint32_t)SI, (uint32_t)H);
                    vk.cmd_compute_barrier();
                    record_ling3_op(8u, X_H, Y_SUB, bh, 0u, 0u, 0u, 0u, 1.0f, (bh + 127u) / 128u);

                    const size_t rout_n = (size_t)B * lcfg.n_expert;
                    vk.submit_chain_four_reads(Y_ROUT, rout_n, X_XN, bh, 0u, 0u, X_H, bh);
                    vk.wait_fence();

                    const float* io = (const float*)vk.b_io.mapped;
                    std::memcpy(rout_all.data() + (size_t)b0 * lcfg.n_expert, io, rout_n * 4);
                    std::memcpy(xn_all.data()   + (size_t)b0 * H, io + rout_n, (size_t)bh * 4);
                    std::memcpy(h_all.data()    + (size_t)b0 * H, io + rout_n + bh, (size_t)bh * 4);
                }

                if (L.is_dense_ffn) {
                    if (on_pf) {
                        int done_est = pos0 + (int)(((long long)(il + 1) * P) / lcfg.n_layer);
                        if (!on_pf(done_est, n_pf)) return false;
                    }
                    continue;
                }

                // --- PHASE B: Group ALL P*8 routed assignments into 512 buckets & plan 32-expert NVMe blocks ---
                const uint32_t tg = L.gate_exps.ggml_type, tu = L.up_exps.ggml_type, td = L.down_exps.ggml_type;
                const size_t rbg = row_bytes(tg, H), rbu = row_bytes(tu, H), rbd = row_bytes(td, MI);
                const float clamp_lim = L.clamp_exp;

                std::vector<std::vector<std::pair<int, float>>> buckets(lcfg.n_expert);
                for (int p = 0; p < P; ++p) {
                    int ns = 0, ids[16]; float wts[16];
                    route_ling_noaux_tc(il, rout_all.data() + (size_t)p * lcfg.n_expert, ns, ids, wts);
                    for (int k = 0; k < ns; ++k) {
                        buckets[ids[k]].push_back({p, wts[k]});
                        exp_hits[il][ids[k]]++;
                    }
                }

                struct BlockPlan {
                    int e0 = 0, e1 = 0;
                    std::vector<int> active;
                    std::vector<int> disk_eids;
                    bool contiguous = false;
                };
                std::vector<BlockPlan> plans;
                plans.reserve((lcfg.n_expert + PREFILL_BLK_EXPS - 1) / PREFILL_BLK_EXPS);
                for (int e0 = 0; e0 < lcfg.n_expert; e0 += PREFILL_BLK_EXPS) {
                    int e1 = std::min(lcfg.n_expert, e0 + PREFILL_BLK_EXPS);
                    BlockPlan bp;
                    bp.e0 = e0; bp.e1 = e1;
                    for (int e = e0; e < e1; ++e) {
                        if (buckets[e].empty()) continue;
                        bp.active.push_back(e);
                        if (exp_vram_slot[il][e] < 0 && exp_host_slot[il][e] < 0 &&
                            ram_cache.find(ExpertKey{il, e}) == ram_cache.end()) {
                            bp.disk_eids.push_back(e);
                        }
                    }
                    if (!bp.active.empty()) {
                        bp.contiguous = ((int)bp.disk_eids.size() >= 6);
                        plans.push_back(std::move(bp));
                    }
                }

                auto launch_block_io = [&](int pi, int buf_idx) -> std::thread {
                    if (plans[pi].disk_eids.empty()) return std::thread{};
                    return std::thread([&, pi, buf_idx]() {
                        const auto& bp = plans[pi];
                        if (bp.contiguous) {
                            int cnt = bp.e1 - bp.e0;
                            shards.read_contiguous_parallel(L.gate_exps, blk_g[buf_idx].data(), (uint64_t)bp.e0 * L.gate_raw_b, (size_t)cnt * L.gate_raw_b, 4, 2ULL * 1024 * 1024);
                            shards.read_contiguous_parallel(L.up_exps,   blk_u[buf_idx].data(), (uint64_t)bp.e0 * L.up_raw_b,   (size_t)cnt * L.up_raw_b,   4, 2ULL * 1024 * 1024);
                            shards.read_contiguous_parallel(L.down_exps, blk_d[buf_idx].data(), (uint64_t)bp.e0 * L.down_raw_b, (size_t)cnt * L.down_raw_b, 4, 2ULL * 1024 * 1024);
                        } else {
                            std::vector<SliceReq> reqs;
                            reqs.reserve(bp.disk_eids.size() * 3);
                            for (int eid : bp.disk_eids) {
                                size_t oi = (size_t)(eid - bp.e0);
                                reqs.push_back({&L.gate_exps, blk_g[buf_idx].data() + oi * L.gate_raw_b, (uint64_t)eid * L.gate_raw_b, L.gate_raw_b});
                                reqs.push_back({&L.up_exps,   blk_u[buf_idx].data() + oi * L.up_raw_b,   (uint64_t)eid * L.up_raw_b,   L.up_raw_b});
                                reqs.push_back({&L.down_exps, blk_d[buf_idx].data() + oi * L.down_raw_b, (uint64_t)eid * L.down_raw_b, L.down_raw_b});
                            }
                            shards.read_slices_parallel(reqs.data(), (int)reqs.size());
                        }
                    });
                };

                bool vp_ready = false;
                struct CpuPrefJob { int eid; const uint8_t *gp, *up, *dp; };
                struct GpuPrefJob { int eid; int kind; const Ling3Slot* res_sl; const uint8_t *gp, *up, *dp; };

                auto run_one_cpu_expert = [&](const CpuPrefJob& cj) {
                    if (!vp_ready) {
                        pool.run([&](int tid, int nt) {
                            for (int p = tid; p < P; p += nt) vp_all[p].prepare(xn_all.data() + (size_t)p * H, H);
                        });
                        vp_ready = true;
                    }
                    const auto& bk = buckets[cj.eid];
                    const int M = (int)bk.size();
                    exp_mid.resize((size_t)M * MI);
                    vp_mid.resize(M);

                    pool.run([&](int tid, int nt) {
                        int r0 = (tid * MI) / nt, r1 = ((tid + 1) * MI) / nt;
                        const VecPrep* mvps[8];
                        float gs[8], us[8];
                        for (int r = r0; r < r1; ++r) {
                            const uint8_t* gr = cj.gp + (size_t)r * rbg;
                            const uint8_t* ur = cj.up + (size_t)r * rbu;
                            for (int m0 = 0; m0 < M; m0 += 8) {
                                int bm = std::min(8, M - m0);
                                for (int k = 0; k < bm; ++k) mvps[k] = &vp_all[bk[m0 + k].first];
                                detail::dot2M_ling_row(gr, tg, ur, tu, mvps, bm, gs, us);
                                for (int k = 0; k < bm; ++k) {
                                    exp_mid[(size_t)(m0 + k) * MI + r] = detail::ling_swiglu(gs[k], us[k], clamp_lim);
                                }
                            }
                        }
                    });
                    if (M >= 8) {
                        pool.run([&](int tid, int nt) {
                            for (int m = tid; m < M; m += nt) vp_mid[m].prepare(exp_mid.data() + (size_t)m * MI, MI);
                        });
                    } else {
                        for (int m = 0; m < M; ++m) vp_mid[m].prepare(exp_mid.data() + (size_t)m * MI, MI);
                    }
                    pool.run([&](int tid, int nt) {
                        int r0 = ((tid * H) / nt) & ~1;
                        int r1 = ((tid + 1) == nt) ? H : ((((tid + 1) * H) / nt) & ~1);
                        const VecPrep* mvps[8];
                        float d0s[8], d1s[8];
                        int r = r0;
                        for (; r + 1 < r1; r += 2) {
                            const uint8_t* dp0 = cj.dp + (size_t)r * rbd;
                            const uint8_t* dp1 = cj.dp + (size_t)(r + 1) * rbd;
                            for (int m0 = 0; m0 < M; m0 += 8) {
                                int bm = std::min(8, M - m0);
                                for (int k = 0; k < bm; ++k) mvps[k] = &vp_mid[m0 + k];
                                detail::dot2M_ling_row(dp0, td, dp1, td, mvps, bm, d0s, d1s);
                                for (int k = 0; k < bm; ++k) {
                                    float* hb = h_all.data() + (size_t)bk[m0 + k].first * H;
                                    float wt = bk[m0 + k].second;
                                    hb[r]     += wt * d0s[k];
                                    hb[r + 1] += wt * d1s[k];
                                }
                            }
                        }
                        if (r < r1) {
                            const uint8_t* drp = cj.dp + (size_t)r * rbd;
                            for (int m = 0; m < M; ++m) {
                                h_all[(size_t)bk[m].first * H + r] += bk[m].second * detail::dot_ling_row(drp, td, vp_mid[m], false);
                            }
                        }
                    });
                };

                // --- PHASE C: Double-Buffered Async NVMe I/O + Overlapped Dual-Brain GPU||CPU MoE ---
                std::thread io_thr;
                int pref_pi = -1, pref_buf = 0;
                for (int pi = 0; pi < (int)plans.size(); ++pi) {
                    if (!plans[pi].disk_eids.empty()) {
                        pref_pi = pi; pref_buf = 0;
                        io_thr = launch_block_io(pi, pref_buf);
                        break;
                    }
                }

                for (int pi = 0; pi < (int)plans.size(); ++pi) {
                    const auto& bp = plans[pi];
                    int cur_buf = (pref_pi == pi) ? pref_buf : (pi & 1);
                    if (!bp.disk_eids.empty()) {
                        if (pref_pi == pi && io_thr.joinable()) {
                            io_thr.join();
                            pref_pi = -1;
                        } else {
                            if (io_thr.joinable()) { io_thr.join(); pref_pi = -1; }
                            std::thread sio = launch_block_io(pi, cur_buf);
                            if (sio.joinable()) sio.join();
                        }
                        stat_nvme_reads += bp.disk_eids.size();
                    }
                    if (!io_thr.joinable()) {
                        for (int npi = pi + 1; npi < (int)plans.size(); ++npi) {
                            if (!plans[npi].disk_eids.empty()) {
                                pref_pi = npi; pref_buf = 1 - cur_buf;
                                io_thr = launch_block_io(npi, pref_buf);
                                break;
                            }
                        }
                    }

                    std::vector<GpuPrefJob> gpu_jobs;
                    std::vector<CpuPrefJob> cpu_jobs;
                    gpu_jobs.reserve(bp.active.size());
                    cpu_jobs.reserve(bp.active.size());
                    int stream_split = 0;

                    for (int eid : bp.active) {
                        const int M = (int)buckets[eid].size();
                        int vsl = exp_vram_slot[il][eid];
                        if (vsl >= 0) {
                            stat_vram_hits += (uint64_t)M;
                            gpu_jobs.push_back({eid, 0, &vram_slots[vsl], nullptr, nullptr, nullptr});
                            continue;
                        }
                        int hsl = exp_host_slot[il][eid];
                        if (hsl >= 0) {
                            stat_host_hits += (uint64_t)M;
                            int hk = (M >= 12 && !scratch_slots.empty()) ? 1 : 0;
                            gpu_jobs.push_back({eid, hk, &host_slots[hsl], nullptr, nullptr, nullptr});
                            continue;
                        }
                        const uint8_t *gp = nullptr, *up = nullptr, *dp = nullptr;
                        auto rit = ram_cache.find(ExpertKey{il, eid});
                        if (rit != ram_cache.end()) {
                            stat_ram_hits += (uint64_t)M;
                            const uint8_t* raw = rit->second.data.raw.data();
                            gp = raw; up = raw + L.gate_raw_b; dp = raw + L.gate_raw_b + L.up_raw_b;
                        } else {
                            size_t oi = (size_t)(eid - bp.e0);
                            gp = blk_g[cur_buf].data() + oi * L.gate_raw_b;
                            up = blk_u[cur_buf].data() + oi * L.up_raw_b;
                            dp = blk_d[cur_buf].data() + oi * L.down_raw_b;
                            bool want_cache = in_boot_probe || (P < 128) || (M >= 2) || (ram_used_bytes + L.raw_b <= ram_cap_bytes);
                            if (want_cache && ram_used_bytes + L.raw_b <= ram_cap_bytes) {
                                Ling3RamExpert d;
                                d.raw.resize(L.raw_b);
                                std::memcpy(d.raw.data(), gp, L.gate_raw_b);
                                std::memcpy(d.raw.data() + L.gate_raw_b, up, L.up_raw_b);
                                std::memcpy(d.raw.data() + L.gate_raw_b + L.up_raw_b, dp, L.down_raw_b);
                                const uint8_t* ptr = admit_ram_expert(il, eid, std::move(d));
                                gp = ptr; up = ptr + L.gate_raw_b; dp = ptr + L.gate_raw_b + L.up_raw_b;
                            }
                        }
                        bool send_gpu = (M >= 6 && !scratch_slots.empty()) && ((stream_split & 1) == 0);
                        stream_split++;
                        if (send_gpu) gpu_jobs.push_back({eid, 2, nullptr, gp, up, dp});
                        else          cpu_jobs.push_back({eid, gp, up, dp});
                    }

                    struct WaveItem { int eid; const Ling3Slot* sl; int tok_start; int tok_cnt; };
                    struct WavePlan {
                        std::vector<WaveItem> items;
                        std::vector<std::pair<size_t, int>> stage_jobs;
                        std::vector<std::pair<size_t, int>> host_jobs;
                        int tot_m = 0;
                    };
                    std::vector<WavePlan> waves;
                    const size_t max_sc = scratch_slots.size();
                    size_t g_pos = 0;
                    int cur_sub_off = 0;
                    while (g_pos < gpu_jobs.size()) {
                        WavePlan wp;
                        size_t used_sc = 0;
                        while (g_pos < gpu_jobs.size()) {
                            const auto& gj = gpu_jobs[g_pos];
                            int full_m = (int)buckets[gj.eid].size();
                            int rem_m = full_m - cur_sub_off;
                            int take_m = std::min(rem_m, MAX_MOE_WAVE_TOKS - wp.tot_m);
                            if (take_m <= 0) break;
                            if ((gj.kind == 1 || gj.kind == 2) && used_sc >= max_sc) break;

                            const Ling3Slot* use_sl = gj.res_sl;
                            if (gj.kind == 1 || gj.kind == 2) {
                                int sc_idx = scratch_slots[used_sc++];
                                use_sl = &vram_slots[sc_idx];
                                if (gj.kind == 2) wp.stage_jobs.push_back({g_pos, sc_idx});
                                else              wp.host_jobs.push_back({g_pos, sc_idx});
                            }
                            wp.items.push_back({gj.eid, use_sl, cur_sub_off, take_m});
                            wp.tot_m += take_m;
                            cur_sub_off += take_m;
                            if (cur_sub_off >= full_m) { cur_sub_off = 0; g_pos++; }
                            if (wp.tot_m >= MAX_MOE_WAVE_TOKS) break;
                        }
                        if (!wp.items.empty()) waves.push_back(std::move(wp));
                        else break;
                    }

                    size_t cpu_idx = 0;
                    const size_t cpus_per_wave = waves.empty() ? cpu_jobs.size() : std::max<size_t>(1, (cpu_jobs.size() + waves.size() - 1) / waves.size());
                    uint8_t* stg = (uint8_t*)vk.b_stage.mapped;

                    for (size_t wi = 0; wi < waves.size(); ++wi) {
                        const auto& wp = waves[wi];
                        std::vector<VkDsv41Backend::SlabCopy> stage_copies;
                        std::vector<VkDsv41Backend::HostSlabCopy> host_copies;
                        if (!wp.stage_jobs.empty()) {
                            stage_copies.resize(wp.stage_jobs.size());
                            pool.run([&](int tid, int nt) {
                                for (size_t si = (size_t)tid; si < wp.stage_jobs.size(); si += (size_t)nt) {
                                    const auto& gj = gpu_jobs[wp.stage_jobs[si].first];
                                    const auto& sl = vram_slots[wp.stage_jobs[si].second];
                                    VkDeviceSize soff = (VkDeviceSize)si * exp_gpu_bytes;
                                    repack_expert_to_gpu_buf(il, gj.gp, gj.up, gj.dp, stg + soff);
                                    stage_copies[si] = {sl.slab_id, sl.off_bytes, soff, (VkDeviceSize)L.gpu_b};
                                }
                            });
                        }
                        for (const auto& hj : wp.host_jobs) {
                            const auto& gj = gpu_jobs[hj.first];
                            const auto& dst_sl = vram_slots[hj.second];
                            host_copies.push_back({gj.res_sl->slab_id, gj.res_sl->off_bytes, dst_sl.slab_id, dst_sl.off_bytes, (VkDeviceSize)L.gpu_b});
                        }

                        tmp_x.resize((size_t)wp.tot_m * H);
                        int cm = 0;
                        for (const auto& it : wp.items) {
                            const auto& bk = buckets[it.eid];
                            for (int j = 0; j < it.tok_cnt; ++j) {
                                std::memcpy(tmp_x.data() + (size_t)(cm++) * H,
                                            xn_all.data() + (size_t)bk[it.tok_start + j].first * H, (size_t)H * 4);
                            }
                        }

                        vk.begin_chain_with_slab_copies(stage_copies, host_copies, tmp_x.data(), X_MOE_IN, (size_t)wp.tot_m * H);
                        cm = 0;
                        for (const auto& it : wp.items) {
                            VkMat mg{it.sl->slab_id, it.sl->off_u32, (uint32_t)MI, (uint32_t)H, tg};
                            VkMat mu{it.sl->slab_id, it.sl->off_u32 + L.up_u32, (uint32_t)MI, (uint32_t)H, tu};
                            uint32_t xo = X_MOE_IN + (uint32_t)(cm * H);
                            uint32_t yo = (uint32_t)(cm * MI);
                            if (it.tok_cnt == 1) {
                                vk.record_gemv_op({mg, xo, Y_MOE_G + yo, 0u, 1.0f});
                                vk.record_gemv_op({mu, xo, Y_MOE_U + yo, 0u, 1.0f});
                            } else {
                                vk.record_gemm_op(mg, xo, Y_MOE_G + yo, (uint32_t)it.tok_cnt, (uint32_t)H, (uint32_t)MI);
                                vk.record_gemm_op(mu, xo, Y_MOE_U + yo, (uint32_t)it.tok_cnt, (uint32_t)H, (uint32_t)MI);
                            }
                            cm += it.tok_cnt;
                        }
                        vk.cmd_compute_barrier();
                        uint32_t swi_n = (uint32_t)(wp.tot_m * MI);
                        record_ling3_op(7u, Y_MOE_G, Y_MOE_U, X_MOE_SWI, swi_n, 0u, 0u, 0u, clamp_lim, (swi_n + 127u) / 128u);
                        vk.cmd_compute_barrier();
                        cm = 0;
                        for (const auto& it : wp.items) {
                            VkMat md{it.sl->slab_id, it.sl->off_u32 + L.dn_u32, (uint32_t)H, (uint32_t)MI, td};
                            uint32_t xo = X_MOE_SWI + (uint32_t)(cm * MI);
                            uint32_t yo = Y_MOE_OUT + (uint32_t)(cm * H);
                            if (it.tok_cnt == 1) vk.record_gemv_op({md, xo, yo, 0u, 1.0f});
                            else                 vk.record_gemm_op(md, xo, yo, (uint32_t)it.tok_cnt, (uint32_t)MI, (uint32_t)H);
                            cm += it.tok_cnt;
                        }
                        vk.submit_chain(Y_MOE_OUT, (size_t)wp.tot_m * H);

                        size_t target_cpu = std::min(cpu_jobs.size(), cpu_idx + cpus_per_wave);
                        while (cpu_idx < target_cpu) run_one_cpu_expert(cpu_jobs[cpu_idx++]);

                        vk.wait_fence();
                        const float* yout = (const float*)vk.b_io.mapped;
                        cm = 0;
                        for (const auto& it : wp.items) {
                            const auto& bk = buckets[it.eid];
                            for (int j = 0; j < it.tok_cnt; ++j) {
                                float* hb = h_all.data() + (size_t)bk[it.tok_start + j].first * H;
                                float wt = bk[it.tok_start + j].second;
                                const float* yp = yout + (size_t)(cm++) * H;
                                for (int i = 0; i < H; ++i) hb[i] += wt * yp[i];
                            }
                        }
                    }
                    while (cpu_idx < cpu_jobs.size()) run_one_cpu_expert(cpu_jobs[cpu_idx++]);
                }
                if (io_thr.joinable()) io_thr.join();

                if (on_pf) {
                    int done_est = pos0 + (int)(((long long)(il + 1) * P) / lcfg.n_layer);
                    if (!on_pf(done_est, n_pf)) return false;
                }
            }

            if (is_last_super && last_logits_out) {
                vk.begin_chain_opt_upload(h_all.data() + (size_t)(P - 1) * H, X_H, H);
                record_ling3_op(6u, X_H, X_XN, aux_out_norm, (uint32_t)H, 0u, 1u, 0u, lcfg.rms_eps, 1u);
                vk.cmd_compute_barrier();
                vk.record_gemv_op({lm_head, X_XN, 0u, 0u, 1.0f});
                vk.submit_chain(0u, lcfg.n_vocab);
                vk.wait_fence();
                last_logits_out->resize(lcfg.n_vocab);
                std::memcpy(last_logits_out->data(), vk.b_io.mapped, (size_t)lcfg.n_vocab * 4);
            }
        }
        return true;
    }

    double run_boot_probe() {
        auto tp0 = std::chrono::steady_clock::now();
        std::string probe_txt = format_chat({
            {"system", "You are a precise C++17 and Python software architect."},
            {"user", "Write C++17 namespace budget class RetryBudget with uint64_t overflow guards, "
                     "Python quicksort with unit tests, Rust async handler, and explain HTTP/1.1 JSON parsing."}
        }, false);
        probe_txt += "```cpp\n#include <cstdint>\n#include <vector>\n"
                     "namespace budget { class RetryBudget { public: bool allow(uint64_t now_ms); void record(uint64_t now_ms); }; }\n```\n"
                     "```python\ndef quicksort(arr):\n    if len(arr) <= 1: return arr\n    p = arr[len(arr)//2]\n"
                     "    return quicksort([x for x in arr if x < p]) + [x for x in arr if x == p] + quicksort([x for x in arr if x > p])\n```\n";
        auto ids = shards.tok.encode(probe_txt);
        if (ids.size() > 140) ids.resize(140);

        reset_state();
        in_boot_probe = true;
        prefill_layer_major(ids.data(), (int)ids.size(), nullptr, nullptr);
        in_boot_probe = false;
        reset_state();

        struct Cand { uint32_t hits; int il; int eid; };
        std::vector<Cand> cands;
        cands.reserve((size_t)(lcfg.n_layer - lcfg.leading_dense) * 96);
        for (int il = lcfg.leading_dense; il < lcfg.n_layer; ++il) {
            for (int e = 0; e < lcfg.n_expert; ++e) {
                if (exp_hits[il][e] > 0) cands.push_back({exp_hits[il][e], il, e});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.hits != b.hits) return a.hits > b.hits;
            return (a.il != b.il) ? (a.il < b.il) : (a.eid < b.eid);
        });

        size_t n_vram_avail = (vram_slots.size() > scratch_slots.size()) ? (vram_slots.size() - scratch_slots.size()) : vram_slots.size();
        size_t n_up = std::min(cands.size(), n_vram_avail);
        std::vector<std::tuple<int, int, int>> vjobs;
        vjobs.reserve(n_up);
        for (size_t i = 0; i < n_up; ++i) vjobs.emplace_back(cands[i].il, cands[i].eid, (int)i);
        batch_upload_to_vram(vjobs);

        std::vector<std::tuple<int, int, int>> hjobs;
        size_t h_idx = 0;
        for (size_t i = n_up; i < cands.size() && h_idx < host_slots.size(); ++i) {
            if (ram_cache.find(ExpertKey{cands[i].il, cands[i].eid}) != ram_cache.end()) {
                hjobs.emplace_back(cands[i].il, cands[i].eid, (int)(h_idx++));
            }
        }
        batch_promote_to_host(hjobs);
        host_clock_hand = (int)(h_idx % std::max<size_t>(1, host_slots.size()));

        stat_vram_hits = stat_host_hits = stat_ram_hits = stat_nvme_reads = 0;
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        std::printf("[LING3 PROBE] Warmed %zu/%zu Tier-0 VRAM + %zu/%zu Tier-1 HostGPU hot experts in %.2fs (VmRSS=%.2f GiB)\n",
                    n_up, vram_slots.size(), h_idx, host_slots.size(), dt, orochi::tiered::current_rss_gib());
        std::fflush(stdout);
        return dt;
    }

    void refresh_adaptive_vram(int max_swaps = 512) {
        if ((int)vram_slots.size() <= vram_protected_cnt) return;
        struct Cand { uint32_t hits; int il; int eid; };
        std::vector<Cand> cands;
        for (int il = lcfg.leading_dense; il < lcfg.n_layer; ++il) {
            for (int e = 0; e < lcfg.n_expert; ++e) {
                if (exp_hits[il][e] >= 2 && exp_vram_slot[il][e] < 0) {
                    if (ram_cache.find(ExpertKey{il, e}) != ram_cache.end() || exp_host_slot[il][e] >= 0)
                        cands.push_back({exp_hits[il][e], il, e});
                }
            }
        }
        if (cands.empty()) return;
        int adapt_n = (int)vram_slots.size() - vram_protected_cnt;
        int n_take = std::min((int)cands.size(), std::min(max_swaps, adapt_n));
        int n_sort = std::min((int)cands.size(), n_take + 2048);
        std::partial_sort(cands.begin(), cands.begin() + n_sort, cands.end(),
                          [](const Cand& a, const Cand& b) { return a.hits > b.hits; });

        std::vector<std::tuple<int, int, int>> vjobs;
        vjobs.reserve(n_take);
        std::vector<uint8_t> slot_claimed(vram_slots.size(), 0);
        std::vector<int> free_adapt;
        for (int s = vram_protected_cnt; s < (int)vram_slots.size(); ++s) {
            if (vram_slots[s].owner_layer < 0) free_adapt.push_back(s);
        }
        size_t fi = 0;
        int ci = 0;
        for (; ci < n_take; ++ci) {
            int slot_i = -1;
            if (fi < free_adapt.size()) {
                slot_i = free_adapt[fi++];
            } else {
                for (int tries = 0; tries < adapt_n; ++tries) {
                    int cand_s = vram_protected_cnt + ((vram_clock_hand - vram_protected_cnt) % adapt_n);
                    vram_clock_hand = vram_protected_cnt + ((cand_s - vram_protected_cnt + 1) % adapt_n);
                    if (slot_claimed[cand_s]) continue;
                    const auto& sl = vram_slots[cand_s];
                    if (sl.owner_layer >= 0 && exp_hits[sl.owner_layer][sl.owner_eid] >= cands[ci].hits) continue;
                    slot_i = cand_s;
                    break;
                }
                if (slot_i < 0) continue;
            }
            slot_claimed[slot_i] = 1;
            vjobs.emplace_back(cands[ci].il, cands[ci].eid, slot_i);
        }
        batch_upload_to_vram(vjobs);

        if (!host_slots.empty()) {
            std::vector<int> free_host;
            for (int hs = 0; hs < (int)host_slots.size(); ++hs) {
                if (host_slots[hs].owner_layer < 0) free_host.push_back(hs);
            }
            std::vector<std::tuple<int, int, int>> hjobs;
            size_t fhi = 0;
            int evicts = 0;
            for (int i = ci; i < n_sort; ++i) {
                int il = cands[i].il, e = cands[i].eid;
                if (exp_vram_slot[il][e] >= 0 || exp_host_slot[il][e] >= 0) continue;
                if (ram_cache.find(ExpertKey{il, e}) == ram_cache.end()) continue;
                int hs = -1;
                if (fhi < free_host.size()) {
                    hs = free_host[fhi++];
                } else if (evicts < 256) {
                    hs = host_clock_hand;
                    host_clock_hand = (host_clock_hand + 1) % (int)host_slots.size();
                    if (host_slots[hs].owner_layer >= 0 &&
                        exp_hits[host_slots[hs].owner_layer][host_slots[hs].owner_eid] >= cands[i].hits) continue;
                    evicts++;
                } else {
                    break;
                }
                hjobs.emplace_back(il, e, hs);
            }
            batch_promote_to_host(hjobs);
        }
    }

    bool is_stop_tok(int tid) const {
        return tid == eos_id1 || tid == eos_id2;
    }

    int sample_token(const std::vector<float>& logits, std::mt19937_64& rng) const {
        return orochi::tiered::sample_token_clean(logits, samp_temp, samp_top_k, samp_top_p, eos_id1, rng);
    }

    std::string generate_stream(const std::string& fprompt, int max_tok,
                                std::function<bool(const std::string&, int, double)> on_piece,
                                std::function<bool(int, int)> on_pf,
                                double& pf_tps, double& dec_tps,
                                int& gtok, int* ptok = nullptr,
                                bool* hit_eos = nullptr) {
        auto ids = shards.tok.encode(fprompt);
        if (ids.empty()) ids.push_back(lcfg.bos_id);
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

        refresh_adaptive_vram(512);

        std::mt19937_64 rng(0x4C494E473330ULL ^ (uint64_t)n_pf);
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
        std::printf("[LING3 DONE] pf=%d tok (%.1f tok/s, %.2fs) | dec=%d tok (%.2f tok/s) | Tier0=%.1f%% Host=%.1f%% RAM=%.1f%% NVMe=%llu | VRAM=%.2f GiB | VmRSS=%.2f GiB\n",
                    n_pf, pf_tps, pf_sec, gen_tok, dec_tps,
                    tot_e ? 100.0 * (double)stat_vram_hits / tot_e : 0.0,
                    tot_e ? 100.0 * (double)stat_host_hits / tot_e : 0.0,
                    tot_e ? 100.0 * (double)stat_ram_hits / tot_e : 0.0,
                    (unsigned long long)stat_nvme_reads, vram_gib(), orochi::tiered::current_rss_gib());
        std::fflush(stdout);
        if (gen_tok >= 16) refresh_adaptive_vram(256);
        return full_out;
    }

    // Kernel Self-Test: verifies Q4_K, Q6_K (raw + gpu_packed), Q5_0(->BF16), F32 router on real Ling-3.0-Flash tensors!
    bool run_kernel_selftest() {
        std::printf("[LING3 SELFTEST] Verifying exact math across Q4_K, Q6_K, Q5_0->BF16, F32, GPU GEMV/GEMM & CPU SIMD...\n");
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        bool all_ok = true;

        auto test_mat = [&](const char* label, const VkMat& mat, const TensorLoc& loc, uint64_t rel_off, int test_N, int K, bool check_cpu_gpu_packed = false) {
            std::vector<float> x(K);
            for (int i = 0; i < K; ++i) x[i] = dist(rng);
            size_t rb = row_bytes(loc.ggml_type, K);
            std::vector<uint8_t> raw((size_t)test_N * rb);
            shards.read_tensor_slice(loc, raw.data(), rel_off, raw.size());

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

            std::vector<float> x4(4 * K);
            for (int b = 0; b < 4; ++b) std::memcpy(x4.data() + b * K, x.data(), (size_t)K * 4);
            vk.begin_chain_opt_upload(x4.data(), 0u, (size_t)4 * K);
            vk.record_gemm_op(sub, 0u, 0u, 4u, (uint32_t)K, (uint32_t)test_N);
            vk.submit_chain(0u, (size_t)4 * test_N);
            vk.wait_fence();
            std::vector<float> y_gm(test_N, 0.0f);
            std::memcpy(y_gm.data(), (const float*)vk.b_io.mapped + 3 * test_N, (size_t)test_N * 4);

            VecPrep vp; vp.prepare(x.data(), K);
            std::vector<float> y_cpu(test_N, 0.0f);
            for (int r = 0; r + 1 < test_N; r += 2) {
                detail::dot2_ling_row(raw.data() + (size_t)r * rb, loc.ggml_type,
                                      raw.data() + (size_t)(r + 1) * rb, loc.ggml_type,
                                      vp, false, y_cpu[r], y_cpu[r + 1]);
            }

            double epack = 0.0;
            if (check_cpu_gpu_packed) {
                std::vector<uint8_t> gpak;
                VkDsv41Backend::repack_for_gpu(raw.data(), loc.ggml_type, (uint32_t)test_N, (uint32_t)K, gpak);
                size_t grb = gpu_row_bytes(loc.ggml_type, K);
                std::vector<float> y_gp(test_N, 0.0f);
                for (int r = 0; r < test_N; ++r) {
                    y_gp[r] = detail::dot_ling_row(gpak.data() + (size_t)r * grb, loc.ggml_type, vp, true);
                }
                double num = 0.0, den = 1e-12;
                for (int r = 0; r < test_N; ++r) {
                    double d = (double)y_gp[r] - (double)ref[r];
                    num += d * d; den += (double)ref[r] * (double)ref[r];
                }
                epack = std::sqrt(num / den);
            }

            auto rel_err = [&](const std::vector<float>& y) {
                double num = 0.0, den = 1e-12;
                for (int r = 0; r < test_N; ++r) {
                    double d = (double)y[r] - (double)ref[r];
                    num += d * d; den += (double)ref[r] * (double)ref[r];
                }
                return std::sqrt(num / den);
            };
            double egv = rel_err(y_gv), egm = rel_err(y_gm), ecpu = rel_err(y_cpu);
            double tol_gpu = (loc.ggml_type == GGML_Q5_0) ? 5e-3 : 1e-4; // Q5_0->BF16 has ~2e-3 BF16 quant noise
            bool ok = (egv < tol_gpu) && (egm < tol_gpu) && (ecpu < 1e-4) && (epack < 1e-4);
            std::printf("  %-18s (type=%2u, N=%3d, K=%4d): GPU_GEMV=%.2e GPU_GEMM=%.2e CPU_RAW=%.2e CPU_GPAK=%.2e -> %s\n",
                        label, loc.ggml_type, test_N, K, egv, egm, ecpu, epack, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        };

        test_mat("Q6_K lm_head",     lm_head,            shards.tensors.at("output.weight"),          0, 64, 2560, true);
        test_mat("Q4_K blk0.attn_q", layers[0].w_q,      shards.tensors.at("blk.0.attn_q.weight"),    0, 64, 2560, true);
        test_mat("Q6_K blk0.attn_v", layers[0].w_v,      shards.tensors.at("blk.0.attn_v.weight"),    0, 64, 2560, true);
        test_mat("Q5_0->BF16 k_b",   layers[5].w_k_b,    shards.tensors.at("blk.5.attn_k_b.weight"),  0, 64, 128,  false);
        test_mat("Q4_K blk5.v_b",    layers[5].w_v_b,    shards.tensors.at("blk.5.attn_v_b.weight"),  0, 64, 512,  true);
        test_mat("F32 blk2.router",  layers[2].w_router, shards.tensors.at("blk.2.ffn_gate_inp.weight"), 0, 64, 2560, false);

        std::printf("[LING3 SELFTEST] Result: %s\n", all_ok ? "ALL PASSED" : "FAILED");
        std::fflush(stdout);
        return all_ok;
    }
};

} // namespace orochi::ling3
