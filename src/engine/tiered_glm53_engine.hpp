#pragma once
// tiered_glm53_engine.hpp — Native OROCHI Pure Vulkan 1.2 + AVX-512 4-Tier Engine for GLM-5.3-Flash (321B-A18B, glm5-next)
// Zero CUDA · Zero Python · Exact 45-Layer Hybrid Architecture:
//   - 34x KDA (Kimi Delta Attention, channel-wise decay gate_lower_bound=-5.0, causal conv1d K=4, L2 norm 1e-6, RMSNorm*sigmoid(g2))
//   - 11x NoPE-MLA (kv_lora=512, q_lora=1536, qk_hd=256, v_hd=256, ZERO RoPE!) + K-Pool DSA Lightning Indexer (kpool=4, top_k=2048+tail)
//   - Full mHC-4 (Manifold-Constrained Hyper-Connections, 20-iter Sinkhorn, hc_eps=1e-6, final 4-stream mean collapse)
//   - 3 Dense + 42 Sparse MoE (288E top-8 sigmoid noaux_tc scale=2.5 + 1 shared expert, clamped SwiGLU limit=10.0)
//   - Native Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / Q8_0 / IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS / IQ4_NL / Q1_0 / MXFP4 / BF16

#include "cpu_pool.hpp"
#include "gguf_shards.hpp"
#include "glm53_config_and_math.hpp"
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

namespace orochi::glm53 {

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
        case GGML_IQ3_XXS:
            return true;
        default:
            return false;
    }
}

static inline uint32_t effective_gpu_quant(uint32_t t) {
    if (is_native_gpu_quant(t)) return t;
    if (t == GGML_IQ4_NL || t == GGML_MXFP4 || t == GGML_IQ3_XXS ||
        t == GGML_IQ3_S  || t == GGML_IQ4_XS) {
        return GGML_Q4_0_GPU;
    }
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

static inline float dot_glm53_row(const uint8_t* src, uint32_t t, const VecPrep& vp) {
    return dot_row_quant(src, t, vp);
}

static inline void dot2_glm53_row(const uint8_t* s0, uint32_t t0, const uint8_t* s1, uint32_t t1,
                                  const VecPrep& vp, float& out0, float& out1) {
    dot2_row_quant(s0, t0, s1, t1, vp, out0, out1);
}

static inline void dot2M_glm53_row(const uint8_t* s0, uint32_t t0, const uint8_t* s1, uint32_t t1,
                                   const VecPrep* const* vps, int M, float* out0, float* out1) {
    dot2M_row_quant(s0, t0, s1, t1, vps, M, out0, out1);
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

struct Glm53Layer {
    bool is_kda = true;
    bool is_dense_ffn = false;
    bool has_indexer = false;
    int kda_idx = -1;
    int dsa_idx = -1;

    // Aux float offsets inside 32 MiB b_aux
    uint32_t aux_attn_norm   = 0; // [4096]
    uint32_t aux_ffn_norm    = 0; // [4096]
    uint32_t aux_hc_attn     = 0; // [scale(3) | base(24)] = 27 floats
    uint32_t aux_hc_ffn      = 0; // [scale(3) | base(24)] = 27 floats

    // KDA aux + state offsets (when is_kda)
    uint32_t aux_conv_q      = 0; // [8192 * 4]
    uint32_t aux_conv_k      = 0; // [8192 * 4]
    uint32_t aux_conv_v      = 0; // [8192 * 4]
    uint32_t aux_kda_pack    = 0; // [ssm_a(64) | dt_bias(8192) | ssm_norm(128) | gate_lb(1)]
    uint32_t kv_kda_state    = 0; // u32 offset in b_kv: [64 * 128 * 128]
    uint32_t kv_kda_conv_q   = 0; // u32 offset in b_kv: [8192 * 4]
    uint32_t kv_kda_conv_k   = 0; // u32 offset in b_kv: [8192 * 4]
    uint32_t kv_kda_conv_v   = 0; // u32 offset in b_kv: [8192 * 4]

    // NoPE-MLA + K-Pool Indexer aux + KV offsets (when !is_kda)
    uint32_t aux_q_a_norm    = 0; // [1536]
    uint32_t aux_kv_a_norm   = 0; // [512]
    uint32_t aux_idx_k_pack  = 0; // [k_norm.weight(128) | k_norm.bias(128)]
    uint32_t kv_mla_base     = 0; // u32 offset in b_kv: [max_ctx * 256] (512 FP16 latent = 256 u32/tok)

    // mHC-4 projection matrices
    VkMat w_hc_attn_fn;  // [24, 16384]
    VkMat w_hc_ffn_fn;   // [24, 16384]

    // KDA matrices
    VkMat w_q, w_k, w_v;           // [8192, 4096]
    VkMat w_f_a, w_f_b;            // [128, 4096], [8192, 128]
    VkMat w_g_a, w_g_b;            // [128, 4096], [8192, 128]
    VkMat w_beta;                  // [64, 4096]
    VkMat w_o;                     // [4096, 8192] (KDA) or [4096, 16384] (DSA)

    // NoPE-MLA matrices
    VkMat w_q_a;                   // [1536, 4096]
    VkMat w_q_b;                   // [16384, 1536]
    VkMat w_kv_a_mqa;              // [512, 4096]
    VkMat w_k_b;                   // [64 * 512, 256]
    VkMat w_v_b;                   // [64 * 256, 512]
    uint32_t kb_head_u32 = 0;
    uint32_t vb_head_u32 = 0;

    // K-Pool DSA Lightning Indexer weights
    VkMat w_idx_qb;                // [4096, 1536]
    VkMat w_idx_k;                 // [128, 4096]
    VkMat w_idx_proj;              // [32, 4096]
    VkMat w_idx_gate;              // [128, 4096]
    std::vector<float> idx_ape;    // [4 * 128] F32 on CPU (for exact 4-token pool compression)

    // Dense FFN (layers 0..2)
    VkMat w_dense_gate, w_dense_up, w_dense_down;

    // MoE layers (layers 3..44)
    VkMat w_router;                 // [288, 4096] F32
    std::vector<float> exp_probs_b; // [288] F32 on CPU
    VkMat w_sh_gate, w_sh_up, w_sh_down;

    // Routed MoE NVMe geometry (mixed-quant safe across all 42 MoE layers!)
    TensorLoc gate_exps, up_exps, down_exps;
    uint32_t gate_gpu_type = 0, up_gpu_type = 0, down_gpu_type = 0;
    size_t gate_raw_b = 0, up_raw_b = 0, down_raw_b = 0, raw_b = 0;
    size_t gate_gpu_b = 0, up_gpu_b = 0, down_gpu_b = 0, gpu_b = 0;
    uint32_t up_u32 = 0, dn_u32 = 0;
};

struct Glm53RamExpert {
    std::vector<uint8_t> raw; // contiguous [gate_raw | up_raw | down_raw]
};

struct Glm53Slot {
    int slab_id = -1;
    uint32_t off_u32 = 0;
    uint64_t off_bytes = 0;
    int owner_layer = -1;
    int owner_eid = -1;
};

// Per-DSA-layer CPU K-Pool Indexer state (stores completed FP16 pooled keys + pending incomplete pool buffer)
struct KPoolLayerState {
    std::vector<uint16_t> pooled_k_f16; // [n_complete_pools * 128] FP16
    std::vector<float> pend_k;          // up to kpool * 128 F32
    std::vector<float> pend_g;          // up to kpool * 128 F32
    int n_tokens = 0;
    int n_pools  = 0;

    void clear() {
        pooled_k_f16.clear();
        pend_k.clear();
        pend_g.clear();
        n_tokens = 0;
        n_pools = 0;
    }

    // Append B newly computed (ik, ig) vectors at sequential positions, compressing every completed group of kpool tokens!
    void append_tokens(const float* ik_all, const float* ig_all, int B,
                       const float* ape, int dim, int kpool) {
        if (B <= 0) return;
        std::vector<float> pooled_tmp(dim);
        for (int b = 0; b < B; ++b) {
            const float* ik = ik_all + (size_t)b * dim;
            const float* ig = ig_all + (size_t)b * dim;
            pend_k.insert(pend_k.end(), ik, ik + dim);
            pend_g.insert(pend_g.end(), ig, ig + dim);
            n_tokens++;
            if ((int)pend_k.size() >= kpool * dim) {
                kpool_compress_pool_f32(pend_k.data(), pend_g.data(), ape, pooled_tmp.data(), dim, kpool);
                size_t old_sz = pooled_k_f16.size();
                pooled_k_f16.resize(old_sz + (size_t)dim);
                f32_to_fp16_vec_glm53(pooled_tmp.data(), pooled_k_f16.data() + old_sz, dim);
                n_pools++;
                pend_k.clear();
                pend_g.clear();
            }
        }
    }
};

class TieredGlm53Engine {
public:
    static constexpr int MAX_BATCH           = 32;
    static constexpr int PREFILL_SUPER_CHUNK = 512;
    static constexpr int PREFILL_BLK_EXPS    = 32;
    static constexpr int MAX_MOE_WAVE_TOKS   = 256;

    // Proven non-overlapping b_x layouts (4,194,304 floats = 16 MiB)
    static constexpr uint32_t X_INPL    = 0u;        // [32, 16384]   =   524,288 (4 mHC streams)
    static constexpr uint32_t X_FLAT    = 524288u;   // [32, 16384]   =   524,288 (RMSNorm(inpL, 4*H))
    static constexpr uint32_t X_XN      = 1048576u;  // [32, 4096]    =   131,072 (pre-collapsed + norm)
    // KDA work area inside b_x:
    static constexpr uint32_t X_KDA_QKV = 1179648u;  // [3 * 32, 8192]=   786,432 (Q, K, V -> gated out at +0)
    static constexpr uint32_t X_KDA_FA  = 1966080u;  // [32, 128]     =     4,096
    static constexpr uint32_t X_KDA_GA  = 1970176u;  // [32, 128]     =     4,096
    // NoPE-MLA work area inside b_x (disjoint in time from KDA):
    static constexpr uint32_t X_QR      = 1179648u;  // [32, 1536]    =    49,152
    static constexpr uint32_t X_QNOPE   = 1228800u;  // [64, 32, 256] =   524,288
    static constexpr uint32_t X_OLAT    = 1753088u;  // [64, 32, 512] = 1,048,576
    static constexpr uint32_t X_AOUT    = 2801664u;  // [32, 16384]   =   524,288
    // FFN / MoE work area inside b_x:
    static constexpr uint32_t X_SWI     = 1179648u;  // Dense [32,12288]=393,216 | MoE decode [9,2048]=18,432
    static constexpr uint32_t X_CPU_ACC = 1572864u;  // [32, 4096]    =   131,072

    // Proven non-overlapping b_y layouts (4,194,304 floats = 16 MiB)
    // Persistent mHC-4 scratch safely parked near top of b_y:
    static constexpr uint32_t Y_MHC_RAW = 3932160u;  // [32, 24] = 768
    static constexpr uint32_t Y_MHC_ST  = 3936256u;  // [32, 24] = 768 ([pre(4)|post(4)|comb(16)])
    // KDA projections in b_y:
    static constexpr uint32_t Y_KDA_Q   = 0u;        // [32, 8192] = 262,144
    static constexpr uint32_t Y_KDA_K   = 262144u;   // [32, 8192] = 262,144
    static constexpr uint32_t Y_KDA_V   = 524288u;   // [32, 8192] = 262,144
    static constexpr uint32_t Y_KDA_G1  = 786432u;   // [32, 8192] = 262,144
    static constexpr uint32_t Y_KDA_G2  = 1048576u;  // [32, 8192] = 262,144
    static constexpr uint32_t Y_KDA_B   = 1310720u;  // [32, 64]   =   2,048
    static constexpr uint32_t Y_KDA_FA  = 1314816u;  // [32, 128]  =   4,096
    static constexpr uint32_t Y_KDA_GA  = 1318912u;  // [32, 128]  =   4,096
    // NoPE-MLA + K-Pool Indexer projections in b_y:
    static constexpr uint32_t Y_QALL    = 0u;        // [32, 16384]   =   524,288 | Dense/MoE gate
    static constexpr uint32_t Y_QABS    = 524288u;   // [64, 32, 512] = 1,048,576 | Dense/MoE up
    static constexpr uint32_t Y_KVA     = 1572864u;  // [32, 1536]    =    49,152 (q_a then kv_a[512])
    static constexpr uint32_t Y_OV      = 1638400u;  // [64, 32, 256] =   524,288
    static constexpr uint32_t Y_IDX_Q   = 2162688u;  // [32, 32, 128] =   131,072
    static constexpr uint32_t Y_IDX_K   = 2293760u;  // [32, 128]     =     4,096
    static constexpr uint32_t Y_IDX_G   = 2297856u;  // [32, 128]     =     4,096
    static constexpr uint32_t Y_IDX_W   = 2301952u;  // [32, 32]      =     1,024
    // Shared FFN / Router outputs in b_y:
    static constexpr uint32_t Y_ROUT    = 2359296u;  // [32, 288]     =     9,216
    static constexpr uint32_t Y_SUB     = 2621440u;  // [32, 4096]    =   131,072 | Decode [9, 4096]
    static constexpr uint32_t Y_SUB_ACC = 2883584u;  // [32, 4096]    =   131,072

    // Dedicated b_x / b_y layout for batched MoE prefill waves (256 token-slots/submit)
    static constexpr uint32_t X_MOE_IN  = 0u;        // [256, 4096] = 1,048,576
    static constexpr uint32_t X_MOE_SWI = 2097152u;  // [256, 2048] =   524,288
    static constexpr uint32_t Y_MOE_G   = 0u;        // [256, 2048] =   524,288
    static constexpr uint32_t Y_MOE_U   = 524288u;   // [256, 2048] =   524,288
    static constexpr uint32_t Y_MOE_OUT = 1048576u;  // [256, 4096] = 1,048,576

    // Dynamic K-Pool top-K + tail index table inside top 2 MiB of 32 MiB b_aux (float offset 7,864,320..8,388,607)
    static constexpr uint32_t AUX_TOPK_BASE = 7864320u; // 524,288 u32 slots (>= 32 * 2051 = 65,632)

    GgufShardSet shards;
    Glm53Config gcfg;
    VkDsv41Backend vk;
    CpuPool pool;

    std::vector<Glm53Layer> layers;
    TensorLoc tok_embd_loc;
    VkMat lm_head;
    uint32_t aux_out_norm = 0;
    uint64_t kv_kda_total_bytes = 0;
    int max_ctx_limit = 32768;
    int n_kda = 0, n_dsa = 0;

    // Dense slab tracking (supports 2 GiB VRAM slabs + graceful HostGPU spill on 16 GB consumer GPUs)
    std::vector<int> dense_slab_ids;
    uint64_t dense_vram_ceil = 0;
    size_t dense_host_spill_bytes = 0;

    // Per-DSA-layer CPU K-Pool Indexer state
    std::vector<KPoolLayerState> kpool_states;
    std::vector<uint32_t> scr_topk_u32;

    // Max expert byte geometry across all 42 MoE layers
    size_t exp_raw_bytes = 0;
    size_t exp_gpu_bytes = 0;
    size_t max_gate_raw_b = 0, max_up_raw_b = 0, max_down_raw_b = 0;

    // Reusable decode scratch
    std::vector<float> eval_mids;
    std::vector<VecPrep> eval_vms;
    std::vector<std::vector<uint8_t>> cold_scratch;

    // Tier-0 VRAM + Tier-1A Zero-Copy HostGPU expert slots
    std::vector<Glm53Slot> vram_slots;
    std::vector<Glm53Slot> host_slots;
    int vram_protected_cnt = 0;
    int vram_clock_hand = 0;
    bool all_exps_resident = false;
    int host_clock_hand = 0;
    std::vector<std::vector<int>> exp_vram_slot;
    std::vector<std::vector<int>> exp_host_slot;
    std::vector<std::vector<uint32_t>> exp_hits;

    // Tier-1B CPU Raw RAM LRU Cache (strictly bounded, zero duplication with VRAM/HostGPU)
    size_t ram_cap_bytes = (size_t)64ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t ram_used_bytes = 0;
    size_t ram_evict_cnt = 0;
    std::list<ExpertKey> ram_lru;
    struct RamEntry { Glm53RamExpert data; std::list<ExpertKey>::iterator it; };
    std::unordered_map<ExpertKey, RamEntry, ExpertKeyHash> ram_cache;

    // Clean sampler defaults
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

    void record_glm53_op(uint32_t op, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
                         uint32_t p4, uint32_t p5, uint32_t p6, float f0,
                         uint32_t gx, uint32_t gy = 1u, uint32_t gz = 1u) {
        vk.record_qwen35_op(op, p0, p1, p2, p3, p4, p5, p6, f0, gx, gy, gz);
    }

    VkMat upload_glm53_mat(const std::string& name, bool force_bf16 = false) {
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
              const unsigned char* glm53_spv, unsigned int glm53_len,
              int n_threads = 0,
              int max_ctx = 32768) {
        auto t0 = std::chrono::steady_clock::now();
        orochi::tiered::apply_ram_cap_mallopt();

        if (!shards.load(model_path, "none") || shards.shard_paths.empty()) {
            std::fprintf(stderr, "[GLM53 ERR] Failed loading GGUF shards from %s\n", model_path.c_str());
            return false;
        }
        if (!parse_glm53_gguf_meta(shards.shard_paths[0], gcfg)) {
            std::fprintf(stderr, "[GLM53 ERR] Failed parsing glm5-next metadata from %s (arch=%s)\n",
                         shards.shard_paths[0].c_str(), gcfg.arch.c_str());
            return false;
        }
        if (gcfg.hc_mult != 4) {
            std::fprintf(stderr, "[GLM53 ERR] Unsupported hc_mult=%d (expected 4)\n", gcfg.hc_mult);
            return false;
        }
        if ((int)shards.tok.vocab.size() > 0) gcfg.n_vocab = (int)shards.tok.vocab.size();

        // Count actual trunk decoder layers (cleanly excludes blk.45 MTP via nextn.eh_proj.weight!)
        int actual_layers = 0;
        while (shards.tensors.count("blk." + std::to_string(actual_layers) + ".attn_norm.weight") &&
               !shards.tensors.count("blk." + std::to_string(actual_layers) + ".nextn.eh_proj.weight")) {
            actual_layers++;
        }
        if (actual_layers <= 0) {
            std::fprintf(stderr, "[GLM53 ERR] No trunk decoder layers found in GGUF\n");
            return false;
        }
        gcfg.n_layer = actual_layers;
        gcfg.init_default_schedules();
        n_kda = gcfg.count_kda_layers();
        n_dsa = gcfg.count_dsa_layers();

        // Register all GLM-5.3-Flash special tokens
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

        // RAM cap: default 75% of host RAM (or 64 GiB fallback), overridable via OROCHI_RAM_CAP_MB
        ram_cap_bytes = (size_t)64ULL * 1024ULL * 1024ULL * 1024ULL;
        uint64_t host_ram = detail::host_total_ram_bytes();
        if (host_ram > 0) ram_cap_bytes = (size_t)((host_ram * 75ULL) / 100ULL);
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

        // Exact b_kv layout:
        //   [0 .. kda_state_u32): KDA FP32 states [n_kda * 64 * 128 * 128]
        //   [kda_state_u32 .. kda_state_u32 + kda_conv_u32): KDA conv1d Q/K/V states [n_kda * 3 * 8192 * 4]
        //   [kda_total_u32 .. total_kv_u32): NoPE-MLA FP16 latents [n_dsa * max_ctx * 256] (512 FP16 = 1024 B/tok/DSA-L!)
        const uint64_t d_in          = (uint64_t)gcfg.kda_d_inner();
        const uint64_t kda_state_u32 = (uint64_t)n_kda * (uint64_t)gcfg.n_head * 16384ULL;
        const uint64_t kda_conv_u32  = (uint64_t)n_kda * 3ULL * d_in * (uint64_t)gcfg.ssm_conv_kernel;
        const uint64_t kda_total_u32 = kda_state_u32 + kda_conv_u32;
        const uint64_t mla_kv_u32    = (uint64_t)n_dsa * (uint64_t)max_ctx * 256ULL;
        const uint64_t total_kv_u32  = kda_total_u32 + mla_kv_u32;
        if (total_kv_u32 > 0xFFFFFFFFULL) {
            std::fprintf(stderr, "[GLM53 ERR] KV+State exceeds 16 GiB u32 index limit (max_ctx=%d)\n", max_ctx);
            return false;
        }
        kv_kda_total_bytes = kda_total_u32 * 4ULL;
        VkDeviceSize kv_bytes = (VkDeviceSize)total_kv_u32 * 4ULL;

        if (!vk.init(q5k_spv, q5k_len, dense_spv, dense_len, q1_spv, q1_len, iq1s_spv, iq1s_len,
                     elem_spv, elem_len, attn_spv, attn_len, q4_spv, q4_len, iq_ext_spv, iq_ext_len,
                     mhc_spv, mhc_len, gemm_q4_spv, gemm_q4_len, gemm_dense_spv, gemm_dense_len,
                     gemm_iq_spv, gemm_iq_len, max_ctx, kv_bytes,
                     q2k_spv, q2k_len, q3k_spv, q3k_len, gemm_q2k_spv, gemm_q2k_len, gemm_q3k_spv, gemm_q3k_len)) {
            std::fprintf(stderr, "[GLM53 ERR] Vulkan 1.2 init failed\n");
            return false;
        }
        if (!vk.init_qwen35_pipe(glm53_spv, glm53_len)) {
            std::fprintf(stderr, "[GLM53 ERR] Failed creating iq_glm53_ops compute pipeline\n");
            return false;
        }

        // Strict VRAM headroom ceiling
        uint64_t headroom_mb = 768ULL;
        if (const char* hm = std::getenv("OROCHI_VRAM_HEADROOM_MB")) {
            headroom_mb = (uint64_t)std::max(512, std::atoi(hm));
        } else if (const char* vr = std::getenv("OROCHI_VRAM_RESERVE_GB")) {
            double gb = std::atof(vr);
            if (gb > 0.0) headroom_mb = (uint64_t)std::max(512.0, gb * 1024.0);
        }
        uint64_t reserve_bytes = headroom_mb * 1024ULL * 1024ULL;
        dense_vram_ceil = (vk.total_vram_bytes > reserve_bytes) ? (vk.total_vram_bytes - reserve_bytes) : 0ULL;

        std::printf("[GLM53] Loading GLM-5.3-Flash (%dL = %d KDA + %d NoPE-MLA/DSA, mHC-4x%d, H=%d, E=%d, K=%d, kpool=%d topk=%d, max_ctx=%d, threads=%d, RAM cap=%.1f GiB)...\n",
                    gcfg.n_layer, n_kda, n_dsa, gcfg.hc_sinkhorn_iters, gcfg.n_embd,
                    gcfg.n_expert, gcfg.n_expert_used, gcfg.indexer_kpool, gcfg.indexer_top_k,
                    max_ctx, nt, (double)ram_cap_bytes / (1024.0 * 1024.0 * 1024.0));
        std::printf("[GLM53 KV] VRAM b_kv=%.1f MiB (34x KDA S+conv=%.1f MiB + %dx NoPE-MLA FP16 @ %dK=%.1f MiB) | K-Pool RAM=%.1f MiB\n",
                    (double)kv_bytes / (1024.0 * 1024.0),
                    (double)kv_kda_total_bytes / (1024.0 * 1024.0),
                    n_dsa, max_ctx / 1024, (double)(mla_kv_u32 * 4ULL) / (1024.0 * 1024.0),
                    (double)((uint64_t)n_dsa * (uint64_t)(max_ctx / std::max(1, gcfg.indexer_kpool)) *
                             (uint64_t)gcfg.indexer_head_dim * 2ULL) / (1024.0 * 1024.0));
        std::fflush(stdout);

        auto emb_it = shards.tensors.find("token_embd.weight");
        if (emb_it == shards.tensors.end()) {
            std::fprintf(stderr, "[GLM53 ERR] Missing token_embd.weight\n");
            return false;
        }
        tok_embd_loc = emb_it->second;

        std::vector<float> out_norm_f32;
        if (!shards.read_tensor_f32("output_norm.weight", out_norm_f32)) {
            std::fprintf(stderr, "[GLM53 ERR] Missing output_norm.weight\n");
            return false;
        }
        aux_out_norm = vk.upload_aux_f32(out_norm_f32);

        lm_head = shards.tensors.count("output.weight")
            ? upload_glm53_mat("output.weight")
            : upload_glm53_mat("token_embd.weight");
        if (!lm_head.valid()) {
            std::fprintf(stderr, "[GLM53 ERR] Failed uploading output.weight\n");
            return false;
        }

        layers.resize(gcfg.n_layer);
        kpool_states.resize(n_dsa);

        int ki_cur = 0, di_cur = 0;
        for (int il = 0; il < gcfg.n_layer; ++il) {
            auto& L = layers[il];
            std::string p = "blk." + std::to_string(il) + ".";
            L.is_kda       = gcfg.is_kda_layer(il);
            L.is_dense_ffn = gcfg.is_dense_layer(il);

            std::vector<float> tmp;
            if (!shards.read_tensor_f32(p + "attn_norm.weight", tmp)) return false;
            L.aux_attn_norm = vk.upload_aux_f32(tmp);
            if (!shards.read_tensor_f32(p + "ffn_norm.weight", tmp)) return false;
            L.aux_ffn_norm = vk.upload_aux_f32(tmp);

            // Upload mHC-4 weights (attn & ffn)
            auto upload_hc_pack = [&](const std::string& kind, uint32_t& aux_dst, VkMat& fn_dst) -> bool {
                std::vector<float> sc, bs;
                if (!shards.read_tensor_f32(p + "hc_" + kind + "_scale.weight", sc) || sc.size() < 3) return false;
                if (!shards.read_tensor_f32(p + "hc_" + kind + "_base.weight",  bs) || bs.size() < 24) return false;
                std::vector<float> pack;
                pack.reserve(27);
                pack.insert(pack.end(), sc.begin(), sc.begin() + 3);
                pack.insert(pack.end(), bs.begin(), bs.begin() + 24);
                aux_dst = vk.upload_aux_f32(pack);
                fn_dst  = upload_glm53_mat(p + "hc_" + kind + "_fn.weight");
                return fn_dst.valid();
            };
            if (!upload_hc_pack("attn", L.aux_hc_attn, L.w_hc_attn_fn) ||
                !upload_hc_pack("ffn",  L.aux_hc_ffn,  L.w_hc_ffn_fn)) {
                std::fprintf(stderr, "[GLM53 ERR] Missing mHC-4 tensors on layer %d\n", il);
                return false;
            }

            if (L.is_kda) {
                L.kda_idx = ki_cur++;
                L.kv_kda_state  = (uint32_t)((uint64_t)L.kda_idx * (uint64_t)gcfg.n_head * 16384ULL);
                uint64_t cbase  = kda_state_u32 + (uint64_t)L.kda_idx * 3ULL * d_in * (uint64_t)gcfg.ssm_conv_kernel;
                uint64_t cstep  = d_in * (uint64_t)gcfg.ssm_conv_kernel;
                L.kv_kda_conv_q = (uint32_t)(cbase + 0ULL * cstep);
                L.kv_kda_conv_k = (uint32_t)(cbase + 1ULL * cstep);
                L.kv_kda_conv_v = (uint32_t)(cbase + 2ULL * cstep);

                L.w_q    = upload_glm53_mat(p + "attn_q.weight");
                L.w_k    = upload_glm53_mat(p + "attn_k.weight");
                L.w_v    = upload_glm53_mat(p + "attn_v.weight");
                L.w_f_a  = upload_glm53_mat(p + "ssm_f_a.weight");
                L.w_f_b  = upload_glm53_mat(p + "ssm_f_b.weight");
                L.w_g_a  = upload_glm53_mat(p + "ssm_g_a.weight");
                L.w_g_b  = upload_glm53_mat(p + "ssm_g_b.weight");
                L.w_beta = upload_glm53_mat(p + "ssm_beta.weight");
                L.w_o    = upload_glm53_mat(p + "attn_output.weight");
                if (!L.w_q.valid() || !L.w_k.valid() || !L.w_v.valid() ||
                    !L.w_f_a.valid() || !L.w_f_b.valid() || !L.w_g_a.valid() || !L.w_g_b.valid() ||
                    !L.w_beta.valid() || !L.w_o.valid()) {
                    std::fprintf(stderr, "[GLM53 ERR] Missing KDA weight on layer %d\n", il);
                    return false;
                }

                if (!shards.read_tensor_f32(p + "ssm_conv1d_q.weight", tmp)) return false;
                L.aux_conv_q = vk.upload_aux_f32(tmp);
                if (!shards.read_tensor_f32(p + "ssm_conv1d_k.weight", tmp)) return false;
                L.aux_conv_k = vk.upload_aux_f32(tmp);
                if (!shards.read_tensor_f32(p + "ssm_conv1d_v.weight", tmp)) return false;
                L.aux_conv_v = vk.upload_aux_f32(tmp);

                std::vector<float> sa, sdt, sn;
                if (!shards.read_tensor_f32(p + "ssm_a", sa)) return false;
                if (!shards.read_tensor_f32(p + "ssm_dt.bias", sdt)) return false;
                if (!shards.read_tensor_f32(p + "ssm_norm.weight", sn)) return false;
                std::vector<float> pack;
                pack.reserve(sa.size() + sdt.size() + sn.size() + 1);
                pack.insert(pack.end(), sa.begin(), sa.end());
                pack.insert(pack.end(), sdt.begin(), sdt.end());
                pack.insert(pack.end(), sn.begin(), sn.end());
                pack.push_back(std::isfinite(gcfg.kda_gate_lower_bound) ? gcfg.kda_gate_lower_bound : -1e30f);
                L.aux_kda_pack = vk.upload_aux_f32(pack);
            } else {
                L.dsa_idx     = di_cur++;
                L.kv_mla_base = (uint32_t)(kda_total_u32 + (uint64_t)L.dsa_idx * (uint64_t)max_ctx * 256ULL);

                if (!shards.read_tensor_f32(p + "attn_q_a_norm.weight", tmp)) return false;
                L.aux_q_a_norm = vk.upload_aux_f32(tmp);
                if (!shards.read_tensor_f32(p + "attn_kv_a_norm.weight", tmp)) return false;
                L.aux_kv_a_norm = vk.upload_aux_f32(tmp);

                L.w_q_a      = upload_glm53_mat(p + "attn_q_a.weight");
                L.w_q_b      = upload_glm53_mat(p + "attn_q_b.weight");
                L.w_kv_a_mqa = upload_glm53_mat(p + "attn_kv_a_mqa.weight");
                L.w_k_b      = upload_glm53_mat(p + "attn_k_b.weight");
                L.w_v_b      = upload_glm53_mat(p + "attn_v_b.weight");
                L.w_o        = upload_glm53_mat(p + "attn_output.weight");
                if (!L.w_q_a.valid() || !L.w_q_b.valid() || !L.w_kv_a_mqa.valid() ||
                    !L.w_k_b.valid() || !L.w_v_b.valid() || !L.w_o.valid()) {
                    std::fprintf(stderr, "[GLM53 ERR] Missing NoPE-MLA weight on layer %d\n", il);
                    return false;
                }
                L.kb_head_u32 = (uint32_t)(VkDsv41Backend::gpu_bytes_for(L.w_k_b.ggml_type, (uint32_t)gcfg.kv_lora_rank, (uint32_t)gcfg.qk_head_dim) >> 2);
                L.vb_head_u32 = (uint32_t)(VkDsv41Backend::gpu_bytes_for(L.w_v_b.ggml_type, (uint32_t)gcfg.v_head_dim,   (uint32_t)gcfg.kv_lora_rank) >> 2);

                // K-Pool DSA Lightning Indexer weights
                if (shards.tensors.count(p + "indexer.attn_q_b.weight") &&
                    shards.tensors.count(p + "indexer.attn_k.weight") &&
                    shards.tensors.count(p + "indexer.proj.weight") &&
                    shards.tensors.count(p + "indexer_compressor_gate.weight")) {
                    L.w_idx_qb   = upload_glm53_mat(p + "indexer.attn_q_b.weight");
                    L.w_idx_k    = upload_glm53_mat(p + "indexer.attn_k.weight");
                    L.w_idx_proj = upload_glm53_mat(p + "indexer.proj.weight");
                    L.w_idx_gate = upload_glm53_mat(p + "indexer_compressor_gate.weight");
                    shards.read_tensor_f32(p + "indexer_compressor_ape.weight", L.idx_ape);
                    if ((int)L.idx_ape.size() != gcfg.indexer_head_dim * gcfg.indexer_kpool) {
                        L.idx_ape.assign((size_t)gcfg.indexer_head_dim * gcfg.indexer_kpool, 0.0f);
                    }
                    std::vector<float> ikw, ikb;
                    shards.read_tensor_f32(p + "indexer.k_norm.weight", ikw);
                    shards.read_tensor_f32(p + "indexer.k_norm.bias",   ikb);
                    if ((int)ikw.size() != gcfg.indexer_head_dim) ikw.assign(gcfg.indexer_head_dim, 1.0f);
                    if ((int)ikb.size() != gcfg.indexer_head_dim) ikb.assign(gcfg.indexer_head_dim, 0.0f);
                    std::vector<float> ipack;
                    ipack.reserve((size_t)gcfg.indexer_head_dim * 2);
                    ipack.insert(ipack.end(), ikw.begin(), ikw.end());
                    ipack.insert(ipack.end(), ikb.begin(), ikb.end());
                    L.aux_idx_k_pack = vk.upload_aux_f32(ipack);
                    L.has_indexer = L.w_idx_qb.valid() && L.w_idx_k.valid() && L.w_idx_proj.valid() && L.w_idx_gate.valid();
                }
            }

            if (L.is_dense_ffn) {
                L.w_dense_gate = upload_glm53_mat(p + "ffn_gate.weight");
                L.w_dense_up   = upload_glm53_mat(p + "ffn_up.weight");
                L.w_dense_down = upload_glm53_mat(p + "ffn_down.weight");
                if (!L.w_dense_gate.valid() || !L.w_dense_up.valid() || !L.w_dense_down.valid()) {
                    std::fprintf(stderr, "[GLM53 ERR] Missing dense FFN weight on layer %d\n", il);
                    return false;
                }
            } else {
                L.w_router = upload_glm53_mat(p + "ffn_gate_inp.weight");
                shards.read_tensor_f32(p + "exp_probs_b.bias", L.exp_probs_b);
                if ((int)L.exp_probs_b.size() < gcfg.n_expert) L.exp_probs_b.resize(gcfg.n_expert, 0.0f);

                L.w_sh_gate = upload_glm53_mat(p + "ffn_gate_shexp.weight");
                L.w_sh_up   = upload_glm53_mat(p + "ffn_up_shexp.weight");
                L.w_sh_down = upload_glm53_mat(p + "ffn_down_shexp.weight");
                if (!L.w_router.valid() || !L.w_sh_gate.valid() || !L.w_sh_up.valid() || !L.w_sh_down.valid()) {
                    std::fprintf(stderr, "[GLM53 ERR] Missing MoE router/shared expert on layer %d\n", il);
                    return false;
                }

                auto it_g = shards.tensors.find(p + "ffn_gate_exps.weight");
                auto it_u = shards.tensors.find(p + "ffn_up_exps.weight");
                auto it_d = shards.tensors.find(p + "ffn_down_exps.weight");
                if (it_g == shards.tensors.end() || it_u == shards.tensors.end() || it_d == shards.tensors.end()) {
                    std::fprintf(stderr, "[GLM53 ERR] Missing routed expert tensors on layer %d\n", il);
                    return false;
                }
                L.gate_exps = it_g->second;
                L.up_exps   = it_u->second;
                L.down_exps = it_d->second;
                L.gate_gpu_type = detail::effective_gpu_quant(L.gate_exps.ggml_type);
                L.up_gpu_type   = detail::effective_gpu_quant(L.up_exps.ggml_type);
                L.down_gpu_type = detail::effective_gpu_quant(L.down_exps.ggml_type);

                L.gate_raw_b = row_bytes(L.gate_exps.ggml_type, gcfg.n_embd)   * (size_t)gcfg.n_ff_exp;
                L.up_raw_b   = row_bytes(L.up_exps.ggml_type,   gcfg.n_embd)   * (size_t)gcfg.n_ff_exp;
                L.down_raw_b = row_bytes(L.down_exps.ggml_type, gcfg.n_ff_exp) * (size_t)gcfg.n_embd;
                L.raw_b      = L.gate_raw_b + L.up_raw_b + L.down_raw_b;

                L.gate_gpu_b = (detail::gpu_bytes_effective(L.gate_exps.ggml_type, (uint32_t)gcfg.n_ff_exp, (uint32_t)gcfg.n_embd) + 63ULL) & ~63ULL;
                L.up_gpu_b   = (detail::gpu_bytes_effective(L.up_exps.ggml_type,   (uint32_t)gcfg.n_ff_exp, (uint32_t)gcfg.n_embd) + 63ULL) & ~63ULL;
                L.down_gpu_b = (detail::gpu_bytes_effective(L.down_exps.ggml_type, (uint32_t)gcfg.n_embd,   (uint32_t)gcfg.n_ff_exp) + 63ULL) & ~63ULL;
                L.gpu_b      = L.gate_gpu_b + L.up_gpu_b + L.down_gpu_b;
                L.up_u32     = (uint32_t)(L.gate_gpu_b >> 2);
                L.dn_u32     = (uint32_t)((L.gate_gpu_b + L.up_gpu_b) >> 2);
            }

            if ((il + 1) % 15 == 0 || il + 1 == gcfg.n_layer) {
                std::printf("[GLM53] Uploaded dense layers %d/%d (VRAM=%.2f GiB, HostSpill=%.2f GiB, aux=%.2f MiB)...\n",
                            il + 1, gcfg.n_layer, vram_gib(),
                            (double)dense_host_spill_bytes / (1024.0 * 1024.0 * 1024.0),
                            (double)vk.aux_used / (1024.0 * 1024.0));
                std::fflush(stdout);
            }
        }

        if (vk.aux_used > (VkDeviceSize)AUX_TOPK_BASE * 4ULL) {
            std::fprintf(stderr, "[GLM53 ERR] b_aux overflow (%llu > %llu bytes)\n",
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

        // Tight full-model GPU+HostGPU Preload when VRAM + Pinned HostGPU can hold 100% of all 321B experts!
        uint64_t free_vram = (dense_vram_ceil > vk.allocated_vram_bytes) ? (dense_vram_ceil - vk.allocated_vram_bytes) : 0ULL;
        if (ram_cap_bytes > dense_host_spill_bytes) ram_cap_bytes -= dense_host_spill_bytes;
        else ram_cap_bytes = 0;

        uint64_t total_exp_gpu_need = 0;
        for (const auto& L : layers) {
            if (!L.is_dense_ffn) total_exp_gpu_need += (uint64_t)gcfg.n_expert * (uint64_t)L.gpu_b;
        }
        size_t full_host_budget = std::min<size_t>((size_t)(112ULL << 30), (ram_cap_bytes * 70ULL) / 100ULL);
        size_t host_alloc = 0;
        all_exps_resident = false;

        if (!std::getenv("OROCHI_NO_PRELOAD") && total_exp_gpu_need > 0 &&
            (free_vram + full_host_budget) >= total_exp_gpu_need + (2ULL << 30)) {
            std::printf("[GLM53 PRELOAD] 100%% Zero-Disk GPU+HostGPU mode (need %.2f GiB <= %.2f GiB VRAM + %.2f GiB HostGPU)...\n",
                        (double)total_exp_gpu_need / (1024.0 * 1024.0 * 1024.0),
                        (double)free_vram / (1024.0 * 1024.0 * 1024.0),
                        (double)full_host_budget / (1024.0 * 1024.0 * 1024.0));
            std::fflush(stdout);

            int cur_vsid = -1; VkDeviceSize cur_voff = 0, cur_vsz = 0;
            int cur_hsid = -1; VkDeviceSize cur_hoff = 0, cur_hsz = 0;
            bool vram_full = false;
            bool preload_ok = true;

            auto alloc_tight_slot = [&](size_t eb, bool& is_vram, Glm53Slot& out_sl) -> bool {
                if (!vram_full) {
                    if (cur_vsid < 0 || cur_voff + eb > cur_vsz) {
                        VkDeviceSize want = std::min<VkDeviceSize>((VkDeviceSize)free_vram, (VkDeviceSize)2048ULL * 1024ULL * 1024ULL);
                        want = (want / (64ULL * 1024ULL)) * (64ULL * 1024ULL);
                        if (want >= eb) {
                            int sid = vk.alloc_slab(want);
                            if (sid >= 0) {
                                cur_vsid = sid; cur_voff = 0; cur_vsz = want;
                                free_vram = (free_vram > want) ? (free_vram - want) : 0ULL;
                            } else {
                                vram_full = true;
                            }
                        } else {
                            vram_full = true;
                        }
                    }
                    if (!vram_full && cur_vsid >= 0 && cur_voff + eb <= cur_vsz) {
                        is_vram = true;
                        out_sl.slab_id = cur_vsid;
                        out_sl.off_bytes = cur_voff;
                        out_sl.off_u32 = (uint32_t)(cur_voff >> 2);
                        cur_voff += eb;
                        return true;
                    }
                }
                if (cur_hsid < 0 || cur_hoff + eb > cur_hsz) {
                    VkDeviceSize rem = (full_host_budget > host_alloc) ? (VkDeviceSize)(full_host_budget - host_alloc) : 0ULL;
                    VkDeviceSize want = std::min<VkDeviceSize>(rem, (VkDeviceSize)2048ULL * 1024ULL * 1024ULL);
                    want = (want / (64ULL * 1024ULL)) * (64ULL * 1024ULL);
                    int sid = (want >= eb) ? vk.alloc_host_slab(want) : -1;
                    if (sid < 0) return false;
                    cur_hsid = sid; cur_hoff = 0; cur_hsz = want;
                    host_alloc += (size_t)want;
                }
                is_vram = false;
                out_sl.slab_id = cur_hsid;
                out_sl.off_bytes = cur_hoff;
                out_sl.off_u32 = (uint32_t)(cur_hoff >> 2);
                cur_hoff += eb;
                return true;
            };

            std::vector<uint8_t> raw_g, raw_u, raw_d;
            std::vector<uint8_t> packed_batch;
            for (int il = 0; il < gcfg.n_layer && preload_ok; ++il) {
                const auto& L = layers[il];
                if (L.is_dense_ffn) continue;
                const int NE = gcfg.n_expert;
                raw_g.resize((size_t)NE * L.gate_raw_b);
                raw_u.resize((size_t)NE * L.up_raw_b);
                raw_d.resize((size_t)NE * L.down_raw_b);
                if (!shards.read_tensor_slice(L.gate_exps, raw_g.data(), 0, raw_g.size()) ||
                    !shards.read_tensor_slice(L.up_exps,   raw_u.data(), 0, raw_u.size()) ||
                    !shards.read_tensor_slice(L.down_exps, raw_d.data(), 0, raw_d.size())) {
                    preload_ok = false; break;
                }
                struct SlotAssign { bool is_vram; Glm53Slot sl; };
                std::vector<SlotAssign> assigns(NE);
                for (int e = 0; e < NE; ++e) {
                    if (!alloc_tight_slot(L.gpu_b, assigns[e].is_vram, assigns[e].sl)) { preload_ok = false; break; }
                    assigns[e].sl.owner_layer = il;
                    assigns[e].sl.owner_eid   = e;
                }
                if (!preload_ok) break;

                // Repack HostGPU experts directly into mapped HostGPU memory; VRAM experts into packed_batch then upload
                size_t n_vram_l = 0;
                std::vector<int> vram_e_idx(NE, -1);
                for (int e = 0; e < NE; ++e) {
                    if (assigns[e].is_vram) vram_e_idx[e] = (int)(n_vram_l++);
                }
                packed_batch.resize(n_vram_l * L.gpu_b);
                pool.run([&](int tid, int nt) {
                    for (int e = tid; e < NE; e += nt) {
                        const uint8_t* gp = raw_g.data() + (size_t)e * L.gate_raw_b;
                        const uint8_t* up = raw_u.data() + (size_t)e * L.up_raw_b;
                        const uint8_t* dp = raw_d.data() + (size_t)e * L.down_raw_b;
                        uint8_t* dst = assigns[e].is_vram
                            ? (packed_batch.data() + (size_t)vram_e_idx[e] * L.gpu_b)
                            : ((uint8_t*)vk.slabs[assigns[e].sl.slab_id].mapped + assigns[e].sl.off_bytes);
                        repack_expert_to_gpu_buf(il, gp, up, dp, dst);
                    }
                });
                // Coalesce contiguous VRAM runs per slab for 40+ GB/s PCIe upload
                int e = 0;
                while (e < NE) {
                    if (!assigns[e].is_vram) { e++; continue; }
                    int sid = assigns[e].sl.slab_id;
                    VkDeviceSize dst_off = assigns[e].sl.off_bytes;
                    int e_end = e + 1;
                    while (e_end < NE && assigns[e_end].is_vram && assigns[e_end].sl.slab_id == sid &&
                           assigns[e_end].sl.off_bytes == dst_off + (VkDeviceSize)(e_end - e) * L.gpu_b &&
                           vram_e_idx[e_end] == vram_e_idx[e] + (e_end - e)) {
                        e_end++;
                    }
                    vk.upload_bytes_to_buf(vk.slabs[sid], dst_off,
                                           packed_batch.data() + (size_t)vram_e_idx[e] * L.gpu_b,
                                           (size_t)(e_end - e) * L.gpu_b);
                    e = e_end;
                }
                for (int ee = 0; ee < NE; ++ee) {
                    if (assigns[ee].is_vram) {
                        exp_vram_slot[il][ee] = (int)vram_slots.size();
                        vram_slots.push_back(assigns[ee].sl);
                    } else {
                        exp_host_slot[il][ee] = (int)host_slots.size();
                        host_slots.push_back(assigns[ee].sl);
                    }
                }
                if ((il + 1) % 10 == 0 || il + 1 == gcfg.n_layer) {
                    std::printf("[GLM53 PRELOAD] Layer %d/%d | Tier-0 VRAM=%zu exps (%.2f GiB) | Tier-1A HostGPU=%zu exps (%.2f GiB)\n",
                                il + 1, gcfg.n_layer, vram_slots.size(), vram_gib(),
                                host_slots.size(), (double)host_alloc / (1024.0 * 1024.0 * 1024.0));
                    std::fflush(stdout);
                }
            }
            if (preload_ok) {
                all_exps_resident = true;
                vram_protected_cnt = (int)vram_slots.size();
                if (ram_cap_bytes > host_alloc) ram_cap_bytes -= host_alloc; else ram_cap_bytes = 0;
            }
        }

        if (!all_exps_resident) {
            // Tier-0 Hot Expert VRAM slabs (adaptive LRU fallback for <= 24 GB GPUs)
            while (exp_gpu_bytes > 0 && free_vram >= (uint64_t)exp_gpu_bytes * 8ULL) {
                VkDeviceSize ssz = std::min<VkDeviceSize>((VkDeviceSize)free_vram, (VkDeviceSize)2048ULL * 1024ULL * 1024ULL);
                size_t cnt = (size_t)(ssz / exp_gpu_bytes);
                if (cnt == 0) break;
                VkDeviceSize alloc_sz = (VkDeviceSize)cnt * exp_gpu_bytes;
                int sid = vk.alloc_slab(alloc_sz);
                if (sid < 0) break;
                for (size_t k = 0; k < cnt; ++k) {
                    Glm53Slot sl;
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

            size_t host_budget = std::min<size_t>((size_t)(80ULL << 30), (ram_cap_bytes * 55ULL) / 100ULL);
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
                    Glm53Slot sl;
                    sl.slab_id = sid;
                    sl.off_bytes = (uint64_t)k * exp_gpu_bytes;
                    sl.off_u32 = (uint32_t)(sl.off_bytes >> 2);
                    host_slots.push_back(sl);
                }
                host_alloc += (size_t)alloc_sz;
            }
            if (ram_cap_bytes > host_alloc) ram_cap_bytes -= host_alloc;
        }

        double cold_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[GLM53 READY] Cold load=%.2fs | VRAM=%.2f/%.2f GiB | Tier-0 VRAM=%zu experts | Tier-1A HostGPU=%zu experts (%.2f GiB) | Tier-1B RAM cap=%.2f GiB (~%zu experts) | VmRSS=%.2f GiB\n",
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
        if (kv_kda_total_bytes > 0) vk.zero_kv_range(0, (VkDeviceSize)kv_kda_total_bytes);
        for (auto& st : kpool_states) st.clear();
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
        return format_glm53_chat(msgs, thinking);
    }

    bool is_stop_tok(int tid) const {
        return is_glm53_stop_token(gcfg, tid);
    }

    // ---- Record mHC-4 Pre-Sublayer inside an active GPU command buffer ----
    // Precondition: X_INPL holds [B, 4*H].
    // Postcondition: Y_MHC_ST holds [B, 24] ([pre|post|comb]), X_XN holds [B, H] = RMSNorm(pre_collapse(X_INPL), norm_aux).
    void record_mhc4_pre(const VkMat& hc_fn, uint32_t aux_hc_pack, uint32_t aux_norm, int B) {
        const uint32_t H   = (uint32_t)gcfg.n_embd;
        const uint32_t H4  = 4u * H;
        const uint32_t mix = (uint32_t)gcfg.hc_mix_dim(); // 24

        // 1. Unweighted RMSNorm(X_INPL, 4*H) -> X_FLAT
        record_glm53_op(6u, X_INPL, X_FLAT, 0xFFFFFFFFu, H4, 0u, (uint32_t)B, 0u, gcfg.rms_eps, (uint32_t)B);
        vk.cmd_compute_barrier();
        // 2. hc_fn @ X_FLAT -> Y_MHC_RAW [B, 24]
        if (B == 1) vk.record_gemv_op({hc_fn, X_FLAT, Y_MHC_RAW, 0u, 1.0f});
        else        vk.record_gemm_op(hc_fn, X_FLAT, Y_MHC_RAW, (uint32_t)B, H4, mix);
        vk.cmd_compute_barrier();
        // 3. Sinkhorn-20 -> Y_MHC_ST [B, 24]
        record_glm53_op(9u, Y_MHC_RAW, aux_hc_pack, Y_MHC_ST, (uint32_t)B, (uint32_t)gcfg.hc_sinkhorn_iters, 0u, 1u,
                        gcfg.hc_eps, (uint32_t)B);
        vk.cmd_compute_barrier();
        // 4. Pre-collapse + sublayer RMSNorm -> X_XN [B, H]
        record_glm53_op(9u, X_INPL, Y_MHC_ST, X_XN, aux_norm, H, (uint32_t)B, 2u, gcfg.rms_eps, (uint32_t)B);
        vk.cmd_compute_barrier();
    }

    // ---- Attention Sublayer (mHC-4 pre-attn -> KDA OR NoPE-MLA+KPool -> mHC-4 post-attn -> mHC-4 pre-ffn) ----
    // Precondition: X_INPL holds [B, 4*H].
    // Postcondition: X_INPL updated post-attn, Y_MHC_ST holds FFN [pre|post|comb], X_XN holds ffn_norm(pre_collapse(X_INPL))!
    void run_attn_and_prep_ffn(int il, int pos0, int B, float* fused_rlog_out = nullptr) {
        const auto& L = layers[il];
        const int H   = gcfg.n_embd;
        const int nh  = gcfg.n_head;

        if (L.is_kda) {
            const uint32_t d_in = (uint32_t)gcfg.kda_d_inner(); // 8192
            const uint32_t hd   = (uint32_t)gcfg.kda_head_dim;  // 128

            vk.begin_chain_gpu();
            record_mhc4_pre(L.w_hc_attn_fn, L.aux_hc_attn, L.aux_attn_norm, B);

            // Q, K, V, f_a, g_a, beta projections from X_XN
            if (B == 1) {
                vk.record_gemv_op({L.w_q,    X_XN, Y_KDA_Q,  0u, 1.0f});
                vk.record_gemv_op({L.w_k,    X_XN, Y_KDA_K,  0u, 1.0f});
                vk.record_gemv_op({L.w_v,    X_XN, Y_KDA_V,  0u, 1.0f});
                vk.record_gemv_op({L.w_f_a,  X_XN, Y_KDA_FA, 0u, 1.0f});
                vk.record_gemv_op({L.w_g_a,  X_XN, Y_KDA_GA, 0u, 1.0f});
                vk.record_gemv_op({L.w_beta, X_XN, Y_KDA_B,  0u, 1.0f});
            } else {
                vk.record_gemm_op(L.w_q,    X_XN, Y_KDA_Q,  (uint32_t)B, (uint32_t)H, d_in);
                vk.record_gemm_op(L.w_k,    X_XN, Y_KDA_K,  (uint32_t)B, (uint32_t)H, d_in);
                vk.record_gemm_op(L.w_v,    X_XN, Y_KDA_V,  (uint32_t)B, (uint32_t)H, d_in);
                vk.record_gemm_op(L.w_f_a,  X_XN, Y_KDA_FA, (uint32_t)B, (uint32_t)H, hd);
                vk.record_gemm_op(L.w_g_a,  X_XN, Y_KDA_GA, (uint32_t)B, (uint32_t)H, hd);
                vk.record_gemm_op(L.w_beta, X_XN, Y_KDA_B,  (uint32_t)B, (uint32_t)H, (uint32_t)nh);
            }
            vk.cmd_compute_barrier();

            // Copy f_a, g_a from Y -> X for low-rank up-projections f_b, g_b + run 3x Causal Conv1d + SiLU!
            const uint32_t bhd = (uint32_t)B * hd;
            record_glm53_op(10u, X_KDA_FA, Y_KDA_FA, bhd, 2u, 0u, 0u, 0u, 1.0f, (bhd + 127u) / 128u);
            record_glm53_op(10u, X_KDA_GA, Y_KDA_GA, bhd, 2u, 0u, 0u, 0u, 1.0f, (bhd + 127u) / 128u);
            const uint32_t q_off = X_KDA_QKV;
            const uint32_t k_off = X_KDA_QKV + (uint32_t)B * d_in;
            const uint32_t v_off = X_KDA_QKV + 2u * (uint32_t)B * d_in;
            record_glm53_op(0u, Y_KDA_Q, q_off, L.aux_conv_q, L.kv_kda_conv_q, d_in, (uint32_t)B, 0u, 0.0f, (d_in + 127u) / 128u);
            record_glm53_op(0u, Y_KDA_K, k_off, L.aux_conv_k, L.kv_kda_conv_k, d_in, (uint32_t)B, 0u, 0.0f, (d_in + 127u) / 128u);
            record_glm53_op(0u, Y_KDA_V, v_off, L.aux_conv_v, L.kv_kda_conv_v, d_in, (uint32_t)B, 0u, 0.0f, (d_in + 127u) / 128u);
            vk.cmd_compute_barrier();

            // f_b @ f_a -> Y_KDA_G1 [B, 8192], g_b @ g_a -> Y_KDA_G2 [B, 8192]
            if (B == 1) {
                vk.record_gemv_op({L.w_f_b, X_KDA_FA, Y_KDA_G1, 0u, 1.0f});
                vk.record_gemv_op({L.w_g_b, X_KDA_GA, Y_KDA_G2, 0u, 1.0f});
            } else {
                vk.record_gemm_op(L.w_f_b, X_KDA_FA, Y_KDA_G1, (uint32_t)B, hd, d_in);
                vk.record_gemm_op(L.w_g_b, X_KDA_GA, Y_KDA_G2, (uint32_t)B, hd, d_in);
            }
            vk.cmd_compute_barrier();

            // KDA channel-wise decay recurrence + RMSNorm(o) * Sigmoid(g2) -> writes [B, 8192] to X_KDA_QKV
            record_glm53_op(1u, X_KDA_QKV, Y_KDA_G1, Y_KDA_G2, Y_KDA_B, L.kv_kda_state, L.aux_kda_pack,
                            ((uint32_t)B << 8) | (uint32_t)nh, gcfg.rms_eps, (uint32_t)nh);
            vk.cmd_compute_barrier();

            // attn_output @ gated -> Y_SUB [B, 4096]
            if (B == 1) vk.record_gemv_op({L.w_o, X_KDA_QKV, Y_SUB, 0u, 1.0f});
            else        vk.record_gemm_op(L.w_o, X_KDA_QKV, Y_SUB, (uint32_t)B, d_in, (uint32_t)H);
            vk.cmd_compute_barrier();

            // mHC-4 post-attn update + mHC-4 pre-ffn!
            record_glm53_op(9u, Y_SUB, X_INPL, Y_MHC_ST, (uint32_t)H, (uint32_t)B, 0u, 3u, 0.0f, (uint32_t)B);
            vk.cmd_compute_barrier();
            record_mhc4_pre(L.w_hc_ffn_fn, L.aux_hc_ffn, L.aux_ffn_norm, B);

            if (fused_rlog_out && B == 1 && !L.is_dense_ffn) {
                vk.cmd_compute_barrier();
                vk.record_gemv_op({L.w_router, X_XN, Y_ROUT, 0u, 1.0f});
                vk.submit_chain(Y_ROUT, (size_t)gcfg.n_expert);
                vk.wait_fence();
                std::memcpy(fused_rlog_out, vk.b_io.mapped, (size_t)gcfg.n_expert * 4);
                return;
            }
            vk.submit_chain_no_readback();
            vk.wait_fence();
            return;
        }

        // ---- NoPE-MLA + K-Pool DSA Layer ----
        const int qlora = gcfg.q_lora_rank;     // 1536
        const int lora  = gcfg.kv_lora_rank;    // 512
        const int qk_hd = gcfg.qk_head_dim;     // 256 (all NoPE)
        const int vd    = gcfg.v_head_dim;      // 256
        const int q_dim = nh * qk_hd;           // 16384
        const int id_nh = gcfg.indexer_n_head;  // 32
        const int id_hd = gcfg.indexer_head_dim;// 128
        const int kpool = gcfg.indexer_kpool;   // 4
        const int top_pools = gcfg.indexer_top_pools(); // 512
        const int max_sel   = gcfg.max_sparse_sel();    // 2051
        const bool track_idx   = L.has_indexer;
        const bool need_sparse = track_idx && (((pos0 + B) / kpool) > top_pools);

        vk.begin_chain_gpu();
        record_mhc4_pre(L.w_hc_attn_fn, L.aux_hc_attn, L.aux_attn_norm, B);

        // q_a, indexer.attn_k, indexer_compressor_gate, and optional indexer.proj
        if (B == 1) {
            vk.record_gemv_op({L.w_q_a, X_XN, Y_KVA, 0u, 1.0f});
            if (track_idx) {
                vk.record_gemv_op({L.w_idx_k,    X_XN, Y_IDX_K, 0u, 1.0f});
                vk.record_gemv_op({L.w_idx_gate, X_XN, Y_IDX_G, 0u, 1.0f});
                if (need_sparse) vk.record_gemv_op({L.w_idx_proj, X_XN, Y_IDX_W, 0u, gcfg.indexer_weight_scale()});
            }
        } else {
            vk.record_gemm_op(L.w_q_a, X_XN, Y_KVA, (uint32_t)B, (uint32_t)H, (uint32_t)qlora);
            if (track_idx) {
                vk.record_gemm_op(L.w_idx_k,    X_XN, Y_IDX_K, (uint32_t)B, (uint32_t)H, (uint32_t)id_hd);
                vk.record_gemm_op(L.w_idx_gate, X_XN, Y_IDX_G, (uint32_t)B, (uint32_t)H, (uint32_t)id_hd);
                if (need_sparse) vk.record_gemm_op(L.w_idx_proj, X_XN, Y_IDX_W, (uint32_t)B, (uint32_t)H, (uint32_t)id_nh);
            }
        }
        vk.cmd_compute_barrier();

        // q_a RMSNorm (Y_KVA -> X_QR) + indexer K LayerNorm (eps=1e-6, NO RoPE!)
        record_glm53_op(6u, Y_KVA, X_QR, L.aux_q_a_norm, (uint32_t)qlora, 1u, (uint32_t)B, 0u, gcfg.rms_eps, (uint32_t)B);
        if (track_idx) {
            record_glm53_op(7u, Y_IDX_K, L.aux_idx_k_pack, (uint32_t)B, 0u, 0u, 0u, 0u, gcfg.layer_norm_eps, (uint32_t)B);
        }
        vk.cmd_compute_barrier();

        // q_b (X_QR -> Y_QALL), kv_a_mqa (X_XN -> Y_KVA[512]), and if sparse: idx_qb (X_QR -> Y_IDX_Q)
        if (B == 1) {
            vk.record_gemv_op({L.w_q_b,      X_QR, Y_QALL, 0u, 1.0f});
            vk.record_gemv_op({L.w_kv_a_mqa, X_XN, Y_KVA,  0u, 1.0f});
            if (need_sparse) vk.record_gemv_op({L.w_idx_qb, X_QR, Y_IDX_Q, 0u, 1.0f});
        } else {
            vk.record_gemm_op(L.w_q_b,      X_QR, Y_QALL, (uint32_t)B, (uint32_t)qlora, (uint32_t)q_dim);
            vk.record_gemm_op(L.w_kv_a_mqa, X_XN, Y_KVA,  (uint32_t)B, (uint32_t)H,     (uint32_t)lora);
            if (need_sparse) vk.record_gemm_op(L.w_idx_qb, X_QR, Y_IDX_Q, (uint32_t)B, (uint32_t)qlora, (uint32_t)(id_nh * id_hd));
        }
        vk.cmd_compute_barrier();

        // NoPE-MLA Q Transpose (op 2) + kv_a RMSNorm & FP16 latent write (op 3)
        record_glm53_op(2u, Y_QALL, X_QNOPE, (uint32_t)B, (uint32_t)nh, (uint32_t)qk_hd, 0u, 0u,
                        0.0f, (uint32_t)nh, (uint32_t)B);
        record_glm53_op(3u, Y_KVA, L.aux_kv_a_norm, L.kv_mla_base, (uint32_t)pos0, (uint32_t)B, 0u, 0u,
                        gcfg.rms_eps, (uint32_t)B);
        vk.cmd_compute_barrier();

        // Absorb W_k_b into Q: [nh, B, 256] -> Y_QABS [nh, B, 512]
        for (int h = 0; h < nh; ++h) {
            VkMat wkb_h{L.w_k_b.slab_id, L.w_k_b.off_u32 + (uint32_t)h * L.kb_head_u32,
                        (uint32_t)lora, (uint32_t)qk_hd, L.w_k_b.ggml_type};
            uint32_t xo = X_QNOPE + (uint32_t)(h * B) * (uint32_t)qk_hd;
            uint32_t yo = Y_QABS  + (uint32_t)(h * B) * (uint32_t)lora;
            if (B == 1) vk.record_gemv_op({wkb_h, xo, yo, 0u, 1.0f});
            else        vk.record_gemm_op(wkb_h, xo, yo, (uint32_t)B, (uint32_t)qk_hd, (uint32_t)lora);
        }

        if (!need_sparse) {
            // Fast dense path (n_complete_pools <= 512): finish NoPE-MLA + mHC post-attn + mHC pre-ffn in ONE submit!
            vk.cmd_compute_barrier();
            record_glm53_op(4u, Y_QABS, X_OLAT, L.kv_mla_base, (uint32_t)pos0, (uint32_t)B, 0u, 0u,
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
            record_glm53_op(5u, Y_OV, X_AOUT, (uint32_t)B, (uint32_t)nh, (uint32_t)vd, 0u, 0u,
                            0.0f, (uint32_t)nh, (uint32_t)B);
            vk.cmd_compute_barrier();
            if (B == 1) vk.record_gemv_op({L.w_o, X_AOUT, Y_SUB, 0u, 1.0f});
            else        vk.record_gemm_op(L.w_o, X_AOUT, Y_SUB, (uint32_t)B, (uint32_t)(nh * vd), (uint32_t)H);
            vk.cmd_compute_barrier();
            record_glm53_op(9u, Y_SUB, X_INPL, Y_MHC_ST, (uint32_t)H, (uint32_t)B, 0u, 3u, 0.0f, (uint32_t)B);
            vk.cmd_compute_barrier();
            record_mhc4_pre(L.w_hc_ffn_fn, L.aux_hc_ffn, L.aux_ffn_norm, B);

            if (fused_rlog_out && B == 1 && !L.is_dense_ffn) {
                vk.cmd_compute_barrier();
                vk.record_gemv_op({L.w_router, X_XN, Y_ROUT, 0u, 1.0f});
                if (track_idx) {
                    const size_t n_ik = (size_t)B * id_hd;
                    vk.submit_chain_y_slices({{Y_IDX_K, n_ik}, {Y_IDX_G, n_ik}, {Y_ROUT, (size_t)gcfg.n_expert}});
                    vk.wait_fence();
                    const float* io = (const float*)vk.b_io.mapped;
                    kpool_states[L.dsa_idx].append_tokens(io, io + n_ik, B, L.idx_ape.data(), id_hd, kpool);
                    std::memcpy(fused_rlog_out, io + 2 * n_ik, (size_t)gcfg.n_expert * 4);
                } else {
                    vk.submit_chain(Y_ROUT, (size_t)gcfg.n_expert);
                    vk.wait_fence();
                    std::memcpy(fused_rlog_out, vk.b_io.mapped, (size_t)gcfg.n_expert * 4);
                }
                return;
            }
            if (track_idx) {
                const size_t n_ik = (size_t)B * id_hd;
                vk.submit_chain_y_slices({{Y_IDX_K, n_ik}, {Y_IDX_G, n_ik}});
                vk.wait_fence();
                const float* io = (const float*)vk.b_io.mapped;
                kpool_states[L.dsa_idx].append_tokens(io, io + n_ik, B, L.idx_ape.data(), id_hd, kpool);
            } else {
                vk.submit_chain_no_readback();
                vk.wait_fence();
            }
            return;
        }

        // Exact Sparse K-Pool DSA path (n_complete_pools > 512):
        const size_t n_iq = (size_t)B * id_nh * id_hd;
        const size_t n_ik = (size_t)B * id_hd;
        const size_t n_ig = (size_t)B * id_hd;
        const size_t n_iw = (size_t)B * id_nh;
        vk.submit_chain_y_slices({{Y_IDX_Q, n_iq}, {Y_IDX_K, n_ik}, {Y_IDX_G, n_ig}, {Y_IDX_W, n_iw}});
        vk.wait_fence();

        const float* io     = (const float*)vk.b_io.mapped;
        const float* iq_all = io;
        const float* ik_all = io + n_iq;
        const float* ig_all = io + n_iq + n_ik;
        const float* iw_raw = io + n_iq + n_ik + n_ig;

        auto& kp = kpool_states[L.dsa_idx];
        kp.append_tokens(ik_all, ig_all, B, L.idx_ape.data(), id_hd, kpool);

        std::vector<float> iw_scaled(n_iw);
        const float w_sc = (B == 1) ? 1.0f : gcfg.indexer_weight_scale();
        for (size_t i = 0; i < n_iw; ++i) iw_scaled[i] = iw_raw[i] * w_sc;

        // Compute exact top-512 pools -> 2048 tokens + incomplete tail (up to 3 tokens) per token in parallel
        scr_topk_u32.assign((size_t)B * max_sel, 0xFFFFFFFFu);
        for (int b = 0; b < B; ++b) {
            int seq_len = pos0 + b + 1;
            int n_p     = seq_len / kpool;
            uint32_t* dst = scr_topk_u32.data() + (size_t)b * max_sel;
            if (n_p <= top_pools) {
                for (int t = 0; t < seq_len && t < max_sel; ++t) dst[t] = (uint32_t)t;
                continue;
            }
            const float* iqb = iq_all + (size_t)b * id_nh * id_hd;
            const float* iwb = iw_scaled.data() + (size_t)b * id_nh;
            std::vector<std::pair<float, uint32_t>> sc(n_p);
            pool.run([&](int tid, int nt) {
                int p0 = (tid * n_p) / nt;
                int p1 = ((tid + 1) * n_p) / nt;
                for (int p = p0; p < p1; ++p) {
                    sc[p] = {kpool_score_one_f16(kp.pooled_k_f16.data() + (size_t)p * id_hd, iqb, iwb, id_nh, id_hd), (uint32_t)p};
                }
            });
            std::partial_sort(sc.begin(), sc.begin() + top_pools, sc.end(),
                              [](const auto& a, const auto& b2) { return a.first > b2.first; });
            int out_cnt = 0;
            for (int i = 0; i < top_pools; ++i) {
                uint32_t base = sc[i].second * (uint32_t)kpool;
                for (int s = 0; s < kpool; ++s) dst[out_cnt++] = base + (uint32_t)s;
            }
            if (gcfg.indexer_kpool_select_tail) {
                for (int t = n_p * kpool; t < seq_len; ++t) dst[out_cnt++] = (uint32_t)t;
            }
            std::sort(dst, dst + out_cnt);
        }

        // Upload sparse K-Pool indices into b_aux[AUX_TOPK_BASE..] and finish NoPE-MLA + mHC post-attn + mHC pre-ffn!
        vk.begin_chain_aux_kv((VkDeviceSize)AUX_TOPK_BASE * 4ULL, scr_topk_u32.data(), scr_topk_u32.size() * 4ULL);
        record_glm53_op(4u, Y_QABS, X_OLAT, L.kv_mla_base, (uint32_t)pos0,
                        ((uint32_t)max_sel << 16) | (uint32_t)B, AUX_TOPK_BASE, 1u,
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
        record_glm53_op(5u, Y_OV, X_AOUT, (uint32_t)B, (uint32_t)nh, (uint32_t)vd, 0u, 0u,
                        0.0f, (uint32_t)nh, (uint32_t)B);
        vk.cmd_compute_barrier();
        if (B == 1) vk.record_gemv_op({L.w_o, X_AOUT, Y_SUB, 0u, 1.0f});
        else        vk.record_gemm_op(L.w_o, X_AOUT, Y_SUB, (uint32_t)B, (uint32_t)(nh * vd), (uint32_t)H);
        vk.cmd_compute_barrier();
        record_glm53_op(9u, Y_SUB, X_INPL, Y_MHC_ST, (uint32_t)H, (uint32_t)B, 0u, 3u, 0.0f, (uint32_t)B);
        vk.cmd_compute_barrier();
        record_mhc4_pre(L.w_hc_ffn_fn, L.aux_hc_ffn, L.aux_ffn_norm, B);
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

    const uint8_t* admit_ram_expert(int il, int eid, Glm53RamExpert&& exp) {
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
        if (exp.raw.size() > ram_cap_bytes) return nullptr;
        ram_lru.push_front(k);
        ram_used_bytes += exp.raw.size();
        auto [ins, _] = ram_cache.emplace(k, RamEntry{std::move(exp), ram_lru.begin()});
        return ins->second.data.raw.data();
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
        std::vector<Glm53RamExpert> admit_bufs(misses.size());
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

    // ---- Single-Token Decode Step (Full mHC-4 + Hybrid KDA/NoPE-MLA + Overlapped GPU || CPU MoE) ----
    void forward_one(int tok_id, int pos, std::vector<float>* logits_out) {
        const int H  = gcfg.n_embd;
        const int MI = gcfg.n_ff_exp;
        const int DF = gcfg.n_ff_dense;

        // Upload token embedding and replicate across all 4 mHC streams in X_INPL[0..4*H)
        std::vector<float> h_init(H);
        load_token_embd(tok_id, h_init.data());
        vk.begin_chain_opt_upload(h_init.data(), X_XN, H);
        record_glm53_op(9u, X_XN, X_INPL, (uint32_t)H, 1u, 0u, 0u, 0u, 0.0f, 1u);
        vk.submit_chain_no_readback();
        vk.wait_fence();

        std::vector<float> xn_cpu(H), rlog(gcfg.n_expert), cpu_acc(H);

        for (int il = 0; il < gcfg.n_layer; ++il) {
            const auto& L = layers[il];
            const float swi_sh_lim  = gcfg.shexp_swiglu_limit(il);
            const float swi_exp_lim = gcfg.exp_swiglu_limit(il);

            // 1. Attention sublayer (mHC pre-attn -> KDA or NoPE-MLA -> mHC post-attn -> mHC pre-ffn [+ fused router when 100% GPU-resident!])
            const bool fuse_router = all_exps_resident && !L.is_dense_ffn &&
                (L.is_kda || !L.has_indexer || (((pos + 1) / gcfg.indexer_kpool) <= gcfg.indexer_top_pools()));
            run_attn_and_prep_ffn(il, pos, 1, fuse_router ? rlog.data() : nullptr);

            if (L.is_dense_ffn) {
                vk.begin_chain_gpu();
                vk.record_gemv_op({L.w_dense_gate, X_XN, Y_QALL, 0u, 1.0f});
                vk.record_gemv_op({L.w_dense_up,   X_XN, Y_QABS, 0u, 1.0f});
                vk.cmd_compute_barrier();
                record_glm53_op(8u, Y_QALL, Y_QABS, X_SWI, (uint32_t)DF, 0u, 0u, 0u, swi_sh_lim, ((uint32_t)DF + 127u) / 128u);
                vk.cmd_compute_barrier();
                vk.record_gemv_op({L.w_dense_down, X_SWI, Y_SUB, 0u, 1.0f});
                vk.cmd_compute_barrier();
                record_glm53_op(9u, Y_SUB, X_INPL, Y_MHC_ST, (uint32_t)H, 1u, 0u, 3u, 0.0f, 1u);
                vk.submit_chain_no_readback();
                vk.wait_fence();
                continue;
            }

            // 2. MoE Layer: Run F32 router on GPU (skipped when already fused into run_attn_and_prep_ffn!)
            if (!fuse_router) {
                vk.begin_chain_gpu();
                vk.record_gemv_op({L.w_router, X_XN, Y_ROUT, 0u, 1.0f});
                vk.submit_chain_two_reads(Y_ROUT, (size_t)gcfg.n_expert, X_XN, (size_t)H);
                vk.wait_fence();
                const float* io = (const float*)vk.b_io.mapped;
                std::memcpy(rlog.data(), io, (size_t)gcfg.n_expert * 4);
                std::memcpy(xn_cpu.data(), io + gcfg.n_expert, (size_t)H * 4);
            }

            int n_sel = 0, sel_ids[16]; float sel_wts[16];
            route_glm53_noaux_tc(gcfg, rlog.data(), L.exp_probs_b.data(), n_sel, sel_ids, sel_wts);

            struct GpuExpJob { const Glm53Slot* sl; float w; };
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
                if (vsl >= 0) { stat_vram_hits++; gpu_exps.push_back({&vram_slots[vsl], sel_wts[k]}); continue; }
                int hsl = exp_host_slot[il][eid];
                if (hsl >= 0) { stat_host_hits++; gpu_exps.push_back({&host_slots[hsl], sel_wts[k]}); continue; }
                cpu_exps.push_back({eid, sel_wts[k]});
                cpu_eids.push_back(eid);
            }

            // Launch GPU Shared Expert + ALL GPU-resident Routed Experts ASYNCHRONOUSLY!
            vk.begin_chain_gpu();
            const uint32_t sh_ff = (uint32_t)(gcfg.n_ff_shexp * gcfg.n_expert_shared);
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
            // Clamped SwiGLU (exact limit=10.0f; handle shared vs routed separately if limits ever differ)
            record_glm53_op(8u, Y_QALL, Y_QABS, X_SWI, sh_ff, 0u, 0u, 0u, swi_sh_lim, (sh_ff + 127u) / 128u);
            if (g_off > sh_ff) {
                uint32_t r_n = g_off - sh_ff;
                record_glm53_op(8u, Y_QALL + sh_ff, Y_QABS + sh_ff, X_SWI + sh_ff, r_n, 0u, 0u, 0u, swi_exp_lim, (r_n + 127u) / 128u);
            }
            vk.cmd_compute_barrier();
            vk.record_gemv_op({L.w_sh_down, X_SWI, Y_SUB, 0u, 1.0f});
            uint32_t d_in_off  = sh_ff;
            uint32_t d_out_off = (uint32_t)H;
            for (const auto& gj : gpu_exps) {
                VkMat md{gj.sl->slab_id, gj.sl->off_u32 + L.dn_u32, (uint32_t)H, (uint32_t)MI, L.down_gpu_type};
                vk.record_gemv_op({md, X_SWI + d_in_off, Y_SUB + d_out_off, 0u, gj.w});
                d_in_off  += (uint32_t)MI;
                d_out_off += (uint32_t)H;
            }
            vk.cmd_compute_barrier();
            // Accumulate all GPU expert slots into Y_SUB[0..H)
            for (uint32_t slot = 1u; slot < (uint32_t)(1 + gpu_exps.size()); ++slot) {
                record_glm53_op(10u, Y_SUB, Y_SUB + slot * (uint32_t)H, (uint32_t)H, 1u, 0u, 0u, 0u, 1.0f, ((uint32_t)H + 127u) / 128u);
                if (slot + 1u < (uint32_t)(1 + gpu_exps.size())) vk.cmd_compute_barrier();
            }
            if (cpu_exps.empty()) {
                vk.cmd_compute_barrier();
                record_glm53_op(9u, Y_SUB, X_INPL, Y_MHC_ST, (uint32_t)H, 1u, 0u, 3u, 0.0f, 1u);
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
                const size_t rbu = row_bytes(L.up_exps.ggml_type,   H);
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
                            detail::dot2_glm53_row(gp + (size_t)r * rbg, L.gate_exps.ggml_type,
                                                   up + (size_t)r * rbu, L.up_exps.ggml_type,
                                                   vp_x, g, u);
                            eval_mids[r] = swiglu_clamp_f32(g, u, swi_exp_lim);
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
                            detail::dot2_glm53_row(dp + (size_t)r * rbd, L.down_exps.ggml_type,
                                                   dp + (size_t)(r + 1) * rbd, L.down_exps.ggml_type,
                                                   vp_m, d0, d1);
                            cpu_acc[r]     += cj.w * d0;
                            cpu_acc[r + 1] += cj.w * d1;
                        }
                        if (r < r1) {
                            cpu_acc[r] += cj.w * detail::dot_glm53_row(dp + (size_t)r * rbd, L.down_exps.ggml_type, vp_m);
                        }
                    });
                }

                // Wait for GPU MoE chain, add cpu_acc to Y_SUB -> X_CPU_ACC, then mHC-4 post-FFN update!
                vk.wait_fence();
                vk.begin_chain_opt_upload(cpu_acc.data(), X_CPU_ACC, H);
                record_glm53_op(10u, X_CPU_ACC, Y_SUB, (uint32_t)H, 0u, 0u, 0u, 0u, 1.0f, ((uint32_t)H + 127u) / 128u);
                vk.cmd_compute_barrier();
                record_glm53_op(9u, X_CPU_ACC, X_INPL, Y_MHC_ST, (uint32_t)H, 1u, 1u, 3u, 0.0f, 1u);
                vk.submit_chain_no_readback();
                vk.wait_fence();
            } else {
                vk.wait_fence();
            }
        }

        // Final mHC-4 mean collapse (0.25 * sum_h inpL[h]) + output_norm + LM head!
        if (logits_out) {
            vk.begin_chain_gpu();
            record_glm53_op(9u, X_INPL, X_XN, aux_out_norm, (uint32_t)H, 1u, 0u, 4u, gcfg.rms_eps, 1u);
            vk.cmd_compute_barrier();
            vk.record_gemv_op({lm_head, X_XN, 0u, 0u, 1.0f});
            vk.submit_chain(0u, (size_t)gcfg.n_vocab);
            vk.wait_fence();
            logits_out->resize(gcfg.n_vocab);
            std::memcpy(logits_out->data(), vk.b_io.mapped, (size_t)gcfg.n_vocab * 4);
        }
    }

    // ---- Batched Layer-Major Prefill with Exact mHC-4 (MAX_BATCH=32) ----
    bool prefill_layer_major(const int* toks, int n_pf,
                             std::function<bool(int, int)> on_pf,
                             std::vector<float>* last_logits_out) {
        const int H  = gcfg.n_embd;
        const int H4 = 4 * H;
        const int MI = gcfg.n_ff_exp;
        const int DF = gcfg.n_ff_dense;
        const int NE = gcfg.n_expert;

        for (int pos0 = 0; pos0 < n_pf; pos0 += PREFILL_SUPER_CHUNK) {
            const int P = std::min(PREFILL_SUPER_CHUNK, n_pf - pos0);
            const bool is_last_super = (pos0 + P == n_pf);

            // Init 4 identical mHC streams per token: inpl_all[P, 4*H]
            std::vector<float> inpl_all((size_t)P * H4);
            pool.run([&](int tid, int nt) {
                std::vector<float> emb(H);
                for (int p = tid; p < P; p += nt) {
                    load_token_embd(toks[pos0 + p], emb.data());
                    float* dst = inpl_all.data() + (size_t)p * H4;
                    for (int s = 0; s < 4; ++s) std::memcpy(dst + (size_t)s * H, emb.data(), (size_t)H * 4);
                }
            });

            std::vector<float> xn_all((size_t)P * H);
            std::vector<float> ffn_acc_all((size_t)P * H);
            std::vector<float> mhc_st_all((size_t)P * 24);
            std::vector<float> rout_all((size_t)P * NE);
            std::vector<VecPrep> vp_all(P);
            std::vector<float> exp_mid;
            std::vector<VecPrep> vp_mid;

            for (int il = 0; il < gcfg.n_layer; ++il) {
                const auto& L = layers[il];
                const float swi_sh_lim  = gcfg.shexp_swiglu_limit(il);
                const float swi_exp_lim = gcfg.exp_swiglu_limit(il);

                for (int c0 = 0; c0 < P; c0 += MAX_BATCH) {
                    const int B = std::min(MAX_BATCH, P - c0);
                    vk.begin_chain_opt_upload(inpl_all.data() + (size_t)c0 * H4, X_INPL, (size_t)B * H4);
                    vk.submit_chain_no_readback();
                    vk.wait_fence();

                    run_attn_and_prep_ffn(il, pos0 + c0, B);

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
                        record_glm53_op(8u, Y_QALL, Y_QABS, X_SWI, bdf, 0u, 0u, 0u, swi_sh_lim, (bdf + 127u) / 128u);
                        vk.cmd_compute_barrier();
                        if (B == 1) vk.record_gemv_op({L.w_dense_down, X_SWI, Y_SUB, 0u, 1.0f});
                        else        vk.record_gemm_op(L.w_dense_down, X_SWI, Y_SUB, (uint32_t)B, (uint32_t)DF, (uint32_t)H);
                        vk.cmd_compute_barrier();
                        record_glm53_op(9u, Y_SUB, X_INPL, Y_MHC_ST, (uint32_t)H, (uint32_t)B, 0u, 3u, 0.0f, (uint32_t)B);
                        vk.submit_chain_x_read(X_INPL, (size_t)B * H4);
                        vk.wait_fence();
                        std::memcpy(inpl_all.data() + (size_t)c0 * H4, vk.b_io.mapped, (size_t)B * H4 * 4);
                    } else {
                        const uint32_t sh_ff = (uint32_t)(gcfg.n_ff_shexp * gcfg.n_expert_shared);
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
                        record_glm53_op(8u, Y_QALL, Y_QABS, X_SWI, bsh, 0u, 0u, 0u, swi_sh_lim, (bsh + 127u) / 128u);
                        vk.cmd_compute_barrier();
                        if (B == 1) vk.record_gemv_op({L.w_sh_down, X_SWI, Y_SUB, 0u, 1.0f});
                        else        vk.record_gemm_op(L.w_sh_down, X_SWI, Y_SUB, (uint32_t)B, sh_ff, (uint32_t)H);
                        vk.cmd_compute_barrier();
                        // Copy shared expert output Y_SUB -> X_XN + B*H so we read BOTH X_XN and shared out contiguously!
                        const uint32_t bh = (uint32_t)(B * H);
                        record_glm53_op(10u, X_XN + bh, Y_SUB, bh, 2u, 0u, 0u, 0u, 1.0f, (bh + 127u) / 128u);
                        vk.submit_chain_four_reads(Y_ROUT, (size_t)B * NE,
                                                   X_INPL, (size_t)B * H4,
                                                   Y_MHC_ST, (size_t)B * 24,
                                                   X_XN, (size_t)B * H * 2);
                        vk.wait_fence();
                        const float* io = (const float*)vk.b_io.mapped;
                        size_t off = 0;
                        std::memcpy(rout_all.data()    + (size_t)c0 * NE, io + off, (size_t)B * NE * 4); off += (size_t)B * NE;
                        std::memcpy(inpl_all.data()    + (size_t)c0 * H4, io + off, (size_t)B * H4 * 4); off += (size_t)B * H4;
                        std::memcpy(mhc_st_all.data()  + (size_t)c0 * 24, io + off, (size_t)B * 24 * 4); off += (size_t)B * 24;
                        std::memcpy(xn_all.data()      + (size_t)c0 * H,  io + off, (size_t)B * H  * 4); off += (size_t)B * H;
                        std::memcpy(ffn_acc_all.data() + (size_t)c0 * H,  io + off, (size_t)B * H  * 4);
                    }
                }

                if (L.is_dense_ffn) {
                    if (on_pf && !on_pf(pos0 + (int)(((long long)(il + 1) * P) / gcfg.n_layer), n_pf)) return false;
                    continue;
                }

                // Bucket all P tokens by routed expert ID (E=288, K=8, sigmoid noaux_tc scale=2.5)
                std::vector<std::vector<std::pair<int, float>>> buckets(NE);
                for (int p = 0; p < P; ++p) {
                    int n_sel = 0, ids[16]; float wts[16];
                    route_glm53_noaux_tc(gcfg, rout_all.data() + (size_t)p * NE, L.exp_probs_b.data(), n_sel, ids, wts);
                    for (int k = 0; k < n_sel; ++k) {
                        buckets[ids[k]].push_back({p, wts[k]});
                        exp_hits[il][ids[k]]++;
                    }
                }

                bool vp_ready = false;
                const size_t rbg = row_bytes(L.gate_exps.ggml_type, H);
                const size_t rbu = row_bytes(L.up_exps.ggml_type,   H);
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
                        const Glm53Slot* gpu_sl = nullptr;
                        if (exp_vram_slot[il][eid] >= 0) {
                            gpu_sl = &vram_slots[exp_vram_slot[il][eid]];
                            stat_vram_hits += (uint64_t)M;
                        } else if (exp_host_slot[il][eid] >= 0) {
                            gpu_sl = &host_slots[exp_host_slot[il][eid]];
                            stat_host_hits += (uint64_t)M;
                        }

                        if (gpu_sl) {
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
                                record_glm53_op(8u, Y_MOE_G, Y_MOE_U, X_MOE_SWI, sn, 0u, 0u, 0u, swi_exp_lim, (sn + 127u) / 128u);
                                vk.cmd_compute_barrier();
                                if (bm == 1) vk.record_gemv_op({md, X_MOE_SWI, Y_MOE_OUT, 0u, 1.0f});
                                else         vk.record_gemm_op(md, X_MOE_SWI, Y_MOE_OUT, (uint32_t)bm, (uint32_t)MI, (uint32_t)H);
                                vk.submit_chain(Y_MOE_OUT, (size_t)bm * H);
                                vk.wait_fence();
                                const float* yout = (const float*)vk.b_io.mapped;
                                for (int j = 0; j < bm; ++j) {
                                    float* hb = ffn_acc_all.data() + (size_t)bk[off_m + j].first * H;
                                    float wt = bk[off_m + j].second;
                                    const float* yp = yout + (size_t)j * H;
                                    for (int i = 0; i < H; ++i) hb[i] += wt * yp[i];
                                }
                            }
                            continue;
                        }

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
                                    detail::dot2M_glm53_row(gr, L.gate_exps.ggml_type, ur, L.up_exps.ggml_type, mvps, bm, gs, us);
                                    for (int k = 0; k < bm; ++k) exp_mid[(size_t)(m0 + k) * MI + r] = swiglu_clamp_f32(gs[k], us[k], swi_exp_lim);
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
                                    detail::dot2M_glm53_row(dp0, L.down_exps.ggml_type, dp1, L.down_exps.ggml_type, mvps, bm, d0s, d1s);
                                    for (int k = 0; k < bm; ++k) {
                                        float* hb = ffn_acc_all.data() + (size_t)bk[m0 + k].first * H;
                                        float wt = bk[m0 + k].second;
                                        hb[r]     += wt * d0s[k];
                                        hb[r + 1] += wt * d1s[k];
                                    }
                                }
                            }
                            if (r < r1) {
                                const uint8_t* drp = dp + (size_t)r * rbd;
                                for (int m = 0; m < M; ++m) {
                                    ffn_acc_all[(size_t)bk[m].first * H + r] += bk[m].second * detail::dot_glm53_row(drp, L.down_exps.ggml_type, vp_mid[m]);
                                }
                            }
                        });
                    }
                }

                // Exact mHC-4 Post-FFN update across all P tokens in parallel!
                pool.run([&](int tid, int nt) {
                    std::vector<float> tmp_out(H4);
                    for (int p = tid; p < P; p += nt) {
                        const float* ms = mhc_st_all.data() + (size_t)p * 24;
                        float* inpl     = inpl_all.data()   + (size_t)p * H4;
                        mhc4_post_update(ffn_acc_all.data() + (size_t)p * H, inpl, ms + 4, ms + 8, tmp_out.data(), H);
                        std::memcpy(inpl, tmp_out.data(), (size_t)H4 * 4);
                    }
                });

                if (on_pf && !on_pf(pos0 + (int)(((long long)(il + 1) * P) / gcfg.n_layer), n_pf)) return false;
            }

            if (is_last_super && last_logits_out) {
                vk.begin_chain_opt_upload(inpl_all.data() + (size_t)(P - 1) * H4, X_INPL, H4);
                record_glm53_op(9u, X_INPL, X_XN, aux_out_norm, (uint32_t)H, 1u, 0u, 4u, gcfg.rms_eps, 1u);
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
        if (all_exps_resident || (vram_slots.empty() && host_slots.empty())) return;
        struct Cand { uint32_t hits; int il; int eid; };
        std::vector<Cand> cands;
        // Allow single-hit promotion while free Tier-0 VRAM or Tier-1A HostGPU slots remain unpopulated
        bool has_free_gpu = false;
        for (const auto& sl : vram_slots) if (sl.owner_layer < 0) { has_free_gpu = true; break; }
        if (!has_free_gpu) {
            for (const auto& hs : host_slots) if (hs.owner_layer < 0) { has_free_gpu = true; break; }
        }
        const uint32_t min_hits = has_free_gpu ? 1u : 2u;
        for (int il = gcfg.leading_dense; il < gcfg.n_layer; ++il) {
            for (int e = 0; e < gcfg.n_expert; ++e) {
                if (exp_hits[il][e] >= min_hits && exp_vram_slot[il][e] < 0) {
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
        if (!vram_slots.empty()) {
            // 1) First fill ANY completely empty VRAM slots (including the 60% protected zone 0..vram_protected_cnt-1!)
            std::vector<std::tuple<int, int, int>> vjobs;
            std::vector<uint8_t> claimed(vram_slots.size(), 0);
            int n_max_v = std::min((int)cands.size(), std::max(max_swaps, 2048));
            for (int s = 0; s < (int)vram_slots.size() && ci < n_max_v; ++s) {
                if (vram_slots[s].owner_layer >= 0) continue;
                claimed[s] = 1;
                vjobs.emplace_back(cands[ci].il, cands[ci].eid, s);
                ci++;
            }
            // 2) Then clock-evict colder experts in the adaptive zone [vram_protected_cnt .. size)
            if ((int)vram_slots.size() > vram_protected_cnt && ci < (int)cands.size()) {
                int adapt_n = (int)vram_slots.size() - vram_protected_cnt;
                int n_take = std::min((int)cands.size(), ci + std::min(max_swaps, adapt_n));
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
            }
            batch_upload_to_vram(vjobs);
        }

        if (!host_slots.empty()) {
            std::vector<std::tuple<int, int, int>> hjobs;
            int evicts = 0;
            int max_h = std::max(256, max_swaps);
            for (int i = ci; i < n_sort && evicts < max_h; ++i) {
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

        refresh_adaptive_vram(1024);

        std::mt19937_64 rng(0x474C4D353346ULL ^ (uint64_t)n_pf);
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
        std::printf("[GLM53 DONE] pf=%d tok (%.1f tok/s, %.2fs) | dec=%d tok (%.2f tok/s) | Tier0=%.1f%% Host=%.1f%% RAM=%.1f%% NVMe=%llu | VRAM=%.2f GiB | VmRSS=%.2f GiB\n",
                    n_pf, pf_tps, pf_sec, gen_tok, dec_tps,
                    tot_e ? 100.0 * (double)stat_vram_hits / tot_e : 0.0,
                    tot_e ? 100.0 * (double)stat_host_hits / tot_e : 0.0,
                    tot_e ? 100.0 * (double)stat_ram_hits / tot_e : 0.0,
                    (unsigned long long)stat_nvme_reads, vram_gib(), orochi::tiered::current_rss_gib());
        std::fflush(stdout);
        if (gen_tok >= 16) refresh_adaptive_vram(512);
        return full_out;
    }

    bool run_kernel_selftest() {
        std::printf("[GLM53 SELFTEST] Verifying GPU GEMV & CPU SIMD math on loaded GLM-5.3-Flash tensors...\n");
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
            for (int r = 0; r < test_N; ++r) y_cpu[r] = detail::dot_glm53_row(raw.data() + (size_t)r * rb, loc.ggml_type, vp);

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
            bool ok = (egv < tol && ecpu < 1e-3);
            std::printf("  [%s] %s (type=%u, K=%d): gpu_err=%.6f cpu_err=%.6f\n",
                        ok ? "PASS" : "FAIL", label, loc.ggml_type, K, egv, ecpu);
            if (!ok) all_ok = false;
        };

        if (!layers.empty() && layers[0].is_kda && shards.tensors.count("blk.0.attn_q.weight")) {
            test_mat("blk.0.attn_q (KDA)", layers[0].w_q, shards.tensors["blk.0.attn_q.weight"], 64, gcfg.n_embd);
        }
        for (int il = 0; il < gcfg.n_layer; ++il) {
            if (!layers[il].is_kda) {
                std::string k = "blk." + std::to_string(il) + ".attn_q_a.weight";
                if (shards.tensors.count(k)) test_mat("DSA attn_q_a", layers[il].w_q_a, shards.tensors[k], 64, gcfg.n_embd);
                break;
            }
        }
        if (shards.tensors.count("output.weight")) {
            test_mat("output.weight", lm_head, shards.tensors["output.weight"], 64, gcfg.n_embd);
        }
        return all_ok;
    }
};

} // namespace orochi::glm53
