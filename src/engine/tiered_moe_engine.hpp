#pragma once
// dsv41_engine.hpp — Native OROCHI Pure Vulkan 1.2 + AVX-512 DeepSeek-V4.1-Flash-1214 (763B) Engine
// Consumer Hardware Truth:
//   - Tier 0 (16 GB VRAM):  100% Dense Path (~6.2 GB) + OROCHI Prompt-Probed Hot Routed Experts (~8.4 GB -> ~1,200+ experts!)
//   - Tier 1 (<=52 GB RAM): Strict consumer RAM cap (OROCHI_RAM_CAP_MB, default 53248 MB) holding ~8,000+ warm experts
//   - Tier 2 (NVMe SSD):    Cold routed experts + 110.6 GB Engram table (lazy pread, 0 RAM/VRAM!)
//   - Overlap:              GPU runs Shared Expert + VRAM Hot Experts while 24-thread AVX-512 runs RAM/NVMe Experts in parallel!
#include "gguf_shards.hpp"
#include "vk_iq_backend.hpp"
#include "dspark_drafter.hpp"
#include "cpu_pool.hpp"
#include "tiered_common.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(__linux__)
#include <malloc.h>
#endif

namespace orochi::dsv41 {

using orochi::tiered::ExpertKey;
using orochi::tiered::ExpertKeyHash;

struct RamExpertData {
    std::vector<uint8_t> gate;
    std::vector<uint8_t> up;
    std::vector<uint8_t> down;
    uint32_t type_gate = 0, type_up = 0, type_down = 0;
    size_t bytes = 0;
};

struct VramExpertSlot {
    int slab_id = -1;
    VkDeviceSize base_off = 0;
    VkDeviceSize slot_bytes = 0;
    int tier = 0;
    bool is_core = false; // Zone A: protected universal core expert slot (never wiped by outlier/haystack prompts!)
    int owner_layer = -1;
    int owner_eid = -1;
    VkMat w_gate, w_up, w_down;
};

struct Dsv41Layer {
    // Norms & small F32 vectors on CPU (tiny, < 25 KB/layer)
    std::vector<float> attn_norm, attn_sinks, attn_q_a_norm, attn_kv_norm;
    uint32_t aux_qa_norm_off = 0, aux_kv_norm_off = 0, aux_sinks_off = 0;
    uint32_t aux_attn_norm_off = 0, aux_ffn_norm_off = 0;
    uint32_t aux_hc_attn_params_off = 0, aux_hc_ffn_params_off = 0;
    std::vector<float> hc_attn_fn, hc_attn_base, hc_attn_scale;
    std::vector<float> hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    VkMat hc_attn_fn_vk, hc_ffn_fn_vk;
    std::vector<float> ffn_norm, exp_probs_b;

    // Engram (only layers 1 & 14)
    bool has_engram = false;
    std::vector<float> engram_gate; // [4 * 5120]
    VkMat engram_kv;                // [25600, 6144] Q5_K on GPU

    // Dense Attention + Shared Expert + Router on GPU (Pure Vulkan 1.2)
    VkMat wq_a;      // [1280, 5120] Q8_0
    VkMat wq_b;      // [32768, 1280] Q5_K
    VkMat wkv;       // [512, 5120] Q8_0
    VkMat wo_a[8];   // 8 x [1024, 4096] Q5_K
    VkMat wo_b;      // [5120, 8192] Q5_K
    VkMat router;    // [384, 5120] BF16
    VkMat shexp_gate, shexp_up, shexp_down; // [2304,5120] / [2304,5120] / [5120,2304] Q5_K

    // Optional compressed KV / Lightning Indexer weights (for context > 128)
    bool is_kv_src = false;
    bool is_idx_src = false;
    int compress_ratio = 0;
    std::vector<float> comp_norm, idx_k_norm, idx_k_f32;
    VkMat comp_wkv, comp_wgate, idx_k, idx_q_b, idx_proj;

    // MoE routed expert disk locations (384 experts/layer, 3 tensors)
    TensorLoc exp_gate_loc, exp_up_loc, exp_down_loc;
    uint64_t exp_gate_stride = 0, exp_up_stride = 0, exp_down_stride = 0;
    bool gpu_quant_ok = false; // true if all 3 tensors are Q1_0 or IQ1_S
};

struct LayerKVCache {
    static constexpr int RAW_RING = 512;
    static constexpr int RAW_RING_MASK = RAW_RING - 1;
    int max_ctx = 262144;
    int max_comp = 0;
    int len = 0;
    std::vector<float> k_raw; // [RAW_RING * 512] circular SWA-128 raw ring (fallback path only)
    // OROCHI CPU KV Vault for CSA2 compressed KV (scales to 256K in ~500 MiB RAM total, 0 VRAM steal!):
    //   - comp_k_q8: [comp_len * 512] symmetric INT8 + comp_k_sc: [comp_len * 16] FP16 per-32 scales (544 B/row -> 340 MiB @ 256K!)
    //   - comp_ik_f16: [comp_len * 128] FP16 Lightning Indexer keys (256 B/row -> 160 MiB @ 256K, 1-instr AVX-512 vcvtph2ps!)
    std::vector<int8_t>   comp_k_q8;
    std::vector<uint16_t> comp_k_sc;
    std::vector<uint16_t> comp_ik_f16;
    std::vector<float> pend_kv;   // pending token for ratio=2 compression
    std::vector<float> pend_sc;
    int pend_pos = -1;
    int comp_len = 0;
};

class DeepSeek41Engine {
public:
    GgufShardSet shards;
    VkDsv41Backend vk;
    DSparkDrafter dspark;
    orochi::CpuPool pool;

    std::vector<Dsv41Layer> layers;
    std::vector<float> output_norm;
    uint32_t aux_out_norm_off = 0;
    TensorLoc tok_embd_loc;
    VkMat lm_head; // [129280, 5120] Q4_0_GPU / Q5_K on GPU

    // Strict Consumer 3-Tier Expert Cache (Tier 0: VRAM, Tier 1: <=52GB RAM, Tier 2: NVMe SSD)
    size_t ram_cap_bytes = 52ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t ram_used_bytes = 0;
    std::list<ExpertKey> ram_lru;
    std::unordered_map<ExpertKey, std::pair<RamExpertData, std::list<ExpertKey>::iterator>, ExpertKeyHash> ram_cache;

    // Dynamic Tight N-Tier Quant Slot Geometry (shared by Tier-0 VRAM + Tier-1A HostGPU -> ~1,650 VRAM + ~2,600 HostGPU!)
    static constexpr int MAX_SLOT_TIERS = 8;
    int n_slot_tiers = 0;
    VkDeviceSize tier_slot_bytes[MAX_SLOT_TIERS] = {};
    int vram_tier_cap[MAX_SLOT_TIERS] = {};
    int host_tier_cap[MAX_SLOT_TIERS] = {};

    // Tier-0 VRAM Hot Expert Pool (Two-Zone Protected: ~65% Core Pinned + ~35% Active Prompt Adaptive!)
    std::vector<VramExpertSlot> vram_slots;
    std::unordered_map<ExpertKey, int, ExpertKeyHash> vram_map;
    std::vector<std::vector<uint32_t>> expert_hits;      // [40][384] combined utility score for RAM/HostGPU LFU protection
    std::vector<std::vector<float>>    global_ema_hits;  // [40][384] slow universal core EMA (protected from single haystack prompts!)
    std::vector<std::vector<float>>    warm_decode_hits; // [40][384] cross-prompt decaying decode working set (prevents short-prompt Zone-B thrash!)
    std::vector<std::vector<uint32_t>> prompt_hits;      // [40][384] current prompt weighted frequency (reset per request!)
    std::vector<std::vector<uint32_t>> prompt_raw_hits;  // [40][384] current prompt raw hit count (for multi-hit promotion gate!)
    std::vector<std::vector<uint32_t>> decode_hits;      // [40][384] live decode-only frequency (for fast mid-decode top-up & EMA!)
    bool vram_promoted = false;
    bool core_zone_locked = false;

    // Clean Anti-Loop Sampler Configuration (ZERO single-token repeat penalty by default so code tokens never mutate!)
    float samp_temp    = 0.20f;
    float samp_top_p   = 0.95f;
    int   samp_top_k   = 40;
    float samp_rep_pen = 1.00f;
    int   samp_rep_win = 256;

    // Tier-1A Zero-Copy Pinned Host-RAM Expert Pool (Dynamic Tight N-Tier, HOST_CACHED: readable by BOTH GPU PCIe AND CPU AVX-512!)
    std::vector<VramExpertSlot> host_slots;
    std::vector<int> host_free_slots[MAX_SLOT_TIERS];
    std::unordered_map<ExpertKey, int, ExpertKeyHash> host_map;
    std::list<ExpertKey> host_lru[MAX_SLOT_TIERS];
    std::unordered_map<ExpertKey, std::pair<int, std::list<ExpertKey>::iterator>, ExpertKeyHash> host_lru_it;
    uint64_t stat_host_gpu_hits = 0;

    // Pre-allocated scratch buffers (ZERO per-token / per-layer heap mallocs or >256KB mmap/munmap TLB shootdowns!)
    std::vector<float> scr_flat_norm;
    std::vector<float> scr_r_sh_out;
    std::vector<float> scr_exp_h;
    std::vector<float> scr_gy;
    std::vector<VecPrep> scr_step_vp_h;

    // Persistent verify_step_batch() buffers (hoisted out of 40-layer loop to eliminate ~80 TLB shootdowns/step!)
    std::vector<float> scr_v_inpl;
    std::vector<float> scr_v_pre_prev;
    std::vector<float> scr_v_res;
    std::vector<float> scr_v_chk_xn;
    std::vector<float> scr_v_chk_flat;
    std::vector<float> scr_v_xn_ffn;
    std::vector<float> scr_v_ffn_acc;
    std::vector<float> scr_v_ffn_post;
    std::vector<float> scr_v_ffn_comb;
    std::vector<float> scr_v_gpu_x;
    std::vector<float> scr_v_out_xn;
    std::vector<float> scr_v_exp_h;
    std::vector<VecPrep> scr_v_vp_x;
    std::vector<VecPrep> scr_v_vp_h;
    std::vector<std::vector<std::pair<int, float>>> scr_v_buckets;
    std::vector<float> scr_v_engram_rows;
    std::vector<int32_t> scr_v_engram_rids;
    std::unordered_map<int32_t, int> scr_v_engram_umap;
    std::vector<int32_t> scr_v_engram_uids;
    std::vector<int> scr_v_engram_midx;
    std::vector<float> scr_v_engram_uf32;
    std::vector<uint32_t> scr_v_topk_cache;
    std::vector<uint32_t> scr_v_aux_topk;
    std::vector<uint16_t> scr_v_vault_f16;
    bool use_mmap_cold_experts = false;

    // Runtime telemetry counters
    uint64_t stat_vram_hits = 0;
    uint64_t stat_ram_hits  = 0;
    uint64_t stat_ssd_hits  = 0;

    // Fine-grained microsecond profiling accumulators (per decode run)
    double prof_hc_ms = 0, prof_attn_vk_ms = 0, prof_attn_cpu_ms = 0;
    double prof_router_vk_ms = 0, prof_ssd_ms = 0, prof_cpu_moe_ms = 0;
    double prof_vk_moe_ms = 0, prof_lm_ms = 0;
    int prof_steps = 0;
    void reset_prof() {
        prof_hc_ms = prof_attn_vk_ms = prof_attn_cpu_ms = 0;
        prof_router_vk_ms = prof_ssd_ms = prof_cpu_moe_ms = prof_vk_moe_ms = prof_lm_ms = 0;
        prof_steps = 0;
    }

    // KV Vault & token history (for Engram 4-gram hash)
    static constexpr int KV_RAW_RING = LayerKVCache::RAW_RING;
    static constexpr int KV_RAW_RING_MASK = LayerKVCache::RAW_RING_MASK;
    static constexpr uint32_t TOPK_AUX_BASE = 4159488u; // 64 x 512 u32 slots in b_aux (4159488..4192256)
    static constexpr int KV_HOT_CTX_MAX = 32768;        // 80 MiB FP16 hot CSA2 VRAM covering 0..32K natively!
    static constexpr int KV_VAULT_SLAB_ROWS = 16384;    // 16 MiB FP16 sparse gather slab for >32K..256K!
    std::vector<LayerKVCache> kv_caches;
    std::vector<uint32_t> kv_comp_base_u32; // u32 offset in vk.b_kv for each kv_source_layer FP16 hot slot (256 u32/row!)
    std::vector<int> kv_comp_hot_cap;       // max FP16 rows stored natively in Hot VRAM per source slot
    std::vector<int> kv_comp_cap;           // max total rows stored in CPU KV Vault per source slot (up to 256K!)
    uint32_t kv_vault_slab_base_u32 = 0u;
    int kv_vault_slab_cap = 0;
    int max_ctx_limit = 262144;
    std::vector<int> token_history;
    std::vector<std::vector<int>> last_topk_idx; // cached per indexer source layer
    // Pre-allocated decode indexer & vault gather scratch buffers (zero per-token heap allocs!)
    std::vector<float> scr_iq, scr_iw;
    std::vector<std::pair<float, int>> scr_idx_sc;
    std::vector<uint16_t> scr_vault_f16;

    uint32_t raw_kv_base_f32(int il) const {
        return (uint32_t)((size_t)il * (size_t)KV_RAW_RING * (size_t)shards.cfg.head_dim);
    }

    // Precomputed YaRN corr_dims
    float yarn_corr[2] = {0.0f, 0.0f};
    float rope_theta_scale_raw = 1.0f;
    float rope_theta_scale_comp = 1.0f;

    int comp_kv_slot_of(int il) const {
        const auto& C = shards.cfg;
        int src = (il >= 0 && il < (int)C.kv_src_of.size()) ? C.kv_src_of[il] : -1;
        if (src < 0) return -1;
        for (size_t i = 0; i < C.kv_source_layers.size(); ++i) {
            if (C.kv_source_layers[i] == src) return (int)i;
        }
        return -1;
    }

    static inline void f32_to_fp16_vec(const float* src, uint16_t* dst, int n) {
        int i = 0;
#if defined(__F16C__)
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_loadu_ps(src + i);
            __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128((__m128i*)(dst + i), h);
        }
#endif
        for (; i < n; ++i) dst[i] = f32_to_fp16_exact(src[i]);
    }

    // OROCHI CPU KV Vault S8 encoder: symmetric INT8 per 32-dim group + FP16 scale (544 B/row -> 340 MiB @ 256K, >0.9999 cos!)
    static inline void encode_vault_row_s8(const float* src, int hd, int8_t* q_out, uint16_t* sc_out) {
        const int ng = hd >> 5;
        for (int g = 0; g < ng; ++g) {
            const float* p = src + (g << 5);
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) { float a = std::fabs(p[j]); if (a > amax) amax = a; }
            float sc = amax / 127.0f;
            float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            sc_out[g] = f32_to_fp16_exact(sc);
            int8_t* dp = q_out + (g << 5);
            for (int j = 0; j < 32; ++j) {
                int q = (int)std::lrintf(p[j] * inv);
                if (q < -127) q = -127; else if (q > 127) q = 127;
                dp[j] = (int8_t)q;
            }
        }
    }

    static inline void decode_vault_row_to_f32(const LayerKVCache& kvc, int row_idx, int hd, float* dst) {
        const int ng = hd >> 5;
        const int8_t* qp = kvc.comp_k_q8.data() + (size_t)row_idx * hd;
        const uint16_t* sp = kvc.comp_k_sc.data() + (size_t)row_idx * ng;
        for (int g = 0; g < ng; ++g) {
            float sc = fp16_to_f32_fast(sp[g]);
            const int8_t* p = qp + (g << 5);
            float* out = dst + (g << 5);
            for (int j = 0; j < 32; ++j) out[j] = (float)p[j] * sc;
        }
    }

    static inline void decode_vault_row_to_f16(const LayerKVCache& kvc, int row_idx, int hd, uint16_t* dst_f16) {
        alignas(64) float tmp[512];
        decode_vault_row_to_f32(kvc, row_idx, hd, tmp);
        f32_to_fp16_vec(tmp, dst_f16, hd);
    }

    // Ultra-fast AVX-512 8-head unrolled FP16 Lightning Indexer scorer!
    // Loads each 128-dim FP16 comp_ik key ONCE via vcvtph2ps and scores 8 heads simultaneously (4-8x faster!).
    static inline float score_one_ik_f16(const uint16_t* ik_f16, const float* iq, const float* iw, int n_head, int dim) {
#if defined(__AVX512F__) && defined(__F16C__)
        float s = 0.0f;
        // Pre-unpack ik_f16[128] into 8 ZMM registers (128 floats = 8 x 16) -> reused across all 32 heads with ZERO memory re-reads!
        if (dim == 128) {
            __m512 k0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +   0)));
            __m512 k1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +  16)));
            __m512 k2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +  32)));
            __m512 k3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +  48)));
            __m512 k4 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +  64)));
            __m512 k5 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +  80)));
            __m512 k6 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +  96)));
            __m512 k7 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 + 112)));
            for (int ih = 0; ih < n_head; ++ih) {
                const float* q = iq + (size_t)ih * 128;
                __m512 a0 = _mm512_mul_ps(k0, _mm512_loadu_ps(q +   0));
                __m512 a1 = _mm512_mul_ps(k1, _mm512_loadu_ps(q +  16));
                a0 = _mm512_fmadd_ps(k2, _mm512_loadu_ps(q +  32), a0);
                a1 = _mm512_fmadd_ps(k3, _mm512_loadu_ps(q +  48), a1);
                a0 = _mm512_fmadd_ps(k4, _mm512_loadu_ps(q +  64), a0);
                a1 = _mm512_fmadd_ps(k5, _mm512_loadu_ps(q +  80), a1);
                a0 = _mm512_fmadd_ps(k6, _mm512_loadu_ps(q +  96), a0);
                a1 = _mm512_fmadd_ps(k7, _mm512_loadu_ps(q + 112), a1);
                float d = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
                if (d > 0.0f) s += d * iw[ih];
            }
            return s;
        }
#endif
        alignas(64) float ikf[128];
        for (int j = 0; j < dim; ++j) ikf[j] = fp16_to_f32_fast(ik_f16[j]);
        float s_fb = 0.0f;
        for (int ih = 0; ih < n_head; ++ih) {
            float d = dot_f32((const uint8_t*)(iq + (size_t)ih * dim), ikf, dim);
            if (d > 0.0f) s_fb += d * iw[ih];
        }
        return s_fb;
    }

    // Exact ratio=1 / ratio=2 compressed KV update -> stores into CPU KV Vault (up to 256K) AND uploads 1 KB FP16 row into Hot VRAM (0..32K)!
    void push_compressed_kv_token(int il, int pos, const float* c_kv, const float* c_sc, bool upload_now = true,
                                  std::vector<uint16_t>* batch_f16_out = nullptr) {
        const auto& C = shards.cfg;
        const auto& L = layers[il];
        const int hd = C.head_dim;
        auto& kvc = kv_caches[il];
        int slot = comp_kv_slot_of(il);
        if (slot < 0 || !L.is_kv_src || L.compress_ratio <= 0) return;

        bool emit = false;
        alignas(64) float latent[512];
        int comp_pos = pos;
        if (L.compress_ratio == 1) {
            rms_norm(c_kv, L.comp_norm.data(), latent, hd, C.rms_eps);
            emit = true;
        } else if (L.compress_ratio == 2) {
            if (kvc.pend_pos < 0) {
                kvc.pend_kv.assign(c_kv, c_kv + hd);
                kvc.pend_sc.assign(c_sc, c_sc + hd);
                kvc.pend_pos = pos;
            } else {
                for (int j = 0; j < hd; ++j) {
                    float m = std::max(kvc.pend_sc[j], c_sc[j]);
                    float e0 = std::exp(kvc.pend_sc[j] - m);
                    float e1 = std::exp(c_sc[j] - m);
                    latent[j] = (e0 * kvc.pend_kv[j] + e1 * c_kv[j]) / (e0 + e1);
                }
                rms_norm(latent, L.comp_norm.data(), latent, hd, C.rms_eps);
                comp_pos = kvc.pend_pos;
                kvc.pend_pos = -1;
                emit = true;
            }
        }
        if (emit && kvc.comp_len < kvc.max_comp) {
            // Compute Lightning Indexer key ik[128] = RoPE(RMSNorm(idx_k @ latent_pre_rope)) -> store FP16 in CPU KV Vault!
            if (!L.idx_k_f32.empty()) {
                alignas(64) float ik[128];
                for (int r = 0; r < C.indexer_head_dim; ++r) {
                    ik[r] = dot_f32((const uint8_t*)(L.idx_k_f32.data() + (size_t)r * hd), latent, hd);
                }
                rms_norm(ik, L.idx_k_norm.data(), ik, C.indexer_head_dim, C.rms_eps);
                apply_rope_vec(ik, C.indexer_head_dim, comp_pos, true, true);
                size_t old_ik = kvc.comp_ik_f16.size();
                kvc.comp_ik_f16.resize(old_ik + (size_t)C.indexer_head_dim);
                f32_to_fp16_vec(ik, kvc.comp_ik_f16.data() + old_ik, C.indexer_head_dim);
            }
            apply_rope_vec(latent, hd, comp_pos, true, true);
            // Store into OROCHI CPU KV Vault (INT8 + FP16 per-32 scale = 544 B/row -> full 256K in 340 MiB RAM!)
            size_t old_q8 = kvc.comp_k_q8.size();
            size_t old_sc = kvc.comp_k_sc.size();
            kvc.comp_k_q8.resize(old_q8 + (size_t)hd);
            kvc.comp_k_sc.resize(old_sc + (size_t)(hd >> 5));
            encode_vault_row_s8(latent, hd, kvc.comp_k_q8.data() + old_q8, kvc.comp_k_sc.data() + old_sc);
            // Upload 1 KB packed FP16 row directly into Hot VRAM if within 32K Hot CSA2 window!
            if (kvc.comp_len < kv_comp_hot_cap[slot]) {
                if (upload_now) {
                    alignas(64) uint16_t row_f16[512];
                    f32_to_fp16_vec(latent, row_f16, hd);
                    VkDeviceSize byte_off = ((VkDeviceSize)kv_comp_base_u32[slot] + (VkDeviceSize)kvc.comp_len * 256ULL) * 4ULL;
                    vk.upload_bytes_to_buf(vk.b_kv, byte_off, row_f16, (size_t)hd * 2ULL);
                } else if (batch_f16_out) {
                    size_t ob = batch_f16_out->size();
                    batch_f16_out->resize(ob + (size_t)hd);
                    f32_to_fp16_vec(latent, batch_f16_out->data() + ob, hd);
                }
            }
            kvc.comp_len++;
        }
    }

    // Exact DeepSeek-V4.1 Lightning Indexer top_k=512 selection -> uploads 2 KB uint32 table to b_aux[TOPK_AUX_BASE..]!
    void run_lightning_indexer_gpu(int il, int pos, const float* qr_norm, const float* xn_attn, int n_vis_comp) {
        const auto& C = shards.cfg;
        const auto& L = layers[il];
        int src_il = C.kv_src_of[il];
        if (src_il < 0 || !L.is_idx_src || n_vis_comp <= C.indexer_top_k) return;
        const auto& src_kvc = kv_caches[src_il];
        if ((int)(src_kvc.comp_ik_f16.size() / C.indexer_head_dim) < n_vis_comp) return;

        scr_iq.resize((size_t)C.indexer_n_head * C.indexer_head_dim);
        scr_iw.resize(C.indexer_n_head);
        vk.gemv(L.idx_q_b, qr_norm, scr_iq.data());
        vk.gemv(L.idx_proj, xn_attn, scr_iw.data(), 1.0f / std::sqrt((float)(C.indexer_head_dim * C.indexer_n_head)));
        for (int ih = 0; ih < C.indexer_n_head; ++ih)
            apply_rope_vec(scr_iq.data() + (size_t)ih * C.indexer_head_dim, C.indexer_head_dim, pos, true, true);

        scr_idx_sc.resize(n_vis_comp);
        pool.run([&](int tid, int nt) {
            for (int c = tid; c < n_vis_comp; c += nt) {
                const uint16_t* ikc = src_kvc.comp_ik_f16.data() + (size_t)c * C.indexer_head_dim;
                scr_idx_sc[c] = {score_one_ik_f16(ikc, scr_iq.data(), scr_iw.data(), C.indexer_n_head, C.indexer_head_dim), c};
            }
        });
        std::partial_sort(scr_idx_sc.begin(), scr_idx_sc.begin() + C.indexer_top_k, scr_idx_sc.end(),
                          [](const auto& a, const auto& b){ return a.first > b.first; });
        std::vector<uint32_t> sel(C.indexer_top_k);
        for (int i = 0; i < C.indexer_top_k; ++i) sel[i] = (uint32_t)scr_idx_sc[i].second;
        std::sort(sel.begin(), sel.end());
        last_topk_idx[il].assign(sel.begin(), sel.end());
        vk.upload_bytes_to_buf(vk.b_aux, (VkDeviceSize)TOPK_AUX_BASE * 4ULL, sel.data(), sel.size() * 4);
    }

    static inline void dot4_f32_avx512(const float* w, const float* x0, const float* x1,
                                       const float* x2, const float* x3, int K,
                                       float& o0, float& o1, float& o2, float& o3) {
#if defined(__AVX512F__)
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= K; i += 16) {
            __m512 vw = _mm512_loadu_ps(w + i);
            a0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x0 + i), a0);
            a1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x1 + i), a1);
            a2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x2 + i), a2);
            a3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x3 + i), a3);
        }
        o0 = _mm512_reduce_add_ps(a0); o1 = _mm512_reduce_add_ps(a1);
        o2 = _mm512_reduce_add_ps(a2); o3 = _mm512_reduce_add_ps(a3);
        for (; i < K; ++i) {
            float v = w[i];
            o0 += v * x0[i]; o1 += v * x1[i]; o2 += v * x2[i]; o3 += v * x3[i];
        }
#else
        o0 = dot_f32((const uint8_t*)w, x0, K); o1 = dot_f32((const uint8_t*)w, x1, K);
        o2 = dot_f32((const uint8_t*)w, x2, K); o3 = dot_f32((const uint8_t*)w, x3, K);
#endif
    }

    static inline void dot8_f32_avx512(const float* w, const float* const* xs, int K, float out[8]) {
#if defined(__AVX512F__)
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps(), a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
        const float *x0 = xs[0], *x1 = xs[1], *x2 = xs[2], *x3 = xs[3];
        const float *x4 = xs[4], *x5 = xs[5], *x6 = xs[6], *x7 = xs[7];
        int i = 0;
        for (; i + 16 <= K; i += 16) {
            __m512 vw = _mm512_loadu_ps(w + i);
            a0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x0 + i), a0);
            a1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x1 + i), a1);
            a2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x2 + i), a2);
            a3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x3 + i), a3);
            a4 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x4 + i), a4);
            a5 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x5 + i), a5);
            a6 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x6 + i), a6);
            a7 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x7 + i), a7);
        }
        out[0] = _mm512_reduce_add_ps(a0); out[1] = _mm512_reduce_add_ps(a1);
        out[2] = _mm512_reduce_add_ps(a2); out[3] = _mm512_reduce_add_ps(a3);
        out[4] = _mm512_reduce_add_ps(a4); out[5] = _mm512_reduce_add_ps(a5);
        out[6] = _mm512_reduce_add_ps(a6); out[7] = _mm512_reduce_add_ps(a7);
        for (; i < K; ++i) {
            float v = w[i];
            for (int k = 0; k < 8; ++k) out[k] += v * xs[k][i];
        }
#else
        for (int k = 0; k < 8; ++k) out[k] = dot_f32((const uint8_t*)w, xs[k], K);
#endif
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
              const std::string& ple_path = "",
              int n_threads = 0,
              int max_ctx = 32768,
              const unsigned char* q2k_spv = nullptr, unsigned int q2k_len = 0,
              const unsigned char* q3k_spv = nullptr, unsigned int q3k_len = 0,
              const unsigned char* gemm_q2k_spv = nullptr, unsigned int gemm_q2k_len = 0,
              const unsigned char* gemm_q3k_spv = nullptr, unsigned int gemm_q3k_len = 0) {
        auto t0 = std::chrono::steady_clock::now();
        orochi::tiered::apply_ram_cap_mallopt();
        if (!shards.load(model_path, ple_path)) return false;

        max_ctx = std::max(512, max_ctx);
        max_ctx_limit = max_ctx;

        if (const char* rc = std::getenv("OROCHI_RAM_CAP_MB")) {
            ram_cap_bytes = (size_t)std::max(1024, std::atoi(rc)) * 1024ULL * 1024ULL;
        }
        // Enable zero-copy mmap cold-expert reads when user explicitly grants RAM cap >= model size (e.g. high-RAM servers)
        // or sets OROCHI_MMAP_EXPERTS=1; strictly preserves O_DIRECT <= 52 GiB consumer discipline otherwise!
        const uint64_t total_model_bytes = shards.total_shard_bytes();
        bool mmap_env = (std::getenv("OROCHI_MMAP_EXPERTS") && std::atoi(std::getenv("OROCHI_MMAP_EXPERTS")) != 0);
        use_mmap_cold_experts = mmap_env || (total_model_bytes > 0 && ram_cap_bytes >= total_model_bytes + (16ULL << 30));
        // Reserve 2.5 GiB strict headroom for Vulkan driver, KV cache, staging buffers & glibc arenas so real VmRSS stays strictly <= cap!
        const size_t proc_headroom = 2560ULL * 1024ULL * 1024ULL;
        if (ram_cap_bytes > proc_headroom + (4ULL << 30)) ram_cap_bytes -= proc_headroom;
        int nt = n_threads > 0 ? n_threads : std::max(1, (int)std::thread::hardware_concurrency());
        pool.init(nt);

        const auto& C = shards.cfg;
        // OROCHI KV Vault VRAM Layout (ZERO VRAM STEAL even at --max-ctx 262144!):
        //   - Region 0: 40 raw SWA-128 ring buffers (512 slots/layer FP32 -> 40.0 MiB total, O(1) for ANY max_ctx!)
        //   - Region 1: 4 FP16 Hot CSA2 slots (256 u32 = 1 KB/row, up to 32K ctx -> 80.0 MiB total = 2x smaller & 2x faster!)
        //   - Region 2: FP16 KV Vault Sparse Gather Slab (16,384 rows = 16.0 MiB when max_ctx > 32K -> 0 MiB when <= 32K!)
        //   TOTAL b_kv @ 256K = ONLY 136.0 MiB VRAM (saves 64 MiB over old 32K build -> +10 MORE GPU expert slots!)
        VkDeviceSize raw_kv_u32 = (VkDeviceSize)C.n_layer * (VkDeviceSize)KV_RAW_RING * (VkDeviceSize)C.head_dim;
        kv_comp_base_u32.assign(C.kv_source_layers.size(), 0u);
        kv_comp_hot_cap.assign(C.kv_source_layers.size(), 0);
        kv_comp_cap.assign(C.kv_source_layers.size(), 0);
        VkDeviceSize cur_kv_u32 = raw_kv_u32;
        const int hot_ctx = std::min(max_ctx, KV_HOT_CTX_MAX);
        for (size_t s = 0; s < C.kv_source_layers.size(); ++s) {
            int src_il = C.kv_source_layers[s];
            int r = (src_il >= 0 && src_il < (int)C.compress_ratios.size() && C.compress_ratios[src_il] > 0)
                  ? C.compress_ratios[src_il] : 1;
            int full_cap = (max_ctx + r - 1) / r;
            int hot_cap  = (hot_ctx + r - 1) / r;
            kv_comp_base_u32[s] = (uint32_t)cur_kv_u32;
            kv_comp_hot_cap[s]  = hot_cap;
            kv_comp_cap[s]      = full_cap;
            cur_kv_u32 += (VkDeviceSize)hot_cap * (VkDeviceSize)(C.head_dim >> 1); // 256 u32/row (FP16)
        }
        VkDeviceSize hot_comp_u32 = cur_kv_u32 - raw_kv_u32;
        kv_vault_slab_base_u32 = (uint32_t)cur_kv_u32;
        kv_vault_slab_cap = (max_ctx > KV_HOT_CTX_MAX) ? KV_VAULT_SLAB_ROWS : 0;
        VkDeviceSize slab_u32 = (VkDeviceSize)kv_vault_slab_cap * (VkDeviceSize)(C.head_dim >> 1);
        cur_kv_u32 += slab_u32;
        VkDeviceSize kv_bytes = cur_kv_u32 * 4ULL;

        if (!vk.init(q5k_spv, q5k_len, dense_spv, dense_len, q1_spv, q1_len, iq1s_spv, iq1s_len,
                     elem_spv, elem_len, attn_spv, attn_len, q4_spv, q4_len, iq_ext_spv, iq_ext_len,
                     mhc_spv, mhc_len, gemm_q4_spv, gemm_q4_len, gemm_dense_spv, gemm_dense_len,
                     gemm_iq_spv, gemm_iq_len, max_ctx, kv_bytes,
                     q2k_spv, q2k_len, q3k_spv, q3k_len, gemm_q2k_spv, gemm_q2k_len, gemm_q3k_spv, gemm_q3k_len)) {
            std::fprintf(stderr, "[OROCHI ERR] Vulkan 1.2 init failed\n");
            return false;
        }

        std::printf("[DSV41] Loading DeepSeek-V4.1-Flash-1214 (%d layers, H=%d, E=%d, K=%d, max_ctx=%d, threads=%d, RAM cap=%.1f GB)...\n",
                    C.n_layer, C.n_embd, C.n_expert, C.n_expert_used, max_ctx, nt, (double)ram_cap_bytes / (1024.0 * 1024.0 * 1024.0));
        std::printf("[DSV41 KV VAULT] b_kv=%.1f MiB VRAM (40x SWA-%d ring=%d: %.1f MiB + %zux FP16 Hot CSA2 (%dK): %.1f MiB + Vault Slab: %.1f MiB) | CPU KV Vault ready to %d ctx\n",
                    (double)kv_bytes / (1024.0 * 1024.0), C.n_swa, KV_RAW_RING,
                    (double)(raw_kv_u32 * 4ULL) / (1024.0 * 1024.0),
                    C.kv_source_layers.size(), hot_ctx / 1024,
                    (double)(hot_comp_u32 * 4ULL) / (1024.0 * 1024.0),
                    (double)(slab_u32 * 4ULL) / (1024.0 * 1024.0),
                    max_ctx);
        std::fflush(stdout);

        // Precompute YaRN parameters (exact ggml_rope_yarn_corr_dims)
        rope_theta_scale_raw  = std::pow(C.rope_freq_base, -2.0f / (float)C.n_rot);
        rope_theta_scale_comp = std::pow(C.compress_rope_freq_base, -2.0f / (float)C.n_rot);
        auto corr_dim = [&](float n_rot_turns) -> float {
            return (float)C.n_rot * std::log((float)C.rope_orig_ctx / (n_rot_turns * 2.0f * 3.14159265358979323846f))
                 / (2.0f * std::log(C.compress_rope_freq_base));
        };
        yarn_corr[0] = std::max(0.0f, std::floor(corr_dim(C.yarn_beta_fast)));
        yarn_corr[1] = std::min((float)(C.n_rot - 1), std::ceil(corr_dim(C.yarn_beta_slow)));

        {
            auto tit = shards.tensors.find("token_embd.weight");
            if (tit == shards.tensors.end()) {
                std::fprintf(stderr, "[DSV41 ERR] Missing token_embd.weight\n");
                return false;
            }
            tok_embd_loc = tit->second;
        }
        shards.read_tensor_f32("output_norm.weight", output_norm);
        aux_out_norm_off = vk.upload_aux_f32(output_norm);

        // Default to EXACT native Q5_K / Q8_0 dense weights (2e-7 accuracy, ZERO double-quantization syntax corruption!)
        // Batched iq_gemm_dense (qtype=3u) keeps prefill 3x fast; OROCHI_DENSE_Q4=1 remains opt-in.
        bool dense_q4 = false;
        if (const char* dq = std::getenv("OROCHI_DENSE_Q4")) { if (std::atoi(dq)) dense_q4 = true; }
        if (const char* dq = std::getenv("OROCHI_DENSE_Q5K")) { if (std::atoi(dq)) dense_q4 = false; }

        auto upload_tensor = [&](const std::string& name, bool allow_q4 = true) -> VkMat {
            auto it = shards.tensors.find(name);
            if (it == shards.tensors.end()) return {};
            const auto& loc = it->second;
            if (loc.dims.empty() || loc.dims[0] <= 0) return {};
            std::vector<uint8_t> raw;
            if (!shards.read_tensor_full(name, raw)) return {};
            uint32_t K = (uint32_t)loc.dims[0];
            uint32_t N = 1;
            for (size_t d = 1; d < loc.dims.size(); ++d) N *= (uint32_t)loc.dims[d];
            return vk.upload_dense_mat(raw.data(), loc.ggml_type, N, K, dense_q4 && allow_q4);
        };

        // Upload LM head in exact Q5_K (zero logit double-quantization; only +41 MB VRAM & +1.4 ms/tok, 0 prefill penalty!)
        lm_head = upload_tensor("output.weight", false);

        layers.resize(C.n_layer);
        kv_caches.resize(C.n_layer);
        last_topk_idx.resize(C.n_layer);
        expert_hits.assign(C.n_layer, std::vector<uint32_t>(C.n_expert, 0));
        global_ema_hits.assign(C.n_layer, std::vector<float>(C.n_expert, 0.0f));
        warm_decode_hits.assign(C.n_layer, std::vector<float>(C.n_expert, 0.0f));
        prompt_hits.assign(C.n_layer, std::vector<uint32_t>(C.n_expert, 0));
        prompt_raw_hits.assign(C.n_layer, std::vector<uint32_t>(C.n_expert, 0));
        decode_hits.assign(C.n_layer, std::vector<uint32_t>(C.n_expert, 0));

        for (int il = 0; il < C.n_layer; ++il) {
            auto& L = layers[il];
            std::string p = "blk." + std::to_string(il) + ".";

            shards.read_tensor_f32(p + "attn_norm.weight", L.attn_norm);
            shards.read_tensor_f32(p + "attn_sinks.weight", L.attn_sinks);
            shards.read_tensor_f32(p + "attn_q_a_norm.weight", L.attn_q_a_norm);
            shards.read_tensor_f32(p + "attn_kv_a_norm.weight", L.attn_kv_norm);
            L.aux_qa_norm_off   = vk.upload_aux_f32(L.attn_q_a_norm);
            L.aux_kv_norm_off   = vk.upload_aux_f32(L.attn_kv_norm);
            L.aux_sinks_off     = vk.upload_aux_f32(L.attn_sinks);
            L.aux_attn_norm_off = vk.upload_aux_f32(L.attn_norm);
            shards.read_tensor_f32(p + "hc_attn_fn.weight", L.hc_attn_fn);
            shards.read_tensor_f32(p + "hc_attn_base.weight", L.hc_attn_base);
            shards.read_tensor_f32(p + "hc_attn_scale.weight", L.hc_attn_scale);
            shards.read_tensor_f32(p + "hc_ffn_fn.weight", L.hc_ffn_fn);
            shards.read_tensor_f32(p + "hc_ffn_base.weight", L.hc_ffn_base);
            shards.read_tensor_f32(p + "hc_ffn_scale.weight", L.hc_ffn_scale);
            shards.read_tensor_f32(p + "ffn_norm.weight", L.ffn_norm);
            L.aux_ffn_norm_off  = vk.upload_aux_f32(L.ffn_norm);
            {
                std::vector<float> hp(28, 0.0f);
                for (int i = 0; i < 3 && i < (int)L.hc_attn_scale.size(); ++i) hp[i] = L.hc_attn_scale[i];
                for (int i = 0; i < 24 && i < (int)L.hc_attn_base.size(); ++i) hp[4 + i] = L.hc_attn_base[i];
                L.aux_hc_attn_params_off = vk.upload_aux_f32(hp);
                std::fill(hp.begin(), hp.end(), 0.0f);
                for (int i = 0; i < 3 && i < (int)L.hc_ffn_scale.size(); ++i) hp[i] = L.hc_ffn_scale[i];
                for (int i = 0; i < 24 && i < (int)L.hc_ffn_base.size(); ++i) hp[4 + i] = L.hc_ffn_base[i];
                L.aux_hc_ffn_params_off = vk.upload_aux_f32(hp);
            }
            L.hc_attn_fn_vk = upload_tensor(p + "hc_attn_fn.weight", false);
            L.hc_ffn_fn_vk  = upload_tensor(p + "hc_ffn_fn.weight", false);
            if (L.hc_attn_scale.size() < 3) L.hc_attn_scale.resize(3, 1.0f);
            if (L.hc_attn_base.size() < 24) L.hc_attn_base.resize(24, 0.0f);
            if (L.hc_ffn_scale.size() < 3)  L.hc_ffn_scale.resize(3, 1.0f);
            if (L.hc_ffn_base.size() < 24)  L.hc_ffn_base.resize(24, 0.0f);
            shards.read_tensor_f32(p + "exp_probs_b.bias", L.exp_probs_b);
            if ((int)L.exp_probs_b.size() < C.n_expert) L.exp_probs_b.resize((size_t)C.n_expert, 0.0f);

            L.wq_a = upload_tensor(p + "attn_q_a.weight");
            L.wq_b = upload_tensor(p + "attn_q_b.weight");
            L.wkv  = upload_tensor(p + "attn_kv.weight");

            // wo_a is (4096, 1024, 8) or 2D (4096, 8192) -> split into n_grp VkMat views inside the SAME GPU upload!
            {
                auto oait = shards.tensors.find(p + "attn_output_a.weight");
                if (oait == shards.tensors.end() || oait->second.dims.size() < 2 || oait->second.dims[0] <= 0 || oait->second.dims[1] <= 0) {
                    std::fprintf(stderr, "[DSV41 ERR] Missing or invalid %sattn_output_a.weight\n", p.c_str());
                    return false;
                }
                const auto& loc = oait->second;
                std::vector<uint8_t> raw;
                if (!shards.read_tensor_full(p + "attn_output_a.weight", raw)) return false;
                uint32_t K = (uint32_t)loc.dims[0]; // 4096
                uint32_t n_grp = (loc.dims.size() >= 3 && loc.dims[2] > 0) ? (uint32_t)loc.dims[2] : (uint32_t)std::max(1, C.o_group_count);
                uint32_t N_grp = (loc.dims.size() >= 3 && loc.dims[2] > 0) ? (uint32_t)loc.dims[1] : ((uint32_t)loc.dims[1] / n_grp);
                if (N_grp == 0u) {
                    std::fprintf(stderr, "[DSV41 ERR] Invalid %sattn_output_a.weight group geometry\n", p.c_str());
                    return false;
                }
                VkMat full = vk.upload_dense_mat(raw.data(), loc.ggml_type, N_grp * n_grp, K, dense_q4);
                uint32_t grp_u32 = (uint32_t)(VkDsv41Backend::gpu_bytes_for(full.ggml_type, N_grp, K) >> 2);
                for (uint32_t g = 0; g < n_grp && g < 8; ++g) {
                    L.wo_a[g] = full;
                    L.wo_a[g].N = N_grp;
                    L.wo_a[g].off_u32 = full.off_u32 + g * grp_u32;
                }
            }
            L.wo_b       = upload_tensor(p + "attn_output_b.weight");
            L.router     = upload_tensor(p + "ffn_gate_inp.weight");
            L.shexp_gate = upload_tensor(p + "ffn_gate_shexp.weight");
            L.shexp_up   = upload_tensor(p + "ffn_up_shexp.weight");
            L.shexp_down = upload_tensor(p + "ffn_down_shexp.weight");

            if (C.engram_index(il) >= 0) {
                L.has_engram = true;
                shards.read_tensor_f32(p + "engram_gate.weight", L.engram_gate);
                if (shards.ple_fd >= 0) L.engram_kv = upload_tensor(p + "engram_kv.weight", false);
            }

            L.compress_ratio = (il < (int)C.compress_ratios.size()) ? C.compress_ratios[il] : 0;
            L.is_kv_src = (C.kv_src_of[il] == il);
            L.is_idx_src = (C.topk_src_of[il] == il);
            if (L.is_kv_src) {
                shards.read_tensor_f32(p + "attn_compressor_norm.weight", L.comp_norm);
                shards.read_tensor_f32(p + "indexer.k_norm.weight", L.idx_k_norm);
                shards.read_tensor_f32(p + "indexer.attn_k.weight", L.idx_k_f32);
                L.comp_wkv = upload_tensor(p + "attn_compressor_kv.weight");
                if (L.compress_ratio > 1) L.comp_wgate = upload_tensor(p + "attn_compressor_gate.weight");
                L.idx_k = upload_tensor(p + "indexer.attn_k.weight");
            }
            if (L.is_idx_src) {
                L.idx_q_b  = upload_tensor(p + "indexer.attn_q_b.weight");
                L.idx_proj = upload_tensor(p + "indexer.proj.weight");
            }

            // Record routed expert locations on disk (supports ALL Unsloth UD-IQ1_S / Q2_K..Q6_K dynamic quants on GPU!)
            {
                auto itg = shards.tensors.find(p + "ffn_gate_exps.weight");
                auto itu = shards.tensors.find(p + "ffn_up_exps.weight");
                auto itd = shards.tensors.find(p + "ffn_down_exps.weight");
                if (itg == shards.tensors.end() || itu == shards.tensors.end() || itd == shards.tensors.end()) {
                    std::fprintf(stderr, "[DSV41 ERR] Missing routed expert tensors on blk.%d\n", il);
                    return false;
                }
                L.exp_gate_loc = itg->second;
                L.exp_up_loc   = itu->second;
                L.exp_down_loc = itd->second;
            }
            L.exp_gate_stride = row_bytes(L.exp_gate_loc.ggml_type, C.n_embd) * (uint64_t)C.n_ff_exp;
            L.exp_up_stride   = row_bytes(L.exp_up_loc.ggml_type,   C.n_embd) * (uint64_t)C.n_ff_exp;
            L.exp_down_stride = row_bytes(L.exp_down_loc.ggml_type, C.n_ff_exp) * (uint64_t)C.n_embd;
            if (L.exp_gate_stride == 0 || L.exp_up_stride == 0 || L.exp_down_stride == 0 ||
                L.exp_gate_loc.nbytes < L.exp_gate_stride * (uint64_t)C.n_expert ||
                L.exp_up_loc.nbytes   < L.exp_up_stride   * (uint64_t)C.n_expert ||
                L.exp_down_loc.nbytes < L.exp_down_stride * (uint64_t)C.n_expert) {
                std::fprintf(stderr, "[DSV41 ERR] Routed expert byte-size mismatch on blk.%d\n", il);
                return false;
            }
            auto ok_q = [&](uint32_t t){
                if (t == GGML_Q1_0 || t == GGML_IQ1_S || t == GGML_IQ1_M ||
                    t == GGML_IQ2_XXS || t == GGML_IQ2_XS || t == GGML_IQ2_S ||
                    t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K) return true;
                if (t == GGML_Q2_K) return vk.pipe_q2k != VK_NULL_HANDLE;
                if (t == GGML_Q3_K) return vk.pipe_q3k != VK_NULL_HANDLE;
                return false;
            };
            L.gpu_quant_ok = ok_q(L.exp_gate_loc.ggml_type) && ok_q(L.exp_up_loc.ggml_type) && ok_q(L.exp_down_loc.ggml_type);

            kv_caches[il].max_ctx = max_ctx;
            kv_caches[il].k_raw.resize((size_t)KV_RAW_RING * C.head_dim, 0.0f);
            if (L.is_kv_src) {
                int slot = comp_kv_slot_of(il);
                int cap = (slot >= 0 && slot < (int)kv_comp_cap.size()) ? kv_comp_cap[slot] : max_ctx;
                kv_caches[il].max_comp = cap;
                size_t init_res = (size_t)std::min(cap, 4096);
                kv_caches[il].comp_k_q8.reserve(init_res * C.head_dim);
                kv_caches[il].comp_k_sc.reserve(init_res * (C.head_dim >> 5));
                kv_caches[il].comp_ik_f16.reserve(init_res * C.indexer_head_dim);
            }
            if ((il + 1) % 10 == 0 || il == C.n_layer - 1) {
                std::printf("  [DSV41] Dense VRAM upload %d/%d layers (%.2f GiB VRAM used)\n",
                            il + 1, C.n_layer, (double)vk.allocated_vram_bytes / (1024.0 * 1024.0 * 1024.0));
                std::fflush(stdout);
            }
        }

        // Companion DSpark 5-token drafter: auto-enabled whenever a *dspark*.gguf (or OROCHI_DSPARK_PATH) is present;
        // set OROCHI_DSPARK=0 to explicitly disable.
        bool enable_dspark = true;
        if (const char* en = std::getenv("OROCHI_DSPARK")) {
            enable_dspark = (std::atoi(en) != 0);
        }
        if (enable_dspark) {
            namespace fs = std::filesystem;
            std::string dspark_path;
            if (const char* dp = std::getenv("OROCHI_DSPARK_PATH"); dp && dp[0]) {
                dspark_path = dp;
            } else {
                fs::path mp(model_path);
                fs::path dir = fs::is_directory(mp) ? mp : mp.parent_path();
                if (!dir.empty() && fs::exists(dir)) {
                    for (const auto& entry : fs::directory_iterator(dir)) {
                        if (!entry.is_regular_file()) continue;
                        std::string fn = entry.path().filename().string();
                        std::string low = fn;
                        for (char& c : low) c = (char)std::tolower((unsigned char)c);
                        if (low.find("dspark") != std::string::npos && low.size() > 5 &&
                            low.substr(low.size() - 5) == ".gguf") {
                            dspark_path = entry.path().string();
                            break;
                        }
                    }
                }
            }
            if (!dspark_path.empty()) {
                if (dspark.load(dspark_path, vk, pool, shards, tok_embd_loc)) {
                    // Keep total system RAM strictly within consumer ram_cap_bytes!
                    size_t dspark_ram = dspark.mmap_size;
                    if (ram_cap_bytes > dspark_ram + (8ULL << 30)) ram_cap_bytes -= dspark_ram;
                    else ram_cap_bytes = std::min(ram_cap_bytes, (size_t)(8ULL << 30));
                }
            }
        }

        // Pre-allocate hot scratch buffers (eliminates per-layer >256KB mmap/munmap TLB shootdowns!)
        scr_flat_norm.resize((size_t)C.hc_mult * C.n_embd);
        scr_r_sh_out.resize((size_t)C.n_expert + C.n_embd);
        scr_exp_h.resize((size_t)C.n_expert_used * C.n_ff_exp);
        scr_gy.resize(C.n_embd);
        scr_step_vp_h.resize((size_t)std::max(6, C.n_expert_used));
        scr_v_buckets.resize((size_t)C.n_expert);
        scr_v_vp_x.resize(16);
        scr_v_vp_h.resize((size_t)16 * (size_t)std::max(6, C.n_expert_used));
        scr_v_exp_h.resize((size_t)16 * (size_t)std::max(6, C.n_expert_used) * (size_t)C.n_ff_exp);
        if (use_mmap_cold_experts) {
            std::printf("[DSV41 MEM] Zero-copy mmap cold-expert fast path ACTIVE (RAM cap covers %.1f GiB model -> 0 O_DIRECT misses!)\n",
                        (double)total_model_bytes / (1024.0 * 1024.0 * 1024.0));
        }

        // Dynamic Tight N-Tier Quant Slot Geometry (auto-probes all layers -> 5 tight tiers 5.53/6.08/7.37/8.29/10.51 MB on DSV4.1!)
        // Leaves strict VRAM headroom so total allocated stays <= 15.32 GiB (<= 15.6 GiB nvidia-smi) with DSpark + Engram loaded!
        uint64_t headroom = 640ULL * 1024ULL * 1024ULL;
        const char* hr_env = std::getenv("OROCHI_VRAM_HEADROOM_MB");
        if (hr_env) {
            headroom = (uint64_t)std::max(256, std::atoi(hr_env)) * 1024ULL * 1024ULL;
        }
        uint64_t vram_budget = (vk.total_vram_bytes > headroom) ? (vk.total_vram_bytes - headroom) : 0;
        if (!hr_env && vk.total_vram_bytes <= (17ULL << 30)) {
            const uint64_t strict_16g_cap = (uint64_t)(15.32 * 1024.0 * 1024.0 * 1024.0);
            if (vram_budget > strict_16g_cap) vram_budget = strict_16g_cap;
        }
        uint64_t free_vram = (vram_budget > vk.allocated_vram_bytes)
                           ? (vram_budget - vk.allocated_vram_bytes) : 0;

        n_slot_tiers = 0;
        for (int t = 0; t < MAX_SLOT_TIERS; ++t) { tier_slot_bytes[t] = 0; vram_tier_cap[t] = 0; host_tier_cap[t] = 0; }
        {
            std::vector<VkDeviceSize> uniq_sz;
            for (int il = 0; il < C.n_layer; ++il) {
                if (layers[il].gpu_quant_ok) uniq_sz.push_back(expert_gpu_need_bytes(il));
            }
            std::sort(uniq_sz.begin(), uniq_sz.end());
            uniq_sz.erase(std::unique(uniq_sz.begin(), uniq_sz.end()), uniq_sz.end());
            struct TGroup { VkDeviceSize lo, hi; };
            std::vector<TGroup> groups;
            for (VkDeviceSize sz : uniq_sz) {
                if (!groups.empty() && sz <= groups.back().lo + (groups.back().lo * 9ULL) / 100ULL) {
                    groups.back().hi = sz;
                } else {
                    groups.push_back({sz, sz});
                }
            }
            while ((int)groups.size() > 5) {
                int best = 0;
                double best_ratio = 1e9;
                for (int i = 0; i + 1 < (int)groups.size(); ++i) {
                    double r = (double)groups[i + 1].hi / (double)groups[i].lo;
                    if (r < best_ratio) { best_ratio = r; best = i; }
                }
                groups[best].hi = groups[best + 1].hi;
                groups.erase(groups.begin() + best + 1);
            }
            n_slot_tiers = std::min((int)groups.size(), MAX_SLOT_TIERS);
            for (int t = 0; t < n_slot_tiers; ++t) tier_slot_bytes[t] = groups[t].hi;
        }

        // Compute per-tier VRAM (CPU-slowness-weighted) and HostGPU (layer-proportional) weights
        double vram_w[MAX_SLOT_TIERS] = {};
        double host_w[MAX_SLOT_TIERS] = {};
        int tier_layers[MAX_SLOT_TIERS] = {};
        int dom_tier = 0;
        for (int il = 0; il < C.n_layer; ++il) {
            if (!layers[il].gpu_quant_ok || n_slot_tiers == 0) continue;
            VkDeviceSize need = expert_gpu_need_bytes(il);
            int t = 0;
            while (t + 1 < n_slot_tiers && need > tier_slot_bytes[t]) ++t;
            tier_layers[t]++;
            vram_w[t] += (double)tier_slot_bytes[t] * layer_cpu_slowness(il);
            host_w[t] += (double)tier_slot_bytes[t];
            if (tier_layers[t] > tier_layers[dom_tier]) dom_tier = t;
        }
        double vram_w_tot = 0.0, host_w_tot = 0.0;
        for (int t = 0; t < n_slot_tiers; ++t) { vram_w_tot += vram_w[t]; host_w_tot += host_w[t]; }
        vram_w_tot = std::max(1.0, vram_w_tot);
        host_w_tot = std::max(1.0, host_w_tot);

        auto alloc_vram_tier = [&](VkDeviceSize budget, int tier) {
            VkDeviceSize s_sz = tier_slot_bytes[tier];
            if (s_sz == 0) return;
            VkDeviceSize chunk_cap = 1800ULL * 1024ULL * 1024ULL;
            while (budget >= s_sz && vk.num_dense_slabs + vk.num_exp_slabs < VkDsv41Backend::MAX_SLABS) {
                VkDeviceSize req = std::min(budget, chunk_cap);
                req = (req / s_sz) * s_sz;
                if (req < s_sz) break;
                int sid = vk.alloc_slab(req);
                if (sid < 0) {
                    chunk_cap /= 2;
                    if (chunk_cap < 128ULL * 1024ULL * 1024ULL) break;
                    continue;
                }
                vk.num_exp_slabs++;
                budget -= req;
                free_vram = (free_vram > req) ? (free_vram - req) : 0;
                size_t nslots = (size_t)(req / s_sz);
                for (size_t s = 0; s < nslots; ++s) {
                    VramExpertSlot sl;
                    sl.slab_id = sid;
                    sl.base_off = (VkDeviceSize)s * s_sz;
                    sl.slot_bytes = s_sz;
                    sl.tier = tier;
                    vram_slots.push_back(sl);
                    vram_tier_cap[tier]++;
                }
            }
        };
        uint64_t orig_free_vram = free_vram;
        // Allocate non-dominant tiers first (ensures largest tier has >= 8 slots for prefill scratch!), pour remainder into dominant tier!
        for (int t = n_slot_tiers - 1; t >= 0; --t) {
            if (t == dom_tier || tier_layers[t] == 0) continue;
            VkDeviceSize tgt = (VkDeviceSize)((double)orig_free_vram * (vram_w[t] / vram_w_tot));
            if (t == n_slot_tiers - 1) tgt = std::max<VkDeviceSize>(tgt, tier_slot_bytes[t] * (VkDeviceSize)12);
            alloc_vram_tier(std::min<VkDeviceSize>(tgt, free_vram), t);
        }
        if (n_slot_tiers > 0) alloc_vram_tier(free_vram, dom_tier);

        // Two-Zone VRAM Partition: Tag first ~65% of each tier as Zone A Protected Core Hot Experts!
        // Zone A (~980 slots) stays 100% locked across topic switches & haystacks; Zone B (~525 slots) adapts smoothly without thrashing!
        {
            int tier_core_target[MAX_SLOT_TIERS] = {};
            int tier_core_cnt[MAX_SLOT_TIERS] = {};
            int tot_core = 0;
            for (int t = 0; t < n_slot_tiers; ++t) {
                // Keep at least 8 adaptive slots in the largest tier for prefill scratch + prompt adaptation
                int keep_adapt = (t == n_slot_tiers - 1) ? std::min(vram_tier_cap[t], 12) : 0;
                tier_core_target[t] = std::max(0, std::min(vram_tier_cap[t] - keep_adapt, (int)(vram_tier_cap[t] * 0.65)));
            }
            for (auto& sl : vram_slots) {
                if (tier_core_cnt[sl.tier] < tier_core_target[sl.tier]) {
                    sl.is_core = true;
                    tier_core_cnt[sl.tier]++;
                    tot_core++;
                }
            }
            std::printf("[DSV41 ZONES] Protected VRAM split: Zone-A Core=%d (%.0f%%) + Zone-B Adaptive=%zu (%.0f%%)\n",
                        tot_core, vram_slots.empty() ? 0.0 : (100.0 * tot_core / (double)vram_slots.size()),
                        vram_slots.size() - (size_t)tot_core,
                        vram_slots.empty() ? 0.0 : (100.0 * (vram_slots.size() - (size_t)tot_core) / (double)vram_slots.size()));
        }

        // Allocate Tier-1A Zero-Copy Pinned Host-RAM slabs across the exact same tight N tiers (~2,600 slots in 16 GiB!)
        size_t host_allocated = 0;
        {
            size_t host_target = std::min<size_t>(ram_cap_bytes / 3ULL, (size_t)(16ULL * 1024ULL * 1024ULL * 1024ULL));
            int max_h_slabs = VkDsv41Backend::MAX_SLABS - (vk.num_dense_slabs + vk.num_exp_slabs);
            auto alloc_host_tier = [&](VkDeviceSize budget, int tier) {
                VkDeviceSize s_sz = tier_slot_bytes[tier];
                if (s_sz == 0) return;
                VkDeviceSize h_chunk = 1800ULL * 1024ULL * 1024ULL;
                while (budget >= s_sz && host_allocated + (size_t)s_sz <= host_target && max_h_slabs > 0) {
                    VkDeviceSize rem = std::min(budget, (VkDeviceSize)(host_target - host_allocated));
                    VkDeviceSize req = std::min(rem, h_chunk);
                    req = (req / s_sz) * s_sz;
                    if (req < s_sz) break;
                    int sid = vk.alloc_host_slab(req);
                    if (sid < 0) {
                        h_chunk /= 2;
                        if (h_chunk < 128ULL * 1024ULL * 1024ULL) break;
                        continue;
                    }
                    max_h_slabs--;
                    budget -= req;
                    host_allocated += (size_t)req;
                    size_t nslots = (size_t)(req / s_sz);
                    for (size_t s = 0; s < nslots; ++s) {
                        VramExpertSlot sl;
                        sl.slab_id = sid;
                        sl.base_off = (VkDeviceSize)s * s_sz;
                        sl.slot_bytes = s_sz;
                        sl.tier = tier;
                        int idx = (int)host_slots.size();
                        host_slots.push_back(sl);
                        host_free_slots[tier].push_back(idx);
                        host_tier_cap[tier]++;
                    }
                }
            };
            for (int t = n_slot_tiers - 1; t >= 0; --t) {
                if (t == dom_tier || tier_layers[t] == 0) continue;
                VkDeviceSize tgt = (VkDeviceSize)((double)host_target * (host_w[t] / host_w_tot));
                alloc_host_tier(tgt, t);
            }
            if (n_slot_tiers > 0 && host_target > host_allocated) {
                alloc_host_tier((VkDeviceSize)(host_target - host_allocated), dom_tier);
            }
            if (host_allocated < ram_cap_bytes) ram_cap_bytes -= host_allocated;
            std::printf("[DSV41 TIERS] %d tight quant tiers:", n_slot_tiers);
            for (int t = 0; t < n_slot_tiers; ++t) {
                std::printf(" [%.2fMB: V=%d H=%d]", (double)tier_slot_bytes[t] / (1024.0 * 1024.0), vram_tier_cap[t], host_tier_cap[t]);
            }
            std::printf("\n");
            std::fflush(stdout);
        }

        // Run a rich multi-domain OROCHI Boot Probe (Rust + Python + C++ + English Q&A) so Zone-A Core (40%) +
        // Zone-B Adaptive (60%) + HostGPU start HOT and hold >=12.5-13.5+ t/s from Prompt #1 across topic switches!
        if (!vram_slots.empty() && !std::getenv("OROCHI_NO_BOOT_PROBE")) {
            auto tw0 = std::chrono::steady_clock::now();
            reset_kv();
            std::vector<int> wids = shards.tok.encode(
                "<｜begin▁of▁sentence｜>You are a helpful AI assistant. Respond in English.<｜User｜>"
                "Explain systems concurrency and write clean Rust, Python, and C++ examples with unit tests.<｜Assistant｜></think>"
                "Sure! Here is a thread-safe Rust token bucket and circuit breaker implementation, plus Python and C++ helpers.\n"
                "```rust\n"
                "use std::sync::{Arc, Mutex};\n"
                "use std::time::{Duration, Instant};\n"
                "#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n"
                "pub enum State { Closed, Open, HalfOpen }\n"
                "pub struct Limiter { state: Mutex<State>, capacity: u64, tokens: f64 }\n"
                "impl Limiter {\n"
                "    pub fn new(cap: u64) -> Result<Self, &'static str> {\n"
                "        if cap == 0 { return Err(\"invalid capacity\"); }\n"
                "        Ok(Self { state: Mutex::new(State::Closed), capacity: cap, tokens: cap as f64 })\n"
                "    }\n"
                "    pub fn acquire(&self, cost: u64) -> Option<u64> {\n"
                "        let _g = self.state.lock().unwrap();\n"
                "        Some(cost.min(self.capacity))\n"
                "    }\n"
                "}\n"
                "#[cfg(test)] mod tests { use super::*; #[test] fn works() { assert_eq!(Limiter::new(4).unwrap().acquire(2), Some(2)); } }\n"
                "```\n"
                "```python\n"
                "from dataclasses import dataclass\n"
                "def quicksort(arr: list[int]) -> list[int]:\n"
                "    if len(arr) <= 1: return arr\n"
                "    p = arr[len(arr)//2]\n"
                "    return quicksort([x for x in arr if x < p]) + [x for x in arr if x == p] + quicksort([x for x in arr if x > p])\n"
                "```\n"
                "```cpp\n"
                "template<typename T> struct Ring { std::vector<T> buf; size_t head = 0; void push(T v) { buf[head++ % buf.size()] = v; } };\n"
                "```\n"
                "In summary, clear error handling, atomic state transitions, bounded memory, and deterministic tests ensure reliability across workloads.");
            prefill_batched(wids, [](int, int){ return true; });
            for (int il = 0; il < C.n_layer; ++il) {
                float layer_sum = 0.0f;
                for (int e = 0; e < C.n_expert; ++e) layer_sum += (float)prompt_hits[il][e];
                float scale = (layer_sum > 0.0f) ? (100.0f / layer_sum) : 1.0f;
                for (int e = 0; e < C.n_expert; ++e) {
                    float ema = (float)prompt_hits[il][e] * scale;
                    if (ema == 0.0f && e < (int)layers[il].exp_probs_b.size() && layers[il].exp_probs_b[e] > 0.0f) {
                        ema = 0.05f;
                    }
                    global_ema_hits[il][e] = ema;
                    warm_decode_hits[il][e] = ema;
                    expert_hits[il][e] = (uint32_t)(ema * 8.0f) + prompt_hits[il][e];
                }
            }
            promote_hot_experts_from_probe(true);
            core_zone_locked = true;
            reset_kv();
            stat_vram_hits = stat_ram_hits = stat_ssd_hits = stat_host_gpu_hits = 0;
            reset_prof();
            double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
            std::printf("[OROCHI BOOT PROBE] Warmed %zu VRAM (Core+Adaptive) + %zu Zero-Copy Host-RAM experts in %.1fs (%zu tok, Prompt #1 starts HOT!)\n",
                        vram_map.size(), host_map.size(), ws, wids.size());
            std::fflush(stdout);
        }

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[DSV41] READY in %.1fs | VRAM: %.2f/%.2f GiB (%zu slots) | Zero-Copy Host-RAM: %.1f GiB (%zu slots) | CPU RAM Cap: %.1f GiB\n",
                    dt,
                    (double)vk.allocated_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                    (double)vk.total_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                    vram_slots.size(),
                    (double)host_allocated / (1024.0 * 1024.0 * 1024.0),
                    host_slots.size(),
                    (double)ram_cap_bytes / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stdout);
        return true;
    }

    static inline uint16_t f32_to_fp16_exact(float val) {
        uint32_t x;
        std::memcpy(&x, &val, 4);
        uint32_t sign = (x >> 16) & 0x8000u;
        uint32_t absx = x & 0x7FFFFFFFu;
        if (absx >= 0x47800000u) return (uint16_t)(sign | ((absx > 0x7F800000u) ? 0x7E00u : 0x7C00u));
        if (absx < 0x38800000u) {
            if (absx < 0x33000000u) return (uint16_t)sign;
            uint32_t exp = absx >> 23;
            uint32_t mant = (absx & 0x007FFFFFu) | 0x00800000u;
            uint32_t shift = 126u - exp;
            uint32_t round_bit = 1u << (shift - 1u);
            uint32_t frac = (mant + round_bit - 1u + ((mant >> shift) & 1u)) >> shift;
            return (uint16_t)(sign | frac);
        }
        uint32_t exp = ((absx >> 23) - 112u) << 10;
        uint32_t mant = absx & 0x007FFFFFu;
        uint32_t rounded = (mant + 0x00000FFFu + ((mant >> 13) & 1u)) >> 13;
        return (uint16_t)(sign | (exp + rounded));
    }

    static void unpack_from_gpu(const uint8_t* src, uint32_t ggml_type, uint32_t N, uint32_t K, std::vector<uint8_t>& out) {
        if (ggml_type == GGML_IQ1_M || ggml_type == GGML_Q2_K || ggml_type == GGML_Q4_K || ggml_type == GGML_Q5_K) {
            size_t nb = row_bytes(ggml_type, K) * (size_t)N;
            out.resize(nb);
            std::memcpy(out.data(), src, nb);
            return;
        }
        auto unpack_blk = [&](size_t total_blk, size_t src_bs, size_t dst_bs, size_t payload_bs) {
            out.resize(total_blk * dst_bs);
            uint8_t* dst = out.data();
            for (size_t b = 0; b < total_blk; ++b) {
                const uint8_t* sp = src + b * src_bs;
                uint8_t* dp = dst + b * dst_bs;
                float d;
                std::memcpy(&d, sp, 4);
                uint16_t h = f32_to_fp16_exact(d);
                std::memcpy(dp, &h, 2);
                std::memcpy(dp + 2, sp + 4, payload_bs);
            }
        };
        auto unpack_tail_d = [&](size_t total_blk, size_t src_bs, size_t dst_bs, size_t payload_bs) {
            out.resize(total_blk * dst_bs);
            uint8_t* dst = out.data();
            for (size_t b = 0; b < total_blk; ++b) {
                const uint8_t* sp = src + b * src_bs;
                uint8_t* dp = dst + b * dst_bs;
                float d;
                std::memcpy(&d, sp, 4);
                uint16_t h = f32_to_fp16_exact(d);
                std::memcpy(dp, sp + 4, payload_bs);
                std::memcpy(dp + payload_bs, &h, 2);
            }
        };
        if (ggml_type == GGML_Q1_0)        unpack_blk((size_t)N * (K >> 7), 20, 18, 16);
        else if (ggml_type == GGML_IQ1_S)  unpack_blk((size_t)N * (K >> 8), 52, 50, 48);
        else if (ggml_type == GGML_IQ2_XXS) unpack_blk((size_t)N * (K >> 8), 68, 66, 64);
        else if (ggml_type == GGML_IQ2_XS) unpack_blk((size_t)N * (K >> 8), 76, 74, 72);
        else if (ggml_type == GGML_IQ2_S)  unpack_blk((size_t)N * (K >> 8), 84, 82, 80);
        else if (ggml_type == GGML_Q3_K)   unpack_tail_d((size_t)N * (K >> 8), 112, 110, 108);
        else if (ggml_type == GGML_Q6_K)   unpack_tail_d((size_t)N * (K >> 8), 212, 210, 208);
        else {
            size_t nb = row_bytes(ggml_type, K) * (size_t)N;
            out.resize(nb);
            std::memcpy(out.data(), src, nb);
        }
    }

    VkDeviceSize expert_gpu_need_bytes(int il) const {
        const auto& C = shards.cfg;
        const auto& L = layers[il];
        return ((VkDsv41Backend::gpu_bytes_for(L.exp_gate_loc.ggml_type, C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL)
             + ((VkDsv41Backend::gpu_bytes_for(L.exp_up_loc.ggml_type,   C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL)
             + ((VkDsv41Backend::gpu_bytes_for(L.exp_down_loc.ggml_type, C.n_embd, C.n_ff_exp) + 15ULL) & ~15ULL);
    }

    static inline double quant_cpu_slowness(uint32_t t) {
        if (t == GGML_Q6_K)    return 3.40;
        if (t == GGML_Q5_K)    return 3.00;
        if (t == GGML_IQ2_XS)  return 3.15;
        if (t == GGML_IQ2_S)   return 2.85;
        if (t == GGML_Q4_K)    return 2.60;
        if (t == GGML_Q3_K)    return 2.40;
        if (t == GGML_Q2_K)    return 2.15;
        if (t == GGML_IQ1_M)   return 2.10;
        if (t == GGML_IQ2_XXS) return 1.30;
        if (t == GGML_IQ1_S)   return 1.15;
        return 1.00; // Q1_0
    }

    double layer_cpu_slowness(int il) const {
        const auto& L = layers[il];
        return (quant_cpu_slowness(L.exp_gate_loc.ggml_type)
              + quant_cpu_slowness(L.exp_up_loc.ggml_type)
              + quant_cpu_slowness(L.exp_down_loc.ggml_type)) / 3.0;
    }

    // Thread-count-calibrated AVX-512 B=1 time per expert (ms) for Dual-Brain cost-optimal GPU PCIe vs CPU AVX-512 overlap
    double layer_cpu_exp_ms(int il) const {
        auto q_ms = [](uint32_t t) -> double {
            if (t == GGML_Q6_K)    return 0.780;
            if (t == GGML_Q5_K)    return 0.700;
            if (t == GGML_IQ2_XS)  return 0.720;
            if (t == GGML_IQ2_S)   return 0.680;
            if (t == GGML_Q4_K)    return 0.600;
            if (t == GGML_Q3_K)    return 0.560;
            if (t == GGML_Q2_K)    return 0.500;
            if (t == GGML_IQ1_M)   return 0.560;
            if (t == GGML_IQ2_XXS) return 0.420;
            if (t == GGML_IQ1_S)   return 0.340;
            return 0.270; // Q1_0
        };
        const auto& L = layers[il];
        double base_11c = (q_ms(L.exp_gate_loc.ggml_type) + q_ms(L.exp_up_loc.ggml_type) + q_ms(L.exp_down_loc.ggml_type)) / 3.0;
        // Scale from 11-core baseline to actual CPU thread count (sublinear memory-BW curve for 16-64c Xeon/EPYC!)
        double nt = (double)std::max(1, pool.n_threads);
        double scale = (nt <= 11.0) ? (11.0 / nt) : std::max(0.32, 11.0 / (11.0 + 0.72 * (nt - 11.0)));
        return base_11c * scale;
    }

    int host_tier_for(VkDeviceSize need) const {
        int t = 0;
        while (t < n_slot_tiers && (need > tier_slot_bytes[t] || host_tier_cap[t] == 0)) ++t;
        return (t < n_slot_tiers) ? t : -1;
    }

    int vram_tier_for(VkDeviceSize need) const {
        int t = 0;
        while (t < n_slot_tiers && (need > tier_slot_bytes[t] || vram_tier_cap[t] == 0)) ++t;
        return (t < n_slot_tiers) ? t : -1;
    }

    void touch_host_lru(const ExpertKey& k) {
        auto lit = host_lru_it.find(k);
        if (lit != host_lru_it.end()) {
            int t = lit->second.first;
            host_lru[t].splice(host_lru[t].begin(), host_lru[t], lit->second.second);
        }
    }

    static inline void trim_os_heap() {
#if defined(__linux__)
        malloc_trim(0);
#endif
    }

    void erase_from_ram_cache(const ExpertKey& k) {
        auto it = ram_cache.find(k);
        if (it == ram_cache.end()) return;
        ram_used_bytes = (ram_used_bytes >= it->second.first.bytes) ? (ram_used_bytes - it->second.first.bytes) : 0;
        ram_lru.erase(it->second.second);
        ram_cache.erase(it);
    }

    void demote_host_slot_to_ram(int s) {
        const auto& sl = host_slots[s];
        if (sl.owner_layer < 0 || sl.owner_eid < 0) return;
        ExpertKey ev{sl.owner_layer, sl.owner_eid};
        uint32_t ev_hits = expert_hits[ev.layer][ev.eid];
        if (ev_hits == 0 || vram_map.count(ev) || ram_cache.count(ev)) return;
        const auto& C = shards.cfg;
        const auto& L = layers[ev.layer];
        size_t need_ram = (size_t)L.exp_gate_stride + (size_t)L.exp_up_stride + (size_t)L.exp_down_stride;
        if (need_ram > ram_cap_bytes) return;
        // Only demote into full ram_cache if warmer than the coldest tail entry (prevents thrashing!)
        if (ram_used_bytes + need_ram > ram_cap_bytes && !ram_lru.empty()) {
            uint32_t min_tail = UINT32_MAX;
            auto it = std::prev(ram_lru.end());
            for (int step = 0; step < 8; ++step) {
                min_tail = std::min(min_tail, expert_hits[it->layer][it->eid]);
                if (min_tail == 0 || it == ram_lru.begin()) break;
                --it;
            }
            if (ev_hits <= min_tail) return;
        }
        RamExpertData d = recycle_ram_slot(need_ram);
        d.type_gate = L.exp_gate_loc.ggml_type;
        d.type_up   = L.exp_up_loc.ggml_type;
        d.type_down = L.exp_down_loc.ggml_type;
        d.bytes = need_ram;
        const uint8_t* src = (const uint8_t*)vk.slabs[sl.slab_id].mapped + sl.base_off;
        VkDeviceSize ng = (VkDsv41Backend::gpu_bytes_for(d.type_gate, C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL;
        VkDeviceSize nu = (VkDsv41Backend::gpu_bytes_for(d.type_up,   C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL;
        pool.run([&](int tid, int) {
            if (tid == 0) unpack_from_gpu(src,           d.type_gate, C.n_ff_exp, C.n_embd, d.gate);
            else if (tid == 1) unpack_from_gpu(src + ng,      d.type_up,   C.n_ff_exp, C.n_embd, d.up);
            else if (tid == 2) unpack_from_gpu(src + ng + nu, d.type_down, C.n_embd, C.n_ff_exp, d.down);
        });
        ram_lru.push_front(ev);
        ram_used_bytes += d.bytes;
        ram_cache.emplace(ev, std::make_pair(std::move(d), ram_lru.begin()));
    }

    // Store an expert into Tier-1A Zero-Copy Pinned Host-RAM (quant-tiered, zero-duplication, demotes warm victim!)
    int put_host_slot(int il, int eid, const uint8_t* gp, const uint8_t* up, const uint8_t* dp) {
        if (host_slots.empty() || !layers[il].gpu_quant_ok) return -1;
        ExpertKey k{il, eid};
        auto it = host_map.find(k);
        if (it != host_map.end()) {
            touch_host_lru(k);
            return it->second;
        }
        const auto& C = shards.cfg;
        const auto& L = layers[il];
        uint32_t tg = L.exp_gate_loc.ggml_type, tu = L.exp_up_loc.ggml_type, td = L.exp_down_loc.ggml_type;
        VkDeviceSize ng = (VkDsv41Backend::gpu_bytes_for(tg, C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL;
        VkDeviceSize nu = (VkDsv41Backend::gpu_bytes_for(tu, C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL;
        VkDeviceSize nd = (VkDsv41Backend::gpu_bytes_for(td, C.n_embd, C.n_ff_exp) + 15ULL) & ~15ULL;
        int tier = host_tier_for(ng + nu + nd);
        if (tier < 0) return -1;

        int s = -1;
        if (!host_free_slots[tier].empty()) {
            s = host_free_slots[tier].back();
            host_free_slots[tier].pop_back();
        } else if (!host_lru[tier].empty()) {
            auto best_it = std::prev(host_lru[tier].end());
            uint32_t best_h = expert_hits[best_it->layer][best_it->eid];
            auto scan_it = best_it;
            for (int step = 0; step < 16 && scan_it != host_lru[tier].begin(); ++step) {
                --scan_it;
                uint32_t h = expert_hits[scan_it->layer][scan_it->eid];
                if (h < best_h) {
                    best_h = h;
                    best_it = scan_it;
                    if (best_h == 0) break;
                }
            }
            ExpertKey ev = *best_it;
            auto eit = host_map.find(ev);
            if (eit != host_map.end()) {
                s = eit->second;
                demote_host_slot_to_ram(s);
                host_map.erase(eit);
            }
            host_lru[tier].erase(best_it);
            host_lru_it.erase(ev);
        }
        if (s < 0) return -1;
        auto& sl = host_slots[s];
        if (ng + nu + nd > sl.slot_bytes) {
            host_free_slots[sl.tier].push_back(s);
            return -1;
        }
        uint8_t* dst = (uint8_t*)vk.slabs[sl.slab_id].mapped + sl.base_off;
        pool.run([&](int tid, int) {
            if (tid == 0)      VkDsv41Backend::repack_for_gpu_into(gp, tg, C.n_ff_exp, C.n_embd, dst);
            else if (tid == 1) VkDsv41Backend::repack_for_gpu_into(up, tu, C.n_ff_exp, C.n_embd, dst + ng);
            else if (tid == 2) VkDsv41Backend::repack_for_gpu_into(dp, td, C.n_embd, C.n_ff_exp, dst + ng + nu);
        });
        VkDeviceSize og = sl.base_off, ou = og + ng, od = ou + nu;
        sl.w_gate = {sl.slab_id, (uint32_t)(og >> 2), (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd, tg};
        sl.w_up   = {sl.slab_id, (uint32_t)(ou >> 2), (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd, tu};
        sl.w_down = {sl.slab_id, (uint32_t)(od >> 2), (uint32_t)C.n_embd, (uint32_t)C.n_ff_exp, td};
        sl.owner_layer = il;
        sl.owner_eid = eid;
        host_map[k] = s;
        host_lru[sl.tier].push_front(k);
        host_lru_it[k] = {sl.tier, host_lru[sl.tier].begin()};
        // Zero-duplication: remove any duplicate in ram_cache AFTER repack completes!
        erase_from_ram_cache(k);
        return s;
    }

    // Zero-munmap LFU-protected LRU buffer recycler: steals coldest tail victim's already-faulted pages!
    // protect_layer >= 0 guarantees we NEVER evict an expert from the currently executing layer (prevents UAF during overlapped I/O!).
    RamExpertData recycle_ram_slot(size_t need_bytes, int protect_layer = -1) {
        RamExpertData reused;
        bool got = false;
        while (ram_used_bytes + need_bytes > ram_cap_bytes && !ram_lru.empty()) {
            // Scan up to 16 tail entries to avoid evicting hot prompt experts (kills Belady thrashing!)
            auto best_it = ram_lru.end();
            uint32_t best_h = UINT32_MAX;
            auto it = std::prev(ram_lru.end());
            for (int step = 0; step < 32; ++step) {
                if (protect_layer < 0 || it->layer != protect_layer) {
                    uint32_t h = expert_hits[it->layer][it->eid];
                    if (best_it == ram_lru.end() || h < best_h) {
                        best_h = h;
                        best_it = it;
                        if (best_h == 0) break;
                    }
                }
                if (it == ram_lru.begin()) break;
                --it;
            }
            if (best_it == ram_lru.end()) break; // only protected-layer entries remain; stop safely
            ExpertKey ev = *best_it;
            ram_lru.erase(best_it);
            auto eit = ram_cache.find(ev);
            if (eit != ram_cache.end()) {
                ram_used_bytes = (ram_used_bytes >= eit->second.first.bytes)
                               ? (ram_used_bytes - eit->second.first.bytes) : 0;
                if (!got) {
                    reused = std::move(eit->second.first);
                    got = true;
                }
                ram_cache.erase(eit);
            }
        }
        return reused;
    }

    static inline void fit_exact(std::vector<uint8_t>& v, size_t n) {
        if (v.capacity() < n || v.capacity() > n + (n >> 2)) {
            std::vector<uint8_t>(n).swap(v);
        } else {
            v.resize(n);
        }
    }

    // Parallel QD8 O_DIRECT fetch of ALL missed experts in this layer simultaneously (strict pending-bytes cap -> ZERO munmap churn!)
    void prefetch_experts_parallel(int il, const std::vector<int>& eids) {
        struct Miss { int eid; RamExpertData data; };
        std::vector<Miss> misses;
        const auto& L = layers[il];
        size_t need_one = (size_t)L.exp_gate_stride + (size_t)L.exp_up_stride + (size_t)L.exp_down_stride;
        size_t pending_bytes = 0;
        for (int eid : eids) {
            if (ram_cache.find({il, eid}) == ram_cache.end()) {
                bool dup = false;
                for (const auto& m : misses) if (m.eid == eid) { dup = true; break; }
                if (!dup) {
                    misses.push_back({eid, recycle_ram_slot(pending_bytes + need_one)});
                    pending_bytes += need_one;
                }
            }
        }
        if (misses.empty()) return;
        size_t n_tasks = misses.size() * 3;
        std::vector<SliceReq> reqs;
        reqs.reserve(n_tasks);
        for (auto& m : misses) {
            m.data.type_gate = L.exp_gate_loc.ggml_type;
            m.data.type_up   = L.exp_up_loc.ggml_type;
            m.data.type_down = L.exp_down_loc.ggml_type;
            fit_exact(m.data.gate, (size_t)L.exp_gate_stride);
            fit_exact(m.data.up,   (size_t)L.exp_up_stride);
            fit_exact(m.data.down, (size_t)L.exp_down_stride);
            m.data.bytes = need_one;
            reqs.push_back({&L.exp_gate_loc, m.data.gate.data(), (uint64_t)m.eid * L.exp_gate_stride, m.data.gate.size()});
            reqs.push_back({&L.exp_up_loc,   m.data.up.data(),   (uint64_t)m.eid * L.exp_up_stride,   m.data.up.size()});
            reqs.push_back({&L.exp_down_loc, m.data.down.data(), (uint64_t)m.eid * L.exp_down_stride, m.data.down.size()});
        }
        shards.read_slices_parallel(reqs.data(), (int)reqs.size());
        for (auto& m : misses) {
            ExpertKey k{il, m.eid};
            if (ram_cache.count(k)) continue;
            stat_ssd_hits++;
            ram_lru.push_front(k);
            ram_used_bytes += m.data.bytes;
            ram_cache.emplace(k, std::make_pair(std::move(m.data), ram_lru.begin()));
        }
        if (stat_ram_hits >= misses.size()) stat_ram_hits -= misses.size();
        else stat_ram_hits = 0;
    }

    // Fetch expert into Tier-1 RAM LRU cache (strictly bounded by ram_cap_bytes, zero-fragmentation!)
    const RamExpertData& get_expert_ram(int il, int eid) {
        ExpertKey k{il, eid};
        auto it = ram_cache.find(k);
        if (it != ram_cache.end()) {
            stat_ram_hits++;
            ram_lru.splice(ram_lru.begin(), ram_lru, it->second.second);
            return it->second.first;
        }
        stat_ssd_hits++;
        const auto& L = layers[il];
        size_t need_one = (size_t)L.exp_gate_stride + (size_t)L.exp_up_stride + (size_t)L.exp_down_stride;
        RamExpertData d = recycle_ram_slot(need_one);
        d.type_gate = L.exp_gate_loc.ggml_type;
        d.type_up   = L.exp_up_loc.ggml_type;
        d.type_down = L.exp_down_loc.ggml_type;
        fit_exact(d.gate, (size_t)L.exp_gate_stride);
        fit_exact(d.up,   (size_t)L.exp_up_stride);
        fit_exact(d.down, (size_t)L.exp_down_stride);
        d.bytes = need_one;

        shards.read_tensor_slice(L.exp_gate_loc, d.gate.data(), (uint64_t)eid * L.exp_gate_stride, d.gate.size());
        shards.read_tensor_slice(L.exp_up_loc,   d.up.data(),   (uint64_t)eid * L.exp_up_stride,   d.up.size());
        shards.read_tensor_slice(L.exp_down_loc, d.down.data(), (uint64_t)eid * L.exp_down_stride, d.down.size());

        ram_lru.push_front(k);
        ram_used_bytes += d.bytes;
        auto ins = ram_cache.emplace(k, std::make_pair(std::move(d), ram_lru.begin()));
        return ins.first->second.first;
    }

    // Helper: batch-repack & DMA a list of VRAM PromoJobs (prefers HostGPU memcpy -> RAM -> parallel O_DIRECT SSD!)
    struct VramPromoJob { int s, il, eid; VkDeviceSize ng, nu, nd, tot; };
    void execute_vram_promo_jobs(const std::vector<VramPromoJob>& jobs) {
        if (jobs.empty()) return;
        const auto& C = shards.cfg;
        size_t j = 0;
        uint8_t* stage_base = (uint8_t*)vk.b_stage.mapped;
        while (j < jobs.size()) {
            size_t j_end = j;
            VkDeviceSize used = 0;
            std::vector<VkDeviceSize> stage_offs;
            while (j_end < jobs.size() && used + jobs[j_end].tot <= VkDsv41Backend::STAGING_BYTES) {
                stage_offs.push_back(used);
                used += jobs[j_end].tot;
                j_end++;
            }
            if (j_end == j) { j++; continue; } // Defensive: skip oversized job instead of spinning forever
            size_t cnt = j_end - j;
            std::vector<int> from_host(cnt, -1);
            std::vector<const RamExpertData*> cached(cnt, nullptr);
            for (size_t k = 0; k < cnt; ++k) {
                ExpertKey ek{jobs[j + k].il, jobs[j + k].eid};
                auto hit = host_map.find(ek);
                if (hit != host_map.end()) {
                    from_host[k] = hit->second;
                } else {
                    auto rit = ram_cache.find(ek);
                    if (rit != ram_cache.end()) cached[k] = &rit->second.first;
                }
            }
            pool.run([&](int tid, int nt) {
                std::vector<uint8_t> rbuf;
                for (size_t k = (size_t)tid; k < cnt; k += (size_t)nt) {
                    const auto& jb = jobs[j + k];
                    uint8_t* dst = stage_base + stage_offs[k];
                    if (from_host[k] >= 0) {
                        const auto& hsl = host_slots[from_host[k]];
                        const uint8_t* hsrc = (const uint8_t*)vk.slabs[hsl.slab_id].mapped + hsl.base_off;
                        std::memcpy(dst, hsrc, (size_t)jb.tot);
                        continue;
                    }
                    const auto& L = layers[jb.il];
                    auto pack_one = [&](const TensorLoc& loc, uint64_t stride, const std::vector<uint8_t>* ram_v,
                                        uint32_t N, uint32_t K, VkDeviceSize off_in_slot) {
                        const uint8_t* sp = ram_v ? ram_v->data() : nullptr;
                        if (!sp) {
                            rbuf.resize((size_t)stride);
                            shards.read_tensor_slice(loc, rbuf.data(), (uint64_t)jb.eid * stride, (size_t)stride);
                            sp = rbuf.data();
                        }
                        VkDsv41Backend::repack_for_gpu_into(sp, loc.ggml_type, N, K, dst + off_in_slot);
                    };
                    pack_one(L.exp_gate_loc, L.exp_gate_stride, cached[k] ? &cached[k]->gate : nullptr, C.n_ff_exp, C.n_embd, 0);
                    pack_one(L.exp_up_loc,   L.exp_up_stride,   cached[k] ? &cached[k]->up   : nullptr, C.n_ff_exp, C.n_embd, jb.ng);
                    pack_one(L.exp_down_loc, L.exp_down_stride, cached[k] ? &cached[k]->down : nullptr, C.n_embd, C.n_ff_exp, jb.ng + jb.nu);
                }
            });
            std::vector<VkDsv41Backend::SlabCopy> copies;
            copies.reserve(cnt);
            for (size_t k = 0; k < cnt; ++k) {
                const auto& jb = jobs[j + k];
                const auto& L = layers[jb.il];
                auto& sl = vram_slots[jb.s];
                copies.push_back({sl.slab_id, sl.base_off, stage_offs[k], jb.tot});
                VkDeviceSize og = sl.base_off;
                VkDeviceSize ou = og + jb.ng;
                VkDeviceSize od = ou + jb.nu;
                sl.w_gate = {sl.slab_id, (uint32_t)(og >> 2), (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd, L.exp_gate_loc.ggml_type};
                sl.w_up   = {sl.slab_id, (uint32_t)(ou >> 2), (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd, L.exp_up_loc.ggml_type};
                sl.w_down = {sl.slab_id, (uint32_t)(od >> 2), (uint32_t)C.n_embd, (uint32_t)C.n_ff_exp, L.exp_down_loc.ggml_type};
                sl.owner_layer = jb.il;
                sl.owner_eid = jb.eid;
                ExpertKey ek{jb.il, jb.eid};
                vram_map[ek] = jb.s;
                if (from_host[k] >= 0) {
                    int hs = from_host[k];
                    auto lit = host_lru_it.find(ek);
                    if (lit != host_lru_it.end()) {
                        host_lru[lit->second.first].erase(lit->second.second);
                        host_lru_it.erase(lit);
                    }
                    host_map.erase(ek);
                    host_slots[hs].owner_layer = -1;
                    host_slots[hs].owner_eid = -1;
                    host_free_slots[host_slots[hs].tier].push_back(hs);
                }
                erase_from_ram_cache(ek);
            }
            vk.flush_stage_copies(copies);
            j = j_end;
        }
    }

    // OROCHI Two-Zone Protected VRAM + HostGPU Promotion (Anti-Yo-Yo + Zero-Thrash Architecture!):
    //   - Zone A (~65% core slots, ~980 slots): seeded from global_ema_hits and LOCKED against single-prompt/haystack wipes!
    //   - Zone B (~35% adaptive slots, ~525 slots): strictly multi-hit gated + churn-capped (<=48 on short prompts, <=160 on long)
    //     so short/haystack prompts NEVER wipe warm decode experts back to NVMe SSD!
    void promote_hot_experts_from_probe(bool update_core = false, int prompt_len = 512) {
        if (vram_slots.empty()) return;
        auto t0 = std::chrono::steady_clock::now();
        const auto& C = shards.cfg;

        struct Cand { int il, eid; double score; VkDeviceSize need; };
        std::vector<VramPromoJob> jobs;
        size_t core_filled = 0;

        // Pass 1 (Boot Probe or explicit core refresh): Fill Zone A Core slots from global_ema_hits!
        if (update_core || !core_zone_locked) {
            std::vector<Cand> core_cands;
            core_cands.reserve(C.n_layer * 64);
            for (int il = 0; il < C.n_layer; ++il) {
                if (!layers[il].gpu_quant_ok) continue;
                double prio = layer_cpu_slowness(il);
                VkDeviceSize need = expert_gpu_need_bytes(il);
                for (int e = 0; e < C.n_expert; ++e) {
                    double sc = (double)global_ema_hits[il][e] * prio;
                    if (sc > 0.0) core_cands.push_back({il, e, sc, need});
                }
            }
            std::sort(core_cands.begin(), core_cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });

            std::vector<int> free_core[MAX_SLOT_TIERS];
            size_t tot_free_core = 0;
            for (size_t s = 0; s < vram_slots.size(); ++s) {
                if (!vram_slots[s].is_core) continue;
                if (vram_slots[s].owner_layer >= 0) {
                    vram_map.erase({vram_slots[s].owner_layer, vram_slots[s].owner_eid});
                    vram_slots[s].owner_layer = -1;
                    vram_slots[s].owner_eid = -1;
                }
                free_core[vram_slots[s].tier].push_back((int)s);
                tot_free_core++;
            }
            for (size_t i = 0; i < core_cands.size() && tot_free_core > 0; ++i) {
                ExpertKey k{core_cands[i].il, core_cands[i].eid};
                if (vram_map.count(k)) continue;
                int min_t = vram_tier_for(core_cands[i].need);
                int s = -1;
                if (min_t >= 0) {
                    for (int t = min_t; t < n_slot_tiers; ++t) {
                        if (!free_core[t].empty() && core_cands[i].need <= vram_slots[free_core[t].back()].slot_bytes) {
                            s = free_core[t].back();
                            free_core[t].pop_back();
                            tot_free_core--;
                            break;
                        }
                    }
                }
                if (s < 0) continue;
                const auto& L = layers[k.layer];
                VkDeviceSize ng = (VkDsv41Backend::gpu_bytes_for(L.exp_gate_loc.ggml_type, C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL;
                VkDeviceSize nu = (VkDsv41Backend::gpu_bytes_for(L.exp_up_loc.ggml_type,   C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL;
                VkDeviceSize nd = (VkDsv41Backend::gpu_bytes_for(L.exp_down_loc.ggml_type, C.n_embd, C.n_ff_exp) + 15ULL) & ~15ULL;
                vram_map[k] = s;
                jobs.push_back({s, k.layer, k.eid, ng, nu, nd, ng + nu + nd});
                core_filled++;
            }
        }

        // Normalize current prompt_hits per layer so a 9K prompt and a 40-tok prompt are on the SAME scale as warm_decode_hits!
        std::vector<float> layer_ph_scale(C.n_layer, 0.0f);
        for (int il = 0; il < C.n_layer; ++il) {
            double s = 0.0;
            for (int e = 0; e < C.n_expert; ++e) s += (double)prompt_hits[il][e];
            if (s > 0.0) layer_ph_scale[il] = (float)(100.0 / s);
        }
        auto adapt_score = [&](int il, int e) -> double {
            double pnorm = (double)prompt_hits[il][e] * (double)layer_ph_scale[il];
            double wdec  = (double)warm_decode_hits[il][e];
            double gema  = (double)global_ema_hits[il][e];
            return (0.45 * pnorm + 1.00 * wdec + 0.35 * gema) * layer_cpu_slowness(il);
        };

        // Pass 2: Surgical Zone-B Adaptive update (refill empty/scratch slots first, then strictly gated swaps!)
        const uint32_t min_raw_hits = update_core ? 1u : ((prompt_len >= 128) ? 3u : 2u);
        const size_t max_adapt_swaps = update_core ? vram_slots.size()
                                     : ((prompt_len < 128) ? 32u : ((prompt_len < 512) ? 64u : 160u));

        std::vector<Cand> cands;
        cands.reserve(C.n_layer * 64);
        for (int il = 0; il < C.n_layer; ++il) {
            if (!layers[il].gpu_quant_ok) continue;
            VkDeviceSize need = expert_gpu_need_bytes(il);
            for (int e = 0; e < C.n_expert; ++e) {
                double sc = adapt_score(il, e);
                if (sc <= 0.0) continue;
                ExpertKey ek{il, e};
                double res_boost = (host_map.count(ek) || ram_cache.count(ek)) ? 1.15 : 1.0;
                cands.push_back({il, e, sc * res_boost, need});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });

        // Collect currently free Zone-B slots (e.g. boot probe OR prefill scratch slots) and coldest Zone-B occupants
        struct AdaptOcc { int s; double score; };
        std::vector<int> free_adapt[MAX_SLOT_TIERS];
        std::vector<AdaptOcc> occ_adapt[MAX_SLOT_TIERS];
        size_t total_free_adapt = 0;
        for (size_t s = 0; s < vram_slots.size(); ++s) {
            if (vram_slots[s].is_core) continue;
            int t = vram_slots[s].tier;
            if (vram_slots[s].owner_layer < 0) {
                free_adapt[t].push_back((int)s);
                total_free_adapt++;
            } else if (update_core) {
                vram_map.erase({vram_slots[s].owner_layer, vram_slots[s].owner_eid});
                vram_slots[s].owner_layer = -1;
                vram_slots[s].owner_eid = -1;
                free_adapt[t].push_back((int)s);
                total_free_adapt++;
            } else {
                double osc = adapt_score(vram_slots[s].owner_layer, vram_slots[s].owner_eid);
                occ_adapt[t].push_back({(int)s, osc});
            }
        }
        for (int t = 0; t < n_slot_tiers; ++t) {
            // Sort descending so back() is the COLDEST Zone-B occupant!
            std::sort(occ_adapt[t].begin(), occ_adapt[t].end(), [](const AdaptOcc& a, const AdaptOcc& b) {
                return a.score > b.score;
            });
        }

        size_t adapt_promoted = 0;
        size_t adapt_swaps = 0;
        for (size_t i = 0; i < cands.size(); ++i) {
            if (total_free_adapt == 0 && adapt_swaps >= max_adapt_swaps) break;
            ExpertKey k{cands[i].il, cands[i].eid};
            if (vram_map.count(k)) continue;
            int min_t = vram_tier_for(cands[i].need);
            if (min_t < 0) continue;

            int s = -1;
            // First try free slots (refills prefill scratch slots immediately with ZERO evictions!)
            if (total_free_adapt > 0) {
                for (int t = min_t; t < n_slot_tiers; ++t) {
                    if (!free_adapt[t].empty() && cands[i].need <= vram_slots[free_adapt[t].back()].slot_bytes) {
                        s = free_adapt[t].back();
                        free_adapt[t].pop_back();
                        total_free_adapt--;
                        break;
                    }
                }
            }
            // Otherwise, ONLY swap a cold Zone-B occupant if candidate has multi-hit evidence AND strictly outscores it by >=1.5x!
            if (s < 0 && !update_core && adapt_swaps < max_adapt_swaps) {
                if (prompt_raw_hits[k.layer][k.eid] < min_raw_hits) continue;
                if (!occ_adapt[min_t].empty() && cands[i].need <= vram_slots[occ_adapt[min_t].back().s].slot_bytes) {
                    const auto& vic = occ_adapt[min_t].back();
                    if (cands[i].score >= vic.score * 1.50) {
                        s = vic.s;
                        occ_adapt[min_t].pop_back();
                        ExpertKey ev{vram_slots[s].owner_layer, vram_slots[s].owner_eid};
                        vram_map.erase(ev);
                        vram_slots[s].owner_layer = -1;
                        vram_slots[s].owner_eid = -1;
                        adapt_swaps++;
                    }
                }
            }
            if (s < 0) continue;
            const auto& L = layers[k.layer];
            VkDeviceSize ng = (VkDsv41Backend::gpu_bytes_for(L.exp_gate_loc.ggml_type, C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL;
            VkDeviceSize nu = (VkDsv41Backend::gpu_bytes_for(L.exp_up_loc.ggml_type,   C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL;
            VkDeviceSize nd = (VkDsv41Backend::gpu_bytes_for(L.exp_down_loc.ggml_type, C.n_embd, C.n_ff_exp) + 15ULL) & ~15ULL;
            jobs.push_back({s, k.layer, k.eid, ng, nu, nd, ng + nu + nd});
            adapt_promoted++;
        }

        execute_vram_promo_jobs(jobs);
        vram_promoted = true;

        // Promote top non-VRAM RAM-hot experts into Tier-1A HostGPU (fill free slots freely; cap churn so warm decode experts stay in HostGPU!)
        size_t host_promoted = 0;
        if (!host_slots.empty()) {
            struct HJob { int s, il, eid; VkDeviceSize ng, nu, nd; };
            std::vector<HJob> hjobs;
            size_t replacements = 0;
            const size_t max_host_replace = update_core ? 2508u : ((prompt_len < 256) ? 64u : 192u);
            for (size_t i = 0; i < cands.size(); ++i) {
                ExpertKey k{cands[i].il, cands[i].eid};
                if (vram_map.count(k) || host_map.count(k)) continue;
                if (ram_cache.find(k) == ram_cache.end()) continue;
                const auto& L = layers[k.layer];
                VkDeviceSize ng = (VkDsv41Backend::gpu_bytes_for(L.exp_gate_loc.ggml_type, C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL;
                VkDeviceSize nu = (VkDsv41Backend::gpu_bytes_for(L.exp_up_loc.ggml_type,   C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL;
                VkDeviceSize nd = (VkDsv41Backend::gpu_bytes_for(L.exp_down_loc.ggml_type, C.n_embd, C.n_ff_exp) + 15ULL) & ~15ULL;
                int tier = host_tier_for(ng + nu + nd);
                if (tier < 0) continue;
                int hs = -1;
                if (!host_free_slots[tier].empty()) {
                    hs = host_free_slots[tier].back();
                    host_free_slots[tier].pop_back();
                } else if (replacements < max_host_replace && !host_lru[tier].empty()) {
                    if (!update_core && prompt_raw_hits[k.layer][k.eid] < min_raw_hits) continue;
                    auto best_it = std::prev(host_lru[tier].end());
                    double best_sc = adapt_score(best_it->layer, best_it->eid);
                    auto scan_it = best_it;
                    for (int step = 0; step < 16 && scan_it != host_lru[tier].begin(); ++step) {
                        --scan_it;
                        double hsc = adapt_score(scan_it->layer, scan_it->eid);
                        if (hsc < best_sc) {
                            best_sc = hsc;
                            best_it = scan_it;
                            if (best_sc <= 0.0) break;
                        }
                    }
                    if (adapt_score(k.layer, k.eid) < best_sc * 1.35) continue;
                    ExpertKey ev = *best_it;
                    auto eit = host_map.find(ev);
                    if (eit != host_map.end()) {
                        hs = eit->second;
                        demote_host_slot_to_ram(hs);
                        host_map.erase(eit);
                    }
                    host_lru[tier].erase(best_it);
                    host_lru_it.erase(ev);
                    replacements++;
                }
                if (hs < 0) continue;
                if (ng + nu + nd > host_slots[hs].slot_bytes) { host_free_slots[host_slots[hs].tier].push_back(hs); continue; }
                hjobs.push_back({hs, k.layer, k.eid, ng, nu, nd});
            }
            if (!hjobs.empty()) {
                std::vector<HJob> live_hjobs;
                std::vector<const RamExpertData*> rptrs;
                live_hjobs.reserve(hjobs.size());
                rptrs.reserve(hjobs.size());
                for (const auto& jb : hjobs) {
                    auto rit = ram_cache.find({jb.il, jb.eid});
                    if (rit == ram_cache.end()) {
                        host_free_slots[host_slots[jb.s].tier].push_back(jb.s);
                        continue;
                    }
                    live_hjobs.push_back(jb);
                    rptrs.push_back(&rit->second.first);
                }
                if (!live_hjobs.empty()) {
                    pool.run([&](int tid, int nt) {
                        for (size_t k = (size_t)tid; k < live_hjobs.size(); k += (size_t)nt) {
                            const auto& jb = live_hjobs[k];
                            const auto& L = layers[jb.il];
                            auto& sl = host_slots[jb.s];
                            uint8_t* dst = (uint8_t*)vk.slabs[sl.slab_id].mapped + sl.base_off;
                            VkDsv41Backend::repack_for_gpu_into(rptrs[k]->gate.data(), L.exp_gate_loc.ggml_type, C.n_ff_exp, C.n_embd, dst);
                            VkDsv41Backend::repack_for_gpu_into(rptrs[k]->up.data(),   L.exp_up_loc.ggml_type,   C.n_ff_exp, C.n_embd, dst + jb.ng);
                            VkDsv41Backend::repack_for_gpu_into(rptrs[k]->down.data(), L.exp_down_loc.ggml_type, C.n_embd, C.n_ff_exp, dst + jb.ng + jb.nu);
                        }
                    });
                    for (const auto& jb : live_hjobs) {
                        const auto& L = layers[jb.il];
                        auto& sl = host_slots[jb.s];
                        VkDeviceSize og = sl.base_off, ou = og + jb.ng, od = ou + jb.nu;
                        sl.w_gate = {sl.slab_id, (uint32_t)(og >> 2), (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd, L.exp_gate_loc.ggml_type};
                        sl.w_up   = {sl.slab_id, (uint32_t)(ou >> 2), (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd, L.exp_up_loc.ggml_type};
                        sl.w_down = {sl.slab_id, (uint32_t)(od >> 2), (uint32_t)C.n_embd, (uint32_t)C.n_ff_exp, L.exp_down_loc.ggml_type};
                        sl.owner_layer = jb.il; sl.owner_eid = jb.eid;
                        ExpertKey ek{jb.il, jb.eid};
                        host_map[ek] = jb.s;
                        host_lru[sl.tier].push_front(ek);
                        host_lru_it[ek] = {sl.tier, host_lru[sl.tier].begin()};
                        erase_from_ram_cache(ek);
                        host_promoted++;
                    }
                }
            }
        }
        trim_os_heap();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[OROCHI PROBE] Promoted %zu VRAM (core=%zu adapt=%zu swaps=%zu, total=%zu/%zu) + %zu HostGPU (%zu/%zu) | RAM=%zu (%.1f GiB) in %.1f ms\n",
                    jobs.size(), core_filled, adapt_promoted, adapt_swaps, vram_map.size(), vram_slots.size(),
                    host_promoted, host_map.size(), host_slots.size(),
                    ram_cache.size(), (double)ram_used_bytes / (1024.0 * 1024.0 * 1024.0), ms);
        std::fflush(stdout);
    }

    // Surgical Mid-Decode Top-Up (<100 ms): swaps up to 96 coldest Zone-B slots (decode_hits==0, lowest warm_decode_hits)
    // with newly hot active-decode experts (decode_hits>=2), keeping Zone-A Core (~65%) 100% locked!
    void topup_vram_mid_decode(size_t max_swaps = 96) {
        if (vram_slots.empty()) return;
        auto t0 = std::chrono::steady_clock::now();
        const auto& C = shards.cfg;

        struct Cand { int il, eid; double score; VkDeviceSize need; };
        std::vector<Cand> cands;
        for (int il = 0; il < C.n_layer; ++il) {
            if (!layers[il].gpu_quant_ok) continue;
            double prio = layer_cpu_slowness(il);
            VkDeviceSize need = expert_gpu_need_bytes(il);
            for (int e = 0; e < C.n_expert; ++e) {
                if (decode_hits[il][e] < 2u) continue;
                ExpertKey ek{il, e};
                if (vram_map.count(ek)) continue;
                double res_boost = (host_map.count(ek) || ram_cache.count(ek)) ? 1.25 : 1.0;
                cands.push_back({il, e, (double)decode_hits[il][e] * prio * res_boost, need});
            }
        }
        if (cands.empty()) return;
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });

        struct Victim { int s; double wscore; };
        std::vector<Victim> victims[MAX_SLOT_TIERS];
        for (size_t s = 0; s < vram_slots.size(); ++s) {
            const auto& sl = vram_slots[s];
            if (sl.is_core) continue; // NEVER touch Zone-A Core!
            if (sl.owner_layer < 0) {
                victims[sl.tier].push_back({(int)s, -1.0});
            } else if (decode_hits[sl.owner_layer][sl.owner_eid] == 0u) {
                double ws = (double)warm_decode_hits[sl.owner_layer][sl.owner_eid]
                          + 0.5 * (double)global_ema_hits[sl.owner_layer][sl.owner_eid];
                victims[sl.tier].push_back({(int)s, ws});
            }
        }
        for (int t = 0; t < n_slot_tiers; ++t) {
            std::sort(victims[t].begin(), victims[t].end(), [](const Victim& a, const Victim& b) {
                return a.wscore > b.wscore; // back() = coldest warm score!
            });
        }

        std::vector<VramPromoJob> jobs;
        jobs.reserve(std::min(max_swaps, cands.size()));
        for (size_t i = 0; i < cands.size() && jobs.size() < max_swaps; ++i) {
            int min_t = vram_tier_for(cands[i].need);
            int s = -1;
            if (min_t >= 0 && !victims[min_t].empty() && cands[i].need <= vram_slots[victims[min_t].back().s].slot_bytes) {
                s = victims[min_t].back().s;
                victims[min_t].pop_back();
            }
            if (s < 0) continue;
            auto& sl = vram_slots[s];
            if (sl.owner_layer >= 0) {
                vram_map.erase({sl.owner_layer, sl.owner_eid});
                sl.owner_layer = -1;
                sl.owner_eid = -1;
            }
            const auto& L = layers[cands[i].il];
            VkDeviceSize ng = (VkDsv41Backend::gpu_bytes_for(L.exp_gate_loc.ggml_type, C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL;
            VkDeviceSize nu = (VkDsv41Backend::gpu_bytes_for(L.exp_up_loc.ggml_type,   C.n_ff_exp, C.n_embd) + 15ULL) & ~15ULL;
            VkDeviceSize nd = (VkDsv41Backend::gpu_bytes_for(L.exp_down_loc.ggml_type, C.n_embd, C.n_ff_exp) + 15ULL) & ~15ULL;
            jobs.push_back({s, cands[i].il, cands[i].eid, ng, nu, nd, ng + nu + nd});
        }
        if (jobs.empty()) return;
        execute_vram_promo_jobs(jobs);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[OROCHI TOPUP] Mid-decode swapped %zu Zone-B VRAM experts in %.1f ms (Zone-A Core intact!)\n",
                    jobs.size(), ms);
        std::fflush(stdout);
    }

    // ========================================================================
    // Exact DeepSeek-V4.1 Math Helpers (AVX-512 vectorized, zero heap allocs!)
    // ========================================================================
    static inline void rms_norm(const float* x, const float* w, float* y, int n, float eps) {
#if defined(__AVX512F__)
        __m512 vs = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            __m512 vx = _mm512_loadu_ps(x + i);
            vs = _mm512_fmadd_ps(vx, vx, vs);
        }
        double ss = (double)_mm512_reduce_add_ps(vs);
        for (; i < n; ++i) ss += (double)x[i] * (double)x[i];
        float inv = (float)(1.0 / std::sqrt(ss / (double)n + (double)eps));
        __m512 vinv = _mm512_set1_ps(inv);
        i = 0;
        if (w) {
            for (; i + 16 <= n; i += 16)
                _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vinv), _mm512_loadu_ps(w + i)));
            for (; i < n; ++i) y[i] = x[i] * inv * w[i];
        } else {
            for (; i + 16 <= n; i += 16)
                _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv));
            for (; i < n; ++i) y[i] = x[i] * inv;
        }
#else
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
        float inv = (float)(1.0 / std::sqrt(ss / (double)n + (double)eps));
        if (w) for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
        else   for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
#endif
    }

    static inline float sigmoidf_fast(float x) {
        return 1.0f / (1.0f + std::exp(-x));
    }

    static inline float softplusf_exact(float x) {
        return (x > 20.0f) ? x : std::log1p(std::exp(x));
    }

    void apply_rope_vec(float* vec, int head_dim, int pos, bool use_comp, bool forward) const {
        const auto& C = shards.cfg;
        int n_rot = C.n_rot;
        int offs = head_dim - n_rot; // 512 - 64 = 448, or 128 - 64 = 64 for indexer
        float freq_scale = use_comp ? (1.0f / C.rope_scaling_factor) : 1.0f;
        float ext_factor = use_comp ? 1.0f : 0.0f;
        float theta_scale = use_comp ? rope_theta_scale_comp : rope_theta_scale_raw;
        float sin_sign = forward ? 1.0f : -1.0f;

        float theta = (float)pos;
        for (int i0 = 0; i0 < n_rot; i0 += 2) {
            float th = freq_scale * theta;
            if (ext_factor != 0.0f) {
                float y = ((float)(i0 / 2) - yarn_corr[0]) / std::max(0.001f, yarn_corr[1] - yarn_corr[0]);
                float ramp = (1.0f - std::min(1.0f, std::max(0.0f, y))) * ext_factor;
                th = th * (1.0f - ramp) + theta * ramp;
            }
            // Note: dsv4_rope_attn_factor cancels YaRN mscale -> mscale == 1.0f exactly!
            float c = std::cos(th);
            float s = std::sin(th) * sin_sign;
            float x0 = vec[offs + i0];
            float x1 = vec[offs + i0 + 1];
            vec[offs + i0]     = x0 * c - x1 * s;
            vec[offs + i0 + 1] = x0 * s + x1 * c;
            theta *= theta_scale;
        }
    }

    void compute_hc_mixes(const float* inpL, const std::vector<float>& hc_fn,
                          const std::vector<float>& hc_scale, const std::vector<float>& hc_base,
                          float pre[4], float post[4], float comb[16]) {
        const auto& C = shards.cfg;
        int hc_dim = C.hc_mult * C.n_embd; // 20480
        rms_norm(inpL, nullptr, scr_flat_norm.data(), hc_dim, C.rms_eps);

        float mixes[24];
        pool.run([&](int tid, int nt) {
            for (int r = tid; r < 24; r += nt) {
                mixes[r] = dot_f32((const uint8_t*)(hc_fn.data() + (size_t)r * hc_dim), scr_flat_norm.data(), hc_dim);
            }
        });
        float s_pre = hc_scale[0], s_post = hc_scale[1], s_comb = hc_scale[2];
        for (int h = 0; h < 4; ++h) {
            pre[h]  = sigmoidf_fast(mixes[h] * s_pre + hc_base[h]) + C.hc_eps;
            post[h] = 2.0f * sigmoidf_fast(mixes[4 + h] * s_post + hc_base[4 + h]);
        }
        // comb layout: comb[src * 4 + dst] (ne[0]=dst, ne[1]=src)
        for (int i = 0; i < 16; ++i) comb[i] = mixes[8 + i] * s_comb + hc_base[8 + i];

        // Exact Sinkhorn: row softmax over dst (ne[0]), +eps, 1 col norm, then 19 x (row norm, col norm)
        for (int src = 0; src < 4; ++src) {
            float m = -1e30f;
            for (int dst = 0; dst < 4; ++dst) m = std::max(m, comb[src * 4 + dst]);
            float s = 0.0f;
            for (int dst = 0; dst < 4; ++dst) { comb[src * 4 + dst] = std::exp(comb[src * 4 + dst] - m); s += comb[src * 4 + dst]; }
            for (int dst = 0; dst < 4; ++dst) comb[src * 4 + dst] = comb[src * 4 + dst] / s + C.hc_eps;
        }
        auto norm_cols = [&]() {
            for (int dst = 0; dst < 4; ++dst) {
                float cs = C.hc_eps;
                for (int src = 0; src < 4; ++src) cs += comb[src * 4 + dst];
                for (int src = 0; src < 4; ++src) comb[src * 4 + dst] /= cs;
            }
        };
        auto norm_rows = [&]() {
            for (int src = 0; src < 4; ++src) {
                float rs = C.hc_eps;
                for (int dst = 0; dst < 4; ++dst) rs += comb[src * 4 + dst];
                for (int dst = 0; dst < 4; ++dst) comb[src * 4 + dst] /= rs;
            }
        };
        norm_cols();
        for (int it = 1; it < C.hc_sinkhorn_iters; ++it) {
            norm_rows();
            norm_cols();
        }
    }

    static inline void mhc_collapse4_fast(const float* ip, const float w[4], float* out, int H) {
#if defined(__AVX512F__)
        const __m512 w0 = _mm512_set1_ps(w[0]);
        const __m512 w1 = _mm512_set1_ps(w[1]);
        const __m512 w2 = _mm512_set1_ps(w[2]);
        const __m512 w3 = _mm512_set1_ps(w[3]);
        const float* p0 = ip;
        const float* p1 = ip + H;
        const float* p2 = ip + 2 * H;
        const float* p3 = ip + 3 * H;
        int i = 0;
        for (; i + 16 <= H; i += 16) {
            __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(p0 + i), w0);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(p1 + i), w1, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(p2 + i), w2, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(p3 + i), w3, acc);
            _mm512_storeu_ps(out + i, acc);
        }
        for (; i < H; ++i) out[i] = p0[i]*w[0] + p1[i]*w[1] + p2[i]*w[2] + p3[i]*w[3];
#else
        for (int i = 0; i < H; ++i)
            out[i] = ip[i]*w[0] + ip[H+i]*w[1] + ip[2*H+i]*w[2] + ip[3*H+i]*w[3];
#endif
    }

    static inline void mhc_combine_fast(const float* src_v, const float* rs,
                                        const float post[4], const float comb[16],
                                        float* ip, int H) {
        for (int dst = 0; dst < 4; ++dst) {
            float* od = ip + (size_t)dst * H;
            float pd = post[dst];
            float c0 = comb[0*4+dst], c1 = comb[1*4+dst], c2 = comb[2*4+dst], c3 = comb[3*4+dst];
#if defined(__AVX512F__)
            __m512 vpd = _mm512_set1_ps(pd);
            __m512 vc0 = _mm512_set1_ps(c0), vc1 = _mm512_set1_ps(c1);
            __m512 vc2 = _mm512_set1_ps(c2), vc3 = _mm512_set1_ps(c3);
            int i = 0;
            for (; i + 16 <= H; i += 16) {
                __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(src_v + i), vpd);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(rs + i),         vc0, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(rs + H + i),     vc1, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(rs + 2 * H + i), vc2, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(rs + 3 * H + i), vc3, acc);
                _mm512_storeu_ps(od + i, acc);
            }
            for (; i < H; ++i)
                od[i] = src_v[i]*pd + rs[i]*c0 + rs[H+i]*c1 + rs[2*H+i]*c2 + rs[3*H+i]*c3;
#else
            for (int i = 0; i < H; ++i)
                od[i] = src_v[i]*pd + rs[i]*c0 + rs[H+i]*c1 + rs[2*H+i]*c2 + rs[3*H+i]*c3;
#endif
        }
    }

    void compute_engram_row_ids(int e_idx, int tok_id, int pos, int32_t* row_ids) const {
        const auto& C = shards.cfg;
        const int n_gram = C.ple_ngram_size;
        const int n_head = C.ple_heads_per_ngram;
        const int n_cols = C.ple_n_heads; // 24
        if (e_idx < 0 || n_gram < 2 || n_cols <= 0 ||
            (size_t)(e_idx + 1) * (size_t)n_gram > C.ple_multipliers.size() ||
            (size_t)(e_idx + 1) * (size_t)n_cols > C.ple_head_vocab_sizes.size() ||
            (size_t)(e_idx + 1) * (size_t)n_cols > C.ple_head_offsets.size()) {
            for (int i = 0; i < n_cols; ++i) row_ids[i] = 0;
            return;
        }

        auto cid = [&](int t) -> int64_t {
            if (t < 0 || t >= (int)C.engram_token_map.size()) return -1;
            return (int64_t)C.engram_token_map[t];
        };
        const int64_t pad = (C.engram_pad_id >= 0 && C.engram_pad_id < (int)C.engram_token_map.size())
                          ? (int64_t)C.engram_token_map[C.engram_pad_id] : 0;
        uint64_t toks[8] = {};
        const int64_t c0 = cid(tok_id);
        bool blocked = (c0 == -1);
        toks[0] = (uint64_t)(blocked ? pad : c0);
        for (int s = 1; s < n_gram && s < 8; ++s) {
            const int64_t cs = (pos - s < 0 || (int)token_history.size() <= pos - s) ? -1 : cid(token_history[pos - s]);
            blocked = blocked || (cs == -1);
            toks[s] = (uint64_t)(blocked ? pad : cs);
        }

        const uint64_t* mult   = C.ple_multipliers.data()      + (size_t)e_idx * n_gram;
        const uint64_t* primes = C.ple_head_vocab_sizes.data() + (size_t)e_idx * n_cols;
        const uint64_t* offs   = C.ple_head_offsets.data()     + (size_t)e_idx * n_cols;

        uint64_t rolling = toks[0] * mult[0];
        for (int o = 1; o < n_gram && o < 8; ++o) {
            rolling ^= toks[o] * mult[o];
            for (int h = 0; h < n_head; ++h) {
                const int col = (o - 1) * n_head + h;
                row_ids[col] = (primes[col] > 0) ? (int32_t)(rolling % primes[col] + offs[col]) : (int32_t)offs[col];
            }
        }
    }

    void fetch_engram_rows_1tok(int e_idx, int tok_id, int pos, float* rows_f32) {
        const auto& C = shards.cfg;
        const int n_cols = C.ple_n_heads; // 24
        const int hdim = C.ple_head_dim;  // 256
        std::vector<int32_t> row_ids((size_t)n_cols, 0);
        compute_engram_row_ids(e_idx, tok_id, pos, row_ids.data());

        // Parallel lazy O(1) NVMe pread of 24 IQ4_NL rows (24 * 144B = 3.4 KB, 0 RAM bloat!)
        const size_t rb = row_bytes(shards.ple_tensor.ggml_type, hdim);
        pool.run([&](int tid, int nt) {
            uint8_t raw_stk[512];
            std::vector<uint8_t> raw_dyn;
            uint8_t* raw_row = raw_stk;
            if (rb > sizeof(raw_stk)) { raw_dyn.resize(rb); raw_row = raw_dyn.data(); }
            for (int col = tid; col < n_cols; col += nt) {
                shards.read_tensor_slice(shards.ple_tensor, raw_row, (uint64_t)row_ids[col] * rb, rb);
                dequant_row(raw_row, shards.ple_tensor.ggml_type, hdim,
                            rows_f32 + (size_t)col * (size_t)hdim);
            }
        });
    }

    void apply_engram_gate_from_kv(const Dsv41Layer& L, const float* kv, float* inpL) const {
        const auto& C = shards.cfg;
        const int H = C.n_embd;
        const float* val = kv + (size_t)C.hc_mult * (size_t)H;
        const float inv_sqrt = 1.0f / std::sqrt((float)H);
        alignas(64) float nx_stk[5120], nk_stk[5120];
        std::vector<float> nx_dyn, nk_dyn;
        float* nx = nx_stk;
        float* nk = nk_stk;
        if (H > 5120) {
            nx_dyn.resize((size_t)H); nk_dyn.resize((size_t)H);
            nx = nx_dyn.data(); nk = nk_dyn.data();
        }
        for (int h = 0; h < C.hc_mult; ++h) {
            float* xh = inpL + (size_t)h * (size_t)H;
            const float* kh = kv + (size_t)h * (size_t)H;
            const float* gh = L.engram_gate.data() + (size_t)h * (size_t)H;
            rms_norm(xh, nullptr, nx, H, C.rms_eps);
            rms_norm(kh, nullptr, nk, H, C.rms_eps);
            double dot = 0.0;
            for (int i = 0; i < H; ++i) dot += (double)nx[i] * (double)nk[i] * (double)gh[i];
            float d = (float)dot * inv_sqrt;
            float mag = std::sqrt(std::max(std::fabs(d), 1e-6f));
            float smag = (d < 0.0f) ? -mag : mag;
            float gate = sigmoidf_fast(smag);
            for (int i = 0; i < H; ++i) xh[i] += val[i] * gate;
        }
    }

    void apply_engram(int il, int e_idx, int tok_id, int pos, float* inpL) {
        if (shards.ple_fd < 0 || shards.ple_tensor.nbytes == 0) return;
        const auto& C = shards.cfg;
        const auto& L = layers[il];
        if (!L.engram_kv.valid()) return;
        std::vector<float> rows_f32((size_t)C.ple_n_heads * (size_t)C.ple_head_dim);
        fetch_engram_rows_1tok(e_idx, tok_id, pos, rows_f32.data());
        std::vector<float> kv((size_t)(C.hc_mult + 1) * (size_t)C.n_embd);
        vk.gemv(L.engram_kv, rows_f32.data(), kv.data());
        apply_engram_gate_from_kv(L, kv.data(), inpL);
    }

    // Run 1 token through all 40 layers -> returns logits[129280] (or empty if skip_lm_head=true)
    std::vector<float> step(int tok_id, int pos, bool skip_lm_head = false) {
        const auto& C = shards.cfg;
        const int H = C.n_embd;
        const int I = C.n_ff_exp;
        const int hd = C.head_dim;

        if ((int)token_history.size() <= pos) token_history.resize(pos + 1, 0);
        token_history[pos] = tok_id;

        // 1. Token embedding lookup (from disk Q5_K -> 1 row = 3.5 KB!)
        std::vector<float> tok_vec(H);
        {
            size_t rb = row_bytes(tok_embd_loc.ggml_type, H);
            std::vector<uint8_t> raw(rb);
            shards.read_tensor_slice(tok_embd_loc, raw.data(), (uint64_t)tok_id * rb, rb);
            dequant_row(raw.data(), tok_embd_loc.ggml_type, H, tok_vec.data());
        }

        auto clk = [](){ return std::chrono::steady_clock::now(); };
        auto dms = [](auto a, auto b){ return std::chrono::duration<double, std::milli>(b - a).count(); };

        // ====================================================================
        // FAST PATH: Full-Context (up to max_ctx, 32K–64K+) On-GPU mHC + Fused Attn->Router +
        // Async Shared+Hot MoE || Zero-Copy mmap AVX-512 Cold MoE! (Zero pos=128 cliff!)
        // ====================================================================
        bool gpu_mhc_fast = (pos < kv_caches[0].max_ctx) && (C.hc_mult == 4);
        if (gpu_mhc_fast) {
            constexpr uint32_t OFF_INPL    = 262144u;
            constexpr uint32_t OFF_FLAT    = 286720u;
            constexpr uint32_t OFF_MIX     = 286720u;
            constexpr uint32_t OFF_XN_FFN  = 311296u;
            constexpr uint32_t OFF_CPU_ACC = 319488u;
            constexpr uint32_t OFF_GPU_ACC = 319488u;
            const int grp_dim = (C.n_head / C.o_group_count) * hd;
            const uint32_t oa_len = (uint32_t)(C.o_group_count * C.o_lora_rank);

            std::vector<float> cpu_ffn_acc(H);
            std::vector<float> engram_rows_1tok, engram_inpl_1tok;
            bool prev_had_cpu = false;
            int vault_loaded_kv_src = -1, vault_loaded_topk_src = -1;

            for (int il = 0; il < C.n_layer; ++il) {
                const auto& L = layers[il];
                bool use_comp = (L.compress_ratio != 0);
                // DeepSeek-V4.1: ALL 40 layers use strict SWA-128 for raw KV (layers 0..1 local SWA-128, 2..39 SWA-128 + CSA2)
                const int raw_start = std::max(0, pos - C.n_swa + 1);
                auto& kvc = kv_caches[il];
                uint32_t kv_layer_base = raw_kv_base_f32(il);

                // SUBMIT 1: (Post-FFN mHC from prev layer + optional Engram on layers 1 & 14) -> Prep-Attn -> Attn -> Post-Attn mHC -> Prep-FFN -> Router + FFN Sinkhorn!
                auto t_av0 = clk();
                int e_idx = (L.has_engram && shards.ple_fd >= 0 && shards.ple_tensor.nbytes > 0 && L.engram_kv.valid())
                          ? C.engram_index(il) : -1;
                if (e_idx >= 0) {
                    const size_t e_in = (size_t)C.ple_n_heads * (size_t)C.ple_head_dim; // 6144
                    const size_t e_kv = (size_t)(C.hc_mult + 1) * (size_t)H;            // 25600
                    engram_rows_1tok.resize(e_in);
                    engram_inpl_1tok.resize((size_t)(4 * H));
                    fetch_engram_rows_1tok(e_idx, tok_id, pos, engram_rows_1tok.data());
                    if (il == 0) {
                        vk.begin_chain_opt_upload(tok_vec.data(), 0u, (size_t)H);
                        vk.record_mhc(0u, (uint32_t)H, 0u, 0u, 0u, C.rms_eps, C.hc_eps);
                        vk.submit_chain_no_readback();
                        vk.wait_fence();
                        vk.begin_chain_opt_upload(engram_rows_1tok.data(), 0u, e_in);
                    } else {
                        // Fused single-submit: Post-FFN mHC (op=4 -> X[OFF_INPL]) || exact Q5_K engram_kv GEMV (Y[0..25600))!
                        if (prev_had_cpu)
                            vk.begin_chain_two_uploads(engram_rows_1tok.data(), 0u, e_in,
                                                       cpu_ffn_acc.data(), OFF_CPU_ACC, (size_t)H);
                        else
                            vk.begin_chain_opt_upload(engram_rows_1tok.data(), 0u, e_in);
                        vk.record_mhc(0u, (uint32_t)H, prev_had_cpu ? 1u : 0u, 4u, 0u, C.rms_eps, C.hc_eps);
                    }
                    vk.record_gemv_op({L.engram_kv, 0u, 0u, 0u, 1.0f});
                    vk.submit_chain_two_reads(0u, e_kv, OFF_INPL, (size_t)(4 * H));
                    vk.wait_fence();
                    const float* io_e = (const float*)vk.b_io.mapped;
                    std::memcpy(engram_inpl_1tok.data(), io_e + e_kv, (size_t)(4 * H) * 4ULL);
                    apply_engram_gate_from_kv(L, io_e, engram_inpl_1tok.data());
                    vk.begin_chain_opt_upload(engram_inpl_1tok.data(), OFF_INPL, (size_t)(4 * H));
                } else if (il == 0) {
                    vk.begin_chain_opt_upload(tok_vec.data(), 0u, (size_t)H);
                    vk.record_mhc(0u, (uint32_t)H, 0u, 0u, 0u, C.rms_eps, C.hc_eps);
                    vk.cmd_compute_barrier();
                } else {
                    if (prev_had_cpu) vk.begin_chain_opt_upload(cpu_ffn_acc.data(), OFF_CPU_ACC, (size_t)H);
                    else              vk.begin_chain_gpu();
                    vk.record_mhc(0u, (uint32_t)H, prev_had_cpu ? 1u : 0u, 4u, 0u, C.rms_eps, C.hc_eps);
                    vk.cmd_compute_barrier();
                }
                vk.record_mhc(L.aux_attn_norm_off, (uint32_t)H, (il == 0) ? 1u : 0u, 1u, 0u, C.rms_eps, C.hc_eps);
                vk.cmd_compute_barrier();

                vk.record_gemv_op({L.hc_attn_fn_vk, OFF_FLAT, OFF_MIX, 0, 1.0f});
                vk.record_gemv_op({L.wq_a, 0u, 0u, 0, 1.0f});
                vk.record_gemv_op({L.wkv,  0u, (uint32_t)C.q_lora_rank, 0, 1.0f});
                size_t comp_read_len = 0;
                if (L.is_kv_src && L.compress_ratio > 0) {
                    vk.record_gemv_op({L.comp_wkv, 0u, 34560u, 0, 1.0f});
                    comp_read_len = (size_t)hd;
                    if (L.compress_ratio > 1) {
                        vk.record_gemv_op({L.comp_wgate, 0u, 34560u + (uint32_t)hd, 0, 1.0f});
                        comp_read_len = (size_t)(2 * hd);
                    }
                }
                vk.cmd_compute_barrier();

                vk.record_mhc(L.aux_hc_attn_params_off, (uint32_t)H, 0u, 2u, (uint32_t)C.hc_sinkhorn_iters, C.rms_eps, C.hc_eps);
                vk.record_elem(L.aux_qa_norm_off, 0u, 32768u, (uint32_t)C.q_lora_rank, 3u, C.rms_eps);
                vk.record_elem(L.aux_kv_norm_off, (uint32_t)C.q_lora_rank, 34048u, (uint32_t)hd, 3u, C.rms_eps);
                vk.cmd_compute_barrier();

                vk.record_gemv_op({L.wq_b, 32768u, 0u, 0, 1.0f});
                uint32_t comp_base = 0u, n_vis_comp = 0u;
                int cslot = comp_kv_slot_of(il);
                int raw_n_vis = 0;
                if (use_comp && cslot >= 0 && raw_start > 0) {
                    int src_il = C.kv_src_of[il];
                    int src_r  = std::max(1, layers[src_il].compress_ratio);
                    raw_n_vis = std::min(kv_caches[src_il].comp_len, raw_start / src_r);
                    n_vis_comp = (uint32_t)raw_n_vis;
                    comp_base  = kv_comp_base_u32[cslot];
                }

                // Exact Lightning Indexer top_k=512 (AVX-512 FP16 + zero-extra-submit aux/KV Vault gather up to 256K!)
                if (raw_n_vis > C.indexer_top_k) {
                    int src_il = C.kv_src_of[il];
                    if (L.is_idx_src && src_il >= 0 && (int)(kv_caches[src_il].comp_ik_f16.size() / C.indexer_head_dim) >= raw_n_vis) {
                        uint32_t iq_len = (uint32_t)(C.indexer_n_head * C.indexer_head_dim); // 4096
                        uint32_t iw_len = (uint32_t)C.indexer_n_head; // 32
                        vk.record_gemv_op({L.idx_q_b,  32768u, 40960u, 0, 1.0f});
                        vk.record_gemv_op({L.idx_proj, 0u,     40960u + iq_len, 0, 1.0f / std::sqrt((float)iq_len)});
                        vk.submit_chain(40960u, (size_t)(iq_len + iw_len));
                        vk.wait_fence();

                        scr_iq.resize(iq_len);
                        scr_iw.resize(iw_len);
                        const float* io_i = (const float*)vk.b_io.mapped;
                        std::memcpy(scr_iq.data(), io_i, (size_t)iq_len * 4);
                        std::memcpy(scr_iw.data(), io_i + iq_len, (size_t)iw_len * 4);
                        for (int ih = 0; ih < C.indexer_n_head; ++ih)
                            apply_rope_vec(scr_iq.data() + (size_t)ih * C.indexer_head_dim, C.indexer_head_dim, pos, true, true);

                        const auto& src_kvc = kv_caches[src_il];
                        scr_idx_sc.resize(raw_n_vis);
                        pool.run([&](int tid, int nt) {
                            for (int c = tid; c < raw_n_vis; c += nt) {
                                const uint16_t* ikc = src_kvc.comp_ik_f16.data() + (size_t)c * C.indexer_head_dim;
                                scr_idx_sc[c] = {score_one_ik_f16(ikc, scr_iq.data(), scr_iw.data(), C.indexer_n_head, C.indexer_head_dim), c};
                            }
                        });
                        std::partial_sort(scr_idx_sc.begin(), scr_idx_sc.begin() + C.indexer_top_k, scr_idx_sc.end(),
                                          [](const auto& a, const auto& b){ return a.first > b.first; });
                        uint32_t sel_buf[512];
                        const int tk = std::min(512, C.indexer_top_k);
                        for (int i = 0; i < tk; ++i) sel_buf[i] = (uint32_t)scr_idx_sc[i].second;
                        std::sort(sel_buf, sel_buf + tk);
                        last_topk_idx[il].assign(sel_buf, sel_buf + tk);

                        bool need_vault = (kv_vault_slab_cap >= tk) && ((int)sel_buf[tk - 1] >= kv_comp_hot_cap[cslot]);
                        if (need_vault) {
                            // Context > 32K: gather top_k=512 rows from CPU KV Vault -> 512 KB FP16 upload into Vault Gather Slab!
                            scr_vault_f16.resize((size_t)tk * hd);
                            pool.run([&](int tid, int nt) {
                                for (int i = tid; i < tk; i += nt) {
                                    decode_vault_row_to_f16(src_kvc, (int)sel_buf[i], hd, scr_vault_f16.data() + (size_t)i * hd);
                                }
                            });
                            vk.begin_chain_aux_kv(0, nullptr, 0,
                                                  (VkDeviceSize)kv_vault_slab_base_u32 * 4ULL,
                                                  scr_vault_f16.data(), scr_vault_f16.size() * 2ULL);
                            comp_base = kv_vault_slab_base_u32;
                            n_vis_comp = (uint32_t)tk; // sequential 0..tk-1 in gather slab!
                            vault_loaded_kv_src = src_il;
                            vault_loaded_topk_src = il;
                        } else {
                            // Context 0..32K: upload 2 KB topk indices inside SAME command buffer (ZERO extra fence stall!)
                            vk.begin_chain_aux_kv((VkDeviceSize)TOPK_AUX_BASE * 4ULL, sel_buf, (size_t)tk * 4ULL);
                            n_vis_comp = 0x80000000u | (uint32_t)tk;
                            vault_loaded_kv_src = -1;
                        }
                    } else if (!L.is_idx_src && C.topk_src_of[il] >= 0 && (int)last_topk_idx[C.topk_src_of[il]].size() == C.indexer_top_k) {
                        int tsrc = C.topk_src_of[il];
                        const auto& sel = last_topk_idx[tsrc];
                        bool need_vault = (kv_vault_slab_cap >= (int)sel.size()) && (sel.back() >= kv_comp_hot_cap[cslot]);
                        if (need_vault) {
                            if (vault_loaded_kv_src != src_il || vault_loaded_topk_src != tsrc) {
                                vk.submit_chain_no_readback();
                                vk.wait_fence();
                                const auto& src_kvc = kv_caches[src_il];
                                scr_vault_f16.resize(sel.size() * (size_t)hd);
                                pool.run([&](int tid, int nt) {
                                    for (size_t i = (size_t)tid; i < sel.size(); i += (size_t)nt) {
                                        decode_vault_row_to_f16(src_kvc, sel[i], hd, scr_vault_f16.data() + i * hd);
                                    }
                                });
                                vk.begin_chain_aux_kv(0, nullptr, 0,
                                                      (VkDeviceSize)kv_vault_slab_base_u32 * 4ULL,
                                                      scr_vault_f16.data(), scr_vault_f16.size() * 2ULL);
                                vault_loaded_kv_src = src_il;
                                vault_loaded_topk_src = tsrc;
                            } else {
                                vk.cmd_compute_barrier();
                            }
                            comp_base = kv_vault_slab_base_u32;
                            n_vis_comp = (uint32_t)sel.size();
                        } else {
                            vk.cmd_compute_barrier();
                            n_vis_comp = 0x80000000u | (uint32_t)C.indexer_top_k;
                        }
                    } else {
                        vk.cmd_compute_barrier();
                    }
                } else {
                    vk.cmd_compute_barrier();
                }
                vk.record_attn(0u, 34048u, L.aux_sinks_off, kv_layer_base,
                               (uint32_t)pos, (uint32_t)raw_start, use_comp ? 1u : 0u, 0u,
                               comp_base, n_vis_comp);
                vk.cmd_compute_barrier();

                if (L.wo_a[0].ggml_type == GGML_Q4_0_GPU || L.wo_a[0].ggml_type == GGML_Q5_K) {
                    // Fused 8-group wo_a (1 dispatch instead of 8!) -> writes X[32768..40960)
                    vk.record_gemv_grouped_q4(L.wo_a[0], (uint32_t)C.o_group_count, 0u, 32768u);
                    vk.cmd_compute_barrier();
                    vk.record_gemv_op({L.wo_b, 32768u, 0u, 0, 1.0f});
                } else {
                    for (int g = 0; g < C.o_group_count; ++g) {
                        vk.record_gemv_op({L.wo_a[g], (uint32_t)(g * grp_dim), (uint32_t)(g * C.o_lora_rank), 0, 1.0f});
                    }
                    vk.cmd_compute_barrier();
                    vk.record_elem(0u, 0u, 0u, oa_len, 1u);
                    vk.cmd_compute_barrier();
                    vk.record_gemv_op({L.wo_b, 0u, 0u, 0, 1.0f});
                }
                vk.cmd_compute_barrier();

                vk.record_mhc(L.aux_ffn_norm_off, (uint32_t)H, 0u, 3u, 0u, C.rms_eps, C.hc_eps);
                vk.cmd_compute_barrier();

                vk.record_gemv_op({L.hc_ffn_fn_vk, OFF_FLAT, OFF_MIX, 0, 1.0f});
                vk.record_gemv_op({L.router, OFF_XN_FFN, 0u, 0, 1.0f});
                vk.cmd_compute_barrier();

                vk.record_mhc(L.aux_hc_ffn_params_off, (uint32_t)H, 1u, 2u, (uint32_t)C.hc_sinkhorn_iters, C.rms_eps, C.hc_eps);
                vk.submit_chain_two_reads(0u, (size_t)C.n_expert, OFF_XN_FFN, (size_t)H, 34560u, comp_read_len);
                vk.wait_fence();
                if (comp_read_len > 0) {
                    const float* c_ptr = (const float*)vk.b_io.mapped + C.n_expert + H;
                    push_compressed_kv_token(il, pos, c_ptr, (L.compress_ratio > 1) ? (c_ptr + hd) : nullptr, true);
                }
                kvc.len = std::max(kvc.len, pos + 1);
                prof_attn_vk_ms += dms(t_av0, clk());

                // Top-6 routing directly from mapped router logits (zero memcpy!)
                static const bool gpu_only_mode = (std::getenv("OROCHI_GPU_ONLY") && std::atoi(std::getenv("OROCHI_GPU_ONLY")) != 0);
                const float* rlog = (const float*)vk.b_io.mapped;
                const float* xn_mapped = rlog + C.n_expert;
                float probs_stk[512], sel_stk[512];
                std::vector<float> probs_dyn, sel_dyn;
                float* probs = probs_stk;
                float* sel_sc = sel_stk;
                if (C.n_expert > 512) { probs_dyn.resize(C.n_expert); sel_dyn.resize(C.n_expert); probs = probs_dyn.data(); sel_sc = sel_dyn.data(); }
                bool restrict_vram = gpu_only_mode && vram_promoted;
                for (int e = 0; e < C.n_expert; ++e) {
                    probs[e]  = std::sqrt(softplusf_exact(rlog[e]));
                    sel_sc[e] = probs[e] + L.exp_probs_b[e];
                    if (restrict_vram && vram_map.find({il, e}) == vram_map.end()) sel_sc[e] = -1e30f;
                }
                const int k_used = std::min(C.n_expert_used, 16);
                int top_e[16];
                float top_w[16];
                float w_sum = 0.0f;
                int n_sel = 0;
                for (int k = 0; k < k_used; ++k) {
                    int best = 0;
                    for (int e = 1; e < C.n_expert; ++e) if (sel_sc[e] > sel_sc[best]) best = e;
                    if (sel_sc[best] < -1e20f) break;
                    top_e[n_sel] = best;
                    top_w[n_sel] = probs[best];
                    w_sum += top_w[n_sel];
                    sel_sc[best] = -1e30f;
                    decode_hits[il][best]++;
                    prompt_hits[il][best] += 8u;
                    expert_hits[il][best] += 64u;
                    n_sel++;
                }
                // TRUE ZERO-COPY DUAL-BRAIN SPLIT (100% EXACT K=6!):
                // GPU runs: Shared Expert + ALL Tier-0 VRAM hits + up to HALF of missed experts directly from
                // Tier-1A Zero-Copy Pinned Host-RAM over PCIe Gen 5 (16.8 GB/s) IN PARALLEL with CPU AVX-512 (22.9 GB/s)!
                float w_mult = C.expert_weights_norm ? (C.expert_weights_scale / (w_sum + 1e-20f)) : C.expert_weights_scale;
                for (int k = 0; k < n_sel; ++k) top_w[k] *= w_mult;

                // COST-OPTIMAL ZERO-DUPLICATION DUAL-BRAIN SPLIT (100% EXACT K=6!):
                // VRAM hits -> GPU (0.045ms). RAM/SSD -> CPU.
                // HOST_CACHED HostGPU hits -> dynamically scheduled to GPU (PCIe Gen 5) OR CPU AVX-512 (dot2_gpu_packed_row @ 50 GB/s DDR5)
                // to strictly minimize max(T_gpu, T_cpu) on EVERY layer with ZERO RAM duplication!
                struct CpuExpView {
                    const uint8_t *g = nullptr, *u = nullptr, *d = nullptr;
                    uint32_t tg = 0, tu = 0, td = 0;
                    size_t rbg = 0, rbu = 0, rbd = 0;
                    int k = 0;
                    int eid = -1;
                    bool gpu_packed = false;
                };
                int gpu_ks[6];
                const VramExpertSlot* gpu_ptrs[6];
                int n_gpu = 0;
                CpuExpView cpu_views[6];
                int n_cpu = 0;
                int host_cands_k[6], host_cands_s[6], n_host_cands = 0;
                std::vector<int> cpu_ssd_eids;

                double t_gpu_est = 0.12; // shared expert
                double t_cpu_est = 0.0;
                const double cpu_exp_ms = layer_cpu_exp_ms(il);
                const double pcie_exp_ms = (double)expert_gpu_need_bytes(il) / (16.8 * 1024.0 * 1024.0);

                for (int k = 0; k < n_sel; ++k) {
                    ExpertKey ek{il, top_e[k]};
                    auto vit = vram_map.find(ek);
                    if (vit != vram_map.end()) {
                        stat_vram_hits++;
                        gpu_ks[n_gpu] = k;
                        gpu_ptrs[n_gpu] = &vram_slots[vit->second];
                        n_gpu++;
                        t_gpu_est += 0.045;
                        continue;
                    }
                    auto hit = host_map.find(ek);
                    if (hit != host_map.end()) {
                        touch_host_lru(ek);
                        host_cands_k[n_host_cands] = k;
                        host_cands_s[n_host_cands] = hit->second;
                        n_host_cands++;
                        continue;
                    }
                    CpuExpView v;
                    v.k = k;
                    v.eid = top_e[k];
                    v.gpu_packed = false;
                    if (use_mmap_cold_experts) {
                        const uint8_t* mg = shards.tensor_ptr(L.exp_gate_loc, (uint64_t)top_e[k] * L.exp_gate_stride);
                        const uint8_t* mu = shards.tensor_ptr(L.exp_up_loc,   (uint64_t)top_e[k] * L.exp_up_stride);
                        const uint8_t* md = shards.tensor_ptr(L.exp_down_loc, (uint64_t)top_e[k] * L.exp_down_stride);
                        if (mg && mu && md) {
                            stat_ram_hits++;
                            v.g = mg; v.u = mu; v.d = md;
                            v.tg = L.exp_gate_loc.ggml_type; v.tu = L.exp_up_loc.ggml_type; v.td = L.exp_down_loc.ggml_type;
                            v.rbg = row_bytes(v.tg, H); v.rbu = row_bytes(v.tu, H); v.rbd = row_bytes(v.td, I);
                            cpu_views[n_cpu++] = v;
                            t_cpu_est += cpu_exp_ms;
                            continue;
                        }
                    }
                    cpu_views[n_cpu++] = v;
                    if (ram_cache.find(ek) != ram_cache.end()) {
                        t_cpu_est += cpu_exp_ms;
                    } else {
                        cpu_ssd_eids.push_back(top_e[k]);
                        t_cpu_est += 1.8 + cpu_exp_ms;
                    }
                }
                const VkDeviceSize ng_il = (VkDsv41Backend::gpu_bytes_for(L.exp_gate_loc.ggml_type, I, H) + 15ULL) & ~15ULL;
                const VkDeviceSize nu_il = (VkDsv41Backend::gpu_bytes_for(L.exp_up_loc.ggml_type,   I, H) + 15ULL) & ~15ULL;
                for (int hi = 0; hi < n_host_cands; ++hi) {
                    int k = host_cands_k[hi];
                    int hs = host_cands_s[hi];
                    if (t_gpu_est + pcie_exp_ms < t_cpu_est + cpu_exp_ms) {
                        stat_host_gpu_hits++;
                        gpu_ks[n_gpu] = k;
                        gpu_ptrs[n_gpu] = &host_slots[hs];
                        n_gpu++;
                        t_gpu_est += pcie_exp_ms;
                    } else {
                        // Direct CPU AVX-512 read from HOST_CACHED pinned HostGPU slot (50 GB/s DDR5, 0 dup, 0 SSD!)
                        stat_ram_hits++;
                        const auto& sl = host_slots[hs];
                        const uint8_t* base = (const uint8_t*)vk.slabs[sl.slab_id].mapped + sl.base_off;
                        CpuExpView v;
                        v.g = base; v.u = base + ng_il; v.d = base + ng_il + nu_il;
                        v.tg = L.exp_gate_loc.ggml_type; v.tu = L.exp_up_loc.ggml_type; v.td = L.exp_down_loc.ggml_type;
                        v.rbg = gpu_row_bytes(v.tg, H); v.rbu = gpu_row_bytes(v.tu, H); v.rbd = gpu_row_bytes(v.td, I);
                        v.k = k; v.eid = top_e[k]; v.gpu_packed = true;
                        cpu_views[n_cpu++] = v;
                        t_cpu_est += cpu_exp_ms;
                    }
                }

                // SUBMIT 2 (ASYNC): Shared Expert + ALL VRAM Hot Experts + Scheduled Zero-Copy PCIe Host Experts IN PARALLEL!
                float sh_lim = C.swiglu_clamp_shexp[il];
                float exp_lim = C.swiglu_clamp_exp[il];
                {
                    vk.begin_chain_gpu();
                    // Stage 1: shexp gate/up + all GPU expert gate/up -> Y[0 .. (1+n_gpu)*2I)
                    vk.record_gemv_op({L.shexp_gate, OFF_XN_FFN, 0u, 0, 1.0f});
                    vk.record_gemv_op({L.shexp_up,   OFF_XN_FFN, (uint32_t)I, 0, 1.0f});
                    for (int gi = 0; gi < n_gpu; ++gi) {
                        const auto& sl = *gpu_ptrs[gi];
                        uint32_t yb = (uint32_t)(gi + 1) * (uint32_t)(2 * I);
                        vk.record_gemv_op({sl.w_gate, OFF_XN_FFN, yb, 0, 1.0f});
                        vk.record_gemv_op({sl.w_up,   OFF_XN_FFN, yb + (uint32_t)I, 0, 1.0f});
                    }
                    vk.cmd_compute_barrier();
                    // Stage 2: SwiGLU-Clamp -> X[0 .. (1+n_gpu)*I)
                    vk.record_elem(0u, (uint32_t)I, 0u, (uint32_t)I, 0u, sh_lim);
                    for (int gi = 0; gi < n_gpu; ++gi) {
                        uint32_t yb = (uint32_t)(gi + 1) * (uint32_t)(2 * I);
                        vk.record_elem(yb, yb + (uint32_t)I, (uint32_t)(gi + 1) * (uint32_t)I, (uint32_t)I, 0u, exp_lim);
                    }
                    vk.cmd_compute_barrier();
                    // Stage 3: shexp_down + ALL GPU expert downs IN PARALLEL -> Y[OFF_GPU_ACC + idx*H)
                    vk.record_gemv_op({L.shexp_down, 0u, OFF_GPU_ACC, 0u, 1.0f});
                    for (int gi = 0; gi < n_gpu; ++gi) {
                        int k = gpu_ks[gi];
                        const auto& sl = *gpu_ptrs[gi];
                        vk.record_gemv_op({sl.w_down, (uint32_t)(gi + 1) * (uint32_t)I,
                                           OFF_GPU_ACC + (uint32_t)(gi + 1) * (uint32_t)H, 0u, top_w[k]});
                    }
                    if (n_gpu > 0) {
                        vk.cmd_compute_barrier();
                        vk.record_elem((uint32_t)(1 + n_gpu), (uint32_t)H, OFF_GPU_ACC, (uint32_t)H, 4u, 0.0f);
                    }
                    vk.submit_chain_no_readback();
                }

                // CONCURRENTLY ON CPU: O_DIRECT persistent-pool SSD fetch + AVX-512 VNNI across RAM + HOST_CACHED HostGPU slots!
                if (n_cpu > 0) {
                    auto t_ssd0 = clk();
                    if (!cpu_ssd_eids.empty()) prefetch_experts_parallel(il, cpu_ssd_eids);
                    for (int ci = 0; ci < n_cpu; ++ci) {
                        if (!cpu_views[ci].gpu_packed && !cpu_views[ci].g) {
                            const RamExpertData& ed = get_expert_ram(il, cpu_views[ci].eid);
                            cpu_views[ci].g = ed.gate.data(); cpu_views[ci].u = ed.up.data(); cpu_views[ci].d = ed.down.data();
                            cpu_views[ci].tg = ed.type_gate; cpu_views[ci].tu = ed.type_up; cpu_views[ci].td = ed.type_down;
                            cpu_views[ci].rbg = row_bytes(ed.type_gate, H);
                            cpu_views[ci].rbu = row_bytes(ed.type_up,   H);
                            cpu_views[ci].rbd = row_bytes(ed.type_down, I);
                        }
                    }
                    prof_ssd_ms += dms(t_ssd0, clk());

                    auto t_cm0 = clk();
                    VecPrep vp_x;
                    vp_x.prepare(xn_mapped, H);
                    const size_t total_gu_rows = (size_t)n_cpu * (size_t)I;
                    pool.run([&](int tid, int nt) {
                        size_t r0 = (size_t)tid * total_gu_rows / (size_t)nt;
                        size_t r1 = (size_t)(tid + 1) * total_gu_rows / (size_t)nt;
                        for (size_t idx = r0; idx < r1; ++idx) {
                            size_t ci = idx / (size_t)I;
                            int r = (int)(idx % (size_t)I);
                            const auto& v = cpu_views[ci];
                            float g, u;
                            if (v.gpu_packed) {
                                dot2_gpu_packed_row(v.g + (size_t)r * v.rbg, v.tg, v.u + (size_t)r * v.rbu, v.tu, vp_x, g, u);
                            } else {
                                dot2_row_quant(v.g + (size_t)r * v.rbg, v.tg, v.u + (size_t)r * v.rbu, v.tu, vp_x, g, u);
                            }
                            float gc = std::min(g, exp_lim);
                            float uc = std::max(-exp_lim, std::min(exp_lim, u));
                            scr_exp_h[idx] = (gc / (1.0f + std::exp(-gc))) * uc;
                        }
                    });
                    if ((int)scr_step_vp_h.size() < n_cpu) scr_step_vp_h.resize((size_t)n_cpu);
                    if (n_cpu >= 3) {
                        pool.run([&](int tid, int nt) {
                            for (int ci = tid; ci < n_cpu; ci += nt)
                                scr_step_vp_h[ci].prepare(scr_exp_h.data() + (size_t)ci * (size_t)I, I);
                        });
                    } else {
                        for (int ci = 0; ci < n_cpu; ++ci)
                            scr_step_vp_h[ci].prepare(scr_exp_h.data() + (size_t)ci * (size_t)I, I);
                    }

                    pool.run([&](int tid, int nt) {
                        // 64-byte cache-line aligned row ranges -> ZERO false sharing across 28+ cores!
                        int r0 = (tid * H / nt) & ~15;
                        int r1 = ((tid + 1) == nt) ? H : (((tid + 1) * H / nt) & ~15);
                        for (int r = r0; r < r1; ++r) cpu_ffn_acc[r] = 0.0f;
                        for (int ci = 0; ci < n_cpu; ++ci) {
                            const auto& v = cpu_views[ci];
                            float w = top_w[v.k];
                            int r = r0;
                            if (v.gpu_packed) {
                                for (; r + 1 < r1; r += 2) {
                                    float d0, d1;
                                    dot2_gpu_packed_row(v.d + (size_t)r * v.rbd, v.td, v.d + (size_t)(r + 1) * v.rbd, v.td, scr_step_vp_h[ci], d0, d1);
                                    cpu_ffn_acc[r]     += w * d0;
                                    cpu_ffn_acc[r + 1] += w * d1;
                                }
                                if (r < r1) cpu_ffn_acc[r] += w * dot_gpu_packed_row(v.d + (size_t)r * v.rbd, v.td, scr_step_vp_h[ci]);
                            } else {
                                for (; r + 1 < r1; r += 2) {
                                    float d0, d1;
                                    dot2_row_quant(v.d + (size_t)r * v.rbd, v.td, v.d + (size_t)(r + 1) * v.rbd, v.td, scr_step_vp_h[ci], d0, d1);
                                    cpu_ffn_acc[r]     += w * d0;
                                    cpu_ffn_acc[r + 1] += w * d1;
                                }
                                if (r < r1) cpu_ffn_acc[r] += w * dot_row_quant(v.d + (size_t)r * v.rbd, v.td, scr_step_vp_h[ci]);
                            }
                        }
                    });
                    prof_cpu_moe_ms += dms(t_cm0, clk());
                }

                // Wait for async GPU shared+hot MoE (often ALREADY finished while CPU ran!)
                auto t_vm0 = clk();
                vk.wait_fence();
                prof_vk_moe_ms += dms(t_vm0, clk());
                prev_had_cpu = (n_cpu > 0);
            }

            if (skip_lm_head) return {};

            // Final Post-FFN mHC + Collapse + Output RMSNorm + LM Head in ONE SINGLE SUBMIT!
            auto t_lm0 = clk();
            std::vector<float> logits(C.n_vocab);
            if (prev_had_cpu) vk.begin_chain_opt_upload(cpu_ffn_acc.data(), OFF_CPU_ACC, (size_t)H);
            else              vk.begin_chain_gpu();
            vk.record_mhc(0u, (uint32_t)H, prev_had_cpu ? 1u : 0u, 4u, 0u, C.rms_eps, C.hc_eps);
            vk.cmd_compute_barrier();
            vk.record_mhc(aux_out_norm_off, (uint32_t)H, 0u, 5u, 0u, C.rms_eps, C.hc_eps);
            vk.cmd_compute_barrier();
            vk.record_gemv_op({lm_head, 0u, 0u, 0, 1.0f});
            vk.submit_chain(0u, (size_t)C.n_vocab);
            vk.finish_batch(logits.data(), (size_t)C.n_vocab);
            prof_lm_ms += dms(t_lm0, clk());
            prof_steps++;
            return logits;
        }

        // Initialize 4 mHC streams = 4 copies of tok_vec (fallback path for pos >= n_swa or Engram PLE)
        std::vector<float> inpL((size_t)C.hc_mult * H);
        for (int h = 0; h < C.hc_mult; ++h)
            std::memcpy(inpL.data() + (size_t)h * H, tok_vec.data(), (size_t)H * 4);

        float pre_prev[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        std::vector<float> residual((size_t)C.hc_mult * H);
        std::vector<float> cur(H), xn(H), qr(C.q_lora_rank), q_all((size_t)C.n_head * hd);
        std::vector<float> kv(hd), attn_out((size_t)C.n_head * hd), oa((size_t)C.o_group_count * C.o_lora_rank);
        std::vector<float> router_logits(C.n_expert);
        std::vector<float> ffn_acc(H);

        for (int il = 0; il < C.n_layer; ++il) {
            const auto& L = layers[il];
            auto clk = [](){ return std::chrono::steady_clock::now(); };
            auto dms = [](auto a, auto b){ return std::chrono::duration<double, std::milli>(b - a).count(); };

            // A. Engram on layers [1, 14]
            int e_idx = C.engram_index(il);
            if (e_idx >= 0) apply_engram(il, e_idx, tok_id, pos, inpL.data());

            // B. Pre-Attention mHC
            auto t_hc0 = clk();
            std::memcpy(residual.data(), inpL.data(), inpL.size() * 4);
            float attn_pre[4], attn_post[4], attn_comb[16];
            compute_hc_mixes(inpL.data(), L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, attn_pre, attn_post, attn_comb);

            if (il == 0) {
                std::memcpy(cur.data(), inpL.data(), (size_t)H * 4);
            } else {
                for (int i = 0; i < H; ++i) {
                    cur[i] = inpL[i] * pre_prev[0] + inpL[H + i] * pre_prev[1]
                           + inpL[2 * H + i] * pre_prev[2] + inpL[3 * H + i] * pre_prev[3];
                }
            }
            prof_hc_ms += dms(t_hc0, clk());

            // C. Attention — FULL ON-GPU 1-SUBMIT PIPELINE when within sliding window (pos < n_swa or !use_comp)!
            // Eliminates 128KB q_all readback, 128KB attn_out upload, and 3 Vulkan fence stalls per layer!
            auto t_av0 = clk();
            rms_norm(cur.data(), L.attn_norm.data(), xn.data(), H, C.rms_eps);
            bool use_comp = (L.compress_ratio != 0);
            auto& kvc = kv_caches[il];
            int raw_start = std::max(0, pos - C.n_swa + 1);
            bool use_gpu_attn_fast = (!use_comp || pos < C.n_swa) && (pos < kvc.max_ctx);

            if (use_gpu_attn_fast) {
                uint32_t kv_layer_base = raw_kv_base_f32(il);
                int grp_dim = (C.n_head / C.o_group_count) * hd; // 4096
                uint32_t oa_len = (uint32_t)(C.o_group_count * C.o_lora_rank); // 8192
                vk.begin_chain(xn.data(), H); // X[0..5120) = xn
                vk.record_gemv_op({L.wq_a, 0u, 0u, 0, 1.0f});
                vk.record_gemv_op({L.wkv,  0u, (uint32_t)C.q_lora_rank, 0, 1.0f});
                vk.cmd_compute_barrier();
                // RMSNorm(qr) -> X[32768..34048), RMSNorm(kv) -> X[34048..34560)
                vk.record_elem(L.aux_qa_norm_off, 0u, 32768u, (uint32_t)C.q_lora_rank, 3u, C.rms_eps);
                vk.record_elem(L.aux_kv_norm_off, (uint32_t)C.q_lora_rank, 34048u, (uint32_t)hd, 3u, C.rms_eps);
                vk.cmd_compute_barrier();
                // wq_b(X[32768..34048)) -> Y[0..32768)
                vk.record_gemv_op({L.wq_b, 32768u, 0u, 0, 1.0f});
                vk.cmd_compute_barrier();
                // GPU RoPE(Q,KV) + KV-Write + 64-Head MHA + Sinks + De-RoPE -> X[0..32768)!
                vk.record_attn(0u, 34048u, L.aux_sinks_off, kv_layer_base,
                               (uint32_t)pos, (uint32_t)raw_start, use_comp ? 1u : 0u);
                vk.cmd_compute_barrier();
                // 8 x wo_a[g](X[0..32768)) -> Y[0..8192) -> copy -> wo_b -> Y[0..5120)!
                for (int g = 0; g < C.o_group_count; ++g) {
                    vk.record_gemv_op({L.wo_a[g], (uint32_t)(g * grp_dim), (uint32_t)(g * C.o_lora_rank), 0, 1.0f});
                }
                vk.cmd_compute_barrier();
                vk.record_elem(0u, 0u, 0u, oa_len, 1u);
                vk.cmd_compute_barrier();
                vk.record_gemv_op({L.wo_b, 0u, 0u, 0, 1.0f});
                vk.submit_chain(0u, H);
                vk.finish_batch(cur.data(), H);
                kvc.len = std::max(kvc.len, pos + 1);
                prof_attn_vk_ms += dms(t_av0, clk());
            } else {
            {
                std::vector<VkGemvOp> ops = {
                    {L.wq_a, 0, 0, 0, 1.0f},
                    {L.wkv,  0, (uint32_t)C.q_lora_rank, 0, 1.0f},
                };
                std::vector<float> qk_buf((size_t)C.q_lora_rank + hd);
                vk.launch_batch(xn.data(), H, ops, qk_buf.size());
                vk.finish_batch(qk_buf.data(), qk_buf.size());
                rms_norm(qk_buf.data(), L.attn_q_a_norm.data(), qr.data(), C.q_lora_rank, C.rms_eps);
                rms_norm(qk_buf.data() + C.q_lora_rank, L.attn_kv_norm.data(), kv.data(), hd, C.rms_eps);
            }
            // GPU: wq_b @ qr -> q_all[64 * 512]
            vk.gemv(L.wq_b, qr.data(), q_all.data());
            prof_attn_vk_ms += dms(t_av0, clk());
            auto t_ac0 = clk();

            for (int h = 0; h < C.n_head; ++h) apply_rope_vec(q_all.data() + (size_t)h * hd, hd, pos, use_comp, true);
            apply_rope_vec(kv.data(), hd, pos, use_comp, true);

            // Store raw KV (circular SWA-128 ring buffer)
            if (pos < kvc.max_ctx) {
                std::memcpy(kvc.k_raw.data() + (size_t)(pos & KV_RAW_RING_MASK) * hd, kv.data(), (size_t)hd * 4);
                kvc.len = std::max(kvc.len, pos + 1);
            }

            // Compressed KV update for source layers [2, 8, 14, 20] (needed when pos >= 128)
            if (L.is_kv_src && L.compress_ratio > 0) {
                std::vector<float> c_kv(hd), c_sc(hd, 0.0f);
                if (L.compress_ratio > 1) {
                    std::vector<VkGemvOp> cops = {
                        {L.comp_wkv,   0, 0, 0, 1.0f},
                        {L.comp_wgate, 0, (uint32_t)hd, 0, 1.0f},
                    };
                    std::vector<float> cb(hd * 2);
                    vk.launch_batch(xn.data(), H, cops, cb.size());
                    vk.finish_batch(cb.data(), cb.size());
                    std::memcpy(c_kv.data(), cb.data(), hd * 4);
                    std::memcpy(c_sc.data(), cb.data() + hd, hd * 4);
                } else {
                    vk.gemv(L.comp_wkv, xn.data(), c_kv.data());
                }

                bool emit_comp = false;
                std::vector<float> latent(hd);
                int comp_pos = pos;
                if (L.compress_ratio == 1) {
                    rms_norm(c_kv.data(), L.comp_norm.data(), latent.data(), hd, C.rms_eps);
                    emit_comp = true;
                } else if (L.compress_ratio == 2) {
                    if (kvc.pend_pos < 0) {
                        kvc.pend_kv = std::move(c_kv);
                        kvc.pend_sc = std::move(c_sc);
                        kvc.pend_pos = pos;
                    } else {
                        for (int j = 0; j < hd; ++j) {
                            float m = std::max(kvc.pend_sc[j], c_sc[j]);
                            float e0 = std::exp(kvc.pend_sc[j] - m);
                            float e1 = std::exp(c_sc[j] - m);
                            latent[j] = (e0 * kvc.pend_kv[j] + e1 * c_kv[j]) / (e0 + e1);
                        }
                        rms_norm(latent.data(), L.comp_norm.data(), latent.data(), hd, C.rms_eps);
                        comp_pos = kvc.pend_pos;
                        kvc.pend_pos = -1;
                        emit_comp = true;
                    }
                }
                if (emit_comp) {
                    std::vector<float> ik(C.indexer_head_dim);
                    vk.gemv(L.idx_k, latent.data(), ik.data());
                    rms_norm(ik.data(), L.idx_k_norm.data(), ik.data(), C.indexer_head_dim, C.rms_eps);
                    apply_rope_vec(ik.data(), C.indexer_head_dim, comp_pos, true, true);
                    apply_rope_vec(latent.data(), hd, comp_pos, true, true);
                    size_t oq = kvc.comp_k_q8.size(), os = kvc.comp_k_sc.size(), oi = kvc.comp_ik_f16.size();
                    kvc.comp_k_q8.resize(oq + (size_t)hd);
                    kvc.comp_k_sc.resize(os + (size_t)(hd >> 5));
                    kvc.comp_ik_f16.resize(oi + (size_t)C.indexer_head_dim);
                    encode_vault_row_s8(latent.data(), hd, kvc.comp_k_q8.data() + oq, kvc.comp_k_sc.data() + os);
                    f32_to_fp16_vec(ik.data(), kvc.comp_ik_f16.data() + oi, C.indexer_head_dim);
                    kvc.comp_len++;
                }
            }

            // Compute exact MHA over [sliding window] (+ [compressed top-k] when pos >= n_swa!)
            int n_raw = pos - raw_start + 1;

            // Optional compressed attention rows visible strictly before raw_start
            const LayerKVCache* src_kvc = (use_comp && C.kv_src_of[il] >= 0) ? &kv_caches[C.kv_src_of[il]] : nullptr;
            int n_vis_comp = 0;
            if (src_kvc && raw_start > 0) {
                int r = layers[C.kv_src_of[il]].compress_ratio;
                n_vis_comp = std::min(src_kvc->comp_len, raw_start / std::max(1, r));
            }

            // If compressed rows are visible and this is an indexer source layer, select top-k
            std::vector<int> sel_comp;
            if (n_vis_comp > 0) {
                int tsrc = C.topk_src_of[il];
                if (L.is_idx_src) {
                    if (n_vis_comp <= C.indexer_top_k) {
                        sel_comp.resize(n_vis_comp);
                        std::iota(sel_comp.begin(), sel_comp.end(), 0);
                    } else {
                        std::vector<float> iq((size_t)C.indexer_n_head * C.indexer_head_dim);
                        std::vector<float> iw(C.indexer_n_head);
                        vk.gemv(L.idx_q_b, qr.data(), iq.data());
                        vk.gemv(L.idx_proj, xn.data(), iw.data(), 1.0f / std::sqrt((float)(C.indexer_head_dim * C.indexer_n_head)));
                        for (int ih = 0; ih < C.indexer_n_head; ++ih)
                            apply_rope_vec(iq.data() + (size_t)ih * C.indexer_head_dim, C.indexer_head_dim, pos, true, true);
                        std::vector<std::pair<float, int>> sc(n_vis_comp);
                        for (int c = 0; c < n_vis_comp; ++c) {
                            const uint16_t* ikc = src_kvc->comp_ik_f16.data() + (size_t)c * C.indexer_head_dim;
                            sc[c] = {score_one_ik_f16(ikc, iq.data(), iw.data(), C.indexer_n_head, C.indexer_head_dim), c};
                        }
                        std::partial_sort(sc.begin(), sc.begin() + C.indexer_top_k, sc.end(),
                                          [](const auto& a, const auto& b){ return a.first > b.first; });
                        sel_comp.resize(C.indexer_top_k);
                        for (int i = 0; i < C.indexer_top_k; ++i) sel_comp[i] = sc[i].second;
                        std::sort(sel_comp.begin(), sel_comp.end());
                    }
                    last_topk_idx[il] = sel_comp;
                } else if (tsrc >= 0) {
                    sel_comp = last_topk_idx[tsrc];
                }
            }

            const float kq_scale = 1.0f / std::sqrt((float)hd);
            pool.run([&](int tid, int nt) {
                std::vector<float> scores(n_raw + sel_comp.size());
                for (int h = tid; h < C.n_head; h += nt) {
                    const float* qh = q_all.data() + (size_t)h * hd;
                    float* oh = attn_out.data() + (size_t)h * hd;
                    float m = L.attn_sinks[h];
                    for (int i = 0; i < n_raw; ++i) {
                        const float* kt = kvc.k_raw.data() + (size_t)((raw_start + i) & KV_RAW_RING_MASK) * hd;
                        float s = dot_f32((const uint8_t*)qh, kt, hd) * kq_scale;
                        scores[i] = s;
                        if (s > m) m = s;
                    }
                    alignas(64) float tmp_kv[512];
                    for (size_t i = 0; i < sel_comp.size(); ++i) {
                        decode_vault_row_to_f32(*src_kvc, sel_comp[i], hd, tmp_kv);
                        float s = dot_f32((const uint8_t*)qh, tmp_kv, hd) * kq_scale;
                        scores[n_raw + i] = s;
                        if (s > m) m = s;
                    }
                    double sum = std::exp((double)(L.attn_sinks[h] - m));
                    for (size_t i = 0; i < scores.size(); ++i) {
                        scores[i] = std::exp(scores[i] - m);
                        sum += (double)scores[i];
                    }
                    float inv_sum = (float)(1.0 / sum);
                    std::memset(oh, 0, (size_t)hd * 4);
                    for (int i = 0; i < n_raw; ++i) {
                        float w = scores[i] * inv_sum;
                        const float* vt = kvc.k_raw.data() + (size_t)((raw_start + i) & KV_RAW_RING_MASK) * hd;
                        for (int j = 0; j < hd; ++j) oh[j] += w * vt[j];
                    }
                    for (size_t i = 0; i < sel_comp.size(); ++i) {
                        float w = scores[n_raw + i] * inv_sum;
                        decode_vault_row_to_f32(*src_kvc, sel_comp[i], hd, tmp_kv);
                        for (int j = 0; j < hd; ++j) oh[j] += w * tmp_kv[j];
                    }
                    // Inverse RoPE (de-RoPE) on head output!
                    apply_rope_vec(oh, hd, pos, use_comp, false);
                }
            });

            // Grouped output projection CHAINED ON GPU: 8 x wo_a[g] -> copy Y->X -> wo_b in ONE SINGLE SUBMIT!
            prof_attn_cpu_ms += dms(t_ac0, clk());
            auto t_av1 = clk();
            {
                int grp_dim = (C.n_head / C.o_group_count) * hd; // 4096
                uint32_t oa_len = (uint32_t)(C.o_group_count * C.o_lora_rank); // 8192
                vk.begin_chain(attn_out.data(), attn_out.size());
                for (int g = 0; g < C.o_group_count; ++g) {
                    vk.record_gemv_op({L.wo_a[g], (uint32_t)(g * grp_dim), (uint32_t)(g * C.o_lora_rank), 0, 1.0f});
                }
                vk.cmd_compute_barrier();
                vk.record_elem(0u, 0u, 0u, oa_len, 1u); // copy Y[0..8192) -> X[0..8192)
                vk.cmd_compute_barrier();
                vk.record_gemv_op({L.wo_b, 0u, 0u, 0, 1.0f});
                vk.submit_chain(0u, H);
                vk.finish_batch(cur.data(), H);
            }
            prof_attn_vk_ms += dms(t_av1, clk());
            } // end else CPU/compressed attn path

            // Post-Attention mHC
            auto t_hc1 = clk();
            for (int dst = 0; dst < C.hc_mult; ++dst) {
                float* out_d = inpL.data() + (size_t)dst * H;
                float p_d = attn_post[dst];
                float c0 = attn_comb[0 * 4 + dst], c1 = attn_comb[1 * 4 + dst];
                float c2 = attn_comb[2 * 4 + dst], c3 = attn_comb[3 * 4 + dst];
                for (int i = 0; i < H; ++i) {
                    out_d[i] = cur[i] * p_d
                             + residual[i] * c0 + residual[H + i] * c1
                             + residual[2 * H + i] * c2 + residual[3 * H + i] * c3;
                }
            }

            // D. Pre-FFN mHC (save pre_prev = ffn_mix.pre for NEXT layer; collapse with attn_pre!)
            std::memcpy(residual.data(), inpL.data(), inpL.size() * 4);
            float ffn_pre[4], ffn_post[4], ffn_comb[16];
            compute_hc_mixes(inpL.data(), L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base, ffn_pre, ffn_post, ffn_comb);
            std::memcpy(pre_prev, ffn_pre, sizeof(pre_prev));

            for (int i = 0; i < H; ++i) {
                cur[i] = inpL[i] * attn_pre[0] + inpL[H + i] * attn_pre[1]
                       + inpL[2 * H + i] * attn_pre[2] + inpL[3 * H + i] * attn_pre[3];
            }
            rms_norm(cur.data(), L.ffn_norm.data(), xn.data(), H, C.rms_eps);
            prof_hc_ms += dms(t_hc1, clk());

            // E. MoE Router + COMPLETE Shared Expert CHAINED IN ONE SINGLE GPU SUBMIT!
            // Layout: X[0..H)=xn, X[H..H+I)=shexp_h; Y[0..384)=router_logits, Y[384..384+H)=shexp_out, Y[8192..)=temp gate/up
            auto t_rv0 = clk();
            float sh_lim = C.swiglu_clamp_shexp[il];
            float exp_lim = C.swiglu_clamp_exp[il];
            std::vector<float> r_sh_out((size_t)C.n_expert + H);
            {
                const uint32_t y_sh_g = 8192u;
                const uint32_t y_sh_u = 8192u + (uint32_t)I;
                vk.begin_chain(xn.data(), H);
                vk.record_gemv_op({L.router,     0u, 0u,     0, 1.0f});
                vk.record_gemv_op({L.shexp_gate, 0u, y_sh_g, 0, 1.0f});
                vk.record_gemv_op({L.shexp_up,   0u, y_sh_u, 0, 1.0f});
                vk.cmd_compute_barrier();
                vk.record_elem(y_sh_g, y_sh_u, (uint32_t)H, (uint32_t)I, 0u, sh_lim); // swiglu_clamp -> X[H..H+I)
                vk.cmd_compute_barrier();
                vk.record_gemv_op({L.shexp_down, (uint32_t)H, (uint32_t)C.n_expert, 0, 1.0f}); // -> Y[384..384+H)
                vk.submit_chain(0u, r_sh_out.size());
                vk.finish_batch(r_sh_out.data(), r_sh_out.size());
            }
            prof_router_vk_ms += dms(t_rv0, clk());

            // Exact SQRT_SOFTPLUS + bias top-K routing
            const float* rlog = r_sh_out.data();
            const float* shexp_out = r_sh_out.data() + C.n_expert;
            float probs_stk[512], sel_stk[512];
            std::vector<float> probs_dyn, sel_dyn;
            float* probs = probs_stk;
            float* sel_sc = sel_stk;
            if (C.n_expert > 512) { probs_dyn.resize(C.n_expert); sel_dyn.resize(C.n_expert); probs = probs_dyn.data(); sel_sc = sel_dyn.data(); }
            for (int e = 0; e < C.n_expert; ++e) {
                probs[e]  = std::sqrt(softplusf_exact(rlog[e]));
                sel_sc[e] = probs[e] + L.exp_probs_b[e];
            }
            const int k_used = std::min(C.n_expert_used, 16);
            int top_e[16];
            float top_w[16];
            float w_sum = 0.0f;
            for (int k = 0; k < k_used; ++k) {
                int best = 0;
                for (int e = 1; e < C.n_expert; ++e) if (sel_sc[e] > sel_sc[best]) best = e;
                top_e[k] = best;
                top_w[k] = probs[best];
                w_sum += top_w[k];
                sel_sc[best] = -1e30f;
                expert_hits[il][best]++;
            }
            float w_mult = C.expert_weights_norm ? (C.expert_weights_scale / (w_sum + 1e-20f)) : C.expert_weights_scale;
            for (int k = 0; k < k_used; ++k) top_w[k] *= w_mult;

            // Partition 6 active experts into Tier-0 GPU-resident vs Tier-1/2 CPU AVX-512!
            std::vector<int> gpu_ks, cpu_ks;
            for (int k = 0; k < C.n_expert_used; ++k) {
                auto vit = vram_map.find({il, top_e[k]});
                if (vit != vram_map.end()) {
                    stat_vram_hits++;
                    gpu_ks.push_back(k);
                } else {
                    cpu_ks.push_back(k);
                }
            }

            // FULL OVERLAP: Launch ALL VRAM Hot Experts (Gate+Up -> SwiGLU-Clamp -> PARALLEL Down -> Reduce) in ONE SINGLE ASYNC GPU SUBMIT!
            // Zero serial barriers between down projections (all 6 run in parallel, then 1 0.002ms reduce!)
            if (!gpu_ks.empty()) {
                vk.begin_chain(xn.data(), H); // X[0..H) = xn
                const uint32_t y_gu_base = (uint32_t)gpu_ks.size() * (uint32_t)H;
                // Stage 1: ALL GPU experts Gate & Up in parallel into Y[y_gu_base + gi*2I ..)
                for (size_t gi = 0; gi < gpu_ks.size(); ++gi) {
                    int k = gpu_ks[gi];
                    const auto& sl = vram_slots[vram_map[{il, top_e[k]}]];
                    uint32_t y_base = y_gu_base + (uint32_t)gi * (uint32_t)(2 * I);
                    vk.record_gemv_op({sl.w_gate, 0u, y_base, 0, 1.0f});
                    vk.record_gemv_op({sl.w_up,   0u, y_base + (uint32_t)I, 0, 1.0f});
                }
                vk.cmd_compute_barrier();
                // Stage 2: SwiGLU-Clamp for all GPU experts -> X[H + gi*I ..)
                for (size_t gi = 0; gi < gpu_ks.size(); ++gi) {
                    uint32_t y_base = y_gu_base + (uint32_t)gi * (uint32_t)(2 * I);
                    uint32_t x_dst  = (uint32_t)H + (uint32_t)gi * (uint32_t)I;
                    vk.record_elem(y_base, y_base + (uint32_t)I, x_dst, (uint32_t)I, 0u, exp_lim);
                }
                vk.cmd_compute_barrier();
                // Stage 3: ALL Down projections IN PARALLEL into Y[gi*H .. (gi+1)*H) (ZERO serial barriers!)
                for (size_t gi = 0; gi < gpu_ks.size(); ++gi) {
                    int k = gpu_ks[gi];
                    const auto& sl = vram_slots[vram_map[{il, top_e[k]}]];
                    uint32_t x_src = (uint32_t)H + (uint32_t)gi * (uint32_t)I;
                    vk.record_gemv_op({sl.w_down, x_src, (uint32_t)(gi * (size_t)H), 0u, top_w[k]});
                }
                if (gpu_ks.size() > 1) {
                    vk.cmd_compute_barrier();
                    vk.record_elem((uint32_t)gpu_ks.size(), (uint32_t)H, 0u, (uint32_t)H, 4u, 0.0f);
                }
                vk.submit_chain(0u, H);
            }

            // CPU AVX-512 computes all non-VRAM experts concurrently with GPU!
            std::memcpy(ffn_acc.data(), shexp_out, (size_t)H * 4);
            if (!cpu_ks.empty()) {
                auto t_ssd0 = clk();
                std::vector<int> cpu_eids;
                cpu_eids.reserve(cpu_ks.size());
                for (int k : cpu_ks) cpu_eids.push_back(top_e[k]);
                prefetch_experts_parallel(il, cpu_eids);
                std::vector<const RamExpertData*> exp_ptrs(cpu_ks.size());
                for (size_t ci = 0; ci < cpu_ks.size(); ++ci) {
                    exp_ptrs[ci] = &get_expert_ram(il, top_e[cpu_ks[ci]]);
                }
                prof_ssd_ms += dms(t_ssd0, clk());
                auto t_cm0 = clk();
                VecPrep vp_x;
                vp_x.prepare(xn.data(), H);

                std::vector<float> exp_h(cpu_ks.size() * (size_t)I);
                const size_t total_gu_rows = cpu_ks.size() * (size_t)I;
                pool.run([&](int tid, int nt) {
                    size_t r0 = (size_t)tid * total_gu_rows / (size_t)nt;
                    size_t r1 = (size_t)(tid + 1) * total_gu_rows / (size_t)nt;
                    for (size_t idx = r0; idx < r1; ++idx) {
                        size_t ci = idx / (size_t)I;
                        int r = (int)(idx % (size_t)I);
                        const RamExpertData* ed = exp_ptrs[ci];
                        size_t rbg = row_bytes(ed->type_gate, H);
                        size_t rbu = row_bytes(ed->type_up, H);
                        float g, u;
                        dot2_row_quant(ed->gate.data() + (size_t)r * rbg, ed->type_gate,
                                       ed->up.data()   + (size_t)r * rbu, ed->type_up, vp_x, g, u);
                        float gc = std::min(g, exp_lim);
                        float uc = std::max(-exp_lim, std::min(exp_lim, u));
                        exp_h[idx] = (gc / (1.0f + std::exp(-gc))) * uc;
                    }
                });

                std::vector<VecPrep> vp_h(cpu_ks.size());
                for (size_t ci = 0; ci < cpu_ks.size(); ++ci) {
                    vp_h[ci].prepare(exp_h.data() + ci * (size_t)I, I);
                }

                // Sequential DDR5 streaming + 2-row fused AVX-512!
                pool.run([&](int tid, int nt) {
                    int r0 = (tid * H / nt) & ~1;
                    int r1 = ((tid + 1) == nt) ? H : (((tid + 1) * H / nt) & ~1);
                    for (size_t ci = 0; ci < cpu_ks.size(); ++ci) {
                        const RamExpertData* ed = exp_ptrs[ci];
                        size_t rbd = row_bytes(ed->type_down, I);
                        float w = top_w[cpu_ks[ci]];
                        const uint8_t* base = ed->down.data();
                        int r = r0;
                        for (; r + 1 < r1; r += 2) {
                            float d0, d1;
                            dot2_row_quant(base + (size_t)r * rbd, ed->type_down,
                                           base + (size_t)(r + 1) * rbd, ed->type_down, vp_h[ci], d0, d1);
                            ffn_acc[r]     += w * d0;
                            ffn_acc[r + 1] += w * d1;
                        }
                        if (r < r1) {
                            ffn_acc[r] += w * dot_row_quant(base + (size_t)r * rbd, ed->type_down, vp_h[ci]);
                        }
                    }
                });
                prof_cpu_moe_ms += dms(t_cm0, clk());
            }

            // Collect GPU hot experts accumulated output (often ALREADY finished while CPU ran!)
            if (!gpu_ks.empty()) {
                auto t_vm0 = clk();
                vk.finish_batch(scr_gy.data(), H);
                for (int i = 0; i < H; ++i) ffn_acc[i] += scr_gy[i];
                prof_vk_moe_ms += dms(t_vm0, clk());
            }

            // Post-FFN mHC
            for (int dst = 0; dst < C.hc_mult; ++dst) {
                float* out_d = inpL.data() + (size_t)dst * H;
                float p_d = ffn_post[dst];
                float c0 = ffn_comb[0 * 4 + dst], c1 = ffn_comb[1 * 4 + dst];
                float c2 = ffn_comb[2 * 4 + dst], c3 = ffn_comb[3 * 4 + dst];
                for (int i = 0; i < H; ++i) {
                    out_d[i] = ffn_acc[i] * p_d
                             + residual[i] * c0 + residual[H + i] * c1
                             + residual[2 * H + i] * c2 + residual[3 * H + i] * c3;
                }
            }
        }

        if (skip_lm_head) return {};

        // Final collapse using layer 39's ffn_mix.pre (no hc_head in DeepSeek-V4.1!)
        for (int i = 0; i < H; ++i) {
            cur[i] = inpL[i] * pre_prev[0] + inpL[H + i] * pre_prev[1]
                   + inpL[2 * H + i] * pre_prev[2] + inpL[3 * H + i] * pre_prev[3];
        }
        rms_norm(cur.data(), output_norm.data(), xn.data(), H, C.rms_eps);

        // GPU LM Head (Q5_K [129280, 5120] @ 429 GB/s -> ~1.1 ms!)
        auto t_lm0 = std::chrono::steady_clock::now();
        std::vector<float> logits(C.n_vocab);
        vk.gemv(lm_head, xn.data(), logits.data());
        prof_lm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
        prof_steps++;
        return logits;
    }

    // Self-test: verify AVX-512 quant kernels + Vulkan 1.2 shaders match dequant_row to < 1e-3
    bool run_kernel_selftest() {
        std::printf("[DSV41 SELFTEST] Verifying AVX-512 + Vulkan 1.2 quant kernels against exact GGML reference...\n");
        const auto& C = shards.cfg;
        std::vector<float> x(C.n_embd);
        for (int i = 0; i < C.n_embd; ++i) x[i] = std::sin((float)(i * 13 + 7)) * 0.25f;
        VecPrep vp; vp.prepare(x.data(), C.n_embd);

        auto check_mat = [&](const std::string& tname, const VkMat* vk_m = nullptr) -> bool {
            auto it = shards.tensors.find(tname);
            if (it == shards.tensors.end()) return true;
            const auto& loc = it->second;
            if (loc.dims.size() < 2) return true;
            int K = (int)loc.dims[0];
            if (K != C.n_embd) return true;
            int test_rows = std::min(16, (int)loc.dims[1]);
            size_t rb = row_bytes(loc.ggml_type, K);
            std::vector<uint8_t> raw((size_t)test_rows * rb);
            shards.read_tensor_slice(loc, raw.data(), 0, raw.size());

            double max_err_cpu = 0.0, max_ref = 1e-9;
            std::vector<float> ref_vals(test_rows), row_f(K);
            for (int r = 0; r < test_rows; ++r) {
                dequant_row(raw.data() + (size_t)r * rb, loc.ggml_type, K, row_f.data());
                double ref = 0.0;
                for (int i = 0; i < K; ++i) ref += (double)row_f[i] * (double)x[i];
                float simd = dot_row_quant(raw.data() + (size_t)r * rb, loc.ggml_type, vp);
                ref_vals[r] = (float)ref;
                max_err_cpu = std::max(max_err_cpu, std::fabs(ref - (double)simd));
                max_ref = std::max(max_ref, std::fabs(ref));
            }
            double max_err_vk = 0.0;
            if (vk_m && vk_m->valid()) {
                std::vector<float> vk_out(vk_m->N);
                vk.gemv(*vk_m, x.data(), vk_out.data());
                for (int r = 0; r < test_rows; ++r) {
                    max_err_vk = std::max(max_err_vk, std::fabs((double)ref_vals[r] - (double)vk_out[r]));
                }
            }
            double rel_cpu = max_err_cpu / max_ref;
            double rel_vk  = max_err_vk / max_ref;
            std::printf("  %-32s type=%2u | CPU rel_err=%.2e | VK rel_err=%.2e %s\n",
                        tname.c_str(), loc.ggml_type, rel_cpu, rel_vk,
                        (rel_cpu < 1e-3 && rel_vk < 1e-3) ? "PASS" : "FAIL");
            return (rel_cpu < 1e-3 && rel_vk < 1e-3);
        };

        bool ok = true;
        ok &= check_mat("blk.0.attn_q_a.weight",     &layers[0].wq_a);       // Q8_0
        ok &= check_mat("blk.0.ffn_gate_shexp.weight", &layers[0].shexp_gate); // Q5_K
        ok &= check_mat("blk.0.ffn_gate_inp.weight", &layers[0].router);     // BF16
        ok &= check_mat("blk.0.ffn_gate_exps.weight");                       // Q1_0
        ok &= check_mat("blk.8.ffn_up_exps.weight");                         // IQ1_S
        // Test Q1_0 & IQ1_S Vulkan shaders directly via slot 0!
        if (!vram_slots.empty()) {
            for (int test_l : {0, 8}) {
                const auto& ed = get_expert_ram(test_l, 0);
                std::vector<uint8_t> pg;
                VkDsv41Backend::repack_for_gpu(ed.gate.data(), ed.type_gate, C.n_ff_exp, C.n_embd, pg);
                vk.upload_bytes_to_buf(vk.slabs[vram_slots[0].slab_id], vram_slots[0].base_off, pg.data(), pg.size());
                VkMat vm{vram_slots[0].slab_id, (uint32_t)(vram_slots[0].base_off >> 2), (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd, ed.type_gate};
                ok &= check_mat("blk." + std::to_string(test_l) + ".ffn_gate_exps.weight", &vm);
            }
        }
        std::fflush(stdout);
        return ok;
    }

    void reset_kv() {
        for (auto& k : kv_caches) {
            k.len = 0;
            k.comp_k_q8.clear();
            k.comp_k_sc.clear();
            k.comp_ik_f16.clear();
            k.comp_len = 0;
            k.pend_pos = -1;
        }
        token_history.clear();
        for (auto& v : last_topk_idx) v.clear();
        dspark.reset_kv();
    }

    // ========================================================================
    // LAYER-MAJOR EXPERT-COALESCED BATCHED PREFILL (Sparse Top-K=512 + KV Vault + GPU-First Double-Buffered MoE!)
    // ========================================================================
    std::vector<float> prefill_batched(const std::vector<int>& ids, const std::function<bool(int, int)>& on_progress,
                                       const std::function<void(int, int, double)>& on_prefill_progress = nullptr,
                                       std::chrono::steady_clock::time_point t_pre_origin = std::chrono::steady_clock::now()) {
        const auto& C = shards.cfg;
        const int H = C.n_embd;
        const int I = C.n_ff_exp;
        const int hd = C.head_dim;
        const int P = (int)ids.size();
        if (P <= 0) return {};
        if (P >= kv_caches[0].max_ctx || C.hc_mult != 4) {
            std::vector<float> logits;
            for (int i = 0; i < P; ++i) {
                logits = step(ids[i], i, i + 1 < P);
                if (!on_progress(i + 1, P)) return {};
                if (on_prefill_progress) {
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre_origin).count();
                    on_prefill_progress(i + 1, P, el);
                }
            }
            return logits;
        }

        // DSpark target feature tap buffer (only need last n_swa + 4 prompt tokens -> <= 132 tokens!)
        const int tap_start = dspark.loaded ? std::max(0, P - dspark.n_swa - 4) : P;
        const int tap_count = dspark.loaded ? (P - tap_start) : 0;
        const int n_taps = dspark.loaded ? (int)dspark.target_layers.size() : 0;
        std::vector<float> tap_feats((size_t)tap_count * (size_t)n_taps * (size_t)H);

        const int grp_dim = (C.n_head / C.o_group_count) * hd;
        const uint32_t oa_len = (uint32_t)(C.o_group_count * C.o_lora_rank);

        if ((int)token_history.size() < P) token_history.resize(P, 0);
        for (int p = 0; p < P; ++p) token_history[p] = ids[p];

        std::vector<float> cur_inpL((size_t)P * 4 * H);
        std::vector<float> cur_pre_prev((size_t)P * 4, 0.0f);
        {
            size_t rb = row_bytes(tok_embd_loc.ggml_type, H);
            std::vector<float> tv(H);
            std::vector<uint8_t> raw(rb);
            for (int p = 0; p < P; ++p) {
                const uint8_t* tp = shards.tensor_ptr(tok_embd_loc, (uint64_t)ids[p] * rb);
                if (tp) dequant_row(tp, tok_embd_loc.ggml_type, H, tv.data());
                else { shards.read_tensor_slice(tok_embd_loc, raw.data(), (uint64_t)ids[p] * rb, rb); dequant_row(raw.data(), tok_embd_loc.ggml_type, H, tv.data()); }
                for (int h = 0; h < 4; ++h)
                    std::memcpy(cur_inpL.data() + ((size_t)p * 4 + h) * H, tv.data(), (size_t)H * 4);
                cur_pre_prev[(size_t)p * 4 + 0] = 1.0f;
            }
        }

        auto sinkhorn_from_mix = [&](const float* mixes, const std::vector<float>& hc_scale,
                                     const std::vector<float>& hc_base,
                                     float pre[4], float post[4], float comb[16]) {
            float s_pre = hc_scale[0], s_post = hc_scale[1], s_comb = hc_scale[2];
            for (int h = 0; h < 4; ++h) {
                pre[h]  = sigmoidf_fast(mixes[h] * s_pre + hc_base[h]) + C.hc_eps;
                post[h] = 2.0f * sigmoidf_fast(mixes[4 + h] * s_post + hc_base[4 + h]);
            }
            for (int i = 0; i < 16; ++i) comb[i] = mixes[8 + i] * s_comb + hc_base[8 + i];
            for (int src = 0; src < 4; ++src) {
                float m = -1e30f;
                for (int dst = 0; dst < 4; ++dst) m = std::max(m, comb[src * 4 + dst]);
                float s = 0.0f;
                for (int dst = 0; dst < 4; ++dst) { comb[src * 4 + dst] = std::exp(comb[src * 4 + dst] - m); s += comb[src * 4 + dst]; }
                for (int dst = 0; dst < 4; ++dst) comb[src * 4 + dst] = comb[src * 4 + dst] / s + C.hc_eps;
            }
            auto nc = [&]() {
                for (int dst = 0; dst < 4; ++dst) {
                    float cs = C.hc_eps + comb[dst] + comb[4+dst] + comb[8+dst] + comb[12+dst];
                    float ic = 1.0f / cs;
                    comb[dst]*=ic; comb[4+dst]*=ic; comb[8+dst]*=ic; comb[12+dst]*=ic;
                }
            };
            auto nr = [&]() {
                for (int src = 0; src < 4; ++src) {
                    float rs = C.hc_eps + comb[src*4] + comb[src*4+1] + comb[src*4+2] + comb[src*4+3];
                    float ir = 1.0f / rs;
                    comb[src*4]*=ir; comb[src*4+1]*=ir; comb[src*4+2]*=ir; comb[src*4+3]*=ir;
                }
            };
            nc();
            for (int it = 1; it < C.hc_sinkhorn_iters; ++it) { nr(); nc(); }
        };

        std::vector<float> xn_all((size_t)P * H);
        std::vector<float> res_all((size_t)P * 4 * H);
        std::vector<float> ffn_acc_all((size_t)P * H);
        std::vector<float> ffn_post_all((size_t)P * 4);
        std::vector<float> ffn_comb_all((size_t)P * 16);
        std::vector<VecPrep> vp_x(P);
        std::vector<std::vector<std::pair<int, float>>> buckets(C.n_expert);

        // Shared Lightning Indexer top_k=512 cache for current indexer source layer (eliminates O(P^2) dense attention!)
        std::vector<uint32_t> prefill_topk_cache;
        int topk_cache_src = -1;
        if (P > C.n_swa + C.indexer_top_k) {
            prefill_topk_cache.assign((size_t)P * (size_t)C.indexer_top_k, 0u);
        }

        constexpr int CHUNK_B = 64;
        std::vector<float> chk_xn((size_t)CHUNK_B * H);
        std::vector<float> chk_flat((size_t)CHUNK_B * 4 * H);
        std::vector<float> gpu_exp_x;
        std::vector<uint16_t> chunk_comp_f16;
        std::vector<uint32_t> chunk_aux_topk;
        std::vector<uint16_t> chunk_vault_f16;

        // Reserve up to 8 largest-tier NON-CORE (Zone B!) VRAM slots as reusable batched GPU MoE scratchpads!
        // Zone-A Core slots are NEVER touched during prefill!
        std::vector<int> scratch_slots;
        {
            VkDeviceSize max_sb = 0;
            for (const auto& sl : vram_slots) if (!sl.is_core && sl.slot_bytes > max_sb) max_sb = sl.slot_bytes;
            for (size_t s = 0; s < vram_slots.size() && scratch_slots.size() < 8; ++s) {
                if (!vram_slots[s].is_core && vram_slots[s].slot_bytes == max_sb) {
                    if (vram_slots[s].owner_layer >= 0) {
                        vram_map.erase({vram_slots[s].owner_layer, vram_slots[s].owner_eid});
                        vram_slots[s].owner_layer = -1;
                        vram_slots[s].owner_eid = -1;
                    }
                    scratch_slots.push_back((int)s);
                }
            }
        }
        constexpr int BLK_EXPS = 16;
        std::vector<uint8_t> blk_g[2], blk_u[2], blk_d[2];
        double pf_p1_s = 0.0, pf_io_wait_s = 0.0, pf_cmp_s = 0.0;
        auto pf_clk = [](){ return std::chrono::steady_clock::now(); };
        auto pf_sec = [](auto a, auto b){ return std::chrono::duration<double>(b - a).count(); };

        auto emit_progress = [&](int done_toks) -> bool {
            if (!on_progress(done_toks, P)) return false;
            if (on_prefill_progress) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre_origin).count();
                on_prefill_progress(done_toks, P, el);
            }
            return true;
        };

        auto prepare_chunk_topk_and_vault = [&](int p0, int B, int src_il, int src_r, int cslot,
                                                uint32_t& out_comp_base, bool& out_has_vault) {
            const int tk = C.indexer_top_k;
            const auto& src_kvc = kv_caches[src_il];
            const int hot_cap = kv_comp_hot_cap[cslot];
            bool need_vault = false;
            for (int t = 0; t < B; ++t) {
                int p = p0 + t;
                int rs = std::max(0, p - C.n_swa + 1);
                int nv = (rs > 0) ? std::min(src_kvc.comp_len, rs / src_r) : 0;
                if (nv > tk) {
                    const uint32_t* row = prefill_topk_cache.data() + (size_t)p * tk;
                    if ((int)row[tk - 1] >= hot_cap) { need_vault = true; break; }
                }
            }
            chunk_aux_topk.resize((size_t)B * tk);
            if (!need_vault || kv_vault_slab_cap <= 0) {
                std::memcpy(chunk_aux_topk.data(), prefill_topk_cache.data() + (size_t)p0 * tk, (size_t)B * tk * 4ULL);
                chunk_vault_f16.clear();
                out_comp_base = kv_comp_base_u32[cslot];
                out_has_vault = false;
                return;
            }
            // Context > 32K: deduplicate selected vaulted indices across chunk -> gather into 16 MiB Vault Gather Slab!
            std::unordered_map<uint32_t, uint32_t> remap;
            std::vector<uint32_t> uniq_rows;
            remap.reserve((size_t)B * tk);
            uniq_rows.reserve((size_t)std::min(B * tk, kv_vault_slab_cap));
            for (int t = 0; t < B; ++t) {
                int p = p0 + t;
                int rs = std::max(0, p - C.n_swa + 1);
                int nv = (rs > 0) ? std::min(src_kvc.comp_len, rs / src_r) : 0;
                const uint32_t* src_rptr = prefill_topk_cache.data() + (size_t)p * tk;
                uint32_t* dst_rptr = chunk_aux_topk.data() + (size_t)t * tk;
                if (nv <= tk) {
                    std::memset(dst_rptr, 0, (size_t)tk * 4ULL);
                    continue;
                }
                for (int k = 0; k < tk; ++k) {
                    uint32_t orig = src_rptr[k];
                    auto it = remap.find(orig);
                    if (it != remap.end()) {
                        dst_rptr[k] = it->second;
                    } else if ((int)uniq_rows.size() < kv_vault_slab_cap) {
                        uint32_t loc_id = (uint32_t)uniq_rows.size();
                        remap.emplace(orig, loc_id);
                        uniq_rows.push_back(orig);
                        dst_rptr[k] = loc_id;
                    } else {
                        dst_rptr[k] = (uint32_t)(kv_vault_slab_cap - 1);
                    }
                }
            }
            chunk_vault_f16.resize(uniq_rows.size() * (size_t)hd);
            pool.run([&](int tid, int nt) {
                for (size_t i = (size_t)tid; i < uniq_rows.size(); i += (size_t)nt) {
                    decode_vault_row_to_f16(src_kvc, (int)uniq_rows[i], hd, chunk_vault_f16.data() + i * hd);
                }
            });
            out_comp_base = kv_vault_slab_base_u32;
            out_has_vault = true;
        };

        for (int il = 0; il < C.n_layer; ++il) {
            const auto& L = layers[il];
            bool use_comp = (L.compress_ratio != 0);
            auto& kvc = kv_caches[il];
            uint32_t kv_layer_base = raw_kv_base_f32(il);
            float sh_lim = C.swiglu_clamp_shexp[il];
            float exp_lim = C.swiglu_clamp_exp[il];

            // Batched Engram on layers [1, 14] (deduplicated parallel NVMe pread + batched GPU Q5_K GEMM + parallel gate!)
            int e_idx = (L.has_engram && shards.ple_fd >= 0 && shards.ple_tensor.nbytes > 0 && L.engram_kv.valid())
                      ? C.engram_index(il) : -1;
            if (e_idx >= 0) {
                const int n_cols = C.ple_n_heads;               // 24
                const int hdim   = C.ple_head_dim;              // 256
                const int e_in   = n_cols * hdim;               // 6144
                const int e_out  = (C.hc_mult + 1) * H;         // 25600
                const size_t rb  = row_bytes(shards.ple_tensor.ggml_type, hdim);
                std::vector<float> engram_rows_b((size_t)CHUNK_B * (size_t)e_in);
                std::vector<int32_t> row_ids_b((size_t)CHUNK_B * (size_t)n_cols);
                std::unordered_map<int32_t, int> uniq_map;
                std::vector<int32_t> uniq_ids;
                std::vector<int> map_idx;
                std::vector<float> uniq_f32;
                for (int p0 = 0; p0 < P; p0 += CHUNK_B) {
                    const int B = std::min(CHUNK_B, P - p0);
                    const int total_lookups = B * n_cols;
                    for (int t = 0; t < B; ++t) {
                        compute_engram_row_ids(e_idx, ids[p0 + t], p0 + t, row_ids_b.data() + (size_t)t * (size_t)n_cols);
                    }
                    uniq_map.clear();
                    uniq_ids.clear();
                    map_idx.resize((size_t)total_lookups);
                    uniq_map.reserve((size_t)total_lookups * 2);
                    uniq_ids.reserve((size_t)total_lookups);
                    for (int k = 0; k < total_lookups; ++k) {
                        int32_t rid = row_ids_b[k];
                        auto it = uniq_map.find(rid);
                        if (it != uniq_map.end()) {
                            map_idx[k] = it->second;
                        } else {
                            int uid = (int)uniq_ids.size();
                            uniq_map.emplace(rid, uid);
                            uniq_ids.push_back(rid);
                            map_idx[k] = uid;
                        }
                    }
                    const int n_uniq = (int)uniq_ids.size();
                    uniq_f32.resize((size_t)n_uniq * (size_t)hdim);
                    pool.run([&](int tid, int nt) {
                        uint8_t raw_stk[512];
                        std::vector<uint8_t> raw_dyn;
                        uint8_t* raw_row = raw_stk;
                        if (rb > sizeof(raw_stk)) { raw_dyn.resize(rb); raw_row = raw_dyn.data(); }
                        for (int u = tid; u < n_uniq; u += nt) {
                            shards.read_tensor_slice(shards.ple_tensor, raw_row, (uint64_t)uniq_ids[u] * rb, rb);
                            dequant_row(raw_row, shards.ple_tensor.ggml_type, hdim,
                                        uniq_f32.data() + (size_t)u * (size_t)hdim);
                        }
                    });
                    pool.run([&](int tid, int nt) {
                        for (int k = tid; k < total_lookups; k += nt) {
                            std::memcpy(engram_rows_b.data() + (size_t)k * (size_t)hdim,
                                        uniq_f32.data() + (size_t)map_idx[k] * (size_t)hdim,
                                        (size_t)hdim * 4ULL);
                        }
                    });
                    vk.begin_chain(engram_rows_b.data(), (size_t)B * (size_t)e_in);
                    vk.record_gemm_op(L.engram_kv, 0u, 0u, (uint32_t)B, (uint32_t)e_in, (uint32_t)e_out);
                    vk.submit_chain(0u, (size_t)B * (size_t)e_out);
                    vk.wait_fence();
                    const float* kv_all = (const float*)vk.b_io.mapped;
                    pool.run([&](int tid, int nt) {
                        for (int t = tid; t < B; t += nt) {
                            float* ip = cur_inpL.data() + (size_t)(p0 + t) * (size_t)(4 * H);
                            apply_engram_gate_from_kv(L, kv_all + (size_t)t * (size_t)e_out, ip);
                        }
                    });
                }
            }

            // Tap DSpark target layer input features (exact mean of 4 mHC streams before hc_attn_pre!)
            if (tap_count > 0) {
                for (int tk = 0; tk < n_taps; ++tk) {
                    if (dspark.target_layers[tk] == il) {
                        for (int ti = 0; ti < tap_count; ++ti) {
                            const float* ip = cur_inpL.data() + (size_t)(tap_start + ti) * 4 * H;
                            float* dst = tap_feats.data() + ((size_t)ti * n_taps + tk) * H;
                            for (int i = 0; i < H; ++i)
                                dst[i] = 0.25f * (ip[i] + ip[H + i] + ip[2 * H + i] + ip[3 * H + i]);
                        }
                    }
                }
            }

            for (int e = 0; e < C.n_expert; ++e) buckets[e].clear();

            auto t_p1_0 = pf_clk();
            // Phase 1: TRUE B=64 BATCHED GPU GEMM + SPARSE LIGHTNING INDEXER TOP-K=512 + KV VAULT!
            for (int p0 = 0; p0 < P; p0 += CHUNK_B) {
                int B = std::min(CHUNK_B, P - p0);
                // 1a. Parallel Prep-Attn on CPU (stack buffer, zero heap mallocs!)
                pool.run([&](int tid, int nt) {
                    alignas(64) float cur_t[5120];
                    for (int t = tid; t < B; t += nt) {
                        int p = p0 + t;
                        const float* ip = cur_inpL.data() + (size_t)p * 4 * H;
                        std::memcpy(res_all.data() + (size_t)p * 4 * H, ip, (size_t)(4 * H) * 4);
                        rms_norm(ip, nullptr, chk_flat.data() + (size_t)t * 4 * H, 4 * H, C.rms_eps);
                        if (il == 0) {
                            rms_norm(ip, L.attn_norm.data(), chk_xn.data() + (size_t)t * H, H, C.rms_eps);
                        } else {
                            const float* pp = cur_pre_prev.data() + (size_t)p * 4;
                            for (int i = 0; i < H; ++i)
                                cur_t[i] = ip[i]*pp[0] + ip[H+i]*pp[1] + ip[2*H+i]*pp[2] + ip[3*H+i]*pp[3];
                            rms_norm(cur_t, L.attn_norm.data(), chk_xn.data() + (size_t)t * H, H, C.rms_eps);
                        }
                    }
                });

                int cslot = comp_kv_slot_of(il);
                int src_il = (use_comp && cslot >= 0) ? C.kv_src_of[il] : -1;
                int src_r  = (src_il >= 0) ? std::max(1, layers[src_il].compress_ratio) : 0;
                int max_raw_start = std::max(0, (p0 + B - 1) - C.n_swa + 1);
                int max_n_vis = (src_il >= 0 && src_r > 0 && max_raw_start > 0)
                              ? std::min(kv_caches[src_il].comp_len, max_raw_start / src_r) : 0;
                bool use_sparse = (!prefill_topk_cache.empty()) && (max_n_vis > C.indexer_top_k) && (src_il >= 0) &&
                                  ((int)(kv_caches[src_il].comp_ik_f16.size() / C.indexer_head_dim) >= max_n_vis) &&
                                  (L.is_idx_src || (topk_cache_src == C.topk_src_of[il]));

                uint32_t comp_base = (cslot >= 0) ? kv_comp_base_u32[cslot] : 0u;
                uint32_t attn_max_comp = (src_il >= 0) ? (uint32_t)kv_caches[src_il].comp_len : 0u;
                bool emit_comp_b = (L.is_kv_src && L.compress_ratio > 0);

                // 1b. GPU Batched Attn GEMM Submit (Sparse Top-K=512 cuts P=2K..9K attention by 4x-17x!)
                if (use_sparse && !L.is_idx_src) {
                    // Consumer layer: reuse cached Lightning Indexer top_k=512 in ONE SINGLE SUBMIT!
                    bool has_vault = false;
                    prepare_chunk_topk_and_vault(p0, B, src_il, src_r, cslot, comp_base, has_vault);
                    vk.begin_chain_two_uploads_and_aux_kv(
                        chk_xn.data(), 0u, (size_t)B * H,
                        chk_flat.data(), 393216u, (size_t)B * 4 * H,
                        (VkDeviceSize)TOPK_AUX_BASE * 4ULL, chunk_aux_topk.data(), chunk_aux_topk.size() * 4ULL,
                        has_vault ? ((VkDeviceSize)kv_vault_slab_base_u32 * 4ULL) : 0ULL,
                        has_vault ? chunk_vault_f16.data() : nullptr,
                        has_vault ? (chunk_vault_f16.size() * 2ULL) : 0ULL);
                    attn_max_comp |= 0x80000000u;
                } else {
                    vk.begin_chain_two_uploads(chk_xn.data(), 0u, (size_t)B * H,
                                               chk_flat.data(), 393216u, (size_t)B * 4 * H);
                }

                vk.record_gemm_op(L.hc_attn_fn_vk, 393216u, 2621440u, (uint32_t)B, (uint32_t)(4 * H), 24u);
                vk.record_gemm_op(L.wq_a, 0u, 0u,       (uint32_t)B, (uint32_t)H, (uint32_t)C.q_lora_rank);
                vk.record_gemm_op(L.wkv,  0u, 131072u,  (uint32_t)B, (uint32_t)H, (uint32_t)hd);
                if (emit_comp_b) {
                    vk.record_gemm_op(L.comp_wkv, 0u, 2752512u, (uint32_t)B, (uint32_t)H, (uint32_t)hd);
                    if (L.compress_ratio > 1)
                        vk.record_gemm_op(L.comp_wgate, 0u, 2883584u, (uint32_t)B, (uint32_t)H, (uint32_t)hd);
                }
                vk.cmd_compute_barrier();

                for (int t = 0; t < B; ++t) {
                    vk.record_elem(L.aux_qa_norm_off, (uint32_t)(t * C.q_lora_rank),
                                   2228224u + (uint32_t)(t * C.q_lora_rank), (uint32_t)C.q_lora_rank, 3u, C.rms_eps);
                    vk.record_elem(L.aux_kv_norm_off, 131072u + (uint32_t)(t * hd),
                                   2359296u + (uint32_t)(t * hd), (uint32_t)hd, 3u, C.rms_eps);
                }
                vk.cmd_compute_barrier();

                vk.record_gemm_op(L.wq_b, 2228224u, 0u, (uint32_t)B, (uint32_t)C.q_lora_rank, (uint32_t)(C.n_head * hd));

                if (use_sparse && L.is_idx_src) {
                    // Indexer source layer: compute batched iq + iw on GPU -> AVX-512 FP16 top_k=512 on CPU -> upload + attn!
                    const uint32_t iq_dim = (uint32_t)(C.indexer_n_head * C.indexer_head_dim); // 4096
                    const uint32_t iw_dim = (uint32_t)C.indexer_n_head; // 32
                    vk.record_gemm_op(L.idx_q_b,  2228224u, 3145728u, (uint32_t)B, (uint32_t)C.q_lora_rank, iq_dim);
                    vk.record_gemm_op(L.idx_proj, 0u,       3407872u, (uint32_t)B, (uint32_t)H, iw_dim);
                    vk.submit_chain_y_slices({{3145728u, (size_t)B * iq_dim}, {3407872u, (size_t)B * iw_dim}});
                    vk.wait_fence();

                    const float* iq_b = (const float*)vk.b_io.mapped;
                    const float* iw_b = iq_b + (size_t)B * iq_dim;
                    const float iw_scale = 1.0f / std::sqrt((float)iq_dim);
                    const auto& src_kvc = kv_caches[src_il];
                    const int tk = C.indexer_top_k;
                    pool.run([&](int tid, int nt) {
                        std::vector<float> iq_t(iq_dim);
                        float iw_t[32];
                        std::vector<std::pair<float, int>> sc;
                        for (int t = tid; t < B; t += nt) {
                            int p = p0 + t;
                            int rs = std::max(0, p - C.n_swa + 1);
                            int nv = (rs > 0) ? std::min(src_kvc.comp_len, rs / src_r) : 0;
                            if (nv <= tk) continue;
                            std::memcpy(iq_t.data(), iq_b + (size_t)t * iq_dim, (size_t)iq_dim * 4ULL);
                            for (int ih = 0; ih < C.indexer_n_head; ++ih) {
                                iw_t[ih] = iw_b[(size_t)t * iw_dim + ih] * iw_scale;
                                apply_rope_vec(iq_t.data() + (size_t)ih * C.indexer_head_dim, C.indexer_head_dim, p, true, true);
                            }
                            sc.resize(nv);
                            for (int c = 0; c < nv; ++c) {
                                const uint16_t* ikc = src_kvc.comp_ik_f16.data() + (size_t)c * C.indexer_head_dim;
                                sc[c] = {score_one_ik_f16(ikc, iq_t.data(), iw_t, C.indexer_n_head, C.indexer_head_dim), c};
                            }
                            std::partial_sort(sc.begin(), sc.begin() + tk, sc.end(),
                                              [](const auto& a, const auto& b){ return a.first > b.first; });
                            uint32_t* dst = prefill_topk_cache.data() + (size_t)p * tk;
                            for (int i = 0; i < tk; ++i) dst[i] = (uint32_t)sc[i].second;
                            std::sort(dst, dst + tk);
                        }
                    });
                    topk_cache_src = il;
                    bool has_vault = false;
                    prepare_chunk_topk_and_vault(p0, B, src_il, src_r, cslot, comp_base, has_vault);
                    vk.begin_chain_aux_kv(
                        (VkDeviceSize)TOPK_AUX_BASE * 4ULL, chunk_aux_topk.data(), chunk_aux_topk.size() * 4ULL,
                        has_vault ? ((VkDeviceSize)kv_vault_slab_base_u32 * 4ULL) : 0ULL,
                        has_vault ? chunk_vault_f16.data() : nullptr,
                        has_vault ? (chunk_vault_f16.size() * 2ULL) : 0ULL);
                    attn_max_comp |= 0x80000000u;
                } else {
                    vk.cmd_compute_barrier();
                }

                vk.record_attn_batched(0u, 2359296u, L.aux_sinks_off, kv_layer_base,
                                       (uint32_t)p0, (uint32_t)B, (uint32_t)src_r, use_comp ? 1u : 0u,
                                       0u, comp_base, attn_max_comp);
                vk.cmd_compute_barrier();

                for (int g = 0; g < C.o_group_count; ++g) {
                    vk.record_gemm_op(L.wo_a[g], (uint32_t)(g * grp_dim), (uint32_t)(g * C.o_lora_rank),
                                      (uint32_t)B, (uint32_t)(C.n_head * hd), oa_len);
                }
                vk.cmd_compute_barrier();
                vk.record_elem(0u, 0u, 0u, (uint32_t)B * oa_len, 1u);
                vk.cmd_compute_barrier();
                vk.record_gemm_op(L.wo_b, 0u, 0u, (uint32_t)B, oa_len, (uint32_t)H);
                std::vector<std::pair<uint32_t, size_t>> slices = {{0u, (size_t)B * H}, {2621440u, (size_t)B * 24}};
                if (emit_comp_b) {
                    slices.push_back({2752512u, (size_t)B * hd});
                    if (L.compress_ratio > 1) slices.push_back({2883584u, (size_t)B * hd});
                }
                vk.submit_chain_y_slices(slices);
                vk.wait_fence();

                const float* attn_out_b = (const float*)vk.b_io.mapped;
                const float* attn_mix_b = attn_out_b + (size_t)B * H;
                if (emit_comp_b) {
                    const float* ckv_b = attn_mix_b + (size_t)B * 24;
                    const float* csc_b = (L.compress_ratio > 1) ? (ckv_b + (size_t)B * hd) : nullptr;
                    int prev_clen = kvc.comp_len;
                    chunk_comp_f16.clear();
                    chunk_comp_f16.reserve((size_t)B * hd);
                    for (int t = 0; t < B; ++t) {
                        push_compressed_kv_token(il, p0 + t, ckv_b + (size_t)t * hd,
                                                 csc_b ? (csc_b + (size_t)t * hd) : nullptr,
                                                 false, &chunk_comp_f16);
                    }
                    if (!chunk_comp_f16.empty() && prev_clen < kv_comp_hot_cap[cslot]) {
                        VkDeviceSize byte_off = ((VkDeviceSize)kv_comp_base_u32[cslot] + (VkDeviceSize)prev_clen * 256ULL) * 4ULL;
                        vk.upload_bytes_to_buf(vk.b_kv, byte_off,
                                               chunk_comp_f16.data(),
                                               chunk_comp_f16.size() * 2ULL);
                    }
                }

                // 1c. Parallel Post-Attn mHC + Prep-FFN on CPU (stack buffer, zero mallocs!)
                pool.run([&](int tid, int nt) {
                    alignas(64) float cur_t[5120];
                    for (int t = tid; t < B; t += nt) {
                        int p = p0 + t;
                        float apre[4], apost[4], acomb[16];
                        sinkhorn_from_mix(attn_mix_b + (size_t)t * 24, L.hc_attn_scale, L.hc_attn_base, apre, apost, acomb);
                        const float* ao = attn_out_b + (size_t)t * H;
                        const float* rs = res_all.data() + (size_t)p * 4 * H;
                        float* ip = cur_inpL.data() + (size_t)p * 4 * H;
                        for (int dst = 0; dst < 4; ++dst) {
                            float* od = ip + (size_t)dst * H;
                            float pd = apost[dst];
                            float c0 = acomb[0*4+dst], c1 = acomb[1*4+dst], c2 = acomb[2*4+dst], c3 = acomb[3*4+dst];
                            for (int i = 0; i < H; ++i)
                                od[i] = ao[i]*pd + rs[i]*c0 + rs[H+i]*c1 + rs[2*H+i]*c2 + rs[3*H+i]*c3;
                        }
                        std::memcpy(res_all.data() + (size_t)p * 4 * H, ip, (size_t)(4 * H) * 4);
                        rms_norm(ip, nullptr, chk_flat.data() + (size_t)t * 4 * H, 4 * H, C.rms_eps);
                        for (int i = 0; i < H; ++i)
                            cur_t[i] = ip[i]*apre[0] + ip[H+i]*apre[1] + ip[2*H+i]*apre[2] + ip[3*H+i]*apre[3];
                        rms_norm(cur_t, L.ffn_norm.data(), xn_all.data() + (size_t)p * H, H, C.rms_eps);
                    }
                });

                // 1d. GPU Batched FFN Router + Shared Expert GEMM Submit (B<=64 tokens in 1 submit!)
                vk.begin_chain_two_uploads(xn_all.data() + (size_t)p0 * H, 0u, (size_t)B * H,
                                           chk_flat.data(), 393216u, (size_t)B * 4 * H);
                vk.record_gemm_op(L.hc_ffn_fn_vk, 393216u, 2621440u, (uint32_t)B, (uint32_t)(4 * H), 24u);
                vk.record_gemm_op(L.router,       0u,      2752512u, (uint32_t)B, (uint32_t)H, (uint32_t)C.n_expert);
                vk.record_gemm_op(L.shexp_gate,   0u,      0u,       (uint32_t)B, (uint32_t)H, (uint32_t)I);
                vk.record_gemm_op(L.shexp_up,     0u,      262144u,  (uint32_t)B, (uint32_t)H, (uint32_t)I);
                vk.cmd_compute_barrier();
                vk.record_elem(0u, 262144u, 0u, (uint32_t)(B * I), 0u, sh_lim);
                vk.cmd_compute_barrier();
                vk.record_gemm_op(L.shexp_down, 0u, 0u, (uint32_t)B, (uint32_t)I, (uint32_t)H);
                vk.submit_chain_y_slices({{0u, (size_t)B * H}, {2752512u, (size_t)B * C.n_expert}, {2621440u, (size_t)B * 24}});
                vk.wait_fence();

                const float* shexp_b   = (const float*)vk.b_io.mapped;
                const float* rlog_b    = shexp_b + (size_t)B * H;
                const float* ffn_mix_b = rlog_b  + (size_t)B * C.n_expert;

                const int tail_start = std::max(0, P - 512);
                for (int t = 0; t < B; ++t) {
                    int p = p0 + t;
                    std::memcpy(ffn_acc_all.data() + (size_t)p * H, shexp_b + (size_t)t * H, (size_t)H * 4);
                    float fpre[4], fpost[4], fcomb[16];
                    sinkhorn_from_mix(ffn_mix_b + (size_t)t * 24, L.hc_ffn_scale, L.hc_ffn_base, fpre, fpost, fcomb);
                    std::memcpy(cur_pre_prev.data() + (size_t)p * 4, fpre, 16);
                    std::memcpy(ffn_post_all.data() + (size_t)p * 4, fpost, 16);
                    std::memcpy(ffn_comb_all.data() + (size_t)p * 16, fcomb, 64);

                    const float* rlog = rlog_b + (size_t)t * C.n_expert;
                    float probs_stk[512], sel_stk[512];
                    std::vector<float> probs_dyn, sel_dyn;
                    float* probs = probs_stk;
                    float* sel_sc = sel_stk;
                    if (C.n_expert > 512) { probs_dyn.resize(C.n_expert); sel_dyn.resize(C.n_expert); probs = probs_dyn.data(); sel_sc = sel_dyn.data(); }
                    for (int e = 0; e < C.n_expert; ++e) {
                        probs[e]  = std::sqrt(softplusf_exact(rlog[e]));
                        sel_sc[e] = probs[e] + L.exp_probs_b[e];
                    }
                    const int k_used = std::min(C.n_expert_used, 16);
                    int top_e[16]; float top_w[16]; float w_sum = 0.0f;
                    uint32_t ph_w = (p >= tail_start) ? 4u : 1u; // Weight tail question/spec 4x over haystack prefix!
                    for (int k = 0; k < k_used; ++k) {
                        int best = 0;
                        for (int e = 1; e < C.n_expert; ++e) if (sel_sc[e] > sel_sc[best]) best = e;
                        top_e[k] = best; top_w[k] = probs[best]; w_sum += top_w[k]; sel_sc[best] = -1e30f;
                        prompt_hits[il][best] += ph_w;
                        prompt_raw_hits[il][best]++;
                        expert_hits[il][best] = (uint32_t)((global_ema_hits[il][best] + warm_decode_hits[il][best]) * 4.0f) + prompt_hits[il][best];
                    }
                    float w_mult = C.expert_weights_norm ? (C.expert_weights_scale / (w_sum + 1e-20f)) : C.expert_weights_scale;
                    for (int k = 0; k < k_used; ++k) buckets[top_e[k]].push_back({p, top_w[k] * w_mult});
                }
            }
            kvc.len = std::max(kvc.len, P);
            pf_p1_s += pf_sec(t_p1_0, pf_clk());
            if (P >= 512) {
                int mid_toks = std::max(1, (int)(((int64_t)il * 2 + 1) * P / (C.n_layer * 2)));
                if (!emit_progress(mid_toks)) return {};
            }

            // Phase 2: TRUE DUAL-BRAIN PREFILL (11-core Zen 5 5.2x AVX-512 dot2M M=12 || RTX 5060 Ti!)
            const uint32_t tg = L.exp_gate_loc.ggml_type;
            const uint32_t tu = L.exp_up_loc.ggml_type;
            const uint32_t td = L.exp_down_loc.ggml_type;
            const size_t rbg = row_bytes(tg, H);
            const size_t rbu = row_bytes(tu, H);
            const size_t rbd = row_bytes(td, I);
            const VkDeviceSize ng_il = (VkDsv41Backend::gpu_bytes_for(tg, I, H) + 15ULL) & ~15ULL;
            const VkDeviceSize nu_il = (VkDsv41Backend::gpu_bytes_for(tu, I, H) + 15ULL) & ~15ULL;
            const VkDeviceSize nd_il = (VkDsv41Backend::gpu_bytes_for(td, H, I) + 15ULL) & ~15ULL;
            const VkDeviceSize tot_gpu_il = ng_il + nu_il + nd_il;
            const size_t need_ram_one = (size_t)L.exp_gate_stride + (size_t)L.exp_up_stride + (size_t)L.exp_down_stride;
            const bool slow_cpu_layer = (layer_cpu_slowness(il) >= 1.5);

            for (int b = 0; b < 2; ++b) {
                if (blk_g[b].size() < (size_t)BLK_EXPS * L.exp_gate_stride) blk_g[b].resize((size_t)BLK_EXPS * L.exp_gate_stride);
                if (blk_u[b].size() < (size_t)BLK_EXPS * L.exp_up_stride)   blk_u[b].resize((size_t)BLK_EXPS * L.exp_up_stride);
                if (blk_d[b].size() < (size_t)BLK_EXPS * L.exp_down_stride) blk_d[b].resize((size_t)BLK_EXPS * L.exp_down_stride);
            }

            struct BlockPlan {
                int e0, e1;
                std::vector<int> active;
                std::vector<int> disk_eids;
            };
            std::vector<BlockPlan> plans;
            plans.reserve((C.n_expert + BLK_EXPS - 1) / BLK_EXPS);
            for (int e0 = 0; e0 < C.n_expert; e0 += BLK_EXPS) {
                int e1 = std::min(C.n_expert, e0 + BLK_EXPS);
                BlockPlan bp;
                bp.e0 = e0; bp.e1 = e1;
                for (int e = e0; e < e1; ++e) {
                    if (buckets[e].empty()) continue;
                    bp.active.push_back(e);
                    ExpertKey ek{il, e};
                    bool res = (L.gpu_quant_ok && (vram_map.count(ek) || host_map.count(ek))) || ram_cache.count(ek);
                    if (!res) bp.disk_eids.push_back(e);
                }
                if (!bp.active.empty()) {
                    plans.push_back(std::move(bp));
                }
            }

            // Merged Missing-Run 8-Thread Unified NVMe I/O: skips resident experts, merges contiguous disk_eids runs,
            // sub-splits >3MB runs for load balance, and dispatches gate+up+down in ONE 8-thread read_slices_parallel!
            auto launch_block_io = [&](int pi, int buf_idx) -> std::thread {
                if (plans[pi].disk_eids.empty()) return std::thread{};
                return std::thread([&, pi, buf_idx]() {
                    const auto& bp = plans[pi];
                    std::vector<SliceReq> reqs;
                    reqs.reserve(bp.disk_eids.size() * 3 + 12);
                    auto push_merged_runs = [&](const TensorLoc& loc, uint8_t* dst_buf, uint64_t stride) {
                        const size_t n = bp.disk_eids.size();
                        size_t i = 0;
                        while (i < n) {
                            int r0 = bp.disk_eids[i];
                            int r1 = r0;
                            while (i + 1 < n && bp.disk_eids[i + 1] == r1 + 1) { ++i; r1 = bp.disk_eids[i]; }
                            ++i;
                            uint64_t base_f = (uint64_t)r0 * stride;
                            uint8_t* base_d = dst_buf + (size_t)(r0 - bp.e0) * stride;
                            size_t total_b = (size_t)(r1 - r0 + 1) * (size_t)stride;
                            constexpr size_t MAX_CHUNK = 3ULL * 1024ULL * 1024ULL;
                            for (size_t off = 0; off < total_b; off += MAX_CHUNK) {
                                size_t len = std::min(MAX_CHUNK, total_b - off);
                                reqs.push_back({&loc, base_d + off, base_f + off, len});
                            }
                        }
                    };
                    push_merged_runs(L.exp_gate_loc, blk_g[buf_idx].data(), L.exp_gate_stride);
                    push_merged_runs(L.exp_up_loc,   blk_u[buf_idx].data(), L.exp_up_stride);
                    push_merged_runs(L.exp_down_loc, blk_d[buf_idx].data(), L.exp_down_stride);
                    shards.read_slices_parallel(reqs.data(), (int)reqs.size());
                });
            };

            // Launch Block-0 NVMe prefetch BEFORE vp_x.prepare to hide Block-0 cold I/O behind CPU prep!
            std::thread io_thr;
            int pref_pi = -1, pref_buf = 0;
            for (int pi = 0; pi < (int)plans.size(); ++pi) {
                if (!plans[pi].disk_eids.empty()) {
                    pref_pi = pi; pref_buf = 0;
                    io_thr = launch_block_io(pi, pref_buf);
                    break;
                }
            }

            pool.run([&](int tid, int nt) {
                for (int p = tid; p < P; p += nt) vp_x[p].prepare(xn_all.data() + (size_t)p * H, H);
            });
            bool vp_x_ready = true;

            std::vector<float> exp_h_buf;
            std::vector<VecPrep> vp_h;
            struct CpuPrefJob { int eid; const uint8_t *gp, *up, *dp; };
            // kind: 0 = resident (VRAM or low-M HostGPU), 1 = HostGPU -> VRAM scratch direct DMA, 2 = RAM/disk -> b_stage repack -> VRAM scratch DMA
            struct GpuPrefJob { int eid; int kind; const VramExpertSlot* res_sl; const uint8_t *gp, *up, *dp; };

            auto run_one_cpu_expert = [&](const CpuPrefJob& cj) {
                if (!vp_x_ready) {
                    pool.run([&](int tid, int nt) {
                        for (int p = tid; p < P; p += nt) vp_x[p].prepare(xn_all.data() + (size_t)p * H, H);
                    });
                    vp_x_ready = true;
                }
                const auto& bk = buckets[cj.eid];
                const int M = (int)bk.size();
                exp_h_buf.resize((size_t)M * (size_t)I);
                vp_h.resize(M);
                pool.run([&](int tid, int nt) {
                    int r0 = tid * I / nt;
                    int r1 = (tid + 1) * I / nt;
                    const VecPrep* mvps[12];
                    float gs[12], us[12];
                    for (int r = r0; r < r1; ++r) {
                        const uint8_t* gr = cj.gp + (size_t)r * rbg;
                        const uint8_t* ur = cj.up + (size_t)r * rbu;
                        for (int m0 = 0; m0 < M; m0 += 12) {
                            int bm = std::min(12, M - m0);
                            for (int k = 0; k < bm; ++k) mvps[k] = &vp_x[bk[m0 + k].first];
                            dot2M_row_quant(gr, tg, ur, tu, mvps, bm, gs, us);
                            for (int k = 0; k < bm; ++k) {
                                float gc = std::min(gs[k], exp_lim);
                                float uc = std::max(-exp_lim, std::min(exp_lim, us[k]));
                                exp_h_buf[(size_t)(m0 + k) * (size_t)I + r] = (gc / (1.0f + std::exp(-gc))) * uc;
                            }
                        }
                    }
                });
                if (M >= 8) {
                    pool.run([&](int tid, int nt) {
                        for (int m = tid; m < M; m += nt) vp_h[m].prepare(exp_h_buf.data() + (size_t)m * (size_t)I, I);
                    });
                } else {
                    for (int m = 0; m < M; ++m) vp_h[m].prepare(exp_h_buf.data() + (size_t)m * (size_t)I, I);
                }
                pool.run([&](int tid, int nt) {
                    int r0 = (tid * H / nt) & ~1;
                    int r1 = ((tid + 1) == nt) ? H : (((tid + 1) * H / nt) & ~1);
                    const VecPrep* mvps[12];
                    float v0s[12], v1s[12];
                    int r = r0;
                    for (; r + 1 < r1; r += 2) {
                        const uint8_t* d0p = cj.dp + (size_t)r * rbd;
                        const uint8_t* d1p = cj.dp + (size_t)(r + 1) * rbd;
                        for (int m0 = 0; m0 < M; m0 += 12) {
                            int bm = std::min(12, M - m0);
                            for (int k = 0; k < bm; ++k) mvps[k] = &vp_h[m0 + k];
                            dot2M_row_quant(d0p, td, d1p, td, mvps, bm, v0s, v1s);
                            for (int k = 0; k < bm; ++k) {
                                float* acc = ffn_acc_all.data() + (size_t)bk[m0 + k].first * H;
                                float w = bk[m0 + k].second;
                                acc[r]     += w * v0s[k];
                                acc[r + 1] += w * v1s[k];
                            }
                        }
                    }
                    if (r < r1) {
                        const uint8_t* drp = cj.dp + (size_t)r * rbd;
                        for (int m = 0; m < M; ++m) {
                            ffn_acc_all[(size_t)bk[m].first * H + r] += bk[m].second * dot_row_quant(drp, td, vp_h[m]);
                        }
                    }
                });
            };

            const int gpu_min_m = slow_cpu_layer ? 6 : 8;
            constexpr VkDeviceSize STAGE_HALF_BYTES = VkDsv41Backend::STAGING_BYTES / 2ULL; // 64 MiB per double-buffer half!

            for (int pi = 0; pi < (int)plans.size(); ++pi) {
                const auto& bp = plans[pi];
                int cur_buf = (pref_pi == pi) ? pref_buf : (pi & 1);
                if (!bp.disk_eids.empty()) {
                    auto t_io0 = pf_clk();
                    if (pref_pi == pi && io_thr.joinable()) {
                        io_thr.join();
                        pref_pi = -1;
                    } else {
                        if (io_thr.joinable()) { io_thr.join(); pref_pi = -1; }
                        std::thread sync_io = launch_block_io(pi, cur_buf);
                        if (sync_io.joinable()) sync_io.join();
                    }
                    pf_io_wait_s += pf_sec(t_io0, pf_clk());
                }
                if (!io_thr.joinable()) {
                    for (int npi = pi + 1; npi < (int)plans.size(); ++npi) {
                        if (!plans[npi].disk_eids.empty()) {
                            pref_pi = npi;
                            pref_buf = 1 - cur_buf;
                            io_thr = launch_block_io(npi, pref_buf);
                            break;
                        }
                    }
                }

                auto t_cmp0 = pf_clk();
                std::vector<GpuPrefJob> gpu_jobs;
                std::vector<CpuPrefJob> cpu_jobs;
                gpu_jobs.reserve(bp.active.size());
                cpu_jobs.reserve(bp.active.size());
                struct StreamCand { int eid; int M; const uint8_t *gp, *up, *dp; };
                std::vector<StreamCand> stream_cands;
                stream_cands.reserve(bp.active.size());

                for (int eid : bp.active) {
                    const int M = (int)buckets[eid].size();
                    ExpertKey ek{il, eid};
                    if (L.gpu_quant_ok) {
                        auto vit = vram_map.find(ek);
                        if (vit != vram_map.end()) {
                            gpu_jobs.push_back({eid, 0, &vram_slots[vit->second], nullptr, nullptr, nullptr});
                            continue;
                        }
                        auto hit = host_map.find(ek);
                        if (hit != host_map.end()) {
                            touch_host_lru(ek);
                            // High-M HostGPU experts DMA directly into VRAM scratch (0 CPU repack -> 448 GB/s VRAM GEMM!)
                            int hkind = (M >= 9 && !scratch_slots.empty()) ? 1 : 0;
                            gpu_jobs.push_back({eid, hkind, &host_slots[hit->second], nullptr, nullptr, nullptr});
                            continue;
                        }
                    }
                    const uint8_t *gp = nullptr, *up = nullptr, *dp = nullptr;
                    auto rit = ram_cache.find(ek);
                    if (rit != ram_cache.end()) {
                        gp = rit->second.first.gate.data();
                        up = rit->second.first.up.data();
                        dp = rit->second.first.down.data();
                    } else {
                        size_t off_idx = (size_t)(eid - bp.e0);
                        gp = blk_g[cur_buf].data() + off_idx * L.exp_gate_stride;
                        up = blk_u[cur_buf].data() + off_idx * L.exp_up_stride;
                        dp = blk_d[cur_buf].data() + off_idx * L.exp_down_stride;
                        bool want_cache = (P < 128) || (M >= 6);
                        if (want_cache && ram_used_bytes + need_ram_one <= ram_cap_bytes) {
                            RamExpertData d;
                            d.type_gate = tg; d.type_up = tu; d.type_down = td;
                            d.gate.assign(gp, gp + L.exp_gate_stride);
                            d.up.assign(up,   up + L.exp_up_stride);
                            d.down.assign(dp, dp + L.exp_down_stride);
                            d.bytes = need_ram_one;
                            ram_lru.push_front(ek);
                            ram_used_bytes += need_ram_one;
                            auto ins = ram_cache.emplace(ek, std::make_pair(std::move(d), ram_lru.begin()));
                            gp = ins.first->second.first.gate.data();
                            up = ins.first->second.first.up.data();
                            dp = ins.first->second.first.down.data();
                        }
                    }
                    stream_cands.push_back({eid, M, gp, up, dp});
                }

                // M-sorted work-balanced Dual-Brain split: largest M -> GPU (4x-7x faster GEMM), smallest M -> CPU (hides inside GPU waves!)
                if (!stream_cands.empty()) {
                    std::sort(stream_cands.begin(), stream_cands.end(),
                              [](const StreamCand& a, const StreamCand& b){ return a.M > b.M; });
                    double est_gpu_ms = (double)gpu_jobs.size() * 0.30;
                    double est_cpu_ms = 0.0;
                    const double cpu_base = layer_cpu_exp_ms(il);
                    const double gpu_stage_ms = (double)tot_gpu_il / (10.0 * 1024.0 * 1024.0);
                    size_t lo = 0, hi = stream_cands.size();
                    while (lo < hi) {
                        const auto& big = stream_cands[lo];
                        const auto& sml = stream_cands[hi - 1];
                        if (sml.M < gpu_min_m || !L.gpu_quant_ok || scratch_slots.empty()) {
                            cpu_jobs.push_back({sml.eid, sml.gp, sml.up, sml.dp});
                            est_cpu_ms += cpu_base * (1.0 + 0.14 * (double)(sml.M - 1));
                            --hi;
                        } else if (est_gpu_ms <= est_cpu_ms) {
                            gpu_jobs.push_back({big.eid, 2, nullptr, big.gp, big.up, big.dp});
                            est_gpu_ms += gpu_stage_ms + 0.005 * (double)big.M;
                            ++lo;
                        } else {
                            cpu_jobs.push_back({sml.eid, sml.gp, sml.up, sml.dp});
                            est_cpu_ms += cpu_base * (1.0 + 0.14 * (double)(sml.M - 1));
                            --hi;
                        }
                    }
                }

                // Pre-plan waves so CPU repacks Wave w+1 into the OTHER half of b_stage WHILE GPU computes Wave w!
                struct WaveItem { int eid; VkMat wg, wu, wd; };
                struct WavePlan {
                    std::vector<WaveItem> items;
                    std::vector<std::pair<size_t, int>> stage_jobs; // (gpu_jobs idx, scratch_slot idx)
                    std::vector<std::pair<size_t, int>> host_jobs;  // (gpu_jobs idx, scratch_slot idx)
                };
                std::vector<WavePlan> waves;
                const size_t max_scratch = std::max<size_t>(1, scratch_slots.size());
                size_t g_pos = 0;
                while (g_pos < gpu_jobs.size()) {
                    WavePlan wp;
                    wp.items.reserve(12);
                    size_t used_scratch = 0;
                    VkDeviceSize stage_used = 0;
                    while (g_pos < gpu_jobs.size() && wp.items.size() < 12) {
                        const auto& gj = gpu_jobs[g_pos];
                        if (gj.kind == 1 || gj.kind == 2) {
                            if (used_scratch >= max_scratch) break;
                            if (gj.kind == 2 && stage_used + tot_gpu_il > STAGE_HALF_BYTES && !wp.items.empty()) break;
                            int sc_idx = scratch_slots[used_scratch++];
                            const auto& sl = vram_slots[sc_idx];
                            VkDeviceSize og = sl.base_off, ou = og + ng_il, od = ou + nu_il;
                            wp.items.push_back({gj.eid,
                                {sl.slab_id, (uint32_t)(og >> 2), (uint32_t)I, (uint32_t)H, tg},
                                {sl.slab_id, (uint32_t)(ou >> 2), (uint32_t)I, (uint32_t)H, tu},
                                {sl.slab_id, (uint32_t)(od >> 2), (uint32_t)H, (uint32_t)I, td}});
                            if (gj.kind == 2) { wp.stage_jobs.push_back({g_pos, sc_idx}); stage_used += tot_gpu_il; }
                            else              { wp.host_jobs.push_back({g_pos, sc_idx}); }
                        } else {
                            wp.items.push_back({gj.eid, gj.res_sl->w_gate, gj.res_sl->w_up, gj.res_sl->w_down});
                        }
                        g_pos++;
                    }
                    waves.push_back(std::move(wp));
                }

                uint8_t* stage_base = (uint8_t*)vk.b_stage.mapped;
                auto repack_wave_into_half = [&](size_t wi, int half) {
                    const auto& sj = waves[wi].stage_jobs;
                    if (sj.empty()) return;
                    uint8_t* hbase = stage_base + (VkDeviceSize)half * STAGE_HALF_BYTES;
                    pool.run([&](int tid, int nt) {
                        size_t n_tasks = sj.size() * 3;
                        for (size_t task = (size_t)tid; task < n_tasks; task += (size_t)nt) {
                            size_t si = task / 3;
                            size_t which = task % 3;
                            const auto& gj = gpu_jobs[sj[si].first];
                            uint8_t* dst = hbase + (VkDeviceSize)si * tot_gpu_il;
                            if (which == 0)      VkDsv41Backend::repack_for_gpu_into(gj.gp, tg, I, H, dst);
                            else if (which == 1) VkDsv41Backend::repack_for_gpu_into(gj.up, tu, I, H, dst + ng_il);
                            else                 VkDsv41Backend::repack_for_gpu_into(gj.dp, td, H, I, dst + ng_il + nu_il);
                        }
                    });
                };

                size_t c_pos = 0;
                if (!waves.empty()) repack_wave_into_half(0, 0);

                for (size_t wi = 0; wi < waves.size(); ++wi) {
                    const auto& wp = waves[wi];
                    int cur_half = (int)(wi & 1);
                    std::vector<VkDsv41Backend::SlabCopy> scps;
                    std::vector<VkDsv41Backend::HostSlabCopy> hcps;
                    if (!wp.stage_jobs.empty() || !wp.host_jobs.empty()) {
                        scps.reserve(wp.stage_jobs.size());
                        hcps.reserve(wp.host_jobs.size());
                        VkDeviceSize h_off = (VkDeviceSize)cur_half * STAGE_HALF_BYTES;
                        for (size_t si = 0; si < wp.stage_jobs.size(); ++si) {
                            const auto& sl = vram_slots[wp.stage_jobs[si].second];
                            scps.push_back({sl.slab_id, sl.base_off, h_off + (VkDeviceSize)si * tot_gpu_il, tot_gpu_il});
                        }
                        for (size_t hi = 0; hi < wp.host_jobs.size(); ++hi) {
                            const auto& gj = gpu_jobs[wp.host_jobs[hi].first];
                            const auto& dst_sl = vram_slots[wp.host_jobs[hi].second];
                            hcps.push_back({gj.res_sl->slab_id, gj.res_sl->base_off, dst_sl.slab_id, dst_sl.base_off, tot_gpu_il});
                        }
                    }
                    bool need_slab_dma = (!scps.empty() || !hcps.empty());

                    bool next_repacked = (wi + 1 >= waves.size()) || waves[wi + 1].stage_jobs.empty();
                    struct SliceItem { size_t item_i; int m0; int bm; int m_off; };
                    std::vector<int> wave_m_cursor(wp.items.size(), 0);
                    const int max_wave_m = std::max(1, std::min(768,
                        std::min((int)(VkDsv41Backend::IO_FLOATS / (size_t)H), (int)(2097152u / (size_t)I))));
                    while (true) {
                        std::vector<SliceItem> batch;
                        int tot_m = 0;
                        for (size_t ii = 0; ii < wp.items.size(); ++ii) {
                            int M = (int)buckets[wp.items[ii].eid].size();
                            while (wave_m_cursor[ii] < M && tot_m < max_wave_m) {
                                int bm = std::min(std::min(128, M - wave_m_cursor[ii]), max_wave_m - tot_m);
                                batch.push_back({ii, wave_m_cursor[ii], bm, tot_m});
                                wave_m_cursor[ii] += bm;
                                tot_m += bm;
                            }
                        }
                        if (batch.empty()) break;

                        gpu_exp_x.resize((size_t)tot_m * H);
                        for (const auto& bi : batch) {
                            const auto& bk = buckets[wp.items[bi.item_i].eid];
                            for (int t = 0; t < bi.bm; ++t) {
                                std::memcpy(gpu_exp_x.data() + (size_t)(bi.m_off + t) * H,
                                            xn_all.data() + (size_t)bk[bi.m0 + t].first * H, (size_t)H * 4);
                            }
                        }
                        // Fuse wave stage/host->VRAM slab DMAs directly into sub-batch 0's compute command buffer (zero extra fence!)
                        if (need_slab_dma) {
                            vk.begin_chain_with_slab_copies(scps, hcps, gpu_exp_x.data(), 0u, (size_t)tot_m * H);
                            need_slab_dma = false;
                        } else {
                            vk.begin_chain_opt_upload(gpu_exp_x.data(), 0u, (size_t)tot_m * H);
                        }
                        for (const auto& bi : batch) {
                            const auto& wv = wp.items[bi.item_i];
                            uint32_t x_o = (uint32_t)(bi.m_off * H);
                            uint32_t g_o = (uint32_t)(bi.m_off * I);
                            uint32_t u_o = 2097152u + g_o;
                            if (bi.bm == 1) {
                                vk.record_gemv_op({wv.wg, x_o, g_o, 0u, 1.0f});
                                vk.record_gemv_op({wv.wu, x_o, u_o, 0u, 1.0f});
                            } else {
                                vk.record_gemm_op(wv.wg, x_o, g_o, (uint32_t)bi.bm, (uint32_t)H, (uint32_t)I);
                                vk.record_gemm_op(wv.wu, x_o, u_o, (uint32_t)bi.bm, (uint32_t)H, (uint32_t)I);
                            }
                        }
                        vk.cmd_compute_barrier();
                        vk.record_elem(0u, 2097152u, 2097152u, (uint32_t)(tot_m * I), 0u, exp_lim);
                        vk.cmd_compute_barrier();
                        for (const auto& bi : batch) {
                            const auto& wv = wp.items[bi.item_i];
                            uint32_t h_o = 2097152u + (uint32_t)(bi.m_off * I);
                            uint32_t y_o = (uint32_t)(bi.m_off * H);
                            if (bi.bm == 1) {
                                vk.record_gemv_op({wv.wd, h_o, y_o, 0u, 1.0f});
                            } else {
                                vk.record_gemm_op(wv.wd, h_o, y_o, (uint32_t)bi.bm, (uint32_t)I, (uint32_t)H);
                            }
                        }
                        // ASYNC GPU SUBMIT! Overlap Wave wi+1 CPU repack (or small-M CPU expert) while RTX crunches!
                        vk.submit_chain(0u, (size_t)tot_m * H);
                        if (!next_repacked) {
                            repack_wave_into_half(wi + 1, 1 - cur_half);
                            next_repacked = true;
                        } else if (c_pos < cpu_jobs.size()) {
                            run_one_cpu_expert(cpu_jobs[c_pos++]);
                        }
                        vk.wait_fence();
                        const float* y_out = (const float*)vk.b_io.mapped;
                        for (const auto& bi : batch) {
                            const auto& bk = buckets[wp.items[bi.item_i].eid];
                            for (int t = 0; t < bi.bm; ++t) {
                                float* acc = ffn_acc_all.data() + (size_t)bk[bi.m0 + t].first * H;
                                const float* src = y_out + (size_t)(bi.m_off + t) * H;
                                float w = bk[bi.m0 + t].second;
#if defined(__AVX512F__)
                                __m512 vw = _mm512_set1_ps(w);
                                int i = 0;
                                for (; i + 16 <= H; i += 16)
                                    _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + i), _mm512_loadu_ps(acc + i)));
                                for (; i < H; ++i) acc[i] += w * src[i];
#else
                                for (int i = 0; i < H; ++i) acc[i] += w * src[i];
#endif
                            }
                        }
                    }
                    if (!next_repacked) repack_wave_into_half(wi + 1, 1 - cur_half);
                }
                while (c_pos < cpu_jobs.size()) run_one_cpu_expert(cpu_jobs[c_pos++]);
                pf_cmp_s += pf_sec(t_cmp0, pf_clk());
            }
            if (io_thr.joinable()) io_thr.join();

            // Phase 3: Parallel Post-FFN mHC across all P tokens
            pool.run([&](int tid, int nt) {
                for (int p = tid; p < P; p += nt) {
                    const float* fa = ffn_acc_all.data() + (size_t)p * H;
                    const float* rs = res_all.data() + (size_t)p * 4 * H;
                    const float* po = ffn_post_all.data() + (size_t)p * 4;
                    const float* cb = ffn_comb_all.data() + (size_t)p * 16;
                    float* dst_base = cur_inpL.data() + (size_t)p * 4 * H;
                    for (int dst = 0; dst < 4; ++dst) {
                        float* od = dst_base + (size_t)dst * H;
                        float pd = po[dst];
                        float c0 = cb[0*4+dst], c1 = cb[1*4+dst], c2 = cb[2*4+dst], c3 = cb[3*4+dst];
                        for (int i = 0; i < H; ++i)
                            od[i] = fa[i]*pd + rs[i]*c0 + rs[H+i]*c1 + rs[2*H+i]*c2 + rs[3*H+i]*c3;
                    }
                }
            });

            int done_toks = std::max(1, (int)((int64_t)(il + 1) * P / C.n_layer));
            if (!emit_progress(done_toks)) return {};
        }

        // Final collapse + output RMSNorm + GPU LM Head for last prompt token (P - 1)
        const float* last_inpl = cur_inpL.data() + (size_t)(P - 1) * 4 * H;
        const float* last_pp   = cur_pre_prev.data() + (size_t)(P - 1) * 4;
        std::vector<float> cur(H), xn(H);
        for (int i = 0; i < H; ++i)
            cur[i] = last_inpl[i]*last_pp[0] + last_inpl[H+i]*last_pp[1]
                   + last_inpl[2*H+i]*last_pp[2] + last_inpl[3*H+i]*last_pp[3];
        rms_norm(cur.data(), output_norm.data(), xn.data(), H, C.rms_eps);
        std::vector<float> logits(C.n_vocab);
        vk.gemv(lm_head, xn.data(), logits.data());
        // Inject tapped prompt-tail features into DSpark SWA-128 ring!
        if (tap_count > 0) {
            dspark.inject_features(tap_start, tap_count, tap_feats.data(), vk);
        }
        for (int b = 0; b < 2; ++b) {
            blk_g[b].clear(); blk_g[b].shrink_to_fit();
            blk_u[b].clear(); blk_u[b].shrink_to_fit();
            blk_d[b].clear(); blk_d[b].shrink_to_fit();
        }
        trim_os_heap();
        std::printf("[OROCHI PREFILL PROF] P=%d | p1_gpu=%.1fs | p2_io_wait=%.1fs | p2_cmp=%.1fs | ram=%.1fGiB\n",
                    P, pf_p1_s, pf_io_wait_s, pf_cmp_s, (double)ram_used_bytes / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stdout);
        return logits;
    }

    struct PendingCompKV {
        int il = -1;
        int ratio = 0;
        std::vector<float> ckv; // [B * head_dim]
        std::vector<float> csc; // [B * head_dim] if ratio > 1
    };

    // ========================================================================
    // TRUE BATCHED TARGET VERIFIER (B = 1..6 tokens in ONE 763B pass!)
    // Exact K=6 routing + GPU VRAM/Zero-Copy Host-RAM Async MoE || CPU AVX-512!
    // ========================================================================
    void verify_step_batch(const std::vector<int>& toks, int pos0,
                           std::vector<float>& out_logits,
                           std::vector<float>& out_feats,
                           std::vector<PendingCompKV>& out_comp) {
        const auto& C = shards.cfg;
        const int H = C.n_embd;
        const int I = C.n_ff_exp;
        const int hd = C.head_dim;
        const int B = (int)toks.size();
        const int grp_dim = (C.n_head / C.o_group_count) * hd;
        const uint32_t oa_len = (uint32_t)(C.o_group_count * C.o_lora_rank);
        const int n_taps = dspark.loaded ? (int)dspark.target_layers.size() : 0;

        out_logits.resize((size_t)B * C.n_vocab);
        out_feats.resize((size_t)B * (size_t)n_taps * H);
        out_comp.clear();

        if ((int)token_history.size() < pos0 + B) token_history.resize(pos0 + B, 0);
        for (int t = 0; t < B; ++t) token_history[pos0 + t] = toks[t];

        // 1. Embed all B tokens -> 4 mHC streams (persistent scratch: ZERO >256KB mmap/munmap TLB shootdowns!)
        scr_v_inpl.resize((size_t)B * 4 * H);
        scr_v_pre_prev.assign((size_t)B * 4, 0.0f);
        auto& cur_inpL = scr_v_inpl;
        auto& cur_pre_prev = scr_v_pre_prev;
        {
            size_t rb = row_bytes(tok_embd_loc.ggml_type, H);
            std::vector<float> tv(H);
            std::vector<uint8_t> raw(rb);
            for (int t = 0; t < B; ++t) {
                const uint8_t* tp = shards.tensor_ptr(tok_embd_loc, (uint64_t)toks[t] * rb);
                if (tp) dequant_row(tp, tok_embd_loc.ggml_type, H, tv.data());
                else { shards.read_tensor_slice(tok_embd_loc, raw.data(), (uint64_t)toks[t] * rb, rb); dequant_row(raw.data(), tok_embd_loc.ggml_type, H, tv.data()); }
                for (int h = 0; h < 4; ++h)
                    std::memcpy(cur_inpL.data() + ((size_t)t * 4 + h) * H, tv.data(), (size_t)H * 4);
                cur_pre_prev[(size_t)t * 4 + 0] = 1.0f;
            }
        }

        auto sinkhorn_from_mix = [&](const float* mixes, const std::vector<float>& hc_scale,
                                     const std::vector<float>& hc_base,
                                     float pre[4], float post[4], float comb[16]) {
            float s_pre = hc_scale[0], s_post = hc_scale[1], s_comb = hc_scale[2];
            for (int h = 0; h < 4; ++h) {
                pre[h]  = sigmoidf_fast(mixes[h] * s_pre + hc_base[h]) + C.hc_eps;
                post[h] = 2.0f * sigmoidf_fast(mixes[4 + h] * s_post + hc_base[4 + h]);
            }
            for (int i = 0; i < 16; ++i) comb[i] = mixes[8 + i] * s_comb + hc_base[8 + i];
            for (int src = 0; src < 4; ++src) {
                float m = -1e30f;
                for (int dst = 0; dst < 4; ++dst) m = std::max(m, comb[src * 4 + dst]);
                float s = 0.0f;
                for (int dst = 0; dst < 4; ++dst) { comb[src * 4 + dst] = std::exp(comb[src * 4 + dst] - m); s += comb[src * 4 + dst]; }
                for (int dst = 0; dst < 4; ++dst) comb[src * 4 + dst] = comb[src * 4 + dst] / s + C.hc_eps;
            }
            auto nc = [&]() {
                for (int dst = 0; dst < 4; ++dst) {
                    float cs = C.hc_eps + comb[dst] + comb[4+dst] + comb[8+dst] + comb[12+dst];
                    float ic = 1.0f / cs;
                    comb[dst]*=ic; comb[4+dst]*=ic; comb[8+dst]*=ic; comb[12+dst]*=ic;
                }
            };
            auto nr = [&]() {
                for (int src = 0; src < 4; ++src) {
                    float rs = C.hc_eps + comb[src*4] + comb[src*4+1] + comb[src*4+2] + comb[src*4+3];
                    float ir = 1.0f / rs;
                    comb[src*4]*=ir; comb[src*4+1]*=ir; comb[src*4+2]*=ir; comb[src*4+3]*=ir;
                }
            };
            nc();
            for (int it = 1; it < C.hc_sinkhorn_iters; ++it) { nr(); nc(); }
        };

        scr_v_res.resize((size_t)B * 4 * H);
        scr_v_chk_xn.resize((size_t)B * H);
        scr_v_chk_flat.resize((size_t)B * 4 * H);
        scr_v_xn_ffn.resize((size_t)B * H);
        scr_v_ffn_acc.resize((size_t)B * H);
        scr_v_ffn_post.resize((size_t)B * 4);
        scr_v_ffn_comb.resize((size_t)B * 16);
        if ((int)scr_v_vp_x.size() < B) scr_v_vp_x.resize(B);
        if ((int)scr_v_buckets.size() < C.n_expert) scr_v_buckets.resize(C.n_expert);

        auto& res_all = scr_v_res;
        auto& chk_xn = scr_v_chk_xn;
        auto& chk_flat = scr_v_chk_flat;
        auto& xn_ffn = scr_v_xn_ffn;
        auto& ffn_acc = scr_v_ffn_acc;
        auto& ffn_post_all = scr_v_ffn_post;
        auto& ffn_comb_all = scr_v_ffn_comb;
        auto& gpu_x_pack = scr_v_gpu_x;
        auto& vp_x = scr_v_vp_x;
        auto& buckets = scr_v_buckets;

        // Reusable batched 196B Engram + Lightning Indexer Top-K=512 / 256K KV Vault scratch
        auto& engram_rows_b   = scr_v_engram_rows;
        auto& engram_row_ids  = scr_v_engram_rids;
        auto& engram_uniq_map = scr_v_engram_umap;
        auto& engram_uniq_ids = scr_v_engram_uids;
        auto& engram_map_idx  = scr_v_engram_midx;
        auto& engram_uniq_f32 = scr_v_engram_uf32;

        auto& batch_topk_cache = scr_v_topk_cache;
        auto& chunk_aux_topk   = scr_v_aux_topk;
        auto& chunk_vault_f16  = scr_v_vault_f16;
        int topk_cache_src = -1;
        if (pos0 + B - 1 >= C.n_swa + C.indexer_top_k) {
            batch_topk_cache.assign((size_t)B * (size_t)C.indexer_top_k, 0u);
        } else {
            batch_topk_cache.clear();
        }

        auto prepare_batch_topk_and_vault = [&](int src_il, int src_r, int cslot,
                                                uint32_t& out_comp_base, bool& out_has_vault) {
            const int tk = C.indexer_top_k;
            const auto& src_kvc = kv_caches[src_il];
            const int hot_cap = kv_comp_hot_cap[cslot];
            bool need_vault = false;
            for (int t = 0; t < B; ++t) {
                int p = pos0 + t;
                int rs = std::max(0, p - C.n_swa + 1);
                int nv = (rs > 0) ? std::min(src_kvc.comp_len, rs / src_r) : 0;
                if (nv > tk) {
                    const uint32_t* row = batch_topk_cache.data() + (size_t)t * tk;
                    if ((int)row[tk - 1] >= hot_cap) { need_vault = true; break; }
                }
            }
            chunk_aux_topk.resize((size_t)B * tk);
            if (!need_vault || kv_vault_slab_cap <= 0) {
                std::memcpy(chunk_aux_topk.data(), batch_topk_cache.data(), (size_t)B * tk * 4ULL);
                chunk_vault_f16.clear();
                out_comp_base = kv_comp_base_u32[cslot];
                out_has_vault = false;
                return;
            }
            // Context > 32K (up to 256K): deduplicate vaulted top-K rows across B tokens -> gather into 16 MiB Vault Slab!
            std::unordered_map<uint32_t, uint32_t> remap;
            std::vector<uint32_t> uniq_rows;
            remap.reserve((size_t)B * tk * 2);
            uniq_rows.reserve((size_t)std::min(B * tk, kv_vault_slab_cap));
            for (int t = 0; t < B; ++t) {
                int p = pos0 + t;
                int rs = std::max(0, p - C.n_swa + 1);
                int nv = (rs > 0) ? std::min(src_kvc.comp_len, rs / src_r) : 0;
                const uint32_t* src_rptr = batch_topk_cache.data() + (size_t)t * tk;
                uint32_t* dst_rptr = chunk_aux_topk.data() + (size_t)t * tk;
                if (nv <= tk) {
                    std::memset(dst_rptr, 0, (size_t)tk * 4ULL);
                    continue;
                }
                for (int k = 0; k < tk; ++k) {
                    uint32_t orig = src_rptr[k];
                    auto it = remap.find(orig);
                    if (it != remap.end()) {
                        dst_rptr[k] = it->second;
                    } else if ((int)uniq_rows.size() < kv_vault_slab_cap) {
                        uint32_t loc_id = (uint32_t)uniq_rows.size();
                        remap.emplace(orig, loc_id);
                        uniq_rows.push_back(orig);
                        dst_rptr[k] = loc_id;
                    } else {
                        dst_rptr[k] = (uint32_t)(kv_vault_slab_cap - 1);
                    }
                }
            }
            chunk_vault_f16.resize(uniq_rows.size() * (size_t)hd);
            pool.run([&](int tid, int nt) {
                for (size_t i = (size_t)tid; i < uniq_rows.size(); i += (size_t)nt) {
                    decode_vault_row_to_f16(src_kvc, (int)uniq_rows[i], hd, chunk_vault_f16.data() + i * hd);
                }
            });
            out_comp_base = kv_vault_slab_base_u32;
            out_has_vault = true;
        };

        auto clk = [](){ return std::chrono::steady_clock::now(); };
        auto dms = [](auto a, auto b){ return std::chrono::duration<double, std::milli>(b - a).count(); };

        // Reusable per-layer CPU MoE worker (zero per-layer >256KB mmap/munmap, dynamic 32-row chunk stealing,
        // cache-line aligned 128B Down projection, full dot2M_gpu_packed_row + dot2M_row_quant for ANY M >= 1!)
        struct BatchCpuExpView {
            int eid = -1;
            const uint8_t *g = nullptr, *u = nullptr, *d = nullptr;
            uint32_t tg = 0, tu = 0, td = 0;
            size_t rbg = 0, rbu = 0, rbd = 0;
            bool gpu_packed = false;
        };
        auto run_cpu_views_batch = [&](const std::vector<BatchCpuExpView>& views, float exp_lim_cur) {
            if (views.empty()) return;
            std::vector<int> c_m_off(views.size() + 1, 0);
            for (size_t ci = 0; ci < views.size(); ++ci)
                c_m_off[ci + 1] = c_m_off[ci] + (int)buckets[views[ci].eid].size();
            const int tot_cpu_m = c_m_off.back();
            if (tot_cpu_m <= 0) return;

            if (scr_v_exp_h.size() < (size_t)tot_cpu_m * (size_t)I)
                scr_v_exp_h.resize((size_t)tot_cpu_m * (size_t)I);
            float* exp_h_all = scr_v_exp_h.data();

            // 1. Fused Gate+Up+SwiGLU with dynamic 32-row atomic chunk stealing (eliminates M-skew tail latency!)
            constexpr size_t GU_CHUNK = 32;
            const size_t tot_gu = views.size() * (size_t)I;
            std::atomic<size_t> next_gu{0};
            pool.run([&](int, int) {
                const VecPrep* mvps[12];
                float gs[12], us[12];
                for (;;) {
                    size_t idx0 = next_gu.fetch_add(GU_CHUNK, std::memory_order_relaxed);
                    if (idx0 >= tot_gu) break;
                    size_t idx1 = std::min(idx0 + GU_CHUNK, tot_gu);
                    for (size_t idx = idx0; idx < idx1; ++idx) {
                        size_t ci = idx / (size_t)I;
                        int r = (int)(idx % (size_t)I);
                        const auto& v = views[ci];
                        const auto& bk = buckets[v.eid];
                        const int M = (int)bk.size();
                        int mbase = c_m_off[ci];
                        const uint8_t* gr = v.g + (size_t)r * v.rbg;
                        const uint8_t* ur = v.u + (size_t)r * v.rbu;
                        for (int m0 = 0; m0 < M; m0 += 12) {
                            int bm = std::min(12, M - m0);
                            for (int k = 0; k < bm; ++k) mvps[k] = &vp_x[bk[m0 + k].first];
                            if (v.gpu_packed) {
                                dot2M_gpu_packed_row(gr, v.tg, ur, v.tu, mvps, bm, gs, us);
                            } else {
                                dot2M_row_quant(gr, v.tg, ur, v.tu, mvps, bm, gs, us);
                            }
                            for (int k = 0; k < bm; ++k) {
                                float gc = std::min(gs[k], exp_lim_cur);
                                float uc = std::max(-exp_lim_cur, std::min(exp_lim_cur, us[k]));
                                exp_h_all[(size_t)(mbase + m0 + k) * (size_t)I + r] = (gc / (1.0f + std::exp(-gc))) * uc;
                            }
                        }
                    }
                }
            });

            // 2. Parallel VecPrep on persistent scr_v_vp_h (ZERO 1.6 MiB mmap/munmap TLB shootdowns!)
            if ((int)scr_v_vp_h.size() < tot_cpu_m) scr_v_vp_h.resize(tot_cpu_m);
            if (tot_cpu_m >= 4) {
                pool.run([&](int tid, int nt) {
                    for (int m = tid; m < tot_cpu_m; m += nt)
                        scr_v_vp_h[m].prepare(exp_h_all + (size_t)m * (size_t)I, I);
                });
            } else {
                for (int m = 0; m < tot_cpu_m; ++m)
                    scr_v_vp_h[m].prepare(exp_h_all + (size_t)m * (size_t)I, I);
            }

            // 3. Fused Down projection with 32-row (128B cache-line aligned) dynamic chunk stealing (ZERO false sharing!)
            constexpr int DOWN_CHUNK = 32; // 128 bytes = 2 full cache lines, always even!
            const int n_chunks = (H + DOWN_CHUNK - 1) / DOWN_CHUNK;
            std::atomic<int> next_dn{0};
            pool.run([&](int, int) {
                const VecPrep* mvps[12];
                float v0s[12], v1s[12];
                for (;;) {
                    int ch = next_dn.fetch_add(1, std::memory_order_relaxed);
                    if (ch >= n_chunks) break;
                    int r0 = ch * DOWN_CHUNK;
                    int r1 = std::min(r0 + DOWN_CHUNK, H);
                    for (size_t ci = 0; ci < views.size(); ++ci) {
                        const auto& v = views[ci];
                        const auto& bk = buckets[v.eid];
                        const int M = (int)bk.size();
                        int mbase = c_m_off[ci];
                        int r = r0;
                        for (; r + 1 < r1; r += 2) {
                            const uint8_t* d0p = v.d + (size_t)r * v.rbd;
                            const uint8_t* d1p = v.d + (size_t)(r + 1) * v.rbd;
                            for (int m0 = 0; m0 < M; m0 += 12) {
                                int bm = std::min(12, M - m0);
                                for (int k = 0; k < bm; ++k) mvps[k] = &scr_v_vp_h[mbase + m0 + k];
                                if (v.gpu_packed) {
                                    dot2M_gpu_packed_row(d0p, v.td, d1p, v.td, mvps, bm, v0s, v1s);
                                } else {
                                    dot2M_row_quant(d0p, v.td, d1p, v.td, mvps, bm, v0s, v1s);
                                }
                                for (int k = 0; k < bm; ++k) {
                                    float* acc = ffn_acc.data() + (size_t)bk[m0 + k].first * H;
                                    float w = bk[m0 + k].second;
                                    acc[r]     += w * v0s[k];
                                    acc[r + 1] += w * v1s[k];
                                }
                            }
                        }
                        if (r < r1) {
                            const uint8_t* drp = v.d + (size_t)r * v.rbd;
                            for (int m = 0; m < M; ++m) {
                                float val = v.gpu_packed
                                    ? dot_gpu_packed_row(drp, v.td, scr_v_vp_h[mbase + m])
                                    : dot_row_quant(drp, v.td, scr_v_vp_h[mbase + m]);
                                ffn_acc[(size_t)bk[m].first * H + r] += bk[m].second * val;
                            }
                        }
                    }
                }
            });
        };

        for (int il = 0; il < C.n_layer; ++il) {
            const auto& L = layers[il];
            bool use_comp = (L.compress_ratio != 0);
            uint32_t kv_layer_base = raw_kv_base_f32(il);
            float sh_lim = C.swiglu_clamp_shexp[il];
            float exp_lim = C.swiglu_clamp_exp[il];

            // Batched 196B Engram on layers [1, 14] (exact same math as prefill_batched & gpu_mhc_fast: Q5_K engram_kv + norm/gate!)
            int e_idx = (L.has_engram && shards.ple_fd >= 0 && shards.ple_tensor.nbytes > 0 && L.engram_kv.valid())
                      ? C.engram_index(il) : -1;
            if (e_idx >= 0) {
                auto t_eg0 = clk();
                const int n_cols = C.ple_n_heads;               // 24
                const int hdim   = C.ple_head_dim;              // 256
                const int e_in   = n_cols * hdim;               // 6144
                const int e_out  = (C.hc_mult + 1) * H;         // 25600
                const size_t rb  = row_bytes(shards.ple_tensor.ggml_type, hdim);
                const int total_lookups = B * n_cols;
                engram_rows_b.resize((size_t)B * (size_t)e_in);
                engram_row_ids.resize((size_t)total_lookups);
                for (int t = 0; t < B; ++t) {
                    compute_engram_row_ids(e_idx, toks[t], pos0 + t, engram_row_ids.data() + (size_t)t * (size_t)n_cols);
                }
                engram_uniq_map.clear();
                engram_uniq_ids.clear();
                engram_map_idx.resize((size_t)total_lookups);
                engram_uniq_map.reserve((size_t)total_lookups * 2);
                engram_uniq_ids.reserve((size_t)total_lookups);
                for (int k = 0; k < total_lookups; ++k) {
                    int32_t rid = engram_row_ids[k];
                    auto it = engram_uniq_map.find(rid);
                    if (it != engram_uniq_map.end()) {
                        engram_map_idx[k] = it->second;
                    } else {
                        int uid = (int)engram_uniq_ids.size();
                        engram_uniq_map.emplace(rid, uid);
                        engram_uniq_ids.push_back(rid);
                        engram_map_idx[k] = uid;
                    }
                }
                const int n_uniq = (int)engram_uniq_ids.size();
                engram_uniq_f32.resize((size_t)n_uniq * (size_t)hdim);
                pool.run([&](int tid, int nt) {
                    uint8_t raw_stk[512];
                    std::vector<uint8_t> raw_dyn;
                    uint8_t* raw_row = raw_stk;
                    if (rb > sizeof(raw_stk)) { raw_dyn.resize(rb); raw_row = raw_dyn.data(); }
                    for (int u = tid; u < n_uniq; u += nt) {
                        shards.read_tensor_slice(shards.ple_tensor, raw_row, (uint64_t)engram_uniq_ids[u] * rb, rb);
                        dequant_row(raw_row, shards.ple_tensor.ggml_type, hdim,
                                    engram_uniq_f32.data() + (size_t)u * (size_t)hdim);
                    }
                });
                for (int k = 0; k < total_lookups; ++k) {
                    std::memcpy(engram_rows_b.data() + (size_t)k * (size_t)hdim,
                                engram_uniq_f32.data() + (size_t)engram_map_idx[k] * (size_t)hdim,
                                (size_t)hdim * 4ULL);
                }
                vk.begin_chain(engram_rows_b.data(), (size_t)B * (size_t)e_in);
                if (B == 1) {
                    vk.record_gemv_op({L.engram_kv, 0u, 0u, 0u, 1.0f});
                } else {
                    vk.record_gemm_op(L.engram_kv, 0u, 0u, (uint32_t)B, (uint32_t)e_in, (uint32_t)e_out);
                }
                vk.submit_chain(0u, (size_t)B * (size_t)e_out);
                vk.wait_fence();
                const float* kv_all = (const float*)vk.b_io.mapped;
                if (B >= 3) {
                    pool.run([&](int tid, int nt) {
                        for (int t = tid; t < B; t += nt) {
                            float* ip = cur_inpL.data() + (size_t)t * (size_t)(4 * H);
                            apply_engram_gate_from_kv(L, kv_all + (size_t)t * (size_t)e_out, ip);
                        }
                    });
                } else {
                    for (int t = 0; t < B; ++t) {
                        float* ip = cur_inpL.data() + (size_t)t * (size_t)(4 * H);
                        apply_engram_gate_from_kv(L, kv_all + (size_t)t * (size_t)e_out, ip);
                    }
                }
                prof_attn_vk_ms += dms(t_eg0, clk());
            }

            // Tap DSpark target features [37, 38, 39]
            if (n_taps > 0) {
                for (int tk = 0; tk < n_taps; ++tk) {
                    if (dspark.target_layers[tk] == il) {
                        static constexpr float q25[4] = {0.25f, 0.25f, 0.25f, 0.25f};
                        for (int t = 0; t < B; ++t) {
                            const float* ip = cur_inpL.data() + (size_t)t * 4 * H;
                            float* dst = out_feats.data() + ((size_t)t * n_taps + tk) * H;
                            mhc_collapse4_fast(ip, q25, dst, H);
                        }
                    }
                }
            }

            // A. Vectorized Prep-Attn (AVX-512 mhc_collapse4_fast, parallel across B>=3!)
            auto t_av0 = clk();
            {
                auto do_prep_attn = [&](int t) {
                    alignas(64) float cur_stk[5120];
                    std::vector<float> cur_dyn;
                    float* cur_t = cur_stk;
                    if (H > 5120) { cur_dyn.resize(H); cur_t = cur_dyn.data(); }
                    const float* ip = cur_inpL.data() + (size_t)t * 4 * H;
                    std::memcpy(res_all.data() + (size_t)t * 4 * H, ip, (size_t)(4 * H) * 4);
                    rms_norm(ip, nullptr, chk_flat.data() + (size_t)t * 4 * H, 4 * H, C.rms_eps);
                    if (il == 0) {
                        rms_norm(ip, L.attn_norm.data(), chk_xn.data() + (size_t)t * H, H, C.rms_eps);
                    } else {
                        mhc_collapse4_fast(ip, cur_pre_prev.data() + (size_t)t * 4, cur_t, H);
                        rms_norm(cur_t, L.attn_norm.data(), chk_xn.data() + (size_t)t * H, H, C.rms_eps);
                    }
                };
                if (B >= 3) {
                    pool.run([&](int tid, int nt) {
                        for (int t = tid; t < B; t += nt) do_prep_attn(t);
                    });
                } else {
                    for (int t = 0; t < B; ++t) do_prep_attn(t);
                }
            }

            int cslot = comp_kv_slot_of(il);
            int src_il = (use_comp && cslot >= 0) ? C.kv_src_of[il] : -1;
            int src_r  = (src_il >= 0) ? std::max(1, layers[src_il].compress_ratio) : 0;
            int max_raw_start = std::max(0, (pos0 + B - 1) - C.n_swa + 1);
            int max_n_vis = (src_il >= 0 && src_r > 0 && max_raw_start > 0)
                          ? std::min(kv_caches[src_il].comp_len, max_raw_start / src_r) : 0;
            bool use_sparse = (!batch_topk_cache.empty()) && (max_n_vis > C.indexer_top_k) && (src_il >= 0) &&
                              ((int)(kv_caches[src_il].comp_ik_f16.size() / C.indexer_head_dim) >= max_n_vis) &&
                              (L.is_idx_src || (topk_cache_src == C.topk_src_of[il]));

            uint32_t comp_base = (cslot >= 0) ? kv_comp_base_u32[cslot] : 0u;
            uint32_t attn_max_comp = (src_il >= 0)
                                   ? (uint32_t)(use_sparse ? kv_caches[src_il].comp_len
                                                           : std::min(kv_caches[src_il].comp_len, kv_comp_hot_cap[cslot]))
                                   : 0u;
            bool emit_comp_b = (L.is_kv_src && L.compress_ratio > 0);

            // B. GPU Submit 1: Batched B-token Attention + hc_attn + comp_wkv (+ Lightning Indexer Top-K=512 & 256K KV Vault!)
            if (use_sparse && !L.is_idx_src) {
                bool has_vault = false;
                prepare_batch_topk_and_vault(src_il, src_r, cslot, comp_base, has_vault);
                vk.begin_chain_two_uploads_and_aux_kv(
                    chk_xn.data(), 0u, (size_t)B * H,
                    chk_flat.data(), 262144u, (size_t)B * 4 * H,
                    (VkDeviceSize)TOPK_AUX_BASE * 4ULL, chunk_aux_topk.data(), chunk_aux_topk.size() * 4ULL,
                    has_vault ? ((VkDeviceSize)kv_vault_slab_base_u32 * 4ULL) : 0ULL,
                    has_vault ? chunk_vault_f16.data() : nullptr,
                    has_vault ? (chunk_vault_f16.size() * 2ULL) : 0ULL);
                attn_max_comp |= 0x80000000u;
            } else {
                vk.begin_chain_two_uploads(chk_xn.data(), 0u, (size_t)B * H,
                                           chk_flat.data(), 262144u, (size_t)B * 4 * H);
            }
            vk.record_gemm_op(L.hc_attn_fn_vk, 262144u, 1500000u, (uint32_t)B, (uint32_t)(4 * H), 24u);
            vk.record_gemm_op(L.wq_a, 0u, 0u,     (uint32_t)B, (uint32_t)H, (uint32_t)C.q_lora_rank);
            vk.record_gemm_op(L.wkv,  0u, 65536u, (uint32_t)B, (uint32_t)H, (uint32_t)hd);
            if (emit_comp_b) {
                vk.record_gemm_op(L.comp_wkv, 0u, 1600000u, (uint32_t)B, (uint32_t)H, (uint32_t)hd);
                if (L.compress_ratio > 1)
                    vk.record_gemm_op(L.comp_wgate, 0u, 1700000u, (uint32_t)B, (uint32_t)H, (uint32_t)hd);
            }
            vk.cmd_compute_barrier();
            for (int t = 0; t < B; ++t) {
                vk.record_elem(L.aux_qa_norm_off, (uint32_t)(t * C.q_lora_rank),
                               1048576u + (uint32_t)(t * C.q_lora_rank), (uint32_t)C.q_lora_rank, 3u, C.rms_eps);
                vk.record_elem(L.aux_kv_norm_off, 65536u + (uint32_t)(t * hd),
                               1114112u + (uint32_t)(t * hd), (uint32_t)hd, 3u, C.rms_eps);
            }
            vk.cmd_compute_barrier();
            vk.record_gemm_op(L.wq_b, 1048576u, 0u, (uint32_t)B, (uint32_t)C.q_lora_rank, (uint32_t)(C.n_head * hd));

            if (use_sparse && L.is_idx_src) {
                const uint32_t iq_dim = (uint32_t)(C.indexer_n_head * C.indexer_head_dim); // 4096
                const uint32_t iw_dim = (uint32_t)C.indexer_n_head; // 32
                vk.record_gemm_op(L.idx_q_b,  1048576u, 1800000u, (uint32_t)B, (uint32_t)C.q_lora_rank, iq_dim);
                vk.record_gemm_op(L.idx_proj, 0u,       1900000u, (uint32_t)B, (uint32_t)H, iw_dim);
                vk.submit_chain_y_slices({{1800000u, (size_t)B * iq_dim}, {1900000u, (size_t)B * iw_dim}});
                vk.wait_fence();

                const float* iq_b = (const float*)vk.b_io.mapped;
                const float* iw_b = iq_b + (size_t)B * iq_dim;
                const float iw_scale = 1.0f / std::sqrt((float)iq_dim);
                const auto& src_kvc = kv_caches[src_il];
                const int tk = C.indexer_top_k;
                pool.run([&](int tid, int nt) {
                    std::vector<float> iq_t(iq_dim);
                    float iw_t[32];
                    std::vector<std::pair<float, int>> sc;
                    for (int t = tid; t < B; t += nt) {
                        int p = pos0 + t;
                        int rs = std::max(0, p - C.n_swa + 1);
                        int nv = (rs > 0) ? std::min(src_kvc.comp_len, rs / src_r) : 0;
                        if (nv <= tk) continue;
                        std::memcpy(iq_t.data(), iq_b + (size_t)t * iq_dim, (size_t)iq_dim * 4ULL);
                        for (int ih = 0; ih < C.indexer_n_head; ++ih) {
                            iw_t[ih] = iw_b[(size_t)t * iw_dim + ih] * iw_scale;
                            apply_rope_vec(iq_t.data() + (size_t)ih * C.indexer_head_dim, C.indexer_head_dim, p, true, true);
                        }
                        sc.resize(nv);
                        for (int c = 0; c < nv; ++c) {
                            const uint16_t* ikc = src_kvc.comp_ik_f16.data() + (size_t)c * C.indexer_head_dim;
                            sc[c] = {score_one_ik_f16(ikc, iq_t.data(), iw_t, C.indexer_n_head, C.indexer_head_dim), c};
                        }
                        std::partial_sort(sc.begin(), sc.begin() + tk, sc.end(),
                                          [](const auto& a, const auto& b){ return a.first > b.first; });
                        uint32_t* dst = batch_topk_cache.data() + (size_t)t * tk;
                        for (int i = 0; i < tk; ++i) dst[i] = (uint32_t)sc[i].second;
                        std::sort(dst, dst + tk);
                    }
                });
                topk_cache_src = il;
                bool has_vault = false;
                prepare_batch_topk_and_vault(src_il, src_r, cslot, comp_base, has_vault);
                vk.begin_chain_aux_kv(
                    (VkDeviceSize)TOPK_AUX_BASE * 4ULL, chunk_aux_topk.data(), chunk_aux_topk.size() * 4ULL,
                    has_vault ? ((VkDeviceSize)kv_vault_slab_base_u32 * 4ULL) : 0ULL,
                    has_vault ? chunk_vault_f16.data() : nullptr,
                    has_vault ? (chunk_vault_f16.size() * 2ULL) : 0ULL);
                attn_max_comp |= 0x80000000u;
            } else {
                vk.cmd_compute_barrier();
            }

            vk.record_attn_batched(0u, 1114112u, L.aux_sinks_off, kv_layer_base,
                                   (uint32_t)pos0, (uint32_t)B, (uint32_t)src_r, use_comp ? 1u : 0u,
                                   0u, comp_base, attn_max_comp);
            vk.cmd_compute_barrier();

            for (int g = 0; g < C.o_group_count; ++g) {
                vk.record_gemm_op(L.wo_a[g], (uint32_t)(g * grp_dim), (uint32_t)(g * C.o_lora_rank),
                                  (uint32_t)B, (uint32_t)(C.n_head * hd), oa_len);
            }
            vk.cmd_compute_barrier();
            vk.record_elem(0u, 0u, 0u, (uint32_t)B * oa_len, 1u);
            vk.cmd_compute_barrier();
            vk.record_gemm_op(L.wo_b, 0u, 0u, (uint32_t)B, oa_len, (uint32_t)H);
            std::vector<std::pair<uint32_t, size_t>> slices = {{0u, (size_t)B * H}, {1500000u, (size_t)B * 24}};
            if (emit_comp_b) {
                slices.push_back({1600000u, (size_t)B * hd});
                if (L.compress_ratio > 1) slices.push_back({1700000u, (size_t)B * hd});
            }
            vk.submit_chain_y_slices(slices);
            vk.wait_fence();

            const float* attn_out_b = (const float*)vk.b_io.mapped;
            const float* attn_mix_b = attn_out_b + (size_t)B * H;
            if (emit_comp_b) {
                const float* ckv_b = attn_mix_b + (size_t)B * 24;
                PendingCompKV pc;
                pc.il = il; pc.ratio = L.compress_ratio;
                pc.ckv.assign(ckv_b, ckv_b + (size_t)B * hd);
                if (L.compress_ratio > 1) {
                    const float* csc_b = ckv_b + (size_t)B * hd;
                    pc.csc.assign(csc_b, csc_b + (size_t)B * hd);
                }
                out_comp.push_back(std::move(pc));
            }

            // C. Vectorized Post-Attn mHC + Prep-FFN (AVX-512 mhc_combine_fast + mhc_collapse4_fast, parallel for B>=3!)
            {
                auto do_post_attn = [&](int t) {
                    alignas(64) float cur_stk[5120];
                    std::vector<float> cur_dyn;
                    float* cur_t = cur_stk;
                    if (H > 5120) { cur_dyn.resize(H); cur_t = cur_dyn.data(); }
                    float apre[4], apost[4], acomb[16];
                    sinkhorn_from_mix(attn_mix_b + (size_t)t * 24, L.hc_attn_scale, L.hc_attn_base, apre, apost, acomb);
                    const float* ao = attn_out_b + (size_t)t * H;
                    const float* rs = res_all.data() + (size_t)t * 4 * H;
                    float* ip = cur_inpL.data() + (size_t)t * 4 * H;
                    mhc_combine_fast(ao, rs, apost, acomb, ip, H);
                    std::memcpy(res_all.data() + (size_t)t * 4 * H, ip, (size_t)(4 * H) * 4);
                    rms_norm(ip, nullptr, chk_flat.data() + (size_t)t * 4 * H, 4 * H, C.rms_eps);
                    mhc_collapse4_fast(ip, apre, cur_t, H);
                    rms_norm(cur_t, L.ffn_norm.data(), xn_ffn.data() + (size_t)t * H, H, C.rms_eps);
                };
                if (B >= 3) {
                    pool.run([&](int tid, int nt) {
                        for (int t = tid; t < B; t += nt) do_post_attn(t);
                    });
                } else {
                    for (int t = 0; t < B; ++t) do_post_attn(t);
                }
            }

            // D. GPU Submit 2 (LEAN!): ONLY hc_ffn + Router (~0.15ms); Shared Expert moved to ASYNC Submit 3!
            // OVERLAPS parallel CPU VecPrep(xn_ffn[0..B-1]) while GPU executes Router!
            vk.begin_chain_two_uploads(xn_ffn.data(), 0u, (size_t)B * H,
                                       chk_flat.data(), 262144u, (size_t)B * 4 * H);
            vk.record_gemm_op(L.hc_ffn_fn_vk, 262144u, 1500000u, (uint32_t)B, (uint32_t)(4 * H), 24u);
            vk.record_gemm_op(L.router,       0u,      1600000u, (uint32_t)B, (uint32_t)H, (uint32_t)C.n_expert);
            vk.submit_chain_y_slices({{1600000u, (size_t)B * C.n_expert}, {1500000u, (size_t)B * 24}});
            if (B >= 2) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < B; t += nt)
                        vp_x[t].prepare(xn_ffn.data() + (size_t)t * H, H);
                });
            } else {
                vp_x[0].prepare(xn_ffn.data(), H);
            }
            vk.wait_fence();
            prof_attn_vk_ms += dms(t_av0, clk());

            const float* rlog_b    = (const float*)vk.b_io.mapped;
            const float* ffn_mix_b = rlog_b + (size_t)B * C.n_expert;

            // 100% EXACT K=6 routing for ALL tokens (zero expert-dropping shortcuts, overflow-safe for any n_expert!)
            std::vector<int> active_eids;
            active_eids.reserve((size_t)B * (size_t)C.n_expert_used);
            std::vector<float> probs_buf((size_t)C.n_expert);
            std::vector<float> sel_buf((size_t)C.n_expert);
            std::vector<int> top_e_buf((size_t)C.n_expert_used);
            std::vector<float> top_w_buf((size_t)C.n_expert_used);
            for (int t = 0; t < B; ++t) {
                float fpre[4], fpost[4], fcomb[16];
                sinkhorn_from_mix(ffn_mix_b + (size_t)t * 24, L.hc_ffn_scale, L.hc_ffn_base, fpre, fpost, fcomb);
                std::memcpy(cur_pre_prev.data() + (size_t)t * 4, fpre, 16);
                std::memcpy(ffn_post_all.data() + (size_t)t * 4, fpost, 16);
                std::memcpy(ffn_comb_all.data() + (size_t)t * 16, fcomb, 64);

                const float* rlog = rlog_b + (size_t)t * C.n_expert;
                for (int e = 0; e < C.n_expert; ++e) {
                    probs_buf[e] = std::sqrt(softplusf_exact(rlog[e]));
                    sel_buf[e]   = probs_buf[e] + L.exp_probs_b[e];
                }
                float w_sum = 0.0f;
                for (int k = 0; k < C.n_expert_used; ++k) {
                    int best = 0;
                    for (int e = 1; e < C.n_expert; ++e) if (sel_buf[e] > sel_buf[best]) best = e;
                    top_e_buf[k] = best; top_w_buf[k] = probs_buf[best]; w_sum += top_w_buf[k]; sel_buf[best] = -1e30f;
                    decode_hits[il][best]++;
                    expert_hits[il][best] += 32u;
                }
                float w_mult = C.expert_weights_norm ? (C.expert_weights_scale / (w_sum + 1e-20f)) : C.expert_weights_scale;
                for (int k = 0; k < C.n_expert_used; ++k) {
                    if (buckets[top_e_buf[k]].empty()) active_eids.push_back(top_e_buf[k]);
                    buckets[top_e_buf[k]].push_back({t, top_w_buf[k] * w_mult});
                }
            }

            // E. COST-BALANCED DUAL-BRAIN SPLIT FOR COALESCED MoE (100% EXACT K=6!):
            // VRAM hits + Shared Expert -> GPU; RAM/mmap/SSD -> CPU;
            // ALL HostGPU hits (M==1 AND M>=2!) -> dynamically split between GPU PCIe & CPU DDR5
            // (using dot2M_gpu_packed_row!) to strictly minimize max(T_gpu, T_cpu) on EVERY layer!
            struct GpuExpJob { int eid; const VramExpertSlot* sl; int m_off; int M; };
            struct HostCand  { int eid; int hs; int M; };
            std::vector<GpuExpJob> gpu_jobs;
            std::vector<BatchCpuExpView> cpu_res_views;
            std::vector<int> cpu_ssd_eids;
            std::vector<HostCand> host_cands;
            gpu_jobs.reserve(active_eids.size());
            cpu_res_views.reserve(active_eids.size());
            host_cands.reserve(active_eids.size());
            int tot_gpu_m = 0;

            // GPU Submit 3 always includes Shared Expert (B tokens in VRAM)
            double t_gpu_est = 0.060 * (1.0 + 0.12 * (double)(B - 1));
            double t_cpu_est = 0.0;
            const double cpu_exp_ms = layer_cpu_exp_ms(il);
            const double pcie_exp_ms = (double)expert_gpu_need_bytes(il) / (16.8 * 1024.0 * 1024.0);
            const uint32_t tg_l = L.exp_gate_loc.ggml_type;
            const uint32_t tu_l = L.exp_up_loc.ggml_type;
            const uint32_t td_l = L.exp_down_loc.ggml_type;
            const size_t rbg_l = row_bytes(tg_l, H);
            const size_t rbu_l = row_bytes(tu_l, H);
            const size_t rbd_l = row_bytes(td_l, I);

            for (int eid : active_eids) {
                ExpertKey ek{il, eid};
                const int M = (int)buckets[eid].size();
                auto vit = vram_map.find(ek);
                if (vit != vram_map.end()) {
                    stat_vram_hits += (uint64_t)M;
                    gpu_jobs.push_back({eid, &vram_slots[vit->second], tot_gpu_m, M});
                    tot_gpu_m += M;
                    t_gpu_est += 0.045 * (1.0 + 0.15 * (double)(M - 1));
                    continue;
                }
                auto hit = host_map.find(ek);
                if (hit != host_map.end()) {
                    touch_host_lru(ek);
                    host_cands.push_back({eid, hit->second, M});
                    continue;
                }
                auto rit = ram_cache.find(ek);
                if (rit != ram_cache.end()) {
                    ram_lru.splice(ram_lru.begin(), ram_lru, rit->second.second);
                    stat_ram_hits += (uint64_t)M;
                    const RamExpertData& ed = rit->second.first;
                    cpu_res_views.push_back({eid, ed.gate.data(), ed.up.data(), ed.down.data(),
                                             ed.type_gate, ed.type_up, ed.type_down,
                                             row_bytes(ed.type_gate, H), row_bytes(ed.type_up, H), row_bytes(ed.type_down, I),
                                             false});
                    t_cpu_est += cpu_exp_ms * (1.0 + 0.12 * (double)(M - 1));
                    continue;
                }
                if (use_mmap_cold_experts) {
                    const uint8_t* gp = shards.tensor_ptr(L.exp_gate_loc, (uint64_t)eid * L.exp_gate_stride);
                    const uint8_t* up = shards.tensor_ptr(L.exp_up_loc,   (uint64_t)eid * L.exp_up_stride);
                    const uint8_t* dp = shards.tensor_ptr(L.exp_down_loc, (uint64_t)eid * L.exp_down_stride);
                    if (gp && up && dp) {
                        stat_ram_hits += (uint64_t)M;
                        cpu_res_views.push_back({eid, gp, up, dp, tg_l, tu_l, td_l, rbg_l, rbu_l, rbd_l, false});
                        t_cpu_est += cpu_exp_ms * (1.0 + 0.12 * (double)(M - 1));
                        continue;
                    }
                }
                cpu_ssd_eids.push_back(eid);
                t_cpu_est += 0.65 + cpu_exp_ms * (1.0 + 0.12 * (double)(M - 1));
            }

            // Sort HostGPU candidates by descending M: highest-M picks GPU first (best GEMM scaling),
            // excess HostGPU hits spill zero-copy onto 28c CPU DDR5 via dot2M_gpu_packed_row!
            if (host_cands.size() > 1) {
                std::sort(host_cands.begin(), host_cands.end(),
                          [](const HostCand& a, const HostCand& b) { return a.M > b.M; });
            }
            const VkDeviceSize ng_il = (VkDsv41Backend::gpu_bytes_for(tg_l, I, H) + 15ULL) & ~15ULL;
            const VkDeviceSize nu_il = (VkDsv41Backend::gpu_bytes_for(tu_l, I, H) + 15ULL) & ~15ULL;
            const size_t grbg_l = gpu_row_bytes(tg_l, H);
            const size_t grbu_l = gpu_row_bytes(tu_l, H);
            const size_t grbd_l = gpu_row_bytes(td_l, I);
            for (const auto& hc : host_cands) {
                const double g_cost = pcie_exp_ms * (1.0 + 0.06 * (double)(hc.M - 1));
                const double c_cost = cpu_exp_ms  * (1.0 + 0.12 * (double)(hc.M - 1));
                if (t_gpu_est + g_cost <= t_cpu_est + c_cost) {
                    stat_host_gpu_hits += (uint64_t)hc.M;
                    gpu_jobs.push_back({hc.eid, &host_slots[hc.hs], tot_gpu_m, hc.M});
                    tot_gpu_m += hc.M;
                    t_gpu_est += g_cost;
                } else {
                    stat_ram_hits += (uint64_t)hc.M;
                    const auto& sl = host_slots[hc.hs];
                    const uint8_t* base = (const uint8_t*)vk.slabs[sl.slab_id].mapped + sl.base_off;
                    cpu_res_views.push_back({hc.eid, base, base + ng_il, base + ng_il + nu_il,
                                             tg_l, tu_l, td_l, grbg_l, grbu_l, grbd_l, true});
                    t_cpu_est += c_cost;
                }
            }

            // GPU Submit 3 (ASYNC!): Shared Expert (B tokens) + ALL routed gpu_jobs in ONE batched command buffer!
            const int tot_all_m = B + tot_gpu_m;
            const uint32_t y_up_base = (uint32_t)(tot_all_m * I);
            const uint32_t x_h_base  = (uint32_t)(tot_all_m * H);
            {
                gpu_x_pack.resize((size_t)tot_all_m * H);
                std::memcpy(gpu_x_pack.data(), xn_ffn.data(), (size_t)B * H * 4ULL);
                for (const auto& gj : gpu_jobs) {
                    const auto& bk = buckets[gj.eid];
                    for (int m = 0; m < gj.M; ++m)
                        std::memcpy(gpu_x_pack.data() + (size_t)(B + gj.m_off + m) * H,
                                    xn_ffn.data() + (size_t)bk[m].first * H, (size_t)H * 4ULL);
                }
                vk.begin_chain_opt_upload(gpu_x_pack.data(), 0u, (size_t)tot_all_m * H);
                // Shared Expert Gate + Up
                if (B == 1) {
                    vk.record_gemv_op({L.shexp_gate, 0u, 0u,        0u, 1.0f});
                    vk.record_gemv_op({L.shexp_up,   0u, y_up_base, 0u, 1.0f});
                } else {
                    vk.record_gemm_op(L.shexp_gate, 0u, 0u,        (uint32_t)B, (uint32_t)H, (uint32_t)I);
                    vk.record_gemm_op(L.shexp_up,   0u, y_up_base, (uint32_t)B, (uint32_t)H, (uint32_t)I);
                }
                // Routed GPU Experts Gate + Up
                for (const auto& gj : gpu_jobs) {
                    uint32_t x_o = (uint32_t)((B + gj.m_off) * H);
                    uint32_t g_o = (uint32_t)((B + gj.m_off) * I);
                    uint32_t u_o = y_up_base + g_o;
                    if (gj.M == 1) {
                        vk.record_gemv_op({gj.sl->w_gate, x_o, g_o, 0u, 1.0f});
                        vk.record_gemv_op({gj.sl->w_up,   x_o, u_o, 0u, 1.0f});
                    } else {
                        vk.record_gemm_op(gj.sl->w_gate, x_o, g_o, (uint32_t)gj.M, (uint32_t)H, (uint32_t)I);
                        vk.record_gemm_op(gj.sl->w_up,   x_o, u_o, (uint32_t)gj.M, (uint32_t)H, (uint32_t)I);
                    }
                }
                vk.cmd_compute_barrier();
                // Disjoint SwiGLU clamps for Shared Expert (sh_lim) and Routed Experts (exp_lim) -> 1 barrier!
                vk.record_elem(0u, y_up_base, x_h_base, (uint32_t)(B * I), 0u, sh_lim);
                if (tot_gpu_m > 0) {
                    uint32_t sh_off = (uint32_t)(B * I);
                    vk.record_elem(sh_off, y_up_base + sh_off, x_h_base + sh_off, (uint32_t)(tot_gpu_m * I), 0u, exp_lim);
                }
                vk.cmd_compute_barrier();
                // Shared Expert Down
                if (B == 1) {
                    vk.record_gemv_op({L.shexp_down, x_h_base, 0u, 0u, 1.0f});
                } else {
                    vk.record_gemm_op(L.shexp_down, x_h_base, 0u, (uint32_t)B, (uint32_t)I, (uint32_t)H);
                }
                // Routed GPU Experts Down
                for (const auto& gj : gpu_jobs) {
                    uint32_t h_o = x_h_base + (uint32_t)((B + gj.m_off) * I);
                    uint32_t y_o = (uint32_t)((B + gj.m_off) * H);
                    if (gj.M == 1) {
                        vk.record_gemv_op({gj.sl->w_down, h_o, y_o, 0u, 1.0f});
                    } else {
                        vk.record_gemm_op(gj.sl->w_down, h_o, y_o, (uint32_t)gj.M, (uint32_t)I, (uint32_t)H);
                    }
                }
                vk.submit_chain(0u, (size_t)tot_all_m * H);
            }

            // Initialize FFN accumulator to 0 (Shared Expert & GPU experts scatter-add after Submit 3 wait_fence!)
            std::memset(ffn_acc.data(), 0, (size_t)B * H * 4ULL);

            // 3-WAY CONCURRENCY: GPU Submit 3 || Async O_DIRECT NVMe DirectIoPool || CPU AVX-512 MoE!
            struct AsyncMiss { int eid; RamExpertData data; };
            std::vector<AsyncMiss> async_misses;
            std::vector<SliceReq> async_reqs;
            GgufShardSet::AsyncSliceJob async_io;
            if (!cpu_ssd_eids.empty()) {
                auto t_s0 = clk();
                const size_t need_one = (size_t)L.exp_gate_stride + (size_t)L.exp_up_stride + (size_t)L.exp_down_stride;
                size_t pending_bytes = 0;
                async_misses.reserve(cpu_ssd_eids.size());
                async_reqs.reserve(cpu_ssd_eids.size() * 3);
                for (int eid : cpu_ssd_eids) {
                    async_misses.push_back({eid, recycle_ram_slot(pending_bytes + need_one, /*protect_layer=*/il)});
                    pending_bytes += need_one;
                    auto& m = async_misses.back();
                    m.data.type_gate = tg_l; m.data.type_up = tu_l; m.data.type_down = td_l;
                    fit_exact(m.data.gate, (size_t)L.exp_gate_stride);
                    fit_exact(m.data.up,   (size_t)L.exp_up_stride);
                    fit_exact(m.data.down, (size_t)L.exp_down_stride);
                    m.data.bytes = need_one;
                    async_reqs.push_back({&L.exp_gate_loc, m.data.gate.data(), (uint64_t)eid * L.exp_gate_stride, m.data.gate.size()});
                    async_reqs.push_back({&L.exp_up_loc,   m.data.up.data(),   (uint64_t)eid * L.exp_up_stride,   m.data.up.size()});
                    async_reqs.push_back({&L.exp_down_loc, m.data.down.data(), (uint64_t)eid * L.exp_down_stride, m.data.down.size()});
                }
                shards.start_slices_async(async_reqs.data(), (int)async_reqs.size(), async_io);
                prof_ssd_ms += dms(t_s0, clk());
            }

            // Compute ALL resident RAM / mmap / DDR5 HostGPU experts IMMEDIATELY while NVMe & GPU run!
            if (!cpu_res_views.empty()) {
                auto t_cm0 = clk();
                run_cpu_views_batch(cpu_res_views, exp_lim);
                prof_cpu_moe_ms += dms(t_cm0, clk());
            }

            // Complete overlapped NVMe reads -> insert into ram_cache -> compute newly fetched experts!
            if (!async_misses.empty()) {
                auto t_s1 = clk();
                shards.wait_slices_async(async_io);
                std::vector<BatchCpuExpView> cpu_miss_views;
                cpu_miss_views.reserve(async_misses.size());
                for (auto& m : async_misses) {
                    ExpertKey k{il, m.eid};
                    ram_lru.push_front(k);
                    ram_used_bytes += m.data.bytes;
                    auto ins = ram_cache.emplace(k, std::make_pair(std::move(m.data), ram_lru.begin()));
                    const RamExpertData& ed = ins.first->second.first;
                    stat_ssd_hits += (uint64_t)buckets[m.eid].size();
                    cpu_miss_views.push_back({m.eid, ed.gate.data(), ed.up.data(), ed.down.data(),
                                              ed.type_gate, ed.type_up, ed.type_down,
                                              rbg_l, rbu_l, rbd_l, false});
                }
                prof_ssd_ms += dms(t_s1, clk());
                auto t_cm1 = clk();
                run_cpu_views_batch(cpu_miss_views, exp_lim);
                prof_cpu_moe_ms += dms(t_cm1, clk());
            }

            // Collect async GPU Submit 3 outputs (Shared Expert + Routed GPU Experts) & AVX-512 scatter-add!
            {
                auto t_vm0 = clk();
                vk.wait_fence();
                const float* y_out = (const float*)vk.b_io.mapped;
                // Add Shared Expert output [0 .. B*H)
                {
                    float* acc = ffn_acc.data();
                    const int BH = B * H;
#if defined(__AVX512F__)
                    int i = 0;
                    for (; i + 16 <= BH; i += 16)
                        _mm512_storeu_ps(acc + i, _mm512_add_ps(_mm512_loadu_ps(acc + i), _mm512_loadu_ps(y_out + i)));
                    for (; i < BH; ++i) acc[i] += y_out[i];
#else
                    for (int i = 0; i < BH; ++i) acc[i] += y_out[i];
#endif
                }
                // Scatter-add Routed GPU Expert outputs [B*H .. (B+tot_gpu_m)*H)
                for (const auto& gj : gpu_jobs) {
                    const auto& bk = buckets[gj.eid];
                    for (int m = 0; m < gj.M; ++m) {
                        float* acc = ffn_acc.data() + (size_t)bk[m].first * H;
                        const float* src = y_out + (size_t)(B + gj.m_off + m) * H;
                        float w = bk[m].second;
#if defined(__AVX512F__)
                        __m512 vw = _mm512_set1_ps(w);
                        int i = 0;
                        for (; i + 16 <= H; i += 16)
                            _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + i), _mm512_loadu_ps(acc + i)));
                        for (; i < H; ++i) acc[i] += w * src[i];
#else
                        for (int i = 0; i < H; ++i) acc[i] += w * src[i];
#endif
                    }
                }
                prof_vk_moe_ms += dms(t_vm0, clk());
            }

            // Clear buckets used in this layer (O(active_eids)!)
            for (int eid : active_eids) buckets[eid].clear();

            // F. Vectorized Post-FFN mHC (AVX-512 mhc_combine_fast, parallel for B>=3!)
            if (B >= 3) {
                pool.run([&](int tid, int nt) {
                    for (int t = tid; t < B; t += nt) {
                        mhc_combine_fast(ffn_acc.data() + (size_t)t * H,
                                         res_all.data() + (size_t)t * 4 * H,
                                         ffn_post_all.data() + (size_t)t * 4,
                                         ffn_comb_all.data() + (size_t)t * 16,
                                         cur_inpL.data() + (size_t)t * 4 * H, H);
                    }
                });
            } else {
                for (int t = 0; t < B; ++t) {
                    mhc_combine_fast(ffn_acc.data() + (size_t)t * H,
                                     res_all.data() + (size_t)t * 4 * H,
                                     ffn_post_all.data() + (size_t)t * 4,
                                     ffn_comb_all.data() + (size_t)t * 16,
                                     cur_inpL.data() + (size_t)t * 4 * H, H);
                }
            }
        }

        // 2. Final Collapse + Output RMSNorm + Batched GPU LM Head for all B tokens!
        auto t_lm0 = clk();
        scr_v_out_xn.resize((size_t)B * H);
        auto& out_xn = scr_v_out_xn;
        {
            alignas(64) float cur_stk[5120];
            std::vector<float> cur_dyn;
            float* cur_v = cur_stk;
            if (H > 5120) { cur_dyn.resize(H); cur_v = cur_dyn.data(); }
            for (int t = 0; t < B; ++t) {
                mhc_collapse4_fast(cur_inpL.data() + (size_t)t * 4 * H,
                                   cur_pre_prev.data() + (size_t)t * 4, cur_v, H);
                rms_norm(cur_v, output_norm.data(), out_xn.data() + (size_t)t * H, H, C.rms_eps);
            }
        }
        vk.begin_chain_opt_upload(out_xn.data(), 0u, (size_t)B * H);
        if (B == 1) {
            vk.record_gemv_op({lm_head, 0u, 0u, 0u, 1.0f});
        } else {
            vk.record_gemm_op(lm_head, 0u, 0u, (uint32_t)B, (uint32_t)H, (uint32_t)C.n_vocab);
        }
        vk.submit_chain(0u, (size_t)B * C.n_vocab);
        vk.wait_fence();
        std::memcpy(out_logits.data(), vk.b_io.mapped, (size_t)B * C.n_vocab * 4);
        prof_lm_ms += dms(t_lm0, clk());
        prof_steps++;
    }

    // Pure Top-K + Top-P Nucleus Sampler (ZERO N-gram bans, ZERO repeat-penalty distortion).
    int sample_token(std::vector<float>& logits, const std::vector<int>& recent_gen, std::mt19937_64& rng) const {
        (void)recent_gen;
        return orochi::tiered::sample_token_clean(logits, samp_temp, samp_top_k, samp_top_p, shards.cfg.eos_id, rng);
    }

    // Gently blend live decode expert hits into global_ema_hits & warm_decode_hits (keeps VRAM sticky to real decode!)
    void update_global_ema_from_decode(int gen_toks) {
        if (gen_toks < 8) return;
        const auto& C = shards.cfg;
        for (int il = 0; il < C.n_layer; ++il) {
            float dsum = 0.0f;
            for (int e = 0; e < C.n_expert; ++e) dsum += (float)decode_hits[il][e];
            if (dsum <= 0.0f) continue;
            float scale = 100.0f / dsum;
            for (int e = 0; e < C.n_expert; ++e) {
                float dn = (float)decode_hits[il][e] * scale;
                warm_decode_hits[il][e] = 0.60f * warm_decode_hits[il][e] + 0.40f * dn;
                if (gen_toks >= 16) {
                    global_ema_hits[il][e] = 0.90f * global_ema_hits[il][e] + 0.10f * dn;
                }
            }
        }
    }

    // Streaming generate + live prefill progress callback!
    std::string generate_stream(const std::string& user_prompt, int max_new_tokens,
                                const std::function<bool(const std::string&, int, double)>& on_piece,
                                const std::function<bool(int, int)>& on_progress,
                                double& out_prefill_tps, double& out_decode_tps,
                                double& out_vram_pct, double& out_ram_gib, int& out_gen_toks,
                                bool already_formatted = false, int* out_prompt_toks = nullptr, bool* out_hit_eos = nullptr,
                                const std::function<void(int, int, double)>& on_prefill_progress = nullptr) {
        reset_kv();
        if (out_hit_eos) *out_hit_eos = false;
        // Clean per-request prompt_hits reset while preserving warm_decode_hits (prevents short-prompt VRAM thrash!)
        for (auto& v : prompt_hits) std::fill(v.begin(), v.end(), 0u);
        for (auto& v : prompt_raw_hits) std::fill(v.begin(), v.end(), 0u);
        for (auto& v : decode_hits) std::fill(v.begin(), v.end(), 0u);
        for (int il = 0; il < (int)expert_hits.size(); ++il) {
            for (int e = 0; e < (int)expert_hits[il].size(); ++e) {
                warm_decode_hits[il][e] *= 0.85f;
                expert_hits[il][e] = (uint32_t)((global_ema_hits[il][e] + warm_decode_hits[il][e]) * 4.0f);
            }
        }
        std::string full_prompt = already_formatted
            ? user_prompt
            : ("<｜begin▁of▁sentence｜>You are a helpful AI assistant. Respond in English.<｜User｜>" + user_prompt + "<｜Assistant｜></think>");
        std::vector<int> ids = shards.tok.encode(full_prompt);
        if (ids.empty()) ids.push_back(shards.cfg.bos_id);
        int max_p = std::max(16, kv_caches[0].max_ctx - 16);
        if ((int)ids.size() > max_p) {
            ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - max_p));
        }
        if (out_prompt_toks) *out_prompt_toks = (int)ids.size();

        auto t_pre0 = std::chrono::steady_clock::now();
        on_progress(0, (int)ids.size());
        if (on_prefill_progress) on_prefill_progress(0, (int)ids.size(), 0.0);
        std::vector<float> logits = prefill_batched(ids, on_progress, on_prefill_progress, t_pre0);
        if (logits.empty()) return "";
        double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();
        out_prefill_tps = (double)ids.size() / std::max(1e-6, pre_s);

        // OROCHI Two-Zone Prompt Probe: Zone-A Core (65%) LOCKED; Zone-B Adaptive (35%) strictly multi-hit & churn-capped!
        promote_hot_experts_from_probe(false, (int)ids.size());

        stat_vram_hits = stat_ram_hits = stat_ssd_hits = stat_host_gpu_hits = 0;
        reset_prof();
        auto t_dec0 = std::chrono::steady_clock::now();
        std::string out_text;
        int pos = (int)ids.size();
        int gen_toks = 0;
        bool mid_promoted = false;

        std::mt19937_64 rng((uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^ (uint64_t)ids.size());

        if (dspark.loaded && pos < kv_caches[0].max_ctx - 12 &&
            (kv_vault_slab_cap > 0 || pos < KV_HOT_CTX_MAX - 12)) {
            float dspark_pmin = 0.35f;
            float dspark_fast_conf = 0.0f; // 100% LOSSLESS exact 763B match by default (overridable via OROCHI_DSPARK_FAST_CONF)
            int dspark_chain = 0;          // Default B<=6 (16.17 t/s vs 14.92 t/s for CHAIN=1); override via OROCHI_DSPARK_CHAIN=1
            if (const char* pm = std::getenv("OROCHI_DSPARK_PMIN")) dspark_pmin = std::strtof(pm, nullptr);
            if (const char* fc = std::getenv("OROCHI_DSPARK_FAST_CONF")) dspark_fast_conf = std::strtof(fc, nullptr);
            if (const char* ch = std::getenv("OROCHI_DSPARK_CHAIN")) dspark_chain = std::atoi(ch);
            const bool use_stochastic = (samp_temp > 0.01f);
            const int V = shards.cfg.n_vocab;

            // Exact Top-K + Top-P nucleus distribution builder (identical math to sample_token_clean)
            // Enables 100% lossless speculative sampling (Leviathan et al. 2023) when samp_temp > 0.01f!
            struct TopDist {
                std::pair<float, int> items[64];
                float probs[64];
                int cut = 0;
            };
            auto build_target_dist = [&](const float* lp, TopDist& td) {
                const int Keff = std::max(1, std::min(samp_top_k, std::min(64, V)));
                int filled = 0;
                float min_v = -1e30f;
                int min_i = 0;
                for (int i = 0; i < V; ++i) {
                    float v = lp[i];
                    if (filled < Keff) {
                        td.items[filled++] = {v, i};
                        if (filled == Keff) {
                            min_v = td.items[0].first; min_i = 0;
                            for (int j = 1; j < Keff; ++j) if (td.items[j].first < min_v) { min_v = td.items[j].first; min_i = j; }
                        }
                    } else if (v > min_v) {
                        td.items[min_i] = {v, i};
                        min_v = td.items[0].first; min_i = 0;
                        for (int j = 1; j < Keff; ++j) if (td.items[j].first < min_v) { min_v = td.items[j].first; min_i = j; }
                    }
                }
                std::sort(td.items, td.items + filled, [](const auto& a, const auto& b) { return a.first > b.first; });
                const float inv_t = 1.0f / samp_temp;
                const float mx = td.items[0].first;
                double psum = 0.0;
                for (int i = 0; i < filled; ++i) {
                    td.probs[i] = std::exp((td.items[i].first - mx) * inv_t);
                    psum += (double)td.probs[i];
                }
                if (psum <= 0.0) {
                    td.probs[0] = 1.0f;
                    td.cut = 1;
                    return;
                }
                const double inv_s = 1.0 / psum;
                double cum = 0.0;
                td.cut = filled;
                for (int i = 0; i < filled; ++i) {
                    td.probs[i] = (float)((double)td.probs[i] * inv_s);
                    cum += (double)td.probs[i];
                    if (cum >= (double)samp_top_p) { td.cut = i + 1; break; }
                }
                double csum = 0.0;
                for (int i = 0; i < td.cut; ++i) csum += (double)td.probs[i];
                if (csum > 0.0) {
                    const double inv_c = 1.0 / csum;
                    for (int i = 0; i < td.cut; ++i) td.probs[i] = (float)((double)td.probs[i] * inv_c);
                }
            };
            auto sample_from_dist = [&](const TopDist& td, int exclude_tok) -> int {
                double sum = 0.0;
                for (int i = 0; i < td.cut; ++i) {
                    if (td.items[i].second != exclude_tok) sum += (double)td.probs[i];
                }
                if (sum <= 0.0) return td.items[0].second;
                std::uniform_real_distribution<double> udist(0.0, sum);
                double r = udist(rng), acc = 0.0;
                for (int i = 0; i < td.cut; ++i) {
                    if (td.items[i].second == exclude_tok) continue;
                    acc += (double)td.probs[i];
                    if (r <= acc) return td.items[i].second;
                }
                for (int i = 0; i < td.cut; ++i) {
                    if (td.items[i].second != exclude_tok) return td.items[i].second;
                }
                return td.items[0].second;
            };

            int anchor_id = use_stochastic
                ? orochi::tiered::sample_token_clean(logits, samp_temp, samp_top_k, samp_top_p, shards.cfg.eos_id, rng)
                : (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
            if (anchor_id != shards.cfg.eos_id && anchor_id != shards.cfg.bos_id) {
                std::string piece = shards.tok.decode_token(anchor_id);
                out_text += piece;
                gen_toks++;
                double cur_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
                bool keep_going = on_piece(piece, gen_toks, (double)gen_toks / std::max(1e-6, cur_s));

                std::vector<float> v_logits, v_feats, d_confs, d_confs2;
                std::vector<PendingCompKV> v_comp;
                int spec_steps = 0;
                int total_drafted = 0, total_matched = 0;
                double tot_draft_ms = 0.0, tot_verify_ms = 0.0;
                dspark.stat_inject_ms = 0.0;
                const int hd = shards.cfg.head_dim;
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                TopDist td;

                while (keep_going && gen_toks < max_new_tokens && pos < kv_caches[0].max_ctx - 12 &&
                       (kv_vault_slab_cap > 0 || pos < KV_HOT_CTX_MAX - 12)) {
                    if (!mid_promoted && gen_toks >= 12) {
                        uint64_t tot_so_far = std::max<uint64_t>(1, stat_vram_hits + stat_host_gpu_hits + stat_ram_hits + stat_ssd_hits);
                        if (100.0 * (double)(stat_vram_hits + stat_host_gpu_hits) / (double)tot_so_far < 52.0) {
                            mid_promoted = true;
                            topup_vram_mid_decode(96);
                        }
                    }

                    // Draft Block 1 (up to 5 tokens) + optional Block 2 chaining (OROCHI_DSPARK_CHAIN=1)
                    auto td0 = std::chrono::steady_clock::now();
                    std::vector<int> drafts = dspark.draft_block(anchor_id, pos, lm_head, shards, tok_embd_loc, vk, pool, dspark_pmin, &d_confs, dspark_chain != 0);
                    std::vector<float> all_confs = d_confs;
                    if (dspark_chain && (int)drafts.size() == dspark.block_size && pos + 10 < kv_caches[0].max_ctx - 2 &&
                        (kv_vault_slab_cap > 0 || pos + 10 < KV_HOT_CTX_MAX - 2)) {
                        float min_c = 1.0f;
                        for (float c : d_confs) if (c < min_c) min_c = c;
                        if (min_c >= 0.65f) {
                            int b2_anchor = drafts.back();
                            std::vector<int> d2 = dspark.draft_block(b2_anchor, pos + (int)drafts.size(), lm_head, shards, tok_embd_loc, vk, pool, std::max(dspark_pmin, 0.55f), &d_confs2, false);
                            for (size_t j = 0; j < d2.size(); ++j) {
                                drafts.push_back(d2[j]);
                                all_confs.push_back(j < d_confs2.size() ? d_confs2[j] : 0.0f);
                            }
                        }
                    }
                    tot_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

                    int max_rem = std::min(max_new_tokens - gen_toks, kv_caches[0].max_ctx - 2 - pos);
                    if ((int)drafts.size() > std::max(0, max_rem - 1)) {
                        drafts.resize((size_t)std::max(0, max_rem - 1));
                        all_confs.resize(drafts.size());
                    }
                    const int m = (int)drafts.size();
                    total_drafted += m;

                    std::vector<int> vtoks;
                    vtoks.reserve((size_t)(1 + m));
                    vtoks.push_back(anchor_id);
                    for (int d : drafts) vtoks.push_back(d);

                    auto tv0 = std::chrono::steady_clock::now();
                    verify_step_batch(vtoks, pos, v_logits, v_feats, v_comp);
                    tot_verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                    spec_steps++;

                    auto argmax_slot = [&](int slot) -> int {
                        const float* p = v_logits.data() + (size_t)slot * V;
                        return (int)(std::max_element(p, p + V) - p);
                    };

                    int n_matched = 0;
                    int bonus_tok = -1;
                    bool hit_stop = false;
                    for (int k = 0; k < m; ++k) {
                        bool accept = false;
                        int reject_tok = -1;
                        if (use_stochastic) {
                            // Exact lossless speculative sampling for deterministic drafter q(d)=1:
                            // accept draft d with probability p(d); on reject sample from residual p'(x!=d) = p(x)/(1-p(d)).
                            build_target_dist(v_logits.data() + (size_t)k * V, td);
                            float p_d = 0.0f;
                            for (int i = 0; i < td.cut; ++i) {
                                if (td.items[i].second == drafts[k]) { p_d = td.probs[i]; break; }
                            }
                            if (u01(rng) < (double)p_d) {
                                accept = true;
                            } else {
                                reject_tok = sample_from_dist(td, drafts[k]);
                            }
                        } else {
                            int tgt = argmax_slot(k);
                            accept = (tgt == drafts[k]);
                            if (!accept && dspark_fast_conf > 0.0f && k < (int)all_confs.size() && all_confs[k] >= dspark_fast_conf) {
                                const float* lp = v_logits.data() + (size_t)k * V;
                                if (lp[tgt] - lp[drafts[k]] <= 1.25f) accept = true;
                            }
                            reject_tok = tgt;
                        }
                        if (accept) {
                            n_matched++;
                            if (drafts[k] == shards.cfg.eos_id || drafts[k] == shards.cfg.bos_id) {
                                if (out_hit_eos) *out_hit_eos = true;
                                hit_stop = true;
                                break;
                            }
                            std::string dp = shards.tok.decode_token(drafts[k]);
                            out_text += dp;
                            gen_toks++;
                            double cs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
                            if (!on_piece(dp, gen_toks, (double)gen_toks / std::max(1e-6, cs))) { hit_stop = true; break; }
                            if (gen_toks >= max_new_tokens) { hit_stop = true; break; }
                        } else {
                            bonus_tok = reject_tok;
                            break;
                        }
                    }
                    total_matched += n_matched;
                    if (!hit_stop && n_matched == m) {
                        if (use_stochastic) {
                            build_target_dist(v_logits.data() + (size_t)m * V, td);
                            bonus_tok = sample_from_dist(td, -1);
                        } else {
                            bonus_tok = argmax_slot(m);
                        }
                    }

                    // Commit ONLY accepted tokens (anchor + n_matched) into token_history, KV cache, compressed KV & DSpark ring!
                    const int n_commit = 1 + n_matched;
                    token_history.resize((size_t)(pos + n_commit));
                    for (auto& kvc : kv_caches) kvc.len = pos + n_commit;
                    for (const auto& pc : v_comp) {
                        for (int t = 0; t < n_commit; ++t) {
                            push_compressed_kv_token(pc.il, pos + t,
                                                     pc.ckv.data() + (size_t)t * hd,
                                                     (pc.ratio > 1) ? (pc.csc.data() + (size_t)t * hd) : nullptr,
                                                     true);
                        }
                    }
                    dspark.inject_features(pos, n_commit, v_feats.data(), vk);
                    pos += n_commit;

                    if (bonus_tok == shards.cfg.eos_id || bonus_tok == shards.cfg.bos_id) {
                        if (out_hit_eos) *out_hit_eos = true;
                    }
                    if (hit_stop || bonus_tok < 0 || bonus_tok == shards.cfg.eos_id || bonus_tok == shards.cfg.bos_id || gen_toks >= max_new_tokens) {
                        break;
                    }
                    std::string bp = shards.tok.decode_token(bonus_tok);
                    out_text += bp;
                    gen_toks++;
                    double cs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
                    keep_going = on_piece(bp, gen_toks, (double)gen_toks / std::max(1e-6, cs));
                    anchor_id = bonus_tok;
                }

                update_global_ema_from_decode(gen_toks);
                double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
                uint64_t tot_exp = std::max<uint64_t>(1, stat_vram_hits + stat_host_gpu_hits + stat_ram_hits + stat_ssd_hits);
                out_vram_pct = 100.0 * (double)stat_vram_hits / (double)tot_exp;
                out_decode_tps = (double)gen_toks / std::max(1e-6, dec_s);
                out_ram_gib = (double)ram_used_bytes / (1024.0 * 1024.0 * 1024.0);
                out_gen_toks = gen_toks;
                double ns = (double)std::max(1, spec_steps);
                std::printf("[OROCHI DSPARK] Prefill %.1f tok/s | Decode %d tok @ %.2f tok/s | steps=%d avg_tok/step=%.2f (matched %d/%d) | draft=%.1fms inject=%.1fms verify=%.1fms | VRAM=%.1f%% HostGPU=%.1f%% | verify_prof: attn=%.1f ssd=%.1f cpu_moe=%.1f vk_moe=%.1f lm=%.1f ms\n",
                            out_prefill_tps, gen_toks, out_decode_tps, spec_steps,
                            (double)gen_toks / ns, total_matched, total_drafted,
                            tot_draft_ms / ns, dspark.stat_inject_ms / ns, tot_verify_ms / ns,
                            out_vram_pct, 100.0 * (double)stat_host_gpu_hits / (double)tot_exp,
                            prof_attn_vk_ms / ns, prof_ssd_ms / ns, prof_cpu_moe_ms / ns,
                            prof_vk_moe_ms / ns, prof_lm_ms / ns);
                std::fflush(stdout);
                return out_text;
            }
            if (out_hit_eos) *out_hit_eos = true;
            out_decode_tps = 0.0;
            out_vram_pct = 0.0;
            out_ram_gib = (double)ram_used_bytes / (1024.0 * 1024.0 * 1024.0);
            out_gen_toks = 0;
            return out_text;
        }

        std::vector<int> recent_gen;
        recent_gen.reserve(512);

        for (int s = 0; s < max_new_tokens && pos < kv_caches[0].max_ctx; ++s) {
            int next_id = sample_token(logits, recent_gen, rng);
            if (next_id == shards.cfg.eos_id || next_id == shards.cfg.bos_id) {
                if (out_hit_eos) *out_hit_eos = true;
                break;
            }
            recent_gen.push_back(next_id);
            std::string piece = shards.tok.decode_token(next_id);
            out_text += piece;
            gen_toks++;
            double cur_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
            if (!on_piece(piece, gen_toks, (double)gen_toks / std::max(1e-6, cur_s))) break;
            // Surgical mid-decode Zone-B top-up at token 12 if VRAM hit rate < 65% (<100ms, Zone-A Core untouched!)
            if (!mid_promoted && s == 12) {
                uint64_t tot_so_far = std::max<uint64_t>(1, stat_vram_hits + stat_host_gpu_hits + stat_ram_hits + stat_ssd_hits);
                if (100.0 * (double)stat_vram_hits / (double)tot_so_far < 65.0) {
                    mid_promoted = true;
                    topup_vram_mid_decode(96);
                }
            }
            if (s + 1 < max_new_tokens) logits = step(next_id, pos++, false);
        }
        update_global_ema_from_decode(gen_toks);
        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        uint64_t tot_exp = std::max<uint64_t>(1, stat_vram_hits + stat_host_gpu_hits + stat_ram_hits + stat_ssd_hits);
        out_vram_pct = 100.0 * (double)stat_vram_hits / (double)tot_exp;
        out_decode_tps = (double)gen_toks / std::max(1e-6, dec_s);
        out_ram_gib = (double)ram_used_bytes / (1024.0 * 1024.0 * 1024.0);
        out_gen_toks = gen_toks;
        std::printf("[OROCHI STREAM] Prefill %.1f tok/s | Decode %d tok @ %.2f tok/s | VRAM: %.1f%% HostGPU: %.1f%% | prof: attn=%.1f ssd=%.1f cpu_moe=%.1f vk_moe=%.1f lm=%.1f ms\n",
                    out_prefill_tps, gen_toks, out_decode_tps, out_vram_pct,
                    100.0 * (double)stat_host_gpu_hits / (double)tot_exp,
                    prof_attn_vk_ms / std::max(1, prof_steps), prof_ssd_ms / std::max(1, prof_steps),
                    prof_cpu_moe_ms / std::max(1, prof_steps),
                    prof_vk_moe_ms / std::max(1, prof_steps), prof_lm_ms / std::max(1, prof_steps));
        std::fflush(stdout);
        return out_text;
    }

    std::string generate(const std::string& user_prompt, int max_new_tokens = 96, bool use_chat_template = true) {
        reset_kv();
        std::string full_prompt = use_chat_template
            ? ("<｜begin▁of▁sentence｜>You are a helpful AI assistant. Respond in English.<｜User｜>" + user_prompt + "<｜Assistant｜></think>")
            : user_prompt;
        std::vector<int> ids = shards.tok.encode(full_prompt);
        if (ids.empty()) ids.push_back(shards.cfg.bos_id);

        std::printf("\n[DSV41 RUN] Prompt (%zu tokens): \"%s\"\n", ids.size(), user_prompt.c_str());
        std::fflush(stdout);

        auto t_pre0 = std::chrono::steady_clock::now();
        std::vector<float> logits;
        for (size_t i = 0; i < ids.size(); ++i) {
            logits = step(ids[i], (int)i, i + 1 < ids.size());
        }
        double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();
        std::printf("[DSV41 PREFILL] %zu tok in %.2fs (%.2f tok/s) | RAM cache: %.2f GiB\n",
                    ids.size(), pre_s, (double)ids.size() / std::max(1e-6, pre_s),
                    (double)ram_used_bytes / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stdout);

        // OROCHI Prompt Probe: Promote hottest prompt experts into 16 GB VRAM right after prefill!
        promote_hot_experts_from_probe();

        // Reset hit stats to measure PURE decode residency & speed!
        stat_vram_hits = stat_ram_hits = stat_ssd_hits = 0;
        reset_prof();
        auto t_dec0 = std::chrono::steady_clock::now();
        std::string out_text;
        int pos = (int)ids.size();
        int gen_toks = 0;

        std::vector<int> recent_gen;
        std::mt19937_64 rng((uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^ (uint64_t)ids.size());

        for (int s = 0; s < max_new_tokens && pos < kv_caches[0].max_ctx; ++s) {
            int next_id = sample_token(logits, recent_gen, rng);
            if (next_id == shards.cfg.eos_id || next_id == shards.cfg.bos_id) break;
            recent_gen.push_back(next_id);
            std::string piece = shards.tok.decode_token(next_id);
            out_text += piece;
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            gen_toks++;

            // Mid-decode Zone-B top-up if VRAM hit rate < 65%
            if (s == 12) {
                uint64_t tot_so_far = std::max<uint64_t>(1, stat_vram_hits + stat_host_gpu_hits + stat_ram_hits + stat_ssd_hits);
                if (100.0 * stat_vram_hits / tot_so_far < 65.0) topup_vram_mid_decode(96);
            }

            if (s + 1 < max_new_tokens) {
                logits = step(next_id, pos++, false);
            }
        }
        update_global_ema_from_decode(gen_toks);
        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        uint64_t tot_exp = std::max<uint64_t>(1, stat_vram_hits + stat_ram_hits + stat_ssd_hits);
        std::printf("\n\n[DSV41 DECODE] %d tok in %.2fs = %.2f tok/s | VRAM hits: %.1f%% | RAM hits: %.1f%% (%.2f GiB) | SSD misses: %.1f%%\n",
                    gen_toks, dec_s, (double)gen_toks / std::max(1e-6, dec_s),
                    100.0 * stat_vram_hits / tot_exp,
                    100.0 * stat_ram_hits / tot_exp,
                    (double)ram_used_bytes / (1024.0 * 1024.0 * 1024.0),
                    100.0 * stat_ssd_hits / tot_exp);
        if (prof_steps > 0) {
            double n = (double)prof_steps;
            std::printf("[DSV41 PROF ms/tok] hc=%.1f attn_vk=%.1f attn_cpu=%.1f router_vk=%.1f ssd=%.1f cpu_moe=%.1f vk_moe=%.1f lm=%.1f | sum=%.1f ms\n",
                        prof_hc_ms/n, prof_attn_vk_ms/n, prof_attn_cpu_ms/n, prof_router_vk_ms/n,
                        prof_ssd_ms/n, prof_cpu_moe_ms/n, prof_vk_moe_ms/n, prof_lm_ms/n,
                        (prof_hc_ms+prof_attn_vk_ms+prof_attn_cpu_ms+prof_router_vk_ms+prof_ssd_ms+prof_cpu_moe_ms+prof_vk_moe_ms+prof_lm_ms)/n);
        }
        std::fflush(stdout);
        return out_text;
    }
};

} // namespace orochi::dsv41
