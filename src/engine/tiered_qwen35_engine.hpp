#pragma once
// tiered_qwen35_engine.hpp — Pure Vulkan 1.2 + AVX-512 4-Tier Engine for Qwen3.5-397B-A17B (qwen35moe)
// Zero CUDA · Zero Python · Exact K=10 Routed Experts · Native Q4_K/Q5_K/Q6_K/Q8_0/IQ2_XXS/IQ2_S
// Layer-Major Dual-Brain Prefill (B=64 Dense + Grouped GPU/CPU MoE + Sequential Async O_DIRECT)
// Strictly fits 16 GB consumer VRAM (<= 15.6 GiB) + 52 GB consumer RAM cap (VmRSS <= 52 GiB).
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
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <malloc.h>
#endif

namespace orochi::qwen35 {

using namespace orochi::dsv41;
using orochi::tiered::ExpertKey;
using orochi::tiered::ExpertKeyHash;

struct Q35Layer {
    bool is_full = false;
    int lin_idx = -1;
    int full_idx = -1;

    // Aux offsets in b_aux (float indices)
    uint32_t aux_in_norm = 0;
    uint32_t aux_post_norm = 0;
    uint32_t aux_conv_w = 0;      // [12288 * 4]
    uint32_t aux_dn_pack = 0;     // [ssm_a(64) | ssm_dt(64) | ssm_norm(128)]
    uint32_t aux_qkn_pack = 0;    // [q_norm(256) | k_norm(256) | rope_theta(1)]

    // KV/State offsets in b_kv (u32 indices)
    uint32_t kv_dn_state = 0;
    uint32_t kv_dn_conv = 0;
    uint32_t kv_full_base = 0;

    // Dense GPU matrices (100% exact native quant, ZERO double-quantization)
    VkMat w_qkv, w_z, w_alpha, w_beta, w_ssm_out;   // DeltaNet
    VkMat w_q, w_k, w_v, w_o;                       // Full Attention
    VkMat w_router;                                 // [512, 4096] BF16
    VkMat w_sh_gate, w_sh_up, w_sh_down;            // Shared expert (Q5_K / Q6_K)
    std::vector<float> sh_gate_inp;                 // [4096] F32 on CPU (16 KB/L)

    // Routed MoE tensor locations on NVMe (per-layer exact byte geometry -> mixed-quant safe!)
    TensorLoc gate_exps, up_exps, down_exps;
    size_t gate_raw_b = 0, up_raw_b = 0, down_raw_b = 0, raw_b = 0;
    size_t gate_gpu_b = 0, up_gpu_b = 0, down_gpu_b = 0, gpu_b = 0;
    uint32_t up_u32 = 0, dn_u32 = 0;
};

struct Q35RamExpert {
    std::vector<uint8_t> raw; // contiguous [gate_raw | up_raw | down_raw]
};

struct Q35Slot {
    int slab_id = -1;
    uint32_t off_u32 = 0;
    uint64_t off_bytes = 0;
    int owner_layer = -1;
    int owner_eid = -1;
};

class TieredQwen35Engine {
public:
    static constexpr int MAX_BATCH = 64;
    static constexpr int PREFILL_SUPER_CHUNK = 2048;
    static constexpr int PREFILL_BLK_EXPS = 32;
    static constexpr int MAX_MOE_WAVE_TOKS = 512;

    // Non-overlapping b_x / b_y regions for Dense B<=64 (b_x and b_y are 4M floats = 16 MB each)
    static constexpr uint32_t X_H    = 0u;        // [64, 4096]  = 262144
    static constexpr uint32_t X_XN   = 262144u;   // [64, 4096]  = 262144
    static constexpr uint32_t X_QKV  = 524288u;   // [64, 12288] = 786432
    static constexpr uint32_t X_AOUT = 1310720u;  // [64, 8192]  = 524288
    static constexpr uint32_t X_SWI  = 1835008u;  // [256, 1024] = 262144

    static constexpr uint32_t Y_PROJ = 0u;        // [64, 16384] = 1048576
    static constexpr uint32_t Y_AUX1 = 1048576u;  // [64, 8192]  = 524288
    static constexpr uint32_t Y_AUX2 = 1572864u;  // [64, 1024]  = 65536
    static constexpr uint32_t Y_ROUT = 1638400u;  // [64, 512]   = 32768
    static constexpr uint32_t Y_SUB  = 1671168u;  // [64, 4096]  = 262144

    // Dedicated b_x / b_y layout for batched MoE prefill waves (up to 512 token-slots/submit!)
    static constexpr uint32_t X_MOE_IN  = 0u;        // [512, 4096] = 2097152
    static constexpr uint32_t X_MOE_SWI = 2097152u;  // [512, 1024] = 524288
    static constexpr uint32_t Y_MOE_G   = 0u;        // [512, 1024] = 524288
    static constexpr uint32_t Y_MOE_U   = 524288u;   // [512, 1024] = 524288
    static constexpr uint32_t Y_MOE_OUT = 1048576u;  // [512, 4096] = 2097152

    GgufShardSet shards;
    VkDsv41Backend vk;
    CpuPool pool;

    std::vector<Q35Layer> layers;
    TensorLoc tok_embd_loc;
    VkMat lm_head;
    uint32_t aux_out_norm = 0;
    uint64_t kv_dn_total_bytes = 0;
    int max_ctx_limit = 32768;
    int n_lin = 0, n_full = 0;
    int eos_id2 = -1; // <|endoftext|>
    int eos_id3 = -1; // <|im_end|>
    bool in_boot_probe = false;

    // Max expert byte geometry across all 60 layers (slot stride)
    size_t exp_raw_bytes = 0;
    size_t exp_gpu_bytes = 0;
    size_t max_gate_raw_b = 0, max_up_raw_b = 0, max_down_raw_b = 0;

    // Reusable decode scratch (zero per-layer stack/heap churn!)
    std::vector<float> eval_mids;
    std::vector<VecPrep> eval_vms;
    std::vector<std::vector<uint8_t>> cold_scratch;

    // Tier-0 VRAM + Tier-1 Zero-Copy HostGPU expert slots
    std::vector<Q35Slot> vram_slots;
    std::vector<Q35Slot> host_slots;
    std::vector<int> scratch_slots; // tail 8 VRAM slots reused for GPU MoE prefill streaming
    int vram_protected_cnt = 0;
    int vram_clock_hand = 0;
    int host_clock_hand = 0;
    std::vector<std::vector<int>> exp_vram_slot;
    std::vector<std::vector<int>> exp_host_slot;
    std::vector<std::vector<uint32_t>> exp_hits;

    // Tier-1 CPU Raw RAM LRU Cache (strictly bounded, ZERO duplication with VRAM/HostGPU!)
    size_t ram_cap_bytes = (size_t)52ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t ram_used_bytes = 0;
    size_t ram_evict_cnt = 0;
    std::list<ExpertKey> ram_lru;
    struct RamEntry { Q35RamExpert data; std::list<ExpertKey>::iterator it; };
    std::unordered_map<ExpertKey, RamEntry, ExpertKeyHash> ram_cache;

    // Clean sampler settings (temp=0.2, top_p=0.95, top_k=20; ZERO repeat/N-gram hacks)
    float samp_temp = 0.2f;
    float samp_top_p = 0.95f;
    int   samp_top_k = 20;

    // Runtime stats
    uint64_t stat_vram_hits = 0, stat_host_hits = 0, stat_ram_hits = 0, stat_nvme_reads = 0;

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
              const unsigned char* qwen35_spv, unsigned int qwen35_len,
              int n_threads = 0,
              int max_ctx = 32768,
              const unsigned char* q2k_spv = nullptr, unsigned int q2k_len = 0,
              const unsigned char* q3k_spv = nullptr, unsigned int q3k_len = 0,
              const unsigned char* gemm_q2k_spv = nullptr, unsigned int gemm_q2k_len = 0,
              const unsigned char* gemm_q3k_spv = nullptr, unsigned int gemm_q3k_len = 0) {
        auto t0 = std::chrono::steady_clock::now();
        orochi::tiered::apply_ram_cap_mallopt();
        if (!shards.load(model_path, "none")) return false;
        const auto& C = shards.cfg;
        if (C.n_layer <= 0 || C.n_embd <= 0) return false;

        max_ctx = std::max(512, max_ctx);
        max_ctx_limit = max_ctx;

        if (const char* rc = std::getenv("OROCHI_RAM_CAP_MB")) {
            ram_cap_bytes = (size_t)std::max(1024, std::atoi(rc)) * 1024ULL * 1024ULL;
        }
        // Reserve 3.0 GiB strict headroom for Vulkan driver, glibc, tokenizer, & bounce buffers so VmRSS <= 52 GiB!
        const size_t proc_headroom = 3072ULL * 1024ULL * 1024ULL;
        if (ram_cap_bytes > proc_headroom + (4ULL << 30)) ram_cap_bytes -= proc_headroom;

        int nt = n_threads > 0 ? n_threads : std::max(1, (int)std::thread::hardware_concurrency());
        pool.init(nt);

        if (auto it = shards.tok.token_to_id.find("<|endoftext|>"); it != shards.tok.token_to_id.end()) {
            eos_id2 = it->second;
        }
        if (auto it = shards.tok.token_to_id.find("<|im_end|>"); it != shards.tok.token_to_id.end()) {
            eos_id3 = it->second;
        }

        n_lin = 0; n_full = 0;
        const int fai = std::max(1, C.full_attn_interval);
        for (int il = 0; il < C.n_layer; ++il) {
            if (((il + 1) % fai) == 0) n_full++; else n_lin++;
        }

        // Exact b_kv layout (DeltaNet FP32 state + conv1d state + Full-Attn FP16 KV)
        const int lin_c = C.ssm_group_count * C.ssm_state_size * 2 + C.ssm_inner_size;
        const uint64_t dn_state_u32 = (uint64_t)n_lin * (uint64_t)C.ssm_time_step_rank * 16384ULL;
        const uint64_t dn_conv_u32  = (uint64_t)n_lin * (uint64_t)lin_c * (uint64_t)C.ssm_conv_kernel;
        const uint64_t full_kv_u32  = (uint64_t)n_full * (uint64_t)max_ctx * (uint64_t)C.n_head_kv * 256ULL;
        kv_dn_total_bytes = (dn_state_u32 + dn_conv_u32) * 4ULL;
        const uint64_t total_kv_u32 = dn_state_u32 + dn_conv_u32 + full_kv_u32;
        if (total_kv_u32 > 0xFFFFFFFFULL) {
            std::fprintf(stderr, "[QWEN35 ERR] KV cache exceeds 16 GiB u32 index limit (max_ctx=%d)\n", max_ctx);
            return false;
        }
        VkDeviceSize kv_bytes = (VkDeviceSize)total_kv_u32 * 4ULL;

        if (!vk.init(q5k_spv, q5k_len, dense_spv, dense_len, q1_spv, q1_len, iq1s_spv, iq1s_len,
                     elem_spv, elem_len, attn_spv, attn_len, q4_spv, q4_len, iq_ext_spv, iq_ext_len,
                     mhc_spv, mhc_len, gemm_q4_spv, gemm_q4_len, gemm_dense_spv, gemm_dense_len,
                     gemm_iq_spv, gemm_iq_len, max_ctx, kv_bytes,
                     q2k_spv, q2k_len, q3k_spv, q3k_len, gemm_q2k_spv, gemm_q2k_len, gemm_q3k_spv, gemm_q3k_len)) {
            std::fprintf(stderr, "[QWEN35 ERR] Vulkan 1.2 init failed\n");
            return false;
        }
        if (!vk.init_qwen35_pipe(qwen35_spv, qwen35_len)) {
            std::fprintf(stderr, "[QWEN35 ERR] Failed to create Qwen3.5 compute pipeline\n");
            return false;
        }

        std::printf("[QWEN35] Loading Qwen3.5-397B-A17B (%dL = %d DeltaNet + %d FullAttn, H=%d, E=%d, K=%d, max_ctx=%d, threads=%d, RAM cap=%.1f GiB)...\n",
                    C.n_layer, n_lin, n_full, C.n_embd, C.n_expert, C.n_expert_used, max_ctx, nt,
                    (double)ram_cap_bytes / (1024.0 * 1024.0 * 1024.0));
        std::printf("[QWEN35 KV] b_kv=%.1f MiB VRAM (DeltaNet S+conv=%.1f MiB + %dx FullAttn FP16 @ %dK=%.1f MiB)\n",
                    (double)kv_bytes / (1024.0 * 1024.0),
                    (double)kv_dn_total_bytes / (1024.0 * 1024.0),
                    n_full, max_ctx / 1024, (double)(full_kv_u32 * 4ULL) / (1024.0 * 1024.0));
        std::fflush(stdout);

        {
            auto tit = shards.tensors.find("token_embd.weight");
            if (tit == shards.tensors.end()) {
                std::fprintf(stderr, "[QWEN35 ERR] Missing token_embd.weight\n");
                return false;
            }
            tok_embd_loc = tit->second;
        }
        std::vector<float> out_norm_f32;
        shards.read_tensor_f32("output_norm.weight", out_norm_f32);
        aux_out_norm = vk.upload_aux_f32(out_norm_f32);

        auto upload_mat = [&](const std::string& name, bool f32_to_bf16 = false) -> VkMat {
            auto it = shards.tensors.find(name);
            if (it == shards.tensors.end()) return {};
            const auto& loc = it->second;
            if (loc.dims.empty() || loc.dims[0] <= 0) return {};
            std::vector<uint8_t> raw;
            if (!shards.read_tensor_full(name, raw)) return {};
            uint32_t K = (uint32_t)loc.dims[0];
            uint32_t N = 1;
            for (size_t d = 1; d < loc.dims.size(); ++d) N *= (uint32_t)loc.dims[d];
            if (f32_to_bf16 && loc.ggml_type == GGML_F32) {
                size_t elems = (size_t)N * K;
                std::vector<uint16_t> bf(elems);
                const uint32_t* fp = (const uint32_t*)raw.data();
                for (size_t i = 0; i < elems; ++i)
                    bf[i] = (uint16_t)((fp[i] + 0x7FFFu + ((fp[i] >> 16) & 1u)) >> 16);
                return vk.upload_dense_mat((const uint8_t*)bf.data(), GGML_BF16, N, K, false);
            }
            return vk.upload_dense_mat(raw.data(), loc.ggml_type, N, K, false);
        };

        lm_head = upload_mat("output.weight");
        if (!lm_head.valid()) {
            std::fprintf(stderr, "[QWEN35 ERR] Failed uploading output.weight\n");
            return false;
        }

        layers.resize(C.n_layer);
        int li_cur = 0, fi_cur = 0;
        for (int il = 0; il < C.n_layer; ++il) {
            auto& L = layers[il];
            std::string p = "blk." + std::to_string(il) + ".";
            L.is_full = (((il + 1) % fai) == 0);

            std::vector<float> tmp;
            shards.read_tensor_f32(p + "attn_norm.weight", tmp);
            L.aux_in_norm = vk.upload_aux_f32(tmp);
            shards.read_tensor_f32(p + "post_attention_norm.weight", tmp);
            L.aux_post_norm = vk.upload_aux_f32(tmp);

            if (!L.is_full) {
                L.lin_idx = li_cur++;
                L.kv_dn_state = (uint32_t)((uint64_t)L.lin_idx * (uint64_t)C.ssm_time_step_rank * 16384ULL);
                L.kv_dn_conv  = (uint32_t)(dn_state_u32 + (uint64_t)L.lin_idx * (uint64_t)lin_c * (uint64_t)C.ssm_conv_kernel);

                L.w_qkv     = upload_mat(p + "attn_qkv.weight");
                L.w_z       = upload_mat(p + "attn_gate.weight");
                L.w_alpha   = upload_mat(p + "ssm_alpha.weight");
                L.w_beta    = upload_mat(p + "ssm_beta.weight");
                L.w_ssm_out = upload_mat(p + "ssm_out.weight");

                shards.read_tensor_f32(p + "ssm_conv1d.weight", tmp);
                L.aux_conv_w = vk.upload_aux_f32(tmp);

                std::vector<float> sa, sdt, sn;
                shards.read_tensor_f32(p + "ssm_a", sa);
                shards.read_tensor_f32(p + "ssm_dt.bias", sdt);
                shards.read_tensor_f32(p + "ssm_norm.weight", sn);
                std::vector<float> pack;
                pack.reserve(sa.size() + sdt.size() + sn.size());
                pack.insert(pack.end(), sa.begin(), sa.end());
                pack.insert(pack.end(), sdt.begin(), sdt.end());
                pack.insert(pack.end(), sn.begin(), sn.end());
                L.aux_dn_pack = vk.upload_aux_f32(pack);
            } else {
                L.full_idx = fi_cur++;
                L.kv_full_base = (uint32_t)(dn_state_u32 + dn_conv_u32 +
                                            (uint64_t)L.full_idx * (uint64_t)max_ctx * (uint64_t)C.n_head_kv * 256ULL);

                L.w_q = upload_mat(p + "attn_q.weight");
                L.w_k = upload_mat(p + "attn_k.weight");
                L.w_v = upload_mat(p + "attn_v.weight");
                L.w_o = upload_mat(p + "attn_output.weight");

                std::vector<float> qn, kn;
                shards.read_tensor_f32(p + "attn_q_norm.weight", qn);
                shards.read_tensor_f32(p + "attn_k_norm.weight", kn);
                std::vector<float> pack;
                pack.reserve(qn.size() + kn.size() + 1);
                pack.insert(pack.end(), qn.begin(), qn.end());
                pack.insert(pack.end(), kn.begin(), kn.end());
                pack.push_back(C.rope_freq_base);
                L.aux_qkn_pack = vk.upload_aux_f32(pack);
            }

            L.w_router  = upload_mat(p + "ffn_gate_inp.weight", true);
            L.w_sh_gate = upload_mat(p + "ffn_gate_shexp.weight");
            L.w_sh_up   = upload_mat(p + "ffn_up_shexp.weight");
            L.w_sh_down = upload_mat(p + "ffn_down_shexp.weight");
            shards.read_tensor_f32(p + "ffn_gate_inp_shexp.weight", L.sh_gate_inp);

            {
                auto itg = shards.tensors.find(p + "ffn_gate_exps.weight");
                auto itu = shards.tensors.find(p + "ffn_up_exps.weight");
                auto itd = shards.tensors.find(p + "ffn_down_exps.weight");
                if (itg == shards.tensors.end() || itu == shards.tensors.end() || itd == shards.tensors.end()) {
                    std::fprintf(stderr, "[QWEN35 ERR] Missing routed expert tensors on blk.%d\n", il);
                    return false;
                }
                L.gate_exps = itg->second;
                L.up_exps   = itu->second;
                L.down_exps = itd->second;
            }
            L.gate_raw_b = row_bytes(L.gate_exps.ggml_type, C.n_embd) * (size_t)C.n_ff_exp;
            L.up_raw_b   = row_bytes(L.up_exps.ggml_type,   C.n_embd) * (size_t)C.n_ff_exp;
            L.down_raw_b = row_bytes(L.down_exps.ggml_type, C.n_ff_exp) * (size_t)C.n_embd;
            L.raw_b      = L.gate_raw_b + L.up_raw_b + L.down_raw_b;
            L.gate_gpu_b = (VkDsv41Backend::gpu_bytes_for(L.gate_exps.ggml_type, (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd) + 63ULL) & ~63ULL;
            L.up_gpu_b   = (VkDsv41Backend::gpu_bytes_for(L.up_exps.ggml_type,   (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd) + 63ULL) & ~63ULL;
            L.down_gpu_b = (VkDsv41Backend::gpu_bytes_for(L.down_exps.ggml_type, (uint32_t)C.n_embd,   (uint32_t)C.n_ff_exp) + 63ULL) & ~63ULL;
            L.gpu_b      = L.gate_gpu_b + L.up_gpu_b + L.down_gpu_b;
            L.up_u32     = (uint32_t)(L.gate_gpu_b >> 2);
            L.dn_u32     = (uint32_t)((L.gate_gpu_b + L.up_gpu_b) >> 2);

            if ((il + 1) % 20 == 0) {
                std::printf("[QWEN35] Uploaded dense layers %d/%d (VRAM=%.2f GiB)...\n",
                            il + 1, C.n_layer, (double)vk.allocated_vram_bytes / (1024.0 * 1024.0 * 1024.0));
                std::fflush(stdout);
            }
        }

        exp_raw_bytes = 0; exp_gpu_bytes = 0;
        max_gate_raw_b = max_up_raw_b = max_down_raw_b = 0;
        for (const auto& L : layers) {
            exp_raw_bytes  = std::max(exp_raw_bytes,  L.raw_b);
            exp_gpu_bytes  = std::max(exp_gpu_bytes,  L.gpu_b);
            max_gate_raw_b = std::max(max_gate_raw_b, L.gate_raw_b);
            max_up_raw_b   = std::max(max_up_raw_b,   L.up_raw_b);
            max_down_raw_b = std::max(max_down_raw_b, L.down_raw_b);
        }
        eval_vms.resize((size_t)std::max(16, C.n_expert_used));
        cold_scratch.resize((size_t)std::max(16, C.n_expert_used));
        if (exp_gpu_bytes == 0 || exp_raw_bytes == 0) {
            std::fprintf(stderr, "[QWEN35 ERR] Invalid expert geometry (raw=%zu, gpu=%zu)\n", exp_raw_bytes, exp_gpu_bytes);
            return false;
        }

        exp_vram_slot.assign(C.n_layer, std::vector<int>(C.n_expert, -1));
        exp_host_slot.assign(C.n_layer, std::vector<int>(C.n_expert, -1));
        exp_hits.assign(C.n_layer, std::vector<uint32_t>(C.n_expert, 0));

        // Allocate Tier-0 VRAM Expert Slabs (strictly <= 15.32 GiB allocated so nvidia-smi <= 15.6 GiB!)
        uint64_t vram_ceil = (uint64_t)(15.32 * 1024.0 * 1024.0 * 1024.0);
        if (vk.total_vram_bytes > (640ULL << 20)) {
            vram_ceil = std::min<uint64_t>(vram_ceil, vk.total_vram_bytes - (640ULL << 20));
        }
        uint64_t free_vram = (vram_ceil > vk.allocated_vram_bytes) ? (vram_ceil - vk.allocated_vram_bytes) : 0ULL;
        while (free_vram >= (uint64_t)exp_gpu_bytes * 16ULL) {
            VkDeviceSize ssz = std::min<VkDeviceSize>((VkDeviceSize)free_vram, (VkDeviceSize)2048ULL * 1024ULL * 1024ULL);
            size_t cnt = (size_t)(ssz / exp_gpu_bytes);
            if (cnt == 0) break;
            VkDeviceSize alloc_sz = (VkDeviceSize)cnt * exp_gpu_bytes;
            int sid = vk.alloc_slab(alloc_sz);
            if (sid < 0) break;
            for (size_t k = 0; k < cnt; ++k) {
                Q35Slot sl;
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
        // Reserve tail 8 adaptive VRAM slots as prefill scratch slots (refilled after prefill!)
        int n_sc = std::min(8, std::max(0, (int)vram_slots.size() - vram_protected_cnt));
        scratch_slots.clear();
        for (int i = 0; i < n_sc; ++i) scratch_slots.push_back((int)vram_slots.size() - 1 - i);

        // Allocate Tier-1 Zero-Copy HOST_CACHED HostGPU Slabs (~20 GiB inside ram_cap_bytes, zero RAM duplication!)
        // Readable by BOTH Vulkan GPU (PCIe zero-copy) AND Zen 5 CPU (55 GB/s DDR5 AVX-512)!
        size_t host_budget = std::min<size_t>((size_t)(20ULL << 30), (ram_cap_bytes * 42ULL) / 100ULL);
        size_t host_alloc = 0;
        VkDeviceSize h_chunk = (VkDeviceSize)1800ULL * 1024ULL * 1024ULL;
        while (host_alloc + exp_gpu_bytes * 64ULL <= host_budget) {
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
                Q35Slot sl;
                sl.slab_id = sid;
                sl.off_bytes = (uint64_t)k * exp_gpu_bytes;
                sl.off_u32 = (uint32_t)(sl.off_bytes >> 2);
                host_slots.push_back(sl);
            }
            host_alloc += (size_t)alloc_sz;
        }
        if (ram_cap_bytes > host_alloc) ram_cap_bytes -= host_alloc;

        double cold_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[QWEN35 LOAD] Cold load=%.2fs | VRAM=%.2f/%.2f GiB | Tier-0 VRAM=%zu experts | Tier-1 HostGPU=%zu experts (%.2f GiB) | Tier-1 RAM cap=%.2f GiB (~%zu experts)\n",
                    cold_s, (double)vk.allocated_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                    (double)vk.total_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                    vram_slots.size(), host_slots.size(), (double)host_alloc / (1024.0 * 1024.0 * 1024.0),
                    (double)ram_cap_bytes / (1024.0 * 1024.0 * 1024.0), ram_cap_bytes / std::max<size_t>(1, exp_raw_bytes));
        std::fflush(stdout);

        reset_state();

        double probe_s = 0.0;
        bool skip_probe = (std::getenv("OROCHI_NO_BOOT_PROBE") && std::atoi(std::getenv("OROCHI_NO_BOOT_PROBE")) != 0);
        if (!skip_probe && !vram_slots.empty()) {
            probe_s = run_boot_probe();
        }
        double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[QWEN35 READY] Cold load=%.2fs | Warm probe=%.2fs | Total launch=%.2fs | VRAM=%zu experts | HostGPU=%zu experts | RAM=%zu experts | VmRSS=%.2f GiB\n",
                    cold_s, probe_s, total_s, vram_slots.size(), host_slots.size(), ram_cache.size(),
                    orochi::tiered::current_rss_gib());
        std::fflush(stdout);
        return true;
    }

    void reset_state() {
        if (kv_dn_total_bytes > 0) vk.zero_kv_range(0, kv_dn_total_bytes);
    }

    void load_token_embd(int tok_id, float* dst) const {
        const int H = shards.cfg.n_embd;
        if (tok_id < 0 || tok_id >= shards.cfg.n_vocab) tok_id = 0;
        size_t rb = row_bytes(tok_embd_loc.ggml_type, H);
        std::vector<uint8_t> raw(rb);
        shards.read_tensor_slice(tok_embd_loc, raw.data(), (uint64_t)tok_id * rb, rb);
        dequant_row(raw.data(), tok_embd_loc.ggml_type, H, dst);
    }

    void erase_from_ram_cache(int il, int eid) {
        auto it = ram_cache.find(ExpertKey{il, eid});
        if (it == ram_cache.end()) return;
        ram_used_bytes = (ram_used_bytes >= it->second.data.raw.size()) ? (ram_used_bytes - it->second.data.raw.size()) : 0;
        ram_lru.erase(it->second.it);
        ram_cache.erase(it);
        ram_evict_cnt++;
    }

    const uint8_t* admit_ram_expert(int il, int eid, Q35RamExpert&& exp) {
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
                ram_used_bytes = (ram_used_bytes >= oit->second.data.raw.size()) ? (ram_used_bytes - oit->second.data.raw.size()) : 0;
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
        Q35RamExpert exp;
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

    // Parallel NVMe prefetch with 2-hit TinyLFU admission: never lets 1-hit cold reads evict hot RAM experts!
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
        std::vector<Q35RamExpert> admit_bufs(misses.size());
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
        const auto& C = shards.cfg;
        const auto& L = layers[il];
        VkDsv41Backend::repack_for_gpu_into(gp, L.gate_exps.ggml_type, (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd, dst);
        VkDsv41Backend::repack_for_gpu_into(up, L.up_exps.ggml_type,   (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd, dst + L.gate_gpu_b);
        VkDsv41Backend::repack_for_gpu_into(dp, L.down_exps.ggml_type, (uint32_t)C.n_embd,   (uint32_t)C.n_ff_exp, dst + L.gate_gpu_b + L.up_gpu_b);
    }

    void repack_expert_to_gpu_buf(int il, const uint8_t* raw, uint8_t* dst) const {
        const auto& L = layers[il];
        repack_expert_to_gpu_buf(il, raw, raw + L.gate_raw_b, raw + L.gate_raw_b + L.up_raw_b, dst);
    }

    // Batch-upload (il, eid, slot_idx) pairs into Tier-0 VRAM via parallel CPU repack + 128 MB b_stage DMA!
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
            // Zero duplication: release both RAM cache AND HostGPU slot for experts now resident in VRAM!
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

    // Batch-promote RAM experts into Tier-1 Zero-Copy HostGPU slabs (parallel repack + erase RAM copy!)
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

    // Fused 2-barrier AVX-512 evaluation of ALL CPU experts for a layer simultaneously!
    struct CpuDecodeJob {
        int eid = -1;
        int host_slot = -1;
        float wt = 0.0f;
    };

    void eval_cpu_experts_fused(int il, const CpuDecodeJob* jobs, int n_jobs,
                                const VecPrep& vp_h, float* acc_h,
                                const std::unordered_map<int, const uint8_t*>* cold_ptrs = nullptr) {
        const auto& C = shards.cfg;
        const auto& L = layers[il];
        const int H = C.n_embd, MI = C.n_ff_exp;
        if (n_jobs <= 0) return;
        if (n_jobs > 16) n_jobs = 16;
        if ((int)eval_vms.size() < n_jobs) eval_vms.resize((size_t)n_jobs);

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

        // Pass 1: Fused Gate+Up+SwiGLU across ALL (n_jobs * MI) rows in ONE CpuPool barrier!
        if (eval_mids.size() < (size_t)n_jobs * MI) eval_mids.resize((size_t)n_jobs * MI);
        float* mids = eval_mids.data();
        const int total_rows = n_jobs * MI;
        const uint32_t tg = L.gate_exps.ggml_type, tu = L.up_exps.ggml_type, td = L.down_exps.ggml_type;
        pool.run([&](int tid, int nt) {
            int r0 = (tid * total_rows) / nt;
            int r1 = ((tid + 1) * total_rows) / nt;
            for (int idx = r0; idx < r1; ++idx) {
                int j = idx / MI;
                int r = idx % MI;
                const auto& jp = jps[j];
                float gv, uv;
                if (jp.gpu_packed) {
                    dot2_gpu_packed_row(jp.gp + (size_t)r * jp.grb, tg,
                                        jp.up + (size_t)r * jp.urb, tu, vp_h, gv, uv);
                } else {
                    dot2_row_quant(jp.gp + (size_t)r * jp.grb, tg,
                                   jp.up + (size_t)r * jp.urb, tu, vp_h, gv, uv);
                }
                mids[idx] = (gv / (1.0f + std::exp(-gv))) * uv;
            }
        });

        for (int j = 0; j < n_jobs; ++j) eval_vms[j].prepare(mids + (size_t)j * MI, MI);

        // Pass 2: Down projection + weighted sum across ALL H/2 output pairs in ONE CpuPool barrier!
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
                    if (jp.gpu_packed) {
                        dot2_gpu_packed_row(jp.dp + (size_t)r * jp.drb, td,
                                            jp.dp + (size_t)(r + 1) * jp.drb, td, eval_vms[j], d0, d1);
                    } else {
                        dot2_row_quant(jp.dp + (size_t)r * jp.drb, td,
                                       jp.dp + (size_t)(r + 1) * jp.drb, td, eval_vms[j], d0, d1);
                    }
                    a0 += jp.wt * d0;
                    a1 += jp.wt * d1;
                }
                acc_h[r]     = a0;
                acc_h[r + 1] = a1;
            }
        });
    }

    // Exact Softmax Top-K Router (K=10, norm_topk_prob=true, matching llama.cpp qwen35moe)
    void route_topk(const float* rlog, int& out_n, int out_ids[16], float out_wts[16]) const {
        const int NE = shards.cfg.n_expert;
        const int TK = std::min(16, std::min(NE, shards.cfg.n_expert_used));
        if (TK <= 0) { out_n = 0; return; }
        float mx = -1e30f;
        for (int e = 0; e < NE; ++e) if (rlog[e] > mx) mx = rlog[e];
        std::pair<float, int> sc_stk[512];
        std::vector<std::pair<float, int>> sc_dyn;
        std::pair<float, int>* sc = sc_stk;
        if (NE > 512) { sc_dyn.resize((size_t)NE); sc = sc_dyn.data(); }
        for (int e = 0; e < NE; ++e) sc[e] = {std::exp(rlog[e] - mx), e};
        std::partial_sort(sc, sc + TK, sc + NE, [](const auto& a, const auto& b) { return a.first > b.first; });
        double sum = 0.0;
        for (int k = 0; k < TK; ++k) sum += (double)sc[k].first;
        double inv = 1.0 / std::max(1e-12, sum);
        out_n = TK;
        for (int k = 0; k < TK; ++k) {
            out_ids[k] = sc[k].second;
            out_wts[k] = (float)((double)sc[k].first * inv);
        }
    }

    // =========================================================================
    // Single-Token Decode Step:
    //   - Submit 1: Prev CPU residual + Attention/DeltaNet + PostNorm + Router ONLY!
    //   - Dynamic GPU||CPU Load Balancer across VRAM + Zero-Copy HostGPU + RAM/NVMe!
    //   - Submit 2 (Async): Shared Expert + VRAM + PCIe HostGPU || CPU AVX-512 in parallel!
    // =========================================================================
    void forward_one(int tok_id, int pos, std::vector<float>* logits_out) {
        const auto& C = shards.cfg;
        const int H = C.n_embd, MI = C.n_ff_exp, SI = C.n_ff_shexp;
        const int lin_c = C.ssm_group_count * C.ssm_state_size * 2 + C.ssm_inner_size;
        const uint32_t dn_p6 = (1u << 16) | ((uint32_t)C.ssm_group_count << 8) | (uint32_t)C.ssm_time_step_rank;
        const uint32_t fa_p6 = ((uint32_t)C.n_head << 16) | ((uint32_t)C.n_head_kv << 8) | (uint32_t)C.n_rot;
        const uint32_t fa_p5 = ((uint32_t)C.n_head << 16) | (uint32_t)C.n_head_kv;
        const float attn_sc = 1.0f / std::sqrt((float)C.head_dim);
        const double pcie_exp_ms = (double)exp_gpu_bytes / (21.0 * 1024.0 * 1024.0);
        const double cpu_exp_ms = 0.22;

        std::vector<float> h_init(H);
        load_token_embd(tok_id, h_init.data());

        std::vector<float> pending_cpu_acc(H, 0.0f);
        bool has_pending_cpu = false;

        std::vector<float> rlog(C.n_expert);
        std::vector<float> xn_cpu(H);
        VecPrep vp_h;

        for (int il = 0; il < C.n_layer; ++il) {
            const auto& L = layers[il];

            // --- SUBMIT 1: (optional add prev cpu_acc in 1 op!) + Attention/DeltaNet + PostNorm + Router ---
            if (il == 0) {
                vk.begin_chain_opt_upload(h_init.data(), X_H, H);
            } else if (has_pending_cpu) {
                vk.begin_chain_opt_upload(pending_cpu_acc.data(), X_SWI, H);
                vk.record_qwen35_op(5u, X_H, X_SWI, H, 4u, 0, 0, 0, 1.0f, (H + 127u) / 128u); // X_H += X_SWI
                vk.cmd_compute_barrier();
                has_pending_cpu = false;
            } else {
                vk.begin_chain_gpu();
            }

            // 1. Attention RMSNorm: X_H -> X_XN
            vk.record_qwen35_op(4u, X_H, X_XN, L.aux_in_norm, H, 0u, 1u, 0u, C.rms_eps, 1u);
            vk.cmd_compute_barrier();

            if (!L.is_full) {
                vk.record_gemv_op({L.w_qkv,   X_XN, Y_PROJ, 0u, 1.0f});
                vk.record_gemv_op({L.w_z,     X_XN, Y_AUX1, 0u, 1.0f});
                vk.record_gemv_op({L.w_alpha, X_XN, Y_AUX2, 0u, 1.0f});
                vk.record_gemv_op({L.w_beta,  X_XN, Y_AUX2 + (uint32_t)C.ssm_time_step_rank, 0u, 1.0f});
                vk.cmd_compute_barrier();
                vk.record_qwen35_op(0u, Y_PROJ, X_QKV, L.aux_conv_w, L.kv_dn_conv, (uint32_t)lin_c, 1u, 0u, 0.0f, ((uint32_t)lin_c + 127u) / 128u);
                vk.cmd_compute_barrier();
                vk.record_qwen35_op(1u, X_QKV, Y_AUX1, Y_AUX2, X_AOUT, L.kv_dn_state, L.aux_dn_pack, dn_p6, C.rms_eps, (uint32_t)C.ssm_time_step_rank);
                vk.cmd_compute_barrier();
                vk.record_gemv_op({L.w_ssm_out, X_AOUT, Y_SUB, 0u, 1.0f});
            } else {
                vk.record_gemv_op({L.w_q, X_XN, Y_PROJ, 0u, 1.0f});
                vk.record_gemv_op({L.w_k, X_XN, Y_AUX1, 0u, 1.0f});
                vk.record_gemv_op({L.w_v, X_XN, Y_AUX1 + (uint32_t)(C.n_head_kv * C.head_dim), 0u, 1.0f});
                vk.cmd_compute_barrier();
                vk.record_qwen35_op(2u, Y_PROJ, Y_AUX1, L.aux_qkn_pack, L.kv_full_base, (uint32_t)pos, 1u, fa_p6, C.rms_eps, (uint32_t)(C.n_head + C.n_head_kv), 1u);
                vk.cmd_compute_barrier();
                vk.record_qwen35_op(3u, Y_PROJ, X_AOUT, L.kv_full_base, (uint32_t)pos, 1u, fa_p5, 0u, attn_sc, (uint32_t)C.n_head, 1u);
                vk.cmd_compute_barrier();
                vk.record_gemv_op({L.w_o, X_AOUT, Y_SUB, 0u, 1.0f});
            }
            vk.cmd_compute_barrier();

            // 2. Residual + Post-Attention RMSNorm + Router ONLY (Shared Expert moves to Submit 2 for free overlap!)
            vk.record_qwen35_op(5u, X_H, Y_SUB, H, 0u, 0, 0, 0, 1.0f, (H + 127u) / 128u);
            vk.cmd_compute_barrier();
            vk.record_qwen35_op(4u, X_H, X_XN, L.aux_post_norm, H, 0u, 1u, 0u, C.rms_eps, 1u);
            vk.cmd_compute_barrier();
            vk.record_gemv_op({L.w_router, X_XN, Y_ROUT, 0u, 1.0f});

            vk.submit_chain_two_reads(Y_ROUT, C.n_expert, X_XN, H);
            vk.wait_fence();
            const float* io = (const float*)vk.b_io.mapped;
            std::memcpy(rlog.data(), io, (size_t)C.n_expert * 4);
            std::memcpy(xn_cpu.data(), io + C.n_expert, (size_t)H * 4);

            // CPU Router Top-10 + Shared Expert Gate + Dynamic GPU||CPU Load Balancer!
            int n_sel = 0, sel_ids[16]; float sel_wts[16];
            route_topk(rlog.data(), n_sel, sel_ids, sel_wts);
            float sg_dot = dot_f32((const uint8_t*)L.sh_gate_inp.data(), xn_cpu.data(), H);
            float sh_scale = 1.0f / (1.0f + std::exp(-sg_dot));

            struct GpuDecodeJob { const Q35Slot* sl; float wt; };
            GpuDecodeJob gpu_jobs[16]; int n_gpu = 0;
            CpuDecodeJob cpu_jobs[16]; int n_cpu = 0;
            struct HostCand { int eid; int hsl; float wt; };
            HostCand hcands[16]; int n_hc = 0;
            std::vector<int> cpu_nvme_eids;

            double t_gpu_est = 0.10; // Shared expert on GPU
            double t_cpu_est = 0.0;

            for (int k = 0; k < n_sel; ++k) {
                int e = sel_ids[k];
                exp_hits[il][e]++;
                int vsl = exp_vram_slot[il][e];
                if (vsl >= 0) {
                    gpu_jobs[n_gpu++] = {&vram_slots[vsl], sel_wts[k]};
                    stat_vram_hits++;
                    t_gpu_est += 0.018;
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
                    t_cpu_est += 1.40 + cpu_exp_ms;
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

            // --- SUBMIT 2 (ASYNC): Shared Expert + Tier-0 VRAM + PCIe HostGPU Experts || CPU AVX-512 in parallel! ---
            vk.begin_chain_gpu();
            // Stage 1: Gate + Up for Shared Expert (slot 0) + all n_gpu routed experts
            vk.record_gemv_op({L.w_sh_gate, X_XN, Y_PROJ, 0u, 1.0f});
            vk.record_gemv_op({L.w_sh_up,   X_XN, Y_AUX2, 0u, 1.0f});
            for (int k = 0; k < n_gpu; ++k) {
                const Q35Slot& sl = *gpu_jobs[k].sl;
                VkMat mg{sl.slab_id, sl.off_u32, (uint32_t)MI, (uint32_t)H, L.gate_exps.ggml_type};
                VkMat mu{sl.slab_id, sl.off_u32 + L.up_u32, (uint32_t)MI, (uint32_t)H, L.up_exps.ggml_type};
                uint32_t off = (uint32_t)SI + (uint32_t)(k * MI);
                vk.record_gemv_op({mg, X_XN, Y_PROJ + off, 0u, 1.0f});
                vk.record_gemv_op({mu, X_XN, Y_AUX2 + off, 0u, 1.0f});
            }
            vk.cmd_compute_barrier();
            // Stage 2: Single fused SwiGLU across Shared + all n_gpu experts
            uint32_t tot_m = (uint32_t)SI + (uint32_t)(n_gpu * MI);
            vk.record_qwen35_op(6u, Y_PROJ, Y_AUX2, X_SWI, tot_m, 0, 0, 0, 0.0f, (tot_m + 127u) / 128u);
            vk.cmd_compute_barrier();
            // Stage 3: Down for Shared Expert (scaled by sh_scale) + all n_gpu routed experts (scaled by wt)
            vk.record_gemv_op({L.w_sh_down, X_SWI, Y_SUB, 0u, sh_scale});
            for (int k = 0; k < n_gpu; ++k) {
                const Q35Slot& sl = *gpu_jobs[k].sl;
                VkMat md{sl.slab_id, sl.off_u32 + L.dn_u32, (uint32_t)H, (uint32_t)MI, L.down_exps.ggml_type};
                vk.record_gemv_op({md, X_SWI + (uint32_t)SI + (uint32_t)(k * MI),
                                   Y_SUB + (uint32_t)((k + 1) * H), 0u, gpu_jobs[k].wt});
            }
            vk.cmd_compute_barrier();
            if (n_gpu > 0) {
                vk.record_elem((uint32_t)(1 + n_gpu), (uint32_t)H, Y_SUB, (uint32_t)H, 4u);
                vk.cmd_compute_barrier();
            }
            vk.record_qwen35_op(5u, X_H, Y_SUB, H, 0u, 0, 0, 0, 1.0f, (H + 127u) / 128u);
            vk.submit_chain_no_readback();

            // Simultaneously run ALL CPU experts (RAM + NVMe + HOST_CACHED HostGPU) on Zen 5 AVX-512!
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
                vk.record_qwen35_op(5u, X_H, X_SWI, H, 4u, 0, 0, 0, 1.0f, (H + 127u) / 128u);
                vk.cmd_compute_barrier();
            } else {
                vk.begin_chain_gpu();
            }
            vk.record_qwen35_op(4u, X_H, X_XN, aux_out_norm, H, 0u, 1u, 0u, C.rms_eps, 1u);
            vk.cmd_compute_barrier();
            vk.record_gemv_op({lm_head, X_XN, 0u, 0u, 1.0f});
            vk.submit_chain(0u, C.n_vocab);
            vk.wait_fence();
            logits_out->resize(C.n_vocab);
            std::memcpy(logits_out->data(), vk.b_io.mapped, (size_t)C.n_vocab * 4);
        }
    }

    // =========================================================================
    // TRUE LAYER-MAJOR DUAL-BRAIN PREFILL (B=64 Dense + Full-Prompt Grouped MoE)
    // Each expert weight is read from NVMe AT MOST ONCE per layer across all P tokens,
    // using double-buffered sequential O_DIRECT + overlapped GPU scratch waves + AVX-512 dot2M!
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
        const auto& C = shards.cfg;
        const int H = C.n_embd, MI = C.n_ff_exp, SI = C.n_ff_shexp;
        const int lin_c = C.ssm_group_count * C.ssm_state_size * 2 + C.ssm_inner_size;
        const uint32_t fa_p6 = ((uint32_t)C.n_head << 16) | ((uint32_t)C.n_head_kv << 8) | (uint32_t)C.n_rot;
        const uint32_t fa_p5 = ((uint32_t)C.n_head << 16) | (uint32_t)C.n_head_kv;
        const float attn_sc = 1.0f / std::sqrt((float)C.head_dim);
        const uint32_t kv_dim = (uint32_t)(C.n_head_kv * C.head_dim);
        const uint32_t q_dim2 = (uint32_t)(C.n_head * C.head_dim * 2);

        // Detach scratch_slots owners cleanly once before streaming prefill waves!
        for (int sidx : scratch_slots) {
            auto& sl = vram_slots[sidx];
            if (sl.owner_layer >= 0) {
                exp_vram_slot[sl.owner_layer][sl.owner_eid] = -1;
                sl.owner_layer = -1;
                sl.owner_eid = -1;
            }
        }

        // Reusable double-buffered NVMe contiguous block buffers (32 experts = ~109 MB/half)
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
            std::vector<float> rout_all((size_t)P * C.n_expert);
            std::vector<VecPrep> vp_all(P);
            std::vector<float> tmp_x;
            std::vector<float> exp_mid;
            std::vector<VecPrep> vp_mid;

            for (int il = 0; il < C.n_layer; ++il) {
                const auto& L = layers[il];
                const uint32_t tg = L.gate_exps.ggml_type, tu = L.up_exps.ggml_type, td = L.down_exps.ggml_type;
                const size_t rbg = row_bytes(tg, H), rbu = row_bytes(tu, H), rbd = row_bytes(td, MI);

                // --- PHASE A: Batched Dense GPU (B=64 chunks) across all P tokens ---
                for (int b0 = 0; b0 < P; b0 += MAX_BATCH) {
                    const int B = std::min(MAX_BATCH, P - b0);
                    const uint32_t bh = (uint32_t)(B * H);
                    const uint32_t dn_p6 = ((uint32_t)B << 16) | ((uint32_t)C.ssm_group_count << 8) | (uint32_t)C.ssm_time_step_rank;

                    vk.begin_chain_opt_upload(h_all.data() + (size_t)b0 * H, X_H, bh);
                    vk.record_qwen35_op(4u, X_H, X_XN, L.aux_in_norm, H, 0u, (uint32_t)B, 0u, C.rms_eps, (uint32_t)B);
                    vk.cmd_compute_barrier();

                    if (!L.is_full) {
                        vk.record_gemm_op(L.w_qkv,   X_XN, Y_PROJ, (uint32_t)B, (uint32_t)H, (uint32_t)lin_c);
                        vk.record_gemm_op(L.w_z,     X_XN, Y_AUX1, (uint32_t)B, (uint32_t)H, (uint32_t)C.ssm_inner_size);
                        vk.record_gemm_op(L.w_alpha, X_XN, Y_AUX2, (uint32_t)B, (uint32_t)H, (uint32_t)C.ssm_time_step_rank);
                        vk.record_gemm_op(L.w_beta,  X_XN, Y_AUX2 + (uint32_t)(B * C.ssm_time_step_rank), (uint32_t)B, (uint32_t)H, (uint32_t)C.ssm_time_step_rank);
                        vk.cmd_compute_barrier();
                        vk.record_qwen35_op(0u, Y_PROJ, X_QKV, L.aux_conv_w, L.kv_dn_conv, (uint32_t)lin_c, (uint32_t)B, 0u, 0.0f, ((uint32_t)lin_c + 127u) / 128u);
                        vk.cmd_compute_barrier();
                        vk.record_qwen35_op(1u, X_QKV, Y_AUX1, Y_AUX2, X_AOUT, L.kv_dn_state, L.aux_dn_pack, dn_p6, C.rms_eps, (uint32_t)C.ssm_time_step_rank);
                        vk.cmd_compute_barrier();
                        vk.record_gemm_op(L.w_ssm_out, X_AOUT, Y_SUB, (uint32_t)B, (uint32_t)C.ssm_inner_size, (uint32_t)H);
                    } else {
                        vk.record_gemm_op(L.w_q, X_XN, Y_PROJ, (uint32_t)B, (uint32_t)H, q_dim2);
                        vk.record_gemm_op(L.w_k, X_XN, Y_AUX1, (uint32_t)B, (uint32_t)H, kv_dim);
                        vk.record_gemm_op(L.w_v, X_XN, Y_AUX1 + (uint32_t)B * kv_dim, (uint32_t)B, (uint32_t)H, kv_dim);
                        vk.cmd_compute_barrier();
                        vk.record_qwen35_op(2u, Y_PROJ, Y_AUX1, L.aux_qkn_pack, L.kv_full_base, (uint32_t)(pos0 + b0), (uint32_t)B, fa_p6, C.rms_eps, (uint32_t)(C.n_head + C.n_head_kv), (uint32_t)B);
                        vk.cmd_compute_barrier();
                        vk.record_qwen35_op(3u, Y_PROJ, X_AOUT, L.kv_full_base, (uint32_t)(pos0 + b0), (uint32_t)B, fa_p5, 0u, attn_sc, (uint32_t)C.n_head, (uint32_t)B);
                        vk.cmd_compute_barrier();
                        vk.record_gemm_op(L.w_o, X_AOUT, Y_SUB, (uint32_t)B, (uint32_t)(C.n_head * C.head_dim), (uint32_t)H);
                    }
                    vk.cmd_compute_barrier();

                    vk.record_qwen35_op(5u, X_H, Y_SUB, bh, 0u, 0, 0, 0, 1.0f, (bh + 127u) / 128u);
                    vk.cmd_compute_barrier();
                    vk.record_qwen35_op(4u, X_H, X_XN, L.aux_post_norm, H, 0u, (uint32_t)B, 0u, C.rms_eps, (uint32_t)B);
                    vk.cmd_compute_barrier();

                    vk.record_gemm_op(L.w_router,  X_XN, Y_ROUT, (uint32_t)B, (uint32_t)H, (uint32_t)C.n_expert);
                    vk.record_gemm_op(L.w_sh_gate, X_XN, Y_PROJ, (uint32_t)B, (uint32_t)H, (uint32_t)SI);
                    vk.record_gemm_op(L.w_sh_up,   X_XN, Y_AUX2, (uint32_t)B, (uint32_t)H, (uint32_t)SI);
                    vk.cmd_compute_barrier();
                    vk.record_qwen35_op(6u, Y_PROJ, Y_AUX2, X_SWI, (uint32_t)(B * SI), 0, 0, 0, 0.0f, ((uint32_t)(B * SI) + 127u) / 128u);
                    vk.cmd_compute_barrier();
                    vk.record_gemm_op(L.w_sh_down, X_SWI, Y_SUB, (uint32_t)B, (uint32_t)SI, (uint32_t)H);

                    // Single-submit readback of Y_ROUT + X_XN + Y_SUB + X_H!
                    const size_t rout_n = (size_t)B * C.n_expert;
                    vk.submit_chain_four_reads(Y_ROUT, rout_n, X_XN, bh, Y_SUB, bh, X_H, bh);
                    vk.wait_fence();

                    const float* io = (const float*)vk.b_io.mapped;
                    const float* p_rout = io;
                    const float* p_xn   = io + rout_n;
                    const float* p_sh   = p_xn + bh;
                    const float* p_h    = p_sh + bh;
                    std::memcpy(rout_all.data() + (size_t)b0 * C.n_expert, p_rout, rout_n * 4);
                    std::memcpy(xn_all.data()   + (size_t)b0 * H, p_xn, (size_t)bh * 4);
                    std::memcpy(h_all.data()    + (size_t)b0 * H, p_h,  (size_t)bh * 4);

                    for (int b = 0; b < B; ++b) {
                        const float* xb = p_xn + (size_t)b * H;
                        float sg = 1.0f / (1.0f + std::exp(-dot_f32((const uint8_t*)L.sh_gate_inp.data(), xb, H)));
                        float* hb = h_all.data() + (size_t)(b0 + b) * H;
                        const float* sb = p_sh + (size_t)b * H;
                        for (int i = 0; i < H; ++i) hb[i] += sb[i] * sg;
                    }
                }

                // --- PHASE B: Group ALL P*10 routed assignments into 512 buckets & plan 32-expert NVMe blocks ---
                std::vector<std::vector<std::pair<int, float>>> buckets(C.n_expert);
                for (int p = 0; p < P; ++p) {
                    int ns = 0, ids[16]; float wts[16];
                    route_topk(rout_all.data() + (size_t)p * C.n_expert, ns, ids, wts);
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
                plans.reserve((C.n_expert + PREFILL_BLK_EXPS - 1) / PREFILL_BLK_EXPS);
                for (int e0 = 0; e0 < C.n_expert; e0 += PREFILL_BLK_EXPS) {
                    int e1 = std::min(C.n_expert, e0 + PREFILL_BLK_EXPS);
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
                // kind: 0 = resident (VRAM or low-M HostGPU), 1 = HostGPU -> VRAM scratch DMA, 2 = RAM/disk -> b_stage -> VRAM scratch
                struct GpuPrefJob { int eid; int kind; const Q35Slot* res_sl; const uint8_t *gp, *up, *dp; };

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
                                dot2M_row_quant(gr, tg, ur, tu, mvps, bm, gs, us);
                                for (int k = 0; k < bm; ++k) {
                                    exp_mid[(size_t)(m0 + k) * MI + r] = (gs[k] / (1.0f + std::exp(-gs[k]))) * us[k];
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
                                dot2M_row_quant(dp0, td, dp1, td, mvps, bm, d0s, d1s);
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
                                h_all[(size_t)bk[m].first * H + r] += bk[m].second * dot_row_quant(drp, td, vp_mid[m]);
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
                            bool want_cache = in_boot_probe || (P < 128) || (M >= 3);
                            if (want_cache && ram_used_bytes + L.raw_b <= ram_cap_bytes) {
                                Q35RamExpert d;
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

                    // Build GPU waves (up to scratch_slots.size() streamed experts & MAX_MOE_WAVE_TOKS token-slots/wave!)
                    struct WaveItem { int eid; const Q35Slot* sl; int tok_start; int tok_cnt; };
                    struct WavePlan {
                        std::vector<WaveItem> items;
                        std::vector<std::pair<size_t, int>> stage_jobs; // (gpu_jobs idx, scratch_slot idx)
                        std::vector<std::pair<size_t, int>> host_jobs;  // (gpu_jobs idx, scratch_slot idx)
                        int tot_m = 0;
                    };
                    std::vector<WavePlan> waves;
                    const size_t max_sc = scratch_slots.size();
                    // Split any single expert with M > MAX_MOE_WAVE_TOKS across sub-slices cleanly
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

                            const Q35Slot* use_sl = gj.res_sl;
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
                        // Repack any kind==2 streamed experts into b_stage in parallel on CPU!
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

                        // Pack input activations for this GPU wave
                        tmp_x.resize((size_t)wp.tot_m * H);
                        int cm = 0;
                        for (const auto& it : wp.items) {
                            const auto& bk = buckets[it.eid];
                            for (int j = 0; j < it.tok_cnt; ++j) {
                                std::memcpy(tmp_x.data() + (size_t)(cm++) * H,
                                            xn_all.data() + (size_t)bk[it.tok_start + j].first * H, (size_t)H * 4);
                            }
                        }

                        // Submit GPU wave asynchronously (DMA + Gate/Up GEMM + SwiGLU + Down GEMM + Readback)!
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
                        vk.record_qwen35_op(6u, Y_MOE_G, Y_MOE_U, X_MOE_SWI, swi_n, 0, 0, 0, 0.0f, (swi_n + 127u) / 128u);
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

                        // OVERLAP: While GPU computes wave `wi`, run CPU AVX-512 experts in parallel (100% race-free)!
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
#if defined(__AVX512F__)
                                __m512 vwt = _mm512_set1_ps(wt);
                                int i = 0;
                                for (; i + 16 <= H; i += 16)
                                    _mm512_storeu_ps(hb + i, _mm512_fmadd_ps(vwt, _mm512_loadu_ps(yp + i), _mm512_loadu_ps(hb + i)));
                                for (; i < H; ++i) hb[i] += wt * yp[i];
#else
                                for (int i = 0; i < H; ++i) hb[i] += wt * yp[i];
#endif
                            }
                        }
                    }
                    // Finish any remaining CPU experts for this block
                    while (cpu_idx < cpu_jobs.size()) run_one_cpu_expert(cpu_jobs[cpu_idx++]);
                }
                if (io_thr.joinable()) io_thr.join();

                // Update live Prefill HUD smoothly after every layer!
                if (on_pf) {
                    int done_est = pos0 + (int)(((long long)(il + 1) * P) / C.n_layer);
                    if (!on_pf(done_est, n_pf)) return false;
                }
            }

            if (is_last_super && last_logits_out) {
                vk.begin_chain_opt_upload(h_all.data() + (size_t)(P - 1) * H, X_H, H);
                vk.record_qwen35_op(4u, X_H, X_XN, aux_out_norm, H, 0u, 1u, 0u, C.rms_eps, 1u);
                vk.cmd_compute_barrier();
                vk.record_gemv_op({lm_head, X_XN, 0u, 0u, 1.0f});
                vk.submit_chain(0u, C.n_vocab);
                vk.wait_fence();
                last_logits_out->resize(C.n_vocab);
                std::memcpy(last_logits_out->data(), vk.b_io.mapped, (size_t)C.n_vocab * 4);
            }
        }
        return true;
    }

    // Fast multi-domain boot probe: warms BOTH Tier-0 VRAM (~2,400) AND Tier-1 HostGPU (~3,000+)!
    double run_boot_probe() {
        auto tp0 = std::chrono::steady_clock::now();
        const std::string probe_txt =
            "<|im_start|>system\nYou are a helpful AI coding assistant.<|im_end|>\n"
            "<|im_start|>user\nWrite C++17 namespace budget class RetryBudget with uint64_t overflow guards, "
            "Python quicksort with unit tests, Rust async tokio handler, TypeScript RingBuffer<T>, "
            "and explain HTTP/1.1 JSON parsing and SQL indexing clearly.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            "```cpp\n#include <cstdint>\n#include <vector>\n#include <cassert>\n"
            "namespace budget { class RetryBudget { public: bool allow(uint64_t now_ms); void record(uint64_t now_ms); }; }\n```\n"
            "```python\ndef quicksort(arr):\n    if len(arr) <= 1: return arr\n    pivot = arr[len(arr)//2]\n"
            "    return quicksort([x for x in arr if x < pivot]) + [x for x in arr if x == pivot] + quicksort([x for x in arr if x > pivot])\n"
            "assert quicksort([3, 1, 4, 1, 5, 9, 2]) == [1, 1, 2, 3, 4, 5, 9]\n```\n";
        auto ids = shards.tok.encode(probe_txt);
        if (ids.size() > 160) ids.resize(160);

        reset_state();
        in_boot_probe = true;
        prefill_layer_major(ids.data(), (int)ids.size(), nullptr, nullptr);
        in_boot_probe = false;
        reset_state();

        const auto& C = shards.cfg;
        struct Cand { uint32_t hits; int il; int eid; };
        std::vector<Cand> cands;
        cands.reserve((size_t)C.n_layer * 96);
        for (int il = 0; il < C.n_layer; ++il) {
            for (int e = 0; e < C.n_expert; ++e) {
                if (exp_hits[il][e] > 0) cands.push_back({exp_hits[il][e], il, e});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.hits != b.hits) return a.hits > b.hits;
            return (a.il != b.il) ? (a.il < b.il) : (a.eid < b.eid);
        });

        // 1. Batch-upload top vram_slots.size() - scratch into Tier-0 VRAM!
        size_t n_vram_avail = (vram_slots.size() > scratch_slots.size()) ? (vram_slots.size() - scratch_slots.size()) : vram_slots.size();
        size_t n_up = std::min(cands.size(), n_vram_avail);
        std::vector<std::tuple<int, int, int>> vjobs;
        vjobs.reserve(n_up);
        for (size_t i = 0; i < n_up; ++i) vjobs.emplace_back(cands[i].il, cands[i].eid, (int)i);
        batch_upload_to_vram(vjobs);

        // 2. Batch-promote next hottest probe experts into Tier-1 Zero-Copy HostGPU slabs (zero RAM dup!)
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
        std::printf("[QWEN35 PROBE] Warmed %zu/%zu Tier-0 VRAM + %zu/%zu Tier-1 HostGPU hot experts in %.2fs (VmRSS=%.2f GiB)\n",
                    n_up, vram_slots.size(), h_idx, host_slots.size(), dt, orochi::tiered::current_rss_gib());
        std::fflush(stdout);
        return dt;
    }

    // Fast batched post-prefill/post-decode refresh: refills scratch + adaptive Zone-B VRAM AND fills ALL empty HostGPU slots!
    void refresh_adaptive_vram(int max_swaps = 512) {
        if ((int)vram_slots.size() <= vram_protected_cnt) return;
        const auto& C = shards.cfg;
        struct Cand { uint32_t hits; int il; int eid; };
        std::vector<Cand> cands;
        for (int il = 0; il < C.n_layer; ++il) {
            for (int e = 0; e < C.n_expert; ++e) {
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

        // Fill ALL empty HostGPU slots first (zero wasted pinned RAM!), then clock-swap up to 256 hot RAM experts!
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
        return tid == shards.cfg.eos_id || (eos_id2 >= 0 && tid == eos_id2) || (eos_id3 >= 0 && tid == eos_id3);
    }

    int sample_token(const std::vector<float>& logits, std::mt19937_64& rng) const {
        return orochi::tiered::sample_token_clean(logits, samp_temp, samp_top_k, samp_top_p, shards.cfg.eos_id, rng);
    }

    // Streaming generate + smooth layer-major Prefill HUD callback!
    std::string generate_stream(const std::string& formatted_prompt, int max_new_tokens,
                                std::function<bool(const std::string&, int, double)> on_piece,
                                std::function<bool(int, int)> on_pf,
                                double& out_pf_tps, double& out_dec_tps,
                                int& out_gen_tok, int* out_prompt_tok = nullptr,
                                bool* out_hit_eos = nullptr) {
        auto ids = shards.tok.encode(formatted_prompt);
        if (ids.empty()) ids.push_back(0);
        if ((int)ids.size() >= max_ctx_limit - 8) {
            ids.erase(ids.begin(), ids.begin() + ((int)ids.size() - (max_ctx_limit - 16)));
        }
        const int n_pf = (int)ids.size();
        if (out_prompt_tok) *out_prompt_tok = n_pf;
        if (out_hit_eos) *out_hit_eos = false;

        reset_state();
        stat_vram_hits = stat_host_hits = stat_ram_hits = stat_nvme_reads = 0;
        auto t_pf0 = std::chrono::steady_clock::now();
        std::vector<float> logits;

        if (on_pf && !on_pf(0, n_pf)) return "";
        if (!prefill_layer_major(ids.data(), n_pf, on_pf, &logits)) return "";
        double pf_sec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
        out_pf_tps = (double)n_pf / pf_sec;

        // Refresh adaptive VRAM + fill empty HostGPU right after prefill so decode hits hottest prompt experts!
        refresh_adaptive_vram(512);

        std::mt19937_64 rng(0x5157454E3335ULL ^ (uint64_t)n_pf);
        std::string full_out;
        int gen_tok = 0;
        int pos = n_pf;
        auto t_dec0 = std::chrono::steady_clock::now();
        int next_id = sample_token(logits, rng);

        while (gen_tok < max_new_tokens && pos < max_ctx_limit - 1) {
            if (is_stop_tok(next_id)) {
                if (out_hit_eos) *out_hit_eos = true;
                break;
            }
            std::string piece = shards.tok.decode_token(next_id);
            full_out += piece;
            gen_tok++;
            double dsec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count());
            double live_tps = (gen_tok > 1) ? ((double)(gen_tok - 1) / dsec) : 0.0;
            if (on_piece && !on_piece(piece, gen_tok, live_tps)) break;
            if (gen_tok >= max_new_tokens || pos >= max_ctx_limit - 1) break;

            forward_one(next_id, pos, &logits);
            pos++;
            next_id = sample_token(logits, rng);
        }
        double dec_sec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count());
        out_dec_tps = (gen_tok > 1) ? ((double)(gen_tok - 1) / dec_sec) : (double)gen_tok / dec_sec;
        out_gen_tok = gen_tok;

        uint64_t tot_e = stat_vram_hits + stat_host_hits + stat_ram_hits + stat_nvme_reads;
        std::printf("[QWEN35 DONE] pf=%d tok (%.1f tok/s, %.2fs) | dec=%d tok (%.2f tok/s) | Tier0=%.1f%% Host=%.1f%% RAM=%.1f%% NVMe=%llu | VmRSS=%.2f GiB\n",
                    n_pf, out_pf_tps, pf_sec, gen_tok, out_dec_tps,
                    tot_e ? 100.0 * (double)stat_vram_hits / tot_e : 0.0,
                    tot_e ? 100.0 * (double)stat_host_hits / tot_e : 0.0,
                    tot_e ? 100.0 * (double)stat_ram_hits / tot_e : 0.0,
                    (unsigned long long)stat_nvme_reads, orochi::tiered::current_rss_gib());
        std::fflush(stdout);
        // Post-decode background cache refresh: promotes hot decode experts into VRAM + empty HostGPU!
        if (gen_tok >= 16) refresh_adaptive_vram(256);
        return full_out;
    }

    // Kernel Self-Test: verifies Q4_K, Q5_K, Q6_K, Q8_0, IQ2_XXS, IQ2_S on real shard tensors!
    bool run_kernel_selftest() {
        std::printf("[QWEN35 SELFTEST] Verifying exact math across Q4_K, Q5_K, Q6_K, Q8_0, IQ2_XXS, IQ2_S...\n");
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        bool all_ok = true;

        auto test_mat = [&](const char* label, const VkMat& mat, const TensorLoc& loc, uint64_t rel_off, int test_N, int K) {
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
                dot2_row_quant(raw.data() + (size_t)r * rb, loc.ggml_type,
                               raw.data() + (size_t)(r + 1) * rb, loc.ggml_type, vp, y_cpu[r], y_cpu[r + 1]);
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
            bool ok = (egv < 1e-4) && (egm < 1e-4) && (ecpu < 2e-2);
            std::printf("  %-14s (type=%2u, N=%3d, K=%4d): GPU_GEMV=%.2e GPU_GEMM=%.2e CPU_SIMD=%.2e -> %s\n",
                        label, loc.ggml_type, test_N, K, egv, egm, ecpu, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        };

        const auto& L0 = layers[0];
        test_mat("Q4_K lm_head",  lm_head,     shards.tensors.at("output.weight"),           0, 64, 4096);
        test_mat("Q5_K attn_qkv", L0.w_qkv,    shards.tensors.at("blk.0.attn_qkv.weight"),   0, 64, 4096);
        test_mat("Q6_K ssm_out",  L0.w_ssm_out,shards.tensors.at("blk.0.ssm_out.weight"),    0, 64, 8192);
        test_mat("Q8_0 alpha",    L0.w_alpha,  shards.tensors.at("blk.0.ssm_alpha.weight"),  0, 64, 4096);

        if (!vram_slots.empty()) {
            const uint8_t* raw0 = get_or_load_ram_expert(0, 0);
            std::vector<uint8_t> gtmp(exp_gpu_bytes);
            repack_expert_to_gpu_buf(0, raw0, gtmp.data());
            int sidx = scratch_slots.empty() ? ((int)vram_slots.size() - 1) : scratch_slots[0];
            auto& sl = vram_slots[sidx];
            if (sl.owner_layer >= 0) {
                exp_vram_slot[sl.owner_layer][sl.owner_eid] = -1;
                sl.owner_layer = -1; sl.owner_eid = -1;
            }
            vk.upload_bytes_to_buf(vk.slabs[sl.slab_id], sl.off_bytes, gtmp.data(), exp_gpu_bytes);
            VkMat mg{sl.slab_id, sl.off_u32, 1024u, 4096u, L0.gate_exps.ggml_type};
            VkMat md{sl.slab_id, sl.off_u32 + L0.dn_u32, 4096u, 1024u, L0.down_exps.ggml_type};
            test_mat("IQ2_XXS gate", mg, L0.gate_exps, 0, 64, 4096);
            test_mat("IQ2_S down",   md, L0.down_exps, 0, 64, 1024);
        }
        std::printf("[QWEN35 SELFTEST] Result: %s\n", all_ok ? "ALL PASSED" : "FAILED");
        std::fflush(stdout);
        return all_ok;
    }
};

} // namespace orochi::qwen35
