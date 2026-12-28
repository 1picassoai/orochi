#pragma once
// pipeline_runner.hpp — Multi-GPU Pure-Vulkan Pipeline-Parallel Inference Engine
// Supports: Llama-3 / Llama-3.1 / Llama-3.3 (8B / 70B / 405B), Qwen2 / Qwen3 (QK-Norm), Mistral, Gemma.
//   - Zero host-RAM model mirroring: streams GGUF weights directly from NVMe -> 128 MiB staging -> VRAM.
//   - Decode (B=1): GPU 0 -> HOST_CACHED mailbox (~64 KiB) -> GPU 1 -> ... -> Last GPU + LM Head.
//   - Prefill (B<=32): Chunked batched GEMM + causal FP16 Flash-Attention across pipeline stages.
//   - Exact prefix KV cache reuse across multi-turn chat conversations.
#include "gguf_direct_streamer.hpp"
#include "pipeline_planner.hpp"
#include "vk_device_ctx.hpp"
#include "../tiered_common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace orochi::mgpu {

struct GpuLayerWeights {
    GpuMat wq, wk, wv, wo;
    GpuMat wgate, wup, wdown;
    uint32_t off_attn_norm      = UINT32_MAX;
    uint32_t off_ffn_norm       = UINT32_MAX;
    uint32_t off_q_norm         = UINT32_MAX;
    uint32_t off_k_norm         = UINT32_MAX;
    uint32_t off_post_attn_norm = UINT32_MAX;
    uint32_t off_post_ffn_norm  = UINT32_MAX;
    uint32_t off_bq             = UINT32_MAX;
    uint32_t off_bk             = UINT32_MAX;
    uint32_t off_bv             = UINT32_MAX;
};

struct GpuStageRuntime {
    std::unique_ptr<VkDeviceCtx> vk;
    int layer_start = 0;
    int layer_end = 0;
    uint32_t off_rope_inv = UINT32_MAX;
    std::vector<GpuLayerWeights> layers;
    // Last stage only:
    uint32_t off_output_norm = UINT32_MAX;
    GpuMat lm_head;
};

class MultiGpuPipelineRunner {
public:
    static constexpr uint32_t MAX_BATCH = 32u;
    static constexpr uint32_t MAX_SPEC_BATCH = 12u; // supports K <= 11 draft tokens (B = K + 1 <= 12)

    VkMultiInstance vk_inst;
    GgufDirectStreamer streamer;
    PipelinePlan plan;
    std::vector<GpuStageRuntime> stages;

    // 4-float aligned tensor strides & buffer offsets inside b_x and b_y
    uint32_t H4 = 0, QD4 = 0, KVD4 = 0, FF4 = 0, V4 = 0;
    uint32_t off_x_res = 0, off_x_norm = 0, off_x_aout = 0, off_x_ffact = 0, off_x_q8 = 0;
    uint32_t off_y_q = 0, off_y_k = 0, off_y_v = 0;
    uint32_t off_y_sub = 0, off_y_gate = 0, off_y_up = 0, off_y_logits = 0;

    // Sampling parameters
    float samp_temp = 0.0f;
    float samp_top_p = 0.95f;
    int samp_top_k = 40;
    std::mt19937_64 rng{0x5A17C0FFEEULL};

    // Prefix KV cache state
    std::vector<int> cached_tokens;

    // Telemetry
    double total_alloc_vram_gib = 0.0;
    double post_load_rss_gib = 0.0;
    double post_load_hwm_gib = 0.0;
    double last_xfer_ms_per_tok = 0.0;

    static constexpr uint32_t align4(uint32_t x) { return (x + 3u) & ~3u; }

    void reset_state() {
        cached_tokens.clear();
    }

    int kv_len() const {
        return (int)cached_tokens.size();
    }

    // Rewind logical KV length (KV cache is append-only by pos0; subsequent forward_tokens overwrites slots >= n)
    void truncate_kv(int n) {
        if (n < 0) n = 0;
        if ((size_t)n < cached_tokens.size()) {
            cached_tokens.resize((size_t)n);
        }
    }

    void set_kv_len(int n) {
        truncate_kv(n);
    }

    bool load(const std::string& model_path,
              const std::string& gpus_spec,
              int requested_ctx,
              const MgpuShaderPack& shaders) {
        auto t0 = std::chrono::steady_clock::now();

        if (!vk_inst.init()) return false;
        std::vector<GpuInfo> selected;
        if (!select_gpus_from_spec(vk_inst.gpus, gpus_spec, selected)) return false;

        std::printf("[MGPU INIT] Opening GGUF model (zero-mmap direct I/O): %s\n", model_path.c_str());
        std::fflush(stdout);
        if (!streamer.open_model(model_path)) return false;
        const auto& cfg = streamer.cfg;

        std::printf("[MGPU I/O]  Opened %zu shard(s) (%.2f GiB on disk | O_DIRECT=%s | RoPE=%s | QK-Norm=%s)\n",
                    streamer.shard_paths.size(),
                    (double)streamer.total_disk_bytes / 1073741824.0,
                    streamer.has_odirect ? "ON" : "pread+DONTNEED",
                    cfg.rope_is_neox ? "NeoX" : "Interleaved",
                    cfg.has_qk_norm ? "ON" : "OFF");

        // Compute exact aligned buffer layout for up to MAX_BATCH tokens (and MAX_SPEC_BATCH full-vocab logits on last GPU)
        H4   = align4((uint32_t)cfg.n_embd);
        QD4  = align4((uint32_t)(cfg.n_heads * cfg.head_dim));
        KVD4 = align4((uint32_t)(cfg.n_kv_heads * cfg.head_dim));
        FF4  = align4((uint32_t)cfg.n_ff);
        V4   = align4((uint32_t)cfg.vocab_size);

        off_x_res   = 0u;
        off_x_norm  = MAX_BATCH * H4;
        off_x_aout  = 2u * MAX_BATCH * H4;
        off_x_ffact = off_x_aout + MAX_BATCH * QD4;
        off_x_q8    = off_x_ffact + MAX_BATCH * FF4;
        uint32_t max_k_q8 = std::max({H4, QD4, FF4});
        uint32_t q8_u32s  = ((max_k_q8 + 15u) / 16u) * 6u;
        uint32_t x_floats = off_x_q8 + align4(q8_u32s);

        off_y_q      = 0u;
        off_y_k      = MAX_BATCH * QD4;
        off_y_v      = off_y_k + MAX_BATCH * KVD4;
        off_y_sub    = 0u;
        off_y_gate   = 0u;
        off_y_up     = MAX_BATCH * FF4;
        off_y_logits = 0u;
        uint32_t y_floats_base = std::max({
            off_y_v + MAX_BATCH * KVD4,
            2u * MAX_BATCH * FF4,
            MAX_BATCH * H4,
            V4
        });
        uint32_t y_floats_last = std::max(y_floats_base, MAX_SPEC_BATCH * V4);

        VkDeviceSize x_bytes      = (VkDeviceSize)x_floats * 4ULL;
        VkDeviceSize y_bytes_base = (VkDeviceSize)y_floats_base * 4ULL;
        VkDeviceSize y_bytes_last = (VkDeviceSize)y_floats_last * 4ULL;
        VkDeviceSize aux_bytes    = 16ULL * 1024ULL * 1024ULL;
        VkDeviceSize scratch_total = x_bytes + y_bytes_last + aux_bytes + (4ULL * 1024ULL * 1024ULL);

        // Plan layer sharding across selected GPUs
        if (!build_pipeline_plan(selected, streamer, requested_ctx, scratch_total, plan)) return false;
        print_pipeline_plan(plan, cfg);

        // Initialize per-GPU Vulkan 1.2 contexts
        const int G = (int)plan.stages.size();
        stages.clear();
        stages.resize(G);

        for (int g = 0; g < G; ++g) {
            const auto& sp = plan.stages[g];
            VkDeviceSize gpu_y_bytes = (g == G - 1) ? y_bytes_last : y_bytes_base;
            uint32_t mb_floats = (g == G - 1)
                ? std::max(MAX_BATCH * H4, MAX_SPEC_BATCH * V4)
                : (MAX_BATCH * H4);
            VkDeviceSize mb_bytes = std::max<VkDeviceSize>(65536ULL, (VkDeviceSize)mb_floats * 4ULL);
            VkDeviceSize kv_bytes = std::max<VkDeviceSize>(4096ULL, (VkDeviceSize)sp.kv_bytes);

            stages[g].vk = std::make_unique<VkDeviceCtx>();
            stages[g].layer_start = sp.layer_start;
            stages[g].layer_end   = sp.layer_end;
            if (!stages[g].vk->init(sp.gpu, shaders, x_bytes, gpu_y_bytes, mb_bytes, kv_bytes, aux_bytes)) {
                return false;
            }
            std::printf("[MGPU VK]   GPU %d (%s): Vulkan 1.2 ready | Wave32=%s | DP4A=%s | KV=%.2f GiB | Mailbox=%.2f MiB\n",
                        sp.gpu.ordinal, sp.gpu.name.c_str(),
                        stages[g].vk->wave32_enforced ? "FORCED" : "default",
                        stages[g].vk->has_dp4a ? "ON" : "OFF",
                        (double)kv_bytes / 1073741824.0,
                        (double)mb_bytes / (1024.0 * 1024.0));
        }
        std::fflush(stdout);

        // Allocate ONE reusable 16 MiB raw scratch + 4 MiB O_DIRECT bounce buffer (freed right after load!)
        void* p_raw = orochi::os_io::aligned_alloc_bytes(4096, 16ULL * 1024ULL * 1024ULL);
        void* p_bnc = orochi::os_io::aligned_alloc_bytes(4096,  4ULL * 1024ULL * 1024ULL);
        if (!p_raw || !p_bnc) {
            orochi::os_io::aligned_free_bytes(p_raw);
            orochi::os_io::aligned_free_bytes(p_bnc);
            std::fprintf(stderr, "[MGPU ERR] Failed allocating aligned 20 MiB I/O scratch!\n");
            return false;
        }
        uint8_t* raw_scratch = (uint8_t*)p_raw;
        uint8_t* direct_bnc  = (uint8_t*)p_bnc;

        // Stream each GPU's assigned layers straight from disk -> b_stage (128 MiB) -> DEVICE_LOCAL VRAM
        uint64_t uploaded_bytes = 0;
        bool load_ok = true;

        for (int g = 0; g < G && load_ok; ++g) {
            auto& st = stages[g];
            auto& vk = *st.vk;
            const auto& sp = plan.stages[g];

            st.off_rope_inv = vk.upload_aux_f32(cfg.rope_inv_freq);
            if (st.off_rope_inv == UINT32_MAX) { load_ok = false; break; }

            size_t rem_gpu_bytes = (size_t)(sp.weight_bytes + sp.lm_head_bytes);
            int n_loc = st.layer_end - st.layer_start;
            st.layers.resize(n_loc);

            auto upload_mat = [&](const std::string& tname, GpuMat& dst) -> bool {
                if (!streamer.stream_matrix_to_gpu(tname, vk, rem_gpu_bytes, dst, raw_scratch, direct_bnc))
                    return false;
                size_t nb = gpu_matrix_bytes(dst.qtype, dst.N, dst.K);
                rem_gpu_bytes = (rem_gpu_bytes > nb) ? (rem_gpu_bytes - nb) : 0;
                uploaded_bytes += nb;
                return true;
            };
            auto upload_vec_opt = [&](const std::string& tname, uint32_t& out_off, bool required) -> bool {
                if (!streamer.find_tensor(tname)) {
                    out_off = UINT32_MAX;
                    return !required;
                }
                std::vector<float> tmp;
                if (!streamer.read_tensor_f32(tname, tmp)) return false;
                out_off = vk.upload_aux_f32(tmp);
                return out_off != UINT32_MAX;
            };

            for (int ll = 0; ll < n_loc; ++ll) {
                int l = st.layer_start + ll;
                std::string bp = "blk." + std::to_string(l) + ".";
                auto& lw = st.layers[ll];

                if (!upload_mat(bp + "attn_q.weight", lw.wq) ||
                    !upload_mat(bp + "attn_k.weight", lw.wk) ||
                    !upload_mat(bp + "attn_v.weight", lw.wv) ||
                    !upload_mat(bp + "attn_output.weight", lw.wo) ||
                    !upload_mat(bp + "ffn_gate.weight", lw.wgate) ||
                    !upload_mat(bp + "ffn_up.weight", lw.wup) ||
                    !upload_mat(bp + "ffn_down.weight", lw.wdown)) {
                    load_ok = false;
                    break;
                }
                if (!upload_vec_opt(bp + "attn_norm.weight", lw.off_attn_norm, true) ||
                    !upload_vec_opt(bp + "ffn_norm.weight", lw.off_ffn_norm, true) ||
                    !upload_vec_opt(bp + "attn_q_norm.weight", lw.off_q_norm, false) ||
                    !upload_vec_opt(bp + "attn_k_norm.weight", lw.off_k_norm, false) ||
                    !upload_vec_opt(bp + "post_attention_norm.weight", lw.off_post_attn_norm, false) ||
                    !upload_vec_opt(bp + "post_ffw_norm.weight", lw.off_post_ffn_norm, false) ||
                    !upload_vec_opt(bp + "attn_q.bias", lw.off_bq, false) ||
                    !upload_vec_opt(bp + "attn_k.bias", lw.off_bk, false) ||
                    !upload_vec_opt(bp + "attn_v.bias", lw.off_bv, false)) {
                    load_ok = false;
                    break;
                }

                double rss_g = 0.0, hwm_g = 0.0;
                read_proc_mem_gib(rss_g, hwm_g);
                std::printf("\r[MGPU LOAD] GPU %d/%d | Layer %3d/%3d | Slabs=%zu | GPU VRAM=%.2f GiB | Host VmRSS=%.2f GiB (VmHWM=%.2f GiB)   ",
                            g + 1, G, l + 1, cfg.n_layers, vk.weight_slabs.size(),
                            (double)vk.allocated_vram_bytes / 1073741824.0, rss_g, hwm_g);
                std::fflush(stdout);
            }

            if (load_ok && g == G - 1) {
                const std::string lm_name = cfg.tie_embeddings ? "token_embd.weight" : "output.weight";
                if (!upload_vec_opt("output_norm.weight", st.off_output_norm, true) ||
                    !upload_mat(lm_name, st.lm_head)) {
                    load_ok = false;
                }
            }

            // Release 128 MiB staging buffer immediately after this GPU's weights are resident in VRAM!
            vk.release_staging();
        }

        orochi::os_io::aligned_free_bytes(raw_scratch);
        orochi::os_io::aligned_free_bytes(direct_bnc);
        std::printf("\n");

        if (!load_ok) return false;

        double load_sec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        total_alloc_vram_gib = 0.0;
        for (const auto& st : stages) {
            total_alloc_vram_gib += (double)st.vk->allocated_vram_bytes / 1073741824.0;
        }
        read_proc_mem_gib(post_load_rss_gib, post_load_hwm_gib);

        std::printf("[MGPU READY] Loaded %.2f GiB into %zu GPU(s) in %.1fs (%.2f GB/s)\n",
                    (double)uploaded_bytes / 1073741824.0, stages.size(), load_sec,
                    (double)uploaded_bytes / (1e9 * load_sec));
        std::printf("[MGPU MEM]   Total GPU VRAM: %.2f GiB | Host VmRSS: %.3f GiB | Peak Host VmHWM: %.3f GiB (Zero-Mirror Target <= 2.00 GiB)\n",
                    total_alloc_vram_gib, post_load_rss_gib, post_load_hwm_gib);
        std::fflush(stdout);
        return true;
    }

    // Forward B tokens (1 <= B <= MAX_BATCH) starting at position pos0 across all pipeline stages.
    // When compute_logits == true:
    //   - all_logits == false: computes logits for the last token only -> out_logits has [vocab_size] floats.
    //   - all_logits == true:  computes logits for ALL B tokens (B <= MAX_SPEC_BATCH) in ONE batched LM-head pass
    //                          -> out_logits has [B * vocab_size] tightly-packed floats (token t at t * vocab_size).
    bool forward_tokens(const int* token_ids, int B, int pos0,
                        bool compute_logits, std::vector<float>* out_logits,
                        double* out_xfer_ms = nullptr,
                        bool all_logits = false) {
        if (B <= 0 || B > (int)MAX_BATCH || stages.empty()) return false;
        if (pos0 < 0 || pos0 + B > plan.effective_ctx) return false;
        if (compute_logits && all_logits && B > (int)MAX_SPEC_BATCH) return false;
        const auto& cfg = streamer.cfg;
        const int G = (int)stages.size();
        const uint32_t uB = (uint32_t)B;
        const uint32_t n_hid_floats = uB * H4;
        const float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);

        // 1. Lazy single-row disk embedding lookup directly into GPU 0's HOST_CACHED mailbox (0 GiB RAM!)
        float* mb0 = (float*)stages[0].vk->b_mailbox.mapped;
        for (int t = 0; t < B; ++t) {
            float* dst = mb0 + (size_t)t * H4;
            if (!streamer.read_token_embedding(token_ids[t], dst)) return false;
            for (uint32_t p = (uint32_t)cfg.n_embd; p < H4; ++p) dst[p] = 0.0f;
        }

        double xfer_ms_sum = 0.0;

        // 2. Execute each GPU stage in one fused Vulkan command buffer submission
        for (int g = 0; g < G; ++g) {
            auto& st = stages[g];
            auto& vk = *st.vk;
            const int n_loc = (int)st.layers.size();

            vk.begin_cmd();
            // Upload hidden states from mailbox -> b_x[off_x_res]
            vk.cmd_copy_mailbox_to_x(off_x_res, n_hid_floats);
            vk.barrier_transfer_to_compute();

            for (int ll = 0; ll < n_loc; ++ll) {
                const auto& lw = st.layers[ll];
                const uint32_t kv_layer_base = (uint32_t)((uint64_t)ll * (uint64_t)cfg.n_kv_heads *
                                                          (uint64_t)plan.effective_ctx * (uint64_t)cfg.head_dim);

                // 1) Pre-attention RMSNorm: b_x[res] -> b_x[norm]
                vk.cmd_rmsnorm(off_x_res, off_x_norm, lw.off_attn_norm,
                               (uint32_t)cfg.n_embd, uB, H4, H4, cfg.rms_norm_eps);
                vk.barrier_compute();

                // 2) Q, K, V projections (concurrent dispatches, shared Q8_16 DP4A for B=1!)
                if (uB == 1u && (vk.can_dp4a(lw.wq) || vk.can_dp4a(lw.wk) || vk.can_dp4a(lw.wv))) {
                    vk.cmd_quantize_q8(off_x_norm, off_x_q8, (uint32_t)cfg.n_embd);
                    vk.barrier_compute();
                }
                vk.cmd_matmul_dp4a(lw.wq, off_x_norm, off_x_q8, off_y_q, uB, H4, QD4);
                vk.cmd_matmul_dp4a(lw.wk, off_x_norm, off_x_q8, off_y_k, uB, H4, KVD4);
                vk.cmd_matmul_dp4a(lw.wv, off_x_norm, off_x_q8, off_y_v, uB, H4, KVD4);
                vk.barrier_compute();

                // 3) Optional QKV bias (Qwen2)
                if (lw.off_bq != UINT32_MAX || lw.off_bk != UINT32_MAX || lw.off_bv != UINT32_MAX) {
                    if (lw.off_bq != UINT32_MAX) vk.cmd_bias_add_y(off_y_q, lw.off_bq, (uint32_t)(cfg.n_heads * cfg.head_dim), uB, QD4);
                    if (lw.off_bk != UINT32_MAX) vk.cmd_bias_add_y(off_y_k, lw.off_bk, (uint32_t)(cfg.n_kv_heads * cfg.head_dim), uB, KVD4);
                    if (lw.off_bv != UINT32_MAX) vk.cmd_bias_add_y(off_y_v, lw.off_bv, (uint32_t)(cfg.n_kv_heads * cfg.head_dim), uB, KVD4);
                    vk.barrier_compute();
                }

                // 4) Optional QK-Norm + RoPE on Q, and K-Norm + RoPE + FP16 KV Cache Write (concurrent!)
                vk.cmd_rope_q(off_y_q, st.off_rope_inv, lw.off_q_norm,
                              (uint32_t)cfg.n_heads, (uint32_t)cfg.head_dim, (uint32_t)cfg.rot_dim,
                              (uint32_t)pos0, uB, QD4, cfg.rope_is_neox, cfg.rms_norm_eps);
                vk.cmd_rope_kv_write(off_y_k, off_y_v, st.off_rope_inv, kv_layer_base, lw.off_k_norm,
                                     (uint32_t)cfg.n_kv_heads, (uint32_t)cfg.head_dim, (uint32_t)cfg.rot_dim,
                                     (uint32_t)pos0, uB, KVD4, (uint32_t)plan.effective_ctx,
                                     cfg.rope_is_neox, cfg.rms_norm_eps);
                vk.barrier_compute();

                // 5) FP16 KV-Cache Flash Online-Softmax GQA Attention -> b_x[off_x_aout]
                vk.cmd_attn_gqa(off_y_q, off_x_aout, kv_layer_base,
                                (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads, (uint32_t)cfg.head_dim,
                                QD4, QD4, (uint32_t)pos0, uB, (uint32_t)plan.effective_ctx,
                                (uint32_t)cfg.sliding_window, attn_scale, cfg.attn_logit_softcapping);
                vk.barrier_compute();

                // 6) Output projection: b_x[aout] -> b_y[sub]
                if (uB == 1u && vk.can_dp4a(lw.wo)) {
                    vk.cmd_quantize_q8(off_x_aout, off_x_q8, (uint32_t)(cfg.n_heads * cfg.head_dim));
                    vk.barrier_compute();
                }
                vk.cmd_matmul_dp4a(lw.wo, off_x_aout, off_x_q8, off_y_sub, uB, QD4, H4);
                vk.barrier_compute();

                // 7) Optional post-attention norm (Gemma-2/3)
                if (lw.off_post_attn_norm != UINT32_MAX) {
                    vk.cmd_rmsnorm(off_y_sub, off_y_sub, lw.off_post_attn_norm,
                                   (uint32_t)cfg.n_embd, uB, H4, H4, cfg.rms_norm_eps, true, true);
                    vk.barrier_compute();
                }

                // 8) Residual Add: b_x[res] += b_y[sub]
                vk.cmd_res_add(off_y_sub, off_x_res, (uint32_t)cfg.n_embd, uB, H4, H4);
                vk.barrier_compute();

                // 9) Pre-FFN RMSNorm: b_x[res] -> b_x[norm]
                vk.cmd_rmsnorm(off_x_res, off_x_norm, lw.off_ffn_norm,
                               (uint32_t)cfg.n_embd, uB, H4, H4, cfg.rms_norm_eps);
                vk.barrier_compute();

                // 10) FFN Gate + Up projections (concurrent, shared Q8_16 DP4A for B=1!)
                if (uB == 1u && (vk.can_dp4a(lw.wgate) || vk.can_dp4a(lw.wup))) {
                    vk.cmd_quantize_q8(off_x_norm, off_x_q8, (uint32_t)cfg.n_embd);
                    vk.barrier_compute();
                }
                vk.cmd_matmul_dp4a(lw.wgate, off_x_norm, off_x_q8, off_y_gate, uB, H4, FF4);
                vk.cmd_matmul_dp4a(lw.wup,   off_x_norm, off_x_q8, off_y_up,   uB, H4, FF4);
                vk.barrier_compute();

                // 11) SwiGLU (or GeGLU for Gemma): b_y[gate], b_y[up] -> b_x[ffact]
                vk.cmd_act_mul(off_y_gate, off_y_up, off_x_ffact,
                               (uint32_t)cfg.n_ff, uB, FF4, FF4, cfg.use_geglu);
                vk.barrier_compute();

                // 12) FFN Down projection: b_x[ffact] -> b_y[sub]
                if (uB == 1u && vk.can_dp4a(lw.wdown)) {
                    vk.cmd_quantize_q8(off_x_ffact, off_x_q8, (uint32_t)cfg.n_ff);
                    vk.barrier_compute();
                }
                vk.cmd_matmul_dp4a(lw.wdown, off_x_ffact, off_x_q8, off_y_sub, uB, FF4, H4);
                vk.barrier_compute();

                // 13) Optional post-FFN norm (Gemma-2/3)
                if (lw.off_post_ffn_norm != UINT32_MAX) {
                    vk.cmd_rmsnorm(off_y_sub, off_y_sub, lw.off_post_ffn_norm,
                                   (uint32_t)cfg.n_embd, uB, H4, H4, cfg.rms_norm_eps, true, true);
                    vk.barrier_compute();
                }

                // 14) Residual Add: b_x[res] += b_y[sub]
                vk.cmd_res_add(off_y_sub, off_x_res, (uint32_t)cfg.n_embd, uB, H4, H4);
                vk.barrier_compute();
            }

            if (g < G - 1) {
                // Copy stage output hidden states -> HOST_CACHED mailbox for next GPU
                vk.barrier_compute_to_transfer();
                vk.cmd_copy_x_to_mailbox(off_x_res, n_hid_floats);
            } else if (compute_logits) {
                if (all_logits) {
                    // Last GPU: batched final RMSNorm + batched LM head GEMM for ALL B tokens -> mailbox
                    vk.cmd_rmsnorm(off_x_res, off_x_norm, st.off_output_norm,
                                   (uint32_t)cfg.n_embd, uB, H4, H4, cfg.rms_norm_eps);
                    vk.barrier_compute();
                    vk.cmd_matmul(st.lm_head, off_x_norm, off_y_logits, uB, H4, V4);
                    vk.barrier_compute();
                    if (cfg.final_logit_softcapping > 0.0f) {
                        for (uint32_t t = 0; t < uB; ++t) {
                            vk.cmd_logit_softcap(off_y_logits + t * V4, (uint32_t)cfg.vocab_size,
                                                 cfg.final_logit_softcapping, 1.0f);
                        }
                        vk.barrier_compute();
                    }
                    vk.barrier_compute_to_transfer();
                    vk.cmd_copy_y_to_mailbox(off_y_logits, uB * V4);
                } else {
                    // Last GPU: final RMSNorm on the last token + LM head GEMV -> mailbox
                    uint32_t last_tok_x = off_x_res + (uB - 1u) * H4;
                    vk.cmd_rmsnorm(last_tok_x, off_x_norm, st.off_output_norm,
                                   (uint32_t)cfg.n_embd, 1u, H4, H4, cfg.rms_norm_eps);
                    vk.barrier_compute();
                    if (vk.can_dp4a(st.lm_head)) {
                        vk.cmd_quantize_q8(off_x_norm, off_x_q8, (uint32_t)cfg.n_embd);
                        vk.barrier_compute();
                        vk.cmd_gemv_dp4a(st.lm_head, off_x_q8, off_y_logits);
                    } else {
                        vk.cmd_gemv(st.lm_head, off_x_norm, off_y_logits);
                    }
                    vk.barrier_compute();
                    if (cfg.final_logit_softcapping > 0.0f) {
                        vk.cmd_logit_softcap(off_y_logits, (uint32_t)cfg.vocab_size, cfg.final_logit_softcapping, 1.0f);
                        vk.barrier_compute();
                    }
                    vk.barrier_compute_to_transfer();
                    vk.cmd_copy_y_to_mailbox(off_y_logits, (uint32_t)cfg.vocab_size);
                }
            }

            if (!vk.submit_and_wait()) return false;

            // Inter-GPU handoff via HOST_CACHED mailbox (only B * dim * 4B: e.g. 64 KiB for 405B decode!)
            if (g < G - 1) {
                auto tx0 = std::chrono::steady_clock::now();
                std::memcpy(stages[g + 1].vk->b_mailbox.mapped,
                            vk.b_mailbox.mapped,
                            (size_t)n_hid_floats * 4ULL);
                xfer_ms_sum += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tx0).count();
            }
        }

        if (compute_logits && out_logits) {
            const size_t V = (size_t)cfg.vocab_size;
            if (all_logits) {
                out_logits->resize((size_t)B * V);
                const float* mb_last = (const float*)stages.back().vk->b_mailbox.mapped;
                if (V4 == (uint32_t)V) {
                    std::memcpy(out_logits->data(), mb_last, (size_t)B * V * 4ULL);
                } else {
                    for (int t = 0; t < B; ++t) {
                        std::memcpy(out_logits->data() + (size_t)t * V,
                                    mb_last + (size_t)t * (size_t)V4,
                                    V * 4ULL);
                    }
                }
            } else {
                out_logits->resize(V);
                std::memcpy(out_logits->data(), stages.back().vk->b_mailbox.mapped, V * 4ULL);
            }
        }
        if (out_xfer_ms) *out_xfer_ms = xfer_ms_sum;
        return true;
    }

    // Convenience wrapper for speculative verification: forwards B <= MAX_SPEC_BATCH tokens and returns
    // tightly-packed logits [B * vocab_size] for ALL B tokens in ONE single batched pass.
    bool forward_tokens_all_logits(const int* token_ids, int B, int pos0,
                                   std::vector<float>& out_logits,
                                   double* out_xfer_ms = nullptr) {
        return forward_tokens(token_ids, B, pos0, true, &out_logits, out_xfer_ms, true);
    }

    bool is_stop_token(int id) const {
        for (int s : streamer.cfg.stop_ids) if (s == id) return true;
        return false;
    }

    std::string generate_stream(const std::string& prompt_text,
                                int max_new_tokens,
                                std::function<bool(const std::string&, int, double)> on_piece,
                                std::function<bool(int, int)> on_pf,
                                double& out_pf_tps,
                                double& out_dec_tps,
                                int& out_gen_toks,
                                int* out_prompt_toks = nullptr,
                                bool* out_hit_eos = nullptr) {
        out_pf_tps = 0.0;
        out_dec_tps = 0.0;
        out_gen_toks = 0;
        if (out_hit_eos) *out_hit_eos = false;

        std::vector<int> prompt_ids = streamer.tok.encode(prompt_text);
        if (prompt_ids.empty() && streamer.cfg.bos_id >= 0) {
            prompt_ids.push_back(streamer.cfg.bos_id);
        }
        // Prepend BOS if model expects it and prompt didn't start with a special BOS token
        if (streamer.cfg.bos_id >= 0 && !prompt_ids.empty() && prompt_ids[0] != streamer.cfg.bos_id) {
            std::string first_tok = (prompt_ids[0] >= 0 && prompt_ids[0] < (int)streamer.tok.id_to_tok.size())
                                    ? streamer.tok.id_to_tok[prompt_ids[0]] : "";
            if (first_tok != "<|begin_of_text|>" && first_tok != "<bos>" && first_tok != "<s>" &&
                first_tok != "<|im_start|>") {
                prompt_ids.insert(prompt_ids.begin(), streamer.cfg.bos_id);
            }
        }

        const int max_ctx = plan.effective_ctx;
        if ((int)prompt_ids.size() >= max_ctx - 1) {
            prompt_ids.resize((size_t)(max_ctx - 2));
        }
        const int n_prompt = (int)prompt_ids.size();
        if (out_prompt_toks) *out_prompt_toks = n_prompt;
        if (n_prompt <= 0) return {};

        // Compute longest matching KV prefix so multi-turn chats skip already-cached tokens
        int common = 0;
        int lim = std::min((int)cached_tokens.size(), n_prompt - 1);
        while (common < lim && cached_tokens[common] == prompt_ids[common]) ++common;
        cached_tokens.resize((size_t)common);

        // Prefill remaining prompt tokens in chunks of MAX_BATCH
        std::vector<float> logits;
        auto t_pf0 = std::chrono::steady_clock::now();
        int n_new_pf = n_prompt - common;
        for (int off = common; off < n_prompt; off += (int)MAX_BATCH) {
            int bc = std::min((int)MAX_BATCH, n_prompt - off);
            bool need_logits = (off + bc == n_prompt);
            if (!forward_tokens(prompt_ids.data() + off, bc, off, need_logits, need_logits ? &logits : nullptr)) {
                return {};
            }
            for (int k = 0; k < bc; ++k) cached_tokens.push_back(prompt_ids[off + k]);
            if (on_pf && !on_pf(off + bc - common, n_new_pf)) return {};
        }
        double pf_sec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
        out_pf_tps = (double)n_new_pf / pf_sec;

        // Decode loop (B = 1)
        const int fallback_eos = (streamer.cfg.eos_id >= 0) ? streamer.cfg.eos_id : 0;
        int cur_pos = n_prompt;
        int budget = std::min(max_new_tokens, std::max(0, max_ctx - cur_pos - 1));
        std::string full_out;
        double xfer_total_ms = 0.0;
        auto t_dec0 = std::chrono::steady_clock::now();

        for (int step = 0; step < budget; ++step) {
            int next_id = orochi::tiered::sample_token_clean(
                logits, samp_temp, samp_top_k, samp_top_p, fallback_eos, rng);
            if (is_stop_token(next_id)) {
                if (out_hit_eos) *out_hit_eos = true;
                break;
            }
            out_gen_toks++;
            std::string piece = streamer.tok.decode_token(next_id);
            full_out += piece;
            double dt_now = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count());
            double cur_tps = (double)out_gen_toks / dt_now;
            if (on_piece && !on_piece(piece, out_gen_toks, cur_tps)) break;

            if (step + 1 < budget) {
                double xfer_ms = 0.0;
                if (!forward_tokens(&next_id, 1, cur_pos, true, &logits, &xfer_ms)) break;
                xfer_total_ms += xfer_ms;
                cached_tokens.push_back(next_id);
                cur_pos++;
            }
        }

        double dec_sec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count());
        out_dec_tps = (out_gen_toks > 0) ? ((double)out_gen_toks / dec_sec) : 0.0;
        last_xfer_ms_per_tok = (out_gen_toks > 1) ? (xfer_total_ms / (double)(out_gen_toks - 1)) : 0.0;
        return full_out;
    }
};

} // namespace orochi::mgpu
