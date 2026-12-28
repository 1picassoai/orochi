#pragma once
// tp_runner.hpp — Multi-GPU Pure-Vulkan 1.2 Megatron-LM Tensor Parallelism Engine (--tp)
// All G GPUs execute every Transformer layer CONCURRENTLY on dedicated persistent threads:
//   - Column-Parallel sharding: W_Q, W_K, W_V, W_gate, W_up, lm_head (row-sliced across GPUs)
//   - Row-Parallel sharding:    W_O, W_down (block-aligned column-sliced -> zero dequant/requant!)
//   - Sharded FP16 KV cache:    n_kv_heads / G per GPU (or replicated head when n_kv_heads < G)
//   - Lock-free atomic spin barrier + single-pass AVX-512/AVX2 HOST_CACHED AllReduce (2x/layer)
//   - Pre-recorded reusable Vulkan command buffers for decode Half-Layer B (FFN) & Final LM Head
//   - Zero host-RAM model mirror: single-pass O_DIRECT NVMe -> staging -> DEVICE_LOCAL VRAM (VmHWM <= 0.6 GiB)
#include "gguf_direct_streamer.hpp"
#include "pipeline_planner.hpp"
#include "vk_device_ctx.hpp"
#include "../tiered_common.hpp"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace orochi::mgpu {

static inline void tp_cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Single-pass AVX-512 / AVX2 / auto-vectorized sum + broadcast across G HOST_CACHED mailboxes
static inline void tp_allreduce_sum_broadcast(float* const* bufs, int G, uint32_t n) {
    if (G <= 1 || n == 0u) return;

    if (G == 4) {
        float* b0 = bufs[0];
        float* b1 = bufs[1];
        float* b2 = bufs[2];
        float* b3 = bufs[3];
        uint32_t i = 0u;
#if defined(__AVX512F__)
        for (; i + 16u <= n; i += 16u) {
            __m512 s01 = _mm512_add_ps(_mm512_loadu_ps(b0 + i), _mm512_loadu_ps(b1 + i));
            __m512 s23 = _mm512_add_ps(_mm512_loadu_ps(b2 + i), _mm512_loadu_ps(b3 + i));
            __m512 sum = _mm512_add_ps(s01, s23);
            _mm512_storeu_ps(b0 + i, sum);
            _mm512_storeu_ps(b1 + i, sum);
            _mm512_storeu_ps(b2 + i, sum);
            _mm512_storeu_ps(b3 + i, sum);
        }
#elif defined(__AVX2__)
        for (; i + 8u <= n; i += 8u) {
            __m256 s01 = _mm256_add_ps(_mm256_loadu_ps(b0 + i), _mm256_loadu_ps(b1 + i));
            __m256 s23 = _mm256_add_ps(_mm256_loadu_ps(b2 + i), _mm256_loadu_ps(b3 + i));
            __m256 sum = _mm256_add_ps(s01, s23);
            _mm256_storeu_ps(b0 + i, sum);
            _mm256_storeu_ps(b1 + i, sum);
            _mm256_storeu_ps(b2 + i, sum);
            _mm256_storeu_ps(b3 + i, sum);
        }
#endif
        for (; i < n; ++i) {
            float sum = (b0[i] + b1[i]) + (b2[i] + b3[i]);
            b0[i] = sum; b1[i] = sum; b2[i] = sum; b3[i] = sum;
        }
        return;
    }

    if (G == 2) {
        float* b0 = bufs[0];
        float* b1 = bufs[1];
        uint32_t i = 0u;
#if defined(__AVX512F__)
        for (; i + 16u <= n; i += 16u) {
            __m512 sum = _mm512_add_ps(_mm512_loadu_ps(b0 + i), _mm512_loadu_ps(b1 + i));
            _mm512_storeu_ps(b0 + i, sum);
            _mm512_storeu_ps(b1 + i, sum);
        }
#elif defined(__AVX2__)
        for (; i + 8u <= n; i += 8u) {
            __m256 sum = _mm256_add_ps(_mm256_loadu_ps(b0 + i), _mm256_loadu_ps(b1 + i));
            _mm256_storeu_ps(b0 + i, sum);
            _mm256_storeu_ps(b1 + i, sum);
        }
#endif
        for (; i < n; ++i) {
            float sum = b0[i] + b1[i];
            b0[i] = sum; b1[i] = sum;
        }
        return;
    }

    // General G (e.g. 3, 6, 8)
    float* b0 = bufs[0];
    for (int g = 1; g < G; ++g) {
        const float* bg = bufs[g];
        uint32_t i = 0u;
#if defined(__AVX512F__)
        for (; i + 16u <= n; i += 16u) {
            _mm512_storeu_ps(b0 + i, _mm512_add_ps(_mm512_loadu_ps(b0 + i), _mm512_loadu_ps(bg + i)));
        }
#elif defined(__AVX2__)
        for (; i + 8u <= n; i += 8u) {
            _mm256_storeu_ps(b0 + i, _mm256_add_ps(_mm256_loadu_ps(b0 + i), _mm256_loadu_ps(bg + i)));
        }
#endif
        for (; i < n; ++i) b0[i] += bg[i];
    }
    const size_t nbytes = (size_t)n * 4ULL;
    for (int g = 1; g < G; ++g) {
        std::memcpy(bufs[g], b0, nbytes);
    }
}

struct TpLayerWeights {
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

struct TpGpuPlan {
    GpuInfo gpu;
    int tp_rank = 0;
    uint32_t q_start = 0, q_count = 0;
    uint32_t kv_start = 0, kv_count = 0;
    uint32_t n_heads_local = 0;
    uint32_t n_kv_heads_local = 0;
    uint32_t ff_start = 0, ff_count = 0;
    uint32_t v_start = 0, v_count = 0;
    uint64_t weight_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t lm_head_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t est_used_bytes = 0;
    uint64_t est_free_bytes = 0;
};

struct TpPlan {
    std::vector<TpGpuPlan> gpus;
    int effective_ctx = 4096;
    uint64_t total_vram_bytes = 0;
    uint64_t total_weight_bytes = 0;
    uint64_t total_kv_bytes = 0;
    uint64_t total_lm_head_bytes = 0;
};

struct TpGpuRuntime {
    std::unique_ptr<VkDeviceCtx> vk;
    int tp_rank = 0;

    // Local sharded dimensions & 4-float aligned buffer layout
    uint32_t n_heads_local = 0;
    uint32_t n_kv_heads_local = 0;
    uint32_t q_local = 0;
    uint32_t kv_local = 0;
    uint32_t ff_local = 0;
    uint32_t v_start = 0;
    uint32_t v_count = 0;

    uint32_t QD4_loc = 0, KVD4_loc = 0, FF4_loc = 0, V4_loc = 0;
    uint32_t off_x_res = 0, off_x_norm = 0, off_x_aout = 0, off_x_ffact = 0, off_x_q8 = 0;
    uint32_t off_y_q = 0, off_y_k = 0, off_y_v = 0;
    uint32_t off_y_sub = 0, off_y_gate = 0, off_y_up = 0, off_y_logits = 0;

    uint32_t off_rope_inv = UINT32_MAX;
    uint32_t off_output_norm = UINT32_MAX;
    GpuMat lm_head;
    std::vector<TpLayerWeights> layers;

    // Pre-recorded reusable B=1 decode command buffers (zero CPU recording overhead for FFN & LM Head!)
    std::vector<VkCommandBuffer> cmd_ffn_dec;
    VkCommandBuffer cmd_lm_dec = VK_NULL_HANDLE;
};

class TensorParallelRunner {
public:
    static constexpr uint32_t MAX_BATCH = 32u;

    VkMultiInstance vk_inst;
    GgufDirectStreamer streamer;
    TpPlan plan;
    std::vector<TpGpuRuntime> gpus;

    uint32_t H4 = 0;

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
    double last_allreduce_ms_per_tok = 0.0;

    static constexpr uint32_t align4(uint32_t x) { return (x + 3u) & ~3u; }

    TensorParallelRunner() = default;
    TensorParallelRunner(const TensorParallelRunner&) = delete;
    TensorParallelRunner& operator=(const TensorParallelRunner&) = delete;
    ~TensorParallelRunner() { stop_workers(); }

    void reset_state() {
        cached_tokens.clear();
    }

    int kv_len() const {
        return (int)cached_tokens.size();
    }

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
        stop_workers();
        gpus.clear();
        cached_tokens.clear();

        auto t0 = std::chrono::steady_clock::now();

        if (!vk_inst.init()) return false;
        std::vector<GpuInfo> selected;
        if (!select_gpus_from_spec(vk_inst.gpus, gpus_spec, selected)) return false;

        std::printf("[TP INIT] Opening GGUF model (zero-mmap direct I/O): %s\n", model_path.c_str());
        std::fflush(stdout);
        if (!streamer.open_model(model_path)) return false;
        const auto& cfg = streamer.cfg;

        std::printf("[TP I/O]  Opened %zu shard(s) (%.2f GiB on disk | O_DIRECT=%s | RoPE=%s | QK-Norm=%s)\n",
                    streamer.shard_paths.size(),
                    (double)streamer.total_disk_bytes / 1073741824.0,
                    streamer.has_odirect ? "ON" : "pread+DONTNEED",
                    cfg.rope_is_neox ? "NeoX" : "Interleaved",
                    cfg.has_qk_norm ? "ON" : "OFF");

        const int G = (int)selected.size();
        const int L = cfg.n_layers;
        H4 = align4((uint32_t)cfg.n_embd);

        // Compute dynamic aux buffer requirement (all L layers' 1D norms/biases live on every TP GPU)
        uint64_t est_aux_floats = (uint64_t)cfg.rot_dim + (uint64_t)cfg.n_embd + 1024ULL;
        est_aux_floats += (uint64_t)L * (2ULL * (uint64_t)cfg.n_embd + 2ULL * (uint64_t)cfg.head_dim + 64ULL);
        if (cfg.has_post_norms) est_aux_floats += (uint64_t)L * 2ULL * (uint64_t)cfg.n_embd;
        if (cfg.has_qkv_bias) {
            est_aux_floats += (uint64_t)L * (uint64_t)(cfg.n_heads + 2 * cfg.n_kv_heads) * (uint64_t)cfg.head_dim;
        }
        VkDeviceSize aux_bytes = std::max<VkDeviceSize>(
            32ULL * 1024ULL * 1024ULL,
            ((VkDeviceSize)(est_aux_floats * 4ULL) + (8ULL * 1024ULL * 1024ULL) + 65535ULL) & ~65535ULL);

        if (!build_tp_plan(selected, requested_ctx, aux_bytes)) return false;
        print_tp_plan();

        // Initialize all G Vulkan 1.2 device contexts
        gpus.resize(G);
        for (int g = 0; g < G; ++g) {
            const auto& gp = plan.gpus[g];
            auto& rt = gpus[g];
            rt.tp_rank          = g;
            rt.n_heads_local    = gp.n_heads_local;
            rt.n_kv_heads_local = gp.n_kv_heads_local;
            rt.q_local          = gp.q_count;
            rt.kv_local         = gp.kv_count;
            rt.ff_local         = gp.ff_count;
            rt.v_start          = gp.v_start;
            rt.v_count          = gp.v_count;

            rt.QD4_loc  = align4(rt.q_local);
            rt.KVD4_loc = align4(rt.kv_local);
            rt.FF4_loc  = align4(rt.ff_local);
            rt.V4_loc   = align4(rt.v_count);

            rt.off_x_res   = 0u;
            rt.off_x_norm  = MAX_BATCH * H4;
            rt.off_x_aout  = 2u * MAX_BATCH * H4;
            rt.off_x_ffact = rt.off_x_aout + MAX_BATCH * rt.QD4_loc;
            rt.off_x_q8    = rt.off_x_ffact + MAX_BATCH * rt.FF4_loc;
            uint32_t max_k_q8 = std::max({H4, rt.QD4_loc, rt.FF4_loc});
            uint32_t q8_u32s  = ((max_k_q8 + 15u) / 16u) * 6u;
            uint32_t x_floats = rt.off_x_q8 + align4(q8_u32s);

            rt.off_y_q      = 0u;
            rt.off_y_k      = MAX_BATCH * rt.QD4_loc;
            rt.off_y_v      = rt.off_y_k + MAX_BATCH * rt.KVD4_loc;
            rt.off_y_sub    = 0u;
            rt.off_y_gate   = 0u;
            rt.off_y_up     = MAX_BATCH * rt.FF4_loc;
            rt.off_y_logits = 0u;
            uint32_t y_floats = std::max({
                rt.off_y_v + MAX_BATCH * rt.KVD4_loc,
                2u * MAX_BATCH * rt.FF4_loc,
                MAX_BATCH * H4,
                rt.V4_loc
            });
            uint32_t mb_floats = std::max(MAX_BATCH * H4, rt.V4_loc);

            VkDeviceSize x_bytes  = (VkDeviceSize)x_floats * 4ULL;
            VkDeviceSize y_bytes  = (VkDeviceSize)y_floats * 4ULL;
            VkDeviceSize mb_bytes = std::max<VkDeviceSize>(65536ULL, (VkDeviceSize)mb_floats * 4ULL);
            VkDeviceSize kv_bytes = std::max<VkDeviceSize>(4096ULL, (VkDeviceSize)gp.kv_bytes);

            rt.vk = std::make_unique<VkDeviceCtx>();
            if (!rt.vk->init(gp.gpu, shaders, x_bytes, y_bytes, mb_bytes, kv_bytes, aux_bytes)) {
                return false;
            }
            std::printf("[TP VK]   Rank %d -> GPU %d (%s): Vulkan 1.2 ready | Wave32=%s | DP4A=%s | KV=%.2f GiB | Mailbox=%.2f MiB\n",
                        g, gp.gpu.ordinal, gp.gpu.name.c_str(),
                        rt.vk->wave32_enforced ? "FORCED" : "default",
                        rt.vk->has_dp4a ? "ON" : "OFF",
                        (double)kv_bytes / 1073741824.0,
                        (double)mb_bytes / (1024.0 * 1024.0));
        }
        std::fflush(stdout);

        // Cap total staging across ALL G GPUs to 128 MiB (e.g., 32 MiB/GPU for TP=4) -> VmHWM stays <= 0.6 GiB!
        VkDeviceSize stage_per_gpu = std::max<VkDeviceSize>(
            16ULL * 1024ULL * 1024ULL,
            (VkDeviceCtx::STAGING_BYTES / (VkDeviceSize)G) & ~4095ULL);
        for (int g = 0; g < G; ++g) {
            if (!gpus[g].vk->ensure_staging(stage_per_gpu)) return false;
        }

        // Single reusable 16 MiB raw scratch + 4 MiB O_DIRECT bounce buffer (freed right after load!)
        void* p_raw = orochi::os_io::aligned_alloc_bytes(4096, 16ULL * 1024ULL * 1024ULL);
        void* p_bnc = orochi::os_io::aligned_alloc_bytes(4096,  4ULL * 1024ULL * 1024ULL);
        if (!p_raw || !p_bnc) {
            orochi::os_io::aligned_free_bytes(p_raw);
            orochi::os_io::aligned_free_bytes(p_bnc);
            std::fprintf(stderr, "[TP ERR] Failed allocating aligned 20 MiB I/O scratch!\n");
            return false;
        }
        uint8_t* raw_scratch = (uint8_t*)p_raw;
        uint8_t* direct_bnc  = (uint8_t*)p_bnc;

        std::vector<VkDeviceCtx*> vk_ptrs(G);
        std::vector<size_t> rem_hints(G);
        std::vector<uint32_t> wo_col_starts(G), wo_col_counts(G);
        std::vector<uint32_t> wd_col_starts(G), wd_col_counts(G);
        for (int g = 0; g < G; ++g) {
            vk_ptrs[g] = gpus[g].vk.get();
            rem_hints[g] = (size_t)(plan.gpus[g].weight_bytes + plan.gpus[g].lm_head_bytes);
            wo_col_starts[g] = plan.gpus[g].q_start;
            wo_col_counts[g] = plan.gpus[g].q_count;
            wd_col_starts[g] = plan.gpus[g].ff_start;
            wd_col_counts[g] = plan.gpus[g].ff_count;
            gpus[g].layers.resize(L);
            gpus[g].off_rope_inv = gpus[g].vk->upload_aux_f32(cfg.rope_inv_freq);
            if (gpus[g].off_rope_inv == UINT32_MAX) {
                orochi::os_io::aligned_free_bytes(raw_scratch); orochi::os_io::aligned_free_bytes(direct_bnc);
                return false;
            }
        }

        uint64_t uploaded_bytes = 0;
        bool load_ok = true;

        auto account_upload = [&](int g, const GpuMat& m) {
            size_t nb = gpu_matrix_bytes(m.qtype, m.N, m.K);
            rem_hints[g] = (rem_hints[g] > nb) ? (rem_hints[g] - nb) : 0;
            uploaded_bytes += nb;
        };

        auto upload_vec_replicated = [&](const std::string& tname, bool required,
                                         std::function<void(int, uint32_t)> set_off) -> bool {
            if (!streamer.find_tensor(tname)) {
                for (int g = 0; g < G; ++g) set_off(g, UINT32_MAX);
                return !required;
            }
            std::vector<float> tmp;
            if (!streamer.read_tensor_f32(tname, tmp)) return false;
            for (int g = 0; g < G; ++g) {
                uint32_t off = gpus[g].vk->upload_aux_f32(tmp);
                if (off == UINT32_MAX) return false;
                set_off(g, off);
            }
            return true;
        };

        auto upload_vec_sliced = [&](const std::string& tname,
                                     const std::function<std::pair<uint32_t, uint32_t>(int)>& slice_fn,
                                     const std::function<void(int, uint32_t)>& set_off) -> bool {
            if (!streamer.find_tensor(tname)) {
                for (int g = 0; g < G; ++g) set_off(g, UINT32_MAX);
                return true;
            }
            std::vector<float> tmp;
            if (!streamer.read_tensor_f32(tname, tmp)) return false;
            for (int g = 0; g < G; ++g) {
                auto [st, cnt] = slice_fn(g);
                if ((size_t)st + (size_t)cnt > tmp.size()) return false;
                uint32_t off = gpus[g].vk->upload_aux_f32(tmp.data() + st, cnt);
                if (off == UINT32_MAX) return false;
                set_off(g, off);
            }
            return true;
        };

        // Single-pass layer-by-layer streaming: EVERY byte of the GGUF model is read from NVMe ONCE!
        for (int l = 0; l < L && load_ok; ++l) {
            std::string bp = "blk." + std::to_string(l) + ".";

            // 1) Column-parallel matrices (row-sliced directly from disk per GPU)
            for (int g = 0; g < G && load_ok; ++g) {
                const auto& gp = plan.gpus[g];
                auto& lw = gpus[g].layers[l];
                auto& vk = *gpus[g].vk;

                if (!streamer.stream_matrix_row_slice_to_gpu(bp + "attn_q.weight", vk,
                        gp.q_start, gp.q_count, rem_hints[g], lw.wq, raw_scratch, direct_bnc) ||
                    !streamer.stream_matrix_row_slice_to_gpu(bp + "attn_k.weight", vk,
                        gp.kv_start, gp.kv_count, rem_hints[g], lw.wk, raw_scratch, direct_bnc) ||
                    !streamer.stream_matrix_row_slice_to_gpu(bp + "attn_v.weight", vk,
                        gp.kv_start, gp.kv_count, rem_hints[g], lw.wv, raw_scratch, direct_bnc) ||
                    !streamer.stream_matrix_row_slice_to_gpu(bp + "ffn_gate.weight", vk,
                        gp.ff_start, gp.ff_count, rem_hints[g], lw.wgate, raw_scratch, direct_bnc) ||
                    !streamer.stream_matrix_row_slice_to_gpu(bp + "ffn_up.weight", vk,
                        gp.ff_start, gp.ff_count, rem_hints[g], lw.wup, raw_scratch, direct_bnc)) {
                    load_ok = false;
                    break;
                }
                account_upload(g, lw.wq);
                account_upload(g, lw.wk);
                account_upload(g, lw.wv);
                account_upload(g, lw.wgate);
                account_upload(g, lw.wup);
            }
            if (!load_ok) break;

            // 2) Row-parallel matrices (single NVMe pass -> block-aligned column slices fanned to all G GPUs!)
            std::vector<GpuMat*> wo_outs(G), wd_outs(G);
            for (int g = 0; g < G; ++g) {
                wo_outs[g] = &gpus[g].layers[l].wo;
                wd_outs[g] = &gpus[g].layers[l].wdown;
            }
            if (!streamer.stream_matrix_col_slices_multi_gpu(bp + "attn_output.weight", vk_ptrs,
                    wo_col_starts, wo_col_counts, rem_hints, wo_outs, raw_scratch, direct_bnc) ||
                !streamer.stream_matrix_col_slices_multi_gpu(bp + "ffn_down.weight", vk_ptrs,
                    wd_col_starts, wd_col_counts, rem_hints, wd_outs, raw_scratch, direct_bnc)) {
                load_ok = false;
                break;
            }
            for (int g = 0; g < G; ++g) {
                account_upload(g, gpus[g].layers[l].wo);
                account_upload(g, gpus[g].layers[l].wdown);
            }

            // 3) Tiny 1D norms (replicated) and optional QKV biases (sliced)
            if (!upload_vec_replicated(bp + "attn_norm.weight", true,
                    [&](int g, uint32_t o) { gpus[g].layers[l].off_attn_norm = o; }) ||
                !upload_vec_replicated(bp + "ffn_norm.weight", true,
                    [&](int g, uint32_t o) { gpus[g].layers[l].off_ffn_norm = o; }) ||
                !upload_vec_replicated(bp + "attn_q_norm.weight", false,
                    [&](int g, uint32_t o) { gpus[g].layers[l].off_q_norm = o; }) ||
                !upload_vec_replicated(bp + "attn_k_norm.weight", false,
                    [&](int g, uint32_t o) { gpus[g].layers[l].off_k_norm = o; }) ||
                !upload_vec_replicated(bp + "post_attention_norm.weight", false,
                    [&](int g, uint32_t o) { gpus[g].layers[l].off_post_attn_norm = o; }) ||
                !upload_vec_replicated(bp + "post_ffw_norm.weight", false,
                    [&](int g, uint32_t o) { gpus[g].layers[l].off_post_ffn_norm = o; }) ||
                !upload_vec_sliced(bp + "attn_q.bias",
                    [&](int g) { return std::make_pair(plan.gpus[g].q_start, plan.gpus[g].q_count); },
                    [&](int g, uint32_t o) { gpus[g].layers[l].off_bq = o; }) ||
                !upload_vec_sliced(bp + "attn_k.bias",
                    [&](int g) { return std::make_pair(plan.gpus[g].kv_start, plan.gpus[g].kv_count); },
                    [&](int g, uint32_t o) { gpus[g].layers[l].off_bk = o; }) ||
                !upload_vec_sliced(bp + "attn_v.bias",
                    [&](int g) { return std::make_pair(plan.gpus[g].kv_start, plan.gpus[g].kv_count); },
                    [&](int g, uint32_t o) { gpus[g].layers[l].off_bv = o; })) {
                load_ok = false;
                break;
            }

            double rss_g = 0.0, hwm_g = 0.0;
            read_proc_mem_gib(rss_g, hwm_g);
            std::printf("\r[TP LOAD] TP=%d | Layer %3d/%3d | VRAM/GPU=%.2f GiB | Host VmRSS=%.2f GiB (VmHWM=%.2f GiB)   ",
                        G, l + 1, L, (double)gpus[0].vk->allocated_vram_bytes / 1073741824.0, rss_g, hwm_g);
            std::fflush(stdout);
        }

        // 4) Output norm (replicated) + row-sharded LM head across all G GPUs
        if (load_ok) {
            const std::string lm_name = cfg.tie_embeddings ? "token_embd.weight" : "output.weight";
            if (!upload_vec_replicated("output_norm.weight", true,
                    [&](int g, uint32_t o) { gpus[g].off_output_norm = o; })) {
                load_ok = false;
            }
            for (int g = 0; g < G && load_ok; ++g) {
                const auto& gp = plan.gpus[g];
                if (!streamer.stream_matrix_row_slice_to_gpu(lm_name, *gpus[g].vk,
                        gp.v_start, gp.v_count, rem_hints[g], gpus[g].lm_head, raw_scratch, direct_bnc)) {
                    load_ok = false;
                    break;
                }
                account_upload(g, gpus[g].lm_head);
            }
        }

        // Release staging buffers immediately on ALL GPUs -> zero upload RAM retained during inference!
        for (int g = 0; g < G; ++g) {
            gpus[g].vk->release_staging();
        }
        orochi::os_io::aligned_free_bytes(raw_scratch);
        orochi::os_io::aligned_free_bytes(direct_bnc);
        std::printf("\n");

        if (!load_ok) return false;

        // Pre-record reusable B=1 decode command buffers for Half-Layer B (FFN) and Final LM Head
        if (!prerecord_decode_cmds()) {
            std::fprintf(stderr, "[TP ERR] Failed pre-recording decode Vulkan command buffers!\n");
            return false;
        }

        // Launch G - 1 persistent worker threads (calling thread executes rank 0 + AVX2 AllReduce!)
        start_workers();

        double load_sec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        total_alloc_vram_gib = 0.0;
        for (const auto& rt : gpus) {
            total_alloc_vram_gib += (double)rt.vk->allocated_vram_bytes / 1073741824.0;
        }
        read_proc_mem_gib(post_load_rss_gib, post_load_hwm_gib);

        std::printf("[TP READY] Loaded %.2f GiB sharded across TP=%d GPU(s) in %.1fs (%.2f GB/s)\n",
                    (double)uploaded_bytes / 1073741824.0, G, load_sec,
                    (double)uploaded_bytes / (1e9 * load_sec));
        std::printf("[TP MEM]   Total GPU VRAM: %.2f GiB | Host VmRSS: %.3f GiB | Peak Host VmHWM: %.3f GiB (Zero-Mirror Target <= 1.00 GiB)\n",
                    total_alloc_vram_gib, post_load_rss_gib, post_load_hwm_gib);
        std::fflush(stdout);
        return true;
    }

    // Forward B tokens (1 <= B <= MAX_BATCH) starting at position pos0 across all G TP GPUs concurrently.
    bool forward_tokens(const int* token_ids, int B, int pos0,
                        bool compute_logits, std::vector<float>* out_logits,
                        double* out_allreduce_ms = nullptr) {
        if (B <= 0 || B > (int)MAX_BATCH || gpus.empty()) return false;
        if (pos0 < 0 || pos0 + B > plan.effective_ctx) return false;

        const auto& cfg = streamer.cfg;
        const int G = (int)gpus.size();
        const uint32_t uB = (uint32_t)B;
        const uint32_t n_hid_floats = uB * H4;

        // 1. Lazy single-row disk embedding lookup into GPU 0's mailbox, then broadcast to GPUs 1..G-1
        float* mb0 = (float*)gpus[0].vk->b_mailbox.mapped;
        for (int t = 0; t < B; ++t) {
            float* dst = mb0 + (size_t)t * H4;
            if (!streamer.read_token_embedding(token_ids[t], dst)) return false;
            for (uint32_t p = (uint32_t)cfg.n_embd; p < H4; ++p) dst[p] = 0.0f;
        }
        for (int g = 1; g < G; ++g) {
            std::memcpy(gpus[g].vk->b_mailbox.mapped, mb0, (size_t)n_hid_floats * 4ULL);
        }

        // 2. Dispatch job to persistent worker threads (rank 0 runs on caller thread!)
        job_.B = uB;
        job_.pos0 = (uint32_t)pos0;
        job_.compute_logits = compute_logits;
        job_.failed.store(false, std::memory_order_relaxed);
        double allreduce_ms = 0.0;

        if (G > 1) {
            uint64_t next_seq = job_seq_.load(std::memory_order_relaxed) + 1ULL;
            job_seq_.store(next_seq, std::memory_order_seq_cst);
            if (sleeping_workers_.load(std::memory_order_seq_cst) > 0u) {
                std::lock_guard<std::mutex> lk(wake_mtx_);
                wake_cv_.notify_all();
            }
        }

        // Rank 0 executes all layers in lockstep with ranks 1..G-1 and performs AVX2 AllReduce at each barrier
        run_rank0_job(allreduce_ms);

        if (job_.failed.load(std::memory_order_acquire)) return false;

        // 3. Assemble sharded logits from all G mailboxes
        if (compute_logits && out_logits) {
            const size_t V = (size_t)cfg.vocab_size;
            out_logits->resize(V);
            for (int g = 0; g < G; ++g) {
                std::memcpy(out_logits->data() + gpus[g].v_start,
                            gpus[g].vk->b_mailbox.mapped,
                            (size_t)gpus[g].v_count * 4ULL);
            }
        }
        if (out_allreduce_ms) *out_allreduce_ms = allreduce_ms;
        return true;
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

        // Exact prefix KV cache reuse across multi-turn chats
        int common = 0;
        int lim = std::min((int)cached_tokens.size(), n_prompt - 1);
        while (common < lim && cached_tokens[common] == prompt_ids[common]) ++common;
        cached_tokens.resize((size_t)common);

        // Chunked batched prefill (B <= MAX_BATCH)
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
        double ar_total_ms = 0.0;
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
                double ar_ms = 0.0;
                if (!forward_tokens(&next_id, 1, cur_pos, true, &logits, &ar_ms)) break;
                ar_total_ms += ar_ms;
                cached_tokens.push_back(next_id);
                cur_pos++;
            }
        }

        double dec_sec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count());
        out_dec_tps = (out_gen_toks > 0) ? ((double)out_gen_toks / dec_sec) : 0.0;
        last_allreduce_ms_per_tok = (out_gen_toks > 1) ? (ar_total_ms / (double)(out_gen_toks - 1)) : 0.0;
        return full_out;
    }

private:
    struct TpForwardJob {
        uint32_t B = 1u;
        uint32_t pos0 = 0u;
        bool compute_logits = true;
        std::atomic<bool> failed{false};
    };

    struct alignas(64) WorkerSync {
        std::atomic<uint64_t> done_phase{0};
    };

    TpForwardJob job_;
    std::vector<std::unique_ptr<WorkerSync>> worker_sync_;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<uint64_t> job_seq_{0};
    alignas(64) std::atomic<uint64_t> go_phase_{0};
    alignas(64) std::atomic<uint32_t> sleeping_workers_{0};
    std::atomic<bool> stop_flag_{false};
    std::mutex wake_mtx_;
    std::condition_variable wake_cv_;
    uint64_t rank0_phase_ = 0;

    bool build_tp_plan(const std::vector<GpuInfo>& selected_gpus, int requested_ctx, VkDeviceSize aux_bytes) {
        plan = TpPlan{};
        const auto& cfg = streamer.cfg;
        const int G = (int)selected_gpus.size();
        const int L = cfg.n_layers;
        if (G <= 0 || L <= 0) return false;

        if ((cfg.n_heads % G) != 0) {
            std::fprintf(stderr, "[TP ERR] n_heads (%d) is not divisible by TP degree G=%d!\n"
                                 "         Pick a compatible --gpus count (e.g. 2 or 4) or use --pp.\n",
                         cfg.n_heads, G);
            return false;
        }
        const uint32_t n_heads_local = (uint32_t)(cfg.n_heads / G);
        const uint32_t q_local = n_heads_local * (uint32_t)cfg.head_dim;

        // KV head sharding (shard evenly when n_kv_heads % G == 0, else replicate minimal KV head if G % n_kv_heads == 0)
        uint32_t n_kv_heads_local = 0;
        bool kv_replicated_group = false;
        if ((cfg.n_kv_heads % G) == 0) {
            n_kv_heads_local = (uint32_t)(cfg.n_kv_heads / G);
        } else if ((G % cfg.n_kv_heads) == 0) {
            n_kv_heads_local = 1u;
            kv_replicated_group = true;
        } else {
            std::fprintf(stderr, "[TP ERR] n_kv_heads (%d) is incompatible with TP degree G=%d!\n"
                                 "         Use a power-of-2 --gpus count or Pipeline Parallelism (--pp).\n",
                         cfg.n_kv_heads, G);
            return false;
        }
        const uint32_t kv_local = n_kv_heads_local * (uint32_t)cfg.head_dim;

        // Determine maximum quantization block size for row-parallel matrices W_O and W_down across all layers
        uint32_t wo_blk = 1u, wd_blk = 1u;
        for (int l = 0; l < L; ++l) {
            std::string bp = "blk." + std::to_string(l) + ".";
            if (const auto* t = streamer.find_tensor(bp + "attn_output.weight")) {
                int bs = disk_block_elems(t->ggml_type);
                if (bs > (int)wo_blk) wo_blk = (uint32_t)bs;
            }
            if (const auto* t = streamer.find_tensor(bp + "ffn_down.weight")) {
                int bs = disk_block_elems(t->ggml_type);
                if (bs > (int)wd_blk) wd_blk = (uint32_t)bs;
            }
        }
        if ((q_local % wo_blk) != 0u) {
            std::fprintf(stderr, "[TP ERR] Sharded q_local (%u) is not a multiple of attn_output quant block size (%u)!\n"
                                 "         Try a smaller --gpus count or Pipeline Parallelism (--pp).\n",
                         q_local, wo_blk);
            return false;
        }
        if ((cfg.n_ff % (int)wd_blk) != 0 || ((uint32_t)cfg.n_ff / wd_blk) < (uint32_t)G) {
            std::fprintf(stderr, "[TP ERR] n_ff (%d) cannot be block-sharded across G=%d GPUs (ffn_down block=%u)!\n"
                                 "         Use Pipeline Parallelism (--pp).\n",
                         cfg.n_ff, G, wd_blk);
            return false;
        }

        // Partition n_ff in units of wd_blk (exact even split for 70B/405B/32B/8B; clean balanced split otherwise!)
        const uint32_t total_ff_blks = (uint32_t)cfg.n_ff / wd_blk;
        std::vector<uint32_t> ff_starts(G, 0u), ff_counts(G, 0u);
        {
            uint32_t cur_blk = 0u;
            for (int g = 0; g < G; ++g) {
                uint32_t blks = total_ff_blks / (uint32_t)G + ((uint32_t)g < (total_ff_blks % (uint32_t)G) ? 1u : 0u);
                ff_starts[g] = cur_blk * wd_blk;
                ff_counts[g] = blks * wd_blk;
                cur_blk += blks;
            }
        }

        // Partition vocab_size across G GPUs (internal split points 16-row aligned for clean GEMV warps)
        const uint32_t V = (uint32_t)cfg.vocab_size;
        std::vector<uint32_t> v_starts(G, 0u), v_counts(G, 0u);
        {
            uint32_t base_v = (V >= (uint32_t)G * 16u) ? ((V / (uint32_t)G) & ~15u) : (V / (uint32_t)G);
            if (base_v == 0u) base_v = 1u;
            uint32_t cur_v = 0u;
            for (int g = 0; g < G; ++g) {
                v_starts[g] = cur_v;
                v_counts[g] = (g == G - 1) ? (V - cur_v) : std::min(base_v, V - cur_v);
                cur_v += v_counts[g];
            }
        }

        int ctx = (requested_ctx > 0) ? requested_ctx : std::min(8192, std::max(4096, cfg.context_length));
        if (ctx > cfg.context_length && cfg.context_length > 0) {
            ctx = std::min(ctx, std::max(cfg.context_length, requested_ctx));
        }

        uint64_t headroom = 1536ULL * 1024ULL * 1024ULL;
        if (const char* env_h = std::getenv("OROCHI_MGPU_HEADROOM_MB")) {
            int mb = std::atoi(env_h);
            if (mb >= 256 && mb <= 8192) headroom = (uint64_t)mb * 1024ULL * 1024ULL;
        }

        // Check SSBO range cap for per-GPU FP16 KV buffer
        uint64_t max_kv_buf = 3584ULL * 1024ULL * 1024ULL;
        for (const auto& g : selected_gpus) {
            if (g.max_ssbo_range >= 256ULL * 1024ULL * 1024ULL) {
                max_kv_buf = std::min<uint64_t>(max_kv_buf, (uint64_t)g.max_ssbo_range & ~4095ULL);
            }
        }
        uint64_t kv_1tok_gpu = (uint64_t)L * (uint64_t)n_kv_heads_local * (uint64_t)cfg.head_dim * 4ULL;
        if (kv_1tok_gpu > 0 && (uint64_t)ctx * kv_1tok_gpu > max_kv_buf) {
            int safe_ctx = (int)(max_kv_buf / kv_1tok_gpu);
            safe_ctx = std::max(512, (safe_ctx / 256) * 256);
            std::printf("[TP PLAN] Capping --ctx from %d to %d so per-GPU FP16 KV fits within %.2f GiB SSBO limit\n",
                        ctx, safe_ctx, (double)max_kv_buf / 1073741824.0);
            ctx = safe_ctx;
        }

        const std::string lm_name = cfg.tie_embeddings ? "token_embd.weight" : "output.weight";
        plan.gpus.resize(G);

        // Compute exact sharded VRAM per GPU
        for (int g = 0; g < G; ++g) {
            auto& gp = plan.gpus[g];
            gp.gpu = selected_gpus[g];
            gp.tp_rank = g;
            gp.n_heads_local = n_heads_local;
            gp.n_kv_heads_local = n_kv_heads_local;
            gp.q_start = (uint32_t)g * q_local;
            gp.q_count = q_local;
            gp.kv_start = kv_replicated_group
                ? ((uint32_t)(g / (G / cfg.n_kv_heads)) * (uint32_t)cfg.head_dim)
                : ((uint32_t)g * kv_local);
            gp.kv_count = kv_local;
            gp.ff_start = ff_starts[g];
            gp.ff_count = ff_counts[g];
            gp.v_start  = v_starts[g];
            gp.v_count  = v_counts[g];

            uint64_t wb = 0;
            for (int l = 0; l < L; ++l) {
                std::string bp = "blk." + std::to_string(l) + ".";
                auto add_b = [&](size_t b) { wb += (b + 15ULL) & ~15ULL; };
                add_b(streamer.tensor_slice_gpu_bytes(bp + "attn_q.weight",      gp.q_count,  (uint32_t)cfg.n_embd));
                add_b(streamer.tensor_slice_gpu_bytes(bp + "attn_k.weight",      gp.kv_count, (uint32_t)cfg.n_embd));
                add_b(streamer.tensor_slice_gpu_bytes(bp + "attn_v.weight",      gp.kv_count, (uint32_t)cfg.n_embd));
                add_b(streamer.tensor_slice_gpu_bytes(bp + "attn_output.weight", (uint32_t)cfg.n_embd, gp.q_count));
                add_b(streamer.tensor_slice_gpu_bytes(bp + "ffn_gate.weight",    gp.ff_count, (uint32_t)cfg.n_embd));
                add_b(streamer.tensor_slice_gpu_bytes(bp + "ffn_up.weight",      gp.ff_count, (uint32_t)cfg.n_embd));
                add_b(streamer.tensor_slice_gpu_bytes(bp + "ffn_down.weight",    (uint32_t)cfg.n_embd, gp.ff_count));
            }
            gp.weight_bytes = wb;
            gp.lm_head_bytes = (streamer.tensor_slice_gpu_bytes(lm_name, gp.v_count, (uint32_t)cfg.n_embd) + 15ULL) & ~15ULL;

            uint32_t qd4 = align4(gp.q_count), kvd4 = align4(gp.kv_count), ff4 = align4(gp.ff_count), v4 = align4(gp.v_count);
            uint64_t x_b = (uint64_t)(2u * MAX_BATCH * H4 + MAX_BATCH * qd4 + MAX_BATCH * ff4) * 4ULL;
            uint64_t y_b = (uint64_t)std::max({MAX_BATCH * (qd4 + 2u * kvd4), 2u * MAX_BATCH * ff4, MAX_BATCH * H4, v4}) * 4ULL;
            gp.scratch_bytes = x_b + y_b + (uint64_t)aux_bytes + (4ULL * 1024ULL * 1024ULL);
        }

        // Verify every GPU fits weights + LM head + KV + scratch + headroom (auto-shrink ctx if needed)
        auto fits_with_headroom = [&](int test_ctx, uint64_t hr) -> bool {
            uint64_t kv_b = kv_1tok_gpu * (uint64_t)test_ctx;
            for (int g = 0; g < G; ++g) {
                const auto& gp = plan.gpus[g];
                uint64_t need = (uint64_t)((double)(gp.weight_bytes + gp.lm_head_bytes) * 1.02) +
                                kv_b + gp.scratch_bytes + hr;
                if (need > gp.gpu.avail_vram_bytes) return false;
            }
            return true;
        };

        if (!fits_with_headroom(ctx, headroom)) {
            uint64_t min_hr = 1024ULL * 1024ULL * 1024ULL;
            if (fits_with_headroom(ctx, min_hr)) {
                headroom = min_hr;
            } else {
                // Compute max safe ctx that fits on the tightest GPU
                uint64_t max_kv_fit = UINT64_MAX;
                for (int g = 0; g < G; ++g) {
                    const auto& gp = plan.gpus[g];
                    uint64_t fixed = (uint64_t)((double)(gp.weight_bytes + gp.lm_head_bytes) * 1.02) +
                                     gp.scratch_bytes + min_hr;
                    uint64_t rem = (gp.gpu.avail_vram_bytes > fixed) ? (gp.gpu.avail_vram_bytes - fixed) : 0ULL;
                    if (rem < max_kv_fit) max_kv_fit = rem;
                }
                int fit_ctx = (kv_1tok_gpu > 0) ? (int)(max_kv_fit / kv_1tok_gpu) : 0;
                fit_ctx = (fit_ctx / 256) * 256;
                if (fit_ctx < 512) {
                    std::fprintf(stderr,
                        "[TP ERR] Model sharded across TP=%d requires ~%.2f GiB weights/GPU, exceeding available VRAM!\n"
                        "         Try adding more GPUs via --gpus or a smaller quant.\n",
                        G, (double)(plan.gpus[0].weight_bytes + plan.gpus[0].lm_head_bytes) / 1073741824.0);
                    return false;
                }
                std::printf("[TP PLAN] Auto-adjusting --ctx from %d to %d to fit tightest GPU VRAM safely\n",
                            ctx, fit_ctx);
                ctx = fit_ctx;
            }
        }

        plan.effective_ctx = ctx;
        const uint64_t kv_bytes = kv_1tok_gpu * (uint64_t)ctx;
        for (int g = 0; g < G; ++g) {
            auto& gp = plan.gpus[g];
            gp.kv_bytes = kv_bytes;
            gp.est_used_bytes = gp.weight_bytes + gp.kv_bytes + gp.lm_head_bytes + gp.scratch_bytes;
            gp.est_free_bytes = (gp.gpu.avail_vram_bytes > gp.est_used_bytes)
                                ? (gp.gpu.avail_vram_bytes - gp.est_used_bytes) : 0ULL;
            plan.total_vram_bytes    += gp.gpu.total_vram_bytes;
            plan.total_weight_bytes  += gp.weight_bytes;
            plan.total_kv_bytes      += gp.kv_bytes;
            plan.total_lm_head_bytes += gp.lm_head_bytes;
        }
        return true;
    }

    void print_tp_plan() const {
        constexpr double GIB = 1024.0 * 1024.0 * 1024.0;
        const auto& cfg = streamer.cfg;
        const size_t G = plan.gpus.size();
        double rss_g = 0.0, hwm_g = 0.0;
        read_proc_mem_gib(rss_g, hwm_g);
        std::printf("\n[TP PLAN] TP=%zu | Model: %s (%s | %dL | H=%d | FF=%d | %d/%d heads | D=%d | V=%d | ctx=%d)\n",
                    G, cfg.model_name.c_str(), cfg.arch.c_str(), cfg.n_layers, cfg.n_embd, cfg.n_ff,
                    cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab_size, plan.effective_ctx);
        std::printf("+-----+------------------------------+------------+----------+----------+----------+----------+\n");
        std::printf("| GPU | Device                       | TP Shard   | Weights  | KV FP16  | LM Head  | Free Est |\n");
        std::printf("+-----+------------------------------+------------+----------+----------+----------+----------+\n");
        for (const auto& gp : plan.gpus) {
            std::string nm = gp.gpu.name;
            if (nm.size() > 28) nm = nm.substr(0, 28);
            char sbuf[32];
            std::snprintf(sbuf, sizeof(sbuf), "%2uQ/%uK %uF",
                          gp.n_heads_local, gp.n_kv_heads_local, gp.ff_count);
            std::printf("| %3d | %-28s | %-10s | %6.2f G | %6.2f G | %6.2f G | %6.2f G |\n",
                        gp.gpu.ordinal, nm.c_str(), sbuf,
                        (double)gp.weight_bytes / GIB,
                        (double)gp.kv_bytes / GIB,
                        (double)gp.lm_head_bytes / GIB,
                        (double)gp.est_free_bytes / GIB);
        }
        std::printf("+-----+------------------------------+------------+----------+----------+----------+----------+\n");
        std::printf("| TOT | TP=%zu (%.2f GiB VRAM)       | %3d layers | %6.2f G | %6.2f G | %6.2f G | RSS %.2fG|\n",
                    G, (double)plan.total_vram_bytes / GIB, cfg.n_layers,
                    (double)plan.total_weight_bytes / GIB,
                    (double)plan.total_kv_bytes / GIB,
                    (double)plan.total_lm_head_bytes / GIB,
                    rss_g);
        std::printf("+-----+------------------------------+------------+----------+----------+----------+----------+\n\n");
        std::fflush(stdout);
    }

    // Record Half-Layer A (Attention -> partial W_O -> mailbox) on rt.vk->cmd
    void record_half_a(TpGpuRuntime& rt, int l, uint32_t pos0, uint32_t uB, bool kv_only_last_layer) const {
        auto& vk = *rt.vk;
        const auto& cfg = streamer.cfg;
        const auto& lw = rt.layers[l];
        const uint32_t n_hid_floats = uB * H4;
        const float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
        const uint32_t kv_layer_base = (uint32_t)((uint64_t)l * (uint64_t)rt.n_kv_heads_local *
                                                  (uint64_t)plan.effective_ctx * (uint64_t)cfg.head_dim);

        if (l == 0) {
            // Initial embeddings arrive in b_mailbox -> b_x[off_x_res]
            vk.cmd_copy_mailbox_to_x(rt.off_x_res, n_hid_floats);
            vk.barrier_transfer_to_compute();
        } else {
            // AllReduced FFN output from layer l-1 arrives in b_mailbox -> b_y[off_y_sub] -> optional post-norm -> ResAdd
            vk.cmd_copy_mailbox_to_y(rt.off_y_sub, n_hid_floats);
            vk.barrier_transfer_to_compute();
            const uint32_t prev_pffn = rt.layers[l - 1].off_post_ffn_norm;
            if (prev_pffn != UINT32_MAX) {
                vk.cmd_rmsnorm(rt.off_y_sub, rt.off_y_sub, prev_pffn,
                               (uint32_t)cfg.n_embd, uB, H4, H4, cfg.rms_norm_eps, true, true);
                vk.barrier_compute();
            }
            vk.cmd_res_add(rt.off_y_sub, rt.off_x_res, (uint32_t)cfg.n_embd, uB, H4, H4);
            vk.barrier_compute();
        }

        // 1) Pre-attention RMSNorm: b_x[res] -> b_x[norm]
        vk.cmd_rmsnorm(rt.off_x_res, rt.off_x_norm, lw.off_attn_norm,
                       (uint32_t)cfg.n_embd, uB, H4, H4, cfg.rms_norm_eps);
        vk.barrier_compute();

        // 2) Column-parallel Q, K, V projections (concurrent dispatches, shared Q8_16 DP4A for B=1!)
        if (uB == 1u && (vk.can_dp4a(lw.wq) || vk.can_dp4a(lw.wk) || vk.can_dp4a(lw.wv))) {
            vk.cmd_quantize_q8(rt.off_x_norm, rt.off_x_q8, (uint32_t)cfg.n_embd);
            vk.barrier_compute();
        }
        vk.cmd_matmul_dp4a(lw.wq, rt.off_x_norm, rt.off_x_q8, rt.off_y_q, uB, H4, rt.QD4_loc);
        vk.cmd_matmul_dp4a(lw.wk, rt.off_x_norm, rt.off_x_q8, rt.off_y_k, uB, H4, rt.KVD4_loc);
        vk.cmd_matmul_dp4a(lw.wv, rt.off_x_norm, rt.off_x_q8, rt.off_y_v, uB, H4, rt.KVD4_loc);
        vk.barrier_compute();

        // 3) Optional sharded QKV bias (Qwen2)
        if (lw.off_bq != UINT32_MAX || lw.off_bk != UINT32_MAX || lw.off_bv != UINT32_MAX) {
            if (lw.off_bq != UINT32_MAX) vk.cmd_bias_add_y(rt.off_y_q, lw.off_bq, rt.q_local, uB, rt.QD4_loc);
            if (lw.off_bk != UINT32_MAX) vk.cmd_bias_add_y(rt.off_y_k, lw.off_bk, rt.kv_local, uB, rt.KVD4_loc);
            if (lw.off_bv != UINT32_MAX) vk.cmd_bias_add_y(rt.off_y_v, lw.off_bv, rt.kv_local, uB, rt.KVD4_loc);
            vk.barrier_compute();
        }

        // 4) Optional QK-Norm + RoPE on local Q, and K-Norm + RoPE + FP16 KV Cache Write (concurrent!)
        if (!kv_only_last_layer) {
            vk.cmd_rope_q(rt.off_y_q, rt.off_rope_inv, lw.off_q_norm,
                          rt.n_heads_local, (uint32_t)cfg.head_dim, (uint32_t)cfg.rot_dim,
                          pos0, uB, rt.QD4_loc, cfg.rope_is_neox, cfg.rms_norm_eps);
        }
        vk.cmd_rope_kv_write(rt.off_y_k, rt.off_y_v, rt.off_rope_inv, kv_layer_base, lw.off_k_norm,
                             rt.n_kv_heads_local, (uint32_t)cfg.head_dim, (uint32_t)cfg.rot_dim,
                             pos0, uB, rt.KVD4_loc, (uint32_t)plan.effective_ctx,
                             cfg.rope_is_neox, cfg.rms_norm_eps);
        if (kv_only_last_layer) return;
        vk.barrier_compute();

        // 5) Local GQA Flash Attention -> b_x[off_x_aout]
        vk.cmd_attn_gqa(rt.off_y_q, rt.off_x_aout, kv_layer_base,
                        rt.n_heads_local, rt.n_kv_heads_local, (uint32_t)cfg.head_dim,
                        rt.QD4_loc, rt.QD4_loc, pos0, uB, (uint32_t)plan.effective_ctx,
                        (uint32_t)cfg.sliding_window, attn_scale, cfg.attn_logit_softcapping);
        vk.barrier_compute();

        // 6) Row-parallel W_O partial output -> b_y[off_y_sub] -> copy to HOST_CACHED mailbox for AllReduce #1
        if (uB == 1u && vk.can_dp4a(lw.wo)) {
            vk.cmd_quantize_q8(rt.off_x_aout, rt.off_x_q8, rt.q_local);
            vk.barrier_compute();
        }
        vk.cmd_matmul_dp4a(lw.wo, rt.off_x_aout, rt.off_x_q8, rt.off_y_sub, uB, rt.QD4_loc, H4);
        vk.barrier_compute_to_transfer();
        vk.cmd_copy_y_to_mailbox(rt.off_y_sub, n_hid_floats);
        vk.barrier_transfer_to_host();
    }

    // Record Half-Layer B (AllReduced Attn ResAdd -> FFN -> partial W_down -> mailbox) on rt.vk->cmd
    void record_half_b(TpGpuRuntime& rt, int l, uint32_t uB) const {
        auto& vk = *rt.vk;
        const auto& cfg = streamer.cfg;
        const auto& lw = rt.layers[l];
        const uint32_t n_hid_floats = uB * H4;

        // 1) Copy AllReduced Attention output from mailbox -> b_y[off_y_sub]
        vk.cmd_copy_mailbox_to_y(rt.off_y_sub, n_hid_floats);
        vk.barrier_transfer_to_compute();

        // 2) Optional post-attention norm (applied AFTER AllReduce, BEFORE ResAdd!)
        if (lw.off_post_attn_norm != UINT32_MAX) {
            vk.cmd_rmsnorm(rt.off_y_sub, rt.off_y_sub, lw.off_post_attn_norm,
                           (uint32_t)cfg.n_embd, uB, H4, H4, cfg.rms_norm_eps, true, true);
            vk.barrier_compute();
        }

        // 3) Residual Add: b_x[res] += b_y[sub]
        vk.cmd_res_add(rt.off_y_sub, rt.off_x_res, (uint32_t)cfg.n_embd, uB, H4, H4);
        vk.barrier_compute();

        // 4) Pre-FFN RMSNorm: b_x[res] -> b_x[norm]
        vk.cmd_rmsnorm(rt.off_x_res, rt.off_x_norm, lw.off_ffn_norm,
                       (uint32_t)cfg.n_embd, uB, H4, H4, cfg.rms_norm_eps);
        vk.barrier_compute();

        // 5) Column-parallel FFN Gate + Up projections (concurrent, shared Q8_16 DP4A for B=1!)
        if (uB == 1u && (vk.can_dp4a(lw.wgate) || vk.can_dp4a(lw.wup))) {
            vk.cmd_quantize_q8(rt.off_x_norm, rt.off_x_q8, (uint32_t)cfg.n_embd);
            vk.barrier_compute();
        }
        vk.cmd_matmul_dp4a(lw.wgate, rt.off_x_norm, rt.off_x_q8, rt.off_y_gate, uB, H4, rt.FF4_loc);
        vk.cmd_matmul_dp4a(lw.wup,   rt.off_x_norm, rt.off_x_q8, rt.off_y_up,   uB, H4, rt.FF4_loc);
        vk.barrier_compute();

        // 6) Local SwiGLU / GeGLU: b_y[gate], b_y[up] -> b_x[ffact]
        vk.cmd_act_mul(rt.off_y_gate, rt.off_y_up, rt.off_x_ffact,
                       rt.ff_local, uB, rt.FF4_loc, rt.FF4_loc, cfg.use_geglu);
        vk.barrier_compute();

        // 7) Row-parallel FFN Down partial output -> b_y[sub] -> copy to HOST_CACHED mailbox for AllReduce #2
        if (uB == 1u && vk.can_dp4a(lw.wdown)) {
            vk.cmd_quantize_q8(rt.off_x_ffact, rt.off_x_q8, rt.ff_local);
            vk.barrier_compute();
        }
        vk.cmd_matmul_dp4a(lw.wdown, rt.off_x_ffact, rt.off_x_q8, rt.off_y_sub, uB, rt.FF4_loc, H4);
        vk.barrier_compute_to_transfer();
        vk.cmd_copy_y_to_mailbox(rt.off_y_sub, n_hid_floats);
        vk.barrier_transfer_to_host();
    }

    // Record Final LM Head (Last FFN ResAdd -> Output RMSNorm -> Sharded LM Head GEMV -> mailbox)
    void record_lm_head(TpGpuRuntime& rt, uint32_t uB) const {
        auto& vk = *rt.vk;
        const auto& cfg = streamer.cfg;
        const int last_l = cfg.n_layers - 1;
        const uint32_t n_hid_floats = uB * H4;

        vk.cmd_copy_mailbox_to_y(rt.off_y_sub, n_hid_floats);
        vk.barrier_transfer_to_compute();
        const uint32_t last_pffn = rt.layers[last_l].off_post_ffn_norm;
        if (last_pffn != UINT32_MAX) {
            vk.cmd_rmsnorm(rt.off_y_sub, rt.off_y_sub, last_pffn,
                           (uint32_t)cfg.n_embd, uB, H4, H4, cfg.rms_norm_eps, true, true);
            vk.barrier_compute();
        }
        vk.cmd_res_add(rt.off_y_sub, rt.off_x_res, (uint32_t)cfg.n_embd, uB, H4, H4);
        vk.barrier_compute();

        uint32_t last_tok_x = rt.off_x_res + (uB - 1u) * H4;
        vk.cmd_rmsnorm(last_tok_x, rt.off_x_norm, rt.off_output_norm,
                       (uint32_t)cfg.n_embd, 1u, H4, H4, cfg.rms_norm_eps);
        vk.barrier_compute();

        if (vk.can_dp4a(rt.lm_head)) {
            vk.cmd_quantize_q8(rt.off_x_norm, rt.off_x_q8, (uint32_t)cfg.n_embd);
            vk.barrier_compute();
            vk.cmd_gemv_dp4a(rt.lm_head, rt.off_x_q8, rt.off_y_logits);
        } else {
            vk.cmd_gemv(rt.lm_head, rt.off_x_norm, rt.off_y_logits);
        }
        if (cfg.final_logit_softcapping > 0.0f) {
            vk.barrier_compute();
            vk.cmd_logit_softcap(rt.off_y_logits, rt.v_count, cfg.final_logit_softcapping, 1.0f);
        }
        vk.barrier_compute_to_transfer();
        vk.cmd_copy_y_to_mailbox(rt.off_y_logits, rt.v_count);
        vk.barrier_transfer_to_host();
    }

    // Pre-record pos0-invariant B=1 decode command buffers for all FFN half-layers + Final LM Head
    bool prerecord_decode_cmds() {
        const int G = (int)gpus.size();
        const int L = streamer.cfg.n_layers;
        for (int g = 0; g < G; ++g) {
            auto& rt = gpus[g];
            auto& vk = *rt.vk;
            rt.cmd_ffn_dec.assign(L, VK_NULL_HANDLE);

            std::vector<VkCommandBuffer> cbs((size_t)L + 1u, VK_NULL_HANDLE);
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            cbai.commandPool = vk.cpool;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = (uint32_t)cbs.size();
            if (vkAllocateCommandBuffers(vk.dev, &cbai, cbs.data()) != VK_SUCCESS) return false;

            VkCommandBuffer saved = vk.cmd;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = 0; // Reusable primary command buffer (submitted sequentially with fence wait)

            for (int l = 0; l < L; ++l) {
                rt.cmd_ffn_dec[l] = cbs[l];
                vk.cmd = rt.cmd_ffn_dec[l];
                if (vkBeginCommandBuffer(vk.cmd, &bi) != VK_SUCCESS) { vk.cmd = saved; return false; }
                record_half_b(rt, l, 1u);
                if (vkEndCommandBuffer(vk.cmd) != VK_SUCCESS) { vk.cmd = saved; return false; }
            }

            rt.cmd_lm_dec = cbs[L];
            vk.cmd = rt.cmd_lm_dec;
            if (vkBeginCommandBuffer(vk.cmd, &bi) != VK_SUCCESS) { vk.cmd = saved; return false; }
            record_lm_head(rt, 1u);
            if (vkEndCommandBuffer(vk.cmd) != VK_SUCCESS) { vk.cmd = saved; return false; }

            vk.cmd = saved;
        }
        return true;
    }

    bool exec_half_a(TpGpuRuntime& rt, int l, uint32_t pos0, uint32_t uB, bool kv_only_last) const {
        auto& vk = *rt.vk;
        vk.begin_cmd();
        record_half_a(rt, l, pos0, uB, kv_only_last);
        return vk.submit_and_wait();
    }

    bool exec_half_b(TpGpuRuntime& rt, int l, uint32_t uB) const {
        auto& vk = *rt.vk;
        if (uB == 1u && rt.cmd_ffn_dec[l] != VK_NULL_HANDLE) {
            return vk.submit_cmd_and_wait(rt.cmd_ffn_dec[l]);
        }
        vk.begin_cmd();
        record_half_b(rt, l, uB);
        return vk.submit_and_wait();
    }

    bool exec_lm_head(TpGpuRuntime& rt, uint32_t uB) const {
        auto& vk = *rt.vk;
        if (uB == 1u && rt.cmd_lm_dec != VK_NULL_HANDLE) {
            return vk.submit_cmd_and_wait(rt.cmd_lm_dec);
        }
        vk.begin_cmd();
        record_lm_head(rt, uB);
        return vk.submit_and_wait();
    }

    void perform_allreduce_hidden(uint32_t uB) {
        const int G = (int)gpus.size();
        if (G <= 1) return;
        float* ptrs[32];
        const int ng = std::min(G, 32);
        for (int g = 0; g < ng; ++g) ptrs[g] = (float*)gpus[g].vk->b_mailbox.mapped;
        const uint32_t H = (uint32_t)streamer.cfg.n_embd;
        if (H == H4) {
            tp_allreduce_sum_broadcast(ptrs, ng, uB * H4);
        } else {
            float* tptrs[32];
            for (uint32_t t = 0; t < uB; ++t) {
                for (int g = 0; g < ng; ++g) tptrs[g] = ptrs[g] + (size_t)t * H4;
                tp_allreduce_sum_broadcast(tptrs, ng, H);
            }
        }
    }

    // Rank 0 (calling thread) lockstep execution + AVX2 AllReduce coordination
    void run_rank0_job(double& out_allreduce_ms) {
        const int G = (int)gpus.size();
        const int L = streamer.cfg.n_layers;
        const uint32_t uB = job_.B;
        const uint32_t pos0 = job_.pos0;
        const bool compute_logits = job_.compute_logits;
        auto& rt0 = gpus[0];

        auto barrier_wait_workers = [&](uint64_t ph) {
            for (int g = 1; g < G; ++g) {
                while (worker_sync_[g]->done_phase.load(std::memory_order_acquire) < ph) {
                    tp_cpu_pause();
                }
            }
        };

        auto sync_and_allreduce = [&]() -> bool {
            uint64_t ph = ++rank0_phase_;
            barrier_wait_workers(ph);
            if (!job_.failed.load(std::memory_order_acquire) && G > 1) {
                auto t0 = std::chrono::steady_clock::now();
                perform_allreduce_hidden(uB);
                out_allreduce_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            }
            if (G > 1) go_phase_.store(ph, std::memory_order_release);
            return !job_.failed.load(std::memory_order_acquire);
        };

        for (int l = 0; l < L; ++l) {
            bool kv_only_last = (!compute_logits && l == L - 1);

            // Half-Layer A (Attention)
            if (!exec_half_a(rt0, l, pos0, uB, kv_only_last)) {
                job_.failed.store(true, std::memory_order_release);
            }
            if (kv_only_last) {
                uint64_t ph = ++rank0_phase_;
                barrier_wait_workers(ph);
                return;
            }
            if (!sync_and_allreduce()) return;

            // Half-Layer B (FFN)
            if (!exec_half_b(rt0, l, uB)) {
                job_.failed.store(true, std::memory_order_release);
            }
            if (!sync_and_allreduce()) return;
        }

        // Final LM Head (sharded across all G GPUs concurrently!)
        if (compute_logits) {
            if (!exec_lm_head(rt0, uB)) {
                job_.failed.store(true, std::memory_order_release);
            }
            uint64_t ph = ++rank0_phase_;
            barrier_wait_workers(ph);
        }
    }

    // Persistent worker loop for ranks g = 1..G-1 (spin-hot during token gen, 0% CPU sleep when idle!)
    void worker_loop(int g) {
        const int L = streamer.cfg.n_layers;
        auto& rt = gpus[g];
        uint64_t last_seq = 0;
        uint64_t my_phase = 0;

        auto sync_with_rank0 = [&]() -> bool {
            uint64_t ph = ++my_phase;
            worker_sync_[g]->done_phase.store(ph, std::memory_order_release);
            while (go_phase_.load(std::memory_order_acquire) < ph) {
                tp_cpu_pause();
            }
            return !job_.failed.load(std::memory_order_acquire);
        };

        while (true) {
            // Hybrid wait: spin briefly (~5 ms) so back-to-back decode tokens have ZERO OS futex wakeup latency,
            // then sleep cleanly on condition_variable at 0% CPU when idle between requests.
            uint64_t cur_seq = job_seq_.load(std::memory_order_acquire);
            if (cur_seq == last_seq && !stop_flag_.load(std::memory_order_acquire)) {
                auto spin_start = std::chrono::steady_clock::now();
                int spin_iters = 0;
                while ((cur_seq = job_seq_.load(std::memory_order_acquire)) == last_seq &&
                       !stop_flag_.load(std::memory_order_acquire)) {
                    tp_cpu_pause();
                    if ((++spin_iters & 4095) == 0) {
                        auto elapsed = std::chrono::steady_clock::now() - spin_start;
                        if (elapsed >= std::chrono::milliseconds(5)) {
                            std::unique_lock<std::mutex> lk(wake_mtx_);
                            sleeping_workers_.fetch_add(1u, std::memory_order_seq_cst);
                            wake_cv_.wait(lk, [&]() {
                                return job_seq_.load(std::memory_order_seq_cst) != last_seq ||
                                       stop_flag_.load(std::memory_order_seq_cst);
                            });
                            sleeping_workers_.fetch_sub(1u, std::memory_order_relaxed);
                            break;
                        }
                    }
                }
            }
            if (stop_flag_.load(std::memory_order_acquire)) return;
            last_seq = job_seq_.load(std::memory_order_acquire);

            const uint32_t uB = job_.B;
            const uint32_t pos0 = job_.pos0;
            const bool compute_logits = job_.compute_logits;

            bool aborted = false;
            for (int l = 0; l < L; ++l) {
                bool kv_only_last = (!compute_logits && l == L - 1);

                if (!exec_half_a(rt, l, pos0, uB, kv_only_last)) {
                    job_.failed.store(true, std::memory_order_release);
                }
                if (kv_only_last) {
                    uint64_t ph = ++my_phase;
                    worker_sync_[g]->done_phase.store(ph, std::memory_order_release);
                    aborted = true;
                    break;
                }
                if (!sync_with_rank0()) { aborted = true; break; }

                if (!exec_half_b(rt, l, uB)) {
                    job_.failed.store(true, std::memory_order_release);
                }
                if (!sync_with_rank0()) { aborted = true; break; }
            }

            if (!aborted && compute_logits) {
                if (!exec_lm_head(rt, uB)) {
                    job_.failed.store(true, std::memory_order_release);
                }
                uint64_t ph = ++my_phase;
                worker_sync_[g]->done_phase.store(ph, std::memory_order_release);
            }
        }
    }

    void start_workers() {
        stop_workers();
        const int G = (int)gpus.size();
        stop_flag_.store(false, std::memory_order_relaxed);
        job_seq_.store(0ULL, std::memory_order_relaxed);
        go_phase_.store(0ULL, std::memory_order_relaxed);
        sleeping_workers_.store(0u, std::memory_order_relaxed);
        rank0_phase_ = 0ULL;

        worker_sync_.clear();
        worker_sync_.resize(G);
        for (int g = 0; g < G; ++g) {
            worker_sync_[g] = std::make_unique<WorkerSync>();
        }
        workers_.reserve(G > 1 ? (size_t)(G - 1) : 0u);
        for (int g = 1; g < G; ++g) {
            workers_.emplace_back(&TensorParallelRunner::worker_loop, this, g);
        }
    }

    void stop_workers() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(wake_mtx_);
                stop_flag_.store(true, std::memory_order_release);
            }
            wake_cv_.notify_all();
            for (auto& th : workers_) {
                if (th.joinable()) th.join();
            }
            workers_.clear();
        }
        worker_sync_.clear();
    }
};

} // namespace orochi::mgpu
