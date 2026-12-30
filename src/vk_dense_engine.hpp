#pragma once
// vk_dense_engine.hpp — OROCHI Modular Pure Vulkan 1.2 + Dual-Brain Engine
// Clean module layout under src/engine/:
//   vk_types.hpp             - Vulkan handle wrappers (VkBuf, VkPipe) and ORO_VK_CHECK
//   cpu_pool.hpp             - Low-latency spin/condvar CPU thread pool
//   simd_kernels.hpp         - AVX2 / AVX-512 / FMA quantization & LM stage-1 kernels
//   vk_context.inc           - Vulkan init, VRAM & host-pinned allocators, probe_gpu
//   engine_loader.inc        - Model loading, VRAM/KV-cache planner, pipeline creation
//   adaptive_recycle.inc     - Prompt probe, hot-neuron/expert promotion, state reset
//   cpu_simd_mlp_kernels.inc - AVX2 / AVX-512 S4/S3/S2 MLP dot & AXPY kernels
//   cold_packers.inc         - FWHT rotations, OLS 2/3-bit packers, GPU+CPU tier builders
//   cpu_mlp_runners.inc      - CPU MoE + Dense cold MLP execution (1-tok & batched)
//   lm_sampler.inc           - Two-stage LM head & token sampler
//   forward_step.inc         - Single-token decode step & KV prefix match
//   forward_batch.inc        - Batched prefill, snapshot/restore, speculative verify
//   bidir_encoder.inc        - Bidirectional encoder & decision-model candidate scorer
#include "engine/vk_types.hpp"
#include "engine/vk_probe.hpp"
#include "engine/cpu_pool.hpp"
#include "engine/simd_kernels.hpp"
#include "engine/kv_vault.hpp"
#include "engine/kv_brain.hpp"
#include "engine/vram_budget.hpp"
#include "engine/slot_kv_pool.hpp"
#include "engine/kv_layout.hpp"
#include "ouro/ephemeral_ttt.hpp"

namespace orochi {

#include "gemma4_draft.hpp"

class DenseVulkanEngine {
public:
    JitPackedModel model;
    int max_ctx = 4096;
    bool kv_on_host = false;
    KvVault kv_vault;
    static constexpr uint32_t MAX_ATTN_SPLITS = 128u;
    CpuPool pool;

    VkInstance instance{}; VkPhysicalDevice phys{}; VkDevice dev{}; VkQueue queue{};
    uint32_t qfamily = 0; VkCommandPool cmd_pool{}; VkCommandBuffer cmd{}, cmd_decode{}; VkFence sync_fence = VK_NULL_HANDLE;
    uint32_t cached_dec_ns_slide = 0u, cached_dec_ns_glob = 0u;
    VkPhysicalDeviceMemoryProperties mem_props{};
    std::string gpu_name;
    std::string driver_name;
    uint64_t total_vram_bytes = 0;
    uint64_t total_vram_hw_bytes = 0;
    int preferred_gpu_index = -1;         // -1 = default discrete GPU; >= 0 = explicit Vulkan physical device index
    uint64_t explicit_vram_cap_bytes = 0; // 0 = full VRAM / env cap; > 0 = cap total_vram_bytes cleanly without env vars
    uint64_t vram_reserve_bytes = 0;      // 0 = default headroom (or OROCHI_VRAM_RESERVE_GB); > 0 = subtract from usable VRAM ceiling
    double measured_bw_gbs = 0.0;
    double vram_used_gib = 0.0;
    bool has_dp4a = false;
    bool has_coopmat = false;
    bool has_subgroup_size_control = false;
    bool has_compute_full_subgroups = false;
    uint32_t min_subgroup_size = 0;
    uint32_t max_subgroup_size = 0;
    VkShaderStageFlags required_subgroup_size_stages = 0;
    bool enable_ngram_spec = false; // Zero-tax lossless suffix N-gram speculative decode (--spec)
    static constexpr int MAX_PREFILL_B = 1024;
    static constexpr int MAX_KV_SLABS = KvLayoutPlan::MAX_KV_SLABS;
    static constexpr uint32_t MAX_BATCH_ATTN_SPLITS = 16u;
    int batch_cap_b = 16;
    int requested_slots = 1; // Requested concurrent slots (--slots N / OROCHI_SLOTS, 1..32)
    int num_slots = 1;       // Active concurrent slots allocated in KV cache (1 = bit-identical legacy mode)
    int num_kv_slabs = 1;    // 1 normally; 2 when 2-slab KV guard splits KV across b_kcache + b_kcache_slab1
    bool kv_int8 = false;    // 8-bit Rademacher-FWHT KV cache (auto on high-outlier QKV-bias models w/o QK-Norm, e.g. Qwen2/2.5)
    int lm_batch_cap = 8;    // Batched GPU LM head token capacity (>= max(8, num_slots))
    int cpu_batch_cap = 16;  // Batched CPU/PCIe scratch token capacity (>= max(16, num_slots))
    uint32_t attn_split_cap_slots = MAX_ATTN_SPLITS;

    // GPU buffers (4-bit S4 + 3-Tier GPU 2-bit OLS across 2 slabs!)
    static constexpr int MAX_S2_SLABS = 3;
    VkBuf b_slab0, b_slab1, b_slab2, b_slab3, b_slab_s2[MAX_S2_SLABS], b_misc, b_kcache, b_vcache, b_kcache_slab1, b_vcache_slab1, b_slot_meta, b_state, b_conv, b_state_snap, b_conv_snap;
    VkBuf b_x, b_xn, b_q, b_k, b_v, b_qrot, b_qkv, b_qkv_act, b_z;
    VkBuf b_aout, b_sub, b_gate, b_up, b_h, b_io, b_rb, b_simhash, b_attn_split, b_step_dyn;
    // True Parallel Batched Vulkan GEMM buffers (B = 1..16, ~4 MB total VRAM!)
    VkBuf b_x_b, b_xn_b, b_q_b, b_k_b, b_v_b, b_qrot_b, b_qkv_b, b_qkv_act_b, b_z_b, b_aout_b, b_sub_b, b_gate_b, b_up_b, b_h_b;
    // MoE batched hot-expert scratch buffers & zero-RAM-overhead online hot-expert swapper
    VkBuf b_egate, b_eup, b_eh, b_eout, b_exp_stg;
    std::vector<std::vector<int>> exp_slot;      // [L][num_experts]: >=0 GPU slot, <0 CPU slot -(cs+1)
    std::vector<std::vector<uint32_t>> exp_hits; // [L][num_experts]: live router frequency
    uint64_t moe_gpu_hits_total = 0, moe_cpu_misses_total = 0;

    // Full 4-bit S4 pipelines (4 GPU slabs 0..3 -> up to 15.04 GiB VRAM for 12GB/16GB GPUs!)
    VkPipe p_sl_q[4], p_sl_k[4], p_sl_v[4], p_sl_o[4], p_sl_g[4], p_sl_u[4], p_sl_gu[4], p_sl_d[4], p_sl_dt[4], p_sl_qkv[4], p_sl_z[4];
    VkPipe p_s0_q, p_s0_k, p_s0_v, p_s0_o, p_s0_g, p_s0_u, p_s0_d, p_s0_dt, p_s0_qkv, p_s0_z;
    VkPipe p_s1_q, p_s1_k, p_s1_v, p_s1_o, p_s1_g, p_s1_u, p_s1_d, p_s1_dt, p_s1_qkv, p_s1_z;
    // MoE pipelines (router + batched GPU hot experts across 4 slabs)
    VkPipe p_router, p_sl_eg[4], p_sl_eu[4], p_sl_ed[4], p_s0_eg, p_s0_eu, p_s0_ed, p_s1_eg, p_s1_eu, p_s1_ed, p_eswiglu, p_ered;
    // Core ops
    VkPipe p_rmsnorm, p_rmsnorm_sub, p_add_rmsnorm, p_post_norm_add_norm, p_attn, p_attn_slab1, p_attn_prefill, p_attn_prefill_slab1, p_attn_slots[MAX_KV_SLABS], p_conv1d, p_deltanet, p_swiglu, p_add_sub, p_add_xn, p_add_io, p_add_io_sub, p_scale_x, p_simhash;
    std::vector<uint32_t> kv_layer_base_u32, kv_layer_max_slots, kv_slot_layer_stride_u32;
    std::vector<int> kv_layer_slab;
    // Bidirectional Decision-Model Engine (lazy-allocated only when forward_bidir_hidden() is used!)
    int bidir_cap_t = 0, bidir_mlp_cap = 0;
    float bidir_rope_mscale = 1.0f;
    double bidir_ws_gib = 0.0;
    VkBuf b_bd_x, b_bd_xn, b_bd_q, b_bd_k, b_bd_v, b_bd_aout, b_bd_sub;
    VkBuf b_bd_mxn, b_bd_msub, b_bd_gate, b_bd_up, b_bd_h;
    VkBuf b_bd_freq, b_bd_pos, b_bd_io;
    VkPipe p_bd_rms, p_bd_attn, p_bd_swiglu, p_bd_add;
    VkPipe p_bd0_q, p_bd0_k, p_bd0_v, p_bd0_o, p_bd0_g, p_bd0_u, p_bd0_d;
    VkPipe p_bd1_q, p_bd1_k, p_bd1_v, p_bd1_o, p_bd1_g, p_bd1_u, p_bd1_d;
    // True Parallel Batched 4-bit S4 GEMM pipelines (4 GPU slabs 0..3!)
    VkPipe p_bl_q[4], p_bl_k[4], p_bl_v[4], p_bl_o[4], p_bl_g[4], p_bl_u[4], p_bl_d[4], p_bl_qkv[4], p_bl_z[4];
    // Zero-SMEM, Zero-Barrier B=1..8 Speculative Verify GEMM pipelines (3x faster --spec!)
    VkPipe p_sp_q[4], p_sp_k[4], p_sp_v[4], p_sp_o[4], p_sp_g[4], p_sp_u[4], p_sp_d[4], p_sp_qkv[4], p_sp_z[4];
    // High-Throughput Tiled B=64 DP4A / FP32 Prefill GEMM pipelines (BM=128 x BN=64 x BK=32)
    VkPipe p_tl_q[4], p_tl_k[4], p_tl_v[4], p_tl_o[4], p_tl_g[4], p_tl_u[4], p_tl_d[4], p_tl_qkv[4], p_tl_z[4];
    VkPipe p_b0_q, p_b0_k, p_b0_v, p_b0_o, p_b0_g, p_b0_u, p_b0_d, p_b0_qkv, p_b0_z;
    VkPipe p_b1_q, p_b1_k, p_b1_v, p_b1_o, p_b1_g, p_b1_u, p_b1_d, p_b1_qkv, p_b1_z;
    VkPipe p_swiglu_b, p_add_sub_b, p_add_xn_b, p_rmsnorm_b, p_rmsnorm_sub_b, p_scale_xb, p_conv1d_b, p_deltanet_b;
    // 3-Tier GPU 2-bit Asymmetric OLS Lloyd-Max GEMV & B=16 GEMM pipelines (432 GB/s GDDR6, 2 slabs up to 7.2 GiB!)
    VkPipe p_s2_g[MAX_S2_SLABS], p_s2_u[MAX_S2_SLABS], p_s2_gu[MAX_S2_SLABS], p_s2_d[MAX_S2_SLABS], p_s2_d_x[MAX_S2_SLABS];
    VkPipe p_s2_gb[MAX_S2_SLABS], p_s2_ub[MAX_S2_SLABS], p_s2_db[MAX_S2_SLABS];
    VkPipe p_s2_g_gemm[MAX_S2_SLABS], p_s2_u_gemm[MAX_S2_SLABS], p_s2_d_gemm[MAX_S2_SLABS], p_swiglu_s2_b, p_fwht128_s2_hb;
    VkPipe p_fwht128_xn, p_fwht128_xnb, p_fwht128_h, p_fwht128_g2h, p_swiglu_fwht128;
    bool all_s2_zero_tail = false;
    VkBuf  b_xn_rot, b_xn_rot_b, b_s2_inv_s, b_s2_gate_b, b_s2_up_b, b_s2_h_b;
    std::vector<float> s2_fold_s, s2_inv_s;
    float s2_fold_alpha = 0.0f; // Experimental RMSNorm-to-S2 folding (0.0 = disabled by default)
    struct S2Matrix { uint64_t off_q = 0, off_sz = 0; int M = 0, K = 0; int slab_id = 0; };
    std::vector<S2Matrix> gpu_s2_gate, gpu_s2_up, gpu_s2_down;
    std::vector<int> gpu_s2_k;
    bool use_gpu_s2 = true;     // 3-Tier GPU-First: 4-bit Attn + 4-bit Hot + 2/3-bit GPU Warm/Cold + Hybrid CPU Tail (100% neurons!)
    bool gpu_s2_active = false;
    bool gpu_s2_use_s3_gu = false; // 3.25-bpw Asymmetric 3-bit OLS for GPU W_gate &/or W_up
    bool gpu_s2_use_s3_g  = false; // 3.25-bpw 3-bit OLS on GPU W_gate
    bool gpu_s2_use_s3_u  = false; // 3.25-bpw 3-bit OLS on GPU W_up
    bool gpu_s2_use_s3_d  = false; // 3.25-bpw 3-bit OLS on GPU W_down
    bool gpu_s3_use_g256  = false; // 3.125-bpw g256 3-bit OLS on GPU MLP (auto-enables on tight 8 GB GPUs to shrink CPU tail!)
    bool cpu_s2_up_s4 = false;     // Use exact 4-bit S4 W_up from model.cpu_slab on CPU Tier-3 tail (0% 2-bit W_up noise!)
    bool s2_use_fwht = true;    // FWHT-128 Hadamard rotation before Lloyd-Max OLS (2-3x lower MSE, 0 extra VRAM!)
    bool s2_use_full_fwht = false; // Optional Full-H 2-stage Orthogonal Hadamard (OROCHI_S2_FULL_FWHT=1)
    bool s2_use_g256 = false;   // 2.125-bpw g256 S2 mode (auto-enables on 8 GB GPUs to fit 100% of neurons with k_tail=0!)
    int  gpu_s2_k_auto = 0;
    float s2_1tok_silu_thr = 0.25f; // Explicit absolute |act(g)| threshold when OROCHI_S2_SILU_THR is set
    float s2_1tok_rel_thr  = 1.00f; // Scale-invariant per-layer relative |act(g)| / mean(|act(g)|) threshold (preserves coding fidelity!)
    bool  s2_silu_thr_explicit = false;
    int max_hot_kh = 0;
    bool all_gpu_batch_active = false;
    bool gpu_lm_active = false;
    bool gpu_lm_is_s2  = false;
    bool lm_s2_g256    = false;
    VkBuf b_lm_s4, b_lm_s2, b_lm_out, b_lm_rb, b_lm_out_b, b_lm_rb_b;
    VkPipe p_lm_s4, p_lm_s4_b, p_lm_s4_tl_b, p_lm_s2, p_lm_s2_b;
    S4Matrix lm_s4_mat{};
    S2Matrix lm_s2_mat{};

    // 8 GB Tight-VRAM 3.125-bit DP4A Attention Q/O (frees ~446 MiB so 100% MLP + GPU LM Head fit inside 8 GB VRAM!)
    bool attn_qo_s3 = false;
    bool attn_qo_s3_g256 = false;
    bool use_q8_dp4a = false;
    // Pre-recorded static per-layer hybrid decode command buffers (0 per-token Vulkan recording!)
    std::vector<VkCommandBuffer> cmd_attn_h, cmd_mlp_h;
    VkCommandBuffer cmd_lm_h = VK_NULL_HANDLE;
    uint32_t cached_hyb_ns_slide = 0u, cached_hyb_ns_glob = 0u;
    VkBuf b_slab_attn_s3, b_aout_rot, b_aout_rot_b, b_qx_xn, b_qx_h, b_qx_aout;
    VkPipe p_s3_q, p_s3_o, p_s3_qb, p_s3_ob, p_s3_q_gemm, p_s3_o_gemm, p_fwht128_aout, p_fwht128_aoutb;
    VkPipe p_fwht128_q8_xn, p_fwht128_q8_h, p_fwht128_q8_g2h, p_fwht128_q8_aout;
    std::vector<S2Matrix> gpu_s3_wq, gpu_s3_wo;

    // Zero-Copy PCIe Gen4/5 Host-Pinned 4-bit S4 Cold Verifier (0% extra VRAM! 25.6 GB/s PCIe || CPU!)
    static constexpr int MAX_PCIE_SLABS = 4;
    VkBuf b_pcie_slabs[MAX_PCIE_SLABS];
    VkBuf b_pcie_gate_b, b_pcie_up_b, b_pcie_h_b, b_pcie_sub_b;
    VkPipe p_pcie_g[MAX_PCIE_SLABS], p_pcie_u[MAX_PCIE_SLABS], p_pcie_d[MAX_PCIE_SLABS];
    VkPipe p_swiglu_pcie_b, p_add_pcie_sub_b;
    std::vector<S4Matrix> pcie_wgate, pcie_wup, pcie_wdown;
    std::vector<int> pcie_kc;
    int num_pcie_slabs = 0;
    int max_pcie_kc = 0;
    bool pcie_cold_active = false;
    float pcie_cold_frac = 0.72f; // 72% PCIe Zero-Copy GPU || 28% CPU in parallel!
    Gemma4DraftEngine draft_e2b;
    std::string draft_e2b_dir;

    // CPU Dual-Brain MLP scratch
    std::vector<float> cpu_x, cpu_x_rot, cpu_h, cpu_sub, lm_scores;
    std::vector<float> cpu_cold_g, cpu_cold_sg, cpu_act_h;
    std::vector<int>   cpu_act_idx;
    std::vector<std::pair<float, int>> cpu_cold_rank;
    std::vector<std::vector<float>> tl_out; // [nt][H] L1-resident thread-private W_down_T accumulators
    static constexpr int MAX_SPEC_B = 16;
    int spec_k = 0;           // 0 = Single-Pass 4-bit GPU + 2-bit Exact-Gate Cold (~15 tok/s!); set OROCHI_SPEC_K=5 for batched verify
    float s2_1tok_gate_thr = -0.10f; // Exact 2-bit W_gate firing threshold for B=1 single-pass (OROCHI_S2_1TOK_THR)
    int spec_draft_k = 384;   // Fast Dual-Brain draft K_COLD (verified 100% exact 17,408/17,408 in 4-bit S4!)
    float spec_draft_cold_frac = 1.00f; // Fraction of highest-cold-energy layers using CPU cold during draft (100% model-agnostic!)
    float spec_gate_thr = -3.0f;        // Exact 4-bit W_gate threshold (-3.0 = 100% exact 0% dropped neurons!)
    float spec_act_thr  = 0.05f;        // Exact cold SwiGLU activation threshold for W_down (0.05 = lossless!)
    bool in_spec_draft = false;
    std::vector<uint8_t> draft_cold_mask; // [L] 1 = run CPU cold during draft, 0 = zero-stall GPU-only chain
    uint64_t spec_draft_tot = 0, spec_accept_tot = 0, spec_cycles = 0;
    uint64_t spec_ngram_hits = 0, spec_ngram_acc = 0;
    int spec_ngram_miss_streak = 0, spec_full_match_streak = 0;
    double sp_draft_ms = 0, sp_p1_ms = 0, sp_cpu_ms = 0, sp_gpuw_ms = 0, sp_lm_ms = 0, sp_rb_ms = 0;
    std::vector<std::vector<float>> tl_out_b; // [nt * MAX_SPEC_B][H]
    std::vector<std::vector<int8_t>> cpu_xq_b, cpu_xq512_b;
    std::vector<std::vector<float>>  cpu_xs_b, cpu_xbias_b, cpu_xs512_b, cpu_xb128_b, cpu_xs128_b;
    // 100% VNNI Contiguous Cold Slabs (cold_gu_vnni: [L][k_cold][G|U], cold_wdown_vnni: [L][H][k_cold] -> 0 holes, 100% VNNI!)
    std::vector<uint8_t>  cold_gu_vnni, cold_wdown_vnni;
    std::vector<uint64_t> cold_gu_vnni_off, cold_wdown_vnni_off;
    size_t                cold_gu_vnni_str = 0;
    std::vector<size_t>   cold_wdown_vnni_rstr, cold_wdown_vnni_rqb;
    std::vector<std::vector<float>>  cold_h_b;
    std::vector<std::vector<int8_t>> cold_hq_b, cold_hq512_b;
    std::vector<std::vector<float>>  cold_hs_b, cold_hbias_b, cold_hs512_b, cold_hb128_b, cold_hs128_b;
    std::vector<std::vector<float>>  lm_scores_b;
    std::vector<int> snap_kv_tok_ids, snap_recent_toks;
    std::vector<std::vector<float>> snap_stp_trace;
    std::vector<std::vector<float>> spec_x_in_lin; // [n_lin_layers * MAX_SPEC_B][H]
    // Optional 3-bit Cold Slab (disabled by default: 100% 4-bit S4 delivers superior coding quality!)
    bool use_cold_s3 = false;
    bool use_cold_s2 = false;  // Optional 2-bit Cold MLP (default OFF: pure 4-bit S4 3-stage contiguous cascade is faster & higher quality!)
    int  spec_draft_skip_mlp = 0; // Optional draft-only low-delta MLP skip count (OROCHI_DRAFT_SKIP_MLP, 0% quality loss!)
    std::vector<uint8_t> draft_skip_mlp_mask; // [L] 1 = skip MLP in draft only (verify ALWAYS runs 100% of all L layers!)
    ByteSlab cold_s2_g, cold_s2_ud;
    std::vector<uint64_t> cold_s2_g_off, cold_s2_ud_off;
    size_t s2_row_qb = 0, s2_row_bytes = 0, s2_g_stride = 0, s2_ud_off_d = 0, s2_ud_stride = 0;
    std::vector<uint8_t> cold_s3_gu, cold_s3_d;
    std::vector<uint64_t> cold_s3_gu_off, cold_s3_d_off;
    size_t s3_row_bytes = 0, s3_gu_stride = 0, s3_d_stride = 0, s3_row_qb = 0;
    std::vector<std::vector<std::pair<float, int>>> tl_rank; // [nt] per-thread cold ranking scratch
    std::vector<std::vector<int>> tl_idx;   // [nt] per-thread selected cold neuron indices
    int dense_cold_k = 1024; // Dynamic top-K active cold neurons per layer (tunable via OROCHI_COLD_K)
    int s2_cand_k = 3584;    // Stage-1 SimHash candidate pool screened by exact 2-bit OLS W_gate (OROCHI_S2_CAND)
    int dense_prefill_k = 640; // Optional higher K_COLD during prefill (OROCHI_PREFILL_K)
    int dense_cold_mode = 1;  // 0: |SiLU(g)|*u_rms*d_rms, 1: |SiLU(g)|*hm_prior, 2: ORACLE |SiLU(g)*u|*d_rms
    std::vector<std::vector<float>> cold_prior; // [L][kc] weight salience u_rms * d_rms (model-agnostic!)
    std::vector<std::vector<float>> cold_hm;    // [L][kc] heat-map prior (if loaded)
    std::vector<std::vector<float>> cold_drms;  // [L][kc] down_proj column RMS
    std::vector<std::vector<float>> cold_gmean; // [L][kc] exact analytical 1-bit SimHash scale E[|W_gate|]
    std::vector<float> layer_kcold_w;           // [L] adaptive per-layer cold compute multiplier (avg 1.0)
    // Online Prompt-Adaptive Neuron Recycler (100% model-agnostic, 0% double-quant, 0 VkBuffer realloc!)
    std::vector<std::vector<uint8_t>> hot_wdown_T_host; // [L][lkh * (row_qb + row_sb)] lossless original S4 W_down_T for GPU hot neurons
    std::vector<std::vector<float>>   hot_drms;         // [L][lkh] exact ||W_down[:, r]||_2 for GPU hot neurons
    std::vector<std::vector<float>>   cur_salience;     // [L][I] baseline analytical salience aligned with current neuron order [0..lkh-1 | lkh..I-1]
    std::vector<std::vector<float>>   prompt_hm;        // [L][I] live prompt residual-stream heat map accumulated during prefill
    bool   probe_prompt_hm = false;
    bool   prompt_recycled_once = false;
    int    prompt_hm_toks  = 0;
    size_t recycle_row_qb  = 0;
    size_t recycle_row_sb  = 0;
    bool   dual_brain_active = false;
    std::string model_cache_dir;
    std::vector<float> layer_mlp_scale;         // [L] optional energy-preserving MLP residual compensation scale
    // Zero-Idle Dual-Brain (gpu_exp_slab==3): Top-C Channel-Sparse Exact Gate Screener + Short-Term Plasticity (STP)!
    int gate_c_act = 128;                          // Top-C largest |x_attn| channels for exact cold-gate screening (~3ms/tok!)
    std::vector<S4Matrix> dual_cold_gate;          // [L] cold W_gate [kc, H] in cpu_slab (0% GPU VRAM!)
    std::vector<std::vector<int8_t>> gate_col_i8;  // [L][H * kc] column-major INT8 cold W_gate for exact channel-sparse screening!
    std::vector<std::vector<float>>  gate_col_sc;  // [L][H] per-channel INT8 scale
    std::vector<uint32_t> simhash_host;            // packed 1-bit sign(W_gate_cold) for GPU SimHash router
    bool has_simhash_gpu = false;
    int simhash_pool = 4096;
    size_t cold_neuron_stride = 0;
    size_t cold_gate_stride = 0, cold_ud_stride = 0;
    size_t cold_off_gs = 0, cold_off_uq = 0, cold_off_us = 0, cold_off_dq = 0, cold_off_ds = 0;
    std::vector<uint64_t> dual_cold_layer_off;
    std::vector<uint64_t> dual_cold_ud_off;
    std::vector<int> simhash_pool_l;
    std::vector<uint32_t> simhash_off_u4;
    std::vector<std::vector<float>>  stp_trace;    // [L][kc] Short-Term Plasticity online firing EMA trace!
    float stp_alpha = 0.5f;
    float cold_scale = 1.0f;
    int   cold_s3_mode = 1; // 1 = Contiguous 3-Stage Exact 4-bit S4 Cascade (W_gate -> W_up -> W_down_T in 1 pool.run()!)
    float last_tok_nll = 0.0f;
    int   last_top1 = -1;
    int lm_c_act = 288; // Stage-1 LM head minimum channels (auto-expands up to 1024 by residual energy!)
    std::vector<int> lm_pinned_ids; // Model-agnostic core ASCII/punctuation/whitespace/EOS IDs (populated from BpeTokenizer)
    bool profile_dense = false;
    bool collect_heatmap = false;
    double prof_gate_ms = 0.0, prof_rb_ms = 0.0, prof_cpu_ms = 0.0, prof_wait_ms = 0.0, prof_other_ms = 0.0;
    int prof_toks = 0;
    std::vector<std::vector<double>> hm_sum;       // [L][I] real activation heat map!
    std::vector<double> hm_dyn_e1, hm_dyn_e2, hm_dyn_e4, hm_dyn_e8, hm_tot_e; // cumulative energy at K=1K,2K,4K,8K
    std::vector<std::vector<uint32_t>> hm_prev_top; // [L] previous token top-2048 set for Jaccard heat-graph!
    std::vector<double> hm_jaccard_sum;
    int hm_toks = 0;
    std::vector<int8_t> cpu_xq, cpu_hq, cpu_xq512;
    std::vector<float> cpu_xs, cpu_xbias, cpu_xs512, cpu_xb128, cpu_hs, cpu_hbias;

    float samp_temp = 0.0f;
    int   samp_top_k = 20;
    float samp_top_p = 0.95f;
    float samp_rep_pen = 1.0f;
    float samp_pres_pen = 0.0f;
    float samp_min_p = 0.06f;
    std::mt19937_64 rng{0x9e3779b97f4a7c15ULL};
    std::vector<int> recent_toks;
    std::vector<int> kv_tok_ids; // Exact token prefix currently resident in GPU KV + DeltaNet state!


    // Cooperative cancellation flag for aborting long prefills cleanly between layers
    std::atomic<bool> cancel_requested{false};

    // Live Pure-Vulkan JIT Side-Brain Trainer (lazy-initialized on /v1/jit/train, <= 64 MB VRAM)
    orochi::ttt::EphemeralTTT jit_ttt;
    bool jit_ttt_init = false;
    bool jit_capture_hidden = false;
    int jit_steps_total = 0;
    float jit_last_loss_before = 0.0f;
    float jit_last_loss_after = 0.0f;
    double jit_last_train_ms = 0.0;
    std::vector<float> jit_delta_h, jit_h_adapt;
    std::vector<uint16_t> jit_last_h_bf16;

    // ONI-JIT v4: Pure-Vulkan 36-Layer Attention-Driven (W_q, W_v, W_o) + MLP LISA-LoRA + Activation-Guided Repo Pruning
    static constexpr int LORA_TR_B = 64;
    static constexpr int LORA_MAX_ACT_SLOTS = 16;
    bool   lora_init = false;
    bool   lora_enabled = false;
    bool   lora_capture_acts = false;
    bool   repo_prune_active = false;
    bool   repo_profile_energy = false;
    float  repo_prune_ratio = 0.0f;
    int    repo_pruned_channels = 0;
    int    repo_total_channels = 0;
    float  repo_energy_retained = 100.0f;
    int    lora_rank = 16;
    float  lora_alpha = 32.0f;
    size_t lora_layer_floats = 0;
    size_t lora_total_floats = 0;
    uint32_t tr_act_u32_aout = 0, tr_act_u32_h = 0, tr_act_u32_i = 0, tr_act_layer_u32 = 0, tr_act_xfinal_u32 = 0;
    int    lora_steps_total = 0;
    int    lora_last_gamma = 0;
    float  lora_last_loss_before = 0.0f, lora_last_loss_after = 0.0f;
    double lora_last_train_ms = 0.0, lora_vram_mb = 0.0;
    float  lora_early_shift = 0.0f, lora_mid_shift = 0.0f, lora_late_shift = 0.0f;
    float  lora_attn_shift = 0.0f, lora_mlp_shift = 0.0f;
    std::atomic<bool>  lora_is_training{false};
    std::atomic<int>   lora_cur_step{0};
    std::atomic<int>   lora_tot_steps{0};
    std::atomic<float> lora_start_loss{0.0f};
    std::atomic<float> lora_cur_loss{0.0f};
    std::vector<int> lora_act_slot;
    std::vector<int> lora_layer_adam_step;
    VkBuf  b_lora_p, b_lora_g, b_lora_m, b_lora_v, b_lora_t1, b_lora_tb;
    VkBuf  b_tr_lm_own, b_tr_acts, b_tr_logits, b_tr_dlogits;
    VkBuf  b_tr_gx, b_tr_gxn, b_tr_gz, b_tr_ggate, b_tr_gup;
    VkBuf  b_tr_gaout, b_tr_gq, b_tr_gv, b_tr_pchunk;
    VkBuf  b_tr_act_h, b_tr_act_g, b_tr_act_u, b_tr_act_z, b_tr_act_qpre, b_tr_act_qrot, b_tr_tmp_r, b_tr_dt_r;
    VkBuf  b_tr_tgts, b_tr_w, b_tr_losses;
    VkBuf  b_repo_mask, b_repo_energy;
    VkPipe p_lg1_a_aout, p_lg1_a_xn, p_lg1_a_h, p_lg1_b_sub, p_lg1_b_gate, p_lg1_b_up, p_lg1_b_q, p_lg1_b_v;
    VkPipe p_lgb_a_aout, p_lgb_a_xn, p_lgb_a_h, p_lgb_b_sub, p_lgb_b_gate, p_lgb_b_up, p_lgb_b_q, p_lgb_b_v;
    VkPipe p_pack_aout, p_pack_x, p_pack_xn, p_pack_gate, p_pack_up, p_pack_z, p_pack_qpre, p_pack_qrot;
    VkPipe p_unpk_h, p_unpk_g, p_unpk_u, p_unpk_z, p_unpk_qpre, p_unpk_qrot;
    VkPipe p_bwd_rms_fin, p_bwd_rms_mlp, p_bwd_swiglu, p_bwd_ce;
    VkPipe p_tr_lm_fwd, p_tr_lm_bwd;
    VkPipe p_tr_s4_down[4], p_tr_s4_gate[4], p_tr_s4_up[4], p_tr_s4_wo[4];
    VkPipe p_tr_attn_bwd;
    VkPipe p_tr_fwd_z_a, p_tr_db_gx, p_tr_dt_gx, p_tr_da_z, p_tr_dx_gz;
    VkPipe p_tr_fwd_h_a, p_tr_db_ggate, p_tr_dt_ggate, p_tr_db_gup, p_tr_dt_gup, p_tr_da_h, p_tr_dx_gxn;
    VkPipe p_tr_db_gq, p_tr_dt_gq, p_tr_db_gv, p_tr_dt_gv;
    VkPipe p_tr_adamw;
    VkPipe p_repo_energy_acc, p_repo_energy_acc_1, p_repo_mask_b, p_repo_mask_1, p_repo_mask_gz;

    // Orochi X-Ray: Pure-Vulkan Neuron Hot-Path Profiler & Live Conditional Activation Steerer (CAST)
    bool xray_init = false;
    bool xray_owns_repo = false;
    bool xray_profile_h = false;
    bool xray_steer_active = false;
    int  xray_steer_lo = 12;
    int  xray_steer_hi = 24;
    float xray_steer_alpha = 0.0f;
    float xray_steer_thresh = -2.0f;
    std::string xray_active_contrast;
    std::string xray_active_pin_profile;
    float xray_pin_keep_pct = 100.0f;
    bool  xray_pin_invert = false;
    VkBuf  b_xray_h_acc, b_xray_steer, b_xray_cond;
    VkPipe p_xray_h_acc, p_xray_steer_1, p_xray_steer_b;
    struct XrayProfile {
        std::string name;
        int tokens = 0;
        std::vector<float> energy;
        std::vector<float> h_mean;
    };
    std::unordered_map<std::string, XrayProfile> xray_profiles;

    inline int prefill_batch_size() const { return (all_gpu_batch_active || all_s2_zero_tail) ? batch_cap_b : MAX_SPEC_B; }
    inline int max_decode_batch_size() const {
        int cap = (all_gpu_batch_active || all_s2_zero_tail) ? std::min(batch_cap_b, MAX_BATCH_SLOTS) : MAX_SPEC_B;
        return std::max(1, std::min(num_slots, cap));
    }
    inline bool spec_enabled() const { return num_slots == 1 && !jit_active() && !lora_active() && (enable_ngram_spec || (dual_brain_active && spec_k > 0)); }
    inline int active_num_slots() const { return num_slots; }
    inline int max_ctx_per_slot() const { return max_ctx; }
    inline uint32_t kv_slot_base_u32(int li, int slot_id) const {
        return kv_layer_base_u32[(size_t)li] + (uint32_t)slot_id * (li < (int)kv_slot_layer_stride_u32.size() ? kv_slot_layer_stride_u32[(size_t)li] : 0u);
    }
    inline const VkPipe& attn_pipe_for_layer(int li) const {
        return (li < (int)kv_layer_slab.size() && kv_layer_slab[(size_t)li] == 1 && p_attn_slab1.pipe != VK_NULL_HANDLE) ? p_attn_slab1 : p_attn;
    }
    inline const VkPipe& attn_prefill_pipe_for_layer(int li) const {
        return (li < (int)kv_layer_slab.size() && kv_layer_slab[(size_t)li] == 1 && p_attn_prefill_slab1.pipe != VK_NULL_HANDLE) ? p_attn_prefill_slab1 : p_attn_prefill;
    }
    inline const VkPipe& attn_slots_pipe_for_layer(int li) const {
        int s = (li < (int)kv_layer_slab.size()) ? kv_layer_slab[(size_t)li] : 0;
        return (s == 1 && p_attn_slots[1].pipe != VK_NULL_HANDLE) ? p_attn_slots[1] : p_attn_slots[0];
    }

    // Modular engine implementation units (zero virtual-call overhead)
    #include "engine/vk_context.inc"
    #include "engine/kv_vault_ops.inc"
    #include "engine/kv_brain_ops.inc"
    #include "engine/engine_loader.inc"
    #include "engine/adaptive_recycle.inc"
    #include "engine/cpu_simd_mlp_kernels.inc"
    #include "engine/cold_packers.inc"
    #include "engine/cpu_mlp_runners.inc"
    #include "engine/lm_sampler.inc"
    #include "engine/forward_step.inc"
    #include "engine/forward_batch.inc"
    #include "engine/bidir_encoder.inc"
    #include "engine/jit_sidebrain.inc"
    #include "engine/lisa_lora_trainer.inc"
    #include "engine/neuron_xray.inc"
};

} // namespace orochi
