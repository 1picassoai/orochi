#pragma once
// metal_forward.hpp — GPU Forward Executor Module (Single Responsibility)
// Owns GPU scratch activation buffers, MTLResidencySet, 8-layer CB-split forward execution
// (B=1..16 decode/verify & B=17..64 Metal 4 fast prefill), DraftTree KV compaction, and shared LM-head top-K.
#include "metal_context.hpp"
#include "metal_loader.hpp"
#include "metal_kv.hpp"
#include "metal_sampling.hpp"
#include "metal_tree_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>

namespace orochi_metal {

struct HiddenTapSpec : TapSpec {
    id<MTLBuffer> dst = nil; // [B, n_layers * H] float32 buffer, row stride = n_layers * H
};

struct MetalForwardExecutor {
    static constexpr uint32_t DOWN_MAX_SPLIT_K  = 64u;
    static constexpr uint32_t ATTN_SPLIT_S      = 16u;
    static constexpr uint32_t ATTN_BATCH_MAX_SP = 16u;

    // Zero-training 1-bit hi_plane + Moving Markov EMA + Inverted Layer-Adaptive Cascade controls
    int      active_cascade_pct = 100;
    bool     has_hi1_popcnt     = false;
    bool     ema_warm           = false;
    uint32_t kw_stride          = 0;
    size_t   ema_bytes          = 0;

    // Scratch activation buffers (for B = 1..METAL_MAX_PF_B)
    id<MTLBuffer> buf_x = nil, buf_xn = nil, buf_xn_rot = nil, buf_sub = nil;
    id<MTLBuffer> buf_q = nil, buf_g = nil, buf_k = nil, buf_v = nil;
    id<MTLBuffer> buf_aout = nil, buf_aout_rot = nil;
    id<MTLBuffer> buf_attn_po = nil, buf_attn_pml = nil;
    id<MTLBuffer> buf_attn_po_b = nil, buf_attn_pml_b = nil;
    id<MTLBuffer> buf_h_hot = nil, buf_u_hot = nil;
    id<MTLBuffer> buf_h_warm = nil, buf_u_warm = nil, buf_h_warm_rot = nil;
    id<MTLBuffer> buf_act_ids = nil, buf_u_act = nil, buf_down_part = nil;
    id<MTLBuffer> buf_act_ids2 = nil, buf_h_act2 = nil;
    id<MTLBuffer> buf_x_planes = nil, buf_x_sc = nil;
    id<MTLBuffer> buf_row_sc_g = nil, buf_row_sc_u = nil;
    id<MTLBuffer> buf_ema = nil;
    id<MTLBuffer> buf_lm_val = nil, buf_lm_id = nil;
    id<MTLBuffer> buf_kv_compact_descs = nil;
    uint32_t      kv_max_n_kv = 1;
    id<NSObject>  residency_set_obj = nil; // MTLResidencySet on macOS 15+ (prevents per-CB VM re-wiring stalls!)
    uint32_t      lm_n_tg = 0;
    uint32_t      lm_out_stride = 0;

    void reset_ema() {
        if (buf_ema && ema_bytes > 0) {
            std::memset(buf_ema.contents, 0, ema_bytes);
        }
        ema_warm = false;
    }

    // Model-agnostic inverted layer-adaptive (K1, K2) schedule:
    // Boundary layers already retain ~88% energy at low density; middle layers get wider K1
    // and Stage-2b exact |h| pruning (K1 -> K2) drops Stage-1 false positives before W_down_T!
    static void compute_cascade_k1_k2(int li, int L, uint32_t kw_u, int target_pct,
                                      uint32_t& out_k1, uint32_t& out_k2) {
        static const bool uniform_mode = (std::getenv("OROCHI_CASCADE_UNIFORM") != nullptr);
        static const float env_k2_ratio = []() -> float {
            if (const char* s = std::getenv("OROCHI_K2_RATIO")) {
                float v = std::strtof(s, nullptr);
                if (v > 0.1f && v <= 1.0f) return v;
            }
            return 0.0f;
        }();
        double k1_pct = (double)target_pct;
        double k2_ratio = (env_k2_ratio > 0.0f) ? (double)env_k2_ratio : 1.0;
        if (!uniform_mode && L >= 8) {
            double d = (double)li / (double)(L - 1);
            double dc = std::fabs(d - 0.5) * 2.0; // 0.0 at middle, 1.0 at boundary
            if (dc >= 0.68) {
                k1_pct = (double)target_pct * 0.58;
                if (env_k2_ratio <= 0.0f) k2_ratio = 0.82;
            } else if (dc >= 0.44) {
                k1_pct = (double)target_pct * 0.95;
                if (env_k2_ratio <= 0.0f) k2_ratio = 0.78;
            } else {
                k1_pct = (double)target_pct * 1.32;
                if (env_k2_ratio <= 0.0f) k2_ratio = 0.75;
            }
        } else if (env_k2_ratio <= 0.0f) {
            k2_ratio = 0.70;
        }
        uint32_t lo = std::min(64u, kw_u);
        out_k1 = std::clamp((uint32_t)std::lround((double)kw_u * k1_pct / 100.0), lo, kw_u);
        out_k2 = std::clamp((uint32_t)std::lround((double)out_k1 * k2_ratio), std::min(64u, out_k1), out_k1);
    }

    void sync_kv_compact_descs(const MetalModel& model, const MetalKVCache& kv) {
        if (!buf_kv_compact_descs) return;
        const int L = model.cfg.num_hidden_layers;
        kv_max_n_kv = 1;
        auto* descs = (KvCompactLayerDesc*)buf_kv_compact_descs.contents;
        for (int li = 0; li < L; ++li) {
            const auto& LW = model.layers[li];
            descs[li].kv_off_i8  = kv.kv_off_i8[li];
            descs[li].kv_off_sc  = kv.kv_off_sc[li];
            descs[li].n_kv       = (uint32_t)LW.n_kv;
            descs[li].hd         = (uint32_t)LW.head_dim;
            descs[li].max_slots  = kv.kv_max_slots[li];
            descs[li].is_sliding = LW.is_sliding ? 1u : 0u;
            kv_max_n_kv = std::max(kv_max_n_kv, (uint32_t)LW.n_kv);
        }
    }

    void register_residency_buffers(std::initializer_list<id<MTLBuffer>> bufs) {
        if (@available(macOS 15.0, *)) {
            if (residency_set_obj) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set_obj;
                for (id<MTLBuffer> b : bufs) {
                    if (b) [rset addAllocation:b];
                }
                [rset commit];
                [rset requestResidency];
            }
        }
    }

    bool init(MetalContext& mctx, const MetalModel& model, const MetalKVCache& kv) {
        const auto& C = model.cfg;
        const int H = C.hidden_size, V = C.vocab_size;
        int max_qd = 0, max_kvd = 0;
        for (const auto& LW : model.layers) {
            max_qd  = std::max(max_qd,  C.num_attention_heads * LW.head_dim);
            max_kvd = std::max(max_kvd, LW.n_kv * LW.head_dim);
        }

        buf_x          = mctx.alloc_shared((size_t)METAL_MAX_PF_B * H * 4);
        buf_xn         = mctx.alloc_shared((size_t)METAL_MAX_PF_B * H * 4);
        buf_xn_rot     = mctx.alloc_shared((size_t)METAL_MAX_PF_B * H * 4);
        buf_sub        = mctx.alloc_shared((size_t)METAL_MAX_PF_B * H * 4);
        buf_q          = mctx.alloc_shared((size_t)METAL_MAX_PF_B * max_qd * 4);
        buf_g          = mctx.alloc_shared((size_t)METAL_MAX_PF_B * max_qd * 4);
        buf_k          = mctx.alloc_shared((size_t)METAL_MAX_PF_B * max_kvd * 4);
        buf_v          = mctx.alloc_shared((size_t)METAL_MAX_PF_B * max_kvd * 4);
        buf_aout       = mctx.alloc_shared((size_t)METAL_MAX_PF_B * max_qd * 4);
        buf_aout_rot   = mctx.alloc_shared((size_t)METAL_MAX_PF_B * max_qd * 4);
        buf_attn_po    = mctx.alloc_shared((size_t)ATTN_SPLIT_S * (size_t)max_qd * sizeof(float));
        buf_attn_pml   = mctx.alloc_shared((size_t)ATTN_SPLIT_S * (size_t)std::max(1, C.num_attention_heads) * 2ULL * sizeof(float));
        buf_attn_po_b  = mctx.alloc_shared((size_t)METAL_MAX_PF_B * (size_t)ATTN_BATCH_MAX_SP * (size_t)max_qd * sizeof(float));
        buf_attn_pml_b = mctx.alloc_shared((size_t)METAL_MAX_PF_B * (size_t)ATTN_BATCH_MAX_SP * (size_t)std::max(1, C.num_attention_heads) * 2ULL * sizeof(float));
        buf_h_hot      = mctx.alloc_shared((size_t)METAL_MAX_PF_B * std::max(64, model.k_hot_used) * 4);
        buf_u_hot      = mctx.alloc_shared((size_t)METAL_MAX_PF_B * std::max(64, model.k_hot_used) * 4);
        int kw = std::max(128, C.intermediate_size - model.k_hot_used);
        kw_stride      = (uint32_t)kw;
        buf_h_warm     = mctx.alloc_shared((size_t)METAL_MAX_PF_B * kw * 4);
        buf_u_warm     = mctx.alloc_shared((size_t)METAL_MAX_PF_B * kw * 4);
        buf_h_warm_rot = mctx.alloc_shared((size_t)METAL_MAX_B * kw * 4);
        buf_act_ids    = mctx.alloc_shared((size_t)kw * sizeof(uint32_t));
        buf_u_act      = mctx.alloc_shared((size_t)kw * sizeof(float));
        buf_act_ids2   = mctx.alloc_shared((size_t)kw * sizeof(uint32_t));
        buf_h_act2     = mctx.alloc_shared((size_t)kw * sizeof(float));
        size_t dp_rows = std::max<size_t>((size_t)DOWN_MAX_SPLIT_K, (size_t)(2 * METAL_MAX_PF_B));
        buf_down_part  = mctx.alloc_shared(dp_rows * (size_t)H * sizeof(float));

        // Zero-s_base 1-bit hi_plane popcount + Moving Markov EMA buffers (~8.3 MiB total for 52L!)
        uint32_t ngrp_h = (uint32_t)std::max(1, H >> 7);
        buf_x_planes   = mctx.alloc_shared((size_t)std::max(128u, ngrp_h) * 4ULL * 16ULL);
        buf_x_sc       = mctx.alloc_shared((size_t)std::max(128u, ngrp_h) * sizeof(float));
        size_t rsc_bytes = (size_t)C.num_hidden_layers * (size_t)kw * sizeof(uint16_t);
        ema_bytes        = (size_t)C.num_hidden_layers * (size_t)kw * sizeof(float);
        buf_row_sc_g   = mctx.alloc_shared(rsc_bytes);
        buf_row_sc_u   = mctx.alloc_shared(rsc_bytes);
        buf_ema        = mctx.alloc_shared(ema_bytes);
        if (buf_ema) std::memset(buf_ema.contents, 0, ema_bytes);
        ema_warm = false;

        has_hi1_popcnt = ((H % 128) == 0 && (H >> 7) <= 128 && model.down_is_transposed &&
                          buf_row_sc_g && buf_row_sc_u && buf_x_planes && buf_x_sc && buf_ema);
        if (has_hi1_popcnt) {
            uint16_t* dst_rg = (uint16_t*)buf_row_sc_g.contents;
            uint16_t* dst_ru = (uint16_t*)buf_row_sc_u.contents;
            std::memset(dst_rg, 0, rsc_bytes);
            std::memset(dst_ru, 0, rsc_bytes);
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                const auto& LW = model.layers[li];
                if (LW.k_warm <= 0 || LW.mlp_warm_g.fmt != 3 || LW.mlp_warm_u.fmt != 3) continue;
                uint32_t ngrp = LW.mlp_warm_g.K >> 7u;
                if (ngrp == 0u) continue;
                const uint16_t* sg = (const uint16_t*)model.s_slabs[LW.mlp_warm_g.slab_id].contents + LW.mlp_warm_g.s_off * 2ULL;
                const uint16_t* su = (const uint16_t*)model.s_slabs[LW.mlp_warm_u.slab_id].contents + LW.mlp_warm_u.s_off * 2ULL;
                double inv_g = 1.0 / (double)ngrp;
                size_t loff = (size_t)li * (size_t)kw_stride;
                for (int r = 0; r < LW.k_warm; ++r) {
                    const uint16_t* rg_row = sg + (size_t)r * (size_t)ngrp * 2ULL;
                    const uint16_t* ru_row = su + (size_t)r * (size_t)ngrp * 2ULL;
                    double sum_g = 0.0, sum_u = 0.0;
                    for (uint32_t g = 0; g < ngrp; ++g) {
                        sum_g += (double)fp16_to_f32_fast(rg_row[g * 2u]);
                        sum_u += (double)fp16_to_f32_fast(ru_row[g * 2u]);
                    }
                    dst_rg[loff + (size_t)r] = f32_to_fp16((float)(sum_g * inv_g));
                    dst_ru[loff + (size_t)r] = f32_to_fp16((float)(sum_u * inv_g));
                }
            }
        }

        lm_n_tg        = (uint32_t)((V + 7) / 8);
        lm_out_stride  = lm_n_tg * 2u; // Top-2 per 8-row threadgroup!
        buf_lm_val     = mctx.alloc_shared((size_t)METAL_MAX_B * lm_out_stride * sizeof(float));
        buf_lm_id      = mctx.alloc_shared((size_t)METAL_MAX_B * lm_out_stride * sizeof(int));

        // Pre-populate per-layer KV descriptors for 1-dispatch DraftTree KV compaction (<0.05 ms!)
        buf_kv_compact_descs = mctx.alloc_shared((size_t)C.num_hidden_layers * sizeof(KvCompactLayerDesc));
        sync_kv_compact_descs(model, kv);

        bool all_ok = buf_x && buf_xn && buf_xn_rot && buf_sub && buf_q && buf_g && buf_k && buf_v &&
                      buf_aout && buf_aout_rot && buf_attn_po && buf_attn_pml && buf_attn_po_b && buf_attn_pml_b &&
                      buf_h_hot && buf_u_hot && buf_h_warm && buf_u_warm &&
                      buf_h_warm_rot && buf_act_ids && buf_u_act && buf_act_ids2 && buf_h_act2 &&
                      buf_x_planes && buf_x_sc && buf_row_sc_g && buf_row_sc_u && buf_ema &&
                      buf_down_part && buf_lm_val && buf_lm_id && buf_kv_compact_descs;
        if (!all_ok) return false;

        // Lock weight slabs permanently resident on Metal queue (macOS 15+ / Metal 4.0)
        // Eliminates per-command-buffer VM re-wiring stalls on 16 GB Apple Silicon Macs!
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.label = @"OrochiWeightsResidency";
            rdesc.initialCapacity = (NSUInteger)(model.q_slabs.size() + model.s_slabs.size() + 32);
            NSError* rerr = nil;
            id<MTLResidencySet> rset = [mctx.device newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rset) {
                for (id<MTLBuffer> b : model.q_slabs) [rset addAllocation:b];
                for (id<MTLBuffer> b : model.s_slabs) [rset addAllocation:b];
                // Keep model weights pinned; dynamic KV buffers may grow 16K->32K->64K->128K->262K cleanly
                if (buf_row_sc_g) [rset addAllocation:buf_row_sc_g];
                if (buf_row_sc_u) [rset addAllocation:buf_row_sc_u];
                if (buf_ema)      [rset addAllocation:buf_ema];
                [rset commit];
                [rset requestResidency];
                [mctx.queue addResidencySet:rset];
                residency_set_obj = rset;
            }
        }
        return true;
    }

    // Encode shared target LM head top-2-per-TG pass onto an existing compute encoder.
    void encode_lm_head_topk(id<MTLComputeCommandEncoder> enc,
                             const MetalContext& mctx, const MetalModel& model,
                             id<MTLBuffer> x_norm_buf, int B,
                             float scale, float softcap) const {
        const auto& C = model.cfg;
        LmPC lpc{model.lm_head.q_off, model.lm_head.s_off, (uint32_t)C.vocab_size, (uint32_t)C.hidden_size,
                 (uint32_t)B, lm_out_stride, scale, softcap};
        [enc setComputePipelineState:mctx.pso_lm_top[B]];
        [enc setBuffer:model.q_slabs[model.lm_head.slab_id] offset:0 atIndex:0];
        [enc setBuffer:model.s_slabs[model.lm_head.slab_id] offset:0 atIndex:1];
        [enc setBuffer:x_norm_buf offset:0 atIndex:2];
        [enc setBuffer:buf_lm_val offset:0 atIndex:3];
        [enc setBuffer:buf_lm_id offset:0 atIndex:4];
        [enc setBytes:&lpc length:sizeof(lpc) atIndex:5];
        NSUInteger lm_grid = (B == 1)
                           ? (NSUInteger)lm_n_tg
                           : (NSUInteger)((C.vocab_size + (int)mctx.lm_batch_mtile - 1) / (int)mctx.lm_batch_mtile);
        [enc dispatchThreadgroups:MTLSizeMake(lm_grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Extract Top-K per batch row from buf_lm_val / buf_lm_id into caller arrays.
    void extract_lm_topk(int B, int K_top, int* out_ids, float* out_logits) const {
        const int K = std::max(1, std::min(64, K_top));
        for (int b = 0; b < B; ++b) {
            const float* vals = (const float*)buf_lm_val.contents + (size_t)b * lm_out_stride;
            const int*   ids  = (const int*)buf_lm_id.contents    + (size_t)b * lm_out_stride;
            TokenSampler::extract_topk(vals, ids, lm_out_stride, K, out_ids + b * K, out_logits + b * K);
        }
    }

    // Run shared target LM head on an external normalized hidden buffer [B, H] -> extract Top-K per row!
    void run_shared_lm_head_topk(const MetalContext& mctx, const MetalModel& model,
                                 id<MTLBuffer> x_norm_buf, int B, int K_top,
                                 float scale, float softcap,
                                 int* out_ids, float* out_logits) const {
        if (B <= 0 || B > METAL_MAX_B) return;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [mctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_lm_head_topk(enc, mctx, model, x_norm_buf, B, scale, softcap);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        extract_lm_topk(B, K_top, out_ids, out_logits);
    }

    TargetDist compute_target_dist(const MetalModel& model, const TokenSampler& sampler,
                                   int batch_idx, bool force_greedy,
                                   const int* extra_toks = nullptr, int n_extra = 0) const {
        const float* vals = (const float*)buf_lm_val.contents + (size_t)batch_idx * lm_out_stride;
        const int*   ids  = (const int*)buf_lm_id.contents    + (size_t)batch_idx * lm_out_stride;
        return sampler.build_target_dist(
            vals, ids, lm_out_stride, force_greedy,
            [&](int tok) { return orochi::is_eos(model.cfg, tok); },
            extra_toks, n_extra);
    }

    // Compact winning DraftTree path KV slots (pos0 + kept_nodes[i] -> pos0 + i) in ONE single Metal dispatch!
    void compact_tree_kv(const MetalContext& mctx, const MetalModel& model, const MetalKVCache& kv,
                         int pos0, const int* kept_nodes, int n_keep) const {
        if (n_keep <= 1 || !buf_kv_compact_descs) return;
        bool contiguous = true;
        for (int i = 0; i < n_keep; ++i) {
            if (kept_nodes[i] != i) { contiguous = false; break; }
        }
        if (contiguous) return; // Fast-path: winning path was already contiguous 0,1,2,...!
        @autoreleasepool {
            KvCompactTreePC pc{};
            pc.n_layers = (uint32_t)model.cfg.num_hidden_layers;
            pc.pos0     = (uint32_t)pos0;
            pc.n_keep   = (uint32_t)n_keep;
            pc.max_n_kv = kv_max_n_kv;
            for (int i = 0; i < n_keep && i < 16; ++i) pc.kept_nodes[i] = (uint32_t)kept_nodes[i];
            id<MTLCommandBuffer> cb = [mctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:mctx.pso_kv_compact_tree];
            [enc setBuffer:kv.kv_k_i8 offset:0 atIndex:0];
            [enc setBuffer:kv.kv_v_i8 offset:0 atIndex:1];
            [enc setBuffer:kv.kv_k_sc offset:0 atIndex:2];
            [enc setBuffer:kv.kv_v_sc offset:0 atIndex:3];
            [enc setBuffer:buf_kv_compact_descs offset:0 atIndex:4];
            [enc setBytes:&pc length:sizeof(pc) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)kv_max_n_kv, (NSUInteger)pc.n_layers, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    // Run B tokens (1..METAL_MAX_B decode/verify, 1..METAL_MAX_PF_B prefill) through ALL layers + Single-Pass LM Head!
    // Splits command buffers every 8 layers with zero CPU stall so macOS WindowServer stays smooth.
    // Optional HiddenTapSpec concatenates residual hidden states into tap->dst [B, n_layers * H] on GPU.
    // Optional TreeSpecPC switches KV-write and GQA attention to Coachwhip DraftTree causal masking!
    void forward_batch_dists(const MetalContext& mctx, const MetalModel& model, const MetalKVCache& kv,
                             const TokenSampler& sampler, bool has_dflash,
                             const int* tok_ids, int B, int pos0, bool skip_lm,
                             TargetDist* out_dists, bool force_greedy = false,
                             const HiddenTapSpec* tap = nullptr,
                             const TreeSpecPC* tree_pc = nullptr,
                             int slot_id = 0) {
        if (B <= 0) return;
        const int b_lim = skip_lm ? METAL_MAX_PF_B : METAL_MAX_B;
        if (B > b_lim) B = b_lim;

        @autoreleasepool {
            const auto& C = model.cfg;
            const int H = C.hidden_size, L = C.num_hidden_layers;
            const uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
            const float post_eps = (C.post_norm_eps > 0.0f) ? C.post_norm_eps : C.rms_norm_eps;
            const uint32_t act_mode = C.use_gelu ? 1u : 0u;
            const bool h_mod128 = ((H & 127) == 0);

            float* x_ptr = (float*)buf_x.contents;
            for (int b = 0; b < B; ++b) model.lookup_embed_f32(tok_ids[b], x_ptr + (size_t)b * H);

            id<MTLCommandBuffer> cb = [mctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            auto run_rmsnorm = [&](id<MTLBuffer> in_b, id<MTLBuffer> w_b, id<MTLBuffer> out_b, float eps) {
                RmsNormPC pc{(uint32_t)H, w_b ? 1u : 0u, opw, eps, 0u, 0u, 0u, 0u};
                [enc setComputePipelineState:mctx.pso_rmsnorm];
                [enc setBuffer:in_b offset:0 atIndex:0];
                [enc setBuffer:(w_b ? w_b : in_b) offset:0 atIndex:1];
                [enc setBuffer:out_b offset:0 atIndex:2];
                [enc setBytes:&pc length:sizeof(pc) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };

            auto run_rmsnorm_fwht = [&](id<MTLBuffer> in_b, id<MTLBuffer> w_b, id<MTLBuffer> y_norm_b,
                                        id<MTLBuffer> y_rot_b, float eps, uint32_t write_norm) {
                RmsNormPC pc{(uint32_t)H, w_b ? 1u : 0u, opw, eps, 0u, 0u, write_norm, 0u};
                [enc setComputePipelineState:mctx.pso_rmsnorm_fwht];
                [enc setBuffer:in_b offset:0 atIndex:0];
                [enc setBuffer:(w_b ? w_b : in_b) offset:0 atIndex:1];
                [enc setBuffer:y_norm_b offset:0 atIndex:2];
                [enc setBuffer:y_rot_b offset:0 atIndex:3];
                [enc setBytes:&pc length:sizeof(pc) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            auto run_fwht = [&](id<MTLBuffer> in_b, id<MTLBuffer> out_b, uint32_t total_n) {
                FwhtPC pc{total_n, 0u};
                [enc setComputePipelineState:mctx.pso_fwht128];
                [enc setBuffer:in_b offset:0 atIndex:0];
                [enc setBuffer:out_b offset:0 atIndex:1];
                [enc setBytes:&pc length:sizeof(pc) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((total_n + 511u) / 512u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            auto run_act_fwht = [&](id<MTLBuffer> a_b, id<MTLBuffer> b_b, id<MTLBuffer> out_b, uint32_t total_n, uint32_t mode) {
                FwhtPC pc{total_n, mode};
                [enc setComputePipelineState:mctx.pso_act_fwht128];
                [enc setBuffer:a_b offset:0 atIndex:0];
                [enc setBuffer:b_b offset:0 atIndex:1];
                [enc setBuffer:out_b offset:0 atIndex:2];
                [enc setBytes:&pc length:sizeof(pc) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((total_n + 511u) / 512u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            auto run_mat = [&](const SlabRef& ref, id<MTLBuffer> x_b, id<MTLBuffer> y_b, uint32_t add_mode = 0u) {
                MatPC pc{ref.q_off, ref.hi_off, ref.s_off, ref.M, ref.K, (uint32_t)B, ref.M, 0u, ref.K, add_mode, 1.0f};
                id<MTLComputePipelineState> pso = nil;
                NSUInteger ng = 0;
                NSUInteger tpg = 128;
                if (B == 1) {
                    pso = (ref.fmt == 4) ? mctx.pso_gemv_q4 : ((ref.fmt == 3) ? mctx.pso_gemv_s3 : mctx.pso_gemv_s2);
                    ng = (ref.M + 15u) / 16u;
                } else if (B > METAL_MAX_B) {
                    if (ref.fmt == 4) {
                        pso = mctx.pso_gemm_q4_pf64;
                        ng = (ref.M + mctx.gemm_q4_pf64_mtile - 1u) / mctx.gemm_q4_pf64_mtile;
                        tpg = mctx.gemm_q4_pf64_tpg;
                    } else {
                        pso = mctx.pso_gemm_s3_pf64;
                        ng = (ref.M + mctx.gemm_s3_pf64_mtile - 1u) / mctx.gemm_s3_pf64_mtile;
                        tpg = mctx.gemm_s3_pf64_tpg;
                    }
                } else {
                    pso = (ref.fmt == 4) ? mctx.pso_gemm_q4[B] : ((ref.fmt == 3) ? mctx.pso_gemm_s3[B] : mctx.pso_gemm_s2[B]);
                    ng = (ref.M + mctx.gemm_m_tile - 1u) / mctx.gemm_m_tile;
                    tpg = (ref.fmt == 4) ? mctx.gemm_q4_tpg : ((ref.fmt == 3) ? mctx.gemm_s3_tpg : mctx.gemm_s2_tpg);
                }
                [enc setComputePipelineState:pso];
                [enc setBuffer:model.q_slabs[ref.slab_id] offset:0 atIndex:0];
                [enc setBuffer:model.s_slabs[ref.slab_id] offset:0 atIndex:1];
                [enc setBuffer:x_b offset:0 atIndex:2];
                [enc setBuffer:y_b offset:0 atIndex:3];
                [enc setBytes:&pc length:sizeof(pc) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
            };

            auto run_vec = [&](id<MTLBuffer> a_b, id<MTLBuffer> b_b, uint32_t N, uint32_t mode) {
                VecPC pc{N, mode};
                [enc setComputePipelineState:mctx.pso_vec_ops];
                [enc setBuffer:a_b offset:0 atIndex:0];
                [enc setBuffer:b_b offset:0 atIndex:1];
                [enc setBytes:&pc length:sizeof(pc) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };

            const bool has_tap = (tap && tap->after_layers && tap->n_layers > 0 && tap->dst != nil);
            auto run_tap = [&](int layer_idx) {
                if (!has_tap) return;
                for (int ti = 0; ti < tap->n_layers; ++ti) {
                    if (tap->after_layers[ti] == layer_idx) {
                        TapPC tpc{(uint32_t)B, (uint32_t)H, (uint32_t)tap->n_layers, (uint32_t)ti};
                        uint32_t total = (uint32_t)(B * H);
                        [enc setComputePipelineState:mctx.pso_tap_concat];
                        [enc setBuffer:buf_x offset:0 atIndex:0];
                        [enc setBuffer:tap->dst offset:0 atIndex:1];
                        [enc setBytes:&tpc length:sizeof(tpc) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            };

            run_tap(-1);
            for (int li = 0; li < L; ++li) {
                const auto& LW = model.layers[li];
                const uint32_t nq = (uint32_t)C.num_attention_heads;
                const uint32_t nkv = (uint32_t)LW.n_kv;
                const uint32_t hd = (uint32_t)LW.head_dim;
                const uint32_t rd = (uint32_t)C.layer_rot_dim(li);
                const float theta = C.layer_rope_theta(li);
                const float asc = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)hd));

                // Pre-Attention Norm (fused RMSNorm + FWHT-128 when wq is S3!)
                if (LW.wq.fmt == 3 && h_mod128) {
                    run_rmsnorm_fwht(buf_x, LW.in_ln, buf_xn, buf_xn_rot, C.rms_norm_eps, 1u);
                } else {
                    run_rmsnorm(buf_x, LW.in_ln, buf_xn, C.rms_norm_eps);
                }
                id<MTLBuffer> q_in = (LW.wq.fmt == 3) ? buf_xn_rot : buf_xn;
                run_mat(LW.wq, q_in, buf_q);
                if (C.has_q_gate) run_mat(LW.wgate_q, (LW.wgate_q.fmt == 3) ? buf_xn_rot : buf_xn, buf_g);
                run_mat(LW.wk, buf_xn, buf_k);
                run_mat(LW.wv, buf_xn, buf_v);

                // Fused K/V Norm + RoPE + INT8 KV write (supports DraftTree RoPE depth when tree_pc->enabled!)
                const bool use_tree = (tree_pc && tree_pc->enabled != 0u && B > 1);
                const uint64_t layer_kv_i8 = kv.slot_off_i8(li, slot_id);
                const uint64_t layer_kv_sc = kv.slot_off_sc(li, slot_id);
                {
                    KvWritePC pc{layer_kv_i8, layer_kv_sc,
                                 (uint32_t)B, (uint32_t)pos0, nkv, hd, rd, kv.kv_max_slots[li],
                                 LW.is_sliding ? 1u : 0u, LW.has_qk_norm ? 1u : 0u, opw,
                                 C.has_v_norm ? 1u : 0u, C.rms_norm_eps, theta};
                    [enc setComputePipelineState:(use_tree ? mctx.pso_kv_write_tree : mctx.pso_kv_write)];
                    [enc setBuffer:buf_k offset:0 atIndex:0];
                    [enc setBuffer:buf_v offset:0 atIndex:1];
                    [enc setBuffer:(LW.k_norm ? LW.k_norm : buf_k) offset:0 atIndex:2];
                    [enc setBuffer:kv.kv_k_i8 offset:0 atIndex:3];
                    [enc setBuffer:kv.kv_v_i8 offset:0 atIndex:4];
                    [enc setBuffer:kv.kv_k_sc offset:0 atIndex:5];
                    [enc setBuffer:kv.kv_v_sc offset:0 atIndex:6];
                    [enc setBytes:&pc length:sizeof(pc) atIndex:7];
                    if (use_tree) [enc setBytes:tree_pc length:sizeof(TreeSpecPC) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(B * (int)nkv), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // Fused Q-Norm + Q-RoPE + Causal Online-Softmax GQA Attention + Sigmoid Q-Gate
                // Uses 4.8x faster 4Q/1Q Flash-Decoding Split-S on B==1 when span >= 256,
                // Metal 4 shared-KV B=2..16 attention, and DraftTree ancestor-masked attention when tree_pc->enabled!
                {
                    uint32_t win = LW.is_sliding ? (uint32_t)C.sliding_window : 0u;
                    uint32_t span_est = (win > 0u) ? std::min((uint32_t)pos0 + 1u, win) : ((uint32_t)pos0 + 1u);
                    if (B == 1 && span_est >= 256u && hd <= 128u) {
                        uint32_t g_mul = std::max(1u, nq / std::max(1u, nkv));
                        bool use_4q = ((g_mul % 4u) == 0u && (nq % 4u) == 0u);
                        uint32_t sp = ATTN_SPLIT_S;
                        AttnPC pc{layer_kv_i8, layer_kv_sc,
                                  1u, (uint32_t)pos0, nq, nkv, hd, rd, kv.kv_max_slots[li], win,
                                  LW.has_qk_norm ? 1u : 0u, C.has_q_gate ? 1u : 0u, opw, sp,
                                  C.rms_norm_eps, theta, asc, 0.0f};
                        [enc setComputePipelineState:(use_4q ? mctx.pso_attn_gqa_sp4 : mctx.pso_attn_gqa_sp1)];
                        [enc setBuffer:buf_q offset:0 atIndex:0];
                        [enc setBuffer:(LW.q_norm ? LW.q_norm : buf_q) offset:0 atIndex:1];
                        [enc setBuffer:kv.kv_k_i8 offset:0 atIndex:2];
                        [enc setBuffer:kv.kv_v_i8 offset:0 atIndex:3];
                        [enc setBuffer:kv.kv_k_sc offset:0 atIndex:4];
                        [enc setBuffer:kv.kv_v_sc offset:0 atIndex:5];
                        [enc setBuffer:buf_attn_po offset:0 atIndex:6];
                        [enc setBuffer:buf_attn_pml offset:0 atIndex:7];
                        [enc setBytes:&pc length:sizeof(pc) atIndex:8];
                        NSUInteger gx = use_4q ? (NSUInteger)(nq / 4u) : (NSUInteger)nq;
                        [enc dispatchThreadgroups:MTLSizeMake(gx, (NSUInteger)sp, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:mctx.pso_attn_gqa_red];
                        [enc setBuffer:buf_attn_po offset:0 atIndex:0];
                        [enc setBuffer:buf_attn_pml offset:0 atIndex:1];
                        [enc setBuffer:buf_g offset:0 atIndex:2];
                        [enc setBuffer:buf_aout offset:0 atIndex:3];
                        [enc setBytes:&pc length:sizeof(pc) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        uint32_t g_mul = std::max(1u, nq / std::max(1u, nkv));
                        bool use_shared_kv = (mctx.has_metal4 && B >= 2 && B <= METAL_MAX_PF_B &&
                                              hd == 128u && (nq % 4u) == 0u && (g_mul % 4u) == 0u &&
                                              kv.kv_max_slots[li] >= 128u &&
                                              (win > 0u || ((uint32_t)pos0 + (uint32_t)B) <= kv.kv_max_slots[li]));
                        bool use_b4q = (B >= 2 && (nq % 4u) == 0u && (g_mul % 4u) == 0u && hd <= 128u);
                        AttnPC pc{layer_kv_i8, layer_kv_sc,
                                  (uint32_t)B, (uint32_t)pos0, nq, nkv, hd, rd, kv.kv_max_slots[li], win,
                                  LW.has_qk_norm ? 1u : 0u, C.has_q_gate ? 1u : 0u, opw, 0u,
                                  C.rms_norm_eps, theta, asc, 0.0f};
                        if (use_shared_kv) {
                            uint32_t b_span = (win > 0u) ? std::min((uint32_t)pos0 + (uint32_t)B, win)
                                                         : ((uint32_t)pos0 + (uint32_t)B);
                            uint32_t sp = 1u;
                            if (B > METAL_MAX_B) {
                                sp = (b_span < 4096u) ? 1u : ((b_span < 16384u) ? 2u : 4u);
                            } else {
                                sp = (b_span < 2048u) ? 1u
                                   : ((b_span < 8192u) ? 2u
                                   : ((b_span < 16384u) ? 4u : 8u));
                            }
                            sp = std::min(sp, ATTN_BATCH_MAX_SP);
                            pc._pad = sp;
                            uint32_t nb = ((uint32_t)B + 3u) >> 2u;
                            TreeSpecPC empty_tree{};
                            const TreeSpecPC* tp = use_tree ? tree_pc : &empty_tree;
                            [enc setComputePipelineState:mctx.pso_attn_gqa_shared_kv_b16];
                            [enc setBuffer:buf_q offset:0 atIndex:0];
                            [enc setBuffer:buf_g offset:0 atIndex:1];
                            [enc setBuffer:(LW.q_norm ? LW.q_norm : buf_q) offset:0 atIndex:2];
                            [enc setBuffer:kv.kv_k_i8 offset:0 atIndex:3];
                            [enc setBuffer:kv.kv_v_i8 offset:0 atIndex:4];
                            [enc setBuffer:kv.kv_k_sc offset:0 atIndex:5];
                            [enc setBuffer:kv.kv_v_sc offset:0 atIndex:6];
                            [enc setBuffer:buf_aout offset:0 atIndex:7];
                            [enc setBuffer:buf_attn_po_b offset:0 atIndex:8];
                            [enc setBuffer:buf_attn_pml_b offset:0 atIndex:9];
                            [enc setBytes:&pc length:sizeof(pc) atIndex:10];
                            [enc setBytes:tp length:sizeof(TreeSpecPC) atIndex:11];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nq / 4u) * nb), (NSUInteger)sp, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            if (sp > 1u) {
                                [enc setComputePipelineState:mctx.pso_attn_gqa_shared_kv_red];
                                [enc setBuffer:buf_attn_po_b offset:0 atIndex:0];
                                [enc setBuffer:buf_attn_pml_b offset:0 atIndex:1];
                                [enc setBuffer:buf_g offset:0 atIndex:2];
                                [enc setBuffer:buf_aout offset:0 atIndex:3];
                                [enc setBytes:&pc length:sizeof(pc) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(nq / 4u), (NSUInteger)B, 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        } else if (use_b4q) {
                            TreeSpecPC empty_tree{};
                            const TreeSpecPC* tp = use_tree ? tree_pc : &empty_tree;
                            [enc setComputePipelineState:mctx.pso_attn_gqa_batch_4q];
                            [enc setBuffer:buf_q offset:0 atIndex:0];
                            [enc setBuffer:buf_g offset:0 atIndex:1];
                            [enc setBuffer:(LW.q_norm ? LW.q_norm : buf_q) offset:0 atIndex:2];
                            [enc setBuffer:kv.kv_k_i8 offset:0 atIndex:3];
                            [enc setBuffer:kv.kv_v_i8 offset:0 atIndex:4];
                            [enc setBuffer:kv.kv_k_sc offset:0 atIndex:5];
                            [enc setBuffer:kv.kv_v_sc offset:0 atIndex:6];
                            [enc setBuffer:buf_aout offset:0 atIndex:7];
                            [enc setBytes:&pc length:sizeof(pc) atIndex:8];
                            [enc setBytes:tp length:sizeof(TreeSpecPC) atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(nq / 4u), (NSUInteger)B, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [enc setComputePipelineState:(use_tree ? mctx.pso_attn_gqa_tree : mctx.pso_attn_gqa)];
                            [enc setBuffer:buf_q offset:0 atIndex:0];
                            [enc setBuffer:buf_g offset:0 atIndex:1];
                            [enc setBuffer:(LW.q_norm ? LW.q_norm : buf_q) offset:0 atIndex:2];
                            [enc setBuffer:kv.kv_k_i8 offset:0 atIndex:3];
                            [enc setBuffer:kv.kv_v_i8 offset:0 atIndex:4];
                            [enc setBuffer:kv.kv_k_sc offset:0 atIndex:5];
                            [enc setBuffer:kv.kv_v_sc offset:0 atIndex:6];
                            [enc setBuffer:buf_aout offset:0 atIndex:7];
                            [enc setBytes:&pc length:sizeof(pc) atIndex:8];
                            if (use_tree) [enc setBytes:tree_pc length:sizeof(TreeSpecPC) atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(B * (int)nq), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    }
                }

                // O-Proj + Post-Attn Norm + Fused Residual Add (saves 52 vec_ops dispatches when !has_post_norms!)
                const bool has_pa_norm = (LW.has_post_norms && LW.post_attn_ln != nil);
                if (LW.wo.fmt == 3) {
                    run_fwht(buf_aout, buf_aout_rot, (uint32_t)(B * (int)nq * (int)hd));
                    run_mat(LW.wo, buf_aout_rot, has_pa_norm ? buf_sub : buf_x, has_pa_norm ? 0u : 1u);
                } else {
                    run_mat(LW.wo, buf_aout, has_pa_norm ? buf_sub : buf_x, has_pa_norm ? 0u : 1u);
                }
                if (has_pa_norm) {
                    run_rmsnorm(buf_sub, LW.post_attn_ln, buf_sub, post_eps);
                    run_vec(buf_x, buf_sub, (uint32_t)(B * H), 2u);
                }

                // Pre-MLP Norm (fused RMSNorm + FWHT-128 saves 52 DRAM round-trips per step!)
                if (LW.k_warm > 0 && h_mod128) {
                    run_rmsnorm_fwht(buf_x, LW.pre_ff_ln, buf_xn, buf_xn_rot, C.rms_norm_eps, LW.k_hot > 0 ? 1u : 0u);
                } else {
                    run_rmsnorm(buf_x, LW.pre_ff_ln, buf_xn, C.rms_norm_eps);
                    if (LW.k_warm > 0) run_fwht(buf_xn, buf_xn_rot, (uint32_t)(B * H));
                }

                // 2-Tier MLP: Hot Q4 + Warm SoA S3_G128 (or opt-in S2)
                uint32_t sub_add = 0u;
                if (LW.k_hot > 0) {
                    if (B == 1 && LW.mlp_hot_g.fmt == 4 && LW.mlp_hot_u.fmt == 4) {
                        HotGuPC hpc{LW.mlp_hot_g.q_off, LW.mlp_hot_g.s_off,
                                    LW.mlp_hot_u.q_off, LW.mlp_hot_u.s_off,
                                    (uint32_t)LW.k_hot, (uint32_t)H, act_mode, 0u};
                        [enc setComputePipelineState:mctx.pso_gemv_q4_gu];
                        [enc setBuffer:model.q_slabs[LW.mlp_hot_g.slab_id] offset:0 atIndex:0];
                        [enc setBuffer:model.s_slabs[LW.mlp_hot_g.slab_id] offset:0 atIndex:1];
                        [enc setBuffer:model.q_slabs[LW.mlp_hot_u.slab_id] offset:0 atIndex:2];
                        [enc setBuffer:model.s_slabs[LW.mlp_hot_u.slab_id] offset:0 atIndex:3];
                        [enc setBuffer:buf_xn offset:0 atIndex:4];
                        [enc setBuffer:buf_h_hot offset:0 atIndex:5];
                        [enc setBytes:&hpc length:sizeof(hpc) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(((uint32_t)LW.k_hot + 3u) / 4u), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        run_mat(LW.mlp_hot_g, buf_xn, buf_h_hot);
                        run_mat(LW.mlp_hot_u, buf_xn, buf_u_hot);
                        run_vec(buf_h_hot, buf_u_hot, (uint32_t)(B * LW.k_hot), act_mode);
                    }
                    run_mat(LW.mlp_hot_d, buf_h_hot, buf_sub, 0u);
                    sub_add = 1u;
                }
                if (LW.k_warm > 0) {
                    static const bool force_u3b_mode = []() -> bool {
                        const char* s = std::getenv("OROCHI_CASCADE_MODE");
                        return s && std::strcmp(s, "u3b") == 0;
                    }();
                    static const float env_ema_alpha = []() -> float {
                        if (const char* s = std::getenv("OROCHI_EMA_ALPHA")) {
                            float v = std::strtof(s, nullptr);
                            if (v >= 0.0f && v <= 0.8f) return v;
                        }
                        return 0.25f;
                    }();

                    if (B == 1 && has_hi1_popcnt && !force_u3b_mode && active_cascade_pct < 100 &&
                        LW.mlp_warm_g.fmt == 3 && LW.mlp_warm_u.fmt == 3 && LW.mlp_warm_d.fmt == 3) {
                        // Case 1A: Zero-Extra-RAM 1-Bit hi_plane Popcount (136+ GB/s) + Moving Markov EMA
                        //        + Inverted Layer-Adaptive (K1, K2) + Stage-2b Exact |h| Pruning!
                        const uint32_t kw_u = (uint32_t)LW.k_warm;
                        const uint32_t ngrp = (uint32_t)H >> 7u;
                        const uint32_t ema_off = (uint32_t)((size_t)li * (size_t)kw_stride);
                        uint32_t k1 = kw_u, k2 = kw_u;
                        compute_cascade_k1_k2(li, C.num_hidden_layers, kw_u, active_cascade_pct, k1, k2);

                        // Optimal Bandwidth-Quality Crossover (100% Model-Agnostic):
                        //   k1 < 32%  -> H2_nosz 1-bit popcount (0.62 + 2*k1 mats, beats H4 in speed & energy!)
                        //   k1 >= 32% -> H4_u3b 3-bit W_up + EMA (1.00 + k1 mats, SAME bytes & +8% higher L26 energy!)
                        static const bool disable_h4_mid = (std::getenv("OROCHI_NO_H4_MID") != nullptr);
                        const bool use_h4_mid = (!disable_h4_mid && (uint64_t)k1 * 100ULL >= (uint64_t)kw_u * 32ULL);

                        if (use_h4_mid) {
                            run_mat(LW.mlp_warm_u, buf_xn_rot, buf_u_warm);
                            {
                                TopkEmaPC tpc{kw_u, k1, ema_off, 1u, ema_warm ? env_ema_alpha : 0.0f, 0.0f, 0.0f, 0.0f};
                                [enc setComputePipelineState:mctx.pso_topk_ema_1tg];
                                [enc setBuffer:buf_u_warm offset:0 atIndex:0];
                                [enc setBuffer:buf_ema offset:0 atIndex:1];
                                [enc setBuffer:buf_act_ids offset:0 atIndex:2];
                                [enc setBuffer:buf_u_act offset:0 atIndex:3];
                                [enc setBytes:&tpc length:sizeof(tpc) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                            }
                            {
                                SparseGatePC gpc{LW.mlp_warm_g.q_off, LW.mlp_warm_g.hi_off, LW.mlp_warm_g.s_off,
                                                 LW.mlp_warm_g.M, LW.mlp_warm_g.K, k1, act_mode};
                                [enc setComputePipelineState:mctx.pso_gemv_s3_sp_gate];
                                [enc setBuffer:model.q_slabs[LW.mlp_warm_g.slab_id] offset:0 atIndex:0];
                                [enc setBuffer:model.s_slabs[LW.mlp_warm_g.slab_id] offset:0 atIndex:1];
                                [enc setBuffer:buf_xn_rot offset:0 atIndex:2];
                                [enc setBuffer:buf_u_act offset:0 atIndex:3];
                                [enc setBuffer:buf_h_warm offset:0 atIndex:4];
                                [enc setBuffer:buf_act_ids offset:0 atIndex:5];
                                [enc setBytes:&gpc length:sizeof(gpc) atIndex:6];
                                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((k1 + 15u) / 16u), 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        } else {
                            {
                                QuantX4PC qpc{(uint32_t)H, 3.0f};
                                [enc setComputePipelineState:mctx.pso_quant_x_bs4];
                                [enc setBuffer:buf_xn_rot offset:0 atIndex:0];
                                [enc setBuffer:buf_x_planes offset:0 atIndex:1];
                                [enc setBuffer:buf_x_sc offset:0 atIndex:2];
                                [enc setBytes:&qpc length:sizeof(qpc) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ngrp, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            }
                            {
                                GuHi1PC hpc{LW.mlp_warm_g.hi_off, LW.mlp_warm_u.hi_off,
                                            kw_u, ngrp, ema_off, act_mode};
                                [enc setComputePipelineState:mctx.pso_gu_popcnt4_nosz];
                                [enc setBuffer:model.q_slabs[LW.mlp_warm_g.slab_id] offset:0 atIndex:0];
                                [enc setBuffer:model.q_slabs[LW.mlp_warm_u.slab_id] offset:0 atIndex:1];
                                [enc setBuffer:buf_row_sc_g offset:0 atIndex:2];
                                [enc setBuffer:buf_row_sc_u offset:0 atIndex:3];
                                [enc setBuffer:buf_x_planes offset:0 atIndex:4];
                                [enc setBuffer:buf_x_sc offset:0 atIndex:5];
                                [enc setBuffer:buf_u_warm offset:0 atIndex:6];
                                [enc setBytes:&hpc length:sizeof(hpc) atIndex:7];
                                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((kw_u + 7u) / 8u), 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                            {
                                TopkEmaPC tpc{kw_u, k1, ema_off, 0u, ema_warm ? env_ema_alpha : 0.0f, 0.0f, 0.0f, 0.0f};
                                [enc setComputePipelineState:mctx.pso_topk_ema_1tg];
                                [enc setBuffer:buf_u_warm offset:0 atIndex:0];
                                [enc setBuffer:buf_ema offset:0 atIndex:1];
                                [enc setBuffer:buf_act_ids offset:0 atIndex:2];
                                [enc setBuffer:buf_u_act offset:0 atIndex:3];
                                [enc setBytes:&tpc length:sizeof(tpc) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                            }
                            {
                                SparseGuPC spc{LW.mlp_warm_g.q_off, LW.mlp_warm_g.hi_off, LW.mlp_warm_g.s_off,
                                               LW.mlp_warm_u.q_off, LW.mlp_warm_u.hi_off, LW.mlp_warm_u.s_off,
                                               kw_u, (uint32_t)H, k1, act_mode};
                                [enc setComputePipelineState:mctx.pso_gemv_s3_sp_gu];
                                [enc setBuffer:model.q_slabs[LW.mlp_warm_g.slab_id] offset:0 atIndex:0];
                                [enc setBuffer:model.s_slabs[LW.mlp_warm_g.slab_id] offset:0 atIndex:1];
                                [enc setBuffer:model.q_slabs[LW.mlp_warm_u.slab_id] offset:0 atIndex:2];
                                [enc setBuffer:model.s_slabs[LW.mlp_warm_u.slab_id] offset:0 atIndex:3];
                                [enc setBuffer:buf_xn_rot offset:0 atIndex:4];
                                [enc setBuffer:buf_act_ids offset:0 atIndex:5];
                                [enc setBuffer:buf_h_warm offset:0 atIndex:6];
                                [enc setBytes:&spc length:sizeof(spc) atIndex:7];
                                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((k1 + 7u) / 8u), 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        }

                        // Stage 2b: Fused Causal Moving Markov EMA Update + Exact |h| Pruning (K1 -> K2)
                        {
                            ExactHEmaPC epc{kw_u, k1, k2, ema_off, 0.70f, 0.30f, 1u, 1u};
                            [enc setComputePipelineState:mctx.pso_topk_exact_h_ema];
                            [enc setBuffer:buf_h_warm offset:0 atIndex:0];
                            [enc setBuffer:buf_act_ids offset:0 atIndex:1];
                            [enc setBuffer:buf_ema offset:0 atIndex:2];
                            [enc setBuffer:buf_act_ids2 offset:0 atIndex:3];
                            [enc setBuffer:buf_h_act2 offset:0 atIndex:4];
                            [enc setBytes:&epc length:sizeof(epc) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                        }

                        // Stage 3: Coalesced Sparse Transposed W_down_T on exact K2 survivors + FWHT-128
                        {
                            bool pruned_k2 = (k2 < k1);
                            id<MTLBuffer> d_ids = pruned_k2 ? buf_act_ids2 : buf_act_ids;
                            id<MTLBuffer> d_h   = pruned_k2 ? buf_h_act2   : buf_h_warm;
                            uint32_t      d_k   = pruned_k2 ? k2           : k1;
                            const bool fuse_ff_res = (!LW.has_post_norms || !LW.post_ff_ln) && (sub_add == 0u);

                            DownPartPC dpc{LW.mlp_warm_d.q_off, LW.mlp_warm_d.hi_off, LW.mlp_warm_d.s_off,
                                           kw_u, (uint32_t)H, d_k, DOWN_MAX_SPLIT_K, 1u, fuse_ff_res ? 1u : sub_add};
                            NSUInteger gx = (NSUInteger)((((uint32_t)H >> 5) + 255u) / 256u);
                            [enc setComputePipelineState:mctx.pso_gemv_s3_sp_down_p];
                            [enc setBuffer:model.q_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:0];
                            [enc setBuffer:model.s_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:1];
                            [enc setBuffer:d_h offset:0 atIndex:2];
                            [enc setBuffer:buf_down_part offset:0 atIndex:3];
                            [enc setBuffer:d_ids offset:0 atIndex:4];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(gx, (NSUInteger)DOWN_MAX_SPLIT_K, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [enc setComputePipelineState:mctx.pso_reduce_fwht128];
                            [enc setBuffer:buf_down_part offset:0 atIndex:0];
                            [enc setBuffer:(fuse_ff_res ? buf_x : buf_sub) offset:0 atIndex:1];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((uint32_t)H >> 7), 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            if (fuse_ff_res) sub_add = 2u; // sentinel: already added to buf_x!
                        }
                    } else if (B == 1 && model.down_is_transposed && active_cascade_pct < 100 &&
                               LW.mlp_warm_g.fmt == 3 && LW.mlp_warm_u.fmt == 3 && LW.mlp_warm_d.fmt == 3) {
                        // Case 1B: Fallback |u[j]| 3-bit Cascade (OROCHI_CASCADE_MODE=u3b or H > 16384)
                        const uint32_t kw_u = (uint32_t)LW.k_warm;
                        const uint32_t k_act = std::clamp(
                            (uint32_t)std::lround((double)kw_u * (double)active_cascade_pct / 100.0),
                            std::min(64u, kw_u), kw_u);

                        run_mat(LW.mlp_warm_u, buf_xn_rot, buf_u_warm);
                        {
                            TopkAbsUPC tpc{kw_u, k_act, 0u, 0u};
                            [enc setComputePipelineState:mctx.pso_topk_abs_u];
                            [enc setBuffer:buf_u_warm offset:0 atIndex:0];
                            [enc setBuffer:buf_act_ids offset:0 atIndex:1];
                            [enc setBuffer:buf_u_act offset:0 atIndex:2];
                            [enc setBytes:&tpc length:sizeof(tpc) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                        }
                        {
                            SparseGatePC gpc{LW.mlp_warm_g.q_off, LW.mlp_warm_g.hi_off, LW.mlp_warm_g.s_off,
                                             LW.mlp_warm_g.M, LW.mlp_warm_g.K, k_act, act_mode};
                            [enc setComputePipelineState:mctx.pso_gemv_s3_sp_gate];
                            [enc setBuffer:model.q_slabs[LW.mlp_warm_g.slab_id] offset:0 atIndex:0];
                            [enc setBuffer:model.s_slabs[LW.mlp_warm_g.slab_id] offset:0 atIndex:1];
                            [enc setBuffer:buf_xn_rot offset:0 atIndex:2];
                            [enc setBuffer:buf_u_act offset:0 atIndex:3];
                            [enc setBuffer:buf_h_warm offset:0 atIndex:4];
                            [enc setBuffer:buf_act_ids offset:0 atIndex:5];
                            [enc setBytes:&gpc length:sizeof(gpc) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((k_act + 15u) / 16u), 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        {
                            DownPartPC dpc{LW.mlp_warm_d.q_off, LW.mlp_warm_d.hi_off, LW.mlp_warm_d.s_off,
                                           kw_u, (uint32_t)H, k_act, DOWN_MAX_SPLIT_K, 1u, sub_add};
                            NSUInteger gx = (NSUInteger)((((uint32_t)H >> 5) + 255u) / 256u);
                            [enc setComputePipelineState:mctx.pso_gemv_s3_sp_down_p];
                            [enc setBuffer:model.q_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:0];
                            [enc setBuffer:model.s_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:1];
                            [enc setBuffer:buf_h_warm offset:0 atIndex:2];
                            [enc setBuffer:buf_down_part offset:0 atIndex:3];
                            [enc setBuffer:buf_act_ids offset:0 atIndex:4];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(gx, (NSUInteger)DOWN_MAX_SPLIT_K, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [enc setComputePipelineState:mctx.pso_reduce_fwht128];
                            [enc setBuffer:buf_down_part offset:0 atIndex:0];
                            [enc setBuffer:buf_sub offset:0 atIndex:1];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((uint32_t)H >> 7), 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        }
                    } else if (B >= 2 && !skip_lm && !has_dflash && active_cascade_pct < 100 && model.down_is_transposed &&
                               LW.mlp_warm_g.fmt == 3 && LW.mlp_warm_u.fmt == 3 && LW.mlp_warm_d.fmt == 3 &&
                               li >= 2 && li < L - 2) {
                        // Case 1C: Batched B=2..16 Union-Active H4_u3b Sparse Verify (exact 3-bit W_up + exact |h| pruning!)
                        const uint32_t kw_u = (uint32_t)LW.k_warm;
                        static const int env_uk1 = []() -> int {
                            if (const char* s = std::getenv("OROCHI_UNION_K1")) return std::atoi(s);
                            return 0;
                        }();
                        static const int env_uk2 = []() -> int {
                            if (const char* s = std::getenv("OROCHI_UNION_K2")) return std::atoi(s);
                            return 0;
                        }();
                        int k1_pct = (env_uk1 > 0) ? std::clamp(env_uk1, 20, 100)
                                                   : std::clamp(active_cascade_pct + 15, 35, 65);
                        int k2_pct = (env_uk2 > 0) ? std::clamp(env_uk2, 15, k1_pct)
                                                   : std::clamp((k1_pct * 78) / 100, 28, k1_pct);
                        const uint32_t k1 = std::clamp((uint32_t)std::lround((double)kw_u * k1_pct / 100.0), std::min(128u, kw_u), kw_u);
                        const uint32_t k2 = std::clamp((uint32_t)std::lround((double)kw_u * k2_pct / 100.0), std::min(128u, k1), k1);
                        const uint32_t sk = (B <= 8) ? 8u : 4u;

                        run_mat(LW.mlp_warm_u, buf_xn_rot, buf_u_warm);
                        {
                            TopkUnionPC tpc{kw_u, k1, (uint32_t)B, 0u};
                            [enc setComputePipelineState:mctx.pso_topk_union_u_1tg];
                            [enc setBuffer:buf_u_warm offset:0 atIndex:0];
                            [enc setBuffer:buf_act_ids offset:0 atIndex:1];
                            [enc setBuffer:buf_h_warm_rot offset:0 atIndex:2];
                            [enc setBytes:&tpc length:sizeof(tpc) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                        }
                        {
                            SparseGateBatchPC gpc{LW.mlp_warm_g.q_off, LW.mlp_warm_g.hi_off, LW.mlp_warm_g.s_off,
                                                  kw_u, (uint32_t)H, k1, act_mode, 0u};
                            [enc setComputePipelineState:mctx.pso_gemm_s3_sparse_act[B]];
                            [enc setBuffer:model.q_slabs[LW.mlp_warm_g.slab_id] offset:0 atIndex:0];
                            [enc setBuffer:model.s_slabs[LW.mlp_warm_g.slab_id] offset:0 atIndex:1];
                            [enc setBuffer:buf_xn_rot offset:0 atIndex:2];
                            [enc setBuffer:buf_act_ids offset:0 atIndex:3];
                            [enc setBuffer:buf_h_warm_rot offset:0 atIndex:4];
                            [enc setBuffer:buf_h_warm offset:0 atIndex:5];
                            [enc setBytes:&gpc length:sizeof(gpc) atIndex:6];
                            NSUInteger ng = (NSUInteger)((k1 + mctx.gemm_s3_sparse_mtile - 1u) / mctx.gemm_s3_sparse_mtile);
                            [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake((NSUInteger)mctx.gemm_s3_sparse_tpg, 1, 1)];
                        }
                        {
                            TopkUnionPC tpc{k1, k2, (uint32_t)B, 0u};
                            [enc setComputePipelineState:mctx.pso_topk_union_h_1tg];
                            [enc setBuffer:buf_h_warm offset:0 atIndex:0];
                            [enc setBuffer:buf_act_ids offset:0 atIndex:1];
                            [enc setBuffer:buf_act_ids2 offset:0 atIndex:2];
                            [enc setBuffer:buf_h_warm_rot offset:0 atIndex:3];
                            [enc setBytes:&tpc length:sizeof(tpc) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                        }
                        {
                            const bool fuse_ff_res = (!LW.has_post_norms || !LW.post_ff_ln) && (sub_add == 0u);
                            DownBatchPartPC dpc{LW.mlp_warm_d.q_off, LW.mlp_warm_d.hi_off, LW.mlp_warm_d.s_off,
                                                kw_u, (uint32_t)H, (uint32_t)B, k2, sk, 1u, fuse_ff_res ? 1u : sub_add, 0u};
                            [enc setComputePipelineState:mctx.pso_gemm_s3_down_t_part[B]];
                            [enc setBuffer:model.q_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:0];
                            [enc setBuffer:model.s_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:1];
                            [enc setBuffer:buf_h_warm_rot offset:0 atIndex:2];
                            [enc setBuffer:buf_down_part offset:0 atIndex:3];
                            [enc setBuffer:buf_act_ids2 offset:0 atIndex:4];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((uint32_t)H >> 7), (NSUInteger)sk, 1)
                                threadsPerThreadgroup:MTLSizeMake((NSUInteger)mctx.down_t_part_tpg, 1, 1)];

                            [enc setComputePipelineState:mctx.pso_reduce_fwht128_batch];
                            [enc setBuffer:buf_down_part offset:0 atIndex:0];
                            [enc setBuffer:(fuse_ff_res ? buf_x : buf_sub) offset:0 atIndex:1];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((uint32_t)H >> 7), (NSUInteger)B, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            if (fuse_ff_res) sub_add = 2u;
                        }
                    } else if (model.down_is_transposed) {
                        // Case 2: Dense transposed W_down (prefill B>=1, Dense 100% verify B>=2, boundary layers, or B=1 Dense)
                        const uint32_t kw_u = (uint32_t)LW.k_warm;
                        run_mat(LW.mlp_warm_g, buf_xn_rot, buf_h_warm);
                        run_mat(LW.mlp_warm_u, buf_xn_rot, buf_u_warm);
                        run_vec(buf_h_warm, buf_u_warm, (uint32_t)(B * LW.k_warm), act_mode);

                        // Causally warm-initialize Moving Markov EMA (skip when DFlash-2 or multi-slot is active!)
                        if (has_hi1_popcnt && buf_ema && !has_dflash && kv.num_slots == 1) {
                            ExactHEmaPC epc{kw_u, kw_u, kw_u, (uint32_t)((size_t)li * (size_t)kw_stride),
                                            0.70f, 0.30f, 1u, (uint32_t)B};
                            [enc setComputePipelineState:mctx.pso_ema_dense_1tg];
                            [enc setBuffer:buf_h_warm offset:0 atIndex:0];
                            [enc setBuffer:buf_ema offset:0 atIndex:1];
                            [enc setBytes:&epc length:sizeof(epc) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                        }

                        if (B == 1) {
                            const bool fuse_ff_res = (!LW.has_post_norms || !LW.post_ff_ln) && (sub_add == 0u);
                            DownPartPC dpc{LW.mlp_warm_d.q_off, LW.mlp_warm_d.hi_off, LW.mlp_warm_d.s_off,
                                           kw_u, (uint32_t)H, kw_u, DOWN_MAX_SPLIT_K, 0u, fuse_ff_res ? 1u : sub_add};
                            NSUInteger gx = (NSUInteger)((((uint32_t)H >> 5) + 255u) / 256u);
                            [enc setComputePipelineState:mctx.pso_gemv_s3_sp_down_p];
                            [enc setBuffer:model.q_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:0];
                            [enc setBuffer:model.s_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:1];
                            [enc setBuffer:buf_h_warm offset:0 atIndex:2];
                            [enc setBuffer:buf_down_part offset:0 atIndex:3];
                            [enc setBuffer:buf_act_ids offset:0 atIndex:4];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(gx, (NSUInteger)DOWN_MAX_SPLIT_K, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [enc setComputePipelineState:mctx.pso_reduce_fwht128];
                            [enc setBuffer:buf_down_part offset:0 atIndex:0];
                            [enc setBuffer:(fuse_ff_res ? buf_x : buf_sub) offset:0 atIndex:1];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((uint32_t)H >> 7), 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            if (fuse_ff_res) sub_add = 2u;
                        } else if (B > METAL_MAX_B) {
                            // B=17..64 Metal 4 Fast Prefill Split-K W_down_T (sk=2, ~114 tok/s prefill!) + Fused Residual Add!
                            const uint32_t sk = 2u;
                            const bool fuse_ff_res = (!LW.has_post_norms || !LW.post_ff_ln) && (sub_add == 0u);
                            DownBatchPartPC dpc{LW.mlp_warm_d.q_off, LW.mlp_warm_d.hi_off, LW.mlp_warm_d.s_off,
                                                kw_u, (uint32_t)H, (uint32_t)B, kw_u, sk, 0u, fuse_ff_res ? 1u : sub_add, 0u};
                            [enc setComputePipelineState:mctx.pso_gemm_s3_down_t_pf64];
                            [enc setBuffer:model.q_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:0];
                            [enc setBuffer:model.s_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:1];
                            [enc setBuffer:buf_h_warm offset:0 atIndex:2];
                            [enc setBuffer:buf_down_part offset:0 atIndex:3];
                            [enc setBuffer:buf_act_ids offset:0 atIndex:4];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((uint32_t)H >> 7), (NSUInteger)sk, 1)
                                threadsPerThreadgroup:MTLSizeMake((NSUInteger)mctx.down_t_pf64_tpg, 1, 1)];

                            [enc setComputePipelineState:mctx.pso_reduce_fwht128_batch];
                            [enc setBuffer:buf_down_part offset:0 atIndex:0];
                            [enc setBuffer:(fuse_ff_res ? buf_x : buf_sub) offset:0 atIndex:1];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((uint32_t)H >> 7), (NSUInteger)B, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            if (fuse_ff_res) sub_add = 2u;
                        } else {
                            // Fast Split-K sg4 W_down_T (1.77x faster than legacy 52-TG down_T!) + Fused Residual Add!
                            const uint32_t sk = (B <= 8) ? 8u : 4u;
                            const bool fuse_ff_res = (!LW.has_post_norms || !LW.post_ff_ln) && (sub_add == 0u);
                            DownBatchPartPC dpc{LW.mlp_warm_d.q_off, LW.mlp_warm_d.hi_off, LW.mlp_warm_d.s_off,
                                                kw_u, (uint32_t)H, (uint32_t)B, kw_u, sk, 0u, fuse_ff_res ? 1u : sub_add, 0u};
                            [enc setComputePipelineState:mctx.pso_gemm_s3_down_t_part[B]];
                            [enc setBuffer:model.q_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:0];
                            [enc setBuffer:model.s_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:1];
                            [enc setBuffer:buf_h_warm offset:0 atIndex:2];
                            [enc setBuffer:buf_down_part offset:0 atIndex:3];
                            [enc setBuffer:buf_act_ids offset:0 atIndex:4];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((uint32_t)H >> 7), (NSUInteger)sk, 1)
                                threadsPerThreadgroup:MTLSizeMake((NSUInteger)mctx.down_t_part_tpg, 1, 1)];

                            [enc setComputePipelineState:mctx.pso_reduce_fwht128_batch];
                            [enc setBuffer:buf_down_part offset:0 atIndex:0];
                            [enc setBuffer:(fuse_ff_res ? buf_x : buf_sub) offset:0 atIndex:1];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((uint32_t)H >> 7), (NSUInteger)B, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            if (fuse_ff_res) sub_add = 2u;
                        }
                    } else {
                        // Case 3: Legacy non-transposed W_down (.orom3 / --warm 2)
                        run_mat(LW.mlp_warm_g, buf_xn_rot, buf_h_warm);
                        run_mat(LW.mlp_warm_u, buf_xn_rot, buf_u_warm);
                        run_act_fwht(buf_h_warm, buf_u_warm, buf_h_warm_rot, (uint32_t)(B * LW.k_warm), act_mode);
                        run_mat(LW.mlp_warm_d, buf_h_warm_rot, buf_sub, sub_add);
                    }
                }

                // Post-FFW Norm + Residual Add (skip when already fused directly into buf_x!)
                if (sub_add != 2u) {
                    if (LW.has_post_norms && LW.post_ff_ln) run_rmsnorm(buf_sub, LW.post_ff_ln, buf_sub, post_eps);
                    run_vec(buf_x, buf_sub, (uint32_t)(B * H), 2u);
                }
                run_tap(li);
                // Split monolithic 52-layer command buffer every 8 layers (~30ms slices) with zero CPU wait
                // so macOS WindowServer composites the desktop smoothly instead of freezing during long runs!
                if (((li + 1) & 7) == 0 && (li + 1) < L) {
                    [enc endEncoding];
                    [cb commit];
                    cb = [mctx.queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                }
            }

            if (!skip_lm && out_dists) {
                run_rmsnorm(buf_x, model.final_norm, buf_xn, C.rms_norm_eps);
                encode_lm_head_topk(enc, mctx, model, buf_xn, B, C.logit_scale, C.final_logit_softcapping);
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            if (!skip_lm && out_dists) {
                for (int b = 0; b < B; ++b) {
                    out_dists[b] = compute_target_dist(model, sampler, b, force_greedy,
                                                       (b > 0) ? (tok_ids + 1) : nullptr, b);
                }
            }
        }
    }

    // TRUE Multi-User Batched GPU Decode: B active independent slots (1..METAL_MAX_B) in ONE Metal command buffer!
    // Every weight projection (QKV, O, Gate/Up/Down, LM Head) dispatches as ONE batched GEMM reading weights ONCE
    // from Unified Memory across all B users; RoPE + KV-store + GQA attention dispatch grid.z = B with isolated
    // per-slot KV slabs (slot_ids[b], slot_pos[b]) -> ZERO cross-slot KV bleed!
    void forward_decode_batch(const MetalContext& mctx, const MetalModel& model, const MetalKVCache& kv,
                              const int* tok_ids, const int* slot_ids, const int* slot_pos, int B,
                              const TokenSampler* const* slot_samplers,
                              TargetDist* out_dists, bool force_greedy = false) {
        if (B <= 0 || !tok_ids || !slot_ids || !slot_pos) return;
        if (B > METAL_MAX_B) B = METAL_MAX_B;

        @autoreleasepool {
            const auto& C = model.cfg;
            const int H = C.hidden_size, L = C.num_hidden_layers;
            const uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
            const float post_eps = (C.post_norm_eps > 0.0f) ? C.post_norm_eps : C.rms_norm_eps;
            const uint32_t act_mode = C.use_gelu ? 1u : 0u;
            const bool h_mod128 = ((H & 127) == 0);

            float* x_ptr = (float*)buf_x.contents;
            for (int b = 0; b < B; ++b) {
                model.lookup_embed_f32(tok_ids[b], x_ptr + (size_t)b * H);
            }

            // Entire multi-user decode step (all L layers + Final Norm + Batched LM Head) in ONE command buffer!
            id<MTLCommandBuffer> cb = [mctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            auto run_rmsnorm = [&](id<MTLBuffer> in_b, id<MTLBuffer> w_b, id<MTLBuffer> out_b, float eps) {
                RmsNormPC pc{(uint32_t)H, w_b ? 1u : 0u, opw, eps, 0u, 0u, 0u, 0u};
                [enc setComputePipelineState:mctx.pso_rmsnorm];
                [enc setBuffer:in_b offset:0 atIndex:0];
                [enc setBuffer:(w_b ? w_b : in_b) offset:0 atIndex:1];
                [enc setBuffer:out_b offset:0 atIndex:2];
                [enc setBytes:&pc length:sizeof(pc) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };

            auto run_rmsnorm_fwht = [&](id<MTLBuffer> in_b, id<MTLBuffer> w_b, id<MTLBuffer> y_norm_b,
                                        id<MTLBuffer> y_rot_b, float eps, uint32_t write_norm) {
                RmsNormPC pc{(uint32_t)H, w_b ? 1u : 0u, opw, eps, 0u, 0u, write_norm, 0u};
                [enc setComputePipelineState:mctx.pso_rmsnorm_fwht];
                [enc setBuffer:in_b offset:0 atIndex:0];
                [enc setBuffer:(w_b ? w_b : in_b) offset:0 atIndex:1];
                [enc setBuffer:y_norm_b offset:0 atIndex:2];
                [enc setBuffer:y_rot_b offset:0 atIndex:3];
                [enc setBytes:&pc length:sizeof(pc) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            auto run_fwht = [&](id<MTLBuffer> in_b, id<MTLBuffer> out_b, uint32_t total_n) {
                FwhtPC pc{total_n, 0u};
                [enc setComputePipelineState:mctx.pso_fwht128];
                [enc setBuffer:in_b offset:0 atIndex:0];
                [enc setBuffer:out_b offset:0 atIndex:1];
                [enc setBytes:&pc length:sizeof(pc) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((total_n + 511u) / 512u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            auto run_act_fwht = [&](id<MTLBuffer> a_b, id<MTLBuffer> b_b, id<MTLBuffer> out_b, uint32_t total_n, uint32_t mode) {
                FwhtPC pc{total_n, mode};
                [enc setComputePipelineState:mctx.pso_act_fwht128];
                [enc setBuffer:a_b offset:0 atIndex:0];
                [enc setBuffer:b_b offset:0 atIndex:1];
                [enc setBuffer:out_b offset:0 atIndex:2];
                [enc setBytes:&pc length:sizeof(pc) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((total_n + 511u) / 512u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            auto run_mat = [&](const SlabRef& ref, id<MTLBuffer> x_b, id<MTLBuffer> y_b, uint32_t add_mode = 0u) {
                MatPC pc{ref.q_off, ref.hi_off, ref.s_off, ref.M, ref.K, (uint32_t)B, ref.M, 0u, ref.K, add_mode, 1.0f};
                id<MTLComputePipelineState> pso = nil;
                NSUInteger ng = 0;
                NSUInteger tpg = 128;
                if (B == 1) {
                    pso = (ref.fmt == 4) ? mctx.pso_gemv_q4 : ((ref.fmt == 3) ? mctx.pso_gemv_s3 : mctx.pso_gemv_s2);
                    ng = (ref.M + 15u) / 16u;
                } else {
                    pso = (ref.fmt == 4) ? mctx.pso_gemm_q4[B] : ((ref.fmt == 3) ? mctx.pso_gemm_s3[B] : mctx.pso_gemm_s2[B]);
                    ng = (ref.M + mctx.gemm_m_tile - 1u) / mctx.gemm_m_tile;
                    tpg = (ref.fmt == 4) ? mctx.gemm_q4_tpg : ((ref.fmt == 3) ? mctx.gemm_s3_tpg : mctx.gemm_s2_tpg);
                }
                [enc setComputePipelineState:pso];
                [enc setBuffer:model.q_slabs[ref.slab_id] offset:0 atIndex:0];
                [enc setBuffer:model.s_slabs[ref.slab_id] offset:0 atIndex:1];
                [enc setBuffer:x_b offset:0 atIndex:2];
                [enc setBuffer:y_b offset:0 atIndex:3];
                [enc setBytes:&pc length:sizeof(pc) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
            };

            auto run_vec = [&](id<MTLBuffer> a_b, id<MTLBuffer> b_b, uint32_t N, uint32_t mode) {
                VecPC pc{N, mode};
                [enc setComputePipelineState:mctx.pso_vec_ops];
                [enc setBuffer:a_b offset:0 atIndex:0];
                [enc setBuffer:b_b offset:0 atIndex:1];
                [enc setBytes:&pc length:sizeof(pc) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };

            MultiSlotPC ms{};
            for (int b = 0; b < B; ++b) {
                ms.slot_ids[b] = (uint32_t)slot_ids[b];
                ms.slot_pos[b] = (uint32_t)slot_pos[b];
            }

            for (int li = 0; li < L; ++li) {
                const auto& LW = model.layers[li];
                const uint32_t nq = (uint32_t)C.num_attention_heads;
                const uint32_t nkv = (uint32_t)LW.n_kv;
                const uint32_t hd = (uint32_t)LW.head_dim;
                const uint32_t rd = (uint32_t)C.layer_rot_dim(li);
                const float theta = C.layer_rope_theta(li);
                const float asc = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)hd));

                ms.slot_stride_i8 = kv.kv_slot_stride_i8[li];
                ms.slot_stride_sc = kv.kv_slot_stride_sc[li];

                // 1. Pre-Attention Norm + Batched QKV Projections (weights read ONCE across all B users!)
                if (LW.wq.fmt == 3 && h_mod128) {
                    run_rmsnorm_fwht(buf_x, LW.in_ln, buf_xn, buf_xn_rot, C.rms_norm_eps, 1u);
                } else {
                    run_rmsnorm(buf_x, LW.in_ln, buf_xn, C.rms_norm_eps);
                }
                id<MTLBuffer> q_in = (LW.wq.fmt == 3) ? buf_xn_rot : buf_xn;
                run_mat(LW.wq, q_in, buf_q);
                if (C.has_q_gate) run_mat(LW.wgate_q, (LW.wgate_q.fmt == 3) ? buf_xn_rot : buf_xn, buf_g);
                run_mat(LW.wk, buf_xn, buf_k);
                run_mat(LW.wv, buf_xn, buf_v);

                // 2. Batched Multi-Slot RoPE + INT8 KV Write (grid.z = B, isolated slot slabs!)
                {
                    KvWritePC pc{kv.kv_off_i8[li], kv.kv_off_sc[li],
                                 (uint32_t)B, 0u, nkv, hd, rd, kv.kv_max_slots[li],
                                 LW.is_sliding ? 1u : 0u, LW.has_qk_norm ? 1u : 0u, opw,
                                 C.has_v_norm ? 1u : 0u, C.rms_norm_eps, theta};
                    [enc setComputePipelineState:mctx.pso_kv_write_slots];
                    [enc setBuffer:buf_k offset:0 atIndex:0];
                    [enc setBuffer:buf_v offset:0 atIndex:1];
                    [enc setBuffer:(LW.k_norm ? LW.k_norm : buf_k) offset:0 atIndex:2];
                    [enc setBuffer:kv.kv_k_i8 offset:0 atIndex:3];
                    [enc setBuffer:kv.kv_v_i8 offset:0 atIndex:4];
                    [enc setBuffer:kv.kv_k_sc offset:0 atIndex:5];
                    [enc setBuffer:kv.kv_v_sc offset:0 atIndex:6];
                    [enc setBytes:&pc length:sizeof(pc) atIndex:7];
                    [enc setBytes:&ms length:sizeof(ms) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nkv, 1, (NSUInteger)B)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // 3. Batched Multi-Slot RoPE + GQA Attention (grid.z = B, Metal 4 NA 4Q + universal 1Q fallback!)
                {
                    uint32_t win = LW.is_sliding ? (uint32_t)C.sliding_window : 0u;
                    uint32_t g_mul = std::max(1u, nq / std::max(1u, nkv));
                    bool use_4q = ((nq % 4u) == 0u && (g_mul % 4u) == 0u && hd <= 128u);
                    AttnPC pc{kv.kv_off_i8[li], kv.kv_off_sc[li],
                              (uint32_t)B, 0u, nq, nkv, hd, rd, kv.kv_max_slots[li], win,
                              LW.has_qk_norm ? 1u : 0u, C.has_q_gate ? 1u : 0u, opw, 0u,
                              C.rms_norm_eps, theta, asc, 0.0f};
                    [enc setComputePipelineState:(use_4q ? mctx.pso_attn_gqa_slots_4q : mctx.pso_attn_gqa_slots_1q)];
                    [enc setBuffer:buf_q offset:0 atIndex:0];
                    [enc setBuffer:buf_g offset:0 atIndex:1];
                    [enc setBuffer:(LW.q_norm ? LW.q_norm : buf_q) offset:0 atIndex:2];
                    [enc setBuffer:kv.kv_k_i8 offset:0 atIndex:3];
                    [enc setBuffer:kv.kv_v_i8 offset:0 atIndex:4];
                    [enc setBuffer:kv.kv_k_sc offset:0 atIndex:5];
                    [enc setBuffer:kv.kv_v_sc offset:0 atIndex:6];
                    [enc setBuffer:buf_aout offset:0 atIndex:7];
                    [enc setBytes:&pc length:sizeof(pc) atIndex:8];
                    [enc setBytes:&ms length:sizeof(ms) atIndex:9];
                    NSUInteger gx = use_4q ? (NSUInteger)(nq / 4u) : (NSUInteger)nq;
                    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, (NSUInteger)B)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // 4. Batched O-Proj + Post-Attn Norm + Residual Add
                const bool has_pa_norm = (LW.has_post_norms && LW.post_attn_ln != nil);
                if (LW.wo.fmt == 3) {
                    run_fwht(buf_aout, buf_aout_rot, (uint32_t)(B * (int)nq * (int)hd));
                    run_mat(LW.wo, buf_aout_rot, has_pa_norm ? buf_sub : buf_x, has_pa_norm ? 0u : 1u);
                } else {
                    run_mat(LW.wo, buf_aout, has_pa_norm ? buf_sub : buf_x, has_pa_norm ? 0u : 1u);
                }
                if (has_pa_norm) {
                    run_rmsnorm(buf_sub, LW.post_attn_ln, buf_sub, post_eps);
                    run_vec(buf_x, buf_sub, (uint32_t)(B * H), 2u);
                }

                // 5. Batched Pre-MLP Norm (+ FWHT-128)
                if (LW.k_warm > 0 && h_mod128) {
                    run_rmsnorm_fwht(buf_x, LW.pre_ff_ln, buf_xn, buf_xn_rot, C.rms_norm_eps, LW.k_hot > 0 ? 1u : 0u);
                } else {
                    run_rmsnorm(buf_x, LW.pre_ff_ln, buf_xn, C.rms_norm_eps);
                    if (LW.k_warm > 0) run_fwht(buf_xn, buf_xn_rot, (uint32_t)(B * H));
                }

                // 6. Batched 2-Tier MLP (Hot Q4 + Dense Warm SoA S3_G128 — zero cross-user sparsity/EMA bleed!)
                uint32_t sub_add = 0u;
                if (LW.k_hot > 0) {
                    if (B == 1 && LW.mlp_hot_g.fmt == 4 && LW.mlp_hot_u.fmt == 4) {
                        HotGuPC hpc{LW.mlp_hot_g.q_off, LW.mlp_hot_g.s_off,
                                    LW.mlp_hot_u.q_off, LW.mlp_hot_u.s_off,
                                    (uint32_t)LW.k_hot, (uint32_t)H, act_mode, 0u};
                        [enc setComputePipelineState:mctx.pso_gemv_q4_gu];
                        [enc setBuffer:model.q_slabs[LW.mlp_hot_g.slab_id] offset:0 atIndex:0];
                        [enc setBuffer:model.s_slabs[LW.mlp_hot_g.slab_id] offset:0 atIndex:1];
                        [enc setBuffer:model.q_slabs[LW.mlp_hot_u.slab_id] offset:0 atIndex:2];
                        [enc setBuffer:model.s_slabs[LW.mlp_hot_u.slab_id] offset:0 atIndex:3];
                        [enc setBuffer:buf_xn offset:0 atIndex:4];
                        [enc setBuffer:buf_h_hot offset:0 atIndex:5];
                        [enc setBytes:&hpc length:sizeof(hpc) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(((uint32_t)LW.k_hot + 3u) / 4u), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        run_mat(LW.mlp_hot_g, buf_xn, buf_h_hot);
                        run_mat(LW.mlp_hot_u, buf_xn, buf_u_hot);
                        run_vec(buf_h_hot, buf_u_hot, (uint32_t)(B * LW.k_hot), act_mode);
                    }
                    run_mat(LW.mlp_hot_d, buf_h_hot, buf_sub, 0u);
                    sub_add = 1u;
                }
                if (LW.k_warm > 0) {
                    const uint32_t kw_u = (uint32_t)LW.k_warm;
                    if (model.down_is_transposed) {
                        run_mat(LW.mlp_warm_g, buf_xn_rot, buf_h_warm);
                        run_mat(LW.mlp_warm_u, buf_xn_rot, buf_u_warm);
                        run_vec(buf_h_warm, buf_u_warm, (uint32_t)(B * LW.k_warm), act_mode);

                        const bool fuse_ff_res = (!LW.has_post_norms || !LW.post_ff_ln) && (sub_add == 0u);
                        if (B == 1) {
                            DownPartPC dpc{LW.mlp_warm_d.q_off, LW.mlp_warm_d.hi_off, LW.mlp_warm_d.s_off,
                                           kw_u, (uint32_t)H, kw_u, DOWN_MAX_SPLIT_K, 0u, fuse_ff_res ? 1u : sub_add};
                            NSUInteger gx = (NSUInteger)((((uint32_t)H >> 5) + 255u) / 256u);
                            [enc setComputePipelineState:mctx.pso_gemv_s3_sp_down_p];
                            [enc setBuffer:model.q_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:0];
                            [enc setBuffer:model.s_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:1];
                            [enc setBuffer:buf_h_warm offset:0 atIndex:2];
                            [enc setBuffer:buf_down_part offset:0 atIndex:3];
                            [enc setBuffer:buf_act_ids offset:0 atIndex:4];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(gx, (NSUInteger)DOWN_MAX_SPLIT_K, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [enc setComputePipelineState:mctx.pso_reduce_fwht128];
                            [enc setBuffer:buf_down_part offset:0 atIndex:0];
                            [enc setBuffer:(fuse_ff_res ? buf_x : buf_sub) offset:0 atIndex:1];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((uint32_t)H >> 7), 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            if (fuse_ff_res) sub_add = 2u;
                        } else {
                            const uint32_t sk = (B <= 8) ? 8u : 4u;
                            DownBatchPartPC dpc{LW.mlp_warm_d.q_off, LW.mlp_warm_d.hi_off, LW.mlp_warm_d.s_off,
                                                kw_u, (uint32_t)H, (uint32_t)B, kw_u, sk, 0u, fuse_ff_res ? 1u : sub_add, 0u};
                            [enc setComputePipelineState:mctx.pso_gemm_s3_down_t_part[B]];
                            [enc setBuffer:model.q_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:0];
                            [enc setBuffer:model.s_slabs[LW.mlp_warm_d.slab_id] offset:0 atIndex:1];
                            [enc setBuffer:buf_h_warm offset:0 atIndex:2];
                            [enc setBuffer:buf_down_part offset:0 atIndex:3];
                            [enc setBuffer:buf_act_ids offset:0 atIndex:4];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((uint32_t)H >> 7), (NSUInteger)sk, 1)
                                threadsPerThreadgroup:MTLSizeMake((NSUInteger)mctx.down_t_part_tpg, 1, 1)];

                            [enc setComputePipelineState:mctx.pso_reduce_fwht128_batch];
                            [enc setBuffer:buf_down_part offset:0 atIndex:0];
                            [enc setBuffer:(fuse_ff_res ? buf_x : buf_sub) offset:0 atIndex:1];
                            [enc setBytes:&dpc length:sizeof(dpc) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((uint32_t)H >> 7), (NSUInteger)B, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            if (fuse_ff_res) sub_add = 2u;
                        }
                    } else {
                        run_mat(LW.mlp_warm_g, buf_xn_rot, buf_h_warm);
                        run_mat(LW.mlp_warm_u, buf_xn_rot, buf_u_warm);
                        run_act_fwht(buf_h_warm, buf_u_warm, buf_h_warm_rot, (uint32_t)(B * LW.k_warm), act_mode);
                        run_mat(LW.mlp_warm_d, buf_h_warm_rot, buf_sub, sub_add);
                    }
                }

                if (sub_add != 2u) {
                    if (LW.has_post_norms && LW.post_ff_ln) run_rmsnorm(buf_sub, LW.post_ff_ln, buf_sub, post_eps);
                    run_vec(buf_x, buf_sub, (uint32_t)(B * H), 2u);
                }
            }

            // 7. Batched Final RMSNorm + Single-Pass Batched LM Head across all B users!
            if (out_dists) {
                run_rmsnorm(buf_x, model.final_norm, buf_xn, C.rms_norm_eps);
                encode_lm_head_topk(enc, mctx, model, buf_xn, B, C.logit_scale, C.final_logit_softcapping);
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            if (out_dists && slot_samplers) {
                for (int b = 0; b < B; ++b) {
                    out_dists[b] = compute_target_dist(model, *slot_samplers[b], b, force_greedy);
                }
            }
        }
    }
};

} // namespace orochi_metal
