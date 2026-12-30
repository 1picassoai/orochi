#pragma once
// metal_context.hpp — Native Apple Silicon Metal Device, Metal 4 / Fallback PSO Cache & Unified Allocator
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include "metal_shaders.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace orochi_metal {

static constexpr int METAL_MAX_B = 16;
static constexpr int METAL_MAX_PF_B = 64;

struct RmsNormPC {
    uint32_t H, has_w, one_plus_w;
    float eps;
    uint32_t x_off, y_off, write_norm, _pad;
};

struct FwhtPC {
    uint32_t total_n;
    uint32_t mode;
};

struct MatPC {
    uint64_t q_off;   // uint4 offset of q (or lo plane for S3_G128)
    uint64_t hi_off;  // uint4 offset of hi plane for S3_G128
    uint64_t s_off;   // element offset in half (Q4) or half2 (S3/S2)
    uint32_t M, K, B;
    uint32_t y_stride, y_row_off, x_stride, add_mode;
    float scale_out;
};

struct VecPC {
    uint32_t N, mode;
};

struct TapPC {
    uint32_t B, H, n_tap, tap_idx;
};

struct KvWritePC {
    uint64_t kv_off_i8;
    uint64_t kv_off_sc;
    uint32_t B, pos0, n_kv, hd, rd, max_slots, is_sliding, has_qk_norm, one_plus_w, has_v_norm;
    float eps, rope_theta;
};

struct AttnPC {
    uint64_t kv_off_i8;
    uint64_t kv_off_sc;
    uint32_t B, pos0, n_q, n_kv, hd, rd, max_slots, win_len, has_qk_norm, has_q_gate, one_plus_w, _pad;
    float eps, rope_theta, attn_scale, _pad2;
};

struct LmPC {
    uint64_t q_off;
    uint64_t s_off;
    uint32_t V, H, B, out_stride;
    float logit_scale, softcap;
};

struct HotGuPC {
    uint64_t g_q_off, g_s_off, u_q_off, u_s_off;
    uint32_t M, K, act_mode, _pad;
};

struct TopkAbsUPC {
    uint32_t N, k_act, _p0, _p1;
};

struct SparseGatePC {
    uint64_t g_q_off, g_hi_off, g_s_off;
    uint32_t M, K, k_act, act_mode;
};

struct DownPartPC {
    uint64_t q_off, hi_off, s_off;
    uint32_t M, H, k_act, split_k, use_ids, add_mode;
};

struct SparseDownPC {
    uint64_t q_off, hi_off, s_off;
    uint32_t M, H, B, k_act, add_mode, _pad;
};

struct QuantX4PC {
    uint32_t H;
    float    clip_sig;
};

struct GuHi1PC {
    uint64_t g_hi_off;
    uint64_t u_hi_off;
    uint32_t I;
    uint32_t ngrp;
    uint32_t row_sc_off;
    uint32_t act_mode;
};

struct TopkEmaPC {
    uint32_t N;
    uint32_t k_act;
    uint32_t ema_off;
    uint32_t _pad;
    float    alpha;
    float    _p1;
    float    _p2;
    float    _p3;
};

struct SparseGuPC {
    uint64_t g_q_off, g_hi_off, g_s_off;
    uint64_t u_q_off, u_hi_off, u_s_off;
    uint32_t M, K, k_act, act_mode;
};

struct ExactHEmaPC {
    uint32_t N;
    uint32_t k1;
    uint32_t k2;
    uint32_t ema_off;
    float    decay;
    float    beta;
    uint32_t update_ema;
    uint32_t B;
};

struct SparseGateBatchPC {
    uint64_t q_off;
    uint64_t hi_off;
    uint64_t s_off;
    uint32_t M_orig;
    uint32_t K;
    uint32_t k1;
    uint32_t act_mode; // 0 = SiLU, 1 = GELU-tanh
    uint32_t pad;      // optional x_stride in floats (0 => K)
};

struct DownBatchPartPC {
    uint64_t q_off;
    uint64_t hi_off;
    uint64_t s_off;
    uint32_t M;        // full M_orig (I)
    uint32_t H;        // output hidden size (multiple of 128)
    uint32_t B;        // batch size 1..16
    uint32_t k_act;    // active rows (k2 if use_ids != 0, else M)
    uint32_t split_k;  // split-K partitions (e.g. 4 or 8)
    uint32_t use_ids;  // 0 = dense, 1 = sparse via active_ids[k]
    uint32_t add_mode; // reduce_fwht128_batch: 0 = store, 1 = add
    uint32_t _pad;
};

struct TopkUnionPC {
    uint32_t N;
    uint32_t K_out;
    uint32_t B;
    uint32_t _pad;
};

struct TreeSpecPC {
    uint32_t enabled;
    uint32_t pad[3];
    uint32_t depth[16];
    uint32_t anc_mask[16];
};

struct KvCompactLayerDesc {
    uint64_t kv_off_i8;
    uint64_t kv_off_sc;
    uint32_t n_kv;
    uint32_t hd;
    uint32_t max_slots;
    uint32_t is_sliding;
};

struct KvCompactTreePC {
    uint32_t n_layers;
    uint32_t pos0;
    uint32_t n_keep;
    uint32_t max_n_kv;
    uint32_t kept_nodes[16];
};

struct MultiSlotPC {
    uint64_t slot_stride_i8;
    uint64_t slot_stride_sc;
    uint32_t slot_ids[16];
    uint32_t slot_pos[16];
};

struct MetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    // Non-specialized pipelines
    id<MTLComputePipelineState> pso_rmsnorm          = nil;
    id<MTLComputePipelineState> pso_rmsnorm_fwht     = nil;
    id<MTLComputePipelineState> pso_fwht128          = nil;
    id<MTLComputePipelineState> pso_act_fwht128      = nil;
    id<MTLComputePipelineState> pso_gemv_q4          = nil;
    id<MTLComputePipelineState> pso_gemv_q4_gu       = nil;
    id<MTLComputePipelineState> pso_gemv_s3          = nil;
    id<MTLComputePipelineState> pso_gemv_s2          = nil;
    id<MTLComputePipelineState> pso_vec_ops          = nil;
    id<MTLComputePipelineState> pso_tap_concat       = nil;
    id<MTLComputePipelineState> pso_kv_write         = nil;
    id<MTLComputePipelineState> pso_attn_gqa         = nil;
    id<MTLComputePipelineState> pso_attn_gqa_sp4     = nil;
    id<MTLComputePipelineState> pso_attn_gqa_sp1     = nil;
    id<MTLComputePipelineState> pso_attn_gqa_red     = nil;
    id<MTLComputePipelineState> pso_topk_abs_u       = nil;
    id<MTLComputePipelineState> pso_gemv_s3_sp_gate  = nil;
    id<MTLComputePipelineState> pso_gemv_s3_sp_down_p = nil;
    id<MTLComputePipelineState> pso_reduce_fwht128   = nil;
    id<MTLComputePipelineState> pso_quant_x_bs4      = nil;
    id<MTLComputePipelineState> pso_gu_popcnt4_nosz  = nil;
    id<MTLComputePipelineState> pso_topk_ema_1tg     = nil;
    id<MTLComputePipelineState> pso_gemv_s3_sp_gu    = nil;
    id<MTLComputePipelineState> pso_topk_exact_h_ema = nil;
    id<MTLComputePipelineState> pso_ema_dense_1tg    = nil;
    id<MTLComputePipelineState> pso_reduce_fwht128_batch = nil;
    id<MTLComputePipelineState> pso_topk_union_u_1tg = nil;
    id<MTLComputePipelineState> pso_topk_union_h_1tg = nil;
    id<MTLComputePipelineState> pso_kv_write_tree    = nil;
    id<MTLComputePipelineState> pso_attn_gqa_tree    = nil;
    id<MTLComputePipelineState> pso_attn_gqa_batch_4q = nil;
    id<MTLComputePipelineState> pso_attn_gqa_shared_kv_b16 = nil;
    id<MTLComputePipelineState> pso_attn_gqa_shared_kv_red = nil;
    id<MTLComputePipelineState> pso_kv_compact_tree  = nil;
    id<MTLComputePipelineState> pso_kv_write_slots   = nil;
    id<MTLComputePipelineState> pso_attn_gqa_slots_4q = nil;
    id<MTLComputePipelineState> pso_attn_gqa_slots_1q = nil;
    id<MTLComputePipelineState> pso_gemm_s3_pf64     = nil;
    id<MTLComputePipelineState> pso_gemm_q4_pf64     = nil;
    id<MTLComputePipelineState> pso_gemm_s3_down_t_pf64 = nil;

    // Function-constant specialized pipelines indexed by B (1..METAL_MAX_B)
    id<MTLComputePipelineState> pso_gemm_q4[METAL_MAX_B + 1]             = {};
    id<MTLComputePipelineState> pso_gemm_s3[METAL_MAX_B + 1]             = {};
    id<MTLComputePipelineState> pso_gemm_s3_fast[METAL_MAX_B + 1]        = {};
    id<MTLComputePipelineState> pso_gemm_s3_sparse_act[METAL_MAX_B + 1]  = {};
    id<MTLComputePipelineState> pso_gemm_s2[METAL_MAX_B + 1]             = {};
    id<MTLComputePipelineState> pso_lm_top[METAL_MAX_B + 1]              = {};
    id<MTLComputePipelineState> pso_gemm_s3_down_t[METAL_MAX_B + 1]      = {};
    id<MTLComputePipelineState> pso_gemm_s3_down_t_part[METAL_MAX_B + 1] = {};

    // Active backend tile geometry (automatically configured for Metal 4 vs Metal 3 fallback)
    bool     has_metal4          = false;
    uint32_t gemm_m_tile         = 32;  // 64 on Metal 4 (matmul2d), 32 on fallback (simdgroup_half8x8)
    uint32_t gemm_q4_tpg         = 128; // 128 threads (4 simdgroups)
    uint32_t gemm_s3_tpg         = 128; // 256 threads (8 simdgroups) on Metal 4, 128 on fallback
    uint32_t gemm_s3_fast_mtile  = 32;  // 64 on Metal 4, 32 on fallback
    uint32_t gemm_s3_fast_tpg    = 128; // 256 on Metal 4, 128 on fallback
    uint32_t gemm_s3_sparse_mtile = 32; // 64 on Metal 4, 32 on fallback
    uint32_t gemm_s3_sparse_tpg  = 128; // 256 on Metal 4, 128 on fallback
    uint32_t down_t_part_tpg     = 128; // always 128 threads (4 simdgroups)
    uint32_t gemm_s2_tpg         = 128; // 256 threads (8 simdgroups) on Metal 4, 128 on fallback
    uint32_t lm_batch_mtile      = 8;   // 64 rows/TG on Metal 4 (B>=2), 8 rows/TG on fallback (B=1 always 8)
    uint32_t gemm_s3_pf64_mtile  = 32;  // 128 rows/TG on Metal 4, 32 on fallback
    uint32_t gemm_s3_pf64_tpg    = 128; // 256 threads on Metal 4, 128 on fallback
    uint32_t gemm_q4_pf64_mtile  = 32;  // 64 rows/TG on Metal 4, 32 on fallback
    uint32_t gemm_q4_pf64_tpg    = 128; // 256 threads on Metal 4, 128 on fallback
    uint32_t down_t_pf64_tpg     = 128; // 256 threads on Metal 4, 128 on fallback

    std::string gpu_name;
    uint64_t max_working_set = 0;
    uint64_t max_buffer_len  = 0;
    bool has_unified_mem     = true;
    int compiled_kernel_count = 0;

    bool init(id<MTLDevice> explicit_dev = nil) {
        device = explicit_dev ? explicit_dev : MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "[OROCHI METAL ERR] No Apple Metal GPU found.\n");
            return false;
        }
        gpu_name = device.name.UTF8String;
        max_working_set = (uint64_t)device.recommendedMaxWorkingSetSize;
        max_buffer_len  = (uint64_t)device.maxBufferLength;
        has_unified_mem = (bool)device.hasUnifiedMemory;
        queue = [device newCommandQueue];
        if (!queue) return false;

        NSString* src = [NSString stringWithUTF8String:OROCHI_MSL_SOURCE];
        NSError* err = nil;
        has_metal4 = false;
        library = nil;

#if defined(MAC_OS_VERSION_26_0)
        if (@available(macOS 26.0, *)) {
            MTLCompileOptions* opts4 = [[MTLCompileOptions alloc] init];
            opts4.languageVersion = MTLLanguageVersion4_0;
            if (@available(macOS 15.0, *)) {
                opts4.mathMode = MTLMathModeFast;
            }
            NSError* err4 = nil;
            library = [device newLibraryWithSource:src options:opts4 error:&err4];
            if (library) {
                has_metal4 = true;
            } else {
                fprintf(stderr, "[OROCHI METAL WARN] Metal 4.0 compile unavailable (%s) — falling back to Metal 3.\n",
                        err4 ? err4.localizedDescription.UTF8String : "unsupported");
            }
        }
#endif
        if (!library) {
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }
            library = [device newLibraryWithSource:src options:opts error:&err];
            if (!library) {
                fprintf(stderr, "[OROCHI METAL ERR] MSL compile failed:\n%s\n",
                        err ? err.localizedDescription.UTF8String : "unknown");
                return false;
            }
        }

        if (has_metal4) {
            gemm_m_tile          = 64;
            gemm_q4_tpg          = 128;
            gemm_s3_tpg          = 256;
            gemm_s3_fast_mtile   = 64;
            gemm_s3_fast_tpg     = 256;
            gemm_s3_sparse_mtile = 64;
            gemm_s3_sparse_tpg   = 256;
            down_t_part_tpg      = 128;
            gemm_s2_tpg          = 256;
            lm_batch_mtile       = 64;
            gemm_s3_pf64_mtile   = 128;
            gemm_s3_pf64_tpg     = 256;
            gemm_q4_pf64_mtile   = 64;
            gemm_q4_pf64_tpg     = 256;
            down_t_pf64_tpg      = 256;
        } else {
            gemm_m_tile          = 32;
            gemm_q4_tpg          = 128;
            gemm_s3_tpg          = 128;
            gemm_s3_fast_mtile   = 32;
            gemm_s3_fast_tpg     = 128;
            gemm_s3_sparse_mtile = 32;
            gemm_s3_sparse_tpg   = 128;
            down_t_part_tpg      = 128;
            gemm_s2_tpg          = 128;
            lm_batch_mtile       = 8;
            gemm_s3_pf64_mtile   = 32;
            gemm_s3_pf64_tpg     = 128;
            gemm_q4_pf64_mtile   = 32;
            gemm_q4_pf64_tpg     = 128;
            down_t_pf64_tpg      = 128;
        }

        compiled_kernel_count = 0;
        auto mk = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) { fprintf(stderr, "[OROCHI METAL ERR] Missing kernel %s\n", name); return nil; }
            NSError* perr = nil;
            id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (!p) {
                fprintf(stderr, "[OROCHI METAL ERR] Pipeline %s failed: %s\n", name, perr.localizedDescription.UTF8String);
                return nil;
            }
            compiled_kernel_count++;
            return p;
        };

        auto mk_b = [&](const char* name, uint32_t b_val) -> id<MTLComputePipelineState> {
            MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
            [fcv setConstantValue:&b_val type:MTLDataTypeUInt atIndex:0];
            NSError* ferr = nil;
            id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]
                                               constantValues:fcv
                                                        error:&ferr];
            if (!fn) {
                fprintf(stderr, "[OROCHI METAL ERR] Missing specialized kernel %s (B=%u): %s\n",
                        name, b_val, ferr ? ferr.localizedDescription.UTF8String : "unknown");
                return nil;
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (!p) {
                fprintf(stderr, "[OROCHI METAL ERR] Pipeline %s (B=%u) failed: %s\n",
                        name, b_val, perr.localizedDescription.UTF8String);
                return nil;
            }
            compiled_kernel_count++;
            return p;
        };

        pso_rmsnorm          = mk("rmsnorm_f32");
        pso_rmsnorm_fwht     = mk("rmsnorm_fwht128_f32");
        pso_fwht128          = mk("fwht128_f32");
        pso_act_fwht128      = mk("act_fwht128_f32");
        pso_gemv_q4          = mk("gemv_q4_g64");
        pso_gemv_q4_gu       = mk("gemv_q4_g64_gu");
        pso_gemv_s3          = mk("gemv_s3_g128");
        pso_gemv_s2          = mk("gemv_s2_g128");
        pso_vec_ops          = mk("vec_ops_f32");
        pso_tap_concat       = mk("tap_concat_f32");
        pso_kv_write         = mk("kv_write_norm_rope");
        pso_attn_gqa         = mk("attn_gqa_fused");
        pso_attn_gqa_sp4     = mk("attn_gqa_b1_split_4q");
        pso_attn_gqa_sp1     = mk("attn_gqa_b1_split_1q");
        pso_attn_gqa_red     = mk("attn_gqa_b1_reduce");
        pso_topk_abs_u       = mk("gpu_topk_abs_u_1tg");
        pso_gemv_s3_sp_gate  = mk("gemv_s3_sparse_gate_act");
        pso_gemv_s3_sp_down_p = mk("gemv_s3_sparse_down_T_vec32");
        pso_reduce_fwht128   = mk("reduce_fwht128_f32");
        pso_quant_x_bs4      = mk("quant_x_bitslice4");
        pso_gu_popcnt4_nosz  = mk("gu_popcnt4_nosz_g128x");
        pso_topk_ema_1tg     = mk("gpu_topk_ema_1tg");
        pso_gemv_s3_sp_gu    = mk("gemv_s3_sparse_gu_act");
        pso_topk_exact_h_ema     = mk("gpu_topk_exact_h_ema_1tg");
        pso_ema_dense_1tg        = mk("ema_update_dense_1tg");
        pso_reduce_fwht128_batch = mk("reduce_fwht128_batch");
        pso_topk_union_u_1tg     = mk("gpu_topk_union_u_1tg");
        pso_topk_union_h_1tg     = mk("gpu_topk_union_h_1tg");
        pso_kv_write_tree        = mk("kv_write_i8_rope_tree");
        pso_attn_gqa_tree        = mk("attn_gqa_fused_tree");
        pso_attn_gqa_batch_4q    = mk("attn_gqa_batch_4q");
        pso_attn_gqa_shared_kv_b16 = mk("attn_gqa_shared_kv_b16");
        pso_attn_gqa_shared_kv_red = mk("attn_gqa_shared_kv_red");
        pso_kv_compact_tree      = mk("kv_compact_tree");
        pso_kv_write_slots       = mk("kv_write_norm_rope_slots");
        pso_attn_gqa_slots_4q    = mk("attn_gqa_slots_4q");
        pso_attn_gqa_slots_1q    = mk("attn_gqa_slots_1q");
        pso_gemm_s3_pf64         = mk("gemm_s3_g128_pf64");
        pso_gemm_q4_pf64         = mk("gemm_q4_g64_pf64");
        pso_gemm_s3_down_t_pf64  = mk("gemm_s3_down_T_pf64");

        if (!pso_rmsnorm || !pso_rmsnorm_fwht || !pso_fwht128 || !pso_act_fwht128 ||
            !pso_gemv_q4 || !pso_gemv_q4_gu || !pso_gemv_s3 || !pso_gemv_s2 ||
            !pso_vec_ops || !pso_tap_concat || !pso_kv_write || !pso_attn_gqa ||
            !pso_attn_gqa_sp4 || !pso_attn_gqa_sp1 || !pso_attn_gqa_red ||
            !pso_topk_abs_u || !pso_gemv_s3_sp_gate || !pso_gemv_s3_sp_down_p ||
            !pso_reduce_fwht128 || !pso_quant_x_bs4 || !pso_gu_popcnt4_nosz ||
            !pso_topk_ema_1tg || !pso_gemv_s3_sp_gu || !pso_topk_exact_h_ema ||
            !pso_ema_dense_1tg || !pso_reduce_fwht128_batch || !pso_topk_union_u_1tg ||
            !pso_topk_union_h_1tg || !pso_kv_write_tree || !pso_attn_gqa_tree ||
            !pso_attn_gqa_batch_4q || !pso_attn_gqa_shared_kv_b16 || !pso_attn_gqa_shared_kv_red ||
            !pso_kv_compact_tree || !pso_kv_write_slots || !pso_attn_gqa_slots_4q || !pso_attn_gqa_slots_1q ||
            !pso_gemm_s3_pf64 || !pso_gemm_q4_pf64 || !pso_gemm_s3_down_t_pf64) {
            return false;
        }

        for (int b = 1; b <= METAL_MAX_B; ++b) {
            pso_lm_top[b] = mk_b("lm_head_q4_top", (uint32_t)b);
            if (!pso_lm_top[b]) return false;
            if (b >= 2) {
                pso_gemm_q4[b]             = mk_b("gemm_q4_g64", (uint32_t)b);
                pso_gemm_s3[b]             = mk_b("gemm_s3_g128", (uint32_t)b);
                pso_gemm_s3_fast[b]        = mk_b("gemm_s3_g128_fast", (uint32_t)b);
                pso_gemm_s3_sparse_act[b]  = mk_b("gemm_s3_g128_sparse_act", (uint32_t)b);
                pso_gemm_s2[b]             = mk_b("gemm_s2_g128", (uint32_t)b);
                pso_gemm_s3_down_t[b]      = mk_b("gemm_s3_down_T_fwht", (uint32_t)b);
                pso_gemm_s3_down_t_part[b] = mk_b("gemm_s3_down_T_part", (uint32_t)b);
                if (!pso_gemm_q4[b] || !pso_gemm_s3[b] || !pso_gemm_s3_fast[b] ||
                    !pso_gemm_s3_sparse_act[b] || !pso_gemm_s2[b] ||
                    !pso_gemm_s3_down_t[b] || !pso_gemm_s3_down_t_part[b]) return false;
            }
        }
        return true;
    }

    id<MTLBuffer> alloc_shared(size_t bytes) {
        size_t aligned = (std::max<size_t>(64, bytes) + 4095ULL) & ~4095ULL;
        id<MTLBuffer> b = [device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        if (!b) {
            fprintf(stderr, "[OROCHI METAL ERR] Failed to allocate %.2f MiB Metal buffer!\n", (double)aligned / 1048576.0);
        }
        return b;
    }

    static int probe_all_devices(bool show_all) {
        @autoreleasepool {
            NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
            if (!devs || devs.count == 0) {
                id<MTLDevice> d = MTLCreateSystemDefaultDevice();
                if (!d) {
                    fprintf(stderr, "[OROCHI METAL ERR] No Apple Metal GPU found.\n");
                    return 1;
                }
                devs = @[d];
            }
            NSUInteger count = show_all ? devs.count : 1;
            for (NSUInteger i = 0; i < count; ++i) {
                MetalContext ctx;
                if (!ctx.init(devs[i])) return 1;
                printf("GPU [%lu]: %s\n", (unsigned long)i, ctx.gpu_name.c_str());
                printf("Metal Backend: %s (M_TILE=%u, LM_MTILE=%u)\n",
                       ctx.has_metal4 ? "Metal 4.0 (mpp::tensor_ops::matmul2d Neural Accelerator)"
                                      : "Metal 3.x (simdgroup_half8x8 Fallback)",
                       ctx.gemm_m_tile, ctx.lm_batch_mtile);
                printf("Unified Memory: %s\n", ctx.has_unified_mem ? "Yes (Zero-Copy Shared)" : "No");
                printf("Recommended Working Set: %.2f GiB\n", (double)ctx.max_working_set / 1073741824.0);
                printf("Max Single Buffer: %.2f GiB\n", (double)ctx.max_buffer_len / 1073741824.0);
                printf("Max Verify Batch (B): %d (FC_B Specialized + Single-Pass LM Head)\n", METAL_MAX_B);
                printf("All Metal Kernels: COMPILED OK (%d pipelines)\n", ctx.compiled_kernel_count);
                if (i + 1 < count) printf("\n");
            }
            return 0;
        }
    }
};

} // namespace orochi_metal
