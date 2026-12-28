#pragma once
// metal_dflash2.hpp — Native Apple Silicon Metal 4 Engine for DFlash-2 Speculative Draft Models
// Clean orchestrator + .orodf2/.orodf3 loader + CPU CandidateSelector.
// Composes dflash_json.hpp (JSON + safetensors reader) and dflash_shaders.hpp (23 active MSL kernels).
// Supports Muse-Glimmer-1.5-30B-assistant, Qwen3.8-27B-DFlash2, and any DFlash2DraftModel / DFlashDraftModel.
//
// Memory Budget (~0.82 GiB compact .orodf2 on <=16 GB Macs, ~1.11 GiB .orodf3 on 24+ GB Macs):
//   - Compact .orodf2 (default when working set <= 14 GiB):
//       * MLP (gate/up/down) : S2_G128 (2.25 bpw FWHT-128 OLS) -> ~561 MB
//       * fc + Attention (Q/K/V/O) + Conv kernel_projection : Coalesced Split-Plane SoA S3_G128 (3.25 bpw) -> ~273 MB
//   - Standard .orodf3 (OROCHI_DFLASH_S3=1 or >14 GiB working set):
//       * fc + MLP (gate/up/down) : Coalesced Split-Plane SoA S3_G128 (3.25 bpw) -> ~900 MB
//       * Attention (Q/K/V/O) + Conv kernel_projection : Q4_G64 (4.25 bpw) -> ~240 MB
//   - Rotating FP16 Sliding-Window KV Cache (5 x 2047 x 8 x 128 x 2 x 2B) -> ~42 MB
//   - CandidateSelector Codebooks (2 x [V, 256]) : Row-wise Symmetric INT8 in CPU/mmap (0 B GPU VRAM!)
//   - Versioned .orodf2 / .orodf3 cache -> <0.5s subsequent boots, F_NOCACHE I/O.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "dflash_json.hpp"
#include "dflash_shaders.hpp"

namespace orochi_metal {

// ============================================================================
// 1. DFlash-2 Configuration
// ============================================================================
struct DFlash2Config {
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_hidden_layers = 5;
    int num_attention_heads = 32;
    int num_key_value_heads = 8;
    int head_dim = 128;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 500000.0f;
    int vocab_size = 202048;
    int max_position_embeddings = 1048576;

    int sliding_window = 2048;
    bool use_sliding_window = true;
    bool is_causal = false;
    std::vector<uint8_t> layer_is_sliding;

    int block_size = 16;
    int mask_token_id = 201818;
    int num_target_layers = 52;
    std::vector<int> target_layer_ids = {1, 13, 25, 37, 49};

    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;

    float input_embedding_scale = 1.0f;
    float output_multiplier = 1.0f;
    float final_logit_softcapping = 0.0f;

    bool is_dflash2 = true;

    bool has_conv() const { return conv_kernel_size > 0 && conv_group_size > 0; }
    bool has_selector() const { return selector_rank > 0 && selector_top_k > 0; }
    int n_tap() const { return (int)target_layer_ids.size(); }
    int keep_ctx() const { return (sliding_window > 1) ? (sliding_window - 1) : 2047; }
    bool all_sliding() const {
        if (layer_is_sliding.empty()) return use_sliding_window && sliding_window > 0;
        for (uint8_t s : layer_is_sliding) if (!s) return false;
        return sliding_window > 0;
    }

    bool parse_file(const std::string& json_path) {
        FILE* f = std::fopen(json_path.c_str(), "rb");
        if (!f) {
            fprintf(stderr, "[DFLASH2 ERR] Cannot open config: %s\n", json_path.c_str());
            return false;
        }
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (sz <= 0 || sz > (16L << 20)) { std::fclose(f); return false; }
        std::string buf((size_t)sz, '\0');
        size_t nr = std::fread(&buf[0], 1, (size_t)sz, f);
        std::fclose(f);
        if (nr != (size_t)sz) return false;

        df_json::Value root;
        if (!df_json::parse(buf.data(), buf.size(), root) || root.type != df_json::Value::Object) {
            fprintf(stderr, "[DFLASH2 ERR] Failed parsing JSON: %s\n", json_path.c_str());
            return false;
        }

        auto get_i = [](const df_json::Value* obj, const char* k, int def) -> int {
            if (!obj) return def;
            const auto* v = obj->get(k);
            return (v && v->type == df_json::Value::Number) ? v->as_int(def) : def;
        };
        auto get_f = [](const df_json::Value* obj, const char* k, float def) -> float {
            if (!obj) return def;
            const auto* v = obj->get(k);
            return (v && v->type == df_json::Value::Number) ? v->as_float(def) : def;
        };

        hidden_size             = get_i(&root, "hidden_size", hidden_size);
        intermediate_size       = get_i(&root, "intermediate_size", intermediate_size);
        num_hidden_layers       = get_i(&root, "num_hidden_layers", num_hidden_layers);
        num_attention_heads     = get_i(&root, "num_attention_heads", num_attention_heads);
        num_key_value_heads     = get_i(&root, "num_key_value_heads", num_key_value_heads);
        head_dim                = get_i(&root, "head_dim", hidden_size / std::max(1, num_attention_heads));
        rms_norm_eps            = get_f(&root, "rms_norm_eps", rms_norm_eps);
        vocab_size              = get_i(&root, "vocab_size", vocab_size);
        max_position_embeddings = get_i(&root, "max_position_embeddings", max_position_embeddings);
        num_target_layers       = get_i(&root, "num_target_layers", num_target_layers);

        if (const auto* rt = root.get("rope_theta"); rt && rt->type == df_json::Value::Number) {
            rope_theta = rt->as_float(rope_theta);
        } else if (const auto* rp = root.get("rope_parameters")) {
            rope_theta = get_f(rp, "rope_theta", rope_theta);
        } else if (const auto* rs = root.get("rope_scaling")) {
            rope_theta = get_f(rs, "rope_theta", rope_theta);
        }

        if (const auto* sw = root.get("sliding_window"); sw && sw->type == df_json::Value::Number) {
            sliding_window = sw->as_int(2048);
        } else {
            sliding_window = 0;
        }
        if (const auto* usw = root.get("use_sliding_window"); usw && usw->type == df_json::Value::Bool) {
            use_sliding_window = usw->bval;
        } else {
            use_sliding_window = (sliding_window > 0);
        }
        if (const auto* ic = root.get("is_causal"); ic && ic->type == df_json::Value::Bool) {
            is_causal = ic->bval;
        } else {
            is_causal = false;
        }

        layer_is_sliding.assign((size_t)num_hidden_layers, 0);
        if (const auto* lt = root.get("layer_types"); lt && lt->type == df_json::Value::Array &&
            (int)lt->aval.size() == num_hidden_layers) {
            for (int i = 0; i < num_hidden_layers; ++i) {
                layer_is_sliding[(size_t)i] = (lt->aval[(size_t)i].as_string() == "sliding_attention") ? 1 : 0;
            }
        } else {
            uint8_t s = (use_sliding_window && sliding_window > 0) ? 1 : 0;
            layer_is_sliding.assign((size_t)num_hidden_layers, s);
        }

        is_dflash2 = false;
        if (const auto* archs = root.get("architectures"); archs && archs->type == df_json::Value::Array) {
            for (const auto& a : archs->aval) {
                if (a.as_string().find("DFlash2") != std::string::npos) is_dflash2 = true;
            }
        }

        const auto* df = root.get("dflash_config");
        block_size       = get_i(df, "block_size", get_i(&root, "block_size", 16));
        mask_token_id    = get_i(df, "mask_token_id", get_i(&root, "mask_token_id", 0));
        conv_kernel_size = get_i(df, "conv_kernel_size", 0);
        conv_group_size  = get_i(df, "conv_group_size", 0);
        selector_rank    = get_i(df, "selector_rank", 0);
        selector_top_k   = get_i(df, "selector_top_k", 0);
        if (conv_kernel_size > 0 || selector_rank > 0) is_dflash2 = true;

        input_embedding_scale   = get_f(df, "input_embedding_scale", 1.0f);
        output_multiplier       = get_f(df, "output_multiplier", get_f(&root, "output_multiplier", 1.0f));
        final_logit_softcapping = get_f(df, "final_logit_softcapping", get_f(&root, "final_logit_softcapping", 0.0f));

        if (df) {
            if (const auto* tids = df->get("target_layer_ids"); tids && tids->type == df_json::Value::Array) {
                target_layer_ids.clear();
                for (const auto& x : tids->aval) target_layer_ids.push_back(x.as_int());
            }
        }
        return hidden_size > 0 && num_hidden_layers > 0 && !target_layer_ids.empty();
    }
};

// ============================================================================
// 2. Quantization & Packing Helpers (OROCHI Q4_G64, S3_G128 SoA, S2_G128, INT8)
// ============================================================================

// In-place normalized FWHT-128 over length N (multiple of 128)
static inline void df_fwht128_cpu_inplace(float* v, int N) {
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    for (int base = 0; base + 128 <= N; base += 128) {
        float* x = v + base;
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    float a = x[i + j];
                    float b = x[i + j + len];
                    x[i + j]       = a + b;
                    x[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; ++i) x[i] *= INV_SQRT128;
    }
}

// Pack 1 row (K multiple of 64) into Q4_G64 (4.25 bpw)
static inline void df_pack_row_q4_g64(const float* src, int K, uint8_t* dst_q, uint16_t* dst_s) {
    int nb = K >> 6;
    for (int g = 0; g < nb; ++g) {
        const float* x = src + g * 64;
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        float sc = amax / 7.0f;
        uint16_t s16 = df_f32_to_fp16(sc);
        dst_s[g] = s16;
        float real_sc = df_fp16_to_f32(s16);
        float inv = (real_sc > 1e-12f) ? (1.0f / real_sc) : 0.0f;
        uint8_t* q = dst_q + g * 32;
        for (int i = 0; i < 32; ++i) {
            int q0 = std::max(0, std::min(15, (int)std::lrintf(x[2 * i]     * inv) + 8));
            int q1 = std::max(0, std::min(15, (int)std::lrintf(x[2 * i + 1] * inv) + 8));
            q[i] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

// Pack 1 FWHT-128 rotated row (K multiple of 128) into Coalesced Split-Plane SoA S3_G128 (3.25 bpw)
static inline void df_pack_row_s3_g128_soa(const float* src, int K,
                                           uint32_t* dst_lo, uint32_t* dst_hi, uint16_t* dst_sz) {
    int nb = K >> 7;
    for (int g = 0; g < nb; ++g) {
        const float* x = src + g * 128;
        double mean = 0.0, var = 0.0;
        float vmin = x[0], vmax = x[0];
        for (int i = 0; i < 128; ++i) {
            mean += x[i];
            if (x[i] < vmin) vmin = x[i];
            if (x[i] > vmax) vmax = x[i];
        }
        mean /= 128.0;
        for (int i = 0; i < 128; ++i) {
            double d = x[i] - mean;
            var += d * d;
        }
        float stdv = (float)std::sqrt(var / 128.0);
        float mm_sc = (vmax - vmin) / 7.0f;
        float sc = std::max(1e-7f, std::min(stdv * 0.586f, mm_sc));
        float z  = (mm_sc < stdv * 0.586f) ? vmin : ((float)mean - 3.5f * sc);

        uint8_t uq[128];
        for (int iter = 0; iter < 3; ++iter) {
            float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            double sq = 0.0, sq2 = 0.0, sx = 0.0, sqx = 0.0;
            for (int i = 0; i < 128; ++i) {
                int q = std::max(0, std::min(7, (int)std::lrintf((x[i] - z) * inv)));
                uq[i] = (uint8_t)q;
                sq += q; sq2 += q * q; sx += x[i]; sqx += q * x[i];
            }
            double det = 128.0 * sq2 - sq * sq;
            if (det > 1e-9) {
                sc = (float)((128.0 * sqx - sq * sx) / det);
                z  = (float)((sq2 * sx - sq * sqx) / det);
                if (sc < 0.0f) sc = 0.0f;
            }
        }
        uint16_t s16 = df_f32_to_fp16(sc), z16 = df_f32_to_fp16(z);
        dst_sz[g * 2 + 0] = s16;
        dst_sz[g * 2 + 1] = z16;
        float rsc = df_fp16_to_f32(s16), rz = df_fp16_to_f32(z16);
        float inv = (rsc > 1e-12f) ? (1.0f / rsc) : 0.0f;
        for (int i = 0; i < 128; ++i) {
            uq[i] = (uint8_t)std::max(0, std::min(7, (int)std::lrintf((x[i] - rz) * inv)));
        }

        uint32_t* lo_g = dst_lo + g * 8;
        for (int j = 0; j < 8; ++j) {
            uint32_t w = 0u;
            for (int m = 0; m < 16; ++m) {
                w |= ((uint32_t)(uq[j * 16 + m] & 3u)) << (2 * m);
            }
            lo_g[j] = w;
        }
        uint32_t* hi_g = dst_hi + g * 4;
        for (int k = 0; k < 4; ++k) {
            uint32_t h = 0u;
            for (int m = 0; m < 32; ++m) {
                h |= ((uint32_t)((uq[k * 32 + m] >> 2) & 1u)) << m;
            }
            hi_g[k] = h;
        }
    }
}

// Pack 1 FWHT-128 rotated row (K multiple of 128) into S2_G128 (2.25 bpw OLS, 0..3 grid)
static inline void df_pack_row_s2_g128(const float* src, int K, uint8_t* dst_q, uint16_t* dst_sz) {
    int nb = K >> 7;
    for (int g = 0; g < nb; ++g) {
        const float* x = src + g * 128;
        double mean = 0.0, var = 0.0;
        for (int i = 0; i < 128; ++i) mean += x[i];
        mean /= 128.0;
        for (int i = 0; i < 128; ++i) {
            double d = x[i] - mean;
            var += d * d;
        }
        float stdv = (float)std::sqrt(var / 128.0);
        float sc = std::max(1e-7f, stdv * 0.996f);
        float z  = (float)mean - 1.5f * sc;

        uint8_t uq[128];
        for (int iter = 0; iter < 3; ++iter) {
            float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            double sq = 0.0, sq2 = 0.0, sx = 0.0, sqx = 0.0;
            for (int i = 0; i < 128; ++i) {
                int q = std::max(0, std::min(3, (int)std::lrintf((x[i] - z) * inv)));
                uq[i] = (uint8_t)q;
                sq += q; sq2 += q * q; sx += x[i]; sqx += q * x[i];
            }
            double det = 128.0 * sq2 - sq * sq;
            if (det > 1e-9) {
                sc = (float)((128.0 * sqx - sq * sx) / det);
                z  = (float)((sq2 * sx - sq * sqx) / det);
                if (sc < 0.0f) sc = 0.0f;
            }
        }
        uint16_t s16 = df_f32_to_fp16(sc), z16 = df_f32_to_fp16(z);
        dst_sz[g * 2 + 0] = s16;
        dst_sz[g * 2 + 1] = z16;
        float rsc = df_fp16_to_f32(s16), rz = df_fp16_to_f32(z16);
        float inv = (rsc > 1e-12f) ? (1.0f / rsc) : 0.0f;
        for (int i = 0; i < 128; ++i) {
            uq[i] = (uint8_t)std::max(0, std::min(3, (int)std::lrintf((x[i] - rz) * inv)));
        }

        uint8_t* gp = dst_q + g * 32;
        for (int b = 0; b < 32; ++b) {
            gp[b] = (uint8_t)((uq[4 * b + 0] & 3u)
                            | ((uq[4 * b + 1] & 3u) << 2)
                            | ((uq[4 * b + 2] & 3u) << 4)
                            | ((uq[4 * b + 3] & 3u) << 6));
        }
    }
}

// Row-wise symmetric INT8 quantizer for CandidateSelector codebooks (CPU / mmap, 0 GPU VRAM)
static inline void df_pack_row_i8(const float* src, int R, int8_t* dst_q, float& dst_sc) {
    float amax = 0.0f;
    for (int i = 0; i < R; ++i) {
        float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    float sc = amax / 127.0f;
    dst_sc = sc;
    float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    for (int i = 0; i < R; ++i) {
        int q = (int)std::lrintf(src[i] * inv);
        dst_q[i] = (int8_t)std::max(-127, std::min(127, q));
    }
}

// ============================================================================
// 3. Per-Layer Weight Handles & Versioned .orodf2 / .orodf3 Cache Header
// ============================================================================
struct DFlash2LayerWeights {
    bool is_sliding = true;
    bool has_qk_norm = true;
    bool has_conv = true;

    DFSlabRef wq, wk, wv, wo;
    DFSlabRef wgate, wup, wdown;
    DFSlabRef attn_conv_proj, mlp_conv_proj;

    id<MTLBuffer> in_ln = nil;
    id<MTLBuffer> post_attn_ln = nil;
    id<MTLBuffer> q_norm = nil;
    id<MTLBuffer> k_norm = nil;
    id<MTLBuffer> attn_conv_base = nil; // [2, K_conv, H] F32
    id<MTLBuffer> mlp_conv_base  = nil; // [2, K_conv, H] F32
};

static constexpr uint64_t ORODF3_MAGIC = 0x3346444F524F4D31ULL; // "1MORODF3"
static constexpr uint64_t ORODF2_MAGIC = 0x3246444F524F4D31ULL; // "1MORODF2"

struct Orodf3Header {
    uint64_t magic = ORODF3_MAGIC;
    uint32_t version = 1;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_hidden_layers = 0;
    uint32_t num_attention_heads = 0;
    uint32_t num_key_value_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    uint32_t n_tap = 0;
    uint32_t conv_kernel_size = 0;
    uint32_t conv_group_size = 0;
    uint32_t selector_rank = 0;
    uint32_t format_flags = 0; // 0 = .orodf3 (MLP S3, Attn Q4), 2 = .orodf2 (MLP S2, Attn S3)
    uint64_t q_slab_bytes = 0;
    uint64_t s_slab_bytes = 0;
    uint64_t f32_blob_bytes = 0;
    uint64_t hproj_f16_bytes = 0;
    uint64_t pred_q_offset = 0;
    uint64_t pred_sc_offset = 0;
    uint64_t succ_q_offset = 0;
    uint64_t succ_sc_offset = 0;
};

// ============================================================================
// 4. DFlash2DraftEngine — Native Metal 4 Inference + CPU CandidateSelector
// ============================================================================
struct DFlash2DraftEngine {
    DFlash2Config cfg;

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    bool using_metal4 = false;
    int draft_mlp_bits = 3;

    // 23 active compiled compute pipelines
    id<MTLComputePipelineState> pso_rmsnorm           = nil;
    id<MTLComputePipelineState> pso_rmsnorm_fwht      = nil;
    id<MTLComputePipelineState> pso_rmsnorm_both_fwht = nil;
    id<MTLComputePipelineState> pso_fwht128           = nil;
    id<MTLComputePipelineState> pso_act_fwht128       = nil;
    id<MTLComputePipelineState> pso_gemv_q4           = nil;
    id<MTLComputePipelineState> pso_gemv_s3           = nil;
    id<MTLComputePipelineState> pso_gemv_s2           = nil;
    id<MTLComputePipelineState> pso_gemm_q4_b8        = nil;
    id<MTLComputePipelineState> pso_gemm_q4_b16       = nil;
    id<MTLComputePipelineState> pso_gemm_s3_b8_32     = nil;
    id<MTLComputePipelineState> pso_gemm_s3_b16_32    = nil;
    id<MTLComputePipelineState> pso_gemm_s3_b8        = nil;
    id<MTLComputePipelineState> pso_gemm_s3_b16       = nil;
    id<MTLComputePipelineState> pso_gemm_s2_b8        = nil;
    id<MTLComputePipelineState> pso_gemm_s2_b16       = nil;
    id<MTLComputePipelineState> pso_gemm_s2_b16_128   = nil;
    id<MTLComputePipelineState> pso_dyn_conv          = nil;
    id<MTLComputePipelineState> pso_dyn_conv_fwht     = nil;
    id<MTLComputePipelineState> pso_kv_write_ctx      = nil;
    id<MTLComputePipelineState> pso_prop_k_norm       = nil;
    id<MTLComputePipelineState> pso_attn_noncausal    = nil;
    id<MTLComputePipelineState> pso_hproj_f16         = nil;

    // Weight slabs (single Q slab + single S slab)
    id<MTLBuffer> q_slab = nil;
    id<MTLBuffer> s_slab = nil;
    uint64_t q_slab_bytes = 0;
    uint64_t s_slab_bytes = 0;

    DFSlabRef w_fc;
    id<MTLBuffer> buf_hidden_norm = nil;
    id<MTLBuffer> buf_final_norm  = nil;
    std::vector<DFlash2LayerWeights> layers;

    // Rotating FP16 Sliding-Window KV Cache (all layers packed in 2 Metal buffers)
    id<MTLBuffer> buf_kv_k = nil; // [L, n_kv, kv_max_slots, hd] FP16
    id<MTLBuffer> buf_kv_v = nil;
    int kv_max_slots = 2047;
    int ctx_offset_ = 0;
    int ctx_len_    = 0;

    // CandidateSelector weights (0 GPU VRAM for codebooks — INT8 in mmap / CPU)
    id<MTLBuffer> buf_sel_hproj_f16 = nil; // [rank, H] FP16 (~3.4 MB shared)
    id<MTLBuffer> buf_h_proj        = nil; // [max_B, rank] FP32 (tiny GPU output)
    const int8_t* pred_cb_q  = nullptr;
    const float*  pred_cb_sc = nullptr;
    const int8_t* succ_cb_q  = nullptr;
    const float*  succ_cb_sc = nullptr;
    std::vector<int8_t> owned_pred_q, owned_succ_q;
    std::vector<float>  owned_pred_sc, owned_succ_sc;
    int    mmap_fd   = -1;
    void*  mmap_ptr  = nullptr;
    size_t mmap_size = 0;

    // Public output buffer: final normalized hidden states for positions 1..B-1 ([B-1, H] FP32)
    id<MTLBuffer> buf_draft_hidden_out = nil;

    // Scratch buffers (allocated once at load; h_ctx grows lazily up to kv_max_slots)
    static constexpr int MAX_DRAFT_B = 16;
    static constexpr int FC_CHUNK_S  = 16;
    static constexpr int KV_CHUNK_S  = 128;

    id<MTLBuffer> buf_x            = nil; // [MAX_DRAFT_B, H]
    id<MTLBuffer> buf_ln           = nil; // [MAX_DRAFT_B, H]
    id<MTLBuffer> buf_prep         = nil; // [MAX_DRAFT_B, H]
    id<MTLBuffer> buf_rot          = nil; // [MAX_DRAFT_B, H]
    id<MTLBuffer> buf_dyn          = nil; // [MAX_DRAFT_B, 2 * K_conv * G]
    id<MTLBuffer> buf_q            = nil; // [MAX_DRAFT_B, q_dim]
    id<MTLBuffer> buf_k_prop       = nil; // [MAX_DRAFT_B, kv_dim]
    id<MTLBuffer> buf_v_prop       = nil; // [MAX_DRAFT_B, kv_dim]
    id<MTLBuffer> buf_attn_out     = nil; // [MAX_DRAFT_B, q_dim]
    id<MTLBuffer> buf_sub_out      = nil; // [MAX_DRAFT_B, H]
    id<MTLBuffer> buf_mlp_g        = nil; // [MAX_DRAFT_B, I]
    id<MTLBuffer> buf_mlp_u        = nil; // [MAX_DRAFT_B, I]
    id<MTLBuffer> buf_mlp_act_rot  = nil; // [MAX_DRAFT_B, I]
    id<MTLBuffer> buf_target_chunk = nil; // [FC_CHUNK_S, n_tap * H]
    id<MTLBuffer> buf_target_rot   = nil; // [FC_CHUNK_S, n_tap * H]
    id<MTLBuffer> buf_h_ctx_raw    = nil; // [h_ctx_cap, H]
    id<MTLBuffer> buf_h_ctx        = nil; // [h_ctx_cap, H]
    id<MTLBuffer> buf_k_ctx        = nil; // [KV_CHUNK_S, kv_dim]
    id<MTLBuffer> buf_v_ctx        = nil; // [KV_CHUNK_S, kv_dim]
    int h_ctx_cap = 0;

    uint64_t total_gpu_bytes = 0;

    ~DFlash2DraftEngine() {
        release_mmap();
    }

    void release_mmap() {
        if (mmap_ptr && mmap_ptr != MAP_FAILED) {
            munmap(mmap_ptr, mmap_size);
        }
        mmap_ptr = nullptr;
        mmap_size = 0;
        if (mmap_fd >= 0) {
            close(mmap_fd);
            mmap_fd = -1;
        }
    }

    int cache_offset() const { return ctx_offset_; }
    int cache_len() const { return ctx_len_; }

    void reset() {
        ctx_offset_ = 0;
        ctx_len_ = 0;
    }

    void set_cache_offset(int offset) {
        ctx_offset_ = std::max(0, offset);
        ctx_len_ = 0;
    }

    void trim_cache(int n_trim) {
        if (n_trim <= 0) return;
        int n = std::min(ctx_offset_, n_trim);
        ctx_offset_ -= n;
        ctx_len_ = std::max(0, ctx_len_ - n);
    }

    id<MTLBuffer> alloc_shared(size_t bytes) const {
        size_t aligned = (std::max<size_t>(64, bytes) + 4095ULL) & ~4095ULL;
        id<MTLBuffer> b = [device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        if (!b) {
            fprintf(stderr, "[DFLASH2 ERR] Failed to allocate %.2f MiB Metal buffer!\n", (double)aligned / 1048576.0);
        }
        return b;
    }

    static inline uint64_t s3_lo_bytes_aligned(int M, int K) {
        return (((uint64_t)M * (uint64_t)(K >> 2)) + 63ULL) & ~63ULL;
    }
    static inline uint64_t s3_hi_bytes_aligned(int M, int K) {
        return (((uint64_t)M * (uint64_t)(K >> 3)) + 63ULL) & ~63ULL;
    }
    static inline uint64_t q_bytes_for(int M, int K, uint8_t fmt) {
        if (fmt == 4) return (uint64_t)M * (uint64_t)(K >> 1);
        if (fmt == 2) return (uint64_t)M * (uint64_t)(K >> 2);
        return s3_lo_bytes_aligned(M, K) + s3_hi_bytes_aligned(M, K);
    }
    static inline uint64_t s_bytes_for(int M, int K, uint8_t fmt) {
        if (fmt == 4) return (uint64_t)M * (uint64_t)(K >> 6) * 2ULL;
        return (uint64_t)M * (uint64_t)(K >> 7) * 4ULL;
    }

    // ------------------------------------------------------------------------
    // Compile Metal 4 Shaders (with fallback for pre-Metal-4 devices)
    // ------------------------------------------------------------------------
    bool init_pipelines(id<MTLDevice> dev) {
        device = dev ? dev : MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "[DFLASH2 ERR] No Metal device available.\n");
            return false;
        }
        NSString* src = [NSString stringWithUTF8String:DFLASH2_MSL_SOURCE];
        NSError* err = nil;
        library = nil;
        using_metal4 = false;

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            MTLCompileOptions* opts4 = [[MTLCompileOptions alloc] init];
            opts4.languageVersion = MTLLanguageVersion4_0;
            opts4.mathMode = MTLMathModeFast;
            library = [device newLibraryWithSource:src options:opts4 error:&err];
            if (library) {
                using_metal4 = true;
            } else {
                fprintf(stderr, "[DFLASH2 WARN] Metal 4.0 compile failed, falling back to MSL 3.x:\n%s\n",
                        err ? err.localizedDescription.UTF8String : "unknown");
            }
        }
#endif
        if (!library) {
            err = nil;
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }
            library = [device newLibraryWithSource:src options:opts error:&err];
            if (!library) {
                fprintf(stderr, "[DFLASH2 ERR] MSL compile failed:\n%s\n",
                        err ? err.localizedDescription.UTF8String : "unknown");
                return false;
            }
        }

        auto mk = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) {
                fprintf(stderr, "[DFLASH2 ERR] Missing kernel %s\n", name);
                return nil;
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (!p) {
                fprintf(stderr, "[DFLASH2 ERR] Pipeline %s failed: %s\n",
                        name, perr ? perr.localizedDescription.UTF8String : "unknown");
                return nil;
            }
            return p;
        };

        pso_rmsnorm           = mk("df_rmsnorm_f32");
        pso_rmsnorm_fwht      = mk("df_rmsnorm_fwht128_f32");
        pso_rmsnorm_both_fwht = mk("df_rmsnorm_both_fwht128_f32");
        pso_fwht128           = mk("df_fwht128_f32");
        pso_act_fwht128       = mk("df_act_fwht128_f32");
        pso_gemv_q4           = mk("df_gemv_q4");
        pso_gemv_s3           = mk("df_gemv_s3");
        pso_gemv_s2           = mk("df_gemv_s2");
        pso_gemm_q4_b8        = mk("df_gemm_q4_b8");
        pso_gemm_q4_b16       = mk("df_gemm_q4_b16");
        pso_gemm_s3_b8_32     = mk("df_gemm_s3_b8_32");
        pso_gemm_s3_b16_32    = mk("df_gemm_s3_b16_32");
        pso_gemm_s3_b8        = mk("df_gemm_s3_b8");
        pso_gemm_s3_b16       = mk("df_gemm_s3_b16");
        pso_gemm_s2_b8        = mk("df_gemm_s2_b8");
        pso_gemm_s2_b16       = mk("df_gemm_s2_b16");
        pso_gemm_s2_b16_128   = mk("df_gemm_s2_b16_128");
        pso_dyn_conv          = mk("df_grouped_dyn_conv_f32");
        pso_dyn_conv_fwht     = mk("df_dyn_conv_prep_fwht128_f32");
        pso_kv_write_ctx      = mk("df_kv_write_ctx");
        pso_prop_k_norm       = mk("df_prop_k_norm_rope");
        pso_attn_noncausal    = mk("df_attn_noncausal");
        pso_hproj_f16         = mk("df_hproj_f16");

        return pso_rmsnorm && pso_rmsnorm_fwht && pso_rmsnorm_both_fwht &&
               pso_fwht128 && pso_act_fwht128 &&
               pso_gemv_q4 && pso_gemv_s3 && pso_gemv_s2 &&
               pso_gemm_q4_b8 && pso_gemm_q4_b16 &&
               pso_gemm_s3_b8_32 && pso_gemm_s3_b16_32 &&
               pso_gemm_s3_b8 && pso_gemm_s3_b16 &&
               pso_gemm_s2_b8 && pso_gemm_s2_b16 && pso_gemm_s2_b16_128 &&
               pso_dyn_conv && pso_dyn_conv_fwht &&
               pso_kv_write_ctx && pso_prop_k_norm &&
               pso_attn_noncausal && pso_hproj_f16;
    }

    // ------------------------------------------------------------------------
    // Allocate Scratch + Rotating FP16 KV Cache Buffers
    // ------------------------------------------------------------------------
    bool alloc_runtime_buffers() {
        const int H = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int L = cfg.num_hidden_layers;
        const int q_dim  = cfg.num_attention_heads * cfg.head_dim;
        const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        const int concat_dim = cfg.n_tap() * H;
        const int dyn_dim = cfg.has_conv() ? (2 * cfg.conv_kernel_size * (H / cfg.conv_group_size)) : 64;
        const int max_B = std::max(MAX_DRAFT_B, cfg.block_size);

        kv_max_slots = cfg.all_sliding() ? cfg.keep_ctx() : std::max(cfg.keep_ctx(), 4096);
        uint64_t kv_elems = (uint64_t)L * (uint64_t)cfg.num_key_value_heads * (uint64_t)kv_max_slots * (uint64_t)cfg.head_dim;
        buf_kv_k = alloc_shared(kv_elems * sizeof(uint16_t));
        buf_kv_v = alloc_shared(kv_elems * sizeof(uint16_t));
        if (!buf_kv_k || !buf_kv_v) return false;

        buf_draft_hidden_out = alloc_shared((size_t)max_B * (size_t)H * sizeof(float));
        buf_x            = alloc_shared((size_t)max_B * (size_t)H * sizeof(float));
        buf_ln           = alloc_shared((size_t)max_B * (size_t)H * sizeof(float));
        buf_prep         = alloc_shared((size_t)max_B * (size_t)H * sizeof(float));
        buf_rot          = alloc_shared((size_t)max_B * (size_t)H * sizeof(float));
        buf_dyn          = alloc_shared((size_t)max_B * (size_t)dyn_dim * sizeof(float));
        buf_q            = alloc_shared((size_t)max_B * (size_t)q_dim * sizeof(float));
        buf_k_prop       = alloc_shared((size_t)max_B * (size_t)kv_dim * sizeof(float));
        buf_v_prop       = alloc_shared((size_t)max_B * (size_t)kv_dim * sizeof(float));
        buf_attn_out     = alloc_shared((size_t)max_B * (size_t)q_dim * sizeof(float));
        buf_sub_out      = alloc_shared((size_t)max_B * (size_t)H * sizeof(float));
        buf_mlp_g        = alloc_shared((size_t)max_B * (size_t)I * sizeof(float));
        buf_mlp_u        = alloc_shared((size_t)max_B * (size_t)I * sizeof(float));
        buf_mlp_act_rot  = alloc_shared((size_t)max_B * (size_t)I * sizeof(float));
        buf_target_chunk = alloc_shared((size_t)FC_CHUNK_S * (size_t)concat_dim * sizeof(float));
        buf_target_rot   = alloc_shared((size_t)FC_CHUNK_S * (size_t)concat_dim * sizeof(float));
        buf_k_ctx        = alloc_shared((size_t)KV_CHUNK_S * (size_t)kv_dim * sizeof(float));
        buf_v_ctx        = alloc_shared((size_t)KV_CHUNK_S * (size_t)kv_dim * sizeof(float));

        if (cfg.has_selector()) {
            buf_h_proj = alloc_shared((size_t)max_B * (size_t)cfg.selector_rank * sizeof(float));
        }

        // Start h_ctx scratch at FC_CHUNK_S tokens (~0.85 MB); streaming ingest keeps it <= 64 rows
        ensure_h_ctx_cap(std::min(FC_CHUNK_S, kv_max_slots));

        return buf_draft_hidden_out && buf_x && buf_ln && buf_prep && buf_rot && buf_dyn &&
               buf_q && buf_k_prop && buf_v_prop && buf_attn_out && buf_sub_out &&
               buf_mlp_g && buf_mlp_u && buf_mlp_act_rot && buf_target_chunk && buf_target_rot &&
               buf_h_ctx_raw && buf_h_ctx && buf_k_ctx && buf_v_ctx;
    }

    void ensure_h_ctx_cap(int need_S) {
        if (need_S <= h_ctx_cap) return;
        int new_cap = std::min(std::max(need_S, FC_CHUNK_S), std::max(need_S, kv_max_slots));
        buf_h_ctx_raw = alloc_shared((size_t)new_cap * (size_t)cfg.hidden_size * sizeof(float));
        buf_h_ctx     = alloc_shared((size_t)new_cap * (size_t)cfg.hidden_size * sizeof(float));
        h_ctx_cap = new_cap;
    }

    // ------------------------------------------------------------------------
    // Load Model from <draft_dir> (instant .orodf2/.orodf3 cache or streaming pack)
    // ------------------------------------------------------------------------
    bool load(const std::string& draft_dir, id<MTLDevice> dev, id<MTLCommandQueue> q,
              bool use_cache = true, bool compact_s2 = true) {
        auto t0 = std::chrono::steady_clock::now();
        device = dev ? dev : MTLCreateSystemDefaultDevice();
        queue = q ? q : [device newCommandQueue];
        if (!device || !queue) return false;

        if (!pso_rmsnorm && !init_pipelines(device)) return false;
        if (!cfg.parse_file(draft_dir + "/config.json")) return false;

        // Default compact 2-bit MLP + 3-bit Attn (.orodf2, 0.80 GiB) when working set <= 14 GiB.
        // OROCHI_DFLASH_S3=1 forces .orodf3 (1.09 GiB); OROCHI_DFLASH_S2=1 forces .orodf2.
        bool use_s2 = compact_s2;
        if (const char* env_s3 = std::getenv("OROCHI_DFLASH_S3"); env_s3 && env_s3[0] == '1') {
            use_s2 = false;
        } else if (const char* env_s2 = std::getenv("OROCHI_DFLASH_S2"); env_s2 && env_s2[0] == '1') {
            use_s2 = true;
        } else if (compact_s2 && (uint64_t)[device recommendedMaxWorkingSetSize] > (14ULL << 30)) {
            use_s2 = false;
        }

        const int H = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int L = cfg.num_hidden_layers;
        const int V = cfg.vocab_size;
        const int q_dim  = cfg.num_attention_heads * cfg.head_dim;
        const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        const int concat_dim = cfg.n_tap() * H;
        const int conv_proj_out = cfg.has_conv() ? (2 * cfg.conv_kernel_size * (H / cfg.conv_group_size)) : 0;

        uint8_t fc_fmt      = (concat_dim % 128 == 0) ? 3 : 4;
        uint8_t mlp_gu_fmt  = (H % 128 == 0) ? (use_s2 ? 2 : 3) : 4;
        uint8_t mlp_d_fmt   = (I % 128 == 0) ? (use_s2 ? 2 : 3) : 4;
        uint8_t attn_in_fmt = (use_s2 && H % 128 == 0) ? 3 : 4;
        uint8_t attn_wo_fmt = (use_s2 && q_dim % 128 == 0) ? 3 : 4;
        draft_mlp_bits      = (mlp_gu_fmt == 2 && mlp_d_fmt == 2) ? 2 : 3;

        // Plan single Q slab + single S slab
        uint64_t q_cur = 0, s_cur = 0;
        auto reserve_ref = [&](int M, int K, uint8_t fmt) -> DFSlabRef {
            uint64_t qo = (q_cur + 63ULL) & ~63ULL;
            uint64_t so = (s_cur + 63ULL) & ~63ULL;
            uint64_t qb = q_bytes_for(M, K, fmt);
            uint64_t sb = s_bytes_for(M, K, fmt);
            q_cur = qo + qb;
            s_cur = so + sb;
            DFSlabRef r;
            r.q_off  = qo >> 4;
            r.hi_off = (fmt == 3) ? ((qo + s3_lo_bytes_aligned(M, K)) >> 4) : 0ULL;
            r.s_off  = (fmt == 4) ? (so >> 1) : (so >> 2);
            r.M = (uint32_t)M;
            r.K = (uint32_t)K;
            r.fmt = fmt;
            return r;
        };

        w_fc = reserve_ref(H, concat_dim, fc_fmt);
        layers.assign((size_t)L, DFlash2LayerWeights{});
        for (int li = 0; li < L; ++li) {
            auto& LW = layers[(size_t)li];
            LW.is_sliding = (li < (int)cfg.layer_is_sliding.size() && cfg.layer_is_sliding[(size_t)li] != 0) && cfg.sliding_window > 0;
            LW.has_conv = cfg.has_conv();
            LW.wq = reserve_ref(q_dim, H, attn_in_fmt);
            LW.wk = reserve_ref(kv_dim, H, attn_in_fmt);
            LW.wv = reserve_ref(kv_dim, H, attn_in_fmt);
            LW.wo = reserve_ref(H, q_dim, attn_wo_fmt);
            LW.wgate = reserve_ref(I, H, mlp_gu_fmt);
            LW.wup   = reserve_ref(I, H, mlp_gu_fmt);
            LW.wdown = reserve_ref(H, I, mlp_d_fmt);
            if (LW.has_conv) {
                LW.attn_conv_proj = reserve_ref(conv_proj_out, H, attn_in_fmt);
                LW.mlp_conv_proj  = reserve_ref(conv_proj_out, H, attn_in_fmt);
            }
        }

        q_slab_bytes = (q_cur + 63ULL) & ~63ULL;
        s_slab_bytes = (s_cur + 63ULL) & ~63ULL;
        q_slab = alloc_shared(q_slab_bytes);
        s_slab = alloc_shared(s_slab_bytes);
        if (!q_slab || !s_slab) return false;

        // Calculate tiny F32 blob layout:
        // hidden_norm [H] + final_norm [H] + L * (in_ln [H] + post_attn_ln [H] + q_norm [hd] + k_norm [hd] + 2 * base_kernel [2*K_conv*H])
        const size_t base_k_elems = cfg.has_conv() ? (size_t)(2 * cfg.conv_kernel_size * H) : 0;
        const size_t per_layer_f32_elems = (size_t)H * 2 + (size_t)cfg.head_dim * 2 + base_k_elems * 2;
        const size_t total_f32_elems = (size_t)H * 2 + (size_t)L * per_layer_f32_elems;
        const uint64_t f32_blob_bytes = (uint64_t)total_f32_elems * sizeof(float);
        const uint64_t hproj_f16_bytes = cfg.has_selector() ? ((uint64_t)cfg.selector_rank * (uint64_t)H * sizeof(uint16_t)) : 0ULL;

        auto make_f32_buf = [&](const float* data, size_t n) -> id<MTLBuffer> {
            id<MTLBuffer> b = alloc_shared(n * sizeof(float));
            if (b && data && n > 0) std::memcpy(b.contents, data, n * sizeof(float));
            return b;
        };

        auto unpack_f32_blob = [&](const float* blob) {
            size_t off = 0;
            buf_hidden_norm = make_f32_buf(blob + off, (size_t)H); off += (size_t)H;
            buf_final_norm  = make_f32_buf(blob + off, (size_t)H); off += (size_t)H;
            for (int li = 0; li < L; ++li) {
                auto& LW = layers[(size_t)li];
                LW.in_ln        = make_f32_buf(blob + off, (size_t)H); off += (size_t)H;
                LW.post_attn_ln = make_f32_buf(blob + off, (size_t)H); off += (size_t)H;
                LW.q_norm       = make_f32_buf(blob + off, (size_t)cfg.head_dim); off += (size_t)cfg.head_dim;
                LW.k_norm       = make_f32_buf(blob + off, (size_t)cfg.head_dim); off += (size_t)cfg.head_dim;
                LW.has_qk_norm  = true;
                if (base_k_elems > 0) {
                    LW.attn_conv_base = make_f32_buf(blob + off, base_k_elems); off += base_k_elems;
                    LW.mlp_conv_base  = make_f32_buf(blob + off, base_k_elems); off += base_k_elems;
                }
            }
        };

        const uint64_t cache_magic = (draft_mlp_bits == 2) ? ORODF2_MAGIC : ORODF3_MAGIC;
        const uint32_t cache_flags = (draft_mlp_bits == 2) ? 2u : 0u;
        const char* cache_ext      = (draft_mlp_bits == 2) ? ".orodf2" : ".orodf3";
        std::string cache_path     = draft_dir + "/model.safetensors" + cache_ext;
        auto header_matches = [&](const Orodf3Header& h) -> bool {
            return h.magic == cache_magic && h.version == 1 &&
                   h.format_flags == cache_flags &&
                   h.hidden_size == (uint32_t)H &&
                   h.intermediate_size == (uint32_t)I &&
                   h.num_hidden_layers == (uint32_t)L &&
                   h.num_attention_heads == (uint32_t)cfg.num_attention_heads &&
                   h.num_key_value_heads == (uint32_t)cfg.num_key_value_heads &&
                   h.head_dim == (uint32_t)cfg.head_dim &&
                   h.vocab_size == (uint32_t)V &&
                   h.n_tap == (uint32_t)cfg.n_tap() &&
                   h.conv_kernel_size == (uint32_t)cfg.conv_kernel_size &&
                   h.conv_group_size == (uint32_t)cfg.conv_group_size &&
                   h.selector_rank == (uint32_t)cfg.selector_rank &&
                   h.q_slab_bytes == q_slab_bytes &&
                   h.s_slab_bytes == s_slab_bytes &&
                   h.f32_blob_bytes == f32_blob_bytes &&
                   h.hproj_f16_bytes == hproj_f16_bytes;
        };

        auto mmap_codebooks_from_cache = [&](const Orodf3Header& h) -> bool {
            if (!cfg.has_selector()) return true;
            release_mmap();
            struct stat st{};
            if (stat(cache_path.c_str(), &st) != 0 || st.st_size <= 0) return false;
            int fd = open(cache_path.c_str(), O_RDONLY);
            if (fd < 0) return false;
            long pg = sysconf(_SC_PAGESIZE);
            uint64_t page_sz = (pg > 0) ? (uint64_t)pg : 4096ULL;
            uint64_t map_off = (h.pred_q_offset / page_sz) * page_sz;
            if (map_off >= (uint64_t)st.st_size) { close(fd); return false; }
            size_t map_len = (size_t)((uint64_t)st.st_size - map_off);
            void* p = mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, (off_t)map_off);
            if (p == MAP_FAILED) { close(fd); return false; }
            madvise(p, map_len, MADV_RANDOM);
            mmap_fd = fd;
            mmap_ptr = p;
            mmap_size = map_len;
            const uint8_t* base = (const uint8_t*)mmap_ptr;
            pred_cb_q  = (const int8_t*)(base + (h.pred_q_offset  - map_off));
            pred_cb_sc = (const float*) (base + (h.pred_sc_offset - map_off));
            succ_cb_q  = (const int8_t*)(base + (h.succ_q_offset  - map_off));
            succ_cb_sc = (const float*) (base + (h.succ_sc_offset - map_off));
            return true;
        };

        // 1. Try instant .orodf2 / .orodf3 cache boot (F_NOCACHE for slabs + zero-RSS mmap for INT8 codebooks)
        if (use_cache) {
            if (FILE* cf = std::fopen(cache_path.c_str(), "rb")) {
#if defined(F_NOCACHE)
                fcntl(fileno(cf), F_NOCACHE, 1);
#endif
                Orodf3Header hdr{};
                if (std::fread(&hdr, sizeof(hdr), 1, cf) == 1 && header_matches(hdr)) {
                    bool ok = true;
                    if (std::fread(q_slab.contents, 1, (size_t)q_slab_bytes, cf) != (size_t)q_slab_bytes) ok = false;
                    if (ok && std::fread(s_slab.contents, 1, (size_t)s_slab_bytes, cf) != (size_t)s_slab_bytes) ok = false;
                    std::vector<float> f32_blob(total_f32_elems);
                    if (ok && std::fread(f32_blob.data(), 1, (size_t)f32_blob_bytes, cf) != (size_t)f32_blob_bytes) ok = false;
                    if (ok && hproj_f16_bytes > 0) {
                        buf_sel_hproj_f16 = alloc_shared((size_t)hproj_f16_bytes);
                        if (!buf_sel_hproj_f16 || std::fread(buf_sel_hproj_f16.contents, 1, (size_t)hproj_f16_bytes, cf) != (size_t)hproj_f16_bytes) ok = false;
                    }
                    std::fclose(cf);
                    if (ok && mmap_codebooks_from_cache(hdr)) {
                        unpack_f32_blob(f32_blob.data());
                        if (!alloc_runtime_buffers()) return false;
                        total_gpu_bytes = q_slab_bytes + s_slab_bytes + f32_blob_bytes + hproj_f16_bytes
                                        + (uint64_t)buf_kv_k.length + (uint64_t)buf_kv_v.length;
                        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        printf("[DFLASH2 READY] Instant %s boot (%s | MLP S%d | %.2f GiB GPU, 0 B GPU codebooks) in %.2fs from %s\n",
                               cache_ext, using_metal4 ? "Metal 4 matmul2d" : "MSL simdgroup", draft_mlp_bits,
                               (double)total_gpu_bytes / 1073741824.0, dt, cache_path.c_str());
                        fflush(stdout);
                        reset();
                        return true;
                    }
                } else {
                    std::fclose(cf);
                }
            }
        }

        // 2. Cold streaming pack from <draft_dir>/*.safetensors (F_NOCACHE, tensor-by-tensor)
        DFSafetensorsIndex st;
        if (!st.open_dir(draft_dir)) return false;

        printf("[DFLASH2] Packing %s (%s | L=%d H=%d I=%d n_tap=%d conv=%d/%d sel=%d@top%d) -> %.2f GiB GPU slabs...\n",
               draft_dir.c_str(), using_metal4 ? "Metal 4 matmul2d" : "MSL simdgroup",
               L, H, I, cfg.n_tap(), cfg.conv_kernel_size, cfg.conv_group_size,
               cfg.selector_rank, cfg.selector_top_k,
               (double)(q_slab_bytes + s_slab_bytes) / 1073741824.0);
        fflush(stdout);

        int n_threads = std::max(1, std::min(8, (int)std::thread::hardware_concurrency()));
        auto par_for = [&](int total, auto fn) {
            std::vector<std::thread> ts;
            for (int t = 0; t < n_threads; ++t) {
                int r0 = (int)((int64_t)total * t / n_threads);
                int r1 = (int)((int64_t)total * (t + 1) / n_threads);
                ts.emplace_back([r0, r1, &fn]() { for (int r = r0; r < r1; ++r) fn(r); });
            }
            for (auto& th : ts) th.join();
        };

        auto q_ptr = [&](const DFSlabRef& r) -> uint8_t* {
            return (uint8_t*)q_slab.contents + (r.q_off << 4);
        };
        auto hi_ptr = [&](const DFSlabRef& r) -> uint32_t* {
            return (uint32_t*)((uint8_t*)q_slab.contents + (r.hi_off << 4));
        };
        auto s_ptr = [&](const DFSlabRef& r) -> uint16_t* {
            uint64_t boff = (r.fmt == 4) ? (r.s_off << 1) : (r.s_off << 2);
            return (uint16_t*)((uint8_t*)s_slab.contents + boff);
        };

        auto pack_mat = [&](const std::string& name, const DFSlabRef& ref) -> bool {
            const auto* e = st.find_any(name);
            if (!e || e->shape.size() != 2) {
                fprintf(stderr, "[DFLASH2 ERR] Missing 2D tensor: %s\n", name.c_str());
                return false;
            }
            int M = (int)e->shape[0], K = (int)e->shape[1];
            if (M != (int)ref.M || K != (int)ref.K) {
                fprintf(stderr, "[DFLASH2 ERR] Shape mismatch on %s: got [%d,%d], expected [%u,%u]\n",
                        name.c_str(), M, K, ref.M, ref.K);
                return false;
            }
            size_t elem_sz = (e->dtype == 2) ? 4 : 2;
            size_t row_bytes = (size_t)K * elem_sz;
            std::vector<uint8_t> raw;
            if (!st.read_raw(*e, raw, (size_t)M * row_bytes)) return false;

            if (ref.fmt == 4) {
                uint8_t*  dq = q_ptr(ref);
                uint16_t* ds = s_ptr(ref);
                size_t qs = (size_t)(K >> 1);
                size_t ss = (size_t)(K >> 6);
                par_for(M, [&](int r) {
                    std::vector<float> row_f((size_t)K);
                    DFSafetensorsIndex::decode_row_to_f32(raw.data() + (size_t)r * row_bytes, e->dtype, K, row_f.data());
                    df_pack_row_q4_g64(row_f.data(), K, dq + (size_t)r * qs, ds + (size_t)r * ss);
                });
            } else if (ref.fmt == 2) {
                uint8_t*  dq = q_ptr(ref);
                uint16_t* ds = s_ptr(ref);
                size_t qs = (size_t)(K >> 2);
                size_t ss = (size_t)(K >> 7) * 2ULL;
                par_for(M, [&](int r) {
                    std::vector<float> row_f((size_t)K);
                    DFSafetensorsIndex::decode_row_to_f32(raw.data() + (size_t)r * row_bytes, e->dtype, K, row_f.data());
                    df_fwht128_cpu_inplace(row_f.data(), K);
                    df_pack_row_s2_g128(row_f.data(), K, dq + (size_t)r * qs, ds + (size_t)r * ss);
                });
            } else {
                uint32_t* dlo = (uint32_t*)q_ptr(ref);
                uint32_t* dhi = hi_ptr(ref);
                uint16_t* ds  = s_ptr(ref);
                size_t lo_s = (size_t)(K >> 4);
                size_t hi_s = (size_t)(K >> 5);
                size_t ss   = (size_t)(K >> 7) * 2ULL;
                par_for(M, [&](int r) {
                    std::vector<float> row_f((size_t)K);
                    DFSafetensorsIndex::decode_row_to_f32(raw.data() + (size_t)r * row_bytes, e->dtype, K, row_f.data());
                    df_fwht128_cpu_inplace(row_f.data(), K);
                    df_pack_row_s3_g128_soa(row_f.data(), K,
                                            dlo + (size_t)r * lo_s,
                                            dhi + (size_t)r * hi_s,
                                            ds  + (size_t)r * ss);
                });
            }
            return true;
        };

        // Pack fc.weight and all draft layers' heavy matrices
        if (!pack_mat("fc.weight", w_fc)) return false;
        for (int li = 0; li < L; ++li) {
            auto& LW = layers[(size_t)li];
            std::string bp = "layers." + std::to_string(li) + ".";
            if (!pack_mat(bp + "self_attn.q_proj.weight", LW.wq)) return false;
            if (!pack_mat(bp + "self_attn.k_proj.weight", LW.wk)) return false;
            if (!pack_mat(bp + "self_attn.v_proj.weight", LW.wv)) return false;
            if (!pack_mat(bp + "self_attn.o_proj.weight", LW.wo)) return false;
            if (!pack_mat(bp + "mlp.gate_proj.weight", LW.wgate)) return false;
            if (!pack_mat(bp + "mlp.up_proj.weight",   LW.wup))   return false;
            if (!pack_mat(bp + "mlp.down_proj.weight", LW.wdown)) return false;
            if (LW.has_conv) {
                if (!pack_mat(bp + "attention_conv.kernel_projection.weight", LW.attn_conv_proj)) return false;
                if (!pack_mat(bp + "mlp_conv.kernel_projection.weight",       LW.mlp_conv_proj))  return false;
            }
        }

        // Gather all tiny F32 tensors into contiguous blob
        std::vector<float> f32_blob;
        f32_blob.reserve(total_f32_elems);
        auto append_f32 = [&](const std::string& name, size_t expected_elems, float fallback_val = 1.0f) -> bool {
            std::vector<float> v;
            if (!st.read_tensor_f32(name, v)) {
                fprintf(stderr, "[DFLASH2 WARN] Missing F32 tensor %s, filling with %.1f\n", name.c_str(), fallback_val);
                v.assign(expected_elems, fallback_val);
            }
            if (v.size() != expected_elems) {
                fprintf(stderr, "[DFLASH2 ERR] Tensor %s size mismatch: got %zu, expected %zu\n",
                        name.c_str(), v.size(), expected_elems);
                return false;
            }
            f32_blob.insert(f32_blob.end(), v.begin(), v.end());
            return true;
        };

        if (!append_f32("hidden_norm.weight", (size_t)H)) return false;
        if (!append_f32("norm.weight", (size_t)H)) return false;
        for (int li = 0; li < L; ++li) {
            std::string bp = "layers." + std::to_string(li) + ".";
            if (!append_f32(bp + "input_layernorm.weight", (size_t)H)) return false;
            if (!append_f32(bp + "post_attention_layernorm.weight", (size_t)H)) return false;
            if (!append_f32(bp + "self_attn.q_norm.weight", (size_t)cfg.head_dim)) return false;
            if (!append_f32(bp + "self_attn.k_norm.weight", (size_t)cfg.head_dim)) return false;
            if (base_k_elems > 0) {
                if (!append_f32(bp + "attention_conv.base_kernel", base_k_elems, 0.0f)) return false;
                if (!append_f32(bp + "mlp_conv.base_kernel",       base_k_elems, 0.0f)) return false;
            }
        }
        unpack_f32_blob(f32_blob.data());

        // Pack CandidateSelector (hidden_projection -> FP16 shared; codebooks -> symmetric INT8 CPU)
        if (cfg.has_selector()) {
            const int R = cfg.selector_rank;
            std::vector<float> hp;
            if (!st.read_tensor_f32("candidate_selector.hidden_projection.weight", hp) ||
                hp.size() != (size_t)R * (size_t)H) {
                fprintf(stderr, "[DFLASH2 ERR] Missing/invalid candidate_selector.hidden_projection.weight\n");
                return false;
            }
            buf_sel_hproj_f16 = alloc_shared((size_t)hproj_f16_bytes);
            if (!buf_sel_hproj_f16) return false;
            uint16_t* hp16 = (uint16_t*)buf_sel_hproj_f16.contents;
            for (size_t i = 0; i < hp.size(); ++i) hp16[i] = df_f32_to_fp16(hp[i]);

            auto pack_codebook = [&](const std::string& name, std::vector<int8_t>& out_q, std::vector<float>& out_sc) -> bool {
                const auto* e = st.find_any(name);
                if (!e || e->shape.size() != 2 || e->shape[0] != V || e->shape[1] != R) {
                    fprintf(stderr, "[DFLASH2 ERR] Missing/invalid codebook %s\n", name.c_str());
                    return false;
                }
                size_t elem_sz = (e->dtype == 2) ? 4 : 2;
                size_t row_bytes = (size_t)R * elem_sz;
                std::vector<uint8_t> raw;
                if (!st.read_raw(*e, raw, (size_t)V * row_bytes)) return false;

                out_q.resize((size_t)V * (size_t)R);
                out_sc.resize((size_t)V);
                par_for(V, [&](int r) {
                    std::vector<float> row_f((size_t)R);
                    DFSafetensorsIndex::decode_row_to_f32(raw.data() + (size_t)r * row_bytes, e->dtype, R, row_f.data());
                    df_pack_row_i8(row_f.data(), R, out_q.data() + (size_t)r * (size_t)R, out_sc[(size_t)r]);
                });
                return true;
            };

            if (!pack_codebook("candidate_selector.predecessor_codebook", owned_pred_q, owned_pred_sc)) return false;
            if (!pack_codebook("candidate_selector.successor_codebook",   owned_succ_q, owned_succ_sc)) return false;
            pred_cb_q  = owned_pred_q.data();
            pred_cb_sc = owned_pred_sc.data();
            succ_cb_q  = owned_succ_q.data();
            succ_cb_sc = owned_succ_sc.data();
        }

        // Write versioned .orodf2 / .orodf3 cache atomically (write .tmp then rename)
        if (use_cache) {
            std::string tmp_path = cache_path + ".tmp";
            if (FILE* cf = std::fopen(tmp_path.c_str(), "wb")) {
#if defined(F_NOCACHE)
                fcntl(fileno(cf), F_NOCACHE, 1);
#endif
                Orodf3Header hdr{};
                hdr.magic = cache_magic;
                hdr.version = 1;
                hdr.hidden_size = (uint32_t)H;
                hdr.intermediate_size = (uint32_t)I;
                hdr.num_hidden_layers = (uint32_t)L;
                hdr.num_attention_heads = (uint32_t)cfg.num_attention_heads;
                hdr.num_key_value_heads = (uint32_t)cfg.num_key_value_heads;
                hdr.head_dim = (uint32_t)cfg.head_dim;
                hdr.vocab_size = (uint32_t)V;
                hdr.n_tap = (uint32_t)cfg.n_tap();
                hdr.conv_kernel_size = (uint32_t)cfg.conv_kernel_size;
                hdr.conv_group_size = (uint32_t)cfg.conv_group_size;
                hdr.selector_rank = (uint32_t)cfg.selector_rank;
                hdr.format_flags = cache_flags;
                hdr.q_slab_bytes = q_slab_bytes;
                hdr.s_slab_bytes = s_slab_bytes;
                hdr.f32_blob_bytes = f32_blob_bytes;
                hdr.hproj_f16_bytes = hproj_f16_bytes;

                uint64_t off = sizeof(hdr) + q_slab_bytes + s_slab_bytes + f32_blob_bytes + hproj_f16_bytes;
                uint64_t cb_q_bytes  = cfg.has_selector() ? ((uint64_t)V * (uint64_t)cfg.selector_rank) : 0ULL;
                uint64_t cb_sc_bytes = cfg.has_selector() ? ((uint64_t)V * sizeof(float)) : 0ULL;
                auto pad16 = [](uint64_t x) { return (x + 15ULL) & ~15ULL; };
                uint64_t p0 = pad16(off);
                hdr.pred_q_offset  = p0;
                uint64_t p1 = pad16(p0 + cb_q_bytes);
                hdr.pred_sc_offset = p1;
                uint64_t p2 = pad16(p1 + cb_sc_bytes);
                hdr.succ_q_offset  = p2;
                uint64_t p3 = pad16(p2 + cb_q_bytes);
                hdr.succ_sc_offset = p3;

                bool ok = true;
                auto write_zeros = [&](uint64_t n) {
                    static const uint8_t z[16] = {};
                    while (n > 0 && ok) {
                        size_t c = (size_t)std::min<uint64_t>(n, 16ULL);
                        if (std::fwrite(z, 1, c, cf) != c) ok = false;
                        n -= c;
                    }
                };
                if (std::fwrite(&hdr, sizeof(hdr), 1, cf) != 1) ok = false;
                if (ok && std::fwrite(q_slab.contents, 1, (size_t)q_slab_bytes, cf) != (size_t)q_slab_bytes) ok = false;
                if (ok && std::fwrite(s_slab.contents, 1, (size_t)s_slab_bytes, cf) != (size_t)s_slab_bytes) ok = false;
                if (ok && std::fwrite(f32_blob.data(), 1, (size_t)f32_blob_bytes, cf) != (size_t)f32_blob_bytes) ok = false;
                if (ok && hproj_f16_bytes > 0 &&
                    std::fwrite(buf_sel_hproj_f16.contents, 1, (size_t)hproj_f16_bytes, cf) != (size_t)hproj_f16_bytes) ok = false;
                if (ok && cfg.has_selector()) {
                    write_zeros(p0 - off);
                    if (ok && std::fwrite(owned_pred_q.data(), 1, (size_t)cb_q_bytes, cf) != (size_t)cb_q_bytes) ok = false;
                    write_zeros(p1 - (p0 + cb_q_bytes));
                    if (ok && std::fwrite(owned_pred_sc.data(), 1, (size_t)cb_sc_bytes, cf) != (size_t)cb_sc_bytes) ok = false;
                    write_zeros(p2 - (p1 + cb_sc_bytes));
                    if (ok && std::fwrite(owned_succ_q.data(), 1, (size_t)cb_q_bytes, cf) != (size_t)cb_q_bytes) ok = false;
                    write_zeros(p3 - (p2 + cb_q_bytes));
                    if (ok && std::fwrite(owned_succ_sc.data(), 1, (size_t)cb_sc_bytes, cf) != (size_t)cb_sc_bytes) ok = false;
                }
                std::fclose(cf);
                if (ok && std::rename(tmp_path.c_str(), cache_path.c_str()) == 0) {
                    // Switch codebooks from 104 MB heap RAM to zero-RSS file-backed mmap
                    if (mmap_codebooks_from_cache(hdr)) {
                        std::vector<int8_t>().swap(owned_pred_q);
                        std::vector<float>().swap(owned_pred_sc);
                        std::vector<int8_t>().swap(owned_succ_q);
                        std::vector<float>().swap(owned_succ_sc);
                    }
                } else {
                    std::remove(tmp_path.c_str());
                }
            }
        }

        if (!alloc_runtime_buffers()) return false;
        total_gpu_bytes = q_slab_bytes + s_slab_bytes + f32_blob_bytes + hproj_f16_bytes
                        + (uint64_t)buf_kv_k.length + (uint64_t)buf_kv_v.length;
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[DFLASH2 READY] Packed & cached %s (%s | MLP S%d | %.2f GiB GPU, 0 B GPU codebooks) in %.2fs -> %s\n",
               cache_ext, using_metal4 ? "Metal 4 matmul2d" : "MSL simdgroup", draft_mlp_bits,
               (double)total_gpu_bytes / 1073741824.0, dt, cache_path.c_str());
        fflush(stdout);
        reset();
        return true;
    }

    // ------------------------------------------------------------------------
    // GPU Dispatch Helpers (encoded into a single MTLComputeCommandEncoder)
    // ------------------------------------------------------------------------
    void enc_mat(id<MTLComputeCommandEncoder> enc, const DFSlabRef& w,
                 id<MTLBuffer> x_buf, id<MTLBuffer> y_buf,
                 int B, uint32_t x_off_floats = 0, uint32_t x_stride = 0,
                 uint32_t y_off_floats = 0, uint32_t y_stride = 0,
                 uint32_t add_mode = 0, float scale_out = 1.0f) const {
        if (B <= 0 || w.M == 0 || w.K == 0) return;
        uint32_t xs = (x_stride > 0) ? x_stride : w.K;
        uint32_t ys = (y_stride > 0) ? y_stride : w.M;

        if (B == 1) {
            DFMatPC pc{};
            pc.q_off = w.q_off; pc.hi_off = w.hi_off; pc.s_off = w.s_off;
            pc.M = w.M; pc.K = w.K; pc.B = 1;
            pc.x_off_f4 = x_off_floats >> 2;
            pc.x_stride = xs;
            pc.y_off = y_off_floats;
            pc.y_stride = ys;
            pc.add_mode = add_mode;
            pc.scale_out = scale_out;
            id<MTLComputePipelineState> pso = (w.fmt == 2) ? pso_gemv_s2
                                            : ((w.fmt == 3) ? pso_gemv_s3 : pso_gemv_q4);
            [enc setComputePipelineState:pso];
            [enc setBuffer:q_slab offset:0 atIndex:0];
            [enc setBuffer:s_slab offset:0 atIndex:1];
            [enc setBuffer:x_buf  offset:0 atIndex:2];
            [enc setBuffer:y_buf  offset:0 atIndex:3];
            [enc setBytes:&pc length:sizeof(pc) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((w.M + 15u) / 16u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }

        // Chunked B=2..16 (handles arbitrary S > 16 with specialized B<=8 & B<=16 Metal 4 pipelines)
        [enc setBuffer:q_slab offset:0 atIndex:0];
        [enc setBuffer:s_slab offset:0 atIndex:1];
        [enc setBuffer:x_buf  offset:0 atIndex:2];
        [enc setBuffer:y_buf  offset:0 atIndex:3];
        for (int b0 = 0; b0 < B; b0 += 16) {
            int chunk = std::min(16, B - b0);
            id<MTLComputePipelineState> pso = nil;
            uint32_t row_tile = 64u;
            NSUInteger tpg = 128u;
            if (w.fmt == 2) {
                if (chunk <= 8) {
                    pso = pso_gemm_s2_b8;
                    row_tile = 64u;
                    tpg = 128u;
                } else if (w.M >= 12288u) {
                    pso = pso_gemm_s2_b16_128;
                    row_tile = 128u;
                    tpg = 256u;
                } else {
                    pso = pso_gemm_s2_b16;
                    row_tile = 64u;
                    tpg = 128u;
                }
            } else if (w.fmt == 3) {
                if (w.M <= 2048u) {
                    pso = (chunk <= 8) ? pso_gemm_s3_b8_32 : pso_gemm_s3_b16_32;
                    row_tile = 32u;
                    tpg = 64u;
                } else {
                    pso = (chunk <= 8) ? pso_gemm_s3_b8 : pso_gemm_s3_b16;
                    row_tile = 64u;
                    tpg = 128u;
                }
            } else {
                pso = (chunk <= 8) ? pso_gemm_q4_b8 : pso_gemm_q4_b16;
                row_tile = 64u;
                tpg = 256u;
            }
            [enc setComputePipelineState:pso];
            DFMatPC pc{};
            pc.q_off = w.q_off; pc.hi_off = w.hi_off; pc.s_off = w.s_off;
            pc.M = w.M; pc.K = w.K; pc.B = (uint32_t)chunk;
            pc.x_off_f4 = (x_off_floats + (uint32_t)b0 * xs) >> 2;
            pc.x_stride = xs;
            pc.y_off    = y_off_floats + (uint32_t)b0 * ys;
            pc.y_stride = ys;
            pc.add_mode = add_mode;
            pc.scale_out = scale_out;
            [enc setBytes:&pc length:sizeof(pc) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((w.M + row_tile - 1u) / row_tile, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        }
    }

    void enc_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> y,
                     int B, int H, uint32_t x_off = 0, uint32_t y_off = 0) const {
        if (B <= 0) return;
        DFRmsNormPC pc{(uint32_t)H, x_off, y_off, cfg.rms_norm_eps};
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_rmsnorm_fwht128(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> y,
                             int B, int H, uint32_t x_off = 0, uint32_t y_off = 0) const {
        if (B <= 0) return;
        DFRmsNormPC pc{(uint32_t)H, x_off, y_off, cfg.rms_norm_eps};
        [enc setComputePipelineState:pso_rmsnorm_fwht];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_rmsnorm_both_fwht128(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w,
                                  id<MTLBuffer> y_norm, id<MTLBuffer> y_rot,
                                  int B, int H, uint32_t x_off = 0, uint32_t y_off = 0) const {
        if (B <= 0) return;
        DFRmsNormPC pc{(uint32_t)H, x_off, y_off, cfg.rms_norm_eps};
        [enc setComputePipelineState:pso_rmsnorm_both_fwht];
        [enc setBuffer:x      offset:0 atIndex:0];
        [enc setBuffer:w      offset:0 atIndex:1];
        [enc setBuffer:y_norm offset:0 atIndex:2];
        [enc setBuffer:y_rot  offset:0 atIndex:3];
        [enc setBytes:&pc length:sizeof(pc) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_fwht128(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_in, id<MTLBuffer> x_out,
                     uint32_t total_n, uint32_t x_off_f4 = 0, uint32_t y_off_f4 = 0) const {
        if (total_n == 0) return;
        DFFwhtPC pc{total_n, x_off_f4, y_off_f4, 0u};
        [enc setComputePipelineState:pso_fwht128];
        [enc setBuffer:x_in  offset:0 atIndex:0];
        [enc setBuffer:x_out offset:0 atIndex:1];
        [enc setBytes:&pc length:sizeof(pc) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((total_n + 511u) / 512u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_act_fwht128(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> a_in, id<MTLBuffer> b_in,
                         id<MTLBuffer> x_out, uint32_t total_n, uint32_t mode = 0u) const {
        if (total_n == 0) return;
        DFFwhtPC pc{total_n, 0u, 0u, mode};
        [enc setComputePipelineState:pso_act_fwht128];
        [enc setBuffer:a_in  offset:0 atIndex:0];
        [enc setBuffer:b_in  offset:0 atIndex:1];
        [enc setBuffer:x_out offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((total_n + 511u) / 512u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_dyn_conv(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> hidden, id<MTLBuffer> dyn,
                      id<MTLBuffer> base_k, id<MTLBuffer> out, int B, uint32_t side,
                      uint32_t add_mode = 0u) const {
        DFConvPC pc{};
        pc.B = (uint32_t)B;
        pc.H = (uint32_t)cfg.hidden_size;
        pc.K_conv = (uint32_t)cfg.conv_kernel_size;
        pc.group_size = (uint32_t)cfg.conv_group_size;
        pc.num_groups = pc.H / pc.group_size;
        pc.side = side;
        pc.add_mode = add_mode;
        uint32_t total = pc.B * pc.H;
        [enc setComputePipelineState:pso_dyn_conv];
        [enc setBuffer:hidden offset:0 atIndex:0];
        [enc setBuffer:dyn    offset:0 atIndex:1];
        [enc setBuffer:base_k offset:0 atIndex:2];
        [enc setBuffer:out    offset:0 atIndex:3];
        [enc setBytes:&pc length:sizeof(pc) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_dyn_conv_prep_fwht128(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> hidden, id<MTLBuffer> dyn,
                                   id<MTLBuffer> base_k, id<MTLBuffer> out_rot, int B) const {
        DFConvPC pc{};
        pc.B = (uint32_t)B;
        pc.H = (uint32_t)cfg.hidden_size;
        pc.K_conv = (uint32_t)cfg.conv_kernel_size;
        pc.group_size = (uint32_t)cfg.conv_group_size;
        pc.num_groups = pc.H / pc.group_size;
        pc.side = 0u;
        pc.add_mode = 0u;
        uint32_t total_blks = pc.B * (pc.H >> 7u);
        [enc setComputePipelineState:pso_dyn_conv_fwht];
        [enc setBuffer:hidden  offset:0 atIndex:0];
        [enc setBuffer:dyn     offset:0 atIndex:1];
        [enc setBuffer:base_k  offset:0 atIndex:2];
        [enc setBuffer:out_rot offset:0 atIndex:3];
        [enc setBytes:&pc length:sizeof(pc) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((total_blks + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Shared Attention/MLP sublayer prep: RMSNorm + optional GroupedDynamicCausalConv prepare + FWHT-128
    id<MTLBuffer> enc_sublayer_prep(id<MTLComputeCommandEncoder> enc,
                                    id<MTLBuffer> norm_w,
                                    bool has_conv,
                                    const DFSlabRef& conv_proj,
                                    id<MTLBuffer> conv_base,
                                    uint8_t next_mat_fmt,
                                    int B, int H, bool h_mod128) const {
        if (has_conv) {
            id<MTLBuffer> conv_in = buf_ln;
            if (conv_proj.fmt != 4 && h_mod128) {
                enc_rmsnorm_both_fwht128(enc, buf_x, norm_w, buf_ln, buf_rot, B, H);
                conv_in = buf_rot;
            } else {
                enc_rmsnorm(enc, buf_x, norm_w, buf_ln, B, H);
                if (conv_proj.fmt != 4) {
                    enc_fwht128(enc, buf_ln, buf_rot, (uint32_t)(B * H));
                    conv_in = buf_rot;
                }
            }
            enc_mat(enc, conv_proj, conv_in, buf_dyn, B);
            if (next_mat_fmt != 4 && h_mod128) {
                enc_dyn_conv_prep_fwht128(enc, buf_ln, buf_dyn, conv_base, buf_rot, B);
                return buf_rot;
            }
            enc_dyn_conv(enc, buf_ln, buf_dyn, conv_base, buf_prep, B, 0u, 0u);
            if (next_mat_fmt != 4) {
                enc_fwht128(enc, buf_prep, buf_rot, (uint32_t)(B * H));
                return buf_rot;
            }
            return buf_prep;
        }
        if (next_mat_fmt != 4 && h_mod128) {
            enc_rmsnorm_fwht128(enc, buf_x, norm_w, buf_rot, B, H);
            return buf_rot;
        }
        enc_rmsnorm(enc, buf_x, norm_w, buf_ln, B, H);
        if (next_mat_fmt != 4) {
            enc_fwht128(enc, buf_ln, buf_rot, (uint32_t)(B * H));
            return buf_rot;
        }
        return buf_ln;
    }

    void enc_fc_norm(id<MTLComputeCommandEncoder> enc, int len, uint32_t y_off, bool ctx_kv_rotated) const {
        const int H = cfg.hidden_size;
        const int concat_dim = cfg.n_tap() * H;
        id<MTLBuffer> fc_in = buf_target_chunk;
        if (w_fc.fmt != 4) {
            enc_fwht128(enc, buf_target_chunk, buf_target_rot, (uint32_t)(len * concat_dim));
            fc_in = buf_target_rot;
        }
        enc_mat(enc, w_fc, fc_in, buf_h_ctx_raw, len, 0u, (uint32_t)concat_dim, y_off, (uint32_t)H);
        if (ctx_kv_rotated) {
            enc_rmsnorm_fwht128(enc, buf_h_ctx_raw, buf_hidden_norm, buf_h_ctx, len, H, y_off, y_off);
        } else {
            enc_rmsnorm(enc, buf_h_ctx_raw, buf_hidden_norm, buf_h_ctx, len, H, y_off, y_off);
        }
    }

    void enc_kv_write_layer(id<MTLComputeCommandEncoder> enc, int li, uint64_t kv_off,
                            int len, int pos0, uint32_t h_off_floats = 0u) const {
        const auto& LW = layers[(size_t)li];
        const int H = cfg.hidden_size;
        const int n_kv = cfg.num_key_value_heads;
        const int hd = cfg.head_dim;

        enc_mat(enc, LW.wk, buf_h_ctx, buf_k_ctx, len, h_off_floats, (uint32_t)H, 0u, (uint32_t)(n_kv * hd));
        enc_mat(enc, LW.wv, buf_h_ctx, buf_v_ctx, len, h_off_floats, (uint32_t)H, 0u, (uint32_t)(n_kv * hd));

        DFKvWritePC kpc{};
        kpc.kv_layer_off = kv_off;
        kpc.S = (uint32_t)len;
        kpc.pos0 = (uint32_t)pos0;
        kpc.n_kv = (uint32_t)n_kv;
        kpc.hd = (uint32_t)hd;
        kpc.max_slots = (uint32_t)kv_max_slots;
        kpc.is_sliding = LW.is_sliding ? 1u : 0u;
        kpc.has_qk_norm = LW.has_qk_norm ? 1u : 0u;
        kpc.eps = cfg.rms_norm_eps;
        kpc.rope_theta = cfg.rope_theta;
        [enc setComputePipelineState:pso_kv_write_ctx];
        [enc setBuffer:buf_k_ctx offset:0 atIndex:0];
        [enc setBuffer:buf_v_ctx offset:0 atIndex:1];
        [enc setBuffer:LW.k_norm offset:0 atIndex:2];
        [enc setBuffer:buf_kv_k  offset:0 atIndex:3];
        [enc setBuffer:buf_kv_v  offset:0 atIndex:4];
        [enc setBytes:&kpc length:sizeof(kpc) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(len * n_kv), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Stream context-only target hidden states directly into DFlash-2's rotating FP16 KV cache
    // in bounded chunks (<= min(FC_CHUNK_S, KV_CHUNK_S) rows) so buf_h_ctx never balloons.
    void ingest_context_only(const float* new_target_hidden_f32, int S) {
        if (S <= 0 || !new_target_hidden_f32) return;
        const int H = cfg.hidden_size;
        const int L = cfg.num_hidden_layers;
        const int n_kv = cfg.num_key_value_heads;
        const int hd = cfg.head_dim;
        const int concat_dim = cfg.n_tap() * H;
        const int keep_ctx = cfg.keep_ctx();

        const float* tgt_ptr = new_target_hidden_f32;
        if (cfg.all_sliding() && S > keep_ctx) {
            int skip = S - keep_ctx;
            tgt_ptr += (size_t)skip * (size_t)concat_dim;
            S = keep_ctx;
            ctx_offset_ += skip;
            ctx_len_ = 0;
        }

        const int max_chunk = std::min(FC_CHUNK_S, KV_CHUNK_S);
        ensure_h_ctx_cap(std::min(S, max_chunk));

        const bool ctx_kv_rotated = (!layers.empty() && layers[0].wk.fmt != 4);
        const uint64_t layer_kv_stride = (uint64_t)n_kv * (uint64_t)kv_max_slots * (uint64_t)hd;

        for (int c0 = 0; c0 < S; c0 += max_chunk) {
            const int chunk = std::min(max_chunk, S - c0);
            std::memcpy(buf_target_chunk.contents,
                        tgt_ptr + (size_t)c0 * (size_t)concat_dim,
                        (size_t)chunk * (size_t)concat_dim * sizeof(float));
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                enc_fc_norm(enc, chunk, 0u, ctx_kv_rotated);
                for (int li = 0; li < L; ++li) {
                    const uint64_t kv_off = (uint64_t)li * layer_kv_stride;
                    enc_kv_write_layer(enc, li, kv_off, chunk, ctx_offset_, 0u);
                }

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            ctx_offset_ += chunk;
            ctx_len_ = std::min(kv_max_slots, ctx_len_ + chunk);
        }
    }

    // ------------------------------------------------------------------------
    // Main Draft Execution:
    //   - `encode_ingest_and_run_draft(enc, ...)` encodes ALL decode-step GPU work
    //     (fc + L layers + final norm + h_proj) into the caller's MTLComputeCommandEncoder
    //     so metal_engine.hpp can fuse DFlash-2 + lm_head_q4_top into 1 CB.
    //   - `encode_ingest_and_run_draft(cb, ...)` convenience overload creating its own encoder on `cb`.
    //   - `ingest_and_run_draft(...)` standalone synchronous wrapper.
    // Outputs normalized hidden states for positions 1..B-1 into `buf_draft_hidden_out`.
    // ------------------------------------------------------------------------
    void encode_ingest_and_run_draft(id<MTLComputeCommandEncoder> enc,
                                     const float* embed_block_f32,
                                     const float* new_target_hidden_f32,
                                     int B, int S) {
        if (B <= 1 || !enc) return;
        const int H = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int L = cfg.num_hidden_layers;
        const int n_q = cfg.num_attention_heads;
        const int n_kv = cfg.num_key_value_heads;
        const int hd = cfg.head_dim;
        const int concat_dim = cfg.n_tap() * H;
        const int keep_ctx = cfg.keep_ctx();
        const bool h_mod128 = ((H & 127) == 0);

        // 1. Handle sliding-window truncation when S > keep_ctx
        const float* tgt_ptr = new_target_hidden_f32;
        if (S <= 0 || !tgt_ptr) S = 0;
        if (S > 0 && cfg.all_sliding() && S > keep_ctx) {
            int skip = S - keep_ctx;
            tgt_ptr += (size_t)skip * (size_t)concat_dim;
            S = keep_ctx;
            ctx_offset_ += skip;
            ctx_len_ = 0;
        }

        // If caller ever passes S > min(FC_CHUNK_S, KV_CHUNK_S), stream the excess prefix via
        // ingest_context_only first so buf_h_ctx_raw / buf_h_ctx never balloon to 2,048 rows!
        const int max_inline_S = std::min(FC_CHUNK_S, KV_CHUNK_S);
        if (S > max_inline_S) {
            const int prefix_S = S - max_inline_S;
            ingest_context_only(tgt_ptr, prefix_S);
            tgt_ptr += (size_t)prefix_S * (size_t)concat_dim;
            S = max_inline_S;
        }

        // Copy embed_block_f32 ([B, H]) into buf_x (applying optional input_embedding_scale)
        {
            float* dst = (float*)buf_x.contents;
            size_t n = (size_t)B * (size_t)H;
            if (cfg.input_embedding_scale == 1.0f) {
                std::memcpy(dst, embed_block_f32, n * sizeof(float));
            } else {
                float sc = cfg.input_embedding_scale;
                for (size_t i = 0; i < n; ++i) dst[i] = embed_block_f32[i] * sc;
            }
        }

        const int old_offset = ctx_offset_;
        const int new_offset = old_offset + S;
        const int new_ctx_len = std::min(kv_max_slots, ctx_len_ + S);

        // 2. Project remaining S (<= max_inline_S) rows directly inside caller's encoder
        const bool ctx_kv_rotated = (!layers.empty() && layers[0].wk.fmt != 4);
        if (S > 0) {
            ensure_h_ctx_cap(S);
            std::memcpy(buf_target_chunk.contents, tgt_ptr,
                        (size_t)S * (size_t)concat_dim * sizeof(float));
            enc_fc_norm(enc, S, 0u, ctx_kv_rotated);
        }

        // 3. Encode all L DFlash-2 layers + final norm + h_proj
        uint64_t layer_kv_stride = (uint64_t)n_kv * (uint64_t)kv_max_slots * (uint64_t)hd;
        float attn_scale = 1.0f / std::sqrt((float)hd);

        for (int li = 0; li < L; ++li) {
            const auto& LW = layers[(size_t)li];
            uint64_t kv_off = (uint64_t)li * layer_kv_stride;

            // (a) Context KV update (S <= max_inline_S <= KV_CHUNK_S)
            if (S > 0) {
                enc_kv_write_layer(enc, li, kv_off, S, old_offset, 0u);
            }

            // (b) Attention sublayer
            id<MTLBuffer> qkv_in = enc_sublayer_prep(enc, LW.in_ln, LW.has_conv,
                                                     LW.attn_conv_proj, LW.attn_conv_base,
                                                     LW.wq.fmt, B, H, h_mod128);
            enc_mat(enc, LW.wq, qkv_in, buf_q,      B);
            enc_mat(enc, LW.wk, qkv_in, buf_k_prop, B);
            enc_mat(enc, LW.wv, qkv_in, buf_v_prop, B);

            // In-place k_norm + RoPE on ephemeral K_prop at pos_prop0 .. pos_prop0 + B - 1
            {
                DFKvWritePC ppc{};
                ppc.S = (uint32_t)B;
                ppc.pos0 = (uint32_t)new_offset;
                ppc.n_kv = (uint32_t)n_kv;
                ppc.hd = (uint32_t)hd;
                ppc.has_qk_norm = LW.has_qk_norm ? 1u : 0u;
                ppc.eps = cfg.rms_norm_eps;
                ppc.rope_theta = cfg.rope_theta;
                [enc setComputePipelineState:pso_prop_k_norm];
                [enc setBuffer:buf_k_prop offset:0 atIndex:0];
                [enc setBuffer:LW.k_norm  offset:0 atIndex:1];
                [enc setBytes:&ppc length:sizeof(ppc) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(B * n_kv), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // Non-causal GQA over [cached ctx FP16 KV (sliding window)] + [proposal K/V]
            {
                DFAttnPC apc{};
                apc.kv_layer_off   = kv_off;
                apc.B              = (uint32_t)B;
                apc.pos_prop0      = (uint32_t)new_offset;
                apc.ctx_len        = (uint32_t)new_ctx_len;
                apc.n_q            = (uint32_t)n_q;
                apc.n_kv           = (uint32_t)n_kv;
                apc.hd             = (uint32_t)hd;
                apc.max_slots      = (uint32_t)kv_max_slots;
                apc.sliding_window = (uint32_t)cfg.sliding_window;
                apc.is_sliding     = LW.is_sliding ? 1u : 0u;
                apc.is_causal      = cfg.is_causal ? 1u : 0u;
                apc.has_qk_norm    = LW.has_qk_norm ? 1u : 0u;
                apc.eps            = cfg.rms_norm_eps;
                apc.rope_theta     = cfg.rope_theta;
                apc.attn_scale     = attn_scale;
                [enc setComputePipelineState:pso_attn_noncausal];
                [enc setBuffer:buf_q        offset:0 atIndex:0];
                [enc setBuffer:LW.q_norm    offset:0 atIndex:1];
                [enc setBuffer:buf_kv_k     offset:0 atIndex:2];
                [enc setBuffer:buf_kv_v     offset:0 atIndex:3];
                [enc setBuffer:buf_k_prop   offset:0 atIndex:4];
                [enc setBuffer:buf_v_prop   offset:0 atIndex:5];
                [enc setBuffer:buf_attn_out offset:0 atIndex:6];
                [enc setBytes:&apc length:sizeof(apc) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(B * n_q), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            id<MTLBuffer> wo_in = buf_attn_out;
            if (LW.wo.fmt != 4) {
                // buf_q ([MAX_DRAFT_B, n_q * hd]) is dead after attention; reuse as rotated scratch
                enc_fwht128(enc, buf_attn_out, buf_q, (uint32_t)(B * n_q * hd));
                wo_in = buf_q;
            }
            if (LW.has_conv) {
                enc_mat(enc, LW.wo, wo_in, buf_sub_out, B);
                enc_dyn_conv(enc, buf_sub_out, buf_dyn, LW.attn_conv_base, buf_x, B, 1u, 1u);
            } else {
                enc_mat(enc, LW.wo, wo_in, buf_x, B, 0u, 0u, 0u, 0u, 1u);
            }

            // (c) MLP sublayer
            id<MTLBuffer> gu_in = enc_sublayer_prep(enc, LW.post_attn_ln, LW.has_conv,
                                                    LW.mlp_conv_proj, LW.mlp_conv_base,
                                                    LW.wgate.fmt, B, H, h_mod128);
            enc_mat(enc, LW.wgate, gu_in, buf_mlp_g, B);
            enc_mat(enc, LW.wup,   gu_in, buf_mlp_u, B);
            enc_act_fwht128(enc, buf_mlp_g, buf_mlp_u, buf_mlp_act_rot, (uint32_t)(B * I), 0u);

            if (LW.has_conv) {
                enc_mat(enc, LW.wdown, buf_mlp_act_rot, buf_sub_out, B);
                enc_dyn_conv(enc, buf_sub_out, buf_dyn, LW.mlp_conv_base, buf_x, B, 1u, 1u);
            } else {
                enc_mat(enc, LW.wdown, buf_mlp_act_rot, buf_x, B, 0u, 0u, 0u, 0u, 1u);
            }
        }

        // (d) Final RMSNorm on positions 1..B-1 -> buf_draft_hidden_out ([B-1, H])
        int n_pos = B - 1;
        enc_rmsnorm(enc, buf_x, buf_final_norm, buf_draft_hidden_out, n_pos, H, (uint32_t)H, 0u);

        // (e) Precompute CandidateSelector hidden_projection on GPU into buf_h_proj ([B-1, R])
        if (cfg.has_selector() && buf_sel_hproj_f16 && buf_h_proj) {
            DFHProjPC hpc{(uint32_t)n_pos, (uint32_t)H, (uint32_t)cfg.selector_rank, 0u};
            [enc setComputePipelineState:pso_hproj_f16];
            [enc setBuffer:buf_draft_hidden_out offset:0 atIndex:0];
            [enc setBuffer:buf_sel_hproj_f16    offset:0 atIndex:1];
            [enc setBuffer:buf_h_proj           offset:0 atIndex:2];
            [enc setBytes:&hpc length:sizeof(hpc) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)cfg.selector_rank + 3u) / 4u, (NSUInteger)n_pos, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        ctx_offset_ = new_offset;
        ctx_len_    = new_ctx_len;
    }

    void encode_ingest_and_run_draft(id<MTLCommandBuffer> cb,
                                     const float* embed_block_f32,
                                     const float* new_target_hidden_f32,
                                     int B, int S) {
        if (B <= 1 || !cb) return;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_ingest_and_run_draft(enc, embed_block_f32, new_target_hidden_f32, B, S);
        [enc endEncoding];
    }

    void ingest_and_run_draft(const float* embed_block_f32,
                              const float* new_target_hidden_f32,
                              int B, int S) {
        if (B <= 1) return;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            encode_ingest_and_run_draft(cb, embed_block_f32, new_target_hidden_f32, B, S);
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    // ------------------------------------------------------------------------
    // CPU CandidateSelector (<0.05 ms, 0 B GPU VRAM for codebooks)
    // ------------------------------------------------------------------------
    static inline float rng_uniform01(uint64_t& state) {
        if (state == 0) state = 0x9E3779B97F4A7C15ULL;
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        return (float)((z >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
    }

    void score_candidates_at(int pos, int pred,
                             const int* ids, const float* ulog,
                             const float* h_proj_ptr,
                             int K, int R, int V,
                             float* ctx, float* scores_out) const {
        const int8_t* pq = pred_cb_q + (size_t)pred * (size_t)R;
        const float psc = pred_cb_sc[(size_t)pred];
        const float* hp = h_proj_ptr + (size_t)pos * (size_t)R;
        for (int r = 0; r < R; ++r) {
            ctx[r] = ((float)pq[r] * psc) * hp[r];
        }
        for (int k = 0; k < K; ++k) {
            int cid = (ids[k] >= 0 && ids[k] < V) ? ids[k] : 0;
            const int8_t* sq = succ_cb_q + (size_t)cid * (size_t)R;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int r = 0;
            for (; r + 3 < R; r += 4) {
                d0 += ctx[r + 0] * (float)sq[r + 0];
                d1 += ctx[r + 1] * (float)sq[r + 1];
                d2 += ctx[r + 2] * (float)sq[r + 2];
                d3 += ctx[r + 3] * (float)sq[r + 3];
            }
            float dot = (d0 + d1) + (d2 + d3);
            for (; r < R; ++r) dot += ctx[r] * (float)sq[r];
            scores_out[k] = ulog[k] + dot * succ_cb_sc[(size_t)cid];
        }
    }

    // Single-step CandidateSelector transition query for DraftTree fork continuations
    int select_next_token(int pos, int prev_tok,
                          const int* topk_ids,
                          const float* topk_logits,
                          const float* h_proj_override = nullptr) const {
        if (pos < 0 || !topk_ids || !topk_logits) return 0;
        const int K = std::max(1, cfg.selector_top_k);
        const int R = cfg.selector_rank;
        const int V = cfg.vocab_size;
        const int* ids = topk_ids + (size_t)pos * (size_t)K;
        const float* ulog = topk_logits + (size_t)pos * (size_t)K;
        const float* h_proj_ptr = h_proj_override ? h_proj_override
                                                  : (buf_h_proj ? (const float*)buf_h_proj.contents : nullptr);
        const bool use_sel = cfg.has_selector() && pred_cb_q && pred_cb_sc && succ_cb_q && succ_cb_sc && h_proj_ptr;
        if (!use_sel) return ids[0];

        int pred = (prev_tok >= 0 && prev_tok < V) ? prev_tok : 0;
        float ctx_buf[512];
        std::vector<float> ctx_dyn;
        float* ctx = ctx_buf;
        if (R > 512) { ctx_dyn.resize((size_t)R); ctx = ctx_dyn.data(); }

        float sc_buf[64];
        std::vector<float> sc_dyn;
        float* scores = sc_buf;
        if (K > 64) { sc_dyn.resize((size_t)K); scores = sc_dyn.data(); }

        score_candidates_at(pos, pred, ids, ulog, h_proj_ptr, K, R, V, ctx, scores);

        int best_k = 0;
        float best_v = -1e30f;
        for (int k = 0; k < K; ++k) {
            if (scores[k] > best_v) { best_v = scores[k]; best_k = k; }
        }
        return ids[best_k];
    }

    // Autoregressive CandidateSelector walk over pos = 0..n_pos-1
    void select_tokens(const float* h_out_f32,
                       const int* topk_ids,
                       const float* topk_logits,
                       int anchor_tok,
                       int n_pos,
                       float temp,
                       uint64_t& rng_state,
                       int* draft_tokens_out,
                       float* draft_q_probs_out = nullptr) const {
        if (n_pos <= 0 || !topk_ids || !topk_logits || !draft_tokens_out) return;
        const int K = std::max(1, cfg.selector_top_k);
        const int R = cfg.selector_rank;
        const int H = cfg.hidden_size;
        const int V = cfg.vocab_size;
        const bool use_sel = cfg.has_selector() && pred_cb_q && pred_cb_sc && succ_cb_q && succ_cb_sc;

        // Compute or reuse GPU-precomputed h_proj [n_pos, R]
        std::vector<float> h_proj_cpu;
        const float* h_proj_ptr = nullptr;
        if (use_sel) {
            if (buf_draft_hidden_out && buf_h_proj &&
                h_out_f32 == (const float*)buf_draft_hidden_out.contents) {
                h_proj_ptr = (const float*)buf_h_proj.contents;
            } else if (buf_sel_hproj_f16 && h_out_f32) {
                h_proj_cpu.resize((size_t)n_pos * (size_t)R);
                const uint16_t* w16 = (const uint16_t*)buf_sel_hproj_f16.contents;
                for (int p = 0; p < n_pos; ++p) {
                    const float* x = h_out_f32 + (size_t)p * (size_t)H;
                    float* y = h_proj_cpu.data() + (size_t)p * (size_t)R;
                    for (int r = 0; r < R; ++r) {
                        const uint16_t* wr = w16 + (size_t)r * (size_t)H;
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        int i = 0;
                        for (; i + 3 < H; i += 4) {
                            s0 += x[i + 0] * df_fp16_to_f32(wr[i + 0]);
                            s1 += x[i + 1] * df_fp16_to_f32(wr[i + 1]);
                            s2 += x[i + 2] * df_fp16_to_f32(wr[i + 2]);
                            s3 += x[i + 3] * df_fp16_to_f32(wr[i + 3]);
                        }
                        float s = (s0 + s1) + (s2 + s3);
                        for (; i < H; ++i) s += x[i] * df_fp16_to_f32(wr[i]);
                        y[r] = s;
                    }
                }
                h_proj_ptr = h_proj_cpu.data();
            }
        }

        std::vector<float> ctx((size_t)std::max(1, R));
        std::vector<float> scores((size_t)K);
        std::vector<float> probs((size_t)K);

        int pred = (anchor_tok >= 0 && anchor_tok < V) ? anchor_tok : 0;
        for (int pos = 0; pos < n_pos; ++pos) {
            const int* ids = topk_ids + (size_t)pos * (size_t)K;
            const float* ulog = topk_logits + (size_t)pos * (size_t)K;

            if (use_sel && h_proj_ptr) {
                score_candidates_at(pos, pred, ids, ulog, h_proj_ptr, K, R, V, ctx.data(), scores.data());
            } else {
                for (int k = 0; k < K; ++k) scores[(size_t)k] = ulog[k];
            }

            int best_k = 0;
            if (temp <= 0.01f) {
                float best_v = scores[0];
                for (int k = 1; k < K; ++k) {
                    if (scores[(size_t)k] > best_v) {
                        best_v = scores[(size_t)k];
                        best_k = k;
                    }
                }
                if (draft_q_probs_out) {
                    float* qo = draft_q_probs_out + (size_t)pos * (size_t)K;
                    for (int k = 0; k < K; ++k) qo[k] = (k == best_k) ? 1.0f : 0.0f;
                }
            } else {
                float inv_t = 1.0f / temp;
                float m = scores[0] * inv_t;
                for (int k = 1; k < K; ++k) {
                    float v = scores[(size_t)k] * inv_t;
                    if (v > m) m = v;
                }
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float e = std::exp(scores[(size_t)k] * inv_t - m);
                    probs[(size_t)k] = e;
                    sum += e;
                }
                float inv_sum = (sum > 1e-30f) ? (1.0f / sum) : (1.0f / (float)K);
                for (int k = 0; k < K; ++k) probs[(size_t)k] *= inv_sum;
                if (draft_q_probs_out) {
                    std::memcpy(draft_q_probs_out + (size_t)pos * (size_t)K, probs.data(), (size_t)K * sizeof(float));
                }
                float u = rng_uniform01(rng_state);
                float cdf = 0.0f;
                best_k = K - 1;
                for (int k = 0; k < K; ++k) {
                    cdf += probs[(size_t)k];
                    if (u < cdf) { best_k = k; break; }
                }
            }

            int chosen = ids[best_k];
            draft_tokens_out[pos] = chosen;
            pred = (chosen >= 0 && chosen < V) ? chosen : 0;
        }
    }
};

} // namespace orochi_metal
