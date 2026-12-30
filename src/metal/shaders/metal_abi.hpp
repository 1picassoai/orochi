#pragma once
// metal_abi.hpp — Host C++ Push-Constant ABI Mirrors + Shared MSL Prelude, Constants, Helpers & Structs
// Single Responsibility: Defines the exact Host<->Metal push-constant ABI and shared MSL primitives
// consumed by all domain shader modules (Norm/FWHT/Sparse, GEMM/GEMV, Attention/KV).

#include <cstdint>

namespace orochi_metal {

// Canonical host-side C++ push-constant layouts (byte-identical to MSL constant buffers below).
// Scoped under `abi` to remain 100% non-conflicting with metal_context.hpp's existing declarations.
namespace abi {

struct RmsNormPC {
    uint32_t H;
    uint32_t has_w;
    uint32_t one_plus_w;
    float eps;
    uint32_t x_off;
    uint32_t y_off;
    uint32_t write_norm;
    uint32_t _pad;
};

struct FwhtPC {
    uint32_t total_n;
    uint32_t mode; // act_fwht128_f32: 0 = silu(a)*b, 1 = gelu(a)*b
};

struct MatPC {
    uint64_t q_off;   // uint4 offset of q (or lo plane for S3_G128)
    uint64_t hi_off;  // uint4 offset of hi plane for S3_G128
    uint64_t s_off;   // element offset in half (Q4) or half2 (S3/S2)
    uint32_t M;
    uint32_t K;
    uint32_t B;
    uint32_t y_stride;
    uint32_t y_row_off;
    uint32_t x_stride;
    uint32_t add_mode;
    float scale_out;
};

struct TapPC {
    uint32_t B;
    uint32_t H;
    uint32_t n_tap;
    uint32_t tap_idx;
};

struct VecPC {
    uint32_t N;
    uint32_t mode; // 0 = silu(a)*b -> a, 1 = gelu(a)*b -> a, 2 = a += b
};

struct KvWritePC {
    uint64_t kv_off_i8;
    uint64_t kv_off_sc;
    uint32_t B;
    uint32_t pos0;
    uint32_t n_kv;
    uint32_t hd;
    uint32_t rd;
    uint32_t max_slots;
    uint32_t is_sliding;
    uint32_t has_qk_norm;
    uint32_t one_plus_w;
    uint32_t has_v_norm;
    float eps;
    float rope_theta;
};

struct AttnPC {
    uint64_t kv_off_i8;
    uint64_t kv_off_sc;
    uint32_t B;
    uint32_t pos0;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t hd;
    uint32_t rd;
    uint32_t max_slots;
    uint32_t win_len;
    uint32_t has_qk_norm;
    uint32_t has_q_gate;
    uint32_t one_plus_w;
    uint32_t _pad;
    float eps;
    float rope_theta;
    float attn_scale;
    float _pad2;
};

struct LmPC {
    uint64_t q_off;
    uint64_t s_off;
    uint32_t V;
    uint32_t H;
    uint32_t B;
    uint32_t out_stride; // 2 * ((V + 7) / 8)
    float logit_scale;
    float softcap;
};

struct HotGuPC {
    uint64_t g_q_off;
    uint64_t g_s_off;
    uint64_t u_q_off;
    uint64_t u_s_off;
    uint32_t M;
    uint32_t K;
    uint32_t act_mode;
    uint32_t _pad;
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

} // namespace abi

static constexpr const char* OROCHI_MSL_PRELUDE = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

constant uint FC_B [[function_constant(0)]];

// ============================================================================
// Shared MSL Push-Constant ABI Structs (64-bit aligned, matching C++ host layout)
// ============================================================================
struct RmsNormPC {
    uint H;
    uint has_w;
    uint one_plus_w;
    float eps;
    uint x_off;
    uint y_off;
    uint write_norm;
    uint _pad;
};

struct FwhtPC {
    uint total_n;
    uint mode; // act_fwht128_f32: 0 = silu(a)*b, 1 = gelu(a)*b
};

struct MatPC {
    uint64_t q_off;   // uint4 offset of q (or lo plane for S3_G128)
    uint64_t hi_off;  // uint4 offset of hi plane for S3_G128
    uint64_t s_off;   // element offset in half (Q4) or half2 (S3/S2)
    uint M;
    uint K;
    uint B;
    uint y_stride;
    uint y_row_off;
    uint x_stride;
    uint add_mode;
    float scale_out;
};

struct TapPC {
    uint B;
    uint H;
    uint n_tap;
    uint tap_idx;
};

struct VecPC {
    uint N;
    uint mode; // 0 = silu(a)*b -> a, 1 = gelu(a)*b -> a, 2 = a += b
};

struct KvWritePC {
    uint64_t kv_off_i8;
    uint64_t kv_off_sc;
    uint B;
    uint pos0;
    uint n_kv;
    uint hd;
    uint rd;
    uint max_slots;
    uint is_sliding;
    uint has_qk_norm;
    uint one_plus_w;
    uint has_v_norm;
    float eps;
    float rope_theta;
};

struct AttnPC {
    uint64_t kv_off_i8;
    uint64_t kv_off_sc;
    uint B;
    uint pos0;
    uint n_q;
    uint n_kv;
    uint hd;
    uint rd;
    uint max_slots;
    uint win_len;
    uint has_qk_norm;
    uint has_q_gate;
    uint one_plus_w;
    uint _pad;
    float eps;
    float rope_theta;
    float attn_scale;
    float _pad2;
};

struct LmPC {
    uint64_t q_off;
    uint64_t s_off;
    uint V;
    uint H;
    uint B;
    uint out_stride; // 2 * ((V + 7) / 8)
    float logit_scale;
    float softcap;
};

struct HotGuPC {
    uint64_t g_q_off;
    uint64_t g_s_off;
    uint64_t u_q_off;
    uint64_t u_s_off;
    uint32_t M;
    uint32_t K;
    uint32_t act_mode;
    uint32_t _pad;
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

// ============================================================================
// Shared Branchless FP16 Magic-Bias Unpack, Dot, Activation & Register-Only FWHT-128 Helpers
// ============================================================================
// ============================================================================
// Branchless FP16 Magic-Bias Unpack Helpers (IEEE-754 half: 0x6400 = 1024.0h)
// Exact integer conversion with ZERO int->half instructions!
// ============================================================================
inline half4 unpack4_q4(uint w16) {
    ushort4 bits = ushort4(
        ushort((w16       ) & 15u),
        ushort((w16 >>  4u) & 15u),
        ushort((w16 >>  8u) & 15u),
        ushort((w16 >> 12u) & 15u)
    );
    return as_type<half4>(ushort4(0x6400u) | bits) - half4(1032.0h);
}

// Centered S3 unpack: q in {0..7} -> q - 4 in {-4..+3} (single-bias FP16 — immune to MTLMathModeFast reassociation!)
inline half4 unpack4_s3(uint w8, uint h4) {
    ushort4 bits = ushort4(
        ushort((w8      ) & 3u) | ushort((h4 & 1u) << 2u),
        ushort((w8 >> 2u) & 3u) | ushort((h4 & 2u) << 1u),
        ushort((w8 >> 4u) & 3u) | ushort((h4 & 4u)),
        ushort((w8 >> 6u) & 3u) | ushort((h4 & 8u) >> 1u)
    );
    return as_type<half4>(ushort4(0x6400u) | bits) - half4(1028.0h);
}

// Raw S3 unpack: q in {0..7} -> half4(q) directly for single-FMA fma(q, sc, z) with zero 4*sc rounding error
inline half4 unpack4_s3_raw(uint w8, uint h4) {
    return half4(ushort4(
        ushort((w8      ) & 3u) | ushort((h4 & 1u) << 2u),
        ushort((w8 >> 2u) & 3u) | ushort((h4 & 2u) << 1u),
        ushort((w8 >> 4u) & 3u) | ushort((h4 & 4u)),
        ushort((w8 >> 6u) & 3u) | ushort((h4 & 8u) >> 1u)
    ));
}

// Branchless FP16 magic-bias raw S3 unpack: q in {0..7} -> half4(q) with zero int->half instructions!
inline half4 unpack4_s3_magic(uint w8, uint h4) {
    ushort4 bits = ushort4(
        ushort((w8      ) & 3u) | ushort((h4 & 1u) << 2u),
        ushort((w8 >> 2u) & 3u) | ushort((h4 & 2u) << 1u),
        ushort((w8 >> 4u) & 3u) | ushort((h4 & 4u)),
        ushort((w8 >> 6u) & 3u) | ushort((h4 & 8u) >> 1u)
    );
    return as_type<half4>(ushort4(0x6400u) | bits) - half4(1024.0h);
}

// Centered S2 unpack: q in {0..3} -> q - 2 in {-2..+1} (exact in FP16!)
inline half4 unpack4_s2(uint w8) {
    ushort4 bits = ushort4(
        ushort((w8      ) & 3u),
        ushort((w8 >> 2u) & 3u),
        ushort((w8 >> 4u) & 3u),
        ushort((w8 >> 6u) & 3u)
    );
    return as_type<half4>(ushort4(0x6400u) | bits) - half4(1026.0h);
}

inline float dot_s3_16(uint lo_u, uint hi_16, half4 x0, half4 x1, half4 x2, half4 x3) {
    uchar4 lb = as_type<uchar4>(lo_u);
    half4 p = fma(unpack4_s3(lb.y, hi_16 >>  4u), x1, unpack4_s3(lb.x, hi_16       ) * x0) +
              fma(unpack4_s3(lb.w, hi_16 >> 12u), x3, unpack4_s3(lb.z, hi_16 >>  8u) * x2);
    return float((p.x + p.y) + (p.z + p.w));
}

// ============================================================================
// 4. Q4_G64 (4.25 bpw Exact 4-bit) — 4-Row/SIMD Coalesced GEMV (B=1) + Shared-Tile MMA GEMM (B=2..8)
// ============================================================================
inline float dot_q4_16(uint2 w2, half4 x0, half4 x1, half4 x2, half4 x3) {
    float4 p = fma(float4(unpack4_q4(w2.y >> 16u)), float4(x3),
               fma(float4(unpack4_q4(w2.y)),        float4(x2),
               fma(float4(unpack4_q4(w2.x >> 16u)), float4(x1),
                   float4(unpack4_q4(w2.x)) * float4(x0))));
    return (p.x + p.y) + (p.z + p.w);
}

inline half4 dot_q4_16_h4_acc(uint2 w2, half4 x0, half4 x1, half4 x2, half4 x3, half4 acc) {
    acc = fma(unpack4_q4(w2.x),        x0, acc);
    acc = fma(unpack4_q4(w2.x >> 16u), x1, acc);
    acc = fma(unpack4_q4(w2.y),        x2, acc);
    acc = fma(unpack4_q4(w2.y >> 16u), x3, acc);
    return acc;
}

// ============================================================================
// 6. S2_G128 (2.25 bpw — ONLY when user explicitly passes --warm 2 / --warm 23!)
// ============================================================================
inline float dot_s2_16(uint w, half4 x0, half4 x1, half4 x2, half4 x3) {
    float4 p = fma(float4(unpack4_s2(w >> 24u)), float4(x3),
               fma(float4(unpack4_s2(w >> 16u)), float4(x2),
               fma(float4(unpack4_s2(w >>  8u)), float4(x1),
                   float4(unpack4_s2(w)) * float4(x0))));
    return (p.x + p.y) + (p.z + p.w);
}

// ============================================================================
// Zero-Barrier Register-Only FWHT-128 (32 SIMD lanes x float4 = 128 elems!)
// 2 local butterfly stages + 5 simd_shuffle_xor stages -> 0 barriers, 0 shmem!
// ============================================================================
inline float4 fwht128_vec4(float4 v, uint simd_lane) {
    // Stage len=1: (0,1), (2,3)
    float4 t1 = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    // Stage len=2: (0,2), (1,3)
    v = float4(t1.x + t1.z, t1.y + t1.w, t1.x - t1.z, t1.y - t1.w);
    // Stages len=4, 8, 16, 32, 64 across 32 SIMD lanes
    { float4 p = simd_shuffle_xor(v, 1u);  v = ((simd_lane &  1u) == 0u) ? (v + p) : (p - v); }
    { float4 p = simd_shuffle_xor(v, 2u);  v = ((simd_lane &  2u) == 0u) ? (v + p) : (p - v); }
    { float4 p = simd_shuffle_xor(v, 4u);  v = ((simd_lane &  4u) == 0u) ? (v + p) : (p - v); }
    { float4 p = simd_shuffle_xor(v, 8u);  v = ((simd_lane &  8u) == 0u) ? (v + p) : (p - v); }
    { float4 p = simd_shuffle_xor(v, 16u); v = ((simd_lane & 16u) == 0u) ? (v + p) : (p - v); }
    return v * 0.08838834764831845f;
}

inline float finish_lm_logit(float a, bool ok, float logit_scale, float softcap) {
    if (!ok) return -1e30f;
    float v = a * logit_scale;
    if (softcap > 0.0f) v = softcap * tanh(clamp(v / softcap, -10.0f, 10.0f));
    return v;
}

inline float eval_act_s(float g, uint mode) {
    if (mode == 0u) return g / (1.0f + exp(-g));
    return 0.5f * g * (1.0f + tanh(clamp(0.7978845608f * (g + 0.044715f * g * g * g), -10.0f, 10.0f)));
}

inline uint abs_u_to_bin10(float u_val) {
    float a = fabs(u_val);
    if (!(a > 0.0f)) return 0u; // maps 0, -0, and NaN safely to bin 0
    uint bits = as_type<uint>(a);
    uint key = bits >> 18u;     // exp[108..139] x 32 mantissa steps = 1024 bins (~1.5% spacing)
    if (key <= 3456u) return 0u;
    return min(key - 3456u, 1023u);
}

)MSL";

} // namespace orochi_metal
