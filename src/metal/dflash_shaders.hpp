#pragma once
// dflash_shaders.hpp — Active Metal 4 / MSL 3.x push-constant ABI structs and
// compute kernels compiled and dispatched by DFlash2DraftEngine (23 active kernels).

#include <cstdint>

namespace orochi_metal {

// ============================================================================
// 1. Push-Constant Structs (64-bit aligned, identical C++ / MSL layout)
// ============================================================================
struct DFSlabRef {
    uint64_t q_off  = 0; // uint4 element offset in q_slab (or lo plane for S3_G128)
    uint64_t hi_off = 0; // uint4 element offset in q_slab (hi plane for S3_G128)
    uint64_t s_off  = 0; // element offset in half (Q4) or half2 (S3/S2)
    uint32_t M = 0, K = 0;
    uint8_t fmt = 4;     // 4 = Q4_G64, 3 = S3_G128_SOA, 2 = S2_G128
};

struct DFRmsNormPC {
    uint32_t H;
    uint32_t x_off;
    uint32_t y_off;
    float eps;
};

struct DFFwhtPC {
    uint32_t total_n;
    uint32_t x_off_f4;
    uint32_t y_off_f4;
    uint32_t mode; // 0 = silu(a)*b, 1 = gelu(a)*b
};

struct DFMatPC {
    uint64_t q_off;
    uint64_t hi_off;
    uint64_t s_off;
    uint32_t M;
    uint32_t K;
    uint32_t B;
    uint32_t x_off_f4;
    uint32_t x_stride; // in floats
    uint32_t y_off;    // in floats
    uint32_t y_stride; // in floats
    uint32_t add_mode;
    float scale_out;
    uint32_t _pad;
};

struct DFConvPC {
    uint32_t B;
    uint32_t H;
    uint32_t K_conv;
    uint32_t group_size;
    uint32_t num_groups;
    uint32_t side;     // 0 = prepare (input), 1 = finish (output)
    uint32_t add_mode; // 0 = overwrite out, 1 = out += acc (fused residual add!)
    uint32_t _pad;
};

struct DFKvWritePC {
    uint64_t kv_layer_off; // element offset (in halfs) of this layer's K/V cache
    uint32_t S;
    uint32_t pos0;
    uint32_t n_kv;
    uint32_t hd;
    uint32_t max_slots;
    uint32_t is_sliding;
    uint32_t has_qk_norm;
    float eps;
    float rope_theta;
    uint32_t _pad;
};

struct DFAttnPC {
    uint64_t kv_layer_off; // element offset (in halfs) of this layer's K/V cache
    uint32_t B;
    uint32_t pos_prop0;    // absolute position of proposal token 0 (= new_cache_offset)
    uint32_t ctx_len;      // valid tokens in cache (<= max_slots)
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t hd;
    uint32_t max_slots;
    uint32_t sliding_window;
    uint32_t is_sliding;
    uint32_t is_causal;
    uint32_t has_qk_norm;
    float eps;
    float rope_theta;
    float attn_scale;
};

struct DFHProjPC {
    uint32_t B;
    uint32_t H;
    uint32_t R;
    uint32_t _pad;
};

// ============================================================================
// 2. Self-Contained Metal 4 MSL Shaders (23 Active Kernels)
// ============================================================================
static const char* DFLASH2_MSL_SOURCE = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

// Branchless FP16 Magic-Bias Unpack Helpers (0x6400 = 1024.0h)
inline half4 df_unpack4_q4(uint w16) {
    ushort4 bits = ushort4(
        ushort((w16       ) & 15u),
        ushort((w16 >>  4u) & 15u),
        ushort((w16 >>  8u) & 15u),
        ushort((w16 >> 12u) & 15u)
    );
    return as_type<half4>(ushort4(0x6400u) | bits) - half4(1032.0h);
}

inline half4 df_unpack4_s3(uint w8, uint h4) {
    ushort4 bits = ushort4(
        ushort((w8      ) & 3u) | ushort((h4 & 1u) << 2u),
        ushort((w8 >> 2u) & 3u) | ushort((h4 & 2u) << 1u),
        ushort((w8 >> 4u) & 3u) | ushort((h4 & 4u)),
        ushort((w8 >> 6u) & 3u) | ushort((h4 & 8u) >> 1u)
    );
    return as_type<half4>(ushort4(0x6400u) | bits) - half4(1028.0h);
}

// Raw S3 unpack: q in {0..7} directly in FP16 (avoids zero-point offset adjust in GEMM)
inline half4 df_unpack4_s3_raw(uint w8, uint h4) {
    ushort4 bits = ushort4(
        ushort((w8      ) & 3u) | ushort((h4 & 1u) << 2u),
        ushort((w8 >> 2u) & 3u) | ushort((h4 & 2u) << 1u),
        ushort((w8 >> 4u) & 3u) | ushort((h4 & 4u)),
        ushort((w8 >> 6u) & 3u) | ushort((h4 & 8u) >> 1u)
    );
    return as_type<half4>(ushort4(0x6400u) | bits) - half4(1024.0h);
}

// Centered S2 unpack: q in {0..3} -> q - 2 in {-2..+1} (exact in FP16)
inline half4 df_unpack4_s2(uint w8) {
    ushort4 bits = ushort4(
        ushort((w8      ) & 3u),
        ushort((w8 >> 2u) & 3u),
        ushort((w8 >> 4u) & 3u),
        ushort((w8 >> 6u) & 3u)
    );
    return as_type<half4>(ushort4(0x6400u) | bits) - half4(1026.0h);
}

// Raw S2 unpack: q in {0..3} directly in FP16 (avoids zero-point offset adjust in GEMM)
inline half4 df_unpack4_s2_raw(uint w8) {
    ushort4 bits = ushort4(
        ushort((w8      ) & 3u),
        ushort((w8 >> 2u) & 3u),
        ushort((w8 >> 4u) & 3u),
        ushort((w8 >> 6u) & 3u)
    );
    return as_type<half4>(ushort4(0x6400u) | bits) - half4(1024.0h);
}

inline float df_dot_q4_16(uint2 w2, half4 x0, half4 x1, half4 x2, half4 x3) {
    float4 p = fma(float4(df_unpack4_q4(w2.y >> 16u)), float4(x3),
               fma(float4(df_unpack4_q4(w2.y)),        float4(x2),
               fma(float4(df_unpack4_q4(w2.x >> 16u)), float4(x1),
                   float4(df_unpack4_q4(w2.x)) * float4(x0))));
    return (p.x + p.y) + (p.z + p.w);
}

inline float df_dot_s3_16(uint lo_u, uint hi_16, half4 x0, half4 x1, half4 x2, half4 x3) {
    float4 p = fma(float4(df_unpack4_s3(lo_u >> 24u, hi_16 >> 12u)), float4(x3),
               fma(float4(df_unpack4_s3(lo_u >> 16u, hi_16 >>  8u)), float4(x2),
               fma(float4(df_unpack4_s3(lo_u >>  8u, hi_16 >>  4u)), float4(x1),
                   float4(df_unpack4_s3(lo_u,        hi_16       )) * float4(x0))));
    return (p.x + p.y) + (p.z + p.w);
}

inline float df_dot_s2_16(uint w, half4 x0, half4 x1, half4 x2, half4 x3) {
    float4 p = fma(float4(df_unpack4_s2(w >> 24u)), float4(x3),
               fma(float4(df_unpack4_s2(w >> 16u)), float4(x2),
               fma(float4(df_unpack4_s2(w >>  8u)), float4(x1),
                   float4(df_unpack4_s2(w)) * float4(x0))));
    return (p.x + p.y) + (p.z + p.w);
}

// Zero-Barrier Register-Only FWHT-128 (32 SIMD lanes x float4 = 128 elems)
inline float4 df_fwht128_vec4(float4 v, uint simd_lane) {
    float4 t1 = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(t1.x + t1.z, t1.y + t1.w, t1.x - t1.z, t1.y - t1.w);
    { float4 p = simd_shuffle_xor(v, 1u);  v = ((simd_lane &  1u) == 0u) ? (v + p) : (p - v); }
    { float4 p = simd_shuffle_xor(v, 2u);  v = ((simd_lane &  2u) == 0u) ? (v + p) : (p - v); }
    { float4 p = simd_shuffle_xor(v, 4u);  v = ((simd_lane &  4u) == 0u) ? (v + p) : (p - v); }
    { float4 p = simd_shuffle_xor(v, 8u);  v = ((simd_lane &  8u) == 0u) ? (v + p) : (p - v); }
    { float4 p = simd_shuffle_xor(v, 16u); v = ((simd_lane & 16u) == 0u) ? (v + p) : (p - v); }
    return v * 0.08838834764831845f;
}

// ----------------------------------------------------------------------------
// 1. Batched RMSNorm (B = 1..2048) & Fused RMSNorm + FWHT-128
// ----------------------------------------------------------------------------
struct DFRmsNormPC {
    uint H;
    uint x_off;
    uint y_off;
    float eps;
};

kernel void df_rmsnorm_f32(
    device const float*   x   [[buffer(0)]],
    device const float*   w   [[buffer(1)]],
    device float*         y   [[buffer(2)]],
    constant DFRmsNormPC& pc  [[buffer(3)]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint bid                  [[threadgroup_position_in_grid]],
    uint simd_lane            [[thread_index_in_simdgroup]],
    uint simd_id              [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh[8];
    const uint base_x = pc.x_off + bid * pc.H;
    const uint base_y = pc.y_off + bid * pc.H;
    float ss = 0.0f;
    for (uint i = tid; i < pc.H; i += 256u) {
        float v = x[base_x + i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (simd_lane == 0u) sh[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint s = 0u; s < 8u; ++s) tot += sh[s];
        sh[0] = rsqrt(tot / float(pc.H) + pc.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh[0];
    for (uint i = tid; i < pc.H; i += 256u) {
        y[base_y + i] = x[base_x + i] * inv * w[i];
    }
}

// Fused RMSNorm + FWHT-128 (H % 128 == 0). Dispatch: (B, 1, 1) x 128 threads
kernel void df_rmsnorm_fwht128_f32(
    device const float4*  x     [[buffer(0)]],
    device const float4*  w     [[buffer(1)]],
    device float4*        y_rot [[buffer(2)]],
    constant DFRmsNormPC& pc    [[buffer(3)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint bid                    [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh[4];
    const uint H4 = pc.H >> 2u;
    const uint bx = (pc.x_off >> 2u) + bid * H4;
    const uint by = (pc.y_off >> 2u) + bid * H4;
    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 128u) {
        float4 v = x[bx + i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (simd_lane == 0u) sh[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (sh[0] + sh[1]) + (sh[2] + sh[3]);
        sh[0] = rsqrt(tot / float(pc.H) + pc.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sh[0];
    const uint nblk = pc.H >> 7u;
    for (uint blk = simd_id; blk < nblk; blk += 4u) {
        uint off4 = blk * 32u + simd_lane;
        float4 v = x[bx + off4] * inv * w[off4];
        y_rot[by + off4] = df_fwht128_vec4(v, simd_lane);
    }
}

// Fused RMSNorm + FWHT-128 writing BOTH y_norm and y_rot in 1 pass
kernel void df_rmsnorm_both_fwht128_f32(
    device const float4*  x      [[buffer(0)]],
    device const float4*  w      [[buffer(1)]],
    device float4*        y_norm [[buffer(2)]],
    device float4*        y_rot  [[buffer(3)]],
    constant DFRmsNormPC& pc     [[buffer(4)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint bid                     [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh[4];
    const uint H4 = pc.H >> 2u;
    const uint bx = (pc.x_off >> 2u) + bid * H4;
    const uint by = (pc.y_off >> 2u) + bid * H4;
    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 128u) {
        float4 v = x[bx + i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (simd_lane == 0u) sh[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (sh[0] + sh[1]) + (sh[2] + sh[3]);
        sh[0] = rsqrt(tot / float(pc.H) + pc.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sh[0];
    const uint nblk = pc.H >> 7u;
    for (uint blk = simd_id; blk < nblk; blk += 4u) {
        uint off4 = blk * 32u + simd_lane;
        float4 v = x[bx + off4] * inv * w[off4];
        y_norm[by + off4] = v;
        y_rot[by + off4]  = df_fwht128_vec4(v, simd_lane);
    }
}

// ----------------------------------------------------------------------------
// 2. Zero-Barrier FWHT-128 & Fused SiLU/GeLU + FWHT-128
// Dispatch: ((total_n + 511) / 512, 1, 1) x 128 threads
// ----------------------------------------------------------------------------
struct DFFwhtPC {
    uint total_n;
    uint x_off_f4;
    uint y_off_f4;
    uint mode;
};

kernel void df_fwht128_f32(
    device const float4* x_in  [[buffer(0)]],
    device float4*       x_out [[buffer(1)]],
    constant DFFwhtPC&   pc    [[buffer(2)]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
    uint blk = wgid * 4u + simd_id;
    if (blk * 128u >= pc.total_n) return;
    uint idx4 = blk * 32u + simd_lane;
    x_out[pc.y_off_f4 + idx4] = df_fwht128_vec4(x_in[pc.x_off_f4 + idx4], simd_lane);
}

kernel void df_act_fwht128_f32(
    device const float4* a_in  [[buffer(0)]],
    device const float4* b_in  [[buffer(1)]],
    device float4*       x_out [[buffer(2)]],
    constant DFFwhtPC&   pc    [[buffer(3)]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
    uint blk = wgid * 4u + simd_id;
    if (blk * 128u >= pc.total_n) return;
    uint idx4 = blk * 32u + simd_lane;
    float4 g = a_in[pc.x_off_f4 + idx4];
    float4 u = b_in[pc.x_off_f4 + idx4];
    float4 v;
    if (pc.mode == 0u) {
        v = (g / (float4(1.0f) + exp(-g))) * u;
    } else {
        float4 ag = 0.5f * g * (float4(1.0f) + tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
        v = ag * u;
    }
    x_out[pc.y_off_f4 + idx4] = df_fwht128_vec4(v, simd_lane);
}

// ----------------------------------------------------------------------------
// 3. Matrix Multiply Kernels (B=1 Coalesced GEMV + B=2..16 Metal 4 matmul2d)
// ----------------------------------------------------------------------------
struct DFMatPC {
    uint64_t q_off;
    uint64_t hi_off;
    uint64_t s_off;
    uint M;
    uint K;
    uint B;
    uint x_off_f4;
    uint x_stride;
    uint y_off;
    uint y_stride;
    uint add_mode;
    float scale_out;
    uint _pad;
};

// Q4_G64 GEMV (B=1): 16 rows/TG (4 rows/simdgroup). Dispatch: ((M + 15)/16, 1, 1) x 128
kernel void df_gemv_q4(
    device const uint*   w_q   [[buffer(0)]],
    device const half*   w_s   [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant DFMatPC&    pc    [[buffer(4)]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
    uint row0 = (wgid * 4u + simd_id) * 4u;
    if (row0 >= pc.M || pc.K == 0u) return;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, pc.M - 1u);
    uint r2 = min(row0 + 2u, pc.M - 1u);
    uint r3 = min(row0 + 3u, pc.M - 1u);

    uint nu2 = pc.K >> 4u;
    uint ns  = pc.K >> 6u;
    device const uint2* q_base = (device const uint2*)(w_q + (pc.q_off << 2u));
    device const uint2* q0 = q_base + uint64_t(r0) * uint64_t(nu2);
    device const uint2* q1 = q_base + uint64_t(r1) * uint64_t(nu2);
    device const uint2* q2 = q_base + uint64_t(r2) * uint64_t(nu2);
    device const uint2* q3 = q_base + uint64_t(r3) * uint64_t(nu2);
    device const half*  s_base = w_s + pc.s_off;
    device const half*  s0 = s_base + uint64_t(r0) * uint64_t(ns);
    device const half*  s1 = s_base + uint64_t(r1) * uint64_t(ns);
    device const half*  s2 = s_base + uint64_t(r2) * uint64_t(ns);
    device const half*  s3 = s_base + uint64_t(r3) * uint64_t(ns);
    device const float4* xv = x_v4 + pc.x_off_f4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint u = simd_lane; u < nu2; u += 32u) {
        uint u4 = u * 4u;
        half4 x0 = half4(xv[u4 + 0u]);
        half4 x1 = half4(xv[u4 + 1u]);
        half4 x2 = half4(xv[u4 + 2u]);
        half4 x3 = half4(xv[u4 + 3u]);
        uint g = u >> 2u;
        a0 = fma(df_dot_q4_16(q0[u], x0, x1, x2, x3), float(s0[g]), a0);
        a1 = fma(df_dot_q4_16(q1[u], x0, x1, x2, x3), float(s1[g]), a1);
        a2 = fma(df_dot_q4_16(q2[u], x0, x1, x2, x3), float(s2[g]), a2);
        a3 = fma(df_dot_q4_16(q3[u], x0, x1, x2, x3), float(s3[g]), a3);
    }
    a0 = simd_sum(a0) * pc.scale_out;
    a1 = simd_sum(a1) * pc.scale_out;
    a2 = simd_sum(a2) * pc.scale_out;
    a3 = simd_sum(a3) * pc.scale_out;
    if (simd_lane == 0u) {
        uint o0 = pc.y_off + row0;
        if (pc.add_mode != 0u) {
            y_out[o0] += a0;
            if (row0 + 1u < pc.M) y_out[o0 + 1u] += a1;
            if (row0 + 2u < pc.M) y_out[o0 + 2u] += a2;
            if (row0 + 3u < pc.M) y_out[o0 + 3u] += a3;
        } else {
            y_out[o0] = a0;
            if (row0 + 1u < pc.M) y_out[o0 + 1u] = a1;
            if (row0 + 2u < pc.M) y_out[o0 + 2u] = a2;
            if (row0 + 3u < pc.M) y_out[o0 + 3u] = a3;
        }
    }
}

// S3_G128 SoA GEMV (B=1): 16 rows/TG (4 rows/simdgroup). Dispatch: ((M + 15)/16, 1, 1) x 128
kernel void df_gemv_s3(
    device const uint*   w_q   [[buffer(0)]],
    device const half2*  w_sz  [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant DFMatPC&    pc    [[buffer(4)]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
    uint row0 = (wgid * 4u + simd_id) * 4u;
    if (row0 >= pc.M || pc.K == 0u) return;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, pc.M - 1u);
    uint r2 = min(row0 + 2u, pc.M - 1u);
    uint r3 = min(row0 + 3u, pc.M - 1u);

    uint nc   = pc.K >> 5u;
    uint ngrp = pc.K >> 7u;
    device const uint2* lo_base = (device const uint2*)(w_q + (pc.q_off << 2u));
    device const uint*  hi_base = w_q + (pc.hi_off << 2u);
    device const half2* s_base  = w_sz + pc.s_off;
    device const float4* xv     = x_v4 + pc.x_off_f4;

    uint64_t o0 = uint64_t(r0) * uint64_t(nc);
    uint64_t o1 = uint64_t(r1) * uint64_t(nc);
    uint64_t o2 = uint64_t(r2) * uint64_t(nc);
    uint64_t o3 = uint64_t(r3) * uint64_t(nc);
    uint64_t s0 = uint64_t(r0) * uint64_t(ngrp);
    uint64_t s1 = uint64_t(r1) * uint64_t(ngrp);
    uint64_t s2 = uint64_t(r2) * uint64_t(ngrp);
    uint64_t s3 = uint64_t(r3) * uint64_t(ngrp);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint c = simd_lane; c < nc; c += 32u) {
        uint c8 = c * 8u;
        float4 f0 = xv[c8 + 0u], f1 = xv[c8 + 1u], f2 = xv[c8 + 2u], f3 = xv[c8 + 3u];
        half4 x0 = half4(f0), x1 = half4(f1), x2 = half4(f2), x3 = half4(f3);
        float4 fs = (f0 + f1) + (f2 + f3);
        f0 = xv[c8 + 4u]; f1 = xv[c8 + 5u]; f2 = xv[c8 + 6u]; f3 = xv[c8 + 7u];
        half4 x4 = half4(f0), x5 = half4(f1), x6 = half4(f2), x7 = half4(f3);
        fs += (f0 + f1) + (f2 + f3);
        float sx = (fs.x + fs.y) + (fs.z + fs.w);
        uint grp = c >> 2u;

        { uint2 lo = lo_base[o0 + c]; uint hi = hi_base[o0 + c]; half2 sz = s_base[s0 + grp]; float sc = float(sz.x);
          float d = df_dot_s3_16(lo.x, hi, x0, x1, x2, x3) + df_dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7);
          a0 = fma(d, sc, fma(sx, fma(4.0f, sc, float(sz.y)), a0)); }
        { uint2 lo = lo_base[o1 + c]; uint hi = hi_base[o1 + c]; half2 sz = s_base[s1 + grp]; float sc = float(sz.x);
          float d = df_dot_s3_16(lo.x, hi, x0, x1, x2, x3) + df_dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7);
          a1 = fma(d, sc, fma(sx, fma(4.0f, sc, float(sz.y)), a1)); }
        { uint2 lo = lo_base[o2 + c]; uint hi = hi_base[o2 + c]; half2 sz = s_base[s2 + grp]; float sc = float(sz.x);
          float d = df_dot_s3_16(lo.x, hi, x0, x1, x2, x3) + df_dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7);
          a2 = fma(d, sc, fma(sx, fma(4.0f, sc, float(sz.y)), a2)); }
        { uint2 lo = lo_base[o3 + c]; uint hi = hi_base[o3 + c]; half2 sz = s_base[s3 + grp]; float sc = float(sz.x);
          float d = df_dot_s3_16(lo.x, hi, x0, x1, x2, x3) + df_dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7);
          a3 = fma(d, sc, fma(sx, fma(4.0f, sc, float(sz.y)), a3)); }
    }
    a0 = simd_sum(a0) * pc.scale_out;
    a1 = simd_sum(a1) * pc.scale_out;
    a2 = simd_sum(a2) * pc.scale_out;
    a3 = simd_sum(a3) * pc.scale_out;
    if (simd_lane == 0u) {
        uint o0y = pc.y_off + row0;
        if (pc.add_mode != 0u) {
            y_out[o0y] += a0;
            if (row0 + 1u < pc.M) y_out[o0y + 1u] += a1;
            if (row0 + 2u < pc.M) y_out[o0y + 2u] += a2;
            if (row0 + 3u < pc.M) y_out[o0y + 3u] += a3;
        } else {
            y_out[o0y] = a0;
            if (row0 + 1u < pc.M) y_out[o0y + 1u] = a1;
            if (row0 + 2u < pc.M) y_out[o0y + 2u] = a2;
            if (row0 + 3u < pc.M) y_out[o0y + 3u] = a3;
        }
    }
}

// Q4_G64 Software-Pipelined Double-Buffered Batched GEMM (B=1..8 or 9..16, 64 rows/TG, 256 threads)
// Dispatch: ((M + 63)/64, 1, 1) x 256 threads
template <uint BM>
kernel void df_gemm_q4_tmpl(
    device const uint*   w_q   [[buffer(0)]],
    device const half*   w_s   [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant DFMatPC&    pc    [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
    uint row_base = wgid * 64u;
    if (row_base >= pc.M || pc.K == 0u) return;

    alignas(16) threadgroup half sh_w[2][64][64];
    alignas(16) threadgroup half sh_x[2][BM][64];

    uint ngrp  = pc.K >> 6u; // 64-weight groups
    uint ngrp2 = pc.K >> 7u; // pairs of 64-weight groups (128 K/iter)
    uint nu4   = pc.K >> 5u; // 32-weight uint4s per row
    uint xs    = pc.x_stride >> 2u;

    uint load_b  = tid >> 4u; // 0..15
    uint load_k4 = tid & 15u; // 0..15
    uint r_loc   = tid >> 2u; // 0..63
    uint q4      = tid & 3u;  // 0..3: (q4>>1)=buf/group half, (q4&1)=32-wt uint4 half
    uint safe_row = min(row_base + r_loc, pc.M - 1u);

    device const uint4*  q_r = (device const uint4*)(w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(nu4);
    device const half*   s_r = w_s + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);
    device const float4* xb  = x_v4 + pc.x_off_f4;
    threadgroup half4*   wp  = (threadgroup half4*)(&sh_w[q4 >> 1u][r_loc][(q4 & 1u) * 32u]);

    if (load_b < BM && load_b >= pc.B) {
        *(threadgroup half4*)(&sh_x[0][load_b][load_k4 * 4u]) = half4(0.0h);
        *(threadgroup half4*)(&sh_x[1][load_b][load_k4 * 4u]) = half4(0.0h);
    }

#if defined(__HAVE_TENSOR__)
    (void)simd_id;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), 64, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<8>> op;
    auto X0 = metal::tensor<threadgroup half, metal::extents<int, 64, int(BM)>, metal::tensor_inline>(&sh_x[0][0][0], metal::extents<int, 64, int(BM)>());
    auto X1 = metal::tensor<threadgroup half, metal::extents<int, 64, int(BM)>, metal::tensor_inline>(&sh_x[1][0][0], metal::extents<int, 64, int(BM)>());
    auto W0 = metal::tensor<threadgroup half, metal::extents<int, 64, 64>, metal::tensor_inline>(&sh_w[0][0][0], metal::extents<int, 64, 64>());
    auto W1 = metal::tensor<threadgroup half, metal::extents<int, 64, 64>, metal::tensor_inline>(&sh_w[1][0][0], metal::extents<int, 64, 64>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(X0), decltype(W0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
#else
    alignas(16) threadgroup float sh_c[BM][64];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

    if (ngrp2 > 0u) {
        uint g_sub = q4 >> 1u;
        half  sc = s_r[g_sub];
        uint4 w4 = q_r[q4];
        half4 x0 = (load_b < pc.B && load_b < BM) ? half4(xb[load_b * xs + load_k4]) : half4(0.0h);
        half4 x1 = (load_b < pc.B && load_b < BM) ? half4(xb[load_b * xs + 16u + load_k4]) : half4(0.0h);

        for (uint g = 0u; g < ngrp2; ++g) {
            half4 sc4 = half4(sc);
            if (load_b < pc.B && load_b < BM) {
                *(threadgroup half4*)(&sh_x[0][load_b][load_k4 * 4u]) = x0;
                *(threadgroup half4*)(&sh_x[1][load_b][load_k4 * 4u]) = x1;
            }
            wp[0] = df_unpack4_q4(w4.x) * sc4;
            wp[1] = df_unpack4_q4(w4.x >> 16u) * sc4;
            wp[2] = df_unpack4_q4(w4.y) * sc4;
            wp[3] = df_unpack4_q4(w4.y >> 16u) * sc4;
            wp[4] = df_unpack4_q4(w4.z) * sc4;
            wp[5] = df_unpack4_q4(w4.z >> 16u) * sc4;
            wp[6] = df_unpack4_q4(w4.w) * sc4;
            wp[7] = df_unpack4_q4(w4.w >> 16u) * sc4;

            if (g + 1u < ngrp2) {
                uint g1 = g + 1u;
                sc = s_r[g1 * 2u + g_sub];
                w4 = q_r[g1 * 4u + q4];
                if (load_b < pc.B && load_b < BM) {
                    x0 = half4(xb[load_b * xs + g1 * 32u + load_k4]);
                    x1 = half4(xb[load_b * xs + g1 * 32u + 16u + load_k4]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#if defined(__HAVE_TENSOR__)
            op.run(X0, W0, cT);
            op.run(X1, W1, cT);
#else
            uint sg_row = simd_id * 8u;
            #pragma unroll
            for (uint buf = 0u; buf < 2u; ++buf) {
                #pragma unroll
                for (uint ks = 0u; ks < 64u; ks += 8u) {
                    simdgroup_half8x8 wm, xm0;
                    simdgroup_load(wm,  &sh_w[buf][sg_row][ks], 64u, ulong2(0), true);
                    simdgroup_load(xm0, &sh_x[buf][0][ks], 64u);
                    simdgroup_multiply_accumulate(acc0, xm0, wm, acc0);
                    if (BM == 16u) {
                        simdgroup_half8x8 xm1;
                        simdgroup_load(xm1, &sh_x[buf][8][ks], 64u);
                        simdgroup_multiply_accumulate(acc1, xm1, wm, acc1);
                    }
                }
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Optional tail 64-weight group if K % 128 == 64
    if ((ngrp & 1u) != 0u) {
        uint gt = ngrp - 1u;
        if (load_b < pc.B && load_b < BM) {
            *(threadgroup half4*)(&sh_x[0][load_b][load_k4 * 4u]) = half4(xb[load_b * xs + gt * 16u + load_k4]);
        }
        if ((q4 >> 1u) == 0u) {
            half4 sc4 = half4(s_r[gt]);
            uint4 w4  = q_r[gt * 2u + (q4 & 1u)];
            wp[0] = df_unpack4_q4(w4.x) * sc4;
            wp[1] = df_unpack4_q4(w4.x >> 16u) * sc4;
            wp[2] = df_unpack4_q4(w4.y) * sc4;
            wp[3] = df_unpack4_q4(w4.y >> 16u) * sc4;
            wp[4] = df_unpack4_q4(w4.z) * sc4;
            wp[5] = df_unpack4_q4(w4.z >> 16u) * sc4;
            wp[6] = df_unpack4_q4(w4.w) * sc4;
            wp[7] = df_unpack4_q4(w4.w >> 16u) * sc4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if defined(__HAVE_TENSOR__)
        op.run(X0, W0, cT);
#else
        uint sg_row = simd_id * 8u;
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 wm, xm0;
            simdgroup_load(wm,  &sh_w[0][sg_row][ks], 64u, ulong2(0), true);
            simdgroup_load(xm0, &sh_x[0][0][ks], 64u);
            simdgroup_multiply_accumulate(acc0, xm0, wm, acc0);
            if (BM == 16u) {
                simdgroup_half8x8 xm1;
                simdgroup_load(xm1, &sh_x[0][8][ks], 64u);
                simdgroup_multiply_accumulate(acc1, xm1, wm, acc1);
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if defined(__HAVE_TENSOR__)
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint m = uint(idx[0]);
            uint b = uint(idx[1]);
            uint rg = row_base + m;
            if (b < pc.B && rg < pc.M) {
                float v = cT[i] * pc.scale_out;
                uint o = pc.y_off + b * pc.y_stride + rg;
                if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
            }
        }
    }
#else
    uint sg_row = simd_id * 8u;
    simdgroup_store(acc0, &sh_c[0][sg_row], 64u);
    if (BM == 16u) simdgroup_store(acc1, &sh_c[8][sg_row], 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * 64u; idx += 256u) {
        uint b = idx >> 6u;
        uint r = idx & 63u;
        uint rg = row_base + r;
        if (b < pc.B && rg < pc.M) {
            float v = sh_c[b][r] * pc.scale_out;
            uint o = pc.y_off + b * pc.y_stride + rg;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
    }
#endif
}

template [[host_name("df_gemm_q4_b8")]]  kernel void df_gemm_q4_tmpl<8u>(
    device const uint*, device const half*, device const float4*, device float*,
    constant DFMatPC&, uint, uint, uint);
template [[host_name("df_gemm_q4_b16")]] kernel void df_gemm_q4_tmpl<16u>(
    device const uint*, device const half*, device const float4*, device float*,
    constant DFMatPC&, uint, uint, uint);

// S3_G128 SoA Independent-Simdgroup High-Occupancy Batched GEMM (B=2..8 or 9..16)
// NSG=2 (32 rows/TG, 64t, 6 KB shmem for small M<=2048: wk/wv/conv)
// NSG=4 (64 rows/TG, 128t, 8 KB shmem for M>2048: wq/wo/w_fc)
template <uint BM, uint NSG>
kernel void df_gemm_s3_tmpl(
    device const uint*   w_q   [[buffer(0)]],
    device const half2*  w_sz  [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant DFMatPC&    pc    [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
    constexpr uint N_ROWS = NSG * 16u;
    uint row_base = wgid * N_ROWS;
    uint ngrp = pc.K >> 7u;
    if (row_base >= pc.M || ngrp == 0u) return;

    alignas(16) threadgroup half sh_x[4][BM][32];
    alignas(16) threadgroup half sh_w[NSG][16][32];

    uint n16 = pc.K >> 4u; // 16-weight uints per row (8 per 128-group)
    uint xs  = pc.x_stride >> 2u;

    uint sg_row_base = row_base + simd_id * 16u;
    uint r_loc = simd_lane >> 1u; // 0..15
    uint h2    = simd_lane & 1u;  // 0..1 (2 lanes/row coalesced)
    uint safe_row = min(sg_row_base + r_loc, pc.M - 1u);

    device const uint*   lo_r = (w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const ushort* hi_r = (device const ushort*)(w_q + (pc.hi_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const half2*  sz_r = w_sz + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);
    device const float4* xb   = x_v4 + pc.x_off_f4;
    threadgroup half4*   wp   = (threadgroup half4*)(&sh_w[simd_id][r_loc][h2 * 16u]);

    // Zero-pad inactive batch rows in sh_x (fully unrolled, zero div/mod)
    if (NSG == 2u && BM == 8u) {
        uint lb = tid >> 3u;
        uint lk = tid & 7u;
        if (lb >= pc.B) {
            *(threadgroup half4*)(&sh_x[0][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[1][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[2][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[3][lb][lk * 4u]) = half4(0.0h);
        }
    } else if (NSG == 2u && BM == 16u) {
        uint lb = tid >> 3u;
        uint lk = tid & 7u;
        if (lb >= pc.B) {
            *(threadgroup half4*)(&sh_x[0][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[1][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[2][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[3][lb][lk * 4u]) = half4(0.0h);
        }
        if ((lb + 8u) >= pc.B) {
            *(threadgroup half4*)(&sh_x[0][lb + 8u][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[1][lb + 8u][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[2][lb + 8u][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[3][lb + 8u][lk * 4u]) = half4(0.0h);
        }
    } else if (BM == 8u) {
        uint sh_half = tid >> 6u;
        uint lb      = (tid & 63u) >> 3u;
        uint lk      = tid & 7u;
        if (lb >= pc.B) {
            *(threadgroup half4*)(&sh_x[sh_half * 2u + 0u][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[sh_half * 2u + 1u][lb][lk * 4u]) = half4(0.0h);
        }
    } else {
        uint lb = tid >> 3u;
        uint lk = tid & 7u;
        if (lb >= pc.B) {
            *(threadgroup half4*)(&sh_x[0][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[1][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[2][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[3][lb][lk * 4u]) = half4(0.0h);
        }
    }

#if defined(__HAVE_TENSOR__)
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), 16, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto X0 = metal::tensor<threadgroup half, metal::extents<int, 32, int(BM)>, metal::tensor_inline>(&sh_x[0][0][0], metal::extents<int, 32, int(BM)>());
    auto X1 = metal::tensor<threadgroup half, metal::extents<int, 32, int(BM)>, metal::tensor_inline>(&sh_x[1][0][0], metal::extents<int, 32, int(BM)>());
    auto X2 = metal::tensor<threadgroup half, metal::extents<int, 32, int(BM)>, metal::tensor_inline>(&sh_x[2][0][0], metal::extents<int, 32, int(BM)>());
    auto X3 = metal::tensor<threadgroup half, metal::extents<int, 32, int(BM)>, metal::tensor_inline>(&sh_x[3][0][0], metal::extents<int, 32, int(BM)>());
    auto W  = metal::tensor<threadgroup half, metal::extents<int, 32, 16>, metal::tensor_inline>(&sh_w[simd_id][0][0], metal::extents<int, 32, 16>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(X0), decltype(W), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
#else
    alignas(16) threadgroup float sh_c[NSG][BM][16];
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

    for (uint g = 0u; g < ngrp; ++g) {
        if (NSG == 2u && BM == 8u) {
            uint lb = tid >> 3u, lk = tid & 7u;
            if (lb < pc.B) {
                uint xbase = lb * xs + g * 32u + lk;
                *(threadgroup half4*)(&sh_x[0][lb][lk * 4u]) = half4(xb[xbase +  0u]);
                *(threadgroup half4*)(&sh_x[1][lb][lk * 4u]) = half4(xb[xbase +  8u]);
                *(threadgroup half4*)(&sh_x[2][lb][lk * 4u]) = half4(xb[xbase + 16u]);
                *(threadgroup half4*)(&sh_x[3][lb][lk * 4u]) = half4(xb[xbase + 24u]);
            }
        } else if (NSG == 2u && BM == 16u) {
            uint lb = tid >> 3u, lk = tid & 7u;
            if (lb < pc.B) {
                uint xbase = lb * xs + g * 32u + lk;
                *(threadgroup half4*)(&sh_x[0][lb][lk * 4u]) = half4(xb[xbase +  0u]);
                *(threadgroup half4*)(&sh_x[1][lb][lk * 4u]) = half4(xb[xbase +  8u]);
                *(threadgroup half4*)(&sh_x[2][lb][lk * 4u]) = half4(xb[xbase + 16u]);
                *(threadgroup half4*)(&sh_x[3][lb][lk * 4u]) = half4(xb[xbase + 24u]);
            }
            if ((lb + 8u) < pc.B) {
                uint xbase = (lb + 8u) * xs + g * 32u + lk;
                *(threadgroup half4*)(&sh_x[0][lb + 8u][lk * 4u]) = half4(xb[xbase +  0u]);
                *(threadgroup half4*)(&sh_x[1][lb + 8u][lk * 4u]) = half4(xb[xbase +  8u]);
                *(threadgroup half4*)(&sh_x[2][lb + 8u][lk * 4u]) = half4(xb[xbase + 16u]);
                *(threadgroup half4*)(&sh_x[3][lb + 8u][lk * 4u]) = half4(xb[xbase + 24u]);
            }
        } else if (BM == 8u) {
            uint sh_half = tid >> 6u;
            uint lb      = (tid & 63u) >> 3u;
            uint lk      = tid & 7u;
            if (lb < pc.B) {
                uint xbase = lb * xs + g * 32u + sh_half * 16u + lk;
                *(threadgroup half4*)(&sh_x[sh_half * 2u + 0u][lb][lk * 4u]) = half4(xb[xbase + 0u]);
                *(threadgroup half4*)(&sh_x[sh_half * 2u + 1u][lb][lk * 4u]) = half4(xb[xbase + 8u]);
            }
        } else {
            uint lb = tid >> 3u;
            uint lk = tid & 7u;
            if (lb < pc.B) {
                uint xbase = lb * xs + g * 32u + lk;
                *(threadgroup half4*)(&sh_x[0][lb][lk * 4u]) = half4(xb[xbase +  0u]);
                *(threadgroup half4*)(&sh_x[1][lb][lk * 4u]) = half4(xb[xbase +  8u]);
                *(threadgroup half4*)(&sh_x[2][lb][lk * 4u]) = half4(xb[xbase + 16u]);
                *(threadgroup half4*)(&sh_x[3][lb][lk * 4u]) = half4(xb[xbase + 24u]);
            }
        }

        half2 sz  = sz_r[g];
        half4 sc4 = half4(sz.x);
        half4 zc4 = half4(sz.y);
        uint l0 = lo_r[g * 8u + 0u + h2], l1 = lo_r[g * 8u + 2u + h2];
        uint l2 = lo_r[g * 8u + 4u + h2], l3 = lo_r[g * 8u + 6u + h2];
        uint h0 = hi_r[g * 8u + 0u + h2], h1 = hi_r[g * 8u + 2u + h2];
        uint h2v = hi_r[g * 8u + 4u + h2], h3 = hi_r[g * 8u + 6u + h2];

        wp[0] = fma(df_unpack4_s3_raw(l0,        h0       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s3_raw(l0 >>  8u, h0 >>  4u), sc4, zc4);
        wp[2] = fma(df_unpack4_s3_raw(l0 >> 16u, h0 >>  8u), sc4, zc4);
        wp[3] = fma(df_unpack4_s3_raw(l0 >> 24u, h0 >> 12u), sc4, zc4);
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if defined(__HAVE_TENSOR__)
        op.run(X0, W, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        wp[0] = fma(df_unpack4_s3_raw(l1,        h1       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s3_raw(l1 >>  8u, h1 >>  4u), sc4, zc4);
        wp[2] = fma(df_unpack4_s3_raw(l1 >> 16u, h1 >>  8u), sc4, zc4);
        wp[3] = fma(df_unpack4_s3_raw(l1 >> 24u, h1 >> 12u), sc4, zc4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op.run(X1, W, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        wp[0] = fma(df_unpack4_s3_raw(l2,        h2v       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s3_raw(l2 >>  8u, h2v >>  4u), sc4, zc4);
        wp[2] = fma(df_unpack4_s3_raw(l2 >> 16u, h2v >>  8u), sc4, zc4);
        wp[3] = fma(df_unpack4_s3_raw(l2 >> 24u, h2v >> 12u), sc4, zc4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op.run(X2, W, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        wp[0] = fma(df_unpack4_s3_raw(l3,        h3       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s3_raw(l3 >>  8u, h3 >>  4u), sc4, zc4);
        wp[2] = fma(df_unpack4_s3_raw(l3 >> 16u, h3 >>  8u), sc4, zc4);
        wp[3] = fma(df_unpack4_s3_raw(l3 >> 24u, h3 >> 12u), sc4, zc4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op.run(X3, W, cT);
#else
        auto run_sub_s3 = [&](uint sidx) {
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 wm0, wm1, xm0;
                simdgroup_load(wm0, &sh_w[simd_id][0][ks], 32u, ulong2(0), true);
                simdgroup_load(wm1, &sh_w[simd_id][8][ks], 32u, ulong2(0), true);
                simdgroup_load(xm0, &sh_x[sidx][0][ks], 32u);
                simdgroup_multiply_accumulate(acc00, xm0, wm0, acc00);
                simdgroup_multiply_accumulate(acc01, xm0, wm1, acc01);
                if (BM == 16u) {
                    simdgroup_half8x8 xm1;
                    simdgroup_load(xm1, &sh_x[sidx][8][ks], 32u);
                    simdgroup_multiply_accumulate(acc10, xm1, wm0, acc10);
                    simdgroup_multiply_accumulate(acc11, xm1, wm1, acc11);
                }
            }
        };
        run_sub_s3(0u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        wp[0] = fma(df_unpack4_s3_raw(l1,        h1       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s3_raw(l1 >>  8u, h1 >>  4u), sc4, zc4);
        wp[2] = fma(df_unpack4_s3_raw(l1 >> 16u, h1 >>  8u), sc4, zc4);
        wp[3] = fma(df_unpack4_s3_raw(l1 >> 24u, h1 >> 12u), sc4, zc4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        run_sub_s3(1u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        wp[0] = fma(df_unpack4_s3_raw(l2,        h2v       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s3_raw(l2 >>  8u, h2v >>  4u), sc4, zc4);
        wp[2] = fma(df_unpack4_s3_raw(l2 >> 16u, h2v >>  8u), sc4, zc4);
        wp[3] = fma(df_unpack4_s3_raw(l2 >> 24u, h2v >> 12u), sc4, zc4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        run_sub_s3(2u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        wp[0] = fma(df_unpack4_s3_raw(l3,        h3       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s3_raw(l3 >>  8u, h3 >>  4u), sc4, zc4);
        wp[2] = fma(df_unpack4_s3_raw(l3 >> 16u, h3 >>  8u), sc4, zc4);
        wp[3] = fma(df_unpack4_s3_raw(l3 >> 24u, h3 >> 12u), sc4, zc4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        run_sub_s3(3u);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if defined(__HAVE_TENSOR__)
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint m = uint(idx[0]);
            uint b = uint(idx[1]);
            uint rg = sg_row_base + m;
            if (b < pc.B && rg < pc.M) {
                float v = cT[i] * pc.scale_out;
                uint o = pc.y_off + b * pc.y_stride + rg;
                if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
            }
        }
    }
#else
    simdgroup_store(acc00, &sh_c[simd_id][0][0], 16u);
    simdgroup_store(acc01, &sh_c[simd_id][0][8], 16u);
    if (BM == 16u) {
        simdgroup_store(acc10, &sh_c[simd_id][8][0], 16u);
        simdgroup_store(acc11, &sh_c[simd_id][8][8], 16u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = simd_lane; idx < BM * 16u; idx += 32u) {
        uint b = idx >> 4u;
        uint r = idx & 15u;
        uint rg = sg_row_base + r;
        if (b < pc.B && rg < pc.M) {
            float v = sh_c[simd_id][b][r] * pc.scale_out;
            uint o = pc.y_off + b * pc.y_stride + rg;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
    }
#endif
}

template [[host_name("df_gemm_s3_b8_32")]]  kernel void df_gemm_s3_tmpl<8u, 2u>(
    device const uint*, device const half2*, device const float4*, device float*,
    constant DFMatPC&, uint, uint, uint, uint);
template [[host_name("df_gemm_s3_b16_32")]] kernel void df_gemm_s3_tmpl<16u, 2u>(
    device const uint*, device const half2*, device const float4*, device float*,
    constant DFMatPC&, uint, uint, uint, uint);
template [[host_name("df_gemm_s3_b8")]]     kernel void df_gemm_s3_tmpl<8u, 4u>(
    device const uint*, device const half2*, device const float4*, device float*,
    constant DFMatPC&, uint, uint, uint, uint);
template [[host_name("df_gemm_s3_b16")]]    kernel void df_gemm_s3_tmpl<16u, 4u>(
    device const uint*, device const half2*, device const float4*, device float*,
    constant DFMatPC&, uint, uint, uint, uint);

// S2_G128 GEMV (B=1): 16 rows/TG (4 rows/simdgroup). Dispatch: ((M + 15)/16, 1, 1) x 128
kernel void df_gemv_s2(
    device const uint*   w_q   [[buffer(0)]],
    device const half2*  w_sz  [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant DFMatPC&    pc    [[buffer(4)]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
    uint row0 = (wgid * 4u + simd_id) * 4u;
    if (row0 >= pc.M || pc.K == 0u) return;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, pc.M - 1u);
    uint r2 = min(row0 + 2u, pc.M - 1u);
    uint r3 = min(row0 + 3u, pc.M - 1u);

    uint nc   = pc.K >> 5u; // 32-weight uint2s per row (4 per 128-group)
    uint ngrp = pc.K >> 7u;
    device const uint2* q_base = (device const uint2*)(w_q + (pc.q_off << 2u));
    device const half2* s_base = w_sz + pc.s_off;
    device const float4* xv    = x_v4 + pc.x_off_f4;

    uint64_t o0 = uint64_t(r0) * uint64_t(nc);
    uint64_t o1 = uint64_t(r1) * uint64_t(nc);
    uint64_t o2 = uint64_t(r2) * uint64_t(nc);
    uint64_t o3 = uint64_t(r3) * uint64_t(nc);
    uint64_t s0 = uint64_t(r0) * uint64_t(ngrp);
    uint64_t s1 = uint64_t(r1) * uint64_t(ngrp);
    uint64_t s2 = uint64_t(r2) * uint64_t(ngrp);
    uint64_t s3 = uint64_t(r3) * uint64_t(ngrp);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint c = simd_lane; c < nc; c += 32u) {
        uint c8 = c * 8u;
        float4 f0 = xv[c8 + 0u], f1 = xv[c8 + 1u], f2 = xv[c8 + 2u], f3 = xv[c8 + 3u];
        half4 x0 = half4(f0), x1 = half4(f1), x2 = half4(f2), x3 = half4(f3);
        float4 fs = (f0 + f1) + (f2 + f3);
        f0 = xv[c8 + 4u]; f1 = xv[c8 + 5u]; f2 = xv[c8 + 6u]; f3 = xv[c8 + 7u];
        half4 x4 = half4(f0), x5 = half4(f1), x6 = half4(f2), x7 = half4(f3);
        fs += (f0 + f1) + (f2 + f3);
        float sx = (fs.x + fs.y) + (fs.z + fs.w);
        uint grp = c >> 2u;

        { uint2 w = q_base[o0 + c]; half2 sz = s_base[s0 + grp]; float sc = float(sz.x);
          float d = df_dot_s2_16(w.x, x0, x1, x2, x3) + df_dot_s2_16(w.y, x4, x5, x6, x7);
          a0 = fma(d, sc, fma(sx, fma(2.0f, sc, float(sz.y)), a0)); }
        { uint2 w = q_base[o1 + c]; half2 sz = s_base[s1 + grp]; float sc = float(sz.x);
          float d = df_dot_s2_16(w.x, x0, x1, x2, x3) + df_dot_s2_16(w.y, x4, x5, x6, x7);
          a1 = fma(d, sc, fma(sx, fma(2.0f, sc, float(sz.y)), a1)); }
        { uint2 w = q_base[o2 + c]; half2 sz = s_base[s2 + grp]; float sc = float(sz.x);
          float d = df_dot_s2_16(w.x, x0, x1, x2, x3) + df_dot_s2_16(w.y, x4, x5, x6, x7);
          a2 = fma(d, sc, fma(sx, fma(2.0f, sc, float(sz.y)), a2)); }
        { uint2 w = q_base[o3 + c]; half2 sz = s_base[s3 + grp]; float sc = float(sz.x);
          float d = df_dot_s2_16(w.x, x0, x1, x2, x3) + df_dot_s2_16(w.y, x4, x5, x6, x7);
          a3 = fma(d, sc, fma(sx, fma(2.0f, sc, float(sz.y)), a3)); }
    }
    a0 = simd_sum(a0) * pc.scale_out;
    a1 = simd_sum(a1) * pc.scale_out;
    a2 = simd_sum(a2) * pc.scale_out;
    a3 = simd_sum(a3) * pc.scale_out;
    if (simd_lane == 0u) {
        uint o0y = pc.y_off + row0;
        if (pc.add_mode != 0u) {
            y_out[o0y] += a0;
            if (row0 + 1u < pc.M) y_out[o0y + 1u] += a1;
            if (row0 + 2u < pc.M) y_out[o0y + 2u] += a2;
            if (row0 + 3u < pc.M) y_out[o0y + 3u] += a3;
        } else {
            y_out[o0y] = a0;
            if (row0 + 1u < pc.M) y_out[o0y + 1u] = a1;
            if (row0 + 2u < pc.M) y_out[o0y + 2u] = a2;
            if (row0 + 3u < pc.M) y_out[o0y + 3u] = a3;
        }
    }
}

// S2_G128 Independent-Simdgroup High-Occupancy Batched GEMM (B=2..8 or 9..16)
// NSG=4 (64 rows/TG, 128t, 8 KB shmem) & NSG=8 (128 rows/TG, 256t, 12 KB shmem for large M>=12288)
template <uint BM, uint NSG>
kernel void df_gemm_s2_tmpl(
    device const uint*   w_q   [[buffer(0)]],
    device const half2*  w_sz  [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant DFMatPC&    pc    [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
    constexpr uint N_ROWS = NSG * 16u;
    uint row_base = wgid * N_ROWS;
    uint ngrp = pc.K >> 7u;
    if (row_base >= pc.M || ngrp == 0u) return;

    alignas(16) threadgroup half sh_x[4][BM][32];
    alignas(16) threadgroup half sh_w[NSG][16][32];

    uint n16 = pc.K >> 4u; // 16-weight uints per row (8 per 128-group)
    uint xs  = pc.x_stride >> 2u;

    uint sg_row_base = row_base + simd_id * 16u;
    uint r_loc = simd_lane >> 1u; // 0..15
    uint h2    = simd_lane & 1u;  // 0..1 (2 lanes/row coalesced)
    uint safe_row = min(sg_row_base + r_loc, pc.M - 1u);

    device const uint*   q_r  = (w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const half2*  sz_r = w_sz + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);
    device const float4* xb   = x_v4 + pc.x_off_f4;
    threadgroup half4*   wp   = (threadgroup half4*)(&sh_w[simd_id][r_loc][h2 * 16u]);

    // Zero-pad inactive batch rows in sh_x (fully unrolled, zero div/mod)
    if (NSG == 8u && BM == 16u) {
        uint sh_half = tid >> 7u;
        uint lb      = (tid & 127u) >> 3u;
        uint lk      = tid & 7u;
        if (lb >= pc.B) {
            *(threadgroup half4*)(&sh_x[sh_half * 2u + 0u][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[sh_half * 2u + 1u][lb][lk * 4u]) = half4(0.0h);
        }
    } else if (BM == 8u) {
        uint sh_half = tid >> 6u;
        uint lb      = (tid & 63u) >> 3u;
        uint lk      = tid & 7u;
        if (lb >= pc.B) {
            *(threadgroup half4*)(&sh_x[sh_half * 2u + 0u][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[sh_half * 2u + 1u][lb][lk * 4u]) = half4(0.0h);
        }
    } else {
        uint lb = tid >> 3u;
        uint lk = tid & 7u;
        if (lb >= pc.B) {
            *(threadgroup half4*)(&sh_x[0][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[1][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[2][lb][lk * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[3][lb][lk * 4u]) = half4(0.0h);
        }
    }

#if defined(__HAVE_TENSOR__)
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), 16, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto X0 = metal::tensor<threadgroup half, metal::extents<int, 32, int(BM)>, metal::tensor_inline>(&sh_x[0][0][0], metal::extents<int, 32, int(BM)>());
    auto X1 = metal::tensor<threadgroup half, metal::extents<int, 32, int(BM)>, metal::tensor_inline>(&sh_x[1][0][0], metal::extents<int, 32, int(BM)>());
    auto X2 = metal::tensor<threadgroup half, metal::extents<int, 32, int(BM)>, metal::tensor_inline>(&sh_x[2][0][0], metal::extents<int, 32, int(BM)>());
    auto X3 = metal::tensor<threadgroup half, metal::extents<int, 32, int(BM)>, metal::tensor_inline>(&sh_x[3][0][0], metal::extents<int, 32, int(BM)>());
    auto W  = metal::tensor<threadgroup half, metal::extents<int, 32, 16>, metal::tensor_inline>(&sh_w[simd_id][0][0], metal::extents<int, 32, 16>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(X0), decltype(W), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
#else
    alignas(16) threadgroup float sh_c[NSG][BM][16];
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

    for (uint g = 0u; g < ngrp; ++g) {
        if (NSG == 8u && BM == 16u) {
            uint sh_half = tid >> 7u;
            uint lb      = (tid & 127u) >> 3u;
            uint lk      = tid & 7u;
            if (lb < pc.B) {
                uint xbase = lb * xs + g * 32u + sh_half * 16u + lk;
                *(threadgroup half4*)(&sh_x[sh_half * 2u + 0u][lb][lk * 4u]) = half4(xb[xbase + 0u]);
                *(threadgroup half4*)(&sh_x[sh_half * 2u + 1u][lb][lk * 4u]) = half4(xb[xbase + 8u]);
            }
        } else if (BM == 8u) {
            uint sh_half = tid >> 6u;
            uint lb      = (tid & 63u) >> 3u;
            uint lk      = tid & 7u;
            if (lb < pc.B) {
                uint xbase = lb * xs + g * 32u + sh_half * 16u + lk;
                *(threadgroup half4*)(&sh_x[sh_half * 2u + 0u][lb][lk * 4u]) = half4(xb[xbase + 0u]);
                *(threadgroup half4*)(&sh_x[sh_half * 2u + 1u][lb][lk * 4u]) = half4(xb[xbase + 8u]);
            }
        } else {
            uint lb = tid >> 3u;
            uint lk = tid & 7u;
            if (lb < pc.B) {
                uint xbase = lb * xs + g * 32u + lk;
                *(threadgroup half4*)(&sh_x[0][lb][lk * 4u]) = half4(xb[xbase +  0u]);
                *(threadgroup half4*)(&sh_x[1][lb][lk * 4u]) = half4(xb[xbase +  8u]);
                *(threadgroup half4*)(&sh_x[2][lb][lk * 4u]) = half4(xb[xbase + 16u]);
                *(threadgroup half4*)(&sh_x[3][lb][lk * 4u]) = half4(xb[xbase + 24u]);
            }
        }

        half2 sz  = sz_r[g];
        half4 sc4 = half4(sz.x);
        half4 zc4 = half4(sz.y);
        uint w0 = q_r[g * 8u + 0u + h2], w1 = q_r[g * 8u + 2u + h2];
        uint w2 = q_r[g * 8u + 4u + h2], w3 = q_r[g * 8u + 6u + h2];

        wp[0] = fma(df_unpack4_s2_raw(w0       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s2_raw(w0 >>  8u), sc4, zc4);
        wp[2] = fma(df_unpack4_s2_raw(w0 >> 16u), sc4, zc4);
        wp[3] = fma(df_unpack4_s2_raw(w0 >> 24u), sc4, zc4);
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if defined(__HAVE_TENSOR__)
        op.run(X0, W, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        wp[0] = fma(df_unpack4_s2_raw(w1       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s2_raw(w1 >>  8u), sc4, zc4);
        wp[2] = fma(df_unpack4_s2_raw(w1 >> 16u), sc4, zc4);
        wp[3] = fma(df_unpack4_s2_raw(w1 >> 24u), sc4, zc4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op.run(X1, W, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        wp[0] = fma(df_unpack4_s2_raw(w2       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s2_raw(w2 >>  8u), sc4, zc4);
        wp[2] = fma(df_unpack4_s2_raw(w2 >> 16u), sc4, zc4);
        wp[3] = fma(df_unpack4_s2_raw(w2 >> 24u), sc4, zc4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op.run(X2, W, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        wp[0] = fma(df_unpack4_s2_raw(w3       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s2_raw(w3 >>  8u), sc4, zc4);
        wp[2] = fma(df_unpack4_s2_raw(w3 >> 16u), sc4, zc4);
        wp[3] = fma(df_unpack4_s2_raw(w3 >> 24u), sc4, zc4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op.run(X3, W, cT);
#else
        auto run_sub_s2 = [&](uint sidx) {
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 wm0, wm1, xm0;
                simdgroup_load(wm0, &sh_w[simd_id][0][ks], 32u, ulong2(0), true);
                simdgroup_load(wm1, &sh_w[simd_id][8][ks], 32u, ulong2(0), true);
                simdgroup_load(xm0, &sh_x[sidx][0][ks], 32u);
                simdgroup_multiply_accumulate(acc00, xm0, wm0, acc00);
                simdgroup_multiply_accumulate(acc01, xm0, wm1, acc01);
                if (BM == 16u) {
                    simdgroup_half8x8 xm1;
                    simdgroup_load(xm1, &sh_x[sidx][8][ks], 32u);
                    simdgroup_multiply_accumulate(acc10, xm1, wm0, acc10);
                    simdgroup_multiply_accumulate(acc11, xm1, wm1, acc11);
                }
            }
        };
        run_sub_s2(0u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        wp[0] = fma(df_unpack4_s2_raw(w1       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s2_raw(w1 >>  8u), sc4, zc4);
        wp[2] = fma(df_unpack4_s2_raw(w1 >> 16u), sc4, zc4);
        wp[3] = fma(df_unpack4_s2_raw(w1 >> 24u), sc4, zc4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        run_sub_s2(1u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        wp[0] = fma(df_unpack4_s2_raw(w2       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s2_raw(w2 >>  8u), sc4, zc4);
        wp[2] = fma(df_unpack4_s2_raw(w2 >> 16u), sc4, zc4);
        wp[3] = fma(df_unpack4_s2_raw(w2 >> 24u), sc4, zc4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        run_sub_s2(2u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        wp[0] = fma(df_unpack4_s2_raw(w3       ), sc4, zc4);
        wp[1] = fma(df_unpack4_s2_raw(w3 >>  8u), sc4, zc4);
        wp[2] = fma(df_unpack4_s2_raw(w3 >> 16u), sc4, zc4);
        wp[3] = fma(df_unpack4_s2_raw(w3 >> 24u), sc4, zc4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        run_sub_s2(3u);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if defined(__HAVE_TENSOR__)
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint m = uint(idx[0]);
            uint b = uint(idx[1]);
            uint rg = sg_row_base + m;
            if (b < pc.B && rg < pc.M) {
                float v = cT[i] * pc.scale_out;
                uint o = pc.y_off + b * pc.y_stride + rg;
                if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
            }
        }
    }
#else
    simdgroup_store(acc00, &sh_c[simd_id][0][0], 16u);
    simdgroup_store(acc01, &sh_c[simd_id][0][8], 16u);
    if (BM == 16u) {
        simdgroup_store(acc10, &sh_c[simd_id][8][0], 16u);
        simdgroup_store(acc11, &sh_c[simd_id][8][8], 16u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = simd_lane; idx < BM * 16u; idx += 32u) {
        uint b = idx >> 4u;
        uint r = idx & 15u;
        uint rg = sg_row_base + r;
        if (b < pc.B && rg < pc.M) {
            float v = sh_c[simd_id][b][r] * pc.scale_out;
            uint o = pc.y_off + b * pc.y_stride + rg;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
    }
#endif
}

template [[host_name("df_gemm_s2_b8")]]      kernel void df_gemm_s2_tmpl<8u, 4u>(
    device const uint*, device const half2*, device const float4*, device float*,
    constant DFMatPC&, uint, uint, uint, uint);
template [[host_name("df_gemm_s2_b16")]]     kernel void df_gemm_s2_tmpl<16u, 4u>(
    device const uint*, device const half2*, device const float4*, device float*,
    constant DFMatPC&, uint, uint, uint, uint);
template [[host_name("df_gemm_s2_b16_128")]] kernel void df_gemm_s2_tmpl<16u, 8u>(
    device const uint*, device const half2*, device const float4*, device float*,
    constant DFMatPC&, uint, uint, uint, uint);

// ----------------------------------------------------------------------------
// 4. GroupedDynamicCausalConv (prepare side=0, fused prep+FWHT128, finish side=1 + residual add)
// ----------------------------------------------------------------------------
struct DFConvPC {
    uint B;
    uint H;
    uint K_conv;
    uint group_size;
    uint num_groups;
    uint side;
    uint add_mode;
    uint _pad;
};

kernel void df_grouped_dyn_conv_f32(
    device const float* hidden [[buffer(0)]],
    device const float* dyn    [[buffer(1)]],
    device const float* base_k [[buffer(2)]],
    device float*       out    [[buffer(3)]],
    constant DFConvPC&  pc     [[buffer(4)]],
    uint gid                   [[thread_position_in_grid]])
{
    uint total = pc.B * pc.H;
    if (gid >= total) return;
    uint b = gid / pc.H;
    uint h = gid % pc.H;
    uint g = h / pc.group_size;

    uint dyn_row_stride = 2u * pc.K_conv * pc.num_groups;
    uint dyn_side_base  = b * dyn_row_stride + pc.side * pc.K_conv * pc.num_groups + g;
    uint base_side_off  = pc.side * pc.K_conv * pc.H + h;

    float acc = 0.0f;
    for (uint tap = 0u; tap < pc.K_conv; ++tap) {
        if (b >= tap) {
            float coeff = base_k[base_side_off + tap * pc.H]
                        + dyn[dyn_side_base + tap * pc.num_groups];
            acc = fma(coeff, hidden[(b - tap) * pc.H + h], acc);
        }
    }
    if (pc.add_mode != 0u) out[gid] += acc; else out[gid] = acc;
}

// Fused GroupedDynamicCausalConv (side=0 prepare) + Zero-Barrier FWHT-128 (requires H % 128 == 0).
// Dispatch: (((B * (H / 128)) + 3) / 4, 1, 1) x 128 threads
kernel void df_dyn_conv_prep_fwht128_f32(
    device const float4* hidden  [[buffer(0)]],
    device const float*  dyn     [[buffer(1)]],
    device const float4* base_k  [[buffer(2)]],
    device float4*       out_rot [[buffer(3)]],
    constant DFConvPC&   pc      [[buffer(4)]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]],
    uint wgid                    [[threadgroup_position_in_grid]])
{
    uint nblk_row = pc.H >> 7u;
    uint blk_g    = wgid * 4u + simd_id;
    uint total_blk = pc.B * nblk_row;
    if (blk_g >= total_blk) return;

    uint b   = blk_g / nblk_row;
    uint blk = blk_g % nblk_row;
    uint H4  = pc.H >> 2u;
    uint h4  = blk * 32u + simd_lane;
    uint h0  = h4 * 4u;

    uint dyn_row_stride = 2u * pc.K_conv * pc.num_groups;
    uint dyn_b_base     = b * dyn_row_stride;

    float4 acc = float4(0.0f);
    if ((pc.group_size & 3u) == 0u && pc.group_size >= 4u) {
        uint g = h0 / pc.group_size;
        uint dyn_base = dyn_b_base + g;
        for (uint tap = 0u; tap < pc.K_conv; ++tap) {
            if (b >= tap) {
                float4 bk = base_k[tap * H4 + h4];
                float  dv = dyn[dyn_base + tap * pc.num_groups];
                float4 hv = hidden[(b - tap) * H4 + h4];
                acc = fma(bk + float4(dv), hv, acc);
            }
        }
    } else {
        uint g0 = (h0 + 0u) / pc.group_size;
        uint g1 = (h0 + 1u) / pc.group_size;
        uint g2 = (h0 + 2u) / pc.group_size;
        uint g3 = (h0 + 3u) / pc.group_size;
        for (uint tap = 0u; tap < pc.K_conv; ++tap) {
            if (b >= tap) {
                uint toff = tap * pc.num_groups;
                float4 bk = base_k[tap * H4 + h4];
                float4 dv = float4(dyn[dyn_b_base + g0 + toff], dyn[dyn_b_base + g1 + toff],
                                   dyn[dyn_b_base + g2 + toff], dyn[dyn_b_base + g3 + toff]);
                float4 hv = hidden[(b - tap) * H4 + h4];
                acc = fma(bk + dv, hv, acc);
            }
        }
    }
    out_rot[b * H4 + h4] = df_fwht128_vec4(acc, simd_lane);
}

// ----------------------------------------------------------------------------
// 5. Rotating FP16 Context KV Cache Write & Ephemeral Proposal K-Norm + NeoX RoPE
// ----------------------------------------------------------------------------
struct DFKvWritePC {
    uint64_t kv_layer_off;
    uint S;
    uint pos0;
    uint n_kv;
    uint hd;
    uint max_slots;
    uint is_sliding;
    uint has_qk_norm;
    float eps;
    float rope_theta;
    uint _pad;
};

// Dispatch: (S * n_kv, 1, 1) x 128 threads (hd <= 128)
kernel void df_kv_write_ctx(
    device const float*    K_ctx    [[buffer(0)]],
    device const float*    V_ctx    [[buffer(1)]],
    device const float*    k_norm   [[buffer(2)]],
    device half*           kv_k_f16 [[buffer(3)]],
    device half*           kv_v_f16 [[buffer(4)]],
    constant DFKvWritePC&  pc       [[buffer(5)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint wgid                       [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_k[128];
    threadgroup float sh_red[4];

    uint s  = wgid / pc.n_kv;
    uint kh = wgid % pc.n_kv;
    uint pos = pc.pos0 + s;
    uint base = (s * pc.n_kv + kh) * pc.hd;

    float kv = (tid < pc.hd) ? K_ctx[base + tid] : 0.0f;
    sh_k[tid] = kv;

    if (pc.has_qk_norm != 0u) {
        float ss = simd_sum(kv * kv);
        if (simd_lane == 0u) sh_red[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = (sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]);
            sh_red[0] = rsqrt(t / float(pc.hd) + pc.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < pc.hd) {
            sh_k[tid] = kv * sh_red[0] * k_norm[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint half_hd = pc.hd >> 1u;
    if (tid < half_hd) {
        float freq = pow(pc.rope_theta, -2.0f * float(tid) / float(pc.hd));
        float ang = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = sh_k[tid];
        float x1 = sh_k[tid + half_hd];
        sh_k[tid]           = x0 * cs - x1 * sn;
        sh_k[tid + half_hd] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < pc.hd) {
        uint slot = (pc.is_sliding != 0u) ? (pos % pc.max_slots) : min(pos, pc.max_slots - 1u);
        uint64_t dst = pc.kv_layer_off + (uint64_t(kh) * uint64_t(pc.max_slots) + uint64_t(slot)) * uint64_t(pc.hd) + uint64_t(tid);
        kv_k_f16[dst] = half(sh_k[tid]);
        kv_v_f16[dst] = half(V_ctx[base + tid]);
    }
}

// Dispatch: (B * n_kv, 1, 1) x 128 threads
kernel void df_prop_k_norm_rope(
    device float*          K_prop [[buffer(0)]],
    device const float*    k_norm [[buffer(1)]],
    constant DFKvWritePC&  pc     [[buffer(2)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint wgid                     [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_k[128];
    threadgroup float sh_red[4];

    uint b  = wgid / pc.n_kv;
    uint kh = wgid % pc.n_kv;
    uint pos = pc.pos0 + b;
    uint base = (b * pc.n_kv + kh) * pc.hd;

    float kv = (tid < pc.hd) ? K_prop[base + tid] : 0.0f;
    sh_k[tid] = kv;

    if (pc.has_qk_norm != 0u) {
        float ss = simd_sum(kv * kv);
        if (simd_lane == 0u) sh_red[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = (sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]);
            sh_red[0] = rsqrt(t / float(pc.hd) + pc.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < pc.hd) {
            sh_k[tid] = kv * sh_red[0] * k_norm[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint half_hd = pc.hd >> 1u;
    if (tid < half_hd) {
        float freq = pow(pc.rope_theta, -2.0f * float(tid) / float(pc.hd));
        float ang = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = sh_k[tid];
        float x1 = sh_k[tid + half_hd];
        sh_k[tid]           = x0 * cs - x1 * sn;
        sh_k[tid + half_hd] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < pc.hd) {
        K_prop[base + tid] = sh_k[tid];
    }
}

// ----------------------------------------------------------------------------
// 6. Non-Causal / Sliding-Window GQA Attention over [Cached Ctx FP16 KV | Proposal KV]
// Dispatch: (B * n_q, 1, 1) x 128 threads (4 simdgroups)
// ----------------------------------------------------------------------------
struct DFAttnPC {
    uint64_t kv_layer_off;
    uint B;
    uint pos_prop0;
    uint ctx_len;
    uint n_q;
    uint n_kv;
    uint hd;
    uint max_slots;
    uint sliding_window;
    uint is_sliding;
    uint is_causal;
    uint has_qk_norm;
    float eps;
    float rope_theta;
    float attn_scale;
};

kernel void df_attn_noncausal(
    device const float* Q_prop   [[buffer(0)]],
    device const float* q_norm   [[buffer(1)]],
    device const half*  kv_k_f16 [[buffer(2)]],
    device const half*  kv_v_f16 [[buffer(3)]],
    device const float* K_prop   [[buffer(4)]],
    device const float* V_prop   [[buffer(5)]],
    device float*       A_out    [[buffer(6)]],
    constant DFAttnPC&  pc       [[buffer(7)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint wgid                    [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_q[128];
    threadgroup float sh_red[4];
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4][128];

    uint b = wgid / pc.n_q;
    uint h = wgid % pc.n_q;
    uint g_mul = max(1u, pc.n_q / max(1u, pc.n_kv));
    uint kh = h / g_mul;
    uint q_pos = pc.pos_prop0 + b;
    uint q_base = (b * pc.n_q + h) * pc.hd;

    float qv = (tid < pc.hd) ? Q_prop[q_base + tid] : 0.0f;
    sh_q[tid] = qv;

    if (pc.has_qk_norm != 0u) {
        float ss = simd_sum(qv * qv);
        if (simd_lane == 0u) sh_red[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = (sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]);
            sh_red[0] = rsqrt(t / float(pc.hd) + pc.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < pc.hd) {
            sh_q[tid] = qv * sh_red[0] * q_norm[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint half_hd = pc.hd >> 1u;
    if (tid < half_hd) {
        float freq = pow(pc.rope_theta, -2.0f * float(tid) / float(pc.hd));
        float ang = float(q_pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = sh_q[tid];
        float x1 = sh_q[tid + half_hd];
        sh_q[tid]           = x0 * cs - x1 * sn;
        sh_q[tid + half_hd] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d0 = simd_lane * 4u;
    bool d_valid = (d0 < pc.hd);
    float4 q4 = d_valid ? (float4(sh_q[d0], sh_q[d0 + 1u], sh_q[d0 + 2u], sh_q[d0 + 3u]) * pc.attn_scale) : float4(0.0f);

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float4 o_loc = float4(0.0f);

    // Pass 1: Cached context KV within sliding window: (q_pos - p) < sliding_window
    uint ctx_start = (pc.pos_prop0 >= pc.ctx_len) ? (pc.pos_prop0 - pc.ctx_len) : 0u;
    uint win_start = (pc.is_sliding != 0u && pc.sliding_window > 0u && (q_pos + 1u) > pc.sliding_window)
                     ? (q_pos + 1u - pc.sliding_window) : 0u;
    uint p_begin = max(ctx_start, win_start);
    uint p_end   = pc.pos_prop0;
    uint ctx_span = (p_end > p_begin) ? (p_end - p_begin) : 0u;

    uint64_t kv_kh_base = pc.kv_layer_off + uint64_t(kh) * uint64_t(pc.max_slots) * uint64_t(pc.hd);

    for (uint j = simd_id; j < ctx_span; j += 4u) {
        uint p = p_begin + j;
        uint slot = (pc.is_sliding != 0u) ? (p % pc.max_slots) : min(p, pc.max_slots - 1u);
        uint64_t off = kv_kh_base + uint64_t(slot) * uint64_t(pc.hd) + uint64_t(d0);
        float4 k4 = d_valid ? float4(*(device const half4*)(kv_k_f16 + off)) : float4(0.0f);
        float score = simd_sum(dot(q4, k4));

        float m_new = max(m_loc, score);
        float alpha = (m_loc > -1e20f) ? exp(m_loc - m_new) : 0.0f;
        float beta  = exp(score - m_new);
        l_loc = l_loc * alpha + beta;
        m_loc = m_new;

        if (d_valid) {
            float4 v4 = float4(*(device const half4*)(kv_v_f16 + off));
            o_loc = o_loc * alpha + v4 * beta;
        }
    }

    // Pass 2: Ephemeral proposal block KV (non-causal when is_causal == 0)
    uint prop_end = (pc.is_causal != 0u) ? (b + 1u) : pc.B;
    for (uint pb = simd_id; pb < prop_end; pb += 4u) {
        uint poff = (pb * pc.n_kv + kh) * pc.hd + d0;
        float4 k4 = d_valid ? (*(device const float4*)(K_prop + poff)) : float4(0.0f);
        float score = simd_sum(dot(q4, k4));

        float m_new = max(m_loc, score);
        float alpha = (m_loc > -1e20f) ? exp(m_loc - m_new) : 0.0f;
        float beta  = exp(score - m_new);
        l_loc = l_loc * alpha + beta;
        m_loc = m_new;

        if (d_valid) {
            float4 v4 = *(device const float4*)(V_prop + poff);
            o_loc = o_loc * alpha + v4 * beta;
        }
    }

    if (simd_lane == 0u) { sh_m[simd_id] = m_loc; sh_l[simd_id] = l_loc; }
    if (d_valid) {
        sh_o[simd_id][d0 + 0u] = o_loc.x;
        sh_o[simd_id][d0 + 1u] = o_loc.y;
        sh_o[simd_id][d0 + 2u] = o_loc.z;
        sh_o[simd_id][d0 + 3u] = o_loc.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < pc.hd) {
        float mg = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
        float lg = 0.0f;
        float og = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            if (sh_l[s] > 0.0f) {
                float w = exp(sh_m[s] - mg);
                lg += sh_l[s] * w;
                og += sh_o[s][tid] * w;
            }
        }
        A_out[q_base + tid] = (lg > 1e-20f) ? (og / lg) : 0.0f;
    }
}

// ----------------------------------------------------------------------------
// 7. Batched FP16 Hidden Projection for CandidateSelector: [B, H] @ [R, H]^T -> [B, R]
// Dispatch: ((R + 3) / 4, B, 1) x 128 threads (4 simdgroups = 4 rows/TG)
// ----------------------------------------------------------------------------
struct DFHProjPC {
    uint B;
    uint H;
    uint R;
    uint _pad;
};

kernel void df_hproj_f16(
    device const float4* x_f4  [[buffer(0)]],
    device const half4*  w_f16 [[buffer(1)]],
    device float*        y_out [[buffer(2)]],
    constant DFHProjPC&  pc    [[buffer(3)]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint2 wgid                 [[threadgroup_position_in_grid]])
{
    uint r = wgid.x * 4u + simd_id;
    uint b = wgid.y;
    if (r >= pc.R || b >= pc.B) return;
    uint H4 = pc.H >> 2u;
    device const float4* xr = x_f4 + uint64_t(b) * uint64_t(H4);
    device const half4*  wr = w_f16 + uint64_t(r) * uint64_t(H4);
    float acc = 0.0f;
    for (uint i = simd_lane; i < H4; i += 32u) {
        acc += dot(xr[i], float4(wr[i]));
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        y_out[b * pc.R + r] = acc;
    }
}
)MSL";

} // namespace orochi_metal
