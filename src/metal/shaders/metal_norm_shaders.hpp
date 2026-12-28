#pragma once
// metal_norm_shaders.hpp — RMSNorm, Zero-Barrier FWHT-128, SwiGLU/GeGLU Activations,
// Elementwise Ops, Tap-Concat, Hi-Plane Bitslice/Popcnt, Top-K & EMA Helpers.

namespace orochi_metal {

static constexpr const char* OROCHI_MSL_NORM = R"MSL(
// ============================================================================
// Normalization, FWHT-128, Activations, Elementwise, Tap-Concat & Sparse Top-K/EMA Kernels
// ============================================================================
kernel void rmsnorm_f32(
    device const float* x      [[buffer(0)]],
    device const float* w      [[buffer(1)]],
    device float*       y      [[buffer(2)]],
    constant RmsNormPC& pc     [[buffer(3)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint bid                   [[threadgroup_position_in_grid]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]])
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
    if (pc.has_w != 0u) {
        if (pc.one_plus_w != 0u) {
            for (uint i = tid; i < pc.H; i += 256u) y[base_y + i] = x[base_x + i] * inv * (1.0f + w[i]);
        } else {
            for (uint i = tid; i < pc.H; i += 256u) y[base_y + i] = x[base_x + i] * inv * w[i];
        }
    } else {
        for (uint i = tid; i < pc.H; i += 256u) y[base_y + i] = x[base_x + i] * inv;
    }
}

// ============================================================================
// 1b. Fused RMSNorm + Zero-Barrier FWHT-128 (saves 52 DRAM round-trips/step!)
// Produces y_rot = FWHT128(RMSNorm(x)), and optionally y_norm = RMSNorm(x).
// Requires H % 128 == 0. Dispatch: (B, 1, 1) threadgroups of 128 threads (4 simdgroups).
// ============================================================================
kernel void rmsnorm_fwht128_f32(
    device const float4* x      [[buffer(0)]],
    device const float4* w      [[buffer(1)]],
    device float4*       y_norm [[buffer(2)]],
    device float4*       y_rot  [[buffer(3)]],
    constant RmsNormPC&  pc     [[buffer(4)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint bid                    [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh[4];
    const uint H4 = pc.H >> 2u;
    const uint base4 = bid * H4;
    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 128u) {
        float4 v = x[base4 + i];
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
        float4 v = x[base4 + off4] * inv;
        if (pc.has_w != 0u) {
            float4 wv = w[off4];
            v *= (pc.one_plus_w != 0u) ? (float4(1.0f) + wv) : wv;
        }
        if (pc.write_norm != 0u) {
            y_norm[base4 + off4] = v;
        }
        y_rot[base4 + off4] = fwht128_vec4(v, simd_lane);
    }
}

kernel void fwht128_f32(
    device const float4* x_in   [[buffer(0)]],
    device float4*       x_out  [[buffer(1)]],
    constant FwhtPC&     pc     [[buffer(2)]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]],
    uint wgid                   [[threadgroup_position_in_grid]])
{
    uint blk = wgid * 4u + simd_id;
    if (blk * 128u >= pc.total_n) return;
    uint idx4 = blk * 32u + simd_lane;
    x_out[idx4] = fwht128_vec4(x_in[idx4], simd_lane);
}

kernel void act_fwht128_f32(
    device const float4* a_in   [[buffer(0)]],
    device const float4* b_in   [[buffer(1)]],
    device float4*       x_out  [[buffer(2)]],
    constant FwhtPC&     pc     [[buffer(3)]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]],
    uint wgid                   [[threadgroup_position_in_grid]])
{
    uint blk = wgid * 4u + simd_id;
    if (blk * 128u >= pc.total_n) return;
    uint idx4 = blk * 32u + simd_lane;
    float4 g = a_in[idx4];
    float4 u = b_in[idx4];
    float4 v;
    if (pc.mode == 0u) {
        v = (g / (float4(1.0f) + exp(-g))) * u;
    } else {
        float4 ag = 0.5f * g * (float4(1.0f) + tanh(clamp(0.7978845608f * (g + 0.044715f * g * g * g), -10.0f, 10.0f)));
        v = ag * u;
    }
    x_out[idx4] = fwht128_vec4(v, simd_lane);
}

kernel void tap_concat_f32(
    device const float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant TapPC&     pc  [[buffer(2)]],
    uint gid                [[thread_position_in_grid]])
{
    uint total = pc.B * pc.H;
    if (gid >= total) return;
    uint b = gid / pc.H;
    uint c = gid % pc.H;
    dst[(b * pc.n_tap + pc.tap_idx) * pc.H + c] = src[gid];
}

kernel void vec_ops_f32(
    device float*       a    [[buffer(0)]],
    device const float* b    [[buffer(1)]],
    constant VecPC&     pc   [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= pc.N) return;
    if (pc.mode == 0u) {
        float g = a[gid];
        a[gid] = (g / (1.0f + exp(-g))) * b[gid];
    } else if (pc.mode == 1u) {
        float g = a[gid];
        float ag = 0.5f * g * (1.0f + tanh(clamp(0.7978845608f * (g + 0.044715f * g * g * g), -10.0f, 10.0f)));
        a[gid] = ag * b[gid];
    } else {
        a[gid] += b[gid];
    }
}

// 12a. Single-TG (1024t) Zero-CPU-Sync GPU Top-K on |u[j]| -> writes active_ids[k_act] & signed u_act[k_act]
// Dispatch: (1, 1, 1) x 1024 threads
kernel void gpu_topk_abs_u_1tg(
    device const float*   u_in       [[buffer(0)]],
    device uint*          active_ids [[buffer(1)]],
    device float*         u_act      [[buffer(2)]],
    constant TopkAbsUPC&  pc         [[buffer(3)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint hist[1024];
    threadgroup uint        sg_sums[32];
    threadgroup uint        sh_tau_bin;
    threadgroup atomic_int  sh_rem_tie;
    threadgroup atomic_uint sh_write_ptr;

    uint N = pc.N;
    uint k_target = min(pc.k_act, N);
    if (N == 0u || k_target == 0u) return;

    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) {
        sh_tau_bin = 0u;
        atomic_store_explicit(&sh_rem_tie, 0, memory_order_relaxed);
        atomic_store_explicit(&sh_write_ptr, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ushort my_bins[32];
    uint n_iters = (N + 1023u) >> 10u;
    for (uint k = 0u; k < n_iters; ++k) {
        uint j = tid + k * 1024u;
        if (j < N) {
            uint b = abs_u_to_bin10(u_in[j]);
            if (k < 32u) my_bins[k] = ushort(b);
            atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reverse prefix sum over 1024 bins (bin 1023 down to bin 0)
    uint rev_bin = 1023u - tid;
    uint h = atomic_load_explicit(&hist[rev_bin], memory_order_relaxed);
    uint p = simd_prefix_inclusive_sum(h);
    if (simd_lane == 31u) sg_sums[simd_id] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        uint s = sg_sums[simd_lane];
        sg_sums[simd_lane] = simd_prefix_exclusive_sum(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint suffix_inc = p + sg_sums[simd_id];
    uint suffix_exc = suffix_inc - h;
    if (suffix_exc < k_target && suffix_inc >= k_target) {
        sh_tau_bin = rev_bin;
        atomic_store_explicit(&sh_rem_tie, int(k_target - suffix_exc), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tau = sh_tau_bin;
    for (uint k = 0u; k < n_iters; ++k) {
        uint j = tid + k * 1024u;
        bool take = false;
        if (j < N) {
            uint b = (k < 32u) ? uint(my_bins[k]) : abs_u_to_bin10(u_in[j]);
            take = (b > tau);
            if (b == tau) {
                int rem = atomic_fetch_sub_explicit(&sh_rem_tie, 1, memory_order_relaxed);
                take = (rem > 0);
            }
        }
        uint vote = take ? 1u : 0u;
        uint sg_off = simd_prefix_exclusive_sum(vote);
        uint sg_tot = simd_sum(vote);
        uint base_w = 0u;
        if (simd_lane == 0u && sg_tot > 0u) {
            base_w = atomic_fetch_add_explicit(&sh_write_ptr, sg_tot, memory_order_relaxed);
        }
        base_w = simd_broadcast_first(base_w);
        if (take) {
            uint pos = base_w + sg_off;
            if (pos < k_target) {
                active_ids[pos] = j;
                u_act[pos] = u_in[j];
            }
        }
    }
}

// 12d. Split-K Reduction + Zero-Barrier Register FWHT-128 -> Store or Add to y_out
// Dispatch: (H / 128, 1, 1) x 32 threads
kernel void reduce_fwht128_f32(
    device const float4* y_part [[buffer(0)]],
    device float4*       y_out  [[buffer(1)]],
    constant DownPartPC& pc     [[buffer(2)]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint wgid                   [[threadgroup_position_in_grid]])
{
    uint ngrp = pc.H >> 7u;
    if (wgid >= ngrp) return;
    uint H4   = pc.H >> 2u;
    uint col4 = wgid * 32u + simd_lane;
    float4 sum = float4(0.0f);
    for (uint s = 0u; s < pc.split_k; ++s) {
        sum += y_part[s * H4 + col4];
    }
    float4 rot = fwht128_vec4(sum, simd_lane);
    if (pc.add_mode != 0u) {
        y_out[col4] += rot;
    } else {
        y_out[col4] = rot;
    }
}

// 13a. Per-128-group 4-bit odd-symmetric bit-slicer (1 SG = 128 elems, ZERO barriers, 0.40 ms/52L!)
// Dispatch: (H >> 7, 1, 1) x 32 threads
kernel void quant_x_bitslice4(
    device const float*  x        [[buffer(0)]],
    device uint4*        x_planes [[buffer(1)]],
    device float*        x_sc     [[buffer(2)]],
    constant QuantX4PC&  pc       [[buffer(3)]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint wgid                     [[threadgroup_position_in_grid]])
{
    uint base = wgid * 128u;
    if (base >= pc.H) return;
    float v0 = x[base + simd_lane];
    float v1 = x[base + 32u + simd_lane];
    float v2 = x[base + 64u + simd_lane];
    float v3 = x[base + 96u + simd_lane];

    float ss = fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3)));
    float rms = sqrt(simd_sum(ss) * (1.0f / 128.0f) + 1e-12f);
    float amax = simd_max(max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))));
    float clip = max(min(amax, pc.clip_sig * rms), 1e-8f);
    float inv_c = 8.0f / clip;

    int i0 = clamp(int(floor(v0 * inv_c + 8.0f)), 0, 15);
    int i1 = clamp(int(floor(v1 * inv_c + 8.0f)), 0, 15);
    int i2 = clamp(int(floor(v2 * inv_c + 8.0f)), 0, 15);
    int i3 = clamp(int(floor(v3 * inv_c + 8.0f)), 0, 15);

    float q0 = 2.0f * float(i0) - 15.0f;
    float q1 = 2.0f * float(i1) - 15.0f;
    float q2 = 2.0f * float(i2) - 15.0f;
    float q3 = 2.0f * float(i3) - 15.0f;
    float num = simd_sum(fma(v0, q0, fma(v1, q1, fma(v2, q2, v3 * q3))));
    float den = simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3))));

    uint u0 = uint(i0), u1 = uint(i1), u2 = uint(i2), u3 = uint(i3);
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint mask = 1u << k;
        uint b0 = uint(simd_vote::vote_t(simd_ballot((u0 & mask) != 0u)));
        uint b1 = uint(simd_vote::vote_t(simd_ballot((u1 & mask) != 0u)));
        uint b2 = uint(simd_vote::vote_t(simd_ballot((u2 & mask) != 0u)));
        uint b3 = uint(simd_vote::vote_t(simd_ballot((u3 & mask) != 0u)));
        if (simd_lane == 0u) x_planes[wgid * 4u + k] = uint4(b0, b1, b2, b3);
    }
    if (simd_lane == 0u) {
        x_sc[wgid] = (den > 0.0f) ? (4.0f * num / den) : 0.0f;
    }
}

// 13b. Zero-s_base Dual-Matrix 1-Bit hi_plane Popcount Screening (R=2, 4KB shmem unrolled -> 126.6 GB/s / 13.7 ms on M5!)
// Reads ONLY W_gate.hi_plane + W_up.hi_plane + L2-resident row_sc (ZERO s_base DRAM traffic!).
// Fast 2-pass unrolled shmem path for ngrp <= 64 (H <= 8192); clean loop fallback for larger H.
// Dispatch: ((I + 7) / 8, 1, 1) x 128 threads
kernel void gu_popcnt4_nosz_g128x(
    device const uint4* hi_g_slab [[buffer(0)]],
    device const uint4* hi_u_slab [[buffer(1)]],
    device const half*  row_sc_g  [[buffer(2)]],
    device const half*  row_sc_u  [[buffer(3)]],
    device const uint4* x_planes  [[buffer(4)]],
    device const float* x_sc      [[buffer(5)]],
    device float*       scores    [[buffer(6)]],
    constant GuHi1PC&   pc        [[buffer(7)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint wgid                     [[threadgroup_position_in_grid]])
{
    threadgroup uint4 sh_xp[256]; // 4 KB TG mem -> high occupancy on Apple M5!
    threadgroup float sh_xsc[64];

    uint ngrp = pc.ngrp;
    uint sh_n = min(ngrp, 64u);
    uint tot_p = sh_n * 4u;
    for (uint i = tid; i < tot_p; i += 128u) sh_xp[i] = x_planes[i];
    if (tid < sh_n) sh_xsc[tid] = x_sc[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (wgid * 4u + simd_id) * 2u;
    if (row0 >= pc.I) return;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, pc.I - 1u);

    device const uint4* hgb0 = hi_g_slab + pc.g_hi_off + uint64_t(r0) * uint64_t(ngrp);
    device const uint4* hub0 = hi_u_slab + pc.u_hi_off + uint64_t(r0) * uint64_t(ngrp);
    device const uint4* hgb1 = hi_g_slab + pc.g_hi_off + uint64_t(r1) * uint64_t(ngrp);
    device const uint4* hub1 = hi_u_slab + pc.u_hi_off + uint64_t(r1) * uint64_t(ngrp);

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    if (simd_lane < ngrp) {
        uint g = simd_lane;
        uint4 x0 = sh_xp[g * 4u + 0u], x1 = sh_xp[g * 4u + 1u];
        uint4 x2 = sh_xp[g * 4u + 2u], x3 = sh_xp[g * 4u + 3u];
        float xs = sh_xsc[g];
        uint4 h = hgb0[g]; uint4 p = popcount(h ^ x0) + (popcount(h ^ x1) << 1u) + (popcount(h ^ x2) << 2u) + (popcount(h ^ x3) << 3u);
        ag0 = float(960 - int((p.x + p.y) + (p.z + p.w))) * xs;
        h = hub0[g]; p = popcount(h ^ x0) + (popcount(h ^ x1) << 1u) + (popcount(h ^ x2) << 2u) + (popcount(h ^ x3) << 3u);
        au0 = float(960 - int((p.x + p.y) + (p.z + p.w))) * xs;
        h = hgb1[g]; p = popcount(h ^ x0) + (popcount(h ^ x1) << 1u) + (popcount(h ^ x2) << 2u) + (popcount(h ^ x3) << 3u);
        ag1 = float(960 - int((p.x + p.y) + (p.z + p.w))) * xs;
        h = hub1[g]; p = popcount(h ^ x0) + (popcount(h ^ x1) << 1u) + (popcount(h ^ x2) << 2u) + (popcount(h ^ x3) << 3u);
        au1 = float(960 - int((p.x + p.y) + (p.z + p.w))) * xs;
    }
    if (simd_lane + 32u < ngrp) {
        uint g = simd_lane + 32u;
        uint4 x0 = sh_xp[g * 4u + 0u], x1 = sh_xp[g * 4u + 1u];
        uint4 x2 = sh_xp[g * 4u + 2u], x3 = sh_xp[g * 4u + 3u];
        float xs = sh_xsc[g];
        uint4 h = hgb0[g]; uint4 p = popcount(h ^ x0) + (popcount(h ^ x1) << 1u) + (popcount(h ^ x2) << 2u) + (popcount(h ^ x3) << 3u);
        ag0 = fma(float(960 - int((p.x + p.y) + (p.z + p.w))), xs, ag0);
        h = hub0[g]; p = popcount(h ^ x0) + (popcount(h ^ x1) << 1u) + (popcount(h ^ x2) << 2u) + (popcount(h ^ x3) << 3u);
        au0 = fma(float(960 - int((p.x + p.y) + (p.z + p.w))), xs, au0);
        h = hgb1[g]; p = popcount(h ^ x0) + (popcount(h ^ x1) << 1u) + (popcount(h ^ x2) << 2u) + (popcount(h ^ x3) << 3u);
        ag1 = fma(float(960 - int((p.x + p.y) + (p.z + p.w))), xs, ag1);
        h = hub1[g]; p = popcount(h ^ x0) + (popcount(h ^ x1) << 1u) + (popcount(h ^ x2) << 2u) + (popcount(h ^ x3) << 3u);
        au1 = fma(float(960 - int((p.x + p.y) + (p.z + p.w))), xs, au1);
    }
    for (uint g = simd_lane + 64u; g < ngrp; g += 32u) {
        uint4 x0 = x_planes[g * 4u + 0u], x1 = x_planes[g * 4u + 1u];
        uint4 x2 = x_planes[g * 4u + 2u], x3 = x_planes[g * 4u + 3u];
        float xs = x_sc[g];
        uint4 h = hgb0[g]; uint4 p = popcount(h ^ x0) + (popcount(h ^ x1) << 1u) + (popcount(h ^ x2) << 2u) + (popcount(h ^ x3) << 3u);
        ag0 = fma(float(960 - int((p.x + p.y) + (p.z + p.w))), xs, ag0);
        h = hub0[g]; p = popcount(h ^ x0) + (popcount(h ^ x1) << 1u) + (popcount(h ^ x2) << 2u) + (popcount(h ^ x3) << 3u);
        au0 = fma(float(960 - int((p.x + p.y) + (p.z + p.w))), xs, au0);
        h = hgb1[g]; p = popcount(h ^ x0) + (popcount(h ^ x1) << 1u) + (popcount(h ^ x2) << 2u) + (popcount(h ^ x3) << 3u);
        ag1 = fma(float(960 - int((p.x + p.y) + (p.z + p.w))), xs, ag1);
        h = hub1[g]; p = popcount(h ^ x0) + (popcount(h ^ x1) << 1u) + (popcount(h ^ x2) << 2u) + (popcount(h ^ x3) << 3u);
        au1 = fma(float(960 - int((p.x + p.y) + (p.z + p.w))), xs, au1);
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    ag1 = simd_sum(ag1); au1 = simd_sum(au1);
    if (simd_lane == 0u) {
        uint sc0 = pc.row_sc_off + r0;
        float vg0 = ag0 * float(row_sc_g[sc0]);
        float vu0 = au0 * float(row_sc_u[sc0]);
        scores[r0] = fabs(eval_act_s(vg0, pc.act_mode) * vu0);
        if (row0 + 1u < pc.I) {
            uint sc1 = pc.row_sc_off + r1;
            float vg1 = ag1 * float(row_sc_g[sc1]);
            float vu1 = au1 * float(row_sc_u[sc1]);
            scores[r1] = fabs(eval_act_s(vg1, pc.act_mode) * vu1);
        }
    }
}

// 13c. Single-TG (1024t) Zero-CPU-Sync Top-K1 with Causal Moving Markov EMA Blending
// Supports both non-negative H2 scores (write_u==0) AND signed H4 |u_3b| scores (write_u!=0, writes signed u_act)!
// Dispatch: (1, 1, 1) x 1024 threads
kernel void gpu_topk_ema_1tg(
    device const float*  scores     [[buffer(0)]],
    device const float*  ema_all    [[buffer(1)]],
    device uint*         active_ids [[buffer(2)]],
    device float*        u_act      [[buffer(3)]],
    constant TopkEmaPC&  pc         [[buffer(4)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint hist[1024];
    threadgroup uint        sg_sums[32];
    threadgroup float       sg_fsum[32];
    threadgroup float       sh_inv_rms;
    threadgroup uint        sh_tau_bin;
    threadgroup atomic_int  sh_rem_tie;
    threadgroup atomic_uint sh_write_ptr;

    uint N = pc.N;
    uint k_target = min(pc.k_act, N);
    if (N == 0u || k_target == 0u) return;

    device const float* ema = ema_all + pc.ema_off;
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) {
        sh_tau_bin = 0u;
        sh_inv_rms = 1.0f;
        atomic_store_explicit(&sh_rem_tie, 0, memory_order_relaxed);
        atomic_store_explicit(&sh_write_ptr, 0u, memory_order_relaxed);
    }

    uint n_iters = (N + 1023u) >> 10u;
    if (pc.alpha > 0.0f) {
        float s2 = 0.0f;
        for (uint k = 0u; k < n_iters; ++k) {
            uint j = tid + k * 1024u;
            if (j < N) { float v = scores[j]; s2 = fma(v, v, s2); }
        }
        s2 = simd_sum(s2);
        if (simd_lane == 0u) sg_fsum[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float tot = simd_sum(sg_fsum[simd_lane]);
            if (simd_lane == 0u) sh_inv_rms = rsqrt(max(tot / float(N), 1e-12f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ir = sh_inv_rms;
    float a = pc.alpha;
    float oma = 1.0f - a;

    ushort my_bins[32];
    for (uint k = 0u; k < n_iters; ++k) {
        uint j = tid + k * 1024u;
        if (j < N) {
            float sv = fabs(scores[j]);
            float v = (a > 0.0f) ? fma(oma, sv * ir, a * ema[j]) : sv;
            uint b = abs_u_to_bin10(v);
            if (k < 32u) my_bins[k] = ushort(b);
            atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rev_bin = 1023u - tid;
    uint h = atomic_load_explicit(&hist[rev_bin], memory_order_relaxed);
    uint p = simd_prefix_inclusive_sum(h);
    if (simd_lane == 31u) sg_sums[simd_id] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        uint s = sg_sums[simd_lane];
        sg_sums[simd_lane] = simd_prefix_exclusive_sum(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint suffix_inc = p + sg_sums[simd_id];
    uint suffix_exc = suffix_inc - h;
    if (suffix_exc < k_target && suffix_inc >= k_target) {
        sh_tau_bin = rev_bin;
        atomic_store_explicit(&sh_rem_tie, int(k_target - suffix_exc), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tau = sh_tau_bin;
    for (uint k = 0u; k < n_iters; ++k) {
        uint j = tid + k * 1024u;
        bool take = false;
        if (j < N) {
            uint b;
            if (k < 32u) {
                b = uint(my_bins[k]);
            } else {
                float sv = fabs(scores[j]);
                float v = (a > 0.0f) ? fma(oma, sv * ir, a * ema[j]) : sv;
                b = abs_u_to_bin10(v);
            }
            take = (b > tau);
            if (b == tau) {
                int rem = atomic_fetch_sub_explicit(&sh_rem_tie, 1, memory_order_relaxed);
                take = (rem > 0);
            }
        }
        uint vote = take ? 1u : 0u;
        uint sg_off = simd_prefix_exclusive_sum(vote);
        uint sg_tot = simd_sum(vote);
        uint base_w = 0u;
        if (simd_lane == 0u && sg_tot > 0u) {
            base_w = atomic_fetch_add_explicit(&sh_write_ptr, sg_tot, memory_order_relaxed);
        }
        base_w = simd_broadcast_first(base_w);
        if (take) {
            uint pos = base_w + sg_off;
            if (pos < k_target) {
                active_ids[pos] = j;
                if (pc._pad != 0u) u_act[pos] = scores[j];
            }
        }
    }
}

// 13e. Fused Stage-2b Exact |h| Pruning (K1 -> K2) + Causal Moving Markov EMA Update (1-TG, 1024t)
// Dispatch: (1, 1, 1) x 1024 threads
kernel void gpu_topk_exact_h_ema_1tg(
    device const float*  h_in       [[buffer(0)]],
    device const uint*   ids_in     [[buffer(1)]],
    device float*        ema_all    [[buffer(2)]],
    device uint*         ids_out    [[buffer(3)]],
    device float*        h_out      [[buffer(4)]],
    constant ExactHEmaPC& pc        [[buffer(5)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint hist[1024];
    threadgroup uint        sg_sums[32];
    threadgroup float       sg_fsum[32];
    threadgroup float       sh_inv_rms;
    threadgroup uint        sh_tau_bin;
    threadgroup atomic_int  sh_rem_tie;
    threadgroup atomic_uint sh_write_ptr;

    uint N  = pc.N;
    uint K1 = min(pc.k1, N);
    uint K2 = min(pc.k2, K1);
    if (N == 0u || K1 == 0u) return;

    device float* ema = ema_all + pc.ema_off;
    uint k1_iters = (K1 + 1023u) >> 10u;

    if (pc.update_ema != 0u) {
        float s2 = 0.0f;
        for (uint k = 0u; k < k1_iters; ++k) {
            uint i = tid + k * 1024u;
            if (i < K1) { float v = h_in[i]; s2 = fma(v, v, s2); }
        }
        s2 = simd_sum(s2);
        if (simd_lane == 0u) sg_fsum[simd_id] = s2;
        uint n_iters = (N + 1023u) >> 10u;
        for (uint k = 0u; k < n_iters; ++k) {
            uint j = tid + k * 1024u;
            if (j < N) ema[j] *= pc.decay;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float tot = simd_sum(sg_fsum[simd_lane]);
            if (simd_lane == 0u) sh_inv_rms = rsqrt(max(tot / float(N), 1e-12f));
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        float ir = sh_inv_rms;
        float omb = 1.0f - pc.beta;
        for (uint k = 0u; k < k1_iters; ++k) {
            uint i = tid + k * 1024u;
            if (i < K1) {
                uint j = ids_in[i];
                if (j < N) ema[j] = fma(omb, ema[j], pc.beta * fabs(h_in[i]) * ir);
            }
        }
    }

    if (K2 == 0u || K2 >= K1) return;

    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) {
        sh_tau_bin = 0u;
        atomic_store_explicit(&sh_rem_tie, 0, memory_order_relaxed);
        atomic_store_explicit(&sh_write_ptr, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ushort my_bins[32];
    for (uint k = 0u; k < k1_iters; ++k) {
        uint i = tid + k * 1024u;
        if (i < K1) {
            uint b = abs_u_to_bin10(h_in[i]);
            if (k < 32u) my_bins[k] = ushort(b);
            atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rev_bin = 1023u - tid;
    uint h = atomic_load_explicit(&hist[rev_bin], memory_order_relaxed);
    uint p = simd_prefix_inclusive_sum(h);
    if (simd_lane == 31u) sg_sums[simd_id] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        uint s = sg_sums[simd_lane];
        sg_sums[simd_lane] = simd_prefix_exclusive_sum(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint suffix_inc = p + sg_sums[simd_id];
    uint suffix_exc = suffix_inc - h;
    if (suffix_exc < K2 && suffix_inc >= K2) {
        sh_tau_bin = rev_bin;
        atomic_store_explicit(&sh_rem_tie, int(K2 - suffix_exc), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tau = sh_tau_bin;
    for (uint k = 0u; k < k1_iters; ++k) {
        uint i = tid + k * 1024u;
        bool take = false;
        if (i < K1) {
            uint b = (k < 32u) ? uint(my_bins[k]) : abs_u_to_bin10(h_in[i]);
            take = (b > tau);
            if (b == tau) {
                int rem = atomic_fetch_sub_explicit(&sh_rem_tie, 1, memory_order_relaxed);
                take = (rem > 0);
            }
        }
        uint vote = take ? 1u : 0u;
        uint sg_off = simd_prefix_exclusive_sum(vote);
        uint sg_tot = simd_sum(vote);
        uint base_w = 0u;
        if (simd_lane == 0u && sg_tot > 0u) {
            base_w = atomic_fetch_add_explicit(&sh_write_ptr, sg_tot, memory_order_relaxed);
        }
        base_w = simd_broadcast_first(base_w);
        if (take) {
            uint pos = base_w + sg_off;
            if (pos < K2) {
                ids_out[pos] = ids_in[i];
                h_out[pos]   = h_in[i];
            }
        }
    }
}

// 13f. Causal Dense Prefill Moving Markov EMA Warm-Init (1-TG, 1024t)
// Dispatch: (1, 1, 1) x 1024 threads
kernel void ema_update_dense_1tg(
    device const float*  h_buf      [[buffer(0)]],
    device float*        ema_all    [[buffer(1)]],
    constant ExactHEmaPC& pc        [[buffer(2)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sg_fsum[32];
    threadgroup float sh_inv_rms;

    uint N = pc.N;
    if (N == 0u || pc.B == 0u) return;
    device float* ema = ema_all + pc.ema_off;
    uint n_iters = (N + 1023u) >> 10u;
    float omb = 1.0f - pc.beta;

    for (uint b = 0u; b < pc.B; ++b) {
        device const float* hb = h_buf + uint64_t(b) * uint64_t(N);
        float s2 = 0.0f;
        for (uint k = 0u; k < n_iters; ++k) {
            uint j = tid + k * 1024u;
            if (j < N) { float v = hb[j]; s2 = fma(v, v, s2); }
        }
        s2 = simd_sum(s2);
        if (simd_lane == 0u) sg_fsum[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float tot = simd_sum(sg_fsum[simd_lane]);
            if (simd_lane == 0u) sh_inv_rms = rsqrt(max(tot / float(N), 1e-12f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ir = sh_inv_rms;
        for (uint k = 0u; k < n_iters; ++k) {
            uint j = tid + k * 1024u;
            if (j < N) ema[j] = fma(omb, ema[j], pc.beta * fabs(hb[j]) * ir);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 14d. Batched Split-K Reduction + Zero-Barrier FWHT-128 -> Store or Add to y_out[B, H]
// Dispatch: (H / 128, B, 1) x 32 threads
kernel void reduce_fwht128_batch(
    device const float4*      y_part [[buffer(0)]],
    device float4*            y_out  [[buffer(1)]],
    constant DownBatchPartPC& pc     [[buffer(2)]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint2 wgid                       [[threadgroup_position_in_grid]])
{
    uint ngrp = pc.H >> 7u;
    uint col_grp = wgid.x;
    uint b       = wgid.y;
    if (col_grp >= ngrp || b >= pc.B) return;

    uint H4   = pc.H >> 2u;
    uint col4 = col_grp * 32u + simd_lane;
    float4 sum = float4(0.0f);
    for (uint p = 0u; p < pc.split_k; ++p) {
        sum += y_part[(uint64_t(p) * uint64_t(pc.B) + uint64_t(b)) * uint64_t(H4) + col4];
    }
    float4 rot = fwht128_vec4(sum, simd_lane);
    uint64_t out_idx = uint64_t(b) * uint64_t(H4) + col4;
    if (pc.add_mode != 0u) {
        y_out[out_idx] += rot;
    } else {
        y_out[out_idx] = rot;
    }
}

// 14e. Batched Union-Active Top-K1 on |u_in[B, I]| (1 TG x 1024 threads)
// Computes per-batch RMS, union score s_j = max_b(w_b * |u[b,j]| / rms_b) with linear decay
// w_b = 1 - 0.25 * b / max(1, B-1), 10-bit log histogram -> strictly ascending active_ids[K1]
// AND compacted u_act[b * K1 + m] = u_in[b * I + active_ids[m]]!
// Dispatch: (1, 1, 1) x 1024 threads
kernel void gpu_topk_union_u_1tg(
    device const float*   u_in       [[buffer(0)]],
    device uint*          active_ids [[buffer(1)]],
    device float*         u_act      [[buffer(2)]],
    constant TopkUnionPC& pc         [[buffer(3)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint hist[1024];
    threadgroup uint        sg_sums[32];
    threadgroup float       sg_fsum[32];
    threadgroup float       sh_w_inv_rms[16];
    threadgroup uint        sh_tau_bin;
    threadgroup uint        sh_rem_tie;
    threadgroup uint        sh_chunk_eq;
    threadgroup uint        sh_chunk_tk;

    uint N = pc.N;
    uint B = min(pc.B, 16u);
    uint k_target = min(pc.K_out, N);
    if (N == 0u || B == 0u || k_target == 0u) return;

    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) { sh_tau_bin = 0u; sh_rem_tie = 0u; }

    uint n_iters = (N + 1023u) >> 10u;
    float denom_b = float(max(1u, B - 1u));
    for (uint b = 0u; b < B; ++b) {
        device const float* ub = u_in + uint64_t(b) * uint64_t(N);
        float s2 = 0.0f;
        for (uint k = 0u; k < n_iters; ++k) {
            uint j = tid + k * 1024u;
            if (j < N) { float v = ub[j]; s2 = fma(v, v, s2); }
        }
        s2 = simd_sum(s2);
        if (simd_lane == 0u) sg_fsum[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float tot = simd_sum(sg_fsum[simd_lane]);
            if (simd_lane == 0u) {
                float inv_rms = rsqrt(max(tot / float(N), 1e-12f));
                float w_b = 1.0f - 0.25f * float(b) / denom_b;
                sh_w_inv_rms[b] = w_b * inv_rms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ushort my_bins[32];
    for (uint k = 0u; k < n_iters; ++k) {
        uint j = tid + k * 1024u;
        if (j < N) {
            float s = 0.0f;
            for (uint b = 0u; b < B; ++b) {
                s = max(s, fabs(u_in[uint64_t(b) * uint64_t(N) + j]) * sh_w_inv_rms[b]);
            }
            uint bin = abs_u_to_bin10(s);
            if (k < 32u) my_bins[k] = ushort(bin);
            atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reverse prefix sum over 1024 bins (1023 down to 0)
    uint rev_bin = 1023u - tid;
    uint h = atomic_load_explicit(&hist[rev_bin], memory_order_relaxed);
    uint p = simd_prefix_inclusive_sum(h);
    if (simd_lane == 31u) sg_sums[simd_id] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        uint s = sg_sums[simd_lane];
        sg_sums[simd_lane] = simd_prefix_exclusive_sum(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint suffix_inc = p + sg_sums[simd_id];
    uint suffix_exc = suffix_inc - h;
    if (suffix_exc < k_target && suffix_inc >= k_target) {
        sh_tau_bin = rev_bin;
        sh_rem_tie = k_target - suffix_exc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tau = sh_tau_bin;
    uint rem_tie = sh_rem_tie;
    uint chunk_base = 0u;

    // Deterministic strictly-ascending emission across 1024-element chunks (ZERO sort!)
    for (uint k = 0u; k < n_iters; ++k) {
        uint j = k * 1024u + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (j < N) {
            uint bin;
            if (k < 32u) {
                bin = uint(my_bins[k]);
            } else {
                float s = 0.0f;
                for (uint b = 0u; b < B; ++b) {
                    s = max(s, fabs(u_in[uint64_t(b) * uint64_t(N) + j]) * sh_w_inv_rms[b]);
                }
                bin = abs_u_to_bin10(s);
            }
            is_gt = (bin > tau);
            is_eq = (bin == tau);
        }

        uint eq_v = is_eq ? 1u : 0u;
        uint eq_sg_off = simd_prefix_exclusive_sum(eq_v);
        uint eq_sg_tot = simd_sum(eq_v);
        if (simd_lane == 0u) sg_sums[simd_id] = eq_sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            uint s = sg_sums[simd_lane];
            uint ex = simd_prefix_exclusive_sum(s);
            uint tot = simd_sum(s);
            sg_sums[simd_lane] = ex;
            if (simd_lane == 0u) sh_chunk_eq = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_rank = sg_sums[simd_id] + eq_sg_off;
        bool take = is_gt || (is_eq && (eq_rank < rem_tie));
        rem_tie -= min(rem_tie, sh_chunk_eq);

        uint tk_v = take ? 1u : 0u;
        uint tk_sg_off = simd_prefix_exclusive_sum(tk_v);
        uint tk_sg_tot = simd_sum(tk_v);
        if (simd_lane == 0u) sg_sums[simd_id] = tk_sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            uint s = sg_sums[simd_lane];
            uint ex = simd_prefix_exclusive_sum(s);
            uint tot = simd_sum(s);
            sg_sums[simd_lane] = ex;
            if (simd_lane == 0u) sh_chunk_tk = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (take) {
            uint pos = chunk_base + sg_sums[simd_id] + tk_sg_off;
            if (pos < k_target) {
                active_ids[pos] = j;
                for (uint b = 0u; b < B; ++b) {
                    u_act[uint64_t(b) * uint64_t(k_target) + pos] = u_in[uint64_t(b) * uint64_t(N) + j];
                }
            }
        }
        chunk_base += sh_chunk_tk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 14f. Batched Union-Active Top-K2 on |h_in[B, K1]| (1 TG x 1024 threads)
// Writes strictly ascending out_ids[K2] = in_ids[m] AND compacts h_out[b * K2 + idx] = h_in[b * K1 + m]!
// Dispatch: (1, 1, 1) x 1024 threads
kernel void gpu_topk_union_h_1tg(
    device const float*   h_in    [[buffer(0)]],
    device const uint*    in_ids  [[buffer(1)]],
    device uint*          out_ids [[buffer(2)]],
    device float*         h_out   [[buffer(3)]],
    constant TopkUnionPC& pc      [[buffer(4)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint hist[1024];
    threadgroup uint        sg_sums[32];
    threadgroup float       sg_fsum[32];
    threadgroup float       sh_w_inv_rms[16];
    threadgroup uint        sh_tau_bin;
    threadgroup uint        sh_rem_tie;
    threadgroup uint        sh_chunk_eq;
    threadgroup uint        sh_chunk_tk;

    uint K1 = pc.N;
    uint B  = min(pc.B, 16u);
    uint K2 = min(pc.K_out, K1);
    if (K1 == 0u || B == 0u || K2 == 0u) return;

    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) { sh_tau_bin = 0u; sh_rem_tie = 0u; }

    uint n_iters = (K1 + 1023u) >> 10u;
    float denom_b = float(max(1u, B - 1u));
    for (uint b = 0u; b < B; ++b) {
        device const float* hb = h_in + uint64_t(b) * uint64_t(K1);
        float s2 = 0.0f;
        for (uint k = 0u; k < n_iters; ++k) {
            uint m = tid + k * 1024u;
            if (m < K1) { float v = hb[m]; s2 = fma(v, v, s2); }
        }
        s2 = simd_sum(s2);
        if (simd_lane == 0u) sg_fsum[simd_id] = s2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float tot = simd_sum(sg_fsum[simd_lane]);
            if (simd_lane == 0u) {
                float inv_rms = rsqrt(max(tot / float(K1), 1e-12f));
                float w_b = 1.0f - 0.25f * float(b) / denom_b;
                sh_w_inv_rms[b] = w_b * inv_rms;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ushort my_bins[32];
    for (uint k = 0u; k < n_iters; ++k) {
        uint m = tid + k * 1024u;
        if (m < K1) {
            float s = 0.0f;
            for (uint b = 0u; b < B; ++b) {
                s = max(s, fabs(h_in[uint64_t(b) * uint64_t(K1) + m]) * sh_w_inv_rms[b]);
            }
            uint bin = abs_u_to_bin10(s);
            if (k < 32u) my_bins[k] = ushort(bin);
            atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rev_bin = 1023u - tid;
    uint h = atomic_load_explicit(&hist[rev_bin], memory_order_relaxed);
    uint p = simd_prefix_inclusive_sum(h);
    if (simd_lane == 31u) sg_sums[simd_id] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        uint s = sg_sums[simd_lane];
        sg_sums[simd_lane] = simd_prefix_exclusive_sum(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint suffix_inc = p + sg_sums[simd_id];
    uint suffix_exc = suffix_inc - h;
    if (suffix_exc < K2 && suffix_inc >= K2) {
        sh_tau_bin = rev_bin;
        sh_rem_tie = K2 - suffix_exc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tau = sh_tau_bin;
    uint rem_tie = sh_rem_tie;
    uint chunk_base = 0u;

    for (uint k = 0u; k < n_iters; ++k) {
        uint m = k * 1024u + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (m < K1) {
            uint bin;
            if (k < 32u) {
                bin = uint(my_bins[k]);
            } else {
                float s = 0.0f;
                for (uint b = 0u; b < B; ++b) {
                    s = max(s, fabs(h_in[uint64_t(b) * uint64_t(K1) + m]) * sh_w_inv_rms[b]);
                }
                bin = abs_u_to_bin10(s);
            }
            is_gt = (bin > tau);
            is_eq = (bin == tau);
        }

        uint eq_v = is_eq ? 1u : 0u;
        uint eq_sg_off = simd_prefix_exclusive_sum(eq_v);
        uint eq_sg_tot = simd_sum(eq_v);
        if (simd_lane == 0u) sg_sums[simd_id] = eq_sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            uint s = sg_sums[simd_lane];
            uint ex = simd_prefix_exclusive_sum(s);
            uint tot = simd_sum(s);
            sg_sums[simd_lane] = ex;
            if (simd_lane == 0u) sh_chunk_eq = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_rank = sg_sums[simd_id] + eq_sg_off;
        bool take = is_gt || (is_eq && (eq_rank < rem_tie));
        rem_tie -= min(rem_tie, sh_chunk_eq);

        uint tk_v = take ? 1u : 0u;
        uint tk_sg_off = simd_prefix_exclusive_sum(tk_v);
        uint tk_sg_tot = simd_sum(tk_v);
        if (simd_lane == 0u) sg_sums[simd_id] = tk_sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            uint s = sg_sums[simd_lane];
            uint ex = simd_prefix_exclusive_sum(s);
            uint tot = simd_sum(s);
            sg_sums[simd_lane] = ex;
            if (simd_lane == 0u) sh_chunk_tk = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (take) {
            uint pos = chunk_base + sg_sums[simd_id] + tk_sg_off;
            if (pos < K2) {
                out_ids[pos] = in_ids[m];
                for (uint b = 0u; b < B; ++b) {
                    h_out[uint64_t(b) * uint64_t(K2) + pos] = h_in[uint64_t(b) * uint64_t(K1) + m];
                }
            }
        }
        chunk_base += sh_chunk_tk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

)MSL";

} // namespace orochi_metal
