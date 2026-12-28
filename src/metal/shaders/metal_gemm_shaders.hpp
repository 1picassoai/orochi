#pragma once
// metal_gemm_shaders.hpp — Q4_G64, S3_G128 (SoA), S2_G128 GEMV/GEMM (B=1, B=2..16, B=64 Prefill),
// Sparse Gate/GU/Down, Split-K Down-Projection & Single-Pass Batched LM Head Kernels.

namespace orochi_metal {

static constexpr const char* OROCHI_MSL_GEMM = R"MSL(
// ============================================================================
// Quantized GEMV, Metal 4 Neural Accelerator / Metal 3 GEMM, Sparse/Split-K & LM Head Kernels
// ============================================================================
kernel void gemv_q4_g64(
    device const uint*   w_q   [[buffer(0)]],
    device const half*   w_s   [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant MatPC&      pc    [[buffer(4)]],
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

    uint nu2 = pc.K >> 4u; // 16-weight uint2s per row
    uint ns  = pc.K >> 6u; // 64-weight scale groups per row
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

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint u = simd_lane; u < nu2; u += 32u) {
        uint u4 = u * 4u;
        half4 x0 = half4(x_v4[u4 + 0u]);
        half4 x1 = half4(x_v4[u4 + 1u]);
        half4 x2 = half4(x_v4[u4 + 2u]);
        half4 x3 = half4(x_v4[u4 + 3u]);
        uint g = u >> 2u;

        a0 = fma(dot_q4_16(q0[u], x0, x1, x2, x3), float(s0[g]), a0);
        a1 = fma(dot_q4_16(q1[u], x0, x1, x2, x3), float(s1[g]), a1);
        a2 = fma(dot_q4_16(q2[u], x0, x1, x2, x3), float(s2[g]), a2);
        a3 = fma(dot_q4_16(q3[u], x0, x1, x2, x3), float(s3[g]), a3);
    }
    a0 = simd_sum(a0) * pc.scale_out;
    a1 = simd_sum(a1) * pc.scale_out;
    a2 = simd_sum(a2) * pc.scale_out;
    a3 = simd_sum(a3) * pc.scale_out;
    if (simd_lane == 0u) {
        uint o0 = pc.y_row_off + row0;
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

// Batched Q4_G64 GEMM (B=2..16): Metal 4 matmul2d (64 rows/TG, 128t) + Metal 3 simdgroup_half8x8 fallback (32 rows/TG, 128t)
kernel void gemm_q4_g64(
    device const uint*   w_q   [[buffer(0)]],
    device const half*   w_s   [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant MatPC&      pc    [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
#if __METAL_VERSION__ >= 400
    (void)simd_lane; (void)simd_id;
    uint row_base = wgid * 64u;
    if (row_base >= pc.M || pc.K == 0u) return;

    alignas(16) threadgroup half sh_w[64][64];
    alignas(16) threadgroup half sh_x[16][64];

    uint load_b  = tid >> 4u; // 0..7
    uint load_k4 = tid & 15u; // 0..15
    uint ngrp = pc.K >> 6u;   // 64-weight groups
    uint nu4  = pc.K >> 5u;   // 32-weight uint4s per row
    uint xs   = pc.x_stride >> 2u;

    uint r_loc  = tid >> 1u; // 0..63
    uint c_half = tid & 1u;  // 0..1 (32 weights per thread)
    uint safe_row = min(row_base + r_loc, pc.M - 1u);

    device const uint4* q_r = (device const uint4*)(w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(nu4);
    device const half*  s_r = w_s + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);
    threadgroup half4* wp = (threadgroup half4*)(&sh_w[r_loc][c_half * 32u]);

    if (FC_B <= 8u) {
        if (FC_B < 8u && load_b >= FC_B) {
            *(threadgroup half4*)(&sh_x[load_b][load_k4 * 4u]) = half4(0.0h);
        }
        constexpr auto desc = matmul2d_descriptor(8, 64, 64, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto X_t = tensor<threadgroup half, extents<int32_t, 64, 8>, tensor_inline>(&sh_x[0][0], extents<int32_t, 64, 8>());
        auto W_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&sh_w[0][0], extents<int32_t, 64, 64>());
        auto cT = op.get_destination_cooperative_tensor<decltype(X_t), decltype(W_t), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        for (uint g = 0u; g < ngrp; ++g) {
            if (load_b < FC_B) {
                *(threadgroup half4*)(&sh_x[load_b][load_k4 * 4u]) = half4(x_v4[load_b * xs + g * 16u + load_k4]);
            }
            half4 sc4 = half4(s_r[g]);
            uint4 w4 = q_r[g * 2u + c_half];
            wp[0] = unpack4_q4(w4.x) * sc4;
            wp[1] = unpack4_q4(w4.x >> 16u) * sc4;
            wp[2] = unpack4_q4(w4.y) * sc4;
            wp[3] = unpack4_q4(w4.y >> 16u) * sc4;
            wp[4] = unpack4_q4(w4.z) * sc4;
            wp[5] = unpack4_q4(w4.z >> 16u) * sc4;
            wp[6] = unpack4_q4(w4.w) * sc4;
            wp[7] = unpack4_q4(w4.w >> 16u) * sc4;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(X_t, W_t, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint ys = pc.y_stride;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint m = uint(idx[0]);
                uint b = uint(idx[1]);
                uint row_g = row_base + m;
                if (b < FC_B && row_g < pc.M) {
                    float v = cT[i] * pc.scale_out;
                    uint o = b * ys + pc.y_row_off + row_g;
                    if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
                }
            }
        }
    } else {
        if (FC_B < 16u && (load_b + 8u) >= FC_B) {
            *(threadgroup half4*)(&sh_x[load_b + 8u][load_k4 * 4u]) = half4(0.0h);
        }
        constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto X_t = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>(&sh_x[0][0], extents<int32_t, 64, 16>());
        auto W_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&sh_w[0][0], extents<int32_t, 64, 64>());
        auto cT = op.get_destination_cooperative_tensor<decltype(X_t), decltype(W_t), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        for (uint g = 0u; g < ngrp; ++g) {
            *(threadgroup half4*)(&sh_x[load_b][load_k4 * 4u]) = half4(x_v4[load_b * xs + g * 16u + load_k4]);
            if ((load_b + 8u) < FC_B) {
                *(threadgroup half4*)(&sh_x[load_b + 8u][load_k4 * 4u]) = half4(x_v4[(load_b + 8u) * xs + g * 16u + load_k4]);
            }
            half4 sc4 = half4(s_r[g]);
            uint4 w4 = q_r[g * 2u + c_half];
            wp[0] = unpack4_q4(w4.x) * sc4;
            wp[1] = unpack4_q4(w4.x >> 16u) * sc4;
            wp[2] = unpack4_q4(w4.y) * sc4;
            wp[3] = unpack4_q4(w4.y >> 16u) * sc4;
            wp[4] = unpack4_q4(w4.z) * sc4;
            wp[5] = unpack4_q4(w4.z >> 16u) * sc4;
            wp[6] = unpack4_q4(w4.w) * sc4;
            wp[7] = unpack4_q4(w4.w >> 16u) * sc4;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(X_t, W_t, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint ys = pc.y_stride;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint m = uint(idx[0]);
                uint b = uint(idx[1]);
                uint row_g = row_base + m;
                if (b < FC_B && row_g < pc.M) {
                    float v = cT[i] * pc.scale_out;
                    uint o = b * ys + pc.y_row_off + row_g;
                    if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
                }
            }
        }
    }
#else
    uint row_base = wgid * 32u;
    if (row_base >= pc.M || pc.K == 0u) return;

    alignas(16) threadgroup half  sh_x[2][16][72];
    alignas(16) threadgroup half  sh_w[4][8][72];
    alignas(16) threadgroup float sh_tmp[4][8][8];

    if (tid < 64u) {
        uint pad_end = (FC_B > 8u) ? 16u : 8u;
        for (uint b = FC_B; b < pad_end; ++b) {
            sh_x[0][b][tid] = 0.0h;
            sh_x[1][b][tid] = 0.0h;
        }
    }

    uint ngrp = pc.K >> 6u; // 64-weight groups
    uint nu2  = pc.K >> 4u; // 16-weight uint2s per row
    uint xs   = pc.x_stride >> 2u;

    uint r   = simd_lane >> 2u; // 0..7
    uint q16 = simd_lane & 3u;  // 0..3
    uint row_g = row_base + simd_id * 8u + r;
    bool row_ok = (row_g < pc.M);
    uint safe_row = min(row_g, pc.M - 1u);

    device const uint2* q_r = (device const uint2*)(w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(nu2);
    device const half*  s_r = w_s + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);

    uint load_b  = tid >> 4u; // 0..7
    uint load_k4 = tid & 15u; // 0..15

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint g = 0u; g < ngrp; ++g) {
        uint buf = g & 1u;
        if (load_b < FC_B) {
            *(threadgroup half4*)(&sh_x[buf][load_b][load_k4 * 4u]) = half4(x_v4[load_b * xs + g * 16u + load_k4]);
        }
        if (FC_B > 8u && (load_b + 8u) < FC_B) {
            *(threadgroup half4*)(&sh_x[buf][load_b + 8u][load_k4 * 4u]) = half4(x_v4[(load_b + 8u) * xs + g * 16u + load_k4]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Unpack 8 rows x 64 weights ONCE for all B=2..16 tokens!
        uint2 w2 = q_r[g * 4u + q16];
        threadgroup half4* wp = (threadgroup half4*)(&sh_w[simd_id][r][q16 * 16u]);
        wp[0] = unpack4_q4(w2.x);
        wp[1] = unpack4_q4(w2.x >> 16u);
        wp[2] = unpack4_q4(w2.y);
        wp[3] = unpack4_q4(w2.y >> 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float sc = float(s_r[g]);
        {
            simdgroup_float8x8 g_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 wm, xm;
                simdgroup_load(wm, &sh_w[simd_id][0][ks], 72u);
                simdgroup_load(xm, &sh_x[buf][0][ks], 72u, ulong2(0), true);
                simdgroup_multiply_accumulate(g_acc, wm, xm, g_acc);
            }
            simdgroup_store(g_acc, &sh_tmp[simd_id][0][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc0 = fma(sh_tmp[simd_id][r][q16], sc, acc0);
            if (FC_B > 4u) acc1 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, acc1);
        }
        if (FC_B > 8u) {
            simdgroup_float8x8 g_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 wm, xm;
                simdgroup_load(wm, &sh_w[simd_id][0][ks], 72u);
                simdgroup_load(xm, &sh_x[buf][8][ks], 72u, ulong2(0), true);
                simdgroup_multiply_accumulate(g_acc, wm, xm, g_acc);
            }
            simdgroup_store(g_acc, &sh_tmp[simd_id][0][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc2 = fma(sh_tmp[simd_id][r][q16], sc, acc2);
            if (FC_B > 12u) acc3 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, acc3);
        }
    }

    if (row_ok) {
        uint ys = pc.y_stride;
        uint yr = pc.y_row_off + row_g;
        if (q16 < FC_B) {
            float v = acc0 * pc.scale_out;
            uint o = q16 * ys + yr;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
        if (FC_B > 4u && (q16 + 4u) < FC_B) {
            float v = acc1 * pc.scale_out;
            uint o = (q16 + 4u) * ys + yr;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
        if (FC_B > 8u && (q16 + 8u) < FC_B) {
            float v = acc2 * pc.scale_out;
            uint o = (q16 + 8u) * ys + yr;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
        if (FC_B > 12u && (q16 + 12u) < FC_B) {
            float v = acc3 * pc.scale_out;
            uint o = (q16 + 12u) * ys + yr;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
    }
#endif
}

kernel void gemv_q4_g64_gu(
    device const uint*   g_q   [[buffer(0)]],
    device const half*   g_s   [[buffer(1)]],
    device const uint*   u_q   [[buffer(2)]],
    device const half*   u_s   [[buffer(3)]],
    device const float4* x_v4  [[buffer(4)]],
    device float*        h_out [[buffer(5)]],
    constant HotGuPC&    pc    [[buffer(6)]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
    uint r = wgid * 4u + simd_id;
    if (r >= pc.M || pc.K == 0u) return;
    uint nu2 = pc.K >> 4u;
    uint ns  = pc.K >> 6u;
    device const uint2* qg = (device const uint2*)(g_q + (pc.g_q_off << 2u)) + uint64_t(r) * uint64_t(nu2);
    device const half*  sg = g_s + pc.g_s_off + uint64_t(r) * uint64_t(ns);
    device const uint2* qu = (device const uint2*)(u_q + (pc.u_q_off << 2u)) + uint64_t(r) * uint64_t(nu2);
    device const half*  su = u_s + pc.u_s_off + uint64_t(r) * uint64_t(ns);

    float ag = 0.0f, au = 0.0f;
    for (uint u = simd_lane; u < nu2; u += 32u) {
        uint u4 = u * 4u;
        half4 x0 = half4(x_v4[u4 + 0u]);
        half4 x1 = half4(x_v4[u4 + 1u]);
        half4 x2 = half4(x_v4[u4 + 2u]);
        half4 x3 = half4(x_v4[u4 + 3u]);
        uint g = u >> 2u;
        ag = fma(dot_q4_16(qg[u], x0, x1, x2, x3), float(sg[g]), ag);
        au = fma(dot_q4_16(qu[u], x0, x1, x2, x3), float(su[g]), au);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (simd_lane == 0u) {
        h_out[r] = eval_act_s(ag, pc.act_mode) * au;
    }
}

// ============================================================================
// 5. Coalesced Split-Plane SoA S3_G128 (3.25 bpw Strictly 3-bit OLS FWHT-128!)
//   lo plane at q_off  : [M, K/16] uints = [M, K/32] uint2s = [M, K/64] uint4s
//   hi plane at hi_off : [M, K/32] uints = [M, K/64] uint2s
//   sz plane at s_off  : [M, K/128] half2(scale, zero)
// ============================================================================
kernel void gemv_s3_g128(
    device const uint*   w_q   [[buffer(0)]],
    device const half2*  w_sz  [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant MatPC&      pc    [[buffer(4)]],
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

    uint nc   = pc.K >> 5u; // 32-weight chunks per row (K/32)
    uint ngrp = pc.K >> 7u; // 128-weight groups per row (K/128)
    device const uint2* lo_base = (device const uint2*)(w_q + (pc.q_off << 2u));
    device const uint*  hi_base = w_q + (pc.hi_off << 2u);
    device const half2* s_base  = w_sz + pc.s_off;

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
        half4 x0, x1, x2, x3, x4, x5, x6, x7;
        float sx;
        {
            float4 f0 = x_v4[c8 + 0u], f1 = x_v4[c8 + 1u], f2 = x_v4[c8 + 2u], f3 = x_v4[c8 + 3u];
            x0 = half4(f0); x1 = half4(f1); x2 = half4(f2); x3 = half4(f3);
            float4 fs = (f0 + f1) + (f2 + f3);
            f0 = x_v4[c8 + 4u]; f1 = x_v4[c8 + 5u]; f2 = x_v4[c8 + 6u]; f3 = x_v4[c8 + 7u];
            x4 = half4(f0); x5 = half4(f1); x6 = half4(f2); x7 = half4(f3);
            fs += (f0 + f1) + (f2 + f3);
            sx = (fs.x + fs.y) + (fs.z + fs.w);
        }
        uint grp = c >> 2u;

        { uint2 lo = lo_base[o0 + c]; uint hi = hi_base[o0 + c]; half2 sz = s_base[s0 + grp]; float sc = float(sz.x);
          float d = dot_s3_16(lo.x, hi, x0, x1, x2, x3) + dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7);
          a0 = fma(d, sc, fma(sx, fma(4.0f, sc, float(sz.y)), a0)); }
        { uint2 lo = lo_base[o1 + c]; uint hi = hi_base[o1 + c]; half2 sz = s_base[s1 + grp]; float sc = float(sz.x);
          float d = dot_s3_16(lo.x, hi, x0, x1, x2, x3) + dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7);
          a1 = fma(d, sc, fma(sx, fma(4.0f, sc, float(sz.y)), a1)); }
        { uint2 lo = lo_base[o2 + c]; uint hi = hi_base[o2 + c]; half2 sz = s_base[s2 + grp]; float sc = float(sz.x);
          float d = dot_s3_16(lo.x, hi, x0, x1, x2, x3) + dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7);
          a2 = fma(d, sc, fma(sx, fma(4.0f, sc, float(sz.y)), a2)); }
        { uint2 lo = lo_base[o3 + c]; uint hi = hi_base[o3 + c]; half2 sz = s_base[s3 + grp]; float sc = float(sz.x);
          float d = dot_s3_16(lo.x, hi, x0, x1, x2, x3) + dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7);
          a3 = fma(d, sc, fma(sx, fma(4.0f, sc, float(sz.y)), a3)); }
    }
    a0 = simd_sum(a0) * pc.scale_out;
    a1 = simd_sum(a1) * pc.scale_out;
    a2 = simd_sum(a2) * pc.scale_out;
    a3 = simd_sum(a3) * pc.scale_out;
    if (simd_lane == 0u) {
        uint o0y = pc.y_row_off + row0;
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

// Batched SoA S3_G128 GEMM (B=2..16): Metal 4 matmul2d (64 rows/TG, 256t double-buffered) + Metal 3 fallback (32 rows/TG, 128t)
kernel void gemm_s3_g128(
    device const uint*   w_q   [[buffer(0)]],
    device const half2*  w_sz  [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant MatPC&      pc    [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
#if __METAL_VERSION__ >= 400
    (void)simd_lane; (void)simd_id;
    uint row_base = wgid * 64u;
    uint ngrp = pc.K >> 7u;
    if (row_base >= pc.M || ngrp == 0u) return;

    alignas(16) threadgroup half sh_w[2][64][64];
    alignas(16) threadgroup half sh_x[2][16][64];

    uint load_b  = tid >> 4u; // 0..15 (256 threads load all 16 batch rows x 64 elems in 1 coalesced float4/thread!)
    uint load_k4 = tid & 15u; // 0..15
    uint xs      = pc.x_stride >> 2u;

    uint r_loc = tid >> 2u; // 0..63
    uint q4    = tid & 3u;  // 0..3
    uint safe_row = min(row_base + r_loc, pc.M - 1u);
    device const half2* sz_r = w_sz + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);

    // Unified M5-optimal BM=16, 64x64 ping-pong path (1 barrier per 64-K, 4 lanes/row coalesced, <1.0 ms for B=2..16!)
    uint n16 = pc.K >> 4u;
    device const uint*   lo_r = (w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const ushort* hi_r = (device const ushort*)(w_q + (pc.hi_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    threadgroup half4* wp0 = (threadgroup half4*)(&sh_w[0][r_loc][q4 * 16u]);
    threadgroup half4* wp1 = (threadgroup half4*)(&sh_w[1][r_loc][q4 * 16u]);

    if (FC_B < 16u && load_b >= FC_B) {
        *(threadgroup half4*)(&sh_x[0][load_b][load_k4 * 4u]) = half4(0.0h);
        *(threadgroup half4*)(&sh_x[1][load_b][load_k4 * 4u]) = half4(0.0h);
    }
    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto X0 = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>(&sh_x[0][0][0], extents<int32_t, 64, 16>());
    auto X1 = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>(&sh_x[1][0][0], extents<int32_t, 64, 16>());
    auto W0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&sh_w[0][0][0], extents<int32_t, 64, 64>());
    auto W1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&sh_w[1][0][0], extents<int32_t, 64, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(X0), decltype(W0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    half2 sz  = sz_r[0];
    uint  lo0 = lo_r[q4];
    uint  hi0 = uint(hi_r[q4]);
    half4 x0  = (load_b < FC_B) ? half4(x_v4[load_b * xs + load_k4]) : half4(0.0h);

    for (uint g = 0u; g < ngrp; ++g) {
        half4 sc4 = half4(sz.x);
        half4 zc4 = half4(sz.y);

        // Half 0 (k = 0..63) -> buf 0
        if (load_b < FC_B) {
            *(threadgroup half4*)(&sh_x[0][load_b][load_k4 * 4u]) = x0;
        }
        wp0[0] = fma(unpack4_s3_raw(lo0,        hi0       ), sc4, zc4);
        wp0[1] = fma(unpack4_s3_raw(lo0 >>  8u, hi0 >>  4u), sc4, zc4);
        wp0[2] = fma(unpack4_s3_raw(lo0 >> 16u, hi0 >>  8u), sc4, zc4);
        wp0[3] = fma(unpack4_s3_raw(lo0 >> 24u, hi0 >> 12u), sc4, zc4);

        // Prefetch Half 1 global loads before Neural Accelerator matmul
        uint  lo1 = lo_r[g * 8u + 4u + q4];
        uint  hi1 = uint(hi_r[g * 8u + 4u + q4]);
        half4 x1  = (load_b < FC_B) ? half4(x_v4[load_b * xs + g * 32u + 16u + load_k4]) : half4(0.0h);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(X0, W0, cT);

        // Half 1 (k = 64..127) -> buf 1
        if (load_b < FC_B) {
            *(threadgroup half4*)(&sh_x[1][load_b][load_k4 * 4u]) = x1;
        }
        wp1[0] = fma(unpack4_s3_raw(lo1,        hi1       ), sc4, zc4);
        wp1[1] = fma(unpack4_s3_raw(lo1 >>  8u, hi1 >>  4u), sc4, zc4);
        wp1[2] = fma(unpack4_s3_raw(lo1 >> 16u, hi1 >>  8u), sc4, zc4);
        wp1[3] = fma(unpack4_s3_raw(lo1 >> 24u, hi1 >> 12u), sc4, zc4);

        // Prefetch next group's Half 0 before Neural Accelerator matmul
        if (g + 1u < ngrp) {
            uint g1 = g + 1u;
            sz  = sz_r[g1];
            lo0 = lo_r[g1 * 8u + q4];
            hi0 = uint(hi_r[g1 * 8u + q4]);
            if (load_b < FC_B) x0 = half4(x_v4[load_b * xs + g1 * 32u + load_k4]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(X1, W1, cT);
    }

    uint ys = pc.y_stride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint m = uint(idx[0]);
            uint b = uint(idx[1]);
            uint row_g = row_base + m;
            if (b < FC_B && row_g < pc.M) {
                float v = cT[i] * pc.scale_out;
                uint o = b * ys + pc.y_row_off + row_g;
                if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
            }
        }
    }
#else
    uint row_base = wgid * 32u;
    if (row_base >= pc.M || pc.K == 0u) return;

    alignas(16) threadgroup half  sh_x[2][16][136];
    alignas(16) threadgroup half  sh_w[4][8][72];
    alignas(16) threadgroup float sh_tmp[4][8][8];
    threadgroup float             sh_sx[2][16];

    {
        uint pad_end = (FC_B > 8u) ? 16u : 8u;
        for (uint b = FC_B; b < pad_end; ++b) {
            sh_x[0][b][tid] = 0.0h;
            sh_x[1][b][tid] = 0.0h;
        }
        if (tid < 16u) { sh_sx[0][tid] = 0.0f; sh_sx[1][tid] = 0.0f; }
    }

    uint ngrp = pc.K >> 7u;
    uint n16  = pc.K >> 4u;
    uint xs   = pc.x_stride >> 2u;

    uint r   = simd_lane >> 2u;
    uint q16 = simd_lane & 3u;
    uint row_g = row_base + simd_id * 8u + r;
    bool row_ok = (row_g < pc.M);
    uint safe_row = min(row_g, pc.M - 1u);

    device const uint*   lo_r = (w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const ushort* hi_r = (device const ushort*)(w_q + (pc.hi_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const half2*  sz_r = w_sz + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint g = 0u; g < ngrp; ++g) {
        uint buf = g & 1u;
        for (uint b = simd_id; b < FC_B; b += 4u) {
            float4 f = x_v4[b * xs + g * 32u + simd_lane];
            *(threadgroup half4*)(&sh_x[buf][b][simd_lane * 4u]) = half4(f);
            float sx = simd_sum((f.x + f.y) + (f.z + f.w));
            if (simd_lane == 0u) sh_sx[buf][b] = sx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 g_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        // Half 0 (k = 0..63)
        {
            uint idx = g * 8u + q16;
            uint lo_u = lo_r[idx];
            uint hi_u = uint(hi_r[idx]);
            threadgroup half4* wp = (threadgroup half4*)(&sh_w[simd_id][r][q16 * 16u]);
            wp[0] = unpack4_s3(lo_u,        hi_u);
            wp[1] = unpack4_s3(lo_u >>  8u, hi_u >>  4u);
            wp[2] = unpack4_s3(lo_u >> 16u, hi_u >>  8u);
            wp[3] = unpack4_s3(lo_u >> 24u, hi_u >> 12u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 wm, xm;
            simdgroup_load(wm, &sh_w[simd_id][0][ks], 72u);
            simdgroup_load(xm, &sh_x[buf][0][ks], 136u, ulong2(0), true);
            simdgroup_multiply_accumulate(g_acc0, wm, xm, g_acc0);
            if (FC_B > 8u) {
                simdgroup_load(xm, &sh_x[buf][8][ks], 136u, ulong2(0), true);
                simdgroup_multiply_accumulate(g_acc1, wm, xm, g_acc1);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Half 1 (k = 64..127)
        {
            uint idx = g * 8u + 4u + q16;
            uint lo_u = lo_r[idx];
            uint hi_u = uint(hi_r[idx]);
            threadgroup half4* wp = (threadgroup half4*)(&sh_w[simd_id][r][q16 * 16u]);
            wp[0] = unpack4_s3(lo_u,        hi_u);
            wp[1] = unpack4_s3(lo_u >>  8u, hi_u >>  4u);
            wp[2] = unpack4_s3(lo_u >> 16u, hi_u >>  8u);
            wp[3] = unpack4_s3(lo_u >> 24u, hi_u >> 12u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 wm, xm;
            simdgroup_load(wm, &sh_w[simd_id][0][ks], 72u);
            simdgroup_load(xm, &sh_x[buf][0][64u + ks], 136u, ulong2(0), true);
            simdgroup_multiply_accumulate(g_acc0, wm, xm, g_acc0);
            if (FC_B > 8u) {
                simdgroup_load(xm, &sh_x[buf][8][64u + ks], 136u, ulong2(0), true);
                simdgroup_multiply_accumulate(g_acc1, wm, xm, g_acc1);
            }
        }

        half2 sz = sz_r[g];
        float sc = float(sz.x);
        float zc = fma(4.0f, sc, float(sz.y));

        simdgroup_store(g_acc0, &sh_tmp[simd_id][0][0], 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        acc0 = fma(sh_tmp[simd_id][r][q16], sc, fma(sh_sx[buf][q16], zc, acc0));
        if (FC_B > 4u) acc1 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, fma(sh_sx[buf][q16 + 4u], zc, acc1));

        if (FC_B > 8u) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(g_acc1, &sh_tmp[simd_id][0][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc2 = fma(sh_tmp[simd_id][r][q16], sc, fma(sh_sx[buf][q16 + 8u], zc, acc2));
            if (FC_B > 12u) acc3 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, fma(sh_sx[buf][q16 + 12u], zc, acc3));
        }
    }

    if (row_ok) {
        uint ys = pc.y_stride;
        uint yr = pc.y_row_off + row_g;
        if (q16 < FC_B) {
            float v = acc0 * pc.scale_out;
            uint o = q16 * ys + yr;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
        if (FC_B > 4u && (q16 + 4u) < FC_B) {
            float v = acc1 * pc.scale_out;
            uint o = (q16 + 4u) * ys + yr;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
        if (FC_B > 8u && (q16 + 8u) < FC_B) {
            float v = acc2 * pc.scale_out;
            uint o = (q16 + 8u) * ys + yr;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
        if (FC_B > 12u && (q16 + 12u) < FC_B) {
            float v = acc3 * pc.scale_out;
            uint o = (q16 + 12u) * ys + yr;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
    }
#endif
}

// 14a. Fast S3_G128 Batched GEMM (B=2..16): Metal 4 64 rows/TG, 256t (BM=16 ping-pong); Fallback 32 rows/TG, 128t
kernel void gemm_s3_g128_fast(
    device const uint*   w_q   [[buffer(0)]],
    device const half2*  w_sz  [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant MatPC&      pc    [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
#if __METAL_VERSION__ >= 400
    (void)simd_lane; (void)simd_id;
    uint row_base = wgid * 64u;
    uint ngrp = pc.K >> 7u;
    if (row_base >= pc.M || ngrp == 0u) return;

    alignas(16) threadgroup half sh_w[2][64][64];
    alignas(16) threadgroup half sh_x[2][16][64];

    uint load_b  = tid >> 4u;
    uint load_k4 = tid & 15u;
    uint xs      = pc.x_stride >> 2u;

    uint r_loc = tid >> 2u;
    uint q4    = tid & 3u;
    uint safe_row = min(row_base + r_loc, pc.M - 1u);
    uint n16 = pc.K >> 4u;

    device const uint*   lo_r = (w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const ushort* hi_r = (device const ushort*)(w_q + (pc.hi_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const half2*  sz_r = w_sz + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);
    threadgroup half4* wp0 = (threadgroup half4*)(&sh_w[0][r_loc][q4 * 16u]);
    threadgroup half4* wp1 = (threadgroup half4*)(&sh_w[1][r_loc][q4 * 16u]);

    if (FC_B < 16u && load_b >= FC_B) {
        *(threadgroup half4*)(&sh_x[0][load_b][load_k4 * 4u]) = half4(0.0h);
        *(threadgroup half4*)(&sh_x[1][load_b][load_k4 * 4u]) = half4(0.0h);
    }
    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto X0 = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>(&sh_x[0][0][0], extents<int32_t, 64, 16>());
    auto X1 = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>(&sh_x[1][0][0], extents<int32_t, 64, 16>());
    auto W0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&sh_w[0][0][0], extents<int32_t, 64, 64>());
    auto W1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&sh_w[1][0][0], extents<int32_t, 64, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(X0), decltype(W0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    half2 sz  = sz_r[0];
    uint  lo0 = lo_r[q4];
    uint  hi0 = uint(hi_r[q4]);
    half4 x0  = (load_b < FC_B) ? half4(x_v4[load_b * xs + load_k4]) : half4(0.0h);

    for (uint g = 0u; g < ngrp; ++g) {
        half4 sc4 = half4(sz.x);
        half4 zc4 = half4(sz.y);

        if (load_b < FC_B) *(threadgroup half4*)(&sh_x[0][load_b][load_k4 * 4u]) = x0;
        wp0[0] = fma(unpack4_s3_raw(lo0,        hi0       ), sc4, zc4);
        wp0[1] = fma(unpack4_s3_raw(lo0 >>  8u, hi0 >>  4u), sc4, zc4);
        wp0[2] = fma(unpack4_s3_raw(lo0 >> 16u, hi0 >>  8u), sc4, zc4);
        wp0[3] = fma(unpack4_s3_raw(lo0 >> 24u, hi0 >> 12u), sc4, zc4);

        uint  lo1 = lo_r[g * 8u + 4u + q4];
        uint  hi1 = uint(hi_r[g * 8u + 4u + q4]);
        half4 x1  = (load_b < FC_B) ? half4(x_v4[load_b * xs + g * 32u + 16u + load_k4]) : half4(0.0h);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(X0, W0, cT);

        if (load_b < FC_B) *(threadgroup half4*)(&sh_x[1][load_b][load_k4 * 4u]) = x1;
        wp1[0] = fma(unpack4_s3_raw(lo1,        hi1       ), sc4, zc4);
        wp1[1] = fma(unpack4_s3_raw(lo1 >>  8u, hi1 >>  4u), sc4, zc4);
        wp1[2] = fma(unpack4_s3_raw(lo1 >> 16u, hi1 >>  8u), sc4, zc4);
        wp1[3] = fma(unpack4_s3_raw(lo1 >> 24u, hi1 >> 12u), sc4, zc4);

        if (g + 1u < ngrp) {
            uint g1 = g + 1u;
            sz  = sz_r[g1];
            lo0 = lo_r[g1 * 8u + q4];
            hi0 = uint(hi_r[g1 * 8u + q4]);
            if (load_b < FC_B) x0 = half4(x_v4[load_b * xs + g1 * 32u + load_k4]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(X1, W1, cT);
    }

    uint ys = pc.y_stride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint m = uint(idx[0]);
            uint b = uint(idx[1]);
            uint row_g = row_base + m;
            if (b < FC_B && row_g < pc.M) {
                float v = cT[i] * pc.scale_out;
                uint o = b * ys + pc.y_row_off + row_g;
                if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
            }
        }
    }
#else
    uint row_base = wgid * 32u;
    if (row_base >= pc.M || pc.K == 0u) return;

    alignas(16) threadgroup half  sh_x[2][16][136];
    alignas(16) threadgroup half  sh_w[4][8][72];
    alignas(16) threadgroup float sh_tmp[4][8][8];
    threadgroup float             sh_sx[2][16];

    {
        uint pad_end = (FC_B > 8u) ? 16u : 8u;
        for (uint b = FC_B; b < pad_end; ++b) { sh_x[0][b][tid] = 0.0h; sh_x[1][b][tid] = 0.0h; }
        if (tid < 16u) { sh_sx[0][tid] = 0.0f; sh_sx[1][tid] = 0.0f; }
    }

    uint ngrp = pc.K >> 7u;
    uint n16  = pc.K >> 4u;
    uint xs   = pc.x_stride >> 2u;
    uint r    = simd_lane >> 2u;
    uint q16  = simd_lane & 3u;
    uint row_g = row_base + simd_id * 8u + r;
    bool row_ok = (row_g < pc.M);
    uint safe_row = min(row_g, pc.M - 1u);

    device const uint*   lo_r = (w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const ushort* hi_r = (device const ushort*)(w_q + (pc.hi_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const half2*  sz_r = w_sz + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g = 0u; g < ngrp; ++g) {
        uint buf = g & 1u;
        for (uint b = simd_id; b < FC_B; b += 4u) {
            float4 f = x_v4[b * xs + g * 32u + simd_lane];
            *(threadgroup half4*)(&sh_x[buf][b][simd_lane * 4u]) = half4(f);
            float sx = simd_sum((f.x + f.y) + (f.z + f.w));
            if (simd_lane == 0u) sh_sx[buf][b] = sx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 g_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint h = 0u; h < 2u; ++h) {
            uint idx = g * 8u + h * 4u + q16;
            uint lo_u = lo_r[idx];
            uint hi_u = uint(hi_r[idx]);
            threadgroup half4* wp = (threadgroup half4*)(&sh_w[simd_id][r][q16 * 16u]);
            wp[0] = unpack4_s3(lo_u,        hi_u);
            wp[1] = unpack4_s3(lo_u >>  8u, hi_u >>  4u);
            wp[2] = unpack4_s3(lo_u >> 16u, hi_u >>  8u);
            wp[3] = unpack4_s3(lo_u >> 24u, hi_u >> 12u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 wm, xm;
                simdgroup_load(wm, &sh_w[simd_id][0][ks], 72u);
                simdgroup_load(xm, &sh_x[buf][0][h * 64u + ks], 136u, ulong2(0), true);
                simdgroup_multiply_accumulate(g_acc0, wm, xm, g_acc0);
                if (FC_B > 8u) {
                    simdgroup_load(xm, &sh_x[buf][8][h * 64u + ks], 136u, ulong2(0), true);
                    simdgroup_multiply_accumulate(g_acc1, wm, xm, g_acc1);
                }
            }
            if (h == 0u) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        half2 sz = sz_r[g];
        float sc = float(sz.x), zc = fma(4.0f, sc, float(sz.y));
        simdgroup_store(g_acc0, &sh_tmp[simd_id][0][0], 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        acc0 = fma(sh_tmp[simd_id][r][q16], sc, fma(sh_sx[buf][q16], zc, acc0));
        if (FC_B > 4u) acc1 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, fma(sh_sx[buf][q16 + 4u], zc, acc1));
        if (FC_B > 8u) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(g_acc1, &sh_tmp[simd_id][0][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc2 = fma(sh_tmp[simd_id][r][q16], sc, fma(sh_sx[buf][q16 + 8u], zc, acc2));
            if (FC_B > 12u) acc3 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, fma(sh_sx[buf][q16 + 12u], zc, acc3));
        }
    }
    if (row_ok) {
        uint ys = pc.y_stride, yr = pc.y_row_off + row_g;
        if (q16 < FC_B) { float v = acc0 * pc.scale_out; uint o = q16 * ys + yr; if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v; }
        if (FC_B > 4u && (q16 + 4u) < FC_B) { float v = acc1 * pc.scale_out; uint o = (q16 + 4u) * ys + yr; if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v; }
        if (FC_B > 8u && (q16 + 8u) < FC_B) { float v = acc2 * pc.scale_out; uint o = (q16 + 8u) * ys + yr; if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v; }
        if (FC_B > 12u && (q16 + 12u) < FC_B) { float v = acc3 * pc.scale_out; uint o = (q16 + 12u) * ys + yr; if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v; }
    }
#endif
}

// 14b. Batched Sparse S3_G128 Gate GEMM + Fused SiLU/GELU * u_act (B=2..16)
// Computes h_out[b, idx_g] = act(dot(W_gate[active_ids[idx_g]], x[b])) * u_act[b, idx_g]
// Dispatch: ((k1 + gemm_s3_sparse_mtile - 1) / gemm_s3_sparse_mtile, 1, 1) x gemm_s3_sparse_tpg threads
kernel void gemm_s3_g128_sparse_act(
    device const uint*          w_q        [[buffer(0)]],
    device const half2*         w_sz       [[buffer(1)]],
    device const float4*        x_v4       [[buffer(2)]],
    device const uint*          active_ids [[buffer(3)]],
    device const float*         u_act      [[buffer(4)]],
    device float*               h_out      [[buffer(5)]],
    constant SparseGateBatchPC& pc         [[buffer(6)]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint simd_lane                         [[thread_index_in_simdgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]],
    uint wgid                              [[threadgroup_position_in_grid]])
{
#if __METAL_VERSION__ >= 400
    (void)simd_lane; (void)simd_id;
    uint row_base = wgid * 64u;
    uint ngrp = pc.K >> 7u;
    if (row_base >= pc.k1 || pc.k1 == 0u || pc.M_orig == 0u || ngrp == 0u) return;

    alignas(16) threadgroup half sh_w[2][64][64];
    alignas(16) threadgroup half sh_x[2][16][64];

    uint load_b  = tid >> 4u;
    uint load_k4 = tid & 15u;
    uint xs      = ((pc.pad != 0u) ? pc.pad : pc.K) >> 2u;

    uint r_loc = tid >> 2u;
    uint q4    = tid & 3u;
    uint idx_m = min(row_base + r_loc, pc.k1 - 1u);
    uint safe_row = min(active_ids[idx_m], pc.M_orig - 1u);
    uint n16 = pc.K >> 4u;

    device const uint*   lo_r = (w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const ushort* hi_r = (device const ushort*)(w_q + (pc.hi_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const half2*  sz_r = w_sz + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);
    threadgroup half4* wp0 = (threadgroup half4*)(&sh_w[0][r_loc][q4 * 16u]);
    threadgroup half4* wp1 = (threadgroup half4*)(&sh_w[1][r_loc][q4 * 16u]);

    if (FC_B < 16u && load_b >= FC_B) {
        *(threadgroup half4*)(&sh_x[0][load_b][load_k4 * 4u]) = half4(0.0h);
        *(threadgroup half4*)(&sh_x[1][load_b][load_k4 * 4u]) = half4(0.0h);
    }
    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto X0 = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>(&sh_x[0][0][0], extents<int32_t, 64, 16>());
    auto X1 = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>(&sh_x[1][0][0], extents<int32_t, 64, 16>());
    auto W0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&sh_w[0][0][0], extents<int32_t, 64, 64>());
    auto W1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&sh_w[1][0][0], extents<int32_t, 64, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(X0), decltype(W0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    half2 sz  = sz_r[0];
    uint  lo0 = lo_r[q4];
    uint  hi0 = uint(hi_r[q4]);
    half4 x0  = (load_b < FC_B) ? half4(x_v4[load_b * xs + load_k4]) : half4(0.0h);

    for (uint g = 0u; g < ngrp; ++g) {
        half4 sc4 = half4(sz.x);
        half4 zc4 = half4(sz.y);

        if (load_b < FC_B) *(threadgroup half4*)(&sh_x[0][load_b][load_k4 * 4u]) = x0;
        wp0[0] = fma(unpack4_s3_raw(lo0,        hi0       ), sc4, zc4);
        wp0[1] = fma(unpack4_s3_raw(lo0 >>  8u, hi0 >>  4u), sc4, zc4);
        wp0[2] = fma(unpack4_s3_raw(lo0 >> 16u, hi0 >>  8u), sc4, zc4);
        wp0[3] = fma(unpack4_s3_raw(lo0 >> 24u, hi0 >> 12u), sc4, zc4);

        uint  lo1 = lo_r[g * 8u + 4u + q4];
        uint  hi1 = uint(hi_r[g * 8u + 4u + q4]);
        half4 x1  = (load_b < FC_B) ? half4(x_v4[load_b * xs + g * 32u + 16u + load_k4]) : half4(0.0h);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(X0, W0, cT);

        if (load_b < FC_B) *(threadgroup half4*)(&sh_x[1][load_b][load_k4 * 4u]) = x1;
        wp1[0] = fma(unpack4_s3_raw(lo1,        hi1       ), sc4, zc4);
        wp1[1] = fma(unpack4_s3_raw(lo1 >>  8u, hi1 >>  4u), sc4, zc4);
        wp1[2] = fma(unpack4_s3_raw(lo1 >> 16u, hi1 >>  8u), sc4, zc4);
        wp1[3] = fma(unpack4_s3_raw(lo1 >> 24u, hi1 >> 12u), sc4, zc4);

        if (g + 1u < ngrp) {
            uint g1 = g + 1u;
            sz  = sz_r[g1];
            lo0 = lo_r[g1 * 8u + q4];
            hi0 = uint(hi_r[g1 * 8u + q4]);
            if (load_b < FC_B) x0 = half4(x_v4[load_b * xs + g1 * 32u + load_k4]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(X1, W1, cT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint m = uint(idx[0]);
            uint b = uint(idx[1]);
            uint idx_g = row_base + m;
            if (b < FC_B && idx_g < pc.k1) {
                uint o = b * pc.k1 + idx_g;
                h_out[o] = eval_act_s(cT[i], pc.act_mode) * u_act[o];
            }
        }
    }
#else
    uint row_base = wgid * 32u;
    if (row_base >= pc.k1 || pc.k1 == 0u || pc.M_orig == 0u || pc.K == 0u) return;

    alignas(16) threadgroup half  sh_x[2][16][136];
    alignas(16) threadgroup half  sh_w[4][8][72];
    alignas(16) threadgroup float sh_tmp[4][8][8];
    threadgroup float             sh_sx[2][16];

    {
        uint pad_end = (FC_B > 8u) ? 16u : 8u;
        for (uint b = FC_B; b < pad_end; ++b) { sh_x[0][b][tid] = 0.0h; sh_x[1][b][tid] = 0.0h; }
        if (tid < 16u) { sh_sx[0][tid] = 0.0f; sh_sx[1][tid] = 0.0f; }
    }

    uint ngrp = pc.K >> 7u;
    uint n16  = pc.K >> 4u;
    uint xs   = ((pc.pad != 0u) ? pc.pad : pc.K) >> 2u;
    uint r    = simd_lane >> 2u;
    uint q16  = simd_lane & 3u;
    uint idx_g = row_base + simd_id * 8u + r;
    bool row_ok = (idx_g < pc.k1);
    uint safe_row = min(active_ids[min(idx_g, pc.k1 - 1u)], pc.M_orig - 1u);

    device const uint*   lo_r = (w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const ushort* hi_r = (device const ushort*)(w_q + (pc.hi_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const half2*  sz_r = w_sz + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g = 0u; g < ngrp; ++g) {
        uint buf = g & 1u;
        for (uint b = simd_id; b < FC_B; b += 4u) {
            float4 f = x_v4[b * xs + g * 32u + simd_lane];
            *(threadgroup half4*)(&sh_x[buf][b][simd_lane * 4u]) = half4(f);
            float sx = simd_sum((f.x + f.y) + (f.z + f.w));
            if (simd_lane == 0u) sh_sx[buf][b] = sx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 g_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint h = 0u; h < 2u; ++h) {
            uint idx = g * 8u + h * 4u + q16;
            uint lo_u = lo_r[idx];
            uint hi_u = uint(hi_r[idx]);
            threadgroup half4* wp = (threadgroup half4*)(&sh_w[simd_id][r][q16 * 16u]);
            wp[0] = unpack4_s3(lo_u,        hi_u);
            wp[1] = unpack4_s3(lo_u >>  8u, hi_u >>  4u);
            wp[2] = unpack4_s3(lo_u >> 16u, hi_u >>  8u);
            wp[3] = unpack4_s3(lo_u >> 24u, hi_u >> 12u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 wm, xm;
                simdgroup_load(wm, &sh_w[simd_id][0][ks], 72u);
                simdgroup_load(xm, &sh_x[buf][0][h * 64u + ks], 136u, ulong2(0), true);
                simdgroup_multiply_accumulate(g_acc0, wm, xm, g_acc0);
                if (FC_B > 8u) {
                    simdgroup_load(xm, &sh_x[buf][8][h * 64u + ks], 136u, ulong2(0), true);
                    simdgroup_multiply_accumulate(g_acc1, wm, xm, g_acc1);
                }
            }
            if (h == 0u) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        half2 sz = sz_r[g];
        float sc = float(sz.x), zc = fma(4.0f, sc, float(sz.y));
        simdgroup_store(g_acc0, &sh_tmp[simd_id][0][0], 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        acc0 = fma(sh_tmp[simd_id][r][q16], sc, fma(sh_sx[buf][q16], zc, acc0));
        if (FC_B > 4u) acc1 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, fma(sh_sx[buf][q16 + 4u], zc, acc1));
        if (FC_B > 8u) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(g_acc1, &sh_tmp[simd_id][0][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc2 = fma(sh_tmp[simd_id][r][q16], sc, fma(sh_sx[buf][q16 + 8u], zc, acc2));
            if (FC_B > 12u) acc3 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, fma(sh_sx[buf][q16 + 12u], zc, acc3));
        }
    }
    if (row_ok) {
        if (q16 < FC_B) { uint o = q16 * pc.k1 + idx_g; h_out[o] = eval_act_s(acc0, pc.act_mode) * u_act[o]; }
        if (FC_B > 4u && (q16 + 4u) < FC_B) { uint o = (q16 + 4u) * pc.k1 + idx_g; h_out[o] = eval_act_s(acc1, pc.act_mode) * u_act[o]; }
        if (FC_B > 8u && (q16 + 8u) < FC_B) { uint o = (q16 + 8u) * pc.k1 + idx_g; h_out[o] = eval_act_s(acc2, pc.act_mode) * u_act[o]; }
        if (FC_B > 12u && (q16 + 12u) < FC_B) { uint o = (q16 + 12u) * pc.k1 + idx_g; h_out[o] = eval_act_s(acc3, pc.act_mode) * u_act[o]; }
    }
#endif
}

// 12b. Sparse S3_G128 Gate GEMV + Fused Activation * u_act (B=1, 4 SGs, 4 active rows/SG = 16 rows/TG)
// Dispatch: ((k_act + 15) / 16, 1, 1) x 128 threads
kernel void gemv_s3_sparse_gate_act(
    device const uint*     g_q        [[buffer(0)]],
    device const half2*    g_sz       [[buffer(1)]],
    device const float4*   x_v4       [[buffer(2)]],
    device const float*    u_act      [[buffer(3)]],
    device float*          h_act      [[buffer(4)]],
    device const uint*     active_ids [[buffer(5)]],
    constant SparseGatePC& pc         [[buffer(6)]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint wgid                         [[threadgroup_position_in_grid]])
{
    uint idx0 = (wgid * 4u + simd_id) * 4u;
    if (idx0 >= pc.k_act || pc.K == 0u || pc.M == 0u) return;
    uint i0 = idx0;
    uint i1 = min(idx0 + 1u, pc.k_act - 1u);
    uint i2 = min(idx0 + 2u, pc.k_act - 1u);
    uint i3 = min(idx0 + 3u, pc.k_act - 1u);

    uint r0 = min(active_ids[i0], pc.M - 1u);
    uint r1 = min(active_ids[i1], pc.M - 1u);
    uint r2 = min(active_ids[i2], pc.M - 1u);
    uint r3 = min(active_ids[i3], pc.M - 1u);

    uint nc   = pc.K >> 5u; // 32-weight chunks per row
    uint ngrp = pc.K >> 7u; // 128-weight groups per row
    device const uint2* lo_base = (device const uint2*)(g_q + (pc.g_q_off << 2u));
    device const uint*  hi_base = g_q + (pc.g_hi_off << 2u);
    device const half2* s_base  = g_sz + pc.g_s_off;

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
        half4 x0, x1, x2, x3, x4, x5, x6, x7;
        float sx;
        {
            float4 f0 = x_v4[c8 + 0u], f1 = x_v4[c8 + 1u], f2 = x_v4[c8 + 2u], f3 = x_v4[c8 + 3u];
            x0 = half4(f0); x1 = half4(f1); x2 = half4(f2); x3 = half4(f3);
            float4 fs = (f0 + f1) + (f2 + f3);
            f0 = x_v4[c8 + 4u]; f1 = x_v4[c8 + 5u]; f2 = x_v4[c8 + 6u]; f3 = x_v4[c8 + 7u];
            x4 = half4(f0); x5 = half4(f1); x6 = half4(f2); x7 = half4(f3);
            fs += (f0 + f1) + (f2 + f3);
            sx = (fs.x + fs.y) + (fs.z + fs.w);
        }
        uint grp = c >> 2u;

        { uint2 lo = lo_base[o0 + c]; uint hi = hi_base[o0 + c]; half2 sz = s_base[s0 + grp]; float sc = float(sz.x);
          float d = dot_s3_16(lo.x, hi, x0, x1, x2, x3) + dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7);
          a0 = fma(d, sc, fma(sx, fma(4.0f, sc, float(sz.y)), a0)); }
        { uint2 lo = lo_base[o1 + c]; uint hi = hi_base[o1 + c]; half2 sz = s_base[s1 + grp]; float sc = float(sz.x);
          float d = dot_s3_16(lo.x, hi, x0, x1, x2, x3) + dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7);
          a1 = fma(d, sc, fma(sx, fma(4.0f, sc, float(sz.y)), a1)); }
        { uint2 lo = lo_base[o2 + c]; uint hi = hi_base[o2 + c]; half2 sz = s_base[s2 + grp]; float sc = float(sz.x);
          float d = dot_s3_16(lo.x, hi, x0, x1, x2, x3) + dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7);
          a2 = fma(d, sc, fma(sx, fma(4.0f, sc, float(sz.y)), a2)); }
        { uint2 lo = lo_base[o3 + c]; uint hi = hi_base[o3 + c]; half2 sz = s_base[s3 + grp]; float sc = float(sz.x);
          float d = dot_s3_16(lo.x, hi, x0, x1, x2, x3) + dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7);
          a3 = fma(d, sc, fma(sx, fma(4.0f, sc, float(sz.y)), a3)); }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (simd_lane == 0u) {
        h_act[idx0] = eval_act_s(a0, pc.act_mode) * u_act[idx0];
        if (idx0 + 1u < pc.k_act) h_act[idx0 + 1u] = eval_act_s(a1, pc.act_mode) * u_act[idx0 + 1u];
        if (idx0 + 2u < pc.k_act) h_act[idx0 + 2u] = eval_act_s(a2, pc.act_mode) * u_act[idx0 + 2u];
        if (idx0 + 3u < pc.k_act) h_act[idx0 + 3u] = eval_act_s(a3, pc.act_mode) * u_act[idx0 + 3u];
    }
}

// 13d. Fused Exact S3_G128 Sparse Gate+Up GEMV + Activation (R=2 active neurons = 4 rows/SG -> 110.7 GB/s!)
// Dispatch: ((k_act + 7) / 8, 1, 1) x 128 threads
kernel void gemv_s3_sparse_gu_act(
    device const uint*   g_q        [[buffer(0)]],
    device const half2*  g_sz       [[buffer(1)]],
    device const uint*   u_q        [[buffer(2)]],
    device const half2*  u_sz       [[buffer(3)]],
    device const float4* x_v4       [[buffer(4)]],
    device const uint*   active_ids [[buffer(5)]],
    device float*        h_act      [[buffer(6)]],
    constant SparseGuPC& pc         [[buffer(7)]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint wgid                       [[threadgroup_position_in_grid]])
{
    uint idx0 = (wgid * 4u + simd_id) * 2u;
    if (idx0 >= pc.k_act || pc.K == 0u || pc.M == 0u) return;
    uint i0 = idx0;
    uint i1 = min(idx0 + 1u, pc.k_act - 1u);
    uint r0 = min(active_ids[i0], pc.M - 1u);
    uint r1 = min(active_ids[i1], pc.M - 1u);

    uint nc   = pc.K >> 5u;
    uint ngrp = pc.K >> 7u;
    device const uint2* g_lo = (device const uint2*)(g_q + (pc.g_q_off << 2u));
    device const uint*  g_hi = g_q + (pc.g_hi_off << 2u);
    device const half2* g_sb = g_sz + pc.g_s_off;
    device const uint2* u_lo = (device const uint2*)(u_q + (pc.u_q_off << 2u));
    device const uint*  u_hi = u_q + (pc.u_hi_off << 2u);
    device const half2* u_sb = u_sz + pc.u_s_off;

    uint64_t o0 = uint64_t(r0) * uint64_t(nc);
    uint64_t o1 = uint64_t(r1) * uint64_t(nc);
    uint64_t s0 = uint64_t(r0) * uint64_t(ngrp);
    uint64_t s1 = uint64_t(r1) * uint64_t(ngrp);

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint c = simd_lane; c < nc; c += 32u) {
        uint c8 = c * 8u;
        float4 f0 = x_v4[c8 + 0u], f1 = x_v4[c8 + 1u], f2 = x_v4[c8 + 2u], f3 = x_v4[c8 + 3u];
        half4 x0 = half4(f0), x1 = half4(f1), x2 = half4(f2), x3 = half4(f3);
        float4 fs = (f0 + f1) + (f2 + f3);
        f0 = x_v4[c8 + 4u]; f1 = x_v4[c8 + 5u]; f2 = x_v4[c8 + 6u]; f3 = x_v4[c8 + 7u];
        half4 x4 = half4(f0), x5 = half4(f1), x6 = half4(f2), x7 = half4(f3);
        fs += (f0 + f1) + (f2 + f3);
        float sx = (fs.x + fs.y) + (fs.z + fs.w);
        uint grp = c >> 2u;

        { uint2 lo = g_lo[o0 + c]; uint hi = g_hi[o0 + c]; half2 sz = g_sb[s0 + grp]; float sc = float(sz.x);
          ag0 = fma(dot_s3_16(lo.x, hi, x0, x1, x2, x3) + dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7), sc, fma(sx, fma(4.0f, sc, float(sz.y)), ag0)); }
        { uint2 lo = u_lo[o0 + c]; uint hi = u_hi[o0 + c]; half2 sz = u_sb[s0 + grp]; float sc = float(sz.x);
          au0 = fma(dot_s3_16(lo.x, hi, x0, x1, x2, x3) + dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7), sc, fma(sx, fma(4.0f, sc, float(sz.y)), au0)); }
        { uint2 lo = g_lo[o1 + c]; uint hi = g_hi[o1 + c]; half2 sz = g_sb[s1 + grp]; float sc = float(sz.x);
          ag1 = fma(dot_s3_16(lo.x, hi, x0, x1, x2, x3) + dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7), sc, fma(sx, fma(4.0f, sc, float(sz.y)), ag1)); }
        { uint2 lo = u_lo[o1 + c]; uint hi = u_hi[o1 + c]; half2 sz = u_sb[s1 + grp]; float sc = float(sz.x);
          au1 = fma(dot_s3_16(lo.x, hi, x0, x1, x2, x3) + dot_s3_16(lo.y, hi >> 16u, x4, x5, x6, x7), sc, fma(sx, fma(4.0f, sc, float(sz.y)), au1)); }
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    ag1 = simd_sum(ag1); au1 = simd_sum(au1);
    if (simd_lane == 0u) {
        h_act[idx0] = eval_act_s(ag0, pc.act_mode) * au0;
        if (idx0 + 1u < pc.k_act) h_act[idx0 + 1u] = eval_act_s(ag1, pc.act_mode) * au1;
    }
}

// 12c. Coalesced Sparse/Dense Transposed S3_G128 Down-Proj (B=1, 32 weights/thread, split-K -> y_part[split_k, H])
// Works for BOTH sparse (pc.use_ids != 0) AND dense 100% (pc.use_ids == 0)!
// Dispatch: (((H >> 5) + 255) / 256, split_k, 1) x 256 threads
kernel void gemv_s3_sparse_down_T_vec32(
    device const uint*   w_q        [[buffer(0)]],
    device const half2*  w_sz       [[buffer(1)]],
    device const float*  h_act      [[buffer(2)]],
    device float4*       y_part     [[buffer(3)]],
    device const uint*   active_ids [[buffer(4)]],
    constant DownPartPC& pc         [[buffer(5)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint3 wgid                      [[threadgroup_position_in_grid]])
{
    uint nc = pc.H >> 5u; // 32-weight chunks per row of (Q_H W_d)^T
    uint col32 = wgid.x * 256u + tid;
    uint part  = wgid.y;
    if (col32 >= nc || part >= pc.split_k || pc.M == 0u) return;

    uint ngrp   = pc.H >> 7u;
    uint grp128 = col32 >> 2u;
    device const uint2* lo_base = (device const uint2*)(w_q + (pc.q_off << 2u));
    device const uint*  hi_base = w_q + (pc.hi_off << 2u);
    device const half2* s_base  = w_sz + pc.s_off;

    uint n_act = (pc.use_ids != 0u) ? pc.k_act : ((pc.k_act > 0u) ? min(pc.k_act, pc.M) : pc.M);
    uint k_per = (n_act + pc.split_k - 1u) / pc.split_k;
    uint k_beg = part * k_per;
    uint k_end = min(k_beg + k_per, n_act);

    float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float4 a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float  zsum = 0.0f;

    // Single-row loop avoids register spilling of a0..a7 on Apple M5 -> 100.6 GB/s at P=64!
    for (uint k = k_beg; k < k_end; ++k) {
        uint j0 = (pc.use_ids != 0u) ? min(active_ids[k], pc.M - 1u) : k;
        float act0 = h_act[k];
        uint64_t wi0 = uint64_t(j0) * uint64_t(nc) + col32;
        uint2 lo0 = lo_base[wi0];
        uint  hi0 = hi_base[wi0];
        half2 sz0 = s_base[uint64_t(j0) * uint64_t(ngrp) + grp128];
        float s0_f = float(sz0.x);
        float4 vsc0 = float4(s0_f * act0);
        zsum = fma(fma(4.0f, s0_f, float(sz0.y)), act0, zsum);
        uchar4 l0 = as_type<uchar4>(lo0.x);
        uchar4 l1 = as_type<uchar4>(lo0.y);
        a0 = fma(float4(unpack4_s3(l0.x, hi0       )), vsc0, a0);
        a1 = fma(float4(unpack4_s3(l0.y, hi0 >>  4u)), vsc0, a1);
        a2 = fma(float4(unpack4_s3(l0.z, hi0 >>  8u)), vsc0, a2);
        a3 = fma(float4(unpack4_s3(l0.w, hi0 >> 12u)), vsc0, a3);
        a4 = fma(float4(unpack4_s3(l1.x, hi0 >> 16u)), vsc0, a4);
        a5 = fma(float4(unpack4_s3(l1.y, hi0 >> 20u)), vsc0, a5);
        a6 = fma(float4(unpack4_s3(l1.z, hi0 >> 24u)), vsc0, a6);
        a7 = fma(float4(unpack4_s3(l1.w, hi0 >> 28u)), vsc0, a7);
    }

    float4 vz = float4(zsum);
    uint out4 = part * (pc.H >> 2u) + col32 * 8u;
    y_part[out4 + 0u] = a0 + vz;
    y_part[out4 + 1u] = a1 + vz;
    y_part[out4 + 2u] = a2 + vz;
    y_part[out4 + 3u] = a3 + vz;
    y_part[out4 + 4u] = a4 + vz;
    y_part[out4 + 5u] = a5 + vz;
    y_part[out4 + 6u] = a6 + vz;
    y_part[out4 + 7u] = a7 + vz;
}

// 12e. Batched Transposed S3_G128 Down-Proj GEMM + Zero-Barrier FWHT-128 Epilogue (B=2..METAL_MAX_B)
// Computes y_out[B, H] (+)= FWHT128(h_in[B, M] @ (Q_H W_d)^T[M, H])
// Dispatch: ((H + 127) / 128, 1, 1) x 256 threads
kernel void gemm_s3_down_T_fwht(
    device const uint*     w_q   [[buffer(0)]],
    device const half2*    w_sz  [[buffer(1)]],
    device const float*    h_in  [[buffer(2)]],
    device float*          y_out [[buffer(3)]],
    constant SparseDownPC& pc    [[buffer(4)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]],
    uint wgid                    [[threadgroup_position_in_grid]])
{
    uint ngrp = pc.H >> 7u;
    if (wgid >= ngrp || pc.M == 0u) return;

    uint n16    = pc.H >> 4u; // 16-weight uints per row
    uint ntiles = (pc.M + 31u) >> 5u;

    device const uint*   lo_base = w_q + (pc.q_off << 2u);
    device const ushort* hi_base = (device const ushort*)(w_q + (pc.hi_off << 2u));
    device const half2*  s_base  = w_sz + pc.s_off;

    uint k_loc = tid >> 3u; // 0..31 (row inside 32-row K-tile)
    uint c16   = tid & 7u;  // 0..7  (16-weight chunk inside 128-col tile)
    uint col16_off = wgid * 8u + c16;

#if __METAL_VERSION__ >= 400
    alignas(16) threadgroup half  sh_w[2][32][128];
    alignas(16) threadgroup half  sh_h[2][16][32];
    alignas(16) threadgroup float sh_c[16][128];

    uint hb = tid >> 5u; // 0..7
    uint hk = tid & 31u; // 0..31

    if (FC_B <= 8u) {
        constexpr auto desc = matmul2d_descriptor(8, 128, 32, false, false, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto H0 = tensor<threadgroup half, extents<int32_t, 32, 8>, tensor_inline>(&sh_h[0][0][0], extents<int32_t, 32, 8>());
        auto H1 = tensor<threadgroup half, extents<int32_t, 32, 8>, tensor_inline>(&sh_h[1][0][0], extents<int32_t, 32, 8>());
        auto W0 = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(&sh_w[0][0][0], extents<int32_t, 128, 32>());
        auto W1 = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(&sh_w[1][0][0], extents<int32_t, 128, 32>());
        auto C_t = tensor<threadgroup float, extents<int32_t, 128, 8>, tensor_inline>(&sh_c[0][0], extents<int32_t, 128, 8>());
        auto cT = op.get_destination_cooperative_tensor<decltype(H0), decltype(W0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        // Load tile 0 into buf 0
        {
            sh_h[0][hb][hk] = (hb < FC_B && hk < pc.M) ? half(h_in[hb * pc.M + hk]) : 0.0h;
            uint row_k = k_loc;
            uint lo_u = 0u, hi_u = 0u;
            half2 sz = half2(0.0h, 0.0h);
            if (row_k < pc.M) {
                uint64_t wi = uint64_t(row_k) * uint64_t(n16) + col16_off;
                lo_u = lo_base[wi];
                hi_u = uint(hi_base[wi]);
                sz   = s_base[uint64_t(row_k) * uint64_t(ngrp) + wgid];
            }
            half4 sc4 = half4(sz.x), zc4 = half4(sz.y);
            threadgroup half4* wp = (threadgroup half4*)(&sh_w[0][k_loc][c16 * 16u]);
            wp[0] = fma(unpack4_s3_raw(lo_u,        hi_u       ), sc4, zc4);
            wp[1] = fma(unpack4_s3_raw(lo_u >>  8u, hi_u >>  4u), sc4, zc4);
            wp[2] = fma(unpack4_s3_raw(lo_u >> 16u, hi_u >>  8u), sc4, zc4);
            wp[3] = fma(unpack4_s3_raw(lo_u >> 24u, hi_u >> 12u), sc4, zc4);
        }

        for (uint kt = 0u; kt < ntiles; ++kt) {
            uint cur = kt & 1u;
            uint nxt = cur ^ 1u;
            half  nh = 0.0h;
            uint  nlo = 0u, nhi = 0u;
            half2 nsz = half2(0.0h, 0.0h);
            if (kt + 1u < ntiles) {
                uint k_base_n = (kt + 1u) * 32u;
                uint gk = k_base_n + hk;
                if (hb < FC_B && gk < pc.M) nh = half(h_in[hb * pc.M + gk]);
                uint row_n = k_base_n + k_loc;
                if (row_n < pc.M) {
                    uint64_t wi = uint64_t(row_n) * uint64_t(n16) + col16_off;
                    nlo = lo_base[wi];
                    nhi = uint(hi_base[wi]);
                    nsz = s_base[uint64_t(row_n) * uint64_t(ngrp) + wgid];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (cur == 0u) op.run(H0, W0, cT);
            else           op.run(H1, W1, cT);

            if (kt + 1u < ntiles) {
                sh_h[nxt][hb][hk] = nh;
                half4 sc4 = half4(nsz.x), zc4 = half4(nsz.y);
                threadgroup half4* wp = (threadgroup half4*)(&sh_w[nxt][k_loc][c16 * 16u]);
                wp[0] = fma(unpack4_s3_raw(nlo,        nhi       ), sc4, zc4);
                wp[1] = fma(unpack4_s3_raw(nlo >>  8u, nhi >>  4u), sc4, zc4);
                wp[2] = fma(unpack4_s3_raw(nlo >> 16u, nhi >>  8u), sc4, zc4);
                wp[3] = fma(unpack4_s3_raw(nlo >> 24u, nhi >> 12u), sc4, zc4);
            }
        }
        cT.store(C_t);
    } else {
        constexpr auto desc = matmul2d_descriptor(16, 128, 32, false, false, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto H0 = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>(&sh_h[0][0][0], extents<int32_t, 32, 16>());
        auto H1 = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>(&sh_h[1][0][0], extents<int32_t, 32, 16>());
        auto W0 = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(&sh_w[0][0][0], extents<int32_t, 128, 32>());
        auto W1 = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(&sh_w[1][0][0], extents<int32_t, 128, 32>());
        auto C_t = tensor<threadgroup float, extents<int32_t, 128, 16>, tensor_inline>(&sh_c[0][0], extents<int32_t, 128, 16>());
        auto cT = op.get_destination_cooperative_tensor<decltype(H0), decltype(W0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        // Load tile 0 into buf 0
        {
            sh_h[0][hb][hk]      = (hk < pc.M) ? half(h_in[hb * pc.M + hk]) : 0.0h;
            sh_h[0][hb + 8u][hk] = ((hb + 8u) < FC_B && hk < pc.M) ? half(h_in[(hb + 8u) * pc.M + hk]) : 0.0h;
            uint row_k = k_loc;
            uint lo_u = 0u, hi_u = 0u;
            half2 sz = half2(0.0h, 0.0h);
            if (row_k < pc.M) {
                uint64_t wi = uint64_t(row_k) * uint64_t(n16) + col16_off;
                lo_u = lo_base[wi];
                hi_u = uint(hi_base[wi]);
                sz   = s_base[uint64_t(row_k) * uint64_t(ngrp) + wgid];
            }
            half4 sc4 = half4(sz.x), zc4 = half4(sz.y);
            threadgroup half4* wp = (threadgroup half4*)(&sh_w[0][k_loc][c16 * 16u]);
            wp[0] = fma(unpack4_s3_raw(lo_u,        hi_u       ), sc4, zc4);
            wp[1] = fma(unpack4_s3_raw(lo_u >>  8u, hi_u >>  4u), sc4, zc4);
            wp[2] = fma(unpack4_s3_raw(lo_u >> 16u, hi_u >>  8u), sc4, zc4);
            wp[3] = fma(unpack4_s3_raw(lo_u >> 24u, hi_u >> 12u), sc4, zc4);
        }

        for (uint kt = 0u; kt < ntiles; ++kt) {
            uint cur = kt & 1u;
            uint nxt = cur ^ 1u;
            half  nh0 = 0.0h, nh1 = 0.0h;
            uint  nlo = 0u, nhi = 0u;
            half2 nsz = half2(0.0h, 0.0h);
            if (kt + 1u < ntiles) {
                uint k_base_n = (kt + 1u) * 32u;
                uint gk = k_base_n + hk;
                if (gk < pc.M) {
                    nh0 = half(h_in[hb * pc.M + gk]);
                    if ((hb + 8u) < FC_B) nh1 = half(h_in[(hb + 8u) * pc.M + gk]);
                }
                uint row_n = k_base_n + k_loc;
                if (row_n < pc.M) {
                    uint64_t wi = uint64_t(row_n) * uint64_t(n16) + col16_off;
                    nlo = lo_base[wi];
                    nhi = uint(hi_base[wi]);
                    nsz = s_base[uint64_t(row_n) * uint64_t(ngrp) + wgid];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (cur == 0u) op.run(H0, W0, cT);
            else           op.run(H1, W1, cT);

            if (kt + 1u < ntiles) {
                sh_h[nxt][hb][hk]      = nh0;
                sh_h[nxt][hb + 8u][hk] = nh1;
                half4 sc4 = half4(nsz.x), zc4 = half4(nsz.y);
                threadgroup half4* wp = (threadgroup half4*)(&sh_w[nxt][k_loc][c16 * 16u]);
                wp[0] = fma(unpack4_s3_raw(nlo,        nhi       ), sc4, zc4);
                wp[1] = fma(unpack4_s3_raw(nlo >>  8u, nhi >>  4u), sc4, zc4);
                wp[2] = fma(unpack4_s3_raw(nlo >> 16u, nhi >>  8u), sc4, zc4);
                wp[3] = fma(unpack4_s3_raw(nlo >> 24u, nhi >> 12u), sc4, zc4);
            }
        }
        cT.store(C_t);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    alignas(16) threadgroup half  sh_w[32][136];
    alignas(16) threadgroup half  sh_h[16][40];
    alignas(16) threadgroup float sh_c[16][128];

    uint hb = tid >> 5u; // 0..7
    uint hk = tid & 31u; // 0..31
    uint col_sg = simd_id * 16u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kt = 0u; kt < ntiles; ++kt) {
        uint k_base = kt * 32u;
        uint gk = k_base + hk;
        sh_h[hb][hk] = (hb < FC_B && gk < pc.M) ? half(h_in[hb * pc.M + gk]) : 0.0h;
        if (FC_B > 8u) {
            sh_h[hb + 8u][hk] = ((hb + 8u) < FC_B && gk < pc.M) ? half(h_in[(hb + 8u) * pc.M + gk]) : 0.0h;
        }
        uint row_k = k_base + k_loc;
        uint lo_u = 0u, hi_u = 0u;
        half2 sz = half2(0.0h, 0.0h);
        if (row_k < pc.M) {
            uint64_t wi = uint64_t(row_k) * uint64_t(n16) + col16_off;
            lo_u = lo_base[wi];
            hi_u = uint(hi_base[wi]);
            sz   = s_base[uint64_t(row_k) * uint64_t(ngrp) + wgid];
        }
        half4 sc4 = half4(sz.x), zc4 = half4(sz.y);
        threadgroup half4* wp = (threadgroup half4*)(&sh_w[k_loc][c16 * 16u]);
        wp[0] = fma(unpack4_s3_raw(lo_u,        hi_u       ), sc4, zc4);
        wp[1] = fma(unpack4_s3_raw(lo_u >>  8u, hi_u >>  4u), sc4, zc4);
        wp[2] = fma(unpack4_s3_raw(lo_u >> 16u, hi_u >>  8u), sc4, zc4);
        wp[3] = fma(unpack4_s3_raw(lo_u >> 24u, hi_u >> 12u), sc4, zc4);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 h0, w0, w1;
            simdgroup_load(h0, &sh_h[0][ks], 40u);
            simdgroup_load(w0, &sh_w[ks][col_sg], 136u);
            simdgroup_load(w1, &sh_w[ks][col_sg + 8u], 136u);
            simdgroup_multiply_accumulate(acc00, h0, w0, acc00);
            simdgroup_multiply_accumulate(acc01, h0, w1, acc01);
            if (FC_B > 8u) {
                simdgroup_half8x8 h1;
                simdgroup_load(h1, &sh_h[8][ks], 40u);
                simdgroup_multiply_accumulate(acc10, h1, w0, acc10);
                simdgroup_multiply_accumulate(acc11, h1, w1, acc11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &sh_c[0][col_sg], 128u);
    simdgroup_store(acc01, &sh_c[0][col_sg + 8u], 128u);
    if (FC_B > 8u) {
        simdgroup_store(acc10, &sh_c[8][col_sg], 128u);
        simdgroup_store(acc11, &sh_c[8][col_sg + 8u], 128u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

    // Zero-barrier register FWHT-128 epilogue: 8 simdgroups x 32 lanes (float4 = 128 elems/row)
    device float4* y_out4 = (device float4*)y_out;
    uint H4 = pc.H >> 2u;
    for (uint b = simd_id; b < FC_B; b += 8u) {
        float4 v = *(threadgroup float4*)(&sh_c[b][simd_lane * 4u]);
        float4 rot = fwht128_vec4(v, simd_lane);
        uint off4 = b * H4 + wgid * 32u + simd_lane;
        if (pc.add_mode != 0u) {
            y_out4[off4] += rot;
        } else {
            y_out4[off4] = rot;
        }
    }
}

// 14c. Fast Split-K Batched Transposed S3_G128 Down-Proj (Dense & Sparse, B=2..16, sg4 = 128t)
// Pass 1: computes partial C_part[split_k, FC_B, H] = h_in[FC_B, n_act] @ (Q_H W_d)^T[n_act, H]
// Dispatch: (H / 128, split_k, 1) x 128 threads
kernel void gemm_s3_down_T_part(
    device const uint*        w_q        [[buffer(0)]],
    device const half2*       w_sz       [[buffer(1)]],
    device const float*       h_in       [[buffer(2)]],
    device float*             y_part     [[buffer(3)]],
    device const uint*        active_ids [[buffer(4)]],
    constant DownBatchPartPC& pc         [[buffer(5)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint simd_lane                       [[thread_index_in_simdgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]],
    uint2 wgid                           [[threadgroup_position_in_grid]])
{
    uint H = pc.H;
    uint ngrp = H >> 7u;
    uint col_grp = wgid.x;
    uint part    = wgid.y;
    if (col_grp >= ngrp || part >= pc.split_k || pc.M == 0u) return;

    uint n_act = (pc.use_ids != 0u) ? pc.k_act : ((pc.k_act > 0u) ? min(pc.k_act, pc.M) : pc.M);
    uint k_per = ((n_act + pc.split_k - 1u) / pc.split_k + 31u) & ~31u;
    uint k_beg = part * k_per;
    uint k_end = min(k_beg + k_per, n_act);

    uint64_t base_p = uint64_t(part) * uint64_t(FC_B) * uint64_t(H) + uint64_t(col_grp) * 128u;
    if (k_beg >= k_end) {
        for (uint b = 0u; b < FC_B; ++b) {
            y_part[base_p + uint64_t(b) * uint64_t(H) + tid] = 0.0f;
        }
        return;
    }

    uint n32 = H >> 5u;
    device const uint2* lo_base = (device const uint2*)(w_q + (pc.q_off << 2u));
    device const uint*  hi_base = w_q + (pc.hi_off << 2u);
    device const half2* s_base  = w_sz + pc.s_off;

    uint k_loc = tid >> 2u; // 0..31 (row inside 32-row K-tile)
    uint c32   = tid & 3u;  // 0..3  (4 consecutive lanes = 128 weights = 32B lo + 16B hi coalesced!)
    uint col32_off = col_grp * 4u + c32;

    uint hb  = tid >> 3u;       // 0..15
    uint hk4 = (tid & 7u) * 4u; // 0,4,8,12,16,20,24,28

#if __METAL_VERSION__ >= 400
    (void)simd_lane; (void)simd_id;
    alignas(16) threadgroup half sh_w[2][32][128];
    alignas(16) threadgroup half sh_h[2][16][32];

    if (FC_B < 16u && hb >= FC_B) {
        *(threadgroup half4*)(&sh_h[0][hb][hk4]) = half4(0.0h);
        *(threadgroup half4*)(&sh_h[1][hb][hk4]) = half4(0.0h);
    }

    threadgroup half4* wp0 = (threadgroup half4*)(&sh_w[0][k_loc][c32 * 32u]);
    threadgroup half4* wp1 = (threadgroup half4*)(&sh_w[1][k_loc][c32 * 32u]);

    constexpr auto desc = matmul2d_descriptor(16, 128, 32, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto H0 = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>(&sh_h[0][0][0], extents<int32_t, 32, 16>());
    auto H1 = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>(&sh_h[1][0][0], extents<int32_t, 32, 16>());
    auto W0 = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(&sh_w[0][0][0], extents<int32_t, 128, 32>());
    auto W1 = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(&sh_w[1][0][0], extents<int32_t, 128, 32>());
    auto cT = op.get_destination_cooperative_tensor<decltype(H0), decltype(W0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint ntiles = (k_end - k_beg + 31u) >> 5u;

    half4 hv = half4(0.0h);
    if (hb < FC_B) {
        uint gk = k_beg + hk4;
        uint off = hb * n_act + gk;
        if (gk + 3u < k_end) {
            hv = half4(half(h_in[off]), half(h_in[off + 1u]), half(h_in[off + 2u]), half(h_in[off + 3u]));
        } else {
            if (gk + 0u < k_end) hv.x = half(h_in[off + 0u]);
            if (gk + 1u < k_end) hv.y = half(h_in[off + 1u]);
            if (gk + 2u < k_end) hv.z = half(h_in[off + 2u]);
        }
    }
    uint rn0 = k_beg + k_loc;
    uint2 lo = uint2(0u);
    uint  hi = 0u;
    half2 sz = half2(0.0h, 0.0h);
    if (rn0 < k_end) {
        uint row_orig = (pc.use_ids != 0u) ? min(active_ids[rn0], pc.M - 1u) : rn0;
        uint64_t wi = uint64_t(row_orig) * uint64_t(n32) + col32_off;
        lo = lo_base[wi];
        hi = hi_base[wi];
        sz = s_base[uint64_t(row_orig) * uint64_t(ngrp) + col_grp];
    }

    for (uint kt = 0u; kt < ntiles; ++kt) {
        uint cur = kt & 1u;
        if (hb < FC_B) *(threadgroup half4*)(&sh_h[cur][hb][hk4]) = hv;
        threadgroup half4* wp = (cur == 0u) ? wp0 : wp1;
        half4 sc = half4(sz.x), zc = half4(sz.y);
        wp[0] = fma(unpack4_s3_raw(lo.x,        hi       ), sc, zc);
        wp[1] = fma(unpack4_s3_raw(lo.x >>  8u, hi >>  4u), sc, zc);
        wp[2] = fma(unpack4_s3_raw(lo.x >> 16u, hi >>  8u), sc, zc);
        wp[3] = fma(unpack4_s3_raw(lo.x >> 24u, hi >> 12u), sc, zc);
        wp[4] = fma(unpack4_s3_raw(lo.y,        hi >> 16u), sc, zc);
        wp[5] = fma(unpack4_s3_raw(lo.y >>  8u, hi >> 20u), sc, zc);
        wp[6] = fma(unpack4_s3_raw(lo.y >> 16u, hi >> 24u), sc, zc);
        wp[7] = fma(unpack4_s3_raw(lo.y >> 24u, hi >> 28u), sc, zc);

        if (kt + 1u < ntiles) {
            uint kb = k_beg + (kt + 1u) * 32u;
            if (hb < FC_B) {
                uint gk = kb + hk4;
                uint off = hb * n_act + gk;
                if (gk + 3u < k_end) {
                    hv = half4(half(h_in[off]), half(h_in[off + 1u]), half(h_in[off + 2u]), half(h_in[off + 3u]));
                } else {
                    hv = half4(0.0h);
                    if (gk + 0u < k_end) hv.x = half(h_in[off + 0u]);
                    if (gk + 1u < k_end) hv.y = half(h_in[off + 1u]);
                    if (gk + 2u < k_end) hv.z = half(h_in[off + 2u]);
                }
            }
            uint rn = kb + k_loc;
            if (rn < k_end) {
                uint row_orig = (pc.use_ids != 0u) ? min(active_ids[rn], pc.M - 1u) : rn;
                uint64_t wi = uint64_t(row_orig) * uint64_t(n32) + col32_off;
                lo = lo_base[wi];
                hi = hi_base[wi];
                sz = s_base[uint64_t(row_orig) * uint64_t(ngrp) + col_grp];
            } else {
                lo = uint2(0u); hi = 0u; sz = half2(0.0h, 0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cur == 0u) op.run(H0, W0, cT); else op.run(H1, W1, cT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = uint(idx[0]);
            uint b   = uint(idx[1]);
            if (b < FC_B) {
                y_part[base_p + uint64_t(b) * uint64_t(H) + col] = cT[i];
            }
        }
    }
#else
    (void)simd_lane;
    alignas(16) threadgroup half  sh_w[32][136];
    alignas(16) threadgroup half  sh_h[16][40];
    alignas(16) threadgroup float sh_c[16][128];

    if (FC_B < 16u && hb >= FC_B) {
        *(threadgroup half4*)(&sh_h[hb][hk4]) = half4(0.0h);
    }
    uint col_sg = simd_id * 32u; // 4 SGs x 32 cols = 128 cols!
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint ntiles = (k_end - k_beg + 31u) >> 5u;
    for (uint kt = 0u; kt < ntiles; ++kt) {
        uint kb = k_beg + kt * 32u;
        if (hb < FC_B) {
            uint gk = kb + hk4;
            uint off = hb * n_act + gk;
            half4 hv = half4(0.0h);
            if (gk + 0u < k_end) hv.x = half(h_in[off + 0u]);
            if (gk + 1u < k_end) hv.y = half(h_in[off + 1u]);
            if (gk + 2u < k_end) hv.z = half(h_in[off + 2u]);
            if (gk + 3u < k_end) hv.w = half(h_in[off + 3u]);
            *(threadgroup half4*)(&sh_h[hb][hk4]) = hv;
        }
        uint rn = kb + k_loc;
        uint2 lo = uint2(0u); uint hi = 0u; half2 sz = half2(0.0h, 0.0h);
        if (rn < k_end) {
            uint row_orig = (pc.use_ids != 0u) ? min(active_ids[rn], pc.M - 1u) : rn;
            uint64_t wi = uint64_t(row_orig) * uint64_t(n32) + col32_off;
            lo = lo_base[wi]; hi = hi_base[wi];
            sz = s_base[uint64_t(row_orig) * uint64_t(ngrp) + col_grp];
        }
        half4 sc = half4(sz.x), zc = half4(sz.y);
        threadgroup half4* wp = (threadgroup half4*)(&sh_w[k_loc][c32 * 32u]);
        wp[0] = fma(unpack4_s3_raw(lo.x,        hi       ), sc, zc);
        wp[1] = fma(unpack4_s3_raw(lo.x >>  8u, hi >>  4u), sc, zc);
        wp[2] = fma(unpack4_s3_raw(lo.x >> 16u, hi >>  8u), sc, zc);
        wp[3] = fma(unpack4_s3_raw(lo.x >> 24u, hi >> 12u), sc, zc);
        wp[4] = fma(unpack4_s3_raw(lo.y,        hi >> 16u), sc, zc);
        wp[5] = fma(unpack4_s3_raw(lo.y >>  8u, hi >> 20u), sc, zc);
        wp[6] = fma(unpack4_s3_raw(lo.y >> 16u, hi >> 24u), sc, zc);
        wp[7] = fma(unpack4_s3_raw(lo.y >> 24u, hi >> 28u), sc, zc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 h0, w0, w1, w2, w3;
            simdgroup_load(h0, &sh_h[0][ks], 40u);
            simdgroup_load(w0, &sh_w[ks][col_sg +  0u], 136u);
            simdgroup_load(w1, &sh_w[ks][col_sg +  8u], 136u);
            simdgroup_load(w2, &sh_w[ks][col_sg + 16u], 136u);
            simdgroup_load(w3, &sh_w[ks][col_sg + 24u], 136u);
            simdgroup_multiply_accumulate(a00, h0, w0, a00);
            simdgroup_multiply_accumulate(a01, h0, w1, a01);
            simdgroup_multiply_accumulate(a02, h0, w2, a02);
            simdgroup_multiply_accumulate(a03, h0, w3, a03);
            if (FC_B > 8u) {
                simdgroup_half8x8 h1;
                simdgroup_load(h1, &sh_h[8][ks], 40u);
                simdgroup_multiply_accumulate(a10, h1, w0, a10);
                simdgroup_multiply_accumulate(a11, h1, w1, a11);
                simdgroup_multiply_accumulate(a12, h1, w2, a12);
                simdgroup_multiply_accumulate(a13, h1, w3, a13);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(a00, &sh_c[0][col_sg +  0u], 128u);
    simdgroup_store(a01, &sh_c[0][col_sg +  8u], 128u);
    simdgroup_store(a02, &sh_c[0][col_sg + 16u], 128u);
    simdgroup_store(a03, &sh_c[0][col_sg + 24u], 128u);
    if (FC_B > 8u) {
        simdgroup_store(a10, &sh_c[8][col_sg +  0u], 128u);
        simdgroup_store(a11, &sh_c[8][col_sg +  8u], 128u);
        simdgroup_store(a12, &sh_c[8][col_sg + 16u], 128u);
        simdgroup_store(a13, &sh_c[8][col_sg + 24u], 128u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < FC_B; ++b) {
        y_part[base_p + uint64_t(b) * uint64_t(H) + tid] = sh_c[b][tid];
    }
#endif
}

kernel void gemv_s2_g128(
    device const uint*   w_q   [[buffer(0)]],
    device const half2*  w_sz  [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant MatPC&      pc    [[buffer(4)]],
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

    uint nu2 = pc.K >> 5u; // 32-weight uint2s per row
    uint ns  = pc.K >> 7u;
    device const uint2* q_base = (device const uint2*)(w_q + (pc.q_off << 2u));
    device const uint2* q0 = q_base + uint64_t(r0) * uint64_t(nu2);
    device const uint2* q1 = q_base + uint64_t(r1) * uint64_t(nu2);
    device const uint2* q2 = q_base + uint64_t(r2) * uint64_t(nu2);
    device const uint2* q3 = q_base + uint64_t(r3) * uint64_t(nu2);
    device const half2* s_base = w_sz + pc.s_off;
    device const half2* s0 = s_base + uint64_t(r0) * uint64_t(ns);
    device const half2* s1 = s_base + uint64_t(r1) * uint64_t(ns);
    device const half2* s2 = s_base + uint64_t(r2) * uint64_t(ns);
    device const half2* s3 = s_base + uint64_t(r3) * uint64_t(ns);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint u = simd_lane; u < nu2; u += 32u) {
        uint u8 = u * 8u;
        float4 f0 = x_v4[u8 + 0u], f1 = x_v4[u8 + 1u], f2 = x_v4[u8 + 2u], f3 = x_v4[u8 + 3u];
        float4 f4 = x_v4[u8 + 4u], f5 = x_v4[u8 + 5u], f6 = x_v4[u8 + 6u], f7 = x_v4[u8 + 7u];
        half4 x0 = half4(f0), x1 = half4(f1), x2 = half4(f2), x3 = half4(f3);
        half4 x4 = half4(f4), x5 = half4(f5), x6 = half4(f6), x7 = half4(f7);
        float4 fs = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
        float sx = (fs.x + fs.y) + (fs.z + fs.w);
        uint g = u >> 2u;

        { uint2 w = q0[u]; half2 sz = s0[g]; float sc = float(sz.x); a0 = fma(dot_s2_16(w.x, x0, x1, x2, x3) + dot_s2_16(w.y, x4, x5, x6, x7), sc, fma(sx, fma(2.0f, sc, float(sz.y)), a0)); }
        { uint2 w = q1[u]; half2 sz = s1[g]; float sc = float(sz.x); a1 = fma(dot_s2_16(w.x, x0, x1, x2, x3) + dot_s2_16(w.y, x4, x5, x6, x7), sc, fma(sx, fma(2.0f, sc, float(sz.y)), a1)); }
        { uint2 w = q2[u]; half2 sz = s2[g]; float sc = float(sz.x); a2 = fma(dot_s2_16(w.x, x0, x1, x2, x3) + dot_s2_16(w.y, x4, x5, x6, x7), sc, fma(sx, fma(2.0f, sc, float(sz.y)), a2)); }
        { uint2 w = q3[u]; half2 sz = s3[g]; float sc = float(sz.x); a3 = fma(dot_s2_16(w.x, x0, x1, x2, x3) + dot_s2_16(w.y, x4, x5, x6, x7), sc, fma(sx, fma(2.0f, sc, float(sz.y)), a3)); }
    }
    a0 = simd_sum(a0) * pc.scale_out;
    a1 = simd_sum(a1) * pc.scale_out;
    a2 = simd_sum(a2) * pc.scale_out;
    a3 = simd_sum(a3) * pc.scale_out;
    if (simd_lane == 0u) {
        uint o0 = pc.y_row_off + row0;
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

// Batched S2_G128 GEMM (B=2..16): Metal 4 matmul2d (64 rows/TG, 256t double-buffered) + Metal 3 fallback (32 rows/TG, 128t)
kernel void gemm_s2_g128(
    device const uint*   w_q   [[buffer(0)]],
    device const half2*  w_sz  [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant MatPC&      pc    [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
#if __METAL_VERSION__ >= 400
    (void)simd_lane; (void)simd_id;
    uint row_base = wgid * 64u;
    if (row_base >= pc.M || pc.K == 0u) return;

    alignas(16) threadgroup half sh_w[2][64][64];
    alignas(16) threadgroup half sh_x[2][16][64];

    uint load_b  = tid >> 4u;
    uint load_k4 = tid & 15u;
    uint ngrp = pc.K >> 7u;
    uint n16  = pc.K >> 4u;
    uint xs   = pc.x_stride >> 2u;

    uint r_loc = tid >> 2u;
    uint q16   = tid & 3u;
    uint safe_row = min(row_base + r_loc, pc.M - 1u);

    device const uint*  q_r  = (w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const half2* sz_r = w_sz + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);
    threadgroup half4* wp0 = (threadgroup half4*)(&sh_w[0][r_loc][q16 * 16u]);
    threadgroup half4* wp1 = (threadgroup half4*)(&sh_w[1][r_loc][q16 * 16u]);

    if (FC_B <= 8u) {
        if (FC_B < 8u && load_b >= FC_B && load_b < 8u) {
            *(threadgroup half4*)(&sh_x[0][load_b][load_k4 * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[1][load_b][load_k4 * 4u]) = half4(0.0h);
        }
        constexpr auto desc = matmul2d_descriptor(8, 64, 64, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto X0 = tensor<threadgroup half, extents<int32_t, 64, 8>, tensor_inline>(&sh_x[0][0][0], extents<int32_t, 64, 8>());
        auto X1 = tensor<threadgroup half, extents<int32_t, 64, 8>, tensor_inline>(&sh_x[1][0][0], extents<int32_t, 64, 8>());
        auto W0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&sh_w[0][0][0], extents<int32_t, 64, 64>());
        auto W1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&sh_w[1][0][0], extents<int32_t, 64, 64>());
        auto cT = op.get_destination_cooperative_tensor<decltype(X0), decltype(W0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        for (uint g = 0u; g < ngrp; ++g) {
            half2 sz = sz_r[g];
            half4 sc4 = half4(sz.x);
            half4 zc4 = half4(half(fma(2.0f, float(sz.x), float(sz.y))));

            if (load_b < FC_B) {
                *(threadgroup half4*)(&sh_x[0][load_b][load_k4 * 4u]) = half4(x_v4[load_b * xs + g * 32u + load_k4]);
            }
            {
                uint w = q_r[g * 8u + q16];
                wp0[0] = fma(unpack4_s2(w),        sc4, zc4);
                wp0[1] = fma(unpack4_s2(w >>  8u), sc4, zc4);
                wp0[2] = fma(unpack4_s2(w >> 16u), sc4, zc4);
                wp0[3] = fma(unpack4_s2(w >> 24u), sc4, zc4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(X0, W0, cT);

            if (load_b < FC_B) {
                *(threadgroup half4*)(&sh_x[1][load_b][load_k4 * 4u]) = half4(x_v4[load_b * xs + g * 32u + 16u + load_k4]);
            }
            {
                uint w = q_r[g * 8u + 4u + q16];
                wp1[0] = fma(unpack4_s2(w),        sc4, zc4);
                wp1[1] = fma(unpack4_s2(w >>  8u), sc4, zc4);
                wp1[2] = fma(unpack4_s2(w >> 16u), sc4, zc4);
                wp1[3] = fma(unpack4_s2(w >> 24u), sc4, zc4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(X1, W1, cT);
        }

        uint ys = pc.y_stride;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint m = uint(idx[0]);
                uint b = uint(idx[1]);
                uint row_g = row_base + m;
                if (b < FC_B && row_g < pc.M) {
                    float v = cT[i] * pc.scale_out;
                    uint o = b * ys + pc.y_row_off + row_g;
                    if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
                }
            }
        }
    } else {
        if (FC_B < 16u && load_b >= FC_B) {
            *(threadgroup half4*)(&sh_x[0][load_b][load_k4 * 4u]) = half4(0.0h);
            *(threadgroup half4*)(&sh_x[1][load_b][load_k4 * 4u]) = half4(0.0h);
        }
        constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
        auto X0 = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>(&sh_x[0][0][0], extents<int32_t, 64, 16>());
        auto X1 = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>(&sh_x[1][0][0], extents<int32_t, 64, 16>());
        auto W0 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&sh_w[0][0][0], extents<int32_t, 64, 64>());
        auto W1 = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&sh_w[1][0][0], extents<int32_t, 64, 64>());
        auto cT = op.get_destination_cooperative_tensor<decltype(X0), decltype(W0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        for (uint g = 0u; g < ngrp; ++g) {
            half2 sz = sz_r[g];
            half4 sc4 = half4(sz.x);
            half4 zc4 = half4(half(fma(2.0f, float(sz.x), float(sz.y))));

            if (load_b < FC_B) {
                *(threadgroup half4*)(&sh_x[0][load_b][load_k4 * 4u]) = half4(x_v4[load_b * xs + g * 32u + load_k4]);
            }
            {
                uint w = q_r[g * 8u + q16];
                wp0[0] = fma(unpack4_s2(w),        sc4, zc4);
                wp0[1] = fma(unpack4_s2(w >>  8u), sc4, zc4);
                wp0[2] = fma(unpack4_s2(w >> 16u), sc4, zc4);
                wp0[3] = fma(unpack4_s2(w >> 24u), sc4, zc4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(X0, W0, cT);

            if (load_b < FC_B) {
                *(threadgroup half4*)(&sh_x[1][load_b][load_k4 * 4u]) = half4(x_v4[load_b * xs + g * 32u + 16u + load_k4]);
            }
            {
                uint w = q_r[g * 8u + 4u + q16];
                wp1[0] = fma(unpack4_s2(w),        sc4, zc4);
                wp1[1] = fma(unpack4_s2(w >>  8u), sc4, zc4);
                wp1[2] = fma(unpack4_s2(w >> 16u), sc4, zc4);
                wp1[3] = fma(unpack4_s2(w >> 24u), sc4, zc4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(X1, W1, cT);
        }

        uint ys = pc.y_stride;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint m = uint(idx[0]);
                uint b = uint(idx[1]);
                uint row_g = row_base + m;
                if (b < FC_B && row_g < pc.M) {
                    float v = cT[i] * pc.scale_out;
                    uint o = b * ys + pc.y_row_off + row_g;
                    if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
                }
            }
        }
    }
#else
    uint row_base = wgid * 32u;
    if (row_base >= pc.M || pc.K == 0u) return;

    alignas(16) threadgroup half  sh_x[2][16][136];
    alignas(16) threadgroup half  sh_w[4][8][72];
    alignas(16) threadgroup float sh_tmp[4][8][8];
    threadgroup float             sh_sx[2][16];

    {
        uint pad_end = (FC_B > 8u) ? 16u : 8u;
        for (uint b = FC_B; b < pad_end; ++b) {
            sh_x[0][b][tid] = 0.0h;
            sh_x[1][b][tid] = 0.0h;
        }
        if (tid < 16u) { sh_sx[0][tid] = 0.0f; sh_sx[1][tid] = 0.0f; }
    }

    uint ngrp = pc.K >> 7u;
    uint n16  = pc.K >> 4u;
    uint xs   = pc.x_stride >> 2u;

    uint r   = simd_lane >> 2u;
    uint q16 = simd_lane & 3u;
    uint row_g = row_base + simd_id * 8u + r;
    bool row_ok = (row_g < pc.M);
    uint safe_row = min(row_g, pc.M - 1u);

    device const uint*  q_r  = (w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const half2* sz_r = w_sz + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint g = 0u; g < ngrp; ++g) {
        uint buf = g & 1u;
        for (uint b = simd_id; b < FC_B; b += 4u) {
            float4 f = x_v4[b * xs + g * 32u + simd_lane];
            *(threadgroup half4*)(&sh_x[buf][b][simd_lane * 4u]) = half4(f);
            float sx = simd_sum((f.x + f.y) + (f.z + f.w));
            if (simd_lane == 0u) sh_sx[buf][b] = sx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 g_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        // Half 0 (k = 0..63)
        {
            uint w = q_r[g * 8u + q16];
            threadgroup half4* wp = (threadgroup half4*)(&sh_w[simd_id][r][q16 * 16u]);
            wp[0] = unpack4_s2(w);
            wp[1] = unpack4_s2(w >>  8u);
            wp[2] = unpack4_s2(w >> 16u);
            wp[3] = unpack4_s2(w >> 24u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 wm, xm;
            simdgroup_load(wm, &sh_w[simd_id][0][ks], 72u);
            simdgroup_load(xm, &sh_x[buf][0][ks], 136u, ulong2(0), true);
            simdgroup_multiply_accumulate(g_acc0, wm, xm, g_acc0);
            if (FC_B > 8u) {
                simdgroup_load(xm, &sh_x[buf][8][ks], 136u, ulong2(0), true);
                simdgroup_multiply_accumulate(g_acc1, wm, xm, g_acc1);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Half 1 (k = 64..127)
        {
            uint w = q_r[g * 8u + 4u + q16];
            threadgroup half4* wp = (threadgroup half4*)(&sh_w[simd_id][r][q16 * 16u]);
            wp[0] = unpack4_s2(w);
            wp[1] = unpack4_s2(w >>  8u);
            wp[2] = unpack4_s2(w >> 16u);
            wp[3] = unpack4_s2(w >> 24u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 wm, xm;
            simdgroup_load(wm, &sh_w[simd_id][0][ks], 72u);
            simdgroup_load(xm, &sh_x[buf][0][64u + ks], 136u, ulong2(0), true);
            simdgroup_multiply_accumulate(g_acc0, wm, xm, g_acc0);
            if (FC_B > 8u) {
                simdgroup_load(xm, &sh_x[buf][8][64u + ks], 136u, ulong2(0), true);
                simdgroup_multiply_accumulate(g_acc1, wm, xm, g_acc1);
            }
        }

        half2 sz = sz_r[g];
        float sc = float(sz.x);
        float zc = fma(2.0f, sc, float(sz.y));

        simdgroup_store(g_acc0, &sh_tmp[simd_id][0][0], 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        acc0 = fma(sh_tmp[simd_id][r][q16], sc, fma(sh_sx[buf][q16], zc, acc0));
        if (FC_B > 4u) acc1 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, fma(sh_sx[buf][q16 + 4u], zc, acc1));

        if (FC_B > 8u) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(g_acc1, &sh_tmp[simd_id][0][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc2 = fma(sh_tmp[simd_id][r][q16], sc, fma(sh_sx[buf][q16 + 8u], zc, acc2));
            if (FC_B > 12u) acc3 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, fma(sh_sx[buf][q16 + 12u], zc, acc3));
        }
    }

    if (row_ok) {
        uint ys = pc.y_stride;
        uint yr = pc.y_row_off + row_g;
        if (q16 < FC_B) {
            float v = acc0 * pc.scale_out;
            uint o = q16 * ys + yr;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
        if (FC_B > 4u && (q16 + 4u) < FC_B) {
            float v = acc1 * pc.scale_out;
            uint o = (q16 + 4u) * ys + yr;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
        if (FC_B > 8u && (q16 + 8u) < FC_B) {
            float v = acc2 * pc.scale_out;
            uint o = (q16 + 8u) * ys + yr;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
        if (FC_B > 12u && (q16 + 12u) < FC_B) {
            float v = acc3 * pc.scale_out;
            uint o = (q16 + 12u) * ys + yr;
            if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
        }
    }
#endif
}

kernel void lm_head_q4_top(
    device const uint*   w_q      [[buffer(0)]],
    device const half*   w_s      [[buffer(1)]],
    device const float4* x_v4     [[buffer(2)]],
    device float*        out_val  [[buffer(3)]],
    device int*          out_id   [[buffer(4)]],
    constant LmPC&       pc       [[buffer(5)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint wgid                     [[threadgroup_position_in_grid]])
{
    uint nu2 = pc.H >> 4u; // 16-weight uint2s per row
    uint ns  = pc.H >> 6u; // 64-weight groups per row
    uint xs  = pc.H >> 2u;
    device const uint2* q_base = (device const uint2*)(w_q + (pc.q_off << 2u));
    device const half*  s_base = w_s + pc.s_off;

    if (FC_B == 1u) {
        threadgroup float sh_v[8];
        threadgroup int   sh_i[8];
        uint row_base = wgid * 8u;
        if (tid < 8u) {
            uint rg = row_base + tid;
            sh_i[tid] = (rg < pc.V) ? int(rg) : 0;
        }

        // B=1 fast path (optC): 2 rows per simdgroup, uint4 (32w/iter) + pure half4 FMA -> 133.6 GB/s on M5!
        uint row0 = row_base + simd_id * 2u;
        uint row1 = row0 + 1u;
        bool v0 = (row0 < pc.V), v1 = (row1 < pc.V);
        uint sr0 = min(row0, pc.V - 1u);
        uint sr1 = min(row1, pc.V - 1u);
        uint nu4 = pc.H >> 5u; // 32 weights per uint4 (H is multiple of 64)
        device const uint4* q_u4 = (device const uint4*)(w_q + (pc.q_off << 2u));
        device const uint4* q0 = q_u4 + uint64_t(sr0) * uint64_t(nu4);
        device const uint4* q1 = q_u4 + uint64_t(sr1) * uint64_t(nu4);
        device const half*  s0 = s_base + uint64_t(sr0) * uint64_t(ns);
        device const half*  s1 = s_base + uint64_t(sr1) * uint64_t(ns);

        float a0 = 0.0f, a1 = 0.0f;
        for (uint u = simd_lane; u < nu4; u += 32u) {
            uint u8 = u * 8u;
            half4 x0 = half4(x_v4[u8 + 0u]), x1 = half4(x_v4[u8 + 1u]);
            half4 x2 = half4(x_v4[u8 + 2u]), x3 = half4(x_v4[u8 + 3u]);
            half4 x4 = half4(x_v4[u8 + 4u]), x5 = half4(x_v4[u8 + 5u]);
            half4 x6 = half4(x_v4[u8 + 6u]), x7 = half4(x_v4[u8 + 7u]);
            uint g = u >> 1u; // 64-weight group
            uint4 w0 = q0[u];
            half4 acc0 = dot_q4_16_h4_acc(w0.zw, x4, x5, x6, x7, dot_q4_16_h4_acc(w0.xy, x0, x1, x2, x3, half4(0.0h)));
            a0 = fma(float((acc0.x + acc0.y) + (acc0.z + acc0.w)), float(s0[g]), a0);
            uint4 w1 = q1[u];
            half4 acc1 = dot_q4_16_h4_acc(w1.zw, x4, x5, x6, x7, dot_q4_16_h4_acc(w1.xy, x0, x1, x2, x3, half4(0.0h)));
            a1 = fma(float((acc1.x + acc1.y) + (acc1.z + acc1.w)), float(s1[g]), a1);
        }
        float f0 = finish_lm_logit(simd_sum(a0), v0, pc.logit_scale, pc.softcap);
        float f1 = finish_lm_logit(simd_sum(a1), v1, pc.logit_scale, pc.softcap);
        if (simd_lane == 0u) {
            sh_v[simd_id * 2u + 0u] = f0;
            sh_v[simd_id * 2u + 1u] = f1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float b1 = -1e30f, b2 = -1e30f;
            int   i1 = 0, i2 = 0;
            for (uint k = 0u; k < 8u; ++k) {
                float v = sh_v[k];
                int   id = sh_i[k];
                if (v > b1) { b2 = b1; i2 = i1; b1 = v; i1 = id; }
                else if (v > b2) { b2 = v; i2 = id; }
            }
            uint base_o = wgid * 2u;
            out_val[base_o + 0u] = b1; out_id[base_o + 0u] = i1;
            out_val[base_o + 1u] = b2; out_id[base_o + 1u] = i2;
        }
        return;
    }

#if __METAL_VERSION__ >= 400
    // Metal 4 B=2..16 Single-Pass Neural Accelerator LM Head: 64 vocab rows/TG, 10 KB TG mem (3 TGs/core on M5!)
    // Aliases sh_c[16][64] over sh_w[64][64], uses BM=16 NA tile + software prefetch -> ~8.2 ms (87 GB/s) at B=8!
    uint row_base = wgid * 64u;
    if (row_base >= pc.V) return;

    alignas(16) threadgroup half sh_w[64][64]; // 8 KB (reused as sh_c[16][64] = 4 KB in epilogue!)
    alignas(16) threadgroup half sh_x[16][64]; // 2 KB -> 10 KB TOTAL (3 TGs/core!)

    uint load_b  = tid >> 4u; // 0..7
    uint load_k4 = tid & 15u; // 0..15
    uint nu4     = pc.H >> 5u;

    if (FC_B < 8u && load_b >= FC_B) {
        *(threadgroup half4*)(&sh_x[load_b][load_k4 * 4u]) = half4(0.0h);
    }
    if (FC_B < 16u && (load_b + 8u) >= FC_B) {
        *(threadgroup half4*)(&sh_x[load_b + 8u][load_k4 * 4u]) = half4(0.0h);
    }

    uint r_loc  = tid >> 1u; // 0..63
    uint c_half = tid & 1u;  // 0..1
    uint safe_row = min(row_base + r_loc, pc.V - 1u);

    device const uint4* q_r = (device const uint4*)(w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(nu4);
    device const half*  s_r = s_base + uint64_t(safe_row) * uint64_t(ns);
    threadgroup half4* wp = (threadgroup half4*)(&sh_w[r_loc][c_half * 32u]);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto X_t = tensor<threadgroup half, extents<int32_t, 64, 16>, tensor_inline>(&sh_x[0][0], extents<int32_t, 64, 16>());
    auto W_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&sh_w[0][0], extents<int32_t, 64, 64>());
    auto cT = op.get_destination_cooperative_tensor<decltype(X_t), decltype(W_t), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    half4 x0 = (load_b < FC_B) ? half4(x_v4[load_b * xs + load_k4]) : half4(0.0h);
    half4 x1 = (FC_B > 8u && (load_b + 8u) < FC_B) ? half4(x_v4[(load_b + 8u) * xs + load_k4]) : half4(0.0h);
    uint4 w4 = q_r[c_half];
    half  sc = s_r[0];

    for (uint g = 0u; g < ns; ++g) {
        if (load_b < FC_B) {
            *(threadgroup half4*)(&sh_x[load_b][load_k4 * 4u]) = x0;
        }
        if (FC_B > 8u && (load_b + 8u) < FC_B) {
            *(threadgroup half4*)(&sh_x[load_b + 8u][load_k4 * 4u]) = x1;
        }
        half4 sc4 = half4(sc);
        wp[0] = unpack4_q4(w4.x) * sc4;
        wp[1] = unpack4_q4(w4.x >> 16u) * sc4;
        wp[2] = unpack4_q4(w4.y) * sc4;
        wp[3] = unpack4_q4(w4.y >> 16u) * sc4;
        wp[4] = unpack4_q4(w4.z) * sc4;
        wp[5] = unpack4_q4(w4.z >> 16u) * sc4;
        wp[6] = unpack4_q4(w4.w) * sc4;
        wp[7] = unpack4_q4(w4.w >> 16u) * sc4;

        if (g + 1u < ns) {
            uint g1 = g + 1u;
            if (load_b < FC_B) x0 = half4(x_v4[load_b * xs + g1 * 16u + load_k4]);
            if (FC_B > 8u && (load_b + 8u) < FC_B) x1 = half4(x_v4[(load_b + 8u) * xs + g1 * 16u + load_k4]);
            w4 = q_r[g1 * 2u + c_half];
            sc = s_r[g1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(X_t, W_t, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sh_c = (threadgroup float*)(&sh_w[0][0]);
    auto C_t = tensor<threadgroup float, extents<int32_t, 64, 16>, tensor_inline>(sh_c, extents<int32_t, 64, 16>());
    cT.store(C_t);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel Top-2 reduction for each of the 8 sub-blocks of 8 rows x up to 16 batch slots (8*16 = 128 threads!)
    uint sub   = tid >> 4u; // 0..7
    uint b     = tid & 15u; // 0..15
    uint wg8   = wgid * 8u + sub;
    uint n_tg8 = (pc.V + 7u) >> 3u;
    if (b < FC_B && wg8 < n_tg8) {
        float b1 = -1e30f, b2 = -1e30f;
        int   i1 = 0, i2 = 0;
        uint sub_row0 = row_base + sub * 8u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint rg = sub_row0 + k;
            float v = finish_lm_logit(sh_c[b * 64u + sub * 8u + k], rg < pc.V, pc.logit_scale, pc.softcap);
            int   id = (rg < pc.V) ? int(rg) : 0;
            if (v > b1) { b2 = b1; i2 = i1; b1 = v; i1 = id; }
            else if (v > b2) { b2 = v; i2 = id; }
        }
        uint base_o = b * pc.out_stride + wg8 * 2u;
        out_val[base_o + 0u] = b1; out_id[base_o + 0u] = i1;
        out_val[base_o + 1u] = b2; out_id[base_o + 1u] = i2;
    }
#else
    // Metal 3 Fallback: B=2..16 single-pass MMA path (8 vocab rows/TG, all 4 SGs split K, 0 K-loop TG barriers!)
    threadgroup float sh_v[16][8];
    threadgroup int   sh_i[8];
    alignas(16) threadgroup half  sh_x[4][16][72];
    alignas(16) threadgroup half  sh_w[4][8][72];
    alignas(16) threadgroup float sh_tmp[4][8][16];

    uint row_base = wgid * 8u;
    if (tid < 8u) {
        uint rg = row_base + tid;
        sh_i[tid] = (rg < pc.V) ? int(rg) : 0;
    }
    {
        uint pad_end = (FC_B > 8u) ? 16u : 8u;
        for (uint b = FC_B; b < pad_end; ++b) {
            sh_x[simd_id][b][simd_lane]       = 0.0h;
            sh_x[simd_id][b][simd_lane + 32u] = 0.0h;
        }
    }

    uint r   = simd_lane >> 2u; // 0..7
    uint q16 = simd_lane & 3u;  // 0..3
    uint row_g = row_base + r;
    uint safe_row = min(row_g, pc.V - 1u);
    device const uint2* q_r = q_base + uint64_t(safe_row) * uint64_t(nu2);
    device const half*  s_r = s_base + uint64_t(safe_row) * uint64_t(ns);

    uint k4     = simd_lane & 15u; // 0..15
    uint b_half = simd_lane >> 4u; // 0..1

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint g = simd_id; g < ns; g += 4u) {
        for (uint b = b_half; b < FC_B; b += 2u) {
            *(threadgroup half4*)(&sh_x[simd_id][b][k4 * 4u]) = half4(x_v4[b * xs + g * 16u + k4]);
        }
        uint2 w2 = q_r[g * 4u + q16];
        threadgroup half4* wp = (threadgroup half4*)(&sh_w[simd_id][r][q16 * 16u]);
        wp[0] = unpack4_q4(w2.x);
        wp[1] = unpack4_q4(w2.x >> 16u);
        wp[2] = unpack4_q4(w2.y);
        wp[3] = unpack4_q4(w2.y >> 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float sc = float(s_r[g]);
        {
            simdgroup_float8x8 g_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 wm, xm;
                simdgroup_load(wm, &sh_w[simd_id][0][ks], 72u);
                simdgroup_load(xm, &sh_x[simd_id][0][ks], 72u, ulong2(0), true);
                simdgroup_multiply_accumulate(g_acc, wm, xm, g_acc);
            }
            simdgroup_store(g_acc, &sh_tmp[simd_id][0][0], 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc0 = fma(sh_tmp[simd_id][r][q16], sc, acc0);
            if (FC_B > 4u) acc1 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, acc1);
        }
        if (FC_B > 8u) {
            simdgroup_float8x8 g_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 wm, xm;
                simdgroup_load(wm, &sh_w[simd_id][0][ks], 72u);
                simdgroup_load(xm, &sh_x[simd_id][8][ks], 72u, ulong2(0), true);
                simdgroup_multiply_accumulate(g_acc, wm, xm, g_acc);
            }
            simdgroup_store(g_acc, &sh_tmp[simd_id][0][8], 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc2 = fma(sh_tmp[simd_id][r][q16 + 8u], sc, acc2);
            if (FC_B > 12u) acc3 = fma(sh_tmp[simd_id][r][q16 + 12u], sc, acc3);
        }
    }

    sh_tmp[simd_id][r][q16] = acc0;
    if (FC_B > 4u)  sh_tmp[simd_id][r][q16 + 4u]  = acc1;
    if (FC_B > 8u)  sh_tmp[simd_id][r][q16 + 8u]  = acc2;
    if (FC_B > 12u) sh_tmp[simd_id][r][q16 + 12u] = acc3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint rr = tid >> 4u; // 0..7
        uint bb = tid & 15u; // 0..15
        if (bb < FC_B) {
            float tot = (sh_tmp[0][rr][bb] + sh_tmp[1][rr][bb]) + (sh_tmp[2][rr][bb] + sh_tmp[3][rr][bb]);
            sh_v[bb][rr] = finish_lm_logit(tot, (row_base + rr) < pc.V, pc.logit_scale, pc.softcap);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < FC_B) {
        float b1 = -1e30f, b2 = -1e30f;
        int   i1 = 0, i2 = 0;
        for (uint k = 0u; k < 8u; ++k) {
            float v = sh_v[tid][k];
            int   id = sh_i[k];
            if (v > b1) { b2 = b1; i2 = i1; b1 = v; i1 = id; }
            else if (v > b2) { b2 = v; i2 = id; }
        }
        uint base_o = tid * pc.out_stride + wgid * 2u;
        out_val[base_o + 0u] = b1; out_id[base_o + 0u] = i1;
        out_val[base_o + 1u] = b2; out_id[base_o + 1u] = i2;
    }
#endif
}

// 15a. Fast Prefill SoA S3_G128 GEMM (runtime pc.B in 1..64, zero FC variants!)
// Dispatch: ((M + gemm_s3_pf64_mtile - 1) / gemm_s3_pf64_mtile, 1, 1) x gemm_s3_pf64_tpg threads
kernel void gemm_s3_g128_pf64(
    device const uint*   w_q   [[buffer(0)]],
    device const half2*  w_sz  [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant MatPC&      pc    [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
    uint B = min(pc.B, 64u);
#if __METAL_VERSION__ >= 400
    (void)simd_lane;
    uint row_base = wgid * 128u;
    uint ngrp = pc.K >> 7u;
    if (row_base >= pc.M || ngrp == 0u || B == 0u) return;

    alignas(16) threadgroup half sh_w[128][64]; // 16 KB
    alignas(16) threadgroup half sh_x[64][64];  // 8 KB -> 24 KB total

    uint load_b0 = tid >> 4u; // 0..15
    uint load_k4 = tid & 15u; // 0..15
    uint xs      = pc.x_stride >> 2u;

    uint r_loc  = tid >> 1u; // 0..127
    uint c_half = tid & 1u;  // 0..1 (32 weights per thread)
    uint safe_row = min(row_base + r_loc, pc.M - 1u);
    uint n32 = pc.K >> 5u;

    device const uint2* lo_r = (device const uint2*)(w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(n32);
    device const uint*  hi_r = (w_q + (pc.hi_off << 2u)) + uint64_t(safe_row) * uint64_t(n32);
    device const half2* sz_r = w_sz + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);
    threadgroup half4* wp = (threadgroup half4*)(&sh_w[r_loc][c_half * 32u]);

    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        uint bb = load_b0 + s * 16u;
        if (bb >= B) *(threadgroup half4*)(&sh_x[bb][load_k4 * 4u]) = half4(0.0h);
    }

    uint b_off = (simd_id >> 2u) * 32u; // 0 or 32
    uint m_off = (simd_id & 3u) * 32u;  // 0, 32, 64, 96

    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto X_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(&sh_x[b_off][0], extents<int32_t, 64, 32>());
    auto W_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(&sh_w[m_off][0], extents<int32_t, 64, 32>());
    auto cT = op.get_destination_cooperative_tensor<decltype(X_t), decltype(W_t), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint g = 0u; g < ngrp; ++g) {
        half2 sz = sz_r[g];
        half4 sc4 = half4(sz.x), zc4 = half4(sz.y);

        for (uint h = 0u; h < 2u; ++h) {
            uint k_off = g * 32u + h * 16u + load_k4;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                uint bb = load_b0 + s * 16u;
                if (bb < B) *(threadgroup half4*)(&sh_x[bb][load_k4 * 4u]) = half4(x_v4[bb * xs + k_off]);
            }
            uint idx = g * 4u + h * 2u + c_half;
            uint2 lo = lo_r[idx];
            uint  hi = hi_r[idx];
            wp[0] = fma(unpack4_s3_magic(lo.x,        hi       ), sc4, zc4);
            wp[1] = fma(unpack4_s3_magic(lo.x >>  8u, hi >>  4u), sc4, zc4);
            wp[2] = fma(unpack4_s3_magic(lo.x >> 16u, hi >>  8u), sc4, zc4);
            wp[3] = fma(unpack4_s3_magic(lo.x >> 24u, hi >> 12u), sc4, zc4);
            wp[4] = fma(unpack4_s3_magic(lo.y,        hi >> 16u), sc4, zc4);
            wp[5] = fma(unpack4_s3_magic(lo.y >>  8u, hi >> 20u), sc4, zc4);
            wp[6] = fma(unpack4_s3_magic(lo.y >> 16u, hi >> 24u), sc4, zc4);
            wp[7] = fma(unpack4_s3_magic(lo.y >> 24u, hi >> 28u), sc4, zc4);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (b_off < B) op.run(X_t, W_t, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint ys = pc.y_stride;
    if (b_off < B) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint m = m_off + uint(idx[0]);
                uint b = b_off + uint(idx[1]);
                uint row_g = row_base + m;
                if (b < B && row_g < pc.M) {
                    float v = cT[i] * pc.scale_out;
                    uint o = b * ys + pc.y_row_off + row_g;
                    if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
                }
            }
        }
    }
#else
    uint row_base = wgid * 32u;
    uint ngrp = pc.K >> 7u;
    if (row_base >= pc.M || ngrp == 0u || B == 0u) return;

    alignas(16) threadgroup half  sh_x[16][136];
    alignas(16) threadgroup half  sh_w[4][8][72];
    alignas(16) threadgroup float sh_tmp[4][8][8];
    threadgroup float             sh_sx[16];

    uint n16  = pc.K >> 4u;
    uint xs   = pc.x_stride >> 2u;
    uint r    = simd_lane >> 2u;
    uint q16  = simd_lane & 3u;
    uint row_g = row_base + simd_id * 8u + r;
    bool row_ok = (row_g < pc.M);
    uint safe_row = min(row_g, pc.M - 1u);

    device const uint*   lo_r = (w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const ushort* hi_r = (device const ushort*)(w_q + (pc.hi_off << 2u)) + uint64_t(safe_row) * uint64_t(n16);
    device const half2*  sz_r = w_sz + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);

    for (uint b0 = 0u; b0 < B; b0 += 16u) {
        uint b_cnt = min(16u, B - b0);
        for (uint b = b_cnt; b < 16u; ++b) sh_x[b][tid] = 0.0h;
        if (tid < 16u) sh_sx[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint g = 0u; g < ngrp; ++g) {
            for (uint b = simd_id; b < b_cnt; b += 4u) {
                float4 f = x_v4[(b0 + b) * xs + g * 32u + simd_lane];
                *(threadgroup half4*)(&sh_x[b][simd_lane * 4u]) = half4(f);
                float sx = simd_sum((f.x + f.y) + (f.z + f.w));
                if (simd_lane == 0u) sh_sx[b] = sx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 g_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 g_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint h = 0u; h < 2u; ++h) {
                uint idx = g * 8u + h * 4u + q16;
                uint lo_u = lo_r[idx], hi_u = uint(hi_r[idx]);
                threadgroup half4* wp = (threadgroup half4*)(&sh_w[simd_id][r][q16 * 16u]);
                wp[0] = unpack4_s3(lo_u,        hi_u);
                wp[1] = unpack4_s3(lo_u >>  8u, hi_u >>  4u);
                wp[2] = unpack4_s3(lo_u >> 16u, hi_u >>  8u);
                wp[3] = unpack4_s3(lo_u >> 24u, hi_u >> 12u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 64u; ks += 8u) {
                    simdgroup_half8x8 wm, xm;
                    simdgroup_load(wm, &sh_w[simd_id][0][ks], 72u);
                    simdgroup_load(xm, &sh_x[0][h * 64u + ks], 136u, ulong2(0), true);
                    simdgroup_multiply_accumulate(g_acc0, wm, xm, g_acc0);
                    if (b_cnt > 8u) {
                        simdgroup_load(xm, &sh_x[8][h * 64u + ks], 136u, ulong2(0), true);
                        simdgroup_multiply_accumulate(g_acc1, wm, xm, g_acc1);
                    }
                }
                if (h == 0u) simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            half2 sz = sz_r[g];
            float sc = float(sz.x), zc = fma(4.0f, sc, float(sz.y));
            simdgroup_store(g_acc0, &sh_tmp[simd_id][0][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc0 = fma(sh_tmp[simd_id][r][q16], sc, fma(sh_sx[q16], zc, acc0));
            if (b_cnt > 4u) acc1 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, fma(sh_sx[q16 + 4u], zc, acc1));
            if (b_cnt > 8u) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_store(g_acc1, &sh_tmp[simd_id][0][0], 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                acc2 = fma(sh_tmp[simd_id][r][q16], sc, fma(sh_sx[q16 + 8u], zc, acc2));
                if (b_cnt > 12u) acc3 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, fma(sh_sx[q16 + 12u], zc, acc3));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_ok) {
            uint ys = pc.y_stride, yr = pc.y_row_off + row_g;
            if (q16 < b_cnt)        { float v = acc0 * pc.scale_out; uint o = (b0 + q16       ) * ys + yr; if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v; }
            if ((q16 +  4u) < b_cnt){ float v = acc1 * pc.scale_out; uint o = (b0 + q16 +  4u ) * ys + yr; if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v; }
            if ((q16 +  8u) < b_cnt){ float v = acc2 * pc.scale_out; uint o = (b0 + q16 +  8u ) * ys + yr; if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v; }
            if ((q16 + 12u) < b_cnt){ float v = acc3 * pc.scale_out; uint o = (b0 + q16 + 12u ) * ys + yr; if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v; }
        }
    }
#endif
}

// 15b. Fast Prefill Q4_G64 GEMM (runtime pc.B in 1..64, zero FC variants!)
// Dispatch: ((M + gemm_q4_pf64_mtile - 1) / gemm_q4_pf64_mtile, 1, 1) x gemm_q4_pf64_tpg threads
kernel void gemm_q4_g64_pf64(
    device const uint*   w_q   [[buffer(0)]],
    device const half*   w_s   [[buffer(1)]],
    device const float4* x_v4  [[buffer(2)]],
    device float*        y_out [[buffer(3)]],
    constant MatPC&      pc    [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint wgid                  [[threadgroup_position_in_grid]])
{
    uint B = min(pc.B, 64u);
#if __METAL_VERSION__ >= 400
    (void)simd_lane;
    uint row_base = wgid * 64u;
    if (row_base >= pc.M || pc.K == 0u || B == 0u) return;

    alignas(16) threadgroup half sh_w[2][64][32]; // 8 KB
    alignas(16) threadgroup half sh_x[2][64][32]; // 8 KB -> 16 KB ping-pong (2 TGs/core!)

    uint load_b0 = tid >> 3u; // 0..31
    uint load_k4 = tid & 7u;  // 0..7
    uint xs      = pc.x_stride >> 2u;

    uint r_loc = tid >> 2u; // 0..63
    uint q4    = tid & 3u;  // 0..3 (8 weights = 1 uint per thread)
    uint safe_row = min(row_base + r_loc, pc.M - 1u);
    uint ngrp = pc.K >> 6u;
    uint nu1  = pc.K >> 3u;

    device const uint* q_r = (w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(nu1);
    device const half* s_r = w_s + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);
    threadgroup half4* wp0 = (threadgroup half4*)(&sh_w[0][r_loc][q4 * 8u]);
    threadgroup half4* wp1 = (threadgroup half4*)(&sh_w[1][r_loc][q4 * 8u]);

    if (load_b0       >= B) { *(threadgroup half4*)(&sh_x[0][load_b0      ][load_k4 * 4u]) = half4(0.0h); *(threadgroup half4*)(&sh_x[1][load_b0      ][load_k4 * 4u]) = half4(0.0h); }
    if (load_b0 + 32u >= B) { *(threadgroup half4*)(&sh_x[0][load_b0 + 32u][load_k4 * 4u]) = half4(0.0h); *(threadgroup half4*)(&sh_x[1][load_b0 + 32u][load_k4 * 4u]) = half4(0.0h); }

    uint b_off = (simd_id >> 2u) * 32u; // 0 or 32
    uint m_off = (simd_id & 3u) * 16u;  // 0, 16, 32, 48

    constexpr auto desc = matmul2d_descriptor(32, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto X0 = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(&sh_x[0][b_off][0], extents<int32_t, 32, 32>());
    auto X1 = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(&sh_x[1][b_off][0], extents<int32_t, 32, 32>());
    auto W0 = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>(&sh_w[0][m_off][0], extents<int32_t, 32, 16>());
    auto W1 = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>(&sh_w[1][m_off][0], extents<int32_t, 32, 16>());
    auto cT = op.get_destination_cooperative_tensor<decltype(X0), decltype(W0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint g = 0u; g < ngrp; ++g) {
        half4 sc4 = half4(s_r[g]);
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            uint k_off = g * 16u + h * 8u + load_k4;
            if (load_b0       < B) *(threadgroup half4*)(&sh_x[h][load_b0      ][load_k4 * 4u]) = half4(x_v4[(load_b0      ) * xs + k_off]);
            if (load_b0 + 32u < B) *(threadgroup half4*)(&sh_x[h][load_b0 + 32u][load_k4 * 4u]) = half4(x_v4[(load_b0 + 32u) * xs + k_off]);
            uint w = q_r[g * 8u + h * 4u + q4];
            threadgroup half4* wp = (h == 0u) ? wp0 : wp1;
            wp[0] = unpack4_q4(w) * sc4;
            wp[1] = unpack4_q4(w >> 16u) * sc4;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (b_off < B) {
                if (h == 0u) op.run(X0, W0, cT); else op.run(X1, W1, cT);
            }
        }
    }

    uint ys = pc.y_stride;
    if (b_off < B) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint m = m_off + uint(idx[0]);
                uint b = b_off + uint(idx[1]);
                uint row_g = row_base + m;
                if (b < B && row_g < pc.M) {
                    float v = cT[i] * pc.scale_out;
                    uint o = b * ys + pc.y_row_off + row_g;
                    if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v;
                }
            }
        }
    }
#else
    uint row_base = wgid * 32u;
    if (row_base >= pc.M || pc.K == 0u || B == 0u) return;

    alignas(16) threadgroup half  sh_x[16][72];
    alignas(16) threadgroup half  sh_w[4][8][72];
    alignas(16) threadgroup float sh_tmp[4][8][8];

    uint ngrp = pc.K >> 6u;
    uint nu2  = pc.K >> 4u;
    uint xs   = pc.x_stride >> 2u;
    uint r    = simd_lane >> 2u;
    uint q16  = simd_lane & 3u;
    uint row_g = row_base + simd_id * 8u + r;
    bool row_ok = (row_g < pc.M);
    uint safe_row = min(row_g, pc.M - 1u);

    device const uint2* q_r = (device const uint2*)(w_q + (pc.q_off << 2u)) + uint64_t(safe_row) * uint64_t(nu2);
    device const half*  s_r = w_s + pc.s_off + uint64_t(safe_row) * uint64_t(ngrp);
    uint load_b  = tid >> 4u;
    uint load_k4 = tid & 15u;

    for (uint b0 = 0u; b0 < B; b0 += 16u) {
        uint b_cnt = min(16u, B - b0);
        if (tid < 64u) {
            for (uint b = b_cnt; b < 16u; ++b) sh_x[b][tid] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint g = 0u; g < ngrp; ++g) {
            if (load_b < b_cnt) {
                *(threadgroup half4*)(&sh_x[load_b][load_k4 * 4u]) = half4(x_v4[(b0 + load_b) * xs + g * 16u + load_k4]);
            }
            if ((load_b + 8u) < b_cnt) {
                *(threadgroup half4*)(&sh_x[load_b + 8u][load_k4 * 4u]) = half4(x_v4[(b0 + load_b + 8u) * xs + g * 16u + load_k4]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint2 w2 = q_r[g * 4u + q16];
            threadgroup half4* wp = (threadgroup half4*)(&sh_w[simd_id][r][q16 * 16u]);
            wp[0] = unpack4_q4(w2.x);
            wp[1] = unpack4_q4(w2.x >> 16u);
            wp[2] = unpack4_q4(w2.y);
            wp[3] = unpack4_q4(w2.y >> 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float sc = float(s_r[g]);
            {
                simdgroup_float8x8 g_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (uint ks = 0u; ks < 64u; ks += 8u) {
                    simdgroup_half8x8 wm, xm;
                    simdgroup_load(wm, &sh_w[simd_id][0][ks], 72u);
                    simdgroup_load(xm, &sh_x[0][ks], 72u, ulong2(0), true);
                    simdgroup_multiply_accumulate(g_acc, wm, xm, g_acc);
                }
                simdgroup_store(g_acc, &sh_tmp[simd_id][0][0], 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                acc0 = fma(sh_tmp[simd_id][r][q16], sc, acc0);
                if (b_cnt > 4u) acc1 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, acc1);
            }
            if (b_cnt > 8u) {
                simdgroup_float8x8 g_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (uint ks = 0u; ks < 64u; ks += 8u) {
                    simdgroup_half8x8 wm, xm;
                    simdgroup_load(wm, &sh_w[simd_id][0][ks], 72u);
                    simdgroup_load(xm, &sh_x[8][ks], 72u, ulong2(0), true);
                    simdgroup_multiply_accumulate(g_acc, wm, xm, g_acc);
                }
                simdgroup_store(g_acc, &sh_tmp[simd_id][0][0], 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                acc2 = fma(sh_tmp[simd_id][r][q16], sc, acc2);
                if (b_cnt > 12u) acc3 = fma(sh_tmp[simd_id][r][q16 + 4u], sc, acc3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_ok) {
            uint ys = pc.y_stride, yr = pc.y_row_off + row_g;
            if (q16 < b_cnt)        { float v = acc0 * pc.scale_out; uint o = (b0 + q16       ) * ys + yr; if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v; }
            if ((q16 +  4u) < b_cnt){ float v = acc1 * pc.scale_out; uint o = (b0 + q16 +  4u ) * ys + yr; if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v; }
            if ((q16 +  8u) < b_cnt){ float v = acc2 * pc.scale_out; uint o = (b0 + q16 +  8u ) * ys + yr; if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v; }
            if ((q16 + 12u) < b_cnt){ float v = acc3 * pc.scale_out; uint o = (b0 + q16 + 12u ) * ys + yr; if (pc.add_mode != 0u) y_out[o] += v; else y_out[o] = v; }
        }
    }
#endif
}

// 15c. Fast Prefill Split-K Transposed S3_G128 Down-Proj (runtime pc.B in 1..64, dense & sparse)
// Pass 1: computes partial y_part[split_k, pc.B, H]; Pass 2 uses existing reduce_fwht128_batch!
// Dispatch: (H / 128, split_k, 1) x down_t_pf64_tpg threads (256 on Metal 4, 128 on fallback)
kernel void gemm_s3_down_T_pf64(
    device const uint*        w_q        [[buffer(0)]],
    device const half2*       w_sz       [[buffer(1)]],
    device const float*       h_in       [[buffer(2)]],
    device float*             y_part     [[buffer(3)]],
    device const uint*        active_ids [[buffer(4)]],
    constant DownBatchPartPC& pc         [[buffer(5)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint simd_lane                       [[thread_index_in_simdgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]],
    uint2 wgid                           [[threadgroup_position_in_grid]])
{
    uint H = pc.H;
    uint B = min(pc.B, 64u);
    uint ngrp = H >> 7u;
    uint col_grp = wgid.x;
    uint part    = wgid.y;
    if (col_grp >= ngrp || part >= pc.split_k || pc.M == 0u || B == 0u) return;

    uint n_act = (pc.use_ids != 0u) ? pc.k_act : ((pc.k_act > 0u) ? min(pc.k_act, pc.M) : pc.M);
    uint k_per = ((n_act + pc.split_k - 1u) / pc.split_k + 31u) & ~31u;
    uint k_beg = part * k_per;
    uint k_end = min(k_beg + k_per, n_act);

    uint64_t base_p = uint64_t(part) * uint64_t(B) * uint64_t(H) + uint64_t(col_grp) * 128u;
    if (k_beg >= k_end) {
        if (tid < 128u) {
            for (uint b = 0u; b < B; ++b) y_part[base_p + uint64_t(b) * uint64_t(H) + tid] = 0.0f;
        }
        return;
    }

#if __METAL_VERSION__ >= 400
    (void)simd_lane;
    uint n16 = H >> 4u;
    device const uint*   lo_base = w_q + (pc.q_off << 2u);
    device const ushort* hi_base = (device const ushort*)(w_q + (pc.hi_off << 2u));
    device const half2*  s_base  = w_sz + pc.s_off;

    alignas(16) threadgroup half sh_w[4][32][32]; // 8 KB (contiguous 32x32 per N-quarter!)
    alignas(16) threadgroup half sh_h[64][32];    // 4 KB -> 12 KB total (2 TGs/core!)

    uint k_loc = tid >> 3u; // 0..31
    uint c16   = tid & 7u;  // 0..7
    uint col16_off = col_grp * 8u + c16;
    uint w_qtr = c16 >> 1u;        // 0..3
    uint w_off = (c16 & 1u) * 16u; // 0 or 16

    uint hb0 = tid >> 3u;       // 0..31
    uint hk4 = (tid & 7u) * 4u; // 0..28
    if (hb0       >= B) *(threadgroup half4*)(&sh_h[hb0      ][hk4]) = half4(0.0h);
    if (hb0 + 32u >= B) *(threadgroup half4*)(&sh_h[hb0 + 32u][hk4]) = half4(0.0h);

    threadgroup half4* wp = (threadgroup half4*)(&sh_w[w_qtr][k_loc][w_off]);

    uint b_off = (simd_id >> 2u) * 32u; // 0 or 32
    uint n_qtr = simd_id & 3u;          // 0..3

    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto H_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(&sh_h[b_off][0], extents<int32_t, 32, 32>());
    auto W_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(&sh_w[n_qtr][0][0], extents<int32_t, 32, 32>());
    auto cT = op.get_destination_cooperative_tensor<decltype(H_t), decltype(W_t), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    bool aligned4 = ((n_act & 3u) == 0u);
    device const float4* h_v4 = (device const float4*)h_in;
    uint n_act4 = n_act >> 2u;
    uint ntiles = (k_end - k_beg + 31u) >> 5u;

    for (uint kt = 0u; kt < ntiles; ++kt) {
        uint kb = k_beg + kt * 32u;
        uint gk = kb + hk4;
        if (aligned4 && gk + 3u < k_end) {
            uint gk4 = gk >> 2u;
            if (hb0       < B) *(threadgroup half4*)(&sh_h[hb0      ][hk4]) = half4(h_v4[(hb0      ) * n_act4 + gk4]);
            if (hb0 + 32u < B) *(threadgroup half4*)(&sh_h[hb0 + 32u][hk4]) = half4(h_v4[(hb0 + 32u) * n_act4 + gk4]);
        } else {
            for (uint s = 0u; s < 2u; ++s) {
                uint bb = hb0 + s * 32u;
                if (bb < B) {
                    uint off = bb * n_act + gk;
                    half4 r = half4(0.0h);
                    if (gk + 0u < k_end) r.x = half(h_in[off + 0u]);
                    if (gk + 1u < k_end) r.y = half(h_in[off + 1u]);
                    if (gk + 2u < k_end) r.z = half(h_in[off + 2u]);
                    if (gk + 3u < k_end) r.w = half(h_in[off + 3u]);
                    *(threadgroup half4*)(&sh_h[bb][hk4]) = r;
                }
            }
        }
        uint rn = kb + k_loc;
        uint lo = 0u, hi = 0u;
        half2 sz = half2(0.0h, 0.0h);
        if (rn < k_end) {
            uint row_orig = (pc.use_ids != 0u) ? min(active_ids[rn], pc.M - 1u) : rn;
            uint64_t wi = uint64_t(row_orig) * uint64_t(n16) + col16_off;
            lo = lo_base[wi];
            hi = uint(hi_base[wi]);
            sz = s_base[uint64_t(row_orig) * uint64_t(ngrp) + col_grp];
        }
        half4 sc = half4(sz.x), zc = half4(sz.y);
        wp[0] = fma(unpack4_s3_magic(lo,        hi       ), sc, zc);
        wp[1] = fma(unpack4_s3_magic(lo >>  8u, hi >>  4u), sc, zc);
        wp[2] = fma(unpack4_s3_magic(lo >> 16u, hi >>  8u), sc, zc);
        wp[3] = fma(unpack4_s3_magic(lo >> 24u, hi >> 12u), sc, zc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b_off < B) op.run(H_t, W_t, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint col_off = n_qtr * 32u;
    if (b_off < B) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = col_off + uint(idx[0]);
                uint b   = b_off + uint(idx[1]);
                if (b < B) y_part[base_p + uint64_t(b) * uint64_t(H) + col] = cT[i];
            }
        }
    }
#else
    (void)simd_lane;
    uint n32 = H >> 5u;
    device const uint2* lo_base = (device const uint2*)(w_q + (pc.q_off << 2u));
    device const uint*  hi_base = w_q + (pc.hi_off << 2u);
    device const half2* s_base  = w_sz + pc.s_off;

    alignas(16) threadgroup half  sh_w[32][136];
    alignas(16) threadgroup half  sh_h[16][40];
    alignas(16) threadgroup float sh_c[16][128];

    uint k_loc = tid >> 2u;
    uint c32   = tid & 3u;
    uint col32_off = col_grp * 4u + c32;
    uint hb  = tid >> 3u;
    uint hk4 = (tid & 7u) * 4u;
    uint col_sg = simd_id * 32u;
    uint ntiles = (k_end - k_beg + 31u) >> 5u;

    for (uint b0 = 0u; b0 < B; b0 += 16u) {
        uint b_cnt = min(16u, B - b0);
        if (hb >= b_cnt) *(threadgroup half4*)(&sh_h[hb][hk4]) = half4(0.0h);

        simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kt = 0u; kt < ntiles; ++kt) {
            uint kb = k_beg + kt * 32u;
            if (hb < b_cnt) {
                uint gk = kb + hk4;
                uint off = (b0 + hb) * n_act + gk;
                half4 hv = half4(0.0h);
                if (gk + 0u < k_end) hv.x = half(h_in[off + 0u]);
                if (gk + 1u < k_end) hv.y = half(h_in[off + 1u]);
                if (gk + 2u < k_end) hv.z = half(h_in[off + 2u]);
                if (gk + 3u < k_end) hv.w = half(h_in[off + 3u]);
                *(threadgroup half4*)(&sh_h[hb][hk4]) = hv;
            }
            uint rn = kb + k_loc;
            uint2 lo = uint2(0u); uint hi = 0u; half2 sz = half2(0.0h, 0.0h);
            if (rn < k_end) {
                uint row_orig = (pc.use_ids != 0u) ? min(active_ids[rn], pc.M - 1u) : rn;
                uint64_t wi = uint64_t(row_orig) * uint64_t(n32) + col32_off;
                lo = lo_base[wi]; hi = hi_base[wi];
                sz = s_base[uint64_t(row_orig) * uint64_t(ngrp) + col_grp];
            }
            half4 sc = half4(sz.x), zc = half4(sz.y);
            threadgroup half4* wp = (threadgroup half4*)(&sh_w[k_loc][c32 * 32u]);
            wp[0] = fma(unpack4_s3_magic(lo.x,        hi       ), sc, zc);
            wp[1] = fma(unpack4_s3_magic(lo.x >>  8u, hi >>  4u), sc, zc);
            wp[2] = fma(unpack4_s3_magic(lo.x >> 16u, hi >>  8u), sc, zc);
            wp[3] = fma(unpack4_s3_magic(lo.x >> 24u, hi >> 12u), sc, zc);
            wp[4] = fma(unpack4_s3_magic(lo.y,        hi >> 16u), sc, zc);
            wp[5] = fma(unpack4_s3_magic(lo.y >>  8u, hi >> 20u), sc, zc);
            wp[6] = fma(unpack4_s3_magic(lo.y >> 16u, hi >> 24u), sc, zc);
            wp[7] = fma(unpack4_s3_magic(lo.y >> 24u, hi >> 28u), sc, zc);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 h0, w0, w1, w2, w3;
                simdgroup_load(h0, &sh_h[0][ks], 40u);
                simdgroup_load(w0, &sh_w[ks][col_sg +  0u], 136u);
                simdgroup_load(w1, &sh_w[ks][col_sg +  8u], 136u);
                simdgroup_load(w2, &sh_w[ks][col_sg + 16u], 136u);
                simdgroup_load(w3, &sh_w[ks][col_sg + 24u], 136u);
                simdgroup_multiply_accumulate(a00, h0, w0, a00);
                simdgroup_multiply_accumulate(a01, h0, w1, a01);
                simdgroup_multiply_accumulate(a02, h0, w2, a02);
                simdgroup_multiply_accumulate(a03, h0, w3, a03);
                if (b_cnt > 8u) {
                    simdgroup_half8x8 h1;
                    simdgroup_load(h1, &sh_h[8][ks], 40u);
                    simdgroup_multiply_accumulate(a10, h1, w0, a10);
                    simdgroup_multiply_accumulate(a11, h1, w1, a11);
                    simdgroup_multiply_accumulate(a12, h1, w2, a12);
                    simdgroup_multiply_accumulate(a13, h1, w3, a13);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(a00, &sh_c[0][col_sg +  0u], 128u);
        simdgroup_store(a01, &sh_c[0][col_sg +  8u], 128u);
        simdgroup_store(a02, &sh_c[0][col_sg + 16u], 128u);
        simdgroup_store(a03, &sh_c[0][col_sg + 24u], 128u);
        if (b_cnt > 8u) {
            simdgroup_store(a10, &sh_c[8][col_sg +  0u], 128u);
            simdgroup_store(a11, &sh_c[8][col_sg +  8u], 128u);
            simdgroup_store(a12, &sh_c[8][col_sg + 16u], 128u);
            simdgroup_store(a13, &sh_c[8][col_sg + 24u], 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0u; b < b_cnt; ++b) {
            y_part[base_p + uint64_t(b0 + b) * uint64_t(H) + tid] = sh_c[b][tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

)MSL";

} // namespace orochi_metal
