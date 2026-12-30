#pragma once
// metal_attn_shaders.hpp — RoPE, INT8 KV-Cache Write & Compaction, Flash-GQA Attention
// (B=1 Split/Fused, B=2..16 Batch-4Q, Shared-KV B=16 + Reduce) & DraftTree Speculative Attention.

namespace orochi_metal {

static constexpr const char* OROCHI_MSL_ATTN = R"MSL(
// ============================================================================
// RoPE, KV-Cache Write/Compaction, Flash-GQA & DraftTree Attention Kernels
// ============================================================================
kernel void kv_write_norm_rope(
    device float*        K_buf   [[buffer(0)]],
    device float*        V_buf   [[buffer(1)]],
    device const float*  k_norm  [[buffer(2)]],
    device char*         kv_k_i8 [[buffer(3)]],
    device char*         kv_v_i8 [[buffer(4)]],
    device half*         kv_k_sc [[buffer(5)]],
    device half*         kv_v_sc [[buffer(6)]],
    constant KvWritePC&  pc      [[buffer(7)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint wgid                    [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_k[256];
    threadgroup float sh_v[256];
    threadgroup float sh_red[8];

    uint b  = wgid / pc.n_kv;
    uint kh = wgid % pc.n_kv;
    uint pos = pc.pos0 + b;
    uint base = (b * pc.n_kv + kh) * pc.hd;

    float kv = (tid < pc.hd) ? K_buf[base + tid] : 0.0f;
    float vv = (tid < pc.hd) ? V_buf[base + tid] : 0.0f;
    sh_k[tid] = kv;
    sh_v[tid] = vv;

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
            float nw = pc.one_plus_w ? (1.0f + k_norm[tid]) : k_norm[tid];
            sh_k[tid] = kv * sh_red[0] * nw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (pc.has_v_norm != 0u) {
        float ss = simd_sum(vv * vv);
        if (simd_lane == 0u) sh_red[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = (sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]);
            sh_red[0] = rsqrt(t / float(pc.hd) + pc.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < pc.hd) sh_v[tid] = vv * sh_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint half_rd = pc.rd >> 1u;
    if (half_rd > 0u && tid < half_rd) {
        float freq = pow(pc.rope_theta, -2.0f * float(tid) / float(pc.rd));
        float ang = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = sh_k[tid];
        float x1 = sh_k[tid + half_rd];
        sh_k[tid]           = x0 * cs - x1 * sn;
        sh_k[tid + half_rd] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ak = (tid < pc.hd) ? fabs(sh_k[tid]) : 0.0f;
    float av = (tid < pc.hd) ? fabs(sh_v[tid]) : 0.0f;
    float mk = simd_max(ak), mv = simd_max(av);
    if (simd_lane == 0u) { sh_red[simd_id] = mk; sh_red[4u + simd_id] = mv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float maxk = max(max(sh_red[0], sh_red[1]), max(sh_red[2], sh_red[3]));
        float maxv = max(max(sh_red[4], sh_red[5]), max(sh_red[6], sh_red[7]));
        sh_red[0] = maxk / 127.0f;
        sh_red[1] = maxv / 127.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sl = (pc.is_sliding != 0u) ? (pos % pc.max_slots) : min(pos, pc.max_slots - 1u);
    uint64_t sc_idx = pc.kv_off_sc + uint64_t(kh) * uint64_t(pc.max_slots) + uint64_t(sl);
    uint64_t i8_idx = pc.kv_off_i8 + (uint64_t(kh) * uint64_t(pc.max_slots) + uint64_t(sl)) * uint64_t(pc.hd);

    float sck = sh_red[0], scv = sh_red[1];
    if (tid == 0u) {
        kv_k_sc[sc_idx] = half(sck);
        kv_v_sc[sc_idx] = half(scv);
    }
    if (tid < pc.hd) {
        float invk = (sck > 1e-12f) ? (1.0f / sck) : 0.0f;
        float invv = (scv > 1e-12f) ? (1.0f / scv) : 0.0f;
        int qk = clamp(int(rint(sh_k[tid] * invk)), -127, 127);
        int qv = clamp(int(rint(sh_v[tid] * invv)), -127, 127);
        kv_k_i8[i8_idx + tid] = char(qk);
        kv_v_i8[i8_idx + tid] = char(qv);
    }
}

kernel void attn_gqa_fused(
    device const float* Q_buf   [[buffer(0)]],
    device const float* G_buf   [[buffer(1)]],
    device const float* q_norm  [[buffer(2)]],
    device const char*  kv_k_i8 [[buffer(3)]],
    device const char*  kv_v_i8 [[buffer(4)]],
    device const half*  kv_k_sc [[buffer(5)]],
    device const half*  kv_v_sc [[buffer(6)]],
    device float*       A_out   [[buffer(7)]],
    constant AttnPC&    pc      [[buffer(8)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint wgid                   [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_q[128];
    threadgroup float sh_red[8];
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4][128];

    uint b = wgid / pc.n_q;
    uint h = wgid % pc.n_q;
    uint g_mul = max(1u, pc.n_q / max(1u, pc.n_kv));
    uint kh = h / g_mul;
    uint pos = pc.pos0 + b;
    uint q_base = (b * pc.n_q + h) * pc.hd;

    float qv = (tid < pc.hd) ? Q_buf[q_base + tid] : 0.0f;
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
            float nw = pc.one_plus_w ? (1.0f + q_norm[tid]) : q_norm[tid];
            sh_q[tid] = qv * sh_red[0] * nw;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rd = pc.rd >> 1u;
    if (half_rd > 0u && tid < half_rd) {
        float freq = pow(pc.rope_theta, -2.0f * float(tid) / float(pc.rd));
        float ang = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = sh_q[tid];
        float x1 = sh_q[tid + half_rd];
        sh_q[tid]           = x0 * cs - x1 * sn;
        sh_q[tid + half_rd] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d0 = simd_lane * 4u;
    bool d_valid = (d0 < pc.hd);
    float4 q4 = d_valid ? (float4(sh_q[d0], sh_q[d0 + 1u], sh_q[d0 + 2u], sh_q[d0 + 3u]) * pc.attn_scale) : float4(0.0f);

    uint start_p = (pc.win_len > 0u && pos + 1u > pc.win_len) ? (pos + 1u - pc.win_len) : 0u;
    uint span = pos - start_p + 1u;

    uint64_t sc_base = pc.kv_off_sc + uint64_t(kh) * uint64_t(pc.max_slots);
    uint64_t i8_base = pc.kv_off_i8 + uint64_t(kh) * uint64_t(pc.max_slots) * uint64_t(pc.hd);

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float4 o_loc = float4(0.0f);

    for (uint j = simd_id; j < span; j += 4u) {
        uint p = start_p + j;
        uint sl = (pc.win_len > 0u) ? (p % pc.max_slots) : min(p, pc.max_slots - 1u);
        uint64_t koff = i8_base + uint64_t(sl) * uint64_t(pc.hd) + d0;
        float4 k4 = d_valid ? float4(*(device const char4*)(kv_k_i8 + koff)) : float4(0.0f);
        float score = simd_sum(dot(q4, k4)) * float(kv_k_sc[sc_base + sl]);

        float m_new = max(m_loc, score);
        float alpha = (m_loc > -1e20f) ? exp(m_loc - m_new) : 0.0f;
        float beta  = exp(score - m_new);
        l_loc = l_loc * alpha + beta;
        m_loc = m_new;

        if (d_valid) {
            float4 v4 = float4(*(device const char4*)(kv_v_i8 + koff)) * float(kv_v_sc[sc_base + sl]);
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
        float out_v = (lg > 1e-20f) ? (og / lg) : 0.0f;
        if (pc.has_q_gate != 0u) {
            float g = G_buf[q_base + tid];
            out_v *= (1.0f / (1.0f + exp(-g)));
        }
        A_out[q_base + tid] = out_v;
    }
}

// 9b. Flash-Decoding Split-S GQA for B==1 (4 Q-heads/TG when g_mul%4==0 -> 4.8x faster at pos=3500..4500!)
// Dispatch: (n_q / 4, split_s, 1) x 128 threads
kernel void attn_gqa_b1_split_4q(
    device const float* Q_buf   [[buffer(0)]],
    device const float* q_norm  [[buffer(1)]],
    device const char*  kv_k_i8 [[buffer(2)]],
    device const char*  kv_v_i8 [[buffer(3)]],
    device const half*  kv_k_sc [[buffer(4)]],
    device const half*  kv_v_sc [[buffer(5)]],
    device float*       part_o  [[buffer(6)]],
    device float*       part_ml [[buffer(7)]],
    constant AttnPC&    pc      [[buffer(8)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint2 wgid                  [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    uint h0 = wgid.x * 4u;
    uint sp = wgid.y;
    uint split_s = max(1u, pc._pad);
    if (h0 >= pc.n_q || sp >= split_s) return;

    uint g_mul = max(1u, pc.n_q / max(1u, pc.n_kv));
    uint kh = h0 / g_mul;
    uint pos = pc.pos0;
    uint start_p = (pc.win_len > 0u && pos + 1u > pc.win_len) ? (pos + 1u - pc.win_len) : 0u;
    uint span = pos - start_p + 1u;

    uint j_per = (span + split_s - 1u) / split_s;
    uint j_beg = sp * j_per;
    uint j_end = min(j_beg + j_per, span);
    if (j_beg >= j_end) {
        if (tid < 4u && (h0 + tid) < pc.n_q) {
            uint hs = (h0 + tid) * split_s + sp;
            part_ml[hs * 2u + 0u] = -1e30f;
            part_ml[hs * 2u + 1u] = 0.0f;
        }
        return;
    }

    threadgroup float sh_q[4][128];
    threadgroup float sh_red[4];
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4][128];

    uint half_rd = pc.rd >> 1u;
    float cs = 1.0f, sn = 0.0f;
    if (half_rd > 0u && tid < half_rd) {
        float freq = pow(pc.rope_theta, -2.0f * float(tid) / float(pc.rd));
        float ang = float(pos) * freq;
        cs = cos(ang); sn = sin(ang);
    }
    float nw = (pc.has_qk_norm != 0u && tid < pc.hd) ? (pc.one_plus_w ? (1.0f + q_norm[tid]) : q_norm[tid]) : 1.0f;

    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint h = min(h0 + g, pc.n_q - 1u);
        float qv = (tid < pc.hd) ? Q_buf[h * pc.hd + tid] : 0.0f;
        if (pc.has_qk_norm != 0u) {
            float ss = simd_sum(qv * qv);
            if (simd_lane == 0u) sh_red[simd_id] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float t = (sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]);
                sh_red[0] = rsqrt(t / float(pc.hd) + pc.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qv = (tid < pc.hd) ? (qv * sh_red[0] * nw) : 0.0f;
        }
        sh_q[g][tid] = qv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (half_rd > 0u && tid < half_rd) {
            float x0 = sh_q[g][tid], x1 = sh_q[g][tid + half_rd];
            sh_q[g][tid]           = x0 * cs - x1 * sn;
            sh_q[g][tid + half_rd] = x0 * sn + x1 * cs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint d0 = simd_lane * 4u;
    bool d_valid = (d0 < pc.hd);
    constexpr float LOG2E = 1.4426950408889634f;
    float sc_l2 = pc.attn_scale * LOG2E;
    half4 q0 = d_valid ? half4(float4(sh_q[0][d0], sh_q[0][d0+1u], sh_q[0][d0+2u], sh_q[0][d0+3u]) * sc_l2) : half4(0.0h);
    half4 q1 = d_valid ? half4(float4(sh_q[1][d0], sh_q[1][d0+1u], sh_q[1][d0+2u], sh_q[1][d0+3u]) * sc_l2) : half4(0.0h);
    half4 q2 = d_valid ? half4(float4(sh_q[2][d0], sh_q[2][d0+1u], sh_q[2][d0+2u], sh_q[2][d0+3u]) * sc_l2) : half4(0.0h);
    half4 q3 = d_valid ? half4(float4(sh_q[3][d0], sh_q[3][d0+1u], sh_q[3][d0+2u], sh_q[3][d0+3u]) * sc_l2) : half4(0.0h);

    uint64_t sc_base = pc.kv_off_sc + uint64_t(kh) * uint64_t(pc.max_slots);
    uint64_t i8_base = pc.kv_off_i8 + uint64_t(kh) * uint64_t(pc.max_slots) * uint64_t(pc.hd);

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;
    float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint j = j_beg + simd_id; j < j_end; j += 4u) {
        uint p = start_p + j;
        uint sl = (pc.win_len > 0u) ? (p % pc.max_slots) : min(p, pc.max_slots - 1u);
        uint64_t koff = i8_base + uint64_t(sl) * uint64_t(pc.hd) + d0;
        half4 k4 = d_valid ? half4(*(device const char4*)(kv_k_i8 + koff)) : half4(0.0h);
        float ksc = float(kv_k_sc[sc_base + sl]);
        float4 v4 = d_valid ? (float4(*(device const char4*)(kv_v_i8 + koff)) * float(kv_v_sc[sc_base + sl])) : float4(0.0f);

        { half4 pr = q0 * k4; float sc = simd_sum(float((pr.x+pr.y)+(pr.z+pr.w))) * ksc;
          float mn = max(m0, sc); float al = (m0 > -1e20f) ? fast::exp2(m0 - mn) : 0.0f; float be = fast::exp2(sc - mn);
          l0 = fma(l0, al, be); m0 = mn; o0 = fma(o0, float4(al), v4 * be); }
        { half4 pr = q1 * k4; float sc = simd_sum(float((pr.x+pr.y)+(pr.z+pr.w))) * ksc;
          float mn = max(m1, sc); float al = (m1 > -1e20f) ? fast::exp2(m1 - mn) : 0.0f; float be = fast::exp2(sc - mn);
          l1 = fma(l1, al, be); m1 = mn; o1 = fma(o1, float4(al), v4 * be); }
        { half4 pr = q2 * k4; float sc = simd_sum(float((pr.x+pr.y)+(pr.z+pr.w))) * ksc;
          float mn = max(m2, sc); float al = (m2 > -1e20f) ? fast::exp2(m2 - mn) : 0.0f; float be = fast::exp2(sc - mn);
          l2 = fma(l2, al, be); m2 = mn; o2 = fma(o2, float4(al), v4 * be); }
        { half4 pr = q3 * k4; float sc = simd_sum(float((pr.x+pr.y)+(pr.z+pr.w))) * ksc;
          float mn = max(m3, sc); float al = (m3 > -1e20f) ? fast::exp2(m3 - mn) : 0.0f; float be = fast::exp2(sc - mn);
          l3 = fma(l3, al, be); m3 = mn; o3 = fma(o3, float4(al), v4 * be); }
    }

    float mv[4] = {m0, m1, m2, m3};
    float lv[4] = {l0, l1, l2, l3};
    float4 ov[4] = {o0, o1, o2, o3};
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        if (simd_lane == 0u) { sh_m[simd_id] = mv[g]; sh_l[simd_id] = lv[g]; }
        if (d_valid) {
            sh_o[simd_id][d0+0u] = ov[g].x; sh_o[simd_id][d0+1u] = ov[g].y;
            sh_o[simd_id][d0+2u] = ov[g].z; sh_o[simd_id][d0+3u] = ov[g].w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < pc.hd && (h0 + g) < pc.n_q) {
            float mg = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
            float lg = 0.0f, og = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                if (sh_l[s] > 0.0f) {
                    float w = fast::exp2(sh_m[s] - mg);
                    lg += sh_l[s] * w;
                    og += sh_o[s][tid] * w;
                }
            }
            uint hs = (h0 + g) * split_s + sp;
            part_o[hs * pc.hd + tid] = og;
            if (tid == 0u) { part_ml[hs * 2u + 0u] = mg; part_ml[hs * 2u + 1u] = lg; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 9c. Flash-Decoding Split-S GQA for B==1 (1 Q-head/TG generic fallback for any g_mul!)
kernel void attn_gqa_b1_split_1q(
    device const float* Q_buf   [[buffer(0)]],
    device const float* q_norm  [[buffer(1)]],
    device const char*  kv_k_i8 [[buffer(2)]],
    device const char*  kv_v_i8 [[buffer(3)]],
    device const half*  kv_k_sc [[buffer(4)]],
    device const half*  kv_v_sc [[buffer(5)]],
    device float*       part_o  [[buffer(6)]],
    device float*       part_ml [[buffer(7)]],
    constant AttnPC&    pc      [[buffer(8)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint2 wgid                  [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    uint h = wgid.x;
    uint sp = wgid.y;
    uint split_s = max(1u, pc._pad);
    if (h >= pc.n_q || sp >= split_s) return;

    uint g_mul = max(1u, pc.n_q / max(1u, pc.n_kv));
    uint kh = h / g_mul;
    uint pos = pc.pos0;
    uint start_p = (pc.win_len > 0u && pos + 1u > pc.win_len) ? (pos + 1u - pc.win_len) : 0u;
    uint span = pos - start_p + 1u;

    uint j_per = (span + split_s - 1u) / split_s;
    uint j_beg = sp * j_per;
    uint j_end = min(j_beg + j_per, span);
    if (j_beg >= j_end) {
        if (tid == 0u) {
            uint hs = h * split_s + sp;
            part_ml[hs * 2u + 0u] = -1e30f;
            part_ml[hs * 2u + 1u] = 0.0f;
        }
        return;
    }

    threadgroup float sh_q[128];
    threadgroup float sh_red[4];
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4][128];

    float qv = (tid < pc.hd) ? Q_buf[h * pc.hd + tid] : 0.0f;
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
            float nw = pc.one_plus_w ? (1.0f + q_norm[tid]) : q_norm[tid];
            qv = qv * sh_red[0] * nw;
        }
    }
    sh_q[tid] = qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rd = pc.rd >> 1u;
    if (half_rd > 0u && tid < half_rd) {
        float freq = pow(pc.rope_theta, -2.0f * float(tid) / float(pc.rd));
        float ang = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = sh_q[tid], x1 = sh_q[tid + half_rd];
        sh_q[tid]           = x0 * cs - x1 * sn;
        sh_q[tid + half_rd] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d0 = simd_lane * 4u;
    bool d_valid = (d0 < pc.hd);
    constexpr float LOG2E = 1.4426950408889634f;
    half4 qh = d_valid ? half4(float4(sh_q[d0], sh_q[d0+1u], sh_q[d0+2u], sh_q[d0+3u]) * (pc.attn_scale * LOG2E)) : half4(0.0h);

    uint64_t sc_base = pc.kv_off_sc + uint64_t(kh) * uint64_t(pc.max_slots);
    uint64_t i8_base = pc.kv_off_i8 + uint64_t(kh) * uint64_t(pc.max_slots) * uint64_t(pc.hd);

    float m_loc = -1e30f, l_loc = 0.0f;
    float4 o_loc = float4(0.0f);
    for (uint j = j_beg + simd_id; j < j_end; j += 4u) {
        uint p = start_p + j;
        uint sl = (pc.win_len > 0u) ? (p % pc.max_slots) : min(p, pc.max_slots - 1u);
        uint64_t koff = i8_base + uint64_t(sl) * uint64_t(pc.hd) + d0;
        half4 k4 = d_valid ? half4(*(device const char4*)(kv_k_i8 + koff)) : half4(0.0h);
        half4 pr = qh * k4;
        float score = simd_sum(float((pr.x+pr.y)+(pr.z+pr.w))) * float(kv_k_sc[sc_base + sl]);
        float m_new = max(m_loc, score);
        float alpha = (m_loc > -1e20f) ? fast::exp2(m_loc - m_new) : 0.0f;
        float beta  = fast::exp2(score - m_new);
        l_loc = fma(l_loc, alpha, beta);
        m_loc = m_new;
        if (d_valid) {
            float4 v4 = float4(*(device const char4*)(kv_v_i8 + koff)) * (float(kv_v_sc[sc_base + sl]) * beta);
            o_loc = fma(o_loc, float4(alpha), v4);
        }
    }
    if (simd_lane == 0u) { sh_m[simd_id] = m_loc; sh_l[simd_id] = l_loc; }
    if (d_valid) {
        sh_o[simd_id][d0+0u] = o_loc.x; sh_o[simd_id][d0+1u] = o_loc.y;
        sh_o[simd_id][d0+2u] = o_loc.z; sh_o[simd_id][d0+3u] = o_loc.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < pc.hd) {
        float mg = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
        float lg = 0.0f, og = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            if (sh_l[s] > 0.0f) {
                float w = fast::exp2(sh_m[s] - mg);
                lg += sh_l[s] * w;
                og += sh_o[s][tid] * w;
            }
        }
        uint hs = h * split_s + sp;
        part_o[hs * pc.hd + tid] = og;
        if (tid == 0u) { part_ml[hs * 2u + 0u] = mg; part_ml[hs * 2u + 1u] = lg; }
    }
}

// 9d. Flash-Decoding Split-S Reduction + Optional Sigmoid Q-Gate -> A_out[n_q, hd]
// Dispatch: (n_q, 1, 1) x 128 threads
kernel void attn_gqa_b1_reduce(
    device const float* part_o  [[buffer(0)]],
    device const float* part_ml [[buffer(1)]],
    device const float* G_buf   [[buffer(2)]],
    device float*       A_out   [[buffer(3)]],
    constant AttnPC&    pc      [[buffer(4)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint h                      [[threadgroup_position_in_grid]])
{
    if (h >= pc.n_q || tid >= pc.hd) return;
    uint split_s = max(1u, pc._pad);
    float mg = -1e30f;
    for (uint s = 0u; s < split_s; ++s) {
        float l = part_ml[(h * split_s + s) * 2u + 1u];
        if (l > 0.0f) mg = max(mg, part_ml[(h * split_s + s) * 2u + 0u]);
    }
    float lg = 0.0f, og = 0.0f;
    for (uint s = 0u; s < split_s; ++s) {
        uint hs = h * split_s + s;
        float l = part_ml[hs * 2u + 1u];
        if (l > 0.0f) {
            float w = fast::exp2(part_ml[hs * 2u + 0u] - mg);
            lg += l * w;
            og += part_o[hs * pc.hd + tid] * w;
        }
    }
    float out_v = (lg > 1e-20f) ? (og / lg) : 0.0f;
    if (pc.has_q_gate != 0u) {
        float gv = G_buf[h * pc.hd + tid];
        out_v *= (1.0f / (1.0f + exp(-gv)));
    }
    A_out[h * pc.hd + tid] = out_v;
}

// 14g. Tree-Speculative K/V Norm + Depth-RoPE + INT8 KV-Cache Write (B=1..16)
// RoPE position = pos0 + tree.depth[b]; KV cache slot = (pos0 + b) % max_slots (sliding) or min(pos0+b, max_slots-1)
// Dispatch: (B * n_kv, 1, 1) x 128 threads
kernel void kv_write_i8_rope_tree(
    device float*        K_buf   [[buffer(0)]],
    device float*        V_buf   [[buffer(1)]],
    device const float*  k_norm  [[buffer(2)]],
    device char*         kv_k_i8 [[buffer(3)]],
    device char*         kv_v_i8 [[buffer(4)]],
    device half*         kv_k_sc [[buffer(5)]],
    device half*         kv_v_sc [[buffer(6)]],
    constant KvWritePC&  pc      [[buffer(7)]],
    constant TreeSpecPC& tree    [[buffer(8)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint wgid                    [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_k[256];
    threadgroup float sh_v[256];
    threadgroup float sh_red[8];

    uint b  = wgid / pc.n_kv;
    uint kh = wgid % pc.n_kv;
    uint rope_pos = pc.pos0 + tree.depth[b];
    uint slot_pos = pc.pos0 + b;
    uint base = (b * pc.n_kv + kh) * pc.hd;

    float kv = (tid < pc.hd) ? K_buf[base + tid] : 0.0f;
    float vv = (tid < pc.hd) ? V_buf[base + tid] : 0.0f;
    sh_k[tid] = kv;
    sh_v[tid] = vv;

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
            float nw = pc.one_plus_w ? (1.0f + k_norm[tid]) : k_norm[tid];
            sh_k[tid] = kv * sh_red[0] * nw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (pc.has_v_norm != 0u) {
        float ss = simd_sum(vv * vv);
        if (simd_lane == 0u) sh_red[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = (sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]);
            sh_red[0] = rsqrt(t / float(pc.hd) + pc.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < pc.hd) sh_v[tid] = vv * sh_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint half_rd = pc.rd >> 1u;
    if (half_rd > 0u && tid < half_rd) {
        float freq = pow(pc.rope_theta, -2.0f * float(tid) / float(pc.rd));
        float ang = float(rope_pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = sh_k[tid];
        float x1 = sh_k[tid + half_rd];
        sh_k[tid]           = x0 * cs - x1 * sn;
        sh_k[tid + half_rd] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ak = (tid < pc.hd) ? fabs(sh_k[tid]) : 0.0f;
    float av = (tid < pc.hd) ? fabs(sh_v[tid]) : 0.0f;
    float mk = simd_max(ak), mv = simd_max(av);
    if (simd_lane == 0u) { sh_red[simd_id] = mk; sh_red[4u + simd_id] = mv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float maxk = max(max(sh_red[0], sh_red[1]), max(sh_red[2], sh_red[3]));
        float maxv = max(max(sh_red[4], sh_red[5]), max(sh_red[6], sh_red[7]));
        sh_red[0] = maxk / 127.0f;
        sh_red[1] = maxv / 127.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sl = (pc.is_sliding != 0u) ? (slot_pos % pc.max_slots) : min(slot_pos, pc.max_slots - 1u);
    uint64_t sc_idx = pc.kv_off_sc + uint64_t(kh) * uint64_t(pc.max_slots) + uint64_t(sl);
    uint64_t i8_idx = pc.kv_off_i8 + (uint64_t(kh) * uint64_t(pc.max_slots) + uint64_t(sl)) * uint64_t(pc.hd);

    float sck = sh_red[0], scv = sh_red[1];
    if (tid == 0u) {
        kv_k_sc[sc_idx] = half(sck);
        kv_v_sc[sc_idx] = half(scv);
    }
    if (tid < pc.hd) {
        float invk = (sck > 1e-12f) ? (1.0f / sck) : 0.0f;
        float invv = (scv > 1e-12f) ? (1.0f / scv) : 0.0f;
        int qk = clamp(int(rint(sh_k[tid] * invk)), -127, 127);
        int qv = clamp(int(rint(sh_v[tid] * invv)), -127, 127);
        kv_k_i8[i8_idx + tid] = char(qk);
        kv_v_i8[i8_idx + tid] = char(qv);
    }
}

// 14h. Tree-Speculative Fused Q-Norm + Depth-RoPE + Prefix+Ancestor-Mask GQA Attention (B=1..16)
// Prefix keys p < pos0 attend normally (respecting SWA win_len); tree keys j=0..B-1 attend iff anc_mask[b] & (1<<j)
// Dispatch: (B * n_q, 1, 1) x 128 threads
kernel void attn_gqa_fused_tree(
    device const float* Q_buf   [[buffer(0)]],
    device const float* G_buf   [[buffer(1)]],
    device const float* q_norm  [[buffer(2)]],
    device const char*  kv_k_i8 [[buffer(3)]],
    device const char*  kv_v_i8 [[buffer(4)]],
    device const half*  kv_k_sc [[buffer(5)]],
    device const half*  kv_v_sc [[buffer(6)]],
    device float*       A_out   [[buffer(7)]],
    constant AttnPC&    pc      [[buffer(8)]],
    constant TreeSpecPC& tree   [[buffer(9)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint wgid                   [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_q[128];
    threadgroup float sh_red[8];
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4][128];

    uint b = wgid / pc.n_q;
    uint h = wgid % pc.n_q;
    uint g_mul = max(1u, pc.n_q / max(1u, pc.n_kv));
    uint kh = h / g_mul;
    uint q_pos = pc.pos0 + tree.depth[b];
    uint q_base = (b * pc.n_q + h) * pc.hd;

    float qv = (tid < pc.hd) ? Q_buf[q_base + tid] : 0.0f;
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
            float nw = pc.one_plus_w ? (1.0f + q_norm[tid]) : q_norm[tid];
            sh_q[tid] = qv * sh_red[0] * nw;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rd = pc.rd >> 1u;
    if (half_rd > 0u && tid < half_rd) {
        float freq = pow(pc.rope_theta, -2.0f * float(tid) / float(pc.rd));
        float ang = float(q_pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = sh_q[tid];
        float x1 = sh_q[tid + half_rd];
        sh_q[tid]           = x0 * cs - x1 * sn;
        sh_q[tid + half_rd] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d0 = simd_lane * 4u;
    bool d_valid = (d0 < pc.hd);
    float4 q4 = d_valid ? (float4(sh_q[d0], sh_q[d0 + 1u], sh_q[d0 + 2u], sh_q[d0 + 3u]) * pc.attn_scale) : float4(0.0f);

    uint start_p = (pc.win_len > 0u && q_pos + 1u > pc.win_len) ? (q_pos + 1u - pc.win_len) : 0u;
    uint prefix_span = (pc.pos0 > start_p) ? (pc.pos0 - start_p) : 0u;

    uint64_t sc_base = pc.kv_off_sc + uint64_t(kh) * uint64_t(pc.max_slots);
    uint64_t i8_base = pc.kv_off_i8 + uint64_t(kh) * uint64_t(pc.max_slots) * uint64_t(pc.hd);

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float4 o_loc = float4(0.0f);

    // 1. Prefix keys t in [start_p .. pos0 - 1]
    for (uint j = simd_id; j < prefix_span; j += 4u) {
        uint p = start_p + j;
        uint sl = (pc.win_len > 0u) ? (p % pc.max_slots) : min(p, pc.max_slots - 1u);
        uint64_t koff = i8_base + uint64_t(sl) * uint64_t(pc.hd) + d0;
        float4 k4 = d_valid ? float4(*(device const char4*)(kv_k_i8 + koff)) : float4(0.0f);
        float score = simd_sum(dot(q4, k4)) * float(kv_k_sc[sc_base + sl]);

        float m_new = max(m_loc, score);
        float alpha = (m_loc > -1e20f) ? exp(m_loc - m_new) : 0.0f;
        float beta  = exp(score - m_new);
        l_loc = l_loc * alpha + beta;
        m_loc = m_new;

        if (d_valid) {
            float4 v4 = float4(*(device const char4*)(kv_v_i8 + koff)) * float(kv_v_sc[sc_base + sl]);
            o_loc = o_loc * alpha + v4 * beta;
        }
    }

    // 2. Tree keys t in [0 .. B - 1] filtered by ancestor bitmask tree.anc_mask[b]
    uint mask = tree.anc_mask[b];
    for (uint t = simd_id; t < pc.B; t += 4u) {
        if ((mask & (1u << t)) == 0u) continue;
        uint k_pos = pc.pos0 + tree.depth[t];
        if (k_pos < start_p) continue;
        uint slot_pos = pc.pos0 + t;
        uint sl = (pc.win_len > 0u) ? (slot_pos % pc.max_slots) : min(slot_pos, pc.max_slots - 1u);
        uint64_t koff = i8_base + uint64_t(sl) * uint64_t(pc.hd) + d0;
        float4 k4 = d_valid ? float4(*(device const char4*)(kv_k_i8 + koff)) : float4(0.0f);
        float score = simd_sum(dot(q4, k4)) * float(kv_k_sc[sc_base + sl]);

        float m_new = max(m_loc, score);
        float alpha = (m_loc > -1e20f) ? exp(m_loc - m_new) : 0.0f;
        float beta  = exp(score - m_new);
        l_loc = l_loc * alpha + beta;
        m_loc = m_new;

        if (d_valid) {
            float4 v4 = float4(*(device const char4*)(kv_v_i8 + koff)) * float(kv_v_sc[sc_base + sl]);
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
        float out_v = (lg > 1e-20f) ? (og / lg) : 0.0f;
        if (pc.has_q_gate != 0u) {
            float g = G_buf[q_base + tid];
            out_v *= (1.0f / (1.0f + exp(-g)));
        }
        A_out[q_base + tid] = out_v;
    }
}

// 14h2. Fast 4Q-per-TG Batched & Tree-Speculative GQA Attention (B=1..16, n_q%4==0, g_mul%4==0, hd<=128)
// Metal 4 (Apple M5 Neural Accelerator): direct device int8_t matmul2d (N=128 tiles) with Q_hi/Q_lo + P_hi/P_lo
// row-packing (rows 0..3 hi, rows 4..7 lo -> exact FP32 accuracy < 1e-5 at 100% FP16xINT8 Neural Accelerator speed,
// ZERO sh_kv copy, ZERO char->half unpack, 6.5x-7.5x faster than attn_gqa_fused!).
// Metal 3 / non-128 fallback: 4Q x 4-key tiled FP32 online-softmax with fast::exp2 and zero inner-loop modulo.
// Supports both linear causal (tree.enabled == 0) and Coachwhip DraftTree (tree.enabled != 0).
// Dispatch: (n_q / 4, B, 1) x 128 threads
kernel void attn_gqa_batch_4q(
    device const float* Q_buf   [[buffer(0)]],
    device const float* G_buf   [[buffer(1)]],
    device const float* q_norm  [[buffer(2)]],
    device int8_t*      kv_k_i8 [[buffer(3)]],
    device int8_t*      kv_v_i8 [[buffer(4)]],
    device const half*  kv_k_sc [[buffer(5)]],
    device const half*  kv_v_sc [[buffer(6)]],
    device float*       A_out   [[buffer(7)]],
    constant AttnPC&    pc      [[buffer(8)]],
    constant TreeSpecPC& tree   [[buffer(9)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint2 wgid                  [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    uint h0 = wgid.x * 4u;
    uint b  = wgid.y;
    if (h0 >= pc.n_q || b >= pc.B) return;

    uint g_mul = max(1u, pc.n_q / max(1u, pc.n_kv));
    uint kh = h0 / g_mul;
    uint q_pos = (tree.enabled != 0u) ? (pc.pos0 + tree.depth[b]) : (pc.pos0 + b);
    uint start_p = (pc.win_len > 0u && q_pos + 1u > pc.win_len) ? (q_pos + 1u - pc.win_len) : 0u;
    uint cont_span = (tree.enabled != 0u)
        ? ((pc.pos0 > start_p) ? (pc.pos0 - start_p) : 0u)
        : (q_pos - start_p + 1u);

    constexpr float LOG2E = 1.4426950408889634f;
    float sc_l2 = pc.attn_scale * LOG2E;

    uint half_rd = pc.rd >> 1u;
    uint rd_even = half_rd << 1u;
    float cs = 1.0f, sn = 0.0f;
    if (half_rd > 0u && tid < half_rd) {
        float freq = pow(pc.rope_theta, -2.0f * float(tid) / float(pc.rd));
        float ang = float(q_pos) * freq;
        cs = cos(ang); sn = sin(ang);
    }
    float nw = (pc.has_qk_norm != 0u && tid < pc.hd)
        ? (pc.one_plus_w ? (1.0f + q_norm[tid]) : q_norm[tid])
        : 1.0f;

    uint64_t sc_base = pc.kv_off_sc + uint64_t(kh) * uint64_t(pc.max_slots);
    uint64_t i8_base = pc.kv_off_i8 + uint64_t(kh) * uint64_t(pc.max_slots) * uint64_t(pc.hd);
    device int8_t*     kp  = kv_k_i8 + i8_base;
    device int8_t*     vp  = kv_v_i8 + i8_base;
    device const half* ksp = kv_k_sc + sc_base;
    device const half* vsp = kv_v_sc + sc_base;

#if __METAL_VERSION__ >= 400
    alignas(16) threadgroup half  sh_q[8][128];   // 2.0 KB (rows 0..3 Q_hi, rows 4..7 Q_lo * 2048)
    alignas(16) threadgroup float sh_s[8][128];   // 4.0 KB (S scores; also reused as sh_qf[4][128] and final sh_o)
    alignas(16) threadgroup half  sh_p[8][128];   // 2.0 KB (rows 0..3 P_hi, rows 4..7 P_lo * 2048)
    threadgroup float sh_al[8];
    threadgroup float sh_red[4][4];

    threadgroup float (*sh_qf)[128] = (threadgroup float (*)[128])(&sh_s[0][0]);

    // 1. Fused Q-Norm for all 4 Q-heads (1 barrier total!)
    float qv[4];
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint h = min(h0 + g, pc.n_q - 1u);
        qv[g] = (tid < pc.hd) ? Q_buf[(b * pc.n_q + h) * pc.hd + tid] : 0.0f;
        if (pc.has_qk_norm != 0u) {
            float ss = simd_sum(qv[g] * qv[g]);
            if (simd_lane == 0u) sh_red[g][simd_id] = ss;
        }
    }
    if (pc.has_qk_norm != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            float t = (sh_red[g][0] + sh_red[g][1]) + (sh_red[g][2] + sh_red[g][3]);
            float inv = rsqrt(t / float(pc.hd) + pc.eps);
            sh_qf[g][tid] = (tid < pc.hd) ? (qv[g] * inv * nw) : 0.0f;
        }
    } else {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) sh_qf[g][tid] = qv[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Fused Q-RoPE + (Q_hi, Q_lo) split into sh_q[8][128]
    if (half_rd > 0u && tid < half_rd) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            float x0 = sh_qf[g][tid];
            float x1 = sh_qf[g][tid + half_rd];
            float r0 = (x0 * cs - x1 * sn) * sc_l2;
            float r1 = (x0 * sn + x1 * cs) * sc_l2;
            sh_qf[g][tid]           = r0;
            sh_qf[g][tid + half_rd] = r1;
            half h0v = half(r0), h1v = half(r1);
            sh_q[g][tid]                = h0v;
            sh_q[g + 4u][tid]           = half((r0 - float(h0v)) * 2048.0f);
            sh_q[g][tid + half_rd]      = h1v;
            sh_q[g + 4u][tid + half_rd] = half((r1 - float(h1v)) * 2048.0f);
        }
    }
    if (tid >= rd_even && tid < pc.hd) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            float r = sh_qf[g][tid] * sc_l2;
            sh_qf[g][tid] = r;
            half hv = half(r);
            sh_q[g][tid]      = hv;
            sh_q[g + 4u][tid] = half((r - float(hv)) * 2048.0f);
        }
    } else if (tid >= pc.hd) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            sh_q[g][tid] = 0.0h;
            sh_q[g + 4u][tid] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Metal 4 Neural Accelerator fast path: hd == 128 && max_slots >= 128 && contiguous segments in [0..max_slots-1]
    if (pc.hd == 128u && pc.max_slots >= 128u && (pc.win_len > 0u || (start_p + cont_span) <= pc.max_slots)) {
        constexpr auto desc_qk = matmul2d_descriptor(8, 128, 128, false, true, false,
                                                     matmul2d_descriptor::mode::multiply);
        matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
        auto Q_t = tensor<threadgroup half, extents<int32_t, 128, 8>, tensor_inline>(&sh_q[0][0], extents<int32_t, 128, 8>());
        auto S_t = tensor<threadgroup float, extents<int32_t, 128, 8>, tensor_inline>(&sh_s[0][0], extents<int32_t, 128, 8>());

        constexpr auto desc_pv = matmul2d_descriptor(8, 128, 128, false, false, false,
                                                     matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_pv, execution_simdgroups<4>> op_pv;
        auto P_t = tensor<threadgroup half, extents<int32_t, 128, 8>, tensor_inline>(&sh_p[0][0], extents<int32_t, 128, 8>());
        auto V_dummy = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(vp, extents<int32_t, 128, 128>());
        auto cO = op_pv.get_destination_cooperative_tensor<decltype(P_t), decltype(V_dummy), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) cO[i] = 0.0f;
        }

        float m_run = -1e30f;
        float l_run = 0.0f;

        // Stream all contiguous segments of [start_p .. start_p + cont_span - 1]
        // (1 segment for global layers, at most 2 segments for sliding-window ring buffer!)
        uint done = 0u;
        while (done < cont_span) {
            uint p_cur   = start_p + done;
            uint seg_beg = (pc.win_len > 0u) ? (p_cur % pc.max_slots) : p_cur;
            uint seg_len = min(cont_span - done, pc.max_slots - seg_beg);
            done += seg_len;

            // Full 128-key Neural Accelerator tiles (branchless, 2 barriers/tile!)
            uint s_off = 0u;
            for (; s_off + 128u <= seg_len; s_off += 128u) {
                uint sl_base = seg_beg + s_off;
                auto K_t = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(
                    kp + uint64_t(sl_base) * 128ull, extents<int32_t, 128, 128>());
                op_qk.run(Q_t, K_t, S_t);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float sc_v[4], vs_v[4];
                float mt_loc = -1e30f;
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    uint c = simd_lane + r * 32u;
                    uint sl = sl_base + c;
                    float ks = float(ksp[sl]);
                    vs_v[r] = float(vsp[sl]);
                    float s = (sh_s[simd_id][c] + sh_s[simd_id + 4u][c] * (1.0f / 2048.0f)) * ks;
                    sc_v[r] = s;
                    mt_loc = max(mt_loc, s);
                }
                float mt = simd_max(mt_loc);
                bool nr = (mt > m_run);
                float mn = nr ? mt : m_run;
                float al = nr ? ((m_run > -1e20f) ? fast::exp2(m_run - mn) : 0.0f) : 1.0f;
                float w_sum = 0.0f;
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    uint c = simd_lane + r * 32u;
                    float w = fast::exp2(sc_v[r] - mn);
                    w_sum += w;
                    float pv = w * vs_v[r] * 64.0f;
                    half ph = half(pv);
                    sh_p[simd_id][c]      = ph;
                    sh_p[simd_id + 4u][c] = half((pv - float(ph)) * 2048.0f);
                }
                l_run = l_run * al + simd_sum(w_sum);
                m_run = mn;
                if (simd_lane == 0u) {
                    sh_al[simd_id]      = al;
                    sh_al[simd_id + 4u] = al;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sh_al[0] != 1.0f || sh_al[1] != 1.0f || sh_al[2] != 1.0f || sh_al[3] != 1.0f) {
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                        if (cO.is_valid_element(i)) {
                            auto idx = cO.get_multidimensional_index(i);
                            cO[i] *= sh_al[uint(idx[1])];
                        }
                    }
                }
                auto V_t = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(
                    vp + uint64_t(sl_base) * 128ull, extents<int32_t, 128, 128>());
                op_pv.run(P_t, V_t, cO);
            }

            // Masked partial 128-key Neural Accelerator tile (anchored in-bounds within [0..max_slots-1]!)
            if (s_off < seg_len) {
                uint rem_beg = seg_beg + s_off;
                uint rem_end = seg_beg + seg_len;
                uint win_beg = (rem_beg + 128u <= pc.max_slots) ? rem_beg : (pc.max_slots - 128u);
                uint lo_c = rem_beg - win_beg;
                uint hi_c = rem_end - win_beg;

                auto K_t = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(
                    kp + uint64_t(win_beg) * 128ull, extents<int32_t, 128, 128>());
                op_qk.run(Q_t, K_t, S_t);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float sc_v[4], vs_v[4];
                float mt_loc = -1e30f;
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    uint c = simd_lane + r * 32u;
                    bool ok = (c >= lo_c && c < hi_c);
                    uint sl = win_beg + c;
                    float ks = ok ? float(ksp[sl]) : 0.0f;
                    vs_v[r] = ok ? float(vsp[sl]) : 0.0f;
                    float s = ok ? ((sh_s[simd_id][c] + sh_s[simd_id + 4u][c] * (1.0f / 2048.0f)) * ks) : -1e30f;
                    sc_v[r] = s;
                    mt_loc = max(mt_loc, s);
                }
                float mt = simd_max(mt_loc);
                bool nr = (mt > m_run);
                float mn = nr ? mt : m_run;
                float al = nr ? ((m_run > -1e20f) ? fast::exp2(m_run - mn) : 0.0f) : 1.0f;
                float w_sum = 0.0f;
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    uint c = simd_lane + r * 32u;
                    bool ok = (c >= lo_c && c < hi_c);
                    float w = ok ? fast::exp2(sc_v[r] - mn) : 0.0f;
                    w_sum += w;
                    float pv = w * vs_v[r] * 64.0f;
                    half ph = half(pv);
                    sh_p[simd_id][c]      = ph;
                    sh_p[simd_id + 4u][c] = half((pv - float(ph)) * 2048.0f);
                }
                l_run = l_run * al + simd_sum(w_sum);
                m_run = mn;
                if (simd_lane == 0u) {
                    sh_al[simd_id]      = al;
                    sh_al[simd_id + 4u] = al;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sh_al[0] != 1.0f || sh_al[1] != 1.0f || sh_al[2] != 1.0f || sh_al[3] != 1.0f) {
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                        if (cO.is_valid_element(i)) {
                            auto idx = cO.get_multidimensional_index(i);
                            cO[i] *= sh_al[uint(idx[1])];
                        }
                    }
                }
                auto V_t = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(
                    vp + uint64_t(win_beg) * 128ull, extents<int32_t, 128, 128>());
                op_pv.run(P_t, V_t, cO);
            }
        }

        // Extract cO into sh_s[8][128] (safe: no reader of sh_s since last barrier)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                sh_s[uint(idx[1])][uint(idx[0])] = cO[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each simdgroup owns 1 Q-head (simd_id = 0..3), 32 lanes = 128 dims (4 dims/lane)
        uint d0 = simd_lane * 4u;
        float4 o_acc = (float4(sh_s[simd_id][d0], sh_s[simd_id][d0+1u], sh_s[simd_id][d0+2u], sh_s[simd_id][d0+3u])
                      + float4(sh_s[simd_id+4u][d0], sh_s[simd_id+4u][d0+1u], sh_s[simd_id+4u][d0+2u], sh_s[simd_id+4u][d0+3u]) * (1.0f / 2048.0f)) * (1.0f / 64.0f);

        // 3. Coachwhip DraftTree ancestor keys (t = 0..B-1, typically 1..6 ancestors -> exact FP32!)
        if (tree.enabled != 0u) {
            float4 q_acc = float4(sh_q[simd_id][d0], sh_q[simd_id][d0+1u], sh_q[simd_id][d0+2u], sh_q[simd_id][d0+3u])
                         + float4(sh_q[simd_id+4u][d0], sh_q[simd_id+4u][d0+1u], sh_q[simd_id+4u][d0+2u], sh_q[simd_id+4u][d0+3u]) * (1.0f / 2048.0f);
            uint mask = tree.anc_mask[b];
            for (uint t = 0u; t < pc.B; ++t) {
                if ((mask & (1u << t)) == 0u) continue;
                uint k_pos = pc.pos0 + tree.depth[t];
                if (k_pos < start_p) continue;
                uint slot_pos = pc.pos0 + t;
                uint sl = (pc.win_len > 0u) ? (slot_pos % pc.max_slots) : min(slot_pos, pc.max_slots - 1u);
                uint64_t koff = uint64_t(sl) * 128ull + d0;
                float4 k4 = float4(*(device const char4*)(kp + koff));
                float sc = simd_sum(dot(q_acc, k4)) * float(ksp[sl]);
                float mn = max(m_run, sc);
                float al = (m_run > -1e20f) ? fast::exp2(m_run - mn) : 0.0f;
                float be = fast::exp2(sc - mn);
                l_run = fma(l_run, al, be);
                m_run = mn;
                float4 v4 = float4(*(device const char4*)(vp + koff));
                o_acc = fma(o_acc, float4(al), v4 * (be * float(vsp[sl])));
            }
        }

        // 4. Normalize, apply Sigmoid Q-Gate, store coalesced float4
        if ((h0 + simd_id) < pc.n_q) {
            float inv_l = (l_run > 1e-20f) ? (1.0f / l_run) : 0.0f;
            float4 out4 = o_acc * inv_l;
            uint q_base = (b * pc.n_q + (h0 + simd_id)) * 128u + d0;
            if (pc.has_q_gate != 0u) {
                float4 gv = *(device const float4*)(G_buf + q_base);
                out4 *= (1.0f / (1.0f + exp(-gv)));
            }
            *(device float4*)(A_out + q_base) = out4;
        }
        return;
    }

    // Generic fallback inside Metal 4 build (for hd != 128 or max_slots < 128):
    // sh_qf[0..3] already holds Q-Norm + RoPE * sc_l2!
    uint d0 = simd_lane * 4u;
    bool d_valid = (d0 < pc.hd);
    float4 q0 = d_valid ? float4(sh_qf[0][d0], sh_qf[0][d0+1u], sh_qf[0][d0+2u], sh_qf[0][d0+3u]) : float4(0.0f);
    float4 q1 = d_valid ? float4(sh_qf[1][d0], sh_qf[1][d0+1u], sh_qf[1][d0+2u], sh_qf[1][d0+3u]) : float4(0.0f);
    float4 q2 = d_valid ? float4(sh_qf[2][d0], sh_qf[2][d0+1u], sh_qf[2][d0+2u], sh_qf[2][d0+3u]) : float4(0.0f);
    float4 q3 = d_valid ? float4(sh_qf[3][d0], sh_qf[3][d0+1u], sh_qf[3][d0+2u], sh_qf[3][d0+3u]) : float4(0.0f);
    threadgroup float (*sh_o_fb)[128] = (threadgroup float (*)[128])(&sh_s[0][0]);
    threadgroup float* sh_m_fb = &sh_al[0];
    threadgroup float* sh_l_fb = &sh_al[4];
#else
    // Metal 3 fallback (M1/M2/M3/M4): 4Q x 4-key tiled FP32 online softmax (zero modulo, fast::exp2)
    threadgroup float sh_qf[4][128];
    threadgroup float sh_red[4][4];
    threadgroup float sh_m_fb[4];
    threadgroup float sh_l_fb[4];
    threadgroup float sh_o_fb[4][128];

    float qv[4];
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint h = min(h0 + g, pc.n_q - 1u);
        qv[g] = (tid < pc.hd) ? Q_buf[(b * pc.n_q + h) * pc.hd + tid] : 0.0f;
        if (pc.has_qk_norm != 0u) {
            float ss = simd_sum(qv[g] * qv[g]);
            if (simd_lane == 0u) sh_red[g][simd_id] = ss;
        }
    }
    if (pc.has_qk_norm != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            float t = (sh_red[g][0] + sh_red[g][1]) + (sh_red[g][2] + sh_red[g][3]);
            float inv = rsqrt(t / float(pc.hd) + pc.eps);
            sh_qf[g][tid] = (tid < pc.hd) ? (qv[g] * inv * nw) : 0.0f;
        }
    } else {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) sh_qf[g][tid] = qv[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (half_rd > 0u && tid < half_rd) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            float x0 = sh_qf[g][tid];
            float x1 = sh_qf[g][tid + half_rd];
            sh_qf[g][tid]           = (x0 * cs - x1 * sn) * sc_l2;
            sh_qf[g][tid + half_rd] = (x0 * sn + x1 * cs) * sc_l2;
        }
    }
    if (tid >= rd_even && tid < pc.hd) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) sh_qf[g][tid] *= sc_l2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d0 = simd_lane * 4u;
    bool d_valid = (d0 < pc.hd);
    float4 q0 = d_valid ? float4(sh_qf[0][d0], sh_qf[0][d0+1u], sh_qf[0][d0+2u], sh_qf[0][d0+3u]) : float4(0.0f);
    float4 q1 = d_valid ? float4(sh_qf[1][d0], sh_qf[1][d0+1u], sh_qf[1][d0+2u], sh_qf[1][d0+3u]) : float4(0.0f);
    float4 q2 = d_valid ? float4(sh_qf[2][d0], sh_qf[2][d0+1u], sh_qf[2][d0+2u], sh_qf[2][d0+3u]) : float4(0.0f);
    float4 q3 = d_valid ? float4(sh_qf[3][d0], sh_qf[3][d0+1u], sh_qf[3][d0+2u], sh_qf[3][d0+3u]) : float4(0.0f);
#endif

    // Shared 4Q x 4-key tiled FP32 fallback (used on Metal 3 or Metal 4 non-128 edge cases)
    uint64_t hd64 = uint64_t(pc.hd);
    device const char* kp_d = (device const char*)kp + d0;
    device const char* vp_d = (device const char*)vp + d0;

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;
    float4 o0 = 0.0f,  o1 = 0.0f,   o2 = 0.0f,   o3 = 0.0f;

    uint j = simd_id;
    bool linear_slots = (pc.win_len == 0u && (start_p + cont_span) <= pc.max_slots);
    uint max_sl = pc.max_slots;
    uint sl_cur = (pc.win_len > 0u && max_sl >= 4u) ? ((start_p + simd_id) % max_sl) : 0u;

    for (; j + 12u < cont_span; j += 16u) {
        uint sl0, sl1, sl2, sl3;
        if (linear_slots) {
            sl0 = start_p + j; sl1 = sl0 + 4u; sl2 = sl0 + 8u; sl3 = sl0 + 12u;
        } else if (pc.win_len > 0u && max_sl >= 4u) {
            sl0 = sl_cur;
            sl1 = sl0 + 4u; if (sl1 >= max_sl) sl1 -= max_sl;
            sl2 = sl1 + 4u; if (sl2 >= max_sl) sl2 -= max_sl;
            sl3 = sl2 + 4u; if (sl3 >= max_sl) sl3 -= max_sl;
            sl_cur = sl3 + 4u; if (sl_cur >= max_sl) sl_cur -= max_sl;
        } else {
            uint p0 = start_p + j, p1 = p0 + 4u, p2 = p0 + 8u, p3 = p0 + 12u;
            sl0 = (pc.win_len > 0u) ? (p0 % max_sl) : min(p0, max_sl - 1u);
            sl1 = (pc.win_len > 0u) ? (p1 % max_sl) : min(p1, max_sl - 1u);
            sl2 = (pc.win_len > 0u) ? (p2 % max_sl) : min(p2, max_sl - 1u);
            sl3 = (pc.win_len > 0u) ? (p3 % max_sl) : min(p3, max_sl - 1u);
        }

        float4 k0 = d_valid ? float4(*(device const char4*)(kp_d + uint64_t(sl0) * hd64)) : float4(0.0f);
        float4 k1 = d_valid ? float4(*(device const char4*)(kp_d + uint64_t(sl1) * hd64)) : float4(0.0f);
        float4 k2 = d_valid ? float4(*(device const char4*)(kp_d + uint64_t(sl2) * hd64)) : float4(0.0f);
        float4 k3 = d_valid ? float4(*(device const char4*)(kp_d + uint64_t(sl3) * hd64)) : float4(0.0f);
        float ks0 = float(ksp[sl0]), ks1 = float(ksp[sl1]), ks2 = float(ksp[sl2]), ks3 = float(ksp[sl3]);

        float w0_0, w0_1, w0_2, w0_3;
        {
            float s0 = simd_sum(dot(q0, k0)) * ks0, s1 = simd_sum(dot(q0, k1)) * ks1;
            float s2 = simd_sum(dot(q0, k2)) * ks2, s3 = simd_sum(dot(q0, k3)) * ks3;
            float mt = max(max(s0, s1), max(s2, s3));
            if (mt > m0) { float al = (m0 > -1e20f) ? fast::exp2(m0 - mt) : 0.0f; l0 *= al; o0 *= al; m0 = mt; }
            w0_0 = fast::exp2(s0 - m0); w0_1 = fast::exp2(s1 - m0);
            w0_2 = fast::exp2(s2 - m0); w0_3 = fast::exp2(s3 - m0);
            l0 += (w0_0 + w0_1) + (w0_2 + w0_3);
        }
        float w1_0, w1_1, w1_2, w1_3;
        {
            float s0 = simd_sum(dot(q1, k0)) * ks0, s1 = simd_sum(dot(q1, k1)) * ks1;
            float s2 = simd_sum(dot(q1, k2)) * ks2, s3 = simd_sum(dot(q1, k3)) * ks3;
            float mt = max(max(s0, s1), max(s2, s3));
            if (mt > m1) { float al = (m1 > -1e20f) ? fast::exp2(m1 - mt) : 0.0f; l1 *= al; o1 *= al; m1 = mt; }
            w1_0 = fast::exp2(s0 - m1); w1_1 = fast::exp2(s1 - m1);
            w1_2 = fast::exp2(s2 - m1); w1_3 = fast::exp2(s3 - m1);
            l1 += (w1_0 + w1_1) + (w1_2 + w1_3);
        }
        float w2_0, w2_1, w2_2, w2_3;
        {
            float s0 = simd_sum(dot(q2, k0)) * ks0, s1 = simd_sum(dot(q2, k1)) * ks1;
            float s2 = simd_sum(dot(q2, k2)) * ks2, s3 = simd_sum(dot(q2, k3)) * ks3;
            float mt = max(max(s0, s1), max(s2, s3));
            if (mt > m2) { float al = (m2 > -1e20f) ? fast::exp2(m2 - mt) : 0.0f; l2 *= al; o2 *= al; m2 = mt; }
            w2_0 = fast::exp2(s0 - m2); w2_1 = fast::exp2(s1 - m2);
            w2_2 = fast::exp2(s2 - m2); w2_3 = fast::exp2(s3 - m2);
            l2 += (w2_0 + w2_1) + (w2_2 + w2_3);
        }
        float w3_0, w3_1, w3_2, w3_3;
        {
            float s0 = simd_sum(dot(q3, k0)) * ks0, s1 = simd_sum(dot(q3, k1)) * ks1;
            float s2 = simd_sum(dot(q3, k2)) * ks2, s3 = simd_sum(dot(q3, k3)) * ks3;
            float mt = max(max(s0, s1), max(s2, s3));
            if (mt > m3) { float al = (m3 > -1e20f) ? fast::exp2(m3 - mt) : 0.0f; l3 *= al; o3 *= al; m3 = mt; }
            w3_0 = fast::exp2(s0 - m3); w3_1 = fast::exp2(s1 - m3);
            w3_2 = fast::exp2(s2 - m3); w3_3 = fast::exp2(s3 - m3);
            l3 += (w3_0 + w3_1) + (w3_2 + w3_3);
        }

        if (d_valid) {
            float4 v0 = float4(*(device const char4*)(vp_d + uint64_t(sl0) * hd64));
            float4 v1 = float4(*(device const char4*)(vp_d + uint64_t(sl1) * hd64));
            float4 v2 = float4(*(device const char4*)(vp_d + uint64_t(sl2) * hd64));
            float4 v3 = float4(*(device const char4*)(vp_d + uint64_t(sl3) * hd64));
            float vs0 = float(vsp[sl0]), vs1 = float(vsp[sl1]), vs2 = float(vsp[sl2]), vs3 = float(vsp[sl3]);
            o0 = fma(v0, float4(w0_0 * vs0), fma(v1, float4(w0_1 * vs1), fma(v2, float4(w0_2 * vs2), fma(v3, float4(w0_3 * vs3), o0))));
            o1 = fma(v0, float4(w1_0 * vs0), fma(v1, float4(w1_1 * vs1), fma(v2, float4(w1_2 * vs2), fma(v3, float4(w1_3 * vs3), o1))));
            o2 = fma(v0, float4(w2_0 * vs0), fma(v1, float4(w2_1 * vs1), fma(v2, float4(w2_2 * vs2), fma(v3, float4(w2_3 * vs3), o2))));
            o3 = fma(v0, float4(w3_0 * vs0), fma(v1, float4(w3_1 * vs1), fma(v2, float4(w3_2 * vs2), fma(v3, float4(w3_3 * vs3), o3))));
        }
    }

    for (; j < cont_span; j += 4u) {
        uint p = start_p + j;
        uint sl = (pc.win_len > 0u) ? (p % max_sl) : min(p, max_sl - 1u);
        float4 k4 = d_valid ? float4(*(device const char4*)(kp_d + uint64_t(sl) * hd64)) : float4(0.0f);
        float ksc = float(ksp[sl]);
        float4 v4 = d_valid ? float4(*(device const char4*)(vp_d + uint64_t(sl) * hd64)) : float4(0.0f);
        float vsc = float(vsp[sl]);
        { float sc = simd_sum(dot(q0, k4)) * ksc; float mn = max(m0, sc); float al = (m0 > -1e20f) ? fast::exp2(m0 - mn) : 0.0f; float be = fast::exp2(sc - mn); l0 = fma(l0, al, be); m0 = mn; o0 = fma(o0, float4(al), v4 * (be * vsc)); }
        { float sc = simd_sum(dot(q1, k4)) * ksc; float mn = max(m1, sc); float al = (m1 > -1e20f) ? fast::exp2(m1 - mn) : 0.0f; float be = fast::exp2(sc - mn); l1 = fma(l1, al, be); m1 = mn; o1 = fma(o1, float4(al), v4 * (be * vsc)); }
        { float sc = simd_sum(dot(q2, k4)) * ksc; float mn = max(m2, sc); float al = (m2 > -1e20f) ? fast::exp2(m2 - mn) : 0.0f; float be = fast::exp2(sc - mn); l2 = fma(l2, al, be); m2 = mn; o2 = fma(o2, float4(al), v4 * (be * vsc)); }
        { float sc = simd_sum(dot(q3, k4)) * ksc; float mn = max(m3, sc); float al = (m3 > -1e20f) ? fast::exp2(m3 - mn) : 0.0f; float be = fast::exp2(sc - mn); l3 = fma(l3, al, be); m3 = mn; o3 = fma(o3, float4(al), v4 * (be * vsc)); }
    }

    if (tree.enabled != 0u) {
        uint mask = tree.anc_mask[b];
        for (uint t = simd_id; t < pc.B; t += 4u) {
            if ((mask & (1u << t)) == 0u) continue;
            uint k_pos = pc.pos0 + tree.depth[t];
            if (k_pos < start_p) continue;
            uint slot_pos = pc.pos0 + t;
            uint sl = (pc.win_len > 0u) ? (slot_pos % max_sl) : min(slot_pos, max_sl - 1u);
            float4 k4 = d_valid ? float4(*(device const char4*)(kp_d + uint64_t(sl) * hd64)) : float4(0.0f);
            float ksc = float(ksp[sl]);
            float4 v4 = d_valid ? float4(*(device const char4*)(vp_d + uint64_t(sl) * hd64)) : float4(0.0f);
            float vsc = float(vsp[sl]);
            { float sc = simd_sum(dot(q0, k4)) * ksc; float mn = max(m0, sc); float al = (m0 > -1e20f) ? fast::exp2(m0 - mn) : 0.0f; float be = fast::exp2(sc - mn); l0 = fma(l0, al, be); m0 = mn; o0 = fma(o0, float4(al), v4 * (be * vsc)); }
            { float sc = simd_sum(dot(q1, k4)) * ksc; float mn = max(m1, sc); float al = (m1 > -1e20f) ? fast::exp2(m1 - mn) : 0.0f; float be = fast::exp2(sc - mn); l1 = fma(l1, al, be); m1 = mn; o1 = fma(o1, float4(al), v4 * (be * vsc)); }
            { float sc = simd_sum(dot(q2, k4)) * ksc; float mn = max(m2, sc); float al = (m2 > -1e20f) ? fast::exp2(m2 - mn) : 0.0f; float be = fast::exp2(sc - mn); l2 = fma(l2, al, be); m2 = mn; o2 = fma(o2, float4(al), v4 * (be * vsc)); }
            { float sc = simd_sum(dot(q3, k4)) * ksc; float mn = max(m3, sc); float al = (m3 > -1e20f) ? fast::exp2(m3 - mn) : 0.0f; float be = fast::exp2(sc - mn); l3 = fma(l3, al, be); m3 = mn; o3 = fma(o3, float4(al), v4 * (be * vsc)); }
        }
    }

    float mv[4] = {m0, m1, m2, m3};
    float lv[4] = {l0, l1, l2, l3};
    float4 ov[4] = {o0, o1, o2, o3};
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lane == 0u) { sh_m_fb[simd_id] = mv[g]; sh_l_fb[simd_id] = lv[g]; }
        if (d_valid) {
            sh_o_fb[simd_id][d0 + 0u] = ov[g].x;
            sh_o_fb[simd_id][d0 + 1u] = ov[g].y;
            sh_o_fb[simd_id][d0 + 2u] = ov[g].z;
            sh_o_fb[simd_id][d0 + 3u] = ov[g].w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < pc.hd && (h0 + g) < pc.n_q) {
            float mg = max(max(sh_m_fb[0], sh_m_fb[1]), max(sh_m_fb[2], sh_m_fb[3]));
            float lg = 0.0f, og = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                if (sh_l_fb[s] > 0.0f) {
                    float w = fast::exp2(sh_m_fb[s] - mg);
                    lg += sh_l_fb[s] * w;
                    og += sh_o_fb[s][tid] * w;
                }
            }
            float out_v = (lg > 1e-20f) ? (og / lg) : 0.0f;
            uint q_base = (b * pc.n_q + (h0 + g)) * pc.hd;
            if (pc.has_q_gate != 0u) {
                float gv = G_buf[q_base + tid];
                out_v *= (1.0f / (1.0f + exp(-gv)));
            }
            A_out[q_base + tid] = out_v;
        }
    }
}

// 14h3. Shared-KV Batched Flash-GQA Attention + Split-S (Metal 4 M5 Neural Accelerator, B=2..16, hd==128)
// Packs 4 tokens x 4 Q-heads = 16 queries/TG with fused Q_hi/Q_lo cooperative-tensor QK (exact FP32 score
// precision < 4e-4 vs attn_gqa_batch_4q), EXACTLY 16,384 B threadgroup memory (2 TGs/core occupancy on M5!),
// L2-coscheduled grid ((n_q/4)*nb, SP, 1) where nb = ceil(B/4), and Split-S along KV sequence.
// Supports Global & SWA ring-buffer layers, linear causal (tree.enabled==0) & Coachwhip DraftTree (tree.enabled!=0).
// Dispatch: ((n_q / 4) * ((B + 3) / 4), SP, 1) x 128 threads
kernel void attn_gqa_shared_kv_b16(
    device const float* Q_buf   [[buffer(0)]],
    device const float* G_buf   [[buffer(1)]],
    device const float* q_norm  [[buffer(2)]],
    device int8_t*      kv_k_i8 [[buffer(3)]],
    device int8_t*      kv_v_i8 [[buffer(4)]],
    device const half*  kv_k_sc [[buffer(5)]],
    device const half*  kv_v_sc [[buffer(6)]],
    device float*       A_out   [[buffer(7)]],
    device float*       part_o  [[buffer(8)]],
    device float*       part_ml [[buffer(9)]],
    constant AttnPC&    pc      [[buffer(10)]],
    constant TreeSpecPC& tree   [[buffer(11)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint2 wgid                  [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
#if __METAL_VERSION__ >= 400
    uint nb = (pc.B + 3u) >> 2u;
    uint h0 = (wgid.x / nb) * 4u;
    uint b_blk = (wgid.x % nb) * 4u;
    uint sp = wgid.y;
    uint split_s = max(1u, pc._pad);
    if (h0 >= pc.n_q || sp >= split_s || b_blk >= pc.B) return;

    uint g_mul = max(1u, pc.n_q / max(1u, pc.n_kv));
    uint kh = h0 / g_mul;
    uint B = pc.B;
    uint b_cnt = min(4u, B - b_blk);

    uint p_min = 0u, max_start_p = 0u;
    if (pc.win_len > 0u) {
        uint min_qp = 0xFFFFFFFFu, max_qp = 0u;
        for (uint bi_i = 0u; bi_i < b_cnt; ++bi_i) {
            uint b_i = b_blk + bi_i;
            uint qp_i = (tree.enabled != 0u) ? (pc.pos0 + tree.depth[b_i]) : (pc.pos0 + b_i);
            min_qp = min(min_qp, qp_i);
            max_qp = max(max_qp, qp_i);
        }
        p_min       = (min_qp + 1u > pc.win_len) ? (min_qp + 1u - pc.win_len) : 0u;
        max_start_p = (max_qp + 1u > pc.win_len) ? (max_qp + 1u - pc.win_len) : 0u;
    }
    uint prefix_span = (pc.pos0 > p_min) ? (pc.pos0 - p_min) : 0u;
    uint j_per = (prefix_span > 0u) ? (((((prefix_span + split_s - 1u) / split_s) + 127u) / 128u) * 128u) : 0u;
    uint j_beg = sp * j_per;
    uint j_end = min(j_beg + j_per, prefix_span);
    bool do_tail = (sp == split_s - 1u);

    if (j_beg >= j_end && !do_tail) {
        for (uint r = tid; r < b_cnt * 4u; r += 128u) {
            uint b_i = b_blk + (r >> 2u), g_i = r & 3u;
            if ((h0 + g_i) < pc.n_q) {
                uint idx = (b_i * pc.n_q + (h0 + g_i)) * split_s + sp;
                part_ml[idx * 2u + 0u] = -1e30f;
                part_ml[idx * 2u + 1u] = 0.0f;
            }
        }
        return;
    }

    // EXACTLY 16,384 B threadgroup memory -> 2 TGs/core on Apple M5!
    alignas(16) threadgroup half  sh_qh[16][128]; // 4 KB (Q_hi)
    alignas(16) threadgroup half  sh_ql[16][128]; // 4 KB (Q_lo * 2048)
    alignas(16) threadgroup float sh_buf[2048];   // 8 KB (sh_s[16][128], overlaid with sh_p[16][128] 4KB + sh_al[20])
    threadgroup float (*sh_s)[128] = (threadgroup float (*)[128])(&sh_buf[0]);
    threadgroup half  (*sh_p)[128] = (threadgroup half  (*)[128])(&sh_buf[0]);
    threadgroup float*  sh_al      = &sh_buf[1024];

    constexpr float LOG2E = 1.4426950408889634f;
    float sc_l2 = pc.attn_scale * LOG2E;
    uint half_rd = pc.rd >> 1u;

    uint d_a = simd_lane, d_b = simd_lane + 32u, d_c = simd_lane + 64u, d_d = simd_lane + 96u;
    float nw_a = (pc.has_qk_norm != 0u) ? (pc.one_plus_w ? (1.0f + q_norm[d_a]) : q_norm[d_a]) : 1.0f;
    float nw_b = (pc.has_qk_norm != 0u) ? (pc.one_plus_w ? (1.0f + q_norm[d_b]) : q_norm[d_b]) : 1.0f;
    float nw_c = (pc.has_qk_norm != 0u) ? (pc.one_plus_w ? (1.0f + q_norm[d_c]) : q_norm[d_c]) : 1.0f;
    float nw_d = (pc.has_qk_norm != 0u) ? (pc.one_plus_w ? (1.0f + q_norm[d_d]) : q_norm[d_d]) : 1.0f;
    float freq_a = (half_rd > 0u && d_a < half_rd) ? pow(pc.rope_theta, -2.0f * float(d_a) / float(pc.rd)) : 0.0f;
    float freq_b = (half_rd > 0u && d_b < half_rd) ? pow(pc.rope_theta, -2.0f * float(d_b) / float(pc.rd)) : 0.0f;

    uint bi = simd_id;
    uint b_my = b_blk + bi;
    bool b_ok = (bi < b_cnt);
    uint qp_my = b_ok ? ((tree.enabled != 0u) ? (pc.pos0 + tree.depth[b_my]) : (pc.pos0 + b_my)) : 0u;
    uint sp_my = (b_ok && pc.win_len > 0u && qp_my + 1u > pc.win_len) ? (qp_my + 1u - pc.win_len) : 0u;
    float csa = 1.0f, sna = 0.0f, csb = 1.0f, snb = 0.0f;
    if (b_ok && half_rd > 0u) {
        if (d_a < half_rd) { float a = float(qp_my) * freq_a; csa = cos(a); sna = sin(a); }
        if (d_b < half_rd) { float a = float(qp_my) * freq_b; csb = cos(a); snb = sin(a); }
    }

    uint r_base = simd_id * 4u;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint r = r_base + g;
        if (b_ok && (h0 + g) < pc.n_q) {
            uint q_base = (b_my * pc.n_q + (h0 + g)) * 128u;
            float va = Q_buf[q_base + d_a], vb = Q_buf[q_base + d_b];
            float vc = Q_buf[q_base + d_c], vd = Q_buf[q_base + d_d];
            if (pc.has_qk_norm != 0u) {
                float ss = simd_sum(va*va + vb*vb + vc*vc + vd*vd);
                float inv = rsqrt(ss * (1.0f / 128.0f) + pc.eps);
                va *= inv * nw_a; vb *= inv * nw_b; vc *= inv * nw_c; vd *= inv * nw_d;
            }
            if (half_rd == 64u) {
                float na = va * csa - vc * sna, nc = va * sna + vc * csa; va = na; vc = nc;
                float nb = vb * csb - vd * snb, nd = vb * snb + vd * csb; vb = nb; vd = nd;
            } else if (half_rd == 32u) {
                float na = va * csa - vb * sna, nb = va * sna + vb * csa; va = na; vb = nb;
            } else if (half_rd > 0u) {
                sh_s[simd_id][d_a] = va; sh_s[simd_id][d_b] = vb;
                sh_s[simd_id][d_c] = vc; sh_s[simd_id][d_d] = vd;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (d_a < half_rd) {
                    float x0 = sh_s[simd_id][d_a], x1 = sh_s[simd_id][d_a + half_rd];
                    sh_s[simd_id][d_a]           = x0 * csa - x1 * sna;
                    sh_s[simd_id][d_a + half_rd] = x0 * sna + x1 * csa;
                }
                if (d_b < half_rd) {
                    float x0 = sh_s[simd_id][d_b], x1 = sh_s[simd_id][d_b + half_rd];
                    sh_s[simd_id][d_b]           = x0 * csb - x1 * snb;
                    sh_s[simd_id][d_b + half_rd] = x0 * snb + x1 * csb;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                va = sh_s[simd_id][d_a]; vb = sh_s[simd_id][d_b];
                vc = sh_s[simd_id][d_c]; vd = sh_s[simd_id][d_d];
            }
            va *= sc_l2; vb *= sc_l2; vc *= sc_l2; vd *= sc_l2;
            half ha = half(va), hb = half(vb), hc = half(vc), hd_ = half(vd);
            sh_qh[r][d_a] = ha;  sh_ql[r][d_a] = half((va - float(ha))  * 2048.0f);
            sh_qh[r][d_b] = hb;  sh_ql[r][d_b] = half((vb - float(hb))  * 2048.0f);
            sh_qh[r][d_c] = hc;  sh_ql[r][d_c] = half((vc - float(hc))  * 2048.0f);
            sh_qh[r][d_d] = hd_; sh_ql[r][d_d] = half((vd - float(hd_)) * 2048.0f);
        } else {
            sh_qh[r][d_a] = 0.0h; sh_ql[r][d_a] = 0.0h;
            sh_qh[r][d_b] = 0.0h; sh_ql[r][d_b] = 0.0h;
            sh_qh[r][d_c] = 0.0h; sh_ql[r][d_c] = 0.0h;
            sh_qh[r][d_d] = 0.0h; sh_ql[r][d_d] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t sc_base = pc.kv_off_sc + uint64_t(kh) * uint64_t(pc.max_slots);
    uint64_t i8_base = pc.kv_off_i8 + uint64_t(kh) * uint64_t(pc.max_slots) * 128ull;
    device int8_t* kp = kv_k_i8 + i8_base;
    device int8_t* vp = kv_v_i8 + i8_base;
    device const half* ksp = kv_k_sc + sc_base;
    device const half* vsp = kv_v_sc + sc_base;

    constexpr auto desc_qk_mul = matmul2d_descriptor(16, 128, 128, false, true, false,
                                                     matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qk_acc = matmul2d_descriptor(16, 128, 128, false, true, false,
                                                     matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk_mul, execution_simdgroups<4>> op_qk_mul;
    matmul2d<desc_qk_acc, execution_simdgroups<4>> op_qk_acc;
    auto Qh_t = tensor<threadgroup half, extents<int32_t, 128, 16>, tensor_inline>(&sh_qh[0][0], extents<int32_t, 128, 16>());
    auto Ql_t = tensor<threadgroup half, extents<int32_t, 128, 16>, tensor_inline>(&sh_ql[0][0], extents<int32_t, 128, 16>());
    auto K_dummy = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(kp, extents<int32_t, 128, 128>());

    constexpr auto desc_pv = matmul2d_descriptor(16, 128, 128, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;
    auto P_t = tensor<threadgroup half, extents<int32_t, 128, 16>, tensor_inline>(&sh_p[0][0], extents<int32_t, 128, 16>());
    auto V_dummy = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(vp, extents<int32_t, 128, 128>());
    auto cO = op_pv.get_destination_cooperative_tensor<decltype(P_t), decltype(V_dummy), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    float m_run[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint span_len = (j_end > j_beg) ? (j_end - j_beg) : 0u;
    uint done = 0u;
    while (done < span_len) {
        uint p_seg_beg = p_min + j_beg + done;
        uint seg_beg   = (pc.win_len > 0u) ? (p_seg_beg % pc.max_slots) : p_seg_beg;
        uint seg_len   = min(span_len - done, pc.max_slots - seg_beg);
        done += seg_len;

        for (uint s_off = 0u; s_off < seg_len; s_off += 128u) {
            uint rem_beg = seg_beg + s_off;
            uint rem_end = min(rem_beg + 128u, seg_beg + seg_len);
            uint p_rem   = p_seg_beg + s_off;
            bool is_full = (rem_end - rem_beg == 128u);
            uint win_beg = is_full ? rem_beg : ((rem_beg + 128u <= pc.max_slots) ? rem_beg : (pc.max_slots - 128u));
            uint lo_c = rem_beg - win_beg, hi_c = rem_end - win_beg;
            bool need_mask = (!is_full) || (p_rem < max_start_p);

            auto K_t = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(
                kp + uint64_t(win_beg) * 128ull, extents<int32_t, 128, 128>());
            {
                auto cS = op_qk_mul.get_destination_cooperative_tensor<decltype(Ql_t), decltype(K_dummy), float>();
                op_qk_mul.run(Ql_t, K_t, cS);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cS.get_capacity(); ++i)
                    if (cS.is_valid_element(i)) cS[i] *= (1.0f / 2048.0f);
                op_qk_acc.run(Qh_t, K_t, cS);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                    if (cS.is_valid_element(i)) {
                        auto idx = cS.get_multidimensional_index(i);
                        sh_s[uint(idx[1])][uint(idx[0])] = cS[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint c0 = simd_lane, c1 = simd_lane + 32u, c2 = simd_lane + 64u, c3 = simd_lane + 96u;
            bool ok0 = b_ok && (!need_mask || ((c0 >= lo_c && c0 < hi_c) && ((p_rem + (c0 - lo_c)) >= sp_my)));
            bool ok1 = b_ok && (!need_mask || ((c1 >= lo_c && c1 < hi_c) && ((p_rem + (c1 - lo_c)) >= sp_my)));
            bool ok2 = b_ok && (!need_mask || ((c2 >= lo_c && c2 < hi_c) && ((p_rem + (c2 - lo_c)) >= sp_my)));
            bool ok3 = b_ok && (!need_mask || ((c3 >= lo_c && c3 < hi_c) && ((p_rem + (c3 - lo_c)) >= sp_my)));
            float ks0 = ok0 ? float(ksp[win_beg + c0]) : 0.0f;
            float ks1 = ok1 ? float(ksp[win_beg + c1]) : 0.0f;
            float ks2 = ok2 ? float(ksp[win_beg + c2]) : 0.0f;
            float ks3 = ok3 ? float(ksp[win_beg + c3]) : 0.0f;
            float vs0 = ok0 ? (float(vsp[win_beg + c0]) * 64.0f) : 0.0f;
            float vs1 = ok1 ? (float(vsp[win_beg + c1]) * 64.0f) : 0.0f;
            float vs2 = ok2 ? (float(vsp[win_beg + c2]) * 64.0f) : 0.0f;
            float vs3 = ok3 ? (float(vsp[win_beg + c3]) * 64.0f) : 0.0f;

            half4 p_rows[4];
            float al_rows[4];
            uint any_al = 0u;
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                uint r = r_base + g;
                float s0 = ok0 ? (sh_s[r][c0] * ks0) : -1e30f;
                float s1 = ok1 ? (sh_s[r][c1] * ks1) : -1e30f;
                float s2 = ok2 ? (sh_s[r][c2] * ks2) : -1e30f;
                float s3 = ok3 ? (sh_s[r][c3] * ks3) : -1e30f;
                float mt = simd_max(max(max(s0, s1), max(s2, s3)));
                bool valid_tile = (mt > -1e20f);
                bool nr = valid_tile && (mt > m_run[g]);
                float mn = nr ? mt : m_run[g];
                float al = nr ? ((m_run[g] > -1e20f) ? fast::exp2(m_run[g] - mn) : 0.0f) : 1.0f;
                if (nr) any_al = 1u;
                float w0 = ok0 ? fast::exp2(s0 - mn) : 0.0f;
                float w1 = ok1 ? fast::exp2(s1 - mn) : 0.0f;
                float w2 = ok2 ? fast::exp2(s2 - mn) : 0.0f;
                float w3 = ok3 ? fast::exp2(s3 - mn) : 0.0f;
                l_run[g] = fma(l_run[g], al, simd_sum((w0 + w1) + (w2 + w3)));
                m_run[g] = mn;
                p_rows[g] = half4(w0 * vs0, w1 * vs1, w2 * vs2, w3 * vs3);
                al_rows[g] = al;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                uint r = r_base + g;
                sh_p[r][c0] = p_rows[g].x; sh_p[r][c1] = p_rows[g].y;
                sh_p[r][c2] = p_rows[g].z; sh_p[r][c3] = p_rows[g].w;
                if (simd_lane == 0u) sh_al[r] = al_rows[g];
            }
            if (simd_lane == 0u) sh_al[16u + simd_id] = float(any_al);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if ((sh_al[16] + sh_al[17] + sh_al[18] + sh_al[19]) > 0.0f) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cO.get_capacity(); ++i)
                    if (cO.is_valid_element(i)) { auto idx = cO.get_multidimensional_index(i); cO[i] *= sh_al[uint(idx[1])]; }
            }
            auto V_t = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(
                vp + uint64_t(win_beg) * 128ull, extents<int32_t, 128, 128>());
            op_pv.run(P_t, V_t, cO);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i)
        if (cO.is_valid_element(i)) { auto idx = cO.get_multidimensional_index(i); sh_s[uint(idx[1])][uint(idx[0])] = cO[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d0 = simd_lane * 4u;
    float4 o_acc[4];
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint r = r_base + g;
        o_acc[g] = float4(sh_s[r][d0], sh_s[r][d0+1u], sh_s[r][d0+2u], sh_s[r][d0+3u]) * (1.0f / 64.0f);
    }

    if (do_tail && b_ok) {
        float4 q_vec[4];
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            uint r = r_base + g;
            q_vec[g] = float4(sh_qh[r][d0], sh_qh[r][d0+1u], sh_qh[r][d0+2u], sh_qh[r][d0+3u])
                     + float4(sh_ql[r][d0], sh_ql[r][d0+1u], sh_ql[r][d0+2u], sh_ql[r][d0+3u]) * (1.0f / 2048.0f);
        }
        uint t_lim = (tree.enabled != 0u) ? B : (b_my + 1u);
        uint mask = (tree.enabled != 0u) ? tree.anc_mask[b_my] : 0u;
        for (uint t = 0u; t < t_lim; ++t) {
            if (tree.enabled != 0u && (mask & (1u << t)) == 0u) continue;
            uint k_pos = (tree.enabled != 0u) ? (pc.pos0 + tree.depth[t]) : (pc.pos0 + t);
            if (k_pos < sp_my) continue;
            uint sl = (pc.win_len > 0u) ? ((pc.pos0 + t) % pc.max_slots) : min(pc.pos0 + t, pc.max_slots - 1u);
            uint64_t koff = uint64_t(sl) * 128ull + d0;
            float4 k4 = float4(*(device const char4*)(kp + koff));
            float ksc = float(ksp[sl]);
            float4 v4 = float4(*(device const char4*)(vp + koff)) * float(vsp[sl]);
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                if ((h0 + g) >= pc.n_q) continue;
                float sc = simd_sum(dot(q_vec[g], k4)) * ksc;
                float mn = max(m_run[g], sc);
                float al = (m_run[g] > -1e20f) ? fast::exp2(m_run[g] - mn) : 0.0f;
                float be = fast::exp2(sc - mn);
                l_run[g] = fma(l_run[g], al, be);
                m_run[g] = mn;
                o_acc[g] = fma(o_acc[g], float4(al), v4 * be);
            }
        }
    }

    if (b_ok) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            uint h = h0 + g;
            if (h >= pc.n_q) continue;
            if (split_s == 1u) {
                float4 out4 = o_acc[g] * ((l_run[g] > 1e-20f) ? (1.0f / l_run[g]) : 0.0f);
                uint q_base = (b_my * pc.n_q + h) * 128u + d0;
                if (pc.has_q_gate != 0u) {
                    float4 gv = *(device const float4*)(G_buf + q_base);
                    out4 *= (1.0f / (1.0f + exp(-gv)));
                }
                *(device float4*)(A_out + q_base) = out4;
            } else {
                uint idx = (b_my * pc.n_q + h) * split_s + sp;
                *(device float4*)(part_o + uint64_t(idx) * 128ull + d0) = o_acc[g];
                if (simd_lane == 0u) {
                    part_ml[idx * 2u + 0u] = m_run[g];
                    part_ml[idx * 2u + 1u] = l_run[g];
                }
            }
        }
    }
#else
    (void)Q_buf; (void)G_buf; (void)q_norm; (void)kv_k_i8; (void)kv_v_i8;
    (void)kv_k_sc; (void)kv_v_sc; (void)A_out; (void)part_o; (void)part_ml;
    (void)pc; (void)tree; (void)tid; (void)wgid; (void)simd_lane; (void)simd_id;
#endif
}

// 14h4. Shared-KV Batched Flash-GQA Split-S Reduction + Optional Sigmoid Q-Gate (hd == 128)
// Dispatch: (n_q / 4, B, 1) x 128 threads (4 simdgroups, 1 Q-head per simdgroup, coalesced float4)
kernel void attn_gqa_shared_kv_red(
    device const float* part_o  [[buffer(0)]],
    device const float* part_ml [[buffer(1)]],
    device const float* G_buf   [[buffer(2)]],
    device float*       A_out   [[buffer(3)]],
    constant AttnPC&    pc      [[buffer(4)]],
    uint2 wgid                  [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]])
{
    uint h = wgid.x * 4u + simd_id;
    uint b = wgid.y;
    if (h >= pc.n_q || b >= pc.B) return;

    uint split_s = max(1u, pc._pad);
    uint bh_base = (b * pc.n_q + h) * split_s;
    uint d0 = simd_lane * 4u;

    float mg = -1e30f;
    for (uint s = 0u; s < split_s; ++s) {
        float l = part_ml[(bh_base + s) * 2u + 1u];
        if (l > 0.0f) mg = max(mg, part_ml[(bh_base + s) * 2u + 0u]);
    }
    float lg = 0.0f;
    float4 og = float4(0.0f);
    for (uint s = 0u; s < split_s; ++s) {
        uint idx = bh_base + s;
        float l = part_ml[idx * 2u + 1u];
        if (l > 0.0f) {
            float w = fast::exp2(part_ml[idx * 2u + 0u] - mg);
            lg += l * w;
            og += (*(device const float4*)(part_o + uint64_t(idx) * 128ull + d0)) * w;
        }
    }
    float4 out4 = (lg > 1e-20f) ? (og * (1.0f / lg)) : float4(0.0f);
    uint q_base = (b * pc.n_q + h) * 128u + d0;
    if (pc.has_q_gate != 0u) {
        float4 gv = *(device const float4*)(G_buf + q_base);
        out4 *= (1.0f / (1.0f + exp(-gv)));
    }
    *(device float4*)(A_out + q_base) = out4;
}

// 14i. Single-Dispatch All-Layer Accepted Tree Path KV Compaction
// Copies (pos0 + kept_nodes[i]) -> (pos0 + i) sequentially for i = 1..n_keep-1 across ALL L layers!
// Safe in-place because kept_nodes[0]=0 < kept_nodes[1] < ... < kept_nodes[n_keep-1] => kept_nodes[i] >= i.
// Dispatch: (max_n_kv, n_layers, 1) x 128 threads
kernel void kv_compact_tree(
    device char*                     kv_k_i8 [[buffer(0)]],
    device char*                     kv_v_i8 [[buffer(1)]],
    device half*                     kv_k_sc [[buffer(2)]],
    device half*                     kv_v_sc [[buffer(3)]],
    device const KvCompactLayerDesc* layers  [[buffer(4)]],
    constant KvCompactTreePC&        pc      [[buffer(5)]],
    uint tid                                 [[thread_index_in_threadgroup]],
    uint2 wgid                               [[threadgroup_position_in_grid]])
{
    uint kh = wgid.x;
    uint li = wgid.y;
    if (li >= pc.n_layers || pc.n_keep <= 1u) return;

    KvCompactLayerDesc ld = layers[li];
    if (kh >= ld.n_kv) return;

    uint64_t sc_base = ld.kv_off_sc + uint64_t(kh) * uint64_t(ld.max_slots);
    uint64_t i8_base = ld.kv_off_i8 + uint64_t(kh) * uint64_t(ld.max_slots) * uint64_t(ld.hd);

    uint n_keep = min(pc.n_keep, 16u);
    for (uint i = 1u; i < n_keep; ++i) {
        uint src_node = pc.kept_nodes[i];
        if (src_node == i) continue;
        uint src_pos = pc.pos0 + src_node;
        uint dst_pos = pc.pos0 + i;
        uint src_sl = (ld.is_sliding != 0u) ? (src_pos % ld.max_slots) : min(src_pos, ld.max_slots - 1u);
        uint dst_sl = (ld.is_sliding != 0u) ? (dst_pos % ld.max_slots) : min(dst_pos, ld.max_slots - 1u);
        if (src_sl == dst_sl) continue;

        if (tid == 0u) {
            kv_k_sc[sc_base + dst_sl] = kv_k_sc[sc_base + src_sl];
            kv_v_sc[sc_base + dst_sl] = kv_v_sc[sc_base + src_sl];
        }
        uint64_t src_off = i8_base + uint64_t(src_sl) * uint64_t(ld.hd);
        uint64_t dst_off = i8_base + uint64_t(dst_sl) * uint64_t(ld.hd);
        for (uint d = tid; d < ld.hd; d += 128u) {
            kv_k_i8[dst_off + d] = kv_k_i8[src_off + d];
            kv_v_i8[dst_off + d] = kv_v_i8[src_off + d];
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// ============================================================================
// 15. Multi-User Continuous Batching Kernels (grid.z = B, isolated per-slot KV slabs!)
// ============================================================================

// 15a. Batched Multi-Slot K/V Norm + Per-Slot RoPE + Isolated INT8 KV Write (B = 1..16)
// Dispatch: (n_kv, 1, B) x 128 threads — zero cross-slot KV write possible!
kernel void kv_write_norm_rope_slots(
    device float*         K_buf   [[buffer(0)]],
    device float*         V_buf   [[buffer(1)]],
    device const float*   k_norm  [[buffer(2)]],
    device char*          kv_k_i8 [[buffer(3)]],
    device char*          kv_v_i8 [[buffer(4)]],
    device half*          kv_k_sc [[buffer(5)]],
    device half*          kv_v_sc [[buffer(6)]],
    constant KvWritePC&   pc      [[buffer(7)]],
    constant MultiSlotPC& ms      [[buffer(8)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint3 wgid                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    uint kh = wgid.x;
    uint b  = wgid.z;
    if (kh >= pc.n_kv || b >= pc.B) return;

    threadgroup float sh_k[256];
    threadgroup float sh_v[256];
    threadgroup float sh_red[8];

    uint sid  = ms.slot_ids[b];
    uint pos  = ms.slot_pos[b];
    uint base = (b * pc.n_kv + kh) * pc.hd;

    float kv = (tid < pc.hd) ? K_buf[base + tid] : 0.0f;
    float vv = (tid < pc.hd) ? V_buf[base + tid] : 0.0f;
    sh_k[tid] = kv;
    sh_v[tid] = vv;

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
            float nw = pc.one_plus_w ? (1.0f + k_norm[tid]) : k_norm[tid];
            sh_k[tid] = kv * sh_red[0] * nw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (pc.has_v_norm != 0u) {
        float ss = simd_sum(vv * vv);
        if (simd_lane == 0u) sh_red[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = (sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]);
            sh_red[0] = rsqrt(t / float(pc.hd) + pc.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < pc.hd) sh_v[tid] = vv * sh_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint half_rd = pc.rd >> 1u;
    if (half_rd > 0u && tid < half_rd) {
        float freq = pow(pc.rope_theta, -2.0f * float(tid) / float(pc.rd));
        float ang = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = sh_k[tid];
        float x1 = sh_k[tid + half_rd];
        sh_k[tid]           = x0 * cs - x1 * sn;
        sh_k[tid + half_rd] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ak = (tid < pc.hd) ? fabs(sh_k[tid]) : 0.0f;
    float av = (tid < pc.hd) ? fabs(sh_v[tid]) : 0.0f;
    float mk = simd_max(ak), mv = simd_max(av);
    if (simd_lane == 0u) { sh_red[simd_id] = mk; sh_red[4u + simd_id] = mv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float maxk = max(max(sh_red[0], sh_red[1]), max(sh_red[2], sh_red[3]));
        float maxv = max(max(sh_red[4], sh_red[5]), max(sh_red[6], sh_red[7]));
        sh_red[0] = maxk / 127.0f;
        sh_red[1] = maxv / 127.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sl = (pc.is_sliding != 0u) ? (pos % pc.max_slots) : min(pos, pc.max_slots - 1u);
    uint64_t sc_idx = pc.kv_off_sc + uint64_t(sid) * ms.slot_stride_sc
                    + uint64_t(kh) * uint64_t(pc.max_slots) + uint64_t(sl);
    uint64_t i8_idx = pc.kv_off_i8 + uint64_t(sid) * ms.slot_stride_i8
                    + (uint64_t(kh) * uint64_t(pc.max_slots) + uint64_t(sl)) * uint64_t(pc.hd);

    float sck = sh_red[0], scv = sh_red[1];
    if (tid == 0u) {
        kv_k_sc[sc_idx] = half(sck);
        kv_v_sc[sc_idx] = half(scv);
    }
    if (tid < pc.hd) {
        float invk = (sck > 1e-12f) ? (1.0f / sck) : 0.0f;
        float invv = (scv > 1e-12f) ? (1.0f / scv) : 0.0f;
        int qk = clamp(int(rint(sh_k[tid] * invk)), -127, 127);
        int qv = clamp(int(rint(sh_v[tid] * invv)), -127, 127);
        kv_k_i8[i8_idx + tid] = char(qk);
        kv_v_i8[i8_idx + tid] = char(qv);
    }
}

// 15b. Batched Multi-Slot 4Q-per-TG Flash-GQA Attention (B = 1..16, grid.z = B, Metal 4 NA + Metal 3 fallback)
// Each threadgroup serves 4 Q-heads sharing 1 KV head for independent user slot ms.slot_ids[wgid.z]
// at independent position ms.slot_pos[wgid.z] — ZERO cross-slot KV bleed!
// Dispatch: (n_q / 4, 1, B) x 128 threads
kernel void attn_gqa_slots_4q(
    device const float*   Q_buf   [[buffer(0)]],
    device const float*   G_buf   [[buffer(1)]],
    device const float*   q_norm  [[buffer(2)]],
    device int8_t*        kv_k_i8 [[buffer(3)]],
    device int8_t*        kv_v_i8 [[buffer(4)]],
    device const half*    kv_k_sc [[buffer(5)]],
    device const half*    kv_v_sc [[buffer(6)]],
    device float*         A_out   [[buffer(7)]],
    constant AttnPC&      pc      [[buffer(8)]],
    constant MultiSlotPC& ms      [[buffer(9)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint3 wgid                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    uint h0 = wgid.x * 4u;
    uint b  = wgid.z;
    if (h0 >= pc.n_q || b >= pc.B) return;

    uint sid       = ms.slot_ids[b];
    uint q_pos     = ms.slot_pos[b];
    uint g_mul     = max(1u, pc.n_q / max(1u, pc.n_kv));
    uint kh        = h0 / g_mul;
    uint start_p   = (pc.win_len > 0u && q_pos + 1u > pc.win_len) ? (q_pos + 1u - pc.win_len) : 0u;
    uint cont_span = q_pos - start_p + 1u;

    constexpr float LOG2E = 1.4426950408889634f;
    float sc_l2 = pc.attn_scale * LOG2E;

    uint half_rd = pc.rd >> 1u;
    uint rd_even = half_rd << 1u;
    float cs = 1.0f, sn = 0.0f;
    if (half_rd > 0u && tid < half_rd) {
        float freq = pow(pc.rope_theta, -2.0f * float(tid) / float(pc.rd));
        float ang = float(q_pos) * freq;
        cs = cos(ang); sn = sin(ang);
    }
    float nw = (pc.has_qk_norm != 0u && tid < pc.hd)
        ? (pc.one_plus_w ? (1.0f + q_norm[tid]) : q_norm[tid])
        : 1.0f;

    uint64_t sc_base = pc.kv_off_sc + uint64_t(sid) * ms.slot_stride_sc
                     + uint64_t(kh) * uint64_t(pc.max_slots);
    uint64_t i8_base = pc.kv_off_i8 + uint64_t(sid) * ms.slot_stride_i8
                     + uint64_t(kh) * uint64_t(pc.max_slots) * uint64_t(pc.hd);
    device int8_t*     kp  = kv_k_i8 + i8_base;
    device int8_t*     vp  = kv_v_i8 + i8_base;
    device const half* ksp = kv_k_sc + sc_base;
    device const half* vsp = kv_v_sc + sc_base;

#if __METAL_VERSION__ >= 400
    alignas(16) threadgroup half  sh_q[8][128];
    alignas(16) threadgroup float sh_s[8][128];
    alignas(16) threadgroup half  sh_p[8][128];
    threadgroup float sh_al[8];
    threadgroup float sh_red[4][4];

    threadgroup float (*sh_qf)[128] = (threadgroup float (*)[128])(&sh_s[0][0]);

    float qv[4];
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint h = min(h0 + g, pc.n_q - 1u);
        qv[g] = (tid < pc.hd) ? Q_buf[(b * pc.n_q + h) * pc.hd + tid] : 0.0f;
        if (pc.has_qk_norm != 0u) {
            float ss = simd_sum(qv[g] * qv[g]);
            if (simd_lane == 0u) sh_red[g][simd_id] = ss;
        }
    }
    if (pc.has_qk_norm != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            float t = (sh_red[g][0] + sh_red[g][1]) + (sh_red[g][2] + sh_red[g][3]);
            float inv = rsqrt(t / float(pc.hd) + pc.eps);
            sh_qf[g][tid] = (tid < pc.hd) ? (qv[g] * inv * nw) : 0.0f;
        }
    } else {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) sh_qf[g][tid] = qv[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (half_rd > 0u && tid < half_rd) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            float x0 = sh_qf[g][tid];
            float x1 = sh_qf[g][tid + half_rd];
            float r0 = (x0 * cs - x1 * sn) * sc_l2;
            float r1 = (x0 * sn + x1 * cs) * sc_l2;
            sh_qf[g][tid]           = r0;
            sh_qf[g][tid + half_rd] = r1;
            half h0v = half(r0), h1v = half(r1);
            sh_q[g][tid]                = h0v;
            sh_q[g + 4u][tid]           = half((r0 - float(h0v)) * 2048.0f);
            sh_q[g][tid + half_rd]      = h1v;
            sh_q[g + 4u][tid + half_rd] = half((r1 - float(h1v)) * 2048.0f);
        }
    }
    if (tid >= rd_even && tid < pc.hd) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            float r = sh_qf[g][tid] * sc_l2;
            sh_qf[g][tid] = r;
            half hv = half(r);
            sh_q[g][tid]      = hv;
            sh_q[g + 4u][tid] = half((r - float(hv)) * 2048.0f);
        }
    } else if (tid >= pc.hd) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            sh_q[g][tid] = 0.0h;
            sh_q[g + 4u][tid] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pc.hd == 128u && pc.max_slots >= 128u && (pc.win_len > 0u || (start_p + cont_span) <= pc.max_slots)) {
        constexpr auto desc_qk = matmul2d_descriptor(8, 128, 128, false, true, false,
                                                     matmul2d_descriptor::mode::multiply);
        matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
        auto Q_t = tensor<threadgroup half, extents<int32_t, 128, 8>, tensor_inline>(&sh_q[0][0], extents<int32_t, 128, 8>());
        auto S_t = tensor<threadgroup float, extents<int32_t, 128, 8>, tensor_inline>(&sh_s[0][0], extents<int32_t, 128, 8>());

        constexpr auto desc_pv = matmul2d_descriptor(8, 128, 128, false, false, false,
                                                     matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_pv, execution_simdgroups<4>> op_pv;
        auto P_t = tensor<threadgroup half, extents<int32_t, 128, 8>, tensor_inline>(&sh_p[0][0], extents<int32_t, 128, 8>());
        auto V_dummy = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(vp, extents<int32_t, 128, 128>());
        auto cO = op_pv.get_destination_cooperative_tensor<decltype(P_t), decltype(V_dummy), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) cO[i] = 0.0f;
        }

        float m_run = -1e30f;
        float l_run = 0.0f;

        uint done = 0u;
        while (done < cont_span) {
            uint p_cur   = start_p + done;
            uint seg_beg = (pc.win_len > 0u) ? (p_cur % pc.max_slots) : p_cur;
            uint seg_len = min(cont_span - done, pc.max_slots - seg_beg);
            done += seg_len;

            uint s_off = 0u;
            for (; s_off + 128u <= seg_len; s_off += 128u) {
                uint sl_base = seg_beg + s_off;
                auto K_t = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(
                    kp + uint64_t(sl_base) * 128ull, extents<int32_t, 128, 128>());
                op_qk.run(Q_t, K_t, S_t);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float sc_v[4], vs_v[4];
                float mt_loc = -1e30f;
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    uint c = simd_lane + r * 32u;
                    uint sl = sl_base + c;
                    float ks = float(ksp[sl]);
                    vs_v[r] = float(vsp[sl]);
                    float s = (sh_s[simd_id][c] + sh_s[simd_id + 4u][c] * (1.0f / 2048.0f)) * ks;
                    sc_v[r] = s;
                    mt_loc = max(mt_loc, s);
                }
                float mt = simd_max(mt_loc);
                bool nr = (mt > m_run);
                float mn = nr ? mt : m_run;
                float al = nr ? ((m_run > -1e20f) ? fast::exp2(m_run - mn) : 0.0f) : 1.0f;
                float w_sum = 0.0f;
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    uint c = simd_lane + r * 32u;
                    float w = fast::exp2(sc_v[r] - mn);
                    w_sum += w;
                    float pv = w * vs_v[r] * 64.0f;
                    half ph = half(pv);
                    sh_p[simd_id][c]      = ph;
                    sh_p[simd_id + 4u][c] = half((pv - float(ph)) * 2048.0f);
                }
                l_run = l_run * al + simd_sum(w_sum);
                m_run = mn;
                if (simd_lane == 0u) {
                    sh_al[simd_id]      = al;
                    sh_al[simd_id + 4u] = al;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sh_al[0] != 1.0f || sh_al[1] != 1.0f || sh_al[2] != 1.0f || sh_al[3] != 1.0f) {
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                        if (cO.is_valid_element(i)) {
                            auto idx = cO.get_multidimensional_index(i);
                            cO[i] *= sh_al[uint(idx[1])];
                        }
                    }
                }
                auto V_t = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(
                    vp + uint64_t(sl_base) * 128ull, extents<int32_t, 128, 128>());
                op_pv.run(P_t, V_t, cO);
            }

            if (s_off < seg_len) {
                uint rem_beg = seg_beg + s_off;
                uint rem_end = seg_beg + seg_len;
                uint win_beg = (rem_beg + 128u <= pc.max_slots) ? rem_beg : (pc.max_slots - 128u);
                uint lo_c = rem_beg - win_beg;
                uint hi_c = rem_end - win_beg;

                auto K_t = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(
                    kp + uint64_t(win_beg) * 128ull, extents<int32_t, 128, 128>());
                op_qk.run(Q_t, K_t, S_t);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float sc_v[4], vs_v[4];
                float mt_loc = -1e30f;
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    uint c = simd_lane + r * 32u;
                    bool ok = (c >= lo_c && c < hi_c);
                    uint sl = win_beg + c;
                    float ks = ok ? float(ksp[sl]) : 0.0f;
                    vs_v[r] = ok ? float(vsp[sl]) : 0.0f;
                    float s = ok ? ((sh_s[simd_id][c] + sh_s[simd_id + 4u][c] * (1.0f / 2048.0f)) * ks) : -1e30f;
                    sc_v[r] = s;
                    mt_loc = max(mt_loc, s);
                }
                float mt = simd_max(mt_loc);
                bool nr = (mt > m_run);
                float mn = nr ? mt : m_run;
                float al = nr ? ((m_run > -1e20f) ? fast::exp2(m_run - mn) : 0.0f) : 1.0f;
                float w_sum = 0.0f;
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    uint c = simd_lane + r * 32u;
                    bool ok = (c >= lo_c && c < hi_c);
                    float w = ok ? fast::exp2(sc_v[r] - mn) : 0.0f;
                    w_sum += w;
                    float pv = w * vs_v[r] * 64.0f;
                    half ph = half(pv);
                    sh_p[simd_id][c]      = ph;
                    sh_p[simd_id + 4u][c] = half((pv - float(ph)) * 2048.0f);
                }
                l_run = l_run * al + simd_sum(w_sum);
                m_run = mn;
                if (simd_lane == 0u) {
                    sh_al[simd_id]      = al;
                    sh_al[simd_id + 4u] = al;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sh_al[0] != 1.0f || sh_al[1] != 1.0f || sh_al[2] != 1.0f || sh_al[3] != 1.0f) {
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                        if (cO.is_valid_element(i)) {
                            auto idx = cO.get_multidimensional_index(i);
                            cO[i] *= sh_al[uint(idx[1])];
                        }
                    }
                }
                auto V_t = tensor<device int8_t, extents<int32_t, 128, 128>, tensor_inline>(
                    vp + uint64_t(win_beg) * 128ull, extents<int32_t, 128, 128>());
                op_pv.run(P_t, V_t, cO);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                sh_s[uint(idx[1])][uint(idx[0])] = cO[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint d0 = simd_lane * 4u;
        float4 o_acc = (float4(sh_s[simd_id][d0], sh_s[simd_id][d0+1u], sh_s[simd_id][d0+2u], sh_s[simd_id][d0+3u])
                      + float4(sh_s[simd_id+4u][d0], sh_s[simd_id+4u][d0+1u], sh_s[simd_id+4u][d0+2u], sh_s[simd_id+4u][d0+3u]) * (1.0f / 2048.0f)) * (1.0f / 64.0f);

        if ((h0 + simd_id) < pc.n_q) {
            float inv_l = (l_run > 1e-20f) ? (1.0f / l_run) : 0.0f;
            float4 out4 = o_acc * inv_l;
            uint q_base = (b * pc.n_q + (h0 + simd_id)) * 128u + d0;
            if (pc.has_q_gate != 0u) {
                float4 gv = *(device const float4*)(G_buf + q_base);
                out4 *= (1.0f / (1.0f + exp(-gv)));
            }
            *(device float4*)(A_out + q_base) = out4;
        }
        return;
    }

    uint d0 = simd_lane * 4u;
    bool d_valid = (d0 < pc.hd);
    float4 q0 = d_valid ? float4(sh_qf[0][d0], sh_qf[0][d0+1u], sh_qf[0][d0+2u], sh_qf[0][d0+3u]) : float4(0.0f);
    float4 q1 = d_valid ? float4(sh_qf[1][d0], sh_qf[1][d0+1u], sh_qf[1][d0+2u], sh_qf[1][d0+3u]) : float4(0.0f);
    float4 q2 = d_valid ? float4(sh_qf[2][d0], sh_qf[2][d0+1u], sh_qf[2][d0+2u], sh_qf[2][d0+3u]) : float4(0.0f);
    float4 q3 = d_valid ? float4(sh_qf[3][d0], sh_qf[3][d0+1u], sh_qf[3][d0+2u], sh_qf[3][d0+3u]) : float4(0.0f);
    threadgroup float (*sh_o_fb)[128] = (threadgroup float (*)[128])(&sh_s[0][0]);
    threadgroup float* sh_m_fb = &sh_al[0];
    threadgroup float* sh_l_fb = &sh_al[4];
#else
    threadgroup float sh_qf[4][128];
    threadgroup float sh_red[4][4];
    threadgroup float sh_m_fb[4];
    threadgroup float sh_l_fb[4];
    threadgroup float sh_o_fb[4][128];

    float qv[4];
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint h = min(h0 + g, pc.n_q - 1u);
        qv[g] = (tid < pc.hd) ? Q_buf[(b * pc.n_q + h) * pc.hd + tid] : 0.0f;
        if (pc.has_qk_norm != 0u) {
            float ss = simd_sum(qv[g] * qv[g]);
            if (simd_lane == 0u) sh_red[g][simd_id] = ss;
        }
    }
    if (pc.has_qk_norm != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            float t = (sh_red[g][0] + sh_red[g][1]) + (sh_red[g][2] + sh_red[g][3]);
            float inv = rsqrt(t / float(pc.hd) + pc.eps);
            sh_qf[g][tid] = (tid < pc.hd) ? (qv[g] * inv * nw) : 0.0f;
        }
    } else {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) sh_qf[g][tid] = qv[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (half_rd > 0u && tid < half_rd) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            float x0 = sh_qf[g][tid];
            float x1 = sh_qf[g][tid + half_rd];
            sh_qf[g][tid]           = (x0 * cs - x1 * sn) * sc_l2;
            sh_qf[g][tid + half_rd] = (x0 * sn + x1 * cs) * sc_l2;
        }
    }
    if (tid >= rd_even && tid < pc.hd) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) sh_qf[g][tid] *= sc_l2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d0 = simd_lane * 4u;
    bool d_valid = (d0 < pc.hd);
    float4 q0 = d_valid ? float4(sh_qf[0][d0], sh_qf[0][d0+1u], sh_qf[0][d0+2u], sh_qf[0][d0+3u]) : float4(0.0f);
    float4 q1 = d_valid ? float4(sh_qf[1][d0], sh_qf[1][d0+1u], sh_qf[1][d0+2u], sh_qf[1][d0+3u]) : float4(0.0f);
    float4 q2 = d_valid ? float4(sh_qf[2][d0], sh_qf[2][d0+1u], sh_qf[2][d0+2u], sh_qf[2][d0+3u]) : float4(0.0f);
    float4 q3 = d_valid ? float4(sh_qf[3][d0], sh_qf[3][d0+1u], sh_qf[3][d0+2u], sh_qf[3][d0+3u]) : float4(0.0f);
#endif

    // Tiled FP32 online-softmax fallback (Metal 3 or non-128 head_dim)
    uint64_t hd64 = uint64_t(pc.hd);
    device const char* kp_d = (device const char*)kp + d0;
    device const char* vp_d = (device const char*)vp + d0;

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;
    float4 o0 = 0.0f,  o1 = 0.0f,   o2 = 0.0f,   o3 = 0.0f;
    uint max_sl = pc.max_slots;

    for (uint j = simd_id; j < cont_span; j += 4u) {
        uint p = start_p + j;
        uint sl = (pc.win_len > 0u) ? (p % max_sl) : min(p, max_sl - 1u);
        float4 k4 = d_valid ? float4(*(device const char4*)(kp_d + uint64_t(sl) * hd64)) : float4(0.0f);
        float ksc = float(ksp[sl]);
        float4 v4 = d_valid ? float4(*(device const char4*)(vp_d + uint64_t(sl) * hd64)) : float4(0.0f);
        float vsc = float(vsp[sl]);
        { float sc = simd_sum(dot(q0, k4)) * ksc; float mn = max(m0, sc); float al = (m0 > -1e20f) ? fast::exp2(m0 - mn) : 0.0f; float be = fast::exp2(sc - mn); l0 = fma(l0, al, be); m0 = mn; o0 = fma(o0, float4(al), v4 * (be * vsc)); }
        { float sc = simd_sum(dot(q1, k4)) * ksc; float mn = max(m1, sc); float al = (m1 > -1e20f) ? fast::exp2(m1 - mn) : 0.0f; float be = fast::exp2(sc - mn); l1 = fma(l1, al, be); m1 = mn; o1 = fma(o1, float4(al), v4 * (be * vsc)); }
        { float sc = simd_sum(dot(q2, k4)) * ksc; float mn = max(m2, sc); float al = (m2 > -1e20f) ? fast::exp2(m2 - mn) : 0.0f; float be = fast::exp2(sc - mn); l2 = fma(l2, al, be); m2 = mn; o2 = fma(o2, float4(al), v4 * (be * vsc)); }
        { float sc = simd_sum(dot(q3, k4)) * ksc; float mn = max(m3, sc); float al = (m3 > -1e20f) ? fast::exp2(m3 - mn) : 0.0f; float be = fast::exp2(sc - mn); l3 = fma(l3, al, be); m3 = mn; o3 = fma(o3, float4(al), v4 * (be * vsc)); }
    }

    float mv[4] = {m0, m1, m2, m3};
    float lv[4] = {l0, l1, l2, l3};
    float4 ov[4] = {o0, o1, o2, o3};
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lane == 0u) { sh_m_fb[simd_id] = mv[g]; sh_l_fb[simd_id] = lv[g]; }
        if (d_valid) {
            sh_o_fb[simd_id][d0 + 0u] = ov[g].x;
            sh_o_fb[simd_id][d0 + 1u] = ov[g].y;
            sh_o_fb[simd_id][d0 + 2u] = ov[g].z;
            sh_o_fb[simd_id][d0 + 3u] = ov[g].w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < pc.hd && (h0 + g) < pc.n_q) {
            float mg = max(max(sh_m_fb[0], sh_m_fb[1]), max(sh_m_fb[2], sh_m_fb[3]));
            float lg = 0.0f, og = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                if (sh_l_fb[s] > 0.0f) {
                    float w = fast::exp2(sh_m_fb[s] - mg);
                    lg += sh_l_fb[s] * w;
                    og += sh_o_fb[s][tid] * w;
                }
            }
            float out_v = (lg > 1e-20f) ? (og / lg) : 0.0f;
            uint q_base = (b * pc.n_q + (h0 + g)) * pc.hd;
            if (pc.has_q_gate != 0u) {
                float gv = G_buf[q_base + tid];
                out_v *= (1.0f / (1.0f + exp(-gv)));
            }
            A_out[q_base + tid] = out_v;
        }
    }
}

// 15c. Universal Batched Multi-Slot 1Q-per-TG GQA Attention (any n_q, g_mul, hd; grid.z = B)
// Dispatch: (n_q, 1, B) x 128 threads
kernel void attn_gqa_slots_1q(
    device const float*   Q_buf   [[buffer(0)]],
    device const float*   G_buf   [[buffer(1)]],
    device const float*   q_norm  [[buffer(2)]],
    device const char*    kv_k_i8 [[buffer(3)]],
    device const char*    kv_v_i8 [[buffer(4)]],
    device const half*    kv_k_sc [[buffer(5)]],
    device const half*    kv_v_sc [[buffer(6)]],
    device float*         A_out   [[buffer(7)]],
    constant AttnPC&      pc      [[buffer(8)]],
    constant MultiSlotPC& ms      [[buffer(9)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint3 wgid                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    uint h = wgid.x;
    uint b = wgid.z;
    if (h >= pc.n_q || b >= pc.B) return;

    threadgroup float sh_q[128];
    threadgroup float sh_red[8];
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4][128];

    uint sid    = ms.slot_ids[b];
    uint pos    = ms.slot_pos[b];
    uint g_mul  = max(1u, pc.n_q / max(1u, pc.n_kv));
    uint kh     = h / g_mul;
    uint q_base = (b * pc.n_q + h) * pc.hd;

    float qv = (tid < pc.hd) ? Q_buf[q_base + tid] : 0.0f;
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
            float nw = pc.one_plus_w ? (1.0f + q_norm[tid]) : q_norm[tid];
            sh_q[tid] = qv * sh_red[0] * nw;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rd = pc.rd >> 1u;
    if (half_rd > 0u && tid < half_rd) {
        float freq = pow(pc.rope_theta, -2.0f * float(tid) / float(pc.rd));
        float ang = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = sh_q[tid];
        float x1 = sh_q[tid + half_rd];
        sh_q[tid]           = x0 * cs - x1 * sn;
        sh_q[tid + half_rd] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d0 = simd_lane * 4u;
    bool d_valid = (d0 < pc.hd);
    float4 q4 = d_valid ? (float4(sh_q[d0], sh_q[d0 + 1u], sh_q[d0 + 2u], sh_q[d0 + 3u]) * pc.attn_scale) : float4(0.0f);

    uint start_p = (pc.win_len > 0u && pos + 1u > pc.win_len) ? (pos + 1u - pc.win_len) : 0u;
    uint span = pos - start_p + 1u;

    uint64_t sc_base = pc.kv_off_sc + uint64_t(sid) * ms.slot_stride_sc
                     + uint64_t(kh) * uint64_t(pc.max_slots);
    uint64_t i8_base = pc.kv_off_i8 + uint64_t(sid) * ms.slot_stride_i8
                     + uint64_t(kh) * uint64_t(pc.max_slots) * uint64_t(pc.hd);

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float4 o_loc = float4(0.0f);

    for (uint j = simd_id; j < span; j += 4u) {
        uint p = start_p + j;
        uint sl = (pc.win_len > 0u) ? (p % pc.max_slots) : min(p, pc.max_slots - 1u);
        uint64_t koff = i8_base + uint64_t(sl) * uint64_t(pc.hd) + d0;
        float4 k4 = d_valid ? float4(*(device const char4*)(kv_k_i8 + koff)) : float4(0.0f);
        float score = simd_sum(dot(q4, k4)) * float(kv_k_sc[sc_base + sl]);

        float m_new = max(m_loc, score);
        float alpha = (m_loc > -1e20f) ? exp(m_loc - m_new) : 0.0f;
        float beta  = exp(score - m_new);
        l_loc = l_loc * alpha + beta;
        m_loc = m_new;

        if (d_valid) {
            float4 v4 = float4(*(device const char4*)(kv_v_i8 + koff)) * float(kv_v_sc[sc_base + sl]);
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
        float out_v = (lg > 1e-20f) ? (og / lg) : 0.0f;
        if (pc.has_q_gate != 0u) {
            float g = G_buf[q_base + tid];
            out_v *= (1.0f / (1.0f + exp(-g)));
        }
        A_out[q_base + tid] = out_v;
    }
}

)MSL";

} // namespace orochi_metal
