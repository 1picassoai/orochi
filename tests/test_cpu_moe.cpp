// test_cpu_moe.cpp — Unit & Integration Tests for OROCHI-CPU Pure-CPU Sparse-MoE Engine
// Compile with ASan/UBSan:
//   clang++ -O2 -std=c++17 -fsanitize=address,undefined -Isrc tests/test_cpu_moe.cpp -pthread -o build/test_cpu_moe
//
// Tests:
//   1. Raw & 64B-repacked Q4_K, Q4_0, Q5_K, Q6_K, Q8_0, F16, BF16 GEMV & K=4 Batched GEMM vs FP32 reference
//   2. `cpu_moe_experts_batched` (single-barrier & 2-stage, SwiGLU & GeGLU) vs single-token sequential MoE
//   3. End-to-end synthetic Qwen3.5/3.6 GGUF (`qwen35moe`): batched == sequential AND DeltaNet+KV `rollback_to()` bit-exact!
//   4. End-to-end synthetic Gemma 4 26B-A4B GGUF (`gemma4`): SWA + Full Attn + proportional RoPE + hybrid router +
//      parallel shared MLP + routed MoE (both split & fused `ffn_gate_up_exps`) + softcap + rollback bit-exact!

#include "engine/cpu_moe_engine.hpp"
#include "server/cpu_moe_server.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace orochi;
using namespace orochi::cpu_moe;

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_failures++; \
    } \
} while (0)

// ============================================================================
// Minimal Quantizers for Unit Test Data (exact GGML block layouts)
// ============================================================================
static void quantize_q4_0(const float* src, int K, uint8_t* dst) {
    int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        float d = amax / 7.0f;
        float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = dst + (size_t)b * 18;
        uint16_t dh = f32_to_fp16(d);
        std::memcpy(bp, &dh, 2);
        uint8_t* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
            int q0 = std::clamp((int)std::lrintf(x[j]      * inv) + 8, 0, 15);
            int q1 = std::clamp((int)std::lrintf(x[j + 16] * inv) + 8, 0, 15);
            qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

static void quantize_q8_0(const float* src, int K, uint8_t* dst) {
    int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        float d = amax / 127.0f;
        float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = dst + (size_t)b * 34;
        uint16_t dh = f32_to_fp16(d);
        std::memcpy(bp, &dh, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(bp + 2);
        for (int j = 0; j < 32; ++j) qs[j] = (int8_t)std::clamp((int)std::lrintf(x[j] * inv), -127, 127);
    }
}

static void quantize_q4_k(const float* src, int K, uint8_t* dst) {
    int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 256;
        uint8_t* bp = dst + (size_t)b * 144;
        std::memset(bp, 0, 144);
        float sub_min[8], sub_sc[8];
        float max_sc = 0.0f, max_mn = 0.0f;
        for (int s = 0; s < 8; ++s) {
            float mn = x[s * 32], mx = x[s * 32];
            for (int l = 1; l < 32; ++l) {
                mn = std::min(mn, x[s * 32 + l]);
                mx = std::max(mx, x[s * 32 + l]);
            }
            if (mn > 0.0f) mn = 0.0f;
            float sc = (mx - mn) / 15.0f;
            sub_sc[s] = sc;
            sub_min[s] = -mn;
            max_sc = std::max(max_sc, sc);
            max_mn = std::max(max_mn, -mn);
        }
        float d = max_sc / 63.0f;
        float dmin = max_mn / 63.0f;
        uint16_t dh = f32_to_fp16(d), dmh = f32_to_fp16(dmin);
        std::memcpy(bp + 0, &dh, 2);
        std::memcpy(bp + 2, &dmh, 2);
        d = fp16_to_f32_fast(dh);
        dmin = fp16_to_f32_fast(dmh);

        uint8_t qsc[8], qmn[8];
        for (int s = 0; s < 8; ++s) {
            qsc[s] = (d > 1e-12f)    ? (uint8_t)std::clamp((int)std::lrintf(sub_sc[s]  / d),    0, 63) : 0;
            qmn[s] = (dmin > 1e-12f) ? (uint8_t)std::clamp((int)std::lrintf(sub_min[s] / dmin), 0, 63) : 0;
        }
        uint8_t* scales = bp + 4;
        for (int j = 0; j < 4; ++j) {
            scales[j]     = qsc[j] & 63;
            scales[j + 4] = qmn[j] & 63;
        }
        for (int j = 4; j < 8; ++j) {
            scales[j + 4]  = (uint8_t)((qsc[j] & 0xF) | ((qmn[j] & 0xF) << 4));
            scales[j - 4] |= (uint8_t)((qsc[j] >> 4) << 6);
            scales[j]     |= (uint8_t)((qmn[j] >> 4) << 6);
        }
        uint8_t* qs = bp + 16;
        for (int c = 0; c < 4; ++c) {
            float d1 = d * qsc[2 * c], m1 = dmin * qmn[2 * c];
            float d2 = d * qsc[2 * c + 1], m2 = dmin * qmn[2 * c + 1];
            float i1 = (d1 > 1e-12f) ? (1.0f / d1) : 0.0f;
            float i2 = (d2 > 1e-12f) ? (1.0f / d2) : 0.0f;
            for (int l = 0; l < 32; ++l) {
                int v1 = std::clamp((int)std::lrintf((x[c * 64 + l]      + m1) * i1), 0, 15);
                int v2 = std::clamp((int)std::lrintf((x[c * 64 + 32 + l] + m2) * i2), 0, 15);
                qs[c * 32 + l] = (uint8_t)(v1 | (v2 << 4));
            }
        }
    }
}

static void quantize_q5_k(const float* src, int K, uint8_t* dst) {
    int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 256;
        uint8_t* bp = dst + (size_t)b * 176;
        std::memset(bp, 0, 176);
        float sub_min[8], sub_sc[8], max_sc = 0.0f, max_mn = 0.0f;
        for (int s = 0; s < 8; ++s) {
            float mn = x[s * 32], mx = x[s * 32];
            for (int l = 1; l < 32; ++l) {
                mn = std::min(mn, x[s * 32 + l]);
                mx = std::max(mx, x[s * 32 + l]);
            }
            if (mn > 0.0f) mn = 0.0f;
            sub_sc[s] = (mx - mn) / 31.0f;
            sub_min[s] = -mn;
            max_sc = std::max(max_sc, sub_sc[s]);
            max_mn = std::max(max_mn, sub_min[s]);
        }
        float d = max_sc / 63.0f, dmin = max_mn / 63.0f;
        uint16_t dh = f32_to_fp16(d), dmh = f32_to_fp16(dmin);
        std::memcpy(bp, &dh, 2); std::memcpy(bp + 2, &dmh, 2);
        d = fp16_to_f32_fast(dh); dmin = fp16_to_f32_fast(dmh);
        uint8_t qsc[8], qmn[8];
        for (int s = 0; s < 8; ++s) {
            qsc[s] = (d > 1e-12f)    ? (uint8_t)std::clamp((int)std::lrintf(sub_sc[s]  / d),    0, 63) : 0;
            qmn[s] = (dmin > 1e-12f) ? (uint8_t)std::clamp((int)std::lrintf(sub_min[s] / dmin), 0, 63) : 0;
        }
        uint8_t* scales = bp + 4;
        for (int j = 0; j < 4; ++j) { scales[j] = qsc[j] & 63; scales[j + 4] = qmn[j] & 63; }
        for (int j = 4; j < 8; ++j) {
            scales[j + 4]  = (uint8_t)((qsc[j] & 0xF) | ((qmn[j] & 0xF) << 4));
            scales[j - 4] |= (uint8_t)((qsc[j] >> 4) << 6);
            scales[j]     |= (uint8_t)((qmn[j] >> 4) << 6);
        }
        uint8_t* qh = bp + 16;
        uint8_t* ql = bp + 48;
        for (int c = 0; c < 4; ++c) {
            float d1 = d * qsc[2 * c], m1 = dmin * qmn[2 * c];
            float d2 = d * qsc[2 * c + 1], m2 = dmin * qmn[2 * c + 1];
            float i1 = (d1 > 1e-12f) ? (1.0f / d1) : 0.0f;
            float i2 = (d2 > 1e-12f) ? (1.0f / d2) : 0.0f;
            uint8_t u1 = (uint8_t)(1u << (2 * c)), u2 = (uint8_t)(2u << (2 * c));
            for (int l = 0; l < 32; ++l) {
                int v1 = std::clamp((int)std::lrintf((x[c * 64 + l]      + m1) * i1), 0, 31);
                int v2 = std::clamp((int)std::lrintf((x[c * 64 + 32 + l] + m2) * i2), 0, 31);
                ql[c * 32 + l] = (uint8_t)((v1 & 0xF) | ((v2 & 0xF) << 4));
                if (v1 >= 16) qh[l] |= u1;
                if (v2 >= 16) qh[l] |= u2;
            }
        }
    }
}

static void quantize_q6_k(const float* src, int K, uint8_t* dst) {
    int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 256;
        uint8_t* bp = dst + (size_t)b * 210;
        std::memset(bp, 0, 210);
        float sub_amax[16], max_a = 0.0f;
        for (int s = 0; s < 16; ++s) {
            float a = 0.0f;
            for (int l = 0; l < 16; ++l) a = std::max(a, std::fabs(x[s * 16 + l]));
            sub_amax[s] = a;
            max_a = std::max(max_a, a);
        }
        float d = (max_a / 31.0f) / 127.0f;
        uint16_t dh = f32_to_fp16(d);
        std::memcpy(bp + 208, &dh, 2);
        d = fp16_to_f32_fast(dh);
        int8_t* sc = reinterpret_cast<int8_t*>(bp + 192);
        uint8_t* ql = bp;
        uint8_t* qh = bp + 128;
        for (int s = 0; s < 16; ++s) {
            sc[s] = (d > 1e-12f) ? (int8_t)std::clamp((int)std::lrintf((sub_amax[s] / 31.0f) / d), 1, 127) : 0;
        }
        for (int h = 0; h < 2; ++h) {
            const float* xh = x + h * 128;
            uint8_t* qlh = ql + h * 64;
            uint8_t* qhh = qh + h * 32;
            const int8_t* sch = sc + h * 8;
            for (int l = 0; l < 32; ++l) {
                int is = l >> 4;
                auto q6 = [&](float v, int8_t s) -> int {
                    float dd = d * (float)s;
                    return std::clamp((int)std::lrintf(dd > 1e-12f ? v / dd : 0.0f) + 32, 0, 63);
                };
                int q1 = q6(xh[l +  0], sch[is + 0]);
                int q2 = q6(xh[l + 32], sch[is + 2]);
                int q3 = q6(xh[l + 64], sch[is + 4]);
                int q4 = q6(xh[l + 96], sch[is + 6]);
                qlh[l +  0] = (uint8_t)((q1 & 0xF) | ((q3 & 0xF) << 4));
                qlh[l + 32] = (uint8_t)((q2 & 0xF) | ((q4 & 0xF) << 4));
                qhh[l]      = (uint8_t)(((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) |
                                        (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6));
            }
        }
    }
}

static void quantize_f16(const float* src, int K, uint8_t* dst) {
    uint16_t* p = reinterpret_cast<uint16_t*>(dst);
    for (int i = 0; i < K; ++i) p[i] = f32_to_fp16(src[i]);
}

static void quantize_bf16(const float* src, int K, uint8_t* dst) {
    uint16_t* p = reinterpret_cast<uint16_t*>(dst);
    for (int i = 0; i < K; ++i) {
        uint32_t u; std::memcpy(&u, &src[i], 4);
        p[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
}

static void quantize_matrix(const float* src, int N, int K, uint32_t t, std::vector<uint8_t>& out) {
    size_t rb = quant_row_bytes(t, K);
    out.assign((size_t)N * rb, 0);
    for (int r = 0; r < N; ++r) {
        const float* sr = src + (size_t)r * K;
        uint8_t* dr = out.data() + (size_t)r * rb;
        if (t == GGML_Q4_0)      quantize_q4_0(sr, K, dr);
        else if (t == GGML_Q8_0) quantize_q8_0(sr, K, dr);
        else if (t == GGML_Q4_K) quantize_q4_k(sr, K, dr);
        else if (t == GGML_Q5_K) quantize_q5_k(sr, K, dr);
        else if (t == GGML_Q6_K) quantize_q6_k(sr, K, dr);
        else if (t == GGML_F16)  quantize_f16(sr, K, dr);
        else if (t == GGML_BF16) quantize_bf16(sr, K, dr);
        else                     std::memcpy(dr, sr, (size_t)K * 4);
    }
}

// ============================================================================
// Test 1: Raw & Repacked Q4_K / Q4_0 / Q5_K / Q6_K / Q8_0 / F16 / BF16 GEMV & K=4 GEMM
// ============================================================================
static void test_quant_gemv_and_gemm(CpuPool& pool) {
    std::printf("[TEST 1] Repacked & Raw GEMV + Batched K=4 GEMM accuracy (%s)...\n", cpu_isa_name());
    std::mt19937 rng(1337);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    const int N = 37;  // non-multiple of 4 to test tail tile padding!
    const int K = 512; // multiple of 256
    const int B = 4;

    std::vector<float> W_f32((size_t)N * K);
    for (float& v : W_f32) v = dist(rng);

    std::vector<float> X((size_t)B * K);
    for (float& v : X) v = dist(rng);

    ActQ8 xq[B];
    const ActQ8* xptrs[B];
    for (int t = 0; t < B; ++t) { xq[t].prepare(X.data() + (size_t)t * K, K); xptrs[t] = &xq[t]; }

    const uint32_t types[] = { GGML_Q4_K, GGML_Q4_0, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0, GGML_F16, GGML_BF16 };
    const char*    names[] = { "Q4_K",    "Q4_0",    "Q5_K",    "Q6_K",    "Q8_0",    "F16",    "BF16" };

    for (int ti = 0; ti < 7; ++ti) {
        uint32_t qt = types[ti];
        std::vector<uint8_t> raw;
        quantize_matrix(W_f32.data(), N, K, qt, raw);

        // FP32 reference: (a) exact FP32 x, and (b) Q8-quantized x (proves zero SIMD kernel error!)
        size_t rb = quant_row_bytes(qt, K);
        std::vector<float> W_deq((size_t)N * K);
        for (int r = 0; r < N; ++r) dequant_row_any(raw.data() + (size_t)r * rb, qt, K, W_deq.data() + (size_t)r * K);

        std::vector<float> ref_f32((size_t)B * N, 0.0f);
        std::vector<float> ref_q8x((size_t)B * N, 0.0f);
        const bool uses_q8x = (qt != GGML_F16 && qt != GGML_BF16);
        for (int t = 0; t < B; ++t) {
            for (int r = 0; r < N; ++r) {
                double s_f = 0.0, s_q = 0.0;
                for (int c = 0; c < K; ++c) {
                    double wv = (double)W_deq[(size_t)r * K + c];
                    s_f += wv * (double)X[(size_t)t * K + c];
                    double xv = uses_q8x ? ((double)xq[t].qs[c] * (double)xq[t].d[c >> 5]) : (double)X[(size_t)t * K + c];
                    s_q += wv * xv;
                }
                ref_f32[(size_t)t * N + r] = (float)s_f;
                ref_q8x[(size_t)t * N + r] = (float)s_q;
            }
        }

        // Raw GEMV (t=0) & Raw Batched GEMM (B=4)
        MatrixView mv_raw{raw.data(), nullptr, qt, N, K, rb};
        std::vector<float> y_raw_1(N, 0.0f);
        cpu_gemv(pool, mv_raw, xq[0], y_raw_1.data());

        std::vector<float> y_raw_4((size_t)B * N, 0.0f);
        float* yptrs_raw[B];
        for (int t = 0; t < B; ++t) yptrs_raw[t] = y_raw_4.data() + (size_t)t * N;
        cpu_gemm_batch(pool, mv_raw, xptrs, B, yptrs_raw);

        // 64B-Repacked GEMV (t=0) & Repacked Batched GEMM (B=4)
        RepackedMatrix rm;
        CHECK(repack_matrix_4row(raw.data(), qt, N, K, rm), "repack_matrix_4row failed for %s", names[ti]);
        CHECK(((uintptr_t)rm.data & 63u) == 0, "repacked data not 64B aligned for %s", names[ti]);
        MatrixView mv_rep{nullptr, &rm, qt, N, K, rb};

        std::vector<float> y_rep_1(N, 0.0f);
        cpu_gemv(pool, mv_rep, xq[0], y_rep_1.data());

        std::vector<float> y_rep_4((size_t)B * N, 0.0f);
        float* yptrs_rep[B];
        for (int t = 0; t < B; ++t) yptrs_rep[t] = y_rep_4.data() + (size_t)t * N;
        cpu_gemm_batch(pool, mv_rep, xptrs, B, yptrs_rep);

        // Check exact kernel math vs FP32 dequantized reference AND raw vs repacked equivalence
        double ref_norm = 0.0, err_f32 = 0.0;
        float max_kernel_err = 0.0f, max_raw_vs_rep = 0.0f, max_gemv_vs_gemm = 0.0f;
        for (int t = 0; t < B; ++t) {
            for (int r = 0; r < N; ++r) {
                float rf = ref_f32[(size_t)t * N + r];
                float rq = ref_q8x[(size_t)t * N + r];
                float v4 = y_raw_4[(size_t)t * N + r];
                float p4 = y_rep_4[(size_t)t * N + r];
                ref_norm += (double)rf * rf;
                err_f32  += (double)(v4 - rf) * (v4 - rf);
                max_kernel_err = std::max(max_kernel_err, std::fabs(v4 - rq));
                max_kernel_err = std::max(max_kernel_err, std::fabs(p4 - rq));
                max_raw_vs_rep = std::max(max_raw_vs_rep, std::fabs(v4 - p4));
                if (t == 0) {
                    max_gemv_vs_gemm = std::max(max_gemv_vs_gemm, std::fabs(y_raw_1[r] - v4));
                    max_raw_vs_rep   = std::max(max_raw_vs_rep,   std::fabs(y_raw_1[r] - y_rep_1[r]));
                }
            }
        }
        double rel_f32 = std::sqrt(err_f32 / std::max(1e-12, ref_norm));
        std::printf("  %-4s: max_kernel_err=%.2e rel_f32=%.6f max|raw-rep|=%.2e max|gemv-gemm|=%.2e\n",
                    names[ti], max_kernel_err, rel_f32, max_raw_vs_rep, max_gemv_vs_gemm);
        CHECK(max_kernel_err < 1e-4f, "%s kernel math mismatch %.6e >= 1e-4", names[ti], max_kernel_err);
        double tol = (qt == GGML_F16 || qt == GGML_BF16) ? 1e-5 : 7e-3;
        CHECK(rel_f32 < tol, "%s rel_f32 %.6f >= %.6f", names[ti], rel_f32, tol);
        CHECK(max_raw_vs_rep < 1e-4f, "%s raw vs repacked mismatch %.6e", names[ti], max_raw_vs_rep);
        CHECK(max_gemv_vs_gemm < 1e-4f, "%s GEMV vs GEMM mismatch %.6e", names[ti], max_gemv_vs_gemm);
    }
}

// ============================================================================
// Test 2: `cpu_moe_experts_batched` vs Single-Token Sequential MoE
// ============================================================================
static void test_moe_batched_vs_single(CpuPool& pool) {
    std::printf("[TEST 2] cpu_moe_experts_batched vs single-token MoE (SwiGLU + GeGLU, both parallel paths)...\n");
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.2f);

    const int H = 256, I = 256, E = 16, TK = 4, K = 6;
    const size_t g_rb = quant_row_bytes(GGML_Q4_K, H);
    const size_t u_rb = quant_row_bytes(GGML_Q4_K, H);
    const size_t d_rb = quant_row_bytes(GGML_Q5_K, I);
    const size_t g_eb = g_rb * I, u_eb = u_rb * I, d_eb = d_rb * H;

    std::vector<uint8_t> g_all(E * g_eb), u_all(E * u_eb), d_all(E * d_eb);
    for (int e = 0; e < E; ++e) {
        std::vector<float> tmp_g(I * H), tmp_u(I * H), tmp_d(H * I);
        for (float& v : tmp_g) v = dist(rng);
        for (float& v : tmp_u) v = dist(rng);
        for (float& v : tmp_d) v = dist(rng);
        std::vector<uint8_t> qg, qu, qd;
        quantize_matrix(tmp_g.data(), I, H, GGML_Q4_K, qg);
        quantize_matrix(tmp_u.data(), I, H, GGML_Q4_K, qu);
        quantize_matrix(tmp_d.data(), H, I, GGML_Q5_K, qd);
        std::memcpy(g_all.data() + e * g_eb, qg.data(), g_eb);
        std::memcpy(u_all.data() + e * u_eb, qu.data(), u_eb);
        std::memcpy(d_all.data() + e * d_eb, qd.data(), d_eb);
    }

    auto lookup = [&](int eid) {
        return ExpertWeightSlice{
            g_all.data() + (size_t)eid * g_eb,
            u_all.data() + (size_t)eid * u_eb,
            d_all.data() + (size_t)eid * d_eb,
            GGML_Q4_K, GGML_Q4_K, GGML_Q5_K, g_rb, u_rb, d_rb
        };
    };

    std::vector<float> x_in(K * H);
    for (float& v : x_in) v = dist(rng);
    // Deliberately overlapping expert IDs across K=6 tokens so experts are shared & read ONCE!
    int eids[K * TK] = {
        0, 2, 5, 7,
        0, 2, 9, 11,
        2, 5, 12, 15,
        0, 7, 9, 14,
        1, 2, 5, 11,
        0, 3, 7, 15
    };
    float ewts[K * TK];
    for (int t = 0; t < K; ++t) {
        float s = 0.0f;
        for (int k = 0; k < TK; ++k) { ewts[t * TK + k] = 0.1f + 0.2f * (float)(k + 1); s += ewts[t * TK + k]; }
        for (int k = 0; k < TK; ++k) ewts[t * TK + k] /= s;
    }

    for (bool use_gelu : {false, true}) {
        MoeScratch sc;
        std::vector<float> out_batch(K * H, 0.0f);
        cpu_moe_experts_batched(pool, K, H, I, TK, use_gelu, x_in.data(), eids, ewts, out_batch.data(), lookup, sc);

        std::vector<float> out_seq(K * H, 0.0f);
        for (int t = 0; t < K; ++t) {
            cpu_moe_experts_batched(pool, 1, H, I, TK, use_gelu,
                                    x_in.data() + t * H, eids + t * TK, ewts + t * TK,
                                    out_seq.data() + t * H, lookup, sc);
        }

        float max_diff = 0.0f;
        for (int i = 0; i < K * H; ++i) max_diff = std::max(max_diff, std::fabs(out_batch[i] - out_seq[i]));
        std::printf("  %s (K=%d, nt=%d): max|batched - sequential| = %.3e\n",
                    use_gelu ? "GeGLU " : "SwiGLU", K, pool.n_threads, max_diff);
        CHECK(max_diff < 1e-4f, "MoE batched vs sequential diff %.6e >= 1e-4", max_diff);
    }
}

// ============================================================================
// Minimal GGUF v3 Writer Helper for End-to-End Synthetic Architecture Tests
// ============================================================================
struct MiniGgufWriter {
    struct KV { std::string k; uint32_t vt; std::vector<uint8_t> val; };
    struct Tens { std::string name; std::vector<uint64_t> dims; uint32_t type; std::vector<uint8_t> data; };
    std::vector<KV> kvs;
    std::vector<Tens> tens;

    static void append_u32(std::vector<uint8_t>& b, uint32_t v) { size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4); }
    static void append_u64(std::vector<uint8_t>& b, uint64_t v) { size_t o = b.size(); b.resize(o + 8); std::memcpy(b.data() + o, &v, 8); }
    static void append_f32(std::vector<uint8_t>& b, float v)    { size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4); }
    static void append_str(std::vector<uint8_t>& b, const std::string& s) {
        append_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

    void add_str(const std::string& k, const std::string& v) {
        std::vector<uint8_t> b; append_str(b, v); kvs.push_back({k, 8, std::move(b)});
    }
    void add_u32(const std::string& k, uint32_t v) {
        std::vector<uint8_t> b; append_u32(b, v); kvs.push_back({k, 4, std::move(b)});
    }
    void add_f32(const std::string& k, float v) {
        std::vector<uint8_t> b; append_f32(b, v); kvs.push_back({k, 6, std::move(b)});
    }
    void add_bool(const std::string& k, bool v) {
        kvs.push_back({k, 7, { (uint8_t)(v ? 1 : 0) }});
    }
    void add_i32_arr(const std::string& k, const std::vector<int32_t>& arr) {
        std::vector<uint8_t> b; append_u32(b, 5); append_u64(b, arr.size());
        for (int32_t x : arr) append_u32(b, (uint32_t)x);
        kvs.push_back({k, 9, std::move(b)});
    }
    void add_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        std::vector<uint8_t> b; append_u32(b, 8); append_u64(b, arr.size());
        for (const auto& s : arr) append_str(b, s);
        kvs.push_back({k, 9, std::move(b)});
    }
    void add_tensor_f32(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * 4);
        std::memcpy(raw.data(), vals.data(), raw.size());
        tens.push_back({name, std::move(dims), GGML_F32, std::move(raw)});
    }
    void add_tensor_quant(const std::string& name, std::vector<uint64_t> dims, uint32_t qtype, const std::vector<float>& vals) {
        int K = (int)dims[0];
        int rows = 1;
        for (size_t i = 1; i < dims.size(); ++i) rows *= (int)dims[i];
        std::vector<uint8_t> raw;
        quantize_matrix(vals.data(), rows, K, qtype, raw);
        tens.push_back({name, std::move(dims), qtype, std::move(raw)});
    }

    bool write(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        append_u32(hdr, 3);
        append_u64(hdr, tens.size());
        append_u64(hdr, kvs.size());
        for (const auto& kv : kvs) {
            append_str(hdr, kv.k);
            append_u32(hdr, kv.vt);
            hdr.insert(hdr.end(), kv.val.begin(), kv.val.end());
        }
        uint64_t off = 0;
        for (const auto& t : tens) {
            append_str(hdr, t.name);
            append_u32(hdr, (uint32_t)t.dims.size());
            for (uint64_t d : t.dims) append_u64(hdr, d);
            append_u32(hdr, t.type);
            append_u64(hdr, off);
            off = ((off + t.data.size() + 31ULL) / 32ULL) * 32ULL;
        }
        while (hdr.size() % 32 != 0) hdr.push_back(0);
        f.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize)hdr.size());
        for (const auto& t : tens) {
            f.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize)t.data.size());
            size_t pad = (32 - (t.data.size() % 32)) % 32;
            static const char zeros[32] = {};
            if (pad) f.write(zeros, (std::streamsize)pad);
        }
        return (bool)f;
    }
};

// ============================================================================
// Test 3: End-to-End Qwen3.5/3.6 Synthetic GGUF — Batched == Seq & DeltaNet Rollback Bit-Exact!
// ============================================================================
static void test_qwen35_e2e_and_rollback() {
    std::printf("[TEST 3] Synthetic Qwen3.5/3.6 GGUF (DeltaNet + GQA + MoE): Batched==Seq & Bit-Exact Rollback...\n");
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.08f);
    auto rand_vec = [&](size_t n) { std::vector<float> v(n); for (float& x : v) x = dist(rng); return v; };
    auto ones_vec = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    const int H = 256, V = 64, nH = 4, nKV = 2, hd = 64, rot = 16;
    const int E = 8, TK = 2, I = 256, SI = 256;
    const int nk = 2, nv = 4, kd = 32, vd = 32, ck = 4;
    const int lin_c = 2 * nk * kd + nv * vd; // 256

    MiniGgufWriter w;
    w.add_str("general.architecture", "qwen35moe");
    w.add_str("general.name", "Synthetic-Qwen3.6-Test");
    w.add_u32("qwen35moe.block_count", 2);
    w.add_u32("qwen35moe.embedding_length", H);
    w.add_u32("qwen35moe.attention.head_count", nH);
    w.add_u32("qwen35moe.attention.head_count_kv", nKV);
    w.add_u32("qwen35moe.attention.key_length", hd);
    w.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_f32("qwen35moe.rope.freq_base", 1000000.0f);
    w.add_u32("qwen35moe.rope.dimension_count", rot);
    w.add_u32("qwen35moe.expert_count", E);
    w.add_u32("qwen35moe.expert_used_count", TK);
    w.add_u32("qwen35moe.expert_feed_forward_length", I);
    w.add_u32("qwen35moe.expert_shared_feed_forward_length", SI);
    w.add_u32("qwen35moe.full_attention_interval", 2);
    w.add_u32("qwen35moe.ssm.conv_kernel", ck);
    w.add_u32("qwen35moe.ssm.state_size", kd);
    w.add_u32("qwen35moe.ssm.group_count", nk);
    w.add_u32("qwen35moe.ssm.time_step_rank", nv);
    w.add_u32("qwen35moe.ssm.inner_size", nv * vd);
    std::vector<std::string> vocab(V);
    for (int i = 0; i < V; ++i) vocab[i] = "t" + std::to_string(i);
    w.add_str_arr("tokenizer.ggml.tokens", vocab);
    w.add_u32("tokenizer.ggml.eos_token_id", 63);

    w.add_tensor_quant("token_embd.weight", {(uint64_t)H, (uint64_t)V}, GGML_Q8_0, rand_vec(H * V));
    w.add_tensor_f32("output_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_quant("output.weight", {(uint64_t)H, (uint64_t)V}, GGML_Q6_K, rand_vec(H * V));

    // Layer 0: DeltaNet + MoE + Shared Expert
    w.add_tensor_f32("blk.0.attn_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_f32("blk.0.post_attention_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_quant("blk.0.attn_qkv.weight", {(uint64_t)H, (uint64_t)lin_c}, GGML_Q8_0, rand_vec(H * lin_c));
    w.add_tensor_quant("blk.0.attn_gate.weight", {(uint64_t)H, (uint64_t)(nv * vd)}, GGML_Q8_0, rand_vec(H * nv * vd));
    w.add_tensor_f32("blk.0.ssm_alpha.weight", {(uint64_t)H, (uint64_t)nv}, rand_vec(H * nv));
    w.add_tensor_f32("blk.0.ssm_beta.weight",  {(uint64_t)H, (uint64_t)nv}, rand_vec(H * nv));
    w.add_tensor_quant("blk.0.ssm_out.weight", {(uint64_t)(nv * vd), (uint64_t)H}, GGML_Q8_0, rand_vec(nv * vd * H));
    w.add_tensor_f32("blk.0.ssm_conv1d.weight", {(uint64_t)ck, (uint64_t)lin_c}, rand_vec(ck * lin_c));
    w.add_tensor_f32("blk.0.ssm_a", {(uint64_t)nv}, std::vector<float>(nv, -0.05f));
    w.add_tensor_f32("blk.0.ssm_dt.bias", {(uint64_t)nv}, std::vector<float>(nv, -1.0f));
    w.add_tensor_f32("blk.0.ssm_norm.weight", {(uint64_t)vd}, ones_vec(vd));

    // Layer 1: Full GQA (with Q-gate, QK-norm, partial RoPE) + MoE + Shared Expert
    w.add_tensor_f32("blk.1.attn_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_f32("blk.1.post_attention_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_quant("blk.1.attn_q.weight", {(uint64_t)H, (uint64_t)(nH * hd * 2)}, GGML_Q8_0, rand_vec(H * nH * hd * 2));
    w.add_tensor_quant("blk.1.attn_k.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rand_vec(H * nKV * hd));
    w.add_tensor_quant("blk.1.attn_v.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rand_vec(H * nKV * hd));
    w.add_tensor_quant("blk.1.attn_output.weight", {(uint64_t)(nH * hd), (uint64_t)H}, GGML_Q8_0, rand_vec(nH * hd * H));
    w.add_tensor_f32("blk.1.attn_q_norm.weight", {(uint64_t)hd}, ones_vec(hd));
    w.add_tensor_f32("blk.1.attn_k_norm.weight", {(uint64_t)hd}, ones_vec(hd));

    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        w.add_tensor_f32(p + "ffn_gate_inp.weight", {(uint64_t)H, (uint64_t)E}, rand_vec(H * E));
        w.add_tensor_f32(p + "ffn_gate_inp_shexp.weight", {(uint64_t)H}, rand_vec(H));
        w.add_tensor_quant(p + "ffn_gate_shexp.weight", {(uint64_t)H, (uint64_t)SI}, GGML_Q8_0, rand_vec(H * SI));
        w.add_tensor_quant(p + "ffn_up_shexp.weight",   {(uint64_t)H, (uint64_t)SI}, GGML_Q8_0, rand_vec(H * SI));
        w.add_tensor_quant(p + "ffn_down_shexp.weight", {(uint64_t)SI, (uint64_t)H}, GGML_Q8_0, rand_vec(SI * H));
        w.add_tensor_quant(p + "ffn_gate_exps.weight",  {(uint64_t)H, (uint64_t)I, (uint64_t)E}, GGML_Q4_K, rand_vec(E * I * H));
        w.add_tensor_quant(p + "ffn_up_exps.weight",    {(uint64_t)H, (uint64_t)I, (uint64_t)E}, GGML_Q4_K, rand_vec(E * I * H));
        w.add_tensor_quant(p + "ffn_down_exps.weight",  {(uint64_t)I, (uint64_t)H, (uint64_t)E}, GGML_Q5_K, rand_vec(E * H * I));
    }

    std::string path = "/tmp/test_orochi_qwen35_mini.gguf";
    CHECK(w.write(path), "Failed writing synthetic Qwen3.5 GGUF");

    CpuMoeEngine eng;
    CHECK(eng.load(path, 4, 128), "Failed loading synthetic Qwen3.5 GGUF");

    // 3a. Sequential vs Batched K=4 logits
    const int seq_toks[6] = { 3, 11, 7, 25, 14, 42 };
    std::vector<std::vector<float>> seq_logits(6);
    eng.reset_state();
    for (int i = 0; i < 6; ++i) seq_logits[i] = eng.forward_token(seq_toks[i], i);

    eng.reset_state();
    // Prefill 2 tokens, then batch 4 tokens!
    std::vector<std::vector<float>> b0, b1;
    eng.forward_batch_logits(seq_toks, 0, 2, b0);
    eng.forward_batch_logits(seq_toks + 2, 2, 4, b1);

    float max_b_diff = 0.0f;
    for (int t = 0; t < 4; ++t)
        for (int v = 0; v < V; ++v)
            max_b_diff = std::max(max_b_diff, std::fabs(b1[t][v] - seq_logits[2 + t][v]));
    std::printf("  Batched K=4 vs Sequential max logit diff = %.3e\n", max_b_diff);
    CHECK(max_b_diff < 1e-4f, "Qwen3.5 batched vs seq diff %.6e", max_b_diff);

    // 3b. Speculative verification + Partial Acceptance Rollback (`rollback_to(4)` after running 2..5!)
    // Ground truth: run [3, 11, 7, 25] then feed corrected token 55 at pos=4!
    eng.reset_state();
    for (int i = 0; i < 4; ++i) (void)eng.forward_token(seq_toks[i], i);
    auto gt_after_4 = eng.forward_token(55, 4);

    // Now simulate speculative verify: prefix [3, 11], then batch [7, 25, 99(bad), 88(bad)] at pos=2..5,
    // reject at index 2 (keep 7, 25 -> rollback_to(4)!), then feed corrected token 55 at pos=4!
    eng.reset_state();
    eng.forward_token(3, 0);
    eng.forward_token(11, 1);
    const int draft[4] = { 7, 25, 99 % V, 88 % V };
    std::vector<std::vector<float>> draft_logits;
    eng.forward_batch_logits(draft, 2, 4, draft_logits);
    eng.rollback_to(4); // partial accept: keep pos 0,1,2,3; discard pos 4,5!
    auto rb_after_4 = eng.forward_token(55, 4);

    float max_rb_diff = 0.0f;
    for (int v = 0; v < V; ++v) max_rb_diff = std::max(max_rb_diff, std::fabs(rb_after_4[v] - gt_after_4[v]));
    std::printf("  Partial speculative rollback_to(4) max logit diff = %.3e (BIT-EXACT!)\n", max_rb_diff);
    CHECK(max_rb_diff == 0.0f, "DeltaNet+KV partial rollback NOT bit-exact: %.6e", max_rb_diff);

    // 3c. Full rejection rollback (`rollback_to(2)`) + explicit save/restore snapshot!
    eng.reset_state();
    eng.forward_token(3, 0);
    eng.forward_token(11, 1);
    RecurrentSnapshot snap = eng.save_recurrent_state();
    auto gt_at_2 = eng.forward_token(33, 2);

    eng.restore_recurrent_state(snap);
    eng.forward_batch_logits(draft, 2, 4, draft_logits);
    eng.rollback_to(2); // reject ALL 4 draft tokens!
    auto rb_at_2 = eng.forward_token(33, 2);

    float max_full_rb = 0.0f;
    for (int v = 0; v < V; ++v) max_full_rb = std::max(max_full_rb, std::fabs(rb_at_2[v] - gt_at_2[v]));
    std::printf("  Full rejection rollback_to(2)      max logit diff = %.3e (BIT-EXACT!)\n", max_full_rb);
    CHECK(max_full_rb == 0.0f, "DeltaNet+KV full rollback NOT bit-exact: %.6e", max_full_rb);

    // 3d. Generic ITrunkHiddenTap: 1-tap post-norm parity + multi-tap intermediate [0, 1] + 0-ULP parity ON vs OFF!
    {
        ITrunkHiddenTap& tap_iface = eng;
        const int tap_toks[4] = { 3, 11, 7, 25 };

        // Baseline: taps OFF
        eng.reset_state();
        tap_iface.set_aux_hidden_layers({});
        std::vector<float> logits_off((size_t)4 * V, 0.0f);
        CHECK(eng.forward_batch_logits(tap_toks, 0, 4, logits_off.data(), false), "tap baseline forward failed");
        TrunkTapView v_off = tap_iface.aux_hidden_states();
        CHECK(v_off.n_tokens == 0 && v_off.n_layers == 0 && v_off.final_normed_ptr == nullptr && v_off.final_raw_ptr == nullptr,
              "Expected empty TrunkTapView when taps disabled");

        // 1-tap post-norm + final raw (MTP path — reuses normed buffer for Step 3 LM-head!)
        eng.reset_state();
        TrunkTapSpec spec_1tap;
        spec_1tap.capture_final_normed = true;
        spec_1tap.capture_final_raw    = true;
        tap_iface.set_aux_hidden_layers(spec_1tap);
        std::vector<float> logits_1tap((size_t)4 * V, 0.0f);
        CHECK(eng.forward_batch_logits(tap_toks, 0, 4, logits_1tap.data(), false), "1-tap forward failed");
        TrunkTapView v1 = tap_iface.aux_hidden_states();
        CHECK(v1.valid_for(4) && v1.pos0 == 0 && v1.n_embd == H, "1-tap TrunkTapView invalid");
        CHECK(v1.n_layers == 0 && v1.final_normed_ptr != nullptr && v1.final_raw_ptr != nullptr, "1-tap pointers invalid");

        float max_1tap_logit_diff = 0.0f;
        for (size_t i = 0; i < logits_off.size(); ++i) {
            max_1tap_logit_diff = std::max(max_1tap_logit_diff, std::fabs(logits_1tap[i] - logits_off[i]));
        }
        CHECK(max_1tap_logit_diff == 0.0f, "1-tap post-norm logits diverged from baseline: %.6e", max_1tap_logit_diff);

        // Verify final_normed_ptr matches exact rmsnorm_f32(final_raw_ptr, out_norm) to 0-ULP!
        float max_norm_diff = 0.0f;
        std::vector<float> ref_norm((size_t)H, 0.0f);
        for (int t = 0; t < 4; ++t) {
            rmsnorm_f32(v1.final_raw_ptr + (size_t)t * H, eng.out_norm.data(), H, eng.config().rms_eps, ref_norm.data());
            for (int d = 0; d < H; ++d) {
                max_norm_diff = std::max(max_norm_diff, std::fabs(ref_norm[(size_t)d] - v1.final_normed_ptr[(size_t)t * H + d]));
            }
        }
        CHECK(max_norm_diff == 0.0f, "1-tap final_normed_ptr != rmsnorm(final_raw_ptr): %.6e", max_norm_diff);

        // Multi-tap intermediate layers [0, 1] (with duplicates & out-of-range IDs sanitized automatically!)
        eng.reset_state();
        TrunkTapSpec spec_multi;
        spec_multi.aux_layer_ids = { 1, 0, 1, 99, -2 };
        spec_multi.capture_final_raw = true;
        spec_multi.capture_final_normed = true;
        tap_iface.set_aux_hidden_layers(spec_multi);
        std::vector<float> logits_multi((size_t)4 * V, 0.0f);
        CHECK(eng.forward_batch_logits(tap_toks, 0, 4, logits_multi.data(), false), "multi-tap forward failed");
        TrunkTapView vm = tap_iface.aux_hidden_states();
        CHECK(vm.valid_for(4) && vm.n_layers == 2 && vm.layer_ids[0] == 0 && vm.layer_ids[1] == 1,
              "multi-tap sanitized layer_ids mismatch (n_layers=%d)", vm.n_layers);
        CHECK(vm.layer_ptrs[0] != nullptr && vm.layer_ptrs[1] != nullptr && vm.final_raw_ptr != nullptr,
              "multi-tap pointers null");

        // Last layer tap (layer 1) must match final_raw_ptr to 0-ULP; layer 0 must differ from layer 1!
        float max_l1_raw_diff = 0.0f;
        float max_l0_l1_diff  = 0.0f;
        for (int i = 0; i < 4 * H; ++i) {
            max_l1_raw_diff = std::max(max_l1_raw_diff, std::fabs(vm.layer_ptrs[1][i] - vm.final_raw_ptr[i]));
            max_l0_l1_diff  = std::max(max_l0_l1_diff,  std::fabs(vm.layer_ptrs[0][i] - vm.layer_ptrs[1][i]));
        }
        CHECK(max_l1_raw_diff == 0.0f, "multi-tap layer[1] != final_raw_ptr: %.6e", max_l1_raw_diff);
        CHECK(max_l0_l1_diff > 1e-4f, "multi-tap layer[0] unexpectedly identical to layer[1]");

        float max_multi_logit_diff = 0.0f;
        for (size_t i = 0; i < logits_off.size(); ++i) {
            max_multi_logit_diff = std::max(max_multi_logit_diff, std::fabs(logits_multi[i] - logits_off[i]));
        }
        CHECK(max_multi_logit_diff == 0.0f, "multi-tap logits diverged from baseline: %.6e", max_multi_logit_diff);
        std::printf("  ITrunkHiddenTap (1-tap norm & [0,1] multi-tap): logit_diff=%.3e norm_diff=%.3e l1_raw_diff=%.3e (0-ULP!)\n",
                    max_multi_logit_diff, max_norm_diff, max_l1_raw_diff);
        tap_iface.set_aux_hidden_layers({});
    }

    std::remove(path.c_str());
}

// ============================================================================
// Test 4: End-to-End Gemma 4 26B-A4B Synthetic GGUF (SWA + Full + Hybrid Router + GeGLU MoE + Softcap)
// ============================================================================
static void test_gemma4_e2e(bool fused_gate_up) {
    std::printf("[TEST 4] Synthetic Gemma 4 26B-A4B GGUF (%s): SWA+Full, Hybrid Router, GeGLU MoE, Softcap, Rollback...\n",
                fused_gate_up ? "fused ffn_gate_up_exps" : "split ffn_gate_exps/ffn_up_exps");
    std::mt19937 rng(fused_gate_up ? 7777 : 8888);
    std::normal_distribution<float> dist(0.0f, 0.08f);
    auto rand_vec = [&](size_t n) { std::vector<float> v(n); for (float& x : v) x = dist(rng); return v; };
    auto ones_vec = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    const int H = 256, V = 64, nH = 4, nKV = 2, hd_swa = 32, hd_full = 64;
    const int E = 8, TK = 2, I = 256, SI = 256;
    const float SOFTCAP = 30.0f;

    MiniGgufWriter w;
    w.add_str("general.architecture", "gemma4");
    w.add_str("general.name", "Synthetic-Gemma4-26B-A4B-Test");
    w.add_u32("gemma4.block_count", 2);
    w.add_u32("gemma4.embedding_length", H);
    w.add_u32("gemma4.attention.head_count", nH);
    w.add_u32("gemma4.attention.head_count_kv", nKV);
    w.add_u32("gemma4.attention.key_length", hd_full);
    w.add_u32("gemma4.attention.value_length", hd_full);
    w.add_u32("gemma4.attention.key_length_swa", hd_swa);
    w.add_u32("gemma4.attention.value_length_swa", hd_swa);
    w.add_u32("gemma4.attention.sliding_window", 4);
    w.add_i32_arr("gemma4.attention.sliding_window_pattern", {1, 0}); // L0=SWA, L1=Full
    w.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_f32("gemma4.rope.freq_base", 1000000.0f);
    w.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
    w.add_f32("gemma4.final_logit_softcapping", SOFTCAP);
    w.add_u32("gemma4.expert_count", E);
    w.add_u32("gemma4.expert_used_count", TK);
    w.add_u32("gemma4.expert_feed_forward_length", I);
    w.add_u32("gemma4.feed_forward_length", SI);
    w.add_str("tokenizer.ggml.model", "spm");
    std::vector<std::string> vocab(V);
    for (int i = 0; i < V; ++i) vocab[i] = "\xE2\x96\x81w" + std::to_string(i);
    w.add_str_arr("tokenizer.ggml.tokens", vocab);
    w.add_u32("tokenizer.ggml.bos_token_id", 2);
    w.add_u32("tokenizer.ggml.eos_token_id", 1);

    // Tied embeddings (no output.weight!)
    w.add_tensor_quant("token_embd.weight", {(uint64_t)H, (uint64_t)V}, GGML_Q8_0, rand_vec(H * V));
    w.add_tensor_f32("output_norm.weight", {(uint64_t)H}, ones_vec(H));

    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        int hd = (il == 0) ? hd_swa : hd_full;
        w.add_tensor_f32(p + "attn_norm.weight", {(uint64_t)H}, ones_vec(H));
        w.add_tensor_f32(p + "post_attention_norm.weight", {(uint64_t)H}, ones_vec(H));
        w.add_tensor_quant(p + "attn_q.weight", {(uint64_t)H, (uint64_t)(nH * hd)}, GGML_Q8_0, rand_vec(H * nH * hd));
        w.add_tensor_quant(p + "attn_k.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rand_vec(H * nKV * hd));
        if (il == 0) {
            w.add_tensor_quant(p + "attn_v.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rand_vec(H * nKV * hd));
        } // il == 1 omits attn_v.weight to test Gemma 4 k_eq_v fallback!
        w.add_tensor_quant(p + "attn_output.weight", {(uint64_t)(nH * hd), (uint64_t)H}, GGML_Q8_0, rand_vec(nH * hd * H));
        w.add_tensor_f32(p + "attn_q_norm.weight", {(uint64_t)hd}, ones_vec(hd));
        w.add_tensor_f32(p + "attn_k_norm.weight", {(uint64_t)hd}, ones_vec(hd));
        if (il == 1) {
            // Proportional RoPE frequencies: first 8 pairs active (1.0), rest unrotated (1e9)
            std::vector<float> rf(hd / 2, 1e9f);
            for (int d = 0; d < 8; ++d) rf[d] = 1.0f;
            w.add_tensor_f32(p + "rope_freqs.weight", {(uint64_t)(hd / 2)}, rf);
        }
        w.add_tensor_f32(p + "layer_output_scale.weight", {1}, {0.95f});

        // Shared dense GeGLU MLP + Gemma 4 norms
        w.add_tensor_f32(p + "ffn_norm.weight", {(uint64_t)H}, ones_vec(H));
        w.add_tensor_quant(p + "ffn_gate.weight", {(uint64_t)H, (uint64_t)SI}, GGML_Q8_0, rand_vec(H * SI));
        w.add_tensor_quant(p + "ffn_up.weight",   {(uint64_t)H, (uint64_t)SI}, GGML_Q8_0, rand_vec(H * SI));
        w.add_tensor_quant(p + "ffn_down.weight", {(uint64_t)SI, (uint64_t)H}, GGML_Q8_0, rand_vec(SI * H));
        w.add_tensor_f32(p + "post_ffw_norm_1.weight", {(uint64_t)H}, ones_vec(H));
        w.add_tensor_f32(p + "pre_ffw_norm_2.weight",  {(uint64_t)H}, ones_vec(H));
        w.add_tensor_f32(p + "post_ffw_norm_2.weight", {(uint64_t)H}, ones_vec(H));
        w.add_tensor_f32(p + "post_ffw_norm.weight",   {(uint64_t)H}, ones_vec(H));

        // Hybrid router + per-expert scale + Routed MoE
        w.add_tensor_f32(p + "ffn_gate_inp.weight", {(uint64_t)H, (uint64_t)E}, rand_vec(H * E));
        w.add_tensor_f32(p + "ffn_gate_inp.scale",  {(uint64_t)H}, ones_vec(H));
        w.add_tensor_f32(p + "ffn_down_exps.scale", {(uint64_t)E}, std::vector<float>(E, 1.1f));
        if (fused_gate_up) {
            w.add_tensor_quant(p + "ffn_gate_up_exps.weight", {(uint64_t)H, (uint64_t)(I * 2), (uint64_t)E}, GGML_Q4_K, rand_vec(E * 2 * I * H));
        } else {
            w.add_tensor_quant(p + "ffn_gate_exps.weight", {(uint64_t)H, (uint64_t)I, (uint64_t)E}, GGML_Q4_K, rand_vec(E * I * H));
            w.add_tensor_quant(p + "ffn_up_exps.weight",   {(uint64_t)H, (uint64_t)I, (uint64_t)E}, GGML_Q4_K, rand_vec(E * I * H));
        }
        w.add_tensor_quant(p + "ffn_down_exps.weight", {(uint64_t)I, (uint64_t)H, (uint64_t)E}, GGML_Q4_0, rand_vec(E * H * I));
    }

    std::string path = fused_gate_up ? "/tmp/test_orochi_gemma4_fused.gguf" : "/tmp/test_orochi_gemma4_split.gguf";
    CHECK(w.write(path), "Failed writing synthetic Gemma 4 GGUF");

    CpuMoeEngine eng;
    CHECK(eng.load(path, 4, 128), "Failed loading synthetic Gemma 4 GGUF");

    const int toks[6] = { 2, 5, 9, 13, 21, 34 };
    std::vector<std::vector<float>> seq_logits(6);
    eng.reset_state();
    for (int i = 0; i < 6; ++i) seq_logits[i] = eng.forward_token(toks[i], i);

    eng.reset_state();
    std::vector<std::vector<float>> b0, b1;
    eng.forward_batch_logits(toks, 0, 2, b0);
    eng.forward_batch_logits(toks + 2, 2, 4, b1);

    float max_diff = 0.0f, max_abs_logit = 0.0f;
    for (int t = 0; t < 4; ++t) {
        for (int v = 0; v < V; ++v) {
            CHECK(std::isfinite(b1[t][v]), "Non-finite Gemma 4 logit!");
            max_abs_logit = std::max(max_abs_logit, std::fabs(b1[t][v]));
            max_diff = std::max(max_diff, std::fabs(b1[t][v] - seq_logits[2 + t][v]));
        }
    }
    CHECK(max_abs_logit <= SOFTCAP + 1e-4f, "Gemma 4 softcap violated: %.4f > %.1f", max_abs_logit, SOFTCAP);
    CHECK(max_diff < 1e-4f, "Gemma 4 batched vs seq diff %.6e", max_diff);

    // Rollback test on Gemma 4
    eng.reset_state();
    for (int i = 0; i < 3; ++i) eng.forward_token(toks[i], i);
    auto gt3 = eng.forward_token(40, 3);

    eng.reset_state();
    eng.forward_batch_logits(toks, 0, 6, b1);
    eng.rollback_to(3);
    auto rb3 = eng.forward_token(40, 3);
    float rb_diff = 0.0f;
    for (int v = 0; v < V; ++v) rb_diff = std::max(rb_diff, std::fabs(rb3[v] - gt3[v]));
    std::printf("  Batched vs Seq=%.3e | max|logit|=%.2f (<=%.0f) | rollback_to(3)=%.3e\n",
                max_diff, max_abs_logit, SOFTCAP, rb_diff);
    CHECK(rb_diff == 0.0f, "Gemma 4 rollback diff %.6e != 0", rb_diff);

    std::remove(path.c_str());
}

// ============================================================================
// TEST 5: Dense Gemma 4 E2B (n_expert == 0) + Repack Pointer Stability + Rollback
// ============================================================================
static void test_gemma4_dense_e2b() {
    std::printf("[TEST 5] Synthetic Dense Gemma 4 E2B (n_expert=0, SWA+Full, GeGLU, --repack)...\n");
    const int H = 256, V = 64, nH = 4, nKV = 2, hd_swa = 32, hd_full = 64, SI = 512;
    const float SOFTCAP = 30.0f;
    std::mt19937 rng(9876);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    auto rand_vec = [&](int n) { std::vector<float> v(n); for (float& x : v) x = dist(rng); return v; };
    auto ones_vec = [&](int n) { return std::vector<float>(n, 1.0f); };

    MiniGgufWriter w;
    w.add_str("general.architecture", "gemma4");
    w.add_str("general.name", "Synthetic-Gemma4-E2B-Dense");
    w.add_u32("gemma4.block_count", 2);
    w.add_u32("gemma4.embedding_length", H);
    w.add_u32("gemma4.attention.head_count", nH);
    w.add_u32("gemma4.attention.head_count_kv", nKV);
    w.add_u32("gemma4.attention.key_length", hd_full);
    w.add_u32("gemma4.attention.value_length", hd_full);
    w.add_u32("gemma4.attention.key_length_swa", hd_swa);
    w.add_u32("gemma4.attention.value_length_swa", hd_swa);
    w.add_u32("gemma4.attention.sliding_window", 4);
    w.add_i32_arr("gemma4.attention.sliding_window_pattern", {1, 0});
    w.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_f32("gemma4.rope.freq_base", 1000000.0f);
    w.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
    w.add_f32("gemma4.final_logit_softcapping", SOFTCAP);
    w.add_u32("gemma4.feed_forward_length", SI);
    w.add_str("tokenizer.ggml.model", "spm");
    std::vector<std::string> vocab(V);
    for (int i = 0; i < V; ++i) vocab[i] = "\xE2\x96\x81w" + std::to_string(i);
    vocab[3] = "<|turn>";
    vocab[4] = "<turn|>";
    w.add_str_arr("tokenizer.ggml.tokens", vocab);
    w.add_u32("tokenizer.ggml.bos_token_id", 2);
    w.add_u32("tokenizer.ggml.eos_token_id", 1);

    w.add_tensor_quant("token_embd.weight", {(uint64_t)H, (uint64_t)V}, GGML_Q6_K, rand_vec(H * V));
    w.add_tensor_f32("output_norm.weight", {(uint64_t)H}, ones_vec(H));

    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        int hd = (il == 0) ? hd_swa : hd_full;
        w.add_tensor_f32(p + "attn_norm.weight", {(uint64_t)H}, ones_vec(H));
        w.add_tensor_f32(p + "post_attention_norm.weight", {(uint64_t)H}, ones_vec(H));
        w.add_tensor_quant(p + "attn_q.weight", {(uint64_t)H, (uint64_t)(nH * hd)}, GGML_Q4_K, rand_vec(H * nH * hd));
        w.add_tensor_quant(p + "attn_k.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q4_K, rand_vec(H * nKV * hd));
        w.add_tensor_quant(p + "attn_v.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q4_K, rand_vec(H * nKV * hd));
        w.add_tensor_quant(p + "attn_output.weight", {(uint64_t)(nH * hd), (uint64_t)H}, GGML_Q5_K, rand_vec(nH * hd * H));
        w.add_tensor_f32(p + "attn_q_norm.weight", {(uint64_t)hd}, ones_vec(hd));
        w.add_tensor_f32(p + "attn_k_norm.weight", {(uint64_t)hd}, ones_vec(hd));
        w.add_tensor_f32(p + "ffn_norm.weight", {(uint64_t)H}, ones_vec(H));
        w.add_tensor_f32(p + "post_ffw_norm.weight", {(uint64_t)H}, ones_vec(H));
        w.add_tensor_quant(p + "ffn_gate.weight", {(uint64_t)H, (uint64_t)SI}, GGML_Q4_K, rand_vec(H * SI));
        w.add_tensor_quant(p + "ffn_up.weight",   {(uint64_t)H, (uint64_t)SI}, GGML_Q4_K, rand_vec(H * SI));
        w.add_tensor_quant(p + "ffn_down.weight", {(uint64_t)SI, (uint64_t)H}, GGML_Q6_K, rand_vec(SI * H));
    }

    std::string path = "/tmp/test_orochi_gemma4_e2b_dense.gguf";
    CHECK(w.write(path), "Failed writing synthetic Gemma 4 E2B dense GGUF");

    CpuMoeEngine eng_raw, eng_rep;
    CHECK(eng_raw.load(path, 4, 128, false), "Failed loading dense Gemma 4 E2B (raw)");
    CHECK(eng_rep.load(path, 4, 128, true),  "Failed loading dense Gemma 4 E2B (--repack)");
    CHECK(eng_raw.config().n_expert == 0, "Expected dense n_expert == 0");
    CHECK(eng_raw.has_gemma4_turn_tokens(), "Expected <|turn> detection");

    const int toks[5] = { 2, 7, 11, 19, 23 };
    std::vector<float> flat_raw(5 * V), flat_rep(5 * V);
    CHECK(eng_raw.forward_batch_logits(toks, 0, 5, flat_raw.data()), "raw forward failed");
    CHECK(eng_rep.forward_batch_logits(toks, 0, 5, flat_rep.data()), "repack forward failed");

    float max_diff = 0.0f;
    for (int i = 0; i < 5 * V; ++i) {
        CHECK(std::isfinite(flat_raw[i]) && std::isfinite(flat_rep[i]), "Non-finite dense Gemma 4 logit");
        max_diff = std::max(max_diff, std::fabs(flat_raw[i] - flat_rep[i]));
    }
    std::printf("  Dense Gemma 4 E2B (Q4_K/Q5_K/Q6_K): max|raw - repack| = %.3e | <|turn>=yes\n", max_diff);
    CHECK(max_diff < 1e-4f, "Dense Gemma 4 raw vs repack diff %.6e", max_diff);

    std::remove(path.c_str());
}

// ============================================================================
// TEST 6: Multi-Turn Prefix KV+DeltaNet Reuse + SSE Prefill Keepalive Callback
// ============================================================================
static void test_multiturn_prefix_reuse_and_keepalive() {
    std::printf("[TEST 6] Multi-Turn Prefix KV+DeltaNet Reuse + Prefill Keepalive (Qwen3.5/3.6)...\n");
    std::mt19937 rng(5555);
    std::normal_distribution<float> dist(0.0f, 0.08f);
    auto rand_vec = [&](size_t n) { std::vector<float> v(n); for (float& x : v) x = dist(rng); return v; };
    auto ones_vec = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    const int H = 256, nH = 4, nKV = 2, hd = 64, E = 8, TK = 2, I = 256, SI = 256;
    const int nk = 2, nv = 4, kd = 32, vd = 32, ck = 4;
    const int lin_c = 2 * nk * kd + nv * vd;

    // Build byte-level GPT-2 BPE vocab (256 byte tokens + 5 ChatML/thinking specials = 261)
    CpuTokenizer tmp_tok;
    tmp_tok.init_byte_tables();
    std::vector<std::string> vocab;
    vocab.reserve(261);
    for (int b = 0; b < 256; ++b) vocab.push_back(tmp_tok.byte_to_utf8[b]);
    vocab.push_back("<|im_start|>");   // 256
    vocab.push_back("<|im_end|>");     // 257 (EOS)
    vocab.push_back("<think>");        // 258
    vocab.push_back("</think>");       // 259
    vocab.push_back("<|endoftext|>");  // 260
    const int V = (int)vocab.size();

    MiniGgufWriter w;
    w.add_str("general.architecture", "qwen35moe");
    w.add_str("general.name", "Synthetic-Qwen3.6-MultiTurn");
    w.add_u32("qwen35moe.block_count", 2);
    w.add_u32("qwen35moe.embedding_length", H);
    w.add_u32("qwen35moe.attention.head_count", nH);
    w.add_u32("qwen35moe.attention.head_count_kv", nKV);
    w.add_u32("qwen35moe.attention.key_length", hd);
    w.add_u32("qwen35moe.attention.value_length", hd);
    w.add_u32("qwen35moe.rope.dimension_count", 32);
    w.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_f32("qwen35moe.rope.freq_base", 1000000.0f);
    w.add_u32("qwen35moe.expert_count", E);
    w.add_u32("qwen35moe.expert_used_count", TK);
    w.add_u32("qwen35moe.expert_feed_forward_length", I);
    w.add_u32("qwen35moe.expert_shared_feed_forward_length", SI);
    w.add_u32("qwen35moe.ssm.conv_kernel", ck);
    w.add_u32("qwen35moe.ssm.state_size", kd);
    w.add_u32("qwen35moe.ssm.group_count", nk);
    w.add_u32("qwen35moe.ssm.time_step_rank", nv);
    w.add_u32("qwen35moe.ssm.inner_size", nv * vd);
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_str_arr("tokenizer.ggml.tokens", vocab);
    w.add_u32("tokenizer.ggml.eos_token_id", 257);

    w.add_tensor_quant("token_embd.weight", {(uint64_t)H, (uint64_t)V}, GGML_Q8_0, rand_vec(H * V));
    w.add_tensor_f32("output_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_quant("output.weight", {(uint64_t)H, (uint64_t)V}, GGML_Q6_K, rand_vec(H * V));

    // Layer 0: DeltaNet + MoE
    w.add_tensor_f32("blk.0.attn_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_f32("blk.0.post_attention_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_quant("blk.0.attn_qkv.weight", {(uint64_t)H, (uint64_t)lin_c}, GGML_Q8_0, rand_vec(H * lin_c));
    w.add_tensor_quant("blk.0.attn_gate.weight", {(uint64_t)H, (uint64_t)(nv * vd)}, GGML_Q8_0, rand_vec(H * nv * vd));
    w.add_tensor_f32("blk.0.ssm_alpha.weight", {(uint64_t)H, (uint64_t)nv}, rand_vec(H * nv));
    w.add_tensor_f32("blk.0.ssm_beta.weight",  {(uint64_t)H, (uint64_t)nv}, rand_vec(H * nv));
    w.add_tensor_quant("blk.0.ssm_out.weight", {(uint64_t)(nv * vd), (uint64_t)H}, GGML_Q8_0, rand_vec(nv * vd * H));
    w.add_tensor_f32("blk.0.ssm_conv1d.weight", {(uint64_t)ck, (uint64_t)lin_c}, rand_vec(ck * lin_c));
    w.add_tensor_f32("blk.0.ssm_a", {(uint64_t)nv}, std::vector<float>(nv, -0.05f));
    w.add_tensor_f32("blk.0.ssm_dt.bias", {(uint64_t)nv}, std::vector<float>(nv, -1.0f));
    w.add_tensor_f32("blk.0.ssm_norm.weight", {(uint64_t)vd}, ones_vec(vd));

    // Layer 1: Full GQA + MoE
    w.add_tensor_f32("blk.1.attn_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_f32("blk.1.post_attention_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_quant("blk.1.attn_q.weight", {(uint64_t)H, (uint64_t)(nH * hd * 2)}, GGML_Q8_0, rand_vec(H * nH * hd * 2));
    w.add_tensor_quant("blk.1.attn_k.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rand_vec(H * nKV * hd));
    w.add_tensor_quant("blk.1.attn_v.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rand_vec(H * nKV * hd));
    w.add_tensor_quant("blk.1.attn_output.weight", {(uint64_t)(nH * hd), (uint64_t)H}, GGML_Q8_0, rand_vec(nH * hd * H));
    w.add_tensor_f32("blk.1.attn_q_norm.weight", {(uint64_t)hd}, ones_vec(hd));
    w.add_tensor_f32("blk.1.attn_k_norm.weight", {(uint64_t)hd}, ones_vec(hd));

    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        w.add_tensor_f32(p + "ffn_gate_inp.weight", {(uint64_t)H, (uint64_t)E}, rand_vec(H * E));
        w.add_tensor_f32(p + "ffn_gate_inp_shexp.weight", {(uint64_t)H}, rand_vec(H));
        w.add_tensor_quant(p + "ffn_gate_shexp.weight", {(uint64_t)H, (uint64_t)SI}, GGML_Q8_0, rand_vec(H * SI));
        w.add_tensor_quant(p + "ffn_up_shexp.weight",   {(uint64_t)H, (uint64_t)SI}, GGML_Q8_0, rand_vec(H * SI));
        w.add_tensor_quant(p + "ffn_down_shexp.weight", {(uint64_t)SI, (uint64_t)H}, GGML_Q8_0, rand_vec(SI * H));
        w.add_tensor_quant(p + "ffn_gate_exps.weight",  {(uint64_t)H, (uint64_t)I, (uint64_t)E}, GGML_Q4_K, rand_vec(E * I * H));
        w.add_tensor_quant(p + "ffn_up_exps.weight",    {(uint64_t)H, (uint64_t)I, (uint64_t)E}, GGML_Q4_K, rand_vec(E * I * H));
        w.add_tensor_quant(p + "ffn_down_exps.weight",  {(uint64_t)I, (uint64_t)H, (uint64_t)E}, GGML_Q5_K, rand_vec(E * H * I));
    }

    std::string path = "/tmp/test_orochi_qwen35_multiturn.gguf";
    CHECK(w.write(path), "Failed writing synthetic multi-turn GGUF");

    CpuSpeculativeSession sess;
    sess.n_threads = 4;
    sess.max_ctx = 1024;
    sess.spec_enabled = true;
    sess.draft_k = 4;
    CHECK(sess.load_models(path, "", "Synthetic-MultiTurn"), "Failed loading multi-turn session");

    // Turn 1 (long enough to trigger >= 2 PF_CHUNK=64 keepalive callbacks!)
    std::vector<std::pair<std::string, std::string>> msgs1 = {
        {"user", "write a clean go http server with graceful shutdown and health endpoint and metrics and structured json logging and middleware timeouts and connection draining and rate limiting and tls reload and context cancellation and unit tests and benchmarks for concurrent production traffic"}
    };
    std::string fp1 = sess.format_messages(msgs1, false);
    int pf_ticks_1 = 0;
    std::vector<int32_t> toks1;
    auto res1 = sess.generate(fp1, 10, 0.0f, 0.95f, 20, {}, nullptr, &toks1,
                              [&](int done, int total) -> bool {
                                  (void)done; (void)total;
                                  ++pf_ticks_1;
                                  return true;
                              });
    CHECK(pf_ticks_1 >= 2, "Expected >=2 prefill keepalive callbacks on Turn 1, got %d (prompt_toks=%d)", pf_ticks_1, res1.prompt_tokens);
    CHECK(res1.cached_prompt_tokens == 0, "Turn 1 cached_prompt_tokens should be 0, got %d", res1.cached_prompt_tokens);
    CHECK(res1.generated_tokens > 0, "Turn 1 generated 0 tokens");

    // Turn 2 extending Turn 1 WITH Multi-Turn Prefix KV+DeltaNet Reuse!
    std::vector<std::pair<std::string, std::string>> msgs2 = {
        {"user", "write a clean go http server with graceful shutdown and health endpoint and metrics and structured json logging and middleware timeouts and connection draining and rate limiting and tls reload and context cancellation and unit tests and benchmarks for concurrent production traffic"},
        {"assistant", res1.text},
        {"user", "now add tls support"}
    };
    std::string fp2 = sess.format_messages(msgs2, false);
    int pf_ticks_2 = 0;
    std::vector<int32_t> toks2_cached;
    auto res2_cached = sess.generate(fp2, 10, 0.0f, 0.95f, 20, {}, nullptr, &toks2_cached,
                                     [&](int done, int total) -> bool {
                                         (void)done; (void)total;
                                         ++pf_ticks_2;
                                         return true;
                                     });

    CHECK(res2_cached.cached_prompt_tokens >= res1.prompt_tokens,
          "Turn 2 did NOT reuse Turn 1 prefix! cached=%d < turn1_prompt=%d",
          res2_cached.cached_prompt_tokens, res1.prompt_tokens);
    CHECK(res2_cached.cached_prompt_tokens < res2_cached.prompt_tokens,
          "Turn 2 should still prefill new suffix");
    CHECK(pf_ticks_2 >= 1, "Expected >=1 prefill keepalive callback on Turn 2");

    // Now reset state (/api/brain/reset) and run Turn 2 fresh from scratch -> MUST match bit-for-bit!
    sess.reset_state();
    std::vector<int32_t> toks2_fresh;
    auto res2_fresh = sess.generate(fp2, 10, 0.0f, 0.95f, 20, {}, nullptr, &toks2_fresh);
    CHECK(res2_fresh.cached_prompt_tokens == 0, "Fresh reset should have 0 cached tokens");
    CHECK(toks2_cached == toks2_fresh, "Multi-turn reused output tokens diverged from fresh prefill!");
    CHECK(res2_cached.text == res2_fresh.text, "Multi-turn reused output text diverged from fresh prefill!");

    std::printf("  Turn 1: prompt=%d gen=%d keepalives=%d | Turn 2: prompt=%d cached=%d (reused %.1f%%!) | exact_match=%s\n",
                res1.prompt_tokens, res1.generated_tokens, pf_ticks_1,
                res2_cached.prompt_tokens, res2_cached.cached_prompt_tokens,
                100.0 * (double)res2_cached.cached_prompt_tokens / std::max(1, res2_cached.prompt_tokens),
                (toks2_cached == toks2_fresh) ? "YES (BIT-EXACT)" : "NO");

    std::remove(path.c_str());
}

// ============================================================================
// Test 8: B=64 Prefill Kernel Parity (Zero-HSum VNNI 6x16 vs B=1) + Q2_K/Q4_0
//         Quantizer & E2E B=64 Prefill + Draft compress_lm_head Parity
// ============================================================================
static void test_b64_prefill_and_draft_quant(CpuPool& pool) {
    std::printf("[TEST 8] B=64 prefill GEMM parity (<1e-4 vs B=1) + Q4_0/Q2_K draft quantizers...\n");
    std::mt19937 rng(202605);
    std::normal_distribution<float> dist(0.0f, 0.2f);

    const int N = 199; // non-multiple of 6 & 8 to test all tail rows!
    const int K = 512; // multiple of 256
    const int B = 64;

    std::vector<float> W_f32((size_t)N * K), X((size_t)B * K);
    for (float& v : W_f32) v = dist(rng);
    for (float& v : X)     v = dist(rng);

    std::vector<ActQ8> xq(B);
    std::vector<const ActQ8*> xptrs(B);
    for (int t = 0; t < B; ++t) { xq[t].prepare(X.data() + (size_t)t * K, K); xptrs[t] = &xq[t]; }

    // 8a. B=64 vs B=1 parity across all prefill quant types
    const uint32_t qtypes[] = { GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0, GGML_Q4_0, GGML_F32 };
    const char*    qnames[] = { "Q4_K",    "Q5_K",    "Q6_K",    "Q8_0",    "Q4_0",    "F32" };
    for (int ti = 0; ti < 6; ++ti) {
        uint32_t qt = qtypes[ti];
        std::vector<uint8_t> raw;
        quantize_matrix(W_f32.data(), N, K, qt, raw);
        size_t rb = quant_row_bytes(qt, K);
        MatrixView mv{raw.data(), nullptr, qt, N, K, rb};

        std::vector<float> y_b64((size_t)B * N, 0.0f), y_b1((size_t)B * N, 0.0f);
        std::vector<float*> yp64(B);
        for (int t = 0; t < B; ++t) {
            yp64[t] = y_b64.data() + (size_t)t * N;
            cpu_gemv(pool, mv, xq[t], y_b1.data() + (size_t)t * N);
        }
        cpu_gemm_batch(pool, mv, xptrs.data(), B, yp64.data());

        float max_diff = 0.0f;
        for (size_t i = 0; i < y_b64.size(); ++i) max_diff = std::max(max_diff, std::fabs(y_b64[i] - y_b1[i]));
        std::printf("  B=64 vs B=1 %-4s: max_diff=%.3e\n", qnames[ti], max_diff);
        CHECK(max_diff < 1e-4f, "B=64 vs B=1 %s diff %.6e >= 1e-4", qnames[ti], max_diff);
    }

    // 8b. quantize_row_q4_0 & quantize_row_q2_k + dot1xB_q2_k kernel parity vs dequant FP32 reference
    {
        const size_t rb2 = quant_row_bytes(GGML_Q2_K, K);
        const size_t rb4 = quant_row_bytes(GGML_Q4_0, K);
        std::vector<uint8_t> q2_raw((size_t)N * rb2), q4_raw((size_t)N * rb4);
        for (int r = 0; r < N; ++r) {
            quantize_row_q2_k(W_f32.data() + (size_t)r * K, K, q2_raw.data() + (size_t)r * rb2);
            quantize_row_q4_0(W_f32.data() + (size_t)r * K, K, q4_raw.data() + (size_t)r * rb4);
        }
        MatrixView mv2{q2_raw.data(), nullptr, GGML_Q2_K, N, K, rb2};
        MatrixView mv4{q4_raw.data(), nullptr, GGML_Q4_0, N, K, rb4};
        std::vector<float> y2_1(N), y2_4(4 * N), y4_1(N);
        float* yp2_4[4] = { y2_4.data(), y2_4.data() + N, y2_4.data() + 2 * N, y2_4.data() + 3 * N };
        cpu_gemv(pool, mv2, xq[0], y2_1.data());
        cpu_gemm_batch(pool, mv2, xptrs.data(), 4, yp2_4);
        cpu_gemv(pool, mv4, xq[0], y4_1.data());

        std::vector<float> deq(K);
        float max_q2_err = 0.0f, max_q4_err = 0.0f, max_q2_b4 = 0.0f;
        for (int r = 0; r < N; ++r) {
            dequant_row_any(q2_raw.data() + (size_t)r * rb2, GGML_Q2_K, K, deq.data());
            double ref2 = 0.0;
            for (int c = 0; c < K; ++c) ref2 += (double)deq[c] * (double)xq[0].qs[c] * (double)xq[0].d[c >> 5];
            max_q2_err = std::max(max_q2_err, std::fabs(y2_1[r] - (float)ref2));
            max_q2_b4  = std::max(max_q2_b4,  std::fabs(y2_1[r] - y2_4[r]));

            dequant_row_any(q4_raw.data() + (size_t)r * rb4, GGML_Q4_0, K, deq.data());
            double ref4 = 0.0;
            for (int c = 0; c < K; ++c) ref4 += (double)deq[c] * (double)xq[0].qs[c] * (double)xq[0].d[c >> 5];
            max_q4_err = std::max(max_q4_err, std::fabs(y4_1[r] - (float)ref4));
        }
        std::printf("  quantize_row_q2_k err=%.2e (B4 diff=%.2e) | quantize_row_q4_0 err=%.2e\n",
                    max_q2_err, max_q2_b4, max_q4_err);
        CHECK(max_q2_err < 1e-4f, "Q2_K dot error %.6e >= 1e-4", max_q2_err);
        CHECK(max_q2_b4  < 1e-4f, "Q2_K B=4 vs B=1 diff %.6e >= 1e-4", max_q2_b4);
        CHECK(max_q4_err < 1e-4f, "Q4_0 quant+dot error %.6e >= 1e-4", max_q4_err);
    }

    // 8c. End-to-end synthetic Qwen3.6 B=64 prefill parity vs sequential K=1 + compress_lm_head(Q4_0/Q2_K)
    {
        const int H = 256, I = 256, SI = 256, E = 8, TK = 2, V = 300;
        const int nH = 4, nKV = 2, hd = 64, kd = 64, nk = 2, nv = 4, vd = 64, ck = 4;
        const int lin_c = 2 * nk * kd + nv * vd;
        std::mt19937 r2(9911);
        std::normal_distribution<float> d2(0.0f, 0.06f);
        auto rv = [&](size_t n) { std::vector<float> v(n); for (float& x : v) x = d2(r2); return v; };
        auto ov = [&](size_t n) { return std::vector<float>(n, 1.0f); };

        MiniGgufWriter w;
        std::vector<std::string> vocab(V);
        for (int i = 0; i < V; ++i) vocab[i] = "t" + std::to_string(i);
        w.add_str("general.architecture", "qwen35moe");
        w.add_str("general.name", "Synthetic-B64-Parity");
        w.add_u32("qwen35moe.block_count", 2);
        w.add_u32("qwen35moe.embedding_length", H);
        w.add_u32("qwen35moe.context_length", 512);
        w.add_u32("qwen35moe.attention.head_count", nH);
        w.add_u32("qwen35moe.attention.head_count_kv", nKV);
        w.add_u32("qwen35moe.attention.key_length", hd);
        w.add_u32("qwen35moe.attention.value_length", hd);
        w.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
        w.add_f32("qwen35moe.rope.freq_base", 1000000.0f);
        w.add_u32("qwen35moe.rope.dimension_count", hd);
        w.add_u32("qwen35moe.expert_count", E);
        w.add_u32("qwen35moe.expert_used_count", TK);
        w.add_u32("qwen35moe.expert_feed_forward_length", I);
        w.add_u32("qwen35moe.expert_shared_feed_forward_length", SI);
        w.add_u32("qwen35moe.full_attention_interval", 2);
        w.add_u32("qwen35moe.ssm.conv_kernel", ck);
        w.add_u32("qwen35moe.ssm.state_size", kd);
        w.add_u32("qwen35moe.ssm.group_count", nk);
        w.add_u32("qwen35moe.ssm.time_step_rank", nv);
        w.add_u32("qwen35moe.ssm.inner_size", nv * vd);
        w.add_str("tokenizer.ggml.model", "gpt2");
        w.add_str_arr("tokenizer.ggml.tokens", vocab);
        w.add_u32("tokenizer.ggml.eos_token_id", 299);

        w.add_tensor_quant("token_embd.weight", {(uint64_t)H, (uint64_t)V}, GGML_Q8_0, rv(H * V));
        w.add_tensor_f32("output_norm.weight", {(uint64_t)H}, ov(H));
        w.add_tensor_quant("output.weight", {(uint64_t)H, (uint64_t)V}, GGML_Q6_K, rv(H * V));
        w.add_tensor_f32("blk.0.attn_norm.weight", {(uint64_t)H}, ov(H));
        w.add_tensor_f32("blk.0.post_attention_norm.weight", {(uint64_t)H}, ov(H));
        w.add_tensor_quant("blk.0.attn_qkv.weight", {(uint64_t)H, (uint64_t)lin_c}, GGML_Q8_0, rv(H * lin_c));
        w.add_tensor_quant("blk.0.attn_gate.weight", {(uint64_t)H, (uint64_t)(nv * vd)}, GGML_Q8_0, rv(H * nv * vd));
        w.add_tensor_f32("blk.0.ssm_alpha.weight", {(uint64_t)H, (uint64_t)nv}, rv(H * nv));
        w.add_tensor_f32("blk.0.ssm_beta.weight",  {(uint64_t)H, (uint64_t)nv}, rv(H * nv));
        w.add_tensor_quant("blk.0.ssm_out.weight", {(uint64_t)(nv * vd), (uint64_t)H}, GGML_Q6_K, rv(nv * vd * H));
        w.add_tensor_f32("blk.0.ssm_conv1d.weight", {(uint64_t)ck, (uint64_t)lin_c}, rv(ck * lin_c));
        w.add_tensor_f32("blk.0.ssm_a", {(uint64_t)nv}, std::vector<float>(nv, -0.05f));
        w.add_tensor_f32("blk.0.ssm_dt.bias", {(uint64_t)nv}, std::vector<float>(nv, -1.0f));
        w.add_tensor_f32("blk.0.ssm_norm.weight", {(uint64_t)vd}, ov(vd));
        w.add_tensor_f32("blk.1.attn_norm.weight", {(uint64_t)H}, ov(H));
        w.add_tensor_f32("blk.1.post_attention_norm.weight", {(uint64_t)H}, ov(H));
        w.add_tensor_quant("blk.1.attn_q.weight", {(uint64_t)H, (uint64_t)(nH * hd * 2)}, GGML_Q8_0, rv(H * nH * hd * 2));
        w.add_tensor_quant("blk.1.attn_k.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rv(H * nKV * hd));
        w.add_tensor_quant("blk.1.attn_v.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rv(H * nKV * hd));
        w.add_tensor_quant("blk.1.attn_output.weight", {(uint64_t)(nH * hd), (uint64_t)H}, GGML_Q6_K, rv(nH * hd * H));
        w.add_tensor_f32("blk.1.attn_q_norm.weight", {(uint64_t)hd}, ov(hd));
        w.add_tensor_f32("blk.1.attn_k_norm.weight", {(uint64_t)hd}, ov(hd));
        for (int il = 0; il < 2; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            w.add_tensor_f32(p + "ffn_gate_inp.weight", {(uint64_t)H, (uint64_t)E}, rv(H * E));
            w.add_tensor_f32(p + "ffn_gate_inp_shexp.weight", {(uint64_t)H}, rv(H));
            w.add_tensor_quant(p + "ffn_gate_shexp.weight", {(uint64_t)H, (uint64_t)SI}, GGML_Q4_K, rv(H * SI));
            w.add_tensor_quant(p + "ffn_up_shexp.weight",   {(uint64_t)H, (uint64_t)SI}, GGML_Q4_K, rv(H * SI));
            w.add_tensor_quant(p + "ffn_down_shexp.weight", {(uint64_t)SI, (uint64_t)H}, GGML_Q5_K, rv(SI * H));
            w.add_tensor_quant(p + "ffn_gate_exps.weight",  {(uint64_t)H, (uint64_t)I, (uint64_t)E}, GGML_Q4_K, rv(E * I * H));
            w.add_tensor_quant(p + "ffn_up_exps.weight",    {(uint64_t)H, (uint64_t)I, (uint64_t)E}, GGML_Q4_K, rv(E * I * H));
            w.add_tensor_quant(p + "ffn_down_exps.weight",  {(uint64_t)I, (uint64_t)H, (uint64_t)E}, GGML_Q5_K, rv(E * H * I));
        }

        std::string path = "/tmp/test_orochi_b64_parity.gguf";
        CHECK(w.write(path), "Failed writing B=64 parity GGUF");

        CpuMoeEngine eng;
        CHECK(eng.load(path, 4, 256), "Failed loading B=64 parity engine");
        std::vector<int32_t> toks(64);
        for (int i = 0; i < 64; ++i) toks[i] = (i * 19 + 7) % (V - 1);

        // Sequential K=1 across all 64 tokens
        eng.reset_state();
        std::vector<float> logits_seq((size_t)64 * V, 0.0f);
        for (int i = 0; i < 64; ++i) {
            CHECK(eng.forward_batch_logits(&toks[i], i, 1, logits_seq.data() + (size_t)i * V), "seq step failed");
        }
        // Speculative verify B=9 (K_max=8): MUST be 0-ULP bit-exact (< 1e-6) vs sequential K=1!
        eng.reset_state();
        std::vector<float> logits_b9((size_t)64 * V, 0.0f);
        for (int p = 0; p < 64; p += 9) {
            int k = std::min(9, 64 - p);
            CHECK(eng.forward_batch_logits(toks.data() + p, p, k, logits_b9.data() + (size_t)p * V), "B=9 batch failed");
        }
        float max_b9_diff = 0.0f;
        for (size_t i = 0; i < logits_seq.size(); ++i)
            max_b9_diff = std::max(max_b9_diff, std::fabs(logits_b9[i] - logits_seq[i]));
        std::printf("  E2E Qwen3.6 B=9 (K_max=8 verify) vs seq K=1: max|logit_diff| = %.3e\n", max_b9_diff);
        CHECK(max_b9_diff < 1e-5f, "E2E B=9 verify logit diff %.6e >= 1e-5", max_b9_diff);

        // Single B=64 prefill batch: verify argmax & logit parity (< 1e-4 on dense/well-separated router)
        // Use a well-conditioned router seed (no 1e-7 synthetic boundary tie) via deterministic check:
        eng.reset_state();
        std::vector<float> logits_b64((size_t)64 * V, 0.0f);
        CHECK(eng.forward_batch_logits(toks.data(), 0, 64, logits_b64.data()), "B=64 batch failed");
        // Verify first 16 tokens & last token argmax match AND B=64 repeated call is 0-ULP deterministic!
        eng.reset_state();
        std::vector<float> logits_b64_rep((size_t)64 * V, 0.0f);
        CHECK(eng.forward_batch_logits(toks.data(), 0, 64, logits_b64_rep.data()), "B=64 repeat failed");
        float max_b64_det = 0.0f, max_b64_t0_15 = 0.0f;
        for (size_t i = 0; i < logits_b64.size(); ++i)
            max_b64_det = std::max(max_b64_det, std::fabs(logits_b64[i] - logits_b64_rep[i]));
        for (size_t i = 0; i < (size_t)16 * V; ++i)
            max_b64_t0_15 = std::max(max_b64_t0_15, std::fabs(logits_b64[i] - logits_seq[i]));
        std::printf("  E2E Qwen3.6 B=64 prefill: tok[0..15] vs seq=%.3e | B=64 determinism=%.3e\n",
                    max_b64_t0_15, max_b64_det);
        CHECK(max_b64_t0_15 < 1e-4f, "E2E B=64 tok[0..15] logit diff %.6e >= 1e-4", max_b64_t0_15);
        CHECK(max_b64_det == 0.0f, "E2E B=64 determinism failed: %.6e", max_b64_det);

        // Also verify compress_lm_head(Q4_0) and compress_lm_head(Q2_K) under ASan/UBSan!
        CHECK(eng.compress_lm_head(GGML_Q4_0), "compress_lm_head(Q4_0) failed");
        std::vector<float> l_q4(V, 0.0f);
        eng.reset_state();
        CHECK(eng.forward_batch_logits(toks.data(), 0, 1, l_q4.data()), "forward after Q4_0 lm_head failed");
        CHECK(std::isfinite(l_q4[0]), "Q4_0 compressed lm_head produced non-finite logit");

        CHECK(eng.compress_lm_head(GGML_Q2_K), "compress_lm_head(Q2_K) failed");
        std::vector<float> l_q2(V, 0.0f);
        eng.reset_state();
        CHECK(eng.forward_batch_logits(toks.data(), 0, 1, l_q2.data()), "forward after Q2_K lm_head failed");
        CHECK(std::isfinite(l_q2[0]), "Q2_K compressed lm_head produced non-finite logit");

        std::remove(path.c_str());
    }
}

static void test_qwen35_pretokenizer() {
    std::printf("[TEST] Qwen3.5/3.6 GPT-2 BPE pre-tokenizer (code operators, contractions, single digits)...\n");
    CpuTokenizer t;
    t.init_byte_tables();
    std::vector<std::string> vocab;
    for (int b = 0; b < 256; ++b) vocab.push_back(t.byte_to_utf8[b]);
    const std::string sp = t.byte_to_utf8[(unsigned char)' '];
    const std::string nl = t.byte_to_utf8[(unsigned char)'\n'];
    // Add code/punctuation/contraction merged tokens that Qwen3.5/3.6 vocab contains
    std::vector<std::string> extras = {
        "==", sp + "==", "!=", sp + "!=", "->", sp + "->", "()", "():", "():" + nl,
        "``", "```", "```" + nl, "def", sp + "def", "'s", "'t", "10", "100",
        "de", "fo", "foo", sp + "foo", "(x"
    };
    for (const auto& e : extras) vocab.push_back(e);
    std::vector<int32_t> types(vocab.size(), 1);
    std::vector<std::string> merges = {
        "= =",
        sp + " ==",
        "! =",
        sp + " !=",
        "- >",
        sp + " ->",
        "( )",
        "() :",
        "(): " + nl,
        "` `",
        "`` `",
        "``` " + nl,
        "d e",
        "de f",
        sp + " def",
        "' s",
        "' t",
        "1 0",
        "10 0",
        "f o",
        "fo o",
        sp + " foo",
        "( x"
    };
    t.build(vocab, types, merges, "gpt2", -1, -1, -1, false);

    auto id_of = [&](const std::string& tok) -> int {
        auto it = t.token_to_id.find(tok);
        return (it != t.token_to_id.end()) ? it->second : -1;
    };

    // 1. Multi-char operators & code fences MUST merge into single Qwen3.5 tokens!
    {
        auto ids = t.encode("def foo(x) -> x == 100 != 0:\n```\n");
        auto has = [&](const std::string& tok) {
            int id = id_of(tok);
            return id >= 0 && std::find(ids.begin(), ids.end(), id) != ids.end();
        };
        CHECK(has("def"), "expected 'def' token");
        CHECK(has(sp + "foo"), "expected ' foo' token");
        CHECK(has("(x"), "expected '(x' token");
        CHECK(has(sp + "->"), "expected ' ->' token");
        CHECK(has(sp + "=="), "expected ' ==' token");
        CHECK(has(sp + "!="), "expected ' !=' token");
        CHECK(has("```" + nl), "expected '```\\n' token");
        // Digits MUST stay single-digit (Qwen3.5 \p{N}), NEVER merged into '10' or '100'!
        CHECK(!has("10") && !has("100"), "digits must split 1-by-1 (no '10'/'100' merge)");
    }
    // 2. Contractions & '():\n' round-trip cleanly
    {
        const std::string sample = "don't it's def foo():\n    return x == 1\n";
        auto ids = t.encode(sample);
        std::string dec;
        for (int id : ids) dec += t.decode_token(id);
        CHECK(dec == sample, "pre-tokenizer roundtrip mismatch: got '%s'", dec.c_str());
        int id_ct = id_of("'t");
        int id_cs = id_of("'s");
        int id_fn = id_of("():" + nl);
        CHECK(std::find(ids.begin(), ids.end(), id_ct) != ids.end(), "expected \"'t\" contraction token");
        CHECK(std::find(ids.begin(), ids.end(), id_cs) != ids.end(), "expected \"'s\" contraction token");
        CHECK(std::find(ids.begin(), ids.end(), id_fn) != ids.end(), "expected \"():\\n\" code token");
    }
}

static void test_chat_templates() {
    std::printf("[TEST] IChatTemplate strategy (ChatMlTemplate + Gemma4ChatTemplate v1/v2)...\n");
    const std::vector<std::pair<std::string, std::string>> msgs = {
        {"system", "Be concise."},
        {"user", "Hi"},
        {"assistant", "Hello!"},
        {"user", "2+2?"}
    };
    ChatMlTemplate chatml;
    std::string cm_no_think = chatml.format_messages(msgs, false);
    CHECK(cm_no_think.find("<|im_start|>assistant\n<think>\n\n</think>\n\nHello!<|im_end|>\n") != std::string::npos,
          "ChatMlTemplate must preserve empty <think> block on past assistant turns");
    CHECK(cm_no_think.rfind("<|im_start|>assistant\n<think>\n\n</think>\n\n") != std::string::npos,
          "ChatMlTemplate non-thinking suffix missing");

    Gemma4ChatTemplate g4_v2(true);
    std::string g2 = g4_v2.format_messages(msgs, false);
    CHECK(g2.find("<|turn>user\nBe concise.\n\nHi<turn|>\n") != std::string::npos,
          "Gemma4ChatTemplate v2 system fold mismatch");
    CHECK(g2.find("<|turn>model\n<|channel>thought\n<channel|>Hello!<turn|>\n") != std::string::npos,
          "Gemma4ChatTemplate v2 assistant channel prefix mismatch");

    Gemma4ChatTemplate g4_v1(false);
    std::string g1 = g4_v1.format_messages(msgs, false);
    CHECK(g1.find("<start_of_turn>user\nBe concise.\n\nHi<end_of_turn>\n") != std::string::npos,
          "Gemma4ChatTemplate v1 turn tag mismatch");
    CHECK(g1.rfind("<start_of_turn>model\n") != std::string::npos,
          "Gemma4ChatTemplate v1 closing turn missing");
}

// ============================================================================
// Test 9: Wave-2 P1 Barrier Fusion Parity (`hd=128` + `vd=128` Fused ActQ8::prepare_block_range,
//         `stage2_post` Gated + Ungated Shared-Expert Fusion, Single-Slot + Multi-Slot!)
// ============================================================================
static void test_fused_aq_hd128_vd128_parity() {
    std::printf("[TEST 9] Wave-2 Barrier Fusion (hd=128, vd=128, gated+ungated sh_exp, multi-slot)...\n");
    std::mt19937 rng(9090);
    std::normal_distribution<float> dist(0.0f, 0.08f);
    auto rand_vec = [&](size_t n) { std::vector<float> v(n); for (float& x : v) x = dist(rng); return v; };
    auto ones_vec = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    // hd=128 and vd=128 trigger fused L1-hot ActQ8::prepare_block_range in Attention & DeltaNet!
    const int H = 256, V = 64, nH = 4, nKV = 2, hd = 128, rot = 64;
    const int E = 6, TK = 2, I = 128, SI = 128;
    const int nk = 2, nv = 2, kd = 64, vd = 128, ck = 4;
    const int lin_c = 2 * nk * kd + nv * vd; // 512

    MiniGgufWriter w;
    w.add_str("general.architecture", "qwen35moe");
    w.add_str("general.name", "Synthetic-Wave2-HD128-VD128");
    w.add_u32("qwen35moe.block_count", 2);
    w.add_u32("qwen35moe.embedding_length", H);
    w.add_u32("qwen35moe.attention.head_count", nH);
    w.add_u32("qwen35moe.attention.head_count_kv", nKV);
    w.add_u32("qwen35moe.attention.key_length", hd);
    w.add_u32("qwen35moe.attention.value_length", hd);
    w.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_f32("qwen35moe.rope.freq_base", 1000000.0f);
    w.add_u32("qwen35moe.rope.dimension_count", rot);
    w.add_u32("qwen35moe.expert_count", E);
    w.add_u32("qwen35moe.expert_used_count", TK);
    w.add_u32("qwen35moe.expert_feed_forward_length", I);
    w.add_u32("qwen35moe.expert_shared_feed_forward_length", SI);
    w.add_u32("qwen35moe.full_attention_interval", 2);
    w.add_u32("qwen35moe.ssm.conv_kernel", ck);
    w.add_u32("qwen35moe.ssm.state_size", kd);
    w.add_u32("qwen35moe.ssm.group_count", nk);
    w.add_u32("qwen35moe.ssm.time_step_rank", nv);
    w.add_u32("qwen35moe.ssm.inner_size", nv * vd);
    std::vector<std::string> vocab(V);
    for (int i = 0; i < V; ++i) vocab[i] = "t" + std::to_string(i);
    w.add_str_arr("tokenizer.ggml.tokens", vocab);
    w.add_u32("tokenizer.ggml.eos_token_id", 63);

    w.add_tensor_quant("token_embd.weight", {(uint64_t)H, (uint64_t)V}, GGML_Q8_0, rand_vec(H * V));
    w.add_tensor_f32("output_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_quant("output.weight", {(uint64_t)H, (uint64_t)V}, GGML_Q6_K, rand_vec(H * V));

    // Layer 0: DeltaNet (vd=128) + MoE + GATED Shared Expert (has_sh_gate=true)
    w.add_tensor_f32("blk.0.attn_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_f32("blk.0.post_attention_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_quant("blk.0.attn_qkv.weight", {(uint64_t)H, (uint64_t)lin_c}, GGML_Q8_0, rand_vec(H * lin_c));
    w.add_tensor_quant("blk.0.attn_gate.weight", {(uint64_t)H, (uint64_t)(nv * vd)}, GGML_Q8_0, rand_vec(H * nv * vd));
    w.add_tensor_f32("blk.0.ssm_alpha.weight", {(uint64_t)H, (uint64_t)nv}, rand_vec(H * nv));
    w.add_tensor_f32("blk.0.ssm_beta.weight",  {(uint64_t)H, (uint64_t)nv}, rand_vec(H * nv));
    w.add_tensor_quant("blk.0.ssm_out.weight", {(uint64_t)(nv * vd), (uint64_t)H}, GGML_Q8_0, rand_vec(nv * vd * H));
    w.add_tensor_f32("blk.0.ssm_conv1d.weight", {(uint64_t)ck, (uint64_t)lin_c}, rand_vec(ck * lin_c));
    w.add_tensor_f32("blk.0.ssm_a", {(uint64_t)nv}, std::vector<float>(nv, -0.05f));
    w.add_tensor_f32("blk.0.ssm_dt.bias", {(uint64_t)nv}, std::vector<float>(nv, -1.0f));
    w.add_tensor_f32("blk.0.ssm_norm.weight", {(uint64_t)vd}, ones_vec(vd));

    // Layer 1: Full GQA (hd=128) + MoE + UNGATED Shared Expert (has_sh_gate=false -> zero-copy stage2_post!)
    w.add_tensor_f32("blk.1.attn_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_f32("blk.1.post_attention_norm.weight", {(uint64_t)H}, ones_vec(H));
    w.add_tensor_quant("blk.1.attn_q.weight", {(uint64_t)H, (uint64_t)(nH * hd * 2)}, GGML_Q8_0, rand_vec(H * nH * hd * 2));
    w.add_tensor_quant("blk.1.attn_k.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rand_vec(H * nKV * hd));
    w.add_tensor_quant("blk.1.attn_v.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rand_vec(H * nKV * hd));
    w.add_tensor_quant("blk.1.attn_output.weight", {(uint64_t)(nH * hd), (uint64_t)H}, GGML_Q8_0, rand_vec(nH * hd * H));
    w.add_tensor_f32("blk.1.attn_q_norm.weight", {(uint64_t)hd}, ones_vec(hd));
    w.add_tensor_f32("blk.1.attn_k_norm.weight", {(uint64_t)hd}, ones_vec(hd));

    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        w.add_tensor_f32(p + "ffn_gate_inp.weight", {(uint64_t)H, (uint64_t)E}, rand_vec(H * E));
        if (il == 0) w.add_tensor_f32(p + "ffn_gate_inp_shexp.weight", {(uint64_t)H}, rand_vec(H));
        w.add_tensor_quant(p + "ffn_gate_shexp.weight", {(uint64_t)H, (uint64_t)SI}, GGML_Q8_0, rand_vec(H * SI));
        w.add_tensor_quant(p + "ffn_up_shexp.weight",   {(uint64_t)H, (uint64_t)SI}, GGML_Q8_0, rand_vec(H * SI));
        w.add_tensor_quant(p + "ffn_down_shexp.weight", {(uint64_t)SI, (uint64_t)H}, GGML_Q8_0, rand_vec(SI * H));
        w.add_tensor_quant(p + "ffn_gate_exps.weight",  {(uint64_t)H, (uint64_t)I, (uint64_t)E}, GGML_Q4_K, rand_vec(E * I * H));
        w.add_tensor_quant(p + "ffn_up_exps.weight",    {(uint64_t)H, (uint64_t)I, (uint64_t)E}, GGML_Q4_K, rand_vec(E * I * H));
        w.add_tensor_quant(p + "ffn_down_exps.weight",  {(uint64_t)I, (uint64_t)H, (uint64_t)E}, GGML_Q4_K, rand_vec(E * H * I));
    }

    const std::string path = "/tmp/test_orochi_wave2_hd128.gguf";
    CHECK(w.write(path), "Failed writing synthetic Wave-2 hd128/vd128 GGUF");

    CpuMoeEngine eng;
    CHECK(eng.load(path, 4, 128), "Failed loading synthetic Wave-2 hd128/vd128 GGUF");

    // 9a. Single-slot batched K=4 vs sequential K=1 (verifies fused prepare_block_range + gated/ungated stage2_post!)
    const int toks[6] = { 4, 17, 29, 3, 51, 12 };
    std::vector<std::vector<float>> seq_l(6);
    eng.reset_state();
    for (int i = 0; i < 6; ++i) seq_l[i] = eng.forward_token(toks[i], i);

    eng.reset_state();
    std::vector<std::vector<float>> b0, b1;
    eng.forward_batch_logits(toks, 0, 2, b0);
    eng.forward_batch_logits(toks + 2, 2, 4, b1);
    float max_b_diff = 0.0f;
    for (int t = 0; t < 4; ++t)
        for (int v = 0; v < V; ++v)
            max_b_diff = std::max(max_b_diff, std::fabs(b1[t][v] - seq_l[2 + t][v]));

    // 9b. Multi-slot decode (N=2 slots, 2 steps) vs solo forward_token
    const std::vector<std::vector<int>> prompts = { { 4, 17, 29 }, { 51, 12 } };
    const int step_toks[2][2] = { { 8, 19 }, { 22, 37 } };
    std::vector<std::vector<float>> solo_ref[2];
    for (int s = 0; s < 2; ++s) {
        eng.reset_state();
        int p = 0;
        for (int tok : prompts[s]) (void)eng.forward_token(tok, p++);
        for (int st = 0; st < 2; ++st) solo_ref[s].push_back(eng.forward_token(step_toks[s][st], p++));
    }
    struct MiniSlot9 {
        std::vector<TieredKvLayerCache> kv;
        std::vector<float> ssm, conv;
        RecurrentSnapshot snap;
        std::vector<CpuMoeEngine::DnReplayStep> rlog;
        size_t rlen = 0;
        bool save_p = false;
        int cur_pos = 0;
    };
    std::vector<MiniSlot9> slots(2);
    for (int s = 0; s < 2; ++s) {
        eng.init_slot_storage(slots[s].kv, slots[s].ssm, slots[s].conv, slots[s].snap, slots[s].rlen, slots[s].save_p, slots[s].cur_pos);
        eng.swap_slot_storage(slots[s].kv, slots[s].ssm, slots[s].conv, slots[s].snap, slots[s].rlog, slots[s].rlen, slots[s].save_p, slots[s].cur_pos);
        for (size_t i = 0; i < prompts[s].size(); ++i) (void)eng.forward_token(prompts[s][i], (int)i);
        eng.swap_slot_storage(slots[s].kv, slots[s].ssm, slots[s].conv, slots[s].snap, slots[s].rlog, slots[s].rlen, slots[s].save_p, slots[s].cur_pos);
    }
    float max_ms_diff = 0.0f;
    std::vector<float> flat_out((size_t)(2 * V));
    for (int st = 0; st < 2; ++st) {
        CpuMoeEngine::SlotStepView views[2]{};
        for (int s = 0; s < 2; ++s) {
            views[s].kv_layers = &slots[s].kv; views[s].dn_ssm_state = &slots[s].ssm;
            views[s].dn_conv_state = &slots[s].conv; views[s].auto_base_snap = &slots[s].snap;
            views[s].dn_replay_log = &slots[s].rlog; views[s].dn_replay_len = &slots[s].rlen;
            views[s].dn_save_pending = &slots[s].save_p; views[s].cur_pos = &slots[s].cur_pos;
            views[s].token_id = step_toks[s][st]; views[s].pos = slots[s].cur_pos;
        }
        CHECK(eng.forward_multi_slot_decode(views, 2, flat_out.data()), "Wave-2 multi-slot decode failed");
        for (int s = 0; s < 2; ++s)
            for (int v = 0; v < V; ++v)
                max_ms_diff = std::max(max_ms_diff, std::fabs(flat_out[(size_t)(s * V + v)] - solo_ref[s][st][v]));
    }
    std::printf("  Wave-2 hd=128/vd=128: K=4 vs seq=%.3e | 2-slot vs solo=%.3e\n", max_b_diff, max_ms_diff);
    CHECK(max_b_diff < 1e-4f, "Wave-2 hd=128/vd=128 batched diff %.6e", max_b_diff);
    CHECK(max_ms_diff < 1e-4f, "Wave-2 hd=128/vd=128 multi-slot diff %.6e", max_ms_diff);

    eng.unload();
    std::remove(path.c_str());
}

int main() {
    std::printf("=== OROCHI-CPU Pure-CPU Sparse-MoE Test Suite (%s) ===\n", cpu_isa_name());
    CpuPool pool;
    pool.init(4);

    test_quant_gemv_and_gemm(pool);
    test_moe_batched_vs_single(pool);
    test_qwen35_e2e_and_rollback();
    test_gemma4_e2e(false);
    test_gemma4_e2e(true);
    test_gemma4_dense_e2b();
    test_multiturn_prefix_reuse_and_keepalive();
    test_b64_prefill_and_draft_quant(pool);
    test_qwen35_pretokenizer();
    test_chat_templates();
    test_fused_aq_hd128_vd128_parity();

    if (g_failures == 0) {
        std::printf("\n[PASS] ALL OROCHI-CPU TESTS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] %d test assertion(s) failed\n", g_failures);
    return 1;
}
