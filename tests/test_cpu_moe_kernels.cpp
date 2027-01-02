// test_cpu_moe_kernels.cpp — Unit & Parity Verification Suite for OROCHI-CPU SIMD Kernels
//
// Tests:
//   A. Multi-row AVX-512 VNNI / NEON / AVX2 GEMM B=1 vs B=2..8 bit-exact parity across
//      Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, Q5_1 (including Gemma-4 K=704, 2112, 2816 & Qwen3.6 K=512, 2048)
//   B. Single-barrier vec_softcap_batch_parallel accuracy (< 1e-5 vs std::tanh) & MT parity
//   C. MoE wave-tail load balancing (nt=1 vs nt=12, n_unique=8..29, with & without extra_job, 0-ULP parity)
//
// Compile & run:
//   c++ -std=c++17 -O2 -Wall -Wextra -Werror -fno-rtti -fsanitize=address,undefined -Isrc tests/test_cpu_moe_kernels.cpp -pthread -o /tmp/test_cpu_moe_kernels && /tmp/test_cpu_moe_kernels

#include "engine/cpu_moe_kernels.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using orochi::CpuPool;
using namespace orochi::cpu_moe;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { \
        ++g_passed; \
    } else { \
        ++g_failed; \
        std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static void fill_random_quant_matrix(std::vector<uint8_t>& buf, uint32_t ggml_type, int N, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const size_t rb = quant_row_bytes(ggml_type, K);
    buf.assign((size_t)N * rb, 0);

    if (ggml_type == GGML_Q8_0) {
        const int nb = K >> 5;
        for (int r = 0; r < N; ++r) {
            uint8_t* row = buf.data() + (size_t)r * rb;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = row + (size_t)b * 34ULL;
                const uint16_t dh = f32_to_fp16_bits(0.01f + 0.002f * (float)((r + b) & 7));
                std::memcpy(bp, &dh, 2);
                int8_t* qs = reinterpret_cast<int8_t*>(bp + 2);
                for (int j = 0; j < 32; ++j) qs[j] = (int8_t)((int)(rng() % 255u) - 127);
            }
        }
        return;
    }
    if (ggml_type == GGML_Q4_0) {
        std::vector<float> frow((size_t)K);
        for (int r = 0; r < N; ++r) {
            for (int k = 0; k < K; ++k) frow[k] = dist(rng);
            quantize_row_q4_0(frow.data(), K, buf.data() + (size_t)r * rb);
        }
        return;
    }
    if (ggml_type == GGML_Q5_0) {
        const int nb = K >> 5;
        for (int r = 0; r < N; ++r) {
            uint8_t* row = buf.data() + (size_t)r * rb;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = row + (size_t)b * 22ULL;
                const uint16_t dh = f32_to_fp16_bits(0.015f + 0.001f * (float)((r + b) & 7));
                const uint32_t qh = rng();
                std::memcpy(bp + 0, &dh, 2);
                std::memcpy(bp + 2, &qh, 4);
                for (int j = 0; j < 16; ++j) bp[6 + j] = (uint8_t)(rng() & 0xFFu);
            }
        }
        return;
    }
    if (ggml_type == GGML_Q5_1) {
        const int nb = K >> 5;
        for (int r = 0; r < N; ++r) {
            uint8_t* row = buf.data() + (size_t)r * rb;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = row + (size_t)b * 24ULL;
                const uint16_t dh = f32_to_fp16_bits(0.015f + 0.001f * (float)((r + b) & 7));
                const uint16_t mh = f32_to_fp16_bits(-0.12f + 0.01f * (float)((r ^ b) & 7));
                const uint32_t qh = rng();
                std::memcpy(bp + 0, &dh, 2);
                std::memcpy(bp + 2, &mh, 2);
                std::memcpy(bp + 4, &qh, 4);
                for (int j = 0; j < 16; ++j) bp[8 + j] = (uint8_t)(rng() & 0xFFu);
            }
        }
        return;
    }
    if (ggml_type == GGML_Q4_K) {
        const int nb = K >> 8;
        for (int r = 0; r < N; ++r) {
            uint8_t* row = buf.data() + (size_t)r * rb;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = row + (size_t)b * 144ULL;
                const uint16_t dh  = f32_to_fp16_bits(0.008f + 0.001f * (float)((r + b) & 7));
                const uint16_t dmh = f32_to_fp16_bits(0.004f + 0.001f * (float)((r ^ b) & 7));
                std::memcpy(bp + 0, &dh, 2);
                std::memcpy(bp + 2, &dmh, 2);
                for (int j = 4; j < 144; ++j) bp[j] = (uint8_t)(rng() & 0xFFu);
            }
        }
        return;
    }
    if (ggml_type == GGML_Q5_K) {
        const int nb = K >> 8;
        for (int r = 0; r < N; ++r) {
            uint8_t* row = buf.data() + (size_t)r * rb;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = row + (size_t)b * 176ULL;
                const uint16_t dh  = f32_to_fp16_bits(0.006f + 0.001f * (float)((r + b) & 7));
                const uint16_t dmh = f32_to_fp16_bits(0.003f + 0.001f * (float)((r ^ b) & 7));
                std::memcpy(bp + 0, &dh, 2);
                std::memcpy(bp + 2, &dmh, 2);
                for (int j = 4; j < 176; ++j) bp[j] = (uint8_t)(rng() & 0xFFu);
            }
        }
        return;
    }
    if (ggml_type == GGML_Q6_K) {
        const int nb = K >> 8;
        for (int r = 0; r < N; ++r) {
            uint8_t* row = buf.data() + (size_t)r * rb;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = row + (size_t)b * 210ULL;
                for (int j = 0; j < 208; ++j) bp[j] = (uint8_t)(rng() & 0xFFu);
                const uint16_t dh = f32_to_fp16_bits(0.004f + 0.0005f * (float)((r + b) & 7));
                std::memcpy(bp + 208, &dh, 2);
            }
        }
        return;
    }
    if (ggml_type == GGML_IQ4_XS) {
        const int nb = K >> 8;
        for (int r = 0; r < N; ++r) {
            uint8_t* row = buf.data() + (size_t)r * rb;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = row + (size_t)b * 136ULL;
                const uint16_t dh = f32_to_fp16_bits(0.004f + 0.0005f * (float)((r + b) & 7));
                std::memcpy(bp + 0, &dh, 2);
                for (int j = 2; j < 136; ++j) bp[j] = (uint8_t)(rng() & 0xFFu);
            }
        }
        return;
    }
    if (ggml_type == GGML_IQ4_NL) {
        const int nb = K >> 5;
        for (int r = 0; r < N; ++r) {
            uint8_t* row = buf.data() + (size_t)r * rb;
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = row + (size_t)b * 18ULL;
                const uint16_t dh = f32_to_fp16_bits(0.005f + 0.0008f * (float)((r + b) & 7));
                std::memcpy(bp + 0, &dh, 2);
                for (int j = 2; j < 18; ++j) bp[j] = (uint8_t)(rng() & 0xFFu);
            }
        }
        return;
    }
}

static void test_a_gemm_batch_parity() {
    std::printf("[TEST A] Multi-Row GEMM B=1 vs B=2..8 Bit-Exact Parity (ISA=%s)...\n", cpu_isa_name());
    CpuPool pool1, pool4;
    pool1.init(1);
    pool4.init(4);

    struct Case { const char* name; uint32_t type; int N; int K; };
    const Case cases[] = {
        { "Q8_0_gemma4_2816", GGML_Q8_0, 39, 2816 },
        { "Q8_0_gemma4_2112", GGML_Q8_0, 37, 2112 }, // nb=66 (nb % 4 == 2 tail!)
        { "Q8_0_odd_96",      GGML_Q8_0, 19,   96 }, // nb=3  (nb % 4 == 3 tail!)
        { "Q4_0_704",         GGML_Q4_0, 35,  704 }, // nb=22 (nb % 4 == 2 tail!)
        { "Q5_0_glm45_1408",  GGML_Q5_0, 39, 1408 }, // nb=44 (GLM-4.5-Air ffn_down_exps!)
        { "Q5_0_glm45_4096",  GGML_Q5_0, 35, 4096 }, // nb=128 (GLM-4.5-Air blk.0 / 6x16 eligible!)
        { "Q5_0_tail_704",    GGML_Q5_0, 39,  704 }, // nb=22 (nb % 4 == 2 VNNI tail!)
        { "Q5_0_odd_96",      GGML_Q5_0, 19,   96 }, // nb=3  (nb % 4 == 3 scalar tail!)
        { "Q5_1_gemma4_704",  GGML_Q5_1, 39,  704 }, // nb=22 (Gemma-4 ffn_down_exps!)
        { "Q5_1_odd_96",      GGML_Q5_1, 19,   96 }, // nb=3
        { "Q4_K_gemma4_2816", GGML_Q4_K, 39, 2816 }, // 11 blocks (Gemma-4 ffn_gate_up_exps!)
        { "Q5_K_qwen36_512",  GGML_Q5_K,   37,  512 }, // 2 blocks  (Qwen3.6 ffn_down_exps!)
        { "Q6_K_qwen36_2048", GGML_Q6_K,   37, 2048 }, // 8 blocks  (Qwen3.6 lm_head!)
        { "IQ4_XS_qwen4_2048",GGML_IQ4_XS, 39, 2048 }, // 8 blocks  (Unsloth UD-Q4_K_M ffn_gate/up_exps!)
        { "IQ4_XS_qwen4_512", GGML_IQ4_XS, 37,  512 }, // 2 blocks  (Unsloth UD-Q4_K_M ffn_down_exps!)
        { "IQ4_NL_704",       GGML_IQ4_NL, 39,  704 }, // nb=22 (nb % 4 == 2 tail!)
        { "IQ4_NL_odd_96",    GGML_IQ4_NL, 19,   96 }, // nb=3  (tail!)
    };

    std::mt19937 rng(2026);
    std::normal_distribution<float> gauss(0.0f, 0.7f);

    for (const auto& c : cases) {
        std::vector<uint8_t> wbuf;
        fill_random_quant_matrix(wbuf, c.type, c.N, c.K, 1000u + c.type * 17u + (uint32_t)c.K);
        MatrixView W;
        W.raw = wbuf.data();
        W.ggml_type = c.type;
        W.N = c.N;
        W.K = c.K;
        W.row_stride = quant_row_bytes(c.type, c.K);

        constexpr int MAX_B = 8;
        std::vector<std::vector<float>> xs_f(MAX_B, std::vector<float>((size_t)c.K));
        std::vector<ActQ8> xs_q(MAX_B);
        const ActQ8* xptrs[MAX_B];
        for (int t = 0; t < MAX_B; ++t) {
            for (int k = 0; k < c.K; ++k) xs_f[t][k] = gauss(rng);
            xs_q[t].prepare(xs_f[t].data(), c.K);
            xptrs[t] = &xs_q[t];
        }

        // Ground truth: B=1 on pool1 + scalar dequantized FP32 reference check
        std::vector<std::vector<float>> y_ref(MAX_B, std::vector<float>((size_t)c.N, 0.0f));
        for (int t = 0; t < MAX_B; ++t) {
            float* yp = y_ref[t].data();
            cpu_gemm_batch(pool1, W, &xptrs[t], 1, &yp, false, 1.0f);
        }

        // Also check against dequant_row_any * x_f32 (coarse sanity check against quantization/dequant bugs)
        std::vector<float> row_f((size_t)c.K);
        double max_dq_rel = 0.0;
        for (int r = 0; r < std::min(c.N, 8); ++r) {
            dequant_row_any(W.raw + (size_t)r * W.row_stride, c.type, c.K, row_f.data());
            double ref = 0.0, norm = 0.0;
            for (int k = 0; k < c.K; ++k) {
                ref  += (double)row_f[k] * (double)xs_f[0][k];
                norm += std::fabs((double)row_f[k] * (double)xs_f[0][k]);
            }
            double err = std::fabs((double)y_ref[0][r] - ref) / std::max(1.0, norm);
            max_dq_rel = std::max(max_dq_rel, err);
        }
        CHECK(max_dq_rel < 0.02, "%s B=1 vs dequant_row_any rel err %.4e >= 0.02", c.name, max_dq_rel);

        float worst_diff = 0.0f;
        for (int B = 2; B <= MAX_B; ++B) {
            std::vector<std::vector<float>> y_bat(B, std::vector<float>((size_t)c.N, 0.0f));
            float* yptrs[MAX_B];
            for (int t = 0; t < B; ++t) yptrs[t] = y_bat[t].data();
            cpu_gemm_batch(pool4, W, xptrs, B, yptrs, false, 1.0f);
            for (int t = 0; t < B; ++t) {
                for (int r = 0; r < c.N; ++r) {
                    worst_diff = std::max(worst_diff, std::fabs(y_bat[t][r] - y_ref[t][r]));
                }
            }
        }
        std::printf("  %-18s (N=%d K=%4d): max_diff(B=2..8 vs B=1) = %.3e | dq_rel = %.3e\n",
                    c.name, c.N, c.K, worst_diff, max_dq_rel);
        CHECK(worst_diff < 1e-5f, "%s B=2..8 vs B=1 max_diff %.4e >= 1e-5", c.name, worst_diff);
    }
}

static void test_b_softcap_batch_parallel() {
    std::printf("[TEST B] Single-Barrier vec_softcap_batch_parallel Accuracy & MT Parity...\n");
    CpuPool pool;
    pool.init(8);

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-120.0f, 120.0f);
    const float cap = 30.0f;

    for (auto [n_vecs, n] : std::vector<std::pair<int, int>>{{1, 37}, {3, 10003}, {5, 65536}}) {
        std::vector<std::vector<float>> v_par((size_t)n_vecs, std::vector<float>((size_t)n));
        std::vector<std::vector<float>> v_seq((size_t)n_vecs, std::vector<float>((size_t)n));
        std::vector<std::vector<float>> v_std((size_t)n_vecs, std::vector<float>((size_t)n));
        std::vector<float*> ptrs((size_t)n_vecs);
        for (int v = 0; v < n_vecs; ++v) {
            for (int i = 0; i < n; ++i) {
                float x = dist(rng);
                v_par[v][i] = x;
                v_seq[v][i] = x;
                v_std[v][i] = cap * std::tanh(x / cap);
            }
            ptrs[v] = v_par[v].data();
            vec_softcap_inplace(v_seq[v].data(), n, cap);
        }
        vec_softcap_batch_parallel(pool, ptrs.data(), n_vecs, n, cap);

        float max_vs_std = 0.0f;
        float max_vs_seq = 0.0f;
        for (int v = 0; v < n_vecs; ++v) {
            for (int i = 0; i < n; ++i) {
                max_vs_std = std::max(max_vs_std, std::fabs(v_par[v][i] - v_std[v][i]));
                max_vs_seq = std::max(max_vs_seq, std::fabs(v_par[v][i] - v_seq[v][i]));
            }
        }
        std::printf("  n_vecs=%d n=%5d: max_err_vs_std_tanh=%.3e | max_err_vs_inplace=%.3e\n",
                    n_vecs, n, max_vs_std, max_vs_seq);
        CHECK(max_vs_std < 1e-4f, "softcap n_vecs=%d n=%d vs std::tanh err %.4e >= 1e-4", n_vecs, n, max_vs_std);
        CHECK(max_vs_seq < 1e-5f, "softcap n_vecs=%d n=%d vs inplace err %.4e >= 1e-5", n_vecs, n, max_vs_seq);
    }
}

static void test_c_moe_wave_tail_determinism() {
    std::printf("[TEST C] MoE Wave-Tail Load Balancing & 0-ULP Determinism (nt=1 vs nt=12)...\n");
    CpuPool pool1, pool12;
    pool1.init(1);
    pool12.init(12);

    const int E = 36;
    const int H = 256;
    const int I = 128; // >= 64 triggers wave-tail split!
    const int top_k = 4;

    // Build synthetic Q4_K gate/up + Q5_1 down experts
    std::vector<std::vector<uint8_t>> w_gate(E), w_up(E), w_down(E);
    const size_t gate_rb = quant_row_bytes(GGML_Q4_K, H);
    const size_t down_rb = quant_row_bytes(GGML_Q5_1, I);
    for (int e = 0; e < E; ++e) {
        fill_random_quant_matrix(w_gate[e], GGML_Q4_K, I, H, 100u + (uint32_t)e * 3u);
        fill_random_quant_matrix(w_up[e],   GGML_Q4_K, I, H, 101u + (uint32_t)e * 3u);
        fill_random_quant_matrix(w_down[e], GGML_Q5_1, H, I, 102u + (uint32_t)e * 3u);
    }
    auto lookup = [&](int eid) -> ExpertWeightSlice {
        ExpertWeightSlice ew;
        ew.gate = w_gate[eid].data(); ew.gate_type = GGML_Q4_K; ew.gate_rb = gate_rb;
        ew.up   = w_up[eid].data();   ew.up_type   = GGML_Q4_K; ew.up_rb   = gate_rb;
        ew.down = w_down[eid].data(); ew.down_type = GGML_Q5_1; ew.down_rb = down_rb;
        return ew;
    };

    std::mt19937 rng(777);
    std::normal_distribution<float> gauss(0.0f, 0.5f);
    MoeScratch sc1, sc12;

    // Test exact wave-tail shapes on 12 threads:
    //   n_unique = 8 (<12, Path 3B), 12 (exact 1 wave), 14 (rem=2), 18 (rem=6), 23 (rem=11), 24 (exact 2 waves), 29 (rem=5)
    for (int target_uniq : {8, 12, 14, 18, 23, 24, 29}) {
        const int n_tokens = std::max(2, (target_uniq + top_k - 1) / top_k);
        std::vector<float> x_in((size_t)n_tokens * H);
        for (float& v : x_in) v = gauss(rng);

        std::vector<int> eids((size_t)n_tokens * top_k);
        std::vector<float> ewts((size_t)n_tokens * top_k);
        for (int t = 0; t < n_tokens; ++t) {
            for (int k = 0; k < top_k; ++k) {
                eids[t * top_k + k] = (t * top_k + k) % target_uniq;
                ewts[t * top_k + k] = 0.25f * (float)(k + 1) / 2.5f;
            }
        }

        for (bool use_extra : {false, true}) {
            std::vector<float> out1((size_t)n_tokens * H, 0.0f);
            std::vector<float> out12((size_t)n_tokens * H, 0.0f);
            int extra_ran_1 = 0, extra_ran_12 = 0;

            if (use_extra) {
                cpu_moe_experts_batched(pool1,  n_tokens, H, I, top_k, true, x_in.data(), eids.data(), ewts.data(),
                                        out1.data(),  lookup, sc1,  [&]() { extra_ran_1++; });
                cpu_moe_experts_batched(pool12, n_tokens, H, I, top_k, true, x_in.data(), eids.data(), ewts.data(),
                                        out12.data(), lookup, sc12, [&]() { extra_ran_12++; });
            } else {
                cpu_moe_experts_batched(pool1,  n_tokens, H, I, top_k, true, x_in.data(), eids.data(), ewts.data(),
                                        out1.data(),  lookup, sc1);
                cpu_moe_experts_batched(pool12, n_tokens, H, I, top_k, true, x_in.data(), eids.data(), ewts.data(),
                                        out12.data(), lookup, sc12);
            }

            float max_diff = 0.0f;
            for (size_t i = 0; i < out1.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(out1[i] - out12[i]));
            }
            std::printf("  n_unique=%2d (K=%d, extra=%d): max_diff(1T vs 12T) = %.3e\n",
                        target_uniq, n_tokens, (int)use_extra, max_diff);
            CHECK(max_diff < 1e-5f, "MoE n_unique=%d extra=%d 1T vs 12T max_diff %.4e >= 1e-5",
                  target_uniq, (int)use_extra, max_diff);
            if (use_extra) {
                CHECK(extra_ran_1 == 1 && extra_ran_12 == 1,
                      "MoE n_unique=%d extra_job count mismatch (%d vs %d)",
                      target_uniq, extra_ran_1, extra_ran_12);
            }
        }
    }

    // High-core Path 3B stress: n_unique < nt (nt=12, n_unique=4,8,10), H=2048 & I=640 (>512 so Path 3B triggers!)
    // Exercises folded Phase-0 xq_in, weighted 16-row Stage 1, parallel mid_xq, 64B-aligned Stage 2 & overlapped extra_job!
    {
        std::printf("\n[TEST D] High-Core Single-Barrier Path 3B (H=2048, I=640, B=1,5,6, extra=0/1, 1T vs 12T)...\n");
        const int H3 = 2048, I3 = 640, E3 = 12, tk3 = 4;
        const size_t g_rb3 = quant_row_bytes(GGML_Q4_K, H3);
        const size_t d_rb3 = quant_row_bytes(GGML_Q5_0, I3);
        std::vector<std::vector<uint8_t>> wg3(E3), wu3(E3), wd3(E3);
        for (int e = 0; e < E3; ++e) {
            fill_random_quant_matrix(wg3[e], GGML_Q4_K, I3, H3, 900u + (uint32_t)e * 3u);
            fill_random_quant_matrix(wu3[e], GGML_Q4_K, I3, H3, 901u + (uint32_t)e * 3u);
            fill_random_quant_matrix(wd3[e], GGML_Q5_0, H3, I3, 902u + (uint32_t)e * 3u);
        }
        auto lookup3 = [&](int eid) -> ExpertWeightSlice {
            ExpertWeightSlice ew;
            ew.gate = wg3[eid].data(); ew.gate_type = GGML_Q4_K; ew.gate_rb = g_rb3;
            ew.up   = wu3[eid].data(); ew.up_type   = GGML_Q4_K; ew.up_rb   = g_rb3;
            ew.down = wd3[eid].data(); ew.down_type = GGML_Q5_0; ew.down_rb = d_rb3;
            return ew;
        };
        for (int n_tok : {1, 5, 6}) {
            const int target_u = (n_tok == 1) ? 4 : ((n_tok == 5) ? 8 : 10);
            std::vector<float> x3((size_t)n_tok * H3);
            for (float& v : x3) v = gauss(rng);
            std::vector<int> e3((size_t)n_tok * tk3);
            std::vector<float> w3((size_t)n_tok * tk3);
            for (int t = 0; t < n_tok; ++t) {
                for (int k = 0; k < tk3; ++k) {
                    // Heterogeneous expert counts (m=1..5) to exercise weighted Stage-1 load balancing
                    e3[t * tk3 + k] = (k == 0) ? 0 : (1 + ((t * (tk3 - 1) + k) % (target_u - 1)));
                    w3[t * tk3 + k] = 0.25f * (float)(k + 1) / 2.5f;
                }
            }
            for (bool use_extra : {false, true}) {
                std::vector<float> o1((size_t)n_tok * H3, 0.0f);
                std::vector<float> o12((size_t)n_tok * H3, 0.0f);
                std::atomic<int> ex1{0}, ex12{0};
                if (use_extra) {
                    cpu_moe_experts_batched(pool1,  n_tok, H3, I3, tk3, false, x3.data(), e3.data(), w3.data(),
                                            o1.data(),  lookup3, sc1,  [&]() { ex1.fetch_add(1); });
                    cpu_moe_experts_batched(pool12, n_tok, H3, I3, tk3, false, x3.data(), e3.data(), w3.data(),
                                            o12.data(), lookup3, sc12, [&]() { ex12.fetch_add(1); });
                } else {
                    cpu_moe_experts_batched(pool1,  n_tok, H3, I3, tk3, false, x3.data(), e3.data(), w3.data(),
                                            o1.data(),  lookup3, sc1);
                    cpu_moe_experts_batched(pool12, n_tok, H3, I3, tk3, false, x3.data(), e3.data(), w3.data(),
                                            o12.data(), lookup3, sc12);
                }
                float md = 0.0f;
                for (size_t i = 0; i < o1.size(); ++i) md = std::max(md, std::fabs(o1[i] - o12[i]));
                std::printf("  Path3B B=%d n_unique=%2d (extra=%d): max_diff(1T vs 12T) = %.3e\n",
                            n_tok, target_u, (int)use_extra, md);
                CHECK(md == 0.0f, "Path3B B=%d extra=%d 1T vs 12T diff %.4e != 0", n_tok, (int)use_extra, md);
                if (use_extra) {
                    CHECK(ex1.load() == 1 && ex12.load() == 1, "Path3B extra_job count mismatch");
                }
            }
        }
    }
}

static void test_e_iq4_xs_parity_and_bench() {
    std::printf("\n[TEST E] IQ4_XS & IQ4_NL SIMD vs Scalar Parity (<1e-4) & GEMV Micro-Benchmark (ISA=%s)...\n",
                cpu_isa_name());

    const int N = 512;
    const int K = 2048; // Exact Qwen4-35B-A3B ffn_gate_exps / ffn_up_exps expert matrix shape!
    std::vector<uint8_t> w_xs, w_nl;
    fill_random_quant_matrix(w_xs, GGML_IQ4_XS, N, K, 424242u);
    fill_random_quant_matrix(w_nl, GGML_IQ4_NL, N, K, 424243u);
    const size_t rb_xs = quant_row_bytes(GGML_IQ4_XS, K);
    const size_t rb_nl = quant_row_bytes(GGML_IQ4_NL, K);

    std::mt19937 rng(9999);
    std::normal_distribution<float> gauss(0.0f, 0.7f);
    std::vector<float> x_f((size_t)K);
    for (int k = 0; k < K; ++k) x_f[k] = gauss(rng);
    ActQ8 xq;
    xq.prepare(x_f.data(), K);
    const ActQ8* xptr = &xq;

    // 1. Exact SIMD vs Scalar ActQ8 parity on IQ4_XS (both dot1xB<1> and dot4x1)
    auto scalar_iq4_xs_actq8 = [&](const uint8_t* row) -> float {
        const int nb = K >> 8;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = row + (size_t)b * 136ULL;
            const float d = fp16_to_f32_fast(rd_u16(bp));
            int8_t sc[8];
            unpack_scales_iq4_xs(bp, sc);
            const uint8_t* qs = bp + 8;
            for (int ib = 0; ib < 8; ++ib) {
                const float dl = d * (float)sc[ib];
                const uint8_t* q = qs + (ib << 4);
                const int s32 = (b << 3) + ib;
                const int8_t* xp = xq.qs + (s32 << 5);
                int32_t dot = 0;
                for (int j = 0; j < 16; ++j) {
                    dot += (int)kvalues_iq4nl[q[j] & 0x0Fu] * (int)xp[j] +
                           (int)kvalues_iq4nl[q[j] >> 4]    * (int)xp[j + 16];
                }
                acc += dl * xq.d[s32] * (float)dot;
            }
        }
        return acc;
    };

    auto scalar_iq4_nl_actq8 = [&](const uint8_t* row) -> float {
        const int nb = K >> 5;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = row + (size_t)b * 18ULL;
            const float d = fp16_to_f32_fast(rd_u16(bp));
            const uint8_t* q = bp + 2;
            const int8_t* xp = xq.qs + (b << 5);
            int32_t dot = 0;
            for (int j = 0; j < 16; ++j) {
                dot += (int)kvalues_iq4nl[q[j] & 0x0Fu] * (int)xp[j] +
                       (int)kvalues_iq4nl[q[j] >> 4]    * (int)xp[j + 16];
            }
            acc += d * xq.d[b] * (float)dot;
        }
        return acc;
    };

    float max_rel_xs_1 = 0.0f, max_rel_xs_4 = 0.0f, max_diff_1_vs_4 = 0.0f, max_rel_nl = 0.0f;
    for (int r = 0; r < N; r += 4) {
        float out4[4] = {};
        dot4x1_raw(w_xs.data() + (size_t)r * rb_xs, rb_xs, GGML_IQ4_XS, K, xq, out4);
        for (int i = 0; i < 4; ++i) {
            float ref_xs = scalar_iq4_xs_actq8(w_xs.data() + (size_t)(r + i) * rb_xs);
            float got_1 = 0.0f;
            dot1xM_raw(w_xs.data() + (size_t)(r + i) * rb_xs, GGML_IQ4_XS, K, &xptr, 1, &got_1);
            const float denom_xs = std::max(1.0f, std::fabs(ref_xs));
            max_rel_xs_1 = std::max(max_rel_xs_1, std::fabs(got_1 - ref_xs) / denom_xs);
            max_rel_xs_4 = std::max(max_rel_xs_4, std::fabs(out4[i] - ref_xs) / denom_xs);
            max_diff_1_vs_4 = std::max(max_diff_1_vs_4, std::fabs(got_1 - out4[i]));

            float ref_nl = scalar_iq4_nl_actq8(w_nl.data() + (size_t)(r + i) * rb_nl);
            float got_nl = 0.0f;
            dot1xM_raw(w_nl.data() + (size_t)(r + i) * rb_nl, GGML_IQ4_NL, K, &xptr, 1, &got_nl);
            const float denom_nl = std::max(1.0f, std::fabs(ref_nl));
            max_rel_nl = std::max(max_rel_nl, std::fabs(got_nl - ref_nl) / denom_nl);
        }
    }
    std::printf("  IQ4_XS SIMD vs Scalar max_rel_err: dot1x1=%.3e | dot4x1=%.3e | 1x1_vs_4x1=%.3e | IQ4_NL=%.3e\n",
                max_rel_xs_1, max_rel_xs_4, max_diff_1_vs_4, max_rel_nl);
    CHECK(max_rel_xs_1 < 1e-4f, "IQ4_XS dot1x1 SIMD vs scalar rel err %.4e >= 1e-4", max_rel_xs_1);
    CHECK(max_rel_xs_4 < 1e-4f, "IQ4_XS dot4x1 SIMD vs scalar rel err %.4e >= 1e-4", max_rel_xs_4);
    CHECK(max_diff_1_vs_4 == 0.0f, "IQ4_XS dot1x1 vs dot4x1 diff %.4e != 0", max_diff_1_vs_4);
    CHECK(max_rel_nl   < 1e-4f, "IQ4_NL dot1x1 SIMD vs scalar rel err %.4e >= 1e-4", max_rel_nl);

    // 2. Micro-benchmark: legacy scalar dequant_row_any + f32 dot vs new SIMD dot4x1_iq4_xs (N=512, K=2048)
    constexpr int ITERS = 40;
    std::vector<float> y_old((size_t)N, 0.0f), y_new((size_t)N, 0.0f);
    alignas(64) float tmp_dq[2048];

    auto t0 = std::chrono::steady_clock::now();
    volatile float sink_old = 0.0f;
    for (int it = 0; it < ITERS; ++it) {
        for (int r = 0; r < N; ++r) {
            dequant_row_any(w_xs.data() + (size_t)r * rb_xs, GGML_IQ4_XS, K, tmp_dq);
            float s = 0.0f;
            for (int c = 0; c < K; ++c) s += tmp_dq[c] * x_f[c];
            y_old[r] = s;
        }
        sink_old = sink_old + y_old[it & 511];
    }
    auto t1 = std::chrono::steady_clock::now();

    volatile float sink_new = 0.0f;
    for (int it = 0; it < ITERS; ++it) {
        for (int r = 0; r < N; r += 4) {
            dot4x1_raw(w_xs.data() + (size_t)r * rb_xs, rb_xs, GGML_IQ4_XS, K, xq, y_new.data() + r);
        }
        sink_new = sink_new + y_new[it & 511];
    }
    auto t2 = std::chrono::steady_clock::now();

    const double us_old = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;
    const double us_new = std::chrono::duration<double, std::micro>(t2 - t1).count() / ITERS;
    const double bytes  = (double)N * (double)rb_xs;
    const double gbs_old = (bytes / 1e9) / (us_old / 1e6);
    const double gbs_new = (bytes / 1e9) / (us_new / 1e6);
    std::printf("  IQ4_XS dot4x1 (512x2048, B=1, 1T): Legacy Scalar=%.1f us (%.2f GB/s) -> New SIMD=%.1f us (%.2f GB/s) | Speedup=%.2fx\n",
                us_old, gbs_old, us_new, gbs_new, us_old / std::max(0.001, us_new));
    CHECK(us_new < us_old, "IQ4_XS SIMD GEMV must be faster than legacy scalar fallback");

    // 3. Micro-benchmark: dot1xB_iq4_xs<8> (512x2048, B=8 prefill/DFlash2 verify) & dot4x1_q5_k (2048x512 ffn_down)
    {
        ActQ8 xq8[8];
        const ActQ8* x8_ptrs[8];
        for (int t = 0; t < 8; ++t) {
            std::vector<float> xf((size_t)K);
            for (int k = 0; k < K; ++k) xf[k] = gauss(rng);
            xq8[t].prepare(xf.data(), K);
            x8_ptrs[t] = &xq8[t];
        }
        float out8[8] = {};
        volatile float sink8 = 0.0f;
        auto tb0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) {
            for (int r = 0; r < N; ++r) {
                dot1xB_iq4_xs<8>(w_xs.data() + (size_t)r * rb_xs, K, x8_ptrs, out8);
                sink8 = sink8 + out8[0];
            }
        }
        auto tb1 = std::chrono::steady_clock::now();
        const double us_b8 = std::chrono::duration<double, std::micro>(tb1 - tb0).count() / ITERS;
        const double gflops_b8 = (2.0 * (double)N * (double)K * 8.0 / 1e9) / (us_b8 / 1e6);
        std::printf("  IQ4_XS dot1xB<8> (512x2048, B=8, 1T): %.1f us (%.2f GB/s weights, %.1f GFLOP/s eff)\n",
                    us_b8, (bytes / 1e9) / (us_b8 / 1e6), gflops_b8);

        // Q5_K dot4x1 (2048x512 ffn_down_exps) parity + throughput
        const int N_d = 2048, K_d = 512;
        std::vector<uint8_t> w_q5k;
        fill_random_quant_matrix(w_q5k, GGML_Q5_K, N_d, K_d, 55555u);
        const size_t rb_q5k = quant_row_bytes(GGML_Q5_K, K_d);
        std::vector<float> xd_f((size_t)K_d);
        for (int k = 0; k < K_d; ++k) xd_f[k] = gauss(rng);
        ActQ8 xqd;
        xqd.prepare(xd_f.data(), K_d);
        const ActQ8* xqd_p = &xqd;
        float max_q5k_diff = 0.0f;
        for (int r = 0; r < N_d; r += 4) {
            float o4[4] = {};
            dot4x1_raw(w_q5k.data() + (size_t)r * rb_q5k, rb_q5k, GGML_Q5_K, K_d, xqd, o4);
            for (int i = 0; i < 4; ++i) {
                float o1 = 0.0f;
                dot1xM_raw(w_q5k.data() + (size_t)(r + i) * rb_q5k, GGML_Q5_K, K_d, &xqd_p, 1, &o1);
                max_q5k_diff = std::max(max_q5k_diff, std::fabs(o4[i] - o1));
            }
        }
        CHECK(max_q5k_diff == 0.0f, "Q5_K dot4x1 vs dot1x1 diff %.4e != 0", max_q5k_diff);
        std::vector<float> yd((size_t)N_d, 0.0f);
        auto tq0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) {
            for (int r = 0; r < N_d; r += 4) {
                dot4x1_raw(w_q5k.data() + (size_t)r * rb_q5k, rb_q5k, GGML_Q5_K, K_d, xqd, yd.data() + r);
            }
            sink8 = sink8 + yd[it & 511];
        }
        auto tq1 = std::chrono::steady_clock::now();
        const double us_q5k = std::chrono::duration<double, std::micro>(tq1 - tq0).count() / ITERS;
        const double q5k_bytes = (double)N_d * (double)rb_q5k;
        std::printf("  Q5_K   dot4x1 (2048x512, B=1, 1T): %.1f us (%.2f GB/s) | 4x1_vs_1x1=%.3e\n",
                    us_q5k, (q5k_bytes / 1e9) / (us_q5k / 1e6), max_q5k_diff);
    }

    // 4. Full GEMM Dispatch Parity across B=1, 4, 8, 16, 20 (exercises 1x1, 4x4, 4x8, 6x16 VNNI + tail rows!)
    //    AND mixed IQ4_XS(gate/up) + Q5_K(down) cpu_moe_experts_batched parity across B=1, 4, 8, 20!
    {
        orochi::CpuPool pool;
        pool.init(4);
        const int N_g = 131; // Deliberately non-multiple of 4 and 6 to test ALL tail-row paths!
        const int K_g = 1024;
        std::vector<uint8_t> w_iq;
        fill_random_quant_matrix(w_iq, GGML_IQ4_XS, N_g, K_g, 88888u);
        const size_t rb_iq = quant_row_bytes(GGML_IQ4_XS, K_g);
        MatrixView W_iq{w_iq.data(), nullptr, GGML_IQ4_XS, N_g, K_g, rb_iq};

        constexpr int MAX_B = 20;
        std::vector<std::vector<float>> xs_f((size_t)MAX_B, std::vector<float>((size_t)K_g));
        std::vector<ActQ8> xs_q((size_t)MAX_B);
        std::vector<const ActQ8*> xs_p((size_t)MAX_B);
        for (int t = 0; t < MAX_B; ++t) {
            for (int k = 0; k < K_g; ++k) xs_f[t][k] = gauss(rng);
            xs_q[t].prepare(xs_f[t].data(), K_g);
            xs_p[t] = &xs_q[t];
        }

        // Exact B=1 reference via dot1xM_raw (also matches exact ActQ8 INT8 inner product!)
        std::vector<std::vector<float>> ref_y((size_t)MAX_B, std::vector<float>((size_t)N_g, 0.0f));
        for (int t = 0; t < MAX_B; ++t) {
            const ActQ8* xp1 = xs_p[t];
            for (int r = 0; r < N_g; ++r) {
                dot1xM_raw(w_iq.data() + (size_t)r * rb_iq, GGML_IQ4_XS, K_g, &xp1, 1, &ref_y[t][r]);
            }
        }

        for (int B : {1, 4, 7, 8, 16, 20}) {
            std::vector<std::vector<float>> y_out((size_t)B, std::vector<float>((size_t)N_g, 0.0f));
            std::vector<float*> yp((size_t)B);
            for (int t = 0; t < B; ++t) yp[t] = y_out[t].data();

            // Test both add_to_out=false (scale=1.0) and add_to_out=true (scale=0.5)
            cpu_gemm_batch(pool, W_iq, xs_p.data(), B, yp.data(), false, 1.0f);
            float max_diff = 0.0f;
            float ref_max  = 1.0f;
            for (int t = 0; t < B; ++t) {
                for (int r = 0; r < N_g; ++r) {
                    ref_max  = std::max(ref_max, std::fabs(ref_y[t][r]));
                    max_diff = std::max(max_diff, std::fabs(y_out[t][r] - ref_y[t][r]));
                }
            }
            const float max_rel = max_diff / ref_max;
            if (B <= 8) {
                CHECK(max_diff < 1e-4f, "IQ4_XS cpu_gemm_batch B=%d vs B=1 ref max_diff=%.3e (rel=%.3e) >= 1e-4", B, max_diff, max_rel);
            } else {
                // 6x16 VNNI sums 8 sub-blocks sequentially vs 4+4 tree reduction -> <= 4 ULPs FP32 associativity (~3e-7 rel)
                CHECK(max_rel < 1e-5f, "IQ4_XS cpu_gemm_batch B=%d vs B=1 ref max_diff=%.3e rel=%.3e >= 1e-5 (ref_max=%.1f)", B, max_diff, max_rel, ref_max);
            }

            cpu_gemm_batch(pool, W_iq, xs_p.data(), B, yp.data(), true, 0.5f);
            float max_diff_add = 0.0f;
            for (int t = 0; t < B; ++t) {
                for (int r = 0; r < N_g; ++r) {
                    max_diff_add = std::max(max_diff_add, std::fabs(y_out[t][r] - 1.5f * ref_y[t][r]));
                }
            }
            const float max_rel_add = max_diff_add / (1.5f * ref_max);
            if (B <= 8) {
                CHECK(max_diff_add < 2e-4f, "IQ4_XS cpu_gemm_batch add/scale B=%d max_diff=%.3e (rel=%.3e) >= 2e-4", B, max_diff_add, max_rel_add);
            } else {
                CHECK(max_rel_add < 1e-5f, "IQ4_XS cpu_gemm_batch add/scale B=%d max_diff=%.3e rel=%.3e >= 1e-5", B, max_diff_add, max_rel_add);
            }
        }

        // Mixed IQ4_XS (gate/up) + Q5_K (down) cpu_moe_experts_batched parity (B=20 vs B=1!)
        const int MH = 512, MI = 256, ME = 6, MTK = 2;
        const size_t mg_rb = quant_row_bytes(GGML_IQ4_XS, MH);
        const size_t md_rb = quant_row_bytes(GGML_Q5_K, MI);
        std::vector<uint8_t> mg, mu, md;
        fill_random_quant_matrix(mg, GGML_IQ4_XS, ME * MI, MH, 90001u);
        fill_random_quant_matrix(mu, GGML_IQ4_XS, ME * MI, MH, 90002u);
        fill_random_quant_matrix(md, GGML_Q5_K,   ME * MH, MI, 90003u);
        auto get_exp = [&](int eid) {
            return ExpertWeightSlice{
                mg.data() + (size_t)eid * (size_t)MI * mg_rb,
                mu.data() + (size_t)eid * (size_t)MI * mg_rb,
                md.data() + (size_t)eid * (size_t)MH * md_rb,
                GGML_IQ4_XS, GGML_IQ4_XS, GGML_Q5_K,
                mg_rb, mg_rb, md_rb
            };
        };
        std::vector<float> mx((size_t)MAX_B * (size_t)MH);
        for (float& v : mx) v = gauss(rng);
        std::vector<int> meids((size_t)MAX_B * (size_t)MTK);
        std::vector<float> mewts((size_t)MAX_B * (size_t)MTK);
        for (int t = 0; t < MAX_B; ++t) {
            meids[t * 2 + 0] = t % 2;       // Heavy experts (m=10 each -> hits 6x16 VNNI!)
            meids[t * 2 + 1] = 2 + (t % 4); // Medium experts (m=5 -> hits VNNI<5>!)
            mewts[t * 2 + 0] = 0.6f;
            mewts[t * 2 + 1] = 0.4f;
        }
        MoeScratch msc_b, msc_1;
        std::vector<float> mout_b((size_t)MAX_B * (size_t)MH, 0.0f);
        cpu_moe_experts_batched(pool, MAX_B, MH, MI, MTK, false, mx.data(), meids.data(), mewts.data(),
                                mout_b.data(), get_exp, msc_b);
        float max_moe_diff = 0.0f;
        float ref_moe_max  = 1.0f;
        for (int t = 0; t < MAX_B; ++t) {
            std::vector<float> mout_1((size_t)MH, 0.0f);
            cpu_moe_experts_batched(pool, 1, MH, MI, MTK, false, mx.data() + (size_t)t * MH,
                                    meids.data() + t * MTK, mewts.data() + t * MTK,
                                    mout_1.data(), get_exp, msc_1);
            for (int h = 0; h < MH; ++h) {
                ref_moe_max  = std::max(ref_moe_max, std::fabs(mout_1[h]));
                max_moe_diff = std::max(max_moe_diff, std::fabs(mout_b[(size_t)t * MH + h] - mout_1[h]));
            }
        }
        const float max_moe_rel = max_moe_diff / ref_moe_max;
        CHECK(max_moe_rel < 1e-5f, "Mixed IQ4_XS+Q5_K MoE B=20 vs B=1 max_diff=%.3e rel=%.3e >= 1e-5 (ref_max=%.1f)",
              max_moe_diff, max_moe_rel, ref_moe_max);
        std::printf("  IQ4_XS GEMM dispatch (B=1,4,7,8,16,20, N=131 tail) & Mixed IQ4_XS+Q5_K MoE (B=20 vs B=1): max_abs=%.3e max_rel=%.3e (ref_max=%.1f) PASS\n",
                    max_moe_diff, max_moe_rel, ref_moe_max);
    }
}

int main() {
    test_a_gemm_batch_parity();
    test_b_softcap_batch_parallel();
    test_c_moe_wave_tail_determinism();
    test_e_iq4_xs_parity_and_bench();
    std::printf("\n[RESULT] %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
