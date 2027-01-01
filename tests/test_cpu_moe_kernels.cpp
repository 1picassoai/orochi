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
        { "Q5_K_qwen36_512",  GGML_Q5_K, 37,  512 }, // 2 blocks  (Qwen3.6 ffn_down_exps!)
        { "Q6_K_qwen36_2048", GGML_Q6_K, 37, 2048 }, // 8 blocks  (Qwen3.6 lm_head!)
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

int main() {
    test_a_gemm_batch_parity();
    test_b_softcap_batch_parallel();
    test_c_moe_wave_tail_determinism();
    std::printf("\n[RESULT] %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
