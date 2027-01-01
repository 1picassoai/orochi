// test_cpu_weight_packer.cpp — Verification, SNR Audit, MADV_DONTNEED Safety & Speed Test
// for src/engine/cpu_weight_packer.hpp (Universal Load-Time CPU Weight Repacker)

#include "../src/engine/cpu_weight_packer.hpp"
#include "../src/engine/cpu_moe_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace orochi::cpu_moe;

// ============================================================================
// Helpers: Reference Q8_0 / Q6_K / F16 Quantizers & Accuracy Metrics
// ============================================================================
static void quantize_row_q8_0_ref(const float* src, int K, uint8_t* dst) {
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + (size_t)b * 32ULL;
        uint8_t* bp = dst + (size_t)b * 34ULL;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const uint16_t dh = f32_to_fp16_bits(d);
        std::memcpy(bp, &dh, 2);
        const float df = fp16_to_f32_simd(dh);
        const float id = (df > 1e-30f) ? (1.0f / df) : 0.0f;
        int8_t* qs = reinterpret_cast<int8_t*>(bp + 2);
        for (int j = 0; j < 32; ++j) {
            int q = (int)std::lrintf(x[j] * id);
            qs[j] = (int8_t)std::max(-127, std::min(127, q));
        }
    }
}

static void quantize_row_f16_ref(const float* src, int K, uint8_t* dst) {
    for (int i = 0; i < K; ++i) {
        uint16_t h = f32_to_fp16_bits(src[i]);
        std::memcpy(dst + (size_t)i * 2ULL, &h, 2);
    }
}

// Reference Q6_K quantizer (210 bytes / 256 elems) for testing Q6_K -> Q4_K / Q4_0
static void quantize_row_q6_k_ref(const float* src, int K, uint8_t* dst) {
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + (size_t)b * 256ULL;
        uint8_t* bp = dst + (size_t)b * 210ULL;
        std::memset(bp, 0, 210);
        uint8_t* ql = bp;
        uint8_t* qh = bp + 128;
        int8_t*  sc = reinterpret_cast<int8_t*>(bp + 192);

        float sub_sc[16];
        float max_sc = 0.0f;
        for (int s = 0; s < 16; ++s) {
            float amax = 0.0f;
            for (int l = 0; l < 16; ++l) amax = std::max(amax, std::fabs(x[s * 16 + l]));
            sub_sc[s] = amax / 31.0f;
            max_sc = std::max(max_sc, sub_sc[s]);
        }
        const float d = max_sc / 127.0f;
        const uint16_t dh = f32_to_fp16_bits(d);
        std::memcpy(bp + 208, &dh, 2);
        const float df = fp16_to_f32_simd(dh);
        const float inv_d = (df > 1e-30f) ? (1.0f / df) : 0.0f;

        for (int s = 0; s < 16; ++s) {
            int qsc = (int)std::lrintf(sub_sc[s] * inv_d);
            sc[s] = (int8_t)std::max(0, std::min(127, qsc));
        }

        auto quant_val = [&](float v, int8_t s_i8) -> int {
            float dl = df * (float)s_i8;
            if (dl <= 1e-30f) return 32;
            int q = (int)std::lrintf(v / dl) + 32;
            return std::max(0, std::min(63, q));
        };

        for (int h = 0; h < 2; ++h) {
            const float* xh = x + h * 128;
            uint8_t* qlh = ql + h * 64;
            uint8_t* qhh = qh + h * 32;
            const int8_t* sch = sc + h * 8;
            for (int l = 0; l < 32; ++l) {
                int is = l >> 4;
                int q1 = quant_val(xh[l +  0], sch[is + 0]);
                int q2 = quant_val(xh[l + 32], sch[is + 2]);
                int q3 = quant_val(xh[l + 64], sch[is + 4]);
                int q4 = quant_val(xh[l + 96], sch[is + 6]);
                qlh[l +  0] = (uint8_t)((q1 & 0xF) | ((q3 & 0xF) << 4));
                qlh[l + 32] = (uint8_t)((q2 & 0xF) | ((q4 & 0xF) << 4));
                qhh[l]      = (uint8_t)(((q1 >> 4) & 3) |
                                        (((q2 >> 4) & 3) << 2) |
                                        (((q3 >> 4) & 3) << 4) |
                                        (((q4 >> 4) & 3) << 6));
            }
        }
    }
}

struct AccuracyMetrics {
    double cosine = 0.0;
    double snr_db = 0.0;
    double rmse   = 0.0;
    double max_abs = 0.0;
};

static AccuracyMetrics compute_metrics(const std::vector<float>& ref, const std::vector<float>& got) {
    assert(ref.size() == got.size());
    double dot = 0.0, n_ref = 0.0, n_got = 0.0, mse = 0.0, max_e = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = (double)ref[i];
        double b = (double)got[i];
        double e = a - b;
        dot   += a * b;
        n_ref += a * a;
        n_got += b * b;
        mse   += e * e;
        max_e  = std::max(max_e, std::fabs(e));
    }
    AccuracyMetrics m;
    m.cosine  = (n_ref > 0.0 && n_got > 0.0) ? (dot / (std::sqrt(n_ref) * std::sqrt(n_got))) : 1.0;
    m.snr_db  = (mse > 1e-30 && n_ref > 0.0) ? (10.0 * std::log10(n_ref / mse)) : 100.0;
    m.rmse    = std::sqrt(mse / (double)std::max<size_t>(1, ref.size()));
    m.max_abs = max_e;
    return m;
}

static std::vector<float> dequant_matrix(const MatrixView& mv) {
    std::vector<float> out((size_t)mv.N * (size_t)mv.K, 0.0f);
    for (int r = 0; r < mv.N; ++r) {
        bool ok = dequant_row_any(mv.raw + (size_t)r * mv.row_stride, mv.ggml_type,
                                  mv.K, out.data() + (size_t)r * (size_t)mv.K);
        assert(ok);
    }
    return out;
}

// ============================================================================
// Test 1: Quantization SNR & Cosine Similarity (Q8_0 -> Q4_0 vs Q8_0 -> Q4_K)
//         + End-to-End GEMV Parity Through Actual SIMD Kernels
// ============================================================================
static void test_snr_and_gemv_parity() {
    std::printf("\n[TEST 1] Quantization SNR & Cosine Audit (Q8_0/Q6_K/F16 -> Q4_0 vs Q4_K + SIMD GEMV)...\n");

    const int N = 256;
    const int K = 2048;
    std::mt19937 rng(1337);
    std::normal_distribution<float> gauss(0.0f, 0.04f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    // Build 3 realistic distributions
    struct DistCase {
        const char* name;
        std::vector<float> weights;
    };
    std::vector<DistCase> cases;

    // A) Pure Gaussian LLM weights
    {
        std::vector<float> w((size_t)N * K);
        for (float& v : w) v = gauss(rng);
        cases.push_back({ "Gaussian N(0,0.04)", std::move(w) });
    }
    // B) Realistic heavy-tailed LLM Attention/DeltaNet weights (1.0% 4.5x outliers + sub-block skew)
    {
        std::vector<float> w((size_t)N * K);
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < K; ++c) {
                float bias = ((c / 32) % 4 == 0) ? 0.015f : -0.010f;
                float v = gauss(rng) + bias;
                if (uni(rng) < 0.010f) v *= (uni(rng) < 0.5f ? 4.5f : -4.5f);
                w[(size_t)r * K + c] = v;
            }
        }
        cases.push_back({ "Realistic Outlier+Skew", std::move(w) });
    }
    // C) Asymmetric / shifted weights + edge cases (zeros, constants, negative-only)
    {
        std::vector<float> w((size_t)N * K);
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < K; ++c) {
                if (r == 0) w[(size_t)r * K + c] = 0.0f;                                   // all zeros
                else if (r == 1) w[(size_t)r * K + c] = -0.15f;                            // constant negative
                else if (r == 2) w[(size_t)r * K + c] = 0.08f + std::fabs(gauss(rng));     // positive only
                else w[(size_t)r * K + c] = -0.05f + gauss(rng) * 1.3f;                    // shifted negative
            }
        }
        cases.push_back({ "Skewed + Edge Rows", std::move(w) });
    }

    orochi::CpuPool pool;
    pool.init(4);

    for (const auto& dc : cases) {
        const size_t q8_rb = quant_row_bytes(GGML_Q8_0, K);
        std::vector<uint8_t> q8_buf((size_t)N * q8_rb);
        for (int r = 0; r < N; ++r) {
            quantize_row_q8_0_ref(dc.weights.data() + (size_t)r * K, K, q8_buf.data() + (size_t)r * q8_rb);
        }

        // Reference Q8_0 dequant (the ground truth stored in GGUF)
        MatrixView mv_ref{ q8_buf.data(), nullptr, GGML_Q8_0, N, K, q8_rb };
        std::vector<float> ref_f32 = dequant_matrix(mv_ref);

        // Pack Q8_0 -> Q4_0 (AGGRESSIVE)
        MatrixView mv_q4_0 = mv_ref;
        CpuWeightPacker packer_q4_0;
        CpuPackConfig cfg_q4_0;
        cfg_q4_0.policy = CpuPackPolicy::AGGRESSIVE;
        assert(packer_q4_0.pack_weight(mv_q4_0, CpuWeightRole::Attention, cfg_q4_0, &pool));
        assert(mv_q4_0.ggml_type == GGML_Q4_0);
        assert(((uintptr_t)mv_q4_0.raw & 63ULL) == 0ULL);
        auto m_q4_0 = compute_metrics(ref_f32, dequant_matrix(mv_q4_0));

        // Pack Q8_0 -> Q4_K (BALANCED on Attention)
        MatrixView mv_q4_k = mv_ref;
        CpuWeightPacker packer_q4_k;
        CpuPackConfig cfg_q4_k;
        cfg_q4_k.policy = CpuPackPolicy::BALANCED;
        assert(packer_q4_k.pack_weight(mv_q4_k, CpuWeightRole::Attention, cfg_q4_k, &pool));
        assert(mv_q4_k.ggml_type == GGML_Q4_K);
        assert(((uintptr_t)mv_q4_k.raw & 63ULL) == 0ULL);
        auto m_q4_k = compute_metrics(ref_f32, dequant_matrix(mv_q4_k));

        // End-to-end SIMD GEMV parity test against FP32 reference dot product
        std::vector<float> x((size_t)K);
        for (float& v : x) v = gauss(rng) * 10.0f;
        std::vector<float> y_fp32(N, 0.0f), y_q4_0(N, 0.0f), y_q4_k(N, 0.0f);
        for (int r = 0; r < N; ++r) {
            double s = 0.0;
            for (int c = 0; c < K; ++c) s += (double)ref_f32[(size_t)r * K + c] * (double)x[c];
            y_fp32[r] = (float)s;
        }
        ActQ8 xq;
        xq.prepare(x.data(), K);
        cpu_gemv(pool, mv_q4_0, xq, y_q4_0.data());
        cpu_gemv(pool, mv_q4_k, xq, y_q4_k.data());
        auto g_q4_0 = compute_metrics(y_fp32, y_q4_0);
        auto g_q4_k = compute_metrics(y_fp32, y_q4_k);

        std::printf("  %-22s | Q4_0: cos=%.5f SNR=%5.2f dB (GEMV cos=%.5f) | "
                    "Q4_K: cos=%.5f SNR=%5.2f dB (GEMV cos=%.5f) | delta_SNR=%+.2f dB\n",
                    dc.name, m_q4_0.cosine, m_q4_0.snr_db, g_q4_0.cosine,
                    m_q4_k.cosine, m_q4_k.snr_db, g_q4_k.cosine,
                    m_q4_k.snr_db - m_q4_0.snr_db);

        // Hard accuracy gates from spec
        assert(m_q4_k.cosine > 0.996);
        assert(m_q4_0.cosine > 0.992);
        assert(g_q4_k.cosine > 0.995);
        assert(g_q4_0.cosine > 0.990);
        // Q4_K must beat Q4_0 on skewed/asymmetric & outlier distributions
        assert(m_q4_k.snr_db > m_q4_0.snr_db);
    }

    // Verify Q6_K -> Q4_K and F16 -> Q4_0 paths as well!
    {
        const auto& w = cases[0].weights;
        const size_t q6_rb = quant_row_bytes(GGML_Q6_K, K);
        std::vector<uint8_t> q6_buf((size_t)N * q6_rb);
        for (int r = 0; r < N; ++r) {
            quantize_row_q6_k_ref(w.data() + (size_t)r * K, K, q6_buf.data() + (size_t)r * q6_rb);
        }
        MatrixView mv_q6{ q6_buf.data(), nullptr, GGML_Q6_K, N, K, q6_rb };
        std::vector<float> ref_q6 = dequant_matrix(mv_q6);
        CpuWeightPacker pk;
        assert(pk.pack_weight(mv_q6, CpuWeightRole::DeltaNet, CpuPackConfig{ CpuPackPolicy::BALANCED }, &pool));
        assert(mv_q6.ggml_type == GGML_Q4_K);
        auto m6 = compute_metrics(ref_q6, dequant_matrix(mv_q6));
        std::printf("  Q6_K -> Q4_K           | cos=%.5f SNR=%5.2f dB (saved=%.1f%%)\n",
                    m6.cosine, m6.snr_db,
                    100.0 * (double)pk.stats().saved_bytes / (double)pk.stats().src_bytes);
        assert(m6.cosine > 0.996);

        const size_t f16_rb = quant_row_bytes(GGML_F16, K);
        std::vector<uint8_t> f16_buf((size_t)N * f16_rb);
        for (int r = 0; r < N; ++r) {
            quantize_row_f16_ref(w.data() + (size_t)r * K, K, f16_buf.data() + (size_t)r * f16_rb);
        }
        MatrixView mv_f16{ f16_buf.data(), nullptr, GGML_F16, N, K, f16_rb };
        std::vector<float> ref_f16 = dequant_matrix(mv_f16);
        CpuWeightPacker pk2;
        assert(pk2.pack_weight(mv_f16, CpuWeightRole::SharedMlp, CpuPackConfig{ CpuPackPolicy::BALANCED }, &pool));
        assert(mv_f16.ggml_type == GGML_Q4_0);
        auto mf = compute_metrics(ref_f16, dequant_matrix(mv_f16));
        std::printf("  F16  -> Q4_0           | cos=%.5f SNR=%5.2f dB (saved=%.1f%%)\n",
                    mf.cosine, mf.snr_db,
                    100.0 * (double)pk2.stats().saved_bytes / (double)pk2.stats().src_bytes);
        assert(mf.cosine > 0.992);
    }

    std::printf("  [PASS] Test 1\n");
}

// ============================================================================
// Test 2: Policy & Role Gating + Contiguous Arena Alignment + Engine Hook
// ============================================================================
static void test_policies_and_engine_hook() {
    std::printf("\n[TEST 2] Policy Gating (NONE/BALANCED/AGGRESSIVE/HIGH_PREC) & CpuMoeEngine Hook...\n");

    // Verify policy parser
    assert(parse_pack_policy("none")       == CpuPackPolicy::NONE);
    assert(parse_pack_policy("balanced")   == CpuPackPolicy::BALANCED);
    assert(parse_pack_policy("AGGRESSIVE") == CpuPackPolicy::AGGRESSIVE);
    assert(parse_pack_policy("q4_k")       == CpuPackPolicy::HIGH_PREC);

    // Construct a real CpuMoeEngine in-memory (1 DeltaNet layer + 1 Full Attn layer + lm_head)
    CpuMoeEngine eng;
    eng.pool.init(2);
    eng.layers.resize(2);

    const int K256 = 512;
    const int K160 = 160; // K % 32 == 0, K % 256 != 0 -> must cleanly fallback to Q4_0!
    const int N    = 64;

    std::vector<uint8_t> buf_q8_512((size_t)N * quant_row_bytes(GGML_Q8_0, K256), 0x22);
    std::vector<uint8_t> buf_q8_160((size_t)N * quant_row_bytes(GGML_Q8_0, K160), 0x33);
    std::vector<uint8_t> buf_q4k_512((size_t)N * quant_row_bytes(GGML_Q4_K, K256), 0x44);

    auto make_mv = [](std::vector<uint8_t>& b, uint32_t t, int n, int k) {
        return MatrixView{ b.data(), nullptr, t, n, k, quant_row_bytes(t, k) };
    };

    // Layer 0: DeltaNet
    auto& L0 = eng.layers[0];
    L0.is_deltanet = true;
    L0.w_qkv       = make_mv(buf_q8_512, GGML_Q8_0, N, K256); // -> Q4_K in BALANCED
    L0.w_z         = make_mv(buf_q8_512, GGML_Q8_0, N, K256); // -> Q4_K in BALANCED
    L0.w_ssm_out   = make_mv(buf_q8_160, GGML_Q8_0, N, K160); // K%256!=0 -> fallback Q4_0!
    L0.w_alpha     = make_mv(buf_q8_512, GGML_Q8_0, N, K256); // Sensitive -> NEVER packed!
    L0.w_beta      = make_mv(buf_q8_512, GGML_Q8_0, N, K256); // Sensitive -> NEVER packed!
    L0.w_sh_gate   = make_mv(buf_q8_512, GGML_Q8_0, N, K256); // SharedMlp -> Q4_0 in BALANCED
    L0.w_sh_up     = make_mv(buf_q4k_512, GGML_Q4_K, N, K256);// Already Q4_K -> skipped!
    L0.w_sh_down   = make_mv(buf_q8_512, GGML_Q8_0, N, K256); // SharedMlp -> Q4_0 in BALANCED
    L0.w_router    = make_mv(buf_q8_512, GGML_Q8_0, N, K256); // Router -> NEVER packed!

    // Layer 1: Full Attention
    auto& L1 = eng.layers[1];
    L1.is_deltanet = false;
    L1.w_q         = make_mv(buf_q8_512, GGML_Q8_0, N, K256); // -> Q4_K in BALANCED
    L1.w_k         = make_mv(buf_q8_512, GGML_Q8_0, N, K256); // -> Q4_K in BALANCED
    L1.w_v         = make_mv(buf_q8_512, GGML_Q8_0, N, K256); // -> Q4_K in BALANCED
    L1.w_o         = make_mv(buf_q8_512, GGML_Q8_0, N, K256); // -> Q4_K in BALANCED
    L1.w_router    = make_mv(buf_q8_512, GGML_Q8_0, N, K256); // Router -> NEVER packed!

    // Tied LM Head
    eng.tok_embd_ptr = buf_q8_512.data();
    eng.lm_head      = make_mv(buf_q8_512, GGML_Q8_0, N, K256); // -> Q4_0 in BALANCED

    // 1) NONE policy leaves everything untouched
    CpuWeightPacker packer;
    assert(packer.pack_engine(eng, CpuPackConfig{ CpuPackPolicy::NONE }));
    assert(L0.w_qkv.ggml_type == GGML_Q8_0);
    assert(L0.w_qkv.raw == buf_q8_512.data());
    assert(packer.stats().n_packed == 0);

    // 2) BALANCED policy
    assert(packer.pack_engine(eng, CpuPackConfig{ CpuPackPolicy::BALANCED }));
    assert(L0.w_qkv.ggml_type     == GGML_Q4_K);
    assert(L0.w_z.ggml_type       == GGML_Q4_K);
    assert(L0.w_ssm_out.ggml_type == GGML_Q4_0); // K=160 fallback!
    assert(L0.w_alpha.ggml_type   == GGML_Q8_0 && L0.w_alpha.raw  == buf_q8_512.data()); // UNTOUCHED!
    assert(L0.w_beta.ggml_type    == GGML_Q8_0 && L0.w_beta.raw   == buf_q8_512.data()); // UNTOUCHED!
    assert(L0.w_router.ggml_type  == GGML_Q8_0 && L0.w_router.raw == buf_q8_512.data()); // UNTOUCHED!
    assert(L0.w_sh_gate.ggml_type == GGML_Q4_0);
    assert(L0.w_sh_up.ggml_type   == GGML_Q4_K && L0.w_sh_up.raw == buf_q4k_512.data()); // Skipped!
    assert(L0.w_sh_down.ggml_type == GGML_Q4_0);
    assert(L1.w_q.ggml_type       == GGML_Q4_K);
    assert(L1.w_k.ggml_type       == GGML_Q4_K);
    assert(L1.w_v.ggml_type       == GGML_Q4_K);
    assert(L1.w_o.ggml_type       == GGML_Q4_K);
    assert(L1.w_router.ggml_type  == GGML_Q8_0 && L1.w_router.raw == buf_q8_512.data()); // UNTOUCHED!
    assert(eng.lm_head.ggml_type  == GGML_Q4_0);

    // Every repacked pointer must be 64-byte aligned
    const MatrixView* packed_views[] = {
        &L0.w_qkv, &L0.w_z, &L0.w_ssm_out, &L0.w_sh_gate, &L0.w_sh_down,
        &L1.w_q, &L1.w_k, &L1.w_v, &L1.w_o, &eng.lm_head
    };
    for (const MatrixView* v : packed_views) {
        assert(((uintptr_t)v->raw & 63ULL) == 0ULL);
    }
    assert(packer.stats().n_packed == 10);
    assert(packer.stats().n_q4_k   == 6);
    assert(packer.stats().n_q4_0   == 4);
    assert(packer.stats().evicted_mmap_bytes == 0); // Heap memory was NOT registered -> zero madvise!
    packer.print_summary("TEST2-BALANCED");

    std::printf("  [PASS] Test 2\n");
}

// ============================================================================
// Test 3: Real File-Backed mmap + Inward-Page-Aligned MADV_DONTNEED Safety
// ============================================================================
static void test_file_mmap_madvise_safety() {
    std::printf("\n[TEST 3] File-Backed mmap + Inward-Page-Aligned MADV_DONTNEED Safety...\n");

    const size_t ps = packer_os_page_size();
    const int K = 2048;
    const int N = 2048; // ~4.45 MB in Q8_0
    const size_t q8_rb = quant_row_bytes(GGML_Q8_0, K);
    const size_t tensor_bytes = (size_t)N * q8_rb;

    // Deliberately misalign tensor start by +128 bytes inside a page to verify inward alignment
    // NEVER corrupts or evicts neighboring untouched tensors on shared boundary pages!
    const size_t prefix_bytes = ps + 128ULL;
    const size_t suffix_bytes = ps + 128ULL;
    const size_t total_file_bytes = prefix_bytes + tensor_bytes + suffix_bytes;

    std::vector<uint8_t> file_img(total_file_bytes, 0);
    // Fill prefix and suffix sentinels with known pattern
    for (size_t i = 0; i < prefix_bytes; ++i) file_img[i] = (uint8_t)((i * 7 + 13) & 0xFF);
    for (size_t i = 0; i < suffix_bytes; ++i) file_img[prefix_bytes + tensor_bytes + i] = (uint8_t)((i * 11 + 29) & 0xFF);

    // Fill tensor with deterministic Q8_0 weights
    std::vector<float> row_f32((size_t)K);
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < K; ++c) {
            row_f32[c] = 0.05f * std::sin((float)(r * 17 + c) * 0.013f);
        }
        quantize_row_q8_0_ref(row_f32.data(), K, file_img.data() + prefix_bytes + (size_t)r * q8_rb);
    }

    const std::string tmp_path = "/tmp/test_orochi_cpu_weight_packer_mmap.bin";
    FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    assert(fp != nullptr);
    assert(std::fwrite(file_img.data(), 1, file_img.size(), fp) == file_img.size());
    std::fclose(fp);

    int fd = orochi::os_io::open_ro(tmp_path.c_str());
    assert(fd >= 0);
    const uint8_t* mp = orochi::os_io::mmap_ro(fd, total_file_bytes);
    assert(mp != nullptr);

    MatrixView mv{ mp + prefix_bytes, nullptr, GGML_Q8_0, N, K, q8_rb };
    std::vector<MmapRange> ranges = { MmapRange{ mp, total_file_bytes } };

    CpuWeightPacker packer;
    CpuPackConfig cfg;
    cfg.policy = CpuPackPolicy::BALANCED;
    cfg.evict_source_mmap = true;
    // Test std::thread fallback (pool == nullptr)!
    assert(packer.pack_weight(mv, CpuWeightRole::Attention, cfg, nullptr, ranges));

    const auto& st = packer.stats();
    std::printf("  OS page_size=%zu B | src=%.2f MB -> dst=%.2f MB | evicted=%.2f MB | net_RSS_delta=%+.2f MB\n",
                ps, (double)st.src_bytes / 1e6, (double)st.dst_bytes / 1e6,
                (double)st.evicted_mmap_bytes / 1e6, (double)st.net_rss_delta_bytes / 1e6);

    assert(mv.ggml_type == GGML_Q4_K);
    assert(st.evicted_mmap_bytes >= tensor_bytes - 2 * ps);
    assert(st.net_rss_delta_bytes < 0); // Resident RSS MUST drop!

    // Verify prefix & suffix sentinels in mmap are 100% intact after MADV_DONTNEED!
    for (size_t i = 0; i < prefix_bytes; ++i) {
        assert(mp[i] == (uint8_t)((i * 7 + 13) & 0xFF));
    }
    for (size_t i = 0; i < suffix_bytes; ++i) {
        assert(mp[prefix_bytes + tensor_bytes + i] == (uint8_t)((i * 11 + 29) & 0xFF));
    }

    orochi::os_io::munmap_ro(mp, total_file_bytes);
    orochi::os_io::close_fd(fd);
    std::remove(tmp_path.c_str());

    std::printf("  [PASS] Test 3\n");
}

// ============================================================================
// Test 4: Multi-Threaded Throughput Benchmark (Q8_0 -> Q4_0 & Q8_0 -> Q4_K)
// ============================================================================
static void test_throughput_benchmark() {
    std::printf("\n[TEST 4] Multi-Threaded Packing Throughput Benchmark...\n");

    const int nt = std::max(1, (int)std::thread::hardware_concurrency());
    orochi::CpuPool pool;
    pool.init(nt);

    // 16 matrices x 4096 x 2048 in Q8_0 = ~142.6 MB source (fast under ASan, huge enough for accurate GB/s!)
    const int n_mats = 16;
    const int N = 4096;
    const int K = 2048;
    const size_t q8_rb = quant_row_bytes(GGML_Q8_0, K);
    const size_t mat_bytes = (size_t)N * q8_rb;

    // Synthesize 1 realistic Q8_0 matrix, then tile it across n_mats (still exercises distinct memory!)
    std::vector<uint8_t> base_mat(mat_bytes);
    std::mt19937 rng(42);
    std::normal_distribution<float> gauss(0.0f, 0.05f);
    std::vector<float> row_f32(K);
    for (int r = 0; r < 64; ++r) {
        for (int c = 0; c < K; ++c) row_f32[c] = gauss(rng);
        quantize_row_q8_0_ref(row_f32.data(), K, base_mat.data() + (size_t)r * q8_rb);
    }
    for (int r = 64; r < N; ++r) {
        std::memcpy(base_mat.data() + (size_t)r * q8_rb,
                    base_mat.data() + (size_t)(r & 63) * q8_rb, q8_rb);
    }

    std::vector<std::vector<uint8_t>> mats((size_t)n_mats, base_mat);

    auto run_bench = [&](const char* label, CpuPackPolicy pol) {
        std::vector<MatrixView> views((size_t)n_mats);
        std::vector<PackTarget> targets((size_t)n_mats);
        for (int i = 0; i < n_mats; ++i) {
            views[i] = MatrixView{ mats[i].data(), nullptr, GGML_Q8_0, N, K, q8_rb };
            targets[i] = PackTarget{ &views[i], (i % 2 == 0) ? CpuWeightRole::Attention : CpuWeightRole::SharedMlp, false, nullptr };
        }
        CpuWeightPacker pk;
        CpuPackConfig cfg;
        cfg.policy = pol;
        cfg.evict_source_mmap = false;
        assert(pk.pack_weights(targets, cfg, &pool));
        const auto& st = pk.stats();
        const double est_2gb_s = (st.throughput_gbps > 0.0) ? (2.0 / st.throughput_gbps) : 999.0;
        std::printf("  %-14s (%2d threads): %.1f MB -> %.1f MB in %6.1f ms | %5.2f GB/s (est. 2.0 GB = %.2fs)\n",
                    label, nt,
                    (double)st.src_bytes / 1e6, (double)st.dst_bytes / 1e6,
                    st.pack_ms, st.throughput_gbps, est_2gb_s);
        return st.throughput_gbps;
    };

    double gbps_bal = run_bench("BALANCED",   CpuPackPolicy::BALANCED);
    double gbps_agg = run_bench("AGGRESSIVE", CpuPackPolicy::AGGRESSIVE);
    double gbps_hp  = run_bench("HIGH_PREC",  CpuPackPolicy::HIGH_PREC);

#if !defined(__SANITIZE_ADDRESS__)
#if defined(__has_feature)
#if !__has_feature(address_sanitizer)
    assert(gbps_bal > 2.0);
    assert(gbps_agg > 2.0);
    assert(gbps_hp  > 1.5);
#endif
#else
    assert(gbps_bal > 2.0);
    assert(gbps_agg > 2.0);
    assert(gbps_hp  > 1.5);
#endif
#endif
    (void)gbps_bal; (void)gbps_agg; (void)gbps_hp;

    std::printf("  [PASS] Test 4\n");
}

// ============================================================================
// Test 5: Exact Byte & RAM Savings Audit for Qwen 3.6-35B-A3B & Gemma 4 26B-A4B
// ============================================================================
static void print_model_projections() {
    std::printf("\n[AUDIT] Exact Projected Per-Token Byte & RSS Savings (Q8_0 -> 4.5 bpw Q4_K/Q4_0):\n");
    auto mb = [](uint64_t b) { return (double)b / 1e6; };
    auto row_b = [](uint32_t t, int64_t N, int64_t K) -> uint64_t {
        return (uint64_t)N * (uint64_t)quant_row_bytes(t, K);
    };

    // 1) Qwen 3.6-35B-A3B (UD-Q4_K_M): 40 layers (30 DeltaNet + 10 Full Attn), H=2048,
    //    DeltaNet: qkv=(8192,2048), z=(4096,2048), ssm_out=(2048,4096)
    //    FullAttn: q=(8192,2048) [w/ Q-gate], k=(512,2048), v=(512,2048), o=(2048,4096)
    //    SharedExp (40L): gate=(512,2048), up=(512,2048), down=(2048,512)
    //    LM-Head: (248320, 2048) in Q6_K (standard UD-Q4_K_M)
    {
        uint64_t dn_q8  = 30ULL * (row_b(GGML_Q8_0, 8192, 2048) + row_b(GGML_Q8_0, 4096, 2048) + row_b(GGML_Q8_0, 2048, 4096));
        uint64_t dn_q4  = 30ULL * (row_b(GGML_Q4_K, 8192, 2048) + row_b(GGML_Q4_K, 4096, 2048) + row_b(GGML_Q4_K, 2048, 4096));
        uint64_t at_q8  = 10ULL * (row_b(GGML_Q8_0, 8192, 2048) + row_b(GGML_Q8_0, 512, 2048) + row_b(GGML_Q8_0, 512, 2048) + row_b(GGML_Q8_0, 2048, 4096));
        uint64_t at_q4  = 10ULL * (row_b(GGML_Q4_K, 8192, 2048) + row_b(GGML_Q4_K, 512, 2048) + row_b(GGML_Q4_K, 512, 2048) + row_b(GGML_Q4_K, 2048, 4096));
        uint64_t sh_q8  = 40ULL * (row_b(GGML_Q8_0, 512, 2048) + row_b(GGML_Q8_0, 512, 2048) + row_b(GGML_Q8_0, 2048, 512));
        uint64_t sh_q4  = 40ULL * (row_b(GGML_Q4_0, 512, 2048) + row_b(GGML_Q4_0, 512, 2048) + row_b(GGML_Q4_0, 2048, 512));
        uint64_t lm_q6  = row_b(GGML_Q6_K, 248320, 2048);
        uint64_t lm_q4  = row_b(GGML_Q4_0, 248320, 2048);

        uint64_t tot_src = dn_q8 + at_q8 + sh_q8 + lm_q6;
        uint64_t tot_dst = dn_q4 + at_q4 + sh_q4 + lm_q4;
        uint64_t tot_no_lm_src = dn_q8 + at_q8 + sh_q8;
        uint64_t tot_no_lm_dst = dn_q4 + at_q4 + sh_q4;

        std::printf("  Qwen 3.6-35B-A3B (40L):\n"
                    "    DeltaNet (30L Q8_0->Q4_K)  : %6.1f MB -> %6.1f MB (-%5.1f MB)\n"
                    "    FullAttn (10L Q8_0->Q4_K)  : %6.1f MB -> %6.1f MB (-%5.1f MB)\n"
                    "    SharedExp (40L Q8_0->Q4_0) : %6.1f MB -> %6.1f MB (-%5.1f MB)\n"
                    "    LM-Head  (Q6_K->Q4_0)      : %6.1f MB -> %6.1f MB (-%5.1f MB)\n"
                    "    TOTAL (with lm_head)       : %6.1f MB -> %6.1f MB (-%5.1f MB / -%.1f%%; RSS drop -%.2f GiB)\n"
                    "    TOTAL (keep lm_head Q6_K)  : %6.1f MB -> %6.1f MB (-%5.1f MB / -%.1f%%; RSS drop -%.2f GiB)\n",
                    mb(dn_q8), mb(dn_q4), mb(dn_q8 - dn_q4),
                    mb(at_q8), mb(at_q4), mb(at_q8 - at_q4),
                    mb(sh_q8), mb(sh_q4), mb(sh_q8 - sh_q4),
                    mb(lm_q6), mb(lm_q4), mb(lm_q6 - lm_q4),
                    mb(tot_src), mb(tot_dst), mb(tot_src - tot_dst),
                    100.0 * (double)(tot_src - tot_dst) / (double)tot_src,
                    (double)(tot_src - tot_dst) / (1024.0 * 1024.0 * 1024.0),
                    mb(tot_no_lm_src), mb(tot_no_lm_dst), mb(tot_no_lm_src - tot_no_lm_dst),
                    100.0 * (double)(tot_no_lm_src - tot_no_lm_dst) / (double)tot_no_lm_src,
                    (double)(tot_no_lm_src - tot_no_lm_dst) / (1024.0 * 1024.0 * 1024.0));
    }

    // 2) Gemma 4 26B-A4B (UD-Q4_K_M): 30 layers (25 SWA + 5 Full Attn), H=2816,
    //    SWA (25L):  q=(16*256=4096, 2816), k=(8*256=2048, 2816), v=(8*256=2048, 2816), o=(2816, 4096)
    //    Full (5L):  q=(16*512=8192, 2816), k=(2*512=1024, 2816), [k_eq_v], o=(2816, 8192)
    //    SharedMLP (30L): gate=(2112, 2816), up=(2112, 2816), down=(2816, 2112)
    //    LM-Head (tied token_embd): (262144, 2816) in Q8_0 (784.3 MB!)
    {
        uint64_t swa_q8 = 25ULL * (row_b(GGML_Q8_0, 4096, 2816) + row_b(GGML_Q8_0, 2048, 2816) + row_b(GGML_Q8_0, 2048, 2816) + row_b(GGML_Q8_0, 2816, 4096));
        uint64_t swa_q4 = 25ULL * (row_b(GGML_Q4_K, 4096, 2816) + row_b(GGML_Q4_K, 2048, 2816) + row_b(GGML_Q4_K, 2048, 2816) + row_b(GGML_Q4_K, 2816, 4096));
        uint64_t ful_q8 =  5ULL * (row_b(GGML_Q8_0, 8192, 2816) + row_b(GGML_Q8_0, 1024, 2816) + row_b(GGML_Q8_0, 2816, 8192));
        uint64_t ful_q4 =  5ULL * (row_b(GGML_Q4_K, 8192, 2816) + row_b(GGML_Q4_K, 1024, 2816) + row_b(GGML_Q4_K, 2816, 8192));
        // Note: 2112 = 66 * 32 (not % 256 -> Q4_0 handles cleanly!), 2816 = 11 * 256
        uint64_t sh_q8  = 30ULL * (row_b(GGML_Q8_0, 2112, 2816) + row_b(GGML_Q8_0, 2112, 2816) + row_b(GGML_Q8_0, 2816, 2112));
        uint64_t sh_q4  = 30ULL * (row_b(GGML_Q4_0, 2112, 2816) + row_b(GGML_Q4_0, 2112, 2816) + row_b(GGML_Q4_0, 2816, 2112));
        uint64_t lm_q8  = row_b(GGML_Q8_0, 262144, 2816);
        uint64_t lm_q4  = row_b(GGML_Q4_0, 262144, 2816);

        uint64_t tot_src = swa_q8 + ful_q8 + sh_q8 + lm_q8;
        uint64_t tot_dst = swa_q4 + ful_q4 + sh_q4 + lm_q4;

        std::printf("  Gemma 4 26B-A4B (30L):\n"
                    "    SWA Attn  (25L Q8_0->Q4_K) : %6.1f MB -> %6.1f MB (-%5.1f MB)\n"
                    "    Full Attn ( 5L Q8_0->Q4_K) : %6.1f MB -> %6.1f MB (-%5.1f MB)\n"
                    "    SharedMLP (30L Q8_0->Q4_0) : %6.1f MB -> %6.1f MB (-%5.1f MB)\n"
                    "    LM-Head   (262K Q8_0->Q4_0): %6.1f MB -> %6.1f MB (-%5.1f MB)\n"
                    "    TOTAL                      : %6.1f MB -> %6.1f MB (-%5.1f MB / -%.1f%%; RSS drop -%.2f GiB)\n",
                    mb(swa_q8), mb(swa_q4), mb(swa_q8 - swa_q4),
                    mb(ful_q8), mb(ful_q4), mb(ful_q8 - ful_q4),
                    mb(sh_q8),  mb(sh_q4),  mb(sh_q8  - sh_q4),
                    mb(lm_q8),  mb(lm_q4),  mb(lm_q8  - lm_q4),
                    mb(tot_src), mb(tot_dst), mb(tot_src - tot_dst),
                    100.0 * (double)(tot_src - tot_dst) / (double)tot_src,
                    (double)(tot_src - tot_dst) / (1024.0 * 1024.0 * 1024.0));
    }
}

static void test_smart_q4k_policy() {
    std::printf("\n[TEST 2b] Universal SMART_Q4K Policy Gating...\n");
    assert(parse_pack_policy("smart")     == CpuPackPolicy::SMART_Q4K);
    assert(parse_pack_policy("SMART_Q4K") == CpuPackPolicy::SMART_Q4K);
    assert(std::string(pack_policy_name(CpuPackPolicy::SMART_Q4K)) == "smart");

    CpuPackConfig cfg;
    cfg.policy = CpuPackPolicy::SMART_Q4K;

    // 1. Oversized Q8_0 SharedMlp (>=4M elems, K%256==0) -> strictly Q4_K!
    assert(select_pack_target_type(cfg, CpuWeightRole::SharedMlp, GGML_Q8_0, 4096, 1408, false) == GGML_Q4_K);
    // 2. Oversized Q6_K Attention w_q / w_o (>=16M elems) -> strictly Q4_K!
    assert(select_pack_target_type(cfg, CpuWeightRole::Attention, GGML_Q6_K, 4096, 12288, false) == GGML_Q4_K);
    // 3. Smaller Q6_K (<16M elems) -> untouched!
    assert(select_pack_target_type(cfg, CpuWeightRole::Attention, GGML_Q6_K, 4096, 2048, false) == 0);
    // 4. K / V projections (`is_kv_proj=true`) -> NEVER packed even if Q8_0!
    assert(select_pack_target_type(cfg, CpuWeightRole::Attention, GGML_Q8_0, 4096, 1024, true) == 0);
    // 5. LmHead -> NEVER packed even if Q8_0 or Q6_K!
    assert(select_pack_target_type(cfg, CpuWeightRole::LmHead, GGML_Q8_0, 4096, 151552, false) == 0);
    assert(select_pack_target_type(cfg, CpuWeightRole::LmHead, GGML_Q6_K, 4096, 151552, false) == 0);
    // 6. K not multiple of 256 -> NEVER falls back to Q4_0!
    assert(select_pack_target_type(cfg, CpuWeightRole::SharedMlp, GGML_Q8_0, 2112, 2816, false) == 0);
    std::printf("  SMART_Q4K gating: PASS (Q4_K-only, lm_head & w_k/w_v untouched, zero Q4_0 fallback)\n");
}

int main() {
    std::printf("=== OROCHI-CPU Universal Load-Time Weight Packer Test Suite ===\n");
    test_snr_and_gemv_parity();
    test_policies_and_engine_hook();
    test_smart_q4k_policy();
    test_file_mmap_madvise_safety();
    test_throughput_benchmark();
    print_model_projections();
    std::printf("\n=== ALL CPU WEIGHT PACKER TESTS PASSED ===\n");
    return 0;
}
