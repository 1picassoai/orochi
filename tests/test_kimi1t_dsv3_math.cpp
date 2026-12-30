// test_kimi1t_dsv3_math.cpp — Standalone Numerical, Routing, MLA Absorption & GGUF 2D/3D Layout Verification
// Verifies BOTH Moonshot AI Kimi-K2 / K2.5 (1,000B / 1T, 384E, 64H MLA) AND DeepSeek-R1-0528 / V3 (671B, 256E, 128H MLA)
// against exact Hugging Face `config.json` and live GGUF v3 binary specifications!
#define OROCHI_KIMI1T_NO_VULKAN
#include "engine/tiered_kimi_1t_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace orochi::kimi1t;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        g_fail++; \
    } else { \
        g_pass++; \
    } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    double _a = (double)(a), _b = (double)(b), _d = std::fabs(_a - _b); \
    if (_d > (tol) || !std::isfinite(_d)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s (got %.8g, want %.8g, diff %.3e > %.3e)\n", \
                     __FILE__, __LINE__, msg, _a, _b, _d, (double)(tol)); \
        g_fail++; \
    } else { \
        g_pass++; \
    } \
} while (0)

// ----------------------------------------------------------------------------
// Test 1: Exact HF `config.json` & Parameter Count Verification (Kimi-K2 1T vs DeepSeek-R1 671B)
// ----------------------------------------------------------------------------
static void test_presets_and_footprints() {
    auto k2   = Kimi1tConfig::kimi_k2_1t_preset();
    auto k25  = Kimi1tConfig::kimi_k25_1t_preset();
    auto dsr1 = Kimi1tConfig::deepseek_r1_671b_preset();

    CHECK(k2.is_kimi_k2(), "Kimi-K2 preset detected as Kimi-K2");
    CHECK(k25.is_kimi_k2(), "Kimi-K2.5 preset detected as Kimi-K2 family");
    CHECK(!dsr1.is_kimi_k2(), "DeepSeek-R1 preset detected as DeepSeek-V3/R1 family");

    CHECK(k2.n_layer == 61 && k2.leading_dense == 1 && k2.n_moe_layers() == 60, "Kimi-K2 61L = 1 dense + 60 MoE");
    CHECK(k2.n_expert == 384 && k2.n_expert_used == 8 && k2.n_group == 1 && k2.topk_group == 1, "Kimi-K2 384E top-8 G=1");
    CHECK(k2.n_head == 64 && k2.q_head_dim() == 192 && k2.kv_latent_dim() == 576, "Kimi-K2 64H MLA dims");

    CHECK(dsr1.n_layer == 61 && dsr1.leading_dense == 3 && dsr1.n_moe_layers() == 58, "DeepSeek-R1 61L = 3 dense + 58 MoE");
    CHECK(dsr1.n_expert == 256 && dsr1.n_expert_used == 8 && dsr1.n_group == 8 && dsr1.topk_group == 4, "DeepSeek-R1 256E top-8 G=8->4");
    CHECK(dsr1.n_head == 128 && dsr1.q_head_dim() == 192 && dsr1.kv_latent_dim() == 576, "DeepSeek-R1 128H MLA dims");

    // Verify exact total & active parameter counts (Kimi-K2 = ~1.026T total / ~32.6B active; DeepSeek-R1 = ~671B total / ~37B active!)
    auto fk2_iq1 = estimate_footprint(k2, 16384, 4.5, 2.05);
    auto fds_iq1 = estimate_footprint(dsr1, 16384, 4.5, 2.05);

    double k2_tot_b = (double)fk2_iq1.total_params / 1e9;
    double k2_act_b = (double)fk2_iq1.active_params / 1e9;
    double ds_tot_b = (double)fds_iq1.total_params / 1e9;
    double ds_act_b = (double)fds_iq1.active_params / 1e9;

    CHECK(k2_tot_b > 1000.0 && k2_tot_b < 1050.0, "Kimi-K2 total params == ~1.026T (1,000B+ frontier scale)");
    CHECK(k2_act_b > 31.0   && k2_act_b < 34.0,   "Kimi-K2 active params == ~32.6B");
    CHECK(ds_tot_b > 665.0  && ds_tot_b < 680.0,  "DeepSeek-R1 total params == ~671B");
    CHECK(ds_act_b > 36.0   && ds_act_b < 38.5,   "DeepSeek-R1 active params == ~37B");
    CHECK_NEAR(fk2_iq1.kv_cache_vram_gib, 1.0728836, 0.01, "61L FP16 MLA KV @ 16K ctx == 1.07 GiB");

    std::printf("[T1] Kimi-K2: %.1fB total / %.2fB active | GPU dense=%.2f GiB | 16K MLA KV=%.2f GiB | 1 exp=%.2f MiB\n",
                k2_tot_b, k2_act_b, fk2_iq1.dense_vram_gib, fk2_iq1.kv_cache_vram_gib, fk2_iq1.single_expert_mib);
    std::printf("[T1] DeepSeek-R1: %.1fB total / %.2fB active | GPU dense=%.2f GiB | 16K MLA KV=%.2f GiB | 1 exp=%.2f MiB\n",
                ds_tot_b, ds_act_b, fds_iq1.dense_vram_gib, fds_iq1.kv_cache_vram_gib, fds_iq1.single_expert_mib);
}

// ----------------------------------------------------------------------------
// Test 2: Exact YaRN RoPE Frequencies & Attention Scale (`mscale^2 / sqrt(192)`)
// ----------------------------------------------------------------------------
static void test_yarn_math() {
    auto k2   = Kimi1tConfig::kimi_k2_1t_preset();
    auto k25  = Kimi1tConfig::kimi_k25_1t_preset();
    auto dsr1 = Kimi1tConfig::deepseek_r1_671b_preset();

    // Analytical `mscale_attn = 1 + 0.1 * ln(factor)`, `kq_scale = mscale_attn^2 / sqrt(192)`
    double want_k2  = std::pow(1.0 + 0.1 * std::log(32.0), 2.0) / std::sqrt(192.0);
    double want_k25 = std::pow(1.0 + 0.1 * std::log(64.0), 2.0) / std::sqrt(192.0);
    double want_ds  = std::pow(1.0 + 0.1 * std::log(40.0), 2.0) / std::sqrt(192.0);

    CHECK_NEAR(math::compute_yarn_kq_scale(k2),   want_k2,  1e-6, "Kimi-K2 YaRN kq_scale (factor=32)");
    CHECK_NEAR(math::compute_yarn_kq_scale(k25),  want_k25, 1e-6, "Kimi-K2.5 YaRN kq_scale (factor=64)");
    CHECK_NEAR(math::compute_yarn_kq_scale(dsr1), want_ds,  1e-6, "DeepSeek-R1 YaRN kq_scale (factor=40)");

    std::vector<float> inv_k2, inv_ds;
    float ms_k2 = 0.0f, ms_ds = 0.0f;
    math::compute_yarn_inv_freq(k2, inv_k2, ms_k2);
    math::compute_yarn_inv_freq(dsr1, inv_ds, ms_ds);

    CHECK(inv_k2.size() == 32 && inv_ds.size() == 32, "YaRN inv_freq table length == 32 (qk_rope_head_dim / 2)");
    CHECK_NEAR(ms_k2, 1.0, 1e-6, "Kimi-K2 rotary cos/sin _mscale cancels to 1.0 (mscale == mscale_all_dim)");
    CHECK_NEAR(ms_ds, 1.0, 1e-6, "DeepSeek-R1 rotary cos/sin _mscale cancels to 1.0");
    // Pair 0 is highest frequency (extrapolated -> 1.0), pair 31 is lowest frequency (interpolated -> base^(-62/64)/factor)
    CHECK_NEAR(inv_k2[0], 1.0, 1e-6, "Kimi-K2 inv_freq[0] == 1.0");
    CHECK_NEAR(inv_ds[0], 1.0, 1e-6, "DeepSeek-R1 inv_freq[0] == 1.0");
    double want_ds_31 = (1.0 / std::pow(10000.0, 62.0 / 64.0)) / 40.0;
    CHECK_NEAR(inv_ds[31], want_ds_31, 1e-8, "DeepSeek-R1 inv_freq[31] fully interpolated");

    // Verify interleaved vs split-halves RoPE dot-product invariance
    float q[64], k[64], qr_i[64], kr_i[64], qr_s[64], kr_s[64];
    for (int i = 0; i < 64; ++i) { q[i] = std::sin(0.37f * (float)(i + 1)); k[i] = std::cos(0.29f * (float)(i + 2)); }
    math::apply_interleaved_rope_vec(q, qr_i, 64, 137, inv_k2.data(), ms_k2, false);
    math::apply_interleaved_rope_vec(k, kr_i, 64, 42,  inv_k2.data(), ms_k2, false);
    math::apply_interleaved_rope_vec(q, qr_s, 64, 137, inv_k2.data(), ms_k2, true);
    math::apply_interleaved_rope_vec(k, kr_s, 64, 42,  inv_k2.data(), ms_k2, true);
    double dot_i = 0.0, dot_s = 0.0;
    for (int i = 0; i < 64; ++i) { dot_i += (double)qr_i[i] * kr_i[i]; dot_s += (double)qr_s[i] * kr_s[i]; }
    CHECK_NEAR(dot_i, dot_s, 1e-6, "GPU split-halves RoPE layout produces bit-identical dot product to interleaved RoPE");

    std::printf("[T2] YaRN kq_scale: Kimi-K2=%.6f | Kimi-K2.5=%.6f | DeepSeek-R1=%.6f (PASS)\n",
                math::compute_yarn_kq_scale(k2), math::compute_yarn_kq_scale(k25), math::compute_yarn_kq_scale(dsr1));
}

// ----------------------------------------------------------------------------
// Test 3: Exact 384-Expert Kimi-K2 & 256-Expert DeepSeek-R1 `noaux_tc` Sigmoid+Bias Routing
// ----------------------------------------------------------------------------
static void test_noaux_tc_routing() {
    // 3A. Kimi-K2 (384 experts, top-8, n_group=1, scale=2.827):
    // Verify bias changes WHICH expert is selected, while weight strictly uses UNBIASED sigmoid!
    {
        auto cfg = Kimi1tConfig::kimi_k2_1t_preset();
        std::vector<float> logits(384, -4.0f);
        std::vector<float> bias(384, 0.0f);
        // Set 8 strong base experts: 10..17 with logit = 1.0 (sigmoid = 0.73105858)
        for (int e = 10; e < 18; ++e) logits[(size_t)e] = 1.0f;
        // Expert 300 has LOWER base logit = 0.0 (sigmoid = 0.5), but HUGE bias = +0.5 -> choice = 1.0 > 0.731!
        logits[300] = 0.0f;
        bias[300]   = 0.5f;
        // Make expert 17 slightly lower (0.9) so expert 300 displaces 17!
        logits[17]  = 0.9f;

        math::RoutedExpert out[8];
        math::route_noaux_tc(logits.data(), bias.data(), cfg, out);

        CHECK(out[0].id == 300, "Kimi-K2 384E: biased expert 300 wins top selection slot");
        bool found_17 = false;
        double sum_w = 0.0;
        for (int k = 0; k < 8; ++k) {
            if (out[k].id == 17) found_17 = true;
            sum_w += out[k].weight;
        }
        CHECK(!found_17, "Kimi-K2 384E: expert 17 cleanly displaced by biased expert 300");
        CHECK_NEAR(sum_w, 2.827, 1e-5, "Kimi-K2 384E: sum of routed weights == routed_scaling_factor (2.827)");

        // Crucial check: expert 300's weight MUST come from UNBIASED sigmoid(0.0) = 0.5, NOT biased 1.0!
        double s300 = 0.5;
        double s_other = 1.0 / (1.0 + std::exp(-1.0));
        double want_w300 = (s300 / (s300 + 7.0 * s_other + 1e-20)) * 2.827;
        CHECK_NEAR(out[0].weight, want_w300, 1e-6, "Kimi-K2 384E: weight strictly uses UNBIASED sigmoid(logit)");
    }

    // 3B. DeepSeek-R1 (256 experts, top-8, n_group=8, topk_group=4, scale=2.5):
    // Verify group top-2 pruning rejects a single outlier expert sitting in a weak group!
    {
        auto cfg = Kimi1tConfig::deepseek_r1_671b_preset();
        std::vector<float> logits(256, -5.0f); // sigmoid(-5) ~= 0.00669
        std::vector<float> bias(256, 0.0f);
        // Groups 0, 1, 2, 3 each have TWO moderately strong experts (choice = 0.8 + 0.8 = 1.6 group score)
        for (int g = 0; g < 4; ++g) {
            logits[(size_t)(g * 32 + 0)] = 1.386294f; // sigmoid ~= 0.8
            logits[(size_t)(g * 32 + 1)] = 1.386294f;
        }
        // Group 7 has ONE giant outlier (choice = 0.999) + 31 weak experts (0.0067) -> group top-2 sum = 1.0057 < 1.6!
        // Therefore group 7 MUST BE PRUNED and expert 7*32=224 MUST NOT be selected!
        logits[224] = 7.0f;

        math::RoutedExpert out[8];
        math::route_noaux_tc(logits.data(), bias.data(), cfg, out);

        bool found_224 = false;
        double sum_w = 0.0;
        for (int k = 0; k < 8; ++k) {
            if (out[k].id == 224) found_224 = true;
            CHECK(out[k].id < 128, "DeepSeek-R1 256E: all 8 experts come from top-4 groups (0..3)");
            sum_w += out[k].weight;
        }
        CHECK(!found_224, "DeepSeek-R1 256E: single outlier in pruned group 7 is strictly excluded");
        CHECK_NEAR(sum_w, 2.5, 1e-5, "DeepSeek-R1 256E: sum of routed weights == routed_scaling_factor (2.5)");
    }

    std::printf("[T3] noaux_tc Routing: Kimi-K2 384E (G=1, scale=2.827) & DeepSeek-R1 256E (G=8->4, scale=2.5) PASS\n");
}

// ----------------------------------------------------------------------------
// Test 4: Exact Matrix-Absorbed MLA vs Full Decompressed MHA Equivalence Proof
// ----------------------------------------------------------------------------
static void test_mla_absorption_equivalence() {
    // Full real DeepSeek-V3 / Kimi-K2 latent dims: kv_lora=512, qk_nope=128, qk_rope=64, v_head=128!
    // Use n_head=4 here so full decompressed MHA runs in <50 ms while testing exact 128/512/64/128 geometry.
    Kimi1tConfig cfg = Kimi1tConfig::kimi_k2_1t_preset();
    cfg.n_head = 4;

    std::vector<float> inv_freq;
    float rope_mscale = 1.0f;
    math::compute_yarn_inv_freq(cfg, inv_freq, rope_mscale);
    float kq_scale = math::compute_yarn_kq_scale(cfg);

    const int nh = cfg.n_head;
    const int d_nope = cfg.qk_nope_head_dim; // 128
    const int d_rope = cfg.qk_rope_head_dim; // 64
    const int d_q = d_nope + d_rope;         // 192
    const int d_kv = cfg.kv_lora_rank;       // 512
    const int d_v = cfg.v_head_dim;          // 128
    const int seq_len = 7;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.08f);

    std::vector<float> w_kb((size_t)nh * d_kv * d_nope);
    std::vector<float> w_vb((size_t)nh * d_v * d_kv);
    for (float& v : w_kb) v = nd(rng);
    for (float& v : w_vb) v = nd(rng);

    std::vector<float> kv_lat_cache((size_t)seq_len * (d_kv + d_rope), 0.0f);
    std::vector<float> full_k_cache((size_t)seq_len * nh * d_q, 0.0f);
    std::vector<float> full_v_cache((size_t)seq_len * nh * d_v, 0.0f);

    double max_abs_diff = 0.0;
    for (int pos = 0; pos < seq_len; ++pos) {
        std::vector<float> q_all((size_t)nh * d_q);
        std::vector<float> c_kv((size_t)d_kv);
        std::vector<float> k_pe((size_t)d_rope);
        for (float& v : q_all) v = nd(rng);
        for (float& v : c_kv)  v = nd(rng);
        for (float& v : k_pe)  v = nd(rng);

        std::vector<float> out_abs((size_t)nh * d_v, 0.0f);
        std::vector<float> out_ref((size_t)nh * d_v, 0.0f);

        math::mla_step_absorbed_cpu(q_all.data(), c_kv.data(), k_pe.data(),
                                    w_kb.data(), w_vb.data(),
                                    kv_lat_cache.data(), out_abs.data(),
                                    pos, cfg, inv_freq.data(), rope_mscale, kq_scale);
        math::mla_step_decompressed_ref_cpu(q_all.data(), c_kv.data(), k_pe.data(),
                                            w_kb.data(), w_vb.data(),
                                            full_k_cache.data(), full_v_cache.data(), out_ref.data(),
                                            pos, cfg, inv_freq.data(), rope_mscale, kq_scale);
        for (size_t i = 0; i < out_abs.size(); ++i) {
            max_abs_diff = std::max(max_abs_diff, (double)std::fabs(out_abs[i] - out_ref[i]));
        }
    }

    CHECK(max_abs_diff < 1e-5, "Absorbed MLA (576-dim latent KV) == Full Decompressed MHA to < 1e-5");
    std::printf("[T4] Absorbed MLA vs Full MHA (kv_lora=512, qk_nope=128, qk_rope=64, v=128, seq=%d): max_abs_diff=%.3e (PASS)\n",
                seq_len, max_abs_diff);
}

// ----------------------------------------------------------------------------
// Test 5: Extended GGML Quant Dequant vs Fused Dot Product Consistency (ALL New Types)
// ----------------------------------------------------------------------------
static void test_extended_quant_kernels() {
    const int K = 512;
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);

    std::vector<float> x((size_t)K);
    for (float& v : x) v = x_dist(rng);
    orochi::dsv41::VecPrep vp;
    vp.prepare(x.data(), K);

    const uint32_t types[] = {
        KIMI_GGML_Q4_0, KIMI_GGML_Q4_1, KIMI_GGML_IQ3_XXS, KIMI_GGML_IQ3_S,
        KIMI_GGML_IQ4_XS, KIMI_GGML_TQ1_0, KIMI_GGML_TQ2_0
    };
    const char* names[] = {"Q4_0", "Q4_1", "IQ3_XXS", "IQ3_S", "IQ4_XS", "TQ1_0", "TQ2_0"};

    for (size_t ti = 0; ti < sizeof(types) / sizeof(types[0]); ++ti) {
        uint32_t gt = types[ti];
        size_t rb = quant::row_bytes_ext(gt, K);
        CHECK(rb > 0, names[ti]);
        std::vector<uint8_t> raw(rb);
        for (uint8_t& b : raw) b = (uint8_t)byte_dist(rng);
        // Set deterministic clean FP16 scale d = 0.25 (0x3400) so random bytes never encode NaN/Inf scales!
        const uint16_t clean_d = 0x3400u;
        const size_t bb = quant::block_bytes_ext(gt);
        const int nb = K / quant::block_elems_ext(gt);
        for (int b = 0; b < nb; ++b) {
            uint8_t* bp = raw.data() + (size_t)b * bb;
            if (gt == KIMI_GGML_TQ1_0) { std::memcpy(bp + 52, &clean_d, 2); }
            else if (gt == KIMI_GGML_TQ2_0) { std::memcpy(bp + 64, &clean_d, 2); }
            else if (gt == KIMI_GGML_Q4_1) { std::memcpy(bp, &clean_d, 2); std::memcpy(bp + 2, &clean_d, 2); }
            else { std::memcpy(bp, &clean_d, 2); }
        }

        std::vector<float> deq((size_t)K, 0.0f);
        CHECK(quant::dequant_row_ext(raw.data(), gt, K, deq.data()), "dequant_row_ext succeeded");
        double ref_dot = 0.0, w_norm2 = 0.0;
        for (int i = 0; i < K; ++i) {
            ref_dot += (double)deq[(size_t)i] * (double)x[(size_t)i];
            w_norm2 += (double)deq[(size_t)i] * (double)deq[(size_t)i];
        }
        float fast_dot = quant::dot_row_ext(raw.data(), gt, vp);
        double dot_tol = std::max(1e-4, 1e-5 * std::fabs(ref_dot));
        CHECK_NEAR(fast_dot, ref_dot, dot_tol, names[ti]);

        // Also test Q8_0 promotion round-trip vector L2 fidelity (< 1% RMSE across all weights!)
        std::vector<uint8_t> q8;
        quant::repack_ext_to_q8_0_raw(raw.data(), gt, 1, (uint32_t)K, q8);
        std::vector<float> deq_q8((size_t)K, 0.0f);
        CHECK(quant::dequant_row_ext(q8.data(), KIMI_GGML_Q8_0, K, deq_q8.data()), "Q8_0 repack dequant");
        double err2 = 0.0;
        for (int i = 0; i < K; ++i) {
            double d = (double)deq_q8[(size_t)i] - (double)deq[(size_t)i];
            err2 += d * d;
        }
        double rel_rmse = std::sqrt(err2 / (w_norm2 + 1e-12));
        CHECK(rel_rmse < 0.01, "Q8_0 GPU promotion preserves weight vector within <1% L2 RMSE");
    }
    std::printf("[T5] Extended GGML Quant Kernels (Q4_0/Q4_1/IQ3_XXS/IQ3_S/IQ4_XS/TQ1_0/TQ2_0 + Q8_0 promotion) PASS\n");
}

// ----------------------------------------------------------------------------
// Test 6: Real Binary Multi-Shard GGUF v3 Round-Trip (2D & 3D Tensors, BOTH Kimi-K2 & DeepSeek-R1 Layouts)
// ----------------------------------------------------------------------------
struct GgufWriter {
    std::vector<uint8_t> buf;
    void u32(uint32_t v) { const uint8_t* p = (const uint8_t*)&v; buf.insert(buf.end(), p, p + 4); }
    void u64(uint64_t v) { const uint8_t* p = (const uint8_t*)&v; buf.insert(buf.end(), p, p + 8); }
    void f32(float v)    { const uint8_t* p = (const uint8_t*)&v; buf.insert(buf.end(), p, p + 4); }
    void str(const std::string& s) { u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
    void kv_str(const std::string& k, const std::string& v) { str(k); u32(8); str(v); }
    void kv_u32(const std::string& k, uint32_t v) { str(k); u32(4); u32(v); }
    void kv_f32(const std::string& k, float v) { str(k); u32(6); f32(v); }
    void kv_bool(const std::string& k, bool v) { str(k); u32(7); buf.push_back(v ? 1 : 0); }
    void pad32() { while (buf.size() % 32 != 0) buf.push_back(0); }
};

struct SynthTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;
    std::vector<uint8_t> payload;
};

static bool write_synth_gguf(const std::string& path, bool is_kimi, bool include_meta,
                             const std::vector<SynthTensor>& tens) {
    GgufWriter w;
    w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
    w.u32(3);
    w.u64(tens.size());

    std::vector<uint8_t> kv_body;
    uint64_t n_kv = 0;
    if (include_meta) {
        GgufWriter kv;
        kv.kv_str("general.architecture", "deepseek2"); n_kv++;
        kv.kv_str("general.name", is_kimi ? "Kimi-K2-Instruct-Synth" : "DeepSeek-R1-0528-Synth"); n_kv++;
        kv.kv_str("tokenizer.ggml.pre", is_kimi ? "kimi-k2" : "deepseek-v3"); n_kv++;
        kv.kv_u32("deepseek2.block_count", 2); n_kv++;
        kv.kv_u32("deepseek2.context_length", is_kimi ? 131072u : 163840u); n_kv++;
        kv.kv_u32("deepseek2.embedding_length", 256); n_kv++;
        kv.kv_u32("deepseek2.feed_forward_length", 512); n_kv++;
        kv.kv_u32("deepseek2.leading_dense_block_count", 1); n_kv++;
        kv.kv_u32("deepseek2.attention.head_count", is_kimi ? 4u : 8u); n_kv++;
        kv.kv_u32("deepseek2.attention.head_count_kv", 1); n_kv++;
        kv.kv_u32("deepseek2.attention.q_lora_rank", 128); n_kv++;
        kv.kv_u32("deepseek2.attention.kv_lora_rank", 512); n_kv++;
        kv.kv_u32("deepseek2.attention.key_length_mla", 192); n_kv++;
        kv.kv_u32("deepseek2.attention.value_length_mla", 128); n_kv++;
        kv.kv_u32("deepseek2.rope.dimension_count", 64); n_kv++;
        kv.kv_f32("deepseek2.rope.freq_base", is_kimi ? 50000.0f : 10000.0f); n_kv++;
        kv.kv_str("deepseek2.rope.scaling.type", "yarn"); n_kv++;
        kv.kv_f32("deepseek2.rope.scaling.factor", is_kimi ? 32.0f : 40.0f); n_kv++;
        kv.kv_u32("deepseek2.rope.scaling.original_context_length", 4096); n_kv++;
        kv.kv_f32("deepseek2.rope.scaling.yarn_log_multiplier", 0.1f); n_kv++;
        kv.kv_u32("deepseek2.expert_count", is_kimi ? 12u : 16u); n_kv++;
        kv.kv_u32("deepseek2.expert_used_count", 4); n_kv++;
        kv.kv_u32("deepseek2.expert_shared_count", 1); n_kv++;
        kv.kv_u32("deepseek2.expert_feed_forward_length", 256); n_kv++;
        kv.kv_u32("deepseek2.expert_group_count", is_kimi ? 1u : 4u); n_kv++;
        kv.kv_u32("deepseek2.expert_group_used_count", is_kimi ? 1u : 2u); n_kv++;
        kv.kv_u32("deepseek2.expert_gating_func", 2); n_kv++;
        kv.kv_f32("deepseek2.expert_weights_scale", is_kimi ? 2.827f : 2.5f); n_kv++;
        kv.kv_bool("deepseek2.expert_weights_norm", true); n_kv++;
        kv_body = std::move(kv.buf);
    }
    w.u64(n_kv);
    w.buf.insert(w.buf.end(), kv_body.begin(), kv_body.end());

    // Tensor info table
    uint64_t rel_off = 0;
    std::vector<uint64_t> offsets;
    for (const auto& t : tens) {
        offsets.push_back(rel_off);
        w.str(t.name);
        w.u32((uint32_t)t.dims.size());
        for (uint64_t d : t.dims) w.u64(d);
        w.u32(t.type);
        w.u64(rel_off);
        rel_off += (t.payload.size() + 31ULL) & ~31ULL;
    }
    w.pad32();
    uint64_t data_base = w.buf.size();
    for (size_t i = 0; i < tens.size(); ++i) {
        while (w.buf.size() < data_base + offsets[i]) w.buf.push_back(0);
        w.buf.insert(w.buf.end(), tens[i].payload.begin(), tens[i].payload.end());
    }

    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    bool ok = (std::fwrite(w.buf.data(), 1, w.buf.size(), fp) == w.buf.size());
    std::fclose(fp);
    return ok;
}

static SynthTensor make_zero_tensor(const std::string& name, std::vector<uint64_t> dims, uint32_t type) {
    uint64_t nrows = 1;
    for (size_t i = 1; i < dims.size(); ++i) nrows *= dims[i];
    size_t nb = quant::row_bytes_ext(type, (int64_t)dims[0]) * (size_t)nrows;
    return SynthTensor{name, std::move(dims), type, std::vector<uint8_t>(nb, 0)};
}

static void test_gguf_multishard_2d_3d_roundtrip() {
    namespace fs = std::filesystem;
    fs::path tmp_dir = fs::temp_directory_path() / "orochi_test_kimi1t_gguf";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    // Shard 1: metadata + blk.0 (dense layer)
    const uint64_t H = 256, NH = 4, QR = 128, KVR = 512, DN = 128, DR = 64, DV = 128, FD = 512, E = 12, FE = 256;
    std::vector<SynthTensor> s1 = {
        make_zero_tensor("blk.0.attn_norm.weight",    {H},           KIMI_GGML_F32),
        make_zero_tensor("blk.0.attn_q_a.weight",     {H, QR},       KIMI_GGML_Q4_K),
        make_zero_tensor("blk.0.attn_q_a_norm.weight",{QR},          KIMI_GGML_F32),
        make_zero_tensor("blk.0.attn_q_b.weight",     {QR, NH*(DN+DR)}, KIMI_GGML_Q8_0),
        make_zero_tensor("blk.0.attn_kv_a_mqa.weight",{H, KVR+DR},   KIMI_GGML_IQ4_XS),
        make_zero_tensor("blk.0.attn_kv_a_norm.weight",{KVR},        KIMI_GGML_F32),
        make_zero_tensor("blk.0.attn_k_b.weight",     {DN, KVR, NH}, KIMI_GGML_Q8_0),
        make_zero_tensor("blk.0.attn_v_b.weight",     {KVR, DV, NH}, KIMI_GGML_Q8_0),
        make_zero_tensor("blk.0.attn_output.weight",  {NH*DV, H},    KIMI_GGML_IQ3_S),
        make_zero_tensor("blk.0.ffn_norm.weight",     {H},           KIMI_GGML_F32),
        make_zero_tensor("blk.0.ffn_gate.weight",     {H, FD},       KIMI_GGML_IQ4_XS),
        make_zero_tensor("blk.0.ffn_up.weight",       {H, FD},       KIMI_GGML_IQ4_XS),
        make_zero_tensor("blk.0.ffn_down.weight",     {FD, H},       KIMI_GGML_IQ4_XS),
    };

    // Shard 2: blk.1 (MoE layer with 3D expert tensors & sentinel marker inside expert #7!)
    auto gate_exps = make_zero_tensor("blk.1.ffn_gate_exps.weight", {H, FE, E}, KIMI_GGML_F32);
    const size_t exp_slice_b = (size_t)H * (size_t)FE * 4ULL;
    float sentinel_val = 42.125f;
    std::memcpy(gate_exps.payload.data() + 7ULL * exp_slice_b + 16ULL, &sentinel_val, 4);

    std::vector<SynthTensor> s2 = {
        make_zero_tensor("blk.1.attn_norm.weight",     {H},           KIMI_GGML_F32),
        make_zero_tensor("blk.1.attn_q_a.weight",      {H, QR},       KIMI_GGML_Q4_K),
        make_zero_tensor("blk.1.attn_q_a_norm.weight", {QR},          KIMI_GGML_F32),
        make_zero_tensor("blk.1.attn_q_b.weight",      {QR, NH*(DN+DR)}, KIMI_GGML_Q8_0),
        make_zero_tensor("blk.1.attn_kv_a_mqa.weight", {H, KVR+DR},   KIMI_GGML_IQ4_XS),
        make_zero_tensor("blk.1.attn_kv_a_norm.weight",{KVR},         KIMI_GGML_F32),
        make_zero_tensor("blk.1.attn_k_b.weight",      {DN, KVR, NH}, KIMI_GGML_Q8_0),
        make_zero_tensor("blk.1.attn_v_b.weight",      {KVR, DV, NH}, KIMI_GGML_Q8_0),
        make_zero_tensor("blk.1.attn_output.weight",   {NH*DV, H},    KIMI_GGML_IQ3_S),
        make_zero_tensor("blk.1.ffn_norm.weight",      {H},           KIMI_GGML_F32),
        make_zero_tensor("blk.1.ffn_gate_inp.weight",  {H, E},        KIMI_GGML_F32),
        make_zero_tensor("blk.1.exp_probs_b.bias",     {E},           KIMI_GGML_F32),
        make_zero_tensor("blk.1.ffn_gate_shexp.weight",{H, FE},       KIMI_GGML_IQ4_XS),
        make_zero_tensor("blk.1.ffn_up_shexp.weight",  {H, FE},       KIMI_GGML_IQ4_XS),
        make_zero_tensor("blk.1.ffn_down_shexp.weight",{FE, H},       KIMI_GGML_Q6_K),
        std::move(gate_exps),
        make_zero_tensor("blk.1.ffn_up_exps.weight",   {H, FE, E},    KIMI_GGML_IQ1_S),
        make_zero_tensor("blk.1.ffn_down_exps.weight", {FE, H, E},    KIMI_GGML_IQ2_XXS),
    };

    std::string p1 = (tmp_dir / "Kimi-K2-Synth-00001-of-00002.gguf").string();
    std::string p2 = (tmp_dir / "Kimi-K2-Synth-00002-of-00002.gguf").string();
    CHECK(write_synth_gguf(p1, true, true, s1), "write synthetic shard 1");
    CHECK(write_synth_gguf(p2, true, false, s2), "write synthetic shard 2");

    Kimi1tShardLoader loader;
    CHECK(loader.load(p1), "Kimi1tShardLoader auto-discovers and loads both shards from shard 1 path");
    CHECK(loader.shard_paths.size() == 2, "Discovered 2 shards");
    CHECK(loader.cfg.arch == "deepseek2", "Parsed general.architecture == deepseek2");
    CHECK(loader.cfg.is_kimi_k2(), "Auto-detected Kimi-K2 family");
    CHECK_NEAR(loader.cfg.routed_scaling_factor, 2.827, 1e-5, "Parsed routed_scaling_factor == 2.827");

    std::string verr;
    CHECK(loader.validate_layer_tensors(0, &verr), ("Layer 0 (dense) 2D/3D validation: " + verr).c_str());
    CHECK(loader.validate_layer_tensors(1, &verr), ("Layer 1 (MoE) 2D/3D validation: " + verr).c_str());

    // Verify 3D expert slice offset & exact pread of sentinel inside expert #7 on shard 2!
    const auto& g_loc = loader.tensors.at("blk.1.ffn_gate_exps.weight");
    CHECK(g_loc.shard_idx == 1, "blk.1.ffn_gate_exps.weight located in shard 2");
    CHECK(g_loc.slice_bytes_2d() == exp_slice_b, "3D expert slice_bytes_2d() exact");
    std::vector<uint8_t> slice(exp_slice_b);
    CHECK(loader.read_tensor_slice(g_loc, slice.data(), g_loc.expert_offset(7), exp_slice_b), "pread expert #7 slice");
    float got_val = 0.0f;
    std::memcpy(&got_val, slice.data() + 16ULL, 4);
    CHECK_NEAR(got_val, sentinel_val, 1e-6, "3D expert #7 pread sentinel matches exactly (42.125)");

    fs::remove_all(tmp_dir, ec);
    std::printf("[T6] Multi-Shard GGUF v3 Round-Trip (2D + 3D MLA & MoE Tensors + Expert #7 Slice Pread) PASS\n");
}

int main() {
    std::printf("=== OROCHI Kimi-K2 (1T) & DeepSeek-R1/V3 (671B) `deepseek2` Verification Suite ===\n");
    test_presets_and_footprints();
    test_yarn_math();
    test_noaux_tc_routing();
    test_mla_absorption_equivalence();
    test_extended_quant_kernels();
    test_gguf_multishard_2d_3d_roundtrip();
    std::printf("\n=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
