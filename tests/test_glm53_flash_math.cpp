// test_glm53_flash_math.cpp — Standalone Unit & Numerical Equivalence Suite for GLM-5.3-Flash (321B-A18B, glm5-next)
//
// Verifies:
//   1. Binary GGUF v3 header parsing (`glm5-next.*` scalar + array metadata: 46 blocks -> 45 trunk + 1 NextN/MTP,
//      34 KDA + 11 NoPE-MLA schedule, swiglu_clamp_exp/shexp=10.0, kda.head_dim=128, kda.gate_lower_bound=-5.0,
//      kpool=4, top_k=2048, mHC-4 Sinkhorn-20 hc_eps=1e-6) + non-glm5-next rejection
//   2. Full 45-layer tensor manifest & GGML shape validation (34 KDA + 11 NoPE-MLA + K-Pool + mHC-4 + 3 Dense + 42 MoE + blk.45 MTP skip)
//   3. Exact GGML Clamped SwiGLU (`gate = min(g, 10.0)`, `up = clamp(u, -10.0, 10.0)`, asymmetric lower gate check!)
//   4. Exact mHC-4 Sinkhorn-20 doubly-stochastic manifold (rows & cols sum to 1.0), pre-collapse, post-update, and final 4-stream mean
//   5. Exact KDA (Kimi Delta Attention) multi-step numerical equivalence: causal conv1d K=4 + SiLU, FLA L2 norm (1e-6),
//      channel-wise decay `gate_lower_bound * sigmoid(-(g_lin * ssm_a))` on K-axis vs explicit full matrix recurrence,
//      `1/sqrt(128)` scale, and `RMSNorm(o) * sigmoid(g2)` (verifying sigmoid != SiLU)
//   6. Mathematical equivalence proof: Absorbed NoPE-MLA (`W_k_b [256,512,64]`, `W_v_b [512,256,64]`, zero RoPE) == Unabsorbed MHA
//   7. Exact K-Pool Lightning Indexer: 4-token softmax+APE compression, FP16 pool scoring `ReLU(q·k_pool)*w/64`,
//      top-512 pools (2048 tokens) + always-select tail (`seq_len % 4`) needle-in-a-haystack recall at seq_len=5003
//   8. Exact MoE sigmoid noaux_tc router (`E=288, K=8, scale=2.5, norm_topk_prob=true`)
//   9. Exact GGML `IQ3_XXS` (type 18), `IQ3_S` (type 21), `IQ4_XS` (type 23) dequantization & dot-product verification
//  10. Exact GLM-5.3-Flash chat template, stop tokens (154820/154827/154829), and 321B memory plan sanity check
//
// Build & run with ASan + UBSan:
//   clang++ -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc \
//       tests/test_glm53_flash_math.cpp -o /tmp/test_glm53_flash_math && /tmp/test_glm53_flash_math

#include "engine/glm53_config_and_math.hpp"
#include "engine/iq_quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                                    \
    do {                                                                                         \
        const float _va = (a);                                                                   \
        const float _vb = (b);                                                                   \
        if (!std::isfinite(_va) || !std::isfinite(_vb) || std::fabs(_va - _vb) > (eps)) {        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%.7g) != %s (%.7g) within %.2g\n",           \
                         __FILE__, __LINE__, #a, (double)_va, #b, (double)_vb, (double)(eps));   \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

struct GgufWriter {
    std::vector<uint8_t> buf;
    void wr_raw(const void* p, size_t n) {
        size_t o = buf.size();
        buf.resize(o + n);
        std::memcpy(buf.data() + o, p, n);
    }
    void wr_u32(uint32_t v) { wr_raw(&v, 4); }
    void wr_u64(uint64_t v) { wr_raw(&v, 8); }
    void wr_f32(float v)    { wr_raw(&v, 4); }
    void wr_u8(uint8_t v)   { wr_raw(&v, 1); }
    void wr_str(const std::string& s) { wr_u64(s.size()); wr_raw(s.data(), s.size()); }

    void kv_str(const std::string& k, const std::string& v) { wr_str(k); wr_u32(8); wr_str(v); }
    void kv_u32(const std::string& k, uint32_t v)           { wr_str(k); wr_u32(4); wr_u32(v); }
    void kv_f32(const std::string& k, float v)              { wr_str(k); wr_u32(6); wr_f32(v); }
    void kv_bool(const std::string& k, bool v)              { wr_str(k); wr_u32(7); wr_u8(v ? 1 : 0); }
    void kv_u32_arr(const std::string& k, const std::vector<uint32_t>& a) {
        wr_str(k); wr_u32(9); wr_u32(4); wr_u64(a.size());
        for (uint32_t x : a) wr_u32(x);
    }
    void kv_f32_arr(const std::string& k, const std::vector<float>& a) {
        wr_str(k); wr_u32(9); wr_u32(6); wr_u64(a.size());
        for (float x : a) wr_f32(x);
    }
};

std::string write_synthetic_glm53_gguf(const std::string& arch_name, const std::string& path) {
    GgufWriter body;
    uint64_t n_kv = 0;
    auto add_str     = [&](const std::string& k, const std::string& v) { body.kv_str(k, v); ++n_kv; };
    auto add_u32     = [&](const std::string& k, uint32_t v)           { body.kv_u32(k, v); ++n_kv; };
    auto add_f32     = [&](const std::string& k, float v)              { body.kv_f32(k, v); ++n_kv; };
    auto add_bool    = [&](const std::string& k, bool v)               { body.kv_bool(k, v); ++n_kv; };
    auto add_u32_arr = [&](const std::string& k, const std::vector<uint32_t>& a) { body.kv_u32_arr(k, a); ++n_kv; };
    auto add_f32_arr = [&](const std::string& k, const std::vector<float>& a)    { body.kv_f32_arr(k, a); ++n_kv; };

    std::vector<uint32_t> hkv(46, 0);
    for (int i = 3; i < 45; i += 4) hkv[i] = 1;
    hkv[45] = 1;
    std::vector<float> clamp10(46, 10.0f);

    add_str    ("general.architecture",                            arch_name);
    add_u32    ("glm5-next.block_count",                           46);
    add_u32    ("glm5-next.nextn_predict_layers",                  1);
    add_u32    ("glm5-next.leading_dense_block_count",             3);
    add_u32    ("glm5-next.context_length",                        1048576);
    add_u32    ("glm5-next.embedding_length",                      4096);
    add_u32    ("glm5-next.feed_forward_length",                   12288);
    add_u32    ("glm5-next.expert_feed_forward_length",            2048);
    add_u32    ("glm5-next.expert_shared_feed_forward_length",     2048);
    add_u32    ("glm5-next.expert_shared_count",                   1);
    add_u32    ("glm5-next.expert_count",                          288);
    add_u32    ("glm5-next.expert_used_count",                     8);
    add_u32    ("glm5-next.expert_group_count",                    1);
    add_u32    ("glm5-next.expert_group_used_count",               1);
    add_u32    ("glm5-next.expert_gating_func",                    2);
    add_f32    ("glm5-next.expert_weights_scale",                  2.5f);
    add_bool   ("glm5-next.expert_weights_norm",                   true);
    add_f32_arr("glm5-next.swiglu_clamp_exp",                      clamp10);
    add_f32_arr("glm5-next.swiglu_clamp_shexp",                    clamp10);
    add_u32    ("glm5-next.attention.head_count",                  64);
    add_u32_arr("glm5-next.attention.head_count_kv",               hkv);
    add_u32    ("glm5-next.attention.q_lora_rank",                 1536);
    add_u32    ("glm5-next.attention.kv_lora_rank",                512);
    add_u32    ("glm5-next.attention.key_length",                  512);
    add_u32    ("glm5-next.attention.value_length",                512);
    add_u32    ("glm5-next.attention.key_length_mla",              256);
    add_u32    ("glm5-next.attention.value_length_mla",            256);
    add_u32    ("glm5-next.rope.dimension_count",                  0);
    add_f32    ("glm5-next.attention.layer_norm_rms_epsilon",      1e-5f);
    add_f32    ("glm5-next.attention.layer_norm_epsilon",          1e-6f);
    add_u32    ("glm5-next.ssm.conv_kernel",                       4);
    add_u32    ("glm5-next.kda.head_dim",                          128);
    add_f32    ("glm5-next.kda.gate_lower_bound",                  -5.0f);
    add_u32    ("glm5-next.attention.indexer.head_count",          32);
    add_u32    ("glm5-next.attention.indexer.key_length",          128);
    add_u32    ("glm5-next.attention.indexer.top_k",               2048);
    add_u32    ("glm5-next.attention.indexer.kpool",               4);
    add_bool   ("glm5-next.attention.indexer.kpool_select_tail",   true);
    add_u32    ("glm5-next.hyper_connection.count",                4);
    add_u32    ("glm5-next.hyper_connection.sinkhorn_iterations",  20);
    add_f32    ("glm5-next.hyper_connection.epsilon",              1e-6f);
    add_u32    ("glm5-next.vocab_size",                            154880);
    add_u32    ("tokenizer.ggml.bos_token_id",                     154822);
    add_u32    ("tokenizer.ggml.eos_token_id",                     154820);
    add_u32    ("tokenizer.ggml.padding_token_id",                 154820);
    add_u32    ("tokenizer.ggml.eot_token_id",                     154827);
    add_u32    ("tokenizer.ggml.eom_token_id",                     154829);

    GgufWriter hdr;
    hdr.wr_raw("GGUF", 4);
    hdr.wr_u32(3);
    hdr.wr_u64(0);
    hdr.wr_u64(n_kv);
    hdr.wr_raw(body.buf.data(), body.buf.size());

    std::ofstream f(path, std::ios::binary);
    f.write((const char*)hdr.buf.data(), (std::streamsize)hdr.buf.size());
    f.close();
    return path;
}

void test_gguf_metadata_parsing() {
    using namespace orochi::glm53;
    std::string p_ok = write_synthetic_glm53_gguf("glm5-next", "/tmp/test_glm53_meta_ok.gguf");
    Glm53Config cfg{};
    cfg.block_count = 0; cfg.n_layer = 0; cfg.n_embd = 0; cfg.n_expert = 0;
    cfg.kda_gate_lower_bound = 0.0f; cfg.indexer_kpool = 0; cfg.hc_mult = 0;

    CHECK(parse_glm53_gguf_meta(p_ok, cfg));
    CHECK(cfg.arch == "glm5-next");
    CHECK(cfg.block_count == 46);
    CHECK(cfg.nextn_predict_layers == 1);
    CHECK(cfg.n_layer == 45);
    CHECK(cfg.leading_dense == 3);
    CHECK(cfg.context_length == 1048576);
    CHECK(cfg.n_embd == 4096);
    CHECK(cfg.n_ff_dense == 12288);
    CHECK(cfg.n_ff_exp == 2048);
    CHECK(cfg.n_ff_shexp == 2048);
    CHECK(cfg.n_expert == 288);
    CHECK(cfg.n_expert_used == 8);
    CHECK(cfg.n_head == 64);
    CHECK(cfg.q_lora_rank == 1536);
    CHECK(cfg.kv_lora_rank == 512);
    CHECK(cfg.qk_head_dim == 256);
    CHECK(cfg.qk_rope_dim == 0);
    CHECK(cfg.v_head_dim == 256);
    CHECK(cfg.ssm_conv_kernel == 4);
    CHECK(cfg.kda_head_dim == 128);
    CHECK_NEAR(cfg.kda_gate_lower_bound, -5.0f, 1e-6f);
    CHECK(cfg.indexer_n_head == 32);
    CHECK(cfg.indexer_head_dim == 128);
    CHECK(cfg.indexer_top_k == 2048);
    CHECK(cfg.indexer_kpool == 4);
    CHECK(cfg.indexer_kpool_select_tail == true);
    CHECK(cfg.hc_mult == 4);
    CHECK(cfg.hc_sinkhorn_iters == 20);
    CHECK_NEAR(cfg.hc_eps, 1e-6f, 1e-10f);
    CHECK_NEAR(cfg.rms_eps, 1e-5f, 1e-9f);
    CHECK_NEAR(cfg.layer_norm_eps, 1e-6f, 1e-10f);
    CHECK_NEAR(cfg.exp_swiglu_limit(0), 10.0f, 1e-6f);
    CHECK_NEAR(cfg.shexp_swiglu_limit(44), 10.0f, 1e-6f);
    CHECK(cfg.count_kda_layers() == 34);
    CHECK(cfg.count_dsa_layers() == 11);
    CHECK(cfg.is_kda_layer(0) && cfg.is_kda_layer(2) && cfg.is_dsa_layer(3));
    CHECK(cfg.is_dsa_layer(43) && cfg.is_kda_layer(44));
    CHECK(cfg.max_sparse_sel() == 2051);

    std::string p_bad = write_synthetic_glm53_gguf("glm-dsa", "/tmp/test_glm53_meta_bad.gguf");
    Glm53Config cfg_bad{};
    CHECK(!parse_glm53_gguf_meta(p_bad, cfg_bad));
    std::remove(p_ok.c_str());
    std::remove(p_bad.c_str());
}

void test_tensor_manifest_and_shapes() {
    using namespace orochi::glm53;
    Glm53Config cfg;
    cfg.init_default_schedules();
    auto expected = expected_glm53_tensors(cfg);

    std::unordered_map<std::string, std::vector<int64_t>> found;
    for (const auto& e : expected) found[e.name] = e.dims;
    // Also test 4D conv1d trailing dim=1 compatibility and blk.45 MTP tolerance
    found["blk.0.ssm_conv1d_q.weight"] = {4, 1, 8192, 1};
    found["blk.45.nextn.eh_proj.weight"] = {8192, 4096};
    found["blk.45.nextn.enorm.weight"]   = {4096};
    found["blk.45.nextn.hnorm.weight"]   = {4096};

    // Spot check verified shapes from live unsloth/GLM-5.3-Flash-GGUF shard 2
    CHECK(found["blk.0.attn_q.weight"]                  == std::vector<int64_t>({4096, 8192}));
    CHECK(found["blk.0.ssm_f_a.weight"]                 == std::vector<int64_t>({4096, 128}));
    CHECK(found["blk.0.ssm_f_b.weight"]                 == std::vector<int64_t>({128, 8192}));
    CHECK(found["blk.0.ssm_g_a.weight"]                 == std::vector<int64_t>({4096, 128}));
    CHECK(found["blk.0.ssm_g_b.weight"]                 == std::vector<int64_t>({128, 8192}));
    CHECK(found["blk.0.ssm_beta.weight"]                == std::vector<int64_t>({4096, 64}));
    CHECK(found["blk.0.ssm_a"]                          == std::vector<int64_t>({64}));
    CHECK(found["blk.0.ssm_dt.bias"]                    == std::vector<int64_t>({8192}));
    CHECK(found["blk.0.hc_attn_fn.weight"]              == std::vector<int64_t>({16384, 24}));
    CHECK(found["blk.3.attn_k_b.weight"]                == std::vector<int64_t>({256, 512, 64}));
    CHECK(found["blk.3.attn_v_b.weight"]                == std::vector<int64_t>({512, 256, 64}));
    CHECK(found["blk.3.attn_kv_a_mqa.weight"]           == std::vector<int64_t>({4096, 512}));
    CHECK(found["blk.3.attn_q_a.weight"]                == std::vector<int64_t>({4096, 1536}));
    CHECK(found["blk.3.indexer_compressor_ape.weight"]  == std::vector<int64_t>({128, 4}));
    CHECK(found["blk.3.indexer_compressor_gate.weight"] == std::vector<int64_t>({4096, 128}));
    CHECK(found["blk.3.ffn_gate_exps.weight"]           == std::vector<int64_t>({4096, 2048, 288}));
    CHECK(found["blk.3.ffn_down_exps.weight"]           == std::vector<int64_t>({2048, 4096, 288}));

    std::string err;
    CHECK(validate_glm53_tensor_shapes(cfg, found, &err));

    auto bad_shape = found;
    bad_shape["blk.3.attn_k_b.weight"] = {192, 512, 64}; // GLM-5 shape must fail on GLM-5.3-Flash!
    CHECK(!validate_glm53_tensor_shapes(cfg, bad_shape, &err));

    auto missing = found;
    missing.erase("blk.3.indexer_compressor_ape.weight");
    CHECK(!validate_glm53_tensor_shapes(cfg, missing, &err));
}

void test_clamped_swiglu() {
    using namespace orochi::glm53;
    // Exact ggml_compute_forward_swiglu_clamp_f32: gate = min(g, 10), up = clamp(u, -10, 10)
    float y_hi = swiglu_clamp_f32(25.0f, 30.0f, 10.0f);
    float ref_hi = (10.0f / (1.0f + std::exp(-10.0f))) * 10.0f;
    CHECK_NEAR(y_hi, ref_hi, 1e-5f);

    float y_neg_up = swiglu_clamp_f32(5.0f, -50.0f, 10.0f);
    float ref_neg_up = (5.0f / (1.0f + std::exp(-5.0f))) * (-10.0f);
    CHECK_NEAR(y_neg_up, ref_neg_up, 1e-5f);

    // Negative gate is NOT clamped to -10 (only upper-clamped at +10)!
    float y_neg_g = swiglu_clamp_f32(-20.0f, 3.0f, 10.0f);
    float ref_neg_g = (-20.0f / (1.0f + std::exp(20.0f))) * 3.0f;
    CHECK_NEAR(y_neg_g, ref_neg_g, 1e-9f);
}

void test_mhc4_sinkhorn_and_streams() {
    using namespace orochi::glm53;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    float raw_mix[24], hc_scale[3] = {0.7f, 0.9f, 1.3f}, hc_base[24];
    for (int i = 0; i < 24; ++i) { raw_mix[i] = dist(rng); hc_base[i] = 0.25f * dist(rng); }

    Mhc4MixState st{};
    mhc4_compute_mixes(raw_mix, hc_scale, hc_base, 1e-6f, 20, st);

    for (int h = 0; h < 4; ++h) {
        CHECK(st.pre[h] >= 1e-6f && st.pre[h] <= 1.0f + 1e-5f);
        CHECK(st.post[h] >= 0.0f && st.post[h] <= 2.0f + 1e-5f);
    }
    // Verify Birkhoff polytope doubly-stochastic property: every row and every column sums to ~1.0!
    for (int src = 0; src < 4; ++src) {
        float rsum = 0.0f;
        for (int dst = 0; dst < 4; ++dst) {
            CHECK(st.comb[dst + 4 * src] > 0.0f);
            rsum += st.comb[dst + 4 * src];
        }
        CHECK_NEAR(rsum, 1.0f, 1e-4f);
    }
    for (int dst = 0; dst < 4; ++dst) {
        float csum = 0.0f;
        for (int src = 0; src < 4; ++src) csum += st.comb[dst + 4 * src];
        CHECK_NEAR(csum, 1.0f, 1e-4f);
    }

    // Verify pre-collapse, post-update (with sub=0 preserves total stream sum because comb is doubly stochastic!), and final mean
    const int H = 64;
    std::vector<float> inpl(4 * H), cur(H), sub(H, 0.0f), out4(4 * H), mean_before(H), mean_after(H);
    for (int i = 0; i < 4 * H; ++i) inpl[i] = dist(rng);
    mhc4_pre_collapse(inpl.data(), st.pre, cur.data(), H);
    for (int i = 0; i < H; ++i) {
        float ref = inpl[i] * st.pre[0] + inpl[H + i] * st.pre[1] + inpl[2 * H + i] * st.pre[2] + inpl[3 * H + i] * st.pre[3];
        CHECK_NEAR(cur[i], ref, 1e-5f);
    }
    mhc4_final_mean(inpl.data(), mean_before.data(), H);
    mhc4_post_update(sub.data(), inpl.data(), st.post, st.comb, out4.data(), H);
    mhc4_final_mean(out4.data(), mean_after.data(), H);
    // Doubly stochastic mixing with sub=0 MUST conserve the 4-stream mean!
    for (int i = 0; i < H; ++i) CHECK_NEAR(mean_after[i], mean_before[i], 2e-4f);
}

void test_kda_channelwise_recurrence_equivalence() {
    using namespace orochi::glm53;
    // Compare kda_recurrent_head_step_f32 (with conv1d + decay gate + L2 norm + sigmoid gate)
    // against an independent double-precision explicit matrix reference across T=8 tokens!
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int D = 128;
    const int T = 8;
    const float gate_lb = -5.0f;
    const float ssm_a_h = -1.35f; // -exp(A_log)
    const float rms_eps = 1e-5f;

    std::vector<float> conv_wq(D * 4), conv_wk(D * 4), conv_wv(D * 4);
    std::vector<float> dt_bias(D), ssm_norm(D);
    for (int i = 0; i < D * 4; ++i) { conv_wq[i] = dist(rng); conv_wk[i] = dist(rng); conv_wv[i] = dist(rng); }
    for (int i = 0; i < D; ++i) { dt_bias[i] = dist(rng); ssm_norm[i] = 0.8f + 0.4f * std::fabs(dist(rng)); }

    std::vector<float> st_q(D * 4, 0.0f), st_k(D * 4, 0.0f), st_v(D * 4, 0.0f);
    std::vector<float> S_fast(D * D, 0.0f);
    std::vector<double> S_ref(D * D, 0.0);

    // Also maintain an explicit sliding buffer for conv1d reference
    std::vector<std::vector<float>> raw_q(T, std::vector<float>(D));
    std::vector<std::vector<float>> raw_k(T, std::vector<float>(D));
    std::vector<std::vector<float>> raw_v(T, std::vector<float>(D));

    for (int t = 0; t < T; ++t) {
        std::vector<float> g_lin(D), g2(D);
        for (int i = 0; i < D; ++i) {
            raw_q[t][i] = dist(rng);
            raw_k[t][i] = dist(rng);
            raw_v[t][i] = dist(rng);
            g_lin[i] = dist(rng);
            g2[i]    = dist(rng);
        }
        float beta_raw = dist(rng);
        float beta = 1.0f / (1.0f + std::exp(-beta_raw));

        // 1. Fast path
        std::vector<float> qc(D), kc(D), vc(D), g_log(D), out_fast(D);
        kda_conv1d_step_f32(raw_q[t].data(), conv_wq.data(), st_q.data(), qc.data(), D, 4);
        kda_conv1d_step_f32(raw_k[t].data(), conv_wk.data(), st_k.data(), kc.data(), D, 4);
        kda_conv1d_step_f32(raw_v[t].data(), conv_wv.data(), st_v.data(), vc.data(), D, 4);
        for (int i = 0; i < D; ++i) {
            g_log[i] = kda_decay_gate_f32(g_lin[i], dt_bias[i], ssm_a_h, gate_lb);
            CHECK(g_log[i] <= 0.0f && g_log[i] >= gate_lb - 1e-6f);
        }
        kda_recurrent_head_step_f32(S_fast.data(), qc.data(), kc.data(), vc.data(),
                                    g_log.data(), beta, g2.data(), ssm_norm.data(), out_fast.data(), D, rms_eps);

        // 2. Independent double-precision reference (explicit causal conv1d + diag(exp(g)) * S)
        std::vector<double> q_ref(D), k_ref(D), v_ref(D);
        for (int c = 0; c < D; ++c) {
            double aq = 0.0, ak = 0.0, av = 0.0;
            for (int k = 0; k < 4; ++k) {
                int src_t = t - (3 - k);
                if (src_t >= 0) {
                    aq += (double)raw_q[src_t][c] * (double)conv_wq[c * 4 + k];
                    ak += (double)raw_k[src_t][c] * (double)conv_wk[c * 4 + k];
                    av += (double)raw_v[src_t][c] * (double)conv_wv[c * 4 + k];
                }
            }
            q_ref[c] = aq / (1.0 + std::exp(-aq));
            k_ref[c] = ak / (1.0 + std::exp(-ak));
            v_ref[c] = av / (1.0 + std::exp(-av));
        }
        double qn2 = 1e-6, kn2 = 1e-6;
        for (int i = 0; i < D; ++i) { qn2 += q_ref[i] * q_ref[i]; kn2 += k_ref[i] * k_ref[i]; }
        for (int i = 0; i < D; ++i) { q_ref[i] /= std::sqrt(qn2); k_ref[i] /= std::sqrt(kn2); }

        // S = diag(exp(g)) * S
        for (int i = 0; i < D; ++i) {
            double dec = std::exp((double)gate_lb / (1.0 + std::exp((double)(g_lin[i] + dt_bias[i]) * (double)ssm_a_h)));
            for (int j = 0; j < D; ++j) S_ref[(size_t)i * D + j] *= dec;
        }
        // S += k * (beta * (v - S^T k))^T
        std::vector<double> d_ref(D);
        for (int j = 0; j < D; ++j) {
            double vp = 0.0;
            for (int i = 0; i < D; ++i) vp += S_ref[(size_t)i * D + j] * k_ref[i];
            d_ref[j] = (double)beta * (v_ref[j] - vp);
        }
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j)
                S_ref[(size_t)i * D + j] += k_ref[i] * d_ref[j];

        std::vector<double> o_ref(D);
        double o_ss = 0.0;
        for (int j = 0; j < D; ++j) {
            double acc = 0.0;
            for (int i = 0; i < D; ++i) acc += S_ref[(size_t)i * D + j] * q_ref[i];
            o_ref[j] = acc / std::sqrt((double)D);
            o_ss += o_ref[j] * o_ref[j];
        }
        double inv_rms = 1.0 / std::sqrt(o_ss / (double)D + (double)rms_eps);
        for (int j = 0; j < D; ++j) {
            double want = (o_ref[j] * inv_rms * (double)ssm_norm[j]) / (1.0 + std::exp(-(double)g2[j]));
            CHECK_NEAR(out_fast[j], (float)want, 1e-5f);
        }
    }
}

void test_nope_mla_absorbed_vs_unabsorbed() {
    // Prove Absorbed NoPE-MLA (GGML attn_k_b [256, 512], attn_v_b [512, 256], zero RoPE) == Unabsorbed MHA!
    std::mt19937 rng(2027);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    const int qk_hd = 256;
    const int lora  = 512;
    const int vd    = 256;
    const int T     = 24;
    const float scale = 1.0f / std::sqrt((float)qk_hd);

    std::vector<float> q(qk_hd);
    std::vector<float> C(T * lora);
    std::vector<float> Wkb(lora * qk_hd); // GGML [ne0=256, ne1=512]: row r has 256 elems
    std::vector<float> Wvb(vd * lora);    // GGML [ne0=512, ne1=256]: row v has 512 elems
    for (float& x : q)   x = dist(rng);
    for (float& x : C)   x = dist(rng);
    for (float& x : Wkb) x = dist(rng);
    for (float& x : Wvb) x = dist(rng);

    // 1. Unabsorbed MHA: K_t = W_k_b^T @ c_t (dim 256), V_t = W_v_b @ c_t (dim 256)
    std::vector<float> scores_ref(T), V_ref(T * vd, 0.0f);
    for (int t = 0; t < T; ++t) {
        const float* ct = C.data() + (size_t)t * lora;
        double dot_qk = 0.0;
        for (int d = 0; d < qk_hd; ++d) {
            double k_td = 0.0;
            for (int r = 0; r < lora; ++r) k_td += (double)Wkb[(size_t)r * qk_hd + d] * (double)ct[r];
            dot_qk += (double)q[d] * k_td;
        }
        scores_ref[t] = (float)(dot_qk * scale);
        for (int v = 0; v < vd; ++v) {
            double acc = 0.0;
            for (int r = 0; r < lora; ++r) acc += (double)Wvb[(size_t)v * lora + r] * (double)ct[r];
            V_ref[(size_t)t * vd + v] = (float)acc;
        }
    }
    float mx = *std::max_element(scores_ref.begin(), scores_ref.end());
    double lsum = 0.0;
    std::vector<double> probs(T);
    for (int t = 0; t < T; ++t) { probs[t] = std::exp((double)scores_ref[t] - mx); lsum += probs[t]; }
    std::vector<float> out_ref(vd, 0.0f);
    for (int t = 0; t < T; ++t) {
        double p = probs[t] / lsum;
        for (int v = 0; v < vd; ++v) out_ref[v] += (float)(p * V_ref[(size_t)t * vd + v]);
    }

    // 2. Absorbed NoPE-MLA: q_abs[r] = dot(W_k_b[r, :], q), attend over C[t, :] -> o_lat[512], out = W_v_b @ o_lat
    std::vector<float> q_abs(lora, 0.0f);
    for (int r = 0; r < lora; ++r) {
        double s = 0.0;
        for (int d = 0; d < qk_hd; ++d) s += (double)Wkb[(size_t)r * qk_hd + d] * (double)q[d];
        q_abs[r] = (float)s;
    }
    std::vector<float> scores_abs(T);
    for (int t = 0; t < T; ++t) {
        const float* ct = C.data() + (size_t)t * lora;
        double s = 0.0;
        for (int r = 0; r < lora; ++r) s += (double)q_abs[r] * (double)ct[r];
        scores_abs[t] = (float)(s * scale);
        CHECK_NEAR(scores_abs[t], scores_ref[t], 1e-4f);
    }
    float mx2 = *std::max_element(scores_abs.begin(), scores_abs.end());
    double lsum2 = 0.0;
    std::vector<double> o_lat(lora, 0.0);
    for (int t = 0; t < T; ++t) {
        double w = std::exp((double)scores_abs[t] - mx2);
        lsum2 += w;
        for (int r = 0; r < lora; ++r) o_lat[r] += w * (double)C[(size_t)t * lora + r];
    }
    for (int r = 0; r < lora; ++r) o_lat[r] /= lsum2;

    std::vector<float> out_abs(vd, 0.0f);
    for (int v = 0; v < vd; ++v) {
        double s = 0.0;
        for (int r = 0; r < lora; ++r) s += (double)Wvb[(size_t)v * lora + r] * o_lat[r];
        out_abs[v] = (float)s;
        CHECK_NEAR(out_abs[v], out_ref[v], 1e-4f);
    }
}

void test_kpool_lightning_indexer_and_tail() {
    using namespace orochi::glm53;
    std::mt19937 rng(5300);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

    const int dim    = 128;
    const int n_head = 32;
    const int kpool  = 4;
    const int top_k  = 2048;
    const int seq_len = 5003; // 1250 complete pools (0..4999) + 3 tail tokens (5000, 5001, 5002)!
    const int n_pools = seq_len / kpool;
    const int needle_pool = 777; // tokens 3108..3111

    std::vector<float> ape(kpool * dim);
    for (float& x : ape) x = dist(rng);

    std::vector<float> iq(n_head * dim, 0.0f), iw(n_head, 1.0f / 64.0f);
    for (int h = 0; h < n_head; ++h) iq[h * dim + (h % dim)] = 1.0f;

    // Build 1250 compressed pools, planting strong needle signal at pool 777 slot 2 via gate!
    std::vector<uint16_t> pooled_f16((size_t)n_pools * dim);
    std::vector<float> pk_blk(kpool * dim), pg_blk(kpool * dim), pooled(dim);
    for (int p = 0; p < n_pools; ++p) {
        for (int s = 0; s < kpool; ++s) {
            for (int d = 0; d < dim; ++d) {
                pk_blk[s * dim + d] = dist(rng);
                pg_blk[s * dim + d] = dist(rng);
            }
        }
        if (p == needle_pool) {
            for (int d = 0; d < dim; ++d) {
                pk_blk[2 * dim + d] = 4.0f;
                pg_blk[2 * dim + d] = 12.0f; // dominates softmax -> pooled key ~= +4.0
            }
        }
        kpool_compress_pool_f32(pk_blk.data(), pg_blk.data(), ape.data(), pooled.data(), dim, kpool);
        if (p == needle_pool) {
            // Verify gate softmax selected slot 2!
            CHECK(pooled[0] > 3.5f);
        }
        f32_to_fp16_vec_glm53(pooled.data(), pooled_f16.data() + (size_t)p * dim, dim);
    }

    std::vector<uint32_t> sel;
    kpool_select_topk_causal(pooled_f16.data(), seq_len, iq.data(), iw.data(),
                             n_head, dim, top_k, kpool, true, sel);

    // Must select 512*4 = 2048 pool tokens + 3 tail tokens = 2051 unique sorted tokens!
    CHECK((int)sel.size() == 2051);
    CHECK(std::is_sorted(sel.begin(), sel.end()));
    // Needle pool tokens {3108, 3109, 3110, 3111} MUST all be selected
    for (uint32_t s = 0; s < 4; ++s) {
        CHECK(std::binary_search(sel.begin(), sel.end(), (uint32_t)(needle_pool * kpool) + s));
    }
    // Incomplete tail tokens {5000, 5001, 5002} MUST always be selected!
    CHECK(sel[2048] == 5000u && sel[2049] == 5001u && sel[2050] == 5002u);
}

void test_moe_router_e288() {
    using namespace orochi::glm53;
    Glm53Config cfg;
    cfg.init_default_schedules();
    std::vector<float> rlog(cfg.n_expert, -4.0f), bias(cfg.n_expert, 0.0f);
    // Bias promotes experts 10..17; check that weights use UNBIASED sigmoid scores normalized & scaled by 2.5!
    for (int k = 0; k < 8; ++k) {
        rlog[10 + k] = 0.2f * (float)k;
        bias[10 + k] = 5.0f;
    }
    int n_sel = 0, ids[16]; float wts[16];
    route_glm53_noaux_tc(cfg, rlog.data(), bias.data(), n_sel, ids, wts);
    CHECK(n_sel == 8);
    double wsum = 0.0;
    for (int k = 0; k < 8; ++k) {
        CHECK(ids[k] >= 10 && ids[k] <= 17);
        wsum += wts[k];
    }
    CHECK_NEAR((float)wsum, 2.5f, 1e-5f);
}

void test_iq3_and_iq4xs_dequant() {
    using namespace orochi::dsv41;
    // Verify block geometry & exact dequantization of GGML_IQ3_XXS (18), GGML_IQ3_S (21), GGML_IQ4_XS (23)
    CHECK(block_elems(GGML_IQ3_XXS) == 256 && block_bytes(GGML_IQ3_XXS) == 98);
    CHECK(block_elems(GGML_IQ3_S)   == 256 && block_bytes(GGML_IQ3_S)   == 110);
    CHECK(block_elems(GGML_IQ4_XS)  == 256 && block_bytes(GGML_IQ4_XS)  == 136);

    const uint16_t fp16_one = 0x3C00u; // 1.0f
    // 1. IQ4_XS: d=1.0, scales_h=0, scales_l={0x01,0,0,0} -> ib=0 ls=1 -> dl=-31.0; qs[0]=0xF0 -> lo=0(-127), hi=15(+113)
    std::vector<uint8_t> blk_iq4xs(136, 0);
    std::memcpy(blk_iq4xs.data(), &fp16_one, 2);
    blk_iq4xs[4] = 0x01; // ib=0 -> ls=1 -> dl = -31.0
    blk_iq4xs[8] = 0xF0; // j=0: lo=0 -> kvalues_iq4nl[0]=-127, hi=15 -> kvalues_iq4nl[15]=+113
    std::vector<float> out(256, 0.0f);
    CHECK(dequant_row(blk_iq4xs.data(), GGML_IQ4_XS, 256, out.data()));
    CHECK_NEAR(out[0],  -31.0f * (-127.0f), 1e-4f);
    CHECK_NEAR(out[16], -31.0f * ( 113.0f), 1e-4f);

    // Verify dot_row_quant agrees with dequant_row for IQ3_XXS, IQ3_S, IQ4_XS
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(256);
    for (float& v : x) v = dist(rng);
    VecPrep vp; vp.prepare(x.data(), 256);

    for (uint32_t qt : { (uint32_t)GGML_IQ3_XXS, (uint32_t)GGML_IQ3_S, (uint32_t)GGML_IQ4_XS }) {
        std::vector<uint8_t> blk(block_bytes(qt), 0);
        std::memcpy(blk.data(), &fp16_one, 2);
        for (size_t i = 2; i < blk.size(); ++i) blk[i] = (uint8_t)((i * 37 + qt * 13) & 0xFFu);
        std::vector<float> dq(256);
        CHECK(dequant_row(blk.data(), qt, 256, dq.data()));
        double ref = 0.0;
        for (int i = 0; i < 256; ++i) ref += (double)dq[i] * (double)x[i];
        float got = dot_row_quant(blk.data(), qt, vp);
        CHECK_NEAR(got, (float)ref, 1e-2f);
    }
}

void test_chat_template_and_memory_plan() {
    using namespace orochi::glm53;
    Glm53Config cfg;
    cfg.init_default_schedules();

    std::string s = format_glm53_chat({{"system", "Be brief."}, {"user", "2+2?"}}, true);
    CHECK(s == "[gMASK]<sop><|system|>Be brief.\n<|user|>2+2?<|assistant|><think>");
    std::string s2 = format_glm53_chat({{"user", "hi"}, {"assistant", "<think>hmm</think>hello"}, {"user", "next"}}, false);
    CHECK(s2 == "[gMASK]<sop><|user|>hi<|assistant|></think>hello<|user|>next<|assistant|></think>");
    CHECK(is_glm53_stop_token(cfg, 154820) && is_glm53_stop_token(cfg, 154827) && is_glm53_stop_token(cfg, 154829));
    CHECK(!is_glm53_stop_token(cfg, 42));

    auto mp = estimate_glm53_memory_plan(cfg, 32768, 2.5);
    CHECK(mp.dense_params_b + mp.routed_params_b > 310.0 && mp.dense_params_b + mp.routed_params_b < 316.0); // 45L trunk ~313.3B
    CHECK(mp.total_params_b > 318.0 && mp.total_params_b < 324.0); // 45L trunk + 1 MTP = ~320.7B text params!
    CHECK(mp.total_routed_experts == 42 * 288);                    // 12,096 experts
    CHECK(mp.kda_state_mib > 140.0 && mp.kda_state_mib < 170.0);   // ~156 MiB constant KDA state
    CHECK(mp.kv_mla_mib > 340.0 && mp.kv_mla_mib < 360.0);         // 11 * 32K * 1024B = 352 MiB!
    CHECK(mp.kv_kpool_ram_mib > 20.0 && mp.kv_kpool_ram_mib < 25.0);// 11 * 8K * 256B = 22 MiB!
}

} // namespace

int main() {
    test_gguf_metadata_parsing();
    test_tensor_manifest_and_shapes();
    test_clamped_swiglu();
    test_mhc4_sinkhorn_and_streams();
    test_kda_channelwise_recurrence_equivalence();
    test_nope_mla_absorbed_vs_unabsorbed();
    test_kpool_lightning_indexer_and_tail();
    test_moe_router_e288();
    test_iq3_and_iq4xs_dequant();
    test_chat_template_and_memory_plan();

    if (g_failures == 0) {
        std::printf("[PASS] All GLM-5.3-Flash (321B-A18B, glm5-next) unit & numerical equivalence tests passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d checks failed.\n", g_failures);
    return 1;
}
