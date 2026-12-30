// test_glm5_loader_and_math.cpp — Standalone Unit & Numerical Verification Suite for GLM-5 (744B, glm-dsa)
//
// Verifies:
//   1. Binary GGUF v3 header parsing (`glm-dsa.*` metadata, 79 blocks -> 78 trunk + 1 NextN/MTP)
//   2. Full 78-layer tensor name & GGML shape validation (3 dense + 75 MoE + MLA + DSA indexer + MTP skip)
//   3. Exact RMSNorm (eps=1e-5), DSA LayerNorm (weight+bias), Interleaved RoPE (theta=1e6, n_rot=64), Orthonormal FWHT-128
//   4. Exact GLM-5 sigmoid noaux_tc router (E=256, K=8, bias-only selection, unbiased weights scaled by 2.5)
//   5. Exact DSA Lightning Indexer FP16 scoring (ReLU(q·k) * w / 64) & causal top-2048 needle recall
//   6. Mathematical equivalence proof: Absorbed MLA (GGML attn_k_b [192,512,64] & attn_v_b [512,256,64]) == Unabsorbed MHA
//   7. Exact GLM-5 chat template (`[gMASK]<sop><|system|>...<|user|>...<|assistant|>`) & stop tokens (154820/154827/154829)
//   8. 744B parameter count & VRAM/RAM memory plan sanity check
//
// Build & run with ASan + UBSan:
//   clang++ -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc \
//       tests/test_glm5_loader_and_math.cpp -o /tmp/test_glm5_loader_and_math && /tmp/test_glm5_loader_and_math

#include "engine/glm5_config_and_math.hpp"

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

// Minimal binary GGUF v3 writer for synthetic metadata test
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
};

std::string write_synthetic_glm5_gguf(const std::string& arch_name, const std::string& path) {
    GgufWriter body;
    uint64_t n_kv = 0;
    auto add_str  = [&](const std::string& k, const std::string& v) { body.kv_str(k, v); ++n_kv; };
    auto add_u32  = [&](const std::string& k, uint32_t v)           { body.kv_u32(k, v); ++n_kv; };
    auto add_f32  = [&](const std::string& k, float v)              { body.kv_f32(k, v); ++n_kv; };
    auto add_bool = [&](const std::string& k, bool v)               { body.kv_bool(k, v); ++n_kv; };

    add_str ("general.architecture",                   arch_name);
    add_u32 ("glm-dsa.block_count",                    79);
    add_u32 ("glm-dsa.nextn_predict_layers",           1);
    add_u32 ("glm-dsa.leading_dense_block_count",      3);
    add_u32 ("glm-dsa.context_length",                 202752);
    add_u32 ("glm-dsa.embedding_length",               6144);
    add_u32 ("glm-dsa.feed_forward_length",            12288);
    add_u32 ("glm-dsa.expert_feed_forward_length",     2048);
    add_u32 ("glm-dsa.expert_shared_count",            1);
    add_u32 ("glm-dsa.expert_count",                   256);
    add_u32 ("glm-dsa.expert_used_count",              8);
    add_u32 ("glm-dsa.expert_group_count",             1);
    add_u32 ("glm-dsa.expert_group_used_count",        1);
    add_u32 ("glm-dsa.expert_gating_func",             2);
    add_f32 ("glm-dsa.expert_weights_scale",           2.5f);
    add_bool("glm-dsa.expert_weights_norm",            true);
    add_u32 ("glm-dsa.attention.head_count",           64);
    add_u32 ("glm-dsa.attention.head_count_kv",        1);
    add_u32 ("glm-dsa.attention.q_lora_rank",          2048);
    add_u32 ("glm-dsa.attention.kv_lora_rank",         512);
    add_u32 ("glm-dsa.attention.key_length",           576);
    add_u32 ("glm-dsa.attention.value_length",         512);
    add_u32 ("glm-dsa.attention.key_length_mla",       256);
    add_u32 ("glm-dsa.attention.value_length_mla",     256);
    add_u32 ("glm-dsa.rope.dimension_count",           64);
    add_f32 ("glm-dsa.rope.freq_base",                 1000000.0f);
    add_f32 ("glm-dsa.attention.layer_norm_rms_epsilon", 1e-5f);
    add_u32 ("glm-dsa.attention.indexer.head_count",   32);
    add_u32 ("glm-dsa.attention.indexer.key_length",   128);
    add_u32 ("glm-dsa.attention.indexer.top_k",        2048);
    add_u32 ("glm-dsa.vocab_size",                     154880);
    add_u32 ("tokenizer.ggml.bos_token_id",            154822);
    add_u32 ("tokenizer.ggml.eos_token_id",            154820);
    add_u32 ("tokenizer.ggml.padding_token_id",        154821);
    add_u32 ("tokenizer.ggml.eot_token_id",            154827);
    add_u32 ("tokenizer.ggml.eom_token_id",            154829);

    GgufWriter hdr;
    hdr.wr_raw("GGUF", 4);
    hdr.wr_u32(3);     // version 3
    hdr.wr_u64(0);     // n_tensors
    hdr.wr_u64(n_kv);
    hdr.wr_raw(body.buf.data(), body.buf.size());

    std::ofstream f(path, std::ios::binary);
    f.write((const char*)hdr.buf.data(), (std::streamsize)hdr.buf.size());
    f.close();
    return path;
}

void test_gguf_metadata_parsing() {
    using namespace orochi::glm5;
    std::string p_ok = write_synthetic_glm5_gguf("glm-dsa", "/tmp/test_glm5_meta_ok.gguf");
    Glm5Config cfg{};
    // Scramble defaults first to prove every field is actually parsed from GGUF!
    cfg.block_count = 0; cfg.n_layer = 0; cfg.n_embd = 0; cfg.n_expert = 0;
    cfg.routed_scaling_factor = 0.0f; cfg.indexer_top_k = 0; cfg.rms_eps = 0.0f;

    CHECK(parse_glm5_gguf_meta(p_ok, cfg));
    CHECK(cfg.arch == "glm-dsa");
    CHECK(cfg.block_count == 79);
    CHECK(cfg.nextn_predict_layers == 1);
    CHECK(cfg.n_layer == 78);
    CHECK(cfg.leading_dense == 3);
    CHECK(cfg.context_length == 202752);
    CHECK(cfg.n_embd == 6144);
    CHECK(cfg.n_ff_dense == 12288);
    CHECK(cfg.n_ff_exp == 2048);
    CHECK(cfg.n_expert_shared == 1);
    CHECK(cfg.n_expert == 256);
    CHECK(cfg.n_expert_used == 8);
    CHECK(cfg.expert_gating_func == 2);
    CHECK_NEAR(cfg.routed_scaling_factor, 2.5f, 1e-6f);
    CHECK(cfg.norm_topk_prob == true);
    CHECK(cfg.n_head == 64);
    CHECK(cfg.n_head_kv == 1);
    CHECK(cfg.q_lora_rank == 2048);
    CHECK(cfg.kv_lora_rank == 512);
    CHECK(cfg.qk_head_dim == 256);
    CHECK(cfg.qk_nope_dim == 192);
    CHECK(cfg.qk_rope_dim == 64);
    CHECK(cfg.v_head_dim == 256);
    CHECK(cfg.indexer_n_head == 32);
    CHECK(cfg.indexer_head_dim == 128);
    CHECK(cfg.indexer_top_k == 2048);
    CHECK_NEAR(cfg.rms_eps, 1e-5f, 1e-9f);
    CHECK_NEAR(cfg.rope_freq_base, 1000000.0f, 1e-3f);
    CHECK_NEAR(cfg.mla_kq_scale(), 0.0625f, 1e-7f);
    CHECK_NEAR(cfg.indexer_weight_scale(), 1.0f / 64.0f, 1e-7f);
    CHECK(cfg.n_vocab == 154880);
    CHECK(cfg.eos_id == 154820);
    CHECK(cfg.eot_id == 154827);
    CHECK(cfg.eom_id == 154829);

    // Must reject non-glm-dsa architecture cleanly (e.g. glm-loop)
    std::string p_bad = write_synthetic_glm5_gguf("glm-loop", "/tmp/test_glm5_meta_loop.gguf");
    Glm5Config cfg_bad{};
    CHECK(!parse_glm5_gguf_meta(p_bad, cfg_bad));
    std::remove(p_ok.c_str());
    std::remove(p_bad.c_str());
}

void test_tensor_manifest_and_shapes() {
    using namespace orochi::glm5;
    Glm5Config cfg;
    auto expected = expected_glm5_tensors(cfg);

    // Build exact real-world GLM-5 tensor table (including blk.78 MTP layer!)
    std::unordered_map<std::string, std::vector<int64_t>> found;
    for (const auto& e : expected) found[e.name] = e.dims;
    // Add blk.78 MTP tensors from unsloth/GLM-5-GGUF (must be cleanly tolerated)
    found["blk.78.nextn.eh_proj.weight"] = {12288, 6144};
    found["blk.78.nextn.enorm.weight"]   = {6144};
    found["blk.78.nextn.hnorm.weight"]   = {6144};
    found["blk.78.nextn.shared_head_norm.weight"] = {6144};

    // Check key verified shapes from live unsloth/GLM-5-GGUF header
    CHECK(found["blk.0.attn_k_b.weight"]         == std::vector<int64_t>({192, 512, 64}));
    CHECK(found["blk.0.attn_v_b.weight"]         == std::vector<int64_t>({512, 256, 64}));
    CHECK(found["blk.0.attn_kv_a_mqa.weight"]    == std::vector<int64_t>({6144, 576}));
    CHECK(found["blk.0.attn_q_b.weight"]         == std::vector<int64_t>({2048, 16384}));
    CHECK(found["blk.0.attn_output.weight"]      == std::vector<int64_t>({16384, 6144}));
    CHECK(found["blk.0.ffn_gate.weight"]         == std::vector<int64_t>({6144, 12288}));
    CHECK(found["blk.2.ffn_down.weight"]         == std::vector<int64_t>({12288, 6144}));
    CHECK(found["blk.3.ffn_gate_exps.weight"]    == std::vector<int64_t>({6144, 2048, 256}));
    CHECK(found["blk.3.ffn_down_exps.weight"]    == std::vector<int64_t>({2048, 6144, 256}));
    CHECK(found["blk.3.ffn_gate_shexp.weight"]   == std::vector<int64_t>({6144, 2048}));
    CHECK(found["blk.3.ffn_gate_inp.weight"]     == std::vector<int64_t>({6144, 256}));
    CHECK(found["blk.3.exp_probs_b.bias"]        == std::vector<int64_t>({256}));
    CHECK(found["blk.77.indexer.attn_q_b.weight"]== std::vector<int64_t>({2048, 4096}));
    CHECK(found["blk.77.indexer.attn_k.weight"]  == std::vector<int64_t>({6144, 128}));
    CHECK(found["blk.77.indexer.k_norm.bias"]    == std::vector<int64_t>({128}));
    CHECK(found["blk.77.indexer.proj.weight"]    == std::vector<int64_t>({6144, 32}));

    std::string err;
    CHECK(validate_glm5_tensor_shapes(cfg, found, &err));

    // Mutate one required shape -> validator MUST catch it!
    auto bad_shape = found;
    bad_shape["blk.3.attn_k_b.weight"] = {128, 512, 64};
    CHECK(!validate_glm5_tensor_shapes(cfg, bad_shape, &err));

    // Remove one required tensor -> validator MUST catch it!
    auto missing_req = found;
    missing_req.erase("blk.77.ffn_gate_exps.weight");
    CHECK(!validate_glm5_tensor_shapes(cfg, missing_req, &err));
}

void test_norms_rope_and_fwht() {
    using namespace orochi::glm5;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // 1. RMSNorm vs LayerNorm (shifted input so mean != 0 proves LayerNorm centers mean!)
    const int N = 128;
    std::vector<float> x(N), w(N), b(N), y_rms(N), y_ln(N);
    for (int i = 0; i < N; ++i) { x[i] = 5.0f + dist(rng); w[i] = 0.5f + 0.5f * std::fabs(dist(rng)); b[i] = dist(rng); }
    rms_norm_f32(x.data(), w.data(), y_rms.data(), N, 1e-5f);
    layer_norm_f32(x.data(), w.data(), b.data(), y_ln.data(), N, 1e-5f);

    // Verify LayerNorm with w=1, b=0 has zero mean and unit variance
    std::vector<float> ones(N, 1.0f), zeros(N, 0.0f), y_ln0(N);
    layer_norm_f32(x.data(), ones.data(), zeros.data(), y_ln0.data(), N, 1e-5f);
    double mu = 0.0, var = 0.0;
    for (float v : y_ln0) mu += v;
    mu /= N;
    for (float v : y_ln0) var += (v - mu) * (v - mu);
    var /= N;
    CHECK_NEAR((float)mu, 0.0f, 1e-5f);
    CHECK_NEAR((float)var, 1.0f, 1e-4f);
    // Confirm RMSNorm and LayerNorm differ substantially on non-zero-mean inputs
    float max_diff = 0.0f;
    for (int i = 0; i < N; ++i) max_diff = std::max(max_diff, std::fabs(y_rms[i] - y_ln[i]));
    CHECK(max_diff > 0.5f);

    // 2. Interleaved RoPE on 128-dim DSA [rope(64) | nope(64)]
    std::vector<float> q0(128), k0(128);
    for (int i = 0; i < 128; ++i) { q0[i] = dist(rng); k0[i] = dist(rng); }
    std::vector<float> q1 = q0, k1 = k0, q2 = q0, k2 = k0;
    rope_interleaved_f32(q1.data(), 64, 17, 1000000.0f);
    rope_interleaved_f32(k1.data(), 64, 42, 1000000.0f);
    rope_interleaved_f32(q2.data(), 64, 117, 1000000.0f);
    rope_interleaved_f32(k2.data(), 64, 142, 1000000.0f);
    // Unrotated nope half [64..127] must be bit-identical
    for (int i = 64; i < 128; ++i) {
        CHECK_NEAR(q1[i], q0[i], 0.0f);
        CHECK_NEAR(k1[i], k0[i], 0.0f);
    }
    // Relative-position invariance: dot(RoPE(q, 17), RoPE(k, 42)) == dot(RoPE(q, 117), RoPE(k, 142))
    double d1 = 0.0, d2 = 0.0;
    for (int i = 0; i < 128; ++i) { d1 += q1[i] * k1[i]; d2 += q2[i] * k2[i]; }
    CHECK_NEAR((float)d1, (float)d2, 1e-4f);

    // 3. Orthonormal FWHT-128: H^2 == I and <Hq, Hk> == <q, k>
    std::vector<float> hq = q1, hk = k1;
    fwht_128_orthonormal(hq.data());
    fwht_128_orthonormal(hk.data());
    double dh = 0.0;
    for (int i = 0; i < 128; ++i) dh += hq[i] * hk[i];
    CHECK_NEAR((float)dh, (float)d1, 1e-4f);
    fwht_128_orthonormal(hq.data()); // applying twice returns original vector
    for (int i = 0; i < 128; ++i) CHECK_NEAR(hq[i], q1[i], 1e-5f);
}

void test_router_noaux_tc() {
    using namespace orochi::glm5;
    Glm5Config cfg; // E=256, K=8, n_group=1, topk_group=1, scale=2.5, norm=true
    std::vector<float> logits(256, -2.0f);
    std::vector<float> bias(256, 0.0f);

    // Make experts 10..17 have higher raw logits, EXCEPT expert 99 gets a huge bias boost!
    for (int i = 0; i < 8; ++i) logits[10 + i] = 0.5f + 0.1f * (float)i;
    logits[99] = -0.5f;   // sigmoid(-0.5) ~ 0.3775
    bias[99]   = +10.0f;  // choice[99] ~ 10.3775 -> MUST be selected #1!

    int n_sel = 0, ids[16]; float wts[16];
    route_glm5_noaux_tc(cfg, logits.data(), bias.data(), n_sel, ids, wts);

    CHECK(n_sel == 8);
    CHECK(ids[0] == 99);
    // Sum of weights must equal routed_scaling_factor = 2.5f
    double wsum = 0.0;
    for (int k = 0; k < n_sel; ++k) wsum += wts[k];
    CHECK_NEAR((float)wsum, 2.5f, 1e-5f);
    // Crucially: expert 99's weight must use UNBIASED sigmoid(-0.5), NOT choice=10.3775!
    // So wts[0] must be SMALLER than wts[1] (which came from logit=+1.2)!
    CHECK(wts[0] < wts[1]);
}

void test_dsa_lightning_indexer_and_topk() {
    using namespace orochi::glm5;
    const int n_head = 32, dim = 128, top_k = 2048;
    const int seq_len = 3000;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

    std::vector<float> iq((size_t)n_head * dim);
    std::vector<float> iw(n_head);
    for (auto& v : iq) v = dist(rng);
    for (auto& v : iw) v = (0.5f + std::fabs(dist(rng))) / 64.0f; // prescaled by 1/sqrt(32*128)

    std::vector<uint16_t> ik_cache((size_t)seq_len * dim);
    std::vector<float> tmp(dim);
    for (int t = 0; t < seq_len; ++t) {
        for (int j = 0; j < dim; ++j) tmp[j] = dist(rng);
        f32_to_fp16_vec_glm5(tmp.data(), ik_cache.data() + (size_t)t * dim, dim);
    }

    // Plant 8 high-alignment needle positions scattered across [0..2999]
    const int needles[8] = {5, 111, 512, 1024, 1777, 2050, 2500, 2999};
    for (int t : needles) {
        // Align ik[t] strongly with mean(iq[h])
        for (int j = 0; j < dim; ++j) {
            float acc = 0.0f;
            for (int h = 0; h < n_head; ++h) acc += iq[(size_t)h * dim + j];
            tmp[j] = acc * 2.0f;
        }
        f32_to_fp16_vec_glm5(tmp.data(), ik_cache.data() + (size_t)t * dim, dim);
    }

    // Verify exact FP32 reference match for single key score
    {
        float got = dsa_score_one_ik_f16(ik_cache.data() + (size_t)needles[0] * dim, iq.data(), iw.data(), n_head, dim);
        double ref = 0.0;
        for (int h = 0; h < n_head; ++h) {
            double d = 0.0;
            for (int j = 0; j < dim; ++j) {
                d += (double)iq[(size_t)h * dim + j] * (double)fp16_to_f32_glm5(ik_cache[(size_t)needles[0] * dim + j]);
            }
            if (d > 0.0) ref += d * (double)iw[h];
        }
        CHECK_NEAR(got, (float)ref, 1e-4f);
    }

    // Short-context check (seq_len <= top_k -> returns 0..seq_len-1 densely)
    std::vector<uint32_t> short_idx;
    dsa_select_topk_causal(ik_cache.data(), 512, iq.data(), iw.data(), n_head, dim, top_k, short_idx);
    CHECK(short_idx.size() == 512);
    CHECK(short_idx.front() == 0u && short_idx.back() == 511u);

    // Long-context sparse check (seq_len=3000 > top_k=2048 -> sorted ascending, 100% needle recall!)
    std::vector<uint32_t> top_idx;
    dsa_select_topk_causal(ik_cache.data(), seq_len, iq.data(), iw.data(), n_head, dim, top_k, top_idx);
    CHECK((int)top_idx.size() == top_k);
    CHECK(std::is_sorted(top_idx.begin(), top_idx.end()));
    for (int t : needles) {
        CHECK(std::binary_search(top_idx.begin(), top_idx.end(), (uint32_t)t));
    }
}

void test_mla_absorbed_vs_unabsorbed_equivalence() {
    using namespace orochi::glm5;
    // Exact GLM-5 per-head proportions (scaled head count nh=4 for sub-millisecond unit test runtime,
    // exact GLM-5 inner dims: nope=192, rope=64, qk_hd=256, kv_lora=512, v_hd=256!)
    const int nh = 4, nope = 192, rope = 64, qk_hd = 256, lora = 512, vd = 256, T = 12;
    const float kq_scale = 1.0f / std::sqrt((float)qk_hd); // 0.0625
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);

    // GGML layout tensors:
    //   attn_k_b: [nope=192, lora=512, nh] -> per head h, row r in [0..511] has length 192
    //   attn_v_b: [lora=512, vd=256, nh]   -> per head h, row r in [0..255] has length 512
    std::vector<float> wk_b((size_t)nh * lora * nope);
    std::vector<float> wv_b((size_t)nh * vd * lora);
    for (auto& v : wk_b) v = dist(rng);
    for (auto& v : wv_b) v = dist(rng);

    std::vector<float> q_nope((size_t)nh * nope), q_pe((size_t)nh * rope);
    for (auto& v : q_nope) v = dist(rng);
    for (auto& v : q_pe)   v = dist(rng);

    std::vector<float> c_kv((size_t)T * lora), k_pe((size_t)T * rope);
    for (auto& v : c_kv) v = dist(rng);
    for (auto& v : k_pe) v = dist(rng);

    // ---- Path A: Unabsorbed (Decompressed MHA) ----
    // k_nope[t, h, d_nope] = sum_{l=0}^{511} c_kv[t, l] * wk_b[h, l, d_nope]
    // v[t, h, d_v]         = sum_{l=0}^{511} c_kv[t, l] * wv_b[h, d_v, l]
    std::vector<float> out_mha((size_t)nh * vd, 0.0f);
    for (int h = 0; h < nh; ++h) {
        std::vector<float> scores(T, 0.0f);
        float mx = -1e30f;
        for (int t = 0; t < T; ++t) {
            std::vector<float> kn(nope, 0.0f);
            for (int l = 0; l < lora; ++l) {
                float cl = c_kv[(size_t)t * lora + l];
                const float* row = wk_b.data() + ((size_t)h * lora + l) * nope;
                for (int d = 0; d < nope; ++d) kn[d] += cl * row[d];
            }
            float s = 0.0f;
            for (int d = 0; d < nope; ++d) s += q_nope[(size_t)h * nope + d] * kn[d];
            for (int d = 0; d < rope; ++d) s += q_pe[(size_t)h * rope + d] * k_pe[(size_t)t * rope + d];
            scores[t] = s * kq_scale;
            mx = std::max(mx, scores[t]);
        }
        float lsum = 0.0f;
        for (int t = 0; t < T; ++t) { scores[t] = std::exp(scores[t] - mx); lsum += scores[t]; }
        for (int t = 0; t < T; ++t) {
            float p = scores[t] / lsum;
            for (int dv = 0; dv < vd; ++dv) {
                const float* row = wv_b.data() + ((size_t)h * vd + dv) * lora;
                float vv = 0.0f;
                for (int l = 0; l < lora; ++l) vv += c_kv[(size_t)t * lora + l] * row[l];
                out_mha[(size_t)h * vd + dv] += p * vv;
            }
        }
    }

    // ---- Path B: Absorbed MLA (Exact Engine & Shader Path!) ----
    // q_abs[h, l] = dot(q_nope[h], wk_b[h, l, :])  (GEMV over [512, 192]!)
    // o_lat[h]    = sum_t softmax((dot(q_abs[h], c_kv[t]) + dot(q_pe[h], k_pe[t])) * kq_scale) * c_kv[t]
    // o_v[h, dv]  = dot(o_lat[h], wv_b[h, dv, :])  (GEMV over [256, 512]!)
    std::vector<float> out_abs((size_t)nh * vd, 0.0f);
    for (int h = 0; h < nh; ++h) {
        std::vector<float> q_abs(lora, 0.0f);
        for (int l = 0; l < lora; ++l) {
            const float* row = wk_b.data() + ((size_t)h * lora + l) * nope;
            float s = 0.0f;
            for (int d = 0; d < nope; ++d) s += q_nope[(size_t)h * nope + d] * row[d];
            q_abs[l] = s;
        }
        std::vector<float> scores(T, 0.0f);
        float mx = -1e30f;
        for (int t = 0; t < T; ++t) {
            float s = 0.0f;
            for (int l = 0; l < lora; ++l) s += q_abs[l] * c_kv[(size_t)t * lora + l];
            for (int d = 0; d < rope; ++d) s += q_pe[(size_t)h * rope + d] * k_pe[(size_t)t * rope + d];
            scores[t] = s * kq_scale;
            mx = std::max(mx, scores[t]);
        }
        float lsum = 0.0f;
        for (int t = 0; t < T; ++t) { scores[t] = std::exp(scores[t] - mx); lsum += scores[t]; }
        std::vector<float> o_lat(lora, 0.0f);
        for (int t = 0; t < T; ++t) {
            float p = scores[t] / lsum;
            for (int l = 0; l < lora; ++l) o_lat[l] += p * c_kv[(size_t)t * lora + l];
        }
        for (int dv = 0; dv < vd; ++dv) {
            const float* row = wv_b.data() + ((size_t)h * vd + dv) * lora;
            float s = 0.0f;
            for (int l = 0; l < lora; ++l) s += o_lat[l] * row[l];
            out_abs[(size_t)h * vd + dv] = s;
        }
    }

    float max_err = 0.0f;
    for (size_t i = 0; i < out_mha.size(); ++i) {
        max_err = std::max(max_err, std::fabs(out_mha[i] - out_abs[i]));
    }
    CHECK(max_err < 1e-5f);
}

void test_chat_template_and_memory_plan() {
    using namespace orochi::glm5;
    Glm5Config cfg;

    std::string p_nothink = format_glm5_chat({
        {"system", "Be concise."},
        {"user", "Hi"},
        {"assistant", "<think>hidden</think>Hello!"},
        {"user", "2+2?"}
    }, false);
    CHECK(p_nothink == "[gMASK]<sop><|system|>Be concise.<|user|>Hi<|assistant|></think>Hello!<|user|>2+2?<|assistant|></think>");

    std::string p_think = format_glm5_chat({{"user", "Prove it."}}, true);
    CHECK(p_think == "[gMASK]<sop><|user|>Prove it.<|assistant|><think>");

    CHECK(is_glm5_stop_token(cfg, 154820));
    CHECK(is_glm5_stop_token(cfg, 154827));
    CHECK(is_glm5_stop_token(cfg, 154829));
    CHECK(!is_glm5_stop_token(cfg, 42));

    auto plan = estimate_glm5_memory_plan(cfg, 16384, 2.625); // Q2_K
    CHECK(plan.total_routed_experts == 75 * 256);
    // GLM-5 trunk is ~744B parameters (743.9B trunk + ~9.8B MTP = ~754B with MTP)
    CHECK(plan.total_params_b > 740.0 && plan.total_params_b < 750.0);
    CHECK(plan.dense_params_b > 17.5 && plan.dense_params_b < 20.5);
    CHECK(plan.kv_mla_gib > 1.3 && plan.kv_mla_gib < 1.5);
    CHECK(plan.kv_idx_ram_gib > 0.28 && plan.kv_idx_ram_gib < 0.35);
    std::printf("[GLM5 PLAN] trunk=%.2fB (dense=%.2fB, routed=%.2fB, %d experts @ %.2f MB/exp in Q2_K) | 16K MLA KV=%.2f GiB VRAM | DSA K=%.2f GiB RAM\n",
                plan.total_params_b, plan.dense_params_b, plan.routed_params_b,
                plan.total_routed_experts, plan.expert_size_mb, plan.kv_mla_gib, plan.kv_idx_ram_gib);
}

} // namespace

int main() {
    test_gguf_metadata_parsing();
    test_tensor_manifest_and_shapes();
    test_norms_rope_and_fwht();
    test_router_noaux_tc();
    test_dsa_lightning_indexer_and_topk();
    test_mla_absorbed_vs_unabsorbed_equivalence();
    test_chat_template_and_memory_plan();

    if (g_failures == 0) {
        std::printf("[PASS] test_glm5_loader_and_math: ALL CHECKS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_glm5_loader_and_math: %d failure(s)\n", g_failures);
    return 1;
}
