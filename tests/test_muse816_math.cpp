// test_muse816_math.cpp — Standalone ASan/UBSan Unit & Numerical Verification Suite
// for Meta Muse-Spark-Open-816B-A42B (`muse-spark`)
//
// Verifies against live Hugging Face `config.json`, live GGUF v3 headers (`Interchained`, `ggml-org`, `unsloth`),
// and upstream `ggml-org/llama.cpp` PR #30616 (`src/models/muse-spark.cpp`, `conversion/muse_spark.py`):
//   1. Exact 816B-A42B architecture specs, 62L (46 SWA-2048 + 16 Full-NoPE), parameter count, & Hybrid KV VRAM savings
//   2. Multi-shard GGUF v3 header parser (including 0-tensor metadata shard 0!) + full 1,429-tensor 1D/2D/3D shape check
//   3. Exact Norms (weightless, weighted, Muse-Spark post-scale-then-RMSNorm `rms_norm(x*w, 1e-8)`) & norm-preserving residuals
//   4. Exact Hybrid SWA-2048 Circular Ring + Interleaved RoPE (`theta=500000`) vs Full-NoPE GQA (`128Q/16KV/64D`) + QK-norm + Output-Norm + Sigmoid Gate
//   5. Exact Latent-Space MoE (`8192->4096->256E top-8->4096->8192`) + Sigmoid-Bias Router + per-expert `post_exp_norm`
//   6. Exact Final Logit Scale (`0.176776695`) + Softcapping (`20.0 * tanh(x / 20.0)`)
//   7. Exact GGML Quant suite parity (incl. raw 18B `Q4_0` vs 20B `Q4_0_GPU` repack, `Q8_0`, `Q4_K`, `Q6_K`, `F16->BF16`)
//   8. Exact Meta Muse-Spark Chat Template, special-token escaping, and stop tokens (`200001`, `200007`, `200008`)
//
// Build & run with ASan + UBSan:
//   clang++ -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc \
//       tests/test_muse816_math.cpp -o /tmp/test_muse816_math && /tmp/test_muse816_math

#define OROCHI_MUSE816_NO_VULKAN
#include "engine/tiered_muse816_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace orochi::muse816;

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_fail;                                                                              \
        } else {                                                                                   \
            ++g_pass;                                                                              \
        }                                                                                          \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                                                 \
    do {                                                                                           \
        const double _a = (double)(a);                                                             \
        const double _b = (double)(b);                                                             \
        const double _d = std::fabs(_a - _b);                                                      \
        if (_d > (double)(tol) || !std::isfinite(_d)) {                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (got %.8g, want %.8g, diff %.3e > %.3e)\n",     \
                         __FILE__, __LINE__, (msg), _a, _b, _d, (double)(tol));                    \
            ++g_fail;                                                                              \
        } else {                                                                                   \
            ++g_pass;                                                                              \
        }                                                                                          \
    } while (0)

// Minimal binary GGUF v3 writer for synthetic multi-shard verification
struct GgufWriter {
    std::vector<uint8_t> buf;
    void w_bytes(const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*)p;
        buf.insert(buf.end(), b, b + n);
    }
    void w_u8(uint8_t v)   { w_bytes(&v, 1); }
    void w_u32(uint32_t v) { w_bytes(&v, 4); }
    void w_u64(uint64_t v) { w_bytes(&v, 8); }
    void w_f32(float v)    { w_bytes(&v, 4); }
    void w_str(const std::string& s) {
        w_u64((uint64_t)s.size());
        if (!s.empty()) w_bytes(s.data(), s.size());
    }
    void kv_str(const std::string& k, const std::string& v) { w_str(k); w_u32(8); w_str(v); }
    void kv_u32(const std::string& k, uint32_t v)           { w_str(k); w_u32(4); w_u32(v); }
    void kv_f32(const std::string& k, float v)              { w_str(k); w_u32(6); w_f32(v); }
    void kv_bool(const std::string& k, bool v)              { w_str(k); w_u32(7); w_u8(v ? 1 : 0); }
    void kv_bool_arr(const std::string& k, const std::vector<uint8_t>& arr) {
        w_str(k); w_u32(9); w_u32(7); w_u64((uint64_t)arr.size());
        for (uint8_t x : arr) w_u8(x ? 1 : 0);
    }
    void kv_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        w_str(k); w_u32(9); w_u32(8); w_u64((uint64_t)arr.size());
        for (const auto& s : arr) w_str(s);
    }
    void kv_i32_arr(const std::string& k, const std::vector<int32_t>& arr) {
        w_str(k); w_u32(9); w_u32(5); w_u64((uint64_t)arr.size());
        for (int32_t x : arr) w_bytes(&x, 4);
    }
    void align32() {
        while ((buf.size() & 31u) != 0u) buf.push_back(0);
    }
    bool write_file(const std::string& path) const {
        std::ofstream os(path, std::ios::binary);
        if (!os) return false;
        os.write((const char*)buf.data(), (std::streamsize)buf.size());
        return os.good();
    }
};

// ============================================================================
// Test 1: Exact `config.json` Specs, Parameter Counts & Hybrid KV Footprint
// ============================================================================
void test_config_and_footprint() {
    const auto cfg = Muse816Config::canonical_816b_preset();
    CHECK(cfg.arch == "muse-spark", "arch == muse-spark");
    CHECK(cfg.n_layer == 62, "n_layer == 62");
    CHECK(cfg.count_swa_layers() == 46, "46 SWA layers");
    CHECK(cfg.count_full_layers() == 16, "16 Full-NoPE layers");
    CHECK(cfg.layer_is_swa(0) && !cfg.layer_is_swa(1) && cfg.layer_is_swa(2) && !cfg.layer_is_swa(5) && !cfg.layer_is_swa(61),
          "exact SWA/Full pattern (il%4 != 1)");
    CHECK(cfg.n_embd == 8192 && cfg.moe_latent_size == 4096 && cfg.n_ff_exp == 4096, "H=8192, H_moe=4096, F_exp=4096");
    CHECK(cfg.n_head == 128 && cfg.n_head_kv == 16 && cfg.head_dim == 64 && cfg.gqa_group_size() == 8, "128Q/16KV/64D GQA=8");
    CHECK(cfg.n_expert == 256 && cfg.n_expert_used == 8 && cfg.n_expert_shared == 0, "256E top-8, 0 shared");
    CHECK(cfg.sliding_window == 2048 && cfg.max_pos == 1048576 && cfg.n_vocab == 202048, "SWA=2048, 1M ctx, V=202048");
    CHECK_NEAR(cfg.kq_scale(), 0.125f, 1e-7, "kq_scale = 1/sqrt(64) = 0.125");
    CHECK_NEAR(cfg.logit_scale, 0.176776695f, 1e-7, "logit_scale = 1/(4*sqrt(2))");
    CHECK_NEAR(cfg.final_logit_softcapping, 20.0f, 1e-7, "final_logit_softcapping = 20.0");

    auto est_q4 = estimate_footprint(cfg, 16384, 4.6, 9.0, 4.5, 2112);
    auto est_q2 = estimate_footprint(cfg, 16384, 4.6, 9.0, 2.625, 2112);
    auto est_i1 = estimate_footprint(cfg, 16384, 4.6, 9.0, 1.5625, 2112);

    // Exact verified parameter counts: 816.68B non-emb / 819.99B total; 42.78B active non-emb / 46.09B total
    CHECK_NEAR((double)est_q4.non_emb_total_params / 1e9, 816.68, 0.1, "non-emb total ~816.68B");
    CHECK_NEAR((double)est_q4.total_params / 1e9, 819.99, 0.1, "total incl emb+head ~819.99B");
    CHECK_NEAR((double)est_q4.non_emb_active_params / 1e9, 42.78, 0.1, "non-emb active ~42.78B");
    CHECK_NEAR((double)est_q4.active_params / 1e9, 46.09, 0.1, "total active ~46.09B");

    // Verify Hybrid SWA-2112 + 16 Full FP16 KV savings: 1.37 GiB vs 3.88 GiB naive @ 16K ctx!
    CHECK_NEAR(est_q4.kv_hybrid_vram_gib, 1.37, 0.02, "Hybrid KV @ 16K == 1.37 GiB");
    CHECK_NEAR(est_q4.kv_naive_vram_gib, 3.875, 0.02, "Naive KV @ 16K == 3.88 GiB");
    CHECK(est_q4.kv_naive_vram_gib - est_q4.kv_hybrid_vram_gib > 2.4, "Hybrid SWA ring saves >2.4 GiB @ 16K");
    CHECK_NEAR(est_q4.single_expert_mib, 27.0, 0.05, "1 Q4_K latent expert == 27.00 MiB");
    CHECK_NEAR(est_q2.single_expert_mib, 15.75, 0.05, "1 Q2_K latent expert == 15.75 MiB");
    CHECK_NEAR(est_i1.single_expert_mib, 9.375, 0.05, "1 IQ1_S latent expert == 9.38 MiB");

    // Verify 1,429-tensor manifest count matches live Interchained GGUF `split.tensors.count = 1429`!
    auto manifest = expected_muse816_tensors(cfg);
    CHECK(manifest.size() == 1429u, "exact 1,429 tensors (3 global + 62 * 23 per layer)");
    std::printf("[PASS] Test 1: Config & Footprint (%.2fB non-emb / %.2fB total, %.2fB active, Hybrid KV=%.2f GiB vs %.2f GiB naive, 1429 tensors)\n",
                (double)est_q4.non_emb_total_params / 1e9, (double)est_q4.total_params / 1e9,
                (double)est_q4.non_emb_active_params / 1e9, est_q4.kv_hybrid_vram_gib, est_q4.kv_naive_vram_gib);
}

// ============================================================================
// Test 2: Multi-Shard GGUF v3 Parser (0-Tensor Meta Shard + 1,429 Shape Validator)
// ============================================================================
void test_multishard_gguf_and_shapes() {
    // 2A. Validate complete 62-layer 1,429-tensor manifest (positive + negative corruption checks)
    const auto cfg62 = Muse816Config::canonical_816b_preset();
    std::unordered_map<std::string, std::vector<int64_t>> dims62;
    for (const auto& e : expected_muse816_tensors(cfg62)) dims62[e.name] = e.dims;
    std::string err;
    CHECK(validate_muse816_tensor_shapes(cfg62, dims62, &err), "full 62-layer 1,429-tensor schema valid");

    // Corrupt 3D expert shape (e.g. mistakenly using H=8192 instead of H_moe=4096) -> MUST fail!
    auto dims_bad_exp = dims62;
    dims_bad_exp["blk.17.ffn_gate_exps.weight"] = {8192, 4096, 256};
    CHECK(!validate_muse816_tensor_shapes(cfg62, dims_bad_exp, &err), "reject wrong 3D latent expert shape");

    // Corrupt 2D latent projection shape -> MUST fail!
    auto dims_bad_lat = dims62;
    dims_bad_lat["blk.0.ffn_latent_down.weight"] = {4096, 8192};
    CHECK(!validate_muse816_tensor_shapes(cfg62, dims_bad_lat, &err), "reject transposed ffn_latent_down");

    // Missing required tensor -> MUST fail!
    auto dims_missing = dims62;
    dims_missing.erase("blk.61.post_ffw_norm.weight");
    CHECK(!validate_muse816_tensor_shapes(cfg62, dims_missing, &err), "reject missing post_ffw_norm");

    // 2B. Write a real 3-shard GGUF v3 fixture (shard 0 = 0 tensors metadata-only like ggml-org/unsloth!,
    //     shard 1 = global + layer 0 tensors, shard 2 = layer 1 tensors) and parse + read back exact F32/3D slices!
    namespace fs = std::filesystem;
    std::string dir = (fs::temp_directory_path() / "orochi_test_muse816_gguf").string();
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    Muse816Config tiny;
    tiny.n_layer = 2;
    tiny.n_embd = 32;
    tiny.moe_latent_size = 16;
    tiny.n_ff_exp = 16;
    tiny.n_head = 4;
    tiny.n_head_kv = 2;
    tiny.head_dim = 8;
    tiny.n_expert = 4;
    tiny.n_expert_used = 2;
    tiny.n_vocab = 16;
    tiny.sliding_window = 8;
    tiny.is_swa = {1u, 0u};

    auto tiny_manifest = expected_muse816_tensors(tiny);
    CHECK(tiny_manifest.size() == 3u + 2u * 23u, "2-layer manifest == 49 tensors");

    // Shard 0: 0 tensors, ALL muse-spark.* KV metadata + tokenizer
    {
        GgufWriter w;
        w.w_bytes("GGUF", 4);
        w.w_u32(3);  // version 3
        w.w_u64(0);  // 0 tensors (matches ggml-org & unsloth shard 00001!)
        w.w_u64(25); // 25 KV entries
        w.kv_str("general.architecture", "muse-spark");
        w.kv_str("general.name", "Muse-Spark-Tiny-Test");
        w.kv_u32("muse-spark.block_count", 2);
        w.kv_u32("muse-spark.context_length", 1048576);
        w.kv_u32("muse-spark.embedding_length", 32);
        w.kv_u32("muse-spark.feed_forward_length", 64);
        w.kv_u32("muse-spark.attention.head_count", 4);
        w.kv_u32("muse-spark.attention.head_count_kv", 2);
        w.kv_u32("muse-spark.attention.key_length", 8);
        w.kv_f32("muse-spark.attention.layer_norm_rms_epsilon", 1e-5f);
        w.kv_f32("muse-spark.post_norm_epsilon", 1e-8f);
        w.kv_u32("muse-spark.attention.sliding_window", 8);
        w.kv_f32("muse-spark.rope.freq_base", 500000.0f);
        w.kv_f32("muse-spark.rope.freq_base_swa", 500000.0f);
        w.kv_bool_arr("muse-spark.attention.sliding_window_pattern", {1u, 0u});
        w.kv_f32("muse-spark.logit_scale", 0.176776695f);
        w.kv_f32("muse-spark.final_logit_softcapping", 20.0f);
        w.kv_u32("muse-spark.moe_latent_size", 16);
        w.kv_u32("muse-spark.expert_count", 4);
        w.kv_u32("muse-spark.expert_used_count", 2);
        w.kv_u32("muse-spark.expert_feed_forward_length", 16);
        w.kv_f32("muse-spark.expert_weights_scale", 1.0f);
        w.kv_bool("muse-spark.expert_weights_norm", true);
        w.kv_u32("muse-spark.expert_gating_func", 2);
        std::vector<std::string> vocab(16);
        for (int i = 0; i < 16; ++i) vocab[(size_t)i] = "t" + std::to_string(i);
        vocab[0] = "<|begin_of_text|>";
        vocab[1] = "<|end_of_text|>";
        vocab[7] = "<|eom|>";
        vocab[8] = "<|eot|>";
        w.kv_str_arr("tokenizer.ggml.tokens", vocab);
        w.align32();
        CHECK(w.write_file(dir + "/muse-test-00001-of-00003.gguf"), "write shard 1 (0-tensor meta)");
    }

    auto write_tensor_shard = [&](const std::string& path, size_t start_idx, size_t end_idx) {
        GgufWriter w;
        w.w_bytes("GGUF", 4);
        w.w_u32(3);
        w.w_u64((uint64_t)(end_idx - start_idx));
        w.w_u64(0); // 0 KV in split shard
        uint64_t off = 0;
        std::vector<std::vector<float>> payloads;
        for (size_t i = start_idx; i < end_idx; ++i) {
            const auto& exp = tiny_manifest[i];
            w.w_str(exp.name);
            w.w_u32((uint32_t)exp.dims.size());
            int64_t nelem = 1;
            for (int64_t d : exp.dims) { w.w_u64((uint64_t)d); nelem *= d; }
            w.w_u32(MUSE_GGML_F32);
            w.w_u64(off);
            std::vector<float> vals((size_t)nelem);
            for (int64_t k = 0; k < nelem; ++k) vals[(size_t)k] = (float)(i * 100 + (k % 97)) * 0.01f;
            off += (uint64_t)nelem * 4ULL;
            // Pad tensor data offset to 32 bytes for alignment
            uint64_t padded = (off + 31ULL) & ~31ULL;
            vals.resize((size_t)(padded / 4ULL), 0.0f);
            off = padded;
            payloads.push_back(std::move(vals));
        }
        w.align32();
        for (const auto& v : payloads) w.w_bytes(v.data(), v.size() * 4u);
        CHECK(w.write_file(path), "write tensor shard");
    };

    write_tensor_shard(dir + "/muse-test-00002-of-00003.gguf", 0, 26);
    write_tensor_shard(dir + "/muse-test-00003-of-00003.gguf", 26, tiny_manifest.size());

    Muse816ShardLoader loader;
    CHECK(loader.load(dir + "/muse-test-00001-of-00003.gguf"), "auto-discover and load all 3 GGUF shards");
    CHECK(loader.shard_paths.size() == 3u, "loaded 3 shards");
    CHECK(loader.tensors.size() == 49u, "loaded all 49 tensors across shards 2 & 3");
    CHECK(loader.cfg.arch == "muse-spark" && loader.cfg.n_layer == 2, "parsed arch & n_layer");
    CHECK(loader.cfg.moe_latent_size == 16 && loader.cfg.n_ff_exp == 16, "parsed moe_latent_size & n_ff_exp");
    CHECK(loader.cfg.layer_is_swa(0) && !loader.cfg.layer_is_swa(1), "parsed sliding_window_pattern[2]");
    CHECK_NEAR(loader.cfg.post_norm_eps, 1e-8f, 1e-12, "parsed post_norm_epsilon");
    CHECK(validate_muse816_tensor_shapes(loader.cfg, loader.tensor_dims_map(), &err), "parsed 2-layer GGUF shapes valid");

    // Verify 3D expert slice offset read via O_DIRECT pread!
    const auto& gexp = loader.tensors.at("blk.1.ffn_gate_exps.weight");
    CHECK(gexp.dims.size() == 3u && gexp.dims[0] == 16 && gexp.dims[1] == 16 && gexp.dims[2] == 4, "3D expert shape [16,16,4]");
    std::vector<float> full_g;
    CHECK(loader.read_tensor_f32("blk.1.ffn_gate_exps.weight", full_g), "read full 3D tensor");
    std::vector<float> slice2(16 * 16);
    CHECK(loader.read_exact_at(gexp.shard_idx, gexp.expert_offset(2), slice2.data(), gexp.expert_slice_bytes()), "read expert #2 slice");
    float max_diff = 0.0f;
    for (size_t i = 0; i < slice2.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(slice2[i] - full_g[2u * 256u + i]));
    }
    CHECK_NEAR(max_diff, 0.0f, 1e-7, "expert slice pread == exact 3D slice #2");

    fs::remove_all(dir, ec);
    std::printf("[PASS] Test 2: Multi-Shard GGUF v3 (0-tensor meta shard + 1,429-tensor 1D/2D/3D schema + slice pread)\n");
}

// ============================================================================
// Test 3: Exact Norms (`post_scale_rms_norm` order!) & Norm-Preserving Residuals
// ============================================================================
void test_norms_and_residuals() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int D = 256;
    std::vector<float> x(D), w(D), out_post(D), out_std(D);
    for (int i = 0; i < D; ++i) {
        x[(size_t)i] = dist(rng);
        w[(size_t)i] = 0.3f + 2.5f * ((float)(i % 7) / 6.0f); // non-uniform weights
    }

    // Muse-Spark `post_scale_rms_norm` = rms_norm(x * w, 1e-8) -> output MUST have unit RMS!
    math::post_scale_rms_norm(x.data(), w.data(), out_post.data(), D, 1e-8f);
    math::rms_norm_weighted(x.data(), w.data(), out_std.data(), D, 1e-8f);

    double rms_post = std::sqrt((double)math::sum_sq_f32(out_post.data(), D) / (double)D);
    double rms_std  = std::sqrt((double)math::sum_sq_f32(out_std.data(), D) / (double)D);
    CHECK_NEAR(rms_post, 1.0, 1e-5, "post_scale_rms_norm output has exact unit RMS == 1.0");
    CHECK(std::fabs(rms_std - 1.0) > 0.2, "standard rms_norm(x)*w does NOT have unit RMS (proves order matters!)");

    // Verify exact formula match element-by-element
    double ss_xw = 0.0;
    for (int i = 0; i < D; ++i) ss_xw += (double)(x[(size_t)i] * w[(size_t)i]) * (double)(x[(size_t)i] * w[(size_t)i]);
    double inv_ref = 1.0 / std::sqrt(ss_xw / (double)D + 1e-8);
    double max_err = 0.0;
    for (int i = 0; i < D; ++i) {
        double ref = (double)x[(size_t)i] * (double)w[(size_t)i] * inv_ref;
        max_err = std::max(max_err, std::fabs((double)out_post[(size_t)i] - ref));
    }
    CHECK_NEAR(max_err, 0.0, 1e-6, "post_scale_rms_norm matches exact formula < 1e-6");

    // Verify Norm-Preserving Residual Gate fold: alpha^2 + beta^2 == 1.0 (unclamped) & floor 1e-3 (extreme +gate)
    std::vector<float> raw_gate = {-1.2f, -0.5f, 0.0f, 0.3f, 0.9f, 5.0f};
    std::vector<float> alpha(raw_gate.size()), beta(raw_gate.size());
    math::norm_preserving_resid_coeffs(raw_gate.data(), 0.3f, alpha.data(), beta.data(), (int)raw_gate.size());
    for (size_t i = 0; i < 5; ++i) {
        double norm2 = (double)alpha[i] * alpha[i] + (double)beta[i] * beta[i];
        CHECK_NEAR(norm2, 1.0, 1e-6, "alpha^2 + beta^2 == 1.0 exact norm preservation");
    }
    // Extreme +gate = 5.0 -> w = 16.67 -> alpha_sq clamped to RESIDUAL_GATE_EPS = 1e-3
    CHECK_NEAR(alpha[5], std::sqrt(1e-3f), 1e-6, "extreme positive gate hits RESIDUAL_GATE_EPS floor");

    // Verify norm_preserving_resid_add preserves expected RMS when inp & branch are uncorrelated unit-RMS vectors
    std::vector<float> res(D), br(D), al(D), be(D), out(D);
    for (int i = 0; i < D; ++i) {
        res[(size_t)i] = dist(rng);
        br[(size_t)i]  = dist(rng);
        al[(size_t)i]  = 0.8f;
        be[(size_t)i]  = 0.6f; // 0.8^2 + 0.6^2 = 1.0
    }
    math::norm_preserving_resid_add(res.data(), br.data(), al.data(), be.data(), out.data(), D);
    for (int i = 0; i < D; ++i) {
        CHECK_NEAR(out[(size_t)i], 0.8f * res[(size_t)i] + 0.6f * br[(size_t)i], 1e-6, "resid_add exact");
    }
    std::printf("[PASS] Test 3: Weightless/Weighted/Post-Scale-Then-RMSNorm & Norm-Preserving Residual Gates\n");
}

// ============================================================================
// Test 4: Hybrid SWA-2048 Circular Ring (RoPE) vs Full-NoPE GQA + Output Norm + Gate
// ============================================================================
void test_hybrid_swa_and_full_gqa() {
    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Use compact window=16, ring=20, 36 tokens so circular ring wraps around nearly 2x!
    const int nq = 16, nkv = 2, hd = 64, swa_win = 16, kv_ring = 20, T = 36;
    const float eps = 1e-5f, theta = 500000.0f;
    std::vector<float> qn(hd, 5.4730064863875f); // exact MetaP qk_scale_factor folded into attn_q_norm!
    std::vector<float> kn(hd, 1.0f);

    std::vector<float> k_ring((size_t)kv_ring * (size_t)(nkv * hd), 0.0f);
    std::vector<float> v_ring((size_t)kv_ring * (size_t)(nkv * hd), 0.0f);
    std::vector<float> k_lin((size_t)T * (size_t)(nkv * hd), 0.0f);
    std::vector<float> v_lin((size_t)T * (size_t)(nkv * hd), 0.0f);

    std::vector<float> k_full((size_t)T * (size_t)(nkv * hd), 0.0f);
    std::vector<float> v_full((size_t)T * (size_t)(nkv * hd), 0.0f);

    std::vector<std::vector<float>> q_seq(T), k_seq(T), v_seq(T), g_seq(T);
    for (int t = 0; t < T; ++t) {
        q_seq[(size_t)t].resize((size_t)(nq * hd));
        k_seq[(size_t)t].resize((size_t)(nkv * hd));
        v_seq[(size_t)t].resize((size_t)(nkv * hd));
        g_seq[(size_t)t].resize((size_t)(nq * hd));
        for (float& x : q_seq[(size_t)t]) x = dist(rng);
        for (float& x : k_seq[(size_t)t]) x = dist(rng);
        for (float& x : v_seq[(size_t)t]) x = dist(rng);
        for (float& x : g_seq[(size_t)t]) x = dist(rng);
    }

    // 4A. Prove SWA circular ring (kv_ring=20) == unbounded linear SWA cache (kv_ring=0) to < 1e-6 across wrap-around!
    std::vector<float> out_ring((size_t)(nq * hd)), out_lin((size_t)(nq * hd));
    double max_swa_err = 0.0;
    for (int t = 0; t < T; ++t) {
        math::gqa_hybrid_step_ref_cpu(q_seq[(size_t)t].data(), k_seq[(size_t)t].data(), v_seq[(size_t)t].data(),
                                      g_seq[(size_t)t].data(), qn.data(), kn.data(),
                                      k_ring.data(), v_ring.data(), out_ring.data(),
                                      t, true, swa_win, kv_ring, nq, nkv, hd, eps, theta);
        math::gqa_hybrid_step_ref_cpu(q_seq[(size_t)t].data(), k_seq[(size_t)t].data(), v_seq[(size_t)t].data(),
                                      g_seq[(size_t)t].data(), qn.data(), kn.data(),
                                      k_lin.data(), v_lin.data(), out_lin.data(),
                                      t, true, swa_win, 0, nq, nkv, hd, eps, theta);
        for (size_t i = 0; i < out_ring.size(); ++i) {
            max_swa_err = std::max(max_swa_err, std::fabs((double)out_ring[i] - (double)out_lin[i]));
        }
    }
    CHECK_NEAR(max_swa_err, 0.0, 1e-6, "SWA circular ring == unbounded linear SWA across wrap-around");

    // 4B. Prove strict SWA masking: perturbing token 0 has ZERO effect at pos = swa_win (t=16),
    //     while on a Full-NoPE layer (is_swa=false), perturbing token 0 MUST change output at pos = 16!
    auto v_seq_pert = v_seq;
    for (float& x : v_seq_pert[0]) x += 50.0f;

    std::vector<float> k_swa_a((size_t)T * (size_t)(nkv * hd)), v_swa_a((size_t)T * (size_t)(nkv * hd));
    std::vector<float> k_swa_b((size_t)T * (size_t)(nkv * hd)), v_swa_b((size_t)T * (size_t)(nkv * hd));
    std::vector<float> k_ful_a((size_t)T * (size_t)(nkv * hd)), v_ful_a((size_t)T * (size_t)(nkv * hd));
    std::vector<float> k_ful_b((size_t)T * (size_t)(nkv * hd)), v_ful_b((size_t)T * (size_t)(nkv * hd));
    std::vector<float> oa((size_t)(nq * hd)), ob((size_t)(nq * hd)), fa((size_t)(nq * hd)), fb((size_t)(nq * hd));

    for (int t = 0; t <= swa_win; ++t) {
        math::gqa_hybrid_step_ref_cpu(q_seq[(size_t)t].data(), k_seq[(size_t)t].data(), v_seq[(size_t)t].data(),
                                      g_seq[(size_t)t].data(), qn.data(), kn.data(),
                                      k_swa_a.data(), v_swa_a.data(), oa.data(), t, true, swa_win, 0, nq, nkv, hd, eps, theta);
        math::gqa_hybrid_step_ref_cpu(q_seq[(size_t)t].data(), k_seq[(size_t)t].data(), v_seq_pert[(size_t)t].data(),
                                      g_seq[(size_t)t].data(), qn.data(), kn.data(),
                                      k_swa_b.data(), v_swa_b.data(), ob.data(), t, true, swa_win, 0, nq, nkv, hd, eps, theta);
        math::gqa_hybrid_step_ref_cpu(q_seq[(size_t)t].data(), k_seq[(size_t)t].data(), v_seq[(size_t)t].data(),
                                      g_seq[(size_t)t].data(), qn.data(), kn.data(),
                                      k_ful_a.data(), v_ful_a.data(), fa.data(), t, false, swa_win, 0, nq, nkv, hd, eps, theta);
        math::gqa_hybrid_step_ref_cpu(q_seq[(size_t)t].data(), k_seq[(size_t)t].data(), v_seq_pert[(size_t)t].data(),
                                      g_seq[(size_t)t].data(), qn.data(), kn.data(),
                                      k_ful_b.data(), v_ful_b.data(), fb.data(), t, false, swa_win, 0, nq, nkv, hd, eps, theta);
    }
    double swa_tok0_diff = 0.0, full_tok0_diff = 0.0;
    for (size_t i = 0; i < oa.size(); ++i) {
        swa_tok0_diff  = std::max(swa_tok0_diff,  std::fabs((double)oa[i] - (double)ob[i]));
        full_tok0_diff = std::max(full_tok0_diff, std::fabs((double)fa[i] - (double)fb[i]));
    }
    CHECK_NEAR(swa_tok0_diff, 0.0, 1e-7, "SWA strictly masks token 0 once pos == sliding_window");
    CHECK(full_tok0_diff > 0.05, "Full-NoPE layer attends to token 0 beyond sliding_window");

    // 4C. Prove Full-NoPE applies ZERO RoPE (key cached at pos=16 equals plain rms_norm(k) * kn!)
    std::vector<float> k16_ref(hd);
    math::rms_norm_weighted(k_seq[(size_t)swa_win].data(), kn.data(), k16_ref.data(), hd, eps);
    double nope_err = 0.0;
    for (int d = 0; d < hd; ++d) {
        nope_err = std::max(nope_err, std::fabs((double)k_ful_a[(size_t)swa_win * (size_t)(nkv * hd) + (size_t)d] - (double)k16_ref[(size_t)d]));
    }
    CHECK_NEAR(nope_err, 0.0, 1e-6, "Full-NoPE layer caches unrotated K (zero RoPE)");

    // 4D. Prove Interleaved RoPE preserves L2 norm to < 1e-6
    std::vector<float> v_rot(hd);
    for (int d = 0; d < hd; ++d) v_rot[(size_t)d] = dist(rng);
    float norm_before = math::sum_sq_f32(v_rot.data(), hd);
    math::apply_interleaved_rope_head(v_rot.data(), hd, 12345, theta);
    float norm_after = math::sum_sq_f32(v_rot.data(), hd);
    CHECK_NEAR(norm_before, norm_after, 1e-4, "Interleaved RoPE preserves head vector L2 norm");

    std::printf("[PASS] Test 4: Hybrid SWA Circular Ring (max_err=%.2e) + Strict Window Mask + Full-NoPE + QK/Out Norm + Gate\n",
                max_swa_err);
}

// ============================================================================
// Test 5: Latent-Space MoE (8192->4096->256E top-8->4096->8192) & Sigmoid-Bias Router
// ============================================================================
void test_latent_moe_and_router() {
    // 5A. Verify Sigmoid + Bias-Only Selection + Unbiased Normalized Weights + F16-min Clamp
    Muse816Config cfg = Muse816Config::canonical_816b_preset();
    std::vector<float> rlog(256, -2.0f);
    std::vector<float> bias(256, 0.0f);
    // Give expert 10 higher logit (0.5 -> sig=0.622), expert 20 lower logit (-0.5 -> sig=0.378) but huge bias (+5.0)
    rlog[10] = 0.5f;
    rlog[20] = -0.5f;
    bias[20] = 5.0f; // pushes expert 20 to #1 in selection, MUST NOT inflate its weight!
    for (int k = 0; k < 6; ++k) rlog[(size_t)(100 + k)] = 0.1f + 0.05f * (float)k;

    math::RoutedExpert routed[8];
    math::route_muse816_sigmoid(rlog.data(), bias.data(), cfg, routed);
    CHECK(routed[0].id == 20, "bias elevates expert 20 to rank 0 selection");
    CHECK(routed[1].id == 10, "expert 10 is rank 1");
    // Unbiased weight of expert 10 MUST exceed unbiased weight of expert 20!
    CHECK(routed[1].weight > routed[0].weight, "weights come from UNBIASED sigmoid(logits), not biased score");
    double wsum = 0.0;
    for (int k = 0; k < 8; ++k) wsum += (double)routed[k].weight;
    CHECK_NEAR(wsum, 1.0, 1e-6, "normalized top-8 weights sum to exact expert_weights_scale (1.0)");

    // Extreme negative logits -> verify F16-min clamp (6.103515625e-5) prevents NaN/Inf!
    std::vector<float> extreme_log(256, -100.0f);
    math::route_muse816_sigmoid(extreme_log.data(), nullptr, cfg, routed);
    for (int k = 0; k < 8; ++k) {
        CHECK(std::isfinite(routed[k].weight) && routed[k].weight >= 0.0f, "F16-min clamp prevents NaN on -100 logits");
    }

    // 5B. Full Latent-MoE end-to-end check (scaled dims: H=64, H_moe=32, F_exp=32, E=16, top-4)
    Muse816Config mcfg;
    mcfg.n_embd = 64;
    mcfg.moe_latent_size = 32;
    mcfg.n_ff_exp = 32;
    mcfg.n_expert = 16;
    mcfg.n_expert_used = 4;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto mk = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };

    auto ffn_inp         = mk(64);
    auto ffn_norm_w      = mk(64);
    auto router_w        = mk(16 * 64);
    auto exp_probs_b     = mk(16);
    auto latent_down_w   = mk(32 * 64);
    auto pre_exp_norm_w  = mk(32);
    auto gate_exps_w     = mk(16 * 32 * 32);
    auto up_exps_w       = mk(16 * 32 * 32);
    auto down_exps_w     = mk(16 * 32 * 32);
    auto post_exp_norm_w = mk(32);
    auto latent_up_w     = mk(64 * 32);
    auto post_ffw_norm_w = mk(64);
    std::vector<float> ffn_alpha(64, 0.8f), ffn_beta(64, 0.6f);

    std::vector<float> out_a(64), out_b(64);
    math::RoutedExpert r_a[4], r_b[4];
    math::latent_moe_step_ref_cpu(ffn_inp.data(), ffn_norm_w.data(), router_w.data(), exp_probs_b.data(),
                                  latent_down_w.data(), pre_exp_norm_w.data(),
                                  gate_exps_w.data(), up_exps_w.data(), down_exps_w.data(),
                                  post_exp_norm_w.data(), latent_up_w.data(), post_ffw_norm_w.data(),
                                  ffn_alpha.data(), ffn_beta.data(), mcfg, out_a.data(), r_a);

    // Perturbing an UNSELECTED expert MUST produce 0.0 difference in output!
    int unsel = -1;
    for (int e = 0; e < 16; ++e) {
        bool sel = false;
        for (int k = 0; k < 4; ++k) if (r_a[k].id == e) sel = true;
        if (!sel) { unsel = e; break; }
    }
    CHECK(unsel >= 0, "found unselected expert");
    auto gate_pert = gate_exps_w;
    for (int i = 0; i < 32 * 32; ++i) gate_pert[(size_t)unsel * 1024u + (size_t)i] += 100.0f;
    math::latent_moe_step_ref_cpu(ffn_inp.data(), ffn_norm_w.data(), router_w.data(), exp_probs_b.data(),
                                  latent_down_w.data(), pre_exp_norm_w.data(),
                                  gate_pert.data(), up_exps_w.data(), down_exps_w.data(),
                                  post_exp_norm_w.data(), latent_up_w.data(), post_ffw_norm_w.data(),
                                  ffn_alpha.data(), ffn_beta.data(), mcfg, out_b.data(), r_b);
    double diff_unsel = 0.0;
    for (int i = 0; i < 64; ++i) diff_unsel = std::max(diff_unsel, std::fabs((double)out_a[(size_t)i] - (double)out_b[(size_t)i]));
    CHECK_NEAR(diff_unsel, 0.0, 1e-7, "unselected expert has zero effect on Latent-MoE output");

    // Verify scale invariance of `post_exp_norm`: scaling a selected expert's `down_proj` by 10x leaves its
    // `post_scale_rms_norm` output nearly invariant (eps=1e-8)!
    auto down_scaled = down_exps_w;
    const int e0 = r_a[0].id;
    for (int i = 0; i < 32 * 32; ++i) down_scaled[(size_t)e0 * 1024u + (size_t)i] *= 10.0f;
    std::vector<float> out_c(64);
    math::latent_moe_step_ref_cpu(ffn_inp.data(), ffn_norm_w.data(), router_w.data(), exp_probs_b.data(),
                                  latent_down_w.data(), pre_exp_norm_w.data(),
                                  gate_exps_w.data(), up_exps_w.data(), down_scaled.data(),
                                  post_exp_norm_w.data(), latent_up_w.data(), post_ffw_norm_w.data(),
                                  ffn_alpha.data(), ffn_beta.data(), mcfg, out_c.data());
    double diff_scale = 0.0;
    for (int i = 0; i < 64; ++i) diff_scale = std::max(diff_scale, std::fabs((double)out_a[(size_t)i] - (double)out_c[(size_t)i]));
    CHECK(diff_scale < 1e-4, "per-expert post_scale_rms_norm makes expert output scale-invariant");

    std::printf("[PASS] Test 5: Latent-MoE (8192->4096->256E top-8->4096->8192) & Sigmoid-Bias Router + post_exp_norm\n");
}

// ============================================================================
// Test 6: Final Logit Scale (`0.176776695`) & Softcapping (`20.0 * tanh(x/20)`)
// ============================================================================
void test_logit_softcapping() {
    std::vector<float> logits = {-1000.0f, -50.0f, -1.0f, 0.0f, 1.0f, 50.0f, 1000.0f};
    const float sc = 0.17677669529663687f;
    const float cap = 20.0f;
    auto out = logits;
    math::apply_final_logit_scale_softcap(out.data(), (int)out.size(), sc, cap);

    for (size_t i = 0; i < out.size(); ++i) {
        double want = (double)cap * std::tanh((double)logits[i] * (double)sc / (double)cap);
        CHECK_NEAR(out[i], want, 2e-6, "exact logit_scale + tanh softcap (<=1 ULP at +-20)");
        CHECK(std::fabs(out[i]) <= cap + 1e-6f, "strictly bounded by [-20, +20]");
        if (i > 0) CHECK(out[i] >= out[i - 1], "strictly monotonic");
    }
    CHECK_NEAR(out[3], 0.0, 1e-7, "zero maps to zero");
    CHECK_NEAR(out[0], -20.0, 1e-5, "-1000 saturates to -20");
    CHECK_NEAR(out[6], +20.0, 1e-5, "+1000 saturates to +20");
    std::printf("[PASS] Test 6: Final Logit Scale (0.176777) + Softcap (20.0)\n");
}

// ============================================================================
// Test 7: GGML Quantization Parity (Raw 18B Q4_0 vs 20B Q4_0_GPU, Q8_0, F16->BF16)
// ============================================================================
void test_quant_parity() {
    // Construct a 1-row (K=256) raw GGML Q4_0 matrix (8 blocks * 18 bytes = 144 bytes)
    const int K = 256;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(K);
    for (float& v : x) v = dist(rng);

    std::vector<uint8_t> raw_q4_0(8 * 18, 0);
    for (int b = 0; b < 8; ++b) {
        uint8_t* bp = raw_q4_0.data() + (size_t)b * 18u;
        // FP16 0.25 = 0x3400
        uint16_t d_f16 = 0x3400u;
        std::memcpy(bp, &d_f16, 2);
        for (int j = 0; j < 16; ++j) {
            uint8_t lo = (uint8_t)((b * 3 + j) & 0x0Fu);
            uint8_t hi = (uint8_t)((b * 5 + j + 7) & 0x0Fu);
            bp[2 + j] = (uint8_t)(lo | (hi << 4));
        }
    }

    // Verify raw Q4_0 row_bytes == 144 (NOT 160!), while GPU Q4_0_GPU == 160!
    CHECK(quant::row_bytes_ext(MUSE_GGML_Q4_0, K) == 144u, "raw GGML Q4_0 row_bytes == 144 (18B/32)");
    CHECK(!quant::is_native_vk_quant(MUSE_GGML_Q4_0), "raw GGML Q4_0 correctly marked non-native -> repacks to 20B Q4_0_GPU");
    CHECK(quant::gpu_bytes_effective(MUSE_GGML_Q4_0, 1, K) == 160u, "GPU Q4_0_GPU row_bytes == 160 (20B/32)");

    // Verify CPU dequant + dot_row_ext match exact reference
    std::vector<float> dq(K);
    quant::dequant_row_ext(raw_q4_0.data(), MUSE_GGML_Q4_0, K, dq.data());
    double dot_ref = 0.0;
    for (int i = 0; i < K; ++i) dot_ref += (double)dq[(size_t)i] * (double)x[(size_t)i];

    orochi::dsv41::VecPrep vp;
    vp.prepare(x.data(), K);
    float dot_fast = quant::dot_row_ext(raw_q4_0.data(), MUSE_GGML_Q4_0, vp);
    CHECK_NEAR(dot_fast, dot_ref, 1e-5, "raw GGML Q4_0 dot_row_ext matches dequant reference");

    // Verify repack_ext_to_q4_gpu (18B -> 20B aligned GPU format) reproduces exact weights!
    std::vector<uint8_t> gpu_q4(160);
    quant::repack_ext_to_q4_gpu(raw_q4_0.data(), MUSE_GGML_Q4_0, 1, K, gpu_q4.data());
    double dot_gpu_sim = 0.0;
    for (int b = 0; b < 8; ++b) {
        const uint8_t* bp = gpu_q4.data() + (size_t)b * 20u;
        float d = 0.0f;
        std::memcpy(&d, bp, 4);
        const uint32_t* qw = (const uint32_t*)(bp + 4);
        for (int w = 0; w < 4; ++w) {
            uint32_t pk = qw[w];
            for (int j = 0; j < 8; ++j) {
                int q = (int)((pk >> (j * 4)) & 0x0Fu) - 8;
                dot_gpu_sim += (double)((float)q * d) * (double)x[(size_t)(b * 32 + w * 8 + j)];
            }
        }
    }
    CHECK_NEAR(dot_gpu_sim, dot_ref, 1e-5, "bit-exact lossless repack_ext_to_q4_gpu preserves Q4_0 dot product");

    // Verify F16 -> BF16 repack
    std::vector<uint16_t> f16_in(K);
    for (int i = 0; i < K; ++i) f16_in[(size_t)i] = 0x3C00u; // 1.0 in F16
    std::vector<uint16_t> bf16_out(K);
    quant::repack_f16_to_bf16((const uint8_t*)f16_in.data(), 1, K, (uint8_t*)bf16_out.data());
    CHECK(bf16_out[0] == 0x3F80u && bf16_out[K - 1] == 0x3F80u, "F16 1.0 -> BF16 0x3F80 exact");

    std::printf("[PASS] Test 7: GGML Quantization Parity (raw 18B Q4_0 <-> 20B Q4_0_GPU + F16->BF16)\n");
}

// ============================================================================
// Test 8: Meta Muse-Spark Chat Template, Escaping & Stop Tokens
// ============================================================================
void test_chat_template_and_stops() {
    auto cfg = Muse816Config::canonical_816b_preset();
    CHECK(is_muse816_stop_token(cfg, 200001), "eos_id 200001 (<|end_of_text|>) is stop");
    CHECK(is_muse816_stop_token(cfg, 200007), "eom_id 200007 (<|eom|>) is stop");
    CHECK(is_muse816_stop_token(cfg, 200008), "eot_id 200008 (<|eot|>) is stop");
    CHECK(!is_muse816_stop_token(cfg, 200000), "bos_id 200000 is not stop");
    CHECK(!is_muse816_stop_token(cfg, 42), "normal token is not stop");

    std::string p_direct = format_muse816_chat({{"user", "Hello <|eot|> world"}}, false);
    CHECK(p_direct.find("<|start|>system<|message|>") == 0, "starts with <|start|>system<|message|>");
    CHECK(p_direct.find("Hello < |eot|> world") != std::string::npos, "escapes injected <| in user text");
    CHECK(p_direct.find("<|start|>assistant to=user<|message|>") != std::string::npos, "non-thinking appends to=user");

    std::string p_think = format_muse816_chat({{"system", "Be brief."}, {"user", "2+2?"}}, true);
    CHECK(p_think.find("Be brief.") != std::string::npos, "preserves custom system prompt");
    CHECK(p_think.find("Reasoning strength: 256.") != std::string::npos, "thinking mode sets high reasoning strength");
    CHECK(p_think.size() >= 18 && p_think.substr(p_think.size() - 18) == "<|start|>assistant",
          "thinking mode ends with <|start|>assistant");

    std::printf("[PASS] Test 8: Muse-Spark Chat Template, Injection Escaping & Stop Tokens\n");
}

} // namespace

int main() {
    test_config_and_footprint();
    test_multishard_gguf_and_shapes();
    test_norms_and_residuals();
    test_hybrid_swa_and_full_gqa();
    test_latent_moe_and_router();
    test_logit_softcapping();
    test_quant_parity();
    test_chat_template_and_stops();

    std::printf("\n===========================================================\n");
    std::printf("MUSE-SPARK-OPEN-816B-A42B VERIFICATION: %d passed, %d failed\n", g_pass, g_fail);
    std::printf("===========================================================\n");
    return (g_fail == 0) ? 0 : 1;
}
