#pragma once
// tiered_muse816_engine.hpp — Pure Vulkan 1.2 + AVX-512 4-Tier Engine for Meta Muse-Spark-Open-816B-A42B
// Architecture: GGUF `general.architecture = "muse-spark"` (`MuseSparkForConditionalGeneration` / `muse_spark_text`)
//
// Verified against live:
//   - `meta-models/Muse-Spark-Open-816B-A42B-NVFP4` & `Interchained/Muse-Spark-Open-816B-A42B-GGUF` `config.json`
//   - Live GGUF v3 headers (`Interchained/Muse-Spark-Open-816B-A42B-GGUF`, `ggml-org/Muse-Spark-Open-816B-A42B-GGUF`,
//     `unsloth/Muse-Spark-Open-816B-A42B-GGUF` — 1,429 tensors across 62 layers)
//   - Upstream `ggml-org/llama.cpp` PR #30616 (`src/models/muse-spark.cpp`, `conversion/muse_spark.py`, `src/llama-graph.cpp`)
//
// Exact Architectural Spec (819.99B total / 816.68B non-emb, 46.09B active / 42.78B non-emb):
//   - 62 Transformer layers, H=8192, V=202,048 (untied), 1,048,576 context window
//   - Token embedding applies weightless RMSNorm (eps=1e-5) before layer 0
//   - Hybrid GQA Attention (128Q / 16KV / head_dim=64, kq_scale=1/sqrt(64)=0.125):
//       * 46 Sliding-Window layers (`il % 4 != 1`): window=2048 + Interleaved RoPE (`theta=500000.0`)
//       * 16 Full-Attention layers (`il % 4 == 1`): NoPE (zero RoPE) + full causal attention -> 1M context
//       * Per-head QK-norm (`attn_q_norm` carries folded MetaP `qk_scale_factor=5.4730064863875`, `attn_k_norm=1.0`)
//       * Per-head weightless RMSNorm on attention output (eps=1e-5) * `sigmoid(attn_gate @ attn_inp)` before `W_o`
//       * Post-attention weightless RMSNorm (`post_norm_eps=1e-8`)
//       * Norm-preserving residual blend (`attn_resid_alpha * inpSA + attn_resid_beta * cur`, `alpha^2 + beta^2 = 1`)
//   - Latent-Space MoE (all 62 layers, 256 experts, top-8, 0 shared experts):
//       * Router (`ffn_gate_inp` [8192, 256], folded MetaP `output_multiplier=0.176776695`) reads FULL 8192-dim stream
//       * Sigmoid gating + `exp_probs_b.bias` selection-only correction + unbiased top-8 weight normalization
//       * Latent down (`8192 -> 4096`) + `ffn_pre_exp_norm` (eps=1e-5) -> 256 experts in 4096 latent space (`F_exp=4096`)
//       * Per-expert `ffn_post_exp_norm`: scale FIRST then weightless RMSNorm (`rms_norm(x * w, 1e-8)`) BEFORE weighting!
//       * Latent up (`4096 -> 8192`) -> `post_ffw_norm`: scale FIRST then weightless RMSNorm (`rms_norm(x * w, 1e-8)`)
//       * Norm-preserving FFN residual blend (`ffn_resid_alpha * ffn_inp + ffn_resid_beta * cur`)
//   - Output Head: `output_norm` (eps=1e-5) -> `output.weight` -> `* logit_scale (0.176776695)` -> `20.0 * tanh(x / 20.0)`
//
// Strict 4-Tier Memory Hierarchy (Zero CUDA · Zero Python · Consumer-GPU Safe):
//   - Tier-0  (Device-Local VRAM):  Dense Q/K/V/O/Gate/Latent/Router/Head + Hybrid FP16 SWA-2112 Ring / Full KV + Hot Experts
//   - Tier-1A (Pinned HostGPU RAM): Zero-Copy PCIe-readable Warm Experts (+ graceful dense spill on 8-16 GB GPUs!)
//   - Tier-1B (CPU RAM LRU):        Strict bounded raw expert cache (honors OROCHI_RAM_CAP_MB)
//   - Tier-2  (NVMe O_DIRECT):      Cold routed experts streamed via persistent pread (0 page-cache bloat)

#include "cpu_pool.hpp"
#include "iq_quant.hpp"
#include "iq_tables.hpp"
#include "os_io_compat.hpp"
#include "tiered_common.hpp"

#ifndef OROCHI_MUSE816_NO_VULKAN
#include "vk_iq_backend.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <list>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif

namespace orochi::muse816 {

// ============================================================================
// Part 1: Exact `muse-spark` Config, Math Primitives, Quant Suite & GGUF I/O
// ============================================================================

enum MuseGgmlType : uint32_t {
    MUSE_GGML_F32     = 0,
    MUSE_GGML_F16     = 1,
    MUSE_GGML_Q4_0    = 2,
    MUSE_GGML_Q4_1    = 3,
    MUSE_GGML_Q5_0    = 6,
    MUSE_GGML_Q5_1    = 7,
    MUSE_GGML_Q8_0    = 8,
    MUSE_GGML_Q2_K    = 10,
    MUSE_GGML_Q3_K    = 11,
    MUSE_GGML_Q4_K    = 12,
    MUSE_GGML_Q5_K    = 13,
    MUSE_GGML_Q6_K    = 14,
    MUSE_GGML_IQ2_XXS = 16,
    MUSE_GGML_IQ2_XS  = 17,
    MUSE_GGML_IQ3_XXS = 18,
    MUSE_GGML_IQ1_S   = 19,
    MUSE_GGML_IQ4_NL  = 20,
    MUSE_GGML_IQ3_S   = 21,
    MUSE_GGML_IQ2_S   = 22,
    MUSE_GGML_IQ4_XS  = 23,
    MUSE_GGML_IQ1_M   = 29,
    MUSE_GGML_BF16    = 30,
    MUSE_GGML_MXFP4   = 39,
    MUSE_GGML_Q1_0    = 41,
};

struct Muse816Config {
    std::string arch = "muse-spark";
    std::string model_name = "Muse-Spark-Open-816B-A42B";
    std::string tokenizer_pre = "gpt-4o";

    // Core Transformer backbone
    int n_layer = 62;
    int n_embd = 8192;
    int n_ff_config = 16384;          // config.json intermediate_size (all 62 layers are sparse Latent-MoE)
    int n_vocab = 202048;
    int max_pos = 1048576;

    // Hybrid GQA Attention (46 SWA-2048 w/ RoPE + 16 Full-NoPE)
    int n_head = 128;
    int n_head_kv = 16;
    int head_dim = 64;
    int sliding_window = 2048;
    float rope_freq_base = 500000.0f;
    float rope_freq_base_swa = 500000.0f;
    std::vector<uint8_t> is_swa;      // [n_layer]: 1 = sliding_attention+RoPE, 0 = full_attention+NoPE

    // Latent-Space MoE (all 62 layers, 0 shared experts)
    int moe_latent_size = 4096;
    int n_ff_exp = 4096;
    int n_expert = 256;
    int n_expert_used = 8;
    int n_expert_shared = 0;
    int expert_gating_func = 2;       // 2 = SIGMOID
    float expert_weights_scale = 1.0f;
    bool expert_weights_norm = true;

    // MetaP scaling, norms, residual gate, and logit softcapping
    float rms_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float logit_scale = 0.17677669529663687f; // output_multiplier = 1 / (4 * sqrt(2))
    float final_logit_softcapping = 20.0f;
    float qk_scale_factor = 5.4730064863875f; // folded into attn_q_norm in GGUF
    float residual_gate_temperature = 0.3f;
    static constexpr float RESIDUAL_GATE_EPS = 1e-3f;

    // Special tokens (verified from live tokenizer_config.json & GGUF KV)
    int bos_id = 200000;
    int eos_id = 200001; // <|end_of_text|>
    int eom_id = 200007; // <|eom|>
    int eot_id = 200008; // <|eot|>
    int pad_id = 200018; // <|finetune_right_pad|>

    Muse816Config() { init_default_swa_pattern(); }

    void init_default_swa_pattern() {
        is_swa.resize((size_t)std::max(0, n_layer));
        for (int il = 0; il < n_layer; ++il) {
            // Exact verified pattern from live config.json & GGUF:
            // layer 0: SWA, layer 1: Full, layers 2..4: SWA, layer 5: Full, ..., layer 61: Full
            is_swa[(size_t)il] = ((il % 4) != 1) ? 1u : 0u;
        }
    }

    bool layer_is_swa(int il) const {
        if (il < 0 || il >= (int)is_swa.size()) return ((il % 4) != 1);
        return is_swa[(size_t)il] != 0u;
    }

    int count_swa_layers() const {
        int c = 0;
        for (int il = 0; il < n_layer; ++il) if (layer_is_swa(il)) ++c;
        return c;
    }

    int count_full_layers() const { return n_layer - count_swa_layers(); }
    int gqa_group_size() const { return (n_head_kv > 0) ? (n_head / n_head_kv) : 1; }
    int kv_dim() const { return n_head_kv * head_dim; }         // 1024
    int q_dim() const { return n_head * head_dim; }             // 8192
    float kq_scale() const { return 1.0f / std::sqrt((float)head_dim); } // 0.125f

    static Muse816Config canonical_816b_preset() {
        Muse816Config c;
        c.init_default_swa_pattern();
        return c;
    }
};

struct Muse816TensorExpectation {
    std::string name;
    std::vector<int64_t> dims; // GGML dimension order: [ne0, ne1, ne2]
    bool required = true;
};

// Exact 1,429-tensor manifest verified against live Interchained/ggml-org/unsloth GGUF v3 headers:
// 3 global tensors + 62 layers * 23 per-layer tensors = 1,429 tensors!
inline std::vector<Muse816TensorExpectation> expected_muse816_tensors(const Muse816Config& cfg) {
    std::vector<Muse816TensorExpectation> out;
    out.reserve((size_t)cfg.n_layer * 23u + 3u);

    const int64_t H   = cfg.n_embd;
    const int64_t HM  = cfg.moe_latent_size;
    const int64_t F   = cfg.n_ff_exp;
    const int64_t E   = cfg.n_expert;
    const int64_t Q   = cfg.q_dim();
    const int64_t KV  = cfg.kv_dim();
    const int64_t HD  = cfg.head_dim;
    const int64_t V   = cfg.n_vocab;

    out.push_back({"token_embd.weight",  {H, V}, true});
    out.push_back({"output_norm.weight", {H},    true});
    out.push_back({"output.weight",      {H, V}, true});

    for (int il = 0; il < cfg.n_layer; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";

        // Attention block (10 tensors)
        out.push_back({p + "attn_norm.weight",        {H},     true});
        out.push_back({p + "attn_q.weight",           {H, Q},  true});
        out.push_back({p + "attn_q_norm.weight",      {HD},    true});
        out.push_back({p + "attn_k.weight",           {H, KV}, true});
        out.push_back({p + "attn_k_norm.weight",      {HD},    true});
        out.push_back({p + "attn_v.weight",           {H, KV}, true});
        out.push_back({p + "attn_gate.weight",        {H, Q},  true});
        out.push_back({p + "attn_output.weight",      {Q, H},  true});
        out.push_back({p + "attn_resid_alpha.weight", {H},     true});
        out.push_back({p + "attn_resid_beta.weight",  {H},     true});

        // Latent-MoE block (13 tensors -> total 23 per layer!)
        out.push_back({p + "ffn_norm.weight",          {H},       true});
        out.push_back({p + "ffn_gate_inp.weight",      {H, E},    true});
        out.push_back({p + "exp_probs_b.bias",         {E},       true});
        out.push_back({p + "ffn_latent_down.weight",   {H, HM},   true});
        out.push_back({p + "ffn_pre_exp_norm.weight",  {HM},      true});
        out.push_back({p + "ffn_gate_exps.weight",     {HM, F, E}, true});
        out.push_back({p + "ffn_up_exps.weight",       {HM, F, E}, true});
        out.push_back({p + "ffn_down_exps.weight",     {F, HM, E}, true});
        out.push_back({p + "ffn_post_exp_norm.weight", {HM},      true});
        out.push_back({p + "ffn_latent_up.weight",     {HM, H},   true});
        out.push_back({p + "post_ffw_norm.weight",     {H},       true});
        out.push_back({p + "ffn_resid_alpha.weight",   {H},       true});
        out.push_back({p + "ffn_resid_beta.weight",    {H},       true});
    }
    return out;
}

inline bool validate_muse816_tensor_shapes(const Muse816Config& cfg,
                                           const std::unordered_map<std::string, std::vector<int64_t>>& found_dims,
                                           std::string* err_out = nullptr) {
    auto expected = expected_muse816_tensors(cfg);
    for (const auto& exp : expected) {
        auto it = found_dims.find(exp.name);
        if (it == found_dims.end()) {
            if (exp.required) {
                if (err_out) *err_out = "Missing required Muse-Spark tensor: " + exp.name;
                return false;
            }
            continue;
        }
        if (it->second != exp.dims) {
            if (err_out) {
                std::string got = "[", want = "[";
                for (size_t i = 0; i < it->second.size(); ++i) {
                    if (i) got += ",";
                    got += std::to_string(it->second[i]);
                }
                got += "]";
                for (size_t i = 0; i < exp.dims.size(); ++i) {
                    if (i) want += ",";
                    want += std::to_string(exp.dims[i]);
                }
                want += "]";
                *err_out = "Shape mismatch on " + exp.name + ": got " + got + " want " + want;
            }
            return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Exact CPU + AVX-512 Mathematical Primitives (100% parity with upstream llama.cpp)
// ----------------------------------------------------------------------------
namespace math {

struct RoutedExpert {
    int id = 0;
    float weight = 0.0f;
};

static inline float sigmoid_f32(float x) {
    if (x >= 0.0f) {
        float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = std::exp(x);
        return z / (1.0f + z);
    }
}

static inline float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

static inline float sum_sq_f32(const float* x, int D) {
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        acc = _mm512_fmadd_ps(v, v, acc);
    }
    float ss = _mm512_reduce_add_ps(acc);
    for (; i < D; ++i) ss += x[i] * x[i];
    return ss;
#else
    double ss = 0.0;
    for (int i = 0; i < D; ++i) ss += (double)x[i] * (double)x[i];
    return (float)ss;
#endif
}

// Weightless RMSNorm: out[i] = x[i] / sqrt(mean(x^2) + eps)
// Used for: token embedding norm (eps=1e-5), per-head attention output norm (eps=1e-5), post-attention norm (eps=1e-8)
static inline void rms_norm_weightless(const float* x, float* out, int D, float eps) {
    float inv = 1.0f / std::sqrt(sum_sq_f32(x, D) / (float)D + eps);
#if defined(__AVX512F__)
    __m512 vinv = _mm512_set1_ps(inv);
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv));
    }
    for (; i < D; ++i) out[i] = x[i] * inv;
#else
    for (int i = 0; i < D; ++i) out[i] = x[i] * inv;
#endif
}

// Weighted RMSNorm: out[i] = (x[i] / sqrt(mean(x^2) + eps)) * w[i]
// Used for: attn_norm, attn_q_norm, attn_k_norm, ffn_norm, ffn_pre_exp_norm, output_norm
static inline void rms_norm_weighted(const float* x, const float* w, float* out, int D, float eps) {
    float inv = 1.0f / std::sqrt(sum_sq_f32(x, D) / (float)D + eps);
#if defined(__AVX512F__)
    __m512 vinv = _mm512_set1_ps(inv);
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 vw = _mm512_loadu_ps(w + i);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
    }
    for (; i < D; ++i) out[i] = x[i] * inv * w[i];
#else
    for (int i = 0; i < D; ++i) out[i] = x[i] * inv * w[i];
#endif
}

// Exact Muse-Spark Post-Scale-Then-RMSNorm: out = rms_norm(x * w, post_norm_eps)
// NOTE: Multiplies by `w` FIRST, then normalizes to unit RMS (eps=1e-8)!
// Used for: per-expert `ffn_post_exp_norm` (D=4096) AND `post_ffw_norm` (D=8192).
static inline void post_scale_rms_norm(const float* x, const float* w, float* out, int D, float post_eps) {
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m512 s = _mm512_mul_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(w + i));
        _mm512_storeu_ps(out + i, s);
        acc = _mm512_fmadd_ps(s, s, acc);
    }
    float ss = _mm512_reduce_add_ps(acc);
    for (; i < D; ++i) {
        float s = x[i] * w[i];
        out[i] = s;
        ss += s * s;
    }
    float inv = 1.0f / std::sqrt(ss / (float)D + post_eps);
    __m512 vinv = _mm512_set1_ps(inv);
    i = 0;
    for (; i + 16 <= D; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(out + i), vinv));
    }
    for (; i < D; ++i) out[i] *= inv;
#else
    double ss = 0.0;
    for (int i = 0; i < D; ++i) {
        float s = x[i] * w[i];
        out[i] = s;
        ss += (double)s * (double)s;
    }
    float inv = 1.0f / std::sqrt((float)(ss / (double)D) + post_eps);
    for (int i = 0; i < D; ++i) out[i] *= inv;
#endif
}

// Exact norm-preserving residual gate fold (matches conversion/muse_spark.py):
//   w = raw_gate / temp
//   beta = sigmoid(w)
//   alpha = sqrt(max(sigmoid(-w) * (1 + beta), 1e-3))
// Satisfies alpha^2 + beta^2 = 1 whenever sigmoid(-w)*(1 + beta) >= 1e-3!
static inline void norm_preserving_resid_coeffs(const float* raw_gate, float temp,
                                                float* alpha_out, float* beta_out, int D,
                                                float eps_floor = Muse816Config::RESIDUAL_GATE_EPS) {
    for (int i = 0; i < D; ++i) {
        float w = raw_gate[i] / temp;
        float beta = sigmoid_f32(w);
        float alpha_sq = sigmoid_f32(-w) * (1.0f + beta);
        if (alpha_sq < eps_floor) alpha_sq = eps_floor;
        alpha_out[i] = std::sqrt(alpha_sq);
        beta_out[i] = beta;
    }
}

// Exact norm-preserving residual blend: out[i] = alpha[i] * res[i] + beta[i] * branch[i]
static inline void norm_preserving_resid_add(const float* res, const float* branch,
                                             const float* alpha, const float* beta,
                                             float* out, int D) {
#if defined(__AVX512F__)
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m512 va = _mm512_mul_ps(_mm512_loadu_ps(alpha + i), _mm512_loadu_ps(res + i));
        __m512 vb = _mm512_fmadd_ps(_mm512_loadu_ps(beta + i), _mm512_loadu_ps(branch + i), va);
        _mm512_storeu_ps(out + i, vb);
    }
    for (; i < D; ++i) out[i] = alpha[i] * res[i] + beta[i] * branch[i];
#else
    for (int i = 0; i < D; ++i) out[i] = alpha[i] * res[i] + beta[i] * branch[i];
#endif
}

// Exact Interleaved RoPE (LLAMA_ROPE_TYPE_NORM): rotates adjacent pairs (2i, 2i+1).
// Applied ONLY on sliding-window layers (`is_swa[il] == true`), theta = 500000.0f, head_dim = 64.
static inline void apply_interleaved_rope_head(float* v, int head_dim, int pos, float theta = 500000.0f) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        float freq = std::pow(theta, -2.0f * (float)i / (float)head_dim);
        float ang  = (float)pos * freq;
        float c    = std::cos(ang);
        float s    = std::sin(ang);
        float xe   = v[2 * i];
        float xo   = v[2 * i + 1];
        v[2 * i]     = xe * c - xo * s;
        v[2 * i + 1] = xo * c + xe * s;
    }
}

// Exact Muse-Spark Sigmoid + Bias-Corrected Top-K Router (E=256, K=8, scale=1.0, norm=true):
//   - probs[e] = sigmoid(router_logits[e])
//   - selection_scores[e] = probs[e] + exp_probs_b[e]
//   - Select top-K by selection_scores; gather UNBIASED probs[e]
//   - Normalize by max(sum, 6.103515625e-5f) (exact llama.cpp F16-min clamp) * expert_weights_scale
static inline void route_muse816_sigmoid(const float* router_logits,
                                         const float* exp_probs_b,
                                         const Muse816Config& cfg,
                                         RoutedExpert* out_routed) {
    const int NE = cfg.n_expert;
    const int TK = std::min(cfg.n_expert_used, NE);

    std::vector<float> probs((size_t)NE);
    std::vector<std::pair<float, int>> cands((size_t)NE);
    for (int e = 0; e < NE; ++e) {
        float p = sigmoid_f32(router_logits[e]);
        probs[(size_t)e] = p;
        float sel = p + (exp_probs_b ? exp_probs_b[e] : 0.0f);
        cands[(size_t)e] = {sel, e};
    }

    std::partial_sort(cands.begin(), cands.begin() + TK, cands.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });

    double wsum = 0.0;
    for (int k = 0; k < TK; ++k) wsum += (double)probs[(size_t)cands[(size_t)k].second];

    // Exact llama.cpp `build_moe_ffn` normalization: clamp sum >= 2^-14 (6.103515625e-5)
    constexpr double kF16Min = 6.103515625e-5;
    double denom = cfg.expert_weights_norm ? std::max(wsum, kF16Min) : 1.0;
    double mult  = (double)cfg.expert_weights_scale / denom;

    for (int k = 0; k < TK; ++k) {
        int eid = cands[(size_t)k].second;
        out_routed[k].id     = eid;
        out_routed[k].weight = (float)((double)probs[(size_t)eid] * mult);
    }
}

// Exact Final Logit Scale + Softcapping:
//   logits[v] = logits[v] * logit_scale
//   if (softcap > 0): logits[v] = softcap * tanh(logits[v] / softcap)
static inline void apply_final_logit_scale_softcap(float* logits, int n_vocab,
                                                   float logit_scale, float softcap) {
    if (softcap > 0.0f) {
        const float inv_cap = 1.0f / softcap;
        for (int i = 0; i < n_vocab; ++i) {
            float v = logits[i] * logit_scale;
            logits[i] = softcap * std::tanh(v * inv_cap);
        }
    } else {
        for (int i = 0; i < n_vocab; ++i) logits[i] *= logit_scale;
    }
}

// Exact CPU reference for one Hybrid SWA/Full GQA Attention step (supports circular SWA ring OR linear cache!):
//   Input: `q_raw` [nq*hd], `k_raw` [nkv*hd], `v_raw` [nkv*hd], `gate_raw` [nq*hd]
//   Applies: per-head QK-norm -> conditional Interleaved RoPE (if is_swa) -> KV write (ring if kv_ring>0 && is_swa) ->
//            causal/SWA GQA softmax attention -> per-head weightless output RMSNorm -> sigmoid(gate) mul -> `out_gated` [nq*hd]
static inline void gqa_hybrid_step_ref_cpu(
    const float* q_raw,
    const float* k_raw,
    const float* v_raw,
    const float* gate_raw,
    const float* attn_q_norm, // [head_dim]
    const float* attn_k_norm, // [head_dim]
    float* k_cache,           // [cache_slots * nkv * head_dim]
    float* v_cache,           // [cache_slots * nkv * head_dim]
    float* out_gated,         // [nq * head_dim]
    int pos,
    bool is_swa,
    int swa_win,
    int kv_ring,
    int nq,
    int nkv,
    int hd,
    float rms_eps,
    float rope_theta)
{
    const int kv_dim = nkv * hd;
    const int gqa_grp = nq / nkv;
    const float kq_scale = 1.0f / std::sqrt((float)hd);

    // 1. QK-norm + conditional RoPE on K, store (K, V) into slot
    const int w_slot = (is_swa && kv_ring > 0) ? (pos % kv_ring) : pos;
    float* k_dst = k_cache + (size_t)w_slot * (size_t)kv_dim;
    float* v_dst = v_cache + (size_t)w_slot * (size_t)kv_dim;
    std::memcpy(v_dst, v_raw, (size_t)kv_dim * sizeof(float));

    for (int hk = 0; hk < nkv; ++hk) {
        float* kh = k_dst + (size_t)hk * (size_t)hd;
        rms_norm_weighted(k_raw + (size_t)hk * (size_t)hd, attn_k_norm, kh, hd, rms_eps);
        if (is_swa) apply_interleaved_rope_head(kh, hd, pos, rope_theta);
    }

    // 2. Per-Q-head Q-norm + conditional RoPE + causal/SWA GQA Flash-Attention + per-head weightless out norm + sigmoid gate
    const int t_start = (is_swa && swa_win > 0 && pos >= swa_win) ? (pos - swa_win + 1) : 0;
    std::vector<float> qh((size_t)hd);
    std::vector<float> oh((size_t)hd);

    for (int h = 0; h < nq; ++h) {
        const int hk = h / gqa_grp;
        rms_norm_weighted(q_raw + (size_t)h * (size_t)hd, attn_q_norm, qh.data(), hd, rms_eps);
        if (is_swa) apply_interleaved_rope_head(qh.data(), hd, pos, rope_theta);

        float m_max = -1e30f;
        float l_sum = 0.0f;
        std::fill(oh.begin(), oh.end(), 0.0f);

        for (int t = t_start; t <= pos; ++t) {
            const int r_slot = (is_swa && kv_ring > 0) ? (t % kv_ring) : t;
            const float* kt = k_cache + (size_t)r_slot * (size_t)kv_dim + (size_t)hk * (size_t)hd;
            const float* vt = v_cache + (size_t)r_slot * (size_t)kv_dim + (size_t)hk * (size_t)hd;

            double dot = 0.0;
            for (int d = 0; d < hd; ++d) dot += (double)qh[(size_t)d] * (double)kt[d];
            float sc = (float)(dot * (double)kq_scale);
            float m_new = std::max(m_max, sc);
            float alpha = std::exp(m_max - m_new);
            float p = std::exp(sc - m_new);
            for (int d = 0; d < hd; ++d) oh[(size_t)d] = oh[(size_t)d] * alpha + p * vt[d];
            l_sum = l_sum * alpha + p;
            m_max = m_new;
        }
        float inv_l = 1.0f / (l_sum + 1e-12f);
        for (int d = 0; d < hd; ++d) oh[(size_t)d] *= inv_l;

        // Per-head weightless RMSNorm (eps=rms_eps)
        rms_norm_weightless(oh.data(), oh.data(), hd, rms_eps);

        // Multiply by sigmoid(gate)
        const float* gh = gate_raw + (size_t)h * (size_t)hd;
        float* dst = out_gated + (size_t)h * (size_t)hd;
        for (int d = 0; d < hd; ++d) dst[d] = oh[(size_t)d] * sigmoid_f32(gh[d]);
    }
}

// Exact CPU reference for Latent-Space MoE Block (dense matrices passed as row-major F32 for unit verification)
// Verifies the entire Muse-Spark MoE path:
//   ffn_norm -> router(full H) + latent_down(H->HM) -> pre_exp_norm(HM) ->
//   top-K experts (SwiGLU in HM->F->HM + post_scale_rms_norm(ffn_post_exp_norm, 1e-8) BEFORE weight mul) ->
//   latent_up(HM->H) -> post_scale_rms_norm(post_ffw_norm, 1e-8) -> norm_preserving_resid(alpha, beta)
static inline void latent_moe_step_ref_cpu(
    const float* ffn_inp,          // [H]
    const float* ffn_norm_w,       // [H]
    const float* router_w,         // [E, H]
    const float* exp_probs_b,      // [E]
    const float* latent_down_w,    // [HM, H]
    const float* pre_exp_norm_w,   // [HM]
    const float* gate_exps_w,      // [E, F, HM]
    const float* up_exps_w,        // [E, F, HM]
    const float* down_exps_w,      // [E, HM, F]
    const float* post_exp_norm_w,  // [HM]
    const float* latent_up_w,      // [H, HM]
    const float* post_ffw_norm_w,  // [H]
    const float* ffn_resid_alpha,  // [H]
    const float* ffn_resid_beta,   // [H]
    const Muse816Config& cfg,
    float* out_h,                  // [H]
    RoutedExpert* routed_out = nullptr)
{
    const int H  = cfg.n_embd;
    const int HM = cfg.moe_latent_size;
    const int F  = cfg.n_ff_exp;
    const int E  = cfg.n_expert;
    const int TK = cfg.n_expert_used;

    auto matvec = [](const float* W, const float* x, float* y, int N, int K) {
        for (int r = 0; r < N; ++r) {
            const float* wr = W + (size_t)r * (size_t)K;
            double acc = 0.0;
            for (int c = 0; c < K; ++c) acc += (double)wr[c] * (double)x[c];
            y[r] = (float)acc;
        }
    };

    std::vector<float> cur((size_t)H);
    rms_norm_weighted(ffn_inp, ffn_norm_w, cur.data(), H, cfg.rms_eps);

    // Router reads FULL stream `cur` [H]
    std::vector<float> rlog((size_t)E);
    matvec(router_w, cur.data(), rlog.data(), E, H);

    std::vector<RoutedExpert> routed((size_t)TK);
    route_muse816_sigmoid(rlog.data(), exp_probs_b, cfg, routed.data());
    if (routed_out) {
        for (int k = 0; k < TK; ++k) routed_out[k] = routed[(size_t)k];
    }

    // Enter latent space: HM = 4096
    std::vector<float> moe_inp((size_t)HM);
    matvec(latent_down_w, cur.data(), moe_inp.data(), HM, H);
    rms_norm_weighted(moe_inp.data(), pre_exp_norm_w, moe_inp.data(), HM, cfg.rms_eps);

    std::vector<float> moe_out((size_t)HM, 0.0f);
    std::vector<float> eg((size_t)F), eu((size_t)F), emid((size_t)F), ed((size_t)HM), ed_norm((size_t)HM);
    const size_t exp_gf_elems = (size_t)F * (size_t)HM;
    const size_t exp_df_elems = (size_t)HM * (size_t)F;

    for (int k = 0; k < TK; ++k) {
        const int eid = routed[(size_t)k].id;
        const float wt = routed[(size_t)k].weight;
        matvec(gate_exps_w + (size_t)eid * exp_gf_elems, moe_inp.data(), eg.data(), F, HM);
        matvec(up_exps_w   + (size_t)eid * exp_gf_elems, moe_inp.data(), eu.data(), F, HM);
        for (int i = 0; i < F; ++i) emid[(size_t)i] = silu_f32(eg[(size_t)i]) * eu[(size_t)i];
        matvec(down_exps_w + (size_t)eid * exp_df_elems, emid.data(), ed.data(), HM, F);

        // Exact Muse-Spark per-expert post_exp_norm: scale FIRST, then RMSNorm (eps=post_norm_eps), BEFORE weighting!
        post_scale_rms_norm(ed.data(), post_exp_norm_w, ed_norm.data(), HM, cfg.post_norm_eps);
        for (int i = 0; i < HM; ++i) moe_out[(size_t)i] += wt * ed_norm[(size_t)i];
    }

    // Leave latent space -> post_ffw_norm (scale-then-RMSNorm) -> norm-preserving residual
    std::vector<float> up_h((size_t)H), post_h((size_t)H);
    matvec(latent_up_w, moe_out.data(), up_h.data(), H, HM);
    post_scale_rms_norm(up_h.data(), post_ffw_norm_w, post_h.data(), H, cfg.post_norm_eps);
    norm_preserving_resid_add(ffn_inp, post_h.data(), ffn_resid_alpha, ffn_resid_beta, out_h, H);
}

} // namespace math

// ----------------------------------------------------------------------------
// Complete 24-Type GGML Quantization Support (covers Interchained Q4_0/Q4_K_M/Q5_K_M/F16,
// ggml-org Q2_K/Q4_K_S/Q8_0/BF16, Unsloth UD-IQ1_S..UD-Q4_K_XL!)
// CRITICAL: Raw GGML Q4_0 (type=2, 18B/32) is distinct from GPU-packed GGML_Q4_0_GPU (20B/32)!
// ----------------------------------------------------------------------------
namespace quant {

using namespace orochi::dsv41;

static inline int block_elems_ext(uint32_t t) {
    switch (t) {
        case MUSE_GGML_F32: case MUSE_GGML_F16: case MUSE_GGML_BF16: return 1;
        case MUSE_GGML_Q4_0: case MUSE_GGML_Q4_1: case MUSE_GGML_Q5_0: case MUSE_GGML_Q5_1:
        case MUSE_GGML_Q8_0: case MUSE_GGML_IQ4_NL: case MUSE_GGML_MXFP4: return 32;
        case MUSE_GGML_Q1_0: return 128;
        case MUSE_GGML_Q2_K: case MUSE_GGML_Q3_K: case MUSE_GGML_Q4_K: case MUSE_GGML_Q5_K: case MUSE_GGML_Q6_K:
        case MUSE_GGML_IQ2_XXS: case MUSE_GGML_IQ2_XS: case MUSE_GGML_IQ2_S:
        case MUSE_GGML_IQ3_XXS: case MUSE_GGML_IQ3_S:
        case MUSE_GGML_IQ1_S: case MUSE_GGML_IQ1_M:
        case MUSE_GGML_IQ4_XS: return 256;
        default: return 0;
    }
}

static inline size_t block_bytes_ext(uint32_t t) {
    switch (t) {
        case MUSE_GGML_F32:     return 4;
        case MUSE_GGML_F16:     return 2;
        case MUSE_GGML_BF16:    return 2;
        case MUSE_GGML_Q4_0:    return 18;
        case MUSE_GGML_Q4_1:    return 20;
        case MUSE_GGML_Q5_0:    return 22;
        case MUSE_GGML_Q5_1:    return 24;
        case MUSE_GGML_Q8_0:    return 34;
        case MUSE_GGML_IQ4_NL:  return 18;
        case MUSE_GGML_MXFP4:   return 17;
        case MUSE_GGML_Q1_0:    return 18;
        case MUSE_GGML_Q2_K:    return 84;
        case MUSE_GGML_Q3_K:    return 110;
        case MUSE_GGML_Q4_K:    return 144;
        case MUSE_GGML_Q5_K:    return 176;
        case MUSE_GGML_Q6_K:    return 210;
        case MUSE_GGML_IQ2_XXS: return 66;
        case MUSE_GGML_IQ2_XS:  return 74;
        case MUSE_GGML_IQ2_S:   return 82;
        case MUSE_GGML_IQ3_XXS: return 98;
        case MUSE_GGML_IQ3_S:   return 110;
        case MUSE_GGML_IQ1_S:   return 50;
        case MUSE_GGML_IQ1_M:   return 56;
        case MUSE_GGML_IQ4_XS:  return 136;
        default: return 0;
    }
}

static inline size_t row_bytes_ext(uint32_t t, int64_t K) {
    int be = block_elems_ext(t);
    if (be <= 0 || K <= 0) return 0;
    return (size_t)((K + be - 1) / be) * block_bytes_ext(t);
}

static inline bool is_native_vk_quant(uint32_t t) {
    // Note: Raw GGML Q4_0 (type=2, 18B) is NOT directly native; it repacks cleanly to GGML_Q4_0_GPU (20B)!
    switch (t) {
        case MUSE_GGML_F32:
        case MUSE_GGML_BF16:
        case MUSE_GGML_Q8_0:
        case MUSE_GGML_Q2_K:
        case MUSE_GGML_Q3_K:
        case MUSE_GGML_Q4_K:
        case MUSE_GGML_Q5_K:
        case MUSE_GGML_Q6_K:
        case MUSE_GGML_Q1_0:
        case MUSE_GGML_IQ1_S:
        case MUSE_GGML_IQ1_M:
        case MUSE_GGML_IQ2_XXS:
        case MUSE_GGML_IQ2_XS:
        case MUSE_GGML_IQ2_S:
            return true;
        default:
            return false;
    }
}

static inline uint32_t effective_gpu_quant(uint32_t raw_t) {
    if (is_native_vk_quant(raw_t)) return raw_t;
    if (raw_t == MUSE_GGML_F16) return MUSE_GGML_BF16; // lossless dynamic range, 2B/weight (2x smaller than F32!)
    // Q4_0 (18B), Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, MXFP4, IQ3_XXS, IQ3_S -> aligned 4-bit Q4_0_GPU (20B/32)
    return GGML_Q4_0_GPU;
}

static inline void dequant_row_ext(const uint8_t* src, uint32_t t, int K, float* dst) {
    if (t == MUSE_GGML_Q4_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 18u;
            const float d = fp16_to_f32_fast(rd_u16(bp));
            const uint8_t* qs = bp + 2;
            float* out = dst + (size_t)(b << 5);
            for (int j = 0; j < 16; ++j) {
                const uint8_t v = qs[j];
                out[j]      = ((float)(int)(v & 0x0Fu) - 8.0f) * d;
                out[j + 16] = ((float)(int)(v >> 4)    - 8.0f) * d;
            }
        }
        return;
    }
    if (t == MUSE_GGML_Q4_1) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 20u;
            const float d = fp16_to_f32_fast(rd_u16(bp));
            const float m = fp16_to_f32_fast(rd_u16(bp + 2));
            const uint8_t* qs = bp + 4;
            float* out = dst + (size_t)(b << 5);
            for (int j = 0; j < 16; ++j) {
                const uint8_t v = qs[j];
                out[j]      = (float)(v & 0x0Fu) * d + m;
                out[j + 16] = (float)(v >> 4)    * d + m;
            }
        }
        return;
    }
    if (t == MUSE_GGML_Q5_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 22u;
            const float d = fp16_to_f32_fast(rd_u16(bp));
            const uint32_t qh = rd_u32(bp + 2);
            const uint8_t* qs = bp + 6;
            float* out = dst + (size_t)(b << 5);
            for (int j = 0; j < 16; ++j) {
                const uint8_t xh0 = (uint8_t)(((qh >> j) & 1u) << 4);
                const uint8_t xh1 = (uint8_t)(((qh >> (j + 16)) & 1u) << 4);
                out[j]      = ((float)(int)((qs[j] & 0x0Fu) | xh0) - 16.0f) * d;
                out[j + 16] = ((float)(int)((qs[j] >> 4)    | xh1) - 16.0f) * d;
            }
        }
        return;
    }
    if (t == MUSE_GGML_Q5_1) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 24u;
            const float d = fp16_to_f32_fast(rd_u16(bp));
            const float m = fp16_to_f32_fast(rd_u16(bp + 2));
            const uint32_t qh = rd_u32(bp + 4);
            const uint8_t* qs = bp + 8;
            float* out = dst + (size_t)(b << 5);
            for (int j = 0; j < 16; ++j) {
                const uint8_t xh0 = (uint8_t)(((qh >> j) & 1u) << 4);
                const uint8_t xh1 = (uint8_t)(((qh >> (j + 16)) & 1u) << 4);
                out[j]      = (float)((qs[j] & 0x0Fu) | xh0) * d + m;
                out[j + 16] = (float)((qs[j] >> 4)    | xh1) * d + m;
            }
        }
        return;
    }
    if (t == MUSE_GGML_IQ4_XS) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 136u;
            const float d = fp16_to_f32_fast(rd_u16(bp));
            const uint16_t scales_h = rd_u16(bp + 2);
            const uint8_t* scales_l = bp + 4;
            const uint8_t* qs = bp + 8;
            float* out = dst + (size_t)(b << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = (int)(((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                     (((scales_h >> (2 * ib)) & 0x03u) << 4));
                const float dl = d * (float)(ls - 32);
                const uint8_t* q = qs + (size_t)ib * 16u;
                float* ob = out + (size_t)ib * 32u;
                for (int j = 0; j < 16; ++j) {
                    ob[j]      = dl * (float)kvalues_iq4nl[q[j] & 0x0Fu];
                    ob[j + 16] = dl * (float)kvalues_iq4nl[q[j] >> 4];
                }
            }
        }
        return;
    }
    // Delegate all remaining standard GGML types to verified `orochi::dsv41::dequant_row`
    orochi::dsv41::dequant_row(src, t, K, dst);
}

static inline float dot_row_ext(const uint8_t* src, uint32_t t, const VecPrep& vp) {
    const int K = vp.K;
    const float* x = vp.x;
    if (t == MUSE_GGML_Q4_0) {
        const int nb = K >> 5;
        float total = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 18u;
            const float d = fp16_to_f32_fast(rd_u16(bp));
            const uint8_t* qs = bp + 2;
            const float* xb = x + (size_t)(b << 5);
            float acc = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t v = qs[j];
                acc += ((float)(int)(v & 0x0Fu) - 8.0f) * xb[j]
                     + ((float)(int)(v >> 4)    - 8.0f) * xb[j + 16];
            }
            total += d * acc;
        }
        return total;
    }
    if (t == MUSE_GGML_Q4_1 || t == MUSE_GGML_Q5_0 || t == MUSE_GGML_Q5_1 || t == MUSE_GGML_IQ4_XS) {
        std::vector<float> tmp((size_t)K);
        dequant_row_ext(src, t, K, tmp.data());
#if defined(__AVX512F__)
        __m512 acc = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= K; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(tmp.data() + i), _mm512_loadu_ps(x + i), acc);
        float s = _mm512_reduce_add_ps(acc);
        for (; i < K; ++i) s += tmp[(size_t)i] * x[i];
        return s;
#else
        double s = 0.0;
        for (int i = 0; i < K; ++i) s += (double)tmp[(size_t)i] * (double)x[i];
        return (float)s;
#endif
    }
    return orochi::dsv41::dot_row_quant(src, t, vp);
}

// Fast repack of any raw GGML type into aligned 20B/32-weight GGML_Q4_0_GPU
// (Bit-exact lossless nibble-transpose for raw GGML Q4_0; 1-step MSE scale refinement for other types!)
static inline void repack_ext_to_q4_gpu(const uint8_t* raw_src, uint32_t src_type,
                                        uint32_t N, uint32_t K, uint8_t* dst) {
    const size_t nb = (size_t)(K >> 5);
    if (src_type == MUSE_GGML_Q4_0) {
        // Bit-exact zero-loss repack: GGML Q4_0 (18B: fp16 d + split lo[0..15]/hi[16..31])
        // -> GGML_Q4_0_GPU (20B: fp32 d + linear nibbles [0..31] packed into 4 u32 words)!
        const size_t rb_in = nb * 18ULL;
        for (uint32_t r = 0; r < N; ++r) {
            const uint8_t* sp_row = raw_src + (size_t)r * rb_in;
            uint8_t* dp_row = dst + (size_t)r * nb * 20ULL;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* sp = sp_row + b * 18ULL;
                uint8_t* dp = dp_row + b * 20ULL;
                const float d = fp16_to_f32_fast(rd_u16(sp));
                std::memcpy(dp, &d, 4);
                const uint8_t* qs = sp + 2;
                uint32_t* qw = (uint32_t*)(dp + 4);
                uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                for (int j = 0; j < 8; ++j) {
                    w0 |= ((uint32_t)(qs[j]      & 0x0Fu) << (j * 4));
                    w1 |= ((uint32_t)(qs[j + 8]  & 0x0Fu) << (j * 4));
                    w2 |= ((uint32_t)(qs[j]      >> 4)    << (j * 4));
                    w3 |= ((uint32_t)(qs[j + 8]  >> 4)    << (j * 4));
                }
                qw[0] = w0; qw[1] = w1; qw[2] = w2; qw[3] = w3;
            }
        }
        return;
    }
    const size_t rb_in = row_bytes_ext(src_type, K);
    std::vector<float> row(K);
    for (uint32_t r = 0; r < N; ++r) {
        dequant_row_ext(raw_src + (size_t)r * rb_in, src_type, (int)K, row.data());
        uint8_t* dp = dst + (size_t)r * nb * 20ULL;
        for (size_t b = 0; b < nb; ++b) {
            const float* p = row.data() + (b << 5);
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = std::fabs(p[j]);
                if (a > amax) amax = a;
            }
            float d = amax / 7.5f;
            if (d > 0.0f) {
                float inv0 = 1.0f / d;
                float num = 0.0f, den = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    int q = (int)std::lrintf(p[j] * inv0);
                    if (q < -8) q = -8; else if (q > 7) q = 7;
                    num += p[j] * (float)q;
                    den += (float)(q * q);
                }
                if (den > 0.0f && num > 0.0f) d = num / den;
            }
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t* bp = dp + b * 20ULL;
            std::memcpy(bp, &d, 4);
            uint32_t* qw = (uint32_t*)(bp + 4);
            for (int w = 0; w < 4; ++w) {
                uint32_t packed = 0;
                for (int j = 0; j < 8; ++j) {
                    int q = (int)std::lrintf(p[w * 8 + j] * inv) + 8;
                    if (q < 0) q = 0; else if (q > 15) q = 15;
                    packed |= ((uint32_t)q << (j * 4));
                }
                qw[w] = packed;
            }
        }
    }
}

// Fast exact F16 -> BF16 conversion (round-to-nearest-even)
static inline void repack_f16_to_bf16(const uint8_t* raw_src, uint32_t N, uint32_t K, uint8_t* dst) {
    const size_t elems = (size_t)N * (size_t)K;
    const uint16_t* h = (const uint16_t*)raw_src;
    uint16_t* b = (uint16_t*)dst;
    for (size_t i = 0; i < elems; ++i) {
        float fv = fp16_to_f32_fast(h[i]);
        uint32_t u = 0;
        std::memcpy(&u, &fv, 4);
        b[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
}

static inline size_t gpu_bytes_effective(uint32_t raw_t, uint32_t N, uint32_t K) {
    const uint32_t gt = effective_gpu_quant(raw_t);
    if (gt == GGML_Q4_0_GPU) return (size_t)N * (K >> 5) * 20ULL;
    if (gt == MUSE_GGML_Q8_0)     return (size_t)N * (K >> 5) * 36ULL;
    if (gt == MUSE_GGML_Q1_0)     return (size_t)N * (K >> 7) * 20ULL;
    if (gt == MUSE_GGML_Q2_K)     return (size_t)N * (K >> 8) * 84ULL;
    if (gt == MUSE_GGML_Q3_K)     return (size_t)N * (K >> 8) * 112ULL;
    if (gt == MUSE_GGML_Q4_K)     return (size_t)N * (K >> 8) * 144ULL;
    if (gt == MUSE_GGML_Q5_K)     return (size_t)N * (K >> 8) * 176ULL;
    if (gt == MUSE_GGML_Q6_K)     return (size_t)N * (K >> 8) * 212ULL;
    if (gt == MUSE_GGML_IQ1_S)    return (size_t)N * (K >> 8) * 52ULL;
    if (gt == MUSE_GGML_IQ1_M)    return (size_t)N * (K >> 8) * 56ULL;
    if (gt == MUSE_GGML_IQ2_XXS)  return (size_t)N * (K >> 8) * 68ULL;
    if (gt == MUSE_GGML_IQ2_XS)   return (size_t)N * (K >> 8) * 76ULL;
    if (gt == MUSE_GGML_IQ2_S)    return (size_t)N * (K >> 8) * 84ULL;
    if (gt == MUSE_GGML_BF16)     return (size_t)N * (size_t)K * 2ULL;
    if (gt == MUSE_GGML_F32)      return (size_t)N * (size_t)K * 4ULL;
    return row_bytes_ext(gt, K) * (size_t)N;
}

} // namespace quant

// ----------------------------------------------------------------------------
// Exact Meta Muse-Spark Chat Template & Stop-Token Helpers
// (Verified against live `Interchained/Muse-Spark-Open-816B-A42B-GGUF/raw/main/chat_template.jinja`)
// ----------------------------------------------------------------------------
inline std::string escape_muse816_text(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size(); ) {
        if (i + 1 < s.size() && s[i] == '<' && s[i + 1] == '|') {
            out += "< |";
            i += 2;
        } else {
            out.push_back(s[i++]);
        }
    }
    return out;
}

inline std::string format_muse816_chat(const std::vector<std::pair<std::string, std::string>>& msgs,
                                       bool thinking = false) {
    std::string sys_extra;
    size_t start_idx = 0;
    if (!msgs.empty() && msgs[0].first == "system") {
        sys_extra = escape_muse816_text(msgs[0].second);
        start_idx = 1;
    }

    std::string out = "<|start|>system<|message|>You are a helpful AI assistant.\n\nKnowledge cutoff: 2026-01-04.";
    if (!sys_extra.empty()) {
        out += "\n\n" + sys_extra;
    }
    out += thinking
        ? "\n\nReasoning strength: 256.\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working.\n- \"user\": final response to the user.<|eot|>"
        : "\n\nReasoning strength: 8.\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working.\n- \"user\": final response to the user.<|eot|>";

    bool had_user = false;
    for (size_t i = start_idx; i < msgs.size(); ++i) {
        const std::string& role = msgs[i].first;
        const std::string& body = escape_muse816_text(msgs[i].second);
        if (role == "system" || role == "developer") {
            out += "<|start|>" + role + "<|message|>" + body + "<|eot|>";
        } else if (role == "user") {
            out += "<|start|>user<|message|>" + body + "<|eot|>";
            had_user = true;
        } else if (role == "assistant") {
            std::string vis = escape_muse816_text(orochi::tiered::strip_think_blocks(msgs[i].second));
            out += "<|start|>assistant to=user<|message|>" + vis + "<|eot|>";
        } else if (role == "tool") {
            out += "<|start|>tool tool<|message|><tool_output name=\"tool\">\n" + body + "\n</tool_output><|eot|>";
        }
    }
    if (!had_user) {
        out += "<|start|>user<|message|>Hello!<|eot|>";
    }
    out += thinking ? "<|start|>assistant" : "<|start|>assistant to=user<|message|>";
    return out;
}

inline bool is_muse816_stop_token(const Muse816Config& cfg, int tid) {
    return tid == cfg.eos_id || tid == cfg.eot_id || tid == cfg.eom_id;
}

// ----------------------------------------------------------------------------
// Lightweight GPT-2 Byte-Level BPE Tokenizer for Muse-Spark (gpt-4o pre-tok)
// ----------------------------------------------------------------------------
struct Muse816Tokenizer {
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<std::string, int> special_to_id;
    std::unordered_map<uint64_t, int> merge_rank;
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

    void init_byte_tables() {
        auto cp_to_utf8 = [](uint32_t cp) -> std::string {
            std::string s;
            if (cp < 0x80) s.push_back((char)cp);
            else if (cp < 0x800) {
                s.push_back((char)(0xC0 | (cp >> 6)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                s.push_back((char)(0xE0 | (cp >> 12)));
                s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            }
            return s;
        };
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(256 + n++);
            byte_to_utf8[b] = cp_to_utf8(cp);
            utf8_to_byte[byte_to_utf8[b]] = (uint8_t)b;
        }
    }

    void build_index(const std::vector<std::string>& toks,
                     const std::vector<int32_t>& tok_types,
                     const std::vector<std::string>& merges) {
        init_byte_tables();
        vocab = toks;
        token_to_id.clear();
        special_to_id.clear();
        merge_rank.clear();
        token_to_id.reserve(vocab.size() * 2 + 16);
        for (size_t i = 0; i < vocab.size(); ++i) {
            token_to_id[vocab[i]] = (int)i;
            if (i < tok_types.size() && (tok_types[i] == 3 || tok_types[i] == 4)) {
                special_to_id[vocab[i]] = (int)i;
            }
        }
        // Always register core Muse-Spark structural special tokens
        for (const char* sp : {"<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>",
                               "<|eot|>", "<|eom|>", "<|finetune_right_pad|>"}) {
            auto it = token_to_id.find(sp);
            if (it != token_to_id.end()) special_to_id[sp] = it->second;
        }
        merge_rank.reserve(merges.size() * 2 + 16);
        for (size_t r = 0; r < merges.size(); ++r) {
            size_t sp = merges[r].find(' ');
            if (sp == std::string::npos) continue;
            auto ita = token_to_id.find(merges[r].substr(0, sp));
            auto itb = token_to_id.find(merges[r].substr(sp + 1));
            if (ita != token_to_id.end() && itb != token_to_id.end()) {
                uint64_t key = ((uint64_t)(uint32_t)ita->second << 32) | (uint32_t)itb->second;
                merge_rank[key] = (int)r;
            }
        }
    }

    void bpe_encode_chunk(const std::string& bytes, std::vector<int>& out) const {
        if (bytes.empty()) return;
        std::vector<int> ids;
        ids.reserve(bytes.size());
        for (unsigned char c : bytes) {
            auto it = token_to_id.find(byte_to_utf8[c]);
            if (it != token_to_id.end()) ids.push_back(it->second);
        }
        while (ids.size() >= 2) {
            int best_rank = 1 << 30;
            size_t best_pos = std::string::npos;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                uint64_t k = ((uint64_t)(uint32_t)ids[i] << 32) | (uint32_t)ids[i + 1];
                auto it = merge_rank.find(k);
                if (it != merge_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = i;
                }
            }
            if (best_pos == std::string::npos) break;
            std::string merged = vocab[(size_t)ids[best_pos]] + vocab[(size_t)ids[best_pos + 1]];
            auto it = token_to_id.find(merged);
            if (it == token_to_id.end()) break;
            ids[best_pos] = it->second;
            ids.erase(ids.begin() + (ptrdiff_t)(best_pos + 1));
        }
        out.insert(out.end(), ids.begin(), ids.end());
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> out;
        std::vector<std::pair<std::string, int>> specials(special_to_id.begin(), special_to_id.end());
        std::sort(specials.begin(), specials.end(), [](const auto& a, const auto& b) {
            return a.first.size() > b.first.size();
        });
        size_t pos = 0;
        while (pos < text.size()) {
            size_t next_sp = std::string::npos;
            int sp_id = -1;
            size_t sp_len = 0;
            for (const auto& kv : specials) {
                if (kv.first.empty()) continue;
                size_t p = text.find(kv.first, pos);
                if (p != std::string::npos && (p < next_sp || (p == next_sp && kv.first.size() > sp_len))) {
                    next_sp = p; sp_id = kv.second; sp_len = kv.first.size();
                }
            }
            size_t seg_end = (next_sp == std::string::npos) ? text.size() : next_sp;
            if (seg_end > pos) {
                size_t i = pos;
                auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
                auto is_al = [](unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80; };
                auto is_dg = [](unsigned char c) { return c >= '0' && c <= '9'; };
                while (i < seg_end) {
                    size_t j = i;
                    unsigned char c = (unsigned char)text[j];
                    if (c == '\r' || c == '\n') {
                        while (j < seg_end && (text[j] == '\r' || text[j] == '\n')) ++j;
                    } else if (c == ' ' || c == '\t') {
                        if (j + 1 < seg_end && is_al((unsigned char)text[j + 1])) {
                            ++j;
                            while (j < seg_end && is_al((unsigned char)text[j])) ++j;
                        } else {
                            while (j < seg_end && (text[j] == ' ' || text[j] == '\t')) ++j;
                            if (j > i + 1 && j < seg_end && !is_ws((unsigned char)text[j])) --j;
                        }
                    } else if (is_al(c)) {
                        while (j < seg_end && is_al((unsigned char)text[j])) ++j;
                    } else if (is_dg(c)) {
                        int cnt = 0;
                        while (j < seg_end && is_dg((unsigned char)text[j]) && cnt < 3) { ++j; ++cnt; }
                    } else {
                        while (j < seg_end && !is_ws((unsigned char)text[j]) && !is_al((unsigned char)text[j]) && !is_dg((unsigned char)text[j])) ++j;
                    }
                    bpe_encode_chunk(text.substr(i, j - i), out);
                    i = j;
                }
            }
            if (next_sp != std::string::npos) {
                out.push_back(sp_id);
                pos = next_sp + sp_len;
            } else {
                break;
            }
        }
        return out;
    }

    std::string decode_token(int id) const {
        if (id < 0 || id >= (int)vocab.size()) return "";
        const std::string& tok = vocab[(size_t)id];
        if (special_to_id.count(tok)) return "";
        std::string res;
        size_t i = 0;
        while (i < tok.size()) {
            size_t len = 1;
            unsigned char c = (unsigned char)tok[i];
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > tok.size()) len = tok.size() - i;
            std::string ch = tok.substr(i, len);
            auto it = utf8_to_byte.find(ch);
            if (it != utf8_to_byte.end()) res.push_back((char)it->second);
            else res += ch;
            i += len;
        }
        return res;
    }
};

// ----------------------------------------------------------------------------
// Multi-Shard GGUF v3 Loader + O_DIRECT Parallel Expert Reader
// Handles 0-tensor metadata shard 0 (ggml-org & unsloth), multi-shard (Interchained),
// and single-file Q4_0 GGUFs cleanly!
// ----------------------------------------------------------------------------
struct MuseTensorLoc {
    std::string name;
    int shard_idx = -1;
    uint32_t ggml_type = 0;
    std::vector<int64_t> dims; // GGML order: ne[0] = inner (K), ne[1] = rows (N), ne[2] = experts (E)
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;

    uint64_t expert_offset(int eid) const {
        if (dims.size() < 3) return file_offset;
        uint64_t slice_b = (uint64_t)quant::row_bytes_ext(ggml_type, dims[0]) * (uint64_t)dims[1];
        return file_offset + (uint64_t)eid * slice_b;
    }
    uint64_t expert_slice_bytes() const {
        if (dims.size() < 2) return nbytes;
        return (uint64_t)quant::row_bytes_ext(ggml_type, dims[0]) * (uint64_t)dims[1];
    }
};

struct MuseSliceReq {
    const MuseTensorLoc* loc = nullptr;
    uint8_t* dst = nullptr;
    uint64_t file_offset = 0;
    size_t nbytes = 0;
};

class Muse816ShardLoader {
public:
    Muse816Config cfg;
    Muse816Tokenizer tok;
    std::vector<std::string> shard_paths;
    std::vector<size_t> shard_sizes;
    std::vector<int> shard_fds;
    std::unordered_map<std::string, MuseTensorLoc> tensors;

    ~Muse816ShardLoader() { close_all(); }

    void close_all() {
        for (int fd : shard_fds) {
            if (fd >= 0) orochi::os_io::close_fd(fd);
        }
        shard_fds.clear();
        shard_paths.clear();
        shard_sizes.clear();
        tensors.clear();
    }

    uint64_t total_disk_bytes() const {
        uint64_t tot = 0;
        for (size_t s : shard_sizes) tot += (uint64_t)s;
        return tot;
    }

    bool load(const std::string& path_spec) {
        close_all();
        std::vector<std::string> paths;
        namespace fs = std::filesystem;
        std::error_code ec;
        if (fs::is_directory(path_spec, ec)) {
            for (const auto& entry : fs::directory_iterator(path_spec, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                std::string p = entry.path().string();
                std::string fn = entry.path().filename().string();
                if (p.size() >= 5 && p.substr(p.size() - 5) == ".gguf" &&
                    fn.find("mmproj") == std::string::npos &&
                    fn.find("imatrix") == std::string::npos) {
                    paths.push_back(p);
                }
            }
            std::sort(paths.begin(), paths.end());
        } else {
            paths.push_back(path_spec);
            // Auto-discover sibling multi-part GGUF shards (`-00001-of-000XX.gguf`)
            size_t pos = path_spec.rfind("-00001-of-");
            if (pos != std::string::npos && path_spec.size() >= pos + 15) {
                int total_parts = std::atoi(path_spec.substr(pos + 10, 5).c_str());
                std::string prefix = path_spec.substr(0, pos + 1);
                std::string suffix = path_spec.substr(pos + 6);
                for (int i = 2; i <= total_parts; ++i) {
                    char num[16];
                    std::snprintf(num, sizeof(num), "%05d", i);
                    std::string cand = prefix + num + suffix;
                    if (fs::exists(cand, ec)) paths.push_back(cand);
                }
            }
        }
        if (paths.empty()) return false;

        std::vector<std::string> tok_strs, tok_merges;
        std::vector<int32_t> tok_types;

        for (size_t si = 0; si < paths.size(); ++si) {
            int fd = orochi::os_io::open_ro(paths[si].c_str());
            if (fd < 0) return false;
            size_t sz = (size_t)fs::file_size(paths[si], ec);
            shard_paths.push_back(paths[si]);
            shard_sizes.push_back(sz);
            shard_fds.push_back(fd);
            if (!parse_shard_header(fd, (int)si, si == 0, tok_strs, tok_types, tok_merges)) {
                return false;
            }
        }

        if ((int)cfg.is_swa.size() != cfg.n_layer) {
            cfg.init_default_swa_pattern();
        }
        if (!tok_strs.empty()) {
            tok.build_index(tok_strs, tok_types, tok_merges);
            if (auto it = tok.token_to_id.find("<|eot|>"); it != tok.token_to_id.end()) cfg.eot_id = it->second;
            if (auto it = tok.token_to_id.find("<|eom|>"); it != tok.token_to_id.end()) cfg.eom_id = it->second;
        }
        return !tensors.empty();
    }

    bool read_exact_at(int shard_idx, uint64_t offset, void* dst, size_t nbytes) const {
        if (shard_idx < 0 || shard_idx >= (int)shard_fds.size()) return false;
        return orochi::os_io::pread_exact(shard_fds[(size_t)shard_idx], dst, nbytes, offset);
    }

    bool read_tensor_full(const std::string& name, std::vector<uint8_t>& out) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        out.resize((size_t)it->second.nbytes);
        return read_exact_at(it->second.shard_idx, it->second.file_offset, out.data(), out.size());
    }

    bool read_tensor_f32(const std::string& name, std::vector<float>& out) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        const auto& t = it->second;
        int64_t total = 1;
        for (int64_t d : t.dims) total *= d;
        out.resize((size_t)total);
        std::vector<uint8_t> raw;
        if (!read_tensor_full(name, raw)) return false;
        if (t.ggml_type == MUSE_GGML_F32) {
            std::memcpy(out.data(), raw.data(), (size_t)total * sizeof(float));
            return true;
        }
        const int64_t K = t.dims[0];
        const int64_t N = total / K;
        const size_t rb = quant::row_bytes_ext(t.ggml_type, K);
        for (int64_t r = 0; r < N; ++r) {
            quant::dequant_row_ext(raw.data() + (size_t)r * rb, t.ggml_type, (int)K, out.data() + (size_t)r * (size_t)K);
        }
        return true;
    }

    bool read_slices_parallel(const MuseSliceReq* reqs, int count) const {
        if (count <= 0) return true;
        if (count == 1) {
            return read_exact_at(reqs[0].loc->shard_idx, reqs[0].file_offset, reqs[0].dst, reqs[0].nbytes);
        }
        std::atomic<bool> ok{true};
        std::vector<std::thread> ths;
        ths.reserve((size_t)count);
        for (int i = 0; i < count; ++i) {
            ths.emplace_back([&, i]() {
                if (!read_exact_at(reqs[i].loc->shard_idx, reqs[i].file_offset, reqs[i].dst, reqs[i].nbytes)) {
                    ok.store(false);
                }
            });
        }
        for (auto& th : ths) th.join();
        return ok.load();
    }

    std::unordered_map<std::string, std::vector<int64_t>> tensor_dims_map() const {
        std::unordered_map<std::string, std::vector<int64_t>> m;
        m.reserve(tensors.size());
        for (const auto& kv : tensors) m.emplace(kv.first, kv.second.dims);
        return m;
    }

private:
    bool parse_shard_header(int fd, int shard_idx, bool load_meta,
                            std::vector<std::string>& tok_strs,
                            std::vector<int32_t>& tok_types,
                            std::vector<std::string>& tok_merges) {
        int dfd = orochi::os_io::dup_fd(fd);
        if (dfd < 0) return false;
        FILE* fp = orochi::os_io::fdopen_rb(dfd);
        if (!fp) { orochi::os_io::close_fd(dfd); return false; }
        orochi::os_io::fseek64(fp, 0, SEEK_SET);

        char magic[4];
        uint32_t ver = 0;
        uint64_t n_tens = 0, n_kv = 0;
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
            std::fclose(fp);
            return false;
        }
        bool io_ok = true;
        auto rd_exact = [&](void* dst, size_t sz, size_t cnt) {
            if (cnt > 0 && std::fread(dst, sz, cnt, fp) != cnt) io_ok = false;
        };
        rd_exact(&ver, 4, 1);
        rd_exact(&n_tens, 8, 1);
        rd_exact(&n_kv, 8, 1);
        if (!io_ok) { std::fclose(fp); return false; }

        auto rd_str = [&]() -> std::string {
            uint64_t n = 0; rd_exact(&n, 8, 1);
            std::string s((size_t)n, '\0');
            if (n > 0) rd_exact(&s[0], 1, (size_t)n);
            return s;
        };
        auto scalar_sz = [](uint32_t t) -> size_t {
            switch (t) {
                case 0: case 1: case 7: return 1;
                case 2: case 3: return 2;
                case 4: case 5: case 6: return 4;
                case 10: case 11: case 12: return 8;
                default: return 0;
            }
        };
        std::function<void(uint32_t)> skip_val = [&](uint32_t t) {
            size_t sz = scalar_sz(t);
            if (sz > 0) { orochi::os_io::fseek64(fp, (int64_t)sz, SEEK_CUR); return; }
            if (t == 8) { uint64_t n = 0; rd_exact(&n, 8, 1); orochi::os_io::fseek64(fp, (int64_t)n, SEEK_CUR); return; }
            if (t == 9) {
                uint32_t et = 0; uint64_t ln = 0;
                rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                size_t esz = scalar_sz(et);
                if (esz > 0) orochi::os_io::fseek64(fp, (int64_t)(ln * esz), SEEK_CUR);
                else for (uint64_t i = 0; i < ln; ++i) skip_val(et);
            }
        };
        auto rd_u64_any = [&](uint32_t t) -> uint64_t {
            if (t == 0 || t == 7) { uint8_t v = 0; rd_exact(&v, 1, 1); return v; }
            if (t == 1) { int8_t v = 0; rd_exact(&v, 1, 1); return (uint64_t)v; }
            if (t == 2) { uint16_t v = 0; rd_exact(&v, 2, 1); return v; }
            if (t == 3) { int16_t v = 0; rd_exact(&v, 2, 1); return (uint64_t)v; }
            if (t == 4) { uint32_t v = 0; rd_exact(&v, 4, 1); return v; }
            if (t == 5) { int32_t v = 0; rd_exact(&v, 4, 1); return (uint64_t)v; }
            if (t == 10) { uint64_t v = 0; rd_exact(&v, 8, 1); return v; }
            if (t == 11) { int64_t v = 0; rd_exact(&v, 8, 1); return (uint64_t)v; }
            skip_val(t);
            return 0;
        };
        auto rd_f32_any = [&](uint32_t t) -> float {
            if (t == 6) { float v = 0; rd_exact(&v, 4, 1); return v; }
            if (t == 12) { double v = 0; rd_exact(&v, 8, 1); return (float)v; }
            return (float)rd_u64_any(t);
        };

        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv && io_ok; ++i) {
            std::string k = rd_str();
            uint32_t vt = 0; rd_exact(&vt, 4, 1);
            if (k == "general.alignment") { alignment = rd_u64_any(vt); continue; }
            if (!load_meta) { skip_val(vt); continue; }

            if (k == "general.architecture" && vt == 8) cfg.arch = rd_str();
            else if (k == "general.name" && vt == 8) cfg.model_name = rd_str();
            else if (k == "tokenizer.ggml.pre" && vt == 8) cfg.tokenizer_pre = rd_str();
            else if (k == "muse-spark.block_count") cfg.n_layer = (int)rd_u64_any(vt);
            else if (k == "muse-spark.context_length") cfg.max_pos = (int)rd_u64_any(vt);
            else if (k == "muse-spark.embedding_length") cfg.n_embd = (int)rd_u64_any(vt);
            else if (k == "muse-spark.feed_forward_length") cfg.n_ff_config = (int)rd_u64_any(vt);
            else if (k == "muse-spark.vocab_size") cfg.n_vocab = (int)rd_u64_any(vt);
            else if (k == "muse-spark.attention.head_count") cfg.n_head = (int)rd_u64_any(vt);
            else if (k == "muse-spark.attention.head_count_kv") cfg.n_head_kv = (int)rd_u64_any(vt);
            else if (k == "muse-spark.attention.key_length") cfg.head_dim = (int)rd_u64_any(vt);
            else if (k == "muse-spark.attention.layer_norm_rms_epsilon") cfg.rms_eps = rd_f32_any(vt);
            else if (k == "muse-spark.post_norm_epsilon") cfg.post_norm_eps = rd_f32_any(vt);
            else if (k == "muse-spark.attention.sliding_window") cfg.sliding_window = (int)rd_u64_any(vt);
            else if (k == "muse-spark.rope.freq_base") cfg.rope_freq_base = rd_f32_any(vt);
            else if (k == "muse-spark.rope.freq_base_swa") cfg.rope_freq_base_swa = rd_f32_any(vt);
            else if (k == "muse-spark.logit_scale") cfg.logit_scale = rd_f32_any(vt);
            else if (k == "muse-spark.final_logit_softcapping") cfg.final_logit_softcapping = rd_f32_any(vt);
            else if (k == "muse-spark.moe_latent_size") cfg.moe_latent_size = (int)rd_u64_any(vt);
            else if (k == "muse-spark.expert_count") cfg.n_expert = (int)rd_u64_any(vt);
            else if (k == "muse-spark.expert_used_count") cfg.n_expert_used = (int)rd_u64_any(vt);
            else if (k == "muse-spark.expert_feed_forward_length") {
                if (vt == 9) {
                    uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                    for (uint64_t j = 0; j < ln; ++j) {
                        int val = (int)rd_u64_any(et);
                        if (j == 0) cfg.n_ff_exp = val;
                    }
                } else {
                    cfg.n_ff_exp = (int)rd_u64_any(vt);
                }
            } else if (k == "muse-spark.expert_weights_scale") cfg.expert_weights_scale = rd_f32_any(vt);
            else if (k == "muse-spark.expert_weights_norm") cfg.expert_weights_norm = (rd_u64_any(vt) != 0);
            else if (k == "muse-spark.expert_gating_func") cfg.expert_gating_func = (int)rd_u64_any(vt);
            else if (vt == 9 && k == "muse-spark.attention.sliding_window_pattern") {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                cfg.is_swa.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) cfg.is_swa[(size_t)j] = (rd_u64_any(et) != 0) ? 1u : 0u;
            } else if (k == "tokenizer.ggml.bos_token_id") cfg.bos_id = (int)rd_u64_any(vt);
            else if (k == "tokenizer.ggml.eos_token_id") cfg.eos_id = (int)rd_u64_any(vt);
            else if (k == "tokenizer.ggml.eot_token_id") cfg.eot_id = (int)rd_u64_any(vt);
            else if (k == "tokenizer.ggml.eom_token_id") cfg.eom_id = (int)rd_u64_any(vt);
            else if (k == "tokenizer.ggml.padding_token_id") cfg.pad_id = (int)rd_u64_any(vt);
            else if (vt == 9 && k == "tokenizer.ggml.tokens") {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                tok_strs.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) tok_strs[(size_t)j] = rd_str();
                if (ln > 0) cfg.n_vocab = (int)ln;
            } else if (vt == 9 && k == "tokenizer.ggml.merges") {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                tok_merges.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) tok_merges[(size_t)j] = rd_str();
            } else if (vt == 9 && k == "tokenizer.ggml.token_type") {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                tok_types.resize((size_t)ln);
                if (et == 5) rd_exact(tok_types.data(), 4, (size_t)ln);
                else for (uint64_t j = 0; j < ln; ++j) tok_types[(size_t)j] = (int32_t)rd_u64_any(et);
            } else {
                skip_val(vt);
            }
        }

        std::vector<MuseTensorLoc> local_tens;
        local_tens.reserve((size_t)n_tens);
        for (uint64_t i = 0; i < n_tens && io_ok; ++i) {
            MuseTensorLoc t;
            t.name = rd_str();
            t.shard_idx = shard_idx;
            uint32_t nd = 0; rd_exact(&nd, 4, 1);
            t.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) {
                uint64_t v = 0; rd_exact(&v, 8, 1);
                t.dims[d] = (int64_t)v;
            }
            rd_exact(&t.ggml_type, 4, 1);
            rd_exact(&t.file_offset, 8, 1);
            int64_t nrows = 1;
            for (size_t d = 1; d < t.dims.size(); ++d) nrows *= t.dims[d];
            t.nbytes = (uint64_t)quant::row_bytes_ext(t.ggml_type, t.dims.empty() ? 0 : t.dims[0]) * (uint64_t)nrows;
            local_tens.push_back(std::move(t));
        }

        uint64_t cur_pos = (uint64_t)orochi::os_io::ftell64(fp);
        uint64_t data_base = ((cur_pos + alignment - 1) / alignment) * alignment;
        for (auto& t : local_tens) {
            t.file_offset += data_base;
            tensors[t.name] = std::move(t);
        }
        std::fclose(fp);
        return io_ok;
    }
};

// ----------------------------------------------------------------------------
// Exact Hardware Footprint Calculator (819.99B Total / 816.68B Non-Emb, Hybrid SWA/Full KV)
// ----------------------------------------------------------------------------
struct FootprintEstimate {
    uint64_t total_params = 0;           // incl. token_embd + output head (~819.99B)
    uint64_t non_emb_total_params = 0;   // excl. token_embd + output head (~816.68B)
    uint64_t active_params = 0;          // incl. token_embd + output head (~46.09B)
    uint64_t non_emb_active_params = 0;  // excl. token_embd + output head (~42.78B)
    double dense_vram_gib = 0.0;         // GPU dense path (attn + Q8_0 gate/latent + router + output head)
    double kv_hybrid_vram_gib = 0.0;     // 46 SWA circular-ring (2112) + 16 Full-NoPE @ max_ctx (FP16)
    double kv_naive_vram_gib = 0.0;      // naive 62 * max_ctx FP16 KV (for savings comparison)
    double total_experts_gib = 0.0;      // all 62 * 256 = 15,872 latent experts
    double single_expert_mib = 0.0;      // 1 latent expert (3 * 4096 * 4096 = 50.33M params)
    double active_experts_per_tok_mib = 0.0;
};

static inline FootprintEstimate estimate_footprint(const Muse816Config& c, int max_ctx,
                                                   double attn_bpw = 4.6,
                                                   double gate_latent_bpw = 9.0, // Q8_0 GPU-aligned (36B/32)
                                                   double expert_bpw = 4.5,
                                                   int swa_ring = 2112) {
    FootprintEstimate est;
    const uint64_t L  = (uint64_t)c.n_layer;
    const uint64_t H  = (uint64_t)c.n_embd;
    const uint64_t HM = (uint64_t)c.moe_latent_size;
    const uint64_t F  = (uint64_t)c.n_ff_exp;
    const uint64_t Q  = (uint64_t)c.q_dim();
    const uint64_t KV = (uint64_t)c.kv_dim();
    const uint64_t V  = (uint64_t)c.n_vocab;
    const uint64_t E  = (uint64_t)c.n_expert;
    const uint64_t K  = (uint64_t)c.n_expert_used;

    const uint64_t emb_p = V * H;
    const uint64_t out_p = V * H;
    const uint64_t attn_qkvo_p = H * Q + H * KV + H * KV + Q * H;
    const uint64_t gate_lat_p  = H * Q + H * HM + HM * H; // bumped to Q8_0 by llama-quant.cpp!
    const uint64_t router_p    = H * E;
    const uint64_t norms_p     = 7ULL * H + 2ULL * HM + 2ULL * (uint64_t)c.head_dim + E;

    const uint64_t one_exp_p = 3ULL * HM * F; // 50,331,648 params per expert
    const uint64_t all_exp_p = L * E * one_exp_p;
    const uint64_t act_exp_p = L * K * one_exp_p;

    const uint64_t dense_layers_p = L * (attn_qkvo_p + gate_lat_p + router_p + norms_p) + H;
    est.non_emb_total_params  = dense_layers_p + all_exp_p;
    est.non_emb_active_params = dense_layers_p + act_exp_p;
    est.total_params          = emb_p + out_p + est.non_emb_total_params;
    est.active_params         = emb_p + out_p + est.non_emb_active_params;

    const double GiB = 1024.0 * 1024.0 * 1024.0;
    const double MiB = 1024.0 * 1024.0;

    const double out_bytes      = (double)out_p * 6.625 / 8.0; // Q6_K GPU-aligned
    const double qkvo_bytes     = (double)(L * attn_qkvo_p) * attn_bpw / 8.0;
    const double gate_lat_bytes = (double)(L * gate_lat_p) * gate_latent_bpw / 8.0;
    const double router_bytes   = (double)(L * router_p) * 4.0; // exact F32
    const double aux_bytes      = (double)(L * norms_p + H) * 4.0;
    est.dense_vram_gib = (out_bytes + qkvo_bytes + gate_lat_bytes + router_bytes + aux_bytes) / GiB;

    // FP16 KV per token per layer: (K[1024] + V[1024]) * 2B = 4096 B
    const double kv_per_tok_layer = (double)(2ULL * KV * 2ULL);
    const int n_swa = c.count_swa_layers();
    const int n_full = c.count_full_layers();
    const int eff_ring = std::min(max_ctx, std::max(swa_ring, c.sliding_window));
    est.kv_hybrid_vram_gib = ((double)n_swa * (double)eff_ring + (double)n_full * (double)max_ctx) * kv_per_tok_layer / GiB;
    est.kv_naive_vram_gib  = (double)L * (double)max_ctx * kv_per_tok_layer / GiB;

    est.total_experts_gib = ((double)all_exp_p * expert_bpw / 8.0) / GiB;
    est.single_expert_mib = ((double)one_exp_p * expert_bpw / 8.0) / MiB;
    est.active_experts_per_tok_mib = est.single_expert_mib * (double)(L * K);
    return est;
}

// ============================================================================
// Part 2: Pure Vulkan 1.2 + AVX-512 4-Tier Engine (`TieredMuse816Engine`)
// ============================================================================
#ifndef OROCHI_MUSE816_NO_VULKAN

using orochi::dsv41::VkDsv41Backend;
using orochi::dsv41::VkMat;
using orochi::dsv41::VecPrep;
using orochi::tiered::ExpertKey;
using orochi::tiered::ExpertKeyHash;

struct Muse816Layer {
    bool is_swa = true;
    uint32_t kv_layer_u32 = 0; // base u32 offset in b_kv (1024 u32 = 4096 B per token slot)
    uint32_t kv_ring_slots = 0; // 2112 for SWA layers, 0 (linear) for Full-NoPE layers

    // Aux F32 offsets in b_aux
    uint32_t aux_attn_norm = 0;
    uint32_t aux_qk_pack = 0;        // [attn_q_norm(64) | attn_k_norm(64) | theta(1)]
    uint32_t aux_attn_resid_a = 0;
    uint32_t aux_attn_resid_b = 0;
    uint32_t aux_ffn_norm = 0;
    uint32_t aux_pre_exp_norm = 0;
    uint32_t aux_post_exp_norm = 0;
    uint32_t aux_post_ffw_norm = 0;
    uint32_t aux_ffn_resid_a = 0;
    uint32_t aux_ffn_resid_b = 0;

    // CPU copy of `ffn_post_exp_norm` [4096] for AVX-512 cold-expert path + router bias [256]
    std::vector<float> post_exp_norm_cpu;
    std::vector<float> exp_probs_b;

    // Dense GPU/HostGPU Matrices (Tier-0 VRAM, graceful Tier-1A Pinned HostGPU spill on 8-16 GB GPUs!)
    VkMat w_q, w_k, w_v, w_gate, w_o;
    VkMat w_router;        // [256, 8192] exact F32
    VkMat w_latent_down;   // [4096, 8192] Q8_0
    VkMat w_latent_up;     // [8192, 4096] Q8_0

    // Routed Latent Experts on NVMe (`[4096, 4096, 256]` per matrix)
    MuseTensorLoc gate_exps, up_exps, down_exps;
    size_t gate_raw_b = 0, up_raw_b = 0, down_raw_b = 0, raw_b = 0;
    uint32_t gate_gpu_type = 0, up_gpu_type = 0, down_gpu_type = 0;
    size_t gate_gpu_b = 0, up_gpu_b = 0, down_gpu_b = 0, gpu_b = 0;
    uint32_t up_u32 = 0, dn_u32 = 0;
};

struct MuseRamExpert {
    std::vector<uint8_t> raw; // contiguous [gate_raw | up_raw | down_raw]
};

struct MuseSlot {
    int slab_id = -1;
    uint32_t off_u32 = 0;
    uint64_t off_bytes = 0;
    int owner_layer = -1;
    int owner_eid = -1;
};

class TieredMuse816Engine {
public:
    static constexpr int MAX_BATCH = 16;
    static constexpr uint32_t SWA_RING_SLOTS = 2112u; // sliding_window(2048) + headroom(64)

    // Non-overlapping b_x / b_y regions (4,194,304 floats = 16 MiB each; safe for B <= 16!)
    static constexpr uint32_t X_H       = 0u;
    static constexpr uint32_t X_XN      = 262144u;
    static constexpr uint32_t X_AOUT    = 524288u;
    static constexpr uint32_t X_LAT     = 786432u;
    static constexpr uint32_t X_SWI     = 917504u;
    static constexpr uint32_t X_CPU_MOE = 1048576u;

    static constexpr uint32_t Y_Q       = 0u;       // also Y_LOGITS [202,048]
    static constexpr uint32_t Y_K       = 262144u;
    static constexpr uint32_t Y_V       = 327680u;
    static constexpr uint32_t Y_GATE    = 393216u;
    static constexpr uint32_t Y_SUB     = 655360u;
    static constexpr uint32_t Y_ROUT    = 917504u;
    static constexpr uint32_t Y_LAT_RAW = 983040u;
    static constexpr uint32_t Y_EXP_G   = 1114112u;
    static constexpr uint32_t Y_EXP_U   = 1245184u;
    static constexpr uint32_t Y_EXP_D   = 1376256u;
    static constexpr uint32_t Y_MOE_ACC = 1507328u;

    Muse816ShardLoader shards;
    VkDsv41Backend vk;
    orochi::CpuPool pool;

    std::vector<Muse816Layer> layers;
    MuseTensorLoc tok_embd_loc;
    VkMat lm_head;
    uint32_t aux_out_norm = 0;

    int max_ctx_limit = 16384;
    int cur_pos = 0;

    size_t exp_raw_bytes = 0, exp_gpu_bytes = 0;
    uint64_t dense_host_spill_bytes = 0;

    // Dense slab tracking (VRAM slabs + graceful Tier-1A HostGPU overflow slabs)
    std::vector<int> dense_vram_slabs;
    std::vector<int> dense_host_slabs;

    // Tier-0 VRAM & Tier-1A HostGPU expert slots
    std::vector<MuseSlot> vram_slots;
    std::vector<MuseSlot> host_slots;
    int vram_protected_cnt = 0;
    int vram_clock_hand = 0;
    int host_clock_hand = 0;
    std::vector<std::vector<int>> exp_vram_slot;
    std::vector<std::vector<int>> exp_host_slot;
    std::vector<std::vector<uint32_t>> exp_hits;

    // Tier-1B Bounded CPU Raw RAM LRU (zero duplication with VRAM/HostGPU!)
    size_t ram_cap_bytes = (size_t)48ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t ram_used_bytes = 0;
    std::list<ExpertKey> ram_lru;
    struct RamEntry { MuseRamExpert data; std::list<ExpertKey>::iterator it; };
    std::unordered_map<ExpertKey, RamEntry, ExpertKeyHash> ram_cache;

    // Sampler defaults (aligned with live GGUF general.sampling.*)
    float samp_temp = 0.7f;
    float samp_top_p = 0.95f;
    int   samp_top_k = 64;

    uint64_t stat_vram_hits = 0, stat_host_hits = 0, stat_ram_hits = 0, stat_nvme_reads = 0;

    double vram_gib() const { return (double)vk.allocated_vram_bytes / (1024.0 * 1024.0 * 1024.0); }
    int max_ctx() const { return max_ctx_limit; }

    void reset_state() {
        cur_pos = 0;
        if (vk.initialized && vk.b_kv.size > 0) vk.zero_kv_range(0, vk.b_kv.size);
    }

    std::string format_chat(const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking) const {
        return format_muse816_chat(msgs, thinking);
    }

    static uint32_t f32_bits(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        return u;
    }

    // Ensure b_aux has enough capacity for all layer norms/resid_alpha/resid_beta (15.56 MiB for 62L, auto-grows if > 16 MiB)
    bool ensure_aux_capacity(VkDeviceSize needed_bytes) {
        if (needed_bytes <= vk.b_aux.size) return true;
        VkDeviceSize new_sz = (needed_bytes + (4ULL << 20) - 1ULL) & ~((4ULL << 20) - 1ULL);
        vk.destroy_buf(vk.b_aux);
        if (!vk.create_buf(new_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, vk.b_aux)) {
            return false;
        }
        vk.aux_used = 0;
        VkDescriptorBufferInfo abi{vk.b_aux.buf, 0, vk.b_aux.size};
        VkWriteDescriptorSet aw{};
        aw.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        aw.dstSet = vk.dset_attn;
        aw.dstBinding = 0;
        aw.descriptorCount = 1;
        aw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        aw.pBufferInfo = &abi;
        vkUpdateDescriptorSets(vk.dev, 1, &aw, 0, nullptr);
        return true;
    }

    static void repack_raw_for_gpu_into(const uint8_t* raw_src, uint32_t raw_type,
                                        uint32_t N, uint32_t K, uint8_t* dst) {
        if (quant::is_native_vk_quant(raw_type)) {
            VkDsv41Backend::repack_for_gpu_into(raw_src, raw_type, N, K, dst);
            return;
        }
        const uint32_t gt = quant::effective_gpu_quant(raw_type);
        if (gt == MUSE_GGML_BF16 && raw_type == MUSE_GGML_F16) {
            quant::repack_f16_to_bf16(raw_src, N, K, dst);
            return;
        }
        quant::repack_ext_to_q4_gpu(raw_src, raw_type, N, K, dst);
    }

    bool load(const std::string& model_path,
              const unsigned char* q5k_spv, unsigned int q5k_len,
              const unsigned char* dense_spv, unsigned int dense_len,
              const unsigned char* q1_spv, unsigned int q1_len,
              const unsigned char* iq1s_spv, unsigned int iq1s_len,
              const unsigned char* elem_spv, unsigned int elem_len,
              const unsigned char* attn_spv, unsigned int attn_len,
              const unsigned char* q4_spv, unsigned int q4_len,
              const unsigned char* iq_ext_spv, unsigned int iq_ext_len,
              const unsigned char* mhc_spv, unsigned int mhc_len,
              const unsigned char* gemm_q4_spv, unsigned int gemm_q4_len,
              const unsigned char* gemm_dense_spv, unsigned int gemm_dense_len,
              const unsigned char* gemm_iq_spv, unsigned int gemm_iq_len,
              const unsigned char* muse_ops_spv, unsigned int muse_ops_len,
              const unsigned char* q2k_spv = nullptr, unsigned int q2k_len = 0,
              const unsigned char* q3k_spv = nullptr, unsigned int q3k_len = 0,
              const unsigned char* gemm_q2k_spv = nullptr, unsigned int gemm_q2k_len = 0,
              const unsigned char* gemm_q3k_spv = nullptr, unsigned int gemm_q3k_len = 0,
              int n_threads = 0,
              int max_ctx = 16384,
              double vram_reserve_gb = 0.0) {
        auto t0 = std::chrono::steady_clock::now();
        orochi::tiered::apply_ram_cap_mallopt();

        if (!shards.load(model_path)) {
            std::fprintf(stderr, "[MUSE816 ERR] Failed loading muse-spark GGUF shards from: %s\n", model_path.c_str());
            return false;
        }
        const auto& C = shards.cfg;
        if (C.n_layer <= 0 || C.n_embd <= 0 || C.n_head != 128 || C.n_head_kv != 16 || C.head_dim != 64 || C.moe_latent_size <= 0) {
            std::fprintf(stderr, "[MUSE816 ERR] Unsupported dims: L=%d H=%d H_moe=%d nH=%d nKV=%d hd=%d\n",
                         C.n_layer, C.n_embd, C.moe_latent_size, C.n_head, C.n_head_kv, C.head_dim);
            return false;
        }
        std::string shape_err;
        if (!validate_muse816_tensor_shapes(C, shards.tensor_dims_map(), &shape_err)) {
            std::fprintf(stderr, "[MUSE816 ERR] Tensor schema validation failed: %s\n", shape_err.c_str());
            return false;
        }

        max_ctx = std::clamp(max_ctx, 512, C.max_pos);
        max_ctx_limit = max_ctx;

        if (const char* rc = std::getenv("OROCHI_RAM_CAP_MB")) {
            ram_cap_bytes = (size_t)std::max(1024, std::atoi(rc)) * 1024ULL * 1024ULL;
        }
        const size_t proc_headroom = 3072ULL * 1024ULL * 1024ULL;
        if (ram_cap_bytes > proc_headroom + (4ULL << 30)) ram_cap_bytes -= proc_headroom;

        int nt = n_threads > 0 ? n_threads : std::max(1, (int)std::thread::hardware_concurrency());
        pool.init(nt);

        // Hybrid FP16 KV cache layout:
        //   - 46 SWA layers: circular ring of min(max_ctx, SWA_RING_SLOTS=2112) tokens * 1024 u32 (4096 B)
        //   - 16 Full-NoPE layers: linear max_ctx tokens * 1024 u32 (4096 B)
        //   -> 1.37 GiB @ 16K ctx (vs 3.88 GiB naive — 2.51 GiB VRAM saved!)
        const uint32_t swa_ring = (uint32_t)std::min<int>(max_ctx, std::max<int>((int)SWA_RING_SLOTS, C.sliding_window));
        uint64_t kv_total_u32 = 0;
        std::vector<uint32_t> layer_kv_base((size_t)C.n_layer, 0u);
        for (int il = 0; il < C.n_layer; ++il) {
            layer_kv_base[(size_t)il] = (uint32_t)kv_total_u32;
            uint64_t slots = C.layer_is_swa(il) ? (uint64_t)swa_ring : (uint64_t)max_ctx;
            kv_total_u32 += slots * 1024ULL;
        }
        const VkDeviceSize kv_bytes = (VkDeviceSize)(kv_total_u32 * 4ULL);

        if (!vk.init(q5k_spv, q5k_len, dense_spv, dense_len, q1_spv, q1_len, iq1s_spv, iq1s_len,
                     elem_spv, elem_len, attn_spv, attn_len, q4_spv, q4_len, iq_ext_spv, iq_ext_len,
                     mhc_spv, mhc_len, gemm_q4_spv, gemm_q4_len, gemm_dense_spv, gemm_dense_len,
                     gemm_iq_spv, gemm_iq_len, max_ctx, kv_bytes,
                     q2k_spv, q2k_len, q3k_spv, q3k_len, gemm_q2k_spv, gemm_q2k_len, gemm_q3k_spv, gemm_q3k_len)) {
            std::fprintf(stderr, "[MUSE816 ERR] Pure Vulkan 1.2 init failed\n");
            return false;
        }
        if (!vk.init_qwen35_pipe(muse_ops_spv, muse_ops_len)) {
            std::fprintf(stderr, "[MUSE816 ERR] Failed to create iq_muse816_ops compute pipeline\n");
            return false;
        }

        // Ensure b_aux fits all layer norms + resid gates + output_norm
        const VkDeviceSize needed_aux = (VkDeviceSize)((uint64_t)C.n_layer * (7ULL * (uint64_t)C.n_embd + 2ULL * (uint64_t)C.moe_latent_size + 160ULL) + (uint64_t)C.n_embd + 1024ULL) * 4ULL;
        if (!ensure_aux_capacity(needed_aux)) {
            std::fprintf(stderr, "[MUSE816 ERR] Failed sizing b_aux to %.2f MiB\n", (double)needed_aux / (1024.0 * 1024.0));
            return false;
        }

        // Compute strict VRAM ceiling (respecting OROCHI_VRAM_CAP_MB and --vram-reserve)
        uint64_t vram_reserve = (uint64_t)(std::max(1.2, vram_reserve_gb) * 1024.0 * 1024.0 * 1024.0);
        uint64_t dense_vram_ceil = (vk.total_vram_bytes > vram_reserve) ? (vk.total_vram_bytes - vram_reserve) : (vk.total_vram_bytes * 80ULL / 100ULL);
        if (const char* vc = std::getenv("OROCHI_VRAM_CAP_MB")) {
            uint64_t cap = (uint64_t)std::max(1024, std::atoi(vc)) * 1024ULL * 1024ULL;
            dense_vram_ceil = std::min(dense_vram_ceil, cap);
        }

        std::printf("[MUSE816] Loading %s (`muse-spark` | %dL = %d SWA-%d + %d Full-NoPE | H=%d | H_moe=%d | %dQ/%dKV/%dD | %dE top-%d | max_ctx=%d)\n",
                    C.model_name.c_str(), C.n_layer, C.count_swa_layers(), C.sliding_window,
                    C.count_full_layers(), C.n_embd, C.moe_latent_size, C.n_head, C.n_head_kv,
                    C.head_dim, C.n_expert, C.n_expert_used, max_ctx);
        std::printf("[MUSE816 KV] Hybrid FP16 KV = %.2f MiB (%.2f GiB @ %dK ctx | SWA ring=%u -> saves %.2f GiB vs naive!)\n",
                    (double)kv_bytes / (1024.0 * 1024.0), (double)kv_bytes / (1024.0 * 1024.0 * 1024.0),
                    max_ctx / 1024, swa_ring,
                    ((double)C.n_layer * (double)max_ctx * 4096.0 - (double)kv_bytes) / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stdout);

        tok_embd_loc = shards.tensors.at("token_embd.weight");

        std::vector<float> out_norm_f32;
        if (!shards.read_tensor_f32("output_norm.weight", out_norm_f32)) return false;
        aux_out_norm = vk.upload_aux_f32(out_norm_f32);

        // Tiered dense matrix uploader: Tier-0 VRAM up to `dense_vram_ceil`, then graceful Tier-1A HostGPU spill!
        auto upload_dense_tiered = [&](const std::string& name, bool prefer_vram = true) -> VkMat {
            auto it = shards.tensors.find(name);
            if (it == shards.tensors.end()) return {};
            const auto& loc = it->second;
            const uint32_t K = (uint32_t)loc.dims[0];
            uint32_t N = 1u;
            for (size_t d = 1; d < loc.dims.size(); ++d) N *= (uint32_t)loc.dims[d];

            std::vector<uint8_t> raw;
            if (!shards.read_tensor_full(name, raw)) return {};
            const uint32_t gt = quant::effective_gpu_quant(loc.ggml_type);
            const size_t gbytes = quant::gpu_bytes_effective(loc.ggml_type, N, K);
            const size_t sz = (gbytes + 63ULL) & ~63ULL;

            std::vector<uint8_t> packed(gbytes);
            repack_raw_for_gpu_into(raw.data(), loc.ggml_type, N, K, packed.data());

            int sid = -1;
            bool in_host = false;
            if (prefer_vram) {
                for (int id : dense_vram_slabs) {
                    if (vk.slab_used[id] + sz <= vk.slabs[id].size) { sid = id; break; }
                }
                if (sid < 0 && vk.allocated_vram_bytes + sz <= dense_vram_ceil) {
                    VkDeviceSize rem = dense_vram_ceil - vk.allocated_vram_bytes;
                    VkDeviceSize slab_sz = std::min<VkDeviceSize>(rem, (VkDeviceSize)2048ULL * 1024ULL * 1024ULL);
                    if (slab_sz < sz) slab_sz = (sz + 1048575ULL) & ~1048575ULL;
                    if (vk.allocated_vram_bytes + slab_sz <= dense_vram_ceil) {
                        sid = vk.alloc_slab(slab_sz);
                        if (sid >= 0) dense_vram_slabs.push_back(sid);
                    }
                }
            }
            if (sid < 0) {
                in_host = true;
                for (int id : dense_host_slabs) {
                    if (vk.slab_used[id] + sz <= vk.slabs[id].size) { sid = id; break; }
                }
                if (sid < 0) {
                    VkDeviceSize slab_sz = std::max<VkDeviceSize>((VkDeviceSize)1024ULL * 1024ULL * 1024ULL,
                                                                  (VkDeviceSize)((sz + 1048575ULL) & ~1048575ULL));
                    sid = vk.alloc_host_slab(slab_sz);
                    if (sid < 0) return {};
                    dense_host_slabs.push_back(sid);
                }
            }

            VkDeviceSize off = vk.slab_used[sid];
            vk.slab_used[sid] += sz;
            if (in_host) {
                std::memcpy((uint8_t*)vk.slabs[sid].mapped + off, packed.data(), packed.size());
                dense_host_spill_bytes += sz;
            } else {
                vk.upload_bytes_to_buf(vk.slabs[sid], off, packed.data(), packed.size());
            }

            VkMat m;
            m.slab_id = sid;
            m.off_u32 = (uint32_t)(off >> 2);
            m.N = N;
            m.K = K;
            m.ggml_type = gt;
            return m;
        };

        lm_head = upload_dense_tiered("output.weight", true);
        if (!lm_head.valid()) {
            std::fprintf(stderr, "[MUSE816 ERR] Failed uploading output.weight\n");
            return false;
        }

        layers.resize((size_t)C.n_layer);
        for (int il = 0; il < C.n_layer; ++il) {
            auto& L = layers[(size_t)il];
            const std::string p = "blk." + std::to_string(il) + ".";
            L.is_swa = C.layer_is_swa(il);
            L.kv_layer_u32 = layer_kv_base[(size_t)il];
            L.kv_ring_slots = L.is_swa ? swa_ring : 0u;

            std::vector<float> tmp, qn, kn;
            if (!shards.read_tensor_f32(p + "attn_norm.weight", tmp)) return false;
            L.aux_attn_norm = vk.upload_aux_f32(tmp);

            if (!shards.read_tensor_f32(p + "attn_q_norm.weight", qn)) return false;
            if (!shards.read_tensor_f32(p + "attn_k_norm.weight", kn)) return false;
            std::vector<float> qk_pack;
            qk_pack.reserve(129);
            qk_pack.insert(qk_pack.end(), qn.begin(), qn.end());
            qk_pack.insert(qk_pack.end(), kn.begin(), kn.end());
            qk_pack.push_back(L.is_swa ? C.rope_freq_base_swa : 0.0f);
            L.aux_qk_pack = vk.upload_aux_f32(qk_pack);

            if (!shards.read_tensor_f32(p + "attn_resid_alpha.weight", tmp)) return false;
            L.aux_attn_resid_a = vk.upload_aux_f32(tmp);
            if (!shards.read_tensor_f32(p + "attn_resid_beta.weight", tmp)) return false;
            L.aux_attn_resid_b = vk.upload_aux_f32(tmp);

            if (!shards.read_tensor_f32(p + "ffn_norm.weight", tmp)) return false;
            L.aux_ffn_norm = vk.upload_aux_f32(tmp);
            if (!shards.read_tensor_f32(p + "ffn_pre_exp_norm.weight", tmp)) return false;
            L.aux_pre_exp_norm = vk.upload_aux_f32(tmp);
            if (!shards.read_tensor_f32(p + "ffn_post_exp_norm.weight", L.post_exp_norm_cpu)) return false;
            L.aux_post_exp_norm = vk.upload_aux_f32(L.post_exp_norm_cpu);
            if (!shards.read_tensor_f32(p + "post_ffw_norm.weight", tmp)) return false;
            L.aux_post_ffw_norm = vk.upload_aux_f32(tmp);
            if (!shards.read_tensor_f32(p + "ffn_resid_alpha.weight", tmp)) return false;
            L.aux_ffn_resid_a = vk.upload_aux_f32(tmp);
            if (!shards.read_tensor_f32(p + "ffn_resid_beta.weight", tmp)) return false;
            L.aux_ffn_resid_b = vk.upload_aux_f32(tmp);

            if (!shards.read_tensor_f32(p + "exp_probs_b.bias", L.exp_probs_b)) return false;

            // Upload dense projections (gracefully spills to Tier-1A HostGPU on 8-16 GB GPUs!)
            L.w_q           = upload_dense_tiered(p + "attn_q.weight", true);
            L.w_k           = upload_dense_tiered(p + "attn_k.weight", true);
            L.w_v           = upload_dense_tiered(p + "attn_v.weight", true);
            L.w_o           = upload_dense_tiered(p + "attn_output.weight", true);
            L.w_router      = upload_dense_tiered(p + "ffn_gate_inp.weight", true);
            L.w_gate        = upload_dense_tiered(p + "attn_gate.weight", true);
            L.w_latent_down = upload_dense_tiered(p + "ffn_latent_down.weight", true);
            L.w_latent_up   = upload_dense_tiered(p + "ffn_latent_up.weight", true);
            if (!L.w_q.valid() || !L.w_k.valid() || !L.w_v.valid() || !L.w_o.valid() ||
                !L.w_gate.valid() || !L.w_router.valid() || !L.w_latent_down.valid() || !L.w_latent_up.valid()) {
                std::fprintf(stderr, "[MUSE816 ERR] Failed uploading dense matrices for layer %d\n", il);
                return false;
            }

            // Record NVMe 3D expert slices (`[4096, 4096, 256]`)
            L.gate_exps = shards.tensors.at(p + "ffn_gate_exps.weight");
            L.up_exps   = shards.tensors.at(p + "ffn_up_exps.weight");
            L.down_exps = shards.tensors.at(p + "ffn_down_exps.weight");

            L.gate_gpu_type = quant::effective_gpu_quant(L.gate_exps.ggml_type);
            L.up_gpu_type   = quant::effective_gpu_quant(L.up_exps.ggml_type);
            L.down_gpu_type = quant::effective_gpu_quant(L.down_exps.ggml_type);

            L.gate_raw_b = L.gate_exps.expert_slice_bytes();
            L.up_raw_b   = L.up_exps.expert_slice_bytes();
            L.down_raw_b = L.down_exps.expert_slice_bytes();
            L.raw_b      = L.gate_raw_b + L.up_raw_b + L.down_raw_b;

            L.gate_gpu_b = (quant::gpu_bytes_effective(L.gate_exps.ggml_type, (uint32_t)C.n_ff_exp, (uint32_t)C.moe_latent_size) + 63ULL) & ~63ULL;
            L.up_gpu_b   = (quant::gpu_bytes_effective(L.up_exps.ggml_type,   (uint32_t)C.n_ff_exp, (uint32_t)C.moe_latent_size) + 63ULL) & ~63ULL;
            L.down_gpu_b = (quant::gpu_bytes_effective(L.down_exps.ggml_type, (uint32_t)C.moe_latent_size, (uint32_t)C.n_ff_exp) + 63ULL) & ~63ULL;
            L.gpu_b      = L.gate_gpu_b + L.up_gpu_b + L.down_gpu_b;
            L.up_u32     = (uint32_t)(L.gate_gpu_b >> 2);
            L.dn_u32     = (uint32_t)((L.gate_gpu_b + L.up_gpu_b) >> 2);

            exp_raw_bytes = std::max(exp_raw_bytes, L.raw_b);
            exp_gpu_bytes = std::max(exp_gpu_bytes, L.gpu_b);

            if ((il + 1) % 20 == 0 || il + 1 == C.n_layer) {
                std::printf("[MUSE816] Uploaded dense layers %d/%d (VRAM=%.2f GiB, HostSpill=%.2f GiB, aux=%.2f MiB)...\n",
                            il + 1, C.n_layer, vram_gib(),
                            (double)dense_host_spill_bytes / (1024.0 * 1024.0 * 1024.0),
                            (double)vk.aux_used / (1024.0 * 1024.0));
                std::fflush(stdout);
            }
        }

        exp_vram_slot.assign((size_t)C.n_layer, std::vector<int>((size_t)C.n_expert, -1));
        exp_host_slot.assign((size_t)C.n_layer, std::vector<int>((size_t)C.n_expert, -1));
        exp_hits.assign((size_t)C.n_layer, std::vector<uint32_t>((size_t)C.n_expert, 0u));

        // Tier-0 Hot Expert VRAM slabs (remaining free VRAM under dense_vram_ceil)
        uint64_t free_vram = (dense_vram_ceil > vk.allocated_vram_bytes) ? (dense_vram_ceil - vk.allocated_vram_bytes) : 0ULL;
        while (exp_gpu_bytes > 0 && free_vram >= (uint64_t)exp_gpu_bytes * 4ULL) {
            VkDeviceSize ssz = std::min<VkDeviceSize>((VkDeviceSize)free_vram, (VkDeviceSize)2048ULL * 1024ULL * 1024ULL);
            size_t cnt = (size_t)(ssz / exp_gpu_bytes);
            if (cnt == 0) break;
            VkDeviceSize alloc_sz = (VkDeviceSize)cnt * exp_gpu_bytes;
            int sid = vk.alloc_slab(alloc_sz);
            if (sid < 0) break;
            for (size_t k = 0; k < cnt; ++k) {
                MuseSlot sl;
                sl.slab_id = sid;
                sl.off_bytes = (uint64_t)k * exp_gpu_bytes;
                sl.off_u32 = (uint32_t)(sl.off_bytes >> 2);
                vram_slots.push_back(sl);
            }
            if (free_vram <= alloc_sz) break;
            free_vram -= alloc_sz;
        }
        vram_protected_cnt = (int)((size_t)vram_slots.size() * 60 / 100);
        vram_clock_hand = vram_protected_cnt;

        // Deduct dense host spill from RAM cap before Tier-1A HostGPU expert slabs
        if (ram_cap_bytes > dense_host_spill_bytes) ram_cap_bytes -= dense_host_spill_bytes;
        else ram_cap_bytes = 0;

        size_t host_budget = std::min<size_t>((size_t)(32ULL << 30), (ram_cap_bytes * 30ULL) / 100ULL);
        size_t host_alloc = 0;
        VkDeviceSize h_chunk = (VkDeviceSize)2048ULL * 1024ULL * 1024ULL;
        while (exp_gpu_bytes > 0 && host_alloc + exp_gpu_bytes * 8ULL <= host_budget) {
            VkDeviceSize rem = (VkDeviceSize)(host_budget - host_alloc);
            VkDeviceSize ssz = std::min(rem, h_chunk);
            size_t cnt = (size_t)(ssz / exp_gpu_bytes);
            if (cnt == 0) break;
            VkDeviceSize alloc_sz = (VkDeviceSize)cnt * exp_gpu_bytes;
            int sid = vk.alloc_host_slab(alloc_sz);
            if (sid < 0) {
                h_chunk /= 2;
                if (h_chunk < (VkDeviceSize)256ULL * 1024ULL * 1024ULL) break;
                continue;
            }
            for (size_t k = 0; k < cnt; ++k) {
                MuseSlot sl;
                sl.slab_id = sid;
                sl.off_bytes = (uint64_t)k * exp_gpu_bytes;
                sl.off_u32 = (uint32_t)(sl.off_bytes >> 2);
                host_slots.push_back(sl);
            }
            host_alloc += (size_t)alloc_sz;
        }
        if (ram_cap_bytes > host_alloc) ram_cap_bytes -= host_alloc;
        else ram_cap_bytes = 0;

        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[MUSE816 READY] Loaded in %.1fs | VRAM=%.2f GiB | DenseHostSpill=%.2f GiB | Tier0=%zu VRAM slots | Tier1A=%zu HostGPU slots | Tier1B=%.1f GiB RAM LRU | 1exp=%.2f MiB\n",
                    load_s, vram_gib(), (double)dense_host_spill_bytes / (1024.0 * 1024.0 * 1024.0),
                    vram_slots.size(), host_slots.size(), (double)ram_cap_bytes / (1024.0 * 1024.0 * 1024.0),
                    (double)exp_raw_bytes / (1024.0 * 1024.0));
        std::fflush(stdout);
        return true;
    }

    // Fetch single token embedding row from NVMe/mmap and apply Muse-Spark's exact weightless RMSNorm (eps=1e-5)!
    void fetch_normed_token_embd(int token_id, float* out_h) const {
        const auto& C = shards.cfg;
        const int tid = std::clamp(token_id, 0, C.n_vocab - 1);
        const size_t rb = quant::row_bytes_ext(tok_embd_loc.ggml_type, C.n_embd);
        std::vector<uint8_t> raw(rb);
        shards.read_exact_at(tok_embd_loc.shard_idx, tok_embd_loc.file_offset + (uint64_t)tid * (uint64_t)rb, raw.data(), rb);
        quant::dequant_row_ext(raw.data(), tok_embd_loc.ggml_type, C.n_embd, out_h);
        // Exact upstream `muse-spark.cpp` line 438: weightless RMSNorm on token embedding!
        math::rms_norm_weightless(out_h, out_h, C.n_embd, C.rms_eps);
    }

    // Evaluate one cold latent expert (`4096 -> 4096 -> 4096`) on AVX-512 CPU with EXACT per-expert `post_exp_norm`!
    void eval_cpu_expert_add(const Muse816Layer& L, const uint8_t* exp_raw,
                             const VecPrep& vp_in, float weight, float* acc_out_4096) {
        const auto& C = shards.cfg;
        const int HM = C.moe_latent_size; // 4096
        const int F  = C.n_ff_exp;        // 4096
        const uint8_t* g_ptr = exp_raw;
        const uint8_t* u_ptr = exp_raw + L.gate_raw_b;
        const uint8_t* d_ptr = exp_raw + L.gate_raw_b + L.up_raw_b;
        const size_t g_rb = quant::row_bytes_ext(L.gate_exps.ggml_type, HM);
        const size_t u_rb = quant::row_bytes_ext(L.up_exps.ggml_type, HM);
        const size_t d_rb = quant::row_bytes_ext(L.down_exps.ggml_type, F);

        std::vector<float> mid((size_t)F);
        pool.run([&](int tid, int nt) {
            const int r0 = (int)((int64_t)tid * F / nt);
            const int r1 = (int)((int64_t)(tid + 1) * F / nt);
            for (int r = r0; r < r1; ++r) {
                float g = quant::dot_row_ext(g_ptr + (size_t)r * g_rb, L.gate_exps.ggml_type, vp_in);
                float u = quant::dot_row_ext(u_ptr + (size_t)r * u_rb, L.up_exps.ggml_type, vp_in);
                mid[(size_t)r] = math::silu_f32(g) * u;
            }
        });

        VecPrep vp_mid;
        vp_mid.prepare(mid.data(), F);
        std::vector<float> exp_down((size_t)HM);
        pool.run([&](int tid, int nt) {
            const int r0 = (int)((int64_t)tid * HM / nt);
            const int r1 = (int)((int64_t)(tid + 1) * HM / nt);
            for (int r = r0; r < r1; ++r) {
                exp_down[(size_t)r] = quant::dot_row_ext(d_ptr + (size_t)r * d_rb, L.down_exps.ggml_type, vp_mid);
            }
        });

        // CRITICAL Muse-Spark op: scale by `ffn_post_exp_norm`, THEN weightless RMSNorm (post_norm_eps=1e-8),
        // BEFORE multiplying by router weight and accumulating!
        std::vector<float> exp_normed((size_t)HM);
        math::post_scale_rms_norm(exp_down.data(), L.post_exp_norm_cpu.data(), exp_normed.data(), HM, C.post_norm_eps);
        for (int i = 0; i < HM; ++i) acc_out_4096[i] += weight * exp_normed[(size_t)i];
    }

    const uint8_t* get_or_load_raw_expert(int il, int eid, std::vector<uint8_t>& fallback_buf) {
        const auto& L = layers[(size_t)il];
        ExpertKey key{il, eid};
        auto it = ram_cache.find(key);
        if (it != ram_cache.end()) {
            stat_ram_hits++;
            ram_lru.splice(ram_lru.begin(), ram_lru, it->second.it);
            return it->second.data.raw.data();
        }
        stat_nvme_reads++;
        std::vector<uint8_t> raw(L.raw_b);
        MuseSliceReq reqs[3] = {
            {&L.gate_exps, raw.data(),                             L.gate_exps.expert_offset(eid), L.gate_raw_b},
            {&L.up_exps,   raw.data() + L.gate_raw_b,              L.up_exps.expert_offset(eid),   L.up_raw_b},
            {&L.down_exps, raw.data() + L.gate_raw_b + L.up_raw_b, L.down_exps.expert_offset(eid), L.down_raw_b},
        };
        shards.read_slices_parallel(reqs, 3);

        if (L.raw_b <= ram_cap_bytes) {
            while (ram_used_bytes + L.raw_b > ram_cap_bytes && !ram_lru.empty()) {
                ExpertKey ev = ram_lru.back();
                ram_lru.pop_back();
                auto eit = ram_cache.find(ev);
                if (eit != ram_cache.end()) {
                    ram_used_bytes -= eit->second.data.raw.size();
                    ram_cache.erase(eit);
                }
            }
            ram_lru.push_front(key);
            RamEntry ent;
            ent.data.raw = std::move(raw);
            ent.it = ram_lru.begin();
            ram_used_bytes += ent.data.raw.size();
            auto res = ram_cache.emplace(key, std::move(ent));
            return res.first->second.data.raw.data();
        }
        fallback_buf = std::move(raw);
        return fallback_buf.data();
    }

    static void pack_expert_for_gpu(const Muse816Layer& L, const Muse816Config& C,
                                    const uint8_t* raw, uint8_t* dst) {
        repack_raw_for_gpu_into(raw,                             L.gate_exps.ggml_type, (uint32_t)C.n_ff_exp,        (uint32_t)C.moe_latent_size, dst);
        repack_raw_for_gpu_into(raw + L.gate_raw_b,              L.up_exps.ggml_type,   (uint32_t)C.n_ff_exp,        (uint32_t)C.moe_latent_size, dst + L.gate_gpu_b);
        repack_raw_for_gpu_into(raw + L.gate_raw_b + L.up_raw_b, L.down_exps.ggml_type, (uint32_t)C.moe_latent_size, (uint32_t)C.n_ff_exp,        dst + L.gate_gpu_b + L.up_gpu_b);
    }

    void maybe_promote_expert(int il, int eid, const uint8_t* raw) {
        if (exp_vram_slot[(size_t)il][(size_t)eid] >= 0) return;
        uint32_t hits = ++exp_hits[(size_t)il][(size_t)eid];
        const auto& L = layers[(size_t)il];

        if (!vram_slots.empty() && (hits >= 2u || vram_clock_hand < (int)vram_slots.size())) {
            int slot_idx = -1;
            for (int i = 0; i < (int)vram_slots.size(); ++i) {
                if (vram_slots[(size_t)i].owner_layer < 0) { slot_idx = i; break; }
            }
            if (slot_idx < 0 && hits >= 3u && (int)vram_slots.size() > vram_protected_cnt) {
                slot_idx = vram_clock_hand++;
                if (vram_clock_hand >= (int)vram_slots.size()) vram_clock_hand = vram_protected_cnt;
            }
            if (slot_idx >= 0) {
                auto& sl = vram_slots[(size_t)slot_idx];
                if (sl.owner_layer >= 0) exp_vram_slot[(size_t)sl.owner_layer][(size_t)sl.owner_eid] = -1;
                pack_expert_for_gpu(L, shards.cfg, raw, (uint8_t*)vk.b_stage.mapped);
                VkDsv41Backend::SlabCopy cp{sl.slab_id, sl.off_bytes, 0, L.gpu_b};
                vk.flush_stage_copies({cp});
                sl.owner_layer = il;
                sl.owner_eid = eid;
                exp_vram_slot[(size_t)il][(size_t)eid] = slot_idx;
                return;
            }
        }
        if (!host_slots.empty() && exp_host_slot[(size_t)il][(size_t)eid] < 0 && hits >= 2u) {
            int slot_idx = -1;
            for (int i = 0; i < (int)host_slots.size(); ++i) {
                if (host_slots[(size_t)i].owner_layer < 0) { slot_idx = i; break; }
            }
            if (slot_idx < 0) {
                slot_idx = host_clock_hand++;
                if (host_clock_hand >= (int)host_slots.size()) host_clock_hand = 0;
            }
            auto& sl = host_slots[(size_t)slot_idx];
            if (sl.owner_layer >= 0) exp_host_slot[(size_t)sl.owner_layer][(size_t)sl.owner_eid] = -1;
            pack_expert_for_gpu(L, shards.cfg, raw, (uint8_t*)vk.slabs[sl.slab_id].mapped + sl.off_bytes);
            sl.owner_layer = il;
            sl.owner_eid = eid;
            exp_host_slot[(size_t)il][(size_t)eid] = slot_idx;
        }
    }

    // Record exact Hybrid SWA-2048 / Full-NoPE GQA Attention + Gate + Post-Attn Norm + Norm-Preserving Residual on GPU
    void record_hybrid_attention_gpu(const Muse816Layer& L, int pos0, int B) {
        const auto& C = shards.cfg;
        const uint32_t H  = (uint32_t)C.n_embd;
        const uint32_t Q  = (uint32_t)C.q_dim();
        const uint32_t KV = (uint32_t)C.kv_dim();
        const uint32_t Bu = (uint32_t)B;

        auto gemm_or_gemv = [&](const VkMat& m, uint32_t xoff, uint32_t yoff, uint32_t xs, uint32_t ys) {
            if (B == 1) vk.record_gemv_op({m, xoff, yoff, 0u, 1.0f});
            else        vk.record_gemm_op(m, xoff, yoff, Bu, xs, ys);
        };

        // 1. Pre-attention RMSNorm: X_XN = rms_norm(X_H, 1e-5) * attn_norm
        vk.record_qwen35_op(0u, X_H, X_XN, L.aux_attn_norm, H, 0u, 0u, 0u, C.rms_eps, Bu, 1u, 1u);
        vk.cmd_compute_barrier();

        // 2. Q, K, V, and Attention Output Gate projections concurrently (all read X_XN = attn_inp!)
        gemm_or_gemv(L.w_q,    X_XN, Y_Q,    H, Q);
        gemm_or_gemv(L.w_k,    X_XN, Y_K,    H, KV);
        gemm_or_gemv(L.w_v,    X_XN, Y_V,    H, KV);
        gemm_or_gemv(L.w_gate, X_XN, Y_GATE, H, Q);
        vk.cmd_compute_barrier();

        // 3. Per-head QK-norm + conditional Interleaved RoPE (SWA only!) + FP16 Ring/Full KV Write
        const uint32_t p6_qk = ((L.is_swa ? 1u : 0u) << 31) | ((L.kv_ring_slots & 0x7FFFu) << 16) | (Bu & 0xFFFFu);
        vk.record_qwen35_op(2u, Y_Q, Y_K, Y_V, L.aux_qk_pack, L.kv_layer_u32, (uint32_t)pos0, p6_qk,
                            C.rms_eps, (uint32_t)(C.n_head + C.n_head_kv), Bu, 1u);
        vk.cmd_compute_barrier();

        // 4. Fused Hybrid SWA-2048/Full-NoPE GQA Flash-Attention + Per-Head Output RMSNorm + Sigmoid Gate -> X_AOUT
        const uint32_t p5_att = ((L.is_swa ? 1u : 0u) << 31) | (((uint32_t)C.sliding_window & 0x7FFFu) << 16) | (Bu & 0xFFFFu);
        const uint32_t p6_att = ((L.kv_ring_slots & 0xFFFFu) << 16) | ((uint32_t)C.n_head_kv & 0xFFFFu);
        vk.record_qwen35_op(3u, Y_Q, Y_GATE, X_AOUT, L.kv_layer_u32, (uint32_t)pos0, p5_att, p6_att,
                            C.rms_eps, (uint32_t)C.n_head, Bu, 1u);
        vk.cmd_compute_barrier();

        // 5. O_proj: Y_SUB = W_o @ X_AOUT
        gemm_or_gemv(L.w_o, X_AOUT, Y_SUB, Q, H);
        vk.cmd_compute_barrier();

        // 6. Post-attention weightless RMSNorm (eps = post_norm_eps = 1e-8) in-place on Y_SUB
        vk.record_qwen35_op(0u, Y_SUB, Y_SUB, 0xFFFFFFFFu, H, 3u, 0u, 0u, C.post_norm_eps, Bu, 1u, 1u);
        vk.cmd_compute_barrier();

        // 7. Norm-preserving residual blend: X_H = attn_resid_alpha * X_H + attn_resid_beta * Y_SUB
        vk.record_qwen35_op(4u, X_H, Y_SUB, X_H, L.aux_attn_resid_a, L.aux_attn_resid_b, H, Bu,
                            0.0f, (Bu * H + 127u) / 128u, 1u, 1u);
        vk.cmd_compute_barrier();
    }

    // Exact Single-Token Forward Step (Pure Vulkan 1.2 + Overlapped AVX-512 Cold Latent-MoE)
    void forward_step(int token_id, int pos, std::vector<float>& logits_out, bool compute_logits = true) {
        const auto& C = shards.cfg;
        const uint32_t H  = (uint32_t)C.n_embd;
        const uint32_t HM = (uint32_t)C.moe_latent_size;
        const uint32_t F  = (uint32_t)C.n_ff_exp;

        std::vector<float> h_emb(H);
        fetch_normed_token_embd(token_id, h_emb.data());
        vk.begin_chain_opt_upload(h_emb.data(), X_H, H);

        std::vector<float> router_logits((size_t)C.n_expert);
        std::vector<float> moe_inp_host(HM);
        std::vector<float> cpu_moe_acc(HM);
        std::vector<uint8_t> cold_tmp;
        std::vector<math::RoutedExpert> routed((size_t)C.n_expert_used);

        for (int il = 0; il < C.n_layer; ++il) {
            const auto& L = layers[(size_t)il];
            if (il > 0) vk.begin_chain_gpu();

            // A. Hybrid SWA/Full GQA Attention + Output Norm + Gate + Post-Attn Norm + Norm-Preserving Residual
            record_hybrid_attention_gpu(L, pos, 1);

            // B. Pre-FFN RMSNorm -> X_XN [8192]
            vk.record_qwen35_op(0u, X_H, X_XN, L.aux_ffn_norm, H, 0u, 0u, 0u, C.rms_eps, 1u, 1u, 1u);
            vk.cmd_compute_barrier();

            // C. Router (reads FULL 8192 stream!) + Latent Down-Projection (8192 -> 4096) concurrently!
            vk.record_gemv_op({L.w_router,      X_XN, Y_ROUT,    0u, 1.0f});
            vk.record_gemv_op({L.w_latent_down, X_XN, Y_LAT_RAW, 0u, 1.0f});
            vk.cmd_compute_barrier();

            // D. Pre-Expert Norm in 4096 latent space: X_LAT = rms_norm(Y_LAT_RAW, 1e-5) * ffn_pre_exp_norm
            //    And zero Y_MOE_ACC [4096] for GPU expert accumulation!
            vk.record_qwen35_op(0u, Y_LAT_RAW, X_LAT, L.aux_pre_exp_norm, HM, 1u, 0u, 0u, C.rms_eps, 1u, 1u, 1u);
            vk.record_qwen35_op(7u, Y_MOE_ACC, 0u, HM, 1u, 0u, 0u, 0u, 0.0f, (HM + 127u) / 128u, 1u, 1u);
            vk.submit_chain_two_reads(Y_ROUT, (size_t)C.n_expert, X_LAT, HM);
            vk.wait_fence();

            const float* io = (const float*)vk.b_io.mapped;
            std::memcpy(router_logits.data(), io, (size_t)C.n_expert * sizeof(float));
            std::memcpy(moe_inp_host.data(), io + C.n_expert, HM * sizeof(float));

            // E. Exact Sigmoid + Bias-Corrected Top-8 Routing
            math::route_muse816_sigmoid(router_logits.data(), L.exp_probs_b.data(), C, routed.data());

            // Partition top-8 latent experts into GPU-resident (VRAM / HostGPU) vs CPU-resident (RAM / NVMe)
            std::vector<std::pair<const MuseSlot*, float>> gpu_exps;
            std::vector<math::RoutedExpert> cpu_exps;
            for (int k = 0; k < C.n_expert_used; ++k) {
                int eid = routed[(size_t)k].id;
                float wt = routed[(size_t)k].weight;
                int vs = exp_vram_slot[(size_t)il][(size_t)eid];
                if (vs >= 0) {
                    stat_vram_hits++;
                    gpu_exps.push_back({&vram_slots[(size_t)vs], wt});
                    continue;
                }
                int hs = exp_host_slot[(size_t)il][(size_t)eid];
                if (hs >= 0) {
                    stat_host_hits++;
                    gpu_exps.push_back({&host_slots[(size_t)hs], wt});
                    continue;
                }
                cpu_exps.push_back(routed[(size_t)k]);
            }

            // Launch GPU hot experts asynchronously (fused per-expert `post_exp_norm` + weighted accumulate!)
            bool launched_gpu = false;
            if (!gpu_exps.empty()) {
                vk.begin_chain_gpu();
                for (const auto& ge : gpu_exps) {
                    const MuseSlot* sl = ge.first;
                    VkMat mg{sl->slab_id, sl->off_u32,            F,  HM, L.gate_gpu_type};
                    VkMat mu{sl->slab_id, sl->off_u32 + L.up_u32, F,  HM, L.up_gpu_type};
                    VkMat md{sl->slab_id, sl->off_u32 + L.dn_u32, HM, F,  L.down_gpu_type};
                    vk.record_gemv_op({mg, X_LAT, Y_EXP_G, 0u, 1.0f});
                    vk.record_gemv_op({mu, X_LAT, Y_EXP_U, 0u, 1.0f});
                    vk.cmd_compute_barrier();
                    vk.record_qwen35_op(5u, Y_EXP_G, Y_EXP_U, X_SWI, F, 0u, 0u, 0u, 0.0f, (F + 127u) / 128u, 1u, 1u);
                    vk.cmd_compute_barrier();
                    vk.record_gemv_op({md, X_SWI, Y_EXP_D, 0u, 1.0f});
                    vk.cmd_compute_barrier();
                    // Fused post_scale_rms_norm(Y_EXP_D * post_exp_norm, 1e-8) * weight -> Y_MOE_ACC += ...
                    vk.record_qwen35_op(1u, Y_EXP_D, Y_MOE_ACC, L.aux_post_exp_norm, HM,
                                        1u | 2u | 4u, f32_bits(ge.second), 0u, C.post_norm_eps, 1u, 1u, 1u);
                    vk.cmd_compute_barrier();
                }
                vk.submit_chain_no_readback();
                launched_gpu = true;
            }

            // Concurrent AVX-512 CPU evaluation of RAM/NVMe cold latent experts (only 4096-dim!)
            bool has_cpu = !cpu_exps.empty();
            if (has_cpu) {
                std::fill(cpu_moe_acc.begin(), cpu_moe_acc.end(), 0.0f);
                VecPrep vp_in;
                vp_in.prepare(moe_inp_host.data(), (int)HM);
                for (const auto& ce : cpu_exps) {
                    const uint8_t* raw = get_or_load_raw_expert(il, ce.id, cold_tmp);
                    eval_cpu_expert_add(L, raw, vp_in, ce.weight, cpu_moe_acc.data());
                    if (launched_gpu) { vk.wait_fence(); launched_gpu = false; }
                    maybe_promote_expert(il, ce.id, raw);
                }
            }
            if (launched_gpu) vk.wait_fence();

            // F. Merge GPU + CPU latent outputs -> X_LAT -> ffn_latent_up -> post_ffw_norm -> norm-preserving residual
            if (has_cpu) {
                vk.begin_chain_opt_upload(cpu_moe_acc.data(), X_CPU_MOE, HM);
                vk.record_qwen35_op(7u, Y_MOE_ACC, X_CPU_MOE, HM, 0u, 0u, 0u, 0u, 1.0f, (HM + 127u) / 128u, 1u, 1u);
                vk.cmd_compute_barrier();
            } else {
                vk.begin_chain_gpu();
            }
            vk.record_qwen35_op(7u, X_LAT, Y_MOE_ACC, HM, 2u, 0u, 0u, 0u, 0.0f, (HM + 127u) / 128u, 1u, 1u);
            vk.cmd_compute_barrier();

            // Latent up-projection: Y_SUB [8192] = ffn_latent_up @ X_LAT [4096]
            vk.record_gemv_op({L.w_latent_up, X_LAT, Y_SUB, 0u, 1.0f});
            vk.cmd_compute_barrier();

            // Post-FFN norm (scale FIRST by post_ffw_norm, THEN RMSNorm with post_norm_eps=1e-8) in-place on Y_SUB
            vk.record_qwen35_op(1u, Y_SUB, Y_SUB, L.aux_post_ffw_norm, H, 1u | 2u, 0u, 0u, C.post_norm_eps, 1u, 1u, 1u);
            vk.cmd_compute_barrier();

            // Norm-preserving FFN residual: X_H = ffn_resid_alpha * X_H + ffn_resid_beta * Y_SUB
            vk.record_qwen35_op(4u, X_H, Y_SUB, X_H, L.aux_ffn_resid_a, L.aux_ffn_resid_b, H, 1u,
                                0.0f, (H + 127u) / 128u, 1u, 1u);
            vk.submit_chain_no_readback();
            vk.wait_fence();
        }

        if (compute_logits) {
            vk.begin_chain_gpu();
            // Final output RMSNorm (eps=1e-5) -> lm_head GEMV -> logit_scale (0.176776695) + softcap (20.0)
            vk.record_qwen35_op(0u, X_H, X_XN, aux_out_norm, H, 0u, 0u, 0u, C.rms_eps, 1u, 1u, 1u);
            vk.cmd_compute_barrier();
            vk.record_gemv_op({lm_head, X_XN, Y_Q, 0u, 1.0f});
            vk.cmd_compute_barrier();
            vk.record_qwen35_op(6u, Y_Q, (uint32_t)C.n_vocab, f32_bits(C.final_logit_softcapping),
                                0u, 0u, 0u, 0u, C.logit_scale, ((uint32_t)C.n_vocab + 127u) / 128u, 1u, 1u);
            vk.submit_chain(Y_Q, (size_t)C.n_vocab);
            vk.wait_fence();
            logits_out.resize((size_t)C.n_vocab);
            std::memcpy(logits_out.data(), vk.b_io.mapped, (size_t)C.n_vocab * sizeof(float));
        }
    }

    // Live GPU vs CPU Numerical Selftest for `iq_muse816_ops.comp`
    bool run_kernel_selftest() {
        const auto& C = shards.cfg;
        if (!vk.initialized || layers.empty()) return false;
        const int H = C.n_embd;
        const int HM = C.moe_latent_size;
        std::mt19937 rng(0x4D555345u);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

        // 1. Verify op 1 (`post_scale_rms_norm` on layer 0 `ffn_post_exp_norm`, D=4096, eps=1e-8)
        std::vector<float> x((size_t)HM), ref((size_t)HM), gpu((size_t)HM);
        for (float& v : x) v = dist(rng);
        math::post_scale_rms_norm(x.data(), layers[0].post_exp_norm_cpu.data(), ref.data(), HM, C.post_norm_eps);

        vk.begin_chain_opt_upload(x.data(), X_LAT, (size_t)HM);
        vk.record_qwen35_op(1u, X_LAT, Y_MOE_ACC, layers[0].aux_post_exp_norm, (uint32_t)HM,
                            2u, 0u, 0u, C.post_norm_eps, 1u, 1u, 1u);
        vk.submit_chain(Y_MOE_ACC, (size_t)HM);
        vk.wait_fence();
        std::memcpy(gpu.data(), vk.b_io.mapped, (size_t)HM * sizeof(float));

        float max_err = 0.0f;
        for (int i = 0; i < HM; ++i) max_err = std::max(max_err, std::fabs(gpu[(size_t)i] - ref[(size_t)i]));
        if (max_err > 1e-4f || !std::isfinite(max_err)) {
            std::fprintf(stderr, "[MUSE816 SELFTEST FAIL] post_scale_rms_norm max_err=%.3e\n", max_err);
            return false;
        }

        // 2. Verify op 6 (`final_logit_scale_softcap`, N=H)
        std::vector<float> l_in((size_t)H), l_ref((size_t)H), l_gpu((size_t)H);
        for (float& v : l_in) v = dist(rng) * 80.0f;
        l_ref = l_in;
        math::apply_final_logit_scale_softcap(l_ref.data(), H, C.logit_scale, C.final_logit_softcapping);

        vk.begin_chain_opt_upload(l_in.data(), X_H, (size_t)H);
        vk.record_qwen35_op(7u, Y_Q, X_H, (uint32_t)H, 3u, 0u, 0u, 0u, 0.0f, ((uint32_t)H + 127u) / 128u, 1u, 1u);
        vk.cmd_compute_barrier();
        vk.record_qwen35_op(6u, Y_Q, (uint32_t)H, f32_bits(C.final_logit_softcapping),
                            0u, 0u, 0u, 0u, C.logit_scale, ((uint32_t)H + 127u) / 128u, 1u, 1u);
        vk.submit_chain(Y_Q, (size_t)H);
        vk.wait_fence();
        std::memcpy(l_gpu.data(), vk.b_io.mapped, (size_t)H * sizeof(float));

        float max_lerr = 0.0f;
        for (int i = 0; i < H; ++i) max_lerr = std::max(max_lerr, std::fabs(l_gpu[(size_t)i] - l_ref[(size_t)i]));
        if (max_lerr > 1e-4f || !std::isfinite(max_lerr)) {
            std::fprintf(stderr, "[MUSE816 SELFTEST FAIL] final_logit_softcap max_err=%.3e\n", max_lerr);
            return false;
        }
        std::printf("[MUSE816 SELFTEST PASS] post_scale_rms_norm err=%.2e | logit_softcap err=%.2e\n", max_err, max_lerr);
        return true;
    }

    std::string generate_stream(const std::string& prompt, int max_new_tokens,
                                std::function<bool(const std::string&, int, double)> on_piece,
                                std::function<bool(int, int)> on_pf,
                                double& pf_tps_out, double& dec_tps_out, int& gtok_out,
                                int* ptok_out = nullptr, bool* hit_eos_out = nullptr) {
        reset_state();
        std::vector<int> prompt_ids = shards.tok.encode(prompt);
        if (prompt_ids.empty()) prompt_ids.push_back(shards.cfg.bos_id);
        if ((int)prompt_ids.size() >= max_ctx_limit - 1) {
            prompt_ids.resize((size_t)(max_ctx_limit - 2));
        }
        if (ptok_out) *ptok_out = (int)prompt_ids.size();

        std::vector<float> logits;
        auto t_pf0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            bool last = (i + 1 == prompt_ids.size());
            forward_step(prompt_ids[i], cur_pos++, logits, last);
            if (on_pf && !on_pf((int)(i + 1), (int)prompt_ids.size())) break;
        }
        double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
        pf_tps_out = (pf_s > 1e-6) ? ((double)prompt_ids.size() / pf_s) : 0.0;

        std::mt19937_64 rng(0x4D555345383136ULL); // "MUSE816"
        std::string full_out;
        gtok_out = 0;
        if (hit_eos_out) *hit_eos_out = false;

        auto t_dec0 = std::chrono::steady_clock::now();
        int cap = std::min(max_new_tokens, std::max(0, max_ctx_limit - cur_pos - 1));
        for (int s = 0; s < cap; ++s) {
            int next_id = orochi::tiered::sample_token_clean(logits, samp_temp, samp_top_k, samp_top_p, shards.cfg.eos_id, rng);
            if (is_muse816_stop_token(shards.cfg, next_id)) {
                if (hit_eos_out) *hit_eos_out = true;
                break;
            }
            gtok_out++;
            std::string piece = shards.tok.decode_token(next_id);
            full_out += piece;
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
            double cur_tps = (dt > 1e-6) ? ((double)gtok_out / dt) : 0.0;
            if (on_piece && !on_piece(piece, next_id, cur_tps)) break;
            if (s + 1 < cap) forward_step(next_id, cur_pos++, logits, true);
        }
        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        dec_tps_out = (dec_s > 1e-6 && gtok_out > 0) ? ((double)gtok_out / dec_s) : 0.0;
        return full_out;
    }
};

#endif // !OROCHI_MUSE816_NO_VULKAN

} // namespace orochi::muse816
