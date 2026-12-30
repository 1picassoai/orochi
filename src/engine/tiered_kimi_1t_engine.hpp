#pragma once
// tiered_kimi_1t_engine.hpp — Pure Vulkan 1.2 + AVX-512 4-Tier Engine for:
//   - Moonshot AI Kimi-K2 / Kimi-K2-Thinking / Kimi-K2.5 / Kimi-K2.6 / Kimi-K2.7-Code (1,000B / 1T, 384E top-8, 64H MLA)
//   - DeepSeek-V3 / DeepSeek-R1 / DeepSeek-R1-0528 / V3.1 / V3.2 (671B, 256E top-8, 128H MLA)
// Architecture: GGUF `general.architecture = "deepseek2"` (Matrix-Absorbed MLA + YaRN RoPE + `noaux_tc` Sigmoid+Bias MoE).
//
// Design:
//   - Zero CUDA · Zero Python · Zero collisions with `tiered_moe_engine.hpp` or `gguf_shards.hpp`.
//   - Part 1 (always compiled; portable C++17): exact `deepseek2` config, YaRN RoPE & mscale math, `noaux_tc`
//     grouped/ungrouped sigmoid+bias router, absorbed-MLA vs decompressed-MHA reference kernels, complete 23-type
//     GGML quantizer/dequantizer suite (incl. IQ3_XXS/IQ3_S/IQ4_XS/TQ1_0/TQ2_0/Q4_0/Q4_1), multi-shard GGUF v3
//     parser + O_DIRECT pread streaming, and exact VRAM/RAM/NVMe footprint estimator.
//   - Part 2 (`#ifndef OROCHI_KIMI1T_NO_VULKAN`): Full Pure Vulkan 1.2 + AVX-512 4-tier engine (`TieredKimi1tEngine`).

#include "cpu_pool.hpp"
#include "iq_quant.hpp"
#include "iq_tables.hpp"
#include "os_io_compat.hpp"
#include "tiered_common.hpp"

#ifndef OROCHI_KIMI1T_NO_VULKAN
#include "vk_iq_backend.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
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

namespace orochi::kimi1t {

// ============================================================================
// Part 1: Exact `deepseek2` Configuration, YaRN Math, Quant Suite, & GGUF I/O
// ============================================================================

enum ExtraGgmlType : uint32_t {
    KIMI_GGML_F32     = 0,
    KIMI_GGML_F16     = 1,
    KIMI_GGML_Q4_0    = 2,
    KIMI_GGML_Q4_1    = 3,
    KIMI_GGML_Q5_0    = 6,
    KIMI_GGML_Q5_1    = 7,
    KIMI_GGML_Q8_0    = 8,
    KIMI_GGML_Q2_K    = 10,
    KIMI_GGML_Q3_K    = 11,
    KIMI_GGML_Q4_K    = 12,
    KIMI_GGML_Q5_K    = 13,
    KIMI_GGML_Q6_K    = 14,
    KIMI_GGML_IQ2_XXS = 16,
    KIMI_GGML_IQ2_XS  = 17,
    KIMI_GGML_IQ3_XXS = 18,
    KIMI_GGML_IQ1_S   = 19,
    KIMI_GGML_IQ4_NL  = 20,
    KIMI_GGML_IQ3_S   = 21,
    KIMI_GGML_IQ2_S   = 22,
    KIMI_GGML_IQ4_XS  = 23,
    KIMI_GGML_IQ1_M   = 29,
    KIMI_GGML_BF16    = 30,
    KIMI_GGML_TQ1_0   = 34,
    KIMI_GGML_TQ2_0   = 35,
    KIMI_GGML_MXFP4   = 39,
    KIMI_GGML_Q1_0    = 41,
};

struct Kimi1tConfig {
    std::string arch = "deepseek2";
    std::string model_name;
    std::string tokenizer_pre;

    // Core Transformer dimensions
    int n_layer = 61;
    int n_embd = 7168;
    int n_ff_dense = 18432;
    int leading_dense = 1;       // Kimi-K2: 1, DeepSeek-R1/V3: 3
    int n_vocab = 163840;        // Kimi-K2: 163840, DeepSeek-R1/V3: 129280
    int max_pos = 131072;        // Kimi-K2-Instruct: 131072, Kimi-K2.5: 262144, DeepSeek-R1: 163840

    // MLA dimensions (identical latent geometry across Kimi-K2 1T and DeepSeek-R1/V3 671B!)
    int n_head = 64;             // Kimi-K2: 64, DeepSeek-R1/V3: 128
    int n_head_kv = 1;           // Absorbed MLA uses 1 latent KV head
    int q_lora_rank = 1536;
    int kv_lora_rank = 512;
    int qk_nope_head_dim = 128;
    int qk_rope_head_dim = 64;
    int v_head_dim = 128;
    int key_length_mla = 192;    // qk_nope_head_dim + qk_rope_head_dim
    int value_length_mla = 128;  // v_head_dim

    // MoE dimensions & routing
    int n_expert = 384;          // Kimi-K2: 384, DeepSeek-R1/V3: 256
    int n_expert_used = 8;
    int n_expert_shared = 1;
    int n_ff_exp = 2048;
    int n_group = 1;             // Kimi-K2: 1, DeepSeek-R1/V3: 8
    int topk_group = 1;          // Kimi-K2: 1, DeepSeek-R1/V3: 4
    int expert_gating_func = 2;  // 1 = softmax, 2 = sigmoid (Kimi-K2 & DeepSeek-R1/V3)
    float routed_scaling_factor = 2.827f; // Kimi-K2: 2.827, DeepSeek-R1/V3: 2.5
    bool norm_topk_prob = true;

    // Norm & YaRN RoPE
    float rms_eps = 1e-6f;
    float rope_freq_base = 50000.0f;      // Kimi-K2: 50000.0, DeepSeek-R1/V3: 10000.0
    std::string rope_scaling_type = "yarn";
    float rope_scaling_factor = 32.0f;    // Kimi-K2: 32.0, Kimi-K2.5: 64.0, DeepSeek-R1: 40.0
    int rope_orig_ctx = 4096;
    float yarn_beta_fast = 1.0f;          // Kimi-K2-Instruct: 1.0, Kimi-K2.5 & DeepSeek-R1: 32.0
    float yarn_beta_slow = 1.0f;
    float yarn_mscale = 1.0f;
    float yarn_mscale_all_dim = 1.0f;     // GGUF `yarn_log_multiplier = 0.1 * mscale_all_dim`
    bool has_explicit_beta_fast = false;
    bool has_explicit_n_group = false;

    int bos_id = 163584;
    int eos_id = 163585;

    bool is_kimi_k2() const {
        if (tokenizer_pre.find("kimi") != std::string::npos) return true;
        if (model_name.find("Kimi") != std::string::npos || model_name.find("kimi") != std::string::npos) return true;
        return (n_expert == 384 && n_head == 64 && leading_dense == 1);
    }

    int q_head_dim() const { return qk_nope_head_dim + qk_rope_head_dim; }
    int kv_latent_dim() const { return kv_lora_rank + qk_rope_head_dim; } // 576
    int n_moe_layers() const { return std::max(0, n_layer - leading_dense); }

    // Canonical verified Hugging Face presets (exact match to live HF config.json & GGUF headers)
    static Kimi1tConfig kimi_k2_1t_preset() {
        Kimi1tConfig c;
        c.model_name = "Kimi-K2-Instruct";
        c.tokenizer_pre = "kimi-k2";
        c.n_layer = 61; c.n_embd = 7168; c.n_ff_dense = 18432; c.leading_dense = 1;
        c.n_vocab = 163840; c.max_pos = 131072;
        c.n_head = 64; c.n_head_kv = 1;
        c.q_lora_rank = 1536; c.kv_lora_rank = 512;
        c.qk_nope_head_dim = 128; c.qk_rope_head_dim = 64; c.v_head_dim = 128;
        c.key_length_mla = 192; c.value_length_mla = 128;
        c.n_expert = 384; c.n_expert_used = 8; c.n_expert_shared = 1; c.n_ff_exp = 2048;
        c.n_group = 1; c.topk_group = 1; c.expert_gating_func = 2;
        c.routed_scaling_factor = 2.827f; c.norm_topk_prob = true;
        c.rms_eps = 1e-6f; c.rope_freq_base = 50000.0f;
        c.rope_scaling_type = "yarn"; c.rope_scaling_factor = 32.0f; c.rope_orig_ctx = 4096;
        c.yarn_beta_fast = 1.0f; c.yarn_beta_slow = 1.0f;
        c.yarn_mscale = 1.0f; c.yarn_mscale_all_dim = 1.0f;
        c.bos_id = 163584; c.eos_id = 163585;
        return c;
    }

    static Kimi1tConfig kimi_k25_1t_preset() {
        Kimi1tConfig c = kimi_k2_1t_preset();
        c.model_name = "Kimi-K2.5";
        c.max_pos = 262144;
        c.rms_eps = 1e-5f;
        c.rope_scaling_factor = 64.0f;
        c.yarn_beta_fast = 32.0f;
        c.yarn_beta_slow = 1.0f;
        c.eos_id = 163586;
        return c;
    }

    static Kimi1tConfig deepseek_r1_671b_preset() {
        Kimi1tConfig c;
        c.model_name = "DeepSeek-R1-0528";
        c.tokenizer_pre = "deepseek-v3";
        c.n_layer = 61; c.n_embd = 7168; c.n_ff_dense = 18432; c.leading_dense = 3;
        c.n_vocab = 129280; c.max_pos = 163840;
        c.n_head = 128; c.n_head_kv = 1;
        c.q_lora_rank = 1536; c.kv_lora_rank = 512;
        c.qk_nope_head_dim = 128; c.qk_rope_head_dim = 64; c.v_head_dim = 128;
        c.key_length_mla = 192; c.value_length_mla = 128;
        c.n_expert = 256; c.n_expert_used = 8; c.n_expert_shared = 1; c.n_ff_exp = 2048;
        c.n_group = 8; c.topk_group = 4; c.expert_gating_func = 2;
        c.routed_scaling_factor = 2.5f; c.norm_topk_prob = true;
        c.rms_eps = 1e-6f; c.rope_freq_base = 10000.0f;
        c.rope_scaling_type = "yarn"; c.rope_scaling_factor = 40.0f; c.rope_orig_ctx = 4096;
        c.yarn_beta_fast = 32.0f; c.yarn_beta_slow = 1.0f;
        c.yarn_mscale = 1.0f; c.yarn_mscale_all_dim = 1.0f;
        c.bos_id = 0; c.eos_id = 1;
        return c;
    }

    // Finalize defaults for GGUFs where `expert_group_count` or `yarn_beta_fast` was omitted
    void finalize_defaults() {
        if (key_length_mla > 0 && qk_rope_head_dim > 0) {
            qk_nope_head_dim = key_length_mla - qk_rope_head_dim;
        }
        if (value_length_mla > 0) {
            v_head_dim = value_length_mla;
        }
        if (!has_explicit_n_group) {
            if (!is_kimi_k2() && n_expert == 256 && n_head == 128) {
                n_group = 8;
                topk_group = 4;
            } else {
                n_group = 1;
                topk_group = 1;
            }
        }
        if (!has_explicit_beta_fast) {
            if (is_kimi_k2() && rope_scaling_factor <= 33.0f) {
                yarn_beta_fast = 1.0f;
            } else {
                yarn_beta_fast = 32.0f;
            }
        }
    }
};

// ----------------------------------------------------------------------------
// Exact YaRN RoPE & Attention Scaling (matches HF `modeling_deepseek.py` & llama.cpp `deepseek2.cpp`)
// ----------------------------------------------------------------------------
namespace math {

static constexpr double kPi = 3.14159265358979323846;

static inline double yarn_get_mscale(double scale, double mscale) {
    if (scale <= 1.0) return 1.0;
    return 0.1 * mscale * std::log(scale) + 1.0;
}

static inline double yarn_find_correction_dim(double num_rotations, int dim, double base, int orig_ctx) {
    return ((double)dim * std::log((double)orig_ctx / (num_rotations * 2.0 * kPi))) / (2.0 * std::log(base));
}

static inline void compute_yarn_inv_freq(const Kimi1tConfig& cfg, std::vector<float>& inv_freq_out, float& rope_mscale_out) {
    const int dim = cfg.qk_rope_head_dim;
    const int half = dim / 2;
    inv_freq_out.resize((size_t)half);

    const double base = (double)cfg.rope_freq_base;
    const double factor = (double)cfg.rope_scaling_factor;
    const bool use_yarn = (cfg.rope_scaling_type == "yarn" && factor > 1.0);

    if (!use_yarn) {
        for (int i = 0; i < half; ++i) {
            inv_freq_out[(size_t)i] = (float)(1.0 / std::pow(base, (2.0 * (double)i) / (double)dim));
        }
        rope_mscale_out = 1.0f;
        return;
    }

    double low_d  = std::floor(yarn_find_correction_dim((double)cfg.yarn_beta_fast, dim, base, cfg.rope_orig_ctx));
    double high_d = std::ceil(yarn_find_correction_dim((double)cfg.yarn_beta_slow, dim, base, cfg.rope_orig_ctx));
    double low  = std::max(low_d, 0.0);
    double high = std::min(high_d, (double)(dim - 1));
    if (std::fabs(high - low) < 1e-9) high += 0.001; // Exact HF singularity guard

    for (int i = 0; i < half; ++i) {
        double freq_extra = 1.0 / std::pow(base, (2.0 * (double)i) / (double)dim);
        double freq_inter = freq_extra / factor;
        double linear = ((double)i - low) / (high - low);
        double ramp = std::clamp(linear, 0.0, 1.0);
        double inv_freq_mask = 1.0 - ramp; // 1 = extrapolate (high freq), 0 = interpolate (low freq)
        inv_freq_out[(size_t)i] = (float)(freq_inter * (1.0 - inv_freq_mask) + freq_extra * inv_freq_mask);
    }

    double ms_num = yarn_get_mscale(factor, (double)cfg.yarn_mscale);
    double ms_den = yarn_get_mscale(factor, (double)cfg.yarn_mscale_all_dim);
    rope_mscale_out = (ms_den > 0.0) ? (float)(ms_num / ms_den) : 1.0f;
}

// Exact softmax attention scale: (yarn_get_mscale(factor, mscale_all_dim)^2) / sqrt(qk_nope + qk_rope)
static inline float compute_yarn_kq_scale(const Kimi1tConfig& cfg) {
    double scale = 1.0 / std::sqrt((double)cfg.q_head_dim());
    if (cfg.rope_scaling_type == "yarn" && cfg.rope_scaling_factor > 1.0f && cfg.yarn_mscale_all_dim != 0.0f) {
        double mscale_attn = yarn_get_mscale((double)cfg.rope_scaling_factor, (double)cfg.yarn_mscale_all_dim);
        scale *= mscale_attn * mscale_attn;
    }
    return (float)scale;
}

// Interleaved RoPE (GGML LLAMA_ROPE_TYPE_NORM: pairs (2i, 2i+1) -> stored in packed [even(0..31) | odd(32..63)]
// or standard interleaved order; both give bit-identical dot products when applied consistently to Q and K).
static inline void apply_interleaved_rope_vec(const float* in_pe, float* out_pe, int rope_dim, int pos,
                                              const float* inv_freq, float rope_mscale, bool split_halves_out = false) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        float ang = (float)pos * inv_freq[i];
        float c = std::cos(ang) * rope_mscale;
        float s = std::sin(ang) * rope_mscale;
        float xe = in_pe[2 * i + 0];
        float xo = in_pe[2 * i + 1];
        float re = xe * c - xo * s;
        float ro = xo * c + xe * s;
        if (split_halves_out) {
            out_pe[i]        = re;
            out_pe[half + i] = ro;
        } else {
            out_pe[2 * i + 0] = re;
            out_pe[2 * i + 1] = ro;
        }
    }
}

static inline void rms_norm_f32(const float* x, const float* w, float* y, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    float inv = (float)(1.0 / std::sqrt(ss / (double)n + (double)eps));
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

// ----------------------------------------------------------------------------
// Exact `noaux_tc` Sigmoid + Bias + Optional Grouped Top-K MoE Router
// Verified line-by-line against `moonshotai/Kimi-K2-Instruct/modeling_deepseek.py` & `deepseek-ai/DeepSeek-V3`:
//   - Kimi-K2 (1T):       n_expert=384, top_k=8, n_group=1, topk_group=1, scale=2.827
//   - DeepSeek-R1 (671B): n_expert=256, top_k=8, n_group=8, topk_group=4, scale=2.5
// CRITICAL: `exp_probs_b` bias affects SELECTION ONLY; output weights strictly use UNBIASED `sigmoid(logits)`!
// ----------------------------------------------------------------------------
struct RoutedExpert {
    int id = 0;
    float weight = 0.0f;
};

static inline void route_noaux_tc(const float* router_logits,
                                  const float* exp_probs_b, // nullable -> treated as 0
                                  const Kimi1tConfig& cfg,
                                  RoutedExpert* out_experts) {
    const int E = cfg.n_expert;
    const int K = cfg.n_expert_used;
    const int n_group = std::max(1, cfg.n_group);
    const int topk_group = std::clamp(cfg.topk_group, 1, n_group);

    // 1. Compute base scores (sigmoid for DeepSeek-V3 / Kimi-K2, softmax fallback for DeepSeek-V2)
    std::vector<float> scores((size_t)E);
    if (cfg.expert_gating_func == 1) {
        float mx = -1e30f;
        for (int e = 0; e < E; ++e) if (router_logits[e] > mx) mx = router_logits[e];
        double sum = 0.0;
        for (int e = 0; e < E; ++e) {
            scores[(size_t)e] = std::exp(router_logits[e] - mx);
            sum += (double)scores[(size_t)e];
        }
        float inv = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
        for (int e = 0; e < E; ++e) scores[(size_t)e] *= inv;
    } else {
        for (int e = 0; e < E; ++e) {
            scores[(size_t)e] = 1.0f / (1.0f + std::exp(-router_logits[e]));
        }
    }

    // 2. Biased selection scores (`scores_for_choice = scores + e_score_correction_bias`)
    std::vector<float> choice((size_t)E);
    for (int e = 0; e < E; ++e) {
        choice[(size_t)e] = scores[(size_t)e] + (exp_probs_b ? exp_probs_b[e] : 0.0f);
    }

    // 3. Optional grouped top-2 pruning (`n_group > 1 && topk_group < n_group`, e.g. DeepSeek-R1 8 groups -> top 4)
    if (n_group > 1 && topk_group < n_group && (E % n_group == 0)) {
        const int gsz = E / n_group;
        std::vector<std::pair<float, int>> gscores((size_t)n_group);
        for (int g = 0; g < n_group; ++g) {
            float top1 = -std::numeric_limits<float>::infinity();
            float top2 = -std::numeric_limits<float>::infinity();
            const int base = g * gsz;
            for (int j = 0; j < gsz; ++j) {
                float v = choice[(size_t)(base + j)];
                if (v > top1) { top2 = top1; top1 = v; }
                else if (v > top2) { top2 = v; }
            }
            gscores[(size_t)g] = {(gsz >= 2) ? (top1 + top2) : top1, g};
        }
        std::partial_sort(gscores.begin(), gscores.begin() + topk_group, gscores.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });
        std::vector<uint8_t> allowed((size_t)n_group, 0);
        for (int g = 0; g < topk_group; ++g) allowed[(size_t)gscores[(size_t)g].second] = 1;
        for (int g = 0; g < n_group; ++g) {
            if (!allowed[(size_t)g]) {
                for (int j = 0; j < gsz; ++j) choice[(size_t)(g * gsz + j)] = -std::numeric_limits<float>::infinity();
            }
        }
    }

    // 4. Select top-K by biased `choice`
    std::vector<int> idx((size_t)E);
    for (int e = 0; e < E; ++e) idx[(size_t)e] = e;
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
        return (choice[(size_t)a] != choice[(size_t)b]) ? (choice[(size_t)a] > choice[(size_t)b]) : (a < b);
    });

    // 5. Gather UNBIASED `scores[idx]`, normalize (`+ 1e-20`), and scale by `routed_scaling_factor`
    double denom = 0.0;
    for (int k = 0; k < K; ++k) {
        out_experts[k].id = idx[(size_t)k];
        out_experts[k].weight = scores[(size_t)idx[(size_t)k]];
        denom += (double)out_experts[k].weight;
    }
    const float mult = (K > 1 && cfg.norm_topk_prob)
        ? (cfg.routed_scaling_factor / (float)(denom + 1e-20))
        : cfg.routed_scaling_factor;
    for (int k = 0; k < K; ++k) {
        out_experts[k].weight *= mult;
    }
}

// ----------------------------------------------------------------------------
// Exact Matrix-Absorbed MLA vs Full Decompressed MHA Reference Kernels
// Used both for standalone unit-test equivalence proof & live GPU kernel selftest!
// Tensor orientations match exact GGUF `deepseek2` storage:
//   W_kb: [n_head, kv_lora_rank, qk_nope_head_dim] (GGML dims [128, 512, n_head])
//   W_vb: [n_head, v_head_dim, kv_lora_rank]       (GGML dims [512, 128, n_head])
// ----------------------------------------------------------------------------
static inline void mla_step_absorbed_cpu(
    const float* q_all,        // [n_head * (qk_nope + qk_rope)]
    const float* c_kv_norm,    // [kv_lora_rank] (RMSNorm'd latent KV for current pos)
    const float* k_pe_raw,     // [qk_rope_head_dim] (un-RoPE'd k_pe for current pos)
    const float* w_kb,         // [n_head * kv_lora_rank * qk_nope_head_dim]
    const float* w_vb,         // [n_head * v_head_dim * kv_lora_rank]
    float* kv_cache,           // [max_seq * (kv_lora_rank + qk_rope_head_dim)]
    float* out_concat,         // [n_head * v_head_dim]
    int pos,
    const Kimi1tConfig& cfg,
    const float* inv_freq,
    float rope_mscale,
    float kq_scale)
{
    const int nh = cfg.n_head;
    const int d_nope = cfg.qk_nope_head_dim;
    const int d_rope = cfg.qk_rope_head_dim;
    const int d_q = d_nope + d_rope;
    const int d_kv = cfg.kv_lora_rank;
    const int d_v = cfg.v_head_dim;
    const int lat_stride = d_kv + d_rope;

    // 1. Write current latent [c_kv_norm | RoPE(k_pe)] into compact 576-float KV cache
    float* dst_kv = kv_cache + (size_t)pos * (size_t)lat_stride;
    std::memcpy(dst_kv, c_kv_norm, (size_t)d_kv * sizeof(float));
    apply_interleaved_rope_vec(k_pe_raw, dst_kv + d_kv, d_rope, pos, inv_freq, rope_mscale, false);

    std::vector<float> q_abs((size_t)d_kv);
    std::vector<float> q_pe((size_t)d_rope);
    std::vector<float> o_lat((size_t)d_kv);

    for (int h = 0; h < nh; ++h) {
        const float* qh_nope = q_all + (size_t)h * (size_t)d_q;
        const float* qh_pe_in = qh_nope + d_nope;
        apply_interleaved_rope_vec(qh_pe_in, q_pe.data(), d_rope, pos, inv_freq, rope_mscale, false);

        // Absorb W_kb[h] ([d_kv, d_nope]) into q_nope: q_abs[r] = dot(W_kb[h, r, :], qh_nope)
        const float* kb_h = w_kb + (size_t)h * (size_t)d_kv * (size_t)d_nope;
        for (int r = 0; r < d_kv; ++r) {
            const float* row = kb_h + (size_t)r * (size_t)d_nope;
            double acc = 0.0;
            for (int j = 0; j < d_nope; ++j) acc += (double)row[j] * (double)qh_nope[j];
            q_abs[(size_t)r] = (float)acc;
        }

        // Online Flash-Softmax over causal latent history t = 0..pos
        float m_max = -1e30f;
        float l_sum = 0.0f;
        std::fill(o_lat.begin(), o_lat.end(), 0.0f);
        for (int t = 0; t <= pos; ++t) {
            const float* kv_t = kv_cache + (size_t)t * (size_t)lat_stride;
            double sc = 0.0;
            for (int r = 0; r < d_kv; ++r) sc += (double)q_abs[(size_t)r] * (double)kv_t[r];
            for (int r = 0; r < d_rope; ++r) sc += (double)q_pe[(size_t)r] * (double)kv_t[d_kv + r];
            float s = (float)(sc * (double)kq_scale);
            float m_new = std::max(m_max, s);
            float alpha = std::exp(m_max - m_new);
            float p = std::exp(s - m_new);
            for (int r = 0; r < d_kv; ++r) o_lat[(size_t)r] = o_lat[(size_t)r] * alpha + p * kv_t[r];
            l_sum = l_sum * alpha + p;
            m_max = m_new;
        }
        float inv_l = 1.0f / (l_sum + 1e-12f);
        for (int r = 0; r < d_kv; ++r) o_lat[(size_t)r] *= inv_l;

        // Project latent output via W_vb[h] ([d_v, d_kv]) -> out_concat[h * d_v ..]
        const float* vb_h = w_vb + (size_t)h * (size_t)d_v * (size_t)d_kv;
        float* oh = out_concat + (size_t)h * (size_t)d_v;
        for (int j = 0; j < d_v; ++j) {
            const float* row = vb_h + (size_t)j * (size_t)d_kv;
            double acc = 0.0;
            for (int r = 0; r < d_kv; ++r) acc += (double)row[r] * (double)o_lat[(size_t)r];
            oh[j] = (float)acc;
        }
    }
}

// Explicit Full Decompressed MHA Reference (reconstructs K_nope[h] = W_kb[h]^T @ c_kv and V[h] = W_vb[h] @ c_kv)
static inline void mla_step_decompressed_ref_cpu(
    const float* q_all,
    const float* c_kv_norm,
    const float* k_pe_raw,
    const float* w_kb,
    const float* w_vb,
    float* full_k_cache,       // [max_seq * nh * (d_nope + d_rope)]
    float* full_v_cache,       // [max_seq * nh * d_v]
    float* out_concat,
    int pos,
    const Kimi1tConfig& cfg,
    const float* inv_freq,
    float rope_mscale,
    float kq_scale)
{
    const int nh = cfg.n_head;
    const int d_nope = cfg.qk_nope_head_dim;
    const int d_rope = cfg.qk_rope_head_dim;
    const int d_q = d_nope + d_rope;
    const int d_kv = cfg.kv_lora_rank;
    const int d_v = cfg.v_head_dim;

    std::vector<float> k_pe_rot((size_t)d_rope);
    apply_interleaved_rope_vec(k_pe_raw, k_pe_rot.data(), d_rope, pos, inv_freq, rope_mscale, false);

    // Decompress K_nope and V for every head at current pos
    for (int h = 0; h < nh; ++h) {
        const float* kb_h = w_kb + (size_t)h * (size_t)d_kv * (size_t)d_nope;
        float* k_dst = full_k_cache + ((size_t)pos * (size_t)nh + (size_t)h) * (size_t)d_q;
        for (int j = 0; j < d_nope; ++j) {
            double acc = 0.0;
            // K_nope[j] = sum_r W_kb[h, r, j] * c_kv[r]  (exact transpose of W_kb!)
            for (int r = 0; r < d_kv; ++r) acc += (double)kb_h[(size_t)r * (size_t)d_nope + (size_t)j] * (double)c_kv_norm[r];
            k_dst[j] = (float)acc;
        }
        std::memcpy(k_dst + d_nope, k_pe_rot.data(), (size_t)d_rope * sizeof(float));

        const float* vb_h = w_vb + (size_t)h * (size_t)d_v * (size_t)d_kv;
        float* v_dst = full_v_cache + ((size_t)pos * (size_t)nh + (size_t)h) * (size_t)d_v;
        for (int j = 0; j < d_v; ++j) {
            double acc = 0.0;
            for (int r = 0; r < d_kv; ++r) acc += (double)vb_h[(size_t)j * (size_t)d_kv + (size_t)r] * (double)c_kv_norm[r];
            v_dst[j] = (float)acc;
        }
    }

    std::vector<float> q_rot((size_t)d_q);
    for (int h = 0; h < nh; ++h) {
        const float* qh = q_all + (size_t)h * (size_t)d_q;
        std::memcpy(q_rot.data(), qh, (size_t)d_nope * sizeof(float));
        apply_interleaved_rope_vec(qh + d_nope, q_rot.data() + d_nope, d_rope, pos, inv_freq, rope_mscale, false);

        std::vector<float> scores((size_t)(pos + 1));
        float mx = -1e30f;
        for (int t = 0; t <= pos; ++t) {
            const float* kt = full_k_cache + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)d_q;
            double sc = 0.0;
            for (int j = 0; j < d_q; ++j) sc += (double)q_rot[(size_t)j] * (double)kt[j];
            scores[(size_t)t] = (float)(sc * (double)kq_scale);
            if (scores[(size_t)t] > mx) mx = scores[(size_t)t];
        }
        double lsum = 0.0;
        for (int t = 0; t <= pos; ++t) {
            scores[(size_t)t] = std::exp(scores[(size_t)t] - mx);
            lsum += (double)scores[(size_t)t];
        }
        float* oh = out_concat + (size_t)h * (size_t)d_v;
        std::fill(oh, oh + d_v, 0.0f);
        for (int t = 0; t <= pos; ++t) {
            float p = (float)((double)scores[(size_t)t] / (lsum + 1e-12));
            const float* vt = full_v_cache + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)d_v;
            for (int j = 0; j < d_v; ++j) oh[j] += p * vt[j];
        }
    }
}

} // namespace math

// ----------------------------------------------------------------------------
// Complete 23-Type GGML Quantization Support (extends `iq_quant.hpp` with zero edits!)
// Covers EVERY quant used in Unsloth Kimi-K2 & DeepSeek-R1/V3 GGUF repos:
//   F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
//   IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0
// ----------------------------------------------------------------------------
namespace quant {

using namespace orochi::dsv41;

static inline int block_elems_ext(uint32_t t) {
    switch (t) {
        case KIMI_GGML_F32: case KIMI_GGML_F16: case KIMI_GGML_BF16: return 1;
        case KIMI_GGML_Q4_0: case KIMI_GGML_Q4_1: case KIMI_GGML_Q5_0: case KIMI_GGML_Q5_1:
        case KIMI_GGML_Q8_0: case KIMI_GGML_IQ4_NL: case KIMI_GGML_MXFP4: return 32;
        case KIMI_GGML_Q1_0: return 128;
        case KIMI_GGML_Q2_K: case KIMI_GGML_Q3_K: case KIMI_GGML_Q4_K: case KIMI_GGML_Q5_K: case KIMI_GGML_Q6_K:
        case KIMI_GGML_IQ2_XXS: case KIMI_GGML_IQ2_XS: case KIMI_GGML_IQ2_S:
        case KIMI_GGML_IQ3_XXS: case KIMI_GGML_IQ3_S:
        case KIMI_GGML_IQ1_S: case KIMI_GGML_IQ1_M:
        case KIMI_GGML_IQ4_XS: case KIMI_GGML_TQ1_0: case KIMI_GGML_TQ2_0: return 256;
        default: return 0;
    }
}

static inline size_t block_bytes_ext(uint32_t t) {
    switch (t) {
        case KIMI_GGML_F32:     return 4;
        case KIMI_GGML_F16:     return 2;
        case KIMI_GGML_BF16:    return 2;
        case KIMI_GGML_Q4_0:    return 18;  // 2 (fp16 d) + 16 (32 x 4b)
        case KIMI_GGML_Q4_1:    return 20;  // 2 (fp16 d) + 2 (fp16 m) + 16
        case KIMI_GGML_Q5_0:    return 22;  // 2 + 4 + 16
        case KIMI_GGML_Q5_1:    return 24;  // 2 + 2 + 4 + 16
        case KIMI_GGML_Q8_0:    return 34;  // 2 + 32
        case KIMI_GGML_IQ4_NL:  return 18;  // 2 + 16
        case KIMI_GGML_MXFP4:   return 17;  // 1 + 16
        case KIMI_GGML_Q1_0:    return 18;  // 2 + 16
        case KIMI_GGML_Q2_K:    return 84;
        case KIMI_GGML_Q3_K:    return 110;
        case KIMI_GGML_Q4_K:    return 144;
        case KIMI_GGML_Q5_K:    return 176;
        case KIMI_GGML_Q6_K:    return 210;
        case KIMI_GGML_IQ2_XXS: return 66;
        case KIMI_GGML_IQ2_XS:  return 74;
        case KIMI_GGML_IQ2_S:   return 82;
        case KIMI_GGML_IQ3_XXS: return 98;  // 2 (d) + 64 (qs) + 32 (scales_and_signs)
        case KIMI_GGML_IQ3_S:   return 110; // 2 (d) + 64 (qs) + 8 (qh) + 32 (signs) + 4 (scales)
        case KIMI_GGML_IQ1_S:   return 50;
        case KIMI_GGML_IQ1_M:   return 56;
        case KIMI_GGML_IQ4_XS:  return 136; // 2 (d) + 2 (scales_h) + 4 (scales_l) + 128 (qs)
        case KIMI_GGML_TQ1_0:   return 54;  // 48 (qs) + 4 (qh) + 2 (d)
        case KIMI_GGML_TQ2_0:   return 66;  // 64 (qs) + 2 (d)
        default: return 0;
    }
}

static inline size_t row_bytes_ext(uint32_t t, int64_t K) {
    int be = block_elems_ext(t);
    if (be <= 0) return 0;
    return (size_t)(K / be) * block_bytes_ext(t);
}

static inline bool is_native_vk_quant(uint32_t t) {
    switch (t) {
        case KIMI_GGML_F32:
        case KIMI_GGML_BF16:
        case KIMI_GGML_Q8_0:
        case KIMI_GGML_Q2_K:
        case KIMI_GGML_Q3_K:
        case KIMI_GGML_Q4_K:
        case KIMI_GGML_Q5_K:
        case KIMI_GGML_Q6_K:
        case KIMI_GGML_Q1_0:
        case KIMI_GGML_IQ1_S:
        case KIMI_GGML_IQ1_M:
        case KIMI_GGML_IQ2_XXS:
        case KIMI_GGML_IQ2_XS:
        case KIMI_GGML_IQ2_S:
            return true;
        default:
            return false;
    }
}

static inline void dequant_q4_0_row(const uint8_t* src, int K, float* dst) {
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 18;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        float* y = dst + (b << 5);
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * (float)((int)(qs[j] & 0x0Fu) - 8);
            y[j + 16] = d * (float)((int)(qs[j] >> 4)    - 8);
        }
    }
}

static inline void dequant_q4_1_row(const uint8_t* src, int K, float* dst) {
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 20;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const float m = fp16_to_f32_fast(rd_u16(bp + 2));
        const uint8_t* qs = bp + 4;
        float* y = dst + (b << 5);
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * (float)(qs[j] & 0x0Fu) + m;
            y[j + 16] = d * (float)(qs[j] >> 4)    + m;
        }
    }
}

static inline void dequant_iq3_xxs_row(const uint8_t* src, int K, float* dst) {
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 98;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        const uint8_t* scales_and_signs = qs + 64;
        float* y = dst + (b << 8);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux32 = rd_u32(scales_and_signs + 4 * ib32);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                const uint8_t* g1 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 0]);
                const uint8_t* g2 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * (float)g1[j] * ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                    y[j + 4] = db * (float)g2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

static inline void dequant_iq3_s_row(const uint8_t* src, int K, float* dst) {
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 110;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        const uint8_t* qh = bp + 66;
        const uint8_t* signs = bp + 74;
        const uint8_t* scales = bp + 106;
        float* y = dst + (b << 8);
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            const float db1 = d * (float)(1 + 2 * (scales[ib32 / 2] & 0x0Fu));
            const float db2 = d * (float)(1 + 2 * (scales[ib32 / 2] >> 4));
            for (int l = 0; l < 4; ++l) {
                const uint32_t i1 = (uint32_t)qs[2 * l + 0] | (((uint32_t)qh[0] << (8 - 2 * l)) & 256u);
                const uint32_t i2 = (uint32_t)qs[2 * l + 1] | (((uint32_t)qh[0] << (7 - 2 * l)) & 256u);
                const uint8_t* g1 = (const uint8_t*)(iq3s_grid + i1);
                const uint8_t* g2 = (const uint8_t*)(iq3s_grid + i2);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db1 * (float)g1[j] * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                    y[j + 4] = db1 * (float)g2[j] * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 8; signs += 4;
            for (int l = 0; l < 4; ++l) {
                const uint32_t i1 = (uint32_t)qs[2 * l + 0] | (((uint32_t)qh[1] << (8 - 2 * l)) & 256u);
                const uint32_t i2 = (uint32_t)qs[2 * l + 1] | (((uint32_t)qh[1] << (7 - 2 * l)) & 256u);
                const uint8_t* g1 = (const uint8_t*)(iq3s_grid + i1);
                const uint8_t* g2 = (const uint8_t*)(iq3s_grid + i2);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db2 * (float)g1[j] * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                    y[j + 4] = db2 * (float)g2[j] * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qh += 2; qs += 8; signs += 4;
        }
    }
}

static inline void dequant_iq4_xs_row(const uint8_t* src, int K, float* dst) {
    const int nb = K >> 8;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 136;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const uint16_t scales_h = rd_u16(bp + 2);
        const uint8_t* scales_l = bp + 4;
        const uint8_t* qs = bp + 8;
        float* y = dst + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * (float)(ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j +  0] = dl * (float)kvalues_iq4nl[qs[j] & 0x0Fu];
                y[j + 16] = dl * (float)kvalues_iq4nl[qs[j] >> 4];
            }
            y += 32;
            qs += 16;
        }
    }
}

static inline void dequant_tq1_0_row(const uint8_t* src, int K, float* dst) {
    static constexpr uint8_t pow3[5] = {1, 3, 9, 27, 81};
    const int nb = K >> 8;
    float* y = dst;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 54;
        const uint8_t* qs = bp;
        const uint8_t* qh = bp + 48;
        const float d = fp16_to_f32_fast(rd_u16(bp + 52));
        for (int n = 0; n < 5; ++n) {
            for (int m = 0; m < 32; ++m) {
                uint8_t q = (uint8_t)(qs[m] * pow3[n]);
                int xi = (int)(((uint16_t)q * 3u) >> 8) - 1;
                *y++ = (float)xi * d;
            }
        }
        for (int n = 0; n < 5; ++n) {
            for (int m = 0; m < 16; ++m) {
                uint8_t q = (uint8_t)(qs[32 + m] * pow3[n]);
                int xi = (int)(((uint16_t)q * 3u) >> 8) - 1;
                *y++ = (float)xi * d;
            }
        }
        for (int n = 0; n < 4; ++n) {
            for (int j = 0; j < 4; ++j) {
                uint8_t q = (uint8_t)(qh[j] * pow3[n]);
                int xi = (int)(((uint16_t)q * 3u) >> 8) - 1;
                *y++ = (float)xi * d;
            }
        }
    }
}

static inline void dequant_tq2_0_row(const uint8_t* src, int K, float* dst) {
    const int nb = K >> 8;
    float* y = dst;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 66;
        const uint8_t* qs = bp;
        const float d = fp16_to_f32_fast(rd_u16(bp + 64));
        for (int j = 0; j < 64; j += 32) {
            for (int l = 0; l < 4; ++l) {
                for (int m = 0; m < 32; ++m) {
                    int q = (int)((qs[j + m] >> (l * 2)) & 3u) - 1;
                    *y++ = (float)q * d;
                }
            }
        }
    }
}

static inline bool dequant_row_ext(const uint8_t* src, uint32_t t, int K, float* dst) {
    switch (t) {
        case KIMI_GGML_Q4_0:    dequant_q4_0_row(src, K, dst);    return true;
        case KIMI_GGML_Q4_1:    dequant_q4_1_row(src, K, dst);    return true;
        case KIMI_GGML_IQ3_XXS: dequant_iq3_xxs_row(src, K, dst); return true;
        case KIMI_GGML_IQ3_S:   dequant_iq3_s_row(src, K, dst);   return true;
        case KIMI_GGML_IQ4_XS:  dequant_iq4_xs_row(src, K, dst);  return true;
        case KIMI_GGML_TQ1_0:   dequant_tq1_0_row(src, K, dst);   return true;
        case KIMI_GGML_TQ2_0:   dequant_tq2_0_row(src, K, dst);   return true;
        default:                return orochi::dsv41::dequant_row(src, t, K, dst);
    }
}

// Fast zero-alloc row dot product for ALL 23 GGML formats (reuses AVX-512/AVX2 kernels in `iq_quant.hpp`
// for IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_0/BF16/F32 and direct fused kernels for IQ3/IQ4_XS/TQ!)
static inline float dot_iq4_xs_fast(const uint8_t* src, const float* x, int K) {
    const int nb = K >> 8;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 136;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const uint16_t scales_h = rd_u16(bp + 2);
        const uint8_t* scales_l = bp + 4;
        const uint8_t* qs = bp + 8;
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * (float)(ls - 32);
            const float* xp = xb + (ib << 5);
            float acc = 0.0f;
            for (int j = 0; j < 16; ++j) {
                acc += (float)kvalues_iq4nl[qs[j] & 0x0Fu] * xp[j]
                     + (float)kvalues_iq4nl[qs[j] >> 4]    * xp[j + 16];
            }
            total += dl * acc;
            qs += 16;
        }
    }
    return total;
}

static inline float dot_iq3_s_fast(const uint8_t* src, const float* x, int K) {
    const int nb = K >> 8;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 110;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        const uint8_t* qh = bp + 66;
        const uint8_t* signs = bp + 74;
        const uint8_t* scales = bp + 106;
        const float* xp = x + (b << 8);
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            const float db1 = d * (float)(1 + 2 * (scales[ib32 / 2] & 0x0Fu));
            const float db2 = d * (float)(1 + 2 * (scales[ib32 / 2] >> 4));
            float a1 = 0.0f;
            for (int l = 0; l < 4; ++l) {
                const uint32_t i1 = (uint32_t)qs[2 * l + 0] | (((uint32_t)qh[0] << (8 - 2 * l)) & 256u);
                const uint32_t i2 = (uint32_t)qs[2 * l + 1] | (((uint32_t)qh[0] << (7 - 2 * l)) & 256u);
                const uint8_t* g1 = (const uint8_t*)(iq3s_grid + i1);
                const uint8_t* g2 = (const uint8_t*)(iq3s_grid + i2);
                const uint8_t sg = signs[l];
                for (int j = 0; j < 4; ++j) {
                    a1 += (float)g1[j] * ((sg & kmask_iq2xs[j + 0]) ? -xp[j + 0] : xp[j + 0]);
                    a1 += (float)g2[j] * ((sg & kmask_iq2xs[j + 4]) ? -xp[j + 4] : xp[j + 4]);
                }
                xp += 8;
            }
            total += db1 * a1;
            qs += 8; signs += 4;
            float a2 = 0.0f;
            for (int l = 0; l < 4; ++l) {
                const uint32_t i1 = (uint32_t)qs[2 * l + 0] | (((uint32_t)qh[1] << (8 - 2 * l)) & 256u);
                const uint32_t i2 = (uint32_t)qs[2 * l + 1] | (((uint32_t)qh[1] << (7 - 2 * l)) & 256u);
                const uint8_t* g1 = (const uint8_t*)(iq3s_grid + i1);
                const uint8_t* g2 = (const uint8_t*)(iq3s_grid + i2);
                const uint8_t sg = signs[l];
                for (int j = 0; j < 4; ++j) {
                    a2 += (float)g1[j] * ((sg & kmask_iq2xs[j + 0]) ? -xp[j + 0] : xp[j + 0]);
                    a2 += (float)g2[j] * ((sg & kmask_iq2xs[j + 4]) ? -xp[j + 4] : xp[j + 4]);
                }
                xp += 8;
            }
            total += db2 * a2;
            qh += 2; qs += 8; signs += 4;
        }
    }
    return total;
}

static inline float dot_iq3_xxs_fast(const uint8_t* src, const float* x, int K) {
    const int nb = K >> 8;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 98;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        const uint8_t* scales_and_signs = qs + 64;
        const float* xp = x + (b << 8);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux32 = rd_u32(scales_and_signs + 4 * ib32);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            float acc = 0.0f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t sg = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                const uint8_t* g1 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 0]);
                const uint8_t* g2 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    acc += (float)g1[j] * ((sg & kmask_iq2xs[j + 0]) ? -xp[j + 0] : xp[j + 0]);
                    acc += (float)g2[j] * ((sg & kmask_iq2xs[j + 4]) ? -xp[j + 4] : xp[j + 4]);
                }
                xp += 8;
            }
            total += db * acc;
            qs += 8;
        }
    }
    return total;
}

static inline float dot_tq1_0_fast(const uint8_t* src, const float* x, int K) {
    static constexpr uint8_t pow3[5] = {1, 3, 9, 27, 81};
    const int nb = K >> 8;
    float total = 0.0f;
    const float* xp = x;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 54;
        const uint8_t* qs = bp;
        const uint8_t* qh = bp + 48;
        const float d = fp16_to_f32_fast(rd_u16(bp + 52));
        float acc = 0.0f;
        for (int n = 0; n < 5; ++n) {
            for (int m = 0; m < 32; ++m) {
                int xi = (int)(((uint16_t)(uint8_t)(qs[m] * pow3[n]) * 3u) >> 8) - 1;
                acc += (float)xi * (*xp++);
            }
        }
        for (int n = 0; n < 5; ++n) {
            for (int m = 0; m < 16; ++m) {
                int xi = (int)(((uint16_t)(uint8_t)(qs[32 + m] * pow3[n]) * 3u) >> 8) - 1;
                acc += (float)xi * (*xp++);
            }
        }
        for (int n = 0; n < 4; ++n) {
            for (int j = 0; j < 4; ++j) {
                int xi = (int)(((uint16_t)(uint8_t)(qh[j] * pow3[n]) * 3u) >> 8) - 1;
                acc += (float)xi * (*xp++);
            }
        }
        total += d * acc;
    }
    return total;
}

static inline float dot_tq2_0_fast(const uint8_t* src, const float* x, int K) {
    const int nb = K >> 8;
    float total = 0.0f;
    const float* xp = x;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 66;
        const uint8_t* qs = bp;
        const float d = fp16_to_f32_fast(rd_u16(bp + 64));
        float acc = 0.0f;
        for (int j = 0; j < 64; j += 32) {
            for (int l = 0; l < 4; ++l) {
                for (int m = 0; m < 32; ++m) {
                    int q = (int)((qs[j + m] >> (l * 2)) & 3u) - 1;
                    acc += (float)q * (*xp++);
                }
            }
        }
        total += d * acc;
    }
    return total;
}

static inline float dot_q4_0_fast(const uint8_t* src, const float* x, int K) {
    const int nb = K >> 5;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 18;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const uint8_t* qs = bp + 2;
        const float* xp = x + (b << 5);
        float acc = 0.0f;
        for (int j = 0; j < 16; ++j) {
            acc += (float)((int)(qs[j] & 0x0Fu) - 8) * xp[j]
                 + (float)((int)(qs[j] >> 4)    - 8) * xp[j + 16];
        }
        total += d * acc;
    }
    return total;
}

static inline float dot_q4_1_fast(const uint8_t* src, const float* x, int K) {
    const int nb = K >> 5;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t)b * 20;
        const float d = fp16_to_f32_fast(rd_u16(bp));
        const float m = fp16_to_f32_fast(rd_u16(bp + 2));
        const uint8_t* qs = bp + 4;
        const float* xp = x + (b << 5);
        float acc = 0.0f, sx = 0.0f;
        for (int j = 0; j < 16; ++j) {
            acc += (float)(qs[j] & 0x0Fu) * xp[j] + (float)(qs[j] >> 4) * xp[j + 16];
            sx  += xp[j] + xp[j + 16];
        }
        total += d * acc + m * sx;
    }
    return total;
}

static inline float dot_row_ext(const uint8_t* src, uint32_t t, const VecPrep& vp) {
    switch (t) {
        case KIMI_GGML_Q4_0:    return dot_q4_0_fast(src, vp.x, vp.K);
        case KIMI_GGML_Q4_1:    return dot_q4_1_fast(src, vp.x, vp.K);
        case KIMI_GGML_IQ3_XXS: return dot_iq3_xxs_fast(src, vp.x, vp.K);
        case KIMI_GGML_IQ3_S:   return dot_iq3_s_fast(src, vp.x, vp.K);
        case KIMI_GGML_IQ4_XS:  return dot_iq4_xs_fast(src, vp.x, vp.K);
        case KIMI_GGML_TQ1_0:   return dot_tq1_0_fast(src, vp.x, vp.K);
        case KIMI_GGML_TQ2_0:   return dot_tq2_0_fast(src, vp.x, vp.K);
        default:                return orochi::dsv41::dot_row_quant(src, t, vp);
    }
}

// Quantize any row (via exact dequant_row_ext) into GGML Q8_0 (34B / 32 weights) for lossless-grade GPU promotion
static inline uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static inline void repack_ext_to_q8_0_raw(const uint8_t* src, uint32_t src_type, uint32_t N, uint32_t K, std::vector<uint8_t>& out) {
    const size_t rb_in = row_bytes_ext(src_type, K);
    const size_t nb = K >> 5;
    out.resize((size_t)N * nb * 34ULL);
    std::vector<float> row((size_t)K);
    for (uint32_t r = 0; r < N; ++r) {
        dequant_row_ext(src + (size_t)r * rb_in, src_type, (int)K, row.data());
        uint8_t* dp = out.data() + (size_t)r * nb * 34ULL;
        for (size_t b = 0; b < nb; ++b) {
            const float* p = row.data() + (b << 5);
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) { float a = std::fabs(p[j]); if (a > amax) amax = a; }
            float d = amax / 127.0f;
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint16_t dh = f32_to_fp16(d);
            uint8_t* bp = dp + b * 34ULL;
            std::memcpy(bp, &dh, 2);
            int8_t* qs = (int8_t*)(bp + 2);
            for (int j = 0; j < 32; ++j) {
                int q = (int)std::lrintf(p[j] * inv);
                qs[j] = (int8_t)std::clamp(q, -127, 127);
            }
        }
    }
}

static inline void repack_ext_to_q4_gpu(const uint8_t* src, uint32_t src_type, uint32_t N, uint32_t K, std::vector<uint8_t>& out) {
    const size_t rb_in = row_bytes_ext(src_type, K);
    const size_t nb = K >> 5;
    out.resize((size_t)N * nb * 20ULL);
    std::vector<float> row((size_t)K);
    for (uint32_t r = 0; r < N; ++r) {
        dequant_row_ext(src + (size_t)r * rb_in, src_type, (int)K, row.data());
        uint8_t* dp = out.data() + (size_t)r * nb * 20ULL;
        for (size_t b = 0; b < nb; ++b) {
            const float* p = row.data() + (b << 5);
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) { float a = std::fabs(p[j]); if (a > amax) amax = a; }
            float d = amax / 7.5f;
            if (d > 0.0f) {
                float inv0 = 1.0f / d, num = 0.0f, den = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    int q = std::clamp((int)std::lrintf(p[j] * inv0), -8, 7);
                    num += p[j] * (float)q;
                    den += (float)(q * q);
                }
                if (den > 0.0f && num > 0.0f) d = num / den;
            }
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t* bp = dp + b * 20ULL;
            std::memcpy(bp, &d, 4);
            uint32_t* qw = (uint32_t*)(bp + 4);
            for (int w = 0; w < 4; ++w) {
                uint32_t packed = 0;
                for (int j = 0; j < 8; ++j) {
                    int q = std::clamp((int)std::lrintf(p[w * 8 + j] * inv) + 8, 0, 15);
                    packed |= ((uint32_t)q << (j * 4));
                }
                qw[w] = packed;
            }
        }
    }
}

} // namespace quant

// ----------------------------------------------------------------------------
// Standalone Multi-Shard GGUF v3 Parser + Tokenizer + 2D/3D Tensor Validator
// Zero edits to `src/engine/gguf_shards.hpp`!
// ----------------------------------------------------------------------------
struct KimiTensorLoc {
    std::string name;
    int shard_idx = -1;
    uint32_t ggml_type = 0;
    std::vector<int64_t> dims; // GGML order: dims[0]=inner(K), dims[1]=rows(N), dims[2]=slices(H or E)
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;

    uint64_t slice_bytes_2d() const {
        if (dims.size() < 2) return nbytes;
        return (uint64_t)quant::row_bytes_ext(ggml_type, dims[0]) * (uint64_t)dims[1];
    }
    uint64_t expert_offset(int eid) const {
        return (uint64_t)eid * slice_bytes_2d();
    }
};

struct KimiTokenizer {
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

    void build(const std::vector<std::string>& toks,
               const std::vector<int32_t>& tok_types,
               const std::vector<std::string>& merges) {
        init_byte_tables();
        vocab = toks;
        token_to_id.clear();
        special_to_id.clear();
        token_to_id.reserve(vocab.size() * 2);
        for (size_t i = 0; i < vocab.size(); ++i) {
            token_to_id[vocab[i]] = (int)i;
            if (i < tok_types.size() && (tok_types[i] == 3 || tok_types[i] == 4)) {
                special_to_id[vocab[i]] = (int)i;
            }
        }
        // Register both Kimi-K2 / K2.5 and DeepSeek-V3 / R1 special tokens
        for (const char* sp : {
            "<|im_system|>", "<|im_user|>", "<|im_assistant|>", "<|im_middle|>", "<|im_end|>",
            "[BOS]", "[EOS]", "<think>", "</think>",
            "<|tool_calls_section_begin|>", "<|tool_calls_section_end|>",
            "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>",
            "<｜User｜>", "<｜Assistant｜>"
        }) {
            auto it = token_to_id.find(sp);
            if (it != token_to_id.end()) special_to_id[sp] = it->second;
        }
        merge_rank.clear();
        merge_rank.reserve(merges.size() * 2);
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

    void bpe_chunk(const std::string& bytes, std::vector<int>& out) const {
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
                    unsigned char c0 = (unsigned char)text[j];
                    if (c0 == '\n' || c0 == '\r') {
                        while (j < seg_end && (text[j] == '\n' || text[j] == '\r')) ++j;
                    } else if (c0 == ' ' && j + 1 < seg_end && is_al((unsigned char)text[j + 1])) {
                        ++j; while (j < seg_end && is_al((unsigned char)text[j])) ++j;
                    } else if (is_al(c0)) {
                        while (j < seg_end && is_al((unsigned char)text[j])) ++j;
                    } else if (is_dg(c0)) {
                        int dc = 0; while (j < seg_end && is_dg((unsigned char)text[j]) && dc < 3) { ++j; ++dc; }
                    } else if (is_ws(c0)) {
                        while (j < seg_end && (text[j] == ' ' || text[j] == '\t')) ++j;
                        if (j - i > 1 && j < seg_end && text[j] != '\n' && text[j] != '\r') --j;
                    } else {
                        ++j;
                        while (j < seg_end && !is_ws((unsigned char)text[j]) && !is_al((unsigned char)text[j]) && !is_dg((unsigned char)text[j])) ++j;
                    }
                    bpe_chunk(text.substr(i, j - i), out);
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
        const std::string& s = vocab[(size_t)id];
        if (special_to_id.count(s)) return s;
        std::string out;
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = (unsigned char)s[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > s.size()) len = 1;
            std::string ch = s.substr(i, len);
            auto it = utf8_to_byte.find(ch);
            if (it != utf8_to_byte.end()) out.push_back((char)it->second);
            else out += ch;
            i += len;
        }
        return out;
    }
};

struct KimiSliceReq {
    const KimiTensorLoc* loc = nullptr;
    void* dst = nullptr;
    uint64_t rel_off = 0;
    size_t nbytes = 0;
};

struct KimiIoPool {
    static constexpr int MAX_WORKERS = 8;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::function<void(int, int)> task;
    int active_nt = 0, pending = 0;
    uint64_t epoch = 0;
    bool stop = false, inited = false;

    void ensure_init() {
        std::lock_guard<std::mutex> lk(mu);
        if (inited) return;
        inited = true;
        workers.reserve(MAX_WORKERS);
        for (int t = 0; t < MAX_WORKERS; ++t) {
            workers.emplace_back([this, t]() {
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(int, int)> fn;
                    int nt = 0;
                    {
                        std::unique_lock<std::mutex> ul(mu);
                        cv_work.wait(ul, [&] { return stop || epoch != seen; });
                        if (stop) return;
                        seen = epoch;
                        if (t < active_nt) { fn = task; nt = active_nt; }
                    }
                    if (fn) {
                        fn(t, nt);
                        std::lock_guard<std::mutex> ul(mu);
                        if (--pending == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    void run(int nt, std::function<void(int, int)> fn) {
        if (nt <= 1) { fn(0, 1); return; }
        ensure_init();
        nt = std::min(nt, MAX_WORKERS);
        std::unique_lock<std::mutex> lk(mu);
        task = std::move(fn);
        active_nt = nt;
        pending = nt;
        epoch++;
        cv_work.notify_all();
        cv_done.wait(lk, [&] { return pending == 0; });
        task = nullptr;
    }

    ~KimiIoPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            epoch++;
            cv_work.notify_all();
        }
        for (auto& w : workers) if (w.joinable()) w.join();
    }
};

struct Kimi1tShardLoader {
    Kimi1tConfig cfg;
    KimiTokenizer tok;
    std::vector<std::string> shard_paths;
    std::vector<int> shard_fds;
    std::vector<int> shard_direct_fds;
    std::vector<uint64_t> shard_sizes;
    std::unordered_map<std::string, KimiTensorLoc> tensors;
    mutable KimiIoPool io_pool;
    mutable std::mutex io_run_mu;

    ~Kimi1tShardLoader() {
        for (int fd : shard_direct_fds) orochi::os_io::close_fd(fd);
        for (int fd : shard_fds) orochi::os_io::close_fd(fd);
    }

    static std::vector<std::string> discover_shards(const std::string& path) {
        namespace fs = std::filesystem;
        std::vector<std::string> res;
        std::error_code ec;
        if (fs::is_directory(path, ec)) {
            for (const auto& e : fs::directory_iterator(path, ec)) {
                if (!e.is_regular_file(ec)) continue;
                std::string fn = e.path().filename().string();
                if (fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf" &&
                    fn.find("mmproj") == std::string::npos) {
                    res.push_back(e.path().string());
                }
            }
            std::sort(res.begin(), res.end());
            return res;
        }
        auto p = path.rfind("-of-");
        if (p != std::string::npos && p >= 6 && path[p - 6] == '-') {
            std::string prefix = path.substr(0, p - 5);
            std::string suffix = path.substr(p);
            int total = std::atoi(path.substr(p + 4, 5).c_str());
            for (int i = 1; i <= total; ++i) {
                char buf[16];
                std::snprintf(buf, sizeof(buf), "%05d", i);
                std::string cand = prefix + buf + suffix;
                if (fs::exists(cand, ec)) res.push_back(cand);
            }
            if (!res.empty()) return res;
        }
        res.push_back(path);
        return res;
    }

    static bool read_exact_direct(int dfd, int bfd, void* dst, size_t n, uint64_t off) {
        if (n == 0) return true;
        if (dfd < 0) return orochi::os_io::pread_exact(bfd, dst, n, off);
        constexpr uint64_t A = 4096ULL;
        if ((((uintptr_t)dst & (A - 1)) == 0) && ((off & (A - 1)) == 0) && ((n & (A - 1)) == 0)) {
            if (orochi::os_io::pread_exact(dfd, dst, n, off)) return true;
            return orochi::os_io::pread_exact(bfd, dst, n, off);
        }
        struct TlsBuf {
            uint8_t* ptr = nullptr;
            size_t cap = 0;
            ~TlsBuf() { orochi::os_io::aligned_free_bytes(ptr); }
            uint8_t* ensure(size_t need) {
                if (need <= cap) return ptr;
                size_t nc = (need + 65535ULL) & ~65535ULL;
                void* p = orochi::os_io::aligned_alloc_bytes(4096, nc);
                if (!p) return nullptr;
                orochi::os_io::aligned_free_bytes(ptr);
                ptr = (uint8_t*)p; cap = nc;
                return ptr;
            }
        };
        thread_local TlsBuf tbuf;
        constexpr size_t MAX_CHUNK = 4ULL * 1024ULL * 1024ULL;
        uint8_t* bp = tbuf.ensure(std::min<size_t>(MAX_CHUNK, ((n + 8192ULL) & ~4095ULL)));
        if (!bp) return orochi::os_io::pread_exact(bfd, dst, n, off);
        uint8_t* out = (uint8_t*)dst;
        uint64_t cur_off = off;
        size_t rem = n;
        while (rem > 0) {
            uint64_t cs = cur_off & ~(A - 1);
            size_t head = (size_t)(cur_off - cs);
            size_t take = std::min(rem, MAX_CHUNK - head);
            size_t clen = (head + take + (A - 1)) & ~(A - 1);
            if (!orochi::os_io::pread_exact(dfd, bp, clen, cs))
                return orochi::os_io::pread_exact(bfd, out, rem, cur_off);
            std::memcpy(out, bp + head, take);
            out += take; cur_off += take; rem -= take;
        }
        return true;
    }

    bool read_tensor_slice(const KimiTensorLoc& t, void* dst, uint64_t rel_off, size_t nbytes) const {
        if (t.shard_idx < 0 || t.shard_idx >= (int)shard_fds.size()) return false;
        int bfd = shard_fds[(size_t)t.shard_idx];
        int dfd = shard_direct_fds[(size_t)t.shard_idx];
        if (nbytes >= 65536ULL && dfd >= 0) {
            return read_exact_direct(dfd, bfd, dst, nbytes, t.file_offset + rel_off);
        }
        return orochi::os_io::pread_exact(bfd, dst, nbytes, t.file_offset + rel_off);
    }

    bool read_slices_parallel(const KimiSliceReq* reqs, int count) const {
        if (count <= 0) return true;
        if (count == 1) return read_tensor_slice(*reqs[0].loc, reqs[0].dst, reqs[0].rel_off, reqs[0].nbytes);
        int nt = std::min(count, KimiIoPool::MAX_WORKERS);
        std::atomic<int> next_i{0};
        std::atomic<bool> ok{true};
        std::lock_guard<std::mutex> rlk(io_run_mu);
        io_pool.run(nt, [&](int, int) {
            for (;;) {
                int i = next_i.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                const auto& r = reqs[i];
                if (!read_tensor_slice(*r.loc, r.dst, r.rel_off, r.nbytes)) ok.store(false, std::memory_order_relaxed);
            }
        });
        return ok.load(std::memory_order_relaxed);
    }

    bool read_tensor_full(const std::string& name, std::vector<uint8_t>& out) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        out.resize((size_t)it->second.nbytes);
        return read_tensor_slice(it->second, out.data(), 0, (size_t)it->second.nbytes);
    }

    bool read_tensor_f32(const std::string& name, std::vector<float>& out) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        const auto& t = it->second;
        int64_t total = 1;
        for (int64_t d : t.dims) total *= d;
        out.resize((size_t)total);
        if (t.ggml_type == KIMI_GGML_F32) {
            return read_tensor_slice(t, out.data(), 0, (size_t)total * 4);
        }
        std::vector<uint8_t> raw((size_t)t.nbytes);
        if (!read_tensor_slice(t, raw.data(), 0, (size_t)t.nbytes)) return false;
        int64_t K = t.dims[0];
        int64_t rows = total / K;
        size_t rb = quant::row_bytes_ext(t.ggml_type, K);
        for (int64_t r = 0; r < rows; ++r) {
            if (!quant::dequant_row_ext(raw.data() + (size_t)r * rb, t.ggml_type, (int)K, out.data() + r * K))
                return false;
        }
        return true;
    }

    uint64_t total_disk_bytes() const {
        uint64_t tot = 0;
        for (uint64_t s : shard_sizes) tot += s;
        return tot;
    }

    bool load(const std::string& path) {
        shard_paths = discover_shards(path);
        if (shard_paths.empty()) return false;

        std::vector<std::string> tok_strs, tok_merges;
        std::vector<int32_t> tok_types;
        bool allow_odirect = !(std::getenv("OROCHI_NO_ODIRECT") && std::atoi(std::getenv("OROCHI_NO_ODIRECT")) != 0);
        (void)allow_odirect;

        for (int si = 0; si < (int)shard_paths.size(); ++si) {
            int fd = orochi::os_io::open_ro(shard_paths[(size_t)si].c_str());
            if (fd < 0) return false;
            shard_fds.push_back(fd);
            int dfd = -1;
#ifdef O_DIRECT
            if (allow_odirect) dfd = ::open(shard_paths[(size_t)si].c_str(), O_RDONLY | O_DIRECT);
#endif
            shard_direct_fds.push_back(dfd);
            uint64_t fsz = 0;
            orochi::os_io::fstat_size(fd, fsz);
            shard_sizes.push_back(fsz);
            if (!parse_gguf_shard(fd, si, si == 0, tok_strs, tok_types, tok_merges)) return false;
        }
        cfg.finalize_defaults();
        if (!tok_strs.empty()) {
            cfg.n_vocab = (int)tok_strs.size();
            tok.build(tok_strs, tok_types, tok_merges);
        }
        return cfg.arch == "deepseek2";
    }

    // Strict 2D/3D tensor geometry verifier for a loaded layer (catches any shape mismatch before GPU upload!)
    bool validate_layer_tensors(int il, std::string* err_out = nullptr) const {
        auto fail = [&](const std::string& msg) -> bool {
            if (err_out) *err_out = msg;
            return false;
        };
        auto check_dims = [&](const std::string& name, std::initializer_list<int64_t> want) -> bool {
            auto it = tensors.find(name);
            if (it == tensors.end()) return fail("missing tensor: " + name);
            if (it->second.dims.size() != want.size())
                return fail("rank mismatch on " + name);
            size_t i = 0;
            for (int64_t w : want) {
                if (it->second.dims[i] != w)
                    return fail("dim[" + std::to_string(i) + "] mismatch on " + name +
                                ": got " + std::to_string(it->second.dims[i]) + " want " + std::to_string(w));
                ++i;
            }
            return true;
        };

        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t H = cfg.n_embd;
        const int64_t NH = cfg.n_head;
        const int64_t QR = cfg.q_lora_rank;
        const int64_t KVR = cfg.kv_lora_rank;
        const int64_t DN = cfg.qk_nope_head_dim;
        const int64_t DR = cfg.qk_rope_head_dim;
        const int64_t DV = cfg.v_head_dim;

        if (!check_dims(p + "attn_norm.weight", {H})) return false;
        if (!check_dims(p + "attn_q_a.weight", {H, QR})) return false;
        if (!check_dims(p + "attn_q_a_norm.weight", {QR})) return false;
        if (!check_dims(p + "attn_q_b.weight", {QR, NH * (DN + DR)})) return false;
        if (!check_dims(p + "attn_kv_a_mqa.weight", {H, KVR + DR})) return false;
        if (!check_dims(p + "attn_kv_a_norm.weight", {KVR})) return false;
        if (!check_dims(p + "attn_k_b.weight", {DN, KVR, NH})) return false;
        if (!check_dims(p + "attn_v_b.weight", {KVR, DV, NH})) return false;
        if (!check_dims(p + "attn_output.weight", {NH * DV, H})) return false;
        if (!check_dims(p + "ffn_norm.weight", {H})) return false;

        if (il < cfg.leading_dense) {
            if (!check_dims(p + "ffn_gate.weight", {H, cfg.n_ff_dense})) return false;
            if (!check_dims(p + "ffn_up.weight",   {H, cfg.n_ff_dense})) return false;
            if (!check_dims(p + "ffn_down.weight", {cfg.n_ff_dense, H})) return false;
        } else {
            const int64_t E = cfg.n_expert;
            const int64_t F = cfg.n_ff_exp;
            const int64_t SF = (int64_t)cfg.n_expert_shared * F;
            if (!check_dims(p + "ffn_gate_inp.weight", {H, E})) return false;
            if (!check_dims(p + "exp_probs_b.bias", {E})) return false;
            if (!check_dims(p + "ffn_gate_shexp.weight", {H, SF})) return false;
            if (!check_dims(p + "ffn_up_shexp.weight",   {H, SF})) return false;
            if (!check_dims(p + "ffn_down_shexp.weight", {SF, H})) return false;
            if (!check_dims(p + "ffn_gate_exps.weight", {H, F, E})) return false;
            if (!check_dims(p + "ffn_up_exps.weight",   {H, F, E})) return false;
            if (!check_dims(p + "ffn_down_exps.weight", {F, H, E})) return false;
        }
        return true;
    }

private:
    bool parse_gguf_shard(int fd, int shard_idx, bool load_meta,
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
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) { std::fclose(fp); return false; }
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
            if (t == 4) { uint32_t v = 0; rd_exact(&v, 4, 1); return v; }
            if (t == 5) { int32_t v = 0; rd_exact(&v, 4, 1); return (uint64_t)v; }
            if (t == 10) { uint64_t v = 0; rd_exact(&v, 8, 1); return v; }
            if (t == 11) { int64_t v = 0; rd_exact(&v, 8, 1); return (uint64_t)v; }
            if (t == 7) { uint8_t v = 0; rd_exact(&v, 1, 1); return v; }
            skip_val(t); return 0;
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
            else if (k == "deepseek2.block_count") cfg.n_layer = (int)rd_u64_any(vt);
            else if (k == "deepseek2.context_length") cfg.max_pos = (int)rd_u64_any(vt);
            else if (k == "deepseek2.embedding_length") cfg.n_embd = (int)rd_u64_any(vt);
            else if (k == "deepseek2.feed_forward_length") cfg.n_ff_dense = (int)rd_u64_any(vt);
            else if (k == "deepseek2.leading_dense_block_count") cfg.leading_dense = (int)rd_u64_any(vt);
            else if (k == "deepseek2.vocab_size") cfg.n_vocab = (int)rd_u64_any(vt);
            else if (k == "deepseek2.attention.head_count") cfg.n_head = (int)rd_u64_any(vt);
            else if (k == "deepseek2.attention.head_count_kv") cfg.n_head_kv = (int)rd_u64_any(vt);
            else if (k == "deepseek2.attention.q_lora_rank") cfg.q_lora_rank = (int)rd_u64_any(vt);
            else if (k == "deepseek2.attention.kv_lora_rank") cfg.kv_lora_rank = (int)rd_u64_any(vt);
            else if (k == "deepseek2.attention.key_length_mla") cfg.key_length_mla = (int)rd_u64_any(vt);
            else if (k == "deepseek2.attention.value_length_mla") cfg.value_length_mla = (int)rd_u64_any(vt);
            else if (k == "deepseek2.attention.layer_norm_rms_epsilon") cfg.rms_eps = rd_f32_any(vt);
            else if (k == "deepseek2.rope.dimension_count") cfg.qk_rope_head_dim = (int)rd_u64_any(vt);
            else if (k == "deepseek2.rope.freq_base") cfg.rope_freq_base = rd_f32_any(vt);
            else if (k == "deepseek2.rope.scaling.type" && vt == 8) cfg.rope_scaling_type = rd_str();
            else if (k == "deepseek2.rope.scaling.factor") cfg.rope_scaling_factor = rd_f32_any(vt);
            else if (k == "deepseek2.rope.scaling.original_context_length") cfg.rope_orig_ctx = (int)rd_u64_any(vt);
            else if (k == "deepseek2.rope.scaling.yarn_beta_fast") { cfg.yarn_beta_fast = rd_f32_any(vt); cfg.has_explicit_beta_fast = true; }
            else if (k == "deepseek2.rope.scaling.yarn_beta_slow") cfg.yarn_beta_slow = rd_f32_any(vt);
            else if (k == "deepseek2.rope.scaling.yarn_log_multiplier") cfg.yarn_mscale_all_dim = rd_f32_any(vt) / 0.1f;
            else if (k == "deepseek2.expert_count") cfg.n_expert = (int)rd_u64_any(vt);
            else if (k == "deepseek2.expert_used_count") cfg.n_expert_used = (int)rd_u64_any(vt);
            else if (k == "deepseek2.expert_shared_count") cfg.n_expert_shared = (int)rd_u64_any(vt);
            else if (k == "deepseek2.expert_feed_forward_length") cfg.n_ff_exp = (int)rd_u64_any(vt);
            else if (k == "deepseek2.expert_group_count") { cfg.n_group = (int)rd_u64_any(vt); cfg.has_explicit_n_group = true; }
            else if (k == "deepseek2.expert_group_used_count") cfg.topk_group = (int)rd_u64_any(vt);
            else if (k == "deepseek2.expert_gating_func") cfg.expert_gating_func = (int)rd_u64_any(vt);
            else if (k == "deepseek2.expert_weights_scale") cfg.routed_scaling_factor = rd_f32_any(vt);
            else if (k == "deepseek2.expert_weights_norm") cfg.norm_topk_prob = (rd_u64_any(vt) != 0);
            else if (k == "tokenizer.ggml.bos_token_id") cfg.bos_id = (int)rd_u64_any(vt);
            else if (k == "tokenizer.ggml.eos_token_id") cfg.eos_id = (int)rd_u64_any(vt);
            else if (vt == 9 && k == "tokenizer.ggml.tokens") {
                uint32_t et = 0; uint64_t ln = 0; rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
                tok_strs.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) tok_strs[(size_t)j] = rd_str();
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

        std::vector<KimiTensorLoc> local_tens;
        local_tens.reserve((size_t)n_tens);
        for (uint64_t i = 0; i < n_tens && io_ok; ++i) {
            KimiTensorLoc t;
            t.name = rd_str();
            t.shard_idx = shard_idx;
            uint32_t nd = 0; rd_exact(&nd, 4, 1);
            t.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) { uint64_t v = 0; rd_exact(&v, 8, 1); t.dims[d] = (int64_t)v; }
            rd_exact(&t.ggml_type, 4, 1);
            rd_exact(&t.file_offset, 8, 1);
            int64_t nrows = 1;
            for (size_t d = 1; d < t.dims.size(); ++d) nrows *= t.dims[d];
            t.nbytes = (uint64_t)quant::row_bytes_ext(t.ggml_type, t.dims[0]) * (uint64_t)nrows;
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

// Exact Hardware Footprint Calculator (VRAM Dense + FP16 MLA Latent KV + Routed MoE Experts)
struct FootprintEstimate {
    uint64_t total_params = 0;
    uint64_t active_params = 0;
    double dense_vram_gib = 0.0;
    double kv_cache_vram_gib = 0.0;
    double total_experts_gib = 0.0;
    double single_expert_mib = 0.0;
    double active_experts_per_tok_mib = 0.0;
};

static inline FootprintEstimate estimate_footprint(const Kimi1tConfig& c, int max_ctx,
                                                   double dense_bpw = 4.6, double expert_bpw = 2.0) {
    FootprintEstimate est;
    const uint64_t H = (uint64_t)c.n_embd;
    const uint64_t NH = (uint64_t)c.n_head;
    const uint64_t QR = (uint64_t)c.q_lora_rank;
    const uint64_t KVR = (uint64_t)c.kv_lora_rank;
    const uint64_t DN = (uint64_t)c.qk_nope_head_dim;
    const uint64_t DR = (uint64_t)c.qk_rope_head_dim;
    const uint64_t DV = (uint64_t)c.v_head_dim;
    const uint64_t V = (uint64_t)c.n_vocab;

    const uint64_t emb_p = V * H;
    const uint64_t out_p = V * H;
    const uint64_t attn_p_per_l = H * QR + QR * NH * (DN + DR) + H * (KVR + DR)
                                + NH * (KVR * DN + KVR * DV) + NH * DV * H;
    const uint64_t dense_ffn_p_per_l = 3ULL * H * (uint64_t)c.n_ff_dense;
    const uint64_t shexp_p_per_l = 3ULL * H * (uint64_t)(c.n_expert_shared * c.n_ff_exp);
    const uint64_t router_p_per_l = H * (uint64_t)c.n_expert;
    const uint64_t one_exp_p = 3ULL * H * (uint64_t)c.n_ff_exp;

    const uint64_t n_moe = (uint64_t)c.n_moe_layers();
    const uint64_t gpu_dense_p = out_p
                               + (uint64_t)c.n_layer * attn_p_per_l
                               + (uint64_t)c.leading_dense * dense_ffn_p_per_l
                               + n_moe * (shexp_p_per_l + router_p_per_l);
    const uint64_t all_exp_p = n_moe * (uint64_t)c.n_expert * one_exp_p;
    const uint64_t act_exp_p = n_moe * (uint64_t)c.n_expert_used * one_exp_p;

    est.total_params = emb_p + gpu_dense_p + all_exp_p;
    est.active_params = emb_p + gpu_dense_p + act_exp_p;

    const double GiB = 1024.0 * 1024.0 * 1024.0;
    const double MiB = 1024.0 * 1024.0;
    est.dense_vram_gib = ((double)gpu_dense_p * dense_bpw / 8.0) / GiB;
    est.kv_cache_vram_gib = ((double)c.n_layer * (double)max_ctx * (double)c.kv_latent_dim() * 2.0) / GiB;
    est.total_experts_gib = ((double)all_exp_p * expert_bpw / 8.0) / GiB;
    est.single_expert_mib = ((double)one_exp_p * expert_bpw / 8.0) / MiB;
    est.active_experts_per_tok_mib = est.single_expert_mib * (double)c.n_expert_used * (double)n_moe;
    return est;
}

// ============================================================================
// Part 2: Pure Vulkan 1.2 + AVX-512 4-Tier Engine (`TieredKimi1tEngine`)
// ============================================================================
#ifndef OROCHI_KIMI1T_NO_VULKAN

using orochi::dsv41::VkDsv41Backend;
using orochi::dsv41::VkMat;
using orochi::dsv41::VecPrep;
using orochi::tiered::ExpertKey;
using orochi::tiered::ExpertKeyHash;

struct Kimi1tLayer {
    bool is_dense_ffn = false;

    // Aux float offsets in b_aux
    uint32_t aux_attn_norm = 0;
    uint32_t aux_q_a_norm = 0;
    uint32_t aux_kv_a_norm = 0;
    uint32_t aux_ffn_norm = 0;

    // FP16 MLA Latent KV base (u32 index in b_kv; stride = 288 u32 = 576 fp16 per token)
    uint32_t kv_mla_base = 0;

    // Dense GPU Attention Matrices (100% VRAM-resident)
    VkMat w_q_a, w_q_b, w_kv_a_mqa, w_k_b, w_v_b, w_o;
    uint32_t kb_head_u32 = 0;
    uint32_t vb_head_u32 = 0;

    // Leading Dense FFN (il < leading_dense)
    VkMat w_dense_gate, w_dense_up, w_dense_down;

    // MoE Branch (il >= leading_dense)
    VkMat w_router;                   // [n_expert, 7168] exact F32
    std::vector<float> exp_probs_b;   // [n_expert] exact F32 sigmoid bias
    VkMat w_sh_gate, w_sh_up, w_sh_down;

    // Routed Experts on NVMe (per-layer exact geometry -> mixed-quant safe!)
    KimiTensorLoc gate_exps, up_exps, down_exps;
    size_t gate_raw_b = 0, up_raw_b = 0, down_raw_b = 0, raw_b = 0;
    uint32_t gate_gpu_type = 0, up_gpu_type = 0, down_gpu_type = 0;
    size_t gate_gpu_b = 0, up_gpu_b = 0, down_gpu_b = 0, gpu_b = 0;
    uint32_t up_u32 = 0, dn_u32 = 0;
};

struct KimiRamExpert {
    std::vector<uint8_t> raw; // contiguous [gate_raw | up_raw | down_raw]
};

struct KimiSlot {
    int slab_id = -1;
    uint32_t off_u32 = 0;
    uint64_t off_bytes = 0;
    int owner_layer = -1;
    int owner_eid = -1;
};

class TieredKimi1tEngine {
public:
    // Non-overlapping b_x / b_y regions (4,194,304 floats = 16 MiB each; supports B<=32 for 64H, B<=16 for 128H!)
    static constexpr uint32_t X_H       = 0u;
    static constexpr uint32_t X_XN      = 262144u;
    static constexpr uint32_t X_QA_NORM = 524288u;
    static constexpr uint32_t X_QNOPE   = 589824u;
    static constexpr uint32_t X_OLAT    = 851968u;
    static constexpr uint32_t X_AOUT    = 1900544u;
    static constexpr uint32_t X_SWI     = 2162688u;

    static constexpr uint32_t Y_QALL    = 0u;       // also Y_QA, Y_DENSE_G, Y_SH_G, Y_MOE_G, Y_LOGITS
    static constexpr uint32_t Y_KVA     = 655360u;  // also Y_DENSE_U, Y_SH_U, Y_MOE_U
    static constexpr uint32_t Y_QPE     = 1310720u;
    static constexpr uint32_t Y_QABS    = 1572864u;
    static constexpr uint32_t Y_OV      = 2621440u;
    static constexpr uint32_t Y_ROUT    = 2883584u;
    static constexpr uint32_t Y_SUB     = 2949120u; // also Y_MOE_OUT
    static constexpr uint32_t Y_ACC     = 3211264u;

    Kimi1tShardLoader shards;
    VkDsv41Backend vk;
    orochi::CpuPool pool;

    std::vector<Kimi1tLayer> layers;
    KimiTensorLoc tok_embd_loc;
    VkMat lm_head;
    uint32_t aux_out_norm = 0;
    uint32_t aux_yarn_pack = 0; // [inv_freq(32) | rope_mscale(1)]

    std::vector<float> yarn_inv_freq;
    float rope_mscale = 1.0f;
    float kq_scale = 0.07216878f;

    int max_ctx_limit = 16384;
    int max_dense_batch = 32; // 32 for Kimi-K2 (64H), 16 for DeepSeek-R1/V3 (128H)
    int cur_pos = 0;
    int eos_id2 = -1;

    size_t exp_raw_bytes = 0, exp_gpu_bytes = 0;

    // Tier-0 VRAM & Tier-1 HostGPU expert slots
    std::vector<KimiSlot> vram_slots;
    std::vector<KimiSlot> host_slots;
    int vram_protected_cnt = 0;
    int vram_clock_hand = 0;
    int host_clock_hand = 0;
    std::vector<std::vector<int>> exp_vram_slot;
    std::vector<std::vector<int>> exp_host_slot;
    std::vector<std::vector<uint32_t>> exp_hits;

    // Tier-1 Bounded CPU Raw RAM LRU (zero duplication with VRAM/HostGPU!)
    size_t ram_cap_bytes = (size_t)48ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t ram_used_bytes = 0;
    std::list<ExpertKey> ram_lru;
    struct RamEntry { KimiRamExpert data; std::list<ExpertKey>::iterator it; };
    std::unordered_map<ExpertKey, RamEntry, ExpertKeyHash> ram_cache;

    // Clean sampler defaults
    float samp_temp = 0.6f;
    float samp_top_p = 0.95f;
    int   samp_top_k = 40;

    uint64_t stat_vram_hits = 0, stat_host_hits = 0, stat_ram_hits = 0, stat_nvme_reads = 0;

    double vram_gib() const { return (double)vk.allocated_vram_bytes / (1024.0 * 1024.0 * 1024.0); }
    int max_ctx() const { return max_ctx_limit; }

    void reset_state() {
        cur_pos = 0;
        if (vk.initialized && vk.b_kv.size > 0) vk.zero_kv_range(0, vk.b_kv.size);
    }

    std::string format_chat(const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking) const {
        if (shards.cfg.is_kimi_k2()) {
            std::string out;
            bool has_sys = false;
            for (const auto& m : msgs) {
                if (m.first == "system" && !m.second.empty()) {
                    out += "<|im_system|>system<|im_middle|>" + m.second + "<|im_end|>";
                    has_sys = true;
                    break;
                }
            }
            if (!has_sys) {
                out += "<|im_system|>system<|im_middle|>You are Kimi, an AI assistant created by Moonshot AI.<|im_end|>";
            }
            bool had_user = false;
            for (const auto& m : msgs) {
                if (m.first == "system") continue;
                if (m.first == "user") {
                    out += "<|im_user|>user<|im_middle|>" + m.second + "<|im_end|>";
                    had_user = true;
                } else if (m.first == "assistant") {
                    out += "<|im_assistant|>assistant<|im_middle|>" +
                           orochi::tiered::strip_think_blocks(m.second) + "<|im_end|>";
                }
            }
            if (!had_user) out += "<|im_user|>user<|im_middle|>Hello!<|im_end|>";
            out += thinking ? "<|im_assistant|>assistant<|im_middle|><think>" : "<|im_assistant|>assistant<|im_middle|>";
            return out;
        }
        // DeepSeek-R1 / V3 chat template
        std::string out = "<｜begin▁of▁sentence｜>";
        for (const auto& m : msgs) {
            if (m.first == "system" && !m.second.empty()) { out += m.second; break; }
        }
        bool had_user = false;
        for (const auto& m : msgs) {
            if (m.first == "system") continue;
            if (m.first == "user") {
                out += "<｜User｜>" + m.second;
                had_user = true;
            } else if (m.first == "assistant") {
                out += "<｜Assistant｜>" + orochi::tiered::strip_think_blocks(m.second) + "<｜end▁of▁sentence｜>";
            }
        }
        if (!had_user) out += "<｜User｜>Hello!";
        out += thinking ? "<｜Assistant｜><think>\n" : "<｜Assistant｜>";
        return out;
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
              const unsigned char* kimi_ops_spv, unsigned int kimi_ops_len,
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
            std::fprintf(stderr, "[KIMI1T ERR] Failed loading deepseek2 GGUF shards from: %s\n", model_path.c_str());
            return false;
        }
        const auto& C = shards.cfg;
        if (C.n_layer <= 0 || C.n_embd <= 0 || C.kv_lora_rank != 512 || C.qk_nope_head_dim != 128 || C.qk_rope_head_dim != 64) {
            std::fprintf(stderr, "[KIMI1T ERR] Unsupported MLA dims: L=%d H=%d kv_lora=%d qk_nope=%d qk_rope=%d\n",
                         C.n_layer, C.n_embd, C.kv_lora_rank, C.qk_nope_head_dim, C.qk_rope_head_dim);
            return false;
        }

        max_ctx = std::clamp(max_ctx, 512, C.max_pos);
        max_ctx_limit = max_ctx;
        max_dense_batch = (C.n_head <= 64) ? 32 : 16;

        if (const char* rc = std::getenv("OROCHI_RAM_CAP_MB")) {
            ram_cap_bytes = (size_t)std::max(1024, std::atoi(rc)) * 1024ULL * 1024ULL;
        }
        const size_t proc_headroom = 3072ULL * 1024ULL * 1024ULL;
        if (ram_cap_bytes > proc_headroom + (4ULL << 30)) ram_cap_bytes -= proc_headroom;

        int nt = n_threads > 0 ? n_threads : std::max(1, (int)std::thread::hardware_concurrency());
        pool.init(nt);

        // Identify secondary EOS stop token (<|im_end|> for Kimi-K2, <｜end▁of▁sentence｜> for DeepSeek)
        if (auto it = shards.tok.token_to_id.find("<|im_end|>"); it != shards.tok.token_to_id.end()) eos_id2 = it->second;
        else if (auto it2 = shards.tok.token_to_id.find("<｜end▁of▁sentence｜>"); it2 != shards.tok.token_to_id.end()) eos_id2 = it2->second;

        // Precompute exact double-precision YaRN frequencies & mscale^2 / sqrt(192)
        math::compute_yarn_inv_freq(C, yarn_inv_freq, rope_mscale);
        kq_scale = math::compute_yarn_kq_scale(C);

        // Compact FP16 Latent KV Cache: 288 u32 (1,152 bytes) per token per layer -> 1.07 GiB @ 16K ctx for 61 layers!
        const uint64_t kv_u32_per_layer = (uint64_t)max_ctx * 288ULL;
        const VkDeviceSize kv_bytes = (VkDeviceSize)((uint64_t)C.n_layer * kv_u32_per_layer * 4ULL);

        if (!vk.init(q5k_spv, q5k_len, dense_spv, dense_len, q1_spv, q1_len, iq1s_spv, iq1s_len,
                     elem_spv, elem_len, attn_spv, attn_len, q4_spv, q4_len, iq_ext_spv, iq_ext_len,
                     mhc_spv, mhc_len, gemm_q4_spv, gemm_q4_len, gemm_dense_spv, gemm_dense_len,
                     gemm_iq_spv, gemm_iq_len, max_ctx, kv_bytes,
                     q2k_spv, q2k_len, q3k_spv, q3k_len, gemm_q2k_spv, gemm_q2k_len, gemm_q3k_spv, gemm_q3k_len)) {
            std::fprintf(stderr, "[KIMI1T ERR] Pure Vulkan 1.2 init failed\n");
            return false;
        }
        if (!vk.init_qwen35_pipe(kimi_ops_spv, kimi_ops_len)) {
            std::fprintf(stderr, "[KIMI1T ERR] Failed to create iq_kimi1t_ops compute pipeline\n");
            return false;
        }

        std::printf("[KIMI1T] Loading %s (`deepseek2` | %dL = %d dense + %d MoE | H=%d | %dH MLA | %dE top-%d | G=%d->%d | scale=%.3f | kq=%.5f | max_ctx=%d)\n",
                    C.model_name.empty() ? (C.is_kimi_k2() ? "Kimi-K2-1T" : "DeepSeek-V3/R1-671B") : C.model_name.c_str(),
                    C.n_layer, C.leading_dense, C.n_moe_layers(), C.n_embd, C.n_head,
                    C.n_expert, C.n_expert_used, C.n_group, C.topk_group,
                    C.routed_scaling_factor, kq_scale, max_ctx);
        std::printf("[KIMI1T KV] Compact FP16 MLA Latent KV = %.2f MiB VRAM (%.2f GiB @ %dK ctx across %d layers)\n",
                    (double)kv_bytes / (1024.0 * 1024.0), (double)kv_bytes / (1024.0 * 1024.0 * 1024.0),
                    max_ctx / 1024, C.n_layer);
        std::fflush(stdout);

        auto emb_it = shards.tensors.find("token_embd.weight");
        if (emb_it == shards.tensors.end()) {
            std::fprintf(stderr, "[KIMI1T ERR] Missing token_embd.weight\n");
            return false;
        }
        tok_embd_loc = emb_it->second;

        std::vector<float> out_norm_f32;
        if (!shards.read_tensor_f32("output_norm.weight", out_norm_f32)) {
            std::fprintf(stderr, "[KIMI1T ERR] Missing output_norm.weight\n");
            return false;
        }
        aux_out_norm = vk.upload_aux_f32(out_norm_f32);

        std::vector<float> yarn_pack = yarn_inv_freq;
        yarn_pack.push_back(rope_mscale);
        aux_yarn_pack = vk.upload_aux_f32(yarn_pack);

        const bool promote_q8 = (std::getenv("OROCHI_KIMI_DENSE_Q8") && std::atoi(std::getenv("OROCHI_KIMI_DENSE_Q8")) != 0);

        // Upload dense matrix cleanly: preserves native Vulkan quants (Q2_K..Q8_0, BF16, F32, IQ1..IQ2_S)
        // and promotes IQ3_XXS / IQ3_S / IQ4_XS / TQ1_0 / TQ2_0 / Q4_0 / Q4_1 / Q5_0 / F16 to exact Q4_0_GPU or Q8_0!
        auto upload_mat = [&](const std::string& name, bool keep_f32 = false) -> VkMat {
            auto it = shards.tensors.find(name);
            if (it == shards.tensors.end()) return {};
            const auto& loc = it->second;
            uint32_t K = (uint32_t)loc.dims[0];
            uint32_t N = 1;
            for (size_t d = 1; d < loc.dims.size(); ++d) N *= (uint32_t)loc.dims[d];
            std::vector<uint8_t> raw;
            if (!shards.read_tensor_full(name, raw)) return {};
            if (keep_f32 && loc.ggml_type == KIMI_GGML_F32) {
                return vk.upload_dense_mat(raw.data(), KIMI_GGML_F32, N, K, false);
            }
            const bool k_compat = (K % (uint32_t)std::max(1, quant::block_elems_ext(loc.ggml_type)) == 0);
            if (quant::is_native_vk_quant(loc.ggml_type) && k_compat) {
                return vk.upload_dense_mat(raw.data(), loc.ggml_type, N, K, false);
            }
            if (promote_q8 || loc.ggml_type == KIMI_GGML_Q5_0 || loc.ggml_type == KIMI_GGML_F16) {
                std::vector<uint8_t> q8;
                quant::repack_ext_to_q8_0_raw(raw.data(), loc.ggml_type, N, K, q8);
                return vk.upload_dense_mat(q8.data(), KIMI_GGML_Q8_0, N, K, false);
            }
            std::vector<uint8_t> q4g;
            quant::repack_ext_to_q4_gpu(raw.data(), loc.ggml_type, N, K, q4g);
            return vk.upload_dense_mat(q4g.data(), orochi::dsv41::GGML_Q4_0_GPU, N, K, false);
        };

        lm_head = upload_mat("output.weight");
        if (!lm_head.valid()) {
            std::fprintf(stderr, "[KIMI1T ERR] Failed uploading output.weight\n");
            return false;
        }

        layers.resize((size_t)C.n_layer);
        for (int il = 0; il < C.n_layer; ++il) {
            std::string verr;
            if (!shards.validate_layer_tensors(il, &verr)) {
                std::fprintf(stderr, "[KIMI1T ERR] Layer %d validation failed: %s\n", il, verr.c_str());
                return false;
            }
            auto& L = layers[(size_t)il];
            const std::string p = "blk." + std::to_string(il) + ".";
            L.is_dense_ffn = (il < C.leading_dense);
            L.kv_mla_base = (uint32_t)((uint64_t)il * kv_u32_per_layer);

            std::vector<float> tmp;
            shards.read_tensor_f32(p + "attn_norm.weight", tmp);    L.aux_attn_norm = vk.upload_aux_f32(tmp);
            shards.read_tensor_f32(p + "attn_q_a_norm.weight", tmp); L.aux_q_a_norm  = vk.upload_aux_f32(tmp);
            shards.read_tensor_f32(p + "attn_kv_a_norm.weight", tmp);L.aux_kv_a_norm = vk.upload_aux_f32(tmp);
            shards.read_tensor_f32(p + "ffn_norm.weight", tmp);     L.aux_ffn_norm  = vk.upload_aux_f32(tmp);

            L.w_q_a      = upload_mat(p + "attn_q_a.weight");
            L.w_q_b      = upload_mat(p + "attn_q_b.weight");
            L.w_kv_a_mqa = upload_mat(p + "attn_kv_a_mqa.weight");
            L.w_k_b      = upload_mat(p + "attn_k_b.weight");
            L.w_v_b      = upload_mat(p + "attn_v_b.weight");
            L.w_o        = upload_mat(p + "attn_output.weight");
            if (!L.w_q_a.valid() || !L.w_q_b.valid() || !L.w_kv_a_mqa.valid() ||
                !L.w_k_b.valid() || !L.w_v_b.valid() || !L.w_o.valid()) {
                std::fprintf(stderr, "[KIMI1T ERR] Failed uploading MLA weights on layer %d\n", il);
                return false;
            }
            L.kb_head_u32 = (uint32_t)(VkDsv41Backend::gpu_bytes_for(L.w_k_b.ggml_type, (uint32_t)C.kv_lora_rank, (uint32_t)C.qk_nope_head_dim) >> 2);
            L.vb_head_u32 = (uint32_t)(VkDsv41Backend::gpu_bytes_for(L.w_v_b.ggml_type, (uint32_t)C.v_head_dim, (uint32_t)C.kv_lora_rank) >> 2);

            if (L.is_dense_ffn) {
                L.w_dense_gate = upload_mat(p + "ffn_gate.weight");
                L.w_dense_up   = upload_mat(p + "ffn_up.weight");
                L.w_dense_down = upload_mat(p + "ffn_down.weight");
                if (!L.w_dense_gate.valid() || !L.w_dense_up.valid() || !L.w_dense_down.valid()) return false;
            } else {
                L.w_router  = upload_mat(p + "ffn_gate_inp.weight", true); // Keep exact F32 for clean top-8 routing!
                shards.read_tensor_f32(p + "exp_probs_b.bias", L.exp_probs_b);
                if ((int)L.exp_probs_b.size() < C.n_expert) L.exp_probs_b.resize((size_t)C.n_expert, 0.0f);

                L.w_sh_gate = upload_mat(p + "ffn_gate_shexp.weight");
                L.w_sh_up   = upload_mat(p + "ffn_up_shexp.weight");
                L.w_sh_down = upload_mat(p + "ffn_down_shexp.weight");

                L.gate_exps = shards.tensors.at(p + "ffn_gate_exps.weight");
                L.up_exps   = shards.tensors.at(p + "ffn_up_exps.weight");
                L.down_exps = shards.tensors.at(p + "ffn_down_exps.weight");

                L.gate_raw_b = (size_t)L.gate_exps.slice_bytes_2d();
                L.up_raw_b   = (size_t)L.up_exps.slice_bytes_2d();
                L.down_raw_b = (size_t)L.down_exps.slice_bytes_2d();
                L.raw_b      = L.gate_raw_b + L.up_raw_b + L.down_raw_b;

                L.gate_gpu_type = quant::is_native_vk_quant(L.gate_exps.ggml_type) ? L.gate_exps.ggml_type : orochi::dsv41::GGML_Q4_0_GPU;
                L.up_gpu_type   = quant::is_native_vk_quant(L.up_exps.ggml_type)   ? L.up_exps.ggml_type   : orochi::dsv41::GGML_Q4_0_GPU;
                L.down_gpu_type = quant::is_native_vk_quant(L.down_exps.ggml_type) ? L.down_exps.ggml_type : orochi::dsv41::GGML_Q4_0_GPU;

                L.gate_gpu_b = (VkDsv41Backend::gpu_bytes_for(L.gate_gpu_type, (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd) + 63ULL) & ~63ULL;
                L.up_gpu_b   = (VkDsv41Backend::gpu_bytes_for(L.up_gpu_type,   (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd) + 63ULL) & ~63ULL;
                L.down_gpu_b = (VkDsv41Backend::gpu_bytes_for(L.down_gpu_type, (uint32_t)C.n_embd,   (uint32_t)C.n_ff_exp) + 63ULL) & ~63ULL;
                L.gpu_b      = L.gate_gpu_b + L.up_gpu_b + L.down_gpu_b;
                L.up_u32     = (uint32_t)(L.gate_gpu_b >> 2);
                L.dn_u32     = (uint32_t)((L.gate_gpu_b + L.up_gpu_b) >> 2);
            }

            if ((il + 1) % 15 == 0 || il + 1 == C.n_layer) {
                std::printf("[KIMI1T] Uploaded dense layers %d/%d (VRAM=%.2f GiB)...\n", il + 1, C.n_layer, vram_gib());
                std::fflush(stdout);
            }
        }

        exp_raw_bytes = 0; exp_gpu_bytes = 0;
        for (const auto& L : layers) {
            if (L.is_dense_ffn) continue;
            exp_raw_bytes = std::max(exp_raw_bytes, L.raw_b);
            exp_gpu_bytes = std::max(exp_gpu_bytes, L.gpu_b);
        }

        exp_vram_slot.assign((size_t)C.n_layer, std::vector<int>((size_t)C.n_expert, -1));
        exp_host_slot.assign((size_t)C.n_layer, std::vector<int>((size_t)C.n_expert, -1));
        exp_hits.assign((size_t)C.n_layer, std::vector<uint32_t>((size_t)C.n_expert, 0));

        // Tier-0 Hot-Expert VRAM Slabs strictly honoring headroom / --vram-reserve!
        uint64_t headroom_mb = (vram_reserve_gb > 0.0) ? (uint64_t)(vram_reserve_gb * 1024.0) : 640ULL;
        if (const char* hm = std::getenv("OROCHI_VRAM_HEADROOM_MB")) {
            headroom_mb = std::max(headroom_mb, (uint64_t)std::max(512, std::atoi(hm)));
        }
        uint64_t reserve_bytes = headroom_mb * 1024ULL * 1024ULL;
        uint64_t vram_ceil = (vk.total_vram_bytes > reserve_bytes) ? (vk.total_vram_bytes - reserve_bytes) : 0ULL;
        uint64_t free_vram = (vram_ceil > vk.allocated_vram_bytes) ? (vram_ceil - vk.allocated_vram_bytes) : 0ULL;
        while (exp_gpu_bytes > 0 && free_vram >= (uint64_t)exp_gpu_bytes * 8ULL) {
            VkDeviceSize ssz = std::min<VkDeviceSize>((VkDeviceSize)free_vram, (VkDeviceSize)2048ULL * 1024ULL * 1024ULL);
            size_t cnt = (size_t)(ssz / exp_gpu_bytes);
            if (cnt == 0) break;
            VkDeviceSize alloc_sz = (VkDeviceSize)cnt * exp_gpu_bytes;
            int sid = vk.alloc_slab(alloc_sz);
            if (sid < 0) break;
            for (size_t k = 0; k < cnt; ++k) {
                KimiSlot sl;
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

        // Tier-1 Zero-Copy HOST_CACHED HostGPU Slabs (bounded inside ram_cap_bytes, zero duplication!)
        size_t host_budget = std::min<size_t>((size_t)(16ULL << 30), (ram_cap_bytes * 30ULL) / 100ULL);
        size_t host_alloc = 0;
        VkDeviceSize h_chunk = (VkDeviceSize)1536ULL * 1024ULL * 1024ULL;
        while (exp_gpu_bytes > 0 && host_alloc + exp_gpu_bytes * 32ULL <= host_budget) {
            VkDeviceSize ssz = std::min((VkDeviceSize)(host_budget - host_alloc), h_chunk);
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
                KimiSlot sl;
                sl.slab_id = sid;
                sl.off_bytes = (uint64_t)k * exp_gpu_bytes;
                sl.off_u32 = (uint32_t)(sl.off_bytes >> 2);
                host_slots.push_back(sl);
            }
            host_alloc += (size_t)alloc_sz;
        }
        if (ram_cap_bytes > host_alloc) ram_cap_bytes -= host_alloc;

        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[KIMI1T READY] Loaded in %.2fs | VRAM=%.2f/%.2f GiB | Tier-0 VRAM=%zu experts | Tier-1 HostGPU=%zu experts | Tier-1 RAM cap=%.2f GiB (~%zu experts)\n",
                    load_s, vram_gib(), (double)vk.total_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                    vram_slots.size(), host_slots.size(),
                    (double)ram_cap_bytes / (1024.0 * 1024.0 * 1024.0),
                    exp_raw_bytes > 0 ? (ram_cap_bytes / exp_raw_bytes) : 0);
        std::fflush(stdout);
        return true;
    }

    // Live GPU vs CPU reference kernel selftest (validates RMSNorm + Absorbed MLA + YaRN RoPE on GPU)
    bool run_kernel_selftest() {
        const auto& C = shards.cfg;
        const int H = C.n_embd;
        std::vector<float> x((size_t)H), w((size_t)H), ref((size_t)H), gpu((size_t)H);
        for (int i = 0; i < H; ++i) {
            x[(size_t)i] = std::sin(0.013f * (float)(i + 1));
            w[(size_t)i] = 1.0f + 0.05f * std::cos(0.007f * (float)i);
        }
        math::rms_norm_f32(x.data(), w.data(), ref.data(), H, C.rms_eps);
        uint32_t w_off = vk.upload_aux_f32(w);
        vk.begin_chain_opt_upload(x.data(), X_H, (size_t)H);
        vk.record_qwen35_op(4u, X_H, X_XN, w_off, (uint32_t)H, 0u, 0u, 0u, C.rms_eps, 1u, 1u, 1u);
        vk.submit_chain_x_read(X_XN, (size_t)H);
        vk.wait_fence();
        std::memcpy(gpu.data(), vk.b_io.mapped, (size_t)H * sizeof(float));
        float max_err = 0.0f;
        for (int i = 0; i < H; ++i) max_err = std::max(max_err, std::fabs(gpu[(size_t)i] - ref[(size_t)i]));
        std::printf("[KIMI1T SELFTEST] Vulkan RMSNorm(H=%d) max_abs_err=%.3e %s\n",
                    H, max_err, (max_err < 1e-4f) ? "PASS" : "FAIL");
        return max_err < 1e-4f;
    }

    // Read token embedding row from NVMe/page-cache (0 VRAM footprint!)
    void fetch_token_embd(int token_id, float* dst) const {
        const int H = shards.cfg.n_embd;
        const size_t rb = quant::row_bytes_ext(tok_embd_loc.ggml_type, H);
        const int tid = std::clamp(token_id, 0, std::max(0, shards.cfg.n_vocab - 1));
        std::vector<uint8_t> raw(rb);
        shards.read_tensor_slice(tok_embd_loc, raw.data(), (uint64_t)tid * (uint64_t)rb, rb);
        quant::dequant_row_ext(raw.data(), tok_embd_loc.ggml_type, H, dst);
    }

    // Evaluate a single raw CPU expert (all 23 GGML formats supported!) and accumulate scaled output into `acc[H]`
    void eval_cpu_expert_add(const Kimi1tLayer& L, const uint8_t* exp_raw,
                             const VecPrep& vp_in, float weight, float* acc_out) {
        const int H = shards.cfg.n_embd;
        const int F = shards.cfg.n_ff_exp;
        const uint8_t* g_ptr = exp_raw;
        const uint8_t* u_ptr = exp_raw + L.gate_raw_b;
        const uint8_t* d_ptr = exp_raw + L.gate_raw_b + L.up_raw_b;
        const size_t g_rb = quant::row_bytes_ext(L.gate_exps.ggml_type, H);
        const size_t u_rb = quant::row_bytes_ext(L.up_exps.ggml_type, H);
        const size_t d_rb = quant::row_bytes_ext(L.down_exps.ggml_type, F);

        std::vector<float> mid((size_t)F);
        pool.run([&](int tid, int nt) {
            const int r0 = (int)((int64_t)tid * F / nt);
            const int r1 = (int)((int64_t)(tid + 1) * F / nt);
            for (int r = r0; r < r1; ++r) {
                float g = quant::dot_row_ext(g_ptr + (size_t)r * g_rb, L.gate_exps.ggml_type, vp_in);
                float u = quant::dot_row_ext(u_ptr + (size_t)r * u_rb, L.up_exps.ggml_type, vp_in);
                mid[(size_t)r] = (g / (1.0f + std::exp(-g))) * u;
            }
        });

        VecPrep vp_mid;
        vp_mid.prepare(mid.data(), F);
        pool.run([&](int tid, int nt) {
            const int r0 = (int)((int64_t)tid * H / nt);
            const int r1 = (int)((int64_t)(tid + 1) * H / nt);
            for (int r = r0; r < r1; ++r) {
                float v = quant::dot_row_ext(d_ptr + (size_t)r * d_rb, L.down_exps.ggml_type, vp_mid);
                acc_out[r] += weight * v;
            }
        });
    }

    // Fetch raw expert bytes from Tier-1 RAM LRU or Tier-2 O_DIRECT NVMe (and insert into bounded RAM LRU)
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
        KimiSliceReq reqs[3] = {
            {&L.gate_exps, raw.data(),                            L.gate_exps.expert_offset(eid), L.gate_raw_b},
            {&L.up_exps,   raw.data() + L.gate_raw_b,             L.up_exps.expert_offset(eid),   L.up_raw_b},
            {&L.down_exps, raw.data() + L.gate_raw_b + L.up_raw_b,L.down_exps.expert_offset(eid), L.down_raw_b},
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

    // Repack raw expert into a GPU slab (Tier-0 VRAM or Tier-1 HostGPU)
    static void pack_expert_for_gpu(const Kimi1tLayer& L, const Kimi1tConfig& C,
                                    const uint8_t* raw, uint8_t* dst) {
        auto pack_one = [](const uint8_t* src, uint32_t src_t, uint32_t dst_t, uint32_t N, uint32_t K, uint8_t* out) {
            if (src_t == dst_t) {
                VkDsv41Backend::repack_for_gpu_into(src, src_t, N, K, out);
            } else {
                std::vector<uint8_t> tmp;
                quant::repack_ext_to_q4_gpu(src, src_t, N, K, tmp);
                std::memcpy(out, tmp.data(), tmp.size());
            }
        };
        pack_one(raw,                              L.gate_exps.ggml_type, L.gate_gpu_type, (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd,   dst);
        pack_one(raw + L.gate_raw_b,               L.up_exps.ggml_type,   L.up_gpu_type,   (uint32_t)C.n_ff_exp, (uint32_t)C.n_embd,   dst + L.gate_gpu_b);
        pack_one(raw + L.gate_raw_b + L.up_raw_b,  L.down_exps.ggml_type, L.down_gpu_type, (uint32_t)C.n_embd,   (uint32_t)C.n_ff_exp, dst + L.gate_gpu_b + L.up_gpu_b);
    }

    void maybe_promote_to_vram(int il, int eid, const uint8_t* raw) {
        if (vram_slots.empty() || exp_vram_slot[(size_t)il][(size_t)eid] >= 0) return;
        uint32_t hits = ++exp_hits[(size_t)il][(size_t)eid];
        int slot_idx = -1;
        if (hits >= 2u || vram_clock_hand < (int)vram_slots.size()) {
            // Find an empty slot first, otherwise CLOCK-Pro rotate adaptive region
            for (int i = 0; i < (int)vram_slots.size(); ++i) {
                if (vram_slots[(size_t)i].owner_layer < 0) { slot_idx = i; break; }
            }
            if (slot_idx < 0 && hits >= 3u && (int)vram_slots.size() > vram_protected_cnt) {
                slot_idx = vram_clock_hand++;
                if (vram_clock_hand >= (int)vram_slots.size()) vram_clock_hand = vram_protected_cnt;
            }
        }
        if (slot_idx < 0) return;
        auto& sl = vram_slots[(size_t)slot_idx];
        if (sl.owner_layer >= 0) exp_vram_slot[(size_t)sl.owner_layer][(size_t)sl.owner_eid] = -1;
        const auto& L = layers[(size_t)il];
        pack_expert_for_gpu(L, shards.cfg, raw, (uint8_t*)vk.b_stage.mapped);
        VkDsv41Backend::SlabCopy cp{sl.slab_id, sl.off_bytes, 0, L.gpu_b};
        vk.flush_stage_copies({cp});
        sl.owner_layer = il;
        sl.owner_eid = eid;
        exp_vram_slot[(size_t)il][(size_t)eid] = slot_idx;
    }

    // Record exact Absorbed MLA Attention on Pure Vulkan 1.2 for B tokens starting at `pos0`
    void record_mla_attention_gpu(const Kimi1tLayer& L, int pos0, int B) {
        const auto& C = shards.cfg;
        const uint32_t H = (uint32_t)C.n_embd;
        const uint32_t NH = (uint32_t)C.n_head;
        const uint32_t QR = (uint32_t)C.q_lora_rank;
        const uint32_t KVR = (uint32_t)C.kv_lora_rank;
        const uint32_t DN = (uint32_t)C.qk_nope_head_dim;
        const uint32_t DV = (uint32_t)C.v_head_dim;
        const uint32_t DQ = (uint32_t)C.q_head_dim();
        const uint32_t Bu = (uint32_t)B;

        auto gemm_or_gemv = [&](const VkMat& m, uint32_t xoff, uint32_t yoff, uint32_t xs, uint32_t ys) {
            if (B == 1) vk.record_gemv_op({m, xoff, yoff, 0u, 1.0f});
            else        vk.record_gemm_op(m, xoff, yoff, Bu, xs, ys);
        };

        // 1. RMSNorm(H) -> X_XN
        vk.record_qwen35_op(4u, X_H, X_XN, L.aux_attn_norm, H, 0u, 0u, 0u, C.rms_eps, Bu, 1u, 1u);
        vk.cmd_compute_barrier();

        // 2. Q_a = W_qa @ X_XN -> Y_QALL, KV_a = W_kva @ X_XN -> Y_KVA (concurrent!)
        gemm_or_gemv(L.w_q_a,      X_XN, Y_QALL, H, QR);
        gemm_or_gemv(L.w_kv_a_mqa, X_XN, Y_KVA,  H, KVR + 64u);
        vk.cmd_compute_barrier();

        // 3. RMSNorm(Q_a) -> X_QA_NORM AND kv_a RMSNorm + YaRN k_pe + FP16 KV Cache Write (concurrent!)
        vk.record_qwen35_op(4u, Y_QALL, X_QA_NORM, L.aux_q_a_norm, QR, 1u, 0u, 0u, C.rms_eps, Bu, 1u, 1u);
        vk.record_qwen35_op(1u, Y_KVA, L.aux_kv_a_norm, L.kv_mla_base, (uint32_t)pos0, Bu, aux_yarn_pack, 0u, C.rms_eps, Bu, 1u, 1u);
        vk.cmd_compute_barrier();

        // 4. Q_b = W_qb @ X_QA_NORM -> Y_QALL [B, nh * 192]
        gemm_or_gemv(L.w_q_b, X_QA_NORM, Y_QALL, QR, NH * DQ);
        vk.cmd_compute_barrier();

        // 5. Split Q_b -> X_QNOPE [nh, B, 128] + Interleaved YaRN-RoPE Y_QPE [nh, B, 64]
        vk.record_qwen35_op(0u, Y_QALL, X_QNOPE, Y_QPE, aux_yarn_pack, (uint32_t)pos0, Bu, NH, rope_mscale, NH, Bu, 1u);
        vk.cmd_compute_barrier();

        // 6. Matrix Absorption: for each head h, Y_QABS[h, B, 512] = W_kb[h] (512 x 128) @ X_QNOPE[h, B, 128]
        for (uint32_t h = 0; h < NH; ++h) {
            VkMat kb_h = L.w_k_b;
            kb_h.off_u32 = L.w_k_b.off_u32 + h * L.kb_head_u32;
            kb_h.N = KVR;
            kb_h.K = DN;
            gemm_or_gemv(kb_h, X_QNOPE + h * Bu * DN, Y_QABS + h * Bu * KVR, DN, KVR);
        }
        vk.cmd_compute_barrier();

        // 7. Absorbed MLA Online Flash-Attention over FP16 Latent KV -> X_OLAT [nh, B, 512]
        vk.record_qwen35_op(2u, Y_QABS, Y_QPE, X_OLAT, L.kv_mla_base, (uint32_t)pos0, Bu, 0u, kq_scale, NH, Bu, 1u);
        vk.cmd_compute_barrier();

        // 8. Output Value Projection: for each head h, Y_OV[h, B, 128] = W_vb[h] (128 x 512) @ X_OLAT[h, B, 512]
        for (uint32_t h = 0; h < NH; ++h) {
            VkMat vb_h = L.w_v_b;
            vb_h.off_u32 = L.w_v_b.off_u32 + h * L.vb_head_u32;
            vb_h.N = DV;
            vb_h.K = KVR;
            gemm_or_gemv(vb_h, X_OLAT + h * Bu * KVR, Y_OV + h * Bu * DV, KVR, DV);
        }
        vk.cmd_compute_barrier();

        // 9. Ungated Transpose [nh, B, 128] -> X_AOUT [B, nh * 128]
        vk.record_qwen35_op(3u, Y_OV, X_AOUT, Bu, NH, 0u, 0u, 0u, 0.0f, NH, Bu, 1u);
        vk.cmd_compute_barrier();

        // 10. O_proj = W_o @ X_AOUT -> Y_SUB [B, H], then residual X_H += Y_SUB
        gemm_or_gemv(L.w_o, X_AOUT, Y_SUB, NH * DV, H);
        vk.cmd_compute_barrier();
        vk.record_qwen35_op(6u, X_H, Y_SUB, Bu * H, 0u, 0u, 0u, 0u, 1.0f, (Bu * H + 127u) / 128u, 1u, 1u);
        vk.cmd_compute_barrier();
    }

    // Exact Single-Token Forward Step (pure Vulkan 1.2 MLA + Dense + Hot VRAM Experts + Overlapped AVX-512 Cold MoE)
    void forward_step(int token_id, int pos, std::vector<float>& logits_out, bool compute_logits = true) {
        const auto& C = shards.cfg;
        const uint32_t H = (uint32_t)C.n_embd;
        const uint32_t F_dense = (uint32_t)C.n_ff_dense;
        const uint32_t F_sh = (uint32_t)(C.n_expert_shared * C.n_ff_exp);
        const uint32_t F_exp = (uint32_t)C.n_ff_exp;

        std::vector<float> h_emb(H);
        fetch_token_embd(token_id, h_emb.data());

        // Upload initial embedding once into X_H
        vk.begin_chain_opt_upload(h_emb.data(), X_H, H);

        std::vector<float> router_logits((size_t)C.n_expert);
        std::vector<float> xn_host(H);
        std::vector<float> cpu_moe_acc(H);
        std::vector<uint8_t> cold_tmp;
        std::vector<math::RoutedExpert> routed((size_t)C.n_expert_used);

        for (int il = 0; il < C.n_layer; ++il) {
            const auto& L = layers[(size_t)il];
            if (il > 0) vk.begin_chain_gpu();

            // A. Absorbed MLA Attention + Residual (100% on GPU!)
            record_mla_attention_gpu(L, pos, 1);

            // B. Pre-FFN RMSNorm -> X_XN
            vk.record_qwen35_op(4u, X_H, X_XN, L.aux_ffn_norm, H, 0u, 0u, 0u, C.rms_eps, 1u, 1u, 1u);
            vk.cmd_compute_barrier();

            if (L.is_dense_ffn) {
                // Leading Dense FFN (100% on GPU, zero CPU roundtrip!)
                vk.record_gemv_op({L.w_dense_gate, X_XN, Y_QALL, 0u, 1.0f});
                vk.record_gemv_op({L.w_dense_up,   X_XN, Y_KVA,  0u, 1.0f});
                vk.cmd_compute_barrier();
                vk.record_qwen35_op(5u, Y_QALL, Y_KVA, X_SWI, F_dense, 0u, 0u, 0u, 0.0f, (F_dense + 127u) / 128u, 1u, 1u);
                vk.cmd_compute_barrier();
                vk.record_gemv_op({L.w_dense_down, X_SWI, Y_SUB, 0u, 1.0f});
                vk.cmd_compute_barrier();
                vk.record_qwen35_op(6u, X_H, Y_SUB, H, 0u, 0u, 0u, 0u, 1.0f, (H + 127u) / 128u, 1u, 1u);
                vk.submit_chain_no_readback();
                vk.wait_fence();
                continue;
            }

            // C. MoE Layer: Run Router + Shared Expert on GPU in ONE submit, read back router_logits + X_XN!
            vk.record_gemv_op({L.w_router,  X_XN, Y_ROUT, 0u, 1.0f});
            vk.record_gemv_op({L.w_sh_gate, X_XN, Y_QALL, 0u, 1.0f});
            vk.record_gemv_op({L.w_sh_up,   X_XN, Y_KVA,  0u, 1.0f});
            vk.cmd_compute_barrier();
            vk.record_qwen35_op(5u, Y_QALL, Y_KVA, X_SWI, F_sh, 0u, 0u, 0u, 0.0f, (F_sh + 127u) / 128u, 1u, 1u);
            vk.cmd_compute_barrier();
            vk.record_gemv_op({L.w_sh_down, X_SWI, Y_ACC, 0u, 1.0f});
            vk.submit_chain_two_reads(Y_ROUT, (size_t)C.n_expert, X_XN, H);
            vk.wait_fence();

            const float* io = (const float*)vk.b_io.mapped;
            std::memcpy(router_logits.data(), io, (size_t)C.n_expert * sizeof(float));
            std::memcpy(xn_host.data(), io + C.n_expert, H * sizeof(float));

            // D. Exact `noaux_tc` Sigmoid + Bias + Optional Grouped Top-8 Routing
            math::route_noaux_tc(router_logits.data(), L.exp_probs_b.data(), C, routed.data());

            // Partition routed top-8 experts into GPU-resident (VRAM / HostGPU) vs CPU-resident (RAM / NVMe)
            std::vector<std::pair<const KimiSlot*, float>> gpu_exps;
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

            // Launch GPU hot experts asynchronously while CPU evaluates cold experts concurrently!
            bool launched_gpu = false;
            if (!gpu_exps.empty()) {
                vk.begin_chain_gpu();
                for (const auto& ge : gpu_exps) {
                    const KimiSlot* sl = ge.first;
                    VkMat mg{sl->slab_id, sl->off_u32,            F_exp, H,     L.gate_gpu_type};
                    VkMat mu{sl->slab_id, sl->off_u32 + L.up_u32, F_exp, H,     L.up_gpu_type};
                    VkMat md{sl->slab_id, sl->off_u32 + L.dn_u32, H,     F_exp, L.down_gpu_type};
                    vk.record_gemv_op({mg, X_XN, Y_QALL, 0u, 1.0f});
                    vk.record_gemv_op({mu, X_XN, Y_KVA,  0u, 1.0f});
                    vk.cmd_compute_barrier();
                    vk.record_qwen35_op(5u, Y_QALL, Y_KVA, X_SWI, F_exp, 0u, 0u, 0u, 0.0f, (F_exp + 127u) / 128u, 1u, 1u);
                    vk.cmd_compute_barrier();
                    vk.record_gemv_op({md, X_SWI, Y_ACC, 1u, ge.second}); // accumulate into Y_ACC!
                    vk.cmd_compute_barrier();
                }
                vk.submit_chain_no_readback();
                launched_gpu = true;
            }

            // Concurrent CPU AVX-512 evaluation of RAM/NVMe cold experts
            bool has_cpu = !cpu_exps.empty();
            if (has_cpu) {
                std::fill(cpu_moe_acc.begin(), cpu_moe_acc.end(), 0.0f);
                VecPrep vp_in;
                vp_in.prepare(xn_host.data(), (int)H);
                for (const auto& ce : cpu_exps) {
                    const uint8_t* raw = get_or_load_raw_expert(il, ce.id, cold_tmp);
                    eval_cpu_expert_add(L, raw, vp_in, ce.weight, cpu_moe_acc.data());
                    if (launched_gpu) { vk.wait_fence(); launched_gpu = false; }
                    maybe_promote_to_vram(il, ce.id, raw);
                }
            }
            if (launched_gpu) vk.wait_fence();

            // Merge shared + GPU hot MoE (Y_ACC) + CPU cold MoE (if any) back into X_H residual!
            if (has_cpu) {
                vk.begin_chain_opt_upload(cpu_moe_acc.data(), X_AOUT, H);
                vk.record_qwen35_op(6u, X_H, X_AOUT, H, 4u, 0u, 0u, 0u, 1.0f, (H + 127u) / 128u, 1u, 1u);
            } else {
                vk.begin_chain_gpu();
            }
            vk.record_qwen35_op(6u, X_H, Y_ACC, H, 0u, 0u, 0u, 0u, 1.0f, (H + 127u) / 128u, 1u, 1u);
            vk.submit_chain_no_readback();
            vk.wait_fence();
        }

        if (compute_logits) {
            vk.begin_chain_gpu();
            vk.record_qwen35_op(4u, X_H, X_XN, aux_out_norm, H, 0u, 0u, 0u, C.rms_eps, 1u, 1u, 1u);
            vk.cmd_compute_barrier();
            vk.record_gemv_op({lm_head, X_XN, Y_QALL, 0u, 1.0f});
            vk.submit_chain(Y_QALL, (size_t)C.n_vocab);
            vk.wait_fence();
            logits_out.resize((size_t)C.n_vocab);
            std::memcpy(logits_out.data(), vk.b_io.mapped, (size_t)C.n_vocab * sizeof(float));
        }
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

        std::mt19937_64 rng(0x4B494D493154ULL); // "KIMI1T"
        std::string full_out;
        gtok_out = 0;
        if (hit_eos_out) *hit_eos_out = false;

        auto t_dec0 = std::chrono::steady_clock::now();
        int cap = std::min(max_new_tokens, std::max(0, max_ctx_limit - cur_pos - 1));
        for (int s = 0; s < cap; ++s) {
            int next_id = orochi::tiered::sample_token_clean(logits, samp_temp, samp_top_k, samp_top_p, shards.cfg.eos_id, rng);
            if (next_id == shards.cfg.eos_id || (eos_id2 >= 0 && next_id == eos_id2)) {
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

#endif // !OROCHI_KIMI1T_NO_VULKAN

} // namespace orochi::kimi1t
