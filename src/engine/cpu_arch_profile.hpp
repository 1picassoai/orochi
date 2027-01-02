#pragma once
// cpu_arch_profile.hpp — Capability-Driven GGUF Architecture & Per-Layer Feature Detector (OROCHI-CPU)
//
// Level 0 leaf header (zero repo includes, zero std::getenv, -fno-rtti compliant).
// Replaces static architecture whitelisting inside CpuMoeEngine::load() with metadata + tensor
// capability detection supporting Qwen4-35B-A3B (`qwen4exp`), Qwen2/3/3.5/3.6, Gemma-2/3/4,
// GLM-4/4.5, Llama, Mistral, Mixtral, Phi-3/4, GPT-OSS, MiniMax, and generic drop-in GGUF models.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>

namespace orochi::cpu_moe {

enum class CpuArchFamily {
    GenericTransformer = 0,
    Qwen35MoE,
    Gemma4MoE,
    Glm4MoE,
    Qwen4Exp,
};

static inline const char* cpu_arch_family_name(CpuArchFamily f) {
    switch (f) {
        case CpuArchFamily::GenericTransformer: return "GenericTransformer";
        case CpuArchFamily::Qwen35MoE:          return "Qwen35MoE";
        case CpuArchFamily::Gemma4MoE:          return "Gemma4MoE";
        case CpuArchFamily::Glm4MoE:            return "Glm4MoE";
        case CpuArchFamily::Qwen4Exp:           return "Qwen4Exp";
        default:                                return "Unknown";
    }
}

struct CpuLayerCaps {
    bool is_linear_gdn     = false; // Gated DeltaNet / linear SSM layer
    bool is_qsa            = false; // Qwen Sparse Attention (has indexer.{q,k}_proj)
    bool is_moe            = false; // Routed MoE FFN layer
    bool has_shared_expert = false; // Shared expert / parallel dense MLP alongside MoE
    bool has_shared_gate   = false; // Sigmoid scalar gate on shared expert (`ffn_gate_inp_shexp.weight`)
    bool has_qkv_bias      = false; // Explicit Q/K/V projection bias tensors
    bool has_qk_norm       = false; // Per-head Q/K RMSNorm (`attn_q_norm` & `attn_k_norm`)
    bool has_q_gate        = false; // Interleaved [q|gate] output gate on attention Q projection
    bool has_router_bias   = false; // Selection-only sigmoid router bias (`exp_probs_b.bias`)
    bool has_ple           = false; // Per-Layer Embedding / Engram fusion on this layer
    bool has_hc            = false; // Multi-stream Hyper-Connections on this layer
    bool has_post_norms    = false; // Post-attention / post-FFN RMSNorms (Gemma 2/3/4, OLMo 2)
};

struct CpuArchProfile {
    CpuArchFamily family       = CpuArchFamily::GenericTransformer;
    std::string   arch;
    bool          supported    = false;

    // Qwen4-Exp (`qwen4exp`) capabilities
    bool is_qwen4_exp          = false;
    bool has_hc                = false; // 4-stream Hyper-Connections
    int  hc_count              = 1;     // 4 for qwen4exp, 1 otherwise
    int  hc_low_rank           = 0;     // 256 default for qwen4exp
    bool has_ple_engram        = false; // 3-gram Engram / PLE table & projections
    bool has_qsa_indexer       = false; // QSA Lightning sparse block indexer

    // Attention & normalization capabilities
    bool has_qkv_bias          = false;
    bool has_qk_norm           = false;
    bool has_v_norm            = false; // Weightless V RMSNorm (Gemma 4)
    bool has_post_norms        = false; // post_attention_norm / post_ffw_norm
    bool rmsnorm_1plus         = false; // Zero-centered (1+w) norms; NOTE: GGUF converters (incl. qwen4exp) pre-fold +1 -> false!

    // Gated DeltaNet conventions
    bool gdn_sigmoid_z         = false; // true = sigmoid(z) (qwen4exp), false = silu(z) (qwen35moe)
    bool gdn_beta_first_ab     = false; // true = [beta|alpha] in ssm_beta_alpha (qwen4exp GGUF)
    bool gdn_tiled_hv          = false; // true = tiled V-heads h_qk = h_v % H_k (qwen4exp GGUF)

    // RoPE, FFN & MoE router conventions
    bool  use_neox_rope        = true;  // false for llama/mistral/mixtral/deepseek2 interleaved RoPE, true for Qwen/Gemma/GLM/Qwen4
    bool  use_geglu            = false; // true for gemma/gemma2/gemma3/gemma4
    bool  use_sigmoid_router   = false; // true for glm4moe or when exp_probs_b.bias / expert_gating_func==2
    bool  add_bos_default      = false; // true for llama/mistral/mixtral/gemma* when tokenizer metadata omits add_bos
    float embed_scale          = 1.0f;  // sqrt(n_embd) for gemma*, 1.0f otherwise
    float attn_scale_override  = 0.0f;  // 1.0f for gemma4; 0.0f = standard 1/sqrt(head_dim)

    // QSA Indexer defaults (overridden by GGUF qwen4exp.attention.indexer.* KV metadata when present)
    int qsa_compress_ratio     = 4;
    int qsa_budget             = 2048;
    int qsa_n_heads            = 4;
    int qsa_head_dim           = 128;
};

namespace detail {

static inline std::string arch_to_lower(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

static inline bool is_known_standard_arch(const std::string& a) {
    return a == "llama"      || a == "mistral"   || a == "mistral3"  || a == "mixtral"   ||
           a == "qwen2"      || a == "qwen2moe"  || a == "qwen3"     || a == "qwen3moe"  ||
           a == "qwen35"     || a == "qwen35moe" || a == "qwen4exp"  ||
           a == "glm4"       || a == "glm4moe"   ||
           a == "gemma"      || a == "gemma2"    || a == "gemma3"    || a == "gemma4"    ||
           a == "phi3"       || a == "phi2"      || a == "gptoss"    || a == "minimax"   ||
           a == "deepseek2"  || a == "granite"   || a == "internlm2" || a == "olmo2"     ||
           a == "command-r"  || a == "cohere2"   || a == "starcoder2";
}

} // namespace detail

// Per-layer capability detector driven purely by actual GGUF tensor presence.
template <typename TensorExistsFn>
static inline CpuLayerCaps detect_layer_caps(
    int layer_idx,
    const TensorExistsFn& has_tensor,
    const CpuArchProfile* profile = nullptr) {
    CpuLayerCaps c;
    const std::string p = "blk." + std::to_string(layer_idx) + ".";

    c.is_linear_gdn =
        has_tensor(p + "ssm_out.weight") ||
        has_tensor(p + "ssm_conv1d.weight") ||
        has_tensor(p + "attn_qkv_gate.weight");

    c.is_qsa =
        has_tensor(p + "indexer.q_proj.weight") &&
        has_tensor(p + "indexer.k_proj.weight");

    c.is_moe =
        has_tensor(p + "ffn_gate_inp.weight") &&
        (has_tensor(p + "ffn_gate_exps.weight") || has_tensor(p + "ffn_gate_up_exps.weight"));

    c.has_shared_expert =
        has_tensor(p + "ffn_gate_shexp.weight") ||
        has_tensor(p + "ffn_up_shexp.weight") ||
        (c.is_moe && has_tensor(p + "ffn_gate.weight") && has_tensor(p + "ffn_down.weight"));

    c.has_shared_gate = has_tensor(p + "ffn_gate_inp_shexp.weight");

    c.has_qkv_bias =
        has_tensor(p + "attn_q.bias") ||
        has_tensor(p + "attn_k.bias") ||
        has_tensor(p + "attn_v.bias") ||
        has_tensor(p + "attn_qkv.bias");

    c.has_qk_norm =
        has_tensor(p + "attn_q_norm.weight") &&
        has_tensor(p + "attn_k_norm.weight");

    c.has_q_gate =
        has_tensor(p + "attn_q_gate.weight") ||
        (profile && profile->is_qwen4_exp && !c.is_linear_gdn && has_tensor(p + "attn_q.weight"));

    c.has_router_bias = has_tensor(p + "exp_probs_b.bias");

    c.has_ple =
        has_tensor(p + "ple_key.weight") ||
        has_tensor(p + "ple_key_proj.weight") ||
        has_tensor(p + "ple_embed_tokens.weight");

    c.has_hc =
        has_tensor(p + "hc_attn_down_inject.weight") ||
        has_tensor(p + "attn_hc_down.weight") ||
        has_tensor(p + "hc_ffn_down_inject.weight");

    c.has_post_norms =
        has_tensor(p + "post_attention_norm.weight") ||
        has_tensor(p + "post_ffw_norm.weight");

    return c;
}

// Universal capability-driven GGUF architecture profile detector.
// Detects Qwen4Exp, Qwen2/3/3.5/3.6, Gemma-2/3/4, GLM-4/4.5, Llama, Mistral, Mixtral,
// Phi-3/4, GPT-OSS, MiniMax, and any generic standard transformer GGUF automatically.
template <typename TensorExistsFn>
static inline CpuArchProfile detect_cpu_arch_profile(
    const std::string& arch_raw,
    const TensorExistsFn& has_tensor,
    int n_embd = 0,
    int n_layer = 0,
    int expert_gating_func = 0,
    bool raw_hf_zero_centered_norms = false) {
    CpuArchProfile p;
    const std::string a = detail::arch_to_lower(arch_raw);
    p.arch = a;

    // 1. Structural tensor probes (architecture-agnostic)
    const bool has_hc_tensors =
        has_tensor("blk.0.hc_attn_down_inject.weight") ||
        has_tensor("blk.0.attn_hc_down.weight") ||
        has_tensor("output_hc_down.weight");

    bool has_ple_tensors =
        has_tensor("per_layer_token_embd.weight") ||
        has_tensor("blk.1.ple_key.weight") ||
        has_tensor("blk.1.ple_key_proj.weight") ||
        has_tensor("blk.1.ple_embed_tokens.weight");

    bool has_indexer_tensors = has_tensor("blk.3.indexer.q_proj.weight");

    bool has_qkv_bias_any =
        has_tensor("blk.0.attn_q.bias") ||
        has_tensor("blk.0.attn_qkv.bias") ||
        has_tensor("blk.3.attn_q.bias");

    bool has_qk_norm_any =
        has_tensor("blk.0.attn_q_norm.weight") ||
        has_tensor("blk.3.attn_q_norm.weight");

    bool has_router_bias_any =
        has_tensor("blk.0.exp_probs_b.bias") ||
        has_tensor("blk.1.exp_probs_b.bias") ||
        has_tensor("blk.3.exp_probs_b.bias");

    const int probe_layers = (n_layer > 0) ? std::min(n_layer, 16) : 8;
    for (int l = 0; l < probe_layers; ++l) {
        const std::string lp = "blk." + std::to_string(l) + ".";
        if (!has_ple_tensors &&
            (has_tensor(lp + "ple_key.weight") ||
             has_tensor(lp + "ple_key_proj.weight") ||
             has_tensor(lp + "ple_embed_tokens.weight"))) {
            has_ple_tensors = true;
        }
        if (!has_indexer_tensors && has_tensor(lp + "indexer.q_proj.weight")) {
            has_indexer_tensors = true;
        }
        if (!has_qkv_bias_any && (has_tensor(lp + "attn_q.bias") || has_tensor(lp + "attn_qkv.bias"))) {
            has_qkv_bias_any = true;
        }
        if (!has_qk_norm_any && has_tensor(lp + "attn_q_norm.weight")) {
            has_qk_norm_any = true;
        }
        if (!has_router_bias_any && has_tensor(lp + "exp_probs_b.bias")) {
            has_router_bias_any = true;
        }
    }

    // 2. Family classification
    p.is_qwen4_exp = (a == "qwen4exp") || has_hc_tensors;
    if (p.is_qwen4_exp) {
        p.family = CpuArchFamily::Qwen4Exp;
    } else if (a == "qwen35moe" || a == "qwen3moe" || a == "qwen35" ||
               a == "qwen3"     || a == "qwen2"    || a == "qwen2moe") {
        p.family = CpuArchFamily::Qwen35MoE;
    } else if (a == "gemma4") {
        p.family = CpuArchFamily::Gemma4MoE;
    } else if (a == "glm4moe") {
        p.family = CpuArchFamily::Glm4MoE;
    } else {
        p.family = CpuArchFamily::GenericTransformer;
    }

    // 3. Support gate: all known families OR any unknown arch with standard transformer attention weights
    const bool has_standard_attn =
        (has_tensor("blk.0.attn_q.weight") ||
         has_tensor("blk.0.attn_qkv.weight") ||
         has_tensor("blk.0.attn_qkv_gate.weight")) &&
        (has_tensor("blk.0.attn_output.weight") ||
         has_tensor("blk.0.ssm_out.weight"));
    p.supported = p.is_qwen4_exp || detail::is_known_standard_arch(a) || has_standard_attn;

    // 4. Qwen4Exp Hyper-Connections, Engram PLE, QSA Indexer, and GDN conventions
    p.has_hc          = p.is_qwen4_exp || has_hc_tensors;
    p.hc_count        = p.has_hc ? 4 : 1;
    p.hc_low_rank     = p.has_hc ? 256 : 0;
    p.has_ple_engram  = has_ple_tensors;
    p.has_qsa_indexer = has_indexer_tensors;

    p.gdn_sigmoid_z     = p.is_qwen4_exp; // qwen4exp uses sigmoid(z); qwen35moe uses silu(z)
    p.gdn_beta_first_ab = p.is_qwen4_exp; // qwen4exp GGUF ssm_beta_alpha = [beta(32) | alpha(32)]
    p.gdn_tiled_hv      = p.is_qwen4_exp; // qwen4exp GGUF V-heads tiled: h_qk = h_v % 16

    // 5. Attention, normalization, activation, RoPE & router capabilities
    p.has_qkv_bias   = has_qkv_bias_any;
    p.has_qk_norm    = has_qk_norm_any;
    p.has_post_norms = has_tensor("blk.0.post_attention_norm.weight") &&
                       has_tensor("blk.0.post_ffw_norm.weight");

    const bool is_gemma_any = (a == "gemma" || a == "gemma2" || a == "gemma3" || a == "gemma4");
    p.use_geglu           = is_gemma_any;
    p.has_v_norm          = (a == "gemma4");
    p.embed_scale         = (is_gemma_any && n_embd > 0) ? std::sqrt(static_cast<float>(n_embd)) : 1.0f;
    p.attn_scale_override = (a == "gemma4") ? 1.0f : 0.0f;

    // GGUF converters (including qwen4exp, gemma2, gemma3, gemma4) pre-fold +1.0 into norm weights.
    // Only enable rmsnorm_1plus when explicitly loading raw HF zero-centered gemma2/gemma3 weights.
    p.rmsnorm_1plus = raw_hf_zero_centered_norms && (a == "gemma2" || a == "gemma3");
    if (p.is_qwen4_exp) p.rmsnorm_1plus = false;

    // Interleaved RoPE for llama / mistral / mixtral / deepseek2 / cohere2; NeoX split-half for Qwen/Gemma/GLM/Phi/Qwen4
    const bool is_interleaved_rope =
        (a == "llama" || a == "mistral" || a == "mixtral" || a == "deepseek2" || a == "cohere2");
    p.use_neox_rope = !is_interleaved_rope;

    // Sigmoid router for GLM-4.5 MoE, explicit expert_gating_func==2, or checkpoints with exp_probs_b.bias
    p.use_sigmoid_router =
        (a == "glm4moe" && expert_gating_func != 1) ||
        (expert_gating_func == 2) ||
        has_router_bias_any;

    p.add_bos_default =
        is_gemma_any || a == "llama" || a == "mistral" || a == "mixtral";

    return p;
}

} // namespace orochi::cpu_moe
