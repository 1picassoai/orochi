#pragma once
// model_config.hpp — Zero-dependency dynamic Hugging Face config.json parser (Pure C++17)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace orochi {

struct ModelConfig {
    std::string model_type;
    int hidden_size = 0;
    int num_hidden_layers = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int rot_dim = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    float partial_rotary_factor = 1.0f;
    bool tie_word_embeddings = false;
    bool supports_thinking = false;
    bool one_plus_w_norm = false; // true for Gemma 2/3 & Qwen3.5; false for Gemma 4 / Llama / Mistral / Qwen2/3
    bool has_qkv_bias = false;
    bool has_qk_norm = false;
    bool has_q_gate = false;      // true for Qwen3.5 full attn (q_proj outputs [n_q, 2*D])
    bool has_deltanet = false;    // true for Qwen3.5 hybrid DeltaNet + Full Attn
    bool deltanet_tiled_v = false;// true for GGUF tiled V-head broadcast order (hv % n_k_heads)
    bool use_gelu = false;        // true for GeGLU (gelu_pytorch_tanh / gelu_new / gelu: Gemma 2/3/4, etc.)
    bool has_post_norms = false;  // true for 4-norm sandwich (post_attention + pre_ff + post_ff)
    bool has_v_norm = false;      // true for parameterless V RMSNorm (Gemma 4)
    bool attention_k_eq_v = false;// true for Gemma 4 global layers (no v_proj: K == V)
    bool has_layer_scalar = false;// true for per-layer residual scalar (Gemma 4)
    float embed_scale = 1.0f;     // sqrt(H) for Gemma 2/3/4, 1.0 otherwise
    bool  embed_rms_norm = false; // weightless RMSNorm on token embeddings (Muse Glimmer)
    bool  global_no_rope = false; // NoPE on global full-attention layers (Muse Glimmer)
    float post_norm_eps = 0.0f;   // post-attn/post-ffn RMSNorm eps (1e-8 for Muse Glimmer; 0 -> rms_norm_eps)
    float logit_scale = 1.0f;     // output logit multiplier before softcapping (0.196116 for Muse Glimmer)
    float final_logit_softcapping = 0.0f; // 30.0 for Gemma 4, 20.0 for Muse Glimmer, 0.0 disabled
    float default_temp = 0.0f;    // optional model-recommended sampling defaults from GGUF metadata
    float default_top_p = 0.0f;
    int   default_top_k = 0;
    float attn_scale_override = 0.0f;     // 1.0 for Gemma 4, 0.0 -> 1/sqrt(head_dim)
    int sliding_window = 0;               // 1024 for Gemma 4 sliding layers, 0 disabled
    int global_head_dim = 0;              // 512 for Gemma 4 global layers (0 -> same as head_dim)
    int num_global_key_value_heads = 0;   // 4 for Gemma 4 global layers (0 -> same as num_key_value_heads)
    float global_rope_theta = 0.0f;
    float global_partial_rotary_factor = 1.0f;
    bool global_rope_proportional = false;
    std::vector<uint8_t> layer_is_sliding; // [L]: 1 = sliding_attention, 0 = full_attention
    int full_attention_interval = 1;
    int lin_nk = 0, lin_nv = 0, lin_kd = 128, lin_vd = 128, lin_conv = 4;
    int n_lin_layers = 0, n_full_layers = 0;
    // Mixture-of-Experts fields (Qwen3.5-35B-A3B, Qwen3-30B-A3B, GLM-4.5-Air, Mixtral, etc.)
    bool is_moe = false;
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int moe_intermediate_size = 0;
    int shared_expert_intermediate_size = 0;
    int first_k_dense_replace = 0;
    bool use_sigmoid_router = false;
    bool norm_topk_prob = true;
    float routed_scaling_factor = 1.0f;
    bool is_moe_layer(int li) const { return is_moe && (li >= first_k_dense_replace); }
    std::vector<int> eos_token_ids;
    int bos_token_id = -1;

    // Decision-model & YaRN / Llama-4 scaling fields (Nemotron-3.5-Decision-8B / Ministral3 / etc.)
    bool is_causal = true;
    bool is_decision_model = false;
    std::string rope_type = "default";
    float yarn_factor = 1.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    int   yarn_orig_max_pos = 16384;
    float yarn_mscale = 1.0f;
    float yarn_mscale_all_dim = 1.0f;
    float llama_4_scaling_beta = 0.0f;
    bool  yarn_truncate = true;

    // Parsed from decision.json (when present)
    int readout_token_id = 100;
    int state_end_token_id = -1;
    std::string decision_attention_layout = "state_sees_own_question";
    float dec_temp_choice = 1.0f;
    float dec_temp_score  = 1.0f;
    float dec_temp_noul   = 1.0f;
    std::vector<std::string> dec_labels_choice;
    std::vector<std::string> dec_labels_score;
    std::vector<std::string> dec_labels_noul;

    static std::vector<std::string> get_str_list(const std::string& js, const char* key, size_t start = 0) {
        std::vector<std::string> out;
        size_t vp = 0;
        if (!find_key(js, key, vp, start) || js[vp] != '[') return out;
        size_t p = vp + 1;
        while (p < js.size() && js[p] != ']') {
            while (p < js.size() && (js[p] == ' ' || js[p] == ',' || js[p] == '\n' || js[p] == '\r' || js[p] == '\t')) ++p;
            if (p < js.size() && js[p] == '"') {
                size_t e = js.find('"', p + 1);
                if (e == std::string::npos) break;
                out.push_back(js.substr(p + 1, e - p - 1));
                p = e + 1;
            } else if (p < js.size() && js[p] != ']') {
                ++p;
            }
        }
        return out;
    }

    bool is_linear_layer(int li) const {
        return has_deltanet && full_attention_interval > 1 && ((li % full_attention_interval) != (full_attention_interval - 1));
    }
    bool is_sliding_layer(int li) const {
        return (li >= 0 && li < (int)layer_is_sliding.size()) ? (layer_is_sliding[li] != 0) : false;
    }
    int layer_head_dim(int li) const {
        return (global_head_dim > 0 && !is_sliding_layer(li)) ? global_head_dim : head_dim;
    }
    int layer_n_kv(int li) const {
        return (num_global_key_value_heads > 0 && !is_sliding_layer(li)) ? num_global_key_value_heads : num_key_value_heads;
    }
    bool layer_k_eq_v(int li) const {
        return attention_k_eq_v && !is_sliding_layer(li);
    }
    float layer_rope_theta(int li) const {
        return (global_rope_theta > 0.0f && !is_sliding_layer(li)) ? global_rope_theta : rope_theta;
    }
    int layer_rot_dim(int li) const {
        if (global_no_rope && !is_sliding_layer(li)) return 0;
        int d = layer_head_dim(li);
        float pf = (global_rope_theta > 0.0f && !is_sliding_layer(li)) ? global_partial_rotary_factor : partial_rotary_factor;
        int rd = (int)std::round((double)d * (double)pf);
        return (rd <= 0 || rd > d) ? d : rd;
    }
    bool layer_rope_prop(int li) const {
        return global_rope_proportional && !is_sliding_layer(li);
    }
    int max_head_dim() const { return std::max(head_dim, global_head_dim); }
    int max_q_dim() const { return num_attention_heads * max_head_dim(); }
    int max_kv_dim() const {
        int d_gl = (global_head_dim > 0) ? global_head_dim : head_dim;
        int nk_gl = (num_global_key_value_heads > 0) ? num_global_key_value_heads : num_key_value_heads;
        return std::max(num_key_value_heads * head_dim, nk_gl * d_gl);
    }

    static std::string read_file_str(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return "";
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }

    static bool find_key(const std::string& js, const char* key, size_t& val_pos, size_t start = 0) {
        std::string pat = std::string("\"") + key + "\"";
        size_t pos = start;
        while ((pos = js.find(pat, pos)) != std::string::npos) {
            size_t c = pos + pat.size();
            while (c < js.size() && (js[c] == ' ' || js[c] == '\t' || js[c] == '\n' || js[c] == '\r')) ++c;
            if (c < js.size() && js[c] == ':') {
                ++c;
                while (c < js.size() && (js[c] == ' ' || js[c] == '\t' || js[c] == '\n' || js[c] == '\r')) ++c;
                val_pos = c;
                return true;
            }
            pos += pat.size();
        }
        return false;
    }

    static int get_int(const std::string& js, const char* key, int def, size_t start = 0) {
        size_t vp = 0;
        if (!find_key(js, key, vp, start)) return def;
        if (js[vp] == 'n') return def; // null
        return (int)std::strtol(js.c_str() + vp, nullptr, 10);
    }

    static double get_double(const std::string& js, const char* key, double def, size_t start = 0) {
        size_t vp = 0;
        if (!find_key(js, key, vp, start)) return def;
        if (js[vp] == 'n') return def;
        return std::strtod(js.c_str() + vp, nullptr);
    }

    static bool get_bool(const std::string& js, const char* key, bool def, size_t start = 0) {
        size_t vp = 0;
        if (!find_key(js, key, vp, start)) return def;
        if (js.compare(vp, 4, "true") == 0) return true;
        if (js.compare(vp, 5, "false") == 0) return false;
        return def;
    }

    static std::string get_str(const std::string& js, const char* key, const std::string& def, size_t start = 0) {
        size_t vp = 0;
        if (!find_key(js, key, vp, start) || js[vp] != '"') return def;
        size_t e = js.find('"', vp + 1);
        return (e == std::string::npos) ? def : js.substr(vp + 1, e - vp - 1);
    }

    static std::vector<int> get_int_or_list(const std::string& js, const char* key, size_t start = 0) {
        std::vector<int> out;
        size_t vp = 0;
        if (!find_key(js, key, vp, start)) return out;
        if (js[vp] == '[') {
            size_t p = vp + 1;
            while (p < js.size() && js[p] != ']') {
                while (p < js.size() && (js[p] == ' ' || js[p] == ',' || js[p] == '\n' || js[p] == '\r' || js[p] == '\t')) ++p;
                if (p < js.size() && js[p] != ']') {
                    char* endp = nullptr;
                    long v = std::strtol(js.c_str() + p, &endp, 10);
                    if (endp == js.c_str() + p) break;
                    out.push_back((int)v);
                    p = (size_t)(endp - js.c_str());
                }
            }
        } else if (js[vp] != 'n') {
            out.push_back((int)std::strtol(js.c_str() + vp, nullptr, 10));
        }
        return out;
    }

    bool load(const std::string& model_dir) {
        std::string js = read_file_str(model_dir + "/config.json");
        if (js.empty()) {
            fprintf(stderr, "[OROCHI ERR] Missing %s/config.json\n", model_dir.c_str());
            return false;
        }
        size_t base = 0;
        size_t tc = 0;
        if (find_key(js, "text_config", tc)) base = tc;

        model_type          = get_str(js, "model_type", "llama", base);
        hidden_size         = get_int(js, "hidden_size", 0, base);
        num_hidden_layers   = get_int(js, "num_hidden_layers", 0, base);
        num_attention_heads = get_int(js, "num_attention_heads", 0, base);
        num_key_value_heads = get_int(js, "num_key_value_heads", num_attention_heads, base);
        intermediate_size   = get_int(js, "intermediate_size", 0, base);
        vocab_size          = get_int(js, "vocab_size", 0, base);
        rms_norm_eps        = (float)get_double(js, "rms_norm_eps", 1e-6, base);
        size_t rp = base;
        bool has_rp = find_key(js, "rope_parameters", rp, base);
        rope_theta            = (float)get_double(js, "rope_theta", (float)get_double(js, "rope_theta", 1000000.0, base), rp);
        partial_rotary_factor = (float)get_double(js, "partial_rotary_factor", (float)get_double(js, "partial_rotary_factor", 1.0, base), rp);
        if (has_rp) {
            // Check nested per-attention-type rope_parameters (e.g. Gemma 4: sliding_attention + full_attention)
            size_t rp_sl = 0, rp_gl = 0;
            bool has_rp_sl = find_key(js, "sliding_attention", rp_sl, rp);
            bool has_rp_gl = find_key(js, "full_attention",    rp_gl, rp);
            if (has_rp_sl || has_rp_gl) {
                if (has_rp_sl) {
                    rope_theta = (float)get_double(js, "rope_theta", 10000.0, rp_sl);
                    partial_rotary_factor = (float)get_double(js, "partial_rotary_factor", 1.0, rp_sl);
                }
                if (has_rp_gl) {
                    global_rope_theta = (float)get_double(js, "rope_theta", 1000000.0, rp_gl);
                    global_partial_rotary_factor = (float)get_double(js, "partial_rotary_factor", 1.0, rp_gl);
                    std::string grt = get_str(js, "rope_type", "default", rp_gl);
                    global_rope_proportional = (grt == "proportional");
                }
            } else {
                rope_type            = get_str(js, "rope_type", "default", rp);
                yarn_factor          = (float)get_double(js, "factor", 1.0, rp);
                yarn_beta_fast       = (float)get_double(js, "beta_fast", 32.0, rp);
                yarn_beta_slow       = (float)get_double(js, "beta_slow", 1.0, rp);
                yarn_orig_max_pos    = get_int(js, "original_max_position_embeddings", 16384, rp);
                yarn_mscale          = (float)get_double(js, "mscale", 1.0, rp);
                yarn_mscale_all_dim  = (float)get_double(js, "mscale_all_dim", 1.0, rp);
                llama_4_scaling_beta = (float)get_double(js, "llama_4_scaling_beta", 0.0, rp);
                yarn_truncate        = get_bool(js, "truncate", true, rp);
            }
        }
        // Universal Transformer fields (Gemma 2/3/4, Mistral, Llama, Qwen, DeepSeek)
        std::string hact = get_str(js, "hidden_activation", get_str(js, "hidden_act", "silu", base), base);
        use_gelu = (hact.find("gelu") != std::string::npos);
        final_logit_softcapping    = (float)get_double(js, "final_logit_softcapping", 0.0, base);
        sliding_window             = get_int(js, "sliding_window", 0, base);
        global_head_dim            = get_int(js, "global_head_dim", 0, base);
        num_global_key_value_heads = get_int(js, "num_global_key_value_heads", 0, base);
        attention_k_eq_v           = get_bool(js, "attention_k_eq_v", false, base);
        {
            auto lt = get_str_list(js, "layer_types", base);
            if ((int)lt.size() == num_hidden_layers) {
                layer_is_sliding.assign(num_hidden_layers, 0);
                for (int li = 0; li < num_hidden_layers; ++li)
                    layer_is_sliding[li] = (lt[li] == "sliding_attention") ? 1 : 0;
            }
        }
        is_causal           = get_bool(js, "is_causal", true, base);
        is_decision_model   = (!is_causal) || (js.find("ForDecision") != std::string::npos);
        tie_word_embeddings = get_bool(js, "tie_word_embeddings", false, base);
        if (!tie_word_embeddings) tie_word_embeddings = get_bool(js, "tie_word_embeddings", false, 0);
        head_dim            = get_int(js, "head_dim", 0, base);
        if (head_dim <= 0 && num_attention_heads > 0) head_dim = hidden_size / num_attention_heads;
        rot_dim = (int)std::round(head_dim * partial_rotary_factor);
        if (rot_dim <= 0 || rot_dim > head_dim) rot_dim = head_dim;

        // Hybrid DeltaNet fields (Qwen3.5 family)
        lin_nk = get_int(js, "linear_num_key_heads", 0, base);
        lin_nv = get_int(js, "linear_num_value_heads", 0, base);
        lin_kd = get_int(js, "linear_key_head_dim", 128, base);
        lin_vd = get_int(js, "linear_value_head_dim", 128, base);
        lin_conv = get_int(js, "linear_conv_kernel_dim", 4, base);
        full_attention_interval = get_int(js, "full_attention_interval", 1, base);
        has_deltanet = (lin_nk > 0 && lin_nv > 0 && full_attention_interval > 1);
        n_lin_layers = 0; n_full_layers = 0;
        for (int li = 0; li < num_hidden_layers; ++li) {
            if (is_linear_layer(li)) n_lin_layers++; else n_full_layers++;
        }

        // MoE fields (Qwen3.5-MoE, Qwen3-MoE, GLM-4.5-Air, DeepSeek, Mixtral, etc.)
        num_experts = get_int(js, "num_experts",
                              get_int(js, "num_local_experts",
                                      get_int(js, "n_routed_experts", 0, base), base), base);
        num_experts_per_tok = get_int(js, "num_experts_per_tok", 2, base);
        moe_intermediate_size = get_int(js, "moe_intermediate_size", 0, base);
        shared_expert_intermediate_size = get_int(js, "shared_expert_intermediate_size", 0, base);
        first_k_dense_replace = get_int(js, "first_k_dense_replace", 0, base);
        norm_topk_prob = get_bool(js, "norm_topk_prob", true, base);
        routed_scaling_factor = (float)get_double(js, "routed_scaling_factor", 1.0, base);
        int n_sh_exp = get_int(js, "n_shared_experts", 0, base);
        if (shared_expert_intermediate_size <= 0 && n_sh_exp > 0 && moe_intermediate_size > 0) {
            shared_expert_intermediate_size = n_sh_exp * moe_intermediate_size;
        }
        is_moe = (num_experts > 1 && (moe_intermediate_size > 0 || intermediate_size > 0));
        if (is_moe) {
            if (moe_intermediate_size <= 0) moe_intermediate_size = intermediate_size;
            if (intermediate_size <= 0) intermediate_size = std::max(moe_intermediate_size, shared_expert_intermediate_size);
        }
        if (model_type.find("glm4_moe") != std::string::npos || model_type.find("deepseek") != std::string::npos) {
            use_sigmoid_router = true;
        }
        if (model_type.find("qwen3_5") != std::string::npos) {
            one_plus_w_norm = true;
            has_q_gate = true;
            if (rope_theta <= 1e6f) rope_theta = 10000000.0f;
            if (partial_rotary_factor >= 0.99f) { partial_rotary_factor = 0.25f; rot_dim = (int)std::round(head_dim * 0.25f); }
        } else if (model_type.find("gemma4") != std::string::npos) {
            one_plus_w_norm = false; // Gemma 4 uses direct *w RMSNorm!
            embed_scale = std::sqrt((float)hidden_size);
            has_v_norm = true;
            attn_scale_override = 1.0f;
            has_post_norms = true;
        } else if (model_type.find("gemma") != std::string::npos) {
            one_plus_w_norm = true; // Gemma 2/3 use (1+w) RMSNorm
            embed_scale = std::sqrt((float)hidden_size);
        }

        bos_token_id  = get_int(js, "bos_token_id", -1, 0);
        eos_token_ids = get_int_or_list(js, "eos_token_id", 0);

        // Also check generation_config.json for additional EOS IDs (e.g. <|im_end|>, <|eot_id|>)
        std::string gjs = read_file_str(model_dir + "/generation_config.json");
        if (!gjs.empty()) {
            for (int id : get_int_or_list(gjs, "eos_token_id", 0)) {
                bool dup = false;
                for (int e : eos_token_ids) if (e == id) dup = true;
                if (!dup) eos_token_ids.push_back(id);
            }
        }
        // Model-agnostic thinking-template detection from chat_template in tokenizer_config.json
        std::string tcjs = read_file_str(model_dir + "/tokenizer_config.json");
        size_t ctp = 0;
        if (!tcjs.empty() && find_key(tcjs, "chat_template", ctp) && tcjs[ctp] == '"') {
            size_t cte = ctp + 1;
            while (cte < tcjs.size()) {
                if (tcjs[cte] == '\\') { cte += 2; continue; }
                if (tcjs[cte] == '"') break;
                ++cte;
            }
            std::string tmpl = tcjs.substr(ctp + 1, cte - ctp - 1);
            supports_thinking = (tmpl.find("<think>") != std::string::npos);
        } else {
            supports_thinking = (model_type.find("qwen3_5") != std::string::npos);
        }
        if (eos_token_ids.empty()) eos_token_ids.push_back(2);

        // Parse decision.json sidecar if present (NVIDIA Nemotron-3.5-Decision / Transformers DecisionMixin)
        std::string djs = read_file_str(model_dir + "/decision.json");
        if (!djs.empty()) {
            is_decision_model = true;
            is_causal = false;
            readout_token_id   = get_int(djs, "readout_token_id", 100, 0);
            state_end_token_id = get_int(djs, "state_end_token_id", -1, 0);
            decision_attention_layout = get_str(djs, "decision_attention_layout", "state_sees_own_question", 0);
            size_t lp = 0;
            if (find_key(djs, "labels", lp, 0)) {
                dec_labels_choice = get_str_list(djs, "choice", lp);
                dec_labels_score  = get_str_list(djs, "score",  lp);
                dec_labels_noul   = get_str_list(djs, "noul",   lp);
            }
            size_t tp = 0;
            if (find_key(djs, "temperature", tp, 0)) {
                dec_temp_choice = (float)get_double(djs, "choice", 1.0, tp);
                dec_temp_score  = (float)get_double(djs, "score",  1.0, tp);
                dec_temp_noul   = (float)get_double(djs, "noul",   1.0, tp);
            }
        }
        if (dec_labels_noul.empty()) dec_labels_noul = {"A", "B"};
        if (dec_labels_choice.empty()) {
            for (char c = 'A'; c <= 'Z'; ++c) dec_labels_choice.push_back(std::string(1, c));
        }
        if (dec_labels_score.empty()) dec_labels_score = dec_labels_choice;

        return (hidden_size > 0 && num_hidden_layers > 0 && num_attention_heads > 0 && vocab_size > 0);
    }
};

} // namespace orochi
