#pragma once
// glm53_config_and_math.hpp — Pure C++17 GLM-5.3-Flash (321B-A18B, `glm5-next`) Architecture Spec,
// GGUF Metadata Parser, Tensor Schema Validator, Chat Template, and Exact Math Primitives.
//
// Zero Vulkan / platform-specific dependencies so this header compiles and runs identically
// inside the Pure Vulkan 1.2 + AVX-512 engine (`tiered_glm53_engine.hpp`) AND standalone
// cross-platform unit tests (`tests/test_glm53_flash_math.cpp`).
//
// Verified live against:
//   - https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/config.json (`Glm5NextForConditionalGeneration`)
//   - https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF (`general.architecture = "glm5-next"`)
//   - upstream ggml-org/llama.cpp `src/models/glm5-next.cpp`, `src/llama-graph.cpp`, `ggml/src/ggml-cpu/ops.cpp`

#include "os_io_compat.hpp"
#include "tiered_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX512F__) || defined(__F16C__)
#include <immintrin.h>
#endif

namespace orochi::glm53 {

// Verified GLM-5.3-Flash (321.3B total, ~18B active) hyperparameters from zai-org/GLM-5.3-Flash + unsloth GGUF
struct Glm53Config {
    std::string arch = "glm5-next";
    int block_count = 46;                 // 45 trunk layers (blk.0..44) + 1 NextN/MTP layer (blk.45)
    int nextn_predict_layers = 1;         // blk.45 is MTP draft block (not part of trunk)
    int n_layer = 45;                     // trunk layers: 34 KDA + 11 NoPE-MLA (DSA)
    int leading_dense = 3;                // blk.0, blk.1, blk.2 use dense SwiGLU FFN (12288)
    int context_length = 1048576;         // 1M native context
    int n_embd = 4096;
    int n_ff_dense = 12288;
    int n_ff_exp = 2048;
    int n_ff_shexp = 2048;
    int n_expert_shared = 1;
    int n_expert = 288;
    int n_expert_used = 8;
    int n_group = 1;
    int topk_group = 1;
    int expert_gating_func = 2;           // 2 = SIGMOID (LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID)
    float routed_scaling_factor = 2.5f;
    bool norm_topk_prob = true;

    // Clamped SwiGLU (per-layer arrays in GGUF; default 10.0 across all layers)
    float swiglu_limit_default = 10.0f;
    std::vector<float> swiglu_clamp_exp;
    std::vector<float> swiglu_clamp_shexp;

    // Hybrid layer schedule: head_count_kv[il] == 0 -> KDA linear attention; == 1 -> NoPE-MLA (DSA)
    // Default GLM-5.3-Flash: DSA at {3,7,11,15,19,23,27,31,35,39,43} (11 layers), KDA at other 34 layers
    std::vector<int> head_count_kv;       // length block_count (46)

    // KDA (Kimi Delta Attention) Linear Attention (34 trunk layers)
    int n_head = 64;
    int kda_head_dim = 128;               // d_inner = 64 * 128 = 8192
    int ssm_conv_kernel = 4;
    float kda_gate_lower_bound = -5.0f;   // gate_lower_bound * sigmoid(-(g_lin * ssm_a))

    // NoPE Multi-Head Latent Attention (11 trunk layers)
    int q_lora_rank = 1536;
    int kv_lora_rank = 512;
    int key_length = 512;                 // pure compressed latent (NO k_pe!)
    int value_length = 512;
    int qk_head_dim = 256;                // key_length_mla = 256 (all NoPE)
    int qk_rope_dim = 0;                  // mla_use_nope = true, rope.dimension_count = 0
    int v_head_dim = 256;                 // value_length_mla = 256

    // K-Pool DeepSeek Sparse Attention (DSA) Lightning Indexer
    int indexer_n_head = 32;
    int indexer_head_dim = 128;
    int indexer_top_k = 2048;             // 512 pools * 4 tokens/pool
    int indexer_kpool = 4;
    bool indexer_kpool_select_tail = true;
    std::vector<int> indexer_is_full;     // 1 = full indexer (all 11 DSA layers in GLM-5.3-Flash)

    // Manifold-Constrained Hyper-Connections (mHC-4)
    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;

    // Norms
    float rms_eps = 1e-5f;                // attention.layer_norm_rms_epsilon
    float layer_norm_eps = 1e-6f;         // attention.layer_norm_epsilon (used by indexer.k_norm)

    // Tokenizer / Vocabulary
    int n_vocab = 154880;
    int bos_id = 154822;                  // <sop>
    int eos_id = 154820;                  // <|endoftext|>
    int pad_id = 154820;                  // <|endoftext|>
    int eot_id = 154827;                  // <|user|>
    int eom_id = 154829;                  // <|observation|>

    void init_default_schedules() {
        if ((int)head_count_kv.size() < n_layer) {
            head_count_kv.assign(std::max(block_count, n_layer), 0);
            for (int il = 3; il < n_layer; il += 4) head_count_kv[il] = 1;
            if (block_count > n_layer) head_count_kv[n_layer] = 1; // blk.45 MTP is DSA
        }
        if ((int)swiglu_clamp_exp.size() < n_layer) {
            swiglu_clamp_exp.assign(std::max(block_count, n_layer), swiglu_limit_default);
        }
        if ((int)swiglu_clamp_shexp.size() < n_layer) {
            swiglu_clamp_shexp = swiglu_clamp_exp;
        }
        if ((int)indexer_is_full.size() < n_layer) {
            indexer_is_full.assign(n_layer, 1);
        }
    }

    int kda_d_inner() const { return n_head * kda_head_dim; }         // 8192
    int hc_mix_dim() const { return (2 + hc_mult) * hc_mult; }        // 24
    int indexer_top_pools() const { return (indexer_kpool > 0) ? (indexer_top_k / indexer_kpool) : 0; } // 512
    int max_sparse_sel() const {
        return indexer_top_k + (indexer_kpool_select_tail ? std::max(0, indexer_kpool - 1) : 0); // 2051
    }

    float mla_kq_scale() const {
        return 1.0f / std::sqrt((float)qk_head_dim); // 1 / sqrt(256) = 0.0625
    }

    float kda_q_scale() const {
        return 1.0f / std::sqrt((float)kda_head_dim); // 1 / sqrt(128) = 0.0883883476
    }

    float indexer_weight_scale() const {
        return 1.0f / std::sqrt((float)(indexer_head_dim * indexer_n_head)); // 1 / 64.0
    }

    bool is_kda_layer(int il) const {
        if (il < 0 || il >= n_layer) return false;
        if (il < (int)head_count_kv.size()) return head_count_kv[il] == 0;
        return ((il + 1) % 4) != 0;
    }

    bool is_dsa_layer(int il) const {
        return il >= 0 && il < n_layer && !is_kda_layer(il);
    }

    bool is_dense_layer(int il) const {
        return il >= 0 && il < leading_dense;
    }

    bool is_moe_layer(int il) const {
        return il >= leading_dense && il < n_layer;
    }

    bool is_indexer_full(int il) const {
        if (il < 0 || il >= n_layer) return true;
        if (il < (int)indexer_is_full.size()) return indexer_is_full[il] != 0;
        return true;
    }

    float exp_swiglu_limit(int il) const {
        if (il >= 0 && il < (int)swiglu_clamp_exp.size()) return swiglu_clamp_exp[il];
        return swiglu_limit_default;
    }

    float shexp_swiglu_limit(int il) const {
        if (il >= 0 && il < (int)swiglu_clamp_shexp.size()) return swiglu_clamp_shexp[il];
        return exp_swiglu_limit(il);
    }

    int count_kda_layers() const {
        int c = 0;
        for (int il = 0; il < n_layer; ++il) if (is_kda_layer(il)) ++c;
        return c;
    }

    int count_dsa_layers() const {
        return n_layer - count_kda_layers();
    }
};

struct Glm53TensorExpectation {
    std::string name;
    std::vector<int64_t> dims; // GGML order: [ne0, ne1, ...]
    bool required = true;
};

// Build exact expected GGUF tensor manifest for trunk layers 0..n_layer-1
inline std::vector<Glm53TensorExpectation> expected_glm53_tensors(const Glm53Config& cfg) {
    std::vector<Glm53TensorExpectation> out;
    out.reserve((size_t)cfg.n_layer * 32 + 4);

    out.push_back({"token_embd.weight",  {cfg.n_embd, cfg.n_vocab}, true});
    out.push_back({"output_norm.weight", {cfg.n_embd}, true});
    out.push_back({"output.weight",      {cfg.n_embd, cfg.n_vocab}, false});

    const int64_t hc         = cfg.hc_mult;
    const int64_t hc_mix_dim = cfg.hc_mix_dim();                          // 24
    const int64_t d_inner    = cfg.kda_d_inner();                         // 8192
    const int64_t q_out_dim  = (int64_t)cfg.n_head * cfg.qk_head_dim;     // 16384
    const int64_t v_out_dim  = (int64_t)cfg.n_head * cfg.v_head_dim;      // 16384
    const int64_t sh_ff      = (int64_t)cfg.n_ff_shexp * cfg.n_expert_shared;

    for (int il = 0; il < cfg.n_layer; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";

        // Pre-norms & mHC-4 hyper-connection weights
        out.push_back({p + "attn_norm.weight",      {cfg.n_embd}, true});
        out.push_back({p + "ffn_norm.weight",       {cfg.n_embd}, true});
        out.push_back({p + "hc_attn_fn.weight",     {hc * cfg.n_embd, hc_mix_dim}, true});
        out.push_back({p + "hc_attn_base.weight",   {hc_mix_dim}, true});
        out.push_back({p + "hc_attn_scale.weight",  {3}, true});
        out.push_back({p + "hc_ffn_fn.weight",      {hc * cfg.n_embd, hc_mix_dim}, true});
        out.push_back({p + "hc_ffn_base.weight",    {hc_mix_dim}, true});
        out.push_back({p + "hc_ffn_scale.weight",   {3}, true});

        if (cfg.is_kda_layer(il)) {
            // KDA linear attention tensors
            out.push_back({p + "attn_q.weight",         {cfg.n_embd, d_inner}, true});
            out.push_back({p + "attn_k.weight",         {cfg.n_embd, d_inner}, true});
            out.push_back({p + "attn_v.weight",         {cfg.n_embd, d_inner}, true});
            out.push_back({p + "ssm_conv1d_q.weight",   {cfg.ssm_conv_kernel, 1, d_inner}, true});
            out.push_back({p + "ssm_conv1d_k.weight",   {cfg.ssm_conv_kernel, 1, d_inner}, true});
            out.push_back({p + "ssm_conv1d_v.weight",   {cfg.ssm_conv_kernel, 1, d_inner}, true});
            out.push_back({p + "ssm_f_a.weight",        {cfg.n_embd, cfg.kda_head_dim}, true});
            out.push_back({p + "ssm_f_b.weight",        {cfg.kda_head_dim, d_inner}, true});
            out.push_back({p + "ssm_beta.weight",       {cfg.n_embd, cfg.n_head}, true});
            out.push_back({p + "ssm_a",                 {cfg.n_head}, true});
            out.push_back({p + "ssm_dt.bias",           {d_inner}, true});
            out.push_back({p + "ssm_g_a.weight",        {cfg.n_embd, cfg.kda_head_dim}, true});
            out.push_back({p + "ssm_g_b.weight",        {cfg.kda_head_dim, d_inner}, true});
            out.push_back({p + "ssm_norm.weight",       {cfg.kda_head_dim}, true});
            out.push_back({p + "attn_output.weight",    {d_inner, cfg.n_embd}, true});
        } else {
            // NoPE-MLA tensors
            out.push_back({p + "attn_q_a.weight",       {cfg.n_embd, cfg.q_lora_rank}, true});
            out.push_back({p + "attn_q_a_norm.weight",  {cfg.q_lora_rank}, true});
            out.push_back({p + "attn_q_b.weight",       {cfg.q_lora_rank, q_out_dim}, true});
            out.push_back({p + "attn_kv_a_mqa.weight",  {cfg.n_embd, cfg.kv_lora_rank}, true});
            out.push_back({p + "attn_kv_a_norm.weight", {cfg.kv_lora_rank}, true});
            out.push_back({p + "attn_k_b.weight",       {cfg.qk_head_dim, cfg.kv_lora_rank, cfg.n_head}, true});
            out.push_back({p + "attn_v_b.weight",       {cfg.kv_lora_rank, cfg.v_head_dim, cfg.n_head}, true});
            out.push_back({p + "attn_output.weight",    {v_out_dim, cfg.n_embd}, true});

            // K-Pool DSA Lightning Indexer tensors
            bool req_idx = cfg.is_indexer_full(il);
            out.push_back({p + "indexer.attn_q_b.weight",          {cfg.q_lora_rank, (int64_t)cfg.indexer_n_head * cfg.indexer_head_dim}, req_idx});
            out.push_back({p + "indexer.attn_k.weight",            {cfg.n_embd, cfg.indexer_head_dim}, req_idx});
            out.push_back({p + "indexer.k_norm.weight",            {cfg.indexer_head_dim}, req_idx});
            out.push_back({p + "indexer.k_norm.bias",              {cfg.indexer_head_dim}, req_idx});
            out.push_back({p + "indexer.proj.weight",              {cfg.n_embd, cfg.indexer_n_head}, req_idx});
            out.push_back({p + "indexer_compressor_gate.weight",   {cfg.n_embd, cfg.indexer_head_dim}, req_idx});
            out.push_back({p + "indexer_compressor_ape.weight",    {cfg.indexer_head_dim, cfg.indexer_kpool}, req_idx});
        }

        // FFN / MoE tensors
        if (cfg.is_dense_layer(il)) {
            out.push_back({p + "ffn_gate.weight", {cfg.n_embd, cfg.n_ff_dense}, true});
            out.push_back({p + "ffn_up.weight",   {cfg.n_embd, cfg.n_ff_dense}, true});
            out.push_back({p + "ffn_down.weight", {cfg.n_ff_dense, cfg.n_embd}, true});
        } else {
            out.push_back({p + "ffn_gate_inp.weight",   {cfg.n_embd, cfg.n_expert}, true});
            out.push_back({p + "exp_probs_b.bias",      {cfg.n_expert}, true});
            out.push_back({p + "ffn_gate_exps.weight",  {cfg.n_embd, cfg.n_ff_exp, cfg.n_expert}, true});
            out.push_back({p + "ffn_up_exps.weight",    {cfg.n_embd, cfg.n_ff_exp, cfg.n_expert}, true});
            out.push_back({p + "ffn_down_exps.weight",  {cfg.n_ff_exp, cfg.n_embd, cfg.n_expert}, true});
            out.push_back({p + "ffn_gate_shexp.weight", {cfg.n_embd, sh_ff}, true});
            out.push_back({p + "ffn_up_shexp.weight",   {cfg.n_embd, sh_ff}, true});
            out.push_back({p + "ffn_down_shexp.weight", {sh_ff, cfg.n_embd}, true});
        }
    }
    return out;
}

inline bool validate_glm53_tensor_shapes(const Glm53Config& cfg,
                                         const std::unordered_map<std::string, std::vector<int64_t>>& found_dims,
                                         std::string* err_out = nullptr) {
    auto expected = expected_glm53_tensors(cfg);
    for (const auto& exp : expected) {
        auto it = found_dims.find(exp.name);
        if (it == found_dims.end()) {
            if (exp.required) {
                if (err_out) *err_out = "Missing required GLM-5.3-Flash tensor: " + exp.name;
                return false;
            }
            continue;
        }
        // Tolerate optional trailing dim==1 on conv1d weights ({4,1,8192,1} vs {4,1,8192})
        auto dims = it->second;
        while (dims.size() > exp.dims.size() && dims.back() == 1) dims.pop_back();
        if (dims != exp.dims) {
            if (err_out) *err_out = "Shape mismatch on " + exp.name;
            return false;
        }
    }
    return true;
}

// Standalone GGUF v3 header parser for `glm5-next.*` metadata (shard 0)
inline bool parse_glm53_gguf_meta(const std::string& shard0_path, Glm53Config& cfg) {
    FILE* fp = std::fopen(shard0_path.c_str(), "rb");
    if (!fp) return false;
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
        if (t == 4)  { uint32_t v = 0; rd_exact(&v, 4, 1); return v; }
        if (t == 5)  { int32_t  v = 0; rd_exact(&v, 4, 1); return (uint64_t)v; }
        if (t == 10) { uint64_t v = 0; rd_exact(&v, 8, 1); return v; }
        if (t == 11) { int64_t  v = 0; rd_exact(&v, 8, 1); return (uint64_t)v; }
        if (t == 7)  { uint8_t  v = 0; rd_exact(&v, 1, 1); return v; }
        if (t == 2)  { uint16_t v = 0; rd_exact(&v, 2, 1); return v; }
        if (t == 0)  { uint8_t  v = 0; rd_exact(&v, 1, 1); return v; }
        skip_val(t); return 0;
    };
    auto rd_f32_any = [&](uint32_t t) -> float {
        if (t == 6)  { float  v = 0; rd_exact(&v, 4, 1); return v; }
        if (t == 12) { double v = 0; rd_exact(&v, 8, 1); return (float)v; }
        return (float)(int64_t)rd_u64_any(t);
    };
    auto rd_int_or_arr = [&](uint32_t vt, std::vector<int>& dst) {
        dst.clear();
        if (vt == 9) {
            uint32_t et = 0; uint64_t ln = 0;
            rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
            dst.reserve((size_t)ln);
            for (uint64_t i = 0; i < ln && io_ok; ++i) dst.push_back((int)(int64_t)rd_u64_any(et));
        } else {
            dst.push_back((int)(int64_t)rd_u64_any(vt));
        }
    };
    auto rd_f32_or_arr = [&](uint32_t vt, std::vector<float>& dst) {
        dst.clear();
        if (vt == 9) {
            uint32_t et = 0; uint64_t ln = 0;
            rd_exact(&et, 4, 1); rd_exact(&ln, 8, 1);
            dst.reserve((size_t)ln);
            for (uint64_t i = 0; i < ln && io_ok; ++i) dst.push_back(rd_f32_any(et));
        } else {
            dst.push_back(rd_f32_any(vt));
        }
    };

    cfg.head_count_kv.clear();
    cfg.swiglu_clamp_exp.clear();
    cfg.swiglu_clamp_shexp.clear();
    cfg.indexer_is_full.clear();
    bool saw_nextn = false;
    bool saw_shexp_ff = false;

    for (uint64_t i = 0; i < n_kv && io_ok; ++i) {
        std::string k = rd_str();
        uint32_t vt = 0; rd_exact(&vt, 4, 1);
        if      (k == "general.architecture" && vt == 8)                           cfg.arch = rd_str();
        else if (k == "glm5-next.block_count")                                     cfg.block_count = (int)rd_u64_any(vt);
        else if (k == "glm5-next.nextn_predict_layers")                            { cfg.nextn_predict_layers = (int)rd_u64_any(vt); saw_nextn = true; }
        else if (k == "glm5-next.leading_dense_block_count")                       cfg.leading_dense = (int)rd_u64_any(vt);
        else if (k == "glm5-next.context_length")                                  cfg.context_length = (int)rd_u64_any(vt);
        else if (k == "glm5-next.embedding_length")                                cfg.n_embd = (int)rd_u64_any(vt);
        else if (k == "glm5-next.feed_forward_length")                             cfg.n_ff_dense = (int)rd_u64_any(vt);
        else if (k == "glm5-next.expert_feed_forward_length") {
            std::vector<int> v; rd_int_or_arr(vt, v);
            if (!v.empty()) cfg.n_ff_exp = v[0];
        }
        else if (k == "glm5-next.expert_shared_feed_forward_length")               { cfg.n_ff_shexp = (int)rd_u64_any(vt); saw_shexp_ff = true; }
        else if (k == "glm5-next.expert_shared_count")                             cfg.n_expert_shared = (int)rd_u64_any(vt);
        else if (k == "glm5-next.expert_count")                                    cfg.n_expert = (int)rd_u64_any(vt);
        else if (k == "glm5-next.expert_used_count")                               cfg.n_expert_used = (int)rd_u64_any(vt);
        else if (k == "glm5-next.expert_group_count")                              cfg.n_group = (int)rd_u64_any(vt);
        else if (k == "glm5-next.expert_group_used_count")                         cfg.topk_group = (int)rd_u64_any(vt);
        else if (k == "glm5-next.expert_gating_func")                              cfg.expert_gating_func = (int)rd_u64_any(vt);
        else if (k == "glm5-next.expert_weights_scale")                            cfg.routed_scaling_factor = rd_f32_any(vt);
        else if (k == "glm5-next.expert_weights_norm")                             cfg.norm_topk_prob = (rd_u64_any(vt) != 0);
        else if (k == "glm5-next.swiglu_clamp_exp")                                rd_f32_or_arr(vt, cfg.swiglu_clamp_exp);
        else if (k == "glm5-next.swiglu_clamp_shexp")                              rd_f32_or_arr(vt, cfg.swiglu_clamp_shexp);
        else if (k == "glm5-next.attention.head_count")                            cfg.n_head = (int)rd_u64_any(vt);
        else if (k == "glm5-next.attention.head_count_kv")                         rd_int_or_arr(vt, cfg.head_count_kv);
        else if (k == "glm5-next.attention.q_lora_rank")                           cfg.q_lora_rank = (int)rd_u64_any(vt);
        else if (k == "glm5-next.attention.kv_lora_rank")                          cfg.kv_lora_rank = (int)rd_u64_any(vt);
        else if (k == "glm5-next.attention.key_length")                            cfg.key_length = (int)rd_u64_any(vt);
        else if (k == "glm5-next.attention.value_length")                          cfg.value_length = (int)rd_u64_any(vt);
        else if (k == "glm5-next.attention.key_length_mla")                        cfg.qk_head_dim = (int)rd_u64_any(vt);
        else if (k == "glm5-next.attention.value_length_mla")                      cfg.v_head_dim = (int)rd_u64_any(vt);
        else if (k == "glm5-next.rope.dimension_count")                            cfg.qk_rope_dim = (int)rd_u64_any(vt);
        else if (k == "glm5-next.attention.layer_norm_rms_epsilon")                cfg.rms_eps = rd_f32_any(vt);
        else if (k == "glm5-next.attention.layer_norm_epsilon")                    cfg.layer_norm_eps = rd_f32_any(vt);
        else if (k == "glm5-next.ssm.conv_kernel")                                 cfg.ssm_conv_kernel = (int)rd_u64_any(vt);
        else if (k == "glm5-next.kda.head_dim")                                    cfg.kda_head_dim = (int)rd_u64_any(vt);
        else if (k == "glm5-next.kda.gate_lower_bound")                            cfg.kda_gate_lower_bound = rd_f32_any(vt);
        else if (k == "glm5-next.attention.indexer.head_count")                    cfg.indexer_n_head = (int)rd_u64_any(vt);
        else if (k == "glm5-next.attention.indexer.key_length")                    cfg.indexer_head_dim = (int)rd_u64_any(vt);
        else if (k == "glm5-next.attention.indexer.top_k")                         cfg.indexer_top_k = (int)rd_u64_any(vt);
        else if (k == "glm5-next.attention.indexer.kpool")                         cfg.indexer_kpool = (int)rd_u64_any(vt);
        else if (k == "glm5-next.attention.indexer.kpool_select_tail")             cfg.indexer_kpool_select_tail = (rd_u64_any(vt) != 0);
        else if (k == "glm5-next.attention.indexer.types")                         rd_int_or_arr(vt, cfg.indexer_is_full);
        else if (k == "glm5-next.hyper_connection.count")                          cfg.hc_mult = (int)rd_u64_any(vt);
        else if (k == "glm5-next.hyper_connection.sinkhorn_iterations")            cfg.hc_sinkhorn_iters = (int)rd_u64_any(vt);
        else if (k == "glm5-next.hyper_connection.epsilon")                        cfg.hc_eps = rd_f32_any(vt);
        else if (k == "glm5-next.vocab_size")                                      cfg.n_vocab = (int)rd_u64_any(vt);
        else if (k == "tokenizer.ggml.bos_token_id")                               cfg.bos_id = (int)rd_u64_any(vt);
        else if (k == "tokenizer.ggml.eos_token_id")                               cfg.eos_id = (int)rd_u64_any(vt);
        else if (k == "tokenizer.ggml.padding_token_id")                           cfg.pad_id = (int)rd_u64_any(vt);
        else if (k == "tokenizer.ggml.eot_token_id")                               cfg.eot_id = (int)rd_u64_any(vt);
        else if (k == "tokenizer.ggml.eom_token_id")                               cfg.eom_id = (int)rd_u64_any(vt);
        else skip_val(vt);
    }
    std::fclose(fp);
    if (!saw_nextn) cfg.nextn_predict_layers = 0;
    if (!saw_shexp_ff) cfg.n_ff_shexp = cfg.n_ff_exp;
    cfg.n_layer = std::max(0, cfg.block_count - cfg.nextn_predict_layers);
    if (cfg.swiglu_clamp_exp.size() == 1 && cfg.block_count > 1) {
        cfg.swiglu_clamp_exp.assign(cfg.block_count, cfg.swiglu_clamp_exp[0]);
    }
    if (cfg.swiglu_clamp_shexp.empty() && !cfg.swiglu_clamp_exp.empty()) {
        cfg.swiglu_clamp_shexp = cfg.swiglu_clamp_exp;
    } else if (cfg.swiglu_clamp_shexp.size() == 1 && cfg.block_count > 1) {
        cfg.swiglu_clamp_shexp.assign(cfg.block_count, cfg.swiglu_clamp_shexp[0]);
    }
    cfg.init_default_schedules();
    return io_ok && (cfg.arch == "glm5-next");
}

// ---- Exact Mathematical Primitives (Runtime CPU/AVX-512 + Verification Reference) ----

static inline float fp16_to_f32_glm53(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
#endif
}

static inline uint16_t f32_to_fp16_glm53(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static inline void f32_to_fp16_vec_glm53(const float* src, uint16_t* dst, int n) {
    int i = 0;
#if defined(__F16C__)
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i*)(dst + i), h);
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_fp16_glm53(src[i]);
}

// Exact GGML SwiGLU clamp (`ggml_compute_forward_swiglu_clamp_f32` in llama.cpp):
//   gate = min(g, limit)         (upper clamp only!)
//   up   = clamp(u, -limit, limit)
//   out  = (gate / (1 + exp(-gate))) * up
static inline float swiglu_clamp_f32(float g, float u, float limit = 10.0f) {
    if (limit > 1e-6f) {
        g = std::min(g, limit);
        u = std::clamp(u, -limit, limit);
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

// RMSNorm: out[i] = x[i] / sqrt(mean(x^2) + eps) * (w ? w[i] : 1.0)
static inline void rms_norm_f32(const float* x, const float* w, float* out, int n, float eps = 1e-5f) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

// LayerNorm with weight + bias (used by indexer.k_norm with eps = 1e-6f)
static inline void layer_norm_f32(const float* x, const float* w, const float* b, float* out, int n, float eps = 1e-6f) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (double)x[i];
    double mean = sum / (double)n;
    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)x[i] - mean;
        var += d * d;
    }
    float inv = 1.0f / std::sqrt((float)(var / (double)n) + eps);
    for (int i = 0; i < n; ++i) {
        float y = (float)((double)x[i] - mean) * inv;
        out[i] = y * (w ? w[i] : 1.0f) + (b ? b[i] : 0.0f);
    }
}

// ---- Manifold-Constrained Hyper-Connections (mHC-4) Exact Reference ----
// Matches upstream `llama_model_glm5_next::graph::build_hc_pre / build_hc_sinkhorn / build_hc_post / build_hc_mean`
struct Mhc4MixState {
    float pre[4]  = {0.25f, 0.25f, 0.25f, 0.25f};
    float post[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float comb[16] = {}; // [dst + 4*src], doubly stochastic (rows & cols sum to ~1)
};

static inline void mhc4_compute_mixes(const float raw_mixes[24],
                                      const float hc_scale[3],
                                      const float hc_base[24],
                                      float hc_eps,
                                      int sinkhorn_iters,
                                      Mhc4MixState& out) {
    const float s_pre  = hc_scale[0];
    const float s_post = hc_scale[1];
    const float s_comb = hc_scale[2];

    for (int h = 0; h < 4; ++h) {
        float mp = raw_mixes[h] * s_pre + hc_base[h];
        float mq = raw_mixes[4 + h] * s_post + hc_base[4 + h];
        out.pre[h]  = 1.0f / (1.0f + std::exp(-mp)) + hc_eps;
        out.post[h] = 2.0f / (1.0f + std::exp(-mq));
    }

    float c[16];
    for (int i = 0; i < 16; ++i) {
        c[i] = raw_mixes[8 + i] * s_comb + hc_base[8 + i];
    }

    // Row softmax over dst=0..3 for each src=0..3, then + hc_eps
    for (int src = 0; src < 4; ++src) {
        int r = src * 4;
        float m = std::max(std::max(c[r], c[r + 1]), std::max(c[r + 2], c[r + 3]));
        float e0 = std::exp(c[r + 0] - m);
        float e1 = std::exp(c[r + 1] - m);
        float e2 = std::exp(c[r + 2] - m);
        float e3 = std::exp(c[r + 3] - m);
        float inv_s = 1.0f / (e0 + e1 + e2 + e3);
        c[r + 0] = e0 * inv_s + hc_eps;
        c[r + 1] = e1 * inv_s + hc_eps;
        c[r + 2] = e2 * inv_s + hc_eps;
        c[r + 3] = e3 * inv_s + hc_eps;
    }

    auto norm_cols = [&]() {
        for (int dst = 0; dst < 4; ++dst) {
            float cs = hc_eps + c[dst] + c[4 + dst] + c[8 + dst] + c[12 + dst];
            float ic = 1.0f / cs;
            c[dst] *= ic; c[4 + dst] *= ic; c[8 + dst] *= ic; c[12 + dst] *= ic;
        }
    };
    auto norm_rows = [&]() {
        for (int src = 0; src < 4; ++src) {
            int r = src * 4;
            float rs = hc_eps + c[r] + c[r + 1] + c[r + 2] + c[r + 3];
            float ir = 1.0f / rs;
            c[r] *= ir; c[r + 1] *= ir; c[r + 2] *= ir; c[r + 3] *= ir;
        }
    };

    norm_cols();
    const int iters = std::max(1, sinkhorn_iters);
    for (int it = 1; it < iters; ++it) {
        norm_rows();
        norm_cols();
    }
    std::memcpy(out.comb, c, sizeof(c));
}

// Collapse 4 streams [4 * H] with current sublayer's pre[4] -> cur[H]
static inline void mhc4_pre_collapse(const float* inpl_4h, const float pre[4], float* cur_h, int H) {
    const float* s0 = inpl_4h;
    const float* s1 = inpl_4h + H;
    const float* s2 = inpl_4h + 2 * H;
    const float* s3 = inpl_4h + 3 * H;
    for (int i = 0; i < H; ++i) {
        cur_h[i] = s0[i] * pre[0] + s1[i] * pre[1] + s2[i] * pre[2] + s3[i] * pre[3];
    }
}

// Update 4 streams: out[dst][i] = sub[i]*post[dst] + sum_{src=0..3} res[src][i]*comb[dst + 4*src]
static inline void mhc4_post_update(const float* sub_h, const float* res_4h,
                                    const float post[4], const float comb[16],
                                    float* out_4h, int H) {
    const float* r0 = res_4h;
    const float* r1 = res_4h + H;
    const float* r2 = res_4h + 2 * H;
    const float* r3 = res_4h + 3 * H;
    for (int dst = 0; dst < 4; ++dst) {
        float* o = out_4h + (size_t)dst * H;
        const float pd = post[dst];
        const float c0 = comb[dst + 0];
        const float c1 = comb[dst + 4];
        const float c2 = comb[dst + 8];
        const float c3 = comb[dst + 12];
        for (int i = 0; i < H; ++i) {
            o[i] = sub_h[i] * pd + r0[i] * c0 + r1[i] * c1 + r2[i] * c2 + r3[i] * c3;
        }
    }
}

// Final trunk collapse: build_hc_mean(inpL) = 0.25 * (s0 + s1 + s2 + s3)
static inline void mhc4_final_mean(const float* inpl_4h, float* out_h, int H) {
    const float* s0 = inpl_4h;
    const float* s1 = inpl_4h + H;
    const float* s2 = inpl_4h + 2 * H;
    const float* s3 = inpl_4h + 3 * H;
    for (int i = 0; i < H; ++i) {
        out_h[i] = 0.25f * (s0[i] + s1[i] + s2[i] + s3[i]);
    }
}

// ---- KDA (Kimi Delta Attention) Exact Reference Primitives ----

// FLA L2 norm (`build_gdn_l2_norm` with eps=1e-6): x / sqrt(sum(x^2) + eps)
static inline void kda_l2_norm_f32(const float* x, float* out, int dim, float eps = 1e-6f) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / std::sqrt((float)ss + eps);
    for (int i = 0; i < dim; ++i) out[i] = x[i] * inv;
}

// Exact KDA channel-wise log-decay gate `g[d]` for one head:
//   If gate_lower_bound > -inf (GLM-5.3-Flash: -5.0):
//     g[d] = gate_lower_bound * sigmoid(-( (g_lin[d] + dt_bias[d]) * ssm_a_h ))
//   Else:
//     g[d] = softplus(g_lin[d] + dt_bias[d]) * ssm_a_h
static inline float kda_decay_gate_f32(float g_lin, float dt_bias, float ssm_a_h, float gate_lower_bound = -5.0f) {
    float x = g_lin + dt_bias;
    if (std::isfinite(gate_lower_bound)) {
        float t = -(x * ssm_a_h);
        return gate_lower_bound / (1.0f + std::exp(-t));
    }
    float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
    return sp * ssm_a_h;
}

// Causal depthwise Conv1d (kernel K=4) + SiLU for one token, updating [C, 4] sliding state
static inline void kda_conv1d_step_f32(const float* x_in, const float* conv_w,
                                       float* conv_state, float* out, int C, int K = 4) {
    for (int c = 0; c < C; ++c) {
        float* st = conv_state + (size_t)c * K;
        const float* w = conv_w + (size_t)c * K;
        for (int k = 0; k < K - 1; ++k) st[k] = st[k + 1];
        st[K - 1] = x_in[c];
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += st[k] * w[k];
        out[c] = acc / (1.0f + std::exp(-acc)); // SiLU
    }
}

// Exact KDA recurrent step for ONE head (`head_dim = 128`):
//   state layout: S[i * D + j] = S[k_dim=i, v_dim=j]
//   1. Channel-wise decay along K axis: S[i, j] *= exp(g[i])
//   2. Prediction & delta update:
//        v_pred[j] = sum_i S[i, j] * k[i]
//        delta[j]  = beta * (v[j] - v_pred[j])
//        S[i, j]  += k[i] * delta[j]
//   3. Scaled readout:
//        out[j] = (sum_i S[i, j] * q[i]) / sqrt(D)
//   4. Output norm + sigmoid gate:
//        final[j] = RMSNorm(out, ssm_norm, rms_eps)[j] * sigmoid(g2[j])
static inline void kda_recurrent_head_step_f32(float* state_dd,
                                               const float* q_raw,
                                               const float* k_raw,
                                               const float* v_in,
                                               const float* g_log,
                                               float beta_sigmoid,
                                               const float* g2_raw,
                                               const float* ssm_norm_w,
                                               float* out_gated,
                                               int D = 128,
                                               float rms_eps = 1e-5f,
                                               float l2_eps = 1e-6f) {
    std::vector<float> qn(D), kn(D), eg(D), delta(D), raw_out(D), normed(D);
    kda_l2_norm_f32(q_raw, qn.data(), D, l2_eps);
    kda_l2_norm_f32(k_raw, kn.data(), D, l2_eps);
    for (int i = 0; i < D; ++i) eg[i] = std::exp(g_log[i]);

    // Decay K-rows: S[i, j] *= exp(g[i])
    for (int i = 0; i < D; ++i) {
        float decay_i = eg[i];
        float* row = state_dd + (size_t)i * D;
        for (int j = 0; j < D; ++j) row[j] *= decay_i;
    }

    // v_pred[j] = sum_i S[i, j] * k[i], delta[j] = beta * (v[j] - v_pred[j])
    for (int j = 0; j < D; ++j) {
        float vp = 0.0f;
        for (int i = 0; i < D; ++i) vp += state_dd[(size_t)i * D + j] * kn[i];
        delta[j] = beta_sigmoid * (v_in[j] - vp);
    }

    // Outer product update: S[i, j] += k[i] * delta[j]
    for (int i = 0; i < D; ++i) {
        float ki = kn[i];
        float* row = state_dd + (size_t)i * D;
        for (int j = 0; j < D; ++j) row[j] += ki * delta[j];
    }

    // Readout: raw_out[j] = (sum_i S[i, j] * q[i]) / sqrt(D)
    const float scale = 1.0f / std::sqrt((float)D);
    for (int j = 0; j < D; ++j) {
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) acc += state_dd[(size_t)i * D + j] * qn[i];
        raw_out[j] = acc * scale;
    }

    // RMSNorm(raw_out, ssm_norm_w) * sigmoid(g2)
    rms_norm_f32(raw_out.data(), ssm_norm_w, normed.data(), D, rms_eps);
    for (int j = 0; j < D; ++j) {
        float sg = 1.0f / (1.0f + std::exp(-g2_raw[j]));
        out_gated[j] = normed[j] * sg;
    }
}

// ---- K-Pool DSA Lightning Indexer Exact Primitives ----

// Compress a completed pool of `kpool` (4) tokens into one pooled key vector [dim=128]:
//   pk_block: [kpool, dim] (token indexer keys after LayerNorm)
//   pg_block: [kpool, dim] (token compressor gate outputs)
//   ape:      [kpool, dim] (GGML [128, 4] -> slot s at ape[s*dim + d])
//   For each channel d: probs = softmax_s(pg[s,d] + ape[s,d]); out[d] = sum_s probs[s] * pk[s,d]
static inline void kpool_compress_pool_f32(const float* pk_block,
                                           const float* pg_block,
                                           const float* ape,
                                           float* pooled_out,
                                           int dim = 128,
                                           int kpool = 4) {
    float logits[16];
    for (int d = 0; d < dim; ++d) {
        float mx = -1e30f;
        for (int s = 0; s < kpool; ++s) {
            float v = pg_block[(size_t)s * dim + d] + ape[(size_t)s * dim + d];
            logits[s] = v;
            if (v > mx) mx = v;
        }
        float sum_e = 0.0f;
        for (int s = 0; s < kpool; ++s) {
            logits[s] = std::exp(logits[s] - mx);
            sum_e += logits[s];
        }
        float inv = 1.0f / sum_e;
        float acc = 0.0f;
        for (int s = 0; s < kpool; ++s) {
            acc += (logits[s] * inv) * pk_block[(size_t)s * dim + d];
        }
        pooled_out[d] = acc;
    }
}

// Score one cached FP16 pooled key `pk_f16[128]` against `iq[32, 128]` & prescaled `iw[32]`:
//   score = sum_{h=0}^{n_head-1} ReLU(dot(iq[h], pk)) * iw[h]
static inline float kpool_score_one_f16(const uint16_t* pk_f16,
                                        const float* iq,
                                        const float* iw,
                                        int n_head = 32,
                                        int dim = 128) {
#if defined(__AVX512F__) && defined(__F16C__)
    if (dim == 128) {
        float s = 0.0f;
        __m512 k0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(pk_f16 +   0)));
        __m512 k1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(pk_f16 +  16)));
        __m512 k2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(pk_f16 +  32)));
        __m512 k3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(pk_f16 +  48)));
        __m512 k4 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(pk_f16 +  64)));
        __m512 k5 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(pk_f16 +  80)));
        __m512 k6 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(pk_f16 +  96)));
        __m512 k7 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(pk_f16 + 112)));
        for (int ih = 0; ih < n_head; ++ih) {
            const float* q = iq + (size_t)ih * 128;
            __m512 a0 = _mm512_mul_ps(k0, _mm512_loadu_ps(q +   0));
            __m512 a1 = _mm512_mul_ps(k1, _mm512_loadu_ps(q +  16));
            a0 = _mm512_fmadd_ps(k2, _mm512_loadu_ps(q +  32), a0);
            a1 = _mm512_fmadd_ps(k3, _mm512_loadu_ps(q +  48), a1);
            a0 = _mm512_fmadd_ps(k4, _mm512_loadu_ps(q +  64), a0);
            a1 = _mm512_fmadd_ps(k5, _mm512_loadu_ps(q +  80), a1);
            a0 = _mm512_fmadd_ps(k6, _mm512_loadu_ps(q +  96), a0);
            a1 = _mm512_fmadd_ps(k7, _mm512_loadu_ps(q + 112), a1);
            float d = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
            if (d > 0.0f) s += d * iw[ih];
        }
        return s;
    }
#endif
    alignas(64) float pkf[128];
    for (int j = 0; j < dim; ++j) pkf[j] = fp16_to_f32_glm53(pk_f16[j]);
    float s = 0.0f;
    for (int ih = 0; ih < n_head; ++ih) {
        const float* q = iq + (size_t)ih * dim;
        float d = 0.0f;
        for (int j = 0; j < dim; ++j) d += q[j] * pkf[j];
        if (d > 0.0f) s += d * iw[ih];
    }
    return s;
}

// Select causal KV positions via K-Pool Lightning Indexer:
//   - Scores `n_pools = seq_len / kpool` completed pools
//   - Picks top `n_top_pools = min(n_pools, top_k / kpool)` pools, expands each pool `p` to `{kpool*p .. kpool*p+kpool-1}`
//   - If `select_tail`, appends incomplete tail tokens `[n_pools*kpool .. seq_len-1]`
//   - Returns sorted ascending unique uint32 indices
static inline void kpool_select_topk_causal(const uint16_t* pooled_k_f16,
                                            int seq_len,
                                            const float* iq,
                                            const float* iw,
                                            int n_head,
                                            int dim,
                                            int top_k,
                                            int kpool,
                                            bool select_tail,
                                            std::vector<uint32_t>& out_indices) {
    out_indices.clear();
    if (seq_len <= 0 || kpool <= 0) return;
    const int n_pools     = seq_len / kpool;
    const int n_top_pools = top_k / kpool;
    if (n_pools <= n_top_pools) {
        out_indices.resize(seq_len);
        for (int t = 0; t < seq_len; ++t) out_indices[t] = (uint32_t)t;
        return;
    }

    std::vector<std::pair<float, uint32_t>> sc(n_pools);
    for (int p = 0; p < n_pools; ++p) {
        float s = kpool_score_one_f16(pooled_k_f16 + (size_t)p * dim, iq, iw, n_head, dim);
        sc[p] = {s, (uint32_t)p};
    }
    std::partial_sort(sc.begin(), sc.begin() + n_top_pools, sc.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });

    const int tail_start = n_pools * kpool;
    const int tail_len   = select_tail ? (seq_len - tail_start) : 0;
    out_indices.reserve((size_t)n_top_pools * kpool + (size_t)tail_len);
    for (int i = 0; i < n_top_pools; ++i) {
        uint32_t base = sc[i].second * (uint32_t)kpool;
        for (int s = 0; s < kpool; ++s) out_indices.push_back(base + (uint32_t)s);
    }
    for (int t = tail_start; t < tail_start + tail_len; ++t) {
        out_indices.push_back((uint32_t)t);
    }
    std::sort(out_indices.begin(), out_indices.end());
}

// ---- Exact GLM-5.3-Flash Sigmoid noaux_tc MoE Router (E=288, K=8, scale=2.5, norm_topk_prob=true) ----
static inline void route_glm53_noaux_tc(const Glm53Config& cfg,
                                        const float* rlog,
                                        const float* exp_probs_b,
                                        int& out_n,
                                        int* out_ids,
                                        float* out_wts) {
    const int NE  = cfg.n_expert;
    const int TK  = cfg.n_expert_used;
    const int NG  = std::max(1, cfg.n_group);
    const int TKG = std::max(1, std::min(NG, cfg.topk_group));

    std::vector<float> scores(NE);
    std::vector<float> choice(NE);
    for (int e = 0; e < NE; ++e) {
        float s = 1.0f / (1.0f + std::exp(-rlog[e]));
        scores[e] = s;
        choice[e] = s + (exp_probs_b ? exp_probs_b[e] : 0.0f);
    }

    std::vector<uint8_t> grp_ok(NG, 0);
    if (NG > 1 && TKG < NG && (NE % NG) == 0) {
        const int per_g = NE / NG;
        std::vector<std::pair<float, int>> gsc(NG);
        for (int g = 0; g < NG; ++g) {
            float m1 = -1e30f, m2 = -1e30f;
            const int base = g * per_g;
            for (int j = 0; j < per_g; ++j) {
                float v = choice[base + j];
                if (v >= m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
            gsc[g] = {m1 + m2, g};
        }
        std::partial_sort(gsc.begin(), gsc.begin() + TKG, gsc.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int i = 0; i < TKG; ++i) grp_ok[gsc[i].second] = 1;
    } else {
        std::fill(grp_ok.begin(), grp_ok.end(), 1);
    }

    const int per_g = (NE % NG == 0) ? (NE / NG) : NE;
    std::vector<std::pair<float, int>> cands;
    cands.reserve(NE);
    for (int g = 0; g < NG; ++g) {
        if (!grp_ok[g]) continue;
        const int base = g * per_g;
        const int end  = std::min(NE, base + per_g);
        for (int e = base; e < end; ++e) cands.push_back({choice[e], e});
    }

    int k_eff = std::min(TK, (int)cands.size());
    std::partial_sort(cands.begin(), cands.begin() + k_eff, cands.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });

    double sum = 0.0;
    for (int k = 0; k < k_eff; ++k) sum += (double)scores[cands[k].second];
    double norm_div = (cfg.norm_topk_prob && k_eff > 1) ? (sum + 1e-20) : 1.0;
    double mult = (double)cfg.routed_scaling_factor / norm_div;
    out_n = k_eff;
    for (int k = 0; k < k_eff; ++k) {
        int eid = cands[k].second;
        out_ids[k] = eid;
        out_wts[k] = (float)((double)scores[eid] * mult);
    }
}

// Exact GLM-5.3-Flash Chat Template (matches live `zai-org/GLM-5.3-Flash` tokenizer & unsloth GGUF)
inline std::string format_glm53_chat(const std::vector<std::pair<std::string, std::string>>& msgs,
                                     bool thinking = false) {
    std::string out = "[gMASK]<sop>";
    bool had_user = false;
    for (size_t i = 0; i < msgs.size(); ++i) {
        const std::string& role = msgs[i].first;
        const std::string& content = msgs[i].second;
        if (role == "system") {
            out += "<|system|>" + content + "\n";
        } else if (role == "user") {
            out += "<|user|>" + content;
            had_user = true;
        } else if (role == "assistant") {
            std::string vis = orochi::tiered::strip_think_blocks(content);
            out += "<|assistant|></think>" + vis;
        } else if (role == "tool") {
            if (i == 0 || msgs[i - 1].first != "tool") {
                out += "<|observation|>";
            }
            out += "<tool_response>" + content + "</tool_response>";
        }
    }
    if (!had_user) out += "<|user|>Hello!";
    out += thinking ? "<|assistant|><think>" : "<|assistant|></think>";
    return out;
}

inline bool is_glm53_stop_token(const Glm53Config& cfg, int tid) {
    return tid == cfg.eos_id || tid == cfg.eot_id || tid == cfg.eom_id;
}

// Exact GLM-5.3-Flash (321.3B) parameter & memory budget estimator
struct Glm53MemoryPlan {
    double dense_params_b = 0.0;
    double routed_params_b = 0.0;
    double mtp_params_b = 0.0;
    double total_params_b = 0.0;
    double kda_state_mib = 0.0;
    double kv_mla_mib = 0.0;
    double kv_kpool_ram_mib = 0.0;
    double expert_size_mb = 0.0;
    int total_routed_experts = 0;
};

inline Glm53MemoryPlan estimate_glm53_memory_plan(const Glm53Config& cfg, int ctx_len, double avg_bpw_experts) {
    Glm53MemoryPlan p;
    const double H = (double)cfg.n_embd;
    const int n_kda = cfg.count_kda_layers();
    const int n_dsa = cfg.count_dsa_layers();
    const double L_dense = (double)cfg.leading_dense;
    const double L_moe   = std::max(0.0, (double)cfg.n_layer - L_dense);
    const double d_in    = (double)cfg.kda_d_inner();

    // Per-layer KDA dense params: Q,K,V,O + f_a/f_b + g_a/g_b + beta + conv1d + mHC
    const double kda_per_layer =
        4.0 * H * d_in +
        2.0 * (H * cfg.kda_head_dim + (double)cfg.kda_head_dim * d_in) +
        H * cfg.n_head +
        3.0 * d_in * cfg.ssm_conv_kernel;

    // Per-layer NoPE-MLA + K-Pool Indexer dense params
    const double dsa_per_layer =
        H * cfg.q_lora_rank +
        (double)cfg.q_lora_rank * cfg.n_head * cfg.qk_head_dim +
        H * cfg.kv_lora_rank +
        (double)cfg.n_head * cfg.qk_head_dim * cfg.kv_lora_rank +
        (double)cfg.n_head * cfg.kv_lora_rank * cfg.v_head_dim +
        (double)cfg.n_head * cfg.v_head_dim * H +
        (double)cfg.q_lora_rank * cfg.indexer_n_head * cfg.indexer_head_dim +
        2.0 * H * cfg.indexer_head_dim + // attn_k + compressor_gate
        H * cfg.indexer_n_head;

    const double mhc_total = (double)cfg.n_layer * 2.0 * ((double)cfg.hc_mult * H * cfg.hc_mix_dim());
    const double dense_ffn = L_dense * 3.0 * H * cfg.n_ff_dense;
    const double shexp_ffn = L_moe * 3.0 * H * ((double)cfg.n_ff_shexp * cfg.n_expert_shared);
    const double routers   = L_moe * H * cfg.n_expert;
    const double embd_head = 2.0 * (double)cfg.n_vocab * H;

    const double dense_total =
        (double)n_kda * kda_per_layer +
        (double)n_dsa * dsa_per_layer +
        mhc_total + dense_ffn + shexp_ffn + routers + embd_head;

    const double per_exp_params = 3.0 * H * cfg.n_ff_exp;
    const double routed_total   = L_moe * (double)cfg.n_expert * per_exp_params;
    const double mtp_per_layer  = dsa_per_layer + (double)cfg.n_expert * per_exp_params
                                + 3.0 * H * ((double)cfg.n_ff_shexp * cfg.n_expert_shared)
                                + H * cfg.n_expert + 2.0 * H * H;
    const double mtp_total      = (double)std::max(0, cfg.nextn_predict_layers) * mtp_per_layer;

    p.dense_params_b  = dense_total / 1e9;
    p.routed_params_b = routed_total / 1e9;
    p.mtp_params_b    = mtp_total / 1e9;
    p.total_params_b  = (dense_total + routed_total + mtp_total) / 1e9;

    // Constant KDA state (FP32 S[64,128,128] + 3*conv[8192,4])
    const double kda_s_b = (double)n_kda * ((double)cfg.n_head * cfg.kda_head_dim * cfg.kda_head_dim +
                                            3.0 * d_in * cfg.ssm_conv_kernel) * 4.0;
    p.kda_state_mib = kda_s_b / (1024.0 * 1024.0);

    // NoPE-MLA FP16 KV: 512 FP16 = 1024 bytes/tok/DSA-layer
    p.kv_mla_mib = ((double)n_dsa * (double)ctx_len * (double)cfg.kv_lora_rank * 2.0) / (1024.0 * 1024.0);

    // K-Pool compressed pooled key cache in CPU RAM: (ctx/4) * 128 FP16 = 64 bytes/tok/DSA-layer!
    p.kv_kpool_ram_mib = ((double)n_dsa * (double)(ctx_len / std::max(1, cfg.indexer_kpool)) *
                          (double)cfg.indexer_head_dim * 2.0) / (1024.0 * 1024.0);

    p.expert_size_mb = (per_exp_params * avg_bpw_experts / 8.0) / (1024.0 * 1024.0);
    p.total_routed_experts = (int)(L_moe * cfg.n_expert);
    return p;
}

} // namespace orochi::glm53
