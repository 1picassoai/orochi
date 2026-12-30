#pragma once
// glm5_config_and_math.hpp — Pure C++17 GLM-5 (744B, `glm-dsa`) Architecture Spec,
// GGUF Metadata Parser, Tensor Schema Validator, Chat Template, and Exact Math Primitives.
//
// Zero Vulkan / platform-specific dependencies so this header compiles and runs identically
// inside the Pure Vulkan 1.2 + AVX-512 engine (`tiered_glm5_engine.hpp`) AND standalone
// cross-platform unit tests (`tests/test_glm5_loader_and_math.cpp`).
//
// Verified against live:
//   - https://huggingface.co/zai-org/GLM-5/raw/main/config.json (`GlmMoeDsaForCausalLM`)
//   - https://huggingface.co/unsloth/GLM-5-GGUF (`general.architecture = "glm-dsa"`)
//   - upstream ggml-org/llama.cpp `src/models/glm-dsa.cpp`

#include "os_io_compat.hpp"
#include "tiered_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX512F__) || defined(__F16C__)
#include <immintrin.h>
#endif

namespace orochi::glm5 {

// Verified GLM-5 (744B) hyperparameters from zai-org/GLM-5 config.json + unsloth/GLM-5-GGUF
struct Glm5Config {
    std::string arch = "glm-dsa";
    int block_count = 79;             // 78 trunk layers + 1 NextN/MTP layer (blk.78)
    int nextn_predict_layers = 1;     // blk.78 is MTP draft block (not part of trunk)
    int n_layer = 78;                 // trunk layers: blk.0 .. blk.77
    int leading_dense = 3;            // blk.0, blk.1, blk.2 use dense SwiGLU FFN (12288)
    int context_length = 202752;
    int n_embd = 6144;
    int n_ff_dense = 12288;
    int n_ff_exp = 2048;
    int n_expert_shared = 1;
    int n_expert = 256;
    int n_expert_used = 8;
    int n_group = 1;
    int topk_group = 1;
    int expert_gating_func = 2;       // 2 = SIGMOID (LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID)
    float routed_scaling_factor = 2.5f;
    bool norm_topk_prob = true;

    // Multi-Head Latent Attention (MLA)
    int n_head = 64;
    int n_head_kv = 1;
    int q_lora_rank = 2048;
    int kv_lora_rank = 512;
    int key_length = 576;             // kv_lora_rank (512) + qk_rope_dim (64)
    int value_length = 512;           // kv_lora_rank
    int qk_head_dim = 256;            // key_length_mla = qk_nope_dim (192) + qk_rope_dim (64)
    int qk_nope_dim = 192;
    int qk_rope_dim = 64;
    int v_head_dim = 256;             // value_length_mla

    // DeepSeek Sparse Attention (DSA) Lightning Indexer
    int indexer_n_head = 32;
    int indexer_head_dim = 128;       // [rope(64) | nope(64)]
    int indexer_top_k = 2048;

    // Norms & RoPE
    float rms_eps = 1e-5f;
    float rope_freq_base = 1000000.0f;
    bool rope_interleave = true;      // LLAMA_ROPE_TYPE_NORM (adjacent even/odd pairs)

    // Tokenizer / Vocabulary
    int n_vocab = 154880;
    int bos_id = 154822;              // <sop> / bos
    int eos_id = 154820;              // <|endoftext|>
    int pad_id = 154821;
    int eot_id = 154827;              // <|user|>
    int eom_id = 154829;              // <|observation|>

    float mla_kq_scale() const {
        return 1.0f / std::sqrt((float)qk_head_dim); // 1 / sqrt(256) = 0.0625
    }

    float indexer_weight_scale() const {
        return 1.0f / std::sqrt((float)(indexer_head_dim * indexer_n_head)); // 1 / 64.0
    }

    bool is_dense_layer(int il) const {
        return il >= 0 && il < leading_dense;
    }

    bool is_moe_layer(int il) const {
        return il >= leading_dense && il < n_layer;
    }
};

struct Glm5TensorExpectation {
    std::string name;
    std::vector<int64_t> dims; // GGML dimension order: [ne0, ne1, ...]
    bool required = true;
};

// Build exact expected GGUF tensor manifest for trunk layers 0..n_layer-1
inline std::vector<Glm5TensorExpectation> expected_glm5_tensors(const Glm5Config& cfg) {
    std::vector<Glm5TensorExpectation> out;
    out.reserve((size_t)cfg.n_layer * 20 + 4);

    out.push_back({"token_embd.weight",  {cfg.n_embd, cfg.n_vocab}, true});
    out.push_back({"output_norm.weight", {cfg.n_embd}, true});
    out.push_back({"output.weight",      {cfg.n_embd, cfg.n_vocab}, false}); // fallback to tied token_embd if absent

    const int64_t q_out_dim = (int64_t)cfg.n_head * cfg.qk_head_dim;       // 16384
    const int64_t v_out_dim = (int64_t)cfg.n_head * cfg.v_head_dim;        // 16384
    const int64_t kv_a_dim  = (int64_t)cfg.kv_lora_rank + cfg.qk_rope_dim; // 576
    const int64_t sh_ff     = (int64_t)cfg.n_ff_exp * cfg.n_expert_shared; // 2048

    for (int il = 0; il < cfg.n_layer; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";

        // MLA attention tensors
        out.push_back({p + "attn_norm.weight",      {cfg.n_embd}, true});
        out.push_back({p + "attn_q_a.weight",       {cfg.n_embd, cfg.q_lora_rank}, true});
        out.push_back({p + "attn_q_a_norm.weight",  {cfg.q_lora_rank}, true});
        out.push_back({p + "attn_q_b.weight",       {cfg.q_lora_rank, q_out_dim}, true});
        out.push_back({p + "attn_kv_a_mqa.weight",  {cfg.n_embd, kv_a_dim}, true});
        out.push_back({p + "attn_kv_a_norm.weight", {cfg.kv_lora_rank}, true});
        out.push_back({p + "attn_k_b.weight",       {cfg.qk_nope_dim, cfg.kv_lora_rank, cfg.n_head}, true});
        out.push_back({p + "attn_v_b.weight",       {cfg.kv_lora_rank, cfg.v_head_dim, cfg.n_head}, true});
        out.push_back({p + "attn_output.weight",    {v_out_dim, cfg.n_embd}, true});

        // DSA Lightning Indexer tensors (optional on dense/short-ctx if stripped, present on all 78 trunk layers of GLM-5)
        out.push_back({p + "indexer.attn_q_b.weight", {cfg.q_lora_rank, (int64_t)cfg.indexer_n_head * cfg.indexer_head_dim}, false});
        out.push_back({p + "indexer.attn_k.weight",   {cfg.n_embd, cfg.indexer_head_dim}, false});
        out.push_back({p + "indexer.k_norm.weight",   {cfg.indexer_head_dim}, false});
        out.push_back({p + "indexer.k_norm.bias",     {cfg.indexer_head_dim}, false});
        out.push_back({p + "indexer.proj.weight",     {cfg.n_embd, cfg.indexer_n_head}, false});

        // FFN / MoE tensors
        out.push_back({p + "ffn_norm.weight", {cfg.n_embd}, true});
        if (cfg.is_dense_layer(il)) {
            out.push_back({p + "ffn_gate.weight", {cfg.n_embd, cfg.n_ff_dense}, true});
            out.push_back({p + "ffn_up.weight",   {cfg.n_embd, cfg.n_ff_dense}, true});
            out.push_back({p + "ffn_down.weight", {cfg.n_ff_dense, cfg.n_embd}, true});
        } else {
            out.push_back({p + "ffn_gate_inp.weight",   {cfg.n_embd, cfg.n_expert}, true});
            out.push_back({p + "exp_probs_b.bias",      {cfg.n_expert}, false});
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

// Validate a tensor name -> GGML dims map against expected_glm5_tensors()
inline bool validate_glm5_tensor_shapes(const Glm5Config& cfg,
                                        const std::unordered_map<std::string, std::vector<int64_t>>& found_dims,
                                        std::string* err_out = nullptr) {
    auto expected = expected_glm5_tensors(cfg);
    for (const auto& exp : expected) {
        auto it = found_dims.find(exp.name);
        if (it == found_dims.end()) {
            if (exp.required) {
                if (err_out) *err_out = "Missing required GLM-5 tensor: " + exp.name;
                return false;
            }
            continue;
        }
        if (it->second != exp.dims) {
            if (err_out) {
                *err_out = "Shape mismatch on " + exp.name;
            }
            return false;
        }
    }
    return true;
}

// Standalone GGUF v3 header parser for `glm-dsa.*` metadata (shard 0)
inline bool parse_glm5_gguf_meta(const std::string& shard0_path, Glm5Config& cfg) {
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
        if (t == 4) { uint32_t v = 0; rd_exact(&v, 4, 1); return v; }
        if (t == 5) { int32_t v = 0; rd_exact(&v, 4, 1); return (uint64_t)v; }
        if (t == 10) { uint64_t v = 0; rd_exact(&v, 8, 1); return v; }
        if (t == 11) { int64_t v = 0; rd_exact(&v, 8, 1); return (uint64_t)v; }
        if (t == 7) { uint8_t v = 0; rd_exact(&v, 1, 1); return v; }
        if (t == 2) { uint16_t v = 0; rd_exact(&v, 2, 1); return v; }
        if (t == 0) { uint8_t v = 0; rd_exact(&v, 1, 1); return v; }
        skip_val(t); return 0;
    };
    auto rd_f32_any = [&](uint32_t t) -> float {
        if (t == 6) { float v = 0; rd_exact(&v, 4, 1); return v; }
        if (t == 12) { double v = 0; rd_exact(&v, 8, 1); return (float)v; }
        return (float)rd_u64_any(t);
    };

    bool saw_nextn = false;
    for (uint64_t i = 0; i < n_kv && io_ok; ++i) {
        std::string k = rd_str();
        uint32_t vt = 0; rd_exact(&vt, 4, 1);
        if      (k == "general.architecture" && vt == 8)                 cfg.arch = rd_str();
        else if (k == "glm-dsa.block_count")                             cfg.block_count = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.nextn_predict_layers")                    { cfg.nextn_predict_layers = (int)rd_u64_any(vt); saw_nextn = true; }
        else if (k == "glm-dsa.leading_dense_block_count")               cfg.leading_dense = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.context_length")                          cfg.context_length = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.embedding_length")                        cfg.n_embd = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.feed_forward_length")                     cfg.n_ff_dense = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.expert_feed_forward_length")              cfg.n_ff_exp = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.expert_shared_count")                     cfg.n_expert_shared = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.expert_count")                            cfg.n_expert = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.expert_used_count")                       cfg.n_expert_used = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.expert_group_count")                      cfg.n_group = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.expert_group_used_count")                 cfg.topk_group = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.expert_gating_func")                      cfg.expert_gating_func = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.expert_weights_scale")                    cfg.routed_scaling_factor = rd_f32_any(vt);
        else if (k == "glm-dsa.expert_weights_norm")                     cfg.norm_topk_prob = (rd_u64_any(vt) != 0);
        else if (k == "glm-dsa.attention.head_count")                    cfg.n_head = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.attention.head_count_kv")                 cfg.n_head_kv = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.attention.q_lora_rank")                   cfg.q_lora_rank = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.attention.kv_lora_rank")                  cfg.kv_lora_rank = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.attention.key_length")                    cfg.key_length = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.attention.value_length")                  cfg.value_length = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.attention.key_length_mla")                cfg.qk_head_dim = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.attention.value_length_mla")              cfg.v_head_dim = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.rope.dimension_count")                    cfg.qk_rope_dim = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.rope.freq_base")                          cfg.rope_freq_base = rd_f32_any(vt);
        else if (k == "glm-dsa.attention.layer_norm_rms_epsilon")        cfg.rms_eps = rd_f32_any(vt);
        else if (k == "glm-dsa.attention.indexer.head_count")            cfg.indexer_n_head = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.attention.indexer.key_length")            cfg.indexer_head_dim = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.attention.indexer.top_k")                 cfg.indexer_top_k = (int)rd_u64_any(vt);
        else if (k == "glm-dsa.vocab_size")                              cfg.n_vocab = (int)rd_u64_any(vt);
        else if (k == "tokenizer.ggml.bos_token_id")                     cfg.bos_id = (int)rd_u64_any(vt);
        else if (k == "tokenizer.ggml.eos_token_id")                     cfg.eos_id = (int)rd_u64_any(vt);
        else if (k == "tokenizer.ggml.padding_token_id")                 cfg.pad_id = (int)rd_u64_any(vt);
        else if (k == "tokenizer.ggml.eot_token_id")                     cfg.eot_id = (int)rd_u64_any(vt);
        else if (k == "tokenizer.ggml.eom_token_id")                     cfg.eom_id = (int)rd_u64_any(vt);
        else skip_val(vt);
    }
    std::fclose(fp);
    if (!saw_nextn) cfg.nextn_predict_layers = 0;
    cfg.n_layer = std::max(0, cfg.block_count - cfg.nextn_predict_layers);
    cfg.qk_nope_dim = cfg.qk_head_dim - cfg.qk_rope_dim;
    return io_ok && (cfg.arch == "glm-dsa");
}

// ---- Exact Mathematical Primitives (Runtime CPU + Verification Reference) ----

static inline float fp16_to_f32_glm5(uint16_t h) {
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

static inline uint16_t f32_to_fp16_glm5(float f) {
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
    uint32_t r = sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13);
    return (uint16_t)r;
}

static inline void f32_to_fp16_vec_glm5(const float* src, uint16_t* dst, int n) {
    int i = 0;
#if defined(__F16C__)
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i*)(dst + i), h);
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_fp16_glm5(src[i]);
}

// RMSNorm: out[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]
static inline void rms_norm_f32(const float* x, const float* w, float* out, int n, float eps = 1e-5f) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

// LayerNorm with weight + bias (used by GLM-5 DSA indexer.k_norm: LLM_NORM, NOT RMSNorm!)
static inline void layer_norm_f32(const float* x, const float* w, const float* b, float* out, int n, float eps = 1e-5f) {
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

// Interleaved RoPE (LLAMA_ROPE_TYPE_NORM): rotates adjacent pairs (2i, 2i+1) for i < n_rot/2.
// Leaves dims [n_rot .. total_dim-1] untouched (handles both 64-dim q_pe/k_pe and 128-dim DSA [rope(64)|nope(64)]!).
static inline void rope_interleaved_f32(float* v, int n_rot, int pos, float theta = 1000000.0f) {
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
        float freq = std::pow(theta, -2.0f * (float)i / (float)n_rot);
        float ang  = (float)pos * freq;
        float c    = std::cos(ang);
        float s    = std::sin(ang);
        float xe   = v[2 * i];
        float xo   = v[2 * i + 1];
        v[2 * i]     = xe * c - xo * s;
        v[2 * i + 1] = xo * c + xe * s;
    }
}

// Orthonormal 128-point Walsh-Hadamard Transform (H_128 / sqrt(128), H^T H = I)
static inline void fwht_128_orthonormal(float* x) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) x[i] *= inv;
}

// Exact GLM-5 Sigmoid noaux_tc Router (E=256, K=8, n_group=1, topk_group=1, scale=2.5, norm_topk_prob=true)
static inline void route_glm5_noaux_tc(const Glm5Config& cfg,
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

// Exact DSA Lightning Indexer score for one cached FP16 key ik_f16[128]:
//   score = sum_{h=0}^{idx_nh-1} ReLU(dot(iq[h], ik)) * iw[h]
// where iw is already prescaled by 1 / sqrt(idx_hd * idx_nh) = 1 / 64.0f.
static inline float dsa_score_one_ik_f16(const uint16_t* ik_f16,
                                         const float* iq,
                                         const float* iw,
                                         int n_head = 32,
                                         int dim = 128) {
#if defined(__AVX512F__) && defined(__F16C__)
    if (dim == 128) {
        float s = 0.0f;
        __m512 k0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +   0)));
        __m512 k1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +  16)));
        __m512 k2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +  32)));
        __m512 k3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +  48)));
        __m512 k4 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +  64)));
        __m512 k5 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +  80)));
        __m512 k6 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 +  96)));
        __m512 k7 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(ik_f16 + 112)));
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
    alignas(64) float ikf[128];
    for (int j = 0; j < dim; ++j) ikf[j] = fp16_to_f32_glm5(ik_f16[j]);
    float s = 0.0f;
    for (int ih = 0; ih < n_head; ++ih) {
        const float* q = iq + (size_t)ih * dim;
        float d = 0.0f;
        for (int j = 0; j < dim; ++j) d += q[j] * ikf[j];
        if (d > 0.0f) s += d * iw[ih];
    }
    return s;
}

// Select top-K causal KV positions in [0 .. seq_len-1] using DSA Lightning Indexer scores.
// Returns sorted ascending uint32 indices (size = min(seq_len, top_k)).
static inline void dsa_select_topk_causal(const uint16_t* ik_cache_f16,
                                          int seq_len,
                                          const float* iq,
                                          const float* iw,
                                          int n_head,
                                          int dim,
                                          int top_k,
                                          std::vector<uint32_t>& out_indices) {
    out_indices.clear();
    if (seq_len <= 0) return;
    if (seq_len <= top_k) {
        out_indices.resize(seq_len);
        for (int t = 0; t < seq_len; ++t) out_indices[t] = (uint32_t)t;
        return;
    }
    std::vector<std::pair<float, uint32_t>> sc(seq_len);
    for (int t = 0; t < seq_len; ++t) {
        float s = dsa_score_one_ik_f16(ik_cache_f16 + (size_t)t * dim, iq, iw, n_head, dim);
        sc[t] = {s, (uint32_t)t};
    }
    std::partial_sort(sc.begin(), sc.begin() + top_k, sc.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
    out_indices.resize(top_k);
    for (int i = 0; i < top_k; ++i) out_indices[i] = sc[i].second;
    std::sort(out_indices.begin(), out_indices.end());
}

// Exact GLM-5 Chat Template (matches live `zai-org/GLM-5` chat_template.jinja & unsloth GGUF)
inline std::string format_glm5_chat(const std::vector<std::pair<std::string, std::string>>& msgs,
                                    bool thinking = false) {
    std::string out = "[gMASK]<sop>";
    bool had_user = false;
    for (size_t i = 0; i < msgs.size(); ++i) {
        const std::string& role = msgs[i].first;
        const std::string& content = msgs[i].second;
        if (role == "system") {
            out += "<|system|>" + content;
        } else if (role == "user") {
            out += "<|user|>" + content;
            had_user = true;
        } else if (role == "assistant") {
            // clear_thinking = true for prior turns: emit empty </think> + stripped visible content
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

inline bool is_glm5_stop_token(const Glm5Config& cfg, int tid) {
    return tid == cfg.eos_id || tid == cfg.eot_id || tid == cfg.eom_id;
}

// Exact GLM-5 (744B) memory budget estimator (for startup telemetry & hardware sizing)
struct Glm5MemoryPlan {
    double dense_params_b = 0.0;
    double routed_params_b = 0.0;
    double total_params_b = 0.0;
    double kv_mla_gib = 0.0;
    double kv_idx_ram_gib = 0.0;
    double expert_size_mb = 0.0;
    int total_routed_experts = 0;
};

inline Glm5MemoryPlan estimate_glm5_memory_plan(const Glm5Config& cfg, int ctx_len, double avg_bpw_experts) {
    Glm5MemoryPlan p;
    const double H = (double)cfg.n_embd;
    const double L = (double)cfg.n_layer;
    const double L_dense = (double)cfg.leading_dense;
    const double L_moe = std::max(0.0, L - L_dense);

    // Per-layer MLA + Indexer dense params
    const double attn_per_layer =
        H * cfg.q_lora_rank +
        (double)cfg.q_lora_rank * cfg.n_head * cfg.qk_head_dim +
        H * (cfg.kv_lora_rank + cfg.qk_rope_dim) +
        (double)cfg.n_head * cfg.qk_nope_dim * cfg.kv_lora_rank +
        (double)cfg.n_head * cfg.kv_lora_rank * cfg.v_head_dim +
        (double)cfg.n_head * cfg.v_head_dim * H +
        (double)cfg.q_lora_rank * cfg.indexer_n_head * cfg.indexer_head_dim +
        H * cfg.indexer_head_dim +
        H * cfg.indexer_n_head;

    const double dense_ffn = L_dense * 3.0 * H * cfg.n_ff_dense;
    const double shexp_ffn = L_moe * 3.0 * H * ((double)cfg.n_ff_exp * cfg.n_expert_shared);
    const double routers   = L_moe * H * cfg.n_expert;
    const double embd_head = 2.0 * (double)cfg.n_vocab * H; // tok_embd + output

    const double dense_total = L * attn_per_layer + dense_ffn + shexp_ffn + routers + embd_head;
    const double per_exp_params = 3.0 * H * cfg.n_ff_exp;
    const double routed_total = L_moe * cfg.n_expert * per_exp_params;

    p.dense_params_b = dense_total / 1e9;
    p.routed_params_b = routed_total / 1e9;
    p.total_params_b = (dense_total + routed_total) / 1e9;
    // MLA KV: 576 FP16 = 1152 bytes/token/layer
    p.kv_mla_gib = (L * (double)ctx_len * (double)(cfg.kv_lora_rank + cfg.qk_rope_dim) * 2.0) / (1024.0 * 1024.0 * 1024.0);
    // DSA Indexer K cache in CPU RAM: 128 FP16 = 256 bytes/token/layer
    p.kv_idx_ram_gib = (L * (double)ctx_len * (double)cfg.indexer_head_dim * 2.0) / (1024.0 * 1024.0 * 1024.0);
    p.expert_size_mb = (per_exp_params * avg_bpw_experts / 8.0) / (1024.0 * 1024.0);
    p.total_routed_experts = (int)(L_moe * cfg.n_expert);
    return p;
}

} // namespace orochi::glm5
