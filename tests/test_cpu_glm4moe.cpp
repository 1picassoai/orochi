// test_cpu_glm4moe.cpp — Unit, Math Parity, 4-Slot Multi-User, Multi-Shard & Embedded Native MTP Tests
// for GLM-4.5 / GLM-4.5-Air (`glm4moe`) Pure-CPU Sparse-MoE Engine (OROCHI-CPU).
//
// Compile with ASan/UBSan & -Wall -Wextra -Werror -fno-rtti:
//   clang++ -O1 -g -fno-omit-frame-pointer -std=c++17 -fno-rtti -Isrc -pthread
//     -Wall -Wextra -Werror -Wno-unused-function -fsanitize=address,undefined
//     tests/test_cpu_glm4moe.cpp -o build/test_cpu_glm4moe_asan -lpthread && build/test_cpu_glm4moe_asan

#include "engine/cpu_chat_template.hpp"
#include "engine/cpu_moe_engine.hpp"
#include "engine/cpu_spec_drafter_factory.hpp"
#include "server/cpu_moe_server.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace orochi;
using namespace orochi::cpu_moe;

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_failures; \
    } \
} while (0)

// ============================================================================
// Deterministic Synthetic Weight & GGUF v3 Writer Helpers
// ============================================================================
static std::vector<float> rand_vec(std::mt19937& rng, size_t n, float scale = 0.22f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

static std::vector<float> rand_norm(std::mt19937& rng, size_t n, float center = 1.0f) {
    std::uniform_real_distribution<float> dist(-0.12f, 0.12f);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = center + dist(rng);
    return v;
}

static std::vector<uint8_t> quantize_mat_q8_0(const std::vector<float>& src, int rows, int K) {
    const size_t rb = quant_row_bytes(GGML_Q8_0, K);
    std::vector<uint8_t> out(static_cast<size_t>(rows) * rb, 0);
    const int nb = K / 32;
    for (int r = 0; r < rows; ++r) {
        const float* row = src.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
        uint8_t* dst = out.data() + static_cast<size_t>(r) * rb;
        for (int b = 0; b < nb; ++b) {
            const float* x = row + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            const float d = amax / 127.0f;
            const float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            uint8_t* bp = dst + static_cast<size_t>(b) * 34ULL;
            const uint16_t dh = f32_to_fp16(d);
            std::memcpy(bp, &dh, 2);
            int8_t* qs = reinterpret_cast<int8_t*>(bp + 2);
            for (int j = 0; j < 32; ++j) {
                qs[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(x[j] * inv)), -127, 127));
            }
        }
    }
    return out;
}

static std::vector<uint8_t> quantize_mat_q5_0(const std::vector<float>& src, int rows, int K) {
    const size_t rb = quant_row_bytes(GGML_Q5_0, K); // 22 bytes per 32 weights
    std::vector<uint8_t> out(static_cast<size_t>(rows) * rb, 0);
    const int nb = K / 32;
    for (int r = 0; r < rows; ++r) {
        const float* row = src.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
        uint8_t* dst = out.data() + static_cast<size_t>(r) * rb;
        for (int b = 0; b < nb; ++b) {
            const float* x = row + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            const float d = amax / 15.0f;
            const float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            uint8_t* bp = dst + static_cast<size_t>(b) * 22ULL;
            const uint16_t dh = f32_to_fp16(d);
            std::memcpy(bp, &dh, 2);
            uint32_t qh = 0;
            uint8_t* qs = bp + 6;
            for (int j = 0; j < 16; ++j) {
                const uint32_t q0 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::lrintf(x[j] * inv)) + 16, 0, 31));
                const uint32_t q1 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::lrintf(x[j + 16] * inv)) + 16, 0, 31));
                qs[j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
                if (q0 & 0x10u) qh |= (1u << j);
                if (q1 & 0x10u) qh |= (1u << (j + 16));
            }
            std::memcpy(bp + 2, &qh, 4);
        }
    }
    return out;
}

struct GlmGgufWriter {
    struct Kv {
        std::string key;
        uint32_t vtype = 0;
        std::vector<uint8_t> raw;
    };
    struct Ten {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t ggml_type = GGML_F32;
        std::vector<uint8_t> bytes;
    };
    std::vector<Kv> kvs;
    std::vector<Ten> tens;
    uint32_t alignment = 32;

    static void push_u32(std::vector<uint8_t>& b, uint32_t v) {
        const size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4);
    }
    static void push_i32(std::vector<uint8_t>& b, int32_t v) {
        const size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4);
    }
    static void push_u64(std::vector<uint8_t>& b, uint64_t v) {
        const size_t o = b.size(); b.resize(o + 8); std::memcpy(b.data() + o, &v, 8);
    }
    static void push_str(std::vector<uint8_t>& b, const std::string& s) {
        push_u64(b, static_cast<uint64_t>(s.size()));
        b.insert(b.end(), s.begin(), s.end());
    }

    void add_str(const std::string& k, const std::string& v) {
        Kv kv; kv.key = k; kv.vtype = 8; push_str(kv.raw, v); kvs.push_back(std::move(kv));
    }
    void add_u32(const std::string& k, uint32_t v) {
        Kv kv; kv.key = k; kv.vtype = 4; push_u32(kv.raw, v); kvs.push_back(std::move(kv));
    }
    void add_f32(const std::string& k, float v) {
        Kv kv; kv.key = k; kv.vtype = 6; kv.raw.resize(4); std::memcpy(kv.raw.data(), &v, 4); kvs.push_back(std::move(kv));
    }
    void add_bool(const std::string& k, bool v) {
        Kv kv; kv.key = k; kv.vtype = 7; kv.raw.push_back(v ? 1u : 0u); kvs.push_back(std::move(kv));
    }
    void add_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        Kv kv; kv.key = k; kv.vtype = 9;
        push_u32(kv.raw, 8);
        push_u64(kv.raw, static_cast<uint64_t>(arr.size()));
        for (const auto& s : arr) push_str(kv.raw, s);
        kvs.push_back(std::move(kv));
    }
    void add_i32_arr(const std::string& k, const std::vector<int32_t>& arr) {
        Kv kv; kv.key = k; kv.vtype = 9;
        push_u32(kv.raw, 5);
        push_u64(kv.raw, static_cast<uint64_t>(arr.size()));
        for (int32_t v : arr) push_i32(kv.raw, v);
        kvs.push_back(std::move(kv));
    }
    void add_tensor(const std::string& name, uint32_t ggml_type,
                    const std::vector<uint64_t>& dims, const void* data, size_t nbytes) {
        Ten t; t.name = name; t.ggml_type = ggml_type; t.dims = dims;
        t.bytes.resize(nbytes);
        if (nbytes && data) std::memcpy(t.bytes.data(), data, nbytes);
        tens.push_back(std::move(t));
    }
    void add_tensor_f32(const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& vals) {
        add_tensor(name, GGML_F32, dims, vals.data(), vals.size() * sizeof(float));
    }

    bool write(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        auto wr_str = [&](const std::string& s) {
            uint64_t n = s.size();
            ofs.write(reinterpret_cast<const char*>(&n), 8);
            if (n) ofs.write(s.data(), static_cast<std::streamsize>(n));
        };
        const char magic[4] = {'G', 'G', 'U', 'F'};
        const uint32_t ver = 3;
        const uint64_t nt = tens.size();
        const uint64_t nk = kvs.size();
        ofs.write(magic, 4);
        ofs.write(reinterpret_cast<const char*>(&ver), 4);
        ofs.write(reinterpret_cast<const char*>(&nt), 8);
        ofs.write(reinterpret_cast<const char*>(&nk), 8);

        for (const auto& kv : kvs) {
            wr_str(kv.key);
            ofs.write(reinterpret_cast<const char*>(&kv.vtype), 4);
            ofs.write(reinterpret_cast<const char*>(kv.raw.data()), static_cast<std::streamsize>(kv.raw.size()));
        }

        uint64_t rel_off = 0;
        std::vector<uint64_t> offsets(tens.size());
        for (size_t i = 0; i < tens.size(); ++i) {
            const auto& t = tens[i];
            rel_off = ((rel_off + alignment - 1ULL) / alignment) * alignment;
            offsets[i] = rel_off;
            wr_str(t.name);
            const uint32_t nd = static_cast<uint32_t>(t.dims.size());
            ofs.write(reinterpret_cast<const char*>(&nd), 4);
            for (uint64_t d : t.dims) ofs.write(reinterpret_cast<const char*>(&d), 8);
            ofs.write(reinterpret_cast<const char*>(&t.ggml_type), 4);
            ofs.write(reinterpret_cast<const char*>(&offsets[i]), 8);
            rel_off += t.bytes.size();
        }

        auto pad_to = [&](uint64_t target) {
            const uint64_t cur = static_cast<uint64_t>(ofs.tellp());
            if (target > cur) {
                std::vector<char> z(static_cast<size_t>(target - cur), 0);
                ofs.write(z.data(), static_cast<std::streamsize>(z.size()));
            }
        };
        const uint64_t cur = static_cast<uint64_t>(ofs.tellp());
        const uint64_t data_base = ((cur + alignment - 1ULL) / alignment) * alignment;
        for (size_t i = 0; i < tens.size(); ++i) {
            pad_to(data_base + offsets[i]);
            if (!tens[i].bytes.empty()) {
                ofs.write(reinterpret_cast<const char*>(tens[i].bytes.data()),
                          static_cast<std::streamsize>(tens[i].bytes.size()));
            }
        }
        ofs.flush();
        return ofs.good();
    }
};

// ============================================================================
// Synthetic GLM-4.5 (`glm4moe`) + Embedded `blk.{n_layer}.nextn.*` Fixture
// + Independent Scalar FP64 Reference (Exact GLM-4.5 Trunk & Native 1-Tap MTP)
// ============================================================================
struct SyntheticGlm4MoE {
    int n_trunk_layers = 3;      // blk.0 (dense), blk.1 (MoE), blk.2 (MoE)
    int nextn_layers = 1;        // blk.3 (embedded Native 1-Tap MTP MoE block)
    int leading_dense = 1;       // blk.0 is dense SwiGLU
    int H = 64;
    int n_ff_dense = 96;
    int n_ff_exp = 64;
    int n_ff_shexp = 64;
    int n_head = 4;
    int n_head_kv = 2;
    int head_dim = 32;
    int n_rot = 16;              // Partial NeoX RoPE (0.5 * head_dim)
    int n_expert = 6;
    int n_expert_used = 2;
    int n_vocab = 270;           // 256 byte tokens + GLM-4 special tokens
    float rope_theta = 1000000.0f;
    float rms_eps = 1e-5f;
    float routed_scaling = 1.0f;
    bool use_qk_norm = false;    // false = GLM-4.5-Air, true = GLM-4.5 (355B)
    bool has_nextn_own_embd = true;
    bool has_nextn_own_head = true;

    struct BlockW {
        bool is_moe = false;
        std::vector<float> attn_norm, post_attn_norm;
        std::vector<float> w_q, w_k, w_v, w_o;
        std::vector<float> q_bias, k_bias, v_bias;
        std::vector<float> q_norm, k_norm;
        // Dense FFN (if !is_moe)
        std::vector<float> ffn_gate, ffn_up, ffn_down;
        // MoE FFN (if is_moe)
        std::vector<float> w_router, exp_probs_b;
        std::vector<float> exp_gate, exp_up, exp_down;
        std::vector<float> sh_gate, sh_up, sh_down;
        // Embedded NextN extras (only on trailing blk.{n_trunk_layers})
        std::vector<float> enorm, hnorm, eh_proj;
        std::vector<float> shared_head_norm, shared_head_head, embed_tokens;
    };

    std::vector<std::string> vocab;
    std::vector<int32_t> tok_types;
    int eos_id = 256;
    int bos_id = 257;
    int sop_id = 258;
    int sys_id = 259;
    int usr_id = 260;
    int ast_id = 261;
    int obs_id = 262;
    int thk_id = 263;
    int eth_id = 264;

    std::vector<float> tok_embd, out_norm, output_w;
    std::vector<BlockW> blocks;

    void init_random(uint32_t seed) {
        std::mt19937 rng(seed);

        // Build clean GPT-2 byte vocab + GLM-4 special tokens
        CpuTokenizer tmp;
        tmp.init_byte_tables();
        vocab.clear();
        tok_types.clear();
        for (int b = 0; b < 256; ++b) {
            vocab.push_back(tmp.byte_to_utf8[b]);
            tok_types.push_back(1);
        }
        auto push_sp = [&](const std::string& s) {
            const int id = static_cast<int>(vocab.size());
            vocab.push_back(s);
            tok_types.push_back(3);
            return id;
        };
        eos_id = push_sp("<|endoftext|>");
        bos_id = push_sp("[gMASK]");
        sop_id = push_sp("<sop>");
        sys_id = push_sp("<|system|>");
        usr_id = push_sp("<|user|>");
        ast_id = push_sp("<|assistant|>");
        obs_id = push_sp("<|observation|>");
        thk_id = push_sp("<think>");
        eth_id = push_sp("</think>");
        while (static_cast<int>(vocab.size()) < n_vocab) {
            vocab.push_back("<extra_" + std::to_string(vocab.size()) + ">");
            tok_types.push_back(1);
        }

        const int q_dim  = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;
        const int a_dim  = n_head * head_dim;

        tok_embd = rand_vec(rng, static_cast<size_t>(n_vocab * H), 0.35f);
        out_norm = rand_norm(rng, static_cast<size_t>(H), 1.0f);
        output_w = rand_vec(rng, static_cast<size_t>(n_vocab * H), 0.20f);

        const int total_blocks = n_trunk_layers + nextn_layers;
        blocks.resize(static_cast<size_t>(total_blocks));
        for (int il = 0; il < total_blocks; ++il) {
            auto& B = blocks[static_cast<size_t>(il)];
            B.is_moe = (il >= leading_dense);
            B.attn_norm      = rand_norm(rng, static_cast<size_t>(H), 1.0f);
            B.post_attn_norm = rand_norm(rng, static_cast<size_t>(H), 1.0f);
            B.w_q    = rand_vec(rng, static_cast<size_t>(q_dim * H), 0.14f);
            B.w_k    = rand_vec(rng, static_cast<size_t>(kv_dim * H), 0.14f);
            B.w_v    = rand_vec(rng, static_cast<size_t>(kv_dim * H), 0.14f);
            B.w_o    = rand_vec(rng, static_cast<size_t>(H * a_dim), 0.14f);
            B.q_bias = rand_vec(rng, static_cast<size_t>(q_dim), 0.25f);
            B.k_bias = rand_vec(rng, static_cast<size_t>(kv_dim), 0.25f);
            B.v_bias = rand_vec(rng, static_cast<size_t>(kv_dim), 0.25f);
            if (use_qk_norm) {
                B.q_norm = rand_norm(rng, static_cast<size_t>(head_dim), 1.0f);
                B.k_norm = rand_norm(rng, static_cast<size_t>(head_dim), 1.0f);
            }
            if (!B.is_moe) {
                B.ffn_gate = rand_vec(rng, static_cast<size_t>(n_ff_dense * H), 0.14f);
                B.ffn_up   = rand_vec(rng, static_cast<size_t>(n_ff_dense * H), 0.14f);
                B.ffn_down = rand_vec(rng, static_cast<size_t>(H * n_ff_dense), 0.14f);
            } else {
                B.w_router    = rand_vec(rng, static_cast<size_t>(n_expert * H), 0.35f);
                B.exp_probs_b = rand_vec(rng, static_cast<size_t>(n_expert), 0.25f);
                B.exp_gate    = rand_vec(rng, static_cast<size_t>(n_expert * n_ff_exp * H), 0.14f);
                B.exp_up      = rand_vec(rng, static_cast<size_t>(n_expert * n_ff_exp * H), 0.14f);
                B.exp_down    = rand_vec(rng, static_cast<size_t>(n_expert * H * n_ff_exp), 0.14f);
                B.sh_gate     = rand_vec(rng, static_cast<size_t>(n_ff_shexp * H), 0.14f);
                B.sh_up       = rand_vec(rng, static_cast<size_t>(n_ff_shexp * H), 0.14f);
                B.sh_down     = rand_vec(rng, static_cast<size_t>(H * n_ff_shexp), 0.14f);
            }
            if (il >= n_trunk_layers) {
                B.enorm   = rand_norm(rng, static_cast<size_t>(H), 1.0f);
                B.hnorm   = rand_norm(rng, static_cast<size_t>(H), 1.0f);
                B.eh_proj = rand_vec(rng, static_cast<size_t>(H * 2 * H), 0.12f);
                B.shared_head_norm = rand_norm(rng, static_cast<size_t>(H), 1.0f);
                if (has_nextn_own_embd) {
                    B.embed_tokens = rand_vec(rng, static_cast<size_t>(n_vocab * H), 0.30f);
                }
                if (has_nextn_own_head) {
                    B.shared_head_head = rand_vec(rng, static_cast<size_t>(n_vocab * H), 0.18f);
                }
            }
        }
    }

    void add_metadata(GlmGgufWriter& gw) const {
        gw.add_str("general.architecture", "glm4moe");
        gw.add_str("general.name", use_qk_norm ? "Synthetic-GLM-4.5" : "Synthetic-GLM-4.5-Air");
        gw.add_u32("general.alignment", 32);
        gw.add_u32("glm4moe.block_count", static_cast<uint32_t>(n_trunk_layers + nextn_layers));
        gw.add_u32("glm4moe.context_length", 131072);
        gw.add_u32("glm4moe.embedding_length", static_cast<uint32_t>(H));
        gw.add_u32("glm4moe.feed_forward_length", static_cast<uint32_t>(n_ff_dense));
        gw.add_u32("glm4moe.attention.head_count", static_cast<uint32_t>(n_head));
        gw.add_u32("glm4moe.attention.head_count_kv", static_cast<uint32_t>(n_head_kv));
        gw.add_u32("glm4moe.attention.key_length", static_cast<uint32_t>(head_dim));
        gw.add_u32("glm4moe.attention.value_length", static_cast<uint32_t>(head_dim));
        gw.add_f32("glm4moe.attention.layer_norm_rms_epsilon", rms_eps);
        gw.add_u32("glm4moe.rope.dimension_count", static_cast<uint32_t>(n_rot));
        gw.add_f32("glm4moe.rope.freq_base", rope_theta);
        gw.add_u32("glm4moe.expert_count", static_cast<uint32_t>(n_expert));
        gw.add_u32("glm4moe.expert_used_count", static_cast<uint32_t>(n_expert_used));
        gw.add_u32("glm4moe.expert_feed_forward_length", static_cast<uint32_t>(n_ff_exp));
        gw.add_u32("glm4moe.expert_shared_count", 1);
        gw.add_u32("glm4moe.leading_dense_block_count", static_cast<uint32_t>(leading_dense));
        gw.add_u32("glm4moe.expert_gating_func", 2); // SIGMOID
        gw.add_f32("glm4moe.expert_weights_scale", routed_scaling);
        gw.add_bool("glm4moe.expert_weights_norm", true);
        gw.add_u32("glm4moe.nextn_predict_layers", static_cast<uint32_t>(nextn_layers));
        gw.add_str("tokenizer.ggml.model", "gpt2");
        gw.add_str("tokenizer.ggml.pre", "glm4");
        gw.add_str_arr("tokenizer.ggml.tokens", vocab);
        gw.add_i32_arr("tokenizer.ggml.token_type", tok_types);
        gw.add_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(eos_id));
        gw.add_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(bos_id));
        gw.add_u32("tokenizer.ggml.eot_token_id", static_cast<uint32_t>(usr_id));
        gw.add_u32("tokenizer.ggml.eom_token_id", static_cast<uint32_t>(obs_id));
    }

    void add_block_tensors(GlmGgufWriter& gw, int il, bool quantize_linear) const {
        const auto& B = blocks[static_cast<size_t>(il)];
        const std::string p = "blk." + std::to_string(il) + ".";
        const int q_dim  = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;
        const int a_dim  = n_head * head_dim;

        auto add_mat = [&](const std::string& nm, const std::vector<float>& mat, int K, int N, bool q8) {
            if (q8 && (K % 32) == 0) {
                auto q = quantize_mat_q8_0(mat, N, K);
                gw.add_tensor(nm, GGML_Q8_0, {static_cast<uint64_t>(K), static_cast<uint64_t>(N)}, q.data(), q.size());
            } else {
                gw.add_tensor_f32(nm, {static_cast<uint64_t>(K), static_cast<uint64_t>(N)}, mat);
            }
        };

        gw.add_tensor_f32(p + "attn_norm.weight", {static_cast<uint64_t>(H)}, B.attn_norm);
        gw.add_tensor_f32(p + "post_attention_norm.weight", {static_cast<uint64_t>(H)}, B.post_attn_norm);
        add_mat(p + "attn_q.weight", B.w_q, H, q_dim, quantize_linear);
        add_mat(p + "attn_k.weight", B.w_k, H, kv_dim, quantize_linear);
        add_mat(p + "attn_v.weight", B.w_v, H, kv_dim, quantize_linear);
        add_mat(p + "attn_output.weight", B.w_o, a_dim, H, quantize_linear);
        gw.add_tensor_f32(p + "attn_q.bias", {static_cast<uint64_t>(q_dim)}, B.q_bias);
        gw.add_tensor_f32(p + "attn_k.bias", {static_cast<uint64_t>(kv_dim)}, B.k_bias);
        gw.add_tensor_f32(p + "attn_v.bias", {static_cast<uint64_t>(kv_dim)}, B.v_bias);
        if (use_qk_norm) {
            gw.add_tensor_f32(p + "attn_q_norm.weight", {static_cast<uint64_t>(head_dim)}, B.q_norm);
            gw.add_tensor_f32(p + "attn_k_norm.weight", {static_cast<uint64_t>(head_dim)}, B.k_norm);
        }

        if (!B.is_moe) {
            add_mat(p + "ffn_gate.weight", B.ffn_gate, H, n_ff_dense, quantize_linear);
            add_mat(p + "ffn_up.weight",   B.ffn_up,   H, n_ff_dense, quantize_linear);
            if (quantize_linear && (n_ff_dense % 32) == 0) {
                auto qd = quantize_mat_q5_0(B.ffn_down, H, n_ff_dense);
                gw.add_tensor(p + "ffn_down.weight", GGML_Q5_0,
                              {static_cast<uint64_t>(n_ff_dense), static_cast<uint64_t>(H)}, qd.data(), qd.size());
            } else {
                add_mat(p + "ffn_down.weight", B.ffn_down, n_ff_dense, H, quantize_linear);
            }
        } else {
            gw.add_tensor_f32(p + "ffn_gate_inp.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, B.w_router);
            gw.add_tensor_f32(p + "exp_probs_b.bias", {static_cast<uint64_t>(n_expert)}, B.exp_probs_b);
            if (quantize_linear && (H % 32) == 0 && (n_ff_exp % 32) == 0) {
                auto qg = quantize_mat_q8_0(B.exp_gate, n_expert * n_ff_exp, H);
                auto qu = quantize_mat_q8_0(B.exp_up,   n_expert * n_ff_exp, H);
                auto qd = quantize_mat_q5_0(B.exp_down, n_expert * H, n_ff_exp);
                gw.add_tensor(p + "ffn_gate_exps.weight", GGML_Q8_0,
                              {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(n_expert)}, qg.data(), qg.size());
                gw.add_tensor(p + "ffn_up_exps.weight", GGML_Q8_0,
                              {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(n_expert)}, qu.data(), qu.size());
                gw.add_tensor(p + "ffn_down_exps.weight", GGML_Q5_0,
                              {static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, qd.data(), qd.size());
            } else {
                gw.add_tensor_f32(p + "ffn_gate_exps.weight",
                                  {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(n_expert)}, B.exp_gate);
                gw.add_tensor_f32(p + "ffn_up_exps.weight",
                                  {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(n_expert)}, B.exp_up);
                gw.add_tensor_f32(p + "ffn_down_exps.weight",
                                  {static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, B.exp_down);
            }
            add_mat(p + "ffn_gate_shexp.weight", B.sh_gate, H, n_ff_shexp, quantize_linear);
            add_mat(p + "ffn_up_shexp.weight",   B.sh_up,   H, n_ff_shexp, quantize_linear);
            add_mat(p + "ffn_down_shexp.weight", B.sh_down, n_ff_shexp, H, quantize_linear);
        }

        if (il >= n_trunk_layers) {
            gw.add_tensor_f32(p + "nextn.enorm.weight", {static_cast<uint64_t>(H)}, B.enorm);
            gw.add_tensor_f32(p + "nextn.hnorm.weight", {static_cast<uint64_t>(H)}, B.hnorm);
            add_mat(p + "nextn.eh_proj.weight", B.eh_proj, 2 * H, H, quantize_linear);
            gw.add_tensor_f32(p + "nextn.shared_head_norm.weight", {static_cast<uint64_t>(H)}, B.shared_head_norm);
            if (has_nextn_own_embd && !B.embed_tokens.empty()) {
                add_mat(p + "nextn.embed_tokens.weight", B.embed_tokens, H, n_vocab, quantize_linear);
            }
            if (has_nextn_own_head && !B.shared_head_head.empty()) {
                add_mat(p + "nextn.shared_head_head.weight", B.shared_head_head, H, n_vocab, quantize_linear);
            }
        }
    }

    bool write_single(const std::string& path, bool quantize_linear = false) const {
        GlmGgufWriter gw;
        add_metadata(gw);
        gw.add_tensor_f32("token_embd.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(n_vocab)}, tok_embd);
        gw.add_tensor_f32("output_norm.weight", {static_cast<uint64_t>(H)}, out_norm);
        gw.add_tensor_f32("output.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(n_vocab)}, output_w);
        for (int il = 0; il < n_trunk_layers + nextn_layers; ++il) {
            add_block_tensors(gw, il, quantize_linear);
        }
        return gw.write(path);
    }

    // Mirrors real 2-shard GLM-4.5-Air layout: shard 1 has metadata + tok_embd + output + blk.0..1,
    // shard 2 has blk.2 + embedded trailing blk.3.nextn.*!
    bool write_two_shards(const std::string& shard1_path, const std::string& shard2_path, bool quantize_linear = false) const {
        GlmGgufWriter g1, g2;
        add_metadata(g1);
        g1.add_u32("split.no", 0);
        g1.add_u32("split.count", 2);
        g1.add_tensor_f32("token_embd.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(n_vocab)}, tok_embd);
        g1.add_tensor_f32("output_norm.weight", {static_cast<uint64_t>(H)}, out_norm);
        g1.add_tensor_f32("output.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(n_vocab)}, output_w);
        g1.add_u32("split.tensors.count", 0);
        for (int il = 0; il < std::min(2, n_trunk_layers); ++il) {
            add_block_tensors(g1, il, quantize_linear);
        }

        g2.add_u32("split.no", 1);
        g2.add_u32("split.count", 2);
        for (int il = std::min(2, n_trunk_layers); il < n_trunk_layers + nextn_layers; ++il) {
            add_block_tensors(g2, il, quantize_linear);
        }
        return g1.write(shard1_path) && g2.write(shard2_path);
    }

    // Independent Scalar FP64 Reference (with isolated KV state per block)
    struct RefKv {
        std::vector<std::vector<double>> K; // [pos][n_head_kv * head_dim]
        std::vector<std::vector<double>> V;
    };

    static std::vector<double> ref_rmsnorm(const std::vector<double>& x, const std::vector<float>& w, double eps) {
        const size_t n = x.size();
        double ss = 0.0;
        for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
        std::vector<double> y(n);
        for (size_t i = 0; i < n; ++i) {
            y[i] = x[i] * inv * (w.empty() ? 1.0 : static_cast<double>(w[i]));
        }
        return y;
    }

    static std::vector<double> ref_matvec(const std::vector<float>& W, int N, int K, const std::vector<double>& x) {
        std::vector<double> y(static_cast<size_t>(N), 0.0);
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            const float* row = W.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
            for (int c = 0; c < K; ++c) acc += static_cast<double>(row[c]) * x[static_cast<size_t>(c)];
            y[static_cast<size_t>(r)] = acc;
        }
        return y;
    }

    void ref_apply_partial_neox_rope(std::vector<double>& vec, int offset, int pos) const {
        const int half = n_rot / 2;
        for (int d = 0; d < half; ++d) {
            const double inv_f = std::pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(d) / static_cast<double>(n_rot));
            const double ang = static_cast<double>(pos) * inv_f;
            const double c = std::cos(ang);
            const double s = std::sin(ang);
            const double x0 = vec[static_cast<size_t>(offset + d)];
            const double x1 = vec[static_cast<size_t>(offset + d + half)];
            vec[static_cast<size_t>(offset + d)]        = x0 * c - x1 * s;
            vec[static_cast<size_t>(offset + d + half)] = x0 * s + x1 * c;
        }
    }

    std::vector<double> ref_run_block(int il, const std::vector<double>& h_in, int pos, RefKv& kv) const {
        const auto& B = blocks[static_cast<size_t>(il)];
        const int q_dim  = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;
        const int g_mul  = n_head / n_head_kv;

        std::vector<double> h = h_in;
        auto xn = ref_rmsnorm(h, B.attn_norm, rms_eps);
        auto q  = ref_matvec(B.w_q, q_dim, H, xn);
        auto k  = ref_matvec(B.w_k, kv_dim, H, xn);
        auto v  = ref_matvec(B.w_v, kv_dim, H, xn);
        for (int i = 0; i < q_dim; ++i)  q[static_cast<size_t>(i)] += static_cast<double>(B.q_bias[static_cast<size_t>(i)]);
        for (int i = 0; i < kv_dim; ++i) k[static_cast<size_t>(i)] += static_cast<double>(B.k_bias[static_cast<size_t>(i)]);
        for (int i = 0; i < kv_dim; ++i) v[static_cast<size_t>(i)] += static_cast<double>(B.v_bias[static_cast<size_t>(i)]);

        for (int qh = 0; qh < n_head; ++qh) {
            if (use_qk_norm && !B.q_norm.empty()) {
                std::vector<double> qh_v(q.begin() + qh * head_dim, q.begin() + (qh + 1) * head_dim);
                qh_v = ref_rmsnorm(qh_v, B.q_norm, rms_eps);
                std::copy(qh_v.begin(), qh_v.end(), q.begin() + qh * head_dim);
            }
            ref_apply_partial_neox_rope(q, qh * head_dim, pos);
        }
        for (int hk = 0; hk < n_head_kv; ++hk) {
            if (use_qk_norm && !B.k_norm.empty()) {
                std::vector<double> kh_v(k.begin() + hk * head_dim, k.begin() + (hk + 1) * head_dim);
                kh_v = ref_rmsnorm(kh_v, B.k_norm, rms_eps);
                std::copy(kh_v.begin(), kh_v.end(), k.begin() + hk * head_dim);
            }
            ref_apply_partial_neox_rope(k, hk * head_dim, pos);
        }

        if (static_cast<int>(kv.K.size()) <= pos) {
            kv.K.resize(static_cast<size_t>(pos + 1));
            kv.V.resize(static_cast<size_t>(pos + 1));
        }
        kv.K[static_cast<size_t>(pos)] = k;
        kv.V[static_cast<size_t>(pos)] = v;

        const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
        std::vector<double> aout(static_cast<size_t>(q_dim), 0.0);
        for (int qh = 0; qh < n_head; ++qh) {
            const int hk = qh / g_mul;
            std::vector<double> scores(static_cast<size_t>(pos + 1));
            double mx = -1e300;
            for (int p = 0; p <= pos; ++p) {
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q[static_cast<size_t>(qh * head_dim + d)] *
                           kv.K[static_cast<size_t>(p)][static_cast<size_t>(hk * head_dim + d)];
                }
                scores[static_cast<size_t>(p)] = dot * scale;
                mx = std::max(mx, scores[static_cast<size_t>(p)]);
            }
            double sum = 0.0;
            for (int p = 0; p <= pos; ++p) {
                scores[static_cast<size_t>(p)] = std::exp(scores[static_cast<size_t>(p)] - mx);
                sum += scores[static_cast<size_t>(p)];
            }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int p = 0; p <= pos; ++p) {
                    acc += (scores[static_cast<size_t>(p)] / sum) *
                           kv.V[static_cast<size_t>(p)][static_cast<size_t>(hk * head_dim + d)];
                }
                aout[static_cast<size_t>(qh * head_dim + d)] = acc;
            }
        }
        auto sub = ref_matvec(B.w_o, H, q_dim, aout);
        for (int i = 0; i < H; ++i) h[static_cast<size_t>(i)] += sub[static_cast<size_t>(i)];

        auto fn = ref_rmsnorm(h, B.post_attn_norm, rms_eps);
        std::vector<double> ffn_out(static_cast<size_t>(H), 0.0);
        if (!B.is_moe) {
            auto g = ref_matvec(B.ffn_gate, n_ff_dense, H, fn);
            auto u = ref_matvec(B.ffn_up,   n_ff_dense, H, fn);
            for (int i = 0; i < n_ff_dense; ++i) {
                g[static_cast<size_t>(i)] = (g[static_cast<size_t>(i)] / (1.0 + std::exp(-g[static_cast<size_t>(i)]))) * u[static_cast<size_t>(i)];
            }
            ffn_out = ref_matvec(B.ffn_down, H, n_ff_dense, g);
        } else {
            auto rlog = ref_matvec(B.w_router, n_expert, H, fn);
            std::vector<double> probs(static_cast<size_t>(n_expert));
            std::vector<std::pair<double, int>> sc(static_cast<size_t>(n_expert));
            for (int e = 0; e < n_expert; ++e) {
                const double p = 1.0 / (1.0 + std::exp(-rlog[static_cast<size_t>(e)]));
                probs[static_cast<size_t>(e)] = p;
                sc[static_cast<size_t>(e)] = {p + static_cast<double>(B.exp_probs_b[static_cast<size_t>(e)]), e};
            }
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            double sum_w = 0.0;
            for (int k = 0; k < n_expert_used; ++k) sum_w += probs[static_cast<size_t>(sc[static_cast<size_t>(k)].second)];
            for (int k = 0; k < n_expert_used; ++k) {
                const int eid = sc[static_cast<size_t>(k)].second;
                const double wt = (probs[static_cast<size_t>(eid)] / sum_w) * static_cast<double>(routed_scaling);
                std::vector<float> eg(B.exp_gate.begin() + static_cast<ptrdiff_t>(eid * n_ff_exp * H),
                                      B.exp_gate.begin() + static_cast<ptrdiff_t>((eid + 1) * n_ff_exp * H));
                std::vector<float> eu(B.exp_up.begin() + static_cast<ptrdiff_t>(eid * n_ff_exp * H),
                                      B.exp_up.begin() + static_cast<ptrdiff_t>((eid + 1) * n_ff_exp * H));
                std::vector<float> ed(B.exp_down.begin() + static_cast<ptrdiff_t>(eid * H * n_ff_exp),
                                      B.exp_down.begin() + static_cast<ptrdiff_t>((eid + 1) * H * n_ff_exp));
                auto g = ref_matvec(eg, n_ff_exp, H, fn);
                auto u = ref_matvec(eu, n_ff_exp, H, fn);
                for (int i = 0; i < n_ff_exp; ++i) {
                    g[static_cast<size_t>(i)] = (g[static_cast<size_t>(i)] / (1.0 + std::exp(-g[static_cast<size_t>(i)]))) * u[static_cast<size_t>(i)];
                }
                auto d = ref_matvec(ed, H, n_ff_exp, g);
                for (int i = 0; i < H; ++i) ffn_out[static_cast<size_t>(i)] += wt * d[static_cast<size_t>(i)];
            }
            auto sg = ref_matvec(B.sh_gate, n_ff_shexp, H, fn);
            auto su = ref_matvec(B.sh_up,   n_ff_shexp, H, fn);
            for (int i = 0; i < n_ff_shexp; ++i) {
                sg[static_cast<size_t>(i)] = (sg[static_cast<size_t>(i)] / (1.0 + std::exp(-sg[static_cast<size_t>(i)]))) * su[static_cast<size_t>(i)];
            }
            auto sd = ref_matvec(B.sh_down, H, n_ff_shexp, sg);
            for (int i = 0; i < H; ++i) ffn_out[static_cast<size_t>(i)] += sd[static_cast<size_t>(i)];
        }
        for (int i = 0; i < H; ++i) h[static_cast<size_t>(i)] += ffn_out[static_cast<size_t>(i)];
        return h;
    }

    void ref_trunk_step(int tok_id, int pos, std::vector<RefKv>& kvs,
                        std::vector<double>& out_h_normed, std::vector<double>& out_logits) const {
        std::vector<double> h(static_cast<size_t>(H));
        for (int i = 0; i < H; ++i) h[static_cast<size_t>(i)] = static_cast<double>(tok_embd[static_cast<size_t>(tok_id * H + i)]);
        for (int il = 0; il < n_trunk_layers; ++il) {
            h = ref_run_block(il, h, pos, kvs[static_cast<size_t>(il)]);
        }
        out_h_normed = ref_rmsnorm(h, out_norm, rms_eps);
        out_logits   = ref_matvec(output_w, n_vocab, H, out_h_normed);
    }

    void ref_nextn_step(const std::vector<double>& prev_h, int tok_id, int pos, RefKv& mtp_kv,
                        std::vector<double>& out_h_normed, std::vector<double>& out_logits) const {
        const int il = n_trunk_layers;
        const auto& B = blocks[static_cast<size_t>(il)];
        const std::vector<float>& emb_tbl = (has_nextn_own_embd && !B.embed_tokens.empty()) ? B.embed_tokens : tok_embd;
        std::vector<double> emb(static_cast<size_t>(H));
        for (int i = 0; i < H; ++i) emb[static_cast<size_t>(i)] = static_cast<double>(emb_tbl[static_cast<size_t>(tok_id * H + i)]);

        auto en = ref_rmsnorm(emb, B.enorm, rms_eps);
        auto hn = ref_rmsnorm(prev_h, B.hnorm, rms_eps);
        std::vector<double> cat(static_cast<size_t>(2 * H));
        std::copy(en.begin(), en.end(), cat.begin());
        std::copy(hn.begin(), hn.end(), cat.begin() + H);

        auto x = ref_matvec(B.eh_proj, H, 2 * H, cat);
        x = ref_run_block(il, x, pos, mtp_kv);

        out_h_normed = ref_rmsnorm(x, B.shared_head_norm, rms_eps);
        const std::vector<float>& head_tbl = (has_nextn_own_head && !B.shared_head_head.empty()) ? B.shared_head_head : output_w;
        out_logits = ref_matvec(head_tbl, n_vocab, H, out_h_normed);
    }
};

static int argmax_f32(const float* v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (v[i] > v[best]) best = i;
    return best;
}

static int argmax_f64(const std::vector<double>& v) {
    int best = 0;
    for (size_t i = 1; i < v.size(); ++i) if (v[i] > v[static_cast<size_t>(best)]) best = static_cast<int>(i);
    return best;
}

static float max_abs_diff_f32_f64(const float* a, const std::vector<double>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < b.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - static_cast<float>(b[i])));
    }
    return m;
}

static float max_abs_diff_f32(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

// ============================================================================
// Test 1: Glm4ChatTemplate + GLM-4 Special / EOS Tokenizer Handling
// ============================================================================
static void test_glm4_chat_template_and_tokenizer() {
    std::printf("[T1] Glm4ChatTemplate & GLM-4 Special/EOS Tokenizer...\n");
    Glm4ChatTemplate tpl;
    CHECK(std::string(tpl.name()) == "glm4", "Expected template name 'glm4', got '%s'", tpl.name());

    const std::string t1_no_think = tpl.format_messages({
        {"system", "Be concise."},
        {"user", "Hi"},
    }, /*enable_thinking=*/false);
    const std::string no_think = tpl.format_messages({
        {"system", "Be concise."},
        {"user", "Hi"},
        {"assistant", "Hello!"},
        {"user", "2+2?"},
    }, /*enable_thinking=*/false);
    const std::string exp_no_think =
        "[gMASK]<sop><|system|>\nBe concise.<|user|>\nHi/nothink<|assistant|>\n<think></think>Hello!<|user|>\n2+2?/nothink<|assistant|>\n<think></think>";
    CHECK(no_think == exp_no_think, "Glm4ChatTemplate !enable_thinking mismatch:\n  got: %s\n  exp: %s",
          no_think.c_str(), exp_no_think.c_str());
    CHECK(no_think.rfind(t1_no_think + "Hello!", 0) == 0,
          "Glm4ChatTemplate Turn 2 must preserve 100%% byte-exact Turn 1 KV prefix!");

    const std::string already_nt = tpl.format_messages({{"user", "Fast/nothink"}}, false);
    CHECK(already_nt == "[gMASK]<sop><|user|>\nFast/nothink<|assistant|>\n<think></think>",
          "Glm4ChatTemplate duplicated /nothink: %s", already_nt.c_str());

    const std::string think_on = tpl.format_messages({{"user", "Solve X"}}, /*enable_thinking=*/true);
    CHECK(think_on == "[gMASK]<sop><|user|>\nSolve X<|assistant|>",
          "Glm4ChatTemplate enable_thinking mismatch: %s", think_on.c_str());

    SyntheticGlm4MoE fx;
    fx.init_random(101);
    CpuTokenizer tok;
    tok.build(fx.vocab, fx.tok_types, {}, "gpt2", fx.bos_id, fx.eos_id, fx.usr_id, false, fx.obs_id);
    CHECK(!tok.should_add_bos(), "GLM-4 tokenizer should not double-prepend BOS");
    CHECK(tok.is_eos(fx.eos_id), "<|endoftext|> must be EOS");
    CHECK(tok.is_eos(fx.usr_id), "<|user|> (eot) must be EOS");
    CHECK(tok.is_eos(fx.obs_id), "<|observation|> (eom) must be EOS");
    CHECK(!tok.is_eos(fx.ast_id), "<|assistant|> must NOT be EOS");
    CHECK(!tok.is_eos(65), "ASCII 'A' must NOT be EOS");

    auto ids = tok.encode("[gMASK]<sop><|user|>\nHi<|assistant|>\n<think></think>");
    CHECK(ids.size() >= 7, "Encoded sequence too short: %zu", ids.size());
    CHECK(ids[0] == fx.bos_id && ids[1] == fx.sop_id && ids[2] == fx.usr_id,
          "GLM-4 special tokens failed to encode atomically (%d,%d,%d vs %d,%d,%d)",
          ids[0], ids[1], ids[2], fx.bos_id, fx.sop_id, fx.usr_id);
    CHECK(ids[ids.size() - 2] == fx.thk_id && ids[ids.size() - 1] == fx.eth_id,
          "GLM-4 <think></think> tokens failed to encode atomically");
}

// ============================================================================
// Test 2 & 3: Synthetic `glm4moe` Trunk Parity (Air & 355B QK-Norm),
//             Batched vs Sequential, & Bit-Exact Rollback
// ============================================================================
static void test_glm4moe_trunk_parity(bool use_qk_norm, float routed_scaling, const char* tag) {
    std::printf("[T2/T3] Synthetic glm4moe trunk parity (%s: qk_norm=%d scale=%.1f)...\n",
                tag, use_qk_norm ? 1 : 0, routed_scaling);
    SyntheticGlm4MoE fx;
    fx.use_qk_norm = use_qk_norm;
    fx.routed_scaling = routed_scaling;
    fx.init_random(use_qk_norm ? 202 : 303);

    const std::string path = std::string("/tmp/test_orochi_glm4moe_") + tag + ".gguf";
    CHECK(fx.write_single(path, /*quantize_linear=*/false), "Failed writing synthetic glm4moe GGUF");

    CpuMoeEngine eng;
    CpuRuntimeConfig rt{};
    rt.n_threads = 4;
    rt.max_ctx = 128;
    rt.kv_use_q8 = false; // FP16 KV for tight FP64 reference comparison
    CHECK(eng.load(path, rt), "CpuMoeEngine::load failed on synthetic glm4moe");
    CHECK(eng.config().n_layer == fx.n_trunk_layers,
          "Expected trunk n_layer=%d (block_count - nextn_predict_layers), got %d",
          fx.n_trunk_layers, eng.config().n_layer);
    CHECK(eng.trailing_block_count() == fx.nextn_layers,
          "Expected trailing_block_count=%d, got %d", fx.nextn_layers, eng.trailing_block_count());
    CHECK(std::string(eng.chat_template().name()) == "glm4",
          "Expected Glm4ChatTemplate, got '%s'", eng.chat_template().name());
    CHECK(!eng.layers[0].is_moe && eng.layers[1].is_moe && eng.layers[2].is_moe,
          "Expected blk.0 dense and blk.1..2 MoE");

    // 1. Sequential forward vs independent FP64 scalar reference across 4 positions
    const std::vector<int> toks = {fx.bos_id, fx.sop_id, 65, 66};
    std::vector<SyntheticGlm4MoE::RefKv> ref_kvs(static_cast<size_t>(fx.n_trunk_layers));
    std::vector<std::vector<float>> seq_logits(toks.size());
    for (size_t i = 0; i < toks.size(); ++i) {
        seq_logits[i] = eng.forward_token(toks[i], static_cast<int>(i));
        std::vector<double> ref_h, ref_lg;
        fx.ref_trunk_step(toks[i], static_cast<int>(i), ref_kvs, ref_h, ref_lg);
        const float err = max_abs_diff_f32_f64(seq_logits[i].data(), ref_lg);
        const int got_am = argmax_f32(seq_logits[i].data(), fx.n_vocab);
        const int exp_am = argmax_f64(ref_lg);
        CHECK(err < 5e-2f, "%s pos=%zu max_abs_diff=%.6e (too high)", tag, i, err);
        CHECK(got_am == exp_am, "%s pos=%zu argmax mismatch got=%d exp=%d", tag, i, got_am, exp_am);
    }

    // 2. Batched K=4 forward vs sequential forward
    eng.reset_state();
    std::vector<std::vector<float>> batch_logits;
    eng.forward_batch_logits(toks.data(), 0, static_cast<int>(toks.size()), batch_logits, false);
    CHECK(batch_logits.size() == toks.size(), "Batch logits count mismatch");
    for (size_t i = 0; i < toks.size(); ++i) {
        const float diff = max_abs_diff_f32(batch_logits[i].data(), seq_logits[i].data(), static_cast<size_t>(fx.n_vocab));
        CHECK(diff < 1e-4f, "%s batch vs seq pos=%zu diff=%.6e", tag, i, diff);
        CHECK(argmax_f32(batch_logits[i].data(), fx.n_vocab) == argmax_f32(seq_logits[i].data(), fx.n_vocab),
              "%s batch vs seq pos=%zu argmax mismatch", tag, i);
    }

    // 3. Bit-exact rollback_to(2) parity (`0.000e+00`)
    eng.rollback_to(2);
    auto r2 = eng.forward_token(toks[2], 2);
    auto r3 = eng.forward_token(toks[3], 3);
    const float rb_diff = std::max(
        max_abs_diff_f32(r2.data(), seq_logits[2].data(), static_cast<size_t>(fx.n_vocab)),
        max_abs_diff_f32(r3.data(), seq_logits[3].data(), static_cast<size_t>(fx.n_vocab)));
    CHECK(rb_diff == 0.0f, "%s rollback_to(2) diff=%.6e (expected 0.000e+00)", tag, rb_diff);

    eng.unload();
    std::remove(path.c_str());
}

// ============================================================================
// Test 4: 4-Slot Multi-User Batched Decode vs Solo Parity (`0.000e+00`)
// ============================================================================
static void test_glm4moe_4slot_parity() {
    std::printf("[T4] Synthetic glm4moe 4-slot multi-user decode vs solo parity...\n");
    SyntheticGlm4MoE fx;
    fx.use_qk_norm = true;
    fx.routed_scaling = 2.5f;
    fx.init_random(404);

    const std::string path = "/tmp/test_orochi_glm4moe_4slot.gguf";
    CHECK(fx.write_single(path, /*quantize_linear=*/true), "Failed writing 4-slot synthetic GGUF");

    CpuMoeEngine eng;
    CpuRuntimeConfig rt{};
    rt.n_threads = 4;
    rt.max_ctx = 128;
    rt.kv_use_q8 = true; // Exercise Q8 KV cache in multi-slot too!
    CHECK(eng.load(path, rt), "Failed loading 4-slot glm4moe");

    const std::vector<std::vector<int>> prompts = {
        {fx.bos_id, fx.sop_id, 65},
        {fx.bos_id, fx.sop_id, 70, 71, 72},
        {fx.bos_id, fx.sop_id, 80, 81},
        {fx.bos_id, fx.sop_id, 90, 91, 92, 93},
    };
    const int n_steps = 3;
    const int N = static_cast<int>(prompts.size());
    const int V = fx.n_vocab;

    // 1. Solo reference for each of the 4 slots
    std::vector<std::vector<std::vector<float>>> solo_logits(static_cast<size_t>(N));
    std::vector<std::vector<int>> solo_next_toks(static_cast<size_t>(N));
    for (int s = 0; s < N; ++s) {
        eng.reset_state();
        std::vector<float> lg;
        for (size_t i = 0; i < prompts[static_cast<size_t>(s)].size(); ++i) {
            lg = eng.forward_token(prompts[static_cast<size_t>(s)][i], static_cast<int>(i));
        }
        int cur_tok = argmax_f32(lg.data(), V);
        int pos = static_cast<int>(prompts[static_cast<size_t>(s)].size());
        for (int st = 0; st < n_steps; ++st) {
            auto step_lg = eng.forward_token(cur_tok, pos++);
            solo_next_toks[static_cast<size_t>(s)].push_back(cur_tok);
            solo_logits[static_cast<size_t>(s)].push_back(step_lg);
            cur_tok = argmax_f32(step_lg.data(), V);
        }
    }

    // 2. 4-slot concurrent batched decode via `forward_multi_slot_decode`
    struct MiniSlot {
        std::vector<TieredKvLayerCache> kv;
        std::vector<float> ssm, conv;
        RecurrentSnapshot snap;
        std::vector<CpuMoeEngine::DnReplayStep> rlog;
        size_t rlen = 0;
        bool save_p = false;
        int cur_pos = 0;
        int next_tok = 0;
    };
    std::vector<MiniSlot> slots(static_cast<size_t>(N));
    for (int s = 0; s < N; ++s) {
        auto& sl = slots[static_cast<size_t>(s)];
        eng.init_slot_storage(sl.kv, sl.ssm, sl.conv, sl.snap, sl.rlen, sl.save_p, sl.cur_pos);
        eng.swap_slot_storage(sl.kv, sl.ssm, sl.conv, sl.snap, sl.rlog, sl.rlen, sl.save_p, sl.cur_pos);
        std::vector<float> lg;
        for (size_t i = 0; i < prompts[static_cast<size_t>(s)].size(); ++i) {
            lg = eng.forward_token(prompts[static_cast<size_t>(s)][i], static_cast<int>(i));
        }
        sl.next_tok = argmax_f32(lg.data(), V);
        eng.swap_slot_storage(sl.kv, sl.ssm, sl.conv, sl.snap, sl.rlog, sl.rlen, sl.save_p, sl.cur_pos);
    }

    float worst_diff = 0.0f;
    std::vector<float> flat_out(static_cast<size_t>(N * V));
    for (int st = 0; st < n_steps; ++st) {
        std::vector<CpuMoeEngine::SlotStepView> views(static_cast<size_t>(N));
        for (int s = 0; s < N; ++s) {
            auto& sl = slots[static_cast<size_t>(s)];
            views[static_cast<size_t>(s)].kv_layers       = &sl.kv;
            views[static_cast<size_t>(s)].dn_ssm_state    = &sl.ssm;
            views[static_cast<size_t>(s)].dn_conv_state   = &sl.conv;
            views[static_cast<size_t>(s)].auto_base_snap  = &sl.snap;
            views[static_cast<size_t>(s)].dn_replay_log   = &sl.rlog;
            views[static_cast<size_t>(s)].dn_replay_len   = &sl.rlen;
            views[static_cast<size_t>(s)].dn_save_pending = &sl.save_p;
            views[static_cast<size_t>(s)].cur_pos         = &sl.cur_pos;
            views[static_cast<size_t>(s)].token_id        = sl.next_tok;
            views[static_cast<size_t>(s)].pos             = sl.cur_pos;
            CHECK(sl.next_tok == solo_next_toks[static_cast<size_t>(s)][static_cast<size_t>(st)],
                  "4-slot input token mismatch slot=%d step=%d", s, st);
        }
        CHECK(eng.forward_multi_slot_decode(views.data(), N, flat_out.data()),
              "forward_multi_slot_decode failed at step %d", st);
        for (int s = 0; s < N; ++s) {
            const float* got = flat_out.data() + static_cast<size_t>(s * V);
            const float* exp = solo_logits[static_cast<size_t>(s)][static_cast<size_t>(st)].data();
            const float d = max_abs_diff_f32(got, exp, static_cast<size_t>(V));
            worst_diff = std::max(worst_diff, d);
            slots[static_cast<size_t>(s)].next_tok = argmax_f32(got, V);
        }
    }
    std::printf("  4-slot vs solo max_abs_diff = %.3e\n", worst_diff);
    CHECK(worst_diff == 0.0f, "4-slot vs solo parity failed: max_abs_diff=%.6e (expected 0.000e+00)", worst_diff);

    eng.unload();
    std::remove(path.c_str());
}

// ============================================================================
// Test 5: Embedded Native 1-Tap MTP (`blk.{n_layer}.nextn.*`) Auto-Attach,
//         FP64 Reference Parity, Multi-Shard GGUF, & End-to-End Greedy Parity
// ============================================================================
static void test_glm4moe_embedded_mtp(bool multi_shard) {
    std::printf("[T5] Embedded Native 1-Tap MTP (multi_shard=%s)...\n", multi_shard ? "YES" : "NO");
    SyntheticGlm4MoE fx;
    fx.use_qk_norm = false;
    fx.routed_scaling = 1.0f;
    fx.has_nextn_own_embd = true;
    fx.has_nextn_own_head = true;
    fx.init_random(multi_shard ? 505 : 606);

    const std::string s1 = multi_shard
        ? "/tmp/test_orochi_glm4moe_ms-00001-of-00002.gguf"
        : "/tmp/test_orochi_glm4moe_emb_mtp.gguf";
    const std::string s2 = "/tmp/test_orochi_glm4moe_ms-00002-of-00002.gguf";

    if (multi_shard) {
        CHECK(fx.write_two_shards(s1, s2, /*quantize_linear=*/false), "Failed writing 2-shard synthetic glm4moe");
    } else {
        CHECK(fx.write_single(s1, /*quantize_linear=*/false), "Failed writing single-file synthetic glm4moe");
    }

    // 1. Auto-attach with empty draft_path AND with draft_path == trunk_path (ZERO extra file/RAM!)
    {
        CpuMoeEngine eng;
        CpuRuntimeConfig rt{};
        rt.n_threads = 4;
        rt.max_ctx = 128;
        rt.kv_use_q8 = false;
        rt.spec_head_max_k = 4;
        rt.spec_head_pack_policy = CpuPackPolicy::NONE; // Keep FP32 weights lossless for exact FP64 reference check!
        CHECK(eng.load(s1, rt), "Failed loading glm4moe for embedded MTP");
        if (multi_shard) {
            CHECK(eng.shard_paths().size() == 2, "Expected 2 shards loaded, got %zu", eng.shard_paths().size());
        }

        // Case A: empty draft path
        std::string active_draft;
        auto d_empty = SpecDrafterFactory::create(eng, nullptr, "", rt, &active_draft);
        CHECK(d_empty != nullptr && std::string(d_empty->mode_name()) == "mtp",
              "SpecDrafterFactory::create(empty) failed to auto-attach embedded mtp (got %s)",
              d_empty ? d_empty->mode_name() : "null");
        CHECK(d_empty->is_neural_drafter(), "Embedded MTP must report is_neural_drafter() == true");
        CHECK(!active_draft.empty(), "active_draft_path should be populated for embedded MTP");
        auto* head = static_cast<UniversalSpecHeadDrafter*>(d_empty.get());
        CHECK(head->is_embedded(), "Expected is_embedded() == true");
        CHECK(head->file_bytes() == 0, "Embedded MTP must have 0 extra mmap bytes (got %zu)", head->file_bytes());
        CHECK(head->config().is_moe && head->config().router_sigmoid && head->config().hidden_is_normed && !head->config().concat_hn_first,
              "Embedded MTP config flags mismatch");

        // Verify trunk tap spec was wired to capture_final_normed
        const TrunkTapSpec tspec = head->required_trunk_taps();
        CHECK(tspec.capture_final_normed && !tspec.capture_final_raw && tspec.aux_layer_ids.empty(),
              "Embedded GLM-4.5 MTP must request capture_final_normed=true");

        // 2. Compare embedded MTP step-0 and step-1 against independent FP64 scalar reference!
        std::vector<SyntheticGlm4MoE::RefKv> ref_trunk_kvs(static_cast<size_t>(fx.n_trunk_layers));
        SyntheticGlm4MoE::RefKv ref_mtp_kv;
        std::vector<double> ref_h0, ref_lg0;
        const int tok0 = 65;
        auto trunk_lg0 = eng.forward_token(tok0, 0);
        fx.ref_trunk_step(tok0, 0, ref_trunk_kvs, ref_h0, ref_lg0);

        const TrunkTapView taps0 = eng.aux_hidden_states();
        CHECK(taps0.valid_for(1) && taps0.final_normed_ptr != nullptr, "TrunkTapView missing final_normed_ptr");
        const int anchor_tok = argmax_f32(trunk_lg0.data(), fx.n_vocab);

        const TrunkDraftViews tv = TrunkDraftViews::from_engine(eng, nullptr);
        std::vector<float> mtp_h0(static_cast<size_t>(fx.H));
        std::vector<float> mtp_lg0(static_cast<size_t>(fx.n_vocab));
        const int pred0 = head->forward_step(taps0.final_normed_ptr, anchor_tok, 0, tv,
                                             mtp_h0.data(), nullptr, mtp_lg0.data());

        std::vector<double> ref_mtp_h0, ref_mtp_lg0;
        fx.ref_nextn_step(ref_h0, anchor_tok, 0, ref_mtp_kv, ref_mtp_h0, ref_mtp_lg0);
        const float err0 = max_abs_diff_f32_f64(mtp_lg0.data(), ref_mtp_lg0);
        const int exp_pred0 = argmax_f64(ref_mtp_lg0);
        CHECK(err0 < 5e-3f, "Embedded MTP step-0 max_abs_diff=%.6e", err0);
        CHECK(pred0 == exp_pred0, "Embedded MTP step-0 argmax got=%d exp=%d", pred0, exp_pred0);

        // Step 1: feed recycled post-shared_head_norm hidden state `mtp_h0` + `pred0` at pos=1!
        std::vector<float> mtp_h1(static_cast<size_t>(fx.H));
        std::vector<float> mtp_lg1(static_cast<size_t>(fx.n_vocab));
        const int pred1 = head->forward_step(mtp_h0.data(), pred0, 1, tv,
                                             mtp_h1.data(), nullptr, mtp_lg1.data());
        std::vector<double> ref_mtp_h1, ref_mtp_lg1;
        fx.ref_nextn_step(ref_mtp_h0, pred0, 1, ref_mtp_kv, ref_mtp_h1, ref_mtp_lg1);
        const float err1 = max_abs_diff_f32_f64(mtp_lg1.data(), ref_mtp_lg1);
        const int exp_pred1 = argmax_f64(ref_mtp_lg1);
        CHECK(err1 < 5e-3f, "Embedded MTP step-1 max_abs_diff=%.6e", err1);
        CHECK(pred1 == exp_pred1, "Embedded MTP step-1 argmax got=%d exp=%d", pred1, exp_pred1);
        std::printf("  Embedded MTP FP64 parity: step0_err=%.3e (tok=%d) step1_err=%.3e (tok=%d)\n",
                    err0, pred0, err1, pred1);

        // Case B: draft_path explicitly matches trunk path
        auto d_same = SpecDrafterFactory::create(eng, nullptr, s1, rt, &active_draft);
        CHECK(d_same != nullptr && std::string(d_same->mode_name()) == "mtp",
              "SpecDrafterFactory::create(trunk_path) failed to auto-attach embedded mtp");
        CHECK(static_cast<UniversalSpecHeadDrafter*>(d_same.get())->is_embedded(),
              "draft_path==trunk_path must attach zero-copy embedded MTP");
    }

    // 3. End-to-End CpuSpeculativeSession Greedy Parity: Embedded MTP ON vs Spec OFF!
    {
        CpuSpeculativeSession sess;
        sess.n_threads = 4;
        sess.max_ctx = 128;
        sess.max_slots = 1;
        sess.draft_k = 4;
        sess.spec_enabled = true;
        CHECK(sess.load_models(s1, ""), "CpuSpeculativeSession::load_models failed on glm4moe");
        CHECK(sess.spec_mode_str() == "mtp",
              "Expected CpuSpeculativeSession spec_mode == 'mtp', got '%s'", sess.spec_mode_str().c_str());

        const std::string prompt = sess.format_messages({{"user", "ABC"}}, false);

        std::vector<int32_t> toks_spec_on;
        sess.spec_enabled = true;
        sess.reset_state();
        auto res_on = sess.generate(prompt, 12, /*temp=*/0.0f, 0.95f, 20, {},
                                    [](const std::string&, int) { return true; }, &toks_spec_on);

        std::vector<int32_t> toks_spec_off;
        sess.spec_enabled = false;
        sess.reset_state();
        auto res_off = sess.generate(prompt, 12, /*temp=*/0.0f, 0.95f, 20, {},
                                     [](const std::string&, int) { return true; }, &toks_spec_off);

        CHECK(!toks_spec_on.empty(), "Embedded MTP session generated 0 tokens");
        CHECK(toks_spec_on == toks_spec_off,
              "Embedded MTP greedy parity mismatch: spec_on(%zu) vs spec_off(%zu) text='%s' vs '%s'",
              toks_spec_on.size(), toks_spec_off.size(), res_on.text.c_str(), res_off.text.c_str());
        std::printf("  End-to-end embedded MTP greedy parity: %zu/%zu exact tokens (multi_shard=%s)\n",
                    toks_spec_on.size(), toks_spec_off.size(), multi_shard ? "YES" : "NO");
    }

    std::remove(s1.c_str());
    if (multi_shard) std::remove(s2.c_str());
}

int main() {
    test_glm4_chat_template_and_tokenizer();
    test_glm4moe_trunk_parity(/*use_qk_norm=*/false, /*routed_scaling=*/1.0f, "air");
    test_glm4moe_trunk_parity(/*use_qk_norm=*/true,  /*routed_scaling=*/2.5f, "355b");
    test_glm4moe_4slot_parity();
    test_glm4moe_embedded_mtp(/*multi_shard=*/false);
    test_glm4moe_embedded_mtp(/*multi_shard=*/true);

    if (g_failures > 0) {
        std::fprintf(stderr, "\n[test_cpu_glm4moe] FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("\n[test_cpu_glm4moe] ALL TESTS PASSED!\n");
    return 0;
}
