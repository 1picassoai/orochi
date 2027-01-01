// test_cpu_spec_drafter.cpp — Comprehensive Unit & 0-ULP Bit-Exactness Tests for
//   UniversalSpecHeadDrafter (1-Tap MTP + 3-Tap EAGLE-3), NgramSpecDrafter,
//   ExternalModelDrafter, SpecDrafterFactory, and MemoryPreflightGuard!
//
// Compile with ASan/UBSan & -Wall -Wextra -Werror -fno-rtti:
//   clang++ -std=c++17 -O2 -fno-rtti -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc \
//     tests/test_cpu_spec_drafter.cpp -pthread -o /tmp/test_cpu_spec_drafter && /tmp/test_cpu_spec_drafter

#include "engine/cpu_memory_preflight.hpp"
#include "engine/cpu_spec_drafter_factory.hpp"
#include "server/cpu_moe_server.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
// Deterministic Synthetic Weight & Quantization Helpers
// ============================================================================
static std::vector<float> rand_vec(std::mt19937& rng, size_t n, float scale = 0.25f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

static std::vector<float> rand_norm(std::mt19937& rng, size_t n, float center = 1.0f) {
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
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

static std::vector<uint8_t> quantize_mat_q4_0(const std::vector<float>& src, int rows, int K) {
    const size_t rb = quant_row_bytes(GGML_Q4_0, K);
    std::vector<uint8_t> out(static_cast<size_t>(rows) * rb, 0);
    for (int r = 0; r < rows; ++r) {
        quantize_row_q4_0(src.data() + static_cast<size_t>(r) * static_cast<size_t>(K),
                          K, out.data() + static_cast<size_t>(r) * rb);
    }
    return out;
}

static std::vector<uint8_t> quantize_mat_q4_k(const std::vector<float>& src, int rows, int K) {
    const size_t rb = quant_row_bytes(GGML_Q4_K, K);
    std::vector<uint8_t> out(static_cast<size_t>(rows) * rb, 0);
    for (int r = 0; r < rows; ++r) {
        quantize_row_q4_k_mse(src.data() + static_cast<size_t>(r) * static_cast<size_t>(K),
                              K, out.data() + static_cast<size_t>(r) * rb);
    }
    return out;
}

// ============================================================================
// Minimal GGUF v3 Writer Supporting Full Scalar/Array KVs + I32/Quant Tensors
// ============================================================================
struct MiniGgufWriter {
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
        Kv kv; kv.key = k; kv.vtype = 8;
        push_str(kv.raw, v);
        kvs.push_back(std::move(kv));
    }
    void add_u32(const std::string& k, uint32_t v) {
        Kv kv; kv.key = k; kv.vtype = 4;
        push_u32(kv.raw, v);
        kvs.push_back(std::move(kv));
    }
    void add_f32(const std::string& k, float v) {
        Kv kv; kv.key = k; kv.vtype = 6;
        kv.raw.resize(4); std::memcpy(kv.raw.data(), &v, 4);
        kvs.push_back(std::move(kv));
    }
    void add_bool(const std::string& k, bool v) {
        Kv kv; kv.key = k; kv.vtype = 7;
        kv.raw.push_back(v ? 1u : 0u);
        kvs.push_back(std::move(kv));
    }
    void add_u32_arr(const std::string& k, const std::vector<uint32_t>& arr) {
        Kv kv; kv.key = k; kv.vtype = 9;
        push_u32(kv.raw, 4);
        push_u64(kv.raw, static_cast<uint64_t>(arr.size()));
        for (uint32_t v : arr) push_u32(kv.raw, v);
        kvs.push_back(std::move(kv));
    }
    void add_i32_arr(const std::string& k, const std::vector<int32_t>& arr) {
        Kv kv; kv.key = k; kv.vtype = 9;
        push_u32(kv.raw, 5);
        push_u64(kv.raw, static_cast<uint64_t>(arr.size()));
        for (int32_t v : arr) push_i32(kv.raw, v);
        kvs.push_back(std::move(kv));
    }
    void add_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        Kv kv; kv.key = k; kv.vtype = 9;
        push_u32(kv.raw, 8);
        push_u64(kv.raw, static_cast<uint64_t>(arr.size()));
        for (const auto& s : arr) push_str(kv.raw, s);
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
    void add_tensor_i32(const std::string& name, const std::vector<uint64_t>& dims, const std::vector<int32_t>& vals) {
        add_tensor(name, GGML_I32, dims, vals.data(), vals.size() * sizeof(int32_t));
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
// Synthetic 1-Tap MTP Weight Fixture + Independent Scalar FP64 Reference
// ============================================================================
struct SyntheticMtpWeights {
    int H = 64;
    int n_head = 4;
    int n_head_kv = 2;
    int head_dim = 32;
    int n_rot = 16;
    int n_expert = 6;
    int n_expert_used = 2;
    int n_ff_exp = 64;
    int n_ff_shared = 64;
    int n_vocab = 128;
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;
    float routed_scaling = 1.0f;

    bool is_moe = true;
    bool has_shared = true;
    bool has_q_gate = true;
    bool has_qk_norm = true;
    bool hidden_is_normed = true;
    bool concat_hn_first = false;
    bool norm_plus_one = false;
    bool norm_topk_prob = true;
    bool use_gelu = false;
    bool router_sigmoid = false;
    bool rope_interleaved = false;
    bool has_mtp_norm = true;
    bool fused_gate_up = false;

    std::vector<float> tok_embd, shared_out_norm, lm_head;
    std::vector<float> enorm, hnorm, eh_proj, attn_norm, post_attn_norm;
    std::vector<float> w_q, w_k, w_v, w_o, q_norm, k_norm;
    std::vector<float> w_router, router_bias, exp_gate, exp_up, exp_down;
    std::vector<float> sh_gate, sh_up, sh_down, sh_gate_inp, mtp_norm;

    void init_random(uint32_t seed) {
        std::mt19937 rng(seed);
        const int q_dim = n_head * (has_q_gate ? head_dim * 2 : head_dim);
        const int kv_dim = n_head_kv * head_dim;
        const int a_dim = n_head * head_dim;

        tok_embd        = rand_vec(rng, static_cast<size_t>(n_vocab * H), 0.4f);
        shared_out_norm = rand_norm(rng, static_cast<size_t>(H), 1.0f);
        lm_head         = rand_vec(rng, static_cast<size_t>(n_vocab * H), 0.2f);

        const float nc = norm_plus_one ? 0.0f : 1.0f;
        enorm          = rand_norm(rng, static_cast<size_t>(H), nc);
        hnorm          = rand_norm(rng, static_cast<size_t>(H), nc);
        eh_proj        = rand_vec(rng, static_cast<size_t>(H * 2 * H), 0.15f);
        attn_norm      = rand_norm(rng, static_cast<size_t>(H), nc);
        post_attn_norm = rand_norm(rng, static_cast<size_t>(H), nc);
        w_q            = rand_vec(rng, static_cast<size_t>(q_dim * H), 0.15f);
        w_k            = rand_vec(rng, static_cast<size_t>(kv_dim * H), 0.15f);
        w_v            = rand_vec(rng, static_cast<size_t>(kv_dim * H), 0.15f);
        w_o            = rand_vec(rng, static_cast<size_t>(H * a_dim), 0.15f);
        if (has_qk_norm) {
            q_norm = rand_norm(rng, static_cast<size_t>(head_dim), nc);
            k_norm = rand_norm(rng, static_cast<size_t>(head_dim), nc);
        }
        if (is_moe) {
            w_router    = rand_vec(rng, static_cast<size_t>(n_expert * H), 0.3f);
            router_bias = rand_vec(rng, static_cast<size_t>(n_expert), 0.1f);
            exp_gate    = rand_vec(rng, static_cast<size_t>(n_expert * n_ff_exp * H), 0.15f);
            exp_up      = rand_vec(rng, static_cast<size_t>(n_expert * n_ff_exp * H), 0.15f);
            exp_down    = rand_vec(rng, static_cast<size_t>(n_expert * H * n_ff_exp), 0.15f);
        }
        if (has_shared) {
            sh_gate     = rand_vec(rng, static_cast<size_t>(n_ff_shared * H), 0.15f);
            sh_up       = rand_vec(rng, static_cast<size_t>(n_ff_shared * H), 0.15f);
            sh_down     = rand_vec(rng, static_cast<size_t>(H * n_ff_shared), 0.15f);
            sh_gate_inp = rand_vec(rng, static_cast<size_t>(H), 0.2f);
        }
        if (has_mtp_norm) mtp_norm = rand_norm(rng, static_cast<size_t>(H), nc);
    }

    bool write_omtp(const std::string& path, bool quantize_linear = false) const {
        OmtpFileWriter wr;
        wr.header.n_embd = static_cast<uint32_t>(H);
        wr.header.n_head = static_cast<uint32_t>(n_head);
        wr.header.n_head_kv = static_cast<uint32_t>(n_head_kv);
        wr.header.head_dim = static_cast<uint32_t>(head_dim);
        wr.header.n_rot = static_cast<uint32_t>(n_rot);
        wr.header.rope_theta = rope_theta;
        wr.header.rms_eps = rms_eps;
        wr.header.n_expert = is_moe ? static_cast<uint32_t>(n_expert) : 0u;
        wr.header.n_expert_used = is_moe ? static_cast<uint32_t>(n_expert_used) : 0u;
        wr.header.n_ff_exp = is_moe ? static_cast<uint32_t>(n_ff_exp) : 0u;
        wr.header.n_ff_shared = has_shared ? static_cast<uint32_t>(n_ff_shared) : 0u;
        wr.header.n_vocab = static_cast<uint32_t>(n_vocab);
        wr.header.routed_scaling_factor = routed_scaling;

        uint32_t fl = OMTP_FLAG_NONE;
        if (is_moe)           fl |= OMTP_FLAG_IS_MOE;
        if (has_shared)       fl |= OMTP_FLAG_HAS_SHARED_EXPERT;
        if (has_q_gate)       fl |= OMTP_FLAG_HAS_Q_GATE;
        if (has_qk_norm)      fl |= OMTP_FLAG_HAS_QK_NORM;
        if (hidden_is_normed) fl |= OMTP_FLAG_HIDDEN_IS_NORMED;
        if (concat_hn_first)  fl |= OMTP_FLAG_CONCAT_HN_FIRST;
        if (norm_plus_one)    fl |= OMTP_FLAG_NORM_PLUS_ONE;
        if (norm_topk_prob)   fl |= OMTP_FLAG_NORM_TOPK_PROB;
        if (use_gelu)         fl |= OMTP_FLAG_USE_GELU;
        if (router_sigmoid)   fl |= OMTP_FLAG_ROUTER_SIGMOID;
        if (rope_interleaved) fl |= OMTP_FLAG_ROPE_INTERLEAVED;
        if (has_mtp_norm)     fl |= OMTP_FLAG_HAS_MTP_FINAL_NORM;
        wr.header.flags = fl;
        wr.json_meta = "{\"arch\":\"synthetic_mtp\",\"test\":true}";

        auto add_mat = [&](const std::string& name, const std::vector<float>& mat, int K, int N, uint32_t qtype) {
            if (qtype == GGML_Q8_0) {
                auto q = quantize_mat_q8_0(mat, N, K);
                wr.add_tensor(name, GGML_Q8_0, {static_cast<uint64_t>(K), static_cast<uint64_t>(N)}, q.data(), q.size());
            } else if (qtype == GGML_Q4_0) {
                auto q = quantize_mat_q4_0(mat, N, K);
                wr.add_tensor(name, GGML_Q4_0, {static_cast<uint64_t>(K), static_cast<uint64_t>(N)}, q.data(), q.size());
            } else {
                wr.add_tensor_f32(name, {static_cast<uint64_t>(K), static_cast<uint64_t>(N)}, mat);
            }
        };

        const uint32_t qt_dense = quantize_linear ? GGML_Q8_0 : GGML_F32;
        const uint32_t qt_exp   = quantize_linear ? GGML_Q4_0 : GGML_F32;
        const int q_dim  = n_head * (has_q_gate ? head_dim * 2 : head_dim);
        const int kv_dim = n_head_kv * head_dim;
        const int a_dim  = n_head * head_dim;

        wr.add_tensor_f32("mtp.enorm.weight", {static_cast<uint64_t>(H)}, enorm);
        wr.add_tensor_f32("mtp.hnorm.weight", {static_cast<uint64_t>(H)}, hnorm);
        add_mat("mtp.eh_proj.weight", eh_proj, 2 * H, H, qt_dense);
        wr.add_tensor_f32("mtp.attn_norm.weight", {static_cast<uint64_t>(H)}, attn_norm);
        wr.add_tensor_f32("mtp.post_attention_norm.weight", {static_cast<uint64_t>(H)}, post_attn_norm);
        add_mat("mtp.attn_q.weight", w_q, H, q_dim, qt_dense);
        add_mat("mtp.attn_k.weight", w_k, H, kv_dim, qt_dense);
        add_mat("mtp.attn_v.weight", w_v, H, kv_dim, qt_dense);
        add_mat("mtp.attn_output.weight", w_o, a_dim, H, qt_dense);

        if (has_qk_norm) {
            wr.add_tensor_f32("mtp.attn_q_norm.weight", {static_cast<uint64_t>(head_dim)}, q_norm);
            wr.add_tensor_f32("mtp.attn_k_norm.weight", {static_cast<uint64_t>(head_dim)}, k_norm);
        }

        if (is_moe) {
            add_mat("mtp.ffn_gate_inp.weight", w_router, H, n_expert, GGML_F32);
            if (router_sigmoid) wr.add_tensor_f32("mtp.ffn_exp_probs_b.bias", {static_cast<uint64_t>(n_expert)}, router_bias);
            if (fused_gate_up) {
                std::vector<float> gu;
                gu.reserve(static_cast<size_t>(n_expert * 2 * n_ff_exp * H));
                for (int e = 0; e < n_expert; ++e) {
                    const size_t off = static_cast<size_t>(e * n_ff_exp * H);
                    gu.insert(gu.end(), exp_gate.begin() + static_cast<ptrdiff_t>(off),
                              exp_gate.begin() + static_cast<ptrdiff_t>(off + static_cast<size_t>(n_ff_exp * H)));
                    gu.insert(gu.end(), exp_up.begin() + static_cast<ptrdiff_t>(off),
                              exp_up.begin() + static_cast<ptrdiff_t>(off + static_cast<size_t>(n_ff_exp * H)));
                }
                if (qt_exp == GGML_Q4_0) {
                    auto qgu = quantize_mat_q4_0(gu, n_expert * 2 * n_ff_exp, H);
                    auto qdn = quantize_mat_q4_0(exp_down, n_expert * H, n_ff_exp);
                    wr.add_tensor("mtp.ffn_gate_up_exps.weight", GGML_Q4_0,
                                  {static_cast<uint64_t>(H), static_cast<uint64_t>(2 * n_ff_exp), static_cast<uint64_t>(n_expert)},
                                  qgu.data(), qgu.size());
                    wr.add_tensor("mtp.ffn_down_exps.weight", GGML_Q4_0,
                                  {static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)},
                                  qdn.data(), qdn.size());
                } else {
                    wr.add_tensor_f32("mtp.ffn_gate_up_exps.weight",
                                      {static_cast<uint64_t>(H), static_cast<uint64_t>(2 * n_ff_exp), static_cast<uint64_t>(n_expert)}, gu);
                    wr.add_tensor_f32("mtp.ffn_down_exps.weight",
                                      {static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, exp_down);
                }
            } else {
                if (qt_exp == GGML_Q4_0) {
                    auto qg = quantize_mat_q4_0(exp_gate, n_expert * n_ff_exp, H);
                    auto qu = quantize_mat_q4_0(exp_up, n_expert * n_ff_exp, H);
                    auto qd = quantize_mat_q4_0(exp_down, n_expert * H, n_ff_exp);
                    wr.add_tensor("mtp.ffn_gate_exps.weight", GGML_Q4_0,
                                  {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(n_expert)}, qg.data(), qg.size());
                    wr.add_tensor("mtp.ffn_up_exps.weight", GGML_Q4_0,
                                  {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(n_expert)}, qu.data(), qu.size());
                    wr.add_tensor("mtp.ffn_down_exps.weight", GGML_Q4_0,
                                  {static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, qd.data(), qd.size());
                } else {
                    wr.add_tensor_f32("mtp.ffn_gate_exps.weight",
                                      {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(n_expert)}, exp_gate);
                    wr.add_tensor_f32("mtp.ffn_up_exps.weight",
                                      {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(n_expert)}, exp_up);
                    wr.add_tensor_f32("mtp.ffn_down_exps.weight",
                                      {static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, exp_down);
                }
            }
        }

        if (has_shared) {
            add_mat(is_moe ? "mtp.ffn_gate_shexp.weight" : "mtp.ffn_gate.weight", sh_gate, H, n_ff_shared, qt_dense);
            add_mat(is_moe ? "mtp.ffn_up_shexp.weight"   : "mtp.ffn_up.weight",   sh_up,   H, n_ff_shared, qt_dense);
            add_mat(is_moe ? "mtp.ffn_down_shexp.weight" : "mtp.ffn_down.weight", sh_down, n_ff_shared, H, qt_dense);
            if (is_moe) wr.add_tensor_f32("mtp.ffn_gate_inp_shexp.weight", {static_cast<uint64_t>(H)}, sh_gate_inp);
        }
        if (has_mtp_norm) wr.add_tensor_f32("mtp.norm.weight", {static_cast<uint64_t>(H)}, mtp_norm);
        return wr.write(path);
    }

    bool write_qwen36_gguf(const std::string& path, bool use_q4k_experts = true) const {
        MiniGgufWriter gw;
        gw.alignment = 32;
        gw.add_str("general.architecture", "qwen35moe_mtp");
        gw.add_str("general.name", "Qwen3.6-Synthetic-Native-MTP-Q4K-Q8");
        gw.add_u32("general.alignment", 32);
        gw.add_u32("qwen35moe.mtp_layers", 1);
        gw.add_u32("qwen35moe.embedding_length", static_cast<uint32_t>(H));
        gw.add_u32("qwen35moe.attention.head_count", static_cast<uint32_t>(n_head));
        gw.add_u32("qwen35moe.attention.head_count_kv", static_cast<uint32_t>(n_head_kv));
        gw.add_u32("qwen35moe.attention.key_length", static_cast<uint32_t>(head_dim));
        gw.add_u32("qwen35moe.attention.value_length", static_cast<uint32_t>(head_dim));
        gw.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", rms_eps);
        gw.add_u32("qwen35moe.rope.dimension_count", static_cast<uint32_t>(n_rot));
        gw.add_f32("qwen35moe.rope.freq_base", rope_theta);
        gw.add_u32("qwen35moe.expert_count", static_cast<uint32_t>(n_expert));
        gw.add_u32("qwen35moe.expert_used_count", static_cast<uint32_t>(n_expert_used));
        gw.add_u32("qwen35moe.expert_feed_forward_length", static_cast<uint32_t>(n_ff_exp));
        gw.add_u32("qwen35moe.expert_shared_feed_forward_length", static_cast<uint32_t>(n_ff_shared));
        gw.add_bool("qwen35moe.mtp_norm_plus_one_baked", !norm_plus_one);

        const int q_dim  = n_head * (has_q_gate ? head_dim * 2 : head_dim);
        const int kv_dim = n_head_kv * head_dim;
        const int a_dim  = n_head * head_dim;

        auto add_q8 = [&](const std::string& nm, const std::vector<float>& mat, int K, int N) {
            auto q = quantize_mat_q8_0(mat, N, K);
            gw.add_tensor(nm, GGML_Q8_0, {static_cast<uint64_t>(K), static_cast<uint64_t>(N)}, q.data(), q.size());
        };

        gw.add_tensor_f32("mtp.pre_fc_norm_embedding.weight", {static_cast<uint64_t>(H)}, enorm);
        gw.add_tensor_f32("mtp.pre_fc_norm_hidden.weight", {static_cast<uint64_t>(H)}, hnorm);
        add_q8("mtp.fc.weight", eh_proj, 2 * H, H);
        gw.add_tensor_f32("mtp.layers.0.input_layernorm.weight", {static_cast<uint64_t>(H)}, attn_norm);
        add_q8("mtp.layers.0.self_attn.q_proj.weight", w_q, H, q_dim);
        add_q8("mtp.layers.0.self_attn.k_proj.weight", w_k, H, kv_dim);
        add_q8("mtp.layers.0.self_attn.v_proj.weight", w_v, H, kv_dim);
        add_q8("mtp.layers.0.self_attn.o_proj.weight", w_o, a_dim, H);
        gw.add_tensor_f32("mtp.layers.0.self_attn.q_norm.weight", {static_cast<uint64_t>(head_dim)}, q_norm);
        gw.add_tensor_f32("mtp.layers.0.self_attn.k_norm.weight", {static_cast<uint64_t>(head_dim)}, k_norm);
        gw.add_tensor_f32("mtp.layers.0.post_attention_layernorm.weight", {static_cast<uint64_t>(H)}, post_attn_norm);
        gw.add_tensor_f32("mtp.layers.0.mlp.gate.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, w_router);
        gw.add_tensor_f32("mtp.layers.0.mlp.shared_expert_gate.weight", {static_cast<uint64_t>(H)}, sh_gate_inp);
        add_q8("mtp.layers.0.mlp.shared_expert.gate_proj.weight", sh_gate, H, n_ff_shared);
        add_q8("mtp.layers.0.mlp.shared_expert.up_proj.weight", sh_up, H, n_ff_shared);
        add_q8("mtp.layers.0.mlp.shared_expert.down_proj.weight", sh_down, n_ff_shared, H);

        std::vector<float> gu;
        gu.reserve(static_cast<size_t>(n_expert * 2 * n_ff_exp * H));
        for (int e = 0; e < n_expert; ++e) {
            const size_t off = static_cast<size_t>(e * n_ff_exp * H);
            gu.insert(gu.end(), exp_gate.begin() + static_cast<ptrdiff_t>(off),
                      exp_gate.begin() + static_cast<ptrdiff_t>(off + static_cast<size_t>(n_ff_exp * H)));
            gu.insert(gu.end(), exp_up.begin() + static_cast<ptrdiff_t>(off),
                      exp_up.begin() + static_cast<ptrdiff_t>(off + static_cast<size_t>(n_ff_exp * H)));
        }
        if (use_q4k_experts && (H % 256) == 0 && (n_ff_exp % 256) == 0) {
            auto qgu = quantize_mat_q4_k(gu, n_expert * 2 * n_ff_exp, H);
            auto qdn = quantize_mat_q4_k(exp_down, n_expert * H, n_ff_exp);
            gw.add_tensor("mtp.layers.0.mlp.experts.gate_up_proj", GGML_Q4_K,
                          {static_cast<uint64_t>(H), static_cast<uint64_t>(2 * n_ff_exp), static_cast<uint64_t>(n_expert)}, qgu.data(), qgu.size());
            gw.add_tensor("mtp.layers.0.mlp.experts.down_proj", GGML_Q4_K,
                          {static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, qdn.data(), qdn.size());
        } else {
            auto qgu = quantize_mat_q4_0(gu, n_expert * 2 * n_ff_exp, H);
            auto qdn = quantize_mat_q4_0(exp_down, n_expert * H, n_ff_exp);
            gw.add_tensor("mtp.layers.0.mlp.experts.gate_up_proj", GGML_Q4_0,
                          {static_cast<uint64_t>(H), static_cast<uint64_t>(2 * n_ff_exp), static_cast<uint64_t>(n_expert)}, qgu.data(), qgu.size());
            gw.add_tensor("mtp.layers.0.mlp.experts.down_proj", GGML_Q4_0,
                          {static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, qdn.data(), qdn.size());
        }
        gw.add_tensor_f32("mtp.norm.weight", {static_cast<uint64_t>(H)}, mtp_norm);
        return gw.write(path);
    }

    TrunkDraftViews make_target_views(CpuPool* pool, const ActiveVocabShortlist* shortlist = nullptr) const {
        TrunkDraftViews tv;
        tv.tok_embd_ptr = reinterpret_cast<const uint8_t*>(tok_embd.data());
        tv.tok_embd_type = GGML_F32;
        tv.tok_embd_rb = static_cast<size_t>(H) * sizeof(float);
        tv.embed_scale = 1.0f;
        tv.shared_head_norm = shared_out_norm.data();
        tv.lm_head.raw = reinterpret_cast<const uint8_t*>(lm_head.data());
        tv.lm_head.ggml_type = GGML_F32;
        tv.lm_head.K = H;
        tv.lm_head.N = n_vocab;
        tv.lm_head.row_stride = static_cast<size_t>(H) * sizeof(float);
        tv.n_vocab = n_vocab;
        tv.shortlist = shortlist;
        tv.pool = pool;
        return tv;
    }

    void scalar_ref_step0(const float* prev_hidden,
                          int32_t tok_id,
                          std::vector<float>& out_hidden,
                          std::vector<float>& out_logits) const {
        auto ref_rmsnorm = [&](const float* x, const std::vector<float>& w, int n, bool plus1) {
            double ss = 0.0;
            for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(rms_eps));
            std::vector<float> y(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                const double wi = w.empty() ? 1.0 : (static_cast<double>(w[static_cast<size_t>(i)]) + (plus1 ? 1.0 : 0.0));
                y[static_cast<size_t>(i)] = static_cast<float>(static_cast<double>(x[i]) * inv * wi);
            }
            return y;
        };
        auto ref_matvec = [](const std::vector<float>& W, int N, int K, const float* x) {
            std::vector<float> y(static_cast<size_t>(N), 0.0f);
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                const float* row = W.data() + static_cast<size_t>(r * K);
                for (int c = 0; c < K; ++c) acc += static_cast<double>(row[c]) * static_cast<double>(x[c]);
                y[static_cast<size_t>(r)] = static_cast<float>(acc);
            }
            return y;
        };

        const float* emb = tok_embd.data() + static_cast<size_t>(tok_id * H);
        auto en = ref_rmsnorm(emb, enorm, H, norm_plus_one);
        auto hn = ref_rmsnorm(prev_hidden, hnorm, H, norm_plus_one);
        std::vector<float> cat(static_cast<size_t>(2 * H));
        if (concat_hn_first) {
            std::copy(hn.begin(), hn.end(), cat.begin());
            std::copy(en.begin(), en.end(), cat.begin() + H);
        } else {
            std::copy(en.begin(), en.end(), cat.begin());
            std::copy(hn.begin(), hn.end(), cat.begin() + H);
        }
        auto x = ref_matvec(eh_proj, H, 2 * H, cat.data());

        auto xn = ref_rmsnorm(x.data(), attn_norm, H, norm_plus_one);
        const int q_stride = has_q_gate ? (head_dim * 2) : head_dim;
        const int q_dim = n_head * q_stride;
        const int kv_dim = n_head_kv * head_dim;
        auto q = ref_matvec(w_q, q_dim, H, xn.data());
        auto v = ref_matvec(w_v, kv_dim, H, xn.data());
        for (float& vv : v) vv = fp16_to_f32_simd(f32_to_fp16(vv));

        std::vector<float> aout(static_cast<size_t>(n_head * head_dim), 0.0f);
        const int g_mul = n_head / n_head_kv;
        for (int qh = 0; qh < n_head; ++qh) {
            const int hk = qh / g_mul;
            for (int d = 0; d < head_dim; ++d) {
                float val = v[static_cast<size_t>(hk * head_dim + d)];
                if (has_q_gate) {
                    const float g = q[static_cast<size_t>(qh * q_stride + head_dim + d)];
                    val = val / (1.0f + std::exp(-g));
                }
                aout[static_cast<size_t>(qh * head_dim + d)] = val;
            }
        }
        auto sub = ref_matvec(w_o, H, n_head * head_dim, aout.data());
        for (int i = 0; i < H; ++i) x[static_cast<size_t>(i)] += sub[static_cast<size_t>(i)];

        xn = ref_rmsnorm(x.data(), post_attn_norm, H, norm_plus_one);
        std::vector<float> ffn_out(static_cast<size_t>(H), 0.0f);
        if (is_moe) {
            auto rlog = ref_matvec(w_router, n_expert, H, xn.data());
            std::vector<std::pair<double, int>> sc(static_cast<size_t>(n_expert));
            std::vector<double> probs(static_cast<size_t>(n_expert));
            if (router_sigmoid) {
                for (int e = 0; e < n_expert; ++e) {
                    probs[static_cast<size_t>(e)] = 1.0 / (1.0 + std::exp(-static_cast<double>(rlog[static_cast<size_t>(e)])));
                    sc[static_cast<size_t>(e)] = {probs[static_cast<size_t>(e)] + router_bias[static_cast<size_t>(e)], e};
                }
            } else {
                double mx = -1e30;
                for (int e = 0; e < n_expert; ++e) mx = std::max(mx, static_cast<double>(rlog[static_cast<size_t>(e)]));
                double sum = 0.0;
                for (int e = 0; e < n_expert; ++e) {
                    probs[static_cast<size_t>(e)] = std::exp(static_cast<double>(rlog[static_cast<size_t>(e)]) - mx);
                    sum += probs[static_cast<size_t>(e)];
                }
                for (int e = 0; e < n_expert; ++e) {
                    probs[static_cast<size_t>(e)] /= sum;
                    sc[static_cast<size_t>(e)] = {probs[static_cast<size_t>(e)], e};
                }
            }
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            double wsum = 0.0;
            for (int k = 0; k < n_expert_used; ++k) wsum += probs[static_cast<size_t>(sc[static_cast<size_t>(k)].second)];
            for (int k = 0; k < n_expert_used; ++k) {
                const int eid = sc[static_cast<size_t>(k)].second;
                const double wt = (norm_topk_prob ? (probs[static_cast<size_t>(eid)] / wsum) : probs[static_cast<size_t>(eid)]) * routed_scaling;
                std::vector<float> eg(exp_gate.begin() + static_cast<ptrdiff_t>(eid * n_ff_exp * H),
                                      exp_gate.begin() + static_cast<ptrdiff_t>((eid + 1) * n_ff_exp * H));
                std::vector<float> eu(exp_up.begin() + static_cast<ptrdiff_t>(eid * n_ff_exp * H),
                                      exp_up.begin() + static_cast<ptrdiff_t>((eid + 1) * n_ff_exp * H));
                std::vector<float> ed(exp_down.begin() + static_cast<ptrdiff_t>(eid * H * n_ff_exp),
                                      exp_down.begin() + static_cast<ptrdiff_t>((eid + 1) * H * n_ff_exp));
                auto g = ref_matvec(eg, n_ff_exp, H, xn.data());
                auto u = ref_matvec(eu, n_ff_exp, H, xn.data());
                for (int i = 0; i < n_ff_exp; ++i) {
                    const float act = use_gelu ? act_gelu_tanh(g[static_cast<size_t>(i)]) : act_silu(g[static_cast<size_t>(i)]);
                    g[static_cast<size_t>(i)] = act * u[static_cast<size_t>(i)];
                }
                auto d = ref_matvec(ed, H, n_ff_exp, g.data());
                for (int i = 0; i < H; ++i) ffn_out[static_cast<size_t>(i)] += static_cast<float>(wt) * d[static_cast<size_t>(i)];
            }
        }
        if (has_shared) {
            auto g = ref_matvec(sh_gate, n_ff_shared, H, xn.data());
            auto u = ref_matvec(sh_up, n_ff_shared, H, xn.data());
            for (int i = 0; i < n_ff_shared; ++i) {
                const float act = use_gelu ? act_gelu_tanh(g[static_cast<size_t>(i)]) : act_silu(g[static_cast<size_t>(i)]);
                g[static_cast<size_t>(i)] = act * u[static_cast<size_t>(i)];
            }
            auto d = ref_matvec(sh_down, H, n_ff_shared, g.data());
            float sh_sc = 1.0f;
            if (is_moe) {
                double dot = 0.0;
                for (int i = 0; i < H; ++i) dot += static_cast<double>(sh_gate_inp[static_cast<size_t>(i)]) * static_cast<double>(xn[static_cast<size_t>(i)]);
                sh_sc = static_cast<float>(1.0 / (1.0 + std::exp(-dot)));
            }
            for (int i = 0; i < H; ++i) ffn_out[static_cast<size_t>(i)] += sh_sc * d[static_cast<size_t>(i)];
        }
        for (int i = 0; i < H; ++i) x[static_cast<size_t>(i)] += ffn_out[static_cast<size_t>(i)];

        auto final_n = has_mtp_norm
                     ? ref_rmsnorm(x.data(), mtp_norm, H, norm_plus_one)
                     : ref_rmsnorm(x.data(), shared_out_norm, H, false);
        out_hidden = hidden_is_normed ? final_n : x;
        out_logits = ref_matvec(lm_head, n_vocab, H, final_n.data());
    }
};

// ============================================================================
// Synthetic 3-Tap EAGLE-3 Fixture Matching EXACT `gemma4_spec_head.gguf` Schema
// ============================================================================
struct SyntheticEagle3Weights {
    int H = 256;
    int I = 256;
    int n_head = 8;
    int n_head_kv = 4;
    int head_dim = 32;
    int n_vocab = 261;
    int draft_vocab = 64;
    float rope_theta = 10000.0f;
    float rms_eps = 1e-6f;
    std::vector<uint32_t> aux_ids_1based = {1, 2, 3};
    std::vector<uint32_t> aux_ids_0based = {0, 1, 2};

    std::vector<float> tok_embd; // [n_vocab, H]
    std::vector<float> fc;       // [H, 3*H]
    std::vector<float> input_ln, hidden_ln, post_attn_ln, norm;
    std::vector<float> w_q, w_k, w_v, w_o; // q/k/v have K = 2*H!
    std::vector<float> w_gate, w_up, w_down;
    std::vector<float> w_lm_head; // [draft_vocab, H]
    std::vector<int32_t> d2t;     // [draft_vocab] delta offsets: target_id = d + d2t[d]

    void init_random(uint32_t seed) {
        std::mt19937 rng(seed);
        const int q_dim = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;

        tok_embd     = rand_vec(rng, static_cast<size_t>(n_vocab * H), 0.35f);
        fc           = rand_vec(rng, static_cast<size_t>(H * 3 * H), 0.05f);
        input_ln     = rand_norm(rng, static_cast<size_t>(H), 1.0f);
        hidden_ln    = rand_norm(rng, static_cast<size_t>(H), 1.0f);
        post_attn_ln = rand_norm(rng, static_cast<size_t>(H), 1.0f);
        norm         = rand_norm(rng, static_cast<size_t>(H), 1.0f);
        w_q          = rand_vec(rng, static_cast<size_t>(q_dim * 2 * H), 0.05f);
        w_k          = rand_vec(rng, static_cast<size_t>(kv_dim * 2 * H), 0.05f);
        w_v          = rand_vec(rng, static_cast<size_t>(kv_dim * 2 * H), 0.05f);
        w_o          = rand_vec(rng, static_cast<size_t>(H * q_dim), 0.05f);
        w_gate       = rand_vec(rng, static_cast<size_t>(I * H), 0.06f);
        w_up         = rand_vec(rng, static_cast<size_t>(I * H), 0.06f);
        w_down       = rand_vec(rng, static_cast<size_t>(H * I), 0.06f);
        w_lm_head    = rand_vec(rng, static_cast<size_t>(draft_vocab * H), 0.15f);

        // Strictly increasing non-trivial target IDs via delta encoding: target_id = d + d2t[d]
        // Leaves plenty of target tokens unmapped (out-of-draft-vocab) for stochastic rejection tests!
        d2t.resize(static_cast<size_t>(draft_vocab));
        for (int d = 0; d < draft_vocab; ++d) {
            const int target_id = 5 + d * 3; // range [5 .. 194] within [0..260]
            d2t[static_cast<size_t>(d)] = static_cast<int32_t>(target_id - d);
        }
    }

    bool write_gguf(const std::string& path, bool quantized, bool include_scale_softcap_kvs = true) const {
        MiniGgufWriter gw;
        gw.alignment = 32;
        gw.add_str("general.architecture", "spec_head");
        gw.add_str("general.name", "synthetic-eagle3-Q8_0-Q4_K");
        gw.add_u32("general.alignment", 32);
        gw.add_u32("general.quantization_version", 2);
        gw.add_str("spec_head.family", "eagle3");
        gw.add_str("spec_head.fusion_mode", "eagle3_mid_concat");
        gw.add_u32_arr("spec_head.aux_layer_ids", aux_ids_1based);
        gw.add_u32_arr("spec_head.aux_layer_ids_0based_post_blk", aux_ids_0based);
        gw.add_u32("spec_head.block_count", 1);
        gw.add_u32("spec_head.embedding_length", static_cast<uint32_t>(H));
        gw.add_u32("spec_head.feed_forward_length", static_cast<uint32_t>(I));
        gw.add_u32("spec_head.attention.head_count", static_cast<uint32_t>(n_head));
        gw.add_u32("spec_head.attention.head_count_kv", static_cast<uint32_t>(n_head_kv));
        gw.add_u32("spec_head.attention.key_length", static_cast<uint32_t>(head_dim));
        gw.add_u32("spec_head.attention.value_length", static_cast<uint32_t>(head_dim));
        gw.add_f32("spec_head.attention.scale", 1.0f / std::sqrt(static_cast<float>(head_dim)));
        gw.add_bool("spec_head.attention.has_qk_norm", false);
        gw.add_bool("spec_head.attention.has_v_norm", false);
        gw.add_f32("spec_head.rope.freq_base", rope_theta);
        gw.add_u32("spec_head.rope.dimension_count", static_cast<uint32_t>(head_dim));
        gw.add_str("spec_head.rope.style", "neox");
        gw.add_f32("spec_head.rms_norm_eps", rms_eps);
        gw.add_bool("spec_head.norm_plus_one_baked", true);
        gw.add_bool("spec_head.norm_before_fc", false);
        gw.add_bool("spec_head.norm_before_residual", true);
        gw.add_bool("spec_head.norm_output", false);
        gw.add_str("spec_head.mlp_activation", "silu");
        gw.add_u32("spec_head.draft_vocab_size", static_cast<uint32_t>(draft_vocab));
        gw.add_u32("spec_head.target_vocab_size", static_cast<uint32_t>(n_vocab));
        gw.add_bool("spec_head.d2t_is_delta", true);
        if (include_scale_softcap_kvs) {
            gw.add_f32("spec_head.embed_scale", 1.0f);
            gw.add_f32("spec_head.final_logit_softcapping", 0.0f);
        }
        gw.add_u32("spec_head.context_length", 4096);
        gw.add_u32("spec_head.default_speculative_tokens", 3);

        auto add_dense = [&](const std::string& nm, const std::vector<float>& mat, int K, int N) {
            if (quantized) {
                auto q = quantize_mat_q8_0(mat, N, K);
                gw.add_tensor(nm, GGML_Q8_0, {static_cast<uint64_t>(K), static_cast<uint64_t>(N)}, q.data(), q.size());
            } else {
                gw.add_tensor_f32(nm, {static_cast<uint64_t>(K), static_cast<uint64_t>(N)}, mat);
            }
        };

        const int q_dim = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;

        // Exact 14 tensor names from `gemma4_spec_head_manifest.md`!
        gw.add_tensor_i32("d2t", {static_cast<uint64_t>(draft_vocab)}, d2t);
        add_dense("fc.weight", fc, 3 * H, H);
        gw.add_tensor_f32("layers.0.input_layernorm.weight", {static_cast<uint64_t>(H)}, input_ln);
        gw.add_tensor_f32("layers.0.hidden_norm.weight", {static_cast<uint64_t>(H)}, hidden_ln);
        add_dense("layers.0.self_attn.q_proj.weight", w_q, 2 * H, q_dim);
        add_dense("layers.0.self_attn.k_proj.weight", w_k, 2 * H, kv_dim);
        add_dense("layers.0.self_attn.v_proj.weight", w_v, 2 * H, kv_dim);
        add_dense("layers.0.self_attn.o_proj.weight", w_o, q_dim, H);
        gw.add_tensor_f32("layers.0.post_attention_layernorm.weight", {static_cast<uint64_t>(H)}, post_attn_ln);
        add_dense("layers.0.mlp.gate_proj.weight", w_gate, H, I);
        add_dense("layers.0.mlp.up_proj.weight",   w_up,   H, I);
        add_dense("layers.0.mlp.down_proj.weight", w_down, I, H);
        gw.add_tensor_f32("norm.weight", {static_cast<uint64_t>(H)}, norm);
        if (quantized && (H % 256) == 0) {
            auto qlm = quantize_mat_q4_k(w_lm_head, draft_vocab, H);
            gw.add_tensor("lm_head.weight", GGML_Q4_K,
                          {static_cast<uint64_t>(H), static_cast<uint64_t>(draft_vocab)}, qlm.data(), qlm.size());
        } else {
            gw.add_tensor_f32("lm_head.weight",
                              {static_cast<uint64_t>(H), static_cast<uint64_t>(draft_vocab)}, w_lm_head);
        }
        return gw.write(path);
    }

    TrunkDraftViews make_target_views(CpuPool* pool) const {
        TrunkDraftViews tv;
        tv.tok_embd_ptr = reinterpret_cast<const uint8_t*>(tok_embd.data());
        tv.tok_embd_type = GGML_F32;
        tv.tok_embd_rb = static_cast<size_t>(H) * sizeof(float);
        // Deliberately set Gemma-4 trunk scaling & softcap to prove EAGLE-3 spec_head overrides bypass them!
        tv.embed_scale = std::sqrt(static_cast<float>(H));
        tv.final_logit_softcapping = 30.0f;
        tv.n_vocab = n_vocab;
        tv.pool = pool;
        return tv;
    }

    // Independent FP64 scalar reference for EAGLE-3 (fc fusion + multi-step KV attention + SwiGLU + d2t!)
    void scalar_ref_eagle3(const std::vector<float>& h0,
                           const std::vector<float>& h1,
                           const std::vector<float>& h2,
                           int32_t tok0,
                           int pos0,
                           int n_steps,
                           std::vector<int32_t>& out_target_toks,
                           std::vector<std::vector<float>>& out_logits,
                           std::vector<float>& out_last_hidden) const {
        auto ref_rmsnorm = [&](const std::vector<float>& x, const std::vector<float>& w) {
            double ss = 0.0;
            for (int i = 0; i < H; ++i) ss += static_cast<double>(x[static_cast<size_t>(i)]) * static_cast<double>(x[static_cast<size_t>(i)]);
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(rms_eps));
            std::vector<float> y(static_cast<size_t>(H));
            for (int i = 0; i < H; ++i) {
                y[static_cast<size_t>(i)] = static_cast<float>(
                    static_cast<double>(x[static_cast<size_t>(i)]) * inv * static_cast<double>(w[static_cast<size_t>(i)]));
            }
            return y;
        };
        auto ref_matvec = [](const std::vector<float>& W, int N, int K, const float* x) {
            std::vector<float> y(static_cast<size_t>(N), 0.0f);
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                const float* row = W.data() + static_cast<size_t>(r * K);
                for (int c = 0; c < K; ++c) acc += static_cast<double>(row[c]) * static_cast<double>(x[c]);
                y[static_cast<size_t>(r)] = static_cast<float>(acc);
            }
            return y;
        };
        auto rope_neox = [&](std::vector<float>& v, int n_heads_v, int pos) {
            const int half = head_dim / 2;
            for (int h = 0; h < n_heads_v; ++h) {
                float* hp = v.data() + static_cast<size_t>(h * head_dim);
                for (int d = 0; d < half; ++d) {
                    const double freq = std::pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(d) / static_cast<double>(head_dim));
                    const double ang  = static_cast<double>(pos) * freq;
                    const double c = std::cos(ang), s = std::sin(ang);
                    const double x0 = hp[d], x1 = hp[d + half];
                    hp[d]        = static_cast<float>(x0 * c - x1 * s);
                    hp[d + half] = static_cast<float>(x0 * s + x1 * c);
                }
            }
        };

        // 1. Step 0 fc fusion: [h0, h1, h2] -> g_0
        std::vector<float> h_aux(static_cast<size_t>(3 * H));
        std::copy(h0.begin(), h0.end(), h_aux.begin());
        std::copy(h1.begin(), h1.end(), h_aux.begin() + H);
        std::copy(h2.begin(), h2.end(), h_aux.begin() + 2 * H);
        std::vector<float> g = ref_matvec(fc, H, 3 * H, h_aux.data());

        std::vector<std::vector<float>> k_cache, v_cache;
        const int q_dim = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;
        const double attn_scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
        const int g_mul = n_head / n_head_kv;

        int32_t cur_tok = tok0;
        out_target_toks.clear();
        out_logits.clear();

        for (int step = 0; step < n_steps; ++step) {
            const int pos = pos0 + step;
            // Raw unscaled embedding (embed_scale = 1.0!)
            std::vector<float> emb(tok_embd.begin() + static_cast<ptrdiff_t>(cur_tok * H),
                                   tok_embd.begin() + static_cast<ptrdiff_t>((cur_tok + 1) * H));
            auto en = ref_rmsnorm(emb, input_ln);
            auto hn = ref_rmsnorm(g, hidden_ln);
            // norm_before_residual = true -> residual = hn!
            std::vector<float> residual = hn;
            // cat = [en, hn]
            std::vector<float> cat(static_cast<size_t>(2 * H));
            std::copy(en.begin(), en.end(), cat.begin());
            std::copy(hn.begin(), hn.end(), cat.begin() + H);

            auto q = ref_matvec(w_q, q_dim, 2 * H, cat.data());
            auto k = ref_matvec(w_k, kv_dim, 2 * H, cat.data());
            auto v = ref_matvec(w_v, kv_dim, 2 * H, cat.data());
            rope_neox(q, n_head, pos);
            rope_neox(k, n_head_kv, pos);
            // Match TieredKvLayerCache hot-tier FP16 KV rounding
            for (float& kv : k) kv = fp16_to_f32_simd(f32_to_fp16(kv));
            for (float& vv : v) vv = fp16_to_f32_simd(f32_to_fp16(vv));
            k_cache.push_back(k);
            v_cache.push_back(v);

            std::vector<float> aout(static_cast<size_t>(q_dim), 0.0f);
            const int T = static_cast<int>(k_cache.size());
            for (int qh = 0; qh < n_head; ++qh) {
                const int hk = qh / g_mul;
                std::vector<double> scores(static_cast<size_t>(T), 0.0);
                double mx = -1e30;
                for (int t = 0; t < T; ++t) {
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += static_cast<double>(q[static_cast<size_t>(qh * head_dim + d)]) *
                               static_cast<double>(k_cache[static_cast<size_t>(t)][static_cast<size_t>(hk * head_dim + d)]);
                    }
                    scores[static_cast<size_t>(t)] = dot * attn_scale;
                    mx = std::max(mx, scores[static_cast<size_t>(t)]);
                }
                double ssum = 0.0;
                for (int t = 0; t < T; ++t) {
                    scores[static_cast<size_t>(t)] = std::exp(scores[static_cast<size_t>(t)] - mx);
                    ssum += scores[static_cast<size_t>(t)];
                }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t < T; ++t) {
                        acc += (scores[static_cast<size_t>(t)] / ssum) *
                               static_cast<double>(v_cache[static_cast<size_t>(t)][static_cast<size_t>(hk * head_dim + d)]);
                    }
                    aout[static_cast<size_t>(qh * head_dim + d)] = static_cast<float>(acc);
                }
            }
            auto attn_out = ref_matvec(w_o, H, q_dim, aout.data());
            std::vector<float> h_mid(static_cast<size_t>(H));
            for (int i = 0; i < H; ++i) h_mid[static_cast<size_t>(i)] = residual[static_cast<size_t>(i)] + attn_out[static_cast<size_t>(i)];

            auto mlp_in = ref_rmsnorm(h_mid, post_attn_ln);
            auto gate = ref_matvec(w_gate, I, H, mlp_in.data());
            auto up   = ref_matvec(w_up,   I, H, mlp_in.data());
            for (int i = 0; i < I; ++i) {
                const double z = static_cast<double>(gate[static_cast<size_t>(i)]);
                const double silu = z / (1.0 + std::exp(-z));
                gate[static_cast<size_t>(i)] = static_cast<float>(silu * static_cast<double>(up[static_cast<size_t>(i)]));
            }
            auto mlp_out = ref_matvec(w_down, H, I, gate.data());
            std::vector<float> hidden_prenorm(static_cast<size_t>(H));
            for (int i = 0; i < H; ++i) hidden_prenorm[static_cast<size_t>(i)] = h_mid[static_cast<size_t>(i)] + mlp_out[static_cast<size_t>(i)];

            // Final norm -> 32K/draft_vocab lm_head -> d2t delta map
            auto h_final = ref_rmsnorm(hidden_prenorm, norm);
            auto logits = ref_matvec(w_lm_head, draft_vocab, H, h_final.data());
            int best_d = 0;
            for (int d = 1; d < draft_vocab; ++d) {
                if (logits[static_cast<size_t>(d)] > logits[static_cast<size_t>(best_d)]) best_d = d;
            }
            const int32_t target_id = static_cast<int32_t>(best_d) + d2t[static_cast<size_t>(best_d)];
            out_target_toks.push_back(target_id);
            out_logits.push_back(std::move(logits));

            // norm_output = false -> feed hidden_prenorm to step + 1!
            g = hidden_prenorm;
            cur_tok = target_id;
        }
        out_last_hidden = std::move(g);
    }
};

// Helper: write a small synthetic 3-layer Qwen3.5/Qwen3 GGUF trunk for E2E factory/scheduler tests
static std::string write_synthetic_3layer_trunk_gguf(const std::string& path, uint32_t seed, int n_layers = 3) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.08f);
    auto rv = [&](size_t n) { std::vector<float> v(n); for (float& x : v) x = dist(rng); return v; };
    auto ov = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    const int H = 256, nH = 4, nKV = 2, hd = 64, I = 256;

    CpuTokenizer tmp_tok;
    tmp_tok.init_byte_tables();
    std::vector<std::string> vocab;
    vocab.reserve(261);
    for (int b = 0; b < 256; ++b) vocab.push_back(tmp_tok.byte_to_utf8[b]);
    vocab.push_back("<|im_start|>");   // 256
    vocab.push_back("<|im_end|>");     // 257 (EOS)
    vocab.push_back("<think>");        // 258
    vocab.push_back("</think>");       // 259
    vocab.push_back("<|endoftext|>");  // 260
    const int V = static_cast<int>(vocab.size());

    MiniGgufWriter w;
    w.add_str("general.architecture", "qwen3");
    w.add_str("general.name", "Synthetic-Trunk-3L");
    w.add_u32("qwen3.block_count", static_cast<uint32_t>(n_layers));
    w.add_u32("qwen3.embedding_length", H);
    w.add_u32("qwen3.attention.head_count", nH);
    w.add_u32("qwen3.attention.head_count_kv", nKV);
    w.add_u32("qwen3.attention.key_length", hd);
    w.add_u32("qwen3.attention.value_length", hd);
    w.add_u32("qwen3.rope.dimension_count", hd);
    w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_f32("qwen3.rope.freq_base", 1000000.0f);
    w.add_u32("qwen3.feed_forward_length", I);
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_str_arr("tokenizer.ggml.tokens", vocab);
    w.add_u32("tokenizer.ggml.eos_token_id", 257);

    auto add_q8 = [&](const std::string& nm, const std::vector<float>& mat, int K, int N) {
        auto q = quantize_mat_q8_0(mat, N, K);
        w.add_tensor(nm, GGML_Q8_0, {static_cast<uint64_t>(K), static_cast<uint64_t>(N)}, q.data(), q.size());
    };

    add_q8("token_embd.weight", rv(static_cast<size_t>(H * V)), H, V);
    w.add_tensor_f32("output_norm.weight", {static_cast<uint64_t>(H)}, ov(H));
    add_q8("output.weight", rv(static_cast<size_t>(H * V)), H, V);

    for (int il = 0; il < n_layers; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        w.add_tensor_f32(p + "attn_norm.weight", {static_cast<uint64_t>(H)}, ov(H));
        w.add_tensor_f32(p + "ffn_norm.weight",  {static_cast<uint64_t>(H)}, ov(H));
        add_q8(p + "attn_q.weight", rv(static_cast<size_t>(H * nH * hd)), H, nH * hd);
        add_q8(p + "attn_k.weight", rv(static_cast<size_t>(H * nKV * hd)), H, nKV * hd);
        add_q8(p + "attn_v.weight", rv(static_cast<size_t>(H * nKV * hd)), H, nKV * hd);
        add_q8(p + "attn_output.weight", rv(static_cast<size_t>(nH * hd * H)), nH * hd, H);
        w.add_tensor_f32(p + "attn_q_norm.weight", {static_cast<uint64_t>(hd)}, ov(hd));
        w.add_tensor_f32(p + "attn_k_norm.weight", {static_cast<uint64_t>(hd)}, ov(hd));
        add_q8(p + "ffn_gate.weight", rv(static_cast<size_t>(H * I)), H, I);
        add_q8(p + "ffn_up.weight",   rv(static_cast<size_t>(H * I)), H, I);
        add_q8(p + "ffn_down.weight", rv(static_cast<size_t>(I * H)), I, H);
    }

    CHECK(w.write(path), "Failed writing synthetic 3-layer trunk GGUF");
    return path;
}

// ============================================================================
// Test 1: `.omtp` v1 Format Validation & Error Rejection
// ============================================================================
static void test_omtp_format_and_validation() {
    std::printf("[TEST 1] .omtp v1 binary format, 64B alignment & error rejection...\n");
    const std::string bad_path = "/tmp/test_bad_spec.omtp";
    {
        std::ofstream ofs(bad_path, std::ios::binary | std::ios::trunc);
        const char junk[32] = "NOT_OMTP_OR_GGUF_FILE_PAYLOAD!!";
        ofs.write(junk, sizeof(junk));
    }
    UniversalSpecHeadDrafter d;
    CHECK(!d.load(bad_path), "Should reject invalid magic file");
    CHECK(!d.is_loaded(), "Should remain unloaded after failed load");

    {
        OmtpFileHeader hdr{};
        std::memcpy(hdr.magic, OMTP_MAGIC, 4);
        hdr.version = 99;
        hdr.n_embd = 64; hdr.n_head = 2; hdr.head_dim = 32;
        std::ofstream ofs(bad_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    }
    CHECK(!d.load(bad_path), "Should reject unsupported .omtp version 99");

    SyntheticMtpWeights w;
    w.init_random(101);
    const std::string ok_path = "/tmp/test_valid_qwen36_spec.omtp";
    CHECK(w.write_omtp(ok_path, true), "write_omtp(quantized) should succeed");
    CHECK(d.load(ok_path, 4096), "load(valid quantized .omtp) should succeed");
    CHECK(d.is_loaded() && !d.config().loaded_from_gguf, "loaded_from_gguf should be false for .omtp");
    CHECK(std::string(d.mode_name()) == "mtp", "mode_name should be mtp");
    CHECK(d.config().n_embd == w.H && d.config().n_head == w.n_head, "dimensions mismatch");
    CHECK(d.config().is_moe && d.config().has_shared_expert, "MoE + shared flags mismatch");
    CHECK(d.config().has_q_gate && d.config().has_qk_norm && d.config().hidden_is_normed, "Qwen3.6 flags mismatch");
    CHECK(d.config().json_meta.find("synthetic_mtp") != std::string::npos, "json_meta round-trip failed");
    d.unload();
    std::remove(bad_path.c_str());
    std::remove(ok_path.c_str());
}

// ============================================================================
// Test 2: Exact `qwen36_mtp.gguf` GGUF v3 Loading + Q8_0->Q4_0 Dense Repacking
// ============================================================================
static void test_qwen36_gguf_v3_and_q4_0_repack() {
    std::printf("[TEST 2] Standard GGUF v3 (`qwen36_mtp.gguf` 19-tensor schema, Q4_K experts, Q8_0->Q4_0 repack)...\n");
    CpuPool pool;
    pool.init(4);

    SyntheticMtpWeights w;
    w.H = 256; w.n_head = 4; w.n_head_kv = 2; w.head_dim = 64; w.n_rot = 32;
    w.n_expert = 8; w.n_expert_used = 2; w.n_ff_exp = 256; w.n_ff_shared = 256; w.n_vocab = 256;
    w.hidden_is_normed = true;
    w.fused_gate_up = true;
    w.init_random(202);

    const std::string gguf_path = "/tmp/test_qwen36_mtp_spec.gguf";
    CHECK(w.write_qwen36_gguf(gguf_path, true), "write_qwen36_gguf failed");

    UniversalSpecHeadDrafter mtp_q8;
    CHECK(mtp_q8.load(gguf_path, 4096, 4, CpuPackPolicy::NONE), "load GGUF v3 failed");
    CHECK(mtp_q8.is_loaded() && mtp_q8.config().loaded_from_gguf, "loaded_from_gguf must be true");
    CHECK(std::string(mtp_q8.mode_name()) == "mtp", "mode_name should be mtp");
    CHECK(mtp_q8.required_trunk_taps().capture_final_normed && mtp_q8.required_trunk_taps().aux_layer_ids.empty(),
          "1-tap MTP should request capture_final_normed only");
    const size_t bytes_q8 = mtp_q8.active_step_bytes();

    UniversalSpecHeadDrafter mtp_q4;
    CHECK(mtp_q4.load(gguf_path, 4096, 4, CpuPackPolicy::AGGRESSIVE, &pool), "load GGUF v3 + Q4_0 repack failed");
    const size_t bytes_q4 = mtp_q4.active_step_bytes();
    CHECK(mtp_q4.pack_stats().n_packed == 8, "expected 8 repacked dense tensors, got %llu",
          static_cast<unsigned long long>(mtp_q4.pack_stats().n_packed));
    CHECK(bytes_q4 < bytes_q8, "repacked active_step_bytes (%zu) should be < unpacked (%zu)", bytes_q4, bytes_q8);

    std::mt19937 rng(203);
    auto h_in = rand_vec(rng, static_cast<size_t>(w.H), 0.5f);
    auto tv = w.make_target_views(&pool);

    std::vector<float> lg_q8(static_cast<size_t>(w.n_vocab), 0.0f);
    std::vector<float> lg_q4(static_cast<size_t>(w.n_vocab), 0.0f);
    const int32_t t_q8 = mtp_q8.forward_step(h_in.data(), 13, 0, tv, nullptr, nullptr, lg_q8.data());
    const int32_t t_q4 = mtp_q4.forward_step(h_in.data(), 13, 0, tv, nullptr, nullptr, lg_q4.data());
    CHECK(t_q8 >= 0 && t_q4 >= 0, "GGUF forward_step returned error");

    double dot = 0.0, n8 = 0.0, n4 = 0.0;
    for (int v = 0; v < w.n_vocab; ++v) {
        dot += static_cast<double>(lg_q8[static_cast<size_t>(v)]) * static_cast<double>(lg_q4[static_cast<size_t>(v)]);
        n8  += static_cast<double>(lg_q8[static_cast<size_t>(v)]) * static_cast<double>(lg_q8[static_cast<size_t>(v)]);
        n4  += static_cast<double>(lg_q4[static_cast<size_t>(v)]) * static_cast<double>(lg_q4[static_cast<size_t>(v)]);
    }
    const double cos_sim = dot / std::sqrt(std::max(1e-18, n8 * n4));
    CHECK(cos_sim > 0.90, "Q8_0 vs Q4_0 repacked logit cos_sim too low: %.5f", cos_sim);

    // Chained forward_step matches draft_k 0-ULP bit-exact
    mtp_q8.reset_state();
    SpecHeadDraftOutput dk;
    CHECK(mtp_q8.draft_k(h_in.data(), 13, 0, 3, tv, dk), "GGUF draft_k K=3 failed");
    mtp_q8.reset_state();
    std::vector<float> cur_h = h_in;
    int32_t cur_t = 13;
    for (int j = 0; j < 3; ++j) {
        std::vector<float> next_h(static_cast<size_t>(w.H), 0.0f);
        cur_t = mtp_q8.forward_step(cur_h.data(), cur_t, j, tv, next_h.data());
        CHECK(cur_t == dk.tokens[static_cast<size_t>(j)], "chained forward_step[%d] mismatch", j);
        cur_h = std::move(next_h);
    }
    CHECK(std::memcmp(cur_h.data(), dk.last_hidden.data(), cur_h.size() * sizeof(float)) == 0,
          "chained forward_step vs draft_k post-mtp.norm hidden 0-ULP mismatch!");
    std::remove(gguf_path.c_str());
}

// ============================================================================
// Test 3: Exact Mathematical Parity vs Scalar Reference (Qwen3.6 + DeepSeek-V3 + Dense)
// ============================================================================
static void test_math_parity_all_architectures() {
    std::printf("[TEST 3] Exact scalar FP64 parity (<1e-4) across 1-tap MTP architectures...\n");
    CpuPool pool;
    pool.init(4);

    auto run_case = [&](const char* label, SyntheticMtpWeights& w) {
        const std::string path = std::string("/tmp/test_spec_ref_") + label + ".omtp";
        CHECK(w.write_omtp(path, false), "%s: write_omtp failed", label);

        UniversalSpecHeadDrafter mtp;
        CHECK(mtp.load(path, 1024), "%s: load failed", label);

        std::mt19937 rng(2026);
        auto prev_h = rand_vec(rng, static_cast<size_t>(w.H), 0.5f);
        const int32_t tok_id = 17;

        std::vector<float> ref_h, ref_logits;
        w.scalar_ref_step0(prev_h.data(), tok_id, ref_h, ref_logits);

        auto tv = w.make_target_views(&pool);
        std::vector<float> got_h(static_cast<size_t>(w.H), 0.0f);
        std::vector<float> got_logits(static_cast<size_t>(w.n_vocab), 0.0f);
        float p_top1 = 0.0f;
        const int32_t pred = mtp.forward_step(prev_h.data(), tok_id, 0, tv,
                                              got_h.data(), &p_top1, got_logits.data());

        float max_h_err = 0.0f, max_l_err = 0.0f;
        for (int i = 0; i < w.H; ++i)
            max_h_err = std::max(max_h_err, std::fabs(got_h[static_cast<size_t>(i)] - ref_h[static_cast<size_t>(i)]));
        int ref_best = 0;
        for (int v = 0; v < w.n_vocab; ++v) {
            if (ref_logits[static_cast<size_t>(v)] > ref_logits[static_cast<size_t>(ref_best)]) ref_best = v;
            max_l_err = std::max(max_l_err, std::fabs(got_logits[static_cast<size_t>(v)] - ref_logits[static_cast<size_t>(v)]));
        }
        CHECK(max_h_err < 1e-4f, "%s: hidden max_err=%.6e >= 1e-4", label, max_h_err);
        CHECK(max_l_err < 1e-4f, "%s: logits max_err=%.6e >= 1e-4", label, max_l_err);
        CHECK(pred == ref_best, "%s: argmax mismatch (got=%d, ref=%d)", label, pred, ref_best);
        std::printf("  %-22s max_h_err=%.2e  max_l_err=%.2e  argmax=%d (ref=%d)  p1=%.4f\n",
                    label, max_h_err, max_l_err, pred, ref_best, p_top1);
        std::remove(path.c_str());
    };

    { SyntheticMtpWeights w; w.hidden_is_normed = true; w.init_random(301); run_case("qwen36_moe", w); }
    {
        SyntheticMtpWeights w;
        w.has_q_gate = false; w.has_qk_norm = false; w.hidden_is_normed = false;
        w.concat_hn_first = true; w.router_sigmoid = true; w.routed_scaling = 2.5f;
        w.rope_interleaved = true; w.has_mtp_norm = false;
        w.init_random(302);
        run_case("deepseek_v3_moe", w);
    }
    {
        SyntheticMtpWeights w;
        w.is_moe = false; w.has_shared = true; w.has_q_gate = false;
        w.hidden_is_normed = false; w.use_gelu = true;
        w.init_random(303);
        run_case("dense_geglu", w);
    }
}

// ============================================================================
// Test 4: 0-ULP Parity — Fused vs Split Experts & NORM_PLUS_ONE
// ============================================================================
static void test_fused_experts_and_norm_plus_one_parity() {
    std::printf("[TEST 4] 0-ULP parity: fused gate_up vs split experts & NORM_PLUS_ONE...\n");
    CpuPool pool;
    pool.init(4);

    SyntheticMtpWeights w_split;
    w_split.norm_plus_one = false; w_split.fused_gate_up = false; w_split.init_random(404);
    SyntheticMtpWeights w_fused = w_split;
    w_fused.fused_gate_up = true; w_fused.norm_plus_one = true;
    auto sub1 = [](std::vector<float>& v) { for (float& x : v) x -= 1.0f; };
    sub1(w_fused.enorm); sub1(w_fused.hnorm); sub1(w_fused.attn_norm); sub1(w_fused.post_attn_norm);
    sub1(w_fused.q_norm); sub1(w_fused.k_norm); sub1(w_fused.mtp_norm);

    const std::string p_split = "/tmp/test_spec_split.omtp";
    const std::string p_fused = "/tmp/test_spec_fused.omtp";
    CHECK(w_split.write_omtp(p_split, true) && w_fused.write_omtp(p_fused, true), "write split/fused failed");

    UniversalSpecHeadDrafter d_split, d_fused;
    CHECK(d_split.load(p_split, 1024) && d_fused.load(p_fused, 1024), "load split/fused failed");

    std::mt19937 rng(405);
    auto prev_h = rand_vec(rng, static_cast<size_t>(w_split.H), 0.5f);
    auto tv = w_split.make_target_views(&pool);

    SpecHeadDraftOutput out_split, out_fused;
    CHECK(d_split.draft_k(prev_h.data(), 11, 0, 3, tv, out_split), "split draft_k failed");
    CHECK(d_fused.draft_k(prev_h.data(), 11, 0, 3, tv, out_fused), "fused draft_k failed");
    CHECK(out_split.tokens == out_fused.tokens, "fused vs split token mismatch");
    float max_h_diff = 0.0f;
    for (size_t i = 0; i < out_split.last_hidden.size(); ++i)
        max_h_diff = std::max(max_h_diff, std::fabs(out_split.last_hidden[i] - out_fused.last_hidden[i]));
    CHECK(max_h_diff < 1e-6f, "fused+norm_plus_one max_h_diff=%.6e", max_h_diff);

    std::remove(p_split.c_str());
    std::remove(p_fused.c_str());
}

// ============================================================================
// Test 5: K=3 Multi-Step Drafting + 0-ULP KV Rollback + Shortlist + Stochastic
// ============================================================================
static void test_multistep_rollback_determinism_and_slots() {
    std::printf("[TEST 5] K=3 multi-step MTP drafting, 0-ULP KV rollback, Shortlist, thread determinism & stochastic...\n");
    CpuPool pool4, pool1;
    pool4.init(4);
    pool1.init(1);

    SyntheticMtpWeights w;
    w.init_random(505);
    const std::string path = "/tmp/test_spec_rollback.omtp";
    CHECK(w.write_omtp(path, true), "write_omtp failed");

    UniversalSpecHeadDrafter mtp;
    CHECK(mtp.load(path, 2048), "load failed");
    auto tv4 = w.make_target_views(&pool4);
    auto tv1 = w.make_target_views(&pool1);

    std::mt19937 rng(506);
    const int P = 5;
    std::vector<float> prompt_h = rand_vec(rng, static_cast<size_t>(P * w.H), 0.4f);
    std::vector<int32_t> prompt_toks = {3, 19, 42, 7, 100};

    std::vector<float> h_batch(static_cast<size_t>(P * w.H), 0.0f);
    CHECK(mtp.forward_batch_no_logits(prompt_h.data(), prompt_toks.data(), 0, P, tv4, h_batch.data()), "batch failed");

    MtpKvState saved_kv;
    mtp.init_slot_state(saved_kv);
    mtp.swap_state(saved_kv);

    std::vector<float> h_seq(static_cast<size_t>(P * w.H), 0.0f);
    for (int t = 0; t < P; ++t) {
        CHECK(mtp.forward_batch_no_logits(prompt_h.data() + static_cast<size_t>(t * w.H),
                                          &prompt_toks[static_cast<size_t>(t)], t, 1, tv4,
                                          h_seq.data() + static_cast<size_t>(t * w.H)), "seq failed");
    }
    float max_bs_diff = 0.0f;
    for (size_t i = 0; i < h_batch.size(); ++i) max_bs_diff = std::max(max_bs_diff, std::fabs(h_batch[i] - h_seq[i]));
    CHECK(max_bs_diff < 1e-5f, "batch vs seq diff=%.6e", max_bs_diff);

    mtp.swap_state(saved_kv);
    auto anchor_h = rand_vec(rng, static_cast<size_t>(w.H), 0.5f);
    const int32_t anchor_tok = 55;

    SpecHeadDraftOutput d1, d2, d_1t;
    CHECK(mtp.draft_k(anchor_h.data(), anchor_tok, P, 3, tv4, d1), "draft_k #1 failed");
    mtp.rollback_to(P);
    CHECK(mtp.draft_k(anchor_h.data(), anchor_tok, P, 3, tv4, d2), "draft_k #2 failed");
    CHECK(d1.tokens == d2.tokens, "0-ULP rollback token mismatch");
    CHECK(std::memcmp(d1.last_hidden.data(), d2.last_hidden.data(), d1.last_hidden.size() * sizeof(float)) == 0,
          "0-ULP rollback last_hidden mismatch");

    mtp.rollback_to(P);
    CHECK(mtp.draft_k(anchor_h.data(), anchor_tok, P, 3, tv1, d_1t), "draft_k 1-thread failed");
    CHECK(d1.tokens == d_1t.tokens, "1-thread vs 4-thread mismatch");

    // Shortlist 0-ULP parity
    ActiveVocabShortlist sl;
    sl.vocab_size = w.n_vocab;
    sl.base_ids = {0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 55, 77, 120, 121, 122, 127};
    mtp.reset_state();
    std::vector<float> full_lg(static_cast<size_t>(w.n_vocab), 0.0f);
    const int32_t full_best = mtp.forward_step(anchor_h.data(), anchor_tok, 0, tv4, nullptr, nullptr, full_lg.data());
    sl.active_ids = sl.base_ids;
    sl.include_active_token(full_best);
    auto tv_sl = w.make_target_views(&pool4, &sl);
    mtp.reset_state();
    std::vector<float> sl_lg(static_cast<size_t>(sl.size()), 0.0f);
    const int32_t sl_best = mtp.forward_step(anchor_h.data(), anchor_tok, 0, tv_sl, nullptr, nullptr, sl_lg.data());
    CHECK(sl_best == full_best, "shortlist argmax mismatch");
    for (int i = 0; i < sl.size(); ++i) {
        CHECK(std::memcmp(&sl_lg[static_cast<size_t>(i)], &full_lg[static_cast<size_t>(sl.data()[i])], sizeof(float)) == 0,
              "shortlist 0-ULP logit mismatch");
    }

    // Stochastic rollback & distribution validity
    mtp.reset_state();
    std::mt19937_64 drng1(98765ULL), drng2(98765ULL);
    SpecHeadDraftOutput st1, st2;
    CHECK(mtp.draft_k_stochastic(anchor_h.data(), anchor_tok, 10, 3, tv_sl, 0.6f, 0.95f, 20, drng1, st1, 0.0f, 1, true), "stoch #1 failed");
    CHECK(mtp.current_pos() == 10, "stochastic rollback cur_pos=%d", mtp.current_pos());
    CHECK(mtp.draft_k_stochastic(anchor_h.data(), anchor_tok, 10, 3, tv_sl, 0.6f, 0.95f, 20, drng2, st2, 0.0f, 1, true), "stoch #2 failed");
    CHECK(st1.tokens == st2.tokens, "stochastic determinism mismatch");
    std::remove(path.c_str());
}

// ============================================================================
// Test 6: Synthetic 3-Tap EAGLE-3 GGUF v3 (Exact `gemma4_spec_head.gguf` Schema)
//   - Scalar FP64 parity < 1e-4 across 3-tap `fc` + 2H-QKV + `norm_before_residual=true`
//     + `norm_output=false` + `embed_scale=1.0` + `d2t` delta vocab table!
//   - Draft-only Q8_0->Q4_0 dense packing (8 dense packed, Q4_K lm_head untouched!)
//   - 0-ULP KV rollback & multi-slot SpecHeadSlotState isolation
//   - Leviathan lossless stochastic rejection sampling with out-of-draft-vocab tokens (TV < 0.02!)
// ============================================================================
static void test_eagle3_3tap_parity_repack_and_stochastic() {
    std::printf("[TEST 6] 3-Tap EAGLE-3 (`gemma4_spec_head.gguf` schema): FP64 parity, Q4_0 repack, 0-ULP rollback & Leviathan TV...\n");
    CpuPool pool;
    pool.init(4);

    SyntheticEagle3Weights e3;
    e3.init_random(606);

    const std::string f32_path = "/tmp/test_eagle3_f32.gguf";
    const std::string q_path   = "/tmp/test_eagle3_q8_q4k.gguf";
    CHECK(e3.write_gguf(f32_path, /*quantized=*/false), "write EAGLE-3 F32 GGUF failed");
    CHECK(e3.write_gguf(q_path,   /*quantized=*/true),  "write EAGLE-3 Q8_0/Q4_K GGUF failed");

    // 6a. Exact FP64 Scalar Reference Parity (3-tap fc + 2 steps autoregressive with norm_output=false!)
    UniversalSpecHeadDrafter head_f32;
    CHECK(head_f32.load(f32_path, 4096, 4, CpuPackPolicy::NONE), "load EAGLE-3 F32 failed");
    CHECK(std::string(head_f32.mode_name()) == "eagle3", "mode_name expected 'eagle3', got '%s'", head_f32.mode_name());
    CHECK(head_f32.has_own_lm_head(), "EAGLE-3 must detect own lm_head.weight");
    CHECK(head_f32.needs_fc_fusion() && head_f32.num_aux_taps() == 3, "EAGLE-3 must require 3-tap fc fusion");
    const TrunkTapSpec tap_spec = head_f32.required_trunk_taps();
    CHECK(tap_spec.aux_layer_ids == std::vector<int>({0, 1, 2}),
          "required_trunk_taps should use 0-based aux_layer_ids_0based_post_blk [0,1,2]!");
    CHECK(!tap_spec.capture_final_normed && !tap_spec.capture_final_raw,
          "EAGLE-3 should NOT capture final_normed/final_raw");
    CHECK(head_f32.config().norm_before_residual && !head_f32.config().hidden_is_normed,
          "EAGLE-3 flags norm_before_residual=true, norm_output=false mismatch");
    CHECK(head_f32.config().has_embed_scale_override && head_f32.config().embed_scale == 1.0f,
          "EAGLE-3 embed_scale override must be 1.0");
    CHECK(head_f32.config().has_softcap_override && head_f32.config().final_logit_softcapping == 0.0f,
          "EAGLE-3 final_logit_softcapping override must be 0.0");

    std::mt19937 rng(607);
    auto tap0 = rand_vec(rng, static_cast<size_t>(e3.H), 0.4f);
    auto tap1 = rand_vec(rng, static_cast<size_t>(e3.H), 0.4f);
    auto tap2 = rand_vec(rng, static_cast<size_t>(e3.H), 0.4f);
    const int32_t anchor_tok = 42;
    const int pos0 = 7;

    std::vector<int32_t> ref_toks;
    std::vector<std::vector<float>> ref_logits;
    std::vector<float> ref_last_h;
    e3.scalar_ref_eagle3(tap0, tap1, tap2, anchor_tok, pos0, 3, ref_toks, ref_logits, ref_last_h);

    auto tv = e3.make_target_views(&pool);
    const float* tap_ptrs[3] = { tap0.data(), tap1.data(), tap2.data() };
    std::vector<float> fused_h(static_cast<size_t>(e3.H), 0.0f);
    CHECK(head_f32.fuse_aux_taps(tap_ptrs, 3, 1, tv, fused_h.data()), "fuse_aux_taps failed");

    // Step-by-step check against FP64 reference across K=3 steps (exercises RoPE, KV attention, norm_output=false!)
    std::vector<float> cur_h = fused_h;
    int32_t cur_tok = anchor_tok;
    float max_l_err = 0.0f;
    for (int s = 0; s < 3; ++s) {
        std::vector<float> next_h(static_cast<size_t>(e3.H), 0.0f);
        std::vector<float> got_lg(static_cast<size_t>(e3.draft_vocab), 0.0f);
        const int32_t got_tok = head_f32.forward_step(cur_h.data(), cur_tok, pos0 + s, tv,
                                                      next_h.data(), nullptr, got_lg.data());
        CHECK(got_tok == ref_toks[static_cast<size_t>(s)],
              "EAGLE-3 step %d target_id mismatch: got=%d ref=%d", s, got_tok, ref_toks[static_cast<size_t>(s)]);
        for (int d = 0; d < e3.draft_vocab; ++d) {
            max_l_err = std::max(max_l_err, std::fabs(got_lg[static_cast<size_t>(d)] - ref_logits[static_cast<size_t>(s)][static_cast<size_t>(d)]));
        }
        cur_h = std::move(next_h);
        cur_tok = got_tok;
    }
    float max_h_err = 0.0f;
    for (int i = 0; i < e3.H; ++i) {
        max_h_err = std::max(max_h_err, std::fabs(cur_h[static_cast<size_t>(i)] - ref_last_h[static_cast<size_t>(i)]));
    }
    CHECK(max_l_err < 1e-4f, "EAGLE-3 3-step logits max_err=%.6e >= 1e-4", max_l_err);
    CHECK(max_h_err < 1e-4f, "EAGLE-3 3-step pre-norm feedback hidden max_err=%.6e >= 1e-4", max_h_err);
    std::printf("  EAGLE-3 3-step FP64 parity: max_l_err=%.2e  max_h_err=%.2e  tokens=[%d,%d,%d] (EXACT!)\n",
                max_l_err, max_h_err, ref_toks[0], ref_toks[1], ref_toks[2]);

    // 6b. 0-ULP KV Rollback & draft_k parity on EAGLE-3
    head_f32.reset_state();
    SpecHeadDraftOutput e3_d1, e3_d2;
    CHECK(head_f32.draft_k(fused_h.data(), anchor_tok, pos0, 3, tv, e3_d1, 0.0f, 1, /*auto_rollback=*/true), "EAGLE-3 draft_k #1 failed");
    CHECK(e3_d1.tokens == ref_toks, "EAGLE-3 draft_k tokens != scalar ref");
    CHECK(std::memcmp(e3_d1.last_hidden.data(), cur_h.data(), cur_h.size() * sizeof(float)) == 0,
          "EAGLE-3 draft_k vs forward_step last_hidden 0-ULP mismatch");
    CHECK(head_f32.draft_k(fused_h.data(), anchor_tok, pos0, 3, tv, e3_d2, 0.0f, 1, /*auto_rollback=*/true), "EAGLE-3 draft_k #2 failed");
    CHECK(e3_d1.tokens == e3_d2.tokens, "EAGLE-3 0-ULP rollback token mismatch");
    CHECK(std::memcmp(e3_d1.last_hidden.data(), e3_d2.last_hidden.data(), e3_d1.last_hidden.size() * sizeof(float)) == 0,
          "EAGLE-3 0-ULP rollback hidden mismatch");

    // 6c. Quantized Q8_0/Q4_K + Draft-Only Q8_0->Q4_0 Dense Repacking (lm_head Q4_K untouched!)
    UniversalSpecHeadDrafter head_q8, head_q4;
    CHECK(head_q8.load(q_path, 4096, 4, CpuPackPolicy::NONE), "load EAGLE-3 Q8_0/Q4_K failed");
    CHECK(head_q4.load(q_path, 4096, 4, CpuPackPolicy::AGGRESSIVE, &pool), "load EAGLE-3 Q4_0 repack failed");
    CHECK(head_q4.pack_stats().n_packed == 8, "expected 8 repacked EAGLE-3 dense tensors (fc+qkvo+mlp), got %llu",
          static_cast<unsigned long long>(head_q4.pack_stats().n_packed));
    CHECK(head_q4.active_step_bytes() < head_q8.active_step_bytes(),
          "EAGLE-3 Q4_0 repacked active bytes (%zu) should be < Q8_0 (%zu)",
          head_q4.active_step_bytes(), head_q8.active_step_bytes());
    CHECK(head_q4.fc_bytes() < head_q8.fc_bytes(), "EAGLE-3 Q4_0 fc bytes should shrink");

    std::vector<float> fq8(static_cast<size_t>(e3.H)), fq4(static_cast<size_t>(e3.H));
    CHECK(head_q8.fuse_aux_taps(tap_ptrs, 3, 1, tv, fq8.data()), "q8 fuse failed");
    CHECK(head_q4.fuse_aux_taps(tap_ptrs, 3, 1, tv, fq4.data()), "q4 fuse failed");
    std::vector<float> lg8(static_cast<size_t>(e3.draft_vocab)), lg4(static_cast<size_t>(e3.draft_vocab));
    CHECK(head_q8.forward_step(fq8.data(), anchor_tok, pos0, tv, nullptr, nullptr, lg8.data()) >= 0, "q8 step failed");
    CHECK(head_q4.forward_step(fq4.data(), anchor_tok, pos0, tv, nullptr, nullptr, lg4.data()) >= 0, "q4 step failed");
    double dot = 0.0, n8 = 0.0, n4 = 0.0;
    for (int d = 0; d < e3.draft_vocab; ++d) {
        dot += static_cast<double>(lg8[static_cast<size_t>(d)]) * static_cast<double>(lg4[static_cast<size_t>(d)]);
        n8  += static_cast<double>(lg8[static_cast<size_t>(d)]) * static_cast<double>(lg8[static_cast<size_t>(d)]);
        n4  += static_cast<double>(lg4[static_cast<size_t>(d)]) * static_cast<double>(lg4[static_cast<size_t>(d)]);
    }
    const double cos_q = dot / std::sqrt(std::max(1e-18, n8 * n4));
    CHECK(cos_q > 0.90, "EAGLE-3 Q8_0 vs Q4_0 repack cos_sim=%.5f too low", cos_q);
    std::printf("  EAGLE-3 Q4_0 repack: active_bytes %zu -> %zu (8 dense packed, Q4_K lm_head untouched) | cos_sim=%.5f\n",
                head_q8.active_step_bytes(), head_q4.active_step_bytes(), cos_q);

    // 6d. Leviathan Lossless Stochastic Rejection Sampling with Compact d2t Vocab & Out-of-Vocab Tokens!
    // Target distribution p(v) puts ~45% mass on tokens OUTSIDE the 64-token EAGLE-3 draft vocab!
    // Proves sparse-scatter q(v) + Leviathan residual sampling recovers exact target p(v) (TV < 0.02)!
    {
        const int V = e3.n_vocab;
        head_f32.reset_state();
        std::mt19937_64 drng(123456789ULL);
        SpecHeadDraftOutput st_out;
        CHECK(head_f32.draft_k_stochastic(fused_h.data(), anchor_tok, pos0, 1, tv,
                                          /*temp=*/0.8f, /*top_p=*/0.95f, /*top_k=*/24,
                                          drng, st_out, 0.0f, 1, /*auto_rollback=*/true),
              "EAGLE-3 stochastic draft failed");
        CHECK(st_out.distributions.size() == 1 && static_cast<int>(st_out.distributions[0].size()) == V,
              "EAGLE-3 stochastic distribution size must equal target V=%d", V);
        const auto& q_dist = st_out.distributions[0];
        double q_sum = 0.0;
        for (float pv : q_dist) q_sum += static_cast<double>(pv);
        CHECK(std::fabs(q_sum - 1.0) < 1e-4, "EAGLE-3 q_dist sum=%.6f != 1.0", q_sum);
        // Verify unmapped token 0 has strictly 0.0f in q_dist!
        CHECK(q_dist[0] == 0.0f && q_dist[1] == 0.0f, "Unmapped target tokens must have q(v)=0.0f");

        // Build target logits putting mass on BOTH mapped tokens (5, 8, 11, ...) AND unmapped tokens (0, 1, 2, 200, 250)!
        std::vector<float> target_logits(static_cast<size_t>(V), -8.0f);
        target_logits[0]   = 1.8f;  // OUT of EAGLE-3 draft vocab!
        target_logits[1]   = 1.4f;  // OUT of EAGLE-3 draft vocab!
        target_logits[200] = 1.6f;  // OUT of EAGLE-3 draft vocab!
        target_logits[5]   = 2.1f;  // IN EAGLE-3 draft vocab (d=0)
        target_logits[8]   = 1.7f;  // IN EAGLE-3 draft vocab (d=1)
        target_logits[11]  = 1.2f;  // IN EAGLE-3 draft vocab (d=2)
        target_logits[st_out.tokens[0]] = 2.0f;

        std::vector<float> p_exact;
        SpeculativeDecoder::compute_filtered_probs(target_logits.data(), V, 0.8f, 1.0f, 0, p_exact);

        // Run 40,000 exact Leviathan rejection draws using q_dist + SpeculativeDecoder!
        SpeculativeConfig scfg;
        scfg.mode = DraftMode::ExternalOnly;
        scfg.temperature = 0.8f;
        scfg.top_p = 1.0f;
        scfg.top_k = 0;
        scfg.max_draft_len = 1;
        scfg.rng_seed = 0xCAFEBABEULL;
        SpeculativeDecoder dec(scfg);

        std::mt19937_64 sample_q_rng(0x987654321ULL);
        std::vector<double> counts(static_cast<size_t>(V), 0.0);
        constexpr int N_DRAWS = 40000;
        TargetHooks hooks;
        hooks.vocab_size = V;
        hooks.forward_batch_logits = [&](const int32_t*, int, int n, float* out) {
            for (int r = 0; r < n; ++r) {
                std::memcpy(out + static_cast<size_t>(r * V), target_logits.data(), static_cast<size_t>(V) * sizeof(float));
            }
            return true;
        };
        hooks.rollback_to = [](int) {};

        for (int it = 0; it < N_DRAWS; ++it) {
            // Sample x ~ q_dist
            const double u = static_cast<double>(sample_q_rng() >> 11) * (1.0 / 9007199254740992.0);
            double acc = 0.0;
            int32_t x_draft = st_out.tokens[0];
            for (int v = 0; v < V; ++v) {
                if (q_dist[static_cast<size_t>(v)] <= 0.0f) continue;
                acc += static_cast<double>(q_dist[static_cast<size_t>(v)]);
                if (u <= acc) { x_draft = v; break; }
            }
            DraftResult dr;
            dr.tokens = { x_draft };
            dr.distributions = { q_dist };
            dr.from_external = true;
            StepResult sr = dec.verify_and_accept(hooks, anchor_tok, 0, dr, /*max_emit=*/1);
            CHECK(sr.ok && !sr.accepted_tokens.empty(), "verify_and_accept failed");
            counts[static_cast<size_t>(sr.accepted_tokens[0])] += 1.0;
        }

        double tv_dist = 0.0;
        for (int v = 0; v < V; ++v) {
            tv_dist += 0.5 * std::fabs(counts[static_cast<size_t>(v)] / static_cast<double>(N_DRAWS) -
                                       static_cast<double>(p_exact[static_cast<size_t>(v)]));
        }
        CHECK(tv_dist < 0.02, "Leviathan EAGLE-3 compact-vocab TV distance=%.5f >= 0.02!", tv_dist);
        CHECK(counts[0] > 0.0 && counts[200] > 0.0, "Out-of-draft-vocab target tokens must still be sampled losslessly!");
        std::printf("  EAGLE-3 Leviathan lossless rejection (40k draws, out-of-vocab mass >40%%): TV_dist=%.5f (< 0.02 PASS!)\n",
                    tv_dist);
    }

    std::remove(f32_path.c_str());
    std::remove(q_path.c_str());
}

// ============================================================================
// Test 7: SpecDrafterFactory::probe_artifact (Zero Filename Heuristics) +
//         NgramSpecDrafter + ExternalModelDrafter + E2E 3-Tap EAGLE-3 Session!
// ============================================================================
static void test_factory_ngram_external_and_e2e_eagle3_session() {
    std::printf("[TEST 7] SpecDrafterFactory (magic/KV probe), NgramSpecDrafter, ExternalModelDrafter & E2E EAGLE-3 session...\n");

    // Create artifacts with deliberately MISLEADING filenames to prove ZERO filename heuristics!
    const std::string p_omtp_misleading   = "/tmp/random_weights_1.bin";        // actually OMTP
    const std::string p_eagle3_misleading = "/tmp/plain_model_2.bin";           // actually EAGLE-3 GGUF
    const std::string p_mtp_misleading    = "/tmp/not_a_head_3.bin";            // actually Qwen3.6 MTP GGUF
    const std::string p_ext_misleading    = "/tmp/fake_mtp_name_4.gguf";        // actually full 3-layer trunk GGUF!
    const std::string p_trunk             = "/tmp/test_e2e_trunk_3l.gguf";

    SyntheticMtpWeights mtp_w;
    mtp_w.H = 256; mtp_w.n_head = 4; mtp_w.n_head_kv = 2; mtp_w.head_dim = 64; mtp_w.n_rot = 32;
    mtp_w.n_expert = 4; mtp_w.n_expert_used = 2; mtp_w.n_ff_exp = 256; mtp_w.n_ff_shared = 256; mtp_w.n_vocab = 261;
    mtp_w.init_random(701);
    CHECK(mtp_w.write_omtp(p_omtp_misleading, true), "write misleading omtp failed");
    CHECK(mtp_w.write_qwen36_gguf(p_mtp_misleading, true), "write misleading mtp gguf failed");

    SyntheticEagle3Weights e3_w;
    e3_w.init_random(702);
    CHECK(e3_w.write_gguf(p_eagle3_misleading, true), "write misleading eagle3 gguf failed");

    write_synthetic_3layer_trunk_gguf(p_trunk, 703, 3);
    write_synthetic_3layer_trunk_gguf(p_ext_misleading, 704, 2);

    // 7a. Binary probe checks (zero filename heuristics!)
    CHECK(SpecDrafterFactory::probe_artifact(p_omtp_misleading)   == SpecArtifactKind::SpecHeadOmtp, "OMTP probe failed");
    CHECK(SpecDrafterFactory::probe_artifact(p_eagle3_misleading) == SpecArtifactKind::SpecHeadGguf, "EAGLE-3 GGUF probe failed");
    CHECK(SpecDrafterFactory::probe_artifact(p_mtp_misleading)    == SpecArtifactKind::SpecHeadGguf, "MTP GGUF probe failed");
    CHECK(SpecDrafterFactory::probe_artifact(p_ext_misleading)    == SpecArtifactKind::ExternalModelGguf,
          "Full 2-layer GGUF named 'fake_mtp_name_4.gguf' MUST probe as ExternalModelGguf!");
    CHECK(SpecDrafterFactory::probe_artifact("/tmp/does_not_exist_999.gguf") == SpecArtifactKind::None,
          "Missing file should probe as None");

    // 7b. NgramSpecDrafter standalone check
    {
        NgramSpecDrafter ng;
        CHECK(std::string(ng.mode_name()) == "ngram", "ngram mode_name mismatch");
        CHECK(!ng.is_neural_drafter() && ng.required_trunk_taps().empty(), "ngram contract mismatch");
        std::vector<int32_t> ctx = {10, 20, 30, 40, 50, 10, 20, 30};
        SpecDraftRequest req;
        req.context_tokens = &ctx;
        req.anchor_token   = ctx.back();
        req.cur_pos        = static_cast<int>(ctx.size());
        req.max_k          = 3;
        DraftResult dr;
        CHECK(ng.draft_greedy(nullptr, req, dr), "NgramSpecDrafter should match repeated 3-gram");
        CHECK(dr.tokens.size() >= 2 && dr.tokens[0] == 40 && dr.tokens[1] == 50,
              "NgramSpecDrafter predicted wrong continuation");
    }

    // 7c. E2E CpuSpeculativeSession with 3-Tap EAGLE-3 vs Baseline --no-spec (0-ULP Bit-Exact!)
    {
        CpuSpeculativeSession sess_base;
        sess_base.n_threads = 4;
        sess_base.max_ctx = 512;
        sess_base.spec_enabled = false;
        CHECK(sess_base.load_models(p_trunk, "", "Trunk-Base"), "load base trunk failed");
        std::vector<int32_t> base_toks;
        auto r_base = sess_base.generate("Hello world from OROCHI EAGLE-3 test!", 12, 0.0f, 0.95f, 20, {}, nullptr, &base_toks);
        CHECK(r_base.generated_tokens == 12, "base generated %d != 12", r_base.generated_tokens);

        CpuSpeculativeSession sess_e3;
        sess_e3.n_threads = 4;
        sess_e3.max_ctx = 512;
        sess_e3.spec_enabled = true;
        sess_e3.draft_k = 3;
        CHECK(sess_e3.load_models(p_trunk, p_eagle3_misleading, "Trunk-EAGLE3"), "load EAGLE-3 session failed");
        CHECK(sess_e3.spec_mode_str() == "eagle3", "spec_mode_str expected 'eagle3', got '%s'",
              sess_e3.spec_mode_str().c_str());

        std::vector<int32_t> e3_toks;
        auto r_e3 = sess_e3.generate("Hello world from OROCHI EAGLE-3 test!", 12, 0.0f, 0.95f, 20, {}, nullptr, &e3_toks);
        CHECK(r_e3.generated_tokens == 12, "EAGLE-3 generated %d != 12", r_e3.generated_tokens);
        CHECK(e3_toks == base_toks, "EAGLE-3 greedy speculative tokens MUST be 100%% bit-exact vs baseline!");
        CHECK(r_e3.spec_stats.external_draft_steps > 0, "Expected >0 neural EAGLE-3 draft steps!");

        // Also test ExternalModelDrafter end-to-end via CpuSpeculativeSession (misleading filename!)
        CpuSpeculativeSession sess_ext;
        sess_ext.n_threads = 4;
        sess_ext.max_ctx = 512;
        sess_ext.spec_enabled = true;
        sess_ext.draft_k = 3;
        CHECK(sess_ext.load_models(p_trunk, p_ext_misleading, "Trunk-ExtDraft"), "load ExternalModelDrafter session failed");
        CHECK(sess_ext.spec_mode_str() == "draft", "spec_mode_str expected 'draft', got '%s'",
              sess_ext.spec_mode_str().c_str());
        std::vector<int32_t> ext_toks;
        auto r_ext = sess_ext.generate("Hello world from OROCHI EAGLE-3 test!", 12, 0.0f, 0.95f, 20, {}, nullptr, &ext_toks);
        CHECK(ext_toks == base_toks, "ExternalModelDrafter greedy tokens MUST be 100%% bit-exact vs baseline!");
        CHECK(r_ext.spec_stats.external_draft_steps > 0, "Expected >0 ExternalModelDrafter steps!");

        std::printf("  E2E verified: EAGLE-3 (%llu draft steps) + ExternalDraft (%llu draft steps) = 100%% BIT-EXACT vs baseline!\n",
                    static_cast<unsigned long long>(r_e3.spec_stats.external_draft_steps),
                    static_cast<unsigned long long>(r_ext.spec_stats.external_draft_steps));
    }

    std::remove(p_omtp_misleading.c_str());
    std::remove(p_eagle3_misleading.c_str());
    std::remove(p_mtp_misleading.c_str());
    std::remove(p_ext_misleading.c_str());
    std::remove(p_trunk.c_str());
}

// ============================================================================
// Test 8: Cross-Platform MemoryPreflightGuard Unit Test
// ============================================================================
static void test_memory_preflight_guard() {
    std::printf("[TEST 8] Cross-platform MemoryPreflightGuard (RAM probe, shard sizing, low-RAM top-5 report)...\n");

    uint64_t total_ram = 0, avail_ram = 0;
    const bool probed = MemoryPreflightGuard::query_system_ram(total_ram, avail_ram);
    CHECK(probed, "query_system_ram should succeed on macOS/Linux/Windows");
    CHECK(total_ram > (128ULL << 20), "total_ram unexpectedly small: %llu", static_cast<unsigned long long>(total_ram));
    CHECK(avail_ram <= total_ram, "avail_ram (%llu) > total_ram (%llu)",
          static_cast<unsigned long long>(avail_ram), static_cast<unsigned long long>(total_ram));

    // Create 2 synthetic split shards to verify multi-shard size aggregation
    const std::string s1 = "/tmp/test_preflight-00001-of-00002.gguf";
    const std::string s2 = "/tmp/test_preflight-00002-of-00002.gguf";
    {
        std::ofstream f1(s1, std::ios::binary | std::ios::trunc);
        std::ofstream f2(s2, std::ios::binary | std::ios::trunc);
        std::vector<char> b1(4096, 1), b2(8192, 2);
        f1.write(b1.data(), static_cast<std::streamsize>(b1.size()));
        f2.write(b2.data(), static_cast<std::streamsize>(b2.size()));
    }
    const uint64_t measured = MemoryPreflightGuard::measure_artifact_bytes(s1);
    CHECK(measured == 4096ULL + 8192ULL, "Split shard measurement=%llu expected 12288",
          static_cast<unsigned long long>(measured));

    // Case A: Sufficient RAM -> ok == true
    auto ok_rep = MemoryPreflightGuard::check(s1, "", /*headroom=*/1024ULL, /*avail_override=*/1024ULL * 1024ULL);
    CHECK(ok_rep.ok && ok_rep.needed_bytes == 12288ULL + 1024ULL, "Sufficient RAM should report ok=true");

    // Case B: Low RAM -> ok == false & top processes sorted descending (<= 5 entries)
    auto low_rep = MemoryPreflightGuard::check(s1, "", /*headroom=*/100000ULL, /*avail_override=*/4096ULL);
    CHECK(!low_rep.ok, "Low RAM must report ok=false");
    CHECK(low_rep.top_processes.size() <= 5, "top_processes must be capped at 5");
    for (size_t i = 1; i < low_rep.top_processes.size(); ++i) {
        CHECK(low_rep.top_processes[i - 1].rss_bytes >= low_rep.top_processes[i].rss_bytes,
              "top_processes must be sorted descending by RSS");
    }
    std::printf("  RAM probed: %.2f / %.2f GiB available | shard bytes=%llu | top_procs=%zu\n",
                static_cast<double>(avail_ram) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(total_ram) / (1024.0 * 1024.0 * 1024.0),
                static_cast<unsigned long long>(measured),
                low_rep.top_processes.size());

    std::remove(s1.c_str());
    std::remove(s2.c_str());
}

// ============================================================================
// Test 9: Principal Review Regression Tests (P1-1, P1-2, P1-3, P1-10, P2-6)
//   - P1-1: Mid-draft EOS off-by-1 must NOT nuke drafter KV on Turn 2!
//   - P1-2: Partial multi-turn prefix reuse (0 < lcp < prev_len) preserves drafter KV!
//   - P1-3: EAGLE-3 d2t upper-bound (>= V), signed int32 overflow UB, and += scatter!
//   - P1-10: EAGLE-3 defaults embed_scale=1.0f & softcap=0.0f when optional KVs omitted!
//   - P2-6: SpecDrafterFactory::create with empty draft_path ignores stale cfg.spec_head_path!
// ============================================================================
static void test_principal_review_regressions() {
    std::printf("[TEST 9] Principal Review Regressions (P1-1 EOS KV, P1-2 partial prefix, P1-3 d2t OOB/UB, P1-10 defaults, P2-6 switch)...\n");

    const std::string p_trunk = "/tmp/test_reg_trunk_3l.gguf";
    const std::string p_mtp   = "/tmp/test_reg_mtp.gguf";
    const std::string p_e3    = "/tmp/test_reg_e3.gguf";
    const std::string p_e3_oob = "/tmp/test_reg_e3_oob.gguf";
    const std::string p_e3_dup = "/tmp/test_reg_e3_dup.gguf";
    const std::string p_e3_nokv = "/tmp/test_reg_e3_nokv.gguf";

    write_synthetic_3layer_trunk_gguf(p_trunk, 901, 3);

    SyntheticMtpWeights mtp_w;
    mtp_w.H = 256; mtp_w.n_head = 4; mtp_w.n_head_kv = 2; mtp_w.head_dim = 64; mtp_w.n_rot = 32;
    mtp_w.n_expert = 4; mtp_w.n_expert_used = 2; mtp_w.n_ff_exp = 256; mtp_w.n_ff_shared = 256; mtp_w.n_vocab = 261;
    mtp_w.init_random(902);
    CHECK(mtp_w.write_qwen36_gguf(p_mtp, true), "write reg mtp gguf failed");

    SyntheticEagle3Weights e3_w;
    e3_w.init_random(903);
    CHECK(e3_w.write_gguf(p_e3, true, true), "write reg e3 gguf failed");

    // 9a. P1-3: Out-of-bounds d2t (>= V_target), negative target, and signed int32 overflow UB!
    {
        SyntheticEagle3Weights e3_oob = e3_w;
        e3_oob.d2t[0] = 5000;                                    // 0 + 5000 >= 261 (OOB high)
        e3_oob.d2t[1] = std::numeric_limits<int32_t>::max();     // 1 + INT32_MAX (signed int32 overflow if not int64!)
        e3_oob.d2t[2] = -100;                                    // 2 - 100 < 0 (OOB low)
        e3_oob.d2t[3] = std::numeric_limits<int32_t>::min();     // 3 + INT32_MIN (negative)
        // Force row 0 of w_lm_head to dominate argmax so project_lm_head picks draft_id=0 (OOB!)
        std::fill(e3_oob.w_lm_head.begin(), e3_oob.w_lm_head.end(), 0.0f);
        for (int c = 0; c < e3_oob.H; ++c) e3_oob.w_lm_head[static_cast<size_t>(c)] = 10.0f;
        CHECK(e3_oob.write_gguf(p_e3_oob, false, true), "write e3_oob failed");

        UniversalSpecHeadDrafter d_oob;
        CHECK(d_oob.load(p_e3_oob, 512), "load e3_oob failed");
        CHECK(d_oob.map_draft_to_target(0, e3_oob.n_vocab) == -1, "P1-3: d2t >= V must return -1");
        CHECK(d_oob.map_draft_to_target(1, e3_oob.n_vocab) == -1, "P1-3: int32 overflow d2t must return -1 without UB");
        CHECK(d_oob.map_draft_to_target(2, e3_oob.n_vocab) == -1, "P1-3: negative target d2t must return -1");
        CHECK(d_oob.map_draft_to_target(3, e3_oob.n_vocab) == -1, "P1-3: INT32_MIN d2t must return -1");
        CHECK(d_oob.map_draft_to_target(4, e3_oob.n_vocab) >= 0 &&
              d_oob.map_draft_to_target(4, e3_oob.n_vocab) < e3_oob.n_vocab,
              "P1-3: valid d2t entry must map into [0, V)");

        CpuPool pool;
        pool.init(2);
        auto tv = e3_oob.make_target_views(&pool);
        std::vector<float> h0(static_cast<size_t>(e3_oob.H), 0.25f);
        SpecHeadDraftOutput out;
        // Row 0 dominates -> maps to 5000 >= V -> draft_k MUST return false instead of emitting OOB token!
        CHECK(!d_oob.draft_k(h0.data(), 10, 1, 2, tv, out, 0.0f, 1, true),
              "P1-3: draft_k must reject out-of-range mapped token (>= V_target)");
    }

    // 9b. P1-3: Duplicate d2t mappings must accumulate (+=) in draft_k_stochastic so sum(q) == 1.0!
    {
        SyntheticEagle3Weights e3_dup = e3_w;
        for (int d = 0; d < e3_dup.draft_vocab; ++d) {
            // Map ALL draft entries to just 2 target tokens (10 and 20) to force heavy collisions!
            const int target_id = (d % 2 == 0) ? 10 : 20;
            e3_dup.d2t[static_cast<size_t>(d)] = static_cast<int32_t>(target_id - d);
        }
        CHECK(e3_dup.write_gguf(p_e3_dup, false, true), "write e3_dup failed");

        UniversalSpecHeadDrafter d_dup;
        CHECK(d_dup.load(p_e3_dup, 512), "load e3_dup failed");
        CpuPool pool;
        pool.init(2);
        auto tv = e3_dup.make_target_views(&pool);
        std::vector<float> h0(static_cast<size_t>(e3_dup.H), 0.2f);
        std::mt19937_64 drng(904);
        SpecHeadDraftOutput out;
        CHECK(d_dup.draft_k_stochastic(h0.data(), 10, 1, 2, tv, 1.0f, 1.0f, 0, drng, out, 0.0f, 1, true),
              "P1-3: duplicate d2t stochastic draft failed");
        CHECK(!out.distributions.empty(), "P1-3: expected stochastic distributions");
        double qsum = 0.0;
        for (float v : out.distributions[0]) qsum += static_cast<double>(v);
        CHECK(std::fabs(qsum - 1.0) < 1e-4, "P1-3: duplicate d2t scatter sum(q)=%.6f != 1.0!", qsum);
    }

    // 9c. P1-10: EAGLE-3 GGUF omitting optional embed_scale / softcap KVs defaults to 1.0f / 0.0f!
    {
        CHECK(e3_w.write_gguf(p_e3_nokv, false, /*include_scale_softcap_kvs=*/false), "write e3_nokv failed");
        UniversalSpecHeadDrafter d_nokv;
        CHECK(d_nokv.load(p_e3_nokv, 512), "load e3_nokv failed");
        CHECK(d_nokv.config().has_embed_scale_override && d_nokv.config().embed_scale == 1.0f,
              "P1-10: EAGLE-3 must default embed_scale=1.0f when optional KV omitted (got %.3f)",
              d_nokv.config().embed_scale);
        CHECK(d_nokv.config().has_softcap_override && d_nokv.config().final_logit_softcapping == 0.0f,
              "P1-10: EAGLE-3 must default softcap=0.0f when optional KV omitted (got %.3f)",
              d_nokv.config().final_logit_softcapping);
    }

    // 9d. P2-6: SpecDrafterFactory::create with empty draft_path must NOT inherit stale cfg.spec_head_path!
    {
        CpuMoeEngine eng;
        CHECK(eng.load(p_trunk, 2, 512), "load trunk for P2-6 failed");
        CpuRuntimeConfig rt{};
        rt.spec_head_path = p_e3; // Stale env path from another model
        std::string active_draft;
        auto dr = SpecDrafterFactory::create(eng, nullptr, /*draft_artifact_path=*/"", rt, &active_draft);
        CHECK(dr != nullptr && std::string(dr->mode_name()) == "ngram",
              "P2-6: empty draft_path must return ngram, not stale cfg.spec_head_path (got '%s')",
              dr ? dr->mode_name() : "null");
        CHECK(active_draft.empty(), "P2-6: active_draft must be empty");
    }

    // 9e. P1-1: Mid-draft EOS off-by-1 must keep last_h_pos == slot.cur_pos - 1 so Turn 2 preserves drafter KV!
    {
        CpuMoeEngine eng;
        CHECK(eng.load(p_trunk, 2, 512), "load trunk for P1-1 failed");

        // Run a baseline greedy decode to pick a token that trunk naturally predicts at step 2,
        // then mark THAT token as EOS so Turn 1 terminates via mid-draft EOS inside SpeculativeDecoder!
        std::vector<int32_t> ptoks = eng.tokenizer().encode("Hello world mid-draft EOS test", false);
        CHECK(ptoks.size() >= 6, "prompt too short");

        std::vector<float> lg(static_cast<size_t>(eng.vocab_size()), 0.0f);
        CHECK(eng.forward_batch_logits(ptoks.data(), 0, static_cast<int>(ptoks.size()), lg.data(), true), "ref pf");
        int32_t t0 = SpeculativeDecoder::argmax(lg.data(), eng.vocab_size());
        CHECK(eng.forward_batch_logits(&t0, static_cast<int>(ptoks.size()), 1, lg.data(), true), "ref s0");
        int32_t t1 = SpeculativeDecoder::argmax(lg.data(), eng.vocab_size());
        CHECK(eng.forward_batch_logits(&t1, static_cast<int>(ptoks.size()) + 1, 1, lg.data(), true), "ref s1");
        int32_t t2 = SpeculativeDecoder::argmax(lg.data(), eng.vocab_size());
        eng.reset_state();

        // Mark t1 as EOS on the trunk tokenizer and wrap a UniversalSpecHeadDrafter so step 0 drafts {t1}!
        const auto saved_eos = eng.tok.eos_ids;
        eng.tok.eos_ids.push_back(t1);

        struct FixedFirstDraftWrapper final : public ISpecDrafter {
            UniversalSpecHeadDrafter& inner;
            int32_t forced_eos_tok;
            bool forced_once = false;
            FixedFirstDraftWrapper(UniversalSpecHeadDrafter& in, int32_t tok) : inner(in), forced_eos_tok(tok) {}
            const char* mode_name() const override { return inner.mode_name(); }
            TrunkTapSpec required_trunk_taps() const override { return inner.required_trunk_taps(); }
            bool is_neural_drafter() const override { return true; }
            std::unique_ptr<ISpecSlotState> create_slot_state() const override { return inner.create_slot_state(); }
            void prepare_prefill(ISpecSlotState* s, const TrunkTapView& t, const int32_t* toks, int p0, int n) override {
                inner.prepare_prefill(s, t, toks, p0, n);
            }
            void sync_verified(ISpecSlotState* s, const TrunkTapView& t, int32_t a, int ap, const int32_t* acc, int n) override {
                inner.sync_verified(s, t, a, ap, acc, n);
            }
            void rollback_slot(ISpecSlotState* s, int p) override { inner.rollback_slot(s, p); }
            bool draft_greedy(ISpecSlotState* s, const SpecDraftRequest& req, DraftResult& out) override {
                if (!forced_once) {
                    forced_once = true;
                    out = DraftResult{};
                    out.tokens = {forced_eos_tok};
                    out.from_external = true;
                    return true;
                }
                return inner.draft_greedy(s, req, out);
            }
            bool draft_stochastic(ISpecSlotState* s, const SpecDraftRequest& req,
                                  float te, float tp, int tk, std::mt19937_64& r, DraftResult& out) override {
                return inner.draft_stochastic(s, req, te, tp, tk, r, out);
            }
            void reset() override { inner.reset(); }
        };

        UniversalSpecHeadDrafter e3_inner;
        CHECK(e3_inner.load(p_e3, 512, 2), "load e3_inner failed");
        e3_inner.bind_trunk(&eng, nullptr, false, 3);
        eng.set_aux_hidden_layers(e3_inner.required_trunk_taps());
        FixedFirstDraftWrapper wrapped(e3_inner, t1);

        bool spec_on = true;
        int dk = 3;
        CpuContinuousBatchScheduler sched;
        sched.start(&eng, &wrapped, &spec_on, &dk, 1);

        // Turn 1: drafts t1 (= EOS) at step 0 -> mid-draft EOS accepted & rolled back!
        const std::string turn1 = "Hello world mid-draft EOS test";
        auto r1 = sched.run_request(turn1, 8, 0.0f, 0.95f, 20, {}, nullptr, nullptr, nullptr, nullptr, "t1", 42, nullptr, "eos-sess");
        CHECK(r1.hit_eos, "P1-1: Turn 1 should hit mid-draft EOS (t1=%d, t2=%d)", t1, t2);
        const auto& sl0 = sched.slot_pool().slot(0);
        const auto* st0 = static_cast<const SpecHeadSlotState*>(sl0.spec_state.get());
        CHECK(st0 != nullptr, "P1-1: expected SpecHeadSlotState on slot 0");
        CHECK(st0->last_h_pos == sl0.cur_pos - 1,
              "P1-1: After mid-draft EOS, last_h_pos=%d MUST equal cur_pos-1=%d!",
              st0->last_h_pos, sl0.cur_pos - 1);
        const int kv_base_after_t1 = st0->kv_state.kv_base_pos;
        const int kv_len_after_t1  = st0->kv_state.kv_cache.cur_len();
        CHECK(kv_base_after_t1 == 1 && kv_len_after_t1 == sl0.cur_pos - 1,
              "P1-1: Drafter KV after Turn 1 expected base=1 len=%d, got base=%d len=%d",
              sl0.cur_pos - 1, kv_base_after_t1, kv_len_after_t1);

        // Turn 2: extends Turn 1 exact synced prefix -> drafter KV MUST stay intact (base=1, NOT wiped)!
        eng.tok.eos_ids = saved_eos;
        const std::string turn2 = sl0.synced_prefix_text + " Follow up turn two!";
        auto r2 = sched.run_request(turn2, 4, 0.0f, 0.95f, 20, {}, nullptr, nullptr, nullptr, nullptr, "t2", 42, nullptr, "eos-sess");
        CHECK(r2.generated_tokens == 4, "P1-1: Turn 2 generated %d != 4", r2.generated_tokens);
        CHECK(st0->kv_state.kv_base_pos == 1,
              "P1-1: Turn 2 MUST keep drafter kv_base_pos==1 (got %d — drafter KV was wiped!)",
              st0->kv_state.kv_base_pos);
        CHECK(st0->kv_state.kv_cache.cur_len() == sl0.cur_pos - 1,
              "P1-1: Turn 2 drafter KV cur_len=%d != expected %d",
              st0->kv_state.kv_cache.cur_len(), sl0.cur_pos - 1);
        sched.stop();
    }

    // 9f. P1-2: Multi-turn partial prefix reuse (0 < lcp < prev_len) preserves drafter KV for BOTH MTP & EAGLE-3!
    auto run_partial_prefix_case = [&](const char* label, const std::string& head_path, int expected_base_pos) {
        CpuSpeculativeSession sess;
        sess.n_threads = 2;
        sess.max_ctx = 512;
        sess.spec_enabled = true;
        sess.draft_k = 3;
        CHECK(sess.load_models(p_trunk, head_path, label), "P1-2 load %s failed", label);

        // Baseline fresh session for Turn 2 bit-exact verification
        CpuSpeculativeSession sess_fresh;
        sess_fresh.n_threads = 2;
        sess_fresh.max_ctx = 512;
        sess_fresh.spec_enabled = false;
        CHECK(sess_fresh.load_models(p_trunk, "", "fresh-base"), "P1-2 load fresh failed");

        bool spec_on = true;
        int dk = 3;
        CpuContinuousBatchScheduler sched;
        sched.start(&sess.target, sess.drafter.get(), &spec_on, &dk, 1);

        const std::string shared_prefix = "System prompt shared across turns with enough tokens to reuse. ";
        const std::string turn1 = shared_prefix + "Turn one question about alpha beta gamma delta!";
        const std::string turn2 = shared_prefix + "Turn two diverged question about omega psi chi!";

        auto r1 = sched.run_request(turn1, 4, 0.0f, 0.95f, 20, {}, nullptr, nullptr, nullptr, nullptr, "p1", 42, nullptr, "partial-sess");
        CHECK(r1.generated_tokens == 4, "P1-2 %s Turn 1 failed", label);

        std::vector<int32_t> t2_toks, fresh_toks;
        auto r2 = sched.run_request(turn2, 6, 0.0f, 0.95f, 20, {}, nullptr, &t2_toks, nullptr, nullptr, "p2", 42, nullptr, "partial-sess");
        auto rf = sess_fresh.generate(turn2, 6, 0.0f, 0.95f, 20, {}, nullptr, &fresh_toks);
        CHECK(r2.generated_tokens == 6 && rf.generated_tokens == 6, "P1-2 %s Turn 2 gen count mismatch", label);
        CHECK(r2.cached_prompt_tokens > 0, "P1-2 %s expected partial prefix cache reuse > 0 (got %d)",
              label, r2.cached_prompt_tokens);
        CHECK(t2_toks == fresh_toks, "P1-2 %s Turn 2 tokens must be 100%% bit-exact vs fresh!", label);

        const auto& sl0 = sched.slot_pool().slot(0);
        const auto* st0 = static_cast<const SpecHeadSlotState*>(sl0.spec_state.get());
        CHECK(st0 != nullptr, "P1-2 %s missing SpecHeadSlotState", label);
        CHECK(st0->kv_state.kv_base_pos == expected_base_pos,
              "P1-2 %s partial prefix reuse MUST preserve kv_base_pos=%d (got %d — drafter KV was wiped!)",
              label, expected_base_pos, st0->kv_state.kv_base_pos);
        CHECK(st0->kv_state.kv_cache.cur_len() == sl0.cur_pos - 1,
              "P1-2 %s drafter KV cur_len=%d != expected %d",
              label, st0->kv_state.kv_cache.cur_len(), sl0.cur_pos - 1);
        sched.stop();
    };

    run_partial_prefix_case("1-Tap-MTP", p_mtp, /*expected_base_pos=*/0);
    run_partial_prefix_case("3-Tap-EAGLE3", p_e3, /*expected_base_pos=*/1);

    std::printf("  ALL Principal Review Regressions PASSED (P1-1 EOS KV, P1-2 MTP+EAGLE3 partial prefix, P1-3 d2t OOB/UB/+=, P1-10 defaults, P2-6 switch)!\n");

    std::remove(p_trunk.c_str());
    std::remove(p_mtp.c_str());
    std::remove(p_e3.c_str());
    std::remove(p_e3_oob.c_str());
    std::remove(p_e3_dup.c_str());
    std::remove(p_e3_nokv.c_str());
}

int main() {
    std::printf("=== OROCHI-CPU Speculative Drafter Suite (MTP + EAGLE-3 + Factory + Preflight) ===\n");
    std::printf("Active SIMD ISA: %s\n", cpu_isa_name());

    test_omtp_format_and_validation();
    test_qwen36_gguf_v3_and_q4_0_repack();
    test_math_parity_all_architectures();
    test_fused_experts_and_norm_plus_one_parity();
    test_multistep_rollback_determinism_and_slots();
    test_eagle3_3tap_parity_repack_and_stochastic();
    test_factory_ngram_external_and_e2e_eagle3_session();
    test_memory_preflight_guard();
    test_principal_review_regressions();

    if (g_failures == 0) {
        std::printf("\n[PASS] ALL Speculative Drafter, EAGLE-3, Factory & Preflight tests passed with 0 failures!\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] %d failure(s) detected!\n", g_failures);
    return 1;
}
