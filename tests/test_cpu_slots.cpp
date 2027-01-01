// test_cpu_slots.cpp — Multi-User Lazy Slot Pool & Continuous Batching Verification Suite
// Compile with ASan/UBSan & strict warnings:
//   clang++ -O2 -std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc tests/test_cpu_slots.cpp -pthread -o build/test_cpu_slots
//
// Proves:
//   1. Lazy slot allocation (solo user = 1 allocated slot = 0 MB extra RAM; concurrent users grow lazily; reset frees slots > 0)
//   2. Multi-slot isolation & 0.000e+00 BIT-EXACT logits across 4 concurrent slots on BOTH:
//        - Qwen3.5/3.6 MoE (`qwen35moe`: DeltaNet + Full GQA + SwiGLU MoE + Shared Expert)
//        - Gemma 4 MoE     (`gemma4`:    SWA + Full Attn + k_eq_v + Proportional RoPE + GeGLU MoE + Softcap)
//   3. Zero blocking under continuous batching: User 2 arriving mid-generation finishes BEFORE User 1 finishes!
//   4. Clean targeted cancellation: cancelling User 2 frees ONLY User 2's slot while Users 1, 3, 4 finish 100% bit-exact!
//   5. Multi-turn slot-affinity prefix reuse across independent concurrent users!

#include "engine/cpu_moe_engine.hpp"
#include "engine/cpu_slot_pool.hpp"
#include "engine/cpu_spec_head_drafter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace orochi::cpu_moe;

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_failures++; \
    } \
} while (0)

// ============================================================================
// Minimal Quantizers & GGUF v3 Writer for Self-Contained Synthetic Models
// ============================================================================
static void q_q4_0(const float* src, int K, uint8_t* dst) {
    int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        float d = amax / 7.0f;
        float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = dst + (size_t)b * 18;
        uint16_t dh = f32_to_fp16(d);
        std::memcpy(bp, &dh, 2);
        uint8_t* qs = bp + 2;
        for (int j = 0; j < 16; ++j) {
            int q0 = std::clamp((int)std::lrintf(x[j]      * inv) + 8, 0, 15);
            int q1 = std::clamp((int)std::lrintf(x[j + 16] * inv) + 8, 0, 15);
            qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

static void q_q8_0(const float* src, int K, uint8_t* dst) {
    int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        float d = amax / 127.0f;
        float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = dst + (size_t)b * 34;
        uint16_t dh = f32_to_fp16(d);
        std::memcpy(bp, &dh, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(bp + 2);
        for (int j = 0; j < 32; ++j) qs[j] = (int8_t)std::clamp((int)std::lrintf(x[j] * inv), -127, 127);
    }
}

static void q_q4_k(const float* src, int K, uint8_t* dst) {
    int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 256;
        uint8_t* bp = dst + (size_t)b * 144;
        std::memset(bp, 0, 144);
        float sub_min[8], sub_sc[8], max_sc = 0.0f, max_mn = 0.0f;
        for (int s = 0; s < 8; ++s) {
            float mn = x[s * 32], mx = x[s * 32];
            for (int l = 1; l < 32; ++l) { mn = std::min(mn, x[s * 32 + l]); mx = std::max(mx, x[s * 32 + l]); }
            if (mn > 0.0f) mn = 0.0f;
            sub_sc[s] = (mx - mn) / 15.0f;
            sub_min[s] = -mn;
            max_sc = std::max(max_sc, sub_sc[s]);
            max_mn = std::max(max_mn, sub_min[s]);
        }
        float d = max_sc / 63.0f, dmin = max_mn / 63.0f;
        uint16_t dh = f32_to_fp16(d), dmh = f32_to_fp16(dmin);
        std::memcpy(bp, &dh, 2); std::memcpy(bp + 2, &dmh, 2);
        d = fp16_to_f32_fast(dh); dmin = fp16_to_f32_fast(dmh);
        uint8_t qsc[8], qmn[8];
        for (int s = 0; s < 8; ++s) {
            qsc[s] = (d > 1e-12f)    ? (uint8_t)std::clamp((int)std::lrintf(sub_sc[s]  / d),    0, 63) : 0;
            qmn[s] = (dmin > 1e-12f) ? (uint8_t)std::clamp((int)std::lrintf(sub_min[s] / dmin), 0, 63) : 0;
        }
        uint8_t* scales = bp + 4;
        for (int j = 0; j < 4; ++j) { scales[j] = qsc[j] & 63; scales[j + 4] = qmn[j] & 63; }
        for (int j = 4; j < 8; ++j) {
            scales[j + 4]  = (uint8_t)((qsc[j] & 0xF) | ((qmn[j] & 0xF) << 4));
            scales[j - 4] |= (uint8_t)((qsc[j] >> 4) << 6);
            scales[j]     |= (uint8_t)((qmn[j] >> 4) << 6);
        }
        uint8_t* qs = bp + 16;
        for (int c = 0; c < 4; ++c) {
            float d1 = d * qsc[2 * c], m1 = dmin * qmn[2 * c];
            float d2 = d * qsc[2 * c + 1], m2 = dmin * qmn[2 * c + 1];
            float i1 = (d1 > 1e-12f) ? (1.0f / d1) : 0.0f;
            float i2 = (d2 > 1e-12f) ? (1.0f / d2) : 0.0f;
            for (int l = 0; l < 32; ++l) {
                int v1 = std::clamp((int)std::lrintf((x[c * 64 + l]      + m1) * i1), 0, 15);
                int v2 = std::clamp((int)std::lrintf((x[c * 64 + 32 + l] + m2) * i2), 0, 15);
                qs[c * 32 + l] = (uint8_t)(v1 | (v2 << 4));
            }
        }
    }
}

static void q_q5_k(const float* src, int K, uint8_t* dst) {
    int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 256;
        uint8_t* bp = dst + (size_t)b * 176;
        std::memset(bp, 0, 176);
        float sub_min[8], sub_sc[8], max_sc = 0.0f, max_mn = 0.0f;
        for (int s = 0; s < 8; ++s) {
            float mn = x[s * 32], mx = x[s * 32];
            for (int l = 1; l < 32; ++l) { mn = std::min(mn, x[s * 32 + l]); mx = std::max(mx, x[s * 32 + l]); }
            if (mn > 0.0f) mn = 0.0f;
            sub_sc[s] = (mx - mn) / 31.0f;
            sub_min[s] = -mn;
            max_sc = std::max(max_sc, sub_sc[s]);
            max_mn = std::max(max_mn, sub_min[s]);
        }
        float d = max_sc / 63.0f, dmin = max_mn / 63.0f;
        uint16_t dh = f32_to_fp16(d), dmh = f32_to_fp16(dmin);
        std::memcpy(bp, &dh, 2); std::memcpy(bp + 2, &dmh, 2);
        d = fp16_to_f32_fast(dh); dmin = fp16_to_f32_fast(dmh);
        uint8_t qsc[8], qmn[8];
        for (int s = 0; s < 8; ++s) {
            qsc[s] = (d > 1e-12f)    ? (uint8_t)std::clamp((int)std::lrintf(sub_sc[s]  / d),    0, 63) : 0;
            qmn[s] = (dmin > 1e-12f) ? (uint8_t)std::clamp((int)std::lrintf(sub_min[s] / dmin), 0, 63) : 0;
        }
        uint8_t* scales = bp + 4;
        for (int j = 0; j < 4; ++j) { scales[j] = qsc[j] & 63; scales[j + 4] = qmn[j] & 63; }
        for (int j = 4; j < 8; ++j) {
            scales[j + 4]  = (uint8_t)((qsc[j] & 0xF) | ((qmn[j] & 0xF) << 4));
            scales[j - 4] |= (uint8_t)((qsc[j] >> 4) << 6);
            scales[j]     |= (uint8_t)((qmn[j] >> 4) << 6);
        }
        uint8_t* qh = bp + 16;
        uint8_t* ql = bp + 48;
        for (int c = 0; c < 4; ++c) {
            float d1 = d * qsc[2 * c], m1 = dmin * qmn[2 * c];
            float d2 = d * qsc[2 * c + 1], m2 = dmin * qmn[2 * c + 1];
            float i1 = (d1 > 1e-12f) ? (1.0f / d1) : 0.0f;
            float i2 = (d2 > 1e-12f) ? (1.0f / d2) : 0.0f;
            uint8_t u1 = (uint8_t)(1u << (2 * c)), u2 = (uint8_t)(2u << (2 * c));
            for (int l = 0; l < 32; ++l) {
                int v1 = std::clamp((int)std::lrintf((x[c * 64 + l]      + m1) * i1), 0, 31);
                int v2 = std::clamp((int)std::lrintf((x[c * 64 + 32 + l] + m2) * i2), 0, 31);
                ql[c * 32 + l] = (uint8_t)((v1 & 0xF) | ((v2 & 0xF) << 4));
                if (v1 >= 16) qh[l] |= u1;
                if (v2 >= 16) qh[l] |= u2;
            }
        }
    }
}

static void q_q6_k(const float* src, int K, uint8_t* dst) {
    int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 256;
        uint8_t* bp = dst + (size_t)b * 210;
        std::memset(bp, 0, 210);
        float sub_amax[16], max_a = 0.0f;
        for (int s = 0; s < 16; ++s) {
            float a = 0.0f;
            for (int l = 0; l < 16; ++l) a = std::max(a, std::fabs(x[s * 16 + l]));
            sub_amax[s] = a;
            max_a = std::max(max_a, a);
        }
        float d = (max_a / 31.0f) / 127.0f;
        uint16_t dh = f32_to_fp16(d);
        std::memcpy(bp + 208, &dh, 2);
        d = fp16_to_f32_fast(dh);
        int8_t* sc = reinterpret_cast<int8_t*>(bp + 192);
        uint8_t* ql = bp;
        uint8_t* qh = bp + 128;
        for (int s = 0; s < 16; ++s) {
            sc[s] = (d > 1e-12f) ? (int8_t)std::clamp((int)std::lrintf((sub_amax[s] / 31.0f) / d), 1, 127) : 0;
        }
        for (int h = 0; h < 2; ++h) {
            const float* xh = x + h * 128;
            uint8_t* qlh = ql + h * 64;
            uint8_t* qhh = qh + h * 32;
            const int8_t* sch = sc + h * 8;
            for (int l = 0; l < 32; ++l) {
                int is = l >> 4;
                auto q6 = [&](float v, int8_t s) -> int {
                    float dd = d * (float)s;
                    return std::clamp((int)std::lrintf(dd > 1e-12f ? v / dd : 0.0f) + 32, 0, 63);
                };
                int q1 = q6(xh[l +  0], sch[is + 0]);
                int q2 = q6(xh[l + 32], sch[is + 2]);
                int q3 = q6(xh[l + 64], sch[is + 4]);
                int q4 = q6(xh[l + 96], sch[is + 6]);
                qlh[l +  0] = (uint8_t)((q1 & 0xF) | ((q3 & 0xF) << 4));
                qlh[l + 32] = (uint8_t)((q2 & 0xF) | ((q4 & 0xF) << 4));
                qhh[l]      = (uint8_t)(((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) |
                                        (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6));
            }
        }
    }
}

static void quant_mat(const float* src, int N, int K, uint32_t t, std::vector<uint8_t>& out) {
    size_t rb = quant_row_bytes(t, K);
    out.assign((size_t)N * rb, 0);
    for (int r = 0; r < N; ++r) {
        const float* sr = src + (size_t)r * K;
        uint8_t* dr = out.data() + (size_t)r * rb;
        if (t == GGML_Q4_0)      q_q4_0(sr, K, dr);
        else if (t == GGML_Q8_0) q_q8_0(sr, K, dr);
        else if (t == GGML_Q4_K) q_q4_k(sr, K, dr);
        else if (t == GGML_Q5_K) q_q5_k(sr, K, dr);
        else if (t == GGML_Q6_K) q_q6_k(sr, K, dr);
        else                     std::memcpy(dr, sr, (size_t)K * 4);
    }
}

struct MiniGgufWriter {
    struct Kv { std::string key; uint32_t type; std::vector<uint8_t> val; };
    struct Tens { std::string name; std::vector<uint64_t> dims; uint32_t type; std::vector<uint8_t> data; };
    std::vector<Kv> kvs;
    std::vector<Tens> tens;

    static void push_u32(std::vector<uint8_t>& b, uint32_t v) {
        size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4);
    }
    static void push_i32(std::vector<uint8_t>& b, int32_t v) {
        size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4);
    }
    static void push_u64(std::vector<uint8_t>& b, uint64_t v) {
        size_t o = b.size(); b.resize(o + 8); std::memcpy(b.data() + o, &v, 8);
    }
    static void push_f32(std::vector<uint8_t>& b, float v) {
        size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4);
    }
    static void push_str(std::vector<uint8_t>& b, const std::string& s) {
        push_u64(b, (uint64_t)s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

    void add_u32(const std::string& k, uint32_t v) { Kv e{k, 4, {}}; push_u32(e.val, v); kvs.push_back(std::move(e)); }
    void add_f32(const std::string& k, float v)    { Kv e{k, 6, {}}; push_f32(e.val, v); kvs.push_back(std::move(e)); }
    void add_str(const std::string& k, const std::string& s) { Kv e{k, 8, {}}; push_str(e.val, s); kvs.push_back(std::move(e)); }
    void add_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        Kv e{k, 9, {}}; push_u32(e.val, 8); push_u64(e.val, arr.size());
        for (const auto& s : arr) push_str(e.val, s);
        kvs.push_back(std::move(e));
    }
    void add_i32_arr(const std::string& k, const std::vector<int32_t>& arr) {
        Kv e{k, 9, {}}; push_u32(e.val, 5); push_u64(e.val, arr.size());
        for (int32_t v : arr) push_i32(e.val, v);
        kvs.push_back(std::move(e));
    }
    void add_tensor_f32(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        Tens t{name, std::move(dims), GGML_F32, {}};
        t.data.resize(vals.size() * 4);
        std::memcpy(t.data.data(), vals.data(), vals.size() * 4);
        tens.push_back(std::move(t));
    }
    void add_tensor_quant(const std::string& name, std::vector<uint64_t> dims, uint32_t qtype, const std::vector<float>& vals) {
        int K = (int)dims[0];
        int N = 1;
        for (size_t i = 1; i < dims.size(); ++i) N *= (int)dims[i];
        Tens t{name, std::move(dims), qtype, {}};
        quant_mat(vals.data(), N, K, qtype, t.data);
        tens.push_back(std::move(t));
    }

    bool write(const std::string& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        push_u32(hdr, 3);
        push_u64(hdr, (uint64_t)tens.size());
        push_u64(hdr, (uint64_t)kvs.size());
        for (const auto& kv : kvs) {
            push_str(hdr, kv.key);
            push_u32(hdr, kv.type);
            hdr.insert(hdr.end(), kv.val.begin(), kv.val.end());
        }
        uint64_t off = 0;
        for (const auto& t : tens) {
            push_str(hdr, t.name);
            push_u32(hdr, (uint32_t)t.dims.size());
            for (uint64_t d : t.dims) push_u64(hdr, d);
            push_u32(hdr, t.type);
            push_u64(hdr, off);
            off = ((off + (uint64_t)t.data.size() + 31ULL) / 32ULL) * 32ULL;
        }
        while ((hdr.size() % 32) != 0) hdr.push_back(0);
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize)hdr.size());
        for (const auto& t : tens) {
            ofs.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize)t.data.size());
            size_t pad = (((t.data.size() + 31) / 32) * 32) - t.data.size();
            for (size_t p = 0; p < pad; ++p) ofs.put(0);
        }
        return (bool)ofs;
    }
};

static std::string write_synthetic_qwen35_gguf(const std::string& path, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.08f);
    auto rv = [&](size_t n) { std::vector<float> v(n); for (float& x : v) x = dist(rng); return v; };
    auto ov = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    const int H = 256, nH = 4, nKV = 2, hd = 64, E = 8, TK = 2, I = 256, SI = 256;
    const int nk = 2, nv = 4, kd = 32, vd = 32, ck = 4;
    const int lin_c = 2 * nk * kd + nv * vd;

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
    const int V = (int)vocab.size();

    MiniGgufWriter w;
    w.add_str("general.architecture", "qwen35moe");
    w.add_str("general.name", "Synthetic-Qwen35-Slots");
    w.add_u32("qwen35moe.block_count", 2);
    w.add_u32("qwen35moe.embedding_length", H);
    w.add_u32("qwen35moe.attention.head_count", nH);
    w.add_u32("qwen35moe.attention.head_count_kv", nKV);
    w.add_u32("qwen35moe.attention.key_length", hd);
    w.add_u32("qwen35moe.attention.value_length", hd);
    w.add_u32("qwen35moe.rope.dimension_count", 32);
    w.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_f32("qwen35moe.rope.freq_base", 1000000.0f);
    w.add_u32("qwen35moe.expert_count", E);
    w.add_u32("qwen35moe.expert_used_count", TK);
    w.add_u32("qwen35moe.expert_feed_forward_length", I);
    w.add_u32("qwen35moe.expert_shared_feed_forward_length", SI);
    w.add_u32("qwen35moe.full_attention_interval", 2);
    w.add_u32("qwen35moe.ssm.conv_kernel", ck);
    w.add_u32("qwen35moe.ssm.state_size", kd);
    w.add_u32("qwen35moe.ssm.group_count", nk);
    w.add_u32("qwen35moe.ssm.time_step_rank", nv);
    w.add_u32("qwen35moe.ssm.inner_size", nv * vd);
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_str_arr("tokenizer.ggml.tokens", vocab);
    w.add_u32("tokenizer.ggml.eos_token_id", 257);

    w.add_tensor_quant("token_embd.weight", {(uint64_t)H, (uint64_t)V}, GGML_Q8_0, rv(H * V));
    w.add_tensor_f32("output_norm.weight", {(uint64_t)H}, ov(H));
    w.add_tensor_quant("output.weight", {(uint64_t)H, (uint64_t)V}, GGML_Q6_K, rv(H * V));

    // Layer 0: DeltaNet + MoE
    w.add_tensor_f32("blk.0.attn_norm.weight", {(uint64_t)H}, ov(H));
    w.add_tensor_f32("blk.0.post_attention_norm.weight", {(uint64_t)H}, ov(H));
    w.add_tensor_quant("blk.0.attn_qkv.weight", {(uint64_t)H, (uint64_t)lin_c}, GGML_Q8_0, rv(H * lin_c));
    w.add_tensor_quant("blk.0.attn_gate.weight", {(uint64_t)H, (uint64_t)(nv * vd)}, GGML_Q8_0, rv(H * nv * vd));
    w.add_tensor_f32("blk.0.ssm_alpha.weight", {(uint64_t)H, (uint64_t)nv}, rv(H * nv));
    w.add_tensor_f32("blk.0.ssm_beta.weight",  {(uint64_t)H, (uint64_t)nv}, rv(H * nv));
    w.add_tensor_quant("blk.0.ssm_out.weight", {(uint64_t)(nv * vd), (uint64_t)H}, GGML_Q8_0, rv(nv * vd * H));
    w.add_tensor_f32("blk.0.ssm_conv1d.weight", {(uint64_t)ck, (uint64_t)lin_c}, rv(ck * lin_c));
    w.add_tensor_f32("blk.0.ssm_a", {(uint64_t)nv}, std::vector<float>(nv, -0.05f));
    w.add_tensor_f32("blk.0.ssm_dt.bias", {(uint64_t)nv}, std::vector<float>(nv, -1.0f));
    w.add_tensor_f32("blk.0.ssm_norm.weight", {(uint64_t)vd}, ov(vd));

    // Layer 1: Full GQA + Q-gate + MoE
    w.add_tensor_f32("blk.1.attn_norm.weight", {(uint64_t)H}, ov(H));
    w.add_tensor_f32("blk.1.post_attention_norm.weight", {(uint64_t)H}, ov(H));
    w.add_tensor_quant("blk.1.attn_q.weight", {(uint64_t)H, (uint64_t)(nH * hd * 2)}, GGML_Q8_0, rv(H * nH * hd * 2));
    w.add_tensor_quant("blk.1.attn_k.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rv(H * nKV * hd));
    w.add_tensor_quant("blk.1.attn_v.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rv(H * nKV * hd));
    w.add_tensor_quant("blk.1.attn_output.weight", {(uint64_t)(nH * hd), (uint64_t)H}, GGML_Q8_0, rv(nH * hd * H));
    w.add_tensor_f32("blk.1.attn_q_norm.weight", {(uint64_t)hd}, ov(hd));
    w.add_tensor_f32("blk.1.attn_k_norm.weight", {(uint64_t)hd}, ov(hd));

    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        w.add_tensor_f32(p + "ffn_gate_inp.weight", {(uint64_t)H, (uint64_t)E}, rv(H * E));
        w.add_tensor_f32(p + "ffn_gate_inp_shexp.weight", {(uint64_t)H}, rv(H));
        w.add_tensor_quant(p + "ffn_gate_shexp.weight", {(uint64_t)H, (uint64_t)SI}, GGML_Q8_0, rv(H * SI));
        w.add_tensor_quant(p + "ffn_up_shexp.weight",   {(uint64_t)H, (uint64_t)SI}, GGML_Q8_0, rv(H * SI));
        w.add_tensor_quant(p + "ffn_down_shexp.weight", {(uint64_t)SI, (uint64_t)H}, GGML_Q8_0, rv(SI * H));
        w.add_tensor_quant(p + "ffn_gate_exps.weight",  {(uint64_t)H, (uint64_t)I, (uint64_t)E}, GGML_Q4_K, rv(E * I * H));
        w.add_tensor_quant(p + "ffn_up_exps.weight",    {(uint64_t)H, (uint64_t)I, (uint64_t)E}, GGML_Q4_K, rv(E * I * H));
        w.add_tensor_quant(p + "ffn_down_exps.weight",  {(uint64_t)I, (uint64_t)H, (uint64_t)E}, GGML_Q5_K, rv(E * H * I));
    }

    CHECK(w.write(path), "Failed writing synthetic Qwen3.5 GGUF");
    return path;
}

static std::string write_synthetic_gemma4_gguf(const std::string& path, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.08f);
    auto rv = [&](size_t n) { std::vector<float> v(n); for (float& x : v) x = dist(rng); return v; };
    auto ov = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    const int H = 256, nH = 4, nKV = 2, hd_swa = 32, hd_full = 64;
    const int E = 8, TK = 2, I = 256, SI = 256;
    const float SOFTCAP = 30.0f;

    // SentencePiece-style ASCII char vocab so arbitrary test strings encode cleanly
    std::vector<std::string> vocab;
    vocab.push_back("<unk>");        // 0
    vocab.push_back("<eos>");        // 1 (EOS)
    vocab.push_back("<bos>");        // 2 (BOS)
    vocab.push_back("\xE2\x96\x81"); // 3 (metaspace)
    for (int c = 33; c <= 126; ++c) vocab.push_back(std::string(1, (char)c));
    vocab.push_back("\n");
    const int V = (int)vocab.size();

    MiniGgufWriter w;
    w.add_str("general.architecture", "gemma4");
    w.add_str("general.name", "Synthetic-Gemma4-Slots");
    w.add_u32("gemma4.block_count", 2);
    w.add_u32("gemma4.embedding_length", H);
    w.add_u32("gemma4.attention.head_count", nH);
    w.add_u32("gemma4.attention.head_count_kv", nKV);
    w.add_u32("gemma4.attention.key_length", hd_full);
    w.add_u32("gemma4.attention.value_length", hd_full);
    w.add_u32("gemma4.attention.key_length_swa", hd_swa);
    w.add_u32("gemma4.attention.value_length_swa", hd_swa);
    w.add_u32("gemma4.attention.sliding_window", 4);
    w.add_i32_arr("gemma4.attention.sliding_window_pattern", {1, 0}); // L0=SWA, L1=Global
    w.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_f32("gemma4.rope.freq_base", 1000000.0f);
    w.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
    w.add_f32("gemma4.final_logit_softcapping", SOFTCAP);
    w.add_u32("gemma4.expert_count", E);
    w.add_u32("gemma4.expert_used_count", TK);
    w.add_u32("gemma4.expert_feed_forward_length", I);
    w.add_u32("gemma4.feed_forward_length", SI);
    w.add_str("tokenizer.ggml.model", "spm");
    w.add_str_arr("tokenizer.ggml.tokens", vocab);
    w.add_u32("tokenizer.ggml.bos_token_id", 2);
    w.add_u32("tokenizer.ggml.eos_token_id", 1);

    w.add_tensor_quant("token_embd.weight", {(uint64_t)H, (uint64_t)V}, GGML_Q8_0, rv(H * V));
    w.add_tensor_f32("output_norm.weight", {(uint64_t)H}, ov(H));

    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        int hd = (il == 0) ? hd_swa : hd_full;
        w.add_tensor_f32(p + "attn_norm.weight", {(uint64_t)H}, ov(H));
        w.add_tensor_f32(p + "post_attention_norm.weight", {(uint64_t)H}, ov(H));
        w.add_tensor_quant(p + "attn_q.weight", {(uint64_t)H, (uint64_t)(nH * hd)}, GGML_Q8_0, rv(H * nH * hd));
        w.add_tensor_quant(p + "attn_k.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rv(H * nKV * hd));
        if (il == 0) {
            w.add_tensor_quant(p + "attn_v.weight", {(uint64_t)H, (uint64_t)(nKV * hd)}, GGML_Q8_0, rv(H * nKV * hd));
        } // il == 1 tests Gemma 4 k_eq_v!
        w.add_tensor_quant(p + "attn_output.weight", {(uint64_t)(nH * hd), (uint64_t)H}, GGML_Q8_0, rv(nH * hd * H));
        w.add_tensor_f32(p + "attn_q_norm.weight", {(uint64_t)hd}, ov(hd));
        w.add_tensor_f32(p + "attn_k_norm.weight", {(uint64_t)hd}, ov(hd));
        if (il == 1) {
            std::vector<float> rf(hd / 2, 1e9f);
            for (int d = 0; d < 8; ++d) rf[d] = 1.0f;
            w.add_tensor_f32(p + "rope_freqs.weight", {(uint64_t)(hd / 2)}, rf);
        }
        w.add_tensor_f32(p + "layer_output_scale.weight", {1}, {0.95f});
        w.add_tensor_f32(p + "ffn_norm.weight", {(uint64_t)H}, ov(H));
        w.add_tensor_quant(p + "ffn_gate.weight", {(uint64_t)H, (uint64_t)SI}, GGML_Q8_0, rv(H * SI));
        w.add_tensor_quant(p + "ffn_up.weight",   {(uint64_t)H, (uint64_t)SI}, GGML_Q8_0, rv(H * SI));
        w.add_tensor_quant(p + "ffn_down.weight", {(uint64_t)SI, (uint64_t)H}, GGML_Q8_0, rv(SI * H));
        w.add_tensor_f32(p + "post_ffw_norm_1.weight", {(uint64_t)H}, ov(H));
        w.add_tensor_f32(p + "pre_ffw_norm_2.weight",  {(uint64_t)H}, ov(H));
        w.add_tensor_f32(p + "post_ffw_norm_2.weight", {(uint64_t)H}, ov(H));
        w.add_tensor_f32(p + "post_ffw_norm.weight",   {(uint64_t)H}, ov(H));
        w.add_tensor_f32(p + "ffn_gate_inp.weight", {(uint64_t)H, (uint64_t)E}, rv(H * E));
        w.add_tensor_f32(p + "ffn_gate_inp.scale",  {(uint64_t)H}, ov(H));
        w.add_tensor_f32(p + "ffn_down_exps.scale", {(uint64_t)E}, std::vector<float>(E, 1.1f));
        w.add_tensor_quant(p + "ffn_gate_up_exps.weight", {(uint64_t)H, (uint64_t)(I * 2), (uint64_t)E}, GGML_Q4_K, rv(E * 2 * I * H));
        w.add_tensor_quant(p + "ffn_down_exps.weight",    {(uint64_t)I, (uint64_t)H, (uint64_t)E}, GGML_Q4_0, rv(E * H * I));
    }

    CHECK(w.write(path), "Failed writing synthetic Gemma 4 GGUF");
    return path;
}

// ============================================================================
// TEST 1: Lazy Slot Allocation (0 MB Extra RAM for Solo User!)
// ============================================================================
static void test_lazy_slot_allocation(const std::string& qwen_path) {
    std::printf("[TEST 1] Lazy slot allocation (solo=1 slot, concurrent grows 2->4, reset frees >0)...\n");
    CpuMoeEngine eng;
    CHECK(eng.load(qwen_path, 4, 256), "Failed loading Qwen3.5");

    CpuSlotPool pool;
    pool.init(eng, 4);
    CHECK(pool.max_slots() == 4, "max_slots should be 4");
    CHECK(pool.allocated_slots() == 1, "Only slot 0 should be allocated initially (got %d)", pool.allocated_slots());
    CHECK(!pool.slot(1).allocated && !pool.slot(2).allocated && !pool.slot(3).allocated,
          "Slots 1..3 must be unallocated initially");

    // 3 sequential solo conversations must reuse Slot 0 without allocating Slots 1..3!
    for (int i = 0; i < 3; ++i) {
        int s = pool.acquire_slot("unrelated prompt #" + std::to_string(i));
        CHECK(s == 0, "Solo sequential request should reuse slot 0 (got %d)", s);
        CHECK(pool.allocated_slots() == 1, "Solo sequential must stay at 1 allocated slot");
        pool.release_slot(s);
    }

    // 4 concurrent acquisitions grow lazily 1 -> 2 -> 3 -> 4
    int s0 = pool.acquire_slot("user A");
    int s1 = pool.acquire_slot("user B");
    CHECK(pool.allocated_slots() == 2, "2 concurrent users -> 2 allocated slots (got %d)", pool.allocated_slots());
    int s2 = pool.acquire_slot("user C");
    int s3 = pool.acquire_slot("user D");
    CHECK(pool.allocated_slots() == 4, "4 concurrent users -> 4 allocated slots (got %d)", pool.allocated_slots());
    CHECK(s0 != s1 && s1 != s2 && s2 != s3 && s0 != s3, "Concurrent slot IDs must be distinct");
    CHECK(pool.acquire_slot("user E") == -1, "5th concurrent acquisition should return -1 when full");

    pool.release_slot(s0);
    pool.release_slot(s1);
    pool.release_slot(s2);
    pool.release_slot(s3);
    pool.reset_slots(true);
    CHECK(pool.allocated_slots() == 1, "reset_slots should free slots 1..3 back to 1 allocated slot (got %d)",
          pool.allocated_slots());
    std::printf("  Lazy allocation verified: solo=1, concurrent=4, post-reset=1 (0 MB solo overhead!)\n");
}

// ============================================================================
// TEST 2 & 3: Direct 4-Slot Batched Decode Bit-Exactness (0.000e+00 vs Solo!)
// ============================================================================
static void test_direct_4slot_bit_exact(const std::string& gguf_path, const char* label) {
    std::printf("[TEST %s] Direct 4-slot batched decode vs solo (staggered positions, 12 decode steps)...\n", label);

    // 4 completely distinct prompts of different lengths (staggered positions!)
    const std::vector<std::vector<int32_t>> prompts = {
        { 5, 12, 23, 34, 45 },
        { 7, 19, 31, 43, 55, 67, 79, 83, 11, 29, 37 },
        { 9, 27, 41 },
        { 14, 28, 42, 56, 70, 84, 21, 35 }
    };
    const int DECODE_STEPS = 12;

    // 1. Solo Ground Truth (run each sequence completely solo on a clean engine)
    CpuMoeEngine eng;
    CHECK(eng.load(gguf_path, 4, 256), "Failed loading %s", label);
    const int V = eng.vocab_size();

    std::vector<std::vector<int32_t>> gt_tokens(4);
    std::vector<std::vector<std::vector<float>>> gt_logits(4);

    for (int u = 0; u < 4; ++u) {
        eng.reset_state();
        std::vector<float> lg((size_t)V, 0.0f);
        eng.forward_batch_logits(prompts[u].data(), 0, (int)prompts[u].size(), lg.data(), true);
        int32_t tok = SpeculativeDecoder::argmax(lg.data(), V);
        gt_tokens[u].push_back(tok);
        int pos = (int)prompts[u].size();
        for (int st = 0; st < DECODE_STEPS; ++st) {
            eng.forward_batch_logits(&tok, pos, 1, lg.data(), true);
            gt_logits[u].push_back(lg);
            tok = SpeculativeDecoder::argmax(lg.data(), V);
            gt_tokens[u].push_back(tok);
            ++pos;
        }
    }

    // 2. Simultaneous 4-Slot Batched Decode via CpuSlotPool
    CpuSlotPool pool;
    pool.init(eng, 4);

    int sids[4];
    CpuSlotState* ptrs[4];
    int32_t cur_toks[4];
    int cur_pos[4];
    std::vector<std::vector<int32_t>> bat_tokens(4);

    for (int u = 0; u < 4; ++u) {
        sids[u] = pool.acquire_slot("seq-" + std::to_string(u));
        CHECK(sids[u] >= 0, "Failed acquiring slot %d", u);
        ptrs[u] = &pool.slot(sids[u]);
        std::vector<float> lg((size_t)V, 0.0f);
        {
            ScopedSlotAttach guard(eng, *ptrs[u]);
            eng.forward_batch_logits(prompts[u].data(), 0, (int)prompts[u].size(), lg.data(), true);
        }
        cur_toks[u] = SpeculativeDecoder::argmax(lg.data(), V);
        cur_pos[u]  = (int)prompts[u].size();
        bat_tokens[u].push_back(cur_toks[u]);
    }

    float max_logit_diff = 0.0f;
    std::vector<float> flat_lg((size_t)4 * (size_t)V, 0.0f);
    for (int st = 0; st < DECODE_STEPS; ++st) {
        CHECK(pool.forward_multi_slot_step(ptrs, cur_toks, cur_pos, 4, flat_lg.data()),
              "forward_multi_slot_step failed at step %d", st);
        for (int u = 0; u < 4; ++u) {
            const float* row = flat_lg.data() + (size_t)u * (size_t)V;
            for (int v = 0; v < V; ++v) {
                CHECK(std::isfinite(row[v]), "Non-finite logit on %s slot %d step %d", label, u, st);
                max_logit_diff = std::max(max_logit_diff, std::fabs(row[v] - gt_logits[u][(size_t)st][(size_t)v]));
            }
            cur_toks[u] = SpeculativeDecoder::argmax(row, V);
            cur_pos[u] += 1;
            bat_tokens[u].push_back(cur_toks[u]);
        }
    }

    for (int u = 0; u < 4; ++u) {
        CHECK(bat_tokens[u] == gt_tokens[u], "%s slot %d tokens diverged from solo!", label, u);
        pool.release_slot(sids[u]);
    }
    std::printf("  %s 4-slot batched vs solo: max|logit_diff| = %.3e | all 4 token streams = BIT-EXACT!\n",
                label, max_logit_diff);
    CHECK(max_logit_diff == 0.0f, "%s 4-slot max logit diff %.6e != 0.0", label, max_logit_diff);
}

// ============================================================================
// TEST 4: Continuous Batching Scheduler — Zero Blocking + Bit-Exact + Prefix Reuse
// ============================================================================
static void test_scheduler_zero_blocking_and_exactness(const std::string& gguf_path, const char* label) {
    std::printf("[TEST %s SCHEDULER] 4-user concurrency: zero-blocking late arrival + bit-exact + prefix reuse...\n", label);

    CpuMoeEngine eng;
    CHECK(eng.load(gguf_path, 4, 512), "Failed loading %s", label);
    bool spec_enabled = true;
    int  draft_k = 4;

    const std::string prompts[4] = {
        "Write a detailed concurrent Go HTTP server with graceful shutdown and metrics.",
        "Hello!",
        "Explain binary search briefly.",
        "List three primary colors."
    };
    const int max_toks[4] = { 256, 6, 10, 8 };

    // 1. Record solo reference token sequences (one-by-one)
    std::vector<std::vector<int32_t>> solo_toks(4);
    std::vector<std::string> solo_text(4);
    {
        CpuContinuousBatchScheduler sched;
        sched.start(&eng, nullptr, &spec_enabled, &draft_k, 4);
        for (int u = 0; u < 4; ++u) {
            sched.reset_idle_slots();
            auto r = sched.run_request(prompts[u], max_toks[u], 0.0f, 0.95f, 20, {}, nullptr, &solo_toks[u]);
            solo_text[u] = r.text;
            CHECK(r.generated_tokens > 0 && !r.cancelled, "%s solo ref %d failed", label, u);
        }
        sched.stop();
    }

    // 2. Concurrent execution: pre-spawn Users 1, 2, 3 parked on a condition variable, start User 0
    //    (long 256-token job), release Users 1, 2, 3 immediately when User 0 emits token #2 (zero
    //    sleep/thread-creation latency so even 48+ core AVX-512 CPUs deterministically overlap!),
    //    and prove User 1 ("Hello!") finishes BEFORE User 0!
    CpuContinuousBatchScheduler sched;
    sched.start(&eng, nullptr, &spec_enabled, &draft_k, 4);

    std::atomic<int>  u0_emitted{0};
    std::atomic<int>  u0_at_u1_done{-1};
    std::atomic<bool> u0_started{false};
    std::atomic<int>  late_parked{0};
    std::mutex              gate_mu;
    std::condition_variable gate_cv;

    std::vector<std::vector<int32_t>> conc_toks(4);
    std::vector<GenerationResult> conc_res(4);

    auto wait_for_u0_token2 = [&]() {
        std::unique_lock<std::mutex> lk(gate_mu);
        late_parked.fetch_add(1, std::memory_order_acq_rel);
        gate_cv.wait_for(lk, std::chrono::seconds(5), [&]() {
            return u0_started.load(std::memory_order_acquire);
        });
    };

    std::thread t1([&]() {
        wait_for_u0_token2();
        conc_res[1] = sched.run_request(prompts[1], max_toks[1], 0.0f, 0.95f, 20, {}, nullptr, &conc_toks[1], nullptr, nullptr, "req-u1", 42u, nullptr, "sess-u1");
        u0_at_u1_done.store(u0_emitted.load(std::memory_order_acquire), std::memory_order_release);
    });
    std::thread t2([&]() {
        wait_for_u0_token2();
        conc_res[2] = sched.run_request(prompts[2], max_toks[2], 0.0f, 0.95f, 20, {}, nullptr, &conc_toks[2], nullptr, nullptr, "req-u2", 42u, nullptr, "sess-u2");
    });
    std::thread t3([&]() {
        wait_for_u0_token2();
        conc_res[3] = sched.run_request(prompts[3], max_toks[3], 0.0f, 0.95f, 20, {}, nullptr, &conc_toks[3], nullptr, nullptr, "req-u3", 42u, nullptr, "sess-u3");
    });

    // Wait until all 3 late-arrival threads are live and parked at the gate before launching User 0
    while (late_parked.load(std::memory_order_acquire) < 3) {
        std::this_thread::yield();
    }

    std::thread t0([&]() {
        conc_res[0] = sched.run_request(
            prompts[0], max_toks[0], 0.0f, 0.95f, 20, {},
            [&](const std::string& /*piece*/, int /*tid*/) -> bool {
                int n = u0_emitted.fetch_add(1, std::memory_order_acq_rel) + 1;
                if (n == 2) {
                    {
                        std::lock_guard<std::mutex> lk(gate_mu);
                        u0_started.store(true, std::memory_order_release);
                    }
                    gate_cv.notify_all();
                    // Give late-arrival threads 5ms to enqueue before fast AVX-512 finishes 256 tiny synthetic tokens
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                return true;
            },
            &conc_toks[0], nullptr, nullptr, "req-u0", 42u, nullptr, "sess-u0");
        // Safety wake in case User 0 somehow stopped before token #2
        if (!u0_started.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> lk(gate_mu);
                u0_started.store(true, std::memory_order_release);
            }
            gate_cv.notify_all();
        }
    });

    t0.join();
    t1.join();
    t2.join();
    t3.join();

    CHECK(u0_started.load(), "%s User 0 failed to start streaming", label);
    int u0_prog = u0_at_u1_done.load();
    CHECK(u0_prog > 0 && u0_prog < max_toks[0],
          "%s ZERO-BLOCKING FAILED: User 1 finished only when User 0 was at %d/%d tokens!",
          label, u0_prog, max_toks[0]);

    for (int u = 0; u < 4; ++u) {
        CHECK(!conc_res[u].cancelled, "%s user %d unexpectedly cancelled", label, u);
        CHECK(conc_toks[u] == solo_toks[u], "%s user %d concurrent tokens diverged from solo!", label, u);
        CHECK(conc_res[u].text == solo_text[u], "%s user %d concurrent text diverged from solo!", label, u);
    }
    CHECK(sched.telemetry.slots_active.load() == 0, "%s slots_active should return to 0", label);

    // 3. Multi-turn slot affinity prefix reuse: User 0 extends Turn 1 prompt!
    std::string turn2_prompt = prompts[0] + conc_res[0].text + " Now add unit tests.";
    std::vector<int32_t> t2_cached_toks;
    auto t2_cached = sched.run_request(turn2_prompt, 8, 0.0f, 0.95f, 20, {}, nullptr, &t2_cached_toks, nullptr, nullptr, "", 42u, nullptr, "sess-u0");
    CHECK(t2_cached.cached_prompt_tokens >= conc_res[0].prompt_tokens,
          "%s Turn 2 did NOT hit slot prefix cache (cached=%d < prompt0=%d)",
          label, t2_cached.cached_prompt_tokens, conc_res[0].prompt_tokens);

    sched.reset_idle_slots();
    std::vector<int32_t> t2_fresh_toks;
    auto t2_fresh = sched.run_request(turn2_prompt, 8, 0.0f, 0.95f, 20, {}, nullptr, &t2_fresh_toks);
    CHECK(t2_fresh.cached_prompt_tokens == 0, "%s fresh reset should have 0 cached tokens", label);
    CHECK(t2_cached_toks == t2_fresh_toks, "%s prefix-reused Turn 2 diverged from fresh!", label);

    std::printf("  %s scheduler verified: User 1 done while User 0 at %d/%d toks | 4/4 BIT-EXACT | Turn2 cached=%d/%d toks!\n",
                label, u0_prog, max_toks[0], t2_cached.cached_prompt_tokens, t2_cached.prompt_tokens);
    sched.stop();
}

// ============================================================================
// TEST 5: Targeted Per-Slot Cancellation (Cancel User 2; Users 1, 3, 4 Intact!)
// ============================================================================
static void test_clean_targeted_cancellation(const std::string& qwen_path) {
    std::printf("[TEST 5] Clean targeted cancellation (cancel User 2 mid-stream; Users 1,3,4 100%% bit-exact)...\n");

    CpuMoeEngine eng;
    CHECK(eng.load(qwen_path, 4, 512), "Failed loading Qwen3.5");
    bool spec_enabled = true;
    int  draft_k = 4;

    const std::string prompts[4] = {
        "Alpha stream prompt for user one.",
        "Beta stream prompt for user two that will be cancelled.",
        "Gamma stream prompt for user three.",
        "Delta stream prompt for user four."
    };
    const int N_TOKS = 32;

    // Solo ground truths for Users 0, 2, 3
    std::vector<std::vector<int32_t>> gt_toks(4);
    {
        CpuContinuousBatchScheduler sched;
        sched.start(&eng, nullptr, &spec_enabled, &draft_k, 4);
        for (int u = 0; u < 4; ++u) {
            sched.reset_idle_slots();
            auto r = sched.run_request(prompts[u], N_TOKS, 0.0f, 0.95f, 20, {}, nullptr, &gt_toks[u]);
            CHECK(r.generated_tokens == N_TOKS || r.hit_eos, "Solo ref %d failed", u);
        }
        sched.stop();
    }

    // Launch all 4 concurrently, cancel ONLY User 1 ("cancel-me-u1") after 4 tokens!
    CpuContinuousBatchScheduler sched;
    sched.start(&eng, nullptr, &spec_enabled, &draft_k, 4);

    std::vector<std::vector<int32_t>> got_toks(4);
    std::vector<GenerationResult> res(4);
    std::atomic<int> u1_tok_count{0};
    std::atomic<bool> cancel_fired{false};

    std::thread threads[4];
    for (int u = 0; u < 4; ++u) {
        threads[u] = std::thread([&, u]() {
            std::string rid = (u == 1) ? "cancel-me-u1" : ("keep-u" + std::to_string(u));
            res[u] = sched.run_request(
                prompts[u], N_TOKS, 0.0f, 0.95f, 20, {},
                [&, u](const std::string& /*piece*/, int /*tid*/) -> bool {
                    if (u == 1) {
                        int c = u1_tok_count.fetch_add(1, std::memory_order_acq_rel) + 1;
                        if (c >= 4 && !cancel_fired.exchange(true, std::memory_order_acq_rel)) {
                            int n_can = sched.cancel_request("cancel-me-u1");
                            CHECK(n_can == 1, "Expected cancel_request to cancel exactly 1 request, got %d", n_can);
                        }
                    }
                    return true;
                },
                &got_toks[u], nullptr, nullptr, rid);
        });
    }
    for (int u = 0; u < 4; ++u) threads[u].join();

    CHECK(res[1].cancelled, "User 1 should report cancelled=true");
    CHECK(res[1].generated_tokens < N_TOKS, "User 1 should stop early (got %d/%d)", res[1].generated_tokens, N_TOKS);

    for (int u : {0, 2, 3}) {
        CHECK(!res[u].cancelled, "User %d must NOT be cancelled when User 1 cancels!", u);
        CHECK(got_toks[u] == gt_toks[u], "User %d tokens corrupted by User 1 cancellation!", u);
    }
    CHECK(sched.telemetry.slots_active.load() == 0, "slots_active should be 0 after all exit");
    std::printf("  Targeted cancel verified: User 1 stopped at %d/%d toks (cancelled=true) | Users 0,2,3 = 100%% BIT-EXACT!\n",
                res[1].generated_tokens, N_TOKS);
    sched.stop();
}

// ============================================================================
// TEST 6: Principal Review Regressions (P1-8 Slot Isolation, P1-4 Unloaded Spin, P2-11 KV Stats)
// ============================================================================
static void test_slot_isolation_unloaded_reject_and_kv_stats(const std::string& qwen_path) {
    std::printf("[TEST 6] P1-8 anonymous->named slot isolation, P1-4 unloaded model reject, P2-11 slot spec KV stats...\n");

    struct DummySpecState final : public ISpecSlotState {
        bool was_reset = false;
        uint64_t bytes = 4096;
        void reset() override { was_reset = true; bytes = 0; }
        KvTierStats kv_stats() const override {
            KvTierStats s;
            s.actual_bytes = bytes;
            s.fp16_equiv_bytes = bytes * 2;
            return s;
        }
    };

    // 6a. P1-8 + P2-11: Anonymous-to-named slot reuse MUST reset discovered_tokens, synced_tokens, cur_pos & spec_state!
    {
        CpuMoeEngine eng;
        CHECK(eng.load(qwen_path, 2, 256), "Failed loading Qwen3.5 for Test 6a");
        CpuSlotPool pool;
        pool.init(eng, 1);

        // Anonymous request populates Slot 0
        int sid = pool.acquire_slot("Anonymous secret prompt from User A", nullptr, "");
        CHECK(sid == 0, "Expected Slot 0 for anonymous user, got %d", sid);
        auto& sl = pool.slot(0);
        sl.cur_pos = 12;
        sl.synced_tokens = {1, 2, 3, 4, 5};
        sl.synced_prefix_text = "Anonymous secret prompt from User A";
        sl.discovered_tokens = {101, 102, 103, 104};
        auto dummy = std::make_unique<DummySpecState>();
        DummySpecState* dummy_raw = dummy.get();
        sl.spec_state = std::move(dummy);

        // P2-11: Verify CpuSlotPool::kv_stats() includes slot.spec_state->kv_stats()!
        const uint64_t bytes_with_spec = pool.kv_stats().actual_bytes;
        CHECK(bytes_with_spec >= 4096ULL, "P2-11: CpuSlotPool::kv_stats() must include spec_state bytes (got %llu)",
              (unsigned long long)bytes_with_spec);

        pool.release_slot(0);

        // Named session "sess-B" acquires Slot 0 -> MUST NOT inherit User A's state!
        int sid_b = pool.acquire_slot("Hello from Session B", nullptr, "sess-B");
        CHECK(sid_b == 0, "Expected Slot 0 for sess-B, got %d", sid_b);
        CHECK(sl.session_id == "sess-B", "Expected session_id='sess-B'");
        CHECK(sl.cur_pos == 0, "P1-8: cur_pos leaked from anonymous slot (%d != 0)!", sl.cur_pos);
        CHECK(sl.synced_tokens.empty(), "P1-8: synced_tokens leaked from anonymous slot!");
        CHECK(sl.discovered_tokens.empty(), "P1-8: discovered_tokens leaked from anonymous slot!");
        CHECK(dummy_raw->was_reset, "P1-8: spec_state->reset() was NOT called on anonymous->named reuse!");
        pool.release_slot(0);

        // Unrelated anonymous request recycling an anonymous slot must also wipe discovered_tokens
        sl.session_id.clear();
        sl.synced_tokens = {7, 8, 9};
        sl.synced_prefix_text = "Completely unrelated prior anonymous text";
        sl.discovered_tokens = {201, 202, 203};
        int sid_c = pool.acquire_slot("Brand new unrelated anonymous prompt", nullptr, "");
        CHECK(sid_c == 0, "Expected Slot 0 for unrelated anon");
        CHECK(sl.discovered_tokens.empty(), "P1-8: unrelated anonymous recycle leaked discovered_tokens!");
        pool.release_slot(0);
    }

    // 6b. P1-4: Unloaded target engine (e.g., failed /api/switch) must reject queued requests cleanly (0 spin)!
    {
        CpuMoeEngine unloaded_eng; // NOT loaded!
        bool spec_on = true;
        int dk = 4;
        CpuContinuousBatchScheduler sched;
        sched.start(&unloaded_eng, nullptr, &spec_on, &dk, 2);

        const auto t0 = std::chrono::steady_clock::now();
        auto res = sched.run_request("Should fail cleanly", 16, 0.0f, 0.95f, 20, {}, nullptr);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(res.cancelled, "P1-4: Unloaded target must return cancelled=true immediately!");
        CHECK(ms < 1000.0, "P1-4: Unloaded target took %.1f ms (possible spin/hang)!", ms);
        sched.stop();
    }

    std::printf("  P1-8 slot isolation, P1-4 unloaded clean reject, P2-11 spec KV stats: ALL PASS!\n");
}

// ============================================================================
// TEST 7: Multi-Slot Batched Verify (M_b > 1, B=2 & B=3) + Rollback Bit-Exactness
// ============================================================================
static void test_multi_slot_batched_verify_bit_exact(const std::string& gguf_path, const char* label) {
    std::printf("[TEST 7 %s] Multi-slot batched verify (B=2 & B=3, M_b > 1, hidden + taps + rollback) vs solo...\n", label);

    const std::vector<std::vector<int32_t>> prompts = {
        { 5, 12, 23, 34, 45 },
        { 7, 19, 31, 43, 55, 67, 79, 83, 11 },
        { 9, 27, 41, 16 }
    };
    const std::vector<std::vector<int32_t>> round1_toks = {
        { 15, 26, 37 },       // M_0 = 3
        { 22, 33 },           // M_1 = 2
        { 18, 29, 40, 51 }    // M_2 = 4
    };
    // Simulate per-slot partial acceptance & rollback:
    //   slot 0 keeps 2/3, slot 1 keeps 1/2, slot 2 keeps 3/4
    const int keep_r1[3] = { 2, 1, 3 };
    const std::vector<std::vector<int32_t>> round2_toks = {
        { 61, 72 },           // M_0 = 2
        { 44, 55, 66 },       // M_1 = 3
        { 25, 36 }            // M_2 = 2
    };

    CpuMoeEngine eng;
    CHECK(eng.load(gguf_path, 4, 256), "Failed loading %s for Test 7", label);
    const int V = eng.vocab_size();
    const int H = eng.config().n_embd;

    TrunkTapSpec tspec;
    tspec.aux_layer_ids        = { 0, 1 };
    tspec.capture_final_normed = true;
    tspec.capture_final_raw    = true;
    eng.set_aux_hidden_layers(tspec);

    auto run_case = [&](int B) {
        // 1. Solo Ground Truth for each user u in 0..B-1
        std::vector<std::vector<float>> gt_lg_r1(B), gt_hid_r1(B), gt_raw_r1(B), gt_l0_r1(B);
        std::vector<std::vector<float>> gt_lg_r2(B), gt_hid_r2(B);

        for (int u = 0; u < B; ++u) {
            eng.reset_state();
            const int p0 = (int)prompts[u].size();
            eng.forward_batch_logits(prompts[u].data(), 0, p0, nullptr, true);

            const int m1 = (int)round1_toks[u].size();
            gt_lg_r1[u].resize((size_t)m1 * (size_t)V);
            eng.save_state();
            CHECK(eng.forward_batch_logits(round1_toks[u].data(), p0, m1, gt_lg_r1[u].data(), false),
                  "Solo r1 failed on %s u=%d", label, u);
            TrunkTapView tv = eng.aux_hidden_states();
            CHECK(tv.valid_for(m1) && tv.final_normed_ptr && tv.final_raw_ptr && tv.n_layers == 2,
                  "Solo r1 taps invalid");
            gt_hid_r1[u].assign(tv.final_normed_ptr, tv.final_normed_ptr + (size_t)m1 * (size_t)H);
            gt_raw_r1[u].assign(tv.final_raw_ptr,    tv.final_raw_ptr    + (size_t)m1 * (size_t)H);
            gt_l0_r1[u].assign(tv.layer_ptrs[0],     tv.layer_ptrs[0]    + (size_t)m1 * (size_t)H);

            // Roll back to p0 + keep_r1[u] and run round 2
            const int p1 = p0 + keep_r1[u];
            eng.rollback_to(p1);
            const int m2 = (int)round2_toks[u].size();
            gt_lg_r2[u].resize((size_t)m2 * (size_t)V);
            eng.save_state();
            CHECK(eng.forward_batch_logits(round2_toks[u].data(), p1, m2, gt_lg_r2[u].data(), false),
                  "Solo r2 failed on %s u=%d", label, u);
            TrunkTapView tv2 = eng.aux_hidden_states();
            CHECK(tv2.valid_for(m2) && tv2.final_normed_ptr, "Solo r2 taps invalid");
            gt_hid_r2[u].assign(tv2.final_normed_ptr, tv2.final_normed_ptr + (size_t)m2 * (size_t)H);
        }

        // 2. Simultaneous Multi-Slot Batched Verify via CpuSlotPool
        CpuSlotPool pool;
        pool.init(eng, 4);

        int sids[3] = { -1, -1, -1 };
        CpuSlotState* ptrs[3] = {};
        int pos_r1[3] = {}, pos_r2[3] = {};
        int m_r1[3] = {}, m_r2[3] = {};
        const int32_t* tptr_r1[3] = {};
        const int32_t* tptr_r2[3] = {};
        int total_r1 = 0, total_r2 = 0;

        for (int u = 0; u < B; ++u) {
            sids[u] = pool.acquire_slot("verify-" + std::to_string(B) + "-" + std::to_string(u));
            CHECK(sids[u] >= 0, "Failed acquiring slot %d", u);
            ptrs[u] = &pool.slot(sids[u]);
            {
                ScopedSlotAttach guard(eng, *ptrs[u]);
                eng.forward_batch_logits(prompts[u].data(), 0, (int)prompts[u].size(), nullptr, true);
            }
            pos_r1[u]  = (int)prompts[u].size();
            m_r1[u]    = (int)round1_toks[u].size();
            tptr_r1[u] = round1_toks[u].data();
            total_r1  += m_r1[u];
        }

        std::vector<float> flat_lg_r1((size_t)total_r1 * (size_t)V, 0.0f);
        std::vector<float> flat_hid_r1((size_t)total_r1 * (size_t)H, 0.0f);
        CHECK(pool.forward_multi_slot_verify(ptrs, tptr_r1, m_r1, pos_r1, B, flat_lg_r1.data(), flat_hid_r1.data()),
              "forward_multi_slot_verify r1 failed (%s B=%d)", label, B);

        float max_lg_diff = 0.0f, max_hid_diff = 0.0f, max_tap_diff = 0.0f;
        std::vector<const float*> tap_ptrs;
        int off = 0;
        for (int u = 0; u < B; ++u) {
            CHECK(ptrs[u]->cur_pos == pos_r1[u] + m_r1[u], "cur_pos mismatch after r1");
            const float* lg = flat_lg_r1.data() + (size_t)off * (size_t)V;
            for (int i = 0; i < m_r1[u] * V; ++i) {
                max_lg_diff = std::max(max_lg_diff, std::fabs(lg[i] - gt_lg_r1[u][(size_t)i]));
            }
            const float* hd = flat_hid_r1.data() + (size_t)off * (size_t)H;
            for (int i = 0; i < m_r1[u] * H; ++i) {
                max_hid_diff = std::max(max_hid_diff, std::fabs(hd[i] - gt_hid_r1[u][(size_t)i]));
            }
            TrunkTapView sv = eng.aux_hidden_states_slice(off, m_r1[u], pos_r1[u], tap_ptrs);
            CHECK(sv.valid_for(m_r1[u]) && sv.final_normed_ptr && sv.final_raw_ptr && sv.n_layers == 2,
                  "aux_hidden_states_slice invalid for slot %d", u);
            for (int i = 0; i < m_r1[u] * H; ++i) {
                max_tap_diff = std::max(max_tap_diff, std::fabs(sv.final_normed_ptr[i] - gt_hid_r1[u][(size_t)i]));
                max_tap_diff = std::max(max_tap_diff, std::fabs(sv.final_raw_ptr[i]    - gt_raw_r1[u][(size_t)i]));
                max_tap_diff = std::max(max_tap_diff, std::fabs(sv.layer_ptrs[0][i]    - gt_l0_r1[u][(size_t)i]));
            }
            off += m_r1[u];
        }

        // Roll back each slot independently to different accepted lengths & verify round 2!
        for (int u = 0; u < B; ++u) {
            const int new_pos = pos_r1[u] + keep_r1[u];
            pool.rollback_slot(*ptrs[u], new_pos);
            CHECK(ptrs[u]->cur_pos == new_pos, "cur_pos mismatch after rollback");
            pos_r2[u]  = new_pos;
            m_r2[u]    = (int)round2_toks[u].size();
            tptr_r2[u] = round2_toks[u].data();
            total_r2  += m_r2[u];
        }

        std::vector<float> flat_lg_r2((size_t)total_r2 * (size_t)V, 0.0f);
        std::vector<float> flat_hid_r2((size_t)total_r2 * (size_t)H, 0.0f);
        CHECK(pool.forward_multi_slot_verify(ptrs, tptr_r2, m_r2, pos_r2, B, flat_lg_r2.data(), flat_hid_r2.data()),
              "forward_multi_slot_verify r2 failed (%s B=%d)", label, B);

        off = 0;
        for (int u = 0; u < B; ++u) {
            const float* lg = flat_lg_r2.data() + (size_t)off * (size_t)V;
            for (int i = 0; i < m_r2[u] * V; ++i) {
                max_lg_diff = std::max(max_lg_diff, std::fabs(lg[i] - gt_lg_r2[u][(size_t)i]));
            }
            const float* hd = flat_hid_r2.data() + (size_t)off * (size_t)H;
            for (int i = 0; i < m_r2[u] * H; ++i) {
                max_hid_diff = std::max(max_hid_diff, std::fabs(hd[i] - gt_hid_r2[u][(size_t)i]));
            }
            off += m_r2[u];
            pool.release_slot(sids[u]);
        }

        std::printf("  %s B=%d multi-token verify + rollback: max|logit|=%.3e max|hid|=%.3e max|tap|=%.3e\n",
                    label, B, max_lg_diff, max_hid_diff, max_tap_diff);
        CHECK(max_lg_diff  == 0.0f, "%s B=%d logit diff %.6e != 0.0!", label, B, max_lg_diff);
        CHECK(max_hid_diff == 0.0f, "%s B=%d hidden diff %.6e != 0.0!", label, B, max_hid_diff);
        CHECK(max_tap_diff == 0.0f, "%s B=%d tap diff %.6e != 0.0!", label, B, max_tap_diff);
    };

    run_case(2);
    run_case(3);
}

// ============================================================================
// TEST 8: Multi-Slot Batched Speculative Decoding (Stateful Per-Slot Drafter + KV Rollback)
// ============================================================================
static void test_multi_slot_spec_decoding_exact(const std::string& gguf_path, const char* label) {
    std::printf("[TEST 8 %s] Multi-slot batched spec decode (K=1 default & K=2, stateful drafter, KV rollback) vs non-spec...\n", label);

    CpuMoeEngine eng;
    CHECK(eng.load(gguf_path, 4, 512), "Failed loading %s for Test 8", label);

    const std::string prompts[3] = {
        "Alpha prompt for multi-slot speculative decoding user zero.",
        "Beta prompt for multi-slot speculative decoding user one!",
        "Gamma prompt for multi-slot speculative decoding user two?"
    };
    const int N_TOKS = 24;

    // 1. Ground-truth non-spec solo token sequences
    std::vector<std::vector<int32_t>> gt_toks(3);
    std::vector<std::string> gt_text(3);
    {
        bool spec_off = false;
        int dk = 4;
        CpuContinuousBatchScheduler sched;
        sched.start(&eng, nullptr, &spec_off, &dk, 4);
        for (int u = 0; u < 3; ++u) {
            sched.reset_idle_slots();
            auto r = sched.run_request(prompts[u], N_TOKS, 0.0f, 0.95f, 20, {}, nullptr, &gt_toks[u]);
            gt_text[u] = r.text;
            CHECK(r.generated_tokens == N_TOKS || r.hit_eos, "%s non-spec ref %d failed", label, u);
        }
        sched.stop();
    }

    // 2. Stateful per-slot mock neural drafter (implements full ISpecDrafter + ISpecSlotState contract):
    //    - Requires trunk final_normed taps (verifies aux_hidden_states_slice per slot!)
    //    - Checks last_h_pos == req.cur_pos - 1 on every multi-slot draft call!
    //    - Alternates between exact ground-truth draft tokens (tests multi-token acceptance > 1.0)
    //      and deliberately wrong draft tokens (tests partial rejection + KV/DeltaNet rollback)!
    struct MockSlotState final : public ISpecSlotState {
        int last_h_pos = -1;
        int prompt_len = 0;
        int user_idx = -1;
        int draft_calls = 0;
        int sync_calls = 0;
        std::vector<float> last_h;
        void reset() override { last_h_pos = -1; prompt_len = 0; user_idx = -1; last_h.clear(); }
    };

    class MockPerSlotNeuralDrafter final : public ISpecDrafter {
    public:
        const std::vector<std::vector<int32_t>>* gt = nullptr;
        std::vector<std::vector<int32_t>> prompt_toks;
        int vocab_size = 0;
        std::atomic<int> total_drafts{0};
        std::atomic<int> total_syncs{0};
        std::atomic<int> pos_mismatches{0};

        const char* mode_name() const override { return "mock_spec_head"; }
        TrunkTapSpec required_trunk_taps() const override {
            TrunkTapSpec s;
            s.capture_final_normed = true;
            return s;
        }
        bool is_neural_drafter() const override { return true; }
        int max_k_cap() const override { return 4; }
        std::unique_ptr<ISpecSlotState> create_slot_state() const override {
            return std::make_unique<MockSlotState>();
        }
        void prepare_prefill(ISpecSlotState* ss, const TrunkTapView& taps,
                             const int32_t* tokens, int pos0, int n_tokens) override {
            if (!ss || !taps.valid_for(n_tokens) || !taps.final_normed_ptr) return;
            auto* st = static_cast<MockSlotState*>(ss);
            if (pos0 == 0 && tokens && n_tokens > 0) {
                st->user_idx = -1;
                for (int u = 0; u < (int)prompt_toks.size(); ++u) {
                    if (!prompt_toks[u].empty() && prompt_toks[u][0] == tokens[0] &&
                        (n_tokens < 4 || ((int)prompt_toks[u].size() >= 4 && prompt_toks[u][3] == tokens[3]))) {
                        st->user_idx = u;
                        st->prompt_len = (int)prompt_toks[u].size();
                        break;
                    }
                }
            }
            const int H = taps.n_embd;
            st->last_h.assign(taps.final_normed_ptr + (size_t)(n_tokens - 1) * (size_t)H,
                              taps.final_normed_ptr + (size_t)n_tokens * (size_t)H);
            st->last_h_pos = pos0 + n_tokens - 1;
        }
        void sync_verified(ISpecSlotState* ss, const TrunkTapView& taps,
                           int32_t /*anchor_tok*/, int anchor_pos,
                           const int32_t* /*accepted_toks*/, int n_accepted) override {
            if (!ss || !taps.valid_for(taps.n_tokens) || !taps.final_normed_ptr) return;
            auto* st = static_cast<MockSlotState*>(ss);
            if (st->last_h_pos != anchor_pos - 1) {
                pos_mismatches.fetch_add(1, std::memory_order_relaxed);
            }
            const int n_acc = std::clamp(n_accepted, 0, taps.n_tokens - 1);
            const int H = taps.n_embd;
            st->last_h.assign(taps.final_normed_ptr + (size_t)n_acc * (size_t)H,
                              taps.final_normed_ptr + (size_t)(n_acc + 1) * (size_t)H);
            st->last_h_pos = anchor_pos + n_acc;
            st->sync_calls++;
            total_syncs.fetch_add(1, std::memory_order_relaxed);
        }
        bool draft_greedy(ISpecSlotState* ss, const SpecDraftRequest& req, DraftResult& out) override {
            out = DraftResult{};
            if (!ss || req.max_k <= 0 || !gt) return false;
            auto* st = static_cast<MockSlotState*>(ss);
            if (st->last_h_pos != req.cur_pos - 1 || st->last_h.empty()) {
                pos_mismatches.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            const int step = st->draft_calls++;
            total_drafts.fetch_add(1, std::memory_order_relaxed);
            // Determine next token index in gt[user_idx] (cur_pos == prompt_len + gen_so_far - 1 -> next is gen_so_far)
            const int u = st->user_idx;
            const int gen_idx = req.cur_pos - st->prompt_len + 1;
            out.tokens.reserve((size_t)req.max_k);
            for (int j = 0; j < req.max_k; ++j) {
                int32_t tok = 5;
                if (u >= 0 && u < (int)gt->size() && gen_idx + j >= 0 && gen_idx + j < (int)(*gt)[u].size()) {
                    tok = (*gt)[u][(size_t)(gen_idx + j)];
                    // On every 3rd step, deliberately corrupt the last drafted token to exercise partial rollback!
                    if ((step % 3) == 2 && j == req.max_k - 1) {
                        tok = (tok + 7) % std::max(10, vocab_size);
                        if (tok == (*gt)[u][(size_t)(gen_idx + j)]) tok = (tok + 1) % std::max(10, vocab_size);
                    }
                }
                out.tokens.push_back(tok);
            }
            out.from_external = true;
            return !out.tokens.empty();
        }
        bool draft_stochastic(ISpecSlotState* ss, const SpecDraftRequest& req,
                              float, float, int, std::mt19937_64&, DraftResult& out) override {
            return draft_greedy(ss, req, out);
        }
        void reset() override {}
    };

    MockPerSlotNeuralDrafter drafter;
    drafter.gt = &gt_toks;
    drafter.vocab_size = eng.vocab_size();
    for (int u = 0; u < 3; ++u) {
        drafter.prompt_toks.push_back(eng.tokenizer().encode(prompts[u], eng.tokenizer().should_add_bos()));
    }
    eng.set_aux_hidden_layers(drafter.required_trunk_taps());

    auto run_concurrent_spec = [&](int B, int multi_k_override, const char* tag) {
        drafter.total_drafts.store(0);
        drafter.total_syncs.store(0);
        drafter.pos_mismatches.store(0);

        bool spec_on = true;
        int dk = 4;
        CpuContinuousBatchScheduler sched;
        sched.set_multi_spec_k(multi_k_override);
        sched.start(&eng, &drafter, &spec_on, &dk, 4);

        std::vector<std::vector<int32_t>> got_toks(B);
        std::vector<GenerationResult> res(B);
        std::vector<std::thread> threads;
        for (int u = 0; u < B; ++u) {
            threads.emplace_back([&, u]() {
                res[u] = sched.run_request(
                    prompts[u], N_TOKS, 0.0f, 0.95f, 20, {}, nullptr, &got_toks[u],
                    nullptr, nullptr, "mspec-" + std::to_string(u), 42u, nullptr,
                    "sess-mspec-" + std::to_string(u));
            });
        }
        for (auto& th : threads) th.join();

        if (multi_k_override != 0) {
            CHECK(drafter.pos_mismatches.load() == 0,
                  "%s (%s): drafter last_h_pos mismatched cur_pos-1 (%d times)!",
                  label, tag, drafter.pos_mismatches.load());
        }

        double min_avg_tps = 999.0;
        for (int u = 0; u < B; ++u) {
            CHECK(!res[u].cancelled, "%s (%s) user %d cancelled", label, tag, u);
            CHECK(got_toks[u] == gt_toks[u], "%s (%s) user %d tokens diverged from non-spec!", label, tag, u);
            CHECK(res[u].text == gt_text[u], "%s (%s) user %d text diverged from non-spec!", label, tag, u);
            if (multi_k_override != 0) {
                CHECK(res[u].spec_stats.total_drafted > 0,
                      "%s (%s) user %d never drafted in multi-slot mode!", label, tag, u);
                CHECK(res[u].spec_stats.avg_tokens_per_step > 1.2,
                      "%s (%s) user %d avg_tok/step=%.2f <= 1.2!", label, tag, u,
                      res[u].spec_stats.avg_tokens_per_step);
                min_avg_tps = std::min(min_avg_tps, res[u].spec_stats.avg_tokens_per_step);
            }
        }
        std::printf("  %s (%s, B=%d): drafts=%d syncs=%d pos_err=%d min_tok/step=%.2f | %d/%d BIT-EXACT!\n",
                    label, tag, B, drafter.total_drafts.load(), drafter.total_syncs.load(),
                    drafter.pos_mismatches.load(), (multi_k_override == 0 ? 1.0 : min_avg_tps), B, B);
        sched.stop();
    };

    run_concurrent_spec(2, -1, "auto K=2");
    run_concurrent_spec(2,  1, "override K=1");
    run_concurrent_spec(3, -1, "auto K=2");
    run_concurrent_spec(2,  0, "disabled K=0");
}

// ============================================================================
// TEST 9: UniversalSpecHeadDrafter Batched draft_greedy_batch + sync_verified_batch
//         0-ULP Bit-Exact Parity vs Serial (B=3, K=2, 5 Rounds + Shortlist + E2E)
// ============================================================================
static std::string write_synthetic_omtp_for_qwen35(const std::string& path, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.18f, 0.18f);
    std::uniform_real_distribution<float> ndist(0.85f, 1.15f);
    auto rv = [&](size_t n) { std::vector<float> v(n); for (float& x : v) x = dist(rng); return v; };
    auto nv = [&](size_t n) { std::vector<float> v(n); for (float& x : v) x = ndist(rng); return v; };
    auto pack_q8 = [&](const std::vector<float>& f, int rows, int K) {
        const size_t rb = quant_row_bytes(GGML_Q8_0, K);
        std::vector<uint8_t> buf((size_t)rows * rb, 0);
        for (int r = 0; r < rows; ++r) {
            q_q8_0(f.data() + (size_t)r * (size_t)K, K, buf.data() + (size_t)r * rb);
        }
        return buf;
    };

    const int H = 256, nH = 4, nKV = 2, hd = 64, n_rot = 32;
    const int E = 8, TK = 2, I = 256, SI = 256, V = 261;
    const int q_dim  = nH * hd * 2; // HAS_Q_GATE
    const int kv_dim = nKV * hd;
    const int a_dim  = nH * hd;

    OmtpFileWriter w;
    w.header.flags = OMTP_FLAG_IS_MOE |
                     OMTP_FLAG_HAS_SHARED_EXPERT |
                     OMTP_FLAG_HAS_Q_GATE |
                     OMTP_FLAG_HAS_QK_NORM |
                     OMTP_FLAG_HIDDEN_IS_NORMED |
                     OMTP_FLAG_NORM_TOPK_PROB |
                     OMTP_FLAG_HAS_MTP_FINAL_NORM;
    w.header.n_embd = H;
    w.header.n_head = nH;
    w.header.n_head_kv = nKV;
    w.header.head_dim = hd;
    w.header.n_rot = n_rot;
    w.header.rope_theta = 1000000.0f;
    w.header.rms_eps = 1e-6f;
    w.header.n_expert = E;
    w.header.n_expert_used = TK;
    w.header.n_ff_exp = I;
    w.header.n_ff_shared = SI;
    w.header.n_vocab = V;
    w.header.routed_scaling_factor = 1.0f;
    w.header.n_mtp_layers = 1;

    w.add_tensor_f32("mtp.enorm.weight",          {(uint64_t)H}, nv(H));
    w.add_tensor_f32("mtp.hnorm.weight",          {(uint64_t)H}, nv(H));
    auto eh_q8 = pack_q8(rv((size_t)H * (size_t)(2 * H)), H, 2 * H);
    w.add_tensor("mtp.eh_proj.weight", GGML_Q8_0, {(uint64_t)(2 * H), (uint64_t)H}, eh_q8.data(), eh_q8.size());

    w.add_tensor_f32("mtp.attn_norm.weight",           {(uint64_t)H}, nv(H));
    w.add_tensor_f32("mtp.post_attention_norm.weight", {(uint64_t)H}, nv(H));
    auto wq_q8 = pack_q8(rv((size_t)q_dim * (size_t)H), q_dim, H);
    auto wk_q8 = pack_q8(rv((size_t)kv_dim * (size_t)H), kv_dim, H);
    auto wv_q8 = pack_q8(rv((size_t)kv_dim * (size_t)H), kv_dim, H);
    auto wo_q8 = pack_q8(rv((size_t)H * (size_t)a_dim), H, a_dim);
    w.add_tensor("mtp.attn_q.weight", GGML_Q8_0, {(uint64_t)H, (uint64_t)q_dim}, wq_q8.data(), wq_q8.size());
    w.add_tensor("mtp.attn_k.weight", GGML_Q8_0, {(uint64_t)H, (uint64_t)kv_dim}, wk_q8.data(), wk_q8.size());
    w.add_tensor("mtp.attn_v.weight", GGML_Q8_0, {(uint64_t)H, (uint64_t)kv_dim}, wv_q8.data(), wv_q8.size());
    w.add_tensor("mtp.attn_output.weight", GGML_Q8_0, {(uint64_t)a_dim, (uint64_t)H}, wo_q8.data(), wo_q8.size());
    w.add_tensor_f32("mtp.attn_q_norm.weight", {(uint64_t)hd}, nv(hd));
    w.add_tensor_f32("mtp.attn_k_norm.weight", {(uint64_t)hd}, nv(hd));

    auto rtr_f = rv((size_t)E * (size_t)H);
    w.add_tensor_f32("mtp.ffn_gate_inp.weight", {(uint64_t)H, (uint64_t)E}, rtr_f);
    auto eg_q8 = pack_q8(rv((size_t)E * (size_t)I * (size_t)H), E * I, H);
    auto eu_q8 = pack_q8(rv((size_t)E * (size_t)I * (size_t)H), E * I, H);
    auto ed_q8 = pack_q8(rv((size_t)E * (size_t)H * (size_t)I), E * H, I);
    w.add_tensor("mtp.ffn_gate_exps.weight", GGML_Q8_0, {(uint64_t)H, (uint64_t)I, (uint64_t)E}, eg_q8.data(), eg_q8.size());
    w.add_tensor("mtp.ffn_up_exps.weight",   GGML_Q8_0, {(uint64_t)H, (uint64_t)I, (uint64_t)E}, eu_q8.data(), eu_q8.size());
    w.add_tensor("mtp.ffn_down_exps.weight", GGML_Q8_0, {(uint64_t)I, (uint64_t)H, (uint64_t)E}, ed_q8.data(), ed_q8.size());

    auto sg_q8 = pack_q8(rv((size_t)SI * (size_t)H), SI, H);
    auto su_q8 = pack_q8(rv((size_t)SI * (size_t)H), SI, H);
    auto sd_q8 = pack_q8(rv((size_t)H * (size_t)SI), H, SI);
    w.add_tensor("mtp.ffn_gate_shexp.weight", GGML_Q8_0, {(uint64_t)H, (uint64_t)SI}, sg_q8.data(), sg_q8.size());
    w.add_tensor("mtp.ffn_up_shexp.weight",   GGML_Q8_0, {(uint64_t)H, (uint64_t)SI}, su_q8.data(), su_q8.size());
    w.add_tensor("mtp.ffn_down_shexp.weight", GGML_Q8_0, {(uint64_t)SI, (uint64_t)H}, sd_q8.data(), sd_q8.size());
    w.add_tensor_f32("mtp.ffn_gate_inp_shexp.weight", {(uint64_t)H}, rv(H));
    w.add_tensor_f32("mtp.norm.weight", {(uint64_t)H}, nv(H));

    CHECK(w.write(path), "Failed writing synthetic .omtp to %s", path.c_str());
    return path;
}

static void test_spec_head_batched_parity(const std::string& qwen_path) {
    std::printf("[TEST 9] UniversalSpecHeadDrafter draft_greedy_batch + sync_verified_batch (B=3, K=2, 5 rounds) parity vs serial...\n");

    const std::string omtp_path = write_synthetic_omtp_for_qwen35("/tmp/test_cpu_slots_mtp.omtp", 2026099);

    CpuMoeEngine eng;
    CHECK(eng.load(qwen_path, 4, 512), "Failed loading Qwen3.5 trunk for Test 9");

    UniversalSpecHeadDrafter drafter;
    CHECK(drafter.load(omtp_path, 512, 4), "Failed loading synthetic .omtp for Test 9");
    if (!drafter.is_loaded()) { std::remove(omtp_path.c_str()); return; }
    eng.set_aux_hidden_layers(drafter.required_trunk_taps());

    const int B = 3;
    const int K = 2;
    const int ROUNDS = 5;
    const int H = eng.config().n_embd;
    const int V = eng.vocab_size();

    auto run_parity_suite = [&](const ActiveVocabShortlist* sl, const char* tag) {
        drafter.bind_trunk(&eng, sl, sl != nullptr, 4);
        drafter.reset();

        const std::vector<std::vector<int32_t>> prompts = {
            { 10, 21, 32, 43, 54, 65 },
            { 12, 23, 34, 45 },
            { 15, 26, 37, 48, 59, 70, 81, 92 }
        };
        const int acc_schedule[ROUNDS][B] = {
            { 2, 0, 1 },
            { 1, 2, 0 },
            { 0, 1, 2 },
            { 2, 2, 1 },
            { 1, 0, 2 }
        };

        std::unique_ptr<ISpecSlotState> ser_states[B];
        std::unique_ptr<ISpecSlotState> bat_states[B];
        int cur_pos[B] = {};
        int32_t anchor[B] = {};

        // Prefill identical initial states for both serial and batched slot sets
        std::vector<float> pf_logits((size_t)V);
        for (int b = 0; b < B; ++b) {
            ser_states[b] = drafter.create_slot_state();
            bat_states[b] = drafter.create_slot_state();

            eng.reset_state();
            const int plen = (int)prompts[b].size();
            CHECK(eng.forward_batch_logits(prompts[b].data(), 0, plen, pf_logits.data(), true),
                  "Test 9 (%s) prefill failed for slot %d", tag, b);
            TrunkTapView ptv = eng.aux_hidden_states();
            CHECK(ptv.valid_for(plen), "Test 9 (%s) prefill taps invalid", tag);

            drafter.prepare_prefill(ser_states[b].get(), ptv, prompts[b].data(), 0, plen);
            drafter.prepare_prefill(bat_states[b].get(), ptv, prompts[b].data(), 0, plen);
            cur_pos[b] = plen;
            anchor[b]  = SpeculativeDecoder::argmax(pf_logits.data(), V);
        }

        // Deterministic synthetic trunk verify taps per round (independent of trunk rollback)
        std::mt19937 tap_rng(sl ? 99911u : 77711u);
        std::normal_distribution<float> hdist(0.0f, 0.25f);

        float max_last_h_diff = 0.0f;
        float max_kv_probe_diff = 0.0f;
        int total_drafted_toks = 0;

        for (int rd = 0; rd < ROUNDS; ++rd) {
            SpecDraftRequest reqs[B];
            ISpecSlotState* bat_ptrs[B];
            DraftResult ser_outs[B];
            DraftResult bat_outs[B];

            for (int b = 0; b < B; ++b) {
                reqs[b].anchor_token = anchor[b];
                reqs[b].cur_pos      = cur_pos[b];
                reqs[b].max_k        = K;
                reqs[b].base_k       = K;
                reqs[b].min_k        = K;
                reqs[b].conf_stop    = 0.0f;
                reqs[b].dynamic_k    = false;
                bat_ptrs[b]          = bat_states[b].get();
            }

            // 1. Serial draft_greedy vs Batched draft_greedy_batch
            for (int b = 0; b < B; ++b) {
                CHECK(drafter.draft_greedy(ser_states[b].get(), reqs[b], ser_outs[b]),
                      "Test 9 (%s) serial draft failed rd=%d b=%d", tag, rd, b);
            }
            drafter.draft_greedy_batch(bat_ptrs, reqs, B, bat_outs);

            for (int b = 0; b < B; ++b) {
                CHECK(bat_outs[b].from_external == ser_outs[b].from_external,
                      "Test 9 (%s) rd=%d b=%d from_external mismatch", tag, rd, b);
                CHECK(bat_outs[b].tokens == ser_outs[b].tokens,
                      "Test 9 (%s) rd=%d b=%d drafted tokens mismatch! (bat_sz=%zu ser_sz=%zu)",
                      tag, rd, b, bat_outs[b].tokens.size(), ser_outs[b].tokens.size());
                const bool stopped_eos = !bat_outs[b].tokens.empty() && eng.is_eos(bat_outs[b].tokens.back());
                CHECK((int)bat_outs[b].tokens.size() == K || stopped_eos,
                      "Test 9 (%s) rd=%d b=%d expected K=%d tokens (or EOS early stop), got %zu",
                      tag, rd, b, K, bat_outs[b].tokens.size());
                total_drafted_toks += (int)bat_outs[b].tokens.size();

                // Verify KV rollback on exit left cur_pos/cur_len identical
                const auto* s_st = static_cast<const SpecHeadSlotState*>(ser_states[b].get());
                const auto* b_st = static_cast<const SpecHeadSlotState*>(bat_states[b].get());
                CHECK(b_st->kv_state.cur_pos == s_st->kv_state.cur_pos,
                      "Test 9 (%s) rd=%d b=%d post-draft kv cur_pos mismatch (%d != %d)",
                      tag, rd, b, b_st->kv_state.cur_pos, s_st->kv_state.cur_pos);
                CHECK(b_st->kv_state.kv_cache.cur_len() == s_st->kv_state.kv_cache.cur_len(),
                      "Test 9 (%s) rd=%d b=%d post-draft kv cur_len mismatch", tag, rd, b);
            }

            // 2. Build verified trunk taps for [anchor, draft_0 .. draft_{K-1}] and run serial vs batched sync_verified
            std::vector<float> tap_bufs[B];
            TrunkTapView sync_taps[B];
            const int32_t* acc_ptrs[B];
            int n_acc_arr[B];

            for (int b = 0; b < B; ++b) {
                const int mb = 1 + (int)ser_outs[b].tokens.size();
                tap_bufs[b].resize((size_t)mb * (size_t)H);
                for (float& v : tap_bufs[b]) v = hdist(tap_rng);
                sync_taps[b].n_tokens         = mb;
                sync_taps[b].n_embd           = H;
                sync_taps[b].pos0             = cur_pos[b];
                sync_taps[b].final_normed_ptr = tap_bufs[b].data();
                acc_ptrs[b]                   = ser_outs[b].tokens.data();
                n_acc_arr[b]                  = std::min(acc_schedule[rd][b], (int)ser_outs[b].tokens.size());
            }

            for (int b = 0; b < B; ++b) {
                drafter.sync_verified(ser_states[b].get(), sync_taps[b], anchor[b], cur_pos[b],
                                      acc_ptrs[b], n_acc_arr[b]);
            }
            drafter.sync_verified_batch(bat_ptrs, sync_taps, anchor, cur_pos, acc_ptrs, n_acc_arr, B);

            // 3. Verify 0.000e+00 last_h parity + exact KV metadata parity + KV-backed forward_step hidden parity!
            const TrunkDraftViews tv = TrunkDraftViews::from_engine(eng, sl);
            for (int b = 0; b < B; ++b) {
                auto* s_st = static_cast<SpecHeadSlotState*>(ser_states[b].get());
                auto* b_st = static_cast<SpecHeadSlotState*>(bat_states[b].get());
                CHECK(b_st->last_h_pos == s_st->last_h_pos,
                      "Test 9 (%s) rd=%d b=%d last_h_pos mismatch (%d != %d)",
                      tag, rd, b, b_st->last_h_pos, s_st->last_h_pos);
                CHECK(b_st->last_h.size() == s_st->last_h.size() && (int)b_st->last_h.size() == H,
                      "Test 9 (%s) rd=%d b=%d last_h size mismatch", tag, rd, b);
                for (int i = 0; i < H; ++i) {
                    max_last_h_diff = std::max(max_last_h_diff, std::fabs(b_st->last_h[(size_t)i] - s_st->last_h[(size_t)i]));
                }
                CHECK(b_st->kv_state.cur_pos == s_st->kv_state.cur_pos &&
                      b_st->kv_state.kv_base_pos == s_st->kv_state.kv_base_pos &&
                      b_st->kv_state.kv_cache.cur_len() == s_st->kv_state.kv_cache.cur_len(),
                      "Test 9 (%s) rd=%d b=%d KV metadata mismatch after sync_verified_batch!", tag, rd, b);

                // Probe both slots' synced KV caches with an identical forward_step (rolled back afterward!)
                const int probe_pos = s_st->last_h_pos;
                const int32_t probe_tok = (anchor[b] + 13 + rd * 7 + b * 3) % V;
                std::vector<float> h_ser((size_t)H), h_bat((size_t)H);
                int32_t p_ser = -1, p_bat = -1;
                {
                    drafter.swap_state(s_st->kv_state);
                    p_ser = drafter.forward_step(s_st->last_h.data(), probe_tok, probe_pos, tv, h_ser.data());
                    drafter.rollback_to(probe_pos);
                    drafter.swap_state(s_st->kv_state);
                }
                {
                    drafter.swap_state(b_st->kv_state);
                    p_bat = drafter.forward_step(b_st->last_h.data(), probe_tok, probe_pos, tv, h_bat.data());
                    drafter.rollback_to(probe_pos);
                    drafter.swap_state(b_st->kv_state);
                }
                CHECK(p_bat == p_ser && p_ser >= 0,
                      "Test 9 (%s) rd=%d b=%d KV-probe token mismatch (%d != %d)", tag, rd, b, p_bat, p_ser);
                for (int i = 0; i < H; ++i) {
                    max_kv_probe_diff = std::max(max_kv_probe_diff, std::fabs(h_bat[(size_t)i] - h_ser[(size_t)i]));
                }

                // Advance position & next anchor token for next round
                cur_pos[b] = cur_pos[b] + 1 + n_acc_arr[b];
                anchor[b]  = probe_tok;
            }
        }

        std::printf("  [%s] B=%d K=%d %d rounds (%d drafted toks): max|last_h|=%.3e max|kv_probe_h|=%.3e | 100%% BIT-EXACT!\n",
                    tag, B, K, ROUNDS, total_drafted_toks, max_last_h_diff, max_kv_probe_diff);
        CHECK(max_last_h_diff == 0.0f, "Test 9 (%s): max|last_h| diff %.6e != 0.0!", tag, max_last_h_diff);
        CHECK(max_kv_probe_diff == 0.0f, "Test 9 (%s): max|kv_probe_h| diff %.6e != 0.0!", tag, max_kv_probe_diff);
    };

    // 9a. Full shared LM head parity
    run_parity_suite(nullptr, "full-vocab");

    // 9b. ActiveVocabShortlist parity (mix of contiguous & non-contiguous token IDs)
    ActiveVocabShortlist sl;
    sl.vocab_size = V;
    for (int id = 0; id < 40; ++id) sl.active_ids.push_back(id);
    for (int id = 60; id < 120; id += 3) sl.active_ids.push_back(id);
    for (int id = 150; id < 180; ++id) sl.active_ids.push_back(id);
    sl.base_ids = sl.active_ids;
    run_parity_suite(&sl, "shortlist");

    // 9c. End-to-end CpuContinuousBatchScheduler with real UniversalSpecHeadDrafter (B=3, auto K=2) vs non-spec!
    {
        drafter.bind_trunk(&eng, nullptr, false, 4);
        drafter.reset();

        const std::string prompts[3] = {
            "Alpha batched spec head user zero prompt.",
            "Beta batched spec head user one prompt!",
            "Gamma batched spec head user two prompt?"
        };
        const int N_TOKS = 18;
        std::vector<std::vector<int32_t>> gt_toks(3);
        {
            bool spec_off = false;
            int dk = 4;
            CpuContinuousBatchScheduler sched;
            sched.start(&eng, nullptr, &spec_off, &dk, 4);
            for (int u = 0; u < 3; ++u) {
                sched.reset_idle_slots();
                auto r = sched.run_request(prompts[u], N_TOKS, 0.0f, 0.95f, 20, {}, nullptr, &gt_toks[u]);
                CHECK(r.generated_tokens == N_TOKS || r.hit_eos, "Test 9c non-spec ref %d failed", u);
            }
            sched.stop();
        }
        {
            bool spec_on = true;
            int dk = 4;
            CpuContinuousBatchScheduler sched;
            sched.start(&eng, &drafter, &spec_on, &dk, 4);
            std::vector<std::vector<int32_t>> got_toks(3);
            std::vector<GenerationResult> res(3);
            std::thread ths[3];
            for (int u = 0; u < 3; ++u) {
                ths[u] = std::thread([&, u]() {
                    res[u] = sched.run_request(
                        prompts[u], N_TOKS, 0.0f, 0.95f, 20, {}, nullptr, &got_toks[u],
                        nullptr, nullptr, "t9-u" + std::to_string(u), 42u, nullptr,
                        "sess-t9-" + std::to_string(u));
                });
            }
            for (int u = 0; u < 3; ++u) ths[u].join();
            for (int u = 0; u < 3; ++u) {
                CHECK(!res[u].cancelled, "Test 9c user %d cancelled", u);
                CHECK(got_toks[u] == gt_toks[u], "Test 9c user %d diverged from non-spec!", u);
            }
            sched.stop();
        }
        std::printf("  [E2E scheduler B=3 auto K=2] 3/3 concurrent users with UniversalSpecHeadDrafter = 100%% BIT-EXACT!\n");
    }

    drafter.unload();
    std::remove(omtp_path.c_str());
}

int main() {
    std::printf("=== OROCHI-CPU Multi-Slot Continuous Batching Verification Suite (%s) ===\n", cpu_isa_name());

    std::string qwen_path  = write_synthetic_qwen35_gguf("/tmp/test_cpu_slots_qwen35.gguf", 2026081);
    std::string gemma_path = write_synthetic_gemma4_gguf("/tmp/test_cpu_slots_gemma4.gguf", 2026082);

    test_lazy_slot_allocation(qwen_path);
    test_direct_4slot_bit_exact(qwen_path,  "2 (Qwen3.5MoE)");
    test_direct_4slot_bit_exact(gemma_path, "3 (Gemma4MoE)");
    test_scheduler_zero_blocking_and_exactness(qwen_path,  "4a (Qwen3.5MoE)");
    test_scheduler_zero_blocking_and_exactness(gemma_path, "4b (Gemma4MoE)");
    test_clean_targeted_cancellation(qwen_path);
    test_slot_isolation_unloaded_reject_and_kv_stats(qwen_path);
    test_multi_slot_batched_verify_bit_exact(gemma_path, "Gemma4MoE");
    test_multi_slot_batched_verify_bit_exact(qwen_path,  "Qwen3.5MoE");
    test_multi_slot_spec_decoding_exact(gemma_path, "Gemma4MoE");
    test_multi_slot_spec_decoding_exact(qwen_path,  "Qwen3.5MoE");
    test_spec_head_batched_parity(qwen_path);

    std::remove(qwen_path.c_str());
    std::remove(gemma_path.c_str());

    if (g_failures == 0) {
        std::printf("\n[PASS] ALL MULTI-SLOT CONTINUOUS BATCHING TESTS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] %d multi-slot test assertion(s) failed!\n", g_failures);
    return 1;
}
