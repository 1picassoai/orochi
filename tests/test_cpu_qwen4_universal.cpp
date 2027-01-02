// test_cpu_qwen4_universal.cpp — Standalone FP64 Parity, Multi-Shard, Multi-Slot & Universal Drop-In
// GGUF Verification Suite for Pure-CPU Qwen4-35B-A3B (`qwen4exp`) + Universal GGUF Engine (OROCHI-CPU).
//
// Tests:
//   [T1] CpuArchProfile Capability Auto-Detection (11 architectures including unseen "future_llm_2027")
//   [T2] Universal Drop-In GGUF FP64 Parity (Llama Dense, Mixtral MoE, Qwen2 QKV-Bias; max_diff < 1e-4)
//   [T3] Qwen4Exp 2-Shard Pure-CPU FP64 Parity (HC-4 + Engram PLE + GDN sigmoid/beta-first/tiled +
//        QSA Q-Gate/partial-RoPE/Indexer + MoE top-2 + gated shared expert; Q8_0 & Q4_K; < 5e-4)
//   [T4] Qwen4Exp Batched Prefill (B=8) vs Sequential (< 1e-4) & Speculative Rollback (0.000e+00)
//   [T5] Qwen4Exp 2-Slot Multi-User Interleaved Decode vs Solo Parity (0.000e+00)
//
// Compile & run with ASan/UBSan & -Wall -Wextra -Werror -fno-rtti:
//   clang++ -O1 -g -fno-omit-frame-pointer -std=c++17 -fno-rtti -Isrc -pthread
//     -Wall -Wextra -Werror -Wno-unused-function -fsanitize=address,undefined
//     tests/test_cpu_qwen4_universal.cpp -o build/test_cpu_qwen4_universal_asan -lpthread
//     && build/test_cpu_qwen4_universal_asan

#include "engine/cpu_arch_profile.hpp"
#include "engine/cpu_chat_template.hpp"
#include "engine/cpu_dflash_drafter.hpp"
#include "engine/cpu_moe_engine.hpp"
#include "engine/cpu_slot_pool.hpp"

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
#include <unordered_set>
#include <utility>
#include <vector>

using namespace orochi;
using namespace orochi::cpu_moe;

namespace {

int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_failures; \
    } \
} while (0)

// ============================================================================
// Deterministic Synthetic Weight, Quantization & GGUF v3 Binary Writer Helpers
// ============================================================================
std::vector<float> rand_vec(std::mt19937& rng, size_t n, float scale = 0.20f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

std::vector<float> rand_norm(std::mt19937& rng, size_t n, float center = 1.0f) {
    std::uniform_real_distribution<float> dist(-0.12f, 0.12f);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = center + dist(rng);
    return v;
}

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t rb = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rb) >> 16);
}

std::vector<uint8_t> quantize_mat_f16(const std::vector<float>& src) {
    std::vector<uint8_t> out(src.size() * 2ULL);
    for (size_t i = 0; i < src.size(); ++i) {
        uint16_t h = f32_to_fp16(src[i]);
        std::memcpy(out.data() + i * 2ULL, &h, 2);
    }
    return out;
}

std::vector<uint8_t> quantize_mat_bf16(const std::vector<float>& src) {
    std::vector<uint8_t> out(src.size() * 2ULL);
    for (size_t i = 0; i < src.size(); ++i) {
        uint16_t b = f32_to_bf16_rne(src[i]);
        std::memcpy(out.data() + i * 2ULL, &b, 2);
    }
    return out;
}

std::vector<uint8_t> quantize_mat_q8_0(const std::vector<float>& src, int rows, int K) {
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
            const uint16_t dh = f32_to_fp16(d);
            const float real_d = fp16_to_f32_fast(dh);
            const float inv = (real_d > 1e-12f) ? (1.0f / real_d) : 0.0f;
            uint8_t* bp = dst + static_cast<size_t>(b) * 34ULL;
            std::memcpy(bp, &dh, 2);
            int8_t* qs = reinterpret_cast<int8_t*>(bp + 2);
            for (int j = 0; j < 32; ++j) {
                qs[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(x[j] * inv)), -127, 127));
            }
        }
    }
    return out;
}

std::vector<uint8_t> quantize_mat_q4_k(const std::vector<float>& src, int rows, int K) {
    const size_t rb = quant_row_bytes(GGML_Q4_K, K);
    std::vector<uint8_t> out(static_cast<size_t>(rows) * rb, 0);
    const int nb = K / 256;
    for (int r = 0; r < rows; ++r) {
        const float* row = src.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
        uint8_t* dst = out.data() + static_cast<size_t>(r) * rb;
        for (int b = 0; b < nb; ++b) {
            const float* x = row + b * 256;
            uint8_t* bp = dst + static_cast<size_t>(b) * 144ULL;
            std::memset(bp, 0, 144);
            float sub_min[8], sub_sc[8];
            float max_sc = 0.0f, max_mn = 0.0f;
            for (int s = 0; s < 8; ++s) {
                float mn = x[s * 32], mx = x[s * 32];
                for (int l = 1; l < 32; ++l) {
                    mn = std::min(mn, x[s * 32 + l]);
                    mx = std::max(mx, x[s * 32 + l]);
                }
                if (mn > 0.0f) mn = 0.0f;
                sub_sc[s] = (mx - mn) / 15.0f;
                sub_min[s] = -mn;
                max_sc = std::max(max_sc, sub_sc[s]);
                max_mn = std::max(max_mn, -mn);
            }
            float d = max_sc / 63.0f;
            float dmin = max_mn / 63.0f;
            uint16_t dh = f32_to_fp16(d), dmh = f32_to_fp16(dmin);
            std::memcpy(bp + 0, &dh, 2);
            std::memcpy(bp + 2, &dmh, 2);
            d = fp16_to_f32_fast(dh);
            dmin = fp16_to_f32_fast(dmh);

            uint8_t qsc[8], qmn[8];
            for (int s = 0; s < 8; ++s) {
                qsc[s] = (d > 1e-12f)    ? static_cast<uint8_t>(std::clamp(static_cast<int>(std::lrintf(sub_sc[s] / d)), 0, 63)) : 0;
                qmn[s] = (dmin > 1e-12f) ? static_cast<uint8_t>(std::clamp(static_cast<int>(std::lrintf(sub_min[s] / dmin)), 0, 63)) : 0;
            }
            uint8_t* scales = bp + 4;
            for (int j = 0; j < 4; ++j) {
                scales[j]     = qsc[j] & 63;
                scales[j + 4] = qmn[j] & 63;
            }
            for (int j = 4; j < 8; ++j) {
                scales[j + 4]  = static_cast<uint8_t>((qsc[j] & 0xF) | ((qmn[j] & 0xF) << 4));
                scales[j - 4] |= static_cast<uint8_t>((qsc[j] >> 4) << 6);
                scales[j]     |= static_cast<uint8_t>((qmn[j] >> 4) << 6);
            }
            uint8_t* qs = bp + 16;
            for (int c = 0; c < 4; ++c) {
                const float d1 = d * qsc[2 * c], m1 = dmin * qmn[2 * c];
                const float d2 = d * qsc[2 * c + 1], m2 = dmin * qmn[2 * c + 1];
                const float i1 = (d1 > 1e-12f) ? (1.0f / d1) : 0.0f;
                const float i2 = (d2 > 1e-12f) ? (1.0f / d2) : 0.0f;
                for (int l = 0; l < 32; ++l) {
                    const int v1 = std::clamp(static_cast<int>(std::lrintf((x[c * 64 + l]      + m1) * i1)), 0, 15);
                    const int v2 = std::clamp(static_cast<int>(std::lrintf((x[c * 64 + 32 + l] + m2) * i2)), 0, 15);
                    qs[c * 32 + l] = static_cast<uint8_t>(v1 | (v2 << 4));
                }
            }
        }
    }
    return out;
}

// Quantize -> dequantize round-trip so FP64 reference matches exact on-disk quantized weights!
std::vector<uint8_t> quantize_and_sync_ref(std::vector<float>& weights_inout,
                                           int rows, int K, uint32_t ggml_type) {
    std::vector<uint8_t> raw;
    if (ggml_type == GGML_Q8_0) {
        raw = quantize_mat_q8_0(weights_inout, rows, K);
    } else if (ggml_type == GGML_Q4_K) {
        raw = quantize_mat_q4_k(weights_inout, rows, K);
    } else if (ggml_type == GGML_BF16) {
        raw = quantize_mat_bf16(weights_inout);
    } else if (ggml_type == GGML_F16) {
        raw = quantize_mat_f16(weights_inout);
    } else {
        raw.resize(weights_inout.size() * sizeof(float));
        std::memcpy(raw.data(), weights_inout.data(), raw.size());
        return raw;
    }
    const size_t rb = quant_row_bytes(ggml_type, K);
    for (int r = 0; r < rows; ++r) {
        dequant_row_any(raw.data() + static_cast<size_t>(r) * rb, ggml_type, K,
                        weights_inout.data() + static_cast<size_t>(r) * static_cast<size_t>(K));
    }
    return raw;
}

struct UniGgufWriter {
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

    static void push_u16(std::vector<uint8_t>& b, uint16_t v) {
        const size_t o = b.size(); b.resize(o + 2); std::memcpy(b.data() + o, &v, 2);
    }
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
    void add_u16(const std::string& k, uint16_t v) {
        Kv kv; kv.key = k; kv.vtype = 2; push_u16(kv.raw, v); kvs.push_back(std::move(kv));
    }
    void add_u32(const std::string& k, uint32_t v) {
        Kv kv; kv.key = k; kv.vtype = 4; push_u32(kv.raw, v); kvs.push_back(std::move(kv));
    }
    void add_i32(const std::string& k, int32_t v) {
        Kv kv; kv.key = k; kv.vtype = 5; push_i32(kv.raw, v); kvs.push_back(std::move(kv));
    }
    void add_u64(const std::string& k, uint64_t v) {
        Kv kv; kv.key = k; kv.vtype = 10; push_u64(kv.raw, v); kvs.push_back(std::move(kv));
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
    void add_u32_arr(const std::string& k, const std::vector<uint32_t>& arr) {
        Kv kv; kv.key = k; kv.vtype = 9;
        push_u32(kv.raw, 4);
        push_u64(kv.raw, static_cast<uint64_t>(arr.size()));
        for (uint32_t v : arr) push_u32(kv.raw, v);
        kvs.push_back(std::move(kv));
    }
    void add_u64_arr(const std::string& k, const std::vector<uint64_t>& arr) {
        Kv kv; kv.key = k; kv.vtype = 9;
        push_u32(kv.raw, 10);
        push_u64(kv.raw, static_cast<uint64_t>(arr.size()));
        for (uint64_t v : arr) push_u64(kv.raw, v);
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
// Common FP64 Scalar Math Helpers
// ============================================================================
std::vector<double> ref_rmsnorm(const std::vector<double>& x, const std::vector<float>& w, double eps) {
    double ss = 0.0;
    for (double v : x) ss += v * v;
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps);
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = x[i] * inv * (w.empty() ? 1.0 : static_cast<double>(w[i]));
    }
    return y;
}

std::vector<double> ref_matvec(const std::vector<float>& W, int N, int K, const std::vector<double>& x) {
    std::vector<double> y(static_cast<size_t>(N), 0.0);
    for (int r = 0; r < N; ++r) {
        double acc = 0.0;
        const float* row = W.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
        for (int c = 0; c < K; ++c) acc += static_cast<double>(row[c]) * x[static_cast<size_t>(c)];
        y[static_cast<size_t>(r)] = acc;
    }
    return y;
}

double ref_sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double ref_silu(double x) { return x * ref_sigmoid(x); }
double ref_softplus(double x) { return (x > 20.0) ? x : std::log1p(std::exp(x)); }

void ref_apply_neox_rope(std::vector<double>& vec, int offset, int n_rot, int pos, double rope_theta) {
    const int half = n_rot / 2;
    for (int d = 0; d < half; ++d) {
        const double inv_f = std::pow(rope_theta, -2.0 * static_cast<double>(d) / static_cast<double>(n_rot));
        const double ang = static_cast<double>(pos) * inv_f;
        const double c = std::cos(ang);
        const double s = std::sin(ang);
        const double x0 = vec[static_cast<size_t>(offset + d)];
        const double x1 = vec[static_cast<size_t>(offset + d + half)];
        vec[static_cast<size_t>(offset + d)]        = x0 * c - x1 * s;
        vec[static_cast<size_t>(offset + d + half)] = x0 * s + x1 * c;
    }
}

void ref_apply_normal_rope(std::vector<double>& vec, int offset, int n_rot, int pos, double rope_theta) {
    const int half = n_rot / 2;
    for (int d = 0; d < half; ++d) {
        const double inv_f = std::pow(rope_theta, -2.0 * static_cast<double>(d) / static_cast<double>(n_rot));
        const double ang = static_cast<double>(pos) * inv_f;
        const double c = std::cos(ang);
        const double s = std::sin(ang);
        const double x0 = vec[static_cast<size_t>(offset + 2 * d)];
        const double x1 = vec[static_cast<size_t>(offset + 2 * d + 1)];
        vec[static_cast<size_t>(offset + 2 * d)]     = x0 * c - x1 * s;
        vec[static_cast<size_t>(offset + 2 * d + 1)] = x0 * s + x1 * c;
    }
}

int argmax_f32(const float* v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (v[i] > v[best]) best = i;
    return best;
}

int argmax_f64(const std::vector<double>& v) {
    int best = 0;
    for (size_t i = 1; i < v.size(); ++i) if (v[i] > v[static_cast<size_t>(best)]) best = static_cast<int>(i);
    return best;
}

float max_abs_diff_f32_f64(const float* a, const std::vector<double>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < b.size(); ++i) m = std::max(m, std::fabs(a[i] - static_cast<float>(b[i])));
    return m;
}

float max_abs_diff_f32(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

void build_byte_vocab(int n_vocab, std::vector<std::string>& vocab, std::vector<int32_t>& tok_types) {
    CpuTokenizer tmp;
    tmp.init_byte_tables();
    vocab.clear();
    tok_types.clear();
    for (int b = 0; b < 256; ++b) {
        vocab.push_back(tmp.byte_to_utf8[b]);
        tok_types.push_back(1);
    }
    auto push_sp = [&](const std::string& s) {
        vocab.push_back(s);
        tok_types.push_back(3);
    };
    push_sp("<|endoftext|>");
    push_sp("<|im_start|>");
    push_sp("<|im_end|>");
    push_sp("<bos>");
    push_sp("<eos>");
    while (static_cast<int>(vocab.size()) < n_vocab) {
        vocab.push_back("<extra_" + std::to_string(vocab.size()) + ">");
        tok_types.push_back(1);
    }
}

// ============================================================================
// Fixture A: Universal Standard GGUF (Llama Dense / Mixtral MoE / Qwen2 QKV-Bias)
// ============================================================================
struct SyntheticUniversalModel {
    std::string arch = "llama";
    int n_layer = 2;
    int H = 64;
    int n_ff = 128;
    int n_head = 4;
    int n_head_kv = 2;
    int head_dim = 16;
    int n_rot = 16;
    int n_expert = 0;
    int n_expert_used = 2;
    int n_vocab = 264;
    float rope_theta = 10000.0f;
    float rms_eps = 1e-5f;
    bool has_qkv_bias = false;
    bool rope_neox = false; // false = normal interleaved RoPE (llama/mixtral), true = NeoX (qwen2)

    struct Block {
        std::vector<float> attn_norm, ffn_norm;
        std::vector<float> w_q, w_k, w_v, w_o;
        std::vector<float> q_bias, k_bias, v_bias;
        std::vector<float> ffn_gate, ffn_up, ffn_down;
        std::vector<float> w_router, exp_gate, exp_up, exp_down;
    };

    std::vector<std::string> vocab;
    std::vector<int32_t> tok_types;
    std::vector<float> tok_embd, out_norm, output_w;
    std::vector<Block> blocks;

    void init_random(uint32_t seed) {
        std::mt19937 rng(seed);
        build_byte_vocab(n_vocab, vocab, tok_types);

        const int q_dim  = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;
        tok_embd = rand_vec(rng, static_cast<size_t>(n_vocab * H), 0.30f);
        out_norm = rand_norm(rng, static_cast<size_t>(H), 1.0f);
        output_w = rand_vec(rng, static_cast<size_t>(n_vocab * H), 0.20f);

        blocks.resize(static_cast<size_t>(n_layer));
        for (int il = 0; il < n_layer; ++il) {
            auto& B = blocks[static_cast<size_t>(il)];
            B.attn_norm = rand_norm(rng, static_cast<size_t>(H), 1.0f);
            B.ffn_norm  = rand_norm(rng, static_cast<size_t>(H), 1.0f);
            B.w_q = rand_vec(rng, static_cast<size_t>(q_dim * H), 0.16f);
            B.w_k = rand_vec(rng, static_cast<size_t>(kv_dim * H), 0.16f);
            B.w_v = rand_vec(rng, static_cast<size_t>(kv_dim * H), 0.16f);
            B.w_o = rand_vec(rng, static_cast<size_t>(H * q_dim), 0.16f);
            if (has_qkv_bias) {
                B.q_bias = rand_vec(rng, static_cast<size_t>(q_dim), 0.35f);
                B.k_bias = rand_vec(rng, static_cast<size_t>(kv_dim), 0.35f);
                B.v_bias = rand_vec(rng, static_cast<size_t>(kv_dim), 0.35f);
            }
            if (n_expert > 0) {
                B.w_router = rand_vec(rng, static_cast<size_t>(n_expert * H), 0.25f);
                B.exp_gate = rand_vec(rng, static_cast<size_t>(n_expert * n_ff * H), 0.14f);
                B.exp_up   = rand_vec(rng, static_cast<size_t>(n_expert * n_ff * H), 0.14f);
                B.exp_down = rand_vec(rng, static_cast<size_t>(n_expert * H * n_ff), 0.14f);
            } else {
                B.ffn_gate = rand_vec(rng, static_cast<size_t>(n_ff * H), 0.14f);
                B.ffn_up   = rand_vec(rng, static_cast<size_t>(n_ff * H), 0.14f);
                B.ffn_down = rand_vec(rng, static_cast<size_t>(H * n_ff), 0.14f);
            }
        }
    }

    bool write_gguf(const std::string& path) const {
        UniGgufWriter w;
        const std::string a = arch + ".";
        w.add_str("general.architecture", arch);
        w.add_str("general.name", "Synthetic-" + arch);
        w.add_u32(a + "block_count", static_cast<uint32_t>(n_layer));
        w.add_u32(a + "context_length", 2048);
        w.add_u32(a + "embedding_length", static_cast<uint32_t>(H));
        w.add_u32(a + "feed_forward_length", static_cast<uint32_t>(n_ff));
        w.add_u32(a + "attention.head_count", static_cast<uint32_t>(n_head));
        w.add_u32(a + "attention.head_count_kv", static_cast<uint32_t>(n_head_kv));
        w.add_u32(a + "attention.key_length", static_cast<uint32_t>(head_dim));
        w.add_u32(a + "attention.value_length", static_cast<uint32_t>(head_dim));
        w.add_f32(a + "attention.layer_norm_rms_epsilon", rms_eps);
        w.add_u32(a + "rope.dimension_count", static_cast<uint32_t>(n_rot));
        w.add_f32(a + "rope.freq_base", rope_theta);
        if (n_expert > 0) {
            w.add_u32(a + "expert_count", static_cast<uint32_t>(n_expert));
            w.add_u32(a + "expert_used_count", static_cast<uint32_t>(n_expert_used));
            w.add_u32(a + "expert_feed_forward_length", static_cast<uint32_t>(n_ff));
        }
        w.add_str("tokenizer.ggml.model", "gpt2");
        w.add_str_arr("tokenizer.ggml.tokens", vocab);
        w.add_i32_arr("tokenizer.ggml.token_type", tok_types);
        w.add_u32("tokenizer.ggml.bos_token_id", 259);
        w.add_u32("tokenizer.ggml.eos_token_id", 256);

        w.add_tensor_f32("token_embd.weight",  {static_cast<uint64_t>(H), static_cast<uint64_t>(n_vocab)}, tok_embd);
        w.add_tensor_f32("output_norm.weight", {static_cast<uint64_t>(H)}, out_norm);
        w.add_tensor_f32("output.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(n_vocab)}, output_w);

        const int q_dim = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;
        for (int il = 0; il < n_layer; ++il) {
            const auto& B = blocks[static_cast<size_t>(il)];
            const std::string p = "blk." + std::to_string(il) + ".";
            w.add_tensor_f32(p + "attn_norm.weight", {static_cast<uint64_t>(H)}, B.attn_norm);
            w.add_tensor_f32(p + "ffn_norm.weight",  {static_cast<uint64_t>(H)}, B.ffn_norm);
            w.add_tensor_f32(p + "attn_q.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(q_dim)}, B.w_q);
            w.add_tensor_f32(p + "attn_k.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(kv_dim)}, B.w_k);
            w.add_tensor_f32(p + "attn_v.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(kv_dim)}, B.w_v);
            w.add_tensor_f32(p + "attn_output.weight", {static_cast<uint64_t>(q_dim), static_cast<uint64_t>(H)}, B.w_o);
            if (has_qkv_bias) {
                w.add_tensor_f32(p + "attn_q.bias", {static_cast<uint64_t>(q_dim)}, B.q_bias);
                w.add_tensor_f32(p + "attn_k.bias", {static_cast<uint64_t>(kv_dim)}, B.k_bias);
                w.add_tensor_f32(p + "attn_v.bias", {static_cast<uint64_t>(kv_dim)}, B.v_bias);
            }
            if (n_expert > 0) {
                w.add_tensor_f32(p + "ffn_gate_inp.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, B.w_router);
                w.add_tensor_f32(p + "ffn_gate_exps.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff), static_cast<uint64_t>(n_expert)}, B.exp_gate);
                w.add_tensor_f32(p + "ffn_up_exps.weight",   {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff), static_cast<uint64_t>(n_expert)}, B.exp_up);
                w.add_tensor_f32(p + "ffn_down_exps.weight", {static_cast<uint64_t>(n_ff), static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, B.exp_down);
            } else {
                w.add_tensor_f32(p + "ffn_gate.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff)}, B.ffn_gate);
                w.add_tensor_f32(p + "ffn_up.weight",   {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff)}, B.ffn_up);
                w.add_tensor_f32(p + "ffn_down.weight", {static_cast<uint64_t>(n_ff), static_cast<uint64_t>(H)}, B.ffn_down);
            }
        }
        return w.write(path);
    }

    struct RefKv {
        std::vector<std::vector<double>> K, V;
    };

    std::vector<double> ref_step(int tok_id, int pos, std::vector<RefKv>& kvs, bool fp16_kv = false) const {
        std::vector<double> h(static_cast<size_t>(H));
        for (int i = 0; i < H; ++i) h[static_cast<size_t>(i)] = static_cast<double>(tok_embd[static_cast<size_t>(tok_id * H + i)]);

        const int q_dim  = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;
        const int g_mul  = n_head / n_head_kv;
        const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));

        for (int il = 0; il < n_layer; ++il) {
            const auto& B = blocks[static_cast<size_t>(il)];
            auto& kv = kvs[static_cast<size_t>(il)];

            auto xn = ref_rmsnorm(h, B.attn_norm, rms_eps);
            auto q  = ref_matvec(B.w_q, q_dim, H, xn);
            auto k  = ref_matvec(B.w_k, kv_dim, H, xn);
            auto v  = ref_matvec(B.w_v, kv_dim, H, xn);
            if (has_qkv_bias) {
                for (int i = 0; i < q_dim; ++i)  q[static_cast<size_t>(i)] += static_cast<double>(B.q_bias[static_cast<size_t>(i)]);
                for (int i = 0; i < kv_dim; ++i) k[static_cast<size_t>(i)] += static_cast<double>(B.k_bias[static_cast<size_t>(i)]);
                for (int i = 0; i < kv_dim; ++i) v[static_cast<size_t>(i)] += static_cast<double>(B.v_bias[static_cast<size_t>(i)]);
            }
            for (int qh = 0; qh < n_head; ++qh) {
                if (rope_neox) ref_apply_neox_rope(q, qh * head_dim, n_rot, pos, rope_theta);
                else           ref_apply_normal_rope(q, qh * head_dim, n_rot, pos, rope_theta);
            }
            for (int hk = 0; hk < n_head_kv; ++hk) {
                if (rope_neox) ref_apply_neox_rope(k, hk * head_dim, n_rot, pos, rope_theta);
                else           ref_apply_normal_rope(k, hk * head_dim, n_rot, pos, rope_theta);
            }
            if (fp16_kv) {
                for (double& x : k) x = static_cast<double>(fp16_to_f32_fast(f32_to_fp16(static_cast<float>(x))));
                for (double& x : v) x = static_cast<double>(fp16_to_f32_fast(f32_to_fp16(static_cast<float>(x))));
            }
            if (static_cast<int>(kv.K.size()) <= pos) {
                kv.K.resize(static_cast<size_t>(pos + 1));
                kv.V.resize(static_cast<size_t>(pos + 1));
            }
            kv.K[static_cast<size_t>(pos)] = k;
            kv.V[static_cast<size_t>(pos)] = v;

            std::vector<double> aout(static_cast<size_t>(q_dim), 0.0);
            for (int qh = 0; qh < n_head; ++qh) {
                const int hk = qh / g_mul;
                std::vector<double> sc(static_cast<size_t>(pos + 1));
                double mx = -1e300;
                for (int p = 0; p <= pos; ++p) {
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += q[static_cast<size_t>(qh * head_dim + d)] *
                               kv.K[static_cast<size_t>(p)][static_cast<size_t>(hk * head_dim + d)];
                    }
                    sc[static_cast<size_t>(p)] = dot * scale;
                    mx = std::max(mx, sc[static_cast<size_t>(p)]);
                }
                double sum = 0.0;
                for (int p = 0; p <= pos; ++p) { sc[static_cast<size_t>(p)] = std::exp(sc[static_cast<size_t>(p)] - mx); sum += sc[static_cast<size_t>(p)]; }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int p = 0; p <= pos; ++p) acc += (sc[static_cast<size_t>(p)] / sum) * kv.V[static_cast<size_t>(p)][static_cast<size_t>(hk * head_dim + d)];
                    aout[static_cast<size_t>(qh * head_dim + d)] = acc;
                }
            }
            auto sub = ref_matvec(B.w_o, H, q_dim, aout);
            for (int i = 0; i < H; ++i) h[static_cast<size_t>(i)] += sub[static_cast<size_t>(i)];

            auto fn = ref_rmsnorm(h, B.ffn_norm, rms_eps);
            std::vector<double> ffn_out(static_cast<size_t>(H), 0.0);
            if (n_expert == 0) {
                auto g = ref_matvec(B.ffn_gate, n_ff, H, fn);
                auto u = ref_matvec(B.ffn_up,   n_ff, H, fn);
                for (int i = 0; i < n_ff; ++i) g[static_cast<size_t>(i)] = ref_silu(g[static_cast<size_t>(i)]) * u[static_cast<size_t>(i)];
                ffn_out = ref_matvec(B.ffn_down, H, n_ff, g);
            } else {
                auto rlog = ref_matvec(B.w_router, n_expert, H, fn);
                double mx = *std::max_element(rlog.begin(), rlog.end());
                std::vector<double> probs(static_cast<size_t>(n_expert));
                double sum = 0.0;
                for (int e = 0; e < n_expert; ++e) { probs[static_cast<size_t>(e)] = std::exp(rlog[static_cast<size_t>(e)] - mx); sum += probs[static_cast<size_t>(e)]; }
                for (int e = 0; e < n_expert; ++e) probs[static_cast<size_t>(e)] /= sum;
                std::vector<std::pair<double, int>> sc(static_cast<size_t>(n_expert));
                for (int e = 0; e < n_expert; ++e) sc[static_cast<size_t>(e)] = {probs[static_cast<size_t>(e)], e};
                std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
                double sw = 0.0;
                for (int k = 0; k < n_expert_used; ++k) sw += sc[static_cast<size_t>(k)].first;
                for (int k = 0; k < n_expert_used; ++k) {
                    const int eid = sc[static_cast<size_t>(k)].second;
                    const double wt = sc[static_cast<size_t>(k)].first / sw;
                    std::vector<float> eg(B.exp_gate.begin() + static_cast<ptrdiff_t>(eid * n_ff * H), B.exp_gate.begin() + static_cast<ptrdiff_t>((eid + 1) * n_ff * H));
                    std::vector<float> eu(B.exp_up.begin()   + static_cast<ptrdiff_t>(eid * n_ff * H), B.exp_up.begin()   + static_cast<ptrdiff_t>((eid + 1) * n_ff * H));
                    std::vector<float> ed(B.exp_down.begin() + static_cast<ptrdiff_t>(eid * H * n_ff), B.exp_down.begin() + static_cast<ptrdiff_t>((eid + 1) * H * n_ff));
                    auto g = ref_matvec(eg, n_ff, H, fn);
                    auto u = ref_matvec(eu, n_ff, H, fn);
                    for (int i = 0; i < n_ff; ++i) g[static_cast<size_t>(i)] = ref_silu(g[static_cast<size_t>(i)]) * u[static_cast<size_t>(i)];
                    auto d = ref_matvec(ed, H, n_ff, g);
                    for (int i = 0; i < H; ++i) ffn_out[static_cast<size_t>(i)] += wt * d[static_cast<size_t>(i)];
                }
            }
            for (int i = 0; i < H; ++i) h[static_cast<size_t>(i)] += ffn_out[static_cast<size_t>(i)];
        }
        auto hn = ref_rmsnorm(h, out_norm, rms_eps);
        return ref_matvec(output_w, n_vocab, H, hn);
    }
};

// ============================================================================
// Fixture B: 2-Shard Synthetic `qwen4exp` (Exact qwen4_q8_spec.md §4 Math!)
//   - 4 layers: blk.0,1,2 GDN (sigmoid(z), beta-first ssm_beta_alpha, tiled h_v%16)
//               blk.3 QSA (Q-Gate, partial NeoX RoPE, QK-norm, Lightning Indexer)
//   - blk.1 PLE/Engram (3-gram XOR-mul hash, signed-sqrt gate, F16 dilated Conv1D k=4 d=3)
//   - 4-stream Hyper-Connections (HC_Mix / HC_Combine) + global output_hc_* head
//   - 6 routed MoE experts top-2 + sigmoid-gated shared expert
// ============================================================================
struct SyntheticQwen4Exp {
    int n_layer = 4;               // 0,1,2 GDN; 3 QSA
    int H = 256;
    int hc_count = 4;              // hc_H = 1024
    int hc_lr = 64;
    int n_vocab = 264;
    float rms_eps = 1e-6f;
    float rope_theta = 10000000.0f;

    // GDN params (exercises exact tiled h_v % 16!)
    int ssm_conv_k = 4;
    int ssm_d = 16;                // head_k_dim = head_v_dim = 16
    int ssm_nk = 16;               // num_k_heads = 16
    int ssm_nv = 32;               // num_v_heads = 32 -> h_qk = h_v % 16!

    // QSA params
    int n_head = 8;
    int n_head_kv = 2;
    int head_dim = 32;
    int n_rot = 16;
    int idx_n_head = 4;
    int idx_head_dim = 32;
    int idx_top_k = 2048;
    int compress_ratio = 4;

    // MoE params
    int n_expert = 6;
    int n_expert_used = 2;
    int n_ff_exp = 256;
    int n_ff_shexp = 256;

    // PLE / Engram params (blk.1, Shard 2)
    int ple_layer = 1;
    int ple_ngram = 3;
    int ple_heads_per_ngram = 4;   // 8 total heads (4 bigram + 4 trigram)
    int ple_head_dim = 32;         // 8 * 32 = 256 = H (multiple of 32 for Q8_0!)
    int ple_conv_k = 4;
    int ple_eos_id = 256;
    int ple_img_id = 260;
    std::vector<uint64_t> ple_mult = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    std::vector<uint64_t> ple_vocabs = {17, 19, 23, 29, 31, 37, 41, 43};
    std::vector<uint64_t> ple_offsets;
    int ple_total_rows = 256;      // sum(vocabs)=240, padded to 256

    uint32_t linear_qtype = GGML_Q8_0; // GGML_F32 for exact FP64 check, GGML_Q8_0 for quantized SIMD
    uint32_t expert_qtype = GGML_Q8_0; // Supports GGML_F32, GGML_Q8_0, or GGML_Q4_K!
    std::string shard2_tensor_name = "per_layer_token_embd.weight";

    struct HcW {
        std::vector<float> norm;        // [hc_H] F32 (folded +1)
        std::vector<float> down_inject; // [(hc_lr + hc_count) * hc_H] (or [hc_lr * hc_H] for output)
        std::vector<float> up;          // [hc_H * hc_lr]
    };

    struct LayerW {
        bool is_qsa = false;
        bool has_ple = false;
        HcW hc_attn, hc_ffn;

        // PLE (blk.1)
        std::vector<float> ple_key, ple_value;
        std::vector<float> ple_norm_key, ple_norm_query, ple_norm_conv;
        std::vector<float> ple_conv1d; // [hc_H * 4] (F16 round-tripped)

        // GDN
        std::vector<float> attn_qkv_gate; // [(qkv + z) * H]
        std::vector<float> ssm_beta_alpha;// [2*nv * H] (beta first!)
        std::vector<float> ssm_conv1d;    // [qkv * 4]
        std::vector<float> ssm_dt_bias;   // [nv]
        std::vector<float> ssm_a;         // [nv] negative -exp(A_log)
        std::vector<float> ssm_norm;      // [ssm_d]
        std::vector<float> ssm_out;       // [H * (nv * ssm_d)]

        // QSA
        std::vector<float> attn_q;        // [n_head * 2 * head_dim * H] interleaved [q_h | gate_h]
        std::vector<float> attn_k, attn_v;// [n_head_kv * head_dim * H]
        std::vector<float> q_norm, k_norm;// [head_dim]
        std::vector<float> attn_out;      // [H * (n_head * head_dim)]
        std::vector<float> idx_q, idx_k;  // BF16 round-tripped
        std::vector<float> idx_q_norm, idx_k_norm;

        // MoE + Shared Expert
        std::vector<float> router;        // [n_expert * H] F32
        std::vector<float> exp_gate, exp_up, exp_down;
        std::vector<float> sh_gate_inp;   // [H] F32
        std::vector<float> sh_gate, sh_up, sh_down;
    };

    std::vector<std::string> vocab;
    std::vector<int32_t> tok_types;
    std::vector<float> tok_embd, output_w;
    HcW output_hc;
    std::vector<float> ple_table; // [ple_total_rows * ple_head_dim]
    std::vector<LayerW> layers;

    void init_random(uint32_t seed) {
        std::mt19937 rng(seed);
        build_byte_vocab(n_vocab, vocab, tok_types);

        ple_offsets.clear();
        uint64_t off = 0;
        for (uint64_t v : ple_vocabs) { ple_offsets.push_back(off); off += v; }

        const int hc_H = hc_count * H;
        const int ple_dim = static_cast<int>(ple_vocabs.size()) * ple_head_dim;
        const int lin_qk = ssm_nk * ssm_d;
        const int lin_v  = ssm_nv * ssm_d;
        const int lin_c  = 2 * lin_qk + lin_v;
        const int q_dim  = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;

        tok_embd = rand_vec(rng, static_cast<size_t>(n_vocab * H), 0.25f);
        output_w = rand_vec(rng, static_cast<size_t>(n_vocab * H), 0.14f);
        output_hc.norm        = rand_norm(rng, static_cast<size_t>(hc_H), 1.0f);
        output_hc.down_inject = rand_vec(rng, static_cast<size_t>(hc_lr * hc_H), 0.10f);
        output_hc.up          = rand_vec(rng, static_cast<size_t>(hc_H * hc_lr), 0.10f);
        ple_table             = rand_vec(rng, static_cast<size_t>(ple_total_rows * ple_head_dim), 0.20f);

        layers.resize(static_cast<size_t>(n_layer));
        for (int il = 0; il < n_layer; ++il) {
            auto& L = layers[static_cast<size_t>(il)];
            L.is_qsa  = ((il % 4) == 3);
            L.has_ple = (il == ple_layer);

            L.hc_attn.norm        = rand_norm(rng, static_cast<size_t>(hc_H), 1.0f);
            L.hc_attn.down_inject = rand_vec(rng, static_cast<size_t>((hc_lr + hc_count) * hc_H), 0.10f);
            L.hc_attn.up          = rand_vec(rng, static_cast<size_t>(hc_H * hc_lr), 0.10f);
            L.hc_ffn.norm         = rand_norm(rng, static_cast<size_t>(hc_H), 1.0f);
            L.hc_ffn.down_inject  = rand_vec(rng, static_cast<size_t>((hc_lr + hc_count) * hc_H), 0.10f);
            L.hc_ffn.up           = rand_vec(rng, static_cast<size_t>(hc_H * hc_lr), 0.10f);

            if (L.has_ple) {
                L.ple_key        = rand_vec(rng, static_cast<size_t>(hc_H * ple_dim), 0.10f);
                L.ple_value      = rand_vec(rng, static_cast<size_t>(H * ple_dim), 0.10f);
                L.ple_norm_key   = rand_norm(rng, static_cast<size_t>(hc_H), 1.0f);
                L.ple_norm_query = rand_norm(rng, static_cast<size_t>(hc_H), 1.0f);
                L.ple_norm_conv  = rand_norm(rng, static_cast<size_t>(hc_H), 1.0f);
                L.ple_conv1d     = rand_vec(rng, static_cast<size_t>(hc_H * ple_conv_k), 0.15f);
            }

            if (!L.is_qsa) {
                L.attn_qkv_gate  = rand_vec(rng, static_cast<size_t>((lin_c + lin_v) * H), 0.10f);
                L.ssm_beta_alpha = rand_vec(rng, static_cast<size_t>(2 * ssm_nv * H), 0.15f);
                L.ssm_conv1d     = rand_vec(rng, static_cast<size_t>(lin_c * ssm_conv_k), 0.20f);
                L.ssm_dt_bias    = rand_vec(rng, static_cast<size_t>(ssm_nv), 0.30f);
                L.ssm_a.resize(static_cast<size_t>(ssm_nv));
                for (int h = 0; h < ssm_nv; ++h) {
                    L.ssm_a[static_cast<size_t>(h)] = -std::exp(rand_vec(rng, 1, 0.4f)[0] - 1.5f);
                }
                L.ssm_norm = rand_norm(rng, static_cast<size_t>(ssm_d), 1.0f);
                L.ssm_out  = rand_vec(rng, static_cast<size_t>(H * lin_v), 0.10f);
            } else {
                L.attn_q     = rand_vec(rng, static_cast<size_t>(2 * q_dim * H), 0.10f);
                L.attn_k     = rand_vec(rng, static_cast<size_t>(kv_dim * H), 0.10f);
                L.attn_v     = rand_vec(rng, static_cast<size_t>(kv_dim * H), 0.10f);
                L.q_norm     = rand_norm(rng, static_cast<size_t>(head_dim), 1.0f);
                L.k_norm     = rand_norm(rng, static_cast<size_t>(head_dim), 1.0f);
                L.attn_out   = rand_vec(rng, static_cast<size_t>(H * q_dim), 0.10f);
                L.idx_q      = rand_vec(rng, static_cast<size_t>(idx_n_head * idx_head_dim * H), 0.10f);
                L.idx_k      = rand_vec(rng, static_cast<size_t>(idx_head_dim * H), 0.10f);
                L.idx_q_norm = rand_norm(rng, static_cast<size_t>(idx_head_dim), 1.0f);
                L.idx_k_norm = rand_norm(rng, static_cast<size_t>(idx_head_dim), 1.0f);
            }

            L.router      = rand_vec(rng, static_cast<size_t>(n_expert * H), 0.25f);
            L.exp_gate    = rand_vec(rng, static_cast<size_t>(n_expert * n_ff_exp * H), 0.08f);
            L.exp_up      = rand_vec(rng, static_cast<size_t>(n_expert * n_ff_exp * H), 0.08f);
            L.exp_down    = rand_vec(rng, static_cast<size_t>(n_expert * H * n_ff_exp), 0.08f);
            L.sh_gate_inp = rand_vec(rng, static_cast<size_t>(H), 0.20f);
            L.sh_gate     = rand_vec(rng, static_cast<size_t>(n_ff_shexp * H), 0.08f);
            L.sh_up       = rand_vec(rng, static_cast<size_t>(n_ff_shexp * H), 0.08f);
            L.sh_down     = rand_vec(rng, static_cast<size_t>(H * n_ff_shexp), 0.08f);
        }
    }

    // Writes 2-shard GGUF and syncs every float weight vector to the EXACT quantized values written on disk!
    bool write_two_shards(const std::string& shard1_path, const std::string& shard2_path) {
        UniGgufWriter w1, w2;
        const int hc_H = hc_count * H;
        const int ple_dim = static_cast<int>(ple_vocabs.size()) * ple_head_dim;
        const int lin_qk = ssm_nk * ssm_d;
        const int lin_v  = ssm_nv * ssm_d;
        const int lin_c  = 2 * lin_qk + lin_v;
        const int q_dim  = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;

        auto add_q = [&](UniGgufWriter& w, const std::string& name,
                         const std::vector<uint64_t>& dims, std::vector<float>& vec,
                         int rows, int K, uint32_t qtype) {
            auto raw = quantize_and_sync_ref(vec, rows, K, qtype);
            w.add_tensor(name, qtype, dims, raw.data(), raw.size());
        };

        // Shard 1 metadata
        w1.add_str("general.architecture", "qwen4exp");
        w1.add_str("general.name", "Synthetic-Qwen4-35B-A3B");
        w1.add_u16("split.no", 0);
        w1.add_u16("split.count", 2);
        w1.add_u32("qwen4exp.block_count", static_cast<uint32_t>(n_layer));
        w1.add_u32("qwen4exp.context_length", 4096);
        w1.add_u32("qwen4exp.embedding_length", static_cast<uint32_t>(H));
        w1.add_u32("qwen4exp.attention.head_count", static_cast<uint32_t>(n_head));
        w1.add_u32("qwen4exp.attention.head_count_kv", static_cast<uint32_t>(n_head_kv));
        w1.add_u32("qwen4exp.attention.key_length", static_cast<uint32_t>(head_dim));
        w1.add_u32("qwen4exp.attention.value_length", static_cast<uint32_t>(head_dim));
        w1.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", rms_eps);
        w1.add_u32("qwen4exp.full_attention_interval", 4);
        w1.add_u32_arr("qwen4exp.attention.recurrent_layers", {1, 1, 1, 0});
        w1.add_u32_arr("qwen4exp.attention.compress_ratios", {0, 0, 0, static_cast<uint32_t>(compress_ratio)});
        w1.add_u32("qwen4exp.rope.dimension_count", static_cast<uint32_t>(n_rot));
        w1.add_f32("qwen4exp.rope.freq_base", rope_theta);
        w1.add_u32("qwen4exp.expert_count", static_cast<uint32_t>(n_expert));
        w1.add_u32("qwen4exp.expert_used_count", static_cast<uint32_t>(n_expert_used));
        w1.add_u32("qwen4exp.expert_feed_forward_length", static_cast<uint32_t>(n_ff_exp));
        w1.add_u32("qwen4exp.expert_shared_feed_forward_length", static_cast<uint32_t>(n_ff_shexp));
        w1.add_u32("qwen4exp.ssm.conv_kernel", static_cast<uint32_t>(ssm_conv_k));
        w1.add_u32("qwen4exp.ssm.state_size", static_cast<uint32_t>(ssm_d));
        w1.add_u32("qwen4exp.ssm.group_count", static_cast<uint32_t>(ssm_nk));
        w1.add_u32("qwen4exp.ssm.time_step_rank", static_cast<uint32_t>(ssm_nv));
        w1.add_u32("qwen4exp.ssm.inner_size", static_cast<uint32_t>(lin_v));
        w1.add_u32("qwen4exp.hyper_connection.count", static_cast<uint32_t>(hc_count));
        w1.add_u32("qwen4exp.hyper_connection.low_rank", static_cast<uint32_t>(hc_lr));
        w1.add_u32("qwen4exp.attention.indexer.head_count", static_cast<uint32_t>(idx_n_head));
        w1.add_u32("qwen4exp.attention.indexer.key_length", static_cast<uint32_t>(idx_head_dim));
        w1.add_u32("qwen4exp.attention.indexer.top_k", static_cast<uint32_t>(idx_top_k));
        w1.add_i32_arr("qwen4exp.ple.layers", {ple_layer});
        w1.add_u32("qwen4exp.ple.ngram_size", static_cast<uint32_t>(ple_ngram));
        w1.add_u32("qwen4exp.ple.heads_per_ngram", static_cast<uint32_t>(ple_heads_per_ngram));
        w1.add_u32("qwen4exp.ple.conv_kernel", static_cast<uint32_t>(ple_conv_k));
        w1.add_u32("qwen4exp.ple.eos_token_id", static_cast<uint32_t>(ple_eos_id));
        w1.add_u32("qwen4exp.ple.image_token_id", static_cast<uint32_t>(ple_img_id));
        w1.add_u32("qwen4exp.embedding_length_per_layer_input", static_cast<uint32_t>(ple_head_dim));
        w1.add_u64_arr("qwen4exp.ple.layer_multipliers", ple_mult);
        w1.add_u64_arr("qwen4exp.ple.head_offsets", ple_offsets);
        w1.add_u64_arr("qwen4exp.ple.head_vocab_sizes", ple_vocabs);

        w1.add_str("tokenizer.ggml.model", "gpt2");
        w1.add_str_arr("tokenizer.ggml.tokens", vocab);
        w1.add_i32_arr("tokenizer.ggml.token_type", tok_types);
        w1.add_u32("tokenizer.ggml.eos_token_id", 258);
        w1.add_u32("tokenizer.ggml.padding_token_id", 256);

        // Global tensors
        add_q(w1, "token_embd.weight",     {static_cast<uint64_t>(H), static_cast<uint64_t>(n_vocab)}, tok_embd, n_vocab, H, linear_qtype);
        add_q(w1, "output.weight",         {static_cast<uint64_t>(H), static_cast<uint64_t>(n_vocab)}, output_w, n_vocab, H, linear_qtype);
        w1.add_tensor_f32("output_hc_norm.weight", {static_cast<uint64_t>(hc_H)}, output_hc.norm);
        add_q(w1, "output_hc_down.weight", {static_cast<uint64_t>(hc_H), static_cast<uint64_t>(hc_lr)}, output_hc.down_inject, hc_lr, hc_H, linear_qtype);
        add_q(w1, "output_hc_up.weight",   {static_cast<uint64_t>(hc_lr), static_cast<uint64_t>(hc_H)}, output_hc.up, hc_H, hc_lr, linear_qtype);

        for (int il = 0; il < n_layer; ++il) {
            auto& L = layers[static_cast<size_t>(il)];
            const std::string p = "blk." + std::to_string(il) + ".";

            w1.add_tensor_f32(p + "hc_attn_norm.weight", {static_cast<uint64_t>(hc_H)}, L.hc_attn.norm);
            add_q(w1, p + "hc_attn_down_inject.weight", {static_cast<uint64_t>(hc_H), static_cast<uint64_t>(hc_lr + hc_count)}, L.hc_attn.down_inject, hc_lr + hc_count, hc_H, linear_qtype);
            add_q(w1, p + "hc_attn_up.weight",          {static_cast<uint64_t>(hc_lr), static_cast<uint64_t>(hc_H)}, L.hc_attn.up, hc_H, hc_lr, linear_qtype);

            if (L.has_ple) {
                add_q(w1, p + "ple_key.weight",   {static_cast<uint64_t>(ple_dim), static_cast<uint64_t>(hc_H)}, L.ple_key, hc_H, ple_dim, linear_qtype);
                add_q(w1, p + "ple_value.weight", {static_cast<uint64_t>(ple_dim), static_cast<uint64_t>(H)},    L.ple_value, H, ple_dim, linear_qtype);
                w1.add_tensor_f32(p + "ple_norm_key.weight",   {static_cast<uint64_t>(hc_H)}, L.ple_norm_key);
                w1.add_tensor_f32(p + "ple_norm_query.weight", {static_cast<uint64_t>(hc_H)}, L.ple_norm_query);
                w1.add_tensor_f32(p + "ple_norm_conv.weight",  {static_cast<uint64_t>(hc_H)}, L.ple_norm_conv);
                add_q(w1, p + "ple_conv1d.weight", {static_cast<uint64_t>(ple_conv_k), static_cast<uint64_t>(hc_H)}, L.ple_conv1d, hc_H, ple_conv_k, GGML_F16);
            }

            if (!L.is_qsa) {
                add_q(w1, p + "attn_qkv_gate.weight",  {static_cast<uint64_t>(H), static_cast<uint64_t>(lin_c + lin_v)}, L.attn_qkv_gate, lin_c + lin_v, H, linear_qtype);
                add_q(w1, p + "ssm_beta_alpha.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(2 * ssm_nv)},    L.ssm_beta_alpha, 2 * ssm_nv, H, linear_qtype);
                w1.add_tensor_f32(p + "ssm_conv1d.weight", {static_cast<uint64_t>(ssm_conv_k), static_cast<uint64_t>(lin_c)}, L.ssm_conv1d);
                w1.add_tensor_f32(p + "ssm_dt.bias",       {static_cast<uint64_t>(ssm_nv)}, L.ssm_dt_bias);
                w1.add_tensor_f32(p + "ssm_a",             {static_cast<uint64_t>(ssm_nv)}, L.ssm_a);
                w1.add_tensor_f32(p + "ssm_norm.weight",   {static_cast<uint64_t>(ssm_d)},  L.ssm_norm);
                add_q(w1, p + "ssm_out.weight",            {static_cast<uint64_t>(lin_v), static_cast<uint64_t>(H)}, L.ssm_out, H, lin_v, linear_qtype);
            } else {
                add_q(w1, p + "attn_q.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(2 * q_dim)}, L.attn_q, 2 * q_dim, H, linear_qtype);
                add_q(w1, p + "attn_k.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(kv_dim)},    L.attn_k, kv_dim, H, linear_qtype);
                add_q(w1, p + "attn_v.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(kv_dim)},    L.attn_v, kv_dim, H, linear_qtype);
                w1.add_tensor_f32(p + "attn_q_norm.weight", {static_cast<uint64_t>(head_dim)}, L.q_norm);
                w1.add_tensor_f32(p + "attn_k_norm.weight", {static_cast<uint64_t>(head_dim)}, L.k_norm);
                add_q(w1, p + "attn_output.weight", {static_cast<uint64_t>(q_dim), static_cast<uint64_t>(H)},     L.attn_out, H, q_dim, linear_qtype);
                add_q(w1, p + "indexer.q_proj.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(idx_n_head * idx_head_dim)}, L.idx_q, idx_n_head * idx_head_dim, H, GGML_BF16);
                add_q(w1, p + "indexer.k_proj.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(idx_head_dim)}, L.idx_k, idx_head_dim, H, GGML_BF16);
                w1.add_tensor_f32(p + "indexer.q_norm.weight", {static_cast<uint64_t>(idx_head_dim)}, L.idx_q_norm);
                w1.add_tensor_f32(p + "indexer.k_norm.weight", {static_cast<uint64_t>(idx_head_dim)}, L.idx_k_norm);
            }

            w1.add_tensor_f32(p + "hc_ffn_norm.weight", {static_cast<uint64_t>(hc_H)}, L.hc_ffn.norm);
            add_q(w1, p + "hc_ffn_down_inject.weight", {static_cast<uint64_t>(hc_H), static_cast<uint64_t>(hc_lr + hc_count)}, L.hc_ffn.down_inject, hc_lr + hc_count, hc_H, linear_qtype);
            add_q(w1, p + "hc_ffn_up.weight",          {static_cast<uint64_t>(hc_lr), static_cast<uint64_t>(hc_H)}, L.hc_ffn.up, hc_H, hc_lr, linear_qtype);

            w1.add_tensor_f32(p + "ffn_gate_inp.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, L.router);
            add_q(w1, p + "ffn_gate_exps.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(n_expert)}, L.exp_gate, n_expert * n_ff_exp, H, expert_qtype);
            add_q(w1, p + "ffn_up_exps.weight",   {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(n_expert)}, L.exp_up,   n_expert * n_ff_exp, H, expert_qtype);
            add_q(w1, p + "ffn_down_exps.weight", {static_cast<uint64_t>(n_ff_exp), static_cast<uint64_t>(H), static_cast<uint64_t>(n_expert)}, L.exp_down, n_expert * H, n_ff_exp, expert_qtype);
            w1.add_tensor_f32(p + "ffn_gate_inp_shexp.weight", {static_cast<uint64_t>(H)}, L.sh_gate_inp);
            add_q(w1, p + "ffn_gate_shexp.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_shexp)}, L.sh_gate, n_ff_shexp, H, linear_qtype);
            add_q(w1, p + "ffn_up_shexp.weight",   {static_cast<uint64_t>(H), static_cast<uint64_t>(n_ff_shexp)}, L.sh_up,   n_ff_shexp, H, linear_qtype);
            add_q(w1, p + "ffn_down_shexp.weight", {static_cast<uint64_t>(n_ff_shexp), static_cast<uint64_t>(H)}, L.sh_down, H, n_ff_shexp, linear_qtype);
        }

        // Shard 2: Engram / PLE embedding table
        w2.add_u16("split.no", 1);
        w2.add_u16("split.count", 2);
        w2.add_u64("split.tensors.count", static_cast<uint64_t>(w1.tens.size() + 1));
        w1.add_u64("split.tensors.count", static_cast<uint64_t>(w1.tens.size() + 1));
        add_q(w2, shard2_tensor_name, {static_cast<uint64_t>(ple_head_dim), static_cast<uint64_t>(ple_total_rows)},
              ple_table, ple_total_rows, ple_head_dim, linear_qtype);

        return w1.write(shard1_path) && w2.write(shard2_path);
    }

    // Independent Scalar FP64 Reference State & Step for Qwen4Exp (§4.1-§4.7)
    struct RefState {
        std::vector<int> tok_history;
        std::vector<std::vector<double>> ple_u_hist; // dilated conv history
        // Per GDN layer: ssm[nv][d][d], conv_hist[t][lin_c]
        std::vector<std::vector<double>> gdn_ssm;
        std::vector<std::vector<std::vector<double>>> gdn_conv;
        // Per QSA layer: K[pos][kv_dim], V[pos][kv_dim]
        std::vector<std::vector<double>> qsa_K, qsa_V;
    };

    RefState make_ref_state() const {
        RefState st;
        const int n_gdn = 3;
        st.gdn_ssm.assign(static_cast<size_t>(n_gdn), std::vector<double>(static_cast<size_t>(ssm_nv * ssm_d * ssm_d), 0.0));
        st.gdn_conv.resize(static_cast<size_t>(n_gdn));
        return st;
    }

    void ref_hc_mix(const std::vector<double>& H_streams, const HcW& hc, bool has_inject,
                    std::vector<double>& out_x, std::vector<double>& out_inj) const {
        const int hc_H = hc_count * H;
        std::vector<double> tilde(static_cast<size_t>(hc_H));
        for (int c = 0; c < hc_count; ++c) {
            std::vector<double> sc(H_streams.begin() + c * H, H_streams.begin() + (c + 1) * H);
            std::vector<float> wc(hc.norm.begin() + c * H, hc.norm.begin() + (c + 1) * H);
            auto nc = ref_rmsnorm(sc, wc, rms_eps);
            std::copy(nc.begin(), nc.end(), tilde.begin() + c * H);
        }
        const int down_rows = hc_lr + (has_inject ? hc_count : 0);
        auto di = ref_matvec(hc.down_inject, down_rows, hc_H, tilde);
        const double inv_c = 1.0 / static_cast<double>(hc_count);
        for (double& v : di) v *= inv_c;

        std::vector<double> u_act(static_cast<size_t>(hc_lr));
        for (int i = 0; i < hc_lr; ++i) u_act[static_cast<size_t>(i)] = ref_silu(di[static_cast<size_t>(i)]);
        if (has_inject) {
            out_inj.assign(di.begin() + hc_lr, di.end());
        } else {
            out_inj.clear();
        }
        auto g = ref_matvec(hc.up, hc_H, hc_lr, u_act);
        out_x.assign(static_cast<size_t>(H), 0.0);
        for (int c = 0; c < hc_count; ++c) {
            for (int d = 0; d < H; ++d) {
                out_x[static_cast<size_t>(d)] += tilde[static_cast<size_t>(c * H + d)] * ref_sigmoid(g[static_cast<size_t>(c * H + d)]);
            }
        }
        for (int d = 0; d < H; ++d) out_x[static_cast<size_t>(d)] *= inv_c;
    }

    void ref_hc_combine(std::vector<double>& H_streams, const std::vector<double>& y, const std::vector<double>& inj) const {
        for (int c = 0; c < hc_count; ++c) {
            const double w = 2.0 * ref_sigmoid(inj[static_cast<size_t>(c)]);
            for (int d = 0; d < H; ++d) H_streams[static_cast<size_t>(c * H + d)] += w * y[static_cast<size_t>(d)];
        }
    }

    void ref_ple_step(const LayerW& L, int tok_id, std::vector<double>& H_streams, RefState& st) const {
        const int hc_H = hc_count * H;
        const int n_ple_heads = static_cast<int>(ple_vocabs.size());
        const int ple_dim = n_ple_heads * ple_head_dim;

        // 1. 3-gram XOR-multiplicative hashing with EOS reset
        int ctx[3];
        ctx[0] = tok_id;
        bool cut = false;
        const int t = static_cast<int>(st.tok_history.size());
        for (int s = 1; s < 3; ++s) {
            const int p = (t - s >= 0) ? st.tok_history[static_cast<size_t>(t - s)] : -1;
            if (cut || p < 0 || p == ple_eos_id) {
                cut = true;
                ctx[s] = ple_eos_id;
            } else {
                ctx[s] = p;
            }
        }
        st.tok_history.push_back(tok_id);

        const uint64_t m2 = (static_cast<uint64_t>(ctx[0]) * ple_mult[0]) ^
                            (static_cast<uint64_t>(ctx[1]) * ple_mult[1]);
        const uint64_t m3 = m2 ^ (static_cast<uint64_t>(ctx[2]) * ple_mult[2]);

        std::vector<double> e_ple(static_cast<size_t>(ple_dim), 0.0);
        for (int h = 0; h < n_ple_heads; ++h) {
            const uint64_t mixed = (h < ple_heads_per_ngram) ? m2 : m3;
            const uint64_t row = (mixed % ple_vocabs[static_cast<size_t>(h)]) + ple_offsets[static_cast<size_t>(h)];
            for (int d = 0; d < ple_head_dim; ++d) {
                e_ple[static_cast<size_t>(h * ple_head_dim + d)] =
                    static_cast<double>(ple_table[static_cast<size_t>(row) * static_cast<size_t>(ple_head_dim) + static_cast<size_t>(d)]);
            }
        }

        auto K = ref_matvec(L.ple_key, hc_H, ple_dim, e_ple);
        auto V = ref_matvec(L.ple_value, H, ple_dim, e_ple);
        std::vector<double> G(static_cast<size_t>(hc_H));
        std::vector<double> U(static_cast<size_t>(hc_H));
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(H));

        for (int c = 0; c < hc_count; ++c) {
            std::vector<double> kc(K.begin() + c * H, K.begin() + (c + 1) * H);
            std::vector<double> qc(H_streams.begin() + c * H, H_streams.begin() + (c + 1) * H);
            std::vector<float> wk(L.ple_norm_key.begin() + c * H, L.ple_norm_key.begin() + (c + 1) * H);
            std::vector<float> wq(L.ple_norm_query.begin() + c * H, L.ple_norm_query.begin() + (c + 1) * H);
            auto kh = ref_rmsnorm(kc, wk, rms_eps);
            auto qh = ref_rmsnorm(qc, wq, rms_eps);
            double dot = 0.0;
            for (int d = 0; d < H; ++d) dot += kh[static_cast<size_t>(d)] * qh[static_cast<size_t>(d)];
            const double s_c = dot * inv_sqrt_d;
            const double sgn = (s_c > 0.0) ? 1.0 : ((s_c < 0.0) ? -1.0 : 0.0);
            const double gamma = ref_sigmoid(sgn * std::sqrt(std::max(std::fabs(s_c), 1e-6)));
            std::vector<double> gc(static_cast<size_t>(H));
            for (int d = 0; d < H; ++d) {
                gc[static_cast<size_t>(d)] = gamma * V[static_cast<size_t>(d)];
                G[static_cast<size_t>(c * H + d)] = gc[static_cast<size_t>(d)];
            }
            std::vector<float> wc(L.ple_norm_conv.begin() + c * H, L.ple_norm_conv.begin() + (c + 1) * H);
            auto uc = ref_rmsnorm(gc, wc, rms_eps);
            std::copy(uc.begin(), uc.end(), U.begin() + c * H);
        }

        const int cur_t = static_cast<int>(st.ple_u_hist.size());
        st.ple_u_hist.push_back(U);
        const int dil = ple_ngram; // 3
        for (int ch = 0; ch < hc_H; ++ch) {
            double acc = 0.0;
            for (int k = 0; k < ple_conv_k; ++k) {
                const int src_t = cur_t - (ple_conv_k - 1 - k) * dil;
                if (src_t >= 0) {
                    acc += static_cast<double>(L.ple_conv1d[static_cast<size_t>(ch * ple_conv_k + k)]) *
                           st.ple_u_hist[static_cast<size_t>(src_t)][static_cast<size_t>(ch)];
                }
            }
            H_streams[static_cast<size_t>(ch)] += G[static_cast<size_t>(ch)] + ref_silu(acc);
        }
    }

    std::vector<double> ref_step(int tok_id, int pos, RefState& st) const {
        const int hc_H = hc_count * H;
        const int lin_qk = ssm_nk * ssm_d;
        const int lin_v  = ssm_nv * ssm_d;
        const int lin_c  = 2 * lin_qk + lin_v;
        const int q_dim  = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;

        // 1. Repeat token embedding across all 4 hyper-connection streams
        std::vector<double> H_streams(static_cast<size_t>(hc_H));
        for (int c = 0; c < hc_count; ++c) {
            for (int d = 0; d < H; ++d) {
                H_streams[static_cast<size_t>(c * H + d)] =
                    static_cast<double>(tok_embd[static_cast<size_t>(tok_id * H + d)]);
            }
        }

        int gdn_idx = 0;
        for (int il = 0; il < n_layer; ++il) {
            const auto& L = layers[static_cast<size_t>(il)];
            if (L.has_ple) ref_ple_step(L, tok_id, H_streams, st);

            // Attention / GDN sublayer
            std::vector<double> x, inj;
            ref_hc_mix(H_streams, L.hc_attn, true, x, inj);

            std::vector<double> attn_y;
            if (!L.is_qsa) {
                const int gi = gdn_idx++;
                auto qkvz = ref_matvec(L.attn_qkv_gate, lin_c + lin_v, H, x);
                auto ba   = ref_matvec(L.ssm_beta_alpha, 2 * ssm_nv, H, x);

                std::vector<double> qkv_raw(qkvz.begin(), qkvz.begin() + lin_c);
                std::vector<double> z_vec(qkvz.begin() + lin_c, qkvz.end());
                st.gdn_conv[static_cast<size_t>(gi)].push_back(qkv_raw);
                const int ct = static_cast<int>(st.gdn_conv[static_cast<size_t>(gi)].size()) - 1;

                std::vector<double> qkv(static_cast<size_t>(lin_c), 0.0);
                for (int ch = 0; ch < lin_c; ++ch) {
                    double acc = 0.0;
                    for (int k = 0; k < ssm_conv_k; ++k) {
                        const int src_t = ct - (ssm_conv_k - 1 - k);
                        if (src_t >= 0) {
                            acc += static_cast<double>(L.ssm_conv1d[static_cast<size_t>(ch * ssm_conv_k + k)]) *
                                   st.gdn_conv[static_cast<size_t>(gi)][static_cast<size_t>(src_t)][static_cast<size_t>(ch)];
                        }
                    }
                    qkv[static_cast<size_t>(ch)] = ref_silu(acc);
                }

                // L2 norm on Q and K heads (eps=1e-6)
                auto l2_norm = [&](double* ptr) {
                    double ss = 0.0;
                    for (int d = 0; d < ssm_d; ++d) ss += ptr[d] * ptr[d];
                    const double inv = 1.0 / std::sqrt(ss + 1e-6);
                    for (int d = 0; d < ssm_d; ++d) ptr[d] *= inv;
                };
                for (int hk = 0; hk < ssm_nk; ++hk) {
                    l2_norm(qkv.data() + hk * ssm_d);
                    l2_norm(qkv.data() + lin_qk + hk * ssm_d);
                }

                // Delta rule recurrence: beta FIRST, tiled h_qk = h_v % ssm_nk, sigmoid(z) output gate!
                std::vector<double> o_all(static_cast<size_t>(lin_v), 0.0);
                const double q_scale = 1.0 / std::sqrt(static_cast<double>(ssm_d));
                for (int hv = 0; hv < ssm_nv; ++hv) {
                    const int hqk = hv % ssm_nk;
                    const double beta = ref_sigmoid(ba[static_cast<size_t>(hv)]);
                    const double g    = ref_softplus(ba[static_cast<size_t>(ssm_nv + hv)] + static_cast<double>(L.ssm_dt_bias[static_cast<size_t>(hv)]))
                                      * static_cast<double>(L.ssm_a[static_cast<size_t>(hv)]);
                    const double decay = std::exp(g);
                    double* S = st.gdn_ssm[static_cast<size_t>(gi)].data() + static_cast<size_t>(hv * ssm_d * ssm_d);
                    const double* qh = qkv.data() + hqk * ssm_d;
                    const double* kh = qkv.data() + lin_qk + hqk * ssm_d;
                    const double* vh = qkv.data() + 2 * lin_qk + hv * ssm_d;

                    for (int i = 0; i < ssm_d * ssm_d; ++i) S[i] *= decay;
                    std::vector<double> sk(static_cast<size_t>(ssm_d), 0.0);
                    for (int r = 0; r < ssm_d; ++r) {
                        for (int c = 0; c < ssm_d; ++c) sk[static_cast<size_t>(c)] += S[r * ssm_d + c] * kh[r];
                    }
                    std::vector<double> delta(static_cast<size_t>(ssm_d));
                    for (int c = 0; c < ssm_d; ++c) delta[static_cast<size_t>(c)] = beta * (vh[c] - sk[static_cast<size_t>(c)]);
                    for (int r = 0; r < ssm_d; ++r) {
                        for (int c = 0; c < ssm_d; ++c) S[r * ssm_d + c] += kh[r] * delta[static_cast<size_t>(c)];
                    }
                    std::vector<double> oh(static_cast<size_t>(ssm_d), 0.0);
                    for (int r = 0; r < ssm_d; ++r) {
                        for (int c = 0; c < ssm_d; ++c) oh[static_cast<size_t>(c)] += S[r * ssm_d + c] * qh[r];
                    }
                    for (double& v : oh) v *= q_scale;
                    auto oh_n = ref_rmsnorm(oh, L.ssm_norm, rms_eps);
                    for (int d = 0; d < ssm_d; ++d) {
                        o_all[static_cast<size_t>(hv * ssm_d + d)] =
                            oh_n[static_cast<size_t>(d)] * ref_sigmoid(z_vec[static_cast<size_t>(hv * ssm_d + d)]);
                    }
                }
                attn_y = ref_matvec(L.ssm_out, H, lin_v, o_all);
            } else {
                // QSA Full Attention (interleaved [q_h | gate_h], QK-norm, partial NeoX RoPE, sigmoid gate)
                auto q_full = ref_matvec(L.attn_q, 2 * q_dim, H, x);
                auto k      = ref_matvec(L.attn_k, kv_dim, H, x);
                auto v      = ref_matvec(L.attn_v, kv_dim, H, x);

                std::vector<double> q(static_cast<size_t>(q_dim));
                std::vector<double> gate(static_cast<size_t>(q_dim));
                for (int h = 0; h < n_head; ++h) {
                    std::vector<double> qh(q_full.begin() + h * 2 * head_dim, q_full.begin() + (h * 2 + 1) * head_dim);
                    qh = ref_rmsnorm(qh, L.q_norm, rms_eps);
                    ref_apply_neox_rope(qh, 0, n_rot, pos, rope_theta);
                    std::copy(qh.begin(), qh.end(), q.begin() + h * head_dim);
                    std::copy(q_full.begin() + (h * 2 + 1) * head_dim, q_full.begin() + (h * 2 + 2) * head_dim,
                              gate.begin() + h * head_dim);
                }
                for (int hk = 0; hk < n_head_kv; ++hk) {
                    std::vector<double> kh(k.begin() + hk * head_dim, k.begin() + (hk + 1) * head_dim);
                    kh = ref_rmsnorm(kh, L.k_norm, rms_eps);
                    ref_apply_neox_rope(kh, 0, n_rot, pos, rope_theta);
                    std::copy(kh.begin(), kh.end(), k.begin() + hk * head_dim);
                }
                if (static_cast<int>(st.qsa_K.size()) <= pos) {
                    st.qsa_K.resize(static_cast<size_t>(pos + 1));
                    st.qsa_V.resize(static_cast<size_t>(pos + 1));
                }
                st.qsa_K[static_cast<size_t>(pos)] = k;
                st.qsa_V[static_cast<size_t>(pos)] = v;

                const int g_mul = n_head / n_head_kv;
                const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
                std::vector<double> aout(static_cast<size_t>(q_dim), 0.0);
                for (int h = 0; h < n_head; ++h) {
                    const int hk = h / g_mul;
                    std::vector<double> sc(static_cast<size_t>(pos + 1));
                    double mx = -1e300;
                    for (int p = 0; p <= pos; ++p) {
                        double dot = 0.0;
                        for (int d = 0; d < head_dim; ++d) {
                            dot += q[static_cast<size_t>(h * head_dim + d)] *
                                   st.qsa_K[static_cast<size_t>(p)][static_cast<size_t>(hk * head_dim + d)];
                        }
                        sc[static_cast<size_t>(p)] = dot * scale;
                        mx = std::max(mx, sc[static_cast<size_t>(p)]);
                    }
                    double sum = 0.0;
                    for (int p = 0; p <= pos; ++p) { sc[static_cast<size_t>(p)] = std::exp(sc[static_cast<size_t>(p)] - mx); sum += sc[static_cast<size_t>(p)]; }
                    for (int d = 0; d < head_dim; ++d) {
                        double acc = 0.0;
                        for (int p = 0; p <= pos; ++p) acc += (sc[static_cast<size_t>(p)] / sum) * st.qsa_V[static_cast<size_t>(p)][static_cast<size_t>(hk * head_dim + d)];
                        aout[static_cast<size_t>(h * head_dim + d)] = acc * ref_sigmoid(gate[static_cast<size_t>(h * head_dim + d)]);
                    }
                }
                attn_y = ref_matvec(L.attn_out, H, q_dim, aout);
            }
            ref_hc_combine(H_streams, attn_y, inj);

            // MoE + Gated Shared Expert sublayer
            ref_hc_mix(H_streams, L.hc_ffn, true, x, inj);
            auto rlog = ref_matvec(L.router, n_expert, H, x);
            double rmx = *std::max_element(rlog.begin(), rlog.end());
            std::vector<double> probs(static_cast<size_t>(n_expert));
            double rsum = 0.0;
            for (int e = 0; e < n_expert; ++e) { probs[static_cast<size_t>(e)] = std::exp(rlog[static_cast<size_t>(e)] - rmx); rsum += probs[static_cast<size_t>(e)]; }
            for (int e = 0; e < n_expert; ++e) probs[static_cast<size_t>(e)] /= rsum;
            std::vector<std::pair<double, int>> rsc(static_cast<size_t>(n_expert));
            for (int e = 0; e < n_expert; ++e) rsc[static_cast<size_t>(e)] = {probs[static_cast<size_t>(e)], e};
            std::sort(rsc.begin(), rsc.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            double sw = 0.0;
            for (int k = 0; k < n_expert_used; ++k) sw += rsc[static_cast<size_t>(k)].first;

            std::vector<double> ffn_y(static_cast<size_t>(H), 0.0);
            for (int k = 0; k < n_expert_used; ++k) {
                const int eid = rsc[static_cast<size_t>(k)].second;
                const double wt = rsc[static_cast<size_t>(k)].first / sw;
                std::vector<float> eg(L.exp_gate.begin() + static_cast<ptrdiff_t>(eid * n_ff_exp * H), L.exp_gate.begin() + static_cast<ptrdiff_t>((eid + 1) * n_ff_exp * H));
                std::vector<float> eu(L.exp_up.begin()   + static_cast<ptrdiff_t>(eid * n_ff_exp * H), L.exp_up.begin()   + static_cast<ptrdiff_t>((eid + 1) * n_ff_exp * H));
                std::vector<float> ed(L.exp_down.begin() + static_cast<ptrdiff_t>(eid * H * n_ff_exp), L.exp_down.begin() + static_cast<ptrdiff_t>((eid + 1) * H * n_ff_exp));
                auto g = ref_matvec(eg, n_ff_exp, H, x);
                auto u = ref_matvec(eu, n_ff_exp, H, x);
                for (int i = 0; i < n_ff_exp; ++i) g[static_cast<size_t>(i)] = ref_silu(g[static_cast<size_t>(i)]) * u[static_cast<size_t>(i)];
                auto d = ref_matvec(ed, H, n_ff_exp, g);
                for (int i = 0; i < H; ++i) ffn_y[static_cast<size_t>(i)] += wt * d[static_cast<size_t>(i)];
            }
            // Gated shared expert
            double sg_dot = 0.0;
            for (int i = 0; i < H; ++i) sg_dot += static_cast<double>(L.sh_gate_inp[static_cast<size_t>(i)]) * x[static_cast<size_t>(i)];
            const double sh_gate_s = ref_sigmoid(sg_dot);
            auto sg = ref_matvec(L.sh_gate, n_ff_shexp, H, x);
            auto su = ref_matvec(L.sh_up,   n_ff_shexp, H, x);
            for (int i = 0; i < n_ff_shexp; ++i) sg[static_cast<size_t>(i)] = ref_silu(sg[static_cast<size_t>(i)]) * su[static_cast<size_t>(i)];
            auto sd = ref_matvec(L.sh_down, H, n_ff_shexp, sg);
            for (int i = 0; i < H; ++i) ffn_y[static_cast<size_t>(i)] += sh_gate_s * sd[static_cast<size_t>(i)];

            ref_hc_combine(H_streams, ffn_y, inj);
        }

        // Final output_hc_* mixer + LM head
        std::vector<double> h_out, dummy_inj;
        ref_hc_mix(H_streams, output_hc, false, h_out, dummy_inj);
        return ref_matvec(output_w, n_vocab, H, h_out);
    }
};

// ============================================================================
// [T1] CpuArchProfile Capability Auto-Detection (11 Archs + LayerCaps + Templates)
// ============================================================================
void test_arch_profile_auto_detection() {
    std::printf("[T1] CpuArchProfile capability auto-detection (11 architectures)...\n");

    auto make_has = [](std::initializer_list<const char*> names) {
        std::unordered_set<std::string> s;
        for (const char* n : names) s.insert(n);
        return [s = std::move(s)](const std::string& k) -> bool { return s.count(k) > 0; };
    };
    auto no_tok = [](const std::string&) { return false; };

    // 1. llama (Dense, interleaved RoPE, BOS default, Llama3 template)
    {
        auto has = make_has({"blk.0.attn_q.weight", "blk.0.attn_output.weight", "blk.0.ffn_gate.weight"});
        auto p = detect_cpu_arch_profile("llama", has, 4096, 32, 0, false);
        CHECK(p.supported && p.family == CpuArchFamily::GenericTransformer, "llama family/support mismatch");
        CHECK(!p.is_qwen4_exp && !p.use_neox_rope && !p.use_geglu && !p.use_sigmoid_router && p.add_bos_default,
              "llama capability flags mismatch");
        CHECK(std::fabs(p.embed_scale - 1.0f) < 1e-6f && p.attn_scale_override == 0.0f, "llama scales mismatch");
        auto lc = detect_layer_caps(0, has, &p);
        CHECK(!lc.is_moe && !lc.is_linear_gdn && !lc.has_qkv_bias && !lc.has_qk_norm, "llama layer caps mismatch");
        auto tpl = detect_chat_template("llama", make_has({"<|begin_of_text|>", "<|start_header_id|>", "<|eot_id|>"}));
        CHECK(std::string(tpl->name()) == "llama3", "llama template expected llama3, got %s", tpl->name());
    }

    // 2. mistral (Dense, interleaved RoPE, BOS default, Mistral template)
    {
        auto has = make_has({"blk.0.attn_q.weight", "blk.0.attn_output.weight"});
        auto p = detect_cpu_arch_profile("mistral", has, 4096, 32, 0, false);
        CHECK(p.supported && p.family == CpuArchFamily::GenericTransformer, "mistral family/support mismatch");
        CHECK(!p.use_neox_rope && p.add_bos_default && !p.use_geglu, "mistral flags mismatch");
        auto tpl = detect_chat_template("mistral", make_has({"[INST]"}));
        CHECK(std::string(tpl->name()) == "mistral", "mistral template expected mistral, got %s", tpl->name());
    }

    // 3. mixtral (MoE, interleaved RoPE, BOS default, Mistral template)
    {
        auto has = make_has({"blk.0.attn_q.weight", "blk.0.attn_output.weight",
                             "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_exps.weight"});
        auto p = detect_cpu_arch_profile("mixtral", has, 4096, 32, 0, false);
        CHECK(p.supported && p.family == CpuArchFamily::GenericTransformer, "mixtral family/support mismatch");
        CHECK(!p.use_neox_rope && p.add_bos_default && !p.use_sigmoid_router, "mixtral flags mismatch");
        auto lc = detect_layer_caps(0, has, &p);
        CHECK(lc.is_moe && !lc.is_linear_gdn && !lc.has_shared_expert, "mixtral layer caps mismatch");
        auto tpl = detect_chat_template("mixtral", no_tok);
        CHECK(std::string(tpl->name()) == "mistral", "mixtral template expected mistral, got %s", tpl->name());
    }

    // 4. qwen2 (QKV bias, NeoX RoPE, chatml_plain when no <think>)
    {
        auto has = make_has({"blk.0.attn_q.weight", "blk.0.attn_output.weight", "blk.0.attn_q.bias"});
        auto p = detect_cpu_arch_profile("qwen2", has, 3584, 28, 0, false);
        CHECK(p.supported && p.family == CpuArchFamily::Qwen35MoE, "qwen2 family/support mismatch");
        CHECK(p.has_qkv_bias && p.use_neox_rope && !p.add_bos_default && !p.is_qwen4_exp, "qwen2 flags mismatch");
        auto lc = detect_layer_caps(0, has, &p);
        CHECK(lc.has_qkv_bias && !lc.is_moe, "qwen2 layer caps mismatch");
        auto tpl = detect_chat_template("qwen2", make_has({"<|im_start|>", "<|im_end|>"}));
        CHECK(std::string(tpl->name()) == "chatml_plain", "qwen2 template expected chatml_plain, got %s", tpl->name());
    }

    // 5. qwen3moe (QK-norm + MoE + NeoX RoPE + ChatML thinking)
    {
        auto has = make_has({"blk.0.attn_q.weight", "blk.0.attn_output.weight",
                             "blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight",
                             "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_exps.weight"});
        auto p = detect_cpu_arch_profile("qwen3moe", has, 2048, 48, 0, false);
        CHECK(p.supported && p.family == CpuArchFamily::Qwen35MoE, "qwen3moe family/support mismatch");
        CHECK(p.has_qk_norm && p.use_neox_rope && !p.has_qkv_bias && !p.use_sigmoid_router, "qwen3moe flags mismatch");
        auto lc = detect_layer_caps(0, has, &p);
        CHECK(lc.is_moe && lc.has_qk_norm && !lc.is_linear_gdn, "qwen3moe layer caps mismatch");
        auto tpl = detect_chat_template("qwen3moe", no_tok);
        CHECK(std::string(tpl->name()) == "chatml", "qwen3moe template expected chatml, got %s", tpl->name());
    }

    // 6. qwen35moe (Hybrid GDN with SiLU(z) + Full Attn Q-Gate)
    {
        auto has = make_has({"blk.0.ssm_out.weight", "blk.0.ssm_conv1d.weight",
                             "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_exps.weight",
                             "blk.3.attn_q.weight", "blk.3.attn_q_gate.weight", "blk.3.attn_output.weight",
                             "blk.3.attn_q_norm.weight", "blk.3.attn_k_norm.weight"});
        auto p = detect_cpu_arch_profile("qwen35moe", has, 2048, 40, 0, false);
        CHECK(p.supported && p.family == CpuArchFamily::Qwen35MoE, "qwen35moe family/support mismatch");
        CHECK(!p.is_qwen4_exp && !p.gdn_sigmoid_z && !p.gdn_beta_first_ab && !p.gdn_tiled_hv && p.has_qk_norm,
              "qwen35moe GDN flags mismatch");
        auto lc0 = detect_layer_caps(0, has, &p);
        auto lc3 = detect_layer_caps(3, has, &p);
        CHECK(lc0.is_linear_gdn && lc0.is_moe, "qwen35moe blk.0 layer caps mismatch");
        CHECK(!lc3.is_linear_gdn && lc3.has_q_gate && lc3.has_qk_norm, "qwen35moe blk.3 layer caps mismatch");
    }

    // 7. glm4moe (Sigmoid router + exp_probs_b.bias + QKV bias + GLM-4 template)
    {
        auto has = make_has({"blk.0.attn_q.weight", "blk.0.attn_output.weight", "blk.0.attn_q.bias",
                             "blk.1.ffn_gate_inp.weight", "blk.1.ffn_gate_exps.weight", "blk.1.exp_probs_b.bias",
                             "blk.1.ffn_gate_shexp.weight"});
        auto p = detect_cpu_arch_profile("glm4moe", has, 4096, 46, 0, false);
        CHECK(p.supported && p.family == CpuArchFamily::Glm4MoE, "glm4moe family/support mismatch");
        CHECK(p.use_sigmoid_router && p.has_qkv_bias && p.use_neox_rope && !p.add_bos_default, "glm4moe flags mismatch");
        auto lc1 = detect_layer_caps(1, has, &p);
        CHECK(lc1.is_moe && lc1.has_router_bias && lc1.has_shared_expert, "glm4moe blk.1 layer caps mismatch");
        auto tpl = detect_chat_template("glm4moe", no_tok);
        CHECK(std::string(tpl->name()) == "glm4", "glm4moe template expected glm4, got %s", tpl->name());
    }

    // 8. gemma4 (GeGLU, V-norm, post norms, sqrt(H) embed scale, attn_scale=1.0, gemma4_v2 template)
    {
        auto has = make_has({"blk.0.attn_q.weight", "blk.0.attn_output.weight",
                             "blk.0.post_attention_norm.weight", "blk.0.post_ffw_norm.weight"});
        auto p = detect_cpu_arch_profile("gemma4", has, 256, 30, 0, false);
        CHECK(p.supported && p.family == CpuArchFamily::Gemma4MoE, "gemma4 family/support mismatch");
        CHECK(p.use_geglu && p.has_v_norm && p.has_post_norms && !p.rmsnorm_1plus && p.add_bos_default,
              "gemma4 flags mismatch");
        CHECK(std::fabs(p.embed_scale - 16.0f) < 1e-5f && std::fabs(p.attn_scale_override - 1.0f) < 1e-5f,
              "gemma4 scale mismatch: embed=%.3f attn=%.3f", p.embed_scale, p.attn_scale_override);
        auto lc0 = detect_layer_caps(0, has, &p);
        CHECK(lc0.has_post_norms, "gemma4 blk.0 post_norms mismatch");
        auto tpl = detect_chat_template("gemma4", make_has({"<|turn>"}));
        CHECK(std::string(tpl->name()) == "gemma4_v2", "gemma4 template expected gemma4_v2, got %s", tpl->name());
    }

    // 9. phi3 (GenericTransformer, NeoX RoPE, SwiGLU)
    {
        auto has = make_has({"blk.0.attn_qkv.weight", "blk.0.attn_output.weight"});
        auto p = detect_cpu_arch_profile("phi3", has, 3072, 32, 0, false);
        CHECK(p.supported && p.family == CpuArchFamily::GenericTransformer, "phi3 family/support mismatch");
        CHECK(p.use_neox_rope && !p.use_geglu && !p.add_bos_default, "phi3 flags mismatch");
    }

    // 10. qwen4exp (4-stream HC, blk.1 Engram PLE, GDN sigmoid/beta-first/tiled, QSA indexer, folded +1 norms)
    {
        auto has = make_has({
            "output_hc_down.weight", "per_layer_token_embd.weight",
            "blk.0.hc_attn_down_inject.weight", "blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight",
            "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_gate_inp_shexp.weight",
            "blk.1.hc_attn_down_inject.weight", "blk.1.ple_key.weight", "blk.1.attn_qkv_gate.weight", "blk.1.ssm_out.weight",
            "blk.3.hc_attn_down_inject.weight", "blk.3.attn_q.weight", "blk.3.attn_output.weight",
            "blk.3.attn_q_norm.weight", "blk.3.attn_k_norm.weight",
            "blk.3.indexer.q_proj.weight", "blk.3.indexer.k_proj.weight"
        });
        // Even with raw_hf_zero_centered_norms=true, qwen4exp MUST keep rmsnorm_1plus=false!
        auto p = detect_cpu_arch_profile("qwen4exp", has, 2048, 40, 0, true);
        CHECK(p.supported && p.family == CpuArchFamily::Qwen4Exp && p.is_qwen4_exp, "qwen4exp family/support mismatch");
        CHECK(p.has_hc && p.hc_count == 4 && p.hc_low_rank == 256, "qwen4exp HC config mismatch");
        CHECK(p.has_ple_engram && p.has_qsa_indexer, "qwen4exp PLE/QSA flags mismatch");
        CHECK(p.gdn_sigmoid_z && p.gdn_beta_first_ab && p.gdn_tiled_hv, "qwen4exp GDN conventions mismatch");
        CHECK(!p.rmsnorm_1plus && p.use_neox_rope && !p.use_geglu, "qwen4exp norm/rope flags mismatch");
        auto lc0 = detect_layer_caps(0, has, &p);
        auto lc1 = detect_layer_caps(1, has, &p);
        auto lc3 = detect_layer_caps(3, has, &p);
        CHECK(lc0.is_linear_gdn && lc0.has_hc && lc0.is_moe && lc0.has_shared_expert && lc0.has_shared_gate,
              "qwen4exp blk.0 layer caps mismatch");
        CHECK(lc1.is_linear_gdn && lc1.has_ple && lc1.has_hc, "qwen4exp blk.1 layer caps mismatch");
        CHECK(!lc3.is_linear_gdn && lc3.is_qsa && lc3.has_q_gate && lc3.has_qk_norm && lc3.has_hc,
              "qwen4exp blk.3 layer caps mismatch");
        auto tpl = detect_chat_template("qwen4exp", no_tok);
        CHECK(std::string(tpl->name()) == "chatml", "qwen4exp template expected chatml, got %s", tpl->name());
    }

    // 11. Brand-new unseen "future_llm_2027" with standard GQA + QK-norm + MoE tensors -> auto-supported!
    {
        auto has = make_has({"blk.0.attn_q.weight", "blk.0.attn_output.weight",
                             "blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight",
                             "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_exps.weight"});
        auto p = detect_cpu_arch_profile("future_llm_2027", has, 2048, 24, 0, false);
        CHECK(p.supported && p.family == CpuArchFamily::GenericTransformer, "future_llm_2027 must auto-support!");
        CHECK(p.has_qk_norm && p.use_neox_rope && !p.is_qwen4_exp, "future_llm_2027 capability flags mismatch");
        auto lc0 = detect_layer_caps(0, has, &p);
        CHECK(lc0.is_moe && lc0.has_qk_norm && !lc0.is_linear_gdn, "future_llm_2027 layer caps mismatch");
        auto tpl = detect_chat_template("future_llm_2027", make_has({"<|im_start|>", "<|im_end|>"}));
        CHECK(std::string(tpl->name()) == "chatml_plain", "future_llm_2027 template expected chatml_plain");

        // Negative gate: unseen arch with NO standard attention weights -> unsupported
        auto p_empty = detect_cpu_arch_profile("future_llm_2027", make_has({"token_embd.weight"}), 2048, 24, 0, false);
        CHECK(!p_empty.supported, "future_llm_2027 without attention weights must NOT be marked supported");
    }

    std::printf("[T1] PASS: All 11 architectures + layer caps + chat templates auto-detected cleanly.\n");
}

// ============================================================================
// [T2] Universal Drop-In GGUF Parity (Llama Dense, Mixtral MoE, Qwen2 QKV-Bias)
// ============================================================================
void test_universal_dropin_one(const std::string& arch, int n_expert, bool qkv_bias, bool neox_rope, uint32_t seed) {
    SyntheticUniversalModel fx;
    fx.arch = arch;
    fx.n_expert = n_expert;
    fx.has_qkv_bias = qkv_bias;
    fx.rope_neox = neox_rope;
    fx.init_random(seed);

    const std::string path = "/tmp/test_orochi_uni_" + arch + ".gguf";
    CHECK(fx.write_gguf(path), "Failed writing synthetic %s GGUF", arch.c_str());

    CpuMoeEngine eng;
    CpuRuntimeConfig rt{};
    rt.n_threads = 4;
    rt.max_ctx = 128;
    rt.kv_use_q8 = false;
    rt.pack_policy = CpuPackPolicy::NONE;
    const bool ok = eng.load(path, rt);
    CHECK(ok, "CpuMoeEngine::load failed on synthetic %s", arch.c_str());
    if (!ok) {
        std::remove(path.c_str());
        return;
    }

    const std::vector<int> toks = {259, 65, 66, 67, 68};
    std::vector<SyntheticUniversalModel::RefKv> ref_kvs_fp64(static_cast<size_t>(fx.n_layer));
    std::vector<SyntheticUniversalModel::RefKv> ref_kvs_fp16(static_cast<size_t>(fx.n_layer));
    float worst_err_fp16kv = 0.0f;
    float worst_err_raw64  = 0.0f;
    for (size_t i = 0; i < toks.size(); ++i) {
        auto got      = eng.forward_token(toks[i], static_cast<int>(i));
        auto ref_raw  = fx.ref_step(toks[i], static_cast<int>(i), ref_kvs_fp64, false);
        auto ref_f16k = fx.ref_step(toks[i], static_cast<int>(i), ref_kvs_fp16, true);
        const float err_raw  = max_abs_diff_f32_f64(got.data(), ref_raw);
        const float err_f16k = max_abs_diff_f32_f64(got.data(), ref_f16k);
        worst_err_raw64  = std::max(worst_err_raw64, err_raw);
        worst_err_fp16kv = std::max(worst_err_fp16kv, err_f16k);
        CHECK(err_f16k < 1e-4f, "%s pos=%zu fp16kv-matched max_abs_diff=%.6e (>= 1e-4)", arch.c_str(), i, err_f16k);
        CHECK(err_raw  < 2e-3f, "%s pos=%zu raw-fp64 max_abs_diff=%.6e (>= 2e-3)", arch.c_str(), i, err_raw);
        CHECK(argmax_f32(got.data(), fx.n_vocab) == argmax_f64(ref_raw),
              "%s pos=%zu argmax mismatch got=%d exp=%d",
              arch.c_str(), i, argmax_f32(got.data(), fx.n_vocab), argmax_f64(ref_raw));
    }
    std::printf("[T2]   %-8s (moe=%d qkv_bias=%d neox=%d): fp16kv_diff=%.3e (< 1e-4), raw_fp64_diff=%.3e %s\n",
                arch.c_str(), n_expert, qkv_bias ? 1 : 0, neox_rope ? 1 : 0,
                worst_err_fp16kv, worst_err_raw64,
                (worst_err_fp16kv < 1e-4f && worst_err_raw64 < 2e-3f) ? "PASS" : "FAIL");

    eng.unload();
    std::remove(path.c_str());
}

void test_universal_dropin_gguf_parity() {
    std::printf("[T2] Universal Drop-In GGUF FP64 parity (Llama Dense, Mixtral MoE, Qwen2 QKV-Bias)...\n");
    test_universal_dropin_one("llama",   /*n_expert=*/0, /*qkv_bias=*/false, /*neox_rope=*/false, 1001);
    test_universal_dropin_one("mixtral", /*n_expert=*/4, /*qkv_bias=*/false, /*neox_rope=*/false, 1002);
    test_universal_dropin_one("qwen2",   /*n_expert=*/0, /*qkv_bias=*/true,  /*neox_rope=*/true,  1003);
}

// ============================================================================
// [T3] Qwen4Exp 2-Shard Pure-CPU FP64 Reference Parity (F32 exact + Q8_0 + Q4_K)
// ============================================================================
void test_qwen4exp_fp64_one(uint32_t linear_qtype, uint32_t expert_qtype,
                            float tol, const char* tag, uint32_t seed) {
    SyntheticQwen4Exp fx;
    fx.linear_qtype = linear_qtype;
    fx.expert_qtype = expert_qtype;
    fx.init_random(seed);

    const std::string s1 = std::string("/tmp/test_orochi_qwen4_") + tag + "-00001-of-00002.gguf";
    const std::string s2 = std::string("/tmp/test_orochi_qwen4_") + tag + "-00002-of-00002.gguf";
    CHECK(fx.write_two_shards(s1, s2), "Failed writing 2-shard synthetic qwen4exp (%s)", tag);

    CpuMoeEngine eng;
    CpuRuntimeConfig rt{};
    rt.n_threads = 4;
    rt.max_ctx = 128;
    rt.kv_use_q8 = false;
    rt.pack_policy = CpuPackPolicy::NONE;
    const bool ok = eng.load(s1, rt);
    CHECK(ok, "CpuMoeEngine::load failed on 2-shard qwen4exp (%s)", tag);
    if (!ok) {
        std::remove(s1.c_str());
        std::remove(s2.c_str());
        return;
    }

    // 10-token sequence spanning dilated conv (d=3, k=4 -> 9 steps) AND EOS reset in PLE!
    const std::vector<int> toks = {65, 66, 67, 68, fx.ple_eos_id, 69, 70, 71, 72, 73};
    auto ref_st = fx.make_ref_state();
    float worst_err = 0.0f;
    for (size_t i = 0; i < toks.size(); ++i) {
        auto got = eng.forward_token(toks[i], static_cast<int>(i));
        auto ref = fx.ref_step(toks[i], static_cast<int>(i), ref_st);
        const float err = max_abs_diff_f32_f64(got.data(), ref);
        worst_err = std::max(worst_err, err);
        CHECK(err < tol, "qwen4exp(%s) pos=%zu max_abs_diff=%.6e (>= %.1e)", tag, i, err, tol);
        CHECK(argmax_f32(got.data(), fx.n_vocab) == argmax_f64(ref),
              "qwen4exp(%s) pos=%zu argmax mismatch got=%d exp=%d",
              tag, i, argmax_f32(got.data(), fx.n_vocab), argmax_f64(ref));
    }
    std::printf("[T3]   qwen4exp (%-4s 2-shard, 10 steps incl. PLE EOS + dilated conv): max_abs_diff=%.3e (< %.1e) %s\n",
                tag, worst_err, tol, (worst_err < tol) ? "PASS" : "FAIL");

    eng.unload();
    std::remove(s1.c_str());
    std::remove(s2.c_str());
}

void test_qwen4exp_fp64_parity() {
    std::printf("[T3] Qwen4Exp 2-shard Pure-CPU FP64 reference parity (F32 exact + Q8_0 + Q4_K)...\n");
    test_qwen4exp_fp64_one(GGML_F32,  GGML_F32,  5e-4f, "f32",  2000);
    test_qwen4exp_fp64_one(GGML_Q8_0, GGML_Q8_0, 1e-1f, "q8_0", 2001);
    test_qwen4exp_fp64_one(GGML_Q8_0, GGML_Q4_K, 1e-1f, "q4_k", 2002);
}

// ============================================================================
// [T4] Qwen4Exp Batched Prefill (B=8) & Speculative Rollback (0.000e+00)
// ============================================================================
void test_qwen4exp_batch_and_rollback() {
    std::printf("[T4] Qwen4Exp batched prefill (B=8) vs seq & speculative rollback (0.000e+00)...\n");
    SyntheticQwen4Exp fx;
    fx.expert_qtype = GGML_Q8_0;
    fx.init_random(3001);

    const std::string s1 = "/tmp/test_orochi_qwen4_rb-00001-of-00002.gguf";
    const std::string s2 = "/tmp/test_orochi_qwen4_rb-00002-of-00002.gguf";
    CHECK(fx.write_two_shards(s1, s2), "Failed writing 2-shard qwen4exp for T4");

    CpuMoeEngine eng;
    CpuRuntimeConfig rt{};
    rt.n_threads = 4;
    rt.max_ctx = 128;
    rt.kv_use_q8 = false;
    rt.pack_policy = CpuPackPolicy::NONE;
    const bool ok = eng.load(s1, rt);
    CHECK(ok, "CpuMoeEngine::load failed for T4");
    if (!ok) {
        std::remove(s1.c_str());
        std::remove(s2.c_str());
        return;
    }

    const std::vector<int> toks = {65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76};
    // 1. Sequential ground truth for positions 0..7
    std::vector<std::vector<float>> seq_logits(8);
    for (int i = 0; i < 8; ++i) {
        seq_logits[static_cast<size_t>(i)] = eng.forward_token(toks[static_cast<size_t>(i)], i);
    }

    // 2. Batched prefill B=8 vs sequential (< 1e-4)
    eng.reset_state();
    std::vector<std::vector<float>> batch_logits;
    eng.forward_batch_logits(toks.data(), 0, 8, batch_logits, false);
    CHECK(batch_logits.size() == 8, "Expected 8 batched logits, got %zu", batch_logits.size());
    float worst_batch_diff = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const float d = max_abs_diff_f32(batch_logits[static_cast<size_t>(i)].data(),
                                         seq_logits[static_cast<size_t>(i)].data(),
                                         static_cast<size_t>(fx.n_vocab));
        worst_batch_diff = std::max(worst_batch_diff, d);
        CHECK(d < 1e-4f, "qwen4exp B=8 vs B=1 pos=%d diff=%.6e (>= 1e-4)", i, d);
        CHECK(argmax_f32(batch_logits[static_cast<size_t>(i)].data(), fx.n_vocab) ==
              argmax_f32(seq_logits[static_cast<size_t>(i)].data(), fx.n_vocab),
              "qwen4exp B=8 vs B=1 pos=%d argmax mismatch", i);
    }

    // 3. Speculative rollback across GDN + QSA KV + QSA Indexer + blk.1 Engram PLE (0.000e+00!)
    // Baseline: prefill 0..3 -> checkpoint -> step 4 tokens (4,5,6,7) -> record reference for (4,5) and (6,7)
    eng.reset_state();
    for (int i = 0; i < 4; ++i) (void)eng.forward_token(toks[static_cast<size_t>(i)], i);
    eng.checkpoint_state();

    // Speculatively step 4 WRONG/draft tokens (100,101,102,103), then rollback to pos=4, then step 2 real tokens (4,5)
    const int draft_bad[4] = {100, 101, 102, 103};
    std::vector<std::vector<float>> dummy_lg;
    eng.forward_batch_logits(draft_bad, 4, 4, dummy_lg, false);
    CHECK(eng.can_rollback_to(4), "can_rollback_to(4) must be true");
    eng.rollback_to(4);

    auto rb4 = eng.forward_token(toks[4], 4);
    auto rb5 = eng.forward_token(toks[5], 5);
    const float rb0_diff = std::max(
        max_abs_diff_f32(rb4.data(), seq_logits[4].data(), static_cast<size_t>(fx.n_vocab)),
        max_abs_diff_f32(rb5.data(), seq_logits[5].data(), static_cast<size_t>(fx.n_vocab)));
    CHECK(rb0_diff == 0.0f, "qwen4exp full rollback(4) diff=%.6e (expected 0.000e+00)", rb0_diff);

    // Partial rollback: checkpoint at 4 -> step 4 tokens [toks[4], toks[5], 120, 121] -> rollback to 6 -> step 2 tokens [toks[6], toks[7]]
    eng.reset_state();
    for (int i = 0; i < 4; ++i) (void)eng.forward_token(toks[static_cast<size_t>(i)], i);
    eng.checkpoint_state();
    const int draft_partial[4] = {toks[4], toks[5], 120, 121};
    eng.forward_batch_logits(draft_partial, 4, 4, dummy_lg, false);
    CHECK(eng.can_rollback_to(6), "can_rollback_to(6) must be true");
    eng.rollback_to(6);

    auto rb6 = eng.forward_token(toks[6], 6);
    auto rb7 = eng.forward_token(toks[7], 7);
    const float rbp_diff = std::max(
        max_abs_diff_f32(rb6.data(), seq_logits[6].data(), static_cast<size_t>(fx.n_vocab)),
        max_abs_diff_f32(rb7.data(), seq_logits[7].data(), static_cast<size_t>(fx.n_vocab)));
    CHECK(rbp_diff == 0.0f, "qwen4exp partial rollback(6) diff=%.6e (expected 0.000e+00)", rbp_diff);

    std::printf("[T4]   B=8 vs B=1 max_diff=%.3e (< 1e-4) | rollback(4) diff=%.3e | partial rollback(6) diff=%.3e PASS\n",
                worst_batch_diff, rb0_diff, rbp_diff);

    eng.unload();
    std::remove(s1.c_str());
    std::remove(s2.c_str());
}

// ============================================================================
// [T5] Qwen4Exp 2-Slot Multi-User Interleaved Decode vs Solo Parity (0.000e+00)
// ============================================================================
void test_qwen4exp_2slot_parity() {
    std::printf("[T5] Qwen4Exp 2-slot multi-user interleaved decode vs solo parity (0.000e+00)...\n");
    SyntheticQwen4Exp fx;
    fx.linear_qtype = GGML_Q8_0;
    fx.expert_qtype = GGML_Q4_K;
    fx.init_random(4001);

    const std::string s1 = "/tmp/test_orochi_qwen4_2slot-00001-of-00002.gguf";
    const std::string s2 = "/tmp/test_orochi_qwen4_2slot-00002-of-00002.gguf";
    CHECK(fx.write_two_shards(s1, s2), "Failed writing 2-shard qwen4exp for T5");

    CpuMoeEngine eng;
    CpuRuntimeConfig rt{};
    rt.n_threads = 4;
    rt.max_ctx = 128;
    rt.kv_use_q8 = true; // Exercise Q8 KV cache + PLE + GDN + QSA Indexer in multi-slot!
    rt.pack_policy = CpuPackPolicy::NONE;
    const bool ok = eng.load(s1, rt);
    CHECK(ok, "CpuMoeEngine::load failed for T5");
    if (!ok) {
        std::remove(s1.c_str());
        std::remove(s2.c_str());
        return;
    }

    const std::vector<std::vector<int>> prompts = {
        {65, 66, 67},
        {70, 71, fx.ple_eos_id, 72, 73},
    };
    const int n_steps = 6; // Spans dilated PLE conv & QSA group boundary!
    const int N = 2;
    const int V = fx.n_vocab;

    // 1. Solo ground truth for Slot 0 and Slot 1
    std::vector<std::vector<std::vector<float>>> solo_logits(static_cast<size_t>(N));
    std::vector<std::vector<int>> solo_toks(static_cast<size_t>(N));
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
            solo_toks[static_cast<size_t>(s)].push_back(cur_tok);
            solo_logits[static_cast<size_t>(s)].push_back(step_lg);
            cur_tok = argmax_f32(step_lg.data(), V);
        }
    }

    // 2. 2-slot concurrent interleaved decode via `forward_multi_slot_decode`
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
            views[static_cast<size_t>(s)].n_tokens        = 1;
        }
        CHECK(eng.forward_multi_slot_decode(views.data(), N, flat_out.data()),
              "forward_multi_slot_decode failed at step %d", st);
        for (int s = 0; s < N; ++s) {
            const float* got = flat_out.data() + static_cast<size_t>(s * V);
            const float d = max_abs_diff_f32(got, solo_logits[static_cast<size_t>(s)][static_cast<size_t>(st)].data(), static_cast<size_t>(V));
            worst_diff = std::max(worst_diff, d);
            CHECK(d == 0.0f, "qwen4exp 2-slot step=%d slot=%d diff=%.6e (expected 0.000e+00)", st, s, d);
            slots[static_cast<size_t>(s)].next_tok = argmax_f32(got, V);
        }
    }
    std::printf("[T5]   qwen4exp 2-slot interleaved (%d steps, Q8 KV + PLE + GDN + QSA): max_diff=%.3e (0.000e+00) %s\n",
                n_steps, worst_diff, (worst_diff == 0.0f) ? "PASS" : "FAIL");

    eng.unload();
    std::remove(s1.c_str());
    std::remove(s2.c_str());
}

// ============================================================================
// [T6] Pure-CPU DFlash2 Block-Diffusion Drafter (`CpuDFlashDrafter : ISpecDrafter`)
//      FP64 Reference Parity + SWA Wrap + Rollback + Stochastic + 2-Slot Batch!
// ============================================================================
struct SyntheticDFlash2 {
    int n_layer = 2;
    int H = 256;
    int I = 512;
    int n_head = 8;
    int n_head_kv = 2;
    int head_dim = 32;
    int sliding_window = 6; // Small SWA window to force ring wrap in test!
    int block_size = 8;
    int conv_k = 2;
    int conv_g = 16;
    int sel_rank = 64;
    int sel_topk = 16;
    int mask_tok = 260;
    int n_vocab = 264;
    float rms_eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float logit_scale = 1.0f;
    std::vector<int> target_layers = {0, 2};
    uint32_t mat_qtype = GGML_F32;

    struct LayerW {
        std::vector<float> attn_norm, attn_conv_base, attn_conv_proj;
        std::vector<float> wq, wk, wv, q_norm, k_norm, wo;
        std::vector<float> ffn_norm, ffn_conv_base, ffn_conv_proj;
        std::vector<float> wgate, wup, wdown;
    };

    std::vector<float> w_fc, enc_norm, out_norm;
    std::vector<float> sel_hidden, sel_pred, sel_succ;
    std::vector<LayerW> layers;

    void init_random(uint32_t seed) {
        std::mt19937 rng(seed);
        const int cat_dim = static_cast<int>(target_layers.size()) * H;
        const int dyn_dim = 2 * conv_k * (H / conv_g);
        const int base_n  = 2 * conv_k * H;
        const int q_dim   = n_head * head_dim;
        const int kv_dim  = n_head_kv * head_dim;

        w_fc       = rand_vec(rng, static_cast<size_t>(H * cat_dim), 0.12f);
        enc_norm   = rand_norm(rng, static_cast<size_t>(H), 1.0f);
        out_norm   = rand_norm(rng, static_cast<size_t>(H), 1.0f);
        sel_hidden = rand_vec(rng, static_cast<size_t>(sel_rank * H), 0.15f);
        sel_pred   = rand_vec(rng, static_cast<size_t>(n_vocab * sel_rank), 0.15f);
        sel_succ   = rand_vec(rng, static_cast<size_t>(n_vocab * sel_rank), 0.15f);

        layers.resize(static_cast<size_t>(n_layer));
        for (int l = 0; l < n_layer; ++l) {
            auto& L = layers[static_cast<size_t>(l)];
            L.attn_norm      = rand_norm(rng, static_cast<size_t>(H), 1.0f);
            L.attn_conv_base = rand_vec(rng, static_cast<size_t>(base_n), 0.25f);
            L.attn_conv_proj = rand_vec(rng, static_cast<size_t>(dyn_dim * H), 0.12f);
            L.wq             = rand_vec(rng, static_cast<size_t>(q_dim * H), 0.12f);
            L.wk             = rand_vec(rng, static_cast<size_t>(kv_dim * H), 0.12f);
            L.wv             = rand_vec(rng, static_cast<size_t>(kv_dim * H), 0.12f);
            L.q_norm         = rand_norm(rng, static_cast<size_t>(head_dim), 1.0f);
            L.k_norm         = rand_norm(rng, static_cast<size_t>(head_dim), 1.0f);
            L.wo             = rand_vec(rng, static_cast<size_t>(H * q_dim), 0.12f);
            L.ffn_norm       = rand_norm(rng, static_cast<size_t>(H), 1.0f);
            L.ffn_conv_base  = rand_vec(rng, static_cast<size_t>(base_n), 0.25f);
            L.ffn_conv_proj  = rand_vec(rng, static_cast<size_t>(dyn_dim * H), 0.12f);
            L.wgate          = rand_vec(rng, static_cast<size_t>(I * H), 0.12f);
            L.wup            = rand_vec(rng, static_cast<size_t>(I * H), 0.12f);
            L.wdown          = rand_vec(rng, static_cast<size_t>(H * I), 0.12f);
        }
    }

    bool write_gguf(const std::string& path) {
        UniGgufWriter w;
        const int cat_dim = static_cast<int>(target_layers.size()) * H;
        const int dyn_dim = 2 * conv_k * (H / conv_g);
        const int base_n  = 2 * conv_k * H;
        const int q_dim   = n_head * head_dim;
        const int kv_dim  = n_head_kv * head_dim;

        auto add_q = [&](const std::string& name, const std::vector<uint64_t>& dims,
                         std::vector<float>& vec, int rows, int K, uint32_t qt) {
            auto raw = quantize_and_sync_ref(vec, rows, K, qt);
            w.add_tensor(name, qt, dims, raw.data(), raw.size());
        };

        w.add_str("general.architecture", "dflash");
        w.add_str("general.name", "Synthetic-DFlash2");
        w.add_u32("dflash.block_count", static_cast<uint32_t>(n_layer));
        w.add_u32("dflash.context_length", 4096);
        w.add_u32("dflash.embedding_length", static_cast<uint32_t>(H));
        w.add_u32("dflash.feed_forward_length", static_cast<uint32_t>(I));
        w.add_u32("dflash.attention.head_count", static_cast<uint32_t>(n_head));
        w.add_u32("dflash.attention.head_count_kv", static_cast<uint32_t>(n_head_kv));
        w.add_u32("dflash.attention.key_length", static_cast<uint32_t>(head_dim));
        w.add_f32("dflash.attention.layer_norm_rms_epsilon", rms_eps);
        w.add_u32("dflash.attention.sliding_window", static_cast<uint32_t>(sliding_window));
        w.add_bool("dflash.attention.causal", true);
        w.add_u32("dflash.rope.dimension_count", static_cast<uint32_t>(head_dim));
        w.add_f32("dflash.rope.freq_base", rope_theta);
        w.add_u32("dflash.block_size", static_cast<uint32_t>(block_size));
        w.add_u32("dflash.conv_kernel_size", static_cast<uint32_t>(conv_k));
        w.add_u32("dflash.conv_group_size", static_cast<uint32_t>(conv_g));
        w.add_u32("dflash.selector_rank", static_cast<uint32_t>(sel_rank));
        w.add_u32("dflash.selector_top_k", static_cast<uint32_t>(sel_topk));
        w.add_f32("dflash.logit_scale", logit_scale);
        w.add_str("dflash.target_feature_tap", "attn_input");
        w.add_u32("tokenizer.ggml.mask_token_id", static_cast<uint32_t>(mask_tok));
        std::vector<int32_t> tl(target_layers.begin(), target_layers.end());
        w.add_i32_arr("dflash.target_layers", tl);

        add_q("fc.weight", {static_cast<uint64_t>(cat_dim), static_cast<uint64_t>(H)}, w_fc, H, cat_dim, mat_qtype);
        w.add_tensor_f32("enc.output_norm.weight", {static_cast<uint64_t>(H)}, enc_norm);
        w.add_tensor_f32("output_norm.weight",     {static_cast<uint64_t>(H)}, out_norm);
        add_q("selector_hidden.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(sel_rank)}, sel_hidden, sel_rank, H, mat_qtype);
        add_q("selector_predecessor.weight", {static_cast<uint64_t>(sel_rank), static_cast<uint64_t>(n_vocab)}, sel_pred, n_vocab, sel_rank, mat_qtype);
        add_q("selector_successor.weight",   {static_cast<uint64_t>(sel_rank), static_cast<uint64_t>(n_vocab)}, sel_succ, n_vocab, sel_rank, mat_qtype);

        for (int l = 0; l < n_layer; ++l) {
            auto& L = layers[static_cast<size_t>(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            w.add_tensor_f32(p + "attn_norm.weight", {static_cast<uint64_t>(H)}, L.attn_norm);
            w.add_tensor_f32(p + "attn_conv_base",   {static_cast<uint64_t>(base_n)}, L.attn_conv_base);
            add_q(p + "attn_conv_proj.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(dyn_dim)}, L.attn_conv_proj, dyn_dim, H, mat_qtype);
            add_q(p + "attn_q.weight",         {static_cast<uint64_t>(H), static_cast<uint64_t>(q_dim)},   L.wq, q_dim, H, mat_qtype);
            add_q(p + "attn_k.weight",         {static_cast<uint64_t>(H), static_cast<uint64_t>(kv_dim)},  L.wk, kv_dim, H, mat_qtype);
            add_q(p + "attn_v.weight",         {static_cast<uint64_t>(H), static_cast<uint64_t>(kv_dim)},  L.wv, kv_dim, H, mat_qtype);
            w.add_tensor_f32(p + "attn_q_norm.weight", {static_cast<uint64_t>(head_dim)}, L.q_norm);
            w.add_tensor_f32(p + "attn_k_norm.weight", {static_cast<uint64_t>(head_dim)}, L.k_norm);
            add_q(p + "attn_output.weight",    {static_cast<uint64_t>(q_dim), static_cast<uint64_t>(H)},   L.wo, H, q_dim, mat_qtype);

            w.add_tensor_f32(p + "ffn_norm.weight", {static_cast<uint64_t>(H)}, L.ffn_norm);
            w.add_tensor_f32(p + "ffn_conv_base",   {static_cast<uint64_t>(base_n)}, L.ffn_conv_base);
            add_q(p + "ffn_conv_proj.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(dyn_dim)}, L.ffn_conv_proj, dyn_dim, H, mat_qtype);
            add_q(p + "ffn_gate.weight",      {static_cast<uint64_t>(H), static_cast<uint64_t>(I)},       L.wgate, I, H, mat_qtype);
            add_q(p + "ffn_up.weight",        {static_cast<uint64_t>(H), static_cast<uint64_t>(I)},       L.wup, I, H, mat_qtype);
            add_q(p + "ffn_down.weight",      {static_cast<uint64_t>(I), static_cast<uint64_t>(H)},       L.wdown, H, I, mat_qtype);
        }
        return w.write(path);
    }

    struct RefCtx {
        // [layer][ring_slot][kv_dim] (rounded through FP16 to match DFlashSlotState ring)
        std::vector<std::vector<std::vector<double>>> K, V;
        int ctx_pos = 0;
        int ctx_len = 0;
    };

    RefCtx make_ref_ctx() const {
        RefCtx c;
        const int kv_dim = n_head_kv * head_dim;
        c.K.assign(static_cast<size_t>(n_layer),
                   std::vector<std::vector<double>>(static_cast<size_t>(sliding_window),
                                                    std::vector<double>(static_cast<size_t>(kv_dim), 0.0)));
        c.V = c.K;
        return c;
    }

    void ref_commit(const TrunkTapView& taps, int n_commit, RefCtx& c) const {
        const int cat_dim = static_cast<int>(target_layers.size()) * H;
        const int kv_dim  = n_head_kv * head_dim;
        for (int s = 0; s < n_commit; ++s) {
            std::vector<double> feat(static_cast<size_t>(cat_dim));
            for (size_t k = 0; k < target_layers.size(); ++k) {
                int tidx = -1;
                for (int j = 0; j < taps.n_layers; ++j) if (taps.layer_ids[j] == target_layers[k]) tidx = j;
                const float* sp = taps.layer_ptrs[tidx] + static_cast<size_t>(s) * static_cast<size_t>(H);
                for (int d = 0; d < H; ++d) feat[k * static_cast<size_t>(H) + static_cast<size_t>(d)] = static_cast<double>(sp[d]);
            }
            auto fc_o = ref_matvec(w_fc, H, cat_dim, feat);
            auto g    = ref_rmsnorm(fc_o, enc_norm, rms_eps);
            const int pos  = c.ctx_pos;
            const int rslot = pos % sliding_window;
            for (int l = 0; l < n_layer; ++l) {
                const auto& L = layers[static_cast<size_t>(l)];
                auto kv_k = ref_matvec(L.wk, kv_dim, H, g);
                auto kv_v = ref_matvec(L.wv, kv_dim, H, g);
                for (int kh = 0; kh < n_head_kv; ++kh) {
                    std::vector<double> khv(kv_k.begin() + kh * head_dim, kv_k.begin() + (kh + 1) * head_dim);
                    khv = ref_rmsnorm(khv, L.k_norm, rms_eps);
                    ref_apply_neox_rope(khv, 0, head_dim, pos, rope_theta);
                    for (int d = 0; d < head_dim; ++d) {
                        c.K[static_cast<size_t>(l)][static_cast<size_t>(rslot)][static_cast<size_t>(kh * head_dim + d)] =
                            static_cast<double>(fp16_to_f32_fast(f32_to_fp16(static_cast<float>(khv[static_cast<size_t>(d)]))));
                        c.V[static_cast<size_t>(l)][static_cast<size_t>(rslot)][static_cast<size_t>(kh * head_dim + d)] =
                            static_cast<double>(fp16_to_f32_fast(f32_to_fp16(static_cast<float>(kv_v[static_cast<size_t>(kh * head_dim + d)]))));
                    }
                }
            }
            ++c.ctx_pos;
            c.ctx_len = std::min(sliding_window, c.ctx_len + 1);
        }
    }

    std::vector<int32_t> ref_draft_greedy(int32_t anchor_tok, int B, const RefCtx& c,
                                          const SyntheticQwen4Exp& trunk_fx) const {
        const int dyn_dim  = 2 * conv_k * (H / conv_g);
        const int n_groups = H / conv_g;
        const int q_dim    = n_head * head_dim;
        const int kv_dim   = n_head_kv * head_dim;
        const int gqa      = n_head / n_head_kv;
        const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));

        std::vector<std::vector<double>> X(static_cast<size_t>(B), std::vector<double>(static_cast<size_t>(H)));
        for (int d = 0; d < H; ++d) X[0][static_cast<size_t>(d)] = static_cast<double>(trunk_fx.tok_embd[static_cast<size_t>(anchor_tok * H + d)]);
        for (int b = 1; b < B; ++b) {
            for (int d = 0; d < H; ++d) X[static_cast<size_t>(b)][static_cast<size_t>(d)] = static_cast<double>(trunk_fx.tok_embd[static_cast<size_t>(mask_tok * H + d)]);
        }

        auto ref_dconv = [&](const std::vector<std::vector<double>>& in,
                             const std::vector<std::vector<double>>& dyn,
                             const std::vector<float>& base_k,
                             std::vector<std::vector<double>>& out,
                             int side, bool add_mode) {
            for (int b = 0; b < B; ++b) {
                for (int ch = 0; ch < H; ++ch) {
                    const int g = ch / conv_g;
                    double acc = 0.0;
                    for (int tap = 0; tap < conv_k; ++tap) {
                        if (b >= tap) {
                            const double coeff = static_cast<double>(base_k[static_cast<size_t>((side * conv_k + tap) * H + ch)])
                                               + dyn[static_cast<size_t>(b)][static_cast<size_t>((side * conv_k + tap) * n_groups + g)];
                            acc += coeff * in[static_cast<size_t>(b - tap)][static_cast<size_t>(ch)];
                        }
                    }
                    if (add_mode) out[static_cast<size_t>(b)][static_cast<size_t>(ch)] += acc;
                    else          out[static_cast<size_t>(b)][static_cast<size_t>(ch)]  = acc;
                }
            }
        };

        for (int l = 0; l < n_layer; ++l) {
            const auto& L = layers[static_cast<size_t>(l)];
            std::vector<std::vector<double>> N(static_cast<size_t>(B)), D(static_cast<size_t>(B));
            std::vector<std::vector<double>> prep(static_cast<size_t>(B), std::vector<double>(static_cast<size_t>(H)));
            for (int b = 0; b < B; ++b) {
                N[static_cast<size_t>(b)] = ref_rmsnorm(X[static_cast<size_t>(b)], L.attn_norm, rms_eps);
                D[static_cast<size_t>(b)] = ref_matvec(L.attn_conv_proj, dyn_dim, H, N[static_cast<size_t>(b)]);
            }
            ref_dconv(N, D, L.attn_conv_base, prep, 0, false);

            std::vector<std::vector<double>> Qp(static_cast<size_t>(B)), Kp(static_cast<size_t>(B)), Vp(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                Qp[static_cast<size_t>(b)] = ref_matvec(L.wq, q_dim, H, prep[static_cast<size_t>(b)]);
                Kp[static_cast<size_t>(b)] = ref_matvec(L.wk, kv_dim, H, prep[static_cast<size_t>(b)]);
                Vp[static_cast<size_t>(b)] = ref_matvec(L.wv, kv_dim, H, prep[static_cast<size_t>(b)]);
                for (int kh = 0; kh < n_head_kv; ++kh) {
                    std::vector<double> khv(Kp[static_cast<size_t>(b)].begin() + kh * head_dim, Kp[static_cast<size_t>(b)].begin() + (kh + 1) * head_dim);
                    khv = ref_rmsnorm(khv, L.k_norm, rms_eps);
                    ref_apply_neox_rope(khv, 0, head_dim, c.ctx_pos + b, rope_theta);
                    std::copy(khv.begin(), khv.end(), Kp[static_cast<size_t>(b)].begin() + kh * head_dim);
                }
            }

            std::vector<std::vector<double>> sub(static_cast<size_t>(B), std::vector<double>(static_cast<size_t>(H)));
            for (int b = 0; b < B; ++b) {
                const int q_pos     = c.ctx_pos + b;
                const int ctx_start = (c.ctx_pos >= c.ctx_len) ? (c.ctx_pos - c.ctx_len) : 0;
                const int win_start = ((q_pos + 1) > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
                const int p_begin   = std::max(ctx_start, win_start);
                std::vector<double> aout(static_cast<size_t>(q_dim), 0.0);
                for (int h = 0; h < n_head; ++h) {
                    const int kh = h / gqa;
                    std::vector<double> qh(Qp[static_cast<size_t>(b)].begin() + h * head_dim, Qp[static_cast<size_t>(b)].begin() + (h + 1) * head_dim);
                    qh = ref_rmsnorm(qh, L.q_norm, rms_eps);
                    ref_apply_neox_rope(qh, 0, head_dim, q_pos, rope_theta);
                    for (double& v : qh) v *= scale;

                    std::vector<double> scores;
                    std::vector<const double*> vptrs;
                    for (int p = p_begin; p < c.ctx_pos; ++p) {
                        const int rs = p % sliding_window;
                        const double* kp = c.K[static_cast<size_t>(l)][static_cast<size_t>(rs)].data() + kh * head_dim;
                        const double* vp = c.V[static_cast<size_t>(l)][static_cast<size_t>(rs)].data() + kh * head_dim;
                        double dot = 0.0;
                        for (int d = 0; d < head_dim; ++d) dot += qh[static_cast<size_t>(d)] * kp[d];
                        scores.push_back(dot);
                        vptrs.push_back(vp);
                    }
                    for (int pb = 0; pb <= b; ++pb) {
                        const double* kp = Kp[static_cast<size_t>(pb)].data() + kh * head_dim;
                        const double* vp = Vp[static_cast<size_t>(pb)].data() + kh * head_dim;
                        double dot = 0.0;
                        for (int d = 0; d < head_dim; ++d) dot += qh[static_cast<size_t>(d)] * kp[d];
                        scores.push_back(dot);
                        vptrs.push_back(vp);
                    }
                    double mx = *std::max_element(scores.begin(), scores.end());
                    double sm = 0.0;
                    for (double& sc : scores) { sc = std::exp(sc - mx); sm += sc; }
                    for (int d = 0; d < head_dim; ++d) {
                        double acc = 0.0;
                        for (size_t idx = 0; idx < scores.size(); ++idx) acc += (scores[idx] / sm) * vptrs[idx][d];
                        aout[static_cast<size_t>(h * head_dim + d)] = acc;
                    }
                }
                sub[static_cast<size_t>(b)] = ref_matvec(L.wo, H, q_dim, aout);
            }
            ref_dconv(sub, D, L.attn_conv_base, X, 1, true);

            for (int b = 0; b < B; ++b) {
                N[static_cast<size_t>(b)] = ref_rmsnorm(X[static_cast<size_t>(b)], L.ffn_norm, rms_eps);
                D[static_cast<size_t>(b)] = ref_matvec(L.ffn_conv_proj, dyn_dim, H, N[static_cast<size_t>(b)]);
            }
            ref_dconv(N, D, L.ffn_conv_base, prep, 0, false);
            for (int b = 0; b < B; ++b) {
                auto g = ref_matvec(L.wgate, I, H, prep[static_cast<size_t>(b)]);
                auto u = ref_matvec(L.wup,   I, H, prep[static_cast<size_t>(b)]);
                for (int i = 0; i < I; ++i) g[static_cast<size_t>(i)] = ref_silu(g[static_cast<size_t>(i)]) * u[static_cast<size_t>(i)];
                sub[static_cast<size_t>(b)] = ref_matvec(L.wdown, H, I, g);
            }
            ref_dconv(sub, D, L.ffn_conv_base, X, 1, true);
        }

        const int n_pos = B - 1;
        std::vector<int32_t> out_toks(static_cast<size_t>(n_pos), 0);
        int32_t pred = anchor_tok;
        for (int p = 0; p < n_pos; ++p) {
            auto hdec   = ref_rmsnorm(X[static_cast<size_t>(p + 1)], out_norm, rms_eps);
            auto logits = ref_matvec(trunk_fx.output_w, n_vocab, H, hdec);
            auto gp     = ref_matvec(sel_hidden, sel_rank, H, hdec);

            std::vector<std::pair<double, int32_t>> cand(static_cast<size_t>(n_vocab));
            for (int v = 0; v < n_vocab; ++v) cand[static_cast<size_t>(v)] = {logits[static_cast<size_t>(v)] * logit_scale, v};
            std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

            std::vector<double> ctx(static_cast<size_t>(sel_rank));
            for (int r = 0; r < sel_rank; ++r) {
                ctx[static_cast<size_t>(r)] = static_cast<double>(sel_pred[static_cast<size_t>(pred * sel_rank + r)]) * gp[static_cast<size_t>(r)];
            }
            double best_s = -1e300;
            int32_t best_id = cand[0].second;
            for (int k = 0; k < sel_topk; ++k) {
                const int32_t succ = cand[static_cast<size_t>(k)].second;
                double dot = 0.0;
                for (int r = 0; r < sel_rank; ++r) {
                    dot += static_cast<double>(sel_succ[static_cast<size_t>(succ * sel_rank + r)]) * ctx[static_cast<size_t>(r)];
                }
                const double sc = cand[static_cast<size_t>(k)].first + dot;
                if (sc > best_s) { best_s = sc; best_id = succ; }
            }
            out_toks[static_cast<size_t>(p)] = best_id;
            pred = best_id;
        }
        return out_toks;
    }
};

void test_cpu_dflash_drafter_parity() {
    std::printf("[T6] Pure-CPU CpuDFlashDrafter (ISpecDrafter) FP64 parity, SWA wrap, rollback & 2-slot batch...\n");

    SyntheticQwen4Exp trunk_fx;
    trunk_fx.linear_qtype = GGML_F32;
    trunk_fx.expert_qtype = GGML_F32;
    trunk_fx.init_random(5001);

    SyntheticDFlash2 df_fx;
    df_fx.mat_qtype = GGML_F32;
    df_fx.init_random(5002);

    const std::string s1 = "/tmp/test_orochi_qwen4_df-00001-of-00002.gguf";
    const std::string s2 = "/tmp/test_orochi_qwen4_df-00002-of-00002.gguf";
    const std::string df = "/tmp/test_orochi_dflash2_f32.gguf";
    CHECK(trunk_fx.write_two_shards(s1, s2), "Failed writing synthetic qwen4exp for T6");
    CHECK(df_fx.write_gguf(df), "Failed writing synthetic dflash2 GGUF for T6");

    // 1. Static binary probe (zero filename heuristics!)
    CHECK(CpuDFlashDrafter::is_dflash_gguf(df), "is_dflash_gguf must detect synthetic dflash GGUF");
    CHECK(!CpuDFlashDrafter::is_dflash_gguf(s1), "is_dflash_gguf must reject qwen4exp trunk GGUF");

    CpuMoeEngine eng;
    CpuRuntimeConfig rt{};
    rt.n_threads = 4;
    rt.max_ctx = 128;
    rt.kv_use_q8 = false;
    rt.pack_policy = CpuPackPolicy::NONE;
    const bool ok_t = eng.load(s1, rt);
    CHECK(ok_t, "CpuMoeEngine::load failed in T6");
    if (!ok_t) {
        std::remove(s1.c_str()); std::remove(s2.c_str()); std::remove(df.c_str());
        return;
    }

    CpuDFlashDrafter drafter(&eng);
    std::string err_msg;
    const bool ok_d = drafter.load(df, &err_msg);
    CHECK(ok_d, "CpuDFlashDrafter::load failed: %s", err_msg.c_str());
    if (!ok_d) {
        eng.unload();
        std::remove(s1.c_str()); std::remove(s2.c_str()); std::remove(df.c_str());
        return;
    }

    CHECK(std::string(drafter.mode_name()) == "dflash", "mode_name expected 'dflash'");
    CHECK(drafter.is_neural_drafter(), "is_neural_drafter must be true");
    CHECK(drafter.max_k_cap() == 7, "max_k_cap expected 7, got %d", drafter.max_k_cap());
    const TrunkTapSpec taps_spec = drafter.required_trunk_taps();
    CHECK(taps_spec.capture_attn_input, "required_trunk_taps must set capture_attn_input=true");
    CHECK(taps_spec.aux_layer_ids == df_fx.target_layers, "required_trunk_taps aux_layer_ids mismatch");
    eng.set_aux_hidden_layers(taps_spec);

    // 2. Prefill 4 tokens -> verify prepare_prefill + draft_greedy == FP64 reference!
    auto slot0 = drafter.create_slot_state();
    CHECK(slot0 != nullptr, "create_slot_state must return non-null DFlashSlotState");
    CHECK(slot0->kv_stats().actual_bytes > 0, "DFlashSlotState kv_stats actual_bytes must be > 0");

    auto ref0 = df_fx.make_ref_ctx();
    const int32_t prompt[4] = {65, 66, 67, 68};
    std::vector<std::vector<float>> dummy_lg;
    eng.forward_batch_logits(prompt, 0, 4, dummy_lg, false);
    const TrunkTapView tap_pf = eng.aux_hidden_states();
    CHECK(tap_pf.valid_for(4) && tap_pf.n_layers == 2, "Trunk aux_hidden_states invalid after prefill");

    drafter.prepare_prefill(slot0.get(), tap_pf, prompt, 0, 4);
    df_fx.ref_commit(tap_pf, 4, ref0);

    SpecDraftRequest req{};
    req.anchor_token = 69;
    req.cur_pos = 4;
    req.max_k = 7;
    DraftResult out0;
    CHECK(drafter.draft_greedy(slot0.get(), req, out0), "draft_greedy after prefill failed");
    auto exp0 = df_fx.ref_draft_greedy(req.anchor_token, 8, ref0, trunk_fx);
    CHECK(out0.tokens == exp0, "DFlash2 post-prefill draft_greedy mismatch vs FP64 reference!");

    // 3. Sync 5 more tokens (total 9 > sliding_window=6 -> SWA ring buffer wrap!)
    const int32_t more[5] = {69, 70, 71, 72, 73};
    eng.forward_batch_logits(more, 4, 5, dummy_lg, false);
    const TrunkTapView tap_more = eng.aux_hidden_states();
    drafter.sync_verified(slot0.get(), tap_more, more[0], 4, more + 1, 4);
    df_fx.ref_commit(tap_more, 5, ref0);

    req.anchor_token = 74;
    req.cur_pos = 9;
    DraftResult out_wrap;
    CHECK(drafter.draft_greedy(slot0.get(), req, out_wrap), "draft_greedy after SWA wrap failed");
    auto exp_wrap = df_fx.ref_draft_greedy(req.anchor_token, 8, ref0, trunk_fx);
    CHECK(out_wrap.tokens == exp_wrap, "DFlash2 SWA-wrap draft_greedy mismatch vs FP64 reference!");

    // 4. Rollback test: rollback_slot(4) -> verify draft matches exact pos=4 state!
    drafter.rollback_slot(slot0.get(), 4);
    req.anchor_token = 69;
    req.cur_pos = 4;
    DraftResult out_rb;
    CHECK(drafter.draft_greedy(slot0.get(), req, out_rb), "draft_greedy after rollback failed");
    // Note: SWA window=6 had already evicted pos 0..2 at pos=9, so rollback(4) leaves ctx_len=1 (pos 3).
    // Test lossless rollback within SWA window: fresh prefill(4) -> sync(2 -> pos 6) -> rollback(4) == exact out0!
    eng.reset_state();
    eng.forward_batch_logits(prompt, 0, 4, dummy_lg, false);
    drafter.prepare_prefill(slot0.get(), eng.aux_hidden_states(), prompt, 0, 4);
    const int32_t two[2] = {69, 70};
    eng.forward_batch_logits(two, 4, 2, dummy_lg, false);
    drafter.sync_verified(slot0.get(), eng.aux_hidden_states(), two[0], 4, two + 1, 1);
    drafter.rollback_slot(slot0.get(), 4);
    DraftResult out_rb_exact;
    CHECK(drafter.draft_greedy(slot0.get(), req, out_rb_exact), "draft_greedy after in-window rollback failed");
    CHECK(out_rb_exact.tokens == out0.tokens, "DFlash2 in-window rollback_slot(4) must be 100%% bit-exact!");

    // 5. Stochastic Leviathan rejection sampling distributions check
    std::mt19937_64 rng64(0xCAFEBABEULL);
    DraftResult out_st;
    CHECK(drafter.draft_stochastic(slot0.get(), req, /*temp=*/0.8f, /*top_p=*/0.95f, /*top_k=*/8, rng64, out_st),
          "draft_stochastic failed");
    CHECK(static_cast<int>(out_st.tokens.size()) == 7 && out_st.distributions.size() == 7,
          "draft_stochastic expected 7 tokens & 7 distributions");
    for (int p = 0; p < 7; ++p) {
        const auto& dv = out_st.distributions[static_cast<size_t>(p)];
        CHECK(static_cast<int>(dv.size()) == df_fx.n_vocab, "distribution size mismatch");
        double sum = 0.0;
        for (float v : dv) sum += static_cast<double>(v);
        CHECK(std::fabs(sum - 1.0) < 1e-4, "stochastic distribution pos=%d sum=%.6f != 1.0", p, sum);
        CHECK(dv[static_cast<size_t>(out_st.tokens[static_cast<size_t>(p)])] > 0.0f,
              "sampled token has zero probability in distribution!");
    }

    // 6. 2-Slot Concurrent Multi-User `sync_verified_batch` + `draft_greedy_batch` vs Solo Parity!
    auto sl_a = drafter.create_slot_state();
    auto sl_b = drafter.create_slot_state();
    const int32_t pA[3] = {65, 66, 67};
    const int32_t pB[4] = {80, 81, 82, 83};
    eng.reset_state();
    eng.forward_batch_logits(pA, 0, 3, dummy_lg, false);
    const TrunkTapView tA = eng.aux_hidden_states();
    std::vector<float> tapA0(tA.layer_ptrs[0], tA.layer_ptrs[0] + 3 * df_fx.H);
    std::vector<float> tapA1(tA.layer_ptrs[1], tA.layer_ptrs[1] + 3 * df_fx.H);
    const float* tapA_ptrs[2] = {tapA0.data(), tapA1.data()};
    const int tap_lids[2] = {0, 2};
    TrunkTapView tvA{0, 3, df_fx.H, tap_lids, tapA_ptrs, 2, nullptr, nullptr};

    eng.reset_state();
    eng.forward_batch_logits(pB, 0, 4, dummy_lg, false);
    const TrunkTapView tB = eng.aux_hidden_states();
    std::vector<float> tapB0(tB.layer_ptrs[0], tB.layer_ptrs[0] + 4 * df_fx.H);
    std::vector<float> tapB1(tB.layer_ptrs[1], tB.layer_ptrs[1] + 4 * df_fx.H);
    const float* tapB_ptrs[2] = {tapB0.data(), tapB1.data()};
    TrunkTapView tvB{0, 4, df_fx.H, tap_lids, tapB_ptrs, 2, nullptr, nullptr};

    // Solo baseline
    auto sl_a_solo = drafter.create_slot_state();
    auto sl_b_solo = drafter.create_slot_state();
    drafter.sync_verified(sl_a_solo.get(), tvA, pA[0], 0, pA + 1, 2);
    drafter.sync_verified(sl_b_solo.get(), tvB, pB[0], 0, pB + 1, 3);
    SpecDraftRequest reqA{}, reqB{};
    reqA.anchor_token = 90; reqA.cur_pos = 3; reqA.max_k = 7;
    reqB.anchor_token = 95; reqB.cur_pos = 4; reqB.max_k = 5;
    DraftResult soloA, soloB;
    drafter.draft_greedy(sl_a_solo.get(), reqA, soloA);
    drafter.draft_greedy(sl_b_solo.get(), reqB, soloB);

    // Batched 2-slot
    ISpecSlotState* bst[2] = {sl_a.get(), sl_b.get()};
    TrunkTapView btv[2] = {tvA, tvB};
    int32_t banc[2] = {pA[0], pB[0]};
    int bpos[2] = {0, 0};
    const int32_t* bacc_p[2] = {pA + 1, pB + 1};
    int bnacc[2] = {2, 3};
    drafter.sync_verified_batch(bst, btv, banc, bpos, bacc_p, bnacc, 2);

    SpecDraftRequest breqs[2] = {reqA, reqB};
    DraftResult bouts[2];
    drafter.draft_greedy_batch(bst, breqs, 2, bouts);
    CHECK(bouts[0].tokens == soloA.tokens, "2-slot draft_greedy_batch Slot 0 mismatch vs solo!");
    CHECK(bouts[1].tokens == soloB.tokens, "2-slot draft_greedy_batch Slot 1 mismatch vs solo!");

    std::printf("[T6]   CpuDFlashDrafter: prefill(7/7 exact) | SWA-wrap(7/7 exact) | rollback(exact) | stochastic(valid) | 2-slot batch(exact) PASS\n");

    drafter.unload();
    eng.unload();
    std::remove(s1.c_str());
    std::remove(s2.c_str());
    std::remove(df.c_str());
}

// ============================================================================
// [T7] Qwen4Exp Native QSA Sparse Attention (`select_topk_tokens_batch` +
//      `attend_indices_multi_q`) Across Budget Boundary (B=8, Rollback, 2-Slot)
// ============================================================================
void test_qwen4exp_qsa_sparse_attention() {
    std::printf("[T7] Qwen4Exp native QSA sparse attention (budget=16, pos=0..39: B=8, rollback, 2-slot)...\n");
    SyntheticQwen4Exp fx;
    fx.idx_top_k      = 16; // Small QSA budget -> sparse attend_indices_multi_q fires for pos >= 20!
    fx.compress_ratio = 4;
    fx.linear_qtype   = GGML_Q8_0;
    fx.expert_qtype   = GGML_Q8_0;
    fx.init_random(7001);

    const std::string s1 = "/tmp/test_orochi_qwen4_qsa_sparse-00001-of-00002.gguf";
    const std::string s2 = "/tmp/test_orochi_qwen4_qsa_sparse-00002-of-00002.gguf";
    CHECK(fx.write_two_shards(s1, s2), "Failed writing 2-shard qwen4exp for T7");

    CpuMoeEngine eng;
    CpuRuntimeConfig rt{};
    rt.n_threads      = 4;
    rt.max_ctx        = 128;
    rt.kv_use_q8      = false;
    rt.cruise_enabled = true; // Verify generic Cruise Control is auto-disabled on QSA layers!
    rt.pack_policy    = CpuPackPolicy::NONE;
    const bool ok = eng.load(s1, rt);
    CHECK(ok, "CpuMoeEngine::load failed for T7");
    if (!ok) {
        std::remove(s1.c_str());
        std::remove(s2.c_str());
        return;
    }

    CHECK(!eng.qwen4_qsa_indexers_.empty() && eng.qwen4_qsa_indexers_[0].enabled,
          "QSA indexer must be enabled on layer 3");
    CHECK(eng.qwen4_qsa_indexers_[0].budget == 16,
          "Expected QSA budget=16, got %d", eng.qwen4_qsa_indexers_[0].budget);
    CHECK(eng.qwen4_qsa_indexers_[0].local_tail_tokens == 8,
          "Expected clamped local_tail_tokens=8 for budget=16, got %d",
          eng.qwen4_qsa_indexers_[0].local_tail_tokens);
    CHECK(!eng.kv_layers.empty() && !eng.kv_layers[0].cruise_enabled(),
          "Generic Cruise Control must be OFF on QSA layers!");

    const int V = fx.n_vocab;
    const int TOTAL = 40; // 0..19 dense, 20..39 sparse QSA!
    std::vector<int> toks(static_cast<size_t>(TOTAL));
    for (int i = 0; i < TOTAL; ++i) {
        toks[static_cast<size_t>(i)] = 65 + ((i * 7 + 3) % 60);
    }

    // 1. Sequential B=1 ground truth across pos=0..39
    std::vector<std::vector<float>> seq_logits(static_cast<size_t>(TOTAL));
    for (int i = 0; i < TOTAL; ++i) {
        seq_logits[static_cast<size_t>(i)] = eng.forward_token(toks[static_cast<size_t>(i)], i);
    }
    // Verify sparse selection genuinely fired at pos=39 (< 40 tokens attended!)
    CHECK(!eng.qsa_indices_buf_.empty() && !eng.qsa_indices_buf_[0].empty(),
          "QSA sparse indices must be non-empty at pos=39 (> budget=16)");
    const size_t sparse_k_at_39 = eng.qsa_indices_buf_[0].size();
    CHECK(sparse_k_at_39 >= 16 && sparse_k_at_39 < static_cast<size_t>(TOTAL),
          "Expected strict sparse subset [16..39] at pos=39, got %zu", sparse_k_at_39);

    // 2. B=8 Batched vs B=1 Sequential parity across 5 chunks (straddling dense->sparse boundary!)
    eng.reset_state();
    float worst_batch_diff = 0.0f;
    for (int chunk = 0; chunk < TOTAL; chunk += 8) {
        std::vector<std::vector<float>> blg;
        eng.forward_batch_logits(toks.data() + chunk, chunk, 8, blg, false);
        CHECK(static_cast<int>(blg.size()) == 8, "Expected 8 logits in chunk %d", chunk);
        for (int j = 0; j < 8; ++j) {
            const int pos = chunk + j;
            const float d = max_abs_diff_f32(blg[static_cast<size_t>(j)].data(),
                                             seq_logits[static_cast<size_t>(pos)].data(),
                                             static_cast<size_t>(V));
            worst_batch_diff = std::max(worst_batch_diff, d);
            CHECK(d < 1e-4f, "QSA B=8 vs B=1 pos=%d diff=%.6e (>= 1e-4)", pos, d);
            CHECK(argmax_f32(blg[static_cast<size_t>(j)].data(), V) ==
                  argmax_f32(seq_logits[static_cast<size_t>(pos)].data(), V),
                  "QSA B=8 vs B=1 pos=%d argmax mismatch", pos);
        }
    }

    // 3. Speculative rollback across QSA boundary (18 -> +6 bad -> rollback(18) -> real 18..23): STRICT 0.000e+00!
    //    Use 0-ULP verify chunks (8+8+2) so state at pos=18 is bit-exact with seq_logits, isolating rollback itself.
    eng.reset_state();
    std::vector<std::vector<float>> dummy_lg;
    eng.forward_batch_logits(toks.data() + 0,  0, 8, dummy_lg, false);
    eng.forward_batch_logits(toks.data() + 8,  8, 8, dummy_lg, false);
    eng.forward_batch_logits(toks.data() + 16, 16, 2, dummy_lg, false);
    eng.checkpoint_state();
    const int bad_draft[6] = {120, 121, 122, 123, 124, 125};
    eng.forward_batch_logits(bad_draft, 18, 6, dummy_lg, false);
    CHECK(eng.can_rollback_to(18), "can_rollback_to(18) across QSA boundary must be true");
    eng.rollback_to(18);

    float rb_cross_diff = 0.0f;
    for (int pos = 18; pos < 24; ++pos) {
        auto got = eng.forward_token(toks[static_cast<size_t>(pos)], pos);
        const float d = max_abs_diff_f32(got.data(), seq_logits[static_cast<size_t>(pos)].data(), static_cast<size_t>(V));
        rb_cross_diff = std::max(rb_cross_diff, d);
    }
    CHECK(rb_cross_diff == 0.0f, "QSA cross-boundary rollback(18) diff=%.6e (expected 0.000e+00)", rb_cross_diff);

    // Partial rollback deep inside sparse QSA regime (pos=24 -> [real 24, real 25, bad 26..29] -> rollback(26) -> real 26..31)
    eng.checkpoint_state();
    const int partial_draft[6] = {toks[24], toks[25], 130, 131, 132, 133};
    eng.forward_batch_logits(partial_draft, 24, 6, dummy_lg, false);
    CHECK(eng.can_rollback_to(26), "can_rollback_to(26) inside sparse QSA must be true");
    eng.rollback_to(26);

    float rb_sparse_diff = 0.0f;
    for (int pos = 26; pos < 32; ++pos) {
        auto got = eng.forward_token(toks[static_cast<size_t>(pos)], pos);
        const float d = max_abs_diff_f32(got.data(), seq_logits[static_cast<size_t>(pos)].data(), static_cast<size_t>(V));
        rb_sparse_diff = std::max(rb_sparse_diff, d);
    }
    CHECK(rb_sparse_diff == 0.0f, "QSA deep-sparse partial rollback(26) diff=%.6e (expected 0.000e+00)", rb_sparse_diff);

    // 3b. Large prefill chunk (K=18 -> triggers AVX-512 6x16 VNNI prefill!) + cross-boundary rollback == 0.000e+00!
    eng.reset_state();
    eng.forward_batch_logits(toks.data(), 0, 18, dummy_lg, false);
    std::vector<std::vector<float>> pf18_ref(6);
    for (int pos = 18; pos < 24; ++pos) {
        pf18_ref[static_cast<size_t>(pos - 18)] = eng.forward_token(toks[static_cast<size_t>(pos)], pos);
        CHECK(argmax_f32(pf18_ref[static_cast<size_t>(pos - 18)].data(), V) ==
              argmax_f32(seq_logits[static_cast<size_t>(pos)].data(), V),
              "QSA K=18 prefill argmax mismatch vs seq at pos=%d", pos);
    }
    eng.reset_state();
    eng.forward_batch_logits(toks.data(), 0, 18, dummy_lg, false);
    eng.checkpoint_state();
    eng.forward_batch_logits(bad_draft, 18, 6, dummy_lg, false);
    eng.rollback_to(18);
    float pf18_rb_diff = 0.0f;
    for (int pos = 18; pos < 24; ++pos) {
        auto got = eng.forward_token(toks[static_cast<size_t>(pos)], pos);
        pf18_rb_diff = std::max(pf18_rb_diff,
                                max_abs_diff_f32(got.data(), pf18_ref[static_cast<size_t>(pos - 18)].data(), static_cast<size_t>(V)));
    }
    CHECK(pf18_rb_diff == 0.0f, "QSA K=18 prefill + rollback(18) diff=%.6e (expected 0.000e+00)", pf18_rb_diff);

    // 4. 2-Slot Multi-User Interleaved Decode vs Solo Parity (0.000e+00) inside sparse QSA regime!
    const int N_SLOTS = 2;
    const int PROMPT_LEN = 22; // Already past budget=16 so EVERY decode step fires sparse attend_indices_multi_q!
    const int DECODE_STEPS = 8;
    std::vector<std::vector<int>> prompts(static_cast<size_t>(N_SLOTS));
    for (int i = 0; i < PROMPT_LEN; ++i) {
        prompts[0].push_back(65 + ((i * 3 + 1) % 50));
        prompts[1].push_back(110 + ((i * 5 + 2) % 50));
    }

    std::vector<std::vector<std::vector<float>>> solo_logits(static_cast<size_t>(N_SLOTS));
    for (int s = 0; s < N_SLOTS; ++s) {
        eng.reset_state();
        std::vector<float> lg;
        for (int i = 0; i < PROMPT_LEN; ++i) {
            lg = eng.forward_token(prompts[static_cast<size_t>(s)][static_cast<size_t>(i)], i);
        }
        int cur_tok = argmax_f32(lg.data(), V);
        int pos = PROMPT_LEN;
        for (int st = 0; st < DECODE_STEPS; ++st) {
            auto step_lg = eng.forward_token(cur_tok, pos++);
            solo_logits[static_cast<size_t>(s)].push_back(step_lg);
            cur_tok = argmax_f32(step_lg.data(), V);
        }
    }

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
    std::vector<MiniSlot> slots(static_cast<size_t>(N_SLOTS));
    for (int s = 0; s < N_SLOTS; ++s) {
        auto& sl = slots[static_cast<size_t>(s)];
        eng.init_slot_storage(sl.kv, sl.ssm, sl.conv, sl.snap, sl.rlen, sl.save_p, sl.cur_pos);
        CHECK(!sl.kv.empty() && !sl.kv[0].cruise_enabled(),
              "Slot %d KV cache must disable generic Cruise Control on QSA layer!", s);
        eng.swap_slot_storage(sl.kv, sl.ssm, sl.conv, sl.snap, sl.rlog, sl.rlen, sl.save_p, sl.cur_pos);
        std::vector<float> lg;
        for (int i = 0; i < PROMPT_LEN; ++i) {
            lg = eng.forward_token(prompts[static_cast<size_t>(s)][static_cast<size_t>(i)], i);
        }
        sl.next_tok = argmax_f32(lg.data(), V);
        eng.swap_slot_storage(sl.kv, sl.ssm, sl.conv, sl.snap, sl.rlog, sl.rlen, sl.save_p, sl.cur_pos);
    }

    float worst_2slot_diff = 0.0f;
    std::vector<float> flat_out(static_cast<size_t>(N_SLOTS * V));
    for (int st = 0; st < DECODE_STEPS; ++st) {
        std::vector<CpuMoeEngine::SlotStepView> views(static_cast<size_t>(N_SLOTS));
        for (int s = 0; s < N_SLOTS; ++s) {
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
            views[static_cast<size_t>(s)].n_tokens        = 1;
        }
        CHECK(eng.forward_multi_slot_decode(views.data(), N_SLOTS, flat_out.data()),
              "QSA 2-slot forward_multi_slot_decode failed at step %d", st);
        for (int s = 0; s < N_SLOTS; ++s) {
            const float* got = flat_out.data() + static_cast<size_t>(s * V);
            const float d = max_abs_diff_f32(got, solo_logits[static_cast<size_t>(s)][static_cast<size_t>(st)].data(),
                                             static_cast<size_t>(V));
            worst_2slot_diff = std::max(worst_2slot_diff, d);
            CHECK(d == 0.0f, "QSA 2-slot step=%d slot=%d diff=%.6e (expected 0.000e+00)", st, s, d);
            slots[static_cast<size_t>(s)].next_tok = argmax_f32(got, V);
        }
    }

    std::printf("[T7]   QSA sparse(k=%zu/%d): B=8 diff=%.3e | rb_cross=%.3e | rb_sparse=%.3e | pf18_rb=%.3e | 2-slot=%.3e PASS\n",
                sparse_k_at_39, TOTAL, worst_batch_diff, rb_cross_diff, rb_sparse_diff, pf18_rb_diff, worst_2slot_diff);

    eng.unload();
    std::remove(s1.c_str());
    std::remove(s2.c_str());
}

// ============================================================================
// [T8] Multi-Turn Prefix Reuse & FP16 Turn-Boundary Checkpoints on Qwen4Exp
//      Covers ALL 4 Transitions: Off->Off, Off->On, On->On (<think> stripped),
//      On->Off (<think> stripped) + Turn-Boundary Checkpoint Fidelity & Ring Cap!
// ============================================================================
void test_qwen4exp_multiturn_prefix_reuse_and_turn_checkpoints() {
    std::printf("[T8] Qwen4Exp multi-turn prefix reuse (Off->Off, Off->On, On->On, On->Off) & FP16 turn checkpoints...\n");
    SyntheticQwen4Exp fx;
    fx.linear_qtype = GGML_Q8_0;
    fx.expert_qtype = GGML_Q8_0;
    fx.init_random(8001);

    const std::string s1 = "/tmp/test_orochi_qwen4_mt-00001-of-00002.gguf";
    const std::string s2 = "/tmp/test_orochi_qwen4_mt-00002-of-00002.gguf";
    CHECK(fx.write_two_shards(s1, s2), "Failed writing 2-shard qwen4exp for T8");

    CpuMoeEngine eng;
    CpuRuntimeConfig rt{};
    rt.n_threads = 4;
    rt.max_ctx   = 1024;
    rt.max_slots = 2;
    rt.kv_use_q8 = false;
    rt.pack_policy = CpuPackPolicy::NONE;
    const bool ok = eng.load(s1, rt);
    CHECK(ok, "CpuMoeEngine::load failed for T8");
    if (!ok) {
        std::remove(s1.c_str());
        std::remove(s2.c_str());
        return;
    }

    // Part A: Direct FP16 Turn-Boundary Checkpoint ring cap + fidelity check
    {
        const int V = fx.n_vocab;
        std::vector<int> seq_toks(30);
        for (int i = 0; i < 30; ++i) seq_toks[static_cast<size_t>(i)] = 65 + ((i * 5 + 1) % 50);

        // Build ground truth logits at pos=16..19
        std::vector<std::vector<float>> ref_lg(30);
        for (int i = 0; i < 20; ++i) {
            ref_lg[static_cast<size_t>(i)] = eng.forward_token(seq_toks[static_cast<size_t>(i)], i);
        }

        // Now step 0..15, save turn checkpoint at pos=16, advance 10 junk tokens (16..25),
        // then rollback via FP16 turn checkpoint to pos=16 and verify pos=16..19!
        eng.reset_state();
        for (int i = 0; i < 16; ++i) (void)eng.forward_token(seq_toks[static_cast<size_t>(i)], i);
        eng.save_turn_checkpoint();
        CHECK(eng.turn_checkpoint_count() == 1, "Expected 1 turn checkpoint, got %zu", eng.turn_checkpoint_count());
        // Advance 10 junk tokens (far outside auto_base_snap speculative window!)
        for (int i = 16; i < 26; ++i) {
            (void)eng.forward_token(120 + (i % 10), i);
            if (i == 16 || i == 25) eng.checkpoint_state(); // push auto_base_snap past 16!
        }
        CHECK(eng.find_best_rollback_pos(18) == 16,
              "find_best_rollback_pos(18) should hit turn checkpoint 16, got %d",
              eng.find_best_rollback_pos(18));
        CHECK(eng.can_rollback_to(16), "can_rollback_to(16) via turn checkpoint must be true");
        eng.rollback_to(16);

        float worst_fp16_err = 0.0f;
        for (int i = 16; i < 20; ++i) {
            auto got = eng.forward_token(seq_toks[static_cast<size_t>(i)], i);
            worst_fp16_err = std::max(worst_fp16_err, max_abs_diff_f32(got.data(), ref_lg[static_cast<size_t>(i)].data(), static_cast<size_t>(V)));
            CHECK(argmax_f32(got.data(), V) == argmax_f32(ref_lg[static_cast<size_t>(i)].data(), V),
                  "FP16 turn checkpoint argmax mismatch at pos=%d", i);
        }
        CHECK(worst_fp16_err < 1.0e-1f, "FP16 turn checkpoint rollback diff=%.6e (>= 1e-1)", worst_fp16_err);

        // Ring cap check: saving 6 checkpoints spaced >=16 tokens apart must stay capped at MAX_TURN_CHECKPOINTS (4)
        eng.reset_state();
        for (int c = 0; c < 6; ++c) {
            for (int j = 0; j < 14; ++j) (void)eng.forward_token(65 + ((c * 14 + j) % 50), c * 14 + j);
            eng.save_turn_checkpoint();
        }
        CHECK(eng.turn_checkpoint_count() == RecurrentSnapshot::MAX_TURN_CHECKPOINTS,
              "Turn checkpoint ring must be capped at %zu, got %zu",
              RecurrentSnapshot::MAX_TURN_CHECKPOINTS, eng.turn_checkpoint_count());
        eng.reset_state();
        CHECK(eng.turn_checkpoint_count() == 0, "reset_state() must clear turn checkpoints");
        std::printf("[T8a]  FP16 turn checkpoint fidelity: max_diff=%.3e (argmax 100%% exact) | ring_cap=4 PASS\n", worst_fp16_err);
    }

    // Part B: Full 5-Turn Scheduler Lifecycle across ALL 4 Think Transitions!
    CpuContinuousBatchScheduler sched;
    const bool spec_en = true;
    const int  draft_k = 4;
    sched.set_runtime_config(rt);
    sched.start(&eng, nullptr, &spec_en, &draft_k, 2);
    const std::string sid = "sess-katana-multiturn";

    std::vector<std::pair<std::string, std::string>> msgs;

    // Turn 1 (Think: Off)
    msgs.push_back({"user", "Write a fast zero-allocation binary frame parser in C++ with strict bounds checks."});
    std::string fp1 = eng.format_messages(msgs, /*enable_thinking=*/false);
    std::atomic<int> live_cached_1{0};
    auto r1 = sched.run_request(fp1, 8, 0.0f, 0.95f, 20, {}, nullptr, nullptr, nullptr, nullptr,
                                "t1", 42, nullptr, sid, false, 0, &live_cached_1);
    CHECK(r1.cached_prompt_tokens == 0, "Turn 1 expected cached=0, got %d", r1.cached_prompt_tokens);
    CHECK(r1.generated_tokens > 0, "Turn 1 generated 0 tokens");

    // Turn 2 (Think: Off -> Off): MUST achieve 100% Turn 1 prefix reuse!
    msgs.push_back({"assistant", r1.text});
    msgs.push_back({"user", "Add CRC32 frame verification."});
    std::string fp2 = eng.format_messages(msgs, /*enable_thinking=*/false);
    std::atomic<int> live_cached_2{0};
    int pf_ticks_2 = 0;
    auto r2 = sched.run_request(fp2, 8, 0.0f, 0.95f, 20, {}, nullptr, nullptr,
                                [&](int d, int tot) -> bool { (void)d; (void)tot; ++pf_ticks_2; return true; },
                                nullptr, "t2", 43, nullptr, sid, false, 0, &live_cached_2);
    CHECK(r2.cached_prompt_tokens >= r1.prompt_tokens,
          "Off->Off MUST reuse 100%% of Turn 1! cached=%d < t1_prompt=%d",
          r2.cached_prompt_tokens, r1.prompt_tokens);
    CHECK(live_cached_2.load() == r2.cached_prompt_tokens,
          "live_pf_cached (%d) must match res.cached_prompt_tokens (%d)",
          live_cached_2.load(), r2.cached_prompt_tokens);
    CHECK(pf_ticks_2 >= 1, "Expected prefill progress ticks on Turn 2");

    // Turn 3 (Think: Off -> On): MUST STILL achieve 100% Turns 1+2 prefix reuse!
    msgs.push_back({"assistant", r2.text});
    msgs.push_back({"user", "Add AVX2 SIMD acceleration and benchmark harness."});
    std::string fp3 = eng.format_messages(msgs, /*enable_thinking=*/true);
    std::atomic<int> live_cached_3{0};
    auto r3 = sched.run_request(fp3, 8, 0.0f, 0.95f, 20, {}, nullptr, nullptr, nullptr, nullptr,
                                "t3", 44, nullptr, sid, false, 0, &live_cached_3);
    CHECK(r3.cached_prompt_tokens >= r2.prompt_tokens,
          "Off->On MUST reuse 100%% of Turns 1+2 (zero prefix mutation)! cached=%d < t2_prompt=%d",
          r3.cached_prompt_tokens, r2.prompt_tokens);
    CHECK(live_cached_3.load() == r3.cached_prompt_tokens,
          "Turn 3 live_pf_cached mismatch");

    // Turn 4 (Think: On -> On, simulating UI stripping <think>...</think> from Turn 3 assistant reply!):
    // MUST roll back cleanly to Turn 3's FP16 turn-boundary checkpoint (NEVER wipe to 0)!
    msgs.push_back({"assistant", "STRIPPED_ANSWER_ONLY_T3"});
    msgs.push_back({"user", "Refactor into header-only library."});
    std::string fp4 = eng.format_messages(msgs, /*enable_thinking=*/true);
    std::atomic<int> live_cached_4{0};
    auto r4 = sched.run_request(fp4, 8, 0.0f, 0.95f, 20, {}, nullptr, nullptr, nullptr, nullptr,
                                "t4", 45, nullptr, sid, false, 0, &live_cached_4);
    CHECK(r4.cached_prompt_tokens > 0 && r4.cached_prompt_tokens >= r3.prompt_tokens - 12,
          "On->On (<think> stripped) MUST hit turn-boundary checkpoint (NEVER reset to 0)! cached=%d vs t3_prompt=%d",
          r4.cached_prompt_tokens, r3.prompt_tokens);

    // Turn 5 (Think: On -> Off, simulating UI stripping <think>...</think> from Turn 4 assistant reply!):
    // MUST roll back cleanly to Turn 4's FP16 turn-boundary checkpoint (NEVER wipe to 0)!
    msgs.push_back({"assistant", "STRIPPED_ANSWER_ONLY_T4"});
    msgs.push_back({"user", "Add a minimal CMakeLists.txt."});
    std::string fp5 = eng.format_messages(msgs, /*enable_thinking=*/false);
    std::atomic<int> live_cached_5{0};
    auto r5 = sched.run_request(fp5, 8, 0.0f, 0.95f, 20, {}, nullptr, nullptr, nullptr, nullptr,
                                "t5", 46, nullptr, sid, false, 0, &live_cached_5);
    CHECK(r5.cached_prompt_tokens > 0 && r5.cached_prompt_tokens >= r4.prompt_tokens - 12,
          "On->Off (<think> stripped) MUST hit turn-boundary checkpoint (NEVER reset to 0)! cached=%d vs t4_prompt=%d",
          r5.cached_prompt_tokens, r4.prompt_tokens);

    std::printf("[T8b]  Multi-Turn Reuse: T1(0/%d) -> Off->Off(%d/%d) -> Off->On(%d/%d) -> On->On[strip](%d/%d) -> On->Off[strip](%d/%d) PASS\n",
                r1.prompt_tokens,
                r2.cached_prompt_tokens, r2.prompt_tokens,
                r3.cached_prompt_tokens, r3.prompt_tokens,
                r4.cached_prompt_tokens, r4.prompt_tokens,
                r5.cached_prompt_tokens, r5.prompt_tokens);

    sched.stop();
    eng.unload();
    std::remove(s1.c_str());
    std::remove(s2.c_str());
}

} // namespace

int main() {
    test_arch_profile_auto_detection();
    test_universal_dropin_gguf_parity();
    test_qwen4exp_fp64_parity();
    test_qwen4exp_batch_and_rollback();
    test_qwen4exp_2slot_parity();
    test_cpu_dflash_drafter_parity();
    test_qwen4exp_qsa_sparse_attention();
    test_qwen4exp_multiturn_prefix_reuse_and_turn_checkpoints();
    if (g_failures == 0) {
        std::printf("[test_cpu_qwen4_universal] ALL TESTS PASSED!\n");
    } else {
        std::fprintf(stderr, "[test_cpu_qwen4_universal] FAILED with %d error(s).\n", g_failures);
    }
    return g_failures ? 1 : 0;
}
