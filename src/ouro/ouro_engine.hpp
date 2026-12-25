#pragma once
// ouro_engine.hpp — Pure Vulkan 1.2 Compute Engine for Ouro-2.6B LoopLM (0% CUDA · 0% Python)
// Architecture: 48 shared Transformer layers x 4 Universal Transformer (UT) loops = 192 effective layers.
//   - Sandwich RMSNorm (input_layernorm + input_layernorm_2, post_attention_layernorm + post_attention_layernorm_2)
//   - Post-loop model.norm feeding into next UT step + per-step early_exit_gate PDF
//   - Loop-Aware 4D KV Cache (192 KV layers: kv_layer = ut * 48 + layer_idx)
//     K = Q8_Snorm (33 u32/head, or Q4_1 when max_ctx > 4608), V = Q4_1 (20 u32/head)
//   - Asymmetric Q4_1 GPU weights (20B/32, ~1.44 GiB VRAM) -> <= 4.0 GiB total VRAM at max_ctx=4096
//   - Host-resident BF16 lm_head [49152, 2048] with AVX-512/AVX2 multi-threaded matvec + zero-copy pointer export
//   - Live EphemeralTTT hook (`live_delta_hook`) & batched 4-tap BF16 extractor (`extract_sequence_taps`)

#include "../bpe_tokenizer.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace orochi::ouro {

struct StepTelemetry {
    int exit_step = 4;        // 1..4 (1-indexed UT loop selected by early_exit_gate)
    float exit_probs[4] = {}; // Exit PDF p[0..3] summing to 1.0
    float max_logit = 0.0f;
};

namespace detail {

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u); // NaN
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// IEEE-754 float32 <-> float16 matching GLSL packHalf2x16 / unpackHalf2x16
static inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_m = (mant + (1u << (shift - 1u))) >> shift;
        return (uint16_t)(sign | half_m);
    } else if (exp >= 31) {
        if (((x >> 23) & 0xFFu) == 0xFFu && mant != 0u) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7BFFu); // clamp to max finite fp16
    }
    uint32_t round_bit = (mant + 0x1000u) >> 13;
    if (round_bit >= 0x400u) {
        round_bit = 0u;
        ++exp;
        if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | round_bit);
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            exp = 1u;
            while ((mant & 0x400u) == 0u) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline void quantize_row_bf16_to_q4_1(const uint16_t* src, uint32_t* dst, int K) {
    const int nb = K >> 5;
    float w[32];
    for (int b = 0; b < nb; ++b) {
        const uint16_t* s = src + b * 32;
        float mn = bf16_to_f32(s[0]);
        float mx = mn;
        w[0] = mn;
        for (int j = 1; j < 32; ++j) {
            float v = bf16_to_f32(s[j]);
            w[j] = v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        float d = (mx - mn) / 15.0f;
        uint16_t d16 = f32_to_f16(d);
        uint16_t m16 = f32_to_f16(mn);
        float d_eff = f16_to_f32(d16);
        float m_eff = f16_to_f32(m16);
        float inv_d = (d_eff > 1e-12f) ? (1.0f / d_eff) : 0.0f;

        uint32_t* out = dst + b * 5;
        out[0] = (uint32_t)d16 | ((uint32_t)m16 << 16);
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t pk = 0u;
            for (int j = 0; j < 8; ++j) {
                float qf = (w[wi * 8 + j] - m_eff) * inv_d;
                int qi = (int)std::lrintf(qf);
                if (qi < 0) qi = 0;
                if (qi > 15) qi = 15;
                pk |= ((uint32_t)qi << (j * 4));
            }
            out[1 + wi] = pk;
        }
    }
}

static inline uint64_t fnv1a_update(uint64_t h, const void* data, size_t nbytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// Persistent lightweight thread pool for parallel quantization and AVX-512 LM head
class ThreadPool {
public:
    ThreadPool() = default;
    ~ThreadPool() { shutdown(); }

    void init(int n_threads) {
        shutdown();
        if (n_threads <= 0) {
            int hw = (int)std::thread::hardware_concurrency();
            n_threads = std::max(1, std::min(hw, 16));
        }
        n_threads_ = n_threads;
        stop_ = false;
        gen_ = 0;
        workers_.reserve((size_t)(n_threads_ - 1));
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
        workers_.clear();
        n_threads_ = 1;
    }

    int num_threads() const { return n_threads_; }

    template <typename Fn>
    void parallel_for(int count, Fn&& fn) {
        if (count <= 0) return;
        if (n_threads_ <= 1 || count < n_threads_) {
            fn(0, count);
            return;
        }
        std::function<void(int, int)> task = [&](int tid, int nt) {
            int start = (int)((int64_t)count * tid / nt);
            int end   = (int)((int64_t)count * (tid + 1) / nt);
            if (start < end) fn(start, end);
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = &task;
            done_count_.store(0, std::memory_order_relaxed);
            ++gen_;
        }
        cv_.notify_all();
        task(0, n_threads_);
        int expected = n_threads_ - 1;
        while (done_count_.load(std::memory_order_acquire) < expected) {
            std::this_thread::yield();
        }
        cur_fn_ = nullptr;
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        for (;;) {
            std::function<void(int, int)>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_ != my_gen; });
                my_gen = gen_;
                if (stop_) return;
                fn = cur_fn_;
            }
            if (fn) (*fn)(tid, n_threads_);
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    std::function<void(int, int)>* cur_fn_ = nullptr;
    std::atomic<int> done_count_{0};
};

// Minimal zero-dependency memory-mapped Safetensors reader
struct TensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset_begin = 0;
    uint64_t offset_end = 0;
};

class SafetensorsMmap {
public:
    ~SafetensorsMmap() { close(); }

    bool open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 16) { close(); return false; }
        file_size_ = (size_t)st.st_size;
        mapped_ = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped_ == MAP_FAILED) { mapped_ = nullptr; close(); return false; }
        const uint8_t* base = static_cast<const uint8_t*>(mapped_);
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        if (8 + hdr_len > file_size_) { close(); return false; }
        data_base_ = base + 8 + hdr_len;
        data_size_ = file_size_ - (8 + hdr_len);
        std::string hdr(reinterpret_cast<const char*>(base + 8), (size_t)hdr_len);
        return parse_header(hdr);
    }

    void close() {
        if (mapped_) { ::munmap(mapped_, file_size_); mapped_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        file_size_ = 0;
        data_base_ = nullptr;
        data_size_ = 0;
        tensors_.clear();
    }

    const TensorMeta* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return (it != tensors_.end()) ? &it->second : nullptr;
    }

    const uint16_t* bf16_ptr(const std::string& name, size_t expected_elems) const {
        const TensorMeta* tm = find(name);
        if (!tm) {
            std::fprintf(stderr, "[OURO ERR] Missing tensor: %s\n", name.c_str());
            return nullptr;
        }
        if (tm->offset_end > data_size_ || tm->offset_end < tm->offset_begin) {
            std::fprintf(stderr, "[OURO ERR] Out-of-range tensor offsets for %s\n", name.c_str());
            return nullptr;
        }
        size_t bytes = (size_t)(tm->offset_end - tm->offset_begin);
        if (bytes != expected_elems * 2) {
            std::fprintf(stderr, "[OURO ERR] Tensor %s byte size mismatch: got %zu, expected %zu\n",
                         name.c_str(), bytes, expected_elems * 2);
            return nullptr;
        }
        return reinterpret_cast<const uint16_t*>(data_base_ + tm->offset_begin);
    }

private:
    static void skip_ws(const std::string& s, size_t& p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    }

    static bool read_str(const std::string& s, size_t& p, std::string& out) {
        skip_ws(s, p);
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\' && p < s.size()) { out.push_back(s[p++]); }
            else { out.push_back(c); }
        }
        return false;
    }

    static void skip_value(const std::string& s, size_t& p) {
        skip_ws(s, p);
        if (p >= s.size()) return;
        if (s[p] == '"') { std::string tmp; read_str(s, p, tmp); return; }
        if (s[p] == '{' || s[p] == '[') {
            char open_c = s[p++], close_c = (open_c == '{') ? '}' : ']';
            int depth = 1;
            while (p < s.size() && depth > 0) {
                if (s[p] == '"') { std::string tmp; read_str(s, p, tmp); continue; }
                if (s[p] == open_c) ++depth;
                else if (s[p] == close_c) --depth;
                ++p;
            }
            return;
        }
        while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']') ++p;
    }

    bool parse_header(const std::string& s) {
        size_t p = 0;
        skip_ws(s, p);
        if (p >= s.size() || s[p] != '{') return false;
        ++p;
        while (p < s.size()) {
            skip_ws(s, p);
            if (p >= s.size() || s[p] == '}') break;
            if (s[p] == ',') { ++p; continue; }
            std::string key;
            if (!read_str(s, p, key)) return false;
            skip_ws(s, p);
            if (p < s.size() && s[p] == ':') ++p;
            skip_ws(s, p);
            if (key == "__metadata__" || p >= s.size() || s[p] != '{') {
                skip_value(s, p);
                continue;
            }
            ++p; // '{'
            TensorMeta meta;
            while (p < s.size()) {
                skip_ws(s, p);
                if (p >= s.size() || s[p] == '}') { ++p; break; }
                if (s[p] == ',') { ++p; continue; }
                std::string fkey;
                if (!read_str(s, p, fkey)) return false;
                skip_ws(s, p);
                if (p < s.size() && s[p] == ':') ++p;
                skip_ws(s, p);
                if (fkey == "dtype") {
                    read_str(s, p, meta.dtype);
                } else if (fkey == "shape" && p < s.size() && s[p] == '[') {
                    ++p;
                    while (p < s.size()) {
                        skip_ws(s, p);
                        if (s[p] == ']') { ++p; break; }
                        if (s[p] == ',') { ++p; continue; }
                        char* ep = nullptr;
                        int64_t v = std::strtoll(s.c_str() + p, &ep, 10);
                        if (ep == s.c_str() + p) break;
                        meta.shape.push_back(v);
                        p = (size_t)(ep - s.c_str());
                    }
                } else if (fkey == "data_offsets" && p < s.size() && s[p] == '[') {
                    ++p;
                    skip_ws(s, p);
                    char* ep = nullptr;
                    meta.offset_begin = std::strtoull(s.c_str() + p, &ep, 10);
                    p = (size_t)(ep - s.c_str());
                    skip_ws(s, p); if (p < s.size() && s[p] == ',') ++p;
                    skip_ws(s, p);
                    meta.offset_end = std::strtoull(s.c_str() + p, &ep, 10);
                    p = (size_t)(ep - s.c_str());
                    while (p < s.size() && s[p] != ']') ++p;
                    if (p < s.size()) ++p;
                } else {
                    skip_value(s, p);
                }
            }
            tensors_.emplace(std::move(key), std::move(meta));
        }
        return !tensors_.empty();
    }

    int fd_ = -1;
    void* mapped_ = nullptr;
    size_t file_size_ = 0;
    const uint8_t* data_base_ = nullptr;
    size_t data_size_ = 0;
    std::unordered_map<std::string, TensorMeta> tensors_;
};

// Fast 4-row unrolled AVX-512 / AVX2 / Scalar BF16 GEMV for lm_head: logits[r] = dot(W_bf16[r], h)
static inline void bf16_gemv_rows(const uint16_t* W, const float* h, float* logits, int r0, int r1, int H) {
#if defined(__AVX512F__)
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint16_t* w0 = W + (size_t)(r + 0) * (size_t)H;
        const uint16_t* w1 = W + (size_t)(r + 1) * (size_t)H;
        const uint16_t* w2 = W + (size_t)(r + 2) * (size_t)H;
        const uint16_t* w3 = W + (size_t)(r + 3) * (size_t)H;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= H; i += 16) {
            __m512 hv = _mm512_loadu_ps(h + i);
            __m512 wf0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i))), 16));
            __m512 wf1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i))), 16));
            __m512 wf2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + i))), 16));
            __m512 wf3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + i))), 16));
            a0 = _mm512_fmadd_ps(wf0, hv, a0);
            a1 = _mm512_fmadd_ps(wf1, hv, a1);
            a2 = _mm512_fmadd_ps(wf2, hv, a2);
            a3 = _mm512_fmadd_ps(wf3, hv, a3);
        }
        logits[r + 0] = _mm512_reduce_add_ps(a0);
        logits[r + 1] = _mm512_reduce_add_ps(a1);
        logits[r + 2] = _mm512_reduce_add_ps(a2);
        logits[r + 3] = _mm512_reduce_add_ps(a3);
    }
    for (; r < r1; ++r) {
        const uint16_t* wr = W + (size_t)r * (size_t)H;
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 32 <= H; i += 32) {
            __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + i));
            __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + i + 16));
            __m512 wf0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b0), 16));
            __m512 wf1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b1), 16));
            acc0 = _mm512_fmadd_ps(wf0, _mm512_loadu_ps(h + i), acc0);
            acc1 = _mm512_fmadd_ps(wf1, _mm512_loadu_ps(h + i + 16), acc1);
        }
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        for (; i < H; ++i) sum += bf16_to_f32(wr[i]) * h[i];
        logits[r] = sum;
    }
#elif defined(__AVX2__)
    for (int r = r0; r < r1; ++r) {
        const uint16_t* wr = W + (size_t)r * (size_t)H;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= H; i += 16) {
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + i));
            __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + i + 8));
            __m256 wf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
            __m256 wf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
            acc0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(h + i), acc0);
            acc1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(h + i + 8), acc1);
        }
        __m256 s8 = _mm256_add_ps(acc0, acc1);
        __m128 lo = _mm256_castps256_ps128(s8);
        __m128 hi = _mm256_extractf128_ps(s8, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 sh = _mm_movehdup_ps(s4);
        __m128 s2 = _mm_add_ps(s4, sh);
        __m128 s1 = _mm_add_ss(s2, _mm_movehl_ps(sh, s2));
        float sum = _mm_cvtss_f32(s1);
        for (; i < H; ++i) sum += bf16_to_f32(wr[i]) * h[i];
        logits[r] = sum;
    }
#else
    for (int r = r0; r < r1; ++r) {
        const uint16_t* wr = W + (size_t)r * (size_t)H;
        float sum = 0.0f;
        for (int i = 0; i < H; ++i) sum += bf16_to_f32(wr[i]) * h[i];
        logits[r] = sum;
    }
#endif
}

} // namespace detail

class OuroVulkanEngine {
public:
    using StepTelemetry = ::orochi::ouro::StepTelemetry;

    // Exact Ouro-2.6B architecture constants
    static constexpr int H = 2048;
    static constexpr int I = 5632;
    static constexpr int L = 48;
    static constexpr int N_HEADS = 16;
    static constexpr int HEAD_DIM = 128;
    static constexpr int VOCAB = 49152;
    static constexpr int TOTAL_UT = 4;
    static constexpr int KV_LAYERS = L * TOTAL_UT; // 192
    static constexpr int CHUNK_B = 128;
    static constexpr float RMS_EPS = 1e-6f;
    static constexpr double ROPE_THETA = 1000000.0;

    static constexpr int TOK_EOS_EOT = 0;       // <|endoftext|>
    static constexpr int TOK_IM_START = 1;      // <|im_start|>
    static constexpr int TOK_IM_END = 2;        // <|im_end|>
    static constexpr int TOK_THINK_OPEN = 3;    // <think>
    static constexpr int TOK_THINK_CLOSE = 4;   // </think>

    // Activation scratch buffer offsets (all multiples of 4096 floats -> 100% vec4 aligned)
    static constexpr uint32_t ACT_H    = 0u;
    static constexpr uint32_t ACT_X    = ACT_H    + CHUNK_B * H;        // 131072
    static constexpr uint32_t ACT_QKV  = ACT_X    + CHUNK_B * H;        // 262144
    static constexpr uint32_t ACT_ATTN = ACT_QKV  + CHUNK_B * (3 * H);  // 655360
    static constexpr uint32_t ACT_GU   = ACT_ATTN + CHUNK_B * H;        // 786432
    static constexpr uint32_t ACT_MLP  = ACT_GU   + CHUNK_B * (2 * I);  // 1507328
    static constexpr uint32_t ACT_OUT  = ACT_MLP  + CHUNK_B * I;        // 1867776
    static constexpr uint32_t ACT_TOTAL_FLOATS = ACT_OUT + CHUNK_B * H; // 1998848 (~7.63 MiB)

    // Live EphemeralTTT hook: receives [4 * 2048] post-norm UT taps + pos, writes [2048] residual delta_h
    std::function<void(const float* taps_4xH, int pos, float* out_delta_h)> live_delta_hook;

    OuroVulkanEngine() = default;
    ~OuroVulkanEngine() { shutdown(); }

    OuroVulkanEngine(const OuroVulkanEngine&) = delete;
    OuroVulkanEngine& operator=(const OuroVulkanEngine&) = delete;

    // -------------------------------------------------------------------------
    // Public metadata & Vulkan handle exports
    // -------------------------------------------------------------------------
    double vram_gib() const { return (double)allocated_vram_bytes_ / (1024.0 * 1024.0 * 1024.0); }
    int max_ctx() const { return max_ctx_; }
    int hidden_size() const { return H; }
    int vocab_size() const { return VOCAB; }
    int num_ut_steps() const { return TOTAL_UT; }
    const uint16_t* lm_head_bf16_ptr() const { return lm_head_bf16_.empty() ? nullptr : lm_head_bf16_.data(); }
    uint64_t base_weights_checksum() const { return base_weights_checksum_; }

    VkDevice vk_device() const { return dev_; }
    VkPhysicalDevice vk_phys() const { return phys_; }
    VkQueue vk_queue() const { return queue_; }
    uint32_t vk_qfamily() const { return qfam_; }

    // -------------------------------------------------------------------------
    // Tokenizer & Chat Formatting (exact tokenizer_config.json Jinja template)
    // -------------------------------------------------------------------------
    std::vector<int> tokenize(const std::string& text) const {
        return tok_.encode(text);
    }

    std::string detokenize(const std::vector<int>& ids) const {
        return tok_.decode(ids);
    }

    std::string format_chat(const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking = false) const {
        std::string out;
        size_t start_idx = 0;
        if (!msgs.empty() && msgs[0].first == "system") {
            out += "<|im_start|>system\n";
            out += msgs[0].second;
            out += "<|im_end|>\n";
            start_idx = 1;
        } else {
            out += "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
        }
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            out += "<|im_start|>";
            out += msgs[i].first;
            out += "\n";
            out += msgs[i].second;
            out += "<|im_end|>\n";
        }
        out += "<|im_start|>assistant\n";
        if (thinking) out += "<think>\n";
        return out;
    }

    void reset_kv() {
        kv_pos_ = 0;
    }

    // -------------------------------------------------------------------------
    // Load model from directory containing model.safetensors + tokenizer.json
    // -------------------------------------------------------------------------
    bool load(const std::string& model_dir, int max_ctx = 4096, int n_threads = 0,
              const unsigned char* embedded_spv = nullptr, unsigned int embedded_spv_len = 0) {
        shutdown();
        auto t0 = std::chrono::steady_clock::now();

        max_ctx_ = std::max(128, std::min(max_ctx, 65536));
        // Keep total VRAM strictly <= 4.5 GiB: use Q8_Snorm K for max_ctx <= 4608 (~3.93 GiB @ 4096),
        // automatically switch K to Q4_1 for larger contexts (~4.31 GiB @ 6144).
        k_mode_ = (max_ctx_ <= 4608) ? 0u : 1u;
        k_stride_u32_ = (k_mode_ == 0u) ? 33u : 20u;

        pool_.init(n_threads);

        if (!tok_.load(model_dir)) {
            std::fprintf(stderr, "[OURO ERR] Failed to load tokenizer from %s\n", model_dir.c_str());
            return false;
        }

        detail::SafetensorsMmap st;
        if (!st.open(model_dir + "/model.safetensors")) {
            std::fprintf(stderr, "[OURO ERR] Failed to open %s/model.safetensors\n", model_dir.c_str());
            return false;
        }

        std::vector<uint32_t> spv_words;
        if (embedded_spv && embedded_spv_len >= 4 && (embedded_spv_len % 4) == 0) {
            spv_words.resize(embedded_spv_len / 4);
            std::memcpy(spv_words.data(), embedded_spv, embedded_spv_len);
        } else if (!load_spirv(spv_words)) {
            std::fprintf(stderr, "[OURO ERR] Failed to locate compiled ouro_ops.spv!\n");
            return false;
        }

        if (!init_vulkan(spv_words)) {
            std::fprintf(stderr, "[OURO ERR] Vulkan initialization failed!\n");
            shutdown();
            return false;
        }

        // 1. Copy embed_tokens and lm_head (BF16) to host RAM
        const uint16_t* emb_src = st.bf16_ptr("model.embed_tokens.weight", (size_t)VOCAB * H);
        const uint16_t* lmh_src = st.bf16_ptr("lm_head.weight", (size_t)VOCAB * H);
        if (!emb_src || !lmh_src) { shutdown(); return false; }

        embed_bf16_.assign(emb_src, emb_src + (size_t)VOCAB * H);
        lm_head_bf16_.assign(lmh_src, lmh_src + (size_t)VOCAB * H);

        // 2. Build b_aux: 48*4 layer norms + model.norm + early_exit_gate (w + b) + RoPE cos/sin table
        const uint32_t norms_floats = (uint32_t)(L * 4 * H + H);
        aux_final_norm_off_ = (uint32_t)(L * 4 * H);
        aux_gate_off_ = norms_floats;
        aux_rope_off_ = aux_gate_off_ + (uint32_t)(H + 1);
        const uint32_t aux_total_floats = aux_rope_off_ + (uint32_t)max_ctx_ * 128u;

        std::vector<float> aux_host(aux_total_floats, 0.0f);
        auto load_norm = [&](const std::string& name, uint32_t dst_off) -> bool {
            const uint16_t* p = st.bf16_ptr(name, H);
            if (!p) return false;
            for (int i = 0; i < H; ++i) aux_host[dst_off + (uint32_t)i] = detail::bf16_to_f32(p[i]);
            return true;
        };

        for (int l = 0; l < L; ++l) {
            std::string pfx = "model.layers." + std::to_string(l) + ".";
            layer_aux_[l].in_norm1   = (uint32_t)((l * 4 + 0) * H);
            layer_aux_[l].in_norm2   = (uint32_t)((l * 4 + 1) * H);
            layer_aux_[l].post_norm1 = (uint32_t)((l * 4 + 2) * H);
            layer_aux_[l].post_norm2 = (uint32_t)((l * 4 + 3) * H);
            if (!load_norm(pfx + "input_layernorm.weight",          layer_aux_[l].in_norm1) ||
                !load_norm(pfx + "input_layernorm_2.weight",        layer_aux_[l].in_norm2) ||
                !load_norm(pfx + "post_attention_layernorm.weight", layer_aux_[l].post_norm1) ||
                !load_norm(pfx + "post_attention_layernorm_2.weight", layer_aux_[l].post_norm2)) {
                shutdown();
                return false;
            }
        }
        if (!load_norm("model.norm.weight", aux_final_norm_off_)) { shutdown(); return false; }

        const uint16_t* gw = st.bf16_ptr("model.early_exit_gate.weight", H);
        const uint16_t* gb = st.bf16_ptr("model.early_exit_gate.bias", 1);
        if (!gw || !gb) { shutdown(); return false; }
        for (int i = 0; i < H; ++i) aux_host[aux_gate_off_ + (uint32_t)i] = detail::bf16_to_f32(gw[i]);
        aux_host[aux_gate_off_ + H] = detail::bf16_to_f32(gb[0]);

        // Precompute RoPE cos/sin table in FP64 -> FP32 (exact Llama rotate_half)
        double inv_freq[HEAD_DIM / 2];
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            inv_freq[i] = 1.0 / std::pow(ROPE_THETA, (double)(2 * i) / (double)HEAD_DIM);
        }
        for (int pos = 0; pos < max_ctx_; ++pos) {
            float* dst_c = aux_host.data() + aux_rope_off_ + (size_t)pos * 128u;
            float* dst_s = dst_c + 64;
            for (int i = 0; i < 64; ++i) {
                double ang = (double)pos * inv_freq[i];
                dst_c[i] = (float)std::cos(ang);
                dst_s[i] = (float)std::sin(ang);
            }
        }

        // 3. Allocate GPU VRAM buffers
        const uint64_t qkv_u32  = (uint64_t)(3 * H) * (H / 32) * 5ULL;
        const uint64_t o_u32    = (uint64_t)H * (H / 32) * 5ULL;
        const uint64_t gu_u32   = (uint64_t)(2 * I) * (H / 32) * 5ULL;
        const uint64_t down_u32 = (uint64_t)H * (I / 32) * 5ULL;
        const uint64_t layer_u32 = qkv_u32 + o_u32 + gu_u32 + down_u32;
        const uint64_t total_w_bytes = (uint64_t)L * layer_u32 * 4ULL;

        const uint64_t total_k_bytes = (uint64_t)KV_LAYERS * N_HEADS * (uint64_t)max_ctx_ * k_stride_u32_ * 4ULL;
        const uint64_t total_v_bytes = (uint64_t)KV_LAYERS * N_HEADS * (uint64_t)max_ctx_ * 20ULL * 4ULL;
        const uint64_t total_aux_bytes = (uint64_t)aux_total_floats * 4ULL;
        const uint64_t total_act_bytes = (uint64_t)ACT_TOTAL_FLOATS * 4ULL;
        const uint64_t total_out_bytes = (uint64_t)(CHUNK_B * TOTAL_UT * H + CHUNK_B * TOTAL_UT) * 4ULL;
        const uint64_t total_io_bytes  = std::max<uint64_t>(total_out_bytes, (uint64_t)CHUNK_B * H * 4ULL) + 65536ULL;

        VkMemoryPropertyFlags io_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        if (!create_buf(total_w_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_weights_) ||
            !create_buf(total_aux_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_aux_) ||
            !create_buf(total_act_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_act_) ||
            !create_buf(total_k_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_k_) ||
            !create_buf(total_v_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_v_) ||
            !create_buf(total_out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_out_) ||
            (!create_buf(total_io_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         io_flags, b_io_, true) &&
             !create_buf(total_io_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, b_io_, true))) {
            std::fprintf(stderr, "[OURO ERR] GPU buffer allocation failed!\n");
            shutdown();
            return false;
        }

        // Bind unified descriptor set once!
        update_descriptor_set();

        // 4. Upload b_aux and quantize+upload all 48 layers using cached host scratch + temporary staging buffer
        const VkDeviceSize stage_bytes = std::max<VkDeviceSize>(layer_u32 * 4ULL, total_aux_bytes);
        VkBuf b_stage{};
        if (!create_buf(stage_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, b_stage, true)) {
            shutdown();
            return false;
        }

        // Upload aux buffer
        std::memcpy(b_stage.mapped, aux_host.data(), (size_t)total_aux_bytes);
        if (!copy_buf_sync(b_stage.buf, 0, b_aux_.buf, 0, total_aux_bytes)) {
            destroy_buf(b_stage); shutdown(); return false;
        }

        // Quantize each layer BF16 -> Q4_1 in parallel into CACHED host RAM, hash, then sequential WC memcpy + GPU DMA
        uint64_t cksum = 14695981039346656037ULL;
        std::vector<uint32_t> layer_host((size_t)layer_u32);
        uint32_t* st_u32 = layer_host.data();
        uint64_t cur_u32 = 0;

        for (int l = 0; l < L; ++l) {
            std::string pfx = "model.layers." + std::to_string(l) + ".";
            const uint16_t* q_w = st.bf16_ptr(pfx + "self_attn.q_proj.weight", (size_t)H * H);
            const uint16_t* k_w = st.bf16_ptr(pfx + "self_attn.k_proj.weight", (size_t)H * H);
            const uint16_t* v_w = st.bf16_ptr(pfx + "self_attn.v_proj.weight", (size_t)H * H);
            const uint16_t* o_w = st.bf16_ptr(pfx + "self_attn.o_proj.weight", (size_t)H * H);
            const uint16_t* g_w = st.bf16_ptr(pfx + "mlp.gate_proj.weight",    (size_t)I * H);
            const uint16_t* u_w = st.bf16_ptr(pfx + "mlp.up_proj.weight",      (size_t)I * H);
            const uint16_t* d_w = st.bf16_ptr(pfx + "mlp.down_proj.weight",    (size_t)H * I);
            if (!q_w || !k_w || !v_w || !o_w || !g_w || !u_w || !d_w) {
                destroy_buf(b_stage); shutdown(); return false;
            }

            const uint64_t single_h_u32 = (uint64_t)H * (H / 32) * 5ULL;
            const uint64_t single_i_u32 = (uint64_t)I * (H / 32) * 5ULL;
            layer_w_[l].qkv_u32  = (uint32_t)cur_u32;
            layer_w_[l].o_u32    = (uint32_t)(cur_u32 + qkv_u32);
            layer_w_[l].gate_u32 = (uint32_t)(cur_u32 + qkv_u32 + o_u32);
            layer_w_[l].up_u32   = (uint32_t)(cur_u32 + qkv_u32 + o_u32 + single_i_u32);
            layer_w_[l].down_u32 = (uint32_t)(cur_u32 + qkv_u32 + o_u32 + gu_u32);

            auto pack_mat = [&](const uint16_t* src, uint32_t* dst, int rows, int cols) {
                const uint64_t row_u32 = (uint64_t)(cols / 32) * 5ULL;
                pool_.parallel_for(rows, [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) {
                        detail::quantize_row_bf16_to_q4_1(src + (size_t)r * (size_t)cols,
                                                          dst + (uint64_t)r * row_u32, cols);
                    }
                });
            };

            pack_mat(q_w, st_u32,                                          H, H);
            pack_mat(k_w, st_u32 + single_h_u32,                           H, H);
            pack_mat(v_w, st_u32 + 2ULL * single_h_u32,                    H, H);
            pack_mat(o_w, st_u32 + qkv_u32,                                H, H);
            pack_mat(g_w, st_u32 + qkv_u32 + o_u32,                        I, H);
            pack_mat(u_w, st_u32 + qkv_u32 + o_u32 + single_i_u32,         I, H);
            pack_mat(d_w, st_u32 + qkv_u32 + o_u32 + gu_u32,               H, I);

            cksum = detail::fnv1a_update(cksum, st_u32, (size_t)(layer_u32 * 4ULL));
            std::memcpy(b_stage.mapped, st_u32, (size_t)(layer_u32 * 4ULL));

            if (!copy_buf_sync(b_stage.buf, 0, b_weights_.buf, cur_u32 * 4ULL, layer_u32 * 4ULL)) {
                destroy_buf(b_stage); shutdown(); return false;
            }
            cur_u32 += layer_u32;
        }
        destroy_buf(b_stage);

        cksum = detail::fnv1a_update(cksum, lm_head_bf16_.data(), lm_head_bf16_.size() * sizeof(uint16_t));
        base_weights_checksum_ = cksum;

        logits_buf_.resize(VOCAB);
        loaded_ = true;
        kv_pos_ = 0;

        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[OURO VK] Loaded Ouro-2.6B on %s in %.2fs | VRAM: %.3f GiB (W=1.44G, K(%s)=%.2fG, V(Q4_1)=%.2fG) | max_ctx=%d | cksum=%016llx\n",
                    gpu_name_.c_str(), sec, vram_gib(),
                    (k_mode_ == 0u ? "Q8" : "Q4_1"),
                    (double)total_k_bytes / (1024.0 * 1024.0 * 1024.0),
                    (double)total_v_bytes / (1024.0 * 1024.0 * 1024.0),
                    max_ctx_, (unsigned long long)base_weights_checksum_);
        return true;
    }

    // -------------------------------------------------------------------------
    // Batched 4-Tap Extractor for EphemeralTTT
    //   Runs Ouro cleanly with live_delta_hook bypassed, resets KV before & after,
    //   writes [T][4][2048] BF16 post-model.norm hidden states (tap 3 == pre-lm_head at ut=3).
    // -------------------------------------------------------------------------
    void extract_sequence_taps(const std::vector<int>& full_ids, int max_seq_len, std::vector<uint16_t>& out_taps_bf16) {
        out_taps_bf16.clear();
        if (!loaded_ || full_ids.empty() || max_seq_len <= 0) return;

        const int T = std::min<int>((int)full_ids.size(), std::min(max_seq_len, max_ctx_));
        out_taps_bf16.resize((size_t)T * TOTAL_UT * H);

        reset_kv();
        for (int pos0 = 0; pos0 < T; pos0 += CHUNK_B) {
            const int B = std::min(CHUNK_B, T - pos0);
            run_prefill_chunk(full_ids.data() + pos0, B, pos0, /*readback_all_taps=*/true);
            const float* src_taps = static_cast<const float*>(b_io_.mapped);
            const size_t n_floats = (size_t)B * TOTAL_UT * H;
            uint16_t* dst = out_taps_bf16.data() + (size_t)pos0 * TOTAL_UT * H;
            for (size_t i = 0; i < n_floats; ++i) {
                dst[i] = detail::f32_to_bf16(src_taps[i]);
            }
        }
        reset_kv();
    }

    // -------------------------------------------------------------------------
    // Streaming Generation with Loop-Depth Telemetry & Live EphemeralTTT Hook
    // -------------------------------------------------------------------------
    std::string generate_stream(
        const std::string& formatted_prompt,
        int max_tok,
        float temp,
        float exit_threshold,
        std::function<bool(const std::string& piece, int tok_idx, double tps, const StepTelemetry& tel)> on_piece,
        std::function<bool(int done, int total)> on_pf,
        double& pf_tps,
        double& dec_tps,
        int& gtok,
        int* ptok = nullptr,
        bool* hit_eos = nullptr,
        double* avg_loops = nullptr)
    {
        pf_tps = 0.0;
        dec_tps = 0.0;
        gtok = 0;
        if (ptok) *ptok = 0;
        if (hit_eos) *hit_eos = false;
        if (avg_loops) *avg_loops = 0.0;
        if (!loaded_) return "";

        std::vector<int> prompt_ids = tokenize(formatted_prompt);
        if ((int)prompt_ids.size() >= max_ctx_) {
            // Keep the tail within context window so generation has headroom
            int keep = std::max(1, max_ctx_ - std::max(16, std::min(max_tok, max_ctx_ / 4)));
            prompt_ids.erase(prompt_ids.begin(), prompt_ids.end() - keep);
        }
        const int n_prompt = (int)prompt_ids.size();
        if (ptok) *ptok = n_prompt;
        if (n_prompt == 0) return "";

        reset_kv();

        // 1. Batched Prefill (all 4 UT loops for 100% exact KV cache population)
        auto t_pf0 = std::chrono::steady_clock::now();
        const bool need_all_taps = (bool)live_delta_hook;
        float dummy_delta[H];
        for (int pos0 = 0; pos0 < n_prompt; pos0 += CHUNK_B) {
            const int B = std::min(CHUNK_B, n_prompt - pos0);
            const bool is_last_chunk = (pos0 + B >= n_prompt);
            run_prefill_chunk(prompt_ids.data() + pos0, B, pos0, /*readback_all_taps=*/(need_all_taps || is_last_chunk));
            if (need_all_taps) {
                const float* io_pf = static_cast<const float*>(b_io_.mapped);
                const int feed_n = is_last_chunk ? (B - 1) : B;
                for (int t = 0; t < feed_n; ++t) {
                    live_delta_hook(io_pf + (size_t)t * TOTAL_UT * H, pos0 + t, dummy_delta);
                }
            }
            kv_pos_ = pos0 + B;
            if (on_pf && !on_pf(kv_pos_, n_prompt)) {
                double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
                pf_tps = (pf_sec > 0.0) ? ((double)kv_pos_ / pf_sec) : 0.0;
                return "";
            }
        }
        double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
        pf_tps = (pf_sec > 0.0) ? ((double)n_prompt / pf_sec) : 0.0;

        // Extract last prompt token's 4 taps & 4 gate logits from b_io_
        const int last_chunk_B = ((n_prompt - 1) % CHUNK_B) + 1;
        const int last_t = last_chunk_B - 1;
        const float* io_f = static_cast<const float*>(b_io_.mapped);
        float taps_4xH[TOTAL_UT * H];
        float gate_logits[TOTAL_UT];
        std::memcpy(taps_4xH, io_f + (size_t)last_t * TOTAL_UT * H, sizeof(taps_4xH));
        std::memcpy(gate_logits, io_f + (size_t)last_chunk_B * TOTAL_UT * H + (size_t)last_t * TOTAL_UT, sizeof(gate_logits));

        StepTelemetry tel{};
        compute_exit_telemetry(gate_logits, exit_threshold, TOTAL_UT, tel);

        float h_sel[H];
        std::memcpy(h_sel, taps_4xH + (size_t)(tel.exit_step - 1) * H, sizeof(h_sel));
        if (live_delta_hook) {
            float delta_h[H] = {};
            live_delta_hook(taps_4xH, n_prompt - 1, delta_h);
            for (int i = 0; i < H; ++i) h_sel[i] += delta_h[i];
        }

        compute_lm_head(h_sel, logits_buf_.data(), tel.max_logit);
        std::mt19937 rng(42u + (uint32_t)n_prompt);
        int next_id = sample_token(logits_buf_.data(), temp, rng);

        // 2. Autoregressive Decode Loop
        auto t_dec0 = std::chrono::steady_clock::now();
        std::string full_out;
        std::string utf8_pending;
        int64_t sum_loops = 0;

        for (int step = 0; step < max_tok; ++step) {
            if (next_id == TOK_IM_END || next_id == TOK_EOS_EOT) {
                if (hit_eos) *hit_eos = true;
                break;
            }

            utf8_pending += tok_.decode_token(next_id);
            std::string emit = extract_valid_utf8_prefix(utf8_pending);
            full_out += emit;
            ++gtok;
            sum_loops += tel.exit_step;

            double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
            double cur_tps = (dec_sec > 1e-6) ? ((double)gtok / dec_sec) : 0.0;

            if (on_piece && !emit.empty()) {
                if (!on_piece(emit, gtok - 1, cur_tps, tel)) break;
            }

            if (step + 1 >= max_tok || kv_pos_ >= max_ctx_) break;

            const int pos = kv_pos_++;
            run_decode_step(next_id, pos, exit_threshold, taps_4xH, tel);

            std::memcpy(h_sel, taps_4xH + (size_t)(tel.exit_step - 1) * H, sizeof(h_sel));
            if (live_delta_hook) {
                float delta_h[H] = {};
                live_delta_hook(taps_4xH, pos, delta_h);
                for (int i = 0; i < H; ++i) h_sel[i] += delta_h[i];
            }

            compute_lm_head(h_sel, logits_buf_.data(), tel.max_logit);
            next_id = sample_token(logits_buf_.data(), temp, rng);
        }

        if (!utf8_pending.empty()) {
            full_out += utf8_pending;
            if (on_piece) {
                double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
                double cur_tps = (dec_sec > 1e-6) ? ((double)gtok / dec_sec) : 0.0;
                on_piece(utf8_pending, std::max(0, gtok - 1), cur_tps, tel);
            }
        }

        double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        dec_tps = (dec_sec > 1e-6 && gtok > 0) ? ((double)gtok / dec_sec) : 0.0;
        if (avg_loops) *avg_loops = (gtok > 0) ? ((double)sum_loops / (double)gtok) : 0.0;
        return full_out;
    }

    // -------------------------------------------------------------------------
    // Clean Shutdown
    // -------------------------------------------------------------------------
    void shutdown() {
        loaded_ = false;
        pool_.shutdown();
        if (dev_) {
            vkDeviceWaitIdle(dev_);
            for (int i = 0; i < 10; ++i) {
                if (pipes_[i]) { vkDestroyPipeline(dev_, pipes_[i], nullptr); pipes_[i] = VK_NULL_HANDLE; }
            }
            if (pl_layout_) { vkDestroyPipelineLayout(dev_, pl_layout_, nullptr); pl_layout_ = VK_NULL_HANDLE; }
            if (dpool_)     { vkDestroyDescriptorPool(dev_, dpool_, nullptr); dpool_ = VK_NULL_HANDLE; }
            if (dsl_)       { vkDestroyDescriptorSetLayout(dev_, dsl_, nullptr); dsl_ = VK_NULL_HANDLE; }
            if (fence_)     { vkDestroyFence(dev_, fence_, nullptr); fence_ = VK_NULL_HANDLE; }
            if (cpool_)     { vkDestroyCommandPool(dev_, cpool_, nullptr); cpool_ = VK_NULL_HANDLE; }
            destroy_buf(b_weights_);
            destroy_buf(b_aux_);
            destroy_buf(b_act_);
            destroy_buf(b_k_);
            destroy_buf(b_v_);
            destroy_buf(b_out_);
            destroy_buf(b_io_);
            vkDestroyDevice(dev_, nullptr);
            dev_ = VK_NULL_HANDLE;
        }
        if (inst_) {
            vkDestroyInstance(inst_, nullptr);
            inst_ = VK_NULL_HANDLE;
        }
        phys_ = VK_NULL_HANDLE;
        queue_ = VK_NULL_HANDLE;
        allocated_vram_bytes_ = 0;
        embed_bf16_.clear();
        lm_head_bf16_.clear();
        logits_buf_.clear();
    }

private:
    struct VkBuf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        void* mapped = nullptr;
    };

    struct LayerWeights {
        uint32_t qkv_u32 = 0;
        uint32_t o_u32 = 0;
        uint32_t gate_u32 = 0;
        uint32_t up_u32 = 0;
        uint32_t down_u32 = 0;
    };

    struct LayerAux {
        uint32_t in_norm1 = 0;
        uint32_t in_norm2 = 0;
        uint32_t post_norm1 = 0;
        uint32_t post_norm2 = 0;
    };

    struct PushConst {
        uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        uint32_t p4 = 0, p5 = 0, p6 = 0, p7 = 0;
        uint32_t p8 = 0;
        float f0 = 0.0f, f1 = 0.0f;
        uint32_t p9 = 0;
    };
    static_assert(sizeof(PushConst) == 48, "PushConst must match GLSL layout");

    enum KernelOp : uint32_t {
        OP_GEMV_Q4_1        = 0u,
        OP_GEMM_Q4_1        = 1u,
        OP_RMSNORM          = 2u,
        OP_SWIGLU           = 3u,
        OP_ROPE_KV_STORE    = 4u,
        OP_ATTN_DECODE      = 5u,
        OP_ATTN_PREFILL     = 6u,
        OP_KV_COPY_UT       = 7u,
        OP_ATTN_REDUCE      = 8u,
        OP_GEMV_SWIGLU_Q4_1 = 9u
    };

    // -------------------------------------------------------------------------
    // SPIR-V Loader (searches env override + build/ + shaders/ + exe dir)
    // -------------------------------------------------------------------------
    static bool read_spv_file(const std::string& path, std::vector<uint32_t>& out) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        std::streamsize sz = f.tellg();
        if (sz <= 0 || (sz % 4) != 0) return false;
        f.seekg(0, std::ios::beg);
        out.resize((size_t)(sz / 4));
        if (!f.read(reinterpret_cast<char*>(out.data()), sz)) { out.clear(); return false; }
        return !out.empty() && out[0] == 0x07230203u;
    }

    static bool load_spirv(std::vector<uint32_t>& out) {
        std::vector<std::string> cands;
        if (const char* env_p = std::getenv("OROCHI_OURO_SPV")) {
            if (*env_p) cands.emplace_back(env_p);
        }
        cands.emplace_back("build/ouro_ops.spv");
        cands.emplace_back("shaders/ouro_ops.spv");
        cands.emplace_back("./ouro_ops.spv");
        char exe_buf[1024];
        ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
        if (n > 0) {
            exe_buf[n] = '\0';
            std::string ep(exe_buf);
            size_t sl = ep.find_last_of('/');
            if (sl != std::string::npos) {
                std::string dir = ep.substr(0, sl);
                cands.emplace_back(dir + "/ouro_ops.spv");
                cands.emplace_back(dir + "/build/ouro_ops.spv");
                cands.emplace_back(dir + "/../build/ouro_ops.spv");
            }
        }
        cands.emplace_back("/root/orochi/build/ouro_ops.spv");
        for (const auto& p : cands) {
            if (read_spv_file(p, out)) return true;
        }
        return false;
    }

    // -------------------------------------------------------------------------
    // Vulkan Initialization & Buffer Management
    // -------------------------------------------------------------------------
    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mem_props_.memoryTypes[i].propertyFlags & req) == req)) return i;
        }
        return UINT32_MAX;
    }

    bool create_buf(VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags mem_flags, VkBuf& out, bool map_it = false) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev_, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev_, out.buf, &mr);
        uint32_t mt = find_mem_type(mr.memoryTypeBits, mem_flags);
        if (mt == UINT32_MAX) {
            vkDestroyBuffer(dev_, out.buf, nullptr);
            out.buf = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) {
            vkDestroyBuffer(dev_, out.buf, nullptr);
            out.buf = VK_NULL_HANDLE;
            return false;
        }
        vkBindBufferMemory(dev_, out.buf, out.mem, 0);
        out.size = sz;
        if (map_it) vkMapMemory(dev_, out.mem, 0, sz, 0, &out.mapped);
        if (mem_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) allocated_vram_bytes_ += mr.size;
        return true;
    }

    void destroy_buf(VkBuf& b) {
        if (b.mapped && b.mem) { vkUnmapMemory(dev_, b.mem); b.mapped = nullptr; }
        if (b.buf) { vkDestroyBuffer(dev_, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem) { vkFreeMemory(dev_, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
        b.size = 0;
    }

    bool init_vulkan(const std::vector<uint32_t>& spv) {
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "OROCHI-OURO";
        ai.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &inst_) != VK_SUCCESS) return false;

        uint32_t nd = 0;
        vkEnumeratePhysicalDevices(inst_, &nd, nullptr);
        if (nd == 0) return false;
        std::vector<VkPhysicalDevice> devs(nd);
        vkEnumeratePhysicalDevices(inst_, &nd, devs.data());
        phys_ = devs[0];
        for (auto d : devs) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys_ = d; break; }
        }
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys_, &props);
        gpu_name_ = props.deviceName;
        vkGetPhysicalDeviceMemoryProperties(phys_, &mem_props_);

        uint32_t qfc = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qfc, nullptr);
        std::vector<VkQueueFamilyProperties> qfp(qfc);
        vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qfc, qfp.data());
        qfam_ = UINT32_MAX;
        for (uint32_t i = 0; i < qfc; ++i) {
            if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam_ = i; break; }
        }
        if (qfam_ == UINT32_MAX) return false;

        float qprio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfam_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &qprio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (vkCreateDevice(phys_, &dci, nullptr, &dev_) != VK_SUCCESS) return false;
        vkGetDeviceQueue(dev_, qfam_, 0, &queue_);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qfam_;
        if (vkCreateCommandPool(dev_, &cpci, nullptr, &cpool_) != VK_SUCCESS) return false;

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cpool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(dev_, &cbai, &cmd_) != VK_SUCCESS) return false;

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(dev_, &fci, nullptr, &fence_) != VK_SUCCESS) return false;

        // Unified 7-binding descriptor set layout
        VkDescriptorSetLayoutBinding binds[7]{};
        for (uint32_t i = 0; i < 7; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 7;
        dslci.pBindings = binds;
        if (vkCreateDescriptorSetLayout(dev_, &dslci, nullptr, &dsl_) != VK_SUCCESS) return false;

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        if (vkCreateDescriptorPool(dev_, &dpci, nullptr, &dpool_) != VK_SUCCESS) return false;

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dpool_;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl_;
        if (vkAllocateDescriptorSets(dev_, &dsai, &dset_) != VK_SUCCESS) return false;

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(PushConst);

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl_;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(dev_, &plci, nullptr, &pl_layout_) != VK_SUCCESS) return false;

        // Create 8 specialized compute pipelines from single SPIR-V module
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv.size() * sizeof(uint32_t);
        smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev_, &smci, nullptr, &sm) != VK_SUCCESS) return false;

        const uint32_t wg_cfg[10][3] = {
            {32u,  4u,    1u}, // 0: OP_GEMV_Q4_1        (4B shmem -> 100% max SM occupancy!)
            {16u, 16u, 6144u}, // 1: OP_GEMM_Q4_1        (24KB shmem, BM=128xBN=64xBK=32 8x4 LDS.128 GEMM!)
            {256u, 1u,   32u}, // 2: OP_RMSNORM          (128B shmem)
            {256u, 1u,    1u}, // 3: OP_SWIGLU           (4B shmem)
            {64u,  1u,  320u}, // 4: OP_ROPE_KV_STORE    (1.25KB shmem)
            {32u,  4u,  544u}, // 5: OP_ATTN_DECODE      (2.1KB shmem)
            {32u,  4u,    1u}, // 6: OP_ATTN_PREFILL     (4B shmem, 4-tok/warp FlashAttention)
            {64u,  1u,    1u}, // 7: OP_KV_COPY_UT       (4B shmem)
            {32u,  1u,    1u}, // 8: OP_ATTN_REDUCE      (4B shmem)
            {32u,  4u,    1u}, // 9: OP_GEMV_SWIGLU_Q4_1 (4B shmem -> 100% max SM occupancy!)
        };
        const VkSpecializationMapEntry entries[4] = {
            {0u,  0u, 4u},
            {1u,  4u, 4u},
            {2u,  8u, 4u},
            {3u, 12u, 4u},
        };

        bool ok = true;
        for (uint32_t op = 0; op < 10; ++op) {
            uint32_t spec_data[4] = {op, wg_cfg[op][0], wg_cfg[op][1], wg_cfg[op][2]};
            VkSpecializationInfo si{};
            si.mapEntryCount = 4;
            si.pMapEntries = entries;
            si.dataSize = sizeof(spec_data);
            si.pData = spec_data;

            VkComputePipelineCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pci.stage.module = sm;
            pci.stage.pName = "main";
            pci.stage.pSpecializationInfo = &si;
            pci.layout = pl_layout_;
            if (vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &pci, nullptr, &pipes_[op]) != VK_SUCCESS) {
                ok = false;
                break;
            }
        }
        vkDestroyShaderModule(dev_, sm, nullptr);
        return ok;
    }

    void update_descriptor_set() {
        VkBuffer bufs[7] = {b_weights_.buf, b_aux_.buf, b_act_.buf, b_act_.buf, b_k_.buf, b_v_.buf, b_out_.buf};
        VkDescriptorBufferInfo dbis[7]{};
        VkWriteDescriptorSet writes[7]{};
        for (uint32_t i = 0; i < 7; ++i) {
            dbis[i].buffer = bufs[i];
            dbis[i].offset = 0;
            dbis[i].range = VK_WHOLE_SIZE;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = dset_;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &dbis[i];
        }
        vkUpdateDescriptorSets(dev_, 7, writes, 0, nullptr);
    }

    bool submit_and_wait() {
        vkEndCommandBuffer(cmd_);
        vkResetFences(dev_, 1, &fence_);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_;
        if (vkQueueSubmit(queue_, 1, &si, fence_) != VK_SUCCESS) return false;
        return vkWaitForFences(dev_, 1, &fence_, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }

    bool copy_buf_sync(VkBuffer src, VkDeviceSize src_off, VkBuffer dst, VkDeviceSize dst_off, VkDeviceSize sz) {
        vkResetCommandBuffer(cmd_, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd_, &bi);
        VkBufferCopy reg{src_off, dst_off, sz};
        vkCmdCopyBuffer(cmd_, src, dst, 1, &reg);
        return submit_and_wait();
    }

    // -------------------------------------------------------------------------
    // Command Recording Helpers
    // -------------------------------------------------------------------------
    void cmd_barrier() {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void cmd_transfer_to_compute() {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void cmd_compute_to_transfer() {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void cmd_dispatch(KernelOp op, const PushConst& pc, uint32_t gx, uint32_t gy = 1u, uint32_t gz = 1u) {
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[(uint32_t)op]);
        vkCmdPushConstants(cmd_, pl_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConst), &pc);
        vkCmdDispatch(cmd_, gx, gy, gz);
    }

    void cmd_linear(uint32_t w_off_u32, uint32_t x_off, uint32_t y_off, uint32_t N, uint32_t K, uint32_t B,
                    uint32_t x_stride, uint32_t y_stride) {
        PushConst pc{};
        pc.p0 = w_off_u32;
        pc.p1 = x_off;
        pc.p2 = y_off;
        pc.p3 = N;
        pc.p4 = K;
        if (B == 1u) {
            cmd_dispatch(OP_GEMV_Q4_1, pc, (N + 15u) / 16u, 1u);
        } else {
            pc.p5 = B;
            pc.p6 = x_stride;
            pc.p7 = y_stride;
            cmd_dispatch(OP_GEMM_Q4_1, pc, (N + 127u) / 128u, (B + 63u) / 64u);
        }
    }

    // Record one complete UT step (48 shared OuroDecoderLayers + model.norm + tap store + early_exit_gate)
    void record_ut_step(uint32_t ut, uint32_t B, uint32_t pos0) {
        const float inv_sqrt_d = 1.0f / std::sqrt((float)HEAD_DIM);

        // Layer 0 input_layernorm: ACT_H -> ACT_X
        {
            PushConst pc{};
            pc.p0 = ACT_H; pc.p1 = ACT_H; pc.p2 = ACT_X;
            pc.p3 = layer_aux_[0].in_norm1; pc.p5 = H; pc.p6 = 0u; pc.f0 = RMS_EPS;
            cmd_dispatch(OP_RMSNORM, pc, B);
            cmd_barrier();
        }

        for (int l = 0; l < L; ++l) {
            const uint32_t kv_layer = ut * (uint32_t)L + (uint32_t)l;

            // 1. Fused QKV projection: ACT_X -> ACT_QKV [B, 6144]
            cmd_linear(layer_w_[l].qkv_u32, ACT_X, ACT_QKV, 3u * H, H, B, H, 3u * H);
            cmd_barrier();

            // 2. Llama rotate_half RoPE on Q,K + Quantized 4D KV store
            {
                PushConst pc{};
                pc.p0 = ACT_QKV; pc.p1 = aux_rope_off_; pc.p2 = kv_layer;
                pc.p3 = pos0; pc.p4 = (uint32_t)max_ctx_; pc.p5 = k_mode_;
                cmd_dispatch(OP_ROPE_KV_STORE, pc, N_HEADS, B);
                cmd_barrier();
            }

            // 3. Attention -> ACT_ATTN [B, 2048]
            {
                PushConst pc{};
                pc.p0 = ACT_QKV; pc.p2 = kv_layer;
                pc.p4 = (uint32_t)max_ctx_; pc.p5 = k_mode_; pc.f0 = inv_sqrt_d;
                if (B == 1u) {
                    uint32_t kv_len = pos0 + 1u;
                    pc.p3 = kv_len;
                    if (kv_len <= 128u) {
                        pc.p1 = ACT_ATTN;
                        pc.p6 = 1u;
                        cmd_dispatch(OP_ATTN_DECODE, pc, N_HEADS, 1u);
                        cmd_barrier();
                    } else {
                        const uint32_t n_splits = 8u;
                        pc.p1 = ACT_GU; // free scratch slice during attention (2.75 MB >> 65 KB needed)
                        pc.p6 = n_splits;
                        cmd_dispatch(OP_ATTN_DECODE, pc, N_HEADS, n_splits);
                        cmd_barrier();
                        PushConst rpc{};
                        rpc.p0 = ACT_GU; rpc.p1 = ACT_ATTN; rpc.p2 = n_splits;
                        cmd_dispatch(OP_ATTN_REDUCE, rpc, N_HEADS, 1u);
                        cmd_barrier();
                    }
                } else {
                    pc.p1 = ACT_ATTN;
                    pc.p3 = pos0;
                    pc.p6 = B;
                    cmd_dispatch(OP_ATTN_PREFILL, pc, N_HEADS, (B + 15u) / 16u);
                    cmd_barrier();
                }
            }

            // 4. O projection: ACT_ATTN -> ACT_OUT [B, 2048]
            cmd_linear(layer_w_[l].o_u32, ACT_ATTN, ACT_OUT, H, H, B, H, H);
            cmd_barrier();

            // 5. Fused Sandwich norm2(ACT_OUT) + residual add to ACT_H + post_attention_layernorm -> ACT_X
            {
                PushConst pc{};
                pc.p0 = ACT_OUT; pc.p1 = ACT_H; pc.p2 = ACT_X;
                pc.p3 = layer_aux_[l].in_norm2;
                pc.p4 = layer_aux_[l].post_norm1;
                pc.p5 = H; pc.p6 = 2u; pc.f0 = RMS_EPS;
                cmd_dispatch(OP_RMSNORM, pc, B);
                cmd_barrier();
            }

            // 6-7. MLP GateUp + SwiGLU -> ACT_MLP [B, 5632]
            if (B == 1u) {
                PushConst pc{};
                pc.p0 = layer_w_[l].gate_u32;
                pc.p1 = layer_w_[l].up_u32;
                pc.p2 = ACT_X;
                pc.p3 = ACT_MLP;
                pc.p4 = I;
                pc.p5 = H;
                cmd_dispatch(OP_GEMV_SWIGLU_Q4_1, pc, (I + 7u) / 8u, 1u);
                cmd_barrier();
            } else {
                cmd_linear(layer_w_[l].gate_u32, ACT_X, ACT_GU, 2u * I, H, B, H, 2u * I);
                cmd_barrier();
                PushConst pc{};
                pc.p0 = ACT_GU; pc.p1 = ACT_MLP; pc.p2 = I;
                cmd_dispatch(OP_SWIGLU, pc, (I + 255u) / 256u, B);
                cmd_barrier();
            }

            // 8. Down projection: ACT_MLP -> ACT_OUT [B, 2048]
            cmd_linear(layer_w_[l].down_u32, ACT_MLP, ACT_OUT, H, I, B, I, H);
            cmd_barrier();

            // 9. Sandwich post_attention_layernorm_2(ACT_OUT) + residual add to ACT_H (+ next layer in_norm1 if l < 47)
            {
                PushConst pc{};
                pc.p0 = ACT_OUT; pc.p1 = ACT_H; pc.p2 = ACT_X;
                pc.p3 = layer_aux_[l].post_norm2;
                pc.p5 = H; pc.f0 = RMS_EPS;
                if (l + 1 < L) {
                    pc.p4 = layer_aux_[l + 1].in_norm1;
                    pc.p6 = 2u;
                } else {
                    pc.p6 = 1u;
                }
                cmd_dispatch(OP_RMSNORM, pc, B);
                cmd_barrier();
            }
        }

        // 10. End-of-UT model.norm -> updates ACT_H in-place, saves tap[t][ut], computes early_exit_gate logit!
        {
            PushConst pc{};
            pc.p0 = ACT_H; pc.p1 = ACT_H; pc.p2 = ut;
            pc.p3 = aux_final_norm_off_;
            pc.p4 = aux_gate_off_;
            pc.p5 = H; pc.p6 = 3u; pc.p7 = B; pc.f0 = RMS_EPS;
            cmd_dispatch(OP_RMSNORM, pc, B);
            cmd_barrier();
        }
    }

    // -------------------------------------------------------------------------
    // Prefill Chunk Execution (all 4 UT loops in 1 command buffer submission)
    // -------------------------------------------------------------------------
    void run_prefill_chunk(const int* ids, int B, int pos0, bool readback_all_taps) {
        // Gather token embeddings into b_io_
        float* io_f = static_cast<float*>(b_io_.mapped);
        for (int t = 0; t < B; ++t) {
            int id = ids[t];
            if (id < 0 || id >= VOCAB) id = 0;
            const uint16_t* row = embed_bf16_.data() + (size_t)id * H;
            float* dst = io_f + (size_t)t * H;
            for (int i = 0; i < H; ++i) dst[i] = detail::bf16_to_f32(row[i]);
        }

        vkResetCommandBuffer(cmd_, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd_, &bi);

        VkBufferCopy up{0, (VkDeviceSize)ACT_H * 4ULL, (VkDeviceSize)B * H * 4ULL};
        vkCmdCopyBuffer(cmd_, b_io_.buf, b_act_.buf, 1, &up);
        cmd_transfer_to_compute();

        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout_, 0, 1, &dset_, 0, nullptr);
        for (uint32_t ut = 0; ut < (uint32_t)TOTAL_UT; ++ut) {
            record_ut_step(ut, (uint32_t)B, (uint32_t)pos0);
        }

        if (readback_all_taps) {
            cmd_compute_to_transfer();
            VkDeviceSize out_sz = (VkDeviceSize)((size_t)B * TOTAL_UT * H + (size_t)B * TOTAL_UT) * 4ULL;
            VkBufferCopy dn{0, 0, out_sz};
            vkCmdCopyBuffer(cmd_, b_out_.buf, b_io_.buf, 1, &dn);
        }

        submit_and_wait();
    }

    // -------------------------------------------------------------------------
    // Single-Token Decode Step (1-submit 4-loop fast path OR true early-exit path)
    // -------------------------------------------------------------------------
    void run_decode_step(int token_id, int pos, float exit_threshold, float* out_taps_4xH, StepTelemetry& tel) {
        if (token_id < 0 || token_id >= VOCAB) token_id = 0;
        float* io_f = static_cast<float*>(b_io_.mapped);
        const uint16_t* row = embed_bf16_.data() + (size_t)token_id * H;
        for (int i = 0; i < H; ++i) io_f[i] = detail::bf16_to_f32(row[i]);

        const bool allow_true_early_exit = (!live_delta_hook && exit_threshold < 0.9999f);

        if (!allow_true_early_exit) {
            // Single GPU submission for all 4 UT loops (zero mid-step CPU/GPU sync!)
            vkResetCommandBuffer(cmd_, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd_, &bi);

            VkBufferCopy up{0, (VkDeviceSize)ACT_H * 4ULL, (VkDeviceSize)H * 4ULL};
            vkCmdCopyBuffer(cmd_, b_io_.buf, b_act_.buf, 1, &up);
            cmd_transfer_to_compute();

            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout_, 0, 1, &dset_, 0, nullptr);
            for (uint32_t ut = 0; ut < (uint32_t)TOTAL_UT; ++ut) {
                record_ut_step(ut, 1u, (uint32_t)pos);
            }

            cmd_compute_to_transfer();
            VkBufferCopy dn{0, 0, (VkDeviceSize)(TOTAL_UT * H + TOTAL_UT) * 4ULL};
            vkCmdCopyBuffer(cmd_, b_out_.buf, b_io_.buf, 1, &dn);
            submit_and_wait();

            std::memcpy(out_taps_4xH, io_f, (size_t)TOTAL_UT * H * sizeof(float));
            float gate_logits[TOTAL_UT];
            std::memcpy(gate_logits, io_f + TOTAL_UT * H, sizeof(gate_logits));
            compute_exit_telemetry(gate_logits, exit_threshold, TOTAL_UT, tel);
            return;
        }

        // True early-exit decode: execute UT step by step, exit & carry-over KV once cum_p >= exit_threshold!
        float gate_logits[TOTAL_UT] = {};
        float remaining = 1.0f;
        float cum_p = 0.0f;
        int executed_uts = 0;

        for (uint32_t ut = 0; ut < (uint32_t)TOTAL_UT; ++ut) {
            vkResetCommandBuffer(cmd_, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd_, &bi);

            if (ut == 0u) {
                VkBufferCopy up{0, (VkDeviceSize)ACT_H * 4ULL, (VkDeviceSize)H * 4ULL};
                vkCmdCopyBuffer(cmd_, b_io_.buf, b_act_.buf, 1, &up);
                cmd_transfer_to_compute();
            }

            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout_, 0, 1, &dset_, 0, nullptr);
            record_ut_step(ut, 1u, (uint32_t)pos);

            cmd_compute_to_transfer();
            // Copy just this UT step's tap [2048] and gate logit [1]
            VkBufferCopy dn[2] = {
                {(VkDeviceSize)(ut * H) * 4ULL, (VkDeviceSize)(ut * H) * 4ULL, (VkDeviceSize)H * 4ULL},
                {(VkDeviceSize)(TOTAL_UT * H + ut) * 4ULL, (VkDeviceSize)(TOTAL_UT * H + ut) * 4ULL, 4ULL}
            };
            vkCmdCopyBuffer(cmd_, b_out_.buf, b_io_.buf, 2, dn);
            submit_and_wait();

            std::memcpy(out_taps_4xH + (size_t)ut * H, io_f + (size_t)ut * H, (size_t)H * sizeof(float));
            gate_logits[ut] = io_f[TOTAL_UT * H + ut];
            executed_uts = (int)ut + 1;

            float lam = 1.0f / (1.0f + std::exp(-gate_logits[ut]));
            float p = (ut < (uint32_t)(TOTAL_UT - 1)) ? (lam * remaining) : remaining;
            tel.exit_probs[ut] = p;
            remaining *= (1.0f - lam);
            cum_p += p;

            if (cum_p >= exit_threshold || ut == (uint32_t)(TOTAL_UT - 1)) {
                tel.exit_step = (int)ut + 1;
                for (int r = (int)ut + 1; r < TOTAL_UT; ++r) {
                    tel.exit_probs[r] = (r == TOTAL_UT - 1) ? remaining : 0.0f;
                }
                // Carry over KV from ut to ut+1..3 so future tokens attending to `pos` in deeper loops see valid KV!
                if (ut + 1u < (uint32_t)TOTAL_UT) {
                    vkResetCommandBuffer(cmd_, 0);
                    VkCommandBufferBeginInfo cbi{};
                    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    vkBeginCommandBuffer(cmd_, &cbi);
                    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout_, 0, 1, &dset_, 0, nullptr);
                    PushConst pc{};
                    pc.p0 = ut; pc.p1 = TOTAL_UT; pc.p2 = (uint32_t)pos;
                    pc.p3 = (uint32_t)max_ctx_; pc.p4 = k_stride_u32_; pc.p5 = 20u;
                    cmd_dispatch(OP_KV_COPY_UT, pc, (uint32_t)(L * N_HEADS), 1u);
                    submit_and_wait();
                }
                break;
            }
        }
        (void)executed_uts;
    }

    // Exact modeling_ouro.py lines 770-782 & 828-848 exit PDF + threshold selection
    static void compute_exit_telemetry(const float* gate_logits, float exit_threshold, int n_ut, StepTelemetry& tel) {
        float remaining = 1.0f;
        float cum_p = 0.0f;
        int chosen = n_ut - 1;
        bool found = false;
        for (int ut = 0; ut < n_ut; ++ut) {
            float lam = 1.0f / (1.0f + std::exp(-gate_logits[ut]));
            float p = (ut < n_ut - 1) ? (lam * remaining) : remaining;
            tel.exit_probs[ut] = p;
            remaining *= (1.0f - lam);
            cum_p += p;
            if (!found && cum_p >= exit_threshold) {
                chosen = ut;
                found = true;
            }
        }
        tel.exit_step = chosen + 1; // 1..4
    }

    // Parallel AVX-512 / AVX2 BF16 lm_head matvec
    void compute_lm_head(const float* h, float* out_logits, float& out_max_logit) {
        pool_.parallel_for(VOCAB, [&](int r0, int r1) {
            detail::bf16_gemv_rows(lm_head_bf16_.data(), h, out_logits, r0, r1, H);
        });
        float mx = out_logits[0];
        for (int i = 1; i < VOCAB; ++i) {
            if (out_logits[i] > mx) mx = out_logits[i];
        }
        out_max_logit = mx;
    }

    static int sample_token(const float* logits, float temp, std::mt19937& rng) {
        if (temp <= 1e-5f) {
            int best = 0;
            float best_v = logits[0];
            for (int i = 1; i < VOCAB; ++i) {
                if (logits[i] > best_v) { best_v = logits[i]; best = i; }
            }
            return best;
        }
        // Top-K (40) + Top-P (0.95) temperature sampling
        constexpr int TOPK = 40;
        std::pair<float, int> top[TOPK];
        int filled = 0;
        float min_top = -std::numeric_limits<float>::infinity();
        int min_idx = 0;
        for (int i = 0; i < VOCAB; ++i) {
            float v = logits[i];
            if (filled < TOPK) {
                top[filled++] = {v, i};
                if (filled == TOPK) {
                    min_top = top[0].first; min_idx = 0;
                    for (int k = 1; k < TOPK; ++k) if (top[k].first < min_top) { min_top = top[k].first; min_idx = k; }
                }
            } else if (v > min_top) {
                top[min_idx] = {v, i};
                min_top = top[0].first; min_idx = 0;
                for (int k = 1; k < TOPK; ++k) if (top[k].first < min_top) { min_top = top[k].first; min_idx = k; }
            }
        }
        std::sort(top, top + filled, [](const auto& a, const auto& b) { return a.first > b.first; });

        float inv_t = 1.0f / temp;
        float max_v = top[0].first;
        float probs[TOPK];
        float sum = 0.0f;
        for (int k = 0; k < filled; ++k) {
            probs[k] = std::exp((top[k].first - max_v) * inv_t);
            sum += probs[k];
        }
        float inv_s = 1.0f / sum;
        float cum = 0.0f;
        int keep = filled;
        for (int k = 0; k < filled; ++k) {
            probs[k] *= inv_s;
            cum += probs[k];
            if (cum >= 0.95f) { keep = k + 1; break; }
        }
        float norm_p = 0.0f;
        for (int k = 0; k < keep; ++k) norm_p += probs[k];
        std::uniform_real_distribution<float> dist(0.0f, norm_p);
        float r = dist(rng);
        float acc = 0.0f;
        for (int k = 0; k < keep; ++k) {
            acc += probs[k];
            if (r <= acc) return top[k].second;
        }
        return top[0].second;
    }

    // Hold back incomplete trailing multi-byte UTF-8 sequence for clean streaming
    static std::string extract_valid_utf8_prefix(std::string& buf) {
        size_t n = buf.size();
        if (n == 0) return "";
        size_t cut = n;
        for (size_t back = 1; back <= 3 && back <= n; ++back) {
            unsigned char b = (unsigned char)buf[n - back];
            if ((b & 0x80u) == 0u) break; // ASCII ends cleanly
            if ((b & 0xC0u) != 0x80u) {
                // Leading byte of multi-byte UTF-8
                size_t need = ((b & 0xE0u) == 0xC0u) ? 2u : (((b & 0xF0u) == 0xE0u) ? 3u : 4u);
                if (back < need) cut = n - back;
                break;
            }
        }
        if (cut == 0) return "";
        std::string out = buf.substr(0, cut);
        buf.erase(0, cut);
        return out;
    }

    // -------------------------------------------------------------------------
    // State
    // -------------------------------------------------------------------------
    bool loaded_ = false;
    int max_ctx_ = 4096;
    int kv_pos_ = 0;
    uint32_t k_mode_ = 0u;
    uint32_t k_stride_u32_ = 33u;

    orochi::BpeTokenizer tok_;
    detail::ThreadPool pool_;

    std::vector<uint16_t> embed_bf16_;
    std::vector<uint16_t> lm_head_bf16_;
    std::vector<float> logits_buf_;
    uint64_t base_weights_checksum_ = 0;

    LayerWeights layer_w_[L]{};
    LayerAux layer_aux_[L]{};
    uint32_t aux_final_norm_off_ = 0;
    uint32_t aux_gate_off_ = 0;
    uint32_t aux_rope_off_ = 0;

    std::string gpu_name_;
    uint64_t allocated_vram_bytes_ = 0;

    VkInstance inst_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t qfam_ = 0;
    VkPhysicalDeviceMemoryProperties mem_props_{};

    VkCommandPool cpool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkDescriptorPool dpool_ = VK_NULL_HANDLE;
    VkDescriptorSet dset_ = VK_NULL_HANDLE;
    VkPipelineLayout pl_layout_ = VK_NULL_HANDLE;
    VkPipeline pipes_[10]{};

    VkBuf b_weights_{};
    VkBuf b_aux_{};
    VkBuf b_act_{};
    VkBuf b_k_{};
    VkBuf b_v_{};
    VkBuf b_out_{};
    VkBuf b_io_{};
};

} // namespace orochi::ouro
