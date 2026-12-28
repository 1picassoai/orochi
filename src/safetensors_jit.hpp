#pragma once
// safetensors_jit.hpp — Native C++17 Probe-Driven 1-Shard Streaming Safetensors + Hybrid S4/S3/VQ4 Dense & Dual-Brain MoE JIT + Local .oro Cache
// ZERO Python, ZERO PyTorch, ZERO bespoke Hugging Face repos, ZERO 60 GB disk blowup!
// Supports Standard GQA Dense, Hybrid DeltaNet Dense (Qwen3.5-27B 55.6 GB), AND Hybrid/Standard MoE (Qwen3.5-35B-A3B 71.9 GB, Qwen3-30B-A3B, Mixtral)!
#include "model_config.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace orochi {

static constexpr uint8_t FMT_S4  = 0; // 4.500 bpw (4-bit symmetric + FP32 per-32 scale) — HARD PRECISION FLOOR!
// ZERO 2-bit, ZERO 3-bit anywhere in OROCHI!

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}
static inline uint16_t f32_to_bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}
static inline float fp16_to_f32(uint16_t h) {
#ifdef __F16C__
    return _cvtsh_ss(h);
#else
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else { float v = std::ldexp((float)m, -24); return (h & 0x8000u) ? -v : v; }
    } else if (e == 31) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    float f; std::memcpy(&f, &u, 4); return f;
#endif
}
static inline uint16_t f32_to_fp16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        return (uint16_t)(sign | ((mant + (1u << (shift - 1u))) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

static inline void quant128_s4_magic(const float* src, uint32_t* dst_q16, uint16_t* dst_s16) {
    float amax = 0.0f;
    for (int i = 0; i < 128; ++i) { float a = std::fabs(src[i]); if (a > amax) amax = a; }
    float sc_f = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
    uint16_t s16 = f32_to_fp16(sc_f);
    *dst_s16 = s16;
    float sc = fp16_to_f32(s16);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    static constexpr int SH[8] = {0, 16, 4, 20, 8, 24, 12, 28};
    for (int g = 0; g < 4; ++g) {
        for (int u = 0; u < 4; ++u) {
            uint32_t w = 0;
            const float* p = src + g * 32 + u * 8;
            for (int k = 0; k < 8; ++k) {
                int q = (int)std::lrintf(p[k] * inv);
                if (q < -8) q = -8; else if (q > 7) q = 7;
                w |= ((uint32_t)(q + 8) & 0xFu) << SH[k];
            }
            dst_q16[g * 4 + u] = w;
        }
    }
}

static inline size_t s4_row_s16_stride(int K) {
    return (size_t)(((K >> 7) + 1) & ~1); // number of uint16_t entries per row (even -> 4-byte aligned!)
}
static inline uint64_t s4_scale_bytes(int M, int K) {
    return (((uint64_t)M * (uint64_t)s4_row_s16_stride(K) * 2ULL) + 15ULL) & ~15ULL;
}

struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_begin = 0, data_end = 0, header_base = 0;
};

struct S4Matrix {
    int M = 0, K = 0;
    uint64_t off_q = 0, off_s = 0;
    int slab_id = 0;    // 0 = GPU slab0, 1 = GPU slab1, -1 = CPU RAM slab
    uint8_t fmt = FMT_S4;
};

struct DenseLayerWeights {
    bool is_lin = false;
    int lin_idx = -1, full_idx = -1;
    S4Matrix wq, wk, wv, wo;
    S4Matrix wqkv, wz, wout;
    S4Matrix wgate, wup, wdown; // Dense MLP OR MoE shared_expert!
    S4Matrix cpu_cold_up, cpu_cold_downT; // Dense GPU-Gated Split-Neuron cold pool in Host RAM!
    bool mlp_on_gpu = true;

    uint32_t in_ln_off = 0, post_ln_off = 0;
    uint32_t pre_ff_ln_off = 0, post_ff_ln_off = 0;
    uint32_t q_norm_off = 0, k_norm_off = 0;
    uint32_t q_bias_off = 0, k_bias_off = 0, v_bias_off = 0;
    uint32_t conv1d_off = 0, alog_off = 0, dt_bias_off = 0, lin_norm_off = 0, in_a_off = 0, in_b_off = 0;
    float layer_scalar = 1.0f;
    int head_dim = 0, n_kv = 0;
    bool has_qk_norm = false;
    bool has_qkv_bias = false;
    bool has_post_norms = false;
    bool k_eq_v = false;
    bool is_sliding = false;

    // MoE layer fields (when cfg.is_moe == true)
    bool is_dense_layer = false; // e.g. GLM-4.5-Air layer 0 (first_k_dense_replace)
    bool has_shared_expert = false;
    bool has_shared_gate = false;
    bool has_router_bias = false;
    uint32_t router_off = 0, sh_gate_off = 0, router_bias_off = 0;
    int gpu_hot_experts = 0;
    int gpu_exp_slab = 0;
    uint64_t gpu_exp_off = 0;
    uint64_t cpu_exp_off = 0;
};

// Demand-paged raw byte slab: uses calloc() (0 MiB physical RAM until first page write on Linux!)
// eliminating 2x RSS spikes when repacking large 30B+ dense models on 32 GB RAM machines.
struct ByteSlab {
    uint8_t* ptr = nullptr;
    size_t   len = 0;
    ByteSlab() = default;
    ~ByteSlab() { clear(); }
    ByteSlab(const ByteSlab&) = delete;
    ByteSlab& operator=(const ByteSlab&) = delete;
    ByteSlab(ByteSlab&& o) noexcept : ptr(o.ptr), len(o.len) { o.ptr = nullptr; o.len = 0; }
    ByteSlab& operator=(ByteSlab&& o) noexcept {
        if (this != &o) { clear(); ptr = o.ptr; len = o.len; o.ptr = nullptr; o.len = 0; }
        return *this;
    }
    uint8_t* data() noexcept { return ptr; }
    const uint8_t* data() const noexcept { return ptr; }
    size_t size() const noexcept { return len; }
    bool empty() const noexcept { return len == 0; }
    void clear() noexcept { if (ptr) { std::free(ptr); ptr = nullptr; } len = 0; }
    void resize(size_t n) {
        clear();
        if (n > 0) {
            ptr = (uint8_t*)std::calloc(n, 1);
            len = ptr ? n : 0;
        }
    }
    void assign(size_t n, uint8_t val) {
        resize(n);
        if (val != 0 && ptr && len > 0) std::memset(ptr, val, len);
    }
    void swap(ByteSlab& o) noexcept { std::swap(ptr, o.ptr); std::swap(len, o.len); }
};

struct JitPackedModel {
    ModelConfig cfg;
    uint64_t raw_model_bytes = 0;
    double jit_compress_sec = 0.0;
    bool loaded_from_cache = false;

    ByteSlab gpu_slab0;
    ByteSlab gpu_slab1;
    ByteSlab gpu_slab2;
    ByteSlab gpu_slab3;
    ByteSlab cpu_slab;

    uint8_t* gpu_slab_ptr(int sid) {
        if (sid == 0) return gpu_slab0.data();
        if (sid == 1) return gpu_slab1.data();
        if (sid == 2) return gpu_slab2.data();
        if (sid == 3) return gpu_slab3.data();
        return cpu_slab.data();
    }
    const uint8_t* gpu_slab_ptr(int sid) const {
        if (sid == 0) return gpu_slab0.data();
        if (sid == 1) return gpu_slab1.data();
        if (sid == 2) return gpu_slab2.data();
        if (sid == 3) return gpu_slab3.data();
        return cpu_slab.data();
    }
    std::vector<float>   misc_f32;
    uint32_t final_norm_off = 0;

    std::vector<uint16_t> embed_bf16;
    std::vector<uint16_t> lm_bf16;
    std::vector<int8_t>   lm_col_i8;
    std::vector<float>    lm_col_sc;

    std::vector<DenseLayerWeights> layers;
    int gpu_mlp_layers = 0;
    int vq4_matrix_count = 0;
    int s3_matrix_count = 0;

    // Fixed per-expert packed S4 layout (when cfg.is_moe == true)
    uint64_t exp_one_bytes = 0;
    uint64_t exp_off_gq = 0, exp_off_gs = 0;
    uint64_t exp_off_uq = 0, exp_off_us = 0;
    uint64_t exp_off_dq = 0, exp_off_ds = 0;
    int gpu_hot_per_layer = 0;

    const uint16_t* lm_bf16_ptr() const {
        return lm_bf16.empty() ? embed_bf16.data() : lm_bf16.data();
    }
};

static bool parse_safetensors_header(const std::string& path,
                                     std::unordered_map<std::string, TensorInfo>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint64_t hlen = 0;
    if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > 64ULL * 1024 * 1024) { std::fclose(f); return false; }
    std::string hdr(hlen, '\0');
    if (std::fread(&hdr[0], 1, hlen, f) != hlen) { std::fclose(f); return false; }
    std::fclose(f);

    size_t p = 0;
    while (p < hdr.size()) {
        size_t q1 = hdr.find('"', p); if (q1 == std::string::npos) break;
        size_t q2 = hdr.find('"', q1 + 1); if (q2 == std::string::npos) break;
        std::string key = hdr.substr(q1 + 1, q2 - q1 - 1);
        size_t col = hdr.find(':', q2 + 1); if (col == std::string::npos) break;
        size_t val = col + 1;
        while (val < hdr.size() && (hdr[val] == ' ' || hdr[val] == '\t' || hdr[val] == '\n')) ++val;
        if (val >= hdr.size() || hdr[val] != '{') { p = val + 1; continue; }
        int depth = 0; size_t obj_end = val;
        for (; obj_end < hdr.size(); ++obj_end) {
            if (hdr[obj_end] == '{') depth++;
            else if (hdr[obj_end] == '}') { depth--; if (depth == 0) break; }
        }
        if (key != "__metadata__") {
            std::string sub = hdr.substr(val, obj_end - val + 1);
            TensorInfo ti;
            ti.header_base = 8 + hlen;
            ti.dtype = ModelConfig::get_str(sub, "dtype", "");
            size_t sp = 0;
            if (ModelConfig::find_key(sub, "shape", sp) && sub[sp] == '[') {
                size_t k = sp + 1;
                while (k < sub.size() && sub[k] != ']') {
                    while (k < sub.size() && (sub[k] == ' ' || sub[k] == ',')) ++k;
                    if (k < sub.size() && sub[k] != ']') {
                        char* ep = nullptr;
                        int64_t d = std::strtoll(sub.c_str() + k, &ep, 10);
                        if (ep == sub.c_str() + k) break;
                        ti.shape.push_back(d);
                        k = (size_t)(ep - sub.c_str());
                    }
                }
            }
            size_t op = 0;
            if (ModelConfig::find_key(sub, "data_offsets", op) && sub[op] == '[') {
                char* e1 = nullptr;
                ti.data_begin = std::strtoull(sub.c_str() + op + 1, &e1, 10);
                while (*e1 == ' ' || *e1 == ',') ++e1;
                ti.data_end = std::strtoull(e1, nullptr, 10);
            }
            if (!ti.dtype.empty() && ti.data_end > ti.data_begin) out[key] = std::move(ti);
        }
        p = obj_end + 1;
    }
    return true;
}

struct MappedShard {
#ifdef _WIN32
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap  = nullptr;
    const uint8_t* ptr = nullptr;
    size_t sz = 0;
    bool open_file(const std::string& path) {
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(hFile, &li) || li.QuadPart <= 0) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; return false; }
        sz = (size_t)li.QuadPart;
        hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; return false; }
        void* p = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (!p) { CloseHandle(hMap); hMap = nullptr; CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; return false; }
        ptr = (const uint8_t*)p;
        return true;
    }
    void close_file() {
        if (ptr) { UnmapViewOfFile(ptr); ptr = nullptr; }
        if (hMap) { CloseHandle(hMap); hMap = nullptr; }
        if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
    }
#else
    int fd = -1; const uint8_t* ptr = nullptr; size_t sz = 0;
    bool open_file(const std::string& path) {
        fd = open(path.c_str(), O_RDONLY); if (fd < 0) return false;
        struct stat st{}; fstat(fd, &st); sz = (size_t)st.st_size;
        void* p = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { close(fd); fd = -1; return false; }
        ptr = (const uint8_t*)p; madvise(p, sz, MADV_SEQUENTIAL); return true;
    }
    void close_file() {
        if (ptr) { munmap((void*)ptr, sz); ptr = nullptr; }
        if (fd >= 0) { close(fd); fd = -1; }
    }
#endif
    ~MappedShard() { close_file(); }
};

static inline void read_row_f32(const uint8_t* base, const std::string& dtype, int64_t row, int K, float* dst) {
    if (dtype == "BF16") {
        const uint16_t* p = (const uint16_t*)base + row * K;
        for (int i = 0; i < K; ++i) dst[i] = bf16_to_f32(p[i]);
    } else if (dtype == "F16") {
        const uint16_t* p = (const uint16_t*)base + row * K;
        for (int i = 0; i < K; ++i) dst[i] = fp16_to_f32(p[i]);
    } else {
        std::memcpy(dst, (const float*)base + row * K, (size_t)K * sizeof(float));
    }
}

struct OroCacheHeader {
    char magic[8]; // "OROCHI4\0"
    uint64_t raw_model_bytes;
    uint64_t vram_budget_mb;
    uint32_t final_norm_off;
    int32_t  gpu_mlp_layers;
    int32_t  vq4_matrix_count;
    int32_t  s3_matrix_count;
    int32_t  has_qk_norm;
    int32_t  has_qkv_bias;
    int32_t  gpu_hot_per_layer;
    uint32_t n_layers;
    uint64_t exp_one_bytes, exp_off_gq, exp_off_gs, exp_off_uq, exp_off_us, exp_off_dq, exp_off_ds;
    uint64_t n_gpu0, n_gpu1, n_cpu, n_misc, n_emb, n_lm, n_lmi8, n_lmsc;
    uint64_t n_gpu2, n_gpu3;
};

struct DenseLayerWeightsV5 {
    bool is_lin = false;
    int lin_idx = -1, full_idx = -1;
    S4Matrix wq, wk, wv, wo;
    S4Matrix wqkv, wz, wout;
    S4Matrix wgate, wup, wdown;
    S4Matrix cpu_cold_up, cpu_cold_downT;
    bool mlp_on_gpu = true;
    uint32_t in_ln_off = 0, post_ln_off = 0;
    uint32_t q_norm_off = 0, k_norm_off = 0;
    uint32_t q_bias_off = 0, k_bias_off = 0, v_bias_off = 0;
    uint32_t conv1d_off = 0, alog_off = 0, dt_bias_off = 0, lin_norm_off = 0, in_a_off = 0, in_b_off = 0;
    bool has_qk_norm = false;
    bool has_qkv_bias = false;
    bool has_shared_expert = false;
    bool has_shared_gate = false;
    uint32_t router_off = 0, sh_gate_off = 0;
    int gpu_hot_experts = 0;
    int gpu_exp_slab = 0;
    uint64_t gpu_exp_off = 0;
    uint64_t cpu_exp_off = 0;
};

// Windows MSVCRT _read/_write truncate counts to 32-bit int (>2 GiB single calls hang/fail on Windows).
// Always stream large cache slabs in <=64 MiB chunks across all platforms.
static inline bool oro_fread_chunked(FILE* f, void* ptr, size_t bytes) {
    uint8_t* p = static_cast<uint8_t*>(ptr);
    constexpr size_t CHUNK = 64ULL * 1024ULL * 1024ULL;
    size_t off = 0;
    while (off < bytes) {
        size_t cur = std::min(CHUNK, bytes - off);
        if (std::fread(p + off, 1, cur, f) != cur) return false;
        off += cur;
    }
    return true;
}

static inline bool oro_fwrite_chunked(FILE* f, const void* ptr, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    constexpr size_t CHUNK = 64ULL * 1024ULL * 1024ULL;
    size_t off = 0;
    while (off < bytes) {
        size_t cur = std::min(CHUNK, bytes - off);
        if (std::fwrite(p + off, 1, cur, f) != cur) return false;
        off += cur;
    }
    return true;
}

static bool try_load_oro_cache(const std::string& cache_path, uint64_t vram_budget_bytes, JitPackedModel& out) {
    FILE* f = std::fopen(cache_path.c_str(), "rb");
    if (!f) return false;
    OroCacheHeader h{};
    if (std::fread(&h, sizeof(h), 1, f) != 1) { std::fclose(f); return false; }
    bool is_v5 = (std::memcmp(h.magic, "OROCHI5", 7) == 0);
    bool is_v6 = (std::memcmp(h.magic, "OROCHI6", 7) == 0);
    bool is_v7 = (std::memcmp(h.magic, "OROCHI7", 7) == 0);
    bool is_v8 = (std::memcmp(h.magic, "OROCHI8", 7) == 0);
    if (!is_v5 && !is_v6 && !is_v8) { std::fclose(f); return false; }
    (void)is_v7;
    if (!is_v8) {
        // Older v5/v6 header was 16 bytes shorter (no n_gpu2/n_gpu3); rewind 16 bytes!
        std::fseek(f, -16, SEEK_CUR);
        h.n_gpu2 = 256; h.n_gpu3 = 256;
    }
    uint64_t tot_gpu_cache = h.n_gpu0 + h.n_gpu1 + (is_v8 ? (h.n_gpu2 + h.n_gpu3) : 0ULL);
    if (tot_gpu_cache > vram_budget_bytes + 256ULL * 1024 * 1024) { std::fclose(f); return false; }
    if ((int)h.n_layers != out.cfg.num_hidden_layers) { std::fclose(f); return false; }

    auto t0 = std::chrono::steady_clock::now();
    out.raw_model_bytes   = h.raw_model_bytes;
    out.final_norm_off    = h.final_norm_off;
    out.gpu_mlp_layers    = h.gpu_mlp_layers;
    out.vq4_matrix_count  = h.vq4_matrix_count;
    out.s3_matrix_count   = h.s3_matrix_count;
    out.cfg.has_qk_norm   = (h.has_qk_norm != 0);
    out.cfg.has_qkv_bias  = (h.has_qkv_bias != 0);
    out.gpu_hot_per_layer = h.gpu_hot_per_layer;
    out.exp_one_bytes     = h.exp_one_bytes;
    out.exp_off_gq = h.exp_off_gq; out.exp_off_gs = h.exp_off_gs;
    out.exp_off_uq = h.exp_off_uq; out.exp_off_us = h.exp_off_us;
    out.exp_off_dq = h.exp_off_dq; out.exp_off_ds = h.exp_off_ds;

    out.layers.resize(h.n_layers);
    out.gpu_slab0.resize(h.n_gpu0);
    out.gpu_slab1.resize(h.n_gpu1);
    out.gpu_slab2.resize(std::max<uint64_t>(256, h.n_gpu2));
    out.gpu_slab3.resize(std::max<uint64_t>(256, h.n_gpu3));
    out.cpu_slab.resize(h.n_cpu);
    out.misc_f32.resize(h.n_misc);
    out.embed_bf16.resize(h.n_emb);
    out.lm_bf16.resize(h.n_lm);
    out.lm_col_i8.resize(h.n_lmi8);
    out.lm_col_sc.resize(h.n_lmsc);

    bool ok = true;
    auto rd = [&](void* p, size_t bytes) { if (ok && bytes > 0 && !oro_fread_chunked(f, p, bytes)) ok = false; };
    if (is_v5) {
        std::vector<DenseLayerWeightsV5> lv5(h.n_layers);
        rd(lv5.data(), lv5.size() * sizeof(DenseLayerWeightsV5));
        for (size_t i = 0; i < h.n_layers; ++i) {
            auto& d = out.layers[i]; const auto& s = lv5[i];
            d.is_lin = s.is_lin; d.lin_idx = s.lin_idx; d.full_idx = s.full_idx;
            d.wq = s.wq; d.wk = s.wk; d.wv = s.wv; d.wo = s.wo;
            d.wqkv = s.wqkv; d.wz = s.wz; d.wout = s.wout;
            d.wgate = s.wgate; d.wup = s.wup; d.wdown = s.wdown;
            d.cpu_cold_up = s.cpu_cold_up; d.cpu_cold_downT = s.cpu_cold_downT;
            d.mlp_on_gpu = s.mlp_on_gpu;
            d.in_ln_off = s.in_ln_off; d.post_ln_off = s.post_ln_off;
            d.q_norm_off = s.q_norm_off; d.k_norm_off = s.k_norm_off;
            d.q_bias_off = s.q_bias_off; d.k_bias_off = s.k_bias_off; d.v_bias_off = s.v_bias_off;
            d.conv1d_off = s.conv1d_off; d.alog_off = s.alog_off; d.dt_bias_off = s.dt_bias_off;
            d.lin_norm_off = s.lin_norm_off; d.in_a_off = s.in_a_off; d.in_b_off = s.in_b_off;
            d.has_qk_norm = s.has_qk_norm; d.has_qkv_bias = s.has_qkv_bias;
            d.has_shared_expert = s.has_shared_expert; d.has_shared_gate = s.has_shared_gate;
            d.router_off = s.router_off; d.sh_gate_off = s.sh_gate_off;
            d.gpu_hot_experts = s.gpu_hot_experts; d.gpu_exp_slab = s.gpu_exp_slab;
            d.gpu_exp_off = s.gpu_exp_off; d.cpu_exp_off = s.cpu_exp_off;
            d.head_dim = out.cfg.layer_head_dim((int)i);
            d.n_kv = out.cfg.layer_n_kv((int)i);
        }
    } else {
        rd(out.layers.data(), out.layers.size() * sizeof(DenseLayerWeights));
    }
    rd(out.gpu_slab0.data(),  out.gpu_slab0.size());
    rd(out.gpu_slab1.data(),  out.gpu_slab1.size());
    if (is_v8) {
        rd(out.gpu_slab2.data(), out.gpu_slab2.size());
        rd(out.gpu_slab3.data(), out.gpu_slab3.size());
    }
    rd(out.cpu_slab.data(),   out.cpu_slab.size());
    rd(out.misc_f32.data(),   out.misc_f32.size() * 4);
    rd(out.embed_bf16.data(), out.embed_bf16.size() * 2);
    rd(out.lm_bf16.data(),    out.lm_bf16.size() * 2);
    rd(out.lm_col_i8.data(),  out.lm_col_i8.size());
    rd(out.lm_col_sc.data(),  out.lm_col_sc.size() * 4);
    std::fclose(f);
    if (!ok) return false;

    out.jit_compress_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out.loaded_from_cache = true;
    printf("[OROCHI CACHE HIT] Loaded local JIT slabs (%.2f GiB GPU + %.2f GiB RAM) in %.2fs — 0s re-compression!\n",
           (double)tot_gpu_cache / 1073741824.0, (double)h.n_cpu / 1073741824.0, out.jit_compress_sec);
    fflush(stdout);
    return true;
}

static void try_save_oro_cache(const std::string& cache_path, uint64_t vram_budget_bytes, const JitPackedModel& m) {
    uint64_t need = sizeof(OroCacheHeader) + m.layers.size() * sizeof(DenseLayerWeights)
                  + m.gpu_slab0.size() + m.gpu_slab1.size() + m.gpu_slab2.size() + m.gpu_slab3.size() + m.cpu_slab.size()
                  + m.misc_f32.size() * 4 + m.embed_bf16.size() * 2 + m.lm_bf16.size() * 2
                  + m.lm_col_i8.size() + m.lm_col_sc.size() * 4;
#ifdef _WIN32
    {
        size_t sl = cache_path.find_last_of("/\\");
        std::string dir = (sl != std::string::npos) ? cache_path.substr(0, sl) : ".";
        if (dir.size() == 2 && dir[1] == ':') dir += "\\";
        ULARGE_INTEGER avail_bytes{};
        if (GetDiskFreeSpaceExA(dir.c_str(), &avail_bytes, nullptr, nullptr)) {
            uint64_t avail = (uint64_t)avail_bytes.QuadPart;
            if (avail < need + 512ULL * 1024 * 1024) {
                printf("[OROCHI CACHE] Skipping local disk cache (need %.2f GiB, %.2f GiB free).\n",
                       (double)need / 1073741824.0, (double)avail / 1073741824.0);
                fflush(stdout);
                return;
            }
        }
    }
#else
    struct statvfs sv{};
    size_t sl = cache_path.rfind('/');
    std::string dir = (sl != std::string::npos) ? (sl == 0 ? "/" : cache_path.substr(0, sl)) : ".";
    if (statvfs(dir.c_str(), &sv) == 0) {
        uint64_t avail = (uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize;
        if (avail < need + 512ULL * 1024 * 1024) {
            printf("[OROCHI CACHE] Skipping local disk cache (need %.2f GiB, %.2f GiB free).\n",
                   (double)need / 1073741824.0, (double)avail / 1073741824.0);
            fflush(stdout);
            return;
        }
    }
#endif
    std::string tmp = cache_path + ".part";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    printf("[OROCHI CACHE] Saving %.2f GiB local cache to %s...\n",
           (double)need / 1073741824.0, cache_path.c_str());
    fflush(stdout);
    OroCacheHeader h{};
    std::memcpy(h.magic, "OROCHI8", 8);
    h.raw_model_bytes   = m.raw_model_bytes;
    h.vram_budget_mb    = vram_budget_bytes >> 20;
    h.final_norm_off    = m.final_norm_off;
    h.gpu_mlp_layers    = m.gpu_mlp_layers;
    h.vq4_matrix_count  = m.vq4_matrix_count;
    h.s3_matrix_count   = m.s3_matrix_count;
    h.has_qk_norm       = m.cfg.has_qk_norm ? 1 : 0;
    h.has_qkv_bias      = m.cfg.has_qkv_bias ? 1 : 0;
    h.gpu_hot_per_layer = m.gpu_hot_per_layer;
    h.n_layers          = (uint32_t)m.layers.size();
    h.exp_one_bytes     = m.exp_one_bytes;
    h.exp_off_gq = m.exp_off_gq; h.exp_off_gs = m.exp_off_gs;
    h.exp_off_uq = m.exp_off_uq; h.exp_off_us = m.exp_off_us;
    h.exp_off_dq = m.exp_off_dq; h.exp_off_ds = m.exp_off_ds;
    h.n_gpu0 = m.gpu_slab0.size(); h.n_gpu1 = m.gpu_slab1.size(); h.n_cpu = m.cpu_slab.size();
    h.n_gpu2 = m.gpu_slab2.size(); h.n_gpu3 = m.gpu_slab3.size();
    h.n_misc = m.misc_f32.size();  h.n_emb  = m.embed_bf16.size(); h.n_lm  = m.lm_bf16.size();
    h.n_lmi8 = m.lm_col_i8.size(); h.n_lmsc = m.lm_col_sc.size();

    bool ok = true;
    auto wr = [&](const void* p, size_t bytes) { if (ok && bytes > 0 && !oro_fwrite_chunked(f, p, bytes)) ok = false; };
    wr(&h, sizeof(h));
    wr(m.layers.data(),     m.layers.size() * sizeof(DenseLayerWeights));
    wr(m.gpu_slab0.data(),  m.gpu_slab0.size());
    wr(m.gpu_slab1.data(),  m.gpu_slab1.size());
    wr(m.gpu_slab2.data(),  m.gpu_slab2.size());
    wr(m.gpu_slab3.data(),  m.gpu_slab3.size());
    wr(m.cpu_slab.data(),   m.cpu_slab.size());
    wr(m.misc_f32.data(),   m.misc_f32.size() * 4);
    wr(m.embed_bf16.data(), m.embed_bf16.size() * 2);
    wr(m.lm_bf16.data(),    m.lm_bf16.size() * 2);
    wr(m.lm_col_i8.data(),  m.lm_col_i8.size());
    wr(m.lm_col_sc.data(),  m.lm_col_sc.size() * 4);
    if (ok && std::fflush(f) != 0) ok = false;
    if (std::fclose(f) != 0) ok = false;
    if (ok) {
#ifdef _WIN32
        MoveFileExA(tmp.c_str(), cache_path.c_str(), MOVEFILE_REPLACE_EXISTING);
#else
        std::rename(tmp.c_str(), cache_path.c_str());
#endif
        printf("[OROCHI CACHE SAVED] %s (%.2f GiB) -> next boot takes ~5 seconds!\n",
               cache_path.c_str(), (double)need / 1073741824.0);
    } else {
        std::remove(tmp.c_str());
        fprintf(stderr, "[OROCHI CACHE WARN] Disk cache write failed for %s — continuing without cache.\n",
                cache_path.c_str());
    }
    fflush(stdout);
}

static bool jit_compress_streaming(const std::string& meta_dir,
                                   const std::string& hf_repo,
                                   uint64_t vram_budget_bytes,
                                   int n_threads,
                                   bool use_cache,
                                   JitPackedModel& out,
                                   double max_community_gb = 75.0) {
    auto t0 = std::chrono::steady_clock::now();
    if (!out.cfg.load(meta_dir)) return false;

    std::string cache_path = meta_dir + "/orochi_jit_v4.oro";
    if (use_cache && try_load_oro_cache(cache_path, vram_budget_bytes, out)) {
        return true;
    }

    std::vector<std::string> shard_names;
    std::set<std::string> all_tensor_names;
    uint64_t est_raw_bytes = 0;

    std::string idx_txt = ModelConfig::read_file_str(meta_dir + "/model.safetensors.index.json");
    if (!idx_txt.empty()) {
        size_t tp = 0;
        if (ModelConfig::find_key(idx_txt, "total_size", tp)) {
            est_raw_bytes = std::strtoull(idx_txt.c_str() + tp, nullptr, 10);
        }
        size_t wm = 0;
        if (ModelConfig::find_key(idx_txt, "weight_map", wm)) {
            size_t p = idx_txt.find('{', wm);
            if (p != std::string::npos) {
                ++p;
                std::set<std::string> uniq_sh;
                while (p < idx_txt.size() && idx_txt[p] != '}') {
                    size_t q1 = idx_txt.find('"', p); if (q1 == std::string::npos) break;
                    size_t q2 = idx_txt.find('"', q1 + 1); if (q2 == std::string::npos) break;
                    std::string tname = idx_txt.substr(q1 + 1, q2 - q1 - 1);
                    size_t col = idx_txt.find(':', q2 + 1); if (col == std::string::npos) break;
                    size_t v1 = idx_txt.find('"', col + 1); if (v1 == std::string::npos) break;
                    size_t v2 = idx_txt.find('"', v1 + 1); if (v2 == std::string::npos) break;
                    std::string sname = idx_txt.substr(v1 + 1, v2 - v1 - 1);
                    all_tensor_names.insert(tname);
                    uniq_sh.insert(sname);
                    p = v2 + 1;
                    while (p < idx_txt.size() && (idx_txt[p] == ' ' || idx_txt[p] == ',' || idx_txt[p] == '\n' || idx_txt[p] == '\r')) ++p;
                }
                for (const auto& s : uniq_sh) shard_names.push_back(s);
            }
        }
    } else {
        shard_names.push_back("model.safetensors");
    }

    double cap_gb = out.cfg.is_moe ? 260.0 : max_community_gb;
    if (const char* mg = std::getenv("OROCHI_MAX_GB")) cap_gb = std::max(cap_gb, std::atof(mg));
    if (est_raw_bytes > 0 && (double)est_raw_bytes / 1e9 > cap_gb) {
        fprintf(stderr,
                "[OROCHI] Model size %.2f GB exceeds the default %.0f GB memory safety cap.\n"
                "Set OROCHI_MAX_GB=<gb> to raise this limit, or visit https://orochi.juvina.ai for enterprise support.\n",
                (double)est_raw_bytes / 1e9, cap_gb);
        return false;
    }
    out.raw_model_bytes = est_raw_bytes;

    std::string pfx = "model.";
    if (all_tensor_names.count("model.language_model.embed_tokens.weight")) pfx = "model.language_model.";
    else if (!all_tensor_names.empty() && !all_tensor_names.count("model.embed_tokens.weight") && all_tensor_names.count("embed_tokens.weight")) pfx = "";

    const auto& C = out.cfg;
    int first_full = 0;
    for (int li = 0; li < C.num_hidden_layers; ++li) if (!C.is_linear_layer(li)) { first_full = li; break; }
    std::string f0p = pfx + "layers." + std::to_string(first_full) + ".self_attn.";
    if (!all_tensor_names.empty()) {
        out.cfg.has_qk_norm      = all_tensor_names.count(f0p + "q_norm.weight") > 0;
        out.cfg.has_qkv_bias     = all_tensor_names.count(f0p + "q_proj.bias") > 0;
        if (all_tensor_names.count(pfx + "layers.0.pre_feedforward_layernorm.weight") > 0) out.cfg.has_post_norms = true;
        if (all_tensor_names.count(pfx + "layers.0.layer_scalar") > 0) out.cfg.has_layer_scalar = true;
    }

    auto s4_bytes = [](int M, int K) -> uint64_t {
        return (((uint64_t)M * (K / 2) + 15ULL) & ~15ULL) + s4_scale_bytes(M, K);
    };

    int H = C.hidden_size, I = C.intermediate_size;
    int MI = C.moe_intermediate_size, SI = C.shared_expert_intermediate_size;
    int lin_kdim = C.lin_nk * C.lin_kd;
    int lin_vdim = C.lin_nv * C.lin_vd;
    int lin_c = lin_kdim * 2 + lin_vdim;

    const uint64_t MAX_SLAB = 3850ULL * 1024 * 1024;
    uint64_t gpu_avail = std::min<uint64_t>(4ULL * MAX_SLAB, vram_budget_bytes);

    uint64_t full_attn_s4 = 0, lin_s4 = 0;
    for (int li = 0; li < C.num_hidden_layers; ++li) {
        if (C.is_linear_layer(li)) {
            lin_s4 += s4_bytes(lin_c, H) + s4_bytes(lin_vdim, H) + s4_bytes(H, lin_vdim);
        } else {
            int lhd = C.layer_head_dim(li);
            int lnkv = C.layer_n_kv(li);
            int lqdim = C.num_attention_heads * lhd;
            int lqout = C.has_q_gate ? (lqdim * 2) : lqdim;
            int lkvdim = lnkv * lhd;
            full_attn_s4 += s4_bytes(lqout, H) + s4_bytes(lkvdim, H) * (C.layer_k_eq_v(li) ? 1ULL : 2ULL) + s4_bytes(H, lqdim);
        }
    }
    uint64_t one_mlp_s4   = s4_bytes(I, H) * 2 + s4_bytes(H, I);
    (void)one_mlp_s4;

    bool dense_hot_mode = false;
    bool dense_gate_in_cpu = false;
    int dense_k_hot = I;
    bool moe_has_shared = false, moe_has_shgate = false, moe_has_rbias = false;
    std::string moe_sh_key = "mlp.shared_expert.";

    if (C.is_moe) {
        int first_moe = std::min(C.num_hidden_layers - 1, std::max(0, C.first_k_dense_replace));
        std::string lm = pfx + "layers." + std::to_string(first_moe) + ".";
        bool sh_plural = (!all_tensor_names.empty() && all_tensor_names.count(lm + "mlp.shared_experts.gate_proj.weight") > 0);
        if (sh_plural) moe_sh_key = "mlp.shared_experts.";
        moe_has_shared = (SI > 0) && (all_tensor_names.empty() || all_tensor_names.count(lm + moe_sh_key + "gate_proj.weight") > 0);
        moe_has_shgate = moe_has_shared && (all_tensor_names.empty() || all_tensor_names.count(lm + "mlp.shared_expert_gate.weight") > 0);
        moe_has_rbias  = (!all_tensor_names.empty() && all_tensor_names.count(lm + "mlp.gate.e_score_correction_bias") > 0);

        uint64_t g_qb = ((uint64_t)MI * (H / 2) + 15ULL) & ~15ULL;
        uint64_t g_sb = s4_scale_bytes(MI, H);
        uint64_t d_qb = ((uint64_t)H * (MI / 2) + 15ULL) & ~15ULL;
        uint64_t d_sb = s4_scale_bytes(H, MI);
        out.exp_off_gq = 0;
        out.exp_off_gs = g_qb;
        out.exp_off_uq = g_qb + g_sb;
        out.exp_off_us = out.exp_off_uq + g_qb;
        out.exp_off_dq = out.exp_off_us + g_sb;
        out.exp_off_ds = out.exp_off_dq + d_qb;
        out.exp_one_bytes = out.exp_off_ds + d_sb;

        int n_dense_l = std::min(C.num_hidden_layers, std::max(0, C.first_k_dense_replace));
        int n_moe_l   = std::max(1, C.num_hidden_layers - n_dense_l);
        uint64_t sh_bytes = moe_has_shared ? (s4_bytes(SI, H) * 2 + s4_bytes(H, SI)) : 0ULL;
        uint64_t bb_bytes = full_attn_s4 + lin_s4 + (uint64_t)n_dense_l * one_mlp_s4 + (uint64_t)n_moe_l * sh_bytes;
        uint64_t rem = (gpu_avail > bb_bytes + 160ULL * 1024 * 1024) ? (gpu_avail - bb_bytes - 160ULL * 1024 * 1024) : 0ULL;
        uint64_t per_l = rem / (uint64_t)n_moe_l;
        out.gpu_hot_per_layer = std::min(C.num_experts, (int)(per_l / std::max<uint64_t>(1ULL, out.exp_one_bytes)));
    }
    int n_gpu_dense_mlps = 0;
    if (!C.is_moe) {
        uint64_t bb_bytes = full_attn_s4 + lin_s4;
        uint64_t all_gate_s4 = (uint64_t)C.num_hidden_layers * s4_bytes(I, H);
        uint64_t rem_all = (gpu_avail > bb_bytes + 64ULL * 1024 * 1024) ? (gpu_avail - bb_bytes - 64ULL * 1024 * 1024) : 0ULL;
        n_gpu_dense_mlps = std::min(C.num_hidden_layers, (int)(rem_all / std::max<uint64_t>(1ULL, one_mlp_s4)));
        if (n_gpu_dense_mlps < C.num_hidden_layers) {
            dense_hot_mode = true;
            if (gpu_avail > bb_bytes + all_gate_s4 + 220ULL * 1024 * 1024) {
                uint64_t rem_hot = gpu_avail - bb_bytes - all_gate_s4 - 180ULL * 1024 * 1024;
                uint64_t row_bytes = (uint64_t)(H / 2) + (uint64_t)s4_row_s16_stride(H) * 2ULL;
                uint64_t per_layer_hot_bytes = rem_hot / (uint64_t)C.num_hidden_layers;
                int kh = (int)(per_layer_hot_bytes / (2ULL * row_bytes));
                dense_k_hot = std::min(I - 32, std::max(256, kh & ~31));
            } else {
                // Stage W_gate in host RAM before Dual-Brain 3-Tier auto-repacking (supports 62 GB+ Dense on 8 GB VRAM!)
                dense_gate_in_cpu = true;
                dense_k_hot = 256;
            }
            n_gpu_dense_mlps = C.num_hidden_layers;
        }
    }
    out.gpu_mlp_layers = C.is_moe ? C.num_hidden_layers : n_gpu_dense_mlps;

    uint64_t cur0 = 0, cur1 = 0, cur2 = 0, cur3 = 0, curc = 0;
    auto alloc_gpu = [&](int M, int K) -> S4Matrix {
        S4Matrix m{}; m.M = M; m.K = K; m.fmt = FMT_S4;
        uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
        uint64_t sb = s4_scale_bytes(M, K);
        uint64_t tot = qb + sb;
        if (cur0 + tot <= MAX_SLAB) {
            m.slab_id = 0; m.off_q = cur0; m.off_s = cur0 + qb; cur0 += tot;
        } else if (cur1 + tot <= MAX_SLAB) {
            m.slab_id = 1; m.off_q = cur1; m.off_s = cur1 + qb; cur1 += tot;
        } else if (cur2 + tot <= MAX_SLAB) {
            m.slab_id = 2; m.off_q = cur2; m.off_s = cur2 + qb; cur2 += tot;
        } else {
            m.slab_id = 3; m.off_q = cur3; m.off_s = cur3 + qb; cur3 += tot;
        }
        return m;
    };
    auto alloc_cpu = [&](int M, int K) -> S4Matrix {
        S4Matrix m{}; m.M = M; m.K = K; m.fmt = FMT_S4;
        uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
        uint64_t sb = s4_scale_bytes(M, K);
        m.slab_id = -1; m.off_q = curc; m.off_s = curc + qb; curc += qb + sb;
        return m;
    };
    auto alloc_misc = [&](int nf) -> uint32_t {
        uint32_t off = (uint32_t)out.misc_f32.size();
        out.misc_f32.resize(out.misc_f32.size() + nf, 0.0f);
        return off;
    };

    out.layers.resize(C.num_hidden_layers);
    std::unordered_map<std::string, S4Matrix*> mat_targets;
    std::unordered_map<std::string, uint32_t>  misc_targets;
    std::unordered_map<std::string, int> layer_scalar_l;
    std::unordered_map<std::string, int> fused_gate_up_layer;
    std::unordered_map<std::string, int> fused_down_layer;
    // Dense GPU-Gated Split-Neuron temporary staging + salience norms (freed right after hot/cold split!)
    std::vector<uint8_t> tmp_dense_slab;
    std::vector<S4Matrix> cpu_dgate, cpu_dup, cpu_ddownT;
    std::unordered_map<std::string, int> dense_hot_gate_l, dense_hot_up_l, dense_hot_down_l;
    std::vector<std::vector<float>> gn_sal, un_sal, dn_sal;
    uint64_t cur_tmp = 0;
    auto alloc_tmp = [&](int M, int K) -> S4Matrix {
        S4Matrix m{}; m.M = M; m.K = K; m.fmt = FMT_S4;
        uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
        uint64_t sb = s4_scale_bytes(M, K);
        m.slab_id = -2; m.off_q = cur_tmp; m.off_s = cur_tmp + qb; cur_tmp += qb + sb;
        return m;
    };
    if (dense_hot_mode) {
        cpu_dgate.resize(C.num_hidden_layers);
        cpu_dup.resize(C.num_hidden_layers);
        cpu_ddownT.resize(C.num_hidden_layers);
        gn_sal.assign(C.num_hidden_layers, std::vector<float>(I, 1.0f));
        un_sal.assign(C.num_hidden_layers, std::vector<float>(I, 1.0f));
        dn_sal.assign(C.num_hidden_layers, std::vector<float>(I, 1.0f));
    }
    int l_cnt = 0, f_cnt = 0;

    // 1. Allocate all layer backbones (100% Full 4-bit S4!) + MLPs/shared experts
    for (int li = 0; li < C.num_hidden_layers; ++li) {
        auto& L = out.layers[li];
        std::string lp = pfx + "layers." + std::to_string(li) + ".";
        L.is_lin = C.is_linear_layer(li);
        L.is_sliding = C.is_sliding_layer(li);
        L.has_post_norms = C.has_post_norms;
        L.layer_scalar = 1.0f;
        L.in_ln_off   = alloc_misc(H); misc_targets[lp + "input_layernorm.weight"] = L.in_ln_off;
        L.post_ln_off = alloc_misc(H); misc_targets[lp + "post_attention_layernorm.weight"] = L.post_ln_off;
        if (C.has_post_norms) {
            L.pre_ff_ln_off  = alloc_misc(H); misc_targets[lp + "pre_feedforward_layernorm.weight"]  = L.pre_ff_ln_off;
            L.post_ff_ln_off = alloc_misc(H); misc_targets[lp + "post_feedforward_layernorm.weight"] = L.post_ff_ln_off;
        }
        if (C.has_layer_scalar) {
            layer_scalar_l[lp + "layer_scalar"] = li;
        }

        if (L.is_lin) {
            L.lin_idx = l_cnt++;
            L.wqkv = alloc_gpu(lin_c, H);    mat_targets[lp + "linear_attn.in_proj_qkv.weight"] = &L.wqkv;
            L.wz   = alloc_gpu(lin_vdim, H); mat_targets[lp + "linear_attn.in_proj_z.weight"]   = &L.wz;
            L.wout = alloc_gpu(H, lin_vdim); mat_targets[lp + "linear_attn.out_proj.weight"]    = &L.wout;
            L.conv1d_off   = alloc_misc(lin_c * C.lin_conv); misc_targets[lp + "linear_attn.conv1d.weight"]  = L.conv1d_off;
            L.alog_off     = alloc_misc(C.lin_nv);           misc_targets[lp + "linear_attn.A_log"]          = L.alog_off;
            L.dt_bias_off  = alloc_misc(C.lin_nv);           misc_targets[lp + "linear_attn.dt_bias"]        = L.dt_bias_off;
            L.lin_norm_off = alloc_misc(C.lin_vd);           misc_targets[lp + "linear_attn.norm.weight"]    = L.lin_norm_off;
            L.in_a_off     = alloc_misc(C.lin_nv * H);       misc_targets[lp + "linear_attn.in_proj_a.weight"] = L.in_a_off;
            L.in_b_off     = alloc_misc(C.lin_nv * H);       misc_targets[lp + "linear_attn.in_proj_b.weight"] = L.in_b_off;
        } else {
            L.full_idx = f_cnt++;
            int lhd    = C.layer_head_dim(li);
            int lnkv   = C.layer_n_kv(li);
            bool lkev  = C.layer_k_eq_v(li);
            int lqdim  = C.num_attention_heads * lhd;
            int lqout  = C.has_q_gate ? (lqdim * 2) : lqdim;
            int lkvdim = lnkv * lhd;
            L.head_dim = lhd;
            L.n_kv     = lnkv;
            L.k_eq_v   = lkev;
            L.wq = alloc_gpu(lqout, H);  mat_targets[lp + "self_attn.q_proj.weight"] = &L.wq;
            L.wk = alloc_gpu(lkvdim, H); mat_targets[lp + "self_attn.k_proj.weight"] = &L.wk;
            if (!lkev) {
                L.wv = alloc_gpu(lkvdim, H); mat_targets[lp + "self_attn.v_proj.weight"] = &L.wv;
            }
            L.wo = alloc_gpu(H, lqdim);  mat_targets[lp + "self_attn.o_proj.weight"] = &L.wo;
            if (C.has_qk_norm) {
                L.has_qk_norm = true;
                L.q_norm_off = alloc_misc(lhd); misc_targets[lp + "self_attn.q_norm.weight"] = L.q_norm_off;
                L.k_norm_off = alloc_misc(lhd); misc_targets[lp + "self_attn.k_norm.weight"] = L.k_norm_off;
            }
            if (C.has_qkv_bias) {
                L.has_qkv_bias = true;
                L.q_bias_off = alloc_misc(lqdim);  misc_targets[lp + "self_attn.q_proj.bias"] = L.q_bias_off;
                L.k_bias_off = alloc_misc(lkvdim); misc_targets[lp + "self_attn.k_proj.bias"] = L.k_bias_off;
                if (!lkev) {
                    L.v_bias_off = alloc_misc(lkvdim); misc_targets[lp + "self_attn.v_proj.bias"] = L.v_bias_off;
                }
            }
        }

        if (C.is_moe && !C.is_moe_layer(li)) {
            L.is_dense_layer = true;
            L.mlp_on_gpu = true;
            L.gpu_hot_experts = I;
            L.gpu_exp_slab = 0;
            L.wgate = alloc_gpu(I, H); mat_targets[lp + "mlp.gate_proj.weight"] = &L.wgate;
            L.wup   = alloc_gpu(I, H); mat_targets[lp + "mlp.up_proj.weight"]   = &L.wup;
            L.wdown = alloc_gpu(H, I); mat_targets[lp + "mlp.down_proj.weight"] = &L.wdown;
        } else if (C.is_moe) {
            L.router_off = alloc_misc(C.num_experts * H);
            misc_targets[lp + "mlp.gate.weight"] = L.router_off;
            if (moe_has_rbias) {
                L.has_router_bias = true;
                L.router_bias_off = alloc_misc(C.num_experts);
                misc_targets[lp + "mlp.gate.e_score_correction_bias"] = L.router_bias_off;
            }
            if (moe_has_shared) {
                L.has_shared_expert = true;
                L.wgate = alloc_gpu(SI, H); mat_targets[lp + moe_sh_key + "gate_proj.weight"] = &L.wgate;
                L.wup   = alloc_gpu(SI, H); mat_targets[lp + moe_sh_key + "up_proj.weight"]   = &L.wup;
                L.wdown = alloc_gpu(H, SI); mat_targets[lp + moe_sh_key + "down_proj.weight"] = &L.wdown;
            }
            if (moe_has_shgate) {
                L.has_shared_gate = true;
                L.sh_gate_off = alloc_misc(H);
                misc_targets[lp + "mlp.shared_expert_gate.weight"] = L.sh_gate_off;
            }
            fused_gate_up_layer[lp + "mlp.experts.gate_up_proj"] = li;
            fused_down_layer[lp + "mlp.experts.down_proj"]       = li;
        } else if (dense_hot_mode) {
            // GPU-Gated Split-Neuron Dual-Brain: 100% W_gate + K_HOT (W_up, W_down_T) on GPU (or staged in CPU RAM for 62GB+), K_COLD in Host RAM!
            L.mlp_on_gpu = true;
            L.gpu_hot_experts = dense_k_hot;
            L.gpu_exp_slab = 2;
            cpu_dgate[li]  = alloc_tmp(I, H);
            cpu_dup[li]    = alloc_tmp(I, H);
            cpu_ddownT[li] = alloc_tmp(I, H);
            L.wgate = dense_gate_in_cpu ? alloc_cpu(I, H) : alloc_gpu(I, H);
            L.wup   = dense_gate_in_cpu ? alloc_cpu(dense_k_hot, H) : alloc_gpu(dense_k_hot, H);
            L.wdown = dense_gate_in_cpu ? alloc_cpu(dense_k_hot, H) : alloc_gpu(dense_k_hot, H);
            int k_cold = I - dense_k_hot;
            L.cpu_cold_up    = alloc_cpu(k_cold, H);
            L.cpu_cold_downT = alloc_cpu(k_cold, H);
            dense_hot_gate_l[lp + "mlp.gate_proj.weight"] = li;
            dense_hot_up_l[lp + "mlp.up_proj.weight"]     = li;
            dense_hot_down_l[lp + "mlp.down_proj.weight"] = li;
        } else {
            L.mlp_on_gpu = (li < n_gpu_dense_mlps);
            L.gpu_hot_experts = I;
            L.gpu_exp_slab = 0;
            if (L.mlp_on_gpu) {
                L.wgate = alloc_gpu(I, H); mat_targets[lp + "mlp.gate_proj.weight"] = &L.wgate;
                L.wup   = alloc_gpu(I, H); mat_targets[lp + "mlp.up_proj.weight"]   = &L.wup;
                L.wdown = alloc_gpu(H, I); mat_targets[lp + "mlp.down_proj.weight"] = &L.wdown;
            } else {
                L.wgate = alloc_cpu(I, H); mat_targets[lp + "mlp.gate_proj.weight"] = &L.wgate;
                L.wup   = alloc_cpu(I, H); mat_targets[lp + "mlp.up_proj.weight"]   = &L.wup;
                L.wdown = alloc_cpu(H, I); mat_targets[lp + "mlp.down_proj.weight"] = &L.wdown;
            }
        }
    }

    // 2. For MoE: allocate contiguous hot expert blocks per layer in GPU slab0..3 + cold experts in cpu_slab!
    if (C.is_moe) {
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            auto& L = out.layers[li];
            if (L.is_dense_layer) continue;
            int hot = out.gpu_hot_per_layer;
            uint64_t hot_bytes = (uint64_t)hot * out.exp_one_bytes;
            if (hot > 0) {
                if (cur0 + hot_bytes <= MAX_SLAB) {
                    L.gpu_exp_slab = 0; L.gpu_exp_off = cur0; cur0 += hot_bytes;
                } else if (cur1 + hot_bytes <= MAX_SLAB) {
                    L.gpu_exp_slab = 1; L.gpu_exp_off = cur1; cur1 += hot_bytes;
                } else if (cur2 + hot_bytes <= MAX_SLAB) {
                    L.gpu_exp_slab = 2; L.gpu_exp_off = cur2; cur2 += hot_bytes;
                } else if (cur3 + hot_bytes <= MAX_SLAB) {
                    L.gpu_exp_slab = 3; L.gpu_exp_off = cur3; cur3 += hot_bytes;
                } else {
                    hot = 0;
                }
            }
            L.gpu_hot_experts = hot;
            int cold = C.num_experts - hot;
            L.cpu_exp_off = curc;
            curc += (uint64_t)cold * out.exp_one_bytes;
        }
    }

    out.final_norm_off = alloc_misc(H);
    misc_targets[pfx + "norm.weight"] = out.final_norm_off;

    out.gpu_slab0.resize(std::max<uint64_t>(256, cur0));
    out.gpu_slab1.resize(std::max<uint64_t>(256, cur1));
    out.gpu_slab2.resize(std::max<uint64_t>(256, cur2));
    out.gpu_slab3.resize(std::max<uint64_t>(256, cur3));
    out.cpu_slab.resize(std::max<uint64_t>(256, curc));
    if (dense_hot_mode) tmp_dense_slab.resize(std::max<uint64_t>(256, cur_tmp));

    uint64_t tot_gpu_cur = cur0 + cur1 + cur2 + cur3;
    if (C.is_moe) {
        printf("[OROCHI PLAN] Learned from config.json: %s (MoE %d experts, top-%d) | %.2f GB BF16 | L=%d (%d DeltaNet + %d FullAttn) | H=%d MI=%d\n",
               C.model_type.c_str(), C.num_experts, C.num_experts_per_tok, (double)est_raw_bytes / 1e9,
               C.num_hidden_layers, C.n_lin_layers, C.n_full_layers, H, MI);
        printf("[OROCHI PLAN] Mode=DUAL-BRAIN FULL 4-BIT S4 MoE (0%% 2-bit!) | GPU VRAM=%.2f GiB (Backbone + %d/%d hot experts/L) | Host RAM=%.2f GiB\n",
               (double)tot_gpu_cur / 1073741824.0, out.gpu_hot_per_layer, C.num_experts, (double)curc / 1073741824.0);
    } else if (dense_hot_mode) {
        printf("[OROCHI PLAN] Learned from config.json: %s | %.2f GB BF16 | L=%d (%d DeltaNet + %d FullAttn) | H=%d I=%d\n",
               C.model_type.c_str(), (double)est_raw_bytes / 1e9, C.num_hidden_layers, C.n_lin_layers, C.n_full_layers, H, I);
        printf("[OROCHI PLAN] Mode=HOT-NEURON FULL 4-BIT S4 DENSE (0%% 2-bit!) | GPU VRAM=%.2f GiB (100%% 4-bit Brain + %d/%d hot neurons/L) | Host RAM=%.2f GiB (Full 4-bit shadow)\n",
               (double)tot_gpu_cur / 1073741824.0, dense_k_hot, I, (double)curc / 1073741824.0);
    } else {
        printf("[OROCHI PLAN] Learned from config.json: %s | %.2f GB BF16 | L=%d (%d DeltaNet + %d FullAttn) | H=%d I=%d\n",
               C.model_type.c_str(), (double)est_raw_bytes / 1e9, C.num_hidden_layers, C.n_lin_layers, C.n_full_layers, H, I);
        printf("[OROCHI PLAN] Mode=%s (100%% Full 4-bit S4 · 0%% 2-bit!) | GPU VRAM=%.2f GiB (%d/%d GPU MLPs + 100%% GPU Brain) | Host RAM=%.2f GiB\n",
               (n_gpu_dense_mlps == C.num_hidden_layers) ? "ALL-GPU FULL 4-BIT S4" : "DUAL-BRAIN FULL 4-BIT S4",
               (double)tot_gpu_cur / 1073741824.0, n_gpu_dense_mlps, C.num_hidden_layers, (double)curc / 1073741824.0);
    }
    fflush(stdout);

    auto expert_base_ptr = [&](int li, int e) -> uint8_t* {
        const auto& L = out.layers[li];
        if (e < L.gpu_hot_experts) {
            uint8_t* s = out.gpu_slab_ptr(L.gpu_exp_slab);
            return s + L.gpu_exp_off + (uint64_t)e * out.exp_one_bytes;
        }
        return out.cpu_slab.data() + L.cpu_exp_off + (uint64_t)(e - L.gpu_hot_experts) * out.exp_one_bytes;
    };

    auto quant_s4_block = [&](const uint8_t* raw, const std::string& dtype, int M, int K, uint8_t* q_bytes_dst, uint8_t* s_bytes_dst, int64_t row_off) {
        uint32_t* q_dst = (uint32_t*)q_bytes_dst;
        uint16_t* s_dst = (uint16_t*)s_bytes_dst;
        int ng128 = K >> 7;
        size_t s_str = s4_row_s16_stride(K);
        std::vector<float> row_f(K);
        for (int r = 0; r < M; ++r) {
            read_row_f32(raw, dtype, row_off + r, K, row_f.data());
            uint32_t* rq = q_dst + (size_t)r * (K / 8);
            uint16_t* rs = s_dst + (size_t)r * s_str;
            for (int g = 0; g < ng128; ++g)
                quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
        }
    };

    std::string emb_name = pfx + "embed_tokens.weight";
    std::string lm_name  = "lm_head.weight";
    int nt = std::max(1, n_threads);
    std::vector<uint16_t> tmp_bf16;

    for (size_t si = 0; si < shard_names.size(); ++si) {
        const std::string& sname = shard_names[si];
        std::string spath = meta_dir + "/" + sname;
        bool downloaded_temp = false;
#ifdef _WIN32
        bool shard_exists = (GetFileAttributesA(spath.c_str()) != INVALID_FILE_ATTRIBUTES);
#else
        struct stat st{};
        bool shard_exists = (stat(spath.c_str(), &st) == 0);
#endif
        if (!shard_exists) {
            if (hf_repo.empty()) {
                fprintf(stderr, "[OROCHI ERR] Missing shard %s\n", spath.c_str());
                return false;
            }
            std::string url = "https://huggingface.co/" + hf_repo + "/resolve/main/" + sname;
            printf("[OROCHI STREAM] Downloading shard %zu/%zu (%s) ...\n", si + 1, shard_names.size(), sname.c_str());
            fflush(stdout);
            std::string auth_hdr;
            if (const char* hft = std::getenv("HF_TOKEN"); hft && hft[0]) {
                auth_hdr = std::string(" -H \"Authorization: Bearer ") + hft + "\"";
            }
#ifdef _WIN32
            std::string part = spath + ".part";
            std::string cmd = "curl.exe -fsSL -C - --retry 8 --retry-delay 2 --speed-limit 50000 --speed-time 30" + auth_hdr + " \"" + url + "\" -o \"" + part + "\"";
            if (std::system(cmd.c_str()) != 0 || !MoveFileExA(part.c_str(), spath.c_str(), MOVEFILE_REPLACE_EXISTING)) {
                fprintf(stderr, "[OROCHI ERR] Failed downloading %s\n", url.c_str());
                return false;
            }
#else
            std::string aria_hdr;
            if (const char* hft = std::getenv("HF_TOKEN"); hft && hft[0]) {
                aria_hdr = std::string(" --header=\"Authorization: Bearer ") + hft + "\"";
            }
            std::string cmd = "if command -v aria2c >/dev/null 2>&1; then "
                              "aria2c -x 8 -s 8 -k 1M --file-allocation=none --allow-overwrite=true --continue=true "
                              "--max-tries=8 --retry-wait=2 --lowest-speed-limit=50K --console-log-level=warn" + aria_hdr +
                              " -d \"" + meta_dir + "\" -o \"" + sname + ".part\" \"" + url + "\" && mv \"" + spath + ".part\" \"" + spath + "\"; "
                              "else curl -fsSL -C - --retry 8 --retry-delay 2 --speed-limit 50000 --speed-time 30" + auth_hdr +
                              " \"" + url + "\" -o \"" + spath + ".part\" && mv \"" + spath + ".part\" \"" + spath + "\"; fi";
            if (std::system(cmd.c_str()) != 0) {
                fprintf(stderr, "[OROCHI ERR] Failed downloading %s\n", url.c_str());
                return false;
            }
#endif
            downloaded_temp = true;
        }

        std::unordered_map<std::string, TensorInfo> st_map;
        if (!parse_safetensors_header(spath, st_map)) {
            fprintf(stderr, "[OROCHI ERR] Bad safetensors header: %s\n", spath.c_str());
            return false;
        }
        {
            MappedShard ms;
            if (!ms.open_file(spath)) return false;
            for (const auto& kv : st_map) {
                const std::string& name = kv.first;
                const TensorInfo& ti = kv.second;
                const uint8_t* raw = ms.ptr + ti.header_base + ti.data_begin;

                if (auto it = mat_targets.find(name); it != mat_targets.end()) {
                    const S4Matrix& m = *it->second;
                    uint8_t* slab = out.gpu_slab_ptr(m.slab_id);
                    uint32_t* q_dst = (uint32_t*)(slab + m.off_q);
                    uint16_t* s_dst = (uint16_t*)(slab + m.off_s);
                    int M = m.M, K = m.K, ng128 = K >> 7;
                    size_t s_str = s4_row_s16_stride(K);
                    std::vector<std::thread> ths;
                    for (int t = 0; t < nt; ++t) {
                        ths.emplace_back([&, t]() {
                            std::vector<float> row_f(K);
                            int r0 = (t * M) / nt, r1 = ((t + 1) * M) / nt;
                            for (int r = r0; r < r1; ++r) {
                                read_row_f32(raw, ti.dtype, r, K, row_f.data());
                                uint32_t* rq = q_dst + (size_t)r * (K / 8);
                                uint16_t* rs = s_dst + (size_t)r * s_str;
                                for (int g = 0; g < ng128; ++g)
                                    quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                            }
                        });
                    }
                    for (auto& th : ths) th.join();
                } else if (auto itg = dense_hot_gate_l.find(name); itg != dense_hot_gate_l.end()) {
                    int li = itg->second;
                    const S4Matrix& m = cpu_dgate[li];
                    uint32_t* q_dst = (uint32_t*)(tmp_dense_slab.data() + m.off_q);
                    uint16_t* s_dst = (uint16_t*)(tmp_dense_slab.data() + m.off_s);
                    int ng128 = H >> 7;
                    size_t s_str = s4_row_s16_stride(H);
                    std::vector<std::thread> ths;
                    for (int t = 0; t < nt; ++t) {
                        ths.emplace_back([&, t, li]() {
                            std::vector<float> row_f(H);
                            int r0 = (t * I) / nt, r1 = ((t + 1) * I) / nt;
                            for (int r = r0; r < r1; ++r) {
                                read_row_f32(raw, ti.dtype, r, H, row_f.data());
                                double ss = 0.0;
                                for (int c = 0; c < H; ++c) ss += (double)row_f[c] * row_f[c];
                                gn_sal[li][r] = (float)std::sqrt(ss);
                                uint32_t* rq = q_dst + (size_t)r * (H / 8);
                                uint16_t* rs = s_dst + (size_t)r * s_str;
                                for (int g = 0; g < ng128; ++g)
                                    quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                            }
                        });
                    }
                    for (auto& th : ths) th.join();
                } else if (auto itu = dense_hot_up_l.find(name); itu != dense_hot_up_l.end()) {
                    int li = itu->second;
                    const S4Matrix& m = cpu_dup[li];
                    uint32_t* q_dst = (uint32_t*)(tmp_dense_slab.data() + m.off_q);
                    uint16_t* s_dst = (uint16_t*)(tmp_dense_slab.data() + m.off_s);
                    int ng128 = H >> 7;
                    size_t s_str = s4_row_s16_stride(H);
                    std::vector<std::thread> ths;
                    for (int t = 0; t < nt; ++t) {
                        ths.emplace_back([&, t, li]() {
                            std::vector<float> row_f(H);
                            int r0 = (t * I) / nt, r1 = ((t + 1) * I) / nt;
                            for (int r = r0; r < r1; ++r) {
                                read_row_f32(raw, ti.dtype, r, H, row_f.data());
                                double ss = 0.0;
                                for (int c = 0; c < H; ++c) ss += (double)row_f[c] * row_f[c];
                                un_sal[li][r] = (float)std::sqrt(ss);
                                uint32_t* rq = q_dst + (size_t)r * (H / 8);
                                uint16_t* rs = s_dst + (size_t)r * s_str;
                                for (int g = 0; g < ng128; ++g)
                                    quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                            }
                        });
                    }
                    for (auto& th : ths) th.join();
                } else if (auto itdn = dense_hot_down_l.find(name); itdn != dense_hot_down_l.end()) {
                    // Transpose down_proj [H, I] -> neuron-major [I, H] in Full 4-bit S4 (cache-tiled 64 cols!)
                    int li = itdn->second;
                    const S4Matrix& m = cpu_ddownT[li];
                    uint32_t* q_dst = (uint32_t*)(tmp_dense_slab.data() + m.off_q);
                    uint16_t* s_dst = (uint16_t*)(tmp_dense_slab.data() + m.off_s);
                    int ng128 = H >> 7;
                    size_t s_str = s4_row_s16_stride(H);
                    std::vector<std::thread> ths;
                    for (int t = 0; t < nt; ++t) {
                        ths.emplace_back([&, t, li]() {
                            int j0 = (t * I) / nt, j1 = ((t + 1) * I) / nt;
                            constexpr int TILE = 64;
                            std::vector<float> buf((size_t)TILE * H);
                            for (int jb = j0; jb < j1; jb += TILE) {
                                int nb = std::min(TILE, j1 - jb);
                                if (ti.dtype == "BF16") {
                                    const uint16_t* p16 = (const uint16_t*)raw;
                                    for (int r = 0; r < H; ++r) {
                                        const uint16_t* rp = p16 + (size_t)r * I + jb;
                                        for (int k = 0; k < nb; ++k) buf[(size_t)k * H + r] = bf16_to_f32(rp[k]);
                                    }
                                } else if (ti.dtype == "F16") {
                                    const uint16_t* p16 = (const uint16_t*)raw;
                                    for (int r = 0; r < H; ++r) {
                                        const uint16_t* rp = p16 + (size_t)r * I + jb;
                                        for (int k = 0; k < nb; ++k) buf[(size_t)k * H + r] = fp16_to_f32(rp[k]);
                                    }
                                } else {
                                    const float* pf = (const float*)raw;
                                    for (int r = 0; r < H; ++r) {
                                        const float* rp = pf + (size_t)r * I + jb;
                                        for (int k = 0; k < nb; ++k) buf[(size_t)k * H + r] = rp[k];
                                    }
                                }
                                for (int k = 0; k < nb; ++k) {
                                    int j = jb + k;
                                    const float* col = buf.data() + (size_t)k * H;
                                    double ss = 0.0;
                                    for (int r = 0; r < H; ++r) ss += (double)col[r] * col[r];
                                    dn_sal[li][j] = (float)std::sqrt(ss);
                                    uint32_t* rq = q_dst + (size_t)j * (H / 8);
                                    uint16_t* rs = s_dst + (size_t)j * s_str;
                                    for (int g = 0; g < ng128; ++g)
                                        quant128_s4_magic(col + (g << 7), rq + (g << 4), rs + g);
                                }
                            }
                        });
                    }
                    for (auto& th : ths) th.join();
                } else if (auto itf = fused_gate_up_layer.find(name); itf != fused_gate_up_layer.end()) {
                    // Fused 3D [N_EXP, 2*MI, H] (Qwen3.5-35B-A3B!) -> compress all 256 experts in parallel!
                    int li = itf->second;
                    std::vector<std::thread> ths;
                    for (int t = 0; t < nt; ++t) {
                        ths.emplace_back([&, t, li]() {
                            int e0 = (t * C.num_experts) / nt, e1 = ((t + 1) * C.num_experts) / nt;
                            for (int e = e0; e < e1; ++e) {
                                uint8_t* bp = expert_base_ptr(li, e);
                                int64_t rbase = (int64_t)e * (2 * MI);
                                quant_s4_block(raw, ti.dtype, MI, H, bp + out.exp_off_gq, bp + out.exp_off_gs, rbase);
                                quant_s4_block(raw, ti.dtype, MI, H, bp + out.exp_off_uq, bp + out.exp_off_us, rbase + MI);
                            }
                        });
                    }
                    for (auto& th : ths) th.join();
                } else if (auto itd = fused_down_layer.find(name); itd != fused_down_layer.end()) {
                    // Fused 3D [N_EXP, H, MI] (Qwen3.5-35B-A3B!)
                    int li = itd->second;
                    std::vector<std::thread> ths;
                    for (int t = 0; t < nt; ++t) {
                        ths.emplace_back([&, t, li]() {
                            int e0 = (t * C.num_experts) / nt, e1 = ((t + 1) * C.num_experts) / nt;
                            for (int e = e0; e < e1; ++e) {
                                uint8_t* bp = expert_base_ptr(li, e);
                                quant_s4_block(raw, ti.dtype, H, MI, bp + out.exp_off_dq, bp + out.exp_off_ds, (int64_t)e * H);
                            }
                        });
                    }
                    for (auto& th : ths) th.join();
                } else if (C.is_moe && name.rfind(pfx, 0) == 0 && name.find(".experts.") != std::string::npos) {
                    // Unfused per-expert tensors (Qwen3-30B-A3B, Mixtral: layers.<L>.mlp.experts.<E>.<gate|up|down>_proj.weight)
                    size_t lp_pos = name.find("layers.");
                    size_t ep_pos = name.find(".experts.");
                    if (lp_pos != std::string::npos && ep_pos != std::string::npos) {
                        int li = std::atoi(name.c_str() + lp_pos + 7);
                        int e  = std::atoi(name.c_str() + ep_pos + 9);
                        if (li >= 0 && li < C.num_hidden_layers && !out.layers[li].is_dense_layer && e >= 0 && e < C.num_experts) {
                            uint8_t* bp = expert_base_ptr(li, e);
                            if (name.find("gate_proj") != std::string::npos || name.find(".w1.") != std::string::npos)
                                quant_s4_block(raw, ti.dtype, MI, H, bp + out.exp_off_gq, bp + out.exp_off_gs, 0);
                            else if (name.find("up_proj") != std::string::npos || name.find(".w3.") != std::string::npos)
                                quant_s4_block(raw, ti.dtype, MI, H, bp + out.exp_off_uq, bp + out.exp_off_us, 0);
                            else if (name.find("down_proj") != std::string::npos || name.find(".w2.") != std::string::npos)
                                quant_s4_block(raw, ti.dtype, H, MI, bp + out.exp_off_dq, bp + out.exp_off_ds, 0);
                        }
                    }
                } else if (auto itls = layer_scalar_l.find(name); itls != layer_scalar_l.end()) {
                    float sv = 1.0f;
                    read_row_f32(raw, ti.dtype, 0, 1, &sv);
                    out.layers[itls->second].layer_scalar = sv;
                } else if (auto itm = misc_targets.find(name); itm != misc_targets.end()) {
                    int64_t n_el = 1; for (auto d : ti.shape) n_el *= d;
                    read_row_f32(raw, ti.dtype, 0, (int)n_el, out.misc_f32.data() + itm->second);
                } else if (name == emb_name) {
                    size_t n_el = (size_t)C.vocab_size * H;
                    out.embed_bf16.resize(n_el);
                    if (ti.dtype == "BF16") std::memcpy(out.embed_bf16.data(), raw, n_el * 2);
                    else {
                        std::vector<float> row_f(H);
                        for (int v = 0; v < C.vocab_size; ++v) {
                            read_row_f32(raw, ti.dtype, v, H, row_f.data());
                            for (int c = 0; c < H; ++c) out.embed_bf16[(size_t)v * H + c] = f32_to_bf16(row_f[c]);
                        }
                    }
                } else if (name == lm_name) {
                    size_t n_el = (size_t)C.vocab_size * H;
                    out.lm_bf16.resize(n_el);
                    if (ti.dtype == "BF16") std::memcpy(out.lm_bf16.data(), raw, n_el * 2);
                    else {
                        std::vector<float> row_f(H);
                        for (int v = 0; v < C.vocab_size; ++v) {
                            read_row_f32(raw, ti.dtype, v, H, row_f.data());
                            for (int c = 0; c < H; ++c) out.lm_bf16[(size_t)v * H + c] = f32_to_bf16(row_f[c]);
                        }
                    }
                }
            }
        }
        if (downloaded_temp) std::remove(spath.c_str());
        printf("[OROCHI JIT] Shard %zu/%zu compressed on the fly & raw temp freed.\n", si + 1, shard_names.size());
        fflush(stdout);
    }

    // For Dense GPU-Gated Split-Neuron 4-bit S4 mode:
    // Sort all I neurons by salience: [0..kh-1] = HOT (W_gate + W_up + W_down_T on GPU),
    // [kh..I-1] = COLD (W_gate on GPU + W_up & W_down_T 100% intact in Host RAM!).
    if (dense_hot_mode) {
        size_t row_qb = (size_t)(H / 2);
        size_t row_sb = s4_row_s16_stride(H) * 2;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            const auto& L = out.layers[li];
            int kh = L.gpu_hot_experts;
            int kc = I - kh;
            std::vector<std::pair<float, int>> sc(I);
            for (int j = 0; j < I; ++j) sc[j] = {gn_sal[li][j] * un_sal[li][j] * dn_sal[li][j], j};
            std::nth_element(sc.begin(), sc.begin() + kh, sc.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            std::vector<int> perm(I);
            for (int k = 0; k < I; ++k) perm[k] = sc[k].second;
            std::sort(perm.begin(), perm.begin() + kh);
            std::sort(perm.begin() + kh, perm.end());

            auto copy_perm = [&](const S4Matrix& src_m, const S4Matrix& dst_m, int src_start, int count) {
                uint8_t* dslab = out.gpu_slab_ptr(dst_m.slab_id);
                const uint8_t* sq = tmp_dense_slab.data() + src_m.off_q;
                const uint8_t* ss = tmp_dense_slab.data() + src_m.off_s;
                uint8_t* dq = dslab + dst_m.off_q;
                uint8_t* ds = dslab + dst_m.off_s;
                for (int k = 0; k < count; ++k) {
                    int j = perm[src_start + k];
                    std::memcpy(dq + (size_t)k * row_qb, sq + (size_t)j * row_qb, row_qb);
                    std::memcpy(ds + (size_t)k * row_sb, ss + (size_t)j * row_sb, row_sb);
                }
            };
            // 100% of W_gate goes on GPU in [HOT..., COLD...] order!
            copy_perm(cpu_dgate[li],  L.wgate,          0,  I);
            // Hot K_HOT W_up & W_down_T go on GPU!
            copy_perm(cpu_dup[li],    L.wup,            0,  kh);
            copy_perm(cpu_ddownT[li], L.wdown,          0,  kh);
            // Cold K_COLD W_up & W_down_T stay 100% intact in Host RAM!
            copy_perm(cpu_dup[li],    L.cpu_cold_up,    kh, kc);
            copy_perm(cpu_ddownT[li], L.cpu_cold_downT, kh, kc);
        }
        std::vector<uint8_t>().swap(tmp_dense_slab);
        printf("[OROCHI SPLIT-NEURON] 100%% W_gate + top %d/%d hot neurons on GPU, %d cold intact in RAM (0%% 2-bit, 0 deleted!)\n",
               dense_k_hot, I, I - dense_k_hot);
        fflush(stdout);
    }

    // Build fast Column-Major INT8 lm_head [H, V] in RAM (0 MiB VRAM!)
    {
        const uint16_t* lmp = out.lm_bf16_ptr();
        int V = C.vocab_size;
        out.lm_col_i8.resize((size_t)H * V);
        out.lm_col_sc.resize(H);
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) {
            ths.emplace_back([&, t]() {
                int c0 = (t * H) / nt, c1 = ((t + 1) * H) / nt;
                for (int c = c0; c < c1; ++c) {
                    float amax = 0.0f;
                    for (int v = 0; v < V; ++v) {
                        float a = std::fabs(bf16_to_f32(lmp[(size_t)v * H + c]));
                        if (a > amax) amax = a;
                    }
                    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    out.lm_col_sc[c] = sc;
                    int8_t* col = out.lm_col_i8.data() + (size_t)c * V;
                    for (int v = 0; v < V; ++v) {
                        int q = (int)std::lrintf(bf16_to_f32(lmp[(size_t)v * H + c]) * inv);
                        col[v] = (int8_t)std::max(-127, std::min(127, q));
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    out.jit_compress_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[OROCHI JIT DONE] %.2f GB BF16 -> %.2f GiB GPU + %.2f GiB RAM in %.1fs (0%% Python, 0 GB raw bloat!)\n",
           (double)est_raw_bytes / 1e9, (double)(cur0 + cur1 + cur2 + cur3) / 1073741824.0, (double)curc / 1073741824.0, out.jit_compress_sec);
    fflush(stdout);

    if (use_cache) try_save_oro_cache(cache_path, vram_budget_bytes, out);
    return true;
}

} // namespace orochi
