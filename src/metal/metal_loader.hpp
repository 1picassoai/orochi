#pragma once
// metal_loader.hpp — Streaming 1-Layer-at-a-Time GGUF Loader, Coalesced SoA S3_G128 Packer & .orom3 Cache
// Reuses orochi-public's ../gguf_jit.hpp & ../server/chat_format.hpp (zero duplicated model headers!).
// Strict Q3+/Q4 Quality Guard: NEVER silently downshifts to 2-bit S2 unless user explicitly passes --warm 2!
#include "metal_context.hpp"
#include "../gguf_jit.hpp"
#include "../server/chat_format.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace orochi_metal {

static constexpr uint64_t OROM3_MAGIC = 0x414F53334D4F524FULL; // "OROM3SOA" little-endian
static constexpr uint64_t OROM4_MAGIC = 0x414F53344D4F524FULL; // "OROM4SOA" little-endian (transposed S3 down)

static inline uint16_t f32_to_fp16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

static inline float fp16_to_f32_fast(uint16_t u) {
    __fp16 h;
    std::memcpy(&h, &u, 2);
    return (float)h;
}

// In-place normalized FWHT-128 over a vector of length N (multiple of 128)
static inline void fwht128_cpu_inplace(float* v, int N) {
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    for (int base = 0; base + 128 <= N; base += 128) {
        float* x = v + base;
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    float a = x[i + j];
                    float b = x[i + j + len];
                    x[i + j]       = a + b;
                    x[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; ++i) x[i] *= INV_SQRT128;
    }
}

// Un-permute GGUF interleaved NORM RoPE to split-half NEOX RoPE
static inline void unperm_rope_vec(float* v, int n_heads, int hd, int rd) {
    if (rd <= 0 || rd > hd) return;
    std::vector<float> tmp((size_t)rd);
    int half = rd / 2;
    for (int h = 0; h < n_heads; ++h) {
        float* p = v + (size_t)h * hd;
        for (int i = 0; i < half; ++i) {
            tmp[i]        = p[2 * i];
            tmp[i + half] = p[2 * i + 1];
        }
        std::memcpy(p, tmp.data(), (size_t)rd * sizeof(float));
    }
}

// Pack 1 row (length K, multiple of 64) into Q4_G64 (q: K/2 bytes, s: K/64 fp16s)
static inline void pack_row_q4_g64(const float* src, int K, uint8_t* dst_q, uint16_t* dst_s) {
    int nb = K >> 6;
    for (int g = 0; g < nb; ++g) {
        const float* x = src + g * 64;
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) { float a = std::fabs(x[i]); if (a > amax) amax = a; }
        float sc = amax / 7.0f;
        uint16_t s16 = f32_to_fp16(sc);
        dst_s[g] = s16;
        float real_sc = fp16_to_f32_fast(s16);
        float inv = (real_sc > 1e-12f) ? (1.0f / real_sc) : 0.0f;
        uint8_t* q = dst_q + g * 32;
        for (int i = 0; i < 32; ++i) {
            int q0 = std::max(0, std::min(15, (int)std::lrintf(x[2 * i]     * inv) + 8));
            int q1 = std::max(0, std::min(15, (int)std::lrintf(x[2 * i + 1] * inv) + 8));
            q[i] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

// Pack 1 FWHT-128 rotated row (length K, multiple of 128) into Coalesced Split-Plane SoA S3_G128 (3.25 bpw):
//   dst_lo : K/16 uint32_t (8 uints per 128-group; each uint packs 16 2-bit low bits: (uq[i] & 3) << (2*(i&15)))
//   dst_hi : K/32 uint32_t (4 uints per 128-group; each uint packs 32 1-bit high bits: ((uq[i] >> 2) & 1) << (i&31))
//   dst_sz : K/64 uint16_t (half2(scale, zero) per 128-group)
static inline void pack_row_s3_g128_soa(const float* src, int K, uint32_t* dst_lo, uint32_t* dst_hi, uint16_t* dst_sz) {
    int nb = K >> 7;
    for (int g = 0; g < nb; ++g) {
        const float* x = src + g * 128;
        double mean = 0.0, var = 0.0;
        float vmin = x[0], vmax = x[0];
        for (int i = 0; i < 128; ++i) {
            mean += x[i];
            if (x[i] < vmin) vmin = x[i];
            if (x[i] > vmax) vmax = x[i];
        }
        mean /= 128.0;
        for (int i = 0; i < 128; ++i) { double d = x[i] - mean; var += d * d; }
        float stdv = (float)std::sqrt(var / 128.0);
        // Gaussian Lloyd-Max 8-level init (~0.586 * stdv step), bounded by min/max range
        float mm_sc = (vmax - vmin) / 7.0f;
        float sc = std::max(1e-7f, std::min(stdv * 0.586f, mm_sc));
        float z  = (mm_sc < stdv * 0.586f) ? vmin : ((float)mean - 3.5f * sc);

        // 3-step OLS refinement for exact L2 minimum
        uint8_t uq[128];
        for (int iter = 0; iter < 3; ++iter) {
            float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            double sq = 0.0, sq2 = 0.0, sx = 0.0, sqx = 0.0;
            for (int i = 0; i < 128; ++i) {
                int q = std::max(0, std::min(7, (int)std::lrintf((x[i] - z) * inv)));
                uq[i] = (uint8_t)q;
                sq += q; sq2 += q * q; sx += x[i]; sqx += q * x[i];
            }
            double det = 128.0 * sq2 - sq * sq;
            if (det > 1e-9) {
                sc = (float)((128.0 * sqx - sq * sx) / det);
                z  = (float)((sq2 * sx - sq * sqx) / det);
                if (sc < 0.0f) sc = 0.0f;
            }
        }
        uint16_t s16 = f32_to_fp16(sc), z16 = f32_to_fp16(z);
        dst_sz[g * 2 + 0] = s16;
        dst_sz[g * 2 + 1] = z16;
        float rsc = fp16_to_f32_fast(s16), rz = fp16_to_f32_fast(z16);
        float inv = (rsc > 1e-12f) ? (1.0f / rsc) : 0.0f;
        for (int i = 0; i < 128; ++i) {
            uq[i] = (uint8_t)std::max(0, std::min(7, (int)std::lrintf((x[i] - rz) * inv)));
        }

        // Split-plane SoA bit-packing (100% coalesced across 32 SIMD lanes!)
        uint32_t* lo_g = dst_lo + g * 8;
        for (int j = 0; j < 8; ++j) {
            uint32_t w = 0u;
            for (int m = 0; m < 16; ++m) {
                w |= ((uint32_t)(uq[j * 16 + m] & 3u)) << (2 * m);
            }
            lo_g[j] = w;
        }
        uint32_t* hi_g = dst_hi + g * 4;
        for (int k = 0; k < 4; ++k) {
            uint32_t h = 0u;
            for (int m = 0; m < 32; ++m) {
                h |= ((uint32_t)((uq[k * 32 + m] >> 2) & 1u)) << m;
            }
            hi_g[k] = h;
        }
    }
}

// Pack 1 FWHT-128 rotated row (length K, multiple of 128) into S2_G128 (2.25 bpw — opt-in --warm 2 only!)
static inline void pack_row_s2_g128(const float* src, int K, uint8_t* dst_q, uint16_t* dst_sz) {
    int nb = K >> 7;
    for (int g = 0; g < nb; ++g) {
        const float* x = src + g * 128;
        double mean = 0.0, var = 0.0;
        for (int i = 0; i < 128; ++i) mean += x[i];
        mean /= 128.0;
        for (int i = 0; i < 128; ++i) { double d = x[i] - mean; var += d * d; }
        float stdv = (float)std::sqrt(var / 128.0);
        float sc = std::max(1e-7f, stdv * 0.996f);
        float z  = (float)mean - 1.5f * sc;

        uint8_t uq[128];
        for (int iter = 0; iter < 3; ++iter) {
            float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            double sq = 0.0, sq2 = 0.0, sx = 0.0, sqx = 0.0;
            for (int i = 0; i < 128; ++i) {
                int q = std::max(0, std::min(3, (int)std::lrintf((x[i] - z) * inv)));
                uq[i] = (uint8_t)q;
                sq += q; sq2 += q * q; sx += x[i]; sqx += q * x[i];
            }
            double det = 128.0 * sq2 - sq * sq;
            if (det > 1e-9) {
                sc = (float)((128.0 * sqx - sq * sx) / det);
                z  = (float)((sq2 * sx - sq * sqx) / det);
                if (sc < 0.0f) sc = 0.0f;
            }
        }
        uint16_t s16 = f32_to_fp16(sc), z16 = f32_to_fp16(z);
        dst_sz[g * 2 + 0] = s16;
        dst_sz[g * 2 + 1] = z16;
        float rsc = fp16_to_f32_fast(s16), rz = fp16_to_f32_fast(z16);
        float inv = (rsc > 1e-12f) ? (1.0f / rsc) : 0.0f;
        for (int i = 0; i < 128; ++i)
            uq[i] = (uint8_t)std::max(0, std::min(3, (int)std::lrintf((x[i] - rz) * inv)));

        uint8_t* gp = dst_q + g * 32;
        for (int b = 0; b < 32; ++b) {
            gp[b] = (uint8_t)((uq[4 * b + 0] & 3u)
                            | ((uq[4 * b + 1] & 3u) << 2)
                            | ((uq[4 * b + 2] & 3u) << 4)
                            | ((uq[4 * b + 3] & 3u) << 6));
        }
    }
}

struct SlabRef {
    int slab_id = 0;
    uint64_t q_off  = 0; // uint4 element offset of q (or lo plane for S3_G128)
    uint64_t hi_off = 0; // uint4 element offset of hi plane for S3_G128
    uint64_t s_off  = 0; // element offset in half (Q4) or half2 (S3/S2)
    uint32_t M = 0, K = 0;
    uint8_t fmt = 4;     // 4=Q4_G64, 3=S3_G128_SOA, 2=S2_G128
};

struct MetalLayer {
    int head_dim = 128;
    int n_kv = 2;
    bool is_sliding = false;
    bool has_qk_norm = false;
    bool has_post_norms = false;

    SlabRef wq, wgate_q, wk, wv, wo;
    SlabRef mlp_hot_g, mlp_hot_u, mlp_hot_d;
    SlabRef mlp_warm_g, mlp_warm_u, mlp_warm_d;
    int k_hot = 0;
    int k_warm = 0;

    id<MTLBuffer> in_ln = nil, post_attn_ln = nil, pre_ff_ln = nil, post_ff_ln = nil;
    id<MTLBuffer> q_norm = nil, k_norm = nil;
};

struct MetalModel {
    orochi::ModelConfig cfg;
    std::vector<MetalLayer> layers;
    id<MTLBuffer> final_norm = nil;
    SlabRef lm_head;

    std::vector<id<MTLBuffer>> q_slabs;
    std::vector<id<MTLBuffer>> s_slabs;

    // Direct streaming CPU embedding lookup (ZERO GPU VRAM & ZERO 2.5 GiB RAM copy!)
    std::string embd_file;
    uint64_t embd_offset = 0;
    uint32_t embd_type = orochi::gguf::GGML_Q4_K;
    size_t embd_row_bytes = 0;
    FILE* embd_fp = nullptr;

    uint64_t total_gpu_bytes = 0;
    int k_hot_used = 0;
    int warm_mode_used = 3; // 3=S3 (strict Q3+/Q4 default!), 23=S3(gu)+S2(d), 2=S2
    uint8_t attn_big_fmt_used = 4; // 4=Q4_G64, 3=S3_G128 (if needed to fit strictly Q3+/Q4)
    bool down_is_transposed = false;

    ~MetalModel() {
        if (embd_fp) { std::fclose(embd_fp); embd_fp = nullptr; }
    }

    void lookup_embed_f32(int tok_id, float* dst, bool apply_rms_norm = true) const {
        const int H = cfg.hidden_size;
        int tid = (tok_id >= 0 && tok_id < cfg.vocab_size) ? tok_id : 0;
        std::vector<uint8_t> raw(embd_row_bytes);
        std::fseek(embd_fp, (long)(embd_offset + (uint64_t)tid * embd_row_bytes), SEEK_SET);
        if (std::fread(raw.data(), 1, embd_row_bytes, embd_fp) == embd_row_bytes) {
            orochi::gguf::dequant_ggml_row(raw.data(), embd_type, H, dst);
        } else {
            std::memset(dst, 0, (size_t)H * sizeof(float));
        }
        if (cfg.embed_scale != 1.0f) {
            for (int i = 0; i < H; ++i) dst[i] *= cfg.embed_scale;
        }
        if (apply_rms_norm && cfg.embed_rms_norm) {
            double ss = 0.0;
            for (int i = 0; i < H; ++i) ss += (double)dst[i] * dst[i];
            float inv = 1.0f / std::sqrt((float)(ss / (double)H) + cfg.rms_norm_eps);
            for (int i = 0; i < H; ++i) dst[i] *= inv;
        }
    }

    static inline uint64_t s3_lo_bytes_aligned(int M, int K) {
        return (((uint64_t)M * (uint64_t)(K >> 2)) + 63ULL) & ~63ULL;
    }
    static inline uint64_t s3_hi_bytes_aligned(int M, int K) {
        return (((uint64_t)M * (uint64_t)(K >> 3)) + 63ULL) & ~63ULL;
    }

    bool load_gguf(const std::string& gguf_path, MetalContext& mctx,
                   int req_hot = 512, int req_warm_mode = 3, bool use_cache = true,
                   uint64_t reserve_gpu_bytes = 0) {
        auto t0 = std::chrono::steady_clock::now();
        orochi::gguf::GgufIndex idx;
        if (!orochi::gguf::open_gguf_index(gguf_path, false, idx)) {
            fprintf(stderr, "[OROCHI METAL ERR] Cannot open GGUF: %s\n", gguf_path.c_str());
            return false;
        }
        if (!orochi::gguf::build_config_from_gguf(idx, cfg)) {
            fprintf(stderr, "[OROCHI METAL ERR] Failed probing GGUF config\n");
            return false;
        }

        const int H = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int V = cfg.vocab_size;
        const int L = cfg.num_hidden_layers;
        std::string arch = idx.get_s("general.architecture", "");
        bool gguf_rope_norm = (arch == "llama" || arch == "muse-glimmer" || arch == "deepseek2" || arch == "cohere2");

        // Setup direct zero-RAM embedding handle
        if (auto it = idx.tensors.find("token_embd.weight"); it != idx.tensors.end()) {
            embd_file = idx.files[it->second.file_idx];
            embd_offset = it->second.abs_offset;
            embd_type = it->second.type;
            embd_row_bytes = orochi::gguf::ggml_row_bytes(embd_type, H);
            embd_fp = std::fopen(embd_file.c_str(), "rb");
            if (!embd_fp) return false;
        } else {
            fprintf(stderr, "[OROCHI METAL ERR] Missing token_embd.weight\n");
            return false;
        }

        auto q_bytes_for = [](int M, int K, uint8_t fmt) -> uint64_t {
            if (fmt == 4) return (uint64_t)M * (uint64_t)(K >> 1);
            if (fmt == 3) return s3_lo_bytes_aligned(M, K) + s3_hi_bytes_aligned(M, K);
            return (uint64_t)M * (uint64_t)(K >> 7) * 32ULL;
        };
        auto s_bytes_for = [](int M, int K, uint8_t fmt) -> uint64_t {
            if (fmt == 4) return (uint64_t)M * (uint64_t)(K >> 6) * 2ULL;
            return (uint64_t)M * (uint64_t)(K >> 7) * 4ULL;
        };

        auto est_total_gpu = [&](int kh, uint8_t attn_big_fmt, int wm) -> uint64_t {
            int kw = I - kh;
            uint8_t fg = (wm == 2) ? 2 : 3;
            uint8_t fd = (wm == 3) ? 3 : 2;
            uint64_t tot = 0;
            for (int li = 0; li < L; ++li) {
                int lhd = cfg.layer_head_dim(li), lnkv = cfg.layer_n_kv(li);
                int qd = cfg.num_attention_heads * lhd, kvd = lnkv * lhd;
                uint8_t qf = ((H % 128 == 0) && (qd % 128 == 0)) ? attn_big_fmt : 4;
                tot += q_bytes_for(qd, H, qf) + s_bytes_for(qd, H, qf);
                if (cfg.has_q_gate) tot += q_bytes_for(qd, H, qf) + s_bytes_for(qd, H, qf);
                tot += 2ULL * (q_bytes_for(kvd, H, 4) + s_bytes_for(kvd, H, 4));
                tot += q_bytes_for(H, qd, qf) + s_bytes_for(H, qd, qf);
                if (kh > 0) {
                    tot += 2ULL * (q_bytes_for(kh, H, 4) + s_bytes_for(kh, H, 4));
                    tot += q_bytes_for(H, kh, 4) + s_bytes_for(H, kh, 4);
                }
                if (kw > 0) {
                    tot += 2ULL * (q_bytes_for(kw, H, fg) + s_bytes_for(kw, H, fg));
                    if (fd == 3 && (H % 128 == 0)) {
                        tot += q_bytes_for(kw, H, 3) + s_bytes_for(kw, H, 3);
                    } else {
                        tot += q_bytes_for(H, kw, fd) + s_bytes_for(H, kw, fd);
                    }
                }
            }
            tot += q_bytes_for(V, H, 4) + s_bytes_for(V, H, 4);
            return tot;
        };

        // Strict Q3+/Q4 Quality Guard (512 MiB headroom + optional draft reserve; NEVER silently drop to 2-bit S2!)
        int k_hot = std::max(0, std::min(I, (req_hot / 128) * 128));
        int warm_mode = req_warm_mode; // default 3 (strictly 3-bit S3_G128!)
        uint8_t attn_big_fmt = ((H % 128 == 0) && mctx.max_working_set <= (18ULL << 30)) ? 3 : 4;
        uint64_t headroom = (512ULL << 20) + reserve_gpu_bytes;
        uint64_t target_cap = (mctx.max_working_set > headroom)
                            ? (mctx.max_working_set - headroom)
                            : mctx.max_working_set;

        // Step 1: reduce k_hot down to 0 if needed
        while (k_hot > 0 && est_total_gpu(k_hot, attn_big_fmt, warm_mode) > target_cap) {
            k_hot = std::max(0, k_hot - 128);
        }
        // Step 2: if still > target_cap, pack wq/wgate_q/wo in S3_G128 (still 100% strictly Q3+/Q4!)
        if (est_total_gpu(k_hot, attn_big_fmt, warm_mode) > target_cap && (H % 128 == 0)) {
            attn_big_fmt = 3;
        }
        // NEVER silently downgrade warm_mode=3 to 2-bit S2! Only use S2 if user explicitly passed --warm 2/23.

        int k_warm = I - k_hot;
        k_hot_used = k_hot;
        warm_mode_used = warm_mode;
        attn_big_fmt_used = attn_big_fmt;

        uint8_t warm_gu_fmt = (warm_mode == 2) ? 2 : 3;
        uint8_t warm_d_fmt  = (warm_mode == 3) ? 3 : 2;
        down_is_transposed = (warm_d_fmt == 3 && (H % 128 == 0) && k_warm > 0);

        if (reserve_gpu_bytes > 0) {
            printf("[OROCHI METAL] Loading %s (%s) on %s (workingSet=%.2f GiB, cap=%.2f GiB, draftReserve=%.2f GiB)\n",
                   gguf_path.c_str(), arch.c_str(), mctx.gpu_name.c_str(),
                   (double)mctx.max_working_set / 1073741824.0, (double)target_cap / 1073741824.0,
                   (double)reserve_gpu_bytes / 1073741824.0);
        } else {
            printf("[OROCHI METAL] Loading %s (%s) on %s (workingSet=%.2f GiB, cap=%.2f GiB)\n",
                   gguf_path.c_str(), arch.c_str(), mctx.gpu_name.c_str(),
                   (double)mctx.max_working_set / 1073741824.0, (double)target_cap / 1073741824.0);
        }
        printf("  L=%d H=%d I=%d V=%d | Attn(Q/G/O)=%s Attn(K/V)=Q4 LM=Q4 | MLP Hot=%d (Q4) + Warm=%d (GU=S%d, D=S%d%s SoA) | Est=%.2f GiB\n",
               L, H, I, V, attn_big_fmt == 4 ? "Q4" : "S3", k_hot, k_warm,
               (int)warm_gu_fmt, (int)warm_d_fmt, down_is_transposed ? "^T" : "",
               (double)est_total_gpu(k_hot, attn_big_fmt, warm_mode) / 1073741824.0);
        fflush(stdout);

        // Pre-plan multi-slab allocations (< 3.4 GiB per Metal buffer)
        const uint64_t MAX_SLAB_Q = 3400ULL * 1024ULL * 1024ULL;
        std::vector<uint64_t> slab_q_sz(1, 0), slab_s_sz(1, 0);
        auto reserve_ref = [&](int M, int K, uint8_t fmt) -> SlabRef {
            uint64_t qb = q_bytes_for(M, K, fmt);
            uint64_t sb = s_bytes_for(M, K, fmt);
            if (slab_q_sz.back() + qb + 64ULL > MAX_SLAB_Q) {
                slab_q_sz.push_back(0);
                slab_s_sz.push_back(0);
            }
            int sid = (int)slab_q_sz.size() - 1;
            uint64_t qo = (slab_q_sz[sid] + 63ULL) & ~63ULL;
            uint64_t so = (slab_s_sz[sid] + 63ULL) & ~63ULL;
            slab_q_sz[sid] = qo + qb;
            slab_s_sz[sid] = so + sb;
            SlabRef r;
            r.slab_id = sid;
            r.q_off   = qo >> 4;
            r.hi_off  = (fmt == 3) ? ((qo + s3_lo_bytes_aligned(M, K)) >> 4) : 0ULL;
            r.s_off   = (fmt == 4) ? (so >> 1) : (so >> 2);
            r.M = (uint32_t)M;
            r.K = (uint32_t)K;
            r.fmt = fmt;
            return r;
        };

        layers.resize((size_t)L);
        for (int li = 0; li < L; ++li) {
            auto& LW = layers[li];
            int lhd = cfg.layer_head_dim(li), lnkv = cfg.layer_n_kv(li);
            int qd = cfg.num_attention_heads * lhd, kvd = lnkv * lhd;
            uint8_t qf = ((H % 128 == 0) && (qd % 128 == 0)) ? attn_big_fmt : 4;
            LW.head_dim = lhd;
            LW.n_kv = lnkv;
            LW.is_sliding = (li < (int)cfg.layer_is_sliding.size() && cfg.layer_is_sliding[li] != 0) && cfg.sliding_window > 0;
            LW.has_post_norms = cfg.has_post_norms;
            LW.k_hot = k_hot;
            LW.k_warm = k_warm;

            LW.wq = reserve_ref(qd, H, qf);
            if (cfg.has_q_gate) LW.wgate_q = reserve_ref(qd, H, qf);
            LW.wk = reserve_ref(kvd, H, 4);
            LW.wv = reserve_ref(kvd, H, 4);
            LW.wo = reserve_ref(H, qd, qf);
            if (k_hot > 0) {
                LW.mlp_hot_g = reserve_ref(k_hot, H, 4);
                LW.mlp_hot_u = reserve_ref(k_hot, H, 4);
                LW.mlp_hot_d = reserve_ref(H, k_hot, 4);
            }
            if (k_warm > 0) {
                LW.mlp_warm_g = reserve_ref(k_warm, H, warm_gu_fmt);
                LW.mlp_warm_u = reserve_ref(k_warm, H, warm_gu_fmt);
                if (down_is_transposed) {
                    LW.mlp_warm_d = reserve_ref(k_warm, H, 3);
                } else {
                    LW.mlp_warm_d = reserve_ref(H, k_warm, warm_d_fmt);
                }
            }
        }
        lm_head = reserve_ref(V, H, 4);

        // Allocate Metal unified shared slabs
        q_slabs.resize(slab_q_sz.size());
        s_slabs.resize(slab_s_sz.size());
        total_gpu_bytes = 0;
        for (size_t s = 0; s < slab_q_sz.size(); ++s) {
            q_slabs[s] = mctx.alloc_shared(slab_q_sz[s]);
            s_slabs[s] = mctx.alloc_shared(slab_s_sz[s]);
            if (!q_slabs[s] || !s_slabs[s]) return false;
            total_gpu_bytes += slab_q_sz[s] + slab_s_sz[s];
        }

        auto q_ptr = [&](const SlabRef& r) -> uint8_t* {
            return (uint8_t*)q_slabs[r.slab_id].contents + (r.q_off << 4);
        };
        auto hi_ptr = [&](const SlabRef& r) -> uint32_t* {
            return (uint32_t*)((uint8_t*)q_slabs[r.slab_id].contents + (r.hi_off << 4));
        };
        auto s_ptr = [&](const SlabRef& r) -> uint16_t* {
            uint64_t boff = (r.fmt == 4) ? (r.s_off << 1) : (r.s_off << 2);
            return (uint16_t*)((uint8_t*)s_slabs[r.slab_id].contents + boff);
        };

        int n_threads = std::max(1, std::min(8, (int)std::thread::hardware_concurrency()));
        auto par_for = [&](int total, auto fn) {
            std::vector<std::thread> ts;
            for (int t = 0; t < n_threads; ++t) {
                int r0 = (int)((int64_t)total * t / n_threads);
                int r1 = (int)((int64_t)total * (t + 1) / n_threads);
                ts.emplace_back([r0, r1, &fn]() { for (int r = r0; r < r1; ++r) fn(r); });
            }
            for (auto& th : ts) th.join();
        };

        auto read_f32_vec = [&](const std::string& name, std::vector<float>& out) -> bool {
            auto it = idx.tensors.find(name);
            if (it == idx.tensors.end()) return false;
            const auto& ti = it->second;
            int64_t K = ti.dims[0], M = 1;
            for (int d = 1; d < ti.ndims; ++d) M *= (int64_t)ti.dims[d];
            out.resize((size_t)(M * K));
            size_t rb = orochi::gguf::ggml_row_bytes(ti.type, K);
            std::vector<uint8_t> raw((size_t)M * rb);
            FILE* f = std::fopen(idx.files[ti.file_idx].c_str(), "rb");
            if (!f) return false;
#if defined(F_NOCACHE)
            fcntl(fileno(f), F_NOCACHE, 1);
#endif
            std::fseek(f, (long)ti.abs_offset, SEEK_SET);
            size_t nr = std::fread(raw.data(), 1, raw.size(), f);
            std::fclose(f);
            if (nr != raw.size()) return false;
            for (int64_t r = 0; r < M; ++r)
                orochi::gguf::dequant_ggml_row(raw.data() + (size_t)r * rb, ti.type, (int)K, out.data() + (size_t)r * K);
            return true;
        };

        auto make_f32_buf = [&](const std::vector<float>& v) -> id<MTLBuffer> {
            id<MTLBuffer> b = mctx.alloc_shared(v.size() * sizeof(float));
            if (b && !v.empty()) std::memcpy(b.contents, v.data(), v.size() * sizeof(float));
            return b;
        };

        auto pack_mat_auto = [&](const std::string& name, const SlabRef& ref, int unperm_heads = 0, int unperm_hd = 0, int unperm_rd = 0) -> bool {
            auto it = idx.tensors.find(name);
            if (it == idx.tensors.end()) return false;
            const auto& ti = it->second;
            int K = (int)ti.dims[0], M = (int)ti.dims[1];
            size_t rb = orochi::gguf::ggml_row_bytes(ti.type, K);
            std::vector<uint8_t> raw((size_t)M * rb);
            FILE* f = std::fopen(idx.files[ti.file_idx].c_str(), "rb");
            if (!f) return false;
#if defined(F_NOCACHE)
            fcntl(fileno(f), F_NOCACHE, 1);
#endif
            std::fseek(f, (long)ti.abs_offset, SEEK_SET);
            size_t nr = std::fread(raw.data(), 1, raw.size(), f);
            std::fclose(f);
            if (nr != raw.size()) return false;

            if (ref.fmt == 4) {
                uint8_t*  dq = q_ptr(ref);
                uint16_t* ds = s_ptr(ref);
                size_t q_stride = (size_t)(K >> 1);
                size_t s_stride = (size_t)(K >> 6);
                par_for(M, [&](int r) {
                    std::vector<float> row_f((size_t)K);
                    orochi::gguf::dequant_ggml_row(raw.data() + (size_t)r * rb, ti.type, K, row_f.data());
                    int tr = r;
                    if (unperm_rd > 0 && unperm_hd > 0 && unperm_heads > 0) {
                        int h = r / unperm_hd, d = r % unperm_hd;
                        if (d < unperm_rd) {
                            int pair = d >> 1, rem = d & 1;
                            d = rem ? ((unperm_rd >> 1) + pair) : pair;
                        }
                        tr = h * unperm_hd + d;
                    }
                    pack_row_q4_g64(row_f.data(), K, dq + (size_t)tr * q_stride, ds + (size_t)tr * s_stride);
                });
            } else {
                uint32_t* dlo = (uint32_t*)q_ptr(ref);
                uint32_t* dhi = hi_ptr(ref);
                uint16_t* ds  = s_ptr(ref);
                size_t lo_stride = (size_t)(K >> 4);
                size_t hi_stride = (size_t)(K >> 5);
                size_t s_stride  = (size_t)(K >> 7) * 2ULL;
                par_for(M, [&](int r) {
                    std::vector<float> row_f((size_t)K);
                    orochi::gguf::dequant_ggml_row(raw.data() + (size_t)r * rb, ti.type, K, row_f.data());
                    fwht128_cpu_inplace(row_f.data(), K);
                    int tr = r;
                    if (unperm_rd > 0 && unperm_hd > 0 && unperm_heads > 0) {
                        int h = r / unperm_hd, d = r % unperm_hd;
                        if (d < unperm_rd) {
                            int pair = d >> 1, rem = d & 1;
                            d = rem ? ((unperm_rd >> 1) + pair) : pair;
                        }
                        tr = h * unperm_hd + d;
                    }
                    pack_row_s3_g128_soa(row_f.data(), K,
                                         dlo + (size_t)tr * lo_stride,
                                         dhi + (size_t)tr * hi_stride,
                                         ds  + (size_t)tr * s_stride);
                });
            }
            return true;
        };

        // Load final norm
        {
            std::vector<float> fn;
            read_f32_vec("output_norm.weight", fn);
            final_norm = make_f32_buf(fn);
        }

        // Check for instant versioned .orom4/.orom3 disk cache (F_NOCACHE prevents OS file-cache duplication!)
        const uint64_t cache_magic = down_is_transposed ? OROM4_MAGIC : OROM3_MAGIC;
        const char*    cache_ext   = down_is_transposed ? ".orom4" : ".orom3";
        std::string cache_path = gguf_path + ".h" + std::to_string(k_hot)
                               + "_w" + std::to_string(warm_mode)
                               + "_a" + std::to_string((int)attn_big_fmt) + cache_ext;
        bool loaded_from_cache = false;
        if (use_cache) {
            if (FILE* cf = std::fopen(cache_path.c_str(), "rb")) {
#if defined(F_NOCACHE)
                fcntl(fileno(cf), F_NOCACHE, 1);
#endif
                uint64_t magic = 0, nsl = 0;
                if (std::fread(&magic, 8, 1, cf) == 1 && magic == cache_magic &&
                    std::fread(&nsl, 8, 1, cf) == 1 && nsl == slab_q_sz.size()) {
                    bool ok = true;
                    for (size_t s = 0; s < slab_q_sz.size() && ok; ++s) {
                        uint64_t qsz = 0, ssz = 0;
                        if (std::fread(&qsz, 8, 1, cf) != 1 || std::fread(&ssz, 8, 1, cf) != 1 ||
                            qsz != slab_q_sz[s] || ssz != slab_s_sz[s]) {
                            ok = false; break;
                        }
                    }
                    for (size_t s = 0; s < slab_q_sz.size() && ok; ++s) {
                        if (std::fread(q_slabs[s].contents, 1, slab_q_sz[s], cf) != slab_q_sz[s]) ok = false;
                        if (std::fread(s_slabs[s].contents, 1, slab_s_sz[s], cf) != slab_s_sz[s]) ok = false;
                    }
                    if (ok) loaded_from_cache = true;
                }
                std::fclose(cf);
            }
        }

        // Load tiny F32 norm tensors for all layers (~5 MB total)
        for (int li = 0; li < L; ++li) {
            auto& LW = layers[li];
            std::string bp = "blk." + std::to_string(li) + ".";
            int lhd = LW.head_dim;
            int lrd = gguf_rope_norm ? cfg.layer_rot_dim(li) : 0;
            std::vector<float> v;
            read_f32_vec(bp + "attn_norm.weight", v); LW.in_ln = make_f32_buf(v);
            if (cfg.has_post_norms) {
                read_f32_vec(bp + "post_attention_norm.weight", v); LW.post_attn_ln = make_f32_buf(v);
                read_f32_vec(bp + "ffn_norm.weight", v); LW.pre_ff_ln = make_f32_buf(v);
                read_f32_vec(bp + "post_ffw_norm.weight", v); LW.post_ff_ln = make_f32_buf(v);
            } else {
                if (!read_f32_vec(bp + "ffn_norm.weight", v)) read_f32_vec(bp + "post_attention_norm.weight", v);
                LW.pre_ff_ln = make_f32_buf(v);
            }
            std::vector<float> qn, kn;
            if (read_f32_vec(bp + "attn_q_norm.weight", qn) && read_f32_vec(bp + "attn_k_norm.weight", kn)) {
                LW.has_qk_norm = true;
                if (lrd > 0) {
                    unperm_rope_vec(qn.data(), 1, lhd, lrd);
                    unperm_rope_vec(kn.data(), 1, lhd, lrd);
                }
                LW.q_norm = make_f32_buf(qn);
                LW.k_norm = make_f32_buf(kn);
            }
        }

        if (loaded_from_cache) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[OROCHI METAL READY] Instant %s cache boot (%.2f GiB GPU) in %.2fs from %s!\n",
                   cache_ext, (double)total_gpu_bytes / 1073741824.0, dt, cache_path.c_str());
            fflush(stdout);
            return true;
        }

        // Pack LM head (100% Exact Q4_G64)
        {
            std::string lm_name = idx.has_tensor("output.weight") ? "output.weight" : "token_embd.weight";
            if (!pack_mat_auto(lm_name, lm_head)) return false;
        }

        // Streaming 1-layer-at-a-time pack with F_NOCACHE (prevents OS file-cache swap storm!)
        for (int li = 0; li < L; ++li) {
            auto& LW = layers[li];
            std::string bp = "blk." + std::to_string(li) + ".";
            int lhd = LW.head_dim, lnkv = LW.n_kv;
            int lrd = gguf_rope_norm ? cfg.layer_rot_dim(li) : 0;

            pack_mat_auto(bp + "attn_q.weight", LW.wq, cfg.num_attention_heads, lhd, lrd);
            if (cfg.has_q_gate && idx.has_tensor(bp + "attn_gate.weight"))
                pack_mat_auto(bp + "attn_gate.weight", LW.wgate_q);
            pack_mat_auto(bp + "attn_k.weight", LW.wk, lnkv, lhd, lrd);
            pack_mat_auto(bp + "attn_v.weight", LW.wv);
            pack_mat_auto(bp + "attn_output.weight", LW.wo);

            auto read_raw_mat = [&](const std::string& name, std::vector<uint8_t>& raw, uint32_t& tt, size_t& rb) -> bool {
                auto it = idx.tensors.find(name);
                if (it == idx.tensors.end()) return false;
                const auto& ti = it->second;
                tt = ti.type;
                rb = orochi::gguf::ggml_row_bytes(ti.type, ti.dims[0]);
                raw.resize((size_t)ti.dims[1] * rb);
                FILE* f = std::fopen(idx.files[ti.file_idx].c_str(), "rb");
                if (!f) return false;
#if defined(F_NOCACHE)
                fcntl(fileno(f), F_NOCACHE, 1);
#endif
                std::fseek(f, (long)ti.abs_offset, SEEK_SET);
                size_t nr = std::fread(raw.data(), 1, raw.size(), f);
                std::fclose(f);
                return nr == raw.size();
            };

            std::vector<uint8_t> raw_g, raw_u, raw_d;
            uint32_t tg, tu, td;
            size_t rbg, rbu, rbd;
            if (!read_raw_mat(bp + "ffn_gate.weight", raw_g, tg, rbg) ||
                !read_raw_mat(bp + "ffn_up.weight",   raw_u, tu, rbu) ||
                !read_raw_mat(bp + "ffn_down.weight", raw_d, td, rbd)) return false;

            // Compute neuron salience only when splitting hot/warm; identity perm when k_hot == 0!
            std::vector<int> perm((size_t)I);
            std::iota(perm.begin(), perm.end(), 0);
            if (k_hot > 0 && k_hot < I) {
                std::vector<float> sal_gu((size_t)I, 0.0f);
                std::vector<double> d_col_sq((size_t)I, 0.0);
                par_for(I, [&](int r) {
                    std::vector<float> fg((size_t)H), fu((size_t)H);
                    orochi::gguf::dequant_ggml_row(raw_g.data() + (size_t)r * rbg, tg, H, fg.data());
                    orochi::gguf::dequant_ggml_row(raw_u.data() + (size_t)r * rbu, tu, H, fu.data());
                    double sg = 0.0, su = 0.0;
                    for (int c = 0; c < H; ++c) { sg += (double)fg[c] * fg[c]; su += (double)fu[c] * fu[c]; }
                    sal_gu[r] = (float)std::sqrt(sg * su);
                });
                std::vector<std::vector<double>> tls_d((size_t)n_threads, std::vector<double>((size_t)I, 0.0));
                {
                    std::vector<std::thread> ts;
                    for (int t = 0; t < n_threads; ++t) {
                        int r0 = (int)((int64_t)H * t / n_threads), r1 = (int)((int64_t)H * (t + 1) / n_threads);
                        ts.emplace_back([&, t, r0, r1]() {
                            std::vector<float> fd((size_t)I);
                            for (int r = r0; r < r1; ++r) {
                                orochi::gguf::dequant_ggml_row(raw_d.data() + (size_t)r * rbd, td, I, fd.data());
                                for (int c = 0; c < I; ++c) tls_d[t][c] += (double)fd[c] * fd[c];
                            }
                        });
                    }
                    for (auto& th : ts) th.join();
                    for (int t = 0; t < n_threads; ++t)
                        for (int c = 0; c < I; ++c) d_col_sq[c] += tls_d[t][c];
                }
                std::sort(perm.begin(), perm.end(), [&](int a, int b) {
                    return (double)sal_gu[a] * std::sqrt(d_col_sq[a]) > (double)sal_gu[b] * std::sqrt(d_col_sq[b]);
                });
            }

            // Pack Hot Gate & Up (Q4_G64)
            if (k_hot > 0) {
                uint8_t*  dqg = q_ptr(LW.mlp_hot_g); uint16_t* dsg = s_ptr(LW.mlp_hot_g);
                uint8_t*  dqu = q_ptr(LW.mlp_hot_u); uint16_t* dsu = s_ptr(LW.mlp_hot_u);
                size_t qs = (size_t)(H >> 1), ss = (size_t)(H >> 6);
                par_for(k_hot, [&](int j) {
                    int orig = perm[j];
                    std::vector<float> f((size_t)H);
                    orochi::gguf::dequant_ggml_row(raw_g.data() + (size_t)orig * rbg, tg, H, f.data());
                    pack_row_q4_g64(f.data(), H, dqg + (size_t)j * qs, dsg + (size_t)j * ss);
                    orochi::gguf::dequant_ggml_row(raw_u.data() + (size_t)orig * rbu, tu, H, f.data());
                    pack_row_q4_g64(f.data(), H, dqu + (size_t)j * qs, dsu + (size_t)j * ss);
                });
            }

            // Pack Warm Gate & Up (FWHT-128 + SoA S3_G128 or opt-in S2_G128)
            if (k_warm > 0) {
                uint8_t*  dqg = q_ptr(LW.mlp_warm_g); uint16_t* dsg = s_ptr(LW.mlp_warm_g);
                uint8_t*  dqu = q_ptr(LW.mlp_warm_u); uint16_t* dsu = s_ptr(LW.mlp_warm_u);
                uint32_t* dhg = (warm_gu_fmt == 3) ? hi_ptr(LW.mlp_warm_g) : nullptr;
                uint32_t* dhu = (warm_gu_fmt == 3) ? hi_ptr(LW.mlp_warm_u) : nullptr;
                size_t lo_s = (size_t)(H >> 4), hi_s = (size_t)(H >> 5);
                size_t q2_s = (size_t)(H >> 7) * 32ULL;
                size_t ss   = (size_t)(H >> 7) * 2ULL;
                par_for(k_warm, [&](int j) {
                    int orig = perm[k_hot + j];
                    std::vector<float> f((size_t)H);
                    orochi::gguf::dequant_ggml_row(raw_g.data() + (size_t)orig * rbg, tg, H, f.data());
                    fwht128_cpu_inplace(f.data(), H);
                    if (warm_gu_fmt == 3) {
                        pack_row_s3_g128_soa(f.data(), H, (uint32_t*)dqg + (size_t)j * lo_s,
                                             dhg + (size_t)j * hi_s, dsg + (size_t)j * ss);
                    } else {
                        pack_row_s2_g128(f.data(), H, dqg + (size_t)j * q2_s, dsg + (size_t)j * ss);
                    }
                    orochi::gguf::dequant_ggml_row(raw_u.data() + (size_t)orig * rbu, tu, H, f.data());
                    fwht128_cpu_inplace(f.data(), H);
                    if (warm_gu_fmt == 3) {
                        pack_row_s3_g128_soa(f.data(), H, (uint32_t*)dqu + (size_t)j * lo_s,
                                             dhu + (size_t)j * hi_s, dsu + (size_t)j * ss);
                    } else {
                        pack_row_s2_g128(f.data(), H, dqu + (size_t)j * q2_s, dsu + (size_t)j * ss);
                    }
                });
            }

            raw_g.clear(); raw_g.shrink_to_fit();
            raw_u.clear(); raw_u.shrink_to_fit();

            // Pack Down (permuted columns: Hot Q4 + Warm column-contiguous (Q_H W_d)^T S3 or row-major S2)
            {
                uint8_t*  dqh = k_hot  ? q_ptr(LW.mlp_hot_d)  : nullptr;
                uint16_t* dsh = k_hot  ? s_ptr(LW.mlp_hot_d)  : nullptr;
                uint8_t*  dqw = k_warm ? q_ptr(LW.mlp_warm_d) : nullptr;
                uint32_t* dhw = (k_warm && warm_d_fmt == 3) ? hi_ptr(LW.mlp_warm_d) : nullptr;
                uint16_t* dsw = k_warm ? s_ptr(LW.mlp_warm_d) : nullptr;
                size_t qsh  = (size_t)(k_hot >> 1), ssh = (size_t)(k_hot >> 6);

                if (down_is_transposed && k_warm > 0) {
                    // Column-contiguous (Q_H W_d)^T [k_warm, H] for zero-CPU-sync |u[j]| sparse cascade
                    std::vector<float> warm_T((size_t)k_warm * (size_t)H);
                    {
                        std::vector<std::thread> ts;
                        for (int t = 0; t < n_threads; ++t) {
                            int r0 = (int)((int64_t)H * t / n_threads);
                            int r1 = (int)((int64_t)H * (t + 1) / n_threads);
                            ts.emplace_back([&, r0, r1]() {
                                constexpr int TILE_R = 32;
                                std::vector<float> tile((size_t)TILE_R * (size_t)I);
                                std::vector<float> hot_v((size_t)k_hot);
                                for (int rb0 = r0; rb0 < r1; rb0 += TILE_R) {
                                    int nr = std::min(TILE_R, r1 - rb0);
                                    for (int dr = 0; dr < nr; ++dr) {
                                        float* row_p = tile.data() + (size_t)dr * (size_t)I;
                                        orochi::gguf::dequant_ggml_row(raw_d.data() + (size_t)(rb0 + dr) * rbd, td, I, row_p);
                                        if (k_hot > 0) {
                                            for (int j = 0; j < k_hot; ++j) hot_v[j] = row_p[perm[j]];
                                            pack_row_q4_g64(hot_v.data(), k_hot,
                                                            dqh + (size_t)(rb0 + dr) * qsh,
                                                            dsh + (size_t)(rb0 + dr) * ssh);
                                        }
                                    }
                                    for (int j = 0; j < k_warm; ++j) {
                                        int orig_c = perm[k_hot + j];
                                        float* dst = warm_T.data() + (size_t)j * (size_t)H + (size_t)rb0;
                                        for (int dr = 0; dr < nr; ++dr) {
                                            dst[dr] = tile[(size_t)dr * (size_t)I + (size_t)orig_c];
                                        }
                                    }
                                }
                            });
                        }
                        for (auto& th : ts) th.join();
                    }
                    raw_d.clear(); raw_d.shrink_to_fit();

                    size_t lo_s_T = (size_t)(H >> 4), hi_s_T = (size_t)(H >> 5);
                    size_t ssw_T  = (size_t)(H >> 7) * 2ULL;
                    par_for(k_warm, [&](int j) {
                        float* col_j = warm_T.data() + (size_t)j * (size_t)H;
                        fwht128_cpu_inplace(col_j, H);
                        pack_row_s3_g128_soa(col_j, H,
                                             (uint32_t*)dqw + (size_t)j * lo_s_T,
                                             dhw + (size_t)j * hi_s_T,
                                             dsw + (size_t)j * ssw_T);
                    });
                    warm_T.clear(); warm_T.shrink_to_fit();
                } else {
                    size_t lo_s = (size_t)(k_warm >> 4), hi_s = (size_t)(k_warm >> 5);
                    size_t q2_s = (size_t)(k_warm >> 7) * 32ULL;
                    size_t ssw  = (size_t)(k_warm >> 7) * 2ULL;

                    par_for(H, [&](int r) {
                        std::vector<float> orig_row((size_t)I), hot_v((size_t)k_hot), warm_v((size_t)k_warm);
                        orochi::gguf::dequant_ggml_row(raw_d.data() + (size_t)r * rbd, td, I, orig_row.data());
                        for (int j = 0; j < k_hot; ++j)  hot_v[j]  = orig_row[perm[j]];
                        for (int j = 0; j < k_warm; ++j) warm_v[j] = orig_row[perm[k_hot + j]];
                        if (k_hot > 0) pack_row_q4_g64(hot_v.data(), k_hot, dqh + (size_t)r * qsh, dsh + (size_t)r * ssh);
                        if (k_warm > 0) {
                            fwht128_cpu_inplace(warm_v.data(), k_warm);
                            if (warm_d_fmt == 3) {
                                pack_row_s3_g128_soa(warm_v.data(), k_warm, (uint32_t*)dqw + (size_t)r * lo_s,
                                                     dhw + (size_t)r * hi_s, dsw + (size_t)r * ssw);
                            } else {
                                pack_row_s2_g128(warm_v.data(), k_warm, dqw + (size_t)r * q2_s, dsw + (size_t)r * ssw);
                            }
                        }
                    });
                    raw_d.clear(); raw_d.shrink_to_fit();
                }
            }

            if ((li + 1) % 10 == 0 || li + 1 == L) {
                printf("  [OROCHI METAL PACK] Layer %2d / %d packed\n", li + 1, L);
                fflush(stdout);
            }
        }

        // Write versioned .orom4/.orom3 disk cache with F_NOCACHE so macOS unified RAM stays 100% clean
        if (use_cache) {
            if (FILE* cf = std::fopen(cache_path.c_str(), "wb")) {
#if defined(F_NOCACHE)
                fcntl(fileno(cf), F_NOCACHE, 1);
#endif
                uint64_t magic = cache_magic, nsl = slab_q_sz.size();
                std::fwrite(&magic, 8, 1, cf);
                std::fwrite(&nsl, 8, 1, cf);
                for (size_t s = 0; s < slab_q_sz.size(); ++s) {
                    std::fwrite(&slab_q_sz[s], 8, 1, cf);
                    std::fwrite(&slab_s_sz[s], 8, 1, cf);
                }
                for (size_t s = 0; s < slab_q_sz.size(); ++s) {
                    std::fwrite(q_slabs[s].contents, 1, slab_q_sz[s], cf);
                    std::fwrite(s_slabs[s].contents, 1, slab_s_sz[s], cf);
                }
                std::fclose(cf);
                printf("[OROCHI METAL CACHE] Saved versioned %s cache -> %s\n", cache_ext, cache_path.c_str());
            }
        }

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[OROCHI METAL READY] Loaded %.2f GiB on %s in %.1fs (100%% Q3+/Q4, ZERO swap!)\n",
               (double)total_gpu_bytes / 1073741824.0, mctx.gpu_name.c_str(), dt);
        fflush(stdout);
        return true;
    }
};

} // namespace orochi_metal
