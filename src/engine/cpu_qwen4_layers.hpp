#pragma once
// cpu_qwen4_layers.hpp — Pure-CPU Modular Layers for Qwen4-35B-A3B (`qwen4exp`) (OROCHI-CPU)
//
// Level 4 header: depends only on Level 0-3 headers (`cpu_pool.hpp`, `os_io_compat.hpp`,
// `cpu_moe_kernels.hpp`, `cpu_kv_kernels.hpp`). Pure C++17, zero Vulkan, zero std::getenv, -fno-rtti compliant.
//
// Implements:
//   1. 4-Stream Hyper-Connections (`Qwen4HcWeights`, `qwen4_hc_pre_batch`, `qwen4_hc_post_batch`)
//      matching `qwen4_ops.comp` OP 0/1/2/3 bit-for-bit on ANY GGUF quant (Q4_K..Q8_0/BF16/F16/F32).
//   2. `blk.1` Engram Per-Layer Embedding (`CpuQwen4PleLayer`, `Qwen4PleState`) with zero-RAM
//      `pread_exact` from Shard 2 (`per_layer_token_embd.weight`), exact 64-bit XOR-mul 2/3-gram
//      hash, batched SIMD `ple_key`/`ple_value` GEMM, grouped RMSNorm, signed-sqrt gate, dilated
//      causal Conv1D (k=4, d=3), and per-slot O(1) snapshot/rollback.
//   3. Host-Side 1M-Context QSA Sparse Block Indexer (`CpuQsaIndexerLayer`, `Qwen4QsaState`) with
//      mean-pool-4 before RMSNorm + partial RoPE, lazy FP16 compressed keys (0 B at init, ~64 MiB/layer
//      at 1,048,576 tokens), parallel SIMD FP16 multi-head scoring, guaranteed local recent tail,
//      and O(1) bit-exact checkpoint/rollback.

#include "cpu_kv_kernels.hpp"
#include "cpu_moe_kernels.hpp"
#include "cpu_pool.hpp"
#include "os_io_compat.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace orochi::cpu_moe {

// ============================================================================
// 1. 4-Stream Hyper-Connections (HC) — Vectorized SIMD + Fused L1-hot ActQ8
// ============================================================================
struct Qwen4HcWeights {
    std::vector<float> norm_w;        // [hc_count * H] F32 (GGUF pre-folded direct weight, NO +1)
    MatrixView         w_down_inject; // [hc_lowrank + hc_count, hc_count * H] (or [hc_lowrank, hc_count * H] for final)
    MatrixView         w_up;          // [hc_count * H, hc_lowrank]

    bool valid() const {
        return !norm_w.empty() && w_down_inject.valid() && w_up.valid();
    }
};

struct Qwen4HcScratch {
    AlignedFloatVec           normed;   // [B * hc_count * H]
    AlignedFloatVec           down_inj; // [B * (hc_lowrank + hc_count)]
    AlignedFloatVec           down_act; // [B * hc_lowrank]
    AlignedFloatVec           up;       // [B * hc_count * H]
    std::vector<ActQ8>        xq_hc;
    std::vector<const ActQ8*> xq_hc_ptrs;
    std::vector<ActQ8>        xq_lr;
    std::vector<const ActQ8*> xq_lr_ptrs;
    std::vector<float*>       y_ptrs;
};

#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), noinline))
static void hc_mix4_range_avx512(const float* __restrict__ nrm,
                                 const float* __restrict__ upv,
                                 float* __restrict__ dst,
                                 int H, int h0, int h1, float inv_hc) {
    const __m512  v1       = _mm512_set1_ps(1.0f);
    const __m512  vinv     = _mm512_set1_ps(inv_hc);
    const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    const size_t s1 = static_cast<size_t>(H);
    const size_t s2 = static_cast<size_t>(H) * 2u;
    const size_t s3 = static_cast<size_t>(H) * 3u;
    int h = h0;
    for (; h + 16 <= h1; h += 16) {
        const size_t ho = static_cast<size_t>(h);
        __m512 u0 = _mm512_loadu_ps(upv + ho);
        __m512 n0 = _mm512_loadu_ps(nrm + ho);
        __m512 t0 = _mm512_div_ps(n0, _mm512_add_ps(v1, fast_exp_clamped_avx512(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(u0), sign_bit)))));
        __m512 u1 = _mm512_loadu_ps(upv + s1 + ho);
        __m512 n1 = _mm512_loadu_ps(nrm + s1 + ho);
        __m512 t1 = _mm512_div_ps(n1, _mm512_add_ps(v1, fast_exp_clamped_avx512(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(u1), sign_bit)))));
        __m512 u2 = _mm512_loadu_ps(upv + s2 + ho);
        __m512 n2 = _mm512_loadu_ps(nrm + s2 + ho);
        __m512 t2 = _mm512_div_ps(n2, _mm512_add_ps(v1, fast_exp_clamped_avx512(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(u2), sign_bit)))));
        __m512 u3 = _mm512_loadu_ps(upv + s3 + ho);
        __m512 n3 = _mm512_loadu_ps(nrm + s3 + ho);
        __m512 t3 = _mm512_div_ps(n3, _mm512_add_ps(v1, fast_exp_clamped_avx512(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(u3), sign_bit)))));
        __m512 acc = _mm512_add_ps(_mm512_add_ps(t0, t1), _mm512_add_ps(t2, t3));
        _mm512_storeu_ps(dst + ho, _mm512_mul_ps(acc, vinv));
    }
    for (; h < h1; ++h) {
        const size_t ho = static_cast<size_t>(h);
        float acc = nrm[ho]      / (1.0f + fast_exp_clamped_f32(-upv[ho]))
                  + nrm[s1 + ho] / (1.0f + fast_exp_clamped_f32(-upv[s1 + ho]))
                  + nrm[s2 + ho] / (1.0f + fast_exp_clamped_f32(-upv[s2 + ho]))
                  + nrm[s3 + ho] / (1.0f + fast_exp_clamped_f32(-upv[s3 + ho]));
        dst[ho] = acc * inv_hc;
    }
}
#endif

// Vectorized HC mix-collapse on [h0..h1):
//   dst[h] = inv_hc * sum_{c=0..hc_count-1} (nrm[c*H + h] / (1 + exp(-upv[c*H + h])))
static inline void hc_mix_collapse_range(const float* __restrict__ nrm,
                                         const float* __restrict__ upv,
                                         float* __restrict__ dst,
                                         int H, int hc_count, int h0, int h1, float inv_hc) {
    if (hc_count == 4) {
#if defined(OROCHI_ARCH_X86) && (defined(__GNUC__) || defined(__clang__))
        if (h1 - h0 >= 16 && cpu_has_avx512f()) {
            hc_mix4_range_avx512(nrm, upv, dst, H, h0, h1, inv_hc);
            return;
        }
#endif
        const size_t s1 = static_cast<size_t>(H);
        const size_t s2 = static_cast<size_t>(H) * 2u;
        const size_t s3 = static_cast<size_t>(H) * 3u;
        int h = h0;
#if defined(OROCHI_ARCH_X86) && defined(__AVX2__) && defined(__FMA__)
        const __m256 v1   = _mm256_set1_ps(1.0f);
        const __m256 vinv = _mm256_set1_ps(inv_hc);
        const __m256 neg0 = _mm256_set1_ps(-0.0f);
        for (; h + 8 <= h1; h += 8) {
            const size_t ho = static_cast<size_t>(h);
            auto term = [&](size_t off) -> __m256 {
                __m256 u = _mm256_loadu_ps(upv + off);
                __m256 n = _mm256_loadu_ps(nrm + off);
                __m256 e = fast_exp_clamped_avx2(_mm256_xor_ps(u, neg0));
                return _mm256_div_ps(n, _mm256_add_ps(v1, e));
            };
            __m256 acc = _mm256_add_ps(_mm256_add_ps(term(ho), term(s1 + ho)),
                                       _mm256_add_ps(term(s2 + ho), term(s3 + ho)));
            _mm256_storeu_ps(dst + ho, _mm256_mul_ps(acc, vinv));
        }
#elif defined(OROCHI_ARCH_ARM64)
        const float32x4_t v1   = vdupq_n_f32(1.0f);
        const float32x4_t vinv = vdupq_n_f32(inv_hc);
        for (; h + 4 <= h1; h += 4) {
            const size_t ho = static_cast<size_t>(h);
            auto term = [&](size_t off) -> float32x4_t {
                float32x4_t u = vld1q_f32(upv + off);
                float32x4_t n = vld1q_f32(nrm + off);
                float32x4_t e = fast_exp_clamped_neon(vnegq_f32(u));
                return vdivq_f32(n, vaddq_f32(v1, e));
            };
            float32x4_t acc = vaddq_f32(vaddq_f32(term(ho), term(s1 + ho)),
                                        vaddq_f32(term(s2 + ho), term(s3 + ho)));
            vst1q_f32(dst + ho, vmulq_f32(acc, vinv));
        }
#endif
        for (; h < h1; ++h) {
            const size_t ho = static_cast<size_t>(h);
            float acc = nrm[ho]      / (1.0f + fast_exp_clamped_f32(-upv[ho]))
                      + nrm[s1 + ho] / (1.0f + fast_exp_clamped_f32(-upv[s1 + ho]))
                      + nrm[s2 + ho] / (1.0f + fast_exp_clamped_f32(-upv[s2 + ho]))
                      + nrm[s3 + ho] / (1.0f + fast_exp_clamped_f32(-upv[s3 + ho]));
            dst[ho] = acc * inv_hc;
        }
        return;
    }

    for (int h = h0; h < h1; ++h) {
        float acc = 0.0f;
        for (int c = 0; c < hc_count; ++c) {
            const size_t idx = static_cast<size_t>(c) * static_cast<size_t>(H) + static_cast<size_t>(h);
            acc += nrm[idx] / (1.0f + fast_exp_clamped_f32(-upv[idx]));
        }
        dst[h] = acc * inv_hc;
    }
}

// Exact `hc_pre`:
//   1. Grouped RMSNorm per stream c=0..hc_count-1: normed[t, c] = rmsnorm(hyper[t, c], norm_w[c])
//   2. down_inj = W_down_inject @ normed
//   3. If out_inj != nullptr: out_inj[t, 0..hc_count) = down_inj[t, hc_lowrank .. hc_lowrank + hc_count)
//   4. down_act[t, i] = silu(down_inj[t, i] / hc_count)
//   5. up = W_up @ down_act
//   6. out_x[t, h] = (1 / hc_count) * sum_c sigmoid(up[t, c*H + h]) * normed[t, c*H + h]
// Optional `out_xq` / `out_xq_ptrs`: fuses L1-hot `ActQ8::prepare_block_range` directly into Step 6!
static inline void qwen4_hc_pre_batch(
    CpuPool& pool,
    const Qwen4HcWeights& hc,
    const float* hyper_BxHC,
    int B,
    int H,
    int hc_count,
    int hc_lowrank,
    float rms_eps,
    float* out_x_BxH,
    float* out_inj_BxHC_cnt,
    Qwen4HcScratch& sc,
    ActQ8* out_xq = nullptr,
    const ActQ8** out_xq_ptrs = nullptr) {
    if (B <= 0 || H <= 0 || hc_count <= 0 || hc_lowrank <= 0) return;

    const int HC       = hc_count * H;
    const int down_out = hc.w_down_inject.N;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);

    sc.normed.resize(static_cast<size_t>(B) * static_cast<size_t>(HC));
    sc.down_inj.resize(static_cast<size_t>(B) * static_cast<size_t>(down_out));
    sc.down_act.resize(static_cast<size_t>(B) * static_cast<size_t>(hc_lowrank));
    sc.up.resize(static_cast<size_t>(B) * static_cast<size_t>(HC));

    if (static_cast<int>(sc.xq_hc.size()) < B) sc.xq_hc.resize(static_cast<size_t>(B));
    if (static_cast<int>(sc.xq_lr.size()) < B) sc.xq_lr.resize(static_cast<size_t>(B));
    sc.xq_hc_ptrs.resize(static_cast<size_t>(B));
    sc.xq_lr_ptrs.resize(static_cast<size_t>(B));
    sc.y_ptrs.resize(static_cast<size_t>(B));

    // Step 1: Parallel Grouped RMSNorm per (token, stream) + FUSED L1-hot ActQ8::prepare_block_range!
    const bool h_blk32 = ((H & 31) == 0);
    const int b_per_s  = H >> 5;
    for (int t = 0; t < B; ++t) {
        if (h_blk32) sc.xq_hc[static_cast<size_t>(t)].init_storage(
            sc.normed.data() + static_cast<size_t>(t) * static_cast<size_t>(HC), HC);
        sc.xq_hc_ptrs[static_cast<size_t>(t)] = &sc.xq_hc[static_cast<size_t>(t)];
        sc.y_ptrs[static_cast<size_t>(t)]     = sc.down_inj.data() + static_cast<size_t>(t) * static_cast<size_t>(down_out);
    }
    const int total_sc = B * hc_count;
    if (pool.n_threads > 1 && h_blk32 && (B >= 2 || HC >= 8192)) {
        pool.run([&](int tid, int nt) {
            const int i0 = (tid * total_sc) / nt;
            const int i1 = ((tid + 1) * total_sc) / nt;
            for (int idx = i0; idx < i1; ++idx) {
                const int t = idx / hc_count;
                const int c = idx - t * hc_count;
                const size_t t_off = static_cast<size_t>(t) * static_cast<size_t>(HC);
                const size_t c_off = static_cast<size_t>(c) * static_cast<size_t>(H);
                rmsnorm_f32(hyper_BxHC + t_off + c_off,
                            hc.norm_w.data() + c_off,
                            H, rms_eps,
                            sc.normed.data() + t_off + c_off);
                sc.xq_hc[static_cast<size_t>(t)].prepare_block_range(c * b_per_s, (c + 1) * b_per_s);
            }
        });
    } else {
        for (int t = 0; t < B; ++t) {
            const float* src = hyper_BxHC + static_cast<size_t>(t) * static_cast<size_t>(HC);
            float* dst = sc.normed.data() + static_cast<size_t>(t) * static_cast<size_t>(HC);
            for (int c = 0; c < hc_count; ++c) {
                const size_t c_off = static_cast<size_t>(c) * static_cast<size_t>(H);
                rmsnorm_f32(src + c_off, hc.norm_w.data() + c_off, H, rms_eps, dst + c_off);
            }
            sc.xq_hc[static_cast<size_t>(t)].prepare(dst, HC);
        }
    }

    // Step 2: W_down_inject @ normed -> [down_out]
    cpu_gemm_batch(pool, hc.w_down_inject, sc.xq_hc_ptrs.data(), B, sc.y_ptrs.data(), false, 1.0f);

    // Step 3 & 4: Extract inject logits + scaled SiLU on down + ActQ8 prepare over [hc_lowrank]
    auto prep_lr_tok = [&](int t) {
        const float* di = sc.down_inj.data() + static_cast<size_t>(t) * static_cast<size_t>(down_out);
        float* da       = sc.down_act.data() + static_cast<size_t>(t) * static_cast<size_t>(hc_lowrank);
        for (int i = 0; i < hc_lowrank; ++i) {
            da[i] = act_silu(di[i] * inv_hc);
        }
        if (out_inj_BxHC_cnt && down_out >= hc_lowrank + hc_count) {
            float* inj = out_inj_BxHC_cnt + static_cast<size_t>(t) * static_cast<size_t>(hc_count);
            for (int c = 0; c < hc_count; ++c) {
                inj[c] = di[hc_lowrank + c];
            }
        }
        sc.xq_lr[static_cast<size_t>(t)].prepare(da, hc_lowrank);
        sc.xq_lr_ptrs[static_cast<size_t>(t)] = &sc.xq_lr[static_cast<size_t>(t)];
        sc.y_ptrs[static_cast<size_t>(t)]     = sc.up.data() + static_cast<size_t>(t) * static_cast<size_t>(HC);
    };
    if (pool.n_threads > 1 && B >= 8) {
        pool.run([&](int tid, int nt) {
            for (int t = tid; t < B; t += nt) prep_lr_tok(t);
        });
    } else {
        for (int t = 0; t < B; ++t) prep_lr_tok(t);
    }

    // Step 5: W_up @ down_act -> [HC]
    cpu_gemm_batch(pool, hc.w_up, sc.xq_lr_ptrs.data(), B, sc.y_ptrs.data(), false, 1.0f);

    // Step 6: Parallel SIMD Mix-Collapse + FUSED L1-hot `out_xq[t].prepare_block_range`!
    const bool fuse_out_xq = (out_xq != nullptr) && h_blk32;
    if (out_xq) {
        for (int t = 0; t < B; ++t) {
            if (fuse_out_xq) {
                out_xq[t].init_storage(out_x_BxH + static_cast<size_t>(t) * static_cast<size_t>(H), H);
            }
            if (out_xq_ptrs) out_xq_ptrs[t] = &out_xq[t];
        }
    }
    const int tile_h = h_blk32 ? std::min(H, 256) : H;
    const int n_tiles_per_tok = (H + tile_h - 1) / tile_h;
    const int total_tiles = B * n_tiles_per_tok;
    if (pool.n_threads > 1 && (B >= 2 || (B * HC >= 8192 && total_tiles >= 2))) {
        pool.run([&](int tid, int nt) {
            const int j0 = (tid * total_tiles) / nt;
            const int j1 = ((tid + 1) * total_tiles) / nt;
            for (int ji = j0; ji < j1; ++ji) {
                const int t    = ji / n_tiles_per_tok;
                const int tile = ji - t * n_tiles_per_tok;
                const int h0   = tile * tile_h;
                const int h1   = std::min(H, h0 + tile_h);
                const float* nrm = sc.normed.data() + static_cast<size_t>(t) * static_cast<size_t>(HC);
                const float* upv = sc.up.data()     + static_cast<size_t>(t) * static_cast<size_t>(HC);
                float* dst       = out_x_BxH        + static_cast<size_t>(t) * static_cast<size_t>(H);
                hc_mix_collapse_range(nrm, upv, dst, H, hc_count, h0, h1, inv_hc);
                if (fuse_out_xq) {
                    out_xq[t].prepare_block_range(h0 >> 5, h1 >> 5);
                }
            }
        });
    } else {
        for (int t = 0; t < B; ++t) {
            const float* nrm = sc.normed.data() + static_cast<size_t>(t) * static_cast<size_t>(HC);
            const float* upv = sc.up.data()     + static_cast<size_t>(t) * static_cast<size_t>(HC);
            float* dst       = out_x_BxH        + static_cast<size_t>(t) * static_cast<size_t>(H);
            hc_mix_collapse_range(nrm, upv, dst, H, hc_count, 0, H, inv_hc);
            if (fuse_out_xq) {
                out_xq[t].prepare_block_range(0, H >> 5);
            }
        }
    }
    if (out_xq && !fuse_out_xq) {
        for (int t = 0; t < B; ++t) {
            out_xq[t].prepare(out_x_BxH + static_cast<size_t>(t) * static_cast<size_t>(H), H);
            if (out_xq_ptrs) out_xq_ptrs[t] = &out_xq[t];
        }
    }
}

// Exact `hc_post`:
//   hyper[t, c, h] += (2.0 * sigmoid(inj[t, c] / hc_count)) * sub[t, h]
static inline void qwen4_hc_post_batch(
    CpuPool& pool,
    const float* sub_BxH,
    const float* inj_BxHC_cnt,
    float* hyper_BxHC,
    int B,
    int H,
    int hc_count) {
    if (B <= 0 || H <= 0 || hc_count <= 0) return;
    const int HC       = hc_count * H;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    const int total_sc = B * hc_count;

    if (pool.n_threads > 1 && (B >= 2 || HC >= 8192)) {
        pool.run([&](int tid, int nt) {
            const int i0 = (tid * total_sc) / nt;
            const int i1 = ((tid + 1) * total_sc) / nt;
            for (int idx = i0; idx < i1; ++idx) {
                const int t = idx / hc_count;
                const int c = idx - t * hc_count;
                const float* st  = sub_BxH      + static_cast<size_t>(t) * static_cast<size_t>(H);
                const float* inj = inj_BxHC_cnt + static_cast<size_t>(t) * static_cast<size_t>(hc_count);
                float* ht        = hyper_BxHC   + static_cast<size_t>(t) * static_cast<size_t>(HC)
                                                + static_cast<size_t>(c) * static_cast<size_t>(H);
                const float w = 2.0f / (1.0f + fast_exp_clamped_f32(-(inj[c] * inv_hc)));
                vec_add_inplace(ht, st, H, w);
            }
        });
    } else {
        for (int t = 0; t < B; ++t) {
            const float* st  = sub_BxH      + static_cast<size_t>(t) * static_cast<size_t>(H);
            const float* inj = inj_BxHC_cnt + static_cast<size_t>(t) * static_cast<size_t>(hc_count);
            float* ht        = hyper_BxHC   + static_cast<size_t>(t) * static_cast<size_t>(HC);
            for (int c = 0; c < hc_count; ++c) {
                const float w = 2.0f / (1.0f + fast_exp_clamped_f32(-(inj[c] * inv_hc)));
                vec_add_inplace(ht + static_cast<size_t>(c) * static_cast<size_t>(H), st, H, w);
            }
        }
    }
}

// ============================================================================
// 2. Qwen4 `blk.1` Engram Per-Layer Embedding (PLE) — Zero-RAM pread_exact!
// ============================================================================
struct Qwen4PleState {
    std::vector<int>   prev_ctx;   // [ngram_size - 1]
    std::vector<float> conv_state; // [short_conv_state_len * hc_hidden_size]
    int                conv_pos = 0;

    bool empty() const { return prev_ctx.empty() && conv_state.empty(); }
};

struct CpuQwen4PleLayer {
    bool enabled = false;
    int  layer_idx = 1;
    int  hidden_size = 2048;
    int  hc_count = 4;
    int  hc_hidden_size = 8192;
    int  ngram_size = 3;
    int  heads_per_ngram = 8;
    int  ngram_heads = 16;
    int  head_dim_per_ngram = 128;
    int  ple_embed_dim = 2048;
    int  conv_kernel_size = 4;
    int  conv_dilation = 3;
    int  short_conv_state_len = 9;
    int  eos_token_id = 248044;
    float rms_eps = 1e-6f;

    std::vector<uint64_t> layer_multipliers_u64;
    std::vector<uint64_t> head_offsets_u64;
    std::vector<uint64_t> head_vocab_sizes_u64;

    // Shard 2 zero-RAM pread_exact handle (never mmap'd into hot RAM!)
    int      engram_fd          = -1;
    uint64_t engram_file_offset = 0;
    uint32_t engram_ggml_type   = 0;
    size_t   engram_row_bytes   = 0;
    int64_t  engram_total_rows  = 0;

    // Trunk Shard 1 weights (zero-copy MatrixViews + decoded F32 norms/conv1d)
    MatrixView         w_key;      // [hc_hidden_size, ple_embed_dim]
    MatrixView         w_val;      // [hidden_size, ple_embed_dim]
    std::vector<float> norm_key;   // [hc_hidden_size] direct F32
    std::vector<float> norm_query; // [hc_hidden_size] direct F32
    std::vector<float> norm_conv;  // [hc_hidden_size] direct F32
    std::vector<float> conv1d_w;   // [hc_hidden_size * conv_kernel_size] F32

    // Reusable scratch (zero steady-state heap churn)
    AlignedFloatVec           emb_batch;
    AlignedFloatVec           key_batch;
    AlignedFloatVec           val_batch;
    std::vector<ActQ8>        xq_emb;
    std::vector<const ActQ8*> xq_ptrs;
    std::vector<float*>       pk_ptrs;
    std::vector<float*>       pv_ptrs;
    std::vector<uint8_t>      row_raw_buf;
    std::vector<float>        query_buf;
    std::vector<float>        gated_buf;
    std::vector<float>        gated_norm_buf;
    std::vector<std::vector<int>> batch_prev_ctx_buf;
    std::vector<uint64_t>     batch_rows_u64;

    void clear() {
        enabled = false;
        engram_fd = -1;
        engram_file_offset = 0;
        engram_row_bytes = 0;
        engram_total_rows = 0;
        w_key = MatrixView{};
        w_val = MatrixView{};
        norm_key.clear();
        norm_query.clear();
        norm_conv.clear();
        conv1d_w.clear();
        layer_multipliers_u64.clear();
        head_offsets_u64.clear();
        head_vocab_sizes_u64.clear();
    }

    // Encapsulated Qwen4 Engram PLE initializer (IoC: caller injects fd, offsets, MatrixViews & decoded F32 norms)
    bool init_engram(int ple_layer_idx,
                     int h_size,
                     int hc_cnt,
                     int ngram_sz,
                     int heads_per_ng,
                     int head_dim_ng,
                     int conv_k,
                     int eos_tok,
                     float eps,
                     const std::vector<uint64_t>& mult_in,
                     const std::vector<uint64_t>& off_in,
                     const std::vector<uint64_t>& vsz_in,
                     int fd,
                     uint64_t file_off,
                     uint32_t ggml_t,
                     int64_t total_rows,
                     const MatrixView& key_w,
                     const MatrixView& val_w,
                     std::vector<float> nk,
                     std::vector<float> nq,
                     std::vector<float> nc,
                     std::vector<float> c1d) {
        clear();
        layer_idx          = ple_layer_idx;
        hidden_size        = h_size;
        hc_count           = hc_cnt;
        hc_hidden_size     = h_size * hc_cnt;
        ngram_size         = std::max(2, ngram_sz);
        heads_per_ngram    = std::max(1, heads_per_ng);
        ngram_heads        = (ngram_size - 1) * heads_per_ngram;
        head_dim_per_ngram = std::max(1, head_dim_ng);
        ple_embed_dim      = ngram_heads * head_dim_per_ngram;
        conv_kernel_size   = std::max(1, conv_k);
        conv_dilation      = ngram_size;
        short_conv_state_len = std::max(0, (conv_kernel_size - 1) * conv_dilation);
        eos_token_id       = eos_tok;
        rms_eps            = eps;

        // Canonical Qwen4-35B-A3B primes fallback when omitted from synthetic/minimal GGUFs
        static const uint64_t kDefMult[3] = {
            23703573157769ULL, 20109073645365ULL, 8052911324071ULL
        };
        static const uint64_t kDefOff[16] = {
            0ULL, 10000019ULL, 20000098ULL, 30000201ULL,
            40000322ULL, 50000461ULL, 60000602ULL, 70000771ULL,
            80000960ULL, 90001183ULL, 100001412ULL, 110001659ULL,
            120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
        };
        static const uint64_t kDefVsz[16] = {
            10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
            10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
            10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
            10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
        };
        if (static_cast<int>(mult_in.size()) >= ngram_size) {
            layer_multipliers_u64.assign(mult_in.begin(), mult_in.begin() + ngram_size);
        } else if (ngram_size <= 3) {
            layer_multipliers_u64.assign(kDefMult, kDefMult + ngram_size);
        }
        if (static_cast<int>(off_in.size()) >= ngram_heads &&
            static_cast<int>(vsz_in.size()) >= ngram_heads) {
            head_offsets_u64.assign(off_in.begin(), off_in.begin() + ngram_heads);
            head_vocab_sizes_u64.assign(vsz_in.begin(), vsz_in.begin() + ngram_heads);
        } else if (ngram_heads <= 16) {
            head_offsets_u64.assign(kDefOff, kDefOff + ngram_heads);
            head_vocab_sizes_u64.assign(kDefVsz, kDefVsz + ngram_heads);
        }

        engram_fd          = fd;
        engram_file_offset = file_off;
        engram_ggml_type   = ggml_t;
        engram_row_bytes   = quant_row_bytes(ggml_t, head_dim_per_ngram);
        engram_total_rows  = total_rows;
        w_key              = key_w;
        w_val              = val_w;
        norm_key           = std::move(nk);
        norm_query         = std::move(nq);
        norm_conv          = std::move(nc);
        conv1d_w           = std::move(c1d);

        const size_t hc_u = static_cast<size_t>(hc_hidden_size);
        const bool ok = w_key.valid() && w_val.valid() &&
                        engram_fd >= 0 && engram_row_bytes > 0 &&
                        static_cast<int>(layer_multipliers_u64.size()) >= ngram_size &&
                        static_cast<int>(head_offsets_u64.size()) >= ngram_heads &&
                        static_cast<int>(head_vocab_sizes_u64.size()) >= ngram_heads &&
                        norm_key.size() >= hc_u && norm_query.size() >= hc_u && norm_conv.size() >= hc_u &&
                        conv1d_w.size() >= hc_u * static_cast<size_t>(conv_kernel_size);
        if (!ok) {
            clear();
            return false;
        }
        enabled = true;
        return true;
    }

    Qwen4PleState make_fresh_state() const {
        Qwen4PleState st;
        if (!enabled) return st;
        const int ctx_len = std::max(0, ngram_size - 1);
        st.prev_ctx.assign(static_cast<size_t>(ctx_len), eos_token_id);
        st.conv_state.assign(
            static_cast<size_t>(short_conv_state_len) * static_cast<size_t>(hc_hidden_size), 0.0f);
        st.conv_pos = 0;
        return st;
    }

    void reset_state(Qwen4PleState& st) const {
        if (!enabled) { st = Qwen4PleState{}; return; }
        const int ctx_len = std::max(0, ngram_size - 1);
        st.prev_ctx.assign(static_cast<size_t>(ctx_len), eos_token_id);
        st.conv_state.assign(
            static_cast<size_t>(short_conv_state_len) * static_cast<size_t>(hc_hidden_size), 0.0f);
        st.conv_pos = 0;
    }

    void compute_engram_rows_step(int token_id, uint64_t* out_rows, Qwen4PleState& st) const {
        const int ctx_len = std::max(0, ngram_size - 1);
        if (static_cast<int>(st.prev_ctx.size()) != ctx_len) {
            st.prev_ctx.assign(static_cast<size_t>(ctx_len), eos_token_id);
        }

        // Exact `_shift_right_ignore_eos` + 64-bit XOR-mul 2/3-gram prime hash
        int64_t shifted[16];
        const int ns = std::min(ngram_size, 16);
        shifted[0] = static_cast<int64_t>(token_id);
        bool hit_eos = false;
        for (int s = 1; s < ns; ++s) {
            int64_t tok = static_cast<int64_t>(st.prev_ctx[static_cast<size_t>(ctx_len - s)]);
            if (tok < 0 || tok == static_cast<int64_t>(eos_token_id)) hit_eos = true;
            shifted[s] = hit_eos ? static_cast<int64_t>(eos_token_id) : tok;
        }

        uint64_t mixed_u = static_cast<uint64_t>(shifted[0]) * layer_multipliers_u64[0];
        for (int ngram = 2; ngram <= ns; ++ngram) {
            mixed_u ^= static_cast<uint64_t>(shifted[ngram - 1]) * layer_multipliers_u64[static_cast<size_t>(ngram - 1)];
            const int start_idx = (ngram - 2) * heads_per_ngram;
            for (int h = 0; h < heads_per_ngram; ++h) {
                const size_t idx = static_cast<size_t>(start_idx + h);
                out_rows[idx] = (mixed_u % head_vocab_sizes_u64[idx]) + head_offsets_u64[idx];
            }
        }

        // Advance streaming token history ring buffer
        if (ctx_len > 0) {
            for (int i = 0; i + 1 < ctx_len; ++i) {
                st.prev_ctx[static_cast<size_t>(i)] = st.prev_ctx[static_cast<size_t>(i + 1)];
            }
            st.prev_ctx[static_cast<size_t>(ctx_len - 1)] = token_id;
        }
    }

    inline void read_and_dequant_engram_row(uint64_t row, uint8_t* raw_buf, float* dst) const {
        if (engram_fd >= 0 && static_cast<int64_t>(row) < engram_total_rows &&
            orochi::os_io::pread_exact(engram_fd, raw_buf, engram_row_bytes,
                                       engram_file_offset + row * static_cast<uint64_t>(engram_row_bytes))) {
            dequant_row_any(raw_buf, engram_ggml_type, head_dim_per_ngram, dst);
        } else {
            std::memset(dst, 0, static_cast<size_t>(head_dim_per_ngram) * sizeof(float));
        }
    }

    void lookup_engram_embedding_step(int token_id, float* out_emb, Qwen4PleState& st) {
        uint64_t rows_stk[64];
        std::vector<uint64_t> rows_dyn;
        uint64_t* rows = rows_stk;
        if (ngram_heads > 64) { rows_dyn.resize(static_cast<size_t>(ngram_heads)); rows = rows_dyn.data(); }
        compute_engram_rows_step(token_id, rows, st);
        if (row_raw_buf.size() < engram_row_bytes) row_raw_buf.resize(engram_row_bytes);
        for (int h = 0; h < ngram_heads; ++h) {
            float* dst = out_emb + static_cast<size_t>(h) * static_cast<size_t>(head_dim_per_ngram);
            read_and_dequant_engram_row(rows[h], row_raw_buf.data(), dst);
        }
    }

    void parallel_fetch_and_quantize_engram(CpuPool& pool, int N_toks) {
        const bool hd_blk32 = ((head_dim_per_ngram & 31) == 0);
        const int  b_per_h  = head_dim_per_ngram >> 5;
        for (int t = 0; t < N_toks; ++t) {
            float* et = emb_batch.data() + static_cast<size_t>(t) * static_cast<size_t>(ple_embed_dim);
            if (hd_blk32) xq_emb[static_cast<size_t>(t)].init_storage(et, ple_embed_dim);
            xq_ptrs[static_cast<size_t>(t)] = &xq_emb[static_cast<size_t>(t)];
            pk_ptrs[static_cast<size_t>(t)] = key_batch.data() + static_cast<size_t>(t) * static_cast<size_t>(hc_hidden_size);
            pv_ptrs[static_cast<size_t>(t)] = val_batch.data() + static_cast<size_t>(t) * static_cast<size_t>(hidden_size);
        }
        const int total_reads = N_toks * ngram_heads;
        if (pool.n_threads > 1 && N_toks >= 4 && total_reads >= 8) {
            pool.run([&](int tid, int nt) {
                uint8_t raw_stk[512];
                std::vector<uint8_t> raw_dyn;
                uint8_t* raw_buf = raw_stk;
                if (engram_row_bytes > sizeof(raw_stk)) {
                    raw_dyn.resize(engram_row_bytes);
                    raw_buf = raw_dyn.data();
                }
                const int i0 = (tid * total_reads) / nt;
                const int i1 = ((tid + 1) * total_reads) / nt;
                for (int idx = i0; idx < i1; ++idx) {
                    const int t = idx / ngram_heads;
                    const int h = idx - t * ngram_heads;
                    float* dst = emb_batch.data() + static_cast<size_t>(t) * static_cast<size_t>(ple_embed_dim)
                                                  + static_cast<size_t>(h) * static_cast<size_t>(head_dim_per_ngram);
                    read_and_dequant_engram_row(batch_rows_u64[static_cast<size_t>(idx)], raw_buf, dst);
                    if (hd_blk32) {
                        xq_emb[static_cast<size_t>(t)].prepare_block_range(h * b_per_h, (h + 1) * b_per_h);
                    }
                }
            });
            if (!hd_blk32) {
                for (int t = 0; t < N_toks; ++t) {
                    xq_emb[static_cast<size_t>(t)].prepare(
                        emb_batch.data() + static_cast<size_t>(t) * static_cast<size_t>(ple_embed_dim), ple_embed_dim);
                }
            }
        } else {
            if (row_raw_buf.size() < engram_row_bytes) row_raw_buf.resize(engram_row_bytes);
            for (int t = 0; t < N_toks; ++t) {
                float* et = emb_batch.data() + static_cast<size_t>(t) * static_cast<size_t>(ple_embed_dim);
                for (int h = 0; h < ngram_heads; ++h) {
                    const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(ngram_heads) + static_cast<size_t>(h);
                    read_and_dequant_engram_row(batch_rows_u64[idx], row_raw_buf.data(),
                                                et + static_cast<size_t>(h) * static_cast<size_t>(head_dim_per_ngram));
                }
                xq_emb[static_cast<size_t>(t)].prepare(et, ple_embed_dim);
            }
        }
    }

    void apply_post_proj_step(float* key_vec, const float* val_vec, float* hyper_vec, Qwen4PleState& st) {
        const size_t C = static_cast<size_t>(hc_hidden_size);
        if (query_buf.size() < C)      query_buf.resize(C);
        if (gated_buf.size() < C)      gated_buf.resize(C);
        if (gated_norm_buf.size() < C) gated_norm_buf.resize(C);
        if (st.conv_state.size() != static_cast<size_t>(short_conv_state_len) * C) {
            st.conv_state.assign(static_cast<size_t>(short_conv_state_len) * C, 0.0f);
            st.conv_pos = 0;
        }

        // 1. Grouped RMSNorm per stream (direct weights, NO +1!)
        for (int c = 0; c < hc_count; ++c) {
            const size_t off = static_cast<size_t>(c) * static_cast<size_t>(hidden_size);
            rmsnorm_f32(key_vec + off,   norm_key.data() + off,   hidden_size, rms_eps, key_vec + off);
            rmsnorm_f32(hyper_vec + off, norm_query.data() + off, hidden_size, rms_eps, query_buf.data() + off);
        }

        // 2. Per-stream dot gate -> signed_sqrt -> sigmoid -> broadcast multiply with value
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(hidden_size));
        for (int c = 0; c < hc_count; ++c) {
            const size_t base = static_cast<size_t>(c) * static_cast<size_t>(hidden_size);
            double dot = 0.0;
            for (int j = 0; j < hidden_size; ++j) {
                dot += static_cast<double>(key_vec[base + static_cast<size_t>(j)]) *
                       static_cast<double>(query_buf[base + static_cast<size_t>(j)]);
            }
            const float g = static_cast<float>(dot) * inv_sqrt_d;
            const float sign_g = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            const float g_ssqrt = std::sqrt(std::max(std::fabs(g), 1e-6f)) * sign_g;
            const float sig_g = 1.0f / (1.0f + std::exp(-g_ssqrt));
            for (int j = 0; j < hidden_size; ++j) {
                gated_buf[base + static_cast<size_t>(j)] = sig_g * val_vec[static_cast<size_t>(j)];
            }
        }

        // 3. Grouped RMSNorm(gated_value)
        for (int c = 0; c < hc_count; ++c) {
            const size_t off = static_cast<size_t>(c) * static_cast<size_t>(hidden_size);
            rmsnorm_f32(gated_buf.data() + off, norm_conv.data() + off, hidden_size, rms_eps, gated_norm_buf.data() + off);
        }

        // 4. Dilated depthwise causal Conv1D (K=4, D=3) + SiLU + double residual add
        const int K = conv_kernel_size;
        const int D = conv_dilation;
        const int S = short_conv_state_len;
        if (S <= 0) {
            for (size_t i = 0; i < C; ++i) {
                const float acc = conv1d_w[i] * gated_norm_buf[i];
                hyper_vec[i] += gated_buf[i] + act_silu(acc);
            }
            return;
        }

        const float* tap_ptrs[16];
        const int kk = std::min(K, 16);
        for (int k = 0; k < kk - 1; ++k) {
            const int slot = (st.conv_pos + k * D) % S;
            tap_ptrs[k] = st.conv_state.data() + static_cast<size_t>(slot) * C;
        }
        tap_ptrs[kk - 1] = gated_norm_buf.data();

        for (size_t i = 0; i < C; ++i) {
            const float* w = conv1d_w.data() + i * static_cast<size_t>(K);
            float acc = 0.0f;
            for (int k = 0; k < kk; ++k) acc += w[k] * tap_ptrs[k][i];
            hyper_vec[i] += gated_buf[i] + act_silu(acc);
        }

        float* dst_slot = st.conv_state.data() + static_cast<size_t>(st.conv_pos) * C;
        std::memcpy(dst_slot, gated_norm_buf.data(), C * sizeof(float));
        st.conv_pos = (st.conv_pos + 1) % S;
    }

    // Single-slot batched PLE forward (reads ple_key & ple_value ONCE across all B tokens!)
    void forward_batch(CpuPool& pool,
                       const int32_t* token_ids,
                       int B,
                       float* hyper_BxHC,
                       Qwen4PleState& state,
                       Qwen4PleState* out_step_states = nullptr) {
        if (!enabled || B <= 0 || !token_ids || !hyper_BxHC) return;

        emb_batch.resize(static_cast<size_t>(B) * static_cast<size_t>(ple_embed_dim));
        key_batch.resize(static_cast<size_t>(B) * static_cast<size_t>(hc_hidden_size));
        val_batch.resize(static_cast<size_t>(B) * static_cast<size_t>(hidden_size));
        if (static_cast<int>(xq_emb.size()) < B) xq_emb.resize(static_cast<size_t>(B));
        xq_ptrs.resize(static_cast<size_t>(B));
        pk_ptrs.resize(static_cast<size_t>(B));
        pv_ptrs.resize(static_cast<size_t>(B));
        if (out_step_states && static_cast<int>(batch_prev_ctx_buf.size()) < B) {
            batch_prev_ctx_buf.resize(static_cast<size_t>(B));
        }

        batch_rows_u64.resize(static_cast<size_t>(B) * static_cast<size_t>(ngram_heads));
        for (int t = 0; t < B; ++t) {
            compute_engram_rows_step(token_ids[t],
                                     batch_rows_u64.data() + static_cast<size_t>(t) * static_cast<size_t>(ngram_heads),
                                     state);
            if (out_step_states) batch_prev_ctx_buf[static_cast<size_t>(t)] = state.prev_ctx;
        }
        parallel_fetch_and_quantize_engram(pool, B);

        MultiGemmJob jobs[2] = { { &w_key, pk_ptrs.data() }, { &w_val, pv_ptrs.data() } };
        cpu_gemm_batch_multi(pool, jobs, 2, xq_ptrs.data(), B);

        for (int t = 0; t < B; ++t) {
            apply_post_proj_step(pk_ptrs[t], pv_ptrs[t],
                                 hyper_BxHC + static_cast<size_t>(t) * static_cast<size_t>(hc_hidden_size),
                                 state);
            if (out_step_states) {
                out_step_states[t].prev_ctx   = batch_prev_ctx_buf[static_cast<size_t>(t)];
                out_step_states[t].conv_state = state.conv_state;
                out_step_states[t].conv_pos   = state.conv_pos;
            }
        }
    }

    // Multi-slot fused PLE forward: independent per-slot Engram lookup & Conv1D,
    // ONE shared `ple_key`/`ple_value` GEMM across all N packed tokens from B slots!
    void forward_multi_slot_batch(CpuPool& pool,
                                  const int32_t* flat_token_ids,
                                  int B_slots,
                                  const int* slot_off,
                                  const int* slot_len,
                                  int N_total,
                                  float* hyper_NxHC,
                                  Qwen4PleState* const* slot_states,
                                  Qwen4PleState* out_flat_step_states = nullptr) {
        if (!enabled || B_slots <= 0 || N_total <= 0 || !flat_token_ids || !hyper_NxHC) return;

        emb_batch.resize(static_cast<size_t>(N_total) * static_cast<size_t>(ple_embed_dim));
        key_batch.resize(static_cast<size_t>(N_total) * static_cast<size_t>(hc_hidden_size));
        val_batch.resize(static_cast<size_t>(N_total) * static_cast<size_t>(hidden_size));
        if (static_cast<int>(xq_emb.size()) < N_total) xq_emb.resize(static_cast<size_t>(N_total));
        xq_ptrs.resize(static_cast<size_t>(N_total));
        pk_ptrs.resize(static_cast<size_t>(N_total));
        pv_ptrs.resize(static_cast<size_t>(N_total));
        if (out_flat_step_states && static_cast<int>(batch_prev_ctx_buf.size()) < N_total) {
            batch_prev_ctx_buf.resize(static_cast<size_t>(N_total));
        }

        batch_rows_u64.resize(static_cast<size_t>(N_total) * static_cast<size_t>(ngram_heads));
        for (int b = 0; b < B_slots; ++b) {
            const int off = slot_off[b];
            const int m   = slot_len[b];
            Qwen4PleState& st = *slot_states[b];
            for (int j = 0; j < m; ++j) {
                const int t = off + j;
                compute_engram_rows_step(flat_token_ids[t],
                                         batch_rows_u64.data() + static_cast<size_t>(t) * static_cast<size_t>(ngram_heads),
                                         st);
                if (out_flat_step_states) batch_prev_ctx_buf[static_cast<size_t>(t)] = st.prev_ctx;
            }
        }
        parallel_fetch_and_quantize_engram(pool, N_total);

        MultiGemmJob jobs[2] = { { &w_key, pk_ptrs.data() }, { &w_val, pv_ptrs.data() } };
        cpu_gemm_batch_multi(pool, jobs, 2, xq_ptrs.data(), N_total);

        for (int b = 0; b < B_slots; ++b) {
            const int off = slot_off[b];
            const int m   = slot_len[b];
            Qwen4PleState& st = *slot_states[b];
            for (int j = 0; j < m; ++j) {
                const int t = off + j;
                apply_post_proj_step(pk_ptrs[t], pv_ptrs[t],
                                     hyper_NxHC + static_cast<size_t>(t) * static_cast<size_t>(hc_hidden_size),
                                     st);
                if (out_flat_step_states) {
                    out_flat_step_states[t].prev_ctx   = batch_prev_ctx_buf[static_cast<size_t>(t)];
                    out_flat_step_states[t].conv_state = st.conv_state;
                    out_flat_step_states[t].conv_pos   = st.conv_pos;
                }
            }
        }
    }
};

// ============================================================================
// 3. 1M-Context QSA Sparse Block Indexer (Mean-Pool-4 + RMSNorm + Partial RoPE + SIMD FP16 Top-K)
// ============================================================================
struct Qwen4QsaCheckpoint {
    std::vector<float> tail_k;
    int                tail_count          = 0;
    int                tail_start_pos      = 0;
    int                num_complete_groups = 0;
};

struct Qwen4QsaState {
    std::vector<float>    tail_k;
    int                   tail_count          = 0;
    int                   tail_start_pos      = 0;
    std::vector<uint16_t> compressed_k_fp16;  // Lazily grown FP16 [num_complete_groups * head_dim] (0 B at init; ~64 MiB at 1M tok)
    int                   num_complete_groups = 0;

    void init(int compress_ratio, int head_dim) {
        tail_k.assign(static_cast<size_t>(std::max(1, compress_ratio)) * static_cast<size_t>(std::max(1, head_dim)), 0.0f);
        tail_count          = 0;
        tail_start_pos      = 0;
        std::vector<uint16_t>().swap(compressed_k_fp16);
        num_complete_groups = 0;
    }

    void reset() {
        std::fill(tail_k.begin(), tail_k.end(), 0.0f);
        tail_count          = 0;
        tail_start_pos      = 0;
        std::vector<uint16_t>().swap(compressed_k_fp16);
        num_complete_groups = 0;
    }

    size_t memory_bytes() const {
        return compressed_k_fp16.capacity() * sizeof(uint16_t) + tail_k.capacity() * sizeof(float);
    }

    Qwen4QsaCheckpoint checkpoint() const {
        Qwen4QsaCheckpoint cp;
        cp.tail_k              = tail_k;
        cp.tail_count          = tail_count;
        cp.tail_start_pos      = tail_start_pos;
        cp.num_complete_groups = num_complete_groups;
        return cp;
    }

    // O(1) bit-exact rollback (truncates FP16 compressed key vector without reallocating!)
    void rollback_to(const Qwen4QsaCheckpoint& cp, int head_dim) {
        tail_k              = cp.tail_k;
        tail_count          = cp.tail_count;
        tail_start_pos      = cp.tail_start_pos;
        num_complete_groups = cp.num_complete_groups;
        compressed_k_fp16.resize(static_cast<size_t>(num_complete_groups) * static_cast<size_t>(head_dim));
    }
};

struct CpuQsaIndexerLayer {
    static constexpr int DEFAULT_LOCAL_TAIL_TOKENS = 128;

    bool               enabled           = false;
    int                n_heads           = 4;
    int                head_dim          = 128;
    int                compress_ratio    = 4;
    int                budget            = 2048;
    int                rotary_dim        = 64;
    int                local_tail_tokens = DEFAULT_LOCAL_TAIL_TOKENS;
    MatrixView         w_q;    // [n_heads * head_dim, H]
    MatrixView         w_k;    // [head_dim, H]
    std::vector<float> q_norm; // [head_dim] direct weight
    std::vector<float> k_norm; // [head_dim] direct weight

    // Reusable scratch (zero steady-state heap churn)
    AlignedFloatVec                    k_batch;
    AlignedFloatVec                    q_batch;
    std::vector<float*>                pk_ptrs;
    std::vector<float*>                pq_ptrs;
    std::vector<const ActQ8*>          active_xq_ptrs;
    std::vector<int>                   active_orig_idx;
    std::vector<int>                   active_pos;
    std::vector<int>                   active_causal_g;
    std::vector<int>                   tmp_pos_list;
    std::vector<float>                 k_tmp;
    std::vector<std::pair<float, int>> score_pairs;

    static inline void apply_partial_rope(float* x, int pos, const std::vector<float>& inv_freq, int rdim) {
        const int half = std::min(rdim / 2, static_cast<int>(inv_freq.size()));
        const float fpos = static_cast<float>(pos);
        for (int d = 0; d < half; ++d) {
            const float ang = fpos * inv_freq[static_cast<size_t>(d)];
            const float cs  = std::cos(ang);
            const float sn  = std::sin(ang);
            const float x0  = x[d];
            const float x1  = x[d + half];
            x[d]        = x0 * cs - x1 * sn;
            x[d + half] = x1 * cs + x0 * sn;
        }
    }

    // Advances FP16 compressed key blocks for tokens [pos0 .. pos0 + B - 1]
    // (mean-pool-4 BEFORE RMSNorm + partial RoPE at tail_start_pos, then SIMD F32->FP16!).
    void step_batch(CpuPool& pool,
                    const ActQ8* const* xq_ptrs,
                    int pos0,
                    int B,
                    const std::vector<float>& rope_inv_freq,
                    float rms_eps,
                    Qwen4QsaState& st,
                    Qwen4QsaCheckpoint* out_ckpts = nullptr) {
        if (!enabled || B <= 0 || !w_k.valid()) return;
        const int cr = std::max(1, compress_ratio);
        const int hd = head_dim;
        if (static_cast<int>(st.tail_k.size()) != cr * hd) {
            st.init(cr, hd);
        }

        k_batch.resize(static_cast<size_t>(B) * static_cast<size_t>(hd));
        pk_ptrs.resize(static_cast<size_t>(B));
        for (int t = 0; t < B; ++t) {
            pk_ptrs[static_cast<size_t>(t)] = k_batch.data() + static_cast<size_t>(t) * static_cast<size_t>(hd);
        }
        cpu_gemm_batch(pool, w_k, xq_ptrs, B, pk_ptrs.data(), false, 1.0f);

        if (static_cast<int>(k_tmp.size()) < hd) k_tmp.resize(static_cast<size_t>(hd));
        const float inv_cr = 1.0f / static_cast<float>(cr);

        // Pre-reserve new complete groups to avoid repeated reallocs during long prefills
        const int new_groups = (st.tail_count + B) / cr;
        if (new_groups > 0) {
            const size_t need = static_cast<size_t>(st.num_complete_groups + new_groups) * static_cast<size_t>(hd);
            if (st.compressed_k_fp16.capacity() < need) {
                st.compressed_k_fp16.reserve(need);
            }
        }

        for (int t = 0; t < B; ++t) {
            const int pos = pos0 + t;
            if (st.tail_count == 0) st.tail_start_pos = pos;
            float* dst = st.tail_k.data() + static_cast<size_t>(st.tail_count) * static_cast<size_t>(hd);
            std::memcpy(dst, pk_ptrs[static_cast<size_t>(t)], static_cast<size_t>(hd) * sizeof(float));
            ++st.tail_count;

            if (st.tail_count == cr) {
                for (int d = 0; d < hd; ++d) {
                    float acc = 0.0f;
                    for (int j = 0; j < cr; ++j) acc += st.tail_k[static_cast<size_t>(j) * static_cast<size_t>(hd) + static_cast<size_t>(d)];
                    k_tmp[static_cast<size_t>(d)] = acc * inv_cr;
                }
                if (static_cast<int>(k_norm.size()) >= hd) {
                    rmsnorm_f32(k_tmp.data(), k_norm.data(), hd, rms_eps, k_tmp.data());
                }
                apply_partial_rope(k_tmp.data(), st.tail_start_pos, rope_inv_freq, rotary_dim);
                const size_t old_sz = st.compressed_k_fp16.size();
                st.compressed_k_fp16.resize(old_sz + static_cast<size_t>(hd));
                kv_f32_to_fp16_vec(k_tmp.data(), hd, st.compressed_k_fp16.data() + old_sz);
                ++st.num_complete_groups;
                st.tail_count = 0;
            }
            if (out_ckpts) out_ckpts[t] = st.checkpoint();
        }
    }

    // Batched 1M-Context QSA Top-K Token Selection for B tokens at arbitrary positions `pos_list[0..B-1]`.
    // Exact Qwen4 QSA semantics:
    //   - For any token with `pos < budget` (or causal complete groups <= budget/cr):
    //       `out_indices_per_tok[t]` is cleared -> caller uses 100% exact dense causal attention!
    //   - For `pos >= budget`:
    //       Runs ONE batched `w_q` GEMM across all sparse tokens in the batch,
    //       scores all causal complete groups `0..G-1` via parallel SIMD FP16 `kv_fp16_dot_multi`
    //       with `sum_h ReLU(dot(q_h, k_g))` (parallelized across `pool.run` when G >= 2048),
    //       selects top `keep_g = budget / compress_ratio` groups (O(G) `nth_element`),
    //       ALWAYS includes local recent tail (`>= local_tail_tokens` = 128 tokens up to `pos`
    //       + current incomplete tail group), deduplicates & sorts ascending!
    // Returns number of tokens in [0..B-1] for which a sparse index list was produced.
    int select_topk_tokens_batch(CpuPool& pool,
                                 const ActQ8* const* xq_ptrs,
                                 const int* pos_list,
                                 int B,
                                 const std::vector<float>& rope_inv_freq,
                                 float rms_eps,
                                 const Qwen4QsaState& st,
                                 std::vector<int32_t>* out_indices_per_tok) {
        if (!out_indices_per_tok || B <= 0) return 0;
        if (!enabled || !w_q.valid() || !xq_ptrs || !pos_list) {
            for (int t = 0; t < B; ++t) out_indices_per_tok[t].clear();
            return 0;
        }

        const int cr           = std::max(1, compress_ratio);
        const int hd           = head_dim;
        const int nh           = std::max(1, n_heads);
        const int group_budget = std::max(1, budget / cr);
        const int tail_win     = std::max(cr, local_tail_tokens);

        active_xq_ptrs.clear();
        active_orig_idx.clear();
        active_pos.clear();
        active_causal_g.clear();

        for (int t = 0; t < B; ++t) {
            out_indices_per_tok[t].clear();
            const int pos = pos_list[t];
            if (pos < budget) continue; // Exact dense causal attention for pos < budget!
            const int causal_g = std::min(st.num_complete_groups, (pos + 1) / cr);
            if (causal_g <= group_budget) continue; // All complete groups fit within budget -> exact dense causal!
            active_xq_ptrs.push_back(xq_ptrs[t]);
            active_orig_idx.push_back(t);
            active_pos.push_back(pos);
            active_causal_g.push_back(causal_g);
        }

        const int n_active = static_cast<int>(active_orig_idx.size());
        if (n_active == 0) return 0;

        // 1. ONE batched `w_q` GEMM across all sparse tokens in this batch
        const int q_dim = nh * hd;
        q_batch.resize(static_cast<size_t>(n_active) * static_cast<size_t>(q_dim));
        pq_ptrs.resize(static_cast<size_t>(n_active));
        for (int a = 0; a < n_active; ++a) {
            pq_ptrs[static_cast<size_t>(a)] = q_batch.data() + static_cast<size_t>(a) * static_cast<size_t>(q_dim);
        }
        cpu_gemm_batch(pool, w_q, active_xq_ptrs.data(), n_active, pq_ptrs.data(), false, 1.0f);

        // 2. Per-head RMSNorm + partial RoPE at each active token's exact `pos`
        const int total_qh = n_active * nh;
        auto norm_rope_qh = [&](int idx) {
            const int a   = idx / nh;
            const int h   = idx - a * nh;
            float*    qh  = pq_ptrs[static_cast<size_t>(a)] + static_cast<size_t>(h) * static_cast<size_t>(hd);
            if (static_cast<int>(q_norm.size()) >= hd) {
                rmsnorm_f32(qh, q_norm.data(), hd, rms_eps, qh);
            }
            apply_partial_rope(qh, active_pos[static_cast<size_t>(a)], rope_inv_freq, rotary_dim);
        };
        if (pool.n_threads > 1 && total_qh >= 8) {
            pool.run([&](int tid, int nt) {
                for (int idx = tid; idx < total_qh; idx += nt) norm_rope_qh(idx);
            });
        } else {
            for (int idx = 0; idx < total_qh; ++idx) norm_rope_qh(idx);
        }

        // 3. Score compressed FP16 groups in mini-blocks of up to T_BLK tokens (<= 16 query heads simultaneously)
        //    so each 256 B FP16 `k_g` vector is loaded from RAM ONCE across all heads & mini-batch tokens!
        const uint16_t* k_fp16_base = st.compressed_k_fp16.data();
        const int t_blk_cap = std::max(1, 16 / nh);

        for (int a0 = 0; a0 < n_active; a0 += t_blk_cap) {
            const int tb = std::min(t_blk_cap, n_active - a0);
            int blk_max_g = 0;
            for (int ti = 0; ti < tb; ++ti) {
                blk_max_g = std::max(blk_max_g, active_causal_g[static_cast<size_t>(a0 + ti)]);
            }
            if (blk_max_g <= 0) continue;

            score_pairs.resize(static_cast<size_t>(tb) * static_cast<size_t>(blk_max_g));

            // Collect flat query head pointers for this mini-block
            const int total_q = tb * nh;
            const float* qh_stk[16];
            std::vector<const float*> qh_dyn;
            const float** qh_ptrs = qh_stk;
            if (total_q > 16) {
                qh_dyn.resize(static_cast<size_t>(total_q));
                qh_ptrs = qh_dyn.data();
            }
            for (int ti = 0; ti < tb; ++ti) {
                const float* qt = pq_ptrs[static_cast<size_t>(a0 + ti)];
                for (int h = 0; h < nh; ++h) {
                    qh_ptrs[ti * nh + h] = qt + static_cast<size_t>(h) * static_cast<size_t>(hd);
                }
            }

            auto score_range = [&](int g0, int g1) {
                float dots_stk[16];
                std::vector<float> dots_dyn;
                float* dots = dots_stk;
                if (total_q > 16) {
                    dots_dyn.resize(static_cast<size_t>(total_q));
                    dots = dots_dyn.data();
                }
                for (int g = g0; g < g1; ++g) {
                    const uint16_t* kg = k_fp16_base + static_cast<size_t>(g) * static_cast<size_t>(hd);
                    if (g + 4 < g1) {
                        OROCHI_PREFETCH(k_fp16_base + static_cast<size_t>(g + 4) * static_cast<size_t>(hd));
                    }
                    kv_fp16_dot_multi(kg, qh_ptrs, total_q, hd, dots);
                    for (int ti = 0; ti < tb; ++ti) {
                        float sum = 0.0f;
                        const int base = ti * nh;
                        for (int h = 0; h < nh; ++h) {
                            const float d = dots[base + h];
                            if (d > 0.0f) sum += d; // ReLU
                        }
                        score_pairs[static_cast<size_t>(ti) * static_cast<size_t>(blk_max_g) + static_cast<size_t>(g)] = { sum, g };
                    }
                }
            };

            if (pool.n_threads > 1 && blk_max_g >= 2048) {
                pool.run([&](int tid, int nt) {
                    const int g0 = static_cast<int>((static_cast<int64_t>(tid) * blk_max_g) / nt);
                    const int g1 = static_cast<int>((static_cast<int64_t>(tid + 1) * blk_max_g) / nt);
                    if (g0 < g1) score_range(g0, g1);
                });
            } else {
                score_range(0, blk_max_g);
            }

            // 4. Select top `keep_g` groups via O(G) `nth_element` + append guaranteed local tail + sort & dedup
            auto finalize_tok = [&](int ti) {
                const int a        = a0 + ti;
                const int orig_t   = active_orig_idx[static_cast<size_t>(a)];
                const int pos      = active_pos[static_cast<size_t>(a)];
                const int causal_g = active_causal_g[static_cast<size_t>(a)];
                const int keep_g   = std::min(causal_g, group_budget);

                auto* row = score_pairs.data() + static_cast<size_t>(ti) * static_cast<size_t>(blk_max_g);
                if (keep_g < causal_g) {
                    std::nth_element(row, row + keep_g, row + causal_g,
                                     [](const std::pair<float, int>& x, const std::pair<float, int>& y) {
                                         if (x.first != y.first) return x.first > y.first;
                                         return x.second < y.second;
                                     });
                }

                auto& out = out_indices_per_tok[orig_t];
                out.clear();
                out.reserve(static_cast<size_t>(keep_g * cr + tail_win + cr));

                // Top-K compressed groups
                for (int i = 0; i < keep_g; ++i) {
                    const int g = row[i].second;
                    const int base_tok = g * cr;
                    for (int j = 0; j < cr; ++j) {
                        const int tok = base_tok + j;
                        if (tok <= pos) out.push_back(tok);
                    }
                }

                // Always include guaranteed local recent tail (at least last `local_tail_tokens` up to `pos`,
                // which also covers any incomplete trailing group [causal_g * cr .. pos]!)
                const int tail_lo = std::max(0, std::min(pos - tail_win + 1, causal_g * cr));
                for (int tok = tail_lo; tok <= pos; ++tok) {
                    out.push_back(tok);
                }

                std::sort(out.begin(), out.end());
                out.erase(std::unique(out.begin(), out.end()), out.end());
            };

            if (pool.n_threads > 1 && tb >= 2 && blk_max_g >= 2048) {
                pool.run([&](int tid, int nt) {
                    for (int ti = tid; ti < tb; ti += nt) finalize_tok(ti);
                });
            } else {
                for (int ti = 0; ti < tb; ++ti) finalize_tok(ti);
            }
        }

        return n_active;
    }

    // Convenience overload for contiguous batch positions [pos0 .. pos0 + B - 1]
    int select_topk_tokens_batch(CpuPool& pool,
                                 const ActQ8* const* xq_ptrs,
                                 int pos0,
                                 int B,
                                 const std::vector<float>& rope_inv_freq,
                                 float rms_eps,
                                 const Qwen4QsaState& st,
                                 std::vector<int32_t>* out_indices_per_tok) {
        if (B <= 0) return 0;
        tmp_pos_list.resize(static_cast<size_t>(B));
        for (int t = 0; t < B; ++t) tmp_pos_list[static_cast<size_t>(t)] = pos0 + t;
        return select_topk_tokens_batch(pool, xq_ptrs, tmp_pos_list.data(), B,
                                        rope_inv_freq, rms_eps, st, out_indices_per_tok);
    }

    // Single-token QSA top-K selection (B=1): returns number of selected token indices (0 => use exact dense causal!).
    int select_topk_tokens(CpuPool& pool,
                           const ActQ8* xq_ptr,
                           int pos,
                           const std::vector<float>& rope_inv_freq,
                           float rms_eps,
                           const Qwen4QsaState& st,
                           std::vector<int32_t>& out_indices) {
        if (!xq_ptr) { out_indices.clear(); return 0; }
        select_topk_tokens_batch(pool, &xq_ptr, &pos, 1, rope_inv_freq, rms_eps, st, &out_indices);
        return static_cast<int>(out_indices.size());
    }
};

} // namespace orochi::cpu_moe
