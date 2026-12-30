#pragma once
// dspark_drafter.hpp — Native OROCHI Pure Vulkan 1.2 + AVX-512 DSpark (DFlash + Markov + Confidence) Drafter
// Supports DeepSeek-V4.1-Flash-1214 companion drafter (dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf):
//   - 0 new Vulkan shaders (reuses VkDsv41Backend Q8_0 / BF16 / Q4_0_GPU GEMM + elem pipelines!)
//   - Dense projections (~0.66 GiB Q8_0/BF16, incl. 5.6 MiB BF16 mHC) in VRAM; MXFP4 K=3 experts hot-mmap'd in RAM
//   - Dense mmap pages released via MADV_DONTNEED after VRAM upload (saves ~0.67 GiB VmRSS!)
//   - Single-submit inject_features(), GPU-fused mHC, register-resident AVX-512 dot2M_mxfp4, fused LM+Markov0 submit
#include "gguf_shards.hpp"
#include "vk_iq_backend.hpp"
#include "cpu_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace orochi::dsv41 {

struct DSparkLayer {
    std::vector<float> attn_norm, attn_sinks, attn_q_a_norm, attn_kv_norm;
    uint32_t aux_qa_norm_off = 0, aux_kv_norm_off = 0;

    std::vector<float> hc_attn_fn, hc_attn_base, hc_attn_scale;
    std::vector<float> hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    VkMat hc_attn_fn_vk, hc_ffn_fn_vk; // BF16 on GPU (~0.94 MiB each -> 5.6 MiB total across 3 layers)

    std::vector<float> ffn_norm, router, exp_probs_b;

    VkMat wq_a, wq_b, wkv;
    VkMat wo_a[8];
    VkMat wo_b;
    VkMat shexp_gate, shexp_up, shexp_down;

    const uint8_t* exp_gate_ptr = nullptr;
    const uint8_t* exp_up_ptr   = nullptr;
    const uint8_t* exp_down_ptr = nullptr;
    uint32_t exp_gate_type = GGML_MXFP4;
    uint32_t exp_up_type   = GGML_MXFP4;
    uint32_t exp_down_type = GGML_MXFP4;
    size_t exp_gate_stride = 0;
    size_t exp_up_stride   = 0;
    size_t exp_down_stride = 0;
};

class DSparkDrafter {
public:
    static constexpr int RING_SLOTS = 256;
    static constexpr int MAX_BLK    = 16;

    bool loaded = false;
    int fd = -1;
    const uint8_t* mmap_base = nullptr;
    size_t mmap_size = 0;

    // Hyperparameters parsed from DSpark GGUF
    int n_layer = 3;
    int n_embd = 5120;
    int n_head = 64;
    int head_dim = 512;
    int n_rot = 64;
    int q_lora_rank = 1280;
    int o_group_count = 8;
    int o_lora_rank = 1024;
    int n_swa = 128; // raw context window before block (exact: [pos0 - n_swa .. pos0 - 1] + block)
    int n_expert = 128;
    int n_expert_used = 3;
    int n_ff_exp = 2304;
    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;
    float rms_eps = 1e-20f;
    float rope_freq_base = 10000.0f;
    float rope_theta_scale = 1.0f;
    double rope_inv_freq[64] = {}; // exact double-precision inverse frequencies for 256K RoPE phase accuracy
    float expert_weights_scale = 1.5f;
    bool expert_weights_norm = true;
    std::vector<float> swiglu_clamp_exp;
    std::vector<float> swiglu_clamp_shexp;

    int block_size = 5;
    int mask_token_id = 128799;
    bool sample_from_anchor = true;
    bool has_confidence_head = true;
    int markov_rank = 256;
    int markov_w1_vocab = 129280;
    int n_vocab = 129280;
    std::vector<int> target_layers = {37, 38, 39};

    // Weights
    VkMat fc;        // [5120, 15360] Q8_0
    VkMat markov_w2; // [129280, 256] BF16
    uint32_t aux_enc_norm_off = 0;
    std::vector<float> enc_output_norm;
    std::vector<float> output_norm;
    std::vector<float> conf_proj;   // [5376] F32
    std::vector<float> conf_proj_b; // optional [1]
    const uint8_t* markov_w1_ptr = nullptr; // [129280, 256] BF16
    uint32_t markov_w1_type = GGML_BF16;

    std::vector<DSparkLayer> layers;
    std::vector<float> mask_embd; // pre-dequantized target embedding for mask_token_id

    // SWA-128 Ring Buffer of injected target KV vectors (n_layer x 256 slots x 512 floats = 1.5 MB)
    std::vector<std::vector<float>> ring_kv;
    std::vector<int> ring_pos;

    // Pre-allocated scratch buffers (ZERO per-call heap allocations during draft_block / inject_features!)
    std::vector<float> base_logits;
    std::vector<float> markov_bias;
    std::vector<float> scr_inpL;
    std::vector<float> scr_res;
    std::vector<float> scr_xn;
    std::vector<float> scr_flat;
    std::vector<float> scr_q_all;
    std::vector<float> scr_kv_blk;
    std::vector<float> scr_attn_out;
    std::vector<float> scr_moe_acc;
    std::vector<float> scr_exp_h;
    std::vector<float> scr_conf_inp;
    std::vector<float> scr_out_xn;
    std::vector<float> scr_anchor_embd;
    std::vector<float> scr_w1_prev;
    std::vector<float> scr_rlogits;
    std::vector<int>   scr_ctx_slots;
    std::vector<const float*> scr_key_ptrs;
    std::vector<std::vector<std::pair<int, float>>> scr_buckets;
    std::vector<int>   scr_active_eids;
    std::vector<int>   scr_e_m_off;

    // Runtime stats
    uint64_t stat_draft_calls = 0;
    double stat_inject_ms = 0.0;
    double stat_draft_ms = 0.0;

    ~DSparkDrafter() {
        orochi::os_io::munmap_ro(mmap_base, mmap_size);
        orochi::os_io::close_fd(fd);
    }

    void reset_kv() {
        ring_pos.assign(RING_SLOTS, -1);
    }

    static inline void rms_norm(const float* x, const float* w, float* y, int n, float eps) {
#if defined(__AVX512F__)
        __m512 vs = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            __m512 vx = _mm512_loadu_ps(x + i);
            vs = _mm512_fmadd_ps(vx, vx, vs);
        }
        double ss = (double)_mm512_reduce_add_ps(vs);
        for (; i < n; ++i) ss += (double)x[i] * (double)x[i];
        float inv = (float)(1.0 / std::sqrt(ss / (double)n + (double)eps));
        __m512 vinv = _mm512_set1_ps(inv);
        i = 0;
        if (w) {
            for (; i + 16 <= n; i += 16)
                _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vinv), _mm512_loadu_ps(w + i)));
            for (; i < n; ++i) y[i] = x[i] * inv * w[i];
        } else {
            for (; i + 16 <= n; i += 16)
                _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv));
            for (; i < n; ++i) y[i] = x[i] * inv;
        }
#else
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
        float inv = (float)(1.0 / std::sqrt(ss / (double)n + (double)eps));
        if (w) for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
        else   for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
#endif
    }

    static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
    static inline float softplusf_exact(float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }

    // Precompute exact double-precision RoPE cos/sin table for a single position (32 pairs for n_rot=64)
    inline void precompute_rope_cs(int pos, float* cs_c, float* cs_s) const {
        const int half = n_rot >> 1;
        const double dp = (double)pos;
        for (int p = 0; p < half; ++p) {
            double th = dp * rope_inv_freq[p];
            cs_c[p] = (float)std::cos(th);
            cs_s[p] = (float)std::sin(th);
        }
    }

    inline void apply_rope_with_cs(float* vec, const float* cs_c, const float* cs_s, bool forward) const {
        const int offs = head_dim - n_rot; // 448
        const int half = n_rot >> 1;
        if (forward) {
            for (int p = 0; p < half; ++p) {
                float c = cs_c[p], s = cs_s[p];
                float x0 = vec[offs + (p << 1)];
                float x1 = vec[offs + (p << 1) + 1];
                vec[offs + (p << 1)]     = x0 * c - x1 * s;
                vec[offs + (p << 1) + 1] = x0 * s + x1 * c;
            }
        } else {
            for (int p = 0; p < half; ++p) {
                float c = cs_c[p], s = cs_s[p];
                float x0 = vec[offs + (p << 1)];
                float x1 = vec[offs + (p << 1) + 1];
                vec[offs + (p << 1)]     = x0 * c + x1 * s;
                vec[offs + (p << 1) + 1] = -x0 * s + x1 * c;
            }
        }
    }

    void apply_plain_rope(float* vec, int pos, bool forward) const {
        float cs_c[64], cs_s[64];
        precompute_rope_cs(pos, cs_c, cs_s);
        apply_rope_with_cs(vec, cs_c, cs_s, forward);
    }

    inline void sinkhorn_from_mix(const float* mixes,
                                  const std::vector<float>& hc_scale,
                                  const std::vector<float>& hc_base,
                                  float pre[4], float post[4], float comb[16]) const {
        float s_pre = hc_scale[0], s_post = hc_scale[1], s_comb = hc_scale[2];
        for (int h = 0; h < 4; ++h) {
            pre[h]  = sigmoidf_fast(mixes[h] * s_pre + hc_base[h]) + hc_eps;
            post[h] = 2.0f * sigmoidf_fast(mixes[4 + h] * s_post + hc_base[4 + h]);
        }
        for (int i = 0; i < 16; ++i) comb[i] = mixes[8 + i] * s_comb + hc_base[8 + i];
        for (int src = 0; src < 4; ++src) {
            float m = -1e30f;
            for (int dst = 0; dst < 4; ++dst) m = std::max(m, comb[src * 4 + dst]);
            float s = 0.0f;
            for (int dst = 0; dst < 4; ++dst) { comb[src * 4 + dst] = std::exp(comb[src * 4 + dst] - m); s += comb[src * 4 + dst]; }
            for (int dst = 0; dst < 4; ++dst) comb[src * 4 + dst] = comb[src * 4 + dst] / s + hc_eps;
        }
        auto nc = [&]() {
            for (int dst = 0; dst < 4; ++dst) {
                float cs = hc_eps + comb[dst] + comb[4 + dst] + comb[8 + dst] + comb[12 + dst];
                float ic = 1.0f / cs;
                comb[dst] *= ic; comb[4 + dst] *= ic; comb[8 + dst] *= ic; comb[12 + dst] *= ic;
            }
        };
        auto nr = [&]() {
            for (int src = 0; src < 4; ++src) {
                float rs = hc_eps + comb[src * 4] + comb[src * 4 + 1] + comb[src * 4 + 2] + comb[src * 4 + 3];
                float ir = 1.0f / rs;
                comb[src * 4] *= ir; comb[src * 4 + 1] *= ir; comb[src * 4 + 2] *= ir; comb[src * 4 + 3] *= ir;
            }
        };
        nc();
        for (int it = 1; it < hc_sinkhorn_iters; ++it) { nr(); nc(); }
    }

    // AVX-512 vectorized mHC stream collapse: out[i] = sum_{h=0..3} ip[h*H + i] * w[h]
    static inline void mhc_collapse4(const float* ip, const float w[4], float* out, int H) {
#if defined(__AVX512F__)
        const __m512 w0 = _mm512_set1_ps(w[0]);
        const __m512 w1 = _mm512_set1_ps(w[1]);
        const __m512 w2 = _mm512_set1_ps(w[2]);
        const __m512 w3 = _mm512_set1_ps(w[3]);
        const float* p0 = ip;
        const float* p1 = ip + H;
        const float* p2 = ip + 2 * H;
        const float* p3 = ip + 3 * H;
        int i = 0;
        for (; i + 16 <= H; i += 16) {
            __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(p0 + i), w0);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(p1 + i), w1, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(p2 + i), w2, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(p3 + i), w3, acc);
            _mm512_storeu_ps(out + i, acc);
        }
        for (; i < H; ++i) out[i] = p0[i]*w[0] + p1[i]*w[1] + p2[i]*w[2] + p3[i]*w[3];
#else
        for (int i = 0; i < H; ++i)
            out[i] = ip[i]*w[0] + ip[H+i]*w[1] + ip[2*H+i]*w[2] + ip[3*H+i]*w[3];
#endif
    }

    // AVX-512 vectorized Post-Attn mHC update: ip[dst] = ao * post[dst] + sum_src rs[src] * comb[src*4 + dst]
    static inline void mhc_combine_attn(const float* ao, const float* rs,
                                        const float post[4], const float comb[16],
                                        float* ip, int H) {
        for (int dst = 0; dst < 4; ++dst) {
            float* od = ip + (size_t)dst * H;
            float pd = post[dst];
            float c0 = comb[0*4+dst], c1 = comb[1*4+dst], c2 = comb[2*4+dst], c3 = comb[3*4+dst];
#if defined(__AVX512F__)
            __m512 vpd = _mm512_set1_ps(pd);
            __m512 vc0 = _mm512_set1_ps(c0), vc1 = _mm512_set1_ps(c1);
            __m512 vc2 = _mm512_set1_ps(c2), vc3 = _mm512_set1_ps(c3);
            int i = 0;
            for (; i + 16 <= H; i += 16) {
                __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(ao + i), vpd);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(rs + i),         vc0, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(rs + H + i),     vc1, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(rs + 2 * H + i), vc2, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(rs + 3 * H + i), vc3, acc);
                _mm512_storeu_ps(od + i, acc);
            }
            for (; i < H; ++i)
                od[i] = ao[i]*pd + rs[i]*c0 + rs[H+i]*c1 + rs[2*H+i]*c2 + rs[3*H+i]*c3;
#else
            for (int i = 0; i < H; ++i)
                od[i] = ao[i]*pd + rs[i]*c0 + rs[H+i]*c1 + rs[2*H+i]*c2 + rs[3*H+i]*c3;
#endif
        }
    }

    // AVX-512 vectorized Post-FFN mHC update: ip[dst] = (ma + sh) * post[dst] + sum_src rs[src] * comb[src*4 + dst]
    static inline void mhc_combine_ffn(const float* ma, const float* sh, const float* rs,
                                       const float post[4], const float comb[16],
                                       float* ip, int H) {
        for (int dst = 0; dst < 4; ++dst) {
            float* od = ip + (size_t)dst * H;
            float pd = post[dst];
            float c0 = comb[0*4+dst], c1 = comb[1*4+dst], c2 = comb[2*4+dst], c3 = comb[3*4+dst];
#if defined(__AVX512F__)
            __m512 vpd = _mm512_set1_ps(pd);
            __m512 vc0 = _mm512_set1_ps(c0), vc1 = _mm512_set1_ps(c1);
            __m512 vc2 = _mm512_set1_ps(c2), vc3 = _mm512_set1_ps(c3);
            int i = 0;
            for (; i + 16 <= H; i += 16) {
                __m512 fsum = _mm512_add_ps(_mm512_loadu_ps(ma + i), _mm512_loadu_ps(sh + i));
                __m512 acc = _mm512_mul_ps(fsum, vpd);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(rs + i),         vc0, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(rs + H + i),     vc1, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(rs + 2 * H + i), vc2, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(rs + 3 * H + i), vc3, acc);
                _mm512_storeu_ps(od + i, acc);
            }
            for (; i < H; ++i)
                od[i] = (ma[i] + sh[i])*pd + rs[i]*c0 + rs[H+i]*c1 + rs[2*H+i]*c2 + rs[3*H+i]*c3;
#else
            for (int i = 0; i < H; ++i)
                od[i] = (ma[i] + sh[i])*pd + rs[i]*c0 + rs[H+i]*c1 + rs[2*H+i]*c2 + rs[3*H+i]*c3;
#endif
        }
    }

    // Compile-time M-token register-resident AVX-512 2-row MXFP4 dot product (ZERO L1 dequant buffer spills!)
    template<int M>
    static inline void dot2M_mxfp4_t(const uint8_t* s0, const uint8_t* s1,
                                     const float* const* xs, int K,
                                     float* out0, float* out1) {
#if defined(__AVX512F__)
        const int nb = K >> 5;
        const __m512 lut = _mm512_setr_ps(
            0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
            0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f);
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        __m512 a0[M], a1[M];
        for (int m = 0; m < M; ++m) {
            a0[m] = _mm512_setzero_ps();
            a1[m] = _mm512_setzero_ps();
        }
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p0 = s0 + (size_t)b * 17;
            const uint8_t* p1 = s1 + (size_t)b * 17;
            if (b + 2 < nb) {
                _mm_prefetch((const char*)(p0 + 34), _MM_HINT_T0);
                _mm_prefetch((const char*)(p1 + 34), _MM_HINT_T0);
            }
            const __m512 d0 = _mm512_set1_ps(e8m0_to_fp32_half(p0[0]));
            const __m512 d1 = _mm512_set1_ps(e8m0_to_fp32_half(p1[0]));
            const __m128i q0 = _mm_loadu_si128((const __m128i*)(p0 + 1));
            const __m128i q1 = _mm_loadu_si128((const __m128i*)(p1 + 1));
            const __m512 w0lo = _mm512_mul_ps(d0, _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q0, mask0f)), lut));
            const __m512 w0hi = _mm512_mul_ps(d0, _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q0, 4), mask0f)), lut));
            const __m512 w1lo = _mm512_mul_ps(d1, _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q1, mask0f)), lut));
            const __m512 w1hi = _mm512_mul_ps(d1, _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q1, 4), mask0f)), lut));
            const int off = b << 5;
            for (int m = 0; m < M; ++m) {
                const float* xm = xs[m] + off;
                __m512 xlo = _mm512_loadu_ps(xm);
                __m512 xhi = _mm512_loadu_ps(xm + 16);
                a0[m] = _mm512_fmadd_ps(w0lo, xlo, _mm512_fmadd_ps(w0hi, xhi, a0[m]));
                a1[m] = _mm512_fmadd_ps(w1lo, xlo, _mm512_fmadd_ps(w1hi, xhi, a1[m]));
            }
        }
        for (int m = 0; m < M; ++m) {
            out0[m] = _mm512_reduce_add_ps(a0[m]);
            out1[m] = _mm512_reduce_add_ps(a1[m]);
        }
#else
        for (int m = 0; m < M; ++m) {
            out0[m] = dot_mxfp4(s0, xs[m], K);
            out1[m] = dot_mxfp4(s1, xs[m], K);
        }
#endif
    }

    static inline void dot2M_mxfp4(const uint8_t* s0, const uint8_t* s1,
                                   const float* const* xs, int M, int K,
                                   float* out0, float* out1) {
        switch (M) {
            case 1: dot2_mxfp4(s0, s1, xs[0], K, out0[0], out1[0]); return;
            case 2: dot2M_mxfp4_t<2>(s0, s1, xs, K, out0, out1); return;
            case 3: dot2M_mxfp4_t<3>(s0, s1, xs, K, out0, out1); return;
            case 4: dot2M_mxfp4_t<4>(s0, s1, xs, K, out0, out1); return;
            case 5: dot2M_mxfp4_t<5>(s0, s1, xs, K, out0, out1); return;
            default: {
                int done = 0;
                while (done < M) {
                    int chunk = std::min(5, M - done);
                    dot2M_mxfp4(s0, s1, xs + done, chunk, K, out0 + done, out1 + done);
                    done += chunk;
                }
                return;
            }
        }
    }

    // AVX-512 single-thread argmax(bl[v] + mb[v]) over V (~12 us for V=129280, zero thread-pool wakeup!)
    static inline int argmax_sum_f32(const float* bl, const float* mb, int V) {
#if defined(__AVX512F__)
        int v = 0;
        __m512 best_v = _mm512_set1_ps(-1e30f);
        __m512i best_i = _mm512_setzero_si512();
        __m512i cur_i = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        const __m512i step = _mm512_set1_epi32(16);
        for (; v + 16 <= V; v += 16) {
            __m512 s = _mm512_add_ps(_mm512_loadu_ps(bl + v), _mm512_loadu_ps(mb + v));
            __mmask16 gt = _mm512_cmp_ps_mask(s, best_v, _CMP_GT_OQ);
            best_v = _mm512_mask_mov_ps(best_v, gt, s);
            best_i = _mm512_mask_mov_epi32(best_i, gt, cur_i);
            cur_i = _mm512_add_epi32(cur_i, step);
        }
        alignas(64) float bv_arr[16];
        alignas(64) int   bi_arr[16];
        _mm512_store_ps(bv_arr, best_v);
        _mm512_store_si512((__m512i*)bi_arr, best_i);
        float bv = bv_arr[0];
        int   bi = bi_arr[0];
        for (int k = 1; k < 16; ++k) {
            if (bv_arr[k] > bv || (bv_arr[k] == bv && bi_arr[k] < bi)) {
                bv = bv_arr[k];
                bi = bi_arr[k];
            }
        }
        for (; v < V; ++v) {
            float s = bl[v] + mb[v];
            if (s > bv) { bv = s; bi = v; }
        }
        return bi;
#else
        float bv = -1e30f;
        int bi = 0;
        for (int v = 0; v < V; ++v) {
            float s = bl[v] + mb[v];
            if (s > bv) { bv = s; bi = v; }
        }
        return bi;
#endif
    }

    // 4-key unrolled AVX-512 dot product for SWA-128 attention (4x fewer Q loads!)
    static inline void dot4_f32(const float* q, const float* k0, const float* k1,
                                const float* k2, const float* k3, int hd,
                                float& s0, float& s1, float& s2, float& s3) {
#if defined(__AVX512F__)
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= hd; i += 16) {
            __m512 vq = _mm512_loadu_ps(q + i);
            a0 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(k0 + i), a0);
            a1 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(k1 + i), a1);
            a2 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(k2 + i), a2);
            a3 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(k3 + i), a3);
        }
        s0 = _mm512_reduce_add_ps(a0);
        s1 = _mm512_reduce_add_ps(a1);
        s2 = _mm512_reduce_add_ps(a2);
        s3 = _mm512_reduce_add_ps(a3);
        for (; i < hd; ++i) {
            float vq = q[i];
            s0 += vq * k0[i]; s1 += vq * k1[i]; s2 += vq * k2[i]; s3 += vq * k3[i];
        }
#else
        s0 = dot_f32((const uint8_t*)k0, q, hd);
        s1 = dot_f32((const uint8_t*)k1, q, hd);
        s2 = dot_f32((const uint8_t*)k2, q, hd);
        s3 = dot_f32((const uint8_t*)k3, q, hd);
#endif
    }

    bool load(const std::string& gguf_path,
              VkDsv41Backend& vk,
              orochi::CpuPool& pool,
              const GgufShardSet& target_shards,
              const TensorLoc& tok_embd_loc) {
        auto t0 = std::chrono::steady_clock::now();
        fd = orochi::os_io::open_ro(gguf_path.c_str());
        if (fd < 0) return false;
        uint64_t fsz64 = 0;
        if (!orochi::os_io::fstat_size(fd, fsz64) || fsz64 < 64) { orochi::os_io::close_fd(fd); fd = -1; return false; }
        mmap_size = (size_t)fsz64;
        mmap_base = orochi::os_io::mmap_ro(fd, mmap_size);
        if (!mmap_base) { orochi::os_io::close_fd(fd); fd = -1; return false; }

        // Lightweight GGUF v3 header + KV + tensor table parser
        size_t cur = 0;
        auto rd = [&](void* dst, size_t n) -> bool {
            if (cur + n > mmap_size) return false;
            std::memcpy(dst, mmap_base + cur, n);
            cur += n;
            return true;
        };
        auto rd_u32 = [&]() { uint32_t v = 0; rd(&v, 4); return v; };
        auto rd_u64 = [&]() { uint64_t v = 0; rd(&v, 8); return v; };
        auto rd_i32 = [&]() { int32_t v = 0; rd(&v, 4); return v; };
        auto rd_f32 = [&]() { float v = 0; rd(&v, 4); return v; };
        auto rd_str = [&]() -> std::string {
            uint64_t len = rd_u64();
            if (cur + len > mmap_size) return "";
            std::string s((const char*)(mmap_base + cur), (size_t)len);
            cur += (size_t)len;
            return s;
        };
        auto skip_val = [&](auto&& self, uint32_t vt) -> void {
            switch (vt) {
                case 0: case 1: case 7: cur += 1; break;
                case 2: case 3: cur += 2; break;
                case 4: case 5: case 6: cur += 4; break;
                case 10: case 11: case 12: cur += 8; break;
                case 8: { uint64_t l = rd_u64(); cur += (size_t)l; break; }
                case 9: {
                    uint32_t et = rd_u32(); uint64_t cnt = rd_u64();
                    for (uint64_t i = 0; i < cnt; ++i) self(self, et);
                    break;
                }
                default: break;
            }
        };

        uint32_t magic = rd_u32();
        if (magic != 0x46554747u) return false;
        uint32_t ver = rd_u32(); (void)ver;
        uint64_t n_tensors = rd_u64();
        uint64_t n_kv = rd_u64();
        uint64_t alignment = 32;

        swiglu_clamp_exp.assign(3, 10.0f);
        swiglu_clamp_shexp.assign(3, 10.0f);

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = rd_str();
            uint32_t vt = rd_u32();
            if (key == "general.alignment" && vt == 4) { alignment = rd_u32(); }
            else if (key == "dflash.block_count" && vt == 4) { n_layer = (int)rd_u32(); }
            else if (key == "dflash.embedding_length" && vt == 4) { n_embd = (int)rd_u32(); }
            else if (key == "dflash.attention.head_count" && vt == 4) { n_head = (int)rd_u32(); }
            else if (key == "dflash.attention.key_length" && vt == 4) { head_dim = (int)rd_u32(); }
            else if (key == "dflash.rope.dimension_count" && vt == 4) { n_rot = (int)rd_u32(); }
            else if (key == "dflash.rope.freq_base" && vt == 6) { rope_freq_base = rd_f32(); }
            else if (key == "dflash.attention.q_lora_rank" && vt == 4) { q_lora_rank = (int)rd_u32(); }
            else if (key == "dflash.attention.output_group_count" && vt == 4) { o_group_count = (int)rd_u32(); }
            else if (key == "dflash.attention.output_lora_rank" && vt == 4) { o_lora_rank = (int)rd_u32(); }
            else if (key == "dflash.attention.sliding_window" && vt == 4) { n_swa = (int)rd_u32(); }
            else if (key == "dflash.attention.layer_norm_rms_epsilon" && vt == 6) { rms_eps = rd_f32(); }
            else if (key == "dflash.expert_count" && vt == 4) { n_expert = (int)rd_u32(); }
            else if (key == "dflash.expert_used_count" && vt == 4) { n_expert_used = (int)rd_u32(); }
            else if (key == "dflash.expert_feed_forward_length" && vt == 4) { n_ff_exp = (int)rd_u32(); }
            else if (key == "dflash.expert_weights_scale" && vt == 6) { expert_weights_scale = rd_f32(); }
            else if (key == "dflash.expert_weights_norm" && vt == 7) { uint8_t b = 0; rd(&b, 1); expert_weights_norm = (b != 0); }
            else if (key == "dflash.hyper_connection.count" && vt == 4) { hc_mult = (int)rd_u32(); }
            else if (key == "dflash.hyper_connection.sinkhorn_iterations" && vt == 4) { hc_sinkhorn_iters = (int)rd_u32(); }
            else if (key == "dflash.hyper_connection.epsilon" && vt == 6) { hc_eps = rd_f32(); }
            else if (key == "dflash.block_size" && vt == 4) { block_size = (int)rd_u32(); }
            else if (key == "dflash.sample_from_anchor" && vt == 7) { uint8_t b = 0; rd(&b, 1); sample_from_anchor = (b != 0); }
            else if (key == "dflash.has_confidence_head" && vt == 7) { uint8_t b = 0; rd(&b, 1); has_confidence_head = (b != 0); }
            else if (key == "tokenizer.ggml.mask_token_id" && vt == 4) { mask_token_id = (int)rd_u32(); }
            else if (key == "dflash.target_layers" && vt == 9) {
                uint32_t et = rd_u32(); uint64_t cnt = rd_u64();
                target_layers.clear();
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (et == 5) target_layers.push_back(rd_i32());
                    else if (et == 4) target_layers.push_back((int)rd_u32());
                    else skip_val(skip_val, et);
                }
            } else if (key == "dflash.swiglu_clamp_exp" && vt == 9) {
                uint32_t et = rd_u32(); uint64_t cnt = rd_u64();
                swiglu_clamp_exp.clear();
                for (uint64_t j = 0; j < cnt; ++j) swiglu_clamp_exp.push_back(et == 6 ? rd_f32() : (float)rd_i32());
            } else if (key == "dflash.swiglu_clamp_shexp" && vt == 9) {
                uint32_t et = rd_u32(); uint64_t cnt = rd_u64();
                swiglu_clamp_shexp.clear();
                for (uint64_t j = 0; j < cnt; ++j) swiglu_clamp_shexp.push_back(et == 6 ? rd_f32() : (float)rd_i32());
            } else {
                skip_val(skip_val, vt);
            }
        }

        if (n_layer <= 0 || block_size <= 0 || block_size > MAX_BLK || o_group_count <= 0 || o_group_count > 8 ||
            n_expert <= 0 || n_expert > 256 || n_expert_used <= 0 || n_expert_used > 8 || (n_rot >> 1) > 64) {
            std::fprintf(stderr, "[DSPARK ERR] Unsupported dims (n_layer=%d, block_size=%d, o_groups=%d, E=%d, K=%d, n_rot=%d)\n",
                         n_layer, block_size, o_group_count, n_expert, n_expert_used, n_rot);
            return false;
        }

        struct TInfo { uint32_t type; std::vector<int64_t> dims; uint64_t off; };
        std::unordered_map<std::string, TInfo> tmap;
        tmap.reserve((size_t)n_tensors * 2);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            std::string name = rd_str();
            uint32_t nd = rd_u32();
            TInfo ti;
            ti.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) ti.dims[d] = (int64_t)rd_u64();
            ti.type = rd_u32();
            ti.off  = rd_u64();
            tmap[name] = std::move(ti);
        }
        uint64_t data_off = (cur + alignment - 1ULL) & ~(alignment - 1ULL);

        // Track dense mmap ranges to release via MADV_DONTNEED after VRAM upload (saves ~0.67 GiB VmRSS!)
        // and hot CPU mmap ranges (markov_w1 + MXFP4 routed experts) to pre-fault cleanly.
        std::vector<std::pair<size_t, size_t>> release_ranges;
        std::vector<std::pair<size_t, size_t>> prefault_ranges;
        auto add_release = [&](const TInfo& ti) {
            if (ti.dims.empty() || ti.dims[0] <= 0) return;
            int64_t K = ti.dims[0];
            int64_t rows = 1;
            for (size_t d = 1; d < ti.dims.size(); ++d) rows *= ti.dims[d];
            size_t nb = row_bytes(ti.type, K) * (size_t)rows;
            size_t st_off = (size_t)(data_off + ti.off);
            if (st_off <= mmap_size && nb <= mmap_size - st_off) release_ranges.push_back({st_off, nb});
        };

        auto read_f32 = [&](const std::string& name, std::vector<float>& dst) -> bool {
            auto it = tmap.find(name);
            if (it == tmap.end()) return false;
            const auto& ti = it->second;
            if (ti.dims.empty() || ti.dims[0] <= 0) return false;
            int64_t tot = 1;
            for (int64_t d : ti.dims) { if (d <= 0) return false; tot *= d; }
            dst.resize((size_t)tot);
            const uint8_t* sp = mmap_base + data_off + ti.off;
            if (ti.type == GGML_F32) {
                std::memcpy(dst.data(), sp, (size_t)tot * 4);
                add_release(ti);
                return true;
            }
            int64_t K = ti.dims[0];
            int64_t rows = tot / K;
            size_t rb = row_bytes(ti.type, K);
            for (int64_t r = 0; r < rows; ++r) dequant_row(sp + (size_t)r * rb, ti.type, (int)K, dst.data() + r * K);
            add_release(ti);
            return true;
        };
        auto upload_mat = [&](const std::string& name) -> VkMat {
            auto it = tmap.find(name);
            if (it == tmap.end()) return {};
            const auto& ti = it->second;
            if (ti.dims.empty() || ti.dims[0] <= 0) return {};
            uint32_t K = (uint32_t)ti.dims[0];
            uint32_t N = 1;
            for (size_t d = 1; d < ti.dims.size(); ++d) N *= (uint32_t)ti.dims[d];
            VkMat m = vk.upload_dense_mat(mmap_base + data_off + ti.off, ti.type, N, K, false);
            add_release(ti);
            return m;
        };

        rope_theta_scale = std::pow(rope_freq_base, -2.0f / (float)n_rot);
        for (int p = 0; p < (n_rot >> 1); ++p) {
            rope_inv_freq[p] = std::pow((double)rope_freq_base, -2.0 * (double)p / (double)n_rot);
        }
        n_vocab = target_shards.cfg.n_vocab;

        // Upload fc, markov_w2 & read norms/conf_proj
        fc = upload_mat("fc.weight");
        if (!fc.valid()) { std::fprintf(stderr, "[DSPARK ERR] Missing or OOM fc.weight\n"); return false; }
        read_f32("enc.output_norm.weight", enc_output_norm);
        if (enc_output_norm.size() != (size_t)n_embd) {
            std::vector<float> ones((size_t)n_embd, 1.0f);
            aux_enc_norm_off = vk.upload_aux_f32(ones);
        } else {
            aux_enc_norm_off = vk.upload_aux_f32(enc_output_norm);
        }
        read_f32("output_norm.weight", output_norm);
        read_f32("conf_proj.weight", conf_proj);
        read_f32("conf_proj.bias", conf_proj_b);

        if (auto it = tmap.find("markov_w1.weight"); it != tmap.end()) {
            if (it->second.dims.empty() || it->second.dims[0] <= 0) {
                std::fprintf(stderr, "[DSPARK ERR] Invalid dims on markov_w1.weight\n");
                return false;
            }
            markov_rank = (int)it->second.dims[0];
            markov_w1_vocab = (it->second.dims.size() > 1 && it->second.dims[1] > 0) ? (int)it->second.dims[1] : n_vocab;
            markov_w1_type = it->second.type;
            uint64_t st_off = data_off + it->second.off;
            size_t nb = row_bytes(markov_w1_type, markov_rank) * (size_t)markov_w1_vocab;
            if (st_off > mmap_size || (uint64_t)nb > mmap_size - st_off) {
                std::fprintf(stderr, "[DSPARK ERR] markov_w1.weight out of file bounds\n");
                return false;
            }
            markov_w1_ptr = mmap_base + st_off;
            prefault_ranges.push_back({(size_t)st_off, nb});
        } else {
            std::fprintf(stderr, "[DSPARK ERR] Missing markov_w1.weight\n");
            return false;
        }
        markov_w2 = upload_mat("markov_w2.weight");
        if (!markov_w2.valid()) { std::fprintf(stderr, "[DSPARK ERR] Missing or OOM markov_w2.weight\n"); return false; }

        // Load all DSpark layers
        layers.resize(n_layer);
        for (int il = 0; il < n_layer; ++il) {
            auto& L = layers[il];
            std::string p = "blk." + std::to_string(il) + ".";
            if (!read_f32(p + "attn_norm.weight",     L.attn_norm))     return false;
            if (!read_f32(p + "attn_sinks.weight",    L.attn_sinks))    return false;
            if (!read_f32(p + "attn_q_a_norm.weight", L.attn_q_a_norm)) return false;
            if (!read_f32(p + "attn_kv_a_norm.weight", L.attn_kv_norm) &&
                !read_f32(p + "attn_kv_norm.weight",   L.attn_kv_norm)) return false;
            L.aux_qa_norm_off = vk.upload_aux_f32(L.attn_q_a_norm);
            L.aux_kv_norm_off = vk.upload_aux_f32(L.attn_kv_norm);

            if (!read_f32(p + "hc_attn_fn.weight",    L.hc_attn_fn))    return false;
            if (!read_f32(p + "hc_attn_base.weight",  L.hc_attn_base))  return false;
            if (!read_f32(p + "hc_attn_scale.weight", L.hc_attn_scale)) return false;
            if (!read_f32(p + "hc_ffn_fn.weight",     L.hc_ffn_fn))     return false;
            if (!read_f32(p + "hc_ffn_base.weight",   L.hc_ffn_base))   return false;
            if (!read_f32(p + "hc_ffn_scale.weight",  L.hc_ffn_scale))  return false;
            if (!read_f32(p + "ffn_norm.weight",      L.ffn_norm))      return false;
            if (!read_f32(p + "ffn_gate_inp.weight",  L.router))        return false;
            if (!read_f32(p + "exp_probs_b.bias",     L.exp_probs_b) &&
                !read_f32(p + "ffn_exp_probs_b.bias", L.exp_probs_b))   return false;

            // Upload mHC [24, 20480] as BF16 on GPU (~0.94 MiB each -> 5.6 MiB total, frees 11.25 MiB CPU RAM!)
            uint32_t hc_k = (uint32_t)(hc_mult * n_embd);
            L.hc_attn_fn_vk = vk.upload_dense_mat((const uint8_t*)L.hc_attn_fn.data(), GGML_F32, 24u, hc_k, false);
            L.hc_ffn_fn_vk  = vk.upload_dense_mat((const uint8_t*)L.hc_ffn_fn.data(),  GGML_F32, 24u, hc_k, false);
            if (L.hc_attn_fn_vk.valid()) { std::vector<float>().swap(L.hc_attn_fn); }
            if (L.hc_ffn_fn_vk.valid())  { std::vector<float>().swap(L.hc_ffn_fn); }

            L.wq_a = upload_mat(p + "attn_q_a.weight");
            L.wq_b = upload_mat(p + "attn_q_b.weight");
            L.wkv  = upload_mat(p + "attn_kv.weight");
            L.wo_b = upload_mat(p + "attn_output_b.weight");
            L.shexp_gate = upload_mat(p + "ffn_gate_shexp.weight");
            L.shexp_up   = upload_mat(p + "ffn_up_shexp.weight");
            L.shexp_down = upload_mat(p + "ffn_down_shexp.weight");
            if (!L.wq_a.valid() || !L.wq_b.valid() || !L.wkv.valid() || !L.wo_b.valid() ||
                !L.shexp_gate.valid() || !L.shexp_up.valid() || !L.shexp_down.valid()) {
                std::fprintf(stderr, "[DSPARK ERR] Missing or VRAM OOM on blk.%d dense weights\n", il);
                return false;
            }

            // Split attn_output_a [4096, 8192] into 8 contiguous [1024, 4096] groups
            auto oait = tmap.find(p + "attn_output_a.weight");
            if (oait == tmap.end()) return false;
            const uint8_t* oa_ptr = mmap_base + data_off + oait->second.off;
            uint32_t grp_k = (uint32_t)((n_head / o_group_count) * head_dim); // 4096
            size_t grp_bytes = (size_t)o_lora_rank * row_bytes(oait->second.type, grp_k);
            for (int g = 0; g < o_group_count; ++g) {
                L.wo_a[g] = vk.upload_dense_mat(oa_ptr + (size_t)g * grp_bytes, oait->second.type, (uint32_t)o_lora_rank, grp_k, false);
                if (!L.wo_a[g].valid()) {
                    std::fprintf(stderr, "[DSPARK ERR] VRAM OOM on blk.%d wo_a[%d]\n", il, g);
                    return false;
                }
            }
            add_release(oait->second);

            // MXFP4 MoE routed experts (zero-copy mmap pointers!)
            auto eg = tmap.find(p + "ffn_gate_exps.weight");
            auto eu = tmap.find(p + "ffn_up_exps.weight");
            auto ed = tmap.find(p + "ffn_down_exps.weight");
            if (eg == tmap.end() || eu == tmap.end() || ed == tmap.end()) return false;
            L.exp_gate_ptr = mmap_base + data_off + eg->second.off;
            L.exp_up_ptr   = mmap_base + data_off + eu->second.off;
            L.exp_down_ptr = mmap_base + data_off + ed->second.off;
            L.exp_gate_type = eg->second.type;
            L.exp_up_type   = eu->second.type;
            L.exp_down_type = ed->second.type;
            L.exp_gate_stride = row_bytes(L.exp_gate_type, n_embd)   * (size_t)n_ff_exp;
            L.exp_up_stride   = row_bytes(L.exp_up_type,   n_embd)   * (size_t)n_ff_exp;
            L.exp_down_stride = row_bytes(L.exp_down_type, n_ff_exp) * (size_t)n_embd;

            prefault_ranges.push_back({(size_t)(data_off + eg->second.off), L.exp_gate_stride * (size_t)n_expert});
            prefault_ranges.push_back({(size_t)(data_off + eu->second.off), L.exp_up_stride   * (size_t)n_expert});
            prefault_ranges.push_back({(size_t)(data_off + ed->second.off), L.exp_down_stride * (size_t)n_expert});
        }

        // Release already-VRAM-uploaded dense tensor pages from OS RSS (strict interior page bounds!)
        const size_t pg = 4096;
        for (const auto& r : release_ranges) {
            size_t a0 = (r.first + pg - 1) & ~(pg - 1);
            size_t a1 = (r.first + r.second) & ~(pg - 1);
            if (a1 > a0) orochi::os_io::madvise_dontneed(mmap_base + a0, a1 - a0);
        }

        // Pre-dequantize target mask token embedding once
        mask_embd.resize(n_embd);
        {
            size_t rb = row_bytes(tok_embd_loc.ggml_type, n_embd);
            std::vector<uint8_t> raw(rb);
            target_shards.read_tensor_slice(tok_embd_loc, raw.data(), (uint64_t)mask_token_id * rb, rb);
            dequant_row(raw.data(), tok_embd_loc.ggml_type, n_embd, mask_embd.data());
        }

        // Pre-fault ONLY CPU-active ranges (markov_w1 + MXFP4 experts) into page cache in parallel (0 page faults during decode!)
        pool.run([&](int tid, int nt) {
            volatile uint8_t sink = 0;
            for (const auto& r : prefault_ranges) {
                size_t chunk = (r.second + (size_t)nt - 1) / (size_t)nt;
                size_t off = (size_t)tid * chunk;
                size_t end = std::min(r.second, off + chunk);
                for (size_t p = off; p < end; p += 4096) sink ^= mmap_base[r.first + p];
            }
            (void)sink;
        });

        ring_kv.resize(n_layer);
        for (int il = 0; il < n_layer; ++il) ring_kv[il].assign((size_t)RING_SLOTS * head_dim, 0.0f);
        ring_pos.assign(RING_SLOTS, -1);

        // Pre-allocate all runtime scratch buffers once
        base_logits.resize((size_t)block_size * n_vocab);
        markov_bias.resize(n_vocab);
        scr_inpL.resize((size_t)block_size * hc_mult * n_embd);
        scr_res.resize((size_t)block_size * hc_mult * n_embd);
        scr_xn.resize((size_t)block_size * n_embd);
        scr_flat.resize((size_t)block_size * hc_mult * n_embd);
        scr_q_all.resize((size_t)block_size * n_head * head_dim);
        scr_kv_blk.resize((size_t)block_size * head_dim);
        scr_attn_out.resize((size_t)block_size * n_head * head_dim);
        scr_moe_acc.resize((size_t)block_size * n_embd);
        scr_exp_h.resize((size_t)block_size * n_expert_used * n_ff_exp);
        scr_conf_inp.resize((size_t)block_size * n_embd);
        scr_out_xn.resize((size_t)block_size * n_embd);
        scr_anchor_embd.resize(n_embd);
        scr_w1_prev.resize(markov_rank);
        scr_rlogits.resize((size_t)block_size * n_expert);
        scr_ctx_slots.reserve(n_swa + 4);
        scr_key_ptrs.reserve(n_swa + block_size + 4);
        scr_buckets.resize(n_expert);
        for (auto& bk : scr_buckets) bk.reserve(block_size);
        scr_active_eids.reserve((size_t)block_size * n_expert_used + 4);
        scr_e_m_off.reserve((size_t)block_size * n_expert_used + 4);

        loaded = true;

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[OROCHI DSPARK] Loaded native %d-token drafter (%d layers, K=%d/%d MXFP4, mask=%d, taps=[%d,%d,%d], GPU-mHC=on) in %.2fs!\n",
                    block_size, n_layer, n_expert_used, n_expert, mask_token_id,
                    target_layers.size() > 0 ? target_layers[0] : -1,
                    target_layers.size() > 1 ? target_layers[1] : -1,
                    target_layers.size() > 2 ? target_layers[2] : -1, dt);
        std::fflush(stdout);
        return true;
    }

    // Inject N newly committed target feature vectors [N, 15360] at positions [pos0 .. pos0 + N - 1]
    // Fused into ONE SINGLE GPU submit: fc -> on-GPU enc_output_norm -> wkv[0..n_layer-1] -> on-GPU attn_kv_norm!
    // Also purges any stale tentative ring_pos slots >= pos0 + N left behind by rejected drafts!
    void inject_features(int pos0, int N, const float* feats_N_15360, VkDsv41Backend& vk) {
        if (!loaded || N <= 0) return;
        auto t0 = std::chrono::steady_clock::now();
        const int feat_dim = (int)target_layers.size() * n_embd; // 15360
        constexpr int MAX_B = 32;

        for (int b0 = 0; b0 < N; b0 += MAX_B) {
            int B = std::min(MAX_B, N - b0);
            // Single fused GPU submit: fc -> RMSNorm(enc_output_norm) -> wkv[0..2] -> RMSNorm(attn_kv_norm)!
            vk.begin_chain_opt_upload(feats_N_15360 + (size_t)b0 * feat_dim, 0u, (size_t)B * feat_dim);
            vk.record_gemm_op(fc, 0u, 0u, (uint32_t)B, (uint32_t)feat_dim, (uint32_t)n_embd);
            vk.cmd_compute_barrier();
            for (int t = 0; t < B; ++t) {
                vk.record_elem(aux_enc_norm_off, (uint32_t)(t * n_embd),
                               (uint32_t)(t * n_embd), (uint32_t)n_embd, 3u, rms_eps);
            }
            vk.cmd_compute_barrier();
            for (int il = 0; il < n_layer; ++il) {
                vk.record_gemm_op(layers[il].wkv, 0u, (uint32_t)(il * B * head_dim),
                                  (uint32_t)B, (uint32_t)n_embd, (uint32_t)head_dim);
            }
            vk.cmd_compute_barrier();
            for (int il = 0; il < n_layer; ++il) {
                for (int t = 0; t < B; ++t) {
                    uint32_t off = (uint32_t)((il * B + t) * head_dim);
                    vk.record_elem(layers[il].aux_kv_norm_off, off, off, (uint32_t)head_dim, 3u, rms_eps);
                }
            }
            vk.submit_chain_x_read(0u, (size_t)n_layer * (size_t)B * head_dim);
            vk.wait_fence();

            const float* kv_normed = (const float*)vk.b_io.mapped;
            float cs_c[64], cs_s[64];
            for (int t = 0; t < B; ++t) {
                int pos = pos0 + b0 + t;
                int slot = pos & (RING_SLOTS - 1);
                ring_pos[slot] = pos;
                precompute_rope_cs(pos, cs_c, cs_s);
                for (int il = 0; il < n_layer; ++il) {
                    float* dst = ring_kv[il].data() + (size_t)slot * head_dim;
                    std::memcpy(dst, kv_normed + ((size_t)il * B + t) * head_dim, (size_t)head_dim * 4);
                    apply_rope_with_cs(dst, cs_c, cs_s, true);
                }
            }
        }

        // Purge any stale tentative ring_pos slots >= pos0 + N left behind by rejected draft blocks!
        const int end_pos = pos0 + N;
        const int clear_cnt = std::min(RING_SLOTS, std::max(block_size * 2, 16));
        for (int k = 0; k < clear_cnt; ++k) {
            int sl = (end_pos + k) & (RING_SLOTS - 1);
            if (ring_pos[sl] >= end_pos) ring_pos[sl] = -1;
        }

        stat_inject_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Draft up to block_size (5) tokens from anchor_id at pos0 in ONE parallel 3-layer block pass (~6-8 ms)!
    // If write_tentative_kv=true, stores this block's RoPE'd KV into ring_kv so a 2nd block can chain immediately
    // (overwritten/purged cleanly as soon as verify_step_batch commits via inject_features!).
    std::vector<int> draft_block(int anchor_id, int pos0,
                                 const VkMat& target_lm_head,
                                 const GgufShardSet& target_shards,
                                 const TensorLoc& tok_embd_loc,
                                 VkDsv41Backend& vk,
                                 orochi::CpuPool& pool,
                                 float p_min = 0.25f,
                                 std::vector<float>* out_confs = nullptr,
                                 bool write_tentative_kv = false) {
        if (!loaded || anchor_id < 0 || anchor_id >= n_vocab) return {};
        auto t0 = std::chrono::steady_clock::now();
        const int B = block_size; // 5
        const int H = n_embd;     // 5120
        const int I = n_ff_exp;   // 2304
        const int hd = head_dim;  // 512
        const int grp_dim = (n_head / o_group_count) * hd; // 4096
        const uint32_t oa_len = (uint32_t)(o_group_count * o_lora_rank); // 8192
        const int eos_id = target_shards.cfg.eos_id;
        const int bos_id = target_shards.cfg.bos_id;

        // 1. Build input block embeddings: [anchor_embd, mask_embd, ..., mask_embd] x 4 mHC streams
        {
            size_t rb = row_bytes(tok_embd_loc.ggml_type, H);
            const uint8_t* tp = target_shards.tensor_ptr(tok_embd_loc, (uint64_t)anchor_id * rb);
            if (tp) {
                dequant_row(tp, tok_embd_loc.ggml_type, H, scr_anchor_embd.data());
            } else {
                std::vector<uint8_t> raw(rb);
                target_shards.read_tensor_slice(tok_embd_loc, raw.data(), (uint64_t)anchor_id * rb, rb);
                dequant_row(raw.data(), tok_embd_loc.ggml_type, H, scr_anchor_embd.data());
            }
        }
        for (int t = 0; t < B; ++t) {
            const float* src = (t == 0) ? scr_anchor_embd.data() : mask_embd.data();
            for (int h = 0; h < 4; ++h)
                std::memcpy(scr_inpL.data() + ((size_t)t * 4 + h) * H, src, (size_t)H * 4);
        }

        // Precompute exact RoPE cos/sin tables ONCE for all B block positions (160 trig calls vs 61,440!)
        float blk_cos[MAX_BLK][64], blk_sin[MAX_BLK][64];
        for (int t = 0; t < B; ++t) precompute_rope_cs(pos0 + t, blk_cos[t], blk_sin[t]);

        float pre_prev[MAX_BLK][4];
        float attn_pre[MAX_BLK][4], attn_post[MAX_BLK][4], attn_comb[MAX_BLK][16];
        float ffn_pre[MAX_BLK][4],  ffn_post[MAX_BLK][4],  ffn_comb[MAX_BLK][16];

        // Collect valid context ring slots once for SWA-128 window: [max(0, pos0 - n_swa) .. pos0 - 1]
        scr_ctx_slots.clear();
        int win_start = std::max(0, pos0 - n_swa);
        for (int p = win_start; p < pos0; ++p) {
            int sl = p & (RING_SLOTS - 1);
            if (ring_pos[sl] == p) scr_ctx_slots.push_back(sl);
        }
        const int n_ctx = (int)scr_ctx_slots.size();
        const int n_keys = n_ctx + B;
        scr_key_ptrs.resize((size_t)n_keys);

        for (int il = 0; il < n_layer; ++il) {
            const auto& L = layers[il];
            float sh_lim  = (il < (int)swiglu_clamp_shexp.size()) ? swiglu_clamp_shexp[il] : 10.0f;
            float exp_lim = (il < (int)swiglu_clamp_exp.size())   ? swiglu_clamp_exp[il]   : 10.0f;

            // A. Pre-Attention norm + flat_norm inline on main thread (zero thread wakeup, ~0.04 ms for B=5!)
            std::memcpy(scr_res.data(), scr_inpL.data(), (size_t)B * 4 * H * 4);
            {
                alignas(64) float cur_t[5120];
                for (int t = 0; t < B; ++t) {
                    const float* ip = scr_inpL.data() + (size_t)t * 4 * H;
                    rms_norm(ip, nullptr, scr_flat.data() + (size_t)t * 4 * H, 4 * H, rms_eps);
                    if (il == 0) {
                        rms_norm(ip, L.attn_norm.data(), scr_xn.data() + (size_t)t * H, H, rms_eps);
                    } else {
                        mhc_collapse4(ip, pre_prev[t], cur_t, H);
                        rms_norm(cur_t, L.attn_norm.data(), scr_xn.data() + (size_t)t * H, H, rms_eps);
                    }
                }
            }

            // B. GPU Submit 1: hc_attn_fn + wq_a + wkv -> RMSNorm(qr, kv) -> wq_b in ONE SINGLE SUBMIT!
            const bool gpu_hc_attn = L.hc_attn_fn_vk.valid();
            if (gpu_hc_attn) {
                vk.begin_chain_two_uploads(scr_xn.data(), 0u, (size_t)B * H,
                                           scr_flat.data(), 262144u, (size_t)B * 4 * H);
                vk.record_gemm_op(L.hc_attn_fn_vk, 262144u, 1500000u, (uint32_t)B, (uint32_t)(4 * H), 24u);
            } else {
                vk.begin_chain_opt_upload(scr_xn.data(), 0u, (size_t)B * H);
            }
            vk.record_gemm_op(L.wq_a, 0u, 0u,     (uint32_t)B, (uint32_t)H, (uint32_t)q_lora_rank);
            vk.record_gemm_op(L.wkv,  0u, 65536u, (uint32_t)B, (uint32_t)H, (uint32_t)hd);
            vk.cmd_compute_barrier();
            for (int t = 0; t < B; ++t) {
                vk.record_elem(L.aux_qa_norm_off, (uint32_t)(t * q_lora_rank),
                               1048576u + (uint32_t)(t * q_lora_rank), (uint32_t)q_lora_rank, 3u, rms_eps);
                vk.record_elem(L.aux_kv_norm_off, 65536u + (uint32_t)(t * hd),
                               1114112u + (uint32_t)(t * hd), (uint32_t)hd, 3u, rms_eps);
            }
            vk.cmd_compute_barrier();
            vk.record_gemm_op(L.wq_b, 1048576u, 0u, (uint32_t)B, (uint32_t)q_lora_rank, (uint32_t)(n_head * hd));
            vk.submit_chain_two_reads(0u, (size_t)B * n_head * hd,
                                      1114112u, (size_t)B * hd,
                                      gpu_hc_attn ? 1500000u : 0u,
                                      gpu_hc_attn ? (size_t)B * 24 : 0u);
            if (!gpu_hc_attn) {
                // CPU fallback if hc_attn_fn_vk wasn't uploaded
                for (int t = 0; t < B; ++t) {
                    float mixes[24];
                    const float* fn = scr_flat.data() + (size_t)t * 4 * H;
                    for (int r = 0; r < 24; ++r)
                        mixes[r] = dot_f32((const uint8_t*)(L.hc_attn_fn.data() + (size_t)r * 4 * H), fn, 4 * H);
                    sinkhorn_from_mix(mixes, L.hc_attn_scale, L.hc_attn_base, attn_pre[t], attn_post[t], attn_comb[t]);
                }
            }
            vk.wait_fence();

            const float* io_ptr = (const float*)vk.b_io.mapped;
            const size_t q_floats  = (size_t)B * n_head * hd;
            const size_t kv_floats = (size_t)B * hd;
            std::memcpy(scr_q_all.data(),  io_ptr, q_floats * 4);
            std::memcpy(scr_kv_blk.data(), io_ptr + q_floats, kv_floats * 4);
            if (gpu_hc_attn) {
                const float* amix = io_ptr + q_floats + kv_floats;
                for (int t = 0; t < B; ++t) {
                    sinkhorn_from_mix(amix + (size_t)t * 24, L.hc_attn_scale, L.hc_attn_base,
                                      attn_pre[t], attn_post[t], attn_comb[t]);
                }
            }

            // C. Plain RoPE on kv_blk + 12-thread Non-Causal SWA-128 Block Attention + De-RoPE
            for (int t = 0; t < B; ++t) apply_rope_with_cs(scr_kv_blk.data() + (size_t)t * hd, blk_cos[t], blk_sin[t], true);
            if (write_tentative_kv) {
                for (int t = 0; t < B; ++t) {
                    int sl = (pos0 + t) & (RING_SLOTS - 1);
                    std::memcpy(ring_kv[il].data() + (size_t)sl * hd, scr_kv_blk.data() + (size_t)t * hd, (size_t)hd * 4);
                    if (il == 0) ring_pos[sl] = pos0 + t;
                }
            }
            for (int c = 0; c < n_ctx; ++c) scr_key_ptrs[c] = ring_kv[il].data() + (size_t)scr_ctx_slots[c] * hd;
            for (int t = 0; t < B; ++t)     scr_key_ptrs[n_ctx + t] = scr_kv_blk.data() + (size_t)t * hd;

            const float kq_scale = 1.0f / std::sqrt((float)hd);
            const int total_th = B * n_head;
            const float* const* kp = scr_key_ptrs.data();
            pool.run([&](int tid, int nt) {
                float scores[RING_SLOTS + MAX_BLK];
                for (int idx = tid; idx < total_th; idx += nt) {
                    int t = idx / n_head;
                    int h = idx % n_head;
                    float* qv = scr_q_all.data() + ((size_t)t * n_head + h) * hd;
                    apply_rope_with_cs(qv, blk_cos[t], blk_sin[t], true);

                    float m = L.attn_sinks[h];
                    int k = 0;
                    for (; k + 3 < n_keys; k += 4) {
                        float s0, s1, s2, s3;
                        dot4_f32(qv, kp[k], kp[k + 1], kp[k + 2], kp[k + 3], hd, s0, s1, s2, s3);
                        s0 *= kq_scale; s1 *= kq_scale; s2 *= kq_scale; s3 *= kq_scale;
                        scores[k] = s0; scores[k + 1] = s1; scores[k + 2] = s2; scores[k + 3] = s3;
                        if (s0 > m) m = s0;
                        if (s1 > m) m = s1;
                        if (s2 > m) m = s2;
                        if (s3 > m) m = s3;
                    }
                    for (; k < n_keys; ++k) {
                        float sc = dot_f32((const uint8_t*)kp[k], qv, hd) * kq_scale;
                        scores[k] = sc;
                        if (sc > m) m = sc;
                    }
                    float sum = std::exp(L.attn_sinks[h] - m);
                    for (int j = 0; j < n_keys; ++j) {
                        scores[j] = std::exp(scores[j] - m);
                        sum += scores[j];
                    }
                    float inv_sum = 1.0f / sum;
                    float* ov = scr_attn_out.data() + ((size_t)t * n_head + h) * hd;
                    std::memset(ov, 0, (size_t)hd * 4);
                    for (int j = 0; j < n_keys; ++j) {
                        float w = scores[j] * inv_sum;
                        const float* kv = kp[j];
#if defined(__AVX512F__)
                        __m512 vw = _mm512_set1_ps(w);
                        for (int d = 0; d < hd; d += 16)
                            _mm512_storeu_ps(ov + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(kv + d), _mm512_loadu_ps(ov + d)));
#else
                        for (int d = 0; d < hd; ++d) ov[d] += w * kv[d];
#endif
                    }
                    apply_rope_with_cs(ov, blk_cos[t], blk_sin[t], false);
                }
            });

            // D. GPU Submit 2: 8 x wo_a -> copy Y->X -> wo_b (NO SiLU!)
            vk.begin_chain_opt_upload(scr_attn_out.data(), 0u, (size_t)B * n_head * hd);
            for (int g = 0; g < o_group_count; ++g) {
                vk.record_gemm_op(L.wo_a[g], (uint32_t)(g * grp_dim), (uint32_t)(g * o_lora_rank),
                                  (uint32_t)B, (uint32_t)(n_head * hd), oa_len);
            }
            vk.cmd_compute_barrier();
            vk.record_elem(0u, 0u, 0u, (uint32_t)B * oa_len, 1u);
            vk.cmd_compute_barrier();
            vk.record_gemm_op(L.wo_b, 0u, 0u, (uint32_t)B, oa_len, (uint32_t)H);
            vk.submit_chain(0u, (size_t)B * H);
            vk.wait_fence();

            const float* ao_ptr = (const float*)vk.b_io.mapped;

            // E. Post-Attn mHC + flat_norm + ffn_norm inline (AVX-512, zero thread wakeup!)
            {
                alignas(64) float cur_t[5120];
                for (int t = 0; t < B; ++t) {
                    const float* ao = ao_ptr + (size_t)t * H;
                    const float* rs = scr_res.data() + (size_t)t * 4 * H;
                    float* ip = scr_inpL.data() + (size_t)t * 4 * H;
                    mhc_combine_attn(ao, rs, attn_post[t], attn_comb[t], ip, H);
                    std::memcpy(scr_res.data() + (size_t)t * 4 * H, ip, (size_t)(4 * H) * 4);
                    rms_norm(ip, nullptr, scr_flat.data() + (size_t)t * 4 * H, 4 * H, rms_eps);
                    mhc_collapse4(ip, attn_pre[t], cur_t, H);
                    rms_norm(cur_t, L.ffn_norm.data(), scr_xn.data() + (size_t)t * H, H, rms_eps);
                }
            }

            // Launch GPU Shared Expert + hc_ffn_fn_vk ASYNC while CPU routes + runs MXFP4 K=3 experts!
            const bool gpu_hc_ffn = L.hc_ffn_fn_vk.valid();
            if (gpu_hc_ffn) {
                vk.begin_chain_two_uploads(scr_xn.data(), 0u, (size_t)B * H,
                                           scr_flat.data(), 262144u, (size_t)B * 4 * H);
                vk.record_gemm_op(L.hc_ffn_fn_vk, 262144u, 1500000u, (uint32_t)B, (uint32_t)(4 * H), 24u);
            } else {
                vk.begin_chain_opt_upload(scr_xn.data(), 0u, (size_t)B * H);
            }
            vk.record_gemm_op(L.shexp_gate, 0u, 0u,      (uint32_t)B, (uint32_t)H, (uint32_t)I);
            vk.record_gemm_op(L.shexp_up,   0u, 131072u, (uint32_t)B, (uint32_t)H, (uint32_t)I);
            vk.cmd_compute_barrier();
            vk.record_elem(0u, 131072u, 0u, (uint32_t)(B * I), 0u, sh_lim);
            vk.cmd_compute_barrier();
            vk.record_gemm_op(L.shexp_down, 0u, 0u,      (uint32_t)B, (uint32_t)I, (uint32_t)H);
            if (gpu_hc_ffn) {
                vk.submit_chain_y_slices({{0u, (size_t)B * H}, {1500000u, (size_t)B * 24}});
            } else {
                vk.submit_chain(0u, (size_t)B * H);
            }

            // Parallel 12-thread CPU Router (reads 2.62 MB router ONCE across all B tokens -> ~0.05 ms!)
            pool.run([&](int tid, int nt) {
                int e0 = tid * n_expert / nt;
                int e1 = (tid + 1) * n_expert / nt;
                for (int e = e0; e < e1; ++e) {
                    const float* rw = L.router.data() + (size_t)e * H;
#if defined(__AVX512F__)
                    __m512 acc[MAX_BLK];
                    for (int t = 0; t < B; ++t) acc[t] = _mm512_setzero_ps();
                    int i = 0;
                    for (; i + 16 <= H; i += 16) {
                        __m512 vr = _mm512_loadu_ps(rw + i);
                        for (int t = 0; t < B; ++t)
                            acc[t] = _mm512_fmadd_ps(vr, _mm512_loadu_ps(scr_xn.data() + (size_t)t * H + i), acc[t]);
                    }
                    for (int t = 0; t < B; ++t) {
                        float v = _mm512_reduce_add_ps(acc[t]);
                        for (int j = i; j < H; ++j) v += rw[j] * scr_xn[(size_t)t * H + j];
                        scr_rlogits[(size_t)t * n_expert + e] = v;
                    }
#else
                    for (int t = 0; t < B; ++t)
                        scr_rlogits[(size_t)t * n_expert + e] = dot_f32((const uint8_t*)rw, scr_xn.data() + (size_t)t * H, H);
#endif
                }
            });

            // Select Top-K=3 per token (exact sqrt-softplus + bias + norm * scale=1.5)
            scr_active_eids.clear();
            for (int t = 0; t < B; ++t) {
                const float* rl = scr_rlogits.data() + (size_t)t * n_expert;
                float probs[256], sel_sc[256];
                for (int e = 0; e < n_expert; ++e) {
                    probs[e]  = std::sqrt(softplusf_exact(rl[e]));
                    sel_sc[e] = probs[e] + L.exp_probs_b[e];
                }
                int top_e[8]; float top_w[8]; float w_sum = 0.0f;
                for (int k = 0; k < n_expert_used; ++k) {
                    int best = 0;
                    for (int e = 1; e < n_expert; ++e) if (sel_sc[e] > sel_sc[best]) best = e;
                    top_e[k] = best; top_w[k] = probs[best]; w_sum += top_w[k]; sel_sc[best] = -1e30f;
                }
                float w_mult = expert_weights_norm ? (expert_weights_scale / (w_sum + 1e-20f)) : expert_weights_scale;
                for (int k = 0; k < n_expert_used; ++k) {
                    int eid = top_e[k];
                    if (scr_buckets[eid].empty()) scr_active_eids.push_back(eid);
                    scr_buckets[eid].push_back({t, top_w[k] * w_mult});
                }
            }

            // CPU 12-Thread FUSED 2-barrier Coalesced MXFP4 K=3 MoE (runs concurrently with GPU shexp!)
            std::memset(scr_moe_acc.data(), 0, (size_t)B * H * 4);
            const size_t rbg = row_bytes(L.exp_gate_type, H);
            const size_t rbu = row_bytes(L.exp_up_type,   H);
            const size_t rbd = row_bytes(L.exp_down_type, I);
            scr_e_m_off.clear();
            scr_e_m_off.push_back(0);
            for (int eid : scr_active_eids) {
                scr_e_m_off.push_back(scr_e_m_off.back() + (int)scr_buckets[eid].size());
            }
            const bool gu_mxfp4 = (L.exp_gate_type == GGML_MXFP4 && L.exp_up_type == GGML_MXFP4);
            const bool dn_mxfp4 = (L.exp_down_type == GGML_MXFP4);
            if (!scr_active_eids.empty()) {
                const size_t tot_gu = scr_active_eids.size() * (size_t)I;
                pool.run([&](int tid, int nt) {
                    size_t r0 = (size_t)tid * tot_gu / (size_t)nt;
                    size_t r1 = (size_t)(tid + 1) * tot_gu / (size_t)nt;
                    const float* xs[MAX_BLK];
                    float gs[MAX_BLK], us[MAX_BLK];
                    alignas(64) float wg[5120], wu[5120];
                    for (size_t idx = r0; idx < r1; ++idx) {
                        size_t ai = idx / (size_t)I;
                        int r = (int)(idx % (size_t)I);
                        int eid = scr_active_eids[ai];
                        const auto& bk = scr_buckets[eid];
                        int M = (int)bk.size();
                        int mb = scr_e_m_off[ai];
                        const uint8_t* gp = L.exp_gate_ptr + (size_t)eid * L.exp_gate_stride + (size_t)r * rbg;
                        const uint8_t* up = L.exp_up_ptr   + (size_t)eid * L.exp_up_stride   + (size_t)r * rbu;
                        if (gu_mxfp4) {
                            for (int m = 0; m < M; ++m) xs[m] = scr_xn.data() + (size_t)bk[m].first * H;
                            dot2M_mxfp4(gp, up, xs, M, H, gs, us);
                        } else {
                            dequant_row(gp, L.exp_gate_type, H, wg);
                            dequant_row(up, L.exp_up_type,   H, wu);
                            for (int m = 0; m < M; ++m) {
                                const float* xm = scr_xn.data() + (size_t)bk[m].first * H;
                                gs[m] = dot_f32((const uint8_t*)wg, xm, H);
                                us[m] = dot_f32((const uint8_t*)wu, xm, H);
                            }
                        }
                        for (int m = 0; m < M; ++m) {
                            float gc = std::min(gs[m], exp_lim);
                            float uc = std::max(-exp_lim, std::min(exp_lim, us[m]));
                            scr_exp_h[(size_t)(mb + m) * I + r] = (gc / (1.0f + std::exp(-gc))) * uc;
                        }
                    }
                });

                pool.run([&](int tid, int nt) {
                    int r0 = (tid * H / nt) & ~1;
                    int r1 = ((tid + 1) == nt) ? H : (((tid + 1) * H / nt) & ~1);
                    const float* hs[MAX_BLK];
                    float v0s[MAX_BLK], v1s[MAX_BLK];
                    alignas(64) float wd[2304];
                    for (size_t ai = 0; ai < scr_active_eids.size(); ++ai) {
                        int eid = scr_active_eids[ai];
                        const auto& bk = scr_buckets[eid];
                        int M = (int)bk.size();
                        int mb = scr_e_m_off[ai];
                        const uint8_t* dp = L.exp_down_ptr + (size_t)eid * L.exp_down_stride;
                        if (dn_mxfp4) {
                            for (int m = 0; m < M; ++m) hs[m] = scr_exp_h.data() + (size_t)(mb + m) * I;
                            int r = r0;
                            for (; r + 1 < r1; r += 2) {
                                dot2M_mxfp4(dp + (size_t)r * rbd, dp + (size_t)(r + 1) * rbd, hs, M, I, v0s, v1s);
                                for (int m = 0; m < M; ++m) {
                                    float* acc = scr_moe_acc.data() + (size_t)bk[m].first * H;
                                    float w = bk[m].second;
                                    acc[r]     += w * v0s[m];
                                    acc[r + 1] += w * v1s[m];
                                }
                            }
                            if (r < r1) {
                                for (int m = 0; m < M; ++m) {
                                    scr_moe_acc[(size_t)bk[m].first * H + r] +=
                                        bk[m].second * dot_mxfp4(dp + (size_t)r * rbd, hs[m], I);
                                }
                            }
                        } else {
                            for (int r = r0; r < r1; ++r) {
                                dequant_row(dp + (size_t)r * rbd, L.exp_down_type, I, wd);
                                for (int m = 0; m < M; ++m) {
                                    float v = dot_f32((const uint8_t*)wd, scr_exp_h.data() + (size_t)(mb + m) * I, I);
                                    scr_moe_acc[(size_t)bk[m].first * H + r] += bk[m].second * v;
                                }
                            }
                        }
                    }
                });
            }
            for (int eid : scr_active_eids) scr_buckets[eid].clear();

            // Collect GPU shexp_out + hc_ffn_mix -> Post-FFN mHC inline (AVX-512, zero thread wakeup!)
            if (!gpu_hc_ffn) {
                for (int t = 0; t < B; ++t) {
                    float mixes[24];
                    const float* fn = scr_flat.data() + (size_t)t * 4 * H;
                    for (int r = 0; r < 24; ++r)
                        mixes[r] = dot_f32((const uint8_t*)(L.hc_ffn_fn.data() + (size_t)r * 4 * H), fn, 4 * H);
                    sinkhorn_from_mix(mixes, L.hc_ffn_scale, L.hc_ffn_base, ffn_pre[t], ffn_post[t], ffn_comb[t]);
                    for (int h = 0; h < 4; ++h) pre_prev[t][h] = ffn_pre[t][h];
                }
            }
            vk.wait_fence();
            const float* sh_ptr = (const float*)vk.b_io.mapped;
            if (gpu_hc_ffn) {
                const float* fmix = sh_ptr + (size_t)B * H;
                for (int t = 0; t < B; ++t) {
                    sinkhorn_from_mix(fmix + (size_t)t * 24, L.hc_ffn_scale, L.hc_ffn_base,
                                      ffn_pre[t], ffn_post[t], ffn_comb[t]);
                    for (int h = 0; h < 4; ++h) pre_prev[t][h] = ffn_pre[t][h];
                }
            }
            for (int t = 0; t < B; ++t) {
                mhc_combine_ffn(scr_moe_acc.data() + (size_t)t * H,
                                sh_ptr + (size_t)t * H,
                                scr_res.data() + (size_t)t * 4 * H,
                                ffn_post[t], ffn_comb[t],
                                scr_inpL.data() + (size_t)t * 4 * H, H);
            }
        }

        // 2. Final Collapse (pre-norm -> scr_conf_inp) + output_norm -> scr_out_xn
        for (int t = 0; t < B; ++t) {
            const float* ip = scr_inpL.data() + (size_t)t * 4 * H;
            float* ci = scr_conf_inp.data() + (size_t)t * H;
            mhc_collapse4(ip, pre_prev[t], ci, H);
            rms_norm(ci, output_norm.empty() ? nullptr : output_norm.data(),
                     scr_out_xn.data() + (size_t)t * H, H, rms_eps);
        }

        // 3. Semi-Autoregressive Markov + Confidence Head (i = i_beg .. B - 1)
        // Compute first-token confidence BEFORE submitting target_lm_head -> instant early-exit if low conf,
        // and fuse target_lm_head + FIRST markov_w2 into ONE SINGLE GPU submit!
        const int i_beg = sample_from_anchor ? 0 : 1;
        int prev = anchor_id;
        std::vector<int> drafts;
        drafts.reserve(B);
        if (out_confs) out_confs->clear();
        const size_t w1_rb = row_bytes(markov_w1_type, markov_rank);

        auto eval_conf = [&](int slot, const float* w1_vec) -> float {
            float c_dot = 0.0f;
            if (conf_proj.size() >= (size_t)(H + markov_rank)) {
                c_dot = dot_f32((const uint8_t*)conf_proj.data(), scr_conf_inp.data() + (size_t)slot * H, H)
                      + dot_f32((const uint8_t*)(conf_proj.data() + H), w1_vec, markov_rank);
            } else if (conf_proj.size() >= (size_t)H) {
                c_dot = dot_f32((const uint8_t*)conf_proj.data(), scr_conf_inp.data() + (size_t)slot * H, H);
            }
            if (!conf_proj_b.empty()) c_dot += conf_proj_b[0];
            return sigmoidf_fast(c_dot);
        };

        if (i_beg < B && prev >= 0 && prev < markov_w1_vocab) {
            dequant_row(markov_w1_ptr + (size_t)prev * w1_rb, markov_w1_type, markov_rank, scr_w1_prev.data());
            if (has_confidence_head && !conf_proj.empty()) {
                float conf0 = eval_conf(i_beg, scr_w1_prev.data());
                if (out_confs) out_confs->push_back(conf0);
                if (p_min > 0.0f && conf0 < p_min) {
                    stat_draft_calls++;
                    stat_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    return drafts; // Early exit BEFORE target_lm_head!
                }
            }

            // Fused GPU submit: target_lm_head([B, H] -> b_y[0 .. B*V)) + markov_w2(w1_prev -> b_y[B*V .. (B+1)*V))!
            const size_t total_out_floats = (size_t)(B + 1) * n_vocab;
            const bool can_fuse_m0 = (total_out_floats <= VkDsv41Backend::IO_FLOATS) &&
                                     ((size_t)B * H <= 262144u);
            if (can_fuse_m0) {
                vk.begin_chain_two_uploads(scr_out_xn.data(), 0u, (size_t)B * H,
                                           scr_w1_prev.data(), 262144u, (size_t)markov_rank);
                vk.record_gemm_op(target_lm_head, 0u, 0u, (uint32_t)B, (uint32_t)H, (uint32_t)n_vocab);
                vk.record_gemv_op({markov_w2, 262144u, (uint32_t)((size_t)B * n_vocab), 0u, 1.0f});
                vk.submit_chain(0u, total_out_floats);
                vk.wait_fence();

                const float* io_all = (const float*)vk.b_io.mapped;
                const float* bl0 = io_all + (size_t)i_beg * n_vocab;
                const float* mb0 = io_all + (size_t)B * n_vocab;
                int gi0 = argmax_sum_f32(bl0, mb0, n_vocab);
                drafts.push_back(gi0);
                prev = gi0;

                // Only copy remaining base_logits slots if we will continue drafting!
                if (i_beg + 1 < B && gi0 != eos_id && gi0 != bos_id && prev >= 0 && prev < markov_w1_vocab) {
                    const size_t rem_off = (size_t)(i_beg + 1) * n_vocab;
                    const size_t rem_len = (size_t)(B - i_beg - 1) * n_vocab;
                    std::memcpy(base_logits.data() + rem_off, io_all + rem_off, rem_len * 4);
                } else {
                    stat_draft_calls++;
                    stat_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    return drafts;
                }
            } else {
                vk.begin_chain_opt_upload(scr_out_xn.data(), 0u, (size_t)B * H);
                vk.record_gemm_op(target_lm_head, 0u, 0u, (uint32_t)B, (uint32_t)H, (uint32_t)n_vocab);
                vk.submit_chain(0u, (size_t)B * n_vocab);
                vk.wait_fence();
                std::memcpy(base_logits.data(), vk.b_io.mapped, (size_t)B * n_vocab * 4);

                vk.begin_chain_opt_upload(scr_w1_prev.data(), 0u, (size_t)markov_rank);
                vk.record_gemv_op({markov_w2, 0u, 0u, 0u, 1.0f});
                vk.submit_chain(0u, (size_t)n_vocab);
                vk.wait_fence();
                int gi0 = argmax_sum_f32(base_logits.data() + (size_t)i_beg * n_vocab,
                                         (const float*)vk.b_io.mapped, n_vocab);
                drafts.push_back(gi0);
                prev = gi0;
                if (gi0 == eos_id || gi0 == bos_id) {
                    stat_draft_calls++;
                    stat_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    return drafts;
                }
            }

            // Remaining sequential Markov slots (i = i_beg + 1 .. B - 1) with zero-copy b_io read + AVX-512 argmax!
            for (int i = i_beg + 1; i < B; ++i) {
                if (prev < 0 || prev >= markov_w1_vocab) break;
                dequant_row(markov_w1_ptr + (size_t)prev * w1_rb, markov_w1_type, markov_rank, scr_w1_prev.data());

                if (has_confidence_head && !conf_proj.empty()) {
                    float conf = eval_conf(i, scr_w1_prev.data());
                    if (out_confs) out_confs->push_back(conf);
                    if (p_min > 0.0f && conf < p_min) break;
                }

                // Markov bias on GPU: [129280, 256] BF16 @ w1_prev[256] -> read directly from b_io.mapped!
                vk.begin_chain_opt_upload(scr_w1_prev.data(), 0u, (size_t)markov_rank);
                vk.record_gemv_op({markov_w2, 0u, 0u, 0u, 1.0f});
                vk.submit_chain(0u, (size_t)n_vocab);
                vk.wait_fence();

                int gi = argmax_sum_f32(base_logits.data() + (size_t)i * n_vocab,
                                        (const float*)vk.b_io.mapped, n_vocab);
                drafts.push_back(gi);
                prev = gi;
                if (gi == eos_id || gi == bos_id) break;
            }
        }

        stat_draft_calls++;
        stat_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return drafts;
    }
};

} // namespace orochi::dsv41
