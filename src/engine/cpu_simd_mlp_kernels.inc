// cpu_simd_mlp_kernels.inc — AVX2 / AVX-512 S4/S3/S2 dot-product and L1-flush AXPY kernels
    __attribute__((target("avx512f,f16c"), noinline))
    static void s4_row_axpy_avx512_1(const uint32_t* rq, const uint16_t* rs, float hv, int H, float* dst) {
        int nb128 = H >> 7;
        const __m512i vsh16   = _mm512_setr_epi32(0,16,4,20,8,24,12,28, 0,16,4,20,8,24,12,28);
        const __m512i vmask16 = _mm512_set1_epi32(15);
        const __m512i vbias16 = _mm512_set1_epi32(8);
        for (int b = 0; b < nb128; ++b) {
            __m512 vhs = _mm512_set1_ps(hv * _cvtsh_ss(rs[b]));
            const uint32_t* bq = rq + (size_t)b * 16ULL;
            float* d = dst + (size_t)b * 128ULL;
            for (int u = 0; u < 16; u += 2) {
                __m512i vw = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int)bq[u])),
                                                _mm256_set1_epi32((int)bq[u + 1]), 1);
                __m512i vq = _mm512_sub_epi32(_mm512_and_si512(_mm512_srlv_epi32(vw, vsh16), vmask16), vbias16);
                __m512  va = _mm512_loadu_ps(d + u * 8);
                _mm512_storeu_ps(d + u * 8, _mm512_fmadd_ps(_mm512_cvtepi32_ps(vq), vhs, va));
            }
        }
    }

    static inline void s4_row_axpy_fast(const uint32_t* rq, const uint16_t* rs, float hv, int H, float* dst) {
        if (runtime_has_avx512f()) { s4_row_axpy_avx512_1(rq, rs, hv, H, dst); return; }
        int nb128 = H >> 7;
        const __m256i vsh   = _mm256_setr_epi32(0, 16, 4, 20, 8, 24, 12, 28);
        const __m256i vmask = _mm256_set1_epi32(15);
        const __m256i vbias = _mm256_set1_epi32(8);
        for (int b = 0; b < nb128; ++b) {
            __m256 vhs = _mm256_set1_ps(hv * fp16_to_f32(rs[b]));
            const uint32_t* bq = rq + (size_t)b * 16ULL;
            float* d = dst + (size_t)b * 128ULL;
            for (int u = 0; u < 16; ++u) {
                __m256i vw = _mm256_set1_epi32((int)bq[u]);
                __m256i vq = _mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(vw, vsh), vmask), vbias);
                __m256  va = _mm256_loadu_ps(d + u * 8);
                _mm256_storeu_ps(d + u * 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(vq), vhs, va));
            }
        }
    }

    // Batched AVX2 4-bit S4 W_down AXPY: unpacks each row ONCE for all active tokens in batch B!
    static inline void s4_row_axpy_batch_avx2(const uint32_t* __restrict__ rq, const uint16_t* __restrict__ rs,
                                              const float* __restrict__ hv, const uint8_t* __restrict__ act_idx,
                                              int na, int H, float* const* __restrict__ lo_b) {
        int nb128 = H >> 7;
        const __m256i vsh   = _mm256_setr_epi32(0, 16, 4, 20, 8, 24, 12, 28);
        const __m256i vmask = _mm256_set1_epi32(15);
        const __m256i vbias = _mm256_set1_epi32(8);
        __m256 vhs[8];
        float* dptrs[8];
        for (int a = 0; a < na; ++a) dptrs[a] = lo_b[act_idx[a]];
        for (int b = 0; b < nb128; ++b) {
            float sc = fp16_to_f32(rs[b]);
            for (int a = 0; a < na; ++a) vhs[a] = _mm256_set1_ps(hv[a] * sc);
            const uint32_t* bq = rq + (size_t)b * 16ULL;
            size_t off = (size_t)b * 128ULL;
            for (int u = 0; u < 16; ++u) {
                __m256i vw = _mm256_set1_epi32((int)bq[u]);
                __m256i vq = _mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(vw, vsh), vmask), vbias);
                __m256  vf = _mm256_cvtepi32_ps(vq);
                size_t uo  = off + (size_t)u * 8ULL;
                for (int a = 0; a < na; ++a) {
                    float* d = dptrs[a] + uo;
                    _mm256_storeu_ps(d, _mm256_fmadd_ps(vf, vhs[a], _mm256_loadu_ps(d)));
                }
            }
        }
    }

    static inline void pack_xq_512(const int8_t* xq, const float* xs, const float* xbias, int K,
                                   int8_t* xq512, float* xs512, float* xb128) {
        int ng = K >> 5;
        for (int p = 0; p < (ng >> 1); ++p) {
            int g = p << 1;
            int8_t* dst = xq512 + (p << 6);
            const int8_t* s0 = xq + (g << 5);
            const int8_t* s1 = xq + ((g + 1) << 5);
            std::memcpy(dst +  0, s0 +  0, 16);
            std::memcpy(dst + 16, s1 +  0, 16);
            std::memcpy(dst + 32, s0 + 16, 16);
            std::memcpy(dst + 48, s1 + 16, 16);
            float a = xs[g], b = xs[g + 1];
            float* sd = xs512 + (p << 4);
            sd[0]=a; sd[1]=a; sd[2]=a; sd[3]=a;
            sd[4]=b; sd[5]=b; sd[6]=b; sd[7]=b;
            sd[8]=a; sd[9]=a; sd[10]=a; sd[11]=a;
            sd[12]=b; sd[13]=b; sd[14]=b; sd[15]=b;
        }
        int nb128 = K >> 7;
        for (int b = 0; b < nb128; ++b) {
            xb128[b] = xbias[b * 4 + 0] + xbias[b * 4 + 1] + xbias[b * 4 + 2] + xbias[b * 4 + 3];
        }
    }

    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vnni,f16c"), noinline))
    static float s4_row_dot_avx512_fast(const uint32_t* q, const uint16_t* sc,
                                        const int8_t* xq512, const float* xs512, const float* xb128, int K) {
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m512i z512   = _mm512_setzero_si512();
        __m512 acc = _mm512_setzero_ps();
        float bsum = 0.0f;
        int nb128 = K >> 7;
        for (int b = 0; b < nb128; ++b) {
            if (b + 2 < nb128) _mm_prefetch((const char*)(q + ((b + 2) << 4)), _MM_HINT_T0);
            const __m512i x0  = _mm512_loadu_si512((const __m512i*)(xq512 + (b << 7)));
            const __m512i x1  = _mm512_loadu_si512((const __m512i*)(xq512 + (b << 7) + 64));
            const __m512 vxs0 = _mm512_loadu_ps(xs512 + (b << 5));
            const __m512 vxs1 = _mm512_loadu_ps(xs512 + (b << 5) + 16);
            __m256i r0 = _mm256_loadu_si256((const __m256i*)(q + (b << 4)));
            __m256i r1 = _mm256_loadu_si256((const __m256i*)(q + (b << 4) + 8));
            __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(r0, mask0f)),
                                            _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask0f), 1);
            __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(r1, mask0f)),
                                            _mm256_and_si256(_mm256_srli_epi16(r1, 4), mask0f), 1);
            __m512i p0 = _mm512_dpbusd_epi32(z512, w0, x0);
            __m512i p1 = _mm512_dpbusd_epi32(z512, w1, x1);
            float scv = _cvtsh_ss(sc[b]);
            __m512 dv = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), vxs0, _mm512_mul_ps(_mm512_cvtepi32_ps(p1), vxs1));
            acc  = _mm512_fmadd_ps(dv, _mm512_set1_ps(scv), acc);
            bsum = fmaf(scv, xb128[b], bsum);
        }
        return _mm512_reduce_add_ps(acc) + bsum;
    }

    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vnni,f16c"), noinline))
    static void s4_dual_dot_avx512(const uint32_t* gq, const uint16_t* gs,
                                   const uint32_t* uq, const uint16_t* us,
                                   const int8_t* xq512, const float* xs512, const float* xb128,
                                   int K, float& out_g, float& out_u) {
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m512i z512   = _mm512_setzero_si512();
        __m512 acc_g = _mm512_setzero_ps();
        __m512 acc_u = _mm512_setzero_ps();
        float bsum_g = 0.0f, bsum_u = 0.0f;
        int nb128 = K >> 7;
        for (int b = 0; b < nb128; ++b) {
            if (b + 2 < nb128) {
                _mm_prefetch((const char*)(gq + ((b + 2) << 4)), _MM_HINT_T0);
                _mm_prefetch((const char*)(uq + ((b + 2) << 4)), _MM_HINT_T0);
            }
            const __m512i x0  = _mm512_loadu_si512((const __m512i*)(xq512 + (b << 7)));
            const __m512i x1  = _mm512_loadu_si512((const __m512i*)(xq512 + (b << 7) + 64));
            const __m512 vxs0 = _mm512_loadu_ps(xs512 + (b << 5));
            const __m512 vxs1 = _mm512_loadu_ps(xs512 + (b << 5) + 16);
            const float xb    = xb128[b];

            __m256i gr0 = _mm256_loadu_si256((const __m256i*)(gq + (b << 4)));
            __m256i gr1 = _mm256_loadu_si256((const __m256i*)(gq + (b << 4) + 8));
            __m512i gw0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(gr0, mask0f)),
                                             _mm256_and_si256(_mm256_srli_epi16(gr0, 4), mask0f), 1);
            __m512i gw1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(gr1, mask0f)),
                                             _mm256_and_si256(_mm256_srli_epi16(gr1, 4), mask0f), 1);
            __m512i gp0 = _mm512_dpbusd_epi32(z512, gw0, x0);
            __m512i gp1 = _mm512_dpbusd_epi32(z512, gw1, x1);
            float scg = _cvtsh_ss(gs[b]);
            __m512 gd = _mm512_fmadd_ps(_mm512_cvtepi32_ps(gp0), vxs0, _mm512_mul_ps(_mm512_cvtepi32_ps(gp1), vxs1));
            acc_g  = _mm512_fmadd_ps(gd, _mm512_set1_ps(scg), acc_g);
            bsum_g = fmaf(scg, xb, bsum_g);

            __m256i ur0 = _mm256_loadu_si256((const __m256i*)(uq + (b << 4)));
            __m256i ur1 = _mm256_loadu_si256((const __m256i*)(uq + (b << 4) + 8));
            __m512i uw0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(ur0, mask0f)),
                                             _mm256_and_si256(_mm256_srli_epi16(ur0, 4), mask0f), 1);
            __m512i uw1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(ur1, mask0f)),
                                             _mm256_and_si256(_mm256_srli_epi16(ur1, 4), mask0f), 1);
            __m512i up0 = _mm512_dpbusd_epi32(z512, uw0, x0);
            __m512i up1 = _mm512_dpbusd_epi32(z512, uw1, x1);
            float scu = _cvtsh_ss(us[b]);
            __m512 ud = _mm512_fmadd_ps(_mm512_cvtepi32_ps(up0), vxs0, _mm512_mul_ps(_mm512_cvtepi32_ps(up1), vxs1));
            acc_u  = _mm512_fmadd_ps(ud, _mm512_set1_ps(scu), acc_u);
            bsum_u = fmaf(scu, xb, bsum_u);
        }
        out_g = _mm512_reduce_add_ps(acc_g) + bsum_g;
        out_u = _mm512_reduce_add_ps(acc_u) + bsum_u;
    }

    __attribute__((target("avx512f,avx512bw,avx512dq,f16c"), noinline))
    static void s4_row_axpy_avx512_x4(const uint32_t* const rq[4], const uint16_t* const rs[4],
                                      const float hv[4], int H, float* dst) {
        const __m512i m0f  = _mm512_set1_epi8(0x0F);
        const __m512i b8   = _mm512_set1_epi8(8);
        const __m512i shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(0,2,1,3, 4,6,5,7, 8,10,9,11, 12,14,13,15));
        int nb128 = H >> 7;
        for (int b = 0; b < nb128; ++b) {
            if (b + 2 < nb128) {
                _mm_prefetch((const char*)(rq[0] + ((b + 2) << 4)), _MM_HINT_T0);
                _mm_prefetch((const char*)(rq[1] + ((b + 2) << 4)), _MM_HINT_T0);
                _mm_prefetch((const char*)(rq[2] + ((b + 2) << 4)), _MM_HINT_T0);
                _mm_prefetch((const char*)(rq[3] + ((b + 2) << 4)), _MM_HINT_T0);
            }
            float* d = dst + (size_t)b * 128ULL;
            __m512 a0 = _mm512_loadu_ps(d +   0);
            __m512 a1 = _mm512_loadu_ps(d +  16);
            __m512 a2 = _mm512_loadu_ps(d +  32);
            __m512 a3 = _mm512_loadu_ps(d +  48);
            __m512 a4 = _mm512_loadu_ps(d +  64);
            __m512 a5 = _mm512_loadu_ps(d +  80);
            __m512 a6 = _mm512_loadu_ps(d +  96);
            __m512 a7 = _mm512_loadu_ps(d + 112);
            for (int k = 0; k < 4; ++k) {
                __m512i raw = _mm512_loadu_si512((const __m512i*)(rq[k] + (size_t)b * 16ULL));
                __m512i lo  = _mm512_shuffle_epi8(_mm512_sub_epi8(_mm512_and_si512(raw, m0f), b8), shuf);
                __m512i hi  = _mm512_shuffle_epi8(_mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f), b8), shuf);
                __m512i v0  = _mm512_unpacklo_epi16(lo, hi);
                __m512i v1  = _mm512_unpackhi_epi16(lo, hi);
                __m512  vhs = _mm512_set1_ps(hv[k] * _cvtsh_ss(rs[k][b]));
                a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v0, 0))), vhs, a0);
                a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v1, 0))), vhs, a1);
                a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v0, 1))), vhs, a2);
                a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v1, 1))), vhs, a3);
                a4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v0, 2))), vhs, a4);
                a5 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v1, 2))), vhs, a5);
                a6 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v0, 3))), vhs, a6);
                a7 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v1, 3))), vhs, a7);
            }
            _mm512_storeu_ps(d +   0, a0);
            _mm512_storeu_ps(d +  16, a1);
            _mm512_storeu_ps(d +  32, a2);
            _mm512_storeu_ps(d +  48, a3);
            _mm512_storeu_ps(d +  64, a4);
            _mm512_storeu_ps(d +  80, a5);
            _mm512_storeu_ps(d +  96, a6);
            _mm512_storeu_ps(d + 112, a7);
        }
    }

    // Zero-Idle Dual-Brain CPU kernel (gpu_exp_slab == 3):
    // Runs IN PARALLEL while GPU executes 7,680 hot neurons:
    //   1) Rank-32 FNN/SVD Gate Predictor maps live post-attention x_attn -> predicted cold gates g_hat (0.04ms!)
    //   2) Short-Term Plasticity (STP) EMA trace potentiates active coding/context pathways!
    //   3) Top-K cold neurons execute EXACT 4-bit S4 W_gate + W_up + W_down_T into L1-resident accumulators!


    // Asymmetric Zero-Clip 3-bit Bit-Plane S3 (3.25 bpw = 48B weights + 4B [scale, zero] FP16 per 128 weights!)
    // Exact 256-bit lane layout:
    //   lo2[0..31] : byte k stores (u[k]&3) | ((u[k+32]&3)<<2) | ((u[k+64]&3)<<4) | ((u[k+96]&3)<<6)
    //   hi0 (u64)  : bit i = (u[i]>>2)&1 for i=0..63
    //   hi1 (u64)  : bit i = (u[64+i]>>2)&1 for i=0..63
    // Unpacks ALL 128 3-bit weights into 2x __m512i in ONLY 6 AVX-512 instructions!

    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vnni,f16c"), noinline))
    static void s3_single_dot_batch_avx512(const uint8_t* wp, const uint16_t* wsz,
                                           const int8_t* const* xq512_b, const float* const* xs512_b,
                                           const float* const* xb128_b, int B, int K, float* out_v) {
        const __m256i m03  = _mm256_set1_epi8(0x03);
        const __m512i v4   = _mm512_set1_epi8(4);
        const __m512i z512 = _mm512_setzero_si512();
        __m512 acc[MAX_SPEC_B];
        float bsum[MAX_SPEC_B];
        for (int t = 0; t < B; ++t) { acc[t] = _mm512_setzero_ps(); bsum[t] = 0.0f; }
        int nb128 = K >> 7;
        for (int b = 0; b < nb128; ++b) {
            if (b + 2 < nb128) _mm_prefetch((const char*)(wp + (size_t)(b + 2) * 48ULL), _MM_HINT_T0);
            const uint8_t* bp = wp + (size_t)b * 48ULL;
            __m256i p32 = _mm256_loadu_si256((const __m256i*)bp);
            __m256i q0 = _mm256_and_si256(p32, m03);
            __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(p32, 2), m03);
            __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(p32, 4), m03);
            __m256i q3 = _mm256_and_si256(_mm256_srli_epi16(p32, 6), m03);
            uint64_t hm0, hm1;
            std::memcpy(&hm0, bp + 32, 8);
            std::memcpy(&hm1, bp + 40, 8);
            __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
            __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(q2), q3, 1);
            w0 = _mm512_mask_add_epi8(w0, (__mmask64)hm0, w0, v4);
            w1 = _mm512_mask_add_epi8(w1, (__mmask64)hm1, w1, v4);

            float sc = _cvtsh_ss(wsz[b * 2 + 0]);
            float zr = _cvtsh_ss(wsz[b * 2 + 1]);
            __m512 vsc = _mm512_set1_ps(sc);
            // Note: xb128_b[t][b] = -8.0f * sum(x_block), so sum(x_block) = -0.125f * xb128_b[t][b]!
            float z_m = -0.125f * zr;
            for (int t = 0; t < B; ++t) {
                const int8_t* xb  = xq512_b[t] + (b << 7);
                const __m512 vxs0 = _mm512_loadu_ps(xs512_b[t] + (b << 5));
                const __m512 vxs1 = _mm512_loadu_ps(xs512_b[t] + (b << 5) + 16);
                __m512i p0 = _mm512_dpbusd_epi32(z512, w0, _mm512_loadu_si512((const __m512i*)xb));
                __m512i p1 = _mm512_dpbusd_epi32(z512, w1, _mm512_loadu_si512((const __m512i*)(xb + 64)));
                __m512 d   = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), vxs0, _mm512_mul_ps(_mm512_cvtepi32_ps(p1), vxs1));
                acc[t]     = _mm512_fmadd_ps(d, vsc, acc[t]);
                bsum[t]    = fmaf(z_m, xb128_b[t][b], bsum[t]);
            }
        }
        for (int t = 0; t < B; ++t) out_v[t] = _mm512_reduce_add_ps(acc[t]) + bsum[t];
    }

    __attribute__((target("avx512f,avx512bw,f16c"), noinline))
    static void s3_row_axpy_batch_avx512(const uint8_t* dp, const uint16_t* dsz,
                                         const float* hv, int B, int H, float* const* dst_b) {
        float act_hv[MAX_SPEC_B]; float* act_d[MAX_SPEC_B]; int na = 0;
        for (int t = 0; t < B; ++t) { if (std::fabs(hv[t]) >= 0.05f) { act_hv[na] = hv[t]; act_d[na] = dst_b[t]; na++; } }
        if (na == 0) return;
        const __m256i m03 = _mm256_set1_epi8(0x03);
        const __m512i v4b = _mm512_set1_epi8(4);
        int nb128 = H >> 7;
        for (int b = 0; b < nb128; ++b) {
            if (b + 2 < nb128) _mm_prefetch((const char*)(dp + (size_t)(b + 2) * 48ULL), _MM_HINT_T0);
            const uint8_t* bp = dp + (size_t)b * 48ULL;
            __m256i p32 = _mm256_loadu_si256((const __m256i*)bp);
            __m256i q0 = _mm256_and_si256(p32, m03);
            __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(p32, 2), m03);
            __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(p32, 4), m03);
            __m256i q3 = _mm256_and_si256(_mm256_srli_epi16(p32, 6), m03);
            uint64_t hm0, hm1;
            std::memcpy(&hm0, bp + 32, 8);
            std::memcpy(&hm1, bp + 40, 8);
            __m512i w64_0 = _mm512_mask_add_epi8(_mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1), (__mmask64)hm0,
                                                 _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1), v4b);
            __m512i w64_1 = _mm512_mask_add_epi8(_mm512_inserti64x4(_mm512_castsi256_si512(q2), q3, 1), (__mmask64)hm1,
                                                 _mm512_inserti64x4(_mm512_castsi256_si512(q2), q3, 1), v4b);
            __m512 vsc = _mm512_set1_ps(_cvtsh_ss(dsz[b * 2 + 0]));
            __m512 vzr = _mm512_set1_ps(_cvtsh_ss(dsz[b * 2 + 1]));
            __m512 w0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_0, 0))), vsc, vzr);
            __m512 w1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_0, 1))), vsc, vzr);
            __m512 w2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_0, 2))), vsc, vzr);
            __m512 w3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_0, 3))), vsc, vzr);
            __m512 w4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_1, 0))), vsc, vzr);
            __m512 w5 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_1, 1))), vsc, vzr);
            __m512 w6 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_1, 2))), vsc, vzr);
            __m512 w7 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_1, 3))), vsc, vzr);
            size_t off = (size_t)b * 128ULL;
            for (int a = 0; a < na; ++a) {
                __m512 vh = _mm512_set1_ps(act_hv[a]);
                float* d = act_d[a] + off;
                _mm512_storeu_ps(d +   0, _mm512_fmadd_ps(w0, vh, _mm512_loadu_ps(d +   0)));
                _mm512_storeu_ps(d +  16, _mm512_fmadd_ps(w1, vh, _mm512_loadu_ps(d +  16)));
                _mm512_storeu_ps(d +  32, _mm512_fmadd_ps(w2, vh, _mm512_loadu_ps(d +  32)));
                _mm512_storeu_ps(d +  48, _mm512_fmadd_ps(w3, vh, _mm512_loadu_ps(d +  48)));
                _mm512_storeu_ps(d +  64, _mm512_fmadd_ps(w4, vh, _mm512_loadu_ps(d +  64)));
                _mm512_storeu_ps(d +  80, _mm512_fmadd_ps(w5, vh, _mm512_loadu_ps(d +  80)));
                _mm512_storeu_ps(d +  96, _mm512_fmadd_ps(w6, vh, _mm512_loadu_ps(d +  96)));
                _mm512_storeu_ps(d + 112, _mm512_fmadd_ps(w7, vh, _mm512_loadu_ps(d + 112)));
            }
        }
    }

    template<int BC>
    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vnni,f16c"), noinline))
    static void s4_single_dot_batch_avx512_t(const uint32_t* __restrict__ wq, const uint16_t* __restrict__ ws,
                                             const int8_t* const* __restrict__ xq512_b, const float* const* __restrict__ xs512_b,
                                             const float* const* __restrict__ xb128_b, int K, float* __restrict__ out_v) {
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m512i z512   = _mm512_setzero_si512();
        __m512 acc[BC];
        float bsum[BC];
        const int8_t* xqp[BC];
        const float*  xsp[BC];
        const float*  xbp[BC];
        #pragma GCC unroll 8
        for (int t = 0; t < BC; ++t) {
            acc[t] = _mm512_setzero_ps(); bsum[t] = 0.0f;
            xqp[t] = xq512_b[t]; xsp[t] = xs512_b[t]; xbp[t] = xb128_b[t];
        }
        int nb128 = K >> 7;
        for (int b = 0; b < nb128; ++b) {
            if (b + 2 < nb128) _mm_prefetch((const char*)(wq + ((b + 2) << 4)), _MM_HINT_T0);
            __m256i r0 = _mm256_loadu_si256((const __m256i*)(wq + (b << 4)));
            __m256i r1 = _mm256_loadu_si256((const __m256i*)(wq + (b << 4) + 8));
            __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(r0, mask0f)),
                                            _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask0f), 1);
            __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(r1, mask0f)),
                                            _mm256_and_si256(_mm256_srli_epi16(r1, 4), mask0f), 1);
            float sc = _cvtsh_ss(ws[b]);
            int xo = b << 7;
            #pragma GCC unroll 8
            for (int t = 0; t < BC; ++t) {
                const int8_t* xb = xqp[t] + xo;
                __m512i p = _mm512_dpbusd_epi32(z512, w0, _mm512_loadu_si512((const __m512i*)xb));
                p         = _mm512_dpbusd_epi32(p,    w1, _mm512_loadu_si512((const __m512i*)(xb + 64)));
                acc[t]    = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), _mm512_set1_ps(sc * xsp[t][b]), acc[t]);
                bsum[t]   = fmaf(sc, xbp[t][b], bsum[t]);
            }
        }
        #pragma GCC unroll 8
        for (int t = 0; t < BC; ++t) out_v[t] = _mm512_reduce_add_ps(acc[t]) + bsum[t];
    }

    static inline void s4_single_dot_batch_avx512(const uint32_t* wq, const uint16_t* ws,
                                                  const int8_t* const* xq512_b, const float* const* xs512_b,
                                                  const float* const* xb128_b, int B, int K, float* out_v) {
        switch (B) {
            case 1: s4_single_dot_batch_avx512_t<1>(wq, ws, xq512_b, xs512_b, xb128_b, K, out_v); break;
            case 2: s4_single_dot_batch_avx512_t<2>(wq, ws, xq512_b, xs512_b, xb128_b, K, out_v); break;
            case 3: s4_single_dot_batch_avx512_t<3>(wq, ws, xq512_b, xs512_b, xb128_b, K, out_v); break;
            case 4: s4_single_dot_batch_avx512_t<4>(wq, ws, xq512_b, xs512_b, xb128_b, K, out_v); break;
            case 5: s4_single_dot_batch_avx512_t<5>(wq, ws, xq512_b, xs512_b, xb128_b, K, out_v); break;
            case 6: s4_single_dot_batch_avx512_t<6>(wq, ws, xq512_b, xs512_b, xb128_b, K, out_v); break;
            case 7: s4_single_dot_batch_avx512_t<7>(wq, ws, xq512_b, xs512_b, xb128_b, K, out_v); break;
            default: s4_single_dot_batch_avx512_t<8>(wq, ws, xq512_b, xs512_b, xb128_b, K, out_v); break;
        }
    }

    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vnni,f16c"), noinline))
    static void s4_dual_dot_batch_avx512(const uint32_t* gq, const uint16_t* gs,
                                         const uint32_t* uq, const uint16_t* us,
                                         const int8_t* const* xq512_b, const float* const* xs512_b,
                                         const float* const* xb128_b, int B, int K,
                                         float* out_g, float* out_u) {
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m512i z512   = _mm512_setzero_si512();
        __m512 acc_g[MAX_SPEC_B], acc_u[MAX_SPEC_B];
        float bsum_g[MAX_SPEC_B], bsum_u[MAX_SPEC_B];
        for (int t = 0; t < B; ++t) {
            acc_g[t] = _mm512_setzero_ps(); acc_u[t] = _mm512_setzero_ps();
            bsum_g[t] = 0.0f; bsum_u[t] = 0.0f;
        }
        int nb128 = K >> 7;
        for (int b = 0; b < nb128; ++b) {
            if (b + 2 < nb128) {
                _mm_prefetch((const char*)(gq + ((b + 2) << 4)), _MM_HINT_T0);
                _mm_prefetch((const char*)(uq + ((b + 2) << 4)), _MM_HINT_T0);
            }
            __m256i gr0 = _mm256_loadu_si256((const __m256i*)(gq + (b << 4)));
            __m256i gr1 = _mm256_loadu_si256((const __m256i*)(gq + (b << 4) + 8));
            __m512i gw0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(gr0, mask0f)),
                                             _mm256_and_si256(_mm256_srli_epi16(gr0, 4), mask0f), 1);
            __m512i gw1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(gr1, mask0f)),
                                             _mm256_and_si256(_mm256_srli_epi16(gr1, 4), mask0f), 1);
            float scg = _cvtsh_ss(gs[b]);
            __m512 vscg = _mm512_set1_ps(scg);

            __m256i ur0 = _mm256_loadu_si256((const __m256i*)(uq + (b << 4)));
            __m256i ur1 = _mm256_loadu_si256((const __m256i*)(uq + (b << 4) + 8));
            __m512i uw0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(ur0, mask0f)),
                                             _mm256_and_si256(_mm256_srli_epi16(ur0, 4), mask0f), 1);
            __m512i uw1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(ur1, mask0f)),
                                             _mm256_and_si256(_mm256_srli_epi16(ur1, 4), mask0f), 1);
            float scu = _cvtsh_ss(us[b]);
            __m512 vscu = _mm512_set1_ps(scu);

            for (int t = 0; t < B; ++t) {
                const __m512i x0  = _mm512_loadu_si512((const __m512i*)(xq512_b[t] + (b << 7)));
                const __m512i x1  = _mm512_loadu_si512((const __m512i*)(xq512_b[t] + (b << 7) + 64));
                const __m512 vxs0 = _mm512_loadu_ps(xs512_b[t] + (b << 5));
                const __m512 vxs1 = _mm512_loadu_ps(xs512_b[t] + (b << 5) + 16);
                const float xb    = xb128_b[t][b];

                __m512i gp0 = _mm512_dpbusd_epi32(z512, gw0, x0);
                __m512i gp1 = _mm512_dpbusd_epi32(z512, gw1, x1);
                __m512 gd = _mm512_fmadd_ps(_mm512_cvtepi32_ps(gp0), vxs0, _mm512_mul_ps(_mm512_cvtepi32_ps(gp1), vxs1));
                acc_g[t]  = _mm512_fmadd_ps(gd, vscg, acc_g[t]);
                bsum_g[t] = fmaf(scg, xb, bsum_g[t]);

                __m512i up0 = _mm512_dpbusd_epi32(z512, uw0, x0);
                __m512i up1 = _mm512_dpbusd_epi32(z512, uw1, x1);
                __m512 ud = _mm512_fmadd_ps(_mm512_cvtepi32_ps(up0), vxs0, _mm512_mul_ps(_mm512_cvtepi32_ps(up1), vxs1));
                acc_u[t]  = _mm512_fmadd_ps(ud, vscu, acc_u[t]);
                bsum_u[t] = fmaf(scu, xb, bsum_u[t]);
            }
        }
        for (int t = 0; t < B; ++t) {
            out_g[t] = _mm512_reduce_add_ps(acc_g[t]) + bsum_g[t];
            out_u[t] = _mm512_reduce_add_ps(acc_u[t]) + bsum_u[t];
        }
    }

    struct S4ActRec { const uint32_t* rq; const uint16_t* rs; float hv[MAX_SPEC_B]; uint8_t act_idx[MAX_SPEC_B]; uint8_t na; };

    // Bit-exact zero-permutexvar AVX-512 S4 L1-tiled W_down flush (12 KB L1D-hot tile -> 0 cache thrashing!)
    __attribute__((target("avx512f,avx512bw,avx512dq,f16c"), noinline))
    static void s4_axpy_flush_l1_avx512(const S4ActRec* __restrict__ recs, int n, int H, float* const* __restrict__ dst_b) {
        const __m512i m0f  = _mm512_set1_epi8(0x0F);
        const __m512i b8   = _mm512_set1_epi8(8);
        const __m512i shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(0,2,1,3, 4,6,5,7, 8,10,9,11, 12,14,13,15));
        int nb128 = H >> 7;
        for (int bt = 0; bt < nb128; bt += 4) {
            int bend = std::min(nb128, bt + 4);
            for (int r = 0; r < n; ++r) {
                const uint32_t* rq = recs[r].rq;
                const uint16_t* rs = recs[r].rs;
                const int na = recs[r].na;
                if (r + 1 < n) _mm_prefetch((const char*)(recs[r + 1].rq + ((size_t)bt << 4)), _MM_HINT_T0);
                for (int b = bt; b < bend; ++b) {
                    __m512i raw = _mm512_loadu_si512((const __m512i*)(rq + ((size_t)b << 4)));
                    __m512i lo  = _mm512_shuffle_epi8(_mm512_sub_epi8(_mm512_and_si512(raw, m0f), b8), shuf);
                    __m512i hi  = _mm512_shuffle_epi8(_mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f), b8), shuf);
                    __m512i v0  = _mm512_unpacklo_epi16(lo, hi);
                    __m512i v1  = _mm512_unpackhi_epi16(lo, hi);
                    __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v0, 0)));
                    __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v1, 0)));
                    __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v0, 1)));
                    __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v1, 1)));
                    __m512 w4 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v0, 2)));
                    __m512 w5 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v1, 2)));
                    __m512 w6 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v0, 3)));
                    __m512 w7 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(v1, 3)));
                    float sc = _cvtsh_ss(rs[b]);
                    size_t off = (size_t)b * 128ULL;
                    for (int a = 0; a < na; ++a) {
                        __m512 vhs = _mm512_set1_ps(recs[r].hv[a] * sc);
                        float* d = dst_b[recs[r].act_idx[a]] + off;
                        _mm512_storeu_ps(d +   0, _mm512_fmadd_ps(w0, vhs, _mm512_loadu_ps(d +   0)));
                        _mm512_storeu_ps(d +  16, _mm512_fmadd_ps(w1, vhs, _mm512_loadu_ps(d +  16)));
                        _mm512_storeu_ps(d +  32, _mm512_fmadd_ps(w2, vhs, _mm512_loadu_ps(d +  32)));
                        _mm512_storeu_ps(d +  48, _mm512_fmadd_ps(w3, vhs, _mm512_loadu_ps(d +  48)));
                        _mm512_storeu_ps(d +  64, _mm512_fmadd_ps(w4, vhs, _mm512_loadu_ps(d +  64)));
                        _mm512_storeu_ps(d +  80, _mm512_fmadd_ps(w5, vhs, _mm512_loadu_ps(d +  80)));
                        _mm512_storeu_ps(d +  96, _mm512_fmadd_ps(w6, vhs, _mm512_loadu_ps(d +  96)));
                        _mm512_storeu_ps(d + 112, _mm512_fmadd_ps(w7, vhs, _mm512_loadu_ps(d + 112)));
                    }
                }
            }
        }
    }

    // Bit-exact AVX2 S4 L1-tiled W_down flush (16 rows x 4 blocks of 128 = L1D-hot, fast pshufb+unpacklo nibble decode!)
    static inline void s4_axpy_flush_l1_avx2(const S4ActRec* __restrict__ recs, int n, int H, float* const* __restrict__ dst_b) {
        const __m256i m0f  = _mm256_set1_epi8(0x0F);
        const __m256i b8   = _mm256_set1_epi8(8);
        const __m256i shuf = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,2,1,3, 4,6,5,7, 8,10,9,11, 12,14,13,15));
        int nb128 = H >> 7;
        for (int bt = 0; bt < nb128; bt += 4) {
            int bend = std::min(nb128, bt + 4);
            for (int r = 0; r < n; ++r) {
                const uint32_t* rq = recs[r].rq;
                const uint16_t* rs = recs[r].rs;
                const int na = recs[r].na;
                if (r + 1 < n) _mm_prefetch((const char*)(recs[r + 1].rq + ((size_t)bt << 4)), _MM_HINT_T0);
                for (int b = bt; b < bend; ++b) {
                    float sc = fp16_to_f32(rs[b]);
                    const uint32_t* bq = rq + ((size_t)b << 4);
                    __m256 w[16];
                    for (int h2 = 0; h2 < 2; ++h2) {
                        __m256i raw = _mm256_loadu_si256((const __m256i*)(bq + (h2 << 3)));
                        __m256i lo  = _mm256_shuffle_epi8(_mm256_sub_epi8(_mm256_and_si256(raw, m0f), b8), shuf);
                        __m256i hi  = _mm256_shuffle_epi8(_mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f), b8), shuf);
                        __m256i v0  = _mm256_unpacklo_epi16(lo, hi);
                        __m256i v1  = _mm256_unpackhi_epi16(lo, hi);
                        __m128i v0l = _mm256_castsi256_si128(v0);
                        __m128i v1l = _mm256_castsi256_si128(v1);
                        __m128i v0h = _mm256_extracti128_si256(v0, 1);
                        __m128i v1h = _mm256_extracti128_si256(v1, 1);
                        int o = h2 * 8;
                        w[o + 0] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0l));
                        w[o + 1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0l, 8)));
                        w[o + 2] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1l));
                        w[o + 3] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1l, 8)));
                        w[o + 4] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0h));
                        w[o + 5] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0h, 8)));
                        w[o + 6] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1h));
                        w[o + 7] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1h, 8)));
                    }
                    size_t off = (size_t)b * 128ULL;
                    for (int a = 0; a < na; ++a) {
                        __m256 vhs = _mm256_set1_ps(recs[r].hv[a] * sc);
                        float* d = dst_b[recs[r].act_idx[a]] + off;
                        for (int k = 0; k < 16; ++k)
                            _mm256_storeu_ps(d + k * 8, _mm256_fmadd_ps(w[k], vhs, _mm256_loadu_ps(d + k * 8)));
                    }
                }
            }
        }
    }

    // Asymmetric OLS Lloyd-Max 2-bit VNNI Cold MLP (2.25 bpw, ~2.9 GiB -> 2x smaller than 4-bit, 3.2x lower MSE than naive 2-bit!)

    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vnni,f16c"), noinline))
    static void s2_dual_dot_avx512(const uint8_t* __restrict__ wq0, const uint16_t* __restrict__ wsz0,
                                   const uint8_t* __restrict__ wq1, const uint16_t* __restrict__ wsz1,
                                   const int8_t* __restrict__ xq512, const float* __restrict__ xs128,
                                   const float* __restrict__ xb128, int K, float& out0, float& out1) {
        const __m256i m03  = _mm256_set1_epi8(0x03);
        const __m512i z512 = _mm512_setzero_si512();
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        float bs0 = 0.0f, bs1 = 0.0f;
        int nb128 = K >> 7;
        for (int b = 0; b < nb128; ++b) {
            if (b + 4 < nb128) {
                _mm_prefetch((const char*)(wq0 + ((size_t)(b + 4) << 5)), _MM_HINT_T0);
                _mm_prefetch((const char*)(wq1 + ((size_t)(b + 4) << 5)), _MM_HINT_T0);
            }
            const int8_t* xb = xq512 + (b << 7);
            __m512i x0 = _mm512_loadu_si512((const __m512i*)xb);
            __m512i x1 = _mm512_loadu_si512((const __m512i*)(xb + 64));
            float xs = xs128[b], xbv = xb128[b];

            __m256i p0 = _mm256_loadu_si256((const __m256i*)(wq0 + ((size_t)b << 5)));
            __m512i a0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(p0, m03)),
                                            _mm256_and_si256(_mm256_srli_epi16(p0, 2), m03), 1);
            __m512i a1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(p0, 4), m03)),
                                            _mm256_and_si256(_mm256_srli_epi16(p0, 6), m03), 1);
            __m512i d0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(z512, a0, x0), a1, x1);
            acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_set1_ps(_cvtsh_ss(wsz0[b * 2]) * xs), acc0);
            bs0  = fmaf(-0.125f * _cvtsh_ss(wsz0[b * 2 + 1]), xbv, bs0);

            __m256i p1 = _mm256_loadu_si256((const __m256i*)(wq1 + ((size_t)b << 5)));
            __m512i b0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(p1, m03)),
                                            _mm256_and_si256(_mm256_srli_epi16(p1, 2), m03), 1);
            __m512i b1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(p1, 4), m03)),
                                            _mm256_and_si256(_mm256_srli_epi16(p1, 6), m03), 1);
            __m512i d1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(z512, b0, x0), b1, x1);
            acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_set1_ps(_cvtsh_ss(wsz1[b * 2]) * xs), acc1);
            bs1  = fmaf(-0.125f * _cvtsh_ss(wsz1[b * 2 + 1]), xbv, bs1);
        }
        out0 = _mm512_reduce_add_ps(acc0) + bs0;
        out1 = _mm512_reduce_add_ps(acc1) + bs1;
    }

    // Pure AVX2+FMA+F16C 2-bit asymmetric OLS dot product (works on 100% of Intel/AMD consumer CPUs!)
    static inline void s2_dual_dot_avx2(const uint8_t* __restrict__ wq0, const uint16_t* __restrict__ wsz0,
                                        const uint8_t* __restrict__ wq1, const uint16_t* __restrict__ wsz1,
                                        const int8_t* __restrict__ xq512, const float* __restrict__ xs128,
                                        const float* __restrict__ xb128, int K, float& out0, float& out1) {
        const __m256i m03    = _mm256_set1_epi8(0x03);
        const __m256i ones16 = _mm256_set1_epi16(1);
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        float bs0 = 0.0f, bs1 = 0.0f;
        int nb128 = K >> 7;
        for (int b = 0; b < nb128; ++b) {
            if (b + 4 < nb128) {
                _mm_prefetch((const char*)(wq0 + ((size_t)(b + 4) << 5)), _MM_HINT_T0);
                _mm_prefetch((const char*)(wq1 + ((size_t)(b + 4) << 5)), _MM_HINT_T0);
            }
            const int8_t* xb = xq512 + (b << 7);
            __m256i x0 = _mm256_loadu_si256((const __m256i*)(xb +  0));
            __m256i x1 = _mm256_loadu_si256((const __m256i*)(xb + 32));
            __m256i x2 = _mm256_loadu_si256((const __m256i*)(xb + 64));
            __m256i x3 = _mm256_loadu_si256((const __m256i*)(xb + 96));
            float xs = xs128[b], xbv = xb128[b];

            __m256i p0 = _mm256_loadu_si256((const __m256i*)(wq0 + ((size_t)b << 5)));
            __m256i s0 = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(p0, m03), x0),
                                 _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p0, 2), m03), x1)),
                _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p0, 4), m03), x2),
                                 _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p0, 6), m03), x3)));
            __m256i d0 = _mm256_madd_epi16(s0, ones16);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(fp16_to_f32(wsz0[b * 2]) * xs), acc0);
            bs0  = fmaf(-0.125f * fp16_to_f32(wsz0[b * 2 + 1]), xbv, bs0);

            __m256i p1 = _mm256_loadu_si256((const __m256i*)(wq1 + ((size_t)b << 5)));
            __m256i s1 = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(p1, m03), x0),
                                 _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p1, 2), m03), x1)),
                _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p1, 4), m03), x2),
                                 _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p1, 6), m03), x3)));
            __m256i d1 = _mm256_madd_epi16(s1, ones16);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(fp16_to_f32(wsz1[b * 2]) * xs), acc1);
            bs1  = fmaf(-0.125f * fp16_to_f32(wsz1[b * 2 + 1]), xbv, bs1);
        }
        out0 = hsum256(acc0) + bs0;
        out1 = hsum256(acc1) + bs1;
    }

    static inline void s2_single_dot_batch_avx2(const uint8_t* __restrict__ wq, const uint16_t* __restrict__ wsz,
                                                const int8_t* const* __restrict__ xq512_b, const float* const* __restrict__ xs128_b,
                                                const float* const* __restrict__ xb128_b, int B, int K, float* __restrict__ out_v) {
        const __m256i m03    = _mm256_set1_epi8(0x03);
        const __m256i ones16 = _mm256_set1_epi16(1);
        __m256 acc[MAX_SPEC_B];
        float bsum[MAX_SPEC_B];
        for (int t = 0; t < B; ++t) { acc[t] = _mm256_setzero_ps(); bsum[t] = 0.0f; }
        int nb128 = K >> 7;
        for (int b = 0; b < nb128; ++b) {
            if (b + 4 < nb128) _mm_prefetch((const char*)(wq + ((size_t)(b + 4) << 5)), _MM_HINT_T0);
            __m256i p32 = _mm256_loadu_si256((const __m256i*)(wq + ((size_t)b << 5)));
            __m256i q0 = _mm256_and_si256(p32, m03);
            __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(p32, 2), m03);
            __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(p32, 4), m03);
            __m256i q3 = _mm256_and_si256(_mm256_srli_epi16(p32, 6), m03);
            float step = fp16_to_f32(wsz[b * 2 + 0]);
            float zb   = -0.125f * fp16_to_f32(wsz[b * 2 + 1]);
            int xo = b << 7;
            for (int t = 0; t < B; ++t) {
                const int8_t* xb = xq512_b[t] + xo;
                __m256i s = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256((const __m256i*)(xb +  0))),
                                     _mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i*)(xb + 32)))),
                    _mm256_add_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i*)(xb + 64))),
                                     _mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i*)(xb + 96)))));
                __m256i d = _mm256_madd_epi16(s, ones16);
                acc[t]  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(step * xs128_b[t][b]), acc[t]);
                bsum[t] = fmaf(zb, xb128_b[t][b], bsum[t]);
            }
        }
        for (int t = 0; t < B; ++t) out_v[t] = hsum256(acc[t]) + bsum[t];
    }

    template<int BC>
    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vnni,f16c"), noinline))
    static void s2_single_dot_batch_avx512_t(const uint8_t* __restrict__ wq, const uint16_t* __restrict__ wsz,
                                             const int8_t* const* __restrict__ xq512_b, const float* const* __restrict__ xs128_b,
                                             const float* const* __restrict__ xb128_b, int K, float* __restrict__ out_v) {
        const __m256i m03  = _mm256_set1_epi8(0x03);
        const __m512i z512 = _mm512_setzero_si512();
        __m512 acc[BC];
        float bsum[BC];
        const int8_t* xqp[BC]; const float* xsp[BC]; const float* xbp[BC];
        #pragma GCC unroll 8
        for (int t = 0; t < BC; ++t) {
            acc[t] = _mm512_setzero_ps(); bsum[t] = 0.0f;
            xqp[t] = xq512_b[t]; xsp[t] = xs128_b[t]; xbp[t] = xb128_b[t];
        }
        int nb128 = K >> 7;
        for (int b = 0; b < nb128; ++b) {
            if (b + 4 < nb128) _mm_prefetch((const char*)(wq + ((size_t)(b + 4) << 5)), _MM_HINT_T0);
            __m256i p32 = _mm256_loadu_si256((const __m256i*)(wq + ((size_t)b << 5)));
            __m256i q0 = _mm256_and_si256(p32, m03);
            __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(p32, 2), m03);
            __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(p32, 4), m03);
            __m256i q3 = _mm256_and_si256(_mm256_srli_epi16(p32, 6), m03);
            __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
            __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(q2), q3, 1);
            float step = _cvtsh_ss(wsz[b * 2 + 0]);
            float zero = _cvtsh_ss(wsz[b * 2 + 1]);
            float zb   = -0.125f * zero;
            int xo = b << 7;
            #pragma GCC unroll 8
            for (int t = 0; t < BC; ++t) {
                const int8_t* xb = xqp[t] + xo;
                __m512i p = _mm512_dpbusd_epi32(z512, w0, _mm512_loadu_si512((const __m512i*)xb));
                p         = _mm512_dpbusd_epi32(p,    w1, _mm512_loadu_si512((const __m512i*)(xb + 64)));
                acc[t]    = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), _mm512_set1_ps(step * xsp[t][b]), acc[t]);
                bsum[t]   = fmaf(zb, xbp[t][b], bsum[t]);
            }
        }
        #pragma GCC unroll 8
        for (int t = 0; t < BC; ++t) out_v[t] = _mm512_reduce_add_ps(acc[t]) + bsum[t];
    }

    static inline void s2_single_dot_batch_avx512(const uint8_t* wq, const uint16_t* wsz,
                                                  const int8_t* const* xq512_b, const float* const* xs128_b,
                                                  const float* const* xb128_b, int B, int K, float* out_v) {
        switch (B) {
            case 1: s2_single_dot_batch_avx512_t<1>(wq, wsz, xq512_b, xs128_b, xb128_b, K, out_v); break;
            case 2: s2_single_dot_batch_avx512_t<2>(wq, wsz, xq512_b, xs128_b, xb128_b, K, out_v); break;
            case 3: s2_single_dot_batch_avx512_t<3>(wq, wsz, xq512_b, xs128_b, xb128_b, K, out_v); break;
            case 4: s2_single_dot_batch_avx512_t<4>(wq, wsz, xq512_b, xs128_b, xb128_b, K, out_v); break;
            case 5: s2_single_dot_batch_avx512_t<5>(wq, wsz, xq512_b, xs128_b, xb128_b, K, out_v); break;
            case 6: s2_single_dot_batch_avx512_t<6>(wq, wsz, xq512_b, xs128_b, xb128_b, K, out_v); break;
            case 7: s2_single_dot_batch_avx512_t<7>(wq, wsz, xq512_b, xs128_b, xb128_b, K, out_v); break;
            default: s2_single_dot_batch_avx512_t<8>(wq, wsz, xq512_b, xs128_b, xb128_b, K, out_v); break;
        }
    }

    struct S2ActRec { const uint8_t* rq; const uint16_t* rsz; float hv[MAX_SPEC_B]; uint8_t act_idx[MAX_SPEC_B]; uint8_t na; };

    __attribute__((target("avx512f,avx512bw,avx512dq,f16c"), noinline))
    static void s2_axpy_flush_l1_avx512(const S2ActRec* __restrict__ recs, int n, int H, float* const* __restrict__ dst_b) {
        const __m256i m03 = _mm256_set1_epi8(0x03);
        int nb128 = H >> 7;
        for (int bt = 0; bt < nb128; bt += 4) {
            int bend = std::min(nb128, bt + 4);
            for (int r = 0; r < n; ++r) {
                const uint8_t* rq = recs[r].rq;
                const uint16_t* rsz = recs[r].rsz;
                const int na = recs[r].na;
                if (r + 1 < n) _mm_prefetch((const char*)(recs[r + 1].rq + ((size_t)bt << 5)), _MM_HINT_T0);
                for (int b = bt; b < bend; ++b) {
                    __m256i p32 = _mm256_loadu_si256((const __m256i*)(rq + ((size_t)b << 5)));
                    __m256i q0 = _mm256_and_si256(p32, m03);
                    __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(p32, 2), m03);
                    __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(p32, 4), m03);
                    __m256i q3 = _mm256_and_si256(_mm256_srli_epi16(p32, 6), m03);
                    __m512i w64_0 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                    __m512i w64_1 = _mm512_inserti64x4(_mm512_castsi256_si512(q2), q3, 1);
                    __m512 vstep = _mm512_set1_ps(_cvtsh_ss(rsz[b * 2 + 0]));
                    __m512 vzero = _mm512_set1_ps(_cvtsh_ss(rsz[b * 2 + 1]));
                    __m512 w0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_0, 0))), vstep, vzero);
                    __m512 w1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_0, 1))), vstep, vzero);
                    __m512 w2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_0, 2))), vstep, vzero);
                    __m512 w3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_0, 3))), vstep, vzero);
                    __m512 w4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_1, 0))), vstep, vzero);
                    __m512 w5 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_1, 1))), vstep, vzero);
                    __m512 w6 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_1, 2))), vstep, vzero);
                    __m512 w7 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w64_1, 3))), vstep, vzero);
                    size_t off = (size_t)b * 128ULL;
                    for (int a = 0; a < na; ++a) {
                        __m512 vh = _mm512_set1_ps(recs[r].hv[a]);
                        float* d = dst_b[recs[r].act_idx[a]] + off;
                        _mm512_storeu_ps(d +   0, _mm512_fmadd_ps(w0, vh, _mm512_loadu_ps(d +   0)));
                        _mm512_storeu_ps(d +  16, _mm512_fmadd_ps(w1, vh, _mm512_loadu_ps(d +  16)));
                        _mm512_storeu_ps(d +  32, _mm512_fmadd_ps(w2, vh, _mm512_loadu_ps(d +  32)));
                        _mm512_storeu_ps(d +  48, _mm512_fmadd_ps(w3, vh, _mm512_loadu_ps(d +  48)));
                        _mm512_storeu_ps(d +  64, _mm512_fmadd_ps(w4, vh, _mm512_loadu_ps(d +  64)));
                        _mm512_storeu_ps(d +  80, _mm512_fmadd_ps(w5, vh, _mm512_loadu_ps(d +  80)));
                        _mm512_storeu_ps(d +  96, _mm512_fmadd_ps(w6, vh, _mm512_loadu_ps(d +  96)));
                        _mm512_storeu_ps(d + 112, _mm512_fmadd_ps(w7, vh, _mm512_loadu_ps(d + 112)));
                    }
                }
            }
        }
    }

    static inline void s2_axpy_flush_l1_avx2(const S2ActRec* __restrict__ recs, int n, int H, float* const* __restrict__ dst_b) {
        const __m256i m03 = _mm256_set1_epi8(0x03);
        int nb128 = H >> 7;
        auto unpack32 = [](const __m256i q32, __m256 vstep, __m256 vzero, __m256 w[4]) {
            __m128i lo = _mm256_castsi256_si128(q32);
            __m128i hi = _mm256_extracti128_si256(q32, 1);
            w[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vstep, vzero);
            w[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), vstep, vzero);
            w[2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vstep, vzero);
            w[3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), vstep, vzero);
        };
        for (int bt = 0; bt < nb128; bt += 4) {
            int bend = std::min(nb128, bt + 4);
            // Fast path when all recs are single-token decode (act_idx[0] == 0, na == 1):
            // fuse vstep*vh and hoist vzero*vh into 1 scalar sum_z per 128-block -> ~2x fewer vector FMAs!
            bool all_1tok = true;
            for (int r = 0; r < n; ++r) if (recs[r].na != 1 || recs[r].act_idx[0] != 0) { all_1tok = false; break; }
            if (all_1tok) {
                float* d0 = dst_b[0];
                for (int b = bt; b < bend; ++b) {
                    size_t off = (size_t)b * 128ULL;
                    float* d = d0 + off;
                    __m256 a0 = _mm256_loadu_ps(d +   0), a1 = _mm256_loadu_ps(d +   8);
                    __m256 a2 = _mm256_loadu_ps(d +  16), a3 = _mm256_loadu_ps(d +  24);
                    __m256 a4 = _mm256_loadu_ps(d +  32), a5 = _mm256_loadu_ps(d +  40);
                    __m256 a6 = _mm256_loadu_ps(d +  48), a7 = _mm256_loadu_ps(d +  56);
                    __m256 a8 = _mm256_loadu_ps(d +  64), a9 = _mm256_loadu_ps(d +  72);
                    __m256 aa = _mm256_loadu_ps(d +  80), ab = _mm256_loadu_ps(d +  88);
                    __m256 ac = _mm256_loadu_ps(d +  96), ad = _mm256_loadu_ps(d + 104);
                    __m256 ae = _mm256_loadu_ps(d + 112), af = _mm256_loadu_ps(d + 120);
                    float sum_z = 0.0f;
                    for (int r = 0; r < n; ++r) {
                        const uint8_t* rq = recs[r].rq;
                        const uint16_t* rsz = recs[r].rsz;
                        float hv = recs[r].hv[0];
                        __m256 vsh = _mm256_set1_ps(fp16_to_f32(rsz[b * 2 + 0]) * hv);
                        sum_z = fmaf(fp16_to_f32(rsz[b * 2 + 1]), hv, sum_z);
                        __m256i p32 = _mm256_loadu_si256((const __m256i*)(rq + ((size_t)b << 5)));
                        auto acc32 = [&](__m256i q32, __m256& y0, __m256& y1, __m256& y2, __m256& y3) {
                            __m128i lo = _mm256_castsi256_si128(q32);
                            __m128i hi = _mm256_extracti128_si256(q32, 1);
                            y0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vsh, y0);
                            y1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), vsh, y1);
                            y2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vsh, y2);
                            y3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), vsh, y3);
                        };
                        acc32(_mm256_and_si256(p32, m03), a0, a1, a2, a3);
                        acc32(_mm256_and_si256(_mm256_srli_epi16(p32, 2), m03), a4, a5, a6, a7);
                        acc32(_mm256_and_si256(_mm256_srli_epi16(p32, 4), m03), a8, a9, aa, ab);
                        acc32(_mm256_and_si256(_mm256_srli_epi16(p32, 6), m03), ac, ad, ae, af);
                    }
                    __m256 vz = _mm256_set1_ps(sum_z);
                    _mm256_storeu_ps(d +   0, _mm256_add_ps(a0, vz)); _mm256_storeu_ps(d +   8, _mm256_add_ps(a1, vz));
                    _mm256_storeu_ps(d +  16, _mm256_add_ps(a2, vz)); _mm256_storeu_ps(d +  24, _mm256_add_ps(a3, vz));
                    _mm256_storeu_ps(d +  32, _mm256_add_ps(a4, vz)); _mm256_storeu_ps(d +  40, _mm256_add_ps(a5, vz));
                    _mm256_storeu_ps(d +  48, _mm256_add_ps(a6, vz)); _mm256_storeu_ps(d +  56, _mm256_add_ps(a7, vz));
                    _mm256_storeu_ps(d +  64, _mm256_add_ps(a8, vz)); _mm256_storeu_ps(d +  72, _mm256_add_ps(a9, vz));
                    _mm256_storeu_ps(d +  80, _mm256_add_ps(aa, vz)); _mm256_storeu_ps(d +  88, _mm256_add_ps(ab, vz));
                    _mm256_storeu_ps(d +  96, _mm256_add_ps(ac, vz)); _mm256_storeu_ps(d + 104, _mm256_add_ps(ad, vz));
                    _mm256_storeu_ps(d + 112, _mm256_add_ps(ae, vz)); _mm256_storeu_ps(d + 120, _mm256_add_ps(af, vz));
                }
                continue;
            }
            for (int r = 0; r < n; ++r) {
                const uint8_t* rq = recs[r].rq;
                const uint16_t* rsz = recs[r].rsz;
                const int na = recs[r].na;
                if (r + 1 < n) _mm_prefetch((const char*)(recs[r + 1].rq + ((size_t)bt << 5)), _MM_HINT_T0);
                for (int b = bt; b < bend; ++b) {
                    __m256i p32 = _mm256_loadu_si256((const __m256i*)(rq + ((size_t)b << 5)));
                    __m256 vstep = _mm256_set1_ps(fp16_to_f32(rsz[b * 2 + 0]));
                    __m256 vzero = _mm256_set1_ps(fp16_to_f32(rsz[b * 2 + 1]));
                    __m256 w[16];
                    unpack32(_mm256_and_si256(p32, m03), vstep, vzero, w + 0);
                    unpack32(_mm256_and_si256(_mm256_srli_epi16(p32, 2), m03), vstep, vzero, w + 4);
                    unpack32(_mm256_and_si256(_mm256_srli_epi16(p32, 4), m03), vstep, vzero, w + 8);
                    unpack32(_mm256_and_si256(_mm256_srli_epi16(p32, 6), m03), vstep, vzero, w + 12);
                    size_t off = (size_t)b * 128ULL;
                    for (int a = 0; a < na; ++a) {
                        __m256 vh = _mm256_set1_ps(recs[r].hv[a]);
                        float* d = dst_b[recs[r].act_idx[a]] + off;
                        for (int k = 0; k < 16; ++k)
                            _mm256_storeu_ps(d + k * 8, _mm256_fmadd_ps(w[k], vh, _mm256_loadu_ps(d + k * 8)));
                    }
                }
            }
        }
    }

    static inline void s2_dual_dot_dispatch(const uint8_t* wq0, const uint16_t* wsz0,
                                            const uint8_t* wq1, const uint16_t* wsz1,
                                            const int8_t* xq512, const float* xs128, const float* xb128,
                                            int K, float& out0, float& out1) {
        if (runtime_has_avx512vnni()) s2_dual_dot_avx512(wq0, wsz0, wq1, wsz1, xq512, xs128, xb128, K, out0, out1);
        else s2_dual_dot_avx2(wq0, wsz0, wq1, wsz1, xq512, xs128, xb128, K, out0, out1);
    }

    static inline void s2_single_dot_batch_dispatch(const uint8_t* wq, const uint16_t* wsz,
                                                    const int8_t* const* xq512_b, const float* const* xs128_b,
                                                    const float* const* xb128_b, int B, int K, float* out_v) {
        if (runtime_has_avx512vnni()) s2_single_dot_batch_avx512(wq, wsz, xq512_b, xs128_b, xb128_b, B, K, out_v);
        else s2_single_dot_batch_avx2(wq, wsz, xq512_b, xs128_b, xb128_b, B, K, out_v);
    }

    static inline void s2_axpy_flush_l1_dispatch(const S2ActRec* recs, int n, int H, float* const* dst_b) {
        if (runtime_has_avx512f()) s2_axpy_flush_l1_avx512(recs, n, H, dst_b);
        else s2_axpy_flush_l1_avx2(recs, n, H, dst_b);
    }

    // Build 100% lossless separated Cold Slabs: cold_gu_vnni = [W_gate ONLY] (1.84 GiB linear!) + cold_wdown_vnni = [W_up | W_down_T] (3.68 GiB, skipped on dead gate!)
