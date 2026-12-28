// cold_packers.inc — FWHT Hadamard rotations, OLS 2-bit/3-bit packers, and GPU+CPU tier builders
    static inline void pack_s4_block_to_s3(const uint32_t* bq16, uint16_t s4_fp16,
                                           uint8_t* dst48, uint16_t* dst_sz2, bool mode_dot) {
        static constexpr int SH[8] = {0, 16, 4, 20, 8, 24, 12, 28};
        float sc4 = fp16_to_f32(s4_fp16);
        float fv[128];
        if (mode_dot) {
            const uint8_t* b0 = (const uint8_t*)(bq16 + 0);
            const uint8_t* b1 = (const uint8_t*)(bq16 + 8);
            for (int k = 0; k < 32; ++k) {
                fv[k]      = (float)((int)(b0[k] & 0x0Fu) - 8) * sc4;
                fv[32 + k] = (float)((int)((b0[k] >> 4) & 0x0Fu) - 8) * sc4;
                fv[64 + k] = (float)((int)(b1[k] & 0x0Fu) - 8) * sc4;
                fv[96 + k] = (float)((int)((b1[k] >> 4) & 0x0Fu) - 8) * sc4;
            }
        } else {
            for (int u = 0; u < 16; ++u) {
                uint32_t w = bq16[u];
                for (int k = 0; k < 8; ++k)
                    fv[u * 8 + k] = (float)((int)((w >> SH[k]) & 0xFu) - 8) * sc4;
            }
        }
        float vmin = fv[0], vmax = fv[0];
        for (int i = 1; i < 128; ++i) { if (fv[i] < vmin) vmin = fv[i]; if (fv[i] > vmax) vmax = fv[i]; }
        float sc3_f = ((vmax - vmin) > 1e-12f) ? ((vmax - vmin) / 7.0f) : 0.0f;
        uint16_t s16 = f32_to_fp16(sc3_f);
        uint16_t z16 = f32_to_fp16(vmin);
        dst_sz2[0] = s16;
        dst_sz2[1] = z16;
        float sc3 = fp16_to_f32(s16);
        float z3  = fp16_to_f32(z16);
        float inv = (sc3 > 0.0f) ? (1.0f / sc3) : 0.0f;

        uint8_t uq[128];
        for (int i = 0; i < 128; ++i) {
            int q = (int)std::lrintf((fv[i] - z3) * inv);
            if (q < 0) q = 0; else if (q > 7) q = 7;
            uq[i] = (uint8_t)q;
        }
        for (int k = 0; k < 32; ++k) {
            dst48[k] = (uint8_t)((uq[k] & 3u)
                               | ((uq[k + 32] & 3u) << 2)
                               | ((uq[k + 64] & 3u) << 4)
                               | ((uq[k + 96] & 3u) << 6));
        }
        uint64_t hm0 = 0ULL, hm1 = 0ULL;
        for (int i = 0; i < 64; ++i) {
            if (uq[i]      & 4u) hm0 |= (1ULL << i);
            if (uq[64 + i] & 4u) hm1 |= (1ULL << i);
        }
        std::memcpy(dst48 + 32, &hm0, 8);
        std::memcpy(dst48 + 40, &hm1, 8);
    }

    void build_cold_s3() {
        auto t0 = std::chrono::steady_clock::now();
        const auto& C = model.cfg;
        int H = C.hidden_size, I = C.intermediate_size, nb128 = H >> 7;
        s3_row_qb    = (size_t)nb128 * 48ULL;
        size_t s3_sb = ((size_t)nb128 * 4ULL + 15ULL) & ~15ULL; // 2x FP16 (scale, zero) per 128 weights!
        s3_row_bytes = (s3_row_qb + s3_sb + 15ULL) & ~15ULL;
        s3_gu_stride = (s3_row_bytes * 2ULL + 63ULL) & ~63ULL;
        s3_d_stride  = (s3_row_bytes + 63ULL) & ~63ULL;

        cold_s3_gu_off.resize(C.num_hidden_layers);
        cold_s3_d_off.resize(C.num_hidden_layers);
        uint64_t tot_gu = 0, tot_d = 0;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            int lkc = I - model.layers[li].gpu_hot_experts;
            cold_s3_gu_off[li] = tot_gu; tot_gu += (uint64_t)lkc * s3_gu_stride;
            cold_s3_d_off[li]  = tot_d;  tot_d  += (uint64_t)lkc * s3_d_stride;
        }
        cold_s3_gu.resize((size_t)tot_gu);
        cold_s3_d.resize((size_t)tot_d);
#ifdef MADV_HUGEPAGE
        madvise(cold_s3_gu.data(), cold_s3_gu.size(), MADV_HUGEPAGE);
        madvise(cold_s3_d.data(),  cold_s3_d.size(),  MADV_HUGEPAGE);
#endif
        const size_t nstr = cold_neuron_stride;
        const size_t o_gs = cold_off_gs, o_uq = cold_off_uq, o_us = cold_off_us, o_dq = cold_off_dq, o_ds = cold_off_ds;
        pool.run([&](int tid, int nt) {
            for (int li = tid; li < C.num_hidden_layers; li += nt) {
                int lkc = I - model.layers[li].gpu_hot_experts;
                const uint8_t* src_l = model.cpu_slab.data() + dual_cold_layer_off[li];
                uint8_t* dst_gu = cold_s3_gu.data() + cold_s3_gu_off[li];
                uint8_t* dst_d  = cold_s3_d.data()  + cold_s3_d_off[li];
                for (int j = 0; j < lkc; ++j) {
                    const uint8_t* sp = src_l + (size_t)j * nstr;
                    uint8_t* gp = dst_gu + (size_t)j * s3_gu_stride;
                    uint8_t* up = gp + s3_row_bytes;
                    uint8_t* dp = dst_d  + (size_t)j * s3_d_stride;
                    uint16_t* gsc = (uint16_t*)(gp + s3_row_qb);
                    uint16_t* usc = (uint16_t*)(up + s3_row_qb);
                    uint16_t* dsc = (uint16_t*)(dp + s3_row_qb);
                    const uint32_t* sgq = (const uint32_t*)sp;
                    const uint16_t* sgs = (const uint16_t*)(sp + o_gs);
                    const uint32_t* suq = (const uint32_t*)(sp + o_uq);
                    const uint16_t* sus = (const uint16_t*)(sp + o_us);
                    const uint32_t* sdq = (const uint32_t*)(sp + o_dq);
                    const uint16_t* sds = (const uint16_t*)(sp + o_ds);
                    for (int b = 0; b < nb128; ++b) {
                        pack_s4_block_to_s3(sgq + (size_t)b * 16ULL, sgs[b], gp + (size_t)b * 48ULL, gsc + b * 2, true);
                        pack_s4_block_to_s3(suq + (size_t)b * 16ULL, sus[b], up + (size_t)b * 48ULL, usc + b * 2, true);
                        pack_s4_block_to_s3(sdq + (size_t)b * 16ULL, sds[b], dp + (size_t)b * 48ULL, dsc + b * 2, false);
                    }
                }
            }
        });
        double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[OROCHI COLD-S3] Built Asymmetric Zero-Clip 3-bit Cold MLP (GU=%.2f GiB + D=%.2f GiB, 3.25 bpw, MADV_HUGEPAGE) in %.1f ms (GPU=100%% 4-bit S4!)\n",
               (double)tot_gu / 1073741824.0, (double)tot_d / 1073741824.0, dt_ms);
        fflush(stdout);
    }

    // 6-Instruction 256-bit Asymmetric 3-bit AVX-512 VNNI Batched Dot (ZERO peak clipping!)

    static inline void s2_build_xq512_perm(int perm[128]) {
        int tmp[128];
        for (int g = 0; g < 4; ++g) {
            int base = g * 32;
            for (int u = 0; u < 4; ++u) {
                tmp[base +      u*4 + 0] = base + u*8 + 0;
                tmp[base +      u*4 + 1] = base + u*8 + 4;
                tmp[base +      u*4 + 2] = base + u*8 + 1;
                tmp[base +      u*4 + 3] = base + u*8 + 5;
                tmp[base + 16 + u*4 + 0] = base + u*8 + 2;
                tmp[base + 16 + u*4 + 1] = base + u*8 + 6;
                tmp[base + 16 + u*4 + 2] = base + u*8 + 3;
                tmp[base + 16 + u*4 + 3] = base + u*8 + 7;
            }
        }
        for (int p = 0; p < 2; ++p) {
            int g = p * 2, d = p * 64;
            const int* s0 = tmp + g * 32;
            const int* s1 = tmp + (g + 1) * 32;
            for (int i = 0; i < 16; ++i) {
                perm[d +  0 + i] = s0[i];
                perm[d + 16 + i] = s1[i];
                perm[d + 32 + i] = s0[16 + i];
                perm[d + 48 + i] = s1[16 + i];
            }
        }
    }

    // Normalized 128-point Fast Walsh-Hadamard Transform (orthogonal: H^T = H, H^2 = I)
    // Pure in-register AVX2 butterfly across all 7 stages (0 intermediate RAM stores, ~10x faster than scalar!)
    static inline void fwht128_block(float* x) {
        const __m256 s1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
        const __m256 s2 = _mm256_setr_ps(0.0f,  0.0f, -0.0f, -0.0f, 0.0f,  0.0f, -0.0f, -0.0f);
        const __m256 s4 = _mm256_setr_ps(0.0f,  0.0f,  0.0f,  0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
        const __m256 inv = _mm256_set1_ps(0.08838834764831845f);
        __m256 r[16];
        for (int i = 0; i < 16; ++i) {
            __m256 v = _mm256_loadu_ps(x + i * 8);
            v = _mm256_add_ps(_mm256_xor_ps(v, s1), _mm256_permute_ps(v, 0xB1));
            v = _mm256_add_ps(_mm256_xor_ps(v, s2), _mm256_permute_ps(v, 0x4E));
            v = _mm256_add_ps(_mm256_xor_ps(v, s4), _mm256_permute2f128_ps(v, v, 0x01));
            r[i] = v;
        }
        auto bf = [](__m256& a, __m256& b) {
            __m256 t = _mm256_add_ps(a, b);
            b = _mm256_sub_ps(a, b);
            a = t;
        };
        for (int i = 0; i < 16; i += 2) bf(r[i], r[i + 1]);                          // stride 8
        for (int i = 0; i < 16; i += 4) { bf(r[i], r[i + 2]); bf(r[i + 1], r[i + 3]); } // stride 16
        for (int i = 0; i < 16; i += 8) for (int j = 0; j < 4; ++j) bf(r[i + j], r[i + j + 4]); // stride 32
        for (int j = 0; j < 8; ++j) {
            __m256 a = _mm256_mul_ps(_mm256_add_ps(r[j], r[j + 8]), inv);
            __m256 b = _mm256_mul_ps(_mm256_sub_ps(r[j], r[j + 8]), inv);
            _mm256_storeu_ps(x + j * 8, a);
            _mm256_storeu_ps(x + (j + 8) * 8, b);
        }
    }

    static inline void fwht128_vec(float* x, int N) {
        for (int off = 0; off + 128 <= N; off += 128) fwht128_block(x + off);
    }

    static inline int fwht_full_p(int nb) {
        int P = 1;
        while ((P << 1) <= nb && (P << 1) <= 64) P <<= 1;
        return P;
    }

    static inline void fwht_strided_pass(float* x, int b0, int P) {
        float v[64];
        float inv_sq = 1.0f / std::sqrt((float)P);
        for (int lane = 0; lane < 128; ++lane) {
            for (int i = 0; i < P; ++i) v[i] = x[((b0 + i) << 7) + lane];
            for (int stride = 1; stride < P; stride <<= 1) {
                for (int i = 0; i < P; i += (stride << 1)) {
                    for (int j = 0; j < stride; ++j) {
                        float a = v[i + j], b = v[i + j + stride];
                        v[i + j]          = a + b;
                        v[i + j + stride] = a - b;
                    }
                }
            }
            for (int i = 0; i < P; ++i) x[((b0 + i) << 7) + lane] = v[i] * inv_sq;
        }
    }

    // Exact Orthogonal Full-H Hadamard Rotation: Q = H_{P, [nb-P..nb-1]} @ H_{P, [0..P-1]} @ H_128 (Q^T Q = I!)
    static inline void fwht_full_vec(float* x, int N) {
        fwht128_vec(x, N);
        int nb = N >> 7;
        int P = fwht_full_p(nb);
        if (P >= 2) {
            fwht_strided_pass(x, 0, P);
            if (nb > P) fwht_strided_pass(x, nb - P, P);
        }
    }

    static inline void pack_s2_f32_row_ols(const float* w_all, int H,
                                           uint8_t* dst_q, uint16_t* dst_sz, const int* perm128) {
        int nb128 = H >> 7;
        for (int b = 0; b < nb128; ++b) {
            const float* w = w_all + ((size_t)b << 7);
            double sum_w = 0.0;
            for (int i = 0; i < 128; ++i) sum_w += w[i];
            float mean = (float)(sum_w / 128.0);
            double var = 0.0;
            for (int i = 0; i < 128; ++i) { double d = w[i] - mean; var += d * d; }
            float rms = std::sqrt((float)(var / 128.0));
            uint8_t q[128];
            double sq_s = 0.0, sq2_s = 0.0, sqw_s = 0.0;
            for (int i = 0; i < 128; ++i) {
                float d = w[i] - mean;
                int qi = (d < -rms) ? 0 : ((d < 0.0f) ? 1 : ((d < rms) ? 2 : 3));
                q[i] = (uint8_t)qi;
                sq_s  += (double)qi;
                sq2_s += (double)(qi * qi);
                sqw_s += (double)qi * (double)w[i];
            }
            double det = 128.0 * sq2_s - sq_s * sq_s;
            float step = 0.0f, zero = mean;
            if (det > 1e-6) {
                step = (float)((128.0 * sqw_s - sq_s * sum_w) / det);
                zero = (float)((sum_w - (double)step * sq_s) / 128.0);
            }
            for (int iter = 0; iter < 4 && step > 1e-8f; ++iter) {
                float inv_st = 1.0f / step;
                sq_s = 0.0; sq2_s = 0.0; sqw_s = 0.0;
                for (int i = 0; i < 128; ++i) {
                    int qi = (int)std::lrintf((w[i] - zero) * inv_st);
                    if (qi < 0) qi = 0; else if (qi > 3) qi = 3;
                    q[i] = (uint8_t)qi;
                    sq_s += (double)qi; sq2_s += (double)(qi * qi); sqw_s += (double)qi * (double)w[i];
                }
                det = 128.0 * sq2_s - sq_s * sq_s;
                if (det > 1e-6) {
                    step = (float)((128.0 * sqw_s - sq_s * sum_w) / det);
                    zero = (float)((sum_w - (double)step * sq_s) / 128.0);
                }
            }
            dst_sz[b * 2 + 0] = f32_to_fp16(step);
            dst_sz[b * 2 + 1] = f32_to_fp16(zero);
            uint8_t* bp = dst_q + (size_t)b * 32ULL;
            if (perm128) {
                for (int k = 0; k < 32; ++k) {
                    bp[k] = (uint8_t)(q[perm128[k]] | (q[perm128[k + 32]] << 2) |
                                      (q[perm128[k + 64]] << 4) | (q[perm128[k + 96]] << 6));
                }
            } else {
                for (int k = 0; k < 32; ++k) {
                    bp[k] = (uint8_t)(q[k] | (q[k + 32] << 2) | (q[k + 64] << 4) | (q[k + 96] << 6));
                }
            }
        }
    }

    static inline void pack_s2_row_ols(const uint32_t* sq, const uint16_t* ss, int H,
                                       uint8_t* dst_q, uint16_t* dst_sz, const int* perm128,
                                       bool use_fwht = false, const float* col_scale = nullptr) {
        int nb128 = H >> 7;
        for (int b = 0; b < nb128; ++b) {
            float sc4 = fp16_to_f32(ss[b]);
            const uint32_t* bq = sq + ((size_t)b << 4);
            float w[128];
            double sum_w = 0.0;
            for (int u = 0; u < 16; ++u) {
                uint32_t word = bq[u];
                w[u * 8 + 0] = (float)((int)((word >>  0) & 15u) - 8) * sc4;
                w[u * 8 + 1] = (float)((int)((word >> 16) & 15u) - 8) * sc4;
                w[u * 8 + 2] = (float)((int)((word >>  4) & 15u) - 8) * sc4;
                w[u * 8 + 3] = (float)((int)((word >> 20) & 15u) - 8) * sc4;
                w[u * 8 + 4] = (float)((int)((word >>  8) & 15u) - 8) * sc4;
                w[u * 8 + 5] = (float)((int)((word >> 24) & 15u) - 8) * sc4;
                w[u * 8 + 6] = (float)((int)((word >> 12) & 15u) - 8) * sc4;
                w[u * 8 + 7] = (float)((int)((word >> 28) & 15u) - 8) * sc4;
            }
            if (col_scale) {
                const float* cs = col_scale + ((size_t)b << 7);
                for (int i = 0; i < 128; ++i) w[i] *= cs[i];
            }
            if (use_fwht) fwht128_block(w);
            for (int i = 0; i < 128; ++i) sum_w += w[i];
            float mean = (float)(sum_w / 128.0);
            double var = 0.0;
            for (int i = 0; i < 128; ++i) { double d = w[i] - mean; var += d * d; }
            float rms = std::sqrt((float)(var / 128.0));
            uint8_t q[128];
            double sq_s = 0.0, sq2_s = 0.0, sqw_s = 0.0;
            for (int i = 0; i < 128; ++i) {
                float d = w[i] - mean;
                int qi = (d < -rms) ? 0 : ((d < 0.0f) ? 1 : ((d < rms) ? 2 : 3));
                q[i] = (uint8_t)qi;
                sq_s  += (double)qi;
                sq2_s += (double)(qi * qi);
                sqw_s += (double)qi * (double)w[i];
            }
            double det = 128.0 * sq2_s - sq_s * sq_s;
            float step = 0.0f, zero = mean;
            if (det > 1e-6) {
                step = (float)((128.0 * sqw_s - sq_s * sum_w) / det);
                zero = (float)((sum_w - (double)step * sq_s) / 128.0);
            }
            // 4-step Lloyd-Max OLS refinement for minimal 2-bit MSE (0ms runtime cost!)
            for (int iter = 0; iter < 4 && step > 1e-8f; ++iter) {
                float inv_st = 1.0f / step;
                sq_s = 0.0; sq2_s = 0.0; sqw_s = 0.0;
                for (int i = 0; i < 128; ++i) {
                    int qi = (int)std::lrintf((w[i] - zero) * inv_st);
                    if (qi < 0) qi = 0; else if (qi > 3) qi = 3;
                    q[i] = (uint8_t)qi;
                    sq_s += (double)qi; sq2_s += (double)(qi * qi); sqw_s += (double)qi * (double)w[i];
                }
                det = 128.0 * sq2_s - sq_s * sq_s;
                if (det > 1e-6) {
                    step = (float)((128.0 * sqw_s - sq_s * sum_w) / det);
                    zero = (float)((sum_w - (double)step * sq_s) / 128.0);
                }
            }
            dst_sz[b * 2 + 0] = f32_to_fp16(step);
            dst_sz[b * 2 + 1] = f32_to_fp16(zero);
            uint8_t* bp = dst_q + (size_t)b * 32ULL;
            if (perm128) {
                for (int k = 0; k < 32; ++k) {
                    bp[k] = (uint8_t)(q[perm128[k]] | (q[perm128[k + 32]] << 2) |
                                      (q[perm128[k + 64]] << 4) | (q[perm128[k + 96]] << 6));
                }
            } else {
                for (int k = 0; k < 32; ++k) {
                    bp[k] = (uint8_t)(q[k] | (q[k + 32] << 2) | (q[k + 64] << 4) | (q[k + 96] << 6));
                }
            }
        }
    }

    void build_cold_s2(bool gate_only = false) {
        auto t0 = std::chrono::steady_clock::now();
        const auto& C = model.cfg;
        int Lc = C.num_hidden_layers, H = C.hidden_size, I = C.intermediate_size;
        int nb128 = H >> 7;
        s2_row_qb    = (size_t)nb128 * 32ULL;
        size_t sz_b  = (size_t)nb128 * 4ULL;
        s2_row_bytes = (s2_row_qb + sz_b + 15ULL) & ~15ULL;
        s2_g_stride  = (s2_row_bytes + 63ULL) & ~63ULL;
        s2_ud_off_d  = s2_row_bytes;
        s2_ud_stride = (s2_row_bytes * 2ULL + 63ULL) & ~63ULL;

        cold_s2_g_off.assign(Lc, 0);
        cold_s2_ud_off.assign(Lc, 0);
        uint64_t cur_g = 0, cur_ud = 0;
        for (int li = 0; li < Lc; ++li) {
            int kc = I - model.layers[li].gpu_hot_experts;
            if (kc <= 0) continue;
            cold_s2_g_off[li]  = cur_g;  cur_g  += (uint64_t)kc * (uint64_t)s2_g_stride;
            if (!gate_only) { cold_s2_ud_off[li] = cur_ud; cur_ud += (uint64_t)kc * (uint64_t)s2_ud_stride; }
        }
        if (cur_g == 0) return;
        cold_s2_g.assign(cur_g, 0);
        if (!gate_only) cold_s2_ud.assign(cur_ud, 0); else cold_s2_ud.clear();
#ifdef MADV_HUGEPAGE
        madvise(cold_s2_g.data(),  cold_s2_g.size(),  MADV_HUGEPAGE);
        if (!cold_s2_ud.empty()) madvise(cold_s2_ud.data(), cold_s2_ud.size(), MADV_HUGEPAGE);
#endif
        int perm128[128];
        s2_build_xq512_perm(perm128);
        const size_t nstr = cold_neuron_stride;
        const size_t o_gs = cold_off_gs, o_uq = cold_off_uq, o_us = cold_off_us, o_dq = cold_off_dq, o_ds = cold_off_ds;
        pool.run([&](int tid, int nt) {
            for (int li = tid; li < Lc; li += nt) {
                int kc = I - model.layers[li].gpu_hot_experts;
                if (kc <= 0) continue;
                const uint8_t* src_l = model.cpu_slab.data() + dual_cold_layer_off[li];
                uint8_t* dg_l  = cold_s2_g.data()  + cold_s2_g_off[li];
                uint8_t* dud_l = gate_only ? nullptr : (cold_s2_ud.data() + cold_s2_ud_off[li]);
                for (int j = 0; j < kc; ++j) {
                    const uint8_t* np = src_l + (size_t)j * nstr;
                    uint8_t* gp = dg_l + (size_t)j * s2_g_stride;
                    pack_s2_row_ols((const uint32_t*)np, (const uint16_t*)(np + o_gs), H,
                                    gp, (uint16_t*)(gp + s2_row_qb), perm128, s2_use_fwht);
                    if (!gate_only) {
                        uint8_t* up = dud_l + (size_t)j * s2_ud_stride;
                        pack_s2_row_ols((const uint32_t*)(np + o_uq), (const uint16_t*)(np + o_us), H,
                                        up, (uint16_t*)(up + s2_row_qb), perm128, s2_use_fwht);
                        uint8_t* dp = up + s2_ud_off_d;
                        pack_s2_row_ols((const uint32_t*)(np + o_dq), (const uint16_t*)(np + o_ds), H,
                                        dp, (uint16_t*)(dp + s2_row_qb), nullptr, s2_use_fwht);
                    }
                }
            }
        });
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[OROCHI COLD-S2] Built Asymmetric OLS Lloyd-Max 2-bit Cold %s (Gate=%.2f GiB%s, 2.25 bpw, MADV_HUGEPAGE) in %.1f ms (GPU+Cold-MLP=100%% 4-bit S4!)\n",
               gate_only ? "Gate Router" : "MLP", (double)cold_s2_g.size() / 1073741824.0,
               gate_only ? "" : " + UpDown", ms);
        fflush(stdout);
    }

    // Pack one float row [K] (K multiple of 128) into gemv_s2_off.comp 2.25-bpw Asymmetric OLS Lloyd-Max format!
    static inline void pack_gpu_s2_f32_ols(const float* w, int K, uint32_t* out_q, uint32_t* out_sz,
                                           bool use_fwht = false, int n_iters = 4) {
        int ng = K >> 7;
        float wb[128];
        for (int b = 0; b < ng; ++b) {
            std::memcpy(wb, w + ((size_t)b << 7), 128 * sizeof(float));
            if (use_fwht) fwht128_block(wb);
            double sum_w = 0.0;
            for (int i = 0; i < 128; ++i) sum_w += wb[i];
            float mean = (float)(sum_w / 128.0);
            double var = 0.0;
            for (int i = 0; i < 128; ++i) { double d = wb[i] - mean; var += d * d; }
            float rms = std::sqrt((float)(var / 128.0));
            uint8_t q[128];
            double sq_s = 0.0, sq2_s = 0.0, sqw_s = 0.0;
            for (int i = 0; i < 128; ++i) {
                float d = wb[i] - mean;
                int qi = (d < -rms) ? 0 : ((d < 0.0f) ? 1 : ((d < rms) ? 2 : 3));
                q[i] = (uint8_t)qi;
                sq_s += (double)qi; sq2_s += (double)(qi * qi); sqw_s += (double)qi * (double)wb[i];
            }
            double det = 128.0 * sq2_s - sq_s * sq_s;
            float step = 0.0f, zero = mean;
            if (det > 1e-6) {
                step = (float)((128.0 * sqw_s - sq_s * sum_w) / det);
                zero = (float)((sum_w - (double)step * sq_s) / 128.0);
            }
            // Lloyd-Max OLS refinement for minimal 2-bit MSE (0ms runtime cost!)
            for (int iter = 0; iter < n_iters && step > 1e-8f; ++iter) {
                float inv_st = 1.0f / step;
                sq_s = 0.0; sq2_s = 0.0; sqw_s = 0.0;
                for (int i = 0; i < 128; ++i) {
                    int qi = (int)std::lrintf((wb[i] - zero) * inv_st);
                    if (qi < 0) qi = 0; else if (qi > 3) qi = 3;
                    q[i] = (uint8_t)qi;
                    sq_s += (double)qi; sq2_s += (double)(qi * qi); sqw_s += (double)qi * (double)wb[i];
                }
                det = 128.0 * sq2_s - sq_s * sq_s;
                if (det > 1e-6) {
                    step = (float)((128.0 * sqw_s - sq_s * sum_w) / det);
                    zero = (float)((sum_w - (double)step * sq_s) / 128.0);
                }
            }
            out_sz[b] = ((uint32_t)f32_to_fp16(zero) << 16) | (uint32_t)f32_to_fp16(step);
            uint32_t* qp = out_q + ((size_t)b << 3);
            for (int u = 0; u < 8; ++u) {
                uint32_t word = 0u;
                const uint8_t* qu = q + (u << 4);
                for (int g = 0; g < 4; ++g) {
                    word |= ((uint32_t)(qu[g * 4 + 0] & 3u) << (2 * g +  0));
                    word |= ((uint32_t)(qu[g * 4 + 1] & 3u) << (2 * g +  8));
                    word |= ((uint32_t)(qu[g * 4 + 2] & 3u) << (2 * g + 16));
                    word |= ((uint32_t)(qu[g * 4 + 3] & 3u) << (2 * g + 24));
                }
                qp[u] = word;
            }
        }
    }

    // Pack one float row [K] (K multiple of 256) into gemv_s2_off.comp 2.125-bpw g256 Asymmetric OLS Lloyd-Max format!
    // Applies FWHT-128 per 128-half (matches runtime fwht128_vec.comp!) then fits 1 (step, zero) pair per 256 weights.
    static inline void pack_gpu_s2_f32_ols_g256(const float* w, int K, uint32_t* out_q, uint32_t* out_sz,
                                                bool use_fwht = false, int n_iters = 4) {
        int ng = K >> 8;
        float wb[256];
        for (int b = 0; b < ng; ++b) {
            std::memcpy(wb, w + ((size_t)b << 8), 256 * sizeof(float));
            if (use_fwht) { fwht128_block(wb); fwht128_block(wb + 128); }
            double sum_w = 0.0;
            for (int i = 0; i < 256; ++i) sum_w += wb[i];
            float mean = (float)(sum_w / 256.0);
            double var = 0.0;
            for (int i = 0; i < 256; ++i) { double d = wb[i] - mean; var += d * d; }
            float rms = std::sqrt((float)(var / 256.0));
            uint8_t q[256];
            double sq_s = 0.0, sq2_s = 0.0, sqw_s = 0.0;
            for (int i = 0; i < 256; ++i) {
                float d = wb[i] - mean;
                int qi = (d < -rms) ? 0 : ((d < 0.0f) ? 1 : ((d < rms) ? 2 : 3));
                q[i] = (uint8_t)qi;
                sq_s += (double)qi; sq2_s += (double)(qi * qi); sqw_s += (double)qi * (double)wb[i];
            }
            double det = 256.0 * sq2_s - sq_s * sq_s;
            float step = 0.0f, zero = mean;
            if (det > 1e-6) {
                step = (float)((256.0 * sqw_s - sq_s * sum_w) / det);
                zero = (float)((sum_w - (double)step * sq_s) / 256.0);
            }
            for (int iter = 0; iter < n_iters && step > 1e-8f; ++iter) {
                float inv_st = 1.0f / step;
                sq_s = 0.0; sq2_s = 0.0; sqw_s = 0.0;
                for (int i = 0; i < 256; ++i) {
                    int qi = (int)std::lrintf((wb[i] - zero) * inv_st);
                    if (qi < 0) qi = 0; else if (qi > 3) qi = 3;
                    q[i] = (uint8_t)qi;
                    sq_s += (double)qi; sq2_s += (double)(qi * qi); sqw_s += (double)qi * (double)wb[i];
                }
                det = 256.0 * sq2_s - sq_s * sq_s;
                if (det > 1e-6) {
                    step = (float)((256.0 * sqw_s - sq_s * sum_w) / det);
                    zero = (float)((sum_w - (double)step * sq_s) / 256.0);
                }
            }
            out_sz[b] = ((uint32_t)f32_to_fp16(zero) << 16) | (uint32_t)f32_to_fp16(step);
            uint32_t* qp = out_q + ((size_t)b << 4);
            for (int u = 0; u < 16; ++u) {
                uint32_t word = 0u;
                const uint8_t* qu = q + (u << 4);
                for (int g = 0; g < 4; ++g) {
                    word |= ((uint32_t)(qu[g * 4 + 0] & 3u) << (2 * g +  0));
                    word |= ((uint32_t)(qu[g * 4 + 1] & 3u) << (2 * g +  8));
                    word |= ((uint32_t)(qu[g * 4 + 2] & 3u) << (2 * g + 16));
                    word |= ((uint32_t)(qu[g * 4 + 3] & 3u) << (2 * g + 24));
                }
                qp[u] = word;
            }
        }
    }

    // Pack one float row [K] (K multiple of 128) into gemv_s3_off.comp 3.25-bpw Asymmetric 3-bit OLS Lloyd-Max format!
    // Layout per 128 weights: 12 uint32 (3 uvec4): [0..3]=lo0(0..63), [4..7]=lo1(64..127), [8..11]=hi(0..127)
    static inline void pack_gpu_s3_f32_ols(const float* w, int K, uint32_t* out_q, uint32_t* out_sz,
                                           bool use_fwht = false) {
        int ng = K >> 7;
        float wb[128];
        for (int b = 0; b < ng; ++b) {
            std::memcpy(wb, w + ((size_t)b << 7), 128 * sizeof(float));
            if (use_fwht) fwht128_block(wb);
            double sum_w = 0.0;
            for (int i = 0; i < 128; ++i) sum_w += wb[i];
            float mean = (float)(sum_w / 128.0);
            double var = 0.0;
            for (int i = 0; i < 128; ++i) { double d = wb[i] - mean; var += d * d; }
            float rms = std::sqrt((float)(var / 128.0));
            float zero = mean - 2.2f * rms;
            float step = (rms > 1e-8f) ? ((4.4f * rms) / 7.0f) : 0.0f;
            uint8_t q[128];
            for (int iter = 0; iter < 5; ++iter) {
                float inv_st = (step > 1e-8f) ? (1.0f / step) : 0.0f;
                double sq_s = 0.0, sq2_s = 0.0, sqw_s = 0.0;
                for (int i = 0; i < 128; ++i) {
                    int qi = (inv_st > 0.0f) ? (int)std::lrintf((wb[i] - zero) * inv_st) : 0;
                    if (qi < 0) qi = 0; else if (qi > 7) qi = 7;
                    q[i] = (uint8_t)qi;
                    sq_s += (double)qi; sq2_s += (double)(qi * qi); sqw_s += (double)qi * (double)wb[i];
                }
                double det = 128.0 * sq2_s - sq_s * sq_s;
                if (det > 1e-6) {
                    step = (float)((128.0 * sqw_s - sq_s * sum_w) / det);
                    zero = (float)((sum_w - (double)step * sq_s) / 128.0);
                } else break;
            }
            out_sz[b] = ((uint32_t)f32_to_fp16(zero) << 16) | (uint32_t)f32_to_fp16(step);
            uint32_t* qp = out_q + (size_t)b * 12ULL;
            // Low 2 bits: 8 uint32 words (byte-interleaved DP4A layout matching gemv_s2_dp4a / gemv_s3_dp4a)
            for (int u = 0; u < 8; ++u) {
                uint32_t word = 0u;
                const uint8_t* qu = q + (u << 4);
                for (int g = 0; g < 4; ++g) {
                    word |= ((uint32_t)(qu[g * 4 + 0] & 3u) << (2 * g +  0));
                    word |= ((uint32_t)(qu[g * 4 + 1] & 3u) << (2 * g +  8));
                    word |= ((uint32_t)(qu[g * 4 + 2] & 3u) << (2 * g + 16));
                    word |= ((uint32_t)(qu[g * 4 + 3] & 3u) << (2 * g + 24));
                }
                qp[u] = word;
            }
            // High 1 bit: 4 uint32 words (32 weights each -> byte-interleaved for DP4A!)
            for (int w32 = 0; w32 < 4; ++w32) {
                uint32_t hw = 0u;
                const uint8_t* qu = q + (w32 << 5);
                for (int g = 0; g < 8; ++g) {
                    hw |= (((uint32_t)(qu[g * 4 + 0] >> 2) & 1u) << (g +  0));
                    hw |= (((uint32_t)(qu[g * 4 + 1] >> 2) & 1u) << (g +  8));
                    hw |= (((uint32_t)(qu[g * 4 + 2] >> 2) & 1u) << (g + 16));
                    hw |= (((uint32_t)(qu[g * 4 + 3] >> 2) & 1u) << (g + 24));
                }
                qp[8 + w32] = hw;
            }
        }
    }

    // Pack one float row [K] (K multiple of 256) into 3.125-bpw Asymmetric 3-bit OLS Lloyd-Max g256 format!
    // Layout per 256 weights: two 128-weight blocks (12 uint32 each = 24 uint32 total) sharing ONE uint32 (step, zero)!
    static inline void pack_gpu_s3_f32_ols_g256(const float* w, int K, uint32_t* out_q, uint32_t* out_sz,
                                                bool use_fwht = false) {
        int ng = K >> 8;
        float wb[256];
        for (int b = 0; b < ng; ++b) {
            std::memcpy(wb, w + ((size_t)b << 8), 256 * sizeof(float));
            if (use_fwht) { fwht128_block(wb); fwht128_block(wb + 128); }
            double sum_w = 0.0;
            for (int i = 0; i < 256; ++i) sum_w += wb[i];
            float mean = (float)(sum_w / 256.0);
            double var = 0.0;
            for (int i = 0; i < 256; ++i) { double d = wb[i] - mean; var += d * d; }
            float rms = std::sqrt((float)(var / 256.0));
            float zero = mean - 2.2f * rms;
            float step = (rms > 1e-8f) ? ((4.4f * rms) / 7.0f) : 0.0f;
            uint8_t q[256];
            for (int iter = 0; iter < 5; ++iter) {
                float inv_st = (step > 1e-8f) ? (1.0f / step) : 0.0f;
                double sq_s = 0.0, sq2_s = 0.0, sqw_s = 0.0;
                for (int i = 0; i < 256; ++i) {
                    int qi = (inv_st > 0.0f) ? (int)std::lrintf((wb[i] - zero) * inv_st) : 0;
                    if (qi < 0) qi = 0; else if (qi > 7) qi = 7;
                    q[i] = (uint8_t)qi;
                    sq_s += (double)qi; sq2_s += (double)(qi * qi); sqw_s += (double)qi * (double)wb[i];
                }
                double det = 256.0 * sq2_s - sq_s * sq_s;
                if (det > 1e-6) {
                    step = (float)((256.0 * sqw_s - sq_s * sum_w) / det);
                    zero = (float)((sum_w - (double)step * sq_s) / 256.0);
                } else break;
            }
            out_sz[b] = ((uint32_t)f32_to_fp16(zero) << 16) | (uint32_t)f32_to_fp16(step);
            for (int h = 0; h < 2; ++h) {
                uint32_t* qp = out_q + (size_t)(b * 2 + h) * 12ULL;
                const uint8_t* qh = q + (h << 7);
                for (int u = 0; u < 8; ++u) {
                    uint32_t word = 0u;
                    const uint8_t* qu = qh + (u << 4);
                    for (int g = 0; g < 4; ++g) {
                        word |= ((uint32_t)(qu[g * 4 + 0] & 3u) << (2 * g +  0));
                        word |= ((uint32_t)(qu[g * 4 + 1] & 3u) << (2 * g +  8));
                        word |= ((uint32_t)(qu[g * 4 + 2] & 3u) << (2 * g + 16));
                        word |= ((uint32_t)(qu[g * 4 + 3] & 3u) << (2 * g + 24));
                    }
                    qp[u] = word;
                }
                for (int w32 = 0; w32 < 4; ++w32) {
                    uint32_t hw = 0u;
                    const uint8_t* qu = qh + (w32 << 5);
                    for (int g = 0; g < 8; ++g) {
                        hw |= (((uint32_t)(qu[g * 4 + 0] >> 2) & 1u) << (g +  0));
                        hw |= (((uint32_t)(qu[g * 4 + 1] >> 2) & 1u) << (g +  8));
                        hw |= (((uint32_t)(qu[g * 4 + 2] >> 2) & 1u) << (g + 16));
                        hw |= (((uint32_t)(qu[g * 4 + 3] >> 2) & 1u) << (g + 24));
                    }
                    qp[8 + w32] = hw;
                }
            }
        }
    }

    static inline void dequant_s4_row_f32(const uint32_t* sq, const uint16_t* ss, int K, float* out) {
        int ng = K >> 7;
        for (int b = 0; b < ng; ++b) {
            float sc4 = fp16_to_f32(ss[b]);
            const uint32_t* bq = sq + ((size_t)b << 4);
            float* o = out + ((size_t)b << 7);
            for (int u = 0; u < 16; ++u) {
                uint32_t word = bq[u];
                o[u * 8 + 0] = (float)((int)((word >>  0) & 15u) - 8) * sc4;
                o[u * 8 + 1] = (float)((int)((word >> 16) & 15u) - 8) * sc4;
                o[u * 8 + 2] = (float)((int)((word >>  4) & 15u) - 8) * sc4;
                o[u * 8 + 3] = (float)((int)((word >> 20) & 15u) - 8) * sc4;
                o[u * 8 + 4] = (float)((int)((word >>  8) & 15u) - 8) * sc4;
                o[u * 8 + 5] = (float)((int)((word >> 24) & 15u) - 8) * sc4;
                o[u * 8 + 6] = (float)((int)((word >> 12) & 15u) - 8) * sc4;
                o[u * 8 + 7] = (float)((int)((word >> 28) & 15u) - 8) * sc4;
            }
        }
    }

    // 3-Tier GPU-First Builder:
    //   Tier 2: packs top kh2 cold neurons per layer into GPU VRAM b_slab_s2 (2.25 bpw OLS, 432 GB/s GDDR6!)
    //   Tier 3: packs ONLY remaining (I - kh4 - kh2) coldest tail neurons into CPU cold_s2_g + cold_s2_ud!
    void build_gpu_s2_and_tail(VkBufferUsageFlags S, VkMemoryPropertyFlags DL) {
        auto t0 = std::chrono::steady_clock::now();
        const auto& C = model.cfg;
        int Lc = C.num_hidden_layers, H = C.hidden_size, I = C.intermediate_size;
        int nb128 = H >> 7;
        gpu_s2_gate.assign(Lc, S2Matrix{});
        gpu_s2_up.assign(Lc, S2Matrix{});
        gpu_s2_down.assign(Lc, S2Matrix{});
        gpu_s2_k.assign(Lc, 0);

        auto s2_mat_bytes = [&](int M, int K, uint64_t& out_qb, uint64_t& out_szb) -> uint64_t {
            out_qb  = (((uint64_t)M * (uint64_t)(K >> 2)) + 15ULL) & ~15ULL;
            int gs_sh = s2_use_g256 ? 8 : 7;
            out_szb = (((uint64_t)M * (uint64_t)(K >> gs_sh) * 4ULL) + 15ULL) & ~15ULL;
            return out_qb + out_szb;
        };
        auto s3_mat_bytes = [&](int M, int K, uint64_t& out_qb, uint64_t& out_szb) -> uint64_t {
            out_qb  = (((uint64_t)M * (uint64_t)(K >> 7) * 48ULL) + 15ULL) & ~15ULL;
            int gs_sh = gpu_s3_use_g256 ? 8 : 7;
            out_szb = (((uint64_t)M * (uint64_t)(K >> gs_sh) * 4ULL) + 15ULL) & ~15ULL;
            return out_qb + out_szb;
        };

        const uint64_t MAX_S2_SLAB = 3700ULL * 1048576ULL;
        uint64_t cur_s2[MAX_S2_SLABS] = {};
        s2_row_qb    = (size_t)nb128 * 32ULL;
        size_t sz_b  = (size_t)nb128 * 4ULL;
        s2_row_bytes = (s2_row_qb + sz_b + 15ULL) & ~15ULL;
        s2_g_stride  = (s2_row_bytes + 63ULL) & ~63ULL;
        s2_ud_off_d  = s2_row_bytes;
        s2_ud_stride = (s2_row_bytes * 2ULL + 63ULL) & ~63ULL;
        cold_s2_g_off.assign(Lc, 0);
        cold_s2_ud_off.assign(Lc, 0);
        uint64_t cur_cg = 0, cur_cud = 0;

        int kh2_align = ((s2_use_g256 && !gpu_s2_use_s3_d) || (gpu_s3_use_g256 && gpu_s2_use_s3_d)) ? 256 : 128;
        for (int li = 0; li < Lc; ++li) {
            int lkh4 = model.layers[li].gpu_hot_experts;
            int rem  = I - lkh4;
            int kh2  = std::min((rem / kh2_align) * kh2_align, (gpu_s2_k_auto / kh2_align) * kh2_align);
            gpu_s2_k[li] = kh2;
            if (kh2 > 0) {
                uint64_t qb_g, szb_g, qb_u, szb_u, qb_d, szb_d;
                uint64_t b_g = gpu_s2_use_s3_g ? s3_mat_bytes(kh2, H, qb_g, szb_g) : s2_mat_bytes(kh2, H, qb_g, szb_g);
                uint64_t b_u = gpu_s2_use_s3_u ? s3_mat_bytes(kh2, H, qb_u, szb_u) : s2_mat_bytes(kh2, H, qb_u, szb_u);
                uint64_t b_d = gpu_s2_use_s3_d ? s3_mat_bytes(H, kh2, qb_d, szb_d) : s2_mat_bytes(H, kh2, qb_d, szb_d);
                uint64_t layer_b = b_g + b_u + b_d;
                int sid = MAX_S2_SLABS - 1;
                for (int s = 0; s < MAX_S2_SLABS; ++s) {
                    if (cur_s2[s] + layer_b <= MAX_S2_SLAB) { sid = s; break; }
                }

                gpu_s2_gate[li] = {cur_s2[sid], cur_s2[sid] + qb_g, kh2, H, sid};
                cur_s2[sid] += b_g;

                gpu_s2_up[li] = {cur_s2[sid], cur_s2[sid] + qb_u, kh2, H, sid};
                cur_s2[sid] += b_u;

                gpu_s2_down[li] = {cur_s2[sid], cur_s2[sid] + qb_d, H, kh2, sid};
                cur_s2[sid] += b_d;
            }
            int k_tail = rem - kh2;
            cold_s2_g_off[li]  = cur_cg;  cur_cg  += (uint64_t)k_tail * (uint64_t)s2_g_stride;
            cold_s2_ud_off[li] = cur_cud; cur_cud += (uint64_t)k_tail * (uint64_t)s2_ud_stride;
        }
        uint64_t tot_s2_bytes = 0;
        for (int s = 0; s < MAX_S2_SLABS; ++s) tot_s2_bytes += cur_s2[s];
        if (tot_s2_bytes == 0) {
            for (int s = 0; s < MAX_S2_SLABS; ++s) b_slab_s2[s] = make_buf(256, S, DL);
            b_s2_inv_s = make_buf(256, S, DL);
            return;
        }

        // Exact RMSNorm-to-S2 Weight Folding (eliminates 100x-1000x pre_ff_ln channel outliers before FWHT-128 + 2-bit OLS!)
        if (const char* fa = std::getenv("OROCHI_S2_FOLD_ALPHA")) s2_fold_alpha = std::max(0.0f, std::min(1.0f, (float)std::atof(fa)));
        s2_fold_s.assign((size_t)Lc * H, 1.0f);
        s2_inv_s.assign((size_t)Lc * H, 1.0f);
        if (s2_fold_alpha > 0.0f) {
            for (int li = 0; li < Lc; ++li) {
                const auto& L = model.layers[li];
                uint32_t ln_off = L.has_post_norms ? L.pre_ff_ln_off : L.post_ln_off;
                const float* lnw = model.misc_f32.data() + ln_off;
                float* sf = s2_fold_s.data() + (size_t)li * H;
                float* si = s2_inv_s.data()  + (size_t)li * H;
                for (int c = 0; c < H; ++c) {
                    float g = C.one_plus_w_norm ? (1.0f + lnw[c]) : lnw[c];
                    float ag = std::fabs(g);
                    if (ag >= 1e-4f) {
                        float sc = (s2_fold_alpha == 1.0f) ? g : ((g < 0.0f ? -1.0f : 1.0f) * std::pow(ag, s2_fold_alpha));
                        sf[c] = sc;
                        si[c] = 1.0f / sc;
                    }
                }
            }
        }
        b_s2_inv_s = make_buf(std::max<uint64_t>(256ULL, (uint64_t)s2_inv_s.size() * 4ULL), S, DL);
        upload_chunked(b_s2_inv_s, s2_inv_s.data(), (uint64_t)s2_inv_s.size() * 4ULL);

        // Instant Zero-Swap Streaming Disk Cache for packed 3-Tier S2 slabs!
        // On cache hit, frees 11 GiB model.cpu_slab FIRST and streams GPU slabs straight from NVMe in 64 MiB chunks (0 GiB RAM spike -> 0 swap!)
        struct S2CacheHdr { uint64_t magic, s[MAX_S2_SLABS], cg, cud; };
        const uint64_t S2_MAGIC = 0x33534F524F434849ULL;
        std::string s2_cache_path;
        if (!model_cache_dir.empty() && !std::getenv("OROCHI_NO_CACHE")) {
            s2_cache_path = model_cache_dir + ".orochi_s2.v6."
                          + std::to_string(model.layers[0].gpu_hot_experts) + "_"
                          + std::to_string(gpu_s2_k[0]) + "_"
                          + (gpu_s2_use_s3_g ? "3" : "2") + (gpu_s2_use_s3_u ? "3" : "2") + (gpu_s2_use_s3_d ? "3" : "2") + "_"
                          + (gpu_s3_use_g256 ? "s3g256" : (s2_use_g256 ? "g256" : "g128")) + "_"
                          + (s2_use_fwht ? "fw1" : "fw0") + ".cache";
        }
        bool s2_cache_hit = false;
        if (!s2_cache_path.empty()) {
            if (FILE* f = std::fopen(s2_cache_path.c_str(), "rb")) {
                S2CacheHdr hdr{};
                bool hdr_ok = (std::fread(&hdr, sizeof(hdr), 1, f) == 1 && hdr.magic == S2_MAGIC && hdr.cg == cur_cg && hdr.cud == cur_cud);
                for (int s = 0; hdr_ok && s < MAX_S2_SLABS; ++s) if (hdr.s[s] != cur_s2[s]) hdr_ok = false;
                if (hdr_ok) {
                    if (!cpu_s2_up_s4) model.cpu_slab.clear(); // Free 4.73+ GiB RAM BEFORE streaming cache!
                    bool ok_rd = true;
                    const size_t CHUNK = 64ULL * 1024 * 1024;
                    VkBuf stg = make_buf(CHUNK, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                    for (int s = 0; s < MAX_S2_SLABS; ++s) {
                        uint64_t sz = std::max<uint64_t>(256ULL, cur_s2[s]);
                        b_slab_s2[s] = make_buf(sz, S, DL);
                        for (uint64_t off = 0; ok_rd && off < cur_s2[s]; off += CHUNK) {
                            size_t cur = (size_t)std::min<uint64_t>(CHUNK, cur_s2[s] - off);
                            if (std::fread(stg.mapped, 1, cur, f) != cur) { ok_rd = false; break; }
                            ORO_VK_CHECK(vkResetCommandBuffer(cmd, 0));
                            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                            ORO_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
                            VkBufferCopy reg{0, off, cur};
                            vkCmdCopyBuffer(cmd, stg.buf, b_slab_s2[s].buf, 1, &reg);
                            ORO_VK_CHECK(vkEndCommandBuffer(cmd));
                            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                            ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
                            ORO_VK_CHECK(vkQueueWaitIdle(queue));
                        }
                    }
                    free_buf(stg);
                    if (ok_rd && cur_cg > 0) {
                        cold_s2_g.assign(cur_cg, 0);
                        cold_s2_ud.assign(cur_cud, 0);
#ifdef MADV_HUGEPAGE
                        madvise(cold_s2_g.data(),  cold_s2_g.size(),  MADV_HUGEPAGE);
                        madvise(cold_s2_ud.data(), cold_s2_ud.size(), MADV_HUGEPAGE);
#endif
                        if (!oro_fread_chunked(f, cold_s2_g.data(), cur_cg)) ok_rd = false;
                        if (ok_rd && !oro_fread_chunked(f, cold_s2_ud.data(), cur_cud)) ok_rd = false;
                    }
                    s2_cache_hit = ok_rd;
                }
                std::fclose(f);
            }
        }

        if (!s2_cache_hit) {
        ByteSlab gpu_s2_host[MAX_S2_SLABS];
        for (int s = 0; s < MAX_S2_SLABS; ++s) gpu_s2_host[s].resize(std::max<uint64_t>(256ULL, cur_s2[s]));
        if (cur_cg > 0) {
            cold_s2_g.resize(cur_cg);
            cold_s2_ud.resize(cur_cud);
#ifdef MADV_HUGEPAGE
            madvise(cold_s2_g.data(),  cold_s2_g.size(),  MADV_HUGEPAGE);
            madvise(cold_s2_ud.data(), cold_s2_ud.size(), MADV_HUGEPAGE);
#endif
        }
        int perm128[128];
        s2_build_xq512_perm(perm128);
        const size_t nstr = cold_neuron_stride;
        const size_t o_gs = cold_off_gs, o_uq = cold_off_uq, o_us = cold_off_us, o_dq = cold_off_dq, o_ds = cold_off_ds;
        const int S2_CHUNK = 8;
        for (int li_b = 0; li_b < Lc; li_b += S2_CHUNK) {
        int li_e = std::min(Lc, li_b + S2_CHUNK);
        pool.run([&](int tid, int nt) {
            static constexpr int SH[8] = {0, 16, 4, 20, 8, 24, 12, 28};
            std::vector<float> frow(H), dtile;
            for (int li = li_b + tid; li < li_e; li += nt) {
                int lkh4 = model.layers[li].gpu_hot_experts;
                int lkc  = I - lkh4;
                int kh2  = gpu_s2_k[li];
                const uint8_t* src_l = model.cpu_slab.data() + dual_cold_layer_off[li];
                const float* sf = (s2_fold_alpha > 0.0f) ? (s2_fold_s.data() + (size_t)li * H) : nullptr;
                if (kh2 > 0) {
                    const auto& mg = gpu_s2_gate[li];
                    const auto& mu = gpu_s2_up[li];
                    const auto& md = gpu_s2_down[li];
                    uint32_t* gq_o = (uint32_t*)(gpu_s2_host[mg.slab_id].data() + mg.off_q);
                    uint32_t* gs_o = (uint32_t*)(gpu_s2_host[mg.slab_id].data() + mg.off_sz);
                    uint32_t* uq_o = (uint32_t*)(gpu_s2_host[mu.slab_id].data() + mu.off_q);
                    uint32_t* us_o = (uint32_t*)(gpu_s2_host[mu.slab_id].data() + mu.off_sz);
                    size_t w32_g = gpu_s2_use_s3_g ? (size_t)(nb128 * 12) : (size_t)(H >> 4);
                    size_t w32_u = gpu_s2_use_s3_u ? (size_t)(nb128 * 12) : (size_t)(H >> 4);
                    size_t sz_h  = (size_t)(H >> (s2_use_g256 ? 8 : 7));
                    size_t sz_s3 = (size_t)(H >> (gpu_s3_use_g256 ? 8 : 7));
                    for (int j = 0; j < kh2; ++j) {
                        const uint8_t* np = src_l + (size_t)j * nstr;
                        dequant_s4_row_f32((const uint32_t*)np, (const uint16_t*)(np + o_gs), H, frow.data());
                        if (sf) for (int c = 0; c < H; ++c) frow[c] *= sf[c];
                        if (gpu_s2_use_s3_g) {
                            if (gpu_s3_use_g256) pack_gpu_s3_f32_ols_g256(frow.data(), H, gq_o + (size_t)j * w32_g, gs_o + (size_t)j * sz_s3, s2_use_fwht);
                            else if (s2_use_full_fwht) { fwht_full_vec(frow.data(), H); pack_gpu_s3_f32_ols(frow.data(), H, gq_o + (size_t)j * w32_g, gs_o + (size_t)j * sz_s3, false); }
                            else pack_gpu_s3_f32_ols(frow.data(), H, gq_o + (size_t)j * w32_g, gs_o + (size_t)j * sz_s3, s2_use_fwht);
                        } else if (s2_use_g256) {
                            pack_gpu_s2_f32_ols_g256(frow.data(), H, gq_o + (size_t)j * w32_g, gs_o + (size_t)j * sz_h, s2_use_fwht);
                        } else if (s2_use_full_fwht) {
                            fwht_full_vec(frow.data(), H);
                            pack_gpu_s2_f32_ols(frow.data(), H, gq_o + (size_t)j * w32_g, gs_o + (size_t)j * sz_h, false);
                        } else {
                            pack_gpu_s2_f32_ols(frow.data(), H, gq_o + (size_t)j * w32_g, gs_o + (size_t)j * sz_h, s2_use_fwht);
                        }
                        dequant_s4_row_f32((const uint32_t*)(np + o_uq), (const uint16_t*)(np + o_us), H, frow.data());
                        if (sf) for (int c = 0; c < H; ++c) frow[c] *= sf[c];
                        if (gpu_s2_use_s3_u) {
                            if (gpu_s3_use_g256) pack_gpu_s3_f32_ols_g256(frow.data(), H, uq_o + (size_t)j * w32_u, us_o + (size_t)j * sz_s3, s2_use_fwht);
                            else if (s2_use_full_fwht) { fwht_full_vec(frow.data(), H); pack_gpu_s3_f32_ols(frow.data(), H, uq_o + (size_t)j * w32_u, us_o + (size_t)j * sz_s3, false); }
                            else pack_gpu_s3_f32_ols(frow.data(), H, uq_o + (size_t)j * w32_u, us_o + (size_t)j * sz_s3, s2_use_fwht);
                        } else if (s2_use_g256) {
                            pack_gpu_s2_f32_ols_g256(frow.data(), H, uq_o + (size_t)j * w32_u, us_o + (size_t)j * sz_h, s2_use_fwht);
                        } else if (s2_use_full_fwht) {
                            fwht_full_vec(frow.data(), H);
                            pack_gpu_s2_f32_ols(frow.data(), H, uq_o + (size_t)j * w32_u, us_o + (size_t)j * sz_h, false);
                        } else {
                            pack_gpu_s2_f32_ols(frow.data(), H, uq_o + (size_t)j * w32_u, us_o + (size_t)j * sz_h, s2_use_fwht);
                        }
                    }
                    // Tiled transpose-pack of W_down_s2 [H, kh2]
                    dtile.resize((size_t)128 * (size_t)kh2);
                    uint32_t* dq_o = (uint32_t*)(gpu_s2_host[md.slab_id].data() + md.off_q);
                    uint32_t* ds_o = (uint32_t*)(gpu_s2_host[md.slab_id].data() + md.off_sz);
                    size_t w32_k = gpu_s2_use_s3_d ? (size_t)((kh2 >> 7) * 12) : (size_t)(kh2 >> 4);
                    size_t sz_k  = gpu_s2_use_s3_d ? (size_t)(kh2 >> (gpu_s3_use_g256 ? 8 : 7)) : (size_t)(kh2 >> (s2_use_g256 ? 8 : 7));
                    for (int b = 0; b < nb128; ++b) {
                        for (int r = 0; r < kh2; ++r) {
                            const uint8_t* np = src_l + (size_t)r * nstr;
                            const uint32_t* srq = (const uint32_t*)(np + o_dq);
                            const uint16_t* srs = (const uint16_t*)(np + o_ds);
                            float sc = fp16_to_f32(srs[b]);
                            const uint32_t* bq = srq + ((size_t)b << 4);
                            for (int u = 0; u < 16; ++u) {
                                uint32_t w = bq[u];
                                for (int k = 0; k < 8; ++k)
                                    dtile[(size_t)(u * 8 + k) * (size_t)kh2 + (size_t)r] = (float)((int)((w >> SH[k]) & 0xFu) - 8) * sc;
                            }
                        }
                        for (int lh = 0; lh < 128; ++lh) {
                            int h = b * 128 + lh;
                            if (gpu_s2_use_s3_d) {
                                if (gpu_s3_use_g256)
                                    pack_gpu_s3_f32_ols_g256(dtile.data() + (size_t)lh * (size_t)kh2, kh2,
                                                             dq_o + (size_t)h * w32_k, ds_o + (size_t)h * sz_k, s2_use_fwht);
                                else
                                    pack_gpu_s3_f32_ols(dtile.data() + (size_t)lh * (size_t)kh2, kh2,
                                                        dq_o + (size_t)h * w32_k, ds_o + (size_t)h * sz_k, s2_use_fwht);
                            } else if (s2_use_g256)
                                pack_gpu_s2_f32_ols_g256(dtile.data() + (size_t)lh * (size_t)kh2, kh2,
                                                         dq_o + (size_t)h * w32_k, ds_o + (size_t)h * sz_k, s2_use_fwht);
                            else
                                pack_gpu_s2_f32_ols(dtile.data() + (size_t)lh * (size_t)kh2, kh2,
                                                    dq_o + (size_t)h * w32_k, ds_o + (size_t)h * sz_k, s2_use_fwht);
                        }
                    }
                }
                // Pack ONLY Tier-3 CPU tail [kh2 .. lkc-1] into cold_s2_g + cold_s2_ud!
                int k_tail = lkc - kh2;
                if (k_tail > 0) {
                    uint8_t* dg_l  = cold_s2_g.data()  + cold_s2_g_off[li];
                    uint8_t* dud_l = cold_s2_ud.data() + cold_s2_ud_off[li];
                    for (int j = 0; j < k_tail; ++j) {
                        const uint8_t* np = src_l + (size_t)(kh2 + j) * nstr;
                        uint8_t* gp = dg_l + (size_t)j * s2_g_stride;
                        if (s2_use_full_fwht) {
                            dequant_s4_row_f32((const uint32_t*)np, (const uint16_t*)(np + o_gs), H, frow.data());
                            if (sf) for (int c = 0; c < H; ++c) frow[c] *= sf[c];
                            fwht_full_vec(frow.data(), H);
                            pack_s2_f32_row_ols(frow.data(), H, gp, (uint16_t*)(gp + s2_row_qb), perm128);
                        } else {
                            pack_s2_row_ols((const uint32_t*)np, (const uint16_t*)(np + o_gs), H,
                                            gp, (uint16_t*)(gp + s2_row_qb), perm128, s2_use_fwht, sf);
                        }
                        uint8_t* up = dud_l + (size_t)j * s2_ud_stride;
                        if (s2_use_full_fwht) {
                            dequant_s4_row_f32((const uint32_t*)(np + o_uq), (const uint16_t*)(np + o_us), H, frow.data());
                            if (sf) for (int c = 0; c < H; ++c) frow[c] *= sf[c];
                            fwht_full_vec(frow.data(), H);
                            pack_s2_f32_row_ols(frow.data(), H, up, (uint16_t*)(up + s2_row_qb), perm128);
                        } else {
                            pack_s2_row_ols((const uint32_t*)(np + o_uq), (const uint16_t*)(np + o_us), H,
                                            up, (uint16_t*)(up + s2_row_qb), perm128, s2_use_fwht, sf);
                        }
                        uint8_t* dp = up + s2_ud_off_d;
                        pack_s2_row_ols((const uint32_t*)(np + o_dq), (const uint16_t*)(np + o_ds), H,
                                        dp, (uint16_t*)(dp + s2_row_qb), nullptr, s2_use_fwht, nullptr);
                    }
                }
            }
        });
#ifndef _WIN32
        if (!cpu_s2_up_s4 && model.cpu_slab.data()) {
            uint64_t off0 = dual_cold_layer_off[li_b];
            uint64_t off1 = (li_e < Lc) ? dual_cold_layer_off[li_e] : model.cpu_slab.size();
            uintptr_t p0 = ((uintptr_t)(model.cpu_slab.data() + off0) + 4095ULL) & ~4095ULL;
            uintptr_t p1 = ((uintptr_t)(model.cpu_slab.data() + off1)) & ~4095ULL;
            if (p1 > p0) madvise((void*)p0, (size_t)(p1 - p0), MADV_DONTNEED);
        }
#endif
        }
        if (!s2_cache_path.empty()) {
            std::string tmp = s2_cache_path + ".tmp";
            if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
                S2CacheHdr hdr{};
                hdr.magic = S2_MAGIC;
                for (int s = 0; s < MAX_S2_SLABS; ++s) hdr.s[s] = cur_s2[s];
                hdr.cg = cur_cg;
                hdr.cud = cur_cud;
                bool ok_wr = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1);
                for (int s = 0; ok_wr && s < MAX_S2_SLABS; ++s) {
                    if (cur_s2[s] > 0) ok_wr = oro_fwrite_chunked(f, gpu_s2_host[s].data(), cur_s2[s]);
                }
                if (ok_wr && cur_cg > 0)    ok_wr = oro_fwrite_chunked(f, cold_s2_g.data(), cur_cg);
                if (ok_wr && cur_cud > 0)   ok_wr = oro_fwrite_chunked(f, cold_s2_ud.data(), cur_cud);
                if (ok_wr && std::fflush(f) != 0) ok_wr = false;
                if (std::fclose(f) != 0) ok_wr = false;
                if (ok_wr) {
#ifdef _WIN32
                    MoveFileExA(tmp.c_str(), s2_cache_path.c_str(), MOVEFILE_REPLACE_EXISTING);
#else
                    std::rename(tmp.c_str(), s2_cache_path.c_str());
#endif
                } else {
                    std::remove(tmp.c_str());
                }
            }
        }
        for (int s = 0; s < MAX_S2_SLABS; ++s) {
            uint64_t sz = std::max<uint64_t>(256ULL, cur_s2[s]);
            b_slab_s2[s] = make_buf(sz, S, DL);
            if (cur_s2[s] > 0) upload_chunked(b_slab_s2[s], gpu_s2_host[s].data(), cur_s2[s]);
            gpu_s2_host[s].clear();
        }
        }
        gpu_s2_active = true;
        use_cold_s2 = true;
        spec_k = 0;
        cold_s3_mode = 0;
        s2_cand_k = 0;
        // Free 4.73 GiB unused CPU S4 cold slab when CPU tail doesn't need 4-bit W_up (prevents swap on 16-32 GB PCs!)
        if (!cpu_s2_up_s4) model.cpu_slab.clear();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        int kh4_0 = model.layers[0].gpu_hot_experts, kh2_0 = gpu_s2_k[0], kt_0 = I - kh4_0 - kh2_0;
        const char* t2_lbl = (gpu_s2_use_s3_g && gpu_s2_use_s3_u && gpu_s2_use_s3_d) ? "3-bit G+U+D" : ((gpu_s2_use_s3_g && gpu_s2_use_s3_u) ? "3-bit GU+2-bit D" : (gpu_s2_use_s3_gu ? "3/2-bit" : "2-bit"));
        int active_s2_slabs = 0;
        for (int s = 0; s < MAX_S2_SLABS; ++s) if (cur_s2[s] > 0) active_s2_slabs++;
        printf("[OROCHI 3-TIER] GPU 4-bit=%d + GPU %s(%s)=%d + CPU tail=%d / %d neurons (%.2f GiB S2 across %d slab%s%s) in %.1f ms\n",
               kh4_0, t2_lbl, (gpu_s3_use_g256 || s2_use_g256) ? "g256" : "g128", kh2_0, kt_0, I, (double)tot_s2_bytes / 1073741824.0,
               active_s2_slabs, (active_s2_slabs != 1) ? "s" : "", s2_cache_hit ? " · CACHE HIT" : "", ms);
        fflush(stdout);
    }

    // 2-row unrolled AVX-512 VNNI 2-bit dot product (halves xq512 L1 loads & doubles FMA ILP!)

    void build_cold_wdown_vnni() {
        auto t0 = std::chrono::steady_clock::now();
        const auto& C = model.cfg;
        int Lc = C.num_hidden_layers, H = C.hidden_size, I = C.intermediate_size;
        cold_gu_vnni_off.assign(Lc, 0);
        cold_wdown_vnni_off.assign(Lc, 0);
        cold_wdown_vnni_rstr.assign(Lc, 0);
        cold_wdown_vnni_rqb.assign(Lc, 0);
        size_t row_qb_h = (size_t)(H >> 1), row_sb_h = (size_t)(H >> 7) * 2ULL;
        size_t g_str  = (row_qb_h + row_sb_h + 63ULL) & ~63ULL;
        size_t ud_off_d = (row_qb_h + row_sb_h + 15ULL) & ~15ULL;
        size_t ud_str = (ud_off_d + row_qb_h + row_sb_h + 63ULL) & ~63ULL;
        cold_gu_vnni_str = g_str;
        uint64_t cur_g = 0, cur_ud = 0;
        for (int li = 0; li < Lc; ++li) {
            int kc = I - model.layers[li].gpu_hot_experts;
            if (kc <= 0) continue;
            cold_gu_vnni_off[li] = cur_g;
            cur_g += (uint64_t)kc * (uint64_t)g_str;
            cold_wdown_vnni_off[li] = cur_ud;
            cold_wdown_vnni_rqb[li] = ud_off_d;
            cold_wdown_vnni_rstr[li] = ud_str;
            cur_ud += (uint64_t)kc * (uint64_t)ud_str;
        }
        if (cur_g == 0) return;
        cold_gu_vnni.assign(cur_g, 0);
        cold_wdown_vnni.assign(cur_ud, 0);
#ifdef MADV_HUGEPAGE
        madvise(cold_gu_vnni.data(), cold_gu_vnni.size(), MADV_HUGEPAGE);
        madvise(cold_wdown_vnni.data(), cold_wdown_vnni.size(), MADV_HUGEPAGE);
#endif
        const size_t nstr = cold_neuron_stride;
        const size_t o_uq = cold_off_uq, o_dq = cold_off_dq;
        const size_t row_bytes = row_qb_h + row_sb_h;
        pool.run([&](int tid, int nt) {
            for (int li = tid; li < Lc; li += nt) {
                int kc = I - model.layers[li].gpu_hot_experts;
                if (kc <= 0) continue;
                const uint8_t* src_l = model.cpu_slab.data() + dual_cold_layer_off[li];
                uint8_t* dst_g  = cold_gu_vnni.data()    + cold_gu_vnni_off[li];
                uint8_t* dst_ud = cold_wdown_vnni.data() + cold_wdown_vnni_off[li];
                for (int j = 0; j < kc; ++j) {
                    const uint8_t* np = src_l + (size_t)j * nstr;
                    std::memcpy(dst_g + (size_t)j * g_str, np, row_bytes);
                    uint8_t* udp = dst_ud + (size_t)j * ud_str;
                    std::memcpy(udp, np + o_uq, row_bytes);
                    std::memcpy(udp + ud_off_d, np + o_dq, row_bytes);
                }
            }
        });
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[OROCHI COLD-SPLIT] Built Lossless Separated 4-bit S4 Cold Slabs (Gate=%.2f GiB + UpDown=%.2f GiB, MADV_HUGEPAGE) in %.1f ms!\n",
               (double)cold_gu_vnni.size() / 1073741824.0, (double)cold_wdown_vnni.size() / 1073741824.0, ms);
        fflush(stdout);
    }

    // Single-Pass 100% Exact 2-bit OLS Lloyd-Max Tier-3 CPU Tail (2-row unrolled VNNI + SYMMETRIC |SiLU(g)|!)
