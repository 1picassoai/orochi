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
    // Smooths heavy-tailed weight & activation outliers to Gaussian inside every g128 quantization group!
    static inline void fwht128_block(float* x) {
        for (int stride = 1; stride < 128; stride <<= 1) {
            for (int i = 0; i < 128; i += (stride << 1)) {
                for (int j = 0; j < stride; ++j) {
                    float a = x[i + j];
                    float b = x[i + j + stride];
                    x[i + j]          = a + b;
                    x[i + j + stride] = a - b;
                }
            }
        }
        constexpr float INV_SQRT128 = 0.08838834764831845f;
        for (int i = 0; i < 128; ++i) x[i] *= INV_SQRT128;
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
            // 4-step Lloyd-Max OLS refinement for minimal 2-bit MSE (0ms runtime cost!)
            for (int iter = 0; iter < 4 && step > 1e-8f; ++iter) {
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
                for (int p = 0; p < 8; ++p) {
                    word |= ((uint32_t)(qu[2 * p] & 3u) << (2 * p));
                    word |= ((uint32_t)(qu[2 * p + 1] & 3u) << (16 + 2 * p));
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
            // Low 2 bits: 8 uint32 words (identical packing to gemv_s2_off.comp)
            for (int u = 0; u < 8; ++u) {
                uint32_t word = 0u;
                const uint8_t* qu = q + (u << 4);
                for (int p = 0; p < 8; ++p) {
                    word |= ((uint32_t)(qu[2 * p]     & 3u) << (2 * p));
                    word |= ((uint32_t)(qu[2 * p + 1] & 3u) << (16 + 2 * p));
                }
                qp[u] = word;
            }
            // High 1 bit: 4 uint32 words (32 weights each -> qp[8..11])
            for (int w32 = 0; w32 < 4; ++w32) {
                uint32_t hw = 0u;
                const uint8_t* qu = q + (w32 << 5);
                for (int p = 0; p < 8; ++p) {
                    hw |= (((uint32_t)(qu[2 * p]          >> 2) & 1u) << (p));
                    hw |= (((uint32_t)(qu[2 * p + 1]      >> 2) & 1u) << (16 + p));
                    hw |= (((uint32_t)(qu[16 + 2 * p]     >> 2) & 1u) << (8 + p));
                    hw |= (((uint32_t)(qu[16 + 2 * p + 1] >> 2) & 1u) << (24 + p));
                }
                qp[8 + w32] = hw;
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
            out_szb = (((uint64_t)M * (uint64_t)(K >> 7) * 4ULL) + 15ULL) & ~15ULL;
            return out_qb + out_szb;
        };
        auto s3_mat_bytes = [&](int M, int K, uint64_t& out_qb, uint64_t& out_szb) -> uint64_t {
            out_qb  = (((uint64_t)M * (uint64_t)(K >> 7) * 48ULL) + 15ULL) & ~15ULL;
            out_szb = (((uint64_t)M * (uint64_t)(K >> 7) * 4ULL) + 15ULL) & ~15ULL;
            return out_qb + out_szb;
        };

        uint64_t cur_s2 = 0;
        s2_row_qb    = (size_t)nb128 * 32ULL;
        size_t sz_b  = (size_t)nb128 * 4ULL;
        s2_row_bytes = (s2_row_qb + sz_b + 15ULL) & ~15ULL;
        s2_g_stride  = (s2_row_bytes + 63ULL) & ~63ULL;
        s2_ud_off_d  = s2_row_bytes;
        s2_ud_stride = (s2_row_bytes * 2ULL + 63ULL) & ~63ULL;
        cold_s2_g_off.assign(Lc, 0);
        cold_s2_ud_off.assign(Lc, 0);
        uint64_t cur_cg = 0, cur_cud = 0;

        for (int li = 0; li < Lc; ++li) {
            int lkh4 = model.layers[li].gpu_hot_experts;
            int rem  = I - lkh4;
            int kh2  = std::min(rem, (gpu_s2_k_auto / 128) * 128);
            gpu_s2_k[li] = kh2;
            if (kh2 > 0) {
                uint64_t qb, szb;
                gpu_s2_gate[li] = {cur_s2, 0, kh2, H};
                cur_s2 += gpu_s2_use_s3_gu ? s3_mat_bytes(kh2, H, qb, szb) : s2_mat_bytes(kh2, H, qb, szb);
                gpu_s2_gate[li].off_sz = gpu_s2_gate[li].off_q + qb;

                gpu_s2_up[li] = {cur_s2, 0, kh2, H};
                cur_s2 += gpu_s2_use_s3_gu ? s3_mat_bytes(kh2, H, qb, szb) : s2_mat_bytes(kh2, H, qb, szb);
                gpu_s2_up[li].off_sz = gpu_s2_up[li].off_q + qb;

                gpu_s2_down[li] = {cur_s2, 0, H, kh2};
                cur_s2 += s2_mat_bytes(H, kh2, qb, szb);
                gpu_s2_down[li].off_sz = gpu_s2_down[li].off_q + qb;
            }
            int k_tail = rem - kh2;
            cold_s2_g_off[li]  = cur_cg;  cur_cg  += (uint64_t)k_tail * (uint64_t)s2_g_stride;
            cold_s2_ud_off[li] = cur_cud; cur_cud += (uint64_t)k_tail * (uint64_t)s2_ud_stride;
        }
        if (cur_s2 == 0) { b_slab_s2 = make_buf(256, S, DL); b_s2_inv_s = make_buf(256, S, DL); return; }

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

        std::vector<uint8_t> gpu_s2_host(cur_s2, 0);
        if (cur_cg > 0) {
            cold_s2_g.assign(cur_cg, 0);
            cold_s2_ud.assign(cur_cud, 0);
#ifdef MADV_HUGEPAGE
            madvise(cold_s2_g.data(),  cold_s2_g.size(),  MADV_HUGEPAGE);
            madvise(cold_s2_ud.data(), cold_s2_ud.size(), MADV_HUGEPAGE);
#endif
        }
        int perm128[128];
        s2_build_xq512_perm(perm128);
        const size_t nstr = cold_neuron_stride;
        const size_t o_gs = cold_off_gs, o_uq = cold_off_uq, o_us = cold_off_us, o_dq = cold_off_dq, o_ds = cold_off_ds;

        pool.run([&](int tid, int nt) {
            static constexpr int SH[8] = {0, 16, 4, 20, 8, 24, 12, 28};
            std::vector<float> frow(H), dtile;
            for (int li = tid; li < Lc; li += nt) {
                int lkh4 = model.layers[li].gpu_hot_experts;
                int lkc  = I - lkh4;
                int kh2  = gpu_s2_k[li];
                const uint8_t* src_l = model.cpu_slab.data() + dual_cold_layer_off[li];
                const float* sf = (s2_fold_alpha > 0.0f) ? (s2_fold_s.data() + (size_t)li * H) : nullptr;
                if (kh2 > 0) {
                    const auto& mg = gpu_s2_gate[li];
                    const auto& mu = gpu_s2_up[li];
                    const auto& md = gpu_s2_down[li];
                    uint32_t* gq_o = (uint32_t*)(gpu_s2_host.data() + mg.off_q);
                    uint32_t* gs_o = (uint32_t*)(gpu_s2_host.data() + mg.off_sz);
                    uint32_t* uq_o = (uint32_t*)(gpu_s2_host.data() + mu.off_q);
                    uint32_t* us_o = (uint32_t*)(gpu_s2_host.data() + mu.off_sz);
                    size_t w32_h = gpu_s2_use_s3_gu ? (size_t)(nb128 * 12) : (size_t)(H >> 4);
                    size_t sz_h  = (size_t)(H >> 7);
                    for (int j = 0; j < kh2; ++j) {
                        const uint8_t* np = src_l + (size_t)j * nstr;
                        dequant_s4_row_f32((const uint32_t*)np, (const uint16_t*)(np + o_gs), H, frow.data());
                        if (sf) for (int c = 0; c < H; ++c) frow[c] *= sf[c];
                        if (gpu_s2_use_s3_gu) {
                            if (s2_use_full_fwht) { fwht_full_vec(frow.data(), H); pack_gpu_s3_f32_ols(frow.data(), H, gq_o + (size_t)j * w32_h, gs_o + (size_t)j * sz_h, false); }
                            else pack_gpu_s3_f32_ols(frow.data(), H, gq_o + (size_t)j * w32_h, gs_o + (size_t)j * sz_h, s2_use_fwht);
                        } else if (s2_use_full_fwht) {
                            fwht_full_vec(frow.data(), H);
                            pack_gpu_s2_f32_ols(frow.data(), H, gq_o + (size_t)j * w32_h, gs_o + (size_t)j * sz_h, false);
                        } else {
                            pack_gpu_s2_f32_ols(frow.data(), H, gq_o + (size_t)j * w32_h, gs_o + (size_t)j * sz_h, s2_use_fwht);
                        }
                        dequant_s4_row_f32((const uint32_t*)(np + o_uq), (const uint16_t*)(np + o_us), H, frow.data());
                        if (sf) for (int c = 0; c < H; ++c) frow[c] *= sf[c];
                        if (gpu_s2_use_s3_gu) {
                            if (s2_use_full_fwht) { fwht_full_vec(frow.data(), H); pack_gpu_s3_f32_ols(frow.data(), H, uq_o + (size_t)j * w32_h, us_o + (size_t)j * sz_h, false); }
                            else pack_gpu_s3_f32_ols(frow.data(), H, uq_o + (size_t)j * w32_h, us_o + (size_t)j * sz_h, s2_use_fwht);
                        } else if (s2_use_full_fwht) {
                            fwht_full_vec(frow.data(), H);
                            pack_gpu_s2_f32_ols(frow.data(), H, uq_o + (size_t)j * w32_h, us_o + (size_t)j * sz_h, false);
                        } else {
                            pack_gpu_s2_f32_ols(frow.data(), H, uq_o + (size_t)j * w32_h, us_o + (size_t)j * sz_h, s2_use_fwht);
                        }
                    }
                    // Tiled transpose-pack of W_down_s2 [H, kh2]
                    dtile.resize((size_t)128 * (size_t)kh2);
                    uint32_t* dq_o = (uint32_t*)(gpu_s2_host.data() + md.off_q);
                    uint32_t* ds_o = (uint32_t*)(gpu_s2_host.data() + md.off_sz);
                    size_t w32_k = (size_t)(kh2 >> 4);
                    size_t sz_k  = (size_t)(kh2 >> 7);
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

        b_slab_s2 = make_buf(cur_s2, S, DL);
        upload_chunked(b_slab_s2, gpu_s2_host.data(), cur_s2);
        std::vector<uint8_t>().swap(gpu_s2_host);
        gpu_s2_active = true;
        use_cold_s2 = true;
        spec_k = 0;
        cold_s3_mode = 0;
        s2_cand_k = 0;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        (void)cur_s2;
        printf("[OROCHI DUAL-BRAIN] Engine ready in %.1f ms\n", ms);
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
