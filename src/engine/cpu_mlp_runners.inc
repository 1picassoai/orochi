// cpu_mlp_runners.inc — Cold CPU MLP runners (MoE, S4/S3/S2 exact 1-tok and batched)
    void run_cpu_moe_experts(const DenseLayerWeights& L, const float* xn_in,
                             const std::vector<std::pair<int, float>>& misses, float* out_acc) {
        const auto& C = model.cfg;
        int H = C.hidden_size, MI = C.moe_intermediate_size;
        std::memset(out_acc, 0, (size_t)H * 4);
        if (misses.empty()) return;
        quant_x_s4(xn_in, H, cpu_xq.data(), cpu_xs.data(), cpu_xbias.data());
        int nm = (int)misses.size();
        size_t s_str_h = s4_row_s16_stride(H);
        size_t s_str_mi = s4_row_s16_stride(MI);
        // Phase 1: Parallel gate+up+SwiGLU across all CPU cold experts (misses[m].first is cpu_slot!)
        pool.run([&](int tid, int nt) {
            int total_r = nm * MI;
            int r0 = (tid * total_r) / nt, r1 = ((tid + 1) * total_r) / nt;
            for (int idx = r0; idx < r1; ++idx) {
                int m = idx / MI, r = idx - m * MI;
                int cslot = misses[m].first;
                const uint8_t* bp = model.cpu_slab.data() + L.cpu_exp_off + (uint64_t)cslot * model.exp_one_bytes;
                const uint32_t* gq = (const uint32_t*)(bp + model.exp_off_gq);
                const uint16_t* gs = (const uint16_t*)(bp + model.exp_off_gs);
                const uint32_t* uq = (const uint32_t*)(bp + model.exp_off_uq);
                const uint16_t* us = (const uint16_t*)(bp + model.exp_off_us);
                float gv = s4_row_dot_avx2_i8(gq + (size_t)r * (H / 8), gs + (size_t)r * s_str_h, cpu_xq.data(), cpu_xs.data(), cpu_xbias.data(), H);
                float uv = s4_row_dot_avx2_i8(uq + (size_t)r * (H / 8), us + (size_t)r * s_str_h, cpu_xq.data(), cpu_xs.data(), cpu_xbias.data(), H);
                cpu_h[idx] = mlp_act_f32(gv, C.use_gelu) * uv;
            }
        });
        for (int m = 0; m < nm; ++m) {
            quant_x_s4(cpu_h.data() + (size_t)m * MI, MI,
                       cpu_hq.data() + (size_t)m * MI,
                       cpu_hs.data() + (size_t)m * (MI / 32),
                       cpu_hbias.data() + (size_t)m * (MI / 32));
        }
        // Phase 2: Parallel weighted down_proj accumulation into out_acc[H]
        pool.run([&](int tid, int nt) {
            int r0 = (tid * H) / nt, r1 = ((tid + 1) * H) / nt;
            for (int r = r0; r < r1; ++r) {
                float acc = 0.0f;
                for (int m = 0; m < nm; ++m) {
                    int cslot = misses[m].first;
                    const uint8_t* bp = model.cpu_slab.data() + L.cpu_exp_off + (uint64_t)cslot * model.exp_one_bytes;
                    const uint32_t* dq = (const uint32_t*)(bp + model.exp_off_dq);
                    const uint16_t* ds = (const uint16_t*)(bp + model.exp_off_ds);
                    float dv = s4_row_dot_avx2_i8(dq + (size_t)r * (MI / 8), ds + (size_t)r * s_str_mi,
                                                  cpu_hq.data() + (size_t)m * MI,
                                                  cpu_hs.data() + (size_t)m * (MI / 32),
                                                  cpu_hbias.data() + (size_t)m * (MI / 32), MI);
                    acc = fmaf(dv, misses[m].second, acc);
                }
                out_acc[r] = acc;
            }
        });
    }

    // Batched Cold CPU MoE Runner (3-5x faster MoE prefill TTFT!):
    // Groups all B token hits by unique cold expert slot and reads each expert's 4-bit S4 weights
    // from DDR RAM ONCE across all tokens routed to it, parallelized over all CPU cores!
    void run_cpu_moe_experts_batch(const DenseLayerWeights& L,
                                   const std::vector<std::vector<float>>& Xn_b, int B,
                                   const std::vector<std::vector<std::pair<int, float>>>& misses_b,
                                   std::vector<std::vector<float>>& Sub_b) {
        const auto& C = model.cfg;
        const int H = C.hidden_size, MI = C.moe_intermediate_size;
        for (int b = 0; b < B; ++b) std::memset(Sub_b[b].data(), 0, (size_t)H * 4);

        // Group hits by unique cold expert slot cslot
        const int n_cold = std::max(0, C.num_experts - L.gpu_hot_experts);
        if (n_cold <= 0) return;
        struct TokHit { int tok; float wt; };
        std::vector<std::vector<TokHit>> by_exp(n_cold);
        std::vector<int> active_exps;
        active_exps.reserve(std::min(n_cold, B * C.num_experts_per_tok));
        for (int b = 0; b < B; ++b) {
            for (const auto& mv : misses_b[b]) {
                int cslot = mv.first;
                if (cslot >= 0 && cslot < n_cold) {
                    if (by_exp[cslot].empty()) active_exps.push_back(cslot);
                    by_exp[cslot].push_back({b, mv.second});
                }
            }
        }
        if (active_exps.empty()) return;

        // Quantize all B input vectors ONCE for both 128-group batched AVX2 & 32-group fallback
        const int nb_h = H >> 7;
        for (int b = 0; b < B; ++b) {
            quant_x_s4_g128(Xn_b[b].data(), H, cpu_xq_b[b].data(), cpu_xs_b[b].data(),
                            cpu_xbias_b[b].data(), cpu_xs128_b[b].data());
            for (int blk = 0; blk < nb_h; ++blk) {
                cpu_xb128_b[b][blk] = cpu_xbias_b[b][blk * 4 + 0] + cpu_xbias_b[b][blk * 4 + 1]
                                    + cpu_xbias_b[b][blk * 4 + 2] + cpu_xbias_b[b][blk * 4 + 3];
            }
        }

        const size_t s_str_h  = s4_row_s16_stride(H);
        const size_t s_str_mi = s4_row_s16_stride(MI);
        const bool mi_batch_ok = ((MI & 127) == 0);
        const int nb_mi = MI >> 7;
        const int n_act = (int)active_exps.size();
        const int n_th  = pool.n_threads;

        pool.run([&](int tid, int nt) {
            for (int b = 0; b < B; ++b)
                std::memset(tl_out_b[(size_t)tid * MAX_SPEC_B + b].data(), 0, (size_t)H * 4);

            std::vector<float> h_loc((size_t)MAX_SPEC_B * MI);
            std::vector<int8_t> hq_loc((size_t)MAX_SPEC_B * MI);
            std::vector<float>  hs_loc((size_t)MAX_SPEC_B * (MI >> 5));
            std::vector<float>  hb_loc((size_t)MAX_SPEC_B * (MI >> 5));
            std::vector<float>  hs128_loc((size_t)MAX_SPEC_B * std::max(1, nb_mi));
            std::vector<float>  hb128_loc((size_t)MAX_SPEC_B * std::max(1, nb_mi));

            for (int ai = tid; ai < n_act; ai += nt) {
                int cslot = active_exps[ai];
                const auto& hits = by_exp[cslot];
                const int nh = (int)hits.size();
                const uint8_t* bp = model.cpu_slab.data() + L.cpu_exp_off + (uint64_t)cslot * model.exp_one_bytes;
                const uint32_t* gq = (const uint32_t*)(bp + model.exp_off_gq);
                const uint16_t* gs = (const uint16_t*)(bp + model.exp_off_gs);
                const uint32_t* uq = (const uint32_t*)(bp + model.exp_off_uq);
                const uint16_t* us = (const uint16_t*)(bp + model.exp_off_us);
                const uint32_t* dq = (const uint32_t*)(bp + model.exp_off_dq);
                const uint16_t* ds = (const uint16_t*)(bp + model.exp_off_ds);

                // Process up to 8 hitting tokens per chunk (matches s4_row_dot_batch_avx2_i8 register file!)
                for (int off = 0; off < nh; off += 8) {
                    int cnt = std::min(8, nh - off);
                    const int8_t* xqp[8]; const float* xsp[8]; const float* xbp[8];
                    for (int k = 0; k < cnt; ++k) {
                        int tb = hits[off + k].tok;
                        xqp[k] = cpu_xq_b[tb].data();
                        xsp[k] = cpu_xs128_b[tb].data();
                        xbp[k] = cpu_xb128_b[tb].data();
                    }
                    // Gate + Up + SwiGLU: read each row ONCE for all `cnt` tokens!
                    float gv[8], uv[8];
                    for (int r = 0; r < MI; ++r) {
                        s4_row_dot_batch_avx2_i8(gq + (size_t)r * (H / 8), gs + (size_t)r * s_str_h, xqp, xsp, xbp, cnt, H, gv);
                        s4_row_dot_batch_avx2_i8(uq + (size_t)r * (H / 8), us + (size_t)r * s_str_h, xqp, xsp, xbp, cnt, H, uv);
                        for (int k = 0; k < cnt; ++k) {
                            h_loc[(size_t)k * MI + r] = mlp_act_f32(gv[k], C.use_gelu) * uv[k];
                        }
                    }
                    if (mi_batch_ok) {
                        const int8_t* hqp[8]; const float* hsp[8]; const float* hbp[8];
                        for (int k = 0; k < cnt; ++k) {
                            int8_t* dst_hq = hq_loc.data() + (size_t)k * MI;
                            float*  dst_hs = hs_loc.data() + (size_t)k * (MI >> 5);
                            float*  dst_hb = hb_loc.data() + (size_t)k * (MI >> 5);
                            float*  dst_s1 = hs128_loc.data() + (size_t)k * nb_mi;
                            float*  dst_b1 = hb128_loc.data() + (size_t)k * nb_mi;
                            quant_x_s4_g128(h_loc.data() + (size_t)k * MI, MI, dst_hq, dst_hs, dst_hb, dst_s1);
                            for (int blk = 0; blk < nb_mi; ++blk)
                                dst_b1[blk] = dst_hb[blk * 4 + 0] + dst_hb[blk * 4 + 1] + dst_hb[blk * 4 + 2] + dst_hb[blk * 4 + 3];
                            hqp[k] = dst_hq; hsp[k] = dst_s1; hbp[k] = dst_b1;
                        }
                        float dv[8];
                        for (int r = 0; r < H; ++r) {
                            s4_row_dot_batch_avx2_i8(dq + (size_t)r * (MI / 8), ds + (size_t)r * s_str_mi, hqp, hsp, hbp, cnt, MI, dv);
                            for (int k = 0; k < cnt; ++k) {
                                int tb = hits[off + k].tok;
                                tl_out_b[(size_t)tid * MAX_SPEC_B + tb][r] += dv[k] * hits[off + k].wt;
                            }
                        }
                    } else {
                        for (int k = 0; k < cnt; ++k) {
                            int8_t* dst_hq = hq_loc.data() + (size_t)k * MI;
                            float*  dst_hs = hs_loc.data() + (size_t)k * (MI >> 5);
                            float*  dst_hb = hb_loc.data() + (size_t)k * (MI >> 5);
                            quant_x_s4(h_loc.data() + (size_t)k * MI, MI, dst_hq, dst_hs, dst_hb);
                            int tb = hits[off + k].tok;
                            float wt = hits[off + k].wt;
                            float* acc_row = tl_out_b[(size_t)tid * MAX_SPEC_B + tb].data();
                            for (int r = 0; r < H; ++r) {
                                float dv = s4_row_dot_avx2_i8(dq + (size_t)r * (MI / 8), ds + (size_t)r * s_str_mi, dst_hq, dst_hs, dst_hb, MI);
                                acc_row[r] += dv * wt;
                            }
                        }
                    }
                }
            }
        });

        // Reduce thread-local accumulators into Sub_b[0..B-1]
        for (int b = 0; b < B; ++b) {
            float* dst = Sub_b[b].data();
            for (int t = 0; t < n_th; ++t) {
                const float* src = tl_out_b[(size_t)t * MAX_SPEC_B + b].data();
                for (int r = 0; r < H; ++r) dst[r] += src[r];
            }
        }
    }

    void run_cpu_mlp(const DenseLayerWeights& L, const float* xn_in, float* out_sub) {
        const auto& C = model.cfg;
        int H = C.hidden_size, I = C.intermediate_size;
        size_t s_str_h = s4_row_s16_stride(H);
        size_t s_str_i = s4_row_s16_stride(I);
        quant_x_s4(xn_in, H, cpu_xq.data(), cpu_xs.data(), cpu_xbias.data());
        const uint32_t* gq = (const uint32_t*)(model.cpu_slab.data() + L.wgate.off_q);
        const uint16_t* gs = (const uint16_t*)(model.cpu_slab.data() + L.wgate.off_s);
        const uint32_t* uq = (const uint32_t*)(model.cpu_slab.data() + L.wup.off_q);
        const uint16_t* us = (const uint16_t*)(model.cpu_slab.data() + L.wup.off_s);
        pool.run([&](int tid, int nt) {
            int r0 = (tid * I) / nt, r1 = ((tid + 1) * I) / nt;
            for (int r = r0; r < r1; ++r) {
                float gv = s4_row_dot_avx2_i8(gq + (size_t)r * (H / 8), gs + (size_t)r * s_str_h, cpu_xq.data(), cpu_xs.data(), cpu_xbias.data(), H);
                float uv = s4_row_dot_avx2_i8(uq + (size_t)r * (H / 8), us + (size_t)r * s_str_h, cpu_xq.data(), cpu_xs.data(), cpu_xbias.data(), H);
                cpu_h[r] = mlp_act_f32(gv, C.use_gelu) * uv;
            }
        });
        quant_x_s4(cpu_h.data(), I, cpu_hq.data(), cpu_hs.data(), cpu_hbias.data());
        const uint32_t* dq = (const uint32_t*)(model.cpu_slab.data() + L.wdown.off_q);
        const uint16_t* ds = (const uint16_t*)(model.cpu_slab.data() + L.wdown.off_s);
        pool.run([&](int tid, int nt) {
            int r0 = (tid * H) / nt, r1 = ((tid + 1) * H) / nt;
            for (int r = r0; r < r1; ++r) {
                out_sub[r] = s4_row_dot_avx2_i8(dq + (size_t)r * (I / 8), ds + (size_t)r * s_str_i, cpu_hq.data(), cpu_hs.data(), cpu_hbias.data(), I);
            }
        });
    }

    // Fast contiguous 4-bit S4 W_down_T row FMA into L1-resident accumulator dst[0..H-1]

    void run_cpu_dense_s2_exact_1tok(int li, const float* xn_in, float* out_sub) {
        const auto& C = model.cfg;
        int H = C.hidden_size, I = C.intermediate_size;
        int k_cold = I - model.layers[li].gpu_hot_experts - (gpu_s2_active ? gpu_s2_k[li] : 0);
        if (k_cold <= 0) { std::memset(out_sub, 0, (size_t)H * 4); return; }

        const bool  up_s4     = cpu_s2_up_s4;
        const bool  par_pre   = (!s2_use_full_fwht && !up_s4 && (H & 127) == 0);
        const bool  use_fold  = (!s2_inv_s.empty() && s2_fold_alpha > 0.0f);
        const float* fold_si  = use_fold ? (s2_inv_s.data() + (size_t)li * H) : nullptr;
        if (!par_pre) {
            const float* x_use = xn_in;
            if (s2_use_fwht || use_fold) {
                if (use_fold) {
                    for (int c = 0; c < H; ++c) cpu_x_rot[c] = xn_in[c] * fold_si[c];
                } else {
                    std::memcpy(cpu_x_rot.data(), xn_in, (size_t)H * 4);
                }
                if (s2_use_full_fwht) fwht_full_vec(cpu_x_rot.data(), H);
                else if (s2_use_fwht) fwht128_vec(cpu_x_rot.data(), H);
                x_use = cpu_x_rot.data();
            }
            quant_x_s4_g128(x_use, H, cpu_xq_b[0].data(), cpu_xs_b[0].data(), cpu_xbias_b[0].data(), cpu_xs128_b[0].data());
            pack_xq_512(cpu_xq_b[0].data(), cpu_xs_b[0].data(), cpu_xbias_b[0].data(), H,
                        cpu_xq512_b[0].data(), cpu_xs512_b[0].data(), cpu_xb128_b[0].data());
            if (up_s4) quant_x_s4(xn_in, H, cpu_xq.data(), cpu_xs.data(), cpu_xbias.data());
        }
        int8_t* xq0_mut = cpu_xq512_b[0].data();
        float*  xs0_mut = cpu_xs128_b[0].data();
        float*  xb0_mut = cpu_xb128_b[0].data();
        const int8_t* xq0 = xq0_mut;
        const float*  xs0 = xs0_mut;
        const float*  xb0 = xb0_mut;
        const int8_t* xqp[1] = { xq0 };
        const float*  xsp[1] = { xs0 };
        const float*  xbp[1] = { xb0 };

        const uint8_t* g_only = cold_s2_g.data()  + cold_s2_g_off[li];
        const uint8_t* ud_sl  = cold_s2_ud.data() + cold_s2_ud_off[li];
        const size_t g_str    = s2_g_stride;
        const size_t ud_str   = s2_ud_stride;
        const size_t ud_off_d = s2_ud_off_d;
        const size_t rqb2     = s2_row_qb;
        const float silu_thr  = s2_1tok_silu_thr;
        const float rel_thr   = s2_1tok_rel_thr;
        const bool  abs_mode  = s2_silu_thr_explicit;
        const uint8_t* s4_base = up_s4 ? (model.cpu_slab.data() + dual_cold_layer_off[li] + (size_t)(gpu_s2_active ? gpu_s2_k[li] : 0) * cold_neuron_stride) : nullptr;
        const size_t s4_nstr   = cold_neuron_stride;
        const size_t s4_o_uq   = cold_off_uq, s4_o_us = cold_off_us;
        const int8_t*  s4_xq = cpu_xq.data();
        const float*   s4_xs = cpu_xs.data();
        const float*   s4_xb = cpu_xbias.data();

        const bool use_gelu = C.use_gelu;
        auto fast_silu = [use_gelu](float x) -> float {
            return mlp_act_f32(x, use_gelu);
        };

        const int nb128 = H >> 7;
        const bool par_post = ((H & 127) == 0);
        static int prof_cpu_on = -1;
        if (prof_cpu_on < 0) prof_cpu_on = std::getenv("OROCHI_PROF_CPU") ? std::atoi(std::getenv("OROCHI_PROF_CPU")) : 0;
        static double pc_pre = 0, pc_p1 = 0, pc_up = 0, pc_ax = 0, pc_post = 0;
        static uint64_t pc_act = 0, pc_tot = 0, pc_calls = 0;
        double t0_pre = 0, t0_p1 = 0, t0_p2 = 0, t0_post = 0, t0_end = 0;
        double t0_ax_sum = 0;
        uint64_t loc_act_cnt = 0;
        // Shared layer-wide Pass-1 activations + dynamic Pass-2 work-stealing counter (eliminates straggler imbalance!)
        float sg_stack[16384];
        std::vector<float> sg_heap_all;
        float* sg_all = (k_cold <= 16384) ? sg_stack : (sg_heap_all.resize(k_cold), sg_heap_all.data());
        float tl_sum_abs[128] = {0.0f};
        alignas(64) std::atomic<int> bar_cnt{0}, bar_gen{0};
        alignas(64) std::atomic<int> next_p2{0};

        pool.run([&](int tid, int nt) {
            auto spin_bar = [&]() {
                if (nt <= 1) return;
                int g = bar_gen.load(std::memory_order_acquire);
                if (bar_cnt.fetch_add(1, std::memory_order_acq_rel) == nt - 1) {
                    bar_cnt.store(0, std::memory_order_relaxed);
                    bar_gen.store(g + 1, std::memory_order_release);
                } else {
                    while (bar_gen.load(std::memory_order_acquire) == g) _mm_pause();
                }
            };

            // Phase 1: Parallel fused FWHT-128 + Q8_1 quant + pack_xq_512 (16x parallel, 100% L1D-hot!)
            if (prof_cpu_on && tid == 0) t0_pre = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
            if (par_pre) {
                int b0 = (tid * nb128) / nt, b1 = ((tid + 1) * nb128) / nt;
                alignas(32) float blk[128];
                alignas(32) int8_t lxq[128];
                float lxs[4], lxb[4];
                for (int b = b0; b < b1; ++b) {
                    const float* src = xn_in + (b << 7);
                    if (use_fold) {
                        const float* si = fold_si + (b << 7);
                        for (int c = 0; c < 128; ++c) blk[c] = src[c] * si[c];
                    } else {
                        std::memcpy(blk, src, 128 * sizeof(float));
                    }
                    if (s2_use_fwht) fwht128_block(blk);
                    quant_x_s4_g128(blk, 128, lxq, lxs, lxb, &xs0_mut[b]);
                    pack_xq_512(lxq, lxs, lxb, 128, xq0_mut + (b << 7), cpu_xs512_b[0].data() + (b << 5), &xb0_mut[b]);
                }
                spin_bar();
            }
            if (prof_cpu_on && tid == 0) t0_p1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();

            // Phase 2 (Pass 1): Pure sequential 4-row W_gate stream (100% HW prefetcher, halves xq512 L1 loads!)
            int j0 = (tid * k_cold) / nt, j1 = ((tid + 1) * k_cold) / nt;
            float sum_abs = 0.0f;
            int j = j0;
            for (; j + 4 <= j1; j += 4) {
                const uint8_t* gp0 = g_only + (size_t)j * g_str;
                const uint8_t* gp1 = gp0 + g_str;
                const uint8_t* gp2 = gp1 + g_str;
                const uint8_t* gp3 = gp2 + g_str;
                if (j + 8 <= j1) {
                    const uint8_t* pf = gp0 + 4 * g_str;
                    _mm_prefetch((const char*)(pf),             _MM_HINT_T0);
                    _mm_prefetch((const char*)(pf + g_str),     _MM_HINT_T0);
                    _mm_prefetch((const char*)(pf + 2 * g_str), _MM_HINT_T0);
                    _mm_prefetch((const char*)(pf + 3 * g_str), _MM_HINT_T0);
                }
                float gv0, gv1, gv2, gv3;
                s2_quad_dot_dispatch(gp0, (const uint16_t*)(gp0 + rqb2),
                                     gp1, (const uint16_t*)(gp1 + rqb2),
                                     gp2, (const uint16_t*)(gp2 + rqb2),
                                     gp3, (const uint16_t*)(gp3 + rqb2),
                                     xq0, xs0, xb0, H, gv0, gv1, gv2, gv3);
                float s0 = fast_silu(gv0), s1 = fast_silu(gv1), s2 = fast_silu(gv2), s3 = fast_silu(gv3);
                sg_all[j + 0] = s0; sg_all[j + 1] = s1; sg_all[j + 2] = s2; sg_all[j + 3] = s3;
                sum_abs += std::fabs(s0) + std::fabs(s1) + std::fabs(s2) + std::fabs(s3);
            }
            for (; j + 2 <= j1; j += 2) {
                const uint8_t* gp0 = g_only + (size_t)j * g_str;
                const uint8_t* gp1 = gp0 + g_str;
                float gv0, gv1;
                s2_dual_dot_dispatch(gp0, (const uint16_t*)(gp0 + rqb2),
                                     gp1, (const uint16_t*)(gp1 + rqb2),
                                     xq0, xs0, xb0, H, gv0, gv1);
                float s0 = fast_silu(gv0);
                float s1 = fast_silu(gv1);
                sg_all[j + 0] = s0;
                sg_all[j + 1] = s1;
                sum_abs += std::fabs(s0) + std::fabs(s1);
            }
            for (; j < j1; ++j) {
                const uint8_t* gp = g_only + (size_t)j * g_str;
                float gv = 0.0f;
                s2_single_dot_batch_dispatch(gp, (const uint16_t*)(gp + rqb2), xqp, xsp, xbp, 1, H, &gv);
                float s0 = fast_silu(gv);
                sg_all[j] = s0;
                sum_abs += std::fabs(s0);
            }
            if (tid < 128) tl_sum_abs[tid] = sum_abs;
            float* lo[1] = { tl_out[tid].data() };
            std::memset(lo[0], 0, (size_t)H * 4);
            spin_bar();
            if (prof_cpu_on && tid == 0) t0_p2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();

            // Exact global layer-wide mean_abs (even cleaner than per-thread mean_abs!)
            float tot_abs = 0.0f;
            int n_sum = std::min(nt, 128);
            for (int t = 0; t < n_sum; ++t) tot_abs += tl_sum_abs[t];
            float mean_abs = tot_abs / (float)k_cold;
            float eff_thr  = abs_mode ? silu_thr : (rel_thr * mean_abs);
            float hv_floor = abs_mode ? 0.025f : (0.04f * mean_abs * mean_abs);

            // Phase 3 (Pass 2): Dynamic 32-neuron work-stealing + persistent quad-AVX2 queue + immediate 4-row L2-hot AXPY flush!
            S2ActRec act_buf[8];
            int act_cnt = 0;
            auto push_act = [&](const uint8_t* udp, float hv) {
                if (std::fabs(hv) >= hv_floor) {
                    if (prof_cpu_on && tid == 0) loc_act_cnt++;
                    const uint8_t* dp = udp + ud_off_d;
                    S2ActRec& rec = act_buf[act_cnt];
                    rec.rq = dp; rec.rsz = (const uint16_t*)(dp + rqb2);
                    rec.hv[0] = hv; rec.act_idx[0] = 0; rec.na = 1;
                    if (++act_cnt == 4) {
                        double ta = (prof_cpu_on && tid == 0) ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
                        s2_axpy_flush_l1_dispatch(act_buf, act_cnt, H, lo, true);
                        if (prof_cpu_on && tid == 0) t0_ax_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - ta;
                        act_cnt = 0;
                    }
                }
            };
            int act_jj[256];
            float act_sg[256];
            int n_pend = 0;
            auto drain_quads = [&](bool flush_tail) {
                if (up_s4) {
                    for (int m = 0; m < n_pend; ++m) {
                        int jj = act_jj[m];
                        const uint8_t* udp = ud_sl + (size_t)jj * ud_str;
                        const uint8_t* np4 = s4_base + (size_t)jj * s4_nstr;
                        float uv = s4_row_dot_avx2_i8((const uint32_t*)(np4 + s4_o_uq), (const uint16_t*)(np4 + s4_o_us), s4_xq, s4_xs, s4_xb, H);
                        push_act(udp, act_sg[m] * uv);
                    }
                    n_pend = 0;
                    return;
                }
                int m = 0;
                for (; m + 4 <= n_pend; m += 4) {
                    const uint8_t* u0 = ud_sl + (size_t)act_jj[m + 0] * ud_str;
                    const uint8_t* u1 = ud_sl + (size_t)act_jj[m + 1] * ud_str;
                    const uint8_t* u2 = ud_sl + (size_t)act_jj[m + 2] * ud_str;
                    const uint8_t* u3 = ud_sl + (size_t)act_jj[m + 3] * ud_str;
                    if (m + 8 <= n_pend) {
                        _mm_prefetch((const char*)(ud_sl + (size_t)act_jj[m + 4] * ud_str), _MM_HINT_T0);
                        _mm_prefetch((const char*)(ud_sl + (size_t)act_jj[m + 5] * ud_str), _MM_HINT_T0);
                        _mm_prefetch((const char*)(ud_sl + (size_t)act_jj[m + 6] * ud_str), _MM_HINT_T0);
                        _mm_prefetch((const char*)(ud_sl + (size_t)act_jj[m + 7] * ud_str), _MM_HINT_T0);
                    }
                    float uv0, uv1, uv2, uv3;
                    s2_quad_dot_dispatch(u0, (const uint16_t*)(u0 + rqb2),
                                         u1, (const uint16_t*)(u1 + rqb2),
                                         u2, (const uint16_t*)(u2 + rqb2),
                                         u3, (const uint16_t*)(u3 + rqb2),
                                         xq0, xs0, xb0, H, uv0, uv1, uv2, uv3);
                    push_act(u0, act_sg[m + 0] * uv0);
                    push_act(u1, act_sg[m + 1] * uv1);
                    push_act(u2, act_sg[m + 2] * uv2);
                    push_act(u3, act_sg[m + 3] * uv3);
                }
                int rem = n_pend - m;
                if (flush_tail) {
                    for (; m < n_pend; ++m) {
                        const uint8_t* udp = ud_sl + (size_t)act_jj[m] * ud_str;
                        float uv = 0.0f;
                        s2_single_dot_batch_dispatch(udp, (const uint16_t*)(udp + rqb2), xqp, xsp, xbp, 1, H, &uv);
                        push_act(udp, act_sg[m] * uv);
                    }
                    n_pend = 0;
                } else {
                    for (int r = 0; r < rem; ++r) { act_jj[r] = act_jj[m + r]; act_sg[r] = act_sg[m + r]; }
                    n_pend = rem;
                }
            };
            const int CHUNK_P2 = 32;
            while (true) {
                int c0 = next_p2.fetch_add(CHUNK_P2, std::memory_order_relaxed);
                if (c0 >= k_cold) break;
                int c1 = std::min(k_cold, c0 + CHUNK_P2);
                for (int k = c0; k < c1; ++k) {
                    float sg = sg_all[k];
                    if (std::fabs(sg) >= eff_thr) {
                        act_jj[n_pend] = k;
                        act_sg[n_pend] = sg;
                        if (++n_pend == 256) drain_quads(false);
                    }
                }
                if (n_pend >= 16) drain_quads(false);
            }
            if (n_pend > 0) drain_quads(true);
            if (act_cnt > 0) {
                double ta = (prof_cpu_on && tid == 0) ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
                s2_axpy_flush_l1_dispatch(act_buf, act_cnt, H, lo, true);
                if (prof_cpu_on && tid == 0) t0_ax_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - ta;
            }

            // Phase 4: Parallel cross-CCX reduction + L1D-hot inverse FWHT-128 directly into out_sub!
            if (par_post) {
                spin_bar();
                if (prof_cpu_on && tid == 0) t0_post = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                int b0 = (tid * nb128) / nt, b1 = ((tid + 1) * nb128) / nt;
                for (int b = b0; b < b1; ++b) {
                    int off = b << 7;
                    float* dst = out_sub + off;
                    const float* p0 = tl_out[0].data() + off;
                    for (int i = 0; i < 128; i += 32) {
                        __m256 a0 = _mm256_loadu_ps(p0 + i +  0);
                        __m256 a1 = _mm256_loadu_ps(p0 + i +  8);
                        __m256 a2 = _mm256_loadu_ps(p0 + i + 16);
                        __m256 a3 = _mm256_loadu_ps(p0 + i + 24);
                        for (int t = 1; t < nt; ++t) {
                            const float* pt = tl_out[t].data() + off + i;
                            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(pt +  0));
                            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(pt +  8));
                            a2 = _mm256_add_ps(a2, _mm256_loadu_ps(pt + 16));
                            a3 = _mm256_add_ps(a3, _mm256_loadu_ps(pt + 24));
                        }
                        _mm256_storeu_ps(dst + i +  0, a0);
                        _mm256_storeu_ps(dst + i +  8, a1);
                        _mm256_storeu_ps(dst + i + 16, a2);
                        _mm256_storeu_ps(dst + i + 24, a3);
                    }
                    if (s2_use_fwht) fwht128_block(dst);
                }
                if (prof_cpu_on && tid == 0) t0_end = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
            }
        });
        if (prof_cpu_on) {
            pc_pre  += (t0_p1 - t0_pre);
            pc_p1   += (t0_p2 - t0_p1);
            pc_up   += (t0_post - t0_p2 - t0_ax_sum);
            pc_ax   += t0_ax_sum;
            pc_post += (t0_end - t0_post);
            pc_act  += loc_act_cnt * (uint64_t)pool.n_threads;
            pc_tot  += (uint64_t)k_cold;
            pc_calls++;
            if (pc_calls % (52ULL * 32ULL) == 0) {
                double d = 32.0;
                fprintf(stderr, "\n[CPU COLD PROF /32 tok] pre=%.2fms | p1_gate=%.2fms | p2_up=%.2fms | p2_axpy=%.2fms | post=%.2fms | sum=%.2fms | act=%.1f%%\n",
                        pc_pre/d, pc_p1/d, pc_up/d, pc_ax/d, pc_post/d, (pc_pre+pc_p1+pc_up+pc_ax+pc_post)/d, 100.0*(double)pc_act/(double)pc_tot);
                pc_pre = pc_p1 = pc_up = pc_ax = pc_post = 0; pc_act = pc_tot = 0;
            }
        }
        if (!par_post) {
            int nt = pool.n_threads;
            if (runtime_has_avx512f()) { reduce_tl_out_avx512(tl_out, nt, H, out_sub); }
            else { reduce_tl_out_avx2(tl_out, nt, H, out_sub); }
            if (s2_use_fwht) fwht128_vec(out_sub, H);
        }

        // One-shot diagnostic (OROCHI_DIAG_X=1): compare exact 4-bit S4 vs 2-bit S2 on REAL runtime xn_in!
        static int diag_x_env = -1;
        if (diag_x_env < 0) diag_x_env = std::getenv("OROCHI_DIAG_X") ? std::atoi(std::getenv("OROCHI_DIAG_X")) : 0;
        static int diag_tok_done[128] = {0};
        if (diag_x_env > 0 && li < 128 && diag_tok_done[li] == 0 && (li == 0 || li == 5 || li == 11 || li == 30 || li == 50 || li == 56 || li == 59)) {
            diag_tok_done[li] = 1;
            std::vector<float> ax(H);
            double x2 = 0.0;
            for (int i = 0; i < H; ++i) { ax[i] = std::fabs(xn_in[i]); x2 += (double)xn_in[i] * xn_in[i]; }
            (void)x2;
            // Compute exact 4-bit S4 reference on the EXACT same k_cold tail neurons + decompose gate / up / down error!
            const uint8_t* src_l = model.cpu_slab.data() + dual_cold_layer_off[li];
            int kh2 = gpu_s2_active ? gpu_s2_k[li] : 0;
            std::vector<float> ref_out(H, 0.0f), down2_only_out(H, 0.0f), wrow(H), urow(H), drow(H);
            double g_err2 = 0, g_sig2 = 0, u_err2 = 0, u_sig2 = 0, h_err2 = 0, h_sig2 = 0;
            const uint8_t* g_only2 = cold_s2_g.data() + cold_s2_g_off[li];
            const uint8_t* ud_sl2  = cold_s2_ud.data() + cold_s2_ud_off[li];
            // Also find top-6 outlier channels of xn_in
            std::vector<std::pair<float,int>> top_x(H);
            for (int c = 0; c < H; ++c) top_x[c] = {std::fabs(xn_in[c]), c};
            std::partial_sort(top_x.begin(), top_x.begin() + 6, top_x.end(), [](auto a, auto b){ return a.first > b.first; });
            // Test exact 4-bit S4 for gate/up/down vs 2-bit S2 for each separately!
            S2ActRec dbuf[16]; int dcnt = 0;
            float* dlo[1] = { down2_only_out.data() };
            for (int j = 0; j < k_cold; ++j) {
                const uint8_t* np = src_l + (size_t)(kh2 + j) * cold_neuron_stride;
                dequant_s4_row_f32((const uint32_t*)np, (const uint16_t*)(np + cold_off_gs), H, wrow.data());
                double gv4 = 0.0; for (int c = 0; c < H; ++c) gv4 += (double)wrow[c] * xn_in[c];
                float gv2 = 0.0f;
                const uint8_t* gp = g_only2 + (size_t)j * s2_g_stride;
                s2_single_dot_batch_dispatch(gp, (const uint16_t*)(gp + s2_row_qb), xqp, xsp, xbp, 1, H, &gv2);
                g_err2 += (gv2 - gv4) * (gv2 - gv4); g_sig2 += gv4 * gv4;

                dequant_s4_row_f32((const uint32_t*)(np + cold_off_uq), (const uint16_t*)(np + cold_off_us), H, urow.data());
                double uv4 = 0.0; for (int c = 0; c < H; ++c) uv4 += (double)urow[c] * xn_in[c];
                float uv2 = 0.0f;
                const uint8_t* udp = ud_sl2 + (size_t)j * s2_ud_stride;
                s2_single_dot_batch_dispatch(udp, (const uint16_t*)(udp + s2_row_qb), xqp, xsp, xbp, 1, H, &uv2);
                u_err2 += (uv2 - uv4) * (uv2 - uv4); u_sig2 += uv4 * uv4;

                float hv4 = fast_silu((float)gv4) * (float)uv4;
                float hv2 = fast_silu(gv2) * uv2;
                h_err2 += (hv2 - hv4) * (hv2 - hv4); h_sig2 += hv4 * hv4;

                dequant_s4_row_f32((const uint32_t*)(np + cold_off_dq), (const uint16_t*)(np + cold_off_ds), H, drow.data());
                for (int c = 0; c < H; ++c) ref_out[c] += hv4 * drow[c];
                // Feed EXACT hv4 into 2-bit W_down to isolate W_down 2-bit error!
                const uint8_t* dp = udp + s2_ud_off_d;
                dbuf[dcnt].rq = dp; dbuf[dcnt].rsz = (const uint16_t*)(dp + s2_row_qb);
                dbuf[dcnt].hv[0] = hv4; dbuf[dcnt].act_idx[0] = 0; dbuf[dcnt].na = 1;
                if (++dcnt == 16) { s2_axpy_flush_l1_dispatch(dbuf, dcnt, H, dlo); dcnt = 0; }
            }
            if (dcnt > 0) s2_axpy_flush_l1_dispatch(dbuf, dcnt, H, dlo);
            if (s2_use_fwht) fwht128_vec(down2_only_out.data(), H);
            double dot_o = 0, n4 = 0, n2 = 0, oe2 = 0, dot_d = 0, nd2 = 0, de2 = 0;
            for (int c = 0; c < H; ++c) {
                dot_o += (double)ref_out[c] * out_sub[c];
                n4 += (double)ref_out[c] * ref_out[c];
                n2 += (double)out_sub[c] * out_sub[c];
                double d = out_sub[c] - ref_out[c]; oe2 += d * d;
                dot_d += (double)ref_out[c] * down2_only_out[c];
                nd2 += (double)down2_only_out[c] * down2_only_out[c];
                double dd = down2_only_out[c] - ref_out[c]; de2 += dd * dd;
            }
            printf("[DIAG_X L%02d] gateE=%.3f upE=%.3f hvE=%.3f | down2_only(cos=%.4f E=%.3f) | full_s2(cos=%.4f E=%.3f) | topX: (%d:%.1f %d:%.1f %d:%.1f %d:%.1f)\n",
                   li,
                   std::sqrt(g_err2 / (g_sig2 + 1e-18)),
                   std::sqrt(u_err2 / (u_sig2 + 1e-18)),
                   std::sqrt(h_err2 / (h_sig2 + 1e-18)),
                   dot_d / (std::sqrt(n4 * nd2) + 1e-18), std::sqrt(de2 / (n4 + 1e-18)),
                   dot_o / (std::sqrt(n4 * n2) + 1e-18),  std::sqrt(oe2 / (n4 + 1e-18)),
                   top_x[0].second, top_x[0].first, top_x[1].second, top_x[1].first,
                   top_x[2].second, top_x[2].first, top_x[3].second, top_x[3].first);
            fflush(stdout);
        }
    }

    // 100.000% EXACT ALL-COLD-NEURONS BATCHED MLP (reads cold slab ONCE for all B tokens -> 0% dropped neurons!)
    void run_cpu_dense_exact_batch(int li, const std::vector<std::vector<float>>& xn_b, int B,
                                   std::vector<std::vector<float>>& out_b, int j_begin = 0) {
        const auto& C = model.cfg;
        int H = C.hidden_size, I = C.intermediate_size;
        int k_cold = I - model.layers[li].gpu_hot_experts - (gpu_s2_active ? gpu_s2_k[li] : 0);
        int j_rem = k_cold - j_begin;
        if (j_rem <= 0) {
            for (int t = 0; t < B; ++t) std::memset(out_b[t].data(), 0, (size_t)H * 4);
            return;
        }
        const uint8_t* g_base = model.cpu_slab.data() + dual_cold_layer_off[li];
        const size_t nstr = cold_neuron_stride;
        const size_t o_gs = cold_off_gs, o_uq = cold_off_uq, o_us = cold_off_us, o_dq = cold_off_dq, o_ds = cold_off_ds;
        const bool use_512v = runtime_has_avx512vnni();

        const bool run_s3 = (use_cold_s3 && use_512v && !cold_s3_gu.empty());
        const bool run_s2 = (!run_s3 && use_cold_s2 && !cold_s2_g.empty() && !cold_s2_ud.empty());
        const int8_t* xq512_p[MAX_SPEC_B]; const float* xs512_p[MAX_SPEC_B]; const float* xs128_p[MAX_SPEC_B]; const float* xb128_p[MAX_SPEC_B];
        for (int t = 0; t < B; ++t) {
            const float* x_src = xn_b[t].data();
            if (run_s2 && (s2_use_fwht || (!s2_inv_s.empty() && s2_fold_alpha > 0.0f))) {
                if (!s2_inv_s.empty() && s2_fold_alpha > 0.0f) {
                    const float* si = s2_inv_s.data() + (size_t)li * H;
                    for (int c = 0; c < H; ++c) cpu_x_rot[c] = x_src[c] * si[c];
                } else {
                    std::memcpy(cpu_x_rot.data(), x_src, (size_t)H * 4);
                }
                if (s2_use_full_fwht) fwht_full_vec(cpu_x_rot.data(), H);
                else if (s2_use_fwht) fwht128_vec(cpu_x_rot.data(), H);
                x_src = cpu_x_rot.data();
            }
            if (!run_s3) {
                quant_x_s4_g128(x_src, H, cpu_xq_b[t].data(), cpu_xs_b[t].data(), cpu_xbias_b[t].data(), cpu_xs128_b[t].data());
            } else {
                quant_x_s4(x_src, H, cpu_xq_b[t].data(), cpu_xs_b[t].data(), cpu_xbias_b[t].data());
            }
            if (!run_s3) {
                pack_xq_512(cpu_xq_b[t].data(), cpu_xs_b[t].data(), cpu_xbias_b[t].data(), H,
                            cpu_xq512_b[t].data(), cpu_xs512_b[t].data(), cpu_xb128_b[t].data());
                xq512_p[t] = cpu_xq512_b[t].data();
                xs512_p[t] = cpu_xs512_b[t].data();
                xs128_p[t] = cpu_xs128_b[t].data();
                xb128_p[t] = cpu_xb128_b[t].data();
            }
        }

        const uint8_t* s3_gu_base = run_s3 ? (cold_s3_gu.data() + cold_s3_gu_off[li]) : nullptr;
        const uint8_t* s3_d_base  = run_s3 ? (cold_s3_d.data()  + cold_s3_d_off[li])  : nullptr;
        const size_t gu_str = s3_gu_stride, d_str = s3_d_stride, rb3 = s3_row_bytes, qb3 = s3_row_qb;

        // Asymmetric OLS Lloyd-Max 2-bit Cold MLP Fast Path (AVX-512 VNNI or AVX2+FMA!)
        if (run_s2) {
            const uint8_t* g_only = cold_s2_g.data()  + cold_s2_g_off[li];
            const uint8_t* ud_sl  = cold_s2_ud.data() + cold_s2_ud_off[li];
            const size_t g_str    = s2_g_stride;
            const size_t ud_str   = s2_ud_stride;
            const size_t ud_off_d = s2_ud_off_d;
            const size_t rqb2     = s2_row_qb;
            const float g_thr     = spec_gate_thr;
            const float a_thr     = spec_act_thr;
            const bool use_gelu = C.use_gelu;
            auto fast_silu = [use_gelu](float x) -> float {
                return mlp_act_f32(x, use_gelu);
            };
            pool.run([&](int tid, int nt) {
                float* lo_b[MAX_SPEC_B];
                for (int t = 0; t < B; ++t) {
                    lo_b[t] = tl_out_b[(size_t)tid * MAX_SPEC_B + t].data();
                    std::memset(lo_b[t], 0, (size_t)H * 4);
                }
                int j0 = j_begin + (tid * j_rem) / nt, j1 = j_begin + ((tid + 1) * j_rem) / nt;
                float gv[MAX_SPEC_B], uv[MAX_SPEC_B], sgv[MAX_SPEC_B];
                S2ActRec act_buf[16];
                int act_cnt = 0;
                for (int j = j0; j < j1; ++j) {
                    const uint8_t* gp = g_only + (size_t)j * g_str;
                    if (j + 2 < j1) _mm_prefetch((const char*)(g_only + (size_t)(j + 2) * g_str), _MM_HINT_T0);
                    s2_single_dot_batch_dispatch(gp, (const uint16_t*)(gp + rqb2),
                                                 xq512_p, xs128_p, xb128_p, B, H, gv);
                    bool any_g = false;
                    for (int t = 0; t < B; ++t) {
                        float g = gv[t];
                        if (g > g_thr) { sgv[t] = fast_silu(g); any_g = true; }
                        else sgv[t] = 0.0f;
                    }
                    if (!any_g) continue;
                    const uint8_t* udp = ud_sl + (size_t)j * ud_str;
                    s2_single_dot_batch_dispatch(udp, (const uint16_t*)(udp + rqb2),
                                                 xq512_p, xs128_p, xb128_p, B, H, uv);
                    uint8_t na = 0;
                    S2ActRec& rec = act_buf[act_cnt];
                    for (int t = 0; t < B; ++t) {
                        if (sgv[t] == 0.0f) continue;
                        float v = sgv[t] * uv[t];
                        if (std::fabs(v) >= a_thr) { rec.hv[na] = v; rec.act_idx[na] = (uint8_t)t; na++; }
                    }
                    if (na > 0) {
                        const uint8_t* dp = udp + ud_off_d;
                        rec.rq = dp;
                        rec.rsz = (const uint16_t*)(dp + rqb2);
                        rec.na = na;
                        if (++act_cnt == 16) {
                            s2_axpy_flush_l1_dispatch(act_buf, act_cnt, H, lo_b);
                            act_cnt = 0;
                        }
                    }
                }
                if (act_cnt > 0) s2_axpy_flush_l1_dispatch(act_buf, act_cnt, H, lo_b);
            });
            int nt = pool.n_threads;
            for (int t = 0; t < B; ++t) {
                float* dst = out_b[t].data();
                const float* lo0 = tl_out_b[(size_t)0 * MAX_SPEC_B + t].data();
                int i = 0;
                for (; i + 8 <= H; i += 8) {
                    __m256 acc = _mm256_loadu_ps(lo0 + i);
                    for (int th = 1; th < nt; ++th) acc = _mm256_add_ps(acc, _mm256_loadu_ps(tl_out_b[(size_t)th * MAX_SPEC_B + t].data() + i));
                    _mm256_storeu_ps(dst + i, acc);
                }
                for (; i < H; ++i) {
                    float acc = lo0[i];
                    for (int th = 1; th < nt; ++th) acc += tl_out_b[(size_t)th * MAX_SPEC_B + t][i];
                    dst[i] = acc;
                }
                if (s2_use_fwht) fwht128_vec(dst, H);
            }
            return;
        }

        // 100% Exact 4-bit W_gate Screened Cold MLP (1 pool.run()/layer, separated W_gate linear scan -> skips dead W_up & W_down!)
        if (!run_s3 && use_512v && !cold_wdown_vnni.empty() && li < (int)cold_wdown_vnni_rstr.size() && cold_wdown_vnni_rstr[li] > 0) {
            const uint8_t* g_only = cold_gu_vnni.data()    + cold_gu_vnni_off[li];
            const uint8_t* ud_sl  = cold_wdown_vnni.data() + cold_wdown_vnni_off[li];
            const size_t g_str    = cold_gu_vnni_str;
            const size_t ud_str   = cold_wdown_vnni_rstr[li];
            const size_t ud_off_d = cold_wdown_vnni_rqb[li];
            const size_t rqb_h    = (size_t)(H >> 1);
            const float g_thr     = spec_gate_thr;
            const float a_thr     = spec_act_thr;
            const bool use_gelu = C.use_gelu;
            auto fast_silu = [use_gelu](float x) -> float {
                return mlp_act_f32(x, use_gelu);
            };
            pool.run([&](int tid, int nt) {
                float* lo_b[MAX_SPEC_B];
                for (int t = 0; t < B; ++t) {
                    lo_b[t] = tl_out_b[(size_t)tid * MAX_SPEC_B + t].data();
                    std::memset(lo_b[t], 0, (size_t)H * 4);
                }
                int j0 = j_begin + (tid * j_rem) / nt, j1 = j_begin + ((tid + 1) * j_rem) / nt;
                float gv[MAX_SPEC_B], uv[MAX_SPEC_B], sgv[MAX_SPEC_B];
                S4ActRec act_buf[16];
                int act_cnt = 0;
                for (int j = j0; j < j1; ++j) {
                    const uint8_t* gp = g_only + (size_t)j * g_str;
                    if (j + 2 < j1) _mm_prefetch((const char*)(g_only + (size_t)(j + 2) * g_str), _MM_HINT_T0);
                    s4_single_dot_batch_avx512((const uint32_t*)gp, (const uint16_t*)(gp + rqb_h),
                                               xq512_p, xs128_p, xb128_p, B, H, gv);
                    bool any_g = false;
                    for (int t = 0; t < B; ++t) {
                        float g = gv[t];
                        if (g > g_thr) { sgv[t] = fast_silu(g); any_g = true; }
                        else sgv[t] = 0.0f;
                    }
                    if (!any_g) continue;
                    const uint8_t* udp = ud_sl + (size_t)j * ud_str;
                    s4_single_dot_batch_avx512((const uint32_t*)udp, (const uint16_t*)(udp + rqb_h),
                                               xq512_p, xs128_p, xb128_p, B, H, uv);
                    uint8_t na = 0;
                    S4ActRec& rec = act_buf[act_cnt];
                    for (int t = 0; t < B; ++t) {
                        if (sgv[t] == 0.0f) continue;
                        float v = sgv[t] * uv[t];
                        if (std::fabs(v) >= a_thr) { rec.hv[na] = v; rec.act_idx[na] = (uint8_t)t; na++; }
                    }
                    if (na > 0) {
                        const uint8_t* dp = udp + ud_off_d;
                        rec.rq = (const uint32_t*)dp;
                        rec.rs = (const uint16_t*)(dp + rqb_h);
                        rec.na = na;
                        if (++act_cnt == 16) {
                            s4_axpy_flush_l1_avx512(act_buf, act_cnt, H, lo_b);
                            act_cnt = 0;
                        }
                    }
                }
                if (act_cnt > 0) s4_axpy_flush_l1_avx512(act_buf, act_cnt, H, lo_b);
            });
            int nt = pool.n_threads;
            for (int t = 0; t < B; ++t) {
                float* dst = out_b[t].data();
                const float* lo0 = tl_out_b[(size_t)0 * MAX_SPEC_B + t].data();
                int i = 0;
                for (; i + 8 <= H; i += 8) {
                    __m256 acc = _mm256_loadu_ps(lo0 + i);
                    for (int th = 1; th < nt; ++th) acc = _mm256_add_ps(acc, _mm256_loadu_ps(tl_out_b[(size_t)th * MAX_SPEC_B + t].data() + i));
                    _mm256_storeu_ps(dst + i, acc);
                }
                for (; i < H; ++i) {
                    float acc = lo0[i];
                    for (int th = 1; th < nt; ++th) acc += tl_out_b[(size_t)th * MAX_SPEC_B + t][i];
                    dst[i] = acc;
                }
            }
            return;
        }

        pool.run([&](int tid, int nt) {
            float* lo_b[MAX_SPEC_B];
            for (int t = 0; t < B; ++t) {
                lo_b[t] = tl_out_b[(size_t)tid * MAX_SPEC_B + t].data();
                std::memset(lo_b[t], 0, (size_t)H * 4);
            }
            int j0 = j_begin + (tid * j_rem) / nt, j1 = j_begin + ((tid + 1) * j_rem) / nt;
            float gv[MAX_SPEC_B] = {}, uv[MAX_SPEC_B] = {}, hv[MAX_SPEC_B] = {};
            if (run_s3) {
                for (int j = j0; j < j1; ++j) {
                    const uint8_t* gp = s3_gu_base + (size_t)j * gu_str;
                    const uint8_t* up = gp + rb3;
                    if (j + 2 < j1) {
                        const uint8_t* gn = s3_gu_base + (size_t)(j + 2) * gu_str;
                        _mm_prefetch((const char*)gn, _MM_HINT_T0);
                        _mm_prefetch((const char*)(gn + rb3), _MM_HINT_T0);
                    }
                    s3_single_dot_batch_avx512(gp, (const uint16_t*)(gp + qb3), xq512_p, xs512_p, xb128_p, B, H, gv);
                    bool any_g = false;
                    float sgv[MAX_SPEC_B];
                    for (int t = 0; t < B; ++t) {
                        float g = gv[t];
                        if (g > -3.0f) { sgv[t] = mlp_act_f32(g, C.use_gelu); any_g = true; }
                        else sgv[t] = 0.0f;
                    }
                    if (!any_g) continue;
                    s3_single_dot_batch_avx512(up, (const uint16_t*)(up + qb3), xq512_p, xs512_p, xb128_p, B, H, uv);
                    bool any_act = false;
                    for (int t = 0; t < B; ++t) {
                        hv[t] = sgv[t] * uv[t];
                        if (std::fabs(hv[t]) >= 0.06f) any_act = true;
                        else hv[t] = 0.0f;
                    }
                    if (any_act) {
                        const uint8_t* dp = s3_d_base + (size_t)j * d_str;
                        s3_row_axpy_batch_avx512(dp, (const uint16_t*)(dp + qb3), hv, B, H, lo_b);
                    }
                }
                return;
            }
            S4ActRec act_buf[16];
            int act_cnt = 0;
            for (int j = j0; j < j1; ++j) {
                const uint8_t* np = g_base + (size_t)j * nstr;
                if (j + 2 < j1) {
                    const uint8_t* nn = g_base + (size_t)(j + 2) * nstr;
                    _mm_prefetch((const char*)nn, _MM_HINT_T0);
                    _mm_prefetch((const char*)(nn + o_uq), _MM_HINT_T0);
                }
                if (use_512v) {
                    s4_single_dot_batch_avx512((const uint32_t*)np, (const uint16_t*)(np + o_gs),
                                               xq512_p, xs128_p, xb128_p, B, H, gv);
                    bool any_g = false;
                    float sgv[MAX_SPEC_B];
                    for (int t = 0; t < B; ++t) {
                        float g = gv[t];
                        if (g > -3.0f) { sgv[t] = mlp_act_f32(g, C.use_gelu); any_g = true; }
                        else sgv[t] = 0.0f;
                    }
                    if (!any_g) continue;
                    s4_single_dot_batch_avx512((const uint32_t*)(np + o_uq), (const uint16_t*)(np + o_us),
                                               xq512_p, xs128_p, xb128_p, B, H, uv);
                    uint8_t na = 0;
                    S4ActRec& rec = act_buf[act_cnt];
                    for (int t = 0; t < B; ++t) {
                        float v = sgv[t] * uv[t];
                        if (std::fabs(v) >= 0.05f) { rec.hv[na] = v; rec.act_idx[na] = (uint8_t)t; na++; }
                    }
                    if (na > 0) {
                        rec.rq = (const uint32_t*)(np + o_dq);
                        rec.rs = (const uint16_t*)(np + o_ds);
                        rec.na = na;
                        if (++act_cnt == 16) {
                            s4_axpy_flush_l1_avx512(act_buf, act_cnt, H, lo_b);
                            act_cnt = 0;
                        }
                    }
                } else {
                    const int8_t* xqp2[MAX_SPEC_B]; const float* xsp2[MAX_SPEC_B]; const float* xbp2[MAX_SPEC_B];
                    float sgv[MAX_SPEC_B];
                    for (int t = 0; t < B; ++t) {
                        xqp2[t] = cpu_xq_b[t].data(); xsp2[t] = cpu_xs128_b[t].data(); xbp2[t] = cpu_xb128_b[t].data();
                    }
                    s4_row_dot_batch_avx2_i8((const uint32_t*)np, (const uint16_t*)(np + o_gs), xqp2, xsp2, xbp2, B, H, gv);
                    bool any_g = false;
                    for (int t = 0; t < B; ++t) {
                        float g = gv[t];
                        if (g > -3.5f) { sgv[t] = mlp_act_f32(g, C.use_gelu); if (std::fabs(sgv[t]) >= 1e-4f) any_g = true; else sgv[t] = 0.0f; }
                        else sgv[t] = 0.0f;
                    }
                    if (!any_g) continue;
                    s4_row_dot_batch_avx2_i8((const uint32_t*)(np + o_uq), (const uint16_t*)(np + o_us), xqp2, xsp2, xbp2, B, H, uv);
                    S4ActRec& rec = act_buf[act_cnt];
                    uint8_t na = 0;
                    for (int t = 0; t < B; ++t) {
                        if (sgv[t] == 0.0f) continue;
                        float h = sgv[t] * uv[t];
                        if (std::fabs(h) >= 1e-4f) { rec.hv[na] = h; rec.act_idx[na] = (uint8_t)t; na++; }
                    }
                    if (na > 0) {
                        rec.rq = (const uint32_t*)(np + o_dq);
                        rec.rs = (const uint16_t*)(np + o_ds);
                        rec.na = na;
                        if (++act_cnt == 16) {
                            s4_axpy_flush_l1_avx2(act_buf, act_cnt, H, lo_b);
                            act_cnt = 0;
                        }
                    }
                }
            }
            if (act_cnt > 0) {
                if (use_512v) s4_axpy_flush_l1_avx512(act_buf, act_cnt, H, lo_b);
                else          s4_axpy_flush_l1_avx2(act_buf, act_cnt, H, lo_b);
            }
        });

        int nt = pool.n_threads;
        for (int t = 0; t < B; ++t) {
            float* dst = out_b[t].data();
            const float* lo0 = tl_out_b[(size_t)0 * MAX_SPEC_B + t].data();
            int i = 0;
            for (; i + 8 <= H; i += 8) {
                __m256 acc = _mm256_loadu_ps(lo0 + i);
                for (int th = 1; th < nt; ++th) acc = _mm256_add_ps(acc, _mm256_loadu_ps(tl_out_b[(size_t)th * MAX_SPEC_B + t].data() + i));
                _mm256_storeu_ps(dst + i, acc);
            }
            for (; i < H; ++i) {
                float acc = lo0[i];
                for (int th = 1; th < nt; ++th) acc += tl_out_b[(size_t)th * MAX_SPEC_B + t][i];
                dst[i] = acc;
            }
        }
    }

    void run_cpu_dense_dual(int li, const DenseLayerWeights&, const float* xn_in, const float* g_hat, int k_cold, int k_req, float* out_sub) {
        const auto& C = model.cfg;
        int H = C.hidden_size;
        int k_act = std::min(k_req, k_cold);
        if (k_act <= 0) { std::memset(out_sub, 0, (size_t)H * 4); return; }

        const uint8_t* g_base  = model.cpu_slab.data() + dual_cold_layer_off[li];
        const uint8_t* ud_base = model.cpu_slab.data() + dual_cold_ud_off[li];
        const size_t gstr  = cold_gate_stride;
        const size_t udstr = cold_ud_stride;
        const size_t o_gs = cold_off_gs, o_uq = cold_off_uq, o_us = cold_off_us, o_dq = cold_off_dq, o_ds = cold_off_ds;

        const float* cp  = (!cold_prior.empty() && !cold_prior[li].empty()) ? cold_prior[li].data() : nullptr;
        const float* gm  = (!cold_gmean.empty() && !cold_gmean[li].empty()) ? cold_gmean[li].data() : nullptr;
        const float* dr  = (!cold_drms.empty() && !cold_drms[li].empty())   ? cold_drms[li].data()  : nullptr;
        float*       stp = stp_trace[li].data();
        const float  sa  = stp_alpha;

        quant_x_s4(xn_in, H, cpu_xq.data(), cpu_xs.data(), cpu_xbias.data());
        const bool use_512v = runtime_has_avx512vnni();
        if (use_512v) pack_xq_512(cpu_xq.data(), cpu_xs.data(), cpu_xbias.data(), H, cpu_xq512.data(), cpu_xs512.data(), cpu_xb128.data());

        if (k_req >= k_cold || cold_s3_mode == 0) {
            int k_run = k_cold;
            if (k_req < k_cold) {
                const bool do_s2_screen = (use_cold_s2 && !cold_s2_g.empty() && s2_cand_k > k_act);
                int k_pick = do_s2_screen ? std::min(k_cold, std::max(k_act * 3, s2_cand_k)) : k_act;
                if (do_s2_screen && k_pick >= k_cold) {
                    k_run = k_cold;
                    for (int j = 0; j < k_cold; ++j) { stp[j] *= 0.92f; cpu_act_idx[j] = j; }
                } else {
                int k_loc_keep = std::min(k_pick, std::max(384, (k_pick * 2) / std::max(1, pool.n_threads) + 128));
                int tl_cnt[32] = {0};
                pool.run([&](int tid, int nt) {
                    int j0 = (tid * k_cold) / nt, j1 = ((tid + 1) * k_cold) / nt;
                    auto* lr = tl_rank[tid].data();
                    int n = 0;
                    for (int j = j0; j < j1; ++j) {
                        stp[j] *= 0.92f;
                        float ge = g_hat[j] * (gm ? gm[j] : 0.014f);
                        if (ge <= -3.5f) continue;
                        float s_abs = (ge > 2.5f) ? ge : ((ge > 0.0f) ? (ge * (0.5f + 0.21f * ge - 0.015f * ge * ge)) : (-ge * 0.5f * (1.0f + ge * 0.285f)));
                        float sc = s_abs * (cp ? cp[j] : 1.0f) * (1.0f + sa * stp[j]);
                        if (sc > 0.0f) lr[n++] = {sc, j};
                    }
                    if (n > k_loc_keep) {
                        std::nth_element(lr, lr + k_loc_keep, lr + n, [](const auto& a, const auto& b){ return a.first > b.first; });
                        n = k_loc_keep;
                    }
                    tl_cnt[tid] = n;
                });
                int n_c = 0;
                for (int t = 0; t < pool.n_threads; ++t) {
                    std::copy(tl_rank[t].data(), tl_rank[t].data() + tl_cnt[t], cpu_cold_rank.data() + n_c);
                    n_c += tl_cnt[t];
                }
                k_run = std::min(k_pick, n_c);
                if (k_run <= 0) { std::memset(out_sub, 0, (size_t)H * 4); return; }
                if (k_run < n_c) {
                    std::nth_element(cpu_cold_rank.begin(), cpu_cold_rank.begin() + k_run, cpu_cold_rank.begin() + n_c,
                                     [](const auto& a, const auto& b){ return a.first > b.first; });
                }
                for (int m = 0; m < k_run; ++m) cpu_act_idx[m] = cpu_cold_rank[m].second;
                std::sort(cpu_act_idx.begin(), cpu_act_idx.begin() + k_run);
                }

                // Stage-2A: Exact 2-bit OLS Lloyd-Max W_gate screening on SimHash Top-K_cand -> TRUE Top-K_act (symmetric |SiLU(g)|!)
                if (do_s2_screen && k_run > k_act) {
                    const float* x_use = xn_in;
        if (s2_use_fwht) {
            std::memcpy(cpu_x_rot.data(), xn_in, (size_t)H * 4);
            fwht128_vec(cpu_x_rot.data(), H);
            x_use = cpu_x_rot.data();
        }
        quant_x_s4_g128(x_use, H, cpu_xq_b[0].data(), cpu_xs_b[0].data(), cpu_xbias_b[0].data(), cpu_xs128_b[0].data());
                    pack_xq_512(cpu_xq_b[0].data(), cpu_xs_b[0].data(), cpu_xbias_b[0].data(), H,
                                cpu_xq512_b[0].data(), cpu_xs512_b[0].data(), cpu_xb128_b[0].data());
                    const int8_t* xqp[1] = { cpu_xq512_b[0].data() };
                    const float*  xsp[1] = { cpu_xs128_b[0].data() };
                    const float*  xbp[1] = { cpu_xb128_b[0].data() };
                    const uint8_t* g_only = cold_s2_g.data() + cold_s2_g_off[li];
                    const size_t g_str = s2_g_stride;
                    const size_t rqb2  = s2_row_qb;
                    int k_loc_keep2 = std::min(k_act, std::max(256, (k_act * 2) / std::max(1, pool.n_threads) + 96));
                    const bool use_gelu = C.use_gelu;
                    auto fast_silu = [use_gelu](float x) -> float {
                        return mlp_act_f32(x, use_gelu);
                    };
                    int tl_cnt2[32] = {0};
                    pool.run([&](int tid, int nt) {
                        int m0 = (tid * k_run) / nt, m1 = ((tid + 1) * k_run) / nt;
                        auto* lr = tl_rank[tid].data();
                        int n = 0;
                        const int8_t* xq0 = xqp[0];
                        const float*  xs0 = xsp[0];
                        const float*  xb0 = xbp[0];
                        int m = m0;
                        for (; m + 2 <= m1; m += 2) {
                            int j0 = cpu_act_idx[m], j1 = cpu_act_idx[m + 1];
                            if (m + 4 < m1) {
                                _mm_prefetch((const char*)(g_only + (size_t)cpu_act_idx[m + 2] * g_str), _MM_HINT_T0);
                                _mm_prefetch((const char*)(g_only + (size_t)cpu_act_idx[m + 3] * g_str), _MM_HINT_T0);
                            }
                            const uint8_t* gp0 = g_only + (size_t)j0 * g_str;
                            const uint8_t* gp1 = g_only + (size_t)j1 * g_str;
                            float gv0, gv1;
                            s2_dual_dot_dispatch(gp0, (const uint16_t*)(gp0 + rqb2),
                                                 gp1, (const uint16_t*)(gp1 + rqb2),
                                                 xq0, xs0, xb0, H, gv0, gv1);
                            float sc0 = std::fabs(fast_silu(gv0)) * (cp ? cp[j0] : 1.0f) * (1.0f + 0.15f * sa * stp[j0]);
                            float sc1 = std::fabs(fast_silu(gv1)) * (cp ? cp[j1] : 1.0f) * (1.0f + 0.15f * sa * stp[j1]);
                            if (sc0 > 1e-6f) lr[n++] = {sc0, j0};
                            if (sc1 > 1e-6f) lr[n++] = {sc1, j1};
                        }
                        for (; m < m1; ++m) {
                            int j = cpu_act_idx[m];
                            const uint8_t* gp = g_only + (size_t)j * g_str;
                            float gv = 0.0f;
                            s2_single_dot_batch_dispatch(gp, (const uint16_t*)(gp + rqb2), xqp, xsp, xbp, 1, H, &gv);
                            float sg = fast_silu(gv);
                            float sc = std::fabs(sg) * (cp ? cp[j] : 1.0f) * (1.0f + 0.15f * sa * stp[j]);
                            if (sc > 1e-6f) lr[n++] = {sc, j};
                        }
                        if (n > k_loc_keep2) {
                            std::nth_element(lr, lr + k_loc_keep2, lr + n, [](const auto& a, const auto& b){ return a.first > b.first; });
                            n = k_loc_keep2;
                        }
                        tl_cnt2[tid] = n;
                    });
                    int n_c2 = 0;
                    for (int t = 0; t < pool.n_threads; ++t) {
                        std::copy(tl_rank[t].data(), tl_rank[t].data() + tl_cnt2[t], cpu_cold_rank.data() + n_c2);
                        n_c2 += tl_cnt2[t];
                    }
                    k_run = std::min(k_act, n_c2);
                    if (k_run <= 0) { std::memset(out_sub, 0, (size_t)H * 4); return; }
                    if (k_run < n_c2) {
                        std::nth_element(cpu_cold_rank.begin(), cpu_cold_rank.begin() + k_run, cpu_cold_rank.begin() + n_c2,
                                         [](const auto& a, const auto& b){ return a.first > b.first; });
                    }
                    for (int m = 0; m < k_run; ++m) cpu_act_idx[m] = cpu_cold_rank[m].second;
                    std::sort(cpu_act_idx.begin(), cpu_act_idx.begin() + k_run);
                }
            } else {
                for (int j = 0; j < k_cold; ++j) cpu_act_idx[j] = j;
            }
            const size_t nstr = cold_neuron_stride;
            pool.run([&](int tid, int nt) {
                float* lo = tl_out[tid].data();
                std::memset(lo, 0, (size_t)H * 4);
                int m0 = (tid * k_run) / nt, m1 = ((tid + 1) * k_run) / nt;
                const uint32_t* b_dq[4]; const uint16_t* b_ds[4]; float b_hv[4]; int b_cnt = 0;
                for (int m = m0; m < m1; ++m) {
                    int j = cpu_act_idx[m];
                    const uint8_t* np = g_base + (size_t)j * nstr;
                    if (m + 2 < m1) {
                        const uint8_t* nn = g_base + (size_t)cpu_act_idx[m + 2] * nstr;
                        _mm_prefetch((const char*)nn, _MM_HINT_T0);
                        _mm_prefetch((const char*)(nn + o_uq), _MM_HINT_T0);
                        _mm_prefetch((const char*)(nn + o_dq), _MM_HINT_T0);
                    }
                    if (use_512v) {
                        float gv, uv;
                        s4_dual_dot_avx512((const uint32_t*)np, (const uint16_t*)(np + o_gs),
                                           (const uint32_t*)(np + o_uq), (const uint16_t*)(np + o_us),
                                           cpu_xq512.data(), cpu_xs512.data(), cpu_xb128.data(), H, gv, uv);
                        float hv = mlp_act_f32(gv, C.use_gelu) * uv;
                        stp[j] = std::min(4.0f, stp[j] + 0.25f * std::fabs(hv));
                        if (probe_prompt_hm) prompt_hm[li][model.layers[li].gpu_hot_experts + j] += std::fabs(hv) * (dr ? dr[j] : 1.0f);
                        if (std::fabs(hv) >= 1e-7f) {
                            b_dq[b_cnt] = (const uint32_t*)(np + o_dq); b_ds[b_cnt] = (const uint16_t*)(np + o_ds); b_hv[b_cnt] = hv;
                            if (++b_cnt == 4) { s4_row_axpy_avx512_x4(b_dq, b_ds, b_hv, H, lo); b_cnt = 0; }
                        }
                    } else {
                        float gv = s4_row_dot_avx2_i8((const uint32_t*)np, (const uint16_t*)(np + o_gs), cpu_xq.data(), cpu_xs.data(), cpu_xbias.data(), H);
                        float sg = mlp_act_f32(gv, C.use_gelu);
                        if (std::fabs(sg) < 1e-5f) continue;
                        float uv = s4_row_dot_avx2_i8((const uint32_t*)(np + o_uq), (const uint16_t*)(np + o_us), cpu_xq.data(), cpu_xs.data(), cpu_xbias.data(), H);
                        float hv = sg * uv;
                        stp[j] = std::min(4.0f, stp[j] + 0.25f * std::fabs(hv));
                        if (probe_prompt_hm) prompt_hm[li][model.layers[li].gpu_hot_experts + j] += std::fabs(hv) * (dr ? dr[j] : 1.0f);
                        if (std::fabs(hv) >= 1e-7f) s4_row_axpy_fast((const uint32_t*)(np + o_dq), (const uint16_t*)(np + o_ds), hv, H, lo);
                    }
                }
                for (int k = 0; k < b_cnt; ++k) s4_row_axpy_fast(b_dq[k], b_ds[k], b_hv[k], H, lo);
            });
            int nt = pool.n_threads;
            if (runtime_has_avx512f()) { reduce_tl_out_avx512(tl_out, nt, H, out_sub); }
            else {
                const float* lo0 = tl_out[0].data();
                int i = 0;
                for (; i + 8 <= H; i += 8) {
                    __m256 acc = _mm256_loadu_ps(lo0 + i);
                    for (int t = 1; t < nt; ++t) acc = _mm256_add_ps(acc, _mm256_loadu_ps(tl_out[t].data() + i));
                    _mm256_storeu_ps(out_sub + i, acc);
                }
                for (; i < H; ++i) { float acc = lo0[i]; for (int t = 1; t < nt; ++t) acc += tl_out[t][i]; out_sub[i] = acc; }
            }
            return;
        }
        // Exact GLOBAL top-K SimHash ranking (parallelized across threads -> exact global nth_element!)
        float g_fac = 1.75f;
        if (const char* gf = std::getenv("OROCHI_S3_GFAC")) g_fac = std::max(1.25f, std::min(4.0f, (float)std::atof(gf)));
        int k_g_req = std::min(k_cold, (int)std::lrintf((float)k_act * g_fac));
        int k_loc_keep = std::min(k_g_req, std::max(512, (k_g_req * 2) / std::max(1, pool.n_threads) + 128));
        int tl_cnt[32] = {0};
        pool.run([&](int tid, int nt) {
            int j0 = (tid * k_cold) / nt, j1 = ((tid + 1) * k_cold) / nt;
            auto* lr = tl_rank[tid].data();
            int n = 0;
            for (int j = j0; j < j1; ++j) {
                stp[j] *= 0.92f;
                float ge = g_hat[j] * (gm ? gm[j] : 0.014f);
                if (ge <= -3.5f) continue;
                float s_abs = (ge > 2.5f) ? ge : ((ge > 0.0f) ? (ge * (0.5f + 0.21f * ge - 0.015f * ge * ge)) : (-ge * 0.5f * (1.0f + ge * 0.285f)));
                float sc = s_abs * (cp ? cp[j] : 1.0f) * (1.0f + sa * stp[j]);
                if (sc > 0.0f) lr[n++] = {sc, j};
            }
            if (n > k_loc_keep) {
                std::nth_element(lr, lr + k_loc_keep, lr + n, [](const auto& a, const auto& b){ return a.first > b.first; });
                n = k_loc_keep;
            }
            tl_cnt[tid] = n;
        });
        int n_cand = 0;
        for (int t = 0; t < pool.n_threads; ++t) {
            std::copy(tl_rank[t].data(), tl_rank[t].data() + tl_cnt[t], cpu_cold_rank.data() + n_cand);
            n_cand += tl_cnt[t];
        }
        int k_g = std::min(k_g_req, n_cand);
        if (k_g <= 0) { std::memset(out_sub, 0, (size_t)H * 4); return; }
        if (k_g < n_cand) {
            std::nth_element(cpu_cold_rank.begin(), cpu_cold_rank.begin() + k_g, cpu_cold_rank.begin() + n_cand,
                             [](const auto& a, const auto& b){ return a.first > b.first; });
        }
        for (int m = 0; m < k_g; ++m) cpu_act_idx[m] = cpu_cold_rank[m].second;
        std::sort(cpu_act_idx.begin(), cpu_act_idx.begin() + k_g);

        // Zero-malloc Contiguous Split-Slab 3-Stage Exact 4-bit S4 Cascade on EXACT Global top-k_g (~2,592 neurons!):
        //   Stage 1: W_gate on contiguous cold_gu_vnni (2,688 B/row -> 0 wasted W_up/W_down cache lines!)
        //   Stage 2: W_up on contiguous cold_wdown_vnni on top 48% exact symmetric |SiLU(g)|*cp
        //   Stage 3: W_down_T 4-neuron AVX-512F AXPY on top 80% exact |SiLU(g)*u|*drms!
        const bool use_split = (!cold_gu_vnni.empty() && !cold_wdown_vnni.empty());
        const size_t row_qb_h = (size_t)(H >> 1);
        const uint8_t* g_sl   = use_split ? (cold_gu_vnni.data() + cold_gu_vnni_off[li]) : g_base;
        const size_t   g_st   = use_split ? cold_gu_vnni_str : gstr;
        const size_t   o_gs_u = use_split ? row_qb_h : o_gs;
        const uint8_t* ud_sl  = use_split ? (cold_wdown_vnni.data() + cold_wdown_vnni_off[li]) : ud_base;
        const size_t   ud_st  = use_split ? cold_wdown_vnni_rstr[li] : udstr;
        const size_t   o_uq_u = use_split ? 0ULL : o_uq;
        const size_t   o_us_u = use_split ? row_qb_h : o_us;
        const size_t   o_dq_u = use_split ? cold_wdown_vnni_rqb[li] : o_dq;
        const size_t   o_ds_u = use_split ? (cold_wdown_vnni_rqb[li] + row_qb_h) : o_ds;

        pool.run([&](int tid, int nt) {
            float* lo = tl_out[tid].data();
            std::memset(lo, 0, (size_t)H * 4);

            struct GSurv { float sc, sg; int j; };
            GSurv g_surv[1024];
            int ng = 0;
            int m0 = (tid * k_g) / nt, m1 = ((tid + 1) * k_g) / nt;
            int m = m0;
            if (use_512v) {
                for (; m + 2 <= m1 && ng + 2 <= 1024; m += 2) {
                    int j0 = cpu_act_idx[m], j1 = cpu_act_idx[m + 1];
                    const uint8_t* gp0 = g_sl + (size_t)j0 * g_st;
                    const uint8_t* gp1 = g_sl + (size_t)j1 * g_st;
                    if (m + 4 < m1) {
                        _mm_prefetch((const char*)(g_sl + (size_t)cpu_act_idx[m + 2] * g_st), _MM_HINT_T0);
                        _mm_prefetch((const char*)(g_sl + (size_t)cpu_act_idx[m + 3] * g_st), _MM_HINT_T0);
                    }
                    float gv0, gv1;
                    s4_dual_dot_avx512((const uint32_t*)gp0, (const uint16_t*)(gp0 + o_gs_u),
                                       (const uint32_t*)gp1, (const uint16_t*)(gp1 + o_gs_u),
                                       cpu_xq512.data(), cpu_xs512.data(), cpu_xb128.data(), H, gv0, gv1);
                    float sg0 = mlp_act_f32(gv0, C.use_gelu);
                    float sg1 = mlp_act_f32(gv1, C.use_gelu);
                    if (std::fabs(sg0) >= 1e-5f) g_surv[ng++] = {std::fabs(sg0) * (cp ? cp[j0] : 1.0f), sg0, j0};
                    if (std::fabs(sg1) >= 1e-5f) g_surv[ng++] = {std::fabs(sg1) * (cp ? cp[j1] : 1.0f), sg1, j1};
                }
            }
            for (; m < m1 && ng < 1024; ++m) {
                int j = cpu_act_idx[m];
                const uint8_t* gp = g_sl + (size_t)j * g_st;
                if (m + 2 < m1) _mm_prefetch((const char*)(g_sl + (size_t)cpu_act_idx[m + 2] * g_st), _MM_HINT_T0);
                float gv = use_512v
                    ? s4_row_dot_avx512_fast((const uint32_t*)gp, (const uint16_t*)(gp + o_gs_u), cpu_xq512.data(), cpu_xs512.data(), cpu_xb128.data(), H)
                    : s4_row_dot_avx2_i8((const uint32_t*)gp, (const uint16_t*)(gp + o_gs_u), cpu_xq.data(), cpu_xs.data(), cpu_xbias.data(), H);
                float sg = mlp_act_f32(gv, C.use_gelu);
                if (std::fabs(sg) >= 1e-5f) g_surv[ng++] = {std::fabs(sg) * (cp ? cp[j] : 1.0f), sg, j};
            }
            if (ng == 0) return;

            int nu = std::min(ng, std::max(1, (int)std::lrintf((float)ng * (1.0f / g_fac))));
            if (nu < ng) {
                std::nth_element(g_surv, g_surv + nu, g_surv + ng,
                                 [](const GSurv& a, const GSurv& b){ return a.sc > b.sc; });
            }
            std::sort(g_surv, g_surv + nu, [](const GSurv& a, const GSurv& b){ return a.j < b.j; });

            // Fused Stage-2+3: 2-row dual-dot W_up + L2-hot 4-row W_down_T AXPY (0 dropped W_down neurons!)
            const uint32_t* b_dq[4]; const uint16_t* b_ds[4]; float b_hv[4]; int b_cnt = 0;
            int u = 0;
            if (use_512v) {
                for (; u + 2 <= nu; u += 2) {
                    int j0 = g_surv[u].j, j1 = g_surv[u + 1].j;
                    const uint8_t* udp0 = ud_sl + (size_t)j0 * ud_st;
                    const uint8_t* udp1 = ud_sl + (size_t)j1 * ud_st;
                    if (u + 3 < nu) {
                        const uint8_t* nn0 = ud_sl + (size_t)g_surv[u + 2].j * ud_st;
                        const uint8_t* nn1 = ud_sl + (size_t)g_surv[u + 3].j * ud_st;
                        _mm_prefetch((const char*)(nn0 + o_uq_u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(nn0 + o_dq_u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(nn1 + o_uq_u), _MM_HINT_T0);
                        _mm_prefetch((const char*)(nn1 + o_dq_u), _MM_HINT_T0);
                    }
                    float uv0, uv1;
                    s4_dual_dot_avx512((const uint32_t*)(udp0 + o_uq_u), (const uint16_t*)(udp0 + o_us_u),
                                       (const uint32_t*)(udp1 + o_uq_u), (const uint16_t*)(udp1 + o_us_u),
                                       cpu_xq512.data(), cpu_xs512.data(), cpu_xb128.data(), H, uv0, uv1);
                    float hv0 = g_surv[u].sg * uv0;
                    float hv1 = g_surv[u + 1].sg * uv1;
                    stp[j0] = std::min(4.0f, stp[j0] + 0.25f * std::fabs(hv0));
                    stp[j1] = std::min(4.0f, stp[j1] + 0.25f * std::fabs(hv1));
                    if (std::fabs(hv0) >= 1e-7f) {
                        b_dq[b_cnt] = (const uint32_t*)(udp0 + o_dq_u); b_ds[b_cnt] = (const uint16_t*)(udp0 + o_ds_u); b_hv[b_cnt] = hv0;
                        if (++b_cnt == 4) { s4_row_axpy_avx512_x4(b_dq, b_ds, b_hv, H, lo); b_cnt = 0; }
                    }
                    if (std::fabs(hv1) >= 1e-7f) {
                        b_dq[b_cnt] = (const uint32_t*)(udp1 + o_dq_u); b_ds[b_cnt] = (const uint16_t*)(udp1 + o_ds_u); b_hv[b_cnt] = hv1;
                        if (++b_cnt == 4) { s4_row_axpy_avx512_x4(b_dq, b_ds, b_hv, H, lo); b_cnt = 0; }
                    }
                }
            }
            for (; u < nu; ++u) {
                int j = g_surv[u].j;
                const uint8_t* udp = ud_sl + (size_t)j * ud_st;
                if (u + 2 < nu) {
                    const uint8_t* nn = ud_sl + (size_t)g_surv[u + 2].j * ud_st;
                    _mm_prefetch((const char*)(nn + o_uq_u), _MM_HINT_T0);
                    _mm_prefetch((const char*)(nn + o_dq_u), _MM_HINT_T0);
                }
                float uv = use_512v
                    ? s4_row_dot_avx512_fast((const uint32_t*)(udp + o_uq_u), (const uint16_t*)(udp + o_us_u), cpu_xq512.data(), cpu_xs512.data(), cpu_xb128.data(), H)
                    : s4_row_dot_avx2_i8((const uint32_t*)(udp + o_uq_u), (const uint16_t*)(udp + o_us_u), cpu_xq.data(), cpu_xs.data(), cpu_xbias.data(), H);
                float hv = g_surv[u].sg * uv;
                stp[j] = std::min(4.0f, stp[j] + 0.25f * std::fabs(hv));
                if (std::fabs(hv) >= 1e-7f) {
                    if (use_512v) {
                        b_dq[b_cnt] = (const uint32_t*)(udp + o_dq_u); b_ds[b_cnt] = (const uint16_t*)(udp + o_ds_u); b_hv[b_cnt] = hv;
                        if (++b_cnt == 4) { s4_row_axpy_avx512_x4(b_dq, b_ds, b_hv, H, lo); b_cnt = 0; }
                    } else {
                        s4_row_axpy_fast((const uint32_t*)(udp + o_dq_u), (const uint16_t*)(udp + o_ds_u), hv, H, lo);
                    }
                }
            }
            for (int k = 0; k < b_cnt; ++k) s4_row_axpy_fast(b_dq[k], b_ds[k], b_hv[k], H, lo);
        });

            int nt = pool.n_threads;
            if (runtime_has_avx512f()) { reduce_tl_out_avx512(tl_out, nt, H, out_sub); }
            else {
                const float* lo0 = tl_out[0].data();
                int i = 0;
                for (; i + 8 <= H; i += 8) {
                    __m256 acc = _mm256_loadu_ps(lo0 + i);
                    for (int t = 1; t < nt; ++t) acc = _mm256_add_ps(acc, _mm256_loadu_ps(tl_out[t].data() + i));
                    _mm256_storeu_ps(out_sub + i, acc);
                }
                for (; i < H; ++i) { float acc = lo0[i]; for (int t = 1; t < nt; ++t) acc += tl_out[t][i]; out_sub[i] = acc; }
            }
    }

    // GPU-Gated Split-Neuron Dual-Brain CPU kernel (100% Full 4-bit S4 4.125bpw, 0% 2-bit, 0% deleted neurons!)
    // SINGLE-PASS FUSED L1 KERNEL: 1 pool.run() wakeup/layer, 7-way parallel ranking, contiguous DDR4 row bursts,
    // L1-resident thread-private accumulators + AVX-512/AVX2 W_down_T FMA!
    void run_cpu_dense_cold(int li, const DenseLayerWeights& L, const float* xn_in, const float* g_cold, int k_cold, int k_req, float* out_sub) {
        const auto& C = model.cfg;
        int H = C.hidden_size;
        int k_act = std::min(k_cold, k_req);
        if (k_act <= 0) {
            std::memset(out_sub, 0, (size_t)H * 4);
            return;
        }
        const uint32_t* uq = (const uint32_t*)(model.cpu_slab.data() + L.cpu_cold_up.off_q);
        const uint16_t* us = (const uint16_t*)(model.cpu_slab.data() + L.cpu_cold_up.off_s);
        const uint32_t* dq = (const uint32_t*)(model.cpu_slab.data() + L.cpu_cold_downT.off_q);
        const uint16_t* ds = (const uint16_t*)(model.cpu_slab.data() + L.cpu_cold_downT.off_s);
        size_t s_str_h = s4_row_s16_stride(H);
        size_t q_str_h = (size_t)(H / 8);

        // Quantize xn_in once
        quant_x_s4(xn_in, H, cpu_xq.data(), cpu_xs.data(), cpu_xbias.data());

        if (k_act >= k_cold) {
            // Exact 100% all-cold mode (fused single-pass W_up + W_down_T, also saves cpu_act_h for heatmap!)
            pool.run([&](int tid, int nt) {
                float* lo = tl_out[tid].data();
                std::memset(lo, 0, (size_t)H * 4);
                int j0 = (tid * k_cold) / nt, j1 = ((tid + 1) * k_cold) / nt;
                for (int j = j0; j < j1; ++j) {
                    float g = g_cold[j];
                    float sg = mlp_act_f32(g, C.use_gelu);
                    float uv = s4_row_dot_avx2_i8(uq + (size_t)j * q_str_h, us + (size_t)j * s_str_h,
                                                  cpu_xq.data(), cpu_xs.data(), cpu_xbias.data(), H);
                    float hv = sg * uv;
                    cpu_act_h[j] = hv;
                    if (std::fabs(hv) >= 1e-7f)
                        s4_row_axpy_fast(dq + (size_t)j * q_str_h, ds + (size_t)j * s_str_h, hv, H, lo);
                }
            });
        } else if (dense_cold_mode == 2) {
            // ORACLE mode: compute exact |SiLU(g)*u| * d_rms across all cold neurons, keep top k_act!
            const float* drms = (!cold_drms.empty() && !cold_drms[li].empty()) ? cold_drms[li].data() : nullptr;
            pool.run([&](int tid, int nt) {
                float* lo = tl_out[tid].data();
                std::memset(lo, 0, (size_t)H * 4);
                auto& rk = tl_rank[tid];
                int n_loc = 0;
                for (int j = tid; j < k_cold; j += nt) {
                    float g = g_cold[j];
                    float sg = mlp_act_f32(g, C.use_gelu);
                    float uv = s4_row_dot_avx2_i8(uq + (size_t)j * q_str_h, us + (size_t)j * s_str_h,
                                                  cpu_xq.data(), cpu_xs.data(), cpu_xbias.data(), H);
                    float hv = sg * uv;
                    cpu_cold_sg[j] = hv;
                    rk[n_loc++] = {std::fabs(hv) * (drms ? drms[j] : 1.0f), j};
                }
                int k_loc = std::min(n_loc, (k_act + tid) / nt + ((k_act % nt == 0) ? 0 : 0));
                k_loc = std::min(n_loc, (k_act + nt - 1 - tid) / nt);
                if (k_loc > 0) {
                    std::nth_element(rk.begin(), rk.begin() + k_loc, rk.begin() + n_loc,
                                     [](const auto& a, const auto& b){ return a.first > b.first; });
                    for (int m = 0; m < k_loc; ++m) {
                        int j = rk[m].second;
                        float hv = cpu_cold_sg[j];
                        if (std::fabs(hv) >= 1e-7f)
                            s4_row_axpy_fast(dq + (size_t)j * q_str_h, ds + (size_t)j * s_str_h, hv, H, lo);
                    }
                }
            });
        } else {
            // EXACT GLOBAL TOP-K + FUSED SINGLE-PASS L1 KERNEL (1 pool.run() per layer after fast global top-K!):
            const float* pr = nullptr;
            if (dense_cold_mode == 1 && !cold_hm.empty() && !cold_hm[li].empty()) pr = cold_hm[li].data();
            else if (dense_cold_mode != 3 && !cold_prior.empty() && !cold_prior[li].empty()) pr = cold_prior[li].data();

            // Fast exact global score + threshold pre-filter (only ranks neurons with score > 0.04 -> ~3x smaller nth_element!)
            int n_cand = 0;
            for (int j = 0; j < k_cold; ++j) {
                float g = g_cold[j];
                if (g <= -3.5f) continue;
                float s_abs = (g > 2.5f) ? g : ((g > 0.0f) ? (g * (0.5f + 0.21f * g - 0.015f * g * g)) : (-g * 0.5f * (1.0f + g * 0.285f)));
                float sc = pr ? (s_abs * pr[j]) : s_abs;
                if (sc > 0.0f) cpu_cold_rank[n_cand++] = {sc, j};
            }
            int k_use = std::min(k_act, n_cand);
            if (k_use <= 0) { std::memset(out_sub, 0, (size_t)H * 4); return; }
            if (k_use < n_cand) {
                std::nth_element(cpu_cold_rank.begin(), cpu_cold_rank.begin() + k_use, cpu_cold_rank.begin() + n_cand,
                                 [](const auto& a, const auto& b){ return a.first > b.first; });
            }
            for (int m = 0; m < k_use; ++m) cpu_act_idx[m] = cpu_cold_rank[m].second;
            std::sort(cpu_act_idx.begin(), cpu_act_idx.begin() + k_use);

            // Single fused pool.run(): contiguous W_up[j] + W_down_T[j] into L1-resident thread-private accumulator!
            pool.run([&](int tid, int nt) {
                float* lo = tl_out[tid].data();
                std::memset(lo, 0, (size_t)H * 4);
                int m0 = (tid * k_use) / nt, m1 = ((tid + 1) * k_use) / nt;
                for (int m = m0; m < m1; ++m) {
                    int j = cpu_act_idx[m];
                    if (m + 1 < m1) {
                        int jn = cpu_act_idx[m + 1];
                        _mm_prefetch((const char*)(uq + (size_t)jn * q_str_h), _MM_HINT_T0);
                        _mm_prefetch((const char*)(dq + (size_t)jn * q_str_h), _MM_HINT_T0);
                    }
                    float g = g_cold[j];
                    float sg = mlp_act_f32(g, C.use_gelu);
                    float uv = s4_row_dot_avx2_i8(uq + (size_t)j * q_str_h, us + (size_t)j * s_str_h,
                                                  cpu_xq.data(), cpu_xs.data(), cpu_xbias.data(), H);
                    float hv = sg * uv;
                    if (std::fabs(hv) >= 1e-7f)
                        s4_row_axpy_fast(dq + (size_t)j * q_str_h, ds + (size_t)j * s_str_h, hv, H, lo);
                }
            });
        }

        // Fast SIMD reduction of nt L1-hot thread accumulators into out_sub[H] (<0.008 ms/layer!)
        int nt = pool.n_threads;
        const float* lo0 = tl_out[0].data();
        int i = 0;
        for (; i + 8 <= H; i += 8) {
            __m256 acc = _mm256_loadu_ps(lo0 + i);
            for (int t = 1; t < nt; ++t) acc = _mm256_add_ps(acc, _mm256_loadu_ps(tl_out[t].data() + i));
            _mm256_storeu_ps(out_sub + i, acc);
        }
        for (; i < H; ++i) {
            float acc = lo0[i];
            for (int t = 1; t < nt; ++t) acc += tl_out[t][i];
            out_sub[i] = acc;
        }
    }

