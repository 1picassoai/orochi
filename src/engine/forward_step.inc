// forward_step.inc — Single-token autoregressive decode step and KV prefix matching
    size_t match_prefix(const std::vector<int>& ids) {
        if (kv_tok_ids.empty() || ids.empty()) return 0;
        // Exact full prefix hit (0 work)
        if (ids.size() > kv_tok_ids.size() &&
            std::equal(kv_tok_ids.begin(), kv_tok_ids.end(), ids.begin())) {
            return kv_tok_ids.size();
        }
        // Continuous-session Longest-Common-Prefix rollback (safe whenever no DeltaNet, no KV-Vault, and sliding rings haven't wrapped!)
        const auto& C = model.cfg;
        bool can_rollback = !C.has_deltanet && !kv_vault.active &&
                            (C.sliding_window == 0 || (int)kv_tok_ids.size() <= C.sliding_window);
        if (can_rollback) {
            size_t lim = std::min(kv_tok_ids.size(), ids.size() > 0 ? ids.size() - 1 : 0);
            size_t lcp = 0;
            while (lcp < lim && kv_tok_ids[lcp] == ids[lcp]) ++lcp;
            if (lcp >= 32) {
                kv_tok_ids.resize(lcp);
                recent_toks.clear();
                return lcp;
            }
        }
        return 0;
    }

    // Record reusable All-GPU decode command buffer ONCE per (ns_slide, ns_glob) bucket -> 0.02 ms CPU submit (eliminates 3.1 ms/tok re-record!)
    void record_cached_decode_cmd(uint32_t ns_slide, uint32_t ns_glob) {
        const auto& C = model.cfg;
        int H = C.hidden_size, V = C.vocab_size;
        struct GemvS4PC { uint32_t q, s, xo, yo, M, K, add; float sc; };
        struct RmsPC    { uint32_t w, N; float eps; uint32_t opw; };
        struct VecPC    { uint32_t mode, N; float sc; uint32_t pad; };
        struct AttnPC {
            uint32_t ph, kv_base, pos, max_slots, nq, nkv, D, rd, flags, qn, kn, qb, kb, vb;
            float eps, theta, asc;
            uint32_t n_splits, win_len, write_slot, hot_len, recall_base, recall_len;
        };

        VkCommandBuffer orig_cmd = cmd;
        cmd = cmd_decode;
        ORO_VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = 0; // Reusable across submissions!
        ORO_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

        auto emit_s4 = [&](const VkPipe* sl, const S4Matrix& m) {
            GemvS4PC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2), 0, 0, (uint32_t)m.M, (uint32_t)m.K, 0, 1.0f};
            dispatch(sl[m.slab_id & 3], &pc, sizeof(pc), ((uint32_t)m.M + 7u) / 8u);
        };

        VkBufferCopy c_emb{0, 0, (VkDeviceSize)H * 4};
        vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &c_emb);
        barrier(); // transfer -> compute

        uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
        const float post_eps = (C.post_norm_eps > 0.0f) ? C.post_norm_eps : C.rms_norm_eps;
        uint32_t act_mode = C.use_gelu ? 4u : 0u;
        VecPC va{1, (uint32_t)H, 1.0f, 0};

        bool xn_ready = false;
        bool qx_xn_ready = false;
        const bool wave32_ok   = (min_subgroup_size >= 32u) || (has_subgroup_size_control && min_subgroup_size <= 32u && 32u <= max_subgroup_size);
        const bool fuse_pn_q8  = use_q8_dp4a && (s2_fold_alpha <= 0.0f) && !s2_use_full_fwht && ((H & 127) == 0) && wave32_ok;
        const bool fuse_att_q8 = attn_qo_s3 && use_q8_dp4a && !s2_use_full_fwht && wave32_ok;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            const auto& L = model.layers[li];
            if (!xn_ready) {
                RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm, &r1, sizeof(r1), 1);
                barrier_compute();
                qx_xn_ready = false;
            }
            xn_ready = false;

            if (attn_qo_s3) {
                emit_s4(p_sl_k, L.wk);
                if (!L.k_eq_v) emit_s4(p_sl_v, L.wv);
                if (!qx_xn_ready) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwx{(uint32_t)H, 0u, 0u, 0u};
                    dispatch(use_q8_dp4a ? p_fwht128_q8_xn : p_fwht128_xn, &fwx, sizeof(fwx), ((uint32_t)H + 127u) / 128u);
                    barrier_compute();
                }
                qx_xn_ready = false;
                const auto& mq = gpu_s3_wq[li];
                uint32_t a3_g256 = attn_qo_s3_g256 ? 2u : 0u;
                GemvS4PC pq3{(uint32_t)(mq.off_q >> 4), (uint32_t)(mq.off_sz >> 2), 0u, 0u, (uint32_t)mq.M, (uint32_t)mq.K, a3_g256, 1.0f};
                dispatch(p_s3_q, &pq3, sizeof(pq3), use_q8_dp4a ? (((uint32_t)mq.M + 7u) / 8u) : (((uint32_t)mq.M + 15u) / 16u));
            } else {
                emit_s4(p_sl_q, L.wq);
                emit_s4(p_sl_k, L.wk);
                if (!L.k_eq_v) emit_s4(p_sl_v, L.wv);
            }
            barrier_compute();
            if (lora_active() && !C.has_q_gate && !L.k_eq_v) {
                emit_lora_decode_1tok(p_lg1_a_xn, p_lg1_b_q, lora_off_Aq(li), lora_off_Bq(li), (uint32_t)L.wq.M, (uint32_t)H);
                emit_lora_decode_1tok(p_lg1_a_xn, p_lg1_b_v, lora_off_Av(li), lora_off_Bv(li), (uint32_t)L.wv.M, (uint32_t)H);
            }

            uint32_t lhd  = (uint32_t)(L.head_dim > 0 ? L.head_dim : C.head_dim);
            uint32_t lnkv = (uint32_t)(L.n_kv > 0 ? L.n_kv : C.num_key_value_heads);
            uint32_t lrd  = (uint32_t)C.layer_rot_dim(li);
            float l_theta = C.layer_rope_theta(li);
            float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
            uint32_t win_len = (L.is_sliding && C.sliding_window > 0) ? (uint32_t)C.sliding_window : 0u;
            bool do_attn_q8 = fuse_att_q8 && !kv_int8 && (lhd >= 128u) && ((lhd & 127u) == 0u) &&
                              ((uint32_t)gpu_s3_wo[li].K == (uint32_t)C.num_attention_heads * lhd);
            uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                           | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                           | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                           | (C.layer_rope_prop(li) ? 64u : 0u)
                           | (do_attn_q8 ? 128u : 0u) | (kv_int8 ? 256u : 0u);
            uint32_t n_splits = (win_len > 0u) ? ns_slide : ns_glob;
            uint32_t G = (uint32_t)C.num_attention_heads / std::max(1u, lnkv);
            uint32_t g_chunks = (lhd == 128u && !kv_int8) ? ((G + 15u) >> 4u) : ((G + 7u) >> 3u);
            AttnPC apc{0, kv_layer_base_u32[li], 0xFFFFFFFFu, kv_layer_max_slots[li],
                       (uint32_t)C.num_attention_heads, lnkv,
                       lhd, lrd, flags,
                       L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                       C.rms_norm_eps, l_theta, l_asc, n_splits, win_len,
                       0u, 0u, kv_vault.hot_limit, 0u};
            dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads + lnkv);
            barrier_compute();
            apc.ph = 1;
            dispatch2d(p_attn, &apc, sizeof(apc), lnkv * g_chunks, n_splits);
            if (n_splits > 1u) {
                barrier_compute();
                apc.ph = 2;
                dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads);
            }
            barrier_compute();
            if (attn_qo_s3) {
                const auto& mo = gpu_s3_wo[li];
                if (!do_attn_q8) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwo{(uint32_t)mo.K, 0u, 0u, 0u};
                    dispatch(use_q8_dp4a ? p_fwht128_q8_aout : p_fwht128_aout, &fwo, sizeof(fwo), ((uint32_t)mo.K + 127u) / 128u);
                    barrier_compute();
                }
                uint32_t a3_g256 = attn_qo_s3_g256 ? 2u : 0u;
                GemvS4PC po3{(uint32_t)(mo.off_q >> 4), (uint32_t)(mo.off_sz >> 2), 0u, 0u, (uint32_t)mo.M, (uint32_t)mo.K, a3_g256, 1.0f};
                dispatch(p_s3_o, &po3, sizeof(po3), use_q8_dp4a ? (((uint32_t)mo.M + 7u) / 8u) : (((uint32_t)mo.M + 15u) / 16u));
            } else {
                emit_s4(p_sl_o, L.wo);
            }
            barrier_compute();
            if (lora_active()) {
                emit_lora_decode_1tok(p_lg1_a_aout, p_lg1_b_sub, lora_off_Ao(li), lora_off_Bo(li), (uint32_t)H, lora_aout_dim());
            }

            if (L.has_post_norms) {
                if ((H & 3) == 0 && (L.post_ln_off & 3u) == 0u && (L.pre_ff_ln_off & 3u) == 0u) {
                    bool do_q8 = fuse_pn_q8 && all_s2_zero_tail && gpu_s2_active && L.gpu_exp_slab == 3 && gpu_s2_k[li] > 0;
                    uint32_t pn_f = opw | (do_q8 ? (4u | (s2_use_fwht ? 0u : 8u)) : 0u);
                    struct PostNormPC { uint32_t w1, w2, N, flags; float eps1, eps2, cold_sc, lsc; };
                    PostNormPC ppc{L.post_ln_off, L.pre_ff_ln_off, (uint32_t)H, pn_f, post_eps, C.rms_norm_eps, 1.0f, 1.0f};
                    dispatch(p_post_norm_add_norm, &ppc, sizeof(ppc), 1);
                    barrier_compute();
                    qx_xn_ready = do_q8;
                } else {
                    RmsPC rpa{L.post_ln_off, (uint32_t)H, post_eps, opw};
                    dispatch(p_rmsnorm_sub, &rpa, sizeof(rpa), 1);
                    barrier_compute();
                    dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    barrier_compute();
                    RmsPC r2{L.pre_ff_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                    dispatch(p_rmsnorm, &r2, sizeof(r2), 1);
                    barrier_compute();
                    qx_xn_ready = false;
                }
            } else {
                // Fused b_x += b_sub + RMSNorm(b_x) -> b_xn (+ fused FWHT-128 & Q8_1 -> b_qx_xn!)
                bool do_q8 = fuse_pn_q8 && all_s2_zero_tail && gpu_s2_active && L.gpu_exp_slab == 3 && gpu_s2_k[li] > 0 && ((L.post_ln_off & 3u) == 0u);
                uint32_t rf = opw | (do_q8 ? (2u | (s2_use_fwht ? 0u : 4u)) : 0u);
                RmsPC r2{L.post_ln_off, (uint32_t)H, C.rms_norm_eps, rf};
                dispatch(p_add_rmsnorm, &r2, sizeof(r2), 1);
                barrier_compute();
                qx_xn_ready = do_q8;
            }

            if (all_s2_zero_tail && gpu_s2_active && L.gpu_exp_slab == 3) {
                // 8 GB / 16 GB 3-Tier GPU-First Overlapped MLP (fused FWHT+Q8 -> zero Wave-1 barrier when kh == 0!)
                uint32_t kh  = (uint32_t)L.gpu_hot_experts;
                uint32_t kh2 = (uint32_t)gpu_s2_k[li];
                bool did_w1 = false;
                // Wave 1: Tier-1 4-bit Gate+Up+SwiGLU (if kh > 0) || FWHT-128(b_xn -> b_qx_xn/b_xn_rot) in parallel!
                if (kh > 0u) {
                    did_w1 = true;
                    if (L.wgate.slab_id == L.wup.slab_id && L.wgate.M == L.wup.M && L.wgate.K == L.wup.K) {
                        struct GemvGuPC { uint32_t gq, gs, uq, us, M, K, act; float sc; };
                        GemvGuPC gupc{(uint32_t)(L.wgate.off_q >> 4), (uint32_t)(L.wgate.off_s >> 2),
                                      (uint32_t)(L.wup.off_q >> 4),   (uint32_t)(L.wup.off_s >> 2),
                                      (uint32_t)L.wgate.M, (uint32_t)L.wgate.K, act_mode, 1.0f};
                        dispatch(p_sl_gu[L.wgate.slab_id & 3], &gupc, sizeof(gupc), ((uint32_t)L.wgate.M + 3u) / 4u);
                    } else {
                        emit_s4(p_sl_g, L.wgate);
                        emit_s4(p_sl_u, L.wup);
                        barrier_compute();
                        VecPC vsw{act_mode, kh, 1.0f, 0};
                        dispatch(p_swiglu, &vsw, sizeof(vsw), (kh + 255u) / 256u);
                    }
                }
                if (kh2 > 0u && (s2_use_fwht || use_q8_dp4a) && !qx_xn_ready) {
                    did_w1 = true;
                    struct FwhtPC { uint32_t N, H, s_off, mode; };
                    FwhtPC fwx{(uint32_t)H, (s2_fold_alpha > 0.0f) ? (uint32_t)H : 0u, (uint32_t)(li * H), s2_use_fwht ? 0u : 1u};
                    dispatch(use_q8_dp4a ? p_fwht128_q8_xn : p_fwht128_xn, &fwx, sizeof(fwx), ((uint32_t)H + 127u) / 128u);
                    if (s2_use_full_fwht && !use_q8_dp4a) {
                        barrier_compute();
                        uint32_t nb = (uint32_t)(H >> 7);
                        FwhtPC fwc{(uint32_t)H, (uint32_t)fwht_full_p((int)nb), nb, 1u};
                        dispatch(p_fwht128_xn, &fwc, sizeof(fwc), 1u);
                    }
                }
                qx_xn_ready = false;
                if (did_w1) barrier_compute();
                // Wave 2: Tier-1 4-bit W_down (-> b_sub) || Tier-2 3/2-bit Fused Gate+Up+SwiGLU (-> b_gate) in parallel!
                if (kh > 0u) emit_s4(p_sl_d, L.wdown);
                if (kh2 > 0u) {
                    const auto& mg = gpu_s2_gate[li];
                    const auto& mu = gpu_s2_up[li];
                    const auto& md = gpu_s2_down[li];
                    uint32_t g256_f = s2_use_g256 ? 2u : 0u;
                    uint32_t s3_g256_f = gpu_s3_use_g256 ? 2u : 0u;
                    uint32_t d_add  = (kh > 0u) ? 1u : 0u;
                    GemvS4PC pd2{(uint32_t)(md.off_q >> 4), (uint32_t)(md.off_sz >> 2), 0u, 0u, (uint32_t)md.M, (uint32_t)md.K, d_add | (gpu_s2_use_s3_d ? s3_g256_f : g256_f), 1.0f};
                    bool can_fused_gu = !repo_prune_active && ((!gpu_s2_use_s3_gu) || (gpu_s2_use_s3_g && gpu_s2_use_s3_u && use_q8_dp4a)) &&
                                        mg.slab_id == mu.slab_id && (s2_use_fwht || use_q8_dp4a) && p_s2_gu[mg.slab_id].pipe != VK_NULL_HANDLE;
                    if (can_fused_gu) {
                        struct GemvS2GuPC { uint32_t gq, gs, uq, us, M, K, flags; float sc; };
                        uint32_t gu_g256 = ((!gpu_s2_use_s3_gu && s2_use_g256) || (gpu_s2_use_s3_g && gpu_s2_use_s3_u && gpu_s3_use_g256)) ? 8u : 0u;
                        GemvS2GuPC gu2{(uint32_t)(mg.off_q >> 4), (uint32_t)(mg.off_sz >> 2),
                                       (uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_sz >> 2),
                                       (uint32_t)mg.M, (uint32_t)mg.K, act_mode | gu_g256, 1.0f};
                        uint32_t wg_gu = use_q8_dp4a ? ((gpu_s2_use_s3_g && gpu_s2_use_s3_u) ? (((uint32_t)mg.M + 15u) / 16u) : (((uint32_t)mg.M + 3u) / 4u)) : (((uint32_t)mg.M + 7u) / 8u);
                        dispatch(p_s2_gu[mg.slab_id], &gu2, sizeof(gu2), wg_gu);
                        barrier_compute();
                        struct FwhtPC { uint32_t N, H, s_off, mode; } fwh{kh2, 0u, 0u, s2_use_fwht ? 0u : 1u};
                        dispatch(use_q8_dp4a ? p_fwht128_q8_g2h : p_fwht128_g2h, &fwh, sizeof(fwh), (kh2 + 127u) / 128u);
                    } else {
                        GemvS4PC pg2{(uint32_t)(mg.off_q >> 4), (uint32_t)(mg.off_sz >> 2), 0u, 0u, (uint32_t)mg.M, (uint32_t)mg.K, gpu_s2_use_s3_g ? s3_g256_f : g256_f, 1.0f};
                        GemvS4PC pu2{(uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_sz >> 2), 0u, 0u, (uint32_t)mu.M, (uint32_t)mu.K, gpu_s2_use_s3_u ? s3_g256_f : g256_f, 1.0f};
                        uint32_t wg_g = use_q8_dp4a ? (((uint32_t)mg.M + 7u) / 8u) : (((uint32_t)mg.M + 15u) / 16u);
                        uint32_t wg_u = use_q8_dp4a ? (((uint32_t)mu.M + 7u) / 8u) : (((uint32_t)mu.M + 15u) / 16u);
                        dispatch(p_s2_g[mg.slab_id], &pg2, sizeof(pg2), wg_g);
                        dispatch(p_s2_u[mu.slab_id], &pu2, sizeof(pu2), wg_u);
                        barrier_compute();
                        if (use_q8_dp4a) {
                            VecPC vsw2{act_mode, kh2, 1.0f, 0};
                            dispatch(p_swiglu, &vsw2, sizeof(vsw2), (kh2 + 255u) / 256u);
                            barrier_compute();
                            if (repo_prune_active && (lora_init || xray_init)) {
                                LoraOpsPC rmp{7u, kh2, 0u, (uint32_t)((size_t)li * (size_t)C.intermediate_size), 0u, 0u, 1u, 0.0f, 0.0f};
                                dispatch(p_repo_mask_1, &rmp, sizeof(rmp), (kh2 + 255u) / 256u);
                                barrier_compute();
                            }
                            struct FwhtPC { uint32_t N, H, s_off, mode; } fwh{kh2, 0u, 0u, s2_use_fwht ? 0u : 1u};
                            dispatch(p_fwht128_q8_h, &fwh, sizeof(fwh), (kh2 + 127u) / 128u);
                        } else if (s2_use_fwht && !repo_prune_active) {
                            struct SwFPC { uint32_t N, act, p0, p1; } sfp{kh2, act_mode, 0u, 0u};
                            dispatch(p_swiglu_fwht128, &sfp, sizeof(sfp), (kh2 + 127u) / 128u);
                        } else {
                            VecPC vsw2{act_mode, kh2, 1.0f, 0};
                            dispatch(p_swiglu, &vsw2, sizeof(vsw2), (kh2 + 255u) / 256u);
                            if (repo_prune_active && (lora_init || xray_init)) {
                                barrier_compute();
                                LoraOpsPC rmp{7u, kh2, 0u, (uint32_t)((size_t)li * (size_t)C.intermediate_size), 0u, 0u, 1u, 0.0f, 0.0f};
                                dispatch(p_repo_mask_1, &rmp, sizeof(rmp), (kh2 + 255u) / 256u);
                            }
                            if (s2_use_fwht) {
                                barrier_compute();
                                struct FwhtPC { uint32_t N, H, s_off, mode; } fwh{kh2, 0u, 0u, 0u};
                                dispatch(p_fwht128_h, &fwh, sizeof(fwh), (kh2 + 127u) / 128u);
                            }
                        }
                    }
                    barrier_compute();
                    // Wave 4: Tier-2 2-bit W_down (stores or adds into b_sub!)
                    dispatch(p_s2_d[md.slab_id], &pd2, sizeof(pd2), use_q8_dp4a ? (((uint32_t)md.M + 7u) / 8u) : (((uint32_t)md.M + 15u) / 16u));
                }
                barrier_compute();
            } else if (!lora_active() && !repo_prune_active && L.wgate.slab_id == L.wup.slab_id && L.wgate.M == L.wup.M && L.wgate.K == L.wup.K) {
                struct GemvGuPC { uint32_t gq, gs, uq, us, M, K, act; float sc; };
                GemvGuPC gupc{(uint32_t)(L.wgate.off_q >> 4), (uint32_t)(L.wgate.off_s >> 2),
                              (uint32_t)(L.wup.off_q >> 4),   (uint32_t)(L.wup.off_s >> 2),
                              (uint32_t)L.wgate.M, (uint32_t)L.wgate.K, act_mode, 1.0f};
                dispatch(p_sl_gu[L.wgate.slab_id & 3], &gupc, sizeof(gupc), ((uint32_t)L.wgate.M + 3u) / 4u);
                barrier_compute();
                emit_s4(p_sl_d, L.wdown);
                barrier_compute();
            } else {
                emit_s4(p_sl_g, L.wgate);
                emit_s4(p_sl_u, L.wup);
                barrier_compute();
                if (lora_active()) {
                    emit_lora_decode_1tok(p_lg1_a_xn, p_lg1_b_gate, lora_off_Ag(li), lora_off_Bg(li), (uint32_t)L.wgate.M, (uint32_t)H);
                    emit_lora_decode_1tok(p_lg1_a_xn, p_lg1_b_up,   lora_off_Au(li), lora_off_Bu(li), (uint32_t)L.wup.M,   (uint32_t)H);
                }
                VecPC vsw{act_mode, (uint32_t)L.wgate.M, 1.0f, 0};
                dispatch(p_swiglu, &vsw, sizeof(vsw), ((uint32_t)L.wgate.M + 255u) / 256u);
                barrier_compute();
                if (repo_prune_active && lora_init) {
                    LoraOpsPC rmp{7u, (uint32_t)L.wgate.M, 0u, (uint32_t)((size_t)li * (size_t)C.intermediate_size), 0u, 0u, 1u, 0.0f, 0.0f};
                    dispatch(p_repo_mask_1, &rmp, sizeof(rmp), ((uint32_t)L.wgate.M + 255u) / 256u);
                    barrier_compute();
                }
                emit_s4(p_sl_d, L.wdown);
                barrier_compute();
                if (lora_active()) {
                    emit_lora_decode_1tok(p_lg1_a_h, p_lg1_b_sub, lora_off_Ad(li), lora_off_Bd(li), (uint32_t)H, (uint32_t)L.wdown.K);
                }
            }

            const bool do_steer_l = (xray_steer_active && xray_init && li >= xray_steer_lo && li <= xray_steer_hi);
            if (L.has_post_norms) {
                uint32_t next_norm_off = (li + 1 < C.num_hidden_layers) ? model.layers[li + 1].in_ln_off : model.final_norm_off;
                if (!do_steer_l && (H & 3) == 0 && (L.post_ff_ln_off & 3u) == 0u && (next_norm_off & 3u) == 0u) {
                    bool next_is_lm2 = (li + 1 == C.num_hidden_layers && gpu_lm_active && gpu_lm_is_s2);
                    bool do_q8 = fuse_pn_q8 && ((li + 1 < C.num_hidden_layers && attn_qo_s3) || next_is_lm2);
                    bool no_fw = next_is_lm2 && !s2_use_fwht;
                    uint32_t pn_f = opw | (do_q8 ? (4u | (no_fw ? 8u : 0u)) : 0u);
                    struct PostNormPC { uint32_t w1, w2, N, flags; float eps1, eps2, cold_sc, lsc; };
                    PostNormPC ppc{L.post_ff_ln_off, next_norm_off, (uint32_t)H, pn_f, post_eps, C.rms_norm_eps, 1.0f, L.layer_scalar};
                    dispatch(p_post_norm_add_norm, &ppc, sizeof(ppc), 1);
                    if (li + 1 < C.num_hidden_layers) barrier_compute();
                    xn_ready = true;
                    qx_xn_ready = do_q8;
                } else {
                    RmsPC rpf{L.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                    dispatch(p_rmsnorm_sub, &rpf, sizeof(rpf), 1);
                    barrier_compute();
                    dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    if (L.layer_scalar != 1.0f) {
                        barrier_compute();
                        VecPC vls{5u, (uint32_t)H, L.layer_scalar, 0u};
                        dispatch(p_scale_x, &vls, sizeof(vls), ((uint32_t)H + 255u) / 256u);
                    }
                    barrier_compute();
                    if (do_steer_l) {
                        LoraOpsPC xsp{9u, (uint32_t)H, (uint32_t)((size_t)li * (size_t)H), (uint32_t)((size_t)li * (size_t)H),
                                      0u, 0u, 0u, xray_steer_alpha, xray_steer_thresh};
                        dispatch(p_xray_steer_1, &xsp, sizeof(xsp), 1u);
                        barrier_compute();
                    }
                    xn_ready = false;
                    qx_xn_ready = false;
                }
            } else if (do_steer_l) {
                dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                barrier_compute();
                LoraOpsPC xsp{9u, (uint32_t)H, (uint32_t)((size_t)li * (size_t)H), (uint32_t)((size_t)li * (size_t)H),
                              0u, 0u, 0u, xray_steer_alpha, xray_steer_thresh};
                dispatch(p_xray_steer_1, &xsp, sizeof(xsp), 1u);
                barrier_compute();
                xn_ready = false;
                qx_xn_ready = false;
            } else {
                // Fuse b_x += b_sub + NEXT layer's in_ln_off (or final_norm_off) + FWHT-128 & Q8_1!
                uint32_t next_norm_off = (li + 1 < C.num_hidden_layers) ? model.layers[li + 1].in_ln_off : model.final_norm_off;
                bool next_is_lm2 = (li + 1 == C.num_hidden_layers && gpu_lm_active && gpu_lm_is_s2);
                bool do_q8 = fuse_pn_q8 && ((next_norm_off & 3u) == 0u) && ((li + 1 < C.num_hidden_layers && attn_qo_s3) || next_is_lm2);
                bool no_fw = next_is_lm2 && !s2_use_fwht;
                uint32_t rf = opw | (do_q8 ? (2u | (no_fw ? 4u : 0u)) : 0u);
                RmsPC rn{next_norm_off, (uint32_t)H, C.rms_norm_eps, rf};
                dispatch(p_add_rmsnorm, &rn, sizeof(rn), 1);
                if (li + 1 < C.num_hidden_layers) barrier_compute();
                xn_ready = true;
                qx_xn_ready = do_q8;
            }
        }

        if (!xn_ready) {
            RmsPC rf{model.final_norm_off, (uint32_t)H, C.rms_norm_eps, opw};
            dispatch(p_rmsnorm, &rf, sizeof(rf), 1);
            qx_xn_ready = false;
        }
        barrier(); // compute -> transfer
        VkBufferCopy c_out{0, 0, (VkDeviceSize)H * 4};
        vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_out);
        if (gpu_lm_active) {
            if (gpu_lm_is_s2) {
                if ((s2_use_fwht || use_q8_dp4a) && !qx_xn_ready) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; };
                    FwhtPC fwx{(uint32_t)H, 0u, 0u, s2_use_fwht ? 0u : 1u};
                    dispatch(use_q8_dp4a ? p_fwht128_q8_xn : p_fwht128_xn, &fwx, sizeof(fwx), ((uint32_t)H + 127u) / 128u);
                    barrier_compute();
                }
                GemvS4PC lpc{(uint32_t)(lm_s2_mat.off_q >> 4), (uint32_t)(lm_s2_mat.off_sz >> 2), 0u, 0u, (uint32_t)V, (uint32_t)H, lm_s2_g256 ? 2u : 0u, 1.0f};
                dispatch(p_lm_s2, &lpc, sizeof(lpc), use_q8_dp4a ? (((uint32_t)V + 7u) / 8u) : (((uint32_t)V + 15u) / 16u));
            } else {
                GemvS4PC lpc{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2), 0u, 0u, (uint32_t)V, (uint32_t)H, 0u, 1.0f};
                dispatch(p_lm_s4, &lpc, sizeof(lpc), ((uint32_t)V + 7u) / 8u);
            }
            barrier();
            VkBufferCopy c_lm{0, 0, (VkDeviceSize)V * 4};
            vkCmdCopyBuffer(cmd, b_lm_out.buf, b_lm_rb.buf, 1, &c_lm);
        }
        ORO_VK_CHECK(vkEndCommandBuffer(cmd));
        cmd = orig_cmd;
        cached_dec_ns_slide = ns_slide;
        cached_dec_ns_glob  = ns_glob;
    }

    // Pre-record static per-layer Hybrid 3-Tier command buffers ONCE per (ns_slide, ns_glob) bucket!
    // Eliminates 100% of per-token vkResetCommandBuffer + vkCmd* CPU recording (~1,100 dispatches/tok) and fuses add_io!
    void record_cached_hybrid_cmds(uint32_t ns_slide, uint32_t ns_glob) {
        const auto& C = model.cfg;
        int Lc = C.num_hidden_layers, H = C.hidden_size, I = C.intermediate_size, V = C.vocab_size;
        if (cmd_attn_h.empty()) {
            cmd_attn_h.resize(Lc, VK_NULL_HANDLE);
            cmd_mlp_h.resize(Lc, VK_NULL_HANDLE);
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = cmd_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = (uint32_t)Lc;
            ORO_VK_CHECK(vkAllocateCommandBuffers(dev, &ai, cmd_attn_h.data()));
            ORO_VK_CHECK(vkAllocateCommandBuffers(dev, &ai, cmd_mlp_h.data()));
            ai.commandBufferCount = 1u;
            ORO_VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &cmd_lm_h));
        }
        struct GemvS4PC { uint32_t q, s, xo, yo, M, K, add; float sc; };
        struct RmsPC    { uint32_t w, N; float eps; uint32_t opw; };
        struct VecPC    { uint32_t mode, N; float sc; uint32_t pad; };
        struct AttnPC {
            uint32_t ph, kv_base, pos, max_slots, nq, nkv, D, rd, flags, qn, kn, qb, kb, vb;
            float eps, theta, asc;
            uint32_t n_splits, win_len, write_slot, hot_len, recall_base, recall_len;
        };
        VkCommandBuffer orig_cmd = cmd;
        auto emit_s4 = [&](const VkPipe* sl, const S4Matrix& m) {
            GemvS4PC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2), 0, 0, (uint32_t)m.M, (uint32_t)m.K, 0, 1.0f};
            dispatch(sl[m.slab_id & 3], &pc, sizeof(pc), ((uint32_t)m.M + 7u) / 8u);
        };
        uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
        const float post_eps = (C.post_norm_eps > 0.0f) ? C.post_norm_eps : C.rms_norm_eps;
        uint32_t act_mode = C.use_gelu ? 4u : 0u;
        uint32_t a3_g256 = attn_qo_s3_g256 ? 2u : 0u;
        uint32_t g256_f = s2_use_g256 ? 2u : 0u;
        VecPC va{1, (uint32_t)H, 1.0f, 0};
        VecPC vc{1, (uint32_t)H, cold_scale, 0};
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = 0;

        const bool wave32_ok   = (min_subgroup_size >= 32u) || (has_subgroup_size_control && min_subgroup_size <= 32u && 32u <= max_subgroup_size);
        const bool fuse_pn_q8  = use_q8_dp4a && (s2_fold_alpha <= 0.0f) && !s2_use_full_fwht && ((H & 127) == 0) && wave32_ok;
        const bool fuse_att_q8 = attn_qo_s3 && use_q8_dp4a && !s2_use_full_fwht && wave32_ok;
        for (int li = 0; li < Lc; ++li) {
            const auto& L = model.layers[li];
            uint32_t kh  = (uint32_t)L.gpu_hot_experts;
            uint32_t kh2 = (li < (int)gpu_s2_k.size()) ? (uint32_t)gpu_s2_k[li] : 0u;
            int k_tail = I - (int)kh - (int)kh2;
            int k_tail_prev = (li > 0) ? (I - model.layers[li - 1].gpu_hot_experts - gpu_s2_k[li - 1]) : 0;

            // 1) cmd_attn_h[li]: prev post-MLP finish (or emb copy) -> in_ln -> Q/K/V -> Attn(b_step_dyn) -> W_o -> post-attn norm -> copy(b_xn -> b_rb)
            cmd = cmd_attn_h[li];
            ORO_VK_CHECK(vkResetCommandBuffer(cmd, 0));
            ORO_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            struct PostNormPC { uint32_t w1, w2, N, flags; float eps1, eps2, csc, lsc; };
            bool in_ln_done = false;
            bool qx_in_ready = false;
            if (li == 0) {
                VkBufferCopy c_emb{0, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &c_emb);
                barrier();
            } else {
                const auto& P = model.layers[li - 1];
                if (P.has_post_norms) {
                    if ((H & 3) == 0 && (P.post_ff_ln_off & 3u) == 0u && (L.in_ln_off & 3u) == 0u) {
                        bool do_q8 = fuse_pn_q8 && attn_qo_s3;
                        PostNormPC ppc{P.post_ff_ln_off, L.in_ln_off, (uint32_t)H, opw | (k_tail_prev > 0 ? 2u : 0u) | (do_q8 ? 4u : 0u),
                                       post_eps, C.rms_norm_eps, cold_scale, P.layer_scalar};
                        dispatch(p_post_norm_add_norm, &ppc, sizeof(ppc), 1);
                        barrier_compute();
                        in_ln_done = true;
                        qx_in_ready = do_q8;
                    } else {
                        if (k_tail_prev > 0) {
                            dispatch(p_add_io_sub, &vc, sizeof(vc), ((uint32_t)H + 255u) / 256u);
                            barrier_compute();
                        }
                        RmsPC rpf{P.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                        dispatch(p_rmsnorm_sub, &rpf, sizeof(rpf), 1);
                        barrier_compute();
                        dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                        if (P.layer_scalar != 1.0f) {
                            barrier_compute();
                            VecPC vls{5u, (uint32_t)H, P.layer_scalar, 0u};
                            dispatch(p_scale_x, &vls, sizeof(vls), ((uint32_t)H + 255u) / 256u);
                        }
                        barrier_compute();
                    }
                } else if (k_tail_prev > 0) {
                    dispatch(p_add_io, &vc, sizeof(vc), ((uint32_t)H + 255u) / 256u);
                    barrier_compute();
                }
            }
            if (!in_ln_done) {
                RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm, &r1, sizeof(r1), 1);
                barrier_compute();
            }

            if (attn_qo_s3) {
                emit_s4(p_sl_k, L.wk);
                if (!L.k_eq_v) emit_s4(p_sl_v, L.wv);
                if (!qx_in_ready) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwx{(uint32_t)H, 0u, 0u, 0u};
                    dispatch(use_q8_dp4a ? p_fwht128_q8_xn : p_fwht128_xn, &fwx, sizeof(fwx), ((uint32_t)H + 127u) / 128u);
                    barrier_compute();
                }
                const auto& mq = gpu_s3_wq[li];
                GemvS4PC pq3{(uint32_t)(mq.off_q >> 4), (uint32_t)(mq.off_sz >> 2), 0u, 0u, (uint32_t)mq.M, (uint32_t)mq.K, a3_g256, 1.0f};
                dispatch(p_s3_q, &pq3, sizeof(pq3), use_q8_dp4a ? (((uint32_t)mq.M + 7u) / 8u) : (((uint32_t)mq.M + 15u) / 16u));
            } else {
                emit_s4(p_sl_q, L.wq);
                emit_s4(p_sl_k, L.wk);
                if (!L.k_eq_v) emit_s4(p_sl_v, L.wv);
            }
            barrier_compute();
            if (lora_active() && !C.has_q_gate && !L.k_eq_v) {
                emit_lora_decode_1tok(p_lg1_a_xn, p_lg1_b_q, lora_off_Aq(li), lora_off_Bq(li), (uint32_t)L.wq.M, (uint32_t)H);
                emit_lora_decode_1tok(p_lg1_a_xn, p_lg1_b_v, lora_off_Av(li), lora_off_Bv(li), (uint32_t)L.wv.M, (uint32_t)H);
            }

            uint32_t lhd  = (uint32_t)(L.head_dim > 0 ? L.head_dim : C.head_dim);
            uint32_t lnkv = (uint32_t)(L.n_kv > 0 ? L.n_kv : C.num_key_value_heads);
            uint32_t lrd  = (uint32_t)C.layer_rot_dim(li);
            float l_theta = C.layer_rope_theta(li);
            float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
            uint32_t win_len = (L.is_sliding && C.sliding_window > 0) ? (uint32_t)C.sliding_window : 0u;
            bool do_attn_q8 = fuse_att_q8 && !kv_int8 && (lhd >= 128u) && ((lhd & 127u) == 0u) &&
                              ((uint32_t)gpu_s3_wo[li].K == (uint32_t)C.num_attention_heads * lhd);
            uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                           | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                           | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                           | (C.layer_rope_prop(li) ? 64u : 0u)
                           | (do_attn_q8 ? 128u : 0u) | (kv_int8 ? 256u : 0u);
            uint32_t n_splits = (win_len > 0u) ? ns_slide : ns_glob;
            uint32_t G = (uint32_t)C.num_attention_heads / std::max(1u, lnkv);
            uint32_t g_chunks = (lhd == 128u && !kv_int8) ? ((G + 15u) >> 4u) : ((G + 7u) >> 3u);
            AttnPC apc{0, kv_layer_base_u32[li], 0xFFFFFFFFu, kv_layer_max_slots[li],
                       (uint32_t)C.num_attention_heads, lnkv,
                       lhd, lrd, flags,
                       L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                       C.rms_norm_eps, l_theta, l_asc, n_splits, win_len,
                       0u, 0u, kv_vault.hot_limit, 0u};
            dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads + lnkv);
            barrier_compute();
            apc.ph = 1;
            dispatch2d(p_attn, &apc, sizeof(apc), lnkv * g_chunks, n_splits);
            if (n_splits > 1u) {
                barrier_compute();
                apc.ph = 2;
                dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads);
            }
            barrier_compute();
            if (attn_qo_s3) {
                const auto& mo = gpu_s3_wo[li];
                if (!do_attn_q8) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwo{(uint32_t)mo.K, 0u, 0u, 0u};
                    dispatch(use_q8_dp4a ? p_fwht128_q8_aout : p_fwht128_aout, &fwo, sizeof(fwo), ((uint32_t)mo.K + 127u) / 128u);
                    barrier_compute();
                }
                GemvS4PC po3{(uint32_t)(mo.off_q >> 4), (uint32_t)(mo.off_sz >> 2), 0u, 0u, (uint32_t)mo.M, (uint32_t)mo.K, a3_g256, 1.0f};
                dispatch(p_s3_o, &po3, sizeof(po3), use_q8_dp4a ? (((uint32_t)mo.M + 7u) / 8u) : (((uint32_t)mo.M + 15u) / 16u));
            } else {
                emit_s4(p_sl_o, L.wo);
            }
            barrier_compute();
            if (lora_active()) {
                emit_lora_decode_1tok(p_lg1_a_aout, p_lg1_b_sub, lora_off_Ao(li), lora_off_Bo(li), (uint32_t)H, lora_aout_dim());
            }
            bool qx_mlp_ready = false;
            if (L.has_post_norms) {
                if ((H & 3) == 0 && (L.post_ln_off & 3u) == 0u && (L.pre_ff_ln_off & 3u) == 0u) {
                    bool do_q8 = fuse_pn_q8 && kh2 > 0u;
                    uint32_t pn_f = opw | (do_q8 ? (4u | (s2_use_fwht ? 0u : 8u)) : 0u);
                    PostNormPC ppc{L.post_ln_off, L.pre_ff_ln_off, (uint32_t)H, pn_f,
                                   post_eps, C.rms_norm_eps, 1.0f, 1.0f};
                    dispatch(p_post_norm_add_norm, &ppc, sizeof(ppc), 1);
                    qx_mlp_ready = do_q8;
                } else {
                    RmsPC rpa{L.post_ln_off, (uint32_t)H, post_eps, opw};
                    dispatch(p_rmsnorm_sub, &rpa, sizeof(rpa), 1);
                    barrier_compute();
                    dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    barrier_compute();
                    RmsPC r2{L.pre_ff_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                    dispatch(p_rmsnorm, &r2, sizeof(r2), 1);
                }
            } else {
                bool do_q8 = fuse_pn_q8 && kh2 > 0u && ((L.post_ln_off & 3u) == 0u);
                uint32_t rf = opw | (do_q8 ? (2u | (s2_use_fwht ? 0u : 4u)) : 0u);
                RmsPC r2{L.post_ln_off, (uint32_t)H, C.rms_norm_eps, rf};
                dispatch(p_add_rmsnorm, &r2, sizeof(r2), 1);
                qx_mlp_ready = do_q8;
            }
            if (k_tail > 0) {
                barrier(); // compute -> transfer
                VkBufferCopy c_xn{0, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_xn);
            } else {
                barrier_compute();
            }
            ORO_VK_CHECK(vkEndCommandBuffer(cmd));

            // 2) cmd_mlp_h[li]: Overlapped GPU Tier-1 + Tier-2 MLP (runs in parallel with CPU tail!)
            cmd = cmd_mlp_h[li];
            ORO_VK_CHECK(vkResetCommandBuffer(cmd, 0));
            ORO_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            bool did_hyb_w1 = false;
            if (kh > 0u) {
                did_hyb_w1 = true;
                if (L.wgate.slab_id == L.wup.slab_id && L.wgate.M == L.wup.M && L.wgate.K == L.wup.K) {
                    struct GemvGuPC { uint32_t gq, gs, uq, us, M, K, act; float sc; };
                    GemvGuPC gupc{(uint32_t)(L.wgate.off_q >> 4), (uint32_t)(L.wgate.off_s >> 2),
                                  (uint32_t)(L.wup.off_q >> 4),   (uint32_t)(L.wup.off_s >> 2),
                                  (uint32_t)L.wgate.M, (uint32_t)L.wgate.K, act_mode, 1.0f};
                    dispatch(p_sl_gu[L.wgate.slab_id & 3], &gupc, sizeof(gupc), ((uint32_t)L.wgate.M + 3u) / 4u);
                } else {
                    emit_s4(p_sl_g, L.wgate);
                    emit_s4(p_sl_u, L.wup);
                    barrier_compute();
                    VecPC vsw{act_mode, kh, 1.0f, 0};
                    dispatch(p_swiglu, &vsw, sizeof(vsw), (kh + 255u) / 256u);
                }
            }
            if (kh2 > 0u && (s2_use_fwht || use_q8_dp4a) && !qx_mlp_ready) {
                did_hyb_w1 = true;
                struct FwhtPC { uint32_t N, H, s_off, mode; };
                FwhtPC fwx{(uint32_t)H, (s2_fold_alpha > 0.0f) ? (uint32_t)H : 0u, (uint32_t)(li * H), s2_use_fwht ? 0u : 1u};
                dispatch(use_q8_dp4a ? p_fwht128_q8_xn : p_fwht128_xn, &fwx, sizeof(fwx), ((uint32_t)H + 127u) / 128u);
                if (s2_use_full_fwht && !use_q8_dp4a) {
                    barrier_compute();
                    uint32_t nb = (uint32_t)(H >> 7);
                    FwhtPC fwc{(uint32_t)H, (uint32_t)fwht_full_p((int)nb), nb, 1u};
                    dispatch(p_fwht128_xn, &fwc, sizeof(fwc), 1u);
                }
            }
            if (did_hyb_w1) barrier_compute();
            bool fused_d_addx = false;
            if (kh > 0u) emit_s4(p_sl_d, L.wdown);
            if (kh2 > 0u) {
                const auto& mg = gpu_s2_gate[li];
                const auto& mu = gpu_s2_up[li];
                const auto& md = gpu_s2_down[li];
                uint32_t s3_g256_f = gpu_s3_use_g256 ? 2u : 0u;
                fused_d_addx = (!L.has_post_norms && kh == 0u && p_s2_d_x[md.slab_id].pipe != VK_NULL_HANDLE);
                uint32_t d_add = (kh > 0u || fused_d_addx) ? 1u : 0u;
                GemvS4PC pd2{(uint32_t)(md.off_q >> 4), (uint32_t)(md.off_sz >> 2), 0u, 0u, (uint32_t)md.M, (uint32_t)md.K, d_add | (gpu_s2_use_s3_d ? s3_g256_f : g256_f), 1.0f};
                bool can_fused_gu = !repo_prune_active && ((!gpu_s2_use_s3_gu) || (gpu_s2_use_s3_g && gpu_s2_use_s3_u && use_q8_dp4a)) &&
                                    mg.slab_id == mu.slab_id && (s2_use_fwht || use_q8_dp4a) && p_s2_gu[mg.slab_id].pipe != VK_NULL_HANDLE;
                if (can_fused_gu) {
                    struct GemvS2GuPC { uint32_t gq, gs, uq, us, M, K, flags; float sc; };
                    uint32_t gu_g256 = ((!gpu_s2_use_s3_gu && s2_use_g256) || (gpu_s2_use_s3_g && gpu_s2_use_s3_u && gpu_s3_use_g256)) ? 8u : 0u;
                    GemvS2GuPC gu2{(uint32_t)(mg.off_q >> 4), (uint32_t)(mg.off_sz >> 2),
                                   (uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_sz >> 2),
                                   (uint32_t)mg.M, (uint32_t)mg.K, act_mode | gu_g256, 1.0f};
                    uint32_t wg_gu = use_q8_dp4a ? ((gpu_s2_use_s3_g && gpu_s2_use_s3_u) ? (((uint32_t)mg.M + 15u) / 16u) : (((uint32_t)mg.M + 3u) / 4u)) : (((uint32_t)mg.M + 7u) / 8u);
                    dispatch(p_s2_gu[mg.slab_id], &gu2, sizeof(gu2), wg_gu);
                    barrier_compute();
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwh{kh2, 0u, 0u, s2_use_fwht ? 0u : 1u};
                    dispatch(use_q8_dp4a ? p_fwht128_q8_g2h : p_fwht128_g2h, &fwh, sizeof(fwh), (kh2 + 127u) / 128u);
                } else {
                    GemvS4PC pg2{(uint32_t)(mg.off_q >> 4), (uint32_t)(mg.off_sz >> 2), 0u, 0u, (uint32_t)mg.M, (uint32_t)mg.K, gpu_s2_use_s3_g ? s3_g256_f : g256_f, 1.0f};
                    GemvS4PC pu2{(uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_sz >> 2), 0u, 0u, (uint32_t)mu.M, (uint32_t)mu.K, gpu_s2_use_s3_u ? s3_g256_f : g256_f, 1.0f};
                    uint32_t wg_g = use_q8_dp4a ? (((uint32_t)mg.M + 7u) / 8u) : (((uint32_t)mg.M + 15u) / 16u);
                    uint32_t wg_u = use_q8_dp4a ? (((uint32_t)mu.M + 7u) / 8u) : (((uint32_t)mu.M + 15u) / 16u);
                    dispatch(p_s2_g[mg.slab_id], &pg2, sizeof(pg2), wg_g);
                    dispatch(p_s2_u[mu.slab_id], &pu2, sizeof(pu2), wg_u);
                    barrier_compute();
                    if (use_q8_dp4a) {
                        VecPC vsw2{act_mode, kh2, 1.0f, 0};
                        dispatch(p_swiglu, &vsw2, sizeof(vsw2), (kh2 + 255u) / 256u);
                        barrier_compute();
                        if (repo_prune_active && (lora_init || xray_init)) {
                            LoraOpsPC rmp{7u, kh2, 0u, (uint32_t)((size_t)li * (size_t)C.intermediate_size), 0u, 0u, 1u, 0.0f, 0.0f};
                            dispatch(p_repo_mask_1, &rmp, sizeof(rmp), (kh2 + 255u) / 256u);
                            barrier_compute();
                        }
                        struct FwhtPC { uint32_t N, H, s_off, mode; } fwh{kh2, 0u, 0u, s2_use_fwht ? 0u : 1u};
                        dispatch(p_fwht128_q8_h, &fwh, sizeof(fwh), (kh2 + 127u) / 128u);
                    } else if (s2_use_fwht && !repo_prune_active) {
                        struct SwFPC { uint32_t N, act, p0, p1; } sfp{kh2, act_mode, 0u, 0u};
                        dispatch(p_swiglu_fwht128, &sfp, sizeof(sfp), (kh2 + 127u) / 128u);
                    } else {
                        VecPC vsw2{act_mode, kh2, 1.0f, 0};
                        dispatch(p_swiglu, &vsw2, sizeof(vsw2), (kh2 + 255u) / 256u);
                        if (repo_prune_active && (lora_init || xray_init)) {
                            barrier_compute();
                            LoraOpsPC rmp{7u, kh2, 0u, (uint32_t)((size_t)li * (size_t)C.intermediate_size), 0u, 0u, 1u, 0.0f, 0.0f};
                            dispatch(p_repo_mask_1, &rmp, sizeof(rmp), (kh2 + 255u) / 256u);
                        }
                        if (s2_use_fwht) {
                            barrier_compute();
                            struct FwhtPC { uint32_t N, H, s_off, mode; } fwh{kh2, 0u, 0u, 0u};
                            dispatch(p_fwht128_h, &fwh, sizeof(fwh), (kh2 + 127u) / 128u);
                        }
                    }
                }
                barrier_compute();
                dispatch(fused_d_addx ? p_s2_d_x[md.slab_id] : p_s2_d[md.slab_id], &pd2, sizeof(pd2), use_q8_dp4a ? (((uint32_t)md.M + 7u) / 8u) : (((uint32_t)md.M + 15u) / 16u));
            }
            if (!L.has_post_norms && !fused_d_addx) {
                barrier_compute();
                dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
            }
            ORO_VK_CHECK(vkEndCommandBuffer(cmd));
        }

        // 3) cmd_lm_h: last layer post-MLP finish -> final_norm -> copy(b_xn -> b_rb) -> GPU LM Head -> copy(b_lm_out -> b_lm_rb)
        cmd = cmd_lm_h;
        ORO_VK_CHECK(vkResetCommandBuffer(cmd, 0));
        ORO_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        int k_tail_last = I - model.layers[Lc - 1].gpu_hot_experts - gpu_s2_k[Lc - 1];
        const auto& LastL = model.layers[Lc - 1];
        struct PostNormPC { uint32_t w1, w2, N, flags; float eps1, eps2, csc, lsc; };
        bool fin_ln_done = false;
        bool qx_lm_ready = false;
        if (LastL.has_post_norms) {
            if ((H & 3) == 0 && (LastL.post_ff_ln_off & 3u) == 0u && (model.final_norm_off & 3u) == 0u) {
                bool do_q8 = fuse_pn_q8 && gpu_lm_active && gpu_lm_is_s2;
                uint32_t pn_f = opw | (k_tail_last > 0 ? 2u : 0u) | (do_q8 ? (4u | (s2_use_fwht ? 0u : 8u)) : 0u);
                PostNormPC ppc{LastL.post_ff_ln_off, model.final_norm_off, (uint32_t)H, pn_f,
                               post_eps, C.rms_norm_eps, cold_scale, LastL.layer_scalar};
                dispatch(p_post_norm_add_norm, &ppc, sizeof(ppc), 1);
                fin_ln_done = true;
                qx_lm_ready = do_q8;
            } else {
                if (k_tail_last > 0) {
                    dispatch(p_add_io_sub, &vc, sizeof(vc), ((uint32_t)H + 255u) / 256u);
                    barrier_compute();
                }
                RmsPC rpf{LastL.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                dispatch(p_rmsnorm_sub, &rpf, sizeof(rpf), 1);
                barrier_compute();
                dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                if (LastL.layer_scalar != 1.0f) {
                    barrier_compute();
                    VecPC vls{5u, (uint32_t)H, LastL.layer_scalar, 0u};
                    dispatch(p_scale_x, &vls, sizeof(vls), ((uint32_t)H + 255u) / 256u);
                }
                barrier_compute();
            }
        } else if (k_tail_last > 0) {
            dispatch(p_add_io, &vc, sizeof(vc), ((uint32_t)H + 255u) / 256u);
            barrier_compute();
        }
        if (!fin_ln_done) {
            RmsPC rf{model.final_norm_off, (uint32_t)H, C.rms_norm_eps, opw};
            dispatch(p_rmsnorm, &rf, sizeof(rf), 1);
        }
        barrier(); // compute -> transfer
        VkBufferCopy c_out{0, 0, (VkDeviceSize)H * 4};
        vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_out);
        if (gpu_lm_active) {
            if (gpu_lm_is_s2) {
                if ((s2_use_fwht || use_q8_dp4a) && !qx_lm_ready) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; };
                    FwhtPC fwx{(uint32_t)H, 0u, 0u, s2_use_fwht ? 0u : 1u};
                    dispatch(use_q8_dp4a ? p_fwht128_q8_xn : p_fwht128_xn, &fwx, sizeof(fwx), ((uint32_t)H + 127u) / 128u);
                    barrier_compute();
                }
                GemvS4PC lpc{(uint32_t)(lm_s2_mat.off_q >> 4), (uint32_t)(lm_s2_mat.off_sz >> 2), 0u, 0u, (uint32_t)V, (uint32_t)H, lm_s2_g256 ? 2u : 0u, 1.0f};
                dispatch(p_lm_s2, &lpc, sizeof(lpc), use_q8_dp4a ? (((uint32_t)V + 7u) / 8u) : (((uint32_t)V + 15u) / 16u));
            } else {
                GemvS4PC lpc{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2), 0u, 0u, (uint32_t)V, (uint32_t)H, 0u, 1.0f};
                dispatch(p_lm_s4, &lpc, sizeof(lpc), ((uint32_t)V + 7u) / 8u);
            }
            barrier();
            VkBufferCopy c_lm{0, 0, (VkDeviceSize)V * 4};
            vkCmdCopyBuffer(cmd, b_lm_out.buf, b_lm_rb.buf, 1, &c_lm);
        }
        ORO_VK_CHECK(vkEndCommandBuffer(cmd));
        cmd = orig_cmd;
        cached_hyb_ns_slide = ns_slide;
        cached_hyb_ns_glob  = ns_glob;
    }

    int step(int tok_id, int pos, bool skip_lm = false) {
        const auto& C = model.cfg;
        int H = C.hidden_size, I = C.intermediate_size, V = C.vocab_size;
        if (tok_id < 0 || tok_id >= V) tok_id = 0;
        if (pos == 0) { kv_tok_ids.clear(); kv_vault.reset(); }
        if (pos == (int)kv_tok_ids.size()) kv_tok_ids.push_back(tok_id);

        // Zero-re-record Cached Decode Fast Path (works for 8 GB 3-Tier GPU-First even with KV-Vault armed, AND 16 GB All-GPU!)
        if (kv_vault.active && !skip_lm && (all_gpu_batch_active || all_s2_zero_tail) && !kv_vault.has_vault_pages()) {
            kv_vault_flush_if_needed(1u);
        }
        if ((!skip_lm || jit_capture_hidden || jit_active()) && (all_gpu_batch_active || all_s2_zero_tail) && !kv_vault.has_vault_pages() && !profile_dense && !collect_heatmap && !in_spec_draft && !probe_prompt_hm) {
            float* io = (float*)b_io.mapped;
            const uint16_t* erow = model.embed_bf16.data() + (size_t)tok_id * H;
            const float esc = C.embed_scale;
            if ((int)cpu_x.size() < H) cpu_x.resize(H);
            for (int i = 0; i < H; ++i) cpu_x[i] = bf16_to_f32(erow[i]) * esc;
            if (C.embed_rms_norm) {
                double ss = 0.0;
                for (int i = 0; i < H; ++i) ss += (double)cpu_x[i] * (double)cpu_x[i];
                float inv = 1.0f / std::sqrt((float)(ss / (double)H) + C.rms_norm_eps);
                for (int i = 0; i < H; ++i) cpu_x[i] *= inv;
            }
            std::memcpy(io, cpu_x.data(), (size_t)H * 4);
            uint32_t max_sp = MAX_ATTN_SPLITS;
            if (const char* es = std::getenv("OROCHI_ATTN_SPLITS")) max_sp = (uint32_t)std::max(1, std::min((int)MAX_ATTN_SPLITS, std::atoi(es)));
            auto pick_splits = [&](uint32_t eff_t) -> uint32_t {
                if (eff_t >= 16384u) return std::min(128u, max_sp);
                if (eff_t >= 4096u)  return std::min(64u, max_sp);
                if (eff_t >= 1024u)  return std::min(32u, max_sp);
                if (eff_t >= 64u && C.num_key_value_heads <= 4) return std::min(16u, max_sp);
                if (eff_t >= 256u)   return std::min(16u, max_sp);
                return 1u;
            };
            uint32_t eff_s = (C.sliding_window > 0) ? std::min<uint32_t>((uint32_t)pos + 1u, (uint32_t)C.sliding_window) : ((uint32_t)pos + 1u);
            uint32_t eff_g = (uint32_t)pos + 1u;
            uint32_t ns_s = pick_splits(eff_s);
            uint32_t ns_g = pick_splits(eff_g);
            if (cached_dec_ns_slide != ns_s || cached_dec_ns_glob != ns_g) {
                record_cached_decode_cmd(ns_s, ns_g);
            }
            uint32_t* sd = (uint32_t*)b_step_dyn.mapped;
            sd[0] = (uint32_t)pos;
            sd[1] = (uint32_t)pos;
            sd[2] = (uint32_t)pos + 1u;
            sd[3] = 0u;

            auto ts0 = std::chrono::steady_clock::now();
            submit_and_wait_existing(cmd_decode);
            auto ts1 = std::chrono::steady_clock::now();
            if (kv_vault.active) kv_vault.hot_len = (uint32_t)pos + 1u;
            if (jit_capture_hidden) {
                const float* h_ptr = (const float*)b_rb.mapped;
                if ((int)jit_last_h_bf16.size() < H) jit_last_h_bf16.resize((size_t)H);
                for (int i = 0; i < H; ++i) jit_last_h_bf16[i] = orochi::ttt::f32_to_bf16_bits(h_ptr[i]);
                return 0;
            }
            if (jit_active()) {
                const float* h_base = (const float*)b_rb.mapped;
                if (pos == 0) jit_ttt.reset_live_kv();
                jit_ttt.forward_step_live(h_base, pos, jit_delta_h.data());
                if (skip_lm) return 0;
                for (int i = 0; i < H; ++i) jit_h_adapt[i] = h_base[i] + jit_delta_h[i];
                return cpu_lm_sample(jit_h_adapt.data(), nullptr);
            }
            int tok_out = cpu_lm_sample((const float*)b_rb.mapped, gpu_lm_active ? (const float*)b_lm_rb.mapped : nullptr);
            if (std::getenv("OROCHI_PROF_STEP")) {
                static int pc = 0; static double sg = 0, sl = 0;
                sg += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                sl += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts1).count();
                if (++pc % 32 == 0) { fprintf(stderr, "\n[STEP PROF /32] gpu=%.2fms | lm_cpu=%.2fms | tot=%.2fms (%.2f tok/s)\n", sg/32, sl/32, (sg+sl)/32, 32000.0/(sg+sl)); sg=sl=0; }
            }
            return tok_out;
        }

        // Zero-re-record Static Per-Layer Hybrid 3-Tier Fast Path (0 per-token Vulkan recording, fused add_io!)
        bool can_static_hyb = ((!skip_lm || jit_capture_hidden || jit_active()) && !all_gpu_batch_active && !all_s2_zero_tail && gpu_s2_active &&
                               !C.is_moe && !C.has_deltanet && !kv_vault.has_vault_pages() &&
                               !collect_heatmap && !in_spec_draft && !probe_prompt_hm &&
                               dense_cold_k > 0 && !std::getenv("OROCHI_NO_STATIC_HYB"));
        if (can_static_hyb) {
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                const auto& L = model.layers[li];
                if (!L.mlp_on_gpu || L.gpu_exp_slab != 3) {
                    can_static_hyb = false; break;
                }
            }
        }
        if (can_static_hyb) {
            if (kv_vault.active) kv_vault_flush_if_needed(1u);
            float* io = (float*)b_io.mapped;
            float* rb = (float*)b_rb.mapped;
            const uint16_t* erow = model.embed_bf16.data() + (size_t)tok_id * H;
            const float esc = C.embed_scale;
            for (int i = 0; i < H; ++i) io[i] = bf16_to_f32(erow[i]) * esc;
            if (C.embed_rms_norm) {
                double ss = 0.0;
                for (int i = 0; i < H; ++i) ss += (double)io[i] * (double)io[i];
                float inv = 1.0f / std::sqrt((float)(ss / (double)H) + C.rms_norm_eps);
                for (int i = 0; i < H; ++i) io[i] *= inv;
            }
            uint32_t max_sp = MAX_ATTN_SPLITS;
            if (const char* es = std::getenv("OROCHI_ATTN_SPLITS")) max_sp = (uint32_t)std::max(1, std::min((int)MAX_ATTN_SPLITS, std::atoi(es)));
            auto pick_splits = [&](uint32_t eff_t) -> uint32_t {
                if (eff_t >= 16384u) return std::min(128u, max_sp);
                if (eff_t >= 4096u)  return std::min(64u, max_sp);
                if (eff_t >= 1024u)  return std::min(32u, max_sp);
                if (eff_t >= 64u && C.num_key_value_heads <= 4) return std::min(16u, max_sp);
                if (eff_t >= 256u)   return std::min(16u, max_sp);
                return 1u;
            };
            uint32_t eff_s = (C.sliding_window > 0) ? std::min<uint32_t>((uint32_t)pos + 1u, (uint32_t)C.sliding_window) : ((uint32_t)pos + 1u);
            uint32_t eff_g = (uint32_t)pos + 1u;
            uint32_t ns_s = pick_splits(eff_s);
            uint32_t ns_g = pick_splits(eff_g);
            if (cached_hyb_ns_slide != ns_s || cached_hyb_ns_glob != ns_g) {
                record_cached_hybrid_cmds(ns_s, ns_g);
            }
            const uint32_t kv_wslot = kv_vault.active ? kv_vault.hot_len : (uint32_t)pos;
            const uint32_t kv_hlen  = kv_vault.active ? (kv_vault.hot_len + 1u) : ((uint32_t)pos + 1u);
            uint32_t* sd = (uint32_t*)b_step_dyn.mapped;
            sd[0] = (uint32_t)pos;
            sd[1] = kv_wslot;
            sd[2] = kv_hlen;
            sd[3] = 0u;

            for (int li = 0; li < C.num_hidden_layers; ++li) {
                auto tp0 = std::chrono::steady_clock::now();
                int k_tail = I - model.layers[li].gpu_hot_experts - gpu_s2_k[li];
                submit_and_wait_existing(cmd_attn_h[li]);
                auto tp1 = std::chrono::steady_clock::now();
                if (k_tail > 0) std::memcpy(cpu_x.data(), rb, (size_t)H * 4);
                auto tp2 = std::chrono::steady_clock::now();

                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd_mlp_h[li];
                ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
                ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));

                if (k_tail > 0) run_cpu_dense_s2_exact_1tok(li, cpu_x.data(), cpu_sub.data());
                auto tp3 = std::chrono::steady_clock::now();
                ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
                auto tp4 = std::chrono::steady_clock::now();
                if (k_tail > 0) std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                auto tp5 = std::chrono::steady_clock::now();
                if (profile_dense) {
                    prof_gate_ms  += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                    prof_rb_ms    += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                    prof_cpu_ms   += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
                    prof_wait_ms  += std::chrono::duration<double, std::milli>(tp4 - tp3).count();
                    prof_other_ms += std::chrono::duration<double, std::milli>(tp5 - tp4).count();
                }
            }
            auto tlm0 = std::chrono::steady_clock::now();
            submit_and_wait_existing(cmd_lm_h);
            auto tlm1 = std::chrono::steady_clock::now();
            if (kv_vault.active) kv_vault.hot_len = kv_hlen;
            if (jit_capture_hidden) {
                const float* h_ptr = (const float*)b_rb.mapped;
                if ((int)jit_last_h_bf16.size() < H) jit_last_h_bf16.resize((size_t)H);
                for (int i = 0; i < H; ++i) jit_last_h_bf16[i] = orochi::ttt::f32_to_bf16_bits(h_ptr[i]);
                return 0;
            }
            if (jit_active()) {
                const float* h_base = (const float*)b_rb.mapped;
                if (pos == 0) jit_ttt.reset_live_kv();
                jit_ttt.forward_step_live(h_base, pos, jit_delta_h.data());
                if (skip_lm) return 0;
                for (int i = 0; i < H; ++i) jit_h_adapt[i] = h_base[i] + jit_delta_h[i];
                return cpu_lm_sample(jit_h_adapt.data(), nullptr);
            }
            int tok_out = cpu_lm_sample((const float*)b_rb.mapped, gpu_lm_active ? (const float*)b_lm_rb.mapped : nullptr);
            auto tlm2 = std::chrono::steady_clock::now();
            if (profile_dense) {
                prof_other_ms += std::chrono::duration<double, std::milli>(tlm2 - tlm0).count();
                prof_toks++;
                if (prof_toks % 16 == 0) {
                    double n = (double)prof_toks;
                    printf("[OROCHI PROF avg/%d tok] gate+attn=%.1fms | rb_memcpy=%.2fms | cpu_cold=%.1fms | gpu_wait=%.1fms | lm+io=%.2fms | sum=%.1fms (%.2f tok/s)\n",
                           prof_toks, prof_gate_ms/n, prof_rb_ms/n, prof_cpu_ms/n, prof_wait_ms/n, prof_other_ms/n,
                           (prof_gate_ms+prof_rb_ms+prof_cpu_ms+prof_wait_ms+prof_other_ms)/n,
                           1000.0 * n / std::max(1e-3, prof_gate_ms+prof_rb_ms+prof_cpu_ms+prof_wait_ms+prof_other_ms));
                    fflush(stdout);
                }
            }
            if (std::getenv("OROCHI_PROF_STEP")) {
                static int pc = 0; static double sg = 0, sl = 0;
                sg += std::chrono::duration<double, std::milli>(tlm1 - tlm0).count();
                sl += std::chrono::duration<double, std::milli>(tlm2 - tlm1).count();
                if (++pc % 32 == 0) { fprintf(stderr, "\n[HYB LM PROF /32] lm_gpu=%.2fms | lm_cpu=%.2fms\n", sg/32, sl/32); sg=sl=0; }
            }
            return tok_out;
        }

        if (kv_vault.active) kv_vault_flush_if_needed(1u);
        const uint32_t kv_wslot = kv_vault.active ? kv_vault.hot_len : (uint32_t)pos;
        const uint32_t kv_hlen  = kv_vault.active ? (kv_vault.hot_len + 1u) : ((uint32_t)pos + 1u);
        const bool kv_do_refresh = kv_vault.has_vault_pages() &&
            (kv_vault.recalled_len == 0u || kv_vault.fresh_decode_tokens < kv_vault.fresh_refresh_toks ||
             (kv_vault.decode_ticks_since_recall % kv_vault.recall_stride) == 0u);
        uint32_t kv_step_rlen = kv_vault.has_vault_pages() ? kv_vault.recalled_len : 0u;

        float* io = (float*)b_io.mapped;
        const uint16_t* erow = model.embed_bf16.data() + (size_t)tok_id * H;
        const float esc = C.embed_scale;
        for (int i = 0; i < H; ++i) io[i] = bf16_to_f32(erow[i]) * esc;
        if (C.embed_rms_norm) {
            double ss = 0.0;
            for (int i = 0; i < H; ++i) ss += (double)io[i] * (double)io[i];
            float inv = 1.0f / std::sqrt((float)(ss / (double)H) + C.rms_norm_eps);
            for (int i = 0; i < H; ++i) io[i] *= inv;
        }

        begin_cmd();
        VkBufferCopy c_emb{0, 0, (VkDeviceSize)H * 4};
        vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &c_emb);
        barrier();

        struct GemvS4PC      { uint32_t q, s, xo, yo, M, K, add; float sc; };
        struct GemvS4TransPC { uint32_t q, s, K, H, add; float sc; };
        struct RmsPC         { uint32_t w, N; float eps; uint32_t opw; };
        struct VecPC         { uint32_t mode, N; float sc; uint32_t pad; };
        struct AttnPC {
            uint32_t ph, kv_base, pos, max_slots, nq, nkv, D, rd, flags, qn, kn, qb, kb, vb;
            float eps, theta, asc;
            uint32_t n_splits, win_len, write_slot, hot_len, recall_base, recall_len;
        };

        auto emit_s4 = [&](const VkPipe* sl, const S4Matrix& m) {
            GemvS4PC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2), 0, 0, (uint32_t)m.M, (uint32_t)m.K, 0, 1.0f};
            dispatch(sl[m.slab_id & 3], &pc, sizeof(pc), ((uint32_t)m.M + 7u) / 8u);
        };

        uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
        const float post_eps = (C.post_norm_eps > 0.0f) ? C.post_norm_eps : C.rms_norm_eps;
        uint32_t act_mode = C.use_gelu ? 4u : 0u;
        uint32_t lin_c = (uint32_t)(C.lin_nk * C.lin_kd * 2 + C.lin_nv * C.lin_vd);

        for (int li = 0; li < C.num_hidden_layers; ++li) {
            const auto& L = model.layers[li];

            RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
            dispatch(p_rmsnorm, &r1, sizeof(r1), 1);
            barrier_compute();

            if (L.is_lin) {
                emit_s4(p_sl_qkv, L.wqkv);
                emit_s4(p_sl_z,   L.wz);
                barrier_compute();
                struct ConvPC { uint32_t w, st, C; } cpc{
                    L.conv1d_off, (uint32_t)(L.lin_idx * lin_c * C.lin_conv), lin_c
                };
                dispatch(p_conv1d, &cpc, sizeof(cpc), (lin_c + 255u) / 256u);
                barrier_compute();
                struct DnPC { uint32_t li, nk, nv, H, al, dt, nw, ia, ib; float eps, qsc; } dpc{
                    (uint32_t)L.lin_idx, (uint32_t)C.lin_nk | (C.deltanet_tiled_v ? 0x80000000u : 0u), (uint32_t)C.lin_nv, (uint32_t)H,
                    L.alog_off, L.dt_bias_off, L.lin_norm_off, L.in_a_off, L.in_b_off,
                    C.rms_norm_eps, 1.0f / std::sqrt((float)C.lin_kd)
                };
                dispatch(p_deltanet, &dpc, sizeof(dpc), (uint32_t)C.lin_nv);
                barrier_compute();
                emit_s4(p_sl_o, L.wout);
            } else {
                uint32_t a3_g256 = attn_qo_s3_g256 ? 2u : 0u;
                if (attn_qo_s3) {
                    emit_s4(p_sl_k, L.wk);
                    if (!L.k_eq_v) emit_s4(p_sl_v, L.wv);
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwx{(uint32_t)H, 0u, 0u, 0u};
                    dispatch(use_q8_dp4a ? p_fwht128_q8_xn : p_fwht128_xn, &fwx, sizeof(fwx), ((uint32_t)H + 127u) / 128u);
                    barrier_compute();
                    const auto& mq = gpu_s3_wq[li];
                    GemvS4PC pq3{(uint32_t)(mq.off_q >> 4), (uint32_t)(mq.off_sz >> 2), 0u, 0u, (uint32_t)mq.M, (uint32_t)mq.K, a3_g256, 1.0f};
                    dispatch(p_s3_q, &pq3, sizeof(pq3), use_q8_dp4a ? (((uint32_t)mq.M + 7u) / 8u) : (((uint32_t)mq.M + 15u) / 16u));
                } else {
                    emit_s4(p_sl_q, L.wq);
                    emit_s4(p_sl_k, L.wk);
                    if (!L.k_eq_v) emit_s4(p_sl_v, L.wv);
                }
                barrier_compute();
                uint32_t lhd  = (uint32_t)(L.head_dim > 0 ? L.head_dim : C.head_dim);
                uint32_t lnkv = (uint32_t)(L.n_kv > 0 ? L.n_kv : C.num_key_value_heads);
                uint32_t lrd  = (uint32_t)C.layer_rot_dim(li);
                float l_theta = C.layer_rope_theta(li);
                float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
                uint32_t win_len = (L.is_sliding && C.sliding_window > 0) ? (uint32_t)C.sliding_window : 0u;
                const bool step_wave32 = (min_subgroup_size >= 32u) || (has_subgroup_size_control && min_subgroup_size <= 32u && 32u <= max_subgroup_size);
                bool do_attn_q8 = attn_qo_s3 && !kv_int8 && use_q8_dp4a && !s2_use_full_fwht && step_wave32 &&
                                  (lhd >= 128u) && ((lhd & 127u) == 0u) &&
                                  ((uint32_t)gpu_s3_wo[li].K == (uint32_t)C.num_attention_heads * lhd);
                uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                               | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                               | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                               | (C.layer_rope_prop(li) ? 64u : 0u)
                               | (do_attn_q8 ? 128u : 0u) | (kv_int8 ? 256u : 0u);
                uint32_t max_sp = MAX_ATTN_SPLITS;
                if (const char* es = std::getenv("OROCHI_ATTN_SPLITS")) max_sp = (uint32_t)std::max(1, std::min((int)MAX_ATTN_SPLITS, std::atoi(es)));
                uint32_t eff_t = (win_len > 0u) ? std::min<uint32_t>((uint32_t)pos + 1u, win_len) : ((uint32_t)pos + 1u);
                uint32_t n_splits = (eff_t >= 4096u) ? std::min(64u, max_sp)
                                  : ((eff_t >= 512u) ? std::min(32u, max_sp)
                                  : ((eff_t >= 64u)  ? std::min(16u, max_sp) : 1u));
                uint32_t G = (uint32_t)C.num_attention_heads / std::max(1u, lnkv);
                uint32_t g_chunks = (lhd == 128u && !kv_int8) ? ((G + 15u) >> 4u) : ((G + 7u) >> 3u);
                AttnPC apc{0, kv_layer_base_u32[li], (uint32_t)pos, kv_layer_max_slots[li],
                           (uint32_t)C.num_attention_heads, lnkv,
                           lhd, lrd, flags,
                           L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                           C.rms_norm_eps, l_theta, l_asc, n_splits, win_len,
                           kv_wslot, kv_hlen, kv_vault.hot_limit, 0u};
                dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads + lnkv);
                if (win_len == 0u && kv_vault.has_vault_pages() && kv_vault.layer_to_vault[li] >= 0) {
                    uint32_t rlen = kv_vault_recall_for_layer(li, (uint32_t)C.num_attention_heads, lhd, kv_do_refresh);
                    apc.recall_len = rlen;
                    kv_step_rlen = rlen;
                    uint32_t tot_t = apc.hot_len + rlen;
                    n_splits = (tot_t >= 16384u) ? std::min(64u, max_sp)
                             : ((tot_t >= 4096u) ? std::min(32u, max_sp)
                             : ((tot_t >= 256u)  ? std::min(16u, max_sp) : 1u));
                    apc.n_splits = n_splits;
                } else {
                    barrier_compute();
                }
                apc.ph = 1;
                dispatch2d(p_attn, &apc, sizeof(apc), lnkv * g_chunks, n_splits);
                if (n_splits > 1u) {
                    barrier_compute();
                    apc.ph = 2;
                    dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads);
                }
                barrier_compute();
                if (attn_qo_s3) {
                    const auto& mo = gpu_s3_wo[li];
                    if (!do_attn_q8) {
                        struct FwhtPC { uint32_t N, H, s_off, mode; } fwo{(uint32_t)mo.K, 0u, 0u, 0u};
                        dispatch(use_q8_dp4a ? p_fwht128_q8_aout : p_fwht128_aout, &fwo, sizeof(fwo), ((uint32_t)mo.K + 127u) / 128u);
                        barrier_compute();
                    }
                    GemvS4PC po3{(uint32_t)(mo.off_q >> 4), (uint32_t)(mo.off_sz >> 2), 0u, 0u, (uint32_t)mo.M, (uint32_t)mo.K, a3_g256, 1.0f};
                    dispatch(p_s3_o, &po3, sizeof(po3), use_q8_dp4a ? (((uint32_t)mo.M + 7u) / 8u) : (((uint32_t)mo.M + 15u) / 16u));
                } else {
                    emit_s4(p_sl_o, L.wo);
                }
            }
            barrier_compute();
            if (lora_active()) {
                emit_lora_decode_1tok(p_lg1_a_aout, p_lg1_b_sub, lora_off_Ao(li), lora_off_Bo(li), (uint32_t)H, (uint32_t)L.wo.K);
            }
            VecPC va{1, (uint32_t)H, 1.0f, 0};
            if (L.has_post_norms) {
                RmsPC rpa{L.post_ln_off, (uint32_t)H, post_eps, opw};
                dispatch(p_rmsnorm_sub, &rpa, sizeof(rpa), 1);
                barrier_compute();
                dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                barrier_compute();
                RmsPC r2{L.pre_ff_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm, &r2, sizeof(r2), 1);
                barrier();
            } else {
                RmsPC r2{L.post_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_add_rmsnorm, &r2, sizeof(r2), 1);
                barrier();
            }

            if (C.is_moe && !L.is_dense_layer) {
                // Overlapped Dual-Brain MoE (GPU Router -> CPU-Cached b_rb + GPU Shared/Hot Experts || AVX2 Cold Experts — 100% 4-bit S4!)
                struct RouterPC { uint32_t ro, so, H, ne; } rpc{L.router_off, L.sh_gate_off, (uint32_t)H, (uint32_t)C.num_experts};
                dispatch(p_router, &rpc, sizeof(rpc), ((uint32_t)C.num_experts + 4u) / 4u);
                VkBufferCopy c_xn{0, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_xn);
                if (L.has_shared_expert) {
                    emit_s4(p_sl_g, L.wgate);
                    emit_s4(p_sl_u, L.wup);
                    barrier();
                    VecPC vsw{act_mode, (uint32_t)C.shared_expert_intermediate_size, 1.0f, 0};
                    dispatch(p_swiglu, &vsw, sizeof(vsw), ((uint32_t)C.shared_expert_intermediate_size + 255u) / 256u);
                    barrier();
                    emit_s4(p_sl_d, L.wdown);
                }
                submit_and_wait();

                // Router Top-K on CPU (<0.02 ms! Supports both Softmax and DeepSeek/GLM-4.5 Sigmoid+Bias routing!)
                const float* rb_moe = (const float*)b_rb.mapped;
                const float* rlog = rb_moe + H;
                float sh_scale = L.has_shared_gate ? (1.0f / (1.0f + std::exp(-rlog[C.num_experts]))) : 1.0f;
                int NE = C.num_experts, TK = C.num_experts_per_tok, MI = C.moe_intermediate_size;
                std::vector<std::pair<float, int>> sc_e(NE);
                std::vector<float> sig_raw;
                if (C.use_sigmoid_router) {
                    sig_raw.resize(NE);
                    const float* rbias = L.has_router_bias ? (model.misc_f32.data() + L.router_bias_off) : nullptr;
                    for (int e = 0; e < NE; ++e) {
                        float s = 1.0f / (1.0f + std::exp(-rlog[e]));
                        sig_raw[e] = s;
                        sc_e[e] = {s + (rbias ? rbias[e] : 0.0f), e};
                    }
                } else {
                    float mx = -1e30f;
                    for (int e = 0; e < NE; ++e) if (rlog[e] > mx) mx = rlog[e];
                    for (int e = 0; e < NE; ++e) sc_e[e] = {std::exp(rlog[e] - mx), e};
                }
                std::partial_sort(sc_e.begin(), sc_e.begin() + TK, sc_e.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                double top_sum = 0.0;
                for (int k = 0; k < TK; ++k) {
                    int e = sc_e[k].second;
                    top_sum += C.use_sigmoid_router ? (double)sig_raw[e] : (double)sc_e[k].first;
                }
                std::vector<std::pair<int, float>> gpu_hits, cpu_misses;
                for (int k = 0; k < TK; ++k) {
                    int e = sc_e[k].second;
                    float raw_w = C.use_sigmoid_router ? sig_raw[e] : sc_e[k].first;
                    float wt = (C.norm_topk_prob ? (float)((double)raw_w / std::max(1e-12, top_sum)) : raw_w) * C.routed_scaling_factor;
                    exp_hits[li][e]++;
                    int sl = exp_slot[li][e];
                    if (sl >= 0) { gpu_hits.push_back({sl, wt}); moe_gpu_hits_total++; }
                    else         { cpu_misses.push_back({-sl - 1, wt}); moe_cpu_misses_total++; }
                }
                std::memcpy(cpu_x.data(), rb_moe, (size_t)H * 4);

                // Submit GPU hot experts + shared expert WITHOUT blocking so CPU cold experts overlap 100%!
                begin_cmd();
                if (!gpu_hits.empty()) {
                    const VkPipe& peg = p_sl_eg[L.gpu_exp_slab & 3];
                    const VkPipe& peu = p_sl_eu[L.gpu_exp_slab & 3];
                    const VkPipe& ped = p_sl_ed[L.gpu_exp_slab & 3];
                    for (size_t k = 0; k < gpu_hits.size(); ++k) {
                        uint64_t eb = L.gpu_exp_off + (uint64_t)gpu_hits[k].first * model.exp_one_bytes;
                        GemvS4PC pg{(uint32_t)((eb + model.exp_off_gq) >> 4), (uint32_t)((eb + model.exp_off_gs) >> 2), 0, (uint32_t)(k * MI), (uint32_t)MI, (uint32_t)H, 0, 1.0f};
                        GemvS4PC pu{(uint32_t)((eb + model.exp_off_uq) >> 4), (uint32_t)((eb + model.exp_off_us) >> 2), 0, (uint32_t)(k * MI), (uint32_t)MI, (uint32_t)H, 0, 1.0f};
                        dispatch(peg, &pg, sizeof(pg), ((uint32_t)MI + 7u) / 8u);
                        dispatch(peu, &pu, sizeof(pu), ((uint32_t)MI + 7u) / 8u);
                    }
                    barrier();
                    VecPC ves{0, (uint32_t)(gpu_hits.size() * MI), 1.0f, 0};
                    dispatch(p_eswiglu, &ves, sizeof(ves), ((uint32_t)(gpu_hits.size() * MI) + 255u) / 256u);
                    barrier();
                    for (size_t k = 0; k < gpu_hits.size(); ++k) {
                        uint64_t eb = L.gpu_exp_off + (uint64_t)gpu_hits[k].first * model.exp_one_bytes;
                        GemvS4PC pd{(uint32_t)((eb + model.exp_off_dq) >> 4), (uint32_t)((eb + model.exp_off_ds) >> 2), (uint32_t)((k * MI) >> 2), (uint32_t)(k * H), (uint32_t)H, (uint32_t)MI, 0, gpu_hits[k].second};
                        dispatch(ped, &pd, sizeof(pd), ((uint32_t)H + 7u) / 8u);
                    }
                    barrier();
                    VecPC ver{3, (uint32_t)H, 1.0f, (uint32_t)gpu_hits.size()};
                    dispatch(p_ered, &ver, sizeof(ver), ((uint32_t)H + 255u) / 256u);
                    barrier();
                }
                if (L.has_shared_expert) {
                    VecPC vsh{1, (uint32_t)H, sh_scale, 0};
                    dispatch(p_add_sub, &vsh, sizeof(vsh), ((uint32_t)H + 255u) / 256u);
                }
                ORO_VK_CHECK(vkEndCommandBuffer(cmd));
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));

                // Run cold experts in parallel on AVX2 while GPU executes!
                if (!cpu_misses.empty()) run_cpu_moe_experts(L, cpu_x.data(), cpu_misses, cpu_sub.data());
                ORO_VK_CHECK(vkQueueWaitIdle(queue));

                begin_cmd();
                if (!cpu_misses.empty()) {
                    std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                    dispatch(p_add_io, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    barrier();
                }
            } else if (L.mlp_on_gpu && L.gpu_exp_slab == 3) {
                if (in_spec_draft && !probe_prompt_hm && !draft_skip_mlp_mask.empty() && draft_skip_mlp_mask[li]) {
                    continue; // Draft-only low-delta MLP skip (verify_batch ALWAYS evaluates 100% of all layers!)
                }
                uint32_t kh = (uint32_t)L.gpu_hot_experts;
                int base_k_chk = probe_prompt_hm ? I : ((skip_lm && dense_prefill_k >= 0) ? dense_prefill_k : dense_cold_k);
                bool gpu_only_layer = (base_k_chk == 0) ||
                    (in_spec_draft && !probe_prompt_hm && !draft_cold_mask.empty() && !draft_cold_mask[li]);
                if (gpu_only_layer) {
                    // ZERO-STALL GPU-ONLY FAST DRAFT LAYER: 0 SimHash, 0 CPU sync, chains directly in same Vulkan cmdbuf!
                    emit_s4(p_sl_g, L.wgate);
                    emit_s4(p_sl_u, L.wup);
                    barrier();
                    VecPC vsw{act_mode, kh, 1.0f, 0};
                    dispatch(p_swiglu, &vsw, sizeof(vsw), (kh + 255u) / 256u);
                    barrier();
                    float gsc = 1.0f;
                    if (const char* gs_env = std::getenv("OROCHI_GPU_DRAFT_SCALE")) gsc = (float)std::atof(gs_env);
                    if (gsc != 1.0f) {
                        GemvS4PC dpc{(uint32_t)(L.wdown.off_q >> 4), (uint32_t)(L.wdown.off_s >> 2), 0u, 0u, (uint32_t)L.wdown.M, (uint32_t)L.wdown.K, 0u, gsc};
                        dispatch(p_sl_d[L.wdown.slab_id & 3], &dpc, sizeof(dpc), ((uint32_t)L.wdown.M + 7u) / 8u);
                    } else {
                        emit_s4(p_sl_d, L.wdown);
                    }
                    barrier();
                    if (L.has_post_norms) {
                        RmsPC rpf{L.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                        dispatch(p_rmsnorm_sub, &rpf, sizeof(rpf), 1);
                        barrier();
                        dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    } else {
                        dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    }
                    if (L.layer_scalar != 1.0f) {
                        barrier();
                        VecPC vls{5u, (uint32_t)H, L.layer_scalar, 0u};
                        dispatch(p_scale_x, &vls, sizeof(vls), ((uint32_t)H + 255u) / 256u);
                    }
                    barrier();
                    continue;
                }
                // 3-Tier GPU-First Path: GPU 4-bit Hot + GPU 2-bit OLS Warm/Cold || CPU 2-bit OLS Tail (100% ALL NEURONS!)
                if (gpu_s2_active || (use_cold_s2 && s2_cand_k == 0 && !in_spec_draft && !probe_prompt_hm && runtime_has_avx512vnni() && !cold_s2_g.empty() && !cold_s2_ud.empty())) {
                    auto tp0 = std::chrono::steady_clock::now();
                    int k_tail = I - L.gpu_hot_experts - (gpu_s2_active ? gpu_s2_k[li] : 0);
                    float* rb = (float*)b_rb.mapped;
                    if (k_tail > 0) {
                        VkBufferCopy c_xn{0, 0, (VkDeviceSize)H * 4};
                        vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_xn);
                        submit_and_wait();
                    }
                    auto tp1 = std::chrono::steady_clock::now();
                    if (k_tail > 0) std::memcpy(cpu_x.data(), rb, (size_t)H * 4);
                    auto tp2 = std::chrono::steady_clock::now();

                    if (k_tail > 0) begin_cmd();
                    // Tier 1 + Tier 2 Overlapped GPU-First MLP (works cleanly with KV-Vault on 8 GB GPUs!)
                    uint32_t kh2 = (gpu_s2_active && li < (int)gpu_s2_k.size()) ? (uint32_t)gpu_s2_k[li] : 0u;
                    if (kh > 0u) {
                        if (L.wgate.slab_id == L.wup.slab_id && L.wgate.M == L.wup.M && L.wgate.K == L.wup.K) {
                            struct GemvGuPC { uint32_t gq, gs, uq, us, M, K, act; float sc; };
                            GemvGuPC gupc{(uint32_t)(L.wgate.off_q >> 4), (uint32_t)(L.wgate.off_s >> 2),
                                          (uint32_t)(L.wup.off_q >> 4),   (uint32_t)(L.wup.off_s >> 2),
                                          (uint32_t)L.wgate.M, (uint32_t)L.wgate.K, act_mode, 1.0f};
                            dispatch(p_sl_gu[L.wgate.slab_id & 3], &gupc, sizeof(gupc), ((uint32_t)L.wgate.M + 3u) / 4u);
                        } else {
                            emit_s4(p_sl_g, L.wgate);
                            emit_s4(p_sl_u, L.wup);
                            barrier_compute();
                            VecPC vsw{act_mode, kh, 1.0f, 0};
                            dispatch(p_swiglu, &vsw, sizeof(vsw), (kh + 255u) / 256u);
                        }
                    }
                    if (kh2 > 0u && (s2_use_fwht || use_q8_dp4a)) {
                        struct FwhtPC { uint32_t N, H, s_off, mode; };
                        FwhtPC fwx{(uint32_t)H, (s2_fold_alpha > 0.0f) ? (uint32_t)H : 0u, (uint32_t)(li * H), s2_use_fwht ? 0u : 1u};
                        dispatch(use_q8_dp4a ? p_fwht128_q8_xn : p_fwht128_xn, &fwx, sizeof(fwx), ((uint32_t)H + 127u) / 128u);
                        if (s2_use_full_fwht && !use_q8_dp4a) {
                            barrier_compute();
                            uint32_t nb = (uint32_t)(H >> 7);
                            FwhtPC fwc{(uint32_t)H, (uint32_t)fwht_full_p((int)nb), nb, 1u};
                            dispatch(p_fwht128_xn, &fwc, sizeof(fwc), 1u);
                        }
                    }
                    barrier_compute();
                    bool fused_d_addx = false;
                    if (kh > 0u) emit_s4(p_sl_d, L.wdown);
                    if (kh2 > 0u) {
                        const auto& mg = gpu_s2_gate[li];
                        const auto& mu = gpu_s2_up[li];
                        const auto& md = gpu_s2_down[li];
                        uint32_t g256_f = s2_use_g256 ? 2u : 0u;
                        uint32_t s3_g256_f = gpu_s3_use_g256 ? 2u : 0u;
                        fused_d_addx = (!L.has_post_norms && kh == 0u && p_s2_d_x[md.slab_id].pipe != VK_NULL_HANDLE);
                        uint32_t d_add  = (kh > 0u || fused_d_addx) ? 1u : 0u;
                        GemvS4PC pd2{(uint32_t)(md.off_q >> 4), (uint32_t)(md.off_sz >> 2), 0u, 0u, (uint32_t)md.M, (uint32_t)md.K, d_add | (gpu_s2_use_s3_d ? s3_g256_f : g256_f), 1.0f};
                        bool can_fused_gu = ((!gpu_s2_use_s3_gu) || (gpu_s2_use_s3_g && gpu_s2_use_s3_u && use_q8_dp4a)) &&
                                            mg.slab_id == mu.slab_id && (s2_use_fwht || use_q8_dp4a) && p_s2_gu[mg.slab_id].pipe != VK_NULL_HANDLE;
                        if (can_fused_gu) {
                            struct GemvS2GuPC { uint32_t gq, gs, uq, us, M, K, flags; float sc; };
                            uint32_t gu_g256 = ((!gpu_s2_use_s3_gu && s2_use_g256) || (gpu_s2_use_s3_g && gpu_s2_use_s3_u && gpu_s3_use_g256)) ? 8u : 0u;
                            GemvS2GuPC gu2{(uint32_t)(mg.off_q >> 4), (uint32_t)(mg.off_sz >> 2),
                                           (uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_sz >> 2),
                                           (uint32_t)mg.M, (uint32_t)mg.K, act_mode | gu_g256, 1.0f};
                            uint32_t wg_gu = use_q8_dp4a ? ((gpu_s2_use_s3_g && gpu_s2_use_s3_u) ? (((uint32_t)mg.M + 15u) / 16u) : (((uint32_t)mg.M + 3u) / 4u)) : (((uint32_t)mg.M + 7u) / 8u);
                        dispatch(p_s2_gu[mg.slab_id], &gu2, sizeof(gu2), wg_gu);
                            barrier_compute();
                            struct FwhtPC { uint32_t N, H, s_off, mode; } fwh{kh2, 0u, 0u, s2_use_fwht ? 0u : 1u};
                            dispatch(use_q8_dp4a ? p_fwht128_q8_g2h : p_fwht128_g2h, &fwh, sizeof(fwh), (kh2 + 127u) / 128u);
                        } else {
                            GemvS4PC pg2{(uint32_t)(mg.off_q >> 4), (uint32_t)(mg.off_sz >> 2), 0u, 0u, (uint32_t)mg.M, (uint32_t)mg.K, gpu_s2_use_s3_g ? s3_g256_f : g256_f, 1.0f};
                            GemvS4PC pu2{(uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_sz >> 2), 0u, 0u, (uint32_t)mu.M, (uint32_t)mu.K, gpu_s2_use_s3_u ? s3_g256_f : g256_f, 1.0f};
                            uint32_t wg_g = use_q8_dp4a ? (((uint32_t)mg.M + 7u) / 8u) : (((uint32_t)mg.M + 15u) / 16u);
                            uint32_t wg_u = use_q8_dp4a ? (((uint32_t)mu.M + 7u) / 8u) : (((uint32_t)mu.M + 15u) / 16u);
                            dispatch(p_s2_g[mg.slab_id], &pg2, sizeof(pg2), wg_g);
                            dispatch(p_s2_u[mu.slab_id], &pu2, sizeof(pu2), wg_u);
                            barrier_compute();
                            if (use_q8_dp4a) {
                                VecPC vsw2{act_mode, kh2, 1.0f, 0};
                                dispatch(p_swiglu, &vsw2, sizeof(vsw2), (kh2 + 255u) / 256u);
                                barrier_compute();
                                struct FwhtPC { uint32_t N, H, s_off, mode; } fwh{kh2, 0u, 0u, s2_use_fwht ? 0u : 1u};
                                dispatch(p_fwht128_q8_h, &fwh, sizeof(fwh), (kh2 + 127u) / 128u);
                            } else if (s2_use_fwht) {
                                struct SwFPC { uint32_t N, act, p0, p1; } sfp{kh2, act_mode, 0u, 0u};
                                dispatch(p_swiglu_fwht128, &sfp, sizeof(sfp), (kh2 + 127u) / 128u);
                            } else {
                                VecPC vsw2{act_mode, kh2, 1.0f, 0};
                                dispatch(p_swiglu, &vsw2, sizeof(vsw2), (kh2 + 255u) / 256u);
                            }
                        }
                        barrier_compute();
                        dispatch(fused_d_addx ? p_s2_d_x[md.slab_id] : p_s2_d[md.slab_id], &pd2, sizeof(pd2), use_q8_dp4a ? (((uint32_t)md.M + 7u) / 8u) : (((uint32_t)md.M + 15u) / 16u));
                    }
                    barrier_compute();
                    if (!L.has_post_norms) {
                        if (!fused_d_addx) dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                        if (k_tail <= 0) { if (!fused_d_addx) barrier(); continue; }
                    } else if (k_tail <= 0) {
                        RmsPC rpf{L.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                        dispatch(p_rmsnorm_sub, &rpf, sizeof(rpf), 1);
                        barrier();
                        dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                        if (L.layer_scalar != 1.0f) {
                            barrier();
                            VecPC vls{5u, (uint32_t)H, L.layer_scalar, 0u};
                            dispatch(p_scale_x, &vls, sizeof(vls), ((uint32_t)H + 255u) / 256u);
                        }
                        barrier();
                        continue;
                    }

                    ORO_VK_CHECK(vkEndCommandBuffer(cmd));
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                    ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
                    ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));

                    run_cpu_dense_s2_exact_1tok(li, cpu_x.data(), cpu_sub.data());
                    auto tp3 = std::chrono::steady_clock::now();
                    ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
                    auto tp4 = std::chrono::steady_clock::now();

                    begin_cmd();
                    std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                    VecPC vc{1, (uint32_t)H, cold_scale, 0};
                    if (L.has_post_norms) {
                        dispatch(p_add_io_sub, &vc, sizeof(vc), ((uint32_t)H + 255u) / 256u);
                        barrier();
                        RmsPC rpf{L.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                        dispatch(p_rmsnorm_sub, &rpf, sizeof(rpf), 1);
                        barrier();
                        dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                        if (L.layer_scalar != 1.0f) {
                            barrier();
                            VecPC vls{5u, (uint32_t)H, L.layer_scalar, 0u};
                            dispatch(p_scale_x, &vls, sizeof(vls), ((uint32_t)H + 255u) / 256u);
                        }
                    } else {
                        dispatch(p_add_io, &vc, sizeof(vc), ((uint32_t)H + 255u) / 256u);
                    }
                    barrier();
                    auto tp5 = std::chrono::steady_clock::now();
                    if (profile_dense) {
                        prof_gate_ms  += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                        prof_rb_ms    += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                        prof_cpu_ms   += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
                        prof_wait_ms  += std::chrono::duration<double, std::milli>(tp4 - tp3).count();
                        prof_other_ms += std::chrono::duration<double, std::milli>(tp5 - tp4).count();
                    }
                    continue;
                }
                // Zero-Idle Dual-Brain + Full-5120 1-bit SimHash GPU Router
                auto tp0 = std::chrono::steady_clock::now();
                uint32_t kc = (uint32_t)(I - L.gpu_hot_experts); (void)kc;
                float* rb = (float*)b_rb.mapped;
                // Run GPU 1-bit SimHash full-5120 router inside attention cmdbuf (~15us/layer!), readback x_attn + g_hat!
                struct SimHashPC { uint32_t base_u4, kc, n_u4, pad; };
                uint32_t n_u4 = (uint32_t)(H >> 7);
                uint32_t sp = (uint32_t)simhash_pool_l[li];
                SimHashPC shpc{simhash_off_u4[li], sp, n_u4, 0u};
                dispatch(p_simhash, &shpc, sizeof(shpc), (sp + 15u) / 16u);
                barrier();
                VkBufferCopy c_xn{0, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_xn);
                VkBufferCopy c_gh{0, (VkDeviceSize)H * 4, (VkDeviceSize)sp * 4};
                vkCmdCopyBuffer(cmd, b_gate.buf, b_rb.buf, 1, &c_gh);
                submit_and_wait();
                auto tp1 = std::chrono::steady_clock::now();

                std::memcpy(cpu_x.data(), rb, (size_t)H * 4);
                std::memcpy(cpu_cold_g.data(), rb + H, (size_t)sp * 4);
                auto tp2 = std::chrono::steady_clock::now();

                // Submit GPU 7,680 FULL (W_gate + W_up + SwiGLU + W_down_T + add_sub) asynchronously!
                begin_cmd();
                emit_s4(p_sl_g, L.wgate);
                emit_s4(p_sl_u, L.wup);
                barrier();
                VecPC vsw{act_mode, kh, 1.0f, 0};
                dispatch(p_swiglu, &vsw, sizeof(vsw), (kh + 255u) / 256u);
                barrier();
                emit_s4(p_sl_d, L.wdown);
                barrier();
                if (!L.has_post_norms) {
                    dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                }
                ORO_VK_CHECK(vkEndCommandBuffer(cmd));
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
                ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));

                int base_k = probe_prompt_hm ? I : ((skip_lm && dense_prefill_k >= 0) ? dense_prefill_k : dense_cold_k);
                int eff_k = probe_prompt_hm ? simhash_pool_l[li] : ((!layer_kcold_w.empty()) ? (int)std::lrintf((float)base_k * layer_kcold_w[li]) : base_k);
                eff_k = std::min(eff_k, simhash_pool_l[li]);
                run_cpu_dense_dual(li, L, cpu_x.data(), cpu_cold_g.data(), simhash_pool_l[li], eff_k, cpu_sub.data());
                auto tp3 = std::chrono::steady_clock::now();
                ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
                auto tp4 = std::chrono::steady_clock::now();

                begin_cmd();
                if (probe_prompt_hm) {
                    VkBufferCopy c_ph{0, 0, (VkDeviceSize)kh * 4};
                    vkCmdCopyBuffer(cmd, b_h.buf, b_rb.buf, 1, &c_ph);
                    submit_and_wait();
                    const float* hh = (const float*)b_rb.mapped;
                    const float* hd = hot_drms[li].data();
                    float* phl = prompt_hm[li].data();
                    for (uint32_t r = 0; r < kh; ++r) phl[r] += std::fabs(hh[r]) * hd[r];
                    begin_cmd();
                }
                if (L.has_post_norms) {
                    if (eff_k > 0) {
                        std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                        VecPC vc{1, (uint32_t)H, cold_scale, 0};
                        dispatch(p_add_io_sub, &vc, sizeof(vc), ((uint32_t)H + 255u) / 256u);
                        barrier();
                    }
                    RmsPC rpf{L.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                    dispatch(p_rmsnorm_sub, &rpf, sizeof(rpf), 1);
                    barrier();
                    dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    if (L.layer_scalar != 1.0f) {
                        barrier();
                        VecPC vls{5u, (uint32_t)H, L.layer_scalar, 0u};
                        dispatch(p_scale_x, &vls, sizeof(vls), ((uint32_t)H + 255u) / 256u);
                    }
                    barrier();
                } else if (eff_k > 0) {
                    std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                    VecPC vc{1, (uint32_t)H, cold_scale, 0};
                    dispatch(p_add_io, &vc, sizeof(vc), ((uint32_t)H + 255u) / 256u);
                    barrier();
                }
                auto tp5 = std::chrono::steady_clock::now();
                if (profile_dense) {
                    prof_gate_ms  += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                    prof_rb_ms    += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                    prof_cpu_ms   += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
                    prof_wait_ms  += std::chrono::duration<double, std::milli>(tp4 - tp3).count();
                    prof_other_ms += std::chrono::duration<double, std::milli>(tp5 - tp4).count();
                }
            } else if (L.mlp_on_gpu && L.gpu_exp_slab == 2) {
                // GPU-Gated Split-Neuron Dual-Brain (with HOST_CACHED b_rb readback!):
                auto tp0 = std::chrono::steady_clock::now();
                uint32_t kh = (uint32_t)L.gpu_hot_experts;
                uint32_t kc = (uint32_t)(I - L.gpu_hot_experts); (void)kc;
                float* rb = (float*)b_rb.mapped;
                emit_s4(p_sl_g, L.wgate);
                barrier();
                VkBufferCopy c_xn{0, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_xn);
                VkBufferCopy c_cg{(VkDeviceSize)kh * 4, (VkDeviceSize)H * 4, (VkDeviceSize)kc * 4};
                vkCmdCopyBuffer(cmd, b_gate.buf, b_rb.buf, 1, &c_cg);
                submit_and_wait();
                auto tp1 = std::chrono::steady_clock::now();

                std::memcpy(cpu_x.data(), rb, (size_t)H * 4);
                std::memcpy(cpu_cold_g.data(), rb + H, (size_t)kc * 4);
                auto tp2 = std::chrono::steady_clock::now();

                // 2) Submit GPU HOT neurons (K_HOT) asynchronously, while CPU executes top-K active COLD neurons in parallel!
                begin_cmd();
                emit_s4(p_sl_u, L.wup);
                barrier();
                VecPC vsw{0, kh, 1.0f, 0};
                dispatch(p_swiglu, &vsw, sizeof(vsw), (kh + 255u) / 256u);
                barrier();
                if (collect_heatmap) {
                    VkBufferCopy c_hh{0, (VkDeviceSize)(H + kc) * 4, (VkDeviceSize)kh * 4};
                    vkCmdCopyBuffer(cmd, b_h.buf, b_rb.buf, 1, &c_hh);
                }
                GemvS4TransPC dtpc{(uint32_t)(L.wdown.off_q >> 4), (uint32_t)(L.wdown.off_s >> 2), kh, (uint32_t)H, 0, 1.0f};
                dispatch(p_sl_dt[L.wdown.slab_id & 3], &dtpc, sizeof(dtpc), ((uint32_t)H + 127u) / 128u);
                barrier();
                dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                ORO_VK_CHECK(vkEndCommandBuffer(cmd));
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));

                // CPU runs dynamic active cold neurons IN PARALLEL with GPU!
                int eff_k = (skip_lm && dense_prefill_k >= 0) ? dense_prefill_k : dense_cold_k;
                run_cpu_dense_cold(li, L, cpu_x.data(), cpu_cold_g.data(), (int)kc, eff_k, cpu_sub.data());
                auto tp3 = std::chrono::steady_clock::now();
                ORO_VK_CHECK(vkQueueWaitIdle(queue));
                auto tp4 = std::chrono::steady_clock::now();

                if (collect_heatmap && dense_cold_k >= (int)kc) {
                    // Exact ALL-17408 SwiGLU activation vector: [0..kh-1] from GPU b_h, [kh..I-1] from CPU cpu_act_h!
                    const float* hot_h = rb + H + kc;
                    std::vector<std::pair<float, uint32_t>> all_e(I);
                    double tot2 = 0.0;
                    for (uint32_t j = 0; j < kh; ++j) {
                        float a = std::fabs(hot_h[j]);
                        hm_sum[li][j] += (double)a;
                        all_e[j] = {a * a, j};
                        tot2 += (double)a * a;
                    }
                    for (uint32_t j = 0; j < kc; ++j) {
                        float a = std::fabs(cpu_act_h[j]);
                        hm_sum[li][kh + j] += (double)a;
                        all_e[kh + j] = {a * a, kh + j};
                        tot2 += (double)a * a;
                    }
                    std::sort(all_e.begin(), all_e.end(), [](const auto& x, const auto& y){ return x.first > y.first; });
                    double c1 = 0, c2 = 0, c4 = 0, c8 = 0;
                    for (int k = 0; k < std::min(I, 8192); ++k) {
                        double v = all_e[k].first;
                        if (k < 1024) c1 += v;
                        if (k < 2048) c2 += v;
                        if (k < 4096) c4 += v;
                        c8 += v;
                    }
                    if (tot2 > 1e-12) {
                        hm_dyn_e1[li] += c1 / tot2;
                        hm_dyn_e2[li] += c2 / tot2;
                        hm_dyn_e4[li] += c4 / tot2;
                        hm_dyn_e8[li] += c8 / tot2;
                        hm_tot_e[li]  += 1.0;
                    }
                    // Token-to-token Jaccard overlap of top-2048 active neurons (Heat Graph temporal persistence!)
                    std::vector<uint32_t> cur_top(std::min(I, 2048));
                    for (size_t k = 0; k < cur_top.size(); ++k) cur_top[k] = all_e[k].second;
                    std::sort(cur_top.begin(), cur_top.end());
                    if (!hm_prev_top[li].empty()) {
                        size_t i1 = 0, i2 = 0, inter = 0;
                        const auto& pt = hm_prev_top[li];
                        while (i1 < cur_top.size() && i2 < pt.size()) {
                            if (cur_top[i1] == pt[i2]) { ++inter; ++i1; ++i2; }
                            else if (cur_top[i1] < pt[i2]) ++i1;
                            else ++i2;
                        }
                        double uni = (double)(cur_top.size() + pt.size() - inter);
                        hm_jaccard_sum[li] += (uni > 0.0) ? ((double)inter / uni) : 0.0;
                    }
                    hm_prev_top[li] = std::move(cur_top);
                }

                begin_cmd();
                if (eff_k > 0) {
                    std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                    dispatch(p_add_io, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    barrier();
                }
                auto tp5 = std::chrono::steady_clock::now();
                if (profile_dense) {
                    prof_gate_ms  += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                    prof_rb_ms    += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                    prof_cpu_ms   += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
                    prof_wait_ms  += std::chrono::duration<double, std::milli>(tp4 - tp3).count();
                    prof_other_ms += std::chrono::duration<double, std::milli>(tp5 - tp4).count();
                }
            } else if (L.mlp_on_gpu) {
                uint32_t act_i = (L.gpu_exp_slab == 1) ? (uint32_t)L.gpu_hot_experts : (uint32_t)I;
                emit_s4(p_sl_g, L.wgate);
                emit_s4(p_sl_u, L.wup);
                barrier();
                if (lora_active()) {
                    emit_lora_decode_1tok(p_lg1_a_xn, p_lg1_b_gate, lora_off_Ag(li), lora_off_Bg(li), act_i, (uint32_t)H);
                    emit_lora_decode_1tok(p_lg1_a_xn, p_lg1_b_up,   lora_off_Au(li), lora_off_Bu(li), act_i, (uint32_t)H);
                }
                VecPC vsw{act_mode, act_i, 1.0f, 0};
                dispatch(p_swiglu, &vsw, sizeof(vsw), (act_i + 255u) / 256u);
                barrier();
                if (repo_prune_active && lora_init) {
                    LoraOpsPC rmp{7u, act_i, 0u, (uint32_t)((size_t)li * (size_t)C.intermediate_size), 0u, 0u, 1u, 0.0f, 0.0f};
                    dispatch(p_repo_mask_1, &rmp, sizeof(rmp), (act_i + 255u) / 256u);
                    barrier();
                }
                if (L.gpu_exp_slab == 1) {
                    float msc = (!layer_mlp_scale.empty()) ? layer_mlp_scale[li] : 1.0f;
                    GemvS4PC dpc{(uint32_t)(L.wdown.off_q >> 4), (uint32_t)(L.wdown.off_s >> 2), 0u, 0u, (uint32_t)L.wdown.M, (uint32_t)L.wdown.K, 0u, msc};
                    dispatch(p_sl_d[L.wdown.slab_id & 3], &dpc, sizeof(dpc), ((uint32_t)L.wdown.M + 7u) / 8u);
                } else {
                    emit_s4(p_sl_d, L.wdown);
                }
                barrier();
                if (lora_active()) {
                    emit_lora_decode_1tok(p_lg1_a_h, p_lg1_b_sub, lora_off_Ad(li), lora_off_Bd(li), (uint32_t)H, act_i);
                }
                if (L.has_post_norms) {
                    RmsPC rpf{L.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                    dispatch(p_rmsnorm_sub, &rpf, sizeof(rpf), 1);
                    barrier();
                    dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    if (L.layer_scalar != 1.0f) {
                        barrier();
                        VecPC vls{5u, (uint32_t)H, L.layer_scalar, 0u};
                        dispatch(p_scale_x, &vls, sizeof(vls), ((uint32_t)H + 255u) / 256u);
                    }
                } else {
                    dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                }
                barrier();
            } else {
                VkBufferCopy c_xn{0, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_xn.buf, b_io.buf, 1, &c_xn);
                submit_and_wait();
                run_cpu_mlp(L, io, cpu_sub.data());
                std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                begin_cmd();
                dispatch(p_add_io, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                barrier();
            }
            if (xray_steer_active && xray_init && li >= xray_steer_lo && li <= xray_steer_hi) {
                LoraOpsPC xsp{9u, (uint32_t)H, (uint32_t)((size_t)li * (size_t)H), (uint32_t)((size_t)li * (size_t)H),
                              0u, 0u, 0u, xray_steer_alpha, xray_steer_thresh};
                dispatch(p_xray_steer_1, &xsp, sizeof(xsp), 1u);
                barrier();
            }
        }

        if (profile_dense) {
            prof_toks++;
            if (prof_toks % 16 == 0) {
                double n = (double)prof_toks;
                printf("[OROCHI PROF avg/%d tok] gate+attn=%.1fms | rb_memcpy=%.2fms | cpu_cold=%.1fms | gpu_wait=%.1fms | add_io=%.2fms | sum=%.1fms (%.2f tok/s)\n",
                       prof_toks, prof_gate_ms/n, prof_rb_ms/n, prof_cpu_ms/n, prof_wait_ms/n, prof_other_ms/n,
                       (prof_gate_ms+prof_rb_ms+prof_cpu_ms+prof_wait_ms+prof_other_ms)/n,
                       1000.0 * n / std::max(1e-3, prof_gate_ms+prof_rb_ms+prof_cpu_ms+prof_wait_ms+prof_other_ms));
                fflush(stdout);
            }
        }
        if (collect_heatmap && !hm_tot_e.empty() && hm_tot_e[0] > 0.5) {
            hm_toks++;
            if (hm_toks == 32 || hm_toks == 64) {
                double e1=0, e2=0, e4=0, e8=0, jac=0;
                int Lc = C.num_hidden_layers;
                for (int li = 0; li < Lc; ++li) {
                    double d = std::max(1.0, hm_tot_e[li]);
                    e1 += hm_dyn_e1[li]/d; e2 += hm_dyn_e2[li]/d; e4 += hm_dyn_e4[li]/d; e8 += hm_dyn_e8[li]/d;
                    jac += hm_jaccard_sum[li] / std::max(1.0, (double)(hm_toks - 1));
                }
                printf("\n[OROCHI HEATMAP @ %d tok] Dynamic Top-K L2 Energy Retained (avg 64L): Top-1K=%.1f%% | Top-2K=%.1f%% | Top-4K=%.1f%% | Top-8K=%.1f%% | Tok-to-Tok Top-2K Jaccard=%.1f%%\n",
                       hm_toks, 100*e1/Lc, 100*e2/Lc, 100*e4/Lc, 100*e8/Lc, 100*jac/Lc);
                for (int li = 0; li < Lc; li += 8) {
                    double d = std::max(1.0, hm_tot_e[li]);
                    printf("  L%02d: Top1K=%.1f%% Top2K=%.1f%% Top4K=%.1f%% Top8K=%.1f%% Jaccard=%.1f%%\n",
                           li, 100*hm_dyn_e1[li]/d, 100*hm_dyn_e2[li]/d, 100*hm_dyn_e4[li]/d, 100*hm_dyn_e8[li]/d,
                           100*hm_jaccard_sum[li]/std::max(1.0, (double)(hm_toks - 1)));
                }
                FILE* hf = std::fopen("/tmp/orochi_27b_heatmap.bin", "wb");
                if (hf) {
                    for (int li = 0; li < Lc; ++li) {
                        std::vector<float> row(I);
                        for (int j = 0; j < I; ++j) row[j] = (float)(hm_sum[li][j] / (double)hm_toks);
                        std::fwrite(row.data(), 4, I, hf);
                    }
                    std::fclose(hf);
                    printf("[OROCHI HEATMAP SAVED] /tmp/orochi_27b_heatmap.bin (%d x %d f32)\n", Lc, I);
                }
                fflush(stdout);
            }
        }
        if (kv_vault.active) {
            kv_vault.hot_len = kv_hlen;
            if (kv_vault.has_vault_pages()) {
                kv_vault.recalled_len = kv_step_rlen;
                kv_vault.decode_ticks_since_recall++;
                if (!skip_lm) kv_vault.fresh_decode_tokens++;
            }
        }
        if (skip_lm && !jit_capture_hidden && !jit_active()) {
            submit_and_wait();
            return 0;
        }
        RmsPC rf{model.final_norm_off, (uint32_t)H, C.rms_norm_eps, opw};
        dispatch(p_rmsnorm, &rf, sizeof(rf), 1);
        barrier();
        VkBufferCopy c_out{0, 0, (VkDeviceSize)H * 4};
        vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_out);
        if (jit_capture_hidden) {
            submit_and_wait();
            const float* h_ptr = (const float*)b_rb.mapped;
            if ((int)jit_last_h_bf16.size() < H) jit_last_h_bf16.resize((size_t)H);
            for (int i = 0; i < H; ++i) jit_last_h_bf16[i] = orochi::ttt::f32_to_bf16_bits(h_ptr[i]);
            return 0;
        }
        const bool use_jit_live = jit_active();
        if (gpu_lm_active && !use_jit_live && !skip_lm) {
            if (gpu_lm_is_s2) {
                if (s2_use_fwht || use_q8_dp4a) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; };
                    FwhtPC fwx{(uint32_t)H, 0u, 0u, s2_use_fwht ? 0u : 1u};
                    dispatch(use_q8_dp4a ? p_fwht128_q8_xn : p_fwht128_xn, &fwx, sizeof(fwx), ((uint32_t)H + 127u) / 128u);
                    barrier_compute();
                }
                GemvS4PC lpc{(uint32_t)(lm_s2_mat.off_q >> 4), (uint32_t)(lm_s2_mat.off_sz >> 2), 0u, 0u, (uint32_t)V, (uint32_t)H, lm_s2_g256 ? 2u : 0u, 1.0f};
                dispatch(p_lm_s2, &lpc, sizeof(lpc), use_q8_dp4a ? (((uint32_t)V + 7u) / 8u) : (((uint32_t)V + 15u) / 16u));
            } else {
                GemvS4PC lpc{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2), 0u, 0u, (uint32_t)V, (uint32_t)H, 0u, 1.0f};
                dispatch(p_lm_s4, &lpc, sizeof(lpc), ((uint32_t)V + 7u) / 8u);
            }
            barrier();
            VkBufferCopy c_lm{0, 0, (VkDeviceSize)V * 4};
            vkCmdCopyBuffer(cmd, b_lm_out.buf, b_lm_rb.buf, 1, &c_lm);
        }
        auto ts0 = std::chrono::steady_clock::now();
        submit_and_wait();
        auto ts1 = std::chrono::steady_clock::now();
        if (use_jit_live) {
            const float* h_base = (const float*)b_rb.mapped;
            if (pos == 0) jit_ttt.reset_live_kv();
            jit_ttt.forward_step_live(h_base, pos, jit_delta_h.data());
            if (skip_lm) return 0;
            for (int i = 0; i < H; ++i) jit_h_adapt[i] = h_base[i] + jit_delta_h[i];
            return cpu_lm_sample(jit_h_adapt.data(), nullptr);
        }
        int tok_out = cpu_lm_sample((const float*)b_rb.mapped, gpu_lm_active ? (const float*)b_lm_rb.mapped : nullptr);
        if (std::getenv("OROCHI_PROF_STEP")) {
            static int pc = 0; static double sg = 0, sl = 0;
            sg += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            sl += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts1).count();
            if (++pc % 32 == 0) { fprintf(stderr, "\n[STEP PROF /32] gpu=%.2fms | lm_cpu=%.2fms | tot=%.2fms (%.2f tok/s)\n", sg/32, sl/32, (sg+sl)/32, 32000.0/(sg+sl)); sg=sl=0; }
        }
        return tok_out;
    }

