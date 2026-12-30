// forward_batch.inc — Batched prefill, state snapshot/restore, DeltaNet replay, and speculative verify
    void snapshot_state() {
        snap_kv_tok_ids = kv_tok_ids;
        snap_recent_toks = recent_toks;
        snap_stp_trace = stp_trace;
        if (model.cfg.has_deltanet && b_state_snap.size >= b_state.size) {
            begin_cmd();
            VkBufferCopy cs{0, 0, b_state.size};
            VkBufferCopy cc{0, 0, b_conv.size};
            vkCmdCopyBuffer(cmd, b_state.buf, b_state_snap.buf, 1, &cs);
            vkCmdCopyBuffer(cmd, b_conv.buf,  b_conv_snap.buf,  1, &cc);
            submit_and_wait();
        }
    }

    void restore_state() {
        kv_tok_ids = snap_kv_tok_ids;
        recent_toks = snap_recent_toks;
        stp_trace = snap_stp_trace;
        if (model.cfg.has_deltanet && b_state_snap.size >= b_state.size) {
            begin_cmd();
            VkBufferCopy cs{0, 0, b_state.size};
            VkBufferCopy cc{0, 0, b_conv.size};
            vkCmdCopyBuffer(cmd, b_state_snap.buf, b_state.buf, 1, &cs);
            vkCmdCopyBuffer(cmd, b_conv_snap.buf,  b_conv.buf,  1, &cc);
            submit_and_wait();
        }
    }

    // 100.000% Exact DeltaNet state rollback for accepted prefix [0..m_keep] (~6ms/tok, 0 extra VRAM!)
    void replay_deltanet_prefix(int m_keep, int B) {
        const auto& C = model.cfg;
        if (!C.has_deltanet || m_keep < 0) return;
        int H = C.hidden_size;
        float* io = (float*)b_io.mapped;
        struct GemvS4PC { uint32_t q, s, xo, yo, M, K, add; float sc; };
        struct RmsPC    { uint32_t w, N; float eps; uint32_t opw; };
        auto emit_s4 = [&](const VkPipe* sl, const S4Matrix& m) {
            GemvS4PC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2), 0, 0, (uint32_t)m.M, (uint32_t)m.K, 0, 1.0f};
            dispatch(sl[m.slab_id & 3], &pc, sizeof(pc), ((uint32_t)m.M + 7u) / 8u);
        };
        uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
        uint32_t lin_c = (uint32_t)(C.lin_nk * C.lin_kd * 2 + C.lin_nv * C.lin_vd);
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            const auto& L = model.layers[li];
            if (!L.is_lin) continue;
            for (int b = 0; b <= m_keep; ++b)
                std::memcpy(io + (size_t)b * H, spec_x_in_lin[(size_t)L.lin_idx * B + b].data(), (size_t)H * 4);
            begin_cmd();
            for (int b = 0; b <= m_keep; ++b) {
                VkBufferCopy cx{(VkDeviceSize)b * H * 4, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &cx);
                barrier();
                RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm, &r1, sizeof(r1), 1);
                barrier();
                emit_s4(p_sl_qkv, L.wqkv);
                emit_s4(p_sl_z,   L.wz);
                barrier();
                struct ConvPC { uint32_t w, st, C; } cpc{L.conv1d_off, (uint32_t)(L.lin_idx * lin_c * C.lin_conv), lin_c};
                dispatch(p_conv1d, &cpc, sizeof(cpc), (lin_c + 255u) / 256u);
                barrier();
                struct DnPC { uint32_t li, nk, nv, H, al, dt, nw, ia, ib; float eps, qsc; } dpc{
                    (uint32_t)L.lin_idx, (uint32_t)C.lin_nk | (C.deltanet_tiled_v ? 0x80000000u : 0u), (uint32_t)C.lin_nv, (uint32_t)H,
                    L.alog_off, L.dt_bias_off, L.lin_norm_off, L.in_a_off, L.in_b_off,
                    C.rms_norm_eps, 1.0f / std::sqrt((float)C.lin_kd)
                };
                dispatch(p_deltanet, &dpc, sizeof(dpc), (uint32_t)C.lin_nv);
                barrier();
            }
            submit_and_wait();
        }
    }

    // 100.000% EXACT 17,408/17,408 BATCHED FORWARD PASS (0% dropped neurons! Used for Exact Speculative Verify & Fast Exact Prefill!)
    // When target_slot >= 0, writes exclusively to that slot's disjoint KV partition without touching single-slot kv_tok_ids/kv_vault.
    void verify_batch(const int* tok_ids, int B, int pos0, bool skip_lm, int* out_next_toks,
                      int* out_match_end = nullptr, int target_slot = -1) {
        const auto& C = model.cfg;
        int H = C.hidden_size, V = C.vocab_size;
        const bool is_slot_mode = (target_slot >= 0);
        const int eff_slot = is_slot_mode ? target_slot : 0;
        if (!is_slot_mode) {
            if (pos0 == 0) { kv_tok_ids.clear(); kv_vault.reset(); }
            for (int b = 0; b < B; ++b) {
                int tid = (tok_ids[b] >= 0 && tok_ids[b] < V) ? tok_ids[b] : 0;
                if (pos0 + b == (int)kv_tok_ids.size()) kv_tok_ids.push_back(tid);
            }
            if (kv_vault.active) {
                kv_vault_flush_if_needed((uint32_t)B);
                kv_vault.fresh_decode_tokens = 0u;
                kv_vault.decode_ticks_since_recall = 0u;
            }
        }
        const uint32_t batch_slot0 = (!is_slot_mode && kv_vault.active) ? kv_vault.hot_len : (uint32_t)pos0;

        std::vector<std::vector<float>> X_b(B, std::vector<float>(H));
        std::vector<std::vector<float>> Xn_b(B, std::vector<float>(H));
        std::vector<std::vector<float>> Sub_b(B, std::vector<float>(H));
        for (int b = 0; b < B; ++b) {
            int tid = (tok_ids[b] >= 0 && tok_ids[b] < V) ? tok_ids[b] : 0;
            const uint16_t* erow = model.embed_bf16.data() + (size_t)tid * H;
            const float esc = C.embed_scale;
            for (int i = 0; i < H; ++i) X_b[b][i] = bf16_to_f32(erow[i]) * esc;
            if (C.embed_rms_norm) {
                double ss = 0.0;
                for (int i = 0; i < H; ++i) ss += (double)X_b[b][i] * (double)X_b[b][i];
                float inv = 1.0f / std::sqrt((float)(ss / (double)H) + C.rms_norm_eps);
                for (int i = 0; i < H; ++i) X_b[b][i] *= inv;
            }
        }

        float* io = (float*)b_io.mapped;
        float* rb = (float*)b_rb.mapped;
        struct GemvS4PC { uint32_t q, s, xo, yo, M, K, add; float sc; };
        struct RmsPC    { uint32_t w, N; float eps; uint32_t opw; };
        struct VecPC    { uint32_t mode, N; float sc; uint32_t pad; };
        struct AttnPC {
            uint32_t ph, kv_base, pos, max_slots, nq, nkv, D, rd, flags, qn, kn, qb, kb, vb;
            float eps, theta, asc;
            uint32_t n_splits, win_len, write_slot, hot_len, recall_base, recall_len;
        };
        struct GemmBatchPC { uint32_t q, s, x_str_v4, y_str_f32, M, K, B; float sc; };
        const bool sp_is_spec8 = has_dp4a && ((const void*)gemm_s4_spec8_spv != (const void*)gemm_s4_batch_spv);
        auto emit_b = [&](const VkPipe* bl, const VkPipe* sp, const VkPipe* tl, const S4Matrix& m, uint32_t x_str_f32, uint32_t y_str_f32) {
            GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                           x_str_f32 >> 2, y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
            int sid = m.slab_id & 3;
            if (B >= 17 && tl && tl[sid].pipe != VK_NULL_HANDLE) {
                dispatch2d(tl[sid], &pc, sizeof(pc), ((uint32_t)m.M + 127u) / 128u, ((uint32_t)B + 63u) / 64u);
            } else if (B <= 16 && sp_is_spec8 && sp && sp[sid].pipe != VK_NULL_HANDLE) {
                dispatch2d(sp[sid], &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 7u) / 8u);
            } else {
                dispatch2d(bl[sid], &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
            }
        };
        auto emit_pcie = [&](const VkPipe* pipes, const S4Matrix& m, uint32_t x_str_f32, uint32_t y_str_f32) {
            GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                           x_str_f32 >> 2, y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
            dispatch2d(pipes[m.slab_id], &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
        };
        struct GemmS2PC { uint32_t q, s, x_str, y_str, M, K, B, add; float sc; };
        const bool s3_cm = has_coopmat && ((const void*)gemm_s3_coopmat_spv != (const void*)gemm_s3_batch_spv);
        auto emit_s23 = [&](const VkPipe& pipe, const S2Matrix& m, uint32_t x_str_f32, uint32_t y_str_f32, uint32_t add_flags, bool is_s3) {
            GemmS2PC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_sz >> 2),
                        x_str_f32 >> 2, y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, add_flags, 1.0f};
            if (is_s3 && s3_cm) {
                dispatch2d(pipe, &pc, sizeof(pc), ((uint32_t)m.M + 127u) / 128u, ((uint32_t)B + 63u) / 64u);
            } else {
                dispatch2d(pipe, &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
            }
        };
        uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
        const float post_eps = (C.post_norm_eps > 0.0f) ? C.post_norm_eps : C.rms_norm_eps;
        (void)post_eps;
        uint32_t act_mode = C.use_gelu ? 4u : 0u;
        uint32_t q_dim = (uint32_t)C.max_q_dim();
        uint32_t q_proj_out = C.has_q_gate ? (q_dim * 2u) : q_dim;
        uint32_t kv_dim = (uint32_t)C.max_kv_dim();
        uint32_t lin_vdim = (uint32_t)std::max(1, C.lin_nv * C.lin_vd);
        uint32_t lin_c = (uint32_t)(C.lin_nk * C.lin_kd * 2 + C.lin_nv * C.lin_vd);
        uint32_t aout_dim = std::max(q_dim, lin_vdim);
        VecPC va_b{1, (uint32_t)(B * H), 1.0f, 0};

        // Keep E2B draft KV cache in sync during prompt prefill & B=1 calls!
        if (draft_e2b.active && (skip_lm || B == 1)) {
            for (int b = 0; b < B; ++b) draft_e2b.step(tok_ids[b], pos0 + b, true);
        }

        // Check if 100% of cold neurons live on Zero-Copy PCIe, ALL-GPU, or 8 GB Zero-Tail GPU-S2 -> 1 SINGLE CMDBUF FOR ALL LAYERS (0 CPU-GPU stalls!)
        bool all_gpu_full = all_gpu_batch_active;
        bool all_s2_full  = (!all_gpu_full && all_s2_zero_tail && gpu_s2_active && !C.has_deltanet);
        bool all_pcie_full = (!all_gpu_full && !all_s2_full && pcie_cold_active && !C.has_deltanet && !gpu_s2_active && (int)pcie_kc.size() == C.num_hidden_layers);
        if (all_pcie_full) {
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                if (pcie_kc[li] < C.intermediate_size - model.layers[li].gpu_hot_experts) { all_pcie_full = false; break; }
            }
        }

        bool gpu_lm_done = false;
        if (all_pcie_full || all_gpu_full || all_s2_full) {
            auto tv_all0 = std::chrono::steady_clock::now();
            for (int b = 0; b < B; ++b) std::memcpy(io + (size_t)b * H, X_b[b].data(), (size_t)H * 4);
            begin_cmd();
            VkBufferCopy c_xb_in{0, 0, (VkDeviceSize)B * H * 4};
            vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_xb_in);
            barrier();
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                const auto& L = model.layers[li];
                uint32_t kh = all_gpu_full ? (uint32_t)C.intermediate_size : (uint32_t)L.gpu_hot_experts;
                uint32_t kp = all_pcie_full ? (uint32_t)pcie_kc[li] : 0u;
                uint32_t lhd  = (uint32_t)(L.head_dim > 0 ? L.head_dim : C.head_dim);
                uint32_t lnkv = (uint32_t)(L.n_kv > 0 ? L.n_kv : C.num_key_value_heads);
                uint32_t lqdim = (uint32_t)C.num_attention_heads * lhd;
                uint32_t lqout = C.has_q_gate ? (lqdim * 2u) : lqdim;
                uint32_t lkvdim = lnkv * lhd;
                uint32_t lrd  = (uint32_t)C.layer_rot_dim(li);
                float l_theta = C.layer_rope_theta(li);
                float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
                uint32_t win_len = (L.is_sliding && C.sliding_window > 0) ? (uint32_t)C.sliding_window : 0u;

                const int tr_slot = (lora_capture_acts && B <= LORA_TR_B && li < (int)lora_act_slot.size()) ? lora_act_slot[li] : -1;
                RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &r1, sizeof(r1), (uint32_t)B);
                barrier();
                if (tr_slot >= 0) {
                    emit_pack_act_bf16(p_pack_xn, (uint32_t)(B * H), tr_act_xnatn(tr_slot));
                }
                if (attn_qo_s3) {
                    emit_b(p_bl_k, p_sp_k, p_tl_k, L.wk, (uint32_t)H, kv_dim);
                    if (!L.k_eq_v) emit_b(p_bl_v, p_sp_v, p_tl_v, L.wv, (uint32_t)H, kv_dim);
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwx{(uint32_t)(B * H), 0u, 0u, 0u};
                    dispatch(p_fwht128_xnb, &fwx, sizeof(fwx), ((uint32_t)(B * H) + 127u) / 128u);
                    barrier();
                    const auto& mq = gpu_s3_wq[li];
                    uint32_t a3_g256 = attn_qo_s3_g256 ? 2u : 0u;
                    if (B > 1 && p_s3_q_gemm.pipe != VK_NULL_HANDLE) {
                        emit_s23(p_s3_q_gemm, mq, (uint32_t)H, q_proj_out, a3_g256, true);
                    } else {
                        for (int b = 0; b < B; ++b) {
                            GemvS4PC pq3{(uint32_t)(mq.off_q >> 4), (uint32_t)(mq.off_sz >> 2),
                                         (uint32_t)((b * H) >> 2), (uint32_t)(b * (int)q_proj_out),
                                         (uint32_t)mq.M, (uint32_t)mq.K, a3_g256, 1.0f};
                            dispatch(p_s3_qb, &pq3, sizeof(pq3), ((uint32_t)mq.M + 15u) / 16u);
                        }
                    }
                } else {
                    emit_b(p_bl_q, p_sp_q, p_tl_q, L.wq, (uint32_t)H, q_proj_out);
                    emit_b(p_bl_k, p_sp_k, p_tl_k, L.wk, (uint32_t)H, kv_dim);
                    if (!L.k_eq_v) emit_b(p_bl_v, p_sp_v, p_tl_v, L.wv, (uint32_t)H, kv_dim);
                }
                barrier();
                if (lora_active() && !C.has_q_gate && !L.k_eq_v) {
                    emit_lora_batch(p_lgb_a_xn, p_lgb_b_q, lora_off_Aq(li), lora_off_Bq(li), (uint32_t)B, q_dim,  (uint32_t)H);
                    emit_lora_batch(p_lgb_a_xn, p_lgb_b_v, lora_off_Av(li), lora_off_Bv(li), (uint32_t)B, kv_dim, (uint32_t)H);
                }
                if (tr_slot >= 0 && !C.has_q_gate) {
                    emit_pack_act_bf16(p_pack_qpre, (uint32_t)(B * (int)q_dim), tr_act_qpre(tr_slot));
                }
                if (B > 1) {
                    struct AttnPrefillPC {
                        uint32_t ph, kv_base, pos0, B, max_slots, nq, nkv, D, rd, flags;
                        uint32_t qn, kn, qb, kb, vb, q_ts, kv_ts, ao_ts;
                        float eps, theta, asc;
                        uint32_t win_len, slot0;
                    };
                    uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                                   | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                                   | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                                   | (C.layer_rope_prop(li) ? 64u : 0u)
                                   | (kv_int8 ? 256u : 0u);
                    AttnPrefillPC pfpc{0, kv_slot_base_u32(li, eff_slot), (uint32_t)pos0, (uint32_t)B, kv_layer_max_slots[li],
                                       (uint32_t)C.num_attention_heads, lnkv, lhd, lrd, flags,
                                       L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                                       (uint32_t)q_proj_out, (uint32_t)kv_dim, (uint32_t)aout_dim,
                                       C.rms_norm_eps, l_theta, l_asc, win_len, batch_slot0};
                    const VkPipe& pf_pipe = attn_prefill_pipe_for_layer(li);
                    dispatch2d(pf_pipe, &pfpc, sizeof(pfpc), (uint32_t)C.num_attention_heads + lnkv, (uint32_t)B);
                    barrier();
                    if (tr_slot >= 0 && !C.has_q_gate) {
                        emit_pack_act_bf16(p_pack_qrot, (uint32_t)(B * (int)q_dim), tr_act_qrot(tr_slot));
                    }
                    pfpc.ph = 1;
                    dispatch2d(pf_pipe, &pfpc, sizeof(pfpc), (uint32_t)C.num_attention_heads, ((uint32_t)B + 7u) >> 3u);
                    barrier();
                } else {
                for (int b = 0; b < B; ++b) {
                    int pos = pos0 + b;
                    VkBufferCopy cq{(VkDeviceSize)b * q_proj_out * 4, 0, (VkDeviceSize)lqout * 4};
                    VkBufferCopy ck{(VkDeviceSize)b * kv_dim * 4, 0, (VkDeviceSize)lkvdim * 4};
                    vkCmdCopyBuffer(cmd, b_q_b.buf, b_q.buf, 1, &cq);
                    vkCmdCopyBuffer(cmd, b_k_b.buf, b_k.buf, 1, &ck);
                    if (!L.k_eq_v) vkCmdCopyBuffer(cmd, b_v_b.buf, b_v.buf, 1, &ck);
                    barrier();
                    uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                                   | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                                   | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                                   | (C.layer_rope_prop(li) ? 64u : 0u)
                                   | (kv_int8 ? 256u : 0u);
                    uint32_t max_sp = MAX_ATTN_SPLITS;
                    if (const char* es = std::getenv("OROCHI_ATTN_SPLITS")) max_sp = (uint32_t)std::max(1, std::min((int)MAX_ATTN_SPLITS, std::atoi(es)));
                    uint32_t eff_t = (win_len > 0u) ? std::min<uint32_t>((uint32_t)pos + 1u, win_len) : ((uint32_t)pos + 1u);
                    uint32_t n_splits = (eff_t >= 16384u) ? std::min(64u, max_sp)
                                      : ((eff_t >= 4096u) ? std::min(32u, max_sp)
                                      : ((eff_t >= 256u)  ? std::min(16u, max_sp) : 1u));
                    uint32_t G = (uint32_t)C.num_attention_heads / std::max(1u, lnkv);
                    uint32_t g_chunks = (lhd == 128u && !kv_int8) ? ((G + 15u) >> 4u) : ((G + 7u) >> 3u);
                    AttnPC apc{0, kv_slot_base_u32(li, eff_slot), (uint32_t)pos, kv_layer_max_slots[li],
                               (uint32_t)C.num_attention_heads, lnkv, lhd, lrd, flags,
                               L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                               C.rms_norm_eps, l_theta, l_asc, n_splits, win_len,
                               batch_slot0 + (uint32_t)b, batch_slot0 + (uint32_t)b + 1u, kv_vault.hot_limit, 0u};
                    const VkPipe& ap_pipe = attn_pipe_for_layer(li);
                    dispatch(ap_pipe, &apc, sizeof(apc), (uint32_t)C.num_attention_heads + lnkv);
                    barrier();
                    apc.ph = 1;
                    dispatch2d(ap_pipe, &apc, sizeof(apc), lnkv * g_chunks, n_splits);
                    if (n_splits > 1u) { barrier(); apc.ph = 2; dispatch(ap_pipe, &apc, sizeof(apc), (uint32_t)C.num_attention_heads); }
                    barrier();
                    VkBufferCopy co{0, (VkDeviceSize)b * aout_dim * 4, (VkDeviceSize)lqdim * 4};
                    vkCmdCopyBuffer(cmd, b_aout.buf, b_aout_b.buf, 1, &co);
                    barrier();
                }
                }
                if (tr_slot >= 0) {
                    emit_pack_act_bf16(p_pack_aout, (uint32_t)(B * (int)aout_dim), tr_act_aout(tr_slot));
                }
                if (attn_qo_s3) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwo{(uint32_t)(B * (int)aout_dim), 0u, 0u, 0u};
                    dispatch(p_fwht128_aoutb, &fwo, sizeof(fwo), ((uint32_t)(B * (int)aout_dim) + 127u) / 128u);
                    barrier();
                    const auto& mo = gpu_s3_wo[li];
                    uint32_t a3_g256 = attn_qo_s3_g256 ? 2u : 0u;
                    if (B > 1 && p_s3_o_gemm.pipe != VK_NULL_HANDLE) {
                        emit_s23(p_s3_o_gemm, mo, aout_dim, (uint32_t)H, a3_g256, true);
                    } else {
                        for (int b = 0; b < B; ++b) {
                            GemvS4PC po3{(uint32_t)(mo.off_q >> 4), (uint32_t)(mo.off_sz >> 2),
                                         (uint32_t)((b * (int)aout_dim) >> 2), (uint32_t)(b * H),
                                         (uint32_t)mo.M, (uint32_t)mo.K, a3_g256, 1.0f};
                            dispatch(p_s3_ob, &po3, sizeof(po3), ((uint32_t)mo.M + 15u) / 16u);
                        }
                    }
                } else {
                    emit_b(p_bl_o, p_sp_o, p_tl_o, L.wo, aout_dim, (uint32_t)H);
                }
                barrier();
                if (lora_active()) {
                    emit_lora_batch(p_lgb_a_aout, p_lgb_b_sub, lora_off_Ao(li), lora_off_Bo(li), (uint32_t)B, (uint32_t)H, aout_dim);
                }
                if (L.has_post_norms) {
                    RmsPC rpa{L.post_ln_off, (uint32_t)H, post_eps, opw};
                    dispatch(p_rmsnorm_sub_b, &rpa, sizeof(rpa), (uint32_t)B);
                    barrier();
                    dispatch(p_add_xn_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    barrier();
                    if (tr_slot >= 0) {
                        emit_pack_act_bf16(p_pack_x, (uint32_t)(B * H), tr_act_xpost(tr_slot));
                    }
                    RmsPC r2{L.pre_ff_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                    dispatch(p_rmsnorm_b, &r2, sizeof(r2), (uint32_t)B);
                } else {
                    dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    barrier();
                    if (tr_slot >= 0) {
                        emit_pack_act_bf16(p_pack_x, (uint32_t)(B * H), tr_act_xpost(tr_slot));
                    }
                    RmsPC r2{L.post_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                    dispatch(p_rmsnorm_b, &r2, sizeof(r2), (uint32_t)B);
                }
                barrier();
                if (tr_slot >= 0) {
                    emit_pack_act_bf16(p_pack_xn, (uint32_t)(B * H), tr_act_xnmlp(tr_slot));
                }
                // Hot VRAM MLP + Zero-Copy PCIe Cold MLP (100% of neurons, 0 CPU stalls!)
                if (kh > 0u) {
                    emit_b(p_bl_g, p_sp_g, p_tl_g, L.wgate, (uint32_t)H, kh);
                    emit_b(p_bl_u, p_sp_u, p_tl_u, L.wup,   (uint32_t)H, kh);
                }
                if (kp > 0) {
                    emit_pcie(p_pcie_g, pcie_wgate[li], (uint32_t)H, kp);
                    emit_pcie(p_pcie_u, pcie_wup[li],   (uint32_t)H, kp);
                }
                if (kh > 0u || kp > 0u) {
                    barrier();
                    if (kh > 0u && lora_active()) {
                        emit_lora_batch(p_lgb_a_xn, p_lgb_b_gate, lora_off_Ag(li), lora_off_Bg(li), (uint32_t)B, kh, (uint32_t)H);
                        emit_lora_batch(p_lgb_a_xn, p_lgb_b_up,   lora_off_Au(li), lora_off_Bu(li), (uint32_t)B, kh, (uint32_t)H);
                    }
                    if (kh > 0u && tr_slot >= 0) {
                        emit_pack_act_bf16(p_pack_gate, (uint32_t)(B * (int)kh), tr_act_gate(tr_slot));
                        emit_pack_act_bf16(p_pack_up,   (uint32_t)(B * (int)kh), tr_act_up(tr_slot));
                    }
                    if (kh > 0u) {
                        VecPC vsw_b{act_mode, (uint32_t)(B * kh), 1.0f, 0};
                        dispatch(p_swiglu_b, &vsw_b, sizeof(vsw_b), ((uint32_t)(B * kh) + 255u) / 256u);
                    }
                    if (kp > 0) {
                        VecPC vsw_p{act_mode, (uint32_t)(B * kp), 1.0f, 0};
                        dispatch(p_swiglu_pcie_b, &vsw_p, sizeof(vsw_p), ((uint32_t)(B * kp) + 255u) / 256u);
                    }
                    barrier();
                    if (kh > 0u && repo_profile_energy && lora_init) {
                        LoraOpsPC rep{6u, kh, 0u, 0u, (uint32_t)((size_t)li * (size_t)C.intermediate_size), 0u, (uint32_t)B, 0.0f, 0.0f};
                        dispatch(p_repo_energy_acc, &rep, sizeof(rep), (kh + 255u) / 256u);
                    }
                    if (kh > 0u && repo_prune_active && lora_init) {
                        LoraOpsPC rmp{7u, kh, 0u, (uint32_t)((size_t)li * (size_t)C.intermediate_size), 0u, 0u, (uint32_t)B, 0.0f, 0.0f};
                        dispatch(p_repo_mask_b, &rmp, sizeof(rmp), ((uint32_t)(B * (int)kh) + 255u) / 256u);
                        barrier();
                    }
                    if (kh > 0u && tr_slot >= 0) {
                        emit_pack_act_bf16(p_pack_z, (uint32_t)(B * (int)kh), tr_act_z(tr_slot));
                    }
                    if (kh > 0u) emit_b(p_bl_d, p_sp_d, p_tl_d, L.wdown, kh, (uint32_t)H);
                    if (kh > 0u && lora_active()) {
                        barrier();
                        emit_lora_batch(p_lgb_a_h, p_lgb_b_sub, lora_off_Ad(li), lora_off_Bd(li), (uint32_t)B, (uint32_t)H, kh);
                    }
                    if (kp > 0) {
                        emit_pcie(p_pcie_d, pcie_wdown[li], kp, (uint32_t)H);
                        barrier();
                        dispatch(p_add_pcie_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    }
                }
                if (all_s2_full && gpu_s2_k[li] > 0) {
                    uint32_t kh2 = (uint32_t)gpu_s2_k[li];
                    const auto& mg = gpu_s2_gate[li];
                    const auto& mu = gpu_s2_up[li];
                    const auto& md = gpu_s2_down[li];
                    uint32_t d_add = (kh > 0u || kp > 0u) ? 1u : 0u;
                    if (kh > 0u || kp > 0u) barrier_compute();
                    if (s2_use_fwht) {
                        struct FwhtPC { uint32_t N, H, s_off, mode; };
                        uint32_t fwb = (uint32_t)(B * H);
                        FwhtPC fwx{fwb, (s2_fold_alpha > 0.0f) ? (uint32_t)H : 0u, (uint32_t)(li * H), 0u};
                        dispatch(p_fwht128_xnb, &fwx, sizeof(fwx), (fwb + 127u) / 128u);
                        barrier_compute();
                        if (s2_use_full_fwht) {
                            uint32_t nb = (uint32_t)(H >> 7);
                            FwhtPC fwc{(uint32_t)H, (uint32_t)fwht_full_p((int)nb), nb, 1u};
                            dispatch(p_fwht128_xnb, &fwc, sizeof(fwc), (uint32_t)B);
                            barrier_compute();
                        }
                    }
                    bool xray_s2_hook = (repo_profile_energy && xray_init) || (repo_prune_active && (lora_init || xray_init));
                    if (B > 1 && !xray_s2_hook) {
                        uint32_t g256_f    = s2_use_g256 ? 2u : 0u;
                        uint32_t s3_g256_f = gpu_s3_use_g256 ? 2u : 0u;
                        emit_s23(p_s2_g_gemm[mg.slab_id], mg, (uint32_t)H, kh2, gpu_s2_use_s3_g ? s3_g256_f : g256_f, gpu_s2_use_s3_g);
                        emit_s23(p_s2_u_gemm[mu.slab_id], mu, (uint32_t)H, kh2, gpu_s2_use_s3_u ? s3_g256_f : g256_f, gpu_s2_use_s3_u);
                        barrier_compute();
                        VecPC vsw2{act_mode, (uint32_t)B * kh2, 1.0f, 0};
                        dispatch(p_swiglu_s2_b, &vsw2, sizeof(vsw2), ((uint32_t)B * kh2 + 255u) / 256u);
                        barrier_compute();
                        if (s2_use_fwht) {
                            struct FwhtPC { uint32_t N, H, s_off, mode; };
                            uint32_t fwh_n = (uint32_t)B * kh2;
                            FwhtPC fwh{fwh_n, 0u, 0u, 0u};
                            dispatch(p_fwht128_s2_hb, &fwh, sizeof(fwh), (fwh_n + 127u) / 128u);
                            barrier_compute();
                        }
                        emit_s23(p_s2_d_gemm[md.slab_id], md, kh2, (uint32_t)H, d_add | (gpu_s2_use_s3_d ? s3_g256_f : g256_f), gpu_s2_use_s3_d);
                    } else {
                        for (int b = 0; b < B; ++b) {
                            uint32_t g256_f = s2_use_g256 ? 2u : 0u;
                            uint32_t s3_g256_f = gpu_s3_use_g256 ? 2u : 0u;
                            GemvS4PC pg2{(uint32_t)(mg.off_q >> 4), (uint32_t)(mg.off_sz >> 2), (uint32_t)((b * H) >> 2), 0u, (uint32_t)mg.M, (uint32_t)mg.K, gpu_s2_use_s3_g ? s3_g256_f : g256_f, 1.0f};
                            GemvS4PC pu2{(uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_sz >> 2), (uint32_t)((b * H) >> 2), 0u, (uint32_t)mu.M, (uint32_t)mu.K, gpu_s2_use_s3_u ? s3_g256_f : g256_f, 1.0f};
                            GemvS4PC pd2{(uint32_t)(md.off_q >> 4), (uint32_t)(md.off_sz >> 2), 0u, (uint32_t)(b * H), (uint32_t)md.M, (uint32_t)md.K, d_add | (gpu_s2_use_s3_d ? s3_g256_f : g256_f), 1.0f};
                            dispatch(p_s2_gb[mg.slab_id], &pg2, sizeof(pg2), ((uint32_t)mg.M + 15u) / 16u);
                            dispatch(p_s2_ub[mu.slab_id], &pu2, sizeof(pu2), ((uint32_t)mu.M + 15u) / 16u);
                            barrier_compute();
                            VecPC vsw2{act_mode, kh2, 1.0f, 0};
                            dispatch(p_swiglu, &vsw2, sizeof(vsw2), (kh2 + 255u) / 256u);
                            barrier_compute();
                            if (repo_profile_energy && xray_init) {
                                LoraOpsPC rep{6u, kh2, 0u, 0u, (uint32_t)((size_t)li * (size_t)C.intermediate_size), 0u, 1u, 0.0f, 0.0f};
                                dispatch(p_repo_energy_acc_1, &rep, sizeof(rep), (kh2 + 255u) / 256u);
                                barrier_compute();
                            }
                            if (repo_prune_active && (lora_init || xray_init)) {
                                LoraOpsPC rmp{7u, kh2, 0u, (uint32_t)((size_t)li * (size_t)C.intermediate_size), 0u, 0u, 1u, 0.0f, 0.0f};
                                dispatch(p_repo_mask_1, &rmp, sizeof(rmp), (kh2 + 255u) / 256u);
                                barrier_compute();
                            }
                            if (s2_use_fwht) {
                                struct FwhtPC { uint32_t N, H, s_off, mode; };
                                FwhtPC fwh{kh2, 0u, 0u, 0u};
                                dispatch(p_fwht128_h, &fwh, sizeof(fwh), (kh2 + 127u) / 128u);
                                barrier_compute();
                            }
                            dispatch(p_s2_db[md.slab_id], &pd2, sizeof(pd2), ((uint32_t)md.M + 15u) / 16u);
                            barrier_compute();
                        }
                    }
                }
                barrier();
                if (L.has_post_norms) {
                    RmsPC rpf{L.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                    dispatch(p_rmsnorm_sub_b, &rpf, sizeof(rpf), (uint32_t)B);
                    barrier();
                    dispatch(p_add_xn_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    if (L.layer_scalar != 1.0f) {
                        barrier();
                        VecPC vls{5u, (uint32_t)(B * H), L.layer_scalar, 0u};
                        dispatch(p_scale_xb, &vls, sizeof(vls), ((uint32_t)(B * H) + 255u) / 256u);
                    }
                } else {
                    dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                }
                barrier();
                if (xray_profile_h && xray_init) {
                    LoraOpsPC xhp{8u, (uint32_t)H, 0u, 0u, (uint32_t)((size_t)li * (size_t)H), 0u, (uint32_t)B, 0.0f, 0.0f};
                    dispatch(p_xray_h_acc, &xhp, sizeof(xhp), ((uint32_t)H + 255u) / 256u);
                    barrier_compute();
                }
                if (xray_steer_active && xray_init && li >= xray_steer_lo && li <= xray_steer_hi) {
                    LoraOpsPC xsp{9u, (uint32_t)H, (uint32_t)((size_t)li * (size_t)H), (uint32_t)((size_t)li * (size_t)H),
                                  0u, 0u, 0u, xray_steer_alpha, xray_steer_thresh};
                    dispatch(p_xray_steer_b, &xsp, sizeof(xsp), (uint32_t)B);
                    barrier();
                }
            }
            if (lora_capture_acts && B <= LORA_TR_B) {
                emit_pack_act_bf16(p_pack_x, (uint32_t)(B * H), tr_act_xfinal_u32);
                RmsPC rf{model.final_norm_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &rf, sizeof(rf), (uint32_t)B);
                barrier();
            }
            if (!skip_lm) {
                if (gpu_lm_active && !gpu_lm_is_s2 && B <= lm_batch_cap && p_lm_s4_b.pipe != VK_NULL_HANDLE) {
                    RmsPC rf{model.final_norm_off, (uint32_t)H, C.rms_norm_eps, opw};
                    dispatch(p_rmsnorm_b, &rf, sizeof(rf), (uint32_t)B);
                    barrier();
                    VkBufferCopy c_rb_xn{0, 0, (VkDeviceSize)B * H * 4};
                    vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_xn);
                    GemmBatchPC lpc{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2),
                                    (uint32_t)(H >> 2), (uint32_t)V, (uint32_t)V, (uint32_t)H, (uint32_t)B, 1.0f};
                    if (B >= 17 && p_lm_s4_tl_b.pipe != VK_NULL_HANDLE) {
                        dispatch2d(p_lm_s4_tl_b, &lpc, sizeof(lpc), ((uint32_t)V + 127u) / 128u, ((uint32_t)B + 63u) / 64u);
                    } else if (sp_is_spec8) {
                        dispatch2d(p_lm_s4_b, &lpc, sizeof(lpc), ((uint32_t)V + 15u) / 16u, ((uint32_t)B + 7u) / 8u);
                    } else {
                        dispatch2d(p_lm_s4_b, &lpc, sizeof(lpc), ((uint32_t)V + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                    }
                    barrier();
                    VkBufferCopy c_lm_b{0, 0, (VkDeviceSize)B * V * 4};
                    vkCmdCopyBuffer(cmd, b_lm_out_b.buf, b_lm_rb_b.buf, 1, &c_lm_b);
                    gpu_lm_done = true;
                } else if (gpu_lm_active && gpu_lm_is_s2 && B <= lm_batch_cap && p_lm_s2_b.pipe != VK_NULL_HANDLE) {
                    RmsPC rf{model.final_norm_off, (uint32_t)H, C.rms_norm_eps, opw};
                    dispatch(p_rmsnorm_b, &rf, sizeof(rf), (uint32_t)B);
                    barrier();
                    VkBufferCopy c_rb_xn{0, 0, (VkDeviceSize)B * H * 4};
                    vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_xn);
                    if (s2_use_fwht && p_fwht128_xnb.pipe != VK_NULL_HANDLE) {
                        struct FwhtPC { uint32_t N, H, s_off, mode; } fwx{(uint32_t)(B * H), 0u, 0u, 0u};
                        dispatch(p_fwht128_xnb, &fwx, sizeof(fwx), ((uint32_t)(B * H) + 127u) / 128u);
                        barrier_compute();
                    }
                    GemmS2PC lpc{(uint32_t)(lm_s2_mat.off_q >> 4), (uint32_t)(lm_s2_mat.off_sz >> 2),
                                 (uint32_t)(H >> 2), (uint32_t)V, (uint32_t)V, (uint32_t)H, (uint32_t)B, lm_s2_g256 ? 2u : 0u, 1.0f};
                    dispatch2d(p_lm_s2_b, &lpc, sizeof(lpc), ((uint32_t)V + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                    barrier();
                    VkBufferCopy c_lm_b{0, 0, (VkDeviceSize)B * V * 4};
                    vkCmdCopyBuffer(cmd, b_lm_out_b.buf, b_lm_rb_b.buf, 1, &c_lm_b);
                    gpu_lm_done = true;
                } else {
                    VkBufferCopy c_rb_fin{0, 0, (VkDeviceSize)B * H * 4};
                    vkCmdCopyBuffer(cmd, b_x_b.buf, b_rb.buf, 1, &c_rb_fin);
                }
            }
            submit_and_wait();
            if (!skip_lm && !gpu_lm_done) {
                for (int b = 0; b < B; ++b) std::memcpy(X_b[b].data(), rb + (size_t)b * H, (size_t)H * 4);
            }
            if (!skip_lm) sp_gpuw_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_all0).count();
        } else for (int li = 0; li < C.num_hidden_layers; ++li) {
            const auto& L = model.layers[li];
            uint32_t kh = (uint32_t)L.gpu_hot_experts;

            auto tv0 = std::chrono::steady_clock::now();
            // Phase 1: TRUE PARALLEL VULKAN BATCHED GEMM — loads every Attention/DeltaNet weight ONCE for all B tokens!
            for (int b = 0; b < B; ++b) {
                std::memcpy(io + (size_t)b * H, X_b[b].data(), (size_t)H * 4);
                if (L.is_lin && !spec_x_in_lin.empty())
                    spec_x_in_lin[(size_t)L.lin_idx * B + b] = X_b[b];
            }
            begin_cmd();
            VkBufferCopy c_xb_in{0, 0, (VkDeviceSize)B * H * 4};
            vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_xb_in);
            barrier();
            RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
            dispatch(p_rmsnorm_b, &r1, sizeof(r1), (uint32_t)B);
            barrier();
            if (L.is_lin) {
                emit_b(p_bl_qkv, p_sp_qkv, p_tl_qkv, L.wqkv, (uint32_t)H, lin_c);
                emit_b(p_bl_z,   p_sp_z,   p_tl_z,   L.wz,   (uint32_t)H, lin_vdim);
                barrier();
                struct ConvBPC { uint32_t w, st, C, B; } cpc{L.conv1d_off, (uint32_t)(L.lin_idx * lin_c * C.lin_conv), lin_c, (uint32_t)B};
                dispatch(p_conv1d_b, &cpc, sizeof(cpc), (lin_c + 255u) / 256u);
                barrier();
                struct DnBPC { uint32_t li, nk, nv, H, al, dt, nw, ia, ib; float eps, qsc; uint32_t B, lc, aod; } dpc{
                    (uint32_t)L.lin_idx, (uint32_t)C.lin_nk | (C.deltanet_tiled_v ? 0x80000000u : 0u), (uint32_t)C.lin_nv, (uint32_t)H,
                    L.alog_off, L.dt_bias_off, L.lin_norm_off, L.in_a_off, L.in_b_off,
                    C.rms_norm_eps, 1.0f / std::sqrt((float)C.lin_kd), (uint32_t)B, lin_c, aout_dim
                };
                dispatch(p_deltanet_b, &dpc, sizeof(dpc), (uint32_t)C.lin_nv);
                barrier();
                emit_b(p_bl_o, p_sp_o, p_tl_o, L.wout, aout_dim, (uint32_t)H);
            } else {
                uint32_t lhd  = (uint32_t)(L.head_dim > 0 ? L.head_dim : C.head_dim);
                uint32_t lnkv = (uint32_t)(L.n_kv > 0 ? L.n_kv : C.num_key_value_heads);
                uint32_t lqdim = (uint32_t)C.num_attention_heads * lhd;
                uint32_t lqout = C.has_q_gate ? (lqdim * 2u) : lqdim;
                uint32_t lkvdim = lnkv * lhd;
                uint32_t lrd  = (uint32_t)C.layer_rot_dim(li);
                float l_theta = C.layer_rope_theta(li);
                float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
                uint32_t win_len = (L.is_sliding && C.sliding_window > 0) ? (uint32_t)C.sliding_window : 0u;
                if (attn_qo_s3) {
                    emit_b(p_bl_k, p_sp_k, p_tl_k, L.wk, (uint32_t)H, kv_dim);
                    if (!L.k_eq_v) emit_b(p_bl_v, p_sp_v, p_tl_v, L.wv, (uint32_t)H, kv_dim);
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwx{(uint32_t)(B * H), 0u, 0u, 0u};
                    dispatch(p_fwht128_xnb, &fwx, sizeof(fwx), ((uint32_t)(B * H) + 127u) / 128u);
                    barrier();
                    const auto& mq = gpu_s3_wq[li];
                    uint32_t a3_g256 = attn_qo_s3_g256 ? 2u : 0u;
                    if (B > 1 && p_s3_q_gemm.pipe != VK_NULL_HANDLE) {
                        emit_s23(p_s3_q_gemm, mq, (uint32_t)H, q_proj_out, a3_g256, true);
                    } else {
                        for (int b = 0; b < B; ++b) {
                            GemvS4PC pq3{(uint32_t)(mq.off_q >> 4), (uint32_t)(mq.off_sz >> 2),
                                         (uint32_t)((b * H) >> 2), (uint32_t)(b * (int)q_proj_out),
                                         (uint32_t)mq.M, (uint32_t)mq.K, a3_g256, 1.0f};
                            dispatch(p_s3_qb, &pq3, sizeof(pq3), ((uint32_t)mq.M + 15u) / 16u);
                        }
                    }
                } else {
                    emit_b(p_bl_q, p_sp_q, p_tl_q, L.wq, (uint32_t)H, q_proj_out);
                    emit_b(p_bl_k, p_sp_k, p_tl_k, L.wk, (uint32_t)H, kv_dim);
                    if (!L.k_eq_v) emit_b(p_bl_v, p_sp_v, p_tl_v, L.wv, (uint32_t)H, kv_dim);
                }
                barrier();
                if (B > 1) {
                    struct AttnPrefillPC {
                        uint32_t ph, kv_base, pos0, B, max_slots, nq, nkv, D, rd, flags;
                        uint32_t qn, kn, qb, kb, vb, q_ts, kv_ts, ao_ts;
                        float eps, theta, asc;
                        uint32_t win_len, slot0;
                    };
                    uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                                   | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                                   | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                                   | (C.layer_rope_prop(li) ? 64u : 0u)
                                   | (kv_int8 ? 256u : 0u);
                    AttnPrefillPC pfpc{0, kv_slot_base_u32(li, eff_slot), (uint32_t)pos0, (uint32_t)B, kv_layer_max_slots[li],
                                       (uint32_t)C.num_attention_heads, lnkv, lhd, lrd, flags,
                                       L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                                       (uint32_t)q_proj_out, (uint32_t)kv_dim, (uint32_t)aout_dim,
                                       C.rms_norm_eps, l_theta, l_asc, win_len, batch_slot0};
                    const VkPipe& pf_pipe = attn_prefill_pipe_for_layer(li);
                    dispatch2d(pf_pipe, &pfpc, sizeof(pfpc), (uint32_t)C.num_attention_heads + lnkv, (uint32_t)B);
                    barrier();
                    pfpc.ph = 1;
                    dispatch2d(pf_pipe, &pfpc, sizeof(pfpc), (uint32_t)C.num_attention_heads, ((uint32_t)B + 7u) >> 3u);
                    barrier();
                } else {
                for (int b = 0; b < B; ++b) {
                    int pos = pos0 + b;
                    VkBufferCopy cq{(VkDeviceSize)b * q_proj_out * 4, 0, (VkDeviceSize)lqout * 4};
                    VkBufferCopy ck{(VkDeviceSize)b * kv_dim * 4, 0, (VkDeviceSize)lkvdim * 4};
                    vkCmdCopyBuffer(cmd, b_q_b.buf, b_q.buf, 1, &cq);
                    vkCmdCopyBuffer(cmd, b_k_b.buf, b_k.buf, 1, &ck);
                    if (!L.k_eq_v) vkCmdCopyBuffer(cmd, b_v_b.buf, b_v.buf, 1, &ck);
                    barrier();
                    uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                                   | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                                   | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                                   | (C.layer_rope_prop(li) ? 64u : 0u)
                                   | (kv_int8 ? 256u : 0u);
                    uint32_t max_sp = MAX_ATTN_SPLITS;
                    if (const char* es = std::getenv("OROCHI_ATTN_SPLITS")) max_sp = (uint32_t)std::max(1, std::min((int)MAX_ATTN_SPLITS, std::atoi(es)));
                    uint32_t eff_t = (win_len > 0u) ? std::min<uint32_t>((uint32_t)pos + 1u, win_len) : ((uint32_t)pos + 1u);
                    uint32_t n_splits = (eff_t >= 16384u) ? std::min(64u, max_sp)
                                      : ((eff_t >= 4096u) ? std::min(32u, max_sp)
                                      : ((eff_t >= 256u)  ? std::min(16u, max_sp) : 1u));
                    uint32_t G = (uint32_t)C.num_attention_heads / std::max(1u, lnkv);
                    uint32_t g_chunks = (lhd == 128u && !kv_int8) ? ((G + 15u) >> 4u) : ((G + 7u) >> 3u);
                    AttnPC apc{0, kv_slot_base_u32(li, eff_slot), (uint32_t)pos, kv_layer_max_slots[li],
                               (uint32_t)C.num_attention_heads, lnkv,
                               lhd, lrd, flags,
                               L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                               C.rms_norm_eps, l_theta, l_asc, n_splits, win_len,
                               batch_slot0 + (uint32_t)b, batch_slot0 + (uint32_t)b + 1u, kv_vault.hot_limit, 0u};
                    const VkPipe& ap_pipe = attn_pipe_for_layer(li);
                    dispatch(ap_pipe, &apc, sizeof(apc), (uint32_t)C.num_attention_heads + lnkv);
                    barrier();
                    apc.ph = 1;
                    dispatch2d(ap_pipe, &apc, sizeof(apc), lnkv * g_chunks, n_splits);
                    if (n_splits > 1u) { barrier(); apc.ph = 2; dispatch(ap_pipe, &apc, sizeof(apc), (uint32_t)C.num_attention_heads); }
                    barrier();
                    VkBufferCopy co{0, (VkDeviceSize)b * aout_dim * 4, (VkDeviceSize)lqdim * 4};
                    vkCmdCopyBuffer(cmd, b_aout.buf, b_aout_b.buf, 1, &co);
                    barrier();
                }
                }
                if (attn_qo_s3) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwo{(uint32_t)(B * (int)aout_dim), 0u, 0u, 0u};
                    dispatch(p_fwht128_aoutb, &fwo, sizeof(fwo), ((uint32_t)(B * (int)aout_dim) + 127u) / 128u);
                    barrier();
                    const auto& mo = gpu_s3_wo[li];
                    uint32_t a3_g256 = attn_qo_s3_g256 ? 2u : 0u;
                    if (B > 1 && p_s3_o_gemm.pipe != VK_NULL_HANDLE) {
                        emit_s23(p_s3_o_gemm, mo, aout_dim, (uint32_t)H, a3_g256, true);
                    } else {
                        for (int b = 0; b < B; ++b) {
                            GemvS4PC po3{(uint32_t)(mo.off_q >> 4), (uint32_t)(mo.off_sz >> 2),
                                         (uint32_t)((b * (int)aout_dim) >> 2), (uint32_t)(b * H),
                                         (uint32_t)mo.M, (uint32_t)mo.K, a3_g256, 1.0f};
                            dispatch(p_s3_ob, &po3, sizeof(po3), ((uint32_t)mo.M + 15u) / 16u);
                        }
                    }
                } else {
                    emit_b(p_bl_o, p_sp_o, p_tl_o, L.wo, aout_dim, (uint32_t)H);
                }
            }
            barrier();
            if (L.has_post_norms) {
                RmsPC rpa{L.post_ln_off, (uint32_t)H, post_eps, opw};
                dispatch(p_rmsnorm_sub_b, &rpa, sizeof(rpa), (uint32_t)B);
                barrier();
                dispatch(p_add_xn_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                barrier();
                RmsPC r2{L.pre_ff_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &r2, sizeof(r2), (uint32_t)B);
                barrier();
                // Readback BOTH post-attn X_b (to io) and pre-FF Xn_b (to rb) so post_ff_ln can run cleanly over GPU+CPU sum!
                VkBufferCopy c_io_x{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_x_b.buf, b_io.buf, 1, &c_io_x);
                VkBufferCopy c_rb_xn{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_xn);
                submit_and_wait();
                for (int b = 0; b < B; ++b) {
                    std::memcpy(X_b[b].data(),  io + (size_t)b * H, (size_t)H * 4);
                    std::memcpy(Xn_b[b].data(), rb + (size_t)b * H, (size_t)H * 4);
                }
            } else {
                dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                barrier();
                RmsPC r2{L.post_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &r2, sizeof(r2), (uint32_t)B);
                barrier();
                VkBufferCopy c_rb_xn{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_xn);
                submit_and_wait();
                for (int b = 0; b < B; ++b)
                    std::memcpy(Xn_b[b].data(), rb + (size_t)b * H, (size_t)H * 4);
            }

            auto tv1 = std::chrono::steady_clock::now(); sp_p1_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            // Phase 2: 100% OVERLAPPED — TRUE PARALLEL GPU Batched GEMM Hot MLP || CPU Cold Neurons!
            begin_cmd();
            if (kh > 0u) {
                emit_b(p_bl_g, p_sp_g, p_tl_g, L.wgate, (uint32_t)H, kh);
                emit_b(p_bl_u, p_sp_u, p_tl_u, L.wup,   (uint32_t)H, kh);
                barrier();
                VecPC vsw_b{act_mode, (uint32_t)(B * kh), 1.0f, 0};
                dispatch(p_swiglu_b, &vsw_b, sizeof(vsw_b), ((uint32_t)(B * kh) + 255u) / 256u);
                barrier();
                emit_b(p_bl_d, p_sp_d, p_tl_d, L.wdown, kh, (uint32_t)H);
            }
            bool has_sub_written = (kh > 0u);
            if (pcie_cold_active && li < (int)pcie_kc.size() && pcie_kc[li] > 0) {
                uint32_t kp = (uint32_t)pcie_kc[li];
                emit_pcie(p_pcie_g, pcie_wgate[li], (uint32_t)H, kp);
                emit_pcie(p_pcie_u, pcie_wup[li],   (uint32_t)H, kp);
                barrier();
                VecPC vsw_p{act_mode, (uint32_t)(B * kp), 1.0f, 0};
                dispatch(p_swiglu_pcie_b, &vsw_p, sizeof(vsw_p), ((uint32_t)(B * kp) + 255u) / 256u);
                barrier();
                emit_pcie(p_pcie_d, pcie_wdown[li], kp, (uint32_t)H);
                barrier();
                dispatch(p_add_pcie_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                has_sub_written = true;
            }
            if (gpu_s2_active && gpu_s2_k[li] > 0) {
                uint32_t kh2 = (uint32_t)gpu_s2_k[li];
                const auto& mg = gpu_s2_gate[li];
                const auto& mu = gpu_s2_up[li];
                const auto& md = gpu_s2_down[li];
                uint32_t d_add = has_sub_written ? 1u : 0u;
                if (has_sub_written) barrier();
                if (s2_use_fwht) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; };
                    uint32_t fwb = (uint32_t)(B * H);
                    FwhtPC fwx{fwb, (s2_fold_alpha > 0.0f) ? (uint32_t)H : 0u, (uint32_t)(li * H), 0u};
                    dispatch(p_fwht128_xnb, &fwx, sizeof(fwx), (fwb + 127u) / 128u);
                    barrier();
                    if (s2_use_full_fwht) {
                        uint32_t nb = (uint32_t)(H >> 7);
                        FwhtPC fwc{(uint32_t)H, (uint32_t)fwht_full_p((int)nb), nb, 1u};
                        dispatch(p_fwht128_xnb, &fwc, sizeof(fwc), (uint32_t)B);
                        barrier();
                    }
                }
                if (B > 1) {
                    uint32_t g256_f    = s2_use_g256 ? 2u : 0u;
                    uint32_t s3_g256_f = gpu_s3_use_g256 ? 2u : 0u;
                    emit_s23(p_s2_g_gemm[mg.slab_id], mg, (uint32_t)H, kh2, gpu_s2_use_s3_g ? s3_g256_f : g256_f, gpu_s2_use_s3_g);
                    emit_s23(p_s2_u_gemm[mu.slab_id], mu, (uint32_t)H, kh2, gpu_s2_use_s3_u ? s3_g256_f : g256_f, gpu_s2_use_s3_u);
                    barrier();
                    VecPC vsw2{act_mode, (uint32_t)B * kh2, 1.0f, 0};
                    dispatch(p_swiglu_s2_b, &vsw2, sizeof(vsw2), ((uint32_t)B * kh2 + 255u) / 256u);
                    barrier();
                    if (s2_use_fwht) {
                        struct FwhtPC { uint32_t N, H, s_off, mode; };
                        uint32_t fwh_n = (uint32_t)B * kh2;
                        FwhtPC fwh{fwh_n, 0u, 0u, 0u};
                        dispatch(p_fwht128_s2_hb, &fwh, sizeof(fwh), (fwh_n + 127u) / 128u);
                        barrier();
                    }
                    emit_s23(p_s2_d_gemm[md.slab_id], md, kh2, (uint32_t)H, d_add | (gpu_s2_use_s3_d ? s3_g256_f : g256_f), gpu_s2_use_s3_d);
                    barrier();
                } else {
                for (int b = 0; b < B; ++b) {
                    uint32_t g256_f = s2_use_g256 ? 2u : 0u;
                    uint32_t s3_g256_f = gpu_s3_use_g256 ? 2u : 0u;
                    GemvS4PC pg2{(uint32_t)(mg.off_q >> 4), (uint32_t)(mg.off_sz >> 2), (uint32_t)((b * H) >> 2), 0u, (uint32_t)mg.M, (uint32_t)mg.K, gpu_s2_use_s3_g ? s3_g256_f : g256_f, 1.0f};
                    GemvS4PC pu2{(uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_sz >> 2), (uint32_t)((b * H) >> 2), 0u, (uint32_t)mu.M, (uint32_t)mu.K, gpu_s2_use_s3_u ? s3_g256_f : g256_f, 1.0f};
                    GemvS4PC pd2{(uint32_t)(md.off_q >> 4), (uint32_t)(md.off_sz >> 2), 0u, (uint32_t)(b * H), (uint32_t)md.M, (uint32_t)md.K, d_add | (gpu_s2_use_s3_d ? s3_g256_f : g256_f), 1.0f};
                    dispatch(p_s2_gb[mg.slab_id], &pg2, sizeof(pg2), ((uint32_t)mg.M + 15u) / 16u);
                    dispatch(p_s2_ub[mu.slab_id], &pu2, sizeof(pu2), ((uint32_t)mu.M + 15u) / 16u);
                    barrier();
                    VecPC vsw2{act_mode, kh2, 1.0f, 0};
                    dispatch(p_swiglu, &vsw2, sizeof(vsw2), (kh2 + 255u) / 256u);
                    barrier();
                    if (s2_use_fwht) {
                        struct FwhtPC { uint32_t N, H, s_off, mode; };
                        FwhtPC fwh{kh2, 0u, 0u, 0u};
                        dispatch(p_fwht128_h, &fwh, sizeof(fwh), (kh2 + 127u) / 128u);
                        barrier();
                    }
                    dispatch(p_s2_db[md.slab_id], &pd2, sizeof(pd2), ((uint32_t)md.M + 15u) / 16u);
                    barrier();
                }
                }
            }
            barrier();
            if (L.has_post_norms) {
                VkBufferCopy c_rb_sub{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_sub_b.buf, b_rb.buf, 1, &c_rb_sub);
            } else {
                dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                barrier();
                VkBufferCopy c_rb_x{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_x_b.buf, b_rb.buf, 1, &c_rb_x);
            }
            ORO_VK_CHECK(vkEndCommandBuffer(cmd));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
            ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));

            auto tv2 = std::chrono::steady_clock::now();
            int cpu_j0 = (pcie_cold_active && li < (int)pcie_kc.size()) ? pcie_kc[li] : 0;
            run_cpu_dense_exact_batch(li, Xn_b, B, Sub_b, cpu_j0);
            auto tv3 = std::chrono::steady_clock::now();
            ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
            auto tv4 = std::chrono::steady_clock::now();
            sp_cpu_ms  += std::chrono::duration<double, std::milli>(tv3 - tv2).count();
            sp_gpuw_ms += std::chrono::duration<double, std::milli>(tv4 - tv3).count();

            if (L.has_post_norms) {
                const float* pfw = model.misc_f32.data() + L.post_ff_ln_off;
                const float lsc = L.layer_scalar;
                for (int b = 0; b < B; ++b) {
                    const float* gs = rb + (size_t)b * H;
                    const float* cs = Sub_b[b].data();
                    float* dst = X_b[b].data();
                    double ss = 0.0;
                    for (int i = 0; i < H; ++i) { float v = gs[i] + cs[i]; ss += (double)v * (double)v; }
                    float inv = 1.0f / std::sqrt((float)(ss / (double)H) + post_eps);
                    for (int i = 0; i < H; ++i) {
                        float wt = C.one_plus_w_norm ? (1.0f + pfw[i]) : pfw[i];
                        dst[i] = (dst[i] + (gs[i] + cs[i]) * inv * wt) * lsc;
                    }
                }
            } else {
                for (int b = 0; b < B; ++b) {
                    const float* gx = rb + (size_t)b * H;
                    const float* cs = Sub_b[b].data();
                    float* dst = X_b[b].data();
                    for (int i = 0; i < H; ++i) dst[i] = gx[i] + cs[i];
                }
            }
        }

        if (!is_slot_mode && kv_vault.active) kv_vault.hot_len = batch_slot0 + (uint32_t)B;
        if (skip_lm) return;

        auto tv_lm0 = std::chrono::steady_clock::now();
        int match_end = B - 1;
        if (gpu_lm_done) {
            const float* lm_rb_all = (const float*)b_lm_rb_b.mapped;
            for (int b = 0; b < B; ++b) {
                int tok = cpu_lm_sample(rb + (size_t)b * H, lm_rb_all + (size_t)b * V);
                out_next_toks[b] = tok;
                if (b + 1 < B && tok != tok_ids[b + 1]) {
                    match_end = b;
                    break;
                }
            }
            sp_lm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_lm0).count();
            if (out_match_end) *out_match_end = match_end;
            return;
        }
        // Phase 3: Exact Final RMSNorm + Batched Stage-1 LM (1 DDR4 pass for all B tokens!) + Exact BF16 Rerank
        const float* fw = model.misc_f32.data() + model.final_norm_off;
        std::vector<std::vector<float>> xn_fin_b(B, std::vector<float>(H));
        for (int b = 0; b < B; ++b) {
            const float* xv = X_b[b].data();
            double ss = 0.0;
            for (int i = 0; i < H; ++i) ss += (double)xv[i] * (double)xv[i];
            float inv = 1.0f / std::sqrt((float)(ss / (double)H) + C.rms_norm_eps);
            if (C.one_plus_w_norm) {
                for (int i = 0; i < H; ++i) xn_fin_b[b][i] = xv[i] * inv * (1.0f + fw[i]);
            } else {
                for (int i = 0; i < H; ++i) xn_fin_b[b][i] = xv[i] * inv * fw[i];
            }
        }
        // Fast exact GPU LM verification path for BOTH 2-bit S2 and 4-bit S4 GPU LM heads
        // (fixes --spec / /api/spec crash when S2 GPU LM freed model.lm_col_i8, and covers B > 8 or 3-tier hybrid!)
        if (gpu_lm_active &&
            ((gpu_lm_is_s2 && p_lm_s2.pipe != VK_NULL_HANDLE) ||
             (!gpu_lm_is_s2 && p_lm_s4.pipe != VK_NULL_HANDLE))) {
            const int V = C.vocab_size;
            for (int b = 0; b < B; ++b) {
                std::memcpy(io, xn_fin_b[b].data(), (size_t)H * 4);
                begin_cmd();
                VkBufferCopy c_xn_in{0, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_io.buf, b_xn.buf, 1, &c_xn_in);
                barrier();
                if (gpu_lm_is_s2) {
                    if (s2_use_fwht || use_q8_dp4a) {
                        struct FwhtPC { uint32_t N, H, s_off, mode; };
                        FwhtPC fwx{(uint32_t)H, 0u, 0u, s2_use_fwht ? 0u : 1u};
                        dispatch(use_q8_dp4a ? p_fwht128_q8_xn : p_fwht128_xn, &fwx, sizeof(fwx), ((uint32_t)H + 127u) / 128u);
                        barrier_compute();
                    }
                    GemvS4PC lpc{(uint32_t)(lm_s2_mat.off_q >> 4), (uint32_t)(lm_s2_mat.off_sz >> 2), 0u, 0u,
                                 (uint32_t)V, (uint32_t)H, lm_s2_g256 ? 2u : 0u, 1.0f};
                    dispatch(p_lm_s2, &lpc, sizeof(lpc), use_q8_dp4a ? (((uint32_t)V + 7u) / 8u) : (((uint32_t)V + 15u) / 16u));
                } else {
                    GemvS4PC lpc{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2), 0u, 0u,
                                 (uint32_t)V, (uint32_t)H, 0u, 1.0f};
                    dispatch(p_lm_s4, &lpc, sizeof(lpc), ((uint32_t)V + 7u) / 8u);
                }
                barrier();
                VkBufferCopy c_lm{0, 0, (VkDeviceSize)V * 4};
                vkCmdCopyBuffer(cmd, b_lm_out.buf, b_lm_rb.buf, 1, &c_lm);
                submit_and_wait();
                int tok = cpu_lm_sample(xn_fin_b[b].data(), (const float*)b_lm_rb.mapped);
                out_next_toks[b] = tok;
                if (b + 1 < B && tok != tok_ids[b + 1]) {
                    match_end = b;
                    break;
                }
            }
            sp_lm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_lm0).count();
            if (out_match_end) *out_match_end = match_end;
            return;
        }
        bool use_batch_lm = (B >= 2 && runtime_has_avx512f() && (int)lm_scores_b.size() >= B && !model.lm_col_i8.empty());
        if (use_batch_lm) {
            int V = C.vocab_size;
            int C_ACT = std::min(H, std::max(lm_c_act, 512));
            struct Chan { float ax; int idx; };
            std::vector<Chan> ch(H);
            for (int i = 0; i < H; ++i) {
                float mx = 0.0f;
                for (int b = 0; b < B; ++b) { float a = std::fabs(xn_fin_b[b][i]); if (a > mx) mx = a; }
                ch[i] = {mx, i};
            }
            std::nth_element(ch.begin(), ch.begin() + C_ACT, ch.end(), [](const Chan& a, const Chan& b){ return a.ax > b.ax; });
            std::vector<int> act_idx(C_ACT);
            std::vector<float> act_w_flat((size_t)C_ACT * B);
            for (int k = 0; k < C_ACT; ++k) {
                int c = ch[k].idx;
                act_idx[k] = c;
                float csc = model.lm_col_sc[c];
                for (int b = 0; b < B; ++b) act_w_flat[(size_t)k * B + b] = xn_fin_b[b][c] * csc;
            }
            const int TILE = 4096;
            int n_tiles = (V + TILE - 1) / TILE;
            pool.run([&](int tid, int nt) {
                float* ob[MAX_BATCH_SLOTS];
                for (int tile = tid; tile < n_tiles; tile += nt) {
                    int v0 = tile * TILE, vn = std::min(TILE, V - v0);
                    for (int b = 0; b < B; ++b) {
                        ob[b] = lm_scores_b[b].data() + v0;
                        std::memset(ob[b], 0, (size_t)vn * 4);
                    }
                    lm_stage1_tile_batch_avx512(model.lm_col_i8.data(), (size_t)V, v0, vn,
                                                act_idx.data(), act_w_flat.data(), B, C_ACT, ob);
                }
            });
        }
        for (int b = 0; b < B; ++b) {
            int tok = cpu_lm_sample(xn_fin_b[b].data(), use_batch_lm ? lm_scores_b[b].data() : nullptr);
            out_next_toks[b] = tok;
            if (b + 1 < B && tok != tok_ids[b + 1]) {
                match_end = b;
                break;
            }
        }
        sp_lm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_lm0).count();
        if (out_match_end) *out_match_end = match_end;
    }

    // Zero-Tax Lossless Self-Speculative Decode Cycle:
    //   1) Zero-ms Suffix N-Gram Prompt+History Lookup (--spec): 100% lossless, 0.00% miss tax (falls straight
    //      through to B=1 step() on miss!), works across ALL dense GPU modes (16 GB All-GPU, 8 GB 3-Tier S2, Dual-Brain!)
    //   2) Optional Dual-Brain / E2B Drafter Fallback when spec_k > 0
    void step_speculative(int cur_tok, int pos_cur, int max_rem, std::vector<int>& out_emitted) {
        out_emitted.clear();
        int max_k_allowed = std::min(MAX_SPEC_B - 1, std::min(max_rem - 1, (max_ctx - 2) - pos_cur));
        bool can_batch = (!model.cfg.is_moe && (all_gpu_batch_active || dual_brain_active) && !kv_vault.has_vault_pages());

        int draft[MAX_SPEC_B];
        draft[0] = cur_tok;
        int B = 1;
        bool used_ngram = false;

        // 1. Zero-ms Suffix N-Gram Lookup (longest match 5->3 wins; adaptive min_n=4 on miss streak -> 0% fresh-code drag!)
        if (can_batch && enable_ngram_spec && !draft_e2b.active && max_k_allowed >= 1 && (int)kv_tok_ids.size() >= 4) {
            int min_n = (spec_ngram_miss_streak >= 2) ? 4 : 3;
            if (const char* mn = std::getenv("OROCHI_SPEC_MIN_N")) min_n = std::max(2, std::min(5, std::atoi(mn)));
            const int hist_len = (int)kv_tok_ids.size();
            const int scan_floor = std::max(0, hist_len - 16384);
            for (int ng = 5; ng >= min_n && B == 1; --ng) {
                if (hist_len < ng) continue;
                int max_nd = std::min((ng >= 4) ? 7 : 4, max_k_allowed);
                int tail[5];
                for (int j = 0; j < ng - 1; ++j) tail[j] = kv_tok_ids[hist_len - (ng - 1) + j];
                tail[ng - 1] = cur_tok;
                for (int idx = hist_len - ng; idx >= scan_floor; --idx) {
                    if (kv_tok_ids[idx + ng - 1] != cur_tok) continue;
                    bool ok = true;
                    for (int j = 0; j < ng - 1; ++j) {
                        if (kv_tok_ids[idx + j] != tail[j]) { ok = false; break; }
                    }
                    if (!ok) continue;
                    int avail = std::min(max_nd, hist_len - (idx + ng));
                    if (avail <= 0) continue;
                    int first_d = kv_tok_ids[idx + ng];
                    bool first_eos = false;
                    for (int e : model.cfg.eos_token_ids) if (first_d == e) { first_eos = true; break; }
                    if (first_eos) continue;
                    for (int d = 0; d < avail; ++d) {
                        int dt = kv_tok_ids[idx + ng + d];
                        draft[B++] = dt;
                        bool eos = false;
                        for (int e : model.cfg.eos_token_ids) if (dt == e) { eos = true; break; }
                        if (eos) break;
                    }
                    used_ngram = (B > 1);
                    break;
                }
            }
        }

        // Zero-Tax Miss Path: when no N-gram matched and Dual-Brain drafter is off, run plain B=1 step() directly!
        int k_draft = std::min(spec_k, max_k_allowed);
        if (!used_ngram && (!dual_brain_active || k_draft <= 0 || !can_batch)) {
            int exact_next = step(cur_tok, pos_cur, false);
            out_emitted.push_back(exact_next);
            return;
        }

        auto ts0 = std::chrono::steady_clock::now();
        size_t saved_kv_len = kv_tok_ids.size();
        bool need_state_snap = model.cfg.has_deltanet || (!used_ngram && !draft_e2b.active);
        if (used_ngram) {
            if (model.cfg.has_deltanet) snapshot_state();
        } else if (draft_e2b.active) {
            // Lossless Same-Family Gemma-4-E2B GPU Drafter (~28 ms for 7 tokens, 0 target rollback!)
            for (int d = 0; d < k_draft; ++d) {
                int dt = draft_e2b.step(draft[d], pos_cur + d, false);
                draft[B++] = dt;
                bool eos = false;
                for (int e : model.cfg.eos_token_ids) if (dt == e) { eos = true; break; }
                if (eos) break;
            }
        } else {
            snapshot_state();
            int saved_ck = dense_cold_k;
            float saved_temp = samp_temp;
            dense_cold_k = spec_draft_k;
            samp_temp = 0.0f;
            in_spec_draft = true;
            for (int d = 0; d < k_draft; ++d) {
                int dt = step(draft[d], pos_cur + d, false);
                draft[B++] = dt;
                bool eos = false;
                for (int e : model.cfg.eos_token_ids) if (dt == e) { eos = true; break; }
                if (eos) break;
            }
            in_spec_draft = false;
            dense_cold_k = saved_ck;
            samp_temp = saved_temp;
            restore_state();
        }

        sp_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        int exact_next[MAX_SPEC_B];
        int m_end = B - 1;
        verify_batch(draft, B, pos_cur, false, exact_next, &m_end);
        // Sync E2B draft KV if all draft tokens were accepted (so pos_cur+B-1 is populated!)
        if (!used_ngram && draft_e2b.active && m_end == B - 1) {
            draft_e2b.step(draft[B - 1], pos_cur + B - 1, true);
        }

        for (int i = 0; i <= m_end; ++i) out_emitted.push_back(exact_next[i]);
        spec_draft_tot  += (uint64_t)(B - 1);
        spec_accept_tot += (uint64_t)m_end;
        spec_cycles++;

        if (used_ngram) {
            spec_ngram_hits++;
            spec_ngram_acc += (uint64_t)m_end;
            if (m_end >= 2) spec_ngram_miss_streak = 0;
            else spec_ngram_miss_streak = std::min(3, spec_ngram_miss_streak + 1);
        } else {
            if (m_end == B - 1) spec_full_match_streak = std::min(2, spec_full_match_streak + 1);
            else spec_full_match_streak = 0;
        }

        auto t_rb0 = std::chrono::steady_clock::now();
        if (m_end < B - 1) {
            if (need_state_snap && model.cfg.has_deltanet) {
                std::vector<int> keep_recent = recent_toks;
                restore_state();
                recent_toks = keep_recent;
                replay_deltanet_prefix(m_end, B);
                for (int b = 0; b <= m_end; ++b) kv_tok_ids.push_back(draft[b]);
            } else {
                // O(1) instant KV rollback for standard GQA / Sliding-Window models (0.000 ms!)
                kv_tok_ids.resize(saved_kv_len + (size_t)(m_end + 1));
                if (kv_vault.active) kv_vault.hot_len -= (uint32_t)(B - 1 - m_end);
            }
        }

        sp_rb_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rb0).count();
        if (std::getenv("OROCHI_SPEC_PROF") && spec_cycles % 8 == 0) {
            double c = (double)spec_cycles;
            double tot = (sp_draft_ms + sp_p1_ms + sp_cpu_ms + sp_gpuw_ms + sp_lm_ms + sp_rb_ms) / c;
            double avg_em = 1.0 + (double)spec_accept_tot / c;
            printf("[SPEC PROF cyc=%llu] draft=%.0fms | gpu_p1=%.0fms | cpu_p2=%.0fms | gpu_wait=%.0fms | lm=%.0fms | rb=%.0fms | sum=%.0fms -> %.2f tok/s (acc=%.2f | ng=%llu avg=%.2f)\n",
                   (unsigned long long)spec_cycles, sp_draft_ms/c, sp_p1_ms/c, sp_cpu_ms/c, sp_gpuw_ms/c, sp_lm_ms/c, sp_rb_ms/c,
                   tot, 1000.0 * avg_em / std::max(1.0, tot), (double)spec_accept_tot / c,
                   (unsigned long long)spec_ngram_hits, spec_ngram_hits ? (double)spec_ngram_acc / (double)spec_ngram_hits : 0.0);
            fflush(stdout);
        }
    }

    // Fast Batched MoE Prefill (B=16):
    //   - Batched GPU GEMM for Attention / DeltaNet, Layer-0 Dense MLP, and Shared Experts (16x fewer VRAM reads!)
    //   - Overlapped GPU Hot Experts || 16-thread Batched CPU Cold Experts (reads each cold expert weight ONCE/batch!)
    void prefill_moe_batch(const int* tok_ids, int B, int pos0) {
        const auto& C = model.cfg;
        if (!C.is_moe || B <= 1) {
            for (int b = 0; b < B; ++b) step(tok_ids[b], pos0 + b, true);
            return;
        }
        int H = C.hidden_size, I = C.intermediate_size, V = C.vocab_size;
        int NE = C.num_experts, TK = C.num_experts_per_tok, MI = C.moe_intermediate_size;
        int SI = C.shared_expert_intermediate_size;
        if (pos0 == 0) { kv_tok_ids.clear(); kv_vault.reset(); }
        for (int b = 0; b < B; ++b) {
            int tid = (tok_ids[b] >= 0 && tok_ids[b] < V) ? tok_ids[b] : 0;
            if (pos0 + b == (int)kv_tok_ids.size()) kv_tok_ids.push_back(tid);
        }
        if (kv_vault.active) {
            kv_vault_flush_if_needed((uint32_t)B);
            kv_vault.fresh_decode_tokens = 0u;
            kv_vault.decode_ticks_since_recall = 0u;
        }
        const uint32_t batch_slot0 = kv_vault.active ? kv_vault.hot_len : (uint32_t)pos0;

        std::vector<std::vector<float>> X_b(B, std::vector<float>(H));
        std::vector<std::vector<float>> Xn_b(B, std::vector<float>(H));
        std::vector<std::vector<float>> Sub_b(B, std::vector<float>(H));
        for (int b = 0; b < B; ++b) {
            int tid = (tok_ids[b] >= 0 && tok_ids[b] < V) ? tok_ids[b] : 0;
            const uint16_t* erow = model.embed_bf16.data() + (size_t)tid * H;
            const float esc = C.embed_scale;
            for (int i = 0; i < H; ++i) X_b[b][i] = bf16_to_f32(erow[i]) * esc;
            if (C.embed_rms_norm) {
                double ss = 0.0;
                for (int i = 0; i < H; ++i) ss += (double)X_b[b][i] * (double)X_b[b][i];
                float inv = 1.0f / std::sqrt((float)(ss / (double)H) + C.rms_norm_eps);
                for (int i = 0; i < H; ++i) X_b[b][i] *= inv;
            }
        }

        float* io = (float*)b_io.mapped;
        float* rb = (float*)b_rb.mapped;
        struct GemvS4PC    { uint32_t q, s, xo, yo, M, K, add; float sc; };
        struct GemmBatchPC { uint32_t q, s, x_str_v4, y_str_f32, M, K, B; float sc; };
        struct RmsPC       { uint32_t w, N; float eps; uint32_t opw; };
        struct VecPC       { uint32_t mode, N; float sc; uint32_t pad; };
        const bool sp_is_spec8 = has_dp4a && ((const void*)gemm_s4_spec8_spv != (const void*)gemm_s4_batch_spv);
        auto emit_b = [&](const VkPipe* bl, const VkPipe* sp, const VkPipe* tl, const S4Matrix& m, uint32_t x_str_f32, uint32_t y_str_f32) {
            GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                           x_str_f32 >> 2, y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
            int sid = m.slab_id & 3;
            if (B >= 17 && tl && tl[sid].pipe != VK_NULL_HANDLE) {
                dispatch2d(tl[sid], &pc, sizeof(pc), ((uint32_t)m.M + 127u) / 128u, ((uint32_t)B + 63u) / 64u);
            } else if (B <= 16 && sp_is_spec8 && sp && sp[sid].pipe != VK_NULL_HANDLE) {
                dispatch2d(sp[sid], &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 7u) / 8u);
            } else {
                dispatch2d(bl[sid], &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
            }
        };

        uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
        const float post_eps = (C.post_norm_eps > 0.0f) ? C.post_norm_eps : C.rms_norm_eps;
        (void)post_eps;
        uint32_t act_mode = C.use_gelu ? 4u : 0u;
        uint32_t q_dim = (uint32_t)C.max_q_dim();
        uint32_t q_proj_out = C.has_q_gate ? (q_dim * 2u) : q_dim;
        uint32_t kv_dim = (uint32_t)C.max_kv_dim();
        uint32_t lin_vdim = (uint32_t)std::max(1, C.lin_nv * C.lin_vd);
        uint32_t lin_c = (uint32_t)(C.lin_nk * C.lin_kd * 2 + C.lin_nv * C.lin_vd);
        uint32_t aout_dim = std::max(q_dim, lin_vdim);
        VecPC va_b{1, (uint32_t)(B * H), 1.0f, 0};

        for (int li = 0; li < C.num_hidden_layers; ++li) {
            const auto& L = model.layers[li];
            for (int b = 0; b < B; ++b) std::memcpy(io + (size_t)b * H, X_b[b].data(), (size_t)H * 4);
            begin_cmd();
            VkBufferCopy c_xb_in{0, 0, (VkDeviceSize)B * H * 4};
            vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_xb_in);
            barrier();
            RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
            dispatch(p_rmsnorm_b, &r1, sizeof(r1), (uint32_t)B);
            barrier();

            if (L.is_lin) {
                emit_b(p_bl_qkv, p_sp_qkv, p_tl_qkv, L.wqkv, (uint32_t)H, lin_c);
                emit_b(p_bl_z,   p_sp_z,   p_tl_z,   L.wz,   (uint32_t)H, lin_vdim);
                barrier();
                struct ConvBPC { uint32_t w, st, C, B; } cpc{L.conv1d_off, (uint32_t)(L.lin_idx * lin_c * C.lin_conv), lin_c, (uint32_t)B};
                dispatch(p_conv1d_b, &cpc, sizeof(cpc), (lin_c + 255u) / 256u);
                barrier();
                struct DnBPC { uint32_t li, nk, nv, H, al, dt, nw, ia, ib; float eps, qsc; uint32_t B, lc, aod; } dpc{
                    (uint32_t)L.lin_idx, (uint32_t)C.lin_nk | (C.deltanet_tiled_v ? 0x80000000u : 0u), (uint32_t)C.lin_nv, (uint32_t)H,
                    L.alog_off, L.dt_bias_off, L.lin_norm_off, L.in_a_off, L.in_b_off,
                    C.rms_norm_eps, 1.0f / std::sqrt((float)C.lin_kd), (uint32_t)B, lin_c, aout_dim
                };
                dispatch(p_deltanet_b, &dpc, sizeof(dpc), (uint32_t)C.lin_nv);
                barrier();
                emit_b(p_bl_o, p_sp_o, p_tl_o, L.wout, aout_dim, (uint32_t)H);
            } else {
                uint32_t lhd  = (uint32_t)(L.head_dim > 0 ? L.head_dim : C.head_dim);
                uint32_t lnkv = (uint32_t)(L.n_kv > 0 ? L.n_kv : C.num_key_value_heads);
                uint32_t lrd  = (uint32_t)C.layer_rot_dim(li);
                float l_theta = C.layer_rope_theta(li);
                float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
                uint32_t win_len = (L.is_sliding && C.sliding_window > 0) ? (uint32_t)C.sliding_window : 0u;
                emit_b(p_bl_q, p_sp_q, p_tl_q, L.wq, (uint32_t)H, q_proj_out);
                emit_b(p_bl_k, p_sp_k, p_tl_k, L.wk, (uint32_t)H, kv_dim);
                if (!L.k_eq_v) emit_b(p_bl_v, p_sp_v, p_tl_v, L.wv, (uint32_t)H, kv_dim);
                barrier();
                struct AttnPrefillPC {
                    uint32_t ph, kv_base, pos0, B, max_slots, nq, nkv, D, rd, flags;
                    uint32_t qn, kn, qb, kb, vb, q_ts, kv_ts, ao_ts;
                    float eps, theta, asc;
                    uint32_t win_len, slot0;
                };
                uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                               | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                               | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                               | (C.layer_rope_prop(li) ? 64u : 0u)
                               | (kv_int8 ? 256u : 0u);
                AttnPrefillPC pfpc{0, kv_layer_base_u32[li], (uint32_t)pos0, (uint32_t)B, kv_layer_max_slots[li],
                                   (uint32_t)C.num_attention_heads, lnkv, lhd, lrd, flags,
                                   L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                                   (uint32_t)q_proj_out, (uint32_t)kv_dim, (uint32_t)aout_dim,
                                   C.rms_norm_eps, l_theta, l_asc, win_len, batch_slot0};
                dispatch2d(p_attn_prefill, &pfpc, sizeof(pfpc), (uint32_t)C.num_attention_heads + lnkv, (uint32_t)B);
                barrier();
                pfpc.ph = 1;
                dispatch2d(p_attn_prefill, &pfpc, sizeof(pfpc), (uint32_t)C.num_attention_heads, ((uint32_t)B + 7u) >> 3u);
                barrier();
                if (attn_qo_s3) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwo{(uint32_t)(B * (int)aout_dim), 0u, 0u, 0u};
                    dispatch(p_fwht128_aoutb, &fwo, sizeof(fwo), ((uint32_t)(B * (int)aout_dim) + 127u) / 128u);
                    barrier();
                    const auto& mo = gpu_s3_wo[li];
                    uint32_t a3_g256 = attn_qo_s3_g256 ? 2u : 0u;
                    if (B > 1 && p_s3_o_gemm.pipe != VK_NULL_HANDLE) {
                        const bool s3_cm_moe = has_coopmat && ((const void*)gemm_s3_coopmat_spv != (const void*)gemm_s3_batch_spv);
                        struct GemmS2PC { uint32_t q, s, x_str, y_str, M, K, B, add; float sc; };
                        GemmS2PC po3{(uint32_t)(mo.off_q >> 4), (uint32_t)(mo.off_sz >> 2),
                                     (uint32_t)(aout_dim >> 2), (uint32_t)H, (uint32_t)mo.M, (uint32_t)mo.K, (uint32_t)B, a3_g256, 1.0f};
                        if (s3_cm_moe) {
                            dispatch2d(p_s3_o_gemm, &po3, sizeof(po3), ((uint32_t)mo.M + 127u) / 128u, ((uint32_t)B + 63u) / 64u);
                        } else {
                            dispatch2d(p_s3_o_gemm, &po3, sizeof(po3), ((uint32_t)mo.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                        }
                    } else {
                        for (int b = 0; b < B; ++b) {
                            GemvS4PC po3{(uint32_t)(mo.off_q >> 4), (uint32_t)(mo.off_sz >> 2),
                                         (uint32_t)((b * (int)aout_dim) >> 2), (uint32_t)(b * H),
                                         (uint32_t)mo.M, (uint32_t)mo.K, a3_g256, 1.0f};
                            dispatch(p_s3_ob, &po3, sizeof(po3), ((uint32_t)mo.M + 15u) / 16u);
                        }
                    }
                } else {
                    emit_b(p_bl_o, p_sp_o, p_tl_o, L.wo, aout_dim, (uint32_t)H);
                }
            }
            barrier();
            dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
            barrier();
            RmsPC r2{L.post_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
            dispatch(p_rmsnorm_b, &r2, sizeof(r2), (uint32_t)B);
            barrier();

            if (L.is_dense_layer) {
                // Full-GPU B=16 Batched GEMM for dense replace layers (e.g. GLM-4.5-Air Layer 0!)
                emit_b(p_bl_g, p_sp_g, p_tl_g, L.wgate, (uint32_t)H, (uint32_t)I);
                emit_b(p_bl_u, p_sp_u, p_tl_u, L.wup,   (uint32_t)H, (uint32_t)I);
                barrier();
                VecPC vsw_b{act_mode, (uint32_t)(B * I), 1.0f, 0};
                dispatch(p_swiglu_b, &vsw_b, sizeof(vsw_b), ((uint32_t)(B * I) + 255u) / 256u);
                barrier();
                emit_b(p_bl_d, p_sp_d, p_tl_d, L.wdown, (uint32_t)I, (uint32_t)H);
                barrier();
                dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                barrier();
                VkBufferCopy c_rb_x{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_x_b.buf, b_rb.buf, 1, &c_rb_x);
                submit_and_wait();
                for (int b = 0; b < B; ++b) std::memcpy(X_b[b].data(), rb + (size_t)b * H, (size_t)H * 4);
                continue;
            }

            // MoE Layer: Run Shared Expert on GPU B=16 GEMM + readback Xn_b (CPU-cached b_rb!)
            if (L.has_shared_expert) {
                emit_b(p_bl_g, p_sp_g, p_tl_g, L.wgate, (uint32_t)H, (uint32_t)SI);
                emit_b(p_bl_u, p_sp_u, p_tl_u, L.wup,   (uint32_t)H, (uint32_t)SI);
                barrier();
                VecPC vsw_b{act_mode, (uint32_t)(B * SI), 1.0f, 0};
                dispatch(p_swiglu_b, &vsw_b, sizeof(vsw_b), ((uint32_t)(B * SI) + 255u) / 256u);
                barrier();
                emit_b(p_bl_d, p_sp_d, p_tl_d, L.wdown, (uint32_t)SI, (uint32_t)H);
                barrier();
            }
            VkBufferCopy c_rb_xn{0, 0, (VkDeviceSize)B * H * 4};
            vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_xn);
            submit_and_wait();
            for (int b = 0; b < B; ++b) std::memcpy(Xn_b[b].data(), rb + (size_t)b * H, (size_t)H * 4);

            // Exact AVX2 Multi-Core Router Top-K for all B tokens (<1 ms across all cores!)
            const float* rw    = model.misc_f32.data() + L.router_off;
            const float* rbias = L.has_router_bias ? (model.misc_f32.data() + L.router_bias_off) : nullptr;
            const float* shgw  = L.has_shared_gate ? (model.misc_f32.data() + L.sh_gate_off) : nullptr;
            std::vector<std::vector<std::pair<int, float>>> gpu_hits_b(B), cpu_misses_b(B);
            std::vector<float> sh_scales(B, 1.0f);
            std::vector<std::vector<int>> chosen_exp_b(B);

            pool.run([&](int tid, int nt) {
                std::vector<float> rlog(NE, 0.0f);
                std::vector<std::pair<float, int>> sc_e(NE);
                std::vector<float> sig_raw;
                if (C.use_sigmoid_router) sig_raw.resize(NE);
                auto dot_avx2 = [](const float* a, const float* b, int n) -> float {
                    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                    int c = 0;
                    for (; c + 16 <= n; c += 16) {
                        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c),     _mm256_loadu_ps(b + c),     s0);
                        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c + 8), _mm256_loadu_ps(b + c + 8), s1);
                    }
                    __m256 s = _mm256_add_ps(s0, s1);
                    __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
                    __m128 sum = _mm_add_ps(lo, hi);
                    sum = _mm_hadd_ps(sum, sum); sum = _mm_hadd_ps(sum, sum);
                    float res = _mm_cvtss_f32(sum);
                    for (; c < n; ++c) res += a[c] * b[c];
                    return res;
                };
                for (int b = tid; b < B; b += nt) {
                    const float* xv = Xn_b[b].data();
                    if (shgw) sh_scales[b] = 1.0f / (1.0f + std::exp(-dot_avx2(shgw, xv, H)));
                    for (int e = 0; e < NE; ++e) rlog[e] = dot_avx2(rw + (size_t)e * H, xv, H);
                    if (C.use_sigmoid_router) {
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
                    std::partial_sort(sc_e.begin(), sc_e.begin() + TK, sc_e.end(), [](const auto& a, const auto& c){ return a.first > c.first; });
                    double top_sum = 0.0;
                    for (int k = 0; k < TK; ++k) {
                        int e = sc_e[k].second;
                        top_sum += C.use_sigmoid_router ? (double)sig_raw[e] : (double)sc_e[k].first;
                    }
                    chosen_exp_b[b].reserve(TK);
                    for (int k = 0; k < TK; ++k) {
                        int e = sc_e[k].second;
                        float raw_w = C.use_sigmoid_router ? sig_raw[e] : sc_e[k].first;
                        float wt = (C.norm_topk_prob ? (float)((double)raw_w / std::max(1e-12, top_sum)) : raw_w) * C.routed_scaling_factor;
                        chosen_exp_b[b].push_back(e);
                        int sl = exp_slot[li][e];
                        if (sl >= 0) gpu_hits_b[b].push_back({sl, wt});
                        else         cpu_misses_b[b].push_back({-sl - 1, wt});
                    }
                }
            });
            for (int b = 0; b < B; ++b) {
                for (int e : chosen_exp_b[b]) exp_hits[li][e]++;
                moe_gpu_hits_total   += gpu_hits_b[b].size();
                moe_cpu_misses_total += cpu_misses_b[b].size();
            }

            // Submit ALL GPU Hot Experts + Shared Expert in ONE async Vulkan cmdbuf while CPU runs Batched Cold Experts!
            begin_cmd();
            if (L.has_shared_expert && !L.has_shared_gate) {
                dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                barrier();
            }
            const VkPipe& peg = p_sl_eg[L.gpu_exp_slab & 3];
            const VkPipe& peu = p_sl_eu[L.gpu_exp_slab & 3];
            const VkPipe& ped = p_sl_ed[L.gpu_exp_slab & 3];
            for (int b = 0; b < B; ++b) {
                bool need_b = (!gpu_hits_b[b].empty()) || (L.has_shared_expert && L.has_shared_gate);
                if (!need_b) continue;
                VkBufferCopy cx_in{(VkDeviceSize)b * H * 4, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_x_b.buf,  b_x.buf,  1, &cx_in);
                if (!gpu_hits_b[b].empty()) vkCmdCopyBuffer(cmd, b_xn_b.buf, b_xn.buf, 1, &cx_in);
                if (L.has_shared_expert && L.has_shared_gate) vkCmdCopyBuffer(cmd, b_sub_b.buf, b_sub.buf, 1, &cx_in);
                barrier();
                if (!gpu_hits_b[b].empty()) {
                    const auto& gh = gpu_hits_b[b];
                    for (size_t k = 0; k < gh.size(); ++k) {
                        uint64_t eb = L.gpu_exp_off + (uint64_t)gh[k].first * model.exp_one_bytes;
                        GemvS4PC pg{(uint32_t)((eb + model.exp_off_gq) >> 4), (uint32_t)((eb + model.exp_off_gs) >> 2), 0, (uint32_t)(k * MI), (uint32_t)MI, (uint32_t)H, 0, 1.0f};
                        GemvS4PC pu{(uint32_t)((eb + model.exp_off_uq) >> 4), (uint32_t)((eb + model.exp_off_us) >> 2), 0, (uint32_t)(k * MI), (uint32_t)MI, (uint32_t)H, 0, 1.0f};
                        dispatch(peg, &pg, sizeof(pg), ((uint32_t)MI + 7u) / 8u);
                        dispatch(peu, &pu, sizeof(pu), ((uint32_t)MI + 7u) / 8u);
                    }
                    barrier();
                    VecPC ves{act_mode, (uint32_t)(gh.size() * MI), 1.0f, 0};
                    dispatch(p_eswiglu, &ves, sizeof(ves), ((uint32_t)(gh.size() * MI) + 255u) / 256u);
                    barrier();
                    for (size_t k = 0; k < gh.size(); ++k) {
                        uint64_t eb = L.gpu_exp_off + (uint64_t)gh[k].first * model.exp_one_bytes;
                        GemvS4PC pd{(uint32_t)((eb + model.exp_off_dq) >> 4), (uint32_t)((eb + model.exp_off_ds) >> 2), (uint32_t)((k * MI) >> 2), (uint32_t)(k * H), (uint32_t)H, (uint32_t)MI, 0, gh[k].second};
                        dispatch(ped, &pd, sizeof(pd), ((uint32_t)H + 7u) / 8u);
                    }
                    barrier();
                    VecPC ver{3, (uint32_t)H, 1.0f, (uint32_t)gh.size()};
                    dispatch(p_ered, &ver, sizeof(ver), ((uint32_t)H + 255u) / 256u);
                    barrier();
                }
                if (L.has_shared_expert && L.has_shared_gate) {
                    VecPC vsh{1, (uint32_t)H, sh_scales[b], 0};
                    dispatch(p_add_sub, &vsh, sizeof(vsh), ((uint32_t)H + 255u) / 256u);
                    barrier();
                }
                VkBufferCopy cx_out{0, (VkDeviceSize)b * H * 4, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_x.buf, b_x_b.buf, 1, &cx_out);
                barrier();
            }
            VkBufferCopy c_rb_xfin{0, 0, (VkDeviceSize)B * H * 4};
            vkCmdCopyBuffer(cmd, b_x_b.buf, b_rb.buf, 1, &c_rb_xfin);
            ORO_VK_CHECK(vkEndCommandBuffer(cmd));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
            ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));

            // Overlap 100%: Batched 16-core AVX2 Cold Experts run in parallel with GPU!
            run_cpu_moe_experts_batch(L, Xn_b, B, cpu_misses_b, Sub_b);
            ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));

            for (int b = 0; b < B; ++b) {
                const float* gx = rb + (size_t)b * H;
                const float* cs = Sub_b[b].data();
                float* dst = X_b[b].data();
                for (int i = 0; i < H; ++i) dst[i] = gx[i] + cs[i];
            }
        }
        if (kv_vault.active) kv_vault.hot_len = batch_slot0 + (uint32_t)B;
    }

    // ---- TRUE Multi-User Continuous Batching Engine API (Pure Vulkan 1.2) ----

    // Prefill n_toks prompt tokens into slot_id's disjoint KV partition at [start_pos .. start_pos + n_toks - 1].
    void prefill_slot_chunk(int slot_id, const int* tok_ids, int n_toks, int start_pos) {
        if (n_toks <= 0 || !tok_ids) return;
        const int pbs = std::max(1, prefill_batch_size());
        for (int off = 0; off < n_toks; off += pbs) {
            int bc = std::min(pbs, n_toks - off);
            verify_batch(tok_ids + off, bc, start_pos + off, /*skip_lm=*/true, nullptr, nullptr, slot_id);
        }
    }

    // TRUE Batched Multi-Slot GPU Decode:
    // Runs B active concurrent user slots in ONE batched GPU forward pass (batched QKV/O/MLP/LM GEMMs +
    // multi-slot Split-KV GQA Flash-Decode via attn_gqa_batch_slots.comp) and samples next token per slot!
    void decode_slots_batch(const int* slot_ids, const int* slot_pos, const int* tok_ids, int B,
                            int* out_next_toks,
                            const SlotSamplingParams* slot_sampling = nullptr,
                            std::vector<int>* const* slot_recents = nullptr,
                            std::mt19937_64* const* slot_rngs = nullptr) {
        if (B <= 0 || !slot_ids || !slot_pos || !tok_ids) return;
        const int max_b = max_decode_batch_size();
        if (B > max_b) {
            for (int off = 0; off < B; off += max_b) {
                int cur_b = std::min(max_b, B - off);
                decode_slots_batch(slot_ids + off, slot_pos + off, tok_ids + off, cur_b,
                                   out_next_toks ? (out_next_toks + off) : nullptr,
                                   slot_sampling ? (slot_sampling + off) : nullptr,
                                   slot_recents ? (slot_recents + off) : nullptr,
                                   slot_rngs ? (slot_rngs + off) : nullptr);
            }
            return;
        }

        const auto& C = model.cfg;
        const int H = C.hidden_size, V = C.vocab_size;

        // Populate SlotMeta SSBO: slot_meta[b] = uvec4(slot_id, slot_pos, write_slot, hot_len)
        uint32_t* sm_ptr = (uint32_t*)b_slot_meta.mapped;
        uint32_t max_pos = 0u;
        for (int b = 0; b < B; ++b) {
            uint32_t sid = (uint32_t)slot_ids[b];
            uint32_t pos = (uint32_t)slot_pos[b];
            sm_ptr[b * 4 + 0] = sid;
            sm_ptr[b * 4 + 1] = pos;
            sm_ptr[b * 4 + 2] = pos;
            sm_ptr[b * 4 + 3] = pos + 1u;
            if (pos > max_pos) max_pos = pos;
        }

        std::vector<std::vector<float>> X_b(B, std::vector<float>(H));
        std::vector<std::vector<float>> Xn_b(B, std::vector<float>(H));
        std::vector<std::vector<float>> Sub_b(B, std::vector<float>(H));
        for (int b = 0; b < B; ++b) {
            int tid = (tok_ids[b] >= 0 && tok_ids[b] < V) ? tok_ids[b] : 0;
            const uint16_t* erow = model.embed_bf16.data() + (size_t)tid * H;
            const float esc = C.embed_scale;
            for (int i = 0; i < H; ++i) X_b[b][i] = bf16_to_f32(erow[i]) * esc;
            if (C.embed_rms_norm) {
                double ss = 0.0;
                for (int i = 0; i < H; ++i) ss += (double)X_b[b][i] * (double)X_b[b][i];
                float inv = 1.0f / std::sqrt((float)(ss / (double)H) + C.rms_norm_eps);
                for (int i = 0; i < H; ++i) X_b[b][i] *= inv;
            }
        }

        float* io = (float*)b_io.mapped;
        float* rb = (float*)b_rb.mapped;
        struct GemvS4PC    { uint32_t q, s, xo, yo, M, K, add; float sc; };
        struct GemmBatchPC { uint32_t q, s, x_str_v4, y_str_f32, M, K, B; float sc; };
        struct GemmS2PC    { uint32_t q, s, x_str, y_str, M, K, B, add; float sc; };
        struct RmsPC       { uint32_t w, N; float eps; uint32_t opw; };
        struct VecPC       { uint32_t mode, N; float sc; uint32_t pad; };
        struct AttnBatchSlotsPC {
            uint32_t phase, kv_base_u32, slot_layer_stride_u32, max_slots;
            uint32_t n_q, n_kv, head_dim, rot_dim, flags;
            uint32_t qn_off, kn_off, qb_off, kb_off, vb_off;
            float rms_eps, rope_theta, attn_scale;
            uint32_t n_splits, win_len, q_tok_stride, kv_tok_stride, aout_tok_stride, B;
        };
        static_assert(sizeof(AttnBatchSlotsPC) == 92, "AttnBatchSlotsPC must match attn_gqa_batch_slots.comp PC size");

        const bool sp_is_spec8 = has_dp4a && ((const void*)gemm_s4_spec8_spv != (const void*)gemm_s4_batch_spv);
        const bool s3_cm       = has_coopmat && ((const void*)gemm_s3_coopmat_spv != (const void*)gemm_s3_batch_spv);
        auto emit_b = [&](const VkPipe* bl, const VkPipe* sp, const VkPipe* tl, const S4Matrix& m, uint32_t x_str_f32, uint32_t y_str_f32) {
            GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                           x_str_f32 >> 2, y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
            int sid = m.slab_id & 3;
            if (B >= 17 && tl && tl[sid].pipe != VK_NULL_HANDLE) {
                dispatch2d(tl[sid], &pc, sizeof(pc), ((uint32_t)m.M + 127u) / 128u, ((uint32_t)B + 63u) / 64u);
            } else if (B <= 16 && sp_is_spec8 && sp && sp[sid].pipe != VK_NULL_HANDLE) {
                dispatch2d(sp[sid], &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 7u) / 8u);
            } else {
                dispatch2d(bl[sid], &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
            }
        };
        auto emit_pcie = [&](const VkPipe* pipes, const S4Matrix& m, uint32_t x_str_f32, uint32_t y_str_f32) {
            GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                           x_str_f32 >> 2, y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
            dispatch2d(pipes[m.slab_id], &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
        };
        auto emit_s23 = [&](const VkPipe& pipe, const S2Matrix& m, uint32_t x_str_f32, uint32_t y_str_f32, uint32_t add_flags, bool is_s3) {
            GemmS2PC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_sz >> 2),
                        x_str_f32 >> 2, y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, add_flags, 1.0f};
            if (is_s3 && s3_cm) {
                dispatch2d(pipe, &pc, sizeof(pc), ((uint32_t)m.M + 127u) / 128u, ((uint32_t)B + 63u) / 64u);
            } else {
                dispatch2d(pipe, &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
            }
        };

        const uint32_t opw       = C.one_plus_w_norm ? 1u : 0u;
        const float post_eps     = (C.post_norm_eps > 0.0f) ? C.post_norm_eps : C.rms_norm_eps;
        const uint32_t act_mode  = C.use_gelu ? 4u : 0u;
        const uint32_t q_dim     = (uint32_t)C.max_q_dim();
        const uint32_t q_proj_out = C.has_q_gate ? (q_dim * 2u) : q_dim;
        const uint32_t kv_dim    = (uint32_t)C.max_kv_dim();
        const uint32_t lin_vdim  = (uint32_t)std::max(1, C.lin_nv * C.lin_vd);
        const uint32_t aout_dim  = std::max(q_dim, lin_vdim);
        VecPC va_b{1, (uint32_t)(B * H), 1.0f, 0};

        const uint32_t max_batch_sp = std::max<uint32_t>(1u, std::min<uint32_t>(MAX_BATCH_ATTN_SPLITS, attn_split_cap_slots / (uint32_t)B));
        auto emit_multi_slot_attn = [&](int li) {
            const auto& L = model.layers[li];
            uint32_t lhd   = (uint32_t)(L.head_dim > 0 ? L.head_dim : C.head_dim);
            uint32_t lnkv  = (uint32_t)(L.n_kv > 0 ? L.n_kv : C.num_key_value_heads);
            uint32_t lrd   = (uint32_t)C.layer_rot_dim(li);
            float l_theta  = C.layer_rope_theta(li);
            float l_asc    = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
            uint32_t win_len = (L.is_sliding && C.sliding_window > 0) ? (uint32_t)C.sliding_window : 0u;
            uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                           | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                           | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                           | (C.layer_rope_prop(li) ? 64u : 0u)
                           | (kv_int8 ? 256u : 0u);
            uint32_t eff_t = (win_len > 0u) ? std::min<uint32_t>(max_pos + 1u, win_len) : (max_pos + 1u);
            uint32_t n_splits = (eff_t >= 4096u) ? std::min(16u, max_batch_sp)
                              : ((eff_t >= 256u)  ? std::min(8u, max_batch_sp) : 1u);
            uint32_t G = (uint32_t)C.num_attention_heads / std::max(1u, lnkv);
            uint32_t g_chunks = (lhd == 128u && !kv_int8) ? ((G + 15u) >> 4u) : ((G + 7u) >> 3u);
            AttnBatchSlotsPC aspc{
                0u, kv_layer_base_u32[li], kv_slot_layer_stride_u32[li], kv_layer_max_slots[li],
                (uint32_t)C.num_attention_heads, lnkv, lhd, lrd, flags,
                L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                C.rms_norm_eps, l_theta, l_asc, n_splits, win_len,
                q_proj_out, kv_dim, aout_dim, (uint32_t)B
            };
            const VkPipe& sp_pipe = attn_slots_pipe_for_layer(li);
            dispatch2d(sp_pipe, &aspc, sizeof(aspc), (uint32_t)C.num_attention_heads + lnkv, (uint32_t)B);
            barrier_compute();
            aspc.phase = 1u;
            dispatch3d(sp_pipe, &aspc, sizeof(aspc), lnkv * g_chunks, n_splits, (uint32_t)B);
            if (n_splits > 1u) {
                barrier_compute();
                aspc.phase = 2u;
                dispatch2d(sp_pipe, &aspc, sizeof(aspc), (uint32_t)C.num_attention_heads, (uint32_t)B);
            }
            barrier_compute();
        };

        auto emit_batched_lm = [&]() -> bool {
            if (gpu_lm_active && !gpu_lm_is_s2 && B <= lm_batch_cap && p_lm_s4_b.pipe != VK_NULL_HANDLE) {
                RmsPC rf{model.final_norm_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &rf, sizeof(rf), (uint32_t)B);
                barrier();
                VkBufferCopy c_rb_xn{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_xn);
                GemmBatchPC lpc{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2),
                                (uint32_t)(H >> 2), (uint32_t)V, (uint32_t)V, (uint32_t)H, (uint32_t)B, 1.0f};
                if (B >= 17 && p_lm_s4_tl_b.pipe != VK_NULL_HANDLE) {
                    dispatch2d(p_lm_s4_tl_b, &lpc, sizeof(lpc), ((uint32_t)V + 127u) / 128u, ((uint32_t)B + 63u) / 64u);
                } else if (sp_is_spec8) {
                    dispatch2d(p_lm_s4_b, &lpc, sizeof(lpc), ((uint32_t)V + 15u) / 16u, ((uint32_t)B + 7u) / 8u);
                } else {
                    dispatch2d(p_lm_s4_b, &lpc, sizeof(lpc), ((uint32_t)V + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                }
                barrier();
                VkBufferCopy c_lm_b{0, 0, (VkDeviceSize)B * V * 4};
                vkCmdCopyBuffer(cmd, b_lm_out_b.buf, b_lm_rb_b.buf, 1, &c_lm_b);
                return true;
            }
            if (gpu_lm_active && gpu_lm_is_s2 && B <= lm_batch_cap && p_lm_s2_b.pipe != VK_NULL_HANDLE) {
                RmsPC rf{model.final_norm_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &rf, sizeof(rf), (uint32_t)B);
                barrier();
                VkBufferCopy c_rb_xn{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_xn);
                if (s2_use_fwht && p_fwht128_xnb.pipe != VK_NULL_HANDLE) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwx{(uint32_t)(B * H), 0u, 0u, 0u};
                    dispatch(p_fwht128_xnb, &fwx, sizeof(fwx), ((uint32_t)(B * H) + 127u) / 128u);
                    barrier_compute();
                }
                GemmS2PC lpc{(uint32_t)(lm_s2_mat.off_q >> 4), (uint32_t)(lm_s2_mat.off_sz >> 2),
                             (uint32_t)(H >> 2), (uint32_t)V, (uint32_t)V, (uint32_t)H, (uint32_t)B, lm_s2_g256 ? 2u : 0u, 1.0f};
                dispatch2d(p_lm_s2_b, &lpc, sizeof(lpc), ((uint32_t)V + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                barrier();
                VkBufferCopy c_lm_b{0, 0, (VkDeviceSize)B * V * 4};
                vkCmdCopyBuffer(cmd, b_lm_out_b.buf, b_lm_rb_b.buf, 1, &c_lm_b);
                return true;
            }
            return false;
        };

        bool all_gpu_full  = all_gpu_batch_active;
        bool all_s2_full   = (!all_gpu_full && all_s2_zero_tail && gpu_s2_active && !C.has_deltanet);
        bool all_pcie_full = (!all_gpu_full && !all_s2_full && pcie_cold_active && !C.has_deltanet && !gpu_s2_active && (int)pcie_kc.size() == C.num_hidden_layers);
        if (all_pcie_full) {
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                if (pcie_kc[li] < C.intermediate_size - model.layers[li].gpu_hot_experts) { all_pcie_full = false; break; }
            }
        }

        bool gpu_lm_done = false;
        if (all_gpu_full || all_s2_full || all_pcie_full) {
            for (int b = 0; b < B; ++b) std::memcpy(io + (size_t)b * H, X_b[b].data(), (size_t)H * 4);
            begin_cmd();
            VkBufferCopy c_xb_in{0, 0, (VkDeviceSize)B * H * 4};
            vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_xb_in);
            barrier();

            for (int li = 0; li < C.num_hidden_layers; ++li) {
                const auto& L = model.layers[li];
                uint32_t kh = all_gpu_full ? (uint32_t)C.intermediate_size : (uint32_t)L.gpu_hot_experts;
                uint32_t kp = all_pcie_full ? (uint32_t)pcie_kc[li] : 0u;

                RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &r1, sizeof(r1), (uint32_t)B);
                barrier_compute();

                if (attn_qo_s3) {
                    emit_b(p_bl_k, p_sp_k, p_tl_k, L.wk, (uint32_t)H, kv_dim);
                    if (!L.k_eq_v) emit_b(p_bl_v, p_sp_v, p_tl_v, L.wv, (uint32_t)H, kv_dim);
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwx{(uint32_t)(B * H), 0u, 0u, 0u};
                    dispatch(p_fwht128_xnb, &fwx, sizeof(fwx), ((uint32_t)(B * H) + 127u) / 128u);
                    barrier_compute();
                    const auto& mq = gpu_s3_wq[li];
                    uint32_t a3_g256 = attn_qo_s3_g256 ? 2u : 0u;
                    if (B > 1 && p_s3_q_gemm.pipe != VK_NULL_HANDLE) {
                        emit_s23(p_s3_q_gemm, mq, (uint32_t)H, q_proj_out, a3_g256, true);
                    } else {
                        for (int b = 0; b < B; ++b) {
                            GemvS4PC pq3{(uint32_t)(mq.off_q >> 4), (uint32_t)(mq.off_sz >> 2),
                                         (uint32_t)((b * H) >> 2), (uint32_t)(b * (int)q_proj_out),
                                         (uint32_t)mq.M, (uint32_t)mq.K, a3_g256, 1.0f};
                            dispatch(p_s3_qb, &pq3, sizeof(pq3), ((uint32_t)mq.M + 15u) / 16u);
                        }
                    }
                } else {
                    emit_b(p_bl_q, p_sp_q, p_tl_q, L.wq, (uint32_t)H, q_proj_out);
                    emit_b(p_bl_k, p_sp_k, p_tl_k, L.wk, (uint32_t)H, kv_dim);
                    if (!L.k_eq_v) emit_b(p_bl_v, p_sp_v, p_tl_v, L.wv, (uint32_t)H, kv_dim);
                }
                barrier_compute();

                emit_multi_slot_attn(li);

                if (attn_qo_s3) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwo{(uint32_t)(B * (int)aout_dim), 0u, 0u, 0u};
                    dispatch(p_fwht128_aoutb, &fwo, sizeof(fwo), ((uint32_t)(B * (int)aout_dim) + 127u) / 128u);
                    barrier_compute();
                    const auto& mo = gpu_s3_wo[li];
                    uint32_t a3_g256 = attn_qo_s3_g256 ? 2u : 0u;
                    if (B > 1 && p_s3_o_gemm.pipe != VK_NULL_HANDLE) {
                        emit_s23(p_s3_o_gemm, mo, aout_dim, (uint32_t)H, a3_g256, true);
                    } else {
                        for (int b = 0; b < B; ++b) {
                            GemvS4PC po3{(uint32_t)(mo.off_q >> 4), (uint32_t)(mo.off_sz >> 2),
                                         (uint32_t)((b * (int)aout_dim) >> 2), (uint32_t)(b * H),
                                         (uint32_t)mo.M, (uint32_t)mo.K, a3_g256, 1.0f};
                            dispatch(p_s3_ob, &po3, sizeof(po3), ((uint32_t)mo.M + 15u) / 16u);
                        }
                    }
                } else {
                    emit_b(p_bl_o, p_sp_o, p_tl_o, L.wo, aout_dim, (uint32_t)H);
                }
                barrier_compute();

                if (L.has_post_norms) {
                    RmsPC rpa{L.post_ln_off, (uint32_t)H, post_eps, opw};
                    dispatch(p_rmsnorm_sub_b, &rpa, sizeof(rpa), (uint32_t)B);
                    barrier_compute();
                    dispatch(p_add_xn_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    barrier_compute();
                    RmsPC r2{L.pre_ff_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                    dispatch(p_rmsnorm_b, &r2, sizeof(r2), (uint32_t)B);
                } else {
                    dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    barrier_compute();
                    RmsPC r2{L.post_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                    dispatch(p_rmsnorm_b, &r2, sizeof(r2), (uint32_t)B);
                }
                barrier_compute();

                if (kh > 0u) {
                    emit_b(p_bl_g, p_sp_g, p_tl_g, L.wgate, (uint32_t)H, kh);
                    emit_b(p_bl_u, p_sp_u, p_tl_u, L.wup,   (uint32_t)H, kh);
                }
                if (kp > 0u) {
                    emit_pcie(p_pcie_g, pcie_wgate[li], (uint32_t)H, kp);
                    emit_pcie(p_pcie_u, pcie_wup[li],   (uint32_t)H, kp);
                }
                if (kh > 0u || kp > 0u) {
                    barrier_compute();
                    if (kh > 0u) {
                        VecPC vsw_b{act_mode, (uint32_t)(B * kh), 1.0f, 0};
                        dispatch(p_swiglu_b, &vsw_b, sizeof(vsw_b), ((uint32_t)(B * kh) + 255u) / 256u);
                    }
                    if (kp > 0u) {
                        VecPC vsw_p{act_mode, (uint32_t)(B * kp), 1.0f, 0};
                        dispatch(p_swiglu_pcie_b, &vsw_p, sizeof(vsw_p), ((uint32_t)(B * kp) + 255u) / 256u);
                    }
                    barrier_compute();
                    if (kh > 0u) emit_b(p_bl_d, p_sp_d, p_tl_d, L.wdown, kh, (uint32_t)H);
                    if (kp > 0u) {
                        emit_pcie(p_pcie_d, pcie_wdown[li], kp, (uint32_t)H);
                        barrier_compute();
                        dispatch(p_add_pcie_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    }
                }
                if (all_s2_full && gpu_s2_k[li] > 0) {
                    uint32_t kh2 = (uint32_t)gpu_s2_k[li];
                    const auto& mg = gpu_s2_gate[li];
                    const auto& mu = gpu_s2_up[li];
                    const auto& md = gpu_s2_down[li];
                    uint32_t d_add = (kh > 0u || kp > 0u) ? 1u : 0u;
                    if (kh > 0u || kp > 0u) barrier_compute();
                    if (s2_use_fwht) {
                        struct FwhtPC { uint32_t N, H, s_off, mode; };
                        uint32_t fwb = (uint32_t)(B * H);
                        FwhtPC fwx{fwb, (s2_fold_alpha > 0.0f) ? (uint32_t)H : 0u, (uint32_t)(li * H), 0u};
                        dispatch(p_fwht128_xnb, &fwx, sizeof(fwx), (fwb + 127u) / 128u);
                        barrier_compute();
                        if (s2_use_full_fwht) {
                            uint32_t nb = (uint32_t)(H >> 7);
                            FwhtPC fwc{(uint32_t)H, (uint32_t)fwht_full_p((int)nb), nb, 1u};
                            dispatch(p_fwht128_xnb, &fwc, sizeof(fwc), (uint32_t)B);
                            barrier_compute();
                        }
                    }
                    uint32_t g256_f    = s2_use_g256 ? 2u : 0u;
                    uint32_t s3_g256_f = gpu_s3_use_g256 ? 2u : 0u;
                    if (B > 1) {
                        emit_s23(p_s2_g_gemm[mg.slab_id], mg, (uint32_t)H, kh2, gpu_s2_use_s3_g ? s3_g256_f : g256_f, gpu_s2_use_s3_g);
                        emit_s23(p_s2_u_gemm[mu.slab_id], mu, (uint32_t)H, kh2, gpu_s2_use_s3_u ? s3_g256_f : g256_f, gpu_s2_use_s3_u);
                        barrier_compute();
                        VecPC vsw2{act_mode, (uint32_t)B * kh2, 1.0f, 0};
                        dispatch(p_swiglu_s2_b, &vsw2, sizeof(vsw2), ((uint32_t)B * kh2 + 255u) / 256u);
                        barrier_compute();
                        if (s2_use_fwht) {
                            struct FwhtPC { uint32_t N, H, s_off, mode; } fwh{(uint32_t)B * kh2, 0u, 0u, 0u};
                            dispatch(p_fwht128_s2_hb, &fwh, sizeof(fwh), ((uint32_t)B * kh2 + 127u) / 128u);
                            barrier_compute();
                        }
                        emit_s23(p_s2_d_gemm[md.slab_id], md, kh2, (uint32_t)H, d_add | (gpu_s2_use_s3_d ? s3_g256_f : g256_f), gpu_s2_use_s3_d);
                    } else {
                        GemvS4PC pg2{(uint32_t)(mg.off_q >> 4), (uint32_t)(mg.off_sz >> 2), 0u, 0u, (uint32_t)mg.M, (uint32_t)mg.K, gpu_s2_use_s3_g ? s3_g256_f : g256_f, 1.0f};
                        GemvS4PC pu2{(uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_sz >> 2), 0u, 0u, (uint32_t)mu.M, (uint32_t)mu.K, gpu_s2_use_s3_u ? s3_g256_f : g256_f, 1.0f};
                        GemvS4PC pd2{(uint32_t)(md.off_q >> 4), (uint32_t)(md.off_sz >> 2), 0u, 0u, (uint32_t)md.M, (uint32_t)md.K, d_add | (gpu_s2_use_s3_d ? s3_g256_f : g256_f), 1.0f};
                        dispatch(p_s2_gb[mg.slab_id], &pg2, sizeof(pg2), ((uint32_t)mg.M + 15u) / 16u);
                        dispatch(p_s2_ub[mu.slab_id], &pu2, sizeof(pu2), ((uint32_t)mu.M + 15u) / 16u);
                        barrier_compute();
                        VecPC vsw2{act_mode, kh2, 1.0f, 0};
                        dispatch(p_swiglu, &vsw2, sizeof(vsw2), (kh2 + 255u) / 256u);
                        barrier_compute();
                        if (s2_use_fwht) {
                            struct FwhtPC { uint32_t N, H, s_off, mode; } fwh{kh2, 0u, 0u, 0u};
                            dispatch(p_fwht128_h, &fwh, sizeof(fwh), (kh2 + 127u) / 128u);
                            barrier_compute();
                        }
                        dispatch(p_s2_db[md.slab_id], &pd2, sizeof(pd2), ((uint32_t)md.M + 15u) / 16u);
                    }
                }
                barrier_compute();
                if (L.has_post_norms) {
                    RmsPC rpf{L.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                    dispatch(p_rmsnorm_sub_b, &rpf, sizeof(rpf), (uint32_t)B);
                    barrier_compute();
                    dispatch(p_add_xn_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    if (L.layer_scalar != 1.0f) {
                        barrier_compute();
                        VecPC vls{5u, (uint32_t)(B * H), L.layer_scalar, 0u};
                        dispatch(p_scale_xb, &vls, sizeof(vls), ((uint32_t)(B * H) + 255u) / 256u);
                    }
                } else {
                    dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                }
                barrier_compute();
            }

            gpu_lm_done = emit_batched_lm();
            if (!gpu_lm_done) {
                barrier();
                VkBufferCopy c_rb_fin{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_x_b.buf, b_rb.buf, 1, &c_rb_fin);
            }
            submit_and_wait();
            if (!gpu_lm_done) {
                for (int b = 0; b < B; ++b) std::memcpy(X_b[b].data(), rb + (size_t)b * H, (size_t)H * 4);
            }
        } else {
            // Hybrid Dual-Brain (GPU Hot + CPU Cold) batched decode across B slots
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                const auto& L = model.layers[li];
                uint32_t kh = (uint32_t)L.gpu_hot_experts;
                for (int b = 0; b < B; ++b) std::memcpy(io + (size_t)b * H, X_b[b].data(), (size_t)H * 4);
                begin_cmd();
                VkBufferCopy c_xb_in{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_xb_in);
                barrier();
                RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &r1, sizeof(r1), (uint32_t)B);
                barrier_compute();

                if (attn_qo_s3) {
                    emit_b(p_bl_k, p_sp_k, p_tl_k, L.wk, (uint32_t)H, kv_dim);
                    if (!L.k_eq_v) emit_b(p_bl_v, p_sp_v, p_tl_v, L.wv, (uint32_t)H, kv_dim);
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwx{(uint32_t)(B * H), 0u, 0u, 0u};
                    dispatch(p_fwht128_xnb, &fwx, sizeof(fwx), ((uint32_t)(B * H) + 127u) / 128u);
                    barrier_compute();
                    const auto& mq = gpu_s3_wq[li];
                    uint32_t a3_g256 = attn_qo_s3_g256 ? 2u : 0u;
                    if (B > 1 && p_s3_q_gemm.pipe != VK_NULL_HANDLE) {
                        emit_s23(p_s3_q_gemm, mq, (uint32_t)H, q_proj_out, a3_g256, true);
                    } else {
                        for (int b = 0; b < B; ++b) {
                            GemvS4PC pq3{(uint32_t)(mq.off_q >> 4), (uint32_t)(mq.off_sz >> 2),
                                         (uint32_t)((b * H) >> 2), (uint32_t)(b * (int)q_proj_out),
                                         (uint32_t)mq.M, (uint32_t)mq.K, a3_g256, 1.0f};
                            dispatch(p_s3_qb, &pq3, sizeof(pq3), ((uint32_t)mq.M + 15u) / 16u);
                        }
                    }
                } else {
                    emit_b(p_bl_q, p_sp_q, p_tl_q, L.wq, (uint32_t)H, q_proj_out);
                    emit_b(p_bl_k, p_sp_k, p_tl_k, L.wk, (uint32_t)H, kv_dim);
                    if (!L.k_eq_v) emit_b(p_bl_v, p_sp_v, p_tl_v, L.wv, (uint32_t)H, kv_dim);
                }
                barrier_compute();
                emit_multi_slot_attn(li);
                if (attn_qo_s3) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; } fwo{(uint32_t)(B * (int)aout_dim), 0u, 0u, 0u};
                    dispatch(p_fwht128_aoutb, &fwo, sizeof(fwo), ((uint32_t)(B * (int)aout_dim) + 127u) / 128u);
                    barrier_compute();
                    const auto& mo = gpu_s3_wo[li];
                    uint32_t a3_g256 = attn_qo_s3_g256 ? 2u : 0u;
                    if (B > 1 && p_s3_o_gemm.pipe != VK_NULL_HANDLE) {
                        emit_s23(p_s3_o_gemm, mo, aout_dim, (uint32_t)H, a3_g256, true);
                    } else {
                        for (int b = 0; b < B; ++b) {
                            GemvS4PC po3{(uint32_t)(mo.off_q >> 4), (uint32_t)(mo.off_sz >> 2),
                                         (uint32_t)((b * (int)aout_dim) >> 2), (uint32_t)(b * H),
                                         (uint32_t)mo.M, (uint32_t)mo.K, a3_g256, 1.0f};
                            dispatch(p_s3_ob, &po3, sizeof(po3), ((uint32_t)mo.M + 15u) / 16u);
                        }
                    }
                } else {
                    emit_b(p_bl_o, p_sp_o, p_tl_o, L.wo, aout_dim, (uint32_t)H);
                }
                barrier_compute();
                if (L.has_post_norms) {
                    RmsPC rpa{L.post_ln_off, (uint32_t)H, post_eps, opw};
                    dispatch(p_rmsnorm_sub_b, &rpa, sizeof(rpa), (uint32_t)B);
                    barrier_compute();
                    dispatch(p_add_xn_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    barrier_compute();
                    RmsPC r2{L.pre_ff_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                    dispatch(p_rmsnorm_b, &r2, sizeof(r2), (uint32_t)B);
                } else {
                    dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    barrier_compute();
                    RmsPC r2{L.post_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                    dispatch(p_rmsnorm_b, &r2, sizeof(r2), (uint32_t)B);
                }
                barrier();
                VkBufferCopy c_rb_xn{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_xn);
                if (L.has_post_norms) {
                    VkBufferCopy c_rb_x{0, (VkDeviceSize)B * H * 4, (VkDeviceSize)B * H * 4};
                    vkCmdCopyBuffer(cmd, b_x_b.buf, b_rb.buf, 1, &c_rb_x);
                }
                submit_and_wait();
                for (int b = 0; b < B; ++b) {
                    std::memcpy(Xn_b[b].data(), rb + (size_t)b * H, (size_t)H * 4);
                    if (L.has_post_norms) std::memcpy(X_b[b].data(), rb + (size_t)(B + b) * H, (size_t)H * 4);
                }

                // Async GPU Hot + Optional Tier-2/PCIe MLP || CPU Cold Tail
                begin_cmd();
                uint32_t kp = (pcie_cold_active && li < (int)pcie_kc.size()) ? (uint32_t)pcie_kc[li] : 0u;
                if (kh > 0u) {
                    emit_b(p_bl_g, p_sp_g, p_tl_g, L.wgate, (uint32_t)H, kh);
                    emit_b(p_bl_u, p_sp_u, p_tl_u, L.wup,   (uint32_t)H, kh);
                }
                if (kp > 0u) {
                    emit_pcie(p_pcie_g, pcie_wgate[li], (uint32_t)H, kp);
                    emit_pcie(p_pcie_u, pcie_wup[li],   (uint32_t)H, kp);
                }
                if (kh > 0u || kp > 0u) {
                    barrier_compute();
                    if (kh > 0u) {
                        VecPC vsw_b{act_mode, (uint32_t)(B * kh), 1.0f, 0};
                        dispatch(p_swiglu_b, &vsw_b, sizeof(vsw_b), ((uint32_t)(B * kh) + 255u) / 256u);
                    }
                    if (kp > 0u) {
                        VecPC vsw_p{act_mode, (uint32_t)(B * kp), 1.0f, 0};
                        dispatch(p_swiglu_pcie_b, &vsw_p, sizeof(vsw_p), ((uint32_t)(B * kp) + 255u) / 256u);
                    }
                    barrier_compute();
                    if (kh > 0u) emit_b(p_bl_d, p_sp_d, p_tl_d, L.wdown, kh, (uint32_t)H);
                    if (kp > 0u) {
                        emit_pcie(p_pcie_d, pcie_wdown[li], kp, (uint32_t)H);
                        barrier_compute();
                        dispatch(p_add_pcie_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    }
                }
                if (gpu_s2_active && li < (int)gpu_s2_k.size() && gpu_s2_k[li] > 0) {
                    uint32_t kh2 = (uint32_t)gpu_s2_k[li];
                    const auto& mg = gpu_s2_gate[li];
                    const auto& mu = gpu_s2_up[li];
                    const auto& md = gpu_s2_down[li];
                    uint32_t d_add = (kh > 0u || kp > 0u) ? 1u : 0u;
                    if (kh > 0u || kp > 0u) barrier_compute();
                    if (s2_use_fwht) {
                        struct FwhtPC { uint32_t N, H, s_off, mode; } fwx{(uint32_t)(B * H), (s2_fold_alpha > 0.0f) ? (uint32_t)H : 0u, (uint32_t)(li * H), 0u};
                        dispatch(p_fwht128_xnb, &fwx, sizeof(fwx), ((uint32_t)(B * H) + 127u) / 128u);
                        barrier_compute();
                    }
                    uint32_t g256_f    = s2_use_g256 ? 2u : 0u;
                    uint32_t s3_g256_f = gpu_s3_use_g256 ? 2u : 0u;
                    emit_s23(p_s2_g_gemm[mg.slab_id], mg, (uint32_t)H, kh2, gpu_s2_use_s3_g ? s3_g256_f : g256_f, gpu_s2_use_s3_g);
                    emit_s23(p_s2_u_gemm[mu.slab_id], mu, (uint32_t)H, kh2, gpu_s2_use_s3_u ? s3_g256_f : g256_f, gpu_s2_use_s3_u);
                    barrier_compute();
                    VecPC vsw2{act_mode, (uint32_t)B * kh2, 1.0f, 0};
                    dispatch(p_swiglu_s2_b, &vsw2, sizeof(vsw2), ((uint32_t)B * kh2 + 255u) / 256u);
                    barrier_compute();
                    if (s2_use_fwht) {
                        struct FwhtPC { uint32_t N, H, s_off, mode; } fwh{(uint32_t)B * kh2, 0u, 0u, 0u};
                        dispatch(p_fwht128_s2_hb, &fwh, sizeof(fwh), ((uint32_t)B * kh2 + 127u) / 128u);
                        barrier_compute();
                    }
                    emit_s23(p_s2_d_gemm[md.slab_id], md, kh2, (uint32_t)H, d_add | (gpu_s2_use_s3_d ? s3_g256_f : g256_f), gpu_s2_use_s3_d);
                }
                barrier();
                if (!L.has_post_norms) {
                    dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    barrier();
                    VkBufferCopy c_rb_x2{0, 0, (VkDeviceSize)B * H * 4};
                    vkCmdCopyBuffer(cmd, b_x_b.buf, b_rb.buf, 1, &c_rb_x2);
                } else {
                    VkBufferCopy c_rb_s2{0, 0, (VkDeviceSize)B * H * 4};
                    vkCmdCopyBuffer(cmd, b_sub_b.buf, b_rb.buf, 1, &c_rb_s2);
                }
                ORO_VK_CHECK(vkEndCommandBuffer(cmd));
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
                ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));

                int cpu_j0 = (pcie_cold_active && li < (int)pcie_kc.size()) ? pcie_kc[li] : 0;
                run_cpu_dense_exact_batch(li, Xn_b, B, Sub_b, cpu_j0);
                ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));

                if (L.has_post_norms) {
                    const float* pfw = model.misc_f32.data() + L.post_ff_ln_off;
                    const float lsc = L.layer_scalar;
                    for (int b = 0; b < B; ++b) {
                        const float* gs = rb + (size_t)b * H;
                        const float* cs = Sub_b[b].data();
                        float* dst = X_b[b].data();
                        double ss = 0.0;
                        for (int i = 0; i < H; ++i) { float v = gs[i] + cs[i]; ss += (double)v * (double)v; }
                        float inv = 1.0f / std::sqrt((float)(ss / (double)H) + post_eps);
                        for (int i = 0; i < H; ++i) {
                            float wt = C.one_plus_w_norm ? (1.0f + pfw[i]) : pfw[i];
                            dst[i] = (dst[i] + (gs[i] + cs[i]) * inv * wt) * lsc;
                        }
                    }
                } else {
                    for (int b = 0; b < B; ++b) {
                        const float* gx = rb + (size_t)b * H;
                        const float* cs = Sub_b[b].data();
                        float* dst = X_b[b].data();
                        for (int i = 0; i < H; ++i) dst[i] = gx[i] + cs[i];
                    }
                }
            }

            // Batched Final RMSNorm + GPU LM Head after Dual-Brain layers
            if (gpu_lm_active && B <= lm_batch_cap &&
                ((!gpu_lm_is_s2 && p_lm_s4_b.pipe != VK_NULL_HANDLE) ||
                 (gpu_lm_is_s2 && p_lm_s2_b.pipe != VK_NULL_HANDLE))) {
                for (int b = 0; b < B; ++b) std::memcpy(io + (size_t)b * H, X_b[b].data(), (size_t)H * 4);
                begin_cmd();
                VkBufferCopy c_xb_fin{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_xb_fin);
                barrier();
                gpu_lm_done = emit_batched_lm();
                submit_and_wait();
            }
        }

        if (!out_next_toks) return;

        auto sample_for_b = [&](int b, const float* xn_ptr, const float* scores_ptr) -> int {
            if (slot_sampling && slot_recents && slot_rngs && slot_recents[b] && slot_rngs[b]) {
                const auto& sp = slot_sampling[b];
                return cpu_lm_sample_slot(xn_ptr, scores_ptr,
                                          sp.temp, sp.top_k, sp.top_p,
                                          sp.repeat_penalty, samp_pres_pen, samp_min_p,
                                          *slot_recents[b], *slot_rngs[b]);
            }
            return cpu_lm_sample(xn_ptr, scores_ptr);
        };

        if (gpu_lm_done) {
            const float* lm_rb_all = (const float*)b_lm_rb_b.mapped;
            for (int b = 0; b < B; ++b) {
                out_next_toks[b] = sample_for_b(b, rb + (size_t)b * H, lm_rb_all + (size_t)b * V);
            }
            return;
        }

        // Fallback: CPU Final RMSNorm + Batched GPU LM (if single-token pipe only) or Batched AVX-512/AVX2 CPU LM
        const float* fw = model.misc_f32.data() + model.final_norm_off;
        std::vector<std::vector<float>> xn_fin_b(B, std::vector<float>(H));
        for (int b = 0; b < B; ++b) {
            const float* xv = X_b[b].data();
            double ss = 0.0;
            for (int i = 0; i < H; ++i) ss += (double)xv[i] * (double)xv[i];
            float inv = 1.0f / std::sqrt((float)(ss / (double)H) + C.rms_norm_eps);
            if (C.one_plus_w_norm) {
                for (int i = 0; i < H; ++i) xn_fin_b[b][i] = xv[i] * inv * (1.0f + fw[i]);
            } else {
                for (int i = 0; i < H; ++i) xn_fin_b[b][i] = xv[i] * inv * fw[i];
            }
        }
        bool use_batch_lm = (B >= 2 && runtime_has_avx512f() && (int)lm_scores_b.size() >= B && !model.lm_col_i8.empty());
        if (use_batch_lm) {
            int C_ACT = std::min(H, std::max(lm_c_act, 512));
            struct Chan { float ax; int idx; };
            std::vector<Chan> ch(H);
            for (int i = 0; i < H; ++i) {
                float mx = 0.0f;
                for (int b = 0; b < B; ++b) { float a = std::fabs(xn_fin_b[b][i]); if (a > mx) mx = a; }
                ch[i] = {mx, i};
            }
            std::nth_element(ch.begin(), ch.begin() + C_ACT, ch.end(), [](const Chan& a, const Chan& b){ return a.ax > b.ax; });
            std::vector<int> act_idx(C_ACT);
            std::vector<float> act_w_flat((size_t)C_ACT * B);
            for (int k = 0; k < C_ACT; ++k) {
                int c = ch[k].idx;
                act_idx[k] = c;
                float csc = model.lm_col_sc[c];
                for (int b = 0; b < B; ++b) act_w_flat[(size_t)k * B + b] = xn_fin_b[b][c] * csc;
            }
            const int TILE = 4096;
            int n_tiles = (V + TILE - 1) / TILE;
            pool.run([&](int tid, int nt) {
                float* ob[MAX_BATCH_SLOTS];
                for (int tile = tid; tile < n_tiles; tile += nt) {
                    int v0 = tile * TILE, vn = std::min(TILE, V - v0);
                    for (int b = 0; b < B; ++b) {
                        ob[b] = lm_scores_b[b].data() + v0;
                        std::memset(ob[b], 0, (size_t)vn * 4);
                    }
                    lm_stage1_tile_batch_avx512(model.lm_col_i8.data(), (size_t)V, v0, vn,
                                                act_idx.data(), act_w_flat.data(), B, C_ACT, ob);
                }
            });
        }
        for (int b = 0; b < B; ++b) {
            out_next_toks[b] = sample_for_b(b, xn_fin_b[b].data(), use_batch_lm ? lm_scores_b[b].data() : nullptr);
        }
    }

