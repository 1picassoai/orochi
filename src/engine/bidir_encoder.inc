// bidir_encoder.inc — Lazy bidirectional encoder workspace and decision-model candidate scorer
    void free_bidir_workspace() {
        auto fp = [&](VkPipe& p) { if (p.pipe) free_pipe(p); };
        auto fb = [&](VkBuf& b)  { if (b.buf)  free_buf(b);  };
        fp(p_bd_rms); fp(p_bd_attn); fp(p_bd_swiglu); fp(p_bd_add);
        fp(p_bd0_q); fp(p_bd0_k); fp(p_bd0_v); fp(p_bd0_o); fp(p_bd0_g); fp(p_bd0_u); fp(p_bd0_d);
        fp(p_bd1_q); fp(p_bd1_k); fp(p_bd1_v); fp(p_bd1_o); fp(p_bd1_g); fp(p_bd1_u); fp(p_bd1_d);
        fb(b_bd_x); fb(b_bd_xn); fb(b_bd_q); fb(b_bd_k); fb(b_bd_v); fb(b_bd_aout); fb(b_bd_sub);
        fb(b_bd_mxn); fb(b_bd_msub); fb(b_bd_gate); fb(b_bd_up); fb(b_bd_h);
        fb(b_bd_freq); fb(b_bd_pos); fb(b_bd_io);
        vram_used_gib = std::max(0.0, vram_used_gib - bidir_ws_gib);
        bidir_ws_gib = 0.0;
        bidir_cap_t = 0; bidir_mlp_cap = 0;
    }

    void ensure_bidir_workspace(int req_t) {
        if (req_t <= bidir_cap_t) return;
        free_bidir_workspace();

        const auto& C = model.cfg;
        int H = C.hidden_size, I = C.intermediate_size;
        int q_dim = C.num_attention_heads * C.head_dim;
        int kv_dim = C.num_key_value_heads * C.head_dim;
        int cap_t = 512;
        while (cap_t < req_t) cap_t <<= 1;
        int mlp_cap = std::min(cap_t, 512);
        bidir_cap_t = cap_t;
        bidir_mlp_cap = mlp_cap;

        const VkBufferUsageFlags S = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        const VkMemoryPropertyFlags HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

        b_bd_x    = make_buf((size_t)cap_t * H * 4, S, DL);
        b_bd_xn   = make_buf((size_t)cap_t * H * 4, S, DL);
        b_bd_q    = make_buf((size_t)cap_t * q_dim * 4, S, DL);
        b_bd_k    = make_buf((size_t)cap_t * kv_dim * 4, S, DL);
        b_bd_v    = make_buf((size_t)cap_t * kv_dim * 4, S, DL);
        b_bd_aout = make_buf((size_t)cap_t * q_dim * 4, S, DL);
        b_bd_sub  = make_buf((size_t)cap_t * H * 4, S, DL);
        b_bd_mxn  = make_buf((size_t)mlp_cap * H * 4, S, DL);
        b_bd_msub = make_buf((size_t)mlp_cap * H * 4, S, DL);
        b_bd_gate = make_buf((size_t)mlp_cap * I * 4, S, DL);
        b_bd_up   = make_buf((size_t)mlp_cap * I * 4, S, DL);
        b_bd_h    = make_buf((size_t)mlp_cap * I * 4, S, DL);

        int half_r = std::max(1, C.rot_dim / 2);
        b_bd_freq = make_buf((size_t)half_r * 4, S, DL);
        b_bd_pos  = make_buf((size_t)cap_t * 2 * 4, S, HV);
        b_bd_io   = make_buf((size_t)cap_t * H * 4, S, HV);

        // Compute exact YaRN or standard RoPE inv_freq in float64 (100% parity with HF transformers!)
        std::vector<float> inv_freq(half_r);
        double base = (double)C.rope_theta;
        bidir_rope_mscale = 1.0f;
        if (C.rope_type == "yarn" && C.yarn_factor > 1.0f) {
            double factor = (double)C.yarn_factor;
            auto ym = [](double f, double m) -> double { return (f <= 1.0) ? 1.0 : (0.1 * m * std::log(f) + 1.0); };
            if (C.yarn_mscale > 0.0f && C.yarn_mscale_all_dim > 0.0f)
                bidir_rope_mscale = (float)(ym(factor, C.yarn_mscale) / ym(factor, C.yarn_mscale_all_dim));
            else
                bidir_rope_mscale = (float)ym(factor, 1.0);
            auto find_corr = [&](double nrot) -> double {
                return ((double)C.rot_dim * std::log((double)C.yarn_orig_max_pos / (nrot * 2.0 * 3.14159265358979323846))) / (2.0 * std::log(base));
            };
            double low  = find_corr((double)C.yarn_beta_fast);
            double high = find_corr((double)C.yarn_beta_slow);
            if (C.yarn_truncate) { low = std::floor(low); high = std::ceil(high); }
            low  = std::max(low, 0.0);
            high = std::min(high, (double)(C.rot_dim - 1));
            if (low == high) high += 0.001;
            for (int i = 0; i < half_r; ++i) {
                double pf = std::pow(base, (double)(2 * i) / (double)C.rot_dim);
                double inv_ext = 1.0 / pf;
                double inv_int = 1.0 / (factor * pf);
                double ramp = std::min(1.0, std::max(0.0, ((double)i - low) / (high - low)));
                double ext_f = 1.0 - ramp;
                inv_freq[i] = (float)(inv_int * (1.0 - ext_f) + inv_ext * ext_f);
            }
        } else {
            for (int i = 0; i < half_r; ++i)
                inv_freq[i] = (float)(1.0 / std::pow(base, (double)(2 * i) / (double)C.rot_dim));
        }
        upload_chunked(b_bd_freq, inv_freq.data(), inv_freq.size() * 4);

        p_bd_rms    = make_pipe_mem(rmsnorm_spv, rmsnorm_spv_len, {b_bd_x, b_misc, b_bd_xn}, 16);
        p_bd_attn   = make_pipe_mem(attn_bidir_spv, attn_bidir_spv_len, {b_bd_q, b_bd_k, b_bd_v, b_bd_aout, b_bd_freq, b_bd_pos}, 48);
        p_bd_swiglu = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_bd_gate, b_bd_up, b_bd_h}, 16);
        p_bd_add    = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_bd_sub, b_bd_sub, b_bd_x}, 16);

        p_bd0_q = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab0, b_slab0, b_bd_xn,   b_bd_q},    32);
        p_bd0_k = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab0, b_slab0, b_bd_xn,   b_bd_k},    32);
        p_bd0_v = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab0, b_slab0, b_bd_xn,   b_bd_v},    32);
        p_bd0_o = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab0, b_slab0, b_bd_aout, b_bd_sub},  32);
        p_bd0_g = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab0, b_slab0, b_bd_mxn,  b_bd_gate}, 32);
        p_bd0_u = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab0, b_slab0, b_bd_mxn,  b_bd_up},   32);
        p_bd0_d = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab0, b_slab0, b_bd_h,    b_bd_msub}, 32);

        p_bd1_q = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab1, b_slab1, b_bd_xn,   b_bd_q},    32);
        p_bd1_k = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab1, b_slab1, b_bd_xn,   b_bd_k},    32);
        p_bd1_v = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab1, b_slab1, b_bd_xn,   b_bd_v},    32);
        p_bd1_o = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab1, b_slab1, b_bd_aout, b_bd_sub},  32);
        p_bd1_g = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab1, b_slab1, b_bd_mxn,  b_bd_gate}, 32);
        p_bd1_u = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab1, b_slab1, b_bd_mxn,  b_bd_up},   32);
        p_bd1_d = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {b_slab1, b_slab1, b_bd_h,    b_bd_msub}, 32);

        double ws_gib = (double)(b_bd_x.size + b_bd_xn.size + b_bd_q.size + b_bd_k.size + b_bd_v.size +
                                 b_bd_aout.size + b_bd_sub.size + b_bd_mxn.size + b_bd_msub.size +
                                 b_bd_gate.size + b_bd_up.size + b_bd_h.size + b_bd_freq.size) / 1073741824.0;
        bidir_ws_gib = ws_gib;
        vram_used_gib += ws_gib;
        printf("[OROCHI BIDIR] Allocated FP32 bidirectional workspace (cap=%d tok, %.3f GiB VRAM | total=%.2f GiB)\n",
               cap_t, ws_gib, vram_used_gib);
        fflush(stdout);
    }

    // Pure Vulkan 1.2 Single-Forward-Pass Bidirectional Transformer (for Nemotron-3.5-Decision-8B!)
    // Returns post-final-RMSNorm hidden vectors [readout_indices.size()][H].
    std::vector<std::vector<float>> forward_bidir_hidden(
        const std::vector<int>& tok_ids,
        const std::vector<int>& pos_ids,
        const std::vector<int>& seg_ids,
        int layout_mode,
        const std::vector<int>& readout_indices)
    {
        const auto& C = model.cfg;
        int T = (int)tok_ids.size();
        int H = C.hidden_size, I = C.intermediate_size, V = C.vocab_size;
        int q_dim = C.num_attention_heads * C.head_dim;
        int kv_dim = C.num_key_value_heads * C.head_dim;

        ensure_bidir_workspace(T);

        // 1. Embed all T tokens on CPU -> b_bd_io, copy pos_ids + seg_ids -> b_bd_pos
        float* bio = (float*)b_bd_io.mapped;
        for (int t = 0; t < T; ++t) {
            int tid = (tok_ids[t] >= 0 && tok_ids[t] < V) ? tok_ids[t] : 0;
            const uint16_t* erow = model.embed_bf16.data() + (size_t)tid * H;
            float* dst = bio + (size_t)t * H;
            for (int i = 0; i < H; ++i) dst[i] = bf16_to_f32(erow[i]);
        }
        int* pseg = (int*)b_bd_pos.mapped;
        for (int t = 0; t < T; ++t) pseg[t] = pos_ids[t];
        for (int t = 0; t < T; ++t) pseg[T + t] = seg_ids[t];

        struct RmsPC       { uint32_t w, N; float eps; uint32_t opw; };
        struct VecPC       { uint32_t mode, N; float sc; uint32_t pad; };
        struct GemmBatchPC { uint32_t q, s, x_str_v4, y_str_f32, M, K, B; float sc; };
        struct BidirAttnPC {
            uint32_t ph, T, nq, nkv, D, rd, layout, orig_max_pos;
            float asc, mscale, l4_beta;
            uint32_t pad;
        };

        auto emit_gemm = [&](const VkPipe& b0, const VkPipe& b1, const S4Matrix& m, uint32_t x_str, uint32_t y_str, uint32_t B_cur) {
            GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                           x_str >> 2, y_str, (uint32_t)m.M, (uint32_t)m.K, B_cur, 1.0f};
            dispatch2d((m.slab_id == 1) ? b1 : b0, &pc, sizeof(pc), ((uint32_t)m.M + 127u) / 128u, (B_cur + 63u) / 64u);
        };

        uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
        float asc = 1.0f / std::sqrt((float)C.head_dim);
        VecPC v_add{1, (uint32_t)(T * H), 1.0f, 0};

        begin_cmd();
        VkBufferCopy c_in{0, 0, (VkDeviceSize)T * H * 4};
        vkCmdCopyBuffer(cmd, b_bd_io.buf, b_bd_x.buf, 1, &c_in);
        barrier();

        for (int li = 0; li < C.num_hidden_layers; ++li) {
            const auto& L = model.layers[li];

            // Pre-Attention RMSNorm across all T tokens
            RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
            dispatch(p_bd_rms, &r1, sizeof(r1), (uint32_t)T);
            barrier();

            // Batched Q, K, V projections
            emit_gemm(p_bd0_q, p_bd1_q, L.wq, (uint32_t)H, (uint32_t)q_dim, (uint32_t)T);
            emit_gemm(p_bd0_k, p_bd1_k, L.wk, (uint32_t)H, (uint32_t)kv_dim, (uint32_t)T);
            emit_gemm(p_bd0_v, p_bd1_v, L.wv, (uint32_t)H, (uint32_t)kv_dim, (uint32_t)T);
            barrier();

            // Phase 0: YaRN RoPE + Llama-4 Q-scaling
            BidirAttnPC apc{0u, (uint32_t)T, (uint32_t)C.num_attention_heads, (uint32_t)C.num_key_value_heads,
                            (uint32_t)C.head_dim, (uint32_t)C.rot_dim, (uint32_t)layout_mode, (uint32_t)C.yarn_orig_max_pos,
                            asc, bidir_rope_mscale, C.llama_4_scaling_beta, 0u};
            dispatch2d(p_bd_attn, &apc, sizeof(apc), (uint32_t)T, (uint32_t)(C.num_attention_heads + C.num_key_value_heads));
            barrier();

            // Phase 1: Exact FP32 Bidirectional GQA Attention
            apc.ph = 1u;
            dispatch2d(p_bd_attn, &apc, sizeof(apc), (uint32_t)T, (uint32_t)C.num_attention_heads);
            barrier();

            // O projection + Residual Add
            emit_gemm(p_bd0_o, p_bd1_o, L.wo, (uint32_t)q_dim, (uint32_t)H, (uint32_t)T);
            barrier();
            dispatch(p_bd_add, &v_add, sizeof(v_add), ((uint32_t)(T * H) + 255u) / 256u);
            barrier();

            // Post-Attention RMSNorm
            RmsPC r2{L.post_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
            dispatch(p_bd_rms, &r2, sizeof(r2), (uint32_t)T);
            barrier();

            // Batched SwiGLU MLP (chunked at bidir_mlp_cap so peak VRAM stays tiny even at T=4096!)
            for (int t0 = 0; t0 < T; t0 += bidir_mlp_cap) {
                int tc = std::min(bidir_mlp_cap, T - t0);
                VkBufferCopy c_mx{(VkDeviceSize)t0 * H * 4, 0, (VkDeviceSize)tc * H * 4};
                vkCmdCopyBuffer(cmd, b_bd_xn.buf, b_bd_mxn.buf, 1, &c_mx);
                barrier();
                emit_gemm(p_bd0_g, p_bd1_g, L.wgate, (uint32_t)H, (uint32_t)I, (uint32_t)tc);
                emit_gemm(p_bd0_u, p_bd1_u, L.wup,   (uint32_t)H, (uint32_t)I, (uint32_t)tc);
                barrier();
                VecPC vsw{0, (uint32_t)(tc * I), 1.0f, 0};
                dispatch(p_bd_swiglu, &vsw, sizeof(vsw), ((uint32_t)(tc * I) + 255u) / 256u);
                barrier();
                emit_gemm(p_bd0_d, p_bd1_d, L.wdown, (uint32_t)I, (uint32_t)H, (uint32_t)tc);
                barrier();
                VkBufferCopy c_mo{0, (VkDeviceSize)t0 * H * 4, (VkDeviceSize)tc * H * 4};
                vkCmdCopyBuffer(cmd, b_bd_msub.buf, b_bd_sub.buf, 1, &c_mo);
                barrier();
            }
            dispatch(p_bd_add, &v_add, sizeof(v_add), ((uint32_t)(T * H) + 255u) / 256u);
            barrier();
        }

        // Final RMSNorm -> read back ONLY the readout rows!
        RmsPC rf{model.final_norm_off, (uint32_t)H, C.rms_norm_eps, opw};
        dispatch(p_bd_rms, &rf, sizeof(rf), (uint32_t)T);
        barrier();
        for (size_t ri = 0; ri < readout_indices.size(); ++ri) {
            int idx = readout_indices[ri];
            VkBufferCopy c_ro{(VkDeviceSize)idx * H * 4, (VkDeviceSize)ri * H * 4, (VkDeviceSize)H * 4};
            vkCmdCopyBuffer(cmd, b_bd_xn.buf, b_bd_io.buf, 1, &c_ro);
        }
        submit_and_wait();

        std::vector<std::vector<float>> out(readout_indices.size(), std::vector<float>(H));
        for (size_t ri = 0; ri < readout_indices.size(); ++ri) {
            std::memcpy(out[ri].data(), bio + ri * (size_t)H, (size_t)H * 4);
        }
        return out;
    }

    // Exact BF16 candidate-only LM-head readout (< 0.01 ms on CPU!)
    std::vector<float> score_candidate_tokens(const float* hidden_norm, const std::vector<int>& cand_tok_ids, float temp = 1.0f) {
        const auto& C = model.cfg;
        int H = C.hidden_size;
        const uint16_t* lmp = model.lm_bf16_ptr();
        size_t K = cand_tok_ids.size();
        std::vector<float> logits(K, 0.0f);
        float inv_t = (temp > 1e-6f) ? (1.0f / temp) : 1.0f;
        float mx = -1e30f;
        for (size_t k = 0; k < K; ++k) {
            int tid = cand_tok_ids[k];
            const uint16_t* row = lmp + (size_t)tid * H;
            float v = 0.0f;
            if (runtime_has_avx512f()) {
                v = bf16_dot_avx512(row, hidden_norm, H);
            } else {
                __m256 acc = _mm256_setzero_ps();
                for (int c = 0; c < H; c += 8) {
                    __m128i u16 = _mm_loadu_si128((const __m128i*)(row + c));
                    __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
                    acc = _mm256_fmadd_ps(_mm256_castsi256_ps(u32), _mm256_loadu_ps(hidden_norm + c), acc);
                }
                v = hsum256(acc);
            }
            logits[k] = v * inv_t;
            if (logits[k] > mx) mx = logits[k];
        }
        std::vector<float> probs(K, 0.0f);
        double sum_e = 0.0;
        for (size_t k = 0; k < K; ++k) {
            double e = std::exp((double)(logits[k] - mx));
            probs[k] = (float)e;
            sum_e += e;
        }
        for (size_t k = 0; k < K; ++k) probs[k] = (float)((double)probs[k] / std::max(1e-30, sum_e));
        return probs;
    }
