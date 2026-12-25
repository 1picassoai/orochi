// jit_sidebrain.inc — Live Pure-Vulkan 1.2 Just-in-Time (JIT) Side-Brain Trainer for DenseVulkanEngine
// Wraps orochi::ttt::EphemeralTTT on the engine's existing VkDevice (<= 64 MB extra VRAM, 0% CUDA, 0% Python).

    bool ensure_jit_ttt() {
        if (jit_ttt_init) return true;
        const auto& C = model.cfg;
        const uint16_t* lmp = model.lm_bf16_ptr();
        if (!lmp || dev == VK_NULL_HANDLE || C.hidden_size <= 0 || C.vocab_size <= 0) {
            return false;
        }
        if (!jit_ttt.init(dev, phys, queue, qfamily,
                          train_matmul_spv, train_matmul_spv_len,
                          train_adamw_spv, train_adamw_spv_len,
                          C.hidden_size, C.vocab_size, lmp,
                          /*side_rank=*/192, /*num_blocks=*/2, /*k_taps=*/1)) {
            return false;
        }
        jit_ttt.set_lm_params(C.logit_scale, C.final_logit_softcapping);
        jit_delta_h.assign((size_t)C.hidden_size, 0.0f);
        jit_h_adapt.assign((size_t)C.hidden_size, 0.0f);
        jit_last_h_bf16.assign((size_t)C.hidden_size, 0u);
        jit_ttt_init = true;
        std::printf("[OROCHI JIT] Pure-Vulkan Live Side-Brain online | H=%d V=%d R=192 D=2 K=1 | Adapter=%.2f MB FP32\n",
                    C.hidden_size, C.vocab_size, jit_ttt.adapter_mb());
        std::fflush(stdout);
        return true;
    }

    inline bool jit_active() const {
        return jit_ttt_init && jit_ttt.is_active();
    }

    orochi::ttt::TrainResult jit_train_pair(const std::vector<int>& prompt_ids,
                                            const std::vector<int>& target_ids,
                                            const orochi::ttt::TrainConfig& cfg) {
        orochi::ttt::TrainResult res{};
        if (!ensure_jit_ttt() || prompt_ids.empty() || target_ids.empty()) return res;

        const auto& C = model.cfg;
        const int H = C.hidden_size;
        std::vector<int> seq = prompt_ids;
        seq.insert(seq.end(), target_ids.begin(), target_ids.end());
        int max_t = std::min(max_ctx - 4, std::max(16, cfg.max_seq_len));
        if ((int)seq.size() > max_t + 1) {
            seq.resize((size_t)max_t + 1);
        }
        const int T = (int)seq.size() - 1;
        if (T <= 1) return res;

        std::vector<uint16_t> taps_bf16((size_t)T * (size_t)H, 0u);
        std::vector<int> in_ids(T), tgt_ids(T);
        std::vector<uint8_t> loss_mask(T, 0u);

        reset();
        jit_capture_hidden = true;
        for (int t = 0; t < T; ++t) {
            in_ids[t] = seq[t];
            tgt_ids[t] = seq[t + 1];
            loss_mask[t] = (t >= (int)prompt_ids.size() - 1) ? 1u : 0u;
            step(in_ids[t], t, false);
            std::memcpy(taps_bf16.data() + (size_t)t * (size_t)H,
                        jit_last_h_bf16.data(),
                        (size_t)H * sizeof(uint16_t));
        }
        jit_capture_hidden = false;
        reset();

        res = jit_ttt.train_on_task(taps_bf16, T, in_ids, tgt_ids, loss_mask, cfg);
        jit_steps_total += res.steps_run;
        jit_last_loss_before = res.full_vocab_loss_before > 0.0f ? res.full_vocab_loss_before : res.loss_before;
        jit_last_loss_after  = res.full_vocab_loss_after  > 0.0f ? res.full_vocab_loss_after  : res.loss_after;
        jit_last_train_ms    = res.train_ms;
        jit_ttt.reset_live_kv();
        std::printf("[OROCHI JIT TRAIN] backend=%s | steps=%d | targets=%d | full_loss: %.4f -> %.4f | active_loss: %.4f -> %.4f | %.1f ms | vram=%.2f MB\n",
                    res.backend.c_str(), res.steps_run, res.target_tokens,
                    res.full_vocab_loss_before, res.full_vocab_loss_after,
                    res.loss_before, res.loss_after, res.train_ms, res.vram_mb);
        std::fflush(stdout);
        return res;
    }

    orochi::ttt::WipeProof jit_reset_adapter() {
        orochi::ttt::WipeProof wp{};
        if (jit_ttt_init) {
            wp = jit_ttt.wipe_task(0, 0);
        }
        jit_steps_total = 0;
        jit_last_loss_before = 0.0f;
        jit_last_loss_after = 0.0f;
        jit_last_train_ms = 0.0;
        return wp;
    }
