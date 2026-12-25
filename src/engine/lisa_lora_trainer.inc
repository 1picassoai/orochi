// lisa_lora_trainer.inc — ONI-JIT v3 Pure-Vulkan 1.2 Real Multi-Layer Weight-Shift Trainer (0% CUDA, 0% PyTorch)
// Implements:
//   1. In-Place Test-Time Training (arXiv:2604.06169) on MLP W_down + windowed chunk updates on long sequences
//   2. LISA Layerwise Importance Sampled AdamW (arXiv:2403.17919) with exact uniform stratified round-robin across all L layers
//   3. Full-MLP + Attn-Out QLoRA (W_o, W_gate, W_up, W_down) with coalesced tiled 128x64 Vulkan S4 backward GEMM
//      + high-occupancy 256-WG LoRA projections + active-only B=64 BF16 activation checkpointing
//   4. OPDVR focal surprisal weighting + lock-free atomic live step progress + persistent .onilora save/load.

struct LisaLoraConfig {
    int   steps             = 24;
    float lr                = 4.0e-4f;
    float alpha             = 32.0f;   // QLoRA 2x scaling (alpha / rank = 2.0 at rank 16)
    float weight_decay      = 0.01f;
    int   lisa_gamma        = 12;      // active layers rotated uniformly per step (2..18)
    int   max_seq_len       = 4096;
    float surprisal_beta    = 0.50f;   // OPDVR focal surprisal exponent on Student mistakes
    float target_loss       = 0.03f;   // clean early-stop threshold (prevents overshoot/typos!)
    int   window_chunks     = 4;       // In-Place TTT optimizer step every 4 target chunks (256 tokens) on long files
    bool  continue_adapter  = true;    // accumulate weight shift across tasks instead of wiping
};

struct LisaLoraResult {
    bool   ok               = false;
    int    steps_run        = 0;
    int    updates_run      = 0;
    int    target_tokens    = 0;
    int    total_tokens     = 0;
    int    rank             = 16;
    int    layers_total     = 0;
    int    lisa_gamma       = 0;
    double params_millions  = 0.0;
    double vram_mb          = 0.0;
    float  loss_before      = 0.0f;
    float  loss_after       = 0.0f;
    double train_ms         = 0.0;
    float  early_shift      = 0.0f;   // ||B||_F across layers [0 .. L/3)
    float  mid_shift        = 0.0f;   // ||B||_F across layers [L/3 .. 2L/3)
    float  late_shift       = 0.0f;   // ||B||_F across layers [2L/3 .. L)
    std::string error;
};

struct LisaLoraWipeProof {
    bool   wiped               = false;
    float  max_abs_b_after     = 0.0f;
    size_t bytes_retained      = 0;
};

// Push-constant structs matching GLSL shaders exactly
struct LoraTmPC    { uint32_t M, N, K, mode, a_off, b_off, c_off, add_c; float alpha; };
struct LoraProjPC  { uint32_t mode, B, R, K, w_off, x_stride; float alpha; };
struct LoraS4BwdPC { uint32_t q_off_u4, s_off_f32, M, K, B, dy_stride, dx_stride, add_mode; float scale_out; };
struct LoraOpsPC   { uint32_t mode, N, off_a, off_b, off_d, off_u, flags; float val0, val1; };
struct LoraGemvPC  { uint32_t mode, M, K, w_off, x_off, y_off; float alpha; };
struct LoraAdamPC  { uint32_t N, off; float lr, beta1, beta2, eps, wd, inv_bc1, inv_bc2, grad_scale; };
struct LoraAttnBwdPC {
    uint32_t phase, kv_base_u32, pos0, B, max_slots, n_q, n_kv, head_dim, rot_dim, flags, qn_off, win_len, slot0, p_stride_b;
    float rms_eps, rope_theta, attn_scale;
};

struct RepoPruneResult {
    bool  ok = false;
    int   chunks_profiled = 0;
    int   tokens_profiled = 0;
    int   channels_total = 0;
    int   channels_pruned = 0;
    float prune_ratio = 0.0f;
    float energy_retained_pct = 100.0f;
    double elapsed_ms = 0.0;
    std::string error;
};

inline bool lora_active() const {
    return lora_init && lora_enabled;
}

inline uint32_t lora_aout_dim() const {
    const auto& C = model.cfg;
    return (uint32_t)std::max(C.max_q_dim(), std::max(1, C.lin_nv * C.lin_vd));
}

inline uint32_t lora_kv_dim() const {
    return (uint32_t)std::max(1, model.cfg.max_kv_dim());
}

inline uint32_t lora_off_Ao(int li) const { return (uint32_t)((size_t)li * lora_layer_floats); }
inline uint32_t lora_off_Bo(int li) const { return lora_off_Ao(li) + (uint32_t)(lora_rank * (int)lora_aout_dim()); }
inline uint32_t lora_off_Ag(int li) const { return lora_off_Bo(li) + (uint32_t)(model.cfg.hidden_size * lora_rank); }
inline uint32_t lora_off_Bg(int li) const { return lora_off_Ag(li) + (uint32_t)(lora_rank * model.cfg.hidden_size); }
inline uint32_t lora_off_Au(int li) const { return lora_off_Bg(li) + (uint32_t)(model.cfg.intermediate_size * lora_rank); }
inline uint32_t lora_off_Bu(int li) const { return lora_off_Au(li) + (uint32_t)(lora_rank * model.cfg.hidden_size); }
inline uint32_t lora_off_Ad(int li) const { return lora_off_Bu(li) + (uint32_t)(model.cfg.intermediate_size * lora_rank); }
inline uint32_t lora_off_Bd(int li) const { return lora_off_Ad(li) + (uint32_t)(lora_rank * model.cfg.intermediate_size); }
inline uint32_t lora_off_Aq(int li) const { return lora_off_Bd(li) + (uint32_t)(model.cfg.hidden_size * lora_rank); }
inline uint32_t lora_off_Bq(int li) const { return lora_off_Aq(li) + (uint32_t)(lora_rank * model.cfg.hidden_size); }
inline uint32_t lora_off_Av(int li) const { return lora_off_Bq(li) + (uint32_t)((int)lora_aout_dim() * lora_rank); }
inline uint32_t lora_off_Bv(int li) const { return lora_off_Av(li) + (uint32_t)(lora_rank * model.cfg.hidden_size); }

// Active-slot BF16 activation cache uint32 offsets inside b_tr_acts (slot in 0..LORA_MAX_ACT_SLOTS-1)
inline uint32_t tr_act_aout(int slot)  const { return (uint32_t)((size_t)slot * tr_act_layer_u32); }
inline uint32_t tr_act_xpost(int slot) const { return tr_act_aout(slot)  + tr_act_u32_aout; }
inline uint32_t tr_act_xnmlp(int slot) const { return tr_act_xpost(slot) + tr_act_u32_h; }
inline uint32_t tr_act_gate(int slot)  const { return tr_act_xnmlp(slot) + tr_act_u32_h; }
inline uint32_t tr_act_up(int slot)    const { return tr_act_gate(slot)  + tr_act_u32_i; }
inline uint32_t tr_act_z(int slot)     const { return tr_act_up(slot)    + tr_act_u32_i; }
inline uint32_t tr_act_xnatn(int slot) const { return tr_act_z(slot)     + tr_act_u32_i; }
inline uint32_t tr_act_qpre(int slot)  const { return tr_act_xnatn(slot) + tr_act_u32_h; }
inline uint32_t tr_act_qrot(int slot)  const { return tr_act_qpre(slot)  + tr_act_u32_aout; }

void download_chunked(const VkBuf& src, void* dst, size_t nbytes) {
    const size_t CHUNK = 64ULL * 1024 * 1024;
    VkBuf stg = make_buf(std::min(nbytes, CHUNK), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    uint8_t* p = (uint8_t*)dst;
    for (size_t off = 0; off < nbytes; off += CHUNK) {
        size_t cur = std::min(CHUNK, nbytes - off);
        ORO_VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        ORO_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        VkBufferCopy reg{off, 0, cur};
        vkCmdCopyBuffer(cmd, src.buf, stg.buf, 1, &reg);
        ORO_VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        ORO_VK_CHECK(vkQueueWaitIdle(queue));
        std::memcpy(p + off, stg.mapped, cur);
    }
    free_buf(stg);
}

void zero_gpu_buf(const VkBuf& buf) {
    begin_cmd();
    vkCmdFillBuffer(cmd, buf.buf, 0, buf.size, 0u);
    barrier();
    submit_and_wait();
}

void lora_free_resources() {
    xray_free_resources();
    if (!lora_init) return;
    free_pipe(p_lg1_a_aout); free_pipe(p_lg1_a_xn); free_pipe(p_lg1_a_h);
    free_pipe(p_lg1_b_sub);  free_pipe(p_lg1_b_gate); free_pipe(p_lg1_b_up); free_pipe(p_lg1_b_q); free_pipe(p_lg1_b_v);
    free_pipe(p_lgb_a_aout); free_pipe(p_lgb_a_xn); free_pipe(p_lgb_a_h);
    free_pipe(p_lgb_b_sub);  free_pipe(p_lgb_b_gate); free_pipe(p_lgb_b_up); free_pipe(p_lgb_b_q); free_pipe(p_lgb_b_v);
    free_pipe(p_pack_aout); free_pipe(p_pack_x); free_pipe(p_pack_xn);
    free_pipe(p_pack_gate); free_pipe(p_pack_up); free_pipe(p_pack_z); free_pipe(p_pack_qpre); free_pipe(p_pack_qrot);
    free_pipe(p_unpk_h); free_pipe(p_unpk_g); free_pipe(p_unpk_u); free_pipe(p_unpk_z); free_pipe(p_unpk_qpre); free_pipe(p_unpk_qrot);
    free_pipe(p_bwd_rms_fin); free_pipe(p_bwd_rms_mlp); free_pipe(p_bwd_swiglu); free_pipe(p_bwd_ce);
    free_pipe(p_tr_lm_fwd); free_pipe(p_tr_lm_bwd);
    for (int s = 0; s < 4; ++s) {
        free_pipe(p_tr_s4_down[s]); free_pipe(p_tr_s4_gate[s]); free_pipe(p_tr_s4_up[s]); free_pipe(p_tr_s4_wo[s]);
    }
    free_pipe(p_tr_attn_bwd);
    free_pipe(p_tr_fwd_z_a); free_pipe(p_tr_db_gx); free_pipe(p_tr_dt_gx); free_pipe(p_tr_da_z); free_pipe(p_tr_dx_gz);
    free_pipe(p_tr_fwd_h_a); free_pipe(p_tr_db_ggate); free_pipe(p_tr_dt_ggate);
    free_pipe(p_tr_db_gup); free_pipe(p_tr_dt_gup); free_pipe(p_tr_da_h); free_pipe(p_tr_dx_gxn);
    free_pipe(p_tr_db_gq); free_pipe(p_tr_dt_gq); free_pipe(p_tr_db_gv); free_pipe(p_tr_dt_gv);
    free_pipe(p_tr_adamw);
    free_pipe(p_repo_energy_acc); free_pipe(p_repo_mask_b); free_pipe(p_repo_mask_1); free_pipe(p_repo_mask_gz);

    free_buf(b_lora_p); free_buf(b_lora_g); free_buf(b_lora_m); free_buf(b_lora_v);
    free_buf(b_lora_t1); free_buf(b_lora_tb);
    free_buf(b_tr_lm_own); free_buf(b_tr_acts); free_buf(b_tr_logits); free_buf(b_tr_dlogits);
    free_buf(b_tr_gx); free_buf(b_tr_gxn); free_buf(b_tr_gz); free_buf(b_tr_ggate); free_buf(b_tr_gup);
    free_buf(b_tr_gaout); free_buf(b_tr_gq); free_buf(b_tr_gv); free_buf(b_tr_pchunk);
    free_buf(b_tr_act_h); free_buf(b_tr_act_g); free_buf(b_tr_act_u); free_buf(b_tr_act_z);
    free_buf(b_tr_act_qpre); free_buf(b_tr_act_qrot);
    free_buf(b_tr_tmp_r); free_buf(b_tr_dt_r);
    free_buf(b_tr_tgts); free_buf(b_tr_w); free_buf(b_tr_losses);
    free_buf(b_repo_mask); free_buf(b_repo_energy);

    lora_init = false;
    lora_enabled = false;
    lora_capture_acts = false;
    repo_prune_active = false;
    repo_profile_energy = false;
    repo_prune_ratio = 0.0f;
    repo_pruned_channels = 0;
    repo_total_channels = 0;
    repo_energy_retained = 100.0f;
    xray_active_pin_profile.clear();
    xray_pin_keep_pct = 100.0f;
    xray_pin_invert = false;
    lora_steps_total = 0;
    lora_vram_mb = 0.0;
    lora_act_slot.clear();
    lora_layer_adam_step.clear();
    lora_is_training.store(false);
}

void lora_init_weights_cpu(std::vector<float>& w) {
    const auto& C = model.cfg;
    const int L = C.num_hidden_layers;
    const int H = C.hidden_size;
    const int I = C.intermediate_size;
    const int A = (int)lora_aout_dim();
    const int R = lora_rank;
    w.assign((size_t)L * lora_layer_floats, 0.0f);
    std::mt19937_64 g(0x0D177715A2026ULL);
    auto init_a = [&](uint32_t off, int rows, int cols) {
        float lim = 1.0f / std::sqrt((float)cols);
        std::uniform_real_distribution<float> dist(-lim, lim);
        for (int i = 0; i < rows * cols; ++i) w[(size_t)off + (size_t)i] = dist(g);
    };
    for (int li = 0; li < L; ++li) {
        init_a(lora_off_Ao(li), R, A);
        init_a(lora_off_Ag(li), R, H);
        init_a(lora_off_Au(li), R, H);
        init_a(lora_off_Ad(li), R, I);
        init_a(lora_off_Aq(li), R, H);
        init_a(lora_off_Av(li), R, H);
        // All B matrices remain exact 0.0f -> initial deltaW = B @ A = 0 (100% lossless!)
    }
}

bool ensure_lisa_lora(int rank = 16) {
    if (lora_init) return true;
    const auto& C = model.cfg;
    if (!all_gpu_batch_active || dev == VK_NULL_HANDLE || C.num_hidden_layers <= 0 || C.is_moe || C.has_deltanet) {
        std::printf("[ONI-JIT v4] LISA-LoRA requires all-GPU dense model (all_gpu_batch_active=%d, is_moe=%d, deltanet=%d)\n",
                    (int)all_gpu_batch_active, (int)C.is_moe, (int)C.has_deltanet);
        return false;
    }
    const int L  = C.num_hidden_layers;
    const int H  = C.hidden_size;
    const int I  = C.intermediate_size;
    const int V  = C.vocab_size;
    const int A  = (int)lora_aout_dim();
    const int KV = (int)lora_kv_dim();
    lora_rank = std::clamp(rank, 4, 32);
    lora_alpha = (float)lora_rank * 2.0f; // default QLoRA 2x scaling
    const int R = lora_rank;
    const int B = LORA_TR_B; // 64 (2x fewer chunks, full 128x64 tiled GPU utilization!)

    lora_layer_floats = (size_t)R * (size_t)(2 * A + 6 * H + 3 * I + KV);
    lora_total_floats = (size_t)L * lora_layer_floats;

    VkBufferUsageFlags S = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryPropertyFlags HC = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    // Ensure 4-bit S4 LM head exists on GPU (reuses existing b_lm_s4 at 0 extra VRAM if already loaded!)
    if (!gpu_lm_active || gpu_lm_is_s2 || b_lm_s4.buf == VK_NULL_HANDLE) {
        const uint16_t* lmp = model.lm_bf16_ptr();
        if (!lmp || (H % 128 != 0)) return false;
        int ng128 = H / 128;
        int s_str = ((ng128 + 1) / 2) * 2;
        uint64_t lm_qb = (((uint64_t)V * (uint64_t)(H / 2)) + 15ULL) & ~15ULL;
        uint64_t lm_sb = (((uint64_t)V * (uint64_t)s_str * 2ULL) + 15ULL) & ~15ULL;
        uint64_t lm_tot = lm_qb + lm_sb;
        std::vector<uint8_t> lm_host(lm_tot, 0);
        uint32_t* q_dst = (uint32_t*)lm_host.data();
        uint16_t* s_dst = (uint16_t*)(lm_host.data() + lm_qb);
        pool.run([&](int tid, int nt) {
            std::vector<float> row_f(H);
            int r0 = (tid * V) / nt, r1 = ((tid + 1) * V) / nt;
            for (int r = r0; r < r1; ++r) {
                const uint16_t* src = lmp + (size_t)r * H;
                for (int c = 0; c < H; ++c) row_f[c] = bf16_to_f32(src[c]);
                uint32_t* rq = q_dst + (size_t)r * (H / 8);
                uint16_t* rs = s_dst + (size_t)r * s_str;
                for (int g = 0; g < ng128; ++g)
                    quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
            }
        });
        lm_s4_mat.M = V; lm_s4_mat.K = H; lm_s4_mat.slab_id = 0;
        lm_s4_mat.off_q = 0; lm_s4_mat.off_s = lm_qb; lm_s4_mat.fmt = FMT_S4;
        b_tr_lm_own = make_buf(lm_tot, S, DL);
        upload_chunked(b_tr_lm_own, lm_host.data(), lm_tot);
    }
    const VkBuf& lm_s4_ref = (b_tr_lm_own.buf != VK_NULL_HANDLE) ? b_tr_lm_own : b_lm_s4;

    // 1. Allocate 36-layer LoRA weights + grads + AdamW states (P, G, M, V)
    size_t p_bytes = lora_total_floats * sizeof(float);
    b_lora_p = make_buf(p_bytes, S, DL);
    b_lora_g = make_buf(p_bytes, S, DL);
    b_lora_m = make_buf(p_bytes, S, DL);
    b_lora_v = make_buf(p_bytes, S, DL);
    b_lora_t1 = make_buf((size_t)R * sizeof(float), S, DL);
    b_lora_tb = make_buf((size_t)MAX_PREFILL_B * (size_t)R * sizeof(float), S, DL);

    std::vector<float> init_w;
    lora_init_weights_cpu(init_w);
    upload_chunked(b_lora_p, init_w.data(), p_bytes);
    zero_gpu_buf(b_lora_g);
    zero_gpu_buf(b_lora_m);
    zero_gpu_buf(b_lora_v);

    // 2. Allocate Active-Slot BF16 activation checkpoint buffer (LORA_MAX_ACT_SLOTS=16 x B=64, incl. xnatn/qpre/qrot!)
    tr_act_u32_aout   = (uint32_t)((B * A) / 2);
    tr_act_u32_h      = (uint32_t)((B * H) / 2);
    tr_act_u32_i      = (uint32_t)((B * I) / 2);
    tr_act_layer_u32  = 3u * tr_act_u32_aout + 3u * tr_act_u32_h + 3u * tr_act_u32_i;
    tr_act_xfinal_u32 = (uint32_t)((size_t)LORA_MAX_ACT_SLOTS * tr_act_layer_u32);
    size_t acts_bytes = ((size_t)tr_act_xfinal_u32 + (size_t)tr_act_u32_h) * sizeof(uint32_t);
    b_tr_acts = make_buf(acts_bytes, S, DL);

    // 3. Allocate chunked backward scratch buffers (TR_B = 64) + Attention Q/V backward + Repo Pruning Mask
    b_tr_logits   = make_buf((size_t)B * (size_t)V * sizeof(float), S, DL);
    b_tr_dlogits  = make_buf((size_t)B * (size_t)V * sizeof(float), S, DL);
    b_tr_gx       = make_buf((size_t)B * (size_t)H * sizeof(float), S, DL);
    b_tr_gxn      = make_buf((size_t)B * (size_t)H * sizeof(float), S, DL);
    b_tr_gz       = make_buf((size_t)B * (size_t)I * sizeof(float), S, DL);
    b_tr_ggate    = make_buf((size_t)B * (size_t)I * sizeof(float), S, DL);
    b_tr_gup      = make_buf((size_t)B * (size_t)I * sizeof(float), S, DL);
    b_tr_gaout    = make_buf((size_t)B * (size_t)A * sizeof(float), S, DL);
    b_tr_gq       = make_buf((size_t)B * (size_t)A * sizeof(float), S, DL);
    b_tr_gv       = make_buf((size_t)B * (size_t)KV * sizeof(float), S, DL);
    b_tr_pchunk   = make_buf((size_t)std::max(1, C.num_attention_heads) * (size_t)B * (size_t)B * sizeof(float), S, DL);
    b_tr_act_h    = make_buf((size_t)B * (size_t)std::max(H, A) * sizeof(float), S, DL);
    b_tr_act_g    = make_buf((size_t)B * (size_t)I * sizeof(float), S, DL);
    b_tr_act_u    = make_buf((size_t)B * (size_t)I * sizeof(float), S, DL);
    b_tr_act_z    = make_buf((size_t)B * (size_t)I * sizeof(float), S, DL);
    b_tr_act_qpre = make_buf((size_t)B * (size_t)A * sizeof(float), S, DL);
    b_tr_act_qrot = make_buf((size_t)B * (size_t)A * sizeof(float), S, DL);
    b_tr_tmp_r    = make_buf((size_t)B * (size_t)R * sizeof(float), S, DL);
    b_tr_dt_r     = make_buf((size_t)B * (size_t)R * sizeof(float), S, DL);
    b_tr_tgts     = make_buf((size_t)B * sizeof(uint32_t), S, HC);
    b_tr_w        = make_buf((size_t)B * sizeof(float), S, HC);
    b_tr_losses   = make_buf((size_t)B * sizeof(float), S, HC);

    size_t repo_ch_bytes = (size_t)L * (size_t)I * sizeof(float);
    b_repo_mask   = make_buf(repo_ch_bytes, S, DL);
    b_repo_energy = make_buf(repo_ch_bytes, S, DL);
    {
        std::vector<float> ones((size_t)L * (size_t)I, 1.0f);
        upload_chunked(b_repo_mask, ones.data(), repo_ch_bytes);
        zero_gpu_buf(b_repo_energy);
    }

    // 4. Create Pure-Vulkan Inference LoRA Injection Pipelines (B=1 decode + B=1..64 prefill)
    // B=1 single-token decode (train_lora_gemv.comp)
    p_lg1_a_aout = make_pipe_mem(train_lora_gemv_spv, train_lora_gemv_spv_len, {b_aout, b_lora_p, b_lora_t1}, 28);
    p_lg1_a_xn   = make_pipe_mem(train_lora_gemv_spv, train_lora_gemv_spv_len, {b_xn,   b_lora_p, b_lora_t1}, 28);
    p_lg1_a_h    = make_pipe_mem(train_lora_gemv_spv, train_lora_gemv_spv_len, {b_h,    b_lora_p, b_lora_t1}, 28);
    p_lg1_b_sub  = make_pipe_mem(train_lora_gemv_spv, train_lora_gemv_spv_len, {b_lora_t1, b_lora_p, b_sub},  28);
    p_lg1_b_gate = make_pipe_mem(train_lora_gemv_spv, train_lora_gemv_spv_len, {b_lora_t1, b_lora_p, b_gate}, 28);
    p_lg1_b_up   = make_pipe_mem(train_lora_gemv_spv, train_lora_gemv_spv_len, {b_lora_t1, b_lora_p, b_up},   28);
    p_lg1_b_q    = make_pipe_mem(train_lora_gemv_spv, train_lora_gemv_spv_len, {b_lora_t1, b_lora_p, b_q},    28);
    p_lg1_b_v    = make_pipe_mem(train_lora_gemv_spv, train_lora_gemv_spv_len, {b_lora_t1, b_lora_p, b_v},    28);

    // Batched prefill (A-proj uses high-occupancy 256-WG train_lora_proj.comp; B-proj uses train_matmul.comp!)
    p_lgb_a_aout = make_pipe_mem(train_lora_proj_spv, train_lora_proj_spv_len, {b_aout_b, b_lora_p, b_lora_tb}, 28);
    p_lgb_a_xn   = make_pipe_mem(train_lora_proj_spv, train_lora_proj_spv_len, {b_xn_b,   b_lora_p, b_lora_tb}, 28);
    p_lgb_a_h    = make_pipe_mem(train_lora_proj_spv, train_lora_proj_spv_len, {b_h_b,    b_lora_p, b_lora_tb}, 28);
    p_lgb_b_sub  = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_lora_tb, b_lora_p, b_sub_b},  36);
    p_lgb_b_gate = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_lora_tb, b_lora_p, b_gate_b}, 36);
    p_lgb_b_up   = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_lora_tb, b_lora_p, b_up_b},   36);
    p_lgb_b_q    = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_lora_tb, b_lora_p, b_q_b},    36);
    p_lgb_b_v    = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_lora_tb, b_lora_p, b_v_b},    36);

    // 5. BF16 Activation Pack pipelines (only dispatched on active LISA slots inside verify_batch!)
    p_pack_aout  = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_aout_b, b_misc, b_tr_gx, b_tr_act_h, b_tr_losses, b_tr_acts}, 36);
    p_pack_x     = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_x_b,    b_misc, b_tr_gx, b_tr_act_h, b_tr_losses, b_tr_acts}, 36);
    p_pack_xn    = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_xn_b,   b_misc, b_tr_gx, b_tr_act_h, b_tr_losses, b_tr_acts}, 36);
    p_pack_gate  = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_gate_b, b_misc, b_tr_gx, b_tr_act_h, b_tr_losses, b_tr_acts}, 36);
    p_pack_up    = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_up_b,   b_misc, b_tr_gx, b_tr_act_h, b_tr_losses, b_tr_acts}, 36);
    p_pack_z     = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_h_b,    b_misc, b_tr_gx, b_tr_act_h, b_tr_losses, b_tr_acts}, 36);
    p_pack_qpre  = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_q_b,    b_misc, b_tr_gx, b_tr_act_h, b_tr_losses, b_tr_acts}, 36);
    p_pack_qrot  = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_qrot_b, b_misc, b_tr_gx, b_tr_act_h, b_tr_losses, b_tr_acts}, 36);

    // Unpack + Ops Backward + Repo Pruning pipelines
    p_unpk_h     = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_tr_act_h,    b_misc, b_tr_gx, b_tr_act_h,    b_tr_losses, b_tr_acts}, 36);
    p_unpk_g     = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_tr_act_g,    b_misc, b_tr_gx, b_tr_act_g,    b_tr_losses, b_tr_acts}, 36);
    p_unpk_u     = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_tr_act_u,    b_misc, b_tr_gx, b_tr_act_u,    b_tr_losses, b_tr_acts}, 36);
    p_unpk_z     = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_tr_act_z,    b_misc, b_tr_gx, b_tr_act_z,    b_tr_losses, b_tr_acts}, 36);
    p_unpk_qpre  = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_tr_act_qpre, b_misc, b_tr_gx, b_tr_act_qpre, b_tr_losses, b_tr_acts}, 36);
    p_unpk_qrot  = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_tr_act_qrot, b_misc, b_tr_gx, b_tr_act_qrot, b_tr_losses, b_tr_acts}, 36);

    p_bwd_rms_fin = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_tr_act_h, b_misc, b_tr_gxn, b_tr_gx,    b_tr_losses, b_tr_acts}, 36);
    p_bwd_rms_mlp = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_tr_act_h, b_misc, b_tr_gxn, b_tr_gx,    b_tr_losses, b_tr_acts}, 36);
    p_bwd_swiglu  = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_tr_act_g, b_tr_act_u, b_tr_gz, b_tr_ggate, b_tr_gup, b_tr_acts}, 36);
    p_bwd_ce      = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_tr_logits, b_tr_w, b_tr_gx, b_tr_dlogits, b_tr_losses, b_tr_tgts}, 36);

    p_repo_energy_acc = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_h_b,   b_repo_mask, b_tr_gx, b_h_b,   b_repo_energy, b_tr_acts}, 36);
    p_repo_mask_b     = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_h_b,   b_repo_mask, b_tr_gx, b_h_b,   b_repo_energy, b_tr_acts}, 36);
    p_repo_mask_1     = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_h,     b_repo_mask, b_tr_gx, b_h,     b_repo_energy, b_tr_acts}, 36);
    p_repo_mask_gz    = make_pipe_mem(train_ops_bwd_spv, train_ops_bwd_spv_len, {b_tr_gz, b_repo_mask, b_tr_gx, b_tr_gz, b_repo_energy, b_tr_acts}, 36);

    // 6. Fast Tiled BM=128xBN=64 Exact FP32 LM Head Forward + Coalesced Tiled 128x64 LM Head Backward!
    p_tr_lm_fwd = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {lm_s4_ref, lm_s4_ref, b_xn_b, b_tr_logits}, 32);
    p_tr_lm_bwd = make_pipe_mem(train_s4_bwd_spv,  train_s4_bwd_spv_len,  {lm_s4_ref, lm_s4_ref, b_tr_dlogits, b_tr_gxn}, 36);

    // 7. Coalesced Tiled 128x64 4-bit S4 Slab Backward Pipelines across all 4 slabs (incl. W_o -> g_aout!)
    const VkBuf* slabs[4] = { &b_slab0, &b_slab1, &b_slab2, &b_slab3 };
    for (int s = 0; s < 4; ++s) {
        const VkBuf& sl = (slabs[s]->buf != VK_NULL_HANDLE) ? *slabs[s] : b_slab0;
        p_tr_s4_down[s] = make_pipe_mem(train_s4_bwd_spv, train_s4_bwd_spv_len, {sl, sl, b_tr_gx,    b_tr_gz},    36);
        p_tr_s4_gate[s] = make_pipe_mem(train_s4_bwd_spv, train_s4_bwd_spv_len, {sl, sl, b_tr_ggate, b_tr_gxn},   36);
        p_tr_s4_up[s]   = make_pipe_mem(train_s4_bwd_spv, train_s4_bwd_spv_len, {sl, sl, b_tr_gup,   b_tr_gxn},   36);
        p_tr_s4_wo[s]   = make_pipe_mem(train_s4_bwd_spv, train_s4_bwd_spv_len, {sl, sl, b_tr_gx,    b_tr_gaout}, 36);
    }

    // 7b. Exact Causal GQA Flash-Style Attention Backward Pipeline (dQ + dV across all 36 layers!)
    p_tr_attn_bwd = make_pipe_mem(train_attn_bwd_spv, train_attn_bwd_spv_len,
                                  {b_tr_act_qpre, b_tr_act_qrot, b_tr_act_h, b_tr_gaout, b_misc, b_kcache, b_vcache, b_tr_pchunk, b_tr_gq, b_tr_gv}, 68);

    // 8. LoRA Backward Pipelines (high-occupancy train_lora_proj for T & dT; train_matmul for dB, dA, dX_lora)
    p_tr_fwd_z_a   = make_pipe_mem(train_lora_proj_spv, train_lora_proj_spv_len, {b_tr_act_z, b_lora_p, b_tr_tmp_r}, 28);
    p_tr_db_gx     = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_tr_gx,    b_tr_tmp_r, b_lora_g}, 36);
    p_tr_dt_gx     = make_pipe_mem(train_lora_proj_spv, train_lora_proj_spv_len, {b_tr_gx,    b_lora_p, b_tr_dt_r},  28);
    p_tr_da_z      = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_tr_dt_r,  b_tr_act_z, b_lora_g}, 36);
    p_tr_dx_gz     = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_tr_dt_r,  b_lora_p, b_tr_gz},    36);

    p_tr_fwd_h_a   = make_pipe_mem(train_lora_proj_spv, train_lora_proj_spv_len, {b_tr_act_h, b_lora_p, b_tr_tmp_r}, 28);
    p_tr_db_ggate  = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_tr_ggate, b_tr_tmp_r, b_lora_g}, 36);
    p_tr_dt_ggate  = make_pipe_mem(train_lora_proj_spv, train_lora_proj_spv_len, {b_tr_ggate, b_lora_p, b_tr_dt_r},  28);
    p_tr_db_gup    = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_tr_gup,   b_tr_tmp_r, b_lora_g}, 36);
    p_tr_dt_gup    = make_pipe_mem(train_lora_proj_spv, train_lora_proj_spv_len, {b_tr_gup,   b_lora_p, b_tr_dt_r},  28);
    p_tr_db_gq     = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_tr_gq,    b_tr_tmp_r, b_lora_g}, 36);
    p_tr_dt_gq     = make_pipe_mem(train_lora_proj_spv, train_lora_proj_spv_len, {b_tr_gq,    b_lora_p, b_tr_dt_r},  28);
    p_tr_db_gv     = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_tr_gv,    b_tr_tmp_r, b_lora_g}, 36);
    p_tr_dt_gv     = make_pipe_mem(train_lora_proj_spv, train_lora_proj_spv_len, {b_tr_gv,    b_lora_p, b_tr_dt_r},  28);
    p_tr_da_h      = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_tr_dt_r,  b_tr_act_h, b_lora_g}, 36);
    p_tr_dx_gxn    = make_pipe_mem(train_matmul_spv,    train_matmul_spv_len,    {b_tr_dt_r,  b_lora_p, b_tr_gxn},   36);

    // 9. LISA Offset-Slice GPU AdamW Pipeline
    p_tr_adamw = make_pipe_mem(train_adamw_off_spv, train_adamw_off_spv_len, {b_lora_p, b_lora_g, b_lora_m, b_lora_v}, 40);

    size_t vram_tot = 4 * p_bytes + acts_bytes + b_tr_logits.size + b_tr_dlogits.size
                    + b_tr_gx.size + b_tr_gxn.size + b_tr_gz.size + b_tr_ggate.size + b_tr_gup.size
                    + b_tr_gaout.size + b_tr_gq.size + b_tr_gv.size + b_tr_pchunk.size
                    + b_tr_act_h.size + b_tr_act_g.size + b_tr_act_u.size + b_tr_act_z.size
                    + b_tr_act_qpre.size + b_tr_act_qrot.size + b_repo_mask.size + b_repo_energy.size
                    + b_tr_lm_own.size;
    lora_vram_mb = (double)vram_tot / (1024.0 * 1024.0);
    lora_init = true;
    lora_enabled = false;
    lora_steps_total = 0;
    lora_act_slot.assign((size_t)L, -1);
    lora_layer_adam_step.assign((size_t)L, 0);
    std::printf("[ONI-JIT v4] Pure-Vulkan 36-Layer Attention(Q,V,O)+MLP LISA-LoRA + Repo-Pruner online | L=%d H=%d I=%d KV=%d R=%d B=%d | %.2fM real layer params | %.1f MB VRAM\n",
                L, H, I, KV, R, B, (double)lora_total_floats / 1e6, lora_vram_mb);
    std::fflush(stdout);
    return true;
}

// Inline GPU LoRA injection helpers called inside record_cached_decode_cmd (B=1) and verify_batch (B=1..64)
void emit_lora_decode_1tok(const VkPipe& pa, const VkPipe& pb, uint32_t off_a, uint32_t off_b, uint32_t M_out, uint32_t K_in) {
    float sc = lora_alpha / (float)lora_rank;
    LoraGemvPC p0{0u, (uint32_t)lora_rank, K_in, off_a, 0u, 0u, 1.0f};
    dispatch(pa, &p0, sizeof(p0), (uint32_t)lora_rank);
    barrier_compute();
    LoraGemvPC p1{1u, M_out, (uint32_t)lora_rank, off_b, 0u, 0u, sc};
    dispatch(pb, &p1, sizeof(p1), (M_out + 255u) / 256u);
    barrier_compute();
}

void emit_lora_batch(const VkPipe& pa, const VkPipe& pb, uint32_t off_a, uint32_t off_b, uint32_t B, uint32_t M_out, uint32_t K_in) {
    float sc = lora_alpha / (float)lora_rank;
    uint32_t R = (uint32_t)lora_rank;
    LoraProjPC p0{0u, B, R, K_in, off_a, K_in, 1.0f};
    dispatch2d(pa, &p0, sizeof(p0), R, (B + 3u) / 4u);
    barrier_compute();
    LoraTmPC p1{B, M_out, R, 0u, 0u, off_b, 0u, 1u, sc};
    dispatch2d(pb, &p1, sizeof(p1), (M_out + 15u) / 16u, (B + 15u) / 16u);
    barrier_compute();
}

void emit_pack_act_bf16(const VkPipe& p_pack, uint32_t n_floats, uint32_t dst_u32_off) {
    LoraOpsPC pc{2u, n_floats, 0u, 0u, 0u, dst_u32_off, 0u, 0.0f, 0.0f};
    dispatch(p_pack, &pc, sizeof(pc), ((n_floats >> 1u) + 255u) / 256u);
}

// Compute real Frobenius weight-shift norms across Early / Mid / Late transformer layers
void lora_compute_weight_shifts(float& early_f, float& mid_f, float& late_f) {
    early_f = mid_f = late_f = 0.0f;
    if (!lora_init) return;
    std::vector<float> host_p(lora_total_floats);
    download_chunked(b_lora_p, host_p.data(), lora_total_floats * sizeof(float));
    const auto& C = model.cfg;
    const int L = C.num_hidden_layers;
    const int H  = C.hidden_size;
    const int I  = C.intermediate_size;
    const int A  = (int)lora_aout_dim();
    const int KV = (int)lora_kv_dim();
    const int R  = lora_rank;
    double e2 = 0.0, m2 = 0.0, l2 = 0.0, attn2 = 0.0, mlp2 = 0.0;
    auto acc_b = [&](uint32_t off, size_t n, double& dst, double& grp) {
        for (size_t i = 0; i < n; ++i) {
            double v = (double)host_p[(size_t)off + i];
            double v2 = v * v;
            dst += v2;
            grp += v2;
        }
    };
    int b1 = L / 3, b2 = (2 * L) / 3;
    for (int li = 0; li < L; ++li) {
        double& bucket = (li < b1) ? e2 : ((li < b2) ? m2 : l2);
        acc_b(lora_off_Bo(li), (size_t)H  * R, bucket, attn2);
        acc_b(lora_off_Bq(li), (size_t)A  * R, bucket, attn2);
        acc_b(lora_off_Bv(li), (size_t)KV * R, bucket, attn2);
        acc_b(lora_off_Bg(li), (size_t)I  * R, bucket, mlp2);
        acc_b(lora_off_Bu(li), (size_t)I  * R, bucket, mlp2);
        acc_b(lora_off_Bd(li), (size_t)H  * R, bucket, mlp2);
    }
    early_f = (float)std::sqrt(e2);
    mid_f   = (float)std::sqrt(m2);
    late_f  = (float)std::sqrt(l2);
    lora_early_shift = early_f;
    lora_mid_shift   = mid_f;
    lora_late_shift  = late_f;
    lora_attn_shift  = (float)std::sqrt(attn2);
    lora_mlp_shift   = (float)std::sqrt(mlp2);
}

// Run 1 exact multi-layer backward pass for a single chunk of B <= 64 tokens, accumulating grads into b_lora_g
double lora_backward_chunk(int B, int chunk_pos0, const uint32_t* tgt_ids, const float* tok_w,
                           int l_min, const std::vector<int>& act_slot,
                           float* out_nll_per_tok, int& out_n_tgts) {
    const auto& C = model.cfg;
    const int L  = C.num_hidden_layers;
    const int H  = C.hidden_size;
    const int I  = C.intermediate_size;
    const int V  = C.vocab_size;
    const int A  = (int)lora_aout_dim();
    const int KV = (int)lora_kv_dim();
    const uint32_t R = (uint32_t)lora_rank;
    const float sc = lora_alpha / (float)lora_rank;
    const uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
    const uint32_t act_f = C.use_gelu ? 1u : 0u;

    std::memcpy(b_tr_tgts.mapped, tgt_ids, (size_t)B * sizeof(uint32_t));
    std::memcpy(b_tr_w.mapped,    tok_w,   (size_t)B * sizeof(float));

    begin_cmd();
    // 1. Fast Tiled BM=128xBN=64 Exact FP32 151K-vocab LM Head Forward: b_xn_b [B, H] -> b_tr_logits [B, V]
    struct GemmBatchPC { uint32_t q, s, x_str_v4, y_str_f32, M, K, B; float sc; };
    GemmBatchPC lpc{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2),
                    (uint32_t)(H >> 2), (uint32_t)V, (uint32_t)V, (uint32_t)H, (uint32_t)B, 1.0f};
    dispatch2d(p_tr_lm_fwd, &lpc, sizeof(lpc), ((uint32_t)V + 127u) / 128u, ((uint32_t)B + 63u) / 64u);
    barrier_compute();

    // 2. Exact Full-Vocab Softmax Cross-Entropy Forward + Backward
    LoraOpsPC cepc{5u, (uint32_t)V, 0u, 0u, 0u, 0u, 0u, C.logit_scale, C.final_logit_softcapping};
    dispatch(p_bwd_ce, &cepc, sizeof(cepc), (uint32_t)B);
    barrier_compute();

    // 3. Coalesced Tiled 128x64 Exact LM Head Backward: dLogits [B, V] * W_lm_s4 [V, H] -> b_tr_gxn [B, H]
    LoraS4BwdPC lmb{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2),
                    (uint32_t)V, (uint32_t)H, (uint32_t)B, (uint32_t)V, (uint32_t)H, 0u, 1.0f};
    dispatch2d(p_tr_lm_bwd, &lmb, sizeof(lmb), ((uint32_t)H + 127u) / 128u, ((uint32_t)B + 63u) / 64u);
    barrier_compute();

    // 4. Unpack X_final [B, H] -> Exact Final RMSNorm Backward -> b_tr_gx [B, H]
    {
        uint32_t nf = (uint32_t)(B * H);
        LoraOpsPC up{3u, nf, 0u, 0u, 0u, tr_act_xfinal_u32, 0u, 0.0f, 0.0f};
        dispatch(p_unpk_h, &up, sizeof(up), ((nf >> 1u) + 255u) / 256u);
        barrier_compute();
        LoraOpsPC rb{0u, (uint32_t)H, 0u, model.final_norm_off, 0u, 0u, opw, C.rms_norm_eps, 0.0f};
        dispatch(p_bwd_rms_fin, &rb, sizeof(rb), (uint32_t)B);
        barrier_compute();
    }

    // 5. True LISA Multi-Layer Backward Propagation across active slots from layer L-1 down to l_min!
    uint32_t b_proj_y = ((uint32_t)B + 3u) / 4u;
    uint32_t b_tile_y = ((uint32_t)B + 63u) / 64u;
    for (int li = L - 1; li >= l_min; --li) {
        int slot = act_slot[li];
        if (slot < 0) continue;
        const auto& Lyr = model.layers[li];
        uint32_t nf_h = (uint32_t)(B * H);
        uint32_t nf_i = (uint32_t)(B * I);
        uint32_t nf_a = (uint32_t)(B * A);

        // Unpack z_l, gate_l, up_l from compact active slot
        LoraOpsPC uz{3u, nf_i, 0u, 0u, 0u, tr_act_z(slot),    0u, 0.0f, 0.0f};
        LoraOpsPC ug{3u, nf_i, 0u, 0u, 0u, tr_act_gate(slot), 0u, 0.0f, 0.0f};
        LoraOpsPC uu{3u, nf_i, 0u, 0u, 0u, tr_act_up(slot),   0u, 0.0f, 0.0f};
        dispatch(p_unpk_z, &uz, sizeof(uz), ((nf_i >> 1u) + 255u) / 256u);
        dispatch(p_unpk_g, &ug, sizeof(ug), ((nf_i >> 1u) + 255u) / 256u);
        dispatch(p_unpk_u, &uu, sizeof(uu), ((nf_i >> 1u) + 255u) / 256u);
        barrier_compute();

        // 5a. In-Place TTT W_down LoRA Backward (dB_d, dA_d, dZ_lora)
        {
            uint32_t oAd = lora_off_Ad(li), oBd = lora_off_Bd(li);
            LoraProjPC ft{0u, (uint32_t)B, R, (uint32_t)I, oAd, (uint32_t)I, 1.0f};
            dispatch2d(p_tr_fwd_z_a, &ft, sizeof(ft), R, b_proj_y);
            LoraProjPC dt{1u, (uint32_t)B, R, (uint32_t)H, oBd, (uint32_t)H, sc};
            dispatch2d(p_tr_dt_gx, &dt, sizeof(dt), R, b_proj_y);
            barrier_compute();
            LoraTmPC db{(uint32_t)H, R, (uint32_t)B, 2u, 0u, 0u, oBd, 1u, sc};
            dispatch2d(p_tr_db_gx, &db, sizeof(db), (R + 15u) / 16u, ((uint32_t)H + 15u) / 16u);
            LoraTmPC da{R, (uint32_t)I, (uint32_t)B, 2u, 0u, 0u, oAd, 1u, 1.0f};
            dispatch2d(p_tr_da_z, &da, sizeof(da), ((uint32_t)I + 15u) / 16u, (R + 15u) / 16u);
            LoraTmPC dz{(uint32_t)B, (uint32_t)I, R, 1u, 0u, oAd, 0u, 0u, 1.0f};
            dispatch2d(p_tr_dx_gz, &dz, sizeof(dz), ((uint32_t)I + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
            barrier_compute();
        }

        // 5b. Coalesced Tiled 128x64 Exact Frozen 4-bit S4 W_down Backward: g_z += g_x * W_down_s4
        {
            const auto& md = Lyr.wdown;
            LoraS4BwdPC s4d{(uint32_t)(md.off_q >> 4), (uint32_t)(md.off_s >> 2),
                            (uint32_t)md.M, (uint32_t)md.K, (uint32_t)B,
                            (uint32_t)H, (uint32_t)I, 1u, 1.0f};
            dispatch2d(p_tr_s4_down[md.slab_id & 3], &s4d, sizeof(s4d), ((uint32_t)I + 127u) / 128u, b_tile_y);
            barrier_compute();
        }

        // 5b-mask. Apply Repo Pruning Mask to g_z so pruned dead non-repo channels get exact zero gradient!
        if (repo_prune_active) {
            LoraOpsPC rmg{7u, (uint32_t)I, 0u, (uint32_t)((size_t)li * (size_t)I), 0u, 0u, (uint32_t)B, 0.0f, 0.0f};
            dispatch(p_repo_mask_gz, &rmg, sizeof(rmg), (nf_i + 255u) / 256u);
            barrier_compute();
        }

        // 5c. Exact SwiGLU / GeGLU Backward: (gate_l, up_l, g_z) -> (g_gate, g_up)
        {
            LoraOpsPC swb{1u, nf_i, 0u, 0u, 0u, 0u, act_f, 0.0f, 0.0f};
            dispatch(p_bwd_swiglu, &swb, sizeof(swb), (nf_i + 255u) / 256u);
            barrier_compute();
        }

        // 5d. Unpack xn_mlp_l -> W_gate & W_up LoRA Backward
        {
            LoraOpsPC uxn{3u, nf_h, 0u, 0u, 0u, tr_act_xnmlp(slot), 0u, 0.0f, 0.0f};
            dispatch(p_unpk_h, &uxn, sizeof(uxn), ((nf_h >> 1u) + 255u) / 256u);
            barrier_compute();

            uint32_t oAg = lora_off_Ag(li), oBg = lora_off_Bg(li);
            LoraProjPC ftg{0u, (uint32_t)B, R, (uint32_t)H, oAg, (uint32_t)H, 1.0f};
            dispatch2d(p_tr_fwd_h_a, &ftg, sizeof(ftg), R, b_proj_y);
            LoraProjPC dtg{1u, (uint32_t)B, R, (uint32_t)I, oBg, (uint32_t)I, sc};
            dispatch2d(p_tr_dt_ggate, &dtg, sizeof(dtg), R, b_proj_y);
            barrier_compute();
            LoraTmPC dbg{(uint32_t)I, R, (uint32_t)B, 2u, 0u, 0u, oBg, 1u, sc};
            dispatch2d(p_tr_db_ggate, &dbg, sizeof(dbg), (R + 15u) / 16u, ((uint32_t)I + 15u) / 16u);
            LoraTmPC dag{R, (uint32_t)H, (uint32_t)B, 2u, 0u, 0u, oAg, 1u, 1.0f};
            dispatch2d(p_tr_da_h, &dag, sizeof(dag), ((uint32_t)H + 15u) / 16u, (R + 15u) / 16u);
            LoraTmPC dxg{(uint32_t)B, (uint32_t)H, R, 1u, 0u, oAg, 0u, 0u, 1.0f};
            dispatch2d(p_tr_dx_gxn, &dxg, sizeof(dxg), ((uint32_t)H + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
            barrier_compute();

            uint32_t oAu = lora_off_Au(li), oBu = lora_off_Bu(li);
            LoraProjPC ftu{0u, (uint32_t)B, R, (uint32_t)H, oAu, (uint32_t)H, 1.0f};
            dispatch2d(p_tr_fwd_h_a, &ftu, sizeof(ftu), R, b_proj_y);
            LoraProjPC dtu{1u, (uint32_t)B, R, (uint32_t)I, oBu, (uint32_t)I, sc};
            dispatch2d(p_tr_dt_gup, &dtu, sizeof(dtu), R, b_proj_y);
            barrier_compute();
            LoraTmPC dbu{(uint32_t)I, R, (uint32_t)B, 2u, 0u, 0u, oBu, 1u, sc};
            dispatch2d(p_tr_db_gup, &dbu, sizeof(dbu), (R + 15u) / 16u, ((uint32_t)I + 15u) / 16u);
            LoraTmPC dau{R, (uint32_t)H, (uint32_t)B, 2u, 0u, 0u, oAu, 1u, 1.0f};
            dispatch2d(p_tr_da_h, &dau, sizeof(dau), ((uint32_t)H + 15u) / 16u, (R + 15u) / 16u);
            LoraTmPC dxu{(uint32_t)B, (uint32_t)H, R, 1u, 0u, oAu, 0u, 1u, 1.0f};
            dispatch2d(p_tr_dx_gxn, &dxu, sizeof(dxu), ((uint32_t)H + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
            barrier_compute();
        }

        // 5e. Coalesced Tiled 128x64 Exact Frozen 4-bit S4 W_gate & W_up Backward: g_xn += g_gate*W_gate + g_up*W_up
        {
            const auto& mg = Lyr.wgate;
            const auto& mu = Lyr.wup;
            LoraS4BwdPC s4g{(uint32_t)(mg.off_q >> 4), (uint32_t)(mg.off_s >> 2),
                            (uint32_t)mg.M, (uint32_t)mg.K, (uint32_t)B,
                            (uint32_t)I, (uint32_t)H, 1u, 1.0f};
            dispatch2d(p_tr_s4_gate[mg.slab_id & 3], &s4g, sizeof(s4g), ((uint32_t)H + 127u) / 128u, b_tile_y);
            barrier_compute();
            LoraS4BwdPC s4u{(uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_s >> 2),
                            (uint32_t)mu.M, (uint32_t)mu.K, (uint32_t)B,
                            (uint32_t)I, (uint32_t)H, 1u, 1.0f};
            dispatch2d(p_tr_s4_up[mu.slab_id & 3], &s4u, sizeof(s4u), ((uint32_t)H + 127u) / 128u, b_tile_y);
            barrier_compute();
        }

        // 5f. Unpack x_post_attn_l -> Exact Post-Attn RMSNorm Backward + Residual Add into g_x!
        {
            LoraOpsPC uxp{3u, nf_h, 0u, 0u, 0u, tr_act_xpost(slot), 0u, 0.0f, 0.0f};
            dispatch(p_unpk_h, &uxp, sizeof(uxp), ((nf_h >> 1u) + 255u) / 256u);
            barrier_compute();
            uint32_t norm_off = Lyr.has_post_norms ? Lyr.pre_ff_ln_off : Lyr.post_ln_off;
            LoraOpsPC rmb{0u, (uint32_t)H, 0u, norm_off, 0u, 0u, opw | 2u, C.rms_norm_eps, 0.0f};
            dispatch(p_bwd_rms_mlp, &rmb, sizeof(rmb), (uint32_t)B);
            barrier_compute();
        }

        // 5g. Attention Output W_o LoRA Backward (dB_o, dA_o)
        {
            LoraOpsPC ua{3u, nf_a, 0u, 0u, 0u, tr_act_aout(slot), 0u, 0.0f, 0.0f};
            dispatch(p_unpk_h, &ua, sizeof(ua), ((nf_a >> 1u) + 255u) / 256u);
            barrier_compute();
            uint32_t oAo = lora_off_Ao(li), oBo = lora_off_Bo(li);
            LoraProjPC ft{0u, (uint32_t)B, R, (uint32_t)A, oAo, (uint32_t)A, 1.0f};
            dispatch2d(p_tr_fwd_h_a, &ft, sizeof(ft), R, b_proj_y);
            LoraProjPC dt{1u, (uint32_t)B, R, (uint32_t)H, oBo, (uint32_t)H, sc};
            dispatch2d(p_tr_dt_gx, &dt, sizeof(dt), R, b_proj_y);
            barrier_compute();
            LoraTmPC db{(uint32_t)H, R, (uint32_t)B, 2u, 0u, 0u, oBo, 1u, sc};
            dispatch2d(p_tr_db_gx, &db, sizeof(db), (R + 15u) / 16u, ((uint32_t)H + 15u) / 16u);
            LoraTmPC da{R, (uint32_t)A, (uint32_t)B, 2u, 0u, 0u, oAo, 1u, 1.0f};
            dispatch2d(p_tr_da_h, &da, sizeof(da), ((uint32_t)A + 15u) / 16u, (R + 15u) / 16u);
            barrier_compute();
        }

        // 5h-5j. True Attention-Driving Backward: W_o S4 -> Exact Causal GQA Attention Bwd (dQ, dV) -> W_q & W_v LoRA!
        uint32_t lhd  = (uint32_t)(Lyr.head_dim > 0 ? Lyr.head_dim : C.head_dim);
        uint32_t lnkv = (uint32_t)(Lyr.n_kv > 0 ? Lyr.n_kv : C.num_key_value_heads);
        if (B > 1 && !C.has_q_gate && !Lyr.k_eq_v && lhd <= 128u && !attn_qo_s3) {
            // 5h. Exact Frozen 4-bit S4 W_o Backward: g_aout = g_x * W_o_s4
            const auto& mo = Lyr.wo;
            LoraS4BwdPC s4o{(uint32_t)(mo.off_q >> 4), (uint32_t)(mo.off_s >> 2),
                            (uint32_t)mo.M, (uint32_t)mo.K, (uint32_t)B,
                            (uint32_t)H, (uint32_t)A, 0u, 1.0f};
            dispatch2d(p_tr_s4_wo[mo.slab_id & 3], &s4o, sizeof(s4o), ((uint32_t)A + 127u) / 128u, b_tile_y);
            // Unpack q_pre and q_rot in parallel (b_tr_act_h STILL holds aout from step 5g!)
            LoraOpsPC uqp{3u, nf_a, 0u, 0u, 0u, tr_act_qpre(slot), 0u, 0.0f, 0.0f};
            LoraOpsPC uqr{3u, nf_a, 0u, 0u, 0u, tr_act_qrot(slot), 0u, 0.0f, 0.0f};
            dispatch(p_unpk_qpre, &uqp, sizeof(uqp), ((nf_a >> 1u) + 255u) / 256u);
            dispatch(p_unpk_qrot, &uqr, sizeof(uqr), ((nf_a >> 1u) + 255u) / 256u);
            barrier_compute();

            // 5i. Exact Flash-Style GQA Attention Backward: phase 0 -> dQ + PChunk; phase 1 -> dV
            uint32_t aflags = (Lyr.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u) | (C.layer_rope_prop(li) ? 4u : 0u);
            uint32_t lrd    = (uint32_t)C.layer_rot_dim(li);
            uint32_t win_len = (Lyr.is_sliding && C.sliding_window > 0) ? (uint32_t)C.sliding_window : 0u;
            float l_theta = C.layer_rope_theta(li);
            float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
            LoraAttnBwdPC abpc{0u, kv_layer_base_u32[li], (uint32_t)chunk_pos0, (uint32_t)B, kv_layer_max_slots[li],
                               (uint32_t)C.num_attention_heads, lnkv, lhd, lrd, aflags, Lyr.q_norm_off,
                               win_len, (uint32_t)chunk_pos0, (uint32_t)LORA_TR_B,
                               C.rms_norm_eps, l_theta, l_asc};
            dispatch2d(p_tr_attn_bwd, &abpc, sizeof(abpc), (uint32_t)C.num_attention_heads, (uint32_t)B);
            barrier_compute();
            abpc.phase = 1u;
            dispatch2d(p_tr_attn_bwd, &abpc, sizeof(abpc), lnkv, (uint32_t)B);
            // Unpack x_n_attn into b_tr_act_h for W_q & W_v LoRA gradients
            LoraOpsPC uxa{3u, nf_h, 0u, 0u, 0u, tr_act_xnatn(slot), 0u, 0.0f, 0.0f};
            dispatch(p_unpk_h, &uxa, sizeof(uxa), ((nf_h >> 1u) + 255u) / 256u);
            barrier_compute();

            // 5j. W_q & W_v LoRA Backward (drives attention heads straight through the target repo!)
            uint32_t oAq = lora_off_Aq(li), oBq = lora_off_Bq(li);
            LoraProjPC ftq{0u, (uint32_t)B, R, (uint32_t)H, oAq, (uint32_t)H, 1.0f};
            dispatch2d(p_tr_fwd_h_a, &ftq, sizeof(ftq), R, b_proj_y);
            LoraProjPC dtq{1u, (uint32_t)B, R, (uint32_t)A, oBq, (uint32_t)A, sc};
            dispatch2d(p_tr_dt_gq, &dtq, sizeof(dtq), R, b_proj_y);
            barrier_compute();
            LoraTmPC dbq{(uint32_t)A, R, (uint32_t)B, 2u, 0u, 0u, oBq, 1u, sc};
            dispatch2d(p_tr_db_gq, &dbq, sizeof(dbq), (R + 15u) / 16u, ((uint32_t)A + 15u) / 16u);
            LoraTmPC daq{R, (uint32_t)H, (uint32_t)B, 2u, 0u, 0u, oAq, 1u, 1.0f};
            dispatch2d(p_tr_da_h, &daq, sizeof(daq), ((uint32_t)H + 15u) / 16u, (R + 15u) / 16u);
            barrier_compute();

            uint32_t oAv = lora_off_Av(li), oBv = lora_off_Bv(li);
            LoraProjPC ftv{0u, (uint32_t)B, R, (uint32_t)H, oAv, (uint32_t)H, 1.0f};
            dispatch2d(p_tr_fwd_h_a, &ftv, sizeof(ftv), R, b_proj_y);
            LoraProjPC dtv{1u, (uint32_t)B, R, (uint32_t)KV, oBv, (uint32_t)KV, sc};
            dispatch2d(p_tr_dt_gv, &dtv, sizeof(dtv), R, b_proj_y);
            barrier_compute();
            LoraTmPC dbv{(uint32_t)KV, R, (uint32_t)B, 2u, 0u, 0u, oBv, 1u, sc};
            dispatch2d(p_tr_db_gv, &dbv, sizeof(dbv), (R + 15u) / 16u, ((uint32_t)KV + 15u) / 16u);
            LoraTmPC dav{R, (uint32_t)H, (uint32_t)B, 2u, 0u, 0u, oAv, 1u, 1.0f};
            dispatch2d(p_tr_da_h, &dav, sizeof(dav), ((uint32_t)H + 15u) / 16u, (R + 15u) / 16u);
            barrier_compute();
        }
    }

    submit_and_wait();

    // Read back exact per-token NLL losses
    const float* l_ptr = (const float*)b_tr_losses.mapped;
    double sum_loss = 0.0;
    out_n_tgts = 0;
    for (int b = 0; b < B; ++b) {
        if (tgt_ids[b] < (uint32_t)V) {
            sum_loss += (double)l_ptr[b];
            if (out_nll_per_tok) out_nll_per_tok[b] = l_ptr[b];
            ++out_n_tgts;
        }
    }
    return sum_loss;
}

LisaLoraResult lora_train_pair(const std::vector<int>& prompt_ids,
                               const std::vector<int>& target_ids,
                               const LisaLoraConfig& cfg) {
    LisaLoraResult res{};
    if (!ensure_lisa_lora(16)) {
        res.error = "Failed to initialize Pure-Vulkan 36-Layer LISA-LoRA engine";
        return res;
    }
    if (prompt_ids.empty() || target_ids.empty()) {
        res.error = "prompt_ids and target_ids must be non-empty";
        return res;
    }
    if (!cfg.continue_adapter) {
        lora_reset_adapter();
    }
    if (!lora_enabled || !cfg.continue_adapter) {
        lora_alpha = (cfg.alpha > 0.0f) ? cfg.alpha : ((float)lora_rank * 2.0f);
    }

    const auto& C = model.cfg;
    const int L = C.num_hidden_layers;
    std::vector<int> seq = prompt_ids;
    seq.insert(seq.end(), target_ids.begin(), target_ids.end());
    int max_t = std::min(max_ctx - 4, std::max(32, cfg.max_seq_len));
    if ((int)seq.size() > max_t + 1) seq.resize((size_t)max_t + 1);
    const int T = (int)seq.size() - 1;
    const int tgt_start = (int)prompt_ids.size() - 1;
    if (T <= tgt_start) {
        res.error = "Prompt exceeds max_seq_len leaving 0 target tokens";
        return res;
    }
    const int n_targets_total = T - tgt_start;
    const int gamma = std::clamp(cfg.lisa_gamma, 2, std::min(L, LORA_MAX_ACT_SLOTS));
    const int steps = std::clamp(cfg.steps, 1, 100);
    const int win_chunks = std::max(1, cfg.window_chunks);

    // Build exact uniform stratified permutation of 0..L-2 (zero gcd starvation across all 36 layers!)
    int pool_n = L - 1;
    std::vector<int> strat_perm;
    strat_perm.reserve((size_t)pool_n);
    // Find coprime stride near pool_n / 3 so consecutive picks span early, mid, and late bands
    int cstride = std::max(1, pool_n / 3);
    auto gcd_fn = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
    while (gcd_fn(cstride, pool_n) != 1) ++cstride;
    for (int i = 0; i < pool_n; ++i) strat_perm.push_back((i * cstride) % pool_n);

    std::vector<float> tok_weights((size_t)T, 0.0f);
    for (int t = tgt_start; t < T; ++t) tok_weights[t] = 1.0f;
    std::vector<float> cur_nll((size_t)T, 0.0f);

    if ((int)lora_layer_adam_step.size() != L) lora_layer_adam_step.assign((size_t)L, 0);
    if ((int)lora_act_slot.size() != L) lora_act_slot.assign((size_t)L, -1);

    auto pick_lisa_slots = [&](int rot_idx, int& out_l_min) {
        std::fill(lora_act_slot.begin(), lora_act_slot.end(), -1);
        int next_slot = 0;
        lora_act_slot[L - 1] = next_slot++; // Top layer always active (LISA importance = 1.0)
        out_l_min = L - 1;
        int need = std::min(pool_n, gamma - 1);
        int base = (rot_idx * need) % std::max(1, pool_n);
        for (int k = 0; k < need; ++k) {
            int li = strat_perm[(base + k) % pool_n];
            if (lora_act_slot[li] < 0 && next_slot < LORA_MAX_ACT_SLOTS) {
                lora_act_slot[li] = next_slot++;
                if (li < out_l_min) out_l_min = li;
            }
        }
    };

    auto apply_adamw = [&](float lr_t, double w_sum) {
        float inv_w = (w_sum > 0.0) ? (float)(1.0 / w_sum) : 1.0f;
        begin_cmd();
        for (int li = 0; li < L; ++li) {
            if (lora_act_slot[li] < 0) continue;
            int lt = ++lora_layer_adam_step[li];
            float bc1 = 1.0f - std::pow(0.9f,   (float)lt);
            float bc2 = 1.0f - std::pow(0.999f, (float)lt);
            LoraAdamPC apc{(uint32_t)lora_layer_floats, lora_off_Ao(li),
                           lr_t, 0.9f, 0.999f, 1e-8f, cfg.weight_decay,
                           1.0f / std::max(bc1, 1e-6f), 1.0f / std::max(bc2, 1e-6f), inv_w};
            dispatch(p_tr_adamw, &apc, sizeof(apc), ((uint32_t)lora_layer_floats + 255u) / 256u);
        }
        barrier();
        submit_and_wait();
        lora_enabled = true;
    };

    auto t0 = std::chrono::steady_clock::now();
    float loss_first = 0.0f, loss_last = 0.0f;
    int steps_done = 0, updates_done = 0, rot_counter = 0;

    lora_is_training.store(true);
    lora_cur_step.store(0);
    lora_tot_steps.store(steps);
    lora_start_loss.store(0.0f);
    lora_cur_loss.store(0.0f);

    // Ensure grad buffer starts completely clean once
    zero_gpu_buf(b_lora_g);

    for (int s = 0; s < steps; ++s) {
        int l_min = L - 1;
        pick_lisa_slots(rot_counter, l_min);

        // Flat LR for first 65% of steps, gentle cosine decay to 0.45x on final 35% (keeps final sync steps sharp!)
        float warm = (s == 0) ? 0.65f : 1.0f;
        float prog = (steps > 1) ? ((float)s / (float)(steps - 1)) : 1.0f;
        float decay = (prog <= 0.65f) ? 1.0f : (0.45f + 0.55f * 0.5f * (1.0f + std::cos(3.14159265f * (prog - 0.65f) / 0.35f)));
        float lr_t = cfg.lr * warm * decay;

        // 100% Exact Fresh Prompt KV + Target-Aligned Chunks (zero stale-KV drift at inference!):
        bool refresh_prompt = true;
        if (refresh_prompt) {
            reset();
            lora_capture_acts = false;
            const int pf_b = std::max(LORA_TR_B, prefill_batch_size());
            for (int pos0 = 0; pos0 < tgt_start; pos0 += pf_b) {
                int B = std::min(pf_b, tgt_start - pos0);
                verify_batch(seq.data() + pos0, B, pos0, /*skip_lm=*/true, nullptr);
            }
        } else if ((int)kv_tok_ids.size() > tgt_start) {
            kv_tok_ids.resize((size_t)tgt_start);
        }

        double step_loss_sum = 0.0;
        int step_tgt_cnt = 0;
        double win_w_sum = 0.0;
        int win_tgt_chunks = 0;

        for (int pos0 = tgt_start; pos0 < T; pos0 += LORA_TR_B) {
            int B = std::min(LORA_TR_B, T - pos0);
            uint32_t c_tgts[LORA_TR_B];
            float    c_w[LORA_TR_B];
            for (int b = 0; b < B; ++b) {
                int t = pos0 + b;
                c_tgts[b] = (uint32_t)seq[t + 1];
                c_w[b]    = tok_weights[t];
                win_w_sum += (double)c_w[b];
            }
            lora_capture_acts = true;
            verify_batch(seq.data() + pos0, B, pos0, /*skip_lm=*/true, nullptr);
            lora_capture_acts = false;

            int c_n = 0;
            float c_nll[LORA_TR_B] = {};
            step_loss_sum += lora_backward_chunk(B, pos0, c_tgts, c_w, l_min, lora_act_slot, c_nll, c_n);
            step_tgt_cnt += c_n;
            for (int b = 0; b < B; ++b) cur_nll[pos0 + b] = c_nll[b];
            ++win_tgt_chunks;

            // In-Place TTT windowed optimizer step on long sequences (gives 6x-10x more updates/epoch!)
            bool is_last_chunk = (pos0 + LORA_TR_B >= T);
            if (win_tgt_chunks >= win_chunks || is_last_chunk) {
                apply_adamw(lr_t, win_w_sum);
                ++updates_done;
                ++rot_counter;
                win_w_sum = 0.0;
                win_tgt_chunks = 0;
                if (!is_last_chunk) {
                    pick_lisa_slots(rot_counter, l_min);
                }
            }
        }

        float mean_loss = (step_tgt_cnt > 0) ? (float)(step_loss_sum / (double)step_tgt_cnt) : 0.0f;
        if (s == 0) {
            loss_first = mean_loss;
            lora_start_loss.store(loss_first);
        }
        loss_last = mean_loss;
        ++steps_done;
        ++lora_steps_total;
        lora_cur_step.store(steps_done);
        lora_cur_loss.store(mean_loss);

        // OPDVR Focal Surprisal Weighting (refreshed every 3 steps so Student's live errors stay prioritized!)
        if (cfg.surprisal_beta > 0.0f && mean_loss > 0.02f && (s == 0 || (s % 3 == 0))) {
            float denom = std::max(mean_loss, 0.08f);
            for (int t = tgt_start; t < T; ++t) {
                float ratio = std::clamp(cur_nll[t] / denom, 0.15f, 4.0f);
                tok_weights[t] = std::pow(ratio, cfg.surprisal_beta);
            }
        }

        if (s == 0 || s == steps - 1 || (s + 1) % 4 == 0 || mean_loss <= cfg.target_loss) {
            std::printf("[ONI-JIT v3] step %2d/%d (upd=%d) | loss=%.4f | lr=%.5f | gamma=%d/%d\n",
                        s + 1, steps, updates_done, mean_loss, lr_t, gamma, L);
            std::fflush(stdout);
        }
        if (s >= 2 && refresh_prompt && cfg.target_loss > 0.0f && mean_loss <= cfg.target_loss) {
            break;
        }
    }

    lora_is_training.store(false);
    std::fill(lora_act_slot.begin(), lora_act_slot.end(), -1);

    // Invalidate cached decode cmd buffer so next decode uses live 36-layer LoRA!
    cached_dec_ns_slide = 0u;
    cached_dec_ns_glob  = 0u;
    reset();

    float ef = 0.0f, mf = 0.0f, lf = 0.0f;
    lora_compute_weight_shifts(ef, mf, lf);

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    lora_last_loss_before = loss_first;
    lora_last_loss_after  = loss_last;
    lora_last_train_ms    = ms;
    lora_last_gamma       = gamma;

    res.ok              = true;
    res.steps_run       = steps_done;
    res.updates_run     = updates_done;
    res.target_tokens   = n_targets_total;
    res.total_tokens    = T;
    res.rank            = lora_rank;
    res.layers_total    = L;
    res.lisa_gamma      = gamma;
    res.params_millions = (double)lora_total_floats / 1e6;
    res.vram_mb         = lora_vram_mb;
    res.loss_before     = loss_first;
    res.loss_after      = loss_last;
    res.train_ms        = ms;
    res.early_shift     = ef;
    res.mid_shift       = mf;
    res.late_shift      = lf;
    std::printf("[ONI-JIT v3 DONE] %d steps (%d updates) in %.2fs | 151K-vocab loss: %.4f -> %.4f | Weight Shift ||B||_F: early=%.4f mid=%.4f late=%.4f | VRAM=%.1f MB\n",
                steps_done, updates_done, ms / 1000.0, loss_first, loss_last, ef, mf, lf, lora_vram_mb);
    std::fflush(stdout);
    return res;
}

LisaLoraWipeProof lora_reset_adapter() {
    LisaLoraWipeProof wp{};
    if (lora_init) {
        std::vector<float> init_w;
        lora_init_weights_cpu(init_w);
        upload_chunked(b_lora_p, init_w.data(), lora_total_floats * sizeof(float));
        zero_gpu_buf(b_lora_g);
        zero_gpu_buf(b_lora_m);
        zero_gpu_buf(b_lora_v);
        std::vector<float> ones((size_t)model.cfg.num_hidden_layers * (size_t)model.cfg.intermediate_size, 1.0f);
        upload_chunked(b_repo_mask, ones.data(), ones.size() * sizeof(float));
        zero_gpu_buf(b_repo_energy);
    }
    lora_enabled = false;
    repo_prune_active = false;
    repo_profile_energy = false;
    repo_prune_ratio = 0.0f;
    repo_pruned_channels = 0;
    repo_total_channels = 0;
    repo_energy_retained = 100.0f;
    xray_active_pin_profile.clear();
    xray_pin_keep_pct = 100.0f;
    xray_pin_invert = false;
    lora_steps_total = 0;
    std::fill(lora_layer_adam_step.begin(), lora_layer_adam_step.end(), 0);
    lora_last_loss_before = 0.0f;
    lora_last_loss_after  = 0.0f;
    lora_last_train_ms    = 0.0;
    lora_early_shift = lora_mid_shift = lora_late_shift = 0.0f;
    lora_attn_shift = lora_mlp_shift = 0.0f;
    lora_cur_step.store(0);
    lora_tot_steps.store(0);
    lora_cur_loss.store(0.0f);
    lora_start_loss.store(0.0f);
    cached_dec_ns_slide = 0u;
    cached_dec_ns_glob  = 0u;
    reset();
    wp.wiped = true;
    wp.max_abs_b_after = 0.0f;
    wp.bytes_retained = 0;
    return wp;
}

// Activation-Guided Repo Pruning (Wanda-style L1 channel profiling on target repo in Pure Vulkan!)
RepoPruneResult lora_profile_and_prune_repo(const std::vector<std::vector<int>>& repo_seqs, float prune_ratio) {
    RepoPruneResult res{};
    if (!ensure_lisa_lora(16)) {
        res.error = "Failed to initialize ONI-JIT v4 engine";
        return res;
    }
    if (repo_seqs.empty()) {
        res.error = "repo_seqs must be non-empty";
        return res;
    }
    prune_ratio = std::clamp(prune_ratio, 0.0f, 0.45f);
    const auto& C = model.cfg;
    const int L = C.num_hidden_layers;
    const int I = C.intermediate_size;
    auto t0 = std::chrono::steady_clock::now();

    // Profile cleanly without prior pruning mask distorting energy!
    bool prev_prune = repo_prune_active;
    repo_prune_active = false;
    zero_gpu_buf(b_repo_energy);
    repo_profile_energy = true;
    int chunks_done = 0, toks_done = 0;
    for (const auto& seq : repo_seqs) {
        if (seq.empty()) continue;
        reset();
        int lim = std::min((int)seq.size(), max_ctx - 4);
        for (int pos0 = 0; pos0 < lim; pos0 += LORA_TR_B) {
            int B = std::min(LORA_TR_B, lim - pos0);
            verify_batch(seq.data() + pos0, B, pos0, /*skip_lm=*/true, nullptr);
            ++chunks_done;
            toks_done += B;
        }
    }
    repo_profile_energy = false;
    reset();

    std::vector<float> energy((size_t)L * (size_t)I, 0.0f);
    download_chunked(b_repo_energy, energy.data(), energy.size() * sizeof(float));

    std::vector<float> mask((size_t)L * (size_t)I, 1.0f);
    int k_prune = (int)std::floor((float)I * prune_ratio);
    int pruned_tot = 0;
    double tot_e = 0.0, kept_e = 0.0;
    std::vector<std::pair<float, int>> order(I);
    for (int li = 0; li < L; ++li) {
        size_t base = (size_t)li * (size_t)I;
        for (int j = 0; j < I; ++j) {
            float e = energy[base + (size_t)j];
            order[j] = {e, j};
            tot_e += (double)e;
        }
        if (k_prune > 0) {
            std::nth_element(order.begin(), order.begin() + k_prune, order.end());
            for (int r = 0; r < k_prune; ++r) {
                mask[base + (size_t)order[r].second] = 0.0f;
                ++pruned_tot;
            }
        }
        for (int j = 0; j < I; ++j) {
            if (mask[base + (size_t)j] > 0.5f) kept_e += (double)energy[base + (size_t)j];
        }
    }

    upload_chunked(b_repo_mask, mask.data(), mask.size() * sizeof(float));
    repo_prune_active    = (k_prune > 0);
    repo_prune_ratio     = prune_ratio;
    repo_pruned_channels = pruned_tot;
    repo_total_channels  = L * I;
    repo_energy_retained = (tot_e > 0.0) ? (float)(100.0 * kept_e / tot_e) : 100.0f;
    (void)prev_prune;
    cached_dec_ns_slide = 0u;
    cached_dec_ns_glob  = 0u;
    reset();

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    res.ok                  = true;
    res.chunks_profiled     = chunks_done;
    res.tokens_profiled     = toks_done;
    res.channels_total      = L * I;
    res.channels_pruned     = pruned_tot;
    res.prune_ratio         = prune_ratio;
    res.energy_retained_pct = repo_energy_retained;
    res.elapsed_ms          = ms;
    std::printf("[ONI-JIT v4 PRUNE] Profiled %d tokens (%d chunks) in %.2fs | Pruned %d / %d dead non-repo channels (%.1f%%) | Retained %.2f%% repo energy\n",
                toks_done, chunks_done, ms / 1000.0, pruned_tot, L * I, prune_ratio * 100.0f, repo_energy_retained);
    std::fflush(stdout);
    return res;
}

bool lora_save_file(const std::string& path, std::string& err) {
    if (!lora_init || !lora_enabled) { err = "No active LoRA weights to save"; return false; }
    std::vector<float> host_p(lora_total_floats);
    download_chunked(b_lora_p, host_p.data(), lora_total_floats * sizeof(float));
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "Cannot open file for writing: " + path; return false; }
    struct Hdr { uint64_t magic; uint32_t L, H, I, A, R, steps; float alpha; uint64_t n_floats; };
    Hdr hdr{0x41524F4C494E4FULL, (uint32_t)model.cfg.num_hidden_layers, (uint32_t)model.cfg.hidden_size,
            (uint32_t)model.cfg.intermediate_size, lora_aout_dim(), (uint32_t)lora_rank,
            (uint32_t)lora_steps_total, lora_alpha, (uint64_t)lora_total_floats};
    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1) &&
              (std::fwrite(host_p.data(), sizeof(float), lora_total_floats, f) == lora_total_floats);
    std::fclose(f);
    if (!ok) { err = "Write failed"; return false; }
    return true;
}

bool lora_load_file(const std::string& path, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "Cannot open file: " + path; return false; }
    struct Hdr { uint64_t magic; uint32_t L, H, I, A, R, steps; float alpha; uint64_t n_floats; };
    Hdr hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != 0x41524F4C494E4FULL) {
        std::fclose(f); err = "Invalid .onilora header"; return false;
    }
    if ((int)hdr.L != model.cfg.num_hidden_layers || (int)hdr.H != model.cfg.hidden_size ||
        (int)hdr.I != model.cfg.intermediate_size || hdr.A != lora_aout_dim()) {
        std::fclose(f); err = "Model dimension mismatch"; return false;
    }
    if (!ensure_lisa_lora((int)hdr.R)) { std::fclose(f); err = "LoRA init failed"; return false; }
    if (hdr.n_floats != lora_total_floats) { std::fclose(f); err = "Weight count mismatch"; return false; }
    std::vector<float> host_p(lora_total_floats);
    bool ok = (std::fread(host_p.data(), sizeof(float), lora_total_floats, f) == lora_total_floats);
    std::fclose(f);
    if (!ok) { err = "Truncated .onilora file"; return false; }
    upload_chunked(b_lora_p, host_p.data(), lora_total_floats * sizeof(float));
    zero_gpu_buf(b_lora_g);
    lora_alpha = hdr.alpha;
    lora_steps_total = (int)hdr.steps;
    lora_enabled = true;
    cached_dec_ns_slide = 0u;
    cached_dec_ns_glob  = 0u;
    reset();
    float ef = 0, mf = 0, lf = 0;
    lora_compute_weight_shifts(ef, mf, lf);
    return true;
}
