// engine_loader.inc — Model loading, VRAM/KV-cache budget planner, and Vulkan pipeline setup
    bool load_model(const std::string& meta_dir, const std::string& hf_repo, int ctx, int n_threads, bool use_cache = true) {
        pool.init(n_threads);
        if (!probe_gpu(false)) return false;
        if (total_vram_hw_bytes > 0) total_vram_bytes = total_vram_hw_bytes;
        if (explicit_vram_cap_bytes > 0 && explicit_vram_cap_bytes < total_vram_bytes) {
            total_vram_bytes = explicit_vram_cap_bytes;
            printf("[OROCHI VRAM CAP] Explicit room budget capped to %.2f GiB (of %.2f GiB HW)\n",
                   (double)total_vram_bytes / 1073741824.0,
                   (double)total_vram_hw_bytes / 1073741824.0);
            fflush(stdout);
        }
        if (const char* vcap = std::getenv("OROCHI_VRAM_CAP_MB")) {
            uint64_t cap_b = (uint64_t)std::max(2048, std::atoi(vcap)) * 1048576ULL;
            if (cap_b < total_vram_bytes) {
                total_vram_bytes = cap_b;
                printf("[OROCHI VRAM CAP] Simulated VRAM budget capped to %.2f GiB (OROCHI_VRAM_CAP_MB=%s)\n",
                       (double)total_vram_bytes / 1073741824.0, vcap);
                fflush(stdout);
            }
        }
        uint64_t eff_vram_reserve_bytes = vram_reserve_bytes;
        if (eff_vram_reserve_bytes == 0ULL && explicit_vram_cap_bytes == 0ULL) {
            double env_res_gb = resolve_vram_reserve_gb(0.0);
            if (env_res_gb > 0.0) {
                eff_vram_reserve_bytes = (uint64_t)(env_res_gb * 1073741824.0);
            }
        }
        const bool has_explicit_vram_reserve = (eff_vram_reserve_bytes > 0ULL);
        if (has_explicit_vram_reserve) {
            total_vram_bytes = apply_vram_reserve_bytes(total_vram_bytes, eff_vram_reserve_bytes);
            printf("[OROCHI VRAM] Applying --vram-reserve %.2f GiB -> usable ceiling %.2f GiB\n",
                   (double)eff_vram_reserve_bytes / 1073741824.0,
                   (double)total_vram_bytes / 1073741824.0);
            fflush(stdout);
        }
#ifdef _WIN32
        constexpr bool kIsWin32Wddm = true;
#else
        constexpr bool kIsWin32Wddm = false;
#endif

        const VkBufferUsageFlags S = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        const VkMemoryPropertyFlags HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

        // Pre-read config.json or GGUF header to calculate exact 4-bit S4 KV (7.1x smaller!) + DeltaNet state reserve
        bool is_gguf = gguf::is_gguf_spec(meta_dir);
        ModelConfig tmp_cfg;
        if (is_gguf) {
            if (!gguf::load_config_from_gguf(meta_dir, tmp_cfg)) return false;
        } else {
            if (!tmp_cfg.load(meta_dir)) return false;
        }
        // Resolve concurrent user slots (--slots N or OROCHI_SLOTS, 1..32; default 1 = 100% legacy behavior)
        num_slots = std::clamp(requested_slots, 1, MAX_BATCH_SLOTS);
        if (num_slots == 1) {
            if (const char* sl_env = std::getenv("OROCHI_SLOTS")) {
                if (*sl_env) num_slots = std::clamp(std::atoi(sl_env), 1, MAX_BATCH_SLOTS);
            }
        }
        if (num_slots > 1 && (tmp_cfg.is_moe || tmp_cfg.has_deltanet || tmp_cfg.is_decision_model)) {
            printf("[OROCHI SLOTS] Multi-slot continuous batching (--slots %d) is supported on dense GQA models; falling back to --slots 1 for this architecture.\n", num_slots);
            fflush(stdout);
            num_slots = 1;
        }

        uint64_t est_mlp_s4 = (uint64_t)tmp_cfg.num_hidden_layers * (uint64_t)tmp_cfg.intermediate_size * (uint64_t)tmp_cfg.hidden_size * 3ULL * 17ULL / 32ULL;
        if (ctx <= 0) {
            if (tmp_cfg.is_decision_model) ctx = 2048;
            else if (num_slots > 1)        ctx = (total_vram_bytes >= 20ULL * 1073741824ULL) ? 8192 : 4096;
            else                           ctx = (!tmp_cfg.is_moe && est_mlp_s4 > total_vram_bytes) ? 32768 : 65536;
        }
        max_ctx = std::min(262144, std::max(256, ctx));
        auto build_kv_specs = [&](const ModelConfig& cfg, int mctx, bool use_vault_cap) -> std::vector<KvLayerSpec> {
            std::vector<KvLayerSpec> specs;
            specs.reserve((size_t)cfg.num_hidden_layers);
            for (int li = 0; li < cfg.num_hidden_layers; ++li) {
                KvLayerSpec s{};
                s.is_linear = cfg.is_linear_layer(li);
                if (!s.is_linear) {
                    s.head_dim = cfg.layer_head_dim(li);
                    s.n_kv     = cfg.layer_n_kv(li);
                    s.per_slot_tokens = (cfg.is_sliding_layer(li) && cfg.sliding_window > 0)
                                      ? (uint32_t)cfg.sliding_window
                                      : (use_vault_cap ? kv_vault.hot_cap : (uint32_t)mctx);
                }
                specs.push_back(s);
            }
            return specs;
        };
        // Auto-enable 8-bit Rademacher-FWHT KV cache on QKV-bias models without QK-Norm (e.g. Qwen2/Qwen2.5)
        // where |k_bias| reaches 200+ and symmetric 4-bit K quantization collapses attention scores.
        kv_int8 = (tmp_cfg.has_qkv_bias && !tmp_cfg.has_qk_norm && tmp_cfg.max_head_dim() <= 256);
        if (const char* k8_env = std::getenv("OROCHI_KV_INT8")) {
            if (*k8_env) kv_int8 = (std::atoi(k8_env) != 0) && (tmp_cfg.max_head_dim() <= 256);
        }
        auto est_kv_bytes_fn = [&](const ModelConfig& cfg, int mctx) -> uint64_t {
            uint64_t tot = 0;
            for (int li = 0; li < cfg.num_hidden_layers; ++li) {
                if (cfg.is_linear_layer(li)) continue;
                int d = cfg.layer_head_dim(li);
                int nkv = cfg.layer_n_kv(li);
                int slots = (cfg.is_sliding_layer(li) && cfg.sliding_window > 0) ? cfg.sliding_window : mctx;
                uint64_t hb = (uint64_t)((kv_int8 ? (d / 4) : (d / 8)) + (d / 64)) * 4ULL;
                tot += (uint64_t)slots * (uint64_t)nkv * hb * 2ULL * (uint64_t)num_slots;
            }
            return std::max<uint64_t>(512ULL, tot);
        };
        // Clamp max_ctx cleanly against Vulkan maxStorageBufferRange (with 2-slab KV guard when num_slots > 1!)
        VkPhysicalDeviceProperties dev_props{};
        vkGetPhysicalDeviceProperties(phys, &dev_props);
        const uint64_t max_ssbo_range = (uint64_t)dev_props.limits.maxStorageBufferRange;
        const int kv_slab_limit = (num_slots > 1) ? MAX_KV_SLABS : 1;
        while (max_ctx > 2048) {
            KvLayoutPlan test_plan = plan_multi_slot_kv_layout(
                build_kv_specs(tmp_cfg, max_ctx, false), num_slots, max_ssbo_range, kv_slab_limit, kv_int8);
            if (test_plan.fits) break;
            max_ctx = (max_ctx * 3) / 4;
            max_ctx = std::max(2048, (max_ctx / 256) * 256);
        }
        uint64_t kv_bytes = est_kv_bytes_fn(tmp_cfg, max_ctx);
        // Tiered KV-Vault (Hot VRAM Window + Compressed 2-bit CPU Vault + Quest Top-K Recall):
        // Keeps hot window in fast GDDR6 VRAM for flat tok/s across 10K-100K+ context! (Single-slot 4-bit only.)
        kv_vault.active = false;
        kv_vault.configure_from_env(max_ctx);
        bool allow_vault = (num_slots == 1) && !kv_int8;
        if (allow_vault) {
            if (const char* kvv = std::getenv("OROCHI_KV_VAULT")) allow_vault = (std::atoi(kvv) != 0);
        }
        kv_on_host = false;
        if (const char* kvh = std::getenv("OROCHI_KV_HOST")) {
            kv_on_host = (std::atoi(kvh) != 0);
            if (kv_on_host) allow_vault = false;
        } else if (!tmp_cfg.is_decision_model) {
            uint64_t vram_kv_cap = (num_slots > 1) ? (total_vram_bytes / 3ULL) : (total_vram_bytes / 6ULL);
            bool tight_dense = (!tmp_cfg.is_moe && (est_mlp_s4 + kv_bytes + 1200ULL * 1048576ULL > total_vram_bytes));
            bool needs_offload = (kv_bytes > vram_kv_cap || (tight_dense && kv_bytes > 512ULL * 1048576ULL));
            if (needs_offload) {
                uint64_t vault_vram = KvVault::estimate_vram_bytes(tmp_cfg, kv_vault.hot_cap);
                uint64_t vault_cap  = std::min<uint64_t>(384ULL * 1048576ULL, total_vram_bytes / 12ULL);
                if (allow_vault && (uint32_t)max_ctx > kv_vault.hot_limit && vault_vram <= vault_cap) {
                    kv_vault.active = true;
                    kv_on_host = false;
                } else {
                    kv_on_host = true;
                }
            }
        }
        uint64_t kv_bytes_vram = kv_vault.active
            ? KvVault::estimate_vram_bytes(tmp_cfg, kv_vault.hot_cap)
            : (kv_on_host ? 0ULL : kv_bytes);
        uint64_t st_bytes = tmp_cfg.has_deltanet
            ? ((uint64_t)tmp_cfg.n_lin_layers * tmp_cfg.lin_nv * 128ULL * 128ULL * 4ULL
               + (uint64_t)tmp_cfg.n_lin_layers * tmp_cfg.lin_nv * tmp_cfg.hidden_size * 8ULL + 32ULL * 1024 * 1024)
            : 0ULL;
        uint64_t base_res_mb = default_base_reserve_mb(total_vram_bytes, has_explicit_vram_reserve, kIsWin32Wddm);
        uint64_t reserve  = base_res_mb * 1024ULL * 1024ULL + kv_bytes_vram + st_bytes;
        uint64_t weight_budget = (total_vram_bytes > reserve) ? (total_vram_bytes - reserve) : (total_vram_bytes / 2);

        bool ok = is_gguf
            ? gguf::jit_load_gguf(meta_dir, weight_budget, n_threads, use_cache, model)
            : jit_compress_streaming(meta_dir, hf_repo, weight_budget, n_threads, use_cache, model, 75.0);
        if (!ok) return false;

        const auto& C = model.cfg;
        int H = C.hidden_size, I = C.intermediate_size;
        int q_dim = C.max_q_dim();
        int q_proj_out = C.has_q_gate ? (q_dim * 2) : q_dim;
        int kv_dim = C.max_kv_dim();
        int lin_vdim = std::max(1, C.lin_nv * C.lin_vd);
        int lin_c    = std::max(1, C.lin_nk * C.lin_kd * 2 + lin_vdim);
        int aout_dim = std::max(q_dim, lin_vdim);

        // Optional in-place Heat-Map GPU Hot-Neuron Promotion (swaps top K_HOT real heat-map neurons onto GPU before upload!)
        if (!C.is_moe) {
            std::vector<float> hm_in;
            if (const char* hmp = std::getenv("OROCHI_HEATMAP_LOAD")) {
                FILE* f = std::fopen(hmp, "rb");
                if (f) {
                    hm_in.resize((size_t)C.num_hidden_layers * I);
                    size_t nr = std::fread(hm_in.data(), sizeof(float), hm_in.size(), f);
                    std::fclose(f);
                    if (nr != hm_in.size()) hm_in.clear();
                }
            }
            size_t row_qb = (size_t)(H / 8) * 4ULL;
            size_t s_str  = s4_row_s16_stride(H);
            size_t row_sb = s_str * 2ULL;
            cold_prior.assign(C.num_hidden_layers, {});
            cold_hm.assign(C.num_hidden_layers, {});
            cold_drms.assign(C.num_hidden_layers, {});

            // Zero-Idle Dual-Brain + Rank-32 FNN/SVD Gate Predictor + STP (OROCHI_DUAL_KHOT=7680):
            // Packs 7,680 FULL 4-bit S4 Heat-Map neurons into GPU VRAM (~43ms) while keeping ALL remaining 9,728
            // cold neurons (W_gate + W_up + W_down_T) intact in Host RAM + a tiny 30 MB Rank-32 FNN/SVD predictor
            // so the idle CPU dynamically fires top-K cold neurons IN PARALLEL with GPU hot neurons (0% deleted!)
            model_cache_dir = meta_dir;
            recycle_row_qb = row_qb;
            recycle_row_sb = row_sb;
            int dual_khot = 0;
            // Auto-detect same-family Gemma-4-E2B lossless speculative drafter (before VRAM auto-fit!)
            if (!C.is_moe && C.use_gelu && C.has_post_norms && C.vocab_size == 262144 && C.num_hidden_layers >= 40) {
                std::string cand_dir;
                if (const char* dd = std::getenv("OROCHI_DRAFT_DIR")) cand_dir = dd;
                else if (!meta_dir.empty()) {
                    size_t sl = meta_dir.find_last_of("/\\");
                    if (sl != std::string::npos) cand_dir = meta_dir.substr(0, sl) + "/google_gemma-4-E2B-it";
                }
                if (!cand_dir.empty()) {
                    if (FILE* fchk = std::fopen((cand_dir + "/model.safetensors").c_str(), "rb")) {
                        std::fclose(fchk);
                        draft_e2b_dir = cand_dir;
                        use_gpu_s2 = false;      // 100% pure 4-bit S4!
                        pcie_cold_frac = 1.0f;   // 100% Zero-Copy PCIe -> 1-cmdbuf fused verify!
                    }
                }
            }
            uint64_t dense_mlp_s4_est = (!C.is_moe && !C.has_deltanet)
                ? ((uint64_t)C.num_hidden_layers * (uint64_t)I * 3ULL * (row_qb + row_sb))
                : 0ULL;
            bool auto_16gb_s3_fast = (!C.is_moe && !C.has_deltanet && has_dp4a && (H % 256 == 0) && (I % 256 == 0) &&
                                      !std::getenv("OROCHI_FORCE_S4") && draft_e2b_dir.empty() &&
                                      dense_mlp_s4_est >= 7ULL * 1073741824ULL &&
                                      model.layers[0].gpu_hot_experts >= I);
            if (const char* dk = std::getenv("OROCHI_DUAL_KHOT")) {
                dual_khot = std::atoi(dk);
            } else if (!C.is_moe && (model.layers[0].gpu_hot_experts < I || auto_16gb_s3_fast)) {
                // Automatic VRAM-aware Dual-Brain sizing for ANY Dense model on ANY GPU (0 hardcoded sizes!)
                uint64_t bb_bytes = (uint64_t)model.misc_f32.size() * 4ULL;
                for (int li = 0; li < C.num_hidden_layers; ++li) {
                    const auto& L = model.layers[li];
                    auto msz = [](const S4Matrix& m) -> uint64_t {
                        return (((uint64_t)m.M * (m.K / 2) + 15ULL) & ~15ULL) + s4_scale_bytes(m.M, m.K);
                    };
                    if (L.is_lin) bb_bytes += msz(L.wqkv) + msz(L.wz) + msz(L.wout);
                    else          bb_bytes += msz(L.wq) + msz(L.wk) + (L.k_eq_v ? 0ULL : msz(L.wv)) + msz(L.wo);
                }
                if (const char* gs2 = std::getenv("OROCHI_GPU_S2")) use_gpu_s2 = (std::atoi(gs2) != 0);
                uint64_t kv_bytes = kv_vault.active
                    ? KvVault::estimate_vram_bytes(C, kv_vault.hot_cap)
                    : (kv_on_host ? 0ULL : est_kv_bytes_fn(C, max_ctx));
                uint64_t st_bytes = C.has_deltanet ? ((uint64_t)std::max(1, C.n_lin_layers) * (uint64_t)C.lin_nv * 16384ULL * 4ULL) : 0ULL;
                if (use_gpu_s2) {
                    // 3-Tier GPU-First Auto Split: pack 100% of GPU MLP (W_gate + W_up + W_down) at crisp 3.25-bpw g128 Asymmetric 3-bit OLS!
                    // Zero 2-bit MLP weights on GPU -> crisp multi-file coding fidelity without sacrificing 8 GB VRAM ceiling!
                    gpu_s2_use_s3_g = true;
                    gpu_s2_use_s3_u = true;
                    gpu_s2_use_s3_d = true;
                    if (const char* s3g = std::getenv("OROCHI_GPU_S3_GU")) {
                        bool on = (std::atoi(s3g) != 0);
                        gpu_s2_use_s3_g = on; gpu_s2_use_s3_u = on;
                    }
                    if (const char* s3d = std::getenv("OROCHI_GPU_S3_D")) {
                        gpu_s2_use_s3_d = (std::atoi(s3d) != 0);
                    }
                    if (const char* s3m = std::getenv("OROCHI_GPU_S3_MODE")) {
                        int m = std::atoi(s3m);
                        gpu_s2_use_s3_g = (m == 1 || m == 2 || m == 4);
                        gpu_s2_use_s3_u = (m == 1 || m == 3 || m == 4);
                        gpu_s2_use_s3_d = (m == 4);
                    }
                    gpu_s2_use_s3_gu = (gpu_s2_use_s3_g || gpu_s2_use_s3_u);
                    cpu_s2_up_s4 = C.use_gelu;
                    if (const char* cus = std::getenv("OROCHI_CPU_UP_S4")) cpu_s2_up_s4 = (std::atoi(cus) != 0);
                    uint64_t vram_pad_mb = default_vram_pad_mb(total_vram_bytes, has_explicit_vram_reserve, kIsWin32Wddm); // Extra headroom on 8 GB cards (640 MiB default on Windows WDDM without --vram-reserve)
                    if (const char* vp = std::getenv("OROCHI_VRAM_PAD_MB")) vram_pad_mb = (uint64_t)std::max(128, std::atoi(vp));
                    uint64_t per_n4 = (uint64_t)C.num_hidden_layers * 3ULL * (row_qb + row_sb);
                    uint64_t s2_row_b = (uint64_t)(H / 4) + (uint64_t)(H / 128) * 4ULL;
                    uint64_t s3_row_b = (uint64_t)(H / 128) * 52ULL; // 48B 3-bit + 4B fp16 step/zero (3.25 bpw)
                    auto calc_per_n2 = [&](uint64_t r2, uint64_t r3) -> uint64_t {
                        return (uint64_t)C.num_hidden_layers * ((gpu_s2_use_s3_g ? r3 : r2) + (gpu_s2_use_s3_u ? r3 : r2) + (gpu_s2_use_s3_d ? r3 : r2));
                    };
                    uint64_t per_n2 = calc_per_n2(s2_row_b, s3_row_b);
                    uint64_t fixed_base = bb_bytes + kv_bytes + st_bytes * 2ULL + vram_pad_mb * 1048576ULL;
                    uint64_t s2_max_b = (uint64_t)MAX_S2_SLABS * 3700ULL * 1048576ULL; // 2 slabs x 3700 MiB = 7.23 GiB!
                    s2_use_g256 = false;
                    gpu_s3_use_g256 = false;
                    attn_qo_s3 = false;
                    attn_qo_s3_g256 = false;
                    // Auto-select g256 (3.125-bpw 3-bit / 2.125-bpw 2-bit) on tight 8 GB GPUs to pack max 3-bit neurons in VRAM!
                    if ((H % 256 == 0) && (I % 256 == 0) && total_vram_bytes > fixed_base) {
                        uint64_t avail0 = total_vram_bytes - fixed_base;
                        uint64_t need_g128 = (uint64_t)I * per_n2;
                        uint64_t s2_row_g256 = (uint64_t)(H / 4) + (uint64_t)(H / 256) * 4ULL;
                        uint64_t s3_row_g256 = (uint64_t)(H / 128) * 48ULL + (uint64_t)(H / 256) * 4ULL; // 3.125 bpw
                        bool any_s2_mat = (!gpu_s2_use_s3_g || !gpu_s2_use_s3_u || !gpu_s2_use_s3_d);
                        bool force_g256 = auto_16gb_s3_fast || (std::getenv("OROCHI_S2_G256") && std::atoi(std::getenv("OROCHI_S2_G256")) != 0);
                        if (!any_s2_mat && !std::getenv("OROCHI_NO_S3_G256") && (force_g256 || avail0 < need_g128)) {
                            gpu_s3_use_g256 = true;
                            s3_row_b = s3_row_g256;
                            per_n2 = calc_per_n2(s2_row_b, s3_row_b);
                        } else if (any_s2_mat) {
                            uint64_t per_n2_g256 = calc_per_n2(s2_row_g256, s3_row_b);
                            uint64_t need_g256 = (uint64_t)I * per_n2_g256;
                            if (force_g256 || gpu_s2_use_s3_gu || (avail0 < need_g128 + 128ULL * per_n4 && avail0 >= need_g256)) {
                                s2_use_g256 = true;
                                s2_row_b = s2_row_g256;
                                per_n2 = per_n2_g256;
                            }
                        }
                    }
                    const bool large_vocab_lm_guard = is_large_vocab_lm_guard(C.vocab_size, env_flag_enabled("OROCHI_FORCE_LM_S2"));
                    bool use_lm_g256 = (H % 256 == 0);
                    uint64_t lm_s2_res = (!std::getenv("OROCHI_NO_GPU_LM") && (H % 128 == 0))
                        ? ((((uint64_t)C.vocab_size * (uint64_t)(H >> 2) + 15ULL) & ~15ULL)
                         + (((uint64_t)C.vocab_size * (uint64_t)(H >> (use_lm_g256 ? 8 : 7)) * 4ULL + 15ULL) & ~15ULL)
                         + 16ULL * 1048576ULL)
                        : 0ULL;
                    uint64_t lm_s4_tot_est = (!std::getenv("OROCHI_NO_GPU_LM") && (H % 128 == 0))
                        ? ((((uint64_t)C.vocab_size * (uint64_t)(H / 2) + 15ULL) & ~15ULL) + s4_scale_bytes(C.vocab_size, H))
                        : 0ULL;
                    uint64_t lm_s4_res = calc_lm_s4_reserve_bytes(lm_s4_tot_est, vram_pad_mb);
                    uint64_t lm_plan_res = large_vocab_lm_guard ? lm_s4_res : lm_s2_res;
                    uint64_t all_s2_need = (uint64_t)I * per_n2;
                    uint64_t diff4_est = (per_n4 > per_n2) ? (per_n4 - per_n2) : 0ULL;
                    // On tight 8 GB GPUs, pack Attention W_q & W_o at 3.25-bit DP4A OLS (near-lossless!) to free ~485 MiB
                    // so BOTH maximum GPU MLP neurons AND GPU LM Head fit simultaneously in 8 GB VRAM!
                    if (!C.has_deltanet && !C.is_moe && lm_plan_res > 0 && !std::getenv("OROCHI_NO_ATTN_S3") &&
                        (H % 128 == 0) && (q_dim % 128 == 0) && (q_proj_out % 128 == 0) &&
                        (auto_16gb_s3_fast || total_vram_bytes <= fixed_base + lm_plan_res + all_s2_need + 256ULL * diff4_est)) {
                        uint64_t qo_s4_b = 0, qo_s3_b = 0;
                        bool all_qo_128 = true;
                        for (int li = 0; li < C.num_hidden_layers; ++li) {
                            const auto& L = model.layers[li];
                            if (L.is_lin || (L.wq.K % 128 != 0) || (L.wo.K % 128 != 0)) { all_qo_128 = false; break; }
                        }
                        // Always use crisp 3.25-bit g128 (never coarse g256) for Attention W_q+W_o to protect long-context & code-review precision (+64 MiB VRAM only)
                        bool use_a3_g256 = false;
                        int a3_sh = use_a3_g256 ? 8 : 7;
                        if (all_qo_128) {
                            for (int li = 0; li < C.num_hidden_layers; ++li) {
                                const auto& L = model.layers[li];
                                qo_s4_b += (((uint64_t)L.wq.M * (L.wq.K / 2) + 15ULL) & ~15ULL) + s4_scale_bytes(L.wq.M, L.wq.K);
                                qo_s4_b += (((uint64_t)L.wo.M * (L.wo.K / 2) + 15ULL) & ~15ULL) + s4_scale_bytes(L.wo.M, L.wo.K);
                                qo_s3_b += ((((uint64_t)L.wq.M * (uint64_t)(L.wq.K >> 7) * 48ULL) + 15ULL) & ~15ULL)
                                         + ((((uint64_t)L.wq.M * (uint64_t)(L.wq.K >> a3_sh) * 4ULL) + 15ULL) & ~15ULL);
                                qo_s3_b += ((((uint64_t)L.wo.M * (uint64_t)(L.wo.K >> 7) * 48ULL) + 15ULL) & ~15ULL)
                                         + ((((uint64_t)L.wo.M * (uint64_t)(L.wo.K >> a3_sh) * 4ULL) + 15ULL) & ~15ULL);
                            }
                        }
                        if (all_qo_128 && qo_s4_b > qo_s3_b) {
                            uint64_t qo_save = qo_s4_b - qo_s3_b;
                            if (fixed_base > qo_save &&
                                (gpu_s2_use_s3_gu || total_vram_bytes > (fixed_base - qo_save) + lm_plan_res + all_s2_need + 256ULL * diff4_est)) {
                                attn_qo_s3 = true;
                                attn_qo_s3_g256 = use_a3_g256;
                                fixed_base -= qo_save;
                            }
                        }
                    }
                    // Reserve GPU LM Head (4-bit S4 for vocab >= 180K, 2-bit S2 otherwise) whenever it fits cleanly alongside GPU MLP!
                    uint64_t fixed_b = (gpu_s2_use_s3_gu && lm_plan_res > 0 && total_vram_bytes > fixed_base + lm_plan_res + 2048ULL * per_n2)
                        ? (fixed_base + lm_plan_res)
                        : ((total_vram_bytes > fixed_base + lm_plan_res + all_s2_need + 256ULL * diff4_est) ? (fixed_base + lm_plan_res) : fixed_base);
                    if (total_vram_bytes > fixed_b) {
                        uint64_t avail_mlp = total_vram_bytes - fixed_b;
                        int kh_align = ((s2_use_g256 && !gpu_s2_use_s3_d) || (gpu_s3_use_g256 && gpu_s2_use_s3_d)) ? 256 : 128;
                        int kh4 = 0, kh2 = 0;
                        if (avail_mlp >= all_s2_need && all_s2_need <= s2_max_b) {
                            // Zero-Tail 100%-GPU Auto Split (k_tail == 0!): on DP4A GPUs prefer 100% 3.125-bit g256 (fastest bandwidth + max KV headroom!)
                            uint64_t diff4 = (per_n4 > per_n2) ? (per_n4 - per_n2) : per_n4;
                            kh4 = auto_16gb_s3_fast ? 0 : (int)((avail_mlp - all_s2_need) / std::max<uint64_t>(1ULL, diff4));
                            if (const char* kh4_env = std::getenv("OROCHI_KHOT_S4")) kh4 = std::atoi(kh4_env);
                            kh4 = std::max(gpu_s2_use_s3_gu ? 0 : kh_align, std::min(I - kh_align, (kh4 / kh_align) * kh_align));
                            while (kh4 > (gpu_s2_use_s3_gu ? 0 : kh_align) && ((uint64_t)kh4 * per_n4 + (uint64_t)(I - kh4) * per_n2) > avail_mlp) kh4 -= kh_align;
                            kh2 = I - kh4;
                            if ((uint64_t)kh2 * per_n2 > s2_max_b) {
                                kh2 = ((int)(s2_max_b / std::max<uint64_t>(1ULL, per_n2)) / kh_align) * kh_align;
                                uint64_t rem4 = (avail_mlp > (uint64_t)kh2 * per_n2) ? (avail_mlp - (uint64_t)kh2 * per_n2) : 0ULL;
                                kh4 = std::max(0, std::min(I - kh2, ((int)(rem4 / std::max<uint64_t>(1ULL, per_n4)) / kh_align) * kh_align));
                            }
                        } else {
                            // Maximize 3.125-bit GPU neurons (shrinking CPU tail as much as possible!) with kh4=0 when 3-bit GU is active
                            int min_kh4 = gpu_s2_use_s3_gu ? 0 : 1024;
                            uint64_t s2_budget = gpu_s2_use_s3_gu
                                ? std::min<uint64_t>(avail_mlp, s2_max_b)
                                : std::min<uint64_t>(avail_mlp - (avail_mlp * 17ULL / 100ULL), s2_max_b);
                            uint64_t s4_budget = (avail_mlp > s2_budget) ? (avail_mlp - s2_budget) : (gpu_s2_use_s3_gu ? 0ULL : (avail_mlp * 17ULL / 100ULL));
                            kh4 = (int)(s4_budget / std::max<uint64_t>(1ULL, per_n4));
                            if (const char* kh4_env = std::getenv("OROCHI_KHOT_S4")) kh4 = std::atoi(kh4_env);
                            kh4 = std::max(min_kh4, std::min(I - kh_align, (kh4 / kh_align) * kh_align));
                            uint64_t used4 = (uint64_t)kh4 * per_n4;
                            uint64_t rem2  = (avail_mlp > used4) ? std::min<uint64_t>(avail_mlp - used4, s2_max_b) : 0ULL;
                            kh2 = (int)(rem2 / std::max<uint64_t>(1ULL, per_n2));
                            kh2 = std::max(0, std::min(I - kh4, (kh2 / kh_align) * kh_align));
                        }
                        if (kh2 >= 1024) {
                            dual_khot = kh4;
                            gpu_s2_k_auto = kh2;
                            const char* t2_lbl = (gpu_s2_use_s3_g && gpu_s2_use_s3_u && gpu_s2_use_s3_d) ? "3-bit G+U+D" : ((gpu_s2_use_s3_g && gpu_s2_use_s3_u) ? "3-bit GU+2-bit D" : (gpu_s2_use_s3_gu ? "3/2-bit" : "2-bit"));
                            printf("[OROCHI DUAL-BRAIN] Auto-fitted to %.2f GiB VRAM (ctx=%d · 4-bit=%d + %s(%s)=%d + tail=%d)\n",
                                   (double)total_vram_bytes / 1073741824.0, max_ctx, kh4, t2_lbl, (gpu_s3_use_g256 || s2_use_g256) ? "g256" : "g128", kh2, I - kh4 - kh2);
                            fflush(stdout);
                        } else {
                            use_gpu_s2 = false;
                        }
                    } else {
                        use_gpu_s2 = false;
                    }
                }
                if (!use_gpu_s2) {
                    bool skip_sh = !draft_e2b_dir.empty();
                    uint64_t sh_all   = skip_sh ? 0ULL : ((uint64_t)C.num_hidden_layers * (uint64_t)I * (uint64_t)(H / 8));
                    uint64_t pad_mb   = !draft_e2b_dir.empty() ? 2200ULL : 520ULL; // Reserve 1.0 GiB for E2B + 1.2 GiB headroom (0 VRAM eviction!)
                    if (const char* vp = std::getenv("OROCHI_VRAM_PAD_MB")) pad_mb = (uint64_t)std::max(128, std::atoi(vp));
                    uint64_t fixed_b  = bb_bytes + kv_bytes + st_bytes * 2ULL + sh_all + pad_mb * 1048576ULL;
                    if (total_vram_bytes > fixed_b) {
                        uint64_t per_n = (uint64_t)C.num_hidden_layers * (3ULL * (row_qb + row_sb) - (skip_sh ? 0ULL : (uint64_t)(H / 8)));
                        int auto_kh = (int)((total_vram_bytes - fixed_b) / std::max<uint64_t>(1ULL, per_n));
                        auto_kh = std::max(1024, std::min(I - 128, (auto_kh / 128) * 128));
                        dual_khot = auto_kh;
                        printf("[OROCHI DUAL-BRAIN] Auto-fitted to %.2f GiB VRAM (ctx=%d%s)\n",
                               (double)total_vram_bytes / 1073741824.0, max_ctx,
                               !draft_e2b_dir.empty() ? ", +1.05 GiB E2B draft" : "");
                        fflush(stdout);
                    }
                }
            }
            bool run_dual = (dual_khot > 0 || gpu_s2_k_auto > 0);
            if (run_dual && hm_in.empty() && !meta_dir.empty()) {
                std::string cached_hm = meta_dir + "/heatmap_universal.bin";
                if (FILE* f = std::fopen(cached_hm.c_str(), "rb")) {
                    hm_in.resize((size_t)C.num_hidden_layers * I);
                    size_t nr = std::fread(hm_in.data(), sizeof(float), hm_in.size(), f);
                    std::fclose(f);
                    if (nr != hm_in.size()) hm_in.clear();
                    else { printf("[OROCHI HEATMAP] Loaded cached %s\n", cached_hm.c_str()); fflush(stdout); }
                }
            }
            int dual_adapt = (gpu_s2_k_auto > 0) ? 0 : 1;
            if (const char* da = std::getenv("OROCHI_DUAL_ADAPT")) dual_adapt = std::atoi(da);
            if (run_dual && hm_in.empty()) {
                // Model-agnostic analytical weight salience (0.15s, ZERO external heatmap file required!):
                // scores every neuron r by ||W_gate[r]||_2 * ||W_up[r]||_2 (combined with ||W_down[:, r]||_2 below!)
                hm_in.assign((size_t)C.num_hidden_layers * I, 1.0f);
                int nb128_a = H >> 7;
                auto op_a = [&](int sid) -> const uint8_t* { return model.gpu_slab_ptr(sid); };
                pool.run([&](int tid, int nt) {
                    for (int li = tid; li < C.num_hidden_layers; li += nt) {
                        const auto& L = model.layers[li];
                        int okh = L.gpu_hot_experts;
                        const uint8_t* og_s  = op_a(L.wgate.slab_id) + L.wgate.off_s;
                        const uint8_t* ou_s  = op_a(L.wup.slab_id)   + L.wup.off_s;
                        const uint8_t* ocu_s = model.cpu_slab.data() + L.cpu_cold_up.off_s;
                        float* hl = hm_in.data() + (size_t)li * I;
                        for (int r = 0; r < I; ++r) {
                            const uint16_t* gs = (const uint16_t*)(og_s + (size_t)r * row_sb);
                            const uint16_t* us = (const uint16_t*)((r < okh) ? (ou_s + (size_t)r * row_sb) : (ocu_s + (size_t)(r - okh) * row_sb));
                            float sg = 0.0f, su = 0.0f;
                            for (int b = 0; b < nb128_a; ++b) {
                                float fg = fp16_to_f32(gs[b]); sg += fg * fg;
                                float fu = fp16_to_f32(us[b]); su += fu * fu;
                            }
                            hl[r] = std::sqrt((sg / (float)nb128_a + 1e-12f) * (su / (float)nb128_a + 1e-12f));
                        }
                    }
                });
                // Quiet: internal placement metrics computed without external files
            }
            if (run_dual && !hm_in.empty()) {
                auto t_dp0 = std::chrono::steady_clock::now();
                int base_kh = std::max(0, std::min(I - 128, (dual_khot / 128) * 128));
                auto old_ptr_pre = [&](int sid) -> const uint8_t* { return model.gpu_slab_ptr(sid); };

                // Precompute true residual-stream neuron importance rscore[li][r] = hl[r] * ||W_down[:, r]||_2 (RMS of S4 scales)
                int nb128 = H >> 7;
                std::vector<std::vector<float>> rscore_all(C.num_hidden_layers, std::vector<float>(I, 0.0f));
                std::vector<std::vector<int>> perm_all(C.num_hidden_layers, std::vector<int>(I, 0));
                pool.run([&](int tid, int nt) {
                    for (int li = tid; li < C.num_hidden_layers; li += nt) {
                        const auto& L = model.layers[li];
                        int okh = L.gpu_hot_experts;
                        const float* hl = hm_in.data() + (size_t)li * I;
                        const uint8_t* od_s = old_ptr_pre(L.wdown.slab_id) + L.wdown.off_s;
                        const uint8_t* ocd_s = model.cpu_slab.data() + L.cpu_cold_downT.off_s;
                        bool wdown_is_HI = (L.wdown.M == H && L.wdown.K == I);
                        if (wdown_is_HI) {
                            size_t hi_sb = s4_row_s16_stride(I) * 2ULL;
                            int nb_i128 = I >> 7;
                            std::vector<float> col_rms(nb_i128, 0.0f);
                            for (int h = 0; h < H; ++h) {
                                const uint16_t* srow = (const uint16_t*)(od_s + (size_t)h * hi_sb);
                                for (int ib = 0; ib < nb_i128; ++ib) { float fd = fp16_to_f32(srow[ib]); col_rms[ib] += fd * fd; }
                            }
                            for (int ib = 0; ib < nb_i128; ++ib) col_rms[ib] = std::sqrt(col_rms[ib] / (float)H + 1e-12f);
                            for (int r = 0; r < I; ++r) {
                                rscore_all[li][r] = hl[r] * col_rms[r >> 7];
                                perm_all[li][r] = r;
                            }
                        } else {
                            for (int r = 0; r < I; ++r) {
                                const uint16_t* srs = (const uint16_t*)((r < okh) ? (od_s + (size_t)r * row_sb) : (ocd_s + (size_t)(r - okh) * row_sb));
                                float sd = 0.0f;
                                for (int b = 0; b < nb128; ++b) { float fd = fp16_to_f32(srs[b]); sd += fd * fd; }
                                rscore_all[li][r] = hl[r] * std::sqrt(sd / (float)nb128 + 1e-12f);
                                perm_all[li][r] = r;
                            }
                        }
                        std::sort(perm_all[li].begin(), perm_all[li].end(), [&](int a, int b){ return rscore_all[li][a] > rscore_all[li][b]; });
                    }
                });

                // Adaptive Per-Layer L2-Energy GPU VRAM Allocation (same total VRAM budget = L * base_kh!)
                std::vector<int> layer_kh(C.num_hidden_layers, base_kh);
                if (dual_adapt > 0) {
                    int min_kh = std::max(1024, std::min(base_kh, base_kh - 1536));
                    int max_kh = std::min(I - 1024, std::max(base_kh + 1536, 11264));
                    std::vector<std::vector<double>> s2_cum(C.num_hidden_layers);
                    std::vector<double> tot2(C.num_hidden_layers, 1e-12);
                    for (int li = 0; li < C.num_hidden_layers; ++li) {
                        s2_cum[li].resize(I + 1, 0.0);
                        for (int r = 0; r < I; ++r) {
                            double v = (double)rscore_all[li][perm_all[li][r]];
                            s2_cum[li][r + 1] = s2_cum[li][r] + v * v;
                        }
                        tot2[li] = std::max(1e-12, s2_cum[li][I]);
                        layer_kh[li] = min_kh;
                    }
                    int rem_blk = (C.num_hidden_layers * base_kh - C.num_hidden_layers * min_kh) / 128;
                    for (int step_b = 0; step_b < rem_blk; ++step_b) {
                        int best_l = -1; double best_g = -1.0;
                        for (int li = 0; li < C.num_hidden_layers; ++li) {
                            int k = layer_kh[li];
                            if (k + 128 > max_kh) continue;
                            double g = (s2_cum[li][k + 128] - s2_cum[li][k]) / tot2[li];
                            if (g > best_g) { best_g = g; best_l = li; }
                        }
                        if (best_l < 0) break;
                        layer_kh[best_l] += 128;
                    }
                }

                const uint64_t MAX_SLAB = 3850ULL * 1024 * 1024;
                uint64_t cur0 = 0, cur1 = 0, cur2 = 0, cur3 = 0, curc = 0;
                ByteSlab nslab0, nslab1, nslab2, nslab3, ncpu;
                struct CopyPlan { S4Matrix* mat; int old_slab; uint64_t old_q, old_s; uint64_t qb, sb; };
                std::vector<CopyPlan> bb_copies;
                auto alloc_new = [&](int M, int K, S4Matrix& dst) {
                    dst.M = M; dst.K = K; dst.fmt = FMT_S4;
                    uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
                    uint64_t sb = s4_scale_bytes(M, K);
                    uint64_t tot = qb + sb;
                    if (cur0 + tot <= MAX_SLAB) {
                        dst.slab_id = 0; dst.off_q = cur0; dst.off_s = cur0 + qb; cur0 += tot;
                    } else if (cur1 + tot <= MAX_SLAB) {
                        dst.slab_id = 1; dst.off_q = cur1; dst.off_s = cur1 + qb; cur1 += tot;
                    } else if (cur2 + tot <= MAX_SLAB) {
                        dst.slab_id = 2; dst.off_q = cur2; dst.off_s = cur2 + qb; cur2 += tot;
                    } else {
                        dst.slab_id = 3; dst.off_q = cur3; dst.off_s = cur3 + qb; cur3 += tot;
                    }
                };
                auto plan_bb = [&](S4Matrix& m) {
                    uint64_t qb = ((uint64_t)m.M * (m.K / 2) + 15ULL) & ~15ULL;
                    uint64_t sb = s4_scale_bytes(m.M, m.K);
                    CopyPlan cp{&m, m.slab_id, m.off_q, m.off_s, qb, sb};
                    alloc_new(m.M, m.K, m);
                    bb_copies.push_back(cp);
                };
                std::vector<S4Matrix> old_g(C.num_hidden_layers), old_u(C.num_hidden_layers), old_d(C.num_hidden_layers);
                std::vector<S4Matrix> old_cu(C.num_hidden_layers), old_cd(C.num_hidden_layers);
                std::vector<S4Matrix> old_wq(C.num_hidden_layers), old_wo(C.num_hidden_layers);
                std::vector<int> old_kh(C.num_hidden_layers, 0);
                dual_cold_gate.resize(C.num_hidden_layers);
                stp_trace.resize(C.num_hidden_layers);
                cold_prior.resize(C.num_hidden_layers);
                cold_hm.resize(C.num_hidden_layers);
                dual_cold_layer_off.resize(C.num_hidden_layers);
                dual_cold_ud_off.resize(C.num_hidden_layers);
                simhash_pool_l.resize(C.num_hidden_layers);
                simhash_off_u4.resize(C.num_hidden_layers);

                // Single contiguous 7,936 B interleaved cold neuron block [W_gate | W_up | W_downT] -> 1 TLB entry/neuron!
                cold_off_gs = row_qb;
                cold_off_uq = (row_qb + row_sb + 15ULL) & ~15ULL;
                cold_off_us = cold_off_uq + row_qb;
                cold_off_dq = (cold_off_us + row_sb + 15ULL) & ~15ULL;
                cold_off_ds = cold_off_dq + row_qb;
                cold_neuron_stride = (cold_off_ds + row_sb + 63ULL) & ~63ULL;
                cold_gate_stride = cold_neuron_stride;
                cold_ud_stride = cold_neuron_stride;

                // Compute remaining cold L2 energy fraction per layer -> drives BOTH Adaptive K_COLD & Adaptive SimHash pool!
                std::vector<double> rem_e(C.num_hidden_layers, 1.0);
                double sum_rem = 0.0;
                for (int li = 0; li < C.num_hidden_layers; ++li) {
                    int lkh = layer_kh[li];
                    double tot2 = 1e-12, cold2 = 0.0;
                    for (int r = 0; r < I; ++r) {
                        double v = (double)rscore_all[li][perm_all[li][r]];
                        tot2 += v * v;
                        if (r >= lkh) cold2 += v * v;
                    }
                    rem_e[li] = std::pow(cold2 / tot2 + 0.02, 0.75);
                    sum_rem += rem_e[li];
                }
                layer_kcold_w.assign(C.num_hidden_layers, 1.0f);
                double avg_rem = sum_rem / std::max(1, C.num_hidden_layers);
                for (int li = 0; li < C.num_hidden_layers; ++li) {
                    float w = (float)(rem_e[li] / avg_rem);
                    if (li < 2 || li >= C.num_hidden_layers - 2) w *= 1.45f; // Model-agnostic boundary layer boost
                    layer_kcold_w[li] = std::max(0.45f, std::min(1.85f, w));
                }
                double wsum = 0.0; for (float w : layer_kcold_w) wsum += w;
                float wnorm = (float)C.num_hidden_layers / (float)std::max(1e-6, wsum);
                for (float& w : layer_kcold_w) w *= wnorm;

                cold_gmean.resize(C.num_hidden_layers);
                hot_wdown_T_host.resize(C.num_hidden_layers);
                hot_drms.resize(C.num_hidden_layers);
                cur_salience.resize(C.num_hidden_layers);
                prompt_hm.assign(C.num_hidden_layers, std::vector<float>(I, 0.0f));
                dual_brain_active = true;
                uint32_t cur_sh_u4 = 0;
                uint32_t n_u4_row = (uint32_t)(H >> 7);
                int min_lkh = I, max_lkh = 0;
                int min_sp = I, max_sp = 0;
                for (int li = 0; li < C.num_hidden_layers; ++li) {
                    auto& L = model.layers[li];
                    old_wq[li] = L.wq; old_wo[li] = L.wo;
                    if (L.is_lin) { plan_bb(L.wqkv); plan_bb(L.wz); plan_bb(L.wout); }
                    else {
                        if (!attn_qo_s3) plan_bb(L.wq);
                        plan_bb(L.wk);
                        if (!L.k_eq_v) plan_bb(L.wv);
                        if (!attn_qo_s3) plan_bb(L.wo);
                    }
                    old_g[li] = L.wgate; old_u[li] = L.wup; old_d[li] = L.wdown;
                    old_cu[li] = L.cpu_cold_up; old_cd[li] = L.cpu_cold_downT;
                    old_kh[li] = L.gpu_hot_experts;
                    int lkh = layer_kh[li];
                    int lkc = I - lkh;
                    if (lkh < min_lkh) min_lkh = lkh;
                    if (lkh > max_lkh) max_lkh = lkh;
                    if (lkh > 0) {
                        alloc_new(lkh, H, L.wgate);
                        alloc_new(lkh, H, L.wup);
                        alloc_new(H, lkh, L.wdown);
                    } else {
                        L.wgate = S4Matrix{}; L.wup = S4Matrix{}; L.wdown = S4Matrix{};
                    }
                    dual_cold_layer_off[li] = curc;
                    dual_cold_ud_off[li] = curc;
                    curc += (uint64_t)lkc * (uint64_t)cold_neuron_stride;
                    dual_cold_gate[li] = S4Matrix{}; L.cpu_cold_up = S4Matrix{}; L.cpu_cold_downT = S4Matrix{};
                    L.gpu_hot_experts = lkh;
                    L.gpu_exp_slab = 3;
                    L.mlp_on_gpu = true;
                    stp_trace[li].assign(lkc, 0.0f);
                    cold_prior[li].assign(lkc, 1.0f);
                    cold_gmean[li].assign(lkc, 0.014f);
                    cold_drms[li].assign(lkc, 1.0f);
                    int sp_target = (int)std::lrintf(4096.0f * layer_kcold_w[li]);
                    int sh_full = 1; if (const char* sf = std::getenv("OROCHI_SIMHASH_FULL")) sh_full = std::atoi(sf);
                    int sp = (gpu_s2_k_auto > 0 || !draft_e2b_dir.empty()) ? 0 : (sh_full ? lkc : std::max(2048, std::min(lkc, std::min(6144, sp_target))));
                    sp = (sp / 16) * 16;
                    if (sp < min_sp) min_sp = sp;
                    if (sp > max_sp) max_sp = sp;
                    simhash_pool_l[li] = sp;
                    simhash_off_u4[li] = cur_sh_u4;
                    cur_sh_u4 += (uint32_t)sp * n_u4_row;
                }
                simhash_host.assign((size_t)cur_sh_u4 * 4ULL, 0u);
                has_simhash_gpu = (cur_sh_u4 > 0);
                nslab0.resize(std::max<uint64_t>(256, cur0));
                nslab1.resize(std::max<uint64_t>(256, cur1));
                nslab2.resize(std::max<uint64_t>(256, cur2));
                nslab3.resize(std::max<uint64_t>(256, cur3));
                ncpu.resize(std::max<uint64_t>(256, curc));
                auto old_ptr = [&](int sid) -> const uint8_t* { return model.gpu_slab_ptr(sid); };
                auto new_ptr = [&](int sid) -> uint8_t* {
                    if (sid == 0) return nslab0.data();
                    if (sid == 1) return nslab1.data();
                    if (sid == 2) return nslab2.data();
                    return nslab3.data();
                };
                for (const auto& cp : bb_copies) {
                    const uint8_t* os = old_ptr(cp.old_slab);
                    uint8_t* ns = new_ptr(cp.mat->slab_id);
                    std::memcpy(ns + cp.mat->off_q, os + cp.old_q, cp.qb);
                    std::memcpy(ns + cp.mat->off_s, os + cp.old_s, cp.sb);
                }
                // Pack 3.125/3.25-bit DP4A OLS Attention W_q + W_o BEFORE old GPU slabs are released (cached on disk for 0.5s reloads!)
                ByteSlab attn_s3_host;
                if (attn_qo_s3) {
                    auto t_a3 = std::chrono::steady_clock::now();
                    gpu_s3_wq.assign(C.num_hidden_layers, S2Matrix{});
                    gpu_s3_wo.assign(C.num_hidden_layers, S2Matrix{});
                    uint64_t cur_a3 = 0;
                    int a3_sh = attn_qo_s3_g256 ? 8 : 7;
                    auto s3_sz = [&](int M, int K, uint64_t& oqb, uint64_t& oszb) -> uint64_t {
                        oqb  = (((uint64_t)M * (uint64_t)(K >> 7) * 48ULL) + 15ULL) & ~15ULL;
                        oszb = (((uint64_t)M * (uint64_t)(K >> a3_sh) * 4ULL) + 15ULL) & ~15ULL;
                        return oqb + oszb;
                    };
                    for (int li = 0; li < C.num_hidden_layers; ++li) {
                        uint64_t qb, szb;
                        uint64_t bq = s3_sz(old_wq[li].M, old_wq[li].K, qb, szb);
                        gpu_s3_wq[li] = {cur_a3, cur_a3 + qb, old_wq[li].M, old_wq[li].K, 0};
                        cur_a3 += bq;
                        uint64_t bo = s3_sz(old_wo[li].M, old_wo[li].K, qb, szb);
                        gpu_s3_wo[li] = {cur_a3, cur_a3 + qb, old_wo[li].M, old_wo[li].K, 0};
                        cur_a3 += bo;
                    }
                    attn_s3_host.resize(std::max<uint64_t>(256ULL, cur_a3));
                    struct A3Hdr { uint64_t magic, tot; };
                    const uint64_t A3_MAGIC = 0x33414F524F434849ULL;
                    std::string a3_cache;
                    if (!model_cache_dir.empty() && !std::getenv("OROCHI_NO_CACHE")) {
                        a3_cache = model_cache_dir + (attn_qo_s3_g256 ? ".orochi_attn_s3.v2.g256." : ".orochi_attn_s3.v1.")
                                 + std::to_string(C.num_hidden_layers) + "_"
                                 + std::to_string(H) + "_" + std::to_string(q_proj_out) + "_" + std::to_string(q_dim) + ".cache";
                    }
                    bool a3_hit = false;
                    if (!a3_cache.empty()) {
                        if (FILE* f = std::fopen(a3_cache.c_str(), "rb")) {
                            A3Hdr hdr{};
                            if (std::fread(&hdr, sizeof(hdr), 1, f) == 1 && hdr.magic == A3_MAGIC && hdr.tot == cur_a3) {
                                a3_hit = oro_fread_chunked(f, attn_s3_host.data(), cur_a3);
                            }
                            std::fclose(f);
                        }
                    }
                    if (!a3_hit) {
                        bool mlp_all_cpu = true;
                        for (int li = 0; li < C.num_hidden_layers; ++li) {
                            if (old_g[li].slab_id >= 0 || old_u[li].slab_id >= 0 || old_d[li].slab_id >= 0) { mlp_all_cpu = false; break; }
                        }
                        const int A3_CHUNK = 16;
                        for (int li_b = 0; li_b < C.num_hidden_layers; li_b += A3_CHUNK) {
                            int li_e = std::min(C.num_hidden_layers, li_b + A3_CHUNK);
                            pool.run([&](int tid, int nt) {
                                std::vector<float> frow(std::max(H, aout_dim));
                                for (int li = li_b + tid; li < li_e; li += nt) {
                                    auto pack_mat = [&](const S4Matrix& srcm, const S2Matrix& dstm) {
                                        const uint8_t* sp = old_ptr(srcm.slab_id);
                                        const uint8_t* sq = sp + srcm.off_q;
                                        const uint8_t* ss = sp + srcm.off_s;
                                        size_t rqb = (size_t)(srcm.K / 2);
                                        size_t rsb = s4_row_s16_stride(srcm.K) * 2ULL;
                                        uint32_t* dq = (uint32_t*)(attn_s3_host.data() + dstm.off_q);
                                        uint32_t* ds = (uint32_t*)(attn_s3_host.data() + dstm.off_sz);
                                        size_t w32 = (size_t)(srcm.K >> 7) * 12ULL;
                                        size_t szw = (size_t)(srcm.K >> a3_sh);
                                        for (int r = 0; r < srcm.M; ++r) {
                                            dequant_s4_row_f32((const uint32_t*)(sq + (size_t)r * rqb),
                                                               (const uint16_t*)(ss + (size_t)r * rsb), srcm.K, frow.data());
                                            if (attn_qo_s3_g256)
                                                pack_gpu_s3_f32_ols_g256(frow.data(), srcm.K, dq + (size_t)r * w32, ds + (size_t)r * szw, true);
                                            else
                                                pack_gpu_s3_f32_ols(frow.data(), srcm.K, dq + (size_t)r * w32, ds + (size_t)r * szw, true);
                                        }
                                    };
                                    pack_mat(old_wq[li], gpu_s3_wq[li]);
                                    pack_mat(old_wo[li], gpu_s3_wo[li]);
                                }
                            });
#ifndef _WIN32
                            if (mlp_all_cpu) {
                                // Release consumed old_wq/old_wo pages immediately so peak RAM stays flat on 70B+!
                                for (int li = li_b; li < li_e; ++li) {
                                    for (const S4Matrix* sm : { &old_wq[li], &old_wo[li] }) {
                                        if (sm->slab_id < 0 || sm->slab_id > 3) continue;
                                        uint8_t* base_p = model.gpu_slab_ptr(sm->slab_id);
                                        if (!base_p) continue;
                                        uint64_t qb = ((uint64_t)sm->M * (sm->K / 2) + 15ULL) & ~15ULL;
                                        uint64_t sb = s4_scale_bytes(sm->M, sm->K);
                                        uintptr_t p0 = ((uintptr_t)(base_p + sm->off_q) + 4095ULL) & ~4095ULL;
                                        uintptr_t p1 = ((uintptr_t)(base_p + sm->off_q + qb + sb)) & ~4095ULL;
                                        if (p1 > p0) madvise((void*)p0, (size_t)(p1 - p0), MADV_DONTNEED);
                                    }
                                }
                            }
#endif
                        }
                        if (mlp_all_cpu) {
                            model.gpu_slab0.clear(); model.gpu_slab1.clear();
                            model.gpu_slab2.clear(); model.gpu_slab3.clear();
                        }
                        if (!a3_cache.empty()) {
                            std::string tmp = a3_cache + ".tmp";
                            if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
                                A3Hdr hdr{A3_MAGIC, cur_a3};
                                bool okw = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1) &&
                                           oro_fwrite_chunked(f, attn_s3_host.data(), cur_a3);
                                if (okw && std::fflush(f) != 0) okw = false;
                                if (std::fclose(f) != 0) okw = false;
                                if (okw) {
#ifdef _WIN32
                                    MoveFileExA(tmp.c_str(), a3_cache.c_str(), MOVEFILE_REPLACE_EXISTING);
#else
                                    std::rename(tmp.c_str(), a3_cache.c_str());
#endif
                                } else {
                                    std::remove(tmp.c_str());
                                }
                            }
                        }
                    }
                    b_slab_attn_s3 = make_buf(std::max<uint64_t>(256ULL, cur_a3), S, DL);
                    upload_chunked(b_slab_attn_s3, attn_s3_host.data(), cur_a3);
                    attn_s3_host.clear();
                    double a3_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_a3).count();
                    printf("[OROCHI ATTN-S3] Packed %.3f-bit(%s) DP4A W_q+W_o (%.2f GiB%s) in %.1f ms (frees ~0.48 GiB for GPU MLP/LM!)\n",
                           attn_qo_s3_g256 ? 3.125 : 3.250, attn_qo_s3_g256 ? "g256" : "g128",
                           (double)cur_a3 / 1073741824.0, a3_hit ? " · CACHE HIT" : "", a3_ms);
                    fflush(stdout);
                }
                // Precompute suffix minimum offsets per old slab so we can MADV_DONTNEED consumed pages
                // chunk-by-chunk as nslab/ncpu demand-page in (cuts 30B+ peak RAM by ~11 GiB on 32 GB hosts!).
                std::vector<std::array<uint64_t, 5>> suf_min(C.num_hidden_layers + 1);
                {
                    auto slab_idx = [](int sid) -> int { return (sid >= 0 && sid <= 3) ? sid : 4; };
                    uint64_t szs[5] = { model.gpu_slab0.size(), model.gpu_slab1.size(),
                                        model.gpu_slab2.size(), model.gpu_slab3.size(), model.cpu_slab.size() };
                    for (int s = 0; s < 5; ++s) suf_min[C.num_hidden_layers][s] = szs[s];
                    for (int li = C.num_hidden_layers - 1; li >= 0; --li) {
                        suf_min[li] = suf_min[li + 1];
                        auto upd = [&](const S4Matrix& m) {
                            if (m.M <= 0 || m.K <= 0) return;
                            int s = slab_idx(m.slab_id);
                            uint64_t lo = std::min(m.off_q, m.off_s);
                            if (lo < suf_min[li][s]) suf_min[li][s] = lo;
                        };
                        upd(old_g[li]); upd(old_u[li]); upd(old_d[li]); upd(old_cu[li]); upd(old_cd[li]);
                    }
                }
                uint64_t released_end[5] = {0, 0, 0, 0, 0};
                (void)released_end;
                const int CHUNK_L = 8;
                for (int li_base = 0; li_base < C.num_hidden_layers; li_base += CHUNK_L) {
                int li_end = std::min(C.num_hidden_layers, li_base + CHUNK_L);
                pool.run([&](int tid, int nt) {
                    static constexpr int SH[8] = {0, 16, 4, 20, 8, 24, 12, 28};
                    for (int li = li_base + tid; li < li_end; li += nt) {
                        const auto& L = model.layers[li];
                        int okh = old_kh[li];
                        int lkh = layer_kh[li];
                        int lkc = I - lkh;
                        int sp  = simhash_pool_l[li];
                        const auto& perm = perm_all[li];
                        const auto& rsc  = rscore_all[li];

                        const uint8_t* og_q = old_ptr(old_g[li].slab_id) + old_g[li].off_q;
                        const uint8_t* og_s = old_ptr(old_g[li].slab_id) + old_g[li].off_s;
                        const uint8_t* ou_q = old_ptr(old_u[li].slab_id) + old_u[li].off_q;
                        const uint8_t* ou_s = old_ptr(old_u[li].slab_id) + old_u[li].off_s;
                        const uint8_t* od_q = old_ptr(old_d[li].slab_id) + old_d[li].off_q;
                        const uint8_t* od_s = old_ptr(old_d[li].slab_id) + old_d[li].off_s;
                        const uint8_t* ocu_q = model.cpu_slab.data() + old_cu[li].off_q;
                        const uint8_t* ocu_s = model.cpu_slab.data() + old_cu[li].off_s;
                        const uint8_t* ocd_q = model.cpu_slab.data() + old_cd[li].off_q;
                        const uint8_t* ocd_s = model.cpu_slab.data() + old_cd[li].off_s;

                        // If gguf_jit loaded this dense model in 100%-GPU [H, I] layout (okh == I),
                        // transpose old_d[li] cleanly from [H, I] -> [I, H] before Dual-Brain / 3-bit S3 packing!
                        std::vector<uint8_t> dT_q_buf, dT_s_buf;
                        if (old_d[li].M == H && old_d[li].K == I) {
                            dT_q_buf.resize((size_t)I * row_qb);
                            dT_s_buf.resize((size_t)I * row_sb);
                            size_t hi_qb = (size_t)(I / 2);
                            size_t hi_sb = s4_row_s16_stride(I) * 2ULL;
                            int nb_i128 = I >> 7;
                            std::vector<float> htile((size_t)128 * (size_t)H);
                            for (int ib = 0; ib < nb_i128; ++ib) {
                                for (int h = 0; h < H; ++h) {
                                    const uint32_t* srq = (const uint32_t*)(od_q + (size_t)h * hi_qb) + (size_t)ib * 16ULL;
                                    const uint16_t* srs = (const uint16_t*)(od_s + (size_t)h * hi_sb);
                                    float sc = fp16_to_f32(srs[ib]);
                                    for (int u = 0; u < 16; ++u) {
                                        uint32_t w = srq[u];
                                        for (int k = 0; k < 8; ++k)
                                            htile[(size_t)(u * 8 + k) * (size_t)H + (size_t)h] = (float)((int)((w >> SH[k]) & 0xFu) - 8) * sc;
                                    }
                                }
                                for (int li_r = 0; li_r < 128; ++li_r) {
                                    int r_out = ib * 128 + li_r;
                                    const float* rrow = htile.data() + (size_t)li_r * (size_t)H;
                                    uint32_t* rq_o = (uint32_t*)(dT_q_buf.data() + (size_t)r_out * row_qb);
                                    uint16_t* rs_o = (uint16_t*)(dT_s_buf.data() + (size_t)r_out * row_sb);
                                    for (int g = 0; g < nb128; ++g)
                                        quant128_s4_magic(rrow + (g << 7), rq_o + (g << 4), rs_o + g);
                                }
                            }
                            od_q = dT_q_buf.data();
                            od_s = dT_s_buf.data();
                        }

                        uint8_t* ng_q  = new_ptr(L.wgate.slab_id) + L.wgate.off_q;
                        uint8_t* ng_s  = new_ptr(L.wgate.slab_id) + L.wgate.off_s;
                        uint8_t* nu_q  = new_ptr(L.wup.slab_id)   + L.wup.off_q;
                        uint8_t* nu_s  = new_ptr(L.wup.slab_id)   + L.wup.off_s;
                        uint8_t* nd_q  = new_ptr(L.wdown.slab_id) + L.wdown.off_q;
                        uint8_t* nd_s  = new_ptr(L.wdown.slab_id) + L.wdown.off_s;
                        uint8_t* ncl_g  = ncpu.data() + dual_cold_layer_off[li];
                        uint8_t* ncl_ud = ncpu.data() + dual_cold_ud_off[li];

                        for (int r = 0; r < I; ++r) {
                            int src = perm[r];
                            const uint8_t* suq = (src < okh) ? (ou_q + (size_t)src * row_qb) : (ocu_q + (size_t)(src - okh) * row_qb);
                            const uint8_t* sus = (src < okh) ? (ou_s + (size_t)src * row_sb) : (ocu_s + (size_t)(src - okh) * row_sb);
                            const uint8_t* sdq = (src < okh) ? (od_q + (size_t)src * row_qb) : (ocd_q + (size_t)(src - okh) * row_qb);
                            const uint8_t* sds = (src < okh) ? (od_s + (size_t)src * row_sb) : (ocd_s + (size_t)(src - okh) * row_sb);
                            if (r == 0) {
                                if (gpu_s2_k_auto <= 0) hot_wdown_T_host[li].resize((size_t)lkh * (row_qb + row_sb));
                                hot_drms[li].resize(lkh);
                                cur_salience[li].resize(I);
                            }
                            cur_salience[li][r] = rsc[src];
                            if (r < lkh) {
                                std::memcpy(ng_q + (size_t)r * row_qb, og_q + (size_t)src * row_qb, row_qb);
                                std::memcpy(ng_s + (size_t)r * row_sb, og_s + (size_t)src * row_sb, row_sb);
                                std::memcpy(nu_q + (size_t)r * row_qb, suq, row_qb);
                                std::memcpy(nu_s + (size_t)r * row_sb, sus, row_sb);
                                if (!hot_wdown_T_host[li].empty()) {
                                    uint8_t* hdt = hot_wdown_T_host[li].data() + (size_t)r * (row_qb + row_sb);
                                    std::memcpy(hdt,          sdq, row_qb);
                                    std::memcpy(hdt + row_qb, sds, row_sb);
                                }
                                const uint16_t* drp = (const uint16_t*)sds;
                                float sd2 = 0.0f; for (int b = 0; b < nb128; ++b) { float fd = fp16_to_f32(drp[b]); sd2 += fd * fd; }
                                hot_drms[li][r] = std::sqrt(sd2 / (float)nb128 + 1e-12f);
                            } else {
                                int cj = r - lkh;
                                uint8_t* ngp = ncl_g  + (size_t)cj * cold_gate_stride;
                                uint8_t* nud = ncl_ud + (size_t)cj * cold_ud_stride;
                                std::memcpy(ngp,               og_q + (size_t)src * row_qb, row_qb);
                                std::memcpy(ngp + cold_off_gs, og_s + (size_t)src * row_sb, row_sb);
                                std::memcpy(nud + cold_off_uq, suq, row_qb);
                                std::memcpy(nud + cold_off_us, sus, row_sb);
                                std::memcpy(nud + cold_off_dq, sdq, row_qb);
                                std::memcpy(nud + cold_off_ds, sds, row_sb);
                            }
                        }

                        // Tiled row-major repack of GPU hot W_down [H, lkh] -> 388 GB/s gemv_s4_off!
                        if (lkh > 0) {
                            std::vector<float> dtile((size_t)128 * lkh);
                            uint32_t* nd_q32 = (uint32_t*)nd_q;
                            uint16_t* nd_s16 = (uint16_t*)nd_s;
                            size_t d_sstr = s4_row_s16_stride(lkh);
                            int d_ng128 = lkh >> 7;
                            for (int b = 0; b < nb128; ++b) {
                                for (int r = 0; r < lkh; ++r) {
                                    int src = perm[r];
                                    const uint32_t* srq = (const uint32_t*)((src < okh) ? (od_q + (size_t)src * row_qb) : (ocd_q + (size_t)(src - okh) * row_qb));
                                    const uint16_t* srs = (const uint16_t*)((src < okh) ? (od_s + (size_t)src * row_sb) : (ocd_s + (size_t)(src - okh) * row_sb));
                                    float sc = fp16_to_f32(srs[b]);
                                    const uint32_t* bq = srq + (size_t)b * 16ULL;
                                    for (int u = 0; u < 16; ++u) {
                                        uint32_t w = bq[u];
                                        for (int k = 0; k < 8; ++k)
                                            dtile[(size_t)(u * 8 + k) * lkh + r] = (float)((int)((w >> SH[k]) & 0xFu) - 8) * sc;
                                    }
                                }
                                for (int lh = 0; lh < 128; ++lh) {
                                    int h = b * 128 + lh;
                                    const float* hrow = dtile.data() + (size_t)lh * lkh;
                                    uint32_t* rq_out = nd_q32 + (size_t)h * (lkh / 8);
                                    uint16_t* rs_out = nd_s16 + (size_t)h * d_sstr;
                                    for (int g = 0; g < d_ng128; ++g)
                                        quant128_s4_magic(hrow + (g << 7), rq_out + (g << 4), rs_out + g);
                                }
                            }
                        }

                        // Build cold_hm prior + 1-bit SimHash + cold_prior (grms * urms * drms)
                        cold_hm[li].resize(lkc);
                        double hsum = 0.0;
                        for (int j = 0; j < lkc; ++j) { float v = rsc[perm[lkh + j]]; cold_hm[li][j] = v; hsum += v; }
                        float hmean = (float)(hsum / std::max(1, lkc)) + 1e-6f;
                        for (int j = 0; j < lkc; ++j) cold_hm[li][j] = std::sqrt(cold_hm[li][j] / hmean + 0.05f);

                        size_t w32_per_row = (size_t)(H >> 5);
                        uint32_t* sh_layer = simhash_host.data() + (size_t)simhash_off_u4[li] * 4ULL;
                        for (int j = 0; j < lkc; ++j) {
                            const uint8_t*  ngp = ncl_g  + (size_t)j * cold_gate_stride;
                            const uint8_t*  nud = ncl_ud + (size_t)j * cold_ud_stride;
                            const uint32_t* rq = (const uint32_t*)ngp;
                            const uint16_t* gr = (const uint16_t*)(ngp + cold_off_gs);
                            const uint16_t* ur = (const uint16_t*)(nud + cold_off_us);
                            const uint16_t* dr = (const uint16_t*)(nud + cold_off_ds);
                            float su_s = 0.0f, sd_s = 0.0f;
                            double abs_g_sum = 0.0;
                            uint32_t* dst_w = (j < sp) ? (sh_layer + (size_t)j * w32_per_row) : nullptr;
                            for (int b = 0; b < nb128; ++b) {
                                float fg = fp16_to_f32(gr[b]);
                                float fu = fp16_to_f32(ur[b]); su_s += fu * fu;
                                float fd = fp16_to_f32(dr[b]); sd_s += fd * fd;
                                if (dst_w) {
                                    const uint32_t* bq = rq + (size_t)b * 16ULL;
                                    uint32_t bits[4] = {0u, 0u, 0u, 0u};
                                    int blk_abs = 0;
                                    for (int u = 0; u < 16; ++u) {
                                        uint32_t w = bq[u];
                                        int wi = u >> 2;
                                        int bo = (u & 3) << 3;
                                        for (int k = 0; k < 8; ++k) {
                                            int qv = (int)((w >> SH[k]) & 0xFu) - 8;
                                            if (qv >= 0) bits[wi] |= (1u << (bo + k));
                                            blk_abs += (qv >= 0) ? qv : -qv;
                                        }
                                    }
                                    abs_g_sum += (double)blk_abs * (double)fg;
                                    dst_w[b * 4 + 0] = bits[0];
                                    dst_w[b * 4 + 1] = bits[1];
                                    dst_w[b * 4 + 2] = bits[2];
                                    dst_w[b * 4 + 3] = bits[3];
                                }
                            }
                            float inv_n = 1.0f / (float)nb128;
                            cold_gmean[li][j] = (dst_w && abs_g_sum > 0.0) ? (float)(abs_g_sum / (double)H) : 0.014f;
                            float dr_v = std::sqrt(sd_s * inv_n + 1e-12f);
                            cold_drms[li][j]  = dr_v;
                            cold_prior[li][j] = std::sqrt(su_s * inv_n + 1e-12f) * dr_v;
                        }
                    }
                });
#ifndef _WIN32
                {
                    ByteSlab* slabs[5] = { &model.gpu_slab0, &model.gpu_slab1, &model.gpu_slab2, &model.gpu_slab3, &model.cpu_slab };
                    for (int s = 0; s < 5; ++s) {
                        uint64_t lim = suf_min[li_end][s];
                        if (lim > released_end[s] + 4096ULL && slabs[s]->data()) {
                            uintptr_t base = (uintptr_t)slabs[s]->data();
                            uintptr_t a = (base + released_end[s] + 4095ULL) & ~(uintptr_t)4095ULL;
                            uintptr_t b = (base + lim) & ~(uintptr_t)4095ULL;
                            if (b > a) madvise((void*)a, (size_t)(b - a), MADV_DONTNEED);
                            released_end[s] = lim;
                        }
                    }
                }
#endif
                }
                model.gpu_slab0.swap(nslab0); nslab0.clear();
                model.gpu_slab1.swap(nslab1); nslab1.clear();
                model.gpu_slab2.swap(nslab2); nslab2.clear();
                model.gpu_slab3.swap(nslab3); nslab3.clear();
                model.cpu_slab.swap(ncpu);    ncpu.clear();
                double dp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dp0).count();
                (void)min_lkh; (void)max_lkh; (void)base_kh; (void)min_sp; (void)max_sp;
                printf("[OROCHI DUAL-BRAIN] Packed GPU+RAM layout in %.1f ms\n", dp_ms);
                fflush(stdout);
                hm_in.clear();
            }

            // Optional ALL-GPU Heat-Map Repacker (OROCHI_ALLGPU_KHOT=7680..8576):
            // Supports non-uniform per-layer allocation (sparse edge layers L00..L07 & L56..L63 vs dense core L08..L55!),
            // true residual-stream ranking (hm[r] * ||W_down[:, r]||_2), and optional energy-preserving MLP scale!
            int allgpu_khot = 0;
            if (const char* agk = std::getenv("OROCHI_ALLGPU_KHOT")) allgpu_khot = std::atoi(agk);
            int allgpu_nonunif = 0;
            if (const char* nu = std::getenv("OROCHI_NONUNIF")) allgpu_nonunif = std::atoi(nu);
            float mlp_comp_pow = 0.0f;
            if (const char* mc = std::getenv("OROCHI_MLP_COMP")) mlp_comp_pow = (float)std::atof(mc);
            layer_mlp_scale.assign(C.num_hidden_layers, 1.0f);
            if (allgpu_khot > 0 && !hm_in.empty()) {
                auto t_rp0 = std::chrono::steady_clock::now();
                int base_kh = std::min(I, (allgpu_khot / 128) * 128);
                std::vector<int> layer_kh(C.num_hidden_layers, base_kh);
                if (allgpu_nonunif > 0 && C.num_hidden_layers >= 32) {
                    // Sparse edge layers (first 8 & last 8 = 25% of layers) donate neurons to dense core layers (75% of layers)!
                    int edge_kh = std::max(2048, ((base_kh - allgpu_nonunif * 3) / 128) * 128);
                    int core_kh = std::min(I, ((base_kh + allgpu_nonunif) / 128) * 128);
                    for (int li = 0; li < C.num_hidden_layers; ++li) {
                        bool is_edge = (li < 8 || li >= C.num_hidden_layers - 8);
                        layer_kh[li] = is_edge ? edge_kh : core_kh;
                    }
                }
                const uint64_t MAX_SLAB = (4ULL << 30) - (64ULL << 20);
                uint64_t cur0 = 0, cur1 = 0;
                ByteSlab nslab0, nslab1;
                struct CopyPlan { S4Matrix* mat; int old_slab; uint64_t old_q, old_s; uint64_t qb, sb; };
                std::vector<CopyPlan> bb_copies;
                auto alloc_new = [&](int M, int K, S4Matrix& dst) {
                    dst.M = M; dst.K = K; dst.fmt = FMT_S4;
                    uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
                    uint64_t sb = s4_scale_bytes(M, K);
                    uint64_t tot = qb + sb;
                    if (cur0 + tot <= MAX_SLAB) {
                        dst.slab_id = 0; dst.off_q = cur0; dst.off_s = cur0 + qb; cur0 += tot;
                    } else {
                        dst.slab_id = 1; dst.off_q = cur1; dst.off_s = cur1 + qb; cur1 += tot;
                    }
                };
                auto plan_bb = [&](S4Matrix& m) {
                    uint64_t qb = ((uint64_t)m.M * (m.K / 2) + 15ULL) & ~15ULL;
                    uint64_t sb = s4_scale_bytes(m.M, m.K);
                    CopyPlan cp{&m, m.slab_id, m.off_q, m.off_s, qb, sb};
                    alloc_new(m.M, m.K, m);
                    bb_copies.push_back(cp);
                };
                std::vector<S4Matrix> old_g(C.num_hidden_layers), old_u(C.num_hidden_layers), old_d(C.num_hidden_layers);
                std::vector<int> old_kh(C.num_hidden_layers, 0);
                for (int li = 0; li < C.num_hidden_layers; ++li) {
                    auto& L = model.layers[li];
                    if (L.is_lin) { plan_bb(L.wqkv); plan_bb(L.wz); plan_bb(L.wout); }
                    else          { plan_bb(L.wq);   plan_bb(L.wk); if (!L.k_eq_v) plan_bb(L.wv); plan_bb(L.wo); }
                    old_g[li] = L.wgate; old_u[li] = L.wup; old_d[li] = L.wdown;
                    old_kh[li] = L.gpu_hot_experts;
                    int lkh = layer_kh[li];
                    if (lkh > 0) {
                        alloc_new(lkh, H, L.wgate);
                        alloc_new(lkh, H, L.wup);
                        alloc_new(H, lkh, L.wdown);
                    } else {
                        L.wgate = S4Matrix{}; L.wup = S4Matrix{}; L.wdown = S4Matrix{};
                    }
                    L.gpu_hot_experts = lkh;
                    L.gpu_exp_slab = 1;
                    L.mlp_on_gpu = true;
                }
                nslab0.resize(std::max<uint64_t>(256, cur0));
                nslab1.resize(std::max<uint64_t>(256, cur1));
                auto old_ptr = [&](int sid) -> const uint8_t* { return (sid < 0) ? model.cpu_slab.data() : ((sid == 1) ? model.gpu_slab1.data() : model.gpu_slab0.data()); };
                auto new_ptr = [&](int sid) -> uint8_t* { return (sid == 1) ? nslab1.data() : nslab0.data(); };
                for (const auto& cp : bb_copies) {
                    const uint8_t* os = old_ptr(cp.old_slab);
                    uint8_t* ns = new_ptr(cp.mat->slab_id);
                    std::memcpy(ns + cp.mat->off_q, os + cp.old_q, cp.qb);
                    std::memcpy(ns + cp.mat->off_s, os + cp.old_s, cp.sb);
                }
                int ng128 = H >> 7;
                pool.run([&](int tid, int nt) {
                    std::vector<int> perm(I);
                    std::vector<float> rscore(I);
                    for (int li = tid; li < C.num_hidden_layers; li += nt) {
                        const auto& L = model.layers[li];
                        int lkh = layer_kh[li];
                        int okh = old_kh[li];
                        const float* hl = hm_in.data() + (size_t)li * I;
                        const uint8_t* og_q = old_ptr(old_g[li].slab_id) + old_g[li].off_q;
                        const uint8_t* og_s = old_ptr(old_g[li].slab_id) + old_g[li].off_s;
                        const uint8_t* ou_q = old_ptr(old_u[li].slab_id) + old_u[li].off_q;
                        const uint8_t* ou_s = old_ptr(old_u[li].slab_id) + old_u[li].off_s;
                        const uint8_t* od_q = old_ptr(old_d[li].slab_id) + old_d[li].off_q;
                        const uint8_t* od_s = old_ptr(old_d[li].slab_id) + old_d[li].off_s;
                        const uint8_t* cu_q = model.cpu_slab.data() + L.cpu_cold_up.off_q;
                        const uint8_t* cu_s = model.cpu_slab.data() + L.cpu_cold_up.off_s;
                        const uint8_t* cd_q = model.cpu_slab.data() + L.cpu_cold_downT.off_q;
                        const uint8_t* cd_s = model.cpu_slab.data() + L.cpu_cold_downT.off_s;

                        // Rank by TRUE residual-stream impact: hm[r] * ||W_down[:, r]||_2!
                        double tot_e2 = 0.0;
                        for (int r = 0; r < I; ++r) {
                            const uint16_t* dr = (r < okh) ? ((const uint16_t*)od_s + (size_t)r * s_str)
                                                           : ((const uint16_t*)cd_s + (size_t)(r - okh) * s_str);
                            float sd = 0.0f;
                            for (int g = 0; g < ng128; ++g) { float f = fp16_to_f32(dr[g]); sd += f * f; }
                            float sc = hl[r] * std::sqrt(sd / (float)ng128);
                            rscore[r] = sc;
                            tot_e2 += (double)sc * sc;
                            perm[r] = r;
                        }
                        std::partial_sort(perm.begin(), perm.begin() + lkh, perm.end(), [&](int a, int b){ return rscore[a] > rscore[b]; });
                        if (mlp_comp_pow > 0.0f && tot_e2 > 1e-12) {
                            double keep_e2 = 0.0;
                            for (int r = 0; r < lkh; ++r) { double v = rscore[perm[r]]; keep_e2 += v * v; }
                            double frac = std::max(0.5, keep_e2 / tot_e2);
                            layer_mlp_scale[li] = std::min(1.18f, (float)std::pow(1.0 / frac, (double)mlp_comp_pow));
                        }

                        uint8_t* ng_q = new_ptr(L.wgate.slab_id) + L.wgate.off_q;
                        uint8_t* ng_s = new_ptr(L.wgate.slab_id) + L.wgate.off_s;
                        uint8_t* nu_q = new_ptr(L.wup.slab_id)   + L.wup.off_q;
                        uint8_t* nu_s = new_ptr(L.wup.slab_id)   + L.wup.off_s;
                        uint8_t* nd_q = new_ptr(L.wdown.slab_id) + L.wdown.off_q;
                        uint8_t* nd_s = new_ptr(L.wdown.slab_id) + L.wdown.off_s;
                        for (int r = 0; r < lkh; ++r) {
                            int src = perm[r];
                            std::memcpy(ng_q + (size_t)r * row_qb, og_q + (size_t)src * row_qb, row_qb);
                            std::memcpy(ng_s + (size_t)r * row_sb, og_s + (size_t)src * row_sb, row_sb);
                            if (src < okh) {
                                std::memcpy(nu_q + (size_t)r * row_qb, ou_q + (size_t)src * row_qb, row_qb);
                                std::memcpy(nu_s + (size_t)r * row_sb, ou_s + (size_t)src * row_sb, row_sb);
                            } else {
                                int cj = src - okh;
                                std::memcpy(nu_q + (size_t)r * row_qb, cu_q + (size_t)cj * row_qb, row_qb);
                                std::memcpy(nu_s + (size_t)r * row_sb, cu_s + (size_t)cj * row_sb, row_sb);
                            }
                        }
                        static constexpr int SH_RM[8] = {0, 16, 4, 20, 8, 24, 12, 28};
                        std::vector<float> dtile((size_t)128 * lkh);
                        uint32_t* nd_q32 = (uint32_t*)nd_q;
                        uint16_t* nd_s16 = (uint16_t*)nd_s;
                        size_t d_sstr = s4_row_s16_stride(lkh);
                        int d_ng128 = lkh >> 7;
                        for (int b = 0; b < ng128; ++b) {
                            for (int r = 0; r < lkh; ++r) {
                                int src = perm[r];
                                const uint32_t* srq = (const uint32_t*)((src < okh) ? (od_q + (size_t)src * row_qb) : (cd_q + (size_t)(src - okh) * row_qb));
                                const uint16_t* srs = (const uint16_t*)((src < okh) ? (od_s + (size_t)src * row_sb) : (cd_s + (size_t)(src - okh) * row_sb));
                                float sc = fp16_to_f32(srs[b]);
                                const uint32_t* bq = srq + (size_t)b * 16ULL;
                                for (int u = 0; u < 16; ++u) {
                                    uint32_t w = bq[u];
                                    for (int k = 0; k < 8; ++k)
                                        dtile[(size_t)(u * 8 + k) * lkh + r] = (float)((int)((w >> SH_RM[k]) & 0xFu) - 8) * sc;
                                }
                            }
                            for (int lh = 0; lh < 128; ++lh) {
                                int h = b * 128 + lh;
                                const float* hrow = dtile.data() + (size_t)lh * lkh;
                                uint32_t* rq_out = nd_q32 + (size_t)h * (lkh / 8);
                                uint16_t* rs_out = nd_s16 + (size_t)h * d_sstr;
                                for (int g = 0; g < d_ng128; ++g)
                                    quant128_s4_magic(hrow + (g << 7), rq_out + (g << 4), rs_out + g);
                            }
                        }
                    }
                });
                model.gpu_slab0.swap(nslab0);
                model.gpu_slab1.swap(nslab1);
                model.cpu_slab.clear();
                double rp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rp0).count();
                printf("[OROCHI ALL-GPU HEATMAP] Packed edge=%d / core=%d (avg %d/%d = %.1f%%) FULL 4-bit S4 neurons/L into %.2f GiB GPU VRAM in %.1f ms! (comp=%.2f)\n",
                       layer_kh[0], layer_kh[C.num_hidden_layers / 2], base_kh, I, 100.0 * base_kh / I,
                       (double)(model.gpu_slab0.size() + model.gpu_slab1.size()) / 1073741824.0, rp_ms, mlp_comp_pow);
                fflush(stdout);
                hm_in.clear(); // already applied
            }

            if (!hm_in.empty()) {
                auto t_hm0 = std::chrono::steady_clock::now();
                pool.run([&](int tid, int nt) {
                    std::vector<uint8_t> tmp_gq((size_t)I * row_qb), tmp_gs((size_t)I * row_sb);
                    std::vector<uint8_t> tmp_uq((size_t)I * row_qb), tmp_us((size_t)I * row_sb);
                    std::vector<uint8_t> tmp_dq((size_t)I * row_qb), tmp_ds((size_t)I * row_sb);
                    std::vector<int> perm(I);
                    for (int li = tid; li < C.num_hidden_layers; li += nt) {
                        const auto& L = model.layers[li];
                        if (!(L.mlp_on_gpu && L.gpu_exp_slab == 2)) continue;
                        int kh = L.gpu_hot_experts, kc = I - kh;
                        const float* hl = hm_in.data() + (size_t)li * I;
                        for (int r = 0; r < I; ++r) perm[r] = r;
                        std::sort(perm.begin(), perm.end(), [&](int a, int b){ return hl[a] > hl[b]; });

                        uint8_t* sg_slab = (L.wgate.slab_id == 1) ? model.gpu_slab1.data() : model.gpu_slab0.data();
                        uint8_t* su_slab = (L.wup.slab_id   == 1) ? model.gpu_slab1.data() : model.gpu_slab0.data();
                        uint8_t* sd_slab = (L.wdown.slab_id == 1) ? model.gpu_slab1.data() : model.gpu_slab0.data();
                        uint8_t* cg_q = sg_slab + L.wgate.off_q; uint8_t* cg_s = sg_slab + L.wgate.off_s;
                        uint8_t* hu_q = su_slab + L.wup.off_q;   uint8_t* hu_s = su_slab + L.wup.off_s;
                        uint8_t* hd_q = sd_slab + L.wdown.off_q; uint8_t* hd_s = sd_slab + L.wdown.off_s;
                        uint8_t* cu_q = model.cpu_slab.data() + L.cpu_cold_up.off_q;
                        uint8_t* cu_s = model.cpu_slab.data() + L.cpu_cold_up.off_s;
                        uint8_t* cd_q = model.cpu_slab.data() + L.cpu_cold_downT.off_q;
                        uint8_t* cd_s = model.cpu_slab.data() + L.cpu_cold_downT.off_s;

                        for (int nr_i = 0; nr_i < I; ++nr_i) {
                            int old_r = perm[nr_i];
                            std::memcpy(tmp_gq.data() + (size_t)nr_i * row_qb, cg_q + (size_t)old_r * row_qb, row_qb);
                            std::memcpy(tmp_gs.data() + (size_t)nr_i * row_sb, cg_s + (size_t)old_r * row_sb, row_sb);
                            if (old_r < kh) {
                                std::memcpy(tmp_uq.data() + (size_t)nr_i * row_qb, hu_q + (size_t)old_r * row_qb, row_qb);
                                std::memcpy(tmp_us.data() + (size_t)nr_i * row_sb, hu_s + (size_t)old_r * row_sb, row_sb);
                                std::memcpy(tmp_dq.data() + (size_t)nr_i * row_qb, hd_q + (size_t)old_r * row_qb, row_qb);
                                std::memcpy(tmp_ds.data() + (size_t)nr_i * row_sb, hd_s + (size_t)old_r * row_sb, row_sb);
                            } else {
                                int cj = old_r - kh;
                                std::memcpy(tmp_uq.data() + (size_t)nr_i * row_qb, cu_q + (size_t)cj * row_qb, row_qb);
                                std::memcpy(tmp_us.data() + (size_t)nr_i * row_sb, cu_s + (size_t)cj * row_sb, row_sb);
                                std::memcpy(tmp_dq.data() + (size_t)nr_i * row_qb, cd_q + (size_t)cj * row_qb, row_qb);
                                std::memcpy(tmp_ds.data() + (size_t)nr_i * row_sb, cd_s + (size_t)cj * row_sb, row_sb);
                            }
                        }
                        std::memcpy(cg_q, tmp_gq.data(), (size_t)I * row_qb);
                        std::memcpy(cg_s, tmp_gs.data(), (size_t)I * row_sb);
                        std::memcpy(hu_q, tmp_uq.data(), (size_t)kh * row_qb);
                        std::memcpy(hu_s, tmp_us.data(), (size_t)kh * row_sb);
                        std::memcpy(hd_q, tmp_dq.data(), (size_t)kh * row_qb);
                        std::memcpy(hd_s, tmp_ds.data(), (size_t)kh * row_sb);
                        std::memcpy(cu_q, tmp_uq.data() + (size_t)kh * row_qb, (size_t)kc * row_qb);
                        std::memcpy(cu_s, tmp_us.data() + (size_t)kh * row_sb, (size_t)kc * row_sb);
                        std::memcpy(cd_q, tmp_dq.data() + (size_t)kh * row_qb, (size_t)kc * row_qb);
                        std::memcpy(cd_s, tmp_ds.data() + (size_t)kh * row_sb, (size_t)kc * row_sb);

                        cold_hm[li].resize(kc);
                        double hsum = 0.0;
                        for (int j = 0; j < kc; ++j) { float v = hl[perm[kh + j]]; cold_hm[li][j] = v; hsum += v; }
                        float hmean = (float)(hsum / std::max(1, kc)) + 1e-6f;
                        for (int j = 0; j < kc; ++j) cold_hm[li][j] = std::sqrt(cold_hm[li][j] / hmean + 0.05f);
                    }
                });
                double hm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hm0).count();
                printf("[OROCHI HEATMAP] Promoted real Heat-Map top-%d hot neurons/L onto GPU VRAM in %.1f ms (100%% 4-bit S4!)\n",
                       model.layers[0].gpu_hot_experts, hm_ms);
                fflush(stdout);
            }

            // Compute model-agnostic cold neuron weight salience (u_rms * d_rms) from S4 scales (<50 ms!)
            int ng128 = H >> 7;
            pool.run([&](int tid, int nt) {
                for (int li = tid; li < C.num_hidden_layers; li += nt) {
                    const auto& L = model.layers[li];
                    if (!(L.mlp_on_gpu && L.gpu_exp_slab == 2)) continue;
                    int kc = I - L.gpu_hot_experts;
                    cold_prior[li].resize(kc);
                    cold_drms[li].resize(kc);
                    const uint16_t* us = (const uint16_t*)(model.cpu_slab.data() + L.cpu_cold_up.off_s);
                    const uint16_t* ds = (const uint16_t*)(model.cpu_slab.data() + L.cpu_cold_downT.off_s);
                    for (int j = 0; j < kc; ++j) {
                        const uint16_t* ur = us + (size_t)j * s_str;
                        const uint16_t* dr = ds + (size_t)j * s_str;
                        float su = 0.0f, sd = 0.0f;
                        for (int g = 0; g < ng128; ++g) {
                            float fu = fp16_to_f32(ur[g]); su += fu * fu;
                            float fd = fp16_to_f32(dr[g]); sd += fd * fd;
                        }
                        float urms = std::sqrt(su / (float)ng128);
                        float drms = std::sqrt(sd / (float)ng128);
                        cold_drms[li][j]  = drms;
                        cold_prior[li][j] = urms * drms;
                    }
                }
            });
        }

        if (!model.cpu_slab.empty()) {
            madvise(model.cpu_slab.data(), model.cpu_slab.size(), MADV_HUGEPAGE);
        }
        if (model.gpu_slab2.empty()) model.gpu_slab2.resize(256);
        if (model.gpu_slab3.empty()) model.gpu_slab3.resize(256);
        b_slab0 = make_buf(model.gpu_slab0.size(), S, DL);
        upload_chunked(b_slab0, model.gpu_slab0.data(), model.gpu_slab0.size());
        b_slab1 = make_buf(model.gpu_slab1.size(), S, DL);
        upload_chunked(b_slab1, model.gpu_slab1.data(), model.gpu_slab1.size());
        b_slab2 = make_buf(model.gpu_slab2.size(), S, DL);
        upload_chunked(b_slab2, model.gpu_slab2.data(), model.gpu_slab2.size());
        b_slab3 = make_buf(model.gpu_slab3.size(), S, DL);
        upload_chunked(b_slab3, model.gpu_slab3.data(), model.gpu_slab3.size());
        if (!dual_brain_active || gpu_s2_k_auto > 0) {
            model.gpu_slab0.clear();
            model.gpu_slab1.clear();
            model.gpu_slab2.clear();
            model.gpu_slab3.clear();
        }

        b_misc = make_buf(std::max<size_t>(256, model.misc_f32.size() * 4), S, DL);
        b_simhash = make_buf(std::max<size_t>(256, simhash_host.size() * 4), S, DL);
        if (!simhash_host.empty()) {
            upload_chunked(b_simhash, simhash_host.data(), simhash_host.size() * 4);
            std::vector<uint32_t>().swap(simhash_host);
        }
        upload_chunked(b_misc, model.misc_f32.data(), model.misc_f32.size() * 4);
        if (const char* fw = std::getenv("OROCHI_S2_FWHT")) s2_use_fwht = (std::atoi(fw) != 0);
        if (const char* ffw = std::getenv("OROCHI_S2_FULL_FWHT")) s2_use_full_fwht = (std::atoi(ffw) != 0);
        if (!s2_use_fwht) s2_use_full_fwht = false;
        // 3-Tier GPU-First: build Tier-2 GPU 2-bit OLS slab (b_slab_s2) + Tier-3 CPU 2-bit tail!
        if (dual_brain_active && gpu_s2_k_auto > 0) {
            build_gpu_s2_and_tail(S, DL);
        } else {
            for (int s = 0; s < MAX_S2_SLABS; ++s) b_slab_s2[s] = make_buf(256, S, DL);
            b_s2_inv_s = make_buf(256, S, DL);
        }

        KvLayoutPlan kv_plan = plan_multi_slot_kv_layout(
            build_kv_specs(C, max_ctx, kv_vault.active), num_slots, max_ssbo_range, kv_slab_limit, kv_int8);
        kv_layer_base_u32        = std::move(kv_plan.layer_base_u32);
        kv_layer_max_slots       = std::move(kv_plan.layer_max_slots);
        kv_slot_layer_stride_u32 = std::move(kv_plan.slot_layer_stride_u32);
        kv_layer_slab            = std::move(kv_plan.layer_slab);
        num_kv_slabs             = kv_plan.num_slabs;
        uint64_t kv_sz0          = kv_plan.slab_bytes[0];
        uint64_t kv_sz1          = kv_plan.slab_bytes[1];
        uint64_t kv_sz           = kv_sz0 + kv_sz1;
        b_kcache = kv_on_host ? make_host_pinned_buf(kv_sz0, S) : make_buf(kv_sz0, S, DL);
        b_vcache = kv_on_host ? make_host_pinned_buf(kv_sz0, S) : make_buf(kv_sz0, S, DL);
        if (num_kv_slabs > 1 && kv_sz1 > 0) {
            b_kcache_slab1 = kv_on_host ? make_host_pinned_buf(kv_sz1, S) : make_buf(kv_sz1, S, DL);
            b_vcache_slab1 = kv_on_host ? make_host_pinned_buf(kv_sz1, S) : make_buf(kv_sz1, S, DL);
        }
        b_slot_meta = make_buf(sizeof(uint32_t) * 4ULL * (size_t)MAX_BATCH_SLOTS, S, HV);
        std::memset(b_slot_meta.mapped, 0, sizeof(uint32_t) * 4ULL * (size_t)MAX_BATCH_SLOTS);
        if (kv_vault.active) {
            kv_vault.init_layers(C, kv_layer_base_u32, kv_layer_max_slots);
            // Staging buffer sized for full-layer flush_chunk OR single-layer recall_top_k * page_size
            uint64_t flush_u32 = 0;
            uint64_t recall_u32 = 0;
            for (const auto& vl : kv_vault.layers) {
                flush_u32 += (uint64_t)vl.n_kv * (uint64_t)kv_vault.flush_chunk * (uint64_t)vl.s4_stride;
                uint64_t r1 = (uint64_t)vl.n_kv * (uint64_t)(kv_vault.recall_top_k * kv_vault.page_size) * (uint64_t)vl.s4_stride;
                if (r1 > recall_u32) recall_u32 = r1;
            }
            uint64_t stg_sz = std::max<uint64_t>(256ULL, std::max(flush_u32, recall_u32) * 4ULL);
            kv_vault.b_stg_k = make_host_cached_buf(stg_sz, S);
            kv_vault.b_stg_v = make_host_cached_buf(stg_sz, S);
            kv_vault.b_q_rb  = make_host_cached_buf((VkDeviceSize)q_dim * 4ULL, S);
            printf("[OROCHI KV-VAULT] Tiered VRAM Hot Window (%u tok = %.1f MiB VRAM) + %ubit CPU Vault (%u tok/pg) + Exact AVX2 Top-%u Recall (ctx=%d · stride=%u)\n",
                   kv_vault.hot_limit, (double)(kv_sz * 2ULL) / 1048576.0,
                   kv_vault.v_bits, kv_vault.page_size, kv_vault.recall_top_k, max_ctx, kv_vault.recall_stride);
        } else if (num_slots > 1) {
            printf("[OROCHI KV-CACHE] Multi-Slot %s KV: slots=%d x ctx=%d (%d slab%s) -> %.2f GiB (%s)\n",
                   kv_int8 ? "8-bit RadFWHT INT8" : "4-bit S4",
                   num_slots, max_ctx, num_kv_slabs, num_kv_slabs > 1 ? "s" : "",
                   (double)(kv_sz * 2ULL) / 1073741824.0,
                   kv_on_host ? "Zero-Copy Host-Mapped PCIe" : "100% GPU VRAM Resident");
        } else {
            printf("[OROCHI KV-CACHE] %s KV: ctx=%d -> %.2f GiB (%s)\n",
                   kv_int8 ? "8-bit RadFWHT INT8" : "4-bit S4",
                   max_ctx, (double)(kv_sz * 2ULL) / 1073741824.0,
                   kv_on_host ? "Zero-Copy Host-Mapped PCIe · 0.00 GiB VRAM stolen from weights!" : "100% GPU VRAM Resident");
        }
        fflush(stdout);
        uint64_t state_sz = C.has_deltanet ? ((uint64_t)C.n_lin_layers * C.lin_nv * 128ULL * 128ULL * 4ULL) : 256ULL;
        uint64_t conv_sz  = C.has_deltanet ? ((uint64_t)C.n_lin_layers * lin_c * C.lin_conv * 4ULL) : 256ULL;
        b_state      = make_buf(state_sz, S, DL);
        b_conv       = make_buf(conv_sz,  S, DL);
        b_state_snap = make_buf((dual_brain_active && C.has_deltanet) ? state_sz : 256ULL, S, DL);
        b_conv_snap  = make_buf((dual_brain_active && C.has_deltanet) ? conv_sz  : 256ULL, S, DL);

        b_x        = make_buf(H * 4, S, DL);
        b_xn       = make_buf(H * 4, S, DL);
        b_xn_rot   = make_buf(H * 4, S, DL);
        b_q        = make_buf(q_proj_out * 4, S, DL);
        b_k        = make_buf(kv_dim * 4, S, DL);
        b_v        = make_buf(kv_dim * 4, S, DL);
        b_qrot     = make_buf(q_dim * 4, S, DL);
        b_qkv      = make_buf(lin_c * 4, S, DL);
        b_qkv_act  = make_buf(lin_c * 4, S, DL);
        b_z        = make_buf(lin_vdim * 4, S, DL);
        b_aout     = make_buf(aout_dim * 4, S, DL);
        b_qx_xn    = make_buf(std::max<size_t>(256ULL, (size_t)(std::max(128, H) >> 6) * 80ULL), S, DL);
        b_qx_aout  = make_buf(std::max<size_t>(256ULL, (size_t)(std::max(128, aout_dim) >> 6) * 80ULL), S, DL);
        attn_split_cap_slots = std::max<uint32_t>(MAX_ATTN_SPLITS, (uint32_t)num_slots * MAX_BATCH_ATTN_SPLITS);
        b_attn_split = make_buf(std::max<size_t>(256, (size_t)C.num_attention_heads * (size_t)attn_split_cap_slots * ((size_t)C.max_head_dim() + 2ULL) * 4ULL), S, DL);
        b_step_dyn = make_buf(64, S, HV);
        std::memset(b_step_dyn.mapped, 0, 64);
        b_sub      = make_buf(H * 4, S, DL);
        b_gate     = make_buf(I * 4, S, DL);
        b_up       = make_buf(I * 4, S, DL);
        b_h        = make_buf(I * 4, S, DL);
        size_t io_floats = std::max<size_t>((size_t)H * (size_t)(MAX_PREFILL_B + 4), (size_t)H + (size_t)std::max(I, C.num_experts) + 64);
        b_io       = make_buf(io_floats * 4, S, HV);
        // Dedicated small HOST_CACHED readback buffer for 300x faster GPU->CPU readback (no WC stalls!)
        VkMemoryPropertyFlags HC = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        b_rb       = make_buf((io_floats + (size_t)I) * 4, S, HC);

        int moe_tk = std::max(1, C.num_experts_per_tok);
        int moe_mi = std::max(1, C.moe_intermediate_size);
        b_egate = make_buf(C.is_moe ? ((size_t)moe_tk * moe_mi * 4) : 256ULL, S, DL);
        b_eup   = make_buf(C.is_moe ? ((size_t)moe_tk * moe_mi * 4) : 256ULL, S, DL);
        b_eh    = make_buf(C.is_moe ? ((size_t)moe_tk * moe_mi * 4) : 256ULL, S, DL);
        b_eout  = make_buf(C.is_moe ? ((size_t)moe_tk * H * 4)      : 256ULL, S, DL);

        // Full 4-bit S4 pipelines across all 4 GPU slabs (0..3 -> up to 15.04 GiB VRAM!)
        VkBuf slabs4[4] = {b_slab0, b_slab1, b_slab2, b_slab3};
        for (int s = 0; s < 4; ++s) {
            p_sl_q[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {slabs4[s], slabs4[s], b_xn, b_q}, 32);
            p_sl_k[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {slabs4[s], slabs4[s], b_xn, b_k}, 32);
            p_sl_v[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {slabs4[s], slabs4[s], b_xn, b_v}, 32);
            p_sl_o[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {slabs4[s], slabs4[s], b_aout, b_sub}, 32);
            p_sl_g[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {slabs4[s], slabs4[s], b_xn, b_gate}, 32);
            p_sl_u[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {slabs4[s], slabs4[s], b_xn, b_up}, 32);
            p_sl_gu[s]  = make_pipe_mem(gemv_s4_swiglu_spv, gemv_s4_swiglu_spv_len, {slabs4[s], slabs4[s], b_xn, b_h}, 32);
            p_sl_d[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {slabs4[s], slabs4[s], b_h, b_sub}, 32);
            p_sl_dt[s]  = make_pipe_mem(gemv_s4_trans_off_spv, gemv_s4_trans_off_spv_len, {slabs4[s], slabs4[s], b_h, b_sub}, 24);
            p_sl_qkv[s] = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {slabs4[s], slabs4[s], b_xn, b_qkv}, 32);
            p_sl_z[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {slabs4[s], slabs4[s], b_xn, b_z}, 32);
        }
        p_s0_q = p_sl_q[0]; p_s0_k = p_sl_k[0]; p_s0_v = p_sl_v[0]; p_s0_o = p_sl_o[0];
        p_s0_g = p_sl_g[0]; p_s0_u = p_sl_u[0]; p_s0_d = p_sl_d[0]; p_s0_dt = p_sl_dt[0];
        p_s0_qkv = p_sl_qkv[0]; p_s0_z = p_sl_z[0];
        p_s1_q = p_sl_q[1]; p_s1_k = p_sl_k[1]; p_s1_v = p_sl_v[1]; p_s1_o = p_sl_o[1];
        p_s1_g = p_sl_g[1]; p_s1_u = p_sl_u[1]; p_s1_d = p_sl_d[1]; p_s1_dt = p_sl_dt[1];
        p_s1_qkv = p_sl_qkv[1]; p_s1_z = p_sl_z[1];

        p_rmsnorm            = make_pipe_mem(rmsnorm_spv, rmsnorm_spv_len, {b_x, b_misc, b_xn}, 16);
        p_rmsnorm_sub        = make_pipe_mem(rmsnorm_spv, rmsnorm_spv_len, {b_sub, b_misc, b_xn}, 16);
        p_add_rmsnorm        = make_pipe_mem(add_rmsnorm_q8_spv, add_rmsnorm_q8_spv_len, {b_x, b_sub, b_misc, b_xn, b_qx_xn}, 16);
        p_post_norm_add_norm = make_pipe_mem(post_norm_add_norm_q8_spv, post_norm_add_norm_q8_spv_len, {b_x, b_sub, b_io, b_misc, b_xn, b_qx_xn}, 32);
        p_attn        = make_pipe_mem(attn_gqa_step_q8_spv, attn_gqa_step_q8_spv_len, {b_q, b_k, b_v, b_misc, b_qrot, b_kcache, b_vcache, b_aout, b_attn_split, b_step_dyn, b_qx_aout}, 92);
        if (num_kv_slabs > 1 && b_kcache_slab1.buf != VK_NULL_HANDLE) {
            p_attn_slab1 = make_pipe_mem(attn_gqa_step_q8_spv, attn_gqa_step_q8_spv_len, {b_q, b_k, b_v, b_misc, b_qrot, b_kcache_slab1, b_vcache_slab1, b_aout, b_attn_split, b_step_dyn, b_qx_aout}, 92);
        }
        p_conv1d      = make_pipe_mem(conv1d_silu_spv, conv1d_silu_spv_len, {b_qkv, b_misc, b_conv, b_qkv_act}, 12);
        p_deltanet    = make_pipe_mem(deltanet_off_spv, deltanet_off_spv_len, {b_state, b_qkv_act, b_z, b_xn, b_misc, b_aout}, 44);
        p_swiglu      = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_gate, b_up, b_h}, 16);
        p_add_sub     = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_sub, b_sub, b_x}, 16);
        p_add_xn      = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_xn, b_xn, b_x}, 16);
        p_add_io      = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_io, b_io, b_x}, 16);
        p_add_io_sub  = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_io, b_io, b_sub}, 16);
        p_scale_x     = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_x, b_x, b_x}, 16);
        p_simhash     = make_pipe_mem(simhash_1b_gate_spv, simhash_1b_gate_spv_len, {b_simhash, b_xn, b_gate}, 16);

        bool all_mlps_gpu = (!dual_brain_active && !C.is_moe && !C.has_deltanet && !gpu_s2_active);
        if (all_mlps_gpu) {
            for (int li = 0; li < C.num_hidden_layers; ++li)
                if (!model.layers[li].mlp_on_gpu || model.layers[li].gpu_exp_slab != 0) { all_mlps_gpu = false; break; }
        }
        all_gpu_batch_active = all_mlps_gpu;
        all_s2_zero_tail = (gpu_s2_active && !C.is_moe && !C.has_deltanet);
        for (int li = 0; li < C.num_hidden_layers && all_s2_zero_tail; ++li) {
            int kt = I - model.layers[li].gpu_hot_experts - (li < (int)gpu_s2_k.size() ? gpu_s2_k[li] : 0);
            if (!model.layers[li].mlp_on_gpu || model.layers[li].gpu_exp_slab != 3 || kt > 0) all_s2_zero_tail = false;
        }
        int s2_batch_cap = (total_vram_bytes >= (10ULL << 30)) ? 128 : 64;
        batch_cap_b = all_gpu_batch_active ? MAX_PREFILL_B : (all_s2_zero_tail ? s2_batch_cap : MAX_SPEC_B);
        if (num_slots > 1 && batch_cap_b < num_slots) batch_cap_b = num_slots;
        cpu_batch_cap = std::max(MAX_SPEC_B, num_slots);
        lm_batch_cap  = std::max(8, num_slots);
        b_xn_rot_b = make_buf((size_t)batch_cap_b * H * 4, S, DL);
        if (dual_brain_active || all_gpu_batch_active || C.is_moe || num_slots > 1) {
            max_hot_kh = (all_gpu_batch_active || C.is_moe) ? std::max(I, std::max(C.shared_expert_intermediate_size, C.moe_intermediate_size)) : 0;
            for (int li = 0; li < C.num_hidden_layers; ++li)
                if (model.layers[li].gpu_hot_experts > max_hot_kh) max_hot_kh = model.layers[li].gpu_hot_experts;
            max_hot_kh = std::max(128, max_hot_kh);
            size_t bcap = (size_t)batch_cap_b;
            b_x_b    = make_buf(bcap * H * 4, S, DL);
            b_xn_b   = make_buf(bcap * H * 4, S, DL);
            b_q_b    = make_buf(bcap * q_proj_out * 4, S, DL);
            b_k_b    = make_buf(bcap * kv_dim * 4, S, DL);
            b_v_b    = make_buf(bcap * kv_dim * 4, S, DL);
            b_qrot_b = make_buf(bcap * q_dim * 4, S, DL);
            b_qkv_b  = make_buf(bcap * lin_c * 4, S, DL);
            b_qkv_act_b = make_buf(bcap * lin_c * 4, S, DL);
            b_z_b    = make_buf(bcap * lin_vdim * 4, S, DL);
            b_aout_b = make_buf(bcap * aout_dim * 4, S, DL);
            b_sub_b  = make_buf(bcap * H * 4, S, DL);
            b_gate_b = make_buf(bcap * max_hot_kh * 4, S, DL);
            b_up_b   = make_buf(bcap * max_hot_kh * 4, S, DL);
            b_h_b    = make_buf(bcap * max_hot_kh * 4, S, DL);

            const unsigned char* sp_spv = has_dp4a ? gemm_s4_spec8_spv    : gemm_s4_batch_spv;
            unsigned int         sp_len = has_dp4a ? gemm_s4_spec8_spv_len : gemm_s4_batch_spv_len;
            const unsigned char* tl_spv = has_coopmat ? gemm_s4_coopmat_spv : (has_dp4a ? gemm_s4_dp4a_spv : gemm_s4_tiled_spv);
            unsigned int         tl_len = has_coopmat ? gemm_s4_coopmat_spv_len : (has_dp4a ? gemm_s4_dp4a_spv_len : gemm_s4_tiled_spv_len);
            for (int s = 0; s < 4; ++s) {
                p_bl_q[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {slabs4[s], slabs4[s], b_xn_b,   b_q_b},    32);
                p_bl_k[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {slabs4[s], slabs4[s], b_xn_b,   b_k_b},    32);
                p_bl_v[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {slabs4[s], slabs4[s], b_xn_b,   b_v_b},    32);
                p_bl_o[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {slabs4[s], slabs4[s], b_aout_b, b_sub_b},  32);
                p_bl_g[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {slabs4[s], slabs4[s], b_xn_b,   b_gate_b}, 32);
                p_bl_u[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {slabs4[s], slabs4[s], b_xn_b,   b_up_b},   32);
                p_bl_d[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {slabs4[s], slabs4[s], b_h_b,    b_sub_b},  32);
                p_bl_qkv[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {slabs4[s], slabs4[s], b_xn_b,   b_qkv_b},  32);
                p_bl_z[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {slabs4[s], slabs4[s], b_xn_b,   b_z_b},    32);

                p_sp_q[s]   = make_pipe_mem(sp_spv, sp_len, {slabs4[s], slabs4[s], b_xn_b,   b_q_b},    32);
                p_sp_k[s]   = make_pipe_mem(sp_spv, sp_len, {slabs4[s], slabs4[s], b_xn_b,   b_k_b},    32);
                p_sp_v[s]   = make_pipe_mem(sp_spv, sp_len, {slabs4[s], slabs4[s], b_xn_b,   b_v_b},    32);
                p_sp_o[s]   = make_pipe_mem(sp_spv, sp_len, {slabs4[s], slabs4[s], b_aout_b, b_sub_b},  32);
                p_sp_g[s]   = make_pipe_mem(sp_spv, sp_len, {slabs4[s], slabs4[s], b_xn_b,   b_gate_b}, 32);
                p_sp_u[s]   = make_pipe_mem(sp_spv, sp_len, {slabs4[s], slabs4[s], b_xn_b,   b_up_b},   32);
                p_sp_d[s]   = make_pipe_mem(sp_spv, sp_len, {slabs4[s], slabs4[s], b_h_b,    b_sub_b},  32);
                p_sp_qkv[s] = make_pipe_mem(sp_spv, sp_len, {slabs4[s], slabs4[s], b_xn_b,   b_qkv_b},  32);
                p_sp_z[s]   = make_pipe_mem(sp_spv, sp_len, {slabs4[s], slabs4[s], b_xn_b,   b_z_b},    32);

                p_tl_q[s]   = make_pipe_mem(tl_spv, tl_len, {slabs4[s], slabs4[s], b_xn_b,   b_q_b},    32);
                p_tl_k[s]   = make_pipe_mem(tl_spv, tl_len, {slabs4[s], slabs4[s], b_xn_b,   b_k_b},    32);
                p_tl_v[s]   = make_pipe_mem(tl_spv, tl_len, {slabs4[s], slabs4[s], b_xn_b,   b_v_b},    32);
                p_tl_o[s]   = make_pipe_mem(tl_spv, tl_len, {slabs4[s], slabs4[s], b_aout_b, b_sub_b},  32);
                p_tl_g[s]   = make_pipe_mem(tl_spv, tl_len, {slabs4[s], slabs4[s], b_xn_b,   b_gate_b}, 32);
                p_tl_u[s]   = make_pipe_mem(tl_spv, tl_len, {slabs4[s], slabs4[s], b_xn_b,   b_up_b},   32);
                p_tl_d[s]   = make_pipe_mem(tl_spv, tl_len, {slabs4[s], slabs4[s], b_h_b,    b_sub_b},  32);
                p_tl_qkv[s] = make_pipe_mem(tl_spv, tl_len, {slabs4[s], slabs4[s], b_xn_b,   b_qkv_b},  32);
                p_tl_z[s]   = make_pipe_mem(tl_spv, tl_len, {slabs4[s], slabs4[s], b_xn_b,   b_z_b},    32);
            }
            p_b0_q = p_bl_q[0]; p_b0_k = p_bl_k[0]; p_b0_v = p_bl_v[0]; p_b0_o = p_bl_o[0];
            p_b0_g = p_bl_g[0]; p_b0_u = p_bl_u[0]; p_b0_d = p_bl_d[0]; p_b0_qkv = p_bl_qkv[0]; p_b0_z = p_bl_z[0];
            p_b1_q = p_bl_q[1]; p_b1_k = p_bl_k[1]; p_b1_v = p_bl_v[1]; p_b1_o = p_bl_o[1];
            p_b1_g = p_bl_g[1]; p_b1_u = p_bl_u[1]; p_b1_d = p_bl_d[1]; p_b1_qkv = p_bl_qkv[1]; p_b1_z = p_bl_z[1];

            p_swiglu_b      = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_gate_b, b_up_b, b_h_b}, 16);
            p_add_sub_b     = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_sub_b, b_sub_b, b_x_b}, 16);
            p_add_xn_b      = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_xn_b, b_xn_b, b_x_b}, 16);
            p_rmsnorm_b     = make_pipe_mem(rmsnorm_spv, rmsnorm_spv_len, {b_x_b, b_misc, b_xn_b}, 16);
            p_rmsnorm_sub_b = make_pipe_mem(rmsnorm_spv, rmsnorm_spv_len, {b_sub_b, b_misc, b_xn_b}, 16);
            p_scale_xb      = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_x_b, b_x_b, b_x_b}, 16);
            p_conv1d_b      = make_pipe_mem(conv1d_batch_spv, conv1d_batch_spv_len, {b_qkv_b, b_misc, b_conv, b_qkv_act_b}, 16);
            p_deltanet_b    = make_pipe_mem(deltanet_batch_spv, deltanet_batch_spv_len, {b_state, b_qkv_act_b, b_z_b, b_xn_b, b_misc, b_aout_b}, 56);
            p_attn_prefill  = make_pipe_mem(attn_gqa_prefill_spv, attn_gqa_prefill_spv_len, {b_q_b, b_k_b, b_v_b, b_misc, b_qrot_b, b_kcache, b_vcache, b_aout_b}, 92);
            p_attn_slots[0] = make_pipe_mem(attn_gqa_batch_slots_spv, attn_gqa_batch_slots_spv_len, {b_q_b, b_k_b, b_v_b, b_misc, b_qrot_b, b_kcache, b_vcache, b_aout_b, b_attn_split, b_slot_meta}, 92);
            if (num_kv_slabs > 1 && b_kcache_slab1.buf != VK_NULL_HANDLE) {
                p_attn_prefill_slab1 = make_pipe_mem(attn_gqa_prefill_spv, attn_gqa_prefill_spv_len, {b_q_b, b_k_b, b_v_b, b_misc, b_qrot_b, b_kcache_slab1, b_vcache_slab1, b_aout_b}, 92);
                p_attn_slots[1]      = make_pipe_mem(attn_gqa_batch_slots_spv, attn_gqa_batch_slots_spv_len, {b_q_b, b_k_b, b_v_b, b_misc, b_qrot_b, b_kcache_slab1, b_vcache_slab1, b_aout_b, b_attn_split, b_slot_meta}, 92);
            }
            if (gpu_s2_active) {
                bool has_q8_spv = (gemv_s2_q8_dp4a_spv_len != gemv_s2_off_spv_len);
                use_q8_dp4a = has_dp4a && has_q8_spv && !s2_use_full_fwht && (H % 128 == 0) && !std::getenv("OROCHI_NO_Q8_DP4A");
                if (use_q8_dp4a) {
                    if (b_qx_xn.buf == VK_NULL_HANDLE) b_qx_xn = make_buf(std::max<size_t>(256ULL, (size_t)(H >> 6) * 80ULL), S, DL);
                    b_qx_h    = make_buf(std::max<size_t>(256ULL, (size_t)(I >> 6) * 80ULL), S, DL);
                    if (b_qx_aout.buf == VK_NULL_HANDLE) b_qx_aout = make_buf(std::max<size_t>(256ULL, (size_t)(std::max(128, aout_dim) >> 6) * 80ULL), S, DL);
                    p_fwht128_q8_xn   = make_pipe_mem(fwht128_q8_fast_spv, fwht128_q8_fast_spv_len, {b_xn,   b_qx_xn,   b_s2_inv_s}, 16);
                    p_fwht128_q8_h    = make_pipe_mem(fwht128_q8_fast_spv, fwht128_q8_fast_spv_len, {b_h,    b_qx_h,    b_s2_inv_s}, 16);
                    p_fwht128_q8_g2h  = make_pipe_mem(fwht128_q8_fast_spv, fwht128_q8_fast_spv_len, {b_gate, b_qx_h,    b_s2_inv_s}, 16);
                    p_fwht128_q8_aout = make_pipe_mem(fwht128_q8_fast_spv, fwht128_q8_fast_spv_len, {b_aout, b_qx_aout, b_s2_inv_s}, 16);
                }
                VkBuf& s2_xn   = use_q8_dp4a ? b_qx_xn : (s2_use_fwht ? b_xn_rot : b_xn);
                VkBuf& s2_h_in = use_q8_dp4a ? b_qx_h  : b_h;
                VkBuf& s2_xn_b = s2_use_fwht ? b_xn_rot_b : b_xn_b;
                const unsigned char* s2_spv    = use_q8_dp4a ? gemv_s2_q8_dp4a_spv            : (has_dp4a ? gemv_s2_dp4a_spv            : gemv_s2_off_spv);
                unsigned int         s2_len    = use_q8_dp4a ? gemv_s2_q8_dp4a_spv_len        : (has_dp4a ? gemv_s2_dp4a_spv_len        : gemv_s2_off_spv_len);
                const unsigned char* s2b_spv   = has_dp4a ? gemv_s2_dp4a_spv                  : gemv_s2_off_spv;
                unsigned int         s2b_len   = has_dp4a ? gemv_s2_dp4a_spv_len              : gemv_s2_off_spv_len;
                const unsigned char* s2gu_spv  = use_q8_dp4a ? gemv_s2_swiglu_q8_dp4a_spv     : (has_dp4a ? gemv_s2_swiglu_dp4a_spv     : gemv_s2_swiglu_spv);
                unsigned int         s2gu_len  = use_q8_dp4a ? gemv_s2_swiglu_q8_dp4a_spv_len : (has_dp4a ? gemv_s2_swiglu_dp4a_spv_len : gemv_s2_swiglu_spv_len);
                const unsigned char* s3_spv    = use_q8_dp4a ? gemv_s3_q8_dp4a_fast_spv       : (has_dp4a ? gemv_s3_dp4a_spv            : gemv_s3_off_spv);
                unsigned int         s3_len    = use_q8_dp4a ? gemv_s3_q8_dp4a_fast_spv_len   : (has_dp4a ? gemv_s3_dp4a_spv_len        : gemv_s3_off_spv_len);
                const unsigned char* s3b_spv   = has_dp4a ? gemv_s3_dp4a_spv                  : gemv_s3_off_spv;
                unsigned int         s3b_len   = has_dp4a ? gemv_s3_dp4a_spv_len              : gemv_s3_off_spv_len;
                const unsigned char* g_spv     = gpu_s2_use_s3_g ? s3_spv  : s2_spv;
                unsigned int         g_len     = gpu_s2_use_s3_g ? s3_len  : s2_len;
                const unsigned char* u_spv     = gpu_s2_use_s3_u ? s3_spv  : s2_spv;
                unsigned int         u_len     = gpu_s2_use_s3_u ? s3_len  : s2_len;
                const unsigned char* d_spv     = gpu_s2_use_s3_d ? s3_spv  : s2_spv;
                unsigned int         d_len     = gpu_s2_use_s3_d ? s3_len  : s2_len;
                const unsigned char* gb_spv    = gpu_s2_use_s3_g ? s3b_spv : s2b_spv;
                unsigned int         gb_len    = gpu_s2_use_s3_g ? s3b_len : s2b_len;
                const unsigned char* ub_spv    = gpu_s2_use_s3_u ? s3b_spv : s2b_spv;
                unsigned int         ub_len    = gpu_s2_use_s3_u ? s3b_len : s2b_len;
                const unsigned char* db_spv    = gpu_s2_use_s3_d ? s3b_spv : s2b_spv;
                unsigned int         db_len    = gpu_s2_use_s3_d ? s3b_len : s2b_len;
                bool has_s3_gu_spv = (gemv_s3_swiglu_q8_dp4a_fast_spv_len != gemv_s3_off_spv_len);
                for (int s = 0; s < MAX_S2_SLABS; ++s) {
                    p_s2_g[s]  = make_pipe_mem(g_spv,    g_len,    {b_slab_s2[s], b_slab_s2[s], s2_xn,   b_gate},  32);
                    p_s2_u[s]  = make_pipe_mem(u_spv,    u_len,    {b_slab_s2[s], b_slab_s2[s], s2_xn,   b_up},    32);
                    if (!gpu_s2_use_s3_gu)
                        p_s2_gu[s] = make_pipe_mem(s2gu_spv, s2gu_len, {b_slab_s2[s], b_slab_s2[s], s2_xn, b_gate}, 32);
                    else if (gpu_s2_use_s3_g && gpu_s2_use_s3_u && use_q8_dp4a && has_s3_gu_spv)
                        p_s2_gu[s] = make_pipe_mem(gemv_s3_swiglu_q8_dp4a_fast_spv, gemv_s3_swiglu_q8_dp4a_fast_spv_len, {b_slab_s2[s], b_slab_s2[s], s2_xn, b_gate}, 32);
                    p_s2_d[s]   = make_pipe_mem(d_spv,    d_len,    {b_slab_s2[s], b_slab_s2[s], s2_h_in, b_sub},   32);
                    p_s2_d_x[s] = make_pipe_mem(d_spv,    d_len,    {b_slab_s2[s], b_slab_s2[s], s2_h_in, b_x},     32);
                    p_s2_gb[s] = make_pipe_mem(gb_spv,   gb_len,   {b_slab_s2[s], b_slab_s2[s], s2_xn_b, b_gate},  32);
                    p_s2_ub[s] = make_pipe_mem(ub_spv,   ub_len,   {b_slab_s2[s], b_slab_s2[s], s2_xn_b, b_up},    32);
                    p_s2_db[s] = make_pipe_mem(db_spv,   db_len,   {b_slab_s2[s], b_slab_s2[s], b_h,     b_sub_b}, 32);
                }
                p_fwht128_xn  = make_pipe_mem(fwht128_vec_spv, fwht128_vec_spv_len, {b_xn,   b_xn_rot,   b_s2_inv_s}, 16);
                p_fwht128_xnb = make_pipe_mem(fwht128_vec_spv, fwht128_vec_spv_len, {b_xn_b, b_xn_rot_b, b_s2_inv_s}, 16);
                p_fwht128_h   = make_pipe_mem(fwht128_vec_spv, fwht128_vec_spv_len, {b_h,    b_h,        b_s2_inv_s}, 16);
                p_fwht128_g2h = make_pipe_mem(fwht128_vec_spv, fwht128_vec_spv_len, {b_gate, b_h,        b_s2_inv_s}, 16);
                p_swiglu_fwht128 = make_pipe_mem(swiglu_fwht128_spv, swiglu_fwht128_spv_len, {b_gate, b_up, b_h}, 16);
                int max_s2_kh = 128;
                for (int li = 0; li < C.num_hidden_layers; ++li)
                    if (li < (int)gpu_s2_k.size() && gpu_s2_k[li] > max_s2_kh) max_s2_kh = gpu_s2_k[li];
                b_s2_gate_b     = make_buf((size_t)batch_cap_b * max_s2_kh * 4, S, DL);
                b_s2_up_b       = make_buf((size_t)batch_cap_b * max_s2_kh * 4, S, DL);
                b_s2_h_b        = make_buf((size_t)batch_cap_b * max_s2_kh * 4, S, DL);
                bool use_s3_cm  = has_coopmat && ((const void*)gemm_s3_coopmat_spv != (const void*)gemm_s3_batch_spv);
                const unsigned char* s3_gemm_spv = use_s3_cm ? gemm_s3_coopmat_spv     : gemm_s3_batch_spv;
                unsigned int         s3_gemm_len = use_s3_cm ? gemm_s3_coopmat_spv_len : gemm_s3_batch_spv_len;
                const unsigned char* ggemm_spv = gpu_s2_use_s3_g ? s3_gemm_spv : gemm_s2_batch_spv;
                unsigned int         ggemm_len = gpu_s2_use_s3_g ? s3_gemm_len : gemm_s2_batch_spv_len;
                const unsigned char* ugemm_spv = gpu_s2_use_s3_u ? s3_gemm_spv : gemm_s2_batch_spv;
                unsigned int         ugemm_len = gpu_s2_use_s3_u ? s3_gemm_len : gemm_s2_batch_spv_len;
                const unsigned char* dgemm_spv = gpu_s2_use_s3_d ? s3_gemm_spv : gemm_s2_batch_spv;
                unsigned int         dgemm_len = gpu_s2_use_s3_d ? s3_gemm_len : gemm_s2_batch_spv_len;
                for (int s = 0; s < MAX_S2_SLABS; ++s) {
                    p_s2_g_gemm[s] = make_pipe_mem(ggemm_spv, ggemm_len, {b_slab_s2[s], b_slab_s2[s], s2_xn_b,     b_s2_gate_b}, 36);
                    p_s2_u_gemm[s] = make_pipe_mem(ugemm_spv, ugemm_len, {b_slab_s2[s], b_slab_s2[s], s2_xn_b,     b_s2_up_b},   36);
                    p_s2_d_gemm[s] = make_pipe_mem(dgemm_spv, dgemm_len, {b_slab_s2[s], b_slab_s2[s], b_s2_h_b,    b_sub_b},     36);
                }
                p_swiglu_s2_b   = make_pipe_mem(vec_ops_spv,       vec_ops_spv_len,       {b_s2_gate_b, b_s2_up_b, b_s2_h_b},               16);
                p_fwht128_s2_hb = make_pipe_mem(fwht128_vec_spv,   fwht128_vec_spv_len,   {b_s2_h_b,    b_s2_h_b,  b_s2_inv_s},             16);
                if (attn_qo_s3) {
                    b_aout_rot   = make_buf((size_t)aout_dim * 4ULL, S, DL);
                    b_aout_rot_b = make_buf((size_t)batch_cap_b * (size_t)aout_dim * 4ULL, S, DL);
                    VkBuf& q_in = use_q8_dp4a ? b_qx_xn   : b_xn_rot;
                    VkBuf& o_in = use_q8_dp4a ? b_qx_aout : b_aout_rot;
                    p_s3_q      = make_pipe_mem(s3_spv,      s3_len,      {b_slab_attn_s3, b_slab_attn_s3, q_in,         b_q},     32);
                    p_s3_o      = make_pipe_mem(s3_spv,      s3_len,      {b_slab_attn_s3, b_slab_attn_s3, o_in,         b_sub},   32);
                    p_s3_qb     = make_pipe_mem(s3b_spv,     s3b_len,     {b_slab_attn_s3, b_slab_attn_s3, b_xn_rot_b,   b_q_b},   32);
                    p_s3_ob     = make_pipe_mem(s3b_spv,     s3b_len,     {b_slab_attn_s3, b_slab_attn_s3, b_aout_rot_b, b_sub_b}, 32);
                    p_s3_q_gemm = make_pipe_mem(s3_gemm_spv, s3_gemm_len, {b_slab_attn_s3, b_slab_attn_s3, b_xn_rot_b,   b_q_b},   36);
                    p_s3_o_gemm = make_pipe_mem(s3_gemm_spv, s3_gemm_len, {b_slab_attn_s3, b_slab_attn_s3, b_aout_rot_b, b_sub_b}, 36);
                    p_fwht128_aout  = make_pipe_mem(fwht128_vec_spv, fwht128_vec_spv_len, {b_aout,   b_aout_rot,   b_s2_inv_s}, 16);
                    p_fwht128_aoutb = make_pipe_mem(fwht128_vec_spv, fwht128_vec_spv_len, {b_aout_b, b_aout_rot_b, b_s2_inv_s}, 16);
                }
            }

            // Zero-Copy PCIe Gen4/5 Host-Pinned 4-bit S4 Cold Verifier (0.00 GiB extra weight VRAM!)
            if (const char* pf = std::getenv("OROCHI_PCIE_COLD_FRAC")) pcie_cold_frac = std::max(0.0f, std::min(1.0f, (float)std::atof(pf)));
            if (dual_brain_active && !C.is_moe && !gpu_s2_active && pcie_cold_frac > 0.01f && !model.cpu_slab.empty() && (H % 128 == 0)) {
                auto t_pc0 = std::chrono::steady_clock::now();
                VkPhysicalDeviceProperties dev_pr{};
                vkGetPhysicalDeviceProperties(phys, &dev_pr);
                uint64_t lim_rng = (uint64_t)dev_pr.limits.maxStorageBufferRange;
                uint64_t MAX_PSLAB = std::min<uint64_t>((3584ULL << 20), (lim_rng > (128ULL << 20)) ? (lim_rng - (64ULL << 20)) : (1024ULL << 20));
                pcie_wgate.assign(C.num_hidden_layers, S4Matrix{});
                pcie_wup.assign(C.num_hidden_layers, S4Matrix{});
                pcie_wdown.assign(C.num_hidden_layers, S4Matrix{});
                pcie_kc.assign(C.num_hidden_layers, 0);
                uint64_t pcur[MAX_PCIE_SLABS] = {0, 0, 0, 0};
                int cur_sid = 0;
                max_pcie_kc = 0;
                uint64_t tot_pcie_bytes = 0;
                auto alloc_pcie = [&](int M, int K, S4Matrix& dst) -> bool {
                    dst.M = M; dst.K = K; dst.fmt = FMT_S4;
                    uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
                    uint64_t sb = s4_scale_bytes(M, K);
                    uint64_t tot = qb + sb;
                    if (pcur[cur_sid] + tot > MAX_PSLAB) {
                        cur_sid++;
                        if (cur_sid >= MAX_PCIE_SLABS) return false;
                    }
                    dst.slab_id = cur_sid; dst.off_q = pcur[cur_sid]; dst.off_s = pcur[cur_sid] + qb;
                    pcur[cur_sid] += tot;
                    tot_pcie_bytes += tot;
                    return true;
                };
                for (int li = 0; li < C.num_hidden_layers; ++li) {
                    int lkc = I - model.layers[li].gpu_hot_experts;
                    int kp = ((int)std::lrintf((float)lkc * pcie_cold_frac) / 128) * 128;
                    kp = std::max(0, std::min((lkc / 128) * 128, kp));
                    if (kp <= 0) continue;
                    S4Matrix mg{}, mu{}, md{};
                    int save_sid = cur_sid; uint64_t save_cur[MAX_PCIE_SLABS];
                    std::memcpy(save_cur, pcur, sizeof(pcur));
                    uint64_t save_tot = tot_pcie_bytes;
                    if (alloc_pcie(kp, H, mg) && alloc_pcie(kp, H, mu) && alloc_pcie(H, kp, md)) {
                        pcie_wgate[li] = mg; pcie_wup[li] = mu; pcie_wdown[li] = md;
                        pcie_kc[li] = kp;
                        if (kp > max_pcie_kc) max_pcie_kc = kp;
                    } else {
                        cur_sid = save_sid; std::memcpy(pcur, save_cur, sizeof(pcur)); tot_pcie_bytes = save_tot;
                        break;
                    }
                }
                num_pcie_slabs = 0;
                for (int s = 0; s < MAX_PCIE_SLABS; ++s) {
                    if (pcur[s] > 0) {
                        b_pcie_slabs[s] = make_host_pinned_buf(pcur[s], S);
                        num_pcie_slabs = s + 1;
                    }
                }
                if (num_pcie_slabs > 0 && max_pcie_kc > 0) {
                    const size_t row_qb = (size_t)(H / 2);
                    const size_t row_sb = (size_t)s4_row_s16_stride(H) * 2ULL;
                    const int nb128 = H >> 7;
                    pool.run([&](int tid, int nt) {
                        static constexpr int SH[8] = {0, 16, 4, 20, 8, 24, 12, 28};
                        std::vector<float> dtile;
                        for (int li = tid; li < C.num_hidden_layers; li += nt) {
                            int kp = pcie_kc[li];
                            if (kp <= 0) continue;
                            const uint8_t* cbase = model.cpu_slab.data() + dual_cold_layer_off[li];
                            uint8_t* g_base_dst = (uint8_t*)b_pcie_slabs[pcie_wgate[li].slab_id].mapped;
                            uint8_t* u_base_dst = (uint8_t*)b_pcie_slabs[pcie_wup[li].slab_id].mapped;
                            uint8_t* d_base_dst = (uint8_t*)b_pcie_slabs[pcie_wdown[li].slab_id].mapped;
                            uint8_t* gq = g_base_dst + pcie_wgate[li].off_q;
                            uint8_t* gs = g_base_dst + pcie_wgate[li].off_s;
                            uint8_t* uq = u_base_dst + pcie_wup[li].off_q;
                            uint8_t* us = u_base_dst + pcie_wup[li].off_s;
                            uint32_t* dq32 = (uint32_t*)(d_base_dst + pcie_wdown[li].off_q);
                            uint16_t* ds16 = (uint16_t*)(d_base_dst + pcie_wdown[li].off_s);
                            for (int j = 0; j < kp; ++j) {
                                const uint8_t* np = cbase + (size_t)j * cold_neuron_stride;
                                std::memcpy(gq + (size_t)j * row_qb, np,               row_qb);
                                std::memcpy(gs + (size_t)j * row_sb, np + cold_off_gs, row_sb);
                                std::memcpy(uq + (size_t)j * row_qb, np + cold_off_uq, row_qb);
                                std::memcpy(us + (size_t)j * row_sb, np + cold_off_us, row_sb);
                            }
                            dtile.resize((size_t)128 * kp);
                            size_t d_sstr = s4_row_s16_stride(kp);
                            int d_ng128 = kp >> 7;
                            for (int b = 0; b < nb128; ++b) {
                                for (int j = 0; j < kp; ++j) {
                                    const uint8_t* np = cbase + (size_t)j * cold_neuron_stride;
                                    const uint32_t* srq = (const uint32_t*)(np + cold_off_dq);
                                    const uint16_t* srs = (const uint16_t*)(np + cold_off_ds);
                                    float sc = fp16_to_f32(srs[b]);
                                    const uint32_t* bq = srq + (size_t)b * 16ULL;
                                    for (int u = 0; u < 16; ++u) {
                                        uint32_t w = bq[u];
                                        for (int k = 0; k < 8; ++k)
                                            dtile[(size_t)(u * 8 + k) * kp + j] = (float)((int)((w >> SH[k]) & 0xFu) - 8) * sc;
                                    }
                                }
                                for (int lh = 0; lh < 128; ++lh) {
                                    int h = b * 128 + lh;
                                    const float* hrow = dtile.data() + (size_t)lh * kp;
                                    uint32_t* rq_out = dq32 + (size_t)h * (kp / 8);
                                    uint16_t* rs_out = ds16 + (size_t)h * d_sstr;
                                    for (int g = 0; g < d_ng128; ++g)
                                        quant128_s4_magic(hrow + (g << 7), rq_out + (g << 4), rs_out + g);
                                }
                            }
                        }
                    });
                    b_pcie_gate_b = make_buf((size_t)cpu_batch_cap * max_pcie_kc * 4, S, DL);
                    b_pcie_up_b   = make_buf((size_t)cpu_batch_cap * max_pcie_kc * 4, S, DL);
                    b_pcie_h_b    = make_buf((size_t)cpu_batch_cap * max_pcie_kc * 4, S, DL);
                    b_pcie_sub_b  = make_buf((size_t)cpu_batch_cap * H * 4, S, DL);
                    for (int s = 0; s < num_pcie_slabs; ++s) {
                        p_pcie_g[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {b_pcie_slabs[s], b_pcie_slabs[s], b_xn_b,     b_pcie_gate_b}, 32);
                        p_pcie_u[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {b_pcie_slabs[s], b_pcie_slabs[s], b_xn_b,     b_pcie_up_b},   32);
                        p_pcie_d[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {b_pcie_slabs[s], b_pcie_slabs[s], b_pcie_h_b, b_pcie_sub_b},  32);
                    }
                    p_swiglu_pcie_b  = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_pcie_gate_b, b_pcie_up_b, b_pcie_h_b}, 16);
                    p_add_pcie_sub_b = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_pcie_sub_b, b_pcie_sub_b, b_sub_b}, 16);
                    pcie_cold_active = true;
                    double pc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pc0).count();
                    printf("[OROCHI PCIE-ZERO-COPY] Packed %.2f GiB cold 4-bit S4 (%d/%d neurons/L = %.0f%%) across %d pinned host slabs in %.1f ms (0.00 GiB weight VRAM!)\n",
                           (double)tot_pcie_bytes / 1073741824.0, pcie_kc[0], I - model.layers[0].gpu_hot_experts,
                           100.0 * (double)pcie_kc[0] / std::max(1, I - model.layers[0].gpu_hot_experts),
                           num_pcie_slabs, pc_ms);
                    fflush(stdout);
                }
            }
        }

        if (C.is_moe) {
            p_router  = make_pipe_mem(router_fp32_spv, router_fp32_spv_len, {b_misc, b_xn, b_rb}, 16);
            for (int s = 0; s < 4; ++s) {
                p_sl_eg[s] = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {slabs4[s], slabs4[s], b_xn, b_egate}, 32);
                p_sl_eu[s] = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {slabs4[s], slabs4[s], b_xn, b_eup}, 32);
                p_sl_ed[s] = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {slabs4[s], slabs4[s], b_eh, b_eout}, 32);
            }
            p_s0_eg = p_sl_eg[0]; p_s0_eu = p_sl_eu[0]; p_s0_ed = p_sl_ed[0];
            p_s1_eg = p_sl_eg[1]; p_s1_eu = p_sl_eu[1]; p_s1_ed = p_sl_ed[1];
            p_eswiglu = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_egate, b_eup, b_eh}, 16);
            p_ered    = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_eout, b_eout, b_x}, 16);
            b_exp_stg = make_buf(std::max<uint64_t>(256ULL, model.exp_one_bytes * 2ULL), S, HV);
            exp_slot.assign(C.num_hidden_layers, std::vector<int>(C.num_experts, 0));
            exp_hits.assign(C.num_hidden_layers, std::vector<uint32_t>(C.num_experts, 0));
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                if (model.layers[li].is_dense_layer) continue;
                int hot = model.layers[li].gpu_hot_experts;
                for (int e = 0; e < C.num_experts; ++e) {
                    exp_slot[li][e] = (e < hot) ? e : -(e - hot + 1);
                }
            }
        }

        int max_h_dim = std::max(I, moe_tk * moe_mi);
        cpu_x.resize(H); cpu_x_rot.resize(H); cpu_h.resize(max_h_dim); cpu_sub.resize(H);
        cpu_cold_g.resize(I); cpu_cold_sg.resize(I); cpu_act_h.resize(I);
        cpu_act_idx.resize(I); cpu_cold_rank.resize(I);
        tl_out.assign(pool.n_threads, std::vector<float>(H, 0.0f));
        tl_rank.assign(pool.n_threads, std::vector<std::pair<float, int>>((I + pool.n_threads) / pool.n_threads + 64));
        tl_idx.assign(pool.n_threads, std::vector<int>((I + pool.n_threads) / pool.n_threads + 64));
        // When Dual-Brain cold CPU MLP slab is compact (e.g. Muse-Glimmer-1.5-30B: ~4.6 GiB RAM on 8 GB GPU),
        // default to 100% exact MLP neurons (0% pruning -> zero quality drift at ~15-16 tok/s!).
        if (!C.is_moe && dual_brain_active && model.cpu_slab.size() <= 6000ULL * 1024ULL * 1024ULL) {
            dense_cold_k = I;
        }
        if (const char* ck = std::getenv("OROCHI_COLD_K")) dense_cold_k = std::max(0, std::atoi(ck));
        if (const char* s2c = std::getenv("OROCHI_S2_CAND")) s2_cand_k = std::max(0, std::atoi(s2c));
        if (const char* pk = std::getenv("OROCHI_PREFILL_K")) dense_prefill_k = std::max(0, std::atoi(pk));
        if (const char* cm = std::getenv("OROCHI_COLD_MODE")) dense_cold_mode = std::atoi(cm);
        if (const char* sa = std::getenv("OROCHI_STP_ALPHA")) stp_alpha = (float)std::atof(sa);
        if (const char* cs = std::getenv("OROCHI_COLD_SCALE")) cold_scale = (float)std::atof(cs);
        if (const char* sm = std::getenv("OROCHI_S3_MODE")) cold_s3_mode = std::atoi(sm);
        if (const char* gc = std::getenv("OROCHI_GATE_CACT")) gate_c_act = std::max(32, std::atoi(gc));
        if (const char* lc = std::getenv("OROCHI_LM_CACT")) lm_c_act = std::max(32, std::atoi(lc));
        if (C.default_top_k > 0) samp_top_k = C.default_top_k;
        if (C.default_top_p > 0.0f) samp_top_p = C.default_top_p;
        if (const char* rp = std::getenv("OROCHI_REP_PEN")) samp_rep_pen = (float)std::atof(rp);
        if (const char* pp = std::getenv("OROCHI_PRES_PEN")) samp_pres_pen = (float)std::atof(pp);
        if (const char* mp = std::getenv("OROCHI_MIN_P")) samp_min_p = (float)std::atof(mp);
        if (std::getenv("OROCHI_PROFILE")) profile_dense = true;
        if (const char* sk = std::getenv("OROCHI_SPEC_K")) spec_k = std::max(0, std::min(MAX_SPEC_B - 1, std::atoi(sk)));
        if (const char* sdk = std::getenv("OROCHI_SPEC_DRAFT_K")) spec_draft_k = std::max(0, std::atoi(sdk));
        if (const char* dcf = std::getenv("OROCHI_DRAFT_COLD_FRAC")) spec_draft_cold_frac = std::max(0.0f, std::min(1.0f, (float)std::atof(dcf)));
        if (const char* gt = std::getenv("OROCHI_GATE_THR")) spec_gate_thr = (float)std::atof(gt);
        if (const char* s1t = std::getenv("OROCHI_S2_1TOK_THR")) s2_1tok_gate_thr = (float)std::atof(s1t);
        if (const char* stt = std::getenv("OROCHI_S2_SILU_THR")) { s2_1tok_silu_thr = std::max(0.0f, (float)std::atof(stt)); s2_silu_thr_explicit = true; }
        if (const char* srt = std::getenv("OROCHI_S2_REL_THR"))  { s2_1tok_rel_thr  = std::max(0.0f, (float)std::atof(srt)); }
        if (const char* at = std::getenv("OROCHI_ACT_THR"))  spec_act_thr  = std::max(0.0f, (float)std::atof(at));
        draft_cold_mask.assign(C.num_hidden_layers, 1u);
        if (dual_brain_active && !layer_kcold_w.empty() && spec_draft_cold_frac < 0.999f) {
            int Lc = C.num_hidden_layers;
            int keep = std::max(0, std::min(Lc, (int)std::lrintf((float)Lc * spec_draft_cold_frac)));
            draft_cold_mask.assign(Lc, 0u);
            if (keep > 0) {
                std::vector<std::pair<float, int>> ord(Lc);
                for (int li = 0; li < Lc; ++li) {
                    float bonus = (li == 0 || li == Lc - 1) ? 10.0f : 0.0f;
                    ord[li] = {layer_kcold_w[li] + bonus, li};
                }
                std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                for (int i = 0; i < keep; ++i) draft_cold_mask[ord[i].second] = 1u;
            }
        }
        tl_out_b.assign((size_t)pool.n_threads * (size_t)cpu_batch_cap, std::vector<float>(H, 0.0f));
        cpu_xq_b.assign(cpu_batch_cap, std::vector<int8_t>(H, 0));
        cpu_xs_b.assign(cpu_batch_cap, std::vector<float>(H >> 5, 0.0f));
        cpu_xbias_b.assign(cpu_batch_cap, std::vector<float>(H >> 5, 0.0f));
        cpu_xq512_b.assign(cpu_batch_cap, std::vector<int8_t>(H, 0));
        cpu_xs512_b.assign(cpu_batch_cap, std::vector<float>(H >> 2, 0.0f));
        cpu_xb128_b.assign(cpu_batch_cap, std::vector<float>(H >> 7, 0.0f));
        cpu_xs128_b.assign(cpu_batch_cap, std::vector<float>(H >> 7, 0.0f));
        cold_h_b.assign(cpu_batch_cap, std::vector<float>(I, 0.0f));
        cold_hq_b.assign(cpu_batch_cap, std::vector<int8_t>(I, 0));
        cold_hq512_b.assign(cpu_batch_cap, std::vector<int8_t>(I, 0));
        cold_hs_b.assign(cpu_batch_cap, std::vector<float>(I >> 5, 0.0f));
        cold_hbias_b.assign(cpu_batch_cap, std::vector<float>(I >> 5, 0.0f));
        cold_hs512_b.assign(cpu_batch_cap, std::vector<float>(I >> 2, 0.0f));
        cold_hb128_b.assign(cpu_batch_cap, std::vector<float>(I >> 7, 0.0f));
        cold_hs128_b.assign(cpu_batch_cap, std::vector<float>(I >> 7, 0.0f));
        lm_scores_b.assign(cpu_batch_cap, std::vector<float>(C.vocab_size, 0.0f));
        if (const char* cs3 = std::getenv("OROCHI_COLD_S3")) use_cold_s3 = (std::atoi(cs3) != 0);
        if (const char* cs2 = std::getenv("OROCHI_COLD_S2")) use_cold_s2 = (std::atoi(cs2) != 0);
        if (use_cold_s3) use_cold_s2 = false;
        if (const char* dsm = std::getenv("OROCHI_DRAFT_SKIP_MLP")) spec_draft_skip_mlp = std::max(0, std::atoi(dsm));
        draft_skip_mlp_mask.assign(C.num_hidden_layers, 0u);
        if (spec_draft_skip_mlp > 0 && C.num_hidden_layers >= 16) {
            int Lc = C.num_hidden_layers;
            int lo = std::max(2, (int)(Lc * 0.0625f));
            int hi = std::min(Lc - 4, (int)(Lc * 0.45f));
            int n_skip = std::min(spec_draft_skip_mlp, std::max(0, hi - lo));
            for (int i = 0; i < n_skip; ++i) draft_skip_mlp_mask[lo + i] = 1u;
        }
        if (dual_brain_active && C.has_deltanet)
            spec_x_in_lin.assign((size_t)std::max(1, C.n_lin_layers) * MAX_SPEC_B, std::vector<float>(H, 0.0f));
        #ifdef MADV_HUGEPAGE
        if (!model.cpu_slab.empty()) madvise(model.cpu_slab.data(), model.cpu_slab.size(), MADV_HUGEPAGE);
#endif
        if (dual_brain_active && !gpu_s2_active) {
            if (use_cold_s3) build_cold_s3();
            if (use_cold_s2) build_cold_s2(spec_k == 0 && s2_cand_k > 0);
            if (!use_cold_s3 && (!use_cold_s2 || (spec_k == 0 && s2_cand_k > 0)) && runtime_has_avx512vnni()) build_cold_wdown_vnni();
        }
        if (!draft_e2b_dir.empty()) {
            if (draft_e2b.load(draft_e2b_dir, dev, queue, cmd, sync_fence, mem_props, &pool, max_ctx)) {
                vram_used_gib += draft_e2b.vram_gib;
                if (!std::getenv("OROCHI_SPEC_K")) spec_k = 15;
            }
        }
        // Model-Agnostic GPU 4-bit S4 LM Head (auto-activates when free VRAM fits LM Head + safety headroom!)
        {
            const bool large_vocab_lm_guard = is_large_vocab_lm_guard(C.vocab_size, env_flag_enabled("OROCHI_FORCE_LM_S2"));
            uint64_t lm_qb = ((uint64_t)C.vocab_size * (uint64_t)(H / 2) + 15ULL) & ~15ULL;
            uint64_t lm_sb = s4_scale_bytes(C.vocab_size, H);
            uint64_t lm_tot = lm_qb + lm_sb;
            uint64_t vram_cur_b = (uint64_t)(vram_used_gib * 1073741824.0);
            uint64_t free_b = (total_vram_bytes > vram_cur_b) ? (total_vram_bytes - vram_cur_b) : 0ULL;
            uint64_t lm_s4_headroom = large_vocab_lm_guard ? (420ULL << 20) : (640ULL << 20);
            bool lm_s4_uploaded = false;
            if (!std::getenv("OROCHI_NO_GPU_LM") && (H % 128 == 0) && lm_tot > 0 && free_b >= lm_tot + lm_s4_headroom) {
                if (!try_make_buf(b_lm_s4, lm_tot, S, DL)) {
                    printf("[OROCHI GPU-LM] Tight VRAM on 4-bit S4 LM Head (%.2f GiB needed) — skipping 4-bit GPU LM upload\n",
                           (double)lm_tot / 1073741824.0);
                    fflush(stdout);
                } else {
                    auto t_lm0 = std::chrono::steady_clock::now();
                    std::vector<uint8_t> lm_host(lm_tot, 0);
                    const uint16_t* lmp = model.lm_bf16_ptr();
                    uint32_t* q_dst = (uint32_t*)lm_host.data();
                    uint16_t* s_dst = (uint16_t*)(lm_host.data() + lm_qb);
                    int Vc = C.vocab_size, ng128 = H >> 7;
                    size_t s_str = s4_row_s16_stride(H);
                    pool.run([&](int tid, int nt) {
                        std::vector<float> row_f(H);
                        int r0 = (tid * Vc) / nt, r1 = ((tid + 1) * Vc) / nt;
                        for (int r = r0; r < r1; ++r) {
                            const uint16_t* src = lmp + (size_t)r * H;
                            for (int c = 0; c < H; ++c) row_f[c] = bf16_to_f32(src[c]);
                            uint32_t* rq = q_dst + (size_t)r * (H / 8);
                            uint16_t* rs = s_dst + (size_t)r * s_str;
                            for (int g = 0; g < ng128; ++g)
                                quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                        }
                    });
                    lm_s4_mat.M = Vc; lm_s4_mat.K = H; lm_s4_mat.slab_id = 0;
                    lm_s4_mat.off_q = 0; lm_s4_mat.off_s = lm_qb; lm_s4_mat.fmt = FMT_S4;
                    upload_chunked(b_lm_s4, lm_host.data(), lm_tot);
                    b_lm_out = make_buf((size_t)Vc * 4ULL, S, DL);
                    b_lm_rb  = make_buf((size_t)Vc * 4ULL, S, HC);
                    p_lm_s4  = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_lm_s4, b_lm_s4, b_xn, b_lm_out}, 32);
                    if (b_xn_b.buf != VK_NULL_HANDLE) {
                        const unsigned char* lm_b_spv  = has_dp4a ? gemm_s4_spec8_spv     : gemm_s4_batch_spv;
                        unsigned int         lm_b_len  = has_dp4a ? gemm_s4_spec8_spv_len : gemm_s4_batch_spv_len;
                        const unsigned char* lm_tl_spv = has_coopmat ? gemm_s4_coopmat_spv : (has_dp4a ? gemm_s4_dp4a_spv : gemm_s4_tiled_spv);
                        unsigned int         lm_tl_len = has_coopmat ? gemm_s4_coopmat_spv_len : (has_dp4a ? gemm_s4_dp4a_spv_len : gemm_s4_tiled_spv_len);
                        b_lm_out_b = make_buf((size_t)Vc * (size_t)lm_batch_cap * 4ULL, S, DL);
                        b_lm_rb_b  = make_buf((size_t)Vc * (size_t)lm_batch_cap * 4ULL, S, HC);
                        p_lm_s4_b  = make_pipe_mem(lm_b_spv, lm_b_len, {b_lm_s4, b_lm_s4, b_xn_b, b_lm_out_b}, 32);
                        if (lm_batch_cap >= 17) {
                            p_lm_s4_tl_b = make_pipe_mem(lm_tl_spv, lm_tl_len, {b_lm_s4, b_lm_s4, b_xn_b, b_lm_out_b}, 32);
                        }
                    }
                    gpu_lm_active = true;
                    gpu_lm_is_s2 = false;
                    lm_s4_uploaded = true;
                    double lm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
                    printf("[OROCHI GPU-LM] Uploaded 4-bit S4 LM Head (%.2f GiB, V=%d) to VRAM in %.0f ms (+ exact BF16 Stage-2 rerank!)\n",
                           (double)lm_tot / 1073741824.0, Vc, lm_ms);
                    fflush(stdout);
                }
            }
            if (!lm_s4_uploaded && !std::getenv("OROCHI_NO_GPU_LM") && (H % 128 == 0) && C.vocab_size > 0) {
                if (large_vocab_lm_guard) {
                    printf("[OROCHI GPU-LM] Vocab=%d >= 180K: skipping noisy 2-bit GPU LM (4-bit GPU LM did not fit in free VRAM); using exact CPU BF16 LM (override with OROCHI_FORCE_LM_S2=1)\n",
                           C.vocab_size);
                    fflush(stdout);
                } else {
                bool use_g256_lm = (H % 256 == 0);
                uint64_t lm2_qb  = (((uint64_t)C.vocab_size * (uint64_t)(H >> 2)) + 15ULL) & ~15ULL;
                uint64_t lm2_szb = (((uint64_t)C.vocab_size * (uint64_t)(H >> (use_g256_lm ? 8 : 7)) * 4ULL) + 15ULL) & ~15ULL;
                uint64_t lm2_tot = lm2_qb + lm2_szb;
                if (lm2_tot > 0 && free_b >= lm2_tot + (420ULL << 20)) {
                    if (!try_make_buf(b_lm_s2, lm2_tot, S, DL)) {
                        printf("[OROCHI GPU-LM] Tight VRAM on 2-bit LM Head (%.2f GiB needed) — falling back cleanly to AVX2 CPU LM Head\n",
                               (double)lm2_tot / 1073741824.0);
                        fflush(stdout);
                    } else {
                    auto t_lm0 = std::chrono::steady_clock::now();
                    std::vector<uint8_t> lm_host(lm2_tot, 0);
                    int Vc = C.vocab_size;
                    struct Lm2Hdr { uint64_t magic, tot; };
                    const uint64_t LM2_MAGIC = 0x324D4C524F434849ULL;
                    std::string lm_cache;
                    if (!model_cache_dir.empty() && !std::getenv("OROCHI_NO_CACHE")) {
                        lm_cache = model_cache_dir + ".orochi_lm_s2.v1." + std::to_string(Vc) + "_" + std::to_string(H)
                                 + (use_g256_lm ? "_g256" : "_g128") + (s2_use_fwht ? "_fw1" : "_fw0") + ".cache";
                    }
                    bool lm_hit = false;
                    if (!lm_cache.empty()) {
                        if (FILE* f = std::fopen(lm_cache.c_str(), "rb")) {
                            Lm2Hdr hdr{};
                            if (std::fread(&hdr, sizeof(hdr), 1, f) == 1 && hdr.magic == LM2_MAGIC && hdr.tot == lm2_tot) {
                                lm_hit = oro_fread_chunked(f, lm_host.data(), lm2_tot);
                            }
                            std::fclose(f);
                        }
                    }
                    if (!lm_hit) {
                        const uint16_t* lmp = model.lm_bf16_ptr();
                        uint32_t* q_dst  = (uint32_t*)lm_host.data();
                        uint32_t* sz_dst = (uint32_t*)(lm_host.data() + lm2_qb);
                        size_t w32_h = (size_t)(H >> 4);
                        size_t sz_h  = (size_t)(H >> (use_g256_lm ? 8 : 7));
                        pool.run([&](int tid, int nt) {
                            std::vector<float> row_f(H);
                            int r0 = (tid * Vc) / nt, r1 = ((tid + 1) * Vc) / nt;
                            for (int r = r0; r < r1; ++r) {
                                const uint16_t* src = lmp + (size_t)r * H;
                                for (int c = 0; c < H; ++c) row_f[c] = bf16_to_f32(src[c]);
                                if (use_g256_lm)
                                    pack_gpu_s2_f32_ols_g256(row_f.data(), H, q_dst + (size_t)r * w32_h, sz_dst + (size_t)r * sz_h, s2_use_fwht, 2);
                                else
                                    pack_gpu_s2_f32_ols(row_f.data(), H, q_dst + (size_t)r * w32_h, sz_dst + (size_t)r * sz_h, s2_use_fwht, 2);
                            }
                        });
                        if (!lm_cache.empty()) {
                            std::string tmp = lm_cache + ".tmp";
                            if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
                                Lm2Hdr hdr{LM2_MAGIC, lm2_tot};
                                bool okw = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1) &&
                                           oro_fwrite_chunked(f, lm_host.data(), lm2_tot);
                                if (okw && std::fflush(f) != 0) okw = false;
                                if (std::fclose(f) != 0) okw = false;
                                if (okw) {
#ifdef _WIN32
                                    MoveFileExA(tmp.c_str(), lm_cache.c_str(), MOVEFILE_REPLACE_EXISTING);
#else
                                    std::rename(tmp.c_str(), lm_cache.c_str());
#endif
                                } else {
                                    std::remove(tmp.c_str());
                                }
                            }
                        }
                    }
                    lm_s2_mat = {0ULL, lm2_qb, Vc, H, 0};
                    lm_s2_g256 = use_g256_lm;
                    upload_chunked(b_lm_s2, lm_host.data(), lm2_tot);
                    b_lm_out = make_buf((size_t)Vc * 4ULL, S, DL);
                    b_lm_rb  = make_buf((size_t)Vc * 4ULL, S, HC);
                    if (use_q8_dp4a && p_fwht128_q8_xn.pipe == VK_NULL_HANDLE) {
                        if (b_qx_xn.buf == VK_NULL_HANDLE) b_qx_xn = make_buf(std::max<size_t>(256ULL, (size_t)(H >> 6) * 80ULL), S, DL);
                        p_fwht128_q8_xn = make_pipe_mem(fwht128_q8_fast_spv, fwht128_q8_fast_spv_len, {b_xn, b_qx_xn, b_s2_inv_s}, 16);
                    } else if (s2_use_fwht && p_fwht128_xn.pipe == VK_NULL_HANDLE) {
                        p_fwht128_xn = make_pipe_mem(fwht128_vec_spv, fwht128_vec_spv_len, {b_xn, b_xn_rot, b_s2_inv_s}, 16);
                    }
                    VkBuf& lm_in = use_q8_dp4a ? b_qx_xn : (s2_use_fwht ? b_xn_rot : b_xn);
                    const unsigned char* lm2_spv = use_q8_dp4a ? gemv_s2_q8_dp4a_spv     : (has_dp4a ? gemv_s2_dp4a_spv     : gemv_s2_off_spv);
                    unsigned int         lm2_len = use_q8_dp4a ? gemv_s2_q8_dp4a_spv_len : (has_dp4a ? gemv_s2_dp4a_spv_len : gemv_s2_off_spv_len);
                    p_lm_s2 = make_pipe_mem(lm2_spv, lm2_len, {b_lm_s2, b_lm_s2, lm_in, b_lm_out}, 32);
                    if (b_xn_b.buf != VK_NULL_HANDLE) {
                        if (s2_use_fwht && p_fwht128_xnb.pipe == VK_NULL_HANDLE) {
                            p_fwht128_xnb = make_pipe_mem(fwht128_vec_spv, fwht128_vec_spv_len, {b_xn_b, b_xn_rot_b, b_s2_inv_s}, 16);
                        }
                        if (try_make_buf(b_lm_out_b, (size_t)Vc * (size_t)lm_batch_cap * 4ULL, S, DL)) {
                            b_lm_rb_b = make_buf((size_t)Vc * (size_t)lm_batch_cap * 4ULL, S, HC);
                            VkBuf& lm2_in_b = s2_use_fwht ? b_xn_rot_b : b_xn_b;
                            p_lm_s2_b = make_pipe_mem(gemm_s2_batch_spv, gemm_s2_batch_spv_len, {b_lm_s2, b_lm_s2, lm2_in_b, b_lm_out_b}, 36);
                        }
                    }
                    gpu_lm_active = true;
                    gpu_lm_is_s2  = true;
                    // Free unused 1.35 GiB CPU LM Stage-1 INT8 table and warm resident pages (0 swap stalls!)
                    std::vector<int8_t>().swap(model.lm_col_i8);
#ifndef _WIN32
                    if (!model.lm_bf16.empty()) madvise(model.lm_bf16.data(), model.lm_bf16.size() * 2ULL, MADV_WILLNEED);
                    if (!model.embed_bf16.empty()) madvise(model.embed_bf16.data(), model.embed_bf16.size() * 2ULL, MADV_WILLNEED);
                    if (!cold_s2_g.empty()) madvise(cold_s2_g.data(), cold_s2_g.size(), MADV_WILLNEED);
                    if (!cold_s2_ud.empty()) madvise(cold_s2_ud.data(), cold_s2_ud.size(), MADV_WILLNEED);
#endif
                    double lm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
                    printf("[OROCHI GPU-LM] Uploaded 2-bit DP4A LM Head (%.2f GiB, V=%d%s) to VRAM in %.0f ms (+ Top-128 exact BF16 rerank!)\n",
                           (double)lm2_tot / 1073741824.0, Vc, lm_hit ? " · CACHE HIT" : "", lm_ms);
                    fflush(stdout);
                    }
                }
                }
            }
        }
        if (std::getenv("OROCHI_HEATMAP")) {
            collect_heatmap = true;
            hm_sum.assign(C.num_hidden_layers, std::vector<double>(I, 0.0));
            hm_dyn_e1.assign(C.num_hidden_layers, 0.0);
            hm_dyn_e2.assign(C.num_hidden_layers, 0.0);
            hm_dyn_e4.assign(C.num_hidden_layers, 0.0);
            hm_dyn_e8.assign(C.num_hidden_layers, 0.0);
            hm_tot_e.assign(C.num_hidden_layers, 0.0);
            hm_prev_top.resize(C.num_hidden_layers);
            hm_jaccard_sum.assign(C.num_hidden_layers, 0.0);
        }
        cpu_xq.resize(H); cpu_xs.resize(H / 32); cpu_xbias.resize(H / 32);
        cpu_xq512.resize(H); cpu_xs512.resize((H / 32) * 8); cpu_xb128.resize(H / 128);
        cpu_hq.resize(max_h_dim); cpu_hs.resize(max_h_dim / 32); cpu_hbias.resize(max_h_dim / 32);
        lm_scores.resize(C.vocab_size);

        reset();
        if (C.is_moe) {
            printf("[OROCHI READY] GPU=%s | Pure Vulkan 1.2 MoE (0%% CUDA, 0%% Python!) | DP4A=%s | Spec=%s | Active VRAM=%.2f / %.2f GiB | %d/%d hot experts/L | ctx=%d\n",
                   gpu_name.c_str(), has_dp4a ? "ON" : "OFF", spec_enabled() ? "ON" : "OFF",
                   vram_used_gib, (double)total_vram_bytes / 1073741824.0,
                   model.gpu_hot_per_layer, C.num_experts, max_ctx);
        } else if (num_slots > 1) {
            printf("[OROCHI READY] GPU=%s | Pure Vulkan 1.2 Continuous Batching (slots=%d x ctx=%d · %d KV slab%s · MaxLM=%d) | DP4A=%s (B=%d) | SIMD=%s | Active VRAM=%.2f / %.2f GiB | %d/%d GPU layers\n",
                   gpu_name.c_str(), num_slots, max_ctx, num_kv_slabs, num_kv_slabs > 1 ? "s" : "", lm_batch_cap,
                   has_dp4a ? "ON" : "OFF", prefill_batch_size(),
                   runtime_has_avx512vnni() ? "AVX-512 VNNI" : (runtime_has_avx512f() ? "AVX-512F" : "AVX2+FMA"),
                   vram_used_gib, (double)total_vram_bytes / 1073741824.0,
                   model.gpu_mlp_layers, C.num_hidden_layers);
        } else {
            printf("[OROCHI READY] GPU=%s | Pure Vulkan 1.2 (0%% CUDA, 0%% Python!) | DP4A=%s (B=%d) | Spec=%s | SIMD=%s | Active VRAM=%.2f / %.2f GiB | %d/%d GPU layers | ctx=%d\n",
                   gpu_name.c_str(), has_dp4a ? "ON" : "OFF", prefill_batch_size(), spec_enabled() ? "ON" : "OFF",
                   runtime_has_avx512vnni() ? "AVX-512 VNNI" : (runtime_has_avx512f() ? "AVX-512F" : "AVX2+FMA"),
                   vram_used_gib, (double)total_vram_bytes / 1073741824.0,
                   model.gpu_mlp_layers, C.num_hidden_layers, max_ctx);
        }
        fflush(stdout);
        return true;
    }

