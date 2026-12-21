// kv_brain_ops.inc — Persistent Repo Brains (.orokv) save, cold mount, and instant <25ms base restore
    struct BrainSlideSnap {
        int layer_idx = -1;
        uint32_t n_kv = 0;
        uint32_t s4_stride = 0;
        uint32_t n_slots = 0;
        std::vector<uint32_t> k_s4;
        std::vector<uint32_t> v_s4;
    };

    bool brain_loaded = false;
    std::string brain_path;
    std::string brain_name;
    std::string brain_manifest_json;
    double brain_mount_ms = 0.0;
    uint64_t brain_file_bytes = 0;
    std::vector<int> brain_base_tok_ids;

    // Frozen Base Brain snapshots for instant (<25ms) New Chat / Reset flush (0 disk I/O, 0 unbounded growth!)
    std::vector<BrainSlideSnap> brain_base_slide;
    std::vector<BrainSlideSnap> brain_base_vault_hot;
    uint32_t brain_base_vault_hot_len = 0u;
    uint64_t brain_base_vault_flushed = 0ULL;
    uint32_t brain_base_vault_pages = 0u;
    std::vector<uint8_t> brain_base_state;
    std::vector<uint8_t> brain_base_conv;

    inline bool has_brain() const { return brain_loaded && !brain_base_tok_ids.empty(); }

    void clear_brain_state() {
        brain_loaded = false;
        brain_path.clear();
        brain_name.clear();
        brain_manifest_json.clear();
        brain_mount_ms = 0.0;
        brain_file_bytes = 0;
        brain_base_tok_ids.clear();
        brain_base_slide.clear();
        brain_base_vault_hot.clear();
        brain_base_vault_hot_len = 0u;
        brain_base_vault_flushed = 0ULL;
        brain_base_vault_pages = 0u;
        brain_base_state.clear();
        brain_base_conv.clear();
    }

    void unmount_brain() {
        clear_brain_state();
        reset();
    }

    // Download a contiguous byte slice from a DEVICE_LOCAL (or host-mapped) VkBuf into CPU RAM
    void download_buf_slice(const VkBuf& src, uint64_t src_off, void* dst, size_t nbytes) {
        if (nbytes == 0) return;
        if (src.mapped) {
            std::memcpy(dst, (const uint8_t*)src.mapped + src_off, nbytes);
            return;
        }
        const size_t CHUNK = 64ULL * 1024 * 1024;
        VkBuf stg = make_host_cached_buf(std::min(nbytes, CHUNK), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        uint8_t* out = (uint8_t*)dst;
        for (size_t off = 0; off < nbytes; off += CHUNK) {
            size_t cur = std::min(CHUNK, nbytes - off);
            begin_cmd();
            VkBufferCopy cp{src_off + off, 0, cur};
            vkCmdCopyBuffer(cmd, src.buf, stg.buf, 1, &cp);
            submit_and_wait();
            std::memcpy(out + off, stg.mapped, cur);
        }
        free_buf(stg);
    }

    // Upload a contiguous byte slice from CPU RAM into a DEVICE_LOCAL (or host-mapped) VkBuf at dst_off
    void upload_buf_slice(const VkBuf& dst, uint64_t dst_off, const void* src, size_t nbytes) {
        if (nbytes == 0) return;
        if (dst.mapped) {
            std::memcpy((uint8_t*)dst.mapped + dst_off, src, nbytes);
            return;
        }
        const size_t CHUNK = 64ULL * 1024 * 1024;
        VkBuf stg = make_buf(std::min(nbytes, CHUNK), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        const uint8_t* in = (const uint8_t*)src;
        for (size_t off = 0; off < nbytes; off += CHUNK) {
            size_t cur = std::min(CHUNK, nbytes - off);
            std::memcpy(stg.mapped, in + off, cur);
            begin_cmd();
            VkBufferCopy cp{0, dst_off + off, cur};
            vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &cp);
            submit_and_wait();
        }
        free_buf(stg);
    }

    // Read a per-layer [n_kv, n_slots, s4_stride] slice from b_kcache & b_vcache using batched VkBufferCopy!
    void download_kv_layer_heads(int li, uint32_t slot_start, uint32_t n_slots,
                                 std::vector<uint32_t>& out_k, std::vector<uint32_t>& out_v) {
        const auto& C = model.cfg;
        const uint32_t n_kv = (uint32_t)C.layer_n_kv(li);
        const uint32_t d = (uint32_t)C.layer_head_dim(li);
        const uint32_t s4s = KvVault::s4_head_stride(d);
        const uint32_t max_slots = kv_layer_max_slots[li];
        const uint64_t base_u32 = kv_layer_base_u32[li];
        const size_t head_u32 = (size_t)n_slots * s4s;
        const size_t tot_u32 = (size_t)n_kv * head_u32;
        out_k.resize(tot_u32);
        out_v.resize(tot_u32);
        if (tot_u32 == 0) return;

        if (b_kcache.mapped && b_vcache.mapped) {
            const uint32_t* pk = (const uint32_t*)b_kcache.mapped;
            const uint32_t* pv = (const uint32_t*)b_vcache.mapped;
            for (uint32_t h = 0; h < n_kv; ++h) {
                uint64_t src_u32 = base_u32 + (uint64_t)(h * max_slots + slot_start) * s4s;
                std::memcpy(out_k.data() + (size_t)h * head_u32, pk + src_u32, head_u32 * 4ULL);
                std::memcpy(out_v.data() + (size_t)h * head_u32, pv + src_u32, head_u32 * 4ULL);
            }
            return;
        }
        const size_t tot_bytes = tot_u32 * 4ULL;
        VkBuf stg_k = make_host_cached_buf(tot_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        VkBuf stg_v = make_host_cached_buf(tot_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        begin_cmd();
        for (uint32_t h = 0; h < n_kv; ++h) {
            VkDeviceSize src_b = (base_u32 + (uint64_t)(h * max_slots + slot_start) * s4s) * 4ULL;
            VkDeviceSize dst_b = (VkDeviceSize)h * head_u32 * 4ULL;
            VkBufferCopy cp{src_b, dst_b, (VkDeviceSize)head_u32 * 4ULL};
            vkCmdCopyBuffer(cmd, b_kcache.buf, stg_k.buf, 1, &cp);
            vkCmdCopyBuffer(cmd, b_vcache.buf, stg_v.buf, 1, &cp);
        }
        submit_and_wait();
        std::memcpy(out_k.data(), stg_k.mapped, tot_bytes);
        std::memcpy(out_v.data(), stg_v.mapped, tot_bytes);
        free_buf(stg_k);
        free_buf(stg_v);
    }

    // Upload a per-layer [n_kv, n_slots, s4_stride] slice into b_kcache & b_vcache
    void upload_kv_layer_heads(int li, uint32_t slot_start, uint32_t n_slots,
                               const uint32_t* in_k, const uint32_t* in_v) {
        const auto& C = model.cfg;
        const uint32_t n_kv = (uint32_t)C.layer_n_kv(li);
        const uint32_t d = (uint32_t)C.layer_head_dim(li);
        const uint32_t s4s = KvVault::s4_head_stride(d);
        const uint32_t max_slots = kv_layer_max_slots[li];
        const uint64_t base_u32 = kv_layer_base_u32[li];
        const size_t head_u32 = (size_t)n_slots * s4s;
        const size_t tot_u32 = (size_t)n_kv * head_u32;
        if (tot_u32 == 0) return;

        if (b_kcache.mapped && b_vcache.mapped) {
            uint32_t* pk = (uint32_t*)b_kcache.mapped;
            uint32_t* pv = (uint32_t*)b_vcache.mapped;
            for (uint32_t h = 0; h < n_kv; ++h) {
                uint64_t dst_u32 = base_u32 + (uint64_t)(h * max_slots + slot_start) * s4s;
                std::memcpy(pk + dst_u32, in_k + (size_t)h * head_u32, head_u32 * 4ULL);
                std::memcpy(pv + dst_u32, in_v + (size_t)h * head_u32, head_u32 * 4ULL);
            }
            return;
        }
        const size_t tot_bytes = tot_u32 * 4ULL;
        VkBuf stg_k = make_buf(tot_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkBuf stg_v = make_buf(tot_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        std::memcpy(stg_k.mapped, in_k, tot_bytes);
        std::memcpy(stg_v.mapped, in_v, tot_bytes);
        begin_cmd();
        for (uint32_t h = 0; h < n_kv; ++h) {
            VkDeviceSize src_b = (VkDeviceSize)h * head_u32 * 4ULL;
            VkDeviceSize dst_b = (base_u32 + (uint64_t)(h * max_slots + slot_start) * s4s) * 4ULL;
            VkBufferCopy cp{src_b, dst_b, (VkDeviceSize)head_u32 * 4ULL};
            vkCmdCopyBuffer(cmd, stg_k.buf, b_kcache.buf, 1, &cp);
            vkCmdCopyBuffer(cmd, stg_v.buf, b_vcache.buf, 1, &cp);
        }
        submit_and_wait();
        free_buf(stg_k);
        free_buf(stg_v);
    }

    // Save the exact current KV + KV-Vault + DeltaNet state to a hardware-portable .orokv Repo Brain file!
    bool save_brain(const std::string& out_path, const std::string& manifest_json, std::string& err_out) {
        const auto& C = model.cfg;
        if (kv_tok_ids.empty()) {
            err_out = "Cannot save empty KV state (0 tokens prefilled)";
            return false;
        }
        auto t0 = std::chrono::steady_clock::now();
        const uint32_t n_toks = (uint32_t)kv_tok_ids.size();

        uint32_t n_kv_layers = 0;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            if (!C.is_linear_layer(li)) n_kv_layers++;
        }

        OroKvHeader hdr{};
        std::memcpy(hdr.magic, OROKV_MAGIC, 8);
        hdr.version = OROKV_VERSION;
        hdr.flags = C.has_deltanet ? OROKV_FLAG_DELTANET : 0u;
        hdr.num_hidden_layers   = (uint32_t)C.num_hidden_layers;
        hdr.hidden_size         = (uint32_t)C.hidden_size;
        hdr.intermediate_size   = (uint32_t)C.intermediate_size;
        hdr.num_attention_heads = (uint32_t)C.num_attention_heads;
        hdr.num_key_value_heads = (uint32_t)C.num_key_value_heads;
        hdr.head_dim            = (uint32_t)C.head_dim;
        hdr.vocab_size          = (uint32_t)C.vocab_size;
        hdr.sliding_window      = (uint32_t)C.sliding_window;
        hdr.n_lin_layers        = (uint32_t)C.n_lin_layers;
        hdr.lin_nv              = (uint32_t)C.lin_nv;
        hdr.lin_kd              = (uint32_t)C.lin_kd;
        hdr.lin_conv            = (uint32_t)C.lin_conv;
        hdr.arch_hash           = compute_model_arch_hash(C);
        hdr.n_tokens            = n_toks;
        hdr.n_kv_layers         = n_kv_layers;
        hdr.state_bytes         = C.has_deltanet ? (uint64_t)b_state.size : 0ULL;
        hdr.conv_bytes          = C.has_deltanet ? (uint64_t)b_conv.size  : 0ULL;
        hdr.manifest_bytes      = (uint64_t)manifest_json.size();

        std::string tmp_path = out_path + ".part";
        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        if (!f) {
            err_out = "Cannot open output file for writing: " + tmp_path;
            return false;
        }
        static std::vector<char> io_buf(4 * 1024 * 1024);
        std::setvbuf(f, io_buf.data(), _IOFBF, io_buf.size());

        auto write_exact = [&](const void* ptr, size_t nbytes) -> bool {
            return nbytes == 0 || std::fwrite(ptr, 1, nbytes, f) == nbytes;
        };

        bool ok = write_exact(&hdr, sizeof(hdr))
               && write_exact(manifest_json.data(), manifest_json.size());

        std::vector<int32_t> tok32(kv_tok_ids.begin(), kv_tok_ids.end());
        if (ok) ok = write_exact(tok32.data(), tok32.size() * sizeof(int32_t));

        // Write canonical linear 4-bit S4 K/V slices per non-linear layer (portable across any VRAM / KV-Vault config!)
        std::vector<uint32_t> tmp_k, tmp_v, canon_k, canon_v;
        for (int li = 0; ok && li < C.num_hidden_layers; ++li) {
            if (C.is_linear_layer(li)) continue;
            const bool is_slide = (C.is_sliding_layer(li) && C.sliding_window > 0);
            const uint32_t n_kv = (uint32_t)C.layer_n_kv(li);
            const uint32_t d = (uint32_t)C.layer_head_dim(li);
            const uint32_t s4s = KvVault::s4_head_stride(d);

            if (is_slide) {
                uint32_t n_slots = std::min<uint32_t>(n_toks, (uint32_t)C.sliding_window);
                download_kv_layer_heads(li, 0u, n_slots, tmp_k, tmp_v);
                OroKvLayerDesc desc{(uint32_t)li, n_kv, d, s4s, n_slots, 1u};
                ok = write_exact(&desc, sizeof(desc))
                  && write_exact(tmp_k.data(), tmp_k.size() * 4ULL)
                  && write_exact(tmp_v.data(), tmp_v.size() * 4ULL);
            } else if (kv_vault.active && li < (int)kv_vault.layer_to_vault.size() && kv_vault.layer_to_vault[li] >= 0) {
                // Reconstruct canonical [0 .. n_toks-1] from Hot Sink + Vault Pages + Hot Recent!
                const auto& vl = kv_vault.layers[kv_vault.layer_to_vault[li]];
                const uint32_t hl = kv_vault.hot_len;
                download_kv_layer_heads(li, 0u, hl, tmp_k, tmp_v);

                const uint32_t sink = kv_vault.has_vault_pages() ? kv_vault.sink_len : hl;
                const uint32_t recent = (hl > sink) ? (hl - sink) : 0u;
                uint32_t vaulted = 0u;
                for (const auto& pg : vl.pages) vaulted += pg.n_toks;
                const uint32_t total_slots = sink + vaulted + recent;

                canon_k.assign((size_t)n_kv * total_slots * s4s, 0u);
                canon_v.assign((size_t)n_kv * total_slots * s4s, 0u);
                for (uint32_t h = 0; h < n_kv; ++h) {
                    uint32_t* dk = canon_k.data() + (size_t)h * total_slots * s4s;
                    uint32_t* dv = canon_v.data() + (size_t)h * total_slots * s4s;
                    const uint32_t* hk = tmp_k.data() + (size_t)h * hl * s4s;
                    const uint32_t* hv = tmp_v.data() + (size_t)h * hl * s4s;
                    // 1. Sink [0 .. sink-1]
                    if (sink > 0) {
                        std::memcpy(dk, hk, (size_t)sink * s4s * 4ULL);
                        std::memcpy(dv, hv, (size_t)sink * s4s * 4ULL);
                    }
                    // 2. Vaulted middle pages
                    uint32_t cur_slot = sink;
                    for (const auto& pg : vl.pages) {
                        const uint32_t nt = pg.n_toks;
                        const uint32_t* pk = pg.k_s4.data() + (size_t)h * nt * s4s;
                        std::memcpy(dk + (size_t)cur_slot * s4s, pk, (size_t)nt * s4s * 4ULL);
                        if (!pg.v_s4.empty()) {
                            const uint32_t* pv = pg.v_s4.data() + (size_t)h * nt * s4s;
                            std::memcpy(dv + (size_t)cur_slot * s4s, pv, (size_t)nt * s4s * 4ULL);
                        } else if (!pg.v_s2.empty()) {
                            const uint32_t s2s = vl.s2_stride;
                            const uint32_t* pv2 = pg.v_s2.data() + (size_t)h * nt * s2s;
                            for (uint32_t t = 0; t < nt; ++t) {
                                KvVault::dequant_s2_to_s4(pv2 + (size_t)t * s2s, d, dv + (size_t)(cur_slot + t) * s4s);
                            }
                        }
                        cur_slot += nt;
                    }
                    // 3. Hot recent tail [sink .. hl-1]
                    if (recent > 0) {
                        std::memcpy(dk + (size_t)cur_slot * s4s, hk + (size_t)sink * s4s, (size_t)recent * s4s * 4ULL);
                        std::memcpy(dv + (size_t)cur_slot * s4s, hv + (size_t)sink * s4s, (size_t)recent * s4s * 4ULL);
                    }
                }
                OroKvLayerDesc desc{(uint32_t)li, n_kv, d, s4s, total_slots, 0u};
                ok = write_exact(&desc, sizeof(desc))
                  && write_exact(canon_k.data(), canon_k.size() * 4ULL)
                  && write_exact(canon_v.data(), canon_v.size() * 4ULL);
            } else {
                download_kv_layer_heads(li, 0u, n_toks, tmp_k, tmp_v);
                OroKvLayerDesc desc{(uint32_t)li, n_kv, d, s4s, n_toks, 0u};
                ok = write_exact(&desc, sizeof(desc))
                  && write_exact(tmp_k.data(), tmp_k.size() * 4ULL)
                  && write_exact(tmp_v.data(), tmp_v.size() * 4ULL);
            }
        }

        if (ok && C.has_deltanet) {
            std::vector<uint8_t> st(b_state.size), cv(b_conv.size);
            download_buf_slice(b_state, 0, st.data(), st.size());
            download_buf_slice(b_conv,  0, cv.data(), cv.size());
            ok = write_exact(st.data(), st.size()) && write_exact(cv.data(), cv.size());
        }

        std::fclose(f);
        if (!ok) {
            std::remove(tmp_path.c_str());
            err_out = "Write failed while saving .orokv brain";
            return false;
        }
        std::error_code ec;
        std::filesystem::rename(tmp_path, out_path, ec);
        if (ec) {
            std::remove(out_path.c_str());
            std::filesystem::rename(tmp_path, out_path, ec);
            if (ec) {
                err_out = "Failed to finalize .orokv file: " + ec.message();
                return false;
            }
        }
        uint64_t fbytes = (uint64_t)std::filesystem::file_size(out_path, ec);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[OROCHI BRAIN] Saved %s (%u tok · %.1f MiB on disk · %.0f ms)\n",
               out_path.c_str(), n_toks, (double)fbytes / 1048576.0, ms);
        fflush(stdout);
        return true;
    }

    // Cold-mount a .orokv Repo Brain from disk into VRAM + KV-Vault and freeze Base Brain snapshot for <25ms resets!
    bool load_brain(const std::string& path, std::string& err_out) {
        const auto& C = model.cfg;
        auto t0 = std::chrono::steady_clock::now();

        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            err_out = "Cannot open brain file: " + path;
            return false;
        }
        static std::vector<char> io_buf(4 * 1024 * 1024);
        std::setvbuf(f, io_buf.data(), _IOFBF, io_buf.size());

        auto read_exact = [&](void* ptr, size_t nbytes) -> bool {
            return nbytes == 0 || std::fread(ptr, 1, nbytes, f) == nbytes;
        };

        OroKvHeader hdr{};
        if (!read_exact(&hdr, sizeof(hdr)) || std::memcmp(hdr.magic, OROKV_MAGIC, 8) != 0 || hdr.version != OROKV_VERSION) {
            std::fclose(f);
            err_out = "Invalid or unsupported .orokv file header";
            return false;
        }
        const uint64_t cur_hash = compute_model_arch_hash(C);
        if (hdr.arch_hash != cur_hash || hdr.num_hidden_layers != (uint32_t)C.num_hidden_layers ||
            hdr.hidden_size != (uint32_t)C.hidden_size || hdr.vocab_size != (uint32_t)C.vocab_size) {
            std::fclose(f);
            err_out = "Model mismatch: this .orokv brain was packed with a different model architecture";
            return false;
        }
        if ((int)hdr.n_tokens + 128 > max_ctx) {
            std::fclose(f);
            err_out = "Context too small for brain (" + std::to_string(hdr.n_tokens) + " tok > max_ctx " + std::to_string(max_ctx) +
                      "). Restart with --ctx " + std::to_string(hdr.n_tokens + 4096);
            return false;
        }

        std::string manifest(hdr.manifest_bytes, '\0');
        if (!read_exact(&manifest[0], manifest.size())) {
            std::fclose(f); err_out = "Truncated manifest in .orokv"; return false;
        }
        std::vector<int32_t> tok32(hdr.n_tokens);
        if (!read_exact(tok32.data(), tok32.size() * sizeof(int32_t))) {
            std::fclose(f); err_out = "Truncated token IDs in .orokv"; return false;
        }

        clear_brain_state();
        reset();

        // Precompute KV-Vault split if engine is running in KV-Vault mode and brain exceeds hot_limit
        uint32_t vault_n_flush = 0u;
        uint32_t vault_hot_len = hdr.n_tokens;
        if (kv_vault.active && hdr.n_tokens > kv_vault.hot_limit - 256u) {
            const uint32_t ps = kv_vault.page_size;
            const uint32_t target_hot = std::max(kv_vault.sink_len + 256u, kv_vault.hot_limit - 512u);
            if (hdr.n_tokens > target_hot) {
                uint32_t excess = hdr.n_tokens - target_hot;
                vault_n_flush = ((excess + ps - 1u) / ps) * ps;
                if (kv_vault.sink_len + vault_n_flush > hdr.n_tokens) {
                    vault_n_flush = ((hdr.n_tokens - kv_vault.sink_len) / ps) * ps;
                }
                vault_hot_len = hdr.n_tokens - vault_n_flush;
            }
        }

        std::vector<uint32_t> raw_k, raw_v, hot_k, hot_v;
        for (uint32_t idx = 0; idx < hdr.n_kv_layers; ++idx) {
            OroKvLayerDesc desc{};
            if (!read_exact(&desc, sizeof(desc))) {
                std::fclose(f); reset(); err_out = "Truncated layer descriptor in .orokv"; return false;
            }
            const int li = (int)desc.layer_idx;
            if (li < 0 || li >= C.num_hidden_layers || C.is_linear_layer(li)) {
                std::fclose(f); reset(); err_out = "Corrupt layer index in .orokv"; return false;
            }
            const size_t tot_u32 = (size_t)desc.n_kv * desc.n_slots * desc.s4_stride;
            raw_k.resize(tot_u32);
            raw_v.resize(tot_u32);
            if (!read_exact(raw_k.data(), tot_u32 * 4ULL) || !read_exact(raw_v.data(), tot_u32 * 4ULL)) {
                std::fclose(f); reset(); err_out = "Truncated KV payload in .orokv"; return false;
            }

            if (desc.is_sliding) {
                if (desc.n_slots > kv_layer_max_slots[li]) {
                    std::fclose(f); reset(); err_out = "Sliding window mismatch in .orokv"; return false;
                }
                upload_kv_layer_heads(li, 0u, desc.n_slots, raw_k.data(), raw_v.data());
                BrainSlideSnap snap;
                snap.layer_idx = li;
                snap.n_kv = desc.n_kv;
                snap.s4_stride = desc.s4_stride;
                snap.n_slots = desc.n_slots;
                snap.k_s4 = raw_k;
                snap.v_s4 = raw_v;
                brain_base_slide.push_back(std::move(snap));
            } else if (kv_vault.active && li < (int)kv_vault.layer_to_vault.size() && kv_vault.layer_to_vault[li] >= 0) {
                auto& vl = kv_vault.layers[kv_vault.layer_to_vault[li]];
                const uint32_t sink = (vault_n_flush > 0u) ? kv_vault.sink_len : desc.n_slots;
                const uint32_t nf = (vault_n_flush > 0u && sink + vault_n_flush <= desc.n_slots) ? vault_n_flush : 0u;
                const uint32_t recent = desc.n_slots - sink - nf;
                const uint32_t hl = sink + recent;

                // 1. Assemble Hot VRAM window [sink | recent] and save frozen Base Brain snapshot
                hot_k.resize((size_t)desc.n_kv * hl * desc.s4_stride);
                hot_v.resize((size_t)desc.n_kv * hl * desc.s4_stride);
                for (uint32_t h = 0; h < desc.n_kv; ++h) {
                    const uint32_t* sk = raw_k.data() + (size_t)h * desc.n_slots * desc.s4_stride;
                    const uint32_t* sv = raw_v.data() + (size_t)h * desc.n_slots * desc.s4_stride;
                    uint32_t* dk = hot_k.data() + (size_t)h * hl * desc.s4_stride;
                    uint32_t* dv = hot_v.data() + (size_t)h * hl * desc.s4_stride;
                    if (sink > 0) {
                        std::memcpy(dk, sk, (size_t)sink * desc.s4_stride * 4ULL);
                        std::memcpy(dv, sv, (size_t)sink * desc.s4_stride * 4ULL);
                    }
                    if (recent > 0) {
                        std::memcpy(dk + (size_t)sink * desc.s4_stride,
                                    sk + (size_t)(sink + nf) * desc.s4_stride,
                                    (size_t)recent * desc.s4_stride * 4ULL);
                        std::memcpy(dv + (size_t)sink * desc.s4_stride,
                                    sv + (size_t)(sink + nf) * desc.s4_stride,
                                    (size_t)recent * desc.s4_stride * 4ULL);
                    }
                }
                upload_kv_layer_heads(li, 0u, hl, hot_k.data(), hot_v.data());
                BrainSlideSnap hsnap;
                hsnap.layer_idx = li;
                hsnap.n_kv = desc.n_kv;
                hsnap.s4_stride = desc.s4_stride;
                hsnap.n_slots = hl;
                hsnap.k_s4 = hot_k;
                hsnap.v_s4 = hot_v;
                brain_base_vault_hot.push_back(std::move(hsnap));

                // 2. Populate CPU KV-Vault pages from [sink .. sink + nf - 1]
                vl.pages.clear();
                for (auto& lr : vl.last_recalled) lr.clear();
                if (nf > 0u) {
                    const uint32_t ps = kv_vault.page_size;
                    const uint32_t np = nf / ps;
                    const bool use_v2 = (kv_vault.v_bits == 2u);
                    vl.pages.resize(np);
                    float vtmp[512];
                    for (uint32_t p = 0; p < np; ++p) {
                        auto& pg = vl.pages[p];
                        pg.pos_start = sink + p * ps;
                        pg.n_toks = ps;
                        pg.k_s4.resize((size_t)desc.n_kv * ps * desc.s4_stride);
                        if (use_v2) pg.v_s2.resize((size_t)desc.n_kv * ps * vl.s2_stride);
                        else        pg.v_s4.resize((size_t)desc.n_kv * ps * desc.s4_stride);
                        for (uint32_t h = 0; h < desc.n_kv; ++h) {
                            const uint32_t* sk = raw_k.data() + ((size_t)h * desc.n_slots + sink + p * ps) * desc.s4_stride;
                            const uint32_t* sv = raw_v.data() + ((size_t)h * desc.n_slots + sink + p * ps) * desc.s4_stride;
                            std::memcpy(pg.k_s4.data() + (size_t)h * ps * desc.s4_stride, sk, (size_t)ps * desc.s4_stride * 4ULL);
                            if (use_v2) {
                                uint32_t* dv2 = pg.v_s2.data() + (size_t)h * ps * vl.s2_stride;
                                for (uint32_t t = 0; t < ps; ++t) {
                                    KvVault::dequant_s4_tok(sv + (size_t)t * desc.s4_stride, desc.head_dim, vtmp);
                                    KvVault::quant_f32_to_s2(vtmp, desc.head_dim, dv2 + (size_t)t * vl.s2_stride);
                                }
                            } else {
                                std::memcpy(pg.v_s4.data() + (size_t)h * ps * desc.s4_stride, sv, (size_t)ps * desc.s4_stride * 4ULL);
                            }
                        }
                    }
                }
            } else {
                if (desc.n_slots > kv_layer_max_slots[li]) {
                    std::fclose(f); reset();
                    err_out = "Global KV slots exceed current max_ctx (" + std::to_string(desc.n_slots) + " > " + std::to_string(kv_layer_max_slots[li]) + ")";
                    return false;
                }
                upload_kv_layer_heads(li, 0u, desc.n_slots, raw_k.data(), raw_v.data());
            }
        }

        if (C.has_deltanet) {
            if (hdr.state_bytes != (uint64_t)b_state.size || hdr.conv_bytes != (uint64_t)b_conv.size) {
                std::fclose(f); reset(); err_out = "DeltaNet state size mismatch in .orokv"; return false;
            }
            brain_base_state.resize((size_t)hdr.state_bytes);
            brain_base_conv.resize((size_t)hdr.conv_bytes);
            if (!read_exact(brain_base_state.data(), brain_base_state.size()) ||
                !read_exact(brain_base_conv.data(), brain_base_conv.size())) {
                std::fclose(f); reset(); err_out = "Truncated DeltaNet state in .orokv"; return false;
            }
            upload_buf_slice(b_state, 0, brain_base_state.data(), brain_base_state.size());
            upload_buf_slice(b_conv,  0, brain_base_conv.data(),  brain_base_conv.size());
        }
        std::fclose(f);

        if (kv_vault.active) {
            kv_vault.hot_len = vault_hot_len;
            kv_vault.total_flushed_toks = (uint64_t)vault_n_flush;
            kv_vault.recalled_len = 0u;
            kv_vault.fresh_decode_tokens = 0u;
            kv_vault.decode_ticks_since_recall = 0u;
            brain_base_vault_hot_len = vault_hot_len;
            brain_base_vault_flushed = (uint64_t)vault_n_flush;
            brain_base_vault_pages = kv_vault.num_pages();
        }

        kv_tok_ids.assign(tok32.begin(), tok32.end());
        brain_base_tok_ids = kv_tok_ids;
        recent_toks.clear();
        for (auto& v : stp_trace) std::fill(v.begin(), v.end(), 0.0f);

        std::error_code ec;
        brain_file_bytes = (uint64_t)std::filesystem::file_size(path, ec);
        brain_path = path;
        brain_name = std::filesystem::path(path).filename().string();
        brain_manifest_json = std::move(manifest);
        brain_mount_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        brain_loaded = true;

        printf("[OROCHI BRAIN] Mounted %s in %.1f ms (%u tok · %.1f MiB · VRAM=%.2f GiB%s)\n",
               brain_name.c_str(), brain_mount_ms, hdr.n_tokens, (double)brain_file_bytes / 1048576.0,
               vram_used_gib,
               kv_vault.active
                   ? (" · KV-Vault " + std::to_string(kv_vault.num_pages()) + " pg + " + std::to_string(kv_vault.hot_len) + " hot").c_str()
                   : " · 100% Exact 4-bit S4 VRAM");
        fflush(stdout);
        return true;
    }

    // Batched multi-layer upload (1 staging alloc + 1 GPU submit -> <10 ms restore across all 39+ sliding layers!)
    void upload_kv_snaps_batched(const std::vector<BrainSlideSnap>& snaps) {
        if (snaps.empty()) return;
        if (b_kcache.mapped && b_vcache.mapped) {
            for (const auto& s : snaps) {
                upload_kv_layer_heads(s.layer_idx, 0u, s.n_slots, s.k_s4.data(), s.v_s4.data());
            }
            return;
        }
        size_t tot_bytes = 0;
        for (const auto& s : snaps) tot_bytes += s.k_s4.size() * 4ULL;
        if (tot_bytes == 0) return;

        VkBuf stg_k = make_buf(tot_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkBuf stg_v = make_buf(tot_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        uint8_t* pk = (uint8_t*)stg_k.mapped;
        uint8_t* pv = (uint8_t*)stg_v.mapped;
        size_t cur_b = 0;
        begin_cmd();
        for (const auto& s : snaps) {
            const size_t head_u32 = (size_t)s.n_slots * s.s4_stride;
            const size_t layer_b = s.k_s4.size() * 4ULL;
            if (layer_b == 0) continue;
            std::memcpy(pk + cur_b, s.k_s4.data(), layer_b);
            std::memcpy(pv + cur_b, s.v_s4.data(), layer_b);
            const uint32_t max_slots = kv_layer_max_slots[s.layer_idx];
            const uint64_t base_u32 = kv_layer_base_u32[s.layer_idx];
            for (uint32_t h = 0; h < s.n_kv; ++h) {
                VkDeviceSize src_b = (VkDeviceSize)cur_b + (VkDeviceSize)h * head_u32 * 4ULL;
                VkDeviceSize dst_b = (base_u32 + (uint64_t)(h * max_slots) * s.s4_stride) * 4ULL;
                VkBufferCopy cp{src_b, dst_b, (VkDeviceSize)head_u32 * 4ULL};
                vkCmdCopyBuffer(cmd, stg_k.buf, b_kcache.buf, 1, &cp);
                vkCmdCopyBuffer(cmd, stg_v.buf, b_vcache.buf, 1, &cp);
            }
            cur_b += layer_b;
        }
        submit_and_wait();
        free_buf(stg_k);
        free_buf(stg_v);
    }

    // Instant (<15ms) New Chat / Reset: flushes ephemeral chat turns back to frozen Base Brain!
    void restore_brain() {
        if (!has_brain()) {
            reset();
            return;
        }
        auto t0 = std::chrono::steady_clock::now();
        // 1. Restore sliding-window ring buffers in 1 batched GPU submit
        upload_kv_snaps_batched(brain_base_slide);
        // 2. If KV-Vault active, truncate chat-flushed pages & restore Hot VRAM window in 1 batched submit
        if (kv_vault.active) {
            for (auto& vl : kv_vault.layers) {
                if (vl.pages.size() > brain_base_vault_pages) vl.pages.resize(brain_base_vault_pages);
                for (auto& lr : vl.last_recalled) lr.clear();
            }
            upload_kv_snaps_batched(brain_base_vault_hot);
            kv_vault.hot_len = brain_base_vault_hot_len;
            kv_vault.total_flushed_toks = brain_base_vault_flushed;
            kv_vault.recalled_len = 0u;
            kv_vault.fresh_decode_tokens = 0u;
            kv_vault.decode_ticks_since_recall = 0u;
        }
        // 3. Restore DeltaNet state if present
        if (model.cfg.has_deltanet && !brain_base_state.empty()) {
            upload_buf_slice(b_state, 0, brain_base_state.data(), brain_base_state.size());
            upload_buf_slice(b_conv,  0, brain_base_conv.data(),  brain_base_conv.size());
        }
        // 4. Restore token IDs & transient buffers (global non-vault slots [0..base_N-1] are untouched in VRAM!)
        kv_tok_ids = brain_base_tok_ids;
        recent_toks.clear();
        for (auto& v : stp_trace) std::fill(v.begin(), v.end(), 0.0f);

        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[OROCHI BRAIN] Flushed chat -> restored frozen base %s (%zu tok) in %.1f ms\n",
               brain_name.c_str(), kv_tok_ids.size(), ms);
        fflush(stdout);
    }
