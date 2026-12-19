// kv_vault_ops.inc — GPU<->CPU Vault Flush, VRAM Compaction, and Quest Top-K Page Recall
    void kv_vault_flush_if_needed(uint32_t incoming_b) {
        if (!kv_vault.active || kv_vault.layers.empty()) return;
        if (kv_vault.hot_len + incoming_b <= kv_vault.hot_limit) return;

        auto t0 = std::chrono::steady_clock::now();
        const uint32_t sink = kv_vault.sink_len;
        const uint32_t fc   = kv_vault.flush_chunk;
        const uint32_t hl   = kv_vault.hot_len;
        if (hl <= sink + fc) return;

        // 1. Copy oldest evictable chunk [sink .. sink+fc-1] from fast VRAM -> host-pinned staging
        // 2. Compact surviving tail [sink+fc .. hl-1] -> [sink .. hl-fc-1] in non-overlapping fc-sized steps!
        begin_cmd();
        size_t stg_off_u32 = 0;
        for (const auto& vl : kv_vault.layers) {
            const uint32_t s4s = vl.s4_stride;
            for (uint32_t h = 0; h < vl.n_kv; ++h) {
                VkDeviceSize src_off = ((VkDeviceSize)vl.kv_base_u32 + (VkDeviceSize)(h * vl.max_slots + sink) * s4s) * 4ULL;
                VkDeviceSize dst_off = (VkDeviceSize)stg_off_u32 * 4ULL;
                VkDeviceSize sz      = (VkDeviceSize)fc * s4s * 4ULL;
                VkBufferCopy cp{src_off, dst_off, sz};
                vkCmdCopyBuffer(cmd, b_kcache.buf, kv_vault.b_stg_k.buf, 1, &cp);
                vkCmdCopyBuffer(cmd, b_vcache.buf, kv_vault.b_stg_v.buf, 1, &cp);
                stg_off_u32 += (size_t)fc * s4s;
            }
        }
        auto transfer_barrier = [&]() {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        };
        transfer_barrier();
        for (uint32_t off = sink + fc; off < hl; off += fc) {
            uint32_t cnt = std::min(fc, hl - off);
            for (const auto& vl : kv_vault.layers) {
                const uint32_t s4s = vl.s4_stride;
                for (uint32_t h = 0; h < vl.n_kv; ++h) {
                    VkDeviceSize src_off = ((VkDeviceSize)vl.kv_base_u32 + (VkDeviceSize)(h * vl.max_slots + off) * s4s) * 4ULL;
                    VkDeviceSize dst_off = ((VkDeviceSize)vl.kv_base_u32 + (VkDeviceSize)(h * vl.max_slots + (off - fc)) * s4s) * 4ULL;
                    VkDeviceSize sz      = (VkDeviceSize)cnt * s4s * 4ULL;
                    VkBufferCopy cp{src_off, dst_off, sz};
                    vkCmdCopyBuffer(cmd, b_kcache.buf, b_kcache.buf, 1, &cp);
                    vkCmdCopyBuffer(cmd, b_vcache.buf, b_vcache.buf, 1, &cp);
                }
            }
            transfer_barrier();
        }
        submit_and_wait();

        // 3. Compress staged chunk into 2-bit asymmetric CPU Vault pages + Quest bounding-box fingerprints
        uint64_t chunk_abs_pos0 = (uint64_t)sink + kv_vault.total_flushed_toks;
        kv_vault.compress_staged_chunk(pool, chunk_abs_pos0, fc);
        kv_vault.hot_len -= fc;
        kv_vault.total_flushed_toks += fc;
        kv_vault.recalled_len = 0u;
        for (auto& vl : kv_vault.layers)
            for (auto& lr : vl.last_recalled) lr.clear();

        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[OROCHI KV-VAULT] Flushed %u tok -> %u %ubit CPU pages (%u tok/pg) in %.1f ms "
               "(vault=%u pages / %llu tok = %.1f MiB RAM | hot=%u tok in VRAM)\n",
               fc, fc / kv_vault.page_size, kv_vault.v_bits, kv_vault.page_size, ms, kv_vault.num_pages(),
               (unsigned long long)kv_vault.total_flushed_toks, kv_vault.vault_ram_mib(), kv_vault.hot_len);
        fflush(stdout);
    }

    // Called during step() right after p_attn Phase 0 writes q_rot & current K/V.
    // Returns recalled token count staged at [kv_vault.hot_limit .. kv_vault.hot_limit + rlen - 1].
    uint32_t kv_vault_recall_for_layer(int li, uint32_t n_q, uint32_t head_dim, bool do_refresh) {
        if (!kv_vault.has_vault_pages()) return 0u;
        int vi = (li >= 0 && li < (int)kv_vault.layer_to_vault.size()) ? kv_vault.layer_to_vault[li] : -1;
        if (vi < 0) return 0u;
        if (!do_refresh && kv_vault.recalled_len > 0u) { barrier(); return kv_vault.recalled_len; }

        // Read rotated Q [n_q * head_dim] from GPU -> CPU
        auto tr0 = std::chrono::steady_clock::now();
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        VkBufferCopy cq{0, 0, (VkDeviceSize)n_q * head_dim * 4ULL};
        vkCmdCopyBuffer(cmd, b_qrot.buf, kv_vault.b_q_rb.buf, 1, &cq);
        submit_and_wait();
        auto tr1 = std::chrono::steady_clock::now();

        uint32_t changed_mask = 0u;
        uint32_t rlen = kv_vault.select_and_stage_recall(pool, li, (const float*)kv_vault.b_q_rb.mapped, n_q, changed_mask);
        auto tr2 = std::chrono::steady_clock::now();

        begin_cmd();
        if (rlen > 0u && changed_mask != 0u) {
            const auto& vl = kv_vault.layers[vi];
            const uint32_t s4s = vl.s4_stride;
            for (uint32_t h = 0; h < vl.n_kv; ++h) {
                if ((changed_mask & (1u << h)) == 0u) continue;
                VkDeviceSize src_off = (VkDeviceSize)h * rlen * s4s * 4ULL;
                VkDeviceSize dst_off = ((VkDeviceSize)vl.kv_base_u32 + (VkDeviceSize)(h * vl.max_slots + kv_vault.hot_limit) * s4s) * 4ULL;
                VkDeviceSize sz      = (VkDeviceSize)rlen * s4s * 4ULL;
                VkBufferCopy cp{src_off, dst_off, sz};
                vkCmdCopyBuffer(cmd, kv_vault.b_stg_k.buf, b_kcache.buf, 1, &cp);
                vkCmdCopyBuffer(cmd, kv_vault.b_stg_v.buf, b_vcache.buf, 1, &cp);
            }
            VkMemoryBarrier tb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            tb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            tb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &tb, 0, nullptr, 0, nullptr);
        }
        auto tr3 = std::chrono::steady_clock::now();
        if (kv_vault.prof_recall) {
            kv_vault.prof_qsync_ms  += std::chrono::duration<double, std::milli>(tr1 - tr0).count();
            kv_vault.prof_score_ms  += std::chrono::duration<double, std::milli>(tr2 - tr1).count();
            kv_vault.prof_upload_ms += std::chrono::duration<double, std::milli>(tr3 - tr2).count();
            kv_vault.prof_calls++;
            if (kv_vault.prof_calls % (kv_vault.layers.size() * 16ULL) == 0ULL) {
                double n_toks = (double)kv_vault.prof_calls / (double)std::max<size_t>(1, kv_vault.layers.size());
                printf("[KV-VAULT PROF /refreshed_tok] qsync=%.2fms | exact_score=%.2fms | cmd_upload=%.2fms | tot=%.2fms (np=%u)\n",
                       kv_vault.prof_qsync_ms / n_toks, kv_vault.prof_score_ms / n_toks,
                       kv_vault.prof_upload_ms / n_toks,
                       (kv_vault.prof_qsync_ms + kv_vault.prof_score_ms + kv_vault.prof_upload_ms) / n_toks,
                       kv_vault.num_pages());
                fflush(stdout);
            }
        }
        return rlen;
    }
