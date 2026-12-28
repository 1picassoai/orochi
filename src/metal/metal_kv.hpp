#pragma once
// metal_kv.hpp — Isolated INT8 KV-Cache, SWA/Global Slot Indexing & Prefix Reuse Module
#include "metal_loader.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace orochi_metal {

struct MetalKVCache {
    id<MTLBuffer> kv_k_i8 = nil;
    id<MTLBuffer> kv_v_i8 = nil;
    id<MTLBuffer> kv_k_sc = nil;
    id<MTLBuffer> kv_v_sc = nil;

    std::vector<uint64_t> kv_off_i8;
    std::vector<uint64_t> kv_off_sc;
    std::vector<uint32_t> kv_max_slots;
    int max_ctx = 262144;    // logical max context (no artificial 8K cap!)
    int alloc_ctx = 16384;   // currently allocated global KV slots (grows dynamically 16K->32K->64K->128K->262K!)
    uint64_t total_kv_bytes = 0;

    // Stateful prefix tracking for zero-cost multi-turn KV reuse
    std::vector<int> cached_toks;

    bool alloc_buffers_for(MetalContext& mctx, const MetalModel& model, int target_alloc, bool preserve_existing) {
        const auto& C = model.cfg;
        const int L = C.num_hidden_layers;
        target_alloc = std::max(256, std::min(max_ctx, target_alloc));

        std::vector<uint64_t> new_off_i8((size_t)L);
        std::vector<uint64_t> new_off_sc((size_t)L);
        std::vector<uint32_t> new_max_slots((size_t)L);

        uint64_t tot_i8 = 0, tot_sc = 0;
        for (int li = 0; li < L; ++li) {
            const auto& LW = model.layers[li];
            uint32_t slots = LW.is_sliding
                           ? (uint32_t)(C.sliding_window + METAL_MAX_PF_B + 16)
                           : (uint32_t)target_alloc;
            new_max_slots[li] = slots;
            new_off_i8[li] = tot_i8;
            new_off_sc[li] = tot_sc;
            tot_i8 += (uint64_t)LW.n_kv * (uint64_t)slots * (uint64_t)LW.head_dim;
            tot_sc += (uint64_t)LW.n_kv * (uint64_t)slots;
        }

        id<MTLBuffer> nk_i8 = mctx.alloc_shared(tot_i8);
        id<MTLBuffer> nv_i8 = mctx.alloc_shared(tot_i8);
        id<MTLBuffer> nk_sc = mctx.alloc_shared(tot_sc * sizeof(uint16_t));
        id<MTLBuffer> nv_sc = mctx.alloc_shared(tot_sc * sizeof(uint16_t));
        if (!nk_i8 || !nv_i8 || !nk_sc || !nv_sc) return false;

        if (preserve_existing && kv_k_i8 && kv_v_i8 && kv_k_sc && kv_v_sc) {
            const int8_t* ok = (const int8_t*)[kv_k_i8 contents];
            const int8_t* ov = (const int8_t*)[kv_v_i8 contents];
            const uint16_t* oks = (const uint16_t*)[kv_k_sc contents];
            const uint16_t* ovs = (const uint16_t*)[kv_v_sc contents];
            int8_t* dk = (int8_t*)[nk_i8 contents];
            int8_t* dv = (int8_t*)[nv_i8 contents];
            uint16_t* dks = (uint16_t*)[nk_sc contents];
            uint16_t* dvs = (uint16_t*)[nv_sc contents];

            for (int li = 0; li < L; ++li) {
                const auto& LW = model.layers[li];
                const uint32_t old_s = kv_max_slots[li];
                const uint32_t new_s = new_max_slots[li];
                const uint32_t copy_s = std::min(old_s, new_s);
                const uint64_t hd = (uint64_t)LW.head_dim;
                for (int kh = 0; kh < LW.n_kv; ++kh) {
                    uint64_t src_i8 = kv_off_i8[li] + (uint64_t)kh * (uint64_t)old_s * hd;
                    uint64_t dst_i8 = new_off_i8[li] + (uint64_t)kh * (uint64_t)new_s * hd;
                    std::memcpy(dk + dst_i8, ok + src_i8, (size_t)copy_s * (size_t)hd);
                    std::memcpy(dv + dst_i8, ov + src_i8, (size_t)copy_s * (size_t)hd);

                    uint64_t src_sc = kv_off_sc[li] + (uint64_t)kh * (uint64_t)old_s;
                    uint64_t dst_sc = new_off_sc[li] + (uint64_t)kh * (uint64_t)new_s;
                    std::memcpy(dks + dst_sc, oks + src_sc, (size_t)copy_s * sizeof(uint16_t));
                    std::memcpy(dvs + dst_sc, ovs + src_sc, (size_t)copy_s * sizeof(uint16_t));
                }
            }
        }

        kv_k_i8 = nk_i8;
        kv_v_i8 = nv_i8;
        kv_k_sc = nk_sc;
        kv_v_sc = nv_sc;
        kv_off_i8 = std::move(new_off_i8);
        kv_off_sc = std::move(new_off_sc);
        kv_max_slots = std::move(new_max_slots);
        alloc_ctx = target_alloc;
        total_kv_bytes = tot_i8 * 2ULL + tot_sc * 4ULL;
        return true;
    }

    bool init(MetalContext& mctx, const MetalModel& model, int ctx_limit = 262144) {
        max_ctx = std::max(256, ctx_limit);
        // Demand-growing KV on Apple Silicon UMA: start lean (16K on <=16GB Macs, 64K on 24GB+)
        // so Metal never over-wires 1.7 GiB of unused KV pages upfront, while growing seamlessly to max_ctx (262K)!
        const uint64_t ws = (uint64_t)[mctx.device recommendedMaxWorkingSetSize];
        int init_alloc = (ws > 0 && ws <= (14ULL << 30)) ? std::min(max_ctx, 16384) : std::min(max_ctx, 65536);
        if (!alloc_buffers_for(mctx, model, init_alloc, false)) return false;

        cached_toks.clear();
        cached_toks.reserve((size_t)std::min(max_ctx, 32768));

        printf("[OROCHI METAL KV] Unified INT8 KV-Cache ready: ctx=%d (dynamic alloc=%d -> %.1f MiB | %.2f GiB total GPU!)\n",
               max_ctx, alloc_ctx, (double)total_kv_bytes / 1048576.0,
               (double)(model.total_gpu_bytes + total_kv_bytes) / 1073741824.0);
        fflush(stdout);
        return true;
    }

    bool ensure_capacity(MetalContext& mctx, const MetalModel& model, int needed_tokens) {
        if (needed_tokens <= alloc_ctx || alloc_ctx >= max_ctx) return true;
        int target = alloc_ctx;
        while (target < needed_tokens && target < max_ctx) {
            target = std::min(max_ctx, target * 2);
        }
        int prev_alloc = alloc_ctx;
        if (!alloc_buffers_for(mctx, model, target, true)) return false;
        printf("[OROCHI METAL KV] Grew dynamic INT8 KV-Cache: %d -> %d slots (%.1f MiB, max=%d)\n",
               prev_alloc, alloc_ctx, (double)total_kv_bytes / 1048576.0, max_ctx);
        fflush(stdout);
        return true;
    }

    int common_prefix_len(const std::vector<int>& ids) const {
        if (ids.empty()) return 0;
        int lim = std::min((int)cached_toks.size(), (int)ids.size() - 1);
        int prefix = 0;
        while (prefix < lim && cached_toks[prefix] == ids[prefix]) prefix++;
        return prefix;
    }

    void assign_prefix(const std::vector<int>& ids, size_t count) {
        size_t n = std::min(count, ids.size());
        cached_toks.assign(ids.begin(), ids.begin() + (ptrdiff_t)n);
    }

    void truncate(size_t n) {
        if (n < cached_toks.size()) cached_toks.resize(n);
    }

    void push(int tok) {
        cached_toks.push_back(tok);
    }

    void reset() {
        cached_toks.clear();
    }
};

} // namespace orochi_metal
