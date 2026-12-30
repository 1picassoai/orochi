#pragma once
// kv_layout.hpp — Backend-Agnostic Multi-Slot 4-bit S4 KV-Cache Partition & 2-Slab Guard Planner
// Pure C++17: ZERO Vulkan / Metal dependencies (directly unit-testable).
// Partitions per-layer 4-bit S4 KV buffers across N concurrent slots:
//   slot_offset_u32(li, slot_id) = layer_base_u32[li] + slot_id * slot_layer_stride_u32[li]
// Automatically splits layers across 2 slabs (b_kcache[2] / b_vcache[2]) whenever single-slab
// size exceeds maxStorageBufferRange - 64 MiB.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace orochi {

struct KvLayerSpec {
    bool     is_linear       = false;
    int      head_dim        = 128;
    int      n_kv            = 8;
    uint32_t per_slot_tokens = 4096;
};

struct KvLayoutPlan {
    static constexpr int MAX_KV_SLABS = 2;
    static constexpr uint64_t SLAB_GUARD_MARGIN = 64ULL << 20; // 64 MiB safety margin under maxStorageBufferRange

    int                   num_slots = 1;
    int                   num_slabs = 1;
    uint64_t              max_slab_bytes = 0;
    uint64_t              slab_u32[MAX_KV_SLABS]   = {0, 0};
    uint64_t              slab_bytes[MAX_KV_SLABS] = {256, 0};
    uint64_t              total_kv_bytes           = 512; // K + V across all slabs
    bool                  fits                     = true;

    std::vector<int>      layer_slab;            // [L] 0 or 1
    std::vector<uint32_t> layer_base_u32;        // [L] starting uint32 index in layer's slab
    std::vector<uint32_t> layer_max_slots;       // [L] tokens per user slot in this layer
    std::vector<uint32_t> slot_layer_stride_u32; // [L] uint32 stride between adjacent user slots

    inline uint32_t slot_base_u32(int li, int slot_id) const {
        return layer_base_u32[(size_t)li] + (uint32_t)slot_id * slot_layer_stride_u32[(size_t)li];
    }
};

inline uint64_t compute_kv_max_slab_bytes(uint64_t max_storage_buffer_range) {
    constexpr uint64_t kMargin = KvLayoutPlan::SLAB_GUARD_MARGIN;
    // Cap at 4 GiB - 64 MiB so uint32 element indices (bytes / 4) stay strictly < 2^30.
    constexpr uint64_t kU32Cap = (4ULL << 30) - kMargin;
    uint64_t safe_rng = (max_storage_buffer_range > (128ULL << 20))
                      ? (max_storage_buffer_range - kMargin)
                      : max_storage_buffer_range;
    return std::min<uint64_t>(safe_rng, kU32Cap);
}

inline KvLayoutPlan plan_multi_slot_kv_layout(
    const std::vector<KvLayerSpec>& layers,
    int num_slots,
    uint64_t max_storage_buffer_range,
    int max_slabs = KvLayoutPlan::MAX_KV_SLABS,
    bool kv_int8 = false) {
    KvLayoutPlan plan{};
    plan.num_slots      = std::max(1, num_slots);
    plan.max_slab_bytes = compute_kv_max_slab_bytes(max_storage_buffer_range);
    const int slab_lim  = std::clamp(max_slabs, 1, KvLayoutPlan::MAX_KV_SLABS);

    const size_t L = layers.size();
    plan.layer_slab.assign(L, 0);
    plan.layer_base_u32.assign(L, 0u);
    plan.layer_max_slots.assign(L, 0u);
    plan.slot_layer_stride_u32.assign(L, 0u);

    int cur_slab = 0;
    for (size_t li = 0; li < L; ++li) {
        const auto& ls = layers[li];
        if (ls.is_linear) continue;
        const uint64_t hs = kv_int8
            ? (uint64_t)((ls.head_dim / 4) + (ls.head_dim / 64))
            : (uint64_t)((ls.head_dim / 8) + (ls.head_dim / 64));
        const uint64_t slot_stride_u32 = (uint64_t)ls.n_kv * (uint64_t)ls.per_slot_tokens * hs;
        const uint64_t layer_tot_u32   = slot_stride_u32 * (uint64_t)plan.num_slots;

        if (cur_slab + 1 < slab_lim &&
            plan.slab_u32[cur_slab] > 0 &&
            (plan.slab_u32[cur_slab] + layer_tot_u32) * 4ULL > plan.max_slab_bytes) {
            cur_slab++;
        }
        if ((plan.slab_u32[cur_slab] + layer_tot_u32) * 4ULL > plan.max_slab_bytes) {
            plan.fits = false;
        }
        plan.layer_slab[li]            = cur_slab;
        plan.layer_base_u32[li]        = (uint32_t)plan.slab_u32[cur_slab];
        plan.layer_max_slots[li]       = ls.per_slot_tokens;
        plan.slot_layer_stride_u32[li] = (uint32_t)slot_stride_u32;
        plan.slab_u32[cur_slab]       += layer_tot_u32;
    }

    plan.num_slabs     = (plan.slab_u32[1] > 0) ? 2 : 1;
    plan.slab_bytes[0] = std::max<uint64_t>(256ULL, plan.slab_u32[0] * 4ULL);
    plan.slab_bytes[1] = (plan.slab_u32[1] > 0) ? (plan.slab_u32[1] * 4ULL) : 0ULL;
    plan.total_kv_bytes = std::max<uint64_t>(512ULL, (plan.slab_u32[0] + plan.slab_u32[1]) * 4ULL * 2ULL);
    return plan;
}

} // namespace orochi
