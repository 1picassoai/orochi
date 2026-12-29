#pragma once
// ============================================================================
// qwen4_vk_backend.hpp — Pure Vulkan 1.2 Compute Backend + 16 GB VRAM Budgeted
//                        BF16 & Block-32 S4 Hot-Expert Cache for
//                        Qwen/Qwen3.8-Flash-Next (180B)
//
// Zero CUDA · Zero Python · Pure Vulkan 1.2 Core (GLSL 450 + Subgroup Arithmetic)
//
// Supported weight formats:
//   - Raw BF16 (2 bytes/weight, 2 weights per uint32) for sensitive/routing projections
//     or full-BF16 reference mode.
//   - OROCHI Native Block-32 S4 (5 uint32 = 20 bytes per 32 weights, 5.0 bits/weight,
//     4-byte aligned): shrinks dense backbone (~7.9 GiB -> ~2.2 GiB) and expert slots
//     (9,830,400 B -> 3,072,000 B, exact 3.2x smaller), fitting ~3,900-4,200 hot experts
//     directly inside a 16 GB consumer GPU!
//
// Memory budget enforcement:
//   - GpuHotExpertCache fills remaining VRAM up to a strict budget cap
//       min(total_vram - 1.5 GiB, 14.8 GiB)
//     so active VRAM on a 16 GB GPU NEVER exceeds 15.2 GiB.
// ============================================================================

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__has_include)
#  if __has_include("embedded_spv.hpp")
#    include "embedded_spv.hpp"
#  endif
#endif

extern const unsigned char qwen4_gemv_bf16_spv[];
extern const unsigned int  qwen4_gemv_bf16_spv_len;
extern const unsigned char qwen4_gemv_s4_spv[];
extern const unsigned int  qwen4_gemv_s4_spv_len;
extern const unsigned char qwen4_gemm_s4_spv[];
extern const unsigned int  qwen4_gemm_s4_spv_len;
extern const unsigned char qwen4_ops_spv[];
extern const unsigned int  qwen4_ops_spv_len;
extern const unsigned char qwen4_qsa_splitk_spv[];
extern const unsigned int  qwen4_qsa_splitk_spv_len;
extern const unsigned char qwen4_qsa_s4_splitk_spv[];
extern const unsigned int  qwen4_qsa_s4_splitk_spv_len;

namespace orochi::qwen4 {

#define QWEN4_VK_CHECK(expr)                                                                   \
    do {                                                                                       \
        VkResult _vk_res = (expr);                                                             \
        if (_vk_res != VK_SUCCESS) {                                                           \
            std::fprintf(stderr, "[QWEN4 VK ERR] %s failed with VkResult=%d at %s:%d\n",       \
                         #expr, (int)_vk_res, __FILE__, __LINE__);                             \
            std::abort();                                                                      \
        }                                                                                      \
    } while (0)

// ============================================================================
// Model Dimensions (defaults match Qwen/Qwen3.8-Flash-Next 180B qwen4_exp_text)
// ============================================================================
struct Qwen4ModelDims {
    uint32_t num_layers         = 48;
    uint32_t num_linear_layers  = 36;
    uint32_t num_attn_layers    = 12;
    uint32_t hidden_size        = 2560;
    uint32_t vocab_size         = 248320;

    // Hyper-Connections
    uint32_t hc_count           = 4;
    uint32_t hc_lowrank         = 320;

    // Linear Attention (Gated DeltaNet)
    uint32_t lin_num_k_heads    = 16;
    uint32_t lin_num_v_heads    = 48;
    uint32_t lin_head_dim       = 128;
    uint32_t lin_conv_kernel    = 4;
    uint32_t lin_gate_act_mode  = 0;       // 0 = sigmoid (Qwen3.8-Flash-Next), 1 = silu

    // Full / QSA Attention
    uint32_t attn_num_q_heads   = 24;
    uint32_t attn_num_kv_heads  = 2;
    uint32_t attn_head_dim      = 256;
    uint32_t attn_rotary_dim    = 64;
    float    rope_theta         = 10000000.0f;
    float    rms_norm_eps       = 1e-6f;
    uint32_t qsa_max_indices    = 2048;

    // Sparse MoE
    uint32_t num_experts        = 512;
    uint32_t top_k              = 10;
    uint32_t moe_inter          = 640;     // gate_up [1280, 2560], down [2560, 640]
    uint32_t shared_inter       = 640;     // shared_expert intermediate size
    bool     norm_topk_prob     = true;

    uint32_t hc_hidden_size() const { return hc_count * hidden_size; }
    uint32_t lin_key_dim()    const { return lin_num_k_heads * lin_head_dim; }
    uint32_t lin_val_dim()    const { return lin_num_v_heads * lin_head_dim; }
    uint32_t lin_conv_dim()   const { return lin_key_dim() * 2u + lin_val_dim(); }
    uint32_t attn_q_dim()     const { return attn_num_q_heads * attn_head_dim; }
    uint32_t attn_kv_dim()    const { return attn_num_kv_heads * attn_head_dim; }

    // Exact BF16 expert footprint: (2 * moe_inter * hidden_size + hidden_size * moe_inter) * 2
    // Default: (1280 * 2560 + 2560 * 640) * 2 = 9,830,400 bytes (9.375 MiB)
    uint64_t expert_gate_up_bytes() const {
        return (uint64_t)(2u * moe_inter) * hidden_size * 2ULL;
    }
    uint64_t expert_down_bytes() const {
        return (uint64_t)hidden_size * moe_inter * 2ULL;
    }
    uint64_t expert_slot_bytes() const {
        return expert_gate_up_bytes() + expert_down_bytes();
    }

    // Exact Block-32 S4 footprint: 5 uint32 (20 bytes) per 32 weights along K
    // Default: gate_up = 1280 * (2560/32) * 20 = 2,048,000 B
    //          down    = 2560 * (640/32)  * 20 = 1,024,000 B
    //          total   = 3,072,000 B (2.93 MiB)
    static inline uint64_t s4_matrix_bytes(uint32_t M, uint32_t K) {
        return (uint64_t)M * (uint64_t)(K >> 5u) * 20ULL;
    }
    static inline uint64_t s4_matrix_u32s(uint32_t M, uint32_t K) {
        return (uint64_t)M * (uint64_t)(K >> 5u) * 5ULL;
    }
    uint64_t expert_gate_up_bytes_s4() const {
        return s4_matrix_bytes(2u * moe_inter, hidden_size);
    }
    uint64_t expert_down_bytes_s4() const {
        return s4_matrix_bytes(hidden_size, moe_inter);
    }
    uint64_t expert_slot_bytes_s4() const {
        return expert_gate_up_bytes_s4() + expert_down_bytes_s4();
    }
};

// ============================================================================
// Vulkan Buffer & Weight Handle Types
// ============================================================================
struct VkBuf {
    VkBuffer       buf             = VK_NULL_HANDLE;
    VkDeviceMemory mem             = VK_NULL_HANDLE;
    VkDeviceSize   size            = 0;
    VkDeviceSize   alloc_size      = 0;
    void*          mapped          = nullptr;
    bool           is_device_local = false;
};

struct WeightRef {
    uint32_t slab_idx = 0;       // index into backbone_slabs_ (or dedicated lm_head)
    uint32_t u32_off  = 0;       // offset in uint32 units
    uint32_t M        = 0;       // rows
    uint32_t K        = 0;       // cols (even for BF16, multiple of 32 for S4)
    bool     is_lm    = false;   // true if stored in dedicated lm_head buffer
    bool     is_s4    = false;   // true if Block-32 S4 (20 B / 32 weights)

    bool valid() const { return M > 0 && K > 0; }
    uint64_t byte_size() const {
        return is_s4
            ? Qwen4ModelDims::s4_matrix_bytes(M, K)
            : ((uint64_t)M * (uint64_t)K * 2ULL);
    }
    uint64_t u32_size() const { return byte_size() >> 2u; }
};

struct HcWeights {
    uint32_t  norm_off_f32 = 0;  // [hc_count * hidden_size] FP32 in b_misc_
    WeightRef mix_down;          // [hc_lowrank, hc_count * hidden_size] BF16
    WeightRef mix_up;            // [hc_count * hidden_size, hc_lowrank] BF16
    WeightRef block_inject;      // [hc_count, hc_count * hidden_size] BF16 (unused for final mixer)
};

struct LayerWeights {
    bool      is_linear     = true;
    uint32_t  sub_idx       = 0; // 0..35 for linear_attention, 0..11 for full_attention

    HcWeights attn_hc;
    HcWeights mlp_hc;

    // DeltaNet (valid when is_linear == true)
    WeightRef in_proj_qkv;       // [10240, 2560]
    WeightRef in_proj_z;         // [6144, 2560]
    WeightRef in_proj_ab;        // [96, 2560] stacked [in_proj_a(48,2560); in_proj_b(48,2560)]
    WeightRef out_proj;          // [2560, 6144]
    uint32_t  conv_w_off_f32     = 0; // [10240, 4] FP32 in b_misc_
    uint32_t  deltanet_misc_off  = 0; // [A_log(48), dt_bias(48), norm_w(128)] FP32 in b_misc_

    // QSA Full Attention (valid when is_linear == false)
    WeightRef q_proj;            // [12288, 2560] (24 heads x [Q(256), gate(256)])
    WeightRef kv_proj;           // [1024, 2560] stacked [k_proj(512,2560); v_proj(512,2560)]
    WeightRef o_proj;            // [2560, 6144]
    uint32_t  qk_norm_off_f32    = 0; // [q_norm(256), k_norm(256)] FP32 in b_misc_

    // Sparse MoE dense components
    WeightRef router_gate;       // [512, 2560]
    WeightRef shared_gate_up;    // [2 * shared_inter, 2560] stacked [gate_proj; up_proj]
    WeightRef shared_down;       // [2560, shared_inter]
    WeightRef shared_gate_proj;  // [1, 2560]
};

struct VramReport {
    double total_hw_gib     = 0.0;
    double budget_cap_gib   = 0.0;
    double backbone_gib     = 0.0;
    double lm_head_gib      = 0.0;
    double kv_cache_gib     = 0.0;
    double deltanet_gib     = 0.0;
    double scratch_misc_gib = 0.0;
    double hot_experts_gib  = 0.0;
    double total_used_gib   = 0.0;
    uint32_t hot_expert_slots = 0;
    uint32_t max_ctx          = 0;
    bool     use_s4_experts   = false;
    bool     use_s4_kv        = false;
};

// ============================================================================
// Push Constant Structs (must match qwen4_gemv_bf16.comp & qwen4_ops.comp)
// ============================================================================
struct GemvPushConstants {
    uint32_t M;
    uint32_t K;
    uint32_t w_u32_offset;
    uint32_t mode;
    float    scale;
};
static_assert(sizeof(GemvPushConstants) == 20, "GemvPushConstants layout mismatch");

struct GemmPushConstants {
    uint32_t M;
    uint32_t K;
    uint32_t B;
    uint32_t w_u32_offset;
    uint32_t x_f32_offset;
    uint32_t y_f32_offset;
    uint32_t mode;
    float    scale;
};
static_assert(sizeof(GemmPushConstants) == 32, "GemmPushConstants layout mismatch");

struct OpsPushConstants {
    uint32_t op;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    float    f0;
    float    f1;
};
static_assert(sizeof(OpsPushConstants) == 28, "OpsPushConstants layout mismatch");

// ============================================================================
// GpuHotExpertCache — Budgeted BF16 Hot-Expert VRAM Cache (~850 slots on 16 GB)
// ============================================================================
class GpuHotExpertCache {
public:
    static constexpr uint32_t EMPTY_KEY = 0xFFFFFFFFu;

    static inline uint32_t make_key(uint32_t layer, uint32_t expert_id) {
        return (layer << 10u) | (expert_id & 0x3FFu);
    }

    struct SlotLoc {
        uint32_t slab_idx      = 0;
        uint32_t gate_up_u32   = 0;
        uint32_t down_u32      = 0;
        VkDeviceSize byte_off  = 0;
    };

    void init_metadata(uint32_t num_layers, uint32_t num_experts,
                       uint64_t gate_up_bytes, uint64_t down_bytes,
                       const std::vector<VkBuf>& slabs, uint32_t slots_per_slab,
                       uint32_t total_slots, bool is_s4 = false) {
        num_layers_     = num_layers;
        num_experts_    = num_experts;
        gate_up_bytes_  = gate_up_bytes;
        down_bytes_     = down_bytes;
        slot_bytes_     = gate_up_bytes + down_bytes;
        gate_up_u32_sz_ = (uint32_t)(gate_up_bytes >> 2u);
        slot_u32_sz_    = (uint32_t)(slot_bytes_ >> 2u);
        slabs_          = slabs;
        slots_per_slab_ = slots_per_slab;
        capacity_       = total_slots;
        is_s4_          = is_s4;

        used_slots_ = 0;
        tick_       = 0;
        hits_       = 0;
        misses_     = 0;
        evictions_  = 0;

        key_to_slot_.assign((size_t)num_layers * num_experts, -1);
        slot_key_.assign(capacity_, EMPTY_KEY);
        slot_last_tick_.assign(capacity_, 0);
        slot_freq_.assign(capacity_, 0);
        slot_pinned_.assign(capacity_, 0);
    }

    void reset_entries() {
        std::fill(key_to_slot_.begin(), key_to_slot_.end(), -1);
        std::fill(slot_key_.begin(), slot_key_.end(), EMPTY_KEY);
        std::fill(slot_last_tick_.begin(), slot_last_tick_.end(), 0);
        std::fill(slot_freq_.begin(), slot_freq_.end(), 0);
        std::fill(slot_pinned_.begin(), slot_pinned_.end(), 0);
        used_slots_ = 0;
        tick_       = 0;
        hits_       = 0;
        misses_     = 0;
        evictions_  = 0;
    }

    int32_t peek(uint32_t layer, uint32_t expert_id) const {
        if (layer >= num_layers_ || expert_id >= num_experts_) return -1;
        return key_to_slot_[(size_t)layer * num_experts_ + expert_id];
    }

    // O(1) lookup with hybrid LFU/LRU touch
    int32_t lookup(uint32_t layer, uint32_t expert_id) {
        if (capacity_ == 0 || layer >= num_layers_ || expert_id >= num_experts_) {
            ++misses_;
            return -1;
        }
        int32_t slot = key_to_slot_[(size_t)layer * num_experts_ + expert_id];
        ++tick_;
        if ((tick_ & 0x7FFFFULL) == 0ULL) {
            decay_frequencies();
        }
        if (slot >= 0) {
            ++hits_;
            slot_last_tick_[slot] = tick_;
            if (slot_freq_[slot] < 0xFFFFFFFEu) ++slot_freq_[slot];
            return slot;
        }
        ++misses_;
        return -1;
    }

    // Allocate a free slot or evict lowest-priority (LFU + LRU) unpinned victim
    int32_t allocate_or_evict(uint32_t layer, uint32_t expert_id) {
        if (capacity_ == 0 || layer >= num_layers_ || expert_id >= num_experts_) return -1;
        int32_t existing = key_to_slot_[(size_t)layer * num_experts_ + expert_id];
        if (existing >= 0) {
            slot_last_tick_[existing] = ++tick_;
            if (slot_freq_[existing] < 0xFFFFFFFEu) ++slot_freq_[existing];
            return existing;
        }

        uint32_t chosen = 0;
        if (used_slots_ < capacity_) {
            chosen = used_slots_++;
        } else {
            // Hybrid LFU + LRU victim selection (fast linear scan over <= ~1000 slots: <1 us)
            uint64_t best_score = std::numeric_limits<uint64_t>::max();
            bool found = false;
            for (uint32_t s = 0; s < capacity_; ++s) {
                if (slot_pinned_[s]) continue;
                uint64_t age = (tick_ > slot_last_tick_[s]) ? (tick_ - slot_last_tick_[s]) : 0ULL;
                // Higher frequency strongly protects globally hot experts across all 48 layers
                // (1 full B=128 pass is 61,440 ticks, so freq must outweigh single-pass age!)
                uint64_t freq_bonus = (uint64_t)slot_freq_[s] * 4096ULL;
                uint64_t recency    = (age < 1000000ULL) ? (1000000ULL - age) : 0ULL;
                uint64_t score      = freq_bonus + (recency >> 6u);
                if (score < best_score) {
                    best_score = score;
                    chosen = s;
                    found = true;
                }
            }
            if (!found) return -1;

            uint32_t old_key = slot_key_[chosen];
            if (old_key != EMPTY_KEY) {
                uint32_t old_l = old_key >> 10u;
                uint32_t old_e = old_key & 0x3FFu;
                if (old_l < num_layers_ && old_e < num_experts_) {
                    key_to_slot_[(size_t)old_l * num_experts_ + old_e] = -1;
                }
                ++evictions_;
            }
        }

        uint32_t new_key = make_key(layer, expert_id);
        slot_key_[chosen]       = new_key;
        slot_last_tick_[chosen] = ++tick_;
        slot_freq_[chosen]      = 1u;
        slot_pinned_[chosen]    = 0u;
        key_to_slot_[(size_t)layer * num_experts_ + expert_id] = (int32_t)chosen;
        return (int32_t)chosen;
    }

    void set_pinned(int32_t slot, bool pinned) {
        if (slot >= 0 && (uint32_t)slot < capacity_) {
            slot_pinned_[slot] = pinned ? 1u : 0u;
        }
    }

    SlotLoc slot_location(int32_t slot) const {
        SlotLoc loc{};
        uint32_t s = (uint32_t)slot;
        loc.slab_idx    = s / slots_per_slab_;
        uint32_t local  = s % slots_per_slab_;
        loc.gate_up_u32 = local * slot_u32_sz_;
        loc.down_u32    = loc.gate_up_u32 + gate_up_u32_sz_;
        loc.byte_off    = (VkDeviceSize)local * slot_bytes_;
        return loc;
    }

    const std::vector<VkBuf>& slabs() const { return slabs_; }
    uint32_t capacity()        const { return capacity_; }
    uint32_t used_slots()      const { return used_slots_; }
    uint64_t slot_bytes()      const { return slot_bytes_; }
    uint64_t gate_up_bytes()   const { return gate_up_bytes_; }
    uint64_t down_bytes()      const { return down_bytes_; }
    bool     is_s4()           const { return is_s4_; }
    uint64_t total_vram_bytes() const {
        uint64_t tot = 0;
        for (const auto& b : slabs_) tot += (b.alloc_size ? b.alloc_size : b.size);
        return tot;
    }
    uint64_t hits()      const { return hits_; }
    uint64_t misses()    const { return misses_; }
    uint64_t evictions() const { return evictions_; }
    double   hit_rate()  const {
        uint64_t tot = hits_ + misses_;
        return tot ? (double)hits_ / (double)tot : 0.0;
    }

private:
    void decay_frequencies() {
        for (uint32_t& f : slot_freq_) {
            f = (f + 1u) >> 1u;
        }
    }

    uint32_t num_layers_     = 0;
    uint32_t num_experts_    = 0;
    uint64_t gate_up_bytes_  = 0;
    uint64_t down_bytes_     = 0;
    uint64_t slot_bytes_     = 0;
    uint32_t gate_up_u32_sz_ = 0;
    uint32_t slot_u32_sz_    = 0;
    uint32_t slots_per_slab_ = 1;
    uint32_t capacity_       = 0;
    uint32_t used_slots_     = 0;
    bool     is_s4_          = false;

    uint64_t tick_      = 0;
    uint64_t hits_      = 0;
    uint64_t misses_    = 0;
    uint64_t evictions_ = 0;

    std::vector<VkBuf>    slabs_;
    std::vector<int32_t>  key_to_slot_;
    std::vector<uint32_t> slot_key_;
    std::vector<uint64_t> slot_last_tick_;
    std::vector<uint32_t> slot_freq_;
    std::vector<uint8_t>  slot_pinned_;
};

// ============================================================================
// Qwen4VkBackend — Self-Contained Pure Vulkan 1.2 Backend for Qwen4-Exp 180B
// ============================================================================
class Qwen4VkBackend {
public:
    static constexpr uint32_t MAX_PREFILL_B        = 128u;
    static constexpr uint32_t QSA_IDX_STRIDE       = 4096u;
    static constexpr uint32_t ROUTER_TOK_STRIDE    = 32u;
    static constexpr uint32_t QSA_MAX_SPLIT_K      = 32u;
    static constexpr uint32_t QSA_SPLIT_SLOTS      = 8u;
    static constexpr uint64_t ROUTER_RB_HALF_BYTES = (uint64_t)MAX_PREFILL_B * (uint64_t)ROUTER_TOK_STRIDE * 4ULL;
    static_assert(MAX_PREFILL_B <= 256u, "tok_idx field in QSA push constants is 8-bit (0..255)");
    static_assert(QSA_IDX_STRIDE <= 65535u, "num_indices field in QSA push constants is 16-bit");

    Qwen4VkBackend() = default;
    ~Qwen4VkBackend() { shutdown(); }

    Qwen4VkBackend(const Qwen4VkBackend&) = delete;
    Qwen4VkBackend& operator=(const Qwen4VkBackend&) = delete;

    // ------------------------------------------------------------------------
    // 1. Initialize Vulkan 1.2 device, queue, command pool, pipelines
    //    (does not allocate model weight slabs until finalize_allocations())
    // ------------------------------------------------------------------------
    bool init(const Qwen4ModelDims& dims, uint32_t max_ctx = 4096,
              uint64_t vram_cap_override = 0, bool use_s4_experts = false) {
        shutdown();
        dims_              = dims;
        max_ctx_           = std::max<uint32_t>(max_ctx, 1u);
        vram_cap_override_ = vram_cap_override;
        use_s4_experts_    = use_s4_experts;
        use_s4_kv_         = (max_ctx_ > 32768u);
        use_legacy_qsa_    = false;
        qsa_split_k_override_ = 0u;
        if (const char* s4kv = std::getenv("OROCHI_QWEN4_KV_S4")) {
            use_s4_kv_ = (std::atoi(s4kv) != 0);
        }
        if (const char* leg = std::getenv("OROCHI_QSA_LEGACY")) {
            if (std::atoi(leg) != 0) use_legacy_qsa_ = true;
        }
        if (use_s4_kv_) {
            use_legacy_qsa_ = false;
        }
        if (const char* sk = std::getenv("OROCHI_QSA_SPLIT_K")) {
            int v = std::atoi(sk);
            if (v > 0) qsa_split_k_override_ = (uint32_t)v;
        }

        if (use_s4_experts_ && ((dims_.hidden_size & 31u) != 0u || (dims_.moe_inter & 31u) != 0u)) {
            std::fprintf(stderr, "[QWEN4 VK ERR] S4 experts require hidden_size (%u) & moe_inter (%u) divisible by 32\n",
                         dims_.hidden_size, dims_.moe_inter);
            return false;
        }

        if (!init_vulkan_device()) return false;
        if (!create_pipelines())   return false;

        // Compute safe per-SSBO slab ceiling (strictly <= maxStorageBufferRange and <= 1.9 GiB)
        const uint64_t max_ssbo_cap = 1920ULL * 1024ULL * 1024ULL;
        max_slab_bytes_ = std::min<uint64_t>(max_storage_buffer_range_, max_ssbo_cap);
        max_slab_bytes_ = (max_slab_bytes_ & ~255ULL);
        if (max_slab_bytes_ < (256ULL << 20)) {
            std::fprintf(stderr, "[QWEN4 VK ERR] maxStorageBufferRange too small (%llu B)\n",
                         (unsigned long long)max_storage_buffer_range_);
            return false;
        }

        // Start planning backbone slab 0
        planned_slab_bytes_.clear();
        planned_slab_bytes_.push_back(0ULL);
        planned_lm_bytes_   = 0ULL;
        planned_misc_f32_   = 0u;
        finalized_          = false;
        return true;
    }

    // ------------------------------------------------------------------------
    // 2. Plan dense backbone, LM head, and misc FP32 allocations before finalize
    // ------------------------------------------------------------------------
    WeightRef alloc_backbone_weight(uint32_t M, uint32_t K) {
        if ((K & 1u) != 0u) {
            std::fprintf(stderr, "[QWEN4 VK ERR] BF16 GEMV requires even K, got %u\n", K);
            std::abort();
        }
        uint64_t bytes = (uint64_t)M * (uint64_t)K * 2ULL;
        uint64_t aligned_cur = align_up(planned_slab_bytes_.back(), 16ULL);
        if (aligned_cur + bytes > max_slab_bytes_) {
            planned_slab_bytes_.push_back(0ULL);
            aligned_cur = 0ULL;
        }
        WeightRef ref{};
        ref.slab_idx = (uint32_t)(planned_slab_bytes_.size() - 1u);
        ref.u32_off  = (uint32_t)(aligned_cur >> 2u);
        ref.M        = M;
        ref.K        = K;
        ref.is_lm    = false;
        ref.is_s4    = false;
        planned_slab_bytes_.back() = aligned_cur + bytes;
        return ref;
    }

    WeightRef alloc_backbone_weight_s4(uint32_t M, uint32_t K) {
        if ((K & 31u) != 0u) {
            std::fprintf(stderr, "[QWEN4 VK ERR] Block-32 S4 GEMV requires K divisible by 32, got %u\n", K);
            std::abort();
        }
        uint64_t bytes = Qwen4ModelDims::s4_matrix_bytes(M, K);
        uint64_t aligned_cur = align_up(planned_slab_bytes_.back(), 16ULL);
        if (aligned_cur + bytes > max_slab_bytes_) {
            planned_slab_bytes_.push_back(0ULL);
            aligned_cur = 0ULL;
        }
        WeightRef ref{};
        ref.slab_idx = (uint32_t)(planned_slab_bytes_.size() - 1u);
        ref.u32_off  = (uint32_t)(aligned_cur >> 2u);
        ref.M        = M;
        ref.K        = K;
        ref.is_lm    = false;
        ref.is_s4    = true;
        planned_slab_bytes_.back() = aligned_cur + bytes;
        return ref;
    }

    WeightRef alloc_lm_head(uint32_t vocab_size, uint32_t hidden_size) {
        planned_lm_bytes_ = (uint64_t)vocab_size * (uint64_t)hidden_size * 2ULL;
        WeightRef ref{};
        ref.slab_idx = 0;
        ref.u32_off  = 0;
        ref.M        = vocab_size;
        ref.K        = hidden_size;
        ref.is_lm    = true;
        ref.is_s4    = false;
        return ref;
    }

    WeightRef alloc_lm_head_s4(uint32_t vocab_size, uint32_t hidden_size) {
        if ((hidden_size & 31u) != 0u) {
            std::fprintf(stderr, "[QWEN4 VK ERR] Block-32 S4 LM head requires hidden_size divisible by 32, got %u\n",
                         hidden_size);
            std::abort();
        }
        planned_lm_bytes_ = Qwen4ModelDims::s4_matrix_bytes(vocab_size, hidden_size);
        WeightRef ref{};
        ref.slab_idx = 0;
        ref.u32_off  = 0;
        ref.M        = vocab_size;
        ref.K        = hidden_size;
        ref.is_lm    = true;
        ref.is_s4    = true;
        return ref;
    }

    uint32_t alloc_misc_f32(uint32_t count) {
        uint32_t off = (uint32_t)align_up(planned_misc_f32_, 4ULL);
        planned_misc_f32_ = off + count;
        return off;
    }

    // ------------------------------------------------------------------------
    // 3. Commit all VRAM allocations & size GpuHotExpertCache strictly within
    //    min(total_vram - 1.5 GiB, 14.8 GiB) so active VRAM <= 15.2 GiB!
    // ------------------------------------------------------------------------
    bool finalize_allocations() {
        if (finalized_) return true;

        const VkBufferUsageFlags ssbo_dst =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        const VkBufferUsageFlags ssbo_rw =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

        const uint64_t exp_gu_bytes   = use_s4_experts_ ? dims_.expert_gate_up_bytes_s4() : dims_.expert_gate_up_bytes();
        const uint64_t exp_dn_bytes   = use_s4_experts_ ? dims_.expert_down_bytes_s4()    : dims_.expert_down_bytes();
        const uint64_t exp_slot_bytes = exp_gu_bytes + exp_dn_bytes;

        // 3a. Reusable staging buffers (64 MiB host-pinned upload + host-cached readback)
        b_stg_up_ = make_host_pinned_buf(64ULL << 20, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        // Expert upload staging buffer (exact 1 expert slot, host-pinned for zero-alloc DMA)
        b_exp_stg_ = make_host_pinned_buf(
            std::max<uint64_t>(exp_slot_bytes, 4096ULL),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        // Host-cached readback buffer (large enough for logits & fast 32 MiB chunked state snapshots; 0 VRAM!)
        uint64_t rb_bytes = std::max<uint64_t>((uint64_t)dims_.vocab_size * 4ULL, 32ULL << 20);
        b_readback_ = make_host_cached_buf(rb_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        // Host-cached router readback buffer (single-token [0..256) and batched [0..2*ROUTER_RB_HALF_BYTES))
        b_router_rb_ = make_host_cached_buf(
            std::max<uint64_t>(4096ULL, 2ULL * ROUTER_RB_HALF_BYTES),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        // 3b. Dense backbone weight slabs (~4.1 GiB)
        backbone_slabs_.clear();
        vram_backbone_bytes_ = 0;
        for (uint64_t sz : planned_slab_bytes_) {
            VkDeviceSize alloc_sz = std::max<VkDeviceSize>(align_up(sz, 256ULL), 256ULL);
            VkBuf b = make_device_buf(alloc_sz, ssbo_dst);
            vram_backbone_bytes_ += b.alloc_size;
            backbone_slabs_.push_back(b);
        }

        // 3c. LM head BF16 (~1.18 GiB)
        vram_lm_bytes_ = 0;
        if (planned_lm_bytes_ > 0) {
            b_lm_head_ = make_device_buf(align_up(planned_lm_bytes_, 256ULL), ssbo_dst);
            vram_lm_bytes_ = b_lm_head_.alloc_size;
        } else {
            b_lm_head_ = make_device_buf(256ULL, ssbo_dst);
        }

        // 3d. KV Cache:
        //     - Split S4 mode (default when max_ctx > 32K, or OROCHI_QWEN4_KV_S4=1):
        //       36 uint32 (144 B) per (t, hk) in b_kv_k_ + 36 uint32 (144 B) in b_kv_v_.
        //       At 1M ctx (1,048,576): 3.375 GiB K + 3.375 GiB V = 6.75 GiB (< 4 GiB per SSBO!).
        //     - BF16 mode (default <= 32K):
        //       256 uint32 (1024 B) per (t, hk) in b_kv_cache_.
        if (use_s4_kv_) {
            kv_layer_stride_u32_ = (uint64_t)max_ctx_ * dims_.attn_num_kv_heads * 36ULL;
            uint64_t kv_half_bytes = (uint64_t)dims_.num_attn_layers * kv_layer_stride_u32_ * 4ULL;
            if (kv_half_bytes > max_storage_buffer_range_) {
                std::fprintf(stderr, "[QWEN4 VK ERR] S4 KV buffer (%llu B) exceeds maxStorageBufferRange (%llu B) at ctx=%u\n",
                             (unsigned long long)kv_half_bytes,
                             (unsigned long long)max_storage_buffer_range_, max_ctx_);
                return false;
            }
            b_kv_k_        = make_device_buf(std::max<uint64_t>(kv_half_bytes, 256ULL), ssbo_rw);
            b_kv_v_        = make_device_buf(std::max<uint64_t>(kv_half_bytes, 256ULL), ssbo_rw);
            b_kv_cache_    = make_device_buf(256ULL, ssbo_rw);
            vram_kv_bytes_ = b_kv_k_.alloc_size + b_kv_v_.alloc_size;
        } else {
            kv_layer_stride_u32_ = (uint64_t)max_ctx_ * dims_.attn_num_kv_heads * 256ULL;
            uint64_t kv_bytes = (uint64_t)dims_.num_attn_layers * kv_layer_stride_u32_ * 4ULL;
            if (kv_bytes > max_storage_buffer_range_) {
                std::fprintf(stderr, "[QWEN4 VK ERR] BF16 KV buffer (%llu B) exceeds maxStorageBufferRange (%llu B) at ctx=%u (enable S4 KV)\n",
                             (unsigned long long)kv_bytes,
                             (unsigned long long)max_storage_buffer_range_, max_ctx_);
                return false;
            }
            b_kv_cache_    = make_device_buf(std::max<uint64_t>(kv_bytes, 256ULL), ssbo_rw);
            vram_kv_bytes_ = b_kv_cache_.alloc_size;
        }

        // 3e. DeltaNet FP32 states (~0.11 GiB) + 3-slot Conv1D states (~4.4 MiB)
        dn_state_bytes_   = (uint64_t)dims_.num_linear_layers * dims_.lin_num_v_heads *
                            dims_.lin_head_dim * dims_.lin_head_dim * 4ULL;
        conv_state_bytes_ = (uint64_t)dims_.num_linear_layers * dims_.lin_conv_dim() * 3ULL * 4ULL;
        b_deltanet_state_ = make_device_buf(std::max<uint64_t>(dn_state_bytes_, 256ULL), ssbo_rw);
        b_conv_state_     = make_device_buf(std::max<uint64_t>(conv_state_bytes_, 256ULL), ssbo_rw);
        vram_deltanet_bytes_ = b_deltanet_state_.alloc_size + b_conv_state_.alloc_size;

        // 3f. Misc FP32 weights + scratch activation buffers (sized for MAX_PREFILL_B=16, ~5.5 MiB total!)
        uint64_t misc_bytes = std::max<uint64_t>((uint64_t)planned_misc_f32_ * 4ULL, 256ULL);
        b_misc_    = make_device_buf(align_up(misc_bytes, 256ULL), ssbo_dst);
        b_dummy_   = make_device_buf(256ULL, ssbo_rw);

        const uint64_t Bmax = MAX_PREFILL_B;
        uint64_t H   = dims_.hidden_size;
        uint64_t HC  = dims_.hc_hidden_size();
        b_hyper_         = make_device_buf(align_up(Bmax * HC * 4ULL, 256ULL), ssbo_rw);
        b_hc_norm_       = make_device_buf(align_up(Bmax * HC * 4ULL, 256ULL), ssbo_rw);
        b_hc_down_       = make_device_buf(align_up(Bmax * (uint64_t)dims_.hc_lowrank * 4ULL, 256ULL), ssbo_rw);
        b_hc_up_         = make_device_buf(align_up(Bmax * HC * 4ULL, 256ULL), ssbo_rw);
        b_hc_inj_        = make_device_buf(align_up(std::max<uint64_t>(Bmax * dims_.hc_count * 4ULL, 256ULL), 256ULL), ssbo_rw);
        b_x_             = make_device_buf(align_up(Bmax * H * 4ULL, 256ULL), ssbo_rw);
        b_sub_           = make_device_buf(align_up(Bmax * H * 4ULL, 256ULL), ssbo_rw);

        b_qkv_           = make_device_buf(align_up(Bmax * (uint64_t)dims_.lin_conv_dim() * 4ULL, 256ULL), ssbo_rw);
        b_qkv_act_       = make_device_buf(align_up(Bmax * (uint64_t)dims_.lin_conv_dim() * 4ULL, 256ULL), ssbo_rw);
        b_z_             = make_device_buf(align_up(Bmax * (uint64_t)dims_.lin_val_dim() * 4ULL, 256ULL), ssbo_rw);
        b_ab_            = make_device_buf(align_up(Bmax * (uint64_t)dims_.lin_num_v_heads * 2ULL * 4ULL, 256ULL), ssbo_rw);

        b_q_gate_        = make_device_buf(align_up(Bmax * (uint64_t)dims_.attn_q_dim() * 2ULL * 4ULL, 256ULL), ssbo_rw);
        b_kv_cur_        = make_device_buf(align_up(Bmax * (uint64_t)dims_.attn_kv_dim() * 2ULL * 4ULL, 256ULL), ssbo_rw);
        uint64_t aout_sz = Bmax * std::max<uint64_t>(dims_.lin_val_dim(), dims_.attn_q_dim()) * 4ULL;
        b_aout_          = make_device_buf(align_up(aout_sz, 256ULL), ssbo_rw);

        b_router_logits_ = make_device_buf(align_up(Bmax * (uint64_t)dims_.num_experts * 4ULL, 256ULL), ssbo_rw);
        b_router_w_      = make_device_buf(align_up(Bmax * ROUTER_TOK_STRIDE * 4ULL, 256ULL), ssbo_rw);
        b_router_idx_    = make_device_buf(align_up(Bmax * ROUTER_TOK_STRIDE * 4ULL, 256ULL), ssbo_rw);
        uint64_t qsa_stride = std::max<uint64_t>(QSA_IDX_STRIDE, dims_.qsa_max_indices);
        b_qsa_idx_       = make_device_buf(align_up(Bmax * qsa_stride * 4ULL, 256ULL), ssbo_rw);
        uint64_t qsa_split_sz = (uint64_t)QSA_SPLIT_SLOTS * (uint64_t)dims_.attn_num_q_heads *
                                (uint64_t)QSA_MAX_SPLIT_K * 260ULL * 4ULL;
        b_qsa_split_     = make_device_buf(align_up(qsa_split_sz, 256ULL), ssbo_rw);

        uint64_t exp_h_sz = Bmax * std::max<uint64_t>(dims_.moe_inter, dims_.shared_inter) * 4ULL;
        b_exp_h_         = make_device_buf(align_up(exp_h_sz, 256ULL), ssbo_rw);
        b_shared_out_    = make_device_buf(align_up(Bmax * H * 4ULL, 256ULL), ssbo_rw);
        b_sg_logit_      = make_device_buf(align_up(std::max<uint64_t>(Bmax * 4ULL, 256ULL), 256ULL), ssbo_rw);
        b_batch_exp_x_   = make_device_buf(align_up(Bmax * H * 4ULL, 256ULL), ssbo_rw);
        b_batch_exp_out_ = make_device_buf(align_up(Bmax * H * 4ULL, 256ULL), ssbo_rw);
        b_logits_        = make_device_buf(align_up((uint64_t)dims_.vocab_size * 4ULL, 256ULL), ssbo_rw);

        // 1-slot cold-expert scratch buffer in VRAM (2.93 MiB S4 or 9.375 MiB BF16) for non-cached streaming fallback
        b_cold_expert_   = make_device_buf(align_up(exp_slot_bytes, 256ULL), ssbo_dst);

        vram_scratch_misc_bytes_ = vram_used_bytes_ -
            (vram_backbone_bytes_ + vram_lm_bytes_ + vram_kv_bytes_ + vram_deltanet_bytes_);

        // 3g. Strict 16 GB VRAM Budgeted GpuHotExpertCache!
        //     Budget cap = min(total_vram - 1.5 GiB, 14.8 GiB) (or explicit override)
        const uint64_t reserve_1p5_gib = 1536ULL * 1024ULL * 1024ULL;
        const uint64_t hard_14p8_gib   = (uint64_t)(14.8 * 1073741824.0);
        uint64_t default_cap = (total_vram_hw_bytes_ > reserve_1p5_gib)
                                   ? std::min<uint64_t>(total_vram_hw_bytes_ - reserve_1p5_gib, hard_14p8_gib)
                                   : 0ULL;
        vram_budget_cap_bytes_ = (vram_cap_override_ > 0ULL)
                                     ? std::min<uint64_t>(vram_cap_override_, default_cap > 0 ? default_cap : vram_cap_override_)
                                     : default_cap;

        uint64_t avail_for_experts = (vram_budget_cap_bytes_ > vram_used_bytes_)
                                         ? (vram_budget_cap_bytes_ - vram_used_bytes_)
                                         : 0ULL;
        uint64_t slot_bytes = exp_slot_bytes;
        uint32_t max_slots_per_slab = (uint32_t)(max_slab_bytes_ / slot_bytes);
        if (max_slots_per_slab == 0u) max_slots_per_slab = 1u;

        uint32_t total_slots = (slot_bytes > 0) ? (uint32_t)(avail_for_experts / slot_bytes) : 0u;
        uint32_t max_possible_experts = dims_.num_layers * dims_.num_experts;
        if (total_slots > max_possible_experts) total_slots = max_possible_experts;

        std::vector<VkBuf> exp_slabs;
        uint32_t allocated_slots = 0;
        while (allocated_slots < total_slots) {
            uint32_t n = std::min<uint32_t>(max_slots_per_slab, total_slots - allocated_slots);
            VkDeviceSize slab_sz = (VkDeviceSize)n * slot_bytes;
            if (vram_used_bytes_ + slab_sz > vram_budget_cap_bytes_) break;
            VkBuf sb{};
            if (!try_make_device_buf(slab_sz, ssbo_dst, sb)) {
                // Gracefully stop adding hot-expert slabs if desktop/display apps occupy VRAM
                break;
            }
            exp_slabs.push_back(sb);
            allocated_slots += n;
        }

        expert_cache_.init_metadata(
            dims_.num_layers, dims_.num_experts,
            exp_gu_bytes, exp_dn_bytes,
            exp_slabs, max_slots_per_slab, allocated_slots, use_s4_experts_);
        vram_hot_experts_bytes_ = expert_cache_.total_vram_bytes();

        // Zero recurrent & conv states so engine starts cleanly
        reset_kv_and_states();

        finalized_ = true;
        auto rep = vram_report();
        std::printf("[QWEN4 VK] %s | VRAM %.2f GiB | Cap %.2f GiB | Used %.2f GiB | ctx=%u "
                    "(Backbone %.2f + LM %.2f + KV(%s) %.2f + DeltaNet %.2f + Scratch %.2f + HotExperts %.2f [%u %s slots])\n",
                    gpu_name_.c_str(), rep.total_hw_gib, rep.budget_cap_gib, rep.total_used_gib,
                    max_ctx_, rep.backbone_gib, rep.lm_head_gib,
                    use_s4_kv_ ? "S4" : "BF16", rep.kv_cache_gib,
                    rep.deltanet_gib, rep.scratch_misc_gib, rep.hot_experts_gib,
                    rep.hot_expert_slots, use_s4_experts_ ? "S4" : "BF16");
        std::fflush(stdout);
        return true;
    }

    // ------------------------------------------------------------------------
    // 4. Weight & State Upload / Reset API
    // ------------------------------------------------------------------------
    void upload_weight_bf16(const WeightRef& ref, const void* bf16_data) {
        const VkBuf& dst = ref.is_lm ? b_lm_head_ : backbone_slabs_[ref.slab_idx];
        VkDeviceSize dst_off = (VkDeviceSize)ref.u32_off * 4ULL;
        upload_to_device(dst, dst_off, bf16_data, ref.byte_size());
    }

    void upload_weight_s4(const WeightRef& ref, const uint32_t* packed_u32) {
        if (!ref.is_s4) {
            std::fprintf(stderr, "[QWEN4 VK ERR] upload_weight_s4 called on non-S4 WeightRef (%ux%u)\n",
                         ref.M, ref.K);
            std::abort();
        }
        const VkBuf& dst = ref.is_lm ? b_lm_head_ : backbone_slabs_[ref.slab_idx];
        VkDeviceSize dst_off = (VkDeviceSize)ref.u32_off * 4ULL;
        upload_to_device(dst, dst_off, packed_u32, ref.byte_size());
    }

    void upload_misc_f32(uint32_t f32_offset, const float* data, uint32_t count) {
        upload_to_device(b_misc_, (VkDeviceSize)f32_offset * 4ULL, data, (size_t)count * 4ULL);
    }

    void upload_misc_bf16_as_f32(uint32_t f32_offset, const uint16_t* bf16_data, uint32_t count) {
        std::vector<float> tmp(count);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t u = (uint32_t)bf16_data[i] << 16u;
            std::memcpy(&tmp[i], &u, sizeof(float));
        }
        upload_misc_f32(f32_offset, tmp.data(), count);
    }

    void reset_kv_and_states() {
        begin_cmd();
        vkCmdFillBuffer(cmd_, b_deltanet_state_.buf, 0, b_deltanet_state_.size, 0u);
        vkCmdFillBuffer(cmd_, b_conv_state_.buf, 0, b_conv_state_.size, 0u);
        barrier_transfer_to_compute();
        submit_and_wait();
    }

    // Download exact DeltaNet (~113 MiB) & Conv1D (~4.2 MiB) recurrent states to Host RAM (<10 ms over PCIe!)
    void snapshot_recurrent_states(std::vector<float>& dn_state, std::vector<float>& conv_state) {
        dn_state.resize((size_t)(dn_state_bytes_ >> 2u));
        conv_state.resize((size_t)(conv_state_bytes_ >> 2u));
        if (dn_state_bytes_ > 0) {
            download_from_device(b_deltanet_state_, dn_state.data(), (size_t)dn_state_bytes_);
        }
        if (conv_state_bytes_ > 0) {
            download_from_device(b_conv_state_, conv_state.data(), (size_t)conv_state_bytes_);
        }
    }

    // Upload exact DeltaNet & Conv1D recurrent states from Host RAM back to VRAM (<10 ms over PCIe!)
    void restore_recurrent_states(const std::vector<float>& dn_state, const std::vector<float>& conv_state) {
        if (dn_state_bytes_ > 0 && dn_state.size() * 4ULL == dn_state_bytes_) {
            upload_to_device(b_deltanet_state_, 0, dn_state.data(), (size_t)dn_state_bytes_);
        }
        if (conv_state_bytes_ > 0 && conv_state.size() * 4ULL == conv_state_bytes_) {
            upload_to_device(b_conv_state_, 0, conv_state.data(), (size_t)conv_state_bytes_);
        }
        begin_cmd();
        barrier_transfer_to_compute();
        submit_and_wait();
    }

    // ------------------------------------------------------------------------
    // 4b. Split-S4 / BF16 KV Cache Introspection & Chunked Vault Streaming I/O
    // ------------------------------------------------------------------------
    bool     kv_is_s4() const { return use_s4_kv_; }
    uint32_t kv_words_per_token_head() const { return use_s4_kv_ ? 36u : 256u; }

    // Stream GPU KV prefix [0..n_tokens) for all full-attn layers to `f` in <= 32 MiB chunks
    // (zero multi-GB host staging allocations; scales cleanly to 1,048,576 tokens!)
    bool dump_kv_prefix_to_file(FILE* f, uint32_t n_tokens) {
        if (!f || !finalized_) return false;
        if (n_tokens == 0u) return true;
        if (n_tokens > max_ctx_) return false;

        const uint64_t words_per_tok_head = use_s4_kv_ ? 36ULL : 256ULL;
        const uint64_t layer_bytes =
            (uint64_t)n_tokens * (uint64_t)dims_.attn_num_kv_heads * words_per_tok_head * 4ULL;
        const uint64_t chunk_cap = std::min<uint64_t>((uint64_t)b_readback_.size, 32ULL << 20);
        if (chunk_cap == 0ULL) return false;

        auto dump_range = [&](const VkBuf& src_buf, uint64_t base_off, uint64_t total_bytes) -> bool {
            for (uint64_t off = 0ULL; off < total_bytes; off += chunk_cap) {
                uint64_t cur = std::min<uint64_t>(chunk_cap, total_bytes - off);
                begin_cmd();
                VkBufferCopy reg{(VkDeviceSize)(base_off + off), 0, (VkDeviceSize)cur};
                vkCmdCopyBuffer(cmd_, src_buf.buf, b_readback_.buf, 1, &reg);
                submit_and_wait();
                if (std::fwrite(b_readback_.mapped, 1, (size_t)cur, f) != (size_t)cur) {
                    return false;
                }
            }
            return true;
        };

        for (uint32_t l = 0u; l < dims_.num_attn_layers; ++l) {
            uint64_t layer_off = (uint64_t)l * kv_layer_stride_u32_ * 4ULL;
            if (use_s4_kv_) {
                if (!dump_range(b_kv_k_, layer_off, layer_bytes)) return false;
                if (!dump_range(b_kv_v_, layer_off, layer_bytes)) return false;
            } else {
                if (!dump_range(b_kv_cache_, layer_off, layer_bytes)) return false;
            }
        }
        return true;
    }

    // Stream GPU KV prefix [0..n_tokens) for all full-attn layers from `f` to GPU in <= 32 MiB chunks
    bool load_kv_prefix_from_file(FILE* f, uint32_t n_tokens) {
        if (!f || !finalized_) return false;
        if (n_tokens == 0u) return true;
        if (n_tokens > max_ctx_) return false;

        const uint64_t words_per_tok_head = use_s4_kv_ ? 36ULL : 256ULL;
        const uint64_t layer_bytes =
            (uint64_t)n_tokens * (uint64_t)dims_.attn_num_kv_heads * words_per_tok_head * 4ULL;
        const uint64_t chunk_cap = std::min<uint64_t>((uint64_t)b_stg_up_.size, 32ULL << 20);
        if (chunk_cap == 0ULL) return false;

        auto load_range = [&](const VkBuf& dst_buf, uint64_t base_off, uint64_t total_bytes) -> bool {
            for (uint64_t off = 0ULL; off < total_bytes; off += chunk_cap) {
                uint64_t cur = std::min<uint64_t>(chunk_cap, total_bytes - off);
                if (std::fread(b_stg_up_.mapped, 1, (size_t)cur, f) != (size_t)cur) {
                    return false;
                }
                begin_cmd();
                VkBufferCopy reg{0, (VkDeviceSize)(base_off + off), (VkDeviceSize)cur};
                vkCmdCopyBuffer(cmd_, b_stg_up_.buf, dst_buf.buf, 1, &reg);
                submit_and_wait();
            }
            return true;
        };

        for (uint32_t l = 0u; l < dims_.num_attn_layers; ++l) {
            uint64_t layer_off = (uint64_t)l * kv_layer_stride_u32_ * 4ULL;
            if (use_s4_kv_) {
                if (!load_range(b_kv_k_, layer_off, layer_bytes)) return false;
                if (!load_range(b_kv_v_, layer_off, layer_bytes)) return false;
            } else {
                if (!load_range(b_kv_cache_, layer_off, layer_bytes)) return false;
            }
        }
        begin_cmd();
        barrier_transfer_to_compute();
        submit_and_wait();
        return true;
    }

    // ------------------------------------------------------------------------
    // 5. GpuHotExpertCache DMA Upload & Execution API
    // ------------------------------------------------------------------------
    GpuHotExpertCache&       expert_cache()       { return expert_cache_; }
    const GpuHotExpertCache& expert_cache() const { return expert_cache_; }

    // Upload BF16 (or S4 when use_s4_experts_==true) expert (gate_up + down) into a cached VRAM slot
    void upload_expert_to_slot(int32_t slot, const void* gate_up_data, const void* down_data) {
        auto loc = expert_cache_.slot_location(slot);
        uint8_t* dst = (uint8_t*)b_exp_stg_.mapped;
        std::memcpy(dst, gate_up_data, expert_cache_.gate_up_bytes());
        std::memcpy(dst + expert_cache_.gate_up_bytes(), down_data, expert_cache_.down_bytes());

        begin_cmd();
        VkBufferCopy reg{0, loc.byte_off, expert_cache_.slot_bytes()};
        vkCmdCopyBuffer(cmd_, b_exp_stg_.buf, expert_cache_.slabs()[loc.slab_idx].buf, 1, &reg);
        submit_and_wait();
    }

    // Upload Block-32 S4 expert (gate_up [2*I, H] S4 + down [H, I] S4) into a cached VRAM slot
    void upload_expert_s4_to_slot(int32_t slot, const uint32_t* gu_s4, const uint32_t* dn_s4) {
        upload_expert_to_slot(slot, (const void*)gu_s4, (const void*)dn_s4);
    }

    // Upload a cold expert into the dedicated 1-slot VRAM scratch buffer (does not evict cache)
    void upload_cold_expert_scratch(const void* gate_up_data, const void* down_data) {
        uint8_t* dst = (uint8_t*)b_exp_stg_.mapped;
        std::memcpy(dst, gate_up_data, expert_cache_.gate_up_bytes());
        std::memcpy(dst + expert_cache_.gate_up_bytes(), down_data, expert_cache_.down_bytes());

        begin_cmd();
        VkBufferCopy reg{0, 0, expert_cache_.slot_bytes()};
        vkCmdCopyBuffer(cmd_, b_exp_stg_.buf, b_cold_expert_.buf, 1, &reg);
        submit_and_wait();
    }

    // Upload a Block-32 S4 cold expert into the dedicated 1-slot VRAM scratch buffer
    void upload_cold_expert_s4_scratch(const uint32_t* gu_s4, const uint32_t* dn_s4) {
        upload_cold_expert_scratch((const void*)gu_s4, (const void*)dn_s4);
    }

    // Record execution of a cached expert into the currently open command buffer
    // Reads b_x_ -> b_exp_h_ (SwiGLU) -> accumulates weight * down_proj into b_sub_
    // Automatically dispatches pipe_gemv_s4_ when use_s4_experts_==true, else pipe_gemv_bf16_.
    void cmd_run_cached_expert(int32_t slot, float weight) {
        cmd_run_cached_expert_bufs(slot, b_x_, b_sub_, weight);
    }

    void cmd_run_cached_expert_bufs(int32_t slot, const VkBuf& x_buf, const VkBuf& acc_buf, float weight) {
        auto loc = expert_cache_.slot_location(slot);
        const VkBuf& slab = expert_cache_.slabs()[loc.slab_idx];

        // 1. Fused SwiGLU gate_up: b_exp_h[I] = silu(gate @ x) * (up @ x)
        cmd_gemv_raw(slab, x_buf, b_exp_h_, dims_.moe_inter, dims_.hidden_size,
                     loc.gate_up_u32, 2u, 1.0f, use_s4_experts_);
        barrier_compute();

        // 2. Weighted accumulate down_proj: acc[H] += weight * (down @ b_exp_h)
        cmd_gemv_raw(slab, b_exp_h_, acc_buf, dims_.hidden_size, dims_.moe_inter,
                     loc.down_u32, 1u, weight, use_s4_experts_);
        barrier_compute();
    }

    // Standalone helper matching run_cached_expert(slot, x_buf, acc_buf, weight):
    // If cmd_recording_ is true, appends into current command buffer; otherwise submits immediately.
    void run_cached_expert(int32_t slot, const VkBuf& x_buf, const VkBuf& acc_buf, float weight) {
        if (cmd_recording_) {
            cmd_run_cached_expert_bufs(slot, x_buf, acc_buf, weight);
        } else {
            begin_cmd();
            cmd_run_cached_expert_bufs(slot, x_buf, acc_buf, weight);
            submit_and_wait();
        }
    }

    // Record execution of the 1-slot cold-expert scratch buffer into active command buffer
    void cmd_run_cold_expert_scratch(float weight) {
        uint32_t down_u32 = (uint32_t)(expert_cache_.gate_up_bytes() >> 2u);
        cmd_gemv_raw(b_cold_expert_, b_x_, b_exp_h_, dims_.moe_inter, dims_.hidden_size,
                     0u, 2u, 1.0f, use_s4_experts_);
        barrier_compute();
        cmd_gemv_raw(b_cold_expert_, b_exp_h_, b_sub_, dims_.hidden_size, dims_.moe_inter,
                     down_u32, 1u, weight, use_s4_experts_);
        barrier_compute();
    }

    // ------------------------------------------------------------------------
    // 6. Command Buffer Lifecycle & Barriers (batched single-CB execution)
    // ------------------------------------------------------------------------
    void begin_cmd() {
        QWEN4_VK_CHECK(vkResetCommandBuffer(cmd_, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        QWEN4_VK_CHECK(vkBeginCommandBuffer(cmd_, &bi));
        cmd_recording_ = true;
    }

    void barrier_compute() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void barrier_transfer_to_compute() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void barrier_compute_to_transfer() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void barrier_compute_to_transfer_write() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void submit_async() {
        QWEN4_VK_CHECK(vkEndCommandBuffer(cmd_));
        cmd_recording_ = false;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &cmd_;
        QWEN4_VK_CHECK(vkResetFences(dev_, 1, &fence_));
        QWEN4_VK_CHECK(vkQueueSubmit(queue_, 1, &si, fence_));
    }

    void wait_fence() {
        QWEN4_VK_CHECK(vkWaitForFences(dev_, 1, &fence_, VK_TRUE, UINT64_MAX));
    }

    void submit_and_wait() {
        submit_async();
        wait_fence();
    }

    // ------------------------------------------------------------------------
    // 7. Low-Level Compute Dispatch Wrappers (all record into active cmd_)
    // ------------------------------------------------------------------------
    void cmd_gemv(const WeightRef& w, const VkBuf& x_buf, const VkBuf& y_buf,
                  uint32_t mode = 0u, float scale = 1.0f) {
        const VkBuf& w_buf = w.is_lm ? b_lm_head_ : backbone_slabs_[w.slab_idx];
        uint32_t out_rows = (mode == 2u) ? (w.M >> 1u) : w.M;
        cmd_gemv_raw(w_buf, x_buf, y_buf, out_rows, w.K, w.u32_off, mode, scale, w.is_s4);
    }

    // Batched GEMM (B <= MAX_PREFILL_B): uses register-tiled qwen4_gemm_s4 for S4 weights
    // (16x weight reuse!) and Y-batched qwen4_gemv_bf16 for tiny BF16 weights.
    void cmd_gemm(const WeightRef& w, const VkBuf& x_buf, const VkBuf& y_buf,
                  uint32_t B, uint32_t mode = 0u, float scale = 1.0f) {
        if (B <= 1u) {
            cmd_gemv(w, x_buf, y_buf, mode, scale);
            return;
        }
        const VkBuf& w_buf = w.is_lm ? b_lm_head_ : backbone_slabs_[w.slab_idx];
        uint32_t out_rows = (mode == 2u) ? (w.M >> 1u) : w.M;
        if (w.is_s4) {
            cmd_gemm_s4_raw(w_buf, x_buf, y_buf, out_rows, w.K, B, w.u32_off, 0u, 0u, mode, scale);
        } else {
            cmd_gemv_bf16_batch_raw(w_buf, x_buf, y_buf, out_rows, w.K, B, w.u32_off, mode, scale);
        }
    }

    // Batched cached GPU expert execution for `m` tokens in the batch selecting the SAME VRAM slot:
    //   m == 1 (S4): zero-copy direct offset into b_x_ -> b_exp_h_ -> b_sub_
    //   m >= 2     : gathers m tokens into b_batch_exp_x_, reads expert weights ONCE via qwen4_gemm_s4,
    //                then scatter-accumulates weight_j * out_j into b_sub_[tok_j]!
    void cmd_run_cached_expert_batch(int32_t slot, const int* tok_indices, const float* weights, uint32_t m) {
        if (m == 0u) return;
        auto loc = expert_cache_.slot_location(slot);
        const VkBuf& slab = expert_cache_.slabs()[loc.slab_idx];
        const uint32_t H = dims_.hidden_size;
        const uint32_t I = dims_.moe_inter;

        if (m == 1u && use_s4_experts_) {
            const uint32_t tok_off = (uint32_t)tok_indices[0] * H;
            cmd_gemm_s4_raw(slab, b_x_, b_exp_h_, I, H, 1u, loc.gate_up_u32, tok_off, 0u, 2u, 1.0f);
            barrier_compute();
            cmd_gemm_s4_raw(slab, b_exp_h_, b_sub_, H, I, 1u, loc.down_u32, 0u, tok_off, 1u, weights[0]);
            barrier_compute();
            return;
        }

        // Gather m input vectors from b_x_[tok_j * H] -> b_batch_exp_x_[j * H] in ONE copy command
        barrier_compute_to_transfer_write();
        VkBufferCopy copies[MAX_PREFILL_B];
        const uint32_t mc = std::min(m, MAX_PREFILL_B);
        const VkDeviceSize row_bytes = (VkDeviceSize)H * 4ULL;
        for (uint32_t j = 0; j < mc; ++j) {
            copies[j].srcOffset = (VkDeviceSize)tok_indices[j] * row_bytes;
            copies[j].dstOffset = (VkDeviceSize)j * row_bytes;
            copies[j].size      = row_bytes;
        }
        vkCmdCopyBuffer(cmd_, b_x_.buf, b_batch_exp_x_.buf, mc, copies);
        barrier_transfer_to_compute();

        if (use_s4_experts_) {
            cmd_gemm_s4_raw(slab, b_batch_exp_x_, b_exp_h_, I, H, mc, loc.gate_up_u32, 0u, 0u, 2u, 1.0f);
            barrier_compute();
            cmd_gemm_s4_raw(slab, b_exp_h_, b_batch_exp_out_, H, I, mc, loc.down_u32, 0u, 0u, 0u, 1.0f);
            barrier_compute();
        } else {
            cmd_gemv_bf16_batch_raw(slab, b_batch_exp_x_, b_exp_h_, I, H, mc, loc.gate_up_u32, 2u, 1.0f);
            barrier_compute();
            cmd_gemv_bf16_batch_raw(slab, b_exp_h_, b_batch_exp_out_, H, I, mc, loc.down_u32, 0u, 1.0f);
            barrier_compute();
        }

        // Scatter-accumulate w_j * b_batch_exp_out_[j] -> b_sub_[tok_j]
        for (uint32_t j = 0; j < mc; ++j) {
            cmd_vec_axpy_off(b_batch_exp_out_, j * H, b_sub_, (uint32_t)tok_indices[j] * H, H, weights[j]);
        }
        barrier_compute();
    }

    void cmd_rmsnorm(const VkBuf& in_buf, const VkBuf& out_buf,
                     uint32_t group_size, uint32_t num_groups,
                     uint32_t w_off_f32, float eps, bool shared_weight = false) {
        VkDescriptorSet dset = get_ops_dset(in_buf, b_dummy_, b_dummy_, b_misc_,
                                            b_dummy_, b_dummy_, b_dummy_, out_buf);
        OpsPushConstants pc{0u, group_size, num_groups, w_off_f32, shared_weight ? 1u : 0u, eps, 0.0f};
        dispatch_ops(dset, pc, num_groups);
    }

    void cmd_silu_scale(const VkBuf& in_buf, const VkBuf& out_buf, uint32_t N, float scale) {
        VkDescriptorSet dset = get_ops_dset(in_buf, b_dummy_, b_dummy_, b_dummy_,
                                            b_dummy_, b_dummy_, b_dummy_, out_buf);
        OpsPushConstants pc{1u, N, 0u, 0u, 0u, scale, 0.0f};
        dispatch_ops(dset, pc, (N + 255u) / 256u);
    }

    void cmd_hc_mix_collapse(const VkBuf& normed_buf, const VkBuf& up_logits_buf, const VkBuf& out_buf) {
        VkDescriptorSet dset = get_ops_dset(normed_buf, up_logits_buf, b_dummy_, b_dummy_,
                                            b_dummy_, b_dummy_, b_dummy_, out_buf);
        OpsPushConstants pc{2u, dims_.hidden_size, dims_.hc_count, 0u, 0u,
                            1.0f / (float)dims_.hc_count, 0.0f};
        dispatch_ops(dset, pc, (dims_.hidden_size + 255u) / 256u);
    }

    void cmd_hc_residual_inject(const VkBuf& sub_out_buf, const VkBuf& inj_logits_buf, const VkBuf& hyper_inout) {
        VkDescriptorSet dset = get_ops_dset(sub_out_buf, inj_logits_buf, b_dummy_, b_dummy_,
                                            b_dummy_, b_dummy_, b_dummy_, hyper_inout);
        uint32_t total = dims_.hc_hidden_size();
        OpsPushConstants pc{3u, dims_.hidden_size, dims_.hc_count, 0u, 0u,
                            1.0f / (float)dims_.hc_count, 0.0f};
        dispatch_ops(dset, pc, (total + 255u) / 256u);
    }

    void cmd_conv1d_silu(uint32_t lin_idx, const VkBuf& in_qkv, const VkBuf& out_qkv, uint32_t conv_w_off_f32) {
        uint32_t C = dims_.lin_conv_dim();
        uint32_t st_off = lin_idx * C * 3u;
        VkDescriptorSet dset = get_ops_dset(in_qkv, b_dummy_, b_dummy_, b_misc_,
                                            b_conv_state_, b_dummy_, b_dummy_, out_qkv);
        OpsPushConstants pc{4u, C, conv_w_off_f32, st_off, 0u, 0.0f, 0.0f};
        dispatch_ops(dset, pc, (C + 255u) / 256u);
    }

    void cmd_deltanet_step(uint32_t lin_idx, const VkBuf& qkv_act, const VkBuf& z_buf,
                           const VkBuf& ab_buf, const VkBuf& out_buf, uint32_t deltanet_misc_off) {
        VkDescriptorSet dset = get_ops_dset(qkv_act, z_buf, ab_buf, b_misc_,
                                            b_deltanet_state_, b_dummy_, b_dummy_, out_buf);
        uint32_t heads_packed = (dims_.lin_num_k_heads << 16u) | (dims_.lin_num_v_heads & 0xFFFFu);
        OpsPushConstants pc{5u, lin_idx, heads_packed, deltanet_misc_off, dims_.lin_gate_act_mode,
                            dims_.rms_norm_eps, 1e-6f};
        dispatch_ops(dset, pc, dims_.lin_num_v_heads);
    }

    void cmd_qsa_attn_step(uint32_t attn_idx, uint32_t pos, const VkBuf& q_gate_buf,
                           const VkBuf& kv_cur_buf, const VkBuf& out_buf,
                           uint32_t qk_norm_off_f32, uint32_t num_qsa_indices = 0u) {
        VkDescriptorSet dset = get_ops_dset(q_gate_buf, kv_cur_buf, b_dummy_, b_misc_,
                                            b_dummy_, b_kv_cache_, b_qsa_idx_, out_buf);
        uint32_t kv_layer_base = (uint32_t)(attn_idx * kv_layer_stride_u32_);
        uint32_t p3 = ((dims_.attn_num_kv_heads & 0xFFu) << 24u) | (num_qsa_indices & 0x0000FFFFu);
        OpsPushConstants pc{6u, pos, kv_layer_base, qk_norm_off_f32, p3,
                            dims_.rope_theta, dims_.rms_norm_eps};
        dispatch_ops(dset, pc, dims_.attn_num_q_heads);
    }

    uint32_t choose_qsa_split_k(uint32_t pos, uint32_t num_qsa_indices) const {
        if (qsa_split_k_override_ > 0u) {
            return std::min(qsa_split_k_override_, QSA_MAX_SPLIT_K);
        }
        uint32_t total_steps = (num_qsa_indices == 0u) ? (pos + 1u) : num_qsa_indices;
        if (total_steps >= 512u) return 32u;
        if (total_steps >= 128u) return 16u;
        if (total_steps >= 32u)  return 4u;
        return 1u;
    }

    void cmd_qsa_prep(uint32_t attn_idx, uint32_t pos,
                      uint32_t qk_norm_off_f32, uint32_t tok_idx = 0u) {
        VkDescriptorSet dset = use_s4_kv_
            ? get_ops_dset(b_q_gate_, b_kv_cur_, b_qsa_split_, b_misc_,
                           b_kv_k_, b_kv_v_, b_qsa_idx_, b_aout_)
            : get_ops_dset(b_q_gate_, b_kv_cur_, b_qsa_split_, b_misc_,
                           b_dummy_, b_kv_cache_, b_qsa_idx_, b_aout_);
        uint32_t kv_layer_base = (uint32_t)(attn_idx * kv_layer_stride_u32_);
        uint32_t p3 = ((dims_.attn_num_kv_heads & 0xFFu) << 24u) |
                      ((tok_idx & 0xFFu) << 16u);
        OpsPushConstants pc{0u, pos, kv_layer_base, qk_norm_off_f32, p3,
                            dims_.rope_theta, dims_.rms_norm_eps};
        dispatch_qsa_splitk(dset, pc, dims_.attn_num_q_heads, 1u);
    }

    void cmd_qsa_splitk_attn(uint32_t attn_idx, uint32_t pos,
                             uint32_t num_qsa_indices = 0u, uint32_t tok_idx = 0u) {
        VkDescriptorSet dset = use_s4_kv_
            ? get_ops_dset(b_q_gate_, b_kv_cur_, b_qsa_split_, b_misc_,
                           b_kv_k_, b_kv_v_, b_qsa_idx_, b_aout_)
            : get_ops_dset(b_q_gate_, b_kv_cur_, b_qsa_split_, b_misc_,
                           b_dummy_, b_kv_cache_, b_qsa_idx_, b_aout_);
        uint32_t kv_layer_base = (uint32_t)(attn_idx * kv_layer_stride_u32_);
        uint32_t split_k = choose_qsa_split_k(pos, num_qsa_indices);
        uint32_t p3 = ((dims_.attn_num_kv_heads & 0xFFu) << 24u) |
                      ((tok_idx & 0xFFu) << 16u) |
                      (num_qsa_indices & 0x0000FFFFu);
        OpsPushConstants pc1{1u, pos, kv_layer_base, split_k, p3, 0.0f, 0.0f};
        dispatch_qsa_splitk(dset, pc1, dims_.attn_num_q_heads, split_k);
        barrier_compute();

        OpsPushConstants pc2{2u, 0u, 0u, split_k, p3, 0.0f, 0.0f};
        dispatch_qsa_splitk(dset, pc2, dims_.attn_num_q_heads, 1u);
        barrier_compute();
    }

    // Multi-slot batched Wave32 Split-K QSA Attention: dispatches up to QSA_SPLIT_SLOTS (8)
    // tokens concurrently in Pass 1 and Merge with 8x fewer compute barriers & full SM occupancy!
    void cmd_qsa_splitk_attn_batch(uint32_t attn_idx, uint32_t start_pos,
                                   const uint32_t* num_qsa_indices, uint32_t B) {
        if (B == 0u) return;
        VkDescriptorSet dset = use_s4_kv_
            ? get_ops_dset(b_q_gate_, b_kv_cur_, b_qsa_split_, b_misc_,
                           b_kv_k_, b_kv_v_, b_qsa_idx_, b_aout_)
            : get_ops_dset(b_q_gate_, b_kv_cur_, b_qsa_split_, b_misc_,
                           b_dummy_, b_kv_cache_, b_qsa_idx_, b_aout_);
        uint32_t kv_layer_base = (uint32_t)(attn_idx * kv_layer_stride_u32_);
        uint32_t nkv_hi = (dims_.attn_num_kv_heads & 0xFFu) << 24u;

        for (uint32_t t0 = 0u; t0 < B; t0 += QSA_SPLIT_SLOTS) {
            uint32_t wave = std::min(QSA_SPLIT_SLOTS, B - t0);
            uint32_t sk[QSA_SPLIT_SLOTS];
            uint32_t p3_arr[QSA_SPLIT_SLOTS];
            for (uint32_t w = 0u; w < wave; ++w) {
                uint32_t t   = t0 + w;
                uint32_t pos = start_pos + t;
                uint32_t nq  = num_qsa_indices ? num_qsa_indices[t] : 0u;
                sk[w]     = choose_qsa_split_k(pos, nq);
                p3_arr[w] = nkv_hi | ((t & 0xFFu) << 16u) | (nq & 0x0000FFFFu);
                uint32_t p2 = (w << 16u) | (sk[w] & 0xFFFFu);
                OpsPushConstants pc1{1u, pos, kv_layer_base, p2, p3_arr[w], 0.0f, 0.0f};
                dispatch_qsa_splitk(dset, pc1, dims_.attn_num_q_heads, sk[w]);
            }
            barrier_compute();

            for (uint32_t w = 0u; w < wave; ++w) {
                uint32_t p2 = (w << 16u) | (sk[w] & 0xFFFFu);
                OpsPushConstants pc2{2u, 0u, 0u, p2, p3_arr[w], 0.0f, 0.0f};
                dispatch_qsa_splitk(dset, pc2, dims_.attn_num_q_heads, 1u);
            }
            barrier_compute();
        }
    }

    void cmd_router_topk(const VkBuf& logits_buf) {
        VkDescriptorSet dset = get_ops_dset(logits_buf, b_dummy_, b_dummy_, b_dummy_,
                                            b_dummy_, b_dummy_, b_router_idx_, b_router_w_);
        OpsPushConstants pc{7u, dims_.num_experts, dims_.top_k, 0u,
                            dims_.norm_topk_prob ? 0u : 1u, 0.0f, 0.0f};
        dispatch_ops(dset, pc, 1u);
    }

    void cmd_shared_gate_scale(const VkBuf& shared_out, const VkBuf& sg_logit,
                               const VkBuf& out_buf, bool accumulate = true) {
        VkDescriptorSet dset = get_ops_dset(shared_out, sg_logit, b_dummy_, b_dummy_,
                                            b_dummy_, b_dummy_, b_dummy_, out_buf);
        OpsPushConstants pc{7u, dims_.hidden_size, 0u, accumulate ? 1u : 2u, 0u, 0.0f, 0.0f};
        dispatch_ops(dset, pc, (dims_.hidden_size + 255u) / 256u);
    }

    void cmd_vec_axpy(const VkBuf& src_buf, const VkBuf& dst_inout, uint32_t N, float scale = 1.0f) {
        VkDescriptorSet dset = get_ops_dset(src_buf, b_dummy_, b_dummy_, b_dummy_,
                                            b_dummy_, b_dummy_, b_dummy_, dst_inout);
        OpsPushConstants pc{7u, N, 0u, 3u, 0u, scale, 0.0f};
        dispatch_ops(dset, pc, (N + 255u) / 256u);
    }

    void cmd_vec_axpy_off(const VkBuf& src_buf, uint32_t src_off_f32,
                          const VkBuf& dst_inout, uint32_t dst_off_f32,
                          uint32_t N, float scale = 1.0f) {
        VkDescriptorSet dset = get_ops_dset(src_buf, b_dummy_, b_dummy_, b_dummy_,
                                            b_dummy_, b_dummy_, b_dummy_, dst_inout);
        OpsPushConstants pc{7u, N, src_off_f32, 3u, dst_off_f32, scale, 0.0f};
        dispatch_ops(dset, pc, (N + 255u) / 256u);
    }

    // Batched Op Wrappers (B <= MAX_PREFILL_B)
    void cmd_rmsnorm_batch(const VkBuf& in_buf, const VkBuf& out_buf,
                           uint32_t group_size, uint32_t num_groups,
                           uint32_t w_off_f32, float eps, uint32_t weight_wrap_groups) {
        VkDescriptorSet dset = get_ops_dset(in_buf, b_dummy_, b_dummy_, b_misc_,
                                            b_dummy_, b_dummy_, b_dummy_, out_buf);
        OpsPushConstants pc{0u, group_size, num_groups, w_off_f32, weight_wrap_groups, eps, 0.0f};
        dispatch_ops(dset, pc, num_groups);
    }

    void cmd_hc_mix_collapse_batch(const VkBuf& normed_buf, const VkBuf& up_logits_buf,
                                   const VkBuf& out_buf, uint32_t B) {
        VkDescriptorSet dset = get_ops_dset(normed_buf, up_logits_buf, b_dummy_, b_dummy_,
                                            b_dummy_, b_dummy_, b_dummy_, out_buf);
        OpsPushConstants pc{2u, dims_.hidden_size, dims_.hc_count, B, 0u,
                            1.0f / (float)dims_.hc_count, 0.0f};
        dispatch_ops(dset, pc, (B * dims_.hidden_size + 255u) / 256u);
    }

    void cmd_hc_residual_inject_batch(const VkBuf& sub_out_buf, const VkBuf& inj_logits_buf,
                                      const VkBuf& hyper_inout, uint32_t B) {
        VkDescriptorSet dset = get_ops_dset(sub_out_buf, inj_logits_buf, b_dummy_, b_dummy_,
                                            b_dummy_, b_dummy_, b_dummy_, hyper_inout);
        uint32_t total = B * dims_.hc_hidden_size();
        OpsPushConstants pc{3u, dims_.hidden_size, dims_.hc_count, B, 0u,
                            1.0f / (float)dims_.hc_count, 0.0f};
        dispatch_ops(dset, pc, (total + 255u) / 256u);
    }

    void cmd_conv1d_silu_batch(uint32_t lin_idx, const VkBuf& in_qkv, const VkBuf& out_qkv,
                               uint32_t conv_w_off_f32, uint32_t B) {
        uint32_t C = dims_.lin_conv_dim();
        uint32_t st_off = lin_idx * C * 3u;
        VkDescriptorSet dset = get_ops_dset(in_qkv, b_dummy_, b_dummy_, b_misc_,
                                            b_conv_state_, b_dummy_, b_dummy_, out_qkv);
        OpsPushConstants pc{4u, C, conv_w_off_f32, st_off, B, 0.0f, 0.0f};
        dispatch_ops(dset, pc, (C + 255u) / 256u);
    }

    void cmd_deltanet_step_batch(uint32_t lin_idx, const VkBuf& qkv_act, const VkBuf& z_buf,
                                 const VkBuf& ab_buf, const VkBuf& out_buf,
                                 uint32_t deltanet_misc_off, uint32_t B) {
        VkDescriptorSet dset = get_ops_dset(qkv_act, z_buf, ab_buf, b_misc_,
                                            b_deltanet_state_, b_dummy_, b_dummy_, out_buf);
        uint32_t heads_packed = (dims_.lin_num_k_heads << 16u) | (dims_.lin_num_v_heads & 0xFFFFu);
        uint32_t p3 = (B << 8u) | (dims_.lin_gate_act_mode & 1u);
        OpsPushConstants pc{5u, lin_idx, heads_packed, deltanet_misc_off, p3,
                            dims_.rms_norm_eps, 1e-6f};
        dispatch_ops(dset, pc, dims_.lin_num_v_heads);
    }

    void cmd_qsa_attn_step_tok(uint32_t attn_idx, uint32_t pos, uint32_t tok_idx,
                               uint32_t qk_norm_off_f32, uint32_t num_qsa_indices = 0u) {
        if (use_s4_kv_) {
            cmd_qsa_prep(attn_idx, pos, qk_norm_off_f32, tok_idx);
            barrier_compute();
            cmd_qsa_splitk_attn(attn_idx, pos, num_qsa_indices, tok_idx);
            return;
        }
        VkDescriptorSet dset = get_ops_dset(b_q_gate_, b_kv_cur_, b_dummy_, b_misc_,
                                            b_dummy_, b_kv_cache_, b_qsa_idx_, b_aout_);
        uint32_t kv_layer_base = (uint32_t)(attn_idx * kv_layer_stride_u32_);
        uint32_t p3 = ((dims_.attn_num_kv_heads & 0xFFu) << 24u) |
                      ((tok_idx & 0xFFu) << 16u) |
                      (num_qsa_indices & 0x0000FFFFu);
        OpsPushConstants pc{6u, pos, kv_layer_base, qk_norm_off_f32, p3,
                            dims_.rope_theta, dims_.rms_norm_eps};
        dispatch_ops(dset, pc, dims_.attn_num_q_heads);
    }

    void cmd_router_topk_batch(const VkBuf& logits_buf, uint32_t B) {
        VkDescriptorSet dset = get_ops_dset(logits_buf, b_dummy_, b_dummy_, b_dummy_,
                                            b_dummy_, b_dummy_, b_router_idx_, b_router_w_);
        OpsPushConstants pc{7u, dims_.num_experts, dims_.top_k, 0u,
                            dims_.norm_topk_prob ? 0u : 1u, 0.0f, 0.0f};
        dispatch_ops(dset, pc, B);
    }

    void cmd_shared_gate_scale_batch(const VkBuf& shared_out, const VkBuf& sg_logit,
                                     const VkBuf& out_buf, uint32_t B, bool accumulate = true) {
        VkDescriptorSet dset = get_ops_dset(shared_out, sg_logit, b_dummy_, b_dummy_,
                                            b_dummy_, b_dummy_, b_dummy_, out_buf);
        OpsPushConstants pc{7u, dims_.hidden_size, B, accumulate ? 1u : 2u, 0u, 0.0f, 0.0f};
        dispatch_ops(dset, pc, (B * dims_.hidden_size + 255u) / 256u);
    }

    // ------------------------------------------------------------------------
    // 8. High-Level Composed Layer Blocks (minimum Vulkan submit overhead!)
    // ------------------------------------------------------------------------

    // Hyper-Connection pre-mixer: b_hyper_ -> b_x_ (and optional b_hc_inj_)
    void cmd_hc_pre(const HcWeights& hc, bool compute_inject = true) {
        cmd_rmsnorm(b_hyper_, b_hc_norm_, dims_.hidden_size, dims_.hc_count,
                    hc.norm_off_f32, dims_.rms_norm_eps, false);
        barrier_compute();

        cmd_gemv(hc.mix_down, b_hc_norm_, b_hc_down_, 0u, 1.0f);
        if (compute_inject && hc.block_inject.valid()) {
            cmd_gemv(hc.block_inject, b_hc_norm_, b_hc_inj_, 0u, 1.0f);
        }
        barrier_compute();

        cmd_silu_scale(b_hc_down_, b_hc_down_, dims_.hc_lowrank, 1.0f / (float)dims_.hc_count);
        barrier_compute();

        cmd_gemv(hc.mix_up, b_hc_down_, b_hc_up_, 0u, 1.0f);
        barrier_compute();

        cmd_hc_mix_collapse(b_hc_norm_, b_hc_up_, b_x_);
        barrier_compute();
    }

    // Hyper-Connection post-residual inject: b_hyper_ += (2*sigmoid(b_hc_inj_/4)) * b_sub_
    void cmd_hc_post() {
        cmd_hc_residual_inject(b_sub_, b_hc_inj_, b_hyper_);
        barrier_compute();
    }

    // Complete DeltaNet linear-attention sublayer: b_x_ -> b_sub_
    void cmd_deltanet_sublayer(const LayerWeights& lw) {
        // Independent projections can execute concurrently in the same wave!
        cmd_gemv(lw.in_proj_qkv, b_x_, b_qkv_, 0u, 1.0f);
        cmd_gemv(lw.in_proj_z,   b_x_, b_z_,   0u, 1.0f);
        cmd_gemv(lw.in_proj_ab,  b_x_, b_ab_,  0u, 1.0f);
        barrier_compute();

        cmd_conv1d_silu(lw.sub_idx, b_qkv_, b_qkv_act_, lw.conv_w_off_f32);
        barrier_compute();

        cmd_deltanet_step(lw.sub_idx, b_qkv_act_, b_z_, b_ab_, b_aout_, lw.deltanet_misc_off);
        barrier_compute();

        cmd_gemv(lw.out_proj, b_aout_, b_sub_, 0u, 1.0f);
        barrier_compute();
    }

    // QSA Q/KV projections + Wave32 QSA Prep (can overlap with CPU QSA Indexer!)
    void cmd_qsa_proj_and_prep(const LayerWeights& lw, uint32_t pos) {
        cmd_gemv(lw.q_proj,  b_x_, b_q_gate_, 0u, 1.0f);
        cmd_gemv(lw.kv_proj, b_x_, b_kv_cur_, 0u, 1.0f);
        barrier_compute();
        cmd_qsa_prep(lw.sub_idx, pos, lw.qk_norm_off_f32, 0u);
    }

    // Complete QSA Full Attention sublayer: b_x_ -> b_sub_
    void cmd_qsa_attn_sublayer(const LayerWeights& lw, uint32_t pos, uint32_t num_qsa_indices = 0u) {
        if (use_legacy_qsa_) {
            cmd_gemv(lw.q_proj,  b_x_, b_q_gate_, 0u, 1.0f);
            cmd_gemv(lw.kv_proj, b_x_, b_kv_cur_, 0u, 1.0f);
            barrier_compute();

            cmd_qsa_attn_step(lw.sub_idx, pos, b_q_gate_, b_kv_cur_, b_aout_,
                              lw.qk_norm_off_f32, num_qsa_indices);
            barrier_compute();
        } else {
            cmd_qsa_proj_and_prep(lw, pos);
            barrier_compute();

            cmd_qsa_splitk_attn(lw.sub_idx, pos, num_qsa_indices, 0u);
        }

        cmd_gemv(lw.o_proj, b_aout_, b_sub_, 0u, 1.0f);
        barrier_compute();
    }

    // Finish QSA attention after cmd_qsa_proj_and_prep() already ran (overlapped path)
    void cmd_qsa_splitk_and_oproj(const LayerWeights& lw, uint32_t pos, uint32_t num_qsa_indices = 0u) {
        cmd_qsa_splitk_attn(lw.sub_idx, pos, num_qsa_indices, 0u);
        cmd_gemv(lw.o_proj, b_aout_, b_sub_, 0u, 1.0f);
        barrier_compute();
    }

    // MoE Router + Shared Expert (initializes b_sub_ = sigmoid(sg) * shared_out
    // and copies top-K IDs/weights to host-cached b_router_rb_ for instant CPU read!)
    void cmd_moe_router_and_shared(const LayerWeights& lw) {
        cmd_gemv(lw.router_gate,      b_x_, b_router_logits_, 0u, 1.0f);
        cmd_gemv(lw.shared_gate_up,   b_x_, b_exp_h_,         2u, 1.0f);
        cmd_gemv(lw.shared_gate_proj, b_x_, b_sg_logit_,      0u, 1.0f);
        barrier_compute();

        cmd_router_topk(b_router_logits_);
        cmd_gemv(lw.shared_down, b_exp_h_, b_shared_out_, 0u, 1.0f);
        barrier_compute();

        // Initialize b_sub_ with gated shared expert output (zero-fill avoided!)
        cmd_shared_gate_scale(b_shared_out_, b_sg_logit_, b_sub_, false);
        barrier_compute_to_transfer();

        // Copy top-K IDs (offset 0) & top-K weights (offset 128) to host-cached readback
        VkBufferCopy c_idx{0, 0,   (VkDeviceSize)dims_.top_k * 4ULL};
        VkBufferCopy c_w  {0, 128, (VkDeviceSize)dims_.top_k * 4ULL};
        vkCmdCopyBuffer(cmd_, b_router_idx_.buf, b_router_rb_.buf, 1, &c_idx);
        vkCmdCopyBuffer(cmd_, b_router_w_.buf,   b_router_rb_.buf, 1, &c_w);
    }

    // Fused layer transition: finishes previous layer's MoE residual inject
    // (optionally adding staged CPU cold-expert output into b_sub_ first)
    // and immediately begins the next layer in the SAME Vulkan command buffer!
    //   - next_lw.is_linear == true : attn HC + DeltaNet + HC post + mlp HC + router/shared + copy b_x_
    //   - next_lw.is_linear == false: attn HC + barrier + copy b_x_ (for host QSA indexer)
    void cmd_finish_prev_and_start_next(const LayerWeights& next_lw,
                                        bool has_staged_cpu_sub = false,
                                        float staged_scale = 1.0f) {
        if (has_staged_cpu_sub) {
            cmd_add_staged_vec_to_sub(staged_scale);
        }
        cmd_hc_post();

        if (next_lw.is_linear) {
            cmd_hc_pre(next_lw.attn_hc, true);
            cmd_deltanet_sublayer(next_lw);
            cmd_hc_post();
            cmd_hc_pre(next_lw.mlp_hc, true);
            cmd_moe_router_and_shared(next_lw);
            cmd_copy_x_to_readback();
        } else {
            cmd_hc_pre(next_lw.attn_hc, true);
            barrier_compute_to_transfer();
            cmd_copy_x_to_readback();
        }
    }

    // Fused final layer finish + final HC collapse + LM Head projection in ONE command buffer
    void cmd_finish_last_and_lm_head(const HcWeights& final_hc, const WeightRef& lm_head_w,
                                     bool has_staged_cpu_sub = false, float staged_scale = 1.0f) {
        if (has_staged_cpu_sub) {
            cmd_add_staged_vec_to_sub(staged_scale);
        }
        cmd_hc_post();
        cmd_hc_pre(final_hc, false);
        cmd_lm_head(lm_head_w);
    }

    // LM Head projection: b_x_ -> b_logits_ -> host-cached b_readback_
    void cmd_lm_head(const WeightRef& lm_head_w) {
        cmd_gemv(lm_head_w, b_x_, b_logits_, 0u, 1.0f);
        barrier_compute_to_transfer();
        VkBufferCopy reg{0, 0, (VkDeviceSize)dims_.vocab_size * 4ULL};
        vkCmdCopyBuffer(cmd_, b_logits_.buf, b_readback_.buf, 1, &reg);
    }

    // ------------------------------------------------------------------------
    // 8b. High-Level Batched Layer Blocks (Prefill B <= MAX_PREFILL_B = 16)
    // ------------------------------------------------------------------------
    void cmd_hc_pre_batch(const HcWeights& hc, uint32_t B, bool compute_inject = true) {
        cmd_rmsnorm_batch(b_hyper_, b_hc_norm_, dims_.hidden_size, B * dims_.hc_count,
                          hc.norm_off_f32, dims_.rms_norm_eps, dims_.hc_count);
        barrier_compute();

        cmd_gemm(hc.mix_down, b_hc_norm_, b_hc_down_, B, 0u, 1.0f);
        if (compute_inject && hc.block_inject.valid()) {
            cmd_gemm(hc.block_inject, b_hc_norm_, b_hc_inj_, B, 0u, 1.0f);
        }
        barrier_compute();

        cmd_silu_scale(b_hc_down_, b_hc_down_, B * dims_.hc_lowrank, 1.0f / (float)dims_.hc_count);
        barrier_compute();

        cmd_gemm(hc.mix_up, b_hc_down_, b_hc_up_, B, 0u, 1.0f);
        barrier_compute();

        cmd_hc_mix_collapse_batch(b_hc_norm_, b_hc_up_, b_x_, B);
        barrier_compute();
    }

    void cmd_hc_post_batch(uint32_t B) {
        cmd_hc_residual_inject_batch(b_sub_, b_hc_inj_, b_hyper_, B);
        barrier_compute();
    }

    void cmd_deltanet_sublayer_batch(const LayerWeights& lw, uint32_t B) {
        cmd_gemm(lw.in_proj_qkv, b_x_, b_qkv_, B, 0u, 1.0f);
        cmd_gemm(lw.in_proj_z,   b_x_, b_z_,   B, 0u, 1.0f);
        cmd_gemm(lw.in_proj_ab,  b_x_, b_ab_,  B, 0u, 1.0f);
        barrier_compute();

        cmd_conv1d_silu_batch(lw.sub_idx, b_qkv_, b_qkv_act_, lw.conv_w_off_f32, B);
        barrier_compute();

        cmd_deltanet_step_batch(lw.sub_idx, b_qkv_act_, b_z_, b_ab_, b_aout_, lw.deltanet_misc_off, B);
        barrier_compute();

        cmd_gemm(lw.out_proj, b_aout_, b_sub_, B, 0u, 1.0f);
        barrier_compute();
    }

    void cmd_qsa_proj_batch(const LayerWeights& lw, uint32_t B) {
        cmd_gemm(lw.q_proj,  b_x_, b_q_gate_, B, 0u, 1.0f);
        cmd_gemm(lw.kv_proj, b_x_, b_kv_cur_, B, 0u, 1.0f);
        barrier_compute();
    }

    void cmd_qsa_oproj_batch(const LayerWeights& lw, uint32_t B) {
        cmd_gemm(lw.o_proj, b_aout_, b_sub_, B, 0u, 1.0f);
        barrier_compute();
    }

    void cmd_moe_router_and_shared_batch(const LayerWeights& lw, uint32_t B) {
        cmd_gemm(lw.router_gate,      b_x_, b_router_logits_, B, 0u, 1.0f);
        cmd_gemm(lw.shared_gate_up,   b_x_, b_exp_h_,         B, 2u, 1.0f);
        cmd_gemm(lw.shared_gate_proj, b_x_, b_sg_logit_,      B, 0u, 1.0f);
        barrier_compute();

        cmd_router_topk_batch(b_router_logits_, B);
        cmd_gemm(lw.shared_down, b_exp_h_, b_shared_out_, B, 0u, 1.0f);
        barrier_compute();

        cmd_shared_gate_scale_batch(b_shared_out_, b_sg_logit_, b_sub_, B, false);
        barrier_compute_to_transfer();

        VkDeviceSize r_bytes = (VkDeviceSize)B * ROUTER_TOK_STRIDE * 4ULL;
        VkBufferCopy c_idx{0, 0,                    r_bytes};
        VkBufferCopy c_w  {0, ROUTER_RB_HALF_BYTES, r_bytes};
        vkCmdCopyBuffer(cmd_, b_router_idx_.buf, b_router_rb_.buf, 1, &c_idx);
        vkCmdCopyBuffer(cmd_, b_router_w_.buf,   b_router_rb_.buf, 1, &c_w);
    }

    void cmd_finish_prev_and_start_next_batch(const LayerWeights& next_lw,
                                              uint32_t B,
                                              bool has_staged_cpu_sub = false,
                                              float staged_scale = 1.0f) {
        if (has_staged_cpu_sub) {
            cmd_add_staged_batch_to_sub(B, staged_scale);
        }
        cmd_hc_post_batch(B);

        if (next_lw.is_linear) {
            cmd_hc_pre_batch(next_lw.attn_hc, B, true);
            cmd_deltanet_sublayer_batch(next_lw, B);
            cmd_hc_post_batch(B);
            cmd_hc_pre_batch(next_lw.mlp_hc, B, true);
            cmd_moe_router_and_shared_batch(next_lw, B);
            cmd_copy_x_batch_to_readback(B);
        } else {
            cmd_hc_pre_batch(next_lw.attn_hc, B, true);
            barrier_compute_to_transfer();
            cmd_copy_x_batch_to_readback(B);
        }
    }

    // Finish last layer for batch B, extract last token (B-1) into slot 0 of b_hyper_,
    // run final_hc + LM head for that last token in ONE command buffer!
    void cmd_finish_last_batch_and_lm_head(const HcWeights& final_hc, const WeightRef& lm_head_w,
                                           uint32_t B, bool has_staged_cpu_sub = false,
                                           float staged_scale = 1.0f, bool run_hc_post = true) {
        if (run_hc_post) {
            if (has_staged_cpu_sub) {
                cmd_add_staged_batch_to_sub(B, staged_scale);
            }
            cmd_hc_post_batch(B);
        }
        if (B > 1u) {
            barrier_compute_to_transfer_write();
            VkDeviceSize hc_bytes = (VkDeviceSize)dims_.hc_hidden_size() * 4ULL;
            VkBufferCopy copy_last{(VkDeviceSize)(B - 1u) * hc_bytes, 0, hc_bytes};
            vkCmdCopyBuffer(cmd_, b_hyper_.buf, b_hyper_.buf, 1, &copy_last);
            barrier_transfer_to_compute();
        }
        cmd_hc_pre(final_hc, false);
        cmd_lm_head(lm_head_w);
    }

    // ------------------------------------------------------------------------
    // 9. Host <-> GPU Activation Transfer Helpers
    // ------------------------------------------------------------------------

    // Replicate [hidden_size] embedding across hc_count streams into b_hyper_
    void upload_token_embedding(const float* embed_H) {
        float* dst = (float*)b_stg_up_.mapped;
        for (uint32_t c = 0; c < dims_.hc_count; ++c) {
            std::memcpy(dst + (size_t)c * dims_.hidden_size, embed_H, (size_t)dims_.hidden_size * 4ULL);
        }
        VkDeviceSize nbytes = (VkDeviceSize)dims_.hc_hidden_size() * 4ULL;
        begin_cmd();
        VkBufferCopy reg{0, 0, nbytes};
        vkCmdCopyBuffer(cmd_, b_stg_up_.buf, b_hyper_.buf, 1, &reg);
        submit_and_wait();
    }

    void upload_hyper_full(const float* hyper_4H) {
        upload_to_device(b_hyper_, 0, hyper_4H, (size_t)dims_.hc_hidden_size() * 4ULL);
    }

    void download_hyper_full(float* out_4H) {
        download_from_device(b_hyper_, out_4H, (size_t)dims_.hc_hidden_size() * 4ULL);
    }

    void download_x(float* out_H) {
        download_from_device(b_x_, out_H, (size_t)dims_.hidden_size * 4ULL);
    }

    // Aliases for engine readability (post-HC mixed input vector & 4-stream hyper vector)
    void read_mixed_x(float* dst_H) {
        download_x(dst_H);
    }

    void read_hyper_vec(float* dst_4H) {
        download_hyper_full(dst_4H);
    }

    void write_hyper_vec(const float* src_4H) {
        upload_hyper_full(src_4H);
    }

    // Record copy of b_x_ [H] FP32 into host-cached b_readback_ inside an active command buffer
    // (caller must ensure barrier_compute_to_transfer() has been emitted after writing b_x_)
    void cmd_copy_x_to_readback() {
        VkBufferCopy reg{0, 0, (VkDeviceSize)dims_.hidden_size * 4ULL};
        vkCmdCopyBuffer(cmd_, b_x_.buf, b_readback_.buf, 1, &reg);
    }

    const float* readback_x_ptr() const {
        return (const float*)b_readback_.mapped;
    }

    void stage_host_vec_for_sub(const float* h_vec_H) {
        std::memcpy(b_stg_up_.mapped, h_vec_H, (size_t)dims_.hidden_size * 4ULL);
    }

    void cmd_add_staged_vec_to_sub(float scale = 1.0f) {
        VkBufferCopy reg{0, 0, (VkDeviceSize)dims_.hidden_size * 4ULL};
        vkCmdCopyBuffer(cmd_, b_stg_up_.buf, b_shared_out_.buf, 1, &reg);
        barrier_transfer_to_compute();
        cmd_vec_axpy(b_shared_out_, b_sub_, dims_.hidden_size, scale);
        barrier_compute();
    }

    // Add CPU-computed residual (e.g., cold experts or PLE output) into b_sub_ or b_hyper_
    void add_host_vec_to_sub(const float* h_vec_H, float scale = 1.0f) {
        VkDeviceSize nbytes = (VkDeviceSize)dims_.hidden_size * 4ULL;
        std::memcpy(b_stg_up_.mapped, h_vec_H, nbytes);
        begin_cmd();
        VkBufferCopy reg{0, 0, nbytes};
        vkCmdCopyBuffer(cmd_, b_stg_up_.buf, b_shared_out_.buf, 1, &reg);
        barrier_transfer_to_compute();
        cmd_vec_axpy(b_shared_out_, b_sub_, dims_.hidden_size, scale);
        submit_and_wait();
    }

    void add_host_vec_to_hyper(const float* h_vec_4H, float scale = 1.0f) {
        VkDeviceSize nbytes = (VkDeviceSize)dims_.hc_hidden_size() * 4ULL;
        std::memcpy(b_stg_up_.mapped, h_vec_4H, nbytes);
        begin_cmd();
        VkBufferCopy reg{0, 0, nbytes};
        vkCmdCopyBuffer(cmd_, b_stg_up_.buf, b_hc_up_.buf, 1, &reg);
        barrier_transfer_to_compute();
        cmd_vec_axpy(b_hc_up_, b_hyper_, dims_.hc_hidden_size(), scale);
        submit_and_wait();
    }

    void upload_qsa_indices(const int32_t* indices, uint32_t count) {
        uint32_t n = std::min(count, dims_.qsa_max_indices);
        if (n == 0) return;
        upload_to_device(b_qsa_idx_, 0, indices, (size_t)n * 4ULL);
    }

    void stage_qsa_indices(const int32_t* indices, uint32_t count) {
        uint32_t n = std::min(count, dims_.qsa_max_indices);
        if (n == 0u) return;
        std::memcpy(b_stg_up_.mapped, indices, (size_t)n * 4ULL);
    }

    void cmd_copy_staged_qsa_indices(uint32_t count) {
        uint32_t n = std::min(count, dims_.qsa_max_indices);
        if (n == 0u) return;
        VkBufferCopy reg{0, 0, (VkDeviceSize)n * 4ULL};
        vkCmdCopyBuffer(cmd_, b_stg_up_.buf, b_qsa_idx_.buf, 1, &reg);
        barrier_transfer_to_compute();
    }

    int32_t* stage_qsa_indices_ptr() {
        return reinterpret_cast<int32_t*>(b_stg_up_.mapped);
    }

    void stage_qsa_indices_tok(uint32_t tok_idx, const int32_t* indices, uint32_t count) {
        uint32_t n = std::min(count, std::min(dims_.qsa_max_indices, QSA_IDX_STRIDE));
        if (n == 0u || tok_idx >= MAX_PREFILL_B) return;
        uint8_t* dst = (uint8_t*)b_stg_up_.mapped + (size_t)tok_idx * (size_t)QSA_IDX_STRIDE * 4ULL;
        std::memcpy(dst, indices, (size_t)n * 4ULL);
    }

    void cmd_copy_staged_qsa_indices_batch(const uint32_t* counts, uint32_t B) {
        VkBufferCopy regs[MAX_PREFILL_B];
        uint32_t nreg = 0u;
        const uint32_t limit = std::min(dims_.qsa_max_indices, QSA_IDX_STRIDE);
        const uint32_t Bc = std::min(B, MAX_PREFILL_B);
        for (uint32_t t = 0u; t < Bc; ++t) {
            uint32_t n = std::min(counts[t], limit);
            if (n == 0u) continue;
            VkDeviceSize off = (VkDeviceSize)t * (VkDeviceSize)QSA_IDX_STRIDE * 4ULL;
            regs[nreg++] = {off, off, (VkDeviceSize)n * 4ULL};
        }
        if (nreg > 0u) {
            vkCmdCopyBuffer(cmd_, b_stg_up_.buf, b_qsa_idx_.buf, nreg, regs);
            barrier_transfer_to_compute();
        }
    }

    bool use_legacy_qsa() const { return use_legacy_qsa_; }

    // Instant read after cmd_moe_router_and_shared() + submit_and_wait()
    void read_router_topk(int32_t* out_ids, float* out_weights) const {
        const uint8_t* p = (const uint8_t*)b_router_rb_.mapped;
        std::memcpy(out_ids,     p,       (size_t)dims_.top_k * 4ULL);
        std::memcpy(out_weights, p + 128, (size_t)dims_.top_k * 4ULL);
    }

    // Instant read pointer after cmd_lm_head() + submit_and_wait()
    const float* readback_logits_ptr() const {
        return (const float*)b_readback_.mapped;
    }

    // Batched Host <-> GPU Activation Transfer Helpers (B <= MAX_PREFILL_B)
    void upload_token_embeddings_batch(const float* embeds_BxH, uint32_t B) {
        float* dst = (float*)b_stg_up_.mapped;
        const size_t H  = dims_.hidden_size;
        const size_t HC = dims_.hc_hidden_size();
        for (uint32_t t = 0; t < B; ++t) {
            const float* src = embeds_BxH + (size_t)t * H;
            float* t_dst = dst + (size_t)t * HC;
            for (uint32_t c = 0; c < dims_.hc_count; ++c) {
                std::memcpy(t_dst + (size_t)c * H, src, H * 4ULL);
            }
        }
        VkDeviceSize nbytes = (VkDeviceSize)B * (VkDeviceSize)HC * 4ULL;
        begin_cmd();
        VkBufferCopy reg{0, 0, nbytes};
        vkCmdCopyBuffer(cmd_, b_stg_up_.buf, b_hyper_.buf, 1, &reg);
        submit_and_wait();
    }

    void read_hyper_batch(float* dst_BxHC, uint32_t B) {
        download_from_device(b_hyper_, dst_BxHC, (size_t)B * (size_t)dims_.hc_hidden_size() * 4ULL);
    }

    void write_hyper_batch(const float* src_BxHC, uint32_t B) {
        upload_to_device(b_hyper_, 0, src_BxHC, (size_t)B * (size_t)dims_.hc_hidden_size() * 4ULL);
    }

    void cmd_copy_x_batch_to_readback(uint32_t B) {
        VkBufferCopy reg{0, 0, (VkDeviceSize)B * (VkDeviceSize)dims_.hidden_size * 4ULL};
        vkCmdCopyBuffer(cmd_, b_x_.buf, b_readback_.buf, 1, &reg);
    }

    void stage_host_batch_for_sub(const float* h_BxH, uint32_t B) {
        std::memcpy(b_stg_up_.mapped, h_BxH, (size_t)B * (size_t)dims_.hidden_size * 4ULL);
    }

    void cmd_add_staged_batch_to_sub(uint32_t B, float scale = 1.0f) {
        VkDeviceSize nbytes = (VkDeviceSize)B * (VkDeviceSize)dims_.hidden_size * 4ULL;
        VkBufferCopy reg{0, 0, nbytes};
        vkCmdCopyBuffer(cmd_, b_stg_up_.buf, b_shared_out_.buf, 1, &reg);
        barrier_transfer_to_compute();
        cmd_vec_axpy(b_shared_out_, b_sub_, B * dims_.hidden_size, scale);
        barrier_compute();
    }

    void read_router_topk_batch(uint32_t B, int32_t* out_ids_BxK, float* out_wts_BxK) const {
        const uint8_t* p = (const uint8_t*)b_router_rb_.mapped;
        const int32_t* idx_all = reinterpret_cast<const int32_t*>(p);
        const float*   wts_all = reinterpret_cast<const float*>(p + ROUTER_RB_HALF_BYTES);
        const uint32_t K = dims_.top_k;
        for (uint32_t t = 0; t < B; ++t) {
            std::memcpy(out_ids_BxK + (size_t)t * K, idx_all + (size_t)t * ROUTER_TOK_STRIDE, (size_t)K * 4ULL);
            std::memcpy(out_wts_BxK + (size_t)t * K, wts_all + (size_t)t * ROUTER_TOK_STRIDE, (size_t)K * 4ULL);
        }
    }

    void upload_qsa_indices_tok(uint32_t tok_idx, const int32_t* indices, uint32_t count) {
        uint32_t n = std::min(count, std::min(dims_.qsa_max_indices, QSA_IDX_STRIDE));
        if (n == 0u || tok_idx >= MAX_PREFILL_B) return;
        VkDeviceSize dst_off = (VkDeviceSize)tok_idx * (VkDeviceSize)QSA_IDX_STRIDE * 4ULL;
        upload_to_device(b_qsa_idx_, dst_off, indices, (size_t)n * 4ULL);
    }

    // Direct buffer accessors for custom engine pipelines
    const VkBuf& buf_hyper()         const { return b_hyper_; }
    const VkBuf& buf_x()             const { return b_x_; }
    const VkBuf& buf_sub()           const { return b_sub_; }
    const VkBuf& buf_aout()          const { return b_aout_; }
    const VkBuf& buf_logits()        const { return b_logits_; }
    const VkBuf& buf_kv_cache()      const { return b_kv_cache_; }
    const VkBuf& buf_kv_k()          const { return b_kv_k_; }
    const VkBuf& buf_kv_v()          const { return b_kv_v_; }
    const VkBuf& buf_deltanet_state()const { return b_deltanet_state_; }
    const VkBuf& buf_conv_state()    const { return b_conv_state_; }
    const Qwen4ModelDims& dims()           const { return dims_; }
    const std::string&    gpu_name()       const { return gpu_name_; }
    uint32_t              max_ctx()        const { return max_ctx_; }
    bool                  use_s4_experts() const { return use_s4_experts_; }

    VramReport vram_report() const {
        constexpr double GiB = 1073741824.0;
        VramReport r{};
        r.total_hw_gib     = (double)total_vram_hw_bytes_ / GiB;
        r.budget_cap_gib   = (double)vram_budget_cap_bytes_ / GiB;
        r.backbone_gib     = (double)vram_backbone_bytes_ / GiB;
        r.lm_head_gib      = (double)vram_lm_bytes_ / GiB;
        r.kv_cache_gib     = (double)vram_kv_bytes_ / GiB;
        r.deltanet_gib     = (double)vram_deltanet_bytes_ / GiB;
        r.scratch_misc_gib = (double)vram_scratch_misc_bytes_ / GiB;
        r.hot_experts_gib  = (double)vram_hot_experts_bytes_ / GiB;
        r.total_used_gib   = (double)vram_used_bytes_ / GiB;
        r.hot_expert_slots = expert_cache_.capacity();
        r.max_ctx          = max_ctx_;
        r.use_s4_experts   = use_s4_experts_;
        r.use_s4_kv        = use_s4_kv_;
        return r;
    }

    // ------------------------------------------------------------------------
    // 10. Clean Zero-Leak Teardown
    // ------------------------------------------------------------------------
    void shutdown() {
        if (dev_) {
            vkDeviceWaitIdle(dev_);
            gemv_dsets_.clear();
            ops_dsets_.clear();

            for (auto& b : backbone_slabs_) free_buf(b);
            backbone_slabs_.clear();
            for (auto b : expert_cache_.slabs()) free_buf(b);
            expert_cache_ = GpuHotExpertCache{};

            free_buf(b_lm_head_);
            free_buf(b_kv_cache_);
            free_buf(b_kv_k_);
            free_buf(b_kv_v_);
            free_buf(b_deltanet_state_);
            free_buf(b_conv_state_);
            free_buf(b_misc_);
            free_buf(b_dummy_);
            free_buf(b_hyper_);
            free_buf(b_hc_norm_);
            free_buf(b_hc_down_);
            free_buf(b_hc_up_);
            free_buf(b_hc_inj_);
            free_buf(b_x_);
            free_buf(b_sub_);
            free_buf(b_qkv_);
            free_buf(b_qkv_act_);
            free_buf(b_z_);
            free_buf(b_ab_);
            free_buf(b_q_gate_);
            free_buf(b_kv_cur_);
            free_buf(b_aout_);
            free_buf(b_router_logits_);
            free_buf(b_router_w_);
            free_buf(b_router_idx_);
            free_buf(b_qsa_idx_);
            free_buf(b_qsa_split_);
            free_buf(b_exp_h_);
            free_buf(b_shared_out_);
            free_buf(b_sg_logit_);
            free_buf(b_batch_exp_x_);
            free_buf(b_batch_exp_out_);
            free_buf(b_logits_);
            free_buf(b_cold_expert_);
            free_buf(b_stg_up_);
            free_buf(b_exp_stg_);
            free_buf(b_readback_);
            free_buf(b_router_rb_);

            if (pipe_gemm_s4_)   { vkDestroyPipeline(dev_, pipe_gemm_s4_, nullptr); pipe_gemm_s4_ = VK_NULL_HANDLE; }
            if (gemm_layout_)    { vkDestroyPipelineLayout(dev_, gemm_layout_, nullptr); gemm_layout_ = VK_NULL_HANDLE; }
            if (pipe_gemv_s4_)   { vkDestroyPipeline(dev_, pipe_gemv_s4_, nullptr); pipe_gemv_s4_ = VK_NULL_HANDLE; }
            if (pipe_gemv_bf16_) { vkDestroyPipeline(dev_, pipe_gemv_bf16_, nullptr); pipe_gemv_bf16_ = VK_NULL_HANDLE; }
            if (gemv_layout_)    { vkDestroyPipelineLayout(dev_, gemv_layout_, nullptr); gemv_layout_ = VK_NULL_HANDLE; }
            if (gemv_dsl_)       { vkDestroyDescriptorSetLayout(dev_, gemv_dsl_, nullptr); gemv_dsl_ = VK_NULL_HANDLE; }
            if (p_qsa_s4_splitk_) { vkDestroyPipeline(dev_, p_qsa_s4_splitk_, nullptr); p_qsa_s4_splitk_ = VK_NULL_HANDLE; }
            if (qsa_splitk_pipe_) { vkDestroyPipeline(dev_, qsa_splitk_pipe_, nullptr); qsa_splitk_pipe_ = VK_NULL_HANDLE; }
            if (ops_pipe_)       { vkDestroyPipeline(dev_, ops_pipe_, nullptr); ops_pipe_ = VK_NULL_HANDLE; }
            if (ops_layout_)     { vkDestroyPipelineLayout(dev_, ops_layout_, nullptr); ops_layout_ = VK_NULL_HANDLE; }
            if (ops_dsl_)        { vkDestroyDescriptorSetLayout(dev_, ops_dsl_, nullptr); ops_dsl_ = VK_NULL_HANDLE; }
            if (desc_pool_)      { vkDestroyDescriptorPool(dev_, desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
            if (fence_)          { vkDestroyFence(dev_, fence_, nullptr); fence_ = VK_NULL_HANDLE; }
            if (cmd_pool_)       { vkDestroyCommandPool(dev_, cmd_pool_, nullptr); cmd_pool_ = VK_NULL_HANDLE; }

            vkDestroyDevice(dev_, nullptr);
            dev_ = VK_NULL_HANDLE;
        }
        if (instance_) {
            vkDestroyInstance(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
        }
        vram_used_bytes_        = 0;
        vram_backbone_bytes_    = 0;
        vram_lm_bytes_          = 0;
        vram_kv_bytes_          = 0;
        vram_deltanet_bytes_    = 0;
        vram_scratch_misc_bytes_= 0;
        vram_hot_experts_bytes_ = 0;
        finalized_              = false;
        cmd_recording_          = false;
        use_s4_experts_         = false;
        use_s4_kv_              = false;
    }

private:
    static inline uint64_t align_up(uint64_t v, uint64_t a) {
        return (v + a - 1ULL) & ~(a - 1ULL);
    }

    // ------------------------------------------------------------------------
    // Vulkan 1.2 Device & Pipeline Setup
    // ------------------------------------------------------------------------
    bool init_vulkan_device() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "orochi_qwen4";
        app.apiVersion       = VK_API_VERSION_1_2;

        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &instance_) != VK_SUCCESS) {
            std::fprintf(stderr, "[QWEN4 VK ERR] vkCreateInstance failed\n");
            return false;
        }

        uint32_t nd = 0;
        vkEnumeratePhysicalDevices(instance_, &nd, nullptr);
        if (nd == 0) {
            std::fprintf(stderr, "[QWEN4 VK ERR] No Vulkan 1.2 GPU found\n");
            return false;
        }
        std::vector<VkPhysicalDevice> devs(nd);
        vkEnumeratePhysicalDevices(instance_, &nd, devs.data());

        phys_ = devs[0];
        for (VkPhysicalDevice d : devs) {
            VkPhysicalDeviceProperties pr{};
            vkGetPhysicalDeviceProperties(d, &pr);
            if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                phys_ = d;
                break;
            }
        }

        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys_, &props);
        gpu_name_                 = props.deviceName;
        max_storage_buffer_range_ = props.limits.maxStorageBufferRange;

        vkGetPhysicalDeviceMemoryProperties(phys_, &mem_props_);
        total_vram_hw_bytes_ = 0;
        for (uint32_t i = 0; i < mem_props_.memoryHeapCount; ++i) {
            if (mem_props_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                total_vram_hw_bytes_ = std::max<uint64_t>(total_vram_hw_bytes_, mem_props_.memoryHeaps[i].size);
            }
        }

        uint32_t qc = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qc, nullptr);
        std::vector<VkQueueFamilyProperties> qp(qc);
        vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qc, qp.data());
        qfamily_ = UINT32_MAX;
        for (uint32_t i = 0; i < qc; ++i) {
            if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qfamily_ = i;
                break;
            }
        }
        if (qfamily_ == UINT32_MAX) {
            std::fprintf(stderr, "[QWEN4 VK ERR] No compute queue family available\n");
            return false;
        }

        // Check optional VK_EXT_subgroup_size_control for AMD RDNA Wave32
        std::vector<const char*> dev_exts;
        has_wave32_ctrl_ = false;
#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
        uint32_t ext_cnt = 0;
        vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_cnt, nullptr);
        std::vector<VkExtensionProperties> exts(ext_cnt);
        if (ext_cnt > 0) vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_cnt, exts.data());
        bool has_sg_ext = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0) {
                has_sg_ext = true;
                break;
            }
        }
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sg_feat{};
        sg_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
        if (has_sg_ext) {
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sg_props{};
            sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
            p2.pNext = &sg_props;
            vkGetPhysicalDeviceProperties2(phys_, &p2);

            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &sg_feat;
            vkGetPhysicalDeviceFeatures2(phys_, &f2);

            if (sg_feat.subgroupSizeControl == VK_TRUE &&
                (sg_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                sg_props.minSubgroupSize <= 32u && 32u <= sg_props.maxSubgroupSize) {
                has_wave32_ctrl_ = true;
                dev_exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
            }
        }
#endif

        float prio = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        dqci.queueFamilyIndex = qfamily_;
        dqci.queueCount       = 1;
        dqci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount    = 1;
        dci.pQueueCreateInfos       = &dqci;
        dci.enabledExtensionCount   = (uint32_t)dev_exts.size();
        dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
        if (has_wave32_ctrl_) {
            sg_feat.pNext = nullptr;
            sg_feat.subgroupSizeControl = VK_TRUE;
            dci.pNext = &sg_feat;
        }
#endif
        QWEN4_VK_CHECK(vkCreateDevice(phys_, &dci, nullptr, &dev_));
        vkGetDeviceQueue(dev_, qfamily_, 0, &queue_);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qfamily_;
        cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        QWEN4_VK_CHECK(vkCreateCommandPool(dev_, &cpci, nullptr, &cmd_pool_));

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool        = cmd_pool_;
        cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        QWEN4_VK_CHECK(vkAllocateCommandBuffers(dev_, &cbai, &cmd_));

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        QWEN4_VK_CHECK(vkCreateFence(dev_, &fci, nullptr, &fence_));

        return true;
    }

    bool create_pipelines() {
        // Descriptor pool shared across cached descriptor sets for GEMV (3 bindings) & OPS (8 bindings)
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192u};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets       = 1024u;
        dpci.poolSizeCount = 1u;
        dpci.pPoolSizes    = &dps;
        QWEN4_VK_CHECK(vkCreateDescriptorPool(dev_, &dpci, nullptr, &desc_pool_));

        // 1a. GEMV BF16 pipeline (3 SSBO bindings, 20-byte push constants)
        create_single_pipeline(
            qwen4_gemv_bf16_spv, qwen4_gemv_bf16_spv_len,
            3u, sizeof(GemvPushConstants),
            gemv_dsl_, gemv_layout_, pipe_gemv_bf16_);

        // 1b. GEMV Block-32 S4 pipeline (shares exact 3-SSBO layout & 20-byte push constants)
        create_pipeline_with_layout(
            qwen4_gemv_s4_spv, qwen4_gemv_s4_spv_len,
            gemv_layout_, pipe_gemv_s4_);

        // 1c. Batched GEMM Block-32 S4 pipeline (shares 3-SSBO gemv_dsl_, 32-byte push constants)
        {
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GemmPushConstants)};
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            plci.setLayoutCount         = 1;
            plci.pSetLayouts            = &gemv_dsl_;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges    = &pcr;
            QWEN4_VK_CHECK(vkCreatePipelineLayout(dev_, &plci, nullptr, &gemm_layout_));
            create_pipeline_with_layout(
                qwen4_gemm_s4_spv, qwen4_gemm_s4_spv_len,
                gemm_layout_, pipe_gemm_s4_);
        }

        // 2. Unified Ops pipeline (8 SSBO bindings, 28-byte push constants)
        create_single_pipeline(
            qwen4_ops_spv, qwen4_ops_spv_len,
            8u, sizeof(OpsPushConstants),
            ops_dsl_, ops_layout_, ops_pipe_);

        // 3. Wave32 Split-K FlashAttention-2 QSA pipeline (shares ops_dsl_ & ops_layout_)
        create_pipeline_with_layout(
            qwen4_qsa_splitk_spv, qwen4_qsa_splitk_spv_len,
            ops_layout_, qsa_splitk_pipe_);

        // 4. Wave32 Split-K FlashAttention-2 Split-S4 KV QSA pipeline (shares ops_dsl_ & ops_layout_)
        create_pipeline_with_layout(
            qwen4_qsa_s4_splitk_spv, qwen4_qsa_s4_splitk_spv_len,
            ops_layout_, p_qsa_s4_splitk_);

        return true;
    }

    void create_pipeline_with_layout(const unsigned char* spv, unsigned int spv_len,
                                     VkPipelineLayout layout, VkPipeline& out_pipe) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv_len;
        smci.pCode    = (const uint32_t*)spv;
        VkShaderModule sm = VK_NULL_HANDLE;
        QWEN4_VK_CHECK(vkCreateShaderModule(dev_, &smci, nullptr, &sm));

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName  = "main";
        cpci.layout       = layout;

#ifdef VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT req_sg{};
        req_sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
        req_sg.requiredSubgroupSize = 32u;
        if (has_wave32_ctrl_) {
            cpci.stage.pNext = &req_sg;
        }
#endif

        QWEN4_VK_CHECK(vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &cpci, nullptr, &out_pipe));
        vkDestroyShaderModule(dev_, sm, nullptr);
    }

    void create_single_pipeline(const unsigned char* spv, unsigned int spv_len,
                                uint32_t num_bindings, uint32_t pc_size,
                                VkDescriptorSetLayout& out_dsl,
                                VkPipelineLayout& out_layout,
                                VkPipeline& out_pipe) {
        std::vector<VkDescriptorSetLayoutBinding> binds(num_bindings);
        for (uint32_t i = 0; i < num_bindings; ++i) {
            binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = num_bindings;
        dslci.pBindings    = binds.data();
        QWEN4_VK_CHECK(vkCreateDescriptorSetLayout(dev_, &dslci, nullptr, &out_dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount         = 1;
        plci.pSetLayouts            = &out_dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pcr;
        QWEN4_VK_CHECK(vkCreatePipelineLayout(dev_, &plci, nullptr, &out_layout));

        create_pipeline_with_layout(spv, spv_len, out_layout, out_pipe);
    }

    // ------------------------------------------------------------------------
    // Memory Allocation Helpers (matches OROCHI vk_context.inc conventions)
    // ------------------------------------------------------------------------
    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid = 0) const {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) &&
                ((mem_props_.memoryTypes[i].propertyFlags & req) == req) &&
                ((mem_props_.memoryTypes[i].propertyFlags & forbid) == 0)) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    bool try_make_device_buf(VkDeviceSize sz, VkBufferUsageFlags usage, VkBuf& b) {
        b = VkBuf{};
        b.size            = sz;
        b.is_device_local = true;

        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size        = sz;
        bci.usage       = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev_, &bci, nullptr, &b.buf) != VK_SUCCESS) {
            b.buf = VK_NULL_HANDLE;
            return false;
        }

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev_, b.buf, &req);
        uint32_t mt = find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) {
            vkDestroyBuffer(dev_, b.buf, nullptr);
            b.buf = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize  = req.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev_, &mai, nullptr, &b.mem) != VK_SUCCESS) {
            vkDestroyBuffer(dev_, b.buf, nullptr);
            b.buf = VK_NULL_HANDLE;
            b.mem = VK_NULL_HANDLE;
            return false;
        }
        if (vkBindBufferMemory(dev_, b.buf, b.mem, 0) != VK_SUCCESS) {
            vkFreeMemory(dev_, b.mem, nullptr);
            vkDestroyBuffer(dev_, b.buf, nullptr);
            b.buf = VK_NULL_HANDLE;
            b.mem = VK_NULL_HANDLE;
            return false;
        }

        b.alloc_size = req.size;
        vram_used_bytes_ += req.size;
        return true;
    }

    VkBuf make_device_buf(VkDeviceSize sz, VkBufferUsageFlags usage) {
        VkBuf b{};
        b.size            = sz;
        b.is_device_local = true;

        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size        = sz;
        bci.usage       = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        QWEN4_VK_CHECK(vkCreateBuffer(dev_, &bci, nullptr, &b.buf));

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev_, b.buf, &req);
        uint32_t mt = find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) {
            std::fprintf(stderr, "[QWEN4 VK ERR] No DEVICE_LOCAL memory type\n");
            std::abort();
        }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize  = req.size;
        mai.memoryTypeIndex = mt;
        QWEN4_VK_CHECK(vkAllocateMemory(dev_, &mai, nullptr, &b.mem));
        QWEN4_VK_CHECK(vkBindBufferMemory(dev_, b.buf, b.mem, 0));

        b.alloc_size = req.size;
        vram_used_bytes_ += req.size;
        return b;
    }

    VkBuf make_host_pinned_buf(VkDeviceSize sz, VkBufferUsageFlags usage) {
        VkBuf b{};
        b.size            = sz;
        b.is_device_local = false;

        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size        = sz;
        bci.usage       = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        QWEN4_VK_CHECK(vkCreateBuffer(dev_, &bci, nullptr, &b.buf));

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev_, b.buf, &req);
        VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t mt = find_mem_type(req.memoryTypeBits, want, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) mt = find_mem_type(req.memoryTypeBits, want);

        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize  = req.size;
        mai.memoryTypeIndex = mt;
        QWEN4_VK_CHECK(vkAllocateMemory(dev_, &mai, nullptr, &b.mem));
        QWEN4_VK_CHECK(vkBindBufferMemory(dev_, b.buf, b.mem, 0));
        b.alloc_size = req.size;
        QWEN4_VK_CHECK(vkMapMemory(dev_, b.mem, 0, sz, 0, &b.mapped));
        return b;
    }

    VkBuf make_host_cached_buf(VkDeviceSize sz, VkBufferUsageFlags usage) {
        VkBuf b{};
        b.size            = sz;
        b.is_device_local = false;

        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size        = sz;
        bci.usage       = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        QWEN4_VK_CHECK(vkCreateBuffer(dev_, &bci, nullptr, &b.buf));

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev_, b.buf, &req);
        VkMemoryPropertyFlags want_c = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        VkMemoryPropertyFlags want_f = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t mt = find_mem_type(req.memoryTypeBits, want_c, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) mt = find_mem_type(req.memoryTypeBits, want_f, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) mt = find_mem_type(req.memoryTypeBits, want_f);

        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize  = req.size;
        mai.memoryTypeIndex = mt;
        QWEN4_VK_CHECK(vkAllocateMemory(dev_, &mai, nullptr, &b.mem));
        QWEN4_VK_CHECK(vkBindBufferMemory(dev_, b.buf, b.mem, 0));
        b.alloc_size = req.size;
        QWEN4_VK_CHECK(vkMapMemory(dev_, b.mem, 0, sz, 0, &b.mapped));
        return b;
    }

    void free_buf(VkBuf& b) {
        if (b.mapped && b.mem) { vkUnmapMemory(dev_, b.mem); b.mapped = nullptr; }
        if (b.buf)             { vkDestroyBuffer(dev_, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem) {
            if (b.is_device_local) {
                uint64_t dec = b.alloc_size ? b.alloc_size : b.size;
                vram_used_bytes_ = (vram_used_bytes_ >= dec) ? (vram_used_bytes_ - dec) : 0;
            }
            vkFreeMemory(dev_, b.mem, nullptr);
            b.mem = VK_NULL_HANDLE;
        }
        b.size            = 0;
        b.alloc_size      = 0;
        b.is_device_local = false;
    }

    void upload_to_device(const VkBuf& dst, VkDeviceSize dst_off, const void* src, size_t nbytes) {
        const size_t chunk_sz = (size_t)b_stg_up_.size;
        const uint8_t* p = (const uint8_t*)src;
        for (size_t off = 0; off < nbytes; off += chunk_sz) {
            size_t cur = std::min(chunk_sz, nbytes - off);
            std::memcpy(b_stg_up_.mapped, p + off, cur);
            begin_cmd();
            VkBufferCopy reg{0, dst_off + off, cur};
            vkCmdCopyBuffer(cmd_, b_stg_up_.buf, dst.buf, 1, &reg);
            submit_and_wait();
        }
    }

    void download_from_device(const VkBuf& src, void* dst, size_t nbytes, VkDeviceSize src_off = 0) {
        const size_t chunk_sz = (size_t)b_readback_.size;
        uint8_t* p = (uint8_t*)dst;
        for (size_t off = 0; off < nbytes; off += chunk_sz) {
            size_t cur = std::min(chunk_sz, nbytes - off);
            begin_cmd();
            VkBufferCopy reg{src_off + off, 0, cur};
            vkCmdCopyBuffer(cmd_, src.buf, b_readback_.buf, 1, &reg);
            submit_and_wait();
            std::memcpy(p + off, b_readback_.mapped, cur);
        }
    }

    // ------------------------------------------------------------------------
    // Cached Descriptor Set Lookup (zero per-token vkUpdateDescriptorSets!)
    // ------------------------------------------------------------------------
    struct GemvDsetKey {
        VkBuffer b0, b1, b2;
        bool operator==(const GemvDsetKey& o) const {
            return b0 == o.b0 && b1 == o.b1 && b2 == o.b2;
        }
    };
    struct GemvDsetHash {
        size_t operator()(const GemvDsetKey& k) const {
            uint64_t h = (uint64_t)k.b0 * 0x9E3779B97F4A7C15ULL;
            h ^= (uint64_t)k.b1 * 0xBF58476D1CE4E5B9ULL;
            h ^= (uint64_t)k.b2 * 0x94D049BB133111EBULL;
            return (size_t)(h ^ (h >> 32u));
        }
    };

    struct OpsDsetKey {
        std::array<VkBuffer, 8> b;
        bool operator==(const OpsDsetKey& o) const { return b == o.b; }
    };
    struct OpsDsetHash {
        size_t operator()(const OpsDsetKey& k) const {
            uint64_t h = 0x517CC1B727220A95ULL;
            for (VkBuffer buf : k.b) {
                h = (h * 1099511628211ULL) ^ (uint64_t)buf;
            }
            return (size_t)(h ^ (h >> 32u));
        }
    };

    VkDescriptorSet get_gemv_dset(const VkBuf& w, const VkBuf& x, const VkBuf& y) {
        GemvDsetKey key{w.buf, x.buf, y.buf};
        auto it = gemv_dsets_.find(key);
        if (it != gemv_dsets_.end()) return it->second;

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool     = desc_pool_;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts        = &gemv_dsl_;
        VkDescriptorSet dset = VK_NULL_HANDLE;
        QWEN4_VK_CHECK(vkAllocateDescriptorSets(dev_, &dsai, &dset));

        VkDescriptorBufferInfo dbi[3] = {
            {w.buf, 0, w.size},
            {x.buf, 0, x.size},
            {y.buf, 0, y.size},
        };
        VkWriteDescriptorSet wr[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            wr[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[i].dstSet          = dset;
            wr[i].dstBinding      = i;
            wr[i].descriptorCount = 1;
            wr[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr[i].pBufferInfo     = &dbi[i];
        }
        vkUpdateDescriptorSets(dev_, 3, wr, 0, nullptr);
        gemv_dsets_.emplace(key, dset);
        return dset;
    }

    VkDescriptorSet get_ops_dset(const VkBuf& b0, const VkBuf& b1, const VkBuf& b2, const VkBuf& b3,
                                 const VkBuf& b4, const VkBuf& b5, const VkBuf& b6, const VkBuf& b7) {
        OpsDsetKey key{{b0.buf, b1.buf, b2.buf, b3.buf, b4.buf, b5.buf, b6.buf, b7.buf}};
        auto it = ops_dsets_.find(key);
        if (it != ops_dsets_.end()) return it->second;

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool     = desc_pool_;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts        = &ops_dsl_;
        VkDescriptorSet dset = VK_NULL_HANDLE;
        QWEN4_VK_CHECK(vkAllocateDescriptorSets(dev_, &dsai, &dset));

        const VkBuf* bufs[8] = {&b0, &b1, &b2, &b3, &b4, &b5, &b6, &b7};
        VkDescriptorBufferInfo dbi[8]{};
        VkWriteDescriptorSet   wr[8]{};
        for (uint32_t i = 0; i < 8; ++i) {
            dbi[i] = {bufs[i]->buf, 0, bufs[i]->size};
            wr[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[i].dstSet          = dset;
            wr[i].dstBinding      = i;
            wr[i].descriptorCount = 1;
            wr[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr[i].pBufferInfo     = &dbi[i];
        }
        vkUpdateDescriptorSets(dev_, 8, wr, 0, nullptr);
        ops_dsets_.emplace(key, dset);
        return dset;
    }

    void cmd_gemv_raw(const VkBuf& w_buf, const VkBuf& x_buf, const VkBuf& y_buf,
                      uint32_t M, uint32_t K, uint32_t w_u32_offset,
                      uint32_t mode, float scale, bool is_s4 = false) {
        VkDescriptorSet dset = get_gemv_dset(w_buf, x_buf, y_buf);
        GemvPushConstants pc{M, K, w_u32_offset, mode, scale};
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                          is_s4 ? pipe_gemv_s4_ : pipe_gemv_bf16_);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, gemv_layout_, 0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(cmd_, gemv_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, (M + 3u) >> 2u, 1u, 1u);
    }

    void cmd_gemv_bf16_batch_raw(const VkBuf& w_buf, const VkBuf& x_buf, const VkBuf& y_buf,
                                 uint32_t M, uint32_t K, uint32_t B, uint32_t w_u32_offset,
                                 uint32_t mode, float scale) {
        VkDescriptorSet dset = get_gemv_dset(w_buf, x_buf, y_buf);
        GemvPushConstants pc{M, K, w_u32_offset, mode, scale};
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemv_bf16_);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, gemv_layout_, 0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(cmd_, gemv_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, (M + 3u) >> 2u, B, 1u);
    }

    void cmd_gemm_s4_raw(const VkBuf& w_buf, const VkBuf& x_buf, const VkBuf& y_buf,
                         uint32_t M, uint32_t K, uint32_t B, uint32_t w_u32_offset,
                         uint32_t x_f32_offset, uint32_t y_f32_offset,
                         uint32_t mode, float scale) {
        VkDescriptorSet dset = get_gemv_dset(w_buf, x_buf, y_buf);
        GemmPushConstants pc{M, K, B, w_u32_offset, x_f32_offset, y_f32_offset, mode, scale};
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemm_s4_);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, gemm_layout_, 0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(cmd_, gemm_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, (M + 3u) >> 2u, (B + 15u) >> 4u, 1u);
    }

    void dispatch_ops(VkDescriptorSet dset, const OpsPushConstants& pc, uint32_t gx) {
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, ops_pipe_);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, ops_layout_, 0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(cmd_, ops_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, gx, 1u, 1u);
    }

    void dispatch_qsa_splitk(VkDescriptorSet dset, const OpsPushConstants& pc,
                             uint32_t gx, uint32_t gy = 1u) {
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                          use_s4_kv_ ? p_qsa_s4_splitk_ : qsa_splitk_pipe_);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, ops_layout_, 0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(cmd_, ops_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, gx, gy, 1u);
    }

    // ------------------------------------------------------------------------
    // Member State
    // ------------------------------------------------------------------------
    Qwen4ModelDims dims_{};
    uint32_t       max_ctx_           = 4096;
    uint64_t       vram_cap_override_ = 0;
    bool           use_s4_experts_       = false;
    bool           use_s4_kv_            = false;
    bool           use_legacy_qsa_       = false;
    uint32_t       qsa_split_k_override_ = 0u;
    bool           finalized_            = false;
    bool           cmd_recording_     = false;
    bool           has_wave32_ctrl_   = false;

    // Vulkan core handles
    VkInstance                       instance_  = VK_NULL_HANDLE;
    VkPhysicalDevice                 phys_      = VK_NULL_HANDLE;
    VkDevice                         dev_       = VK_NULL_HANDLE;
    VkQueue                          queue_     = VK_NULL_HANDLE;
    uint32_t                         qfamily_   = 0;
    VkCommandPool                    cmd_pool_  = VK_NULL_HANDLE;
    VkCommandBuffer                  cmd_       = VK_NULL_HANDLE;
    VkFence                          fence_     = VK_NULL_HANDLE;
    VkDescriptorPool                 desc_pool_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    std::string                      gpu_name_;
    uint64_t                         max_storage_buffer_range_ = 0;
    uint64_t                         max_slab_bytes_           = 0;

    // Compute pipelines (4 shaders: BF16 GEMV, Block-32 S4 GEMV, Batched S4 GEMM, Unified Ops)
    VkDescriptorSetLayout gemv_dsl_       = VK_NULL_HANDLE;
    VkPipelineLayout      gemv_layout_    = VK_NULL_HANDLE;
    VkPipelineLayout      gemm_layout_    = VK_NULL_HANDLE;
    VkPipeline            pipe_gemv_bf16_ = VK_NULL_HANDLE;
    VkPipeline            pipe_gemv_s4_   = VK_NULL_HANDLE;
    VkPipeline            pipe_gemm_s4_   = VK_NULL_HANDLE;

    VkDescriptorSetLayout ops_dsl_          = VK_NULL_HANDLE;
    VkPipelineLayout      ops_layout_       = VK_NULL_HANDLE;
    VkPipeline            ops_pipe_         = VK_NULL_HANDLE;
    VkPipeline            qsa_splitk_pipe_  = VK_NULL_HANDLE;
    VkPipeline            p_qsa_s4_splitk_  = VK_NULL_HANDLE;

    std::unordered_map<GemvDsetKey, VkDescriptorSet, GemvDsetHash> gemv_dsets_;
    std::unordered_map<OpsDsetKey,  VkDescriptorSet, OpsDsetHash>  ops_dsets_;

    // Planning counters before finalize_allocations()
    std::vector<uint64_t> planned_slab_bytes_;
    uint64_t              planned_lm_bytes_ = 0;
    uint32_t              planned_misc_f32_ = 0;

    // VRAM accounting
    uint64_t total_vram_hw_bytes_     = 0;
    uint64_t vram_budget_cap_bytes_   = 0;
    uint64_t vram_used_bytes_         = 0;
    uint64_t vram_backbone_bytes_     = 0;
    uint64_t vram_lm_bytes_           = 0;
    uint64_t vram_kv_bytes_           = 0;
    uint64_t vram_deltanet_bytes_     = 0;
    uint64_t vram_scratch_misc_bytes_ = 0;
    uint64_t vram_hot_experts_bytes_  = 0;
    uint64_t kv_layer_stride_u32_     = 0;
    uint64_t dn_state_bytes_          = 0;
    uint64_t conv_state_bytes_        = 0;

    // Device-local weight & state buffers
    std::vector<VkBuf> backbone_slabs_;
    VkBuf              b_lm_head_{};
    VkBuf              b_kv_cache_{};
    VkBuf              b_kv_k_{};
    VkBuf              b_kv_v_{};
    VkBuf              b_deltanet_state_{};
    VkBuf              b_conv_state_{};
    VkBuf              b_misc_{};
    VkBuf              b_dummy_{};

    // Device-local scratch activation buffers
    VkBuf b_hyper_{};
    VkBuf b_hc_norm_{};
    VkBuf b_hc_down_{};
    VkBuf b_hc_up_{};
    VkBuf b_hc_inj_{};
    VkBuf b_x_{};
    VkBuf b_sub_{};
    VkBuf b_qkv_{};
    VkBuf b_qkv_act_{};
    VkBuf b_z_{};
    VkBuf b_ab_{};
    VkBuf b_q_gate_{};
    VkBuf b_kv_cur_{};
    VkBuf b_aout_{};
    VkBuf b_router_logits_{};
    VkBuf b_router_w_{};
    VkBuf b_router_idx_{};
    VkBuf b_qsa_idx_{};
    VkBuf b_qsa_split_{};
    VkBuf b_exp_h_{};
    VkBuf b_shared_out_{};
    VkBuf b_sg_logit_{};
    VkBuf b_batch_exp_x_{};
    VkBuf b_batch_exp_out_{};
    VkBuf b_logits_{};
    VkBuf b_cold_expert_{};

    // Host-pinned / host-cached transfer buffers
    VkBuf b_stg_up_{};
    VkBuf b_exp_stg_{};
    VkBuf b_readback_{};
    VkBuf b_router_rb_{};

    // Budgeted BF16 Hot-Expert Cache
    GpuHotExpertCache expert_cache_;
};

} // namespace orochi::qwen4
