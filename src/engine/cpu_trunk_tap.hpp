#pragma once
// cpu_trunk_tap.hpp — Generic Trunk Hidden-State Tap Contract (OROCHI-CPU)
//
// Decouples `CpuMoeEngine` from all speculative drafter internals (1-tap Native MTP,
// 3-tap EAGLE-3, Medusa, or future drafters) with ZERO overhead when no taps are configured.
//
// Level 0 header: zero engine includes, pure C++17, -fno-rtti compliant.

#include <vector>

namespace orochi::cpu_moe {

struct TrunkTapSpec {
    std::vector<int> aux_layer_ids;         // Sorted unique layer indices [0 .. n_layer-1] (e.g. {2, 15, 27} or {20, 24, 28, 32, 36})
    bool             capture_attn_input   = false; // True to capture pre-attention input [B, H] (after hc_pre / attn_norm) instead of post-layer h
    bool             capture_final_normed = false; // True for post-output_norm MTP (Qwen3.5/3.6)
    bool             capture_final_raw    = false; // True for pre-output_norm MTP (DeepSeek-V3/GLM-5)

    bool empty() const {
        return aux_layer_ids.empty() && !capture_final_normed && !capture_final_raw;
    }
};

// Zero-copy read-only view of captured trunk hidden states from the latest forward_batch_logits() call.
struct TrunkTapView {
    int pos0     = 0;
    int n_tokens = 0;
    int n_embd   = 0;

    // Layer taps in exact order of TrunkTapSpec::aux_layer_ids; each pointer has [n_tokens * n_embd] floats.
    const int*          layer_ids        = nullptr;
    const float* const* layer_ptrs       = nullptr;
    int                 n_layers         = 0;

    const float*        final_normed_ptr = nullptr; // [n_tokens * n_embd] or nullptr
    const float*        final_raw_ptr    = nullptr; // [n_tokens * n_embd] or nullptr

    bool valid_for(int expected_tokens) const {
        return n_tokens == expected_tokens && n_tokens > 0 && n_embd > 0;
    }
};

// Abstract trunk tap interface (allows UniversalSpecHeadDrafter to be unit-tested with mock trunks!)
class ITrunkHiddenTap {
public:
    virtual ~ITrunkHiddenTap() = default;
    virtual void set_aux_hidden_layers(const TrunkTapSpec& spec) = 0;
    virtual TrunkTapView aux_hidden_states() const = 0;
};

} // namespace orochi::cpu_moe
