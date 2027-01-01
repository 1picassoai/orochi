#pragma once
// cpu_spec_drafter.hpp — GoF Strategy Interface for Speculative Drafters (OROCHI-CPU)
//
// Decouples `CpuContinuousBatchScheduler` and `CpuMoeHttpServer` from every concrete
// drafter implementation:
//   - `UniversalSpecHeadDrafter` (1-tap Native MTP & 3-tap EAGLE-3)
//   - `ExternalModelDrafter`     (small full-transformer draft model sharing trunk CpuPool)
//   - `NgramSpecDrafter`         (zero-RAM prompt/history suffix fallback)
//
// Performance Invariant:
//   Virtual calls occur AT MOST once per speculative round (10-40 ms -> ~1 ns overhead).
//   All per-layer, per-head, per-expert, and SIMD inner loops stay 100% static/non-virtual.
//
// Level 6 header: depends only on Level 0-5 headers, pure C++17, -fno-rtti compliant.

#include "cpu_kv_tier.hpp"
#include "cpu_moe_speculative.hpp"
#include "cpu_spec_slot_state.hpp"
#include "cpu_trunk_tap.hpp"

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

namespace orochi::cpu_moe {

struct SpecDraftRequest {
    const std::vector<int32_t>* context_tokens = nullptr; // Full synced token history ending with anchor
    int32_t anchor_token = -1;
    int     cur_pos      = 0;                             // Current trunk KV length (anchor is at cur_pos)
    int     max_k        = 4;
    float   conf_stop    = 0.55f;
    float   conf_extend  = 0.88f;
    int     base_k       = 4;
    int     min_k        = 1;
    bool    dynamic_k    = true;
};

class ISpecDrafter {
public:
    virtual ~ISpecDrafter() = default;

    // Human/API identifier ("mtp", "eagle3", "draft", "ngram", "off")
    virtual const char* mode_name() const = 0;

    // Declares which trunk layers must be captured (empty => zero trunk capture overhead!)
    virtual TrunkTapSpec required_trunk_taps() const = 0;

    // True if drafter participates in AutoHybrid alongside N-gram (false for pure NgramSpecDrafter)
    virtual bool is_neural_drafter() const = 0;

    // Maximum neural tokens this drafter proposes per round (used to align ThroughputGovernor arms).
    virtual int max_k_cap() const { return 8; }

    // Allocate per-slot opaque state (stored inside CpuSlotState & O(1) swapped into PassivatedActorState!)
    virtual std::unique_ptr<ISpecSlotState> create_slot_state() const { return nullptr; }

    // Called after each prefill chunk on `slot_state` with trunk taps captured for tokens[pos0..pos0+n_tokens-1].
    virtual void prepare_prefill(ISpecSlotState* slot_state,
                                 const TrunkTapView& taps,
                                 const int32_t* tokens,
                                 int pos0,
                                 int n_tokens) = 0;

    // Called after each speculative verify step with exact verified trunk taps + accepted tokens.
    // `taps` holds trunk captures for `[anchor_tok, draft_0 .. draft_{K-1}]` starting at `anchor_pos`.
    // `accepted_toks[0..n_accepted-1]` are the accepted draft tokens (`n_accepted` in [0..K]).
    virtual void sync_verified(ISpecSlotState* slot_state,
                               const TrunkTapView& taps,
                               int32_t anchor_tok,
                               int anchor_pos,
                               const int32_t* accepted_toks,
                               int n_accepted) = 0;

    // Propose up to req.max_k draft tokens (greedy temp <= 0).
    virtual bool draft_greedy(ISpecSlotState* slot_state,
                              const SpecDraftRequest& req,
                              DraftResult& out) = 0;

    // Batched multi-slot greedy drafting across B independent slots (reads shared head/LM weights ONCE!).
    // Default implementation loops serially so non-batched drafters (ExternalModel, Ngram, mocks) need no changes.
    virtual void draft_greedy_batch(ISpecSlotState* const* slot_states,
                                    const SpecDraftRequest* reqs,
                                    int B,
                                    DraftResult* outs) {
        if (!slot_states || !reqs || !outs || B <= 0) return;
        for (int b = 0; b < B; ++b) {
            outs[b] = DraftResult{};
            draft_greedy(slot_states[b], reqs[b], outs[b]);
        }
    }

    // Batched multi-slot verified-token KV/hidden sync across B independent slots (reads head weights ONCE!).
    // Default implementation loops serially for non-batched drafters.
    virtual void sync_verified_batch(ISpecSlotState* const* slot_states,
                                     const TrunkTapView* taps,
                                     const int32_t* anchor_toks,
                                     const int* anchor_pos,
                                     const int32_t* const* accepted_toks,
                                     const int* n_accepted,
                                     int B) {
        if (!slot_states || !taps || !anchor_toks || !anchor_pos || !n_accepted || B <= 0) return;
        for (int b = 0; b < B; ++b) {
            sync_verified(slot_states[b],
                          taps[b],
                          anchor_toks[b],
                          anchor_pos[b],
                          accepted_toks ? accepted_toks[b] : nullptr,
                          n_accepted[b]);
        }
    }

    // Propose up to req.max_k draft tokens + exact q_i(v) distributions (stochastic temp > 0).
    virtual bool draft_stochastic(ISpecSlotState* slot_state,
                                  const SpecDraftRequest& req,
                                  float temp, float top_p, int top_k,
                                  std::mt19937_64& rng,
                                  DraftResult& out) = 0;

    // Called when trunk KV rolls back to `new_pos` (> 0) for partial prefix reuse so drafter KV
    // retains [0 .. new_pos - 1] cleanly instead of resetting cold.
    virtual void rollback_slot(ISpecSlotState* /*slot_state*/, int /*new_pos*/) {}

    // Reset drafter's global scratch / active KV state (e.g. on /api/brain/reset or slot switch).
    virtual void reset() = 0;

    // Drafter KV memory telemetry (aggregated into /health without concrete downcasts!)
    virtual KvTierStats kv_stats() const { return {}; }
};

} // namespace orochi::cpu_moe
