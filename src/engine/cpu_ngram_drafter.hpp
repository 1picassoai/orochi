#pragma once
// cpu_ngram_drafter.hpp — Zero-RAM Suffix-Hash N-Gram Concrete Strategy (OROCHI-CPU)
//
// Default fallback ISpecDrafter when no neural draft artifact (MTP / EAGLE-3 / External GGUF)
// is configured. Adds 0 MB RAM and 0 trunk tap overhead.
//
// Level 7 header: depends only on Level 6 `cpu_spec_drafter.hpp`, pure C++17, -fno-rtti compliant.

#include "cpu_spec_drafter.hpp"

#include <chrono>
#include <cstdint>
#include <vector>

namespace orochi::cpu_moe {

class NgramSpecDrafter final : public ISpecDrafter {
public:
    explicit NgramSpecDrafter(int min_match = 2, int max_match = 16, int max_probes = 64)
        : min_match_(min_match), max_match_(max_match), max_probes_(max_probes) {}

    const char* mode_name() const override { return "ngram"; }

    TrunkTapSpec required_trunk_taps() const override { return {}; }

    bool is_neural_drafter() const override { return false; }

    void prepare_prefill(ISpecSlotState* /*slot_state*/,
                         const TrunkTapView& /*taps*/,
                         const int32_t* /*tokens*/,
                         int /*pos0*/,
                         int /*n_tokens*/) override {}

    void sync_verified(ISpecSlotState* /*slot_state*/,
                       const TrunkTapView& /*taps*/,
                       int32_t /*anchor_tok*/,
                       int /*anchor_pos*/,
                       const int32_t* /*accepted_toks*/,
                       int /*n_accepted*/) override {}

    bool draft_greedy(ISpecSlotState* /*slot_state*/,
                      const SpecDraftRequest& req,
                      DraftResult& out) override {
        out = DraftResult{};
        if (!req.context_tokens || req.context_tokens->empty() || req.max_k <= 0) {
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const auto& ctx = *req.context_tokens;
        size_t lcp = 0;
        const size_t min_len = (synced_tokens_.size() < ctx.size()) ? synced_tokens_.size() : ctx.size();
        while (lcp < min_len && synced_tokens_[lcp] == ctx[lcp]) ++lcp;
        if (lcp < synced_tokens_.size()) {
            ngram_.reset();
            ngram_.observe_batch(ctx);
            synced_tokens_ = ctx;
        } else {
            for (size_t i = lcp; i < ctx.size(); ++i) {
                ngram_.observe(ctx[i]);
            }
            if (lcp < ctx.size()) {
                synced_tokens_.insert(synced_tokens_.end(),
                                      ctx.begin() + static_cast<ptrdiff_t>(lcp),
                                      ctx.end());
            }
        }
        out.ngram_match_len = ngram_.draft(req.max_k, out.tokens, min_match_, max_match_, max_probes_);
        out.from_external = false;
        out.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return !out.tokens.empty();
    }

    bool draft_stochastic(ISpecSlotState* slot_state,
                          const SpecDraftRequest& req,
                          float /*temp*/, float /*top_p*/, int /*top_k*/,
                          std::mt19937_64& /*rng*/,
                          DraftResult& out) override {
        // Point-mass N-gram proposals (empty distributions => exact residual sampling in SpeculativeDecoder)
        return draft_greedy(slot_state, req, out);
    }

    void reset() override {
        ngram_.reset();
        synced_tokens_.clear();
    }

private:
    int                  min_match_  = 2;
    int                  max_match_  = 16;
    int                  max_probes_ = 64;
    NgramDrafter         ngram_;
    std::vector<int32_t> synced_tokens_;
};

} // namespace orochi::cpu_moe
