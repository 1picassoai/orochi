#pragma once
// cpu_external_drafter.hpp — Full External Draft Model Strategy (OROCHI-CPU)
//
// Encapsulates a secondary smaller `CpuMoeEngine` (e.g. Qwen3.5-0.8B / Gemma-4-E2B)
// sharing the trunk's `CpuPool` (zero extra OS threads!), LCP sync/rollback, chunked
// catch-up, optional lm_head compression, and greedy + lossless stochastic drafting.
//
// Level 7 header: depends only on Level 0-6 headers, pure C++17, -fno-rtti compliant.

#include "cpu_moe_engine.hpp"
#include "cpu_runtime_config.hpp"
#include "cpu_spec_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace orochi::cpu_moe {

class ExternalModelDrafter final : public ISpecDrafter {
public:
    ExternalModelDrafter() = default;
    ~ExternalModelDrafter() override { unload(); }

    ExternalModelDrafter(const ExternalModelDrafter&) = delete;
    ExternalModelDrafter& operator=(const ExternalModelDrafter&) = delete;

    bool load(CpuMoeEngine& target,
              const std::string& draft_path,
              const CpuRuntimeConfig& cfg) {
        unload();
        if (!target.is_loaded() || draft_path.empty()) return false;

        // Share target's single CpuPool to eliminate dual-pool spin thrashing!
        draft_engine_.pool.attach_shared(&target.pool);

        CpuRuntimeConfig load_cfg = cfg;
        load_cfg.n_threads = std::max(1, target.pool.n_threads);
        load_cfg.max_ctx   = target.max_context();

        if (!draft_engine_.load(draft_path, load_cfg)) {
            return false;
        }
        if (draft_engine_.vocab_size() != target.vocab_size()) {
            std::fprintf(stderr,
                         "[OROCHI-CPU SPEC WARN] Draft vocab (%d) != target vocab (%d) — skipping external draft\n",
                         draft_engine_.vocab_size(), target.vocab_size());
            draft_engine_.unload();
            return false;
        }

        const std::string& qmode = cfg.draft_lm_head_quant;
        if (qmode == "q2_k" || qmode == "Q2_K") {
            draft_engine_.compress_lm_head(GGML_Q2_K);
        } else if (qmode == "q4_0" || qmode == "Q4_0") {
            draft_engine_.compress_lm_head(GGML_Q4_0);
        }

        vocab_size_ = draft_engine_.vocab_size();
        max_ctx_    = std::min(draft_engine_.max_context(), target.max_context());
        logits_buf_.resize(static_cast<size_t>(vocab_size_), 0.0f);
        synced_tokens_.clear();
        loaded_ = true;
        return true;
    }

    void unload() {
        draft_engine_.unload();
        synced_tokens_.clear();
        logits_buf_.clear();
        vocab_size_ = 0;
        max_ctx_    = 0;
        loaded_     = false;
    }

    bool is_loaded() const { return loaded_ && draft_engine_.is_loaded(); }
    const std::string& model_name() const { return draft_engine_.model_name(); }
    std::string arch_name() const { return draft_engine_.arch_name(); }
    const CpuMoeEngine& engine() const { return draft_engine_; }

    const char* mode_name() const override { return "draft"; }

    TrunkTapSpec required_trunk_taps() const override { return {}; }

    bool is_neural_drafter() const override { return loaded_; }

    void prepare_prefill(ISpecSlotState* /*slot_state*/,
                         const TrunkTapView& /*taps*/,
                         const int32_t* /*tokens*/,
                         int /*pos0*/,
                         int /*n_tokens*/) override {
        // External draft syncs lazily via LCP on solo draft calls so multi-slot prefill incurs zero overhead.
    }

    void sync_verified(ISpecSlotState* /*slot_state*/,
                       const TrunkTapView& /*taps*/,
                       int32_t /*anchor_tok*/,
                       int /*anchor_pos*/,
                       const int32_t* /*accepted_toks*/,
                       int /*n_accepted*/) override {
        // External draft syncs via exact LCP against req.context_tokens at the start of each draft round.
    }

    bool draft_greedy(ISpecSlotState* /*slot_state*/,
                      const SpecDraftRequest& req,
                      DraftResult& out) override {
        out = DraftResult{};
        if (!is_loaded() || !req.context_tokens || req.context_tokens->empty() || req.max_k <= 0) {
            return false;
        }
        const auto& ctx = *req.context_tokens;
        if (static_cast<int>(ctx.size()) >= max_ctx_ - 2) return false;

        const auto t0 = std::chrono::steady_clock::now();
        if (!sync_context_and_eval_last(ctx)) return false;

        draft_engine_.checkpoint_state();

        SpeculativeConfig scfg;
        scfg.dynamic_k         = req.dynamic_k;
        scfg.base_draft_len    = req.base_k;
        scfg.min_draft_len     = req.min_k;
        scfg.max_draft_len     = req.max_k;
        scfg.draft_conf_stop   = req.conf_stop;
        scfg.draft_conf_extend = req.conf_extend;

        out.tokens.reserve(static_cast<size_t>(req.max_k));
        out.from_external = true;

        float p_top1 = 1.0f;
        int32_t tok = req.dynamic_k
            ? SpeculativeDecoder::argmax_with_top1_prob(logits_buf_.data(), vocab_size_, p_top1)
            : SpeculativeDecoder::argmax(logits_buf_.data(), vocab_size_);
        out.tokens.push_back(tok);
        if (!draft_engine_.is_eos(tok)) {
            for (int j = 1; j < req.max_k && static_cast<int>(synced_tokens_.size()) < max_ctx_ - 2; ++j) {
                if (!SpeculativeDecoder::should_continue_draft(scfg, j, req.max_k, p_top1)) break;
                const int p = static_cast<int>(synced_tokens_.size());
                if (!draft_engine_.forward_batch_logits(&tok, p, 1, logits_buf_.data(), true)) break;
                synced_tokens_.push_back(tok);
                tok = req.dynamic_k
                    ? SpeculativeDecoder::argmax_with_top1_prob(logits_buf_.data(), vocab_size_, p_top1)
                    : SpeculativeDecoder::argmax(logits_buf_.data(), vocab_size_);
                out.tokens.push_back(tok);
                if (draft_engine_.is_eos(tok)) break;
            }
        }
        out.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return !out.tokens.empty();
    }

    bool draft_stochastic(ISpecSlotState* slot_state,
                          const SpecDraftRequest& req,
                          float temp, float top_p, int top_k,
                          std::mt19937_64& rng,
                          DraftResult& out) override {
        if (temp <= 1e-6f) {
            return draft_greedy(slot_state, req, out);
        }
        out = DraftResult{};
        if (!is_loaded() || !req.context_tokens || req.context_tokens->empty() || req.max_k <= 0) {
            return false;
        }
        const auto& ctx = *req.context_tokens;
        if (static_cast<int>(ctx.size()) >= max_ctx_ - 2) return false;

        const auto t0 = std::chrono::steady_clock::now();
        if (!sync_context_and_eval_last(ctx)) return false;

        draft_engine_.checkpoint_state();

        SpeculativeConfig scfg;
        scfg.dynamic_k         = req.dynamic_k;
        scfg.base_draft_len    = req.base_k;
        scfg.min_draft_len     = req.min_k;
        scfg.max_draft_len     = req.max_k;
        scfg.draft_conf_stop   = req.conf_stop;
        scfg.draft_conf_extend = req.conf_extend;

        auto sample_dist = [&](const float* lg, std::vector<float>& probs_out, float& out_p_tok) -> int32_t {
            SpeculativeDecoder::compute_filtered_probs(lg, vocab_size_, temp, top_p, top_k, probs_out);
            std::uniform_real_distribution<double> udist(0.0, 1.0);
            const double r = udist(rng);
            double acc = 0.0;
            int32_t last_nz = 0;
            for (int v = 0; v < vocab_size_; ++v) {
                const float pv = probs_out[static_cast<size_t>(v)];
                if (pv <= 0.0f) continue;
                last_nz = v;
                acc += static_cast<double>(pv);
                if (acc >= r) {
                    out_p_tok = pv;
                    return v;
                }
            }
            out_p_tok = probs_out[static_cast<size_t>(last_nz)];
            return last_nz;
        };

        out.from_external = true;
        out.tokens.reserve(static_cast<size_t>(req.max_k));
        out.distributions.reserve(static_cast<size_t>(req.max_k));

        std::vector<float> qprob;
        float p_tok = 1.0f;
        int32_t tok = sample_dist(logits_buf_.data(), qprob, p_tok);
        out.tokens.push_back(tok);
        out.distributions.push_back(std::move(qprob));

        if (!draft_engine_.is_eos(tok)) {
            for (int j = 1; j < req.max_k && static_cast<int>(synced_tokens_.size()) < max_ctx_ - 2; ++j) {
                if (!SpeculativeDecoder::should_continue_draft(scfg, j, req.max_k, p_tok)) break;
                const int p = static_cast<int>(synced_tokens_.size());
                if (!draft_engine_.forward_batch_logits(&tok, p, 1, logits_buf_.data(), true)) break;
                synced_tokens_.push_back(tok);
                std::vector<float> qp;
                tok = sample_dist(logits_buf_.data(), qp, p_tok);
                out.tokens.push_back(tok);
                out.distributions.push_back(std::move(qp));
                if (draft_engine_.is_eos(tok)) break;
            }
        }
        out.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return !out.tokens.empty();
    }

    void reset() override {
        if (draft_engine_.is_loaded()) draft_engine_.reset_state();
        synced_tokens_.clear();
    }

    KvTierStats kv_stats() const override {
        return is_loaded() ? draft_engine_.kv_stats() : KvTierStats{};
    }

private:
    bool sync_context_and_eval_last(const std::vector<int32_t>& ctx) {
        size_t dl = 0;
        const size_t min_d = std::min(synced_tokens_.size(), ctx.size());
        while (dl < min_d && synced_tokens_[dl] == ctx[dl]) ++dl;

        if (dl < synced_tokens_.size()) {
            if (dl > 0 && draft_engine_.can_rollback_to(static_cast<int>(dl))) {
                draft_engine_.rollback_to(static_cast<int>(dl));
                synced_tokens_.resize(dl);
            } else {
                draft_engine_.reset_state();
                synced_tokens_.clear();
                dl = 0;
            }
        }

        if (dl < ctx.size()) {
            constexpr int PF = 32;
            for (size_t i = dl; i < ctx.size(); i += static_cast<size_t>(PF)) {
                const int n = static_cast<int>(std::min<size_t>(PF, ctx.size() - i));
                const bool is_last = (i + static_cast<size_t>(n) == ctx.size());
                if (!draft_engine_.forward_batch_logits(ctx.data() + i, static_cast<int>(i), n,
                                                        is_last ? logits_buf_.data() : nullptr, true)) {
                    return false;
                }
                synced_tokens_.insert(synced_tokens_.end(),
                                      ctx.begin() + static_cast<ptrdiff_t>(i),
                                      ctx.begin() + static_cast<ptrdiff_t>(i + static_cast<size_t>(n)));
            }
            return true;
        }

        // Exact match: step back 1 token so logits_buf_ holds fresh logits for ctx.back()
        if (dl > 0 && draft_engine_.can_rollback_to(static_cast<int>(dl - 1))) {
            draft_engine_.rollback_to(static_cast<int>(dl - 1));
            synced_tokens_.resize(dl - 1);
            const int32_t last_t = ctx[dl - 1];
            if (!draft_engine_.forward_batch_logits(&last_t, static_cast<int>(dl - 1), 1,
                                                    logits_buf_.data(), true)) {
                return false;
            }
            synced_tokens_.push_back(last_t);
            return true;
        }
        return false;
    }

    CpuMoeEngine         draft_engine_;
    std::vector<int32_t> synced_tokens_;
    std::vector<float>   logits_buf_;
    int                  vocab_size_ = 0;
    int                  max_ctx_    = 0;
    bool                 loaded_     = false;
};

} // namespace orochi::cpu_moe
