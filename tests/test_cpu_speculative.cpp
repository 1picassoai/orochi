// test_cpu_speculative.cpp - ASan/UBSan verification suite for:
//   1. Exact 100% mathematical losslessness of orochi::cpu_moe::SpeculativeDecoder (200+ steps, 0%/50%/100%/partial)
//   2. Exact save_state() + rollback_to() KV & DeltaNet recurrent state invariants
//   3. Exact EOS, max_new_tokens, stochastic rejection sampling, and hybrid external/N-gram fallback
//   4. NgramDrafter code-repetition speedup (>= 3.0 tokens/step, < 0.05 ms latency)
//   5. OROCHI_CPU_UI_HTML branding, zero-innerHTML security, zero em/en dash, and balanced HTML tags
//
// Compile & run:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc tests/test_cpu_speculative.cpp -o /tmp/test_cpu_speculative && /tmp/test_cpu_speculative

#include "engine/cpu_moe_speculative.hpp"
#include "server/orochi_cpu_ui.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

using namespace orochi::cpu_moe;

static int g_passed = 0;
static int g_failed = 0;

static void check_true(const char* label, bool cond) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n", label);
    }
}

static void check_eq_int(const char* label, int got, int expected) {
    if (got == expected) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s: expected %d, got %d\n", label, expected, got);
    }
}

static void check_eq_vec(const char* label,
                         const std::vector<int32_t>& got,
                         const std::vector<int32_t>& expected) {
    if (got == expected) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s: size got=%zu expected=%zu\n",
                     label, got.size(), expected.size());
        const size_t n = std::min(got.size(), expected.size());
        for (size_t i = 0; i < n; ++i) {
            if (got[i] != expected[i]) {
                std::fprintf(stderr, "  first mismatch at idx %zu: got=%d expected=%d\n",
                             i, got[i], expected[i]);
                break;
            }
        }
    }
}

// ============================================================================
// Synthetic Stateful MoE Target Engine (Models BOTH Attention KV + DeltaNet State)
// ============================================================================
struct SyntheticMoETarget {
    static constexpr int kVocab = 64;
    static constexpr int32_t kEosId = 63;

    std::vector<int32_t> kv_tokens;
    uint64_t recurrent_state = 0x123456789ABCDEF0ULL;

    // Snapshots saved on save_state() + each step inside forward_batch_logits()
    int saved_base_pos = -1;
    std::vector<uint64_t> recurrent_snapshots; // index d -> state at length (saved_base_pos + d)

    int save_calls = 0;
    int forward_calls = 0;
    int rollback_calls = 0;
    bool invariant_ok = true;

    // Optional scripted token sequence (if non-empty, logits peak strongly at scripted[pos])
    std::vector<int32_t> scripted_outputs;
    int prompt_len = 0;

    static inline uint64_t mix_recurrent(uint64_t state, int32_t tok, int pos) {
        uint64_t x = state ^ (static_cast<uint64_t>(static_cast<uint32_t>(tok)) * 0x9E3779B97F4A7C15ULL)
                           ^ (static_cast<uint64_t>(pos + 1) * 0xBF58476D1CE4E5B9ULL);
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        return x;
    }

    int vocab_size() const { return kVocab; }

    void reset_with_prompt(const std::vector<int32_t>& prompt_prefix) {
        kv_tokens.clear();
        recurrent_state = 0x123456789ABCDEF0ULL;
        saved_base_pos = -1;
        recurrent_snapshots.clear();
        save_calls = 0;
        forward_calls = 0;
        rollback_calls = 0;
        invariant_ok = true;
        prompt_len = static_cast<int>(prompt_prefix.size());
        for (size_t i = 0; i < prompt_prefix.size(); ++i) {
            kv_tokens.push_back(prompt_prefix[i]);
            recurrent_state = mix_recurrent(recurrent_state, prompt_prefix[i], static_cast<int>(i));
        }
    }

    void fill_logits_for_current_state(int step_pos, float* row) const {
        // Compute logits that strictly depend on BOTH full KV history and recurrent_state.
        uint64_t h = recurrent_state ^ (static_cast<uint64_t>(kv_tokens.size()) * 0x517CC1B727220A95ULL);
        if (!kv_tokens.empty()) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(kv_tokens.back())) * 0x2545F4914F6CDD1DULL;
        }
        int32_t winner = static_cast<int32_t>((h >> 17) % (kVocab - 1)); // avoid accidental EOS unless scripted
        const int gen_idx = step_pos - prompt_len;
        if (!scripted_outputs.empty() && gen_idx >= 0 &&
            static_cast<size_t>(gen_idx) < scripted_outputs.size()) {
            // Only emit the scripted winner if KV/recurrent state hasn't been corrupted!
            // Fold a subtle parity check on kv_tokens size == step_pos + 1.
            if (static_cast<int>(kv_tokens.size()) == step_pos + 1) {
                winner = scripted_outputs[static_cast<size_t>(gen_idx)];
            }
        }
        for (int v = 0; v < kVocab; ++v) {
            uint64_t vh = mix_recurrent(h, v, step_pos);
            float base = static_cast<float>(vh & 0xFFu) * 0.01f;
            row[v] = (v == winner) ? (10.0f + base) : base;
        }
    }

    void save_state() {
        ++save_calls;
        saved_base_pos = static_cast<int>(kv_tokens.size());
        recurrent_snapshots.clear();
        recurrent_snapshots.push_back(recurrent_state);
    }

    bool forward_batch_logits(const int32_t* tokens, int pos, int n_tokens, float* logits_out) {
        ++forward_calls;
        if (pos != static_cast<int>(kv_tokens.size()) || n_tokens <= 0) {
            invariant_ok = false;
            return false;
        }
        for (int i = 0; i < n_tokens; ++i) {
            const int cur_pos = pos + i;
            kv_tokens.push_back(tokens[i]);
            recurrent_state = mix_recurrent(recurrent_state, tokens[i], cur_pos);
            if (saved_base_pos >= 0) {
                recurrent_snapshots.push_back(recurrent_state);
            }
            fill_logits_for_current_state(cur_pos, logits_out + static_cast<size_t>(i) * kVocab);
        }
        return true;
    }

    void rollback_to(int new_pos) {
        ++rollback_calls;
        if (new_pos < 0 || new_pos > static_cast<int>(kv_tokens.size())) {
            invariant_ok = false;
            return;
        }
        if (saved_base_pos < 0 || new_pos < saved_base_pos) {
            invariant_ok = false;
            return;
        }
        const int delta = new_pos - saved_base_pos;
        if (delta < 0 || static_cast<size_t>(delta) >= recurrent_snapshots.size()) {
            invariant_ok = false;
            return;
        }
        kv_tokens.resize(static_cast<size_t>(new_pos));
        recurrent_state = recurrent_snapshots[static_cast<size_t>(delta)];
    }

    TargetHooks hooks() {
        TargetHooks h;
        h.vocab_size = kVocab;
        h.save_state = [this]() { this->save_state(); };
        h.forward_batch_logits = [this](const int32_t* toks, int p, int n, float* out) {
            return this->forward_batch_logits(toks, p, n, out);
        };
        h.rollback_to = [this](int new_pos) { this->rollback_to(new_pos); };
        return h;
    }
};

// Reference 1-token-at-a-time greedy decoder (ground truth oracle).
static std::vector<int32_t> run_reference_1tok(SyntheticMoETarget& target,
                                               int32_t anchor,
                                               int start_pos,
                                               int max_new_tokens,
                                               int32_t eos_id = -1) {
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(max_new_tokens));
    std::vector<float> logits(static_cast<size_t>(target.vocab_size()));
    int pos = start_pos;
    int32_t cur = anchor;
    for (int step = 0; step < max_new_tokens; ++step) {
        target.save_state();
        bool ok = target.forward_batch_logits(&cur, pos, 1, logits.data());
        if (!ok) break;
        int32_t nxt = SpeculativeDecoder::argmax(logits.data(), target.vocab_size());
        out.push_back(nxt);
        ++pos;
        cur = nxt;
        if (eos_id >= 0 && nxt == eos_id) break;
    }
    return out;
}

// ============================================================================
// Test 1: 100% Mathematical Losslessness Across 240 Steps & All Acceptance Regimes
// ============================================================================
static void test_mathematical_losslessness() {
    const std::vector<int32_t> prompt_prefix = {3, 11, 27, 42, 9, 15, 31, 5};
    const int32_t first_anchor = 19;
    const int start_pos = static_cast<int>(prompt_prefix.size());
    constexpr int kNumTokens = 240;

    // Ground truth 1-token-at-a-time decode
    SyntheticMoETarget ref_engine;
    ref_engine.reset_with_prompt(prompt_prefix);
    const std::vector<int32_t> ref_tokens =
        run_reference_1tok(ref_engine, first_anchor, start_pos, kNumTokens);
    check_eq_int("ref generated 240 tokens", static_cast<int>(ref_tokens.size()), kNumTokens);

    enum class Regime { ZeroPct, FiftyPct, HundredPct, SweepRejectIdx };
    const Regime regimes[] = {
        Regime::ZeroPct, Regime::FiftyPct, Regime::HundredPct, Regime::SweepRejectIdx
    };
    const char* regime_names[] = {
        "0% acceptance", "50% acceptance", "100% acceptance", "partial rejection sweep j=0..K-1"
    };
    const int ks[] = {1, 4, 5, 6};

    for (int r = 0; r < 4; ++r) {
        for (int K : ks) {
            SyntheticMoETarget spec_engine;
            spec_engine.reset_with_prompt(prompt_prefix);

            SpeculativeConfig cfg;
            cfg.mode = DraftMode::ExternalOnly;
            cfg.max_draft_len = K;
            cfg.temperature = 0.0f;
            SpeculativeDecoder dec(cfg);

            int step_counter = 0;
            dec.set_external_drafter([&](const std::vector<int32_t>& ctx, int max_k) {
                // Number of already generated tokens equals ctx.size() - (prompt_prefix.size() + 1)
                const int gen_so_far = static_cast<int>(ctx.size()) - (start_pos + 1);
                std::vector<int32_t> drafts;
                drafts.reserve(static_cast<size_t>(max_k));

                int reject_at = max_k; // default: accept all
                if (regimes[r] == Regime::ZeroPct) {
                    reject_at = 0;
                } else if (regimes[r] == Regime::FiftyPct) {
                    reject_at = max_k / 2;
                } else if (regimes[r] == Regime::HundredPct) {
                    reject_at = max_k;
                } else {
                    reject_at = (max_k > 0) ? (step_counter % max_k) : 0;
                }
                ++step_counter;

                for (int i = 0; i < max_k; ++i) {
                    const int idx = gen_so_far + i;
                    int32_t truth = (idx >= 0 && idx < kNumTokens) ? ref_tokens[static_cast<size_t>(idx)] : 0;
                    if (i < reject_at) {
                        drafts.push_back(truth);
                    } else {
                        drafts.push_back((truth + 1 + i) % (SyntheticMoETarget::kVocab - 1));
                    }
                }
                return drafts;
            });

            std::vector<int32_t> full_prompt = prompt_prefix;
            full_prompt.push_back(first_anchor);

            const std::vector<int32_t> got =
                dec.generate(spec_engine.hooks(), full_prompt, first_anchor, start_pos, kNumTokens);

            char label[128];
            std::snprintf(label, sizeof(label), "lossless %s K=%d tokens", regime_names[r], K);
            check_eq_vec(label, got, ref_tokens);

            std::snprintf(label, sizeof(label), "lossless %s K=%d KV exact", regime_names[r], K);
            check_eq_vec(label, spec_engine.kv_tokens, ref_engine.kv_tokens);

            std::snprintf(label, sizeof(label), "lossless %s K=%d recurrent hash exact", regime_names[r], K);
            check_true(label, spec_engine.recurrent_state == ref_engine.recurrent_state);

            std::snprintf(label, sizeof(label), "lossless %s K=%d engine invariants", regime_names[r], K);
            check_true(label, spec_engine.invariant_ok &&
                              spec_engine.save_calls == static_cast<int>(dec.stats().total_steps) &&
                              spec_engine.rollback_calls == static_cast<int>(dec.stats().total_steps));

            const auto& st = dec.stats();
            if (regimes[r] == Regime::ZeroPct) {
                check_true("0% acc rate == 0", st.acceptance_rate < 1e-9);
                check_true("0% avg tok/step == 1.0", std::fabs(st.avg_tokens_per_step - 1.0) < 1e-9);
            } else if (regimes[r] == Regime::HundredPct && K >= 4) {
                check_true("100% acc rate == 1.0", std::fabs(st.acceptance_rate - 1.0) < 1e-9);
                check_true("100% avg tok/step >= K", st.avg_tokens_per_step >= static_cast<double>(K));
            }
            check_true("stats to_json valid", st.to_json().find("\"avg_tokens_per_step\":") != std::string::npos);
        }
    }
}

// ============================================================================
// Test 2: Exact EOS & max_new_tokens Boundary Invariants
// ============================================================================
static void test_eos_and_boundaries() {
    const std::vector<int32_t> prompt_prefix = {1, 2, 3, 4};
    const int32_t anchor = 5;
    const int start_pos = static_cast<int>(prompt_prefix.size());

    // Place EOS at different positions relative to K=5:
    //   pos 0 (first draft), pos 2 (mid-draft), pos 5 (bonus token), pos 7 (second step)
    const int eos_positions[] = {0, 2, 5, 7};
    for (int eos_at : eos_positions) {
        std::vector<int32_t> scripted(16);
        for (int i = 0; i < 16; ++i) {
            scripted[static_cast<size_t>(i)] = (i == eos_at) ? SyntheticMoETarget::kEosId : (10 + i);
        }

        SyntheticMoETarget ref;
        ref.reset_with_prompt(prompt_prefix);
        ref.scripted_outputs = scripted;
        const auto ref_toks = run_reference_1tok(ref, anchor, start_pos, 16, SyntheticMoETarget::kEosId);

        // Test BOTH oracle draft (hits EOS inside draft) and wrong draft (hits EOS as corrected token)
        for (int oracle = 0; oracle < 2; ++oracle) {
            SyntheticMoETarget eng;
            eng.reset_with_prompt(prompt_prefix);
            eng.scripted_outputs = scripted;

            SpeculativeConfig cfg;
            cfg.mode = DraftMode::ExternalOnly;
            cfg.max_draft_len = 5;
            cfg.eos_token_ids = {SyntheticMoETarget::kEosId};
            SpeculativeDecoder dec(cfg);

            dec.set_external_drafter([&](const std::vector<int32_t>& ctx, int max_k) {
                const int gen_so_far = static_cast<int>(ctx.size()) - (start_pos + 1);
                std::vector<int32_t> d;
                for (int i = 0; i < max_k; ++i) {
                    const int idx = gen_so_far + i;
                    if (oracle && idx < static_cast<int>(scripted.size())) {
                        d.push_back(scripted[static_cast<size_t>(idx)]);
                    } else {
                        d.push_back(55); // guaranteed mismatch
                    }
                }
                return d;
            });

            std::vector<int32_t> full_prompt = prompt_prefix;
            full_prompt.push_back(anchor);
            const auto got = dec.generate(eng.hooks(), full_prompt, anchor, start_pos, 16);

            char label[96];
            std::snprintf(label, sizeof(label), "EOS at %d oracle=%d tokens exact", eos_at, oracle);
            check_eq_vec(label, got, ref_toks);

            std::snprintf(label, sizeof(label), "EOS at %d oracle=%d KV len exact", eos_at, oracle);
            check_eq_vec(label, eng.kv_tokens, ref.kv_tokens);

            std::snprintf(label, sizeof(label), "EOS at %d oracle=%d recurrent exact", eos_at, oracle);
            check_true(label, eng.recurrent_state == ref.recurrent_state && eng.invariant_ok);
        }
    }
}

// ============================================================================
// Test 3: Exact Lossless Stochastic Rejection Sampling (temp > 0)
// ============================================================================
static void test_stochastic_rejection_sampling() {
    constexpr int V = 5;
    const float target_logits[V] = {1.2f, 0.4f, -0.3f, 2.0f, 0.0f};
    const float temp = 0.8f;

    // Exact target probabilities p = softmax(logits / temp)
    double p_exact[V] = {};
    double sum_p = 0.0;
    for (int v = 0; v < V; ++v) {
        p_exact[v] = std::exp(static_cast<double>(target_logits[v]) / static_cast<double>(temp));
        sum_p += p_exact[v];
    }
    for (int v = 0; v < V; ++v) p_exact[v] /= sum_p;

    // Biased draft distribution q (deliberately different from p)
    const std::vector<float> q_biased = {0.45f, 0.25f, 0.15f, 0.10f, 0.05f};

    TargetHooks hooks;
    hooks.vocab_size = V;
    hooks.save_state = []() {};
    hooks.rollback_to = [](int) {};
    hooks.forward_batch_logits = [&](const int32_t*, int, int n_tokens, float* out) {
        for (int i = 0; i < n_tokens; ++i) {
            std::memcpy(out + static_cast<size_t>(i) * V, target_logits, sizeof(target_logits));
        }
        return true;
    };

    // Case A: Full draft distribution q_biased
    {
        SpeculativeConfig cfg;
        cfg.temperature = temp;
        cfg.rng_seed = 0xCAFEBABE1234ULL;
        SpeculativeDecoder dec(cfg);

        std::mt19937_64 draft_rng(0x11223344ULL);
        std::discrete_distribution<int> q_dist(q_biased.begin(), q_biased.end());

        constexpr int kTrials = 30000;
        int counts[V] = {};
        for (int t = 0; t < kTrials; ++t) {
            DraftResult dr;
            dr.tokens = {static_cast<int32_t>(q_dist(draft_rng))};
            dr.distributions = {q_biased};
            dr.from_external = true;
            StepResult sr = dec.verify_and_accept(hooks, 0, 0, dr, 1);
            if (sr.ok && !sr.accepted_tokens.empty()) {
                counts[sr.accepted_tokens[0]]++;
            }
        }
        double tvd = 0.0;
        for (int v = 0; v < V; ++v) {
            const double emp = static_cast<double>(counts[v]) / static_cast<double>(kTrials);
            tvd += 0.5 * std::fabs(emp - p_exact[v]);
        }
        check_true("stochastic rejection (full q) TVD < 0.015", tvd < 0.015);
    }

    // Case B: One-hot point-mass draft (N-gram with temperature > 0)
    {
        SpeculativeConfig cfg;
        cfg.temperature = temp;
        cfg.rng_seed = 0xDEADBEEF5678ULL;
        SpeculativeDecoder dec(cfg);

        constexpr int kTrials = 30000;
        int counts[V] = {};
        for (int t = 0; t < kTrials; ++t) {
            DraftResult dr;
            dr.tokens = {static_cast<int32_t>(t % V)}; // arbitrary deterministic draft token, no distribution
            dr.from_external = false;
            StepResult sr = dec.verify_and_accept(hooks, 0, 0, dr, 1);
            if (sr.ok && !sr.accepted_tokens.empty()) {
                counts[sr.accepted_tokens[0]]++;
            }
        }
        double tvd = 0.0;
        for (int v = 0; v < V; ++v) {
            const double emp = static_cast<double>(counts[v]) / static_cast<double>(kTrials);
            tvd += 0.5 * std::fabs(emp - p_exact[v]);
        }
        check_true("stochastic rejection (one-hot N-gram) TVD < 0.015", tvd < 0.015);
    }

    // Case C: Large-vocab top_k + top_p filtered stochastic rejection sampling (ZERO tail garbage!)
    {
        constexpr int kLargeV = 4096;
        std::vector<float> big_logits(kLargeV, -1.5f); // 4091 noisy tail tokens that would leak in unfiltered softmax!
        big_logits[10] = 6.0f;
        big_logits[20] = 5.4f;
        big_logits[30] = 4.9f;
        big_logits[40] = 4.2f;
        big_logits[50] = 3.5f;

        const float t_filt = 0.6f;
        const float top_p = 0.90f;
        const int top_k = 4;

        std::vector<float> p_filt;
        SpeculativeDecoder::compute_filtered_probs(big_logits.data(), kLargeV, t_filt, top_p, top_k, p_filt);
        check_true("filtered probs zero out tail token 100", p_filt[100] == 0.0f);
        check_true("filtered probs zero out 5th token (top_k=4)", p_filt[50] == 0.0f);
        double p_sum = 0.0;
        for (float v : p_filt) p_sum += static_cast<double>(v);
        check_true("filtered probs sum to 1.0", std::fabs(p_sum - 1.0) < 1e-5);

        TargetHooks lhooks;
        lhooks.vocab_size = kLargeV;
        lhooks.save_state = []() {};
        lhooks.rollback_to = [](int) {};
        lhooks.forward_batch_logits = [&](const int32_t*, int, int n_tokens, float* out) {
            for (int i = 0; i < n_tokens; ++i) {
                std::memcpy(out + static_cast<size_t>(i) * kLargeV, big_logits.data(), kLargeV * sizeof(float));
            }
            return true;
        };

        // Draft proposes unfiltered/garbage tail tokens 50% of the time — target MUST reject 100% of tail tokens!
        SpeculativeConfig cfg;
        cfg.temperature = t_filt;
        cfg.top_p = top_p;
        cfg.top_k = top_k;
        cfg.rng_seed = 0x51525354ULL;
        SpeculativeDecoder dec(cfg);

        std::vector<float> q_bad(kLargeV, 0.0f);
        q_bad[10] = 0.25f; q_bad[20] = 0.25f; q_bad[100] = 0.25f; q_bad[50] = 0.25f;
        const int32_t q_ids[4] = {10, 20, 100, 50};

        constexpr int kTrials = 12000;
        std::vector<int> counts(kLargeV, 0);
        int tail_leaks = 0;
        for (int t = 0; t < kTrials; ++t) {
            DraftResult dr;
            dr.tokens = {q_ids[t & 3]};
            dr.distributions = {q_bad};
            dr.from_external = true;
            StepResult sr = dec.verify_and_accept(lhooks, 0, 0, dr, 1);
            if (sr.ok && !sr.accepted_tokens.empty()) {
                int32_t tok = sr.accepted_tokens[0];
                counts[static_cast<size_t>(tok)]++;
                if (p_filt[static_cast<size_t>(tok)] == 0.0f) tail_leaks++;
            }
        }
        check_eq_int("filtered stochastic rejection has ZERO tail leaks on V=4096", tail_leaks, 0);
        double tvd = 0.0;
        for (int v = 0; v < kLargeV; ++v) {
            const double emp = static_cast<double>(counts[static_cast<size_t>(v)]) / static_cast<double>(kTrials);
            tvd += 0.5 * std::fabs(emp - static_cast<double>(p_filt[static_cast<size_t>(v)]));
        }
        check_true("filtered stochastic rejection (V=4096 top_k+top_p) TVD < 0.02", tvd < 0.02);
    }
}

// ============================================================================
// Test 4: Hybrid External DraftFn + Automatic Fallback to NgramDrafter
// ============================================================================
static void test_hybrid_fallback() {
    const std::vector<int32_t> pattern = {10, 11, 12, 13, 14, 15, 16, 17};
    std::vector<int32_t> prompt;
    for (int rep = 0; rep < 3; ++rep) {
        prompt.insert(prompt.end(), pattern.begin(), pattern.end());
    }
    const int32_t anchor = pattern[0];
    const int start_pos = static_cast<int>(prompt.size());

    std::vector<int32_t> scripted;
    for (int i = 0; i < 40; ++i) {
        scripted.push_back(pattern[static_cast<size_t>((i + 1) % pattern.size())]);
    }

    SyntheticMoETarget ref;
    ref.reset_with_prompt(prompt);
    ref.scripted_outputs = scripted;
    const auto ref_toks = run_reference_1tok(ref, anchor, start_pos, 40);

    // Hybrid drafter: alternates returning external drafts vs empty (forcing N-gram fallback)
    SyntheticMoETarget eng;
    eng.reset_with_prompt(prompt);
    eng.scripted_outputs = scripted;

    SpeculativeConfig cfg;
    cfg.mode = DraftMode::AutoHybrid;
    cfg.max_draft_len = 5;
    SpeculativeDecoder dec(cfg);

    int ext_calls = 0;
    dec.set_external_drafter([&](const std::vector<int32_t>& ctx, int max_k) -> std::vector<int32_t> {
        ++ext_calls;
        if (ext_calls % 2 == 0) {
            return {}; // Trigger automatic fallback to NgramDrafter
        }
        const int gen_so_far = static_cast<int>(ctx.size()) - (start_pos + 1);
        std::vector<int32_t> d;
        for (int i = 0; i < max_k && gen_so_far + i < static_cast<int>(scripted.size()); ++i) {
            d.push_back(scripted[static_cast<size_t>(gen_so_far + i)]);
        }
        return d;
    });

    std::vector<int32_t> full_prompt = prompt;
    full_prompt.push_back(anchor);
    const auto got = dec.generate(eng.hooks(), full_prompt, anchor, start_pos, 40);

    check_eq_vec("hybrid fallback output exact", got, ref_toks);
    check_true("hybrid used external steps", dec.stats().external_draft_steps > 0);
    check_true("hybrid fell back to ngram steps", dec.stats().ngram_draft_steps > 0);
    check_true("hybrid avg tokens/step >= 4.0", dec.stats().avg_tokens_per_step >= 4.0);

    // Direct Engine& template overload sanity check (no TargetHooks boilerplate required)
    SyntheticMoETarget direct_eng;
    direct_eng.reset_with_prompt(prompt);
    direct_eng.scripted_outputs = scripted;
    SpeculativeDecoder direct_dec;
    DraftResult dr;
    dr.tokens = {scripted[0], scripted[1], 60, scripted[3]}; // reject at index 2
    StepResult dsr = direct_dec.verify_and_accept(direct_eng, anchor, start_pos, dr);
    check_true("direct Engine& overload ok", dsr.ok && direct_eng.invariant_ok);
    check_eq_int("direct Engine& accepted 2 drafts", dsr.n_accepted, 2);
    check_eq_int("direct Engine& emitted 3 tokens", static_cast<int>(dsr.accepted_tokens.size()), 3);
    check_eq_int("direct Engine& rollback pos == start_pos + 3", dsr.next_pos, start_pos + 3);
    check_eq_int("direct Engine& KV len == start_pos + 3", static_cast<int>(direct_eng.kv_tokens.size()), start_pos + 3);
}

// ============================================================================
// Test 5: NgramDrafter Code Repetition Speedup (>= 3.0 tok/step & < 0.05 ms)
// ============================================================================
static void test_ngram_code_repetition_speedup() {
    // Realistic repeating code-edit pattern (e.g. TypeScript/React component + CRUD handler edits).
    // Token IDs in [0..60] representing structural code tokens (keywords, identifiers, punctuation).
    const std::vector<int32_t> block_a = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
    };
    const std::vector<int32_t> block_b = {
        20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    };
    const std::vector<int32_t> block_c = {
        35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48
    };

    std::vector<int32_t> prompt;
    prompt.insert(prompt.end(), block_a.begin(), block_a.end());
    prompt.insert(prompt.end(), block_b.begin(), block_b.end());
    prompt.insert(prompt.end(), block_c.begin(), block_c.end());

    // Generated code edits: reuses block_a, block_b, block_c with small local edits (changed var/prop tokens)
    std::vector<int32_t> edited_gen;
    auto append_edited = [&](const std::vector<int32_t>& blk, int edit_idx, int32_t new_tok) {
        for (size_t i = 0; i < blk.size(); ++i) {
            edited_gen.push_back((static_cast<int>(i) == edit_idx) ? new_tok : blk[i]);
        }
    };
    for (int round = 0; round < 4; ++round) {
        append_edited(block_a, 7, 50 + (round % 4));
        append_edited(block_b, 5, 54 + (round % 4));
        append_edited(block_c, 9, 58 + (round % 3));
    }

    const int32_t anchor = block_a[0];
    const int start_pos = static_cast<int>(prompt.size());
    const int gen_len = static_cast<int>(edited_gen.size()) - 1;
    std::vector<int32_t> scripted(edited_gen.begin() + 1, edited_gen.end());

    SyntheticMoETarget ref;
    ref.reset_with_prompt(prompt);
    ref.scripted_outputs = scripted;
    const auto ref_toks = run_reference_1tok(ref, anchor, start_pos, gen_len);

    SyntheticMoETarget eng;
    eng.reset_with_prompt(prompt);
    eng.scripted_outputs = scripted;

    SpeculativeConfig cfg;
    cfg.mode = DraftMode::NgramOnly;
    cfg.max_draft_len = 6;
    cfg.ngram_min_match = 2;
    SpeculativeDecoder dec(cfg);

    std::vector<int32_t> full_prompt = prompt;
    full_prompt.push_back(anchor);
    const auto got = dec.generate(eng.hooks(), full_prompt, anchor, start_pos, gen_len);

    check_eq_vec("NgramDrafter code edit output exact", got, ref_toks);
    check_true("NgramDrafter code edit KV exact", eng.kv_tokens == ref.kv_tokens && eng.invariant_ok);

    const auto& st = dec.stats();
    std::printf("[INFO] NgramDrafter code-edit stats: steps=%llu emitted=%llu acc_rate=%.2f%% avg_tok_per_step=%.2f\n",
                static_cast<unsigned long long>(st.total_steps),
                static_cast<unsigned long long>(st.total_emitted),
                st.acceptance_rate * 100.0,
                st.avg_tokens_per_step);
    check_true("NgramDrafter avg_tokens_per_step >= 3.0 on code repetition",
               st.avg_tokens_per_step >= 3.0);

    // Latency stress test on 8,192-token prompt history
    NgramDrafter perf_drafter;
    perf_drafter.reserve(8500);
    for (int i = 0; i < 8192; ++i) {
        perf_drafter.observe(static_cast<int32_t>((i * 13 + (i / 16) * 7) % 1024));
    }
    std::vector<int32_t> out;
    constexpr int kBenchIters = 1000;
    const auto t0 = std::chrono::steady_clock::now();
    int total_drafted = 0;
    for (int i = 0; i < kBenchIters; ++i) {
        perf_drafter.draft(6, out);
        total_drafted += static_cast<int>(out.size());
        perf_drafter.observe(static_cast<int32_t>(i % 64));
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kBenchIters);
    std::printf("[INFO] NgramDrafter 8K-history latency: %.5f ms/draft (total_drafted=%d)\n",
                avg_ms, total_drafted);
    check_true("NgramDrafter latency < 0.05 ms even on 8K context", avg_ms < 0.05);
}

// ============================================================================
// Test 6: OROCHI_CPU_UI_HTML Integrity, Security & Balanced HTML Tag Audit
// ============================================================================
static bool verify_balanced_html_tags(const std::string& html, std::string& err_out) {
    static const std::unordered_set<std::string> kVoidTags = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr"
    };
    std::vector<std::string> stack;
    size_t i = 0;
    const size_t n = html.size();

    while (i < n) {
        if (html[i] != '<') {
            ++i;
            continue;
        }
        // Skip HTML comments <!-- ... -->
        if (html.compare(i, 4, "<!--") == 0) {
            size_t end = html.find("-->", i + 4);
            if (end == std::string::npos) {
                err_out = "unclosed HTML comment";
                return false;
            }
            i = end + 3;
            continue;
        }
        // Skip <!doctype ...>
        if (i + 1 < n && html[i + 1] == '!') {
            size_t gt = html.find('>', i + 2);
            if (gt == std::string::npos) {
                err_out = "unclosed declaration tag";
                return false;
            }
            i = gt + 1;
            continue;
        }

        const bool closing = (i + 1 < n && html[i + 1] == '/');
        size_t name_start = closing ? (i + 2) : (i + 1);
        size_t p = name_start;
        while (p < n && (std::isalnum(static_cast<unsigned char>(html[p])) || html[p] == '-')) {
            ++p;
        }
        if (p == name_start) {
            ++i;
            continue;
        }
        std::string tag = html.substr(name_start, p - name_start);
        for (char& c : tag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

        // Find end of tag '>' respecting quotes
        bool in_sq = false, in_dq = false;
        size_t gt = p;
        while (gt < n) {
            char c = html[gt];
            if (!in_dq && c == '\'') in_sq = !in_sq;
            else if (!in_sq && c == '"') in_dq = !in_dq;
            else if (!in_sq && !in_dq && c == '>') break;
            ++gt;
        }
        if (gt >= n) {
            err_out = "unterminated tag <" + tag;
            return false;
        }
        const bool self_closing = (!closing && gt > p && html[gt - 1] == '/');
        i = gt + 1;

        if (closing) {
            if (stack.empty() || stack.back() != tag) {
                err_out = "mismatched closing tag </" + tag + ">";
                return false;
            }
            stack.pop_back();
        } else if (!self_closing && kVoidTags.find(tag) == kVoidTags.end()) {
            // Raw text elements (<script>, <style>): jump straight to matching closing tag
            if (tag == "script" || tag == "style") {
                std::string close_pat = "</" + tag + ">";
                size_t close_pos = html.find(close_pat, i);
                if (close_pos == std::string::npos) {
                    err_out = "missing " + close_pat;
                    return false;
                }
                i = close_pos + close_pat.size();
            } else {
                stack.push_back(tag);
            }
        }
    }

    if (!stack.empty()) {
        err_out = "unclosed tag <" + stack.back() + ">";
        return false;
    }
    return true;
}

static void test_orochi_cpu_ui_html() {
    const char* global_ptr = OROCHI_CPU_UI_HTML;
    const char* ns_ptr = orochi::OROCHI_CPU_UI_HTML;
    check_true("OROCHI_CPU_UI_HTML non-null", global_ptr != nullptr);
    check_true("orochi::OROCHI_CPU_UI_HTML alias matches", ns_ptr == global_ptr);

    const std::string html(OROCHI_CPU_UI_HTML);
    check_true("HTML size > 8 KB", html.size() > 8192);

    // Branding & strict palette checks
    check_true("contains OROCHI-CPU", html.find("OROCHI-CPU") != std::string::npos);
    check_true("contains 0 GB VRAM", html.find("0 GB VRAM") != std::string::npos);
    check_true("contains compact 4-stat bar (SPEED/TTFT/RAM/CONTEXT)",
               html.find("statTps") != std::string::npos &&
               html.find("statTtft") != std::string::npos &&
               html.find("statRam") != std::string::npos &&
               html.find("statContext") != std::string::npos);
    check_true("no corporate branding", html.find("1PICASSOAI") == std::string::npos);
    check_true("Compile: Off default", html.find("Compile: Off") != std::string::npos);
    check_true("contains obsidian #050507", html.find("#050507") != std::string::npos);
    check_true("contains crimson #e11d48", html.find("#e11d48") != std::string::npos);
    check_true("contains emerald #10b981", html.find("#10b981") != std::string::npos);

    // Required endpoints & connect snippets
    check_true("contains /v1/chat/completions", html.find("/v1/chat/completions") != std::string::npos);
    check_true("contains /api/models", html.find("/api/models") != std::string::npos);
    check_true("contains /api/switch", html.find("/api/switch") != std::string::npos);
    check_true("contains /health", html.find("/health") != std::string::npos);
    check_true("contains Claude Code snippet", html.find("Claude Code") != std::string::npos);
    check_true("contains curl snippet", html.find("curl") != std::string::npos);

    // Required 8 everyday developer prompt chips
    const char* chips[] = {
        "React Component",
        "TypeScript Generic Helper",
        "Tailwind Responsive Nav",
        "Node Express API",
        "Python FastAPI",
        "PostgreSQL CTE",
        "Next.js Server Action",
        "Bash / Docker Script"
    };
    for (const char* chip : chips) {
        std::string lbl = std::string("contains prompt chip: ") + chip;
        check_true(lbl.c_str(), html.find(chip) != std::string::npos);
    }

    // Strict XSS security: ZERO innerHTML / outerHTML / insertAdjacentHTML / document.write
    check_true("zero innerHTML", html.find("innerHTML") == std::string::npos);
    check_true("zero outerHTML", html.find("outerHTML") == std::string::npos);
    check_true("zero insertAdjacentHTML", html.find("insertAdjacentHTML") == std::string::npos);
    check_true("zero document.write", html.find("document.write") == std::string::npos);

    // Strict design typography: ZERO em-dash (U+2014) or en-dash (U+2013)
    check_true("zero em-dash", html.find("\xE2\x80\x94") == std::string::npos);
    check_true("zero en-dash", html.find("\xE2\x80\x93") == std::string::npos);

    // Zero translucent glare (backdrop-filter)
    check_true("zero backdrop-filter glare", html.find("backdrop-filter") == std::string::npos);

    // Balanced HTML tag validation
    std::string balance_err;
    const bool balanced = verify_balanced_html_tags(html, balance_err);
    if (!balanced) {
        std::fprintf(stderr, "[FAIL] HTML tag balance error: %s\n", balance_err.c_str());
    }
    check_true("balanced HTML tags", balanced);
}

// ============================================================================
// Test 7: Confidence-Gated Dynamic K (1..8) + Hybrid N-Gram Losslessness
// ============================================================================
static void test_dynamic_k_and_confidence_gating() {
    // 7a. argmax_with_top1_prob accuracy across normal, sharp, flat, and extreme logits
    {
        const float logits_sharp[5] = {-20.0f, 10.0f, 0.0f, -5.0f, 2.0f};
        float p1 = 0.0f;
        int32_t tok = SpeculativeDecoder::argmax_with_top1_prob(logits_sharp, 5, p1);
        check_eq_int("argmax_with_top1_prob sharp idx", tok, 1);
        double denom = 0.0;
        for (int i = 0; i < 5; ++i) denom += std::exp((double)logits_sharp[i] - 10.0);
        double p_ref = 1.0 / denom;
        check_true("argmax_with_top1_prob sharp prob < 1e-5", std::fabs((double)p1 - p_ref) < 1e-5);

        const float logits_flat[4] = {3.5f, 3.5f, 3.5f, 3.5f};
        float pf = 0.0f;
        int32_t tf = SpeculativeDecoder::argmax_with_top1_prob(logits_flat, 4, pf);
        check_eq_int("argmax_with_top1_prob flat idx", tf, 0);
        check_true("argmax_with_top1_prob flat prob == 0.25", std::fabs((double)pf - 0.25) < 1e-5);
    }

    // 7b. should_continue_draft policy (early-stop, nominal base_k, high-confidence stretch to K_max)
    {
        SpeculativeConfig cfg;
        cfg.dynamic_k = true;
        cfg.min_draft_len = 1;
        cfg.base_draft_len = 4;
        cfg.max_draft_len = 8;
        cfg.draft_conf_stop = 0.55f;
        cfg.draft_conf_extend = 0.85f;

        // Low confidence after 1 token -> early stop!
        check_true("dynK early stop at drafted=1 p=0.40", !SpeculativeDecoder::should_continue_draft(cfg, 1, 8, 0.40f));
        // Medium confidence at drafted=2 (< base_k=4) -> continue!
        check_true("dynK continue at drafted=2 p=0.70", SpeculativeDecoder::should_continue_draft(cfg, 2, 8, 0.70f));
        // Medium confidence at drafted=4 (== base_k) -> stop (below extend threshold)!
        check_true("dynK stop at base_k=4 p=0.70", !SpeculativeDecoder::should_continue_draft(cfg, 4, 8, 0.70f));
        // High confidence at drafted=4..7 -> stretch!
        check_true("dynK stretch at drafted=4 p=0.92", SpeculativeDecoder::should_continue_draft(cfg, 4, 8, 0.92f));
        check_true("dynK stretch at drafted=7 p=0.92", SpeculativeDecoder::should_continue_draft(cfg, 7, 8, 0.92f));
        // Hard cap at hard_max=8 -> stop!
        check_true("dynK stop at hard_max=8 p=0.99", !SpeculativeDecoder::should_continue_draft(cfg, 8, 8, 0.99f));
    }

    // 7c. 100% mathematical losslessness across variable dynamic K (1..8) + hybrid N-gram
    {
        const std::vector<int32_t> prompt_prefix = {4, 8, 12, 16, 20, 24, 28, 32};
        const int32_t anchor = 9;
        const int start_pos = static_cast<int>(prompt_prefix.size());
        constexpr int kNumTokens = 240;

        SyntheticMoETarget ref_engine;
        ref_engine.reset_with_prompt(prompt_prefix);
        const std::vector<int32_t> ref_tokens =
            run_reference_1tok(ref_engine, anchor, start_pos, kNumTokens);

        SyntheticMoETarget spec_engine;
        spec_engine.reset_with_prompt(prompt_prefix);

        SpeculativeConfig cfg;
        cfg.mode = DraftMode::AutoHybrid;
        cfg.dynamic_k = true;
        cfg.min_draft_len = 1;
        cfg.base_draft_len = 4;
        cfg.max_draft_len = 8;
        cfg.draft_conf_stop = 0.55f;
        cfg.draft_conf_extend = 0.85f;
        cfg.prefer_ngram_match_len = 4;
        cfg.temperature = 0.0f;
        SpeculativeDecoder dec(cfg);

        int step_idx = 0;
        dec.set_external_drafter([&](const std::vector<int32_t>& ctx, int max_k) {
            const int gen_so_far = static_cast<int>(ctx.size()) - (start_pos + 1);
            // Vary emitted draft length dynamically across 1..8 (simulating confidence early-stop & stretch!)
            const int dyn_lens[6] = {1, 2, 4, 6, 8, 3};
            const int k = std::min(max_k, dyn_lens[step_idx % 6]);
            const int match_cnt = (step_idx % 3 == 0) ? k : (k / 2);
            ++step_idx;
            std::vector<int32_t> out;
            out.reserve(static_cast<size_t>(k));
            for (int i = 0; i < k; ++i) {
                const int idx = gen_so_far + i;
                int32_t truth = (idx >= 0 && idx < kNumTokens) ? ref_tokens[static_cast<size_t>(idx)] : 0;
                if (i < match_cnt) out.push_back(truth);
                else               out.push_back((truth + 5 + i) % (SyntheticMoETarget::kVocab - 1));
            }
            return out;
        });

        std::vector<int32_t> full_prompt = prompt_prefix;
        full_prompt.push_back(anchor);
        const auto got = dec.generate(spec_engine.hooks(), full_prompt, anchor, start_pos, kNumTokens);

        check_eq_vec("dynamic-K (1..8) hybrid lossless tokens", got, ref_tokens);
        check_eq_vec("dynamic-K (1..8) hybrid KV exact", spec_engine.kv_tokens, ref_engine.kv_tokens);
        check_true("dynamic-K (1..8) hybrid recurrent state exact",
                   spec_engine.recurrent_state == ref_engine.recurrent_state && spec_engine.invariant_ok);
        check_true("dynamic-K enables ThroughputGovernor automatically",
                   dec.governor_active() && dec.stats().governor_best_k >= 2);
        check_true("stats to_json includes governor_best_k",
                   dec.stats().to_json().find("\"governor_best_k\":") != std::string::npos);
    }
}

// ============================================================================
// Test 8: ThroughputGovernor Bandwidth-Aware K Convergence & Regime Shift
// ============================================================================
static void test_throughput_governor_convergence() {
    // Realistic 48 GB/s DDR5 256-expert MoE freeform coding curve:
    //   K=2: 2.35 tok / 68 ms  = 34.6 tok/s
    //   K=3: 3.10 tok / 79 ms  = 39.2 tok/s  <-- TRUE OPTIMUM
    //   K=4: 3.45 tok / 96 ms  = 35.9 tok/s
    //   K=5: 3.60 tok / 118 ms = 30.5 tok/s
    //   K=6: 3.68 tok / 138 ms = 26.7 tok/s
    //   K=8: 3.70 tok / 155 ms = 23.9 tok/s  (DDR5 24-32 expert saturation!)
    struct CurvePoint { double avg_tok; double avg_ms; };
    auto eval_freeform = [](int k) -> CurvePoint {
        switch (k) {
            case 2: return {2.35, 68.0};
            case 3: return {3.10, 79.0};
            case 4: return {3.45, 96.0};
            case 5: return {3.60, 118.0};
            case 6: return {3.68, 138.0};
            case 8: return {3.70, 155.0};
            default: return {2.0, 70.0};
        }
    };

    // Regime 2: Boilerplate/structured code where K=6 peaks (~58 tok/s)
    auto eval_boilerplate = [](int k) -> CurvePoint {
        switch (k) {
            case 2: return {2.85, 66.0};
            case 3: return {3.75, 78.0};
            case 4: return {4.65, 90.0};
            case 5: return {5.45, 102.0};
            case 6: return {6.50, 112.0}; // 58.0 tok/s <-- TRUE OPTIMUM
            case 8: return {6.90, 146.0}; // 47.3 tok/s (expert bandwidth wall)
            default: return {2.5, 70.0};
        }
    };

    ThroughputGovernor gov;
    std::mt19937_64 rng(0xBADC0FFE1234ULL);
    std::uniform_real_distribution<double> jitter(0.92, 1.08);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    auto sample_emitted = [&](double expected, int k) {
        const double v = std::clamp(expected * jitter(rng), 1.0, static_cast<double>(k + 1));
        const int fl = static_cast<int>(std::floor(v));
        const int tok = fl + ((uni01(rng) < (v - static_cast<double>(fl))) ? 1 : 0);
        return std::clamp(tok, 1, k + 1);
    };

    double total_tok = 0.0;
    double total_ms = 0.0;
    int pulls_k3_late = 0;

    for (int r = 0; r < 90; ++r) {
        const int k = gov.select_k(2, 8);
        const CurvePoint cp = eval_freeform(k);
        const int emitted = sample_emitted(cp.avg_tok, k);
        const double wall_ms = cp.avg_ms * jitter(rng);
        gov.record(k, emitted, wall_ms);
        total_tok += static_cast<double>(emitted);
        total_ms += wall_ms;
        if (r >= 20 && k == 3) ++pulls_k3_late;
    }

    const int locked_k = gov.best_k(2, 8);
    const double achieved_tps = total_tok * 1000.0 / total_ms;
    std::printf("[INFO] ThroughputGovernor freeform DDR5: best_k=%d achieved=%.2f tok/s (vs K=8 23.9 tok/s), K=3 late share=%d/70\n",
                locked_k, achieved_tps, pulls_k3_late);

    check_eq_int("ThroughputGovernor locks onto optimal K=3 on freeform DDR5", locked_k, 3);
    check_true("ThroughputGovernor beats saturated K=8 (23.9 tok/s) decisively (> 35 tok/s)", achieved_tps > 35.0);
    check_true("ThroughputGovernor allocates majority of post-warmup rounds to K=3", pulls_k3_late >= 40);

    // Regime shift: switch workload to boilerplate where K=6 is optimal!
    for (int r = 0; r < 110; ++r) {
        const int k = gov.select_k(2, 8);
        const CurvePoint cp = eval_boilerplate(k);
        const int emitted = sample_emitted(cp.avg_tok, k);
        const double wall_ms = cp.avg_ms * jitter(rng);
        gov.record(k, emitted, wall_ms);
    }
    const int adapted_k = gov.best_k(2, 8);
    std::printf("[INFO] ThroughputGovernor after regime shift to boilerplate: best_k=%d best_tps=%.2f tok/s\n",
                adapted_k, gov.best_tps(2, 8));
    check_eq_int("ThroughputGovernor adapts to K=6 after regime shift", adapted_k, 6);

    // Clamping test: [2..5] window (self-spec range) never selects K=6 or K=8
    ThroughputGovernor sub_gov;
    for (int r = 0; r < 30; ++r) {
        const int k = sub_gov.select_k(2, 5);
        check_true("ThroughputGovernor respects [2..5] clamp", k >= 2 && k <= 5);
        const CurvePoint cp = eval_freeform(k);
        sub_gov.record(k, static_cast<int>(std::lround(cp.avg_tok)), cp.avg_ms);
    }
    check_eq_int("ThroughputGovernor [2..5] locks onto K=3", sub_gov.best_k(2, 5), 3);
}

// ============================================================================
// Test 9: Multi-Order 4-Gram Index & Cross-Turn Code-Structure Continuation Cache
// ============================================================================
static void test_ngram_multi_order_and_structure_cache() {
    // Multi-order 4-gram bypasses noisy 2-gram hash chain exhaustion (>64 duplicates of final 2-gram!)
    NgramDrafter multi;
    const std::vector<int32_t> target_sig = {101, 102, 103, 104, 105, 106};
    const std::vector<int32_t> target_cont = {201, 202, 203, 204, 205, 206};
    multi.observe_batch(target_sig);
    multi.observe_batch(target_cont);
    // Flood the 2-gram (105, 106) 120 times with unrelated noise so 2-gram max_probes=64 would miss!
    for (int i = 0; i < 120; ++i) {
        multi.observe(500 + i);
        multi.observe(105);
        multi.observe(106);
        multi.observe(900 + i);
    }
    // End history with target_sig -> 4-gram index MUST jump straight past the 120 noisy 2-grams!
    multi.observe_batch(target_sig);
    std::vector<int32_t> drafted;
    const int match_len = multi.draft(6, drafted, 2, 16, 64);
    check_true("4-gram index bypasses 120 noisy 2-grams (match_len >= 6)", match_len >= 6);
    check_eq_vec("4-gram index recovers exact 6-token continuation", drafted, target_cont);

    // Zero-MB L2 Code-Structure Continuation Cache persists across turn reset() when enabled
    NgramDrafter session;
    session.set_preserve_structure_cache(true);
    const std::vector<int32_t> turn1 = {301, 302, 303, 304, 401, 402, 403, 404, 405, 406, 407, 408};
    session.observe_batch(turn1);
    session.reset(); // Turn 2 starts fresh!
    session.observe_batch({301, 302, 303, 304});
    std::vector<int32_t> cached_out;
    const int cached_ml = session.draft(6, cached_out, 3, 16, 64);
    check_eq_int("code-structure cache hits across turn reset (order=4)", cached_ml, 4);
    check_eq_vec("code-structure cache recovers exact 6-token continuation",
                 cached_out, std::vector<int32_t>{401, 402, 403, 404, 405, 406});
}

// ============================================================================
// Test 10: Zero-Mutation Virtual-Suffix Probe, MTP + N-Gram Tail Stitching & Neural Cap Isolation
// ============================================================================
static void test_ngram_virtual_suffix_and_tail_stitching() {
    // 1. Direct NgramDrafter::draft_from_virtual_suffix() must NOT mutate history_
    NgramDrafter ng;
    const std::vector<int32_t> code_hist = {
        10, 20, 30, 40, 50, 60, 70, 80, 90, 91, 92, 93, 94
    };
    ng.observe_batch(code_hist);
    const size_t size_before = ng.size();

    // Suppose history ends with {..., 94} and neural drafter proposes {30, 40, 50, 60}
    // -> virtual suffix ends with exact 4-gram (30,40,50,60), whose continuation is {70, 80, 90, 91}!
    const std::vector<int32_t> neural_prop = {30, 40, 50, 60};
    std::vector<int32_t> stitched;
    const int ml = ng.draft_from_virtual_suffix(neural_prop.data(), static_cast<int>(neural_prop.size()),
                                                4, stitched, 4, 16, 64);
    check_eq_int("virtual suffix matches exact 4-gram across history+neural boundary", ml, 4);
    check_eq_vec("virtual suffix recovers exact 4-token free continuation",
                 stitched, std::vector<int32_t>{70, 80, 90, 91});
    check_true("virtual suffix probe does NOT mutate NgramDrafter history", ng.size() == size_before);

    // 2. End-to-end AutoHybrid tail stitching inside SpeculativeDecoder:
    //    Neural drafter returns 3 tokens landing on a 4-gram -> tail stitch extends to K=7!
    SpeculativeConfig scfg;
    scfg.mode = DraftMode::AutoHybrid;
    scfg.base_draft_len = 4;
    scfg.max_draft_len = 7;
    scfg.neural_max_k = 3;
    scfg.prefer_ngram_match_len = 4;
    scfg.enable_ngram_tail_stitch = true;
    scfg.ngram_stitch_min_match = 4;
    scfg.dynamic_k = false;
    scfg.temperature = 0.0f;

    SpeculativeDecoder dec(scfg);
    // Prompt has pattern {11, 12, 13, 14 -> 15, 16, 17, 18}, followed by unrelated suffix {99, 11}
    dec.seed_prompt({11, 12, 13, 14, 15, 16, 17, 18, 99, 11});
    int last_ext_k = 0;
    dec.set_external_drafter([&](const std::vector<int32_t>& /*ctx*/, int max_k) -> std::vector<int32_t> {
        last_ext_k = max_k;
        return {12, 13, 14}; // 3 neural tokens; history_ ends with 11 -> virtual suffix ends with (11,12,13,14)!
    });

    DraftResult dr = dec.draft_tokens(7);
    check_eq_int("neural_max_k bounds external drafter request to 3", last_ext_k, 3);
    check_true("AutoHybrid marks stitched draft as from_external", dr.from_external);
    check_eq_vec("AutoHybrid stitches 4 free N-gram tokens onto 3 neural tokens (total K=7)",
                 dr.tokens, std::vector<int32_t>{12, 13, 14, 15, 16, 17, 18});

    // 3. neural_cap_override caps neural drafter to 2 without chopping direct N-gram >=4-gram bursts!
    dec.seed_prompt({100, 101, 102, 103, 200, 201, 202, 203, 204, 205, 500, 100, 101, 102, 103});
    DraftResult ng_burst = dec.draft_tokens(7, /*neural_cap_override=*/2);
    check_true("direct >=4-gram match bypasses neural_cap_override=2 (gets 7 free tokens)",
               !ng_burst.from_external && ng_burst.tokens.size() == 7);
    check_eq_vec("direct >=4-gram burst returns full 7-token continuation despite neural_cap_override=2",
                 ng_burst.tokens, std::vector<int32_t>{200, 201, 202, 203, 204, 205, 500});
}

int main() {
    test_mathematical_losslessness();
    test_eos_and_boundaries();
    test_stochastic_rejection_sampling();
    test_hybrid_fallback();
    test_ngram_code_repetition_speedup();
    test_orochi_cpu_ui_html();
    test_dynamic_k_and_confidence_gating();
    test_throughput_governor_convergence();
    test_ngram_multi_order_and_structure_cache();
    test_ngram_virtual_suffix_and_tail_stitching();

    std::printf("\n========================================\n");
    std::printf("test_cpu_speculative: %d passed, %d failed\n", g_passed, g_failed);
    std::printf("========================================\n");
    return (g_failed == 0) ? 0 : 1;
}
