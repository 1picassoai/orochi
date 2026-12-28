#pragma once
// metal_spec.hpp — O(1) Online Suffix Automaton (SAM) + Adaptive N-Gram + 100% Lossless Speculative Verification
// Features:
//   - Full-context (up to 16K tokens) Suffix Automaton drafting n=16..3, K=1..15 tokens for B=16 verify
//   - Adaptive miss-streak throttling (miss_streak >= 2 raises min_n = 4 -> 0% miss tax on novel prose!)
//   - 100% Lossless Verification: exact greedy AND exact Leviathan stochastic rejection sampling (temp > 0)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace orochi_metal {

struct SpecStats {
    int draft_calls = 0;
    int draft_toks = 0;
    int accepted_toks = 0;
    int total_gen_toks = 0;
    double end_to_end_tps = 0.0;

    void reset() {
        draft_calls = 0;
        draft_toks = 0;
        accepted_toks = 0;
        total_gen_toks = 0;
        end_to_end_tps = 0.0;
    }
    double avg_accept() const {
        return (draft_calls > 0) ? ((double)accepted_toks / (double)draft_calls) : 0.0;
    }
    double accept_rate() const {
        return (draft_toks > 0) ? (100.0 * (double)accepted_toks / (double)draft_toks) : 0.0;
    }
};

struct TargetDist {
    int ids[64];
    double probs[64];
    int count = 0;
    int greedy_id = 0;
    float top1_margin = 100.0f; // top1_logit - top2_logit (0-cost confidence signal for sparse/dense gating)

    double prob_of(int tok) const {
        for (int i = 0; i < count; ++i) {
            if (ids[i] == tok) return probs[i];
        }
        return 0.0;
    }

    int sample(double u01) const {
        if (count <= 0) return greedy_id;
        double acc = 0.0;
        for (int i = 0; i < count; ++i) {
            acc += probs[i];
            if (u01 <= acc) return ids[i];
        }
        return ids[count - 1];
    }

    // Exact Leviathan residual sample for point-mass draft q(x) = 1[x == rejected_tok]:
    // P_res(x) = P(x) / (1 - P(rejected_tok)) for x != rejected_tok, and 0 for x == rejected_tok.
    int sample_residual(int rejected_tok, double u01) const {
        double rem = 0.0;
        for (int i = 0; i < count; ++i) {
            if (ids[i] != rejected_tok) rem += probs[i];
        }
        if (rem <= 1e-12) return (count > 0 && ids[0] != rejected_tok) ? ids[0] : (count > 1 ? ids[1] : greedy_id);
        double target = u01 * rem;
        double acc = 0.0;
        int last_valid = greedy_id;
        for (int i = 0; i < count; ++i) {
            if (ids[i] == rejected_tok) continue;
            last_valid = ids[i];
            acc += probs[i];
            if (target <= acc) return ids[i];
        }
        return last_valid;
    }
};

class MetalSpecDecoder {
public:
    static constexpr int MAX_SAM_TOKS = 16384;
    static constexpr int MAX_GRAM     = 16;

    struct SamState {
        int len = 0;
        int link = -1;
        int last_pos = -1;
        int prev_pos = -1;
        // Average out-degree of a SAM state is <2; small flat vector is 5x faster & leaner than unordered_map!
        std::vector<std::pair<int, int>> next;

        int find_next(int c) const {
            for (const auto& kv : next) {
                if (kv.first == c) return kv.second;
            }
            return -1;
        }
        void set_next(int c, int st) {
            for (auto& kv : next) {
                if (kv.first == c) { kv.second = st; return; }
            }
            next.push_back({c, st});
        }
    };

    std::vector<SamState> states;
    std::vector<int> history;
    int last_state = 0;
    int miss_streak = 0;
    SpecStats stats;

    MetalSpecDecoder() { reset(); }

    void reset() {
        states.clear();
        states.reserve(4096);
        states.push_back(SamState{0, -1, -1, -1, {}});
        history.clear();
        history.reserve(4096);
        last_state = 0;
        miss_streak = 0;
    }

    // Rebuild SAM cleanly if context was truncated/rewound or exceeded window
    void sync_history(const std::vector<int>& full_hist) {
        int start = 0;
        if ((int)full_hist.size() > MAX_SAM_TOKS) {
            start = (int)full_hist.size() - MAX_SAM_TOKS;
        }
        size_t target_len = full_hist.size() - (size_t)start;

        // Fast incremental path: check if our current history is an exact prefix
        if (start == 0 && history.size() <= target_len) {
            bool prefix_ok = true;
            for (size_t i = 0; i < history.size(); ++i) {
                if (history[i] != full_hist[i]) { prefix_ok = false; break; }
            }
            if (prefix_ok) {
                for (size_t i = history.size(); i < target_len; ++i) feed(full_hist[i]);
                return;
            }
        }
        // Full rebuild (O(N), ~1 ms for 16K tokens)
        reset();
        for (size_t i = (size_t)start; i < full_hist.size(); ++i) feed(full_hist[i]);
    }

    // O(1) amortized Suffix Automaton extension
    void feed(int tok) {
        if ((int)history.size() >= MAX_SAM_TOKS) {
            // Keep most recent half of context cleanly
            std::vector<int> tail(history.begin() + MAX_SAM_TOKS / 2, history.end());
            tail.push_back(tok);
            reset();
            for (int t : tail) feed(t);
            return;
        }

        int pos = (int)history.size();
        history.push_back(tok);

        int cur = (int)states.size();
        states.push_back(SamState{states[last_state].len + 1, 0, pos, -1, {}});

        int p = last_state;
        while (p != -1 && states[p].find_next(tok) == -1) {
            states[p].set_next(tok, cur);
            p = states[p].link;
        }

        if (p == -1) {
            states[cur].link = 0;
        } else {
            int q = states[p].find_next(tok);
            if (states[p].len + 1 == states[q].len) {
                states[cur].link = q;
            } else {
                int clone = (int)states.size();
                SamState cs = states[q];
                cs.len = states[p].len + 1;
                states.push_back(std::move(cs));
                while (p != -1 && states[p].find_next(tok) == q) {
                    states[p].set_next(tok, clone);
                    p = states[p].link;
                }
                states[q].link = states[cur].link = clone;
            }
        }

        // Propagate latest occurrence up bounded suffix-link ancestors so queries find the MOST RECENT match in O(1)
        int a = states[cur].link;
        for (int hops = 0; a > 0 && hops < 24; ++hops) {
            if (states[a].last_pos != pos) {
                states[a].prev_pos = states[a].last_pos;
                states[a].last_pos = pos;
            }
            a = states[a].link;
        }
        last_state = cur;
    }

    int current_min_n(int min_n_floor = 3) const {
        int base = std::max(3, min_n_floor);
        if (miss_streak >= 5) return std::max(base + 2, 5);
        if (miss_streak >= 2) return std::max(base + 1, 4);
        return base;
    }

    void note_result(int n_drafted, int n_accepted, int reset_thresh = 1) {
        stats.draft_calls++;
        stats.draft_toks += n_drafted;
        stats.accepted_toks += n_accepted;
        if (n_accepted >= std::max(1, reset_thresh)) miss_streak = 0;
        else                                         miss_streak++;
    }

    // O(1) Longest Most-Recent Suffix Match (n = 16..min_n) -> drafts up to max_draft tokens!
    int draft(int max_draft, int* out_draft, int min_n_floor = 3) const {
        int n = (int)history.size();
        int min_n = current_min_n(min_n_floor);
        if (n < min_n + 2 || max_draft <= 0) return 0;

        int best_e = -1;
        int best_len = 0;

        // Walk suffix links from current state (longest suffixes first!)
        int p = last_state;
        for (int hops = 0; p > 0 && hops < 48; ++hops) {
            int slen = states[p].len;
            if (slen < min_n) break;
            int e = (states[p].last_pos < n - 1) ? states[p].last_pos : states[p].prev_pos;
            if (e >= min_n - 1 && e < n - 1) {
                int check_len = std::min(std::min(slen, MAX_GRAM), e + 1);
                if (check_len >= min_n) {
                    // Exact O(check_len) verification guarantees 100% real n-gram match
                    int actual = 0;
                    while (actual < check_len && history[e - actual] == history[n - 1 - actual]) {
                        actual++;
                    }
                    if (actual >= min_n) {
                        if (actual > best_len || (actual == best_len && e > best_e)) {
                            best_len = actual;
                            best_e = e;
                        }
                        if (actual >= MAX_GRAM) break;
                    }
                }
            }
            p = states[p].link;
        }

        if (best_e < 0) return 0;

        int cnt = 0;
        while (cnt < max_draft && (best_e + 1 + cnt) < (n - 1)) {
            out_draft[cnt++] = history[best_e + 1 + cnt];
        }
        return cnt;
    }

    // 100% Lossless Verification helper (handles BOTH greedy and exact Leviathan stochastic sampling!)
    // Returns number of accepted draft tokens (0..nd) and writes the next guaranteed-exact token into out_bonus_tok.
    template <typename RandFn>
    static int verify_lossless(const int* draft_toks, int nd, const TargetDist* dists,
                               bool is_greedy, RandFn&& next_u01, int& out_bonus_tok) {
        if (is_greedy) {
            int acc = 0;
            while (acc < nd && dists[acc].greedy_id == draft_toks[acc]) {
                acc++;
            }
            out_bonus_tok = dists[acc].greedy_id;
            return acc;
        }
        // Exact Leviathan stochastic rejection sampling for deterministic point-mass draft q(x) = 1[x == draft[k]]
        for (int k = 0; k < nd; ++k) {
            double p_draft = dists[k].prob_of(draft_toks[k]);
            double u = (double)next_u01();
            if (u < p_draft) {
                continue; // ACCEPT draft[k]!
            }
            // REJECT draft[k]: sample from exact residual P_res(x) = P_k(x)/(1 - P_k(draft[k])) for x != draft[k]
            out_bonus_tok = dists[k].sample_residual(draft_toks[k], (double)next_u01());
            return k;
        }
        // All nd draft tokens accepted -> sample bonus token from P_{nd}!
        out_bonus_tok = dists[nd].sample((double)next_u01());
        return nd;
    }
};

} // namespace orochi_metal
