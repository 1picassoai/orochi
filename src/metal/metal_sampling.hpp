#pragma once
// metal_sampling.hpp — Pure CPU Sampling, Decode-Safety LoopGuard & Generation Config/Result Types
// ZERO Metal / ObjC++ dependencies (pure C++17, composable with metal_spec.hpp's TargetDist & SpecStats).
#include "metal_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace orochi_metal {

struct GenOptions {
    int max_tokens = 2048;
    float temp = 0.0f;
    float top_p = 0.95f;
    int top_k = 64;
    float repeat_penalty = 1.0f; // 1.0 = exact logits (LoopGuard auto-engages 1.25f/1.35f only on real loops!)
    bool enable_spec = true;
    bool enable_thinking = false;
    int think_budget = 512;   // Max to=self thinking tokens before clean transition to to=user (0 = unlimited; override via OROCHI_THINK_BUDGET)
    int draft_block_size = 0; // 0 = auto (8 on <=18 GiB workingSet Macs, 16 on 24+ GB Pro/Max); override via OROCHI_DFLASH_BLOCK_SIZE
    int cascade_pct = 20;     // 100 = exact dense; 10..99 = per-token |u[j]| Cascade active % on B==1 decode
};

struct GenResult {
    std::string text;
    double pf_tps = 0.0;
    double dec_tps = 0.0;
    int prompt_toks = 0;
    int kv_reused = 0;
    int gen_toks = 0;
    int ctx_used = 0;
    bool hit_eos = false;
    bool cancelled = false;
    int conf_fallbacks = 0;
    SpecStats spec;
};

// Pure CPU hidden-state tap schedule (layer indices to tap after post-FFN residual add; -1 taps pre-layer-0 embedding).
struct TapSpec {
    const int* after_layers = nullptr; // 0-indexed layer IDs (-1 taps pre-layer-0 embedding)
    int n_layers = 0;                  // number of tap slots (e.g. 5 for DFlash-2)
};

// Decode-safety repeat loop detector & cooldown state machine (p=1, p=2..3, p=4..28).
struct LoopGuard {
    int cooldown = 0;
    int ban_tok = -1;
    float repeat_penalty = 1.0f;

    void reset(float base_repeat_penalty) {
        cooldown = 0;
        ban_tok = -1;
        repeat_penalty = base_repeat_penalty;
    }

    bool active() const { return cooldown > 0; }

    static int detect_period(const std::vector<int>& recent) {
        const size_t rn = recent.size();
        if (rn >= 10) {
            // Single-token stuck repeat (e.g. "9999999999999...")
            bool same = true;
            for (size_t k = 1; k < 10; ++k) {
                if (recent[rn - 1 - k] != recent[rn - 1]) { same = false; break; }
            }
            if (same) return 1;
        }
        if (rn >= 18) {
            for (size_t p = 2; p <= 3 && p * 6 <= rn; ++p) {
                bool match = true;
                for (size_t k = 0; k < p * 5; ++k) {
                    if (recent[rn - 1 - k] != recent[rn - 1 - p - k]) { match = false; break; }
                }
                if (match) return (int)p;
            }
        }
        if (rn >= 24) {
            for (size_t p = 4; p <= 28 && p * 3 <= rn; ++p) {
                bool match = true;
                for (size_t k = 0; k < p * 2; ++k) {
                    if (recent[rn - 1 - k] != recent[rn - 1 - p - k]) { match = false; break; }
                }
                if (match) return (int)p;
            }
        }
        return 0;
    }

    void step(const std::vector<int>& recent, float base_repeat_penalty) {
        if (cooldown > 0) {
            cooldown--;
            int lp = detect_period(recent);
            if (lp > 0) {
                ban_tok = recent[recent.size() - (size_t)lp];
                repeat_penalty = 1.35f;
            } else {
                ban_tok = -1;
                repeat_penalty = (cooldown > 0) ? 1.25f : base_repeat_penalty;
            }
        } else if (int lp = detect_period(recent); lp > 0) {
            cooldown = (lp == 1) ? 4 : 12;
            ban_tok = recent[recent.size() - (size_t)lp];
            repeat_penalty = 1.35f;
        } else {
            ban_tok = -1;
        }
    }
};

// Pure CPU token sampler: xorshift64* RNG, top-K extraction, loop-ban, repeat-penalty, exact softmax + nucleus top-p.
struct TokenSampler {
    float temp           = 0.0f;
    float top_p          = 0.95f;
    int   top_k          = 64;
    float repeat_penalty = 1.0f;
    int   loop_ban_tok   = -1;
    std::vector<int> recent_toks;
    uint64_t rng_state   = 0x9E3779B97F4A7C15ULL;

    double next_rand_u01() {
        uint64_t x = rng_state;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        rng_state = x;
        return (double)((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    }

    void configure(const GenOptions& gopt, bool use_dflash) {
        temp           = gopt.temp;
        top_p          = gopt.top_p;
        top_k          = gopt.top_k;
        repeat_penalty = use_dflash ? 1.0f : gopt.repeat_penalty;
        loop_ban_tok   = -1;
        recent_toks.clear();
    }

    void sync_loop_guard(const LoopGuard& guard) {
        loop_ban_tok   = guard.ban_tok;
        repeat_penalty = guard.repeat_penalty;
    }

    void reset_history() {
        recent_toks.clear();
    }

    void push_token(int tok) {
        recent_toks.push_back(tok);
    }

    bool is_greedy(bool force_greedy = false) const {
        return force_greedy || temp <= 0.01f;
    }

    int pick_token(const TargetDist& td, bool force_greedy = false) {
        return is_greedy(force_greedy) ? td.greedy_id : td.sample(next_rand_u01());
    }

    // Exact Leviathan stochastic rejection sampling for a DFlash-2 linear draft chain (temp > 0).
    int verify_dflash_stochastic(const int* draft, int nd, int df_sel_k,
                                 const int* df_topk_ids, const float* df_q_probs,
                                 const TargetDist* dists,
                                 int* accepted_nodes, int* accepted_toks,
                                 int& bonus_tok) {
        int n_acc = 0;
        bool rejected = false;
        for (int k = 0; k < nd; ++k) {
            double p_t = dists[k].prob_of(draft[k]);
            double q_d = 0.0;
            for (int j = 0; j < df_sel_k; ++j) {
                if (df_topk_ids[k * df_sel_k + j] == draft[k]) {
                    q_d = (double)df_q_probs[k * df_sel_k + j];
                    break;
                }
            }
            if (q_d <= 0.0 || next_rand_u01() * q_d < p_t) {
                accepted_nodes[n_acc + 1] = n_acc + 1;
                accepted_toks[n_acc] = draft[k];
                n_acc++;
            } else {
                double sum_r = 0.0;
                double res_p[64];
                for (int i = 0; i < dists[k].count; ++i) {
                    int cid = dists[k].ids[i];
                    double qi = 0.0;
                    for (int j = 0; j < df_sel_k; ++j) {
                        if (df_topk_ids[k * df_sel_k + j] == cid) {
                            qi = (double)df_q_probs[k * df_sel_k + j];
                            break;
                        }
                    }
                    double r = std::max(0.0, dists[k].probs[i] - qi);
                    res_p[i] = r;
                    sum_r += r;
                }
                if (sum_r > 1e-12) {
                    double u = next_rand_u01() * sum_r, c = 0.0;
                    bonus_tok = dists[k].ids[0];
                    for (int i = 0; i < dists[k].count; ++i) {
                        c += res_p[i];
                        if (u <= c) { bonus_tok = dists[k].ids[i]; break; }
                    }
                } else {
                    bonus_tok = dists[k].sample(next_rand_u01());
                }
                rejected = true;
                break;
            }
        }
        if (!rejected) bonus_tok = dists[nd].sample(next_rand_u01());
        return n_acc;
    }

    // Extract descending Top-K (logit, token_id) candidates from a reduced LM-head row.
    static void extract_topk(const float* vals, const int* ids, uint32_t stride,
                             int K_top, int* out_ids, float* out_logits) {
        const int K = std::max(1, std::min(64, K_top));
        std::pair<float, int> top[64];
        int nt = 0, min_p = 0;
        float min_v = 1e30f;
        for (uint32_t i = 0; i < stride; ++i) {
            float v = vals[i];
            if (v <= -1e20f) continue;
            int id = ids[i];
            if (nt < K) {
                top[nt] = {v, id};
                if (v < min_v) { min_v = v; min_p = nt; }
                nt++;
            } else if (v > min_v) {
                top[min_p] = {v, id};
                min_v = top[0].first; min_p = 0;
                for (int u = 1; u < K; ++u) {
                    if (top[u].first < min_v) { min_v = top[u].first; min_p = u; }
                }
            }
        }
        std::sort(top, top + nt, [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int k = 0; k < K; ++k) {
            out_ids[k]    = (k < nt) ? top[k].second : 0;
            out_logits[k] = (k < nt) ? top[k].first  : -1e20f;
        }
    }

    // Build exact TargetDist (greedy argmax or temperature + top-k + nucleus top-p softmax) from LM-head partial top-2s.
    template <typename IsEosFn>
    TargetDist build_target_dist(const float* vals, const int* ids, uint32_t stride,
                                 bool force_greedy, IsEosFn&& is_eos_fn,
                                 const int* extra_toks = nullptr, int n_extra = 0) const {
        constexpr int K = 64;
        std::pair<float, int> top[K];
        int nt = 0, min_p = 0;
        float min_v = 1e30f;
        for (uint32_t i = 0; i < stride; ++i) {
            float v = vals[i];
            if (v <= -1e20f) continue;
            int id = ids[i];
            if (nt < K) {
                top[nt] = {v, id};
                if (v < min_v) { min_v = v; min_p = nt; }
                nt++;
            } else if (v > min_v) {
                top[min_p] = {v, id};
                min_v = top[0].first; min_p = 0;
                for (int u = 1; u < K; ++u) {
                    if (top[u].first < min_v) { min_v = top[u].first; min_p = u; }
                }
            }
        }

        if (loop_ban_tok >= 0) {
            for (int u = 0; u < nt; ++u) {
                if (top[u].second == loop_ban_tok && !is_eos_fn(top[u].second)) {
                    top[u].first -= 20.0f;
                }
            }
        }
        if (repeat_penalty > 1.0f && (!recent_toks.empty() || n_extra > 0)) {
            size_t rs = (recent_toks.size() > 96) ? (recent_toks.size() - 96) : 0;
            for (int u = 0; u < nt; ++u) {
                if (is_eos_fn(top[u].second)) continue;
                bool seen = false;
                for (size_t i = rs; i < recent_toks.size(); ++i) {
                    if (recent_toks[i] == top[u].second) { seen = true; break; }
                }
                if (!seen && extra_toks) {
                    for (int e = 0; e < n_extra; ++e) {
                        if (extra_toks[e] == top[u].second) { seen = true; break; }
                    }
                }
                if (seen) {
                    top[u].first = (top[u].first > 0.0f) ? (top[u].first / repeat_penalty) : (top[u].first * repeat_penalty);
                }
            }
        }

        std::sort(top, top + nt, [](const auto& a, const auto& b) { return a.first > b.first; });

        TargetDist td{};
        if (nt == 0) { td.greedy_id = 0; td.count = 0; return td; }
        td.greedy_id = top[0].second;
        td.top1_margin = (nt >= 2) ? (top[0].first - top[1].first) : 100.0f;

        if (force_greedy || temp <= 0.01f) {
            td.ids[0] = top[0].second;
            td.probs[0] = 1.0;
            td.count = 1;
            return td;
        }

        int tk = std::min(nt, std::max(1, top_k));
        float mx = top[0].first;
        double inv_t = 1.0 / (double)temp;
        double sum_p = 0.0;
        for (int i = 0; i < tk; ++i) {
            td.ids[i] = top[i].second;
            td.probs[i] = std::exp((double)(top[i].first - mx) * inv_t);
            sum_p += td.probs[i];
        }
        double inv_s = 1.0 / std::max(1e-20, sum_p);
        double cum = 0.0;
        int cut = tk;
        for (int i = 0; i < tk; ++i) {
            td.probs[i] *= inv_s;
            cum += td.probs[i];
            if (cum >= (double)top_p) { cut = i + 1; break; }
        }
        double renorm = 1.0 / std::max(1e-20, cum);
        for (int i = 0; i < cut; ++i) td.probs[i] *= renorm;
        td.count = cut;
        return td;
    }
};

} // namespace orochi_metal
