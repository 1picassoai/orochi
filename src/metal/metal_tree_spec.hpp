#pragma once
// metal_tree_spec.hpp — Lossless 16-Node Tree Speculative Decoding for DFlash-2 & SAM
// Ported and adapted from Coachwhip's DraftTree (`tree_spec.rs`) for DFlash-2's parallel Top-K logits.
//
// Key properties:
//   - Zero ObjC/Metal dependencies (pure C++17, self-contained with metal_spec.hpp's TargetDist).
//   - Topological node layout: node 0 = root `nxt`, 0 <= parent[i] < i, strictly deduplicated siblings.
//   - Bitmask causal attention (`anc_mask[i]`): bit j set iff j is an ancestor of i (inclusive).
//   - Adaptive 16-node DFlash-2 tree builder:
//       * High confidence (early margins > 4.0 & unary == sel) -> pure depth-15 chain (zero speed tax!).
//       * Medium confidence (margins > 2.5 & unary == sel)     -> depth 13-14 primary + 1-2 Top-2 forks.
//       * CandidateSelector divergence (unary[0] != sel[0])    -> immediate unary argmax rescue branch!
//       * Tight early margins (<= 2.5)                         -> margin-ranked Top-2 forks (+ tail) + SAM merge.
//   - 100% Lossless verification for both greedy (`temp == 0`) and stochastic (`temp > 0`) decoding.

#include "metal_spec.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>

namespace orochi_metal {

static constexpr int MAX_TREE_NODES = 16;

enum class DraftNodeSource : uint8_t {
    Root    = 0,
    Primary = 1, // CandidateSelector primary chain
    Unary   = 2, // DFlash-2 unary argmax rescue branch
    Suffix  = 3, // SAM suffix match branch
    Fork    = 4  // Margin-ranked Top-K fork & continuation
};

struct DraftTreeSpec {
    int n_nodes = 0;                        // 1..16
    int max_nodes = MAX_TREE_NODES;         // 1..16
    int tokens[MAX_TREE_NODES] = {};        // node 0 = root `nxt`
    int parent[MAX_TREE_NODES] = {};        // -1 for root, 0 <= parent[i] < i topological order
    uint32_t depth[MAX_TREE_NODES] = {};    // depth[0] = 0, depth[i] = depth[parent[i]] + 1
    uint32_t anc_mask[MAX_TREE_NODES] = {}; // bit j set iff j is ancestor of i inclusive
    uint8_t source[MAX_TREE_NODES] = {};    // DraftNodeSource provenance

    void init(int root_tok, int cap = MAX_TREE_NODES) {
        max_nodes = std::clamp(cap, 1, MAX_TREE_NODES);
        n_nodes = 1;
        tokens[0] = root_tok;
        parent[0] = -1;
        depth[0] = 0u;
        anc_mask[0] = 1u;
        source[0] = static_cast<uint8_t>(DraftNodeSource::Root);
        for (int i = 1; i < MAX_TREE_NODES; ++i) {
            tokens[i] = 0;
            parent[i] = -1;
            depth[i] = 0u;
            anc_mask[i] = 0u;
            source[i] = 0u;
        }
    }

    // Find existing child of `parent_node` with token ID `tok` (-1 if not present).
    int find_child(int parent_node, int tok) const {
        if (parent_node < 0 || parent_node >= n_nodes) return -1;
        for (int i = parent_node + 1; i < n_nodes; ++i) {
            if (parent[i] == parent_node && tokens[i] == tok) return i;
        }
        return -1;
    }

    // Add (or reuse existing deduplicated sibling) node under `parent_node`.
    // Returns node index (existing or newly created), or -1 if budget is full.
    int add_node(int parent_node, int tok, DraftNodeSource src = DraftNodeSource::Primary) {
        if (parent_node < 0 || parent_node >= n_nodes) return -1;
        int existing = find_child(parent_node, tok);
        if (existing >= 0) return existing;
        if (n_nodes >= max_nodes) return -1;
        int idx = n_nodes++;
        tokens[idx] = tok;
        parent[idx] = parent_node;
        depth[idx] = depth[parent_node] + 1u;
        anc_mask[idx] = anc_mask[parent_node] | (1u << idx);
        source[idx] = static_cast<uint8_t>(src);
        return idx;
    }

    // Prefix-merged chain insertion rooted at node 0, deduplicating siblings by token ID.
    // Stops cleanly at `max_nodes`. Returns the number of newly added nodes.
    int insert_chain(const int* chain, int len, DraftNodeSource src = DraftNodeSource::Primary) {
        if (!chain || len <= 0 || n_nodes <= 0) return 0;
        int cur = 0;
        int added = 0;
        for (int i = 0; i < len; ++i) {
            int existing = find_child(cur, chain[i]);
            if (existing >= 0) {
                cur = existing;
                continue;
            }
            if (n_nodes >= max_nodes) break;
            int idx = add_node(cur, chain[i], src);
            if (idx < 0) break;
            cur = idx;
            added++;
        }
        return added;
    }

    // Prefix-merged chain insertion that also records each step's node index in `out_node_ids`.
    // Returns number of steps mapped into `out_node_ids` (<= len).
    int insert_chain_tracked(const int* chain, int len, int* out_node_ids,
                             DraftNodeSource src = DraftNodeSource::Primary) {
        if (!chain || len <= 0 || n_nodes <= 0) return 0;
        int cur = 0;
        int mapped = 0;
        for (int i = 0; i < len; ++i) {
            int nxt = add_node(cur, chain[i], src);
            if (nxt < 0) break;
            if (out_node_ids) out_node_ids[mapped] = nxt;
            mapped++;
            cur = nxt;
        }
        return mapped;
    }

    // Inserts an alternate token under `parent_node` plus an optional continuation tail.
    // Deduplicates siblings cleanly and stops at `max_nodes`. Returns newly added node count.
    int insert_fork(int parent_node, int alt_tok,
                    const int* tail = nullptr, int tail_len = 0,
                    DraftNodeSource src = DraftNodeSource::Fork) {
        if (parent_node < 0 || parent_node >= n_nodes) return 0;
        int added = 0;
        int cur = find_child(parent_node, alt_tok);
        if (cur < 0) {
            if (n_nodes >= max_nodes) return 0;
            cur = add_node(parent_node, alt_tok, src);
            if (cur < 0) return 0;
            added++;
        }
        if (tail && tail_len > 0) {
            for (int i = 0; i < tail_len; ++i) {
                int existing = find_child(cur, tail[i]);
                if (existing >= 0) {
                    cur = existing;
                    continue;
                }
                if (n_nodes >= max_nodes) break;
                int nxt = add_node(cur, tail[i], src);
                if (nxt < 0) break;
                cur = nxt;
                added++;
            }
        }
        return added;
    }

    // Exact RoPE position for every node: base_pos + depth[i].
    void fill_positions(uint32_t base_pos, uint32_t* out_pos) const {
        if (!out_pos) return;
        for (int i = 0; i < n_nodes; ++i) {
            out_pos[i] = base_pos + depth[i];
        }
    }

    bool is_ancestor(int anc, int node) const {
        if (anc < 0 || anc >= n_nodes || node < 0 || node >= n_nodes) return false;
        return (anc_mask[node] & (1u << anc)) != 0u;
    }

    bool is_linear_chain() const {
        for (int i = 1; i < n_nodes; ++i) {
            if (parent[i] != i - 1) return false;
        }
        return true;
    }

    int max_depth() const {
        uint32_t md = 0u;
        for (int i = 0; i < n_nodes; ++i) {
            if (depth[i] > md) md = depth[i];
        }
        return static_cast<int>(md);
    }

    int remaining_slots() const {
        return std::max(0, max_nodes - n_nodes);
    }
};

struct DFlashTreeConfig {
    int max_nodes        = MAX_TREE_NODES;
    float high_conf_margin = 4.0f; // All early margins > 4.0 & unary==sel -> 0 forks (pure depth-15!)
    float med_conf_margin  = 2.5f; // All early margins > 2.5 & unary==sel -> 1-2 forks (depth 13-14)
    int primary_base_len   = 10;   // Guaranteed primary chain depth when early margins are tight
    int unary_rescue_len   = 5;    // Unary argmax rescue chain length when unary[0] != sel[0]
    int sam_min_len        = 4;    // Minimum SAM chain length to merge into tree
    int sam_max_len        = 6;    // Maximum SAM tokens to merge
    int fork_scan_depth    = 7;    // Inspect positions 0..min(primary_len, fork_scan_depth)-1 for Top-2 forks
};

// Optional callback to predict continuation token at `pos` given `prev_tok`
// (e.g. CandidateSelector bilinear transition). When null, falls back to unary top-0 at `pos`.
using DFlashNextTokFn = std::function<int(int pos, int prev_tok)>;

// Smart adaptive 16-node DFlash-2 tree builder.
//   root_tok       : confirmed anchor token (node 0, depth 0)
//   nd             : number of drafted positions (typically 15 for B=16)
//   sel_k          : Top-K width per position in df_topk_ids / df_topk_logits
//   sel_chain      : [nd] primary chain selected by CandidateSelector
//   df_topk_ids    : [nd * sel_k] sorted unary Top-K token IDs per position
//   df_topk_logits : [nd * sel_k] sorted unary Top-K logits per position
//   sam_chain      : optional [sam_len] SAM suffix continuation tokens
//   sam_len        : length of sam_chain (0 if none)
//   max_nodes      : node budget (default 16)
//   next_tok_fn    : optional transition predictor for fork continuations
static inline DraftTreeSpec build_dflash_tree(
    int root_tok,
    int nd,
    int sel_k,
    const int* sel_chain,
    const int* df_topk_ids,
    const float* df_topk_logits,
    const int* sam_chain = nullptr,
    int sam_len = 0,
    int max_nodes = MAX_TREE_NODES,
    const DFlashNextTokFn& next_tok_fn = nullptr,
    const DFlashTreeConfig& tcfg = DFlashTreeConfig{})
{
    DraftTreeSpec tree;
    const int cap = std::clamp(max_nodes, 1, MAX_TREE_NODES);
    tree.init(root_tok, cap);

    const int nd_eff = std::clamp(nd, 0, cap - 1);
    if (nd_eff <= 0 || !sel_chain) return tree;

    const bool has_topk = (df_topk_ids != nullptr && df_topk_logits != nullptr && sel_k >= 1);
    const int scan_conf = std::min(nd_eff, 5);

    auto get_unary_top0 = [&](int pos) -> int {
        return has_topk ? df_topk_ids[pos * sel_k] : sel_chain[pos];
    };

    // Analyze early confidence and CandidateSelector vs unary disagreements.
    const bool unary_diff_pos0 = has_topk && (df_topk_ids[0] != sel_chain[0]);
    bool any_unary_diff_early = unary_diff_pos0;
    float min_early_margin = 100.0f;

    if (has_topk) {
        for (int pos = 0; pos < scan_conf; ++pos) {
            const int* ids = df_topk_ids + pos * sel_k;
            const float* logs = df_topk_logits + pos * sel_k;
            if (ids[0] != sel_chain[pos]) {
                any_unary_diff_early = true;
                // Find sel_chain[pos] logit if present to measure negative/tight margin
                float sel_log = (sel_k >= 2) ? logs[1] : logs[0];
                for (int k = 1; k < sel_k; ++k) {
                    if (ids[k] == sel_chain[pos]) { sel_log = logs[k]; break; }
                }
                float m = sel_log - logs[0]; // <= 0
                if (m < min_early_margin) min_early_margin = m;
            } else if (sel_k >= 2) {
                float m = logs[0] - logs[1];
                if (m < min_early_margin) min_early_margin = m;
            }
        }
    }

    const bool has_sam = (sam_chain != nullptr && sam_len >= tcfg.sam_min_len);

    // Regime 1: Very high confidence & no unary/SAM dissent -> pure linear chain (depth up to 15!)
    if (!any_unary_diff_early && !has_sam && min_early_margin > tcfg.high_conf_margin) {
        tree.insert_chain(sel_chain, nd_eff, DraftNodeSource::Primary);
        return tree;
    }

    // Determine initial primary chain length and fork budget based on confidence regime.
    int primary_len = nd_eff;
    int fork_budget = 0;
    if (!unary_diff_pos0 && !any_unary_diff_early && min_early_margin > tcfg.med_conf_margin) {
        // Regime 2: Medium-high confidence -> keep primary deep (13-14), spend only 1-2 nodes on forks/SAM.
        fork_budget = (min_early_margin > 3.2f && !has_sam) ? 1 : 2;
        primary_len = std::min(nd_eff, std::max(1, (cap - 1) - fork_budget));
    } else {
        // Regime 3: Tight margins or CandidateSelector/unary divergence -> spend 4-6 nodes on rescue & forks.
        int base_p = unary_diff_pos0 ? std::min(tcfg.primary_base_len, 9) : tcfg.primary_base_len;
        primary_len = std::min(nd_eff, std::max(1, std::min(base_p, cap - 1)));
        fork_budget = std::max(0, (cap - 1) - primary_len);
    }

    // Step 1: Insert primary chain [0..primary_len-1] and record its node indices.
    int primary_nodes[MAX_TREE_NODES] = {};
    int p_mapped = tree.insert_chain_tracked(sel_chain, primary_len, primary_nodes, DraftNodeSource::Primary);

    // Step 2: Unary rescue branch when CandidateSelector disagrees with unary argmax at pos 0!
    // Directly rescues full-block divergences (e.g. synonym swap at pos 0 throwing away 15 unary tokens).
    if (unary_diff_pos0 && tree.remaining_slots() > 0 && fork_budget > 0) {
        int u_len = std::min({nd_eff, tcfg.unary_rescue_len, fork_budget, tree.remaining_slots()});
        int unary_chain[MAX_TREE_NODES];
        for (int i = 0; i < u_len; ++i) {
            unary_chain[i] = get_unary_top0(i);
        }
        int added = tree.insert_chain(unary_chain, u_len, DraftNodeSource::Unary);
        fork_budget = std::max(0, fork_budget - added);
    }

    // Step 3: SAM suffix branch (if strong suffix match >= sam_min_len)
    if (has_sam && tree.remaining_slots() > 0 && fork_budget > 0) {
        int s_len = std::min(sam_len, tcfg.sam_max_len);
        // Only allow SAM to consume up to fork_budget new nodes
        int saved_max = tree.max_nodes;
        tree.max_nodes = std::min(saved_max, tree.n_nodes + fork_budget);
        int added = tree.insert_chain(sam_chain, s_len, DraftNodeSource::Suffix);
        tree.max_nodes = saved_max;
        fork_budget = std::max(0, fork_budget - added);
    }

    // Step 4: Margin-ranked Top-2 forks (`in_topK=1` catcher!) along primary positions 0..scan_depth-1.
    if (has_topk && sel_k >= 2 && fork_budget > 0 && tree.remaining_slots() > 0) {
        struct ForkCand {
            int pos;
            int parent_node;
            int alt_tok;
            float eff_margin;
            float rank_score; // lower is higher priority
        };
        ForkCand cands[MAX_TREE_NODES];
        int n_cands = 0;

        const int scan_lim = std::min(p_mapped, tcfg.fork_scan_depth);
        for (int pos = 0; pos < scan_lim; ++pos) {
            const int parent_node = (pos == 0) ? 0 : primary_nodes[pos - 1];
            const int* ids = df_topk_ids + pos * sel_k;
            const float* logs = df_topk_logits + pos * sel_k;

            // Choose highest-ranked Top-K token not already present under `parent_node`.
            int alt_idx = -1;
            for (int k = 0; k < std::min(sel_k, 4); ++k) {
                if (tree.find_child(parent_node, ids[k]) < 0) {
                    alt_idx = k;
                    break;
                }
            }
            if (alt_idx < 0) continue;

            // Effective margin = chosen_logit - alt_logit (negative when alt outranks sel!)
            float sel_log = logs[0];
            if (ids[0] != sel_chain[pos]) {
                sel_log = logs[std::min(1, sel_k - 1)];
                for (int k = 1; k < sel_k; ++k) {
                    if (ids[k] == sel_chain[pos]) { sel_log = logs[k]; break; }
                }
            }
            float eff_m = sel_log - logs[alt_idx];
            if (eff_m >= tcfg.high_conf_margin) continue;

            // Mild bias toward earlier positions: catching an early miss saves far more tokens.
            float score = eff_m + 0.15f * static_cast<float>(pos);
            cands[n_cands++] = ForkCand{pos, parent_node, ids[alt_idx], eff_m, score};
        }

        std::sort(cands, cands + n_cands, [](const ForkCand& a, const ForkCand& b) {
            if (a.rank_score != b.rank_score) return a.rank_score < b.rank_score;
            return a.pos < b.pos;
        });

        for (int ci = 0; ci < n_cands && fork_budget > 0 && tree.remaining_slots() > 0; ++ci) {
            const auto& fc = cands[ci];
            if (tree.find_child(fc.parent_node, fc.alt_tok) >= 0) continue;

            // Decide continuation tail length:
            //   - #1 lowest-margin fork gets up to 2 continuation tokens if budget >= 3 & margin < 1.5,
            //     or 1 continuation token if budget >= 2.
            //   - #2 fork gets 1 continuation token if margin < 0.8 and budget >= 3.
            int tail_len = 0;
            int max_tail_avail = std::min(nd_eff - 1 - fc.pos, std::min(fork_budget, tree.remaining_slots()) - 1);
            if (max_tail_avail > 0) {
                if (ci == 0) {
                    tail_len = (fc.eff_margin < 1.5f && max_tail_avail >= 2) ? 2 : 1;
                } else if (ci == 1 && fc.eff_margin < 0.8f && fork_budget >= 3) {
                    tail_len = 1;
                }
            }

            int tail[2] = {};
            int prev_t = fc.alt_tok;
            for (int t = 0; t < tail_len; ++t) {
                int tpos = fc.pos + 1 + t;
                int nt = next_tok_fn ? next_tok_fn(tpos, prev_t) : get_unary_top0(tpos);
                tail[t] = nt;
                prev_t = nt;
            }

            int added = tree.insert_fork(fc.parent_node, fc.alt_tok,
                                         tail_len > 0 ? tail : nullptr, tail_len,
                                         DraftNodeSource::Fork);
            fork_budget = std::max(0, fork_budget - added);
        }
    }

    // Step 5: Fill any remaining slots up to `cap` by extending primary `sel_chain` up to `nd_eff`.
    if (tree.remaining_slots() > 0 && p_mapped < nd_eff) {
        tree.insert_chain(sel_chain, nd_eff, DraftNodeSource::Primary);
    }

    return tree;
}

// 100% Lossless Greedy Tree Verification (temp == 0).
// Starting at root index 0, walks to the unique matching child while target argmax == child.token.
// Outputs:
//   - returns `n_acc` (number of accepted draft tokens, 0 .. tree.max_depth())
//   - `out_accepted_nodes[0] = 0`, `out_accepted_nodes[1..n_acc]` strictly increasing winning node indices
//   - `out_accepted_toks[0..n_acc-1]` accepted draft tokens (excludes root)
//   - `out_bonus_tok` = exact target argmax at frontier node (guaranteed >= 1 progress token)
static inline int verify_tree_greedy(
    const DraftTreeSpec& tree,
    const TargetDist* dists,
    int* out_accepted_nodes,
    int* out_accepted_toks,
    int& out_bonus_tok)
{
    if (tree.n_nodes <= 0 || !dists) {
        out_bonus_tok = 0;
        return 0;
    }

    int cur = 0;
    int n_acc = 0;
    if (out_accepted_nodes) out_accepted_nodes[0] = 0;

    while (true) {
        const int want = dists[cur].greedy_id;
        const int child = tree.find_child(cur, want);
        if (child >= 0) {
            n_acc++;
            if (out_accepted_nodes) out_accepted_nodes[n_acc] = child;
            if (out_accepted_toks) out_accepted_toks[n_acc - 1] = want;
            cur = child;
        } else {
            out_bonus_tok = want;
            return n_acc;
        }
    }
}

// 100% Lossless Stochastic Tree Verification (temp >= 0).
// For `is_greedy`: delegates to `verify_tree_greedy`.
// For `!is_greedy`: at each node `cur`, draws `tok ~ dists[cur]` directly from the exact target
// distribution. If `tok` matches a child of `cur`, accepts that child and continues; otherwise
// emits `tok` as `out_bonus_tok`.
// Proof of 100% losslessness & optimality:
//   - Every emitted token at step t is drawn from the exact conditional target distribution
//     P(· | prefix, root, x_0..x_{t-1}) evaluated with the exact causal ancestor mask `anc_mask[cur]`.
//   - Acceptance probability at `cur` equals sum_{c in children(cur)} P(c), the theoretical maximum
//     for any lossless verifier over a fixed candidate child set!
template <typename RandFn>
static inline int verify_tree_sampling(
    const DraftTreeSpec& tree,
    const TargetDist* dists,
    bool is_greedy,
    RandFn&& next_u01,
    int* out_accepted_nodes,
    int* out_accepted_toks,
    int& out_bonus_tok)
{
    if (is_greedy) {
        return verify_tree_greedy(tree, dists, out_accepted_nodes, out_accepted_toks, out_bonus_tok);
    }
    if (tree.n_nodes <= 0 || !dists) {
        out_bonus_tok = 0;
        return 0;
    }

    int cur = 0;
    int n_acc = 0;
    if (out_accepted_nodes) out_accepted_nodes[0] = 0;

    while (true) {
        const int sampled = dists[cur].sample(static_cast<double>(next_u01()));
        const int child = tree.find_child(cur, sampled);
        if (child >= 0) {
            n_acc++;
            if (out_accepted_nodes) out_accepted_nodes[n_acc] = child;
            if (out_accepted_toks) out_accepted_toks[n_acc - 1] = sampled;
            cur = child;
        } else {
            out_bonus_tok = sampled;
            return n_acc;
        }
    }
}

} // namespace orochi_metal
