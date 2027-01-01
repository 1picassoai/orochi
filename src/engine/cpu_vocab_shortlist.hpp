#pragma once
// cpu_vocab_shortlist.hpp — Zero-RAM Coalesced ASCII-Inclusive LM-Head Shortlist (OROCHI-CPU)
//
// Builds a strictly sorted, deduplicated active vocabulary shortlist for fast L3-resident
// speculative drafter LM-head projection (~16K-24K rows -> < 1.5 ms, 0 MB extra weight RAM):
//   - [0 .. base_n - 1] frequent BPE/SPM prefix
//   - ALL 1-byte & 2-byte printable ASCII / whitespace / newline / punctuation tokens
//     across the full vocab (recovers high-ID punctuation such as Gemma-4 236,768+!)
//   - ALL EOS / BOS / special token IDs
//   - Dynamic per-request prompt tokens merged in strict ascending order for coalesced
//     sequential mmap/arena lm_head reads.
//
// Level 2 header: ZERO dependency on cpu_moe_engine.hpp or any drafter header.
// Pure C++17, zero external dependencies, -fno-rtti compliant.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace orochi::cpu_moe {

struct ActiveVocabShortlist {
    std::vector<int> base_ids;    // Sorted ascending, deduplicated base vocab IDs
    std::vector<int> active_ids;  // Sorted ascending, deduplicated base_ids U prompt extras
    int vocab_size = 0;
    int base_prefix_n = 0;
    int ascii_extra_count = 0;
    int special_extra_count = 0;
    int prompt_extra_count = 0;

    static inline bool is_ascii_shortlist_byte(unsigned char c) {
        return (c >= 0x20 && c <= 0x7E) || c == '\n' || c == '\r' || c == '\t';
    }

    static inline bool is_ascii_shortlist_token(const std::string& decoded) {
        if (decoded.empty() || decoded.size() > 2) return false;
        for (unsigned char c : decoded) {
            if (!is_ascii_shortlist_byte(c)) return false;
        }
        return true;
    }

    void clear() {
        base_ids.clear();
        active_ids.clear();
        vocab_size = 0;
        base_prefix_n = 0;
        ascii_extra_count = 0;
        special_extra_count = 0;
        prompt_extra_count = 0;
    }

    // Build base shortlist once per loaded model (~5-10 ms on 262K vocab, 0 MB weight RAM):
    //   1. [0 .. min(base_n, V) - 1]
    //   2. Every token in [0 .. V - 1] decoding to 1-2 bytes of printable ASCII/whitespace/punctuation
    //   3. All EOS, BOS, and special token IDs
    // Templated on TokenizerT (duck-typed against CpuTokenizer) so Level 2 stays decoupled from CpuMoeEngine.
    template <typename TokenizerT>
    void build(const TokenizerT& tok, int base_n = 16384, int vocab_size_hint = 0) {
        clear();
        const int tok_v = static_cast<int>(tok.vocab.size());
        const int V = (tok_v > 0) ? tok_v : std::max(0, vocab_size_hint);
        if (V <= 0) return;

        vocab_size = V;
        const int prefix_end = std::clamp(base_n, 0, V);
        base_prefix_n = prefix_end;

        std::vector<uint8_t> seen(static_cast<size_t>(V), 0);

        // 1. Base frequent token prefix [0 .. prefix_end - 1]
        for (int id = 0; id < prefix_end; ++id) {
            seen[static_cast<size_t>(id)] = 1;
        }

        // 2. All EOS / BOS / special token IDs
        auto mark_special = [&](int id) {
            if (id >= 0 && id < V && !seen[static_cast<size_t>(id)]) {
                seen[static_cast<size_t>(id)] = 1;
                ++special_extra_count;
            }
        };
        mark_special(tok.bos_id);
        mark_special(tok.eos_id);
        for (int id : tok.eos_ids) {
            mark_special(id);
        }
        for (const auto& kv : tok.special_to_id) {
            mark_special(kv.second);
        }

        // 3. All 1-byte and 2-byte printable ASCII / whitespace / newline / punctuation tokens
        //    (recovers high-ID ASCII punctuation such as Gemma-4 IDs 236,768+!)
        for (int id = prefix_end; id < tok_v; ++id) {
            if (seen[static_cast<size_t>(id)]) continue;
            const std::string decoded = tok.decode_token(id);
            if (is_ascii_shortlist_token(decoded)) {
                seen[static_cast<size_t>(id)] = 1;
                ++ascii_extra_count;
            }
        }

        // Collect strictly ascending, deduplicated base_ids
        const size_t total_base = static_cast<size_t>(prefix_end + special_extra_count + ascii_extra_count);
        base_ids.reserve(total_base);
        for (int id = 0; id < V; ++id) {
            if (seen[static_cast<size_t>(id)]) {
                base_ids.push_back(id);
            }
        }
        active_ids = base_ids;
    }

    // Merge up to `max_extra` unseen prompt token IDs into `active_ids` (sorted ascending & deduplicated)
    // so LM-head evaluation coalesces consecutive runs and streams rows sequentially.
    template <typename IntT, std::enable_if_t<std::is_integral_v<IntT>, int> = 0>
    void update_with_prompt_span(const IntT* prompt_toks, size_t count, int max_extra = 2048) {
        prompt_extra_count = 0;
        if (!prompt_toks || count == 0 || max_extra <= 0 || vocab_size <= 0) {
            active_ids = base_ids;
            return;
        }

        const size_t cap = std::min(count, static_cast<size_t>(max_extra));
        std::unordered_set<int> added;
        added.reserve(cap * 2 + 16);
        std::vector<int> extra;
        extra.reserve(cap);

        // Scan most-recent tokens first so long prompts prioritize immediate context identifiers.
        for (size_t k = count; k > 0; --k) {
            if (static_cast<int>(extra.size()) >= max_extra) break;
            const int id = static_cast<int>(prompt_toks[k - 1]);
            if (id < 0 || id >= vocab_size) continue;
            if (std::binary_search(base_ids.begin(), base_ids.end(), id)) continue;
            if (added.insert(id).second) {
                extra.push_back(id);
            }
        }

        if (extra.empty()) {
            active_ids = base_ids;
            return;
        }

        std::sort(extra.begin(), extra.end());
        active_ids.clear();
        active_ids.reserve(base_ids.size() + extra.size());
        std::merge(base_ids.begin(), base_ids.end(),
                   extra.begin(), extra.end(),
                   std::back_inserter(active_ids));
        prompt_extra_count = static_cast<int>(extra.size());
    }

    void update_with_prompt(const std::vector<int>& prompt_toks, int max_extra = 2048) {
        update_with_prompt_span(prompt_toks.data(), prompt_toks.size(), max_extra);
    }

    // Ensure a single extra token (e.g., anchor_token when prompt_includes_anchor == false)
    // is present in `active_ids` while maintaining strict ascending order.
    void include_active_token(int id) {
        if (id < 0 || id >= vocab_size) return;
        auto it = std::lower_bound(active_ids.begin(), active_ids.end(), id);
        if (it == active_ids.end() || *it != id) {
            active_ids.insert(it, id);
            ++prompt_extra_count;
        }
    }

    void reset_active_to_base() {
        active_ids = base_ids;
        prompt_extra_count = 0;
    }

    const int* data() const { return active_ids.empty() ? nullptr : active_ids.data(); }
    int size() const { return static_cast<int>(active_ids.size()); }
    int base_size() const { return static_cast<int>(base_ids.size()); }
    bool empty() const { return active_ids.empty(); }
    bool covers_full_vocab() const { return vocab_size > 0 && static_cast<int>(active_ids.size()) >= vocab_size; }
    bool contains_base(int id) const { return std::binary_search(base_ids.begin(), base_ids.end(), id); }
    bool contains_active(int id) const { return std::binary_search(active_ids.begin(), active_ids.end(), id); }
};

} // namespace orochi::cpu_moe
