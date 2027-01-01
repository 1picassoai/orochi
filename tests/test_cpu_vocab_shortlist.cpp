// test_cpu_vocab_shortlist.cpp — Focused Unit Tests for ActiveVocabShortlist (OROCHI-CPU)
// Compile with ASan/UBSan & -Werror:
//   clang++ -std=c++17 -O2 -fno-rtti -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc
//     tests/test_cpu_vocab_shortlist.cpp -pthread -o /tmp/test_cpu_vocab_shortlist && /tmp/test_cpu_vocab_shortlist

#include "engine/cpu_vocab_shortlist.hpp"
#include "engine/cpu_moe_engine.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace orochi::cpu_moe;

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_failures; \
    } \
} while (0)

static bool is_strictly_sorted_unique(const std::vector<int>& v) {
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] <= v[i - 1]) return false;
    }
    return true;
}

// Standalone mock tokenizer proving ActiveVocabShortlist works with zero CpuMoeEngine dependency
struct MockTokenizer {
    std::vector<std::string> vocab;
    int bos_id = -1;
    int eos_id = -1;
    std::vector<int> eos_ids;
    std::unordered_map<std::string, int> special_to_id;

    std::string decode_token(int id) const {
        if (id < 0 || id >= static_cast<int>(vocab.size())) return "";
        return vocab[static_cast<size_t>(id)];
    }
};

// ============================================================================
// TEST 1: Gemma-4-style 250K SentencePiece Vocab High-ID ASCII Recovery & Merge
// ============================================================================
static void test_spm_high_id_ascii_and_prompt_merge() {
    std::printf("[TEST 1] ActiveVocabShortlist (Gemma-4 236,768+ ASCII recovery, sorting, dedup, prompt merge)...\n");

    const int V = 250000;
    std::vector<std::string> vocab(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
        vocab[static_cast<size_t>(i)] = "tok_" + std::to_string(i);
    }
    vocab[1] = "<eos>";
    vocab[2] = "<bos>";
    vocab[106] = "<end_of_turn>";
    vocab[248000] = "<turn|>";

    const std::vector<std::pair<int, std::string>> high_ascii = {
        {236768, "("},
        {236769, ")"},
        {236770, "["},
        {236771, "]"},
        {236772, "{"},
        {236773, "}"},
        {236787, ":"},
        {236788, "="},
        {236789, "."},
        {236790, ","},
        {236791, ";"},
        {236792, "+"},
        {236793, "-"},
        {236794, "*"},
        {236795, "/"},
        {236796, "<"},
        {236797, ">"},
        {236798, "\""},
        {236799, "'"},
        {236800, "\\"},
        {236801, "_"},
        {236802, "#"},
        {236810, "\xE2\x96\x81("},   // SPM metaspace " (" -> 2-byte ASCII
        {236811, "\xE2\x96\x81="},   // SPM metaspace " =" -> 2-byte ASCII
        {236812, "<0x0A>"},          // newline byte token -> "\n"
        {236813, "<0x09>"},          // tab byte token -> "\t"
        {236814, "=="},
        {236815, "->"},
        {236816, ":="},
        {236817, "a"},
        {236818, "Z"},
        {236819, "0"},
        {236820, "9"},
        {236821, "  "},
    };
    for (const auto& kv : high_ascii) {
        vocab[static_cast<size_t>(kv.first)] = kv.second;
    }

    vocab[200100] = "def";
    vocab[200101] = "日本語";
    vocab[200102] = "<0xFF>";
    vocab[200103] = "return";

    std::vector<int32_t> tok_types(static_cast<size_t>(V), 1);
    tok_types[248000] = 3;

    CpuTokenizer tok;
    tok.build(vocab, tok_types, {}, "spm", /*bos=*/2, /*eos=*/1, /*eot=*/106, /*add_bos=*/true);

    ActiveVocabShortlist sl;
    sl.build(tok, /*base_n=*/16384);

    CHECK(sl.vocab_size == V, "Expected vocab_size=%d, got %d", V, sl.vocab_size);
    CHECK(sl.base_prefix_n == 16384, "Expected base_prefix_n=16384, got %d", sl.base_prefix_n);
    CHECK(sl.ascii_extra_count == static_cast<int>(high_ascii.size()),
          "Expected ascii_extra_count=%zu, got %d", high_ascii.size(), sl.ascii_extra_count);
    CHECK(sl.special_extra_count == 1, "Expected 1 high-ID special (<turn|>), got %d", sl.special_extra_count);
    CHECK(is_strictly_sorted_unique(sl.base_ids), "base_ids is NOT strictly sorted & unique!");
    CHECK(sl.contains_base(0) && sl.contains_base(16383), "Prefix [0..16383] missing");
    CHECK(sl.contains_base(248000), "High-ID special token 248000 missing from base_ids");
    CHECK(!sl.covers_full_vocab(), "250K vocab shortlist should not cover full vocab");

    for (const auto& kv : high_ascii) {
        CHECK(sl.contains_base(kv.first), "High-ID ASCII token %d ('%s') missing from base_ids!",
              kv.first, kv.second.c_str());
    }
    CHECK(!sl.contains_base(200100), "3-char token 'def' should not be in base_ids");
    CHECK(!sl.contains_base(200101), "Non-ASCII token '日本語' should not be in base_ids");
    CHECK(!sl.contains_base(200102), "Non-printable byte <0xFF> should not be in base_ids");

    // Prompt merge with duplicates, base tokens, out-of-range IDs, and rare high-ID tokens
    std::vector<int> prompt = {
        -5, 10, 236768, 200100, 249999, 200103, 200100, 999999, 205555, 249999
    };
    sl.update_with_prompt(prompt, /*max_extra=*/2048);
    CHECK(is_strictly_sorted_unique(sl.active_ids), "active_ids is NOT strictly sorted & unique after prompt merge!");
    CHECK(sl.prompt_extra_count == 4, "Expected 4 unique unseen prompt tokens, got %d", sl.prompt_extra_count);
    CHECK(sl.contains_active(200100) && sl.contains_active(200103) &&
          sl.contains_active(205555) && sl.contains_active(249999),
          "Unseen prompt tokens missing from active_ids");
    CHECK(sl.size() == sl.base_size() + 4, "Expected active_ids size = base + 4");

    // max_extra cap (prioritizes most recent unseen prompt tokens)
    std::vector<int> many_rare = {180001, 180002, 180003, 180004, 180005, 180006};
    sl.update_with_prompt(many_rare, /*max_extra=*/3);
    CHECK(is_strictly_sorted_unique(sl.active_ids), "active_ids not sorted after capped merge");
    CHECK(sl.prompt_extra_count == 3, "Expected prompt_extra_count==3, got %d", sl.prompt_extra_count);
    CHECK(!sl.contains_active(200100), "Old request's prompt token leaked across update_with_prompt!");
    CHECK(sl.contains_active(180004) && sl.contains_active(180005) && sl.contains_active(180006),
          "Expected 3 most-recent unseen prompt tokens to be kept under max_extra cap");
    CHECK(!sl.contains_active(180001), "Oldest unseen token should have been capped out");

    // include_active_token + reset_active_to_base
    sl.include_active_token(200103);
    sl.include_active_token(200103); // duplicate no-op
    sl.include_active_token(-1);     // out-of-range no-op
    sl.include_active_token(V + 5);  // out-of-range no-op
    CHECK(is_strictly_sorted_unique(sl.active_ids), "active_ids not sorted after include_active_token");
    CHECK(sl.contains_active(200103), "include_active_token failed to insert 200103");
    CHECK(sl.prompt_extra_count == 4, "Expected prompt_extra_count==4, got %d", sl.prompt_extra_count);

    sl.reset_active_to_base();
    CHECK(sl.prompt_extra_count == 0, "Expected prompt_extra_count==0 after reset");
    CHECK(sl.size() == sl.base_size(), "Expected size==base_size after reset");
    CHECK(!sl.contains_active(200103), "Unseen token persisted after reset_active_to_base");

    std::printf("  PASS: base=%d (prefix=%d + ascii=%d + special=%d)\n",
                sl.base_size(), sl.base_prefix_n, sl.ascii_extra_count, sl.special_extra_count);
}

// ============================================================================
// TEST 2: GPT-2 BPE Byte-Decoded High-ID ASCII/Newline Recovery
// ============================================================================
static void test_gpt2_bpe_shortlist() {
    std::printf("[TEST 2] ActiveVocabShortlist (GPT-2 BPE byte-decoded ASCII/newline/EOS recovery)...\n");

    CpuTokenizer gpt_tok;
    gpt_tok.init_byte_tables();
    std::vector<std::string> gv(512);
    for (int i = 0; i < 512; ++i) gv[static_cast<size_t>(i)] = "word" + std::to_string(i);
    const std::string sp = gpt_tok.byte_to_utf8[static_cast<unsigned char>(' ')];
    const std::string nl = gpt_tok.byte_to_utf8[static_cast<unsigned char>('\n')];
    gv[400] = sp + "=";      // decodes to " ="
    gv[401] = nl;            // decodes to "\n"
    gv[402] = nl + nl;       // decodes to "\n\n"
    gv[403] = "==";          // decodes to "=="
    gv[404] = "<|im_end|>";  // special EOS
    std::vector<int32_t> gt(512, 1);
    gt[404] = 3;
    gpt_tok.build(gv, gt, {}, "gpt2", -1, 404, 404, false);

    ActiveVocabShortlist gsl;
    gsl.build(gpt_tok, /*base_n=*/128);
    CHECK(is_strictly_sorted_unique(gsl.base_ids), "GPT-2 base_ids not sorted");
    CHECK(gsl.contains_base(400) && gsl.contains_base(401) &&
          gsl.contains_base(402) && gsl.contains_base(403) && gsl.contains_base(404),
          "GPT-2 high-ID ASCII/newline/EOS tokens missing from base_ids!");
    CHECK(!gsl.contains_base(350), "Non-ASCII-short multi-char token 350 should not be in base_ids");

    std::printf("  PASS: GPT-2 BPE base=%d\n", gsl.base_size());
}

// ============================================================================
// TEST 3: Edge Cases — Empty Vocab, Full-Vocab Coverage, Int32 Span, Mock Tokenizer
// ============================================================================
static void test_edge_cases_and_mock_tokenizer() {
    std::printf("[TEST 3] ActiveVocabShortlist (empty vocab, full coverage, int32 span, standalone mock)...\n");

    // 3a. Empty tokenizer with vocab_size_hint
    MockTokenizer empty_tok;
    ActiveVocabShortlist sl_hint;
    sl_hint.build(empty_tok, /*base_n=*/100, /*vocab_size_hint=*/64);
    CHECK(sl_hint.vocab_size == 64, "Expected vocab_size=64 from hint, got %d", sl_hint.vocab_size);
    CHECK(sl_hint.size() == 64 && sl_hint.covers_full_vocab(), "Expected full vocab coverage for small hint");

    // 3b. Completely empty (V=0)
    ActiveVocabShortlist sl_zero;
    sl_zero.build(empty_tok, 100, 0);
    CHECK(sl_zero.empty() && sl_zero.data() == nullptr && !sl_zero.covers_full_vocab(),
          "Expected empty shortlist for V=0");
    const int32_t dummy[2] = {1, 2};
    sl_zero.update_with_prompt_span(dummy, 2, 16);
    CHECK(sl_zero.empty(), "update_with_prompt_span on empty shortlist should remain empty");

    // 3c. Standalone MockTokenizer with int32_t span merge
    MockTokenizer mtok;
    mtok.vocab.resize(256, "longword");
    mtok.bos_id = 200;
    mtok.eos_id = 201;
    mtok.eos_ids = {201, 202};
    mtok.special_to_id["<|end|>"] = 203;
    mtok.vocab[210] = "\r\n";
    mtok.vocab[211] = "\t";
    mtok.vocab[212] = "xyz"; // 3 chars -> excluded

    ActiveVocabShortlist msl;
    msl.build(mtok, /*base_n=*/32);
    CHECK(msl.base_prefix_n == 32, "Expected base_prefix_n=32");
    CHECK(msl.special_extra_count == 4, "Expected 4 specials (200..203), got %d", msl.special_extra_count);
    CHECK(msl.ascii_extra_count == 2, "Expected 2 ascii extras (210, 211), got %d", msl.ascii_extra_count);
    CHECK(!msl.contains_base(212), "3-char token 212 must not be in base");

    const std::vector<int32_t> span = {250, 212, 250, 5, 220};
    msl.update_with_prompt_span(span.data(), span.size(), 16);
    CHECK(msl.prompt_extra_count == 3, "Expected 3 prompt extras (212, 220, 250), got %d", msl.prompt_extra_count);
    CHECK(is_strictly_sorted_unique(msl.active_ids), "active_ids not sorted after int32_t span");
    CHECK(msl.contains_active(212) && msl.contains_active(220) && msl.contains_active(250),
          "Missing expected tokens from int32_t span");

    msl.clear();
    CHECK(msl.empty() && msl.base_size() == 0 && msl.vocab_size == 0, "clear() did not reset shortlist");

    std::printf("  PASS: edge cases & standalone mock tokenizer verified!\n");
}

int main() {
    test_spm_high_id_ascii_and_prompt_merge();
    test_gpt2_bpe_shortlist();
    test_edge_cases_and_mock_tokenizer();

    if (g_failures == 0) {
        std::printf("\nALL test_cpu_vocab_shortlist TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\ntest_cpu_vocab_shortlist FAILED with %d errors.\n", g_failures);
    return 1;
}
