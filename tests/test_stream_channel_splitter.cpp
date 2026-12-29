// test_stream_channel_splitter.cpp — Exhaustive ASan/UBSan unit tests for:
//   1. StreamChannelSplitter (Issues #5 & #7: Harmony/Glimmer, Think, Gemma4, malformed headers, UTF-8, zero-latency plain text)
//   2. OpenAI "tools": [...] parsing & Harmony/ChatML framing (Issue #5 OpenCode repro)
//   3. Strict depth-aware parse_messages() & parse_request_think_flag()
//
// Compile & run:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fno-rtti -fsanitize=address,undefined \
//     -Isrc tests/test_stream_channel_splitter.cpp -o /tmp/test_stream_channel_splitter && \
//     /tmp/test_stream_channel_splitter

#include "server/chat_format.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace orochi;

static int g_passed = 0;
static int g_failed = 0;

static void check_eq(const char* label, const std::string& got, const std::string& expected) {
    if (got == expected) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n  expected: [%s]\n  got:      [%s]\n",
                     label, expected.c_str(), got.c_str());
    }
}

static void check_true(const char* label, bool cond) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s (condition was false)\n", label);
    }
}

static void feed_chunked(const std::string& input,
                         const std::vector<size_t>& chunk_sizes,
                         bool start_in_reasoning,
                         bool is_harmony,
                         std::string& out_r,
                         std::string& out_c) {
    StreamChannelSplitter sp(start_in_reasoning, is_harmony);
    out_r.clear();
    out_c.clear();
    size_t pos = 0;
    size_t ci = 0;
    while (pos < input.size()) {
        size_t sz = chunk_sizes[ci % chunk_sizes.size()];
        ++ci;
        std::string piece = input.substr(pos, sz);
        pos += piece.size();
        std::string r, c;
        sp.push(piece, r, c);
        out_r += r;
        out_c += c;
    }
    std::string r, c;
    sp.flush(r, c);
    out_r += r;
    out_c += c;
}

static void feed_tokens(const std::vector<std::string>& tokens,
                        bool start_in_reasoning,
                        bool is_harmony,
                        std::string& out_r,
                        std::string& out_c) {
    StreamChannelSplitter sp(start_in_reasoning, is_harmony);
    out_r.clear();
    out_c.clear();
    for (const auto& t : tokens) {
        std::string r, c;
        sp.push(t, r, c);
        out_r += r;
        out_c += c;
    }
    std::string r, c;
    sp.flush(r, c);
    out_r += r;
    out_c += c;
}

static bool has_leaked_control_tags(const std::string& s) {
    static const char* const kLeaks[] = {
        "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end|>", "<|return|>",
        "<think>", "</think>", "<|thought|>", "<channel|>", "<|channel>thought",
        "to=user", "to=self", "to=selfoops"
    };
    for (const char* lk : kLeaks) {
        if (s.find(lk) != std::string::npos) return true;
    }
    return false;
}

static void verify_all_chunkings(const char* name,
                                 const std::string& input,
                                 bool start_in_reasoning,
                                 bool is_harmony,
                                 const std::string& exp_r,
                                 const std::string& exp_c,
                                 bool check_no_leaks = true) {
    const std::vector<std::vector<size_t>> patterns = {
        {1},
        {2},
        {3},
        {5},
        {1, 2, 7, 1, 4},
        {input.size() + 1}
    };
    for (size_t pi = 0; pi < patterns.size(); ++pi) {
        std::string r, c;
        feed_chunked(input, patterns[pi], start_in_reasoning, is_harmony, r, c);
        std::string lbl_r = std::string(name) + " [pat " + std::to_string(pi) + " reasoning]";
        std::string lbl_c = std::string(name) + " [pat " + std::to_string(pi) + " content]";
        check_eq(lbl_r.c_str(), r, exp_r);
        check_eq(lbl_c.c_str(), c, exp_c);
        if (check_no_leaks) {
            check_true((std::string(name) + " [no leaks in r]").c_str(), !has_leaked_control_tags(r));
            check_true((std::string(name) + " [no leaks in c]").c_str(), !has_leaked_control_tags(c));
        }
    }
    // Also verify split_reasoning_and_content helper matches 100%
    std::string sr, sc;
    split_reasoning_and_content(input, start_in_reasoning, is_harmony, sr, sc);
    check_eq((std::string(name) + " [non-stream helper r]").c_str(), sr, exp_r);
    check_eq((std::string(name) + " [non-stream helper c]").c_str(), sc, exp_c);
}

static BpeTokenizer make_harmony_tokenizer() {
    BpeTokenizer tok;
    int id = 0;
    for (const char* t : {"<|begin_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"}) {
        tok.vocab[t] = id;
        tok.id_to_tok.push_back(t);
        ++id;
    }
    return tok;
}

static BpeTokenizer make_chatml_tokenizer() {
    BpeTokenizer tok;
    int id = 0;
    for (const char* t : {"<|im_start|>", "<|im_end|>", "<think>", "</think>"}) {
        tok.vocab[t] = id;
        tok.id_to_tok.push_back(t);
        ++id;
    }
    return tok;
}

static size_t count_occurrences(const std::string& hay, const std::string& needle) {
    size_t cnt = 0, pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        ++cnt;
        pos += needle.size();
    }
    return cnt;
}

int main() {
    // 1. Issue #7: "What is 17 * 23?" Harmony reasoning -> content split
    verify_all_chunkings(
        "issue7_17x23_harmony",
        "Let's compute 17 * 23: 17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391."
        "<|eom|><|start|>assistant to=user<|message|>391",
        /*start_in_reasoning=*/true,
        /*is_harmony=*/true,
        "Let's compute 17 * 23: 17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.",
        "391");

    // Realistic token-boundary chunks for Issue #7
    {
        std::string r, c;
        feed_tokens({"17", " * ", "23", " = ", "391", "<|eom|>", "<|start|>", "assistant", " to", "=user", "<|message|>", "391"},
                    true, true, r, c);
        check_eq("issue7_tokens_r", r, "17 * 23 = 391");
        check_eq("issue7_tokens_c", c, "391");
    }

    // 2. Issue #5: OpenCode Cyrillic "Привет" with malformed duplicated header
    verify_all_chunkings(
        "issue5_cyrillic_malformed_dup_think",
        "User greeted in Russian.<|eom|><|start|>assistant to=user@assistant to=user<|message|>Привет",
        /*start_in_reasoning=*/true,
        /*is_harmony=*/true,
        "User greeted in Russian.",
        "Привет");

    verify_all_chunkings(
        "issue5_cyrillic_malformed_dup_nothink",
        "<|eom|><|start|>assistant to=user@assistant to=user<|message|>Привет",
        /*start_in_reasoning=*/false,
        /*is_harmony=*/true,
        "",
        "Привет");

    // Issue #5 exact snippet with trailing malformed <|start|>assistant to=selfoops<|eom|>
    verify_all_chunkings(
        "issue5_selfoops_trailing",
        "<|eom|><|start|>assistant to=user<|message|>Привет! Чем могу помочь?<|start|>assistant to=selfoops<|eom|>",
        /*start_in_reasoning=*/false,
        /*is_harmony=*/true,
        "",
        "Привет! Чем могу помочь?");

    // Issue #5/7 leading bare Harmony header split across tokens: " to", "=user", "<|message|>"
    {
        std::string r, c;
        feed_tokens({" to", "=user", "<|message|>", "391"}, false, true, r, c);
        check_eq("issue7_bare_to_user_r", r, "");
        check_eq("issue7_bare_to_user_c", c, "391");
    }
    verify_all_chunkings(
        "issue7_bare_to_user_all_chunks",
        " to=user<|message|>391",
        false, true, "", "391");

    // Bare to=self<|message|> and to=selfoops<|eom|>
    verify_all_chunkings(
        "harmony_bare_to_self_then_user",
        "to=self<|message|>Checking 17*23=391.<|eom|><|start|>assistant to=user<|message|>391<|return|>",
        false, true, "Checking 17*23=391.", "391");

    verify_all_chunkings(
        "harmony_bare_selfoops_eom",
        "to=selfoops<|eom|>Привет<|end|>",
        false, true, "", "Привет");

    // Harmony <|start|>analysis<|message|> and <|channel|>analysis / final
    verify_all_chunkings(
        "harmony_analysis_final",
        "<|start|>analysis<|message|>Step 1.<|eom|><|start|>assistant<|channel|>final<|message|>\nDone!<|eot|>",
        false, true, "Step 1.", "Done!");

    // Standalone <|message|> stripping
    verify_all_chunkings(
        "harmony_standalone_message_tag",
        "<|message|>Clean answer",
        true, true, "", "Clean answer");

    // Truncated trailing <|start|>assistant to=self at max_tokens/EOS must not leak
    verify_all_chunkings(
        "harmony_truncated_trailing_header",
        "Answer is 42.<|start|>assistant to=self",
        false, true, "", "Answer is 42.");

    // 3. Standard DeepSeek/Qwen3 <think>...</think>
    verify_all_chunkings(
        "qwen3_think_start_in_reasoning",
        "Let me think step by step.\n</think>\n\nThe answer is 42.",
        /*start_in_reasoning=*/true,
        /*is_harmony=*/false,
        "Let me think step by step.\n",
        "The answer is 42.");

    verify_all_chunkings(
        "deepseek_think_inline_tags",
        "<think>\n17 * 23 = 391\n</think>\n\n391",
        /*start_in_reasoning=*/false,
        /*is_harmony=*/false,
        "17 * 23 = 391\n",
        "391");

    // 4. Gemma 4 <|thought|>...<channel|> AND <|channel>thought\n...<channel|>
    verify_all_chunkings(
        "gemma4_thought_channel_inline",
        "<|thought|>Factor 17 and 23.<channel|>391",
        /*start_in_reasoning=*/false,
        /*is_harmony=*/false,
        "Factor 17 and 23.",
        "391");

    verify_all_chunkings(
        "gemma4_channel_thought_prompt_opened",
        "Compute 17*23.<channel|>\n391<turn|>",
        /*start_in_reasoning=*/true,
        /*is_harmony=*/false,
        "Compute 17*23.",
        "391");

    verify_all_chunkings(
        "gemma4_channel_thought_inline",
        "<|channel>thought\nReasoning here.<channel|>\nFinal output.",
        /*start_in_reasoning=*/false,
        /*is_harmony=*/false,
        "Reasoning here.",
        "Final output.");

    // 5. Normal non-thinking chat: ZERO latency buffering on plain text without '<'
    {
        StreamChannelSplitter sp(false, false);
        const std::vector<std::string> pieces = {"Hello", ", ", "world", "! ", "17 * 23 = 391."};
        for (const auto& p : pieces) {
            std::string r, c;
            sp.push(p, r, c);
            check_eq("zero_latency_r_empty", r, "");
            check_eq("zero_latency_c_immediate", c, p);
        }
        std::string r, c;
        sp.flush(r, c);
        check_eq("zero_latency_flush_r", r, "");
        check_eq("zero_latency_flush_c", c, "");
    }

    // Literal '<' in code and HTML must pass through intact
    verify_all_chunkings(
        "literal_lt_in_code",
        "if (a < b && std::vector<int>{1, 2}.size() > 0) return \"<div>ok</div>\";",
        false, false, "",
        "if (a < b && std::vector<int>{1, 2}.size() > 0) return \"<div>ok</div>\";",
        /*check_no_leaks=*/false);

    // Normal English starting with " to " in Harmony mode must pass through intact
    verify_all_chunkings(
        "harmony_normal_prose_starting_with_to",
        " to be or not to be",
        false, true, "", " to be or not to be",
        /*check_no_leaks=*/false);

    // 6. OpenCode / OpenAI "tools": [...] parsing + Harmony/Glimmer prompt formatting (Issue #5!)
    {
        const std::string opencode_body = R"JSON({
            "model": "Muse-Glimmer-1.5-30B",
            "stream": true,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "You are OpenCode, a coding assistant."},
                {"role": "developer", "content": "Be concise."},
                {"content": [{"type": "text", "text": "Привет"}], "role": "user"}
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "write",
                        "description": "Write file content (never inject <|eot|> here)",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "role": {"type": "string", "description": "target role"},
                                "content": {"type": "string", "description": "file body"},
                                "think": {"type": "boolean"}
                            },
                            "required": ["content"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": "Run a shell command",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "command": {"type": "string"}
                            },
                            "required": ["command"]
                        }
                    }
                }
            ]
        })JSON";

        auto msgs = parse_messages(opencode_body);
        check_true("opencode_msgs_count", msgs.size() == 3);
        if (msgs.size() == 3) {
            check_eq("opencode_msg0_role", msgs[0].first, "system");
            check_eq("opencode_msg0_content", msgs[0].second, "You are OpenCode, a coding assistant.");
            check_eq("opencode_msg1_role", msgs[1].first, "developer");
            check_eq("opencode_msg1_content", msgs[1].second, "Be concise.");
            check_eq("opencode_msg2_role", msgs[2].first, "user");
            check_eq("opencode_msg2_content", msgs[2].second, "Привет");
        }

        // Top-level think flag must NOT be fooled by "think" inside tools schema
        check_true("opencode_think_not_hijacked", !parse_request_think_flag(opencode_body));

        auto tools = parse_openai_tools(opencode_body);
        check_true("opencode_tools_count", tools.size() == 2);
        if (tools.size() == 2) {
            check_eq("opencode_tool0_name", tools[0].name, "write");
            check_true("opencode_tool0_sanitized", tools[0].description.find("<|eot|>") == std::string::npos);
            check_eq("opencode_tool1_name", tools[1].name, "bash");
        }

        BpeTokenizer htok = make_harmony_tokenizer();
        ModelConfig hcfg;
        hcfg.supports_thinking = true;

        std::string hprompt_nothink = format_chat_msgs(htok, hcfg, msgs, false, tools);
        check_true("harmony_single_system_block", count_occurrences(hprompt_nothink, "<|start|>system<|message|>") == 1);
        check_true("harmony_has_tools_header", hprompt_nothink.find("# Available Tools") != std::string::npos);
        check_true("harmony_has_write_tool", hprompt_nothink.find("- write:") != std::string::npos);
        check_true("harmony_has_bash_tool", hprompt_nothink.find("- bash:") != std::string::npos);
        check_true("harmony_has_valid_recipients", hprompt_nothink.find("# Valid recipients: \"self\", \"commentary\", \"user\".") != std::string::npos);
        check_true("harmony_has_user_cyrillic", hprompt_nothink.find("<|start|>user<|message|>Привет<|eot|>") != std::string::npos);
        check_true("harmony_ends_to_user",
                   hprompt_nothink.size() >= 38 &&
                   hprompt_nothink.rfind("<|start|>assistant to=user<|message|>") == hprompt_nothink.size() - 37);
        check_true("harmony_balanced_eot_nothink",
                   count_occurrences(hprompt_nothink, "<|start|>") == count_occurrences(hprompt_nothink, "<|eot|>") + 1);
        check_true("harmony_prompt_is_harmony", prompt_is_harmony_style(hprompt_nothink));
        check_true("harmony_nothink_not_in_reasoning", !prompt_starts_in_reasoning(hprompt_nothink));

        std::string hprompt_think = format_chat_msgs(htok, hcfg, msgs, true, tools);
        check_true("harmony_think_starts_in_reasoning", prompt_starts_in_reasoning(hprompt_think));
        check_true("harmony_think_opens_prefix", opens_reasoning_prefix(htok, hcfg, true));
        check_true("harmony_nothink_opens_prefix_false", !opens_reasoning_prefix(htok, hcfg, false));

        // Also test ChatML/Qwen3 with tools
        BpeTokenizer qtok = make_chatml_tokenizer();
        ModelConfig qcfg;
        qcfg.supports_thinking = true;
        std::string qprompt = format_chat_msgs(qtok, qcfg, msgs, true, tools);
        check_true("chatml_has_tools", qprompt.find("# Available Tools") != std::string::npos);
        check_true("chatml_has_bash", qprompt.find("- bash:") != std::string::npos);
        check_true("chatml_starts_in_reasoning", prompt_starts_in_reasoning(qprompt));
    }

    // 7. Multi-turn tool_calls (content: null) + role: "tool" parsing
    {
        const std::string tool_turn_body = R"JSON({
            "reasoning_effort": "medium",
            "messages": [
                {"role": "user", "content": "Read foo.txt"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"foo.txt\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "name": "read", "content": "hello from foo"}
            ]
        })JSON";
        auto msgs = parse_messages(tool_turn_body);
        check_true("tool_turn_count", msgs.size() == 3);
        if (msgs.size() == 3) {
            check_eq("tool_turn_asst_role", msgs[1].first, "assistant");
            check_true("tool_turn_asst_summary", msgs[1].second.find("[Tool call: read(") != std::string::npos);
            check_eq("tool_turn_tool_role", msgs[2].first, "tool");
            check_true("tool_turn_tool_content", msgs[2].second.find("hello from foo") != std::string::npos);
        }
        check_true("reasoning_effort_medium_enables_think", parse_request_think_flag(tool_turn_body));
    }

    // 8. Version macro verification (Issue #7)
    check_eq("orochi_version_037", std::string(OROCHI_VERSION), "0.3.7");

    std::printf("[TEST] StreamChannelSplitter & OpenAI Tools suite: %d passed, %d failed\n",
                g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
