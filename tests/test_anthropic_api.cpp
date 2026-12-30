// test_anthropic_api.cpp — Comprehensive ASan/UBSan unit tests for Anthropic /v1/messages & /v1/messages/count_tokens
//
// Compile & run:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fno-rtti -fsanitize=address,undefined \
//     -Isrc tests/test_anthropic_api.cpp -o /tmp/test_anthropic_api && \
//     /tmp/test_anthropic_api

#include "server/anthropic_api.hpp"
#include "server/http_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace orochi;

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

static void check_eq_str(const char* label, const std::string& got, const std::string& expected) {
    if (got == expected) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n  expected: [%s]\n  got:      [%s]\n",
                     label, expected.c_str(), got.c_str());
    }
}

static void check_eq_int(const char* label, int got, int expected) {
    if (got == expected) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n  expected: %d\n  got:      %d\n",
                     label, expected, got);
    }
}

struct ParsedSseEvent {
    std::string event;
    std::string data;
};

static std::vector<ParsedSseEvent> parse_sse_stream(const std::string& raw) {
    std::vector<ParsedSseEvent> out;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t sep = raw.find("\n\n", pos);
        std::string frame = (sep == std::string::npos) ? raw.substr(pos) : raw.substr(pos, sep - pos);
        pos = (sep == std::string::npos) ? raw.size() : (sep + 2);
        if (frame.empty()) continue;
        ParsedSseEvent ev;
        std::istringstream iss(frame);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.rfind("event: ", 0) == 0) ev.event = line.substr(7);
            else if (line.rfind("data: ", 0) == 0) ev.data = line.substr(6);
        }
        if (!ev.event.empty() || !ev.data.empty()) {
            out.push_back(std::move(ev));
        }
    }
    return out;
}

static void test_route_matching() {
    check_true("route exact /v1/messages",
               http_req_matches_route("POST /v1/messages HTTP/1.1\r\n", "POST", "/v1/messages"));
    check_true("route query /v1/messages?beta=true",
               http_req_matches_route("POST /v1/messages?beta=true HTTP/1.1\r\n", "POST", "/v1/messages"));
    check_true("route /v1/messages does NOT match count_tokens",
               !http_req_matches_route("POST /v1/messages/count_tokens HTTP/1.1\r\n", "POST", "/v1/messages"));
    check_true("route /v1/messages/count_tokens exact",
               http_req_matches_route("POST /v1/messages/count_tokens HTTP/1.1\r\n", "POST", "/v1/messages/count_tokens"));
    check_true("route /v1/messages/count_tokens?beta=true",
               http_req_matches_route("POST /v1/messages/count_tokens?beta=true HTTP/1.1\r\n", "POST", "/v1/messages/count_tokens"));
    check_true("path match /v1/messages?beta=true",
               http_path_matches_route("/v1/messages?beta=true", "/v1/messages"));
    check_true("path non-match /v1/messages/count_tokens vs /v1/messages",
               !http_path_matches_route("/v1/messages/count_tokens", "/v1/messages"));
}

static void test_request_parsing_string_and_blocks() {
    // 1. Plain string system + messages + defaults
    {
        std::string body = R"JSON({
            "model": "claude-sonnet-4-20250514",
            "system": "You are a systems engineer.",
            "messages": [{"role": "user", "content": "Hello!"}],
            "temperature": 0.3,
            "top_p": 0.9,
            "stop_sequences": ["DONE", "\nHuman:"],
            "stream": true,
            "thinking": {"type": "enabled", "budget_tokens": 8192}
        })JSON";
        AnthropicRequest req;
        std::string err;
        check_true("parse plain request ok", parse_anthropic_request(body, req, err));
        check_eq_str("model", req.model, "claude-sonnet-4-20250514");
        check_eq_str("system plain", req.system_text, "You are a systems engineer.");
        check_eq_int("default max_tokens", req.max_tokens, 4096);
        check_true("has_temperature", req.has_temperature && req.temperature > 0.29 && req.temperature < 0.31);
        check_true("has_top_p", req.has_top_p && req.top_p > 0.89 && req.top_p < 0.91);
        check_true("stream true", req.stream);
        check_true("thinking enabled", req.thinking_enabled);
        check_eq_int("thinking budget", req.thinking_budget_tokens, 8192);
        check_eq_int("stop_sequences count", (int)req.stop_sequences.size(), 2);
        check_eq_str("stop_seq[0]", req.stop_sequences[0], "DONE");
        check_eq_str("stop_seq[1]", req.stop_sequences[1], "\nHuman:");
        check_eq_int("messages count", (int)req.messages.size(), 1);
        check_eq_str("msg[0].role", req.messages[0].first, "user");
        check_eq_str("msg[0].content", req.messages[0].second, "Hello!");
    }

    // 2. Claude Code style: block-array system + multi-turn tool_use & tool_result + tools
    {
        std::string body = R"JSON({
            "model": "claude-opus-4-6",
            "max_tokens": 2048,
            "thinking": {"type": "adaptive"},
            "system": [
                {"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Always verify changes."}
            ],
            "tools": [
                {
                    "name": "Read",
                    "description": "Read a file from disk",
                    "input_schema": {
                        "type": "object",
                        "properties": {"file_path": {"type": "string"}},
                        "required": ["file_path"]
                    }
                },
                {
                    "name": "Bash",
                    "description": "Run a shell command",
                    "input_schema": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"]
                    }
                }
            ],
            "tool_choice": {"type": "auto"},
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Inspect Makefile"}]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "internal thought should not pollute history"},
                        {"type": "text", "text": "Reading Makefile now."},
                        {"type": "tool_use", "id": "toolu_01ABC", "name": "Read", "input": {"file_path": "Makefile"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_01ABC",
                            "is_error": false,
                            "content": [{"type": "text", "text": "CXX := clang++\nall: build/orochi"}]
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_01ERR",
                            "is_error": true,
                            "content": "permission denied"
                        },
                        {"type": "text", "text": "Now summarize."}
                    ]
                }
            ]
        })JSON";

        AnthropicRequest req;
        std::string err;
        check_true("parse claude code request ok", parse_anthropic_request(body, req, err));
        check_eq_int("max_tokens 2048", req.max_tokens, 2048);
        check_true("adaptive thinking enabled", req.thinking_enabled);
        check_eq_str("system blocks joined", req.system_text, "You are Claude Code.\nAlways verify changes.");
        check_eq_int("tools count", (int)req.tools.size(), 2);
        check_eq_str("tool[0].name", req.tools[0].name, "Read");
        check_true("tool[0].parameters_json has file_path",
                   req.tools[0].parameters_json.find("\"file_path\"") != std::string::npos);
        check_eq_str("tool[1].name", req.tools[1].name, "Bash");
        check_eq_str("tool_choice", req.tool_choice_type, "auto");

        check_eq_int("3 conversation messages", (int)req.messages.size(), 3);
        check_eq_str("turn 0 content", req.messages[0].second, "Inspect Makefile");
        check_true("turn 1 omits thinking",
                   req.messages[1].second.find("internal thought") == std::string::npos);
        check_true("turn 1 has text",
                   req.messages[1].second.find("Reading Makefile now.") != std::string::npos);
        check_true("turn 1 serializes tool_use",
                   req.messages[1].second.find("<tool_call>") != std::string::npos &&
                   req.messages[1].second.find("\"name\":\"Read\"") != std::string::npos &&
                   req.messages[1].second.find("\"file_path\": \"Makefile\"") != std::string::npos);
        check_eq_str("turn 2 role preserved as user", req.messages[2].first, "user");
        check_true("turn 2 has tool_result 1 block array content",
                   req.messages[2].second.find("tool_use_id=\"toolu_01ABC\"") != std::string::npos &&
                   req.messages[2].second.find("CXX := clang++") != std::string::npos);
        check_true("turn 2 has tool_result 2 string content + is_error",
                   req.messages[2].second.find("tool_use_id=\"toolu_01ERR\"") != std::string::npos &&
                   req.messages[2].second.find("is_error=\"true\"") != std::string::npos &&
                   req.messages[2].second.find("permission denied") != std::string::npos);
        check_true("turn 2 has trailing user text",
                   req.messages[2].second.find("Now summarize.") != std::string::npos);

        // Verify build_anthropic_chat_messages produces a SINGLE system message with tools + invocation syntax
        auto chat_msgs = build_anthropic_chat_messages(req, false);
        check_eq_int("chat_msgs count (1 sys + 3 turns)", (int)chat_msgs.size(), 4);
        check_eq_str("chat_msgs[0].role == system", chat_msgs[0].first, "system");
        check_true("chat_msgs[0] includes system + Read + Bash + <tool_call>",
                   chat_msgs[0].second.find("You are Claude Code.") != std::string::npos &&
                   chat_msgs[0].second.find("- Read:") != std::string::npos &&
                   chat_msgs[0].second.find("- Bash:") != std::string::npos &&
                   chat_msgs[0].second.find("<tool_call>") != std::string::npos);
    }

    // 3. Error validation cases
    {
        AnthropicRequest req;
        std::string err;
        check_true("reject non-JSON", !parse_anthropic_request("not json", req, err));
        check_true("reject missing messages", !parse_anthropic_request("{\"model\":\"x\"}", req, err));
        check_true("reject empty messages", !parse_anthropic_request("{\"messages\":[]}", req, err));
        check_true("reject max_tokens <= 0",
                   !parse_anthropic_request("{\"max_tokens\":0,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", req, err));
    }
}

static void test_tool_call_payload_parsing() {
    AnthropicToolCall tc;
    check_true("parse standard JSON tool_call",
               parse_anthropic_tool_call_payload(R"({"name":"Bash","arguments":{"command":"git status"}})", tc));
    check_eq_str("std name", tc.name, "Bash");
    check_eq_str("std input", tc.input_json, R"({"command":"git status"})");

    check_true("parse input alias + fenced markdown",
               parse_anthropic_tool_call_payload("```json\n{\"name\":\"Read\",\"input\":{\"file_path\":\"src/main.cpp\"}}\n```", tc));
    check_eq_str("input alias name", tc.name, "Read");
    check_eq_str("input alias json", tc.input_json, R"({"file_path":"src/main.cpp"})");

    check_true("parse stringified arguments",
               parse_anthropic_tool_call_payload(R"({"name":"Grep","arguments":"{\"pattern\":\"anthropic\"}"})", tc));
    check_eq_str("stringified name", tc.name, "Grep");
    check_eq_str("stringified input", tc.input_json, R"({"pattern":"anthropic"})");

    check_true("parse zero-arg tool",
               parse_anthropic_tool_call_payload(R"({"name":"GetStatus"})", tc));
    check_eq_str("zero-arg name", tc.name, "GetStatus");
    check_eq_str("zero-arg input", tc.input_json, "{}");

    check_true("parse nested function wrapper",
               parse_anthropic_tool_call_payload(R"({"function":{"name":"Glob","arguments":{"pattern":"*.hpp"}}})", tc));
    check_eq_str("nested name", tc.name, "Glob");
    check_eq_str("nested input", tc.input_json, R"({"pattern":"*.hpp"})");

    check_true("parse Qwen3.5 XML style",
               parse_anthropic_tool_call_payload("<function=Edit>\n<parameter=file_path>\nsrc/a.cpp\n</parameter>\n<parameter=replace_all>\ntrue\n</parameter>\n</function>", tc));
    check_eq_str("qwen35 xml name", tc.name, "Edit");
    check_eq_str("qwen35 xml input", tc.input_json, R"({"file_path":"src/a.cpp","replace_all":true})");

    check_true("reject malformed payload",
               !parse_anthropic_tool_call_payload("{broken json", tc));
}

static void test_non_streaming_response() {
    // Thinking + Text + Two Tool Calls -> exact Anthropic JSON schema
    std::string raw =
        "<think>I need to read Makefile and check git status.</think>\n"
        "Let me inspect the repository.\n"
        "<tool_call>\n{\"name\":\"Read\",\"arguments\":{\"file_path\":\"Makefile\"}}\n</tool_call>\n"
        "<tool_call>\n{\"name\":\"Bash\",\"arguments\":{\"command\":\"git status\"}}\n</tool_call>\n";

    std::string js = build_anthropic_message_json(
        "msg_orochi_test_1", "claude-sonnet-4", raw,
        false, false, true, {}, true, 128, 42);

    check_true("non-stream has id", js.find("\"id\":\"msg_orochi_test_1\"") != std::string::npos);
    check_true("non-stream has type message", js.find("\"type\":\"message\"") != std::string::npos);
    check_true("non-stream has role assistant", js.find("\"role\":\"assistant\"") != std::string::npos);
    check_true("non-stream has thinking block",
               js.find("{\"type\":\"thinking\",\"thinking\":\"I need to read Makefile and check git status.\"}") != std::string::npos);
    check_true("non-stream has text block",
               js.find("{\"type\":\"text\",\"text\":\"Let me inspect the repository.\\n\"}") != std::string::npos);
    check_true("non-stream has tool_use 0 raw JSON input",
               js.find("{\"type\":\"tool_use\",\"id\":\"toolu_msg_orochi_test_1_0\",\"name\":\"Read\",\"input\":{\"file_path\":\"Makefile\"}}") != std::string::npos);
    check_true("non-stream has tool_use 1 raw JSON input",
               js.find("{\"type\":\"tool_use\",\"id\":\"toolu_msg_orochi_test_1_1\",\"name\":\"Bash\",\"input\":{\"command\":\"git status\"}}") != std::string::npos);
    check_true("non-stream stop_reason is tool_use",
               js.find("\"stop_reason\":\"tool_use\",\"stop_sequence\":null") != std::string::npos);
    check_true("non-stream usage",
               js.find("\"usage\":{\"input_tokens\":128,\"output_tokens\":42}") != std::string::npos);
    check_true("non-stream is valid JSON object",
               anthropic_detail::is_valid_json_object_str(js));

    // Stop sequence truncation
    std::string js_stop = build_anthropic_message_json(
        "msg_stop", "orochi", "Hello world! STOP_HERE trailing junk",
        false, false, false, {"STOP_HERE"}, false, 10, 5);
    check_true("stop_sequence truncated content",
               js_stop.find("{\"type\":\"text\",\"text\":\"Hello world! \"}") != std::string::npos);
    check_true("stop_sequence stop_reason",
               js_stop.find("\"stop_reason\":\"stop_sequence\",\"stop_sequence\":\"STOP_HERE\"") != std::string::npos);
    check_true("stop_sequence valid JSON", anthropic_detail::is_valid_json_object_str(js_stop));

    // Max tokens
    std::string js_max = build_anthropic_message_json(
        "msg_max", "orochi", "Partial answer",
        false, false, false, {}, false, 10, 16);
    check_true("max_tokens stop_reason",
               js_max.find("\"stop_reason\":\"max_tokens\"") != std::string::npos);
}

static void test_streaming_sse_all_chunkings() {
    const std::string raw =
        "<think>Step 1: check files.</think>\n"
        "Running Read now.\n"
        "<tool_call>\n{\"name\":\"Read\",\"arguments\":{\"file_path\":\"src/main.cpp\"}}\n</tool_call>\n";

    const std::vector<size_t> chunk_sizes = {1, 2, 3, 7, 19, raw.size() + 1};
    for (size_t csz : chunk_sizes) {
        std::string wire;
        AnthropicStreamEmitter emitter(
            "msg_sse_1", "claude-sonnet-4", 77,
            false, false, true, {},
            [&](const std::string& frame) -> bool {
                wire += frame;
                return true;
            });
        check_true("sse start", emitter.start());
        check_true("sse ping", emitter.emit_ping());
        for (size_t pos = 0; pos < raw.size(); pos += csz) {
            check_true("sse push", emitter.push(raw.substr(pos, csz)));
        }
        check_true("sse finish", emitter.finish(true, 33));

        auto events = parse_sse_stream(wire);
        check_true("sse >= 10 events", events.size() >= 10);
        check_eq_str("ev[0] message_start", events[0].event, "message_start");
        check_true("ev[0] input_tokens 77",
                   events[0].data.find("\"input_tokens\":77") != std::string::npos);
        check_eq_str("ev[1] ping", events[1].event, "ping");
        check_eq_str("ev[1] ping data", events[1].data, "{\"type\":\"ping\"}");

        // Reconstruct blocks from SSE stream to prove 100% lossless chunking invariance
        std::string acc_thinking, acc_text, acc_tool_name, acc_tool_json;
        std::vector<std::string> block_types;
        int closed_blocks = 0;
        bool saw_message_delta = false;
        bool saw_message_stop = false;

        for (const auto& ev : events) {
            check_true("every SSE data is valid JSON object",
                       anthropic_detail::is_valid_json_object_str(ev.data));
            if (ev.event == "content_block_start") {
                if (ev.data.find("\"type\":\"thinking\"") != std::string::npos) block_types.push_back("thinking");
                else if (ev.data.find("\"type\":\"text\"") != std::string::npos) block_types.push_back("text");
                else if (ev.data.find("\"type\":\"tool_use\"") != std::string::npos) {
                    block_types.push_back("tool_use");
                    size_t cb = chat_json::find_top_level_key(ev.data, "content_block");
                    size_t np = chat_json::find_key_in_object(ev.data, cb, "name");
                    BpeTokenizer::parse_json_str(ev.data, np, acc_tool_name);
                }
            } else if (ev.event == "content_block_delta") {
                size_t dp = chat_json::find_top_level_key(ev.data, "delta");
                std::string dt;
                size_t tp = chat_json::find_key_in_object(ev.data, dp, "type");
                BpeTokenizer::parse_json_str(ev.data, tp, dt);
                if (dt == "thinking_delta") {
                    size_t vp = chat_json::find_key_in_object(ev.data, dp, "thinking");
                    std::string s; BpeTokenizer::parse_json_str(ev.data, vp, s);
                    acc_thinking += s;
                } else if (dt == "text_delta") {
                    size_t vp = chat_json::find_key_in_object(ev.data, dp, "text");
                    std::string s; BpeTokenizer::parse_json_str(ev.data, vp, s);
                    acc_text += s;
                } else if (dt == "input_json_delta") {
                    size_t vp = chat_json::find_key_in_object(ev.data, dp, "partial_json");
                    std::string s; BpeTokenizer::parse_json_str(ev.data, vp, s);
                    acc_tool_json += s;
                }
            } else if (ev.event == "content_block_stop") {
                ++closed_blocks;
            } else if (ev.event == "message_delta") {
                saw_message_delta = true;
                check_true("message_delta stop_reason tool_use",
                           ev.data.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
                check_true("message_delta output_tokens 33",
                           ev.data.find("\"output_tokens\":33") != std::string::npos);
            } else if (ev.event == "message_stop") {
                saw_message_stop = true;
            }
        }

        check_eq_int("3 content blocks", (int)block_types.size(), 3);
        if (block_types.size() == 3) {
            check_eq_str("block 0 thinking", block_types[0], "thinking");
            check_eq_str("block 1 text", block_types[1], "text");
            check_eq_str("block 2 tool_use", block_types[2], "tool_use");
        }
        check_eq_int("3 closed blocks", closed_blocks, 3);
        check_eq_str("reconstructed thinking", acc_thinking, "Step 1: check files.");
        check_eq_str("reconstructed text", acc_text, "Running Read now.\n");
        check_eq_str("reconstructed tool name", acc_tool_name, "Read");
        check_eq_str("reconstructed tool input_json", acc_tool_json, R"({"file_path":"src/main.cpp"})");
        check_true("saw message_delta", saw_message_delta);
        check_true("saw message_stop", saw_message_stop);
    }
}

static void test_streaming_stop_sequence_and_harmony() {
    // 1-byte chunked stop sequence
    {
        std::string raw = "Alpha Beta<<<END>>>Gamma";
        std::string wire;
        AnthropicStreamEmitter emitter(
            "msg_stop_sse", "orochi", 12,
            false, false, false, {"<<<END>>>"},
            [&](const std::string& frame) -> bool { wire += frame; return true; });
        emitter.start();
        bool stopped_early = false;
        for (size_t i = 0; i < raw.size(); ++i) {
            if (!emitter.push(raw.substr(i, 1))) {
                stopped_early = true;
                break;
            }
        }
        check_true("stop_sequence halted stream early", stopped_early && emitter.stopped_by_sequence());
        emitter.finish(false, 5);
        auto events = parse_sse_stream(wire);
        std::string acc_text;
        bool saw_stop_reason = false;
        for (const auto& ev : events) {
            if (ev.event == "content_block_delta") {
                size_t dp = chat_json::find_top_level_key(ev.data, "delta");
                size_t vp = chat_json::find_key_in_object(ev.data, dp, "text");
                std::string s; BpeTokenizer::parse_json_str(ev.data, vp, s);
                acc_text += s;
            } else if (ev.event == "message_delta") {
                saw_stop_reason = (ev.data.find("\"stop_reason\":\"stop_sequence\"") != std::string::npos &&
                                   ev.data.find("\"stop_sequence\":\"<<<END>>>\"") != std::string::npos);
            }
        }
        check_eq_str("stop_sequence 1-byte text", acc_text, "Alpha Beta");
        check_true("stop_sequence 1-byte reason", saw_stop_reason);
    }

    // Harmony stream byte-by-byte with tool call only (no empty text block before tool_use!)
    {
        std::string raw = "Need bash.<|eom|><|start|>assistant to=user<|message|>\n<tool_call>\n{\"name\":\"Bash\",\"arguments\":{\"command\":\"ls\"}}\n</tool_call>";
        std::string wire;
        AnthropicStreamEmitter emitter(
            "msg_harm", "glimmer", 50,
            true, true, true, {},
            [&](const std::string& frame) -> bool { wire += frame; return true; });
        emitter.start();
        for (size_t i = 0; i < raw.size(); ++i) {
            check_true("harmony push", emitter.push(raw.substr(i, 1)));
        }
        check_true("harmony finish", emitter.finish(true, 15));
        check_true("harmony no leaked <|start|>", wire.find("<|start|>") == std::string::npos);
        check_true("harmony no leaked <|eom|>", wire.find("<|eom|>") == std::string::npos);
        check_true("harmony emitted thinking", wire.find("\"thinking_delta\"") != std::string::npos);
        check_true("harmony emitted tool_use", wire.find("\"type\":\"tool_use\"") != std::string::npos);
        check_true("harmony skipped empty text block before tool_use", wire.find("\"type\":\"text\"") == std::string::npos);
    }
}

static void test_count_tokens_errors_and_chunked() {
    check_eq_str("count_tokens JSON", build_anthropic_count_tokens_json(421), "{\"input_tokens\":421}");
    check_eq_str("count_tokens clamps negative", build_anthropic_count_tokens_json(-5), "{\"input_tokens\":0}");

    std::string err_js = anthropic_error_json("invalid_request_error", "bad \"field\"\nline2");
    check_eq_str("error JSON", err_js,
                 "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"bad \\\"field\\\"\\nline2\"}}");
    check_true("error JSON valid", anthropic_detail::is_valid_json_object_str(err_js));

    std::string chunked = "5;ext=1\r\nHello\r\n7\r\n, world\r\n0\r\n\r\n";
    check_eq_str("decode_http_chunked_body", decode_http_chunked_body(chunked), "Hello, world");
}

int main() {
    test_route_matching();
    test_request_parsing_string_and_blocks();
    test_tool_call_payload_parsing();
    test_non_streaming_response();
    test_streaming_sse_all_chunkings();
    test_streaming_stop_sequence_and_harmony();
    test_count_tokens_errors_and_chunked();

    std::printf("[TEST_ANTHROPIC_API] Passed: %d | Failed: %d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
