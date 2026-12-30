#pragma once
// anthropic_api.hpp — Shared, backend-agnostic Anthropic Messages API (/v1/messages & /v1/messages/count_tokens)
// Compatible with Claude Code, @anthropic-ai/sdk, and anthropic Python SDK across:
//   - src/metal/metal_http.hpp    (Apple Silicon Metal 4 + Multi-Slot Continuous Batching)
//   - src/server/http_server.hpp  (Pure Vulkan 1.2 Dense + Multi-Slot Continuous Batching)
//   - src/server/tiered_http.cpp  (Frontier Tiered MoE: Kimi-K2 1T, DeepSeek-V4.1 763B, GLM-5 744B, DeepSeek-R1 671B, Qwen3.5 397B)
#include "chat_format.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace orochi {

inline constexpr const char* kAnthropicCorsAllowHeaders =
    "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta";

// Route matcher for raw HTTP request lines ("POST /v1/messages HTTP/1.1" or "POST /v1/messages?beta=true HTTP/1.1")
inline bool http_req_matches_route(const std::string& req, const char* method, const char* route) {
    if (!method || !route) return false;
    const size_t mlen = std::strlen(method);
    const size_t rlen = std::strlen(route);
    if (req.size() < mlen + 1 + rlen) return false;
    if (req.compare(0, mlen, method) != 0 || req[mlen] != ' ') return false;
    if (req.compare(mlen + 1, rlen, route) != 0) return false;
    const size_t next = mlen + 1 + rlen;
    if (next == req.size()) return true;
    char c = req[next];
    return c == ' ' || c == '?' || c == '\r' || c == '\n';
}

// Route matcher for parsed HTTP paths ("/v1/messages" or "/v1/messages?beta=true")
inline bool http_path_matches_route(const std::string& path, const char* route) {
    if (!route) return false;
    const size_t rlen = std::strlen(route);
    if (path.size() < rlen || path.compare(0, rlen, route) != 0) return false;
    if (path.size() == rlen) return true;
    return path[rlen] == '?';
}

inline std::string make_anthropic_message_id() {
    static std::atomic<uint64_t> s_seq{1};
    const uint64_t seq = s_seq.fetch_add(1, std::memory_order_relaxed);
    const long long ts = (long long)std::time(nullptr);
    return "msg_orochi_" + std::to_string(ts) + "_" + std::to_string(seq);
}

inline std::string make_anthropic_tool_use_id(const std::string& msg_id, int call_idx) {
    return "toolu_" + msg_id + "_" + std::to_string(call_idx);
}

inline std::string anthropic_error_json(const std::string& error_type, const std::string& message) {
    return "{\"type\":\"error\",\"error\":{\"type\":\"" + json_escape(error_type) +
           "\",\"message\":\"" + json_escape(message) + "\"}}";
}

inline std::string build_anthropic_count_tokens_json(int input_tokens) {
    return "{\"input_tokens\":" + std::to_string(std::max(0, input_tokens)) + "}";
}

// ---- Parsed Anthropic /v1/messages Request ----

struct AnthropicRequest {
    std::string model;
    std::string system_text;
    std::vector<std::pair<std::string, std::string>> messages;
    std::vector<OpenAIToolDef> tools;
    std::string tool_choice_type; // "", "auto", "any", "tool", "none"
    std::string tool_choice_name;
    int max_tokens = 4096;
    bool has_temperature = false;
    double temperature = 0.0;
    bool has_top_p = false;
    double top_p = 0.95;
    std::vector<std::string> stop_sequences;
    bool stream = false;
    bool thinking_enabled = false;
    int thinking_budget_tokens = 0;
};

namespace anthropic_detail {

inline bool is_all_ws(std::string_view sv) {
    for (char c : sv) {
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') return false;
    }
    return true;
}

inline bool is_valid_json_object_str(const std::string& raw) {
    size_t s = chat_json::skip_ws(raw, 0);
    if (s >= raw.size() || raw[s] != '{') return false;
    size_t e = chat_json::skip_value(raw, s);
    if (e == std::string::npos) return false;
    return chat_json::skip_ws(raw, e) == raw.size();
}

inline bool is_valid_json_value_str(const std::string& raw) {
    size_t s = chat_json::skip_ws(raw, 0);
    if (s >= raw.size()) return false;
    char c = raw[s];
    if (c == '{' || c == '[' || c == '"') {
        size_t e = chat_json::skip_value(raw, s);
        return e != std::string::npos && chat_json::skip_ws(raw, e) == raw.size();
    }
    if (raw.compare(s, 4, "true") == 0) return chat_json::skip_ws(raw, s + 4) == raw.size();
    if (raw.compare(s, 5, "false") == 0) return chat_json::skip_ws(raw, s + 5) == raw.size();
    if (raw.compare(s, 4, "null") == 0) return chat_json::skip_ws(raw, s + 4) == raw.size();
    if (c == '-' || (c >= '0' && c <= '9')) {
        const char* p = raw.c_str() + s;
        char* end = nullptr;
        double v = std::strtod(p, &end);
        if (!end || end == p || !std::isfinite(v)) return false;
        size_t consumed = (size_t)(end - raw.c_str());
        return chat_json::skip_ws(raw, consumed) == raw.size();
    }
    return false;
}

inline std::string extract_text_from_blocks(const std::string& body, size_t val_pos) {
    const size_t n = body.size();
    if (val_pos >= n) return "";
    if (body[val_pos] == '"') {
        std::string out;
        size_t q = val_pos;
        BpeTokenizer::parse_json_str(body, q, out);
        return out;
    }
    if (body[val_pos] != '[') return "";
    std::string acc;
    size_t i = val_pos + 1;
    while (i < n) {
        i = chat_json::skip_ws(body, i);
        if (i >= n || body[i] == ']') break;
        if (body[i] == '{') {
            size_t obj_end = chat_json::skip_value(body, i);
            if (obj_end == std::string::npos) break;
            std::string btype;
            size_t tp = chat_json::find_key_in_object(body, i, "type");
            if (tp != std::string::npos && tp < n && body[tp] == '"') {
                size_t q = tp;
                BpeTokenizer::parse_json_str(body, q, btype);
            }
            if (btype.empty() || btype == "text") {
                size_t xp = chat_json::find_key_in_object(body, i, "text");
                if (xp != std::string::npos && xp < n && body[xp] == '"') {
                    std::string piece;
                    size_t q = xp;
                    if (BpeTokenizer::parse_json_str(body, q, piece) && !piece.empty()) {
                        if (!acc.empty()) acc += "\n";
                        acc += piece;
                    }
                }
            } else if (btype == "image") {
                if (!acc.empty()) acc += "\n";
                acc += "[image attachment]";
            } else if (btype == "document") {
                if (!acc.empty()) acc += "\n";
                acc += "[document attachment]";
            }
            i = obj_end;
        } else if (body[i] == '"') {
            std::string piece;
            size_t q = i;
            if (!BpeTokenizer::parse_json_str(body, q, piece)) break;
            if (!piece.empty()) {
                if (!acc.empty()) acc += "\n";
                acc += piece;
            }
            i = q;
        } else {
            i = chat_json::skip_value(body, i);
            if (i == std::string::npos) break;
        }
        i = chat_json::skip_ws(body, i);
        if (i < n && body[i] == ',') ++i;
    }
    return acc;
}

inline std::string serialize_anthropic_message_blocks(const std::string& body, size_t arr_open) {
    const size_t n = body.size();
    if (arr_open >= n || body[arr_open] != '[') return "";
    std::string acc;
    auto append_part = [&](const std::string& part) {
        if (part.empty()) return;
        if (!acc.empty()) acc += "\n";
        acc += part;
    };
    size_t i = arr_open + 1;
    while (i < n) {
        i = chat_json::skip_ws(body, i);
        if (i >= n || body[i] == ']') break;
        if (body[i] == '{') {
            size_t obj_end = chat_json::skip_value(body, i);
            if (obj_end == std::string::npos) break;

            std::string btype;
            size_t tp = chat_json::find_key_in_object(body, i, "type");
            if (tp != std::string::npos && tp < n && body[tp] == '"') {
                size_t q = tp;
                BpeTokenizer::parse_json_str(body, q, btype);
            }

            if (btype == "text" || btype.empty()) {
                size_t xp = chat_json::find_key_in_object(body, i, "text");
                if (xp != std::string::npos && xp < n && body[xp] == '"') {
                    std::string piece;
                    size_t q = xp;
                    if (BpeTokenizer::parse_json_str(body, q, piece)) {
                        append_part(piece);
                    }
                }
            } else if (btype == "thinking" || btype == "redacted_thinking") {
                // Intentionally omit historical thinking blocks from prompt history
                // (standard Anthropic multi-turn practice; keeps chat templates & KV prefixes clean).
            } else if (btype == "tool_use") {
                std::string tname;
                size_t np = chat_json::find_key_in_object(body, i, "name");
                if (np != std::string::npos && np < n && body[np] == '"') {
                    size_t q = np;
                    BpeTokenizer::parse_json_str(body, q, tname);
                }
                std::string input_raw = "{}";
                size_t ip = chat_json::find_key_in_object(body, i, "input");
                if (ip != std::string::npos && ip < n) {
                    size_t ie = chat_json::skip_value(body, ip);
                    if (ie != std::string::npos && ie > ip) {
                        std::string cand = trim_ws(body.substr(ip, ie - ip));
                        if (is_valid_json_object_str(cand)) input_raw = std::move(cand);
                    }
                }
                if (!tname.empty()) {
                    append_part("<tool_call>\n{\"name\":\"" + json_escape(tname) +
                                "\",\"arguments\":" + input_raw + "}\n</tool_call>");
                }
            } else if (btype == "tool_result") {
                std::string tuid;
                size_t idp = chat_json::find_key_in_object(body, i, "tool_use_id");
                if (idp != std::string::npos && idp < n && body[idp] == '"') {
                    size_t q = idp;
                    BpeTokenizer::parse_json_str(body, q, tuid);
                }
                bool is_err = false;
                size_t ep = chat_json::find_key_in_object(body, i, "is_error");
                if (ep != std::string::npos && ep + 4 <= n && body.compare(ep, 4, "true") == 0) {
                    is_err = true;
                }
                std::string res_txt;
                size_t cp = chat_json::find_key_in_object(body, i, "content");
                if (cp != std::string::npos && cp < n) {
                    res_txt = extract_text_from_blocks(body, cp);
                }
                std::string hdr = "<tool_response";
                if (!tuid.empty()) hdr += " tool_use_id=\"" + tuid + "\"";
                if (is_err) hdr += " is_error=\"true\"";
                hdr += ">\n";
                append_part(hdr + res_txt + "\n</tool_response>");
            } else if (btype == "image") {
                append_part("[image attachment]");
            } else if (btype == "document") {
                append_part("[document attachment]");
            }

            i = obj_end;
        } else if (body[i] == '"') {
            std::string piece;
            size_t q = i;
            if (!BpeTokenizer::parse_json_str(body, q, piece)) break;
            append_part(piece);
            i = q;
        } else {
            i = chat_json::skip_value(body, i);
            if (i == std::string::npos) break;
        }
        i = chat_json::skip_ws(body, i);
        if (i < n && body[i] == ',') ++i;
    }
    return acc;
}

inline bool parse_int_in_object(const std::string& body, size_t obj_open, const char* key, int& out) {
    size_t vp = chat_json::find_key_in_object(body, obj_open, key);
    if (vp == std::string::npos || vp >= body.size()) return false;
    char c = body[vp];
    if (c != '-' && (c < '0' || c > '9')) return false;
    const char* start = body.c_str() + vp;
    char* end = nullptr;
    long long v = std::strtoll(start, &end, 10);
    if (!end || end == start) return false;
    if (*end != '\0' && !chat_json::is_delim(*end)) return false;
    if (v > 2147483647LL) v = 2147483647LL;
    if (v < -2147483648LL) v = -2147483648LL;
    out = (int)v;
    return true;
}

} // namespace anthropic_detail

inline bool parse_anthropic_request(const std::string& body,
                                    AnthropicRequest& out,
                                    std::string& err_out,
                                    bool require_messages = true) {
    out = AnthropicRequest{};
    err_out.clear();

    const size_t n = body.size();
    size_t root = chat_json::skip_ws(body, 0);
    if (root >= n || body[root] != '{') {
        err_out = "Request body must be a valid JSON object";
        return false;
    }

    chat_json::try_top_level_string(body, "model", out.model);

    int mt = 0;
    if (chat_json::try_top_level_int(body, "max_tokens", mt)) {
        if (mt <= 0) {
            err_out = "max_tokens must be a positive integer";
            return false;
        }
        out.max_tokens = mt;
    } else {
        out.max_tokens = 4096;
    }

    double dv = 0.0;
    if (chat_json::try_top_level_double(body, "temperature", dv)) {
        out.has_temperature = true;
        out.temperature = std::clamp(dv, 0.0, 2.0);
    }
    if (chat_json::try_top_level_double(body, "top_p", dv)) {
        out.has_top_p = true;
        out.top_p = std::clamp(dv, 0.01, 1.0);
    }

    chat_json::try_top_level_bool(body, "stream", out.stream);

    // stop_sequences: ["...", "..."]
    size_t stop_pos = chat_json::find_key_in_object(body, root, "stop_sequences");
    if (stop_pos != std::string::npos && stop_pos < n && body[stop_pos] == '[') {
        size_t i = stop_pos + 1;
        while (i < n) {
            i = chat_json::skip_ws(body, i);
            if (i >= n || body[i] == ']') break;
            if (body[i] == '"') {
                std::string s;
                size_t q = i;
                if (!BpeTokenizer::parse_json_str(body, q, s)) break;
                if (!s.empty()) out.stop_sequences.push_back(std::move(s));
                i = q;
            } else {
                i = chat_json::skip_value(body, i);
                if (i == std::string::npos) break;
            }
            i = chat_json::skip_ws(body, i);
            if (i < n && body[i] == ',') ++i;
        }
    }

    // thinking: { "type": "enabled"|"adaptive"|"disabled", "budget_tokens": ... } or bool
    size_t think_pos = chat_json::find_key_in_object(body, root, "thinking");
    if (think_pos != std::string::npos && think_pos < n) {
        if (body[think_pos] == '{') {
            std::string ttype;
            size_t ttp = chat_json::find_key_in_object(body, think_pos, "type");
            if (ttp != std::string::npos && ttp < n && body[ttp] == '"') {
                size_t q = ttp;
                BpeTokenizer::parse_json_str(body, q, ttype);
            }
            if (ttype == "enabled" || ttype == "adaptive") {
                out.thinking_enabled = true;
                int bt = 0;
                if (anthropic_detail::parse_int_in_object(body, think_pos, "budget_tokens", bt) && bt > 0) {
                    out.thinking_budget_tokens = bt;
                }
            } else if (ttype == "disabled") {
                out.thinking_enabled = false;
            }
        } else {
            bool bv = false;
            if (chat_json::try_top_level_bool(body, "thinking", bv)) {
                out.thinking_enabled = bv;
            }
        }
    } else {
        bool bv = false;
        if (chat_json::try_top_level_bool(body, "enable_thinking", bv) ||
            chat_json::try_top_level_bool(body, "think", bv)) {
            out.thinking_enabled = bv;
        }
    }

    // system: string OR [{"type":"text","text":"..."}]
    size_t sys_pos = chat_json::find_key_in_object(body, root, "system");
    if (sys_pos != std::string::npos && sys_pos < n) {
        if (body[sys_pos] == '"') {
            size_t q = sys_pos;
            BpeTokenizer::parse_json_str(body, q, out.system_text);
        } else if (body[sys_pos] == '[') {
            out.system_text = anthropic_detail::extract_text_from_blocks(body, sys_pos);
        }
    }

    // tools: [{name, description, input_schema}] (parse_openai_tools handles BOTH input_schema and parameters!)
    out.tools = parse_openai_tools(body);

    // tool_choice: {"type": "auto"|"any"|"none"|"tool", "name": "..."} or string
    size_t tc_pos = chat_json::find_key_in_object(body, root, "tool_choice");
    if (tc_pos != std::string::npos && tc_pos < n) {
        if (body[tc_pos] == '{') {
            size_t tp = chat_json::find_key_in_object(body, tc_pos, "type");
            if (tp != std::string::npos && tp < n && body[tp] == '"') {
                size_t q = tp;
                BpeTokenizer::parse_json_str(body, q, out.tool_choice_type);
            }
            size_t np = chat_json::find_key_in_object(body, tc_pos, "name");
            if (np != std::string::npos && np < n && body[np] == '"') {
                size_t q = np;
                BpeTokenizer::parse_json_str(body, q, out.tool_choice_name);
            }
        } else if (body[tc_pos] == '"') {
            size_t q = tc_pos;
            BpeTokenizer::parse_json_str(body, q, out.tool_choice_type);
        }
    }

    // messages: [{role, content: string | [blocks...]}]
    size_t msg_pos = chat_json::find_key_in_object(body, root, "messages");
    if (msg_pos == std::string::npos || msg_pos >= n || body[msg_pos] != '[') {
        if (require_messages) {
            err_out = "messages: Field required (array)";
            return false;
        }
        return true;
    }

    size_t i = msg_pos + 1;
    while (i < n) {
        i = chat_json::skip_ws(body, i);
        if (i >= n || body[i] == ']') break;
        if (body[i] != '{') {
            i = chat_json::skip_value(body, i);
            if (i == std::string::npos) break;
            i = chat_json::skip_ws(body, i);
            if (i < n && body[i] == ',') ++i;
            continue;
        }
        size_t obj_end = chat_json::skip_value(body, i);
        if (obj_end == std::string::npos) break;

        std::string role;
        size_t rp = chat_json::find_key_in_object(body, i, "role");
        if (rp != std::string::npos && rp < n && body[rp] == '"') {
            size_t q = rp;
            BpeTokenizer::parse_json_str(body, q, role);
        }
        std::string content;
        size_t cp = chat_json::find_key_in_object(body, i, "content");
        if (cp != std::string::npos && cp < n) {
            if (body[cp] == '"') {
                size_t q = cp;
                BpeTokenizer::parse_json_str(body, q, content);
            } else if (body[cp] == '[') {
                content = anthropic_detail::serialize_anthropic_message_blocks(body, cp);
            }
        }
        if (!role.empty()) {
            out.messages.push_back({std::move(role), std::move(content)});
        }
        i = chat_json::skip_ws(body, obj_end);
        if (i < n && body[i] == ',') ++i;
    }

    if (require_messages && out.messages.empty()) {
        err_out = "messages: must contain at least one message";
        return false;
    }
    return true;
}

// ---- Tool Prompt Formatting (Single-System-Message Safe for All Chat Templates) ----

inline std::string format_anthropic_tools_section(const std::vector<OpenAIToolDef>& tools,
                                                  const std::string& tool_choice_type,
                                                  const std::string& tool_choice_name,
                                                  bool is_harmony = false) {
    if (tools.empty() || tool_choice_type == "none") return "";
    std::string out = format_tools_section(tools, is_harmony);
    out += "\n\n# Tool Calling Format\n"
           "To call a tool, emit a <tool_call> block containing a single valid JSON object with \"name\" and \"arguments\":\n"
           "<tool_call>\n"
           "{\"name\": \"tool_name\", \"arguments\": {\"param\": \"value\"}}\n"
           "</tool_call>\n"
           "You may emit multiple <tool_call> blocks in one turn if needed. Never fabricate tool outputs.";
    if (tool_choice_type == "any") {
        out += "\nYou MUST invoke at least one of the available tools in your response.";
    } else if (tool_choice_type == "tool" && !tool_choice_name.empty()) {
        out += "\nYou MUST invoke the tool named \"" + sanitize_control_tokens(tool_choice_name) + "\" in your response.";
    }
    return out;
}

inline std::vector<std::pair<std::string, std::string>>
build_anthropic_chat_messages(const AnthropicRequest& req, bool is_harmony = false) {
    std::vector<std::pair<std::string, std::string>> out;
    out.reserve(req.messages.size() + 1);

    std::string sys = req.system_text;
    std::string tools_sec = format_anthropic_tools_section(
        req.tools, req.tool_choice_type, req.tool_choice_name, is_harmony);
    if (!tools_sec.empty()) {
        if (!sys.empty()) sys += "\n\n";
        sys += tools_sec;
    }
    if (!sys.empty()) {
        out.push_back({"system", std::move(sys)});
    }
    for (const auto& m : req.messages) {
        out.push_back(m);
    }
    return out;
}

// ---- Tool Call Extraction & Content Block Parsing ----

struct AnthropicToolCall {
    std::string name;
    std::string input_json = "{}"; // Guaranteed valid JSON object string "{...}"
};

inline bool parse_anthropic_tool_call_payload(const std::string& raw_payload, AnthropicToolCall& out) {
    out = AnthropicToolCall{};
    std::string s = trim_ws(raw_payload);
    if (s.empty()) return false;

    // Strip optional ```json ... ``` wrapper inside <tool_call>
    if (s.rfind("```", 0) == 0) {
        size_t nl = s.find('\n');
        if (nl != std::string::npos) {
            s = s.substr(nl + 1);
            size_t close_f = s.rfind("```");
            if (close_f != std::string::npos) s = s.substr(0, close_f);
            s = trim_ws(s);
        }
    }

    // Format A: Qwen3.5 XML style: <function=Name><parameter=k>v</parameter></function>
    if (s.rfind("<function=", 0) == 0) {
        size_t gt = s.find('>');
        if (gt == std::string::npos || gt <= 10) return false;
        out.name = trim_ws(s.substr(10, gt - 10));
        if (out.name.empty()) return false;

        std::string obj = "{";
        bool first = true;
        size_t pos = gt + 1;
        while (true) {
            size_t p_start = s.find("<parameter=", pos);
            if (p_start == std::string::npos) break;
            size_t p_gt = s.find('>', p_start + 11);
            if (p_gt == std::string::npos) break;
            std::string pname = trim_ws(s.substr(p_start + 11, p_gt - (p_start + 11)));
            size_t p_end = s.find("</parameter>", p_gt + 1);
            if (p_end == std::string::npos) break;
            std::string pval = s.substr(p_gt + 1, p_end - (p_gt + 1));
            // Strip a single leading/trailing newline added by pretty-printed XML
            if (!pval.empty() && pval.front() == '\n') pval.erase(0, 1);
            if (!pval.empty() && pval.back() == '\n') pval.pop_back();
            if (!pname.empty()) {
                if (!first) obj.push_back(',');
                first = false;
                obj += "\"" + json_escape(pname) + "\":";
                std::string trimmed = trim_ws(pval);
                if (!trimmed.empty() && (trimmed[0] == '{' || trimmed[0] == '[') &&
                    anthropic_detail::is_valid_json_value_str(trimmed)) {
                    obj += trimmed;
                } else if (trimmed == "true" || trimmed == "false" || trimmed == "null") {
                    obj += trimmed;
                } else {
                    obj += "\"" + json_escape(pval) + "\"";
                }
            }
            pos = p_end + 12;
        }
        obj.push_back('}');
        out.input_json = std::move(obj);
        return true;
    }

    // Format B: Standard JSON object {"name": "...", "arguments": {...}} or {"name": "...", "input": {...}}
    // Also supports {"function": {"name": "...", "arguments": {...}}}
    size_t obj_open = s.find('{');
    if (obj_open == std::string::npos) return false;
    size_t obj_end = chat_json::skip_value(s, obj_open);
    if (obj_end == std::string::npos) return false;

    size_t fn_pos = chat_json::find_key_in_object(s, obj_open, "function");
    size_t src_obj = (fn_pos != std::string::npos && fn_pos < s.size() && s[fn_pos] == '{') ? fn_pos : obj_open;

    size_t np = chat_json::find_key_in_object(s, src_obj, "name");
    if (np == std::string::npos || np >= s.size() || s[np] != '"') return false;
    {
        size_t q = np;
        if (!BpeTokenizer::parse_json_str(s, q, out.name) || out.name.empty()) return false;
    }

    size_t ap = chat_json::find_key_in_object(s, src_obj, "arguments");
    if (ap == std::string::npos) ap = chat_json::find_key_in_object(s, src_obj, "input");
    if (ap == std::string::npos) ap = chat_json::find_key_in_object(s, src_obj, "parameters");

    out.input_json = "{}";
    if (ap != std::string::npos && ap < s.size()) {
        if (s[ap] == '{') {
            size_t ae = chat_json::skip_value(s, ap);
            if (ae != std::string::npos && ae > ap) {
                std::string cand = trim_ws(s.substr(ap, ae - ap));
                if (anthropic_detail::is_valid_json_object_str(cand)) {
                    out.input_json = std::move(cand);
                }
            }
        } else if (s[ap] == '"') {
            std::string unesc;
            size_t q = ap;
            if (BpeTokenizer::parse_json_str(s, q, unesc)) {
                std::string cand = trim_ws(unesc);
                if (anthropic_detail::is_valid_json_object_str(cand)) {
                    out.input_json = std::move(cand);
                }
            }
        }
    }
    return true;
}

// ---- Stop Sequence Sliding Holdback Matcher ----

class AnthropicStopMatcher {
public:
    explicit AnthropicStopMatcher(std::vector<std::string> stop_seqs = {})
        : stop_seqs_(std::move(stop_seqs)) {
        for (const auto& s : stop_seqs_) {
            if (s.size() > max_len_) max_len_ = s.size();
        }
    }

    bool stopped() const { return stopped_; }
    const std::string& matched_sequence() const { return matched_seq_; }

    // Returns false as soon as a stop sequence matches (safe_out holds text strictly before match).
    bool push(const std::string& piece, std::string& safe_out) {
        safe_out.clear();
        if (stopped_) return false;
        if (stop_seqs_.empty()) {
            safe_out = piece;
            return true;
        }
        buf_ += piece;
        size_t best_pos = std::string::npos;
        size_t best_idx = 0;
        for (size_t i = 0; i < stop_seqs_.size(); ++i) {
            if (stop_seqs_[i].empty()) continue;
            size_t p = buf_.find(stop_seqs_[i]);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
                best_idx = i;
            }
        }
        if (best_pos != std::string::npos) {
            safe_out = buf_.substr(0, best_pos);
            buf_.clear();
            stopped_ = true;
            matched_seq_ = stop_seqs_[best_idx];
            return false;
        }
        if (max_len_ > 1 && buf_.size() >= max_len_) {
            size_t emit_len = buf_.size() - (max_len_ - 1);
            safe_out = buf_.substr(0, emit_len);
            buf_.erase(0, emit_len);
        } else if (max_len_ <= 1) {
            safe_out.swap(buf_);
        }
        return true;
    }

    void flush(std::string& safe_out) {
        safe_out.clear();
        if (!stopped_ && !buf_.empty()) {
            safe_out.swap(buf_);
        }
    }

private:
    std::vector<std::string> stop_seqs_;
    size_t max_len_ = 0;
    std::string buf_;
    bool stopped_ = false;
    std::string matched_seq_;
};

// ---- Streaming <tool_call>...</tool_call> Parser ----
// Splits arbitrary chunked content streams into ordered plain text chunks and parsed AnthropicToolCall structs
// without ever leaking partial "<tool_call>" opening tags into text_delta!

class ToolCallStreamParser {
public:
    using TextCb = std::function<bool(const std::string&)>;
    using ToolCb = std::function<bool(const AnthropicToolCall&)>;

    explicit ToolCallStreamParser(bool enabled) : enabled_(enabled) {}

    bool push(const std::string& piece, const TextCb& on_text, const ToolCb& on_tool) {
        if (piece.empty()) return true;
        if (!enabled_) return on_text(piece);
        buf_ += piece;
        return drain(false, on_text, on_tool);
    }

    bool flush(const TextCb& on_text, const ToolCb& on_tool) {
        if (!enabled_) return true;
        return drain(true, on_text, on_tool);
    }

private:
    struct TagPair {
        const char* open;
        const char* close;
    };
    static constexpr TagPair kPairs[] = {
        {"<tool_call>", "</tool_call>"},
        {"<function_call>", "</function_call>"},
        {"<\xef\xbd\x9c" "tool" "\xe2\x96\x81" "call" "\xe2\x96\x81" "begin" "\xef\xbd\x9c>",
         "<\xef\xbd\x9c" "tool" "\xe2\x96\x81" "call" "\xe2\x96\x81" "end" "\xef\xbd\x9c>"},
    };

    bool enabled_ = false;
    bool in_call_ = false;
    int active_pair_ = -1;
    std::string buf_;
    std::string call_buf_;

    static bool is_strict_prefix(std::string_view s, const char* target) {
        size_t tlen = std::strlen(target);
        return s.size() < tlen && std::memcmp(s.data(), target, s.size()) == 0;
    }

    bool drain(bool eof, const TextCb& on_text, const ToolCb& on_tool) {
        while (!buf_.empty()) {
            if (in_call_) {
                const char* close_tag = kPairs[active_pair_].close;
                const size_t clen = std::strlen(close_tag);
                size_t cp = buf_.find(close_tag);
                if (cp != std::string::npos) {
                    call_buf_.append(buf_, 0, cp);
                    buf_.erase(0, cp + clen);
                    in_call_ = false;
                    const char* open_tag = kPairs[active_pair_].open;
                    active_pair_ = -1;

                    AnthropicToolCall tc;
                    if (parse_anthropic_tool_call_payload(call_buf_, tc)) {
                        call_buf_.clear();
                        if (!on_tool(tc)) return false;
                    } else {
                        std::string raw = std::string(open_tag) + call_buf_ + close_tag;
                        call_buf_.clear();
                        if (!on_text(raw)) return false;
                    }
                    continue;
                }
                if (eof) {
                    call_buf_ += buf_;
                    buf_.clear();
                    const char* open_tag = kPairs[active_pair_].open;
                    in_call_ = false;
                    active_pair_ = -1;

                    AnthropicToolCall tc;
                    if (parse_anthropic_tool_call_payload(call_buf_, tc)) {
                        call_buf_.clear();
                        if (!on_tool(tc)) return false;
                    } else {
                        std::string raw = std::string(open_tag) + call_buf_;
                        call_buf_.clear();
                        if (!on_text(raw)) return false;
                    }
                    break;
                }
                // Keep trailing clen - 1 bytes in buf_ in case close_tag spans chunks
                if (buf_.size() > clen) {
                    size_t take = buf_.size() - (clen - 1);
                    call_buf_.append(buf_, 0, take);
                    buf_.erase(0, take);
                }
                break;
            }

            size_t lt = buf_.find('<');
            if (lt == std::string::npos) {
                std::string tmp;
                tmp.swap(buf_);
                if (!on_text(tmp)) return false;
                break;
            }
            if (lt > 0) {
                std::string pre = buf_.substr(0, lt);
                buf_.erase(0, lt);
                if (!on_text(pre)) return false;
                continue;
            }

            // buf_[0] == '<'
            bool matched = false;
            bool need_more = false;
            for (size_t pi = 0; pi < sizeof(kPairs) / sizeof(kPairs[0]); ++pi) {
                const size_t olen = std::strlen(kPairs[pi].open);
                if (buf_.size() >= olen && buf_.compare(0, olen, kPairs[pi].open) == 0) {
                    buf_.erase(0, olen);
                    in_call_ = true;
                    active_pair_ = (int)pi;
                    call_buf_.clear();
                    matched = true;
                    break;
                }
                if (is_strict_prefix(buf_, kPairs[pi].open)) {
                    need_more = true;
                }
            }
            if (matched) continue;
            if (need_more && !eof) break;

            // Literal '<' not starting a tool call tag
            std::string one(1, buf_[0]);
            buf_.erase(0, 1);
            if (!on_text(one)) return false;
        }
        return true;
    }
};

// ---- Stateful Anthropic SSE Stream Emitter ----
// Emits exact Anthropic SSE event sequence:
//   message_start -> (ping)* ->
//   [content_block_start(thinking) -> content_block_delta(thinking_delta)* -> content_block_stop] ->
//   [content_block_start(text) -> content_block_delta(text_delta)* -> content_block_stop] ->
//   [content_block_start(tool_use) -> content_block_delta(input_json_delta) -> content_block_stop]* ->
//   message_delta -> message_stop

class AnthropicStreamEmitter {
public:
    using SendFn = std::function<bool(const std::string&)>;

    AnthropicStreamEmitter(std::string msg_id,
                           std::string model_name,
                           int input_tokens,
                           bool start_in_reasoning,
                           bool is_harmony,
                           bool has_tools,
                           std::vector<std::string> stop_sequences,
                           SendFn send_fn)
        : msg_id_(std::move(msg_id)),
          model_esc_(json_escape(model_name)),
          input_tokens_(std::max(0, input_tokens)),
          has_tools_(has_tools),
          stop_matcher_(std::move(stop_sequences)),
          splitter_(start_in_reasoning, is_harmony),
          tool_parser_(has_tools),
          send_fn_(std::move(send_fn)) {}

    bool io_failed() const { return io_failed_; }
    bool stopped_by_sequence() const { return stop_matcher_.stopped(); }
    bool emitted_tool_use() const { return emitted_tool_use_; }

    bool start() {
        if (started_) return !io_failed_;
        started_ = true;
        std::string ev =
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            json_escape(msg_id_) +
            "\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"" +
            model_esc_ +
            "\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
            std::to_string(input_tokens_) + ",\"output_tokens\":0}}}\n\n";
        return emit_raw(ev);
    }

    bool emit_ping() {
        if (io_failed_ || finished_) return false;
        return emit_raw("event: ping\ndata: {\"type\":\"ping\"}\n\n");
    }

    // Returns false if client disconnected OR a stop_sequence matched (stop decoding cleanly!).
    bool push(const std::string& piece) {
        if (io_failed_ || finished_ || stop_matcher_.stopped()) return false;
        if (!started_ && !start()) return false;
        std::string safe;
        bool keep_going = stop_matcher_.push(piece, safe);
        if (!safe.empty()) {
            std::string out_r, out_c;
            splitter_.push(safe, out_r, out_c);
            if (!handle_split(out_r, out_c)) return false;
        }
        return keep_going && !io_failed_;
    }

    bool finish(bool hit_eos, int output_tokens) {
        if (finished_) return !io_failed_;
        finished_ = true;
        if (io_failed_) return false;
        if (!started_ && !start()) return false;

        std::string tail_safe;
        stop_matcher_.flush(tail_safe);
        if (!tail_safe.empty()) {
            std::string out_r, out_c;
            splitter_.push(tail_safe, out_r, out_c);
            if (!handle_split(out_r, out_c)) return false;
        }
        {
            std::string out_r, out_c;
            splitter_.flush(out_r, out_c);
            if (!handle_split(out_r, out_c)) return false;
        }
        if (!tool_parser_.flush(
                [this](const std::string& t) { return emit_text_piece(t); },
                [this](const AnthropicToolCall& tc) { return emit_tool_call(tc); })) {
            return false;
        }

        // If we buffered whitespace and never emitted ANY block (not even tool_use/thinking), emit it as text.
        if (!pending_ws_.empty() && !emitted_tool_use_ && next_index_ == 0) {
            std::string ws;
            ws.swap(pending_ws_);
            if (!open_text_block() || !emit_text_delta(ws)) return false;
        } else {
            pending_ws_.clear();
        }

        if (!close_active_block()) return false;

        // Guarantee at least one content block for completely empty generations
        if (next_index_ == 0) {
            if (!open_text_block() || !close_active_block()) return false;
        }

        const char* stop_reason = "max_tokens";
        std::string stop_seq_json = "null";
        if (emitted_tool_use_) {
            stop_reason = "tool_use";
        } else if (stop_matcher_.stopped()) {
            stop_reason = "stop_sequence";
            stop_seq_json = "\"" + json_escape(stop_matcher_.matched_sequence()) + "\"";
        } else if (hit_eos) {
            stop_reason = "end_turn";
        }

        std::string fin =
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" +
            std::string(stop_reason) + "\",\"stop_sequence\":" + stop_seq_json +
            "},\"usage\":{\"output_tokens\":" + std::to_string(std::max(0, output_tokens)) + "}}\n\n"
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        return emit_raw(fin);
    }

private:
    enum class ActiveBlock { None, Thinking, Text };

    std::string msg_id_;
    std::string model_esc_;
    int input_tokens_ = 0;
    bool has_tools_ = false;
    AnthropicStopMatcher stop_matcher_;
    StreamChannelSplitter splitter_;
    ToolCallStreamParser tool_parser_;
    SendFn send_fn_;

    ActiveBlock active_block_ = ActiveBlock::None;
    int active_index_ = -1;
    int next_index_ = 0;
    int tool_call_count_ = 0;
    bool emitted_tool_use_ = false;
    bool io_failed_ = false;
    bool started_ = false;
    bool finished_ = false;
    std::string pending_ws_;

    bool emit_raw(const std::string& frame) {
        if (io_failed_) return false;
        if (!send_fn_ || !send_fn_(frame)) {
            io_failed_ = true;
            return false;
        }
        return true;
    }

    bool close_active_block() {
        if (active_block_ == ActiveBlock::None) return true;
        int idx = active_index_;
        active_block_ = ActiveBlock::None;
        active_index_ = -1;
        return emit_raw("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" +
                        std::to_string(idx) + "}\n\n");
    }

    bool open_thinking_block() {
        if (active_block_ == ActiveBlock::Thinking) return true;
        if (!close_active_block()) return false;
        active_block_ = ActiveBlock::Thinking;
        active_index_ = next_index_++;
        return emit_raw("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" +
                        std::to_string(active_index_) +
                        ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n");
    }

    bool open_text_block() {
        if (active_block_ == ActiveBlock::Text) return true;
        if (!close_active_block()) return false;
        active_block_ = ActiveBlock::Text;
        active_index_ = next_index_++;
        return emit_raw("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" +
                        std::to_string(active_index_) +
                        ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n");
    }

    bool emit_thinking_delta(const std::string& txt) {
        if (txt.empty()) return true;
        return emit_raw("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" +
                        std::to_string(active_index_) +
                        ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" +
                        json_escape(txt) + "\"}}\n\n");
    }

    bool emit_text_delta(const std::string& txt) {
        if (txt.empty()) return true;
        return emit_raw("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" +
                        std::to_string(active_index_) +
                        ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" +
                        json_escape(txt) + "\"}}\n\n");
    }

    bool emit_text_piece(const std::string& txt) {
        if (txt.empty()) return true;
        // When tools are enabled and no text block is open yet, hold whitespace-only spans
        // so we don't emit empty whitespace text blocks right before/between <tool_call> blocks.
        if (has_tools_ && active_block_ != ActiveBlock::Text && anthropic_detail::is_all_ws(txt)) {
            pending_ws_ += txt;
            return true;
        }
        if (!open_text_block()) return false;
        if (!pending_ws_.empty()) {
            std::string merged;
            merged.swap(pending_ws_);
            merged += txt;
            return emit_text_delta(merged);
        }
        return emit_text_delta(txt);
    }

    bool emit_tool_call(const AnthropicToolCall& tc) {
        pending_ws_.clear();
        if (!close_active_block()) return false;
        int idx = next_index_++;
        std::string tid = make_anthropic_tool_use_id(msg_id_, tool_call_count_++);
        emitted_tool_use_ = true;

        std::string ev_start =
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" +
            std::to_string(idx) +
            ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"" + json_escape(tid) +
            "\",\"name\":\"" + json_escape(tc.name) + "\",\"input\":{}}}\n\n";
        if (!emit_raw(ev_start)) return false;

        std::string ev_delta =
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" +
            std::to_string(idx) +
            ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"" +
            json_escape(tc.input_json) + "\"}}\n\n";
        if (!emit_raw(ev_delta)) return false;

        std::string ev_stop =
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" +
            std::to_string(idx) + "}\n\n";
        return emit_raw(ev_stop);
    }

    bool handle_split(const std::string& out_r, const std::string& out_c) {
        if (!out_r.empty()) {
            if (!open_thinking_block()) return false;
            if (!emit_thinking_delta(out_r)) return false;
        }
        if (!out_c.empty()) {
            if (active_block_ == ActiveBlock::Thinking) {
                if (!close_active_block()) return false;
            }
            if (!tool_parser_.push(
                    out_c,
                    [this](const std::string& t) { return emit_text_piece(t); },
                    [this](const AnthropicToolCall& tc) { return emit_tool_call(tc); })) {
                return false;
            }
        }
        return true;
    }
};

// ---- Non-Streaming Anthropic Message JSON Builder ----

inline std::string build_anthropic_message_json(const std::string& msg_id,
                                                const std::string& model_name,
                                                const std::string& raw_output,
                                                bool start_in_reasoning,
                                                bool is_harmony,
                                                bool has_tools,
                                                const std::vector<std::string>& stop_sequences,
                                                bool hit_eos,
                                                int input_tokens,
                                                int output_tokens) {
    AnthropicStopMatcher matcher(stop_sequences);
    std::string truncated, tail;
    matcher.push(raw_output, truncated);
    matcher.flush(tail);
    truncated += tail;

    std::string thinking_out, content_out;
    split_reasoning_and_content(truncated, start_in_reasoning, is_harmony, thinking_out, content_out);

    struct BlockOut {
        int kind; // 0=thinking, 1=text, 2=tool_use
        std::string text;
        AnthropicToolCall tool;
    };
    std::vector<BlockOut> blocks;
    if (!thinking_out.empty()) {
        blocks.push_back({0, thinking_out, {}});
    }

    bool emitted_tool_use = false;
    if (has_tools) {
        ToolCallStreamParser tp(true);
        std::string cur_text;
        auto flush_text = [&]() {
            if (!cur_text.empty() && !anthropic_detail::is_all_ws(cur_text)) {
                blocks.push_back({1, cur_text, {}});
            }
            cur_text.clear();
        };
        auto on_text = [&](const std::string& t) -> bool {
            cur_text += t;
            return true;
        };
        auto on_tool = [&](const AnthropicToolCall& tc) -> bool {
            flush_text();
            emitted_tool_use = true;
            blocks.push_back({2, "", tc});
            return true;
        };
        tp.push(content_out, on_text, on_tool);
        tp.flush(on_text, on_tool);
        flush_text();
    } else if (!content_out.empty()) {
        blocks.push_back({1, content_out, {}});
    }

    if (blocks.empty()) {
        blocks.push_back({1, "", {}});
    }

    const char* stop_reason = "max_tokens";
    std::string stop_seq_json = "null";
    if (emitted_tool_use) {
        stop_reason = "tool_use";
    } else if (matcher.stopped()) {
        stop_reason = "stop_sequence";
        stop_seq_json = "\"" + json_escape(matcher.matched_sequence()) + "\"";
    } else if (hit_eos) {
        stop_reason = "end_turn";
    }

    std::string out;
    out.reserve(512 + truncated.size());
    out += "{\"id\":\"" + json_escape(msg_id) +
           "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + json_escape(model_name) +
           "\",\"content\":[";
    int call_idx = 0;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (i > 0) out.push_back(',');
        const auto& b = blocks[i];
        if (b.kind == 0) {
            out += "{\"type\":\"thinking\",\"thinking\":\"" + json_escape(b.text) + "\"}";
        } else if (b.kind == 1) {
            out += "{\"type\":\"text\",\"text\":\"" + json_escape(b.text) + "\"}";
        } else {
            std::string tid = make_anthropic_tool_use_id(msg_id, call_idx++);
            out += "{\"type\":\"tool_use\",\"id\":\"" + json_escape(tid) +
                   "\",\"name\":\"" + json_escape(b.tool.name) +
                   "\",\"input\":" + b.tool.input_json + "}";
        }
    }
    out += "],\"stop_reason\":\"" + std::string(stop_reason) +
           "\",\"stop_sequence\":" + stop_seq_json +
           ",\"usage\":{\"input_tokens\":" + std::to_string(std::max(0, input_tokens)) +
           ",\"output_tokens\":" + std::to_string(std::max(0, output_tokens)) + "}}";
    return out;
}

} // namespace orochi
