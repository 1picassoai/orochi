#pragma once
// chat_format.hpp — JSON string escaping, OpenAI message & tool parsing, multi-family chat templates,
// and stateful SSE StreamChannelSplitter (reasoning_content vs content).
#include "../bpe_tokenizer.hpp"
#include "../model_config.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace orochi {

#ifndef OROCHI_VERSION
#define OROCHI_VERSION "0.3.7"
#endif

inline std::string json_escape(const std::string& s) {
    std::string o; o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else o.push_back((char)c);
    }
    return o;
}

inline bool is_eos(const ModelConfig& C, int tok) {
    for (int e : C.eos_token_ids) if (e == tok) return true;
    return false;
}

// ---- Zero-dependency JSON navigation helpers (no socket headers required) ----
namespace chat_json {

inline size_t skip_ws(const std::string& s, size_t i) {
    const size_t n = s.size();
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    return i;
}

inline bool is_delim(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',' || c == '}' || c == ']';
}

inline size_t skip_string(const std::string& s, size_t i) {
    const size_t n = s.size();
    if (i >= n || s[i] != '"') return std::string::npos;
    ++i;
    while (i < n) {
        char c = s[i];
        if (c == '\\') {
            i += 2;
            continue;
        }
        if (c == '"') return i + 1;
        ++i;
    }
    return std::string::npos;
}

inline size_t skip_value(const std::string& s, size_t i) {
    const size_t n = s.size();
    if (i >= n) return std::string::npos;
    char c = s[i];
    if (c == '"') return skip_string(s, i);
    if (c == '{' || c == '[') {
        int depth = 1;
        ++i;
        while (i < n && depth > 0) {
            char ch = s[i];
            if (ch == '"') {
                i = skip_string(s, i);
                if (i == std::string::npos) return std::string::npos;
            } else if (ch == '{' || ch == '[') {
                ++depth;
                ++i;
            } else if (ch == '}' || ch == ']') {
                --depth;
                ++i;
            } else {
                ++i;
            }
        }
        return (depth == 0) ? i : std::string::npos;
    }
    while (i < n && !is_delim(s[i])) ++i;
    return i;
}

inline size_t find_key_in_object(const std::string& s, size_t obj_open, const char* key) {
    if (!key) return std::string::npos;
    const size_t n = s.size();
    if (obj_open >= n || s[obj_open] != '{') return std::string::npos;
    const size_t klen = std::strlen(key);
    size_t i = obj_open + 1;
    while (i < n) {
        i = skip_ws(s, i);
        if (i >= n || s[i] == '}') return std::string::npos;
        if (s[i] != '"') return std::string::npos;
        size_t ks = i + 1;
        size_t ke = skip_string(s, i);
        if (ke == std::string::npos) return std::string::npos;
        bool match = ((ke - 1) - ks == klen && std::memcmp(s.data() + ks, key, klen) == 0);
        i = skip_ws(s, ke);
        if (i >= n || s[i] != ':') return std::string::npos;
        i = skip_ws(s, i + 1);
        if (i >= n) return std::string::npos;
        if (match) return i;
        i = skip_value(s, i);
        if (i == std::string::npos) return std::string::npos;
        i = skip_ws(s, i);
        if (i < n && s[i] == ',') { ++i; continue; }
        break;
    }
    return std::string::npos;
}

inline size_t find_top_level_key(const std::string& body, const char* key) {
    size_t first = skip_ws(body, 0);
    if (first >= body.size() || body[first] != '{') return std::string::npos;
    return find_key_in_object(body, first, key);
}

inline bool try_top_level_bool(const std::string& body, const char* key, bool& out) {
    size_t vp = find_top_level_key(body, key);
    if (vp == std::string::npos) return false;
    if (body.compare(vp, 4, "true") == 0 && (vp + 4 == body.size() || is_delim(body[vp + 4]))) {
        out = true;
        return true;
    }
    if (body.compare(vp, 5, "false") == 0 && (vp + 5 == body.size() || is_delim(body[vp + 5]))) {
        out = false;
        return true;
    }
    return false;
}

inline bool try_top_level_int(const std::string& body, const char* key, int& out) {
    size_t vp = find_top_level_key(body, key);
    if (vp == std::string::npos || vp >= body.size()) return false;
    char c = body[vp];
    if (c != '-' && (c < '0' || c > '9')) return false;
    const char* start = body.c_str() + vp;
    char* end = nullptr;
    long long v = std::strtoll(start, &end, 10);
    if (!end || end == start) return false;
    if (*end == '.' || *end == 'e' || *end == 'E') {
        double dv = std::strtod(start, &end);
        if (!std::isfinite(dv)) return false;
        if (dv > 2147483647.0) dv = 2147483647.0;
        if (dv < -2147483648.0) dv = -2147483648.0;
        v = (long long)dv;
    }
    if (*end != '\0' && !is_delim(*end)) return false;
    if (v > 2147483647LL) v = 2147483647LL;
    if (v < -2147483648LL) v = -2147483648LL;
    out = (int)v;
    return true;
}

inline bool try_top_level_double(const std::string& body, const char* key, double& out) {
    size_t vp = find_top_level_key(body, key);
    if (vp == std::string::npos || vp >= body.size()) return false;
    char c = body[vp];
    if (c != '-' && (c < '0' || c > '9')) return false;
    const char* start = body.c_str() + vp;
    char* end = nullptr;
    double v = std::strtod(start, &end);
    if (!end || end == start || !std::isfinite(v)) return false;
    if (*end != '\0' && !is_delim(*end)) return false;
    out = v;
    return true;
}

inline bool try_top_level_string(const std::string& body, const char* key, std::string& out) {
    size_t vp = find_top_level_key(body, key);
    if (vp == std::string::npos || vp >= body.size() || body[vp] != '"') return false;
    size_t p = vp;
    return BpeTokenizer::parse_json_str(body, p, out);
}

inline std::string parse_content_parts_array(const std::string& body, size_t arr_open) {
    const size_t n = body.size();
    if (arr_open >= n || body[arr_open] != '[') return "";
    std::string acc;
    size_t i = arr_open + 1;
    while (i < n) {
        i = skip_ws(body, i);
        if (i >= n || body[i] == ']') break;
        if (body[i] == '{') {
            size_t obj_end = skip_value(body, i);
            size_t tp = find_key_in_object(body, i, "text");
            if (tp != std::string::npos && tp < n && body[tp] == '"') {
                std::string piece;
                size_t q = tp;
                if (BpeTokenizer::parse_json_str(body, q, piece) && !piece.empty()) {
                    if (!acc.empty()) acc += "\n";
                    acc += piece;
                }
            } else {
                size_t cp = find_key_in_object(body, i, "content");
                if (cp != std::string::npos && cp < n && body[cp] == '"') {
                    std::string piece;
                    size_t q = cp;
                    if (BpeTokenizer::parse_json_str(body, q, piece) && !piece.empty()) {
                        if (!acc.empty()) acc += "\n";
                        acc += piece;
                    }
                }
            }
            if (obj_end == std::string::npos) break;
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
            i = skip_value(body, i);
            if (i == std::string::npos) break;
        }
        i = skip_ws(body, i);
        if (i < n && body[i] == ',') ++i;
    }
    return acc;
}

inline std::string parse_tool_calls_summary(const std::string& body, size_t arr_open) {
    const size_t n = body.size();
    if (arr_open >= n || body[arr_open] != '[') return "";
    std::string acc;
    size_t i = arr_open + 1;
    while (i < n) {
        i = skip_ws(body, i);
        if (i >= n || body[i] == ']') break;
        if (body[i] == '{') {
            size_t obj_end = skip_value(body, i);
            size_t fn_pos = find_key_in_object(body, i, "function");
            size_t src_obj = (fn_pos != std::string::npos && fn_pos < n && body[fn_pos] == '{') ? fn_pos : i;
            std::string name, args;
            size_t np = find_key_in_object(body, src_obj, "name");
            if (np != std::string::npos && np < n && body[np] == '"') {
                size_t q = np;
                BpeTokenizer::parse_json_str(body, q, name);
            }
            size_t ap = find_key_in_object(body, src_obj, "arguments");
            if (ap != std::string::npos && ap < n) {
                if (body[ap] == '"') {
                    size_t q = ap;
                    BpeTokenizer::parse_json_str(body, q, args);
                } else {
                    size_t ae = skip_value(body, ap);
                    if (ae != std::string::npos && ae > ap) args = body.substr(ap, ae - ap);
                }
            }
            if (!name.empty()) {
                if (!acc.empty()) acc += "\n";
                acc += "[Tool call: " + name + "(" + args + ")]";
            }
            if (obj_end == std::string::npos) break;
            i = obj_end;
        } else {
            i = skip_value(body, i);
            if (i == std::string::npos) break;
        }
        i = skip_ws(body, i);
        if (i < n && body[i] == ',') ++i;
    }
    return acc;
}

} // namespace chat_json

inline bool parse_request_think_flag(const std::string& body) {
    bool tv = false;
    for (const char* k : {"think", "thinking", "enable_thinking"}) {
        if (chat_json::try_top_level_bool(body, k, tv)) return tv;
    }
    std::string reff;
    if (chat_json::try_top_level_string(body, "reasoning_effort", reff)) {
        for (char& ch : reff) ch = (char)std::tolower((unsigned char)ch);
        return (!reff.empty() && reff != "none" && reff != "off" && reff != "0" && reff != "false");
    }
    if (const char* dt = std::getenv("OROCHI_DEFAULT_THINK")) {
        return std::atoi(dt) != 0;
    }
    return false;
}

// Strict depth-aware parser scoped to top-level "messages": [...] array.
// Handles arbitrary key ordering, string content, OpenAI content-parts arrays, null+tool_calls,
// and never gets polluted by "tools": [...] parameter schemas containing "role"/"content" keys.
inline std::vector<std::pair<std::string, std::string>> parse_messages(const std::string& body) {
    std::vector<std::pair<std::string, std::string>> msgs;
    const size_t n = body.size();
    size_t arr_open = chat_json::find_top_level_key(body, "messages");
    if (arr_open == std::string::npos) {
        size_t first = chat_json::skip_ws(body, 0);
        if (first < n && body[first] == '[') arr_open = first;
    }
    if (arr_open == std::string::npos || arr_open >= n || body[arr_open] != '[') {
        return msgs;
    }
    size_t i = arr_open + 1;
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
            size_t rq = rp;
            BpeTokenizer::parse_json_str(body, rq, role);
        }
        std::string content;
        size_t cp = chat_json::find_key_in_object(body, i, "content");
        if (cp != std::string::npos && cp < n) {
            if (body[cp] == '"') {
                size_t cq = cp;
                BpeTokenizer::parse_json_str(body, cq, content);
            } else if (body[cp] == '[') {
                content = chat_json::parse_content_parts_array(body, cp);
            }
            // If body[cp] == 'n' (null), leave content empty and check tool_calls below.
        }
        size_t tcp = chat_json::find_key_in_object(body, i, "tool_calls");
        if (tcp != std::string::npos && tcp < n && body[tcp] == '[') {
            std::string tc_sum = chat_json::parse_tool_calls_summary(body, tcp);
            if (!tc_sum.empty()) {
                if (!content.empty()) content += "\n";
                content += tc_sum;
            }
        }
        if (role == "tool") {
            size_t np = chat_json::find_key_in_object(body, i, "name");
            if (np != std::string::npos && np < n && body[np] == '"') {
                std::string tname;
                size_t nq = np;
                if (BpeTokenizer::parse_json_str(body, nq, tname) && !tname.empty()) {
                    content = "[Tool: " + tname + "]\n" + content;
                }
            }
        }
        if (!role.empty()) {
            msgs.push_back({std::move(role), std::move(content)});
        }
        i = chat_json::skip_ws(body, obj_end);
        if (i < n && body[i] == ',') ++i;
    }
    return msgs;
}

struct OpenAIToolDef {
    std::string name;
    std::string description;
    std::string parameters_json;
};

inline std::string sanitize_control_tokens(std::string s) {
    static const char* const kCtrl[] = {
        "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end|>", "<|return|>",
        "<|im_start|>", "<|im_end|>", "<|channel|>", "<|channel>", "<channel|>",
        "<|turn>", "<turn|>"
    };
    for (const char* tok : kCtrl) {
        size_t tlen = std::strlen(tok);
        size_t p = 0;
        while ((p = s.find(tok, p)) != std::string::npos) {
            s.replace(p, tlen, " ");
            p += 1;
        }
    }
    return s;
}

inline std::vector<OpenAIToolDef> parse_openai_tools(const std::string& body) {
    std::vector<OpenAIToolDef> tools;
    const size_t n = body.size();
    size_t arr_open = chat_json::find_top_level_key(body, "tools");
    if (arr_open == std::string::npos || arr_open >= n || body[arr_open] != '[') {
        return tools;
    }
    size_t i = arr_open + 1;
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

        size_t fn_pos = chat_json::find_key_in_object(body, i, "function");
        size_t src_obj = (fn_pos != std::string::npos && fn_pos < n && body[fn_pos] == '{') ? fn_pos : i;

        OpenAIToolDef td;
        size_t np = chat_json::find_key_in_object(body, src_obj, "name");
        if (np != std::string::npos && np < n && body[np] == '"') {
            size_t q = np;
            BpeTokenizer::parse_json_str(body, q, td.name);
        }
        size_t dp = chat_json::find_key_in_object(body, src_obj, "description");
        if (dp != std::string::npos && dp < n && body[dp] == '"') {
            size_t q = dp;
            BpeTokenizer::parse_json_str(body, q, td.description);
        }
        size_t pp = chat_json::find_key_in_object(body, src_obj, "parameters");
        if (pp == std::string::npos) pp = chat_json::find_key_in_object(body, src_obj, "input_schema");
        if (pp != std::string::npos && pp < n) {
            size_t pe = chat_json::skip_value(body, pp);
            if (pe != std::string::npos && pe > pp) {
                td.parameters_json = body.substr(pp, pe - pp);
            }
        }
        td.name = sanitize_control_tokens(std::move(td.name));
        td.description = sanitize_control_tokens(std::move(td.description));
        td.parameters_json = sanitize_control_tokens(std::move(td.parameters_json));
        if (!td.name.empty()) {
            tools.push_back(std::move(td));
        }
        i = chat_json::skip_ws(body, obj_end);
        if (i < n && body[i] == ',') ++i;
    }
    return tools;
}

inline std::string format_tools_section(const std::vector<OpenAIToolDef>& tools, bool is_harmony) {
    if (tools.empty()) return "";
    std::string out;
    out.reserve(tools.size() * 256 + 256);
    if (is_harmony) {
        out += "# Available Tools\n\n";
        out += "You may invoke the following tools only when needed to fulfill the user's request. "
               "For greetings, direct questions, or responses that do not require a tool, reply directly to \"user\".\n";
    } else {
        out += "# Available Tools\n\n";
        out += "You have access to the following tools. Only call a tool when needed; otherwise answer the user directly.\n";
    }
    for (const auto& t : tools) {
        out += "\n- " + t.name;
        if (!t.description.empty()) {
            std::string desc = t.description;
            if (desc.size() > 512) desc.resize(512);
            out += ": " + desc;
        }
        if (!t.parameters_json.empty()) {
            std::string pjson = t.parameters_json;
            if (pjson.size() > 2048) pjson.resize(2048);
            out += "\n  Parameters: " + pjson;
        }
    }
    return out;
}

inline void append_tools_to_messages(std::vector<std::pair<std::string, std::string>>& msgs,
                                     const std::vector<OpenAIToolDef>& tools,
                                     bool is_harmony = false) {
    if (tools.empty()) return;
    std::string block = format_tools_section(tools, is_harmony);
    if (block.empty()) return;
    for (auto& m : msgs) {
        if (m.first == "system" || m.first == "developer") {
            if (!m.second.empty()) m.second += "\n\n";
            m.second += block;
            return;
        }
    }
    msgs.insert(msgs.begin(), {"system", std::move(block)});
}

inline std::string tools_cache_signature(const std::vector<OpenAIToolDef>& tools) {
    if (tools.empty()) return "";
    std::string sig;
    for (const auto& t : tools) {
        sig += t.name;
        sig.push_back('\x1f');
        sig += t.parameters_json;
        sig.push_back('\x1e');
    }
    return sig;
}

inline std::string trim_ws(const std::string& x) {
    size_t a = 0, b = x.size();
    while (a < b && (x[a] == ' ' || x[a] == '\n' || x[a] == '\r' || x[a] == '\t')) ++a;
    while (b > a && (x[b-1] == ' ' || x[b-1] == '\n' || x[b-1] == '\r' || x[b-1] == '\t')) --b;
    return x.substr(a, b - a);
}

// ---- Stateful OpenAI SSE Channel Splitter (reasoning_content vs content) ----
// Separates model reasoning from user-facing content across Think (<think>...</think>),
// Gemma (<|thought|> / <|channel>thought ... <channel|>), and Harmony/Glimmer
// (<|start|>assistant to=self<|message|> ... <|eom|><|start|>assistant to=user<|message|>)
// formats, including malformed headers (<|eom|><|start|>assistant to=user@assistant to=user<|message|>,
// <|start|>assistant to=selfoops<|eom|>, leading " to=user<|message|>") split across arbitrary token boundaries.
class StreamChannelSplitter {
public:
    explicit StreamChannelSplitter(bool start_in_reasoning = false, bool is_harmony_style = false)
        : in_reasoning_(start_in_reasoning),
          is_harmony_(is_harmony_style),
          in_header_(false),
          header_open_len_(0),
          at_segment_start_(true),
          after_eom_(false),
          trim_leading_nl_(false) {}

    bool in_reasoning() const { return in_reasoning_; }

    void push(const std::string& token_piece, std::string& out_reasoning, std::string& out_content) {
        out_reasoning.clear();
        out_content.clear();
        if (token_piece.empty()) return;
        buf_ += token_piece;
        drain(false, out_reasoning, out_content);
    }

    void flush(std::string& out_reasoning, std::string& out_content) {
        out_reasoning.clear();
        out_content.clear();
        drain(true, out_reasoning, out_content);
    }

private:
    bool in_reasoning_;
    bool is_harmony_;
    bool in_header_;
    size_t header_open_len_;
    bool at_segment_start_;
    bool after_eom_;
    bool trim_leading_nl_;
    std::string buf_;

    static constexpr size_t kMaxHarmonyHeaderLen = 192;
    static constexpr size_t kMaxBareHeaderLen = 96;

    static bool is_harmony_reasoning_header(std::string_view raw_hdr) {
        std::string low(raw_hdr.size(), '\0');
        for (size_t i = 0; i < raw_hdr.size(); ++i) {
            low[i] = (char)std::tolower((unsigned char)raw_hdr[i]);
        }
        size_t to_pos = low.rfind("to=");
        if (to_pos != std::string::npos) {
            size_t s = to_pos + 3;
            while (s < low.size() && (low[s] == ' ' || low[s] == '\t' || low[s] == '"')) ++s;
            size_t e = s;
            while (e < low.size() &&
                   low[e] != ' ' && low[e] != '\t' && low[e] != '\n' && low[e] != '\r' &&
                   low[e] != '<' && low[e] != '@' && low[e] != '"' && low[e] != ',' && low[e] != ';') {
                ++e;
            }
            std::string_view recip(low.data() + s, e - s);
            if (recip.rfind("self", 0) == 0 || recip == "analysis" || recip == "thought" || recip == "reasoning") {
                return true;
            }
            return false;
        }
        // No "to=": check channel keywords (e.g. <|start|>analysis<|message|>, <|channel|>final<|message|>)
        auto last_of = [&](std::initializer_list<const char*> kws) -> size_t {
            size_t best = std::string::npos;
            for (const char* kw : kws) {
                size_t p = low.rfind(kw);
                if (p != std::string::npos && (best == std::string::npos || p > best)) best = p;
            }
            return best;
        };
        size_t r_pos = last_of({"analysis", "thought", "reasoning", "self"});
        size_t c_pos = last_of({"user", "final", "commentary"});
        if (r_pos != std::string::npos && (c_pos == std::string::npos || r_pos > c_pos)) {
            return true;
        }
        return false;
    }

    static bool find_earliest_header_term(std::string_view sv, size_t start,
                                          size_t& out_pos, size_t& out_len, bool& out_is_message) {
        static const char* const kTerms[] = {
            "<|message|>", "<|eom|>", "<|eot|>", "<|end|>", "<|return|>"
        };
        out_pos = std::string::npos;
        out_len = 0;
        out_is_message = false;
        for (size_t ti = 0; ti < sizeof(kTerms) / sizeof(kTerms[0]); ++ti) {
            size_t p = sv.find(kTerms[ti], start);
            if (p != std::string::npos && (out_pos == std::string::npos || p < out_pos)) {
                out_pos = p;
                out_len = std::strlen(kTerms[ti]);
                out_is_message = (ti == 0);
            }
        }
        return out_pos != std::string::npos;
    }

    static bool is_strict_prefix_of(std::string_view s, std::string_view target) {
        return s.size() < target.size() && target.compare(0, s.size(), s) == 0;
    }

    enum class BareHeaderStatus { NotBare, NeedMore, Consumed };

    BareHeaderStatus try_bare_harmony_header(bool eof) {
        if (!is_harmony_ || !at_segment_start_ || buf_.empty() || buf_[0] == '<') {
            return BareHeaderStatus::NotBare;
        }
        size_t off = (buf_[0] == ' ') ? 1 : 0;
        if (off == 1 && buf_.size() == 1) {
            if (!eof) return BareHeaderStatus::NeedMore;
            if (after_eom_) {
                buf_.clear();
                return BareHeaderStatus::Consumed;
            }
            return BareHeaderStatus::NotBare;
        }
        std::string_view rest(buf_.data() + off, buf_.size() - off);
        if (off == 1 && rest[0] == '<') {
            // Single space before a control tag right after <|eom|> (e.g. "<|eom|> <|start|>...")
            if (after_eom_) {
                buf_.erase(0, 1);
                return BareHeaderStatus::Consumed;
            }
            return BareHeaderStatus::NotBare;
        }
        static constexpr std::string_view kBarePrefixes[] = {"to=", "assistant to="};
        bool matches_prefix = false;
        bool starts_full = false;
        for (std::string_view kw : kBarePrefixes) {
            if (rest.size() >= kw.size() && rest.compare(0, kw.size(), kw) == 0) {
                starts_full = true;
                break;
            }
            if (is_strict_prefix_of(rest, kw)) {
                matches_prefix = true;
            }
        }
        if (!starts_full) {
            if (matches_prefix && !eof) return BareHeaderStatus::NeedMore;
            return BareHeaderStatus::NotBare;
        }
        // Starts with "to=" or "assistant to="
        size_t term_pos = 0, term_len = 0;
        bool is_msg = false;
        if (find_earliest_header_term(rest, 0, term_pos, term_len, is_msg)) {
            std::string_view hdr_body = rest.substr(0, term_pos);
            if (term_pos < kMaxBareHeaderLen &&
                hdr_body.find('\n') == std::string_view::npos &&
                hdr_body.find('<') == std::string_view::npos) {
                if (is_msg) {
                    in_reasoning_ = is_harmony_reasoning_header(hdr_body);
                    after_eom_ = false;
                } else {
                    after_eom_ = true;
                }
                buf_.erase(0, off + term_pos + term_len);
                at_segment_start_ = true;
                trim_leading_nl_ = true;
                return BareHeaderStatus::Consumed;
            }
            return BareHeaderStatus::NotBare;
        }
        if (!eof && rest.size() < kMaxBareHeaderLen && rest.find('\n') == std::string_view::npos) {
            // Check if a '<' already appeared that cannot start any header terminator
            size_t lt = rest.find('<');
            if (lt == std::string_view::npos) {
                return BareHeaderStatus::NeedMore;
            }
            std::string_view tail = rest.substr(lt);
            static const char* const kTerms[] = {
                "<|message|>", "<|eom|>", "<|eot|>", "<|end|>", "<|return|>"
            };
            for (const char* t : kTerms) {
                if (is_strict_prefix_of(tail, t)) return BareHeaderStatus::NeedMore;
            }
        }
        return BareHeaderStatus::NotBare;
    }

    void emit_text(std::string_view sv, std::string& out_r, std::string& out_c) {
        if (sv.empty()) return;
        if (after_eom_ && in_reasoning_) {
            in_reasoning_ = false;
        }
        after_eom_ = false;
        at_segment_start_ = false;
        trim_leading_nl_ = false;
        if (in_reasoning_) out_r.append(sv.data(), sv.size());
        else               out_c.append(sv.data(), sv.size());
    }

    void drain(bool eof, std::string& out_r, std::string& out_c) {
        while (!buf_.empty()) {
            if (in_header_) {
                size_t term_pos = 0, term_len = 0;
                bool is_msg = false;
                std::string_view sv(buf_);
                bool found = find_earliest_header_term(sv, header_open_len_, term_pos, term_len, is_msg);
                size_t dbl_nl = sv.find("\n\n", header_open_len_);
                if (found && (term_pos - header_open_len_) <= kMaxHarmonyHeaderLen &&
                    (dbl_nl == std::string_view::npos || term_pos < dbl_nl)) {
                    std::string_view hdr_body = sv.substr(header_open_len_, term_pos - header_open_len_);
                    if (is_msg) {
                        in_reasoning_ = is_harmony_reasoning_header(hdr_body);
                        after_eom_ = false;
                    } else {
                        after_eom_ = true;
                    }
                    buf_.erase(0, term_pos + term_len);
                    in_header_ = false;
                    header_open_len_ = 0;
                    at_segment_start_ = true;
                    trim_leading_nl_ = true;
                    continue;
                }
                if (eof) {
                    // Truncated trailing Harmony header at EOS/max_tokens — strip cleanly!
                    buf_.clear();
                    in_header_ = false;
                    header_open_len_ = 0;
                    return;
                }
                if (dbl_nl != std::string_view::npos || buf_.size() > header_open_len_ + kMaxHarmonyHeaderLen) {
                    // Safety cap against unclosed hallucinated <|start|>: drop opening tag and re-scan body.
                    buf_.erase(0, header_open_len_);
                    in_header_ = false;
                    header_open_len_ = 0;
                    continue;
                }
                return;
            }

            if (trim_leading_nl_) {
                size_t skip = 0;
                while (skip < buf_.size() && (buf_[skip] == '\n' || buf_[skip] == '\r')) ++skip;
                if (skip > 0) buf_.erase(0, skip);
                if (buf_.empty()) break;
            }

            if (is_harmony_ && at_segment_start_ && buf_[0] != '<') {
                BareHeaderStatus st = try_bare_harmony_header(eof);
                if (st == BareHeaderStatus::Consumed) continue;
                if (st == BareHeaderStatus::NeedMore) return;
            }

            size_t lt = buf_.find('<');
            if (lt == std::string::npos) {
                emit_text(buf_, out_r, out_c);
                buf_.clear();
                break;
            }
            if (lt > 0) {
                emit_text(std::string_view(buf_.data(), lt), out_r, out_c);
                buf_.erase(0, lt);
                continue;
            }

            // buf_[0] == '<': check control tags
            struct TagAction {
                const char* tag;
                int kind; // 0=open_header, 1=enter_reason, 2=enter_content, 3=eom_strip
            };
            static constexpr TagAction kTags[] = {
                {"<|channel>thought", 1},
                {"<|channel|>",       0},
                {"<|thought|>",       1},
                {"<|message|>",       2},
                {"<channel|>",        2},
                {"<|return|>",        3},
                {"<|im_end|>",        3},
                {"<|start|>",         0},
                {"</think>",          2},
                {"<think>",           1},
                {"<|eom|>",           3},
                {"<|eot|>",           3},
                {"<|end|>",           3},
                {"<turn|>",           3},
            };

            bool matched = false;
            bool need_more = false;
            for (const auto& ta : kTags) {
                size_t tlen = std::strlen(ta.tag);
                if (buf_.size() >= tlen && buf_.compare(0, tlen, ta.tag) == 0) {
                    if (ta.kind == 0) {
                        in_header_ = true;
                        header_open_len_ = tlen;
                    } else if (ta.kind == 1) {
                        in_reasoning_ = true;
                        after_eom_ = false;
                        at_segment_start_ = true;
                        trim_leading_nl_ = true;
                        buf_.erase(0, tlen);
                    } else if (ta.kind == 2) {
                        in_reasoning_ = false;
                        after_eom_ = false;
                        at_segment_start_ = true;
                        trim_leading_nl_ = true;
                        buf_.erase(0, tlen);
                    } else {
                        after_eom_ = true;
                        at_segment_start_ = true;
                        trim_leading_nl_ = true;
                        buf_.erase(0, tlen);
                    }
                    matched = true;
                    break;
                }
                if (buf_.size() < tlen && std::memcmp(buf_.data(), ta.tag, buf_.size()) == 0) {
                    need_more = true;
                }
            }
            if (matched) continue;
            if (need_more && !eof) return;

            // Not a control tag (e.g. "<div", "a < b", "<|foo"): emit literal '<' and keep scanning
            emit_text(std::string_view(buf_.data(), 1), out_r, out_c);
            buf_.erase(0, 1);
        }
    }
};

inline void split_reasoning_and_content(const std::string& raw,
                                        bool start_in_reasoning,
                                        bool is_harmony_style,
                                        std::string& out_reasoning,
                                        std::string& out_content) {
    StreamChannelSplitter splitter(start_in_reasoning, is_harmony_style);
    std::string r1, c1, r2, c2;
    splitter.push(raw, r1, c1);
    splitter.flush(r2, c2);
    out_reasoning = std::move(r1);
    out_reasoning += r2;
    out_content = std::move(c1);
    out_content += c2;
}

inline bool is_harmony_tokenizer(const BpeTokenizer& tok) {
    return tok.token_to_id("<|start|>") >= 0 &&
           tok.token_to_id("<|message|>") >= 0 &&
           tok.token_to_id("<|eot|>") >= 0;
}

inline bool prompt_is_harmony_style(const std::string& formatted_prompt) {
    return formatted_prompt.find("<|start|>") != std::string::npos &&
           formatted_prompt.find("<|message|>") != std::string::npos;
}

inline bool prompt_starts_in_reasoning(const std::string& formatted_prompt) {
    static const char* const kOpenSuffixes[] = {
        "<|start|>assistant to=self<|message|>",
        "<|start|>analysis<|message|>",
        "<|channel>thought\n",
        "<|channel>thought",
        "<|thought|>\n",
        "<|thought|>",
        "<think>\n",
        "<think>"
    };
    for (const char* sfx : kOpenSuffixes) {
        size_t slen = std::strlen(sfx);
        if (formatted_prompt.size() >= slen &&
            formatted_prompt.compare(formatted_prompt.size() - slen, slen, sfx) == 0) {
            return true;
        }
    }
    return false;
}

inline std::string strip_think_block(const std::string& x) {
    std::string r, c;
    bool looks_harmony = (x.find("<|eom|>") != std::string::npos ||
                          x.find("<|start|>") != std::string::npos ||
                          x.find("<|message|>") != std::string::npos);
    bool starts_reason = (x.find("</think>") != std::string::npos && x.find("<think>") == std::string::npos) ||
                         (x.find("<channel|>") != std::string::npos && x.find("<|thought|>") == std::string::npos && x.find("<|channel>thought") == std::string::npos) ||
                         (x.find("<|eom|><|start|>assistant to=user<|message|>") != std::string::npos && x.rfind("<|start|>", 0) != 0);
    split_reasoning_and_content(x, starts_reason, looks_harmony, r, c);
    return trim_ws(c.empty() ? x : c);
}

// Exact UTF-8 special token literals for DeepSeek-R1 (fullwidth vertical bar U+FF5C = \xef\xbd\x9c,
// lower one-eighth block U+2581 = \xe2\x96\x81) and ByteDance Seed-Coder.
inline constexpr const char* kDsUserTok = "<\xef\xbd\x9c" "User" "\xef\xbd\x9c>";
inline constexpr const char* kDsAsstTok = "<\xef\xbd\x9c" "Assistant" "\xef\xbd\x9c>";
inline constexpr const char* kDsBosTok  = "<\xef\xbd\x9c" "begin" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence" "\xef\xbd\x9c>";
inline constexpr const char* kDsEosTok  = "<\xef\xbd\x9c" "end" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence" "\xef\xbd\x9c>";
inline constexpr const char* kScBosTok  = "<[begin" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence]>";
inline constexpr const char* kScEosTok  = "<[end" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence]>";

inline bool opens_reasoning_prefix(const BpeTokenizer& tok, const ModelConfig& C, bool enable_think) {
    if (!enable_think) return false;
    if (tok.token_to_id(kDsUserTok) >= 0 && tok.token_to_id(kDsAsstTok) >= 0) {
        return tok.token_to_id("<think>") >= 0;
    }
    if (tok.token_to_id(kScBosTok) >= 0 && tok.token_to_id(kScEosTok) >= 0) {
        return false;
    }
    if (tok.token_to_id("<|im_start|>") >= 0) {
        return C.supports_thinking && tok.token_to_id("<think>") >= 0;
    }
    if (tok.token_to_id("[gMASK]") >= 0 && tok.token_to_id("<|user|>") >= 0) {
        return false; // GLM emits <think> itself; StreamChannelSplitter catches it dynamically.
    }
    if (tok.token_to_id("<|turn>") >= 0) {
        return true;
    }
    if (tok.token_to_id("[INST]") >= 0) {
        return false;
    }
    if (is_harmony_tokenizer(tok)) {
        return true;
    }
    return false;
}

inline std::string format_chat_msgs(const BpeTokenizer& tok, const ModelConfig& C,
                                    const std::vector<std::pair<std::string, std::string>>& msgs,
                                    bool enable_think = false,
                                    const std::vector<OpenAIToolDef>& tools = {}) {
    // DeepSeek-R1 (e.g. DeepSeek-R1-0528-Qwen3-8B) — check BEFORE <|im_start|> because Qwen3-based R1 retains <|im_start|> in vocab
    if (tok.token_to_id(kDsUserTok) >= 0 && tok.token_to_id(kDsAsstTok) >= 0) {
        std::string sys_prompt;
        for (const auto& m : msgs) {
            if (m.first == "system" || m.first == "developer") {
                if (!sys_prompt.empty()) sys_prompt += "\n\n";
                sys_prompt += m.second;
            }
        }
        if (!tools.empty()) {
            if (!sys_prompt.empty()) sys_prompt += "\n\n";
            sys_prompt += format_tools_section(tools, false);
        }
        std::string s = (tok.token_to_id(kDsBosTok) >= 0) ? std::string(kDsBosTok) : std::string();
        s += sys_prompt;
        bool last_was_user = false;
        for (const auto& m : msgs) {
            if (m.first == "user" || m.first == "tool") {
                s += std::string(kDsUserTok) + m.second + kDsAsstTok;
                last_was_user = true;
            } else if (m.first == "assistant") {
                s += strip_think_block(m.second) + kDsEosTok;
                last_was_user = false;
            }
        }
        if (!last_was_user) s += kDsAsstTok;
        if (tok.token_to_id("<think>") >= 0) {
            s += enable_think ? "<think>\n" : "<think>\n\n</think>\n\n";
        }
        return s;
    }
    // Prepare effective message list with tools folded cleanly into system message for non-Harmony families
    std::vector<std::pair<std::string, std::string>> eff_msgs_storage;
    const auto* eff_msgs = &msgs;
    if (!tools.empty() && !is_harmony_tokenizer(tok)) {
        eff_msgs_storage = msgs;
        append_tools_to_messages(eff_msgs_storage, tools, false);
        eff_msgs = &eff_msgs_storage;
    }
    // Seed-Coder (ByteDance-Seed/Seed-Coder-8B-Instruct)
    if (tok.token_to_id(kScBosTok) >= 0 && tok.token_to_id(kScEosTok) >= 0) {
        std::string s;
        for (const auto& m : *eff_msgs) {
            s += std::string(kScBosTok) + m.first + "\n" + trim_ws(m.second) + kScEosTok;
        }
        s += std::string(kScBosTok) + "assistant\n";
        return s;
    }
    if (tok.token_to_id("<|im_start|>") >= 0) {
        bool is_q3_think = (C.supports_thinking && tok.token_to_id("<think>") >= 0);
        std::string s;
        for (const auto& m : *eff_msgs) {
            s += "<|im_start|>" + m.first + "\n";
            if (is_q3_think && m.first == "assistant" && m.second.find("<think>") == std::string::npos && m.second.find("</think>") == std::string::npos) {
                s += "<think>\n\n</think>\n\n";
            }
            s += m.second + "<|im_end|>\n";
        }
        s += "<|im_start|>assistant\n";
        if (is_q3_think) {
            s += enable_think ? "<think>\n" : "<think>\n\n</think>\n\n";
        }
        return s;
    }
    if (tok.token_to_id("[gMASK]") >= 0 && tok.token_to_id("<|user|>") >= 0) {
        std::string s = "[gMASK]<sop>";
        for (const auto& m : *eff_msgs) {
            s += "<|" + m.first + "|>\n" + m.second;
        }
        s += "<|assistant|>\n";
        if (C.supports_thinking && !enable_think && tok.token_to_id("<think>") >= 0) {
            s += "<think></think>";
        }
        return s;
    }
    if (tok.token_to_id("<|turn>") >= 0) {
        std::string s = "<bos>";
        for (const auto& m : *eff_msgs) {
            std::string role = (m.first == "assistant") ? "model" : m.first;
            s += "<|turn>" + role + "\n" + m.second + "<turn|>\n";
        }
        s += "<|turn>model\n";
        s += enable_think ? "<|channel>thought\n" : "<|channel>thought\n<channel|>";
        return s;
    }
    if (tok.token_to_id("[INST]") >= 0) {
        std::string s = (tok.token_to_id("<s>") >= 0) ? "<s>" : "";
        std::string sys_txt;
        for (const auto& m : *eff_msgs) {
            if (m.first == "system" || m.first == "developer") {
                if (!sys_txt.empty()) sys_txt += "\n\n";
                sys_txt += m.second;
                continue;
            }
            if (m.first == "user" || m.first == "tool") {
                s += "[INST] ";
                if (!sys_txt.empty()) { s += sys_txt + "\n\n"; sys_txt.clear(); }
                s += m.second + " [/INST]";
            } else if (m.first == "assistant") {
                s += m.second + ((tok.token_to_id("</s>") >= 0) ? "</s>" : "");
            }
        }
        return s;
    }
    if (is_harmony_tokenizer(tok)) {
        std::string s = (tok.token_to_id("<|begin_of_text|>") >= 0) ? "<|begin_of_text|>" : "";
        // Merge ALL system/developer messages into the single canonical Harmony system frame
        // so multiple system prompts or tool declarations never emit duplicate <|start|>system blocks.
        std::string sys_extra;
        for (const auto& m : msgs) {
            if (m.first == "system" || m.first == "developer") {
                if (!m.second.empty()) {
                    if (!sys_extra.empty()) sys_extra += "\n\n";
                    sys_extra += sanitize_control_tokens(m.second);
                }
            }
        }
        if (!tools.empty()) {
            if (!sys_extra.empty()) sys_extra += "\n\n";
            sys_extra += format_tools_section(tools, true);
        }
        std::string sys_body = "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                               "Knowledge cutoff: 2026-02-28.";
        if (!sys_extra.empty()) sys_body += "\n\n" + sys_extra;
        std::string sys_low = sys_extra;
        for (char& ch : sys_low) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
        if (sys_low.find("reasoning strength:") == std::string::npos) {
            // Meta official reasoning_effort_map: low=8, medium=32, high=256, xhigh=512
            // Always keep system prompt constant at medium (32.) for both Think:OFF and Think:ON so:
            // (a) Think:ON reasons concisely (~150-450 tok) instead of 2,000+ token rambling, and
            // (b) toggling Think OFF <-> ON mid-chat preserves ~99% KV cache prefix reuse.
            // Thinking is controlled strictly via the final assistant prefix (to=self vs to=user).
            sys_body += "\n\nReasoning strength: 32.";
        }
        if (sys_low.find("# valid recipients:") == std::string::npos) {
            sys_body += "\n\nUse the appropriate recipient for each message:\n\n"
                        "- \"self\": private reasoning and tool planning.\n"
                        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
                        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
                        "# Valid recipients: \"self\", \"commentary\", \"user\".";
        }
        s += "<|start|>system<|message|>" + sys_body + "<|eot|>";
        for (const auto& m : msgs) {
            if (m.first == "system" || m.first == "developer") continue;
            if (m.first == "assistant") {
                if (m.second.find("<|eom|><|start|>assistant to=user<|message|>") != std::string::npos ||
                    m.second.find("<|eot|><|start|>assistant to=user<|message|>") != std::string::npos) {
                    // Exact multi-turn Think:ON preservation -> 99% KV cache prefix reuse across turns!
                    s += "<|start|>assistant to=self<|message|>" + m.second + "<|eot|>";
                } else {
                    s += "<|start|>assistant to=user<|message|>" + m.second + "<|eot|>";
                }
            } else {
                s += "<|start|>" + m.first + "<|message|>" + m.second + "<|eot|>";
            }
        }
        s += enable_think ? "<|start|>assistant to=self<|message|>" : "<|start|>assistant to=user<|message|>";
        return s;
    }
    if (tok.token_to_id("<|start_header_id|>") >= 0) {
        std::string s = "<|begin_of_text|>";
        for (const auto& m : *eff_msgs) {
            s += "<|start_header_id|>" + m.first + "<|end_header_id|>\n\n" + m.second + "<|eot_id|>";
        }
        s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return s;
    }
    std::string s;
    for (const auto& m : *eff_msgs) s += m.first + ": " + m.second + "\n";
    return s + "assistant:";
}


inline std::string format_chat_suffix(const BpeTokenizer& tok, const ModelConfig& C,
                                      const std::vector<std::pair<std::string, std::string>>& msgs,
                                      size_t start_idx, bool enable_think = false) {
    if (tok.token_to_id(kDsUserTok) >= 0 && tok.token_to_id(kDsAsstTok) >= 0) {
        std::string s = kDsEosTok;
        bool last_was_user = false;
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (m.first == "user" || m.first == "system" || m.first == "tool") {
                s += std::string(kDsUserTok) + m.second + kDsAsstTok;
                last_was_user = true;
            } else if (m.first == "assistant") {
                s += strip_think_block(m.second) + kDsEosTok;
                last_was_user = false;
            }
        }
        if (!last_was_user) s += kDsAsstTok;
        if (tok.token_to_id("<think>") >= 0) {
            s += enable_think ? "<think>\n" : "<think>\n\n</think>\n\n";
        }
        return s;
    }
    if (tok.token_to_id(kScBosTok) >= 0 && tok.token_to_id(kScEosTok) >= 0) {
        std::string s = kScEosTok;
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            s += std::string(kScBosTok) + msgs[i].first + "\n" + trim_ws(msgs[i].second) + kScEosTok;
        }
        s += std::string(kScBosTok) + "assistant\n";
        return s;
    }
    if (tok.token_to_id("<|im_start|>") >= 0) {
        bool is_q3_think = (C.supports_thinking && tok.token_to_id("<think>") >= 0);
        std::string s = "<|im_end|>\n";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            s += "<|im_start|>" + m.first + "\n";
            if (is_q3_think && m.first == "assistant" && m.second.find("<think>") == std::string::npos && m.second.find("</think>") == std::string::npos) {
                s += "<think>\n\n</think>\n\n";
            }
            s += m.second + "<|im_end|>\n";
        }
        s += "<|im_start|>assistant\n";
        if (is_q3_think) s += enable_think ? "<think>\n" : "<think>\n\n</think>\n\n";
        return s;
    }
    if (tok.token_to_id("[gMASK]") >= 0 && tok.token_to_id("<|user|>") >= 0) {
        std::string s;
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            s += "<|" + msgs[i].first + "|>\n" + msgs[i].second;
        }
        s += "<|assistant|>\n";
        if (C.supports_thinking && !enable_think && tok.token_to_id("<think>") >= 0) {
            s += "<think></think>";
        }
        return s;
    }
    if (tok.token_to_id("<|turn>") >= 0) {
        std::string s = "<turn|>\n";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            std::string role = (msgs[i].first == "assistant") ? "model" : msgs[i].first;
            s += "<|turn>" + role + "\n" + msgs[i].second + "<turn|>\n";
        }
        s += "<|turn>model\n";
        s += enable_think ? "<|channel>thought\n" : "<|channel>thought\n<channel|>";
        return s;
    }
    if (tok.token_to_id("[INST]") >= 0) {
        std::string s = (tok.token_to_id("</s>") >= 0) ? "</s>" : "";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            if (msgs[i].first == "user" || msgs[i].first == "tool") s += "[INST] " + msgs[i].second + " [/INST]";
            else if (msgs[i].first == "assistant") s += msgs[i].second + ((tok.token_to_id("</s>") >= 0) ? "</s>" : "");
        }
        return s;
    }
    if (is_harmony_tokenizer(tok)) {
        std::string s = "<|eot|>";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            if (msgs[i].first == "assistant")
                s += "<|start|>assistant to=user<|message|>" + msgs[i].second + "<|eot|>";
            else
                s += "<|start|>" + msgs[i].first + "<|message|>" + msgs[i].second + "<|eot|>";
        }
        return s + (enable_think ? "<|start|>assistant to=self<|message|>" : "<|start|>assistant to=user<|message|>");
    }
    if (tok.token_to_id("<|start_header_id|>") >= 0) {
        std::string s = "<|eot_id|>";
        for (size_t i = start_idx; i < msgs.size(); ++i)
            s += "<|start_header_id|>" + msgs[i].first + "<|end_header_id|>\n\n" + msgs[i].second + "<|eot_id|>";
        return s + "<|start_header_id|>assistant<|end_header_id|>\n\n";
    }
    std::string s = "\n";
    for (size_t i = start_idx; i < msgs.size(); ++i) s += msgs[i].first + ": " + msgs[i].second + "\n";
    return s + "assistant:";
}

inline std::string format_chat(const BpeTokenizer& tok, const ModelConfig& C, const std::string& user_msg) {
    return format_chat_msgs(tok, C, {{"user", user_msg}}, false);
}

// Persistent Repo Brain prefix/followup split on exact special-token boundaries (100% prefix cache hit!)
inline std::string format_brain_system_prefix(const BpeTokenizer& tok, const ModelConfig& C,
                                              const std::string& sys_text) {
    (void)C;
    if (tok.token_to_id(kDsUserTok) >= 0 && tok.token_to_id(kDsAsstTok) >= 0) {
        std::string bos = (tok.token_to_id(kDsBosTok) >= 0) ? std::string(kDsBosTok) : std::string();
        return bos + sys_text;
    }
    if (tok.token_to_id(kScBosTok) >= 0 && tok.token_to_id(kScEosTok) >= 0) {
        return std::string(kScBosTok) + "system\n" + trim_ws(sys_text) + kScEosTok;
    }
    if (tok.token_to_id("<|im_start|>") >= 0) {
        return "<|im_start|>system\n" + sys_text + "<|im_end|>\n";
    }
    if (tok.token_to_id("[gMASK]") >= 0 && tok.token_to_id("<|user|>") >= 0) {
        return "[gMASK]<sop><|system|>\n" + sys_text;
    }
    if (tok.token_to_id("<|turn>") >= 0) {
        return "<bos><|turn>system\n" + sys_text + "<turn|>\n";
    }
    if (is_harmony_tokenizer(tok)) {
        std::string s = (tok.token_to_id("<|begin_of_text|>") >= 0) ? "<|begin_of_text|>" : "";
        std::string sys_body = "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                               "Knowledge cutoff: 2026-02-28.\n\n" + sys_text +
                               "\n\nReasoning strength: 32.\n\n"
                               "Use the appropriate recipient for each message:\n\n"
                               "- \"self\": private reasoning and tool planning.\n"
                               "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
                               "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
                               "# Valid recipients: \"self\", \"commentary\", \"user\".";
        return s + "<|start|>system<|message|>" + sys_body + "<|eot|>";
    }
    if (tok.token_to_id("<|start_header_id|>") >= 0) {
        return "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n" + sys_text + "<|eot_id|>";
    }
    if (tok.token_to_id("[INST]") >= 0) {
        std::string s = (tok.token_to_id("<s>") >= 0) ? "<s>" : "";
        return s + "[INST] " + sys_text + " [/INST]Understood. I have the repository loaded in memory."
                 + ((tok.token_to_id("</s>") >= 0) ? "</s>" : "");
    }
    return "system: " + sys_text + "\n";
}

inline std::string format_brain_followup(const BpeTokenizer& tok, const ModelConfig& C,
                                         const std::vector<std::pair<std::string, std::string>>& msgs,
                                         bool enable_think = false) {
    if (tok.token_to_id(kDsUserTok) >= 0 && tok.token_to_id(kDsAsstTok) >= 0) {
        std::string s;
        bool last_was_user = false;
        for (const auto& m : msgs) {
            if (m.first == "assistant") {
                s += strip_think_block(m.second) + kDsEosTok;
                last_was_user = false;
            } else {
                s += std::string(kDsUserTok) + m.second + kDsAsstTok;
                last_was_user = true;
            }
        }
        if (!last_was_user) s += kDsAsstTok;
        if (tok.token_to_id("<think>") >= 0) {
            s += enable_think ? "<think>\n" : "<think>\n\n</think>\n\n";
        }
        return s;
    }
    if (tok.token_to_id(kScBosTok) >= 0 && tok.token_to_id(kScEosTok) >= 0) {
        std::string s;
        for (const auto& m : msgs) {
            std::string role = (m.first == "system") ? "user" : m.first;
            s += std::string(kScBosTok) + role + "\n" + trim_ws(m.second) + kScEosTok;
        }
        s += std::string(kScBosTok) + "assistant\n";
        return s;
    }
    if (tok.token_to_id("<|im_start|>") >= 0) {
        bool is_q3_think = (C.supports_thinking && tok.token_to_id("<think>") >= 0);
        std::string s;
        for (const auto& m : msgs) {
            std::string role = (m.first == "system") ? "user" : m.first;
            s += "<|im_start|>" + role + "\n";
            if (is_q3_think && role == "assistant" && m.second.find("<think>") == std::string::npos && m.second.find("</think>") == std::string::npos) {
                s += "<think>\n\n</think>\n\n";
            }
            s += m.second + "<|im_end|>\n";
        }
        s += "<|im_start|>assistant\n";
        if (is_q3_think) s += enable_think ? "<think>\n" : "<think>\n\n</think>\n\n";
        return s;
    }
    if (tok.token_to_id("[gMASK]") >= 0 && tok.token_to_id("<|user|>") >= 0) {
        std::string s;
        for (const auto& m : msgs) {
            std::string role = (m.first == "system") ? "user" : m.first;
            s += "<|" + role + "|>\n" + m.second;
        }
        s += "<|assistant|>\n";
        if (C.supports_thinking && !enable_think && tok.token_to_id("<think>") >= 0) s += "<think></think>";
        return s;
    }
    if (tok.token_to_id("<|turn>") >= 0) {
        std::string s;
        for (const auto& m : msgs) {
            std::string role = (m.first == "assistant") ? "model" : ((m.first == "system") ? "user" : m.first);
            s += "<|turn>" + role + "\n" + m.second + "<turn|>\n";
        }
        s += "<|turn>model\n";
        s += enable_think ? "<|channel>thought\n" : "<|channel>thought\n<channel|>";
        return s;
    }
    if (is_harmony_tokenizer(tok)) {
        std::string s;
        for (const auto& m : msgs) {
            if (m.first == "assistant") {
                s += "<|start|>assistant to=user<|message|>" + m.second + "<|eot|>";
            } else {
                std::string role = (m.first == "system") ? "user" : m.first;
                s += "<|start|>" + role + "<|message|>" + m.second + "<|eot|>";
            }
        }
        return s + (enable_think ? "<|start|>assistant to=self<|message|>" : "<|start|>assistant to=user<|message|>");
    }
    if (tok.token_to_id("<|start_header_id|>") >= 0) {
        std::string s;
        for (const auto& m : msgs) {
            std::string role = (m.first == "system") ? "user" : m.first;
            s += "<|start_header_id|>" + role + "<|end_header_id|>\n\n" + m.second + "<|eot_id|>";
        }
        return s + "<|start_header_id|>assistant<|end_header_id|>\n\n";
    }
    if (tok.token_to_id("[INST]") >= 0) {
        std::string s;
        for (const auto& m : msgs) {
            if (m.first == "assistant") s += m.second + ((tok.token_to_id("</s>") >= 0) ? "</s>" : "");
            else s += "[INST] " + m.second + " [/INST]";
        }
        return s;
    }
    std::string s;
    for (const auto& m : msgs) s += m.first + ": " + m.second + "\n";
    return s + "assistant:";
}


} // namespace orochi
