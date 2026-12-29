#pragma once
// chat_format.hpp — JSON string escaping, OpenAI message parsing, and multi-family chat templates
#include "../bpe_tokenizer.hpp"
#include "../model_config.hpp"
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace orochi {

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

inline std::vector<std::pair<std::string, std::string>> parse_messages(const std::string& body) {
    std::vector<std::pair<std::string, std::string>> msgs;
    size_t pos = 0;
    while (pos < body.size()) {
        size_t rp = body.find("\"role\"", pos);
        if (rp == std::string::npos) break;
        size_t rc = body.find(':', rp + 6);
        if (rc == std::string::npos) break;
        size_t rq = body.find('"', rc + 1);
        if (rq == std::string::npos) break;
        std::string role;
        if (!BpeTokenizer::parse_json_str(body, rq, role)) break;
        size_t cp = body.find("\"content\"", rq);
        if (cp == std::string::npos) break;
        size_t cc = body.find(':', cp + 9);
        if (cc == std::string::npos) break;
        size_t cq = body.find('"', cc + 1);
        if (cq == std::string::npos) break;
        std::string content;
        if (!BpeTokenizer::parse_json_str(body, cq, content)) break;
        pos = cq;
        msgs.push_back({role, content});
    }
    return msgs;
}

inline std::string trim_ws(const std::string& x) {
    size_t a = 0, b = x.size();
    while (a < b && (x[a] == ' ' || x[a] == '\n' || x[a] == '\r' || x[a] == '\t')) ++a;
    while (b > a && (x[b-1] == ' ' || x[b-1] == '\n' || x[b-1] == '\r' || x[b-1] == '\t')) --b;
    return x.substr(a, b - a);
}

inline std::string strip_think_block(const std::string& x) {
    static const char* kEnds[] = {
        "<|eom|><|start|>assistant to=user<|message|>",
        "<|start|>assistant to=user<|message|>",
        "<|eom|>",
        "</think>",
        "<channel|>"
    };
    for (const char* tag : kEnds) {
        size_t p = x.rfind(tag);
        if (p != std::string::npos) return trim_ws(x.substr(p + std::strlen(tag)));
    }
    return trim_ws(x);
}

// Exact UTF-8 special token literals for DeepSeek-R1 (fullwidth vertical bar U+FF5C = \xef\xbd\x9c,
// lower one-eighth block U+2581 = \xe2\x96\x81) and ByteDance Seed-Coder.
inline constexpr const char* kDsUserTok = "<\xef\xbd\x9c" "User" "\xef\xbd\x9c>";
inline constexpr const char* kDsAsstTok = "<\xef\xbd\x9c" "Assistant" "\xef\xbd\x9c>";
inline constexpr const char* kDsBosTok  = "<\xef\xbd\x9c" "begin" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence" "\xef\xbd\x9c>";
inline constexpr const char* kDsEosTok  = "<\xef\xbd\x9c" "end" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence" "\xef\xbd\x9c>";
inline constexpr const char* kScBosTok  = "<[begin" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence]>";
inline constexpr const char* kScEosTok  = "<[end" "\xe2\x96\x81" "of" "\xe2\x96\x81" "sentence]>";

inline std::string format_chat_msgs(const BpeTokenizer& tok, const ModelConfig& C,
                                    const std::vector<std::pair<std::string, std::string>>& msgs,
                                    bool enable_think = false) {
    // DeepSeek-R1 (e.g. DeepSeek-R1-0528-Qwen3-8B) — check BEFORE <|im_start|> because Qwen3-based R1 retains <|im_start|> in vocab
    if (tok.token_to_id(kDsUserTok) >= 0 && tok.token_to_id(kDsAsstTok) >= 0) {
        std::string sys_prompt;
        for (const auto& m : msgs) {
            if (m.first == "system") {
                if (!sys_prompt.empty()) sys_prompt += "\n\n";
                sys_prompt += m.second;
            }
        }
        std::string s = (tok.token_to_id(kDsBosTok) >= 0) ? std::string(kDsBosTok) : std::string();
        s += sys_prompt;
        bool last_was_user = false;
        for (const auto& m : msgs) {
            if (m.first == "user") {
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
    // Seed-Coder (ByteDance-Seed/Seed-Coder-8B-Instruct)
    if (tok.token_to_id(kScBosTok) >= 0 && tok.token_to_id(kScEosTok) >= 0) {
        std::string s;
        for (const auto& m : msgs) {
            s += std::string(kScBosTok) + m.first + "\n" + trim_ws(m.second) + kScEosTok;
        }
        s += std::string(kScBosTok) + "assistant\n";
        return s;
    }
    if (tok.token_to_id("<|im_start|>") >= 0) {
        bool is_q3_think = (C.supports_thinking && tok.token_to_id("<think>") >= 0);
        std::string s;
        for (const auto& m : msgs) {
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
        for (const auto& m : msgs) {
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
        for (const auto& m : msgs) {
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
        for (const auto& m : msgs) {
            if (m.first == "system") { sys_txt = m.second; continue; }
            if (m.first == "user") {
                s += "[INST] ";
                if (!sys_txt.empty()) { s += sys_txt + "\n\n"; sys_txt.clear(); }
                s += m.second + " [/INST]";
            } else if (m.first == "assistant") {
                s += m.second + ((tok.token_to_id("</s>") >= 0) ? "</s>" : "");
            }
        }
        return s;
    }
    if (tok.token_to_id("<|start|>") >= 0 && tok.token_to_id("<|message|>") >= 0 && tok.token_to_id("<|eot|>") >= 0) {
        std::string s = (tok.token_to_id("<|begin_of_text|>") >= 0) ? "<|begin_of_text|>" : "";
        std::string sys_extra;
        size_t start_m = 0;
        if (!msgs.empty() && (msgs[0].first == "system" || msgs[0].first == "developer")) {
            sys_extra = msgs[0].second;
            start_m = 1;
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
        for (size_t i = start_m; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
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
        for (const auto& m : msgs) {
            s += "<|start_header_id|>" + m.first + "<|end_header_id|>\n\n" + m.second + "<|eot_id|>";
        }
        s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return s;
    }
    std::string s;
    for (const auto& m : msgs) s += m.first + ": " + m.second + "\n";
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
            if (m.first == "user" || m.first == "system") {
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
            if (msgs[i].first == "user") s += "[INST] " + msgs[i].second + " [/INST]";
            else if (msgs[i].first == "assistant") s += msgs[i].second + ((tok.token_to_id("</s>") >= 0) ? "</s>" : "");
        }
        return s;
    }
    if (tok.token_to_id("<|start|>") >= 0 && tok.token_to_id("<|message|>") >= 0 && tok.token_to_id("<|eot|>") >= 0) {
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
    if (tok.token_to_id("<|start|>") >= 0 && tok.token_to_id("<|message|>") >= 0 && tok.token_to_id("<|eot|>") >= 0) {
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
    if (tok.token_to_id("<|start|>") >= 0 && tok.token_to_id("<|message|>") >= 0 && tok.token_to_id("<|eot|>") >= 0) {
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
