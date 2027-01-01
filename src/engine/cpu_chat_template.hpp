#pragma once
// cpu_chat_template.hpp — Strategy Pattern for Model Chat Prompt Formatting (OROCHI-CPU)
//
// Selected ONCE inside CpuMoeEngine::load() from GGUF architecture + vocab special tokens.
// Eliminates all CpuArchKind::Gemma4MoE chat formatting branches from server & scheduler layers.
//
// Pure C++17, zero engine dependencies, -fno-rtti compliant.

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace orochi::cpu_moe {

class IChatTemplate {
public:
    virtual ~IChatTemplate() = default;
    virtual const char* name() const = 0;
    virtual std::string format_messages(
        const std::vector<std::pair<std::string, std::string>>& msgs,
        bool enable_thinking = false) const = 0;
};

// Default ChatML template (Qwen3.5 / Qwen3.6 / Qwen3)
// Preserves exact empty `<think>\n\n</think>\n\n` prefix on past assistant turns for 100% KV/DeltaNet prefix reuse.
class ChatMlTemplate final : public IChatTemplate {
public:
    const char* name() const override { return "chatml"; }

    std::string format_messages(
        const std::vector<std::pair<std::string, std::string>>& msgs,
        bool enable_thinking = false) const override {
        std::string out;
        for (const auto& m : msgs) {
            if (m.first == "assistant" && !enable_thinking && m.second.rfind("<think>", 0) != 0) {
                out += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + m.second + "<|im_end|>\n";
            } else {
                out += "<|im_start|>" + m.first + "\n" + m.second + "<|im_end|>\n";
            }
        }
        out += "<|im_start|>assistant\n";
        if (enable_thinking) out += "<think>\n";
        else                 out += "<think>\n\n</think>\n\n";
        return out;
    }
};

// Gemma 4 turn template (v1 `<start_of_turn>`/`<end_of_turn>` AND v2 `<|turn>`/`<turn|>` with `<|channel>thought`)
class Gemma4ChatTemplate final : public IChatTemplate {
public:
    explicit Gemma4ChatTemplate(bool v2_turn_tokens) : v2_(v2_turn_tokens) {}

    const char* name() const override { return v2_ ? "gemma4_v2" : "gemma4_v1"; }
    bool is_v2() const { return v2_; }

    std::string format_messages(
        const std::vector<std::pair<std::string, std::string>>& msgs,
        bool enable_thinking = false) const override {
        const std::string t_open  = v2_ ? "<|turn>" : "<start_of_turn>";
        const std::string t_close = v2_ ? "<turn|>\n" : "<end_of_turn>\n";
        std::string out;
        std::string sys_buf;
        for (const auto& m : msgs) {
            if (m.first == "system") {
                if (!sys_buf.empty()) sys_buf += "\n\n";
                sys_buf += m.second;
                continue;
            }
            std::string role = (m.first == "assistant" || m.first == "model") ? "model" : "user";
            std::string content = m.second;
            if (role == "user" && !sys_buf.empty()) {
                content = sys_buf + "\n\n" + content;
                sys_buf.clear();
            }
            if (role == "model" && v2_ && !enable_thinking && content.rfind("<|channel>thought", 0) != 0) {
                out += t_open + role + "\n<|channel>thought\n<channel|>" + content + t_close;
            } else {
                out += t_open + role + "\n" + content + t_close;
            }
        }
        if (!sys_buf.empty()) {
            out += t_open + "user\n" + sys_buf + t_close;
        }
        out += t_open + "model\n";
        if (v2_ && !enable_thinking) {
            out += "<|channel>thought\n<channel|>";
        }
        return out;
    }

private:
    bool v2_ = false;
};

// GLM-4.5 / GLM-4.5-Air (`glm4moe`) turn template:
//   [gMASK]<sop><|system|>\n...<|user|>\n...<|assistant|>\n<think></think>
// Matches upstream `unsloth/GLM-4.5-Air-GGUF` `tokenizer.chat_template` verbatim while
// preserving empty `<think></think>` on past assistant turns for 100% KV prefix reuse.
class Glm4ChatTemplate final : public IChatTemplate {
public:
    const char* name() const override { return "glm4"; }

    std::string format_messages(
        const std::vector<std::pair<std::string, std::string>>& msgs,
        bool enable_thinking = false) const override {
        static constexpr const char* kNoThink = "/nothink";
        auto ends_with_nothink = [](const std::string& s) -> bool {
            const size_t n = 8;
            return s.size() >= n && s.compare(s.size() - n, n, kNoThink) == 0;
        };

        std::string out = "[gMASK]<sop>";
        for (const auto& m : msgs) {
            if (m.first == "system") {
                out += "<|system|>\n" + m.second;
            } else if (m.first == "user") {
                out += "<|user|>\n" + m.second;
                if (!enable_thinking && !ends_with_nothink(m.second)) {
                    out += kNoThink;
                }
            } else if (m.first == "assistant") {
                if (!enable_thinking &&
                    m.second.rfind("<think>", 0) != 0 &&
                    m.second.find("</think>") == std::string::npos) {
                    // Turn 1 prompt ends verbatim at `<|assistant|>\n<think></think>` (no trailing `\n`);
                    // append `m.second` directly after `</think>` for 100% Turn 2+ KV prefix reuse.
                    out += "<|assistant|>\n<think></think>" + m.second;
                } else if (!m.second.empty() && m.second[0] == '\n') {
                    out += "<|assistant|>" + m.second;
                } else {
                    out += "<|assistant|>\n" + m.second;
                }
            } else if (m.first == "tool" || m.first == "observation") {
                out += "<|observation|>\n" + m.second;
            } else {
                out += "<|user|>\n" + m.second;
            }
        }
        out += "<|assistant|>";
        if (!enable_thinking) {
            out += "\n<think></think>";
        }
        return out;
    }
};

} // namespace orochi::cpu_moe
