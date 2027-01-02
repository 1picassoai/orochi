#pragma once
// cpu_chat_template.hpp — Strategy Pattern for Model Chat Prompt Formatting (OROCHI-CPU)
//
// Selected ONCE inside CpuMoeEngine::load() from GGUF architecture + vocab special tokens
// via detect_chat_template(). Eliminates chat formatting branches from server & scheduler layers.
//
// Pure C++17, zero engine dependencies (Level 0), -fno-rtti compliant.

#include <cctype>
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

// ChatML template (Qwen2 / Qwen3 / Qwen3.5 / Qwen3.6 / Qwen4-Exp `qwen4exp`)
// When supports_thinking=true (default), preserves exact empty `<think>\n\n</think>\n\n` prefix
// on past assistant turns for 100% KV/DeltaNet prefix reuse.
class ChatMlTemplate final : public IChatTemplate {
public:
    explicit ChatMlTemplate(bool supports_thinking = true)
        : supports_thinking_(supports_thinking) {}

    const char* name() const override { return supports_thinking_ ? "chatml" : "chatml_plain"; }
    bool supports_thinking() const { return supports_thinking_; }

    std::string format_messages(
        const std::vector<std::pair<std::string, std::string>>& msgs,
        bool enable_thinking = false) const override {
        std::string out;
        for (const auto& m : msgs) {
            // Keep historical assistant turns invariant to the current turn's `enable_thinking` toggle
            // so toggling Think: Off <-> On NEVER mutates earlier turns or invalidates the KV/DeltaNet prefix!
            if (supports_thinking_ && m.first == "assistant" &&
                m.second.rfind("<think>", 0) != 0) {
                out += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + m.second + "<|im_end|>\n";
            } else {
                out += "<|im_start|>" + m.first + "\n" + m.second + "<|im_end|>\n";
            }
        }
        out += "<|im_start|>assistant\n";
        if (supports_thinking_) {
            if (enable_thinking) out += "<think>\n";
            else                 out += "<think>\n\n</think>\n\n";
        }
        return out;
    }

private:
    bool supports_thinking_ = true;
};

// Meta Llama 3 / 3.1 / 3.2 / 3.3 Instruct template:
//   <|begin_of_text|><|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>
class Llama3ChatTemplate final : public IChatTemplate {
public:
    explicit Llama3ChatTemplate(bool emit_bos = true) : emit_bos_(emit_bos) {}

    const char* name() const override { return "llama3"; }
    bool emits_bos() const { return emit_bos_; }

    std::string format_messages(
        const std::vector<std::pair<std::string, std::string>>& msgs,
        bool enable_thinking = false) const override {
        (void)enable_thinking;
        std::string out;
        if (emit_bos_) out += "<|begin_of_text|>";
        for (const auto& m : msgs) {
            const std::string& role = (m.first == "tool") ? std::string("ipython") : m.first;
            out += "<|start_header_id|>" + role + "<|end_header_id|>\n\n" + m.second + "<|eot_id|>";
        }
        out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return out;
    }

private:
    bool emit_bos_ = true;
};

// Mistral / Mixtral Instruct template:
//   [INST] system\n\nuser [/INST]assistant</s>
class MistralChatTemplate final : public IChatTemplate {
public:
    const char* name() const override { return "mistral"; }

    std::string format_messages(
        const std::vector<std::pair<std::string, std::string>>& msgs,
        bool enable_thinking = false) const override {
        (void)enable_thinking;
        std::string out;
        std::string sys_buf;
        for (const auto& m : msgs) {
            if (m.first == "system") {
                if (!sys_buf.empty()) sys_buf += "\n\n";
                sys_buf += m.second;
            } else if (m.first == "assistant") {
                out += m.second + "</s>";
            } else {
                std::string content = m.second;
                if (!sys_buf.empty()) {
                    content = sys_buf + "\n\n" + content;
                    sys_buf.clear();
                }
                out += "[INST] " + content + " [/INST]";
            }
        }
        if (!sys_buf.empty()) {
            out += "[INST] " + sys_buf + " [/INST]";
        }
        return out;
    }
};

// Gemma 2/3/4 turn template (v1 `<start_of_turn>`/`<end_of_turn>` AND v2 `<|turn>`/`<turn|>` with `<|channel>thought`)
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

// Auto-select IChatTemplate from GGUF architecture string + vocab special token probe.
// Called ONCE inside CpuMoeEngine::load().
template <typename HasSpecialTokenFn>
static inline std::unique_ptr<IChatTemplate> detect_chat_template(
    const std::string& arch_raw,
    const HasSpecialTokenFn& has_special_token) {
    std::string a = arch_raw;
    for (char& c : a) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }

    // 1. Architecture-canonical families
    if (a == "gemma4" || a == "gemma3" || a == "gemma2" || a == "gemma") {
        return std::make_unique<Gemma4ChatTemplate>(has_special_token("<|turn>"));
    }
    if (a == "glm4moe" || a == "glm4" ||
        (has_special_token("[gMASK]") && has_special_token("<|user|>"))) {
        return std::make_unique<Glm4ChatTemplate>();
    }
    if (a == "qwen4exp" || a == "qwen35moe" || a == "qwen35" || a == "qwen3moe" || a == "qwen3") {
        return std::make_unique<ChatMlTemplate>(true);
    }
    if (a == "qwen2" || a == "qwen2moe") {
        return std::make_unique<ChatMlTemplate>(has_special_token("<think>"));
    }

    // 2. Special-token-driven detection (handles Llama-3, ChatML fine-tunes, Mistral, Phi, etc.)
    if (has_special_token("<|start_header_id|>") && has_special_token("<|eot_id|>")) {
        return std::make_unique<Llama3ChatTemplate>(has_special_token("<|begin_of_text|>"));
    }
    if (has_special_token("<|im_start|>") && has_special_token("<|im_end|>")) {
        return std::make_unique<ChatMlTemplate>(has_special_token("<think>"));
    }
    if (a == "mistral" || a == "mixtral" || a == "mistral3" || has_special_token("[INST]")) {
        return std::make_unique<MistralChatTemplate>();
    }
    if (a == "llama") {
        return std::make_unique<Llama3ChatTemplate>(true);
    }

    // 3. Universal fallback (ChatML)
    return std::make_unique<ChatMlTemplate>(has_special_token("<think>"));
}

} // namespace orochi::cpu_moe
