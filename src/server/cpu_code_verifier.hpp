#pragma once
// cpu_code_verifier.hpp — GoF Strategy Interface + Adapters for Compiler Sandbox & Auto-Patch Loop
//
// Architectural Level 8 header (strictly below cpu_moe_server.hpp Level 9 and run_cpu_moe.cpp Level 10).
// Pure C++17, -fno-rtti compliant, ZERO std::getenv() calls (configuration injected via DI).

#include "engine/cpu_runtime_config.hpp"
#include "server/patch_loop.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace orochi::cpu_moe {

struct CodeVerifyRequest {
    std::string              reply_text;
    std::string              user_prompt;
    int                      max_patches = 3;
    float                    retry_temp  = 0.25f;
    bool                     stateful_kv_history = false;
    const std::atomic<bool>* cancel      = nullptr;
};

struct CodeVerifyResult {
    std::string            final_text;
    orochi::PatchLoopStats stats;
    bool                   modified = false;
};

// ============================================================================
// Pure Abstract GoF Strategy Interface (once-per-request coarse boundary)
// ============================================================================
class ICodeVerifier {
public:
    virtual ~ICodeVerifier() = default;
    virtual bool is_enabled() const = 0;
    virtual const char* strategy_name() const = 0;
    virtual CodeVerifyResult verify_and_patch(
        const CodeVerifyRequest& req,
        orochi::PatchGenerateFn generate_fn,
        orochi::PatchStatusFn status_fn) = 0;
};

// ============================================================================
// Concrete Strategy: Compiler Sandbox + Surgical Auto-Patch Loop Adapter
// ============================================================================
class CompilerPatchVerifier final : public ICodeVerifier {
public:
    explicit CompilerPatchVerifier(orochi::PatchLoopConfig base_cfg = {})
        : base_cfg_(base_cfg) {
        base_cfg_.enabled = true;
    }

    bool is_enabled() const override { return true; }
    const char* strategy_name() const override { return "compiler_patch"; }

    CodeVerifyResult verify_and_patch(
        const CodeVerifyRequest& req,
        orochi::PatchGenerateFn generate_fn,
        orochi::PatchStatusFn status_fn) override {
        CodeVerifyResult out;
        out.final_text = req.reply_text;

        if (req.reply_text.find("```") == std::string::npos &&
            req.reply_text.find("~~~") == std::string::npos) {
            return out;
        }

        orochi::PatchLoopConfig cfg = base_cfg_;
        cfg.enabled = true;
        if (req.max_patches >= 0) {
            cfg.max_total_patches = std::clamp(req.max_patches, 0, 8);
        }
        if (req.retry_temp >= 0.0f) {
            cfg.retry_temp = req.retry_temp;
        }
        cfg.stateful_kv_history = req.stateful_kv_history;

        auto plr = orochi::run_compiler_patch_loop(
            req.reply_text,
            req.user_prompt,
            cfg,
            generate_fn,
            status_fn,
            req.cancel);

        out.modified = (plr.final_text != req.reply_text);
        out.final_text = std::move(plr.final_text);
        out.stats = std::move(plr.stats);
        return out;
    }

private:
    orochi::PatchLoopConfig base_cfg_;
};

// ============================================================================
// GoF Null Object Strategy (injected when --no-verify is set)
// ============================================================================
class NullCodeVerifier final : public ICodeVerifier {
public:
    bool is_enabled() const override { return false; }
    const char* strategy_name() const override { return "null"; }

    CodeVerifyResult verify_and_patch(
        const CodeVerifyRequest& req,
        orochi::PatchGenerateFn /*generate_fn*/,
        orochi::PatchStatusFn /*status_fn*/) override {
        CodeVerifyResult out;
        out.final_text = req.reply_text;
        out.modified = false;
        return out;
    }
};

// ============================================================================
// Shared Helpers (Prompt Extraction, Think Splitting, JSON Summary Formatting)
// ============================================================================
inline std::string extract_last_user_prompt(
    const std::vector<std::pair<std::string, std::string>>& msgs) {
    for (auto it = msgs.rbegin(); it != msgs.rend(); ++it) {
        if (it->first == "user") return it->second;
    }
    return msgs.empty() ? std::string() : msgs.back().second;
}

inline void split_think_prefix_cpu(
    const std::string& raw,
    std::string& think_prefix,
    std::string& ans_only) {
    static const char* const kMarkers[] = {
        "<|eom|><|start|>assistant to=user<|message|>",
        "<|eot|><|start|>assistant to=user<|message|>",
        "<channel|>",
        "</think>"
    };
    for (const char* m : kMarkers) {
        size_t pos = raw.find(m);
        if (pos != std::string::npos) {
            size_t cut = pos + std::strlen(m);
            think_prefix = raw.substr(0, cut);
            ans_only = raw.substr(cut);
            return;
        }
    }
    think_prefix.clear();
    ans_only = raw;
}

inline std::string verify_json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            case '\b': o += "\\b";  break;
            case '\f': o += "\\f";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    o += buf;
                } else {
                    o.push_back(static_cast<char>(c));
                }
        }
    }
    return o;
}

inline std::string build_verify_summary_json(
    const orochi::PatchLoopStats& st,
    bool modified = false) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "{\"ran\":%s,\"compiled_ok\":%s,\"tests_ok\":%s,\"modified\":%s,"
        "\"compile_attempts\":%d,\"patches_applied\":%d,\"repeat_loops_caught\":%d,"
        "\"rollbacks\":%d,\"restored_best\":%s,\"tests_passed\":%d,\"tests_failed\":%d,"
        "\"wall_ms\":%.1f,\"engine\":\"",
        st.ran ? "true" : "false",
        st.compiled_ok ? "true" : "false",
        st.tests_ok ? "true" : "false",
        modified ? "true" : "false",
        st.compile_attempts,
        st.patches_applied,
        st.repeat_loops_caught,
        st.rollbacks,
        st.restored_best ? "true" : "false",
        st.tests_passed,
        st.tests_failed,
        st.wall_ms);
    std::string out(buf);
    out += verify_json_escape(st.engine);
    out += "\",\"mode\":\"";
    out += (st.patches_applied > 0 ? "autopatch" : "dialback");
    out += "\",\"badge\":\"";
    out += verify_json_escape(st.badge);
    out += "\",\"remaining_error\":\"";
    out += verify_json_escape(st.remaining_error);
    out += "\",\"issues\":[";
    for (size_t i = 0; i < st.issues.size(); ++i) {
        if (i > 0) out += ",";
        out += "\"";
        out += verify_json_escape(st.issues[i]);
        out += "\"";
    }
    out += "]}";
    return out;
}

inline std::unique_ptr<ICodeVerifier> create_code_verifier(const CpuRuntimeConfig& cfg) {
    if (cfg.verify_disabled) {
        return std::make_unique<NullCodeVerifier>();
    }
    orochi::PatchLoopConfig pcfg;
    pcfg.enabled = true;
    pcfg.max_total_patches = std::clamp(cfg.verify_max_patches, 0, 8);
    pcfg.max_retries_per_error = 2;        // 1 initial + max 1 retry on identical error
    pcfg.max_syntax_attempts_per_line = 2; // 1 initial + max 1 retry on same-line syntax circle
    pcfg.retry_temp = cfg.verify_retry_temp;
    pcfg.max_patch_tokens = 6144;
    return std::make_unique<CompilerPatchVerifier>(pcfg);
}

} // namespace orochi::cpu_moe
