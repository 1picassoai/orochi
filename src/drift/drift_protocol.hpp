#pragma once
// drift_protocol.hpp — ONI Drift (Pacific Rim Two-Hemisphere Architecture)
// Typed protocol data structures, telemetry events, and high-signal Neural Pipe prompt builders.

#include "../server/compiler_sandbox.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <functional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace orochi::drift {

enum class DriftMode {
    FullDrift,
    FastDrift,
    LeftOnly,
    RightOnly
};

enum class DriftPhase {
    Idle,
    Blueprint,
    Synthesis,
    Verify,
    Audit,
    DriftSync,
    Complete,
    Cancelled,
    Error
};

inline const char* drift_mode_name(DriftMode m) {
    switch (m) {
        case DriftMode::FullDrift: return "full_drift";
        case DriftMode::FastDrift: return "fast_drift";
        case DriftMode::LeftOnly:  return "left_only";
        case DriftMode::RightOnly: return "right_only";
    }
    return "full_drift";
}

inline DriftMode parse_drift_mode(const std::string& s) {
    std::string low;
    low.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '-' || c == ' ') low.push_back('_');
        else low.push_back(static_cast<char>(std::tolower(c)));
    }
    if (low == "fast" || low == "fast_drift") return DriftMode::FastDrift;
    if (low == "left" || low == "left_only")  return DriftMode::LeftOnly;
    if (low == "right" || low == "right_only") return DriftMode::RightOnly;
    return DriftMode::FullDrift;
}

inline const char* drift_phase_name(DriftPhase p) {
    switch (p) {
        case DriftPhase::Idle:      return "idle";
        case DriftPhase::Blueprint: return "blueprint";
        case DriftPhase::Synthesis: return "synthesis";
        case DriftPhase::Verify:    return "verify";
        case DriftPhase::Audit:     return "audit";
        case DriftPhase::DriftSync: return "drift_sync";
        case DriftPhase::Complete:  return "complete";
        case DriftPhase::Cancelled: return "cancelled";
        case DriftPhase::Error:     return "error";
    }
    return "idle";
}

struct DriftStepTelemetry {
    DriftPhase phase = DriftPhase::Idle;
    std::string hemisphere; // "left", "right", "sandbox"
    int round = 0;
    int prompt_tokens = 0;
    int gen_tokens = 0;
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    double wall_ms = 0.0;
    std::string summary;
};

struct DriftEvent {
    DriftPhase phase = DriftPhase::Idle;
    std::string active_hemisphere; // "left", "right", "sandbox", ""
    std::string left_text;
    std::string right_text;
    std::string verify_badge;
    double left_tps = 0.0;
    double right_tps = 0.0;
    int round = 0;
    int max_rounds = 0;
    bool done = false;
};

struct DriftRequest {
    std::string user_prompt;
    DriftMode mode = DriftMode::FullDrift;
    int max_sync_rounds = 6;
    int left_max_tokens = 2560;
    int right_max_tokens = 6144;
    float left_temp = 0.10f;
    float right_temp = 0.0f;
    bool enable_verify = true;
    std::atomic<bool>* cancel_req = nullptr;
    std::function<void(const DriftEvent&)> on_event;
};

struct DriftResponse {
    std::string final_answer;
    std::string blueprint_text;
    std::string audit_notes;
    bool compiled_ok = false;
    bool tests_ok = false;
    int tests_passed = 0;
    int tests_failed = 0;
    std::string verify_badge;
    std::string verify_engine;
    std::string remaining_error;
    double left_vram_gib = 0.0;
    double right_vram_gib = 0.0;
    double left_avg_tps = 0.0;
    double right_avg_tps = 0.0;
    double total_wall_ms = 0.0;
    int sync_rounds_used = 0;
    bool cancelled = false;
    std::vector<DriftStepTelemetry> trace;
};

namespace detail {

inline std::string clip_diagnostic_output(const std::string& raw, size_t max_chars = 3600) {
    if (raw.size() <= max_chars) return raw;
    const size_t head = (max_chars * 3) / 5;
    const size_t tail = max_chars - head;
    return raw.substr(0, head) + "\n... [output truncated] ...\n" + raw.substr(raw.size() - tail);
}

// Extract primary verifiable code block (if fenced) and prefix every line with exact 1-based line numbers
// matching the exact file lines reported by rustc / tsc / python3 / g++!
inline std::string number_code_lines(const std::string& code_md) {
    std::string src = code_md;
    auto blocks = orochi::extract_code_blocks(code_md);
    if (!blocks.empty()) {
        const auto* best = &blocks[0];
        for (const auto& b : blocks) {
            if (b.code.size() > best->code.size()) best = &b;
        }
        src = best->code;
    }
    std::ostringstream oss;
    size_t pos = 0;
    int line_no = 1;
    char lbuf[16];
    while (pos < src.size()) {
        size_t nl = src.find('\n', pos);
        std::string line = (nl == std::string::npos) ? src.substr(pos) : src.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::snprintf(lbuf, sizeof(lbuf), "%4d | ", line_no++);
        oss << lbuf << line << "\n";
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return oss.str();
}

struct DriftPatchHunk {
    std::string search;
    std::string replace;
};

// Parse one or more surgical SEARCH/REPLACE hunks emitted by Right Hemisphere:
//   <<<SEARCH
//   exact lines from current code
// Parse surgical SEARCH/REPLACE hunks in EITHER format:
//   Format A (Aider standard, native to Qwen2.5-Coder):
//     <<<<<<< SEARCH
//     exact existing lines
//     =======
//     replacement lines
//     >>>>>>> REPLACE
//   Format B (compact):
//     <<<SEARCH
//     exact existing lines
//     ===REPLACE
//     replacement lines
//     >>>
inline std::vector<DriftPatchHunk> parse_drift_patch_hunks(const std::string& text) {
    std::vector<DriftPatchHunk> hunks;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t s1 = text.find("<<<<<<< SEARCH", pos);
        size_t s2 = text.find("<<<SEARCH", pos);
        size_t s = std::string::npos;
        bool aider = false;
        if (s1 != std::string::npos && (s2 == std::string::npos || s1 <= s2)) {
            s = s1;
            aider = true;
        } else if (s2 != std::string::npos) {
            s = s2;
            aider = false;
        } else {
            break;
        }

        size_t s_nl = text.find('\n', s);
        if (s_nl == std::string::npos) break;

        size_t sep = std::string::npos;
        if (aider) {
            sep = text.find("\n=======", s_nl);
            if (sep == std::string::npos) sep = text.find("\n===REPLACE", s_nl);
        } else {
            sep = text.find("\n===REPLACE", s_nl);
            if (sep == std::string::npos) sep = text.find("\n=======", s_nl);
        }
        if (sep == std::string::npos) break;

        size_t r_nl = text.find('\n', sep + 1);
        if (r_nl == std::string::npos) break;

        size_t end = std::string::npos;
        size_t end_marker_len = 4;
        if (aider) {
            size_t e1 = text.find("\n>>>>>>> REPLACE", r_nl);
            size_t e2 = text.find("\n>>>>>>>", r_nl);
            size_t e3 = text.find("\n>>>", r_nl);
            if (e1 != std::string::npos && (e2 == std::string::npos || e1 <= e2)) { end = e1; end_marker_len = 16; }
            else if (e2 != std::string::npos) { end = e2; end_marker_len = 8; }
            else if (e3 != std::string::npos) { end = e3; end_marker_len = 4; }
        } else {
            size_t e1 = text.find("\n>>>", r_nl);
            size_t e2 = text.find("\n>>>>>>> REPLACE", r_nl);
            if (e1 != std::string::npos && (e2 == std::string::npos || e1 <= e2)) { end = e1; end_marker_len = 4; }
            else if (e2 != std::string::npos) { end = e2; end_marker_len = 16; }
        }
        if (end == std::string::npos) {
            // Allow empty replacement (= pure deletion) immediately after separator newline
            if (text.compare(r_nl + 1, 7, ">>>>>>>") == 0) {
                end = r_nl; end_marker_len = 8;
            } else if (text.compare(r_nl + 1, 3, ">>>") == 0) {
                end = r_nl; end_marker_len = 4;
            } else {
                break;
            }
        }
        DriftPatchHunk h;
        h.search = text.substr(s_nl + 1, sep - (s_nl + 1));
        if (end >= r_nl + 1) {
            h.replace = text.substr(r_nl + 1, end - (r_nl + 1));
        }
        // Strip trailing CR on CRLF lines + accidental `  42 | ` line-number prefixes copied from numbered listings
        auto sanitize_hunk = [](std::string& x) {
            std::string o;
            o.reserve(x.size());
            size_t i = 0;
            while (i < x.size()) {
                size_t nl = x.find('\n', i);
                std::string ln = (nl == std::string::npos) ? x.substr(i) : x.substr(i, nl - i);
                if (!ln.empty() && ln.back() == '\r') ln.pop_back();
                // Check for optional spaces + digits + " | " (or " |")
                size_t p = 0;
                while (p < ln.size() && ln[p] == ' ') ++p;
                size_t d0 = p;
                while (p < ln.size() && std::isdigit(static_cast<unsigned char>(ln[p]))) ++p;
                if (p > d0 && p + 2 <= ln.size() && ln[p] == ' ' && ln[p + 1] == '|') {
                    size_t cut = p + 2;
                    if (cut < ln.size() && ln[cut] == ' ') ++cut;
                    ln.erase(0, cut);
                }
                o += ln;
                if (nl != std::string::npos) o.push_back('\n');
                if (nl == std::string::npos) break;
                i = nl + 1;
            }
            x.swap(o);
        };
        sanitize_hunk(h.search);
        sanitize_hunk(h.replace);
        if (!h.search.empty()) {
            hunks.push_back(std::move(h));
        }
        pos = end + end_marker_len;
    }
    return hunks;
}

inline std::vector<std::string> split_lines_exact(const std::string& s) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t nl = s.find('\n', pos);
        if (nl == std::string::npos) {
            out.push_back(s.substr(pos));
            break;
        }
        out.push_back(s.substr(pos, nl - pos));
        pos = nl + 1;
        if (pos == s.size()) break;
    }
    return out;
}

inline std::string trim_ws_line(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

// Apply surgical SEARCH/REPLACE hunks to the primary fenced code block of `current_code_md`.
// Preserves 100% of untouched lines (zero full-rewrite drift!).
// Returns true and writes updated markdown to `out_code_md` if >= 1 hunk applied cleanly.
inline bool apply_drift_patches(
    const std::string& current_code_md,
    const std::string& patch_response,
    std::string& out_code_md,
    int* out_applied = nullptr) {
    if (out_applied) *out_applied = 0;
    auto hunks = parse_drift_patch_hunks(patch_response);
    if (hunks.empty()) return false;

    auto blocks = orochi::extract_code_blocks(current_code_md);
    if (blocks.empty()) return false;
    const auto* best = &blocks[0];
    for (const auto& b : blocks) {
        if (b.code.size() > best->code.size()) best = &b;
    }

    std::string src = best->code;
    int applied = 0;

    for (const auto& h : hunks) {
        // 1. Exact substring match (fast path)
        size_t p = src.find(h.search);
        if (p != std::string::npos) {
            src.replace(p, h.search.size(), h.replace);
            ++applied;
            continue;
        }
        // 2. Indentation-tolerant line-sequence match (handles slight leading-space drift cleanly)
        auto src_lines = split_lines_exact(src);
        auto pat_lines = split_lines_exact(h.search);
        if (pat_lines.empty() || pat_lines.size() > src_lines.size()) continue;
        bool matched = false;
        for (size_t i = 0; i + pat_lines.size() <= src_lines.size(); ++i) {
            bool ok = true;
            for (size_t j = 0; j < pat_lines.size(); ++j) {
                if (trim_ws_line(src_lines[i + j]) != trim_ws_line(pat_lines[j])) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                auto rep_lines = split_lines_exact(h.replace);
                // Preserve exact base indentation from matched source block (crucial for Python & nested blocks!)
                auto lead_ws = [](const std::string& ln) -> size_t {
                    size_t k = 0;
                    while (k < ln.size() && (ln[k] == ' ' || ln[k] == '\t')) ++k;
                    return k;
                };
                size_t src_ws = 0, pat_ws = 0;
                bool found_anchor = false;
                for (size_t j = 0; j < pat_lines.size(); ++j) {
                    if (!trim_ws_line(src_lines[i + j]).empty()) {
                        src_ws = lead_ws(src_lines[i + j]);
                        pat_ws = lead_ws(pat_lines[j]);
                        found_anchor = true;
                        break;
                    }
                }
                const int indent_delta = found_anchor ? (static_cast<int>(src_ws) - static_cast<int>(pat_ws)) : 0;
                if (indent_delta != 0) {
                    for (auto& rl : rep_lines) {
                        if (trim_ws_line(rl).empty()) continue;
                        if (indent_delta > 0) {
                            rl.insert(0, static_cast<size_t>(indent_delta), ' ');
                        } else {
                            size_t strip_n = std::min(static_cast<size_t>(-indent_delta), lead_ws(rl));
                            rl.erase(0, strip_n);
                        }
                    }
                }
                std::vector<std::string> merged;
                merged.reserve(src_lines.size() - pat_lines.size() + rep_lines.size());
                for (size_t k = 0; k < i; ++k) merged.push_back(src_lines[k]);
                for (const auto& rl : rep_lines) merged.push_back(rl);
                for (size_t k = i + pat_lines.size(); k < src_lines.size(); ++k) merged.push_back(src_lines[k]);
                std::string rebuilt;
                rebuilt.reserve(src.size() + h.replace.size());
                for (size_t k = 0; k < merged.size(); ++k) {
                    rebuilt += merged[k];
                    if (k + 1 < merged.size()) rebuilt.push_back('\n');
                }
                if (!src.empty() && src.back() == '\n' && (rebuilt.empty() || rebuilt.back() != '\n')) {
                    rebuilt.push_back('\n');
                }
                src.swap(rebuilt);
                ++applied;
                matched = true;
                break;
            }
        }
        (void)matched;
    }

    if (applied == 0) return false;
    if (out_applied) *out_applied = applied;

    // Splice patched code cleanly back into the exact fenced block span
    std::string patched = src;
    if (!patched.empty() && patched.back() != '\n') patched.push_back('\n');
    out_code_md = current_code_md.substr(0, best->body_start) + patched + current_code_md.substr(best->body_end);
    return true;
}

inline std::string to_lower_copy(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

inline bool has_word(const std::string& low, const char* word) {
    const size_t wlen = std::strlen(word);
    if (wlen == 0 || low.size() < wlen) return false;
    size_t pos = 0;
    while ((pos = low.find(word, pos)) != std::string::npos) {
        bool left_ok = (pos == 0) || !std::isalnum(static_cast<unsigned char>(low[pos - 1]));
        bool right_ok = (pos + wlen >= low.size()) || !std::isalnum(static_cast<unsigned char>(low[pos + wlen]));
        if (left_ok && right_ok) return true;
        pos += 1;
    }
    return false;
}

} // namespace detail

// Lightweight classifier: returns true for coding, implementation, debugging, architecture, or
// technical specification prompts; false for pure conversational greetings / short trivia so
// simple chat skips blueprint + compiler overhead in FullDrift.
inline bool is_coding_or_engineering_prompt(const std::string& prompt) {
    std::string trimmed;
    {
        size_t a = 0, b = prompt.size();
        while (a < b && std::isspace(static_cast<unsigned char>(prompt[a]))) ++a;
        while (b > a && std::isspace(static_cast<unsigned char>(prompt[b - 1]))) --b;
        trimmed = prompt.substr(a, b - a);
    }
    if (trimmed.empty()) return false;

    // Immediate code-structure signals
    if (prompt.find("```") != std::string::npos ||
        prompt.find("#include") != std::string::npos ||
        prompt.find("#[test]") != std::string::npos ||
        prompt.find("#[derive") != std::string::npos ||
        prompt.find("fn ") != std::string::npos ||
        prompt.find("impl ") != std::string::npos ||
        prompt.find("def ") != std::string::npos ||
        prompt.find("class ") != std::string::npos ||
        prompt.find("struct ") != std::string::npos ||
        prompt.find("interface ") != std::string::npos ||
        prompt.find("template<") != std::string::npos ||
        prompt.find("->") != std::string::npos ||
        prompt.find("::") != std::string::npos) {
        return true;
    }

    const std::string low = detail::to_lower_copy(trimmed);

    // Language / stack / engineering nouns & verbs
    static const char* kKeywords[] = {
        "implement", "implementation", "code", "coding", "program", "script",
        "function", "method", "module", "library", "crate", "package", "compiler",
        "debug", "refactor", "optimize", "benchmark", "unit test", "tests", "test suite",
        "algorithm", "data structure", "parser", "lexer", "ast", "runtime", "kernel",
        "shader", "vulkan", "cuda", "simd", "lock-free", "mutex", "atomic", "concurrency",
        "async", "tokio", "socket", "http", "json", "regex", "sql", "database",
        "scheduler", "limiter", "rate limiter", "ring buffer", "lru", "cache", "trie",
        "b-tree", "btree", "heap", "graph", "dijkstra", "hashmap", "allocator", "arena",
        "rust", "python", "typescript", "javascript", "cpp", "c++", "golang", "swift",
        "java", "kotlin", "scala", "zig", "haskell", "ocaml", "bash", "shell",
        "react", "tsx", "html", "css", "api", "cli", "sdk", "dockerfile", "makefile",
        "signature", "invariant", "overflow", "thread-safe", "deterministic", "serde"
    };
    for (const char* kw : kKeywords) {
        if (detail::has_word(low, kw)) return true;
    }

    // Check for action verbs paired with build/spec phrasing ("write a ...", "build a ...", "fix the ...")
    if ((low.find("write a ") != std::string::npos ||
         low.find("build a ") != std::string::npos ||
         low.find("create a ") != std::string::npos ||
         low.find("design a ") != std::string::npos ||
         low.find("fix the ") != std::string::npos ||
         low.find("fix this ") != std::string::npos) &&
        trimmed.size() >= 28) {
        // Exclude pure prose creative writing requests
        if (!detail::has_word(low, "poem") &&
            !detail::has_word(low, "story") &&
            !detail::has_word(low, "essay") &&
            !detail::has_word(low, "haiku") &&
            !detail::has_word(low, "joke") &&
            !detail::has_word(low, "email") &&
            !detail::has_word(low, "letter")) {
            return true;
        }
    }

    // Multi-line technical specification with bulleted/numbered requirements
    size_t newlines = 0;
    size_t list_lines = 0;
    for (size_t i = 0; i < trimmed.size(); ++i) {
        if (trimmed[i] == '\n') {
            ++newlines;
            size_t j = i + 1;
            while (j < trimmed.size() && (trimmed[j] == ' ' || trimmed[j] == '\t')) ++j;
            if (j < trimmed.size() && (trimmed[j] == '-' || trimmed[j] == '*' ||
                (std::isdigit(static_cast<unsigned char>(trimmed[j])) && j + 1 < trimmed.size() &&
                 (trimmed[j + 1] == '.' || trimmed[j + 1] == ')')))) {
                ++list_lines;
            }
        }
    }
    if (newlines >= 4 && list_lines >= 3 && trimmed.size() >= 220) {
        return true;
    }

    return false;
}

// Left Hemisphere (Reasoning Architect) — Tight Engineering Blueprint (<= 450 words)
inline std::string build_left_blueprint_prompt(const std::string& user_prompt) {
    std::ostringstream oss;
    oss << "You are the Left Hemisphere (Reasoning Architect) in a two-model engineering system.\n"
        << "Produce a TIGHT, CONCISE Engineering Blueprint for the Specialist Coder (strictly <= 350 words).\n"
        << "Do NOT write code blocks, stub `impl` bodies, or filler prose — use short bullet points ONLY.\n"
        << "Output exactly these 3 numbered sections:\n\n"
        << "1. PUBLIC API & TYPES:\n"
        << "   - Copy EVERY exported struct/class/enum/error type, derive/trait (`Copy`, `Clone`, `Debug`, `PartialEq`, `Eq`), field name, and method signature VERBATIM from USER SPECIFICATION.\n"
        << "2. INTERNAL DATA STRUCTURES & INVARIANTS:\n"
        << "   - Specify the exact minimal internal data structures and per-item fields (e.g., HashMap/dict entries, per-item last-touch timestamp, FIFO sequence counter, heap/queue) required so NO invariant is missed.\n"
        << "   - Checked/widened arithmetic (e.g., `u128` / `BigInt` / `Number.MAX_SAFE_INTEGER`) so overflow returns an error WITHOUT mutating state.\n"
        << "   - When an explicit/monotonic clock parameter or advance method is specified, track time strictly as an integer field (NEVER wall-clock `Instant::now()` / `Date.now()` / `time.time()`).\n"
        << "   - Passive clock/tick advances MUST NOT touch/reset idle or last-access timestamps.\n"
        << "   - Exact boundary inequalities (`>=` vs `>`, zero/empty/max inputs) and exact fractional/remainder accumulation without precision loss.\n"
        << "   - Any concurrency, ordering, or cleanup invariants implied by the spec.\n"
        << "3. UNIT TEST CHECKLIST (8-12 FOCUSED TESTS):\n"
        << "   - List 8 to 12 concise, distinct, high-signal unit test cases covering happy paths and every trap above.\n"
        << "   - Explicitly FORBID repetitive numbered test loops or copy-pasted boilerplate tests.\n\n"
        << "USER SPECIFICATION:\n"
        << user_prompt << "\n";
    return oss.str();
}

// Right Hemisphere (Specialist Coder) — Complete single-file synthesis from spec + locked Blueprint
inline std::string build_right_synthesis_prompt(
    const std::string& user_prompt,
    const std::string& blueprint) {
    std::ostringstream oss;
    oss << "You are the Right Hemisphere (Specialist Coder). Implement the user specification below while strictly following every signature, invariant, and edge-case requirement in the locked Engineering Blueprint.\n\n"
        << "RULES:\n"
        << "- Output ONE complete, self-contained, zero-placeholder, zero-truncation source file inside a SINGLE fenced code block with the appropriate language tag.\n"
        << "- Follow every public type, derive/trait, error variant, and invariant from the Blueprint exactly.\n"
        << "- Include the 8-12 concise, non-repetitive unit tests from the Blueprint inside the same file (never emit repetitive test loops or ellipsis comments like `// ...`).\n"
        << "- Keep prose outside the code block minimal (0-2 lines).\n\n"
        << "USER SPECIFICATION:\n"
        << user_prompt << "\n\n"
        << "LOCKED ENGINEERING BLUEPRINT:\n"
        << blueprint << "\n";
    return oss.str();
}

// Left Hemisphere (Surgical Diagnosis on Failure OR Fast Adversarial Spec Audit on Pass)
inline std::string build_left_audit_prompt(
    const std::string& user_prompt,
    const std::string& blueprint,
    const std::string& current_code,
    const orochi::CompileReport& compile_report) {
    std::ostringstream oss;
    const bool passing = (compile_report.compiled_ok && compile_report.tests_ok);
    const std::string numbered = detail::number_code_lines(current_code);

    if (!passing) {
        oss << "You are the Left Hemisphere (Reasoning Architect). The sandbox compiler/test runner FAILED.\n"
            << "Look up EVERY failing line number in NUMBERED SOURCE CODE below, diagnose the EXACT root cause, and emit a COMPACT NUMBERED FIX LIST (strictly <= 220 words) for the Right Hemisphere coder.\n\n"
            << "STRICT RULES:\n"
            << "- NEVER rewrite the whole file or emit fenced code blocks longer than 5 lines!\n"
            << "- Output ONLY compact numbered bullets (`1. Line N: <bug> -> replace <old expr> with <new expr>`).\n"
            << "- Quote the EXACT line number and offending expression from NUMBERED SOURCE CODE.\n"
            << "- When a test fails an assertion, trace BACKWARD into the called method in NUMBERED SOURCE CODE and fix the root cause (wrong initial value, wrong formula, missing state update, or wrong test expectation).\n"
            << "- Check for state-mutation bugs (forgetting to store updates, mutating on error, or clobbering idle timestamps on clock ticks).\n"
            << "- Explicitly preserve all passing logic and tests.\n\n"
            << "SANDBOX ENGINE: " << (compile_report.engine.empty() ? "unknown" : compile_report.engine)
            << " | compiled_ok=" << (compile_report.compiled_ok ? "true" : "false")
            << " | tests_passed=" << compile_report.tests_passed
            << " | tests_failed=" << compile_report.tests_failed << "\n"
            << "COMPILER / TEST OUTPUT:\n"
            << detail::clip_diagnostic_output(compile_report.raw_output) << "\n\n"
            << "USER SPECIFICATION:\n"
            << user_prompt << "\n\n"
            << "NUMBERED SOURCE CODE (exact line numbers matching compiler output):\n"
            << numbered << "\n";
    } else {
        oss << "You are the Left Hemisphere (Adversarial Spec Auditor).\n"
            << "The implementation compiled and passed " << compile_report.tests_passed
            << " sandbox tests (" << (compile_report.engine.empty() ? "sandbox" : compile_report.engine) << ").\n"
            << "Perform ONE fast, strict behavioral audit comparing NUMBERED SOURCE CODE against USER SPECIFICATION.\n\n"
            << "Check ONLY for REAL behavioral bugs or missed spec invariants — NEVER style nitpicks:\n"
            << "- Does any passive clock/tick method accidentally mutate idle/last-touch timestamps?\n"
            << "- Does any arithmetic overflow or error path mutate state before returning an error?\n"
            << "- Are boundary inequalities (`>=` vs `>`), fractional remainders, and edge cases exact?\n"
            << "- Was any core spec requirement silently skipped or only trivially tested?\n\n"
            << "OUTPUT FORMAT:\n"
            << "- If there are NO real behavioral bugs and the implementation satisfies the spec cleanly, reply with ONLY the single word:\n"
            << "APPROVED\n"
            << "- If one or more REAL bugs exist, emit a concise numbered SURGICAL FIX DIRECTIVE (<= 300 words) quoting the exact line numbers to fix + 1-2 targeted regression tests.\n\n"
            << "USER SPECIFICATION:\n"
            << user_prompt << "\n\n"
            << "LOCKED BLUEPRINT:\n"
            << blueprint << "\n\n"
            << "NUMBERED SOURCE CODE:\n"
            << numbered << "\n";
    }
    return oss.str();
}

// Right Hemisphere (Surgical Patch Applier — emits compact SEARCH/REPLACE hunks for 5x speed & ZERO rewrite drift!)
inline std::string build_right_patch_prompt(
    const std::string& user_prompt,
    const std::string& current_code,
    const std::string& fix_directive,
    const orochi::CompileReport* compile_report = nullptr) {
    std::ostringstream oss;
    oss << "You are the Right Hemisphere (Specialist Coder). Fix ALL reported errors in NUMBERED SOURCE CODE using SURGICAL SEARCH/REPLACE blocks.\n\n"
        << "OUTPUT FORMAT (emit 1 to 6 blocks, NOTHING else — NEVER rewrite untouched functions or wrap blocks in prose):\n"
        << "<<<<<<< SEARCH\n"
        << "exact existing lines copied verbatim WITHOUT line-number prefixes\n"
        << "=======\n"
        << "exact corrected lines WITHOUT line-number prefixes\n"
        << ">>>>>>> REPLACE\n\n"
        << "RULES:\n"
        << "- Verify each item in Left's FIX DIRECTIVE directly against the GROUND-TRUTH COMPILER / TEST OUTPUT and NUMBERED SOURCE CODE.\n"
        << "- Never include line numbers (`  12 | `) inside SEARCH or REPLACE.\n"
        << "- Include 2-3 surrounding context lines so every SEARCH block matches uniquely.\n"
        << "- Touch ONLY the broken lines/functions/tests — preserve 100% of passing code.\n\n"
        << "ORIGINAL SPEC:\n"
        << user_prompt << "\n\n";
    if (compile_report && !compile_report->raw_output.empty()) {
        oss << "GROUND-TRUTH COMPILER / TEST OUTPUT ("
            << (compile_report->engine.empty() ? "sandbox" : compile_report->engine)
            << ", compiled_ok=" << (compile_report->compiled_ok ? "true" : "false")
            << ", passed=" << compile_report->tests_passed
            << ", failed=" << compile_report->tests_failed << "):\n"
            << detail::clip_diagnostic_output(compile_report->raw_output, 2400) << "\n\n";
    }
    oss << "LEFT HEMISPHERE SURGICAL FIX DIRECTIVE:\n"
        << fix_directive << "\n\n"
        << "NUMBERED SOURCE CODE:\n"
        << detail::number_code_lines(current_code) << "\n";
    return oss.str();
}

// Checks whether Left's stripped Adversarial Spec Audit returned APPROVED
inline bool is_audit_approved(const std::string& audit_text) {
    size_t a = 0, b = audit_text.size();
    while (a < b && std::isspace(static_cast<unsigned char>(audit_text[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(audit_text[b - 1]))) --b;
    if (a >= b) return false;

    std::string clean = audit_text.substr(a, b - a);
    // Strip optional leading markdown bold/backticks
    while (!clean.empty() && (clean.front() == '*' || clean.front() == '`' || clean.front() == '#')) {
        clean.erase(clean.begin());
        while (!clean.empty() && std::isspace(static_cast<unsigned char>(clean.front()))) clean.erase(clean.begin());
    }
    std::string low = detail::to_lower_copy(clean);
    if (low.rfind("approved", 0) != 0) return false;
    // Ensure it's not "approved with fixes: 1. ..."
    if (low.size() == 8) return true;
    char next = low[8];
    if (next == '.' || next == '!' || next == '*' || next == '`' || next == '\n' || next == '\r' || next == ' ') {
        if (low.find("1.") == std::string::npos &&
            low.find("fix directive") == std::string::npos &&
            low.find("bug") == std::string::npos) {
            return true;
        }
    }
    return false;
}

} // namespace orochi::drift
