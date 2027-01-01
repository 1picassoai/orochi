#pragma once

#include "compiler_sandbox.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <functional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orochi {

struct PatchLoopConfig {
    bool  enabled = true;
    int   max_retries_per_error = 2;       // 1 initial attempt + max 1 retry on identical error
    int   max_syntax_attempts_per_line = 2; // 1 initial attempt + max 1 retry on same-line syntax/delimiter error
    int   max_total_patches = 3;           // STRICT hard cap of N total patch attempts (default 3)
    int   context_radius_lines = 10;
    float retry_temp = 0.25f;
    int   max_patch_tokens = 6144;         // Full-file/multi-file safe patch token budget (window mode <= 512)
    int   full_file_max_lines = 320;       // Files <= 320 lines use full-file safe patch mode; larger use line window
    bool  stateful_kv_history = false;     // Caller preserves multi-turn KV history across patch attempts (delta turns!)
};

struct PatchLoopStats {
    bool   ran = false;
    bool   compiled_ok = false;
    bool   tests_ok = false;
    int    compile_attempts = 0;
    int    patches_applied = 0;
    int    repeat_loops_caught = 0;
    int    rollbacks = 0;
    bool   restored_best = false;
    int    tests_passed = 0;
    int    tests_failed = 0;
    double wall_ms = 0.0;
    std::string engine;
    std::string badge;
    std::string remaining_error;
    std::vector<std::string> issues;       // Structured top-N exact failure/error lines dialed back to agent/UI
};

struct PatchLoopResult {
    std::string    final_text;
    PatchLoopStats stats;
};

using PatchGenerateFn = std::function<std::string(const std::string&, float, int)>;
using PatchStatusFn   = std::function<void(const std::string& status_msg)>;

namespace patch_detail {

struct LineBuffer {
    std::vector<std::string> lines;
    bool trailing_newline = true;
};

inline LineBuffer split_code_lines(const std::string& code) {
    LineBuffer lb;
    lb.trailing_newline = (!code.empty() && code.back() == '\n');
    size_t start = 0;
    while (start < code.size()) {
        size_t nl = code.find('\n', start);
        if (nl == std::string::npos) {
            std::string line = code.substr(start);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            lb.lines.push_back(std::move(line));
            break;
        }
        std::string line = code.substr(start, nl - start);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lb.lines.push_back(std::move(line));
        start = nl + 1;
    }
    return lb;
}

inline std::string join_code_lines(const LineBuffer& lb) {
    std::string out;
    for (size_t i = 0; i < lb.lines.size(); ++i) {
        out += lb.lines[i];
        if (i + 1 < lb.lines.size() || lb.trailing_newline) {
            out.push_back('\n');
        }
    }
    return out;
}

inline bool is_enclosing_header(const std::string& line) {
    std::string t = detail::trim_ascii(line);
    if (t.empty()) return false;
    static const char* kPrefixes[] = {
        "def ", "async def ", "class ", "export class ", "export default class ",
        "fn ", "pub fn ", "pub(crate) fn ", "async fn ", "pub async fn ",
        "impl ", "impl<", "struct ", "enum ", "trait ",
        "func ", "function ", "async function ", "export function ", "export async function ",
        "constructor(", "constructor (",
    };
    for (const char* p : kPrefixes) {
        if (t.rfind(p, 0) == 0) return true;
    }
    // Generic class method header like `tryAcquire(target, cost, ttlMs) {` or `async commit(...) {`
    if (t.back() == '{') {
        size_t lp = t.find('(');
        size_t rp = t.rfind(')');
        if (lp != std::string::npos && rp != std::string::npos && lp > 0 && rp > lp) {
            std::string head = detail::trim_ascii(t.substr(0, lp));
            if (head.rfind("async ", 0) == 0) head = detail::trim_ascii(head.substr(6));
            if (head.rfind("static ", 0) == 0) head = detail::trim_ascii(head.substr(7));
            if (head.rfind("get ", 0) == 0) head = detail::trim_ascii(head.substr(4));
            if (head.rfind("set ", 0) == 0) head = detail::trim_ascii(head.substr(4));
            // Reject control-flow keywords
            if (!head.empty() && head != "if" && head != "for" && head != "while" &&
                head != "switch" && head != "catch" && head != "else" && head != "try") {
                bool ident_ok = std::isalpha(static_cast<unsigned char>(head[0])) || head[0] == '_' || head[0] == '$';
                for (char c : head) {
                    unsigned char uc = static_cast<unsigned char>(c);
                    if (!(std::isalnum(uc) || c == '_' || c == '$')) {
                        ident_ok = false;
                        break;
                    }
                }
                if (ident_ok) return true;
            }
        }
    }
    return false;
}

inline int leading_spaces(const std::string& line) {
    int n = 0;
    for (char c : line) {
        if (c == ' ') n += 1;
        else if (c == '\t') n += 4;
        else break;
    }
    return n;
}

inline std::pair<int, int> compute_window(
    const LineBuffer& lb,
    int err_line,
    int radius,
    bool widen_to_enclosing,
    const std::string& lang_family) {
    const int total = static_cast<int>(lb.lines.size());
    if (total <= 0) return {1, 0};

    if (err_line <= 0 || err_line > total) {
        int end_l = std::min(total, widen_to_enclosing ? 60 : 30);
        return {1, end_l};
    }

    if (!widen_to_enclosing) {
        int s = std::max(1, err_line - radius);
        int e = std::min(total, err_line + radius);
        return {s, e};
    }

    // Widen to enclosing function / impl / class block (up to +-45 lines)
    int min_scan = std::max(1, err_line - 45);
    int max_scan = std::min(total, err_line + 45);

    int start_l = std::max(1, err_line - std::max(radius * 2, 20));
    int found_header = 0;
    for (int ln = err_line; ln >= min_scan; --ln) {
        if (is_enclosing_header(lb.lines[static_cast<size_t>(ln - 1)])) {
            found_header = ln;
            // Include contiguous decorators / attributes right above the header
            while (found_header > min_scan) {
                std::string prev = detail::trim_ascii(lb.lines[static_cast<size_t>(found_header - 2)]);
                if (prev.rfind("@", 0) == 0 || prev.rfind("#[", 0) == 0) {
                    --found_header;
                } else {
                    break;
                }
            }
            break;
        }
    }
    if (found_header > 0) {
        start_l = found_header;
    }

    int end_l = std::min(total, err_line + std::max(radius * 2, 20));
    if (found_header > 0) {
        if (lang_family == "python") {
            int hdr_indent = leading_spaces(lb.lines[static_cast<size_t>(found_header - 1)]);
            int scan_end = found_header;
            for (int ln = found_header + 1; ln <= max_scan; ++ln) {
                const std::string& cur = lb.lines[static_cast<size_t>(ln - 1)];
                std::string t = detail::trim_ascii(cur);
                if (!t.empty() && t[0] != '#' && leading_spaces(cur) <= hdr_indent) {
                    break;
                }
                scan_end = ln;
            }
            end_l = std::max(std::min(total, err_line + radius), scan_end);
        } else {
            // Brace-delimited block scan
            int depth = 0;
            bool saw_open = false;
            int scan_end = err_line;
            for (int ln = found_header; ln <= max_scan; ++ln) {
                const std::string& cur = lb.lines[static_cast<size_t>(ln - 1)];
                for (char c : cur) {
                    if (c == '{') { ++depth; saw_open = true; }
                    else if (c == '}') { --depth; }
                }
                scan_end = ln;
                if (saw_open && depth <= 0 && ln >= err_line) {
                    break;
                }
            }
            end_l = std::max(std::min(total, err_line + radius), scan_end);
        }
    }

    start_l = std::max(1, std::min(start_l, err_line));
    end_l   = std::min(total, std::max(end_l, err_line));
    return {start_l, end_l};
}

inline std::string extract_patch_target_file(const std::string& raw) {
    const std::string start_marker = "<<<PATCH";
    size_t mp = raw.find(start_marker);
    if (mp == std::string::npos) return "";
    size_t header_end = raw.find('\n', mp);
    if (header_end == std::string::npos) return "";
    std::string header = raw.substr(mp + start_marker.size(), header_end - (mp + start_marker.size()));
    size_t fp = header.find("file=");
    if (fp == std::string::npos) return "";
    size_t p = fp + 5;
    if (p >= header.size()) return "";
    if (header[p] == '"' || header[p] == '\'') {
        char q = header[p++];
        size_t e = header.find(q, p);
        if (e != std::string::npos && e > p) return header.substr(p, e - p);
        return "";
    }
    size_t e = p;
    while (e < header.size() && !std::isspace(static_cast<unsigned char>(header[e]))) ++e;
    return header.substr(p, e - p);
}

inline int find_matching_impl_line(
    const LineBuffer& impl_lb,
    const LineBuffer& test_lb,
    int test_err_line,
    const std::string& err_msg) {
    // Collect candidate method/function identifiers called near the failing test line or mentioned in err_msg
    std::vector<std::string> candidates;
    auto push_ident = [&](const std::string& id) {
        if (id.size() < 3) return;
        static const char* kIgnore[] = {
            "expect", "test", "describe", "beforeEach", "afterEach", "beforeAll", "afterAll",
            "toBe", "toEqual", "toStrictEqual", "toThrow", "toThrowError", "toMatch",
            "toMatchObject", "toHaveProperty", "toHaveLength", "toContain", "toBeInstanceOf",
            "toBeGreaterThan", "toBeGreaterThanOrEqual", "toBeLessThan", "toBeLessThanOrEqual",
            "toBeTruthy", "toBeFalsy", "toBeNull", "toBeUndefined", "toBeDefined", "toBeCloseTo",
            "const", "let", "var", "new", "return", "throw", "try", "catch", "assert", "Error",
            "Expected", "function", "true", "false", "null", "undefined"
        };
        for (const char* ig : kIgnore) {
            if (id == ig) return;
        }
        for (const auto& existing : candidates) {
            if (existing == id) return;
        }
        candidates.push_back(id);
    };

    auto scan_calls = [&](const std::string& text) {
        // Prioritize `.methodName(` calls
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i] == '.' && i + 1 < text.size() &&
                (std::isalpha(static_cast<unsigned char>(text[i + 1])) || text[i + 1] == '_')) {
                size_t s = i + 1;
                size_t e = s;
                while (e < text.size() && (std::isalnum(static_cast<unsigned char>(text[e])) || text[e] == '_')) ++e;
                if (e < text.size() && text[e] == '(') {
                    push_ident(text.substr(s, e - s));
                }
            }
        }
        // Also scan general identifiers
        size_t i = 0;
        while (i < text.size()) {
            if (std::isalpha(static_cast<unsigned char>(text[i])) || text[i] == '_') {
                size_t s = i;
                while (i < text.size() && (std::isalnum(static_cast<unsigned char>(text[i])) || text[i] == '_')) ++i;
                push_ident(text.substr(s, i - s));
            } else {
                ++i;
            }
        }
    };

    // Scan failing line and up to 6 lines before it in the test file (closest first)
    if (test_err_line >= 1 && test_err_line <= static_cast<int>(test_lb.lines.size())) {
        int low = std::max(1, test_err_line - 6);
        for (int ln = test_err_line; ln >= low; --ln) {
            scan_calls(test_lb.lines[static_cast<size_t>(ln - 1)]);
        }
    }
    scan_calls(err_msg);

    // Search implementation lines for a method/function definition matching any candidate
    for (const auto& cand : candidates) {
        std::string needle = cand + "(";
        for (size_t idx = 0; idx < impl_lb.lines.size(); ++idx) {
            std::string trimmed = detail::trim_ascii(impl_lb.lines[idx]);
            size_t pos = trimmed.find(needle);
            if (pos == std::string::npos) continue;
            // Ensure whole identifier match before '('
            if (pos > 0) {
                unsigned char prev = static_cast<unsigned char>(trimmed[pos - 1]);
                if (std::isalnum(prev) || prev == '_' || prev == '.') continue;
            }
            if (is_enclosing_header(trimmed) ||
                trimmed.rfind("function " + needle, 0) == 0 ||
                trimmed.rfind("def " + needle, 0) == 0) {
                return static_cast<int>(idx + 1);
            }
        }
    }
    return 0;
}

inline std::string build_patch_prompt(
    const CodeBlock& block,
    const CompileError& err,
    const LineBuffer& lb,
    int start_line,
    int end_line,
    bool is_retry,
    const std::string& edit_file_label = "",
    const std::string& extra_context = "",
    bool multi_file = false,
    const std::string& diagnostics_summary = "") {
    std::ostringstream oss;
    oss << "Fix ONLY the compiler/test error(s) below by patching ONLY lines "
        << start_line << ".." << end_line;
    if (!edit_file_label.empty()) {
        oss << " of " << edit_file_label;
    }
    oss << ". Do NOT rewrite the rest of the file.\n\n";
    if (!diagnostics_summary.empty()) {
        oss << "Failure diagnostics (" << err.kind << "):\n" << diagnostics_summary << "\n\n";
    } else {
        oss << "Error (" << err.kind << ")";
        if (!err.file.empty()) oss << " in " << err.file;
        if (err.line > 0) oss << " at line " << err.line;
        oss << ":\n" << err.message << "\n\n";
    }
    if (!extra_context.empty()) {
        oss << extra_context << "\n";
    }
    if (is_retry) {
        oss << "IMPORTANT: The previous patch repeated the same error or caused a regression. "
            << "Wider enclosing context is shown below; fix the root cause with a different approach.\n\n";
    }
    oss << "Editable window";
    if (!edit_file_label.empty()) oss << " in " << edit_file_label;
    oss << " (lines " << start_line << ".." << end_line << ", all other lines are LOCKED):\n";
    for (int ln = start_line; ln <= end_line; ++ln) {
        oss << "L" << ln << ": " << lb.lines[static_cast<size_t>(ln - 1)] << "\n";
    }
    oss << "\nOutput ONLY the replacement lines for lines " << start_line << ".." << end_line;
    if (multi_file && !edit_file_label.empty()) {
        oss << " (or target a specific file/range using `<<<PATCH file=" << edit_file_label
            << " start=A end=B` ... `>>>END_PATCH`)";
    } else {
        oss << " (or a narrower sub-range using `<<<PATCH start=A end=B` ... `>>>END_PATCH`)";
    }
    oss << " inside a single fenced ```" << (block.lang.empty() ? "" : block.lang)
        << " block, without line-number prefixes.\n";
    return oss.str();
}

inline std::string truncate_prompt_text(const std::string& text, size_t max_chars) {
    std::string t = detail::trim_ascii(text);
    if (t.size() <= max_chars) return t;
    return t.substr(0, max_chars - 3) + "...";
}

inline std::string build_full_file_patch_prompt(
    const std::vector<CodeBlock>& cur_blocks,
    const detail::SandboxWorkspace& ws,
    size_t edit_idx,
    const CompileReport& rep,
    const std::string& user_prompt,
    bool is_retry,
    const std::string& lang_family,
    int full_file_max_lines,
    const std::string& target_label,
    const std::string& extra_context = "") {
    const CodeBlock& target_blk = cur_blocks[edit_idx];
    const std::string fence_lang = target_blk.lang.empty() ? lang_family : target_blk.lang;
    const bool multi_file = (ws.files.size() > 1);

    std::ostringstream oss;
    oss << "Fix ALL compiler/test failures below and return the COMPLETE, working code. "
        << "Reason briefly (under 300 words) about each root cause before outputting the final fenced code.\n\n";

    std::string trimmed_prompt = truncate_prompt_text(user_prompt, 1500);
    if (!trimmed_prompt.empty()) {
        oss << "User requirements:\n" << trimmed_prompt << "\n\n";
    }

    int total_tests = rep.tests_passed + rep.tests_failed;
    oss << "Verification status (" << rep.engine << "): ";
    if (!rep.compiled_ok) {
        oss << "compilation/syntax failed";
    } else if (total_tests > 0) {
        oss << rep.tests_passed << "/" << total_tests << " tests passing, "
            << rep.tests_failed << " failing";
    } else {
        oss << "runtime failure";
    }
    oss << "\n";

    if (!rep.diagnostics_summary.empty()) {
        oss << "Failures:\n" << rep.diagnostics_summary << "\n\n";
    } else if (!rep.first_error.message.empty()) {
        oss << "Error (" << rep.first_error.kind << ")";
        if (!rep.first_error.file.empty()) oss << " in " << rep.first_error.file;
        if (rep.first_error.line > 0) oss << " at line " << rep.first_error.line;
        oss << ":\n" << rep.first_error.message << "\n\n";
    }

    if (!extra_context.empty()) {
        oss << extra_context << "\n";
    }

    if (is_retry) {
        oss << "IMPORTANT: The previous patch repeated an error or regressed tests/compilation. "
            << "Fix the root cause cleanly with a complete, syntactically valid file.\n\n";
    }

    // Include companion files (<= full_file_max_lines) so the model sees every exact export,
    // property name, method signature, and test expectation across the workspace!
    if (multi_file) {
        for (const auto& wf : ws.files) {
            if (wf.block_idx == edit_idx) continue;
            if (!detail::families_compatible_for_workspace(lang_family, wf.family)) continue;
            const CodeBlock& comp = cur_blocks[wf.block_idx];
            LineBuffer comp_lb = split_code_lines(comp.code);
            if (static_cast<int>(comp_lb.lines.size()) > full_file_max_lines) continue;
            std::string comp_lang = comp.lang.empty() ? lang_family : comp.lang;
            oss << "Companion file `" << wf.rel_path << "` (read carefully for exact exports/signatures/assertions):\n"
                << "```" << comp_lang << " " << wf.rel_path << "\n"
                << comp.code;
            if (!comp.code.empty() && comp.code.back() != '\n') oss << "\n";
            oss << "```\n\n";
        }
    }

    oss << "Current target file `" << target_label << "`:\n"
        << "```" << fence_lang << " " << target_label << "\n"
        << target_blk.code;
    if (!target_blk.code.empty() && target_blk.code.back() != '\n') oss << "\n";
    oss << "```\n\n";

    if (multi_file) {
        oss << "Output the COMPLETE corrected `" << target_label << "` inside a fenced ```" << fence_lang
            << " " << target_label << " block (only output a second corrected file if a test assertion itself contradicts the user requirements). "
            << "Do NOT omit unchanged code or write placeholders like `// ...`.\n";
    } else {
        oss << "Output ONLY the COMPLETE corrected `" << target_label
            << "` inside a single fenced ```" << fence_lang
            << " block. Do NOT omit unchanged code or write placeholders like `// ...`.\n";
    }
    return oss.str();
}

// Compact delta follow-up turn when caller holds the full code + previous attempts live in KV cache!
// Eliminates redundant 5K-token re-prefills AND gives the LLM explicit feedback on what failed / rolled back.
inline std::string build_stateful_followup_prompt(
    const CompileReport& rep,
    const std::string& lang_family,
    const std::string& target_label,
    const std::string& last_outcome,
    const std::vector<std::string>& attempt_history,
    bool multi_file,
    const std::string& extra_context) {
    std::string fence_lang = lang_family.empty() ? "text" : lang_family;
    std::ostringstream oss;
    oss << "Compiler verification ran on your previous patch.\n";
    if (!last_outcome.empty()) {
        oss << "Outcome: " << last_outcome << "\n\n";
    }
    if (!attempt_history.empty()) {
        oss << "Attempt history so far (DO NOT repeat any failed approach):\n";
        for (const auto& h : attempt_history) {
            oss << "- " << h << "\n";
        }
        oss << "\n";
    }

    const int total_tests = rep.tests_passed + rep.tests_failed;
    oss << "Current status: ";
    if (!rep.compiled_ok) {
        oss << "compile/syntax failure";
    } else if (total_tests > 0) {
        oss << rep.tests_passed << "/" << total_tests << " tests passing, "
            << rep.tests_failed << " failing";
    } else {
        oss << "runtime failure";
    }
    oss << "\n";

    if (!rep.diagnostics_summary.empty()) {
        oss << "Remaining failures:\n" << rep.diagnostics_summary << "\n\n";
    } else if (!rep.first_error.message.empty()) {
        oss << "Error (" << rep.first_error.kind << ")";
        if (!rep.first_error.file.empty()) oss << " in " << rep.first_error.file;
        if (rep.first_error.line > 0) oss << " at line " << rep.first_error.line;
        oss << ":\n" << rep.first_error.message << "\n\n";
    }
    if (!extra_context.empty()) {
        oss << extra_context << "\n";
    }

    oss << "You already have the original requirements, files, and your previous attempts in context above. "
        << "Reason briefly (under 150 words) about why the previous attempt did not fix these exact failures, "
        << "then output the COMPLETE corrected `" << target_label << "` inside a fenced ```"
        << fence_lang << " " << target_label << " block";
    if (multi_file) {
        oss << " (only output a second file if a test assertion contradicts the user requirements)";
    }
    oss << ". Do NOT repeat the failed approach or omit unchanged code.\n";
    return oss.str();
}

inline std::string strip_line_number_prefix(const std::string& line) {
    // Strip echoed "L123: " or "L123:" prefix if model copied the numbered view
    size_t i = 0;
    while (i < line.size() && line[i] == ' ') ++i;
    if (i < line.size() && line[i] == 'L') {
        size_t j = i + 1;
        while (j < line.size() && std::isdigit(static_cast<unsigned char>(line[j]))) ++j;
        if (j > i + 1 && j < line.size() && line[j] == ':') {
            size_t body = j + 1;
            if (body < line.size() && line[body] == ' ') ++body;
            return line.substr(body);
        }
    }
    return line;
}

inline std::string maybe_strip_uniform_line_numbers(const std::string& code) {
    LineBuffer lb = split_code_lines(code);
    int non_empty = 0;
    int prefixed = 0;
    for (const auto& line : lb.lines) {
        std::string t = detail::trim_ascii(line);
        if (t.empty()) continue;
        ++non_empty;
        if (strip_line_number_prefix(line) != line) ++prefixed;
    }
    if (non_empty >= 2 && prefixed * 5 >= non_empty * 3) {
        for (auto& line : lb.lines) {
            line = strip_line_number_prefix(line);
        }
        return join_code_lines(lb);
    }
    return code;
}

inline bool is_plausible_full_file_replacement(
    const std::string& orig_code,
    const std::string& new_code) {
    std::string trimmed = detail::trim_ascii(new_code);
    if (trimmed.empty()) return false;
    LineBuffer orig_lb = split_code_lines(orig_code);
    LineBuffer new_lb = split_code_lines(new_code);
    const int orig_lines = static_cast<int>(orig_lb.lines.size());
    const int new_lines = static_cast<int>(new_lb.lines.size());
    // Guard against trivially truncated outputs (e.g. partial snippet replacing a whole 40+ line file)
    if (orig_lines >= 40 && new_lines < 10) {
        return false;
    }
    if (orig_lines >= 40 && new_lines * 3 < orig_lines) {
        for (const auto& l : new_lb.lines) {
            std::string t = detail::trim_ascii(l);
            if (t.find("// ...") != std::string::npos ||
                t.find("/* ...") != std::string::npos ||
                t.find("# ...") != std::string::npos ||
                t == "...") {
                return false;
            }
        }
    }
    return true;
}

struct ParsedPatch {
    bool valid = false;
    int start_line = 0;
    int end_line = 0;
    std::vector<std::string> replacement_lines;
};

inline ParsedPatch parse_patch_response(
    const std::string& raw,
    int default_start,
    int default_end,
    int total_lines) {
    ParsedPatch out;
    if (raw.empty() || total_lines <= 0) return out;

    // 1. Check for explicit `<<<PATCH start=A end=B` ... `>>>END_PATCH`
    const std::string start_marker = "<<<PATCH";
    size_t mp = raw.find(start_marker);
    if (mp != std::string::npos) {
        size_t header_end = raw.find('\n', mp);
        if (header_end != std::string::npos) {
            std::string header = raw.substr(mp + start_marker.size(), header_end - (mp + start_marker.size()));
            int s_val = default_start;
            int e_val = default_end;
            size_t sp = header.find("start=");
            if (sp != std::string::npos) {
                int v = detail::parse_positive_int(header, sp + 6);
                if (v > 0) s_val = v;
            }
            size_t ep = header.find("end=");
            if (ep != std::string::npos) {
                int v = detail::parse_positive_int(header, ep + 4);
                if (v > 0) e_val = v;
            }
            size_t body_begin = header_end + 1;
            size_t end_marker = raw.find(">>>END_PATCH", body_begin);
            if (end_marker == std::string::npos) end_marker = raw.find("<<<END_PATCH", body_begin);
            size_t body_end = (end_marker == std::string::npos) ? raw.size() : end_marker;

            if (s_val >= 1 && e_val >= s_val && e_val <= total_lines) {
                std::string body = raw.substr(body_begin, body_end - body_begin);
                // Trim single trailing newline before marker
                if (!body.empty() && body.back() == '\n') body.pop_back();
                if (!body.empty() && body.back() == '\r') body.pop_back();
                LineBuffer parsed = split_code_lines(body);
                for (auto& l : parsed.lines) l = strip_line_number_prefix(l);
                out.valid = true;
                out.start_line = s_val;
                out.end_line = e_val;
                out.replacement_lines = std::move(parsed.lines);
                return out;
            }
        }
    }

    // 2. Otherwise check for a fenced code block
    std::string body;
    auto blocks = extract_code_blocks(raw);
    if (!blocks.empty()) {
        body = blocks[0].code;
        if (!body.empty() && body.back() == '\n') body.pop_back();
        if (!body.empty() && body.back() == '\r') body.pop_back();
    } else {
        body = detail::trim_ascii(raw);
    }

    if (body.empty()) return out;

    LineBuffer parsed = split_code_lines(body);
    for (auto& l : parsed.lines) l = strip_line_number_prefix(l);

    out.valid = true;
    out.start_line = std::max(1, default_start);
    out.end_line = std::min(total_lines, default_end);
    out.replacement_lines = std::move(parsed.lines);
    return out;
}

inline std::string apply_line_patch(const LineBuffer& lb, const ParsedPatch& patch) {
    if (!patch.valid || patch.start_line < 1 ||
        patch.end_line < patch.start_line ||
        patch.end_line > static_cast<int>(lb.lines.size())) {
        return join_code_lines(lb);
    }
    LineBuffer next;
    next.trailing_newline = lb.trailing_newline;
    next.lines.reserve(lb.lines.size() - static_cast<size_t>(patch.end_line - patch.start_line + 1) +
                       patch.replacement_lines.size());

    for (int i = 1; i < patch.start_line; ++i) {
        next.lines.push_back(lb.lines[static_cast<size_t>(i - 1)]);
    }
    for (const auto& l : patch.replacement_lines) {
        next.lines.push_back(l);
    }
    for (int i = patch.end_line + 1; i <= static_cast<int>(lb.lines.size()); ++i) {
        next.lines.push_back(lb.lines[static_cast<size_t>(i - 1)]);
    }
    return join_code_lines(next);
}

inline bool is_better_report(const CompileReport& a, const CompileReport& b) {
    // Strict Guard 3 ranking: (tests_ok > compiled_ok > tests_passed > -tests_failed)
    if (a.tests_ok != b.tests_ok) return a.tests_ok;
    if (a.compiled_ok != b.compiled_ok) return a.compiled_ok;
    if (a.tests_passed != b.tests_passed) return a.tests_passed > b.tests_passed;
    if (a.tests_failed != b.tests_failed) return a.tests_failed < b.tests_failed;
    return false;
}

inline bool is_syntax_or_delimiter_error(const CompileError& err) {
    if (err.kind == "syntax") return true;
    // Test assertion failures (e.g., Jest "Expected 100 to be 60") are never syntax/delimiter errors
    if (err.kind == "test") return false;
    std::string low = detail::to_lower_ascii(err.message);
    return (low.find("syntaxerror") != std::string::npos ||
            low.find("indentationerror") != std::string::npos ||
            low.find("expected ';'") != std::string::npos ||
            low.find("expected '}'") != std::string::npos ||
            low.find("expected ')'") != std::string::npos ||
            low.find("expected ']'") != std::string::npos ||
            low.find("expected ':'") != std::string::npos ||
            (err.kind == "compile" && low.find("expected ") != std::string::npos) ||
            low.find("unterminated") != std::string::npos ||
            low.find("unexpected token") != std::string::npos ||
            low.find("unexpected end of") != std::string::npos ||
            low.find("missing terminating") != std::string::npos);
}

inline std::string format_remaining_error(const CompileError& err) {
    if (err.message.empty()) return "";
    std::ostringstream oss;
    if (!err.file.empty()) {
        oss << err.file;
        if (err.line > 0) oss << ":" << err.line;
        oss << ": ";
    } else if (err.line > 0) {
        oss << "line " << err.line << ": ";
    }
    if (!err.kind.empty()) oss << "[" << err.kind << "] ";
    oss << err.message;
    return oss.str();
}

inline std::string format_badge(const PatchLoopStats& s) {
    char sec_buf[32];
    std::snprintf(sec_buf, sizeof(sec_buf), "%.1fs", s.wall_ms / 1000.0);
    std::string secs(sec_buf);

    int total_tests = s.tests_passed + s.tests_failed;
    if (s.compiled_ok && s.tests_ok) {
        std::string test_str = (total_tests > 0)
            ? (std::to_string(s.tests_passed) + "/" + std::to_string(total_tests) + " tests")
            : "compiled";
        std::string suffix = (s.patches_applied > 0)
            ? ("(patched in " + std::to_string(s.patches_applied) +
               (s.patches_applied == 1 ? " step, " : " steps, ") + secs + ")")
            : ("(" + secs + ")");
        return "Verified · " + s.engine + " " + test_str + " " + suffix;
    }

    if (s.compiled_ok) {
        std::string test_str = (total_tests > 0)
            ? (std::to_string(s.tests_passed) + "/" + std::to_string(total_tests) + " tests")
            : "runtime error";
        int errs = std::max(1, s.tests_failed);
        std::string prefix = (s.patches_applied > 0) ? "Best Compiling · " : "Check · ";
        return prefix + s.engine + " " + test_str + " (" +
               std::to_string(errs) + (errs == 1 ? " issue, " : " issues, ") + secs + ")";
    }

    return std::string(s.patches_applied > 0 ? "Compile Failed · " : "Check · ") +
           s.engine + " compile error (" + secs + ")";
}

} // namespace patch_detail

inline PatchLoopResult run_compiler_patch_loop(
    const std::string& initial_reply,
    const std::string& user_prompt,
    const PatchLoopConfig& cfg,
    const PatchGenerateFn& gen_patch_fn,
    const PatchStatusFn& on_status = nullptr,
    const std::atomic<bool>* cancel = nullptr) {
    PatchLoopResult result;
    result.final_text = initial_reply;

    if (!cfg.enabled) return result;

    auto t0 = std::chrono::steady_clock::now();
    const auto orig_blocks = extract_code_blocks(initial_reply);
    int primary_idx = select_verifiable_block(orig_blocks);
    if (primary_idx < 0) return result;

    const size_t pidx = static_cast<size_t>(primary_idx);
    const std::string lang_family = normalize_language_family(orig_blocks[pidx]);

    // Build workspace filename mapping (including inferred sibling filenames like hedgepool.js)
    std::string default_ext = (lang_family == "python") ? "py"
                            : (lang_family == "rust")   ? "rs"
                            : (lang_family == "cpp")    ? "cpp"
                            : (lang_family == "c")      ? "c"
                            : (lang_family == "ts")     ? "ts"
                            : (lang_family == "js")     ? "js"
                            : (lang_family == "swift")  ? "swift"
                            : (lang_family == "go")     ? "go"
                            : "";
    std::string default_primary = (lang_family == "python") ? "module.py"
                                : (lang_family == "js" || lang_family == "ts") ? ("index." + default_ext)
                                : ("main." + default_ext);
    const detail::SandboxWorkspace ws = detail::resolve_workspace_files(
        orig_blocks, pidx, lang_family, default_primary, default_ext);
    const bool multi_file = (ws.files.size() > 1);

    auto find_block_idx_for_file = [&](const std::string& file_name) -> int {
        if (file_name.empty()) return -1;
        std::string target_rel = detail::to_lower_ascii(detail::sanitize_relative_path(file_name, file_name));
        std::string target_base = detail::to_lower_ascii(detail::path_basename(file_name));
        // Exact relative path match first
        for (const auto& wf : ws.files) {
            if (detail::to_lower_ascii(wf.rel_path) == target_rel) {
                return static_cast<int>(wf.block_idx);
            }
        }
        // Basename match fallback
        for (const auto& wf : ws.files) {
            if (detail::to_lower_ascii(detail::path_basename(wf.rel_path)) == target_base) {
                return static_cast<int>(wf.block_idx);
            }
        }
        return -1;
    };

    auto label_for_block = [&](size_t bidx) -> std::string {
        for (const auto& wf : ws.files) {
            if (wf.block_idx == bidx) return wf.rel_path;
        }
        return orig_blocks[bidx].file_path;
    };

    // Find primary companion non-test implementation block (e.g. hedgepool.js for hedgepool.test.js)
    int companion_impl_idx = -1;
    if (multi_file) {
        size_t best_impl_len = 0;
        for (const auto& wf : ws.files) {
            if (wf.block_idx == pidx) continue;
            if (!wf.is_test && detail::families_compatible_for_workspace(lang_family, wf.family)) {
                if (orig_blocks[wf.block_idx].code.size() > best_impl_len) {
                    best_impl_len = orig_blocks[wf.block_idx].code.size();
                    companion_impl_idx = static_cast<int>(wf.block_idx);
                }
            }
        }
    }

    auto emit_status = [&](const std::string& msg) {
        if (on_status) on_status(msg);
    };

    emit_status(multi_file
        ? ("Verifying " + lang_family + " workspace (" + std::to_string(ws.files.size()) + " files)...")
        : ("Verifying " + lang_family + " code block..."));
    CompileReport cur_rep = verify_code_blocks(orig_blocks, primary_idx, user_prompt, cancel);
    result.stats.compile_attempts = 1;

    if (!cur_rep.ran) {
        return result;
    }

    result.stats.ran = true;
    result.stats.engine = cur_rep.engine;

    std::vector<CodeBlock> cur_blocks = orig_blocks;
    std::vector<CodeBlock> best_blocks = orig_blocks;
    CompileReport best_rep = cur_rep;
    CompileReport last_rep = cur_rep;

    std::unordered_map<std::string, int> seen_hashes;
    std::unordered_map<std::string, int> seen_syntax_lines;
    int consecutive_syntax_circles = 0;
    std::vector<std::string> attempt_history;
    std::string last_attempt_outcome;

    auto format_short_err = [](const CompileError& e) -> std::string {
        std::string s = e.message;
        size_t nl = s.find('\n');
        if (nl != std::string::npos) s = s.substr(0, nl);
        if (s.size() > 140) s = s.substr(0, 137) + "...";
        if (!e.file.empty() && e.line > 0) {
            return e.file + ":" + std::to_string(e.line) + " " + s;
        }
        return s;
    };

    // Loop while not yet passing both compilation & tests
    while (!(cur_rep.compiled_ok && cur_rep.tests_ok) &&
           gen_patch_fn &&
           result.stats.patches_applied < cfg.max_total_patches) {
        if (cancel && cancel->load(std::memory_order_relaxed)) break;

        const CompileError prev_err = cur_rep.first_error;
        const std::string hash_key = prev_err.file + "|" + std::to_string(prev_err.hash);
        const std::string syn_key = prev_err.file + ":" + std::to_string(prev_err.line);
        const bool prev_is_syntax = patch_detail::is_syntax_or_delimiter_error(prev_err);
        int prior_tries = seen_hashes[hash_key];
        int prior_syntax_tries = (prev_is_syntax && prev_err.line > 0) ? seen_syntax_lines[syn_key] : 0;
        if (prior_tries >= cfg.max_retries_per_error ||
            (prev_is_syntax && consecutive_syntax_circles >= cfg.max_syntax_attempts_per_line) ||
            (prev_is_syntax && prev_err.line > 0 && prior_syntax_tries >= cfg.max_syntax_attempts_per_line)) {
            break;
        }

        const bool is_retry = (prior_tries >= 1 || prior_syntax_tries >= 1 || consecutive_syntax_circles >= 1);
        const float temp = is_retry ? cfg.retry_temp : 0.0f;

        // Route error to the exact failing block (or companion implementation block on test assertion failure)
        int err_block_idx = find_block_idx_for_file(prev_err.file);
        if (err_block_idx < 0) err_block_idx = primary_idx;

        int edit_block_idx = err_block_idx;
        int edit_center_line = prev_err.line;
        std::string extra_context;

        // Cross-file smart routing: for test failures or runtime TypeErrors inside a test file
        // calling into a companion implementation module, route target to the implementation module
        // while still showing both files in full-file mode so the model can fix either or BOTH!
        bool err_is_cross_file_test =
            ((prev_err.kind == "test" ||
              (prev_err.kind == "runtime" && prev_err.message.find("TypeError") != std::string::npos)) &&
             !prev_is_syntax &&
             prev_err.message.find("ReferenceError") == std::string::npos &&
             prev_err.message.find("SyntaxError") == std::string::npos);
        if (multi_file && companion_impl_idx >= 0 &&
            err_block_idx != companion_impl_idx &&
            is_test_code_block(cur_blocks[static_cast<size_t>(err_block_idx)]) &&
            err_is_cross_file_test) {
            patch_detail::LineBuffer test_lb =
                patch_detail::split_code_lines(cur_blocks[static_cast<size_t>(err_block_idx)].code);
            patch_detail::LineBuffer impl_lb =
                patch_detail::split_code_lines(cur_blocks[static_cast<size_t>(companion_impl_idx)].code);

            // Include failing test lines as context so the patcher sees exact failing assertions
            if (!test_lb.lines.empty()) {
                auto twin = patch_detail::compute_window(
                    test_lb, prev_err.line, 6, false, lang_family);
                std::ostringstream ctx;
                ctx << "Failing test snippet in " << label_for_block(static_cast<size_t>(err_block_idx))
                    << " (lines " << twin.first << ".." << twin.second << "):\n";
                for (int ln = twin.first; ln <= twin.second; ++ln) {
                    ctx << "L" << ln << ": " << test_lb.lines[static_cast<size_t>(ln - 1)] << "\n";
                }
                extra_context = ctx.str();
            }

            edit_block_idx = companion_impl_idx;
            int matched_ln = patch_detail::find_matching_impl_line(
                impl_lb, test_lb, prev_err.line, prev_err.message);
            edit_center_line = matched_ln; // 0 falls back cleanly to top window of impl_lb
        }

        const size_t eidx = static_cast<size_t>(edit_block_idx);
        const std::string edit_label = label_for_block(eidx);
        patch_detail::LineBuffer lb = patch_detail::split_code_lines(cur_blocks[eidx].code);
        const int target_total_lines = static_cast<int>(lb.lines.size());
        const bool use_full_file_mode = (cfg.full_file_max_lines > 0 &&
                                         target_total_lines > 0 &&
                                         target_total_lines <= cfg.full_file_max_lines);
        bool widen_window = is_retry || (edit_block_idx != err_block_idx && edit_center_line > 0);
        auto win = patch_detail::compute_window(
            lb, edit_center_line, cfg.context_radius_lines, widen_window, lang_family);

        emit_status("Patching " + cur_rep.engine + " error" +
                    (edit_label.empty() ? "" : (" in " + edit_label)) +
                    (use_full_file_mode ? " (full-file mode, attempt "
                                        : (" at line " + std::to_string(prev_err.line) + " (attempt ")) +
                    std::to_string(result.stats.patches_applied + 1) + "/" +
                    std::to_string(cfg.max_total_patches) + ")...");

        if (!attempt_history.empty() && !cfg.stateful_kv_history) {
            extra_context += "Previous patch attempts in this session (DO NOT repeat failed approaches):\n";
            for (const auto& ah : attempt_history) {
                extra_context += "- " + ah + "\n";
            }
            extra_context += "\n";
        }

        std::string patch_prompt;
        int patch_tok_budget = 0;
        const int max_cap = std::max(128, cfg.max_patch_tokens);
        if (use_full_file_mode) {
            const std::string target_lbl = edit_label.empty() ? default_primary : edit_label;
            if (cfg.stateful_kv_history && result.stats.patches_applied > 0) {
                patch_prompt = patch_detail::build_stateful_followup_prompt(
                    cur_rep, lang_family, target_lbl,
                    last_attempt_outcome, attempt_history, multi_file, extra_context);
            } else {
                patch_prompt = patch_detail::build_full_file_patch_prompt(
                    cur_blocks, ws, eidx, cur_rep, user_prompt, is_retry,
                    lang_family, cfg.full_file_max_lines, target_lbl, extra_context);
            }
            size_t est_chars = cur_blocks[eidx].code.size();
            if (multi_file) {
                for (const auto& wf : ws.files) {
                    if (wf.block_idx != eidx &&
                        detail::families_compatible_for_workspace(lang_family, wf.family)) {
                        est_chars += cur_blocks[wf.block_idx].code.size();
                    }
                }
            }
            int est_tok = static_cast<int>(est_chars / 3) + 256;
            patch_tok_budget = std::clamp(est_tok, 256, max_cap);
        } else {
            patch_prompt = patch_detail::build_patch_prompt(
                cur_blocks[eidx], prev_err, lb, win.first, win.second, is_retry,
                multi_file ? edit_label : std::string(), extra_context, multi_file,
                cur_rep.diagnostics_summary);
            const int window_lines = std::max(1, win.second - win.first + 1);
            patch_tok_budget = std::clamp(window_lines * 16 + 64, 128, std::min(512, max_cap));
        }

        seen_hashes[hash_key] = prior_tries + 1;
        if (prev_is_syntax && prev_err.line > 0) {
            seen_syntax_lines[syn_key] = prior_syntax_tries + 1;
        }
        std::string raw_patch = gen_patch_fn(patch_prompt, temp, patch_tok_budget);
        result.stats.patches_applied++;

        std::vector<CodeBlock> next_blocks = cur_blocks;
        bool any_applied = false;
        const bool has_explicit_patch_marker = (raw_patch.find("<<<PATCH") != std::string::npos);

        if (has_explicit_patch_marker || !use_full_file_mode) {
            // Explicit `<<<PATCH [file=...] start=A end=B` or huge-file (>320 lines) surgical window mode
            size_t apply_idx = eidx;
            std::string explicit_file = patch_detail::extract_patch_target_file(raw_patch);
            if (!explicit_file.empty()) {
                int resolved = find_block_idx_for_file(explicit_file);
                if (resolved >= 0) apply_idx = static_cast<size_t>(resolved);
            }

            patch_detail::LineBuffer apply_lb = (apply_idx == eidx)
                ? lb
                : patch_detail::split_code_lines(cur_blocks[apply_idx].code);
            int def_s = (apply_idx == eidx) ? win.first : 1;
            int def_e = (apply_idx == eidx) ? win.second : static_cast<int>(apply_lb.lines.size());

            patch_detail::ParsedPatch parsed = patch_detail::parse_patch_response(
                raw_patch, def_s, def_e, static_cast<int>(apply_lb.lines.size()));

            if (parsed.valid) {
                std::string next_file_code = patch_detail::apply_line_patch(apply_lb, parsed);
                if (next_file_code != cur_blocks[apply_idx].code) {
                    next_blocks[apply_idx].code = std::move(next_file_code);
                    any_applied = true;
                }
            }
        } else {
            // Full-File Safe Patch Mode (supports single-file AND multi-file fenced outputs + truncation guard!)
            auto out_blocks = extract_code_blocks(raw_patch);
            auto normalize_full_code = [](const std::string& raw_code, const std::string& orig_code) {
                std::string cleaned = patch_detail::maybe_strip_uniform_line_numbers(raw_code);
                if (!cleaned.empty() && !orig_code.empty() && orig_code.back() == '\n' && cleaned.back() != '\n') {
                    cleaned.push_back('\n');
                }
                return cleaned;
            };

            if (out_blocks.size() >= 2 && multi_file) {
                std::vector<bool> touched(cur_blocks.size(), false);
                for (const auto& ob : out_blocks) {
                    int resolved = -1;
                    if (!ob.file_path.empty()) {
                        resolved = find_block_idx_for_file(ob.file_path);
                    }
                    if (resolved < 0) {
                        bool ob_is_test = is_test_code_block(ob);
                        if (ob_is_test && !touched[pidx]) {
                            resolved = primary_idx;
                        } else if (!ob_is_test && companion_impl_idx >= 0 &&
                                   !touched[static_cast<size_t>(companion_impl_idx)]) {
                            resolved = companion_impl_idx;
                        } else if (!touched[eidx]) {
                            resolved = edit_block_idx;
                        }
                    }
                    if (resolved < 0 || static_cast<size_t>(resolved) >= cur_blocks.size()) continue;
                    size_t ridx = static_cast<size_t>(resolved);
                    std::string cand = normalize_full_code(ob.code, cur_blocks[ridx].code);
                    if (!patch_detail::is_plausible_full_file_replacement(cur_blocks[ridx].code, cand)) {
                        continue;
                    }
                    touched[ridx] = true;
                    if (cand != cur_blocks[ridx].code) {
                        next_blocks[ridx].code = std::move(cand);
                        any_applied = true;
                    }
                }
            } else if (!out_blocks.empty()) {
                const CodeBlock& ob = out_blocks[0];
                size_t apply_idx = eidx;
                if (multi_file) {
                    if (!ob.file_path.empty()) {
                        int resolved = find_block_idx_for_file(ob.file_path);
                        if (resolved >= 0) apply_idx = static_cast<size_t>(resolved);
                    } else {
                        // Role-aware safeguard: if model emitted a test file while default target is impl (or vice versa)
                        bool ob_is_test = is_test_code_block(ob);
                        bool target_is_test = is_test_code_block(cur_blocks[eidx]);
                        if (ob_is_test && !target_is_test &&
                            is_test_code_block(cur_blocks[static_cast<size_t>(err_block_idx)])) {
                            apply_idx = static_cast<size_t>(err_block_idx);
                        } else if (!ob_is_test && target_is_test && companion_impl_idx >= 0) {
                            apply_idx = static_cast<size_t>(companion_impl_idx);
                        }
                    }
                }
                std::string cand = normalize_full_code(ob.code, cur_blocks[apply_idx].code);
                if (patch_detail::is_plausible_full_file_replacement(cur_blocks[apply_idx].code, cand) &&
                    cand != cur_blocks[apply_idx].code) {
                    next_blocks[apply_idx].code = std::move(cand);
                    any_applied = true;
                }
            } else {
                // Unfenced raw code fallback
                std::string cand = normalize_full_code(detail::trim_ascii(raw_patch), cur_blocks[eidx].code);
                if (patch_detail::is_plausible_full_file_replacement(cur_blocks[eidx].code, cand) &&
                    cand != cur_blocks[eidx].code) {
                    next_blocks[eidx].code = std::move(cand);
                    any_applied = true;
                }
            }
        }

        if (!any_applied) {
            // No-op / unparseable / truncated patch -> treat as repeat error & roll back
            result.stats.repeat_loops_caught++;
            result.stats.rollbacks++;
            if (prev_is_syntax) consecutive_syntax_circles++;
            last_attempt_outcome = "Attempt " + std::to_string(result.stats.patches_applied) +
                " produced an empty, unchanged, or truncated patch and was ROLLED BACK. "
                "Output the COMPLETE file inside a fenced code block with no placeholders.";
            attempt_history.push_back(last_attempt_outcome);
            emit_status("Repeat/empty/truncated patch detected — rolling back");
            if (is_retry) break;
            continue;
        }

        CompileReport next_rep = verify_code_blocks(next_blocks, primary_idx, user_prompt, cancel);
        result.stats.compile_attempts++;
        last_rep = next_rep;

        if (patch_detail::is_better_report(next_rep, best_rep)) {
            best_blocks = next_blocks;
            best_rep = next_rep;
        }

        if (next_rep.compiled_ok && next_rep.tests_ok) {
            cur_blocks = std::move(next_blocks);
            cur_rep = next_rep;
            break;
        }

        // Guard 2: Spot repeat error hash, same-window syntax/delimiter circle, or regression -> UNDO immediately
        // Never roll back strict forward progress (e.g. 7/21 -> 15/21 tests passing)!
        bool strict_progress = patch_detail::is_better_report(next_rep, cur_rep);
        bool same_error_hash = (!next_rep.first_error.message.empty() &&
                                next_rep.first_error.hash == prev_err.hash &&
                                next_rep.first_error.file == prev_err.file);
        bool next_is_syntax = (!next_rep.compiled_ok &&
                               patch_detail::is_syntax_or_delimiter_error(next_rep.first_error));
        bool near_same_syntax = false;
        if (prev_is_syntax && next_is_syntax && next_rep.first_error.file == prev_err.file) {
            int nl = next_rep.first_error.line;
            int pl = prev_err.line;
            near_same_syntax = (nl <= 0 || pl <= 0 ||
                                std::abs(nl - pl) <= 2 ||
                                (nl >= win.first - 2 && nl <= win.second + 2));
        }
        bool same_error = (same_error_hash || near_same_syntax);
        bool compile_regressed = (cur_rep.compiled_ok && !next_rep.compiled_ok);
        bool tests_regressed = (cur_rep.compiled_ok && next_rep.compiled_ok &&
                                (next_rep.tests_failed > cur_rep.tests_failed ||
                                 next_rep.tests_passed < cur_rep.tests_passed));

        if (!strict_progress && (same_error || compile_regressed || tests_regressed)) {
            if (same_error) result.stats.repeat_loops_caught++;
            if (near_same_syntax) consecutive_syntax_circles++;
            result.stats.rollbacks++;
            const std::string target_lbl = edit_label.empty() ? default_primary : edit_label;
            std::string reason = compile_regressed ? "broke compilation"
                               : tests_regressed   ? ("regressed tests (" + std::to_string(next_rep.tests_passed) + "/" +
                                                      std::to_string(next_rep.tests_passed + next_rep.tests_failed) + " vs baseline " +
                                                      std::to_string(cur_rep.tests_passed) + "/" +
                                                      std::to_string(cur_rep.tests_passed + cur_rep.tests_failed) + ")")
                                                   : "repeated the exact same error without fixing it";
            std::string err_snip = format_short_err(next_rep.first_error);
            last_attempt_outcome = "Attempt " + std::to_string(result.stats.patches_applied) +
                " on `" + target_lbl + "` was ROLLED BACK because it " + reason +
                (err_snip.empty() ? "" : (" (" + err_snip + ")")) +
                ". Reverted to previous best baseline.";
            attempt_history.push_back(last_attempt_outcome);
            emit_status(same_error
                ? "Repeat error caught — rolling back patch"
                : "Patch caused regression — rolling back");
            // Keep cur_blocks and cur_rep unchanged (UNDO!)
            if (same_error && (is_retry || consecutive_syntax_circles >= cfg.max_syntax_attempts_per_line)) {
                break;
            }
            continue;
        }

        // Genuine forward progress (new error far from prior window or fewer failures) -> accept candidate
        {
            const std::string target_lbl = edit_label.empty() ? default_primary : edit_label;
            const int prev_tot = cur_rep.tests_passed + cur_rep.tests_failed;
            const int next_tot = next_rep.tests_passed + next_rep.tests_failed;
            last_attempt_outcome = "Attempt " + std::to_string(result.stats.patches_applied) +
                " on `" + target_lbl + "` was KEPT (progress: " +
                std::to_string(cur_rep.tests_passed) + "/" + std::to_string(prev_tot) + " -> " +
                std::to_string(next_rep.tests_passed) + "/" + std::to_string(next_tot) +
                " passing, " + std::to_string(next_rep.tests_failed) + " remaining). "
                "Keep everything that now passes and fix only the remaining failures.";
            attempt_history.push_back(last_attempt_outcome);
        }
        consecutive_syntax_circles = 0;
        cur_blocks = std::move(next_blocks);
        cur_rep = next_rep;
    }

    // Guard 3: Always keep the last best compiling version
    if (patch_detail::is_better_report(best_rep, cur_rep) ||
        (result.stats.patches_applied > 0 && patch_detail::is_better_report(best_rep, last_rep))) {
        cur_blocks = best_blocks;
        cur_rep = best_rep;
        result.stats.restored_best = true;
    }

    result.final_text = splice_code_blocks_into_markdown(initial_reply, orig_blocks, cur_blocks);

    result.stats.compiled_ok = cur_rep.compiled_ok;
    result.stats.tests_ok = cur_rep.tests_ok;
    result.stats.tests_passed = cur_rep.tests_passed;
    result.stats.tests_failed = cur_rep.tests_failed;
    result.stats.wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    result.stats.badge = patch_detail::format_badge(result.stats);
    if (!cur_rep.tests_ok) {
        result.stats.remaining_error = patch_detail::format_remaining_error(cur_rep.first_error);
        result.stats.issues = cur_rep.error_summaries;
        if (result.stats.issues.empty() && !result.stats.remaining_error.empty()) {
            result.stats.issues.push_back(result.stats.remaining_error);
        }
    }

    emit_status(result.stats.badge);
    return result;
}

} // namespace orochi
