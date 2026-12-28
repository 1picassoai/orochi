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
    int   max_retries_per_error = 2;
    int   max_total_patches = 4;
    int   context_radius_lines = 10;
    float retry_temp = 0.25f;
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
        "def ", "async def ", "class ",
        "fn ", "pub fn ", "pub(crate) fn ", "async fn ", "pub async fn ",
        "impl ", "impl<", "struct ", "enum ", "trait ",
        "func ", "function ", "export function ", "export async function ",
    };
    for (const char* p : kPrefixes) {
        if (t.rfind(p, 0) == 0) return true;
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

inline std::string build_patch_prompt(
    const CodeBlock& block,
    const CompileError& err,
    const LineBuffer& lb,
    int start_line,
    int end_line,
    bool is_retry) {
    std::ostringstream oss;
    oss << "Fix ONLY the first compiler/test error below by patching ONLY lines "
        << start_line << ".." << end_line << ". Do NOT rewrite the rest of the file.\n\n";
    oss << "Error (" << err.kind << ")";
    if (!err.file.empty()) oss << " in " << err.file;
    if (err.line > 0) oss << " at line " << err.line;
    oss << ":\n" << err.message << "\n\n";
    if (is_retry) {
        oss << "IMPORTANT: The previous patch repeated the same error or caused a regression. "
            << "Wider enclosing context is shown below; fix the root cause with a different approach.\n\n";
    }
    oss << "Editable window (lines " << start_line << ".." << end_line << ", all other lines are LOCKED):\n";
    for (int ln = start_line; ln <= end_line; ++ln) {
        oss << "L" << ln << ": " << lb.lines[static_cast<size_t>(ln - 1)] << "\n";
    }
    oss << "\nOutput ONLY the replacement lines for lines " << start_line << ".." << end_line
        << " (or a narrower sub-range using `<<<PATCH start=A end=B` ... `>>>END_PATCH`) "
        << "inside a single fenced ```" << (block.lang.empty() ? "" : block.lang)
        << " block, without line-number prefixes.\n";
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
        return "Best Compiling · " + s.engine + " " + test_str + " (" +
               std::to_string(errs) + (errs == 1 ? " error remaining)" : " errors remaining)");
    }

    return "Compile Failed · " + s.engine + " (1 error remaining)";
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
    auto blocks = extract_code_blocks(initial_reply);
    int target_idx = select_verifiable_block(blocks);
    if (target_idx < 0) return result;

    const CodeBlock orig_block = blocks[static_cast<size_t>(target_idx)];
    const std::string lang_family = normalize_language_family(orig_block);

    auto emit_status = [&](const std::string& msg) {
        if (on_status) on_status(msg);
    };

    emit_status("Verifying " + lang_family + " code block...");
    CompileReport cur_rep = verify_code_block(orig_block, user_prompt, cancel);
    result.stats.compile_attempts = 1;

    if (!cur_rep.ran) {
        return result;
    }

    result.stats.ran = true;
    result.stats.engine = cur_rep.engine;

    std::string cur_code = orig_block.code;
    std::string best_code = cur_code;
    CompileReport best_rep = cur_rep;
    CompileReport last_rep = cur_rep;

    std::unordered_map<uint64_t, int> seen_hashes;

    // Loop while not yet passing both compilation & tests
    while (!(cur_rep.compiled_ok && cur_rep.tests_ok) &&
           gen_patch_fn &&
           result.stats.patches_applied < cfg.max_total_patches) {
        if (cancel && cancel->load(std::memory_order_relaxed)) break;

        const CompileError prev_err = cur_rep.first_error;
        const uint64_t err_hash = prev_err.hash;
        int prior_tries = seen_hashes[err_hash];
        if (prior_tries >= cfg.max_retries_per_error) {
            break;
        }

        const bool is_retry = (prior_tries >= 1);
        const float temp = is_retry ? cfg.retry_temp : 0.0f;

        patch_detail::LineBuffer lb = patch_detail::split_code_lines(cur_code);
        auto win = patch_detail::compute_window(
            lb, prev_err.line, cfg.context_radius_lines, is_retry, lang_family);

        emit_status("Patching " + cur_rep.engine + " error at line " +
                    std::to_string(prev_err.line) + " (attempt " +
                    std::to_string(result.stats.patches_applied + 1) + ")...");

        std::string patch_prompt = patch_detail::build_patch_prompt(
            orig_block, prev_err, lb, win.first, win.second, is_retry);

        seen_hashes[err_hash] = prior_tries + 1;
        std::string raw_patch = gen_patch_fn(patch_prompt, temp, 384);
        result.stats.patches_applied++;

        patch_detail::ParsedPatch parsed = patch_detail::parse_patch_response(
            raw_patch, win.first, win.second, static_cast<int>(lb.lines.size()));

        std::string next_code = parsed.valid
            ? patch_detail::apply_line_patch(lb, parsed)
            : cur_code;

        if (!parsed.valid || next_code == cur_code) {
            // No-op / unparseable patch -> treat as repeat error & roll back
            result.stats.repeat_loops_caught++;
            result.stats.rollbacks++;
            emit_status("Repeat/empty patch detected — rolling back and widening context");
            continue;
        }

        CodeBlock next_block = orig_block;
        next_block.code = next_code;

        CompileReport next_rep = verify_code_block(next_block, user_prompt, cancel);
        result.stats.compile_attempts++;
        last_rep = next_rep;

        if (patch_detail::is_better_report(next_rep, best_rep)) {
            best_code = next_code;
            best_rep = next_rep;
        }

        if (next_rep.compiled_ok && next_rep.tests_ok) {
            cur_code = next_code;
            cur_rep = next_rep;
            break;
        }

        // Guard 2: Spot repeat error hash or regression -> UNDO immediately
        bool same_error = (!next_rep.first_error.message.empty() &&
                           next_rep.first_error.hash == prev_err.hash);
        bool compile_regressed = (cur_rep.compiled_ok && !next_rep.compiled_ok);
        bool tests_regressed = (cur_rep.compiled_ok && next_rep.compiled_ok &&
                                (next_rep.tests_failed > cur_rep.tests_failed ||
                                 next_rep.tests_passed < cur_rep.tests_passed));

        if (same_error || compile_regressed || tests_regressed) {
            if (same_error) result.stats.repeat_loops_caught++;
            result.stats.rollbacks++;
            emit_status(same_error
                ? "Repeat error hash caught — rolling back patch"
                : "Patch caused regression — rolling back");
            // Keep cur_code and cur_rep unchanged (UNDO!)
            continue;
        }

        // Genuine forward progress (new error or fewer failures) -> accept candidate
        cur_code = next_code;
        cur_rep = next_rep;
    }

    // Guard 3: Always keep the last best compiling version
    if (patch_detail::is_better_report(best_rep, cur_rep) ||
        (result.stats.patches_applied > 0 && patch_detail::is_better_report(best_rep, last_rep))) {
        cur_code = best_code;
        cur_rep = best_rep;
        result.stats.restored_best = true;
    }

    if (cur_code != orig_block.code) {
        result.final_text = splice_code_into_markdown(initial_reply, orig_block, cur_code);
    }

    result.stats.compiled_ok = cur_rep.compiled_ok;
    result.stats.tests_ok = cur_rep.tests_ok;
    result.stats.tests_passed = cur_rep.tests_passed;
    result.stats.tests_failed = cur_rep.tests_failed;
    result.stats.wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    result.stats.badge = patch_detail::format_badge(result.stats);
    if (!cur_rep.tests_ok) {
        result.stats.remaining_error = patch_detail::format_remaining_error(cur_rep.first_error);
    }

    emit_status(result.stats.badge);
    return result;
}

} // namespace orochi
