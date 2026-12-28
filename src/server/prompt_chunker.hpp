#pragma once
// prompt_chunker.hpp — Pure C++17 percentage-based >5K prompt & chat history chunker.
// Zero Metal, HTTP, tokenizer, or engine dependencies (strict SOLID + DIP).

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <functional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace orochi {

struct ChunkConfig {
    bool   enabled          = false; // Caller enables via toggle/flag
    size_t threshold_tokens = 5000;
    int    peel_pct         = 20;    // Clamped to [10, 50]
    size_t max_brief_tokens = 384;
};

struct ChunkResult {
    bool        chunked       = false;
    size_t      orig_tokens   = 0;
    size_t      peeled_tokens = 0;
    size_t      final_tokens  = 0;
    double      wall_ms       = 0.0;
    std::string summary;             // e.g. "Chunked 7586 -> 6310 tok (20% brief + 80% prompt)"
};

using TokenCountFn = std::function<size_t(const std::string&)>;
using SummarizeFn  = std::function<std::string(const std::string& prompt, size_t max_tokens)>;
using ChatMessage  = std::pair<std::string, std::string>; // {role, content}

namespace chunk_detail {

inline int clamp_peel_pct(int pct) {
    if (pct < 10) return 10;
    if (pct > 50) return 50;
    return pct;
}

inline size_t count_tokens(const std::string& text, const TokenCountFn& count_fn) {
    if (count_fn) return count_fn(text);
    if (text.empty()) return 0;
    return std::max<size_t>(1, text.size() / 4);
}

inline size_t abs_diff(size_t a, size_t b) {
    return (a > b) ? (a - b) : (b - a);
}

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
}

inline bool is_utf8_cont(unsigned char c) {
    return (c & 0xC0u) == 0x80u;
}

inline std::string trim_ws(const std::string& s) {
    size_t lo = 0;
    while (lo < s.size() && std::isspace(static_cast<unsigned char>(s[lo]))) ++lo;
    size_t hi = s.size();
    while (hi > lo && std::isspace(static_cast<unsigned char>(s[hi - 1]))) --hi;
    return s.substr(lo, hi - lo);
}

inline std::string trim_outer_newlines(const std::string& s) {
    size_t lo = 0;
    while (lo < s.size() && (s[lo] == '\n' || s[lo] == '\r')) ++lo;
    size_t hi = s.size();
    while (hi > lo && (s[hi - 1] == '\n' || s[hi - 1] == '\r')) --hi;
    return s.substr(lo, hi - lo);
}

inline bool has_non_ws_prefix(const std::string& text, size_t pos) {
    for (size_t i = 0; i < pos && i < text.size(); ++i) {
        if (!std::isspace(static_cast<unsigned char>(text[i]))) return true;
    }
    return false;
}

// Snap a byte offset to the nearest valid UTF-8 codepoint boundary strictly inside (0, n).
// Returns 0 if the entire string is a single codepoint and cannot be split without corruption.
inline size_t snap_utf8_boundary(const std::string& text, size_t pos) {
    const size_t n = text.size();
    if (n <= 1) return 0;
    if (pos >= n) pos = n - 1;
    if (pos == 0) pos = 1;

    size_t back = pos;
    while (back > 0 && is_utf8_cont(static_cast<unsigned char>(text[back]))) {
        --back;
    }
    size_t fwd = pos;
    while (fwd < n && is_utf8_cont(static_cast<unsigned char>(text[fwd]))) {
        ++fwd;
    }

    const bool back_ok = (back > 0 && back < n);
    const bool fwd_ok  = (fwd > 0 && fwd < n);
    if (back_ok && fwd_ok) {
        return (pos - back <= fwd - pos) ? back : fwd;
    }
    if (back_ok) return back;
    if (fwd_ok)  return fwd;
    return 0;
}

// Find nearest paragraph break (\n\n or \r\n\r\n) whose split offset is within [lo, hi].
// Returns 0 if none found.
inline size_t find_double_newline(const std::string& text, size_t target, size_t lo, size_t hi) {
    const size_t n = text.size();
    size_t best_pos  = 0;
    size_t best_dist = n + 1;

    size_t i = 0;
    while (i < n) {
        if (text[i] != '\n') {
            ++i;
            continue;
        }
        bool is_para = false;
        if (i + 1 < n && text[i + 1] == '\n') {
            is_para = true;
        } else if (i + 2 < n && text[i + 1] == '\r' && text[i + 2] == '\n') {
            is_para = true;
        }
        if (!is_para) {
            ++i;
            continue;
        }
        // Advance past the full blank-line run so tail begins cleanly on the next paragraph.
        size_t end = i + 1;
        while (end < n && (text[end] == '\n' || text[end] == '\r')) {
            ++end;
        }
        if (end < n && has_non_ws_prefix(text, i) && end >= lo && end <= hi) {
            const size_t d = abs_diff(end, target);
            if (d < best_dist) {
                best_dist = d;
                best_pos  = end;
            }
        }
        i = end;
    }
    return best_pos;
}

// Find nearest single newline (\n) whose split offset (p + 1) lies within [lo, hi] and < n.
// Returns 0 if none found.
inline size_t find_single_newline(const std::string& text, size_t target, size_t lo, size_t hi) {
    const size_t n = text.size();
    size_t best_pos  = 0;
    size_t best_dist = n + 1;

    const size_t scan_lo = (lo > 0) ? (lo - 1) : 0;
    const size_t scan_hi = std::min<size_t>(hi, n - 1);
    for (size_t i = scan_lo; i < scan_hi; ++i) {
        if (text[i] == '\n') {
            const size_t pos = i + 1;
            if (pos >= lo && pos <= hi && pos < n) {
                const size_t d = abs_diff(pos, target);
                if (d < best_dist) {
                    best_dist = d;
                    best_pos  = pos;
                }
            }
        }
    }
    return best_pos;
}

// Find nearest ASCII space/tab within [lo, hi] when a text has no newlines in range.
// Returns 0 if none found.
inline size_t find_whitespace_split(const std::string& text, size_t target, size_t lo, size_t hi) {
    const size_t n = text.size();
    size_t best_pos  = 0;
    size_t best_dist = n + 1;

    const size_t scan_lo = (lo > 0) ? (lo - 1) : 0;
    const size_t scan_hi = std::min<size_t>(hi, n - 1);
    for (size_t i = scan_lo; i < scan_hi; ++i) {
        if (text[i] == ' ' || text[i] == '\t') {
            const size_t pos = i + 1;
            if (pos >= lo && pos <= hi && pos < n &&
                !is_utf8_cont(static_cast<unsigned char>(text[pos]))) {
                const size_t d = abs_diff(pos, target);
                if (d < best_dist) {
                    best_dist = d;
                    best_pos  = pos;
                }
            }
        }
    }
    return best_pos;
}

inline std::string build_spec_brief_prompt(const std::string& head, size_t max_brief_tokens) {
    const std::string trimmed = trim_outer_newlines(head);
    std::string p;
    p.reserve(trimmed.size() + 512);
    p += "Compress the following specification excerpt into a tight, lossless bullet brief ";
    p += "(<= " + std::to_string(max_brief_tokens) + " tokens).\n";
    p += "STRICT RULES:\n";
    p += "- Preserve ALL exact error strings, column/line rules, function/class/symbol names, ";
    p += "numbers, edge cases, and constraints verbatim.\n";
    p += "- No filler, no preamble, and no code generation.\n";
    p += "- Output only the compressed technical brief.\n\n";
    p += "<excerpt>\n";
    p += trimmed;
    p += "\n</excerpt>\n";
    return p;
}

inline std::string build_history_brief_prompt(const std::string& transcript, size_t max_brief_tokens) {
    const std::string trimmed = trim_outer_newlines(transcript);
    std::string p;
    p.reserve(trimmed.size() + 512);
    p += "Compress the following earlier conversation turns into a concise preserved-facts brief ";
    p += "(<= " + std::to_string(max_brief_tokens) + " tokens).\n";
    p += "STRICT RULES:\n";
    p += "- Keep ALL exact function/class names, error messages, file paths, file/API interfaces, ";
    p += "numbers, and user constraints verbatim.\n";
    p += "- Omit filler and superseded drafts; no code generation.\n";
    p += "- Output only the compressed facts brief.\n\n";
    p += "<earlier_history>\n";
    p += trimmed;
    p += "\n</earlier_history>\n";
    return p;
}

inline std::string invoke_summarizer(const SummarizeFn& sum_fn,
                                     const std::string& prompt,
                                     size_t max_tokens) {
    if (!sum_fn || max_tokens == 0) return {};
    try {
        return trim_ws(sum_fn(prompt, max_tokens));
    } catch (...) {
        return {};
    }
}

inline bool is_system_role(const std::string& role) {
    return role == "system" || role == "developer";
}

inline bool has_tool_call_markers(const std::vector<ChatMessage>& msgs) {
    static const char* const kMarkers[] = {
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "[TOOL_CALLS]",
        "<|tool_call|>",
        "<|call|>",
        "<function_call>",
        "\"tool_calls\"",
        "\"tool_call_id\"",
        "\"function_call\"",
    };
    for (const auto& m : msgs) {
        if (m.first == "tool" || m.first == "function") return true;
        for (const char* marker : kMarkers) {
            if (m.second.find(marker) != std::string::npos) return true;
        }
    }
    return false;
}

inline size_t sum_message_tokens(const std::vector<ChatMessage>& msgs,
                                 const TokenCountFn& count_fn) {
    size_t total = 0;
    for (const auto& m : msgs) {
        total += count_tokens(m.second, count_fn);
    }
    return total;
}

inline char ascii_lower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
}

inline bool starts_with_ci(const std::string& s, size_t offset, const char* prefix) {
    size_t i = 0;
    while (prefix[i] != '\0') {
        if (offset + i >= s.size()) return false;
        if (ascii_lower(static_cast<unsigned char>(s[offset + i])) !=
            ascii_lower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
        ++i;
    }
    return true;
}

inline bool contains_ci(const std::string& s, const char* needle) {
    if (needle[0] == '\0') return true;
    const size_t n = s.size();
    size_t m = 0;
    while (needle[m] != '\0') ++m;
    if (m > n) return false;
    const char first = ascii_lower(static_cast<unsigned char>(needle[0]));
    for (size_t i = 0; i + m <= n; ++i) {
        if (ascii_lower(static_cast<unsigned char>(s[i])) != first) continue;
        bool ok = true;
        for (size_t j = 1; j < m; ++j) {
            if (ascii_lower(static_cast<unsigned char>(s[i + j])) !=
                ascii_lower(static_cast<unsigned char>(needle[j]))) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

inline std::string collapse_ws_preserve_literals(const std::string& raw) {
    size_t lo = 0;
    while (lo < raw.size() && std::isspace(static_cast<unsigned char>(raw[lo]))) ++lo;
    size_t hi = raw.size();
    while (hi > lo && std::isspace(static_cast<unsigned char>(raw[hi - 1]))) --hi;
    if (lo >= hi) return {};

    std::string out;
    out.reserve(hi - lo);
    char in_quote = 0;
    bool prev_ws  = false;
    for (size_t i = lo; i < hi; ++i) {
        const char c = raw[i];
        if (in_quote != 0) {
            out.push_back(c);
            if (c == in_quote && (i == lo || raw[i - 1] != '\\')) {
                in_quote = 0;
            }
            prev_ws = false;
            continue;
        }
        if (c == '"' || c == '`') {
            in_quote = c;
            out.push_back(c);
            prev_ws = false;
        } else if (c == ' ' || c == '\t') {
            if (!prev_ws) {
                out.push_back(' ');
                prev_ws = true;
            }
        } else {
            out.push_back(c);
            prev_ws = false;
        }
    }
    return out;
}

inline bool is_decorative_divider(const std::string& line) {
    if (line.empty()) return true;
    bool has_alnum = false;
    bool all_div   = true;
    bool all_tick  = true;
    for (unsigned char c : line) {
        if (std::isalnum(c)) {
            has_alnum = true;
            break;
        }
        if (c != '`') all_tick = false;
        if (c != '-' && c != '=' && c != '_' && c != '*' &&
            c != '~' && c != '#' && c != '+' && c != '|' && c != ' ') {
            all_div = false;
        }
    }
    if (has_alnum) return false;
    return all_div || all_tick;
}

inline bool is_markdown_heading(const std::string& line) {
    if (line.empty() || line[0] != '#') return false;
    size_t i = 0;
    while (i < line.size() && i < 6 && line[i] == '#') ++i;
    if (i < line.size() && line[i] == ' ') {
        for (size_t j = i + 1; j < line.size(); ++j) {
            if (std::isalnum(static_cast<unsigned char>(line[j]))) return true;
        }
    }
    return false;
}

inline bool is_numbered_or_bulleted(const std::string& line) {
    if (line.size() >= 2 && (line[0] == '-' || line[0] == '*' || line[0] == '+') && line[1] == ' ') {
        return true;
    }
    // UTF-8 bullet "• " (E2 80 A2 20)
    if (line.size() >= 4 &&
        static_cast<unsigned char>(line[0]) == 0xE2 &&
        static_cast<unsigned char>(line[1]) == 0x80 &&
        static_cast<unsigned char>(line[2]) == 0xA2 &&
        line[3] == ' ') {
        return true;
    }
    size_t i = 0;
    while (i < line.size() && i < 4 && std::isdigit(static_cast<unsigned char>(line[i]))) ++i;
    if (i > 0 && i + 1 < line.size() && (line[i] == '.' || line[i] == ')') && line[i + 1] == ' ') {
        return true;
    }
    return false;
}

inline bool is_declaration_line(const std::string& line) {
    size_t off = 0;
    if (line.size() >= 2 && (line[0] == '-' || line[0] == '*') && line[1] == ' ') {
        off = 2;
    }
    if (off < line.size() && line[off] == '@' && off + 1 < line.size() &&
        std::isalpha(static_cast<unsigned char>(line[off + 1]))) {
        return true;
    }
    static const char* const kModifiers[] = {
        "export ", "pub ", "public ", "private ", "protected ",
        "static ", "async ", "inline ", "virtual ", "abstract ",
        "final ", "const ", "extern ", "override ", "default "
    };
    bool advanced = true;
    while (advanced) {
        advanced = false;
        for (const char* mod : kModifiers) {
            if (starts_with_ci(line, off, mod)) {
                size_t len = 0;
                while (mod[len] != '\0') ++len;
                off += len;
                advanced = true;
                break;
            }
        }
    }
    static const char* const kDeclPrefixes[] = {
        "def ", "class ", "fn ", "func ", "function ",
        "struct ", "enum ", "interface ", "trait ", "type ",
        "impl ", "protocol ", "module ", "namespace ", "record ",
        "typedef ", "using ", "template<"
    };
    for (const char* kw : kDeclPrefixes) {
        if (starts_with_ci(line, off, kw)) return true;
    }
    return false;
}

inline bool is_section_header_line(const std::string& line) {
    static const char* const kHeaders[] = {
        "section ", "section:", "rule ", "rule:", "rules:",
        "requirement", "constraint", "specification", "spec:",
        "part ", "phase ", "step ", "note:", "important:", "warning:",
        "input:", "output:", "returns:", "error:", "errors:", "edge case"
    };
    for (const char* h : kHeaders) {
        if (starts_with_ci(line, 0, h)) return true;
    }
    return false;
}

inline bool has_exact_error_or_literal(const std::string& line) {
    if (line.find('`') != std::string::npos || line.find('"') != std::string::npos) {
        return true;
    }
    static const char* const kErrTokens[] = {
        "error", "exception", "raises", "raise ", "throw", "panic", "errno", "fail"
    };
    for (const char* tok : kErrTokens) {
        if (contains_ci(line, tok)) return true;
    }
    return false;
}

inline bool has_structural_colon(const std::string& line) {
    const size_t pos = line.find(':');
    if (pos == std::string::npos || pos == 0 || pos > 48) return false;
    if (pos + 2 < line.size() && line[pos + 1] == '/' && line[pos + 2] == '/') {
        return false;
    }
    return true;
}

inline int compute_symbol_density(const std::string& line) {
    if (line.empty()) return 0;
    size_t signal = 0;
    for (size_t i = 0; i < line.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(line[i]);
        if (std::isdigit(c)) {
            ++signal;
        } else if (c == '_' || c == '(' || c == ')' || c == '[' || c == ']' ||
                   c == '{' || c == '}' || c == '<' || c == '>' || c == '=' ||
                   c == '/' || c == '\\' || c == ':' || c == ';' || c == '@' ||
                   c == '$' || c == '%' || c == '&' || c == '|' || c == '^' ||
                   c == '!' || c == '?') {
            signal += 2;
        } else if (i > 0 && std::isupper(c) &&
                   std::islower(static_cast<unsigned char>(line[i - 1]))) {
            signal += 2;
        }
    }
    return static_cast<int>((signal * 100) / line.size());
}

inline std::string truncate_line_clean(const std::string& line, size_t limit) {
    if (line.size() <= limit) return line;
    if (limit <= 4) return line.substr(0, limit);
    const size_t target = limit - 3;
    size_t cut = target;
    const size_t min_cut = (target * 3) / 4;
    while (cut > min_cut && line[cut] != ' ') --cut;
    if (cut == min_cut && line[cut] != ' ') {
        cut = snap_utf8_boundary(line, target);
        if (cut == 0 || cut > target) cut = target;
    }
    while (cut > 0 && line[cut - 1] == ' ') --cut;
    if (cut == 0) cut = target;
    return line.substr(0, cut) + "...";
}

} // namespace chunk_detail

// Deterministic <2 ms CPU extractive compressor for peeled prompt/history heads.
// Pure structural heuristics (zero static language whitelists):
//   - Priority 1: headings, section/rule headers, declarations, error/literal lines,
//                 numbered/bulleted constraints, and structural label colons.
//   - Priority 2: compact non-empty lines with high symbol/identifier density.
//   - Drops blank lines, decorative dividers, repetitive filler prose, and extra whitespace.
//   - Packs highest-signal lines in original order up to min(max_chars, 55% of head.size()).
inline std::string compress_head_extractive(const std::string& head, size_t max_chars) {
    if (head.empty() || max_chars == 0) return {};

    const size_t budget = std::min<size_t>(max_chars, (head.size() * 55) / 100);
    if (budget == 0) return {};

    struct LineCand {
        size_t      orig_idx;
        int         tier;   // 1 = high-signal structural, 2 = compact high-density, 3 = fallback prose
        int         score;
        std::string text;
    };

    std::vector<LineCand> cands;
    cands.reserve(128);
    std::unordered_set<std::string> seen_exact;
    std::unordered_set<std::string> seen_prose_prefix;

    const size_t max_line_len = std::max<size_t>(160, budget / 2);

    size_t pos      = 0;
    size_t line_idx = 0;
    const size_t n  = head.size();
    while (pos <= n) {
        size_t nl        = head.find('\n', pos);
        const size_t end = (nl == std::string::npos) ? n : nl;
        std::string raw  = head.substr(pos, end - pos);
        if (!raw.empty() && raw.back() == '\r') raw.pop_back();

        std::string clean = chunk_detail::collapse_ws_preserve_literals(raw);
        if (!clean.empty() && !chunk_detail::is_decorative_divider(clean)) {
            if (seen_exact.insert(clean).second) {
                int p1_score = 0;
                if (chunk_detail::is_markdown_heading(clean))        p1_score += 95;
                if (chunk_detail::is_declaration_line(clean))        p1_score += 90;
                if (chunk_detail::is_section_header_line(clean))     p1_score += 80;
                if (chunk_detail::has_exact_error_or_literal(clean)) p1_score += 85;
                if (chunk_detail::is_numbered_or_bulleted(clean))    p1_score += 55;
                if (chunk_detail::has_structural_colon(clean))       p1_score += 50;

                const int density = chunk_detail::compute_symbol_density(clean);

                if (p1_score > 0) {
                    int score = 100 + p1_score + std::min(30, density / 2);
                    if (clean.size() > 240) score -= 25;
                    if (clean.size() > max_line_len) {
                        clean = chunk_detail::truncate_line_clean(clean, max_line_len);
                    }
                    cands.push_back({line_idx, 1, score, std::move(clean)});
                } else {
                    std::string pfx = clean.substr(0, std::min<size_t>(48, clean.size()));
                    for (char& ch : pfx) ch = chunk_detail::ascii_lower(static_cast<unsigned char>(ch));
                    if (seen_prose_prefix.insert(pfx).second) {
                        if (density >= 12 || (clean.size() <= 110 && density >= 6)) {
                            int score = 20 + std::min(70, density * 2);
                            if (clean.size() > max_line_len) {
                                clean = chunk_detail::truncate_line_clean(clean, max_line_len);
                            }
                            cands.push_back({line_idx, 2, score, std::move(clean)});
                        } else if (clean.size() <= 140) {
                            cands.push_back({line_idx, 3, 5 + density, std::move(clean)});
                        }
                    }
                }
            }
        }

        ++line_idx;
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }

    if (cands.empty()) {
        std::string flat = chunk_detail::collapse_ws_preserve_literals(head);
        if (flat.empty()) return {};
        return chunk_detail::truncate_line_clean(flat, budget);
    }

    std::vector<size_t> order(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (cands[a].tier != cands[b].tier) return cands[a].tier < cands[b].tier;
        if (cands[a].score != cands[b].score) return cands[a].score > cands[b].score;
        return cands[a].orig_idx < cands[b].orig_idx;
    });

    std::vector<size_t> chosen;
    chosen.reserve(cands.size());
    size_t used          = 0;
    size_t signal_chosen = 0;

    for (size_t idx : order) {
        const auto& c = cands[idx];
        if (c.tier == 3 && signal_chosen > 0) {
            continue;
        }
        const size_t sep  = chosen.empty() ? 0 : 1;
        const size_t need = sep + c.text.size();
        if (used + need <= budget) {
            chosen.push_back(idx);
            used += need;
            if (c.tier <= 2) ++signal_chosen;
        } else if (chosen.empty() && budget > 8) {
            cands[idx].text = chunk_detail::truncate_line_clean(c.text, budget);
            chosen.push_back(idx);
            used = cands[idx].text.size();
            break;
        }
    }

    if (chosen.empty()) return {};

    std::sort(chosen.begin(), chosen.end(), [&](size_t a, size_t b) {
        return cands[a].orig_idx < cands[b].orig_idx;
    });

    std::string out;
    out.reserve(used);
    for (size_t i = 0; i < chosen.size(); ++i) {
        if (i > 0) out.push_back('\n');
        out += cands[chosen[i]].text;
    }
    return out;
}

// Split text into {head, tail} at the nearest paragraph (\n\n) or line (\n) boundary
// within +/-5% of pct. Never splits mid-line when a newline exists, and never splits
// mid-UTF-8 codepoint. Preserves exact content (head + tail == text).
inline std::pair<std::string, std::string> split_at_pct_boundary(const std::string& text, int pct) {
    const size_t n = text.size();
    if (n == 0 || pct <= 0) return {"", text};
    if (pct >= 100) return {text, ""};

    const size_t target = (n * static_cast<size_t>(pct)) / 100;
    const size_t delta  = std::max<size_t>(1, (n * 5) / 100);
    const size_t lo     = (target > delta) ? (target - delta) : 1;
    const size_t hi     = std::min<size_t>(n - 1, target + delta);

    // 1. Prefer nearest paragraph break (\n\n / \r\n\r\n) inside +/-5% window.
    size_t pos = chunk_detail::find_double_newline(text, target, lo, hi);

    // 2. Fallback: nearest single newline (\n) inside +/-5% window.
    if (pos == 0) {
        pos = chunk_detail::find_single_newline(text, target, lo, hi);
    }

    // 3. Fallback: nearest single newline anywhere in a safe range so we never split mid-line.
    if (pos == 0) {
        const int    max_pct = std::min(95, pct + 40);
        const size_t wide_hi = std::min<size_t>(n - 1, std::max<size_t>(hi, (n * static_cast<size_t>(max_pct)) / 100));
        pos = chunk_detail::find_single_newline(text, target, 1, wide_hi);
    }

    // 4. Single-line text (no newlines in range): split at whitespace in +/-5% window if available.
    if (pos == 0) {
        pos = chunk_detail::find_whitespace_split(text, target, lo, hi);
    }

    // 5. Continuous single-line text without whitespace: snap safely to a UTF-8 codepoint boundary.
    if (pos == 0) {
        pos = chunk_detail::snap_utf8_boundary(text, target);
    }

    if (pos == 0 || pos >= n) {
        return {"", text};
    }
    return {text.substr(0, pos), text.substr(pos)};
}

// Chunk a single prompt when it exceeds cfg.threshold_tokens by compressing the first
// cfg.peel_pct% into a lossless brief and keeping the remaining (100 - peel_pct)% verbatim.
inline std::string chunk_single_prompt(const std::string& prompt,
                                       const ChunkConfig& cfg,
                                       const TokenCountFn& count_fn,
                                       const SummarizeFn& sum_fn,
                                       ChunkResult& out) {
    const auto t0 = std::chrono::steady_clock::now();
    out = ChunkResult{};
    out.orig_tokens  = chunk_detail::count_tokens(prompt, count_fn);
    out.final_tokens = out.orig_tokens;

    if (!cfg.enabled || prompt.empty() || out.orig_tokens <= cfg.threshold_tokens) {
        out.wall_ms = chunk_detail::elapsed_ms(t0);
        return prompt;
    }

    const int pct = chunk_detail::clamp_peel_pct(cfg.peel_pct);
    auto [head, tail] = split_at_pct_boundary(prompt, pct);
    if (head.empty() || tail.empty()) {
        out.wall_ms = chunk_detail::elapsed_ms(t0);
        return prompt;
    }

    std::string brief;
    if (sum_fn) {
        const std::string comp_prompt = chunk_detail::build_spec_brief_prompt(head, cfg.max_brief_tokens);
        brief = chunk_detail::invoke_summarizer(sum_fn, comp_prompt, cfg.max_brief_tokens);
    } else {
        const size_t max_chars = std::min<size_t>(cfg.max_brief_tokens * 4, head.size() / 2);
        brief = compress_head_extractive(head, max_chars);
    }

    // Safe fallback: never degrade if summarizer fails or fails to shrink head.
    if (brief.empty() || brief.size() >= head.size()) {
        out.wall_ms = chunk_detail::elapsed_ms(t0);
        return prompt;
    }

    std::string assembled;
    assembled.reserve(brief.size() + tail.size() + 128);
    assembled += "[Context Summary (First " + std::to_string(pct) + "% of Spec)]\n";
    assembled += brief;
    assembled += "\n\n[Primary Prompt (Remaining " + std::to_string(100 - pct) + "%)]\n";
    assembled += tail;

    const size_t final_tok = chunk_detail::count_tokens(assembled, count_fn);
    if (final_tok >= out.orig_tokens) {
        out.wall_ms = chunk_detail::elapsed_ms(t0);
        return prompt;
    }

    out.chunked       = true;
    out.peeled_tokens = chunk_detail::count_tokens(head, count_fn);
    out.final_tokens  = final_tok;
    out.wall_ms       = chunk_detail::elapsed_ms(t0);
    out.summary       = "Chunked " + std::to_string(out.orig_tokens) + " -> " +
                        std::to_string(out.final_tokens) + " tok (" +
                        std::to_string(pct) + "% brief + " +
                        std::to_string(100 - pct) + "% prompt)";
    return assembled;
}

// Chunk a chat message history (role/content pairs) when total tokens exceed cfg.threshold_tokens.
// - Safely skips if any message contains tool-call markers or total <= threshold.
// - If the latest message is a single large user turn (> threshold), chunks it via chunk_single_prompt.
// - Otherwise peels the oldest peel_pct% from earliest non-system turns into a preserved-facts brief
//   and keeps the latest (100 - peel_pct)% verbatim.
inline std::vector<ChatMessage> chunk_chat_messages(std::vector<ChatMessage> msgs,
                                                    const ChunkConfig& cfg,
                                                    const TokenCountFn& count_fn,
                                                    const SummarizeFn& sum_fn,
                                                    ChunkResult& out) {
    const auto t0 = std::chrono::steady_clock::now();
    out = ChunkResult{};
    out.orig_tokens  = chunk_detail::sum_message_tokens(msgs, count_fn);
    out.final_tokens = out.orig_tokens;

    if (!cfg.enabled || msgs.empty() || out.orig_tokens <= cfg.threshold_tokens ||
        chunk_detail::has_tool_call_markers(msgs)) {
        out.wall_ms = chunk_detail::elapsed_ms(t0);
        return msgs;
    }

    const int pct = chunk_detail::clamp_peel_pct(cfg.peel_pct);

    // Case 1: Latest turn is itself a large single user prompt (> threshold).
    if (msgs.back().first == "user" &&
        chunk_detail::count_tokens(msgs.back().second, count_fn) > cfg.threshold_tokens) {
        ChunkResult single_res;
        std::string chunked_turn = chunk_single_prompt(msgs.back().second, cfg, count_fn, sum_fn, single_res);
        if (!single_res.chunked) {
            out.wall_ms = chunk_detail::elapsed_ms(t0);
            return msgs;
        }
        msgs.back().second = std::move(chunked_turn);
        out.chunked        = true;
        out.peeled_tokens  = single_res.peeled_tokens;
        out.final_tokens   = chunk_detail::sum_message_tokens(msgs, count_fn);
        out.wall_ms        = chunk_detail::elapsed_ms(t0);
        out.summary        = "Chunked " + std::to_string(out.orig_tokens) + " -> " +
                             std::to_string(out.final_tokens) + " tok (" +
                             std::to_string(pct) + "% brief + " +
                             std::to_string(100 - pct) + "% prompt)";
        return msgs;
    }

    // Case 2: Multi-turn long history — collect earliest non-system turns (never peel the latest turn).
    std::vector<size_t> non_sys;
    non_sys.reserve(msgs.size());
    size_t non_sys_tokens = 0;
    for (size_t i = 0; i < msgs.size(); ++i) {
        if (!chunk_detail::is_system_role(msgs[i].first)) {
            non_sys.push_back(i);
            non_sys_tokens += chunk_detail::count_tokens(msgs[i].second, count_fn);
        }
    }
    if (non_sys.size() <= 1 || non_sys_tokens == 0) {
        out.wall_ms = chunk_detail::elapsed_ms(t0);
        return msgs;
    }

    const size_t target_peel = std::max<size_t>(1, (non_sys_tokens * static_cast<size_t>(pct)) / 100);
    const size_t delta       = std::max<size_t>(1, (non_sys_tokens * 5) / 100);
    const size_t lo_peel     = (target_peel > delta) ? (target_peel - delta) : 1;
    const size_t hi_peel     = target_peel + delta;

    std::string peeled_transcript;
    size_t peeled_tokens    = 0;
    size_t peeled_raw_bytes = 0;
    size_t peeled_full      = 0;
    bool   has_partial      = false;
    std::string partial_tail;

    // Never peel non_sys.back() (keep the latest turn completely intact).
    for (size_t k = 0; k + 1 < non_sys.size(); ++k) {
        const auto& m     = msgs[non_sys[k]];
        const size_t mtok = chunk_detail::count_tokens(m.second, count_fn);

        if (peeled_tokens >= lo_peel) {
            // Already inside target window; include this message only if it lands strictly closer to target.
            if (peeled_tokens + mtok <= hi_peel &&
                chunk_detail::abs_diff(peeled_tokens + mtok, target_peel) <
                chunk_detail::abs_diff(peeled_tokens, target_peel)) {
                peeled_transcript += "[" + m.first + "]: " + m.second + "\n\n";
                peeled_tokens     += mtok;
                peeled_raw_bytes  += m.second.size();
                ++peeled_full;
            }
            break;
        }

        if (peeled_tokens + mtok <= hi_peel) {
            peeled_transcript += "[" + m.first + "]: " + m.second + "\n\n";
            peeled_tokens     += mtok;
            peeled_raw_bytes  += m.second.size();
            ++peeled_full;
            if (peeled_tokens >= target_peel) break;
        } else {
            // Next message alone overshoots target window: cleanly split it at a paragraph/line boundary.
            const size_t need = (target_peel > peeled_tokens) ? (target_peel - peeled_tokens) : 1;
            const int msg_pct = static_cast<int>(std::min<size_t>(95, std::max<size_t>(5, (need * 100) / std::max<size_t>(1, mtok))));
            auto [head, tail] = split_at_pct_boundary(m.second, msg_pct);
            if (!head.empty() && !tail.empty()) {
                peeled_transcript += "[" + m.first + "]: " + head + "\n\n";
                peeled_tokens     += chunk_detail::count_tokens(head, count_fn);
                peeled_raw_bytes  += head.size();
                has_partial        = true;
                partial_tail       = std::move(tail);
            } else if (peeled_full == 0) {
                peeled_transcript += "[" + m.first + "]: " + m.second + "\n\n";
                peeled_tokens     += mtok;
                peeled_raw_bytes  += m.second.size();
                ++peeled_full;
            }
            break;
        }
    }

    if (peeled_tokens == 0 || peeled_raw_bytes == 0 || peeled_full >= non_sys.size()) {
        out.wall_ms = chunk_detail::elapsed_ms(t0);
        return msgs;
    }

    std::string brief;
    if (sum_fn) {
        const std::string comp_prompt = chunk_detail::build_history_brief_prompt(peeled_transcript, cfg.max_brief_tokens);
        brief = chunk_detail::invoke_summarizer(sum_fn, comp_prompt, cfg.max_brief_tokens);
    } else {
        const size_t max_chars = std::min<size_t>(cfg.max_brief_tokens * 4,
                                                  std::min<size_t>(peeled_transcript.size(), peeled_raw_bytes) / 2);
        brief = compress_head_extractive(peeled_transcript, max_chars);
    }

    if (brief.empty() || brief.size() >= peeled_raw_bytes) {
        out.wall_ms = chunk_detail::elapsed_ms(t0);
        return msgs;
    }

    const size_t first_kept_idx = non_sys[peeled_full];
    const std::string brief_block =
        "[Conversation History Summary (Oldest " + std::to_string(pct) + "%)]\n" + brief;

    std::vector<ChatMessage> result;
    result.reserve(msgs.size() - peeled_full + 1);

    // Keep any system/developer messages occurring prior to first_kept_idx.
    for (size_t i = 0; i < first_kept_idx; ++i) {
        if (chunk_detail::is_system_role(msgs[i].first)) {
            result.push_back(msgs[i]);
        }
    }

    const std::string& first_kept_role    = msgs[first_kept_idx].first;
    const std::string& first_kept_content = has_partial ? partial_tail : msgs[first_kept_idx].second;

    if (first_kept_role == "user") {
        result.emplace_back("user", brief_block + "\n\n[Continued Conversation]\n" + first_kept_content);
    } else {
        result.emplace_back("user", brief_block);
        result.emplace_back(first_kept_role, first_kept_content);
    }

    for (size_t i = first_kept_idx + 1; i < msgs.size(); ++i) {
        result.push_back(msgs[i]);
    }

    const size_t final_tok = chunk_detail::sum_message_tokens(result, count_fn);
    if (final_tok >= out.orig_tokens) {
        out.wall_ms = chunk_detail::elapsed_ms(t0);
        return msgs;
    }

    out.chunked       = true;
    out.peeled_tokens = peeled_tokens;
    out.final_tokens  = final_tok;
    out.wall_ms       = chunk_detail::elapsed_ms(t0);
    out.summary       = "Chunked " + std::to_string(out.orig_tokens) + " -> " +
                        std::to_string(out.final_tokens) + " tok (" +
                        std::to_string(pct) + "% history brief + " +
                        std::to_string(100 - pct) + "% verbatim)";
    return result;
}

} // namespace orochi
