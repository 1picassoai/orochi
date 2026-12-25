#ifndef OROCHI_MOLOCH_COMPILER_ACTOR_HPP
#define OROCHI_MOLOCH_COMPILER_ACTOR_HPP

// MOLOCH v0.1 — CompilerActor: zero-dependency C++17 code extraction,
// sandboxed temp-directory compilation/execution, and surgical repair prompts.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <poll.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace orochi::moloch {

struct ExtractedFile {
    std::string path;
    std::string lang;
    std::string content;
};

namespace compiler_detail {

inline std::string trim(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

inline std::string to_lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline std::string shell_quote(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('\'');
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
}

inline std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start <= text.size()) {
        size_t nl = text.find('\n', start);
        if (nl == std::string::npos) {
            std::string line = text.substr(start);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            lines.push_back(std::move(line));
            break;
        }
        std::string line = text.substr(start, nl - start);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(std::move(line));
        start = nl + 1;
    }
    return lines;
}

inline bool is_safe_path_char(char c) {
    unsigned char uc = static_cast<unsigned char>(c);
    return std::isalnum(uc) || c == '_' || c == '-' || c == '.' || c == '+';
}

// Generic filename.<ext> validator and path sanitizer (ZERO static extension whitelist).
// Rejects URLs, traversal (`..`), absolute roots, prose abbreviations, and shell metacharacters.
inline std::string sanitize_generic_filepath(const std::string& raw) {
    std::string s = trim(raw);
    // Strip surrounding quotes, backticks, asterisks, parens, angle brackets, trailing colon/punctuation.
    while (!s.empty() && (s.front() == '`' || s.front() == '"' || s.front() == '\'' ||
                          s.front() == '*' || s.front() == '(' || s.front() == '[' ||
                          s.front() == '<')) {
        s.erase(s.begin());
    }
    while (!s.empty() && (s.back() == '`' || s.back() == '"' || s.back() == '\'' ||
                          s.back() == '*' || s.back() == ')' || s.back() == ']' ||
                          s.back() == '>' || s.back() == ':' || s.back() == ',' ||
                          s.back() == ';')) {
        s.pop_back();
    }
    s = trim(s);
    if (s.empty() || s.size() > 240) return "";

    // Reject URLs, email addresses, C++ scoped names, and call expressions.
    if (s.find("://") != std::string::npos ||
        s.find("::") != std::string::npos ||
        s.find('@') != std::string::npos ||
        s.find('(') != std::string::npos ||
        s.find(')') != std::string::npos ||
        s.find(' ') != std::string::npos ||
        s.find('\t') != std::string::npos) {
        return "";
    }

    // Normalize backslashes to forward slashes.
    for (char& c : s) {
        if (c == '\\') c = '/';
    }

    // Split into clean relative path segments, stripping leading `/` and any `.` or `..`.
    std::vector<std::string> parts;
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t slash = s.find('/', pos);
        std::string seg = (slash == std::string::npos) ? s.substr(pos) : s.substr(pos, slash - pos);
        if (!seg.empty() && seg != "." && seg != "..") {
            // Reject any segment containing unsafe characters or embedded "..".
            if (seg.find("..") != std::string::npos) return "";
            for (char c : seg) {
                if (!is_safe_path_char(c)) return "";
            }
            parts.push_back(std::move(seg));
        }
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }

    if (parts.empty()) return "";

    // Validate final basename generically as `<stem>.<ext>` (no extension whitelist).
    const std::string& base = parts.back();
    size_t dot = base.rfind('.');
    if (dot == std::string::npos || dot == 0 || dot + 1 >= base.size()) {
        return "";
    }
    std::string stem = base.substr(0, dot);
    std::string ext = base.substr(dot + 1);

    // Stem must contain at least one alphanumeric char; avoid abbreviations like `e.g` or `i.e`.
    bool stem_has_alnum = false;
    for (char c : stem) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            stem_has_alnum = true;
            break;
        }
    }
    if (!stem_has_alnum) return "";
    if (parts.size() == 1 && stem.size() == 1 && ext.size() == 1 &&
        (to_lower(base) == "e.g" || to_lower(base) == "i.e")) {
        return "";
    }

    // Extension must start with an ASCII letter and consist of [A-Za-z0-9_+-], length 1..16.
    // This generically accepts any language/config/shader extension while rejecting floats (3.14) and versions (v1.2).
    if (ext.empty() || ext.size() > 16) return "";
    if (!std::isalpha(static_cast<unsigned char>(ext[0]))) return "";
    for (char c : ext) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (!(std::isalnum(uc) || c == '_' || c == '+' || c == '-')) return "";
    }

    // Reassemble clean relative path.
    std::string clean;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) clean.push_back('/');
        clean += parts[i];
    }
    return clean;
}

// Extract a generic path from a markdown/text line (heading, bold, backtick, File: prefix, or token).
inline std::string extract_path_from_header_line(const std::string& raw_line) {
    std::string line = trim(raw_line);
    if (line.empty()) return "";

    // 1. Prefer backtick-wrapped spans: `path/to/file.ext`
    {
        size_t p = 0;
        while ((p = line.find('`', p)) != std::string::npos) {
            size_t q = line.find('`', p + 1);
            if (q == std::string::npos) break;
            std::string cand = sanitize_generic_filepath(line.substr(p + 1, q - p - 1));
            if (!cand.empty()) return cand;
            p = q + 1;
        }
    }

    // 2. Check bold spans: **path/to/file.ext**
    {
        size_t p = 0;
        while ((p = line.find("**", p)) != std::string::npos) {
            size_t q = line.find("**", p + 2);
            if (q == std::string::npos) break;
            std::string inner = trim(line.substr(p + 2, q - p - 2));
            // Strip optional "File:" / "Path:" inside bold.
            std::string low = to_lower(inner);
            if (low.rfind("file:", 0) == 0) inner = trim(inner.substr(5));
            else if (low.rfind("filename:", 0) == 0) inner = trim(inner.substr(9));
            else if (low.rfind("path:", 0) == 0) inner = trim(inner.substr(5));
            std::string cand = sanitize_generic_filepath(inner);
            if (!cand.empty()) return cand;
            p = q + 2;
        }
    }

    // 3. Recognize structured header prefixes: markdown heading (#+), list bullet (-/*), numbering (1.), File:/Path:
    bool structured = false;
    std::string work = line;
    if (!work.empty() && work[0] == '#') {
        structured = true;
        size_t i = 0;
        while (i < work.size() && work[i] == '#') ++i;
        work = trim(work.substr(i));
    }
    // Strip leading bullet or numbering like "1. " or "2) " or "- ".
    if (work.size() >= 2 && (work[0] == '-' || work[0] == '*') && std::isspace(static_cast<unsigned char>(work[1]))) {
        structured = true;
        work = trim(work.substr(2));
    } else {
        size_t i = 0;
        while (i < work.size() && std::isdigit(static_cast<unsigned char>(work[i]))) ++i;
        if (i > 0 && i < work.size() && (work[i] == '.' || work[i] == ')') &&
            i + 1 < work.size() && std::isspace(static_cast<unsigned char>(work[i + 1]))) {
            structured = true;
            work = trim(work.substr(i + 2));
        }
    }

    // Strip optional "File:" / "Filename:" / "Path:" label.
    {
        std::string low = to_lower(work);
        if (low.rfind("file:", 0) == 0) {
            structured = true;
            work = trim(work.substr(5));
        } else if (low.rfind("filename:", 0) == 0) {
            structured = true;
            work = trim(work.substr(9));
        } else if (low.rfind("path:", 0) == 0) {
            structured = true;
            work = trim(work.substr(5));
        }
    }

    // Direct single-token path line (e.g. `include/retry_budget.hpp:` or `src/app.rs`).
    {
        std::string direct = sanitize_generic_filepath(work);
        if (!direct.empty()) return direct;
    }

    // Token scan for structured headers (e.g. "### 1. src/retry_budget.cpp (Implementation)")
    // or short header-like lines (<= 8 words).
    std::istringstream iss(work);
    std::vector<std::string> tokens;
    std::string tok;
    while (iss >> tok) tokens.push_back(tok);
    if (structured || tokens.size() <= 6) {
        for (const auto& t : tokens) {
            std::string cand = sanitize_generic_filepath(t);
            if (!cand.empty()) return cand;
        }
    }
    return "";
}

// Parse code-fence header: e.g. "cpp", "cpp include/foo.hpp", "cpp:src/main.cpp",
// "python file=app.py", "rust title=\"src/lib.rs\"", or "include/foo.hpp".
inline void parse_fence_info(const std::string& info_raw, std::string& out_lang, std::string& out_path) {
    out_lang.clear();
    out_path.clear();
    std::string info = trim(info_raw);
    if (info.empty()) return;

    std::istringstream iss(info);
    std::vector<std::string> tokens;
    std::string tok;
    while (iss >> tok) tokens.push_back(tok);
    if (tokens.empty()) return;

    // Handle "lang:path/to/file.ext" in first token.
    size_t colon = tokens[0].find(':');
    if (colon != std::string::npos && colon > 0 && colon + 1 < tokens[0].size()) {
        std::string maybe_path = sanitize_generic_filepath(tokens[0].substr(colon + 1));
        if (!maybe_path.empty()) {
            out_lang = to_lower(tokens[0].substr(0, colon));
            out_path = maybe_path;
            return;
        }
    }

    // Handle fence header that is directly a filename (e.g. ```include/retry_budget.hpp).
    {
        std::string direct = sanitize_generic_filepath(tokens[0]);
        if (!direct.empty()) {
            out_path = direct;
            size_t dot = direct.rfind('.');
            if (dot != std::string::npos && dot + 1 < direct.size()) {
                out_lang = to_lower(direct.substr(dot + 1));
            }
            return;
        }
    }

    // First token is language tag.
    out_lang = to_lower(tokens[0]);

    // Check remaining tokens for explicit path or key=value (file=..., path=..., title=...).
    for (size_t i = 1; i < tokens.size(); ++i) {
        std::string t = tokens[i];
        size_t eq = t.find('=');
        if (eq != std::string::npos && eq + 1 < t.size()) {
            std::string key = to_lower(t.substr(0, eq));
            if (key == "file" || key == "filename" || key == "path" || key == "title") {
                t = t.substr(eq + 1);
            }
        }
        std::string cand = sanitize_generic_filepath(t);
        if (!cand.empty()) {
            out_path = cand;
            return;
        }
    }
}

// Check if a comment line strictly specifies a file path (e.g. `// include/foo.hpp`, `# File: app.py`, `/* src/a.c */`).
inline std::string extract_path_from_comment_line(const std::string& raw_line) {
    std::string line = trim(raw_line);
    if (line.empty()) return "";

    std::string body;
    if (line.rfind("//", 0) == 0) {
        body = trim(line.substr(2));
    } else if (line.rfind("/*", 0) == 0) {
        body = line.substr(2);
        size_t close = body.find("*/");
        if (close != std::string::npos) body = body.substr(0, close);
        body = trim(body);
    } else if (line.rfind("--", 0) == 0) {
        body = trim(line.substr(2));
    } else if (line[0] == '#') {
        // Ignore C/C++ preprocessor directives and shebangs.
        if (line.size() >= 2 && line[1] == '!') return "";
        std::string after = trim(line.substr(1));
        std::string low_after = to_lower(after);
        static const char* const kPreproc[] = {
            "include", "pragma", "define", "undef", "ifdef", "ifndef",
            "if", "elif", "else", "endif", "error", "warning", "line"
        };
        for (const char* kw : kPreproc) {
            size_t len = std::strlen(kw);
            if (low_after.rfind(kw, 0) == 0 &&
                (low_after.size() == len ||
                 std::isspace(static_cast<unsigned char>(low_after[len])) ||
                 low_after[len] == '<' || low_after[len] == '"')) {
                return "";
            }
        }
        body = after;
    } else {
        return "";
    }

    if (body.empty()) return "";
    std::string low = to_lower(body);
    if (low.rfind("file:", 0) == 0) body = trim(body.substr(5));
    else if (low.rfind("filename:", 0) == 0) body = trim(body.substr(9));
    else if (low.rfind("path:", 0) == 0) body = trim(body.substr(5));

    // Must be a single clean path token (avoid grabbing prose comments like "// see foo.hpp for details").
    return sanitize_generic_filepath(body);
}

inline std::string synthesize_default_filename(const std::string& lang_raw, const std::string& content) {
    std::string lang = to_lower(trim(lang_raw));
    if (lang == "cpp" || lang == "c++" || lang == "cxx" || lang == "cc") return "main.cpp";
    if (lang == "hpp" || lang == "hxx" || lang == "hh") return "main.hpp";
    if (lang == "c") return "main.c";
    if (lang == "h") return "main.h";
    if (lang == "py" || lang == "python" || lang == "python3") return "main.py";
    if (lang == "rs" || lang == "rust") return "main.rs";
    if (lang == "go" || lang == "golang") return "main.go";
    if (lang == "js" || lang == "javascript" || lang == "mjs" || lang == "cjs") return "main.js";
    if (lang == "ts" || lang == "typescript") return "main.ts";

    // If no fence lang was provided, infer cleanly from unmistakable code markers.
    if (lang.empty()) {
        if (content.find("#include") != std::string::npos ||
            content.find("#pragma once") != std::string::npos ||
            content.find("int main(") != std::string::npos) {
            return "main.cpp";
        }
        if (content.find("def ") != std::string::npos &&
            (content.find("if __name__") != std::string::npos ||
             content.find("import ") != std::string::npos ||
             content.find("assert ") != std::string::npos)) {
            return "main.py";
        }
    }
    return "snippet.txt";
}

inline std::string infer_lang_from_path(const std::string& path, const std::string& fence_lang) {
    if (!fence_lang.empty()) return to_lower(fence_lang);
    size_t dot = path.rfind('.');
    if (dot != std::string::npos && dot + 1 < path.size()) {
        return to_lower(path.substr(dot + 1));
    }
    return "";
}

inline std::string extension_lower(const std::string& path) {
    size_t slash = path.rfind('/');
    size_t dot = path.rfind('.');
    if (dot == std::string::npos) return "";
    if (slash != std::string::npos && dot < slash) return "";
    return to_lower(path.substr(dot + 1));
}

inline bool is_blank_content(const std::string& s) {
    for (char c : s) {
        if (!std::isspace(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

inline void upsert_dedup_file(std::vector<ExtractedFile>& out,
                              std::unordered_map<std::string, size_t>& index_by_path,
                              ExtractedFile&& f) {
    if (f.path.empty() || is_blank_content(f.content)) return;
    auto it = index_by_path.find(f.path);
    if (it != index_by_path.end()) {
        // Keep the LAST non-empty block for the same relative path.
        out[it->second] = std::move(f);
    } else {
        index_by_path[f.path] = out.size();
        out.push_back(std::move(f));
    }
}

// Fallback extraction when markdown has zero fenced blocks (raw #pragma once / #include multi-file output).
inline std::vector<ExtractedFile> extract_raw_unclosed_fallback(const std::vector<std::string>& lines) {
    std::vector<ExtractedFile> out;
    std::unordered_map<std::string, size_t> index_by_path;

    bool looks_like_cpp = false;
    bool looks_like_py = false;
    for (const auto& l : lines) {
        std::string t = trim(l);
        if (t.rfind("#pragma once", 0) == 0 ||
            t.rfind("#include <", 0) == 0 ||
            t.rfind("#include \"", 0) == 0 ||
            t.find("int main(") != std::string::npos) {
            looks_like_cpp = true;
            break;
        }
        if (t.rfind("def ", 0) == 0 || t.rfind("if __name__", 0) == 0) {
            looks_like_py = true;
        }
    }
    if (!looks_like_cpp && !looks_like_py) return out;

    std::string cur_path;
    std::ostringstream cur_body;
    bool in_code = false;
    bool cur_has_real_code = false;
    int anon_header_idx = 0;

    auto flush_current = [&]() {
        std::string content = cur_body.str();
        if (!is_blank_content(content)) {
            std::string path = cur_path;
            if (path.empty()) {
                path = looks_like_cpp ? "main.cpp" : "main.py";
            }
            ExtractedFile ef;
            ef.path = path;
            ef.lang = infer_lang_from_path(path, looks_like_cpp ? "cpp" : "py");
            ef.content = std::move(content);
            upsert_dedup_file(out, index_by_path, std::move(ef));
        }
        cur_path.clear();
        cur_body.str("");
        cur_body.clear();
        cur_has_real_code = false;
    };

    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string& line = lines[i];
        std::string t = trim(line);

        // Detect explicit file boundary markers: comment path (`// dir/file.ext`), markdown heading, or bold/backtick path.
        std::string comment_path = extract_path_from_comment_line(line);
        std::string header_path;
        if (comment_path.empty() && !t.empty() &&
            (t[0] == '#' || t.rfind("**", 0) == 0 || t[0] == '`')) {
            // Avoid mistaking C++ preprocessor directives for markdown headings.
            bool is_preproc = (t[0] == '#' && t.size() > 1 && std::isalpha(static_cast<unsigned char>(t[1])));
            if (!is_preproc) {
                header_path = extract_path_from_header_line(line);
            }
        }

        if (!comment_path.empty()) {
            flush_current();
            cur_path = comment_path;
            in_code = true;
            cur_body << line << '\n';
            continue;
        }
        if (!header_path.empty()) {
            flush_current();
            cur_path = header_path;
            in_code = true;
            continue;
        }

        // Split on `#pragma once` only if we already accumulated real code in the previous file.
        if (t.rfind("#pragma once", 0) == 0) {
            if (in_code && cur_has_real_code) {
                flush_current();
            }
            if (cur_path.empty()) {
                cur_path = (anon_header_idx == 0) ? "header.hpp"
                                                  : ("header_" + std::to_string(anon_header_idx) + ".hpp");
                ++anon_header_idx;
            }
            in_code = true;
            cur_has_real_code = true;
            cur_body << line << '\n';
            continue;
        }

        // Start collecting once we hit the first recognizable code line.
        if (!in_code) {
            if (t.rfind("#include", 0) == 0 || t.rfind("namespace ", 0) == 0 ||
                t.rfind("class ", 0) == 0 || t.rfind("struct ", 0) == 0 ||
                t.rfind("int main(", 0) == 0 || t.rfind("def ", 0) == 0 ||
                t.rfind("import ", 0) == 0 || t.rfind("from ", 0) == 0) {
                in_code = true;
            }
        }

        if (in_code) {
            if (!t.empty()) cur_has_real_code = true;
            cur_body << line << '\n';
        }
    }

    flush_current();
    return out;
}

class TempDirGuard {
public:
    explicit TempDirGuard(std::filesystem::path dir) : dir_(std::move(dir)) {}
    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
    ~TempDirGuard() {
        if (!dir_.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir_, ec);
        }
    }
    const std::filesystem::path& path() const { return dir_; }

private:
    std::filesystem::path dir_;
};

struct ExecResult {
    int exit_code = -1;
    bool timed_out = false;
    std::string output;
};

// Portable POSIX process runner with hard timeout + process-group kill + output cap.
// Works identically on Linux and macOS without requiring GNU `timeout` binary.
inline ExecResult run_command_with_timeout(const std::string& cmd,
                                           const std::string& workdir,
                                           int timeout_sec) {
    ExecResult res;
    if (timeout_sec < 1) timeout_sec = 1;

#if defined(__unix__) || defined(__APPLE__)
    int pipefd[2];
    if (::pipe(pipefd) != 0) {
        res.exit_code = -1;
        res.output = "pipe() failed";
        return res;
    }

    const char* cmd_cstr = cmd.c_str();
    const char* wd_cstr = workdir.empty() ? nullptr : workdir.c_str();

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        res.exit_code = -1;
        res.output = "fork() failed";
        return res;
    }

    if (pid == 0) {
        // Child process: async-signal-safe calls only.
        ::setpgid(0, 0);
        if (wd_cstr != nullptr) {
            if (::chdir(wd_cstr) != 0) {
                ::_exit(126);
            }
        }
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        if (pipefd[1] != STDOUT_FILENO && pipefd[1] != STDERR_FILENO) {
            ::close(pipefd[1]);
        }
        // Redirect stdin to /dev/null so compiled binaries never hang waiting for input.
        int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            if (devnull != STDIN_FILENO) ::close(devnull);
        }
        ::execl("/bin/sh", "sh", "-c", cmd_cstr, static_cast<char*>(nullptr));
        ::_exit(127);
    }

    // Parent process.
    ::setpgid(pid, pid);
    ::close(pipefd[1]);

    int flags = ::fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) {
        ::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);
    }

    constexpr size_t kMaxCaptureBytes = 65536;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
    bool pipe_open = true;
    int status = 0;
    bool child_exited = false;
    char buf[4096];

    while (pipe_open || !child_exited) {
        if (!child_exited) {
            pid_t w = ::waitpid(pid, &status, WNOHANG);
            if (w == pid) {
                child_exited = true;
            }
        }

        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            res.timed_out = true;
            ::kill(-pid, SIGKILL);
            ::kill(pid, SIGKILL);
            break;
        }

        if (pipe_open) {
            auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            int wait_ms = static_cast<int>(std::min<long long>(rem_ms, 50));
            if (wait_ms < 1) wait_ms = 1;

            struct pollfd pfd;
            pfd.fd = pipefd[0];
            pfd.events = POLLIN | POLLHUP | POLLERR;
            pfd.revents = 0;
            int pr = ::poll(&pfd, 1, wait_ms);
            if (pr > 0) {
                for (;;) {
                    ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
                    if (n > 0) {
                        if (res.output.size() < kMaxCaptureBytes) {
                            size_t keep = std::min<size_t>(static_cast<size_t>(n),
                                                           kMaxCaptureBytes - res.output.size());
                            res.output.append(buf, keep);
                        }
                    } else if (n == 0) {
                        pipe_open = false;
                        break;
                    } else {
                        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                        if (errno == EINTR) continue;
                        pipe_open = false;
                        break;
                    }
                }
            } else if (pr < 0 && errno != EINTR) {
                pipe_open = false;
            }
        } else {
            // Pipe closed; briefly wait for child exit.
            if (!child_exited) {
                ::usleep(10000);
            }
        }
    }

    ::close(pipefd[0]);

    if (!child_exited) {
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    }

    if (res.timed_out) {
        res.exit_code = 124;
        if (!res.output.empty() && res.output.back() != '\n') res.output.push_back('\n');
        res.output += "[timeout after " + std::to_string(timeout_sec) + "s]";
    } else if (WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        res.exit_code = 128 + WTERMSIG(status);
        if (!res.output.empty() && res.output.back() != '\n') res.output.push_back('\n');
        res.output += "[terminated by signal " + std::to_string(WTERMSIG(status)) + "]";
    } else {
        res.exit_code = -1;
    }
#else
    (void)workdir;
    (void)timeout_sec;
    FILE* fp = ::popen((cmd + " 2>&1").c_str(), "r");
    if (!fp) {
        res.exit_code = -1;
        res.output = "popen() failed";
        return res;
    }
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), fp)) {
        if (res.output.size() < 65536) res.output += buf;
    }
    res.exit_code = ::pclose(fp);
#endif
    return res;
}

inline std::string strip_prefix_occurrences(std::string text, const std::string& prefix) {
    if (prefix.empty()) return text;
    size_t pos = 0;
    while ((pos = text.find(prefix, pos)) != std::string::npos) {
        text.erase(pos, prefix.size());
    }
    return text;
}

inline std::string truncate_diagnostics(const std::string& diag, size_t max_chars = 1500) {
    if (diag.size() <= max_chars) return diag;
    const std::string suffix = "\n...[truncated]";
    if (max_chars <= suffix.size()) return diag.substr(0, max_chars);
    return diag.substr(0, max_chars - suffix.size()) + suffix;
}

inline bool content_defines_c_main(const std::string& content) {
    // Check for `main(` not preceded by an identifier char (ignores comments/strings conservatively).
    size_t pos = 0;
    while ((pos = content.find("main", pos)) != std::string::npos) {
        bool left_ok = (pos == 0) || !(std::isalnum(static_cast<unsigned char>(content[pos - 1])) ||
                                       content[pos - 1] == '_' || content[pos - 1] == ':');
        size_t p = pos + 4;
        while (p < content.size() && std::isspace(static_cast<unsigned char>(content[p]))) ++p;
        if (left_ok && p < content.size() && content[p] == '(') {
            return true;
        }
        pos += 4;
    }
    return false;
}

inline std::string extract_key_error_lines(const std::string& diagnostics, size_t max_chars = 1200) {
    if (diagnostics.size() <= max_chars) return diagnostics;
    auto lines = split_lines(diagnostics);
    std::vector<std::string> important;
    std::vector<std::string> fallback;

    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string& l = lines[i];
        std::string low = to_lower(l);
        bool is_err = (low.find("error:") != std::string::npos ||
                       low.find("fatal error") != std::string::npos ||
                       low.find("undefined reference") != std::string::npos ||
                       low.find("undefined symbols") != std::string::npos ||
                       low.find("ld: ") != std::string::npos ||
                       low.find("assertion") != std::string::npos ||
                       low.find("traceback") != std::string::npos ||
                       low.find("file \"") != std::string::npos ||
                       low.find("syntaxerror") != std::string::npos ||
                       low.find("nameerror") != std::string::npos ||
                       low.find("typeerror") != std::string::npos ||
                       low.find("valueerror") != std::string::npos ||
                       low.find("keyerror") != std::string::npos ||
                       low.find("attributeerror") != std::string::npos ||
                       low.find("indexerror") != std::string::npos ||
                       low.find("runtimeerror") != std::string::npos ||
                       low.find("importerror") != std::string::npos ||
                       low.find("modulenotfounderror") != std::string::npos ||
                       low.find("indentationerror") != std::string::npos ||
                       low.find("error[e") != std::string::npos ||
                       low.find("panic") != std::string::npos ||
                       low.find("timeout") != std::string::npos ||
                       low.find("terminated by signal") != std::string::npos ||
                       low.find("failed") != std::string::npos);
        if (is_err) {
            important.push_back(l);
            if (i + 1 < lines.size() && !trim(lines[i + 1]).empty()) {
                important.push_back(lines[i + 1]);
            }
        } else if (!trim(l).empty()) {
            fallback.push_back(l);
        }
    }

    const auto& chosen = !important.empty() ? important : fallback;
    std::string out;
    for (const auto& l : chosen) {
        if (out.size() + l.size() + 1 > max_chars) break;
        if (!out.empty()) out.push_back('\n');
        out += l;
    }
    return truncate_diagnostics(out.empty() ? diagnostics : out, max_chars);
}

} // namespace compiler_detail

struct CompileReport {
    bool has_code = false;
    bool verified = false;
    bool repaired = false;
    std::string compiler;
    int compile_exit = -1;
    int run_exit = -1;
    double elapsed_ms = 0.0;
    std::vector<std::string> files;
    std::string diagnostics;

    std::string to_json() const {
        std::ostringstream oss;
        oss << "{";
        oss << "\"has_code\":" << (has_code ? "true" : "false") << ",";
        oss << "\"verified\":" << (verified ? "true" : "false") << ",";
        oss << "\"repaired\":" << (repaired ? "true" : "false") << ",";
        oss << "\"compiler\":\"" << compiler_detail::json_escape(compiler) << "\",";
        oss << "\"compile_exit\":" << compile_exit << ",";
        oss << "\"run_exit\":" << run_exit << ",";
        oss << "\"elapsed_ms\":" << std::fixed << std::setprecision(1) << elapsed_ms << ",";
        oss << "\"files\":[";
        for (size_t i = 0; i < files.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "\"" << compiler_detail::json_escape(files[i]) << "\"";
        }
        oss << "],";
        oss << "\"diagnostics\":\"" << compiler_detail::json_escape(diagnostics) << "\"";
        oss << "}";
        return oss.str();
    }
};

inline std::vector<ExtractedFile> extract_code_files(const std::string& markdown) {
    std::vector<ExtractedFile> out;
    std::unordered_map<std::string, size_t> index_by_path;
    auto lines = compiler_detail::split_lines(markdown);

    bool in_fence = false;
    size_t fence_backticks = 0;
    std::string fence_lang;
    std::string fence_path;
    std::ostringstream block_buf;
    size_t last_fence_end_line = 0;
    bool found_any_fence = false;

    auto finalize_block = [&]() {
        std::string content = block_buf.str();
        block_buf.str("");
        block_buf.clear();

        if (compiler_detail::is_blank_content(content)) return;

        std::string path = fence_path;
        // If no path from fence header or preceding markdown lines, check first 2 non-empty lines for comment path.
        if (path.empty()) {
            auto blines = compiler_detail::split_lines(content);
            int checked = 0;
            for (const auto& bl : blines) {
                if (compiler_detail::trim(bl).empty()) continue;
                path = compiler_detail::extract_path_from_comment_line(bl);
                if (!path.empty()) break;
                if (++checked >= 2) break;
            }
        }
        if (path.empty()) {
            path = compiler_detail::synthesize_default_filename(fence_lang, content);
        }

        ExtractedFile ef;
        ef.path = path;
        ef.lang = compiler_detail::infer_lang_from_path(path, fence_lang);
        ef.content = std::move(content);
        compiler_detail::upsert_dedup_file(out, index_by_path, std::move(ef));
    };

    for (size_t i = 0; i < lines.size(); ++i) {
        std::string trimmed = compiler_detail::trim(lines[i]);

        if (!in_fence) {
            // Detect opening code fence: 3 or more leading backticks.
            size_t bt = 0;
            while (bt < trimmed.size() && trimmed[bt] == '`') ++bt;
            if (bt >= 3) {
                // Ignore inline single-line triple-backtick spans (e.g. ```foo``` on one line).
                std::string rest = trimmed.substr(bt);
                if (rest.find("```") != std::string::npos) continue;

                found_any_fence = true;
                in_fence = true;
                fence_backticks = bt;
                fence_lang.clear();
                fence_path.clear();
                block_buf.str("");
                block_buf.clear();

                compiler_detail::parse_fence_info(rest, fence_lang, fence_path);

                // If fence header didn't specify a path, inspect up to 3 preceding non-empty lines
                // since the previous fence end.
                if (fence_path.empty() && i > 0) {
                    int non_empty_seen = 0;
                    for (size_t k = i; k > last_fence_end_line; --k) {
                        const std::string& prev = lines[k - 1];
                        if (compiler_detail::trim(prev).empty()) {
                            // Allow at most 1 blank line gap between header and fence.
                            if (non_empty_seen > 0) break;
                            continue;
                        }
                        std::string cand = compiler_detail::extract_path_from_header_line(prev);
                        if (!cand.empty()) {
                            fence_path = cand;
                            break;
                        }
                        if (++non_empty_seen >= 3) break;
                    }
                }
            }
        } else {
            // Detect closing fence: at least `fence_backticks` backticks and nothing else on the line.
            size_t bt = 0;
            while (bt < trimmed.size() && trimmed[bt] == '`') ++bt;
            if (bt >= fence_backticks && bt == trimmed.size()) {
                finalize_block();
                in_fence = false;
                last_fence_end_line = i + 1;
            } else {
                block_buf << lines[i] << '\n';
            }
        }
    }

    // Cleanly handle truncated output with an unclosed final code fence.
    if (in_fence) {
        finalize_block();
    }

    // Fallback: raw `#pragma once` / `#include` multi-file output without code fences.
    if (!found_any_fence && out.empty()) {
        return compiler_detail::extract_raw_unclosed_fallback(lines);
    }

    return out;
}

inline CompileReport verify_workspace_files(const std::vector<ExtractedFile>& extracted, int timeout_sec = 6) {
    auto t0 = std::chrono::steady_clock::now();
    CompileReport rep;

    if (extracted.empty()) {
        rep.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return rep;
    }

    for (const auto& ef : extracted) {
        rep.files.push_back(ef.path);
    }

    // Classify extracted files by toolchain.
    std::vector<const ExtractedFile*> cpp_sources;
    std::vector<const ExtractedFile*> cpp_headers;
    std::vector<const ExtractedFile*> c_sources;
    std::vector<const ExtractedFile*> py_files;
    std::vector<const ExtractedFile*> rs_files;
    std::vector<const ExtractedFile*> go_files;
    std::vector<const ExtractedFile*> js_files;

    for (const auto& ef : extracted) {
        std::string ext = compiler_detail::extension_lower(ef.path);
        if (ext == "cpp" || ext == "cc" || ext == "cxx" || ext == "c++") {
            cpp_sources.push_back(&ef);
        } else if (ext == "hpp" || ext == "hh" || ext == "hxx" || ext == "h++") {
            cpp_headers.push_back(&ef);
        } else if (ext == "h") {
            cpp_headers.push_back(&ef);
        } else if (ext == "c") {
            c_sources.push_back(&ef);
        } else if (ext == "py") {
            py_files.push_back(&ef);
        } else if (ext == "rs") {
            rs_files.push_back(&ef);
        } else if (ext == "go") {
            go_files.push_back(&ef);
        } else if (ext == "js" || ext == "mjs" || ext == "cjs") {
            js_files.push_back(&ef);
        }
    }

    bool has_cpp = !cpp_sources.empty() || (!cpp_headers.empty() && c_sources.empty());
    bool has_c = !c_sources.empty() && cpp_sources.empty();
    bool has_py = !py_files.empty();
    bool has_rs = !rs_files.empty();
    bool has_go = !go_files.empty();
    bool has_js = !js_files.empty();

    if (!has_cpp && !has_c && !has_py && !has_rs && !has_go && !has_js) {
        // Extracted blocks are non-compilable snippets (e.g. plain text/json/yaml/markdown).
        rep.has_code = false;
        rep.compiler = "none";
        rep.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return rep;
    }

    rep.has_code = true;

    // Create unique temp directory with RAII cleanup guard.
    static std::atomic<uint64_t> g_counter{0};
    uint64_t seq = ++g_counter;
#if defined(__unix__) || defined(__APPLE__)
    long pid_val = static_cast<long>(::getpid());
#else
    long pid_val = 0;
#endif
    std::filesystem::path tmp_dir =
        std::filesystem::path("/tmp") /
        ("moloch_verify_" + std::to_string(pid_val) + "_" + std::to_string(seq));

    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);
    compiler_detail::TempDirGuard guard(tmp_dir);

    if (ec) {
        rep.diagnostics = "Failed to create temp dir: " + ec.message();
        rep.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return rep;
    }

    // Write all extracted files safely inside tmp_dir.
    for (const auto& ef : extracted) {
        std::filesystem::path full = tmp_dir / ef.path;
        if (full.has_parent_path()) {
            std::filesystem::create_directories(full.parent_path(), ec);
        }
        std::ofstream ofs(full, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            rep.diagnostics = "Failed to write file: " + ef.path;
            rep.elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            return rep;
        }
        ofs.write(ef.content.data(), static_cast<std::streamsize>(ef.content.size()));
    }

    const std::string dir_str = tmp_dir.string();
    const std::string dir_prefix = dir_str + "/";

    auto build_include_flags = [&]() {
        std::unordered_set<std::string> dirs;
        std::vector<std::string> ordered;
        auto add_dir = [&](const std::string& d) {
            if (dirs.insert(d).second) ordered.push_back(d);
        };
        add_dir(dir_str);
        add_dir(dir_str + "/include");
        add_dir(dir_str + "/src");
        for (const auto* hf : cpp_headers) {
            std::filesystem::path p = (tmp_dir / hf->path).parent_path();
            add_dir(p.string());
        }
        std::string flags;
        for (const auto& d : ordered) {
            flags += " -I" + compiler_detail::shell_quote(d);
        }
        return flags;
    };

    std::string combined_diag;

    if (has_cpp) {
        rep.compiler = "g++";
        std::string inc_flags = build_include_flags();

        if (!cpp_sources.empty()) {
            bool has_main = false;
            std::string src_args;
            for (const auto* sf : cpp_sources) {
                if (compiler_detail::content_defines_c_main(sf->content)) has_main = true;
                src_args += " " + compiler_detail::shell_quote((tmp_dir / sf->path).string());
            }

            if (has_main) {
                std::string bin_path = dir_str + "/moloch_bin";
                std::string cmd = "g++ -std=c++17 -O2 -Wall -pthread" + inc_flags +
                                  src_args + " -o " + compiler_detail::shell_quote(bin_path);
                auto comp = compiler_detail::run_command_with_timeout(cmd, dir_str, timeout_sec);
                rep.compile_exit = comp.exit_code;
                combined_diag = comp.output;

                if (rep.compile_exit == 0) {
                    auto run = compiler_detail::run_command_with_timeout(compiler_detail::shell_quote(bin_path), dir_str, timeout_sec);
                    rep.run_exit = run.exit_code;
                    if (rep.run_exit != 0 && !run.output.empty()) {
                        if (!combined_diag.empty()) combined_diag += "\n--- runtime ---\n";
                        combined_diag += run.output;
                    }
                    rep.verified = (rep.run_exit == 0);
                }
            } else {
                // Header + implementation files without a main() entrypoint: syntax/compile check.
                std::string cmd = "g++ -std=c++17 -O2 -Wall -fsyntax-only" + inc_flags + src_args;
                auto comp = compiler_detail::run_command_with_timeout(cmd, dir_str, timeout_sec);
                rep.compile_exit = comp.exit_code;
                rep.run_exit = -1;
                combined_diag = comp.output;
                rep.verified = (rep.compile_exit == 0);
            }
        } else {
            // Header-only C++ output: generate a tiny translation unit including all headers.
            std::filesystem::path check_tu = tmp_dir / "_moloch_hdr_check.cpp";
            {
                std::ofstream ofs(check_tu, std::ios::binary | std::ios::trunc);
                for (const auto* hf : cpp_headers) {
                    ofs << "#include \"" << hf->path << "\"\n";
                }
            }
            std::string cmd = "g++ -std=c++17 -Wall -fsyntax-only" + inc_flags +
                              " " + compiler_detail::shell_quote(check_tu.string());
            auto comp = compiler_detail::run_command_with_timeout(cmd, dir_str, timeout_sec);
            rep.compile_exit = comp.exit_code;
            rep.run_exit = -1;
            combined_diag = comp.output;
            rep.verified = (rep.compile_exit == 0);
        }
    } else if (has_c) {
        rep.compiler = "gcc";
        std::string inc_flags = build_include_flags();
        bool has_main = false;
        std::string src_args;
        for (const auto* sf : c_sources) {
            if (compiler_detail::content_defines_c_main(sf->content)) has_main = true;
            src_args += " " + compiler_detail::shell_quote((tmp_dir / sf->path).string());
        }

        if (has_main) {
            std::string bin_path = dir_str + "/moloch_bin";
            std::string cmd = "gcc -std=c11 -O2 -Wall -pthread" + inc_flags +
                              src_args + " -lm -o " + compiler_detail::shell_quote(bin_path);
            auto comp = compiler_detail::run_command_with_timeout(cmd, dir_str, timeout_sec);
            rep.compile_exit = comp.exit_code;
            combined_diag = comp.output;

            if (rep.compile_exit == 0) {
                auto run = compiler_detail::run_command_with_timeout(compiler_detail::shell_quote(bin_path), dir_str, timeout_sec);
                rep.run_exit = run.exit_code;
                if (rep.run_exit != 0 && !run.output.empty()) {
                    if (!combined_diag.empty()) combined_diag += "\n--- runtime ---\n";
                    combined_diag += run.output;
                }
                rep.verified = (rep.run_exit == 0);
            }
        } else {
            std::string cmd = "gcc -std=c11 -O2 -Wall -fsyntax-only" + inc_flags + src_args;
            auto comp = compiler_detail::run_command_with_timeout(cmd, dir_str, timeout_sec);
            rep.compile_exit = comp.exit_code;
            rep.run_exit = -1;
            combined_diag = comp.output;
            rep.verified = (rep.compile_exit == 0);
        }
    } else if (has_py) {
        rep.compiler = "python3";
        std::string py_args;
        for (const auto* pf : py_files) {
            py_args += " " + compiler_detail::shell_quote((tmp_dir / pf->path).string());
        }
        std::string comp_cmd = "python3 -m py_compile" + py_args;
        auto comp = compiler_detail::run_command_with_timeout(comp_cmd, dir_str, timeout_sec);
        rep.compile_exit = comp.exit_code;
        combined_diag = comp.output;

        if (rep.compile_exit == 0) {
            // Choose primary runnable Python file (prefer __main__ / test / main.py, else last file).
            const ExtractedFile* main_py = py_files.back();
            for (const auto* pf : py_files) {
                if (pf->content.find("if __name__") != std::string::npos) {
                    main_py = pf;
                    break;
                }
            }
            if (main_py->content.find("if __name__") == std::string::npos) {
                for (const auto* pf : py_files) {
                    std::string low_p = compiler_detail::to_lower(pf->path);
                    if (low_p == "main.py" || low_p.find("test") != std::string::npos) {
                        main_py = pf;
                        break;
                    }
                }
            }
            std::string run_cmd = "PYTHONPATH=" + compiler_detail::shell_quote(dir_str) +
                                  " python3 " + compiler_detail::shell_quote((tmp_dir / main_py->path).string());
            auto run = compiler_detail::run_command_with_timeout(run_cmd, dir_str, timeout_sec);
            rep.run_exit = run.exit_code;
            if (rep.run_exit != 0 && !run.output.empty()) {
                if (!combined_diag.empty()) combined_diag += "\n--- runtime ---\n";
                combined_diag += run.output;
            }
            rep.verified = (rep.run_exit == 0);
        }
    } else if (has_rs) {
        rep.compiler = "rustc";
        const ExtractedFile* main_rs = rs_files.front();
        bool has_main = false;
        bool has_test = false;
        for (const auto* rf : rs_files) {
            if (rf->content.find("fn main") != std::string::npos) {
                main_rs = rf;
                has_main = true;
                break;
            }
        }
        if (!has_main) {
            for (const auto* rf : rs_files) {
                if (rf->content.find("#[test]") != std::string::npos) {
                    main_rs = rf;
                    has_test = true;
                    break;
                }
            }
        }
        std::string bin_path = dir_str + "/moloch_bin";
        std::string src_q = compiler_detail::shell_quote((tmp_dir / main_rs->path).string());
        if (has_main || has_test) {
            std::string cmd = std::string("rustc --edition 2021 ") +
                              (has_test && !has_main ? "--test " : "") +
                              src_q + " -o " + compiler_detail::shell_quote(bin_path);
            auto comp = compiler_detail::run_command_with_timeout(cmd, dir_str, timeout_sec);
            rep.compile_exit = comp.exit_code;
            combined_diag = comp.output;
            if (rep.compile_exit == 0) {
                auto run = compiler_detail::run_command_with_timeout(compiler_detail::shell_quote(bin_path), dir_str, timeout_sec);
                rep.run_exit = run.exit_code;
                if (rep.run_exit != 0 && !run.output.empty()) {
                    if (!combined_diag.empty()) combined_diag += "\n--- runtime ---\n";
                    combined_diag += run.output;
                }
                rep.verified = (rep.run_exit == 0);
            }
        } else {
            std::string cmd = "rustc --edition 2021 --crate-type lib " + src_q +
                              " -o " + compiler_detail::shell_quote(dir_str + "/libmoloch.rlib");
            auto comp = compiler_detail::run_command_with_timeout(cmd, dir_str, timeout_sec);
            rep.compile_exit = comp.exit_code;
            rep.run_exit = -1;
            combined_diag = comp.output;
            rep.verified = (rep.compile_exit == 0);
        }
    } else if (has_go) {
        rep.compiler = "go";
        // Ensure go.mod exists in temp workspace for module-aware go build.
        if (!std::filesystem::exists(tmp_dir / "go.mod")) {
            std::ofstream gomod(tmp_dir / "go.mod", std::ios::binary | std::ios::trunc);
            gomod << "module molochverify\n\ngo 1.21\n";
        }
        bool has_main = false;
        for (const auto* gf : go_files) {
            if (gf->content.find("func main(") != std::string::npos) {
                has_main = true;
                break;
            }
        }
        if (has_main) {
            std::string bin_path = dir_str + "/moloch_bin";
            std::string cmd = "go build -o " + compiler_detail::shell_quote(bin_path) + " .";
            auto comp = compiler_detail::run_command_with_timeout(cmd, dir_str, timeout_sec);
            rep.compile_exit = comp.exit_code;
            combined_diag = comp.output;
            if (rep.compile_exit == 0) {
                auto run = compiler_detail::run_command_with_timeout(compiler_detail::shell_quote(bin_path), dir_str, timeout_sec);
                rep.run_exit = run.exit_code;
                if (rep.run_exit != 0 && !run.output.empty()) {
                    if (!combined_diag.empty()) combined_diag += "\n--- runtime ---\n";
                    combined_diag += run.output;
                }
                rep.verified = (rep.run_exit == 0);
            }
        } else {
            auto comp = compiler_detail::run_command_with_timeout("go build ./...", dir_str, timeout_sec);
            rep.compile_exit = comp.exit_code;
            rep.run_exit = -1;
            combined_diag = comp.output;
            rep.verified = (rep.compile_exit == 0);
        }
    } else if (has_js) {
        rep.compiler = "node";
        rep.compile_exit = 0;
        rep.run_exit = -1;
        for (const auto* jf : js_files) {
            std::string cmd = "node --check " + compiler_detail::shell_quote((tmp_dir / jf->path).string());
            auto comp = compiler_detail::run_command_with_timeout(cmd, dir_str, timeout_sec);
            if (!comp.output.empty()) {
                if (!combined_diag.empty()) combined_diag.push_back('\n');
                combined_diag += comp.output;
            }
            if (comp.exit_code != 0) {
                rep.compile_exit = comp.exit_code;
                break;
            }
        }
        rep.verified = (rep.compile_exit == 0);
    }

    combined_diag = compiler_detail::strip_prefix_occurrences(std::move(combined_diag), dir_prefix);
    combined_diag = compiler_detail::strip_prefix_occurrences(std::move(combined_diag), dir_str);
    rep.diagnostics = compiler_detail::truncate_diagnostics(compiler_detail::trim(combined_diag), 1500);
    rep.elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return rep;
}

inline CompileReport verify_code_output(const std::string& markdown, int timeout_sec = 6) {
    return verify_workspace_files(extract_code_files(markdown), timeout_sec);
}

inline std::vector<std::string> identify_failing_files(const CompileReport& rep) {
    std::vector<std::string> failing;
    if (rep.verified || rep.files.empty() || rep.diagnostics.empty()) return failing;

    std::unordered_set<std::string> seen;

    auto is_path_boundary = [](const std::string& ln, size_t pos) -> bool {
        if (pos == 0) return true;
        char c = ln[pos - 1];
        return c == '/' || c == '\\' || c == '"' || c == '\'' ||
               c == '(' || c == '[' || c == '<' ||
               std::isspace(static_cast<unsigned char>(c)) != 0;
    };

    auto match_token = [&](const std::string& ln, const std::string& tok) -> bool {
        if (tok.empty()) return false;
        size_t p = 0;
        while ((p = ln.find(tok, p)) != std::string::npos) {
            if (is_path_boundary(ln, p)) return true;
            p += 1;
        }
        return false;
    };

    auto check_line = [&](const std::string& ln) {
        // Prefer exact relative workspace path matches first so identically named files
        // in different directories never collide.
        bool matched_exact = false;
        for (const auto& fp : rep.files) {
            if (seen.count(fp)) continue;
            if (match_token(ln, fp + ":") ||
                ln.find("\"" + fp + "\"") != std::string::npos ||
                match_token(ln, fp + "(")) {
                seen.insert(fp);
                failing.push_back(fp);
                matched_exact = true;
            }
        }
        if (matched_exact) return;

        // Basename fallback with left-boundary check (e.g. `retry_budget.hpp:` won't match `my_retry_budget.hpp:`).
        for (const auto& fp : rep.files) {
            if (seen.count(fp)) continue;
            std::string base = std::filesystem::path(fp).filename().string();
            if (!base.empty() &&
                (match_token(ln, base + ":") ||
                 ln.find("\"" + base + "\"") != std::string::npos ||
                 match_token(ln, base + "("))) {
                seen.insert(fp);
                failing.push_back(fp);
            }
        }
    };

    // Pass 1: Scan ONLY actual error / failure diagnostic lines, strictly EXCLUDING
    // `#include` breadcrumb lines (`in file included from`, `from ...:`) and pure `note:` lines.
    {
        std::istringstream iss(rep.diagnostics);
        std::string line;
        while (std::getline(iss, line)) {
            std::string low = compiler_detail::to_lower(line);
            std::string tlow = compiler_detail::trim(low);
            if (tlow.empty()) continue;

            // Strictly exclude include-chain breadcrumbs so an innocent .cpp that merely
            // #includes a broken .hpp never outranks the actual failing .hpp error line.
            if (low.find("in file included from") != std::string::npos ||
                tlow.rfind("from ", 0) == 0) {
                continue;
            }

            const bool has_error_marker =
                (low.find(": error:") != std::string::npos ||
                 low.find("error:") != std::string::npos ||
                 low.find("error[") != std::string::npos ||
                 low.find(": fatal error:") != std::string::npos ||
                 low.find("fatal error") != std::string::npos ||
                 low.find("syntaxerror") != std::string::npos ||
                 low.find("undefined reference") != std::string::npos ||
                 low.find("undefined symbols") != std::string::npos ||
                 low.find("assertion") != std::string::npos ||
                 low.find("runtime error") != std::string::npos ||
                 low.find("fail:") != std::string::npos ||
                 low.find("panic") != std::string::npos);

            if (!has_error_marker) continue;

            // Exclude pure `note:` lines unless they also explicitly carry an error token.
            if (low.find(": note:") != std::string::npos &&
                low.find(": error:") == std::string::npos &&
                low.find("fatal error") == std::string::npos) {
                continue;
            }

            check_line(line);
        }
    }

    // Pass 2 (fallback ONLY if Pass 1 found zero files): scan `in file included from`,
    // `note:`, tracebacks, or any workspace filename mention in diagnostics.
    if (failing.empty()) {
        std::istringstream iss2(rep.diagnostics);
        std::string line;
        while (std::getline(iss2, line)) {
            check_line(line);
        }
    }
    return failing;
}

inline std::string build_repair_prompt(const std::string& original_user_prompt,
                                       const std::string& broken_output,
                                       const CompileReport& rep) {
    std::ostringstream oss;
    const bool failed_compile = (rep.compile_exit != 0);
    oss << "Your previous code failed " << (failed_compile ? "compilation" : "runtime/test execution")
        << " (" << (rep.compiler.empty() ? "compiler" : rep.compiler)
        << ", compile_exit=" << rep.compile_exit
        << ", run_exit=" << rep.run_exit << ").\n\n";

    if (!original_user_prompt.empty()) {
        oss << "Original task:\n"
            << compiler_detail::truncate_diagnostics(compiler_detail::trim(original_user_prompt), 1000) << "\n\n";
    }

    if (!rep.files.empty()) {
        oss << "Files checked: ";
        for (size_t i = 0; i < rep.files.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << rep.files[i];
        }
        oss << "\n\n";
    }

    oss << "Exact " << (failed_compile ? "compiler" : "runtime") << " errors:\n```\n"
        << compiler_detail::extract_key_error_lines(rep.diagnostics, 1200)
        << "\n```\n\n";

    if (!broken_output.empty()) {
        oss << "Previous output to repair:\n"
            << compiler_detail::truncate_diagnostics(compiler_detail::trim(broken_output), 4000)
            << "\n\n";
    }

    oss << "Repair rules (strict):\n"
        << "1. Fix EVERY error listed above so the code compiles cleanly with zero errors and passes all assertions/tests.\n"
        << "2. Output ONLY the complete corrected files using markdown headings (e.g. `### path/to/file.ext`) followed by fenced code blocks.\n"
        << "3. ZERO duplicate headers or repeated file definitions.\n"
        << "4. ZERO placeholders, TODOs, or omitted code (`...`).\n"
        << "5. ZERO explanations or prose before or after the code.\n";
    return oss.str();
}

} // namespace orochi::moloch

#endif // OROCHI_MOLOCH_COMPILER_ACTOR_HPP
