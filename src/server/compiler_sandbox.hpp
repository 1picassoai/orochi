#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <utility>
#include <vector>
#ifndef _WIN32
#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace orochi {

struct CodeBlock {
    size_t fence_start = 0;
    size_t fence_end   = 0;
    size_t body_start  = 0;
    size_t body_end    = 0;
    std::string file_path;
    std::string lang;
    std::string code;
};

struct CompileError {
    std::string kind;    // "compile", "syntax", "type", "test", "runtime", "timeout"
    std::string message;
    std::string file;
    int line = 0;
    uint64_t hash = 0;
};

struct CompileReport {
    bool ran = false;
    bool compiled_ok = false;
    bool tests_ok = false;
    bool timed_out = false;
    int tests_passed = 0;
    int tests_failed = 0;
    double wall_ms = 0.0;
    std::string engine;
    CompileError first_error;
    std::vector<std::string> error_summaries; // Up to 10 distinct failure summaries
    std::string diagnostics_summary;          // Formatted multi-error summary (<= ~2400 chars)
    std::string raw_output;
};

namespace detail {

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline std::string trim_ascii(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

inline bool contains_icase(const std::string& haystack, const std::string& needle) {
    if (needle.empty()) return true;
    std::string h = to_lower_ascii(haystack);
    std::string n = to_lower_ascii(needle);
    return h.find(n) != std::string::npos;
}

inline std::string path_basename(const std::string& p) {
    size_t pos = p.find_last_of("/\\");
    return (pos == std::string::npos) ? p : p.substr(pos + 1);
}

inline std::string path_extension(const std::string& p) {
    std::string base = path_basename(p);
    size_t dot = base.find_last_of('.');
    if (dot == std::string::npos || dot == 0 || dot + 1 >= base.size()) return "";
    return to_lower_ascii(base.substr(dot + 1));
}

inline std::string sanitize_filename(const std::string& candidate, const std::string& fallback) {
    std::string base = path_basename(candidate);
    std::string clean;
    clean.reserve(base.size());
    for (char c : base) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc) || c == '_' || c == '-' || c == '.') {
            clean.push_back(c);
        }
    }
    while (!clean.empty() && clean[0] == '.') clean.erase(clean.begin());
    if (clean.empty() || clean == "." || clean == "..") return fallback;
    return clean;
}

inline std::string sanitize_relative_path(const std::string& candidate, const std::string& fallback) {
    if (candidate.empty()) return fallback;
    std::string norm = candidate;
    for (char& c : norm) {
        if (c == '\\') c = '/';
    }
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= norm.size()) {
        size_t slash = norm.find('/', start);
        std::string seg = (slash == std::string::npos)
            ? norm.substr(start)
            : norm.substr(start, slash - start);
        if (!seg.empty() && seg != ".") {
            if (seg == "..") {
                // Reject parent traversal to keep everything strictly inside the sandbox temp dir
                return sanitize_filename(candidate, fallback);
            }
            std::string clean;
            clean.reserve(seg.size());
            for (char c : seg) {
                unsigned char uc = static_cast<unsigned char>(c);
                if (std::isalnum(uc) || c == '_' || c == '-' || c == '.') {
                    clean.push_back(c);
                }
            }
            while (!clean.empty() && clean[0] == '.') clean.erase(clean.begin());
            if (!clean.empty() && clean != "." && clean != "..") {
                parts.push_back(std::move(clean));
            }
        }
        if (slash == std::string::npos) break;
        start = slash + 1;
    }
    if (parts.empty()) return fallback;
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) out.push_back('/');
        out += parts[i];
    }
    return out;
}

#ifdef _WIN32
inline bool is_executable_file(const std::string&) { return false; }
inline void remove_tree_recursive(const std::string&) {}
class SandboxTempDir {
public:
    SandboxTempDir() = default;
    ~SandboxTempDir() = default;
    SandboxTempDir(const SandboxTempDir&) = delete;
    SandboxTempDir& operator=(const SandboxTempDir&) = delete;
    bool valid() const { return false; }
    const std::string& path() const { return dir_; }
    bool write_file(const std::string&, const std::string&) const { return false; }
private:
    std::string dir_;
};
struct ProcResult {
    int exit_code = -1;
    bool timed_out = false;
    bool cancelled = false;
    std::string output;
};
inline ProcResult run_sandbox_process(
    const std::vector<std::string>&,
    const std::string&,
    int = 6000,
    const std::vector<std::pair<std::string, std::string>>& = {},
    const std::atomic<bool>* = nullptr) {
    return ProcResult{};
}
#else
inline bool is_executable_file(const std::string& path) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return false;
    return ::access(path.c_str(), X_OK) == 0;
}

inline void remove_tree_recursive(const std::string& path) {
    struct stat st {};
    if (::lstat(path.c_str(), &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR* dir = ::opendir(path.c_str());
        if (dir) {
            while (struct dirent* ent = ::readdir(dir)) {
                if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) {
                    continue;
                }
                remove_tree_recursive(path + "/" + ent->d_name);
            }
            ::closedir(dir);
        }
        ::rmdir(path.c_str());
    } else {
        ::unlink(path.c_str());
    }
}

class SandboxTempDir {
public:
    SandboxTempDir() {
        char tmpl[] = "/tmp/orochi_c_XXXXXX";
        char* created = ::mkdtemp(tmpl);
        if (created) {
            dir_ = created;
        }
    }
    ~SandboxTempDir() {
        if (!dir_.empty()) {
            remove_tree_recursive(dir_);
        }
    }
    SandboxTempDir(const SandboxTempDir&) = delete;
    SandboxTempDir& operator=(const SandboxTempDir&) = delete;

    bool valid() const { return !dir_.empty(); }
    const std::string& path() const { return dir_; }

    bool write_file(const std::string& rel_name, const std::string& content) const {
        if (dir_.empty() || rel_name.empty()) return false;
        // Create any nested parent directories safely inside dir_
        size_t pos = 0;
        while ((pos = rel_name.find('/', pos)) != std::string::npos) {
            if (pos > 0) {
                std::string sub = dir_ + "/" + rel_name.substr(0, pos);
                ::mkdir(sub.c_str(), 0700);
            }
            ++pos;
        }
        std::ofstream ofs(dir_ + "/" + rel_name, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        return ofs.good();
    }

private:
    std::string dir_;
};

struct ProcResult {
    int exit_code = -1;
    bool timed_out = false;
    bool cancelled = false;
    std::string output;
};

inline ProcResult run_sandbox_process(
    const std::vector<std::string>& argv,
    const std::string& work_dir,
    int timeout_ms = 6000,
    const std::vector<std::pair<std::string, std::string>>& extra_env = {},
    const std::atomic<bool>* cancel = nullptr) {
    ProcResult res;
    if (argv.empty()) return res;

    int pipefd[2] = {-1, -1};
    if (::pipe(pipefd) != 0) return res;

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return res;
    }

    if (pid == 0) {
        // Child process: isolate in its own process group
        ::setpgid(0, 0);

        int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            if (devnull > STDERR_FILENO) ::close(devnull);
        }
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[0]);
        ::close(pipefd[1]);

        if (!work_dir.empty()) {
            if (::chdir(work_dir.c_str()) != 0) {
                ::_exit(126);
            }
        }

        for (const auto& kv : extra_env) {
            ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        }

        std::vector<char*> c_argv;
        c_argv.reserve(argv.size() + 1);
        for (const auto& a : argv) {
            c_argv.push_back(const_cast<char*>(a.c_str()));
        }
        c_argv.push_back(nullptr);

        ::execvp(c_argv[0], c_argv.data());
        ::_exit(127);
    }

    // Parent process
    ::setpgid(pid, pid);
    ::close(pipefd[1]);

    int flags = ::fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) {
        ::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);
    }

    constexpr size_t kMaxOutputBytes = 512 * 1024;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    bool pipe_open = true;
    char buf[4096];

    while (pipe_open) {
        if (cancel && cancel->load(std::memory_order_relaxed)) {
            res.cancelled = true;
            ::kill(-pid, SIGKILL);
            break;
        }
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            res.timed_out = true;
            ::kill(-pid, SIGKILL);
            break;
        }
        int remaining_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        int wait_ms = std::min(remaining_ms, 50);
        if (wait_ms < 1) wait_ms = 1;

        struct pollfd pfd {};
        pfd.fd = pipefd[0];
        pfd.events = POLLIN | POLLHUP;

        int pr = ::poll(&pfd, 1, wait_ms);
        if (pr > 0) {
            for (;;) {
                ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
                if (n > 0) {
                    if (res.output.size() < kMaxOutputBytes) {
                        size_t take = std::min(static_cast<size_t>(n), kMaxOutputBytes - res.output.size());
                        res.output.append(buf, take);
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
            break;
        }
    }

    ::close(pipefd[0]);

    int status = 0;
    for (;;) {
        pid_t w = ::waitpid(pid, &status, 0);
        if (w < 0 && errno == EINTR) continue;
        break;
    }

    if (res.timed_out || res.cancelled) {
        res.exit_code = -1;
    } else if (WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        res.exit_code = 128 + WTERMSIG(status);
    }
    return res;
}
#endif // !_WIN32

inline std::vector<std::string> split_output_lines(const std::string& text) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= text.size()) {
        size_t nl = text.find('\n', start);
        if (nl == std::string::npos) {
            std::string line = text.substr(start);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            out.push_back(std::move(line));
            break;
        }
        std::string line = text.substr(start, nl - start);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        out.push_back(std::move(line));
        start = nl + 1;
    }
    return out;
}

inline std::string strip_temp_paths(std::string s, const std::string& temp_dir) {
    if (!temp_dir.empty()) {
        size_t pos = 0;
        while ((pos = s.find(temp_dir, pos)) != std::string::npos) {
            s.erase(pos, temp_dir.size());
            if (pos < s.size() && s[pos] == '/') s.erase(pos, 1);
        }
    }
    // Also strip any generic /tmp/orochi_c_XXXXXX/ prefix
    const std::string prefix = "/tmp/orochi_c_";
    size_t pos = 0;
    while ((pos = s.find(prefix, pos)) != std::string::npos) {
        size_t end = pos + prefix.size();
        while (end < s.size() && s[end] != '/' && !std::isspace(static_cast<unsigned char>(s[end]))) {
            ++end;
        }
        if (end < s.size() && s[end] == '/') ++end;
        s.erase(pos, end - pos);
    }
    return s;
}

inline std::string normalize_error_msg(const std::string& raw, const std::string& temp_dir = "") {
    std::string s = strip_temp_paths(raw, temp_dir);
    std::string out;
    out.reserve(s.size());
    bool in_ws = false;
    for (char c : s) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            if (!out.empty()) in_ws = true;
        } else {
            if (in_ws) {
                out.push_back(' ');
                in_ws = false;
            }
            out.push_back(c);
        }
    }
    return out;
}

inline bool is_valid_filename_token(const std::string& raw_tok, char after_char = '\0') {
    // Generic filename.<ext> validator with ZERO static extension whitelists.
    if (after_char == '(') return false; // Method call like pool.commit()
    std::string tok = raw_tok;
    while (!tok.empty() && (tok.back() == ':' || tok.back() == '.' || tok.back() == ',' || tok.back() == ';')) {
        tok.pop_back();
    }
    if (tok.size() < 3 || tok.find("://") != std::string::npos) return false;
    size_t dot = tok.find_last_of('.');
    size_t slash = tok.find_last_of("/\\");
    if (dot == std::string::npos || dot == 0 || dot + 1 >= tok.size()) return false;
    if (slash != std::string::npos && dot <= slash + 1) return false;

    // Validate path stem characters (reject code operators like a=b.c or a->b.c)
    for (size_t i = 0; i < dot; ++i) {
        unsigned char uc = static_cast<unsigned char>(tok[i]);
        if (!(std::isalnum(uc) || tok[i] == '_' || tok[i] == '-' || tok[i] == '.' ||
              tok[i] == '/' || tok[i] == '\\')) {
            return false;
        }
    }

    std::string ext = tok.substr(dot + 1);
    if (ext.empty() || ext.size() > 10) return false;
    bool has_alpha = false;
    bool has_upper = false;
    bool has_lower = false;
    for (char c : ext) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (!std::isalnum(uc) && c != '+') return false;
        if (std::isalpha(uc)) {
            has_alpha = true;
            if (std::isupper(uc)) has_upper = true;
            if (std::islower(uc)) has_lower = true;
        }
    }
    if (!has_alpha) return false;
    // Reject mixedCase identifier tails like `.tryAcquire`, `.TestCase`, `.isProbe`
    if (has_upper && has_lower) return false;
    return true;
}

inline bool extract_filename_token(const std::string& line, std::string& out_path) {
    // Generic filename.<ext> extractor without static extension whitelists.
    std::string s = trim_ascii(line);
    if (s.empty()) return false;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (std::isspace(static_cast<unsigned char>(s[i])) ||
               s[i] == '`' || s[i] == '*' || s[i] == '#' || s[i] == '"' ||
               s[i] == '\'' || s[i] == '(' || s[i] == ')' || s[i] == '[' ||
               s[i] == ']' || s[i] == '<' || s[i] == '>' || s[i] == ',' || s[i] == ';')) {
            ++i;
        }
        size_t start = i;
        while (i < s.size() && !std::isspace(static_cast<unsigned char>(s[i])) &&
               s[i] != '`' && s[i] != '*' && s[i] != '"' && s[i] != '\'' &&
               s[i] != '(' && s[i] != ')' && s[i] != '[' && s[i] != ']' &&
               s[i] != '<' && s[i] != '>' && s[i] != ',' && s[i] != ';') {
            ++i;
        }
        if (i == start) {
            if (i < s.size()) ++i;
            continue;
        }
        char after = (i < s.size()) ? s[i] : '\0';
        std::string tok = s.substr(start, i - start);
        while (!tok.empty() && (tok.back() == ':' || tok.back() == '.')) tok.pop_back();
        if (is_valid_filename_token(tok, after)) {
            out_path = tok;
            return true;
        }
    }
    return false;
}

inline bool extract_filename_from_context_line(const std::string& raw_line, std::string& out_path) {
    // Context-aware filename extraction for markdown headings/labels/prose above a code fence.
    // Avoids false positives on plain prose like "This exports via module.exports:" while
    // accurately extracting filenames from headings, bold text, backticks, labels, or short paths.
    std::string s = trim_ascii(raw_line);
    if (s.empty()) return false;

    // Priority 1: Explicit backtick-wrapped filename (`hedgepool.js` or `src/hedgepool.test.js`)
    size_t pos = 0;
    while ((pos = s.find('`', pos)) != std::string::npos) {
        size_t end = s.find('`', pos + 1);
        if (end == std::string::npos) break;
        std::string inner = trim_ascii(s.substr(pos + 1, end - pos - 1));
        if (inner.find(' ') == std::string::npos && is_valid_filename_token(inner)) {
            while (!inner.empty() && (inner.back() == ':' || inner.back() == '.')) inner.pop_back();
            out_path = inner;
            return true;
        }
        pos = end + 1;
    }

    // Priority 2: Bold-wrapped filename (**hedgepool.test.js** or **File: hedgepool.js**)
    pos = 0;
    while ((pos = s.find("**", pos)) != std::string::npos) {
        size_t end = s.find("**", pos + 2);
        if (end == std::string::npos) break;
        std::string inner = trim_ascii(s.substr(pos + 2, end - pos - 2));
        if (extract_filename_token(inner, out_path)) {
            return true;
        }
        pos = end + 2;
    }

    // Priority 3: Markdown headings (### hedgepool.js), explicit file labels (File: ...),
    // or short standalone filename lines (<= 3 tokens like "1. hedgepool.js:").
    bool is_heading = (!s.empty() && s[0] == '#');
    std::string low = to_lower_ascii(s);
    bool is_label = (low.rfind("file:", 0) == 0 || low.rfind("filename:", 0) == 0 ||
                     low.rfind("path:", 0) == 0 || low.rfind("module:", 0) == 0 ||
                     low.rfind("save as:", 0) == 0 || low.rfind("create:", 0) == 0);
    int word_count = 0;
    bool in_word = false;
    for (char c : s) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            in_word = false;
        } else if (!in_word) {
            in_word = true;
            ++word_count;
        }
    }
    if (is_heading || is_label || word_count <= 3) {
        return extract_filename_token(s, out_path);
    }
    return false;
}

inline bool extract_filename_from_code_header(const std::string& code, std::string& out_path) {
    // Inspect up to the first 3 non-empty lines for a short filename comment header
    // (e.g. `// hedgepool.js`, `/* hedgepool.test.js */`, `# hedgepool.py`, skipping `'use strict';` / shebang).
    auto lines = split_output_lines(code);
    int checked = 0;
    for (const auto& raw : lines) {
        std::string line = trim_ascii(raw);
        if (line.empty()) continue;
        if (line == "'use strict';" || line == "\"use strict\";" ||
            line == "'use strict'" || line == "\"use strict\"" ||
            line.rfind("#!", 0) == 0) {
            continue;
        }
        ++checked;
        if (checked > 3) break;

        std::string body;
        if (line.rfind("//", 0) == 0) {
            body = trim_ascii(line.substr(2));
        } else if (line.rfind("#", 0) == 0) {
            body = trim_ascii(line.substr(1));
        } else if (line.rfind("/*", 0) == 0) {
            size_t close = line.find("*/", 2);
            body = (close == std::string::npos) ? line.substr(2) : line.substr(2, close - 2);
            while (!body.empty() && body[0] == '*') body.erase(body.begin());
            body = trim_ascii(body);
        } else if (line.rfind("--", 0) == 0) {
            body = trim_ascii(line.substr(2));
        } else {
            break; // First real code statement reached
        }

        std::string low = to_lower_ascii(body);
        for (const char* prefix : {"file:", "filename:", "path:", "module:"}) {
            size_t plen = std::strlen(prefix);
            if (low.rfind(prefix, 0) == 0) {
                body = trim_ascii(body.substr(plen));
                break;
            }
        }
        // Only treat short header comments (<= 3 tokens) as filename declarations
        int words = 0;
        bool in_w = false;
        for (char c : body) {
            if (std::isspace(static_cast<unsigned char>(c))) in_w = false;
            else if (!in_w) { in_w = true; ++words; }
        }
        if (words >= 1 && words <= 3 && extract_filename_token(body, out_path)) {
            return true;
        }
    }
    return false;
}

inline int parse_positive_int(const std::string& s, size_t pos, size_t* end_pos = nullptr) {
    if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return 0;
    long val = 0;
    size_t i = pos;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        val = val * 10 + (s[i] - '0');
        if (val > 10000000L) break;
        ++i;
    }
    if (end_pos) *end_pos = i;
    return static_cast<int>(val);
}

inline bool parse_file_line_col_error(
    const std::string& output,
    const std::string& target_file,
    const std::string& temp_dir,
    CompileError& err,
    const std::string& default_kind) {
    auto lines = split_output_lines(output);
    std::string base = path_basename(target_file);
    for (const auto& raw_line : lines) {
        std::string line = strip_temp_paths(raw_line, temp_dir);
        size_t fpos = line.find(base);
        if (fpos == std::string::npos) continue;
        size_t after = fpos + base.size();
        if (after >= line.size()) continue;

        int line_no = 0;
        std::string msg;
        if (line[after] == ':') {
            size_t next = 0;
            line_no = parse_positive_int(line, after + 1, &next);
            if (line_no <= 0) continue;
            // Skip optional :col:
            if (next < line.size() && line[next] == ':') {
                size_t col_end = 0;
                int col = parse_positive_int(line, next + 1, &col_end);
                if (col > 0 && col_end < line.size() && line[col_end] == ':') {
                    next = col_end + 1;
                } else {
                    next += 1;
                }
            }
            msg = trim_ascii(line.substr(next));
        } else if (line[after] == '(') {
            // TypeScript format: file.ts(LINE,COL): error TS...: msg
            size_t next = 0;
            line_no = parse_positive_int(line, after + 1, &next);
            if (line_no <= 0) continue;
            size_t close_paren = line.find("):", next);
            if (close_paren == std::string::npos) continue;
            msg = trim_ascii(line.substr(close_paren + 2));
        } else {
            continue;
        }

        // Skip pure notes/warnings if we're looking for an error
        std::string low = to_lower_ascii(msg);
        if (low.rfind("warning:", 0) == 0 || low.rfind("note:", 0) == 0) continue;
        if (msg.empty()) continue;

        err.kind = default_kind;
        err.file = base;
        err.line = line_no;
        err.message = msg;
        return true;
    }
    return false;
}

} // namespace detail

inline uint64_t fnv1a_error_hash(
    const std::string& kind,
    const std::string& normalized_msg,
    int line) {
    std::string norm = detail::normalize_error_msg(normalized_msg);
    std::string key = kind + "|" + norm + "|" + std::to_string(line);
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : key) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

inline std::string find_tool(const std::string& name) {
    if (name.empty()) return "";
    if (name.find('/') != std::string::npos) {
        return detail::is_executable_file(name) ? name : "";
    }

    std::vector<std::string> dirs;
    if (const char* path_env = std::getenv("PATH")) {
        std::string p(path_env);
        size_t start = 0;
        while (start <= p.size()) {
            size_t colon = p.find(':', start);
            std::string dir = (colon == std::string::npos) ? p.substr(start) : p.substr(start, colon - start);
            if (!dir.empty()) dirs.push_back(std::move(dir));
            if (colon == std::string::npos) break;
            start = colon + 1;
        }
    }

    if (const char* home = std::getenv("HOME")) {
        std::string h(home);
        dirs.push_back(h + "/.cargo/bin");
        dirs.push_back(h + "/.local/bin");
        dirs.push_back(h + "/.local/node/bin");
        dirs.push_back(h + "/.volta/bin");
        dirs.push_back(h + "/.fnm/current/bin");
        dirs.push_back(h + "/.asdf/shims");
        dirs.push_back(h + "/.local/share/mise/shims");
#ifndef _WIN32
        std::string nvm_root = h + "/.nvm/versions/node";
        if (DIR* nd = ::opendir(nvm_root.c_str())) {
            std::vector<std::string> vers;
            while (struct dirent* ent = ::readdir(nd)) {
                if (ent->d_name[0] != '.') vers.emplace_back(ent->d_name);
            }
            ::closedir(nd);
            std::sort(vers.begin(), vers.end(), [](const std::string& a, const std::string& b) {
                return a > b;
            });
            for (const auto& v : vers) {
                dirs.push_back(nvm_root + "/" + v + "/bin");
            }
        }
#endif
    }
    dirs.push_back("/opt/homebrew/bin");
    dirs.push_back("/usr/local/bin");
    dirs.push_back("/usr/bin");
    dirs.push_back("/bin");

    for (const auto& d : dirs) {
        std::string full = d;
        if (!full.empty() && full.back() != '/') full.push_back('/');
        full += name;
        if (detail::is_executable_file(full)) {
            return full;
        }
    }
    return "";
}

inline std::vector<CodeBlock> extract_code_blocks(const std::string& md) {
    std::vector<CodeBlock> blocks;
    const size_t n = md.size();
    size_t pos = 0;
    std::vector<std::string> prev_nonempty_lines;

    while (pos < n) {
        size_t line_start = pos;
        size_t nl = md.find('\n', pos);
        size_t line_end = (nl == std::string::npos) ? n : nl;
        size_t next_pos = (nl == std::string::npos) ? n : nl + 1;

        size_t indent = line_start;
        while (indent < line_end && (md[indent] == ' ' || md[indent] == '\t')) ++indent;

        char fence_ch = 0;
        size_t fence_len = 0;
        if (indent + 2 < line_end && (md[indent] == '`' || md[indent] == '~')) {
            fence_ch = md[indent];
            size_t k = indent;
            while (k < line_end && md[k] == fence_ch) ++k;
            fence_len = k - indent;
        }

        if (fence_len >= 3) {
            std::string info = detail::trim_ascii(md.substr(indent + fence_len, line_end - (indent + fence_len)));
            CodeBlock blk;
            blk.fence_start = line_start;
            blk.body_start = next_pos;

            // Parse info string: "lang", "lang:path", "lang path", "lang // path", or "path.ext"
            if (!info.empty()) {
                size_t sp = 0;
                while (sp < info.size() && !std::isspace(static_cast<unsigned char>(info[sp]))) ++sp;
                std::string first_tok = info.substr(0, sp);
                std::string rest = detail::trim_ascii(info.substr(sp));

                size_t colon = first_tok.find(':');
                if (colon != std::string::npos && colon > 0 && colon + 1 < first_tok.size()) {
                    blk.lang = detail::to_lower_ascii(first_tok.substr(0, colon));
                    blk.file_path = first_tok.substr(colon + 1);
                } else {
                    std::string fp;
                    if (detail::extract_filename_token(first_tok, fp)) {
                        blk.file_path = fp;
                        blk.lang = detail::path_extension(fp);
                    } else {
                        blk.lang = detail::to_lower_ascii(first_tok);
                        if (!rest.empty()) {
                            detail::extract_filename_token(rest, blk.file_path);
                        }
                    }
                }
            }

            // Check up to the 3 closest non-empty context lines above the fence (headings/bold/backticks/labels)
            if (blk.file_path.empty() && !prev_nonempty_lines.empty()) {
                for (auto it = prev_nonempty_lines.rbegin(); it != prev_nonempty_lines.rend(); ++it) {
                    if (detail::extract_filename_from_context_line(*it, blk.file_path)) {
                        break;
                    }
                }
            }

            // Scan for matching closing fence
            size_t scan = next_pos;
            bool found_close = false;
            while (scan < n) {
                size_t c_start = scan;
                size_t c_nl = md.find('\n', scan);
                size_t c_end = (c_nl == std::string::npos) ? n : c_nl;
                size_t c_next = (c_nl == std::string::npos) ? n : c_nl + 1;

                size_t ci = c_start;
                while (ci < c_end && (md[ci] == ' ' || md[ci] == '\t')) ++ci;
                if (ci < c_end && md[ci] == fence_ch) {
                    size_t ck = ci;
                    while (ck < c_end && md[ck] == fence_ch) ++ck;
                    size_t clen = ck - ci;
                    std::string trailing = detail::trim_ascii(md.substr(ck, c_end - ck));
                    if (clen >= fence_len && trailing.empty()) {
                        blk.body_end = c_start;
                        blk.fence_end = c_end;
                        found_close = true;
                        pos = c_next;
                        break;
                    }
                }
                scan = c_next;
            }

            if (!found_close) {
                blk.body_end = n;
                blk.fence_end = n;
                pos = n;
            }

            blk.code = md.substr(blk.body_start, blk.body_end - blk.body_start);

            // Fallback: inspect leading comment lines inside block (handles //, #, /* */, skipping 'use strict'/shebang)
            if (blk.file_path.empty() && !blk.code.empty()) {
                detail::extract_filename_from_code_header(blk.code, blk.file_path);
            }
            if (blk.lang.empty() && !blk.file_path.empty()) {
                blk.lang = detail::path_extension(blk.file_path);
            }

            blocks.push_back(std::move(blk));
            prev_nonempty_lines.clear();
            continue;
        }

        std::string cur_line = detail::trim_ascii(md.substr(line_start, line_end - line_start));
        if (!cur_line.empty()) {
            prev_nonempty_lines.push_back(std::move(cur_line));
            if (prev_nonempty_lines.size() > 3) {
                prev_nonempty_lines.erase(prev_nonempty_lines.begin());
            }
        }
        pos = next_pos;
    }

    return blocks;
}

inline std::string splice_code_into_markdown(
    const std::string& original_md,
    const CodeBlock& block,
    const std::string& new_code) {
    if (block.body_start > original_md.size() || block.body_end > original_md.size() ||
        block.body_start > block.body_end) {
        return original_md;
    }
    std::string replacement = new_code;
    if (!replacement.empty() && replacement.back() != '\n') {
        replacement.push_back('\n');
    }
    std::string out;
    out.reserve(original_md.size() - (block.body_end - block.body_start) + replacement.size());
    out.append(original_md, 0, block.body_start);
    out.append(replacement);
    out.append(original_md, block.body_end, std::string::npos);
    return out;
}

inline std::string splice_code_blocks_into_markdown(
    const std::string& original_md,
    const std::vector<CodeBlock>& orig_blocks,
    const std::vector<CodeBlock>& updated_blocks) {
    const size_t count = std::min(orig_blocks.size(), updated_blocks.size());
    std::vector<size_t> changed;
    for (size_t i = 0; i < count; ++i) {
        if (updated_blocks[i].code != orig_blocks[i].code) {
            changed.push_back(i);
        }
    }
    if (changed.empty()) return original_md;
    // Splice from highest offset to lowest so earlier block byte ranges never shift
    std::sort(changed.begin(), changed.end(), [&](size_t a, size_t b) {
        return orig_blocks[a].body_start > orig_blocks[b].body_start;
    });
    std::string out = original_md;
    for (size_t idx : changed) {
        out = splice_code_into_markdown(out, orig_blocks[idx], updated_blocks[idx].code);
    }
    return out;
}

inline std::string normalize_language_family(const CodeBlock& block) {
    std::string l = detail::to_lower_ascii(block.lang);
    if (l.empty() && !block.file_path.empty()) {
        l = detail::path_extension(block.file_path);
    }
    if (l == "rust" || l == "rs") return "rust";
    if (l == "python" || l == "python3" || l == "py") return "python";
    if (l == "cpp" || l == "c++" || l == "cxx" || l == "cc" || l == "hpp" || l == "hh" || l == "hxx" || l == "h++") return "cpp";
    if (l == "c" || l == "h") return "c";
    if (l == "ts" || l == "tsx" || l == "typescript") return "ts";
    if (l == "js" || l == "jsx" || l == "javascript" || l == "mjs" || l == "cjs") return "js";
    if (l == "swift") return "swift";
    if (l == "go" || l == "golang") return "go";
    return "";
}

inline bool is_test_filename(const std::string& file_path) {
    if (file_path.empty()) return false;
    std::string base = detail::to_lower_ascii(detail::path_basename(file_path));
    if (base.find(".test.") != std::string::npos ||
        base.find(".spec.") != std::string::npos ||
        base.find("_test.") != std::string::npos ||
        base.find("_spec.") != std::string::npos ||
        base.find("-test.") != std::string::npos ||
        base.find("-spec.") != std::string::npos) {
        return true;
    }
    if (base.rfind("test_", 0) == 0 || base.rfind("test-", 0) == 0 ||
        base.rfind("spec_", 0) == 0) {
        return true;
    }
    return false;
}

inline bool contains_call_token(const std::string& code, const std::string& token) {
    size_t pos = 0;
    while ((pos = code.find(token, pos)) != std::string::npos) {
        if (pos == 0) return true;
        unsigned char prev = static_cast<unsigned char>(code[pos - 1]);
        if (!(std::isalnum(prev) || prev == '_' || prev == '$' || prev == '.')) {
            return true;
        }
        pos += 1;
    }
    return false;
}

inline bool is_jest_like_code(const std::string& code) {
    if (code.find("node:test") != std::string::npos) return false;
    return (contains_call_token(code, "expect(") ||
            contains_call_token(code, "describe(") ||
            contains_call_token(code, "describe.") ||
            contains_call_token(code, "jest.") ||
            contains_call_token(code, "beforeEach(") ||
            contains_call_token(code, "afterEach(") ||
            contains_call_token(code, "test('") ||
            contains_call_token(code, "test(\"") ||
            contains_call_token(code, "test(`") ||
            contains_call_token(code, "it('") ||
            contains_call_token(code, "it(\"") ||
            contains_call_token(code, "it(`"));
}

inline bool is_test_code_block(const CodeBlock& block) {
    if (is_test_filename(block.file_path)) return true;
    std::string fam = normalize_language_family(block);
    const std::string& c = block.code;
    if (fam == "js" || fam == "ts") {
        return is_jest_like_code(c) ||
               c.find("node:test") != std::string::npos ||
               c.find("assert.") != std::string::npos ||
               c.find("assert(") != std::string::npos ||
               c.find("console.assert") != std::string::npos ||
               c.find("runTests") != std::string::npos;
    }
    if (fam == "python") {
        return c.find("def test_") != std::string::npos ||
               c.find("unittest") != std::string::npos ||
               c.find("pytest") != std::string::npos ||
               c.find("if __name__") != std::string::npos;
    }
    if (fam == "rust") {
        return c.find("#[test]") != std::string::npos ||
               c.find("#[cfg(test)]") != std::string::npos ||
               c.find("fn main(") != std::string::npos ||
               c.find("fn main (") != std::string::npos;
    }
    if (fam == "cpp" || fam == "c") {
        return c.find("main(") != std::string::npos ||
               c.find("main (") != std::string::npos;
    }
    if (fam == "go") {
        return c.find("func Test") != std::string::npos ||
               c.find("func main(") != std::string::npos;
    }
    return false;
}

inline int select_verifiable_block(const std::vector<CodeBlock>& blocks) {
    int best_test_idx = -1;
    size_t best_test_len = 0;
    int best_any_idx = -1;
    size_t best_any_len = 0;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (normalize_language_family(blocks[i]).empty()) continue;
        if (is_test_code_block(blocks[i]) && blocks[i].code.size() > best_test_len) {
            best_test_len = blocks[i].code.size();
            best_test_idx = static_cast<int>(i);
        }
        if (blocks[i].code.size() > best_any_len) {
            best_any_len = blocks[i].code.size();
            best_any_idx = static_cast<int>(i);
        }
    }
    return (best_test_idx >= 0) ? best_test_idx : best_any_idx;
}

namespace detail {

struct WorkspaceFile {
    size_t block_idx = 0;
    std::string rel_path;
    std::string family;
    bool is_primary = false;
    bool is_test = false;
};

struct SandboxWorkspace {
    std::vector<WorkspaceFile> files;
    std::string primary_path;

    bool write_all(const SandboxTempDir& tmp, const std::vector<CodeBlock>& blocks) const {
        bool ok = true;
        for (const auto& f : files) {
            if (f.block_idx < blocks.size()) {
                if (!tmp.write_file(f.rel_path, blocks[f.block_idx].code)) {
                    ok = false;
                }
            }
        }
        return ok;
    }
};

inline std::vector<std::string> extract_relative_module_refs(
    const std::string& code,
    const std::string& family) {
    std::vector<std::string> refs;
    if (family == "js" || family == "ts") {
        // Match require('./foo'), require("./foo.js"), from './foo', from "./foo"
        auto scan_quoted_after = [&](const std::string& marker) {
            size_t pos = 0;
            while ((pos = code.find(marker, pos)) != std::string::npos) {
                pos += marker.size();
                while (pos < code.size() && std::isspace(static_cast<unsigned char>(code[pos]))) ++pos;
                if (pos < code.size() && (code[pos] == '\'' || code[pos] == '"')) {
                    char q = code[pos++];
                    size_t end = code.find(q, pos);
                    if (end != std::string::npos && end > pos) {
                        std::string spec = code.substr(pos, end - pos);
                        if (spec.rfind("./", 0) == 0 && spec.size() > 2) {
                            refs.push_back(spec.substr(2));
                        }
                        pos = end + 1;
                    }
                }
            }
        };
        scan_quoted_after("require(");
        scan_quoted_after("from ");
    } else if (family == "python") {
        // Match `from <mod> import ...` or `import <mod>`
        auto lines = split_output_lines(code);
        for (const auto& raw : lines) {
            std::string l = trim_ascii(raw);
            if (l.rfind("from ", 0) == 0) {
                size_t sp = l.find(' ', 5);
                if (sp != std::string::npos && sp > 5) {
                    std::string mod = l.substr(5, sp - 5);
                    if (!mod.empty() && mod[0] != '.' && mod.find('.') == std::string::npos) {
                        refs.push_back(mod);
                    }
                }
            }
        }
    }
    return refs;
}

inline bool families_compatible_for_workspace(const std::string& primary_fam, const std::string& other_fam) {
    if (other_fam == primary_fam) return true;
    if ((primary_fam == "cpp" && other_fam == "c") || (primary_fam == "c" && other_fam == "cpp")) return true;
    if ((primary_fam == "ts" && other_fam == "js") || (primary_fam == "js" && other_fam == "ts")) return true;
    return false;
}

inline SandboxWorkspace resolve_workspace_files(
    const std::vector<CodeBlock>& blocks,
    size_t primary_idx,
    const std::string& primary_family,
    const std::string& default_primary_name,
    const std::string& default_ext) {
    SandboxWorkspace ws;
    if (primary_idx >= blocks.size()) return ws;

    auto path_exists = [&](const std::string& p) {
        std::string lp = to_lower_ascii(p);
        for (const auto& f : ws.files) {
            if (to_lower_ascii(f.rel_path) == lp) return true;
        }
        return false;
    };

    // 1. Resolve primary block first
    std::string p_path = sanitize_relative_path(blocks[primary_idx].file_path, default_primary_name);
    if (path_extension(p_path).empty() && !default_ext.empty()) {
        p_path += "." + default_ext;
    }
    ws.primary_path = p_path;
    ws.files.push_back(WorkspaceFile{
        primary_idx, p_path, primary_family, true, is_test_code_block(blocks[primary_idx])
    });

    // 2. Collect relative module imports referenced by the primary block (for unnamed sibling inference)
    std::vector<std::string> inferred_refs =
        extract_relative_module_refs(blocks[primary_idx].code, primary_family);

    // 3. First pass: add all blocks that have an explicit file_path (same family or named companion like package.json)
    std::vector<size_t> unnamed_companions;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (i == primary_idx) continue;
        std::string fam = normalize_language_family(blocks[i]);
        bool same_fam = !fam.empty() && families_compatible_for_workspace(primary_family, fam);
        if (!blocks[i].file_path.empty()) {
            // Skip non-source shell scripts or unrelated docs unless explicitly compatible or data/config
            std::string rel = sanitize_relative_path(blocks[i].file_path, "");
            if (rel.empty()) continue;
            if (same_fam && path_extension(rel).empty() && !default_ext.empty()) {
                rel += "." + default_ext;
            }
            if (path_exists(rel)) continue;
            ws.files.push_back(WorkspaceFile{
                i, rel, fam, false, is_test_code_block(blocks[i])
            });
        } else if (same_fam) {
            unnamed_companions.push_back(i);
        }
    }

    // 4. Second pass: assign inferred module filenames (e.g. require('./hedgepool') -> hedgepool.js)
    //    to unnamed same-family companion blocks so CommonJS/Python imports work even when a heading was omitted!
    for (size_t idx : unnamed_companions) {
        std::string assigned;
        for (const auto& ref : inferred_refs) {
            std::string cand = sanitize_relative_path(ref, "");
            if (cand.empty()) continue;
            if (path_extension(cand).empty() && !default_ext.empty()) {
                cand += "." + default_ext;
            }
            if (!path_exists(cand)) {
                assigned = cand;
                break;
            }
        }
        if (assigned.empty()) {
            assigned = "module_" + std::to_string(idx) + (default_ext.empty() ? "" : ("." + default_ext));
        }
        if (!path_exists(assigned)) {
            ws.files.push_back(WorkspaceFile{
                idx, assigned, normalize_language_family(blocks[idx]), false, is_test_code_block(blocks[idx])
            });
        }
    }

    return ws;
}

inline CompileReport verify_rust(
    const std::vector<CodeBlock>& blocks,
    size_t primary_idx,
    const std::atomic<bool>* cancel) {
    CompileReport rep;
    if (primary_idx >= blocks.size()) return rep;
    const CodeBlock& block = blocks[primary_idx];
    std::string rustc = find_tool("rustc");
    if (rustc.empty()) return rep;

    SandboxTempDir tmp;
    if (!tmp.valid()) return rep;

    auto t0 = std::chrono::steady_clock::now();
    rep.ran = true;
    rep.engine = "rustc";

    SandboxWorkspace ws = resolve_workspace_files(blocks, primary_idx, "rust", "main.rs", "rs");
    std::string fname = ws.primary_path;
    if (path_extension(fname) != "rs") {
        fname = "main.rs";
        if (!ws.files.empty()) ws.files[0].rel_path = fname;
    }
    ws.write_all(tmp, blocks);

    bool has_tests = (block.code.find("#[test]") != std::string::npos ||
                      block.code.find("#[cfg(test)]") != std::string::npos);
    bool has_main = (block.code.find("fn main(") != std::string::npos ||
                     block.code.find("fn main (") != std::string::npos);

    std::vector<std::string> cmd = {rustc, "--edition", "2021", "--color", "never"};
    if (has_tests) {
        cmd.push_back("--test");
    } else if (!has_main) {
        cmd.push_back("--crate-type");
        cmd.push_back("lib");
    }
    cmd.push_back(fname);
    cmd.push_back("-o");
    cmd.push_back("orochi_bin");

    ProcResult comp = run_sandbox_process(cmd, tmp.path(), 6000, {{"NO_COLOR", "1"}}, cancel);
    rep.raw_output = comp.output;
    rep.timed_out = comp.timed_out;

    if (comp.timed_out) {
        rep.first_error.kind = "timeout";
        rep.first_error.file = fname;
        rep.first_error.message = "rustc compilation timed out (>6s)";
        rep.first_error.hash = fnv1a_error_hash("timeout", rep.first_error.message, 0);
        rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return rep;
    }

    if (comp.exit_code != 0) {
        auto lines = split_output_lines(comp.output);
        for (size_t i = 0; i < lines.size(); ++i) {
            std::string l = trim_ascii(lines[i]);
            bool is_err = (l.rfind("error[", 0) == 0 || l.rfind("error:", 0) == 0);
            if (!is_err) continue;
            if (l.find("aborting due to") != std::string::npos ||
                l.find("could not compile") != std::string::npos) {
                continue;
            }
            rep.first_error.kind = "compile";
            rep.first_error.message = l;
            rep.first_error.file = fname;
            // Scan next lines for `--> file:LINE:col`
            for (size_t j = i + 1; j < std::min(lines.size(), i + 6); ++j) {
                std::string sub = strip_temp_paths(trim_ascii(lines[j]), tmp.path());
                size_t arrow = sub.find("--> ");
                if (arrow != std::string::npos) {
                    std::string loc = trim_ascii(sub.substr(arrow + 4));
                    size_t c1 = loc.find(':');
                    if (c1 != std::string::npos) {
                        rep.first_error.file = path_basename(loc.substr(0, c1));
                        rep.first_error.line = parse_positive_int(loc, c1 + 1);
                    }
                    break;
                }
            }
            break;
        }
        if (rep.first_error.message.empty()) {
            rep.first_error.kind = "compile";
            rep.first_error.file = fname;
            rep.first_error.message = normalize_error_msg(comp.output.substr(0, 240), tmp.path());
        }
        rep.first_error.hash = fnv1a_error_hash(
            rep.first_error.kind, rep.first_error.message, rep.first_error.line);
        rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return rep;
    }

    rep.compiled_ok = true;

    if (has_tests) {
        ProcResult run = run_sandbox_process({"./orochi_bin", "--color", "never"}, tmp.path(), 6000, {}, cancel);
        rep.raw_output += "\n" + run.output;
        rep.timed_out = run.timed_out;

        if (run.timed_out) {
            rep.tests_ok = false;
            rep.tests_failed = 1;
            rep.first_error.kind = "timeout";
            rep.first_error.file = fname;
            rep.first_error.message = "rust test execution timed out (>6s)";
            rep.first_error.hash = fnv1a_error_hash("timeout", rep.first_error.message, 0);
            rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return rep;
        }

        // Parse `test result: ok. N passed; M failed;`
        auto lines = split_output_lines(run.output);
        for (const auto& l : lines) {
            size_t tr = l.find("test result:");
            if (tr == std::string::npos) continue;
            size_t p_pos = l.find(" passed", tr);
            if (p_pos != std::string::npos) {
                size_t num_end = p_pos;
                size_t num_start = num_end;
                while (num_start > tr && std::isdigit(static_cast<unsigned char>(l[num_start - 1]))) {
                    --num_start;
                }
                if (num_start < num_end) {
                    rep.tests_passed = std::atoi(l.substr(num_start, num_end - num_start).c_str());
                }
            }
            size_t f_pos = l.find(" failed", tr);
            if (f_pos != std::string::npos) {
                size_t num_end = f_pos;
                size_t num_start = num_end;
                while (num_start > tr && std::isdigit(static_cast<unsigned char>(l[num_start - 1]))) {
                    --num_start;
                }
                if (num_start < num_end) {
                    rep.tests_failed = std::atoi(l.substr(num_start, num_end - num_start).c_str());
                }
            }
        }

        if (run.exit_code == 0 && rep.tests_failed == 0) {
            rep.tests_ok = true;
        } else {
            rep.tests_ok = false;
            if (rep.tests_failed == 0) rep.tests_failed = 1;

            // Extract failing test name & panic location
            std::string failing_test;
            std::string panic_msg;
            int panic_line = 0;

            for (size_t i = 0; i < lines.size(); ++i) {
                std::string l = trim_ascii(lines[i]);
                if (failing_test.empty() && l.rfind("---- ", 0) == 0 &&
                    l.find(" stdout ----") != std::string::npos) {
                    size_t end_t = l.find(" stdout ----");
                    failing_test = l.substr(5, end_t - 5);
                }
                if (panic_msg.empty() && l.find("panicked at ") != std::string::npos) {
                    std::string clean_l = strip_temp_paths(l, tmp.path());
                    // Strip nondeterministic OS thread ID like "thread 'foo' (14939194) panicked"
                    size_t lparen = clean_l.find(" (");
                    size_t pan_pos = clean_l.find(") panicked at ");
                    if (lparen != std::string::npos && pan_pos != std::string::npos && lparen < pan_pos) {
                        bool all_digits = (pan_pos > lparen + 2);
                        for (size_t k = lparen + 2; k < pan_pos; ++k) {
                            if (!std::isdigit(static_cast<unsigned char>(clean_l[k]))) {
                                all_digits = false;
                                break;
                            }
                        }
                        if (all_digits) {
                            clean_l.erase(lparen, (pan_pos + 1) - lparen);
                        }
                    }
                    size_t fidx = clean_l.find(fname + ":");
                    if (fidx != std::string::npos) {
                        panic_line = parse_positive_int(clean_l, fidx + fname.size() + 1);
                    }
                    panic_msg = clean_l;
                    if (i + 1 < lines.size()) {
                        std::string next_l = trim_ascii(lines[i + 1]);
                        if (!next_l.empty() && next_l.rfind("note:", 0) != 0 &&
                            next_l.rfind("----", 0) != 0) {
                            panic_msg += " | " + next_l;
                        }
                    }
                }
            }

            rep.first_error.kind = "test";
            rep.first_error.file = fname;
            rep.first_error.line = panic_line;
            if (!failing_test.empty() && !panic_msg.empty()) {
                rep.first_error.message = failing_test + ": " + panic_msg;
            } else if (!panic_msg.empty()) {
                rep.first_error.message = panic_msg;
            } else if (!failing_test.empty()) {
                rep.first_error.message = "test failed: " + failing_test;
            } else {
                rep.first_error.message = "rust test failed (exit " + std::to_string(run.exit_code) + ")";
            }
            rep.first_error.hash = fnv1a_error_hash(
                rep.first_error.kind, rep.first_error.message, rep.first_error.line);
        }
    } else if (has_main) {
        ProcResult run = run_sandbox_process({"./orochi_bin"}, tmp.path(), 6000, {}, cancel);
        rep.raw_output += "\n" + run.output;
        rep.timed_out = run.timed_out;
        if (!run.timed_out && run.exit_code == 0) {
            rep.tests_ok = true;
            rep.tests_passed = 1;
        } else {
            rep.tests_ok = false;
            rep.tests_failed = 1;
            rep.first_error.kind = run.timed_out ? "timeout" : "runtime";
            rep.first_error.file = fname;
            std::string clean = strip_temp_paths(run.output, tmp.path());
            size_t fidx = clean.find(fname + ":");
            if (fidx != std::string::npos) {
                rep.first_error.line = parse_positive_int(clean, fidx + fname.size() + 1);
            } else {
                size_t lidx = clean.find(", line ");
                if (lidx != std::string::npos) {
                    rep.first_error.line = parse_positive_int(clean, lidx + 7);
                }
            }
            rep.first_error.message = run.timed_out
                ? "rust binary execution timed out (>6s)"
                : normalize_error_msg(clean.substr(0, 240), tmp.path());
            if (rep.first_error.message.empty()) {
                rep.first_error.message = "binary exited with code " + std::to_string(run.exit_code);
            }
            rep.first_error.hash = fnv1a_error_hash(
                rep.first_error.kind, rep.first_error.message, rep.first_error.line);
        }
    } else {
        rep.tests_ok = true;
    }

    rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

inline CompileReport verify_python(
    const std::vector<CodeBlock>& blocks,
    size_t primary_idx,
    const std::string& user_prompt,
    const std::atomic<bool>* cancel) {
    CompileReport rep;
    if (primary_idx >= blocks.size()) return rep;
    const CodeBlock& block = blocks[primary_idx];
    std::string py = find_tool("python3");
    if (py.empty()) return rep;

    SandboxTempDir tmp;
    if (!tmp.valid()) return rep;

    auto t0 = std::chrono::steady_clock::now();
    rep.ran = true;
    rep.engine = "python3";

    SandboxWorkspace ws = resolve_workspace_files(blocks, primary_idx, "python", "module.py", "py");
    std::string fname = ws.primary_path;
    if (path_extension(fname) != "py") {
        fname = "module.py";
        if (!ws.files.empty()) ws.files[0].rel_path = fname;
    }
    ws.write_all(tmp, blocks);

    const std::vector<std::pair<std::string, std::string>> py_env = {
        {"PYTHONDONTWRITEBYTECODE", "1"},
        {"PYTHONUNBUFFERED", "1"},
    };

    // Step 1: Syntax check all Python workspace files via py_compile (dependencies first, primary last)
    std::vector<std::string> py_files;
    for (const auto& wf : ws.files) {
        if (!wf.is_primary && path_extension(wf.rel_path) == "py") {
            py_files.push_back(wf.rel_path);
        }
    }
    py_files.push_back(fname);

    for (const auto& pf : py_files) {
        ProcResult syn = run_sandbox_process({py, "-m", "py_compile", pf}, tmp.path(), 6000, py_env, cancel);
        if (!rep.raw_output.empty() && !syn.output.empty()) rep.raw_output += "\n";
        rep.raw_output += syn.output;
        rep.timed_out = syn.timed_out;
        if (syn.timed_out || syn.exit_code != 0) {
            rep.first_error.kind = syn.timed_out ? "timeout" : "syntax";
            rep.first_error.file = pf;
            auto lines = split_output_lines(syn.output);
            for (const auto& l : lines) {
                size_t lp = l.find(", line ");
                if (lp != std::string::npos) {
                    int ln = parse_positive_int(l, lp + 7);
                    if (ln > 0) rep.first_error.line = ln;
                }
                std::string tr = trim_ascii(l);
                if (tr.find("SyntaxError:") != std::string::npos ||
                    tr.find("IndentationError:") != std::string::npos ||
                    tr.find("TabError:") != std::string::npos) {
                    rep.first_error.message = tr;
                }
            }
            if (rep.first_error.message.empty()) {
                rep.first_error.message = syn.timed_out
                    ? "python3 syntax check timed out"
                    : normalize_error_msg(syn.output.substr(0, 240), tmp.path());
            }
            rep.first_error.hash = fnv1a_error_hash(
                rep.first_error.kind, rep.first_error.message, rep.first_error.line);
            rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return rep;
        }
    }

    // Step 2: Strict type check if prompt mentions mypy or strict
    if (contains_icase(user_prompt, "mypy") || contains_icase(user_prompt, "strict")) {
        std::string mypy = find_tool("mypy");
        if (!mypy.empty()) {
            ProcResult mp = run_sandbox_process(
                {mypy, "--strict", "--no-color-output", "--no-error-summary", fname},
                tmp.path(), 6000, py_env, cancel);
            rep.raw_output += "\n" + mp.output;
            if (mp.exit_code != 0) {
                if (!parse_file_line_col_error(mp.output, fname, tmp.path(), rep.first_error, "type")) {
                    rep.first_error.kind = "type";
                    rep.first_error.file = fname;
                    rep.first_error.message = normalize_error_msg(mp.output.substr(0, 240), tmp.path());
                }
                rep.first_error.hash = fnv1a_error_hash(
                    rep.first_error.kind, rep.first_error.message, rep.first_error.line);
                rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return rep;
            }
        } else {
            // Compact AST bare-Generic checker (catches bare `-> TTLCache:` when `class TTLCache(Generic[...])`)
            static const char* kAstChecker = R"PY(
import ast, sys
path = sys.argv[1]
src = open(path, encoding="utf-8").read()
tree = ast.parse(src, filename=path)
generics = set()
for node in ast.walk(tree):
    if isinstance(node, ast.ClassDef):
        if getattr(node, "type_params", None):
            generics.add(node.name)
        for b in node.bases:
            if isinstance(b, ast.Subscript):
                v = b.value
                if (isinstance(v, ast.Name) and v.id == "Generic") or (isinstance(v, ast.Attribute) and v.attr == "Generic"):
                    generics.add(node.name)
errors = []
def check_ann(node, line, in_sub=False, force_line=False):
    if node is None: return
    cur_line = line if force_line else getattr(node, "lineno", line)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try: check_ann(ast.parse(node.value, mode="eval").body, cur_line, in_sub, True)
        except SyntaxError: pass
    elif isinstance(node, ast.Subscript):
        check_ann(node.value, cur_line, True, force_line)
        check_ann(node.slice, cur_line, False, force_line)
    elif isinstance(node, ast.Name) and not in_sub and node.id in generics:
        errors.append((cur_line, f"Missing type parameters for generic type \"{node.id}\" [type-arg]"))
    else:
        for ch in ast.iter_child_nodes(node): check_ann(ch, cur_line, False, force_line)
for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs) + ([node.args.vararg] if node.args.vararg else []) + ([node.args.kwarg] if node.args.kwarg else []):
            check_ann(a.annotation, getattr(a, "lineno", node.lineno))
        check_ann(node.returns, getattr(node.returns, "lineno", node.lineno))
    elif isinstance(node, ast.AnnAssign):
        check_ann(node.annotation, getattr(node, "lineno", 1))
if errors:
    errors.sort()
    print(f"OROCHI_AST_TYPE_ERR:{errors[0][0]}:{errors[0][1]}")
    sys.exit(1)
)PY";
            tmp.write_file("_orochi_ast_check.py", kAstChecker);
            ProcResult ac = run_sandbox_process({py, "_orochi_ast_check.py", fname}, tmp.path(), 6000, py_env, cancel);
            rep.raw_output += "\n" + ac.output;
            if (ac.exit_code != 0) {
                auto lines = split_output_lines(ac.output);
                for (const auto& l : lines) {
                    const std::string tag = "OROCHI_AST_TYPE_ERR:";
                    size_t tp = l.find(tag);
                    if (tp != std::string::npos) {
                        size_t p1 = tp + tag.size();
                        size_t c2 = l.find(':', p1);
                        if (c2 != std::string::npos) {
                            rep.first_error.kind = "type";
                            rep.first_error.file = fname;
                            rep.first_error.line = parse_positive_int(l, p1);
                            rep.first_error.message = trim_ascii(l.substr(c2 + 1));
                            break;
                        }
                    }
                }
                if (rep.first_error.message.empty()) {
                    rep.first_error.kind = "type";
                    rep.first_error.file = fname;
                    rep.first_error.message = normalize_error_msg(ac.output.substr(0, 240), tmp.path());
                }
                rep.first_error.hash = fnv1a_error_hash(
                    rep.first_error.kind, rep.first_error.message, rep.first_error.line);
                rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return rep;
            }
        }
    }

    rep.compiled_ok = true;

    // Step 3: Run tests if present
    bool has_tests = (block.code.find("def test_") != std::string::npos ||
                      block.code.find("unittest") != std::string::npos ||
                      block.code.find("assert ") != std::string::npos ||
                      block.code.find("assert(") != std::string::npos ||
                      block.code.find("pytest") != std::string::npos ||
                      block.code.find("if __name__") != std::string::npos);

    if (!has_tests) {
        rep.tests_ok = true;
        rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return rep;
    }

    static const char* kPyTestRunner = R"PY(
import asyncio, collections, inspect, io, math, os, pathlib, re, shutil, sys, tempfile, traceback, types, unittest, warnings

_ORIG_STDOUT = sys.stdout
_ORIG_STDERR = sys.stderr
target = os.path.abspath(sys.argv[1])
target_real = os.path.realpath(target)
_target_dir = os.path.dirname(target_real)
if _target_dir and _target_dir not in sys.path:
    sys.path.insert(0, _target_dir)
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
src = open(target, encoding="utf-8").read()
src_lines = src.splitlines()
_last_main_stats = None

def _install_pytest_shim():
    mod = types.ModuleType("pytest")
    mod.__version__ = "8.0.0-orochi-shim"
    class _Skipped(BaseException): pass
    class _XFailed(BaseException): pass
    class _Failed(AssertionError): pass
    class _ExcInfo:
        def __init__(self): self.type = None; self.value = None; self.tb = None
        def match(self, regexp):
            if not re.search(regexp, str(self.value)):
                raise AssertionError(f"Regex pattern {regexp!r} did not match {str(self.value)!r}")
            return True
    class _RaisesCtx:
        def __init__(self, expected, match=None):
            self.expected = expected; self.match = match; self.info = _ExcInfo()
        def __enter__(self): return self.info
        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(f"DID NOT RAISE {self.expected}")
            if not issubclass(et, self.expected):
                return False
            self.info.type, self.info.value, self.info.tb = et, ev, tb
            if self.match is not None and not re.search(self.match, str(ev)):
                raise AssertionError(f"Regex pattern {self.match!r} did not match {str(ev)!r}")
            return True
    def _raises(expected, *args, match=None, **kwargs):
        if not args and not kwargs:
            return _RaisesCtx(expected, match=match)
        fn = args[0]
        with _RaisesCtx(expected, match=match) as info:
            fn(*args[1:], **kwargs)
        return info
    class _WarnsCtx:
        def __init__(self, expected=Warning, match=None):
            self.expected = expected; self.match = match; self._ctx = None; self._rec = None
        def __enter__(self):
            self._ctx = warnings.catch_warnings(record=True)
            self._rec = self._ctx.__enter__()
            warnings.simplefilter("always")
            return self._rec
        def __exit__(self, et, ev, tb):
            self._ctx.__exit__(et, ev, tb)
            if et is not None: return False
            if self.expected is None: return False
            matched = [w for w in self._rec if issubclass(w.category, self.expected) and (self.match is None or re.search(self.match, str(w.message)))]
            if not matched:
                raise AssertionError(f"DID NOT WARN {self.expected}")
            return False
    def _warns(expected=Warning, *args, match=None, **kwargs):
        if not args and not kwargs:
            return _WarnsCtx(expected, match=match)
        fn = args[0]
        with _WarnsCtx(expected, match=match):
            return fn(*args[1:], **kwargs)
    class _Approx:
        def __init__(self, expected, rel=None, abs=None, nan_ok=False):
            self.expected = expected
            self.rel = 1e-6 if rel is None else rel
            self.abs = 1e-12 if abs is None else abs
            self.nan_ok = nan_ok
        def __eq__(self, other):
            if isinstance(self.expected, (list, tuple)) and isinstance(other, (list, tuple)):
                return len(self.expected) == len(other) and all(_Approx(a, self.rel, self.abs, self.nan_ok) == b for a, b in zip(self.expected, other))
            if isinstance(self.expected, dict) and isinstance(other, dict):
                return self.expected.keys() == other.keys() and all(_Approx(self.expected[k], self.rel, self.abs, self.nan_ok) == other[k] for k in self.expected)
            if isinstance(self.expected, complex) or isinstance(other, complex):
                e, o = complex(self.expected), complex(other)
                return abs(e - o) <= max(self.rel * max(abs(e), abs(o)), self.abs)
            try:
                ef, of = float(self.expected), float(other)
            except (TypeError, ValueError):
                return False
            if math.isnan(ef) and math.isnan(of):
                return bool(self.nan_ok)
            return math.isclose(of, ef, rel_tol=self.rel, abs_tol=self.abs)
        def __repr__(self): return f"approx({self.expected!r})"
    class _Param:
        def __init__(self, values, marks=(), id=None):
            self.values = values
            if marks is None: self.marks = ()
            elif isinstance(marks, (list, tuple)): self.marks = tuple(marks)
            else: self.marks = (marks,)
            self.id = id
    class _MarkObj:
        def __init__(self, name, args=(), kwargs=None):
            self.name = name; self.args = args; self.kwargs = kwargs or {}
        def _apply(self, obj):
            marks = list(getattr(obj, "pytestmark", []))
            marks.append(self)
            obj.pytestmark = marks
            return obj
        def __call__(self, *args, **kwargs):
            if (len(args) == 1 and not kwargs and
                (inspect.isfunction(args[0]) or inspect.isclass(args[0])) and
                self.name not in ("parametrize", "skipif") and
                not self.args and not self.kwargs):
                return self._apply(args[0])
            if not self.args and not self.kwargs:
                return _MarkObj(self.name, args, kwargs)
            if len(args) == 1 and not kwargs and (inspect.isfunction(args[0]) or inspect.isclass(args[0])):
                return self._apply(args[0])
            return _MarkObj(self.name, args, kwargs)
    class _MarkGen:
        def __getattr__(self, name):
            return _MarkObj(name)
    def _fixture(*a, **kw):
        if len(a) == 1 and callable(a[0]) and not kw:
            a[0]._orochi_fixture = True
            return a[0]
        def deco(fn):
            fn._orochi_fixture = True
            if "name" in kw and kw["name"]: fn._orochi_fixture_name = kw["name"]
            return fn
        return deco
    def _fail(msg="", **_kw): raise _Failed(msg or "pytest.fail")
    def _skip(msg="", **_kw): raise _Skipped(msg)
    def _xfail(reason=""): raise _XFailed(reason)
    def _importorskip(modname, **_kw):
        try: return __import__(modname)
        except ImportError as e: raise _Skipped(str(e))
    def _param(*values, marks=(), id=None):
        return _Param(values, marks=marks, id=id)
    def _main(args=None, plugins=None):
        global _last_main_stats
        frame = inspect.currentframe()
        caller_globals = frame.f_back.f_globals if (frame and frame.f_back) else {}
        p, f, fe, _, _errs = _run_namespace_tests(caller_globals, caller_globals.get("__name__", "__main__"))
        _last_main_stats = (p, f, fe)
        return 0 if f == 0 else 1
    _fail.Exception = _Failed
    _skip.Exception = _Skipped
    _xfail.Exception = _XFailed
    mod.raises = _raises
    mod.warns = _warns
    mod.approx = lambda expected, rel=None, abs=None, nan_ok=False: _Approx(expected, rel, abs, nan_ok)
    mod.param = _param
    mod.fail = _fail
    mod.skip = _skip
    mod.xfail = _xfail
    mod.importorskip = _importorskip
    mod.mark = _MarkGen()
    mod.fixture = _fixture
    mod.main = _main
    mod._Skipped = _Skipped
    mod._XFailed = _XFailed
    sys.modules["pytest"] = mod
    return mod

try:
    import pytest as _active_pytest
except ImportError:
    _active_pytest = _install_pytest_shim()

def _collect_outcome_types():
    skip_t = [unittest.SkipTest]
    xfail_t = []
    pm = sys.modules.get("pytest")
    if pm is not None:
        for attr, dst in (("_Skipped", skip_t), ("_XFailed", xfail_t)):
            c = getattr(pm, attr, None)
            if isinstance(c, type) and issubclass(c, BaseException): dst.append(c)
        for fn_name, dst in (("skip", skip_t), ("xfail", xfail_t)):
            fn = getattr(pm, fn_name, None)
            c = getattr(fn, "Exception", None)
            if isinstance(c, type) and issubclass(c, BaseException) and c not in dst: dst.append(c)
    return tuple(skip_t), tuple(xfail_t)

_SKIP_TYPES, _XFAIL_TYPES = _collect_outcome_types()

def _extract_line_and_msg(exc, tb):
    frames = traceback.extract_tb(tb)
    line_no = 0
    for fr in reversed(frames):
        if fr.filename == target or os.path.realpath(fr.filename) == target_real:
            line_no = fr.lineno or 0
            break
    if line_no == 0 and hasattr(exc, "lineno") and exc.lineno:
        line_no = int(exc.lineno)
    exc_txt = str(exc).strip()
    if not exc_txt and isinstance(exc, AssertionError) and 1 <= line_no <= len(src_lines):
        snip = src_lines[line_no - 1].strip()
        msg = f"AssertionError ({snip})" if snip else "AssertionError"
    elif exc_txt:
        msg = f"{type(exc).__name__}: {exc_txt}"
    else:
        msg = type(exc).__name__
    return line_no, msg.replace("\n", " ")

def _get_marks(obj):
    pm = getattr(obj, "pytestmark", None)
    if pm is None: return []
    return list(pm) if isinstance(pm, (list, tuple)) else [pm]

def _marks_skip_reason(marks):
    for m in marks:
        mn = getattr(m, "name", "")
        if mn == "skip":
            return (m.kwargs.get("reason") if hasattr(m, "kwargs") else "") or "skipped"
        if mn == "skipif":
            args = getattr(m, "args", ())
            cond = args[0] if args else getattr(m, "kwargs", {}).get("condition", False)
            if isinstance(cond, str):
                try: cond = bool(eval(cond))
                except Exception: cond = False
            if cond:
                return getattr(m, "kwargs", {}).get("reason", "") or "skipped"
    return None

def _marks_xfail_info(marks):
    for m in marks:
        if getattr(m, "name", "") == "xfail":
            args = getattr(m, "args", ())
            kw = getattr(m, "kwargs", {})
            cond = args[0] if args else kw.get("condition", True)
            if cond:
                return (True, kw.get("raises", None), bool(kw.get("strict", False)))
    return (False, None, False)

def _expand_params(marks):
    plist = []
    for m in marks:
        if getattr(m, "name", "") != "parametrize": continue
        args = getattr(m, "args", ())
        kw = getattr(m, "kwargs", {})
        an = args[0] if len(args) >= 1 else kw.get("argnames", "")
        av = args[1] if len(args) >= 2 else kw.get("argvalues", [])
        names = [a.strip() for a in an.split(",") if a.strip()] if isinstance(an, str) else list(an)
        plist.append((names, list(av)))
    if not plist:
        return [({}, (), None)]
    combos = [({}, (), None)]
    for names, vals in reversed(plist):
        nxt = []
        for c_dict, c_marks, c_id in combos:
            for v in vals:
                v_marks = ()
                v_id = None
                is_param = hasattr(v, "values") and hasattr(v, "marks")
                if is_param:
                    v_marks = tuple(v.marks) if isinstance(v.marks, (list, tuple)) else (v.marks,)
                    v_id = getattr(v, "id", None)
                    raw = v.values[0] if len(names) == 1 else v.values
                else:
                    raw = v
                row = dict(c_dict)
                if len(names) == 1:
                    row[names[0]] = raw
                else:
                    for k, item in zip(names, raw):
                        row[k] = item
                merged_id = f"{c_id}-{v_id}" if (c_id and v_id) else (v_id or c_id)
                nxt.append((row, c_marks + v_marks, merged_id))
        combos = nxt
    return combos

class _MiniMonkeyPatch:
    def __init__(self): self._undo = []
    def setattr(self, target_obj, name, value=None, raising=True):
        if isinstance(target_obj, str):
            mod_name, attr = target_obj.rsplit(".", 1)
            target_obj = __import__(mod_name, fromlist=[attr])
            value, name = name, attr
        sentinel = object()
        old = getattr(target_obj, name, sentinel)
        if old is sentinel and raising: raise AttributeError(name)
        setattr(target_obj, name, value)
        self._undo.append(lambda o=target_obj, n=name, v=old, s=sentinel: delattr(o, n) if v is s else setattr(o, n, v))
    def delattr(self, target_obj, name, raising=True):
        if not hasattr(target_obj, name):
            if raising: raise AttributeError(name)
            return
        old = getattr(target_obj, name)
        delattr(target_obj, name)
        self._undo.append(lambda o=target_obj, n=name, v=old: setattr(o, n, v))
    def setitem(self, mapping, name, value):
        sentinel = object()
        old = mapping.get(name, sentinel)
        mapping[name] = value
        self._undo.append(lambda m=mapping, n=name, v=old, s=sentinel: m.pop(n, None) if v is s else m.__setitem__(n, v))
    def delitem(self, mapping, name, raising=True):
        if name not in mapping:
            if raising: raise KeyError(name)
            return
        old = mapping.pop(name)
        self._undo.append(lambda m=mapping, n=name, v=old: m.__setitem__(n, v))
    def setenv(self, name, value): self.setitem(os.environ, name, str(value))
    def delenv(self, name, raising=True): self.delitem(os.environ, name, raising=raising)
    def chdir(self, path):
        old = os.getcwd()
        os.chdir(str(path))
        self._undo.append(lambda d=old: os.chdir(d))
    def syspath_prepend(self, path):
        sys.path.insert(0, str(path))
        self._undo.append(lambda p=str(path): sys.path.remove(p) if p in sys.path else None)
    def undo(self):
        for fn in reversed(self._undo):
            try: fn()
            except Exception: pass
        self._undo.clear()

_CaptureResult = collections.namedtuple("CaptureResult", ["out", "err"])
class _MiniCapsys:
    def __init__(self):
        self._old_out, self._old_err = sys.stdout, sys.stderr
        self._out, self._err = io.StringIO(), io.StringIO()
        sys.stdout, sys.stderr = self._out, self._err
    def readouterr(self):
        res = _CaptureResult(self._out.getvalue(), self._err.getvalue())
        self._out.seek(0); self._out.truncate(0)
        self._err.seek(0); self._err.truncate(0)
        return res
    def close(self):
        sys.stdout, sys.stderr = self._old_out, self._old_err

def _unwrap_fixture(obj):
    if hasattr(obj, "_get_wrapped_function"):
        return obj._get_wrapped_function()
    return obj

def _collect_fixtures(ns, cls=None):
    fx = {}
    for k, v in ns.items():
        if getattr(v, "_orochi_fixture", False) or hasattr(v, "_pytestfixturefunction") or hasattr(v, "_get_wrapped_function"):
            fn = _unwrap_fixture(v)
            if callable(fn):
                fname = getattr(v, "_orochi_fixture_name", None) or k
                fx[fname] = fn
    if cls is not None:
        for k in dir(cls):
            v = getattr(cls, k, None)
            if getattr(v, "_orochi_fixture", False) or hasattr(v, "_pytestfixturefunction") or hasattr(v, "_get_wrapped_function"):
                fn = _unwrap_fixture(v)
                if callable(fn):
                    fname = getattr(v, "_orochi_fixture_name", None) or k
                    fx[fname] = fn
    return fx

def _resolve_and_call(fn, bound_kwargs, fixtures, inst=None):
    teardowns = []
    cache = {}
    def _get_fixture(pname):
        if pname in cache: return cache[pname]
        if pname in ("tmp_path", "tmpdir"):
            td = tempfile.mkdtemp(prefix="orochi_tp_")
            teardowns.append(lambda d=td: shutil.rmtree(d, ignore_errors=True))
            val = pathlib.Path(td)
            cache[pname] = val
            return val
        if pname in ("capsys", "capfd"):
            cap = _MiniCapsys()
            teardowns.append(cap.close)
            cache[pname] = cap
            return cap
        if pname == "monkeypatch":
            mp = _MiniMonkeyPatch()
            teardowns.append(mp.undo)
            cache[pname] = mp
            return mp
        f_fn = fixtures[pname]
        f_sig = inspect.signature(f_fn)
        f_kw = {}
        f_args = []
        for idx, (fp, param) in enumerate(f_sig.parameters.items()):
            if idx == 0 and fp == "self" and inst is not None:
                f_args.append(inst)
            elif fp in bound_kwargs:
                f_kw[fp] = bound_kwargs[fp]
            elif fp in fixtures or fp in ("tmp_path", "tmpdir", "capsys", "capfd", "monkeypatch"):
                f_kw[fp] = _get_fixture(fp)
        val = f_fn(*f_args, **f_kw)
        if inspect.isgenerator(val):
            yielded = next(val)
            def _fin(g=val):
                try: next(g)
                except StopIteration: pass
            teardowns.append(_fin)
            cache[pname] = yielded
            return yielded
        cache[pname] = val
        return val
    try:
        sig = inspect.signature(fn)
        kwargs = {}
        for pname, param in sig.parameters.items():
            if pname in bound_kwargs:
                kwargs[pname] = bound_kwargs[pname]
            elif pname in fixtures or pname in ("tmp_path", "tmpdir", "capsys", "capfd", "monkeypatch"):
                kwargs[pname] = _get_fixture(pname)
        res = fn(**kwargs)
        if inspect.iscoroutine(res):
            asyncio.run(res)
    finally:
        for td in reversed(teardowns):
            try: td()
            except Exception: pass

def _format_case_name(base_name, combo, cid):
    if cid: return f"{base_name}[{cid}]"
    if not combo: return base_name
    parts = ", ".join(f"{k}={v!r}" for k, v in combo.items())
    if len(parts) > 72: parts = parts[:69] + "..."
    return f"{base_name}[{parts}]"

def _run_namespace_tests(ns, mod_name):
    passed = 0
    failed = 0
    first_err = None
    all_errs = []
    seen_err_keys = set()
    mod_fixtures = _collect_fixtures(ns)

    def _record_fail(kind, tname, exc, tb):
        nonlocal failed, first_err
        failed += 1
        ln, msg = _extract_line_and_msg(exc, tb)
        entry = (kind, ln, f"{tname}: {msg}")
        if first_err is None:
            first_err = entry
        if len(all_errs) < 5:
            ek = f"{ln}:{tname}:{msg}"
            if ek not in seen_err_keys:
                seen_err_keys.add(ek)
                all_errs.append(entry)

    def _exec_one(tname, fn, combo, all_marks, fixtures, inst=None, setup_fn=None, teardown_fn=None):
        nonlocal passed
        if _marks_skip_reason(all_marks):
            return
        is_xfail, xf_raises, xf_strict = _marks_xfail_info(all_marks)
        ran_setup = False
        try:
            if setup_fn is not None:
                sig = inspect.signature(setup_fn)
                if len(sig.parameters) >= 1: setup_fn(fn)
                else: setup_fn()
                ran_setup = True
            _resolve_and_call(fn, combo, fixtures, inst=inst)
            if is_xfail and xf_strict:
                raise AssertionError("XPASS(strict)")
            passed += 1
        except KeyboardInterrupt:
            raise
        except _SKIP_TYPES:
            return
        except _XFAIL_TYPES:
            passed += 1
        except BaseException as exc:
            if is_xfail and (xf_raises is None or isinstance(exc, xf_raises)):
                passed += 1
            else:
                _record_fail("test", tname, exc, exc.__traceback__)
        finally:
            if ran_setup and teardown_fn is not None:
                try:
                    sig = inspect.signature(teardown_fn)
                    if len(sig.parameters) >= 1: teardown_fn(fn)
                    else: teardown_fn()
                except Exception:
                    pass

    test_items = []
    for name, obj in list(ns.items()):
        if name.startswith("test_") and (inspect.isfunction(obj) or (callable(obj) and not inspect.isclass(obj))):
            if getattr(obj, "__module__", mod_name) == mod_name or getattr(obj, "__wrapped__", None) is not None:
                test_items.append(("fn", name, obj))
        elif inspect.isclass(obj) and obj is not unittest.TestCase and getattr(obj, "__module__", None) == mod_name:
            if issubclass(obj, unittest.TestCase):
                test_items.append(("ut_cls", name, obj))
            elif name.startswith("Test"):
                mnames = []
                for mname in dir(obj):
                    if not mname.startswith("test_"): continue
                    mobj = getattr(obj, mname, None)
                    if inspect.isfunction(mobj) or inspect.ismethod(mobj):
                        mnames.append(mname)
                if mnames:
                    test_items.append(("cls", name, (obj, mnames)))

    for kind, name, item in test_items:
        if kind == "fn":
            base_marks = _get_marks(item)
            if _marks_skip_reason(base_marks): continue
            for combo, p_marks, cid in _expand_params(base_marks):
                tname = _format_case_name(name, combo, cid)
                _exec_one(tname, item, combo, base_marks + list(p_marks), mod_fixtures)
        elif kind == "ut_cls":
            cls = item
            suite = unittest.defaultTestLoader.loadTestsFromTestCase(cls)
            class _OrochiUTResult(unittest.TestResult):
                def __init__(self):
                    super().__init__()
                    self._cur_failed = False
                def startTest(self, test):
                    super().startTest(test)
                    self._cur_failed = False
                def addSuccess(self, test):
                    nonlocal passed
                    if not self._cur_failed: passed += 1
                def addExpectedFailure(self, test, err):
                    nonlocal passed
                    passed += 1
                def addUnexpectedSuccess(self, test):
                    self._cur_failed = True
                    _record_fail("test", f"{name}.{getattr(test, '_testMethodName', str(test))}", AssertionError("unexpected success"), None)
                def addFailure(self, test, err):
                    if not self._cur_failed:
                        self._cur_failed = True
                        m = getattr(test, "_testMethodName", str(test))
                        _record_fail("test", f"{name}.{m}", err[1], err[2])
                def addError(self, test, err):
                    if not self._cur_failed:
                        self._cur_failed = True
                        m = getattr(test, "_testMethodName", str(test))
                        _record_fail("test", f"{name}.{m}", err[1], err[2])
                def addSubTest(self, test, subtest, outcome):
                    if outcome is not None and not self._cur_failed:
                        self._cur_failed = True
                        m = getattr(test, "_testMethodName", str(test))
                        _record_fail("test", f"{name}.{m}", outcome[1], outcome[2])
            suite.run(_OrochiUTResult())
        elif kind == "cls":
            cls, mnames = item
            cls_marks = _get_marks(cls)
            if _marks_skip_reason(cls_marks): continue
            cls_fixtures = _collect_fixtures(ns, cls)
            setup_cls = getattr(cls, "setup_class", None)
            teardown_cls = getattr(cls, "teardown_class", None)
            ran_setup_cls = False
            try:
                if callable(setup_cls):
                    setup_cls()
                    ran_setup_cls = True
                for mname in mnames:
                    raw_fn = getattr(cls, mname)
                    m_marks = cls_marks + _get_marks(raw_fn)
                    if _marks_skip_reason(m_marks): continue
                    for combo, p_marks, cid in _expand_params(m_marks):
                        tname = _format_case_name(f"{name}.{mname}", combo, cid)
                        try:
                            inst = cls()
                        except Exception as exc:
                            _record_fail("test", tname, exc, exc.__traceback__)
                            continue
                        bound = getattr(inst, mname)
                        _exec_one(tname, bound, combo, m_marks + list(p_marks), cls_fixtures,
                                  inst=inst,
                                  setup_fn=getattr(inst, "setup_method", None),
                                  teardown_fn=getattr(inst, "teardown_method", None))
            except KeyboardInterrupt:
                raise
            except BaseException as exc:
                _record_fail("test", f"{name}.setup_class", exc, exc.__traceback__)
            finally:
                if ran_setup_cls and callable(teardown_cls):
                    try: teardown_cls()
                    except Exception: pass

    return passed, failed, first_err, bool(test_items), all_errs

mod_name = "_orochi_user_mod"
user_mod = types.ModuleType(mod_name)
user_mod.__file__ = target
user_mod.__package__ = ""
sys.modules[mod_name] = user_mod
ns = user_mod.__dict__

first_err = None
passed = 0
failed = 0

try:
    code_obj = compile(src, target, "exec")
    exec(code_obj, ns)
except KeyboardInterrupt:
    raise
except BaseException as exc:
    ln, msg = _extract_line_and_msg(exc, exc.__traceback__)
    first_err = ("runtime", ln, f"import: {msg}")
    failed = 1
    _ORIG_STDOUT.write(f"\nOROCHI_PY_FIRST_ERR:{first_err[0]}:{first_err[1]}:{first_err[2]}\n")
    _ORIG_STDOUT.write(f"OROCHI_PY_TESTS {passed} {failed}\n")
    _ORIG_STDOUT.flush()
    sys.exit(1)

passed, failed, first_err, found_tests, all_errs = _run_namespace_tests(ns, mod_name)

if not found_tests:
    if "if __name__" in src:
        prev_main = sys.modules.get("__main__")
        main_mod = types.ModuleType("__main__")
        main_mod.__file__ = target
        main_mod.__package__ = ""
        sys.modules["__main__"] = main_mod
        try:
            exec(compile(src, target, "exec"), main_mod.__dict__)
            if _last_main_stats is not None:
                passed, failed, first_err = _last_main_stats
            else:
                passed = 1
        except SystemExit as se:
            if _last_main_stats is not None:
                passed, failed, first_err = _last_main_stats
            elif se.code in (None, 0):
                passed = 1
            else:
                failed = 1
                ln, msg = _extract_line_and_msg(se, se.__traceback__)
                first_err = ("test", ln, f"__main__: {msg}")
        except KeyboardInterrupt:
            raise
        except BaseException as exc:
            failed = 1
            ln, msg = _extract_line_and_msg(exc, exc.__traceback__)
            first_err = ("test", ln, f"__main__: {msg}")
        finally:
            if prev_main is not None:
                sys.modules["__main__"] = prev_main
    else:
        passed = 1

if first_err is not None:
    _ORIG_STDOUT.write(f"\nOROCHI_PY_FIRST_ERR:{first_err[0]}:{first_err[1]}:{first_err[2]}\n")
for e_kind, e_ln, e_msg in all_errs[:10]:
    _ORIG_STDOUT.write(f"OROCHI_PY_ERR:{e_ln}:{e_msg}\n")
_ORIG_STDOUT.write(f"OROCHI_PY_TESTS {passed} {failed}\n")
_ORIG_STDOUT.flush()
sys.exit(0 if failed == 0 else 1)
)PY";

    tmp.write_file("_orochi_py_runner.py", kPyTestRunner);
    ProcResult run = run_sandbox_process({py, "_orochi_py_runner.py", fname}, tmp.path(), 6000, py_env, cancel);
    rep.raw_output += "\n" + run.output;
    rep.timed_out = run.timed_out;

    if (run.timed_out) {
        rep.tests_ok = false;
        rep.tests_failed = 1;
        rep.first_error.kind = "timeout";
        rep.first_error.file = fname;
        rep.first_error.message = "python3 test execution timed out (>6s)";
        rep.first_error.hash = fnv1a_error_hash("timeout", rep.first_error.message, 0);
        rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return rep;
    }

    auto lines = split_output_lines(run.output);
    bool saw_summary = false;
    for (const auto& l : lines) {
        const std::string err_tag = "OROCHI_PY_FIRST_ERR:";
        size_t ep = l.find(err_tag);
        if (ep != std::string::npos && rep.first_error.message.empty()) {
            size_t p1 = ep + err_tag.size();
            size_t c1 = l.find(':', p1);
            if (c1 != std::string::npos) {
                size_t c2 = l.find(':', c1 + 1);
                if (c2 != std::string::npos) {
                    rep.first_error.kind = l.substr(p1, c1 - p1);
                    rep.first_error.file = fname;
                    rep.first_error.line = parse_positive_int(l, c1 + 1);
                    rep.first_error.message = trim_ascii(l.substr(c2 + 1));
                }
            }
        }
        const std::string multi_tag = "OROCHI_PY_ERR:";
        size_t mp = l.find(multi_tag);
        if (mp != std::string::npos && rep.error_summaries.size() < 10) {
            size_t p1 = mp + multi_tag.size();
            size_t c1 = l.find(':', p1);
            if (c1 != std::string::npos) {
                int eln = parse_positive_int(l, p1);
                std::string emsg = trim_ascii(l.substr(c1 + 1));
                if (!emsg.empty()) {
                    std::string item = fname;
                    if (eln > 0) item += ":" + std::to_string(eln);
                    item += ": " + emsg;
                    rep.error_summaries.push_back(std::move(item));
                }
            }
        }
        const std::string sum_tag = "OROCHI_PY_TESTS ";
        size_t sp = l.find(sum_tag);
        if (sp != std::string::npos) {
            int p = 0, f = 0;
            if (std::sscanf(l.c_str() + sp + sum_tag.size(), "%d %d", &p, &f) == 2) {
                rep.tests_passed = p;
                rep.tests_failed = f;
                saw_summary = true;
            }
        }
    }

    if (run.exit_code == 0 && rep.tests_failed == 0) {
        rep.tests_ok = true;
    } else {
        rep.tests_ok = false;
        if (!saw_summary && rep.tests_failed == 0) rep.tests_failed = 1;
        if (rep.first_error.message.empty()) {
            rep.first_error.kind = "test";
            rep.first_error.file = fname;
            rep.first_error.message = normalize_error_msg(run.output.substr(0, 240), tmp.path());
            if (rep.first_error.message.empty()) {
                rep.first_error.message = "python3 test exited with code " + std::to_string(run.exit_code);
            }
        }
        rep.first_error.hash = fnv1a_error_hash(
            rep.first_error.kind, rep.first_error.message, rep.first_error.line);
    }

    rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

inline CompileReport verify_cpp(
    const std::vector<CodeBlock>& blocks,
    size_t primary_idx,
    bool is_c,
    const std::atomic<bool>* cancel) {
    CompileReport rep;
    if (primary_idx >= blocks.size()) return rep;
    std::string compiler = is_c ? find_tool("clang") : find_tool("clang++");
    if (compiler.empty()) compiler = is_c ? find_tool("gcc") : find_tool("g++");
    if (compiler.empty()) return rep;

    SandboxTempDir tmp;
    if (!tmp.valid()) return rep;

    auto t0 = std::chrono::steady_clock::now();
    rep.ran = true;
    rep.engine = path_basename(compiler);

    std::string default_name = is_c ? "main.c" : "main.cpp";
    std::string default_ext = is_c ? "c" : "cpp";
    SandboxWorkspace ws = resolve_workspace_files(blocks, primary_idx, is_c ? "c" : "cpp", default_name, default_ext);
    std::string fname = ws.primary_path;
    std::string ext = path_extension(fname);
    if (is_c && ext != "c") {
        fname = "main.c";
        if (!ws.files.empty()) ws.files[0].rel_path = fname;
    }
    if (!is_c && ext != "cpp" && ext != "cc" && ext != "cxx") {
        fname = "main.cpp";
        if (!ws.files.empty()) ws.files[0].rel_path = fname;
    }
    ws.write_all(tmp, blocks);

    std::vector<std::string> compile_units;
    bool has_main = false;
    for (const auto& wf : ws.files) {
        std::string wext = path_extension(wf.rel_path);
        const std::string& wcode = blocks[wf.block_idx].code;
        if (wcode.find("main(") != std::string::npos || wcode.find("main (") != std::string::npos) {
            has_main = true;
        }
        bool is_src = is_c ? (wext == "c") : (wext == "cpp" || wext == "cc" || wext == "cxx" || wext == "c");
        if (is_src) compile_units.push_back(wf.rel_path);
    }
    if (compile_units.empty()) compile_units.push_back(fname);

    const bool is_clang = (rep.engine.find("clang") != std::string::npos);
    std::vector<std::string> cmd = {
        compiler,
        is_c ? "-std=c11" : "-std=c++17",
        "-Wall",
        is_clang ? "-fno-color-diagnostics" : "-fdiagnostics-color=never"
    };
    if (has_main) {
        cmd.push_back("-pthread");
        for (const auto& cu : compile_units) cmd.push_back(cu);
        cmd.push_back("-o");
        cmd.push_back("orochi_bin");
    } else {
        cmd.push_back("-fsyntax-only");
        for (const auto& cu : compile_units) cmd.push_back(cu);
    }

    ProcResult comp = run_sandbox_process(cmd, tmp.path(), 6000, {}, cancel);
    rep.raw_output = comp.output;
    rep.timed_out = comp.timed_out;

    if (comp.timed_out || comp.exit_code != 0) {
        if (comp.timed_out) {
            rep.first_error.kind = "timeout";
            rep.first_error.file = fname;
            rep.first_error.message = rep.engine + " compilation timed out (>6s)";
        } else {
            bool parsed = false;
            for (const auto& wf : ws.files) {
                if (parse_file_line_col_error(comp.output, wf.rel_path, tmp.path(), rep.first_error, "compile")) {
                    rep.first_error.file = wf.rel_path;
                    parsed = true;
                    break;
                }
            }
            if (!parsed) {
                rep.first_error.kind = "compile";
                rep.first_error.file = fname;
                rep.first_error.message = normalize_error_msg(comp.output.substr(0, 240), tmp.path());
            }
        }
        rep.first_error.hash = fnv1a_error_hash(
            rep.first_error.kind, rep.first_error.message, rep.first_error.line);
        rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return rep;
    }

    rep.compiled_ok = true;
    if (has_main) {
        ProcResult run = run_sandbox_process({"./orochi_bin"}, tmp.path(), 6000, {}, cancel);
        rep.raw_output += "\n" + run.output;
        rep.timed_out = run.timed_out;
        if (!run.timed_out && run.exit_code == 0) {
            rep.tests_ok = true;
            rep.tests_passed = 1;
        } else {
            rep.tests_ok = false;
            rep.tests_failed = 1;
            rep.first_error.kind = run.timed_out ? "timeout" : "runtime";
            rep.first_error.file = fname;
            std::string clean = strip_temp_paths(run.output, tmp.path());
            for (const auto& wf : ws.files) {
                std::string wb = path_basename(wf.rel_path);
                size_t fidx = clean.find(wb + ":");
                if (fidx != std::string::npos) {
                    rep.first_error.file = wf.rel_path;
                    rep.first_error.line = parse_positive_int(clean, fidx + wb.size() + 1);
                    break;
                }
            }
            if (rep.first_error.line == 0) {
                size_t lidx = clean.find(", line ");
                if (lidx != std::string::npos) {
                    rep.first_error.line = parse_positive_int(clean, lidx + 7);
                }
            }
            rep.first_error.message = run.timed_out
                ? "C/C++ binary execution timed out (>6s)"
                : normalize_error_msg(clean.substr(0, 240), tmp.path());
            if (rep.first_error.message.empty()) {
                rep.first_error.message = "binary exited with code " + std::to_string(run.exit_code);
            }
            rep.first_error.hash = fnv1a_error_hash(
                rep.first_error.kind, rep.first_error.message, rep.first_error.line);
        }
    } else {
        rep.tests_ok = true;
    }

    rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

inline const char* js_jest_runner_source() {
    static const char* kJsJestRunner = R"JS(
const fs = require('fs');
const path = require('path');
const Module = require('module');

const sandboxRoot = fs.realpathSync(process.cwd());
const targets = process.argv.slice(2).map(p => path.resolve(p));
const primaryRel = targets.length > 0
  ? path.relative(sandboxRoot, fs.realpathSync(targets[0])).split(path.sep).join('/')
  : 'index.js';

const ASYM = Symbol('orochi.asym');
const allMocks = [];
const allSpies = [];

function fmt(v) {
  if (v && v[ASYM]) return v.desc;
  if (v instanceof RegExp) return String(v);
  if (v instanceof Error) return `${v.name}(${JSON.stringify(v.message)}${v.code !== undefined ? ', code=' + JSON.stringify(v.code) : ''})`;
  if (typeof v === 'function') return `[Function ${v.name || 'anonymous'}]`;
  if (v === undefined) return 'undefined';
  try { return JSON.stringify(v); } catch (_) { return String(v); }
}

function deepEq(a, b, strict = false, seen = new Map()) {
  if (b && b[ASYM]) return b.match(a);
  if (a && a[ASYM]) return a.match(b);
  if (Object.is(a, b)) return true;
  if (a == null || b == null || typeof a !== 'object' || typeof b !== 'object') return false;
  if (seen.get(a) === b) return true;
  seen.set(a, b);

  if (a instanceof Date || b instanceof Date) {
    return (a instanceof Date) && (b instanceof Date) && Object.is(a.getTime(), b.getTime());
  }
  if (a instanceof RegExp || b instanceof RegExp) {
    return (a instanceof RegExp) && (b instanceof RegExp) && a.source === b.source && a.flags === b.flags;
  }
  if (a instanceof Error || b instanceof Error) {
    if (!(a instanceof Error) || !(b instanceof Error)) return false;
    if (strict && Object.getPrototypeOf(a) !== Object.getPrototypeOf(b)) return false;
    return a.name === b.name && a.message === b.message && deepEq(a.code, b.code, strict, seen);
  }
  if (a instanceof Map || b instanceof Map) {
    if (!(a instanceof Map) || !(b instanceof Map) || a.size !== b.size) return false;
    for (const [k, v] of a.entries()) {
      if (!b.has(k) || !deepEq(v, b.get(k), strict, seen)) return false;
    }
    return true;
  }
  if (a instanceof Set || b instanceof Set) {
    if (!(a instanceof Set) || !(b instanceof Set) || a.size !== b.size) return false;
    for (const v of a.values()) {
      let found = b.has(v);
      if (!found) {
        for (const bv of b.values()) {
          if (deepEq(v, bv, strict, seen)) { found = true; break; }
        }
      }
      if (!found) return false;
    }
    return true;
  }
  if (ArrayBuffer.isView(a) || ArrayBuffer.isView(b)) {
    if (!ArrayBuffer.isView(a) || !ArrayBuffer.isView(b)) return false;
    if (a.constructor !== b.constructor || a.byteLength !== b.byteLength) return false;
    const ua = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
    const ub = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
    for (let i = 0; i < ua.length; i++) if (ua[i] !== ub[i]) return false;
    return true;
  }
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a)) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (strict && ((i in a) !== (i in b))) return false;
      if (!deepEq(a[i], b[i], strict, seen)) return false;
    }
    return true;
  }
  if (strict && Object.getPrototypeOf(a) !== Object.getPrototypeOf(b)) return false;
  const ka = strict ? Object.keys(a) : Object.keys(a).filter(k => a[k] !== undefined);
  const kb = strict ? Object.keys(b) : Object.keys(b).filter(k => b[k] !== undefined);
  if (ka.length !== kb.length) return false;
  return ka.every(k => Object.prototype.hasOwnProperty.call(b, k) && deepEq(a[k], b[k], strict, seen));
}

function matchesObject(val, subset) {
  if (subset && subset[ASYM]) return subset.match(val);
  if (subset == null || typeof subset !== 'object') return deepEq(val, subset, false);
  if (val == null || typeof val !== 'object') return false;
  if (Array.isArray(subset)) {
    return Array.isArray(val) && val.length === subset.length &&
           subset.every((s, i) => matchesObject(val[i], s));
  }
  for (const k of Object.keys(subset)) {
    if (!(k in val)) return false;
    if (!matchesObject(val[k], subset[k])) return false;
  }
  return true;
}

function resolvePropertyPath(obj, keyPath) {
  if (obj == null || (typeof obj !== 'object' && typeof obj !== 'function')) {
    return { found: false, value: undefined };
  }
  if (typeof keyPath === 'string' && Object.prototype.hasOwnProperty.call(obj, keyPath)) {
    return { found: true, value: obj[keyPath] };
  }
  const parts = Array.isArray(keyPath)
    ? keyPath
    : String(keyPath).replace(/\[([^\]]+)\]/g, '.$1').split('.').filter(p => p.length > 0);
  if (parts.length === 0) return { found: false, value: undefined };
  let cur = obj;
  for (const rawKey of parts) {
    const key = String(rawKey).replace(/^['"]|['"]$/g, '');
    if (cur == null || (typeof cur !== 'object' && typeof cur !== 'function') || !(key in cur)) {
      return { found: false, value: undefined };
    }
    cur = cur[key];
  }
  return { found: true, value: cur };
}

function makeMatchers(val, inv) {
  const chk = (cond, msg) => {
    if (inv ? cond : !cond) throw new Error(inv ? ('Not ' + msg) : msg);
  };
  const doThrow = (pat) => {
    if (typeof val !== 'function') {
      throw new Error(`Expected a function for toThrow, got ${typeof val}`);
    }
    let threw = false, err = null;
    try { val(); } catch (e) { threw = true; err = e; }
    let ok = threw;
    const msg = (err && typeof err === 'object' && 'message' in err) ? String(err.message) : String(err);
    if (ok && pat !== undefined) {
      if (pat && pat[ASYM]) {
        ok = pat.match(err);
      } else if (pat instanceof RegExp) {
        ok = pat.test(msg);
      } else if (typeof pat === 'function') {
        ok = pat.prototype ? (err instanceof pat) : Boolean(pat(err));
      } else if (pat instanceof Error) {
        ok = (err instanceof pat.constructor) &&
             (pat.message === '' || msg.includes(pat.message)) &&
             (pat.code === undefined || (err && err.code === pat.code));
      } else if (pat && typeof pat === 'object') {
        ok = matchesObject(err, pat);
      } else {
        ok = msg.includes(String(pat));
      }
    }
    const patDesc = pat === undefined ? '' : (' ' + (typeof pat === 'function' ? (pat.name || 'Error') : fmt(pat)));
    const actualDesc = !threw
      ? 'did not throw'
      : `threw ${err && err.constructor ? err.constructor.name : typeof err}(${fmt(msg)}${err && err.code !== undefined ? ', code=' + fmt(err.code) : ''})`;
    chk(ok, `Expected function to throw${patDesc}, but ${actualDesc}`);
  };

  const api = {
    toBe: (exp) => chk(Object.is(val, exp), `Expected ${fmt(val)} to be ${fmt(exp)}`),
    toEqual: (exp) => chk(deepEq(val, exp, false), `Expected ${fmt(val)} to equal ${fmt(exp)}`),
    toStrictEqual: (exp) => chk(deepEq(val, exp, true), `Expected ${fmt(val)} to strictly equal ${fmt(exp)}`),
    toBeTruthy: () => chk(Boolean(val), `Expected ${fmt(val)} to be truthy`),
    toBeFalsy: () => chk(!val, `Expected ${fmt(val)} to be falsy`),
    toBeNull: () => chk(val === null, `Expected ${fmt(val)} to be null`),
    toBeUndefined: () => chk(val === undefined, `Expected ${fmt(val)} to be undefined`),
    toBeDefined: () => chk(val !== undefined, `Expected value to be defined`),
    toBeNaN: () => chk(Number.isNaN(val), `Expected ${fmt(val)} to be NaN`),
    toBeInstanceOf: (Cls) => chk(typeof Cls === 'function' && val instanceof Cls, `Expected ${fmt(val)} to be instance of ${Cls && Cls.name ? Cls.name : String(Cls)}`),
    toBeGreaterThan: (n) => chk(val > n, `Expected ${fmt(val)} > ${fmt(n)}`),
    toBeGreaterThanOrEqual: (n) => chk(val >= n, `Expected ${fmt(val)} >= ${fmt(n)}`),
    toBeLessThan: (n) => chk(val < n, `Expected ${fmt(val)} < ${fmt(n)}`),
    toBeLessThanOrEqual: (n) => chk(val <= n, `Expected ${fmt(val)} <= ${fmt(n)}`),
    toBeCloseTo: (n, d = 2) => chk(typeof val === 'number' && Math.abs(val - n) < Math.pow(10, -d) / 2, `Expected ${fmt(val)} close to ${fmt(n)}`),
    toHaveLength: (n) => chk(val != null && val.length === n, `Expected length ${n}, got ${val && val.length}`),
    toContain: (item) => {
      let ok = false;
      if (typeof val === 'string') ok = val.includes(String(item));
      else if (Array.isArray(val)) ok = val.includes(item);
      else if (val instanceof Set) ok = val.has(item);
      else if (val != null && typeof val[Symbol.iterator] === 'function') ok = Array.from(val).includes(item);
      chk(ok, `Expected ${fmt(val)} to contain ${fmt(item)}`);
    },
    toContainEqual: (item) => {
      const arr = Array.isArray(val) ? val : (val != null && typeof val[Symbol.iterator] === 'function' ? Array.from(val) : []);
      chk(arr.some(v => deepEq(v, item, false)), `Expected ${fmt(val)} to contain equal ${fmt(item)}`);
    },
    toHaveProperty: function(keyPath, expectedVal) {
      const hasExp = arguments.length >= 2;
      const res = resolvePropertyPath(val, keyPath);
      const ok = res.found && (!hasExp || deepEq(res.value, expectedVal, false));
      chk(ok, hasExp
        ? `Expected ${fmt(val)} to have property ${fmt(keyPath)} = ${fmt(expectedVal)}, got ${res.found ? fmt(res.value) : '<missing>'}`
        : `Expected ${fmt(val)} to have property ${fmt(keyPath)}`);
    },
    toMatch: (re) => chk(re instanceof RegExp ? re.test(String(val)) : String(val).includes(String(re)), `Expected ${fmt(val)} to match ${re}`),
    toMatchObject: (subset) => chk(matchesObject(val, subset), `Expected ${fmt(val)} to match object ${fmt(subset)}`),
    toThrow: doThrow,
    toThrowError: doThrow,
    toHaveBeenCalled: () => chk(Boolean(val && val.mock && val.mock.calls.length > 0), 'Expected mock to have been called'),
    toHaveBeenCalledTimes: (n) => chk(Boolean(val && val.mock && val.mock.calls.length === n), `Expected mock called ${n} times, got ${val && val.mock ? val.mock.calls.length : 0}`),
    toHaveBeenCalledWith: (...args) => chk(Boolean(val && val.mock && val.mock.calls.some(c => deepEq(c, args, false))), `Expected mock called with ${fmt(args)}`),
    toHaveBeenLastCalledWith: (...args) => {
      const calls = val && val.mock ? val.mock.calls : [];
      chk(calls.length > 0 && deepEq(calls[calls.length - 1], args, false), `Expected mock last called with ${fmt(args)}`);
    },
    toHaveBeenNthCalledWith: (nth, ...args) => {
      const calls = val && val.mock ? val.mock.calls : [];
      chk(nth >= 1 && nth <= calls.length && deepEq(calls[nth - 1], args, false), `Expected mock call #${nth} with ${fmt(args)}`);
    },
    toHaveReturned: () => chk(Boolean(val && val.mock && val.mock.results.some(r => r.type === 'return')), 'Expected mock to have returned'),
    toHaveReturnedWith: (v) => chk(Boolean(val && val.mock && val.mock.results.some(r => r.type === 'return' && deepEq(r.value, v, false))), `Expected mock to have returned ${fmt(v)}`),
  };

  if (!inv) {
    api.not = makeMatchers(val, true);
    const makeAsyncProxy = (isReject, isNot) => new Proxy({}, {
      get: (_, k) => {
        if (k === 'not' && !isNot) return makeAsyncProxy(isReject, true);
        return async (...a) => {
          if (!isReject) {
            const resolved = await val;
            const m = makeMatchers(resolved, isNot);
            return m[k](...a);
          }
          let err, rejected = false;
          try { await val; } catch (e) { rejected = true; err = e; }
          if (!rejected) {
            if (isNot && (k === 'toThrow' || k === 'toThrowError')) return;
            throw new Error('Expected promise to reject');
          }
          if (k === 'toThrow' || k === 'toThrowError') {
            return makeMatchers(() => { throw err; }, isNot)[k](...a);
          }
          return makeMatchers(err, isNot)[k](...a);
        };
      }
    });
    api.resolves = makeAsyncProxy(false, false);
    api.rejects = makeAsyncProxy(true, false);
  }
  return api;
}

const expectFn = (val) => makeMatchers(val, false);
expectFn.any = (Cls) => ({
  [ASYM]: true,
  desc: `Any<${Cls && Cls.name ? Cls.name : String(Cls)}>`,
  match: (v) => {
    if (Cls === String) return typeof v === 'string' || v instanceof String;
    if (Cls === Number) return typeof v === 'number' || v instanceof Number;
    if (Cls === Boolean) return typeof v === 'boolean' || v instanceof Boolean;
    if (Cls === Function) return typeof v === 'function';
    if (Cls === Object) return typeof v === 'object' && v !== null;
    if (Cls === Array) return Array.isArray(v);
    if (Cls === Symbol) return typeof v === 'symbol';
    if (Cls === BigInt) return typeof v === 'bigint';
    return v instanceof Cls;
  },
});
expectFn.anything = () => ({ [ASYM]: true, desc: 'Anything', match: (v) => v !== null && v !== undefined });
expectFn.objectContaining = (obj) => ({ [ASYM]: true, desc: `ObjectContaining(${fmt(obj)})`, match: (v) => matchesObject(v, obj) });
expectFn.arrayContaining = (arr) => ({ [ASYM]: true, desc: `ArrayContaining(${fmt(arr)})`, match: (v) => Array.isArray(v) && arr.every(e => v.some(x => deepEq(x, e, false))) });
expectFn.stringContaining = (s) => ({ [ASYM]: true, desc: `StringContaining(${fmt(s)})`, match: (v) => typeof v === 'string' && v.includes(String(s)) });
expectFn.stringMatching = (re) => ({ [ASYM]: true, desc: `StringMatching(${re})`, match: (v) => typeof v === 'string' && (re instanceof RegExp ? re.test(v) : v.includes(String(re))) });
expectFn.closeTo = (n, d = 2) => ({ [ASYM]: true, desc: `CloseTo(${n})`, match: (v) => typeof v === 'number' && Math.abs(v - n) < Math.pow(10, -d) / 2 });
expectFn.assertions = () => {};
expectFn.hasAssertions = () => {};
global.expect = expectFn;

function createMockFn(impl) {
  let curImpl = impl;
  const onceQueue = [];
  const mock = { calls: [], results: [], instances: [] };
  const f = function(...args) {
    mock.calls.push(args);
    mock.instances.push(this);
    const fn = onceQueue.length > 0 ? onceQueue.shift() : curImpl;
    try {
      const v = fn ? fn.apply(this, args) : undefined;
      mock.results.push({ type: 'return', value: v });
      return v;
    } catch (e) {
      mock.results.push({ type: 'throw', value: e });
      throw e;
    }
  };
  f.mock = mock;
  f.mockImplementation = (fn) => { curImpl = fn; return f; };
  f.mockImplementationOnce = (fn) => { onceQueue.push(fn); return f; };
  f.mockReturnValue = (v) => { curImpl = () => v; return f; };
  f.mockReturnValueOnce = (v) => { onceQueue.push(() => v); return f; };
  f.mockResolvedValue = (v) => { curImpl = () => Promise.resolve(v); return f; };
  f.mockResolvedValueOnce = (v) => { onceQueue.push(() => Promise.resolve(v)); return f; };
  f.mockRejectedValue = (e) => { curImpl = () => Promise.reject(e); return f; };
  f.mockRejectedValueOnce = (e) => { onceQueue.push(() => Promise.reject(e)); return f; };
  f.mockClear = () => { mock.calls.length = 0; mock.results.length = 0; mock.instances.length = 0; return f; };
  f.mockReset = () => { f.mockClear(); curImpl = undefined; onceQueue.length = 0; return f; };
  f.mockRestore = () => { f.mockReset(); return f; };
  allMocks.push(f);
  return f;
}

global.jest = {
  fn: createMockFn,
  spyOn: (obj, prop) => {
    const orig = obj[prop];
    const spy = createMockFn(typeof orig === 'function' ? function(...a) { return orig.apply(this, a); } : undefined);
    spy.mockRestore = () => { obj[prop] = orig; };
    obj[prop] = spy;
    allSpies.push(spy);
    return spy;
  },
  clearAllMocks: () => { for (const m of allMocks) m.mockClear(); },
  resetAllMocks: () => { for (const m of allMocks) m.mockReset(); },
  restoreAllMocks: () => { for (const s of allSpies) s.mockRestore(); allSpies.length = 0; },
};

const rootSuite = { name: '', beforeEach: [], afterEach: [], beforeAll: [], afterAll: [], tests: [], children: [], only: false, skip: false };
let curSuite = rootSuite;
let anyOnly = false;

function createSuite(name, fn, opts = {}) {
  const s = {
    name: String(name),
    beforeEach: [], afterEach: [], beforeAll: [], afterAll: [],
    tests: [], children: [],
    only: !!opts.only, skip: !!opts.skip,
  };
  if (s.only) anyOnly = true;
  curSuite.children.push(s);
  const prev = curSuite;
  curSuite = s;
  try { fn(); } finally { curSuite = prev; }
}

function makeEach(regFn) {
  return (table) => (title, fn) => {
    for (const row of table) {
      const args = Array.isArray(row) ? row : [row];
      let idx = 0;
      const name = String(title).replace(/%[sdifjoOp%]/g, (m) => {
        if (m === '%%') return '%';
        const v = args[idx++];
        if (m === '%j' || m === '%o' || m === '%O') return fmt(v);
        return String(v);
      });
      regFn(name, () => fn(...args));
    }
  };
}

global.describe = (name, fn) => createSuite(name, fn);
global.describe.only = (name, fn) => createSuite(name, fn, { only: true });
global.describe.skip = (name, fn) => createSuite(name, fn, { skip: true });
global.describe.each = makeEach((name, fn) => createSuite(name, fn));
global.fdescribe = global.describe.only;
global.xdescribe = global.describe.skip;

global.beforeEach = (fn) => { curSuite.beforeEach.push(fn); };
global.afterEach = (fn) => { curSuite.afterEach.push(fn); };
global.beforeAll = (fn) => { curSuite.beforeAll.push(fn); };
global.afterAll = (fn) => { curSuite.afterAll.push(fn); };

function registerTest(name, fn, opts = {}) {
  if (opts.only) anyOnly = true;
  curSuite.tests.push({ name: String(name), fn, only: !!opts.only, skip: !!opts.skip });
}
global.test = (name, fn) => registerTest(name, fn);
global.test.only = (name, fn) => registerTest(name, fn, { only: true });
global.test.skip = (name, fn) => registerTest(name, fn, { skip: true });
global.test.todo = () => {};
global.test.each = makeEach((name, fn) => registerTest(name, fn));
global.it = global.test;
global.fit = global.test.only;
global.xit = global.test.skip;
global.fail = (msg) => { throw new Error(msg ? String(msg) : 'Failed'); };

// Support `require('@jest/globals')` seamlessly without npm install
const origLoad = Module._load;
Module._load = function(request, parent, isMain) {
  if (request === '@jest/globals') {
    return {
      describe: global.describe,
      fdescribe: global.fdescribe,
      xdescribe: global.xdescribe,
      test: global.test,
      it: global.it,
      fit: global.fit,
      xit: global.xit,
      expect: global.expect,
      beforeEach: global.beforeEach,
      afterEach: global.afterEach,
      beforeAll: global.beforeAll,
      afterAll: global.afterAll,
      jest: global.jest,
    };
  }
  return origLoad.apply(this, arguments);
};

function extractErrLocation(err) {
  const st = (err && err.stack) ? String(err.stack) : '';
  const runnerName = '_orochi_js_runner.js';
  for (const rawLine of st.split('\n')) {
    if (rawLine.includes(runnerName) || rawLine.includes('node:internal')) continue;
    const m = rawLine.match(/(?:\(|at\s+)([^\s()]+):(\d+):(\d+)\)?/);
    if (!m) continue;
    let fpath = m[1];
    const lineNo = parseInt(m[2], 10);
    try { fpath = fs.realpathSync(fpath); } catch (_) {}
    if (fpath === sandboxRoot || fpath.startsWith(sandboxRoot + path.sep)) {
      const rel = path.relative(sandboxRoot, fpath).split(path.sep).join('/');
      if (rel && rel !== runnerName) {
        return { file: rel, line: lineNo };
      }
    }
  }
  return { file: primaryRel, line: 0 };
}

function runCallable(fn) {
  if (typeof fn !== 'function') return Promise.resolve();
  if (fn.length >= 1) {
    return new Promise((resolve, reject) => {
      let settled = false;
      const done = (err) => {
        if (settled) return;
        settled = true;
        if (err) reject(err);
        else resolve();
      };
      done.fail = (err) => done(err instanceof Error ? err : new Error(String(err || 'Failed')));
      try {
        const ret = fn(done);
        if (ret && typeof ret.then === 'function') ret.then(() => done(), done);
      } catch (e) {
        done(e);
      }
    });
  }
  return Promise.resolve().then(() => fn());
}

function hasActiveTests(suite, ancestorOnly) {
  if (suite.skip) return false;
  const inOnly = ancestorOnly || suite.only;
  for (const t of suite.tests) {
    if (!t.skip && (!anyOnly || inOnly || t.only)) return true;
  }
  for (const c of suite.children) {
    if (hasActiveTests(c, inOnly)) return true;
  }
  return false;
}

function recordErr(state, kind, prefixName, err) {
  const loc = extractErrLocation(err);
  const rawMsg = (err && err.message) ? String(err.message) : String(err);
  const cleanMsg = rawMsg.replace(/\s+/g, ' ').trim();
  const entry = {
    kind,
    file: loc.file || primaryRel,
    line: loc.line || 0,
    msg: prefixName ? `${prefixName}: ${cleanMsg}` : cleanMsg,
  };
  if (!state.firstErr) {
    state.firstErr = entry;
  }
  if (state.errors.length < 10) {
    const key = `${entry.file}:${entry.line}:${entry.msg}`;
    if (!state.seenErrKeys.has(key)) {
      state.seenErrKeys.add(key);
      state.errors.push(entry);
    }
  }
}

async function runSuite(suite, prefix, ancBefore, ancAfter, ancestorOnly, state) {
  if (!hasActiveTests(suite, ancestorOnly)) return;
  const inOnly = ancestorOnly || suite.only;
  const fullPrefix = suite.name ? (prefix ? `${prefix} > ${suite.name}` : suite.name) : prefix;
  let beforeAllFailed = false;
  for (const h of suite.beforeAll) {
    try {
      await runCallable(h);
    } catch (err) {
      beforeAllFailed = true;
      state.failed++;
      recordErr(state, 'test', fullPrefix ? `${fullPrefix} > beforeAll` : 'beforeAll', err);
      break;
    }
  }
  if (!beforeAllFailed) {
    const bHooks = [...ancBefore, ...suite.beforeEach];
    const aHooks = [...suite.afterEach, ...ancAfter];
    for (const t of suite.tests) {
      if (t.skip) continue;
      if (anyOnly && !inOnly && !t.only) continue;
      const tname = fullPrefix ? `${fullPrefix} > ${t.name}` : t.name;
      let errCaught = null;
      let ranBody = false;
      try {
        for (const h of bHooks) await runCallable(h);
        ranBody = true;
        await runCallable(t.fn);
      } catch (err) {
        errCaught = err;
      } finally {
        if (ranBody) {
          for (const h of aHooks) {
            try { await runCallable(h); } catch (ae) { if (!errCaught) errCaught = ae; }
          }
        }
      }
      if (errCaught) {
        state.failed++;
        recordErr(state, 'test', tname, errCaught);
      } else {
        state.passed++;
      }
    }
    for (const c of suite.children) {
      await runSuite(c, fullPrefix, bHooks, aHooks, inOnly, state);
    }
  }
  for (const h of suite.afterAll) {
    try {
      await runCallable(h);
    } catch (err) {
      state.failed++;
      recordErr(state, 'test', fullPrefix ? `${fullPrefix} > afterAll` : 'afterAll', err);
    }
  }
}

(async () => {
  const state = { passed: 0, failed: 0, firstErr: null, errors: [], seenErrKeys: new Set() };
  try {
    for (const t of targets) {
      require(t);
    }
  } catch (err) {
    state.failed = 1;
    recordErr(state, 'runtime', '', err);
    console.log(`OROCHI_JS_FIRST_ERR:${state.firstErr.kind}:${state.firstErr.file}:${state.firstErr.line}:${state.firstErr.msg}`);
    for (const e of state.errors) {
      console.log(`OROCHI_JS_ERR:${e.file}:${e.line}:${e.msg}`);
    }
    console.log(`OROCHI_JS_TESTS ${state.passed} ${state.failed}`);
    process.exit(1);
  }
  await runSuite(rootSuite, '', [], [], false, state);
  if (state.firstErr) {
    console.log(`OROCHI_JS_FIRST_ERR:${state.firstErr.kind}:${state.firstErr.file}:${state.firstErr.line}:${state.firstErr.msg}`);
  }
  for (const e of state.errors) {
    console.log(`OROCHI_JS_ERR:${e.file}:${e.line}:${e.msg}`);
  }
  console.log(`OROCHI_JS_TESTS ${state.passed} ${state.failed}`);
  process.exit(state.failed === 0 ? 0 : 1);
})();
)JS";
    return kJsJestRunner;
}

inline void parse_js_runner_output(
    const ProcResult& run,
    const std::string& default_file,
    const std::string& temp_dir,
    CompileReport& rep) {
    auto lines = split_output_lines(run.output);
    bool saw_sum = false;
    for (const auto& l : lines) {
        const std::string etag = "OROCHI_JS_FIRST_ERR:";
        size_t ep = l.find(etag);
        if (ep != std::string::npos && rep.first_error.message.empty()) {
            size_t p1 = ep + etag.size();
            size_t c1 = l.find(':', p1);
            if (c1 != std::string::npos) {
                size_t c2 = l.find(':', c1 + 1);
                if (c2 != std::string::npos) {
                    size_t c3 = l.find(':', c2 + 1);
                    rep.first_error.kind = l.substr(p1, c1 - p1);
                    // Support 4-field `<kind>:<file>:<line>:<msg>` and legacy 3-field `<kind>:<line>:<msg>`
                    if (c3 != std::string::npos) {
                        std::string ftok = l.substr(c1 + 1, c2 - (c1 + 1));
                        rep.first_error.file = ftok.empty() ? default_file : ftok;
                        rep.first_error.line = parse_positive_int(l, c2 + 1);
                        rep.first_error.message = trim_ascii(l.substr(c3 + 1));
                    } else {
                        rep.first_error.file = default_file;
                        rep.first_error.line = parse_positive_int(l, c1 + 1);
                        rep.first_error.message = trim_ascii(l.substr(c2 + 1));
                    }
                }
            }
        }
        const std::string mtag = "OROCHI_JS_ERR:";
        size_t mp = l.find(mtag);
        if (mp != std::string::npos && rep.error_summaries.size() < 10) {
            size_t p1 = mp + mtag.size();
            size_t c1 = l.find(':', p1);
            if (c1 != std::string::npos) {
                size_t c2 = l.find(':', c1 + 1);
                if (c2 != std::string::npos) {
                    std::string ef = l.substr(p1, c1 - p1);
                    int eln = parse_positive_int(l, c1 + 1);
                    std::string emsg = trim_ascii(l.substr(c2 + 1));
                    if (!emsg.empty()) {
                        std::string item = ef.empty() ? default_file : ef;
                        if (eln > 0) item += ":" + std::to_string(eln);
                        item += ": " + emsg;
                        rep.error_summaries.push_back(std::move(item));
                    }
                }
            }
        }
        const std::string stag = "OROCHI_JS_TESTS ";
        size_t sp = l.find(stag);
        if (sp != std::string::npos) {
            int p = 0, f = 0;
            if (std::sscanf(l.c_str() + sp + stag.size(), "%d %d", &p, &f) == 2) {
                rep.tests_passed = p;
                rep.tests_failed = f;
                saw_sum = true;
            }
        }
    }
    if (run.exit_code == 0 && rep.tests_failed == 0) {
        rep.tests_ok = true;
    } else {
        rep.tests_ok = false;
        if (!saw_sum && rep.tests_failed == 0) rep.tests_failed = 1;
        if (rep.first_error.message.empty()) {
            rep.first_error.kind = "test";
            rep.first_error.file = default_file;
            rep.first_error.message = normalize_error_msg(run.output.substr(0, 240), temp_dir);
            if (rep.first_error.message.empty()) {
                rep.first_error.message = "node jest runner exited with code " + std::to_string(run.exit_code);
            }
        }
        rep.first_error.hash = fnv1a_error_hash(
            rep.first_error.kind, rep.first_error.message, rep.first_error.line);
    }
}

inline CompileReport verify_ts_js(
    const std::vector<CodeBlock>& blocks,
    size_t primary_idx,
    bool is_ts,
    const std::atomic<bool>* cancel) {
    CompileReport rep;
    if (primary_idx >= blocks.size()) return rep;
    const CodeBlock& block = blocks[primary_idx];
    std::string tool = is_ts ? find_tool("tsc") : find_tool("node");
    if (tool.empty()) return rep;

    SandboxTempDir tmp;
    if (!tmp.valid()) return rep;

    auto t0 = std::chrono::steady_clock::now();
    rep.ran = true;
    rep.engine = is_ts ? "tsc" : "node";

    std::string default_ext = is_ts ? (to_lower_ascii(block.lang) == "tsx" ? "tsx" : "ts")
                                    : (to_lower_ascii(block.lang) == "jsx" ? "jsx" : "js");
    SandboxWorkspace ws = resolve_workspace_files(
        blocks, primary_idx, is_ts ? "ts" : "js", "index." + default_ext, default_ext);
    std::string fname = ws.primary_path;
    ws.write_all(tmp, blocks);

    if (is_ts) {
        std::string node_tool = find_tool("node");
        std::vector<std::string> ts_files;
        std::vector<std::string> jest_ts_files;
        bool has_assert_run = false;
        for (const auto& wf : ws.files) {
            std::string wext = path_extension(wf.rel_path);
            if (wext == "ts" || wext == "tsx") {
                ts_files.push_back(wf.rel_path);
                const std::string& wc = blocks[wf.block_idx].code;
                if (wext == "ts" && is_jest_like_code(wc)) {
                    jest_ts_files.push_back(wf.rel_path);
                }
                if (wext == "ts" &&
                    (wc.find("assert") != std::string::npos ||
                     wc.find("console.assert") != std::string::npos ||
                     wc.find("runTests") != std::string::npos)) {
                    has_assert_run = true;
                }
            }
        }
        if (ts_files.empty()) ts_files.push_back(fname);

        bool is_jest_run = (!node_tool.empty() && !jest_ts_files.empty());
        bool has_run = is_jest_run || (!node_tool.empty() && default_ext == "ts" && has_assert_run);
        if (is_jest_run) {
            static const char* kJestAmbientDts =
                "declare const describe: any; declare const fdescribe: any; declare const xdescribe: any;\n"
                "declare const test: any; declare const it: any; declare const fit: any; declare const xit: any;\n"
                "declare const expect: any; declare const jest: any; declare const fail: any;\n"
                "declare const beforeEach: any; declare const afterEach: any;\n"
                "declare const beforeAll: any; declare const afterAll: any;\n";
            tmp.write_file("_orochi_jest_ambient.d.ts", kJestAmbientDts);
            ts_files.push_back("_orochi_jest_ambient.d.ts");
        }

        std::vector<std::string> cmd;
        if (has_run) {
            cmd = {tool, "--strict", "--target", "ES2022", "--module", "commonjs",
                   "--outDir", "out", "--pretty", "false"};
        } else {
            cmd = {tool, "--noEmit", "--strict", "--pretty", "false"};
        }
        for (const auto& tf : ts_files) cmd.push_back(tf);

        ProcResult r = run_sandbox_process(cmd, tmp.path(), 12000, {}, cancel);
        rep.raw_output = r.output;
        rep.timed_out = r.timed_out;
        if (!r.timed_out && r.exit_code == 0) {
            rep.compiled_ok = true;
            if (is_jest_run) {
                tmp.write_file("_orochi_js_runner.js", js_jest_runner_source());
                std::vector<std::string> run_cmd = {node_tool, "_orochi_js_runner.js"};
                for (const auto& jf : jest_ts_files) {
                    std::string js_name = jf;
                    size_t dot = js_name.find_last_of('.');
                    if (dot != std::string::npos) js_name = js_name.substr(0, dot) + ".js";
                    else js_name += ".js";
                    run_cmd.push_back("out/" + js_name);
                }
                ProcResult run = run_sandbox_process(run_cmd, tmp.path(), 8000, {}, cancel);
                rep.raw_output += "\n" + run.output;
                rep.timed_out = run.timed_out;
                if (run.timed_out) {
                    rep.tests_failed = 1;
                    rep.first_error.kind = "timeout";
                    rep.first_error.file = fname;
                    rep.first_error.message = "node jest test execution timed out (>8s)";
                    rep.first_error.hash = fnv1a_error_hash("timeout", rep.first_error.message, 0);
                } else {
                    parse_js_runner_output(run, fname, tmp.path(), rep);
                }
            } else if (has_run) {
                std::string js_name = fname;
                size_t dot = js_name.find_last_of('.');
                if (dot != std::string::npos) js_name = js_name.substr(0, dot) + ".js";
                else js_name += ".js";
                ProcResult run = run_sandbox_process({node_tool, "out/" + js_name}, tmp.path(), 8000, {}, cancel);
                rep.raw_output += "\n" + run.output;
                rep.timed_out = run.timed_out;
                if (!run.timed_out && run.exit_code == 0) {
                    rep.tests_ok = true;
                    rep.tests_passed = 1;
                } else {
                    rep.tests_failed = 1;
                    rep.first_error.kind = run.timed_out ? "timeout" : "runtime";
                    rep.first_error.file = fname;
                    std::string clean = strip_temp_paths(run.output, tmp.path());
                    rep.first_error.message = run.timed_out
                        ? "node test execution timed out (>8s)"
                        : normalize_error_msg(clean.substr(0, 240), tmp.path());
                    rep.first_error.hash = fnv1a_error_hash(
                        rep.first_error.kind, rep.first_error.message, rep.first_error.line);
                }
            } else {
                rep.tests_ok = true;
            }
        } else {
            if (r.timed_out) {
                rep.first_error.kind = "timeout";
                rep.first_error.file = fname;
                rep.first_error.message = "tsc typecheck timed out (>12s)";
            } else {
                bool parsed = false;
                for (const auto& wf : ws.files) {
                    if (parse_file_line_col_error(r.output, wf.rel_path, tmp.path(), rep.first_error, "type")) {
                        rep.first_error.file = wf.rel_path;
                        parsed = true;
                        break;
                    }
                }
                if (!parsed) {
                    rep.first_error.kind = "type";
                    rep.first_error.file = fname;
                    rep.first_error.message = normalize_error_msg(r.output.substr(0, 240), tmp.path());
                }
            }
            rep.first_error.hash = fnv1a_error_hash(
                rep.first_error.kind, rep.first_error.message, rep.first_error.line);
        }
    } else {
        // Step 1: Syntax-check ALL JS workspace files (dependency modules first, primary/test file last)
        std::vector<std::string> js_check_files;
        for (const auto& wf : ws.files) {
            std::string wext = path_extension(wf.rel_path);
            if (!wf.is_primary && (wext == "js" || wext == "cjs" || wext == "mjs")) {
                js_check_files.push_back(wf.rel_path);
            }
        }
        js_check_files.push_back(fname);

        for (const auto& jf : js_check_files) {
            ProcResult syn = run_sandbox_process({tool, "--check", jf}, tmp.path(), 6000, {}, cancel);
            if (!rep.raw_output.empty() && !syn.output.empty()) rep.raw_output += "\n";
            rep.raw_output += syn.output;
            rep.timed_out = syn.timed_out;
            if (syn.timed_out || syn.exit_code != 0) {
                rep.first_error.kind = syn.timed_out ? "timeout" : "syntax";
                rep.first_error.file = jf;
                if (!syn.timed_out) {
                    std::string clean = strip_temp_paths(syn.output, tmp.path());
                    std::string jbase = path_basename(jf);
                    size_t fidx = clean.find(jf + ":");
                    size_t flen = jf.size();
                    if (fidx == std::string::npos) {
                        fidx = clean.find(jbase + ":");
                        flen = jbase.size();
                    }
                    if (fidx != std::string::npos) {
                        rep.first_error.line = parse_positive_int(clean, fidx + flen + 1);
                    }
                    auto lines = split_output_lines(clean);
                    for (const auto& l : lines) {
                        if (l.find("SyntaxError:") != std::string::npos || l.find("Error:") != std::string::npos) {
                            rep.first_error.message = trim_ascii(l);
                            break;
                        }
                    }
                }
                if (rep.first_error.message.empty()) {
                    rep.first_error.message = syn.timed_out
                        ? "node syntax check timed out"
                        : normalize_error_msg(syn.output.substr(0, 240), tmp.path());
                }
                rep.first_error.hash = fnv1a_error_hash(
                    rep.first_error.kind, rep.first_error.message, rep.first_error.line);
                rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return rep;
            }
        }

        rep.compiled_ok = true;

        // Step 2: Determine test entry files across the whole JS workspace (so hedgepool.test.js always runs!)
        std::vector<std::string> jest_targets;
        std::string runnable_target;
        bool uses_node_test = false;
        for (const auto& wf : ws.files) {
            std::string wext = path_extension(wf.rel_path);
            if (wext != "js" && wext != "cjs" && wext != "mjs") continue;
            const std::string& wc = blocks[wf.block_idx].code;
            if (wc.find("node:test") != std::string::npos) {
                uses_node_test = true;
                if (runnable_target.empty() || wf.is_primary) runnable_target = wf.rel_path;
            } else if (is_jest_like_code(wc)) {
                jest_targets.push_back(wf.rel_path);
            } else if (wc.find("assert.") != std::string::npos ||
                       wc.find("assert(") != std::string::npos ||
                       wc.find("console.assert") != std::string::npos ||
                       wc.find("test(") != std::string::npos) {
                if (runnable_target.empty() || wf.is_primary) runnable_target = wf.rel_path;
            }
        }

        if (!jest_targets.empty()) {
            tmp.write_file("_orochi_js_runner.js", js_jest_runner_source());
            std::vector<std::string> run_cmd = {tool, "_orochi_js_runner.js"};
            for (const auto& jt : jest_targets) run_cmd.push_back(jt);
            ProcResult run = run_sandbox_process(run_cmd, tmp.path(), 8000, {}, cancel);
            rep.raw_output += "\n" + run.output;
            rep.timed_out = run.timed_out;
            if (run.timed_out) {
                rep.tests_failed = 1;
                rep.first_error.kind = "timeout";
                rep.first_error.file = jest_targets[0];
                rep.first_error.message = "node jest test execution timed out (>8s)";
                rep.first_error.hash = fnv1a_error_hash("timeout", rep.first_error.message, 0);
            } else {
                parse_js_runner_output(run, jest_targets[0], tmp.path(), rep);
            }
        } else if (!runnable_target.empty()) {
            std::vector<std::string> run_cmd = uses_node_test
                ? std::vector<std::string>{tool, "--test", runnable_target}
                : std::vector<std::string>{tool, runnable_target};
            ProcResult run = run_sandbox_process(run_cmd, tmp.path(), 8000, {}, cancel);
            rep.raw_output += "\n" + run.output;
            rep.timed_out = run.timed_out;
            if (!run.timed_out && run.exit_code == 0) {
                rep.tests_ok = true;
                rep.tests_passed = 1;
            } else {
                rep.tests_failed = 1;
                rep.first_error.kind = run.timed_out ? "timeout" : "runtime";
                rep.first_error.file = runnable_target;
                std::string clean = strip_temp_paths(run.output, tmp.path());
                for (const auto& wf : ws.files) {
                    std::string wb = path_basename(wf.rel_path);
                    size_t fidx = clean.find(wb + ":");
                    if (fidx != std::string::npos) {
                        rep.first_error.file = wf.rel_path;
                        rep.first_error.line = parse_positive_int(clean, fidx + wb.size() + 1);
                        break;
                    }
                }
                rep.first_error.message = run.timed_out
                    ? "node execution timed out"
                    : normalize_error_msg(clean.substr(0, 240), tmp.path());
                rep.first_error.hash = fnv1a_error_hash(
                    rep.first_error.kind, rep.first_error.message, rep.first_error.line);
            }
        } else {
            rep.tests_ok = true;
        }
    }

    rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

inline CompileReport verify_swift(
    const std::vector<CodeBlock>& blocks,
    size_t primary_idx,
    const std::atomic<bool>* cancel) {
    CompileReport rep;
    if (primary_idx >= blocks.size()) return rep;
    std::string swiftc = find_tool("swiftc");
    if (swiftc.empty()) return rep;

    SandboxTempDir tmp;
    if (!tmp.valid()) return rep;

    auto t0 = std::chrono::steady_clock::now();
    rep.ran = true;
    rep.engine = "swiftc";

    SandboxWorkspace ws = resolve_workspace_files(blocks, primary_idx, "swift", "main.swift", "swift");
    std::string fname = ws.primary_path;
    if (path_extension(fname) != "swift") {
        fname = "main.swift";
        if (!ws.files.empty()) ws.files[0].rel_path = fname;
    }
    ws.write_all(tmp, blocks);

    std::vector<std::string> cmd = {swiftc, "-typecheck"};
    for (const auto& wf : ws.files) {
        if (path_extension(wf.rel_path) == "swift") cmd.push_back(wf.rel_path);
    }
    ProcResult r = run_sandbox_process(cmd, tmp.path(), 6000, {}, cancel);
    rep.raw_output = r.output;
    rep.timed_out = r.timed_out;
    if (!r.timed_out && r.exit_code == 0) {
        rep.compiled_ok = true;
        rep.tests_ok = true;
    } else {
        if (r.timed_out) {
            rep.first_error.kind = "timeout";
            rep.first_error.file = fname;
            rep.first_error.message = "swiftc typecheck timed out (>6s)";
        } else if (!parse_file_line_col_error(r.output, fname, tmp.path(), rep.first_error, "compile")) {
            rep.first_error.kind = "compile";
            rep.first_error.file = fname;
            rep.first_error.message = normalize_error_msg(r.output.substr(0, 240), tmp.path());
        }
        rep.first_error.hash = fnv1a_error_hash(
            rep.first_error.kind, rep.first_error.message, rep.first_error.line);
    }

    rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

inline CompileReport verify_go(
    const std::vector<CodeBlock>& blocks,
    size_t primary_idx,
    const std::atomic<bool>* cancel) {
    CompileReport rep;
    if (primary_idx >= blocks.size()) return rep;
    std::string go_bin = find_tool("go");
    if (go_bin.empty()) return rep;

    SandboxTempDir tmp;
    if (!tmp.valid()) return rep;

    auto t0 = std::chrono::steady_clock::now();
    rep.ran = true;
    rep.engine = "go";

    bool has_tests = false;
    for (const auto& b : blocks) {
        if (normalize_language_family(b) == "go" && b.code.find("func Test") != std::string::npos) {
            has_tests = true;
        }
    }
    std::string default_name = has_tests ? "main_test.go" : "main.go";
    SandboxWorkspace ws = resolve_workspace_files(blocks, primary_idx, "go", default_name, "go");
    for (auto& wf : ws.files) {
        if (wf.family == "go" && blocks[wf.block_idx].code.find("func Test") != std::string::npos &&
            wf.rel_path.find("_test.go") == std::string::npos && wf.rel_path.size() >= 3) {
            wf.rel_path = wf.rel_path.substr(0, wf.rel_path.size() - 3) + "_test.go";
            if (wf.is_primary) ws.primary_path = wf.rel_path;
        }
    }
    std::string fname = ws.primary_path;
    tmp.write_file("go.mod", "module orochi_sandbox\n\ngo 1.21\n");
    ws.write_all(tmp, blocks);

    std::vector<std::string> cmd = has_tests
        ? std::vector<std::string>{go_bin, "test", "-v", "./..."}
        : std::vector<std::string>{go_bin, "vet", "./..."};

    ProcResult r = run_sandbox_process(cmd, tmp.path(), 6000, {}, cancel);
    rep.raw_output = r.output;
    rep.timed_out = r.timed_out;

    if (!r.timed_out && r.exit_code == 0) {
        rep.compiled_ok = true;
        rep.tests_ok = true;
        if (has_tests) {
            auto lines = split_output_lines(r.output);
            for (const auto& l : lines) {
                if (l.find("--- PASS:") != std::string::npos) rep.tests_passed++;
            }
        }
    } else {
        bool has_fail_marker = (r.output.find("--- FAIL:") != std::string::npos);
        if (has_tests && has_fail_marker) {
            rep.compiled_ok = true;
            auto lines = split_output_lines(r.output);
            for (const auto& l : lines) {
                if (l.find("--- PASS:") != std::string::npos) rep.tests_passed++;
                if (l.find("--- FAIL:") != std::string::npos) rep.tests_failed++;
            }
        }
        if (r.timed_out) {
            rep.first_error.kind = "timeout";
            rep.first_error.file = fname;
            rep.first_error.message = "go verification timed out (>6s)";
        } else {
            bool parsed = false;
            for (const auto& wf : ws.files) {
                if (parse_file_line_col_error(r.output, wf.rel_path, tmp.path(), rep.first_error,
                                              rep.compiled_ok ? "test" : "compile")) {
                    rep.first_error.file = wf.rel_path;
                    parsed = true;
                    break;
                }
            }
            if (!parsed) {
                rep.first_error.kind = rep.compiled_ok ? "test" : "compile";
                rep.first_error.file = fname;
                rep.first_error.message = normalize_error_msg(r.output.substr(0, 240), tmp.path());
            }
        }
        rep.first_error.hash = fnv1a_error_hash(
            rep.first_error.kind, rep.first_error.message, rep.first_error.line);
    }

    rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

inline std::string lookup_block_source_line(
    const std::vector<CodeBlock>& blocks,
    const std::string& file_hint,
    int line_no) {
    if (line_no <= 0 || file_hint.empty()) return "";
    auto basename_of = [](const std::string& p) -> std::string {
        size_t sl = p.find_last_of("/\\");
        return (sl == std::string::npos) ? p : p.substr(sl + 1);
    };
    const std::string want_base = basename_of(file_hint);
    for (const auto& b : blocks) {
        if (b.file_path.empty() && blocks.size() != 1) continue;
        if (b.file_path == file_hint || basename_of(b.file_path) == want_base ||
            (b.file_path.empty() && blocks.size() == 1)) {
            auto lines = split_output_lines(b.code);
            if (line_no >= 1 && static_cast<size_t>(line_no) <= lines.size()) {
                std::string snippet = trim_ascii(lines[static_cast<size_t>(line_no - 1)]);
                if (snippet.size() > 96) snippet = snippet.substr(0, 93) + "...";
                return snippet;
            }
        }
    }
    return "";
}

inline std::string enrich_issue_with_source_line(
    const std::string& issue,
    const std::vector<CodeBlock>* blocks) {
    if (!blocks || blocks->empty() || issue.find(" [code:") != std::string::npos) return issue;
    // Parse leading `<file>:<line>:` prefix emitted by all language runners (JS/TS/Python/C++/Rust/Go/Swift)
    size_t c1 = issue.find(':');
    if (c1 == std::string::npos || c1 == 0 || c1 > 96) return issue;
    size_t c2 = issue.find(':', c1 + 1);
    if (c2 == std::string::npos || c2 <= c1 + 1) return issue;
    int line_no = 0;
    for (size_t i = c1 + 1; i < c2; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(issue[i]))) return issue;
        line_no = line_no * 10 + (issue[i] - '0');
        if (line_no > 1000000) return issue;
    }
    std::string fname = issue.substr(0, c1);
    std::string snippet = lookup_block_source_line(*blocks, fname, line_no);
    if (snippet.empty()) return issue;
    return issue + " [code: " + snippet + "]";
}

inline void populate_diagnostics_summary(
    CompileReport& rep,
    const std::vector<CodeBlock>* blocks = nullptr) {
    if (!rep.ran || (rep.compiled_ok && rep.tests_ok)) return;

    std::vector<std::string> items;
    auto push_unique = [&](const std::string& raw) {
        if (items.size() >= 10) return;
        std::string s = normalize_error_msg(raw);
        if (s.empty()) return;
        s = enrich_issue_with_source_line(s, blocks);
        if (s.size() > 320) s = s.substr(0, 317) + "...";
        for (const auto& ex : items) {
            if (ex == s) return;
            // Suppress bare duplicate error lines (e.g. `SyntaxError: ...`) when `<file>:<line>: SyntaxError: ...` is already listed
            if (ex.find(": " + s) != std::string::npos) return;
        }
        items.push_back(std::move(s));
    };

    // 1. Seed with structured per-test / per-error summaries already collected by runners
    for (const auto& s : rep.error_summaries) {
        push_unique(s);
    }

    // 2. Ensure first_error is always represented
    if (!rep.first_error.message.empty()) {
        std::string fe;
        if (!rep.first_error.file.empty()) {
            fe = rep.first_error.file;
            if (rep.first_error.line > 0) fe += ":" + std::to_string(rep.first_error.line);
            fe += ": ";
        }
        fe += rep.first_error.message;
        push_unique(fe);
    }

    // 3. For compiler / test outputs without structured tags (clang++/g++/rustc/tsc/go/swift/node),
    //    scan raw_output for up to 10 distinct error/failure lines so patterns are visible!
    if (items.size() < 10 && !rep.raw_output.empty()) {
        auto lines = split_output_lines(rep.raw_output);
        for (const auto& raw_l : lines) {
            if (items.size() >= 10) break;
            std::string l = trim_ascii(strip_temp_paths(raw_l, ""));
            if (l.empty()) continue;
            if (l.rfind("OROCHI_", 0) == 0) continue;
            std::string low = to_lower_ascii(l);
            if (low.find("aborting due to") != std::string::npos ||
                low.find("could not compile") != std::string::npos ||
                low.find("errors generated.") != std::string::npos ||
                low.find("error generated.") != std::string::npos) {
                continue;
            }
            bool is_diag = (low.find(": error:") != std::string::npos ||
                            low.find(": fatal error:") != std::string::npos ||
                            low.rfind("error:", 0) == 0 ||
                            low.rfind("error[", 0) == 0 ||
                            l.find("error TS") != std::string::npos ||
                            l.find("--- FAIL:") != std::string::npos ||
                            l.find("panicked at ") != std::string::npos ||
                            l.find("SyntaxError:") != std::string::npos ||
                            l.find("TypeError:") != std::string::npos ||
                            l.find("ReferenceError:") != std::string::npos ||
                            l.find("AssertionError") != std::string::npos ||
                            l.find("Assertion `") != std::string::npos ||
                            l.find("Assertion failed:") != std::string::npos);
            if (is_diag) {
                push_unique(l);
            }
        }
    }

    rep.error_summaries = items;

    // 4. Format numbered diagnostics_summary capped cleanly to ~2400 chars
    constexpr size_t kMaxDiagChars = 2400;
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        std::string line = std::to_string(i + 1) + ". " + items[i];
        if (!out.empty()) {
            if (out.size() + 1 + line.size() > kMaxDiagChars) {
                size_t rem = (kMaxDiagChars > out.size() + 4) ? (kMaxDiagChars - out.size() - 4) : 0;
                if (rem > 20) {
                    out += "\n" + line.substr(0, rem) + "...";
                }
                break;
            }
            out.push_back('\n');
        }
        if (out.empty() && line.size() > kMaxDiagChars) {
            out = line.substr(0, kMaxDiagChars - 3) + "...";
            break;
        }
        out += line;
    }
    rep.diagnostics_summary = std::move(out);
}

} // namespace detail

inline CompileReport verify_code_blocks(
    const std::vector<CodeBlock>& blocks,
    int primary_idx,
    const std::string& user_prompt = "",
    const std::atomic<bool>* cancel = nullptr) {
    if (primary_idx < 0 || static_cast<size_t>(primary_idx) >= blocks.size()) {
        return CompileReport{};
    }
    size_t pidx = static_cast<size_t>(primary_idx);
    std::string family = normalize_language_family(blocks[pidx]);
    CompileReport rep;
    if (family == "rust")        rep = detail::verify_rust(blocks, pidx, cancel);
    else if (family == "python") rep = detail::verify_python(blocks, pidx, user_prompt, cancel);
    else if (family == "cpp")    rep = detail::verify_cpp(blocks, pidx, false, cancel);
    else if (family == "c")      rep = detail::verify_cpp(blocks, pidx, true, cancel);
    else if (family == "ts")     rep = detail::verify_ts_js(blocks, pidx, true, cancel);
    else if (family == "js")     rep = detail::verify_ts_js(blocks, pidx, false, cancel);
    else if (family == "swift")  rep = detail::verify_swift(blocks, pidx, cancel);
    else if (family == "go")     rep = detail::verify_go(blocks, pidx, cancel);
    detail::populate_diagnostics_summary(rep, &blocks);
    return rep;
}

inline CompileReport verify_code_block(
    const CodeBlock& block,
    const std::string& user_prompt = "",
    const std::atomic<bool>* cancel = nullptr) {
    std::vector<CodeBlock> single = {block};
    return verify_code_blocks(single, 0, user_prompt, cancel);
}

inline CompileReport verify_response_code(
    const std::string& response_md,
    const std::string& user_prompt = "",
    const std::atomic<bool>* cancel = nullptr) {
    auto blocks = extract_code_blocks(response_md);
    int idx = select_verifiable_block(blocks);
    if (idx < 0) return CompileReport{};
    return verify_code_blocks(blocks, idx, user_prompt, cancel);
}

} // namespace orochi
