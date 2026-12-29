#pragma once
// http_common.hpp — Shared cross-platform socket helpers & background job state (zero engine deps)
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
using oro_sock_t = SOCKET;
static constexpr oro_sock_t ORO_INVALID_SOCK = INVALID_SOCKET;
inline void oro_close_sock(oro_sock_t s) { closesocket(s); }
static constexpr int ORO_SEND_FLAGS = 0;
inline bool oro_client_disconnected(oro_sock_t) { return false; }
#else
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>
using oro_sock_t = int;
static constexpr oro_sock_t ORO_INVALID_SOCK = -1;
inline void oro_close_sock(oro_sock_t s) { close(s); }
static constexpr int ORO_SEND_FLAGS = MSG_NOSIGNAL;
inline bool oro_client_disconnected(oro_sock_t fd) {
    char b = 0;
    ssize_t r = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) return true;
    if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
}
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace orochi {

// Defined once in src/server/tiered_http.cpp (via src/chat_ui.hpp) so UI edits never rebuild engines.
extern const char OROCHI_CHAT_UI_HTML[];

inline bool send_all(oro_sock_t fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int chunk = (int)std::min<size_t>(len - sent, 1 << 20);
        int n = send(fd, data + sent, chunk, ORO_SEND_FLAGS);
#else
        ssize_t n = send(fd, data + sent, len - sent, ORO_SEND_FLAGS);
#endif
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

struct BgJobState {
    std::mutex state_mu;
    uint64_t job_id = 0;
    std::string phase = "idle"; // idle, prefill, stream, verify, repair, done, stopped
    int pf_done = 0, pf_total = 0, pf_cached = 0;
    int tok_count = 0;
    double tps = 0.0, sec = 0.0, pf_ms = 0.0;
    std::string text;
    std::string moloch_json;        // JSON from CompileReport + ActorFabric::trace_json(), cleared on new job
    std::string ouro_pipeline_json; // JSON from OuroLingCoordinator TelemetrySnapshot, cleared on new job
    std::atomic<bool> cancel_req{false};
};

// ---- Zero-dependency top-level JSON key scanner (O(N), skips nested {...}/[...] & strings) ----

inline size_t skip_json_ws(const std::string& s, size_t i) {
    const size_t n = s.size();
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    return i;
}

inline bool is_json_value_delim(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',' || c == '}' || c == ']';
}

inline size_t skip_json_string(const std::string& s, size_t i) {
    const size_t n = s.size();
    if (i >= n || s[i] != '"') return std::string::npos;
    ++i;
    while (i < n) {
        char c = s[i];
        if (c == '\\') {
            i += 2;
            continue;
        }
        if (c == '"') return i + 1;
        ++i;
    }
    return std::string::npos;
}

inline size_t skip_json_value(const std::string& s, size_t i) {
    const size_t n = s.size();
    if (i >= n) return std::string::npos;
    char c = s[i];
    if (c == '"') {
        return skip_json_string(s, i);
    }
    if (c == '{' || c == '[') {
        int depth = 1;
        ++i;
        while (i < n && depth > 0) {
            char ch = s[i];
            if (ch == '"') {
                i = skip_json_string(s, i);
                if (i == std::string::npos) return std::string::npos;
            } else if (ch == '{' || ch == '[') {
                ++depth;
                ++i;
            } else if (ch == '}' || ch == ']') {
                --depth;
                ++i;
            } else {
                ++i;
            }
        }
        return (depth == 0) ? i : std::string::npos;
    }
    while (i < n) {
        char ch = s[i];
        if (ch == ',' || ch == '}' || ch == ']' ||
            ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            break;
        }
        ++i;
    }
    return i;
}

// Find a key at depth 1 inside the JSON object whose opening '{' is at obj_open_brace.
// Returns the byte offset of the first non-whitespace byte of the key's value, or std::string::npos.
inline size_t find_json_key_in_object(const std::string& body, size_t obj_open_brace, const char* key) {
    if (!key) return std::string::npos;
    const size_t n = body.size();
    if (obj_open_brace >= n || body[obj_open_brace] != '{') return std::string::npos;
    const size_t key_len = std::strlen(key);
    size_t i = obj_open_brace + 1;
    while (i < n) {
        i = skip_json_ws(body, i);
        if (i >= n || body[i] == '}') return std::string::npos;
        if (body[i] != '"') return std::string::npos;
        size_t ks = i + 1;
        size_t ke = skip_json_string(body, i);
        if (ke == std::string::npos) return std::string::npos;
        size_t klen = (ke - 1) - ks;
        bool match = (klen == key_len && std::memcmp(body.data() + ks, key, key_len) == 0);
        i = skip_json_ws(body, ke);
        if (i >= n || body[i] != ':') return std::string::npos;
        i = skip_json_ws(body, i + 1);
        if (i >= n) return std::string::npos;
        if (match) return i;
        i = skip_json_value(body, i);
        if (i == std::string::npos) return std::string::npos;
        i = skip_json_ws(body, i);
        if (i < n && body[i] == ',') {
            ++i;
            continue;
        }
        break;
    }
    return std::string::npos;
}

// Find a top-level (depth 0->1) JSON key in body.
// Skips quoted strings (handling \" and \\ escapes) and nested {...}/[...] blocks in O(N),
// so it never matches keys embedded inside "messages" content or string literals.
// Returns the byte offset of the first non-whitespace byte of the key's value, or std::string::npos.
inline size_t find_top_level_json_key(const std::string& body, const char* key) {
    size_t first = skip_json_ws(body, 0);
    if (first >= body.size() || body[first] != '{') return std::string::npos;
    return find_json_key_in_object(body, first, key);
}

inline void append_json_utf8_cp(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

inline bool parse_json_string_at(const std::string& s, size_t pos, std::string& out) {
    const size_t n = s.size();
    if (pos >= n || s[pos] != '"') return false;
    out.clear();
    ++pos;
    while (pos < n) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= n) return false;
            char e = s[pos++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'u':
                    if (pos + 4 <= n) {
                        char hx[5] = {s[pos], s[pos + 1], s[pos + 2], s[pos + 3], '\0'};
                        uint32_t cp = (uint32_t)std::strtoul(hx, nullptr, 16);
                        pos += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= n &&
                            s[pos] == '\\' && s[pos + 1] == 'u') {
                            char hx2[5] = {s[pos + 2], s[pos + 3], s[pos + 4], s[pos + 5], '\0'};
                            uint32_t lo = (uint32_t)std::strtoul(hx2, nullptr, 16);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                pos += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_json_utf8_cp(out, cp);
                    }
                    break;
                default:
                    out.push_back(e);
                    break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline bool top_level_json_try_bool(const std::string& body, const char* key, bool& out) {
    size_t vp = find_top_level_json_key(body, key);
    if (vp == std::string::npos) return false;
    if (body.compare(vp, 4, "true") == 0 &&
        (vp + 4 == body.size() || is_json_value_delim(body[vp + 4]))) {
        out = true;
        return true;
    }
    if (body.compare(vp, 5, "false") == 0 &&
        (vp + 5 == body.size() || is_json_value_delim(body[vp + 5]))) {
        out = false;
        return true;
    }
    return false;
}

inline bool top_level_json_bool(const std::string& body, const char* key, bool def_v) {
    bool v = def_v;
    return top_level_json_try_bool(body, key, v) ? v : def_v;
}

inline bool top_level_json_try_int(const std::string& body, const char* key, int& out) {
    size_t vp = find_top_level_json_key(body, key);
    if (vp == std::string::npos || vp >= body.size()) return false;
    char c = body[vp];
    if (c != '-' && (c < '0' || c > '9')) return false;
    const char* start = body.c_str() + vp;
    char* end = nullptr;
    long long v = std::strtoll(start, &end, 10);
    if (!end || end == start) return false;
    if (*end == '.' || *end == 'e' || *end == 'E') {
        double dv = std::strtod(start, &end);
        if (!std::isfinite(dv)) return false;
        if (dv > 2147483647.0) dv = 2147483647.0;
        if (dv < -2147483648.0) dv = -2147483648.0;
        v = (long long)dv;
    }
    if (*end != '\0' && !is_json_value_delim(*end)) return false;
    if (v > 2147483647LL) v = 2147483647LL;
    if (v < -2147483648LL) v = -2147483648LL;
    out = (int)v;
    return true;
}

inline int top_level_json_int(const std::string& body, const char* key, int def_v) {
    int v = def_v;
    return top_level_json_try_int(body, key, v) ? v : def_v;
}

inline bool top_level_json_try_double(const std::string& body, const char* key, double& out) {
    size_t vp = find_top_level_json_key(body, key);
    if (vp == std::string::npos || vp >= body.size()) return false;
    char c = body[vp];
    if (c != '-' && (c < '0' || c > '9')) return false;
    const char* start = body.c_str() + vp;
    char* end = nullptr;
    double v = std::strtod(start, &end);
    if (!end || end == start || !std::isfinite(v)) return false;
    if (*end != '\0' && !is_json_value_delim(*end)) return false;
    out = v;
    return true;
}

inline double top_level_json_double(const std::string& body, const char* key, double def_v) {
    double v = def_v;
    return top_level_json_try_double(body, key, v) ? v : def_v;
}

inline bool top_level_json_try_string(const std::string& body, const char* key, std::string& out) {
    size_t vp = find_top_level_json_key(body, key);
    if (vp == std::string::npos || vp >= body.size() || body[vp] != '"') return false;
    return parse_json_string_at(body, vp, out);
}

inline std::string top_level_json_string(const std::string& body, const char* key, const std::string& def_v = "") {
    std::string out;
    return top_level_json_try_string(body, key, out) ? out : def_v;
}

} // namespace orochi
