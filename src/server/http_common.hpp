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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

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

inline std::string decode_http_chunked_body(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    size_t p = 0;
    while (p < raw.size()) {
        size_t crlf = raw.find("\r\n", p);
        if (crlf == std::string::npos) break;
        std::string sz_line = raw.substr(p, crlf - p);
        size_t semi = sz_line.find(';');
        if (semi != std::string::npos) sz_line.resize(semi);
        size_t csz = (size_t)std::strtoull(sz_line.c_str(), nullptr, 16);
        p = crlf + 2;
        if (csz == 0) break;
        if (p + csz > raw.size()) {
            out.append(raw, p, raw.size() - p);
            break;
        }
        out.append(raw, p, csz);
        p += csz;
        if (p + 2 <= raw.size() && raw[p] == '\r' && raw[p + 1] == '\n') p += 2;
    }
    return out;
}

inline oro_sock_t oro_bind_listen_socket(const std::string& host, int port, int backlog = 128) {
#ifdef _WIN32
    static bool wsa_started = false;
    if (!wsa_started) {
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return ORO_INVALID_SOCK;
        wsa_started = true;
    }
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    oro_sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == ORO_INVALID_SOCK) return ORO_INVALID_SOCK;
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    if (host.empty() || host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (host == "127.0.0.1" || host == "localhost") {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    } else {
        in_addr ina{};
        if (inet_pton(AF_INET, host.c_str(), &ina) == 1) addr.sin_addr = ina;
        else addr.sin_addr.s_addr = INADDR_ANY;
    }
    addr.sin_port = htons((uint16_t)port);
    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(srv, backlog) != 0) {
        oro_close_sock(srv);
        return ORO_INVALID_SOCK;
    }
    return srv;
}

// HF Endpoints Readiness Gate: serves HTTP 503 Service Unavailable on /health (and any route)
// while the model is still downloading/compressing/uploading, then hands the exact same bound
// listening socket cleanly to the live HTTP server for seamless 503 -> 200 transition!
class EarlyReadinessGate {
public:
    EarlyReadinessGate() = default;
    ~EarlyReadinessGate() { stop(); }

    EarlyReadinessGate(const EarlyReadinessGate&) = delete;
    EarlyReadinessGate& operator=(const EarlyReadinessGate&) = delete;

    void start(oro_sock_t listen_fd, std::string model_label) {
        stop();
        if (listen_fd == ORO_INVALID_SOCK) return;
        listen_fd_   = listen_fd;
        model_label_ = std::move(model_label);
        stop_flag_.store(false, std::memory_order_release);
        th_ = std::thread([this]() { serve_loading_loop(); });
    }

    void stop() {
        stop_flag_.store(true, std::memory_order_release);
        if (th_.joinable()) th_.join();
        listen_fd_ = ORO_INVALID_SOCK;
    }

private:
    oro_sock_t        listen_fd_ = ORO_INVALID_SOCK;
    std::string       model_label_;
    std::atomic<bool> stop_flag_{false};
    std::thread       th_;

    static std::string escape_basic(const std::string& s) {
        std::string o;
        o.reserve(s.size() + 8);
        for (char c : s) {
            if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
            else if ((unsigned char)c >= 0x20) o.push_back(c);
        }
        return o;
    }

    void serve_loading_loop() {
        const std::string body =
            "{\"status\":\"loading\",\"ok\":false,\"ready\":false,\"model\":\"" +
            escape_basic(model_label_) + "\"}";
        const std::string resp503 =
            "HTTP/1.1 503 Service Unavailable\r\n"
            "Content-Type: application/json\r\n"
            "Retry-After: 2\r\n"
            "Cache-Control: no-store\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n"
            "Connection: close\r\n\r\n" + body;
        const std::string resp204 =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Connection: close\r\n\r\n";

        while (!stop_flag_.load(std::memory_order_acquire)) {
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(listen_fd_, &rfds);
            timeval tv{};
            tv.tv_sec  = 0;
            tv.tv_usec = 50000; // 50 ms poll interval for instant handoff on model ready
#ifdef _WIN32
            int rc = select(0, &rfds, nullptr, nullptr, &tv);
#else
            int rc = select(listen_fd_ + 1, &rfds, nullptr, nullptr, &tv);
#endif
            if (rc <= 0 || !FD_ISSET(listen_fd_, &rfds)) continue;
            if (stop_flag_.load(std::memory_order_acquire)) break;

            oro_sock_t cli = accept(listen_fd_, nullptr, nullptr);
            if (cli == ORO_INVALID_SOCK) continue;
            char req_buf[1024];
            auto n = recv(cli, req_buf, (int)sizeof(req_buf) - 1, 0);
            if (n > 0) {
                req_buf[n] = '\0';
                if (std::strncmp(req_buf, "OPTIONS ", 8) == 0) {
                    send_all(cli, resp204.data(), resp204.size());
                } else {
                    send_all(cli, resp503.data(), resp503.size());
                }
            } else {
                send_all(cli, resp503.data(), resp503.size());
            }
            oro_close_sock(cli);
        }
    }
};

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
