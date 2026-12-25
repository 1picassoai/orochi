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
#include <cstddef>
#include <cstdint>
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

} // namespace orochi
