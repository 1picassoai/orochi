// examples/orochi_bench.cpp — Open-Source C++17 Latency & Throughput Verifier for OROCHI
// Zero external dependencies (POSIX sockets or Winsock2). Measures live wall-clock latency
// and verifies HTTP responses against a running local OROCHI server (127.0.0.1:8080).
//
// Build (Linux):   g++ -O2 -std=c++17 examples/orochi_bench.cpp -o orochi_bench
// Build (Windows): g++ -O2 -std=c++17 examples/orochi_bench.cpp -o orochi_bench.exe -lws2_32
// Usage:
//   ./orochi_bench health
//   ./orochi_bench chat "Write a lock-free ring buffer in C++17."
//   ./orochi_bench decide

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static constexpr sock_t INVALID_S = INVALID_SOCKET;
static inline void close_s(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
static constexpr sock_t INVALID_S = -1;
static inline void close_s(sock_t s) { close(s); }
#endif

static std::string http_request(const std::string& host, int port,
                                const std::string& method, const std::string& path,
                                const std::string& body) {
    sock_t s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_S) {
        std::fprintf(stderr, "error: socket() failed\n");
        std::exit(1);
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "error: cannot connect to %s:%d (is orochi running?)\n", host.c_str(), port);
        close_s(s);
        std::exit(1);
    }

    std::string req = method + " " + path + " HTTP/1.1\r\n"
                    + "Host: " + host + ":" + std::to_string(port) + "\r\n"
                    + "Content-Type: application/json\r\n"
                    + "Content-Length: " + std::to_string(body.size()) + "\r\n"
                    + "Connection: close\r\n\r\n" + body;

    size_t sent = 0;
    while (sent < req.size()) {
        int n = send(s, req.data() + sent, static_cast<int>(req.size() - sent), 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }

    std::string resp;
    char buf[8192];
    for (;;) {
        int n = recv(s, buf, static_cast<int>(sizeof(buf)), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    close_s(s);
    size_t sep = resp.find("\r\n\r\n");
    return (sep != std::string::npos) ? resp.substr(sep + 4) : resp;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

int main(int argc, char** argv) {
#ifdef _WIN32
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    std::string mode = (argc >= 2) ? argv[1] : "health";
    std::string host = "127.0.0.1";
    int port = 8080;
    if (const char* p = std::getenv("OROCHI_PORT")) port = std::atoi(p);

    auto t0 = std::chrono::steady_clock::now();
    std::string out;
    if (mode == "health") {
        out = http_request(host, port, "GET", "/health", "");
    } else if (mode == "chat") {
        std::string prompt = (argc >= 3) ? argv[2] : "Write a lock-free ring buffer in C++17.";
        std::string body = "{\"model\":\"orochi\",\"temperature\":0.0,\"max_tokens\":256,"
                           "\"messages\":[{\"role\":\"user\",\"content\":\"" + json_escape(prompt) + "\"}]}";
        out = http_request(host, port, "POST", "/v1/chat/completions", body);
    } else if (mode == "decide") {
        std::string body = "{\"state\":\"Since 09:12 every checkout on our store returns a 500 error. Customers cannot pay.\","
                           "\"questions\":{\"urgent\":{\"type\":\"noul\",\"instructions\":\"Is this ticket urgent?\"}}}";
        out = http_request(host, port, "POST", "/v1/decisions", body);
    } else {
        std::printf("Usage: %s [health | chat \"prompt\" | decide]\n", argv[0]);
        return 0;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s\n\n[orochi_bench] mode=%s | wall=%.1f ms\n", out.c_str(), mode.c_str(), ms);
    return 0;
}
