#pragma once
// drift_http.hpp — Lightweight POSIX/Win32 HTTP + OpenAI + Live Poll Server for ONI DRIFT Dual-Hemisphere Engine
// Endpoints:
//   GET  /                     -> ONI_DRIFT_UI_HTML (Two-Hemisphere Console)
//   GET  /health               -> Dual-hemisphere VRAM, models, ctx, 0% CUDA
//   GET  /v1/models            -> OpenAI models list ("oni-drift")
//   POST /api/drift/start      -> Async background execute_drift() with live on_event snapshots
//   GET  /api/drift/poll       -> Mutex-guarded live telemetry & streaming text snapshot
//   POST /api/drift/stop       -> Cooperative cancel_req = true
//   POST /api/drift/reset      -> Cancel active job & eng.reset_all()
//   POST /v1/chat/completions  -> OpenAI-compatible synchronous endpoint + full oni_drift telemetry

#include "drift_engine.hpp"
#include "drift_protocol.hpp"
#include "drift_ui.hpp"
#include "../server/chat_format.hpp"
#include "../server/http_common.hpp"
#include "../server/orochi_studio_ui.hpp"
#include "../telemetry/connectors_extra.hpp"
#include "../telemetry/grafana_bridge.hpp"
#include "../telemetry/telemetry_store.hpp"
#include "../telemetry/triage_pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orochi {
namespace drift {

struct DriftHttpOptions {
    std::string host = "0.0.0.0";
    int port = 8080;
    DriftMode default_mode = DriftMode::FullDrift;
    int default_rounds = 6;
    int left_max_tokens = 2560;
    int right_max_tokens = 6144;
    float left_temp = 0.10f;
    float right_temp = 0.0f;
    bool enable_verify = true;
};

namespace detail {

inline std::string fmt_num(double v, int prec = 2) {
    if (!std::isfinite(v)) v = 0.0;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return std::string(buf);
}

// Find a top-level JSON key inside a JSON object, skipping string contents and nested {} / [].
inline bool find_top_level_key(const std::string& js, const char* key, size_t& val_pos) {
    const size_t n = js.size();
    const size_t klen = std::strlen(key);
    size_t i = 0;
    while (i < n && (js[i] == ' ' || js[i] == '\t' || js[i] == '\r' || js[i] == '\n')) ++i;
    if (i >= n || js[i] != '{') return false;

    int depth = 0;
    bool in_str = false;
    bool expect_key = false;
    while (i < n) {
        char c = js[i];
        if (in_str) {
            if (c == '\\' && i + 1 < n) {
                i += 2;
                continue;
            }
            if (c == '"') in_str = false;
            ++i;
            continue;
        }
        if (c == '{') {
            ++depth;
            if (depth == 1) expect_key = true;
            ++i;
            continue;
        }
        if (c == '}') {
            --depth;
            if (depth <= 0) break;
            ++i;
            continue;
        }
        if (c == '[') {
            ++depth;
            ++i;
            continue;
        }
        if (c == ']') {
            --depth;
            ++i;
            continue;
        }
        if (depth == 1 && c == ',') {
            expect_key = true;
            ++i;
            continue;
        }
        if (depth == 1 && expect_key && c == '"') {
            size_t p = i;
            std::string parsed_key;
            if (!BpeTokenizer::parse_json_str(js, p, parsed_key)) return false;
            BpeTokenizer::skip_ws(js, p);
            if (p < n && js[p] == ':') {
                ++p;
                BpeTokenizer::skip_ws(js, p);
                if (parsed_key.size() == klen && std::memcmp(parsed_key.data(), key, klen) == 0) {
                    val_pos = p;
                    return true;
                }
                expect_key = false;
                i = p;
                continue;
            }
            i = p;
            continue;
        }
        if (c == '"') {
            in_str = true;
        }
        ++i;
    }
    return false;
}

inline bool json_get_string(const std::string& js, const char* key, std::string& out) {
    size_t p = 0;
    if (!find_top_level_key(js, key, p)) return false;
    if (p >= js.size() || js[p] != '"') return false;
    return BpeTokenizer::parse_json_str(js, p, out);
}

inline bool json_get_int(const std::string& js, const char* key, int& out) {
    size_t p = 0;
    if (!find_top_level_key(js, key, p)) return false;
    if (p >= js.size()) return false;
    char* ep = nullptr;
    long v = std::strtol(js.c_str() + p, &ep, 10);
    if (ep == js.c_str() + p) return false;
    out = (int)v;
    return true;
}

inline bool json_get_double(const std::string& js, const char* key, double& out) {
    size_t p = 0;
    if (!find_top_level_key(js, key, p)) return false;
    if (p >= js.size()) return false;
    char* ep = nullptr;
    double v = std::strtod(js.c_str() + p, &ep);
    if (ep == js.c_str() + p || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool json_get_bool(const std::string& js, const char* key, bool& out) {
    size_t p = 0;
    if (!find_top_level_key(js, key, p)) return false;
    if (js.compare(p, 4, "true") == 0) { out = true; return true; }
    if (js.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

inline std::string trace_to_json(const std::vector<DriftStepTelemetry>& trace) {
    std::string out = "[";
    for (size_t i = 0; i < trace.size(); ++i) {
        const auto& s = trace[i];
        if (i > 0) out.push_back(',');
        out += "{\"phase\":\"";
        out += json_escape(drift_phase_name(s.phase));
        out += "\",\"hemisphere\":\"";
        out += json_escape(s.hemisphere);
        out += "\",\"round\":";
        out += std::to_string(s.round);
        out += ",\"prompt_tokens\":";
        out += std::to_string(s.prompt_tokens);
        out += ",\"gen_tokens\":";
        out += std::to_string(s.gen_tokens);
        out += ",\"prefill_tps\":";
        out += fmt_num(s.prefill_tps, 2);
        out += ",\"decode_tps\":";
        out += fmt_num(s.decode_tps, 2);
        out += ",\"wall_ms\":";
        out += fmt_num(s.wall_ms, 1);
        out += ",\"summary\":\"";
        out += json_escape(s.summary);
        out += "\"}";
    }
    out.push_back(']');
    return out;
}

inline std::string build_prompt_from_messages(const std::vector<std::pair<std::string, std::string>>& msgs) {
    if (msgs.empty()) return {};
    // If single user message, pass verbatim.
    if (msgs.size() == 1 && msgs[0].first == "user") return msgs[0].second;
    // If system + single user message, combine cleanly.
    bool multi_turn = false;
    int user_cnt = 0;
    for (const auto& m : msgs) {
        if (m.first == "user") ++user_cnt;
        if (m.first == "assistant") multi_turn = true;
    }
    if (!multi_turn && user_cnt == 1) {
        std::string sys_txt, usr_txt;
        for (const auto& m : msgs) {
            if (m.first == "system" && !m.second.empty()) {
                if (!sys_txt.empty()) sys_txt += "\n";
                sys_txt += m.second;
            } else if (m.first == "user") {
                usr_txt = m.second;
            }
        }
        if (sys_txt.empty()) return usr_txt;
        return sys_txt + "\n\n" + usr_txt;
    }
    std::string combined;
    for (const auto& m : msgs) {
        if (m.second.empty()) continue;
        if (!combined.empty()) combined += "\n\n";
        combined += "[" + m.first + "]\n" + m.second;
    }
    return combined;
}

struct DriftJobState {
    std::mutex mu;
    uint64_t job_id = 0;
    bool running = false;
    bool done = false;
    DriftPhase phase = DriftPhase::Idle;
    std::string active_hemisphere;
    std::string left_text;
    std::string right_text;
    std::string final_answer;
    std::string blueprint_text;
    std::string audit_notes;
    std::string verify_badge;
    bool compiled_ok = false;
    bool tests_ok = false;
    int tests_passed = 0;
    int tests_failed = 0;
    double left_tps = 0.0;
    double right_tps = 0.0;
    int round = 0;
    int max_rounds = 3;
    double wall_ms = 0.0;
    std::string error;
    std::vector<DriftStepTelemetry> trace;
    std::chrono::steady_clock::time_point t_start{};
    std::atomic<bool> cancel_req{false};
};

struct TriageJobState {
    std::mutex mu;
    uint64_t job_id = 0;
    bool running = false;
    bool done = false;
    std::string phase = "Idle";
    std::string active_hemisphere;
    std::string left_reasoning;
    std::string right_answer;
    std::string evidence_preview;
    std::string evidence_sha256;
    std::string audit_receipt_sha256;
    size_t citations_total = 0;
    size_t citations_verified = 0;
    std::string verified_citations_array_json = "[]";
    std::string citation_audit_json = "{}";
    double left_tps = 0.0;
    double right_tps = 0.0;
    double wall_ms = 0.0;
    std::string error;
    std::chrono::steady_clock::time_point t_start{};
    std::atomic<bool> cancel_req{false};
};

inline int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

inline std::string url_decode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '+') {
            out.push_back(' ');
        } else if (s[i] == '%' && i + 2 < s.size()) {
            int hi = hex_nibble(s[i + 1]);
            int lo = hex_nibble(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
            } else {
                out.push_back(s[i]);
            }
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

inline std::unordered_map<std::string, std::string> parse_query_params(const std::string& raw_query) {
    std::unordered_map<std::string, std::string> params;
    size_t pos = 0;
    while (pos < raw_query.size()) {
        size_t amp = raw_query.find('&', pos);
        size_t end = (amp == std::string::npos) ? raw_query.size() : amp;
        std::string pair = raw_query.substr(pos, end - pos);
        if (!pair.empty()) {
            size_t eq = pair.find('=');
            if (eq == std::string::npos) {
                params[url_decode(pair)] = "";
            } else {
                params[url_decode(pair.substr(0, eq))] = url_decode(pair.substr(eq + 1));
            }
        }
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return params;
}

inline std::string qp_str(const std::unordered_map<std::string, std::string>& qp, const char* key, const std::string& def = "") {
    auto it = qp.find(key);
    return (it != qp.end()) ? it->second : def;
}

inline size_t qp_size(const std::unordered_map<std::string, std::string>& qp, const char* key, size_t def, size_t min_v, size_t max_v) {
    auto it = qp.find(key);
    if (it == qp.end() || it->second.empty()) return def;
    char* ep = nullptr;
    unsigned long long v = std::strtoull(it->second.c_str(), &ep, 10);
    if (!ep || ep == it->second.c_str()) return def;
    return std::clamp<size_t>(static_cast<size_t>(v), min_v, max_v);
}

inline uint64_t qp_u64(const std::unordered_map<std::string, std::string>& qp, const char* key, uint64_t def) {
    auto it = qp.find(key);
    if (it == qp.end() || it->second.empty()) return def;
    char* ep = nullptr;
    unsigned long long v = std::strtoull(it->second.c_str(), &ep, 10);
    if (!ep || ep == it->second.c_str()) return def;
    return static_cast<uint64_t>(v);
}

inline bool qp_bool(const std::unordered_map<std::string, std::string>& qp, const char* key, bool def = false) {
    auto it = qp.find(key);
    if (it == qp.end() || it->second.empty()) return def;
    const std::string& v = it->second;
    if (v == "1" || v == "true" || v == "TRUE" || v == "yes" || v == "on") return true;
    if (v == "0" || v == "false" || v == "FALSE" || v == "no" || v == "off") return false;
    return def;
}

inline std::string map_triage_hemisphere(const std::string& h) {
    if (h == "verifier") return "guard";
    return h;
}

inline std::string extract_resolved_array_json(const std::string& audit_json) {
    if (audit_json.empty()) return "[]";
    const std::string needle = "\"resolved\":[";
    size_t p = audit_json.find(needle);
    if (p == std::string::npos) return "[]";
    size_t arr_start = p + needle.size() - 1; // points to '['
    if (audit_json.size() <= arr_start + 1 || audit_json.back() != '}') return "[]";
    size_t arr_len = audit_json.size() - 1 - arr_start;
    if (arr_len < 2 || audit_json[arr_start] != '[' || audit_json[arr_start + arr_len - 1] != ']') {
        return "[]";
    }
    return audit_json.substr(arr_start, arr_len);
}

} // namespace detail

inline int serve_drift_http(OniDriftEngine& eng, const DriftHttpOptions& opt) {
#ifdef _WIN32
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
#else
    signal(SIGPIPE, SIG_IGN);
#endif

    oro_sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == ORO_INVALID_SOCK) {
        std::fprintf(stderr, "[ONI DRIFT ERR] Failed to create listen socket\n");
        return 1;
    }
    int reuse = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&reuse, sizeof(reuse));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)opt.port);
    if (opt.host.empty() || opt.host == "0.0.0.0" || opt.host == "*") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
#ifdef _WIN32
        unsigned long ip = inet_addr(opt.host.c_str());
        addr.sin_addr.s_addr = (ip == INADDR_NONE) ? INADDR_ANY : ip;
#else
        if (inet_pton(AF_INET, opt.host.c_str(), &addr.sin_addr) != 1) {
            addr.sin_addr.s_addr = INADDR_ANY;
        }
#endif
    }

    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(srv, 32) != 0) {
        std::fprintf(stderr, "[ONI DRIFT ERR] Failed to bind %s:%d\n", opt.host.c_str(), opt.port);
        oro_close_sock(srv);
        return 1;
    }

    std::printf("[ONI DRIFT] Live on http://%s:%d (OROCHI Studio + OTLP /v1/{logs,traces,metrics} + Dual-Brain Triage)\n",
                opt.host.c_str(), opt.port);
    std::printf("[ONI DRIFT]   LEFT  (Reasoning): %s (%.2f GiB)\n", eng.left_label().c_str(), eng.left_vram_gib());
    std::printf("[ONI DRIFT]   RIGHT (Coding):    %s (%.2f GiB)\n", eng.right_label().c_str(), eng.right_vram_gib());
    std::printf("[ONI DRIFT]   VRAM: %.2f / %.2f GiB · max_ctx %d · 0%% CUDA\n",
                eng.total_vram_gib(), eng.hw_vram_gib(), eng.max_ctx());
    std::fflush(stdout);

    detail::DriftJobState job;
    job.max_rounds = opt.default_rounds;
    detail::TriageJobState triage_job;
    orochi::telemetry::TelemetryStore store;
    orochi::telemetry::ConnectorTracker connectors;
    std::mutex store_mu;
    std::mutex eng_mu;
    std::thread worker;
    std::thread triage_worker;
    std::atomic<uint64_t> cmpl_seq{0};

    auto send_http = [](oro_sock_t cfd, const char* status, const char* ctype, const std::string& body) {
        std::string hdr = std::string("HTTP/1.1 ") + status +
            "\r\nContent-Type: " + ctype +
            "\r\nAccess-Control-Allow-Origin: *" +
            "\r\nCache-Control: no-store" +
            "\r\nContent-Length: " + std::to_string(body.size()) +
            "\r\nConnection: close\r\n\r\n";
        if (send_all(cfd, hdr.data(), hdr.size()) && !body.empty()) {
            send_all(cfd, body.data(), body.size());
        }
    };
    auto send_json = [&](oro_sock_t cfd, const std::string& body, const char* status = "200 OK") {
        send_http(cfd, status, "application/json; charset=utf-8", body);
    };

    while (true) {
        oro_sock_t cfd = accept(srv, nullptr, nullptr);
        if (cfd == ORO_INVALID_SOCK) continue;

#ifdef _WIN32
        DWORD rcv_ms = 30000;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, (const char*)&rcv_ms, sizeof(rcv_ms));
#else
        timeval tv{};
        tv.tv_sec = 30;
        tv.tv_usec = 0;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tv, sizeof(tv));
#endif

        std::string req;
        char buf[32768];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos && req.size() < 65536) {
            auto n = recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            hdr_end = req.find("\r\n\r\n");
        }
        if (req.empty()) {
            oro_close_sock(cfd);
            continue;
        }

        // Parse request line: METHOD PATH?QUERY HTTP/1.x
        size_t line_end = req.find("\r\n");
        std::string req_line = (line_end == std::string::npos) ? req : req.substr(0, line_end);
        std::string method, path, raw_query;
        {
            size_t sp1 = req_line.find(' ');
            if (sp1 != std::string::npos) {
                method = req_line.substr(0, sp1);
                size_t sp2 = req_line.find(' ', sp1 + 1);
                if (sp2 != std::string::npos) {
                    path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
                }
            }
            size_t qpos = path.find('?');
            if (qpos != std::string::npos) {
                raw_query = path.substr(qpos + 1);
                path.resize(qpos);
            }
        }
        auto qp = detail::parse_query_params(raw_query);

        // Read full body according to Content-Length (capped at 64 MiB for massive OTLP/log uploads)
        std::string body;
        std::string content_type;
        if (hdr_end != std::string::npos) {
            std::string hdrs_low = req.substr(0, hdr_end);
            for (char& ch : hdrs_low) {
                if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
            }
            size_t ctp = hdrs_low.find("content-type:");
            if (ctp != std::string::npos) {
                size_t vs = ctp + 13;
                while (vs < hdrs_low.size() && (hdrs_low[vs] == ' ' || hdrs_low[vs] == '\t')) ++vs;
                size_t ve = hdrs_low.find("\r\n", vs);
                content_type = hdrs_low.substr(vs, (ve == std::string::npos) ? std::string::npos : (ve - vs));
            }
            size_t clp = hdrs_low.find("content-length:");
            if (clp != std::string::npos) {
                size_t cl = (size_t)std::strtoull(hdrs_low.c_str() + clp + 15, nullptr, 10);
                cl = std::min<size_t>(cl, 64ULL * 1024ULL * 1024ULL);
                if (hdr_end + 4 + cl > req.capacity()) {
                    req.reserve(hdr_end + 4 + cl);
                }
                while (req.size() < hdr_end + 4 + cl) {
                    auto m = recv(cfd, buf, sizeof(buf), 0);
                    if (m <= 0) break;
                    req.append(buf, (size_t)m);
                }
                body = req.substr(hdr_end + 4, std::min(cl, req.size() - (hdr_end + 4)));
            } else {
                body = req.substr(hdr_end + 4);
            }
        }

        if (method == "OPTIONS") {
            std::string r =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
                "Access-Control-Allow-Headers: *\r\n"
                "Connection: close\r\n\r\n";
            send_all(cfd, r.data(), r.size());
        } else if (method == "GET" && (path == "/" || path == "/index.html")) {
            std::string html(OROCHI_STUDIO_HTML);
            send_http(cfd, "200 OK", "text/html; charset=utf-8", html);
        } else if (method == "GET" && (path == "/legacy" || path == "/drift-legacy")) {
            std::string html(ONI_DRIFT_UI_HTML);
            send_http(cfd, "200 OK", "text/html; charset=utf-8", html);
        } else if (method == "GET" && path == "/health") {
            const std::string gpu_name = !eng.left_eng.gpu_name.empty() ? eng.left_eng.gpu_name : eng.right_eng.gpu_name;
            std::string h = "{\"status\":\"ok\",\"engine\":\"oni-drift\",\"left_model\":\"" +
                json_escape(eng.left_label()) + "\",\"right_model\":\"" +
                json_escape(eng.right_label()) + "\",\"left_vram_gib\":" +
                detail::fmt_num(eng.left_vram_gib(), 2) + ",\"right_vram_gib\":" +
                detail::fmt_num(eng.right_vram_gib(), 2) + ",\"total_vram_gib\":" +
                detail::fmt_num(eng.total_vram_gib(), 2) + ",\"hw_vram_gib\":" +
                detail::fmt_num(eng.hw_vram_gib(), 2) + ",\"max_ctx\":" +
                std::to_string(eng.max_ctx()) + ",\"cuda_pct\":0" +
                ",\"telemetry_enabled\":true,\"dual_brain\":true,\"gpu_name\":\"" +
                json_escape(gpu_name) + "\"}";
            send_json(cfd, h);
        } else if (method == "GET" && path == "/v1/models") {
            std::string m = "{\"object\":\"list\",\"data\":[{\"id\":\"oni-drift\",\"object\":\"model\",\"owned_by\":\"orochi\"}]}";
            send_json(cfd, m);
        } else if (method == "POST" && path == "/v1/logs") {
            orochi::telemetry::IngestStats st;
            {
                std::lock_guard<std::mutex> slk(store_mu);
                st = store.ingest_otlp_logs(body, "otlp-logs");
                if (st.ok) {
                    connectors.record_ingest("otlp", "/v1/logs", st.lines, 0, 0, 0, 0);
                } else {
                    connectors.record_error("otlp", "/v1/logs", st.error_message);
                }
            }
            std::string r = "{\"ok\":" + std::string(st.ok ? "true" : "false") +
                            ",\"lines\":" + std::to_string(st.lines) +
                            ",\"errors\":" + std::to_string(st.errors) +
                            ",\"sha256\":\"" + json_escape(st.sha256) +
                            "\",\"error\":\"" + json_escape(st.error_message) + "\"}";
            send_json(cfd, r, st.ok ? "200 OK" : "400 Bad Request");
        } else if (method == "POST" && path == "/v1/traces") {
            orochi::telemetry::IngestStats st;
            {
                std::lock_guard<std::mutex> slk(store_mu);
                st = store.ingest_otlp_traces(body, "otlp-traces");
                if (st.ok) {
                    connectors.record_ingest("otlp", "/v1/traces", st.lines, st.traces, st.spans, 0, 0);
                } else {
                    connectors.record_error("otlp", "/v1/traces", st.error_message);
                }
            }
            std::string r = "{\"ok\":" + std::string(st.ok ? "true" : "false") +
                            ",\"traces\":" + std::to_string(st.traces) +
                            ",\"spans\":" + std::to_string(st.spans) +
                            ",\"errors\":" + std::to_string(st.errors) +
                            ",\"sha256\":\"" + json_escape(st.sha256) +
                            "\",\"error\":\"" + json_escape(st.error_message) + "\"}";
            send_json(cfd, r, st.ok ? "200 OK" : "400 Bad Request");
        } else if (method == "POST" && path == "/v1/metrics") {
            orochi::telemetry::IngestStats st;
            {
                std::lock_guard<std::mutex> slk(store_mu);
                st = store.ingest_otlp_metrics(body, "otlp-metrics");
                if (st.ok) {
                    connectors.record_ingest("otlp", "/v1/metrics", st.lines, 0, 0, st.metrics, 0);
                } else {
                    connectors.record_error("otlp", "/v1/metrics", st.error_message);
                }
            }
            std::string r = "{\"ok\":" + std::string(st.ok ? "true" : "false") +
                            ",\"metrics\":" + std::to_string(st.metrics) +
                            ",\"sha256\":\"" + json_escape(st.sha256) +
                            "\",\"error\":\"" + json_escape(st.error_message) + "\"}";
            send_json(cfd, r, st.ok ? "200 OK" : "400 Bad Request");
        } else if (method == "POST" && (path == "/api/telemetry/webhook/grafana" || path == "/api/telemetry/webhook/alertmanager")) {
            orochi::telemetry::IngestStats st;
            {
                std::lock_guard<std::mutex> slk(store_mu);
                st = store.ingest_grafana_webhook(body);
                if (st.ok) {
                    connectors.record_ingest("grafana", path, st.lines, 0, 0, st.metrics, st.alerts);
                } else {
                    connectors.record_error("grafana", path, st.error_message);
                }
            }
            std::string r = "{\"ok\":" + std::string(st.ok ? "true" : "false") +
                            ",\"alerts\":" + std::to_string(st.alerts) +
                            ",\"lines\":" + std::to_string(st.lines) +
                            ",\"errors\":" + std::to_string(st.errors) +
                            ",\"sha256\":\"" + json_escape(st.sha256) +
                            "\",\"error\":\"" + json_escape(st.error_message) + "\"}";
            send_json(cfd, r, st.ok ? "200 OK" : "400 Bad Request");
        } else if (method == "POST" && path == "/api/telemetry/connect/grafana") {
            orochi::telemetry::GrafanaConnectReq greq;
            detail::json_get_string(body, "url", greq.url);
            detail::json_get_string(body, "token", greq.token);
            detail::json_get_string(body, "basic_auth", greq.basic_auth);
            detail::json_get_string(body, "logql", greq.logql);
            detail::json_get_string(body, "promql", greq.promql);
            detail::json_get_int(body, "limit", greq.limit);
            detail::json_get_int(body, "lookback_minutes", greq.lookback_minutes);
            detail::json_get_bool(body, "verify_tls", greq.verify_tls);

            orochi::telemetry::GrafanaConnectResult gres;
            {
                std::lock_guard<std::mutex> slk(store_mu);
                gres = orochi::telemetry::connect_grafana(store, greq);
                if (gres.ok) {
                    connectors.record_ingest("grafana", greq.url, gres.lines, gres.traces, gres.spans,
                                             gres.metrics, 0, &gres.datasources, gres.error);
                } else {
                    connectors.record_error("grafana", greq.url, gres.error);
                }
            }
            send_json(cfd, gres.to_json(), gres.ok ? "200 OK" : "400 Bad Request");
        } else if (method == "POST" && path == "/api/telemetry/connect/prometheus") {
            orochi::telemetry::PrometheusConnectReq preq;
            detail::json_get_string(body, "url", preq.url);
            detail::json_get_string(body, "query", preq.query);
            detail::json_get_string(body, "mode", preq.mode);
            detail::json_get_string(body, "token", preq.token);
            detail::json_get_string(body, "basic_auth", preq.basic_auth);
            detail::json_get_int(body, "lookback_minutes", preq.lookback_minutes);
            detail::json_get_int(body, "step_seconds", preq.step_seconds);
            detail::json_get_bool(body, "verify_tls", preq.verify_tls);

            orochi::telemetry::PrometheusConnectResult pres;
            {
                std::lock_guard<std::mutex> slk(store_mu);
                pres = orochi::telemetry::connect_prometheus(store, preq);
                if (pres.ok) {
                    connectors.record_ingest("prometheus", preq.url, pres.stats.lines, 0, 0, pres.stats.metrics, 0);
                } else {
                    connectors.record_error("prometheus", preq.url, pres.error);
                }
            }
            send_json(cfd, pres.to_json(), pres.ok ? "200 OK" : "400 Bad Request");
        } else if (method == "POST" && path == "/api/telemetry/connect/elasticsearch") {
            orochi::telemetry::ElasticsearchConnectReq ereq;
            detail::json_get_string(body, "url", ereq.url);
            detail::json_get_string(body, "index", ereq.index);
            detail::json_get_string(body, "token", ereq.token);
            detail::json_get_string(body, "basic_auth", ereq.basic_auth);
            detail::json_get_string(body, "query", ereq.query);
            detail::json_get_int(body, "size", ereq.size);
            detail::json_get_bool(body, "verify_tls", ereq.verify_tls);

            orochi::telemetry::ElasticsearchConnectResult eres;
            {
                std::lock_guard<std::mutex> slk(store_mu);
                eres = orochi::telemetry::connect_elasticsearch(store, ereq);
                if (eres.ok) {
                    connectors.record_ingest("elasticsearch", ereq.url + "/" + ereq.index,
                                             eres.stats.lines, 0, 0, 0, 0);
                } else {
                    connectors.record_error("elasticsearch", ereq.url, eres.error);
                }
            }
            send_json(cfd, eres.to_json(), eres.ok ? "200 OK" : "400 Bad Request");
        } else if (method == "POST" && path == "/api/telemetry/connect/containers") {
            orochi::telemetry::ContainersConnectReq creq;
            detail::json_get_string(body, "runtime", creq.runtime);
            detail::json_get_string(body, "target", creq.target);
            detail::json_get_int(body, "lines", creq.lines);

            orochi::telemetry::ContainersConnectResult cres;
            {
                std::lock_guard<std::mutex> slk(store_mu);
                cres = orochi::telemetry::connect_containers(store, creq);
                if (cres.ok) {
                    connectors.record_ingest("containers", cres.runtime + ":" + cres.target,
                                             cres.stats.lines, 0, 0, 0, 0);
                } else {
                    connectors.record_error("containers", creq.runtime, cres.error);
                }
            }
            send_json(cfd, cres.to_json(), "200 OK");
        } else if (method == "POST" && path == "/api/telemetry/ingest/raw") {
            std::string src_label = detail::qp_str(qp, "source", "raw.log");
            std::string content;
            bool parsed_json = false;
            const bool is_json_ct = (content_type.find("application/json") != std::string::npos);
            size_t nb = 0;
            while (nb < body.size() && (body[nb] == ' ' || body[nb] == '\t' || body[nb] == '\r' || body[nb] == '\n')) ++nb;
            if (is_json_ct || (nb < body.size() && body[nb] == '{')) {
                std::string j_content;
                if (detail::json_get_string(body, "content", j_content)) {
                    parsed_json = true;
                    content = std::move(j_content);
                    std::string j_src;
                    if (detail::json_get_string(body, "source", j_src) && !j_src.empty()) {
                        src_label = j_src;
                    }
                }
            }
            if (!parsed_json) {
                content = body;
            }
            if (content.empty()) {
                send_json(cfd, "{\"ok\":false,\"error\":\"content is required\"}", "400 Bad Request");
                oro_close_sock(cfd);
                continue;
            }
            orochi::telemetry::IngestStats st;
            {
                std::lock_guard<std::mutex> slk(store_mu);
                st = store.ingest_raw_logs(content, src_label);
                if (st.ok) {
                    connectors.record_ingest("raw_logs", st.source_label, st.lines, 0, 0, 0, 0);
                } else {
                    connectors.record_error("raw_logs", src_label, st.error_message);
                }
            }
            std::string r = "{\"ok\":" + std::string(st.ok ? "true" : "false") +
                            ",\"connector\":\"raw_logs\",\"source\":\"" + json_escape(st.source_label) +
                            "\",\"lines\":" + std::to_string(st.lines) +
                            ",\"errors\":" + std::to_string(st.errors) +
                            ",\"warnings\":" + std::to_string(st.warnings) +
                            ",\"bytes\":" + std::to_string(st.bytes) +
                            ",\"sha256\":\"" + json_escape(st.sha256) +
                            "\",\"error\":\"" + json_escape(st.error_message) + "\"}";
            send_json(cfd, r, st.ok ? "200 OK" : "400 Bad Request");
        } else if (method == "POST" && path == "/api/telemetry/ingest/file") {
            std::string fpath;
            detail::json_get_string(body, "path", fpath);
            if (fpath.empty()) {
                send_json(cfd, "{\"ok\":false,\"error\":\"path is required\"}", "400 Bad Request");
                oro_close_sock(cfd);
                continue;
            }
            orochi::telemetry::PathIngestResult ires;
            {
                std::lock_guard<std::mutex> slk(store_mu);
                ires = orochi::telemetry::ingest_path_or_bundle(store, fpath);
                const std::string cid = ires.connector.empty() ? "raw_logs" : ires.connector;
                if (ires.ok) {
                    connectors.record_ingest(cid, fpath, ires.lines, ires.traces, ires.spans, ires.metrics, 0);
                } else {
                    connectors.record_error(cid, fpath, ires.error);
                }
            }
            send_json(cfd, ires.to_json(), ires.ok ? "200 OK" : "400 Bad Request");
        } else if (method == "GET" && path == "/api/telemetry/datasets") {
            send_json(cfd, orochi::telemetry::scan_staged_datasets_json());
        } else if (method == "GET" && path == "/api/telemetry/summary") {
            std::string sum, cjson;
            bool pii_on = true;
            {
                std::lock_guard<std::mutex> slk(store_mu);
                sum = store.summary_json();
                pii_on = store.mask_pii_enabled;
                cjson = connectors.to_json();
            }
            if (!sum.empty() && sum.back() == '}') {
                sum.pop_back();
                sum += ",\"pii_mask_enabled\":";
                sum += pii_on ? "true" : "false";
                sum += ",\"connectors\":";
                sum += cjson;
                sum += "}";
            }
            send_json(cfd, sum);
        } else if (method == "GET" && path == "/api/telemetry/sources") {
            send_json(cfd, store.sources_json());
        } else if (method == "GET" && path == "/api/telemetry/clusters") {
            const size_t limit = detail::qp_size(qp, "limit", 50, 1, 500);
            const std::string sev = detail::qp_str(qp, "severity");
            const std::string q = detail::qp_str(qp, "q");
            send_json(cfd, store.clusters_json(limit, sev, q));
        } else if (method == "GET" && path == "/api/telemetry/traces") {
            const size_t limit = detail::qp_size(qp, "limit", 50, 1, 500);
            const bool err_only = detail::qp_bool(qp, "errors_only", false);
            send_json(cfd, store.traces_json(limit, err_only));
        } else if (method == "GET" && path == "/api/telemetry/trace") {
            const std::string tid = detail::qp_str(qp, "id");
            if (tid.empty()) {
                send_json(cfd, "{\"error\":\"id query param is required\"}", "400 Bad Request");
            } else {
                send_json(cfd, store.trace_detail_json(tid));
            }
        } else if (method == "GET" && path == "/api/telemetry/lines") {
            const std::string src = detail::qp_str(qp, "source");
            const uint64_t start = detail::qp_u64(qp, "start", 1);
            const size_t count = detail::qp_size(qp, "count", 100, 1, 2000);
            send_json(cfd, store.lines_json(src, start, count));
        } else if (method == "GET" && path == "/api/telemetry/metrics") {
            const size_t limit = detail::qp_size(qp, "limit", 100, 1, 1000);
            send_json(cfd, store.metrics_json(limit));
        } else if (method == "GET" && path == "/api/telemetry/alerts") {
            const size_t limit = detail::qp_size(qp, "limit", 50, 1, 500);
            const bool firing_only = detail::qp_bool(qp, "firing_only", false);
            send_json(cfd, store.alerts_json(limit, firing_only));
        } else if (method == "POST" && path == "/api/telemetry/settings") {
            bool mp = true;
            bool mipv4 = false;
            bool has_mp = detail::json_get_bool(body, "mask_pii", mp);
            bool has_ip = detail::json_get_bool(body, "mask_ipv4", mipv4);
            bool cur_mp = true;
            bool cur_ip = false;
            {
                std::lock_guard<std::mutex> slk(store_mu);
                if (has_mp) store.mask_pii_enabled = mp;
                if (has_ip) store.mask_ipv4_enabled = mipv4;
                cur_mp = store.mask_pii_enabled;
                cur_ip = store.mask_ipv4_enabled;
            }
            std::string r = "{\"ok\":true,\"mask_pii\":" + std::string(cur_mp ? "true" : "false") +
                            ",\"pii_mask_enabled\":" + std::string(cur_mp ? "true" : "false") +
                            ",\"mask_ipv4\":" + std::string(cur_ip ? "true" : "false") + "}";
            send_json(cfd, r);
        } else if (method == "POST" && path == "/api/telemetry/clear") {
            {
                std::lock_guard<std::mutex> slk(store_mu);
                store.clear();
                connectors.reset();
            }
            send_json(cfd, "{\"ok\":true}");
        } else if (method == "POST" && path == "/api/telemetry/triage/stop") {
            triage_job.cancel_req.store(true);
            send_json(cfd, "{\"ok\":true}");
        } else if (method == "GET" && path == "/api/telemetry/triage/poll") {
            std::lock_guard<std::mutex> lk(triage_job.mu);
            double live_wall_ms = triage_job.wall_ms;
            if (triage_job.running) {
                live_wall_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - triage_job.t_start).count();
            }
            std::string resp;
            resp.reserve(1024 + triage_job.left_reasoning.size() + triage_job.right_answer.size() +
                         triage_job.evidence_preview.size() + triage_job.verified_citations_array_json.size());
            resp += "{\"job_id\":";
            resp += std::to_string(triage_job.job_id);
            resp += ",\"running\":";
            resp += triage_job.running ? "true" : "false";
            resp += ",\"done\":";
            resp += triage_job.done ? "true" : "false";
            resp += ",\"phase\":\"";
            resp += json_escape(triage_job.phase);
            resp += "\",\"active_hemisphere\":\"";
            resp += json_escape(triage_job.active_hemisphere);
            resp += "\",\"left_reasoning\":\"";
            resp += json_escape(triage_job.left_reasoning);
            resp += "\",\"right_answer\":\"";
            resp += json_escape(triage_job.right_answer);
            resp += "\",\"evidence_preview\":\"";
            resp += json_escape(triage_job.evidence_preview);
            resp += "\",\"evidence_sha256\":\"";
            resp += json_escape(triage_job.evidence_sha256);
            resp += "\",\"audit_receipt_sha256\":\"";
            resp += json_escape(triage_job.audit_receipt_sha256);
            resp += "\",\"citations_total\":";
            resp += std::to_string(triage_job.citations_total);
            resp += ",\"citations_verified\":";
            resp += std::to_string(triage_job.citations_verified);
            resp += ",\"verified_citations\":";
            resp += triage_job.verified_citations_array_json.empty() ? "[]" : triage_job.verified_citations_array_json;
            resp += ",\"citation_audit\":";
            resp += triage_job.citation_audit_json.empty() ? "{}" : triage_job.citation_audit_json;
            resp += ",\"left_tps\":";
            resp += detail::fmt_num(triage_job.left_tps, 2);
            resp += ",\"right_tps\":";
            resp += detail::fmt_num(triage_job.right_tps, 2);
            resp += ",\"wall_ms\":";
            resp += detail::fmt_num(live_wall_ms, 1);
            resp += ",\"error\":\"";
            resp += json_escape(triage_job.error);
            resp += "\"}";
            send_json(cfd, resp);
        } else if (method == "POST" && path == "/api/telemetry/triage/start") {
            std::string query;
            detail::json_get_string(body, "query", query);
            bool mask_pii = true;
            {
                std::lock_guard<std::mutex> slk(store_mu);
                mask_pii = store.mask_pii_enabled;
            }
            detail::json_get_bool(body, "mask_pii", mask_pii);

            int max_ev_chars = 20000;
            if (detail::json_get_int(body, "max_evidence_chars", max_ev_chars)) {
                max_ev_chars = std::clamp(max_ev_chars, 2000, 64000);
            }
            int left_mt = 1536;
            if (detail::json_get_int(body, "left_max_tokens", left_mt)) {
                left_mt = std::clamp(left_mt, 128, eng.max_ctx());
            }
            int right_mt = 2048;
            if (detail::json_get_int(body, "right_max_tokens", right_mt)) {
                right_mt = std::clamp(right_mt, 128, eng.max_ctx());
            }
            std::string trace_id, source_filter;
            detail::json_get_string(body, "trace_id", trace_id);
            detail::json_get_string(body, "source_filter", source_filter);

            triage_job.cancel_req.store(true);
            if (triage_worker.joinable()) triage_worker.join();
            triage_job.cancel_req.store(false);

            uint64_t jid = 0;
            {
                std::lock_guard<std::mutex> lk(triage_job.mu);
                jid = ++triage_job.job_id;
                triage_job.running = true;
                triage_job.done = false;
                triage_job.phase = "Indexing";
                triage_job.active_hemisphere = "guard";
                triage_job.left_reasoning.clear();
                triage_job.right_answer.clear();
                triage_job.evidence_preview.clear();
                triage_job.evidence_sha256.clear();
                triage_job.audit_receipt_sha256.clear();
                triage_job.citations_total = 0;
                triage_job.citations_verified = 0;
                triage_job.verified_citations_array_json = "[]";
                triage_job.citation_audit_json = "{}";
                triage_job.left_tps = 0.0;
                triage_job.right_tps = 0.0;
                triage_job.wall_ms = 0.0;
                triage_job.error.clear();
                triage_job.t_start = std::chrono::steady_clock::now();
            }

            triage_worker = std::thread([&, query, mask_pii, max_ev_chars, left_mt, right_mt, trace_id, source_filter]() {
                try {
                    orochi::telemetry::TriageRequest treq{};
                    treq.user_query = query;
                    treq.mask_pii = mask_pii;
                    treq.max_evidence_chars = static_cast<size_t>(max_ev_chars);
                    treq.left_max_tokens = left_mt;
                    treq.right_max_tokens = right_mt;
                    treq.left_temp = opt.left_temp;
                    treq.right_temp = opt.right_temp;
                    treq.trace_id_focus = trace_id;
                    treq.source_filter = source_filter;
                    treq.cancel_req = &triage_job.cancel_req;
                    treq.on_event = [&](const orochi::telemetry::TriageEvent& ev) {
                        std::lock_guard<std::mutex> lk(triage_job.mu);
                        triage_job.phase = orochi::telemetry::triage_phase_name(ev.phase);
                        triage_job.active_hemisphere = detail::map_triage_hemisphere(ev.active_hemisphere);
                        if (!ev.left_reasoning.empty()) triage_job.left_reasoning = ev.left_reasoning;
                        if (!ev.right_answer.empty()) triage_job.right_answer = ev.right_answer;
                        if (!ev.evidence_preview.empty()) triage_job.evidence_preview = ev.evidence_preview;
                        if (!ev.evidence_sha256.empty()) triage_job.evidence_sha256 = ev.evidence_sha256;
                        if (!ev.audit_receipt_sha256.empty()) triage_job.audit_receipt_sha256 = ev.audit_receipt_sha256;
                        if (ev.citations_total > 0 || ev.phase == orochi::telemetry::TriagePhase::Verifying ||
                            ev.phase == orochi::telemetry::TriagePhase::Complete) {
                            triage_job.citations_total = ev.citations_total;
                            triage_job.citations_verified = ev.citations_verified;
                        }
                        if (!ev.verified_citations_json.empty()) {
                            triage_job.citation_audit_json = ev.verified_citations_json;
                            triage_job.verified_citations_array_json =
                                detail::extract_resolved_array_json(ev.verified_citations_json);
                        }
                        if (ev.left_tps > 0.0) triage_job.left_tps = ev.left_tps;
                        if (ev.right_tps > 0.0) triage_job.right_tps = ev.right_tps;
                        if (ev.wall_ms > 0.0) triage_job.wall_ms = ev.wall_ms;
                        if (!ev.error_message.empty()) triage_job.error = ev.error_message;
                    };

                    orochi::telemetry::TriageResponse tresp;
                    {
                        std::lock_guard<std::mutex> elk(eng_mu);
                        tresp = orochi::telemetry::execute_triage(store, eng, treq);
                    }

                    std::lock_guard<std::mutex> lk(triage_job.mu);
                    triage_job.phase = orochi::telemetry::triage_phase_name(tresp.phase);
                    triage_job.active_hemisphere.clear();
                    if (!tresp.left_reasoning.empty()) triage_job.left_reasoning = tresp.left_reasoning;
                    if (!tresp.right_answer.empty()) triage_job.right_answer = tresp.right_answer;
                    if (!tresp.evidence_preview.empty()) triage_job.evidence_preview = tresp.evidence_preview;
                    if (!tresp.evidence_sha256.empty()) triage_job.evidence_sha256 = tresp.evidence_sha256;
                    if (!tresp.audit_receipt_sha256.empty()) triage_job.audit_receipt_sha256 = tresp.audit_receipt_sha256;
                    triage_job.citations_total = tresp.citations_total;
                    triage_job.citations_verified = tresp.citations_verified;
                    if (!tresp.verified_citations_json.empty()) {
                        triage_job.citation_audit_json = tresp.verified_citations_json;
                        triage_job.verified_citations_array_json =
                            detail::extract_resolved_array_json(tresp.verified_citations_json);
                    }
                    if (tresp.left_tps > 0.0) triage_job.left_tps = tresp.left_tps;
                    if (tresp.right_tps > 0.0) triage_job.right_tps = tresp.right_tps;
                    triage_job.wall_ms = (tresp.wall_ms > 0.0)
                        ? tresp.wall_ms
                        : std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - triage_job.t_start).count();
                    if (!tresp.error_message.empty()) triage_job.error = tresp.error_message;
                    triage_job.running = false;
                    triage_job.done = true;
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lk(triage_job.mu);
                    triage_job.error = e.what();
                    triage_job.phase = "Error";
                    triage_job.active_hemisphere.clear();
                    triage_job.running = false;
                    triage_job.done = true;
                } catch (...) {
                    std::lock_guard<std::mutex> lk(triage_job.mu);
                    triage_job.error = "Unexpected internal error during dual-brain triage.";
                    triage_job.phase = "Error";
                    triage_job.active_hemisphere.clear();
                    triage_job.running = false;
                    triage_job.done = true;
                }
            });

            send_json(cfd, "{\"ok\":true,\"job_id\":" + std::to_string(jid) + "}");
        } else if (method == "POST" && path == "/api/drift/stop") {
            job.cancel_req.store(true);
            send_json(cfd, "{\"ok\":true}");
        } else if (method == "POST" && path == "/api/drift/reset") {
            job.cancel_req.store(true);
            if (worker.joinable()) worker.join();
            {
                std::lock_guard<std::mutex> elk(eng_mu);
                eng.reset_all();
            }
            {
                std::lock_guard<std::mutex> lk(job.mu);
                job.running = false;
                job.done = false;
                job.phase = DriftPhase::Idle;
                job.active_hemisphere.clear();
                job.left_text.clear();
                job.right_text.clear();
                job.final_answer.clear();
                job.blueprint_text.clear();
                job.audit_notes.clear();
                job.verify_badge.clear();
                job.compiled_ok = false;
                job.tests_ok = false;
                job.tests_passed = 0;
                job.tests_failed = 0;
                job.left_tps = 0.0;
                job.right_tps = 0.0;
                job.round = 0;
                job.max_rounds = opt.default_rounds;
                job.wall_ms = 0.0;
                job.error.clear();
                job.trace.clear();
            }
            send_json(cfd, "{\"ok\":true}");
        } else if (method == "GET" && path == "/api/drift/poll") {
            std::lock_guard<std::mutex> lk(job.mu);
            double live_wall_ms = job.wall_ms;
            if (job.running) {
                live_wall_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - job.t_start).count();
            }
            std::string resp;
            resp.reserve(512 + job.left_text.size() + job.right_text.size() +
                         job.final_answer.size() + job.blueprint_text.size() + job.audit_notes.size());
            resp += "{\"job_id\":";
            resp += std::to_string(job.job_id);
            resp += ",\"running\":";
            resp += job.running ? "true" : "false";
            resp += ",\"phase\":\"";
            resp += json_escape(drift_phase_name(job.phase));
            resp += "\",\"active_hemisphere\":\"";
            resp += json_escape(job.active_hemisphere);
            resp += "\",\"left_text\":\"";
            resp += json_escape(job.left_text);
            resp += "\",\"right_text\":\"";
            resp += json_escape(job.right_text);
            resp += "\",\"final_answer\":\"";
            resp += json_escape(job.final_answer);
            resp += "\",\"blueprint_text\":\"";
            resp += json_escape(job.blueprint_text);
            resp += "\",\"audit_notes\":\"";
            resp += json_escape(job.audit_notes);
            resp += "\",\"verify_badge\":\"";
            resp += json_escape(job.verify_badge);
            resp += "\",\"compiled_ok\":";
            resp += job.compiled_ok ? "true" : "false";
            resp += ",\"tests_ok\":";
            resp += job.tests_ok ? "true" : "false";
            resp += ",\"tests_passed\":";
            resp += std::to_string(job.tests_passed);
            resp += ",\"tests_failed\":";
            resp += std::to_string(job.tests_failed);
            resp += ",\"left_tps\":";
            resp += detail::fmt_num(job.left_tps, 2);
            resp += ",\"right_tps\":";
            resp += detail::fmt_num(job.right_tps, 2);
            resp += ",\"round\":";
            resp += std::to_string(job.round);
            resp += ",\"max_rounds\":";
            resp += std::to_string(job.max_rounds);
            resp += ",\"wall_ms\":";
            resp += detail::fmt_num(live_wall_ms, 1);
            resp += ",\"done\":";
            resp += job.done ? "true" : "false";
            resp += ",\"error\":\"";
            resp += json_escape(job.error);
            resp += "\",\"trace\":[";
            for (size_t ti = 0; ti < job.trace.size(); ++ti) {
                const auto& st = job.trace[ti];
                if (ti > 0) resp += ",";
                resp += "{\"phase\":\"";
                resp += json_escape(drift_phase_name(st.phase));
                resp += "\",\"hemisphere\":\"";
                resp += json_escape(st.hemisphere);
                resp += "\",\"round\":";
                resp += std::to_string(st.round);
                resp += ",\"prompt_tokens\":";
                resp += std::to_string(st.prompt_tokens);
                resp += ",\"gen_tokens\":";
                resp += std::to_string(st.gen_tokens);
                resp += ",\"prefill_tps\":";
                resp += detail::fmt_num(st.prefill_tps, 2);
                resp += ",\"decode_tps\":";
                resp += detail::fmt_num(st.decode_tps, 2);
                resp += ",\"wall_ms\":";
                resp += detail::fmt_num(st.wall_ms, 1);
                resp += ",\"summary\":\"";
                resp += json_escape(st.summary);
                resp += "\"}";
            }
            resp += "]}";
            send_json(cfd, resp);
        } else if (method == "POST" && path == "/api/drift/start") {
            std::string prompt;
            if (!detail::json_get_string(body, "prompt", prompt) || prompt.empty()) {
                auto msgs = parse_messages(body);
                prompt = detail::build_prompt_from_messages(msgs);
            }
            if (prompt.empty()) {
                send_json(cfd, "{\"ok\":false,\"error\":\"prompt is required\"}", "400 Bad Request");
                oro_close_sock(cfd);
                continue;
            }

            DriftMode mode = opt.default_mode;
            std::string mode_str;
            if (detail::json_get_string(body, "mode", mode_str) && !mode_str.empty()) {
                mode = parse_drift_mode(mode_str);
            }

            int rounds = opt.default_rounds;
            if (detail::json_get_int(body, "max_sync_rounds", rounds)) {
                rounds = std::clamp(rounds, 0, 10);
            }

            int left_mt = opt.left_max_tokens;
            int right_mt = opt.right_max_tokens;
            if (detail::json_get_int(body, "left_max_tokens", left_mt)) left_mt = std::clamp(left_mt, 64, eng.max_ctx());
            if (detail::json_get_int(body, "right_max_tokens", right_mt)) right_mt = std::clamp(right_mt, 64, eng.max_ctx());

            double lt = opt.left_temp, rt = opt.right_temp;
            if (detail::json_get_double(body, "left_temp", lt)) lt = std::clamp(lt, 0.0, 2.0);
            if (detail::json_get_double(body, "right_temp", rt)) rt = std::clamp(rt, 0.0, 2.0);

            bool enable_verify = opt.enable_verify;
            detail::json_get_bool(body, "enable_verify", enable_verify);

            // Cancel and join any previous background drift cleanly.
            job.cancel_req.store(true);
            if (worker.joinable()) worker.join();
            job.cancel_req.store(false);

            uint64_t jid = 0;
            {
                std::lock_guard<std::mutex> lk(job.mu);
                jid = ++job.job_id;
                job.running = true;
                job.done = false;
                job.phase = (mode == DriftMode::RightOnly) ? DriftPhase::Synthesis : DriftPhase::Blueprint;
                job.active_hemisphere = (mode == DriftMode::RightOnly) ? "right" : "left";
                job.left_text.clear();
                job.right_text.clear();
                job.final_answer.clear();
                job.blueprint_text.clear();
                job.audit_notes.clear();
                job.verify_badge.clear();
                job.compiled_ok = false;
                job.tests_ok = false;
                job.tests_passed = 0;
                job.tests_failed = 0;
                job.left_tps = 0.0;
                job.right_tps = 0.0;
                job.round = 0;
                job.max_rounds = rounds;
                job.wall_ms = 0.0;
                job.error.clear();
                job.trace.clear();
                job.t_start = std::chrono::steady_clock::now();
            }

            worker = std::thread([&, prompt, mode, rounds, left_mt, right_mt, lt, rt, enable_verify]() {
                try {
                    DriftRequest dreq;
                    dreq.user_prompt = prompt;
                    dreq.mode = mode;
                    dreq.max_sync_rounds = rounds;
                    dreq.left_max_tokens = left_mt;
                    dreq.right_max_tokens = right_mt;
                    dreq.left_temp = (float)lt;
                    dreq.right_temp = (float)rt;
                    dreq.enable_verify = enable_verify;
                    dreq.cancel_req = &job.cancel_req;
                    dreq.on_event = [&](const DriftEvent& ev) {
                        std::lock_guard<std::mutex> lk(job.mu);
                        job.phase = ev.phase;
                        if (!ev.active_hemisphere.empty()) job.active_hemisphere = ev.active_hemisphere;
                        if (!ev.left_text.empty()) job.left_text = ev.left_text;
                        if (!ev.right_text.empty()) job.right_text = ev.right_text;
                        if (!ev.verify_badge.empty()) job.verify_badge = ev.verify_badge;
                        if (ev.left_tps > 0.0) job.left_tps = ev.left_tps;
                        if (ev.right_tps > 0.0) job.right_tps = ev.right_tps;
                        job.round = ev.round;
                        if (ev.max_rounds >= 0) job.max_rounds = ev.max_rounds;
                        job.wall_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - job.t_start).count();
                    };

                    DriftResponse resp;
                    {
                        std::lock_guard<std::mutex> elk(eng_mu);
                        resp = eng.execute_drift(dreq);
                    }

                    std::lock_guard<std::mutex> lk(job.mu);
                    job.final_answer = resp.final_answer;
                    if (!resp.blueprint_text.empty()) {
                        job.blueprint_text = resp.blueprint_text;
                        if (job.left_text.empty()) job.left_text = resp.blueprint_text;
                    }
                    if (!resp.audit_notes.empty()) job.audit_notes = resp.audit_notes;
                    if (!resp.final_answer.empty()) job.right_text = resp.final_answer;
                    if (!resp.verify_badge.empty()) job.verify_badge = resp.verify_badge;
                    job.compiled_ok = resp.compiled_ok;
                    job.tests_ok = resp.tests_ok;
                    job.tests_passed = resp.tests_passed;
                    job.tests_failed = resp.tests_failed;
                    if (resp.left_avg_tps > 0.0) job.left_tps = resp.left_avg_tps;
                    if (resp.right_avg_tps > 0.0) job.right_tps = resp.right_avg_tps;
                    job.round = resp.sync_rounds_used;
                    job.wall_ms = (resp.total_wall_ms > 0.0)
                        ? resp.total_wall_ms
                        : std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - job.t_start).count();
                    job.error = resp.remaining_error;
                    job.trace = resp.trace;
                    job.phase = resp.cancelled ? DriftPhase::Cancelled : DriftPhase::Complete;
                    job.running = false;
                    job.done = true;
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lk(job.mu);
                    job.error = e.what();
                    job.phase = DriftPhase::Error;
                    job.running = false;
                    job.done = true;
                } catch (...) {
                    std::lock_guard<std::mutex> lk(job.mu);
                    job.error = "Unexpected internal error during drift execution.";
                    job.phase = DriftPhase::Error;
                    job.running = false;
                    job.done = true;
                }
            });

            send_json(cfd, "{\"ok\":true,\"job_id\":" + std::to_string(jid) + "}");
        } else if (method == "POST" && path == "/v1/chat/completions") {
            auto msgs = parse_messages(body);
            std::string prompt = detail::build_prompt_from_messages(msgs);
            if (prompt.empty()) {
                detail::json_get_string(body, "prompt", prompt);
            }
            if (prompt.empty()) {
                send_json(cfd, "{\"error\":{\"message\":\"messages or prompt is required\",\"type\":\"invalid_request_error\"}}",
                          "400 Bad Request");
                oro_close_sock(cfd);
                continue;
            }

            DriftRequest dreq;
            dreq.user_prompt = prompt;
            dreq.mode = DriftMode::FullDrift; // OpenAI endpoint defaults to FullDrift
            std::string mode_str;
            if (detail::json_get_string(body, "mode", mode_str) && !mode_str.empty()) {
                dreq.mode = parse_drift_mode(mode_str);
            }
            int rounds = opt.default_rounds;
            if (detail::json_get_int(body, "max_sync_rounds", rounds)) {
                rounds = std::clamp(rounds, 0, 10);
            }
            dreq.max_sync_rounds = rounds;
            dreq.left_max_tokens = opt.left_max_tokens;
            dreq.right_max_tokens = opt.right_max_tokens;
            int mt = 0;
            if (detail::json_get_int(body, "max_tokens", mt) ||
                detail::json_get_int(body, "max_completion_tokens", mt)) {
                dreq.right_max_tokens = std::clamp(mt, 64, eng.max_ctx());
            }
            dreq.left_temp = opt.left_temp;
            dreq.right_temp = opt.right_temp;
            double temp_v = 0.0;
            if (detail::json_get_double(body, "temperature", temp_v)) {
                float tf = (float)std::clamp(temp_v, 0.0, 2.0);
                dreq.left_temp = tf;
                dreq.right_temp = tf;
            }
            dreq.enable_verify = opt.enable_verify;
            detail::json_get_bool(body, "enable_verify", dreq.enable_verify);

            DriftResponse resp;
            {
                std::lock_guard<std::mutex> elk(eng_mu);
                resp = eng.execute_drift(dreq);
            }

            int total_ptok = 0, total_gtok = 0;
            for (const auto& s : resp.trace) {
                total_ptok += s.prompt_tokens;
                total_gtok += s.gen_tokens;
            }
            uint64_t seq = ++cmpl_seq;
            long long created = (long long)std::time(nullptr);

            std::string out;
            out.reserve(1024 + resp.final_answer.size() + resp.blueprint_text.size() + resp.audit_notes.size());
            out += "{\"id\":\"chatcmpl-onidrift-";
            out += std::to_string(seq);
            out += "\",\"object\":\"chat.completion\",\"created\":";
            out += std::to_string(created);
            out += ",\"model\":\"oni-drift\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"";
            out += json_escape(resp.final_answer);
            out += "\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":";
            out += std::to_string(total_ptok);
            out += ",\"completion_tokens\":";
            out += std::to_string(total_gtok);
            out += ",\"total_tokens\":";
            out += std::to_string(total_ptok + total_gtok);
            out += "},\"oni_drift\":{\"left_avg_tps\":";
            out += detail::fmt_num(resp.left_avg_tps, 2);
            out += ",\"right_avg_tps\":";
            out += detail::fmt_num(resp.right_avg_tps, 2);
            out += ",\"left_vram_gib\":";
            out += detail::fmt_num(resp.left_vram_gib > 0.0 ? resp.left_vram_gib : eng.left_vram_gib(), 2);
            out += ",\"right_vram_gib\":";
            out += detail::fmt_num(resp.right_vram_gib > 0.0 ? resp.right_vram_gib : eng.right_vram_gib(), 2);
            out += ",\"compiled_ok\":";
            out += resp.compiled_ok ? "true" : "false";
            out += ",\"tests_ok\":";
            out += resp.tests_ok ? "true" : "false";
            out += ",\"tests_passed\":";
            out += std::to_string(resp.tests_passed);
            out += ",\"tests_failed\":";
            out += std::to_string(resp.tests_failed);
            out += ",\"sync_rounds_used\":";
            out += std::to_string(resp.sync_rounds_used);
            out += ",\"verify_badge\":\"";
            out += json_escape(resp.verify_badge);
            out += "\",\"verify_engine\":\"";
            out += json_escape(resp.verify_engine);
            out += "\",\"remaining_error\":\"";
            out += json_escape(resp.remaining_error);
            out += "\",\"total_wall_ms\":";
            out += detail::fmt_num(resp.total_wall_ms, 1);
            out += ",\"cancelled\":";
            out += resp.cancelled ? "true" : "false";
            out += ",\"blueprint_text\":\"";
            out += json_escape(resp.blueprint_text);
            out += "\",\"audit_notes\":\"";
            out += json_escape(resp.audit_notes);
            out += "\",\"trace\":";
            out += detail::trace_to_json(resp.trace);
            out += "}}";
            send_json(cfd, out);
        } else {
            send_json(cfd, "{\"error\":\"not found\"}", "404 Not Found");
        }

        oro_close_sock(cfd);
    }

    job.cancel_req.store(true);
    triage_job.cancel_req.store(true);
    if (worker.joinable()) worker.join();
    if (triage_worker.joinable()) triage_worker.join();
    oro_close_sock(srv);
    return 0;
}

} // namespace drift
} // namespace orochi
