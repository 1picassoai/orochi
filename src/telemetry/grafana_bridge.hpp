#pragma once
// grafana_bridge.hpp — Air-Gapped / Self-Hosted Grafana, Loki, Prometheus & Tempo Bridge (ORO-11)
// Pure C++17, zero third-party libraries, cross-platform (macOS / Linux / Windows).
// Connects to self-hosted Grafana (via /api/datasources + /api/datasources/proxy/uid/<uid>/...)
// OR direct Loki / Prometheus / Tempo endpoints, ingesting results straight into TelemetryStore.

#include "telemetry_store.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace orochi::telemetry {

struct GrafanaDatasource {
    int64_t id = 0;
    std::string uid;
    std::string name;
    std::string type; // "loki", "prometheus", "tempo", "jaeger", etc.
    std::string url;
    bool is_default = false;
};

struct GrafanaConfig {
    std::string base_url;         // e.g. "http://localhost:3000" or direct Loki/Prom/Tempo URL
    std::string api_token;        // Optional Grafana Service Account / API Bearer token
    std::string basic_auth;       // Optional HTTP Basic Auth ("user:pass") passed via curl stdin config
    int timeout_sec = 20;
    bool verify_tls = true;
    std::string loki_uid;         // Optional explicit Grafana datasource UID (auto-discovered if empty)
    std::string prometheus_uid;
    std::string tempo_uid;
};

struct HttpPullResponse {
    bool ok = false;
    int http_status = 0;
    std::string body;
    std::string error_message;
};

using HttpGetFn = std::function<HttpPullResponse(const std::string& url, const std::string& bearer_token, int timeout_sec, bool verify_tls)>;

enum class GrafanaPullMode {
    GrafanaProxy,
    DirectLoki,
    DirectPrometheus,
    DirectTempo
};

struct GrafanaPullRequest {
    GrafanaConfig config;
    GrafanaPullMode mode = GrafanaPullMode::GrafanaProxy;
    std::string target = "loki"; // For GrafanaProxy: "loki", "prometheus", "tempo"
    std::string query;           // LogQL, PromQL, or Tempo TraceQL
    std::string trace_id;        // Optional direct Tempo trace ID
    bool instant_query = false;  // For Prometheus: /api/v1/query instead of /api/v1/query_range
    uint64_t start_ns = 0;       // 0 = now - lookback_minutes
    uint64_t end_ns = 0;         // 0 = now
    int lookback_minutes = 30;
    int step_seconds = 30;       // For Prometheus query_range
    int limit = 1000;            // For Loki / Tempo search
    std::string source_label;
};

struct GrafanaPullResult {
    bool ok = false;
    int http_status = 0;
    std::string resolved_url;
    std::string datasource_uid;
    std::string error_message;
    std::vector<GrafanaDatasource> datasources_found;
    IngestStats stats;

    std::string to_json() const {
        std::string out = "{\"ok\":" + std::string(ok ? "true" : "false") +
                          ",\"http_status\":" + std::to_string(http_status) +
                          ",\"datasource_uid\":\"" + json_escape_str(datasource_uid) +
                          "\",\"source_label\":\"" + json_escape_str(stats.source_label) +
                          "\",\"lines\":" + std::to_string(stats.lines) +
                          ",\"errors\":" + std::to_string(stats.errors) +
                          ",\"traces\":" + std::to_string(stats.traces) +
                          ",\"spans\":" + std::to_string(stats.spans) +
                          ",\"metrics\":" + std::to_string(stats.metrics) +
                          ",\"sha256\":\"" + json_escape_str(stats.sha256) +
                          "\",\"error\":\"" + json_escape_str(error_message) + "\"}";
        return out;
    }
};

namespace grafana_detail {

inline std::string strip_trailing_slashes(std::string s) {
    while (!s.empty() && s.back() == '/') s.pop_back();
    return s;
}

inline std::string url_encode(const std::string& s) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(s.size() * 3 / 2 + 8);
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0x0Fu]);
            out.push_back(kHex[c & 0x0Fu]);
        }
    }
    return out;
}

inline std::string sanitize_header_value(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c != '\r' && c != '\n' && c != '\0') out.push_back(c);
    }
    return out;
}

inline std::string curl_quote_config_val(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    for (char c : s) {
        if (c == '\\' || c == '"') out.push_back('\\');
        if (c != '\r' && c != '\n' && c != '\0') out.push_back(c);
    }
    out.push_back('"');
    return out;
}

// Safe HTTP/HTTPS GET via curl without invoking /bin/sh on POSIX and without leaking tokens/passwords in argv!
inline HttpPullResponse default_http_get_ex(
    const std::string& url,
    const std::string& bearer_token,
    const std::string& basic_auth,
    int timeout_sec,
    bool verify_tls,
    const std::string& accept_header = "application/json") {
    HttpPullResponse resp{};
    if (url.empty()) {
        resp.error_message = "Empty URL";
        return resp;
    }
    if (url.rfind("http://", 0) != 0 && url.rfind("https://", 0) != 0) {
        resp.error_message = "URL must start with http:// or https://";
        return resp;
    }
    if (timeout_sec <= 0) timeout_sec = 20;

    // Build curl --config stdin payload so secrets (Bearer token / Basic Auth) and URL never touch argv or shell!
    std::ostringstream cfg;
    cfg << "url = " << curl_quote_config_val(url) << "\n"
        << "silent\n"
        << "show-error\n"
        << "location\n"
        << "max-time = " << timeout_sec << "\n"
        << "connect-timeout = " << std::min(timeout_sec, 10) << "\n"
        << "header = " << curl_quote_config_val("Accept: " + sanitize_header_value(accept_header.empty() ? "*/*" : accept_header)) << "\n";
    if (!bearer_token.empty()) {
        cfg << "header = " << curl_quote_config_val("Authorization: Bearer " + sanitize_header_value(bearer_token)) << "\n";
    } else if (!basic_auth.empty()) {
        cfg << "user = " << curl_quote_config_val(sanitize_header_value(basic_auth)) << "\n";
    }
    if (!verify_tls) {
        cfg << "insecure\n";
    }
    cfg << "write-out = \"\\n__OROCHI_HTTP_CODE__:%{http_code}\"\n";
    const std::string cfg_str = cfg.str();

#ifndef _WIN32
    int in_pipe[2] = {-1, -1};
    int out_pipe[2] = {-1, -1};
    if (::pipe(in_pipe) != 0) {
        resp.error_message = "pipe() failed";
        return resp;
    }
    if (::pipe(out_pipe) != 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        resp.error_message = "pipe() failed";
        return resp;
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        resp.error_message = "fork() failed";
        return resp;
    }
    if (pid == 0) {
        // Child process: wire stdin/stdout, redirect stderr to stdout, execvp("curl") directly
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(out_pipe[1], STDERR_FILENO);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);

        char arg0[] = "curl";
        char arg1[] = "--config";
        char arg2[] = "-";
        char* argv[] = {arg0, arg1, arg2, nullptr};
        ::execvp("curl", argv);
        ::_exit(127);
    }

    // Parent process
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);

    // Write config to child stdin
    size_t written = 0;
    while (written < cfg_str.size()) {
        ssize_t w = ::write(in_pipe[1], cfg_str.data() + written, cfg_str.size() - written);
        if (w <= 0) break;
        written += static_cast<size_t>(w);
    }
    ::close(in_pipe[1]);

    std::string raw_out;
    raw_out.reserve(8192);
    char buf[8192];
    for (;;) {
        ssize_t r = ::read(out_pipe[0], buf, sizeof(buf));
        if (r <= 0) break;
        raw_out.append(buf, static_cast<size_t>(r));
        if (raw_out.size() > 64ULL * 1024 * 1024) break; // 64 MiB safety cap
    }
    ::close(out_pipe[0]);

    int status = 0;
    ::waitpid(pid, &status, 0);
    const int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#else
    // Windows: use temporary curl config file with curl.exe -K
    char tmp_path[L_tmpnam + 32];
    std::tmpnam(tmp_path);
    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        ofs.write(cfg_str.data(), static_cast<std::streamsize>(cfg_str.size()));
    }
    std::string cmd = "curl.exe --config \"" + std::string(tmp_path) + "\" 2>&1";
    FILE* fp = _popen(cmd.c_str(), "rb");
    std::string raw_out;
    int exit_code = -1;
    if (fp) {
        char buf[8192];
        size_t nread = 0;
        while ((nread = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
            raw_out.append(buf, nread);
            if (raw_out.size() > 64ULL * 1024 * 1024) break;
        }
        exit_code = _pclose(fp);
    }
    std::remove(tmp_path);
#endif

    const std::string marker = "\n__OROCHI_HTTP_CODE__:";
    size_t mp = raw_out.rfind(marker);
    if (mp != std::string::npos) {
        std::string code_str = trim_ascii(raw_out.substr(mp + marker.size()));
        resp.http_status = std::atoi(code_str.c_str());
        resp.body = raw_out.substr(0, mp);
    } else {
        resp.body = raw_out;
    }

    if (exit_code == 0 && resp.http_status >= 200 && resp.http_status < 300) {
        resp.ok = true;
    } else {
        resp.ok = false;
        if (resp.http_status > 0) {
            resp.error_message = "HTTP " + std::to_string(resp.http_status) + ": " +
                                 resp.body.substr(0, std::min<size_t>(resp.body.size(), 240));
        } else {
            resp.error_message = "curl exited with code " + std::to_string(exit_code) +
                                 (raw_out.empty() ? "" : (": " + raw_out.substr(0, 200)));
        }
    }
    return resp;
}

inline HttpPullResponse default_http_get(
    const std::string& url,
    const std::string& bearer_token,
    int timeout_sec,
    bool verify_tls) {
    return default_http_get_ex(url, bearer_token, "", timeout_sec, verify_tls, "application/json");
}

} // namespace grafana_detail

// Parse GET /api/datasources JSON array into typed GrafanaDatasource entries
inline bool parse_grafana_datasources_json(
    const std::string& json_body,
    std::vector<GrafanaDatasource>& out,
    std::string* err = nullptr) {
    JsonValue root;
    if (!JsonParser::parse(json_body, root, err) || !root.is_array()) {
        if (err && err->empty()) *err = "Expected JSON array from /api/datasources";
        return false;
    }
    out.clear();
    out.reserve(root.arr_val.size());
    for (const auto& item : root.arr_val) {
        if (!item.is_object()) continue;
        GrafanaDatasource ds{};
        if (const JsonValue* v = item.find("id")) ds.id = v->as_int64(0);
        if (const JsonValue* v = item.find("uid")) ds.uid = v->as_string();
        if (const JsonValue* v = item.find("name")) ds.name = v->as_string();
        if (const JsonValue* v = item.find("type")) ds.type = to_lower_ascii(v->as_string());
        if (const JsonValue* v = item.find("url")) ds.url = v->as_string();
        if (const JsonValue* v = item.find("isDefault")) ds.is_default = v->as_bool(false);
        if (!ds.uid.empty() || !ds.type.empty()) {
            out.push_back(std::move(ds));
        }
    }
    return true;
}

// Auto-discover datasources from self-hosted Grafana (GET /api/datasources)
inline bool discover_grafana_datasources(
    const GrafanaConfig& cfg,
    std::vector<GrafanaDatasource>& out,
    std::string* err = nullptr,
    HttpGetFn custom_get = nullptr) {
    const std::string base = grafana_detail::strip_trailing_slashes(cfg.base_url);
    if (base.empty()) {
        if (err) *err = "Grafana base_url is empty";
        return false;
    }
    HttpPullResponse res = custom_get
        ? custom_get(base + "/api/datasources", cfg.api_token, cfg.timeout_sec, cfg.verify_tls)
        : grafana_detail::default_http_get_ex(base + "/api/datasources", cfg.api_token, cfg.basic_auth, cfg.timeout_sec, cfg.verify_tls);
    if (!res.ok) {
        if (err) *err = res.error_message;
        return false;
    }
    return parse_grafana_datasources_json(res.body, out, err);
}

// Pull Loki logs, Prometheus metrics, or Tempo traces through Grafana Datasource Proxy
// (/api/datasources/proxy/uid/<uid>/...) OR directly from Loki/Prometheus/Tempo URLs,
// and ingest straight into TelemetryStore!
inline GrafanaPullResult pull_from_grafana_or_endpoint(
    TelemetryStore& store,
    const GrafanaPullRequest& req,
    HttpGetFn custom_get = nullptr) {
    GrafanaPullResult out{};
    const std::string base = grafana_detail::strip_trailing_slashes(req.config.base_url);
    if (base.empty()) {
        out.error_message = "base_url is empty";
        return out;
    }
    auto do_get = [&](const std::string& u) -> HttpPullResponse {
        if (custom_get) return custom_get(u, req.config.api_token, req.config.timeout_sec, req.config.verify_tls);
        return grafana_detail::default_http_get_ex(u, req.config.api_token, req.config.basic_auth, req.config.timeout_sec, req.config.verify_tls);
    };
    HttpGetFn pass_getter = custom_get;

    // Resolve time window
    const uint64_t now_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    const uint64_t end_ns = (req.end_ns > 0) ? req.end_ns : now_ns;
    const uint64_t lookback_ns = static_cast<uint64_t>(std::max(1, req.lookback_minutes)) * 60ULL * 1000000000ULL;
    const uint64_t start_ns = (req.start_ns > 0) ? req.start_ns : ((end_ns > lookback_ns) ? (end_ns - lookback_ns) : 0ULL);
    const uint64_t start_sec = start_ns / 1000000000ULL;
    const uint64_t end_sec = end_ns / 1000000000ULL;

    const std::string target = to_lower_ascii(req.target);
    std::string endpoint_prefix = base;
    std::string effective_kind = target;

    if (req.mode == GrafanaPullMode::GrafanaProxy) {
        std::string uid;
        if (target == "loki") uid = req.config.loki_uid;
        else if (target == "prometheus") uid = req.config.prometheus_uid;
        else if (target == "tempo" || target == "jaeger") uid = req.config.tempo_uid;

        if (uid.empty()) {
            std::string derr;
            if (!discover_grafana_datasources(req.config, out.datasources_found, &derr, pass_getter)) {
                out.error_message = "Datasource discovery failed: " + derr;
                return out;
            }
            for (const auto& ds : out.datasources_found) {
                const bool type_match = (ds.type == target) ||
                                        (target == "tempo" && (ds.type == "tempo" || ds.type == "jaeger"));
                if (type_match) {
                    uid = ds.uid;
                    if (ds.is_default) break;
                }
            }
            if (uid.empty()) {
                out.error_message = "No Grafana datasource of type '" + target + "' found";
                return out;
            }
        }
        out.datasource_uid = uid;
        endpoint_prefix = base + "/api/datasources/proxy/uid/" + grafana_detail::url_encode(uid);
    } else if (req.mode == GrafanaPullMode::DirectLoki) {
        effective_kind = "loki";
    } else if (req.mode == GrafanaPullMode::DirectPrometheus) {
        effective_kind = "prometheus";
    } else if (req.mode == GrafanaPullMode::DirectTempo) {
        effective_kind = "tempo";
    }

    std::string full_url;
    std::string src_label = req.source_label;

    if (effective_kind == "loki") {
        const std::string q = req.query.empty() ? "{job=~\".+\"}" : req.query;
        full_url = endpoint_prefix + "/loki/api/v1/query_range?query=" + grafana_detail::url_encode(q) +
                   "&start=" + std::to_string(start_ns) +
                   "&end=" + std::to_string(end_ns) +
                   "&limit=" + std::to_string(std::max(1, req.limit));
        if (src_label.empty()) src_label = "loki_pull";
    } else if (effective_kind == "prometheus") {
        const std::string q = req.query.empty() ? "up" : req.query;
        if (req.instant_query) {
            full_url = endpoint_prefix + "/api/v1/query?query=" + grafana_detail::url_encode(q) +
                       "&time=" + std::to_string(end_sec);
        } else {
            full_url = endpoint_prefix + "/api/v1/query_range?query=" + grafana_detail::url_encode(q) +
                       "&start=" + std::to_string(start_sec) +
                       "&end=" + std::to_string(end_sec) +
                       "&step=" + std::to_string(std::max(1, req.step_seconds));
        }
        if (src_label.empty()) src_label = "prom_pull";
    } else if (effective_kind == "tempo" || effective_kind == "jaeger") {
        if (!req.trace_id.empty()) {
            full_url = endpoint_prefix + "/api/traces/" + grafana_detail::url_encode(req.trace_id);
        } else {
            full_url = endpoint_prefix + "/api/search?start=" + std::to_string(start_sec) +
                       "&end=" + std::to_string(end_sec) +
                       "&limit=" + std::to_string(std::max(1, std::min(req.limit, 100)));
            if (!req.query.empty()) {
                full_url += "&q=" + grafana_detail::url_encode(req.query);
            }
        }
        if (src_label.empty()) src_label = "tempo_pull";
    } else {
        out.error_message = "Unsupported target kind: " + effective_kind;
        return out;
    }

    out.resolved_url = full_url;
    HttpPullResponse res = do_get(full_url);
    out.http_status = res.http_status;
    if (!res.ok) {
        out.error_message = res.error_message;
        return out;
    }

    if (effective_kind == "loki") {
        out.stats = store.ingest_loki_json(res.body, src_label);
    } else if (effective_kind == "prometheus") {
        out.stats = store.ingest_prometheus_json(res.body, src_label);
    } else {
        out.stats = store.ingest_tempo_json(res.body, src_label);
    }

    out.ok = out.stats.ok;
    if (!out.stats.ok) out.error_message = out.stats.error_message;
    return out;
}

// Convert a firing Grafana alert into a focused SRE triage query for OniDrift TriagePipeline
inline std::string build_triage_query_from_alert(const AlertEvent& ev) {
    std::ostringstream oss;
    oss << "Investigate firing Grafana alert '" << ev.alertname << "' on service '" << ev.service << "'";
    if (!ev.ns.empty()) oss << " (namespace: " << ev.ns << ")";
    if (!ev.summary.empty()) oss << ": " << ev.summary;
    if (!ev.description.empty() && ev.description != ev.summary) oss << " — " << ev.description;
    oss << ". Identify the primary root cause, failure cascade, verified log/trace citations, and read-only remediation.";
    return oss.str();
}

} // namespace orochi::telemetry
