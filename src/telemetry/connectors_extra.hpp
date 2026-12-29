#pragma once
// connectors_extra.hpp — Extra Enterprise Connectors, Connector Tracker & Dataset Scanner (ORO-11)
// Pure C++17, zero third-party dependencies, cross-platform (macOS / Linux / Windows).
// Provides:
//   - Thread-safe ConnectorTracker for the 6 observability connectors
//   - Multi-datasource Grafana connect helper (auto-discovers Loki / Prometheus / Tempo)
//   - Smart Prometheus connector (PromQL instant/range + raw /metrics exposition scrape)
//   - Elasticsearch / OpenSearch _search connector (shell-free curl --config -)
//   - Containers / Systemd log connector (shell-free execvp: docker, kubectl, journalctl)
//   - Disk File & OTLP Bundle Directory Ingestor (auto-ingests traces.json + logs.json + metrics.json)
//   - Dynamic Staged Dataset Directory Scanner (/workspace/datasets or ./datasets/enterprise_logs)

#include "grafana_bridge.hpp"
#include "telemetry_store.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace orochi::telemetry {

namespace conn_detail {

inline std::string current_iso_utc() {
    std::time_t tt = std::time(nullptr);
    std::tm tm_utc{};
#ifdef _WIN32
    gmtime_s(&tm_utc, &tt);
#else
    gmtime_r(&tt, &tm_utc);
#endif
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                  tm_utc.tm_year + 1900, tm_utc.tm_mon + 1, tm_utc.tm_mday,
                  tm_utc.tm_hour, tm_utc.tm_min, tm_utc.tm_sec);
    return std::string(buf);
}

// Strip embedded user:pass@ credentials from URL before logging/returning in status JSON
inline std::string redact_url_userinfo(const std::string& url) {
    size_t scheme = url.find("://");
    if (scheme == std::string::npos) return url;
    size_t auth_start = scheme + 3;
    size_t slash = url.find('/', auth_start);
    size_t at = url.find('@', auth_start);
    if (at != std::string::npos && (slash == std::string::npos || at < slash)) {
        return url.substr(0, auth_start) + "***@" + url.substr(at + 1);
    }
    return url;
}

inline std::string encode_es_index_path(const std::string& idx) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(idx.size() + 8);
    for (unsigned char c : idx) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '*' || c == ',') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0x0Fu]);
            out.push_back(kHex[c & 0x0Fu]);
        }
    }
    return out.empty() ? "logs-*" : out;
}

inline bool is_safe_cli_target(const std::string& t) {
    if (t.empty()) return true;
    if (t[0] == '-') return false; // prevent flag injection
    for (unsigned char c : t) {
        if (c < 0x20u || c == 0x7Fu) return false;
    }
    return true;
}

struct ExecCaptureResult {
    bool spawned = false;
    bool timed_out = false;
    int exit_code = -1;
    std::string output;
    std::string error;
};

// Shell-free subprocess execution with timeout & 32 MiB output cap
inline ExecCaptureResult run_argv_capture(
    const std::vector<std::string>& args,
    int timeout_sec = 15,
    size_t max_bytes = 32ULL * 1024 * 1024) {
    ExecCaptureResult res{};
    if (args.empty()) {
        res.error = "Empty argv";
        return res;
    }
#ifdef _WIN32
    (void)timeout_sec;
    (void)max_bytes;
    res.error = "Container CLI capture is not supported on Windows host";
    return res;
#else
    int pipefd[2] = {-1, -1};
    if (::pipe(pipefd) != 0) {
        res.error = "pipe() failed";
        return res;
    }
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        res.error = "fork() failed";
        return res;
    }
    if (pid == 0) {
        int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::close(devnull);
        }
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[0]);
        ::close(pipefd[1]);

        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (const auto& a : args) {
            argv.push_back(const_cast<char*>(a.c_str()));
        }
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }

    ::close(pipefd[1]);
    int flags = ::fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) ::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(std::max(1, timeout_sec));
    char buf[8192];
    bool eof = false;

    while (!eof) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            res.timed_out = true;
            ::kill(pid, SIGKILL);
            break;
        }
        int rem_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        if (rem_ms < 1) rem_ms = 1;
        if (rem_ms > 500) rem_ms = 500;

        struct pollfd pfd{};
        pfd.fd = pipefd[0];
        pfd.events = POLLIN | POLLHUP | POLLERR;
        int pr = ::poll(&pfd, 1, rem_ms);
        if (pr > 0) {
            for (;;) {
                ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
                if (n > 0) {
                    const size_t take = std::min<size_t>(static_cast<size_t>(n),
                        (res.output.size() < max_bytes) ? (max_bytes - res.output.size()) : 0);
                    if (take > 0) res.output.append(buf, take);
                    if (res.output.size() >= max_bytes) {
                        ::kill(pid, SIGKILL);
                        eof = true;
                        break;
                    }
                } else if (n == 0) {
                    eof = true;
                    break;
                } else {
                    break; // EAGAIN / EINTR
                }
            }
        }
    }

    ::close(pipefd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    res.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    res.spawned = (res.exit_code != 127);
    if (res.timed_out) {
        res.error = "Command timed out after " + std::to_string(timeout_sec) + "s";
    } else if (res.exit_code == 127) {
        res.error = "Executable not found: " + args[0];
    }
    return res;
#endif
}

inline std::string serialize_json_flat_obj(const JsonValue& v, int depth = 0) {
    if (depth > 4) return "...";
    switch (v.type) {
        case JsonValue::Type::Null:   return "null";
        case JsonValue::Type::Bool:   return v.bool_val ? "true" : "false";
        case JsonValue::Type::Number: return v.as_string();
        case JsonValue::Type::String: return "\"" + json_escape_str(v.str_val) + "\"";
        case JsonValue::Type::Array: {
            std::string s = "[";
            const size_t lim = std::min<size_t>(v.arr_val.size(), 16);
            for (size_t i = 0; i < lim; ++i) {
                if (i) s.push_back(',');
                s += serialize_json_flat_obj(v.arr_val[i], depth + 1);
            }
            if (v.arr_val.size() > lim) s += ",\"...\"";
            s.push_back(']');
            return s;
        }
        case JsonValue::Type::Object: {
            std::string s = "{";
            const size_t lim = std::min<size_t>(v.obj_val.size(), 24);
            for (size_t i = 0; i < lim; ++i) {
                if (i) s.push_back(',');
                s += "\"" + json_escape_str(v.obj_val[i].first) + "\":" +
                     serialize_json_flat_obj(v.obj_val[i].second, depth + 1);
            }
            s.push_back('}');
            return s;
        }
    }
    return "null";
}

inline std::string humanize_dataset_name(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    bool cap_next = true;
    for (char c : raw) {
        if (c == '_' || c == '-') {
            out.push_back(' ');
            cap_next = true;
        } else {
            if (cap_next && c >= 'a' && c <= 'z') {
                out.push_back(static_cast<char>(c - 'a' + 'A'));
            } else {
                out.push_back(c);
            }
            cap_next = false;
        }
    }
    return out;
}

inline bool read_file_bounded(const std::filesystem::path& p, std::string& out, size_t max_bytes = 64ULL * 1024 * 1024) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) return false;
    ifs.seekg(0, std::ios::end);
    std::streamoff sz = ifs.tellg();
    if (sz <= 0) { out.clear(); return true; }
    ifs.seekg(0, std::ios::beg);
    const size_t to_read = static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(sz), max_bytes));
    out.resize(to_read);
    ifs.read(&out[0], static_cast<std::streamsize>(to_read));
    out.resize(static_cast<size_t>(ifs.gcount()));
    return true;
}

} // namespace conn_detail

// ============================================================================
// 1. Thread-Safe 6-Connector Status Tracker
// ============================================================================

struct ConnectorInfo {
    bool connected = false;
    std::string status = "idle"; // "connected", "idle", "error"
    std::string endpoint;
    int64_t last_sync_epoch = 0;
    std::string last_sync_iso;
    uint64_t lines = 0;
    uint64_t traces = 0;
    uint64_t spans = 0;
    uint64_t metrics = 0;
    uint64_t alerts = 0;
    std::vector<GrafanaDatasource> datasources;
    std::string last_error;
};

class ConnectorTracker {
public:
    ConnectorTracker() { init_defaults_locked(); }

    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        map_.clear();
        init_defaults_locked();
    }

    void record_ingest(
        const std::string& id,
        const std::string& endpoint,
        uint64_t add_lines,
        uint64_t add_traces,
        uint64_t add_spans,
        uint64_t add_metrics,
        uint64_t add_alerts,
        const std::vector<GrafanaDatasource>* datasources = nullptr,
        const std::string& note_err = "") {
        std::lock_guard<std::mutex> lk(mu_);
        ConnectorInfo& c = map_[id];
        c.connected = true;
        c.status = "connected";
        if (!endpoint.empty()) c.endpoint = conn_detail::redact_url_userinfo(endpoint);
        c.last_sync_epoch = static_cast<int64_t>(std::time(nullptr));
        c.last_sync_iso = conn_detail::current_iso_utc();
        c.lines += add_lines;
        c.traces += add_traces;
        c.spans += add_spans;
        c.metrics += add_metrics;
        c.alerts += add_alerts;
        if (datasources && !datasources->empty()) c.datasources = *datasources;
        c.last_error = note_err;
    }

    void record_error(const std::string& id, const std::string& endpoint, const std::string& err) {
        std::lock_guard<std::mutex> lk(mu_);
        ConnectorInfo& c = map_[id];
        if (!endpoint.empty()) c.endpoint = conn_detail::redact_url_userinfo(endpoint);
        if (!c.connected) c.status = "error";
        c.last_error = err;
    }

    std::string to_json() const {
        std::lock_guard<std::mutex> lk(mu_);
        static const char* kOrder[] = {
            "grafana", "otlp", "prometheus", "elasticsearch", "containers", "raw_logs"
        };
        std::string out = "{";
        for (size_t i = 0; i < 6; ++i) {
            if (i) out.push_back(',');
            const std::string key = kOrder[i];
            auto it = map_.find(key);
            const ConnectorInfo empty{};
            const ConnectorInfo& c = (it != map_.end()) ? it->second : empty;
            const uint64_t events = c.lines + c.spans + c.metrics + c.alerts;
            out += "\"" + key + "\":{";
            out += "\"connected\":" + std::string(c.connected ? "true" : "false");
            out += ",\"status\":\"" + json_escape_str(c.status) + "\"";
            out += ",\"endpoint\":\"" + json_escape_str(c.endpoint) + "\"";
            out += ",\"last_sync_epoch\":" + std::to_string(c.last_sync_epoch);
            out += ",\"last_sync_iso\":\"" + json_escape_str(c.last_sync_iso) + "\"";
            out += ",\"events\":" + std::to_string(events);
            out += ",\"lines\":" + std::to_string(c.lines);
            out += ",\"traces\":" + std::to_string(c.traces);
            out += ",\"spans\":" + std::to_string(c.spans);
            out += ",\"metrics\":" + std::to_string(c.metrics);
            out += ",\"alerts\":" + std::to_string(c.alerts);
            out += ",\"datasources\":[";
            for (size_t di = 0; di < c.datasources.size(); ++di) {
                if (di) out.push_back(',');
                const auto& ds = c.datasources[di];
                out += "{\"uid\":\"" + json_escape_str(ds.uid) +
                       "\",\"name\":\"" + json_escape_str(ds.name) +
                       "\",\"type\":\"" + json_escape_str(ds.type) +
                       "\",\"is_default\":" + (ds.is_default ? "true" : "false") + "}";
            }
            out += "],\"error\":\"" + json_escape_str(c.last_error) + "\"}";
        }
        out.push_back('}');
        return out;
    }

private:
    void init_defaults_locked() {
        for (const char* k : {"grafana", "otlp", "prometheus", "elasticsearch", "containers", "raw_logs"}) {
            map_[k] = ConnectorInfo{};
        }
    }

    mutable std::mutex mu_;
    std::unordered_map<std::string, ConnectorInfo> map_;
};

// ============================================================================
// 2. Grafana Multi-Datasource Connect Helper (Loki + Prometheus + Tempo)
// ============================================================================

struct GrafanaConnectReq {
    std::string url;
    std::string token;
    std::string basic_auth;
    std::string logql;
    std::string promql;
    int limit = 1000;
    int lookback_minutes = 60;
    bool verify_tls = true;
};

struct GrafanaConnectResult {
    bool ok = false;
    std::vector<GrafanaDatasource> datasources;
    uint64_t lines = 0;
    uint64_t metrics = 0;
    uint64_t traces = 0;
    uint64_t spans = 0;
    uint64_t errors = 0;
    std::string error;

    std::string to_json() const {
        std::string out = "{\"ok\":" + std::string(ok ? "true" : "false") +
                          ",\"connector\":\"grafana\",\"datasources\":[";
        for (size_t i = 0; i < datasources.size(); ++i) {
            if (i) out.push_back(',');
            const auto& ds = datasources[i];
            out += "{\"id\":" + std::to_string(ds.id) +
                   ",\"uid\":\"" + json_escape_str(ds.uid) +
                   "\",\"name\":\"" + json_escape_str(ds.name) +
                   "\",\"type\":\"" + json_escape_str(ds.type) +
                   "\",\"is_default\":" + (ds.is_default ? "true" : "false") + "}";
        }
        out += "],\"lines\":" + std::to_string(lines) +
               ",\"metrics\":" + std::to_string(metrics) +
               ",\"traces\":" + std::to_string(traces) +
               ",\"spans\":" + std::to_string(spans) +
               ",\"errors\":" + std::to_string(errors) +
               ",\"error\":\"" + json_escape_str(error) + "\"}";
        return out;
    }
};

inline GrafanaConnectResult connect_grafana(TelemetryStore& store, const GrafanaConnectReq& req) {
    GrafanaConnectResult out{};
    if (req.url.empty()) {
        out.error = "Grafana url is required";
        return out;
    }

    GrafanaConfig cfg{};
    cfg.base_url = req.url;
    cfg.api_token = req.token;
    cfg.basic_auth = req.basic_auth;
    cfg.timeout_sec = 20;
    cfg.verify_tls = req.verify_tls;

    std::string derr;
    if (!discover_grafana_datasources(cfg, out.datasources, &derr)) {
        out.error = "Grafana datasource discovery failed: " + derr;
        return out;
    }

    out.ok = true;
    std::string loki_uid, prom_uid, tempo_uid;
    for (const auto& ds : out.datasources) {
        if (ds.type == "loki" && (loki_uid.empty() || ds.is_default)) loki_uid = ds.uid;
        if (ds.type == "prometheus" && (prom_uid.empty() || ds.is_default)) prom_uid = ds.uid;
        if ((ds.type == "tempo" || ds.type == "jaeger") && (tempo_uid.empty() || ds.is_default)) tempo_uid = ds.uid;
    }

    std::vector<std::string> notes;
    const int lim = std::clamp(req.limit > 0 ? req.limit : 1000, 1, 5000);
    const int lookback = std::clamp(req.lookback_minutes > 0 ? req.lookback_minutes : 60, 1, 10080);

    // 1. Pull Loki logs through Grafana proxy
    if (!loki_uid.empty()) {
        GrafanaPullRequest preq{};
        preq.config = cfg;
        preq.config.loki_uid = loki_uid;
        preq.mode = GrafanaPullMode::GrafanaProxy;
        preq.target = "loki";
        preq.limit = lim;
        preq.lookback_minutes = lookback;
        preq.source_label = "grafana_loki";

        std::vector<std::string> queries;
        if (!req.logql.empty()) {
            queries.push_back(req.logql);
        } else {
            queries.push_back("{env=\"prod\"}");
            queries.push_back("{job=~\".+\"}");
            queries.push_back("{service_name=~\".+\"}");
            queries.push_back("{app=~\".+\"}");
        }
        GrafanaPullResult lres{};
        for (const auto& q : queries) {
            preq.query = q;
            lres = pull_from_grafana_or_endpoint(store, preq);
            if (lres.ok && lres.stats.lines > 0) break;
        }
        if (lres.ok) {
            out.lines += lres.stats.lines;
            out.errors += lres.stats.errors;
        } else if (!lres.error_message.empty()) {
            notes.push_back("loki: " + lres.error_message);
        }
    }

    // 2. Pull Prometheus metrics through Grafana proxy
    if (!prom_uid.empty()) {
        GrafanaPullRequest preq{};
        preq.config = cfg;
        preq.config.prometheus_uid = prom_uid;
        preq.mode = GrafanaPullMode::GrafanaProxy;
        preq.target = "prometheus";
        preq.lookback_minutes = lookback;
        preq.step_seconds = 30;
        preq.source_label = "grafana_prom";

        if (!req.promql.empty()) {
            preq.query = req.promql;
            preq.instant_query = false;
            auto pres = pull_from_grafana_or_endpoint(store, preq);
            if (!pres.ok || pres.stats.metrics == 0) {
                preq.instant_query = true;
                pres = pull_from_grafana_or_endpoint(store, preq);
            }
            if (pres.ok) {
                out.metrics += pres.stats.metrics;
                out.lines += pres.stats.lines;
            } else if (!pres.error_message.empty()) {
                notes.push_back("prometheus: " + pres.error_message);
            }
        } else {
            preq.query = "{__name__=~\".+\"}";
            preq.instant_query = true;
            auto pres = pull_from_grafana_or_endpoint(store, preq);
            if (pres.ok) {
                out.metrics += pres.stats.metrics;
                out.lines += pres.stats.lines;
            } else if (!pres.error_message.empty()) {
                notes.push_back("prometheus: " + pres.error_message);
            }
        }
    }

    // 3. Pull Tempo traces through Grafana proxy (if configured)
    if (!tempo_uid.empty()) {
        GrafanaPullRequest preq{};
        preq.config = cfg;
        preq.config.tempo_uid = tempo_uid;
        preq.mode = GrafanaPullMode::GrafanaProxy;
        preq.target = "tempo";
        preq.limit = 25;
        preq.lookback_minutes = lookback;
        preq.source_label = "grafana_tempo";
        auto tres = pull_from_grafana_or_endpoint(store, preq);
        if (tres.ok) {
            out.traces += tres.stats.traces;
            out.spans += tres.stats.spans;
            out.lines += tres.stats.lines;
            out.errors += tres.stats.errors;
        } else if (!tres.error_message.empty()) {
            notes.push_back("tempo: " + tres.error_message);
        }
    }

    for (size_t i = 0; i < notes.size(); ++i) {
        if (i) out.error += "; ";
        out.error += notes[i];
    }
    return out;
}

// ============================================================================
// 3. Smart Prometheus Connector (/api/v1/query, /api/v1/query_range, /metrics)
// ============================================================================

struct PrometheusConnectReq {
    std::string url;
    std::string query;
    std::string mode = "auto"; // "auto", "instant", "range", "scrape"
    std::string token;
    std::string basic_auth;
    int lookback_minutes = 30;
    int step_seconds = 30;
    bool verify_tls = true;
};

struct PrometheusConnectResult {
    bool ok = false;
    std::string mode_used;
    IngestStats stats;
    std::string error;

    std::string to_json() const {
        return "{\"ok\":" + std::string(ok ? "true" : "false") +
               ",\"connector\":\"prometheus\",\"mode\":\"" + json_escape_str(mode_used) +
               "\",\"lines\":" + std::to_string(stats.lines) +
               ",\"metrics\":" + std::to_string(stats.metrics) +
               ",\"sha256\":\"" + json_escape_str(stats.sha256) +
               "\",\"error\":\"" + json_escape_str(error) + "\"}";
    }
};

inline PrometheusConnectResult connect_prometheus(TelemetryStore& store, const PrometheusConnectReq& req) {
    PrometheusConnectResult out{};
    if (req.url.empty()) {
        out.error = "Prometheus url is required";
        return out;
    }

    const std::string mode_low = to_lower_ascii(trim_ascii(req.mode));
    const std::string base = grafana_detail::strip_trailing_slashes(req.url);
    const bool url_is_metrics =
        (base.size() >= 8 && base.compare(base.size() - 8, 8, "/metrics") == 0) ||
        (req.url.find("/metrics?") != std::string::npos);

    auto do_scrape = [&](const std::string& scrape_url) -> bool {
        auto resp = grafana_detail::default_http_get_ex(
            scrape_url, req.token, req.basic_auth, 20, req.verify_tls, "text/plain; version=0.0.4, */*");
        if (!resp.ok) {
            out.error = resp.error_message;
            return false;
        }
        out.stats = store.ingest_prometheus_text(resp.body, "prometheus_scrape");
        out.mode_used = "scrape";
        out.ok = out.stats.ok;
        if (!out.ok) out.error = out.stats.error_message;
        return out.ok;
    };

    if (mode_low == "scrape" || url_is_metrics) {
        do_scrape(req.url);
        return out;
    }

    GrafanaPullRequest preq{};
    preq.config.base_url = base;
    preq.config.api_token = req.token;
    preq.config.basic_auth = req.basic_auth;
    preq.config.timeout_sec = 20;
    preq.config.verify_tls = req.verify_tls;
    preq.mode = GrafanaPullMode::DirectPrometheus;
    preq.target = "prometheus";
    preq.lookback_minutes = std::clamp(req.lookback_minutes > 0 ? req.lookback_minutes : 30, 1, 10080);
    preq.step_seconds = std::clamp(req.step_seconds > 0 ? req.step_seconds : 30, 1, 3600);
    preq.source_label = "prometheus";

    if (req.query.empty()) {
        preq.query = "{__name__=~\".+\"}";
        preq.instant_query = (mode_low != "range");
        auto res = pull_from_grafana_or_endpoint(store, preq);
        if (res.ok) {
            out.ok = true;
            out.mode_used = preq.instant_query ? "instant" : "range";
            out.stats = res.stats;
            return out;
        }
        // Fallback: maybe user pointed at a raw Prometheus exporter root URL
        if (do_scrape(base + "/metrics")) return out;
        out.error = res.error_message;
        return out;
    }

    preq.query = req.query;
    if (mode_low == "range") {
        preq.instant_query = false;
        auto res = pull_from_grafana_or_endpoint(store, preq);
        out.ok = res.ok;
        out.mode_used = "range";
        out.stats = res.stats;
        out.error = res.error_message;
        return out;
    }
    if (mode_low == "instant") {
        preq.instant_query = true;
        auto res = pull_from_grafana_or_endpoint(store, preq);
        out.ok = res.ok;
        out.mode_used = "instant";
        out.stats = res.stats;
        out.error = res.error_message;
        return out;
    }

    // "auto" with explicit PromQL: try query_range first (preserves spike history), fallback to instant query
    preq.instant_query = false;
    auto rres = pull_from_grafana_or_endpoint(store, preq);
    if (rres.ok && rres.stats.metrics > 0) {
        out.ok = true;
        out.mode_used = "range";
        out.stats = rres.stats;
        return out;
    }
    preq.instant_query = true;
    auto ires = pull_from_grafana_or_endpoint(store, preq);
    out.ok = ires.ok;
    out.mode_used = "instant";
    out.stats = ires.stats;
    out.error = ires.ok ? "" : ires.error_message;
    return out;
}

// ============================================================================
// 4. Elasticsearch / OpenSearch Connector
// ============================================================================

struct ElasticsearchConnectReq {
    std::string url;
    std::string index = "logs-*";
    std::string token;
    std::string basic_auth;
    std::string query = "*";
    int size = 500;
    bool verify_tls = true;
};

struct ElasticsearchConnectResult {
    bool ok = false;
    int http_status = 0;
    size_t hits = 0;
    IngestStats stats;
    std::string error;

    std::string to_json() const {
        return "{\"ok\":" + std::string(ok ? "true" : "false") +
               ",\"connector\":\"elasticsearch\",\"http_status\":" + std::to_string(http_status) +
               ",\"hits\":" + std::to_string(hits) +
               ",\"lines\":" + std::to_string(stats.lines) +
               ",\"errors\":" + std::to_string(stats.errors) +
               ",\"sha256\":\"" + json_escape_str(stats.sha256) +
               "\",\"error\":\"" + json_escape_str(error) + "\"}";
    }
};

inline ElasticsearchConnectResult connect_elasticsearch(TelemetryStore& store, const ElasticsearchConnectReq& req) {
    ElasticsearchConnectResult out{};
    if (req.url.empty()) {
        out.error = "Elasticsearch url is required";
        return out;
    }
    const std::string base = grafana_detail::strip_trailing_slashes(req.url);
    const std::string idx = req.index.empty() ? "logs-*" : req.index;
    const int sz = std::clamp(req.size > 0 ? req.size : 500, 1, 10000);

    std::string full_url = base + "/" + conn_detail::encode_es_index_path(idx) +
                           "/_search?size=" + std::to_string(sz);
    const std::string q = trim_ascii(req.query);
    if (!q.empty() && q != "*") {
        full_url += "&q=" + grafana_detail::url_encode(q);
    }

    auto resp = grafana_detail::default_http_get_ex(
        full_url, req.token, req.basic_auth, 20, req.verify_tls, "application/json");
    out.http_status = resp.http_status;
    if (!resp.ok) {
        out.error = resp.error_message;
        return out;
    }

    JsonValue root;
    std::string perr;
    if (!JsonParser::parse(resp.body, root, &perr) || !root.is_object()) {
        out.error = "Invalid Elasticsearch JSON: " + perr;
        return out;
    }

    const JsonValue* hits_obj = root.find("hits");
    const JsonValue* hits_arr = (hits_obj && hits_obj->is_object()) ? hits_obj->find("hits") : nullptr;
    if (!hits_arr || !hits_arr->is_array()) {
        out.error = "Missing hits.hits array in Elasticsearch response";
        return out;
    }

    std::string ndjson;
    ndjson.reserve(resp.body.size());
    for (const auto& h : hits_arr->arr_val) {
        if (!h.is_object()) continue;
        const JsonValue* src = h.find("_source");
        if (!src || !src->is_object()) continue;
        ++out.hits;
        ndjson += conn_detail::serialize_json_flat_obj(*src);
        ndjson.push_back('\n');
    }

    std::string label = "es_" + idx;
    for (char& c : label) {
        if (c == '*' || c == '/' || c == ',') c = '_';
    }
    out.stats = store.ingest_raw_logs(ndjson, label);
    out.ok = out.stats.ok;
    if (!out.ok) out.error = out.stats.error_message;
    return out;
}

// ============================================================================
// 5. Containers / Systemd Log Connector (Shell-Free execvp)
// ============================================================================

struct ContainersConnectReq {
    std::string runtime = "auto"; // "auto", "docker", "kubectl", "journald"
    std::string target;           // Optional container name, pod name, or systemd unit
    int lines = 500;
};

struct ContainersConnectResult {
    bool ok = false;
    bool available = false;
    std::string runtime;
    std::string target;
    IngestStats stats;
    std::string error;

    std::string to_json() const {
        return "{\"ok\":" + std::string(ok ? "true" : "false") +
               ",\"connector\":\"containers\",\"available\":" + (available ? "true" : "false") +
               ",\"runtime\":\"" + json_escape_str(runtime) +
               "\",\"target\":\"" + json_escape_str(target) +
               "\",\"lines\":" + std::to_string(stats.lines) +
               ",\"errors\":" + std::to_string(stats.errors) +
               ",\"sha256\":\"" + json_escape_str(stats.sha256) +
               "\",\"error\":\"" + json_escape_str(error) + "\"}";
    }
};

inline ContainersConnectResult connect_containers(TelemetryStore& store, const ContainersConnectReq& req) {
    ContainersConnectResult out{};
    const std::string rt = to_lower_ascii(trim_ascii(req.runtime.empty() ? "auto" : req.runtime));
    const std::string tgt = trim_ascii(req.target);
    const int nlines = std::clamp(req.lines > 0 ? req.lines : 500, 1, 20000);
    const std::string nstr = std::to_string(nlines);

    if (!conn_detail::is_safe_cli_target(tgt)) {
        out.error = "Invalid container/pod/unit target name";
        return out;
    }

    auto try_docker = [&]() -> bool {
        std::string cname = tgt;
        if (cname.empty()) {
            auto ps = conn_detail::run_argv_capture({"docker", "ps", "--format", "{{.Names}}"}, 8);
            if (!ps.spawned || ps.exit_code != 0) {
                if (rt == "docker") {
                    out.error = ps.spawned ? ("docker daemon unavailable: " + trim_ascii(ps.output)) : "docker CLI not installed";
                }
                return false;
            }
            std::istringstream iss(ps.output);
            std::getline(iss, cname);
            cname = trim_ascii(cname);
            if (cname.empty()) {
                out.available = true;
                out.runtime = "docker";
                out.error = "No running Docker containers found";
                return false;
            }
        }
        auto logs = conn_detail::run_argv_capture({"docker", "logs", "--tail", nstr, cname}, 15);
        if (!logs.spawned) {
            if (rt == "docker") out.error = "docker CLI not installed";
            return false;
        }
        out.available = true;
        out.runtime = "docker";
        out.target = cname;
        if (logs.exit_code != 0) {
            out.error = "docker logs failed: " + trim_ascii(logs.output).substr(0, 240);
            return false;
        }
        out.stats = store.ingest_raw_logs(logs.output, "docker_" + cname);
        out.ok = out.stats.ok;
        return out.ok;
    };

    auto try_kubectl = [&]() -> bool {
        std::string pod = tgt;
        if (pod.empty()) {
            auto gp = conn_detail::run_argv_capture(
                {"kubectl", "get", "pods", "-o", "jsonpath={.items[0].metadata.name}"}, 8);
            if (!gp.spawned || gp.exit_code != 0) {
                if (rt == "kubectl") {
                    out.error = gp.spawned ? ("kubectl cluster unavailable: " + trim_ascii(gp.output)) : "kubectl CLI not installed";
                }
                return false;
            }
            pod = trim_ascii(gp.output);
            if (pod.empty()) {
                out.available = true;
                out.runtime = "kubectl";
                out.error = "No Kubernetes pods found in active namespace";
                return false;
            }
        }
        auto logs = conn_detail::run_argv_capture({"kubectl", "logs", "--tail=" + nstr, pod}, 15);
        if (!logs.spawned) {
            if (rt == "kubectl") out.error = "kubectl CLI not installed";
            return false;
        }
        out.available = true;
        out.runtime = "kubectl";
        out.target = pod;
        if (logs.exit_code != 0) {
            out.error = "kubectl logs failed: " + trim_ascii(logs.output).substr(0, 240);
            return false;
        }
        out.stats = store.ingest_raw_logs(logs.output, "k8s_" + pod);
        out.ok = out.stats.ok;
        return out.ok;
    };

    auto try_journald = [&]() -> bool {
        std::vector<std::string> argv = {"journalctl", "-n", nstr, "--no-pager"};
        if (!tgt.empty()) {
            argv.push_back("-u");
            argv.push_back(tgt);
        }
        auto logs = conn_detail::run_argv_capture(argv, 15);
        if (!logs.spawned) {
            if (rt == "journald") out.error = "journalctl not installed";
            return false;
        }
        if (logs.exit_code != 0) {
            if (rt == "journald") {
                out.error = "journalctl unavailable: " + trim_ascii(logs.output).substr(0, 240);
            }
            return false;
        }
        out.available = true;
        out.runtime = "journald";
        out.target = tgt.empty() ? "system" : tgt;
        out.stats = store.ingest_raw_logs(logs.output, "journald_" + out.target);
        out.ok = out.stats.ok;
        return out.ok;
    };

    if (rt == "docker") {
        try_docker();
    } else if (rt == "kubectl" || rt == "k8s" || rt == "kubernetes") {
        try_kubectl();
    } else if (rt == "journald" || rt == "systemd") {
        try_journald();
    } else {
        // auto: try docker -> kubectl -> journald cleanly
        if (!try_docker() && !try_kubectl() && !try_journald()) {
            if (out.runtime.empty()) out.runtime = "none";
            if (out.error.empty()) {
                out.error = "No container runtime (docker/kubectl) or systemd journald available in this environment";
            }
        }
    }
    return out;
}

// ============================================================================
// 6. Disk File & OTLP Bundle Directory Ingestor
// ============================================================================

struct PathIngestResult {
    bool ok = false;
    std::string kind;      // "otlp_bundle" or "file"
    std::string connector; // "otlp" or "raw_logs"
    std::string path;
    std::vector<std::string> files_ingested;
    uint64_t lines = 0;
    uint64_t errors = 0;
    uint64_t warnings = 0;
    uint64_t traces = 0;
    uint64_t spans = 0;
    uint64_t metrics = 0;
    uint64_t bytes = 0;
    std::string sha256;
    std::string error;

    std::string to_json() const {
        std::string out = "{\"ok\":" + std::string(ok ? "true" : "false") +
                          ",\"connector\":\"" + json_escape_str(connector) +
                          "\",\"kind\":\"" + json_escape_str(kind) +
                          "\",\"path\":\"" + json_escape_str(path) +
                          "\",\"files_ingested\":[";
        for (size_t i = 0; i < files_ingested.size(); ++i) {
            if (i) out.push_back(',');
            out += "\"" + json_escape_str(files_ingested[i]) + "\"";
        }
        out += "],\"lines\":" + std::to_string(lines) +
               ",\"errors\":" + std::to_string(errors) +
               ",\"warnings\":" + std::to_string(warnings) +
               ",\"traces\":" + std::to_string(traces) +
               ",\"spans\":" + std::to_string(spans) +
               ",\"metrics\":" + std::to_string(metrics) +
               ",\"bytes\":" + std::to_string(bytes) +
               ",\"sha256\":\"" + json_escape_str(sha256) +
               "\",\"error\":\"" + json_escape_str(error) + "\"}";
        return out;
    }
};

inline PathIngestResult ingest_path_or_bundle(TelemetryStore& store, const std::string& raw_path) {
    namespace fs = std::filesystem;
    PathIngestResult out{};
    out.path = raw_path;
    if (raw_path.empty()) {
        out.error = "path is required";
        return out;
    }

    std::error_code ec;
    fs::path p(raw_path);
    if (!fs::exists(p, ec)) {
        out.error = "Path does not exist: " + raw_path;
        return out;
    }

    auto accumulate = [&](const IngestStats& st, const std::string& fname) {
        if (!st.ok) {
            if (!out.error.empty()) out.error += "; ";
            out.error += fname + ": " + st.error_message;
            return;
        }
        out.files_ingested.push_back(fname);
        out.lines += st.lines;
        out.errors += st.errors;
        out.warnings += st.warnings;
        out.traces += st.traces;
        out.spans += st.spans;
        out.metrics += st.metrics;
        out.bytes += st.bytes;
    };

    if (fs::is_directory(p, ec)) {
        out.kind = "otlp_bundle";
        out.connector = "otlp";
        Sha256 bundle_hash;
        bool any_otlp = false;

        const fs::path traces_p = p / "traces.json";
        const fs::path logs_p = p / "logs.json";
        const fs::path metrics_p = p / "metrics.json";

        if (fs::is_regular_file(traces_p, ec)) {
            std::string content;
            if (conn_detail::read_file_bounded(traces_p, content, 64ULL * 1024 * 1024)) {
                auto st = store.ingest_otlp_traces(content, "traces.json");
                accumulate(st, "traces.json");
                bundle_hash.update(st.sha256);
                any_otlp = true;
            }
        }
        if (fs::is_regular_file(logs_p, ec)) {
            std::string content;
            if (conn_detail::read_file_bounded(logs_p, content, 64ULL * 1024 * 1024)) {
                auto st = store.ingest_otlp_logs(content, "logs.json");
                accumulate(st, "logs.json");
                bundle_hash.update(st.sha256);
                any_otlp = true;
            }
        }
        if (fs::is_regular_file(metrics_p, ec)) {
            std::string content;
            if (conn_detail::read_file_bounded(metrics_p, content, 64ULL * 1024 * 1024)) {
                auto st = store.ingest_otlp_metrics(content, "metrics.json");
                accumulate(st, "metrics.json");
                bundle_hash.update(st.sha256);
                any_otlp = true;
            }
        }

        // If directory had no OTLP triplet, ingest regular data files inside (excluding metadata/spoilers)
        if (!any_otlp) {
            out.kind = "directory";
            out.connector = "raw_logs";
            std::vector<fs::path> files;
            for (const auto& entry : fs::directory_iterator(p, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                const std::string fn = entry.path().filename().string();
                const std::string fn_low = to_lower_ascii(fn);
                if (fn_low == "ground_truth.json" || fn_low == "manifest.json" ||
                    fn_low.rfind("readme", 0) == 0 || fn_low.find("label") != std::string::npos) {
                    continue;
                }
                files.push_back(entry.path());
            }
            std::sort(files.begin(), files.end());
            const size_t cap = std::min<size_t>(files.size(), 16);
            for (size_t i = 0; i < cap; ++i) {
                auto st = store.ingest_file_path(files[i].string());
                accumulate(st, files[i].filename().string());
                bundle_hash.update(st.sha256);
            }
        }

        out.sha256 = bundle_hash.final_hex();
        out.ok = !out.files_ingested.empty();
        if (!out.ok && out.error.empty()) {
            out.error = "No ingestible telemetry files found in directory: " + raw_path;
        }
        return out;
    }

    if (fs::is_regular_file(p, ec)) {
        out.kind = "file";
        auto st = store.ingest_file_path(raw_path);
        accumulate(st, p.filename().string());
        out.sha256 = st.sha256;
        out.ok = st.ok;
        // Classify connector cleanly based on ingested payload type
        out.connector = (st.traces > 0 || st.spans > 0 || st.metrics > 0) ? "otlp" : "raw_logs";
        return out;
    }

    out.error = "Unsupported path type: " + raw_path;
    return out;
}

// ============================================================================
// 7. Dynamic Staged Dataset Directory Scanner
// ============================================================================

struct StagedDatasetEntry {
    std::string id;
    std::string name;
    std::string kind; // "otlp_bundle" or "raw_log"
    std::string path;
    double size_mb = 0.0;
    std::string description;
};

inline std::string scan_staged_datasets_json() {
    namespace fs = std::filesystem;
    std::error_code ec;

    const std::vector<std::string> candidate_roots = {
        "/workspace/datasets",
        "./datasets/enterprise_logs",
        "./datasets"
    };

    fs::path chosen_root;
    for (const auto& r : candidate_roots) {
        fs::path rp(r);
        if (fs::exists(rp, ec) && fs::is_directory(rp, ec)) {
            chosen_root = rp;
            break;
        }
    }

    std::vector<StagedDatasetEntry> bundles;
    std::vector<StagedDatasetEntry> raw_logs;

    if (!chosen_root.empty()) {
        // 1. Scan OTLP bundle directories under <root>/otlp/*
        fs::path otlp_dir = chosen_root / "otlp";
        if (fs::exists(otlp_dir, ec) && fs::is_directory(otlp_dir, ec)) {
            for (const auto& entry : fs::directory_iterator(otlp_dir, ec)) {
                if (!entry.is_directory(ec)) continue;
                const fs::path bp = entry.path();
                const bool has_t = fs::is_regular_file(bp / "traces.json", ec);
                const bool has_l = fs::is_regular_file(bp / "logs.json", ec);
                const bool has_m = fs::is_regular_file(bp / "metrics.json", ec);
                if (!has_t && !has_l && !has_m) continue;

                uint64_t total_b = 0;
                if (has_t) total_b += fs::file_size(bp / "traces.json", ec);
                if (has_l) total_b += fs::file_size(bp / "logs.json", ec);
                if (has_m) total_b += fs::file_size(bp / "metrics.json", ec);

                StagedDatasetEntry d{};
                d.id = bp.filename().string();
                d.name = conn_detail::humanize_dataset_name(d.id);
                d.kind = "otlp_bundle";
                d.path = bp.string();
                d.size_mb = static_cast<double>(total_b) / (1024.0 * 1024.0);

                // Read spoiler-free title & counts from ground_truth.json if present
                fs::path gt = bp / "ground_truth.json";
                if (fs::is_regular_file(gt, ec)) {
                    std::string gt_txt;
                    JsonValue root;
                    if (conn_detail::read_file_bounded(gt, gt_txt, 256 * 1024) &&
                        JsonParser::parse(gt_txt, root) && root.is_object()) {
                        if (const JsonValue* title = root.find("title"); title && title->is_string() && !title->str_val.empty()) {
                            d.name = title->str_val;
                        }
                        std::ostringstream desc;
                        desc << "OTLP Bundle";
                        if (const JsonValue* cnts = root.find("counts"); cnts && cnts->is_object()) {
                            std::vector<std::string> parts;
                            if (const JsonValue* v = cnts->find("total_spans")) parts.push_back(v->as_string() + " spans");
                            if (const JsonValue* v = cnts->find("total_logs")) parts.push_back(v->as_string() + " logs");
                            else if (const JsonValue* v2 = cnts->find("total_log_records")) parts.push_back(v2->as_string() + " logs");
                            if (const JsonValue* v = cnts->find("incident_traces")) parts.push_back(v->as_string() + " incident traces");
                            if (const JsonValue* v = cnts->find("metric_series")) parts.push_back(v->as_string() + " metrics");
                            if (!parts.empty()) {
                                desc << " (";
                                for (size_t pi = 0; pi < parts.size(); ++pi) {
                                    if (pi) desc << ", ";
                                    desc << parts[pi];
                                }
                                desc << ")";
                            }
                        }
                        d.description = desc.str();
                    }
                }
                if (d.description.empty()) {
                    std::ostringstream desc;
                    desc << "OTLP Bundle (";
                    bool first = true;
                    if (has_t) { desc << "traces"; first = false; }
                    if (has_l) { desc << (first ? "" : " + ") << "logs"; first = false; }
                    if (has_m) { desc << (first ? "" : " + ") << "metrics"; }
                    desc << ")";
                    d.description = desc.str();
                }
                bundles.push_back(std::move(d));
            }
        }

        // 2. Dynamically scan raw log files under <root>/loghub and <root>/loghub_samples (depth <= 2)
        auto add_raw_file = [&](const fs::path& fp, const std::string& group_hint) {
            const std::string fn = fp.filename().string();
            const std::string fn_low = to_lower_ascii(fn);
            if (fn_low == "manifest.json" || fn_low == "ground_truth.json" ||
                fn_low.rfind("readme", 0) == 0 || fn_low.find("label") != std::string::npos ||
                fn_low.find("license") != std::string::npos) {
                return;
            }
            const uint64_t fsz = fs::file_size(fp, ec);
            if (ec || fsz < 1024ULL) return; // skip tiny metadata files

            StagedDatasetEntry d{};
            d.id = group_hint.empty() ? fn : (group_hint + "_" + fn);
            d.name = group_hint.empty() ? fn : (group_hint + " / " + fn);
            d.kind = "raw_log";
            d.path = fp.string();
            d.size_mb = static_cast<double>(fsz) / (1024.0 * 1024.0);
            char dbuf[128];
            std::snprintf(dbuf, sizeof(dbuf), "Production raw log corpus (%.2f MB%s)",
                          d.size_mb, (fsz > TelemetryStore::kInMemoryThresholdBytes) ? ", disk-streamed" : "");
            d.description = dbuf;
            raw_logs.push_back(std::move(d));
        };

        for (const char* sub : {"loghub", "loghub_samples"}) {
            fs::path ldir = chosen_root / sub;
            if (!fs::exists(ldir, ec) || !fs::is_directory(ldir, ec)) continue;
            for (const auto& entry : fs::directory_iterator(ldir, ec)) {
                if (entry.is_regular_file(ec)) {
                    add_raw_file(entry.path(), "");
                } else if (entry.is_directory(ec)) {
                    const std::string grp = entry.path().filename().string();
                    size_t added_in_grp = 0;
                    for (const auto& sub_e : fs::directory_iterator(entry.path(), ec)) {
                        if (sub_e.is_regular_file(ec)) {
                            add_raw_file(sub_e.path(), grp);
                            if (++added_in_grp >= 6) break;
                        }
                    }
                }
            }
        }
    }

    std::sort(bundles.begin(), bundles.end(), [](const StagedDatasetEntry& a, const StagedDatasetEntry& b) {
        return a.id < b.id;
    });
    std::sort(raw_logs.begin(), raw_logs.end(), [](const StagedDatasetEntry& a, const StagedDatasetEntry& b) {
        return a.name < b.name;
    });

    std::vector<StagedDatasetEntry> all;
    all.reserve(bundles.size() + raw_logs.size());
    for (auto& b : bundles) all.push_back(std::move(b));
    for (auto& r : raw_logs) all.push_back(std::move(r));

    std::string out = "{\"root\":\"" + json_escape_str(chosen_root.string()) + "\",\"datasets\":[";
    for (size_t i = 0; i < all.size(); ++i) {
        if (i) out.push_back(',');
        const auto& d = all[i];
        out += "{\"id\":\"" + json_escape_str(d.id) +
               "\",\"name\":\"" + json_escape_str(d.name) +
               "\",\"kind\":\"" + json_escape_str(d.kind) +
               "\",\"path\":\"" + json_escape_str(d.path) +
               "\",\"size_mb\":" + fmt_double_json(d.size_mb, 2) +
               ",\"description\":\"" + json_escape_str(d.description) + "\"}";
    }
    out += "]}";
    return out;
}

} // namespace orochi::telemetry
