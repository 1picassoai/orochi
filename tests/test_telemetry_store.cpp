// test_telemetry_store.cpp — Standalone ASan+UBSan Unit & Stress Tests for ORO-11 Telemetry & Triage Engine
#define OROCHI_TELEMETRY_NO_DRIFT_ENGINE
#include "../src/telemetry/telemetry_store.hpp"
#include "../src/telemetry/grafana_bridge.hpp"
#include "../src/telemetry/triage_pipeline.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace orochi::telemetry;

#define EXPECT_TRUE(cond)                                                                      \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);             \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

#define EXPECT_EQ(a, b)                                                                        \
    do {                                                                                       \
        auto _a = (a);                                                                         \
        auto _b = (b);                                                                         \
        if (!(_a == _b)) {                                                                     \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << #a << " (" << _a  \
                      << ") != " << #b << " (" << _b << ")\n";                                 \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

static void assert_valid_json(const std::string& js, const char* label) {
    JsonValue v;
    std::string err;
    if (!JsonParser::parse(js, v, &err)) {
        std::fprintf(stderr, "INVALID JSON (%s): %s\nPayload: %.400s\n", label, err.c_str(), js.c_str());
        std::exit(1);
    }
}

static void test_sha256() {
    EXPECT_EQ(sha256_hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(sha256_hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_EQ(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    // Incremental update matches single-shot
    Sha256 h;
    h.update("abcdbcdecdefdefg");
    h.update("efghfghighijhijkijkljklmklmnlmnomnopnopq");
    EXPECT_EQ(h.final_hex(), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    std::printf("[PASS] SHA-256 NIST vectors\n");
}

static void test_pii_masker() {
    const std::string sample =
        "2026-12-29T10:00:00Z ERROR [auth-svc] trace_id=4bf92f3577b34da6a3ce929d0e0e4736 "
        "span_id=00f067aa0ba902b7 user=alice.ops+prod@bank-corp.co.uk "
        "Authorization: Bearer tok_supersecret987654321 "
        "jwt=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U "
        "openai=sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz123456 "
        "gh=ghp_1234567890abcdefghijklmnop "
        "aws=AKIAIOSFODNN7EXAMPLE "
        "card=4532-0151-1283-0366 pan=4111111111111111 ip=10.42.19.88 "
        "at com.orochi.AuthFilter.verify(AuthFilter.java:142) HTTP 503";

    const std::string masked = mask_pii(sample, false);
    EXPECT_TRUE(masked.find("alice.ops+prod@bank-corp.co.uk") == std::string::npos);
    EXPECT_TRUE(masked.find("[REDACTED_EMAIL]") != std::string::npos);
    EXPECT_TRUE(masked.find("tok_supersecret987654321") == std::string::npos);
    EXPECT_TRUE(masked.find("Bearer [REDACTED_TOKEN]") != std::string::npos);
    EXPECT_TRUE(masked.find("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9") == std::string::npos);
    EXPECT_TRUE(masked.find("[REDACTED_JWT]") != std::string::npos);
    EXPECT_TRUE(masked.find("sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz123456") == std::string::npos);
    EXPECT_TRUE(masked.find("ghp_1234567890abcdefghijklmnop") == std::string::npos);
    EXPECT_TRUE(masked.find("AKIAIOSFODNN7EXAMPLE") == std::string::npos);
    EXPECT_TRUE(masked.find("4532-0151-1283-0366") == std::string::npos);
    EXPECT_TRUE(masked.find("4111111111111111") == std::string::npos);
    EXPECT_TRUE(masked.find("[REDACTED_PAN]") != std::string::npos);

    // Crucial preservation checks: traceId, spanId, stack trace, HTTP code, IP (when mask_ipv4=false)
    EXPECT_TRUE(masked.find("4bf92f3577b34da6a3ce929d0e0e4736") != std::string::npos);
    EXPECT_TRUE(masked.find("00f067aa0ba902b7") != std::string::npos);
    EXPECT_TRUE(masked.find("AuthFilter.java:142") != std::string::npos);
    EXPECT_TRUE(masked.find("HTTP 503") != std::string::npos);
    EXPECT_TRUE(masked.find("10.42.19.88") != std::string::npos);

    // Optional IPv4 masking
    const std::string masked_ip = mask_pii(sample, true);
    EXPECT_TRUE(masked_ip.find("10.42.19.88") == std::string::npos);
    EXPECT_TRUE(masked_ip.find("[REDACTED_IP]") != std::string::npos);
    EXPECT_TRUE(masked_ip.find("4bf92f3577b34da6a3ce929d0e0e4736") != std::string::npos);
    std::printf("[PASS] PII Masker (masking + trace/stack preservation)\n");
}

static void test_json_parser() {
    JsonValue v;
    std::string err;
    const std::string js =
        R"({"str":"hello\n\"world\" \u0041 \uD83D\uDE80","int":9007199254740991,"flt":-3.5e2,"arr":[true,false,null,{}]})";
    EXPECT_TRUE(JsonParser::parse(js, v, &err));
    EXPECT_TRUE(v.is_object());
    EXPECT_EQ(v.find("int")->as_int64(), 9007199254740991LL);
    EXPECT_TRUE(v.find("flt")->as_double() < -349.0 && v.find("flt")->as_double() > -351.0);
    EXPECT_TRUE(v.find("str")->as_string().find("hello\n\"world\" A ") != std::string::npos);
    EXPECT_EQ(v.find("arr")->arr_val.size(), 4u);

    JsonValue bad;
    EXPECT_TRUE(!JsonParser::parse(R"({"unterminated": [1, 2)", bad, &err));
    EXPECT_TRUE(!err.empty());
    std::printf("[PASS] Strict RFC 8259 JSON DOM Parser\n");
}

static void test_otlp_and_prometheus() {
    TelemetryStore store;

    // 1. OTLP /v1/traces (3-span parent -> child -> grandchild with exception event)
    const std::string otlp_traces = R"({
      "resourceSpans": [
        {
          "resource": {"attributes": [{"key":"service.name","value":{"stringValue":"api-gateway"}}]},
          "scopeSpans": [{"spans": [{
            "traceId": "4bf92f3577b34da6a3ce929d0e0e4736",
            "spanId": "1111111111111111",
            "parentSpanId": "",
            "name": "POST /v1/checkout",
            "kind": 2,
            "startTimeUnixNano": "1767000000000000000",
            "endTimeUnixNano":   "1767000002450000000",
            "status": {"code": "STATUS_CODE_ERROR", "message": "upstream 503"},
            "attributes": [{"key":"http.status_code","value":{"intValue":"503"}}]
          }]}]
        },
        {
          "resource": {"attributes": [{"key":"service.name","value":{"stringValue":"payment-svc"}}]},
          "scopeSpans": [{"spans": [{
            "traceId": "4bf92f3577b34da6a3ce929d0e0e4736",
            "spanId": "2222222222222222",
            "parentSpanId": "1111111111111111",
            "name": "charge_card",
            "kind": 2,
            "startTimeUnixNano": "1767000000050000000",
            "endTimeUnixNano":   "1767000002400000000",
            "status": {"code": 2, "message": "HikariPool-1 connection timeout"},
            "events": [{
              "name": "exception",
              "timeUnixNano": "1767000002390000000",
              "attributes": [
                {"key":"exception.type","value":{"stringValue":"java.sql.SQLTransientConnectionException"}},
                {"key":"exception.message","value":{"stringValue":"HikariPool-1 - Connection is not available, request timed out after 2000ms"}}
              ]
            }]
          }]}]
        }
      ]
    })";
    auto ts = store.ingest_otlp_traces(otlp_traces, "otlp_traces");
    EXPECT_TRUE(ts.ok);
    EXPECT_EQ(ts.traces, 1u);
    EXPECT_EQ(ts.spans, 2u);
    EXPECT_EQ(ts.errors, 2u);

    // 2. OTLP /v1/logs sharing the same traceId
    const std::string otlp_logs = R"({
      "resourceLogs": [{
        "resource": {"attributes": [{"key":"service.name","value":{"stringValue":"payment-svc"}}]},
        "scopeLogs": [{"logRecords": [
          {
            "timeUnixNano": "1767000002395000000",
            "severityNumber": 17,
            "severityText": "ERROR",
            "body": {"stringValue": "Pool exhausted for customer alice@example.com on db-primary:5432"},
            "traceId": "4bf92f3577b34da6a3ce929d0e0e4736",
            "spanId": "2222222222222222",
            "attributes": [{"key":"db.pool.active","value":{"intValue":"50"}}]
          }
        ]}]
      }]
    })";
    auto ls = store.ingest_otlp_logs(otlp_logs, "otlp_logs");
    EXPECT_TRUE(ls.ok);
    EXPECT_EQ(ls.lines, 1u);
    EXPECT_EQ(ls.errors, 1u);

    // 3. OTLP /v1/metrics with spike
    const std::string otlp_metrics = R"({
      "resourceMetrics": [{
        "resource": {"attributes": [{"key":"service.name","value":{"stringValue":"payment-svc"}}]},
        "scopeMetrics": [{"metrics": [
          {
            "name": "db_pool_wait_ms",
            "unit": "ms",
            "gauge": {"dataPoints": [
              {"asDouble": 4.2, "attributes": [{"key":"pool","value":{"stringValue":"HikariPool-1"}}]},
              {"asDouble": 4.5, "attributes": [{"key":"pool","value":{"stringValue":"HikariPool-1"}}]},
              {"asDouble": 4.1, "attributes": [{"key":"pool","value":{"stringValue":"HikariPool-1"}}]},
              {"asDouble": 4.3, "attributes": [{"key":"pool","value":{"stringValue":"HikariPool-1"}}]},
              {"asDouble": 2350.0, "attributes": [{"key":"pool","value":{"stringValue":"HikariPool-1"}}]}
            ]}
          }
        ]}]
      }]
    })";
    auto ms = store.ingest_otlp_metrics(otlp_metrics, "otlp_metrics");
    EXPECT_TRUE(ms.ok);
    EXPECT_EQ(ms.metrics, 5u);

    // 4. Prometheus Exposition Text
    const std::string prom =
        "# HELP http_requests_error_rate Error ratio\n"
        "# TYPE http_requests_error_rate gauge\n"
        "http_requests_error_rate{service=\"api-gateway\",route=\"/v1/checkout\"} 0.42\n"
        "# TYPE pg_connections_active gauge\n"
        "pg_connections_active{service=\"payment-svc\",pool=\"HikariPool-1\"} 50\n";
    auto ps = store.ingest_prometheus_text(prom, "prom_node");
    EXPECT_TRUE(ps.ok);
    EXPECT_EQ(ps.metrics, 2u);

    // Verify JSON APIs parse strictly
    assert_valid_json(store.summary_json(), "summary_json");
    assert_valid_json(store.sources_json(), "sources_json");
    assert_valid_json(store.clusters_json(), "clusters_json");
    assert_valid_json(store.traces_json(), "traces_json");
    assert_valid_json(store.trace_detail_json("4bf92f3577b34da6a3ce929d0e0e4736"), "trace_detail_json");
    assert_valid_json(store.metrics_json(), "metrics_json");
    assert_valid_json(store.lines_json("otlp_logs", 1, 10), "lines_json");

    // Verify trace detail contains cross-linked log & masked email
    const std::string td = store.trace_detail_json("4bf92f35");
    EXPECT_TRUE(td.find("HikariPool-1") != std::string::npos);
    EXPECT_TRUE(td.find("[REDACTED_EMAIL]") != std::string::npos);
    EXPECT_TRUE(td.find("alice@example.com") == std::string::npos);

    // Verify Evidence Pack includes trace waterfall, correlated log, and metric anomaly
    auto pack = store.build_evidence_pack("Why is checkout returning 503 with HikariPool timeout?", 24000, true);
    EXPECT_TRUE(pack.included_traces >= 1);
    EXPECT_TRUE(pack.included_metrics >= 1);
    EXPECT_TRUE(pack.text.find("[trace:4bf92f3577b34da6a3ce929d0e0e4736]") != std::string::npos);
    EXPECT_TRUE(pack.text.find("[otlp_logs:1]") != std::string::npos);
    EXPECT_TRUE(pack.text.find("[ANOMALY:") != std::string::npos);
    EXPECT_TRUE(pack.text.find("alice@example.com") == std::string::npos);
    EXPECT_EQ(pack.evidence_sha256.size(), 64u);

    std::printf("[PASS] OTLP (/v1/logs, /v1/traces, /v1/metrics) + Prometheus + Cross-Linking\n");
}

static void test_grafana_bridge() {
    TelemetryStore store;

    // 1. Grafana Unified Alerting Webhook
    const std::string webhook = R"({
      "receiver": "orochi-triage",
      "status": "firing",
      "alerts": [
        {
          "status": "firing",
          "labels": {
            "alertname": "CheckoutHigh5xxRate",
            "service": "checkout-svc",
            "namespace": "prod-eu",
            "severity": "critical",
            "trace_id": "abcdef0123456789abcdef0123456789"
          },
          "annotations": {
            "summary": "Checkout 5xx error rate exceeded 25%",
            "description": "Redis session store timeout causing cascading 503s for bob@secret.org"
          },
          "startsAt": "2026-12-29T18:01:00Z",
          "endsAt": "0001-01-01T00:00:00Z",
          "values": {"B": 0.312, "C": 1},
          "generatorURL": "http://grafana.internal/alerting/1/edit",
          "fingerprint": "9a8b7c6d5e4f",
          "dashboardURL": "http://grafana.internal/d/chk1",
          "panelURL": "http://grafana.internal/d/chk1?viewPanel=4"
        },
        {
          "status": "resolved",
          "labels": {"alertname": "DiskWarn", "service": "worker-svc", "severity": "warning"},
          "annotations": {"summary": "Disk usage normalized"},
          "startsAt": "2026-12-29T17:00:00Z",
          "endsAt": "2026-12-29T17:30:00Z",
          "fingerprint": "112233445566"
        }
      ]
    })";
    auto ws = store.ingest_grafana_webhook(webhook, "grafana_alerts");
    EXPECT_TRUE(ws.ok);
    EXPECT_EQ(ws.alerts, 2u);
    EXPECT_EQ(ws.errors, 1u);
    EXPECT_EQ(store.alert_count(), 2u);
    assert_valid_json(store.alerts_json(), "alerts_json");
    EXPECT_TRUE(store.alerts_json().find("CheckoutHigh5xxRate") != std::string::npos);
    EXPECT_TRUE(store.alerts_json().find("bob@secret.org") == std::string::npos);

    auto alerts_snap = store.snapshot_alerts();
    EXPECT_EQ(alerts_snap.size(), 2u);
    const std::string auto_q = build_triage_query_from_alert(alerts_snap[0]);
    EXPECT_TRUE(auto_q.find("CheckoutHigh5xxRate") != std::string::npos);
    EXPECT_TRUE(auto_q.find("checkout-svc") != std::string::npos);

    // 2. Mock Grafana Proxy Auto-Discovery + Loki + Prometheus + Tempo Pulls
    const std::string ds_json = R"([
      {"id":1,"uid":"loki-main","name":"Loki","type":"loki","url":"http://loki:3100","isDefault":true},
      {"id":2,"uid":"prom-main","name":"Prometheus","type":"prometheus","url":"http://prom:9090","isDefault":true},
      {"id":3,"uid":"tempo-main","name":"Tempo","type":"tempo","url":"http://tempo:3200","isDefault":true}
    ])";
    const std::string loki_resp = R"({
      "status": "success",
      "data": {
        "resultType": "streams",
        "result": [{
          "stream": {"service_name": "checkout-svc", "namespace": "prod-eu", "level": "error"},
          "values": [
            ["1767031260000000000", "{\"level\":\"error\",\"msg\":\"Redis ETIMEDOUT after 500ms\",\"trace_id\":\"abcdef0123456789abcdef0123456789\"}"],
            ["1767031261000000000", "ERROR connection reset by redis-cluster-0:6379 trace_id=abcdef0123456789abcdef0123456789"]
          ]
        }]
      }
    })";
    const std::string prom_resp = R"({
      "status": "success",
      "data": {
        "resultType": "matrix",
        "result": [{
          "metric": {"__name__": "redis_cmd_latency_ms", "service": "checkout-svc"},
          "values": [[1767031200,"1.2"],[1767031230,"1.4"],[1767031260,"1.3"],[1767031290,"1.2"],[1767031320,"512.0"]]
        }]
      }
    })";
    const std::string tempo_resp = R"({
      "batches": [{
        "resource": {"attributes": [{"key":"service.name","value":{"stringValue":"checkout-svc"}}]},
        "instrumentationLibrarySpans": [{
          "spans": [{
            "traceId": "abcdef0123456789abcdef0123456789",
            "spanId": "aaaa0000bbbb1111",
            "name": "GET redis:session",
            "startTimeUnixNano": "1767031260000000000",
            "endTimeUnixNano":   "1767031260505000000",
            "status": {"code": 2, "message": "ETIMEDOUT"}
          }]
        }]
      }]
    })";

    std::vector<std::string> requested_urls;
    HttpGetFn mock_http = [&](const std::string& url, const std::string& token, int, bool) -> HttpPullResponse {
        EXPECT_EQ(token, "glsa_test_token");
        requested_urls.push_back(url);
        HttpPullResponse r{};
        r.ok = true;
        r.http_status = 200;
        if (url.find("/api/datasources/proxy/uid/loki-main/loki/api/v1/query_range") != std::string::npos) {
            r.body = loki_resp;
        } else if (url.find("/api/datasources/proxy/uid/prom-main/api/v1/query_range") != std::string::npos) {
            r.body = prom_resp;
        } else if (url.find("/api/datasources/proxy/uid/tempo-main/api/traces/abcdef0123456789abcdef0123456789") != std::string::npos) {
            r.body = tempo_resp;
        } else if (url.find("/api/datasources") != std::string::npos) {
            r.body = ds_json;
        } else {
            r.ok = false;
            r.http_status = 404;
            r.error_message = "Unexpected mock URL: " + url;
        }
        return r;
    };

    GrafanaConfig cfg{};
    cfg.base_url = "https://grafana.airgap.local/";
    cfg.api_token = "glsa_test_token";

    // Pull Loki via auto-discovered Grafana proxy
    GrafanaPullRequest lreq{};
    lreq.config = cfg;
    lreq.mode = GrafanaPullMode::GrafanaProxy;
    lreq.target = "loki";
    lreq.query = "{service_name=\"checkout-svc\"}";
    auto lres = pull_from_grafana_or_endpoint(store, lreq, mock_http);
    EXPECT_TRUE(lres.ok);
    EXPECT_EQ(lres.datasource_uid, "loki-main");
    EXPECT_EQ(lres.stats.lines, 2u);
    EXPECT_EQ(lres.stats.errors, 2u);
    assert_valid_json(lres.to_json(), "lres.to_json");

    // Pull Prometheus via Grafana proxy
    GrafanaPullRequest preq{};
    preq.config = cfg;
    preq.mode = GrafanaPullMode::GrafanaProxy;
    preq.target = "prometheus";
    preq.query = "redis_cmd_latency_ms";
    auto pres = pull_from_grafana_or_endpoint(store, preq, mock_http);
    EXPECT_TRUE(pres.ok);
    EXPECT_EQ(pres.datasource_uid, "prom-main");
    EXPECT_EQ(pres.stats.metrics, 5u);

    // Pull Tempo trace via Grafana proxy
    GrafanaPullRequest treq{};
    treq.config = cfg;
    treq.mode = GrafanaPullMode::GrafanaProxy;
    treq.target = "tempo";
    treq.trace_id = "abcdef0123456789abcdef0123456789";
    auto tres = pull_from_grafana_or_endpoint(store, treq, mock_http);
    EXPECT_TRUE(tres.ok);
    EXPECT_EQ(tres.datasource_uid, "tempo-main");
    EXPECT_EQ(tres.stats.traces, 1u);
    EXPECT_EQ(tres.stats.spans, 1u);

    // Verify Evidence Pack correlates Grafana alert + Loki logs + Prometheus spike + Tempo trace!
    auto pack = store.build_evidence_pack(auto_q, 24000, true);
    EXPECT_TRUE(pack.text.find("GRAFANA / ALERTMANAGER ALERTS") != std::string::npos);
    EXPECT_TRUE(pack.text.find("[grafana_alerts:1]") != std::string::npos);
    EXPECT_TRUE(pack.text.find("[loki_pull:1]") != std::string::npos);
    EXPECT_TRUE(pack.text.find("[trace:abcdef0123456789abcdef0123456789]") != std::string::npos);
    EXPECT_TRUE(pack.text.find("redis_cmd_latency_ms") != std::string::npos);
    EXPECT_TRUE(pack.text.find("[ANOMALY:") != std::string::npos);

    std::printf("[PASS] Grafana Bridge (Webhook + Datasource Discovery + Loki/Prom/Tempo Proxy Pull)\n");
}

static void test_massive_raw_log_stress_and_disk_index() {
    TelemetryStore store;

    // Generate 120,000 realistic multi-service & multi-line stack-trace lines (~13 MB)
    std::string raw;
    raw.reserve(16ULL * 1024 * 1024);
    uint64_t expected_lines = 0;
    uint64_t needle_error_line = 0;

    for (int i = 0; i < 110000; ++i) {
        char buf[256];
        int mod = i % 10;
        if (mod < 6) {
            std::snprintf(buf, sizeof(buf),
                          "2026-12-29T12:%02d:%02d.%03dZ INFO [edge-proxy] GET /api/v1/items/%d status=200 latency_ms=%d.%d req_id=%08x\n",
                          (i / 6000) % 60, (i / 100) % 60, i % 1000, 1000 + i, 3 + (i % 15), i % 10, i * 2654435761u);
            raw += buf;
            ++expected_lines;
        } else if (mod < 8) {
            std::snprintf(buf, sizeof(buf),
                          "{\"ts\":\"2026-12-29T12:15:%02dZ\",\"level\":\"warn\",\"service\":\"cache-svc\",\"msg\":\"Redis key miss key=sess_%d ttl=%d\"}\n",
                          i % 60, i, 300 + (i % 60));
            raw += buf;
            ++expected_lines;
        } else if (mod == 8) {
            std::snprintf(buf, sizeof(buf),
                          "2026-12-29T12:16:%02d.%03dZ ERROR [order-svc] Database connection timeout pool=primary-ro wait_ms=%d req_id=%08x\n",
                          i % 60, i % 1000, 2000 + (i % 500), i);
            raw += buf;
            ++expected_lines;
            if (i == 50008) needle_error_line = expected_lines;
            // Attach 2-line Java stack trace to every 50th error
            if ((i % 50) == 8) {
                raw += "    at com.orochi.db.PoolManager.borrow(PoolManager.java:188)\n";
                raw += "    at com.orochi.order.OrderRepo.findById(OrderRepo.java:74)\n";
                expected_lines += 2;
            }
        } else {
            std::snprintf(buf, sizeof(buf),
                          "Dec 29 12:17:%02d worker-node-%02d kernel: [12345.%06d] TCP: out of memory -- consider tuning tcp_mem\n",
                          i % 60, i % 16, i % 999999);
            raw += buf;
            ++expected_lines;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto st = store.ingest_raw_logs(raw, "prod_massive.log");
    const double dt_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double mb = static_cast<double>(raw.size()) / (1024.0 * 1024.0);
    const double mb_s = mb / std::max(1e-6, dt_sec);
    const double lines_s = static_cast<double>(st.lines) / std::max(1e-6, dt_sec);

    EXPECT_TRUE(st.ok);
    EXPECT_EQ(st.lines, expected_lines);
    EXPECT_TRUE(st.lines >= 114000u);
    EXPECT_TRUE(store.cluster_count() <= 20u); // Massive Drain compression (>5000x)!

    // Exact verbatim line retrieval check
    std::string fetched;
    EXPECT_TRUE(store.get_line("prod_massive.log", needle_error_line, fetched));
    EXPECT_TRUE(fetched.find("Database connection timeout pool=primary-ro") != std::string::npos);

    std::string first_line, last_line;
    EXPECT_TRUE(store.get_line("prod_massive.log", 1, first_line));
    EXPECT_TRUE(store.get_line("prod_massive.log", expected_lines, last_line));
    EXPECT_TRUE(!first_line.empty() && !last_line.empty());

    std::printf("[PASS] Massive Raw Log Stress: %llu lines (%.2f MB) in %.3fs -> %.1f MB/s (%.0f lines/s), Drain clusters=%zu\n",
                static_cast<unsigned long long>(st.lines), mb, dt_sec, mb_s, lines_s, store.cluster_count());

    // Streaming >32 MB disk-backed byte-offset index test
    const std::string tmp_file = "/tmp/orochi_test_34mb_telemetry.log";
    {
        std::ofstream ofs(tmp_file, std::ios::binary);
        EXPECT_TRUE(ofs.is_open());
        const std::string line_a = "2026-12-29T14:00:00Z INFO [ingest-test] heartbeat seq=1001 status=200\n";
        const std::string line_err = "2026-12-29T14:05:00Z ERROR [ingest-test] OOMKilled container=worker-9 exit_code=137\n";
        size_t written = 0;
        uint64_t lcnt = 0;
        while (written < 34ULL * 1024 * 1024) {
            if (lcnt == 250000) {
                ofs.write(line_err.data(), static_cast<std::streamsize>(line_err.size()));
                written += line_err.size();
            } else {
                ofs.write(line_a.data(), static_cast<std::streamsize>(line_a.size()));
                written += line_a.size();
            }
            ++lcnt;
        }
    }

    TelemetryStore disk_store;
    const auto td0 = std::chrono::steady_clock::now();
    auto dst = disk_store.ingest_file_path(tmp_file);
    const double dsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    const double dmb = static_cast<double>(dst.bytes) / (1024.0 * 1024.0);

    EXPECT_TRUE(dst.ok);
    EXPECT_TRUE(dst.bytes >= 34ULL * 1024 * 1024);
    EXPECT_TRUE(disk_store.sources_json().find("\"disk_backed\":true") != std::string::npos);

    std::string disk_line;
    EXPECT_TRUE(disk_store.get_line("orochi_test_34mb_telemetry.log", 250001, disk_line));
    EXPECT_TRUE(disk_line.find("OOMKilled container=worker-9") != std::string::npos);
    std::remove(tmp_file.c_str());

    std::printf("[PASS] Streaming >32MB Disk-Backed Indexer: %llu lines (%.1f MB) in %.3fs -> %.1f MB/s\n",
                static_cast<unsigned long long>(dst.lines), dmb, dsec, dmb / std::max(1e-6, dsec));
}

static void test_citation_verifier_and_triage_pipeline() {
    TelemetryStore store;
    const std::string logs =
        "2026-12-29T19:00:00Z INFO [billing-svc] Starting invoice batch #42\n"
        "2026-12-29T19:00:01Z ERROR [billing-svc] Deadlock detected on table invoices trace_id=deadbeef0123456789abcdef01234567\n"
        "2026-12-29T19:00:02Z WARN [billing-svc] Retry #1 backoff=200ms\n";
    auto st = store.ingest_raw_logs(logs, "billing.log");
    EXPECT_TRUE(st.ok);

    // Direct citation verification test
    const std::string text_with_mixed =
        "Observed [ERROR] at [19:00:01] with [REDACTED_EMAIL]: real line [billing.log:2], "
        "real range [billing.log:1-3], real trace [trace:deadbeef0123456789abcdef01234567], "
        "valid prefix [trace:deadbeef0123], "
        "hallucinated line [billing.log:999], hallucinated source [phantom.log:4], "
        "and hallucinated trace [trace:0000000011111111].";
    auto audit = store.verify_citations(text_with_mixed);
    EXPECT_EQ(audit.total_citations, 7u);
    EXPECT_EQ(audit.verified_citations, 4u);
    EXPECT_EQ(audit.unverified_list.size(), 3u);
    assert_valid_json(audit.to_json(), "audit.to_json");

    // 3-Stage Pacific Rim Triage Pipeline test with mock Dual-Brain runner
    bool saw_indexing = false, saw_left = false, saw_verify = false, saw_right = false, saw_complete = false;
    bool right_prompt_flagged_hallucination = false;

    HemisphereRunner mock_runner = [&](
        bool is_left,
        const std::vector<std::pair<std::string, std::string>>& msgs,
        bool enable_think,
        int, float, std::atomic<bool>*,
        const std::function<void(const std::string&, double)>& on_delta) -> TriageHemiRunResult {
        TriageHemiRunResult r{};
        if (is_left) {
            EXPECT_TRUE(enable_think);
            EXPECT_TRUE(msgs[0].second.find("[billing.log:2]") != std::string::npos);
            r.text = "<think>checking deadlock...</think>Primary root cause: DB deadlock at [billing.log:2] "
                     "and [trace:deadbeef0123456789abcdef01234567]. Also suspicious fake line [ghost.log:77].";
            r.decode_tps = 68.5;
        } else {
            EXPECT_TRUE(!enable_think);
            // Stage 2 deterministic C++ verifier MUST have flagged [ghost.log:77] before Stage 3!
            if (msgs[0].second.find("REJECTED: [ghost.log:77]") != std::string::npos) {
                right_prompt_flagged_hallucination = true;
            }
            r.text = "## Root Cause (Citation-Locked)\n"
                     "Database deadlock on `invoices` table ([billing.log:2], [trace:deadbeef0123456789abcdef01234567]).\n"
                     "## Failure Cascade & Timeline\n"
                     "Batch started at [billing.log:1], deadlocked at [billing.log:2], triggered retry at [billing.log:3].\n"
                     "## Verified Evidence\n"
                     "- [billing.log:2]\n- [trace:deadbeef0123456789abcdef01234567]\n"
                     "## Recommended Remediation (Read-Only)\n"
                     "Order lock acquisitions deterministically by `invoice_id` ASC.\n";
            r.decode_tps = 94.2;
        }
        if (on_delta) on_delta(r.text, r.decode_tps);
        return r;
    };

    TriageRequest treq{};
    treq.user_query = "Why did invoice batch #42 fail?";
    treq.on_event = [&](const TriageEvent& ev) {
        if (ev.phase == TriagePhase::Indexing) saw_indexing = true;
        if (ev.phase == TriagePhase::LeftReasoning) saw_left = true;
        if (ev.phase == TriagePhase::Verifying) saw_verify = true;
        if (ev.phase == TriagePhase::RightSynthesis) saw_right = true;
        if (ev.phase == TriagePhase::Complete) saw_complete = true;
    };

    auto resp = execute_triage_with_runner(store, mock_runner, treq);
    EXPECT_TRUE(saw_indexing && saw_left && saw_verify && saw_right && saw_complete);
    EXPECT_TRUE(right_prompt_flagged_hallucination);
    EXPECT_TRUE(resp.phase == TriagePhase::Complete);
    EXPECT_EQ(resp.citations_total, 4u);
    EXPECT_EQ(resp.citations_verified, 4u);
    EXPECT_TRUE(resp.unverified_citations.empty());
    EXPECT_EQ(resp.evidence_sha256.size(), 64u);
    EXPECT_EQ(resp.audit_receipt_sha256.size(), 64u);
    EXPECT_EQ(resp.audit_receipt_sha256,
              sha256_hex(resp.evidence_sha256 + "|" + treq.user_query + "|" + resp.left_reasoning + "|" + resp.right_answer));
    assert_valid_json(resp.to_json(), "triage_response.to_json");

    std::printf("[PASS] Citation Verifier + 3-Stage Dual-Brain Triage Pipeline + Audit Receipt\n");
}

int main() {
    test_sha256();
    test_pii_masker();
    test_json_parser();
    test_otlp_and_prometheus();
    test_grafana_bridge();
    test_massive_raw_log_stress_and_disk_index();
    test_citation_verifier_and_triage_pipeline();
    std::printf("\nALL ORO-11 TELEMETRY & TRIAGE TESTS PASSED!\n");
    return 0;
}
